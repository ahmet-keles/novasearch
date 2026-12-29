"""Retrieval: semantic (pgvector), keyword (PostgreSQL FTS), and hybrid.

Hybrid ranking uses Reciprocal Rank Fusion (RRF): each retriever
contributes a candidate ranking, and a chunk's fused score is
``sum(weight / (k + rank))`` over the rankings that contain it. RRF works
on ranks, not raw scores, so cosine similarities and ts_rank values never
need to be calibrated against each other.
"""

import re
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TypeVar
from uuid import UUID

from sqlalchemy import Integer, Text, cast, func, select
from sqlalchemy.dialects.postgresql import ARRAY, TSQUERY
from sqlalchemy.orm import Session

from app.config import get_settings
from app.embeddings import EmbeddingProvider
from app.metrics import embed_with_metrics
from app.models import Chunk, Document
from app.reranking import get_cross_encoder_reranker, rerank_hits


class SearchMode(StrEnum):
    semantic = "semantic"
    keyword = "keyword"
    hybrid = "hybrid"


@dataclass(frozen=True)
class SearchHit:
    chunk_id: UUID
    document_id: UUID
    document_title: str
    chunk_index: int
    content: str
    score: float


K = TypeVar("K", bound=Hashable)

# pgvector's default and maximum for hnsw.ef_search.
EF_SEARCH_DEFAULT = 40
EF_SEARCH_MAX = 1000

# A "phrase" or a word, either of them excluded by a leading dash.
_QUERY_PART = re.compile(r'(?P<exclude>-?)(?:"(?P<phrase>[^"]*)(?:"|$)|(?P<word>[^\s"]+))')


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[K]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> dict[K, float]:
    """Fuse rankings into ``{item: score}``; ranks are 1-based."""
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must match rankings in length")

    scores: dict[K, float] = {}

    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)

    return scores


def semantic_search(
    session: Session,
    provider: EmbeddingProvider,
    query: str,
    limit: int,
) -> list[SearchHit]:
    """Nearest chunks by cosine distance; score is cosine similarity."""
    [query_embedding] = embed_with_metrics(provider, [query])

    # A zero vector has no direction, so cosine distance against it is
    # undefined. The API rejects tokenless queries before reaching here;
    # this guard keeps any other caller from ranking on NaN distances.
    if not any(query_embedding):
        return []

    # An HNSW scan returns at most hnsw.ef_search rows. Raise it to the limit for
    # this transaction only, and never below what the server is configured with.
    configured = func.nullif(func.current_setting("hnsw.ef_search", True), "")
    wanted = func.greatest(
        func.coalesce(cast(configured, Integer), EF_SEARCH_DEFAULT), min(limit, EF_SEARCH_MAX)
    )
    session.execute(select(func.set_config("hnsw.ef_search", cast(wanted, Text), True)))

    distance = Chunk.embedding.cosine_distance(query_embedding).label("distance")

    rows = session.execute(
        select(Chunk, Document.title, distance)
        .join(Document, Chunk.document_id == Document.id)
        .order_by(distance)
        .limit(limit)
    ).all()

    return [
        _hit(chunk, title, score=1.0 - float(dist)) for chunk, title, dist in rows
    ]


def keyword_queries(session: Session, query: str) -> tuple[str, str]:
    """The tsquery a chunk must match, and the one that ranks it.

    websearch_to_tsquery requires every word, so a full question matches almost
    nothing. As in Elasticsearch's match query, any one word is enough here and
    ranking favours chunks that contain more of them. The rest of the
    websearch_to_tsquery syntax keeps its meaning: "quoted phrases" are
    required, -word and -"phrase" are excluded, and "or" separates alternatives.
    Both are empty when the query holds stop words only.
    """
    parts = list(_QUERY_PART.finditer(query))
    texts = [part["phrase"] or part["word"] or "" for part in parts]
    source = func.unnest(cast(texts, ARRAY(Text))).table_valued(
        "text", with_ordinality="n"
    ).render_derived()
    parsed = session.execute(
        select(
            cast(func.plainto_tsquery("english", source.c.text), Text),
            cast(func.phraseto_tsquery("english", source.c.text), Text),
        ).order_by(source.c.n)
    ).all()

    matching: list[str] = []
    ranking: list[str] = []
    words: list[str] = []
    phrases: list[str] = []
    excluded: list[str] = []

    def finish_alternative() -> None:
        required = [" & ".join(phrases) or " | ".join(words), *excluded]
        if clause := " & ".join(f"({each})" for each in required if each):
            matching.append(f"({clause})")
        ranking.extend(phrases + words)
        for collected in (words, phrases, excluded):
            collected.clear()

    for part, (word, phrase) in zip(parts, parsed, strict=True):
        if part[0].lower() == "or":
            finish_alternative()
        elif not phrase:
            continue
        elif part["exclude"]:
            excluded.append(f"!({phrase})")
        elif part["word"] is None:
            phrases.append(f"({phrase})")
        else:
            # Lexemes contain no spaces, so " & " is always the operator.
            words.append(word.replace(" & ", " | "))
    finish_alternative()

    return " | ".join(matching), " | ".join(ranking)


def keyword_search(session: Session, query: str, limit: int) -> list[SearchHit]:
    """Full-text matches in title or content, ranked by ts_rank."""
    matching, ranking = keyword_queries(session, query)
    if not matching:
        return []

    rank = func.ts_rank(Chunk.tsv, cast(ranking, TSQUERY)).label("rank")

    rows = session.execute(
        select(Chunk, Document.title, rank)
        .join(Document, Chunk.document_id == Document.id)
        .where(Chunk.tsv.op("@@")(cast(matching, TSQUERY)))
        .order_by(rank.desc(), Chunk.id)
        .limit(limit)
    ).all()

    return [_hit(chunk, title, score=float(r)) for chunk, title, r in rows]


def hybrid_search(
    session: Session,
    provider: EmbeddingProvider,
    query: str,
    limit: int,
) -> list[SearchHit]:
    """Fuse a candidate pool with RRF, then optionally cross-encoder rerank it."""
    settings = get_settings()
    pool = max(settings.search_candidate_pool, limit)

    semantic_hits = semantic_search(session, provider, query, pool)
    keyword_hits = keyword_search(session, query, pool)

    fused = reciprocal_rank_fusion(
        [
            [hit.chunk_id for hit in semantic_hits],
            [hit.chunk_id for hit in keyword_hits],
        ]
    )

    hits_by_id = {hit.chunk_id: hit for hit in semantic_hits}
    hits_by_id.update({hit.chunk_id: hit for hit in keyword_hits})

    top = sorted(fused.items(), key=lambda item: (-item[1], str(item[0])))[:pool]

    ranked = [
        SearchHit(
            chunk_id=hits_by_id[chunk_id].chunk_id,
            document_id=hits_by_id[chunk_id].document_id,
            document_title=hits_by_id[chunk_id].document_title,
            chunk_index=hits_by_id[chunk_id].chunk_index,
            content=hits_by_id[chunk_id].content,
            score=score,
        )
        for chunk_id, score in top
    ]

    if settings.rerank_enabled:
        ranked = rerank_hits(query, ranked, get_cross_encoder_reranker())

    return ranked[:limit]


def _hit(chunk: Chunk, title: str, *, score: float) -> SearchHit:
    return SearchHit(
        chunk_id=chunk.id,
        document_id=chunk.document_id,
        document_title=title,
        chunk_index=chunk.chunk_index,
        content=chunk.content,
        score=score,
    )
