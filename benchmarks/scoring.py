"""Relevance scores for ranked document lists.

nDCG matches trec_eval's ndcg_cut, which BEIR reports: linear gain, a
log2(rank + 1) discount, and an ideal ranking cut at the same depth.
https://github.com/usnistgov/trec_eval

Every judged question counts. One that found nothing scores zero instead of
being left out, because leaving it out would hide failed searches.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import log2
from statistics import fmean

Judgements = Mapping[str, Mapping[str, int]]
Run = Mapping[str, Sequence[str]]


@dataclass(frozen=True)
class QueryScore:
    ndcg: float
    recall: float


@dataclass(frozen=True)
class Report:
    ndcg: float
    recall: float
    queries: int
    empty: int
    per_query: dict[str, QueryScore]


def score_run(judgements: Judgements, run: Run, *, ndcg_at: int, recall_at: int) -> Report:
    if not judgements:
        raise ValueError("no judged questions")
    if unknown := run.keys() - judgements.keys():
        raise ValueError(f"results for questions without judgements: {sorted(unknown)}")

    per_query = {
        query: _score_query(query, grades, run.get(query, ()), ndcg_at, recall_at)
        for query, grades in judgements.items()
    }
    return Report(
        ndcg=fmean(score.ndcg for score in per_query.values()),
        recall=fmean(score.recall for score in per_query.values()),
        queries=len(per_query),
        empty=sum(not run.get(query) for query in per_query),
        per_query=per_query,
    )


def documents_from_chunks(document_ids: Iterable[str]) -> list[str]:
    """Rank each document at the position of its best chunk."""
    return list(dict.fromkeys(document_ids))


def _score_query(
    query: str,
    grades: Mapping[str, int],
    ranking: Sequence[str],
    ndcg_at: int,
    recall_at: int,
) -> QueryScore:
    relevant = {document: grade for document, grade in grades.items() if grade > 0}
    if not relevant:
        raise ValueError(f"question {query!r} has no relevant document")
    if len(set(ranking)) != len(ranking):
        raise ValueError(f"question {query!r} lists a document twice")

    gains = [relevant.get(document, 0) for document in ranking[:ndcg_at]]
    best = sorted(relevant.values(), reverse=True)[:ndcg_at]
    found = relevant.keys() & set(ranking[:recall_at])
    return QueryScore(ndcg=_dcg(gains) / _dcg(best), recall=len(found) / len(relevant))


def _dcg(gains: Sequence[int]) -> float:
    return sum(gain / log2(rank + 1) for rank, gain in enumerate(gains, start=1))
