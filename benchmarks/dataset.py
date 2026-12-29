"""SciFact from the BEIR benchmark, at fixed versions and kept out of git.

https://github.com/beir-cellar/beir, licensed CC BY-SA 4.0.
"""

import csv
import gzip
import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

HUB = "https://huggingface.co/datasets/BeIR"
CORPUS_VERSION = "984eed826375f18d27936c4a32bf0f8491e3f414"
JUDGEMENTS_VERSION = "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029"
DEFAULT_FOLDER = Path.home() / ".cache" / "novasearch" / "scifact"


@dataclass(frozen=True)
class DatasetFile:
    name: str
    url: str
    sha256: str


FILES = (
    DatasetFile(
        "corpus.jsonl.gz",
        f"{HUB}/scifact/resolve/{CORPUS_VERSION}/corpus.jsonl.gz",
        "2f4a2a264485e5b5b95ae9cd5534817447757423991a4767d6da811539c0853e",
    ),
    DatasetFile(
        "queries.jsonl.gz",
        f"{HUB}/scifact/resolve/{CORPUS_VERSION}/queries.jsonl.gz",
        "c29574b9cb8fdf043df8494f689de15f4604ac4b585eb34bda9b6a389aa6c4d3",
    ),
    DatasetFile(
        "test.tsv",
        f"{HUB}/scifact-qrels/resolve/{JUDGEMENTS_VERSION}/test.tsv",
        "0864bb985e0ca2367ba217977e72004d549054b2b06666ed9d4825ac7c21284c",
    ),
    DatasetFile(
        "train.tsv",
        f"{HUB}/scifact-qrels/resolve/{JUDGEMENTS_VERSION}/train.tsv",
        "a53f2114831916c096b6c37d9e54da68cef4efdcdbd5ed46533601af972acf1d",
    ),
)
SPLITS = ("test", "train")


@dataclass(frozen=True)
class SourceDocument:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Dataset:
    documents: list[SourceDocument]
    questions: dict[str, str]
    judgements: dict[str, dict[str, int]]


def files_for(split: str) -> list[DatasetFile]:
    """The documents and questions, plus the judgements of this split only."""
    unused = {f"{other}.tsv" for other in SPLITS if other != split}
    return [file for file in FILES if file.name not in unused]


def verified_path(file: DatasetFile, folder: Path) -> Path:
    """Fetch the file unless it is already there, and check its contents either way."""
    path = folder / file.name
    content = path.read_bytes() if path.exists() else None
    if content is None:
        with urllib.request.urlopen(file.url, timeout=60) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != file.sha256:
        raise ValueError(f"{path} does not match the expected checksum")
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return path


def load_dataset(folder: Path, split: str = "test") -> Dataset:
    documents = [
        SourceDocument(row["_id"], row["title"], row["text"])
        for row in _json_lines(folder / "corpus.jsonl.gz")
    ]
    questions = {row["_id"]: row["text"] for row in _json_lines(folder / "queries.jsonl.gz")}

    judgements: dict[str, dict[str, int]] = {}
    with open(folder / f"{split}.tsv", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            judged = judgements.setdefault(row["query-id"], {})
            judged[row["corpus-id"]] = int(row["score"])

    known = {document.id for document in documents}
    judged_documents = {document for judged in judgements.values() for document in judged}
    if unknown := (judgements.keys() - questions.keys()) | (judged_documents - known):
        raise ValueError(f"judgements mention unknown entries: {sorted(unknown)[:5]}")

    return Dataset(
        documents=documents,
        questions={query: questions[query] for query in judgements},
        judgements=judgements,
    )


def _json_lines(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return [json.loads(line) for line in file]
