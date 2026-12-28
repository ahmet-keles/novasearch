import gzip
import hashlib
import json
from pathlib import Path

import pytest

from benchmarks import dataset as scifact
from benchmarks.dataset import DatasetFile, load_dataset, verified_path


def write_dataset(folder: Path, judgements: str) -> None:
    documents = [{"_id": "10", "title": "Cells", "text": "Cells divide."}]
    questions = [{"_id": "1", "text": "Do cells divide?"}, {"_id": "2", "text": "Unused"}]
    for name, rows in (("corpus", documents), ("queries", questions)):
        with gzip.open(folder / f"{name}.jsonl.gz", "wt") as file:
            file.writelines(json.dumps(row) + "\n" for row in rows)
    (folder / "test.tsv").write_text(f"query-id\tcorpus-id\tscore\n{judgements}")


def test_only_judged_questions_are_loaded(tmp_path: Path) -> None:
    write_dataset(tmp_path, "1\t10\t1\n")

    dataset = load_dataset(tmp_path)

    assert [(d.id, d.title, d.text) for d in dataset.documents] == [
        ("10", "Cells", "Cells divide.")
    ]
    assert dataset.questions == {"1": "Do cells divide?"}
    assert dataset.judgements == {"1": {"10": 1}}


@pytest.mark.parametrize("judgements", ["1\t99\t1\n", "9\t10\t1\n"])
def test_judgements_about_unknown_entries_are_refused(
    tmp_path: Path, judgements: str
) -> None:
    write_dataset(tmp_path, judgements)

    with pytest.raises(ValueError, match="unknown"):
        load_dataset(tmp_path)


def test_a_file_is_used_only_when_its_checksum_matches(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("published")
    good = hashlib.sha256(b"published").hexdigest()

    fetched = verified_path(DatasetFile("a.txt", source.as_uri(), good), tmp_path / "cache")
    assert fetched.read_text() == "published"

    with pytest.raises(ValueError, match="checksum"):
        verified_path(DatasetFile("b.txt", source.as_uri(), "0" * 64), tmp_path / "cache")
    assert not (tmp_path / "cache" / "b.txt").exists()


def test_a_file_already_on_disk_is_not_fetched_again(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("published")
    good = hashlib.sha256(b"published").hexdigest()

    file = DatasetFile("a.txt", "file:///does/not/exist", good)

    assert verified_path(file, tmp_path) == tmp_path / "a.txt"


def test_training_questions_load_without_the_test_ones(tmp_path: Path) -> None:
    write_dataset(tmp_path, "1\t10\t1\n")
    (tmp_path / "train.tsv").write_text("query-id\tcorpus-id\tscore\n2\t10\t1\n")

    assert load_dataset(tmp_path, split="train").questions == {"2": "Unused"}
    assert load_dataset(tmp_path).questions == {"1": "Do cells divide?"}


@pytest.mark.parametrize("split", ["train", "test"])
def test_each_split_needs_only_its_own_judgements(split: str) -> None:
    names = {file.name for file in scifact.files_for(split)}

    assert names == {"corpus.jsonl.gz", "queries.jsonl.gz", f"{split}.tsv"}
