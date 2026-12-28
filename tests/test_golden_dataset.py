"""The golden set must be answerable where it claims to be, and only there."""

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from rag_eval_engine.ingestion.chunking import chunk_document
from rag_eval_engine.ingestion.loaders import load_path

ROOT = Path(__file__).resolve().parents[1]


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (ROOT / "evals" / name).read_text().splitlines()]


ROWS = load("golden_dataset.jsonl")
DEV = load("dev_dataset.jsonl")


@pytest.fixture(scope="module")
def chunks() -> list[tuple[str, str]]:
    found = []
    for path in sorted((ROOT / "data/sample_docs").iterdir()):
        doc = load_path(path)
        for chunk in chunk_document(
            document_id=doc["source"],
            source=doc["source"],
            title=doc["title"],
            content=doc["content"],
            media_type=doc["media_type"],
        ):
            found.append((chunk.source, chunk.text))
    return found


def holders(group: dict[str, str], chunks: list[tuple[str, str]]) -> set[int]:
    return {
        index
        for index, (source, text) in enumerate(chunks)
        if source in group and group[source] in text
    }


def test_shape() -> None:
    assert len({row["id"] for row in ROWS}) == len({row["query"] for row in ROWS}) == len(ROWS)
    assert Counter(row["category"] for row in ROWS) == {
        "lookup": 20,
        "paraphrase": 20,
        "conflict": 15,
        "multi": 15,
        "noisy": 10,
        "unanswerable": 20,
    }


@pytest.mark.parametrize("row", ROWS + DEV, ids=lambda row: row["id"])
def test_evidence_is_real(row: dict, chunks: list[tuple[str, str]]) -> None:
    if row["category"] == "unanswerable":
        assert not row["evidence"] and not row["must_include"]
        return
    assert row["must_include"]
    groups = [holders(group, chunks) for group in row["evidence"]]
    for group in row["evidence"]:
        for source, text in group.items():
            assert holders({source: text}, chunks), f"{text!r} is not inside one chunk of {source}"
    if row["category"] == "multi":
        assert len(groups) == 2
        assert not groups[0] & groups[1], "one chunk answers both halves"
    # The expected answer is stated by the evidence documents; a rejected value is not in the quote.
    sources = {source for group in row["evidence"] for source in group}
    context = " ".join(text for source, text in chunks if source in sources)
    for needle in row["must_include"]:
        options = [needle] if isinstance(needle, str) else needle
        assert any(re.search(re.escape(option), context, re.IGNORECASE) for option in options)
    for needle in row.get("must_exclude", []):
        assert all(needle not in text for group in row["evidence"] for text in group.values())


def test_tuning_questions_share_nothing_with_the_test() -> None:
    def quotes(rows: list[dict]) -> set[tuple[str, str]]:
        return {pair for row in rows for fact in row["evidence"] for pair in fact.items()}

    assert not {row["query"] for row in ROWS} & {row["query"] for row in DEV}
    for source, text in quotes(DEV):
        for other_source, other in quotes(ROWS):
            assert source != other_source or (text not in other and other not in text)
