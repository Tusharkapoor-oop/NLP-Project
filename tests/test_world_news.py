"""The worldwide RSS corpus must stay clean, traceable and optional."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from newsclass.train import LABEL_NAMES, load_extra_train

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS = PROJECT_ROOT / ".pytest_runs"
CORPUS = PROJECT_ROOT / "artifacts" / "world_news.jsonl"


@pytest.fixture()
def jsonl_file(monkeypatch):
    RUNS.mkdir(exist_ok=True)
    case = RUNS / f"world-{uuid.uuid4().hex[:10]}"
    case.mkdir()
    path = case / "extra.jsonl"
    monkeypatch.delenv("NEWSCLASS_EXTRA_TRAIN", raising=False)
    yield path
    path.unlink(missing_ok=True)
    case.rmdir()


def _rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class TestExtraTrainLoader:
    def test_no_configuration_keeps_training_unchanged(self, jsonl_file, monkeypatch):
        monkeypatch.delenv("NEWSCLASS_EXTRA_TRAIN", raising=False)
        assert load_extra_train().empty

    def test_reads_valid_rows_and_maps_labels(self, jsonl_file):
        _rows(
            jsonl_file,
            [
                {"text": "the team won the cup final", "label": "Sports", "source": "BBC"},
                {"text": "stocks rise on strong earnings", "label": "Business", "source": "CNBC"},
            ],
        )
        frame = load_extra_train(str(jsonl_file))
        assert len(frame) == 2
        assert list(frame["topic"]) == ["Sports", "Business"]
        assert list(frame["label"]) == [LABEL_NAMES.index("Sports"), LABEL_NAMES.index("Business")]

    def test_rejects_bad_labels_blank_text_and_duplicates(self, jsonl_file):
        _rows(
            jsonl_file,
            [
                {"text": "apple launches a new laptop", "label": "Sci/Tech", "sha1": "a"},
                {"text": "apple launches a new laptop", "label": "Sci/Tech", "sha1": "a"},
                {"text": "some politics", "label": "Politics"},
                {"text": "   ", "label": "World"},
                {"text": "short", "label": "World"},
            ],
        )
        frame = load_extra_train(str(jsonl_file))
        assert len(frame) == 1
        assert frame.iloc[0]["topic"] == "Sci/Tech"

    def test_torn_line_does_not_break_training(self, jsonl_file):
        jsonl_file.write_text(
            '{"text": "the president met ministers", "label": "World"}\n{broken\n',
            encoding="utf-8",
        )
        assert len(load_extra_train(str(jsonl_file))) == 1

    def test_missing_file_is_a_clear_error(self, jsonl_file):
        with pytest.raises(FileNotFoundError, match="NEWSCLASS_EXTRA_TRAIN"):
            load_extra_train(str(jsonl_file.parent / "missing.jsonl"))


@pytest.fixture(scope="module")
def corpus_rows():
    return [json.loads(line) for line in CORPUS.read_text(encoding="utf-8").splitlines() if line]


@pytest.mark.skipif(not CORPUS.exists(), reason="run scripts/gather_world_news.py first")
class TestGatheredCorpus:
    def test_corpus_has_real_scale_and_diversity(self, corpus_rows):
        rows = corpus_rows
        assert len(rows) >= 100
        assert len({row["source"] for row in rows}) >= 3
        assert all(row["label"] in LABEL_NAMES for row in rows)

    def test_every_row_has_provenance(self, corpus_rows):
        for row in corpus_rows:
            assert row["source"]
            assert row["feed"].startswith("https://")
            assert row["collected_at"]
            assert row["sha1"]

    def test_ood_eval_documents_are_excluded(self, corpus_rows):
        cache = RUNS / "ood_docs.json"
        if not cache.exists():
            pytest.skip("no OOD evaluation cache on this machine")
        ood = json.loads(cache.read_text(encoding="utf-8"))
        import re

        def fingerprint(text: str) -> str:
            import hashlib

            key = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
            return hashlib.sha1(key.encode("utf-8")).hexdigest()

        blocked = {fingerprint(str(doc.get("text", ""))) for doc in ood}
        assert not blocked.intersection({row["sha1"] for row in corpus_rows})
