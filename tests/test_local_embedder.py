"""Needs the ``local`` extra; the first run downloads the model."""

from pathlib import Path

import numpy as np
import pytest

from rag_eval_engine.embeddings import local
from rag_eval_engine.embeddings.factory import build_embedder
from rag_eval_engine.model_files import fetch
from rag_eval_engine.settings import Settings

pytest.importorskip("onnxruntime")


@pytest.fixture(scope="module")
def embedder() -> local.LocalEmbedder:
    return build_embedder(Settings(embedding_provider="local"))


def test_meaning_beats_spelling(embedder: local.LocalEmbedder) -> None:
    question, same, other = np.array(
        embedder.embed_many(
            [
                "How often must API keys be rotated?",
                "How frequently do we swap out our access credentials?",
                "How often must API servers be painted?",
            ]
        )
    )
    unrelated = np.array(embedder.embed("Pancakes need flour, eggs and milk."))
    assert question @ same > 0.35 > question @ unrelated
    assert np.linalg.norm(other) == pytest.approx(1.0)


def test_batching_does_not_change_vectors_or_their_order(embedder: local.LocalEmbedder) -> None:
    texts = [f"Passage {i} " + "about keys " * (i % 7) for i in range(70)]
    together = np.array(embedder.embed_many(texts))
    alone = np.array([embedder.embed(text) for text in texts])
    assert np.abs(together - alone).max() < 1e-4


def test_a_tampered_model_is_refused(tmp_path: Path) -> None:
    fake = tmp_path / "fake.tar.gz"
    fake.write_bytes(b"not a model")
    with pytest.raises(RuntimeError, match="checksum"):
        fetch(fake.as_uri(), local.MODEL_SHA256, tmp_path / "cache")
    assert not list((tmp_path / "cache").iterdir())


def test_wrong_dimension_is_explained() -> None:
    with pytest.raises(ValueError, match="384"):
        build_embedder(Settings(embedding_provider="local", embedding_dim=1536))
