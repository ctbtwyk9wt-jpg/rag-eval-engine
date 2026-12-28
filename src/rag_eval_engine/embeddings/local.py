"""A small sentence-embedding model that runs in process: no API key, no service."""

from __future__ import annotations

import hashlib
import os
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

# all-MiniLM-L6-v2 (Apache 2.0) in the ONNX export that Chroma publishes and uses by default.
MODEL_URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
MODEL_SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
MAX_TOKENS = 256
BATCH = 32


class LocalEmbedder:
    name = "local"
    dim = 384

    def __init__(self, cache_dir: Path) -> None:
        try:
            import onnxruntime
            from tokenizers import Padding, Tokenizer, Truncation
        except ImportError as exc:
            raise RuntimeError(
                'EMBEDDING_PROVIDER=local needs extra packages: pip install -e ".[local]"'
            ) from exc
        folder = fetch_model(cache_dir)
        tokenizer = Tokenizer.from_file(folder / "tokenizer.json")
        tokenizer.truncation = Truncation(max_length=MAX_TOKENS)
        tokenizer.padding = Padding()
        self._tokenizer = tokenizer.compile()
        self._session = onnxruntime.InferenceSession(
            str(folder / "model.onnx"), providers=["CPUExecutionProvider"]
        )

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        vectors = np.zeros((len(texts), self.dim))
        # Texts of similar length share a batch, so little work goes into padding.
        order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
        for start in range(0, len(order), BATCH):
            batch = order[start : start + BATCH]
            vectors[batch] = self._run([texts[index] for index in batch])
        return vectors.tolist()

    def _run(self, texts: list[str]) -> np.ndarray:
        encoded = self._tokenizer.encode_batch(texts)
        ids = np.array([item.ids for item in encoded], dtype=np.int64)
        mask = np.array([item.attention_mask for item in encoded], dtype=np.int64)
        hidden = self._session.run(
            None,
            {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)},
        )[0]
        weights = mask[..., None]
        mean = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
        return mean / np.linalg.norm(mean, axis=1, keepdims=True)


def fetch_model(cache_dir: Path) -> Path:
    """Download the model once (83 MB) and refuse a file that is not the expected one."""
    folder = cache_dir / f"all-MiniLM-L6-v2-{MODEL_SHA256[:12]}"
    if folder.exists():
        return folder
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache_dir) as scratch:
        archive = Path(scratch) / "model.tar.gz"
        urllib.request.urlretrieve(MODEL_URL, archive)  # noqa: S310
        with archive.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != MODEL_SHA256:
            raise RuntimeError(f"Unexpected checksum for {MODEL_URL}: {digest}")
        ready = Path(scratch) / "ready"
        ready.mkdir()
        with tarfile.open(archive) as bundle:
            for name in ("model.onnx", "tokenizer.json"):
                (ready / name).write_bytes(bundle.extractfile(f"onnx/{name}").read())
        try:
            os.replace(ready, folder)
        except OSError:  # another process finished first
            if not folder.exists():
                raise
    return folder
