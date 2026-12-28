"""A small sentence-embedding model that runs in process: no API key, no service."""

from __future__ import annotations

import tarfile
from pathlib import Path

import numpy as np

from rag_eval_engine.model_files import fetch, import_runtime

# all-MiniLM-L6-v2 (Apache 2.0) in the ONNX export that Chroma publishes and uses by default.
MODEL_URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
MODEL_SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
MAX_TOKENS = 256
BATCH = 32


class LocalEmbedder:
    name = "local"
    dim = 384

    def __init__(self, cache_dir: Path) -> None:
        onnxruntime, tokenizers = import_runtime()
        with tarfile.open(fetch(MODEL_URL, MODEL_SHA256, cache_dir)) as bundle:
            tokenizer_json = bundle.extractfile("onnx/tokenizer.json").read().decode()
            model = bundle.extractfile("onnx/model.onnx").read()
        tokenizer = tokenizers.Tokenizer.from_str(tokenizer_json)
        tokenizer.truncation = tokenizers.Truncation(max_length=MAX_TOKENS)
        tokenizer.padding = tokenizers.Padding()
        self._tokenizer = tokenizer.compile()
        self._session = onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"])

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
