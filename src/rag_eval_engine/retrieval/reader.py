"""A cross-encoder reads the question and a text together and scores how well one answers the other.

It is slower than comparing vectors made in advance, and more accurate, so it only sees the best
candidates. The same score picks the sentences of an answer and says when there is none.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rag_eval_engine.model_files import fetch, import_runtime

# ms-marco-MiniLM-L6-v2 (Apache 2.0), pinned to one revision.
BASE_URL = (
    "https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2"
    "/resolve/233902d25c440f23af6f7d6e94d2946bac0bee0a"
)
MODEL_SHA256 = "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a"
TOKENIZER_SHA256 = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
MAX_TOKENS = 512


class Reader:
    def __init__(self, cache_dir: Path) -> None:
        onnxruntime, tokenizers = import_runtime()
        model = fetch(f"{BASE_URL}/onnx/model.onnx", MODEL_SHA256, cache_dir)
        tokenizer = tokenizers.Tokenizer.from_file(
            fetch(f"{BASE_URL}/tokenizer.json", TOKENIZER_SHA256, cache_dir)
        )
        tokenizer.truncation = tokenizers.Truncation(max_length=MAX_TOKENS)
        tokenizer.padding = tokenizers.Padding()
        self._tokenizer = tokenizer.compile()
        self._session = onnxruntime.InferenceSession(str(model), providers=["CPUExecutionProvider"])

    def score(self, question: str, texts: list[str]) -> np.ndarray:
        """One logit per text; above zero means the model thinks it answers the question."""
        encoded = self._tokenizer.encode_batch([(question, text) for text in texts])
        inputs = {
            "input_ids": [item.ids for item in encoded],
            "attention_mask": [item.attention_mask for item in encoded],
            "token_type_ids": [item.type_ids for item in encoded],
        }
        arrays = {name: np.array(rows, dtype=np.int64) for name, rows in inputs.items()}
        return self._session.run(None, arrays)[0].reshape(-1)
