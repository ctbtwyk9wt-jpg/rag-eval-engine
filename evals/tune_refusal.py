"""Choose when to refuse, on questions that are not part of the test.

    EMBEDDING_PROVIDER=local python evals/tune_refusal.py

A higher bar refuses more questions that have no answer and loses some correct answers. The script
prints that trade and the bar with the best average of the two rates. Copy it to MIN_CONFIDENCE in
generation/factory.py.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from rag_eval_engine.engine import Engine
from rag_eval_engine.eval.dataset import load_golden_dataset
from rag_eval_engine.eval.metrics import answer_is_correct
from rag_eval_engine.settings import Settings


async def main() -> None:
    settings = Settings(llm_provider="extractive", log_level="WARNING")
    engine = Engine(settings)
    await engine.start()
    known: list[tuple[float, bool]] = []
    unknown: list[float] = []
    for example in load_golden_dataset(Path(__file__).parent / "dev_dataset.jsonl"):
        chunks = await engine.retriever.retrieve(example.query, k=settings.eval_k)
        answer, confidence = engine.generator.draft(example.query, chunks)
        if example.answerable:
            right = answer_is_correct(answer, example.must_include, example.must_exclude)
            known.append((confidence, right))
        else:
            unknown.append(confidence)
    await engine.stop()

    values = sorted({0.0, *unknown, *(confidence for confidence, _ in known)})
    bars = [0.0, *((low + high) / 2 for low, high in zip(values, values[1:], strict=False))]
    rows = []
    for bar in bars:
        correct = sum(right and confidence >= bar for confidence, right in known) / len(known)
        wrong = sum(not right and confidence >= bar for confidence, right in known) / len(known)
        refused = sum(confidence < bar for confidence in unknown) / len(unknown)
        rows.append(((correct + refused) / 2, bar, correct, wrong, refused))
    best = max(rows, key=lambda row: (row[0], -row[1]))
    print(f"{settings.embedding_provider}: {len(known)} with an answer, {len(unknown)} without")
    print("bar    correct  wrong  refused when there is no answer")
    for row in [*rows[:: max(len(rows) // 12, 1)], best]:
        mark = "  <- best" if row is best else ""
        print(f"{row[1]:.2f}   {row[2]:6.0%} {row[3]:6.0%} {row[4]:8.0%}{mark}")


if __name__ == "__main__":
    asyncio.run(main())
