"""Answer the test questions with a real LLM and keep every answer.

    EMBEDDING_PROVIDER=local LLM_PROVIDER=ollama python evals/llm.py

A small model on 4 CPU cores needs about 15 seconds per question, half an hour in all, so CI does
not run this. It checks the saved answers against the questions and the README instead. Answers are
saved one by one, and a run that was stopped goes on where it was. Delete the file to start anew.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from rag_eval_engine.engine import Engine
from rag_eval_engine.eval.dataset import load_golden_dataset
from rag_eval_engine.eval.metrics import evidence_scores, new_facts_by_rank
from rag_eval_engine.settings import Settings

FOLDER = Path(__file__).parent


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=FOLDER / "golden_dataset.jsonl")
    parser.add_argument("--out", type=Path, default=FOLDER / "llm_answers.jsonl")
    args = parser.parse_args()
    settings = Settings(log_level="WARNING")
    if settings.llm_provider == "extractive":
        raise SystemExit("Set LLM_PROVIDER to ollama or openai")
    lines = args.out.read_text(encoding="utf-8").splitlines() if args.out.exists() else []
    done = {json.loads(line)["id"] for line in lines}
    examples = [row for row in load_golden_dataset(args.dataset) if row.id not in done]
    engine = Engine(settings)
    await engine.start()
    try:
        with args.out.open("a", encoding="utf-8") as out:
            for number, example in enumerate(examples, start=1):
                started = time.perf_counter()
                result = await engine.query(example.query, k=settings.eval_k)
                found = new_facts_by_rank(result.retrieved, example.evidence)
                facts = len(example.evidence)
                row = {
                    "id": example.id,
                    "answer": result.answer,
                    "citation_ok": result.citation_verification.ok,
                    "recall": evidence_scores(found, facts, settings.eval_k)["recall_at_k"]
                    if example.answerable
                    else None,
                    "seconds": round(time.perf_counter() - started, 1),
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print(f"{number}/{len(examples)} {example.id} {row['seconds']} s", flush=True)
    finally:
        await engine.stop()


if __name__ == "__main__":
    asyncio.run(main())
