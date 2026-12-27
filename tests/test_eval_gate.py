import subprocess
import sys
from pathlib import Path


def test_eval_cli_passes_default_gate() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "rag_eval_engine.eval",
            "--fail-under",
            "--min-recall",
            "0.75",
            "--min-mrr",
            "0.60",
            "--min-groundedness",
            "0.70",
            "--quiet",
            "--json-out",
            "reports/test-eval.json",
            "--md-out",
            "reports/test-eval.md",
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Recall@K" in result.stdout
    assert "PASS" in result.stdout


def test_eval_cli_fails_impossible_threshold() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "rag_eval_engine.eval",
            "--fail-under",
            "--min-recall",
            "1.01",
            "--quiet",
            "--json-out",
            "reports/test-eval-fail.json",
            "--md-out",
            "reports/test-eval-fail.md",
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert result.returncode != 0
    assert "EVAL GATE FAILED" in result.stderr
