"""Persist GRPO responses and calculate accuracy summaries."""

import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any


def load_results(path: Path) -> list[dict[str, Any]]:
    """Load per-problem results, ignoring a final line left incomplete by an interruption."""
    if not path.exists():
        return []

    lines = [line for line in path.read_text().splitlines() if line.strip()]
    results = []
    for index, line in enumerate(lines):
        try:
            results.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
    return results


def append_results(path: Path, results: Iterable[dict[str, Any]]) -> None:
    """Append per-problem results to a JSON Lines file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        text = path.read_text()
        if text and not text.endswith("\n"):
            # An interrupted write left a partial line, which new results must not join.
            path.write_text(text[: text.rfind("\n") + 1])
    with path.open("a") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")


def accuracy_summary(results: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Return the count, accuracy, and binomial standard error of some results."""
    n = len(results)
    if n == 0:
        raise ValueError("Cannot summarize zero results")
    accuracy = sum(result["correct"] for result in results) / n
    standard_error = math.sqrt(accuracy * (1 - accuracy) / n)
    return {"n": n, "accuracy": accuracy, "standard_error": standard_error}
