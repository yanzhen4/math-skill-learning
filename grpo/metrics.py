"""GRPO learning-curve aggregation."""

from collections.abc import Sequence
from typing import Any


def build_learning_curve(
    log_history: Sequence[dict[str, Any]], evaluations: dict[int, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Join accuracy at each evaluated step with cumulative sampled tokens and training time."""
    sampled_tokens = {0: 0.0}
    training_seconds = {0: 0.0}
    elapsed = 0.0
    for row in log_history:
        if "tokens/sampled_total" in row:
            elapsed += row["step_time"]
            sampled_tokens[row["step"]] = row["tokens/sampled_total"]
            training_seconds[row["step"]] = elapsed

    return [
        {
            "step": step,
            "n": evaluations[step]["n"],
            "accuracy": evaluations[step]["accuracy"],
            "standard_error": evaluations[step]["standard_error"],
            "sampled_tokens": sampled_tokens[step],
            "training_seconds": training_seconds[step],
        }
        for step in sorted(evaluations)
    ]
