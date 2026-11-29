"""Compute paired source-question accuracy changes without treating samples as tasks."""

from collections import Counter
from random import Random


def summarize_source_comparison(
    records: list[dict], resamples: int = 10000, expected_problems: int = 480
) -> dict:
    """Bootstrap complete problem pairs and report each problem's observed change."""
    indexed = {}
    for row in records:
        key = (row["problem_id"], row["condition"])
        if key in indexed:
            raise ValueError(f"Duplicate evaluation record: {key}")
        if len(row["rollouts"]) != 4:
            raise ValueError("Expected four samples per condition")
        indexed[key] = row
    ids = sorted({pid for pid, _ in indexed})
    pairs = [pid for pid in ids if all((pid, c) in indexed for c in ("no_skill", "opus_skill"))]
    if not pairs:
        raise ValueError("No complete paired problems")
    totals = Counter()
    per_problem = []
    for pid in pairs:
        row = {"problem_id": pid}
        for c in ("no_skill", "opus_skill"):
            samples = indexed[pid, c]["rollouts"]
            count = sum(r["correct"] for r in samples)
            row[c + "_correct"] = count
            totals[c + "_correct"] += count
            totals[c + "_pass_at_4"] += count > 0
            totals[c + "_all_fail"] += count == 0
            totals[c + "_all_pass"] += count == 4
            totals[c + "_mixed"] += 0 < count < 4
            totals[c + "_truncated"] += sum(r["truncated"] for r in samples)
            totals[c + "_tokens"] += sum(r["completion_tokens"] for r in samples)
        row["accuracy_difference"] = (row["opus_skill_correct"] - row["no_skill_correct"]) / 4
        per_problem.append(row)
    deltas = [r["accuracy_difference"] for r in per_problem]
    n = len(pairs)
    rng = Random(230)
    estimates = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(resamples))
    ci = [estimates[int(resamples * 0.025)], estimates[int(resamples * 0.975)]]
    return {
        "n_paired_problems": n,
        "complete": n == expected_problems and len(records) == expected_problems * 2,
        "samples_per_condition": n * 4,
        "accuracy": {c: totals[c + "_correct"] / (4 * n) for c in ("no_skill", "opus_skill")},
        "accuracy_difference": sum(deltas) / n,
        "paired_problem_bootstrap_95ci": ci,
        "positive_ci_on_complete_experiment": n == expected_problems and ci[0] > 0,
        "improved_problems": sum(d > 0 for d in deltas),
        "unchanged_problems": sum(d == 0 for d in deltas),
        "worsened_problems": sum(d < 0 for d in deltas),
        "per_problem_significance": "not established by four samples per condition",
        "totals": dict(totals),
        "per_problem": per_problem,
    }
