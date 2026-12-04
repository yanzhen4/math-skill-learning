"""Compare each skill condition with no skill, question by question, and report skill choice.

For every row model, prints each condition's accuracy, how many questions it fixed and broke
relative to the same model without skills, how many answers ran out of tokens, and an exact
McNemar p-value. Then compares pairs of skill conditions directly (relevant against placebo, and
each with against without the skill's check), and reports how often a model's "Selected skill: S#"
line names the question's own skill.
"""

import json
import re
from math import comb
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "data/runs/ablations"
PROMPTS = RUNS / "prompts"

# Row name -> (no-skill evaluation, [(condition label, skill evaluation), ...]); "job/folder" paths.
ROWS = {
    "Base 0.8B": (
        "eval-0.8b/test_no_skill",
        [
            ("relevant, phase 2 prompt", "skills-0.8b/test_relevant"),
            ("relevant + 3, phase 2 prompt", "skills-0.8b/test_relevant_3"),
            ("all 39, phase 2 prompt", "skills-0.8b/test_all_skills"),
            ("relevant, plain prompt", "plain-0.8b/test_relevant_plain"),
            ("relevant + 3, plain prompt", "plain-0.8b/test_relevant_3_plain"),
            ("placebo, plain prompt", "placebo-0.8b/test_placebo_plain"),
            ("relevant, plain, no check", "nocheck-0.8b/test_relevant_plain_nocheck"),
            ("placebo, plain, no check", "nocheck-0.8b/test_placebo_plain_nocheck"),
        ],
    ),
    "2B": (
        "eval-2b/test_no_skill",
        [
            ("relevant, phase 2 prompt", "skills-2b/test_relevant"),
            ("relevant + 3, phase 2 prompt", "skills-2b/test_relevant_3"),
            ("all 39, phase 2 prompt", "skills-2b/test_all_skills"),
            ("relevant, plain prompt", "plain-2b/test_relevant_plain"),
            ("relevant + 3, plain prompt", "plain-2b/test_relevant_3_plain"),
            ("placebo, plain prompt", "placebo-2b/test_placebo_plain"),
            ("relevant, plain, no check", "nocheck-2b/test_relevant_plain_nocheck"),
            ("placebo, plain, no check", "nocheck-2b/test_placebo_plain_nocheck"),
        ],
    ),
    "RL 0.8B, trained without skills": (
        "rl-noskill/test_no_skill",
        [
            ("relevant, phase 2 prompt", "skills-rl-noskill/test_relevant"),
            ("relevant + 3, phase 2 prompt", "skills-rl-noskill/test_relevant_3"),
            ("all 39, phase 2 prompt", "skills-rl-noskill/test_all_skills"),
        ],
    ),
    "RL 0.8B, trained with skills": (
        "rl-skill/test_no_skill",
        [
            ("relevant, phase 2 prompt", "rl-skill/test_relevant"),
            ("relevant + 3, phase 2 prompt", "rl-skill/test_relevant_3"),
            ("all 39, phase 2 prompt", "rl-skill/test_all_skills"),
        ],
    ),
    "RL 0.8B, trained with the relevant skill only": (
        "rl-relevant/test_no_skill",
        [
            ("relevant, phase 2 prompt", "rl-relevant/test_relevant"),
            ("relevant + 3, phase 2 prompt", "rl-relevant/test_relevant_3"),
            ("all 39, phase 2 prompt", "rl-relevant/test_all_skills"),
        ],
    ),
}


def pairs(size: str) -> list[tuple[str, str, str, str]]:
    """Return the (first label, first evaluation, second label, second evaluation) comparisons."""
    plain, placebo, nocheck = f"plain-{size}", f"placebo-{size}", f"nocheck-{size}"
    return [
        ("relevant", f"{plain}/test_relevant_plain", "placebo", f"{placebo}/test_placebo_plain"),
        (
            "relevant, no check",
            f"{nocheck}/test_relevant_plain_nocheck",
            "placebo, no check",
            f"{nocheck}/test_placebo_plain_nocheck",
        ),
        (
            "relevant, no check",
            f"{nocheck}/test_relevant_plain_nocheck",
            "relevant, with check",
            f"{plain}/test_relevant_plain",
        ),
        (
            "placebo, no check",
            f"{nocheck}/test_placebo_plain_nocheck",
            "placebo, with check",
            f"{placebo}/test_placebo_plain",
        ),
    ]


PAIRS = {"Base 0.8B": pairs("0.8b"), "2B": pairs("2b")}


def load(evaluation: str) -> dict[str, dict]:
    """Return an evaluation's results by problem ID."""
    lines = (RUNS / evaluation / "results.jsonl").read_text().splitlines()
    return {row["problem_id"]: row for row in map(json.loads, lines)}


def mcnemar_p(b: int, c: int) -> float:
    """Return the two-sided exact McNemar p-value for b and c discordant pairs.

    Under the null each discordant pair is equally likely either way, so min(b, c) is binomial
    with n = b + c and p = 1/2. For example, b = 0 and c = 5 gives 2 * (1/2)^5 = 0.0625.
    """
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def discordant(first: dict[str, dict], second: dict[str, dict]) -> tuple[int, int]:
    """Count questions right only in the first evaluation and right only in the second."""
    if first.keys() != second.keys():
        raise ValueError("Evaluations cover different questions")
    only_first = sum(first[p]["correct"] and not second[p]["correct"] for p in first)
    only_second = sum(second[p]["correct"] and not first[p]["correct"] for p in first)
    return only_first, only_second


def accuracy(rows: dict[str, dict]) -> float:
    """Return the share of correct answers."""
    return sum(row["correct"] for row in rows.values()) / len(rows)


def selected_relevant_rate(evaluation: str) -> float | None:
    """Return how often "Selected skill: S#" names the relevant skill, or None without one."""
    prompt_file = PROMPTS / f"{evaluation.split('/')[1]}.jsonl"
    truth = {r["problem_id"]: r["relevant_skill"] for r in map(json.loads, prompt_file.open())}
    rows = load(evaluation)
    if any(truth[p] is None for p in rows):
        return None
    picks = {p: re.search(r"Selected skill:\s*(S\d+)", r["completion"]) for p, r in rows.items()}
    return sum(bool(m) and m.group(1) == truth[p] for p, m in picks.items()) / len(rows)


def main() -> None:
    """Print the paired comparisons and the skill-choice rates."""
    print("| Row | Condition | Accuracy | Out of tokens | Fixed | Broken | Net | McNemar p |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for row, (no_skill, conditions) in ROWS.items():
        base = load(no_skill)
        cut = sum(r["truncated"] for r in base.values())
        print(f"| {row} | no skill | {accuracy(base):.1%} | {cut} | | | | |")
        for label, evaluation in conditions:
            rows = load(evaluation)
            cut = sum(r["truncated"] for r in rows.values())
            fixed, broken = discordant(rows, base)
            print(
                f"| {row} | {label} | {accuracy(rows):.1%} | {cut} | {fixed} | {broken} "
                f"| {fixed - broken:+d} | {mcnemar_p(fixed, broken):.2g} |"
            )

    print("\n| Row | First | Second | Right only in first | Right only in second | McNemar p |")
    print("|---|---|---|---:|---:|---:|")
    for row, comparisons in PAIRS.items():
        for first, a, second, b in comparisons:
            only_a, only_b = discordant(load(a), load(b))
            print(
                f"| {row} | {first} | {second} | {only_a} | {only_b} "
                f"| {mcnemar_p(only_a, only_b):.2g} |"
            )

    print("\n| Row | Condition | Names the relevant skill |")
    print("|---|---|---:|")
    for row, (_, conditions) in ROWS.items():
        for label, evaluation in conditions:
            if "phase 2" in label and not label.startswith("relevant,"):
                print(f"| {row} | {label} | {selected_relevant_rate(evaluation):.1%} |")


if __name__ == "__main__":
    main()
