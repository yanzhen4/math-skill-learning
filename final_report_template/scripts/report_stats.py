"""Paired comparisons and accuracy by difficulty level for the main results table."""

import json
import subprocess
from collections import defaultdict
from math import comb
from pathlib import Path

ROOT = Path("/Users/ericxia/school/stanford/cs230/small-lm-math-skills")
MANIFEST = json.loads((ROOT / "output/manifest.json").read_text())
CONDITIONS = ["no_skill", "one_skill", "four_skills", "all_skills"]
SETTINGS = ["no_skill", "one_skill", "four_skills"]
# The untrained model under the GRPO prompt wording, from before the repository reorganization.
GRPO_BASE = {
    "no_skill": "eval-0.8b/test_no_skill",
    "one_skill": "skills-0.8b/test_relevant",
    "four_skills": "skills-0.8b/test_relevant_3",
    "all_skills": "skills-0.8b/test_all_skills",
}


def correct_by_id(path: str) -> dict[str, bool]:
    """Return final correctness per question, using the 4096-token retry where SFT has one."""
    rows = [json.loads(line) for line in (ROOT / path).open()]
    return {r["problem_id"]: bool(r.get("retry_4096", r)["correct"]) for r in rows}


def load_all() -> dict[tuple[str, str, str], dict[str, bool]]:
    """Return correctness for every (method, training setting, test condition) in the manifest."""
    cells = {
        (e["method"], e["training_setting"], e["evaluation_condition"]): correct_by_id(
            e["first_pass"]["path"]
        )
        for e in MANIFEST["evaluations"]
    }
    for condition, folder in GRPO_BASE.items():
        text = subprocess.check_output(
            ["git", "-C", str(ROOT), "show", f"31acc0a:data/runs/ablations/{folder}/results.jsonl"]
        ).decode()
        rows = [json.loads(line) for line in text.splitlines()]
        cells[("base_grpo_prompts", "untrained", condition)] = {
            r["problem_id"]: bool(r["correct"]) for r in rows
        }
    return cells


def mcnemar(a: dict[str, bool], b: dict[str, bool]) -> tuple[int, int, float]:
    """Return questions right only in a, right only in b, and the exact two-sided McNemar p."""
    only_a = sum(a[p] and not b[p] for p in a)
    only_b = sum(b[p] and not a[p] for p in a)
    n = only_a + only_b
    p = (
        1.0
        if n == 0
        else min(1.0, 2 * sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n)
    )
    return only_a, only_b, p


def acc(x: dict[str, bool]) -> float:
    """Return accuracy in percent."""
    return 100 * sum(x.values()) / len(x)


def main() -> None:
    """Print the comparisons used in the main-results text and the per-level accuracies."""
    cells = load_all()
    base = {c: cells[("base", "untrained", c)] for c in CONDITIONS}

    print("== Base: each skill condition vs no skill")
    for c in CONDITIONS[1:]:
        a, b, p = mcnemar(base[c], base["no_skill"])
        print(f"  {c}: {acc(base[c]):.1f} vs {acc(base['no_skill']):.1f}  +{a}/-{b}  p={p:.3g}")

    print(
        "== Each trained model vs the untrained model, same test condition "
        "(GRPO vs GRPO-prompt base)"
    )
    for m in ["sft", "grpo", "opd"]:
        for s in SETTINGS:
            out = []
            for c in CONDITIONS:
                ref = cells[("base_grpo_prompts" if m == "grpo" else "base", "untrained", c)]
                a, b, p = mcnemar(cells[(m, s, c)], ref)
                out.append(f"{c}: {acc(cells[(m, s, c)]):.1f} vs {acc(ref):.1f} p={p:.2g}")
            print(f"  {m}/{s}: " + " | ".join(out))

    print("== Trained with skills vs the same method trained without skills, same test condition")
    for m in ["sft", "grpo", "opd"]:
        for s in SETTINGS[1:]:
            out = []
            for c in CONDITIONS:
                a, b, p = mcnemar(cells[(m, s, c)], cells[(m, "no_skill", c)])
                out.append(
                    f"{c}: {acc(cells[(m, s, c)]):.1f} vs "
                    f"{acc(cells[(m, 'no_skill', c)]):.1f} p={p:.2g}"
                )
            print(f"  {m}/{s}: " + " | ".join(out))

    print("== Within each model: best skill condition vs its own no-skill condition")
    for m in ["sft", "grpo", "opd"]:
        for s in SETTINGS:
            row = {c: cells[(m, s, c)] for c in CONDITIONS}
            best = max(CONDITIONS[1:], key=lambda c: acc(row[c]))
            a, b, p = mcnemar(row[best], row["no_skill"])
            print(
                f"  {m}/{s}: best skill {best} {acc(row[best]):.1f} "
                f"vs no skill {acc(row['no_skill']):.1f} p={p:.2g}"
            )

    levels = {
        json.loads(line)["problem_id"]: int(json.loads(line)["level"].split()[-1])
        for line in (ROOT / "data/testing/transfer-266/test_questions_with_reference.jsonl").open()
    }
    print("== Accuracy by level (no-skill test condition and matching-condition)")
    for key in sorted(cells):
        by = defaultdict(list)
        for pid, ok in cells[key].items():
            by[min(levels[pid], 4)].append(ok)
        print(
            "  ",
            key,
            " ".join(
                f"L{lv}:{100 * sum(v) / len(v):.0f}({len(v)})" for lv, v in sorted(by.items())
            ),
        )


if __name__ == "__main__":
    main()
