"""Plot accuracy by MATH difficulty level with no skill shown (figures/difficulty.pdf).

One line for the untrained model and one for each method trained without skills. Levels 4 and 5
are pooled because level 5 has only 12 test questions.

Run from the repository root:

    uv run --no-project --with matplotlib python final_report_template/scripts/plot_difficulty.py
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from report_stats import ROOT, load_all  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "figures"
LEVELS = [1, 2, 3, 4]
LEVEL_NAMES = ["1", "2", "3", "4–5"]
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
# (label, method, training setting, colour); colours are categorical slots 1-3 plus neutral grey.
LINES = [
    ("Untrained", "base", "untrained", "#8c8c8c"),
    ("SFT", "sft", "no_skill", "#257de0"),
    ("GRPO", "grpo", "no_skill", "#f47230"),
    ("OPD", "opd", "no_skill", "#00b894"),
]


def by_level(correct: dict[str, bool], levels: dict[str, int]) -> list[float]:
    """Return accuracy (%) for each level group, pooling levels 4 and 5."""
    groups = defaultdict(list)
    for problem_id, ok in correct.items():
        groups[min(levels[problem_id], 4)].append(ok)
    return [100 * sum(groups[level]) / len(groups[level]) for level in LEVELS]


def main() -> None:
    """Draw the line chart and save it as PDF and PNG."""
    cells = load_all()
    path = ROOT / "data/testing/transfer-266/test_questions_with_reference.jsonl"
    levels = {q["problem_id"]: int(q["level"].split()[-1]) for q in map(json.loads, path.open())}
    counts = [sum(min(v, 4) == level for v in levels.values()) for level in LEVELS]

    figure, axis = plt.subplots(figsize=(3.2, 2.4))
    for label, method, setting, colour in LINES:
        values = by_level(cells[(method, setting, "no_skill")], levels)
        axis.plot(
            range(4), values, color=colour, linewidth=1.6, marker="o", markersize=3.5, label=label
        )
    names = [f"{name}\n({n})" for name, n in zip(LEVEL_NAMES, counts, strict=True)]
    axis.set_xticks(range(4), names)
    axis.set_xlabel("Difficulty level (problems)", fontsize=7, color=MUTED)
    axis.set_ylabel("Accuracy (%)", fontsize=7, color=MUTED)
    axis.set_ylim(0, 100)
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(MUTED)
        axis.spines[side].set_linewidth(0.6)
    axis.tick_params(colors=MUTED, labelsize=7, width=0.6, length=2.5)
    axis.legend(fontsize=7, frameon=False, loc="lower left", handlelength=1.4)

    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        figure.savefig(OUT / f"difficulty.{suffix}", dpi=220, bbox_inches="tight")
    print(f"Saved {OUT / 'difficulty.pdf'}")


if __name__ == "__main__":
    main()
