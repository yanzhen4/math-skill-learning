"""Plot test accuracy on the 266 questions before and after GRPO training, in each prompt setting.

Four versions of Qwen3.5-0.8B: before training, after GRPO on plain questions (rl-noskill),
after GRPO with 4 skills in every training prompt (rl-skill), and after GRPO with only the right
skill in every training prompt (rl-relevant). Accuracy comes from each evaluation's results.jsonl.
Error bars are ± one standard error.

matplotlib is not a project dependency, so run:

    uv run --frozen --with matplotlib python scripts/plot_grpo_accuracy.py
"""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data/runs/ablations"
OUT = ROOT / "reports/figures"
SETTINGS = {
    "No skill": "test_no_skill",
    "Right skill": "test_relevant",
    "Right skill + 3 others": "test_relevant_3",
    "All 39 skills": "test_all_skills",
}
# (legend label, folder for no-skill evaluation, folder for skill evaluations, colour)
MODELS = [
    ("Before training", "eval-0.8b", "skills-0.8b", "#a6a6a6"),
    ("After GRPO on plain questions", "rl-noskill", "skills-rl-noskill", "#257de0"),
    ("After GRPO with the right skill + 3 others", "rl-skill", "rl-skill", "#f47230"),
    ("After GRPO with only the right skill", "rl-relevant", "rl-relevant", "#00b894"),
]
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


def accuracy(evaluation: str) -> tuple[float, float]:
    """Return the accuracy (%) of an evaluation and its standard error."""
    lines = (RUNS / evaluation / "results.jsonl").read_text().splitlines()
    correct = [json.loads(line)["correct"] for line in lines]
    p = sum(correct) / len(correct)
    return 100 * p, 100 * math.sqrt(p * (1 - p) / len(correct))


def main() -> None:
    """Draw grouped horizontal bars and save the figure as PDF and PNG."""
    figure, axis = plt.subplots(figsize=(7.2, 4.4))
    height = 0.2
    for row, prompts in enumerate(SETTINGS.values()):
        for k, (label, plain, skilled, colour) in enumerate(MODELS):
            folder = plain if prompts == "test_no_skill" else skilled
            value, error = accuracy(f"{folder}/{prompts}")
            y = row + (k - (len(MODELS) - 1) / 2) * height
            axis.barh(
                y, value, height=height * 0.9, color=colour, label=label if row == 0 else None
            )
            axis.errorbar(value, y, xerr=error, color=INK, linewidth=0.7, capsize=1.5)
            axis.text(value + error + 1, y, f"{value:.0f}%", va="center", fontsize=7.5, color=INK)
    axis.set_yticks(range(len(SETTINGS)), list(SETTINGS))
    axis.invert_yaxis()
    axis.set_xlim(0, 100)
    axis.set_xlabel("Accuracy on the 266 test questions (%)", fontsize=8, color=MUTED)
    axis.text(
        0,
        1.1,
        "Test accuracy before and after GRPO training",
        transform=axis.transAxes,
        fontsize=9,
        color=INK,
        va="bottom",
    )
    axis.text(
        0,
        1.03,
        "Rows are what the test prompt shows; error bars are ± one standard error",
        transform=axis.transAxes,
        fontsize=7.5,
        color=MUTED,
        va="bottom",
    )
    axis.grid(axis="x", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(MUTED)
    axis.tick_params(colors=MUTED, labelsize=7.5, length=0)
    axis.tick_params(axis="y", labelcolor=INK, labelsize=8)
    axis.legend(
        loc="upper left",
        bbox_to_anchor=(0, -0.13),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        handlelength=1,
        columnspacing=1.2,
    )
    figure.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        figure.savefig(OUT / f"grpo_test_accuracy.{suffix}", dpi=200, bbox_inches="tight")
    print(f"Saved {OUT / 'grpo_test_accuracy.pdf'} and .png")


if __name__ == "__main__":
    main()
