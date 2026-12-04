"""Plot the training curves of the three transfer GRPO runs.

All runs train Qwen3.5-0.8B for 60 steps on the same 558 questions in the same order, so at each
step every run sees the same 8 questions and tries each one 4 times. rl-noskill sees the plain
question; rl-skill sees it with 4 skills (the right one and 3 others); rl-relevant sees it with
only the right skill.
Dots are single steps; lines are centered 9-step moving averages.

matplotlib is not a project dependency, so run:

    uv run --frozen --with matplotlib python scripts/plot_grpo_curves.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data/runs/ablations"
OUT = ROOT / "reports/figures"
# (run folder, legend label, colour); colours are slots 1 to 3 of the validated palette.
SERIES = [
    ("rl-noskill", "Trained on plain questions (no skills)", "#257de0"),
    ("rl-skill", "Trained with 4 skills in the prompt (the right one + 3 others)", "#f47230"),
    ("rl-relevant", "Trained with only the right skill in the prompt", "#00b894"),
]
# (log key, title, subtitle, scale applied to the logged value)
PANELS = [
    ("reward", "(a) Right answers", "% of the 32 tries in each step that were correct", 100.0),
    ("completions/mean_length", "(b) Answer length", "average tokens per try", 1.0),
    (
        "completions/clipped_ratio",
        "(c) Ran out of space",
        "% of tries that hit the 2,048-token limit before answering",
        100.0,
    ),
    (
        "groups/mixed_frac",
        "(d) Questions the model can learn from",
        "% of questions with some right and some wrong tries",
        100.0,
    ),
    (
        "groups/all_fail_frac",
        "(e) Questions with no right try",
        "% of questions where all 4 tries were wrong",
        100.0,
    ),
    (
        "entropy",
        "(f) How unsure the model is",
        "average entropy per token (higher = less certain)",
        1.0,
    ),
]
WINDOW = 9
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


def training_log(run: str) -> list[dict]:
    """Return the per-step entries of a run's training log, checking that there are 60."""
    log = json.loads((RUNS / run / "train/train_log.json").read_text())
    steps = [entry for entry in log if "reward" in entry]
    if [entry["step"] for entry in steps] != list(range(1, 61)):
        raise ValueError(f"{run} does not have exactly steps 1-60")
    return steps


def moving_average(values: list[float], window: int = WINDOW) -> list[float]:
    """Return the centered moving average, shrinking the window at the ends."""
    half = window // 2
    return [
        sum(values[max(0, i - half) : i + half + 1]) / len(values[max(0, i - half) : i + half + 1])
        for i in range(len(values))
    ]


def style(axis: plt.Axes, title: str, subtitle: str) -> None:
    """Apply a light grid, muted axes, and a left-aligned title with a smaller subtitle."""
    axis.text(0, 1.16, title, transform=axis.transAxes, fontsize=9, color=INK, va="bottom")
    axis.text(0, 1.04, subtitle, transform=axis.transAxes, fontsize=7.5, color=MUTED, va="bottom")
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(MUTED)
        axis.spines[side].set_linewidth(0.6)
    axis.tick_params(colors=MUTED, labelsize=7.5, width=0.6, length=2.5)
    axis.set_xlim(0, 61)
    axis.set_xticks([1, 20, 40, 60])


def main() -> None:
    """Draw the six panels and save the figure as PDF and PNG."""
    logs = {run: training_log(run) for run, _, _ in SERIES}
    figure, axes = plt.subplots(3, 2, figsize=(7.2, 7.6), sharex=True)
    for axis, (key, title, subtitle, scale) in zip(axes.flat, PANELS, strict=True):
        for run, label, colour in SERIES:
            steps = [entry["step"] for entry in logs[run]]
            values = [entry[key] * scale for entry in logs[run]]
            axis.scatter(steps, values, s=6, color=colour, alpha=0.35, linewidths=0)
            axis.plot(steps, moving_average(values), color=colour, linewidth=1.6, label=label)
        style(axis, title, subtitle)
    figure.supxlabel(
        "Training step (each step: 8 questions, 4 tries each)", fontsize=8, color=MUTED
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=1, frameon=False, fontsize=8)
    figure.tight_layout(rect=(0, 0, 1, 0.91), h_pad=2.6, w_pad=2.0)
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        figure.savefig(OUT / f"grpo_training_curves.{suffix}", dpi=200)
    print(f"Saved {OUT / 'grpo_training_curves.pdf'} and .png")


if __name__ == "__main__":
    main()
