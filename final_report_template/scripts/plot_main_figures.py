"""Draw the bar-chart figures of the experiments section.

- figures/data_splits.pdf: the MATH difficulty mix of each training and test split.
- figures/untrained.pdf: untrained 0.8B and 2B models with no skill, the relevant skill, or another
  topic's skill (plain wording): accuracy, and wrong answers by their first wrong step.

Colour means which skill is shown: grey none, blue the relevant skill, orange another topic's skill.

Run from the repository root:

    uv run --no-project --with matplotlib python final_report_template/scripts/plot_main_figures.py
"""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from report_stats import ROOT  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "figures"
REVISION = "31acc0a"
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
NONE, RELEVANT, OTHER = "#8c8c8c", "#257de0", "#f47230"
plt.rcParams.update(
    {"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "pdf.fonttype": 42}
)


def git_jsonl(path: str) -> list[dict]:
    """Read a JSON Lines file as it was at the reference revision."""
    text = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REVISION}:{path}"]).decode()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def accuracy(path: str) -> float:
    """Return the accuracy (%) of one evaluation recorded at the reference revision."""
    rows = git_jsonl(f"data/runs/ablations/{path}/results.jsonl")
    return 100 * sum(r["correct"] for r in rows) / len(rows)


def style(axis, title: str) -> None:
    """Apply the shared look: left-aligned title, light y grid, no top or right spine."""
    axis.set_title(title, loc="left", color=INK, pad=4)
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(MUTED)
        axis.spines[side].set_linewidth(0.6)
    axis.tick_params(colors=MUTED, width=0.6, length=2)
    axis.tick_params(axis="x", length=0, labelcolor=INK)


def grouped_bars(
    axis, groups: list[str], series: list[tuple[str, str, list[float]]], width: float, labels: bool
) -> None:
    """Draw one bar per series in each group, optionally with its value above it."""
    offset = (len(series) - 1) / 2
    for k, (name, colour, values) in enumerate(series):
        xs = [g + (k - offset) * width for g in range(len(groups))]
        axis.bar(xs, values, width=width * 0.92, color=colour, label=name)
        if labels:
            for x, v in zip(xs, values, strict=True):
                axis.text(x, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=6, color=INK)
    axis.set_xticks(range(len(groups)), groups)


def untrained_figure() -> None:
    """Accuracy and first-wrong-step counts for the untrained 0.8B and 2B models."""
    folders = {"0.8B": "0.8b", "2B": "2b"}
    conditions = [
        ("No skill", NONE, "eval-{}/test_no_skill", "none"),
        ("Relevant skill", RELEVANT, "plain-{}/test_relevant_plain", "relevant"),
        ("Other topic's skill", OTHER, "placebo-{}/test_placebo_plain", "placebo"),
    ]
    labels = git_jsonl("data/runs/ablations/failure-modes/labels.jsonl")
    counts = Counter((r["model"], r["condition"], r["first_error"]) for r in labels)
    panels = [
        ("method", "(b) Wrong method"),
        ("slip", "(c) Calculation error"),
        ("misread", "(d) Misreading"),
    ]

    figure, axes = plt.subplots(
        1, 4, figsize=(5.5, 1.9), gridspec_kw={"width_ratios": [1.25, 1, 1, 1], "wspace": 0.6}
    )
    series = [
        (name, colour, [accuracy(path.format(folders[m])) for m in folders])
        for name, colour, path, _ in conditions
    ]
    grouped_bars(axes[0], list(folders), series, 0.26, labels=True)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Accuracy (%)", color=MUTED)
    style(axes[0], "(a) Accuracy")
    for axis, (error, title) in zip(axes[1:], panels, strict=True):
        series = [
            (name, colour, [counts[(m, cond, error)] for m in folders])
            for name, colour, _, cond in conditions
        ]
        grouped_bars(axis, list(folders), series, 0.26, labels=True)
        axis.set_ylim(0, 56)
        style(axis, title)
    axes[1].set_ylabel("Wrong answers", color=MUTED)
    handles, names = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        names,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.08),
        handlelength=1,
        columnspacing=1.5,
    )
    save(figure, "untrained")


def data_figure() -> None:
    """One 100% stacked bar per split, divided into the five MATH difficulty levels."""

    def read(path):
        """Read a JSON Lines file from the repository."""
        return [json.loads(line) for line in (ROOT / path).open() if line.strip()]

    level_of = {
        q["problem_id"]: int(q["level"].split()[-1])
        for c in read("data/skills/training-groups/review.jsonl")
        for q in c["questions"]
    }
    test = read("data/testing/transfer-266/test_questions_with_reference.jsonl")
    level_of.update({q["problem_id"]: int(q["level"].split()[-1]) for q in test})
    grpo = [r["problem_id"] for r in read("data/training/grpo/train_relevant_3.jsonl")]
    sft = [r["problem_id"] for r in read("data/training/sft/no_skill/train.jsonl")]
    splits = [
        ("Test\n266 problems, 39 skills", [q["problem_id"] for q in test]),
        ("Train (GRPO)\n558 problems, 219 skills", grpo),
        ("Train (SFT, OPD)\n482 problems, 195 skills", sft),
    ]
    # Ordinal blue ramp, light to dark; the lightest step still clears 2:1 against white.
    ramp = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]

    figure, axis = plt.subplots(figsize=(4.3, 1.45))
    for row, (_, ids) in enumerate(splits):
        counts = Counter(level_of[p] for p in ids)
        left = 0.0
        for level, colour in zip(range(1, 6), ramp, strict=True):
            share = 100 * counts[level] / len(ids)
            axis.barh(
                row,
                share,
                left=left,
                height=0.66,
                color=colour,
                edgecolor="white",
                linewidth=1,
                label=f"Level {level}" if row == 0 else None,
            )
            axis.text(
                left + share / 2,
                row,
                f"{share:.0f}%",
                ha="center",
                va="center",
                fontsize=7,
                color=INK if level <= 2 else "white",
            )
            left += share
    axis.set_yticks(range(len(splits)), [name for name, _ in splits])
    axis.invert_yaxis()
    axis.set_xlim(0, 100)
    axis.set_xticks([])
    for side in ("top", "right", "bottom", "left"):
        axis.spines[side].set_visible(False)
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    handles, names = axis.get_legend_handles_labels()
    names[0], names[-1] = "Level 1 (easiest)", "Level 5 (hardest)"
    axis.legend(
        handles,
        names,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=5,
        frameon=False,
        handlelength=1,
        columnspacing=1.2,
    )
    save(figure, "data_splits")


def save(figure, name: str) -> None:
    """Save a figure as PDF and PNG in the report's figure folder."""
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        figure.savefig(OUT / f"{name}.{suffix}", dpi=220, bbox_inches="tight")
    print(f"Saved {OUT / name}.pdf")


if __name__ == "__main__":
    data_figure()
    untrained_figure()
