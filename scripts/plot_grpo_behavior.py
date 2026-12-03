"""Plot how GRPO training with skills changed Qwen3.5-0.8B's answers on the 266 test questions.

(a) What each answer looks like: only a final answer with no solution steps (the model names a
skill, gives a one-line reason, and boxes a number), a written-out solution, or no answer because
it ran out of its 2,048 tokens. (b) Where each wrong answer first went wrong, from
`data/runs/ablations/grpo-behavior/labels.jsonl`.

matplotlib is not a project dependency, so run:

    uv run --frozen --with matplotlib python scripts/plot_grpo_behavior.py
"""

import json
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data/runs/ablations"
OUT = ROOT / "reports/figures"
# Row label -> (model key in labels.jsonl, condition key, evaluation folder), top to bottom.
ROWS = {
    "Before training: no skill": ("base", "none", "eval-0.8b/test_no_skill"),
    "Before training: right skill": ("base", "relevant", "skills-0.8b/test_relevant"),
    "Before training: right skill + 3 others": (
        "base",
        "relevant_3",
        "skills-0.8b/test_relevant_3",
    ),
    "After GRPO with skills: no skill": ("grpo", "none", "rl-skill/test_no_skill"),
    "After GRPO with skills: right skill": ("grpo", "relevant", "rl-skill/test_relevant"),
    "After GRPO with skills: right skill + 3 others": (
        "grpo",
        "relevant_3",
        "rl-skill/test_relevant_3",
    ),
}
# Leave a gap between the "before" and "after" rows.
POSITIONS = [0, 1, 2, 3.5, 4.5, 5.5]
ORANGE, INK, MUTED, LIGHT, GRID = "#f47230", "#191919", "#666666", "#c9c9c9", "#e5e5e5"
# Orange marks "gave an answer without solving" in both panels.
LOOKS = [
    ("Gave an answer without solving", ORANGE),
    ("Wrote out a solution", "#5c5c5c"),
    ("Ran out of space before answering", LIGHT),
]
# First wrong step in categorical palette order (slots 1-4), with the rare labels pooled.
ERRORS = [
    ("Misread the question", ("misread",), "#257de0"),
    ("Gave an answer without solving", ("unworked",), ORANGE),
    ("Used a wrong formula or fact", ("method",), "#00b894"),
    ("Arithmetic or algebra mistake", ("slip",), "#f2a600"),
    ("Other", ("form", "none_found"), LIGHT),
]


def results(evaluation: str) -> list[dict]:
    """Return an evaluation's per-question results."""
    lines = (RUNS / evaluation / "results.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def answer_only(completion: str) -> bool:
    """Return whether an answer is only a skill choice, a reason paragraph, and a boxed answer."""
    body = re.sub(r"^\s*Selected skill:.*?\n", "", completion)
    body = re.sub(r"^\s*Reason:.*?(\n\s*\n|\n(?=\\boxed))", "", body, flags=re.S)
    return len(body.split("\\boxed")[0].strip()) < 40


def answer_looks(evaluation: str) -> list[int]:
    """Count answers that are a final answer only, a written solution, or out of tokens."""
    rows = results(evaluation)
    cut = sum(r["truncated"] for r in rows)
    bare = sum(not r["truncated"] and answer_only(r["completion"]) for r in rows)
    return [bare, len(rows) - cut - bare, cut]


def stacked(axis, counts: list[list[int]], colours: list[str]) -> None:
    """Draw one horizontal stacked bar per row with a thin white gap between segments."""
    for position, values in zip(POSITIONS, counts, strict=True):
        left = 0
        for value, colour in zip(values, colours, strict=True):
            axis.barh(position, value, left=left, height=0.66, color=colour, edgecolor="white")
            left += value


def style(axis, title: str, subtitle: str, xlabel: str) -> None:
    """Apply a light grid, muted axes, row labels, and a title with a smaller subtitle."""
    axis.text(0, 1.1, title, transform=axis.transAxes, fontsize=9, color=INK, va="bottom")
    axis.text(0, 1.02, subtitle, transform=axis.transAxes, fontsize=7.5, color=MUTED, va="bottom")
    axis.set_xlabel(xlabel, fontsize=7.5, color=MUTED)
    axis.grid(axis="x", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(MUTED)
    axis.spines["bottom"].set_linewidth(0.6)
    axis.tick_params(colors=MUTED, labelsize=7.5, width=0.6, length=2.5)
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    axis.set_yticks(POSITIONS, list(ROWS))
    axis.invert_yaxis()


def legend(axis, entries: list[tuple[str, str]], columns: int) -> None:
    """Place a legend of coloured squares under the panel."""
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour) for _, colour in entries]
    axis.legend(
        handles,
        [name for name, _ in entries],
        loc="upper left",
        bbox_to_anchor=(0, -0.2),
        ncol=columns,
        frameon=False,
        fontsize=7.5,
        handlelength=1,
        columnspacing=1.2,
    )


def main() -> None:
    """Draw both panels and save the figure as PDF and PNG."""
    labels = [json.loads(line) for line in (RUNS / "grpo-behavior/labels.jsonl").open()]
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(7.2, 6.4))

    stacked(top, [answer_looks(e) for _, _, e in ROWS.values()], [c for _, c in LOOKS])
    for position, (_, _, evaluation) in zip(POSITIONS, ROWS.values(), strict=True):
        rows = results(evaluation)
        accuracy = sum(r["correct"] for r in rows) / len(rows)
        top.text(272, position, f"{accuracy:.0%} correct", va="center", fontsize=7.5, color=INK)
    top.set_xlim(0, 320)
    top.set_xticks(range(0, 251, 50))
    style(
        top,
        "(a) What the model's answers look like",
        "Each bar is the 266 test questions; the number on the right is accuracy",
        "Questions",
    )
    legend(top, LOOKS, 3)

    errors = []
    for model, condition, _ in ROWS.values():
        cell = Counter(
            r["first_error"] for r in labels if (r["model"], r["condition"]) == (model, condition)
        )
        errors.append([sum(cell[k] for k in keys) for _, keys, _ in ERRORS])
    stacked(bottom, errors, [colour for _, _, colour in ERRORS])
    style(
        bottom,
        "(b) Where the wrong answers first went wrong",
        "Each bar is the questions that model got wrong; a shorter bar means fewer mistakes",
        "Wrong answers",
    )
    legend(bottom, [(name, colour) for name, _, colour in ERRORS], 3)

    figure.tight_layout(h_pad=1.5)
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        figure.savefig(OUT / f"grpo_behavior.{suffix}", dpi=200, bbox_inches="tight")
    print(f"Saved {OUT / 'grpo_behavior.pdf'} and .png")


if __name__ == "__main__":
    main()
