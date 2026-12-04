"""Build the blinded failure-labelling batches, or tabulate the saved failure-mode labels.

`batches OUT_DIR` writes every wrong answer of base 0.8B and 2B in four conditions (no skill,
relevant skill and placebo skill in the plain prompt, relevant skill in the phase 2 prompt) as
shuffled batches with opaque IDs, plus `key.json`, which maps each ID back to its model, condition,
and question. Labellers saw only the batches. `tables` joins the saved labels
(`output/runs/ablations/failure-modes/labels.jsonl`) and prints the failure-mode tables.
"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from grpo.prompts.transfer import render_skill
from grpo.transfer import TEST_PROMPTS, TEST_QUESTIONS, load_skills, read_jsonl
from self_derived_skills.reward import last_boxed_content

RUNS = Path(__file__).resolve().parents[1] / "output/runs/ablations"
LABELS = RUNS / "failure-modes/labels.jsonl"
CELLS = {
    ("0.8B", "none"): "eval-0.8b/test_no_skill",
    ("0.8B", "relevant"): "plain-0.8b/test_relevant_plain",
    ("0.8B", "placebo"): "placebo-0.8b/test_placebo_plain",
    ("0.8B", "phase2"): "skills-0.8b/test_relevant",
    ("2B", "none"): "eval-2b/test_no_skill",
    ("2B", "relevant"): "plain-2b/test_relevant_plain",
    ("2B", "placebo"): "placebo-2b/test_placebo_plain",
    ("2B", "phase2"): "skills-2b/test_relevant",
}
CONDITION_NAMES = {
    "none": "No skill",
    "relevant": "Relevant, plain prompt",
    "placebo": "Placebo, plain prompt",
    "phase2": "Relevant, phase 2 prompt",
}
NUM_BATCHES = 10
SEED = 230


def load(evaluation: str) -> dict[str, dict]:
    """Return an evaluation's results by problem ID."""
    return {row["problem_id"]: row for row in read_jsonl(RUNS / evaluation / "results.jsonl")}


def shown_skill(evaluation: str) -> dict[str, str]:
    """Return the skill group shown first to each question in an evaluation's prompt file."""
    rows = read_jsonl(TEST_PROMPTS / f"{evaluation.split('/')[1]}.jsonl")
    return {row["problem_id"]: row["candidate_groups"][0] for row in rows}


def ends_in_repetition(text: str) -> bool:
    """Return whether a 60-character chunk occurs 3+ times in the last 1,200 characters."""
    tail = text[-1200:]
    return any(tail.count(tail[i : i + 60]) >= 3 for i in range(0, 600, 30))


def abridge(text: str, limit: int = 6000, head: int = 3500, tail: int = 2000) -> str:
    """Keep a long answer's start and end, marking how much of the middle is omitted."""
    if len(text) <= limit:
        return text
    omitted = len(text) - head - tail
    return f"{text[:head]}\n\n[... {omitted} characters omitted ...]\n\n{text[-tail:]}"


def write_batches(out_dir: Path) -> None:
    """Write every wrong answer, without its model or condition, as shuffled batches and a key."""
    questions = {
        q["problem_id"]: q
        for q in read_jsonl(TEST_QUESTIONS)
    }
    gold = {r["problem_id"]: r["answer"] for r in read_jsonl(RUNS / "skill/prompts/test_no_skill.jsonl")}
    skills = load_skills("evaluation")
    items, key = [], []
    for (model, condition), evaluation in CELLS.items():
        results, no_skill = load(evaluation), load(CELLS[(model, "none")])
        shown = shown_skill(evaluation) if condition != "none" else {}
        for pid, result in results.items():
            if result["correct"]:
                continue
            # The skill "broke" the question if the same model solved it without a skill.
            broken = condition != "none" and no_skill[pid]["correct"]
            item = {
                "problem": questions[pid]["problem"],
                "gold_answer": gold[pid],
                "skill_shown": render_skill(skills[shown[pid]]) if shown else None,
                "ran_out_of_tokens": result["truncated"],
                "final_answer": last_boxed_content(result["completion"]),
                "model_answer": abridge(result["completion"]),
            }
            if broken:
                item["same_model_correct_without_skill"] = {
                    "opening": no_skill[pid]["completion"][:900],
                    "final_answer": last_boxed_content(no_skill[pid]["completion"]),
                }
            items.append(item)
            key.append(
                {
                    "model": model,
                    "condition": condition,
                    "problem_id": pid,
                    "cluster": result["cluster"],
                    "level": questions[pid]["level"],
                    "truncated": result["truncated"],
                    "loop_heuristic": ends_in_repetition(result["completion"]),
                    "broken": broken,
                }
            )
    order = list(range(len(items)))
    random.Random(SEED).shuffle(order)  # spread models and conditions evenly over labellers
    out_dir.mkdir(parents=True, exist_ok=True)
    key = [{**key[j], "id": f"i{i:04d}"} for i, j in enumerate(order)]
    items = [{"id": f"i{i:04d}", **items[j]} for i, j in enumerate(order)]
    (out_dir / "key.json").write_text(json.dumps(key))
    for b in range(NUM_BATCHES):
        lines = [json.dumps(item, ensure_ascii=False) + "\n" for item in items[b::NUM_BATCHES]]
        (out_dir / f"batch_{b:02d}.jsonl").write_text("".join(lines))
    print(f"Wrote {len(items)} items in {NUM_BATCHES} batches to {out_dir}")


def print_table(
    labels: list[dict], field: str, values: list, title: str, keep=lambda r: True
) -> None:
    """Print the count of each value of one label per model and condition."""
    print(f"\n### {title}\n")
    print("| Model | Condition | Wrong | " + " | ".join(map(str, values)) + " |")
    print("|---|---|---:|" + "---:|" * len(values))
    for model, condition in CELLS:
        group = [
            r for r in labels if r["model"] == model and r["condition"] == condition and keep(r)
        ]
        if not group:
            continue
        counts = Counter(r[field] for r in group)
        cells = " | ".join(str(counts[v]) for v in values)
        print(f"| {model} | {CONDITION_NAMES[condition]} | {len(group)} | {cells} |")


def had_answer_before_running_out(label: dict, gold: dict[str, str]) -> bool | None:
    """Return whether an answer that ran out of tokens had already written "= gold".

    Only integer gold answers of absolute value at least 10 are checked, so that small numbers in
    intermediate steps do not count; other answers return None.
    """
    answer = gold[label["problem_id"]]
    if not label["truncated"] or not re.fullmatch(r"-?\d+", answer) or abs(int(answer)) < 10:
        return None
    completion = load(CELLS[(label["model"], label["condition"])])[label["problem_id"]][
        "completion"
    ]
    return bool(re.search(r"=\s*\$?\s*" + re.escape(answer) + r"(?![\d.])", completion))


def print_tables() -> None:
    """Print every failure-mode table from the saved labels."""
    labels = read_jsonl(LABELS)
    print(f"{len(labels)} labelled wrong answers.")
    first_errors = ["misread", "method", "slip", "form", "none_found"]
    roles = ["ignored", "followed", "misapplied", "forced"]
    with_skill = lambda r: r["condition"] != "none"  # noqa: E731
    broken = lambda r: r["broken"]  # noqa: E731
    print_table(
        labels, "ending", ["finished", "spiral", "loop", "runaway"], "How wrong answers ended"
    )
    print_table(labels, "first_error", first_errors, "First wrong step")
    print_table(labels, "skill_role", roles, "Role of the skill", with_skill)
    print_table(
        labels, "first_error", first_errors, "Questions the skill broke: first wrong step", broken
    )
    print_table(labels, "skill_role", roles, "Questions the skill broke: role of the skill", broken)
    print_table(
        labels, "changed_method", [True, False], "Questions the skill broke: changed method", broken
    )
    spirals = lambda r: r["ending"] == "spiral"  # noqa: E731
    print_table(
        labels,
        "skill_check_started_spiral",
        [True, False],
        "Spirals: started by the skill's check",
        spirals,
    )
    gold = {r["problem_id"]: r["answer"] for r in read_jsonl(RUNS / "skill/prompts/test_no_skill.jsonl")}
    print("\n### Ran out of tokens after already writing the correct answer\n")
    print("Integer answers of at least 10 only.\n")
    print('| Model | Condition | Checked | Had written "= answer" |')
    print("|---|---|---:|---:|")
    for model, condition in CELLS:
        checks = [
            had_answer_before_running_out(r, gold)
            for r in labels
            if r["model"] == model and r["condition"] == condition
        ]
        checked = [c for c in checks if c is not None]
        if checked:
            print(f"| {model} | {CONDITION_NAMES[condition]} | {len(checked)} | {sum(checked)} |")


def main() -> None:
    """Run the chosen subcommand."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("batches").add_argument("out_dir", type=Path)
    commands.add_parser("tables")
    args = parser.parse_args()
    if args.command == "batches":
        write_batches(args.out_dir)
    else:
        print_tables()


if __name__ == "__main__":
    main()
