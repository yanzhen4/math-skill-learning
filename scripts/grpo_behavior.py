"""Compare base Qwen3.5-0.8B with the GRPO-with-skills model (rl-skill), answer by answer.

`batches OUT_DIR` writes two blinded labelling sets with separate keys:

- every wrong answer of both models with no skill, the relevant skill, and the relevant skill
  plus 3 distractors (phase 2 prompt), labelled with `grpo-behavior/codebook.md`;
- every question where exactly one model is right, in the two skill conditions, as an answer
  pair labelled with `grpo-behavior/pair_codebook.md`.

`tables` prints automatic answer statistics, then joins the saved labels
(`grpo-behavior/labels.jsonl`, `grpo-behavior/pair_labels.jsonl`) and prints their tables.
"""

import argparse
import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path

from failure_modes import abridge, ends_in_repetition

from self_derived_skills.reward import last_boxed_content
from self_derived_skills.transfer import EVAL_SPLIT_DIR, load_skills, read_jsonl, render_skill

RUNS = Path(__file__).resolve().parents[1] / "data/runs/ablations"
OUT = RUNS / "grpo-behavior"
CELLS = {
    ("base", "none"): "eval-0.8b/test_no_skill",
    ("base", "relevant"): "skills-0.8b/test_relevant",
    ("base", "relevant_3"): "skills-0.8b/test_relevant_3",
    ("grpo", "none"): "rl-skill/test_no_skill",
    ("grpo", "relevant"): "rl-skill/test_relevant",
    ("grpo", "relevant_3"): "rl-skill/test_relevant_3",
}
MODEL_NAMES = {"base": "Base 0.8B", "grpo": "GRPO with skills"}
CONDITION_NAMES = {
    "none": "No skill",
    "relevant": "Relevant skill",
    "relevant_3": "Relevant + 3",
}
PAIR_CONDITIONS = ("relevant", "relevant_3")
NUM_BATCHES = 10
NUM_PAIR_BATCHES = 3
SEED = 230


def load(evaluation: str) -> dict[str, dict]:
    """Return an evaluation's results by problem ID."""
    return {row["problem_id"]: row for row in read_jsonl(RUNS / evaluation / "results.jsonl")}


def prompt_rows(evaluation: str) -> dict[str, dict]:
    """Return the prompt rows of an evaluation by problem ID."""
    rows = read_jsonl(RUNS / "prompts" / f"{evaluation.split('/')[1]}.jsonl")
    return {row["problem_id"]: row for row in rows}


def selected_skill(completion: str) -> str | None:
    """Return the S# that an answer names in "Selected skill: S#", if any."""
    match = re.search(r"Selected skill:\s*(S\d+)", completion)
    return match.group(1) if match else None


def restates_card(completion: str) -> bool:
    """Return whether an answer copies the skill card's "When to use" or "Procedure" headers."""
    return "When to use:" in completion or "Procedure:" in completion


def shown_skills(row: dict, skills: dict[str, dict]) -> list[str] | None:
    """Return the candidate skills exactly as numbered in the prompt, or None without skills."""
    groups = row.get("candidate_groups") or []
    return [f"S{i}: {render_skill(skills[g])}" for i, g in enumerate(groups, 1)] or None


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write rows as JSON Lines."""
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def wrong_answer_items(questions, gold, skills) -> tuple[list[dict], list[dict]]:
    """Return every wrong answer as a blinded item and its key row, in a fixed order."""
    items, key = [], []
    for (model, condition), evaluation in CELLS.items():
        results, no_skill = load(evaluation), load(CELLS[(model, "none")])
        prompts = prompt_rows(evaluation)
        for pid, result in results.items():
            if result["correct"]:
                continue
            broken = condition != "none" and no_skill[pid]["correct"]
            item = {
                "problem": questions[pid]["problem"],
                "gold_answer": gold[pid],
                "skills_shown": shown_skills(prompts[pid], skills),
                "relevant_skill": prompts[pid].get("relevant_skill"),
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
                    "selected": selected_skill(result["completion"]),
                    "relevant_skill": prompts[pid].get("relevant_skill"),
                    "tokens": result["completion_tokens"],
                }
            )
    return items, key


def pair_items(questions, gold, skills, rng) -> tuple[list[dict], list[dict]]:
    """Return each question where exactly one model is right as a blinded answer pair."""
    items, key = [], []
    for condition in PAIR_CONDITIONS:
        base, grpo = load(CELLS[("base", condition)]), load(CELLS[("grpo", condition)])
        prompts = prompt_rows(CELLS[("base", condition)])
        for pid in base:
            if base[pid]["correct"] == grpo[pid]["correct"]:
                continue
            answers = {"base": base[pid], "grpo": grpo[pid]}
            first = rng.choice(["base", "grpo"])
            order = [first, "grpo" if first == "base" else "base"]
            item = {
                "problem": questions[pid]["problem"],
                "gold_answer": gold[pid],
                "skills_shown": shown_skills(prompts[pid], skills),
                "relevant_skill": prompts[pid]["relevant_skill"],
            }
            for letter, model in zip("AB", order, strict=True):
                item[f"answer_{letter}"] = {
                    "model_answer": abridge(answers[model]["completion"]),
                    "final_answer": last_boxed_content(answers[model]["completion"]),
                    "ran_out_of_tokens": answers[model]["truncated"],
                }
            item["correct_answer"] = "AB"[order.index("grpo" if grpo[pid]["correct"] else "base")]
            items.append(item)
            key.append(
                {
                    "condition": condition,
                    "problem_id": pid,
                    "cluster": base[pid]["cluster"],
                    "kind": "fixed" if grpo[pid]["correct"] else "broken",
                    "answer_A": order[0],
                    "tokens": {m: answers[m]["completion_tokens"] for m in answers},
                    "truncated": {m: answers[m]["truncated"] for m in answers},
                    "selected": {m: selected_skill(answers[m]["completion"]) for m in answers},
                    "relevant_skill": prompts[pid]["relevant_skill"],
                }
            )
    return items, key


def shuffle_and_split(items, key, prefix, num_batches, rng, out_dir, name) -> None:
    """Shuffle items, give them opaque IDs, and write the batches and the key."""
    order = list(range(len(items)))
    rng.shuffle(order)  # spread models and conditions evenly over labellers
    key = [{**key[j], "id": f"{prefix}{i:04d}"} for i, j in enumerate(order)]
    items = [{"id": f"{prefix}{i:04d}", **items[j]} for i, j in enumerate(order)]
    (out_dir / f"{name}_key.json").write_text(json.dumps(key))
    for b in range(num_batches):
        write_jsonl(out_dir / f"{name}_batch_{b:02d}.jsonl", items[b::num_batches])
    print(f"Wrote {len(items)} {name} items in {num_batches} batches to {out_dir}")


def write_batches(out_dir: Path) -> None:
    """Write the wrong-answer and answer-pair labelling sets."""
    questions = {
        q["problem_id"]: q
        for q in read_jsonl(EVAL_SPLIT_DIR / "test_questions_with_reference.jsonl")
    }
    gold = {r["problem_id"]: r["answer"] for r in read_jsonl(RUNS / "prompts/test_no_skill.jsonl")}
    skills = load_skills("evaluation")
    rng = random.Random(SEED)
    out_dir.mkdir(parents=True, exist_ok=True)
    items, key = wrong_answer_items(questions, gold, skills)
    shuffle_and_split(items, key, "w", NUM_BATCHES, rng, out_dir, "wrong")
    items, key = pair_items(questions, gold, skills, rng)
    shuffle_and_split(items, key, "p", NUM_PAIR_BATCHES, rng, out_dir, "pair")


def print_answer_statistics() -> None:
    """Print accuracy, length, cut-offs, skill choice, and card copying for every cell."""
    print("### Answer statistics\n")
    print(
        "| Model | Condition | Accuracy | Median tokens | Cut off | Names a skill "
        "| Names the relevant skill | Copies the card |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for (model, condition), evaluation in CELLS.items():
        rows = load(evaluation)
        prompts = prompt_rows(evaluation)
        picks = {p: selected_skill(r["completion"]) for p, r in rows.items()}
        relevant = sum(picks[p] == prompts[p].get("relevant_skill") for p in rows)
        cells = [
            f"{sum(r['correct'] for r in rows.values()) / len(rows):.1%}",
            f"{statistics.median(r['completion_tokens'] for r in rows.values()):.0f}",
            str(sum(r["truncated"] for r in rows.values())),
            str(sum(p is not None for p in picks.values())),
            "" if condition == "none" else str(relevant),
            str(sum(restates_card(r["completion"]) for r in rows.values())),
        ]
        print(
            f"| {MODEL_NAMES[model]} | {CONDITION_NAMES[condition]} | " + " | ".join(cells) + " |"
        )


def print_table(labels, field, values, title, keep=lambda r: True) -> None:
    """Print the count of each value of one label per model and condition."""
    print(f"\n### {title}\n")
    print("| Model | Condition | Wrong | " + " | ".join(map(str, values)) + " |")
    print("|---|---|---:|" + "---:|" * len(values))
    for model, condition in CELLS:
        group = [
            r for r in labels if r["model"] == model and r["condition"] == condition and keep(r)
        ]
        if group:
            counts = Counter(r[field] for r in group)
            cells = " | ".join(str(counts[v]) for v in values)
            print(
                f"| {MODEL_NAMES[model]} | {CONDITION_NAMES[condition]} | {len(group)} | {cells} |"
            )


def print_pair_table(pairs, field, values, title) -> None:
    """Print the count of each value of one pair label per condition and kind of pair."""
    print(f"\n### {title}\n")
    print("| Condition | Pairs | Pairs | " + " | ".join(values) + " |")
    print("|---|---|---:|" + "---:|" * len(values))
    for condition in PAIR_CONDITIONS:
        for kind, name in (
            ("fixed", "GRPO right, base wrong"),
            ("broken", "Base right, GRPO wrong"),
        ):
            group = [r for r in pairs if r["condition"] == condition and r["kind"] == kind]
            counts = Counter(r[field] for r in group)
            cells = " | ".join(str(counts[v]) for v in values)
            print(f"| {CONDITION_NAMES[condition]} | {name} | {len(group)} | {cells} |")


def print_tables() -> None:
    """Print the automatic statistics and every table of the saved labels."""
    print_answer_statistics()
    labels = read_jsonl(OUT / "labels.jsonl")
    print(f"\n{len(labels)} labelled wrong answers.")
    errors = ["misread", "method", "slip", "unworked", "form", "none_found"]
    roles = ["ignored", "followed", "misapplied", "forced", "wrong_skill"]
    with_skill = lambda r: r["condition"] != "none"  # noqa: E731
    print_table(
        labels, "ending", ["finished", "spiral", "loop", "runaway"], "How wrong answers ended"
    )
    print_table(labels, "first_error", errors, "First wrong step")
    print_table(labels, "skill_role", roles, "Role of the skills", with_skill)
    spirals = lambda r: r["ending"] == "spiral"  # noqa: E731
    print_table(
        labels,
        "skill_check_started_spiral",
        [True, False],
        "Spirals started by the skill's check",
        spirals,
    )
    pairs = read_jsonl(OUT / "pair_labels.jsonl")
    print(f"\n{len(pairs)} labelled answer pairs.")
    differences = [
        "did_the_work",
        "read_correctly",
        "avoided_slip",
        "better_method",
        "skill_use",
        "finished",
        "other",
    ]
    print_pair_table(pairs, "decisive_difference", differences, "Why the correct answer won")
    uses = ["followed", "partial", "ignored", "other_skill"]
    print_pair_table(
        pairs, "correct_answer_skill_use", uses, "How the correct answer used the relevant skill"
    )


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
