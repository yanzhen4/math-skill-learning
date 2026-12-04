"""Write the labelling batches for two checks of whether the test skills are useful.

1. Skill fixes (`skill_fix`): for every wrong no-skill answer of base 0.8B whose first wrong step
   was a wrong method, does the question's skill contain what was needed to avoid the error?
2. Method use (`method_use`): for every correct no-skill answer of base 2B, does the answer
   already use the skill's procedure?

Answers come from the per-question results recorded before the repository reorganization
(commit 31acc0a); the 0.8B method errors come from the earlier failure-mode labels.

    python final_report_template/scripts/prepare_skill_checks.py OUT_DIR
"""

import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REVISION = "31acc0a"
NUM_METHOD_BATCHES = 5


def git_jsonl(path: str) -> list[dict]:
    """Read a JSON Lines file as it was at the reference revision."""
    text = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REVISION}:{path}"]).decode()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def skill_cards() -> dict[str, str]:
    """Return each test topic's skill card, rendered as the evaluations showed it."""
    cards = {}
    for line in (ROOT / "data/skills/v2.jsonl").open():
        row = json.loads(line)
        if row["side"] != "evaluation":
            continue
        skill = row["skill"]
        steps = "\n".join(f"{i}. {step}" for i, step in enumerate(skill["procedure"], 1))
        cards[row["group_id"]] = (
            f"{skill['name']}\nWhen to use: {skill['when_to_use']}\nProcedure:\n{steps}\n"
            f"Pitfalls and check: {skill['pitfall_check']}"
        )
    return cards


def abridge(text: str, limit: int = 6000, head: int = 3500, tail: int = 2000) -> str:
    """Shorten a long answer to its start and end, marking the cut."""
    if len(text) <= limit:
        return text
    return f"{text[:head]}\n[... {len(text) - head - tail} characters omitted ...]\n{text[-tail:]}"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write rows as JSON Lines."""
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def main() -> None:
    """Write both checks' batches and their keys."""
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    questions = {
        q["problem_id"]: q
        for q in map(
            json.loads,
            (ROOT / "data/testing/transfer-266/test_questions_with_reference.jsonl").open(),
        )
    }
    gold = {
        r["problem_id"]: r["answer"]
        for r in git_jsonl("data/runs/ablations/prompts/test_no_skill.jsonl")
    }
    cards = skill_cards()

    labels = git_jsonl("data/runs/ablations/failure-modes/labels.jsonl")
    small = {
        r["problem_id"]: r
        for r in git_jsonl("data/runs/ablations/eval-0.8b/test_no_skill/results.jsonl")
    }
    method_errors = [
        r
        for r in labels
        if (r["model"], r["condition"], r["first_error"]) == ("0.8B", "none", "method")
    ]
    fix_items, fix_key = [], []
    for i, label in enumerate(sorted(method_errors, key=lambda r: r["problem_id"])):
        pid = label["problem_id"]
        fix_items.append(
            {
                "id": f"f{i:03d}",
                "question": questions[pid]["problem"],
                "reference_answer": gold[pid],
                "skill_card": cards[questions[pid]["cluster"]],
                "first_wrong_step_quote": label["evidence"],
                "first_wrong_step_note": label["why"],
                "model_answer": abridge(small[pid]["completion"]),
            }
        )
        fix_key.append({"id": f"f{i:03d}", "problem_id": pid, "cluster": questions[pid]["cluster"]})
    write_jsonl(out / "skill_fix_batch.jsonl", fix_items)
    write_jsonl(out / "skill_fix_key.jsonl", fix_key)

    large = git_jsonl("data/runs/ablations/eval-2b/test_no_skill/results.jsonl")
    correct = sorted((r for r in large if r["correct"]), key=lambda r: r["problem_id"])
    random.Random(230).shuffle(correct)
    use_items, use_key = [], []
    for i, row in enumerate(correct):
        pid = row["problem_id"]
        use_items.append(
            {
                "id": f"m{i:03d}",
                "question": questions[pid]["problem"],
                "skill_card": cards[questions[pid]["cluster"]],
                "model_answer": abridge(row["completion"]),
            }
        )
        use_key.append({"id": f"m{i:03d}", "problem_id": pid, "cluster": questions[pid]["cluster"]})
    size = -(-len(use_items) // NUM_METHOD_BATCHES)
    for b in range(NUM_METHOD_BATCHES):
        write_jsonl(out / f"method_use_batch_{b}.jsonl", use_items[b * size : (b + 1) * size])
    write_jsonl(out / "method_use_key.jsonl", use_key)
    print(
        f"{len(fix_items)} skill-fix items, {len(use_items)} method-use items "
        f"in {NUM_METHOD_BATCHES} batches"
    )


if __name__ == "__main__":
    main()
