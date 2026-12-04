"""Write blinded labelling batches for the SFT and OPD failure analysis.

Three sets of answers, all on the shared test prompts, compared with the untrained model on the
same prompt:

- `sft_broke`: SFT trained without skills, tested without skills; questions the untrained model
  got right and SFT got wrong.
- `sft_skill_broke`: SFT trained with the relevant skill, tested with the relevant skill;
  questions the untrained model got right and SFT got wrong.
- `opd_changed`: OPD trained with the relevant skill, tested without skills; the wrong answer
  of whichever model was wrong on questions where exactly one of OPD and the untrained model was
  right.

SFT answers are the graded ones: the 4,096-token retry where SFT has one. Items are shuffled
together and split into batches, so labellers never see which model or set an answer came from.

    python final_report_template/scripts/prepare_sft_opd_labels.py OUT_DIR
"""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST = ROOT / "data/testing/transfer-266"
NUM_BATCHES = 5


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSON Lines file."""
    return [json.loads(line) for line in path.open() if line.strip()]


def responses(method: str, setting: str, condition: str) -> dict[str, dict]:
    """Return the graded response per question of one evaluation in the manifest."""
    manifest = json.loads((ROOT / "output/manifest.json").read_text())
    entry = next(
        e
        for e in manifest["evaluations"]
        if (e["method"], e["training_setting"], e["evaluation_condition"])
        == (method, setting, condition)
    )
    return {
        r["problem_id"]: r.get("retry_4096", r)
        for r in read_jsonl(ROOT / entry["first_pass"]["path"])
    }


def shown_skill(condition: str) -> dict[str, str | None]:
    """Return the skill text each question's prompt showed in a condition, or None."""
    if condition == "no_skill":
        return {r["problem_id"]: None for r in read_jsonl(TEST / "no_skill_prompts.jsonl")}
    rows = read_jsonl(TEST / f"{condition}_prompts.jsonl")
    return {
        r["problem_id"]: r["messages"][-1]["content"].split("Candidate skills:\n", 1)[1]
        for r in rows
    }


def abridge(text: str, limit: int = 6000, head: int = 3500, tail: int = 2000) -> str:
    """Shorten a long answer to its start and end, marking the cut."""
    if len(text) <= limit:
        return text
    return f"{text[:head]}\n[... {len(text) - head - tail} characters omitted ...]\n{text[-tail:]}"


def main() -> None:
    """Build the three sets, shuffle them together, and write batches and a key."""
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    questions = {
        q["problem_id"]: q for q in read_jsonl(TEST / "test_questions_with_reference.jsonl")
    }
    gold = {r["problem_id"]: r["answer"] for r in read_jsonl(TEST / "labels.jsonl")}

    entries = []  # (set name, model name, condition, problem id, response)
    base = {c: responses("base", "untrained", c) for c in ("no_skill", "one_skill")}
    sft = responses("sft", "no_skill", "no_skill")
    entries += [
        ("sft_broke", "sft_no_skill", "no_skill", p, sft[p])
        for p in sft
        if base["no_skill"][p]["correct"] and not sft[p]["correct"]
    ]
    sft_skill = responses("sft", "one_skill", "one_skill")
    entries += [
        ("sft_skill_broke", "sft_one_skill", "one_skill", p, sft_skill[p])
        for p in sft_skill
        if base["one_skill"][p]["correct"] and not sft_skill[p]["correct"]
    ]
    opd = responses("opd", "one_skill", "no_skill")
    for p in opd:
        if opd[p]["correct"] != base["no_skill"][p]["correct"]:
            wrong_model, wrong = (
                ("base", base["no_skill"][p]) if opd[p]["correct"] else ("opd_one_skill", opd[p])
            )
            entries.append(("opd_changed", wrong_model, "no_skill", p, wrong))

    skills = {c: shown_skill(c) for c in ("no_skill", "one_skill")}
    random.Random(230).shuffle(entries)
    items, key = [], []
    for i, (set_name, model, condition, pid, response) in enumerate(entries):
        items.append(
            {
                "id": f"s{i:03d}",
                "problem": questions[pid]["problem"],
                "gold_answer": gold[pid],
                "ran_out_of_tokens": bool(response["truncated"]),
                "skill_shown": skills[condition][pid],
                "model_answer": abridge(response["completion"]),
            }
        )
        key.append(
            {
                "id": f"s{i:03d}",
                "set": set_name,
                "model": model,
                "condition": condition,
                "problem_id": pid,
            }
        )
    size = -(-len(items) // NUM_BATCHES)
    for b in range(NUM_BATCHES):
        (out / f"batch_{b}.jsonl").write_text(
            "".join(
                json.dumps(r, ensure_ascii=False) + "\n" for r in items[b * size : (b + 1) * size]
            )
        )
    (out / "key.jsonl").write_text("".join(json.dumps(r) + "\n" for r in key))
    counts = {}
    for row in key:
        counts[row["set"]] = counts.get(row["set"], 0) + 1
    print(f"{len(items)} items in {NUM_BATCHES} batches: {counts}")


if __name__ == "__main__":
    main()
