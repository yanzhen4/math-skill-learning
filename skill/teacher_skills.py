"""Prepare answer-free evidence and validate per-problem teacher skills."""

import hashlib
import json
from pathlib import Path

from skill.prompts.teacher import TEACHER_PROMPT



def prepare_inputs(root: Path) -> list[dict]:
    """Join train-only questions to every original rollout without reference solutions."""
    train = {
        r["problem_id"]: r
        for r in map(json.loads, (root / "data/training/math/train.jsonl").read_text().splitlines())
    }
    path = root / "output/runs/skills-seed230/rollouts/rollouts.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != 480 or len({r["problem_id"] for r in rows}) != 480:
        raise ValueError("Expected 480 distinct source questions")
    inputs = []
    for row in rows:
        p = train[row["problem_id"]]
        if len(row["rollouts"]) != 4:
            raise ValueError("Expected exactly four attempts")
        inputs.append(
            {
                "problem_id": p["problem_id"],
                "problem": p["problem"],
                "attempts": [
                    {
                        "attempt": i + 1,
                        "completion": r["completion"],
                        "correct": r["correct"],
                        "truncated": r["truncated"],
                    }
                    for i, r in enumerate(row["rollouts"])
                ],
            }
        )
    return inputs


def request_text(evidence: dict) -> str:
    """Build one immutable request with all four original completions."""
    return TEACHER_PROMPT + json.dumps(evidence, ensure_ascii=False, indent=2)


def sha256(text: str) -> str:
    """Hash serialized evidence or prompts for traceability."""
    return hashlib.sha256(text.encode()).hexdigest()


def parse_skill(text: str, expected_id: str) -> dict:
    """Accept a single structured skill and preserve substantive output without ranking."""
    cleaned = text.strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        cleaned = "\n".join(cleaned.splitlines()[1:-1])
    try:
        skill = json.loads(cleaned)
    except json.JSONDecodeError:
        # Some responses escape the final string delimiter. Repair only this exact
        # syntax error; the original response remains preserved in its receipt.
        if cleaned.endswith('\\"}'):
            skill = json.loads(cleaned[:-3] + '"}')
        else:
            raise
    fields = {"problem_id", "name", "when_to_use", "procedure"}
    if not isinstance(skill, dict) or not fields.issubset(skill):
        raise ValueError("Unexpected skill schema")
    if skill["problem_id"] != expected_id:
        raise ValueError("Wrong source problem ID")
    for field in ("when_to_use", "procedure"):
        if isinstance(skill[field], list) and all(isinstance(v, str) for v in skill[field]):
            skill[field] = "\n".join(skill[field])
    if any(not isinstance(skill[k], str) or not skill[k].strip() for k in fields):
        raise ValueError("Empty or non-text field")
    extras = {
        k: v
        for k, v in skill.items()
        if k not in fields and isinstance(v, str) and v.strip() and not k.endswith("word_count")
    }
    skill["skill"] = f"When to use: {skill['when_to_use']}\nProcedure: {skill['procedure']}"
    # Preserve extra teacher guidance in the skill and the original receipt; never silently drop it.
    if extras:
        skill["skill"] += "\n" + "\n".join(f"{k}: {v}" for k, v in extras.items())
    return skill
