"""Validate an SFT/OPD failure label file against its batch.

python validate.py BATCH LABELS
"""

import json
import re
import sys

ALLOWED = {
    "ending": {"finished", "spiral", "loop", "runaway"},
    "first_error": {"unworked", "misread", "method", "slip", "form", "none_found"},
    "skill_role": {"no_skill", "ignored", "followed", "misapplied", "forced"},
}
KEYS = {"id", "ending", "first_error", "skill_role", "evidence", "why"}


def read_jsonl(path: str) -> list[dict]:
    """Read a JSON Lines file."""
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normalize(text: str) -> str:
    """Collapse whitespace so quotes match across line breaks."""
    return re.sub(r"\s+", " ", text).strip()


def errors(items: list[dict], rows: list[dict]) -> list[str]:
    """Return every problem found in the label rows."""
    found = []
    if [r.get("id") for r in rows] != [i["id"] for i in items]:
        found.append("IDs missing, extra, or out of order")
    by_id = {i["id"]: i for i in items}
    for row in rows:
        if set(row) != KEYS:
            found.append(f"{row.get('id')}: keys {sorted(row)}")
        for field, values in ALLOWED.items():
            if row.get(field) not in values:
                found.append(f"{row.get('id')}: {field}={row.get(field)!r} not allowed")
        item = by_id.get(row.get("id"))
        if item is None:
            continue
        if (row.get("ending") == "finished") == item["ran_out_of_tokens"]:
            found.append(f"{row['id']}: ending {row.get('ending')} contradicts ran_out_of_tokens")
        if (row.get("skill_role") == "no_skill") != (item["skill_shown"] is None):
            found.append(f"{row['id']}: skill_role {row.get('skill_role')} contradicts skill_shown")
        evidence = row.get("evidence")
        if not evidence or normalize(evidence) not in normalize(item["model_answer"]):
            found.append(f"{row['id']}: evidence is not a verbatim quote from model_answer")
    return found


def main() -> None:
    """Print OK or every problem found."""
    found = errors(read_jsonl(sys.argv[1]), read_jsonl(sys.argv[2]))
    print("\n".join(found) if found else "OK")


if __name__ == "__main__":
    main()
