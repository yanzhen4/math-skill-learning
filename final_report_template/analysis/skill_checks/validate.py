"""Validate a skill-check label file against its batch: IDs, order, values and verbatim quotes.

python validate.py BATCH LABELS fix|method
"""

import json
import re
import sys

# Check kind -> (label field, allowed values, quote field, field the quote must come from).
SPECS = {
    "fix": ("fixes", {"yes", "partly", "no", "skill_wrong"}, "skill_step", "skill_card"),
    "method": ("method", {"skill", "other", "unclear"}, "evidence", "model_answer"),
}


def read_jsonl(path: str) -> list[dict]:
    """Read a JSON Lines file."""
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normalize(text: str) -> str:
    """Collapse whitespace so quotes match across line breaks."""
    return re.sub(r"\s+", " ", text).strip()


def errors(items: list[dict], rows: list[dict], kind: str) -> list[str]:
    """Return every problem found in the label rows."""
    field, allowed, quote, source = SPECS[kind]
    found = []
    if [r.get("id") for r in rows] != [i["id"] for i in items]:
        found.append("IDs missing, extra, or out of order")
    by_id = {i["id"]: i for i in items}
    for row in rows:
        if set(row) != {"id", field, quote, "why"}:
            found.append(f"{row.get('id')}: keys {sorted(row)}")
        if row.get(field) not in allowed:
            found.append(f"{row.get('id')}: {field}={row.get(field)!r} not allowed")
        text = row.get(quote, "")
        item = by_id.get(row.get("id"))
        if text and item and normalize(text) not in normalize(item[source]):
            found.append(f"{row.get('id')}: {quote} is not a verbatim quote")
        if kind == "fix" and row.get(field) != "no" and not text:
            found.append(f"{row.get('id')}: skill_step is empty")
    return found


def main() -> None:
    """Print OK or every problem found."""
    batch, labels, kind = sys.argv[1:4]
    found = errors(read_jsonl(batch), read_jsonl(labels), kind)
    print("\n".join(found) if found else "OK")


if __name__ == "__main__":
    main()
