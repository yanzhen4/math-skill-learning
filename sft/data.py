"""Prepare full-answer supervised examples with prompt tokens masked from loss."""

import json
from pathlib import Path


def load_sft_rows(path: Path, train_path: Path) -> list[dict]:
    """Validate student-only conversations against the project's training split."""
    allowed = {json.loads(line)["problem_id"] for line in train_path.read_text().splitlines()}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    seen = set()
    for row in rows:
        pid = row["problem_id"]
        if pid not in allowed or pid in seen:
            raise ValueError(f"Duplicate or non-training problem: {pid}")
        seen.add(pid)
        messages = row["messages"]
        if [m["role"] for m in messages] != ["user", "assistant"]:
            raise ValueError(f"Expected one user/assistant pair: {pid}")
        if any(not isinstance(m["content"], str) or not m["content"].strip() for m in messages):
            raise ValueError(f"Empty conversation: {pid}")
    if not rows:
        raise ValueError("No SFT rows available")
    return rows
