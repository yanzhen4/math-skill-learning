"""Read and write result artifacts shared by GRPO, SFT, and OPD."""

import hashlib
import json
from pathlib import Path
from typing import Any


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Read JSON Lines rows, skipping blank lines."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def jsonl(rows: list[dict[str, Any]]) -> str:
    """Encode rows as UTF-8-compatible JSON Lines."""
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def sha(path: Path) -> str:
    """Return a file's SHA-256 digest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, text: str) -> None:
    """Replace a text artifact atomically."""
    temp = path.with_name("." + path.name + ".tmp")
    temp.write_text(text)
    temp.replace(path)


def save(path: Path, value: Any) -> None:
    """Write an indented JSON artifact atomically."""
    write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")
