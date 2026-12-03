"""Write the frozen prompt files for the transfer ablations, refusing to change existing ones."""

import hashlib
import json

from self_derived_skills.transfer import (
    PROMPTS_DIR,
    ROOT,
    SKILLS_V2,
    UNSCORABLE_TRAINING_IDS,
    build_prompt_files,
)


def to_jsonl(rows: list[dict]) -> str:
    """Serialize rows as JSON Lines."""
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def main() -> None:
    """Build every prompt file, then write new ones and verify that frozen ones are unchanged."""
    files = {name: to_jsonl(rows) for name, rows in build_prompt_files().items()}
    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        path = PROMPTS_DIR / f"{name}.jsonl"
        if path.exists() and path.read_text() != text:
            raise ValueError(f"{path} is frozen and would change; use a new name instead")
        path.write_text(text)
    manifest = {
        name: {
            "rows": text.count("\n"),
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
        for name, text in files.items()
    }
    manifest["excluded_training_ids"] = sorted(UNSCORABLE_TRAINING_IDS)
    manifest["skills"] = {
        "path": str(SKILLS_V2.relative_to(ROOT)),
        "sha256": hashlib.sha256(SKILLS_V2.read_bytes()).hexdigest(),
    }
    (PROMPTS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
