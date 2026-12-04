"""Write the frozen prompt files for the transfer ablations, refusing to change existing ones."""

import argparse
import hashlib
import json
from pathlib import Path

from common.io import jsonl, sha
from common.paths import OUTPUT
from grpo.transfer import (
    ROOT,
    SKILLS_V2,
    UNSCORABLE_TRAINING_IDS,
    build_prompt_files,
)


def main() -> None:
    """Build every prompt file, then write new ones and verify that frozen ones are unchanged."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "grpo" / "prompts")
    output = parser.parse_args().output
    files = {name: jsonl(rows) for name, rows in build_prompt_files().items()}
    output.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        path = output / f"{name}.jsonl"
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
        "sha256": sha(SKILLS_V2),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
