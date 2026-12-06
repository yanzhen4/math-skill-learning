"""Download the exact student and teacher snapshots used by this experiment."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from common.io import sha
from common.paths import STUDENT
from opd.settings import TEACHER

MODEL_FILES = [
    "config.json",
    "generation_config.json",
    "model*.safetensors",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "merges.txt",
    "vocab.json",
    "*preprocessor_config.json",
    "special_tokens_map.json",
]


def main():
    """Download or verify the pinned student and teacher snapshots and their tokenizers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="Verify snapshots already in the cache."
    )
    args = parser.parse_args()
    hashes = []
    for model, revision in (STUDENT, TEACHER):
        print(f"Downloading {model}@{revision}", flush=True)
        cache = snapshot_download(
            repo_id=model,
            revision=revision,
            allow_patterns=MODEL_FILES,
            local_files_only=args.offline,
        )
        path = Path(cache)
        assert any(path.glob("model*.safetensors")), f"Model weights missing in {path}"
        hashes.append(sha(path / "tokenizer.json"))
        print(path, flush=True)
    assert hashes[0] == hashes[1], "Student and teacher tokenizer.json differ."


if __name__ == "__main__":
    main()
