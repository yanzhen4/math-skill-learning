"""Export pinned MATH datasets into versioned JSONL files."""

import json
from dataclasses import asdict
from pathlib import Path

from self_derived_skills.data import (
    MATH_500_DATASET,
    MATH_500_REVISION,
    MATH_DATASET,
    MATH_REVISION,
    load_math_500,
    load_math_splits,
)


def main() -> None:
    """Write the exact train, development and final-test records used by this project."""
    train, dev = load_math_splits(Path("configs/math_split.json"))
    test = load_math_500()
    root = Path("output/datasets")
    root.mkdir(parents=True, exist_ok=True)
    for name, problems in (("train", train), ("dev", dev), ("math500", test)):
        split = "training" if name == "train" else "testing"
        folder = root / split / "math"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.jsonl").write_text(
            "".join(json.dumps(asdict(p), ensure_ascii=False) + "\n" for p in problems)
        )
        print(name, len(problems))
    (root / "sources.json").write_text(
        json.dumps(
            {
                "math": {"dataset": MATH_DATASET, "revision": MATH_REVISION},
                "math500": {"dataset": MATH_500_DATASET, "revision": MATH_500_REVISION},
                "counts": {"train": len(train), "dev": len(dev), "math500": len(test)},
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
