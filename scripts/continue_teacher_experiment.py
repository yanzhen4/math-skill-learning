"""Wait for the approved teacher batch, verify its artifacts, and run source evaluation."""

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = "opus-static-480-v1"
OUTPUT = ROOT / "output/runs" / RUN


def main() -> None:
    """Allocate no GPU until the entire teacher bank has been saved and verified."""
    bank_path = OUTPUT / "bank.json"
    started = time.monotonic()
    while not bank_path.exists():
        if (OUTPUT / "last_error.json").exists():
            raise RuntimeError("Teacher generation stopped; inspect last_error.json")
        if time.monotonic() - started > 6 * 3600:
            raise TimeoutError("Teacher bank was not completed within six hours")
        progress = OUTPUT / "progress.json"
        if progress.exists() and time.time() - progress.stat().st_mtime > 600:
            raise RuntimeError("Teacher generation has not advanced for ten minutes")
        time.sleep(10)
    bank = json.loads(bank_path.read_text())
    inputs = [json.loads(line) for line in (OUTPUT / "inputs.jsonl").read_text().splitlines()]
    entries = bank["entries"]
    if len(entries) != 480 or {e["problem_id"] for e in entries} != {
        e["problem_id"] for e in inputs
    }:
        raise ValueError("Teacher bank does not cover all source questions")
    sys.path.insert(0, str(ROOT / "src"))
    from self_derived_skills.teacher_skills import parse_skill, request_text, sha256

    for evidence, skill in zip(inputs, entries, strict=True):
        pid = evidence["problem_id"]
        receipt = json.loads((OUTPUT / "responses" / f"{pid}.json").read_text())
        parsed = parse_skill(receipt["response"]["result"], pid)
        if parsed["skill"] != skill["skill"] or skill["request_sha256"] != sha256(
            request_text(evidence)
        ):
            raise ValueError(f"Evidence or skill integrity failed: {pid}")
    print("All 480 skills and original inputs verified. Starting L4 source evaluation.", flush=True)
    from self_derived_skills.colab import Experiment

    Experiment(RUN, repo_dir=ROOT).sync()
    # The Colab wrapper retrieves result artifacts, unassigns the VM, verifies release,
    # and synchronizes evaluation data. A failed allocation stops here without fallback.
    subprocess.run(
        [
            str(ROOT / "colab-run"),
            "teacher-source-eval",
            "--gpu",
            "L4",
            "--skills-run",
            RUN,
            "--run-name",
            "opus-static-480-source-eval-l4-v1",
            "--max-minutes",
            "720",
        ],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
