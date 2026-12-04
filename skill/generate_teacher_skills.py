"""Generate one Opus skill per source problem through the authenticated Cursor CLI."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skill.prompts.teacher import TEACHER_PROMPT  # noqa: E402
from skill.teacher_skills import (  # noqa: E402
    parse_skill,
    prepare_inputs,
    request_text,
    sha256,
)


def save_json(path: Path, value: object) -> None:
    """Atomically write a local record after each completed request."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def main() -> None:
    """Resume independent single-question calls; stop on account or service errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--limit", type=int, default=480)
    parser.add_argument("--account", default="yanzhen4@stanford.edu")
    parser.add_argument("--model", default="claude-opus-5-5-medium")
    parser.add_argument("--run-name", default="opus-static-480-v1")
    args = parser.parse_args()
    out = ROOT / "output/runs" / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "responses").mkdir(exist_ok=True)
    inputs = prepare_inputs(ROOT)
    serialized = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in inputs)
    input_file = out / "inputs.jsonl"
    if input_file.exists() and input_file.read_text() != serialized:
        raise ValueError("Source evidence changed; create a new run")
    input_file.write_text(serialized)
    manifest = {
        "model": args.model,
        "account": args.account,
        "source": "skills-seed230/rollouts/rollouts.jsonl",
        "source_split": "train",
        "num_problems": 480,
        "attempts_per_problem": 4,
        "reference_answers_provided": False,
        "reference_solutions_provided": False,
        "inputs_sha256": sha256(serialized),
        "prompt": TEACHER_PROMPT,
        "prompt_sha256": sha256(TEACHER_PROMPT),
        "selection": "all 480, no quality filtering or deduplication",
    }
    manifest_path = out / "generation_config.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Generation settings changed; create a new run")
    save_json(manifest_path, manifest)
    if args.prepare_only:
        print(f"Prepared {len(inputs)} requests without reference answers or solutions", flush=True)
        return
    cli = str(Path.home() / ".local/bin/agent")
    status = subprocess.run([cli, "status"], capture_output=True, text=True, check=True)
    if args.account not in status.stdout:
        raise RuntimeError("Cursor account does not match approved account")
    records = []
    with tempfile.TemporaryDirectory(prefix="cs230-opus-isolated-") as workspace:
        env = os.environ.copy()
        env.pop("CURSOR_API_KEY", None)
        env.pop("OPENAI_API_KEY", None)
        for i, evidence in enumerate(inputs[: args.limit]):
            pid = evidence["problem_id"]
            receipt_path = out / "responses" / f"{pid}.json"
            if receipt_path.exists():
                receipt = json.loads(receipt_path.read_text())
                skill = parse_skill(receipt["response"]["result"], pid)
            else:
                prompt = request_text(evidence)
                started = time.monotonic()
                result = subprocess.run(
                    [
                        cli,
                        "--trust",
                        "--print",
                        "--mode",
                        "ask",
                        "--model",
                        args.model,
                        "--output-format",
                        "json",
                        prompt,
                    ],
                    cwd=workspace,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=240,
                )
                if result.returncode:
                    save_json(
                        out / "last_error.json",
                        {
                            "problem_id": pid,
                            "stdout": result.stdout,
                            "stderr": result.stderr,
                            "returncode": result.returncode,
                        },
                    )
                    raise RuntimeError(f"Cursor failed at {pid}: {result.stderr[-1000:]}")
                response = json.loads(result.stdout)
                if response.get("is_error") or response.get("subtype") != "success":
                    raise RuntimeError(f"Cursor returned failure: {response}")
                receipt = {
                    "problem_id": pid,
                    "model_requested": args.model,
                    "request_sha256": sha256(prompt),
                    "completed_at": datetime.now(UTC).isoformat(),
                    "seconds": time.monotonic() - started,
                    "response": response,
                }
                save_json(receipt_path, receipt)
                skill = parse_skill(response["result"], pid)
            records.append(
                {
                    **skill,
                    "source_index": i,
                    "model": args.model,
                    "request_sha256": receipt["request_sha256"],
                }
            )
            target = out / "skills.jsonl"
            temp = target.with_suffix(".jsonl.tmp")
            temp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
            temp.replace(target)
            save_json(
                out / "progress.json",
                {
                    "completed": len(records),
                    "total": 480,
                    "complete": len(records) == 480,
                    "last_problem_id": pid,
                    "updated_at": datetime.now(UTC).isoformat(),
                },
            )
            print(f"{len(records)}/480 {pid}: {skill['name']}", flush=True)
    if len(records) == 480:
        save_json(
            out / "bank.json",
            {
                "model": args.model,
                "num_skills": 480,
                "entries": records,
                "inputs_sha256": sha256(serialized),
                "frozen_at": datetime.now(UTC).isoformat(),
            },
        )


if __name__ == "__main__":
    main()
