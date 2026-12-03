"""Run one named ablation job on a GPU and push its text results to GitHub every minute.

Model files live in the GitHub release (github_release.py), and evaluations resume from their
pushed results, so an interrupted job continues when it is launched again.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

from self_derived_skills.colab import git

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data/runs/ablations"
PROMPTS = RUNS / "prompts"
GRPO_CONFIG = ROOT / "configs/grpo_transfer.yaml"
SYNC_SECONDS = 60
EVAL_BATCH_SIZE = 16
MAX_COMMITTED_BYTES = 20_000_000
SKILL_CONDITIONS = ["test_relevant", "test_relevant_3", "test_all_skills"]
# The same skills above the no-skill prompt, so that the skill text is the only change.
PLAIN_CONDITIONS = ["test_relevant_plain", "test_relevant_3_plain"]
NOCHECK_CONDITIONS = ["test_relevant_plain_nocheck", "test_placebo_plain_nocheck"]


def evals(model: str, prompt_files: list[str], adapter: str | None = None) -> list[dict]:
    """Return one full evaluation per prompt file, each named after its file."""
    adapter_spec = {"adapter": adapter} if adapter else {}
    return [{"name": p, "model": model, "prompts": p, **adapter_spec} for p in prompt_files]


# An eval's "adapter" is a release asset name, or "trained" for the adapter this job trains.
JOBS = {
    # Two short GRPO steps and eight short answers: every code path in a few minutes.
    "smoke": {
        "train": {
            "prompts": "train_no_skill",
            "max_steps": 2,
            "overrides": {
                "save_steps": 1,
                "gradient_accumulation_steps": 2,
                "max_completion_length": 128,
            },
        },
        "evals": [
            {
                "name": "base",
                "model": "0.8B",
                "prompts": "test_no_skill",
                "limit": 8,
                "max_new_tokens": 256,
            },
            {
                "name": "trained",
                "model": "0.8B",
                "adapter": "trained",
                "prompts": "test_no_skill",
                "limit": 8,
                "max_new_tokens": 256,
            },
        ],
    },
    "eval-0.8b": {
        "evals": [{"name": "test_no_skill", "model": "0.8B", "prompts": "test_no_skill"}]
    },
    "eval-2b": {"evals": [{"name": "test_no_skill", "model": "2B", "prompts": "test_no_skill"}]},
    "eval-4b": {"evals": [{"name": "test_no_skill", "model": "4B", "prompts": "test_no_skill"}]},
    "rl-noskill": {
        "train": {"prompts": "train_no_skill", "max_steps": 60},
        "evals": [
            {
                "name": "test_no_skill",
                "model": "0.8B",
                "adapter": "trained",
                "prompts": "test_no_skill",
            },
        ],
    },
    # The same 558 questions in the same order as rl-noskill, each listing its group's skill
    # among 3 training-side distractors.
    "rl-skill": {
        "train": {"prompts": "train_relevant_3", "max_steps": 60},
        "evals": evals(
            "0.8B",
            ["test_relevant_3", "test_no_skill", "test_relevant", "test_all_skills"],
            "trained",
        ),
    },
    # rl-skill again, keeping a checkpoint every 10 steps for a validation curve. The test evals
    # check that the rerun reproduces rl-skill; saving more often does not change training.
    "rl-skill-curve": {
        "train": {
            "prompts": "train_relevant_3",
            "max_steps": 60,
            "overrides": {"save_steps": 10},
            "keep_checkpoints": True,
        },
        "evals": evals("0.8B", ["test_relevant_3", "test_no_skill"], "trained"),
    },
    # The same code paths as rl-skill-curve in a few minutes: keep both checkpoints, then
    # evaluate the first one from the release.
    "smoke-curve": {
        "train": {
            "prompts": "train_relevant_3",
            "max_steps": 2,
            "overrides": {
                "save_steps": 1,
                "gradient_accumulation_steps": 2,
                "max_completion_length": 128,
            },
            "keep_checkpoints": True,
        },
        "evals": [
            {
                "name": "checkpoint-1",
                "model": "0.8B",
                "adapter": "smoke-curve--checkpoint-1.tar",
                "prompts": "test_relevant_3",
                "limit": 8,
                "max_new_tokens": 256,
            },
        ],
    },
    "skills-0.8b": {"evals": evals("0.8B", SKILL_CONDITIONS)},
    "skills-2b": {"evals": evals("2B", SKILL_CONDITIONS)},
    "skills-4b": {
        "evals": [
            *evals("4B", SKILL_CONDITIONS[:2]),
            # 4B ran out of the L4's memory on these 9.7k-token prompts at batch 8 (prefill).
            {**evals("4B", SKILL_CONDITIONS[2:])[0], "batch_size": 4},
        ]
    },
    "skills-rl-noskill": {
        "evals": evals("0.8B", SKILL_CONDITIONS, "rl-noskill--final_adapter.tar")
    },
    "plain-0.8b": {"evals": evals("0.8B", PLAIN_CONDITIONS)},
    "plain-2b": {"evals": evals("2B", PLAIN_CONDITIONS)},
    # Another cluster's skill in the same plain format, to test whether skill content helps.
    "placebo-0.8b": {"evals": evals("0.8B", ["test_placebo_plain"])},
    "placebo-2b": {"evals": evals("2B", ["test_placebo_plain"])},
    # The plain relevant and placebo conditions without the skills' "Pitfalls and check" field.
    "nocheck-0.8b": {"evals": evals("0.8B", NOCHECK_CONDITIONS)},
    "nocheck-2b": {"evals": evals("2B", NOCHECK_CONDITIONS)},
}


def push(branch: str, attempts: int = 3) -> None:
    """Rebase onto the remote branch and push, retrying when another job pushes in between."""
    for attempt in range(1, attempts + 1):
        try:
            git("pull", "-q", "--rebase", "--autostash", "origin", branch, cwd=ROOT)
            git("push", "-q", "origin", f"HEAD:{branch}", cwd=ROOT)
            return
        except subprocess.CalledProcessError:
            if attempt == attempts:
                raise
            time.sleep(10)


def sync(job_dir: Path, strict: bool) -> None:
    """Commit this job's folder, rebase onto other jobs' pushes, and push.

    Failures are only reported unless strict, so a network blip never stops a running job.
    """
    try:
        for path in job_dir.rglob("*"):
            if path.is_file() and path.stat().st_size > MAX_COMMITTED_BYTES:
                raise ValueError(f"Refusing to commit a large file: {path}")
        relative = str(job_dir.relative_to(ROOT))
        git("add", "--", relative, cwd=ROOT)
        staged = git("diff", "--cached", "--name-only", cwd=ROOT, capture=True).stdout
        if staged.strip():
            git("commit", "-q", "-m", f"Record ablation job {job_dir.name}", cwd=ROOT)
        branch = git("rev-parse", "--abbrev-ref", "HEAD", cwd=ROOT, capture=True).stdout.strip()
        push(branch)
    except (subprocess.CalledProcessError, ValueError) as error:
        if strict:
            raise
        print(f"Sync pending, files kept locally: {type(error).__name__}: {error}", flush=True)


def run(command: list[object], job_dir: Path, push: bool) -> None:
    """Run a step as a subprocess, syncing results every minute while it runs."""
    command = [str(part) for part in command]
    print("$", " ".join(command), flush=True)
    process = subprocess.Popen(command, cwd=ROOT)
    try:
        while True:
            try:
                code = process.wait(timeout=SYNC_SECONDS)
                break
            except subprocess.TimeoutExpired:
                if push:
                    sync(job_dir, strict=False)
    except BaseException:
        process.terminate()
        process.wait()
        raise
    finally:
        if push:
            sync(job_dir, strict=False)
    if code:
        raise subprocess.CalledProcessError(code, command)


def train(name: str, spec: dict, job_dir: Path, model_dir: Path, push: bool) -> None:
    """Train GRPO with the job's prompts, mirroring checkpoints to the release."""
    config = yaml.safe_load(GRPO_CONFIG.read_text())
    config["trainer"].update(spec.get("overrides", {}))
    train_dir = job_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    config_path = train_dir / "grpo_config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    run(
        [
            sys.executable,
            "experiments/train_grpo.py",
            "--config",
            config_path,
            "--output-dir",
            train_dir,
            "--max-steps",
            spec["max_steps"],
            "--checkpoint-root",
            model_dir / name,
            "--prompts",
            PROMPTS / f"{spec['prompts']}.jsonl",
            "--release-prefix",
            name,
            *(["--keep-checkpoints"] if spec.get("keep_checkpoints") else []),
        ],
        job_dir,
        push,
    )


def evaluate(name: str, spec: dict, job_dir: Path, model_dir: Path, push: bool) -> None:
    """Evaluate one model and prompt file, fetching its adapter from the release if it has one."""
    command = [
        sys.executable,
        "experiments/evaluate_transfer.py",
        "--prompts",
        PROMPTS / f"{spec['prompts']}.jsonl",
        "--model",
        spec["model"],
        "--output-dir",
        job_dir / spec["name"],
        "--batch-size",
        spec.get("batch_size", EVAL_BATCH_SIZE),
    ]
    for option in ("limit", "max_new_tokens"):
        if option in spec:
            command += [f"--{option.replace('_', '-')}", spec[option]]
    if "adapter" in spec:
        from self_derived_skills import github_release

        asset = f"{name}--final_adapter.tar" if spec["adapter"] == "trained" else spec["adapter"]
        # An asset "<prefix>--<dir>.tar" unpacks to <dir>: final_adapter or checkpoint-<step>.
        directory = asset.removesuffix(".tar").split("--", 1)[1]
        parent = model_dir / "downloaded" / asset.removesuffix(".tar")
        if not (parent / directory).exists():
            parent.mkdir(parents=True, exist_ok=True)
            if not github_release.download_directory(asset, parent, parent):
                raise FileNotFoundError(f"Release asset {asset} does not exist")
        command += ["--adapter", parent / directory, "--adapter-name", asset]
    run(command, job_dir, push)


def main() -> None:
    """Run every step of one job, then push its final results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=sorted(JOBS))
    parser.add_argument("--model-dir", type=Path, default=ROOT.parent / "ablation-models")
    parser.add_argument("--no-push", action="store_true", help="Keep results local")
    args = parser.parse_args()

    job = JOBS[args.job]
    job_dir = RUNS / args.job
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "job.json").write_text(json.dumps(job, indent=2) + "\n")
    if "train" in job:
        train(args.job, job["train"], job_dir, args.model_dir, not args.no_push)
    for spec in job["evals"]:
        evaluate(args.job, spec, job_dir, args.model_dir, not args.no_push)
    if not args.no_push:
        sync(job_dir, strict=True)
    print(f"Job {args.job} finished; results are in {job_dir.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
