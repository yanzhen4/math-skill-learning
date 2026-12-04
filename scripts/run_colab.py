"""Run a local project snapshot on Colab, retrieve data, and verify resource release."""

import argparse
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / ".colab-venv/bin/colab"
CONFIG = ROOT / ".colab/sessions.json"
WORKFLOWS = (
    "smoke",
    "baseline-inference",
    "checkpoint-eval",
    "skill-source-eval",
    "teacher-source-eval",
    "baseline-grpo",
    "skill-sft",
    "skill-pipeline",
    "skill-grpo",
    "probe",
)


def release_verified(client, endpoint: str, attempts: int = 3) -> None:
    """Unassign only this job's VM and verify its absence on the backend."""
    last_error = None
    for _ in range(attempts):
        try:
            if endpoint not in {a.endpoint for a in client.list_assignments()}:
                return
            client.unassign(endpoint)
            if endpoint not in {a.endpoint for a in client.list_assignments()}:
                return
        except Exception as error:
            last_error = error
        time.sleep(2)
    raise RuntimeError(f"Resource release could not be verified for {endpoint}") from last_error


def make_snapshot(destination: Path) -> None:
    """Bundle source and text data, including local edits, without credentials or model files."""
    allowed = {"src", "scripts", "experiments", "configs", "data", "requirements",
               "common", "grpo", "opd", "sft", "skill"}
    with tarfile.open(destination, "w:gz") as archive:
        for path in ROOT.rglob("*"):
            relative = path.relative_to(ROOT)
            published_run = relative.parts[:2] == ("output", "runs")
            if not published_run and relative.parts[0] not in allowed and str(relative) not in {
                "pyproject.toml",
                "README.md",
                "uv.lock",
            }:
                continue
            if not path.is_file() or path.is_symlink() or "__pycache__" in path.parts:
                continue
            if path.suffix not in {
                ".py",
                ".sh",
                ".toml",
                ".md",
                ".lock",
                ".json",
                ".jsonl",
                ".yaml",
                ".txt",
            }:
                continue
            archive.add(path, arcname=str(relative), recursive=False)


def collect_results(archive_path: Path, run_name: str) -> None:
    """Accept only regular text files under this run's data directory."""
    prefix = f"output/runs/{run_name}/"
    with tarfile.open(archive_path) as archive:
        for member in archive.getmembers():
            if (
                not member.isfile()
                or not member.name.startswith(prefix)
                or ".." in Path(member.name).parts
                or Path(member.name).suffix not in {".json", ".jsonl", ".txt", ".csv", ".md"}
            ):
                raise ValueError(f"Unexpected result archive entry: {member.name}")
        archive.extractall(ROOT, filter="data")


def run_cli(*args: object, timeout: int = 300) -> None:
    """Invoke the pinned CLI against this project's private session store."""
    process = subprocess.Popen(
        [str(CLI), "--config", str(CONFIG), *map(str, args)], start_new_session=True
    )
    try:
        code = process.wait(timeout=timeout)
        if code:
            raise subprocess.CalledProcessError(code, process.args)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def interrupted(signum, frame) -> None:
    """Turn interrupts and the wall-clock deadline into exceptions that trigger cleanup."""
    raise InterruptedError(f"Job interrupted by signal {signum}")


def main() -> None:
    """Allocate one owned session and always release it before local Git synchronization."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow", choices=WORKFLOWS)
    parser.add_argument("--gpu", default="T4", choices=["T4", "L4", "A100", "H100"])
    parser.add_argument(
        "--existing-endpoint", help="Use this existing runtime and release it after the job"
    )
    parser.add_argument("--run-name")
    parser.add_argument("--max-minutes", type=int)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--max-completion-length", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--revised-skills", action="store_true")
    parser.add_argument("--skills-run", default="skills-seed230")
    parser.add_argument("--sft-data-run", default="sonnet-sft-480-v1")
    parser.add_argument("--adapter-download-manifest", type=Path)
    parser.add_argument("--adapter-run", default="grpo-lr1e-5-60steps-seed230")
    parser.add_argument("--no-push", action="store_true", help="Keep collected results local")
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    from self_derived_skills.colab import Experiment, validate_run_name

    name = validate_run_name(args.run_name or f"{args.workflow}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}")
    validate_run_name(args.sft_data_run)
    validate_run_name(args.skills_run)
    validate_run_name(args.adapter_run)
    max_seconds = (
        args.max_minutes
        if args.max_minutes is not None
        else (10 if args.workflow == "smoke" else 480)
    ) * 60
    if max_seconds <= 0:
        parser.error("--max-minutes must be positive")
    if args.max_completion_length is not None:
        if args.workflow != "teacher-source-eval" or args.max_completion_length <= 0:
            parser.error(
                "--max-completion-length requires teacher-source-eval and a positive value"
            )
    if args.workflow == "teacher-source-eval":
        bank_path = ROOT / "output/runs" / args.skills_run / "bank.json"
        if not bank_path.is_file():
            parser.error("Teacher bank is not frozen; no GPU allocated")
        bank = json.loads(bank_path.read_text())
        entries = bank.get("entries", [])
        n = bank.get("num_skills", 0)
        if not 1 <= n <= 480 or len(entries) != n or len({e["problem_id"] for e in entries}) != n:
            parser.error("Teacher evaluation requires a complete frozen bank; no GPU allocated")
    if args.workflow == "skill-sft":
        from sft.data import validate_source_run

        validate_source_run(ROOT / "output/runs" / args.sft_data_run)
        if args.max_steps <= 0:
            parser.error("--max-steps must be positive")
    if args.workflow == "skill-grpo":
        pilot = json.loads((ROOT / "output/runs" / args.skills_run / "pilot.json").read_text())
        if not pilot["passed"]:
            parser.error("Skill pilot did not pass; no GPU allocated")
    if args.workflow in {"baseline-grpo", "skill-grpo", "skill-pipeline"}:
        if args.max_steps <= 0 or args.max_steps % 20:
            parser.error("--max-steps must be positive and divisible by 20")
    if args.learning_rate is not None:
        if args.workflow != "skill-sft" or not 0 < args.learning_rate < 1:
            parser.error("--learning-rate requires skill-sft and a value between 0 and 1")
    private = ROOT / ".colab" / name
    private.mkdir(parents=True, exist_ok=True)
    private.chmod(0o700)
    source = private / "source.tar.gz"
    make_snapshot(source)
    from colab_cli.commands.session import resolve_runtime_options
    from colab_cli.common import State
    from colab_cli.state import SessionState

    state = State()
    state.config_path = str(CONFIG)
    client = state.client
    # Validate tracking access before reserving a billable GPU.
    wandb_secret = None
    if args.workflow == "skill-sft":
        import netrc
        import requests

        key = os.environ.get("WANDB_API_KEY")
        if not key:
            try:
                credential = netrc.netrc().authenticators("api.forge.coreweave.com")
                key = credential[2] if credential else None
            except (OSError, netrc.NetrcParseError):
                pass
        if not key:
            raise RuntimeError("W&B login required before SFT; run wandb login --relogin")
        response = requests.post(
            "https://api.forge.coreweave.com/graphql", auth=("api", key),
            json={"query": "{ viewer { username } }"}, timeout=30,
        )
        if response.status_code != 200 or not response.json().get("data", {}).get("viewer"):
            raise RuntimeError("W&B authentication failed; run wandb login --relogin")
        if response.json()["data"]["viewer"]["username"] != "yanzhen4_stanford":
            raise RuntimeError("Log in to the Stanford W&B account yanzhen4_stanford before SFT")
        wandb_secret = private / "wandb-auth.json"
        wandb_secret.touch(mode=0o600)
        wandb_secret.chmod(0o600)
        wandb_secret.write_text(json.dumps({"WANDB_API_KEY": key, "WANDB_BASE_URL": "https://api.forge.coreweave.com"}))
    # Authenticate and verify access before reserving compute.
    client.list_assignments()
    session_name = f"cs230-{uuid.uuid4().hex[:10]}"
    variant, accelerator, shape = resolve_runtime_options(args.gpu, None, high_mem=False)
    endpoint = None
    released = False
    job_error = None
    started = time.monotonic()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM):
        signal.signal(sig, interrupted)
    try:
        if args.existing_endpoint:
            matches = [a for a in client.list_assignments() if a.endpoint == args.existing_endpoint]
            if len(matches) != 1:
                raise RuntimeError("Requested existing runtime is no longer available")
            allocation = matches[0]
            print(
                f"Reusing existing {args.gpu}; job {name}; limit {max_seconds // 60} minutes",
                flush=True,
            )
        else:
            print(
                f"Allocating {args.gpu}; job {name}; limit {max_seconds // 60} minutes", flush=True
            )
            allocation = client.assign(
                uuid.uuid4(), variant=variant, accelerator=accelerator, shape=shape
            )
        endpoint = allocation.endpoint
        signal.alarm(max_seconds)
        info = allocation.runtime_proxy_info
        state.store.add(
            SessionState(
                name=session_name,
                endpoint=endpoint,
                token=info.token,
                url=info.url,
                token_expires_at=info.expires_at(),
                variant=variant.value,
                accelerator=accelerator.value,
            )
        )
        # Persist the endpoint before any remote work, for cleanup after a local crash.
        (private / "session.json").write_text(
            json.dumps({"session": session_name, "endpoint": endpoint})
        )
        run_cli("upload", "-s", session_name, source, "content/cs230-source.tar.gz")
        if args.adapter_download_manifest:
            if args.workflow != "checkpoint-eval":
                raise ValueError("Adapter download is only supported for checkpoint-eval")
            run_cli(
                "upload",
                "-s",
                session_name,
                args.adapter_download_manifest.resolve(),
                "content/adapter-download.json",
            )
        if args.workflow in {"baseline-grpo", "skill-grpo", "skill-sft", "probe"} or (
            args.workflow == "checkpoint-eval" and not args.adapter_download_manifest
        ):
            run_cli("drivemount", "-s", session_name, timeout=600)
        if wandb_secret is not None:
            try:
                run_cli("upload", "-s", session_name, wandb_secret, "content/cs230-wandb-auth.json")
            finally:
                wandb_secret.unlink(missing_ok=True)
        command = [
            "python",
            "scripts/colab_job.py",
            args.workflow,
            "--run-name",
            name,
            "--max-steps",
            str(args.max_steps),
            "--batch-size",
            str(args.batch_size),
            "--skills-run",
            args.skills_run,
            "--sft-data-run",
            args.sft_data_run,
            "--adapter-run",
            args.adapter_run,
        ]
        if args.learning_rate is not None:
            command += ["--learning-rate", str(args.learning_rate)]
        if args.revised_skills:
            command += ["--revised-skills"]
        if args.max_completion_length is not None:
            command += ["--max-completion-length", str(args.max_completion_length)]
        if args.adapter_download_manifest:
            command += ["--adapter-download-manifest", "/content/adapter-download.json"]
        remote = private / "remote.py"
        remote.write_text(
            "import os, subprocess, tarfile, json\n"
            "from pathlib import Path\n"
            "root = Path('/content/cs230-project'); root.mkdir(exist_ok=True)\n"
            "with tarfile.open('/content/cs230-source.tar.gz') as archive:\n"
            "    archive.extractall(root, filter='data')\n"
            "os.chdir(root)\n"
            "secret = Path('/content/cs230-wandb-auth.json')\n"
            "if secret.exists():\n"
            "    secret.chmod(0o600)\n"
            "    os.environ.update(json.loads(secret.read_text()))\n"
            "    secret.unlink()\n"
            "for args in [['init'], ['config','user.name','CS230 snapshot'], "
            "['config','user.email','snapshot@localhost'], ['add','.'], "
            "['commit','-qm','Local project snapshot']]:\n"
            "    subprocess.run(['git', *args], check=True, stdout=subprocess.DEVNULL)\n"
            f"subprocess.run({command!r}, check=True)\n"
        )
        try:
            from colab_resilient import execute_detached

            execute_detached(run_cli, state.store, session_name, remote, max_seconds, private)
        finally:
            # Retrieval is bounded; a failed download never prevents resource cleanup.
            try:
                result_archive = private / "results.tar.gz"
                run_cli(
                    "download",
                    "-s",
                    session_name,
                    "content/cs230-results.tar.gz",
                    result_archive,
                    timeout=120,
                )
                collect_results(result_archive, name)
            except Exception as error:
                print(f"Result retrieval failed: {type(error).__name__}", flush=True)
                raise
    except BaseException as error:
        job_error = error
    finally:
        if wandb_secret is not None:
            wandb_secret.unlink(missing_ok=True)
        signal.alarm(0)
        if endpoint is not None:
            print("Releasing Colab GPU...", flush=True)
            try:
                release_verified(client, endpoint)
                released = True
                state.store.remove(session_name)
                print("Verified: this runtime is no longer allocated.", flush=True)
            except Exception as error:
                job_error = error
                print(
                    f"CLEANUP REQUIRED: {CLI} --config {CONFIG} stop -s {session_name}", flush=True
                )
        output = ROOT / "output/runs" / name
        output.mkdir(parents=True, exist_ok=True)
        (output / "local_execution.json").write_text(
            json.dumps(
                {
                    "workflow": args.workflow,
                    "gpu_requested": args.gpu,
                    "session": session_name,
                    "elapsed_seconds": time.monotonic() - started,
                    "released_verified": released,
                    "status": "failed" if job_error else "completed",
                    "error_type": type(job_error).__name__ if job_error else None,
                },
                indent=2,
            )
            + "\n"
        )
    # Sync after release, so a slow or failed Git push never consumes GPU time.
    if not args.no_push:
        try:
            Experiment(name, repo_dir=ROOT).sync()
        except Exception as error:
            print("Results retained locally; GitHub synchronization failed.", flush=True)
            if job_error is None:
                job_error = error
    if job_error:
        raise job_error
    print(f"Complete: output/runs/{name}")


if __name__ == "__main__":
    main()
