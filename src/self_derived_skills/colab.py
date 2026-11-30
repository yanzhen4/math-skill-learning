"""Shared Colab workflows; experiment data goes to Git, model state to Drive."""

import json
import re
import subprocess
import sys
from pathlib import Path

REPO = "yanzhen4/cs230-self-derived-skills"
DRIVE_FOLDER = "CS230-self-derived-skills-checkpoints"
CREDENTIAL_HELPER = (
    "credential.helper=!f() { echo username=x-access-token; echo password=$GH_TOKEN; }; f"
)


def git(*args: str, cwd: Path | None = None, capture: bool = False) -> subprocess.CompletedProcess:
    """Run Git with the Colab token kept out of URLs and command arguments."""
    return subprocess.run(
        ["git", "-c", CREDENTIAL_HELPER, *args],
        cwd=cwd,
        check=True,
        capture_output=capture,
        text=True,
    )


def validate_run_name(name: str) -> str:
    """Keep run paths inside their configured storage roots."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("Run names must use letters, digits, underscores, dots or hyphens")
    return name


class Experiment:
    """Run checked subprocesses and persist only experiment data to GitHub."""

    def __init__(
        self,
        run_name: str,
        checkpoint_root: Path | None = None,
        repo_dir: Path | None = None,
        sync_to_github: bool = True,
    ) -> None:
        """Configure separate data and model storage for one run."""
        self.repo_dir = (repo_dir or Path.cwd()).resolve()
        self.run_name = validate_run_name(run_name)
        self.run_dir = self.repo_dir / "data" / "runs" / self.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir = checkpoint_root / self.run_name if checkpoint_root else None
        self.sync_to_github = sync_to_github
        self.config = "configs/grpo_math.yaml"

    def sft(
        self,
        data_run: str = "sonnet-sft-480-v1",
        max_steps: int = 60,
        learning_rate: float | None = None,
    ) -> None:
        """Train a supervised adapter from a finished generation run."""
        from self_derived_skills.sft import validate_source_run

        validate_run_name(data_run)
        source = self.repo_dir / "data/runs" / data_run
        validate_source_run(source)
        if self.checkpoint_dir is None:
            raise ValueError("SFT requires a mounted checkpoint directory")
        self.command(
            "experiments/train_sft.py",
            "--data",
            source / "train.jsonl",
            "--output-dir",
            self.run_dir,
            "--checkpoint-root",
            self.checkpoint_dir,
            "--max-steps",
            max_steps,
            *(["--learning-rate", learning_rate] if learning_rate is not None else []),
        )

    def sync(self) -> None:
        """Commit and push this run's text data, retrying any previously unpushed commit."""
        if not self.sync_to_github:
            return
        for path in self.run_dir.rglob("*"):
            if path.is_file() and (
                path.suffix not in {".json", ".jsonl", ".csv", ".md", ".txt"}
                or path.stat().st_size > 90_000_000
                or path.is_symlink()
            ):
                raise ValueError(f"Unexpected artifact in data directory: {path}")
        relative = str(self.run_dir.relative_to(self.repo_dir))
        git("add", "--", relative, cwd=self.repo_dir)
        staged = git(
            "diff", "--cached", "--name-only", "--", relative, cwd=self.repo_dir, capture=True
        ).stdout
        if staged.strip():
            git(
                "commit",
                "-m",
                f"Record experiment {self.run_name}",
                "--",
                relative,
                cwd=self.repo_dir,
            )
        git("push", "origin", "HEAD", cwd=self.repo_dir)

    def command(self, script: str, *args: object) -> None:
        """Run an experiment, checkpointing its data to GitHub once per minute."""
        command = [sys.executable, script, *map(str, args)]
        process = subprocess.Popen(command, cwd=self.repo_dir)
        try:
            while True:
                try:
                    code = process.wait(timeout=60)
                    break
                except subprocess.TimeoutExpired:
                    try:
                        self.sync()
                    except (subprocess.CalledProcessError, ValueError) as error:
                        print(f"Data sync pending; local files retained: {type(error).__name__}")
        except BaseException:
            process.terminate()
            process.wait()
            raise
        finally:
            self.sync()
        if code:
            raise subprocess.CalledProcessError(code, command)

    def evaluate(
        self, split: str, name: str, adapter: Path | None = None, batch_size: int = 16
    ) -> dict:
        """Evaluate a model through the shared CLI and return its saved metrics."""
        output = self.run_dir / name
        args = [
            "--config",
            self.config,
            "--output-dir",
            output,
            "--split",
            split,
            "--batch-size",
            batch_size,
        ]
        if adapter is not None:
            args.extend(["--adapter", adapter])
        self.command("experiments/evaluate_checkpoint.py", *args)
        return json.loads((output / "metrics.json").read_text())

    def baseline_inference(self, batch_size: int = 32, published_score_check: bool = True) -> dict:
        """Evaluate the initial model on dev and MATH-500."""
        results = {
            split: self.evaluate(split, split, batch_size=batch_size)
            for split in ("dev", "math500")
        }
        print(json.dumps(results, indent=2))
        if published_score_check:
            self.command(
                "scripts/published_score_check.py",
                "--output-dir",
                self.run_dir / "published-score-check",
            )
        return results

    def grpo(
        self, max_steps: int = 60, batch_size: int = 16, skills_run: str | None = None
    ) -> dict:
        """Train either GRPO condition and evaluate all available checkpoints without skills."""
        if self.checkpoint_dir is None:
            raise ValueError("Training requires a checkpoint root on Google Drive")
        args = [
            "--config",
            self.config,
            "--output-dir",
            self.run_dir,
            "--checkpoint-root",
            self.checkpoint_dir,
            "--max-steps",
            max_steps,
        ]
        if skills_run:
            skills_dir = self.run_dir.parent / validate_run_name(skills_run)
            pilot = json.loads((skills_dir / "pilot.json").read_text())
            if not pilot["passed"]:
                raise RuntimeError("Skill pilot did not pass; training was not started")
            args.extend(["--skill-bank", skills_dir / "bank" / "global_bank.json"])
        self.command("experiments/train_grpo.py", *args)
        self.evaluate("dev-subset", "evals/step-0", batch_size=batch_size)
        checkpoints = sorted(
            (self.checkpoint_dir / "checkpoints").glob("checkpoint-*"),
            key=lambda path: int(path.name.split("-")[-1]),
        )
        for checkpoint in checkpoints:
            step = checkpoint.name.split("-")[-1]
            self.evaluate("dev-subset", f"evals/step-{step}", checkpoint, batch_size)
        final = self.evaluate(
            "dev", "evals/final-dev", self.checkpoint_dir / "final_adapter", batch_size
        )
        self.command("experiments/summarize_grpo.py", "--run-dir", self.run_dir)
        print(json.dumps(final, indent=2))
        return final

    def skill_pipeline(
        self, max_steps: int = 60, batch_size: int = 4, pilot_problems: int = 200
    ) -> dict:
        """Collect rollouts, build the bank, and run the unchanged pilot gate."""
        if max_steps <= 0 or max_steps % 20 or pilot_problems <= 0 or pilot_problems % 8:
            raise ValueError("Use positive max_steps divisible by 20 and pilot_problems by 8")
        rollouts = self.run_dir / "rollouts"
        bank = self.run_dir / "bank" / "global_bank.json"
        common = ["--config", self.config, "--batch-size", batch_size]
        self.command(
            "experiments/collect_rollouts.py",
            *common,
            "--output-dir",
            rollouts,
            "--max-steps",
            max_steps,
        )
        self.command(
            "experiments/build_skill_bank.py",
            "--config",
            self.config,
            "--rollouts",
            rollouts / "rollouts.jsonl",
            "--output-dir",
            bank.parent,
        )
        for condition in ("no-skills", "with-skills"):
            extra = ["--skill-bank", bank] if condition == "with-skills" else []
            self.command(
                "experiments/collect_rollouts.py",
                *common,
                "--output-dir",
                self.run_dir / "pilot" / condition,
                "--max-steps",
                max_steps + pilot_problems // 8,
                "--skip",
                max_steps * 8,
                *extra,
            )
        self.command(
            "experiments/check_skill_pilot.py",
            "--no-skills",
            self.run_dir / "pilot" / "no-skills",
            "--with-skills",
            self.run_dir / "pilot" / "with-skills",
            "--output",
            self.run_dir / "pilot.json",
        )
        pilot = json.loads((self.run_dir / "pilot.json").read_text())
        print(bank.read_text())
        print(json.dumps(pilot, indent=2))
        return pilot

    def probe(self, max_steps: int = 6) -> dict:
        """Run the GPU probe, with its temporary model state kept on Drive."""
        if self.checkpoint_dir is None:
            raise ValueError("The probe requires model storage on Google Drive")
        self.command(
            "experiments/probe_grpo.py",
            "--config",
            self.config,
            "--output-dir",
            self.run_dir,
            "--checkpoint-root",
            self.checkpoint_dir,
            "--max-steps",
            max_steps,
        )
        result = json.loads((self.run_dir / "probe_summary.json").read_text())
        print(json.dumps(result, indent=2))
        return result


def setup(
    run_name: str, needs_checkpoints: bool = False, training_backend: str = "grpo"
) -> Experiment:
    """Install the GPU stack and mount Drive only for workflows that write model state."""
    import shutil

    if shutil.which("nvidia-smi") is None:
        raise RuntimeError("Select a GPU in Runtime > Change runtime type")
    installer = (
        "scripts/colab_install_sft.sh"
        if training_backend == "llamafactory"
        else "scripts/colab_install.sh"
    )
    subprocess.run(["bash", installer], check=True)
    checkpoint_root = None
    if needs_checkpoints:
        from google.colab import drive

        drive.mount("/content/drive")
        checkpoint_root = Path("/content/drive/MyDrive") / DRIVE_FOLDER
        if not checkpoint_root.is_dir():
            raise FileNotFoundError(f"Checkpoint folder is missing: {checkpoint_root}")
    return Experiment(run_name, checkpoint_root)
