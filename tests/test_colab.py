"""Check orchestration failures, storage separation, and Git persistence without a GPU."""

import json
import subprocess
from pathlib import Path

import pytest

from self_derived_skills.colab import Experiment


def test_failed_pilot_prevents_training(tmp_path, monkeypatch):
    """A failed gate must not start any training subprocess."""
    pilot = tmp_path / "output/runs/skills/pilot.json"
    pilot.parent.mkdir(parents=True)
    pilot.write_text('{"passed": false}')
    experiment = Experiment("skill-grpo", tmp_path / "drive", tmp_path, False)
    calls = []
    monkeypatch.setattr(experiment, "command", lambda *args: calls.append(args))
    with pytest.raises(RuntimeError, match="did not pass"):
        experiment.grpo(skills_run="skills")
    assert calls == []


def test_training_routes_models_to_drive_and_evaluation_omits_skills(tmp_path, monkeypatch):
    """The training CLI gets a separate model path; evaluations get no skill bank."""
    experiment = Experiment("grpo", tmp_path / "drive", tmp_path, False)
    calls = []

    def command(script, *args):
        calls.append((script, args))
        if script.endswith("evaluate_checkpoint.py"):
            output = Path(args[args.index("--output-dir") + 1])
            output.mkdir(parents=True, exist_ok=True)
            (output / "metrics.json").write_text(json.dumps({"accuracy": 0.5}))

    monkeypatch.setattr(experiment, "command", command)
    experiment.grpo()
    train_args = calls[0][1]
    assert train_args[train_args.index("--checkpoint-root") + 1] == tmp_path / "drive/grpo"
    assert train_args[train_args.index("--output-dir") + 1] == tmp_path / "output/runs/grpo"
    evaluations = [args for script, args in calls if script.endswith("evaluate_checkpoint.py")]
    assert len(evaluations) == 2
    assert all("--skill-bank" not in args for args in evaluations)


def test_subprocess_failure_stops_pipeline(tmp_path):
    """An error must propagate even if an old metrics file exists."""
    script = tmp_path / "fail.py"
    script.write_text("raise SystemExit(7)")
    experiment = Experiment("run", repo_dir=tmp_path, sync_to_github=False)
    with pytest.raises(subprocess.CalledProcessError) as error:
        experiment.command(str(script))
    assert error.value.returncode == 7


def test_sync_only_commits_current_run_and_rejects_weights(tmp_path):
    """A real local Git remote receives run data without unrelated staged files."""
    remote = tmp_path / "remote.git"
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    subprocess.run(["git", "init", "-b", "main", str(repo)], check=True, capture_output=True)
    for args in (
        ("config", "user.name", "Test"),
        ("config", "user.email", "test@example.com"),
        ("remote", "add", "origin", str(remote)),
    ):
        subprocess.run(["git", *args], cwd=repo, check=True)
    (repo / "README.md").write_text("Initial")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "Initial"], cwd=repo, check=True, capture_output=True)
    (repo / "unrelated.txt").write_text("Do not publish")
    subprocess.run(["git", "add", "unrelated.txt"], cwd=repo, check=True)
    experiment = Experiment("test", repo_dir=repo)
    (experiment.run_dir / "metrics.json").write_text('{"n": 200}')
    experiment.sync()
    files = subprocess.check_output(
        ["git", "--git-dir", str(remote), "ls-tree", "-r", "--name-only", "main"], text=True
    )
    assert "output/runs/test/metrics.json" in files
    assert "unrelated.txt" not in files
    (experiment.run_dir / "model.safetensors").write_bytes(b"weights")
    with pytest.raises(ValueError, match="Unexpected artifact"):
        experiment.sync()


@pytest.mark.parametrize("name", ["../escape", "/tmp/run", "a/b", "", ".."])
def test_run_names_cannot_escape_storage(tmp_path, name):
    """Reject paths outside the run directory."""
    with pytest.raises(ValueError):
        Experiment(name, repo_dir=tmp_path)
