"""Check recovery when a launcher disconnects after starting the remote worker."""

import importlib.util
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location("resilient", Path("scripts/colab_resilient.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_lost_launcher_reply_does_not_repeat_job(tmp_path, monkeypatch):
    """A durable finished status is sufficient even if exec reports failure."""
    remote = tmp_path / "remote.py"
    remote.write_text("print(1)")
    calls = []

    def cli(*args, **kwargs):
        calls.append(args)
        if args[0] == "exec":
            raise subprocess.CalledProcessError(1, "cli")

    def read(session, path):
        if path.endswith("results.jsonl"):
            return None
        if path.endswith(".log"):
            return b"finished\n"
        return b'{"state":"finished","exit_code":0}'

    monkeypatch.setattr(runner, "read_remote", read)
    runner.execute_detached(cli, SimpleNamespace(get=lambda _: None), "job", remote, 60, tmp_path)
    assert sum(c[0] == "exec" for c in calls) == 1
    compile((tmp_path / "worker.py").read_text(), "worker", "exec")
    compile((tmp_path / "launch.py").read_text(), "launcher", "exec")


def test_unreachable_startup_has_bounded_retries(tmp_path, monkeypatch):
    """Repeated connection failures return control to the caller's GPU cleanup."""
    remote = tmp_path / "remote.py"
    remote.write_text("print(1)")
    calls = []

    def cli(*args, **kwargs):
        if args[0] == "exec":
            calls.append(kwargs["timeout"])
            raise subprocess.TimeoutExpired("cli", kwargs["timeout"])

    monkeypatch.setattr(runner, "read_remote", lambda *args: None)
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="five bounded"):
        runner.execute_detached(
            cli, SimpleNamespace(get=lambda _: None), "job", remote, 60, tmp_path
        )
    assert calls == [90] * 5
