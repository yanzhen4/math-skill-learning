"""Verify backend-confirmed cleanup and safe local result recovery."""

import importlib.util
import io
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location("run_colab", Path("scripts/run_colab.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_release_only_stops_owned_session():
    """An unrelated existing session stays active."""
    active = {"ours", "someone-else"}
    calls = []

    def unassign(endpoint):
        calls.append(endpoint)
        active.remove(endpoint)

    client = SimpleNamespace(
        list_assignments=lambda: [SimpleNamespace(endpoint=e) for e in active], unassign=unassign
    )
    runner.release_verified(client, "ours")
    assert active == {"someone-else"}
    assert calls == ["ours"]


def test_failed_release_is_not_reported_as_success(monkeypatch):
    """A backend that keeps the VM allocated causes an explicit cleanup error."""
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    client = SimpleNamespace(
        list_assignments=lambda: [SimpleNamespace(endpoint="ours")], unassign=lambda _: None
    )
    with pytest.raises(RuntimeError, match="could not be verified"):
        runner.release_verified(client, "ours")


def test_release_retries_transient_failure(monkeypatch):
    """Temporary API failure is retried before returning a verified result."""
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    active = {"ours"}
    attempts = []

    def unassign(endpoint):
        attempts.append(endpoint)
        if len(attempts) == 1:
            raise ConnectionError("temporary")
        active.remove(endpoint)

    client = SimpleNamespace(
        list_assignments=lambda: [SimpleNamespace(endpoint=e) for e in active], unassign=unassign
    )
    runner.release_verified(client, "ours")
    assert len(attempts) == 2
    assert not active


@pytest.mark.parametrize(
    "name", ["../escape.json", "output/runs/other/result.json", "output/runs/test/model.bin"]
)
def test_result_archive_rejects_other_paths(tmp_path, monkeypatch, name):
    """A remote archive cannot overwrite other runs or introduce model binaries."""
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    archive_path = tmp_path / "output.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        item = tarfile.TarInfo(name)
        item.size = 2
        archive.addfile(item, io.BytesIO(b"{}"))
    with pytest.raises(ValueError):
        runner.collect_results(archive_path, "test")


def test_result_archive_recovers_json(tmp_path, monkeypatch):
    """Only the requested run's text output is recovered."""
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    archive_path = tmp_path / "output.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        item = tarfile.TarInfo("output/runs/test/result.json")
        item.size = 2
        archive.addfile(item, io.BytesIO(b"{}"))
    runner.collect_results(archive_path, "test")
    assert (tmp_path / "output/runs/test/result.json").read_text() == "{}"


@pytest.mark.parametrize("reuse", [False, True])
def test_upload_failure_still_releases_new_gpu(tmp_path, monkeypatch, reuse):
    """Failure before execution must release the newly allocated VM in main's finally block."""
    import sys
    import types

    active = set()
    removed = []
    endpoint = "job-endpoint"
    info = SimpleNamespace(
        token="test-token", url="https://example.invalid", expires_at=lambda: None
    )

    def assign(*args, **kwargs):
        assert not reuse, "Reusing a runtime must not allocate another GPU"
        active.add(endpoint)
        return SimpleNamespace(endpoint=endpoint, runtime_proxy_info=info)

    client = SimpleNamespace(
        list_assignments=lambda: [
            SimpleNamespace(endpoint=e, runtime_proxy_info=info) for e in active
        ],
        assign=assign,
        unassign=lambda e: active.remove(e),
    )
    store = SimpleNamespace(add=lambda s: None, remove=lambda n: removed.append(n))
    fake_state = SimpleNamespace(client=client, store=store)
    fake_common = types.ModuleType("colab_cli.common")
    fake_common.State = lambda: fake_state
    fake_session = types.ModuleType("colab_cli.commands.session")
    fake_session.resolve_runtime_options = lambda *a, **kw: (
        SimpleNamespace(value="GPU"),
        SimpleNamespace(value="T4"),
        None,
    )
    fake_storage = types.ModuleType("colab_cli.state")
    fake_storage.SessionState = lambda **kw: SimpleNamespace(**kw)
    for name, module in {
        "colab_cli.common": fake_common,
        "colab_cli.commands.session": fake_session,
        "colab_cli.state": fake_storage,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "CONFIG", tmp_path / "sessions.json")
    monkeypatch.setattr(runner, "make_snapshot", lambda p: p.write_bytes(b""))
    monkeypatch.setattr(runner.signal, "signal", lambda *a: None)
    monkeypatch.setattr(runner.signal, "alarm", lambda *a: None)
    monkeypatch.setattr(sys, "argv", ["run_colab.py", "smoke", "--run-name", "test", "--no-push"])
    if reuse:
        active.add(endpoint)
        sys.argv.extend(["--existing-endpoint", endpoint])

    def failed_upload(*args, **kwargs):
        raise ConnectionError("upload failed")

    monkeypatch.setattr(runner, "run_cli", failed_upload)
    previous = Path.cwd()
    try:
        with pytest.raises(ConnectionError, match="upload failed"):
            runner.main()
    finally:
        monkeypatch.chdir(previous)
    assert not active
    assert len(removed) == 1
    import json

    receipt = json.loads((tmp_path / "output/runs/test/local_execution.json").read_text())
    assert receipt["released_verified"] is True
    assert receipt["status"] == "failed"
