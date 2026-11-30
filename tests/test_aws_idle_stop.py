"""Cost protection must preserve active jobs and stop truly idle workers."""
import fcntl
import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def guard(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / 'scripts/aws/idle_stop.py'
    spec = importlib.util.spec_from_file_location('cs230_idle_stop', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.LOCK = tmp_path / 'job.lock'
    module.LOCK.touch()
    module.STATE = tmp_path / 'idle.json'
    module.KEEP_RUNNING_UNTIL = tmp_path / 'keep-running-until'
    monkeypatch.setattr(module.time, 'monotonic', lambda: 2000.)
    monkeypatch.setattr(module, 'gpu_busy', lambda: False)
    monkeypatch.setattr(module.subprocess, 'run', Mock())
    return module


def test_deadline_window_preserves_idle_worker(guard, monkeypatch):
    monkeypatch.setattr(guard.time, 'time', lambda: 10000.)
    guard.KEEP_RUNNING_UNTIL.write_text('11000')
    guard.STATE.write_text(json.dumps({'last_busy_monotonic': 1000.}))
    guard.main()
    guard.subprocess.run.assert_not_called()
    assert json.loads(guard.STATE.read_text())['reason'] == 'deadline_keep_running'


def test_expired_deadline_restores_idle_stop(guard, monkeypatch):
    monkeypatch.setattr(guard.time, 'time', lambda: 10000.)
    guard.KEEP_RUNNING_UNTIL.write_text('9000')
    guard.STATE.write_text(json.dumps({'last_busy_monotonic': 1000.}))
    guard.main()
    guard.subprocess.run.assert_called_once_with(['systemctl', 'poweroff'], check=True)


def test_new_boot_gets_grace_period(guard):
    guard.main()
    guard.subprocess.run.assert_not_called()
    assert json.loads(guard.STATE.read_text())['last_busy_monotonic'] == 2000


def test_idle_deadline_stops_worker(guard):
    guard.STATE.write_text(json.dumps({'last_busy_monotonic': 1000.}))
    guard.main()
    guard.subprocess.run.assert_called_once_with(['systemctl', 'poweroff'], check=True)


def test_live_job_lock_prevents_shutdown(guard):
    guard.STATE.write_text(json.dumps({'last_busy_monotonic': 1000.}))
    with guard.LOCK.open('r+') as job:
        fcntl.flock(job, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard.main()
    guard.subprocess.run.assert_not_called()
    assert json.loads(guard.STATE.read_text())['reason'] == 'active_job'


def test_gpu_process_prevents_shutdown(guard, monkeypatch):
    guard.STATE.write_text(json.dumps({'last_busy_monotonic': 1000.}))
    monkeypatch.setattr(guard, 'gpu_busy', lambda: True)
    guard.main()
    guard.subprocess.run.assert_not_called()
    assert json.loads(guard.STATE.read_text())['reason'] == 'gpu_process'
