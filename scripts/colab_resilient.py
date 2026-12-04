"""Run an idempotent remote worker independently of the notebook websocket."""

import base64
import json
import subprocess
import time
from urllib.parse import quote


def read_remote(session, path):
    """Read a remote file with bounded network waits and redacted failures."""
    import requests

    response = requests.get(
        session.url.rstrip("/") + "/api/contents/" + quote(path, safe="/"),
        params={"colab-runtime-proxy-token": session.token, "content": "1"},
        timeout=(10, 30),
    )
    if response.status_code == 404:
        return None
    # Avoid including credential-bearing request URLs in errors.
    if response.status_code != 200:
        raise RuntimeError(f"Remote file read returned HTTP {response.status_code}")
    data = response.json()
    raw = data.get("content", "")
    return base64.b64decode(raw) if data.get("format") == "base64" else raw.encode()


def execute_detached(run_cli, store, session_name, remote, max_seconds, private):
    """Retry only the idempotent launcher; poll durable status through bounded HTTP."""
    worker = private / "worker.py"
    status_path = "/content/cs230-worker-status.json"
    worker.write_text(
        "import fcntl, json, os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "lock = open('/content/cs230-worker.lock', 'w')\n"
        "try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "except BlockingIOError: sys.exit(0)\n"
        f"status = Path({status_path!r})\n"
        "if status.exists() and json.loads(status.read_text()).get('state') == 'finished':\n"
        "    sys.exit(0)\n"
        "def report(state, code=None):\n"
        "    tmp = status.with_suffix('.tmp')\n"
        "    tmp.write_text(json.dumps({'state': state, 'exit_code': code, 'pid': os.getpid()}))\n"
        "    tmp.replace(status)\n"
        "report('running')\n"
        "try:\n"
        "    code = subprocess.run([sys.executable, '/content/cs230-remote.py'], "
        f"timeout={max_seconds}).returncode\n"
        "except subprocess.TimeoutExpired: code = 124\n"
        "except Exception: code = 125\n"
        "report('finished', code)\n"
    )
    run_cli("upload", "-s", session_name, remote, "content/cs230-remote.py", timeout=90)
    run_cli("upload", "-s", session_name, worker, "content/cs230-worker.py", timeout=90)
    launcher = private / "launch.py"
    launcher.write_text(
        "import subprocess, sys\n"
        "with open('/content/cs230-worker.log', 'ab') as log:\n"
        "    subprocess.Popen([sys.executable, '/content/cs230-worker.py'], "
        "stdout=log, stderr=subprocess.STDOUT, start_new_session=True)\n"
        "print('Worker launched', flush=True)\n"
    )
    deadline = time.monotonic() + max_seconds
    launched = False
    last_log = b""
    failures = 0
    for attempt in range(5):
        try:
            run_cli("exec", "-s", session_name, "--timeout", "30", "-f", launcher, timeout=90)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            print(
                f"Launcher connection interrupted; checking durable status ({attempt + 1}/5)",
                flush=True,
            )
        try:
            raw = read_remote(store.get(session_name), "content/cs230-worker-status.json")
        except (OSError, RuntimeError):
            raw = None
        if raw:
            launched = True
            break
        time.sleep(5)
    if not launched:
        raise RuntimeError("Worker failed to start after five bounded connection attempts")
    print("Remote worker confirmed running; monitoring independently of websocket.", flush=True)
    while time.monotonic() < deadline:
        try:
            session = store.get(session_name)
            raw = read_remote(session, "content/cs230-worker-status.json")
            log = read_remote(session, "content/cs230-worker.log") or b""
            (private / "remote.log").write_bytes(log)
            if log != last_log:
                print(log[len(last_log) :].decode(errors="replace"), end="", flush=True)
                last_log = log
            if raw is None:
                raise RuntimeError("Remote worker status disappeared")
            status = json.loads(raw)
            # Persist partial answers locally so a lost VM does not lose completed work.
            run_name = private.name
            results = read_remote(
                session, f"content/cs230-project/output/runs/{run_name}/results.jsonl"
            )
            if results:
                destination = private.parent.parent / "output/runs" / run_name
                destination.mkdir(parents=True, exist_ok=True)
                tmp = destination / "results.jsonl.tmp"
                # Only commit complete JSONL lines during a concurrent remote append.
                complete = results[: results.rfind(b"\n") + 1]
                for line in complete.splitlines():
                    json.loads(line)
                tmp.write_bytes(complete)
                tmp.replace(destination / "results.jsonl")
            (private / "remote_status.json").write_text(json.dumps(status, indent=2))
            failures = 0
            if status.get("state") == "finished":
                if status["exit_code"]:
                    raise subprocess.CalledProcessError(status["exit_code"], "remote worker")
                return
        except (OSError, RuntimeError) as error:
            failures += 1
            print(f"Status connection retry {failures}: {type(error).__name__}", flush=True)
            if failures >= 5:
                raise RuntimeError("Remote status unavailable for five checks") from None
        time.sleep(15)
    raise TimeoutError("Remote job reached its time limit")
