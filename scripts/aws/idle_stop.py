"""Stop this dedicated EC2 worker after 15 minutes without a job or GPU process."""
import fcntl
import json
from pathlib import Path
import subprocess
import time

IDLE_SECONDS = 15 * 60
LOCK = Path('/run/lock/cs230-job.lock')
STATE = Path('/run/cs230-idle-state.json')
KEEP_RUNNING_UNTIL = Path('/etc/cs230/keep-running-until')


def gpu_busy():
    try:
        result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=15)
        return result.returncode == 0 and any(line.strip().isdigit() for line in result.stdout.splitlines())
    except (OSError, subprocess.TimeoutExpired):
        return False


def main():
    now = time.monotonic()
    try:
        keep_until = int(KEEP_RUNNING_UNTIL.read_text().strip())
    except (OSError, ValueError):
        keep_until = 0
    if time.time() < keep_until:
        STATE.write_text(json.dumps({'last_busy_monotonic': now, 'reason': 'deadline_keep_running', 'until_epoch': keep_until}))
        return
    last_busy = now
    if STATE.exists():
        last_busy = json.loads(STATE.read_text())['last_busy_monotonic']
    with LOCK.open('r+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            STATE.write_text(json.dumps({'last_busy_monotonic': now, 'reason': 'active_job'}))
            return
        if gpu_busy():
            STATE.write_text(json.dumps({'last_busy_monotonic': now, 'reason': 'gpu_process'}))
            return
        STATE.write_text(json.dumps({'last_busy_monotonic': last_busy, 'idle_seconds': now-last_busy}))
        if now-last_busy >= IDLE_SECONDS:
            print('CS230 idle timeout reached; stopping EC2, retaining EBS.', flush=True)
            subprocess.run(['systemctl', 'poweroff'], check=True)


if __name__ == '__main__':
    main()
