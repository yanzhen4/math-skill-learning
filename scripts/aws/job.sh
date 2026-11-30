#!/usr/bin/env bash
# Run one experiment; honor the deadline keep-running window, otherwise stop on exit.
set -euo pipefail
if [[ $# == 0 ]]; then echo 'Usage: cs230-job COMMAND [ARGS...]'; exit 2; fi
exec 9>/run/lock/cs230-job.lock
flock -n 9 || { echo 'A CS230 job is already running'; exit 1; }
finish() {
    rc=$?; trap - EXIT; sync
    keep_until=$(cat /etc/cs230/keep-running-until 2>/dev/null || true)
    if [[ "$keep_until" =~ ^[0-9]+$ ]] && (( $(date +%s) < keep_until )); then
        echo 'Job finished; retaining the instance for the authorized deadline window.'
    else
        sudo systemctl poweroff
    fi
    exit "$rc"
}
trap finish EXIT
source /opt/cs230/venv/bin/activate
export HF_HOME=/opt/cs230/cache/huggingface
export WANDB_BASE_URL=https://api.forge.coreweave.com
export WANDB_PROJECT=cs230-self-derived-skills WANDB_ENTITY=prsim
export WANDB_LOG_MODEL=false WANDB_WATCH=false
cd /opt/cs230/project
export PYTHONPATH="$PWD/src"
timeout --signal=TERM --kill-after=120s "${CS230_MAX_SECONDS:-14400}" "$@"
