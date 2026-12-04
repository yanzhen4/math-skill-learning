#!/usr/bin/env bash
set -euo pipefail
exec 9>/run/lock/cs230-job.lock
flock -n 9 || { echo 'Another job is active'; exit 1; }
source /opt/cs230/venv/bin/activate
export HF_HOME=/opt/cs230/cache/huggingface
export PYTHONPATH=/opt/cs230/project/src
cd /opt/cs230/project
python scripts/aws/smoke_check.py
python experiments/train_sft.py --data output/runs/sonnet-sft-frozen-v1/train.jsonl --output-dir /opt/cs230/logs/lf-preflight --eval-prompts output/runs/opus-eval50-oracle-skills-v1/eval_prompts.jsonl --prepare-only
python -m pip check
python -m pip freeze > /opt/cs230/logs/pip-freeze.txt
printf 'passed\n' > /opt/cs230/logs/validation.status
