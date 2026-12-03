#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
venv=${OPD_VENV:-"$PWD/.venv/opd"}
python="$venv/bin/python"
export HF_HOME=${HF_HOME:-"$HOME/.cache/huggingface"}
export HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OPD_OUTPUT_DIR=${OPD_OUTPUT_DIR:-"$PWD/outputs/opd"}
limit=${OPD_ROLLOUT_TOKENS:-2048}
arm=${1:-both}
case "$arm" in
  both) arms=(no_skill one_skill) ;;
  no_skill|one_skill) arms=("$arm") ;;
  *) printf 'Usage: %s [both|no_skill|one_skill]\n' "$0" >&2; exit 2 ;;
esac
"$python" opd/verify.py
for setting in "${arms[@]}"; do
  "$python" -u opd/train.py --arm "$setting" --rollout-tokens "$limit"
  "$python" -u opd/evaluate.py --arm "$setting" --rollout-tokens "$limit"
done
if [[ "$arm" == both ]]; then
  "$python" opd/evaluate.py --rollout-tokens "$limit" --summarize
fi
