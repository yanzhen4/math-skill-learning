#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
venv=${OPD_VENV:-"$PWD/.venv/opd"}
python="$venv/bin/python"
export HF_HOME=${HF_HOME:-"$HOME/.cache/huggingface"}
export HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OPD_OUTPUT_DIR=${OPD_OUTPUT_DIR:-"$PWD/output/opd"}
limit=${OPD_ROLLOUT_TOKENS:-2048}
arm=${1:-both}
case "$arm" in
  both) arms=(no_skill one_skill) ;;
  all) arms=(no_skill one_skill four_skills) ;;
  no_skill|one_skill|four_skills) arms=("$arm") ;;
  *) printf 'Usage: %s [both|all|no_skill|one_skill|four_skills]\n' "$0" >&2; exit 2 ;;
esac
"$python" -m opd.verify
for setting in "${arms[@]}"; do
  if [[ "$setting" == four_skills ]]; then
    "$python" -u -m opd.train --arm "$setting" --rollout-tokens "$limit" --stop-after-step-40
    "$python" -u -m opd.evaluate --arm "$setting" --step 40 --rollout-tokens "$limit"
    "$python" -u -m opd.train --arm "$setting" --rollout-tokens "$limit"
    "$python" -u -m opd.evaluate --arm "$setting" --step 120 --rollout-tokens "$limit"
    continue
  fi
  "$python" -u -m opd.train --arm "$setting" --rollout-tokens "$limit"
  "$python" -u -m opd.evaluate --arm "$setting" --rollout-tokens "$limit"
done
if [[ "$arm" == both || "$arm" == all ]]; then
  "$python" -m opd.evaluate --arm "$arm" --rollout-tokens "$limit" --summarize
fi
