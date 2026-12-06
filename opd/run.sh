#!/usr/bin/env bash
# Train and evaluate OPD for one arm or all three:
#   bash opd/run.sh [all|no_skill|one_skill|four_skills]
# Each arm trains to the end, then is evaluated at its reported checkpoint (opd/settings.py).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python="${OPD_VENV:-"$PWD/.venv/opd"}/bin/python"
export HF_HUB_OFFLINE=1
export OPD_OUTPUT_DIR=${OPD_OUTPUT_DIR:-"$PWD/output/opd"}
arm=${1:-all}
case "$arm" in
  all) arms=(no_skill one_skill four_skills) ;;
  no_skill|one_skill|four_skills) arms=("$arm") ;;
  *) printf 'Usage: %s [all|no_skill|one_skill|four_skills]\n' "$0" >&2; exit 2 ;;
esac
"$python" -m opd.verify
for setting in "${arms[@]}"; do
  "$python" -u -m opd.train --arm "$setting"
  "$python" -u -m opd.evaluate --arm "$setting"
done
if [[ "$arm" == all ]]; then
  "$python" -m opd.evaluate --arm all --summarize
fi
