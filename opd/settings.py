"""OPD-specific model and run settings."""

import os
from pathlib import Path

from common.paths import OUTPUT, ROOT

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("OPD_OUTPUT_DIR", OUTPUT / "opd")).resolve()
TRAIN = HERE / "inputs" / "train"
EVAL = ROOT / "data" / "transfer-eval"
LIBRARY = ROOT / "output/runs/cluster-skills-quarter-v1/all-skill-reviewed-v2/skills.jsonl"

TEACHER = ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc")
ARMS = ("no_skill", "one_skill", "four_skills")
CONDITIONS = {"no_skill": 0, "one_skill": 1, "four_skills": 4, "all_skills": 39}
STEPS = (40, 120)
EVAL_TOKENS = 2048
SEED = 230
