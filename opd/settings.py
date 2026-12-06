"""OPD-specific model and run settings."""

import os
from pathlib import Path

from common.paths import OUTPUT, ROOT

OUT = Path(os.environ.get("OPD_OUTPUT_DIR", OUTPUT / "opd")).resolve()
TRAIN = ROOT / "data" / "training" / "opd"
EVAL = ROOT / "data" / "testing" / "transfer-266"
LIBRARY = ROOT / "data/skills/v2.jsonl"

TEACHER = ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc")
ARMS = ("no_skill", "one_skill", "four_skills")
CONDITIONS = {"no_skill": 0, "one_skill": 1, "four_skills": 4, "all_skills": 39}
# The checkpoint reported for each arm. The skill arms stop at 120 updates of 4 prompts (480
# prompts); the no-skill arm's step 121 adds the final update with the last 2 of the 482 prompts.
REPORTED_STEPS = {"no_skill": 121, "one_skill": 120, "four_skills": 120}
ROLLOUT_TOKENS = 2048
EVAL_TOKENS = 2048
SEED = 230
