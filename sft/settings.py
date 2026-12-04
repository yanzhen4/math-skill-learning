"""SFT settings and the location of the frozen evaluation inputs."""

from common.paths import ROOT

ARMS = ("no_skill", "one_skill", "four_skills")
CONDITIONS = {"no_skill": 0, "one_skill": 1, "four_skills": 4, "all_skills": 39}
EVAL = ROOT / "data" / "transfer-eval"
SEED = 230
