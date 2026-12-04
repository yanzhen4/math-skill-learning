"""Paths, model revisions, and JSON helpers for the OPD handoff."""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = Path(os.environ.get("OPD_OUTPUT_DIR", ROOT / "outputs" / "opd")).resolve()
TRAIN = HERE / "inputs" / "train"
EVAL = HERE / "inputs" / "eval"
LIBRARY = ROOT / "data/runs/cluster-skills-quarter-v1/all-skill-reviewed-v2/skills.jsonl"

STUDENT = ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17")
TEACHER = ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc")
ARMS = ("no_skill", "one_skill", "four_skills")
CONDITIONS = {"no_skill": 0, "one_skill": 1, "four_skills": 4, "all_skills": 39}
STEPS = (40, 120)
EVAL_TOKENS = 2048
SEED = 230


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write(path, text):
    temp = path.with_name("." + path.name + ".tmp")
    temp.write_text(text)
    temp.replace(path)
