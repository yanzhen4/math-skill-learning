"""Build RL's frozen prompt files from the skill library, and check them against data/.

RL (GRPO) uses its own prompts, different from the SFT and OPD prompts in
data/testing/transfer-266/. The no-skill prompt asks for a step-by-step solution. The skill
prompts first ask the model to pick one skill, then list the relevant skill among distractor
skills from the same split, in a seeded order.

Run from the repository root:

    python -m grpo.build_prompts               # check the 7 files and the manifest in data/
    python -m grpo.build_prompts --output DIR  # write them to DIR instead
"""

import argparse
import hashlib
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from common.io import jsonl, read_rows, sha
from common.paths import ROOT
from common.reward import last_boxed_content

SKILLS = ROOT / "data/skills/v2.jsonl"
SPLIT = ROOT / "data/skills/cluster_split.json"
TRAINING_GROUPS = ROOT / "data/skills/training-groups"
TEST_QUESTIONS = ROOT / "data/testing/transfer-266/test_questions_with_reference.jsonl"
MANIFEST = ROOT / "data/grpo-prompts-manifest.json"

NUM_TEST_QUESTIONS = 266
NUM_TEST_CLUSTERS = 39
NUM_TRAINING_GROUPS = 219
# This reference solution writes "\boxed 9" without braces, so the reward cannot read its answer.
UNSCORABLE_TRAINING_IDS = frozenset({"1d0b0f359e9e7ebe"})
NUM_TRAINING_QUESTIONS = 559 - len(UNSCORABLE_TRAINING_IDS)

MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
SKILL_INSTRUCTION = r"""Solve the math problem using one useful skill from the candidates.
Start with "Selected skill: S#", then "Reason:" and one short sentence explaining applicability.
Apply the chosen skill explicitly in a concise, self-contained solution. Finish with the final answer in \boxed{} and stop. Use only one candidate skill."""  # noqa: E501


def gold_answer(solution: str, problem_id: str) -> str:
    """Return the last boxed answer of a reference solution, failing if there is none."""
    answer = last_boxed_content(solution)
    if not answer:
        raise ValueError(f"No boxed gold answer in the solution of {problem_id}")
    return answer


def load_test_questions() -> list[dict[str, Any]]:
    """Load the 266 test questions with their cluster and gold answer.

    `seen_phase1_grpo` marks the questions that an early no-skill RL run trained on; the source
    file calls it `seen_skill_generation_480`. It is kept because the frozen files contain it.
    """
    rows = read_rows(TEST_QUESTIONS)
    cluster_of = {pid: c["cluster"] for c in json.loads(SPLIT.read_text()) for pid in c["test_ids"]}
    if len(rows) != NUM_TEST_QUESTIONS or {r["problem_id"] for r in rows} != set(cluster_of):
        raise ValueError("Test questions do not match the 39-cluster split")
    questions = []
    for row in rows:
        if row["cluster"] != cluster_of[row["problem_id"]]:
            raise ValueError(f"Cluster label mismatch for {row['problem_id']}")
        questions.append(
            {
                "problem_id": row["problem_id"],
                "cluster": row["cluster"],
                "problem": row["problem"],
                "answer": gold_answer(row["solution"], row["problem_id"]),
                "seen_phase1_grpo": row["seen_skill_generation_480"],
            }
        )
    return questions


def load_training_questions() -> list[dict[str, Any]]:
    """Load the training questions: every training group minus its skill's source question."""
    groups = [
        group
        for name in ("recommended_groups.jsonl", "reserve_groups.jsonl")
        for group in read_rows(TRAINING_GROUPS / name)
    ]
    texts = {
        question["problem_id"]: question
        for cluster in read_rows(TRAINING_GROUPS / "review.jsonl")
        for question in cluster["questions"]
    }
    sources = {s["group_id"]: s["source_id"] for s in read_rows(SKILLS) if s["side"] == "training"}
    if len(groups) != NUM_TRAINING_GROUPS or {g["group_id"] for g in groups} != set(sources):
        raise ValueError("Training groups do not match the training-side skills")

    questions = []
    for group in groups:
        if sources[group["group_id"]] not in group["problem_ids"]:
            raise ValueError(f"Skill source is not in group {group['group_id']}")
        for problem_id in group["problem_ids"]:
            if problem_id == sources[group["group_id"]] or problem_id in UNSCORABLE_TRAINING_IDS:
                continue
            text = texts[problem_id]
            questions.append(
                {
                    "problem_id": problem_id,
                    "group_id": group["group_id"],
                    "problem": text["problem"],
                    "answer": gold_answer(text["solution"], problem_id),
                }
            )
    ids = [q["problem_id"] for q in questions]
    if len(ids) != NUM_TRAINING_QUESTIONS or len(set(ids)) != len(ids):
        raise ValueError(f"Expected {NUM_TRAINING_QUESTIONS} unique training questions")
    return questions


def load_skills(side: str) -> dict[str, dict[str, Any]]:
    """Return the skills of one side ("training" or "evaluation") by group ID."""
    return {s["group_id"]: s["skill"] for s in read_rows(SKILLS) if s["side"] == side}


def no_skill_rows(questions: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return prompt rows that ask for a step-by-step solution with no skills."""
    return [
        {
            **{k: v for k, v in question.items() if k != "problem"},
            "messages": [
                {"role": "user", "content": f"{question['problem']}\n\n{MATH_INSTRUCTION}"}
            ],
        }
        for question in questions
    ]


def render_skill(skill: dict[str, Any]) -> str:
    """Render a skill as plain text with a numbered procedure."""
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(skill["procedure"], 1))
    text = f"{skill['name']}\nWhen to use: {skill['when_to_use']}\nProcedure:\n{steps}"
    return f"{text}\nPitfalls and check: {skill['pitfall_check']}"


def skill_rows(
    questions: Sequence[dict[str, Any]],
    skills: dict[str, dict[str, Any]],
    group_key: str,
    num_distractors: int | None,
) -> list[dict[str, Any]]:
    """Return prompt rows that list the question's own skill among shuffled distractors.

    Distractors come from the same split; None lists every skill. Each question has its own
    seeded draw and order, so the files are reproducible and the relevant skill's position varies.
    """
    rows = []
    for question in questions:
        own = question[group_key]
        others = sorted(set(skills) - {own})
        rng = random.Random(f"230:{question['problem_id']}")
        groups = [
            own,
            *(others if num_distractors is None else rng.sample(others, num_distractors)),
        ]
        rng.shuffle(groups)
        candidates = "\n\n".join(
            f"S{i}: {render_skill(skills[group])}" for i, group in enumerate(groups, 1)
        )
        content = (
            f"{SKILL_INSTRUCTION}\n\nProblem:\n{question['problem']}\n\n"
            f"Candidate skills:\n{candidates}"
        )
        rows.append(
            {
                **{k: v for k, v in question.items() if k != "problem"},
                "candidate_groups": groups,
                "relevant_skill": f"S{groups.index(own) + 1}",
                "messages": [{"role": "user", "content": content}],
            }
        )
    return rows


def build_prompt_files() -> dict[str, str]:
    """Return the text of every prompt file by name, checking that skills cover the questions."""
    test, train = load_test_questions(), load_training_questions()
    if {q["problem_id"] for q in test} & {q["problem_id"] for q in train}:
        raise ValueError("Training and test questions overlap")
    test_skills, train_skills = load_skills("evaluation"), load_skills("training")
    if set(test_skills) != {q["cluster"] for q in test} or len(test_skills) != NUM_TEST_CLUSTERS:
        raise ValueError("Evaluation skills do not match the 39 test clusters")
    rows = {
        "test_no_skill": no_skill_rows(test),
        "train_no_skill": no_skill_rows(train),
        "test_relevant": skill_rows(test, test_skills, "cluster", 0),
        "test_relevant_3": skill_rows(test, test_skills, "cluster", 3),
        "test_all_skills": skill_rows(test, test_skills, "cluster", None),
        "train_relevant_3": skill_rows(train, train_skills, "group_id", 3),
        "train_relevant": skill_rows(train, train_skills, "group_id", 0),
    }
    return {name: jsonl(file_rows) for name, file_rows in rows.items()}


def manifest_text(files: dict[str, str]) -> str:
    """Return the manifest: row counts and hashes, the excluded IDs, and the skill library hash."""
    manifest: dict[str, Any] = {
        name: {"rows": text.count("\n"), "sha256": hashlib.sha256(text.encode()).hexdigest()}
        for name, text in files.items()
    }
    manifest["excluded_training_ids"] = sorted(UNSCORABLE_TRAINING_IDS)
    manifest["skills"] = {"path": str(SKILLS.relative_to(ROOT)), "sha256": sha(SKILLS)}
    return json.dumps(manifest, indent=2) + "\n"


def frozen_path(name: str) -> Path:
    """Return where a prompt file is stored in data/."""
    split = "training" if name.startswith("train_") else "testing"
    return ROOT / "data" / split / "grpo" / f"{name}.jsonl"


def main() -> None:
    """Rebuild every prompt file, then either compare it with data/ or write it to --output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the files here instead of checking")
    output = parser.parse_args().output
    files = build_prompt_files()
    manifest = manifest_text(files)
    if output:
        output.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (output / f"{name}.jsonl").write_text(text)
        (output / "manifest.json").write_text(manifest)
        print(f"Wrote {len(files)} prompt files and manifest.json to {output}")
        return
    changed = [name for name, text in files.items() if frozen_path(name).read_text() != text]
    if MANIFEST.read_text() != manifest:
        changed.append(MANIFEST.name)
    if changed:
        raise SystemExit(f"Rebuilt files differ from data/: {changed}")
    print(f"All {len(files)} prompt files and the manifest match data/.")


if __name__ == "__main__":
    main()
