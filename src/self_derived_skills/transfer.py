"""Questions, frozen prompts, and metrics for the cluster skill-transfer ablations."""

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from self_derived_skills.metrics import accuracy_summary
from self_derived_skills.prompts import build_math_messages
from self_derived_skills.reward import last_boxed_content

ROOT = Path(__file__).resolve().parents[2]
EVAL_SPLIT_DIR = ROOT / "data/analysis/skill-transfer-315-v3-one-source"
TRAINING_REVIEW_DIR = ROOT / "data/analysis/training-cluster-quality-v1/full-review"
SKILLS_V2 = ROOT / "data/runs/cluster-skills-quarter-v1/all-skill-reviewed-v2/skills.jsonl"
PROMPTS_DIR = ROOT / "data/runs/ablations/prompts"

NUM_TEST_QUESTIONS = 266
NUM_EVAL_CLUSTERS = 39
NUM_TRAINING_GROUPS = 219
# The reference solution writes "\boxed 9" without braces, so the reward cannot read its answer.
UNSCORABLE_TRAINING_IDS = frozenset({"1d0b0f359e9e7ebe"})
NUM_TRAINING_QUESTIONS = 559 - len(UNSCORABLE_TRAINING_IDS)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON Lines file."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def gold_answer(solution: str, problem_id: str) -> str:
    """Return the last boxed answer of a reference solution, failing if there is none."""
    answer = last_boxed_content(solution)
    if not answer:
        raise ValueError(f"No boxed gold answer in the solution of {problem_id}")
    return answer


def load_test_questions() -> list[dict[str, Any]]:
    """Load the 266 transfer test questions with their cluster and gold answer.

    `seen_phase1_grpo` marks the questions among the 480 that the phase 1 no-skill GRPO run
    trained on; the source file calls this flag `seen_skill_generation_480`.
    """
    rows = read_jsonl(EVAL_SPLIT_DIR / "test_questions_with_reference.jsonl")
    split = json.loads((EVAL_SPLIT_DIR / "cluster_split.json").read_text())
    cluster_of = {pid: c["cluster"] for c in split for pid in c["test_ids"]}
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
    """Load the training-side application questions: each group minus its skill source question."""
    groups = [
        group
        for name in ("recommended_groups.jsonl", "reserve_groups.jsonl")
        for group in read_jsonl(TRAINING_REVIEW_DIR / name)
    ]
    texts = {
        question["problem_id"]: question
        for cluster in read_jsonl(TRAINING_REVIEW_DIR / "review.jsonl")
        for question in cluster["questions"]
    }
    sources = {
        s["group_id"]: s["source_id"] for s in read_jsonl(SKILLS_V2) if s["side"] == "training"
    }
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


def no_skill_prompt_rows(questions: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return frozen prompt rows that use the plain MATH prompt with no skills."""
    return [
        {
            **{k: v for k, v in question.items() if k != "problem"},
            "messages": build_math_messages(question["problem"]),
        }
        for question in questions
    ]


def summarize_transfer(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize accuracy overall, on questions phase 1 GRPO never saw, and averaged per cluster.

    The cluster average weights each cluster equally, because two clusters hold 27% of the test.
    """
    by_cluster = defaultdict(list)
    for result in results:
        by_cluster[result["cluster"]].append(result)
    per_cluster = {name: accuracy_summary(rows) for name, rows in sorted(by_cluster.items())}
    unseen = [result for result in results if not result["seen_phase1_grpo"]]
    return {
        **accuracy_summary(results),
        "unseen_by_phase1_grpo": accuracy_summary(unseen),
        "cluster_macro_accuracy": sum(c["accuracy"] for c in per_cluster.values())
        / len(per_cluster),
        "num_clusters": len(per_cluster),
        "truncated_frac": sum(r["truncated"] for r in results) / len(results),
        "mean_completion_tokens": sum(r["completion_tokens"] for r in results) / len(results),
        "by_cluster": per_cluster,
    }
