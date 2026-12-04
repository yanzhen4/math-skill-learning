"""Validate the bundled prompts, labels, and v2 skill provenance offline."""
import json
import random

from common.io import read_rows, sha
from common.paths import STUDENT
from opd.settings import CONDITIONS, EVAL, EVAL_TOKENS, LIBRARY, TRAIN

CANDIDATES = "\n\nCandidate skills:\n"
INSTRUCTION = " Choose one applicable skill from the candidates and use it to solve the problem."


def format_skill(skill, index=1):
    procedure = skill["procedure"]
    if isinstance(procedure, list):
        procedure = "\n".join(f"{i}. {step}" for i, step in enumerate(procedure, 1))
    return (
        f"S{index}: {skill['name']}\nWhen to use: {skill['when_to_use']}\n"
        f"Procedure:\n{procedure}\nPitfall/check: {skill['pitfall_check']}"
    )


def message(row):
    (msg,) = row["messages"]
    assert msg["role"] == "user"
    return msg["content"]


def validate_pair(plain, injected, expected):
    prefix, candidates = injected.split(CANDIDATES)
    assert prefix.replace(INSTRUCTION, "", 1) == plain
    assert candidates.strip() == "\n\n".join(expected).strip()


def verify():
    training_manifest = json.loads((TRAIN / "inputs_manifest.json").read_text())
    eval_manifest = json.loads((EVAL / "manifest.json").read_text())
    assert (eval_manifest["model"], eval_manifest["revision"]) == STUDENT
    assert (eval_manifest["max_new_tokens"], eval_manifest["do_sample"],
            eval_manifest["enable_thinking"]) == (EVAL_TOKENS, False, False)
    assert sha(LIBRARY) == training_manifest["v2_library_sha256"] == eval_manifest["skill_source_sha256"]
    train_skills = {
        row["group_id"]: row["skill"] for row in read_rows(LIBRARY) if row["side"] == "training"
    }
    arms = {}
    for arm in ("no_skill", "one_skill"):
        path = TRAIN / f"{arm}.jsonl"
        assert sha(path) == training_manifest["prompt_sha256"][arm]
        arms[arm] = read_rows(path)
    ids = [row["problem_id"] for row in arms["no_skill"]]
    groups = {row["group_id"] for row in arms["no_skill"]}
    assert len(ids) == len(set(ids)) == training_manifest["questions"] == 482
    assert len(groups) == training_manifest["groups"] == 195
    for plain, injected in zip(arms["no_skill"], arms["one_skill"], strict=True):
        assert set(plain) == set(injected) == {"problem_id", "group_id", "messages"}
        assert (plain["problem_id"], plain["group_id"]) == (injected["problem_id"], injected["group_id"])
        assert CANDIDATES not in message(plain)
        validate_pair(message(plain), message(injected), [format_skill(train_skills[plain["group_id"]])])

    assert sha(EVAL / "skills.jsonl") == eval_manifest["frozen_skills_sha256"]
    eval_skills = {}
    for row in read_rows(EVAL / "skills.jsonl"):
        assert row["side"] == "evaluation"
        eval_skills[row["group_id"]] = row["skill"]
    assert len(eval_skills) == 39 and not groups.intersection(eval_skills)
    # Freeze distractors per problem ID, drawing only from the same training-side library.
    distractor_groups = sorted(train_skills)
    four_skill_rows = []
    for plain in arms["no_skill"]:
        group = plain["group_id"]
        rng = random.Random(f"230:{plain['problem_id']}")
        chosen = rng.sample([other for other in distractor_groups if other != group], 3)
        chosen.insert(rng.randrange(4), group)
        assert len(set(chosen)) == 4 and not set(chosen).intersection(eval_skills)
        candidates = [format_skill(train_skills[g], i) for i, g in enumerate(chosen, 1)]
        instruction, problem = message(plain).split("\n\nProblem:\n", 1)
        content = (
            instruction + INSTRUCTION + "\n\nProblem:\n" + problem + CANDIDATES
            + "\n\n".join(candidates)
        )
        four_skill_rows.append(dict(plain, messages=[dict(role="user", content=content)]))
    four_skills_path = TRAIN / "four_skills.jsonl"
    assert sha(four_skills_path) == training_manifest["prompt_sha256"]["four_skills"]
    arms["four_skills"] = read_rows(four_skills_path)
    assert arms["four_skills"] == four_skill_rows
    label_path = EVAL / "labels.jsonl"
    assert sha(label_path) == eval_manifest["labels_sha256"]
    labels = {row["problem_id"]: row["answer"] for row in read_rows(label_path)}
    assert len(labels) == eval_manifest["questions"] == 266 and not set(ids).intersection(labels)

    conditions = {}
    for condition, count in CONDITIONS.items():
        path = EVAL / f"{condition}_prompts.jsonl"
        assert sha(path) == eval_manifest["prompt_sha256"][condition]
        rows = conditions[condition] = read_rows(path)
        assert [row["problem_id"] for row in rows] == list(labels)
        for row in rows:
            candidates = row["candidate_group_ids"]
            assert len(set(candidates)) == count == len(candidates)
            if count:
                assert row["cluster"] in candidates
    for condition, rows in conditions.items():
        if condition == "no_skill":
            continue
        for plain, injected in zip(conditions["no_skill"], rows, strict=True):
            assert plain["cluster"] == injected["cluster"]
            skills = [format_skill(eval_skills[group], i)
                      for i, group in enumerate(injected["candidate_group_ids"], 1)]
            validate_pair(message(plain), message(injected), skills)
    return arms, conditions, labels, eval_manifest


if __name__ == "__main__":
    verify()
    print("Verified 482 training prompts per arm, the frozen v2 library, and 266 test prompts per condition.")
