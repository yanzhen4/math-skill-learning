"""Versioned candidate rendering and seeded training prompts for OPD."""

import random

CANDIDATES = "\n\nCandidate skills:\n"
INSTRUCTION = " Choose one applicable skill from the candidates and use it to solve the problem."


def format_skill(skill, index=1):
    """Render one skill as an `S<index>:` candidate block."""
    procedure = skill["procedure"]
    if isinstance(procedure, list):
        procedure = "\n".join(f"{i}. {step}" for i, step in enumerate(procedure, 1))
    return (
        f"S{index}: {skill['name']}\nWhen to use: {skill['when_to_use']}\n"
        f"Procedure:\n{procedure}\nPitfall/check: {skill['pitfall_check']}"
    )


def message(row):
    """Return the text of a row's single user message."""
    (msg,) = row["messages"]
    assert msg["role"] == "user"
    return msg["content"]


def validate_pair(plain, injected, expected):
    """Check that a skill prompt is the plain prompt plus the instruction and expected skills."""
    prefix, candidates = injected.split(CANDIDATES)
    assert prefix.replace(INSTRUCTION, "", 1) == plain
    assert candidates.strip() == "\n\n".join(expected).strip()


def build_four_skill_rows(rows, train_skills, eval_skills):
    """Add one relevant skill and three training-side distractors to each question."""
    # Freeze distractors per problem ID, drawing only from the same training-side library.
    distractor_groups = sorted(train_skills)
    four_skill_rows = []
    for plain in rows:
        group = plain["group_id"]
        rng = random.Random(f"230:{plain['problem_id']}")
        chosen = rng.sample([other for other in distractor_groups if other != group], 3)
        chosen.insert(rng.randrange(4), group)
        assert len(set(chosen)) == 4 and not set(chosen).intersection(eval_skills)
        candidates = [format_skill(train_skills[g], i) for i, g in enumerate(chosen, 1)]
        instruction, problem = message(plain).split("\n\nProblem:\n", 1)
        content = (
            instruction
            + INSTRUCTION
            + "\n\nProblem:\n"
            + problem
            + CANDIDATES
            + "\n\n".join(candidates)
        )
        four_skill_rows.append(dict(plain, messages=[dict(role="user", content=content)]))
    return four_skill_rows
