"""Build the versioned skill-transfer prompt variants for GRPO."""

import random
from collections.abc import Sequence
from typing import Any

from grpo.prompts.math import build_math_messages
from sft.prompts.demonstrations import STUDENT_PROMPT


def no_skill_prompt_rows(questions: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return frozen prompt rows that use the plain MATH prompt with no skills."""
    return [
        {
            **{k: v for k, v in question.items() if k != "problem"},
            "messages": build_math_messages(question["problem"]),
        }
        for question in questions
    ]


def render_skill(skill: dict[str, Any]) -> str:
    """Render a skill as plain text with a numbered procedure."""
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(skill["procedure"], 1))
    text = f"{skill['name']}\nWhen to use: {skill['when_to_use']}\nProcedure:\n{steps}"
    return f"{text}\nPitfalls and check: {skill['pitfall_check']}"


def skill_prompt_rows(
    questions: Sequence[dict[str, Any]],
    skills: dict[str, dict[str, Any]],
    group_key: str,
    num_distractors: int | None,
) -> list[dict[str, Any]]:
    """Return prompt rows that list the question's own skill among shuffled distractors.

    Distractors come from the same split. None lists every skill. Each question has a seeded
    draw and order, so the files are reproducible and the relevant position varies.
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
            f"S{i}: {render_skill(skills[group])}"
            for i, group in enumerate(groups, 1)
        )
        content = (
            f"{STUDENT_PROMPT}\n\nProblem:\n{question['problem']}\n\n"
            f"Candidate skills:\n{candidates}"
        )
        messages = [{"role": "user", "content": content}]
        rows.append(
            {
                **{k: v for k, v in question.items() if k != "problem"},
                "candidate_groups": groups,
                "relevant_skill": f"S{groups.index(own) + 1}",
                "messages": messages,
            }
        )
    return rows
