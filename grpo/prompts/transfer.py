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


def render_skill(skill: dict[str, Any], with_check: bool = True) -> str:
    """Render a skill as plain text, with its procedure as a numbered list.

    `with_check=False` leaves out the "Pitfalls and check" field, to test whether the skill's own
    check makes models doubt correct answers.
    """
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(skill["procedure"], 1))
    text = f"{skill['name']}\nWhen to use: {skill['when_to_use']}\nProcedure:\n{steps}"
    return f"{text}\nPitfalls and check: {skill['pitfall_check']}" if with_check else text


def skill_prompt_rows(
    questions: Sequence[dict[str, Any]],
    skills: dict[str, dict[str, Any]],
    group_key: str,
    num_distractors: int | None,
    plain: bool = False,
    with_check: bool = True,
) -> list[dict[str, Any]]:
    """Return prompt rows that list the question's own skill among shuffled distractors.

    The default format is phase 2's: the student prompt, the problem, then candidates S1, S2, ...
    With `plain`, the skills are instead put above the no-skill MATH prompt as tips, so that the
    skill text is the only difference from the no-skill condition. Distractors are other skills of
    the same side; None lists every skill. Each question has its own seeded draw and order, the
    same in both formats, so the files are reproducible and the relevant position varies.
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
        if plain:
            messages = build_math_messages(
                question["problem"], [render_skill(skills[g], with_check) for g in groups]
            )
        else:
            candidates = "\n\n".join(
                f"S{i}: {render_skill(skills[group], with_check)}"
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


def placebo_prompt_rows(
    questions: Sequence[dict[str, Any]],
    skills: dict[str, dict[str, Any]],
    group_key: str,
    with_check: bool = True,
) -> list[dict[str, Any]]:
    """Return plain-format rows that show one seeded skill from another group, never the own one.

    This is the placebo for the plain relevant-skill condition: the prompt changes the same way,
    but the skill does not belong to the question's cluster.
    """
    rows = []
    for question in questions:
        others = sorted(set(skills) - {question[group_key]})
        placebo = random.Random(f"230:placebo:{question['problem_id']}").choice(others)
        rows.append(
            {
                **{k: v for k, v in question.items() if k != "problem"},
                "candidate_groups": [placebo],
                "relevant_skill": None,
                "messages": build_math_messages(
                    question["problem"], [render_skill(skills[placebo], with_check)]
                ),
            }
        )
    return rows
