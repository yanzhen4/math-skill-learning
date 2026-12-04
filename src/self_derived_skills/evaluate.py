"""Evaluate a model on MATH problems with one greedy attempt per problem."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from common.inference import generate_completions as generate_completions
from self_derived_skills.data import MathProblem
from self_derived_skills.metrics import append_results, load_results
from self_derived_skills.prompts import build_math_messages
from self_derived_skills.reward import math_reward


def generate_and_score(
    model: Any,
    tokenizer: Any,
    problems: Sequence[MathProblem],
    template_kwargs: dict[str, Any],
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    """Generate one greedy completion per problem and score it with the training reward."""
    messages = [build_math_messages(problem.problem) for problem in problems]
    completions = generate_completions(
        model, tokenizer, messages, template_kwargs, max_new_tokens, do_sample=False
    )
    return [
        {
            "problem_id": problem.problem_id,
            "level": problem.level,
            "subject": problem.subject,
            "correct": math_reward(completion["completion"], problem.answer) == 1.0,
            **completion,
        }
        for problem, completion in zip(problems, completions, strict=True)
    ]


def evaluate_problems(
    model: Any,
    tokenizer: Any,
    problems: Sequence[MathProblem],
    results_path: Path,
    template_kwargs: dict[str, Any],
    max_new_tokens: int,
    batch_size: int,
) -> list[dict[str, Any]]:
    """Evaluate every problem, saving after each batch so that an interrupted run can resume."""
    completed = {result["problem_id"] for result in load_results(results_path)}
    remaining = [problem for problem in problems if problem.problem_id not in completed]
    print(f"{len(completed)} problems already done, {len(remaining)} remaining", flush=True)

    for start in range(0, len(remaining), batch_size):
        batch = remaining[start : start + batch_size]
        results = generate_and_score(model, tokenizer, batch, template_kwargs, max_new_tokens)
        append_results(results_path, results)
        print(f"Evaluated {start + len(batch)} of {len(remaining)}", flush=True)

    results = load_results(results_path)
    if {result["problem_id"] for result in results} != {p.problem_id for p in problems}:
        raise ValueError(f"{results_path} does not cover exactly the requested problems")
    return results
