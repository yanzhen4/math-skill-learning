"""Compare the three GRPO runs with the untrained 0.8B model on the 266 test questions.

The runs differ only in their training prompts: plain questions (rl-noskill), each question's
own skill among 3 others (rl-skill), or its own skill alone (rl-relevant). Prints accuracy per
test condition, question-by-question comparisons of rl-relevant with every other model, and how
the answers look.

    python grpo/compare_grpo_runs.py
"""

import math
import re
import statistics

from grpo.compare_conditions import accuracy, discordant, load, mcnemar_p

CONDITIONS = ["test_no_skill", "test_relevant", "test_relevant_3", "test_all_skills"]
# Model -> folder of its no-skill evaluation and folder of its skill evaluations.
MODELS = {
    "Before training": ("eval-0.8b", "skills-0.8b"),
    "GRPO, plain questions": ("rl-noskill", "skills-rl-noskill"),
    "GRPO, right skill + 3 others": ("rl-skill", "rl-skill"),
    "GRPO, right skill only": ("rl-relevant", "rl-relevant"),
}
NEW = "GRPO, right skill only"
# The phase 2 instruction line, which answers often copy before a short numbered list.
CONCISE_LINE = "explicitly in a concise, self-contained solution"


def evaluation(model: str, condition: str) -> str:
    """Return the "job/folder" path of one model's evaluation in one test condition."""
    plain, skilled = MODELS[model]
    return f"{plain if condition == 'test_no_skill' else skilled}/{condition}"


def answer_only(completion: str) -> bool:
    """Return whether an answer is only a skill choice, a reason paragraph, and a boxed answer."""
    body = re.sub(r"^\s*Selected skill:.*?\n", "", completion)
    body = re.sub(r"^\s*Reason:.*?(\n\s*\n|\n(?=\\boxed))", "", body, flags=re.S)
    return len(body.split("\\boxed")[0].strip()) < 40


def main() -> None:
    """Print the accuracy, paired comparison, and answer-style tables."""
    print("| Model | " + " | ".join(CONDITIONS) + " |")
    print("|---|" + "---:|" * len(CONDITIONS))
    for model in MODELS:
        cells = []
        for condition in CONDITIONS:
            p = accuracy(load(evaluation(model, condition)))
            cells.append(f"{p:.1%} ± {math.sqrt(p * (1 - p) / 266):.1%}")
        print(f"| {model} | " + " | ".join(cells) + " |")

    print(f"\n| Condition | {NEW} against | Right only in {NEW} | Right only in other | p |")
    print("|---|---|---:|---:|---:|")
    for condition in CONDITIONS:
        new = load(evaluation(NEW, condition))
        for model in MODELS:
            if model != NEW:
                only_new, only_other = discordant(new, load(evaluation(model, condition)))
                p = mcnemar_p(only_new, only_other)
                print(f"| {condition} | {model} | {only_new} | {only_other} | {p:.2g} |")

    print(
        "\n| Condition | Model | Median tokens | Ran out of tokens | Answered without solving "
        "| Copies the concise line |"
    )
    print("|---|---|---:|---:|---:|---:|")
    for condition in CONDITIONS[1:3]:
        for model in MODELS:
            rows = load(evaluation(model, condition)).values()
            tokens = statistics.median(r["completion_tokens"] for r in rows)
            cut = sum(r["truncated"] for r in rows)
            bare = sum(not r["truncated"] and answer_only(r["completion"]) for r in rows)
            concise = sum(CONCISE_LINE in r["completion"] for r in rows)
            print(f"| {condition} | {model} | {tokens:.0f} | {cut} | {bare} | {concise} |")


if __name__ == "__main__":
    main()
