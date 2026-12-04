"""Plain math and probe prompts used by GRPO."""

from collections.abc import Sequence

PADDING_PROBE_PROBLEM = "Find the area in square feet of a square with a perimeter of 32 feet."
TEMPLATE_PROBE_PROBLEM = "Find x."
EMPTY_THINK_BLOCK = "<think>\n\n</think>\n\n"

MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
SKILL_HEADER = "Here are some general tips that may help:"
def build_math_messages(problem: str, skills: Sequence[str] = ()) -> list[dict[str, str]]:
    """Return the chat messages that ask the model to solve a MATH problem, with optional skills."""
    content = f"{problem}\n\n{MATH_INSTRUCTION}"
    if skills:
        tips = "\n".join(f"- {skill}" for skill in skills)
        content = f"{SKILL_HEADER}\n{tips}\n\n{content}"
    return [{"role": "user", "content": content}]
