"""No-skill math prompt used by the frozen GRPO datasets."""

MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def build_math_messages(problem: str) -> list[dict[str, str]]:
    """Ask for a step-by-step math solution with a boxed final answer."""
    return [{"role": "user", "content": f"{problem}\n\n{MATH_INSTRUCTION}"}]
