"""Prompt for distilling a skill from sampled attempts."""

# Adapted from NuRL's hint prompt (arXiv 2509.25666, Appendix D). "Problems like this" replaces
# "this problem" because hints are reused across problems, and the last sentence is added so that
# a bank of them fits in every training prompt.
SKILL_INSTRUCTION = (
    "Provide a hint to help a student learn the core concept (e.g. formula, lemma, or necessary "
    "knowledge) needed to solve problems like this. The hint should be concise, to the point, "
    "but high level. Do not include any detailed steps or calculations or the final answer. "
    "Use one sentence."
)


def build_skill_messages(problem: str, correct: str, incorrect: str | None) -> list[dict[str, str]]:
    """Return the chat messages that ask the model to write one skill from its own attempts."""
    parts = [f"Problem:\n{problem}", f"A correct attempt:\n{correct}"]
    if incorrect is not None:
        parts.append(f"An incorrect attempt:\n{incorrect}")
    parts.append(SKILL_INSTRUCTION)
    return [{"role": "user", "content": "\n\n".join(parts)}]
