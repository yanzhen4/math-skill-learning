"""Use TRL to reconstruct the GRPO training problem order."""

from itertools import islice

from trl.trainer.utils import RepeatSampler


def grpo_problem_order(
    num_problems: int, problems_per_step: int, num_steps: int, seed: int
) -> list[int]:
    """Return the dataset indices that GRPO samples over num_steps, in order.

    This asks TRL's own sampler. Its order depends only on the dataset size and seed, so a longer
    run extends a shorter one, and adding skills to the prompts does not change the problems drawn.
    """
    needed = problems_per_step * num_steps
    sampler = RepeatSampler(
        range(num_problems), mini_repeat_count=1, batch_size=problems_per_step, seed=seed
    )
    order = list(islice(sampler, needed))
    if len(order) != needed:
        raise ValueError(f"{num_steps} steps need more than one pass over {num_problems} problems")
    return order
