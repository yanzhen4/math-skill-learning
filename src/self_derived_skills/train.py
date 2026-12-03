"""Load the model and build the GRPO trainer."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from self_derived_skills.data import MathProblem
from self_derived_skills.prompts import build_math_messages
from self_derived_skills.reward import make_grpo_reward


def load_model_and_tokenizer(model_config: dict[str, str]) -> tuple[Any, Any]:
    """Load the text-only model and its tokenizer at the pinned revision."""
    name, revision = model_config["name"], model_config["revision"]
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=model_config["dtype"]
    )
    return model, tokenizer


def make_train_dataset(problems: Sequence[MathProblem], skills: Sequence[str] = ()) -> Dataset:
    """Build the dataset whose columns TRL and the reward function read."""
    rows = [
        {
            "prompt": build_math_messages(problem.problem, skills),
            "answer": problem.answer,
            "problem_id": problem.problem_id,
        }
        for problem in problems
    ]
    return Dataset.from_list(rows)


def make_prompt_dataset(rows: Sequence[dict[str, Any]]) -> Dataset:
    """Build the TRL dataset from frozen prompt rows, keeping their exact messages."""
    return Dataset.from_list(
        [
            {"prompt": row["messages"], "answer": row["answer"], "problem_id": row["problem_id"]}
            for row in rows
        ]
    )


def build_trainer(
    config: dict[str, Any],
    train_dataset: Dataset,
    model: Any,
    tokenizer: Any,
    output_dir: Path,
    max_steps: int,
    initial_sampled_tokens: int = 0,
) -> GRPOTrainer:
    """Build a LoRA GRPO trainer from a loaded config and a dataset of prompts and answers."""
    args = GRPOConfig(output_dir=str(output_dir), max_steps=max_steps, **config["trainer"])
    return GRPOTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        reward_funcs=make_grpo_reward(args.num_generations, initial_sampled_tokens),
        peft_config=LoraConfig(**config["lora"]),
    )
