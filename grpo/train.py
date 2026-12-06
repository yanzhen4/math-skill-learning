"""Train Qwen3.5-0.8B with GRPO and LoRA on one frozen prompt file, resuming if interrupted.

The reward is 1 when the last boxed answer is mathematically equivalent to the reference and 0
otherwise. The training settings are in grpo/configs/grpo_transfer.yaml.

Run from the repository root:

    python -m grpo.train --config grpo/configs/grpo_transfer.yaml \
        --prompts data/training/grpo/train_relevant_3.jsonl --max-steps 60 \
        --output-dir output/grpo/four_skills/train --checkpoint-root output/grpo/four_skills/models
"""

import argparse
import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
from transformers.trainer_utils import get_last_checkpoint
from transformers.utils.import_utils import is_flash_linear_attention_available
from trl import GRPOConfig, GRPOTrainer

from common.io import read_rows
from common.reward import math_reward
from grpo.run_record import write_run_record


def summarize_groups(rewards: Sequence[float], num_generations: int) -> dict[str, int]:
    """Count rollout groups that all fail, all pass, or mix the two.

    Only mixed groups give GRPO a learning signal, because equal rewards have zero advantage.
    """
    if len(rewards) % num_generations != 0:
        raise ValueError(f"{len(rewards)} rewards do not form groups of {num_generations}")
    counts = {"all_fail": 0, "all_pass": 0, "mixed": 0}
    for start in range(0, len(rewards), num_generations):
        passes = sum(rewards[start : start + num_generations])
        if passes == 0:
            counts["all_fail"] += 1
        elif passes == num_generations:
            counts["all_pass"] += 1
        else:
            counts["mixed"] += 1
    return counts


def make_reward(num_generations: int, initial_sampled_tokens: int) -> Callable[..., list[float]]:
    """Build TRL's reward function, which also logs group outcomes and total sampled tokens."""
    sampled_tokens = initial_sampled_tokens

    def math_accuracy(
        completions: list[list[dict[str, str]]],
        answer: list[str],
        problem_id: list[str],
        completion_ids: list[list[int]],
        log_metric: Callable[[str, float], None],
        **_: Any,
    ) -> list[float]:
        """Score each completion and log how many groups give GRPO a learning signal."""
        nonlocal sampled_tokens
        for start in range(0, len(problem_id), num_generations):
            if len(set(problem_id[start : start + num_generations])) != 1:
                raise ValueError("Completions are not in consecutive groups per problem")
        rewards = [
            math_reward(completion[0]["content"], gold)
            for completion, gold in zip(completions, answer, strict=True)
        ]
        counts = summarize_groups(rewards, num_generations)
        for name, count in counts.items():
            log_metric(f"groups/{name}_frac", count / sum(counts.values()))
        sampled_tokens += sum(len(ids) for ids in completion_ids)
        log_metric("tokens/sampled_total", sampled_tokens)
        return rewards

    return math_accuracy


class TrainingLogWriter(TrainerCallback):
    """Rewrite the full training log after each logged step, so that it survives a disconnect."""

    def __init__(self, path: Path) -> None:
        """Store the log path."""
        self.path = path

    def on_log(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        """Write the training log."""
        self.path.write_text(json.dumps(state.log_history, indent=1) + "\n")


def sampled_tokens_in_checkpoint(checkpoint: str | None) -> int:
    """Return the cumulative sampled tokens recorded in a checkpoint, or 0 for a new run."""
    if checkpoint is None:
        return 0
    state = json.loads((Path(checkpoint) / "trainer_state.json").read_text())
    logged = [row for row in state["log_history"] if "tokens/sampled_total" in row]
    return int(logged[-1]["tokens/sampled_total"])


def train(args: argparse.Namespace, final_adapter: Path) -> None:
    """Run or resume GRPO training and save the final adapter."""
    config = yaml.safe_load(args.config.read_text())
    save_steps = config["trainer"]["save_steps"]
    if args.max_steps % save_steps != 0:
        raise ValueError(f"max_steps must be a multiple of save_steps ({save_steps})")

    use_gpu = torch.cuda.is_available()
    if use_gpu and not is_flash_linear_attention_available():
        raise RuntimeError("flash-linear-attention is missing, so training would be very slow")
    device_name = torch.cuda.get_device_name(0) if use_gpu else "cpu"

    checkpoint_dir = args.checkpoint_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = get_last_checkpoint(str(checkpoint_dir))
    prompts = {
        "path": str(args.prompts),
        "sha256": hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
    }
    write_run_record(
        args.output_dir, {**config, "max_steps": args.max_steps, "prompts": prompts}, device_name
    )
    print(f"Device: {device_name}. Resuming from: {checkpoint}", flush=True)

    # The seed must be set before the trainer creates the adapter's random initial weights.
    set_seed(config["trainer"]["seed"])
    dataset = Dataset.from_list(
        [
            {"prompt": row["messages"], "answer": row["answer"], "problem_id": row["problem_id"]}
            for row in read_rows(args.prompts)
        ]
    )
    model_config = config["model"]
    name, revision = model_config["name"], model_config["revision"]
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=model_config["dtype"]
    )

    trainer_args = GRPOConfig(
        output_dir=str(checkpoint_dir), max_steps=args.max_steps, **config["trainer"]
    )
    trainer = GRPOTrainer(
        model=model,
        args=trainer_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        reward_funcs=make_reward(
            trainer_args.num_generations, sampled_tokens_in_checkpoint(checkpoint)
        ),
        peft_config=LoraConfig(**config["lora"]),
    )
    trainer.add_callback(TrainingLogWriter(args.output_dir / "train_log.json"))
    trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model(str(final_adapter))
    print(f"Saved final adapter to {final_adapter}")


def main() -> None:
    """Train unless the final adapter already exists."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="Frozen training prompts")
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Run record and log")
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        required=True,
        help="Model files: checkpoints/ and final_adapter/ are written here",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    final_adapter = args.checkpoint_root / "final_adapter"
    if final_adapter.exists():
        print(f"Training is already complete: {final_adapter}")
    else:
        train(args, final_adapter)


if __name__ == "__main__":
    main()
