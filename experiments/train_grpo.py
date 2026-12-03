"""Train GRPO, with or without skills, resuming from the latest checkpoint if one exists."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import TrainerCallback, set_seed
from transformers.trainer_utils import get_last_checkpoint
from transformers.utils.import_utils import is_flash_linear_attention_available

from self_derived_skills import github_release
from self_derived_skills.data import load_math_splits
from self_derived_skills.run_record import write_run_record
from self_derived_skills.skills import load_skill_bank
from self_derived_skills.train import (
    build_trainer,
    load_model_and_tokenizer,
    make_prompt_dataset,
    make_train_dataset,
)
from self_derived_skills.transfer import read_jsonl


class TrainingLogWriter(TrainerCallback):
    """Rewrite the full training log after each logged step, so that it survives a disconnect."""

    def __init__(self, path: Path) -> None:
        """Store the log path."""
        self.path = path

    def on_log(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        """Write the training log."""
        self.path.write_text(json.dumps(state.log_history, indent=1) + "\n")


class ReleaseMirror(TrainerCallback):
    """Upload each saved checkpoint to the GitHub release, by default keeping only the newest."""

    def __init__(self, prefix: str, scratch: Path, keep_all: bool = False) -> None:
        """Store the asset name prefix, a directory for temporary archives, and the keep policy."""
        self.prefix = prefix
        self.scratch = scratch
        self.keep_all = keep_all

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        """Upload the checkpoint that the trainer has just finished writing."""
        name = f"{self.prefix}--checkpoint-{state.global_step}.tar"
        checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        github_release.upload_directory(checkpoint, name, self.scratch)
        if not self.keep_all:
            release = github_release.find_release()
            for old_name, asset in github_release.list_assets(release).items():
                if old_name.startswith(f"{self.prefix}--checkpoint-") and old_name != name:
                    github_release.delete_asset(asset)
        print(f"Uploaded {name}", flush=True)


def restore_from_release(prefix: str, checkpoint_root: Path) -> None:
    """Fetch the final adapter, or else the newest checkpoint, when this machine has neither."""
    final_adapter = checkpoint_root / "final_adapter"
    checkpoint_dir = checkpoint_root / "checkpoints"
    if final_adapter.exists() or (
        checkpoint_dir.exists() and get_last_checkpoint(str(checkpoint_dir))
    ):
        return
    if github_release.download_directory(
        f"{prefix}--final_adapter.tar", checkpoint_root, checkpoint_root
    ):
        print("Restored the final adapter from the release", flush=True)
        return
    release = github_release.find_release()
    pattern = re.compile(rf"{re.escape(prefix)}--checkpoint-(\d+)\.tar")
    steps = [
        int(match.group(1))
        for name in (github_release.list_assets(release) if release else {})
        if (match := pattern.fullmatch(name))
    ]
    if steps:
        name = f"{prefix}--checkpoint-{max(steps)}.tar"
        github_release.download_directory(name, checkpoint_dir, checkpoint_root)
        print(f"Restored {name} from the release", flush=True)


def sampled_tokens_in_checkpoint(checkpoint: str | None) -> int:
    """Return the cumulative sampled tokens recorded in a checkpoint, or 0 for a new run."""
    if checkpoint is None:
        return 0
    state = json.loads((Path(checkpoint) / "trainer_state.json").read_text())
    logged = [row for row in state["log_history"] if "tokens/sampled_total" in row]
    return int(logged[-1]["tokens/sampled_total"])


def main() -> None:
    """Train, then save the final adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        required=True,
        help="Model storage, separate from experiment data",
    )
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--skill-bank", type=Path, help="Skills for MATH training prompts")
    sources.add_argument("--prompts", type=Path, help="Frozen prompt rows to train on instead")
    parser.add_argument(
        "--release-prefix", help="Mirror checkpoints and the final adapter to the GitHub release"
    )
    parser.add_argument(
        "--keep-checkpoints",
        action="store_true",
        help="Keep every mirrored checkpoint, e.g. to evaluate a training curve",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    final_adapter = args.checkpoint_root / "final_adapter"
    if args.release_prefix:
        restore_from_release(args.release_prefix, args.checkpoint_root)
    if final_adapter.exists():
        print(f"Training is already complete: {final_adapter}")
    else:
        train(args, final_adapter)
    if args.release_prefix:
        name = f"{args.release_prefix}--final_adapter.tar"
        release = github_release.find_release(create=True)
        if name not in github_release.list_assets(release):
            github_release.upload_directory(final_adapter, name, args.checkpoint_root)
            print(f"Uploaded {name}", flush=True)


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
    skills = load_skill_bank(args.skill_bank) if args.skill_bank else []
    run_settings = {"max_steps": args.max_steps, "skills": skills}
    if args.prompts:
        run_settings["prompts"] = {
            "path": str(args.prompts),
            "sha256": hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
        }
    write_run_record(args.output_dir, {**config, **run_settings}, device_name)
    print(f"Device: {device_name}. Resuming from: {checkpoint}", flush=True)

    # The seed must be set before the trainer creates the adapter's random initial weights.
    set_seed(config["trainer"]["seed"])
    if args.prompts:
        train_dataset = make_prompt_dataset(read_jsonl(args.prompts))
    else:
        train_problems, _ = load_math_splits(Path(config["split_manifest"]))
        train_dataset = make_train_dataset(train_problems, skills)
    model, tokenizer = load_model_and_tokenizer(config["model"])
    trainer = build_trainer(
        config,
        train_dataset,
        model,
        tokenizer,
        checkpoint_dir,
        args.max_steps,
        initial_sampled_tokens=sampled_tokens_in_checkpoint(checkpoint),
    )
    trainer.add_callback(TrainingLogWriter(args.output_dir / "train_log.json"))
    if args.release_prefix:
        trainer.add_callback(
            ReleaseMirror(args.release_prefix, args.checkpoint_root, args.keep_checkpoints)
        )
    trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model(str(final_adapter))
    print(f"Saved final adapter to {final_adapter}")


if __name__ == "__main__":
    main()
