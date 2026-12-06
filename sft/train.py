"""Train the Qwen3.5-0.8B LoRA on one frozen 482-example SFT setting."""

import argparse
import json
import shutil
from pathlib import Path

import yaml

from common.io import read_rows, save, sha
from common.paths import OUTPUT, STUDENT
from sft.llamafactory import prepare_factory_data
from sft.settings import ARMS, EVAL, INPUTS


def load_sft_rows(path: Path, train_path: Path) -> list[dict]:
    """Validate student-only conversations against the project's training split."""
    allowed = {json.loads(line)["problem_id"] for line in train_path.read_text().splitlines()}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    seen = set()
    for row in rows:
        pid = row["problem_id"]
        if pid not in allowed or pid in seen:
            raise ValueError(f"Duplicate or non-training problem: {pid}")
        seen.add(pid)
        messages = row["messages"]
        if [m["role"] for m in messages] != ["user", "assistant"]:
            raise ValueError(f"Expected one user/assistant pair: {pid}")
        if any(not isinstance(m["content"], str) or not m["content"].strip() for m in messages):
            raise ValueError(f"Empty conversation: {pid}")
    if not rows:
        raise ValueError("No SFT rows available")
    return rows


def load_inputs(arm):
    """Read and validate an arm's frozen training data and settings."""
    source = INPUTS / arm
    data_path = source / "train.jsonl"
    manifest = json.loads((source / "manifest.json").read_text())
    if not manifest["frozen_for_training"] or sha(data_path) != manifest["train_sha256"]:
        raise ValueError(f"Training data does not match the frozen manifest: {arm}")
    rows = load_sft_rows(data_path, INPUTS / "allowed_training_ids.jsonl")
    forbidden = set(json.loads((INPUTS / "forbidden_ids.json").read_text()))
    test_ids = {row["problem_id"] for row in read_rows(EVAL / "labels.jsonl")}
    if len(rows) != manifest["examples"] or (forbidden | test_ids) & {
        row["problem_id"] for row in rows
    }:
        raise ValueError(f"Training IDs do not match the approved split: {arm}")
    config = yaml.safe_load((INPUTS / "config.yaml").read_text())
    if (config["model_name_or_path"], config["model_revision"]) != STUDENT:
        raise ValueError(f"Unexpected student model or revision: {arm}")
    return data_path, rows, manifest, config


def train(arm, output, prepare_only, wandb):
    """Prepare, train, or resume a single SFT arm."""
    from transformers import AutoTokenizer

    source, rows, manifest, config = load_inputs(arm)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        config["model_name_or_path"], revision=config["model_revision"]
    )
    report = prepare_factory_data(rows, tokenizer, config, output / "llamafactory_data")
    report["review_policy"] = manifest["review_policy"]
    save(output / "data_validation.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if prepare_only:
        return

    import torch
    from llamafactory.train.tuner import run_exp
    from transformers import TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("SFT requires a CUDA GPU with BF16 support.")
    final = output / "final_adapter"
    settings = dict(config=config.copy(), manifest=manifest, data_validation=report)
    guard = output / "settings.json"
    if guard.exists() and json.loads(guard.read_text()) != settings:
        raise ValueError("Existing run settings differ from this run.")
    save(guard, settings)
    if (final / "sft_complete.json").exists():
        return
    config.update(
        dataset_dir=str(output / "llamafactory_data"),
        output_dir=str(final),
        run_name=output.name,
        report_to="wandb" if wandb else "none",
    )
    if final.is_dir() and (checkpoint := get_last_checkpoint(str(final))):
        config["resume_from_checkpoint"] = checkpoint
    (output / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    shutil.copyfile(source, output / "sft_train_snapshot.jsonl")

    class Progress(TrainerCallback):
        """Keep the run's state and training log on disk while it trains."""

        def on_train_begin(self, args, state, control, **kwargs):
            """Record that training has started, and at which step."""
            save(
                output / "state.json",
                dict(status="training", step=state.global_step, max_steps=state.max_steps),
            )

        def on_log(self, args, state, control, **kwargs):
            """Save the training log and the current step."""
            save(output / "train_log.json", state.log_history)
            save(
                output / "state.json",
                dict(status="training", step=state.global_step, max_steps=state.max_steps),
            )

    run_exp(config, callbacks=[Progress()])
    state = json.loads((final / "trainer_state.json").read_text())
    if (
        state["global_step"] != config["max_steps"]
        or not (final / "adapter_model.safetensors").is_file()
    ):
        raise RuntimeError("SFT exited without a complete final adapter.")
    save(final / "sft_complete.json", settings)
    save(
        output / "state.json",
        dict(status="complete", step=state["global_step"], adapter=str(final)),
    )


def main():
    """Run the SFT training command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--output", type=Path, help="Defaults to output/sft/<arm>.")
    parser.add_argument(
        "--prepare-only", action="store_true", help="Verify and tokenize all training rows on CPU."
    )
    parser.add_argument(
        "--wandb", action="store_true", help="Enable optional W&B logging using your environment."
    )
    args = parser.parse_args()
    train(args.arm, args.output or OUTPUT / "sft" / args.arm, args.prepare_only, args.wandb)


if __name__ == "__main__":
    main()
