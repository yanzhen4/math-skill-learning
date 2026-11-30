"""Prepare or train a LoRA SFT adapter; model state is stored separately on Drive."""

import argparse
import json
from pathlib import Path

import yaml

from self_derived_skills.sft import load_sft_rows, prepare_sft


def main() -> None:
    """Freeze data, mask prompts, and train with resumable checkpoint state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/sft_math.yaml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    from transformers import AutoTokenizer

    config = yaml.safe_load(args.config.read_text())
    if args.max_steps <= 0:
        raise ValueError("max_steps must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frozen = args.output_dir / "sft_train_snapshot.jsonl"
    source = frozen if frozen.exists() else args.data
    rows = load_sft_rows(source, Path("data/datasets/train.jsonl"))
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["name"],
        revision=config["model"]["revision"],
    )
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    encoded, report = prepare_sft(rows, tokenizer, config)
    settings = {"config": config, "data_sha256": report["data_sha256"], "max_steps": args.max_steps}
    settings_path = args.output_dir / "sft_settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("Run settings changed; use a new output directory")
    if not frozen.exists():
        frozen.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    (args.output_dir / "data_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if args.prepare_only:
        return
    if args.checkpoint_root is None:
        raise ValueError("checkpoint-root must point to mounted Drive")
    checkpoint_root = args.checkpoint_root.resolve()
    drive = Path("/content/drive/MyDrive").resolve()
    if not drive.is_dir() or not checkpoint_root.is_relative_to(drive):
        raise ValueError("Training checkpoints must be stored under mounted /content/drive/MyDrive")
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        DataCollatorForSeq2Seq,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )
    from transformers.trainer_utils import get_last_checkpoint
    from transformers.utils.import_utils import is_flash_linear_attention_available

    from self_derived_skills.run_record import write_run_record
    from self_derived_skills.train import load_model_and_tokenizer

    if not torch.cuda.is_available() or not is_flash_linear_attention_available():
        raise RuntimeError("CUDA and flash-linear-attention are required for this training run")
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    checkpoint_settings = checkpoint_root / "sft_settings.json"
    if checkpoint_settings.exists() and json.loads(checkpoint_settings.read_text()) != settings:
        raise ValueError("Checkpoint configuration or data differs from this run")
    checkpoint_settings.write_text(json.dumps(settings, indent=2) + "\n")
    final = checkpoint_root / "final_adapter"
    if (final / "sft_complete.json").exists():
        print(f"Already complete: {final}")
        return
    checkpoint_dir = checkpoint_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config["trainer"]["seed"])
    model, _ = load_model_and_tokenizer(config["model"])
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(**config["lora"]))
    model.enable_input_require_grads()
    write_run_record(args.output_dir, settings, torch.cuda.get_device_name(0))

    class LogWriter(TrainerCallback):
        """Persist small logs independently of model checkpoints."""

        def on_log(self, args, state, control, **kwargs):
            """Write all available optimizer-step metrics."""
            (output / "train_log.json").write_text(json.dumps(state.log_history, indent=2) + "\n")

    output = args.output_dir
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(checkpoint_dir), max_steps=args.max_steps, **config["trainer"]
        ),
        train_dataset=Dataset.from_list(encoded),
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100),
        callbacks=[LogWriter()],
    )
    result = trainer.train(resume_from_checkpoint=get_last_checkpoint(str(checkpoint_dir)))
    trainer.save_model(str(final))
    tokenizer.save_pretrained(final)
    (output / "train_metrics.json").write_text(json.dumps(result.metrics, indent=2) + "\n")
    (final / "sft_complete.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
