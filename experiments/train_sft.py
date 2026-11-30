"""Run LLaMA-Factory LoRA SFT with frozen text data and explicit persistent checkpoint storage."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import yaml

from self_derived_skills.llamafactory_sft import prepare_factory_data
from self_derived_skills.sft import load_sft_rows


def main() -> None:
    """Prepare and validate data, then launch the LLaMA-Factory SFT workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/llamafactory_sft.yaml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument("--checkpoint-storage", choices=["drive", "aws-ebs"], default="drive")
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--eval-prompts", type=Path, default=Path("data/datasets/math500_sft_eval50_prompts.jsonl"))
    args = parser.parse_args()
    from transformers import AutoTokenizer

    config = yaml.safe_load(args.config.read_text())
    if args.max_steps <= 0:
        raise ValueError("max_steps must be positive")
    config["max_steps"] = args.max_steps
    if args.learning_rate is not None:
        if not 0 < args.learning_rate < 1:
            raise ValueError("learning-rate must be between 0 and 1")
        config["learning_rate"] = args.learning_rate
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / "sft_train_snapshot.jsonl"
    rows = load_sft_rows(
        frozen if frozen.exists() else args.data, Path("data/datasets/train.jsonl")
    )
    tokenizer = AutoTokenizer.from_pretrained(
        config["model_name_or_path"], revision=config["model_revision"]
    )
    report = prepare_factory_data(rows, tokenizer, config, output / "llamafactory_data")
    settings = {"framework": "llamafactory", "config": config, "data_sha256": report["data_sha256"]}
    settings["evaluation"] = {"steps": [0, 30, 60], "max_new_tokens": 2048, "do_sample": False,
        "prompts_sha256": hashlib.sha256(args.eval_prompts.read_bytes()).hexdigest()}
    if args.eval_prompts.name == 'eval_prompts.jsonl':
        audit = json.loads((args.eval_prompts.parent / 'audit.json').read_text())
        if not audit.get('approved') or audit['prompts_sha256'] != settings['evaluation']['prompts_sha256']:
            raise ValueError('Evaluation skill audit or hash invalid')
        settings['evaluation']['protocol'] = 'oracle_skill_diagnostic_v1'
    settings_path = output / "sft_settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("Run settings changed; use a new output directory")
    if not frozen.exists():
        frozen.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    (output / "data_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if args.prepare_only:
        return
    drive = Path("/content/drive/MyDrive").resolve()
    if args.checkpoint_root is None:
        raise ValueError("Mount Google Drive for model checkpoints")
    root = args.checkpoint_root.resolve()
    if args.checkpoint_storage == "drive":
        if not drive.is_dir() or not root.is_relative_to(drive):
            raise ValueError("Checkpoints must be under mounted Drive")
    elif not root.is_relative_to(Path("/opt/cs230/checkpoints")):
        raise ValueError("AWS checkpoints must be under /opt/cs230/checkpoints")
    import torch
    from llamafactory.train.tuner import run_exp
    from transformers import TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint
    from transformers.utils.import_utils import is_flash_linear_attention_available

    from self_derived_skills.run_record import write_run_record

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This SFT recipe requires a BF16 CUDA GPU such as L4")
    if not is_flash_linear_attention_available():
        raise RuntimeError("Install flash-linear-attention before training")
    root.mkdir(parents=True, exist_ok=True)
    guard = root / "sft_settings.json"
    if guard.exists() and json.loads(guard.read_text()) != settings:
        raise ValueError("Checkpoint settings differ from this run")
    guard.write_text(json.dumps(settings, indent=2) + "\n")
    final = root / "final_adapter"
    if (final / "sft_complete.json").exists():
        print(f"Already complete: {final}")
        return
    final.mkdir(exist_ok=True)
    config.update(dataset_dir=str(output / "llamafactory_data"), output_dir=str(final))
    checkpoint = get_last_checkpoint(str(final))
    if checkpoint:
        config["resume_from_checkpoint"] = checkpoint
    (output / "llamafactory_resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    write_run_record(output, settings, torch.cuda.get_device_name(0))

    class LogWriter(TrainerCallback):
        """Copy lightweight logs out of Drive for local retrieval."""

        def on_log(self, args, state, control, **kwargs):
            """Persist metrics after each logging step."""
            (output / "train_log.json").write_text(json.dumps(state.log_history, indent=2) + "\n")

    import wandb

    os.environ["WANDB_LOG_MODEL"] = "false"
    os.environ["WANDB_WATCH"] = "false"
    config["run_name"] = output.name
    tracking = wandb.init(
        project="cs230-self-derived-skills",
        entity="prsim",
        id=output.name,
        name=output.name,
        group="sonnet-sft-lr-sweep",
        resume="allow",
        config=settings,
        dir=str(output),
    )
    (output / "wandb_run.json").write_text(json.dumps(
        {"url": tracking.url, "id": tracking.id, "project": tracking.project}, indent=2
    ) + "\n")
    from self_derived_skills.sft_eval import MathEvalCallback

    wandb.define_metric("math_eval/step")
    wandb.define_metric("math_eval/*", step_metric="math_eval/step")
    evaluator = MathEvalCallback(tokenizer, output, root, config, source=args.eval_prompts)
    try:
        run_exp(config, callbacks=[LogWriter(), evaluator])
    finally:
        wandb.finish()
        for name in [
            "all_results.json",
            "train_results.json",
            "trainer_log.jsonl",
            "trainer_state.json",
        ]:
            if (final / name).exists():
                shutil.copy2(final / name, output / name)
    (final / "sft_complete.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
