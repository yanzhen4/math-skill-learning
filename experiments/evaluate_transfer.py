"""Evaluate a model, optionally with a LoRA adapter, on one frozen transfer prompt file."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils.import_utils import is_flash_linear_attention_available

from self_derived_skills.evaluate import generate_completions
from self_derived_skills.metrics import append_results, load_results
from self_derived_skills.reward import math_reward
from self_derived_skills.run_record import write_run_record
from self_derived_skills.transfer import read_jsonl, summarize_transfer

# Same family, tokenizer, and prompt bytes once thinking is off; revisions pinned on 2026-12-01.
MODELS = {
    "0.8B": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    "2B": ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"),
    "4B": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
}
TEMPLATE_KWARGS = {"enable_thinking": False}


def load_adapter(model: Any, tokenizer: Any, adapter: Path) -> tuple[Any, dict[str, Any]]:
    """Attach a LoRA adapter and prove that every saved tensor loaded and is active.

    A model class with different parameter names would silently leave the adapter unused. An
    adapter whose B matrices are all still zero, as when training never had a reward contrast, is
    a no-op by construction: it is allowed, but flagged, because its results equal the base model.
    """
    saved = load_file(str(adapter / "adapter_model.safetensors"))
    model = PeftModel.from_pretrained(model, str(adapter))
    loaded = get_peft_model_state_dict(model)
    if set(saved) != set(loaded):
        raise RuntimeError(f"LoRA keys differ: {sorted(set(saved) ^ set(loaded))[:5]}")
    mismatched = [
        k for k in saved if not torch.equal(saved[k].to(loaded[k].dtype), loaded[k].cpu())
    ]
    if mismatched:
        raise RuntimeError(f"LoRA values failed to load: {mismatched[:5]}")
    probe = tokenizer("Compute 2 + 3.", return_tensors="pt").to(model.device)
    with torch.inference_mode():
        active = model(**probe).logits[:, -1].float()
        with model.disable_adapter():
            disabled = model(**probe).logits[:, -1].float()
    delta = float((active - disabled).abs().max())
    all_b_zero = all(not tensor.any() for key, tensor in saved.items() if "lora_B" in key)
    if not torch.isfinite(active).all():
        raise RuntimeError("Adapter gives nonfinite logits")
    if not all_b_zero and not delta > 0:
        raise RuntimeError("Adapter has nonzero weights but does not change the logits")
    if all_b_zero:
        print("WARNING: every LoRA B matrix is zero, so this adapter equals the base", flush=True)
    return model, {
        "matched_tensors": len(saved),
        "max_logit_delta": delta,
        "all_lora_b_zero": all_b_zero,
    }


def write_summary(output_dir: Path, settings: dict[str, Any], summary: dict[str, Any]) -> None:
    """Write the machine-readable summary and a short Markdown version for the GitHub web UI."""
    (output_dir / "summary.json").write_text(
        json.dumps({**settings, **summary}, indent=2, sort_keys=True) + "\n"
    )
    unseen = summary["unseen_by_phase1_grpo"]
    lines = [
        f"# {output_dir.parent.name} / {output_dir.name}",
        "",
        f"- Model: {settings['model']} (adapter: {settings['adapter_name'] or 'none'})",
        f"- Accuracy: {summary['accuracy']:.1%} of {summary['n']}",
        f"- Accuracy without phase 1 GRPO's questions: {unseen['accuracy']:.1%} of {unseen['n']}",
        f"- Cluster-average accuracy: {summary['cluster_macro_accuracy']:.1%}",
        f"- Truncated: {summary['truncated_frac']:.1%}; "
        f"mean tokens: {summary['mean_completion_tokens']:.0f}",
        f"- Device: {settings['device']}",
    ]
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    """Generate one greedy answer per prompt, saving after each batch, then summarize."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--adapter", type=Path, help="LoRA adapter directory; omit for the base")
    parser.add_argument("--adapter-name", help="Where the adapter came from, for the records")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N prompts")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    args = parser.parse_args()

    rows = read_jsonl(args.prompts)[: args.limit]
    name, revision = MODELS[args.model]
    use_gpu = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if use_gpu else "cpu"
    settings = {
        "prompts": str(args.prompts),
        "prompts_sha256": hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
        "model": name,
        "revision": revision,
        "adapter_name": args.adapter_name,
        "adapter_sha256": hashlib.sha256(
            (args.adapter / "adapter_model.safetensors").read_bytes()
        ).hexdigest()
        if args.adapter
        else None,
        "loader": "AutoModelForCausalLM",
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "template_kwargs": TEMPLATE_KWARGS,
        "limit": args.limit,
        "device": device_name,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings_path = args.output_dir / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        # Greedy outputs differ across GPU types, so one evaluation never mixes devices.
        raise ValueError(
            f"{settings_path} was started with different settings (often another GPU type): "
            f"{json.loads(settings_path.read_text())}"
        )
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")

    results_path = args.output_dir / "results.jsonl"
    done = {result["problem_id"] for result in load_results(results_path)}
    remaining = [row for row in rows if row["problem_id"] not in done]
    print(f"{len(done)} prompts already done, {len(remaining)} remaining", flush=True)
    if remaining:
        if use_gpu and not is_flash_linear_attention_available():
            raise RuntimeError(
                "flash-linear-attention is missing, so generation would be very slow"
            )
        write_run_record(args.output_dir, settings, device_name)
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(
            name, revision=revision, dtype=getattr(torch, args.dtype)
        ).to("cuda" if use_gpu else "cpu")
        model.eval()
        if args.adapter:
            model, audit = load_adapter(model, tokenizer, args.adapter)
            (args.output_dir / "adapter_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        for start in range(0, len(remaining), args.batch_size):
            batch = remaining[start : start + args.batch_size]
            completions = generate_completions(
                model,
                tokenizer,
                [row["messages"] for row in batch],
                TEMPLATE_KWARGS,
                args.max_new_tokens,
                do_sample=False,
            )
            append_results(
                results_path,
                [
                    {
                        "problem_id": row["problem_id"],
                        "cluster": row["cluster"],
                        "seen_phase1_grpo": row["seen_phase1_grpo"],
                        "correct": math_reward(completion["completion"], row["answer"]) == 1.0,
                        **completion,
                    }
                    for row, completion in zip(batch, completions, strict=True)
                ],
            )
            print(f"Evaluated {len(done) + start + len(batch)} of {len(rows)}", flush=True)

    results = load_results(results_path)
    if sorted(r["problem_id"] for r in results) != sorted(r["problem_id"] for r in rows):
        raise ValueError(f"{results_path} does not cover exactly the requested prompts")
    summary = summarize_transfer(results)
    write_summary(args.output_dir, settings, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_cluster"}, indent=2))


if __name__ == "__main__":
    main()
