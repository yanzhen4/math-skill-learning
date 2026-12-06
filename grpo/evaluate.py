"""Evaluate a model, optionally with a LoRA adapter, on one frozen prompt file with greedy decoding.

Results are appended after each batch, so an interrupted run resumes where it stopped. The
untrained 2B model can be evaluated too, as in the report's comparison.

Run from the repository root:

    python -m grpo.evaluate --model 0.8B --prompts data/testing/grpo/test_relevant_3.jsonl \
        --adapter output/grpo/four_skills/models/final_adapter \
        --output-dir output/grpo/four_skills/eval/test_relevant_3
"""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils.import_utils import is_flash_linear_attention_available

from common.inference import generate_completions
from common.io import read_rows
from common.paths import STUDENT
from common.reward import math_reward
from grpo.run_record import write_run_record

# Same family, tokenizer, and prompt bytes once thinking is off; revisions pinned on 2026-12-01.
MODELS = {
    "0.8B": STUDENT,
    "2B": ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"),
}
TEMPLATE_KWARGS = {"enable_thinking": False}


def load_results(path: Path) -> list[dict[str, Any]]:
    """Load per-problem results, ignoring a final line left incomplete by an interruption."""
    if not path.exists():
        return []
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    results = []
    for index, line in enumerate(lines):
        try:
            results.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
    return results


def append_results(path: Path, results: Iterable[dict[str, Any]]) -> None:
    """Append per-problem results to a JSON Lines file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        text = path.read_text()
        if text and not text.endswith("\n"):
            # An interrupted write left a partial line, which new results must not join.
            path.write_text(text[: text.rfind("\n") + 1])
    with path.open("a") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")


def accuracy_summary(results: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Return the count, accuracy, and binomial standard error of some results."""
    n = len(results)
    if n == 0:
        raise ValueError("Cannot summarize zero results")
    accuracy = sum(result["correct"] for result in results) / n
    return {
        "n": n,
        "accuracy": accuracy,
        "standard_error": math.sqrt(accuracy * (1 - accuracy) / n),
    }


def summarize(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize accuracy overall and averaged per cluster.

    The cluster average weights each cluster equally, because two clusters hold 27% of the test.
    """
    by_cluster = defaultdict(list)
    for result in results:
        by_cluster[result["cluster"]].append(result)
    per_cluster = {name: accuracy_summary(rows) for name, rows in sorted(by_cluster.items())}
    return {
        **accuracy_summary(results),
        "cluster_macro_accuracy": sum(c["accuracy"] for c in per_cluster.values())
        / len(per_cluster),
        "num_clusters": len(per_cluster),
        "truncated_frac": sum(r["truncated"] for r in results) / len(results),
        "mean_completion_tokens": sum(r["completion_tokens"] for r in results) / len(results),
        "by_cluster": per_cluster,
    }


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
    lines = [
        f"# {output_dir.parent.name} / {output_dir.name}",
        "",
        f"- Model: {settings['model']} (adapter: {settings['adapter_name'] or 'none'})",
        f"- Accuracy: {summary['accuracy']:.1%} of {summary['n']}",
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
    args = parser.parse_args()

    rows = read_rows(args.prompts)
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
        "dtype": "bfloat16",
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "template_kwargs": TEMPLATE_KWARGS,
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
            name, revision=revision, dtype=torch.bfloat16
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
    summary = summarize(results)
    write_summary(args.output_dir, settings, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_cluster"}, indent=2))


if __name__ == "__main__":
    main()
