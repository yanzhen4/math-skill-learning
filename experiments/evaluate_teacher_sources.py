"""Compare no skill with each source question's own frozen teacher skill."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import yaml
from transformers import set_seed

from self_derived_skills.data import load_math_splits
from self_derived_skills.metrics import append_results, load_results
from self_derived_skills.rollouts import sample_rollouts
from self_derived_skills.run_record import write_run_record
from self_derived_skills.source_comparison import summarize_source_comparison
from self_derived_skills.model import load_model_and_tokenizer


def main() -> None:
    """Save paired fresh rollouts immediately and resume without duplicating conditions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--skills-run", default="opus-static-480-v1")
    parser.add_argument("--max-completion-length", type=int)
    args = parser.parse_args()
    config = yaml.safe_load(Path("grpo/configs/grpo_math.yaml").read_text())
    if args.max_completion_length is not None:
        if args.max_completion_length <= 0:
            parser.error("--max-completion-length must be positive")
        config["trainer"]["max_completion_length"] = args.max_completion_length
    bank_path = Path("output/runs") / args.skills_run / "bank.json"
    bank_text = bank_path.read_text()
    bank = json.loads(bank_text)
    entries = bank["entries"]
    n_problems = bank["num_skills"]
    if (
        not 1 <= n_problems <= 480
        or len(entries) != n_problems
        or len({e["problem_id"] for e in entries}) != n_problems
    ):
        raise ValueError("Evaluation requires a complete frozen bank with distinct source IDs")
    train, _ = load_math_splits(Path(config["split_manifest"]))
    by_id = {p.problem_id: p for p in train}
    if any(e["problem_id"] not in by_id for e in entries):
        raise ValueError("All source questions must be in train")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparison = {
        "bank_sha256": hashlib.sha256(bank_text.encode()).hexdigest(),
        "skills_run": args.skills_run,
        "source_split": "train",
        "interpretation": "source-question diagnostic, not held-out generalization",
        "conditions": ["no_skill", "opus_skill"],
        "num_problems": n_problems,
        "samples_per_problem_per_condition": 4,
        "seed_formula": "1230230 + source_index, shared across conditions",
        "adapter": None,
        "conditions_order": "alternates by source index",
        "primary_endpoint": "mean single-sample accuracy difference",
        "inference": "paired bootstrap over problems, 10000 resamples, 95% CI",
    }
    settings_path = args.output_dir / "comparison_config.json"
    if args.max_completion_length is not None:
        comparison["max_completion_length"] = args.max_completion_length
    if settings_path.exists() and json.loads(settings_path.read_text()) != comparison:
        raise ValueError("Resume configuration changed")
    settings_path.write_text(json.dumps(comparison, indent=2) + "\n")
    write_run_record(
        args.output_dir, {**config, "comparison": comparison}, torch.cuda.get_device_name(0)
    )
    model, tokenizer = load_model_and_tokenizer(config["model"])
    model.to("cuda").eval()
    path = args.output_dir / "results.jsonl"
    records = load_results(path)
    done = {(r["problem_id"], r["condition"]) for r in records}
    for entry in entries:
        i = entry["source_index"]
        problem = by_id[entry["problem_id"]]
        conditions = ["no_skill", "opus_skill"]
        if i % 2:
            conditions.reverse()
        for condition in conditions:
            if (problem.problem_id, condition) in done:
                continue
            seed = 1230230 + i
            set_seed(seed)
            skills = [entry["skill"]] if condition == "opus_skill" else []
            row = sample_rollouts(model, tokenizer, [problem], config["trainer"], skills)[0]
            record = {
                **row,
                "condition": condition,
                "seed": seed,
                "skill": skills[0] if skills else None,
                "source_index": i,
            }
            append_results(path, [record])
            records.append(record)
            print(
                f"{i + 1}/{n_problems} {condition}: {sum(r['correct'] for r in row['rollouts'])}/4",
                flush=True,
            )
    summary = summarize_source_comparison(records, expected_problems=n_problems)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps({k: v for k, v in summary.items() if k != "per_problem"}, indent=2), flush=True
    )


if __name__ == "__main__":
    main()
