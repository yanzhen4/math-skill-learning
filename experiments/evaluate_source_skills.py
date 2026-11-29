"""Compare matched skills on their ten source problems using the untrained model."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from transformers import set_seed

from self_derived_skills.data import load_math_splits
from self_derived_skills.metrics import append_results, load_results
from self_derived_skills.rollouts import sample_rollouts
from self_derived_skills.run_record import write_run_record
from self_derived_skills.train import load_model_and_tokenizer


def main():
    """Run paired seeded sampling, saving each problem and condition immediately."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--skills-run", default="skills-seed230")
    args = parser.parse_args()
    config = yaml.safe_load(Path("configs/grpo_math.yaml").read_text())
    bank = json.loads(Path(f"data/runs/{args.skills_run}/bank/global_bank.json").read_text())
    historical = {
        r["problem_id"]: r
        for r in load_results(Path(f"data/runs/{args.skills_run}/rollouts/rollouts.jsonl"))
    }
    problems, _ = load_math_splits(Path(config["split_manifest"]))
    by_id = {p.problem_id: p for p in problems}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_run_record(
        args.output_dir,
        {
            **config,
            "comparison": {
                "skills_run": args.skills_run,
                "conditions": ["no_skill", "matched_skill"],
                "seed_per_problem": "230 + bank entry index",
                "samples_per_condition_per_problem": 4,
                "adapter": None,
            },
        },
        torch.cuda.get_device_name(0),
    )
    model, tokenizer = load_model_and_tokenizer(config["model"])
    model.to("cuda").eval()
    path = args.output_dir / "results.jsonl"
    done = {(r["problem_id"], r["condition"]) for r in load_results(path)}
    for index, entry in enumerate(bank["entries"]):
        problem = by_id[entry["problem_id"]]
        for condition in ("no_skill", "matched_skill"):
            if (problem.problem_id, condition) in done:
                continue
            set_seed(config["trainer"]["seed"] + index)
            skills = [entry["skill"]] if condition == "matched_skill" else []
            record = sample_rollouts(model, tokenizer, [problem], config["trainer"], skills)[0]
            append_results(
                path,
                [
                    {
                        **record,
                        "condition": condition,
                        "skill": entry["skill"],
                        "seed": config["trainer"]["seed"] + index,
                    }
                ],
            )
            print(
                f"{index + 1}/10 {condition}: {sum(r['correct'] for r in record['rollouts'])}/4",
                flush=True,
            )
    records = load_results(path)
    rows = []
    for entry in bank["entries"]:
        pid = entry["problem_id"]
        row = {
            "problem_id": pid,
            "skill": entry["skill"],
            "historical_correct": sum(r["correct"] for r in historical[pid]["rollouts"]),
        }
        for condition in ("no_skill", "matched_skill"):
            record = next(
                r for r in records if r["problem_id"] == pid and r["condition"] == condition
            )
            row[condition + "_correct"] = sum(r["correct"] for r in record["rollouts"])
        rows.append(row)
    totals = {
        k: sum(r[k] for r in rows)
        for k in ("historical_correct", "no_skill_correct", "matched_skill_correct")
    }
    result = {
        "n_problems": len(rows),
        "samples_per_problem": 4,
        "totals_correct": totals,
        "accuracy": {k: v / (4 * len(rows)) for k, v in totals.items()},
        "per_problem": rows,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
