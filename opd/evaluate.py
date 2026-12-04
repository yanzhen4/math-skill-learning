"""Evaluate OPD checkpoints 40 and 120 under the four frozen transfer settings."""
import argparse
import gc
import json

import torch
from peft import PeftModel
from transformers import set_seed

from common.inference import generate_completions
from common.io import jsonl, read_rows, save, sha, write
from common.paths import STUDENT
from common.reward import last_boxed_content, math_reward, parse_answer
from opd.settings import ARMS, CONDITIONS, EVAL_TOKENS, OUT, SEED, STEPS
from opd.train import load_model, load_tokenizer, status
from opd.verify import verify


def evaluate_condition(model, tokenizer, directory, rows, labels, protocol):
    directory.mkdir(parents=True, exist_ok=True)
    protocol_path = directory / "protocol.json"
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol
    else:
        save(protocol_path, protocol)
    target = directory / "results.jsonl"
    results = read_rows(target) if target.exists() else []
    ids = [r["problem_id"] for r in rows]
    assert [r["problem_id"] for r in results] == ids[:len(results)]
    size = protocol["batch_size"]
    for start in range(len(results), len(rows), size):
        batch = rows[start:start + size]
        completions = generate_completions(
            model, tokenizer, [row["messages"] for row in batch],
            {"enable_thinking": False}, EVAL_TOKENS, do_sample=False, use_cache=True,
        )
        for row, completion in zip(batch, completions, strict=True):
            pid = row["problem_id"]
            text = completion["completion"]
            results.append(dict(problem_id=pid, correct=math_reward(text, labels[pid]) == 1,
                                predicted_answer=last_boxed_content(text), **completion))
        write(target, jsonl(results))
        print(f"{directory.parent.parent.name}/{directory.parent.name}/{directory.name}: "
              f"{len(results)}/{len(rows)}", flush=True)

    assert [r["problem_id"] for r in results] == ids
    correct = sum(r["correct"] for r in results)
    metrics = dict(protocol, correct=correct, total=len(ids), accuracy=correct / len(ids),
                   truncated=sum(r["truncated"] for r in results))
    save(directory / "metrics.json", metrics)
    return metrics


def evaluate(arms, steps, limit):
    _, prompts, labels, manifest = verify()
    assert all(parse_answer(answer) for answer in labels.values())
    tokenizer = load_tokenizer()
    for arm in arms:
        name = f"{arm}-{limit}"
        for step in steps:
            checkpoint = OUT / name / f"checkpoint-{step}"
            if not (checkpoint / "adapter_model.safetensors").is_file():
                raise FileNotFoundError(f"No saved OPD adapter at {checkpoint}")
            assert json.loads((checkpoint / "trainer_state.json").read_text())["global_step"] == step
            adapter_sha = sha(checkpoint / "adapter_model.safetensors")
            set_seed(SEED)
            model = PeftModel.from_pretrained(load_model(STUDENT), checkpoint).to("cuda").eval()
            for condition, rows in prompts.items():
                directory = OUT / "evaluation" / name / f"step-{step}" / condition
                protocol = dict(arm=arm, rollout_max_new_tokens=limit, checkpoint_step=step,
                                evaluation_condition=condition, model=STUDENT[0], revision=STUDENT[1],
                                adapter_sha256=adapter_sha, labels_sha256=manifest["labels_sha256"],
                                prompt_sha256=manifest["prompt_sha256"][condition],
                                batch_size=manifest["batch_sizes"][condition], max_new_tokens=EVAL_TOKENS,
                                do_sample=False, enable_thinking=False)
                metrics = evaluate_condition(model, tokenizer, directory, rows, labels, protocol)
                status(f"{name}/step-{step}/{condition}: {metrics['correct']}/{metrics['total']}.")
            del model
            gc.collect()
            torch.cuda.empty_cache()


def summarize(limit, arms):
    """Collect verified checkpoint scores for the selected arms."""
    table = {}
    for arm in arms:
        table[arm] = {}
        for step in STEPS:
            table[arm][str(step)] = {}
            for condition in CONDITIONS:
                p = OUT / "evaluation" / f"{arm}-{limit}" / f"step-{step}" / condition / "metrics.json"
                metrics = json.loads(p.read_text())
                assert metrics["total"] == 266
                table[arm][str(step)][condition] = metrics
    suffix = "" if arms == ARMS[:2] else "-" + "-".join(arms)
    filename = f"summary-{limit}{suffix}.json"
    path = OUT / filename
    save(path, table)
    print(f"Verified all {len(arms) * len(STEPS) * len(CONDITIONS)} evaluations. Summary: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=(*ARMS, "both", "all"), default="both")
    parser.add_argument("--step", type=int, choices=STEPS)
    parser.add_argument("--rollout-tokens", type=int, choices=(1024, 2048), default=2048)
    parser.add_argument("--summarize", action="store_true", help="Collect existing metrics without loading models.")
    args = parser.parse_args()
    grouped_arms = {"both": ARMS[:2], "all": ARMS}
    arms = grouped_arms.get(args.arm, (args.arm,))
    if args.summarize:
        summarize(args.rollout_tokens, arms)
        return
    steps = STEPS if args.step is None else (args.step,)
    evaluate(arms, steps, args.rollout_tokens)
    if args.arm in ("both", "all") and args.step is None:
        summarize(args.rollout_tokens, arms)


if __name__ == "__main__":
    main()
