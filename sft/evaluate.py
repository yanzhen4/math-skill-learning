"""Evaluate an SFT adapter on 266 questions and retry truncated answers at 4096 tokens."""

import argparse
import json
from pathlib import Path

from common.io import jsonl, read_rows, save, sha, write
from common.paths import STUDENT
from common.reward import math_reward, parse_answer
from sft.settings import CONDITIONS, EVAL, SEED


def load_inputs():
    """Validate and load the frozen transfer questions and labels."""
    manifest = json.loads((EVAL / "manifest.json").read_text())
    assert (manifest["model"], manifest["revision"]) == STUDENT
    assert (manifest["max_new_tokens"], manifest["do_sample"], manifest["enable_thinking"]) == (
        2048,
        False,
        False,
    )
    label_path = EVAL / "labels.jsonl"
    assert sha(label_path) == manifest["labels_sha256"]
    labels = {r["problem_id"]: r["answer"] for r in read_rows(label_path)}
    assert len(labels) == 266 and all(parse_answer(answer) for answer in labels.values())
    prompts = {}
    for condition, count in CONDITIONS.items():
        path = EVAL / f"{condition}_prompts.jsonl"
        assert sha(path) == manifest["prompt_sha256"][condition]
        rows = read_rows(path)
        assert [row["problem_id"] for row in rows] == list(labels)
        assert all(len(row["candidate_group_ids"]) == count for row in rows)
        prompts[condition] = rows
    return manifest, labels, prompts


def score(model, tokenizer, rows, labels, output, token_limit, batch_size):
    """Score one pass and persist completed batches for resume."""
    import torch

    from common.inference import generate_completions

    output.mkdir(parents=True, exist_ok=True)
    execution = output / "execution.json"
    if execution.exists():
        saved = json.loads(execution.read_text())
        assert (saved["max_new_tokens"], saved["total"]) == (token_limit, len(rows))
        batch_size = saved["batch_size"]
    save(execution, dict(batch_size=batch_size, max_new_tokens=token_limit, total=len(rows)))
    path = output / "results.jsonl"
    results = read_rows(path) if path.exists() else []
    ids = [row["problem_id"] for row in rows]
    assert [row["problem_id"] for row in results] == ids[: len(results)]
    with torch.inference_mode():
        while len(results) < len(rows):
            batch = rows[len(results) : len(results) + batch_size]
            try:
                completions = generate_completions(
                    model,
                    tokenizer,
                    [row["messages"] for row in batch],
                    {"enable_thinking": False},
                    token_limit,
                    do_sample=False,
                    use_cache=True,
                )
            except torch.OutOfMemoryError:
                if batch_size == 1:
                    raise
                batch_size //= 2
                save(
                    execution,
                    dict(batch_size=batch_size, max_new_tokens=token_limit, total=len(rows)),
                )
            else:
                for row, completion in zip(batch, completions, strict=True):
                    pid = row["problem_id"]
                    results.append(
                        dict(
                            problem_id=pid,
                            correct=bool(math_reward(completion["completion"], labels[pid])),
                            **completion,
                        )
                    )
                write(path, jsonl(results))
                print(f"{output.name}: {len(results)}/{len(rows)}", flush=True)
                continue
            torch.cuda.empty_cache()
    return results


def evaluate(checkpoint, output, conditions):
    """Score a saved SFT adapter under the requested conditions."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer, set_seed

    manifest, labels, prompts = load_inputs()
    checkpoint = checkpoint.resolve()
    step = json.loads((checkpoint / "trainer_state.json").read_text())["global_step"]
    output.mkdir(parents=True, exist_ok=True)
    protocol_file = output / "protocol.json"
    protocol = {
        "model": STUDENT[0],
        "revision": STUDENT[1],
        "checkpoint": step,
        "adapter_sha256": sha(checkpoint / "adapter_model.safetensors"),
        "labels_sha256": manifest["labels_sha256"],
        "prompt_sha256": manifest["prompt_sha256"],
        "first_pass_tokens": 2048,
        "retry_tokens": 4096,
        "do_sample": False,
        "enable_thinking": False,
    }
    if protocol_file.exists():
        assert json.loads(protocol_file.read_text()) == protocol
    else:
        save(protocol_file, protocol)
    summary_path = output / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if set(conditions) <= summary.keys():
        return

    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(STUDENT[0], revision=STUDENT[1])
    base = AutoModelForImageTextToText.from_pretrained(
        STUDENT[0],
        revision=STUDENT[1],
        dtype=torch.bfloat16,
    ).to("cuda")
    model = PeftModel.from_pretrained(base, checkpoint).eval()
    for condition in conditions:
        if condition in summary:
            continue
        rows = prompts[condition]
        folder = output / condition
        size = manifest["batch_sizes"][condition]
        initial = score(model, tokenizer, rows, labels, folder / "initial-2048", 2048, size)
        truncated = {row["problem_id"] for row in initial if row["truncated"]}
        replay = [row for row in rows if row["problem_id"] in truncated]
        retries = score(model, tokenizer, replay, labels, folder / "retry-4096", 4096, size)
        assert {row["problem_id"] for row in retries} == truncated
        by_id = {row["problem_id"]: row for row in retries}
        combined = [
            dict(row, retry_4096=by_id[row["problem_id"]]) if row["problem_id"] in by_id else row
            for row in initial
        ]
        write(folder / "responses.jsonl", jsonl(combined))
        correct = sum(row.get("retry_4096", row)["correct"] for row in combined)
        metrics = dict(
            correct=correct,
            total=len(rows),
            accuracy=correct / len(rows),
            correct_initial_2048=sum(row["correct"] for row in initial),
            rerun=len(retries),
            truncated_after_rerun=sum(row["truncated"] for row in retries),
        )
        save(folder / "metrics.json", metrics)
        summary[condition] = metrics
        save(summary_path, summary)
        print(f"{condition}: {correct}/{len(rows)}", flush=True)


def main():
    """Run the SFT evaluation command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=tuple(CONDITIONS))
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        load_inputs()
        print("Verified all four sets of 266 test inputs and labels.")
        return
    if args.checkpoint is None or args.output is None:
        parser.error("--checkpoint and --output are required for evaluation")
    evaluate(args.checkpoint, args.output, args.conditions)


if __name__ == "__main__":
    main()
