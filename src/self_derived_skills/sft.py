"""Prepare full-answer supervised examples with prompt tokens masked from loss."""

import hashlib
import json
from pathlib import Path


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


def encode_example(row: dict, tokenizer, max_sequence: int, max_completion: int) -> dict:
    """Mask the exact inference prefix; fail rather than truncate a demonstration."""
    messages = row["messages"]
    prefix = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    prompt_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    if ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(f"Chat template prefix mismatch: {row['problem_id']}")
    completion_length = len(ids) - len(prompt_ids)
    if not 0 < completion_length <= max_completion or len(ids) > max_sequence:
        raise ValueError(
            f"Length limit exceeded: {row['problem_id']}: "
            f"total={len(ids)}, completion={completion_length}"
        )
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": [-100] * len(prompt_ids) + ids[len(prompt_ids) :],
    }


def prepare_sft(rows: list[dict], tokenizer, config: dict) -> tuple[list[dict], dict]:
    """Tokenize all samples and report exact supervised and total token counts."""
    encoded = [
        encode_example(r, tokenizer, config["max_sequence_length"], config["max_completion_length"])
        for r in rows
    ]
    report = {
        "examples": len(rows),
        "max_total_tokens": max(len(r["input_ids"]) for r in encoded),
        "max_completion_tokens": max(sum(t != -100 for t in r["labels"]) for r in encoded),
        "supervised_tokens": sum(sum(t != -100 for t in r["labels"]) for r in encoded),
        "prompt_loss": False,
        "truncated_examples": 0,
        "independent_reasoning_audit": "pending",
        "data_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
    }
    return encoded, report


def validate_source_run(source: Path) -> None:
    """Require finished generation and locally accepted rows before allocating a GPU."""
    progress = json.loads((source / "progress.json").read_text())
    finished = progress.get("complete") or progress.get("pass_finished")
    processed = progress.get("processed", progress.get("completed", 0))
    if not finished or processed != progress["total"]:
        raise ValueError("SFT generation is still in progress; no training started")
    rows = [json.loads(line) for line in (source / "train.jsonl").read_text().splitlines()]
    audits = {r["problem_id"]: r for r in json.loads((source / "audit.json").read_text())}
    if not rows or len(rows) != progress["accepted_local"]:
        raise ValueError("SFT accepted-row count mismatch")
    for row in rows:
        if not audits.get(row["problem_id"], {}).get("local_passed"):
            raise ValueError("SFT sample did not pass local validation")
