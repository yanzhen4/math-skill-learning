"""Validate demonstrations through LLaMA-Factory's actual supervised processor."""

import hashlib
import json
from pathlib import Path


def prepare_factory_data(rows: list[dict], tokenizer, config: dict, output: Path) -> dict:
    """Export ShareGPT records and reject truncation or loss-mask mismatches."""
    from llamafactory.data import get_template_and_fix_tokenizer
    from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
    from llamafactory.hparams import DataArguments
    from transformers import AutoProcessor

    model_processor = AutoProcessor.from_pretrained(
        config["model_name_or_path"], revision=config["model_revision"]
    )
    args = DataArguments(
        template=config["template"],
        enable_thinking=False,
        train_on_prompt=False,
        cutoff_len=config["cutoff_len"],
        packing=False,
    )
    template = get_template_and_fix_tokenizer(tokenizer, args)
    processor = SupervisedDatasetProcessor(template, tokenizer, model_processor, args)
    lengths, targets = [], []
    for row in rows:
        messages = row["messages"]
        pairs = template.encode_multiturn(tokenizer, messages, "", "")
        if len(pairs) != 1:
            raise ValueError("Expected a single supervised turn")
        prefix, answer = pairs[0]
        if len(prefix) + len(answer) > config["cutoff_len"] or len(answer) > 2048:
            raise ValueError(f"SFT token limit exceeded for {row['problem_id']}")
        ids, labels = processor._encode_data_example(
            messages[:1],
            messages[1:],
            "",
            "",
            [],
            [],
            [],
        )
        if ids != prefix + answer or labels != [-100] * len(prefix) + answer:
            raise ValueError(f"LLaMA-Factory masking mismatch for {row['problem_id']}")
        supervised = tokenizer.decode(answer, skip_special_tokens=False)
        if messages[1]["content"] not in supervised or "<think>" in supervised:
            raise ValueError(f"Answer changed or thinking supervised: {row['problem_id']}")
        lengths.append(len(ids))
        targets.append(len(answer))
    output.mkdir(parents=True, exist_ok=True)
    (output / "train.json").write_text(
        json.dumps([{"messages": r["messages"]} for r in rows], ensure_ascii=False, indent=2) + "\n"
    )
    (output / "dataset_info.json").write_text(
        json.dumps(
            {
                "cs230_skills": {
                    "file_name": "train.json",
                    "formatting": "sharegpt",
                    "columns": {"messages": "messages"},
                    "tags": {
                        "role_tag": "role",
                        "content_tag": "content",
                        "user_tag": "user",
                        "assistant_tag": "assistant",
                    },
                }
            },
            indent=2,
        )
        + "\n"
    )
    return {
        "framework": "llamafactory",
        "examples": len(rows),
        "max_total_tokens": max(lengths),
        "max_completion_tokens": max(targets),
        "supervised_tokens": sum(targets),
        "prompt_loss": False,
        "truncated_examples": 0,
        "independent_reasoning_audit": "pending",
        "data_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
    }
