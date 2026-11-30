"""Verify actual Qwen3.5 LLaMA-Factory templates and no-truncation preflight."""

import json
from pathlib import Path

import pytest


def test_factory_preflight_and_truncation(tmp_path):
    """Keep the exact target supervised and fail before clipping any answer."""
    pytest.importorskip("llamafactory")
    import yaml
    from transformers import AutoTokenizer

    from self_derived_skills.llamafactory_sft import prepare_factory_data

    config = yaml.safe_load(Path("configs/llamafactory_sft.yaml").read_text())
    tokenizer = AutoTokenizer.from_pretrained(
        config["model_name_or_path"], revision=config["model_revision"], local_files_only=True
    )
    rows = [
        {
            "problem_id": "fixture",
            "messages": [
                {"role": "user", "content": "Compute 2+2. S1: Add the numbers."},
                {
                    "role": "assistant",
                    "content": "Selected skill: S1\nReason: Addition.\n2+2=4. \\boxed{4}",
                },
            ],
        }
    ]
    report = prepare_factory_data(rows, tokenizer, config, tmp_path)
    assert report["examples"] == 1
    assert not report["prompt_loss"]
    assert report["truncated_examples"] == 0
    saved = json.loads((tmp_path / "train.json").read_text())
    assert saved[0]["messages"] == rows[0]["messages"]
    info = json.loads((tmp_path / "dataset_info.json").read_text())
    assert info["cs230_skills"]["formatting"] == "sharegpt"
    config["cutoff_len"] = 4
    with pytest.raises(ValueError, match="token limit"):
        prepare_factory_data(rows, tokenizer, config, tmp_path)
