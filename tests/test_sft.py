"""Check completion-only loss boundaries and reject invalid training examples."""

import json

import pytest

from self_derived_skills.sft import encode_example, load_sft_rows, validate_source_run


class Tokenizer:
    """Small deterministic tokenizer for boundary tests."""

    def apply_chat_template(self, messages, **kwargs):
        """Use the same assistant prefix for inference and training."""
        prefix = "USER:" + messages[0]["content"] + "\nASSISTANT:"
        return prefix if len(messages) == 1 else prefix + messages[1]["content"] + "~"

    def __call__(self, text, **kwargs):
        """Map each character to one token."""
        return {"input_ids": list(map(ord, text))}


def row():
    """Return one student conversation."""
    return {
        "problem_id": "p1",
        "messages": [
            {"role": "user", "content": "Question and skills"},
            {"role": "assistant", "content": "Selected skill: S1; answer 4"},
        ],
    }


def test_loss_only_covers_answer_and_end_token():
    """Question and skill tokens never become supervised labels."""
    encoded = encode_example(row(), Tokenizer(), 500, 100)
    labels = encoded["labels"]
    target = row()["messages"][1]["content"] + "~"
    assert [x for x in labels if x != -100] == list(map(ord, target))
    assert labels[0] == -100
    assert len(labels) == len(encoded["input_ids"])


def test_long_answer_fails_without_truncation():
    """Never silently discard the final answer to fit a token limit."""
    with pytest.raises(ValueError, match="Length limit exceeded"):
        encode_example(row(), Tokenizer(), 500, 3)


def test_training_split_and_duplicates(tmp_path):
    """Reject held-out questions and duplicate source IDs."""
    allowed = tmp_path / "allowed.jsonl"
    allowed.write_text(json.dumps({"problem_id": "p1"}) + "\n")
    source = tmp_path / "train.jsonl"
    source.write_text(json.dumps(row()) + "\n")
    assert len(load_sft_rows(source, allowed)) == 1
    source.write_text((json.dumps(row()) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        load_sft_rows(source, allowed)
    allowed.write_text(json.dumps({"problem_id": "held-out"}) + "\n")
    with pytest.raises(ValueError, match="non-training"):
        load_sft_rows(source, allowed)


def test_unfinished_generation_cannot_train(tmp_path):
    """Prevent allocating a GPU while teacher generation is still changing."""
    (tmp_path / "progress.json").write_text(json.dumps({"complete": False}))
    with pytest.raises(ValueError, match="still in progress"):
        validate_source_run(tmp_path)
