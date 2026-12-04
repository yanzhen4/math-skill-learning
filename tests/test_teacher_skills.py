"""Guard the teacher evidence boundary and paired evaluation accounting."""

import json
from pathlib import Path

import pytest

from self_derived_skills.source_comparison import summarize_source_comparison
from self_derived_skills.teacher_skills import parse_skill, prepare_inputs


def test_inputs_preserve_all_attempts_and_exclude_reference_fields():
    """All 480 requests contain the unmodified four attempts and no gold fields."""
    root = Path(__file__).resolve().parents[1]
    inputs = prepare_inputs(root)
    source = [
        json.loads(line)
        for line in (root / "output/runs/skills-seed230/rollouts/rollouts.jsonl")
        .read_text()
        .splitlines()
    ]
    assert len(inputs) == 480
    for evidence, row in zip(inputs, source, strict=True):
        assert set(evidence) == {"problem_id", "problem", "attempts"}
        assert evidence["problem_id"] == row["problem_id"]
        assert len(evidence["attempts"]) == 4
        for supplied, original in zip(evidence["attempts"], row["rollouts"], strict=True):
            assert set(supplied) == {"attempt", "completion", "correct", "truncated"}
            for field in ("completion", "correct", "truncated"):
                assert supplied[field] == original[field]


def test_wrong_teacher_source_id_rejected():
    """Never attach a skill to a different source question."""
    output = json.dumps({"problem_id": "wrong", "name": "x", "when_to_use": "y", "procedure": "z"})
    with pytest.raises(ValueError, match="Wrong source"):
        parse_skill(output, "expected")


def test_optional_null_metadata_does_not_discard_teacher_output():
    """Preserve auxiliary metadata without injecting it into the student's prompt."""
    output = json.dumps(
        {
            "problem_id": "a",
            "name": "x",
            "when_to_use": "y",
            "procedure": ["First step.", "Second step."],
            "when_to_use_word_count": None,
            "note": "Keep signs consistent.",
        }
    )
    parsed = parse_skill(output, "a")
    assert parsed["when_to_use_word_count"] is None
    assert "word_count" not in parsed["skill"]
    assert "Keep signs consistent." in parsed["skill"]
    assert "First step.\nSecond step." in parsed["skill"]


def test_final_escaped_delimiter_repaired_without_changing_guidance():
    """Repair a malformed final JSON quote while retaining the teacher's words."""
    output = json.dumps(
        {
            "problem_id": "a",
            "name": "x",
            "when_to_use": "y",
            "procedure": "Multiply the three face areas.",
        }
    )
    malformed = output[:-2] + '\\"}'
    assert parse_skill(malformed, "a")["procedure"] == "Multiply the three face areas."


def test_paired_summary_counts_problems_and_ignores_unpaired_rows():
    """A missing condition cannot enter the paired denominator or significance claim."""

    def record(pid, condition, successes):
        return {
            "problem_id": pid,
            "condition": condition,
            "rollouts": [
                {"correct": i < successes, "truncated": False, "completion_tokens": 8}
                for i in range(4)
            ],
        }

    records = [
        record("a", "no_skill", 0),
        record("a", "opus_skill", 4),
        record("b", "no_skill", 4),
        record("b", "opus_skill", 2),
        record("c", "no_skill", 0),
    ]
    result = summarize_source_comparison(records, resamples=100)
    assert result["n_paired_problems"] == 2
    assert result["accuracy"] == {"no_skill": 0.5, "opus_skill": 0.75}
    assert result["accuracy_difference"] == 0.25
    assert result["improved_problems"] == result["worsened_problems"] == 1
    assert not result["positive_ci_on_complete_experiment"]
    with pytest.raises(ValueError, match="Duplicate"):
        summarize_source_comparison(records + [records[0]], resamples=100)
