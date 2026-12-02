"""Tests for the transfer-ablation questions, frozen prompts, and metrics."""

import hashlib
import json

import pytest

from self_derived_skills.prompts import build_math_messages
from self_derived_skills.transfer import (
    PROMPTS_DIR,
    SKILLS_V2,
    UNSCORABLE_TRAINING_IDS,
    load_test_questions,
    load_training_questions,
    no_skill_prompt_rows,
    read_jsonl,
    summarize_transfer,
)


def test_test_questions_cover_the_split_with_gold_answers():
    """All 266 test questions load with a gold answer; 13 were in phase 1 GRPO's training."""
    questions = load_test_questions()
    assert len({q["problem_id"] for q in questions}) == 266
    assert len({q["cluster"] for q in questions}) == 39
    assert all(q["answer"] for q in questions)
    assert sum(q["seen_phase1_grpo"] for q in questions) == 13


def test_training_questions_exclude_sources_unscorable_and_test_questions():
    """RL trains only on application questions that are scorable and disjoint from the test."""
    ids = {q["problem_id"] for q in load_training_questions()}
    sources = {s["source_id"] for s in read_jsonl(SKILLS_V2) if s["side"] == "training"}
    assert len(ids) == 558
    assert not ids & {q["problem_id"] for q in load_test_questions()}
    assert not ids & sources
    assert not ids & UNSCORABLE_TRAINING_IDS


def test_no_skill_rows_use_the_plain_math_prompt_without_the_problem_field():
    """The no-skill condition is the prompt phase 1 GRPO trained and evaluated on."""
    question = {"problem_id": "a", "cluster": "c", "problem": "Find x.", "answer": "1"}
    row = no_skill_prompt_rows([question])[0]
    assert row["messages"] == build_math_messages("Find x.")
    assert "problem" not in row


def test_frozen_prompt_files_match_their_manifest_and_the_current_data():
    """Committed prompt files are exactly what the builder produces and what the manifest hashes."""
    manifest = json.loads((PROMPTS_DIR / "manifest.json").read_text())
    expected = {
        "test_no_skill": no_skill_prompt_rows(load_test_questions()),
        "train_no_skill": no_skill_prompt_rows(load_training_questions()),
    }
    for name, rows in expected.items():
        path = PROMPTS_DIR / f"{name}.jsonl"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[name]["sha256"]
        assert read_jsonl(path) == rows


def test_summarize_transfer_reports_overall_unseen_and_cluster_average():
    """A hand-computed example: clusters weigh equally and seen questions drop out of unseen."""

    def result(cluster, correct, seen=False):
        """Build one result."""
        return {
            "cluster": cluster,
            "correct": correct,
            "seen_phase1_grpo": seen,
            "truncated": False,
            "completion_tokens": 10,
        }

    summary = summarize_transfer(
        [result("a", True, seen=True), result("a", True), result("a", False), result("b", False)]
    )
    assert summary["accuracy"] == pytest.approx(2 / 4)
    assert summary["cluster_macro_accuracy"] == pytest.approx((2 / 3 + 0) / 2)
    assert summary["unseen_by_phase1_grpo"]["n"] == 3
    assert summary["unseen_by_phase1_grpo"]["accuracy"] == pytest.approx(1 / 3)
