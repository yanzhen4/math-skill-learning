"""Tests for the transfer-ablation questions, frozen prompts, and metrics."""

import hashlib
import json

import pytest

from grpo.prompts.transfer import no_skill_prompt_rows, placebo_prompt_rows, skill_prompt_rows
from grpo.transfer import (
    PROMPTS_MANIFEST,
    SKILLS_V2,
    TEST_PROMPTS,
    TRAIN_PROMPTS,
    UNSCORABLE_TRAINING_IDS,
    build_prompt_files,
    load_test_questions,
    load_training_questions,
    read_jsonl,
    summarize_transfer,
)
from grpo.prompts.math import build_math_messages
from sft.prompts.demonstrations import STUDENT_PROMPT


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


def test_skill_rows_hide_the_relevant_skill_among_seeded_distractors():
    """The own skill appears once, at the labelled position, with distinct distractors."""
    skills = {
        g: {"name": g, "when_to_use": "w", "procedure": ["p", "q"], "pitfall_check": "c"}
        for g in "abcdef"
    }
    questions = [
        {"problem_id": str(i), "cluster": "c", "problem": "Find x.", "answer": "1"}
        for i in range(20)
    ]
    for num_distractors, size in ((0, 1), (3, 4), (None, 6)):
        rows = skill_prompt_rows(questions, skills, "cluster", num_distractors)
        assert rows == skill_prompt_rows(questions, skills, "cluster", num_distractors)
        for row in rows:
            groups = row["candidate_groups"]
            assert len(groups) == len(set(groups)) == size
            assert groups[int(row["relevant_skill"][1:]) - 1] == "c"
            content = row["messages"][0]["content"]
            assert content.startswith(
                STUDENT_PROMPT + "\n\nProblem:\nFind x.\n\nCandidate skills:\n"
            )
            assert f"S{size}: {groups[-1]}\nWhen to use: w\nProcedure:\n1. p\n2. q\n" in content
    positions = {r["relevant_skill"] for r in skill_prompt_rows(questions, skills, "cluster", 3)}
    assert positions == {"S1", "S2", "S3", "S4"}


def test_plain_skill_rows_add_only_the_skills_to_the_no_skill_prompt():
    """Plain rows keep the student rows' draw and end with the exact no-skill prompt."""
    skills = {
        g: {"name": g, "when_to_use": "w", "procedure": ["p"], "pitfall_check": "c"}
        for g in "abcdef"
    }
    questions = [
        {"problem_id": str(i), "cluster": "c", "problem": "Find x.", "answer": "1"}
        for i in range(5)
    ]
    student = skill_prompt_rows(questions, skills, "cluster", 3)
    plain = skill_prompt_rows(questions, skills, "cluster", 3, plain=True)
    no_skill = build_math_messages("Find x.")[0]["content"]
    for s, p in zip(student, plain, strict=True):
        assert {k: v for k, v in p.items() if k != "messages"} == {
            k: v for k, v in s.items() if k != "messages"
        }
        content = p["messages"][0]["content"]
        assert content.startswith(
            f"Here are some general tips that may help:\n- {s['candidate_groups'][0]}\n"
        )
        assert content.endswith("\n\n" + no_skill)
        assert content.count("When to use: w") == 4


def test_placebo_rows_show_one_seeded_skill_from_another_cluster():
    """The placebo is never the question's own skill, varies by question, and is reproducible."""
    skills = {
        g: {"name": g, "when_to_use": "w", "procedure": ["p"], "pitfall_check": "c"}
        for g in "abcdef"
    }
    questions = [
        {"problem_id": str(i), "cluster": "abcdef"[i % 6], "problem": "Find x.", "answer": "1"}
        for i in range(30)
    ]
    rows = placebo_prompt_rows(questions, skills, "cluster")
    assert rows == placebo_prompt_rows(questions, skills, "cluster")
    for question, row in zip(questions, rows, strict=True):
        (placebo,) = row["candidate_groups"]
        assert placebo != question["cluster"]
        assert row["relevant_skill"] is None
        assert row["messages"] == build_math_messages(
            "Find x.", [f"{placebo}\nWhen to use: w\nProcedure:\n1. p\nPitfalls and check: c"]
        )
    assert len({row["candidate_groups"][0] for row in rows}) == 6


def test_frozen_prompt_files_match_their_manifest_and_the_current_data():
    """Committed prompt files are exactly what the builder produces and what the manifest hashes."""
    manifest = json.loads(PROMPTS_MANIFEST.read_text())
    expected = build_prompt_files()
    assert set(expected) < set(manifest)
    for name, rows in expected.items():
        folder = TRAIN_PROMPTS if name.startswith("train_") else TEST_PROMPTS
        path = folder / f"{name}.jsonl"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[name]["sha256"]
        assert read_jsonl(path) == rows


def test_summarize_transfer_reports_overall_and_cluster_average():
    """A hand-computed example: the cluster average weighs each cluster equally."""

    def result(cluster, correct):
        """Build one result."""
        return {"cluster": cluster, "correct": correct, "truncated": False, "completion_tokens": 10}

    summary = summarize_transfer(
        [result("a", True), result("a", True), result("a", False), result("b", False)]
    )
    assert summary["accuracy"] == pytest.approx(2 / 4)
    assert summary["cluster_macro_accuracy"] == pytest.approx((2 / 3 + 0) / 2)


def test_nocheck_rows_drop_only_the_pitfalls_and_check_field():
    """Without the check, each prompt equals the original minus its "Pitfalls and check" lines."""
    skills = {
        g: {"name": g, "when_to_use": "w", "procedure": ["p"], "pitfall_check": f"check {g}"}
        for g in "abcdef"
    }
    questions = [
        {"problem_id": str(i), "cluster": "abcdef"[i % 6], "problem": "Find x.", "answer": "1"}
        for i in range(12)
    ]
    pairs = [
        (
            skill_prompt_rows(questions, skills, "cluster", 0, plain=True),
            skill_prompt_rows(questions, skills, "cluster", 0, plain=True, with_check=False),
        ),
        (
            placebo_prompt_rows(questions, skills, "cluster"),
            placebo_prompt_rows(questions, skills, "cluster", with_check=False),
        ),
    ]
    for with_check, without in pairs:
        for a, b in zip(with_check, without, strict=True):
            assert a["candidate_groups"] == b["candidate_groups"]
            (group,) = a["candidate_groups"]
            text = a["messages"][0]["content"]
            assert f"\nPitfalls and check: check {group}" in text
            expected = text.replace(f"\nPitfalls and check: check {group}", "")
            assert b["messages"][0]["content"] == expected
            assert "Pitfalls and check" not in b["messages"][0]["content"]
