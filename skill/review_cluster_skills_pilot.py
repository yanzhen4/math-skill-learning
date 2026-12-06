"""Fixed quarter: dual review per version, at most two feedback rewrites."""

import argparse
import collections
import fcntl
import os
import subprocess
from pathlib import Path

from skill import build_cluster_skills_pilot as old
from skill.prompts.cluster import DISTILL, REWRITE, SOLVE, STATIC, TRANSFER

BASE = old.OUT
OUT = BASE / "dual-review-v2"
KEEP = {"C0102-G1", "C0116-G1", "C0119-G1", "C0436-G1", "C0567-G1", "C0641-G1"}


def call(key, prompt, data):
    """Call the model with a receipt key prefixed for this review round."""
    return old.call("v2-" + key, prompt, data)


def save(p, x):
    """Write a value as indented JSON, replacing the file atomically."""
    old.save(p, x)


def read(p):
    """Load a JSON file."""
    return old.read(p)


def validation_ids(g):
    """Return the development problems used to test a group's skill across problems."""
    # One preselected development problem per evaluation cluster; rest stay held out.
    return g["test_ids"] if g["side"] == "training" else g["test_ids"][:1]


def passed(static, validations):
    """Return whether the static review and every cross-problem audit approve the skill."""
    keys = (
        "skill_applicable",
        "skill_sufficient",
        "followed_skill",
        "answer_correct",
        "reasoning_correct",
    )
    return (
        static.get("approved") is True
        and static.get("needs_human_review") is False
        and bool(validations)
        and all(
            all(v["audit"].get(k) is True for k in keys)
            and v["audit"].get("needs_human_review") is False
            for v in validations
        )
    )


def prepare():
    """Load the pilot groups and earlier findings, and pin the immutable v2 review config."""
    groups, lookup = old.prepare()
    audit = read(old.DATA / "pilot-review.json")
    findings = {x["group_id"]: x for x in audit["findings"]}
    assert not KEEP.intersection(findings)
    kept = {gid: old.digest(read(BASE / "groups" / (gid + ".json"))) for gid in sorted(KEEP)}
    config = dict(
        version=2,
        groups=[g["group_id"] for g in groups],
        kept_group_hashes=kept,
        max_rewrites=2,
        development_ids={
            g["group_id"]: validation_ids(g) for g in groups if g["group_id"] not in KEEP
        },
        untouched_final_test_ids={
            g["group_id"]: g["test_ids"][1:] for g in groups if g["side"] == "evaluation"
        },
        prompt_hash=old.digest([STATIC, TRANSFER, REWRITE]),
        original_manifest_hash=old.digest(read(BASE / "manifest.json")),
        initial_review_findings=findings,
        policy=(
            "Both static and transfer reviews every round; at most two rewrites. "
            "Evaluation development feedback excluded from final testing."
        ),
    )
    p = OUT / "config.json"
    if p.exists() and read(p) != config:
        raise RuntimeError("Immutable v2 config changed")
    save(p, config)
    return groups, lookup, findings


def run_group(g, lookup, findings):
    """Review and rewrite one group's skill for up to three versions, saving each round."""
    gid = g["group_id"]
    dest = OUT / "groups" / (gid + ".json")
    if dest.exists() and read(dest).get("finished"):
        return
    if gid in KEEP:
        original = read(BASE / "groups" / (gid + ".json"))
        save(
            dest,
            dict(
                group_id=gid,
                status="retained_previous_review",
                finished=True,
                original_sha256=old.digest(original),
                skill=original["skill"],
            ),
        )
        return
    evidence = {}
    for pid in [g["source_id"]] if g["side"] == "evaluation" else g["problem_ids"]:
        path = BASE / "solutions" / gid / (pid + ".json")
        verified = read(path) if path.exists() else old.solve_verified(gid, pid, lookup[pid])
        save(path, verified)
        if pid == g["source_id"]:
            evidence = verified
    r = dict(
        group_id=gid,
        side=g["side"],
        source_id=g["source_id"],
        source_question=lookup[g["source_id"]]["problem"],
        development_ids=validation_ids(g),
        rounds=[],
        status="reviewing",
        finished=False,
    )
    if evidence.get("approved") is not True:
        r.update(status="source_needs_review", finished=True, source=evidence)
        save(dest, r)
        return
    source = dict(problem=r["source_question"], approved_solution=evidence["solution"])
    previous = BASE / "groups" / (gid + ".json")
    prior = read(previous) if previous.exists() else {}
    skill = prior.get("skill") or old.call(gid + "-distill", DISTILL, source)
    needs_split = False
    for version in range(3):
        tag = f"{gid}-round{version}"
        assert all(k in skill for k in ["name", "when_to_use", "procedure", "pitfall_check"])
        static = call(
            tag + "-static",
            STATIC,
            dict(**source, skill=skill, previous_independent_findings=findings.get(gid)),
        )
        current = dict(
            version=version,
            skill=skill,
            skill_sha256=old.digest(skill),
            static_audit=static,
            validation=[],
            needs_split=needs_split,
        )
        r["rounds"].append(current)
        save(dest, r)
        # Run cross-problem verification even when static review fails.
        for pid in validation_ids(g):
            row = lookup[pid]
            solution = call(
                tag + "-" + pid + "-solve",
                SOLVE
                + (
                    "\n实际使用给定skill；明确哪些步骤来自skill、哪些关键步骤需自行补充。"
                    "若不适用，说明原因。"
                ),
                dict(problem=row["problem"], skill=skill),
            )
            audit = call(
                tag + "-" + pid + "-audit",
                TRANSFER,
                dict(
                    problem=row["problem"],
                    skill=skill,
                    candidate_solution=solution,
                    reference_solution=row["solution"],
                    automatic_check=old.score(solution, row["solution"]),
                ),
            )
            current["validation"].append(
                dict(problem_id=pid, problem=row["problem"], answer=solution, audit=audit)
            )
            save(dest, r)
        current["passed"] = passed(static, current["validation"]) and not needs_split
        save(dest, r)
        if current["passed"]:
            r.update(status="ready_for_user_review", finished=True, rewrites=version, skill=skill)
            save(
                OUT / "approved_skills" / (gid + ".json"),
                dict(
                    skill=skill,
                    sha256=old.digest(skill),
                    version=version,
                    approved_at=old.now(),
                    development_ids=validation_ids(g),
                ),
            )
            break
        if version == 2:
            r.update(status="needs_manual_review", finished=True, rewrites=2, skill=skill)
            break
        rewritten = call(
            tag + "-rewrite",
            REWRITE,
            dict(
                source=source,
                skill=skill,
                static_feedback=static,
                cross_problem_feedback=current["validation"],
                independent_findings=findings.get(gid),
            ),
        )
        skill = rewritten["skill"]
        needs_split = rewritten.get("needs_split", False)
        current["rewrite"] = rewritten
        save(dest, r)
    r["completed_at"] = old.now()
    save(dest, r)


def progress(current=None, status="running"):
    """Write the run summary to the progress file of this run and of the base directory."""
    groups_dir = OUT / "groups"
    records = [read(p) for p in sorted(groups_dir.glob("*.json"))] if groups_dir.exists() else []
    counts = dict(collections.Counter(r["status"] for r in records))
    summary = dict(
        status=status,
        current_group=current,
        finished_groups=sum(r.get("finished", False) for r in records),
        total_groups=65,
        retained_groups=6,
        counts=counts,
        updated_at=old.now(),
        run_directory=str(OUT),
    )
    save(OUT / "progress.json", summary)
    save(BASE / "progress.json", summary)


def main():
    """Run the dual review over all pilot groups, or only pin the config with --prepare-only."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (BASE / "pipeline.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    groups, lookup, findings = prepare()
    if a.prepare_only:
        print(
            "Prepared: 6 preserved; 59 dual-review groups; max 2 rewrites; "
            "10 evaluation development questions, 50 final tests held out."
        )
        return
    status = subprocess.run(
        [str(Path.home() / ".local/bin/agent"), "status"],
        capture_output=True,
        text=True,
        check=True,
    )
    if "yanzhen4@stanford.edu" not in status.stdout:
        raise RuntimeError("Account mismatch")
    save(
        BASE / "local_process.json",
        dict(pid=os.getpid(), started_at=old.now(), script=__file__, version=2),
    )
    current = None
    try:
        # Record retained results first so live totals reflect all six.
        for g in sorted(groups, key=lambda x: x["group_id"] not in KEEP):
            current = g["group_id"]
            progress(current)
            print(old.now(), current, flush=True)
            run_group(g, lookup, findings)
            progress(current)
        progress(status="awaiting_user_review")
    except Exception as e:
        save(
            OUT / "last_error.json",
            dict(error=str(e), type=type(e).__name__, group=current, at=old.now()),
        )
        progress(current, status="blocked")
        raise


if __name__ == "__main__":
    main()
