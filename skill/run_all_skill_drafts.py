"""Create source-only drafts for all configured clusters, retaining reviewed versions."""

import fcntl
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from skill import build_cluster_skills_pilot as old
from skill import run_cluster_skill_batches as batch
from skill.prompts.cluster import PROMPT

BASE = old.OUT
OUT = BASE / "all-skill-drafts-v1"
BATCH_SIZE = 10
MODEL = batch.MODEL


def prepare():
    """Collect all 258 groups, carry over reviewed skills, and build each source input."""
    first_quarter, lookup = old.prepare()
    groups = {g["group_id"]: g for g in first_quarter}
    directory = old.DATA / "training-groups"
    for filename in ("recommended_groups.jsonl", "reserve_groups.jsonl"):
        for row in old.lines(directory / filename):
            groups.setdefault(
                row["group_id"],
                dict(
                    group_id=row["group_id"],
                    side="training",
                    source_id=row["problem_ids"][0],
                ),
            )
    split = old.DATA / "cluster_split.json"
    for row in old.read(split):
        groups.setdefault(
            row["cluster"],
            dict(
                group_id=row["cluster"],
                side="evaluation",
                source_id=row["source_id"],
            ),
        )
    assert sum(g["side"] == "training" for g in groups.values()) == 219
    assert sum(g["side"] == "evaluation" for g in groups.values()) == 39
    batches = [BASE / "dual-review-v2/groups", batch.OUT / "groups"]
    for directory in batches:
        for path in directory.glob("*.json"):
            record = old.read(path)
            if record.get("status") not in ("ready_for_user_review", "retained_previous_review"):
                continue
            group = groups[path.stem]
            output = OUT / "skills" / path.name
            if not output.exists():
                old.save(
                    output,
                    {
                        **{k: group[k] for k in ("group_id", "side", "source_id")},
                        "status": "previously_reviewed",
                        "skill": record["skill"],
                        "review_record": str(path),
                    },
                )
    sources = {}
    for gid, group in groups.items():
        source = lookup[group["source_id"]]
        sources[gid] = dict(
            problem_id=gid, problem=source["problem"], reference_solution=source["solution"]
        )
    return groups, sources


def generate(index, ids, groups, sources):
    """Draft skills for one batch of groups, retrying the groups still missing a valid skill."""
    # The only shared writer in the original provider wrapper is the active-call
    # file. Give each batch its own file and use distinct receipt keys.
    active = OUT / "active_calls" / f"batch-{index:03}.json"
    instruction = PROMPT + (
        "\n输入为 JSONL。逐条处理，保留每个 problem_id；返回且只返回 "
        '{"records":[{"problem_id":"原ID","result":{"name":"…","when_to_use":"…",'
        '"procedure":["…"],"pitfall_check":"…"}}]}。每个 ID 恰好一次。'
    )
    pending = dict.fromkeys(ids)
    errors = []
    try:
        for attempt in range(3):
            key = f"batch-{index:03}-attempt{attempt}"
            payload = {
                "input_jsonl": "\n".join(
                    json.dumps(sources[g], ensure_ascii=False) for g in pending
                )
            }
            result = None
            for retry in range(3):
                try:
                    result = old.call(
                        key, instruction, payload, decode=batch.decode_output, active_path=active
                    )
                    break
                except batch.OutputFormatError as error:
                    errors.append(str(error))
                    break
                except RuntimeError as error:
                    if not batch.RATE_LIMIT_PATTERN.search(str(error)) or retry == 2:
                        raise
                    time.sleep(20 * (retry + 1))
            records = result.get("records") if isinstance(result, dict) else None
            if not isinstance(records, list):
                continue
            seen = {}
            for record in records:
                if isinstance(record, dict) and isinstance(record.get("problem_id"), str):
                    seen.setdefault(record["problem_id"], []).append(record.get("result"))
            for gid in list(pending):
                values = seen.get(gid, [])
                if len(values) == 1 and batch.valid_skill(values[0]):
                    group = groups[gid]
                    old.save(
                        OUT / "skills" / f"{gid}.json",
                        dict(
                            group_id=gid,
                            side=group["side"],
                            source_id=group["source_id"],
                            status="draft_pending_review",
                            model=MODEL,
                            skill=values[0],
                        ),
                    )
                    del pending[gid]
            if not pending:
                break
        return dict(batch=index, missing=list(pending), format_errors=errors)
    finally:
        active.unlink(missing_ok=True)


def report(groups, start, status, errors):
    """Write the progress summary and the combined skills.jsonl from all saved drafts."""
    rows = [old.read(p) for p in sorted((OUT / "skills").glob("*.json"))]
    received = {r["group_id"] for r in rows}
    old.save(
        OUT / "progress.json",
        dict(
            status=status,
            started_at=start,
            updated_at=old.now(),
            total=len(groups),
            available=len(rows),
            previously_reviewed=sum(r["status"] == "previously_reviewed" for r in rows),
            draft_pending_review=sum(r["status"] == "draft_pending_review" for r in rows),
            missing=[g for g in groups if g not in received],
            errors=errors,
        ),
    )
    tmp = OUT / "skills.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(OUT / "skills.jsonl")


def main():
    """Draft every group without a skill, two batches at a time, then write the report."""
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (BASE / "pipeline.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    account = subprocess.run(
        [str(Path.home() / ".local/bin/agent"), "status"],
        capture_output=True,
        text=True,
        check=True,
    )
    if "yanzhen4@stanford.edu" not in account.stdout:
        raise RuntimeError("Cursor account mismatch")
    groups, sources = prepare()
    config_path = OUT / "config.json"
    if config_path.exists():
        config = old.read(config_path)
        assert config["source_hash"] == old.digest(sources)
    else:
        pending = [g for g in groups if not (OUT / "skills" / f"{g}.json").exists()]
        config = dict(
            started_at=old.now(),
            model=MODEL,
            concurrency=2,
            batch_size=BATCH_SIZE,
            source_hash=old.digest(sources),
            batches=[pending[i : i + BATCH_SIZE] for i in range(0, len(pending), BATCH_SIZE)],
        )
        old.save(config_path, config)
    start = config["started_at"]
    old.OUT, old.MODEL = OUT, MODEL
    old.save(
        BASE / "local_process.json",
        dict(pid=os.getpid(), model=MODEL, started_at=old.now(), script=__file__),
    )
    errors = []
    report(groups, start, "running", errors)
    with ThreadPoolExecutor(max_workers=2) as workers:
        jobs = iter(
            (i, ids)
            for i, ids in enumerate(config["batches"], 1)
            if any(not (OUT / "skills" / f"{g}.json").exists() for g in ids)
        )
        active = {}

        def submit():
            """Submit the next batch that still lacks a skill, if any remain."""
            job = next(jobs, None)
            if job:
                i, ids = job
                active[workers.submit(generate, i, ids, groups, sources)] = i

        submit()
        submit()
        stop_submitting = False
        while active:
            future = next(as_completed(active))
            i = active.pop(future)
            try:
                result = future.result()
                if result["missing"]:
                    errors.append(result)
            except Exception as error:
                errors.append(dict(batch=i, error=str(error)))
                stop_submitting = True
            report(groups, start, "running", errors)
            if not stop_submitting:
                submit()
    complete = all((OUT / "skills" / f"{g}.json").exists() for g in groups)
    report(groups, start, "drafts_complete" if complete else "incomplete", errors)


if __name__ == "__main__":
    main()
