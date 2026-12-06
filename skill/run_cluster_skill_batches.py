"""One cluster per batch; six initial calls, four per skill rewrite."""

import collections
import fcntl
import json
import os
import re
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

from skill import build_cluster_skills_pilot as old
from skill import review_cluster_skills_pilot as review
from skill.prompts.cluster import AUDIT, DISTILL, REWRITE, SOLVE, STATIC, TRANSFER

BASE = old.OUT
OUT = BASE / "opus-cluster-batch-v1"
MODEL = "claude-opus-5-5-medium"
CONCURRENCY = 2
ACTIVE_PATH = None
LOOKUP = {}
FINDINGS = {}
RATE_LIMIT_RETRIES = 2
RATE_LIMIT_PATTERN = re.compile(r"\b429\b|rate.limit|too many requests", re.I)


def request_model(key, prompt, data, *, decode):
    """Call the model, waiting and retrying when the provider reports a rate limit."""
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        try:
            return old.call(key, prompt, data, decode=decode, active_path=ACTIVE_PATH)
        except RuntimeError as error:
            if not RATE_LIMIT_PATTERN.search(str(error)) or attempt == RATE_LIMIT_RETRIES:
                raise
            path = ACTIVE_PATH.with_suffix(".rate_limits.json")
            events = old.read(path) if path.exists() else []
            delay = 20 * (attempt + 1)
            events.append(dict(key=key, at=old.now(), delay_seconds=delay))
            old.save(path, events)
            time.sleep(delay)


class OutputFormatError(ValueError):
    """Model reply that is not valid JSON or lacks the required fields."""


FORMAT_RETRIES = 2
SOLVE_FIELDS = dict.fromkeys(("method", "solution", "verification", "final_answer"), str)
AUDIT_FIELDS = dict.fromkeys(("answer_correct", "reasoning_correct", "needs_human_review"), bool)
STATIC_FIELDS = dict(approved=bool, needs_human_review=bool, evidence=str, issues=list)
TRANSFER_FIELDS = {
    **AUDIT_FIELDS,
    **dict.fromkeys(("skill_applicable", "skill_sufficient", "followed_skill"), bool),
    **dict.fromkeys(("first_error", "error_type", "evidence"), str),
}
SKILL_FIELDS = dict(name=str, when_to_use=str, procedure=list, pitfall_check=str)


def has_fields(value, fields):
    """Return whether value is a dict whose listed fields all have the expected types."""
    return isinstance(value, dict) and all(
        isinstance(value.get(key), expected_type) for key, expected_type in fields.items()
    )


def valid_skill(value):
    """Return whether value is a four-field skill with three to six non-empty steps."""
    return (
        has_fields(value, SKILL_FIELDS)
        and all(isinstance(step, str) and step.strip() for step in value["procedure"])
        and 3 <= len(value["procedure"]) <= 6
    )


def decode_output(raw, *, rewrite=False):
    """Parse a model reply as JSON, tolerating a code fence and a short trailing note.

    With ``rewrite`` it also repairs a rewrite reply whose ``pitfall_check`` was emitted
    outside the ``skill`` object. Raises ``OutputFormatError`` otherwise.
    """
    if not isinstance(raw, str):
        raise OutputFormatError("Expected model response text")
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.partition("\n")[2].rsplit("```", 1)[0].strip()
    decoder = json.JSONDecoder()
    try:
        return decoder.decode(raw)
    except json.JSONDecodeError as error:
        try:
            value, end = decoder.raw_decode(raw)
            tail = raw[end:].strip()
            if (
                rewrite
                and isinstance(value, dict)
                and set(value) == {"skill", "pitfall_check"}
                and isinstance(value["skill"], dict)
                and set(value["skill"]) == {"name", "when_to_use", "procedure"}
                and tail.startswith(",")
            ):
                remainder = decoder.decode("{" + tail[1:])
                if set(remainder) == {"changes", "needs_split", "split_reason"}:
                    return {
                        "skill": {**value["skill"], "pitfall_check": value["pitfall_check"]},
                        **remainder,
                    }
            if tail and tail[0].isalpha() and "{" not in tail and "[" not in tail:
                return value
        except json.JSONDecodeError:
            pass
        raise OutputFormatError(str(error)) from error


def format_key(key, attempt):
    """Return the receipt key for a format retry of a request."""
    return key if attempt == 0 else f"{key}-format-retry{attempt}"


def object_call(key, prompt, data, validate, *, rewrite=False):
    """Request one JSON object, retrying with a stricter format note until it validates."""
    for attempt in range(FORMAT_RETRIES + 1):
        instruction = prompt
        if attempt:
            instruction += "\n只返回一个合法 JSON 对象，检查字段类型、转义和括号，不要附加说明。"
        try:
            result = request_model(
                format_key(key, attempt),
                instruction,
                data,
                decode=lambda raw: decode_output(raw, rewrite=rewrite),
            )
        except OutputFormatError as error:
            reason = str(error)
            continue
        if validate(result):
            return result
        reason = "Missing or invalid result fields"
    raise OutputFormatError(f"{key}: {reason}")


def batch_call(key, prompt, rows, fields):
    """Process several problems in one request and return the valid result for each ID.

    Problems with a missing, duplicated or invalid record are resent alone on a retry.
    """
    instruction = prompt + (
        "\n输入为JSONL。逐条处理，保留每个problem_id；"
        '仅输出JSON对象 {"records":[{"problem_id":"原ID","result":原任务要求的JSON对象}]}。'
        "不得遗漏或合并题目。"
    )
    pending = {row["problem_id"]: row for row in rows}
    accepted = {}
    for attempt in range(FORMAT_RETRIES + 1):
        request = instruction
        if attempt:
            request += "\n只处理本次输入中的题号。返回合法 JSON，每道题恰好一条记录。"
        data = {
            "input_jsonl": "\n".join(
                json.dumps(row, ensure_ascii=False) for row in pending.values()
            )
        }
        try:
            value = request_model(format_key(key, attempt), request, data, decode=decode_output)
        except OutputFormatError:
            continue
        records = value.get("records") if isinstance(value, dict) else None
        if not isinstance(records, list):
            continue
        counts = collections.Counter(
            record.get("problem_id")
            for record in records
            if isinstance(record, dict) and isinstance(record.get("problem_id"), str)
        )
        for record in records:
            if not isinstance(record, dict) or not isinstance(record.get("problem_id"), str):
                continue
            pid = record["problem_id"]
            if pid in pending and counts[pid] == 1 and has_fields(record.get("result"), fields):
                accepted[pid] = record["result"]
                del pending[pid]
        if not pending:
            return accepted
    raise OutputFormatError(f"{key}: missing or invalid records for {', '.join(pending)}")


def approved(audit):
    """Return whether a solution audit accepts both the answer and the reasoning."""
    return (
        audit.get("answer_correct") is True
        and audit.get("reasoning_correct") is True
        and audit.get("needs_human_review") is False
    )


def run(g, lookup, findings):
    """Solve and audit a group in batches, then review and rewrite its skill up to two times."""
    gid = g["group_id"]
    dest = OUT / "groups" / (gid + ".json")
    if dest.exists() and old.read(dest).get("finished"):
        return
    ids = g["problem_ids"] if g["side"] == "training" else [g["source_id"]]
    solutions = batch_call(
        gid + "-solve",
        SOLVE,
        [dict(problem_id=p, problem=lookup[p]["problem"]) for p in ids],
        SOLVE_FIELDS,
    )

    def audit_solutions(tag, sol):
        """Audit each solution against its reference solution in one batch."""
        rows = [
            dict(
                problem_id=p,
                problem=lookup[p]["problem"],
                candidate_solution=s,
                reference_solution=lookup[p]["solution"],
                automatic_check=old.score(s, lookup[p]["solution"]),
            )
            for p, s in sol.items()
        ]
        return batch_call(tag, AUDIT, rows, {**AUDIT_FIELDS, "evidence": str, "issues": list})

    audits = audit_solutions(gid + "-solutions-audit", solutions)
    bad = [p for p, a in audits.items() if not approved(a)]
    if bad:
        repaired = batch_call(
            gid + "-solutions-repair",
            SOLVE + "\n根据审核反馈订正解答。",
            [
                dict(
                    problem_id=p,
                    problem=lookup[p]["problem"],
                    previous_solution=solutions[p],
                    feedback=audits[p],
                )
                for p in bad
            ],
            SOLVE_FIELDS,
        )
        solutions.update(repaired)
        audits.update(audit_solutions(gid + "-solutions-reaudit", repaired))
    r = dict(
        group_id=gid,
        side=g["side"],
        solutions=solutions,
        solution_audits=audits,
        rounds=[],
        finished=False,
        status="reviewing",
    )
    if not approved(audits[g["source_id"]]):
        r.update(status="source_needs_review", finished=True)
        old.save(dest, r)
        return
    source = dict(
        problem=lookup[g["source_id"]]["problem"], approved_solution=solutions[g["source_id"]]
    )
    skill = object_call(gid + "-distill", DISTILL, source, valid_skill)
    split = False
    for version in range(3):
        tag = f"{gid}-round{version}"
        static = object_call(
            tag + "-static",
            STATIC,
            dict(**source, skill=skill, previous_independent_findings=findings.get(gid)),
            lambda result: has_fields(result, STATIC_FIELDS),
        )
        dev = review.validation_ids(g)
        answers = batch_call(
            tag + "-cross-solve",
            SOLVE + "\n实际应用给定skill；明确指出自行补充的关键方法。",
            [dict(problem_id=p, problem=lookup[p]["problem"], skill=skill) for p in dev],
            SOLVE_FIELDS,
        )
        cross = batch_call(
            tag + "-cross-audit",
            TRANSFER,
            [
                dict(
                    problem_id=p,
                    problem=lookup[p]["problem"],
                    skill=skill,
                    candidate_solution=answers[p],
                    reference_solution=lookup[p]["solution"],
                    automatic_check=old.score(answers[p], lookup[p]["solution"]),
                )
                for p in dev
            ],
            TRANSFER_FIELDS,
        )
        validation = [
            dict(problem_id=p, problem=lookup[p]["problem"], answer=answers[p], audit=cross[p])
            for p in dev
        ]
        current = dict(
            version=version,
            skill=skill,
            static_audit=static,
            validation=validation,
            passed=review.passed(static, validation) and not split,
        )
        r["rounds"].append(current)
        old.save(dest, r)
        if current["passed"]:
            r.update(status="ready_for_user_review", finished=True, rewrites=version, skill=skill)
            break
        if version == 2:
            r.update(status="needs_manual_review", finished=True, rewrites=2, skill=skill)
            break
        rewritten = object_call(
            tag + "-rewrite",
            REWRITE,
            dict(
                source=source,
                skill=skill,
                static_feedback=static,
                cross_problem_feedback=validation,
                independent_findings=findings.get(gid),
            ),
            lambda result: (
                has_fields(
                    result, dict(skill=dict, changes=list, needs_split=bool, split_reason=str)
                )
                and valid_skill(result["skill"])
            ),
            rewrite=True,
        )
        current["rewrite"] = rewritten
        old.save(dest, r)
        skill = rewritten["skill"]
        split = rewritten.get("needs_split", False)
    r["completed_at"] = old.now()
    old.save(dest, r)


def initialize_worker(lookup, findings):
    """Give a worker process the shared inputs and point the pilot helpers at this run."""
    global LOOKUP, FINDINGS
    LOOKUP, FINDINGS = lookup, findings
    old.OUT, old.MODEL = OUT, MODEL


def process_group(group):
    """Run one group in a worker, recording output-format failures for manual review."""
    global ACTIVE_PATH
    gid = group["group_id"]
    ACTIVE_PATH = OUT / "active_calls" / f"{gid}.json"
    print(old.now(), gid, flush=True)
    path = OUT / "groups" / f"{gid}.json"
    try:
        try:
            run(group, LOOKUP, FINDINGS)
        except OutputFormatError as error:
            record = old.read(path) if path.exists() else dict(group_id=gid, side=group["side"])
            record.update(
                status="format_needs_review",
                finished=True,
                format_error=str(error),
                completed_at=old.now(),
            )
            old.save(path, record)
            print(str(error), flush=True)
    except Exception as error:
        old.save(
            OUT / "worker_errors" / f"{gid}.json",
            dict(group_id=gid, error=str(error), type=type(error).__name__, at=old.now()),
        )
        raise
    finally:
        ACTIVE_PATH.unlink(missing_ok=True)
    return gid


def main():
    """Process the pilot groups not yet approved by the dual review, two at a time."""
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (BASE / "pipeline.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = old.read(BASE / "manifest.json")
    lookup = {x["problem_id"]: x for x in old.lines(old.DATA / "assignments.jsonl")}
    cfg = OUT / "config.json"
    if not cfg.exists():
        kept = {}
        for p in (BASE / "dual-review-v2/groups").glob("*.json"):
            r = old.read(p)
            if r["status"] in ["ready_for_user_review", "retained_previous_review"]:
                kept[r["group_id"]] = old.digest(r)
        groups = [g for g in manifest["groups"] if g["group_id"] not in kept]
        old.save(
            cfg,
            dict(
                model=MODEL,
                groups=groups,
                kept=kept,
                max_rewrites=2,
                calls_initial=6,
                calls_per_rewrite=4,
                scope="remaining first quarter only",
                evaluation_dev_policy=(
                    "one existing development question per cluster; remaining tests untouched"
                ),
                prompt_hash=old.digest([SOLVE, AUDIT, DISTILL, STATIC, TRANSFER, REWRITE]),
            ),
        )
    config = old.read(cfg)
    status = subprocess.run(
        [str(Path.home() / ".local/bin/agent"), "status"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "yanzhen4@stanford.edu" in status.stdout
    old.OUT = OUT
    old.MODEL = MODEL
    old.save(
        BASE / "local_process.json",
        dict(pid=os.getpid(), model=MODEL, started_at=old.now(), script=__file__),
    )
    old.save(
        BASE / "execution_policy.json",
        dict(
            model=MODEL,
            batch="one cluster per call",
            active_run=str(OUT),
            concurrency=CONCURRENCY,
        ),
    )
    findings = {x["group_id"]: x for x in old.read(old.DATA / "pilot-review.json")["findings"]}
    groups = {g["group_id"]: g for g in config["groups"]}

    def read_groups():
        """Load this run's group records keyed by group ID."""
        return {p.stem: old.read(p) for p in (OUT / "groups").glob("*.json")}

    existing = read_groups()
    pending = [g for gid, g in groups.items() if not existing.get(gid, {}).get("finished")]
    ids = {pid for g in pending for pid in g["problem_ids"]}
    lookup = {pid: lookup[pid] for pid in ids}

    def progress(active=(), status="running"):
        """Write the run summary to the progress file of this run and of the base directory."""
        rows = read_groups()
        active = list(active)
        summary = dict(
            status=status,
            current_group=active[0] if active else None,
            active_groups=active,
            concurrency=CONCURRENCY,
            total_groups=len(groups) + len(config["kept"]),
            retained_groups=len(config["kept"]),
            finished_groups=len(config["kept"])
            + sum(r.get("finished", False) for r in rows.values()),
            counts=dict(collections.Counter(r["status"] for r in rows.values())),
            run_directory=str(OUT),
            updated_at=old.now(),
        )
        old.save(OUT / "progress.json", summary)
        old.save(BASE / "progress.json", summary)

    active = {}
    failures = []
    queue = iter(pending)
    try:
        with ProcessPoolExecutor(
            max_workers=CONCURRENCY, initializer=initialize_worker, initargs=(lookup, findings)
        ) as workers:

            def submit_next():
                """Submit the next pending group to the worker pool, if any remain."""
                group = next(queue, None)
                if group:
                    future = workers.submit(process_group, group)
                    active[future] = group["group_id"]

            for _ in range(CONCURRENCY):
                submit_next()
            progress(active.values())
            while active:
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    gid = active.pop(future)
                    try:
                        future.result()
                    except Exception as error:
                        failures.append(
                            dict(group_id=gid, error=str(error), type=type(error).__name__)
                        )
                if not failures:
                    for _ in done:
                        submit_next()
                progress(active.values(), status="draining" if failures else "running")
        if failures:
            old.save(OUT / "last_error.json", dict(failures=failures, at=old.now()))
            progress(status="blocked")
        else:
            progress(status="awaiting_user_review")
    except Exception as error:
        old.save(
            OUT / "last_error.json", dict(error=str(error), type=type(error).__name__, at=old.now())
        )
        progress(status="blocked")
        raise


if __name__ == "__main__":
    main()
