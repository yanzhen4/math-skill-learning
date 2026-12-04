"""Generate resumable evaluation-only Opus skills; never add these to training."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from self_derived_skills.oracle_skill_prompts import ORACLE_TEACHER_PROMPT
from self_derived_skills.teacher_skills import parse_skill, sha256
from self_derived_skills.sft_prompts import STUDENT_PROMPT


def save(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def jsonl(path, rows):
    tmp = path.with_suffix('.jsonl.tmp')
    tmp.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prepare-only', action='store_true')
    ap.add_argument('--run-name', default='opus-eval50-oracle-skills-v1')
    ap.add_argument('--model', default='claude-opus-5-5-medium')
    args = ap.parse_args()
    out = ROOT / 'output/runs' / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / 'responses').mkdir(exist_ok=True)
    lock = (out / 'generation.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = ROOT / 'data/datasets/math500_sft_eval50_prompts.jsonl'
    rows = [json.loads(l) for l in source.read_text().splitlines()]
    assert len(rows) == len({r['problem_id'] for r in rows}) == 50
    inputs = [{'problem_id': r['problem_id'], 'problem': r['problem']} for r in rows]
    config = dict(model=args.model, account='yanzhen4@stanford.edu', total=50,
                  source_sha256=sha256(source.read_text()), prompt=ORACLE_TEACHER_PROMPT,
                  reference_answers_provided=False, trajectories_provided=False,
                  purpose='oracle evaluation diagnostic only; excluded from training and test450',
                  candidate_policy='one generated skill plus three original candidates; seeded shuffle',
                  seed=230, math_applicability_audit='pending', max_requests_per_question=6)
    cp = out / 'generation_config.json'
    if cp.exists() and json.loads(cp.read_text()) != config:
        raise ValueError('Immutable configuration changed')
    save(cp, config)
    jsonl(out / 'inputs.jsonl', inputs)
    if args.prepare_only:
        print('Prepared 50 question-only requests; zero model calls', flush=True)
        return
    cli = str(Path.home() / '.local/bin/agent')
    status = subprocess.run([cli, 'status'], capture_output=True, text=True, check=True)
    if config['account'] not in status.stdout:
        raise RuntimeError('Cursor account differs from approved account')
    fp = out / 'request_failures.json'
    failures = json.loads(fp.read_text()) if fp.exists() else {}
    skills, prompts, labels = [], [], []
    env = os.environ.copy()
    for key in ('CURSOR_API_KEY', 'OPENAI_API_KEY'):
        env.pop(key, None)
    with tempfile.TemporaryDirectory(prefix='cs230-oracle-eval-') as work:
        for r, evidence in zip(rows, inputs):
            pid = r['problem_id']
            receipt_path = out / 'responses' / (pid + '.json')
            prompt = ORACLE_TEACHER_PROMPT + json.dumps(evidence, ensure_ascii=False)
            while not receipt_path.exists() and failures.get(pid, 0) < 6:
                try:
                    result = subprocess.run([cli, '--trust', '--print', '--mode', 'ask',
                        '--model', args.model, '--output-format', 'json', prompt],
                        cwd=work, env=env, capture_output=True, text=True, timeout=240)
                    if result.returncode:
                        raise RuntimeError(result.stderr[-2000:] or result.stdout[-2000:])
                    response = json.loads(result.stdout)
                    if response.get('is_error') or response.get('subtype') != 'success':
                        raise RuntimeError(str(response.get('result', response)))
                    # Save paid successful responses before validation to avoid duplicate billing.
                    save(receipt_path, dict(problem_id=pid, request_sha256=sha256(prompt),
                         completed_at=datetime.now(timezone.utc).isoformat(), response=response))
                except (subprocess.TimeoutExpired, RuntimeError, ValueError) as exc:
                    failures[pid] = failures.get(pid, 0) + 1
                    save(fp, failures)
                    error = str(exc)
                    save(out / 'last_error.json', dict(problem_id=pid, error=error,
                         attempts=failures[pid], at=datetime.now(timezone.utc).isoformat()))
                    if re.search(r'quota|usage limit|credit|unauth|login|billing|rate.limit|policy|not allowed|prohibited', error, re.I):
                        raise RuntimeError('Provider/account blocker; see last_error.json') from exc
                    print(f'{pid}: request failure {failures[pid]}/6', flush=True)
            if receipt_path.exists():
                receipt = json.loads(receipt_path.read_text())
                skill = parse_skill(receipt['response']['result'], pid)
                skills.append(skill)
                old = r['messages'][0]['content'].split('Candidate skills:\n', 1)[1]
                candidates = re.split(r'\n\nS[1-4]: ', old)
                candidates[0] = re.sub(r'^S1: ', '', candidates[0])
                assert len(candidates) == 4
                rng = random.Random('230:' + pid)
                kept = rng.sample(list(enumerate(candidates)), 3)
                mixed = [(text, False, r['candidate_source_ids'][i]) for i, text in kept]
                mixed.append((skill['skill'], True, pid))
                rng.shuffle(mixed)
                body = '\n\n'.join(f'S{i+1}: {x[0]}' for i, x in enumerate(mixed))
                prompts.append({**r, 'messages': [{'role': 'user', 'content':
                    STUDENT_PROMPT + '\n\nProblem:\n' + r['problem'] + '\n\nCandidate skills:\n' + body}],
                    'candidate_source_ids': [x[2] for x in mixed]})
                labels.append(dict(problem_id=pid, oracle_skill_id=next(
                    f'S{i+1}' for i, x in enumerate(mixed) if x[1]), audit_status='pending'))
            jsonl(out / 'skills.jsonl', skills)
            jsonl(out / 'eval_prompts.jsonl', prompts)
            jsonl(out / 'oracle_labels.jsonl', labels)
            save(out / 'progress.json', dict(completed=len(skills), total=50,
                complete=len(skills)==50, pass_finished=False, last_problem_id=pid,
                audit_status='pending', updated_at=datetime.now(timezone.utc).isoformat()))
            print(f'{len(skills)}/50 saved; {pid}', flush=True)
    save(out / 'progress.json', dict(completed=len(skills), total=50,
         complete=len(skills)==50, pass_finished=True, audit_status='pending',
         skipped=[r['problem_id'] for r in rows if failures.get(r['problem_id'], 0)>=6],
         updated_at=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
