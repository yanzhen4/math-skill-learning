"""Generate resumable Sonnet multi-skill demonstrations using Cursor subscription."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from self_derived_skills.sft_prompts import STUDENT_PROMPT, TEACHER_PROMPT
from self_derived_skills.reward import math_reward

OUT = ROOT / 'output/runs/sonnet-sft-480-v1'
MODEL = 'claude-sonnet-5-5-medium'

def save(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)

def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

def write_lines(path, rows):
    tmp = path.with_suffix('.jsonl.tmp')
    tmp.write_text(''.join(json.dumps(x, ensure_ascii=False)+'\n' for x in rows))
    tmp.replace(path)

def prepare():
    bank = json.loads((ROOT/'output/runs/opus-static-480-v1/bank.json').read_text())['entries']
    evidence = {x['problem_id']: x for x in lines(ROOT/'output/runs/opus-static-480-v1/inputs.jsonl')}
    train = {x['problem_id']: x for x in lines(ROOT/'data/training/math/train.jsonl')}
    words = [set(re.findall(r'[a-z]+', x['skill'].lower())) for x in bank]
    rows = []
    for i, source in enumerate(bank):
        pid = source['problem_id']; problem = train[pid]
        same = [j for j, x in enumerate(bank) if j != i and train[x['problem_id']]['subject'] == problem['subject']]
        same.sort(key=lambda j: (-len(words[i]&words[j])/max(1,len(words[i]|words[j])),j))
        other = [j for j,x in enumerate(bank) if train[x['problem_id']]['subject'] != problem['subject']]
        rng = random.Random(230+i)
        chosen = [i, *same[:2], rng.choice(other)]; rng.shuffle(chosen)
        candidates = [{'id':f'S{k+1}','skill':bank[j]['skill']} for k,j in enumerate(chosen)]
        rows.append({'problem_id':pid,'problem':problem['problem'],'reference_answer':problem['answer'],
                     'reference_solution':problem['solution'],'old_attempts':evidence[pid]['attempts'],
                     'candidates':candidates,'candidate_sources':[bank[j]['problem_id'] for j in chosen]})
    assert len(rows) == 480 and len({r['problem_id'] for r in rows}) == 480
    return rows

def validate(result, row):
    issues = []
    if result.get('problem_id') != row['problem_id']: issues.append('problem_id mismatch')
    if result.get('status') != 'ok': issues.append('teacher flagged needs_review')
    selected = result.get('selected_skill')
    if selected not in {'S1','S2','S3','S4'}: issues.append('invalid selection')
    acceptable = result.get('acceptable_skill_ids',[])
    if selected not in acceptable or any(x not in {'S1','S2','S3','S4'} for x in acceptable): issues.append('invalid acceptable IDs')
    target = result.get('target','')
    if not target.startswith(f'Selected skill: {selected}') or 'Reason:' not in target: issues.append('format')
    try:
        correct = math_reward(target,row['reference_answer']) == 1
    except Exception:
        correct = False
    if not correct: issues.append('final answer verification failed')
    checks = result.get('skill_execution_checks',[])
    if not checks or any(not c.get('evidence') or c['evidence'] not in target for c in checks): issues.append('missing execution excerpts')
    return {'problem_id':row['problem_id'],'local_passed':not issues,'issues':issues,
            'answer_correct':correct,'independent_reasoning_audit':'pending',
            'base_correct_count':sum(bool(a['correct']) for a in row['old_attempts']),
            'teacher_assessment':result}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--limit',type=int,default=480); parser.add_argument('--prepare-only',action='store_true'); args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'responses').mkdir(exist_ok=True)
    lock=(OUT/'generation.lock').open('w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=prepare()
    manifest={'model':MODEL,'teacher_prompt':TEACHER_PROMPT,'student_prompt':STUDENT_PROMPT,'count':480,
              'inputs_sha256':hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
              'candidate_method':'own skill + two same-subject lexical Jaccard neighbors + one other-subject skill; seeded shuffle',
              'base_all_wrong':sum(all(not a['correct'] for a in r['old_attempts']) for r in rows),
              'independent_audit':'pending'}
    mp=OUT/'manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest: raise ValueError('Frozen settings changed')
    save(mp,manifest); write_lines(OUT/'teacher_inputs.jsonl',rows)
    if args.prepare_only: print(json.dumps({k:v for k,v in manifest.items() if 'prompt' not in k})); return
    cli=str(Path.home()/'.local/bin/agent')
    status=subprocess.run([cli,'status'],capture_output=True,text=True,check=True)
    if 'yanzhen4@stanford.edu' not in status.stdout: raise RuntimeError('Unexpected Cursor account')
    accepted=[]; audits=[]; usage={}
    deferred_path = OUT / "deferred.json"
    deferred = json.loads(deferred_path.read_text()) if deferred_path.exists() else {}
    failures_path = OUT / "request_failures.json"
    failures = json.loads(failures_path.read_text()) if failures_path.exists() else {}
    for pid, record in list(deferred.items()):
        failures.setdefault(pid, [{"error": record["reason"]}] * record.get("attempts_this_pass", 2))
        if len(failures[pid]) < 6:
            del deferred[pid]
    save(deferred_path, deferred)
    save(failures_path, failures)
    env=os.environ.copy()
    for key in ['CURSOR_API_KEY','OPENAI_API_KEY']: env.pop(key,None)
    with tempfile.TemporaryDirectory(prefix='cs230-sonnet-sft-') as tmp:
        for row in rows[:args.limit]:
            pid=row['problem_id']; path=OUT/'responses'/f'{pid}.json'
            if pid in deferred and not path.exists():
                continue
            if path.exists(): receipt=json.loads(path.read_text())
            else:
                teacher={k:v for k,v in row.items() if k != 'candidate_sources'}
                prompt=TEACHER_PROMPT+'\nINPUT:\n'+json.dumps(teacher,ensure_ascii=False)
                for attempt in range(len(failures.get(pid, [])), 6):
                    try:
                        run=subprocess.run([cli,'--trust','--print','--mode','ask','--model',MODEL,'--output-format','json',prompt],cwd=tmp,env=env,capture_output=True,text=True,timeout=420)
                        error = run.stderr[-800:] if run.returncode else ''
                        if not error and run.returncode:
                            error = f'CLI return code {run.returncode}'
                    except subprocess.TimeoutExpired:
                        error = 'Request timed out after 420 seconds'
                    if not error:
                        break
                    failures.setdefault(pid, []).append({'error': error, 'at': datetime.now(timezone.utc).isoformat()})
                    save(failures_path, failures)
                    if any(word in error.lower() for word in ['quota', 'usage limit', 'unauthenticated', 'not logged in', 'insufficient credit']):
                        raise RuntimeError(f'Account or quota error: {error}')
                    if attempt < 5:
                        print(f'Retrying {pid}: attempt {attempt+2}/6', flush=True)
                        time.sleep(3)
                else:
                    deferred[pid] = {'reason': failures[pid][-1]['error'], 'attempts_this_pass': len(failures[pid]), 'status': 'failed_after_six_attempts'}
                    save(deferred_path, deferred)
                    print(f'Deferred {pid} after six failed attempts', flush=True)
                    continue
                response=json.loads(run.stdout)
                if response.get('is_error') or response.get('subtype')!='success': raise RuntimeError(f'Cursor request failed for {pid}')
                receipt={'problem_id':pid,'model':MODEL,'request_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'response':response}
                save(path,receipt)
            for k,v in receipt['response'].get('usage',{}).items():
                if isinstance(v,(int,float)): usage[k]=usage.get(k,0)+v
            try:
                raw=receipt['response']['result'].strip()
                if raw.startswith('```'): raw=raw.split('\n',1)[1].rsplit('```',1)[0]
                result=json.loads(raw); audit=validate(result,row)
            except Exception as e:
                audit={'problem_id':pid,'local_passed':False,'issues':[str(e)]}
            audits.append(audit)
            if audit['local_passed']:
                content=STUDENT_PROMPT+'\n\nProblem:\n'+row['problem']+'\n\nCandidate skills:\n'+'\n\n'.join(c['id']+': '+c['skill'] for c in row['candidates'])
                accepted.append({'problem_id':pid,'messages':[{'role':'user','content':content},{'role':'assistant','content':result['target']}]})
            write_lines(OUT/'train.jsonl',accepted); save(OUT/'audit.json',audits)
            save(OUT/'progress.json',{'completed':len(audits),'accepted_local':len(accepted),'needs_review':len(audits)-len(accepted),'total':480,'deferred':len(deferred),'processed':len(audits)+len(deferred),'pass_finished':len(audits)+len(deferred)==480,'complete':len(audits)==480,'usage':usage,'updated_at':datetime.now(timezone.utc).isoformat()})
            print(f'{len(audits)}/480 local-pass={len(accepted)} {pid}',flush=True)

if __name__=='__main__':
    try: main()
    except Exception as exc:
        if OUT.exists(): save(OUT/'last_error.json',{'error':str(exc),'at':datetime.now(timezone.utc).isoformat()})
        raise
