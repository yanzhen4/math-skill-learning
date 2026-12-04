"""Resumable, source-only skill construction pilot; stops after fixed quarter."""
import argparse
import collections
import fcntl
import hashlib
import html
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from self_derived_skills.reward import math_reward, last_boxed_content
from skill.prompts.cluster import AUDIT, DISTILL, SKILL_AUDIT, SOLVE, TRANSFER_AUDIT
OUT = ROOT / 'output/runs/cluster-skills-quarter-v1'
MODEL = 'claude-opus-5-5-medium'

def now(): return datetime.now(timezone.utc).isoformat()
def digest(x): return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
def read(p): return json.loads(p.read_text())
def lines(p): return [json.loads(x) for x in p.read_text().splitlines()]
def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix + '.tmp')
    t.write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n'); t.replace(p)

def stratify(items, n):
    bins = collections.defaultdict(list)
    for x in items: bins[(x['subject'], min(len(x['problem_ids']), 5), x.get('pool','eval'))].append(x)
    rng = random.Random(230)
    for key in sorted(bins): rng.shuffle(bins[key])
    selected = []
    # Proportional allocation with deterministic largest remainders.
    counts = {k: int(n*len(v)/len(items)) for k,v in bins.items()}
    for k in sorted(bins, key=lambda k: (-(n*len(bins[k])/len(items)-counts[k]), k))[:n-sum(counts.values())]: counts[k] += 1
    for k in sorted(bins): selected.extend(bins[k][:counts[k]])
    rng.shuffle(selected)
    return selected

def prepare():
    lookup = {x['problem_id']: x for x in lines(ROOT/'data/analysis/math-skill-clusters-v1/assignments.jsonl')}
    base = ROOT/'data/analysis/training-cluster-quality-v1/full-review'
    train = []
    for pool, file in [('recommended','recommended_groups.jsonl'),('reserve','reserve_groups.jsonl')]:
        for g in lines(base/file):
            # Deterministic source; never choose based on downstream validation results.
            ids = g['problem_ids']
            train.append(dict(group_id=g['group_id'], side='training', pool=pool, method=g['method'], subject=lookup[ids[0]]['subject'], source_id=ids[0], problem_ids=ids, test_ids=ids[1:]))
    ev = []
    for g in read(ROOT/'data/analysis/skill-transfer-315-v3-one-source/cluster_split.json'):
        ev.append(dict(group_id=g['cluster'], side='evaluation', subject=lookup[g['source_id']]['subject'], source_id=g['source_id'], test_ids=g['test_ids'], problem_ids=[g['source_id']]+g['test_ids']))
    assert len(train)==219 and len(ev)==39
    chosen = stratify(train,55)+stratify(ev,10)
    ids = [p for g in chosen for p in g['problem_ids']]
    assert len(ids)==len(set(ids))
    manifest = dict(version=1, model=MODEL, seed=230, groups=chosen, question_count=len(ids), question_records_sha256=digest({i:lookup[i] for i in ids}), source_policy='existing evaluation sources; first listed retained question per training subgroup', distillation_policy='source question and approved solution only', prompt_hash=digest([SOLVE,AUDIT,DISTILL,SKILL_AUDIT,TRANSFER_AUDIT]))
    path=OUT/'manifest.json'
    if path.exists() and read(path)!=manifest: raise RuntimeError('Manifest changed')
    save(path,manifest)
    return chosen,lookup

def call(key, instruction, data, *, decode=None, active_path=None):
    prompt=instruction+'\n'+json.dumps(data,ensure_ascii=False)
    receipt=OUT/'responses'/f'{key}.json'
    if receipt.exists():
        r=read(receipt)
        if r['request_hash']!=digest(prompt): raise RuntimeError('Cached request changed: '+key)
    else:
        save(active_path or OUT/'active_call.json',dict(key=key, started_at=now()))
        env=os.environ.copy()
        for k in ('CURSOR_API_KEY','OPENAI_API_KEY'): env.pop(k,None)
        with tempfile.TemporaryDirectory(prefix='cs230-cluster-skill-') as cwd:
            proc=subprocess.run([str(Path.home()/'.local/bin/agent'),'--trust','--print','--mode','ask','--model',MODEL,'--output-format','json',prompt],cwd=cwd,env=env,capture_output=True,text=True,timeout=360)
        if proc.returncode: raise RuntimeError('Provider call failed: '+(proc.stderr or proc.stdout)[-1500:])
        response=json.loads(proc.stdout)
        if response.get('is_error') or response.get('subtype')!='success': raise RuntimeError('Provider returned unsuccessful response')
        r=dict(request_hash=digest(prompt),completed_at=now(),response=response)
        save(receipt,r)
    if decode is not None:
        return decode(r['response'].get('result'))
    text=r['response']['result'].strip()
    if text.startswith('```'): text=text.split('\n',1)[1].rsplit('```',1)[0].strip()
    result=json.loads(text)
    if not isinstance(result,dict): raise ValueError('Expected JSON object')
    return result

def score(solution, reference):
    try:
        return dict(match=bool(math_reward(solution.get('final_answer', ''),last_boxed_content(reference))),status='parsed')
    except Exception as e: return dict(match=None,status='needs_review',error=type(e).__name__)

def solve_verified(group, pid, row):
    key=group+'-'+pid
    solution=call(key+'-solve',SOLVE,dict(problem=row['problem']))
    for attempt in range(2):
        auto=score(solution,row['solution'])
        audit=call(key+f'-audit{attempt}',AUDIT,dict(problem=row['problem'],candidate_solution=solution,reference_solution=row['solution'],automatic_check=auto))
        if audit.get('answer_correct') is True and audit.get('reasoning_correct') is True and audit.get('needs_human_review') is False:
            return dict(solution=solution, audit=audit, automatic_check=auto, approved=True)
        if attempt==0:
            solution=call(key+'-repair',SOLVE+'\n根据审核意见重新独立推导，禁止直接抄录参考答案。',dict(problem=row['problem'],previous_solution=solution,audit_issues=audit))
    return dict(solution=solution,audit=audit,automatic_check=auto,approved=False)

def render():
    records=[read(p) for p in sorted((OUT/'groups').glob('*.json'))] if (OUT/'groups').exists() else []
    body=['<meta charset="utf-8"><title>首批 skill 验收</title><style>body{font:16px system-ui;max-width:1050px;margin:40px auto;line-height:1.6}pre{white-space:pre-wrap;background:#f6f7f9;padding:18px}summary{font-weight:bold;cursor:pointer}</style><h1>首批 skill 验收</h1><p>Opus 生成与独立调用审核；用户验收待完成。评估侧 skill 在测试前冻结。</p>']
    for r in records:
        body.append('<details><summary>'+html.escape(r['group_id']+' · '+r['status'])+'</summary><pre>'+html.escape(json.dumps(r,ensure_ascii=False,indent=2))+'</pre></details>')
    (OUT/'review.html').write_text('\n'.join(body))
    return records

def run_group(g,lookup):
    gp=OUT/'groups'/(g['group_id']+'.json')
    if gp.exists() and read(gp).get('finished'): return
    r={**g,'status':'solving','source_question':lookup[g['source_id']]['problem'],'source':None,'validation':[]}
    # Evaluation held-out solutions are never generated before skill freeze.
    solved={}
    for pid in (g['problem_ids'] if g['side']=='training' else [g['source_id']]):
        solved[pid]=solve_verified(g['group_id'],pid,lookup[pid])
        save(OUT/'solutions'/g['group_id']/(pid+'.json'),solved[pid])
    r['source']=solved[g['source_id']]
    if not r['source']['approved']:
        r.update(status='source_needs_review',finished=True);save(gp,r);return
    evidence=dict(problem=r['source_question'],approved_solution=r['source']['solution'])
    skill=call(g['group_id']+'-distill',DISTILL,evidence)
    for attempt in range(2):
        assert all(k in skill for k in ['name','when_to_use','procedure','pitfall_check'])
        audit=call(g['group_id']+f'-skill-audit{attempt}',SKILL_AUDIT,dict(**evidence,skill=skill))
        if audit.get('approved') is True and audit.get('needs_human_review') is False: break
        if attempt==0: skill=call(g['group_id']+'-skill-repair',DISTILL,dict(**evidence,previous_skill=skill,audit=audit))
    r.update(skill=skill,skill_audit=audit)
    if audit.get('approved') is not True or audit.get('needs_human_review') is not False:
        r.update(status='skill_needs_review',finished=True);save(gp,r);return
    freeze=OUT/'frozen_skills'/(g['group_id']+'.json')
    if not freeze.exists(): save(freeze,dict(skill=skill,sha256=digest(skill),frozen_at=now(),source_id=g['source_id']))
    assert read(freeze)['sha256']==digest(skill)
    for pid in g['test_ids']:
        row=lookup[pid]
        answer=call(g['group_id']+'-'+pid+'-transfer',SOLVE+'\n请实际使用所给skill，说明每一步怎样应用；若不适用须指出。',dict(problem=row['problem'],skill=skill))
        audit=call(g['group_id']+'-'+pid+'-transfer-audit',TRANSFER_AUDIT,dict(problem=row['problem'],skill=skill,candidate_solution=answer,reference_solution=row['solution'],automatic_check=score(answer,row['solution'])))
        r['validation'].append(dict(problem_id=pid,problem=row['problem'],answer=answer,audit=audit))
        save(gp,r)
    r.update(status='ready_for_user_review',finished=True,completed_at=now());save(gp,r)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prepare-only',action='store_true');args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    groups,lookup=prepare()
    if args.prepare_only:
        print(json.dumps(dict(groups=len(groups),questions=read(OUT/'manifest.json')['question_count']),ensure_ascii=False));return
    status=subprocess.run([str(Path.home()/'.local/bin/agent'),'status'],capture_output=True,text=True,check=True)
    assert 'yanzhen4@stanford.edu' in status.stdout
    save(OUT/'local_process.json',dict(pid=os.getpid(),started_at=now(),script=__file__))
    try:
        for g in groups:
            print(now(),g['side'],g['group_id'],flush=True)
            save(OUT/'progress.json',dict(status='running',current_group=g['group_id'],finished_groups=len([r for r in render() if r.get('finished')]),total_groups=len(groups),updated_at=now()))
            run_group(g,lookup);render()
        records=render()
        save(OUT/'progress.json',dict(status='awaiting_user_review',finished_groups=len(records),total_groups=len(groups),updated_at=now(),counts=dict(collections.Counter(r['status'] for r in records))))
    except Exception as exc:
        save(OUT/'last_error.json',dict(error=str(exc),type=type(exc).__name__,at=now()))
        save(OUT/'progress.json',dict(status='blocked',current_group=g['group_id'],updated_at=now(),error_type=type(exc).__name__))
        render();raise

if __name__=='__main__': main()
