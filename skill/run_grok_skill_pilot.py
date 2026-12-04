"""Two independent Grok workers; same dual-review protocol; five-group pilot."""
import argparse
import collections
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from skill import build_cluster_skills_pilot as old
from skill import review_cluster_skills_pilot as review
from skill.prompts.cluster import AUDIT, DISTILL, REWRITE, SOLVE, STATIC, TRANSFER

BASE=old.OUT
OUT=BASE/'grok47-pilot-v1'
MODEL='grok-4.7-high'

def worker(gid):
    config=old.read(OUT/'config.json')
    g=next(x for x in config['groups'] if x['group_id']==gid)
    lookup={x['problem_id']:x for x in old.lines(old.ROOT/'data/analysis/math-skill-clusters-v1/assignments.jsonl')}
    work=OUT/'work'/gid;work.mkdir(parents=True,exist_ok=True)
    lock=(work/'worker.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    old.OUT=work;old.MODEL=MODEL;review.BASE=work;review.OUT=OUT
    old.save(work/'process.json',dict(pid=os.getpid(),model=MODEL,started_at=old.now()))
    # All pilot calls are Grok, including independent solutions and initial skill.
    try:
        review.run_group(g,lookup,{})
    except Exception as e:
        old.save(work/'last_error.json',dict(error=str(e),type=type(e).__name__,at=old.now()))
        raise

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--worker');ap.add_argument('--prepare-only',action='store_true');a=ap.parse_args()
    if a.worker:return worker(a.worker)
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(BASE/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=OUT/'config.json'
    if not cfg.exists():
        groups=old.read(BASE/'manifest.json')['groups']
        candidates=[g for g in groups if not (BASE/'groups'/(g['group_id']+'.json')).exists() and not (BASE/'dual-review-v2/groups'/(g['group_id']+'.json')).exists()]
        selected=[];subjects=set()
        for g in candidates:
            if g['subject'] not in subjects and g['side']=='training':selected.append(g);subjects.add(g['subject'])
            if len(selected)==5:break
        if len(selected)<5:
            selected += [g for g in candidates if g not in selected][:5-len(selected)]
        assert len(selected)==5 and len({g['group_id'] for g in selected})==5
        old.save(cfg,dict(model=MODEL,fast=False,concurrency=2,groups=selected,max_rewrites=2,prompts_sha256=old.digest([SOLVE,AUDIT,DISTILL,STATIC,TRANSFER,REWRITE]),initial_generation='fresh Grok for clean pilot',scope='five existing first-quarter groups; stop for quality review'))
    config=old.read(cfg)
    if a.prepare_only:
        print(json.dumps(config,ensure_ascii=False,indent=2));return
    identity=subprocess.run([str(Path.home()/'.local/bin/agent'),'status'],capture_output=True,text=True,check=True)
    assert 'yanzhen4@stanford.edu' in identity.stdout
    old.save(OUT/'process.json',dict(pid=os.getpid(),started_at=old.now(),model=MODEL))
    old.save(BASE/'execution_policy.json',dict(model=MODEL,fast=False,concurrency=2,opus_stopped=True,active_run=str(OUT),scope='pilot5 then review; first quarter total65 remains',updated_at=old.now()))
    def launch(g):
        gid=g['group_id'];path=OUT/'groups'/(gid+'.json')
        if path.exists() and old.read(path).get('finished'):return gid,0
        with (OUT/(gid+'.log')).open('a') as log:
            result=subprocess.run([sys.executable,'-u',__file__,'--worker',gid],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        return gid,result.returncode
    failures=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        tasks=iter(config['groups']);active={}
        def add():
            g=next(tasks,None)
            if g:active[pool.submit(launch,g)]=g['group_id']
        add();add()
        while active:
            done,_=concurrent.futures.wait(active,timeout=5,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                gid,code=future.result();del active[future]
                if code:failures.append(gid)
                if not failures:add()
            records=[old.read(p) for p in (OUT/'groups').glob('*.json')] if (OUT/'groups').exists() else []
            old.save(OUT/'progress.json',dict(status='running' if active else ('blocked' if failures else 'awaiting_quality_review'),active_groups=list(active.values()),finished_groups=sum(r.get('finished',False) for r in records),total_groups=5,failures=failures,counts=dict(collections.Counter(r['status'] for r in records)),updated_at=old.now()))
    print('Pilot ended; inspect results before expanding.',flush=True)

if __name__=='__main__':main()
