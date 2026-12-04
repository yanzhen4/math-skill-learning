"""Resumable AWS oracle comparison followed by the two authorized SFT runs."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/opt/cs230')
PROJECT = ROOT / 'project'
OUT = ROOT / 'results/aws-oracle-sft-v1'
FIRST = ROOT / 'checkpoints/sft-lf-sonnet480-lr1e-5-60steps-seed230/final_adapter'
SKILLS = PROJECT / 'output/runs/opus-eval50-oracle-skills-v1'
PY = str(ROOT / 'venv/bin/python')


def write_state(stage, status, **extra):
    temp = OUT / 'state.tmp'
    temp.write_text(json.dumps(dict(stage=stage, status=status, updated_at=time.time(), **extra), indent=2))
    temp.replace(OUT / 'state.json')


def run(stage, args):
    write_state(stage, 'running')
    with (OUT / (stage + '.log')).open('a') as log:
        proc = subprocess.run([PY, '-u', *args], cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        write_state(stage, 'failed', exit_code=proc.returncode)
        raise RuntimeError(f'{stage} failed; inspect its log before resuming')


def verify_adapter(directory):
    audit = json.loads((directory / 'adapter_load_audit.json').read_text())
    delta = audit['enabled_vs_disabled_max_logit_difference']
    assert audit['model_class'] == 'Qwen3_5ForConditionalGeneration'
    assert audit['matched_tensors'] == 372 and audit['all_saved_values_loaded'] is True
    assert math.isfinite(delta) and delta > 0


def pair_eval_complete(directory, adapter, prompt_ids, prompt_hash):
    metrics_path = directory / 'metrics.json'
    if not metrics_path.is_file():
        return False
    settings = json.loads((directory / 'settings.json').read_text())
    assert settings == dict(loader='AutoModelForImageTextToText',
        adapter_verification='exact_keys_values_and_logit_delta_v1',
        model='Qwen/Qwen3.5-0.8B', revision='2fc06364715b967f1860aea9cf38778875588b17',
        prompts_sha256=prompt_hash, adapter=str(adapter) if adapter else None,
        max_new_tokens=2048, do_sample=False, enable_thinking=False, batch_size=4,
        dtype='bfloat16', kernel='default', experiment='eval50_oracle_skill_diagnostic')
    metrics = json.loads(metrics_path.read_text())
    rows = [json.loads(line) for line in (directory / 'results.jsonl').read_text().splitlines()]
    assert len(rows) == metrics['questions'] == 50
    assert {row['problem_id'] for row in rows} == prompt_ids
    assert sum(row['correct'] for row in rows) == metrics['correct']
    if adapter:
        verify_adapter(directory)
    return True


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'suite.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ.update(HF_HOME=str(ROOT/'cache/huggingface'), PYTHONPATH=str(PROJECT/'src'),
        WANDB_BASE_URL='https://api.forge.coreweave.com', WANDB_LOG_MODEL='false', WANDB_WATCH='false',
        WANDB_API_KEY=Path('/home/ubuntu/.config/cs230/wandb-key').read_text().strip())
    assert json.loads((FIRST/'trainer_state.json').read_text())['global_step'] == 60
    assert hashlib.sha256((FIRST/'adapter_model.safetensors').read_bytes()).hexdigest() == '2e08605ad6f48c8bdee995394ca6b29f0f03c47174d3125bd0f90b7514e39ddd'
    prompts = SKILLS/'eval_prompts.jsonl'
    prompt_hash = hashlib.sha256(prompts.read_bytes()).hexdigest()
    assert prompt_hash == 'c0f86deee74dc3d2f369800a04bd1766b8aa5e1a2b9ad427af1408e1c2ef4cc4'
    prompt_ids = {json.loads(line)['problem_id'] for line in prompts.read_text().splitlines()}
    assert len(prompt_ids) == 50
    common = ['experiments/evaluate_oracle_skills.py', '--skills-run', str(SKILLS)]
    preflight = OUT/'adapter_preflight'
    if not (preflight/'adapter_load_audit.json').is_file():
        run('adapter_preflight', common + ['--adapter', str(FIRST), '--output-dir', str(preflight), '--verify-only'])
    verify_adapter(preflight)
    for name, adapter in [('aws_base', None), ('aws_sft_lr1e-5_step60', FIRST)]:
        directory = OUT/name
        if not pair_eval_complete(directory, adapter, prompt_ids, prompt_hash):
            args = common + ['--output-dir', str(directory)]
            if adapter:
                args += ['--adapter', str(adapter)]
            run(name, args)
            assert pair_eval_complete(directory, adapter, prompt_ids, prompt_hash)
    write_state('oracle_pair', 'complete', human_math_audit='pending')
    plan = json.loads((PROJECT/'configs/sft_lr_sweep.json').read_text())
    for item in plan['runs'][1:]:
        name = item['run_name']
        output = PROJECT/'output/runs'/name
        checkpoint = ROOT/'checkpoints'/name
        run(name, ['experiments/train_sft.py', '--data', 'output/runs/sonnet-sft-frozen-v1/train.jsonl',
            '--output-dir', str(output), '--checkpoint-root', str(checkpoint), '--checkpoint-storage', 'aws-ebs',
            '--learning-rate', str(item['learning_rate']), '--max-steps', '60', '--eval-prompts', str(SKILLS/'eval_prompts.jsonl')])
        assert (checkpoint/'final_adapter/sft_complete.json').is_file()
        assert json.loads((checkpoint/'final_adapter/trainer_state.json').read_text())['global_step'] == 60
        assert json.loads((output/'eval_step60_metrics.json').read_text())['questions'] == 50
        # Verify the newly trained adapter too, before accepting the run.
        audit_dir = OUT/(name+'_adapter_check')
        if not (audit_dir/'adapter_load_audit.json').is_file():
            run(name+'_adapter_check', common + ['--adapter', str(checkpoint/'final_adapter'), '--output-dir', str(audit_dir), '--verify-only'])
        verify_adapter(audit_dir)
    write_state('suite', 'complete', human_math_audit='pending')


if __name__ == '__main__':
    main()
