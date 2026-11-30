"""Paired oracle-skill diagnostic, separate from the retrieval-based evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from self_derived_skills.evaluate import generate_completions
from self_derived_skills.reward import math_reward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skills-run', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--adapter', type=Path)
    args = parser.parse_args()
    source = args.skills_run / 'eval_prompts.jsonl'
    audit = json.loads((args.skills_run / 'audit.json').read_text())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if audit.get('approved') is not True or audit.get('prompts_sha256') != digest:
        raise ValueError('Requires applicability/answer-leakage audit of the exact prompts')
    rows = [json.loads(l) for l in source.read_text().splitlines()]
    assert len(rows) == len({r['problem_id'] for r in rows}) == 50
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(model='Qwen/Qwen3.5-0.8B', revision='2fc06364715b967f1860aea9cf38778875588b17',
                    prompts_sha256=digest, adapter=str(args.adapter) if args.adapter else None,
                    max_new_tokens=2048, do_sample=False, enable_thinking=False,
                    batch_size=4, dtype='bfloat16', experiment='eval50_oracle_skill_diagnostic')
    sp = args.output_dir / 'settings.json'
    if sp.exists() and json.loads(sp.read_text()) != settings:
        raise ValueError('Existing results have different settings')
    sp.write_text(json.dumps(settings, indent=2)+'\n')
    target = args.output_dir / 'results.jsonl'
    results = [json.loads(l) for l in target.read_text().splitlines()] if target.exists() else []
    done = {r['problem_id'] for r in results}
    assert len(done) == len(results) and done <= {r['problem_id'] for r in rows}
    if len(results) < 50:
        assert torch.cuda.is_available(), 'Run on the authorized web Colab GPU'
        tokenizer = AutoTokenizer.from_pretrained(settings['model'], revision=settings['revision'])
        model = AutoModelForCausalLM.from_pretrained(settings['model'], revision=settings['revision'], dtype=torch.bfloat16)
        if args.adapter:
            model = PeftModel.from_pretrained(model, str(args.adapter))
        model.to('cuda').eval()
        todo = [r for r in rows if r['problem_id'] not in done]
        for start in range(0, len(todo), 4):
            batch = todo[start:start+4]
            with torch.inference_mode():
                completions = generate_completions(model, tokenizer, [r['messages'] for r in batch],
                    {'enable_thinking': False}, 2048, do_sample=False, use_cache=True)
            for row, completion in zip(batch, completions, strict=True):
                results.append(dict(problem_id=row['problem_id'], subject=row['subject'],
                    correct=math_reward(completion['completion'], row['answer']) == 1, **completion))
            tmp = target.with_suffix('.tmp')
            tmp.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in results))
            tmp.replace(target)
            print(f'Oracle eval {len(results)}/50', flush=True)
    metrics = dict(questions=50, correct=sum(r['correct'] for r in results),
        accuracy=sum(r['correct'] for r in results)/50,
        truncation_rate=sum(r['truncated'] for r in results)/50,
        skill_selection_and_execution_audit='pending')
    (args.output_dir/'metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')
    print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
