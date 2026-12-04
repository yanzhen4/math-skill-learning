"""Paired oracle-skill diagnostic, separate from the retrieval-based evaluation."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import torch
from peft import PeftModel, get_peft_model_state_dict
from transformers import AutoModelForImageTextToText, AutoTokenizer
from safetensors.torch import load_file
from self_derived_skills.evaluate import generate_completions
from self_derived_skills.reward import math_reward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skills-run', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--condition', required=True, choices=['original_four','check_conditions_four','provided_relevant_one'])
    parser.add_argument('--t4-fp16', action='store_true')
    parser.add_argument('--verify-only', action='store_true', help='Validate trained adapter without generating answers')
    args = parser.parse_args()
    source = args.skills_run / 'eval_prompts.jsonl'
    audit = json.loads((args.skills_run / 'audit.json').read_text())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if audit.get('approved') is not True or audit.get('prompts_sha256') != digest:
        raise ValueError('Requires applicability/answer-leakage audit of the exact prompts')
    rows = [json.loads(l) for l in source.read_text().splitlines()]
    assert len(rows) == len({r['problem_id'] for r in rows}) == 50
    study = Path('output/runs/skill-design-selection-v1')
    plan = json.loads((study/'plan.json').read_text())
    variant = study/(args.condition+'.jsonl')
    variant_hash = hashlib.sha256(variant.read_bytes()).hexdigest()
    assert variant_hash == plan['input_sha256'][args.condition]
    assert digest == plan['source_prompts_sha256']
    inputs = [json.loads(line) for line in variant.read_text().splitlines()]
    assert [r['problem_id'] for r in inputs] == [r['problem_id'] for r in rows]
    for row, prompt in zip(rows, inputs, strict=True):
        assert set(prompt) == {'problem_id','subject','messages'}
        assert [m['role'] for m in prompt['messages']] == ['user']
        row['messages'] = prompt['messages']
    assert args.adapter is None, 'This study fixes the original Base policy'
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(loader='AutoModelForImageTextToText', adapter_verification='exact_keys_values_and_logit_delta_v1', model='Qwen/Qwen3.5-0.8B', revision='2fc06364715b967f1860aea9cf38778875588b17',
                    prompts_sha256=digest, condition=args.condition, variant_sha256=variant_hash, adapter=str(args.adapter) if args.adapter else None,
                    max_new_tokens=2048, do_sample=False, enable_thinking=False,
                    batch_size=4, dtype='float16' if args.t4_fp16 else 'bfloat16', kernel='torch_fallback' if args.t4_fp16 else 'default', experiment='eval50_oracle_skill_diagnostic')
    sp = args.output_dir / 'settings.json'
    if sp.exists() and json.loads(sp.read_text()) != settings:
        raise ValueError('Existing results have different settings')
    sp.write_text(json.dumps(settings, indent=2)+'\n')
    tracking = None
    if os.environ.get('WANDB_API_KEY') and not args.verify_only:
        import wandb
        tracking = wandb.init(entity='prsim', project='cs230-self-derived-skills',
            id=('skill-selection-v1-t4-' if args.t4_fp16 else 'skill-selection-v1-')+args.output_dir.name, resume='allow',
            name=('skill-selection-v1-t4-' if args.t4_fp16 else 'skill-selection-v1-')+args.output_dir.name, config=settings)
    target = args.output_dir / 'results.jsonl'
    results = [json.loads(l) for l in target.read_text().splitlines()] if target.exists() else []
    done = {r['problem_id'] for r in results}
    assert len(done) == len(results) and done <= {r['problem_id'] for r in rows}
    if len(results) < 50:
        assert torch.cuda.is_available(), 'A CUDA GPU is required'
        if args.t4_fp16:
            import transformers.models.qwen3_5.modeling_qwen3_5 as backend
            backend.causal_conv1d_fn = backend.causal_conv1d_update = None
            backend.chunk_gated_delta_rule = backend.fused_recurrent_gated_delta_rule = None
            backend.is_fast_path_available = False
        tokenizer = AutoTokenizer.from_pretrained(settings['model'], revision=settings['revision'])
        model = AutoModelForImageTextToText.from_pretrained(settings['model'], revision=settings['revision'], dtype=torch.float16 if args.t4_fp16 else torch.bfloat16)
        if args.adapter:
            saved = load_file(str(args.adapter / 'adapter_model.safetensors'))
            model = PeftModel.from_pretrained(model, str(args.adapter))
            loaded = get_peft_model_state_dict(model)
            missing = sorted(set(saved) - set(loaded))
            unexpected = sorted(set(loaded) - set(saved))
            if missing or unexpected:
                raise RuntimeError(f'LoRA key mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}')
            mismatched = [k for k in saved if not torch.equal(saved[k].to(loaded[k].dtype), loaded[k].cpu())]
            if mismatched:
                raise RuntimeError(f'LoRA values failed to load: {mismatched[:5]}')
            adapter_audit = {'model_class': type(model.base_model.model).__name__,
                'matched_tensors': len(saved), 'all_saved_values_loaded': True}
            del saved, loaded
        model.to('cuda').eval()
        probe_check = tokenizer('Compute 2 + 3.', return_tensors='pt').to(model.device)
        with torch.inference_mode():
            check_logits = model(**probe_check, use_cache=False).logits[:, -1, :]
        if not torch.isfinite(check_logits).all():
            raise RuntimeError('Nonfinite logits in hardware compatibility check')
        if args.adapter:
            probe = tokenizer('Compute 2 + 3.', return_tensors='pt').to(model.device)
            with torch.inference_mode():
                active = model(**probe, use_cache=False).logits[:, -1, :].float()
                with model.disable_adapter():
                    disabled = model(**probe, use_cache=False).logits[:, -1, :].float()
            if not torch.isfinite(active).all() or not torch.isfinite(disabled).all():
                raise RuntimeError('Nonfinite enabled/disabled adapter logits')
            delta = float((active - disabled).abs().max())
            adapter_audit['enabled_vs_disabled_max_logit_difference'] = delta
            (args.output_dir / 'adapter_load_audit.json').write_text(json.dumps(adapter_audit, indent=2)+'\n')
            if not delta > 0:
                raise RuntimeError('LoRA has no measurable effect on probe logits')
        if args.verify_only:
            if not args.adapter:
                raise ValueError('--verify-only requires --adapter')
            print(json.dumps(adapter_audit), flush=True)
            return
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
            if tracking:
                tracking.log({'eval/completed':len(results), 'eval/correct_so_far':sum(r['correct'] for r in results)})
    metrics = dict(questions=50, correct=sum(r['correct'] for r in results),
        accuracy=sum(r['correct'] for r in results)/50,
        truncation_rate=sum(r['truncated'] for r in results)/50,
        skill_selection_and_execution_audit='pending')
    labels = {r['problem_id']:r['oracle_skill_id'] for r in
        map(json.loads, (args.skills_run/'oracle_labels.jsonl').read_text().splitlines())}
    selected = [r for r in results if (m := re.search(r'Selected skill:\s*(S[1-4])',r['completion']))
                and m.group(1)==labels[r['problem_id']]]
    subset = [r for r in results if r['problem_id'] != '997fde6876681f18']
    metrics.update(oracle_skill_selected=len(selected),oracle_selection_rate=len(selected)/50,
        correct_given_oracle_selection=sum(r['correct'] for r in selected)/len(selected) if selected else None,
        sensitivity49_correct=sum(r['correct'] for r in subset),
        sensitivity49_accuracy=sum(r['correct'] for r in subset)/len(subset))
    (args.output_dir/'metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')
    print(json.dumps(metrics), flush=True)
    if tracking:
        tracking.log({'eval/'+k:v for k,v in metrics.items() if isinstance(v,(int,float))})
        tracking.finish()


if __name__ == '__main__':
    main()
