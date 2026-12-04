"""Fixed, resumable skill-conditioned MATH generation evaluation during SFT."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import TrainerCallback

from self_derived_skills.evaluate import generate_completions
from self_derived_skills.reward import math_reward


class MathEvalCallback(TrainerCallback):
    """Evaluate the shared base, then the current adapter at steps 30 and 60."""

    def __init__(self, tokenizer, output: Path, checkpoint_root: Path, config: dict, source=None):
        self.tokenizer = tokenizer
        self.output = output
        source = Path(source or 'data/testing/math/math500_sft_eval50_prompts.jsonl')
        self.rows = [json.loads(line) for line in source.read_text().splitlines()]
        assert len(self.rows) == 50 and len({r['problem_id'] for r in self.rows}) == 50
        identity = {'prompts_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                    'model': config['model_name_or_path'], 'revision': config['model_revision'],
                    'max_new_tokens': 2048, 'do_sample': False, 'enable_thinking': False,
                    'batch_size': 4, 'dtype': 'bfloat16'}
        self.key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.base_dir = checkpoint_root.parent / 'sft-eval-base-cache' / self.key
        self.base_dir.mkdir(parents=True, exist_ok=True)
        (output / 'eval_settings.json').write_text(json.dumps(identity, indent=2)+'\n')

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        # Disabling LoRA also gives the unchanged base when resuming a checkpoint.
        with model.disable_adapter():
            self.evaluate(model, 0, self.base_dir / 'results.jsonl')

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step in (30, 60):
            self.evaluate(model, state.global_step, self.output / f'eval_step{state.global_step}.jsonl')

    def evaluate(self, model, step, path):
        import wandb
        was_training = model.training
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        cpu_rng = torch.get_rng_state()
        gpu_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            model.eval()
            results = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
            completed = {r['problem_id'] for r in results}
            expected = {r['problem_id'] for r in self.rows}
            if not completed <= expected or len(results) != len(completed):
                raise ValueError('Evaluation results do not match the frozen set')
            todo = [r for r in self.rows if r['problem_id'] not in completed]
            for start in range(0, len(todo), 4):
                batch = todo[start:start+4]
                with torch.inference_mode():
                    generated = generate_completions(model, self.tokenizer,
                        [r['messages'] for r in batch], {'enable_thinking': False},
                        2048, do_sample=False, use_cache=True)
                for row, completion in zip(batch, generated, strict=True):
                    result = {'problem_id': row['problem_id'], 'subject': row['subject'],
                              'correct': math_reward(completion['completion'], row['answer']) == 1,
                              **completion}
                    results.append(result)
                temp = path.with_suffix('.tmp')
                temp.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in results))
                temp.replace(path)
                print(f'MATH eval step {step}: {len(results)}/50', flush=True)
            assert len(results) == 50
            (self.output / f'eval_step{step}.jsonl').write_text(
                ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in results))
            metrics = {'step': step, 'questions': 50,
                       'correct': sum(r['correct'] for r in results),
                       'accuracy': sum(r['correct'] for r in results)/50,
                       'truncation_rate': sum(r['truncated'] for r in results)/50,
                       'mean_completion_tokens': sum(r['completion_tokens'] for r in results)/50}
            (self.output / f'eval_step{step}_metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')
            wandb.log({'math_eval/'+k:v for k,v in metrics.items()})
        finally:
            model.train(was_training)
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
            torch.set_rng_state(cpu_rng)
            if gpu_rng is not None:
                torch.cuda.set_rng_state_all(gpu_rng)
