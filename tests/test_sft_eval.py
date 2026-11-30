"""Check resumable evaluation bookkeeping and preservation of training state."""
import json
import random
from unittest.mock import Mock

import torch

from self_derived_skills.sft_eval import MathEvalCallback


def test_eval_resume_and_rng(tmp_path, monkeypatch):
    import self_derived_skills.sft_eval as module
    import wandb
    evaluator = MathEvalCallback.__new__(MathEvalCallback)
    evaluator.output = tmp_path
    evaluator.tokenizer = None
    evaluator.rows = [{'problem_id': str(i), 'subject': 'Algebra', 'answer': '1',
                       'messages': []} for i in range(50)]
    path = tmp_path / 'eval_step30.jsonl'
    first = {'problem_id': '0', 'subject': 'Algebra', 'correct': True,
             'completion': '1', 'completion_tokens': 1, 'truncated': False}
    path.write_text(json.dumps(first)+'\n')
    calls = []
    def generate(model, tokenizer, messages, *args, **kwargs):
        assert not model.training
        calls.extend(messages)
        random.random(); torch.rand(1)
        return [{'completion': '1', 'completion_tokens': 1, 'truncated': False} for _ in messages]
    monkeypatch.setattr(module, 'generate_completions', generate)
    monkeypatch.setattr(module, 'math_reward', lambda *args: 1)
    monkeypatch.setattr(wandb, 'log', Mock())
    model = torch.nn.Linear(1,1)
    before = torch.get_rng_state().clone(); py_before = random.getstate()
    evaluator.evaluate(model, 30, path)
    assert len(calls) == 49 and model.training
    assert torch.equal(before, torch.get_rng_state()) and py_before == random.getstate()
    assert json.loads((tmp_path/'eval_step30_metrics.json').read_text())['accuracy'] == 1
    evaluator.evaluate(model, 30, path)
    assert len(calls) == 49
