"""Exercise the actual Qwen3.5 conditional model, LoRA, and BF16 GPU path."""
import importlib.metadata
import json
import os
from pathlib import Path
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import LoraConfig, get_peft_model
from llamafactory.data.template import TEMPLATES

os.environ['WANDB_DISABLED'] = 'true'
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
assert 'L4' in torch.cuda.get_device_name(0)
assert 'qwen3_5' in TEMPLATES
model_id = 'Qwen/Qwen3.5-0.8B'
revision = '2fc06364715b967f1860aea9cf38778875588b17'
tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
model = AutoModelForImageTextToText.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16).to('cuda')
model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0., target_modules='all-linear', task_type='CAUSAL_LM'))
batch = tokenizer('Compute 2 + 3. The answer is 5.', return_tensors='pt').to('cuda')
model.train()
result = model(**batch, labels=batch['input_ids'], use_cache=False)
assert torch.isfinite(result.loss)
result.loss.backward()
grads = [p.grad for n,p in model.named_parameters() if 'lora_' in n and p.grad is not None]
assert grads and all(torch.isfinite(g).all() for g in grads)
assert any(torch.count_nonzero(g) for g in grads)
model.zero_grad(set_to_none=True)
model.eval()
with torch.inference_mode():
    generated = model.generate(**batch, max_new_tokens=8, do_sample=False)
report = dict(gpu=torch.cuda.get_device_name(0), vram_gib=round(torch.cuda.get_device_properties(0).total_memory/2**30,2),
    torch=torch.__version__,cuda=torch.version.cuda, bf16=True,model_class=type(model.base_model.model).__name__,
    revision=revision,finite_loss=float(result.loss.detach()),finite_lora_gradients=True,
    generated_tokens=generated.shape[1]-batch['input_ids'].shape[1],
    packages={p:importlib.metadata.version(p) for p in ['llamafactory','transformers','peft','accelerate','datasets','trl','wandb','flash-linear-attention']},
    scope='environment smoke test only; synthetic fresh adapter; no experiment checkpoint changed')
Path('/opt/cs230/logs/environment_check.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)
