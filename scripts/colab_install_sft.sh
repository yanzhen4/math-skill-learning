#!/usr/bin/env bash
# A dedicated SFT runtime uses the ReVPT LLaMA-Factory stack.
set -euo pipefail
python -m pip install -q -r requirements/llamafactory.txt 'flash-linear-attention[cuda]==0.6.0'
python -m pip install -q --no-deps -e .
python -m pip uninstall -q -y torchao
python - <<'PY'
import torch
import fla
import llamafactory
from llamafactory.data.template import TEMPLATES
assert torch.cuda.is_available(), 'CUDA GPU required'
assert torch.cuda.is_bf16_supported(), 'Choose L4 or a newer GPU for BF16 SFT'
assert 'qwen3_5' in TEMPLATES
print('LLaMA-Factory', llamafactory.__version__, 'GPU', torch.cuda.get_device_name(0))
PY
