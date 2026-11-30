#!/usr/bin/env bash
# A dedicated SFT runtime uses the ReVPT LLaMA-Factory stack.
set -euo pipefail
python -m pip install -q -r requirements/llamafactory.txt 'flash-linear-attention==0.5.0'
python -m pip install -q --no-deps -e .
python -m pip uninstall -q -y torchao
python - <<'PY'
import torch
import os
import fla
import llamafactory
from llamafactory.data.template import TEMPLATES
assert torch.cuda.is_available(), 'CUDA GPU required'
assert os.environ.get('CS230_EVAL_T4') == '1' or torch.cuda.is_bf16_supported(), 'Choose L4 or a newer GPU for BF16 SFT'
assert 'qwen3_5' in TEMPLATES
print('LLaMA-Factory', llamafactory.__version__, 'GPU', torch.cuda.get_device_name(0))
PY
