#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
venv=${OPD_VENV:-"$PWD/.venv/opd"}
python=${OPD_PYTHON:-python3.12}
export HF_HOME=${HF_HOME:-"$HOME/.cache/huggingface"}
"$python" -m venv "$venv"
"$venv/bin/python" -m pip install --upgrade pip
"$venv/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  'torch==2.10.0+cu128' 'torchvision==0.25.0+cu128'
"$venv/bin/python" -m pip install -r opd/requirements.txt
"$venv/bin/python" -m pip check
"$venv/bin/python" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA GPU with BF16 support required"; print(torch.__version__, torch.cuda.get_device_name())'
HF_HUB_OFFLINE=0 "$venv/bin/python" opd/download_models.py
HF_HUB_OFFLINE=1 "$venv/bin/python" opd/train.py --preflight
