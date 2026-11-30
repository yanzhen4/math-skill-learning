#!/usr/bin/env bash
# Run as ubuntu on the AWS DLAMI; setup is protected by the shared job lock.
set -euo pipefail
exec 9>/run/lock/cs230-job.lock
flock -n 9 || { echo 'Another job is active'; exit 1; }
export DEBIAN_FRONTEND=noninteractive
export PIP_NO_CACHE_DIR=1
sudo apt-get update -qq
sudo apt-get install -y -qq python3-venv python3-dev build-essential git unzip
python3 -m venv /opt/cs230/venv
source /opt/cs230/venv/bin/activate
python -m pip install --upgrade pip
printf '%s\n' 'torch==2.10.0' 'torchvision==0.25.0' 'torchaudio==2.10.0' > /opt/cs230/torch-constraints.txt
export PIP_CONSTRAINT=/opt/cs230/torch-constraints.txt
python -m pip install 'torch==2.10.0' 'torchvision==0.25.0' 'torchaudio==2.10.0' --index-url https://download.pytorch.org/whl/cu128
cd /opt/cs230/project
python -m pip install -r requirements/llamafactory.txt 'flash-linear-attention==0.5.0' 'pytest>=8' 'sentence-transformers==5.2.0'
python -m pip install --no-deps -e .
python -m pip uninstall -y torchao || true
python -m pip check
python -m pip freeze > /opt/cs230/logs/pip-freeze.txt
