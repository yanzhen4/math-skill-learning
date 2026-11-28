#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv venv .colab-venv --python 3.12 --allow-existing
uv pip install --python .colab-venv/bin/python 'google-colab-cli==0.8.0'
echo 'Ready. Log in with: .colab-venv/bin/colab sessions'
