# LoRA SFT for the 266-question transfer study

[Prompt templates and builders](prompts/)

The three runs start from Qwen3.5-0.8B at revision `2fc06364715b967f1860aea9cf38778875588b17`. They train on the same 482 question IDs and the same order. The [frozen input directories](../data/training/sft/) contain each arm’s exact training conversations and SHA-256 manifest. All arms use the same [LLaMA-Factory configuration](../data/training/sft/config.yaml), [allowed IDs](../data/training/sft/allowed_training_ids.jsonl), and [excluded IDs](../data/training/sft/forbidden_ids.json).

| Setting | Training input | Frozen data |
| --- | --- | --- |
| `no_skill` | Question and answer instructions | [Training data](../data/training/sft/no_skill/) |
| `one_skill` | Question and one relevant skill | [Training data](../data/training/sft/one_skill/) |
| `four_skills` | Question, one relevant skill, and three distractors | [Training data](../data/training/sft/four_skills/) |

All three use LoRA rank 32, alpha 64, learning rate `1e-5`, seed 230, BF16, gradient accumulation 16, microbatch 1, and a 4096-token training sequence limit. They train for 60 optimizer steps and save every 10 steps. The no-skill targets use the existing solutions with skill references removed where needed. The one-skill run preserves 474 targets verbatim and uses the solution-only target for the eight demonstrations that originally selected a different candidate. The affected IDs are in its manifest.

## Environment

Run from the repository root on Linux with Python 3.12, a CUDA 12.8-compatible driver, and a BF16-capable GPU. The runs used an NVIDIA L4. Use a persistent directory for the Hugging Face cache and training output when needed.

```bash
python3.12 -m venv .venv/sft
.venv/sft/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  'torch==2.10.0+cu128' 'torchvision==0.25.0+cu128'
.venv/sft/bin/python -m pip install -r opd/requirements.txt -r sft/requirements.txt
.venv/sft/bin/python -m pip check
```

The first run downloads the pinned student weights and tokenizer. Once cached, set `HF_HUB_OFFLINE=1` for offline use. W&B logging is optional via `--wandb` with your own credentials. Local training logs are saved for every run.

## Train and evaluate

Set `ARM` to one of the three values above. The preflight checks the training hash, excludes held-out IDs, and verifies token lengths and the loss mask using LLaMA-Factory's supervised processor.

```bash
ARM=four_skills
OUT="output/sft/$ARM"

.venv/sft/bin/python -m sft.train --arm "$ARM" --output "$OUT" --prepare-only
.venv/sft/bin/python -m sft.train --arm "$ARM" --output "$OUT"
.venv/sft/bin/python -m sft.evaluate --preflight
.venv/sft/bin/python -m sft.evaluate \
  --checkpoint "$OUT/final_adapter/checkpoint-30" --output "$OUT/eval-step-30"
```

Training resumes from the latest checkpoint when run again with the same arm and output directory. A completed run saves the final adapter under `final_adapter/`.

The evaluator uses the [frozen 266 test prompts and labels](../data/testing/transfer-266/). It runs the four conditions with greedy decoding, thinking off, and a 2048-token output cap. It reruns only truncated responses at 4096 tokens and uses the retry for that problem's final grade. For a single condition, pass `--conditions no_skill`, `one_skill`, `four_skills`, or `all_skills`. Each condition writes a `responses.jsonl` with retries nested in the original rows, along with a metrics file. Use the matching checkpoint and learning rate when comparing with the [main results](../docs/main_table.md).
