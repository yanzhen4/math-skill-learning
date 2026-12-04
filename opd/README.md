# Qwen3.5 OPD handoff

[Prompt templates and builders](prompts/)

This experiment distills a frozen Qwen3.5-2B teacher into a Qwen3.5-0.8B LoRA student. All three training arms use the same 482 frozen questions. The `no_skill` prompts contain the question only. The `one_skill` prompts add one relevant reviewed v2 skill. The `four_skills` prompts add that skill and three distractors drawn from training-side groups. The [frozen training data](../data/training/opd/) includes the exact AWS 3+1 prompts. The verifier checks their SHA-256 hash and regenerates them to confirm provenance. The teacher and student receive the same prompt and the teacher scores the student's sampled tokens. The training loss is full-vocabulary reverse KL, computed in FP32 in 64-token chunks. The evaluation uses a separate frozen 266-question transfer set.

## Install and download the models

Run the commands from the repository root on a Linux machine with an NVIDIA GPU that supports BF16. The original AWS run used a 23 GiB L4 with PyTorch 2.10.0 CUDA 12.8 wheels, Transformers 5.6.0, TRL 0.24.0 and PEFT 0.18.1. Use Python 3.12, a CUDA driver compatible with the 12.8 wheels, and about 30 GiB available for the environment, weights and saved checkpoints. On Ubuntu 24.04, if Python's venv support or a C compiler is missing, run `sudo apt-get install python3.12-venv build-essential tmux`. Use `nvidia-smi` to confirm the driver can see the GPU.

```bash
git clone https://github.com/yanzhen4/math-skill-learning.git
cd math-skill-learning
git rev-parse HEAD

# Set these to a persistent disk before setup if needed.
# export HF_HOME=/mnt/persistent/huggingface
# export OPD_VENV=/mnt/persistent/opd-venv
# export OPD_OUTPUT_DIR=/mnt/persistent/opd-out

bash opd/setup.sh
```

`setup.sh` creates an isolated environment at `.venv/opd` by default, installs the CUDA wheels and the pinned OPD dependencies, and downloads the exact Hugging Face snapshots below. The model cache defaults to `~/.cache/huggingface`. Keep the same `HF_HOME` for setup, training and evaluation. The project-wide training extras target the GRPO environment. OPD uses [its own dependency file](requirements.txt).

| Role | Hugging Face model | Revision |
|---|---|---|
| Student | [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) | `2fc06364715b967f1860aea9cf38778875588b17` |
| Teacher | [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) | `15852e8c16360a2fea060d615a32b45270f8a8fc` |

With the environment already installed, use the following commands to download or verify the models and repeat the preflight.

```bash
OPD_BIN="${OPD_VENV:-$PWD/.venv/opd}/bin/python"
HF_HUB_OFFLINE=0 "$OPD_BIN" -m opd.download_models
HF_HUB_OFFLINE=1 "$OPD_BIN" -m opd.download_models --offline
HF_HUB_OFFLINE=1 "$OPD_BIN" -m opd.train --preflight
```

The download verifies that the teacher and student share the same tokenizer file. The preflight verifies that the two models tokenize every training prompt identically and compares the chunked loss and student gradient against dense TRL on CPU. `python3 -m opd.verify` checks frozen input hashes, skill provenance and split disjointness without model downloads or ML dependencies.

## Train and evaluate

```bash
mkdir -p "${OPD_OUTPUT_DIR:-output/opd}"
tmux new-session -s math-opd
# Run the next two lines inside tmux.
set -o pipefail
bash opd/run.sh all 2>&1 | tee -a "${OPD_OUTPUT_DIR:-output/opd}/run.log"
```

Detach with `Ctrl-b d` and reconnect with `tmux attach -t math-opd`. Run `bash opd/run.sh no_skill`, `bash opd/run.sh one_skill`, or `bash opd/run.sh four_skills` for one arm. `both` runs the original two arms, and `all` runs all three sequentially. Use a persistent output path and one job per GPU. Each arm runs for one pass over 482 questions at four prompts per optimizer step. Step 120 has seen 480 prompts and step 121 uses the final two. The default uses BF16, LoRA rank 32, alpha 64, dropout 0, learning rate `1e-5`, seed 230, microbatch 1, gradient accumulation 4 and a rollout cap of 2048 new tokens.

Training retains resumable checkpoints every 20 steps, including **20, 40, 60, 80, 100 and 120**. Rerun the same command with the same output directory and rollout length to resume a partial run. If the 2048-token run hits CUDA OOM, launch a separate 1024-token run with `OPD_ROLLOUT_TOKENS=1024 bash opd/run.sh <arm>`. The two runs have distinct output directories. The fallback changes the training rollout cap only. Evaluation still uses 2048 new tokens.

For the 3+1 arm, the runner pauses after saving checkpoint **40**, evaluates it, then resumes. Each arm evaluates checkpoints **40** and **120**, each with no skill, one relevant v2 skill, one relevant plus three distractors, and all 39 v2 skills. Evaluation uses the [frozen AWS v2 prompts](../data/testing/transfer-266/) with greedy decoding, thinking off, and a 2048-token generation cap. Scoring uses the final boxed answer. There are eight results per training arm. The evaluation batch size is four except for the 39-skill setting, which uses one.

To evaluate a single saved checkpoint or collect a shared result directory after training finishes, run the commands below. Substitute the chosen virtual environment path and add `--rollout-tokens 1024` when working with a 1024-token training run.

```bash
export HF_HUB_OFFLINE=1
OPD_BIN="${OPD_VENV:-$PWD/.venv/opd}/bin/python"
"$OPD_BIN" -m opd.evaluate --arm no_skill --step 40
"$OPD_BIN" -m opd.evaluate --arm all --summarize
```

If the arms ran on separate machines, copy their `evaluation/<arm>-<rollout_cap>/` folders into one output directory before running `--summarize`. Summarize each rollout cap separately.

## Deliverables

Paths below are relative to `OPD_OUTPUT_DIR`, which defaults to `output/opd`.

| Path | Contents |
|---|---|
| `status.md` and `run.log` | Training and evaluation milestones and logs |
| `<arm>-<rollout_cap>/settings.json` and `training.json` | Actual training configuration, counts, steps, and elapsed time |
| `<arm>-<rollout_cap>/progress.json` and `updates.jsonl` | Current update, training loss, rollout sizes and throughput |
| `<arm>-<rollout_cap>/checkpoint-{20,40,60,80,100,120}/` | Retained LoRA checkpoints and resume state |
| `evaluation/<arm>-<rollout_cap>/step-<step>/<setting>/` | Per-problem `results.jsonl`, `protocol.json` and `metrics.json`. Completed batches persist across retries. |
| `summary-2048.json` | 16 accuracy results from the original two settings |
| `summary-2048-no_skill-one_skill-four_skills.json` | 24 accuracy results from all three settings |

Report **24 accuracies** across three training arms, two checkpoints per arm, and four evaluation conditions per checkpoint. Give the correct count out of 266 and percentage, the actual rollout cap for each arm, any missing evaluations, the per-question files, and accessible checkpoint locations. Use OPD checkpoint 120 when comparing with GRPO checkpoint 60 at 480 training prompt exposures.
