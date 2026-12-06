# OPD (on-policy distillation)

OPD trains a LoRA adapter on Qwen3.5-0.8B, the student, to match a frozen Qwen3.5-2B, the teacher.
For each training problem the student writes a solution. The teacher then scores every token of
that solution, and the student learns to match the teacher's next-token probabilities. The loss
is reverse KL over the full vocabulary, computed in FP32 chunks of 64 positions. The student and
teacher see the same prompt. The code builds on TRL's GKD trainer.

All three settings use the same 482 problems in the same order, 4 per update, for one pass (121
updates). They share LoRA rank 32, alpha 64, and dropout 0, learning rate 1e-5, and seed 230. The
student's solutions are sampled at temperature 0.9, with up to 2,048 new tokens.

| Setting | Skills in each training prompt |
| --- | --- |
| `no_skill` | None |
| `one_skill` | The relevant skill |
| `four_skills` | The relevant skill and three other training skills |

The [frozen training prompts](../data/training/opd/) keep their hashes. `python -m opd.verify`
rebuilds the four-skill prompts from the skill library and checks every hash and split, without
a GPU or machine learning libraries.

## Install

Use Linux with an NVIDIA GPU that supports BF16 (the runs used an L4), Python 3.12, a driver that
supports CUDA 12.8, and about 30 GiB of disk space.

```bash
bash opd/setup.sh
```

The script creates an environment in `.venv/opd`. It installs PyTorch 2.10.0 for CUDA 12.8 and
[`requirements.txt`](requirements.txt), and downloads the two pinned models. Finally, it runs a
preflight check on the CPU: the two tokenizers must agree on every training prompt, and the
chunked loss and its gradient must match TRL's. To change the locations, set `OPD_VENV`,
`OPD_PYTHON` (default `python3.12`), `OPD_OUTPUT_DIR` (default `output/opd`), or `HF_HOME`.

| Role | Model | Revision |
| --- | --- | --- |
| Student | [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) | `2fc06364715b967f1860aea9cf38778875588b17` |
| Teacher | [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) | `15852e8c16360a2fea060d615a32b45270f8a8fc` |

## Train and evaluate

```bash
mkdir -p output/opd
bash opd/run.sh all 2>&1 | tee -a output/opd/run.log   # or no_skill, one_skill, four_skills
```

Each setting trains to the end and is then evaluated at its reported checkpoint: step 121 for
`no_skill` and step 120 for the other two (see
[`docs/TRAINING_RUNS.md`](../docs/TRAINING_RUNS.md)). To resume an interrupted run, run the same
command again. Checkpoints are saved every 20 steps and at the end.

The evaluation runs the four test conditions with greedy decoding, thinking off, and up to 2,048
new tokens, and grades the final boxed answer. To evaluate another checkpoint, or to collect the
results:

```bash
.venv/opd/bin/python -m opd.evaluate --arm four_skills --step 40
.venv/opd/bin/python -m opd.evaluate --arm all --summarize
```

## Outputs

Paths are relative to `OPD_OUTPUT_DIR`:

| Path | Contents |
| --- | --- |
| `status.md`, `run.log` | Milestones and the full log |
| `<setting>-2048/settings.json`, `training.json` | Training settings, counts, and elapsed time |
| `<setting>-2048/progress.json`, `updates.jsonl` | Each update's problems, loss, and memory use |
| `<setting>-2048/checkpoint-<step>/` | LoRA checkpoints with their resume state |
| `evaluation/<setting>-2048/step-<step>/<condition>/` | Per-problem `results.jsonl`, `protocol.json`, and `metrics.json` |
| `summary-2048.json` | Accuracy of each setting's reported checkpoint |
