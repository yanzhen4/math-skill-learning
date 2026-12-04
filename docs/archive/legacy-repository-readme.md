# CS230: Self-Derived Skills

Learning Better with Self-Derived Skills: Reinforcement Learning for Small Language Models.
Yanzhen Shen and Eric Xia.

This repository contains the notebooks, Python code, prompts, fixed datasets, and experiment
results. Model checkpoints and final LoRA adapters live in
[Google Drive](https://drive.google.com/drive/folders/1dbWrpMLqcX8zoMD6uWxfooF04TH-fGXg).
The project tests whether Qwen3.5-0.8B learns more efficiently with self-derived procedural
skills in GRPO training prompts. Evaluation omits skills.

## Layout

| Path | Contents |
| --- | --- |
| `docs/notebooks/` | Colab entry points: settings, bootstrap, one workflow call |
| `src/self_derived_skills/prompts.py` | Solver prompts, skill-writing prompts, diagnostic prompts |
| `src/self_derived_skills/colab.py` | Shared setup, orchestration, evaluation, GitHub data synchronization |
| `src/self_derived_skills/` | Dataset loading, reward, training, generation and skill selection |
| `experiments/` | Command-line experiment entry points |
| `scripts/` | Colab bootstrap/install, dataset export, validation, optional published-score check |
| `configs/` | Training settings and fixed split manifest |
| [`data/training/math/`](../../data/training/math/) and [`data/testing/math/`](../../data/testing/math/) | Train (6,493), dev (1,000), MATH-500 (500), with source revisions |
| `output/runs/` | Rollouts, skills, pilot results, evaluations, logs and learning curves |
| `data/migration_manifest.json` | Original Drive file IDs and checksums of imported experiment data |
| `configs/checkpoint_storage.json` | Drive storage root and folder mapping |
| `configs/checkpoint_inventory.json` | Verified inventory of 104 copied model-state files |
| `docs/reports/` | Proposal and milestone PDFs |
| `tests/` | CPU tests and optional training-stack tests |

## Local terminal with Colab GPUs

### First-time setup (including Eric)

1. Accept the GitHub repository invitation. Pushing experiment results requires repository
   write access. Sign in to your own GitHub and Google accounts; each person's Colab jobs use
   that person's compute-unit balance.
2. Open the shared [checkpoint folder](https://drive.google.com/drive/folders/1dbWrpMLqcX8zoMD6uWxfooF04TH-fGXg).
   Training requires Editor access. Add a shortcut to this folder at the root of **My Drive**,
   named exactly `CS230-self-derived-skills-checkpoints`. This makes the shared folder visible
   at the path expected by the training scripts when your Drive is mounted. Use the shared
   folder shortcut, rather than creating an unrelated empty folder with the same name.
3. Install `git`, GitHub CLI (`gh`), and `uv` on your computer. Authenticate and clone:

```bash
gh auth login
gh auth setup-git
gh repo clone yanzhen4/small-lm-math-skills
cd cs230-self-derived-skills
```

4. Set up the isolated Colab client and authorize your Google account. Select the requested
   scopes in the Google consent screen, then paste the returned authorization code into the
   terminal. Listing sessions does not allocate a GPU.

```bash
bash scripts/setup_colab.sh
.colab-venv/bin/colab sessions  # first-time Google login
./colab-run smoke
```

The smoke run checks CUDA and dataset sizes using a tiny regression model. It does not train
Qwen. A completed run writes `smoke.json` and `local_execution.json`; the latter should show
`"released_verified": true`. The local-to-Colab path has passed this live smoke check; a full
GRPO run through this new launcher has not yet been validated.

### Run the project stages

Run these commands from the repository root, one job at a time. Replace the example run names
with unique names for your experiments (for example, add your name and a date).

```bash
git pull --ff-only

# 1. Evaluate the untrained model on dev and MATH-500.
./colab-run baseline-inference --run-name eric-pre-rl-01 --gpu T4

# 2. Train baseline GRPO; evaluate checkpoint subsets and final dev accuracy.
./colab-run baseline-grpo --run-name eric-baseline-01 --gpu T4 --max-steps 60

# 3. Generate rollouts and skills, then compare no-skills vs with-skills in the pilot.
./colab-run skill-pipeline --run-name eric-skills-01 --gpu T4 --max-steps 60
```

Inspect `output/runs/eric-skills-01/pilot.json`. Only if `passed` is `true`, run:

```bash
# 4. Train with that skill bank; evaluate without skills in the prompt.
./colab-run skill-grpo --run-name eric-skill-grpo-01 --gpu T4 \
  --max-steps 60 --skills-run eric-skills-01
```

The launcher enforces the pilot gate before allocating a GPU. The imported
`skills-seed230` pilot failed, so it cannot currently be used to start Skill GRPO.
The GRPO workflow evaluates checkpoint dev subsets and the final adapter on the full dev set;
it does not automatically evaluate the trained adapter on MATH-500.

Evaluate an existing final adapter on all 500 MATH-500 problems separately:

```bash
./colab-run checkpoint-eval --gpu L4 --run-name baseline-math500-01 \
  --adapter-run grpo-lr1e-5-60steps-seed230 --batch-size 16
```

This reads `<adapter-run>/final_adapter/` from the checkpoint Drive folder and writes
`output/runs/<run-name>/math500/`. It uses one greedy answer per problem, no skills, and the
configured 1,024-token output limit. It does not train or change the adapter.

Use `--gpu L4` or `--gpu A100` to request another GPU when your account has access.
The default evaluation/generation batch size is 4 (`--batch-size`); training batch settings
live in `grpo/configs/grpo_math.yaml`. The default job limit is 480 minutes (10 for smoke), adjustable
with `--max-minutes`. Reusing a training run name resumes its latest saved checkpoint, so use
a fresh name when changing the experimental condition.

`./colab-run` supports all project workflows, retrieves results, and verifies GPU release
before syncing GitHub. See [CLI setup and commands](../COLAB_CLI.md).
Jobs run in a remote worker independent of the notebook websocket. The local launcher
retries startup safely, polls durable status with bounded network waits, and releases the
GPU after completion or failure. Live logs and status are in `.colab/<RUN_NAME>/remote.log`
and `remote_status.json`. Keep the local launcher running so it can retrieve results and
verify release. `scripts/setup_colab.sh` installs the bounded websocket-startup fix.

### Where outputs go

| Artifact | Saved location |
| --- | --- |
| Logs, metrics, per-question answers, rollouts, generated skills, pilot reports | Downloaded to local `output/runs/<RUN_NAME>/`, then committed and pushed to this GitHub repository |
| Training checkpoints, optimizer state, final LoRA adapter | Shared Google Drive folder, under `<RUN_NAME>/checkpoints/` and `<RUN_NAME>/final_adapter/` |
| Colab session state and temporary transfer archives | Local `.colab/` (Git-ignored) |

The CLI downloads non-model outputs at the end of the job, releases and verifies the GPU,
then pushes results. Checkpoints are written directly to Drive during training and are not
downloaded to your computer or committed to GitHub. A failed GitHub push leaves downloaded
results on your computer. `--no-push` keeps results local without committing or pushing.
An abrupt runtime loss before the end-of-job download can lose non-model outputs.
Keep the local launcher running until cleanup completes; Ctrl-C also triggers cleanup.

Coordinate pushes with the other collaborator and pull before starting a job. Results created
by someone else, or by a browser notebook, appear on your computer after `git pull --ff-only`.

## Colab

Open a notebook while signed into the GitHub account that has access to this private repository.
Select a GPU runtime and add a Colab Secret named `GH_TOKEN` with **Contents: read and write**
permission for `yanzhen4/small-lm-math-skills`. Tokens stay in memory, outside notebook
outputs and Git URLs.

| Notebook | Workflow |
| --- | --- |
| [Baseline inference](https://colab.research.google.com/github/yanzhen4/small-lm-math-skills/blob/main/docs/notebooks/baseline_inference.ipynb) | Initial model on dev and MATH-500 |
| [Baseline GRPO](https://colab.research.google.com/github/yanzhen4/small-lm-math-skills/blob/main/docs/notebooks/baseline_grpo.ipynb) | GRPO without skills and checkpoint evaluation |
| [Skill pipeline](https://colab.research.google.com/github/yanzhen4/small-lm-math-skills/blob/main/docs/notebooks/skill_pipeline.ipynb) | Rollouts, global bank and pilot |
| [Skill GRPO](https://colab.research.google.com/github/yanzhen4/small-lm-math-skills/blob/main/docs/notebooks/skill_grpo.ipynb) | Pilot-gated GRPO with skills, evaluated without them |
| [GPU probe](https://colab.research.google.com/github/yanzhen4/small-lm-math-skills/blob/main/docs/notebooks/colab_runner.ipynb) | Model checks and step timing |

Run all cells. Change `RUN_NAME` for a new experiment; existing names resume or reuse saved
results. Text artifacts are committed to `output/runs/<RUN_NAME>/` and pushed every 60 seconds
and after each subprocess. The most recent interval can be lost on abrupt runtime deletion.
A failed push leaves files and commits in the runtime and is retried; a final sync failure raises
an error. Use one writer to the repository at a time; divergent remote updates require Git
reconciliation before another push.

Follow the same stage order as the terminal commands above. In the Skill GRPO notebook set
`SKILLS_RUN` to the run name of the skill pipeline whose pilot passed. After a browser-notebook
run finishes, use **Runtime → Disconnect and delete runtime** to release the GPU. Automatic
release is provided by `./colab-run`; the browser notebooks require this manual release step.

Training notebooks mount Drive and use:

```text
MyDrive/CS230-self-derived-skills-checkpoints/<RUN_NAME>/
  checkpoints/checkpoint-*/
  final_adapter/
```

Checkpoint directories include optimizer, scheduler and random-number state for resuming.
Inference and skill construction do not mount Drive. The probe stores its model state in its
own Drive run directory. All prompts are edited in `prompts.py`, and shared workflow behavior
is edited in `colab.py`.

## Local checks

```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Use `uv sync --extra train` for training dependencies and `--extra cuda` on a CUDA system.
CLI training now requires separate model storage:

```bash
uv run python grpo/train.py --config grpo/configs/grpo_math.yaml \
  --output-dir output/runs/my-run --checkpoint-root /path/to/model-storage/my-run --max-steps 60
```

## Provenance

Based on [Eric's original repository](https://github.com/Ruichu-Xia/self-derived-skills), with
its Git history retained. Historical artifacts were copied from Eric's shared `runs` folder.
Original run metadata, metrics, sampling settings and prompts are preserved. This reorganization
does not rerun training or change the skill pilot gate. See [the design](../DESIGN.md),
[data provenance](../../data/README.md), and the reports for experiment details.

### Multi-skill SFT with LLaMA-Factory

The `skill-sft` workflow uses **LLaMA-Factory 0.9.5**, adapted from
[ReVPT's Qwen3.5 recipe](https://github.com/Paulineli/hiTune/tree/main/revpt/qwen35/SFT).
Core dependencies are pinned in `requirements/llamafactory.txt`, independently of
GRPO: Transformers 5.6.0, PEFT 0.18.1, Accelerate 1.11.0, Datasets 4.0.0, TRL 0.24.0.
Colab installs `scripts/colab_install_sft.sh` for this workflow.

`configs/llamafactory_sft.yaml` specifies Qwen3.5-0.8B, LoRA rank 32 / alpha 64 /
dropout 0, learning rate 1e-4, microbatch 1 with accumulation 16, and 60 optimizer
steps. Training uses BF16 on L4, gradient checkpointing, cosine decay and 5% warmup.
Use `template: qwen3_5` with `enable_thinking: false`. Prompt and padding labels
are masked; only the skill choice, reason, solution and response-ending tokens
contribute to loss. Packing is disabled. The total cutoff is 4096 tokens; a
separate preflight enforces at most 2048 answer tokens and rejects any truncation.
The pipeline checks the actual LLaMA-Factory processor's labels before training.

Prepare a local validation environment without requesting a GPU:

```bash
uv venv .llamafactory-venv --python 3.12
uv pip install --python .llamafactory-venv/bin/python -r requirements/llamafactory.txt pytest
PYTHONPATH=src .llamafactory-venv/bin/python experiments/train_sft.py \
  --data output/runs/sonnet-sft-480-v1/train.jsonl \
  --output-dir .colab/llamafactory-preflight --prepare-only
```

Preparation freezes the available training rows and exports ShareGPT `train.json`
and `dataset_info.json`. Use a new output directory to inspect newer data.
Local generation checks cover answers, format and evidence excerpts; independent
reasoning and skill-applicability review remains pending. Training reports loss;
held-out math accuracy is measured separately.

After generation completes, launch from the local terminal:

```bash
./colab-run skill-sft --gpu L4 \
  --sft-data-run sonnet-sft-480-v1 \
  --run-name sft-lf-sonnet480-lr1e4-60steps-seed230 \
  --max-steps 60 --max-minutes 120
```

The runner checks source completion before allocation, mounts Drive, retrieves
text results, and verifies release of its runtime on exit. Resume uses frozen
training rows/configuration and the latest optimizer checkpoint. Change the run
name when changing data or configuration. Adapter and optimizer state stay under
`MyDrive/CS230-self-derived-skills-checkpoints/<run-name>/final_adapter/`;
intermediate `checkpoint-*` directories also live there. Text snapshots, resolved
configuration and logs go to `output/runs/<run-name>/` and return locally for GitHub.

`docs/notebooks/skill_sft.ipynb` provides the same workflow and releases its runtime in
its final cell. Python implementation lives in `experiments/train_sft.py` and
`sft/llamafactory.py`. Generation/student prompts remain in
`src/self_derived_skills/sft_prompts.py`. The older `configs/sft_math.yaml` records
the initial direct-Trainer recipe and is not used by this entry point.
