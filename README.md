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
| `notebooks/` | Colab entry points: settings, bootstrap, one workflow call |
| `src/self_derived_skills/prompts.py` | Solver prompts, skill-writing prompts, diagnostic prompts |
| `src/self_derived_skills/colab.py` | Shared setup, orchestration, evaluation, GitHub data synchronization |
| `src/self_derived_skills/` | Dataset loading, reward, training, generation and skill selection |
| `experiments/` | Command-line experiment entry points |
| `scripts/` | Colab bootstrap/install, dataset export, validation, optional published-score check |
| `configs/` | Training settings and fixed split manifest |
| `data/datasets/` | Train (6,493), dev (1,000), MATH-500 (500), with source revisions |
| `data/runs/` | Rollouts, skills, pilot results, evaluations, logs and learning curves |
| `data/migration_manifest.json` | Original Drive file IDs and checksums of imported experiment data |
| `configs/checkpoint_storage.json` | Drive storage root and folder mapping |
| `configs/checkpoint_inventory.json` | Verified inventory of 104 copied model-state files |
| `reports/` | Proposal and milestone PDFs |
| `tests/` | CPU tests and optional training-stack tests |

## Local terminal with Colab GPUs

```bash
bash scripts/setup_colab.sh
.colab-venv/bin/colab sessions  # first-time Google login
./colab-run smoke
```

`./colab-run` supports all project workflows, retrieves results, and verifies GPU release
before syncing GitHub. See [CLI setup and commands](docs/COLAB_CLI.md).

## Colab

Open a notebook while signed into the GitHub account that has access to this private repository.
Select a GPU runtime and add a Colab Secret named `GH_TOKEN` with **Contents: read and write**
permission for `yanzhen4/cs230-self-derived-skills`. Tokens stay in memory, outside notebook
outputs and Git URLs.

| Notebook | Workflow |
| --- | --- |
| [Baseline inference](https://colab.research.google.com/github/yanzhen4/cs230-self-derived-skills/blob/main/notebooks/baseline_inference.ipynb) | Initial model on dev and MATH-500 |
| [Baseline GRPO](https://colab.research.google.com/github/yanzhen4/cs230-self-derived-skills/blob/main/notebooks/baseline_grpo.ipynb) | GRPO without skills and checkpoint evaluation |
| [Skill pipeline](https://colab.research.google.com/github/yanzhen4/cs230-self-derived-skills/blob/main/notebooks/skill_pipeline.ipynb) | Rollouts, global bank and pilot |
| [Skill GRPO](https://colab.research.google.com/github/yanzhen4/cs230-self-derived-skills/blob/main/notebooks/skill_grpo.ipynb) | Pilot-gated GRPO with skills, evaluated without them |
| [GPU probe](https://colab.research.google.com/github/yanzhen4/cs230-self-derived-skills/blob/main/notebooks/colab_runner.ipynb) | Model checks and step timing |

Run all cells. Change `RUN_NAME` for a new experiment; existing names resume or reuse saved
results. Text artifacts are committed to `data/runs/<RUN_NAME>/` and pushed every 60 seconds
and after each subprocess. The most recent interval can be lost on abrupt runtime deletion.
A failed push leaves files and commits in the runtime and is retried; a final sync failure raises
an error. Use one writer to the repository at a time; divergent remote updates require Git
reconciliation before another push.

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
uv run python experiments/train_grpo.py --config configs/grpo_math.yaml \
  --output-dir data/runs/my-run --checkpoint-root /path/to/model-storage/my-run --max-steps 60
```

## Provenance

Based on [Eric's original repository](https://github.com/Ruichu-Xia/self-derived-skills), with
its Git history retained. Historical artifacts were copied from Eric's shared `runs` folder.
Original run metadata, metrics, sampling settings and prompts are preserved. This reorganization
does not rerun training or change the skill pilot gate. See [the design](docs/DESIGN.md),
[data provenance](data/README.md), and the reports for experiment details.
