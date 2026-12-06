# RL (GRPO)

RL trains a LoRA adapter on Qwen3.5-0.8B with GRPO, using TRL. For each problem the model writes
four solutions. Each one earns a reward of 1 if its final boxed answer is correct, and 0
otherwise. The three runs share [`configs/grpo_transfer.yaml`](configs/grpo_transfer.yaml): 60
updates of 8 problems, sampling temperature 1, LoRA rank 32 and alpha 64, learning rate 1e-5, no KL
penalty, and seed 230. Only the training prompts change:

| Setting | Training prompts | Skills in each prompt |
| --- | --- | --- |
| `no_skill` | [`train_no_skill.jsonl`](../data/training/grpo/train_no_skill.jsonl) | None |
| `one_skill` | [`train_relevant.jsonl`](../data/training/grpo/train_relevant.jsonl) | The relevant skill |
| `four_skills` | [`train_relevant_3.jsonl`](../data/training/grpo/train_relevant_3.jsonl) | The relevant skill and three others |

The 558 training problems are the problems of the 219 training groups, minus each group's skill
source and one problem whose reference answer the grader can't read.

RL's prompts differ from the SFT and OPD prompts. A skill prompt first asks the model to name one
skill (`Selected skill: S#`) and give a reason, and RL draws its own distractor skills.

## Files

| File | Purpose |
| --- | --- |
| [`build_prompts.py`](build_prompts.py) | Builds RL's 3 training and 4 test prompt files from the skill library, and checks them against `data/` |
| [`train.py`](train.py) | Trains one setting, resuming from the latest checkpoint |
| [`evaluate.py`](evaluate.py) | Scores the untrained model or an adapter on one prompt file, with greedy decoding |
| [`run_record.py`](run_record.py) | Records each run's command, settings, Git commit, and package versions |
| [`configs/grpo_transfer.yaml`](configs/grpo_transfer.yaml) | Training settings shared by the three runs |

## Environment

RL uses Python 3.12 with the project's `train` and `cuda` extras:

```bash
uv sync --extra train --extra cuda
```

The `cuda` extra installs flash-linear-attention, which Qwen3.5's linear-attention layers need to
run at full speed on a GPU. The reported runs used an NVIDIA L4. Greedy answers can differ on
other GPU types, so `evaluate.py` refuses to resume a run that started on another device.

[`docs/TRAINING_RUNS.md`](../docs/TRAINING_RUNS.md#rl) has the training and evaluation commands.
