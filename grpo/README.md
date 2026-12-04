# GRPO

[Prompt templates and builders](prompts/)

The three main GRPO runs use the same TRL trainer on Qwen3.5-0.8B. The training prompt determines which skill setting is run.

| Job | Training prompt file | Skills shown during training |
| --- | --- | --- |
| `rl-noskill` | [train_no_skill.jsonl](../data/training/grpo/train_no_skill.jsonl) | 0 |
| `rl-relevant` | [train_relevant.jsonl](../data/training/grpo/train_relevant.jsonl) | 1 relevant |
| `rl-skill` | [train_relevant_3.jsonl](../data/training/grpo/train_relevant_3.jsonl) | 1 relevant and 3 distractors |

[train.py](train.py) runs the local training command, [trainer.py](trainer.py) constructs the TRL trainer, and [reward.py](reward.py) wraps the shared answer grader for GRPO. [evaluate.py](evaluate.py) scores one of the frozen test prompts. [configs/grpo_transfer.yaml](configs/grpo_transfer.yaml) defines the transfer training settings. The [Modal launcher](modal_ablation.py) runs jobs from [run_ablation_job.py](run_ablation_job.py).

See the [reproduction index](../docs/TRAINING_RUNS.md#grpo-reproduction) for local commands and Modal setup. Published responses are in [output/transfer-266/grpo](../output/transfer-266/grpo/). Newly reproduced local runs can write to `output/grpo/`; the ablation runner defaults local weight storage to `output/models/grpo/`.
