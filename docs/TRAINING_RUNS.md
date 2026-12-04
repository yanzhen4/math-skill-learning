# Reproducing the nine training settings

Training and evaluation artifacts default to the top-level [`output/`](../output/) directory. The table maps the training settings behind the [266-question main results](TRANSFER_266_RESULTS.md) to their inputs, entry points, and reported checkpoints. The [per-question response index](../output/runs/transfer-266-responses/) covers the evaluated checkpoints.

| Method | Training skill setting | Training job | Main table checkpoint |
| --- | --- | --- | ---: |
| SFT | No skill | `python -m sft.train --arm no_skill --output output/sft/no_skill` | 30 |
| SFT | One relevant | `python -m sft.train --arm one_skill --output output/sft/one_skill` | 30 |
| SFT | One relevant + three distractors | `python -m sft.train --arm four_skills --output output/sft/four_skills` | 30 |
| GRPO | No skill | `rl-noskill` | 60 |
| GRPO | One relevant | `rl-relevant` | 60 |
| GRPO | One relevant + three distractors | `rl-skill` | 60 |
| OPD | No skill | `bash opd/run.sh no_skill` | 40 |
| OPD | One relevant | `bash opd/run.sh one_skill` | 40 |
| OPD | One relevant + three distractors | `bash opd/run.sh four_skills` | 40 |

**SFT.** The [SFT handoff](../sft/README.md) describes the pinned environment, shared LoRA trainer, and the three frozen 482-example datasets. Use `sft.evaluate` for the four test conditions and the 4096-token truncation retries.

## GRPO reproduction

The [Modal launcher](../grpo/modal_ablation.py) runs the jobs defined in the [ablation runner](../grpo/run_ablation_job.py). For example, `uvx modal run --detach grpo/modal_ablation.py --job rl-relevant --branch YOUR_BRANCH` starts the single-skill run on a results branch. The runner pushes results to that branch and uploads adapters to the project's [ablation-models release](https://github.com/yanzhen4/small-lm-math-skills/releases/tag/ablation-models). Set up the required GitHub secret in Modal and use a branch where results can be written. The original no-skill training job evaluates the no-skill condition. Use the companion `skills-rl-noskill` job for the other three. The resolved configurations are in the [no-skill](../output/runs/ablations/rl-noskill/train/grpo_config.yaml), [one-skill](../output/runs/ablations/rl-relevant/train/grpo_config.yaml), and [3+1](../output/runs/ablations/rl-skill/train/grpo_config.yaml) run directories.

To train locally without writing to the shared model release, use the resolved configuration and frozen prompts directly. Set `JOB` and `PROMPT` to `rl-noskill` / `train_no_skill`, `rl-relevant` / `train_relevant`, or `rl-skill` / `train_relevant_3`. The original Modal image uses Python 3.13, PyTorch 2.14.1, and the repository's `train` and `cuda` extras.

```bash
JOB=rl-relevant
PROMPT=train_relevant
OUT="output/grpo/$JOB"
python -m grpo.train \
  --config "output/runs/ablations/$JOB/train/grpo_config.yaml" \
  --prompts "data/training/grpo/$PROMPT.jsonl" \
  --output-dir "$OUT/train" --checkpoint-root "$OUT/checkpoints" --max-steps 60

for CONDITION in test_no_skill test_relevant test_relevant_3 test_all_skills; do
  python -m grpo.evaluate \
    --model 0.8B --batch-size 16 --max-new-tokens 2048 \
    --prompts "data/testing/grpo/$CONDITION.jsonl" \
    --adapter "$OUT/checkpoints/final_adapter" --output-dir "$OUT/eval/$CONDITION"
done
```

## OPD reproduction

The [OPD handoff](../opd/README.md) covers all three settings, pinned student and teacher weights, the shared 482-question training pool, rollout configuration, and evaluation. The 3+1 runner saves and evaluates checkpoint 40 before resuming to step 121, then evaluates checkpoint 120, as in the AWS run. The main table uses checkpoint 40. Each OPD replicate uses the [frozen evaluation prompts](../data/testing/transfer-266/).

Training commands produce local checkpoint files. The GitHub release contains the GRPO adapters. The SFT and OPD training packages include configurations and data for reproducing their checkpoints.
