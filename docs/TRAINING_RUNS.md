# Reproducing the training runs

Each of the three methods trains with three prompt formats, which makes nine runs. This page lists
the command for each run, the checkpoint the report uses, and where its answers go. Run every
command from the repository root, in that method's environment: see the [SFT](../sft/README.md),
[RL](../grpo/README.md), and [OPD](../opd/README.md) guides. All runs used one NVIDIA L4 GPU.

The settings are named by the skills in the training prompts: `no_skill`, `one_skill` (the
relevant skill), and `four_skills` (the relevant skill and three others).

| Method | Setting | Command | Reported checkpoint |
| --- | --- | --- | ---: |
| SFT | `no_skill` | `python -m sft.train --arm no_skill` | 30 |
| SFT | `one_skill` | `python -m sft.train --arm one_skill` | 30 |
| SFT | `four_skills` | `python -m sft.train --arm four_skills` | 30 |
| RL | `no_skill` | [RL commands](#rl) with `PROMPT=train_no_skill` | 60 |
| RL | `one_skill` | [RL commands](#rl) with `PROMPT=train_relevant` | 60 |
| RL | `four_skills` | [RL commands](#rl) with `PROMPT=train_relevant_3` | 60 |
| OPD | `no_skill` | `bash opd/run.sh no_skill` | 121 |
| OPD | `one_skill` | `bash opd/run.sh one_skill` | 120 |
| OPD | `four_skills` | `bash opd/run.sh four_skills` | 120 |

Every reported checkpoint has seen about 480 training problems. SFT takes 30 updates of 16
problems, RL takes 60 updates of 8 problems with 4 answers each, and OPD takes 120 updates of 4. SFT trains for 60 steps, and the report uses step 30. OPD's no-skill run is reported at
step 121, which adds a final update with the last 2 of its 482 problems.

## SFT

```bash
ARM=four_skills
python -m sft.train --arm "$ARM" --prepare-only   # check the data, lengths, and loss mask
python -m sft.train --arm "$ARM"
python -m sft.evaluate --checkpoint "output/sft/$ARM/final_adapter/checkpoint-30" \
  --output "output/sft/$ARM/eval-step-30"
```

The evaluator runs the four test conditions. It reruns answers that hit the 2,048-token limit with
a 4,096-token limit and grades the problem by the rerun.

## RL

```bash
SETTING=four_skills       # no_skill, one_skill, or four_skills
PROMPT=train_relevant_3   # train_no_skill, train_relevant, or train_relevant_3, to match
OUT="output/grpo/$SETTING"
python -m grpo.train --config grpo/configs/grpo_transfer.yaml \
  --prompts "data/training/grpo/$PROMPT.jsonl" --max-steps 60 \
  --output-dir "$OUT/train" --checkpoint-root "$OUT/models"
for TEST in test_no_skill test_relevant test_relevant_3 test_all_skills; do
  python -m grpo.evaluate --model 0.8B --prompts "data/testing/grpo/$TEST.jsonl" \
    --adapter "$OUT/models/final_adapter" --output-dir "$OUT/eval/$TEST"
done
```

The same evaluator produced the untrained-model runs in [`output/untrained/`](../output/untrained/).
Leave out `--adapter`, and choose `--model 0.8B` or `--model 2B`. The plain-prompt runs use the
prompt files in [`data/testing/plain/`](../data/testing/plain/).

## OPD

```bash
bash opd/run.sh all   # or one setting: no_skill, one_skill, or four_skills
```

The script checks the frozen inputs, trains each setting, and evaluates its reported checkpoint
under the four test conditions. The original four-skill run paused at step 40 for an early
evaluation, then resumed. `python -m opd.train --arm four_skills --stop-after-step-40` repeats that
pause.

## From local outputs to `output/`

The published answers in [`output/`](../output/) were copied by hand from each evaluator's output.
The rows are unchanged.

| Method | The evaluator writes | Published as |
| --- | --- | --- |
| SFT | `output/sft/<setting>/eval-step-30/<condition>/responses.jsonl` | `output/sft/<setting>/1e-5/step-30/<condition>/responses-2048.jsonl` |
| RL | `output/grpo/<setting>/eval/<test file>/results.jsonl` | `output/grpo/<setting>/step-60/<condition>/responses-2048.jsonl` |
| OPD | `output/opd/evaluation/<setting>-2048/step-<N>/<condition>/results.jsonl` | `output/opd/<setting>/step-<N>/<condition>/responses-2048.jsonl` |

RL's test files map to the conditions as follows: `test_no_skill` -> `no_skill`, `test_relevant`
-> `one_skill`, `test_relevant_3` -> `four_skills`, and `test_all_skills` -> `all_skills`.
