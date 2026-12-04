# Transfer ablations

Larger-model and RL rows of the [plan](../../../docs/plan.md) table, evaluated on the 266 transfer test
questions. Each job writes one folder here; [training prompts](../../../data/training/grpo/) and [evaluation prompts](../../../data/testing/grpo/) are indexed by the [frozen manifest](../../../data/grpo-prompts-manifest.json).

| Job | What it runs |
| --- | --- |
| `smoke` | 2 GRPO steps and 8 short answers, to check every code path |
| `eval-0.8b` | Base Qwen3.5-0.8B |
| `eval-2b` | Qwen3.5-2B, checked because 4B is near 100% without skills |
| `eval-4b` | Qwen3.5-4B, the larger model |
| `rl-noskill` | New no-skill GRPO on the 558 training-side questions, then its evaluation |
| `rl-skill` | The same GRPO, with each question's skill among 3 distractors, then all 4 conditions |
| `rl-relevant` | The same GRPO, with only each question's own skill, then all 4 conditions |
| `skills-0.8b`, `skills-2b`, `skills-4b` | Each base model in the 3 skill conditions |
| `skills-rl-noskill` | The `rl-noskill` adapter in the 3 skill conditions |
| `plain-0.8b`, `plain-2b` | Base 0.8B and 2B with skills added to the no-skill prompt |
| `placebo-0.8b`, `placebo-2b` | Base 0.8B and 2B with another cluster's skill, same format |
| `nocheck-0.8b`, `nocheck-2b` | The plain relevant and placebo conditions without each skill's check |

Each evaluation folder is named after its prompt file in [evaluation prompts](../../../data/testing/grpo/):

| Prompt file | Condition |
| --- | --- |
| `test_no_skill` | Plain MATH prompt, no skills |
| `test_relevant` | The question's own cluster skill only |
| `test_relevant_3` | Own skill plus 3 other evaluation skills, shuffled |
| `test_all_skills` | All 39 evaluation skills, shuffled |
| `test_relevant_plain` | `test_relevant`'s skill, as tips above the `test_no_skill` prompt |
| `test_relevant_3_plain` | `test_relevant_3`'s skills and order, in the same plain format |
| `test_placebo_plain` | One seeded skill from a different cluster, in the same plain format |
| `test_relevant_plain_nocheck`, `test_placebo_plain_nocheck` | The two files above without each skill's "Pitfalls and check" line |

Skills are the v2 reviewed skills, listed in phase 2's candidate format (`STUDENT_PROMPT`, the
problem, then `S1`, `S2`, ...). Distractors and order are drawn per question with a fixed seed;
`relevant_skill` in each row records where the own skill is. `train_relevant_3` and
`train_relevant` (own skill only) use training-side skills only; 21 of them are written in Chinese in both v1 and v2 and are used as they are.

The phase 2 format also asks for a concise answer, so it changes the instructions as well as
adding skills. The `_plain` files keep the `test_no_skill` prompt word for word and put the same
skills above it, so comparing them with `test_no_skill` isolates the effect of the skill text.

All evaluations use greedy decoding, 2,048 new tokens, thinking off, bf16, and batch size 16, on a
Modal L4. The one exception is 4B with all 39 skills, at batch size 4 to fit in memory. Jobs are
defined in `grpo/run_ablation_job.py`.

## Running a job on Modal

Once per Modal workspace, create a secret named `cs230-github` with the key `GH_TOKEN`, holding a
GitHub token that can push to this repository (Modal dashboard > Secrets > Custom).

Then, from the repository root:

```bash
uvx modal run --detach grpo/modal_ablation.py --job smoke
```

The container clones branch `eric-ablations`, so push code changes before launching. `--detach`
keeps the job running after the terminal closes; logs are in the Modal dashboard under the app
`cs230-ablations`. Several jobs can run at once.

Results are pushed here every minute. Adapters and resumable checkpoints are stored as assets of the
draft GitHub release `ablation-models`. Launching an interrupted job again resumes it.

## Reading results

```bash
git pull
python grpo/ablation_table.py
```

Each evaluation folder also has `summary.md`, readable on GitHub. "Cluster avg" weights the 39
clusters equally.

`python grpo/compare_conditions.py` compares each skill condition with no skill question by
question (exact McNemar test), compares the relevant skill with the placebo, and reports how often
models name the relevant skill. [`failure-modes/`](failure-modes/) labels why every wrong answer of
base 0.8B and 2B went wrong.
[`grpo-behavior/`](grpo-behavior/) compares base 0.8B with GRPO with skills answer by answer, and
GRPO with the relevant skill only against GRPO with 3 distractors.
`python grpo/compare_grpo_runs.py` prints the accuracy and paired comparisons of the three GRPO
runs. `output/figures/` holds the GRPO test accuracy, training curve, and behaviour figures.
