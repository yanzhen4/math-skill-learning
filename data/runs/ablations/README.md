# Transfer ablations

Larger-model and RL rows of the [plan](../../../plan.md) table, evaluated on the 266 transfer test
questions. Each job writes one folder here; `prompts/` holds the frozen model inputs and their hashes.

| Job | What it runs |
| --- | --- |
| `smoke` | 2 GRPO steps and 8 short answers, to check every code path |
| `eval-0.8b` | Base Qwen3.5-0.8B |
| `eval-4b` | Qwen3.5-4B, the larger model |
| `eval-rl-phase1` | Phase 1 no-skill GRPO adapter (`grpo-lr1e-5-60steps-seed230`) |
| `rl-noskill` | New no-skill GRPO on the 558 training-side questions, then its evaluation |

All evaluations use greedy decoding, 2,048 new tokens, thinking off, bf16, and batch size 16, on a
Modal L4. Jobs are defined in `scripts/run_ablation_job.py`.

## Running a job on Modal

Once per Modal workspace, create a secret named `cs230-github` with the key `GH_TOKEN`, holding a
GitHub token that can push to this repository (Modal dashboard > Secrets > Custom).

Then, from the repository root:

```bash
uvx modal run --detach scripts/modal_ablation.py --job smoke
```

The container clones branch `eric-ablations`, so push code changes before launching. `--detach`
keeps the job running after the terminal closes; logs are in the Modal dashboard under the app
`cs230-ablations`. Several jobs can run at once.

Results are pushed here every minute. Adapters and resumable checkpoints are stored as assets of the
draft GitHub release `ablation-models`. Launching an interrupted job again resumes it.

## Reading results

```bash
git pull
python scripts/ablation_table.py
```

Each evaluation folder also has `summary.md`, readable on GitHub. "Unseen" accuracy excludes the 13
test questions that phase 1 GRPO trained on; "cluster avg" weights the 39 clusters equally.
