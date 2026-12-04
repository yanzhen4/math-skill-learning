# Frozen training and evaluation data

| Directory | Contents |
| --- | --- |
| [`training/math/`](training/math/) | 6,493 cleaned MATH training problems with answers, solutions, and stable problem IDs |
| [`training/sft/`](training/sft/) | The 482 training conversations for each of the three SFT settings, with configuration and SHA-256 manifests |
| [`training/grpo/`](training/grpo/) | The three frozen training prompt sets, based on 558 eligible training-side problems |
| [`training/opd/`](training/opd/) | All 482 prompts for each OPD setting, including the exact 3+1 prompts used on AWS |
| [`testing/transfer-266/`](testing/transfer-266/) | 266 transfer questions with reference solutions, labels, and the four frozen SFT/OPD evaluation prompt sets |
| [`testing/grpo/`](testing/grpo/) | GRPO evaluation prompts for the same 266 IDs, plus auxiliary ablation prompts |
| [`testing/math/`](testing/math/) | 1,000-question development split, MATH-500, and the historical eval50 and holdout450 splits |

The [GRPO manifest](grpo-prompts-manifest.json) records hashes for its training and testing prompts. The SFT, OPD, and transfer evaluations keep their manifests alongside their input files. [`analysis/`](analysis/) contains the cluster assignments, the frozen transfer split, and training-pool reviews. [`reviews/`](reviews/) holds historical SFT example reviews.

The [source manifest](sources.json) pins the upstream MATH and MATH-500 revisions. [`configs/math_split.json`](../configs/math_split.json) defines the original development split. Dataset attribution and licensing remain those of the upstream sources.

Generated answers, checkpoints, and metrics belong under [`output/`](../output/). For case studies, join the [266-question response files](../output/runs/transfer-266-responses/) by `problem_id`.
