# Per-question responses for the 266-question transfer evaluation

Use [the evaluation index](manifest.json) to find results by method, training setting, checkpoint, and the skills shown at test time. Join responses across runs on `problem_id`. [The problem registry](problems.jsonl) contains the question, cluster, and reference answer for each ID. [The results table](../../../docs/TRANSFER_266_RESULTS.md) gives the aggregate scores.

| Method | Completed evaluations and response files |
| --- | --- |
| Base | [Four inference conditions](base/untrained/) |
| SFT | [No skill, step 30](sft/no_skill/1e-5/step-30/), [one relevant skill, step 30](sft/one_skill/1e-5/step-30/), [one relevant skill plus three distractors, step 30](sft/four_skills/1e-5/step-30/), and the 3+1 evaluation at step 60 for [`1e-5`](sft/four_skills/1e-5/step-60/four_skills/) and [`5e-5`](sft/four_skills/5e-5/step-60/four_skills/) |
| GRPO | No-skill training ([no-skill evaluation](../ablations/rl-noskill/test_no_skill/results.jsonl), [other three conditions](../ablations/skills-rl-noskill/)), [one-skill training](../ablations/rl-relevant/), and [3+1 training](../ablations/rl-skill/) |
| OPD | [No skill, steps 20 and 40](opd/no_skill/), [one relevant skill, step 40](opd/one_skill/step-40/), and [one relevant skill plus three distractors, step 40](opd/four_skills/step-40/) |

Each first-pass file contains 266 responses. `completion` contains the generated answer text, `correct` is the recorded grade, and `truncated` marks a response that hit the output limit. The index provides the file path, row count, and SHA-256 hash. The [GRPO ablation prompts](../ablations/prompts/) preserve the exact inputs for those runs.

For SFT, `responses-2048.jsonl` contains the first pass. Use the matching record from `retries-4096.jsonl` wherever one exists to reproduce the reported combined accuracy. Use `correct` for the step-30 retries and `correct_4096` for the step-60 retries. A retry may itself be truncated.

The archive covers the 46 completed conditions in the current 266-question results table and its additional-checkpoint table. It excludes evaluations still in progress.
