# Per-question responses for the 266-question transfer evaluation

Use [the evaluation index](manifest.json) to find results by method, training setting, checkpoint, and the skills shown at test time. Join responses across runs on `problem_id`. [The problem registry](problems.jsonl) contains the question, cluster, and reference answer for each ID. [The results table](../../../docs/TRANSFER_266_RESULTS.md) gives the aggregate scores.

| Method | Completed evaluations and response files |
| --- | --- |
| Base | [Four inference conditions](base/untrained/) |
| SFT | [No skill, step 30](sft/no_skill/1e-5/step-30/), [one relevant skill, step 30](sft/one_skill/1e-5/step-30/), [one relevant skill plus three distractors, step 30](sft/four_skills/1e-5/step-30/) |
| GRPO | No-skill training ([no-skill evaluation](../ablations/rl-noskill/test_no_skill/results.jsonl), [other three conditions](../ablations/skills-rl-noskill/)), [one-skill training](../ablations/rl-relevant/), and [3+1 training](../ablations/rl-skill/) |
| OPD | [No skill, step 40](opd/no_skill/step-40/), [one relevant skill, step 40](opd/one_skill/step-40/), and [one relevant skill plus three distractors, step 40](opd/four_skills/step-40/) |

Each first-pass file contains 266 responses. `completion` contains the generated answer text, `correct` is the recorded grade, and `truncated` marks a response that hit the output limit. The index provides the file path, row count, and SHA-256 hash. The [GRPO ablation prompts](../../../data/testing/grpo/) preserve the exact inputs for those runs.

For SFT, `responses-2048.jsonl` keeps the first pass at the top level and embeds the 4096-token retry under `retry_4096` on the same row. For the reported combined accuracy, use `retry_4096.correct` where present and top-level `correct` otherwise. A retry may itself be truncated. The index records the number of embedded retries as `retry_4096_rows`.

The archive covers the 40 conditions in the 266-question results table.
