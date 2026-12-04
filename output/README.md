# Per-question responses for the 266-question transfer evaluation

Use [the evaluation index](manifest.json) to find results by method, training setting, checkpoint, and the skills shown at test time. Join responses across runs on `problem_id`. [The problem registry](problems.jsonl) contains the question, cluster, and reference answer for each ID. [The results table](../docs/main_table.md) gives the aggregate scores.

| Method | Completed evaluations and response files |
| --- | --- |
| Base | [Four inference conditions](base/untrained/) |
| SFT | [No skill, step 30](sft/no_skill/1e-5/step-30/), [one relevant skill, step 30](sft/one_skill/1e-5/step-30/), [one relevant skill plus three distractors, step 30](sft/four_skills/1e-5/step-30/) |
| GRPO | [No skill, step 60](grpo/no_skill/step-60/), [one relevant skill, step 60](grpo/one_skill/step-60/), and [one relevant skill plus three distractors, step 60](grpo/four_skills/step-60/) |
| OPD | [No skill, step 121](opd/no_skill/step-121/), [one relevant skill, step 120](opd/one_skill/step-120/), and [one relevant skill plus three distractors, step 120](opd/four_skills/step-120/) |

Each first-pass file contains 266 responses. `completion` contains the generated answer text, `correct` is the recorded grade, and `truncated` marks a response that hit the output limit. The index provides the file path, row count, and SHA-256 hash. The [GRPO ablation prompts](../data/testing/grpo/) preserve the exact inputs for those runs.

For SFT, `responses-2048.jsonl` keeps the first pass at the top level and embeds the 4096-token retry under `retry_4096` on the same row. For the reported combined accuracy, use `retry_4096.correct` where present and top-level `correct` otherwise. A retry may itself be truncated. The index records the number of embedded retries as `retry_4096_rows`.

The archive covers the 40 conditions in the 266-question results table.

OPD responses use checkpoints 120 (skill-trained arms, 480 prompt presentations) and 121 (no-skill arm, 482 presentations). They replace the previous step-40 snapshot; earlier responses remain in Git history. OPD index entries include the original evaluation protocol and metrics for provenance.
