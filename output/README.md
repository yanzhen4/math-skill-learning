# Model answers

Every answer behind the report's numbers. Each answer file has one JSON row per test problem,
with its `problem_id`, the model's `completion`, whether it is `correct`, and whether it was
`truncated` at the token limit. Join files on `problem_id`. [`problems.jsonl`](problems.jsonl)
holds each problem's question, group, and reference answer.

| Folder | Contents |
| --- | --- |
| [`base/untrained/<condition>/`](base/untrained/) | The untrained 0.8B model, with the SFT and OPD test prompts |
| [`sft/<setting>/1e-5/step-30/<condition>/`](sft/) | SFT at step 30 |
| [`grpo/<setting>/step-60/<condition>/`](grpo/) | RL at step 60 |
| [`opd/<setting>/step-<N>/<condition>/`](opd/) | OPD at step 121 (`no_skill`) or 120 (the other two settings) |
| [`untrained/`](untrained/) | The untrained 0.8B and 2B models with RL's prompts and with a plain step-by-step prompt |
| [`labels/`](labels/) | The error labels behind the report's error analysis |

`<setting>` names the skills in the training prompts (`no_skill`, `one_skill`, `four_skills`), and
`<condition>` names the skills in the test prompts (the same three, or `all_skills`).
[`manifest.json`](manifest.json) lists the 40 main evaluations, each with its file, hash, and
correct count. [`docs/TRAINING_RUNS.md`](../docs/TRAINING_RUNS.md#from-local-outputs-to-output)
shows how each evaluator's output maps to these folders.

SFT's answers that hit the 2,048-token limit were rerun with a 4,096-token limit. The rerun is
stored in the same row, under `retry_4096`, and the reported accuracy uses its `correct` field.

## Untrained models

| Folder | Prompts | Used for |
| --- | --- | --- |
| `rl_prompt/<model>/<condition>/` | [`data/testing/grpo/`](../data/testing/grpo/) | The 2B row of the main table |
| `plain_prompt/<model>/one_skill/` | [`test_relevant_plain.jsonl`](../data/testing/plain/test_relevant_plain.jsonl) | The report's comparison of the untrained models with and without a skill |
| `plain_prompt/<model>/other_topic_skill/` | [`test_placebo_plain.jsonl`](../data/testing/plain/test_placebo_plain.jsonl) | The same comparison, with another topic's skill |

The plain prompt without a skill is the same file as RL's no-skill prompt, so those runs are
stored once, in `rl_prompt/<model>/no_skill/`. All runs used greedy decoding, up to 2,048 new
tokens, and an NVIDIA L4 GPU. The models are Qwen/Qwen3.5-0.8B at revision `2fc0636` and
Qwen/Qwen3.5-2B at revision `15852e8`.

## Error labels

Claude Sonnet assigned these labels by following each folder's codebook, with model names hidden.
Where a folder has a `key.jsonl`, it maps each label's `id` to its problem and model.

| Folder | Labels |
| --- | --- |
| [`labels/failure_modes/`](labels/failure_modes/) | The first error in each of the 570 wrong answers of the untrained 0.8B and 2B models |
| [`labels/skill_checks/`](labels/skill_checks/) | Whether the skill contains the method the 0.8B got wrong (`skill_fix`), and whether the 2B's correct answers already follow the skill (`method_use`) |
| [`labels/sft_opd/`](labels/sft_opd/) | The first error in 218 answers that SFT or OPD got wrong |

In `failure_modes/`, the conditions are `none` (no skill), `relevant` and `placebo` (the plain
prompt with the relevant skill or another topic's skill), and `phase2` (RL's prompt with the
relevant skill). In `sft_opd/`, the 59 rows in the `opd_changed` set label answers from an earlier
OPD snapshot, the one-skill setting at step 40. Those answers aren't in `output/`. They're in Git
history at commit `a662f58`.
