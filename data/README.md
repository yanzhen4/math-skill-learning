# Frozen study data

| Directory | Contents |
| --- | --- |
| [`training/sft/`](training/sft/) | 482 training conversations per arm, with per-arm hashes and shared ID lists and configuration |
| [`training/grpo/`](training/grpo/) | 558 training prompts per arm |
| [`training/opd/`](training/opd/) | 482 training prompts per arm, including the exact AWS 3+1 prompts |
| [`testing/transfer-266/`](testing/transfer-266/) | 266 questions, reference solutions, labels, and four evaluation prompt sets for the project baseline, SFT, and OPD |
| [`testing/grpo/`](testing/grpo/) | GRPO's four frozen prompt sets for the same 266 question IDs |
| [`skills/`](skills/) | Frozen v2 skill library, draft inputs, review records, and cluster metadata used by the construction scripts and GRPO prompt builder |

The [GRPO manifest](grpo-prompts-manifest.json) records hashes for its prompt files. Other input sets keep manifests in their own directories. The cluster construction pool comes from [EleutherAI/hendrycks_math](https://huggingface.co/datasets/EleutherAI/hendrycks_math/tree/21a5633873b6a120296cce3e2df9d5550074f4a3). Its metadata retains the overlap flags from [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be).

Join [the per-question responses](../output/transfer-266/) by `problem_id`.
