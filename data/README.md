# Frozen data

Every training and test input of the study. The files are frozen: manifests record their SHA-256
hashes, and the training and evaluation code checks them before it runs.

| Folder | Contents |
| --- | --- |
| [`skills/`](skills/) | The skill library [`v2.jsonl`](skills/v2.jsonl) (219 training and 39 test skills), its v1 drafts and edit records, and the problem groups the skills were written from |
| [`testing/transfer-266/`](testing/transfer-266/) | The 266 test problems, their reference answers, the 39 test skills, and the four test prompt files used for the untrained 0.8B model, SFT, and OPD |
| [`testing/grpo/`](testing/grpo/) | RL's four test prompt files for the same 266 problems |
| [`testing/plain/`](testing/plain/) | Plain step-by-step prompts with the relevant skill, or with another topic's skill, used to test the untrained models |
| [`training/sft/`](training/sft/) | SFT's 482 worked solutions for each setting, with hashes and the LLaMA-Factory configuration |
| [`training/grpo/`](training/grpo/) | RL's 558 training prompts for each setting |
| [`training/opd/`](training/opd/) | OPD's 482 training prompts for each setting |

[`grpo-prompts-manifest.json`](grpo-prompts-manifest.json) records the hashes of RL's prompt
files, which `python -m grpo.build_prompts` rebuilds. The test prompts in
[`testing/transfer-266/`](testing/transfer-266/) were rendered outside this repository. Their
manifest records their hashes, the skill library they came from, and the evaluation settings.

21 of the 219 training skills are written in Chinese. They come from an early pilot and appear in
the training prompts as written. All 39 test skills and all test prompts are in English.

The problems come from the MATH dataset, as distributed in
[EleutherAI/hendrycks_math](https://huggingface.co/datasets/EleutherAI/hendrycks_math/tree/21a5633873b6a120296cce3e2df9d5550074f4a3).
The group metadata keeps flags for overlap with
[MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be).
