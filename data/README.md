# Data and experiment records

`datasets/` stores the exact cleaned task records, including problems, reference solutions,
answers, difficulty, subject, and stable problem IDs. `sources.json` records pinned upstream
revisions. `configs/math_split.json` defines the existing development split.

| File | Rows | Source |
| --- | ---: | --- |
| `datasets/train.jsonl` | 6,493 | EleutherAI/hendrycks_math, pinned revision in sources.json |
| `datasets/dev.jsonl` | 1,000 | Same source; fixed difficulty-stratified holdout |
| `datasets/math500.jsonl` | 500 | HuggingFaceH4/MATH-500, pinned revision in sources.json |

Loaders prefer these versioned snapshots and validate counts, IDs, revision, and the dev manifest.
The 200-problem learning-curve subset is derived from dev using the original seed.
`scripts/export_datasets.py` materializes snapshots from the project loaders.

`runs/` contains 61 original non-model files imported from
[Eric's shared folder](https://drive.google.com/drive/folders/1EyPwHPSOiZdkqy8fidEQDMyUurGz-YNq).
[The migration manifest](../output/migration_manifest.json) records each source ID, original byte count and SHA-256 digest.
Historical JSON and JSONL bytes are preserved, including original paths in run metadata.

- `pre-rl/`: original model evaluation on dev and MATH-500.
- `grpo-baseline-seed230/`: first GRPO experiment.
- `grpo-lr1e-5-60steps-seed230/`: revised-learning-rate GRPO experiment.
- `skills-seed230/`: construction rollouts, all candidate skills, selected bank, and pilot.

Model artifacts and full checkpoint directories are stored in the Drive location in
`configs/checkpoint_storage.json`. New non-model outputs are synchronized to GitHub by the
shared Colab runner.

Upstream sources:
- https://huggingface.co/datasets/EleutherAI/hendrycks_math
- https://huggingface.co/datasets/HuggingFaceH4/MATH-500

Dataset attribution and licensing remain those of the upstream sources. The original repository
notes the MATH source takedown and the absence of a license on the MATH-500 dataset card;
these snapshots are kept within this private project repository.

## Current skill-transfer evaluation

`analysis/skill-transfer-315-v3-one-source/` contains 39 skill-source questions and 266 test questions across 39 clusters (305 total). Load `test_questions_with_reference.jsonl` directly for evaluation.
