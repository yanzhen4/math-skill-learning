# Experiment output

- [runs/](runs/) holds versioned training records, generated skills, evaluation metrics, and per-question responses. Start with the [266-question response index](runs/transfer-266-responses/) or the [GRPO ablations](runs/ablations/).
- [figures/](figures/) holds generated report figures.
- `sft/`, `opd/`, `grpo/`, and `models/` are local run directories created by the training commands. Local weights and optimizer checkpoints are ignored by Git. Cloud jobs can use mounted storage for their checkpoints.

The [main result table](../docs/TRANSFER_266_RESULTS.md) and [training index](../docs/TRAINING_RUNS.md) link to the corresponding runs.
