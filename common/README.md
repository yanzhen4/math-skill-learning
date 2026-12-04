# Shared training and evaluation utilities

SFT, GRPO, and OPD all use this directory for:

- [inference.py](inference.py): batched generation and token-limit detection.
- [reward.py](reward.py): final boxed-answer parsing and mathematical correctness.
- [io.py](io.py): JSON Lines, file hashes, and atomic artifact writes.
- [paths.py](paths.py): the repository output root and the pinned 0.8B student model.

Method-specific trainers, reward callbacks, prompts, and runtime configuration live with their own method.
