# Shared helpers

SFT, RL, and OPD use these modules; the skill scripts use some of them:

- [`inference.py`](inference.py): batched generation that flags answers cut off by the token limit.
- [`reward.py`](reward.py): reads the final boxed answer and checks it against the reference.
- [`io.py`](io.py): JSON Lines files, SHA-256 hashes, and atomic writes.
- [`paths.py`](paths.py): the repository root, the `output/` folder, and the pinned 0.8B model.
