# OPD prompts

[`transfer_instructions.json`](transfer_instructions.json) records the instruction at the start of
each setting's training prompts. [`transfer.py`](transfer.py) formats candidate skills and
rebuilds the seeded four-skill training prompts, so that `python -m opd.verify` can check them.

The student and teacher receive the same prompt. The rendered prompts are in
[`data/training/opd/`](../../data/training/opd/) for training and
[`data/testing/transfer-266/`](../../data/testing/transfer-266/) for testing.
