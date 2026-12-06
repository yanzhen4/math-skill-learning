# SFT prompts

[`transfer_instructions.json`](transfer_instructions.json) records the instruction at the start of
each setting's training prompts. The rendered prompts are in
[`data/training/sft/`](../../data/training/sft/) for training and
[`data/testing/transfer-266/`](../../data/testing/transfer-266/) for testing.

The SFT training prompts list candidate skills as a JSON list, while the test prompts list them as
plain `S1: ...` text.
