# SFT prompts

- [transfer_instructions.json](transfer_instructions.json) records the exact user instruction prefix for each frozen 482-example training arm.
- [demonstrations.py](demonstrations.py) contains the versioned student and teacher prompts used to generate earlier multi-skill demonstrations. The old GRPO phase-two candidate layout reuses its student instruction.
- [preview.py](preview.py) defines generation and review prompts for the ten-example SFT pilot. The [preview manifest](preview_manifest.json) records the wording and hashes.
- [aws_supervisor.txt](aws_supervisor.txt) is the AWS orchestration prompt.

The complete tokenization inputs are in [training data](../../data/training/sft/) and [frozen evaluation data](../../data/testing/transfer-266/).
