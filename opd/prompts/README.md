# OPD prompts

[transfer_instructions.json](transfer_instructions.json) records the exact user instruction prefix used for each training arm. [transfer.py](transfer.py) formats candidate skills and reconstructs the seeded 3+1 prompts for verification.

The student and teacher receive the same prompt during OPD. The [482-question training inputs](../../data/training/opd/) and the [266-question evaluation inputs](../../data/testing/transfer-266/) retain the original rendered messages and hashes.
