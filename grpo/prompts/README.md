# GRPO prompts

- [math.py](math.py) contains the plain math baseline, optional tips, and tokenizer probe prompts.
- [transfer.py](transfer.py) renders relevant, distractor, placebo, and all-skill conditions. The phase-two candidate layout uses the exact [SFT student instruction](../../sft/prompts/demonstrations.py) from the original experiment.
- [freeze.py](freeze.py) rebuilds the frozen prompt files. Run `python -m grpo.prompts.freeze --output output/grpo/prompts` from the repository root.
- [aws_supervisor.txt](aws_supervisor.txt) is the AWS orchestration prompt.

The [training inputs](../../data/training/grpo/), [testing inputs](../../data/testing/grpo/), and [hash manifest](../../data/grpo-prompts-manifest.json) are under `data/`.
