# GRPO prompts

- [math.py](math.py) defines the no-skill math prompt.
- [transfer.py](transfer.py) formats the relevant, 3+1 and all-skill conditions. It uses the frozen [candidate-use instruction](../../sft/prompts/demonstrations.py).
- [freeze.py](freeze.py) rebuilds the three training and four test prompt sets. Run `python -m grpo.prompts.freeze` and compare its output with the [input manifest](../../data/grpo-prompts-manifest.json).

The rendered files are in [training](../../data/training/grpo/) and [testing](../../data/testing/grpo/).
