# Math skill learning

Code, data, and results for our CS230 project, *Training and Inference Harnesses for Mathematical
Reasoning in Small Language Models*, by Yanzhen Shen and Eric Xia (Stanford University, fall
2026). The [final report](docs/final_report.pdf) and the [poster](poster/poster.pdf) describe the
study.

## The study

A **skill** is a short written procedure for one type of math problem: when it applies, its
steps, and a common mistake to check. We put skills in the prompt of Qwen3.5-0.8B and test it on
266 problems from the MATH dataset. Each test skill is written from a different problem that is
solved the same way, so no skill is tested on its own source problem.

We compare the untrained model with three ways of training it, each with a LoRA adapter:

- **SFT** trains on 482 worked solutions written by Claude Opus.
- **RL** uses GRPO: the model writes its own solutions and is rewarded when the final answer is
  correct.
- **OPD** (on-policy distillation) trains the model to match Qwen3.5-2B on the model's own
  solutions.

Each method trains with one of three prompt formats: no skill, the relevant skill, or a shortlist
of the relevant skill and three others. We test every model with those three formats and with all
39 test skills in the prompt (the full library). The report calls these formats the training and
inference harnesses.

## Main results

Accuracy (%) on the 266 test problems:

| Model | No skills | Single skill | Four-skill shortlist | Full library |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B, untrained | 70.3 | 65.8 | 67.7 | 68.4 |
| Qwen3.5-2B, untrained\* | 88.3 | 75.2 | 76.7 | 61.3 |
| SFT, trained with no skills | 51.5 | 42.9 | 42.1 | 35.3 |
| SFT, trained with single skill | 37.2 | 42.9 | 46.6 | 36.5 |
| SFT, trained with four-skill shortlist | 41.4 | 47.4 | 47.4 | 35.7 |
| RL\*, trained with no skills | 71.8 | 56.8 | 46.2 | 21.1 |
| RL\*, trained with single skill | 65.8 | 63.2 | 60.2 | 37.2 |
| RL\*, trained with four-skill shortlist | 71.1 | 68.4 | 71.8 | 55.3 |
| OPD, trained with no skills | 73.7 | 70.3 | 73.3 | 64.3 |
| OPD, trained with single skill | 74.4 | 69.9 | 72.6 | 67.3 |
| OPD, trained with four-skill shortlist | 76.7 | 72.9 | 75.6 | 66.5 |

\* RL and the untrained 2B model were tested with RL's own prompts, in
[`data/testing/grpo/`](data/testing/grpo/). The other rows use the prompts in
[`data/testing/transfer-266/`](data/testing/transfer-266/).

Every number comes from the per-problem answers in [`output/`](output/).
[`output/manifest.json`](output/manifest.json) lists the file and correct count behind each
untrained 0.8B, SFT, RL, and OPD number.

## Repository layout

| Folder | Contents |
| --- | --- |
| [`skill/`](skill/) | Scripts that grouped MATH problems by method and wrote the skills |
| [`sft/`](sft/), [`grpo/`](grpo/), [`opd/`](opd/) | Training and evaluation for SFT, RL, and OPD |
| [`common/`](common/) | Generation, answer grading, and file helpers shared by the three methods |
| [`data/`](data/) | The frozen skill library, training sets, and test prompts |
| [`output/`](output/) | Every answer behind the results, and the error labels |
| [`docs/`](docs/) | The final report and the commands for each training run |
| [`poster/`](poster/) | Poster source and PDF |

## Reproducing the results

The three methods need different library versions, so each has its own environment: see the
[SFT](sft/README.md), [RL](grpo/README.md), and [OPD](opd/README.md) guides. Every run used one
NVIDIA L4 GPU. [`docs/TRAINING_RUNS.md`](docs/TRAINING_RUNS.md) gives the commands for all nine
training runs and shows where each one's answers go. The trained adapters aren't published.

These checks need no GPU. Run them from the repository root with
[uv](https://docs.astral.sh/uv/):

```bash
uv run python -m grpo.build_prompts             # rebuild RL's prompt files and compare with data/
uv run python -m opd.verify                     # check OPD's inputs, hashes, and splits
uv run python -m skill.check_skill_revision_v2  # check the skill library's v1 -> v2 edits
```
