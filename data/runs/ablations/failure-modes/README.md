# Failure modes

Why base Qwen3.5-0.8B and 2B get transfer test questions wrong, with and without skills. Every
wrong answer in four conditions was labelled: 570 answers in total.

| Condition | Evaluation folders |
| --- | --- |
| No skill | `eval-0.8b/test_no_skill`, `eval-2b/test_no_skill` |
| Relevant skill, plain prompt | `plain-0.8b/test_relevant_plain`, `plain-2b/test_relevant_plain` |
| Placebo skill, plain prompt | `placebo-0.8b/test_placebo_plain`, `placebo-2b/test_placebo_plain` |
| Relevant skill, phase 2 prompt | `skills-0.8b/test_relevant`, `skills-2b/test_relevant` |

## Files

| File | Contents |
| --- | --- |
| `codebook.md` | The label definitions the labellers followed |
| `labels.jsonl` | One row per wrong answer: its model, condition, question, and labels |
| `tables.md` | Counts of each label per model and condition |

Each row of `labels.jsonl` has three labels, a quote from the answer at the first wrong step
(`evidence`), and a short reason (`why`):

- `ending`: `finished`, or how it ran out of 2,048 tokens: `spiral` (re-checking after a check
  disagreed), `loop` (repeating text), or `runaway` (an endless procedure).
- `first_error`: `misread` (the given data or question), `method` (a wrong formula, fact, or
  convention), `slip` (arithmetic or algebra), `form`, or `none_found`.
- `skill_role`: `no_skill`, `ignored`, `followed`, `misapplied` (mapped onto the skill wrongly or
  did one of its steps wrongly), or `forced` (used outside the skill's own scope).

Two flags complete it: `skill_check_started_spiral` (the skill's own check began the spiral), and
`changed_method`. The second applies only to `broken` rows, where the model solved the question
without a skill, and records whether the answer switched to a different method.

## How the labels were made

1. `python scripts/failure_modes.py batches OUT_DIR` wrote the wrong answers as 10 shuffled
   batches of 57, with opaque IDs and a separate key. Labellers did not see the model or the
   condition. Batches mix all models and conditions, so one labeller's habits do not fall on a
   single condition.
2. Ten Claude Sonnet 5.5 agents labelled one batch each from `codebook.md`, checking the
   mathematics themselves. A validator checked IDs, allowed values, and consistency, such as
   `ending` against the token-limit flag.
3. Checks afterwards: all 570 evidence quotes match their own answer, verbatim (543) or
   condensed (27). A manual audit of 9 sampled `misapplied` and skill-check-spiral labels found
   all of them defensible.

The weakest distinction is `followed` against `misapplied`, which labellers drew slightly
differently. Treat that split as approximate; their total (the skill was used) is reliable.

## Reproducing the tables

```bash
python scripts/failure_modes.py tables
python scripts/compare_conditions.py   # accuracy, paired McNemar tests, skill-choice rates
```

The follow-up conditions (plain prompt, placebo) and this analysis were chosen after seeing the
main results. They explain those results; they were not used to tune anything.
