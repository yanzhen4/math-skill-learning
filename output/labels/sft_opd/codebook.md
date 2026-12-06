# Failure-mode codebook

Each item is one WRONG answer by a small language model to a short MATH problem. You get the
problem, the correct (gold) answer, the model's full answer (long answers have their middle
omitted), whether it ran out of its token budget, and, when the prompt contained one, the skill
text the model was shown (`skill_shown` is null when there was none).

Check the mathematics yourself. Do not trust the model's own claims that a step is correct.

## `ending`: how the answer ended

| Label | Meaning |
| --- | --- |
| `finished` | It gave a final answer (did not run out of tokens). |
| `spiral` | It ran out of tokens while re-checking: it got a result, a check disagreed, and it kept recomputing without settling. |
| `loop` | It ran out of tokens repeating the same text or characters over and over. |
| `runaway` | It ran out of tokens doing a needlessly long procedure, with no check conflict. |

`ending` must be `finished` exactly when `ran_out_of_tokens` is false.

## `first_error`: the first wrong step

| Label | Meaning |
| --- | --- |
| `unworked` | It states a final answer with no calculation or reasoning that leads to it (for example only a boxed number, or a one-line claim). |
| `misread` | Got the given data or the question wrong: copied or counted the given numbers or letters wrong, misread an operation, invented or dropped a condition, or answered a different question than asked. |
| `method` | Used a wrong method, formula, fact, or convention, e.g. the wrong sign for a quadrant, sin 60° = 1/2, or the wrong formula. |
| `slip` | The method is right, but an arithmetic, algebra, simplification, or copying error in its own working comes first. |
| `form` | The value is right but the final answer is in the wrong form, or the answer is actually correct. |
| `none_found` | No wrong step: it ran out of tokens before finishing correct work. |

For answers that ran out of tokens, label the first wrong step that caused the trouble. Use
`none_found` only if every step shown is correct.

## `skill_role`: how the shown skill was involved

Use `no_skill` when `skill_shown` is null. Otherwise:

| Label | Meaning |
| --- | --- |
| `ignored` | The answer does not use the skill's content. |
| `followed` | It applies the skill correctly wherever it uses it; the first error has nothing to do with the skill. |
| `misapplied` | It tries to follow the skill but maps the problem onto it wrongly or carries out one of its steps wrongly. |
| `forced` | It applies the skill to a problem outside the skill's own "When to use" scope. |

## `evidence` and `why`

- `evidence`: a verbatim quote of at most 15 words copied exactly from the model's answer at the
  first wrong step (or at the start of the spiral or loop).
- `why`: at most 25 words in your own words on what went wrong.

## Output

One JSON object per item, one per line, in the order given, with exactly these keys:

```json
{"id": "s001", "ending": "finished", "first_error": "misread", "skill_role": "no_skill", "evidence": "The word has 4 letters", "why": "PROOF has five letters with O twice; the model dropped one O."}
```
