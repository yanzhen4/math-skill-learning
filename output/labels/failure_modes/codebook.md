# Failure-mode codebook

Each item is one wrong answer by a small language model to a short MATH problem. You get the
problem, the correct (gold) answer, the model's full answer (long answers have their middle
omitted), whether it ran out of its 2,048-token budget, and, when the prompt contained one, the
skill text the model was shown. Some items also show how the same model answered the same problem
correctly when no skill was shown.

Check the mathematics yourself. Do not trust the model's own claims that a step is correct.

Give every item these fields.

## `ending`: how the answer ended

| Label | Meaning |
| --- | --- |
| `finished` | It gave a final answer (did not run out of tokens). |
| `spiral` | It ran out of tokens while re-checking: it got a result, a check disagreed, and it kept recomputing without settling. |
| `loop` | It ran out of tokens repeating the same text over and over. |
| `runaway` | It ran out of tokens doing a needlessly long procedure (enumerating many cases, expanding huge numbers, step after step), with no check conflict. |

## `first_error`: the first wrong step

| Label | Meaning |
| --- | --- |
| `misread` | Got the given data or the question wrong: copied or counted the given numbers or letters wrong, misread an operation, invented or dropped a condition, or answered a different question than asked. |
| `method` | Used a wrong method, formula, fact, or convention, e.g. reading 4 in base 6 as 4·6, the wrong sign for a quadrant, sin 60° = 1/2, or the wrong formula. |
| `slip` | The method is right, but an arithmetic, algebra, simplification, or copying error in its own working comes first. |
| `form` | The value is right but the final answer is in the wrong form, or the answer is actually correct. |
| `none_found` | No wrong step: it simply ran out of tokens before finishing correct work. |

For answers that ran out of tokens, label the first wrong step that caused the trouble, such as a
slip that made a check disagree. Use `none_found` only if every step shown is correct.

## `skill_role`: how the shown skill was involved

Use `no_skill` when the prompt contained no skill. Otherwise:

| Label | Meaning |
| --- | --- |
| `ignored` | The answer does not use the skill's content (it may say the skill is irrelevant). |
| `followed` | It applies the skill correctly wherever it uses it; the first error has nothing to do with the skill. |
| `misapplied` | It tries to follow the skill but maps the problem onto it wrongly or carries out one of its steps wrongly, e.g. sets the common difference d = −1 for a list that rises by 5, rewrites C(1293,1) as C(1293,1292) when the skill says to replace k with min(k, n−k), or uses a sign that contradicts the skill's own sign rule. |
| `forced` | It applies the skill to a problem outside the skill's own "When to use" scope, e.g. a single-digit multiplication procedure for a multi-digit multiplier, or a square-root-equation procedure to simplify √(64³). |

## `skill_check_started_spiral`

`true` only if `ending` is `spiral` and the re-checking began with a check that the skill's
"Pitfalls and check" or procedure asked for. Otherwise `false`.

## `changed_method`

Only for items that include the same model's correct no-skill answer. `true` if the answer shown
uses a different method from the no-skill answer (for example, it follows the skill's procedure
instead of the direct calculation it used without the skill). `false` if the method is the same.
`null` for items without a no-skill answer.

## `evidence` and `why`

- `evidence`: a quote of at most 15 words from the model's answer at the first wrong step (or at
  the start of the spiral or loop).
- `why`: at most 25 words in your own words on what went wrong.

## Output

One JSON object per item, one per line, in the order given:

```json
{"id": "i0001", "ending": "finished", "first_error": "misread", "skill_role": "misapplied", "skill_check_started_spiral": false, "changed_method": true, "evidence": "Since the sequence is decreasing, d = -1", "why": "The list rises by 5, but the model set d = -1 when mapping it onto the skill's a + jd form."}
```
