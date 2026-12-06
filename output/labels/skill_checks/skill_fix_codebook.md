# Codebook: would the skill have fixed this error?

Each item is a math question that a small model (Qwen3.5-0.8B) answered WRONG without being shown
any skill. An earlier labeller found that its first wrong step used a wrong method: a wrong
formula, fact, or convention. The quote and note of that step are given.

The item also shows the "skill card" written for the question's topic: a short procedure for this
type of problem. Decide whether the skill card contains what the model needed to avoid this
specific error.

Check the mathematics yourself: solve the question, confirm the reference answer, and find where
the model went wrong. The earlier note can be wrong; trust your own reading of the answer.

## Field `fixes` (one value)

- `yes`: following the skill card's procedure as written avoids this error, and with correct
  arithmetic leads to the reference answer.
- `partly`: the skill card addresses this error, but following it alone would not reach the
  reference answer (another necessary step or fact is missing, or the card is ambiguous for this
  question).
- `no`: the skill card does not address this error (the mistake is in a part of the solution the
  card does not cover).
- `skill_wrong`: following the skill card as written gives a wrong answer for this question (the
  card is incorrect or does not apply to it).

## Other fields

- `skill_step`: a verbatim quote from the skill card (copy it exactly) of the step that addresses
  the error. Use "" when `fixes` is `no`.
- `why`: one plain sentence explaining the decision.

## Output

One JSON object per line, in the same order as the input, with exactly these keys:
`{"id": "...", "fixes": "...", "skill_step": "...", "why": "..."}`
