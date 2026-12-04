# Codebook: does a correct answer already use the skill's procedure?

Each item is a math question that a model (Qwen3.5-2B) answered CORRECTLY without being shown any
skill. The item also shows the "skill card" written for the question's topic: a short procedure
for this type of problem. Decide whether the model's own solution already uses that procedure.

## Field `method` (one value)

- `skill`: the solution uses the skill card's core procedure: the same key formula or the same
  essential steps, even if worded differently, in a different order, or with extra checks.
- `other`: the solution reaches the answer by a substantially different valid method (for
  example, listing all cases instead of using the card's formula, or a different theorem).
- `unclear`: the solution is too short, garbled, or unusual to tell.

For very simple questions the card's procedure may simply be the standard way to solve them; a
solution that follows it is still `skill`.

## Other fields

- `evidence`: a short verbatim quote from the MODEL ANSWER (copy it exactly, at most about 200
  characters) showing the key step that decides the label.
- `why`: one plain sentence explaining the decision.

## Output

One JSON object per line, in the same order as the input, with exactly these keys:
`{"id": "...", "method": "...", "evidence": "...", "why": "..."}`
