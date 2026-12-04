# Answer-pair codebook

Each item is one short MATH problem answered twice by two versions of a small language model
given the same prompt. One answer is correct and one is wrong. You get:

- the problem and the correct (gold) answer;
- every candidate skill shown in the prompt (`skills_shown`, as S1, S2, ...) and which one is
  relevant to the problem (`relevant_skill`);
- `answer_A` and `answer_B`, each with its final boxed answer and whether it ran out of its
  2,048-token budget (long answers have their middle omitted);
- `correct_answer`: which of the two is correct, `"A"` or `"B"`.

You are not told which model wrote which answer, and the order is random. Check the mathematics
yourself.

Give every item these fields.

## `decisive_difference`: why the correct answer succeeded where the wrong one failed

Pick the single difference that best explains the outcome.

| Label | Meaning |
| --- | --- |
| `did_the_work` | The wrong answer boxes a value its work never derives (it lists steps or a formula without carrying them out, or jumps to a number); the correct answer actually carries out the computation. |
| `read_correctly` | The wrong answer misreads the given data or the question; the correct one reads it correctly. |
| `avoided_slip` | Both use essentially the same method, but the wrong answer makes an arithmetic, algebra, or copying slip. |
| `better_method` | The two use different methods, and the wrong answer's method, formula, or fact is wrong or does not fit. |
| `skill_use` | The correct answer applies the relevant skill correctly, while the wrong one misapplies it, applies it out of scope, or uses a different candidate skill. |
| `finished` | The wrong answer runs out of tokens (re-checking, looping, or a long procedure) while the correct one finishes. |
| `other` | None of the above; explain in `why`. |

## `correct_answer_skill_use`: how the correct answer uses the relevant skill

| Label | Meaning |
| --- | --- |
| `followed` | It works through the relevant skill's procedure. |
| `partial` | It uses the skill's key idea or formula but not its procedure step by step. |
| `ignored` | It solves the problem its own way without using the skill's content, even if it names the skill. |
| `other_skill` | It uses a different candidate skill. |

## `why`

At most 30 words in your own words on the decisive difference, naming the step where the wrong
answer goes astray.

## Output

One JSON object per item, one per line, in the order given:

```json
{"id": "p0001", "decisive_difference": "did_the_work", "correct_answer_skill_use": "followed", "why": "B only lists 'substitute x = 3' and boxes 1; A evaluates P(3) = 486 − 378 − 36 + 6 − 26 = 52."}
```
