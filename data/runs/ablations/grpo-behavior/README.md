# What GRPO with skills changed

This folder compares the 0.8B model before and after GRPO training with skills, on the 266 test
questions. The goal is to explain why training with skills wins back the accuracy that skills
cost the untrained model.

## Terms used here

| Term | Meaning |
| --- | --- |
| Before training | Base Qwen3.5-0.8B. |
| After GRPO with skills | The same model after 60 GRPO steps in which every training question came with 4 skills (`rl-skill`). |
| Right skill | The prompt shows the one skill written for the question's topic. |
| Right skill + 3 others | The prompt shows that skill plus 3 skills from other topics, and the model must pick one. |
| GRPO with only the right skill | The same training as "after GRPO with skills", but every training prompt shows only the question's own skill (`rl-relevant`). See the section of that name below. |
| Gave an answer without solving | The answer names a skill, gives a one-line reason, and then states a final answer with no calculation in between. The label for this is `unworked`. |
| Actually solved it | The answer writes out the steps and calculations that lead to its final answer. |
| Misapplied the skill | The answer tries to follow the skill's steps but plugs in the wrong numbers or does a step wrong. |
| Ran out of space | The answer hit the 2,048-token limit before giving a final answer. |

Both skill conditions use the phase 2 prompt. It asks the model to name a skill, give a one-line
reason, and write a "concise, self-contained solution".

| Accuracy (%) | No skill | Right skill | Right skill + 3 others | All 39 |
| --- | ---: | ---: | ---: | ---: |
| Before training | 70.3 | 61.3 | 48.1 | 21.4 |
| After GRPO with skills | 71.1 | 68.4 | 71.8 | 55.3 |

## Findings

### 1. Before training, the model often gave an answer without solving; after GRPO it never does

The prompt asks for a "concise" solution, and the untrained model often takes that as permission
to skip the solution entirely. It names a skill, gives a reason, and writes down a number.

| Right skill + 3 others | Before | After GRPO |
| --- | ---: | ---: |
| Answers given without solving | 114 of 266 | 0 |
| Accuracy of those answers | 38% | – |
| Typical (median) answer length | 190 tokens | 372 tokens |
| Wrong answers where the first problem was answering without solving | 59 of 138 | 0 of 75 |

- GRPO fixed 85 questions in this condition. In 54 of them, the difference was that it actually
  solved the problem where the untrained model had answered without solving. In 14 it avoided an
  arithmetic mistake, and in 8 it read the question correctly.
- With all 39 skills, the untrained model answers without solving 183 times; after GRPO, never.
- The training curves show the change happening:
  - With skills, the average answer grows from 658 tokens (steps 1–10) to 998 (steps 51–60).
    Without skills it stays at about 1,150–1,400.
  - Training accuracy with skills rises from 26% to 43%, nearly catching the run without skills
    (36% to 46%).

### 2. It did not get better at using the skills

- It picks the right skill out of 4 about as often as before: 98% against 94%.
- When it is wrong, it misapplies the skill about as often as before. With the right skill
  alone, that is 53 of its 84 wrong answers, against 55 of 103 before training. With the right
  skill + 3 others, it is 41 of 75 against 48 of 138.
- With all 39 skills, it is right 55% of the time after picking a wrong skill and 56% after
  picking the right one. So what the skill says does not drive its answers. In case D below, it
  picks an unrelated skill and then solves the problem with a formula it already knows.
- Its remaining mistakes are the usual ones: a wrong formula or fact, an arithmetic mistake, or a
  misread question. Answering without solving is the only mistake that disappears.

### 3. Writing more has a cost

- GRPO broke 22 questions with the right skill + 3 others, and 27 with the right skill alone.
  - Most are arithmetic mistakes in the longer solutions: 10 and 18.
  - Some ran out of space: 3 and 6.
- Endless re-checking comes back with the longer answers. With the right skill alone, 13 of its
  wrong answers keep re-checking until they run out of space, against 2 before training. In 8 of
  the 13, the re-checking began with the skill's own check. This matches the failure found in
  `../failure-modes/`.

### 4. Without skills, nothing changed

With no skill, it scores 71.1% against 70.3% before training. It fixed 28 questions and broke 26,
which is within luck. Its mistakes are the same kinds as before.

### 5. It stopped following the parts of the format that the reward ignores

The reward only checks the final answer, so:

- It drops the "Reason:" line in 85 of 266 answers with the right skill + 3 others.
- It copies the skill card ("When to use", "Procedure") into 89 answers. Those are right 62% of
  the time, against 77% for the rest, so copying is not what helps.
- With the right skill alone, it writes "Selected skill: S#" in 119 answers, a habit from
  training. Before training it did this 4 times.

**In one sentence:** GRPO with skills taught the model to actually solve the problem instead of
taking the prompt's "be concise" as permission to skip the solution. That brings it back to its
own no-skill accuracy (71.8% against 71.1%), but it does not make the skills themselves help.

## Training with only the right skill (`rl-relevant`)

A third GRPO run is identical to `rl-skill` except that each training prompt shows only the
question's own skill, as S1, instead of that skill among 3 others. The run records confirm the
rest is unchanged:

- the same config file, packages, GPU and seed;
- the same question order: TRL's sampler order depends only on the seed and the number of
  questions, 558 in both runs;
- the same instructions, question text and skill text in all 558 training rows.

The adapter is `rl-relevant--final_adapter.tar` in the release.

| Accuracy (%) | No skill | Right skill | Right skill + 3 others | All 39 |
| --- | ---: | ---: | ---: | ---: |
| Before training | 70.3 | 61.3 | 48.1 | 21.4 |
| GRPO on plain questions | 71.8 | 56.8 | 46.2 | 21.1 |
| GRPO with the right skill + 3 others | 71.1 | 68.4 | 71.8 | 55.3 |
| GRPO with only the right skill | 65.8 | 63.2 | 60.2 | 37.2 |

Standard errors are about ± 3 points. Question by question, each cell counts the questions only
the right-skill-only run gets right / the questions only the other model gets right:

| Test prompt shows | Against before training | Against GRPO with the right skill + 3 others |
| --- | --- | --- |
| No skill | 24 / 36 (p = 0.16) | 25 / 39 (p = 0.10) |
| Right skill | 36 / 31 (p = 0.63) | 27 / 41 (p = 0.11) |
| Right skill + 3 others | 57 / 25 (p < 0.001) | 26 / 57 (p < 0.001) |
| All 39 | 60 / 18 (p < 0.001) | 23 / 71 (p < 0.001) |

### What it shows

1. **Training with only the right skill helps much less than training with the right skill + 3
   others.** It is lower in every condition, including the right-skill prompt it was trained on
   (63.2% against 68.4%; that gap alone is not conclusive). With no skill it is 4.5 points below
   the untrained model, also not conclusive.
2. **It still stops answering without solving.** It does so 0 times with the right skill, the
   right skill + 3 others, and all 39, against 15, 114 and 183 before training. That is the likely
   source of its gains of 12 points with the right skill + 3 others and 16 with all 39.
3. **Otherwise it keeps the untrained model's writing style.** It copies the prompt's "concise,
   self-contained solution" line and then writes a short numbered list.

   | Right skill in the prompt | Before training | Only the right skill | Right skill + 3 others |
   | --- | ---: | ---: | ---: |
   | Answers that copy the "concise" line | 211 | 233 | 45 |
   | Median answer length (tokens) | 252 | 258 | 326 |

   Its extra mistakes against the right skill + 3 others run are mostly misreadings in that
   rushed list:
   - It counts PROOF as 4 different letters and boxes 24 instead of 60.
   - It counts NINE as 3 different letters and boxes 6 instead of 12.
   - It boxes the minimum value of x² + 11x − 5 when the question asks for x.
4. **It did not have less to learn from.** 53% of its training questions had some right and
   some wrong tries, against 50% for the right skill + 3 others run. Its answers grew less during
   training: finished answers went from 356 to 463 tokens (steps 1–20 to 41–60), against 446 to
   598.

### Why it is not best on the prompt it trained on

Before training, the right-skill prompt is already 9 points worse than no skill (61.3% against
70.3%, p = 0.02). This run narrows the gap to 3 points (63.2% against 65.8%, p = 0.53), but 60
steps do not close it. The test questions and their skill cards are also new; only the layout
matches training.

### A possible explanation (not tested)

GRPO learns only from questions where some of the 4 tries are right and some are wrong.

- **With 4 skills in the prompt:** the untrained model skips the solution far more often, in 114
  of 266 test answers. Skipped answers are right 38% of the time, against 58% for answers that
  show their work. So training with 4 skills often rewards writing the solution out, and that
  carries over to every prompt.
- **With 1 skill:** it skips the solution in only 15 test answers, so there is little of that
  contrast to learn from.

Against this, training accuracy started the same in both runs: 26% and 24% over steps 1–10.
Training tries are not saved, so this cannot be checked from these runs. Sampling the untrained
model on training prompts in both formats would test it.

### Caveats for this comparison

- Each setting has one training run. Any GRPO run flips 60–70 test answers each way against the
  untrained model, so a gap of a few points between runs could partly be luck. The p-values only
  cover the choice of test questions, not the randomness of training.
- The `test_relevant_3` evaluation was interrupted once when its container restarted. It resumed
  with the same settings, checked against `settings.json`, so its folder has two run records.

## Case studies

Answers are abridged; `[…]` marks omitted text.

**A. Answering without solving, then solving (right skill + 3 others).** "What is the greatest common factor of 32 and
48?" Gold 16.

> **Before training:** Selected skill: S2. Reason: The problem asks for the greatest common factor […] which
> can be solved by prime factorization. \boxed{12}
>
> **After GRPO:** Selected skill: S2 […] 1. Prime factorize 32: 32 = 2^5. 2. Prime factorize 48:
> 48 = 2^4 × 3. 3. Identify the common prime factor: 2. 4. […] minimum exponent: 2^4.
> 5. […] 2^4 = 16. \boxed{16}

**B. Writing the plan but never doing the calculation (right skill + 3 others).** "Find the remainder when
6x⁴ − 14x³ − 4x² + 2x − 26 is divided by 2x − 6." Gold 52.

> **Before training:** […] 3. Calculate the value: P(3) = 6(3)^4 − 14(3)^3 − 4(3)^2 + 2(3) − 26.
> 4. Perform the arithmetic step-by-step to find the remainder. \boxed{1}
>
> **After GRPO:** […] P(3) = 6(81) − 14(27) − 4(9) + 6 − 26 = 486 − 378 − 36 + 6 − 26 […] = 52.
> \boxed{52}

**C. Reading the question correctly (right skill + 3 others).** "How many numbers are in the list 36, 37,
38, …, 92, 93?" Gold 58.

> **Before training:** The sequence is 36, 37, 38, …, 92. […] last term L = 92 […] \boxed{57}
>
> **After GRPO:** […] the last term L = 93 […] n = (93 − 36)/1 + 1 = 58. \boxed{58}

**D. Picking the wrong skill but solving anyway (all 39 skills).** "How many numbers are in the list
25, 26, 27, …, 99, 100?" Gold 76. The relevant skill is S36, counting the terms of an
arithmetic progression.

> **Before training:** Selected skill: S15 (units digit of powers). Reason: The problem asks for the units
> digit of powers of 25 […] \boxed{5}
>
> **After GRPO:** Selected skill: S1 (evaluate functions by substitution). […] 1. Identify the sequence
> as an arithmetic progression with first term a = 25 and common difference d = 1. […]
> n = (100 − 25)/1 + 1 = 76. \boxed{76}

**E. Writing more, then making a mistake (right skill; right before training, wrong after).** "Compute C(15, 3)."
Gold 455.

> **Before training:** […] 15 × 14 × 13 ÷ 3! = 15 × 14 × 13 ÷ 6 = 455. \boxed{455}
>
> **After GRPO:** […] C(15,3) = (15 × 14 × 13)/(6 × 12) […] = 455/24. Since 455 is not divisible by
> 24 […] [re-checks until it runs out of 2,048 tokens without a final answer]

## How the labels were made

1. `python scripts/grpo_behavior.py batches OUT_DIR` wrote two blinded sets with opaque IDs and
   separate keys:
   - 556 wrong answers, in 10 shuffled batches of 55–56, labelled with `codebook.md`. This
     extends the earlier failure-mode codebook with `unworked` (a boxed value the work never
     derives) and `wrong_skill`.
   - 180 answer pairs, in 3 batches of 60, labelled with `pair_codebook.md`. These are the
     questions where exactly one model is right in a skill condition, with the two answers in
     random order.
2. Thirteen Claude Sonnet agents labelled one batch each, without knowing the model or the
   condition. Each worked in its own folder and ran a validator. The validator checks IDs,
   allowed values, consistency (for example, `ending` against running out of tokens), and that
   `evidence` quotes the answer. All 556 quotes are verbatim.
3. **Agreement with the earlier round.** 182 of these answers (base model, no skill and relevant
   skill) were also labelled in `../failure-modes/` by different agents. The two rounds agree on
   `ending` for 98%, `first_error` for 85% (90% excluding answers now labelled `unworked`), and
   `skill_role` for 88%. On whether the skill was used at all (`followed` or `misapplied`), they
   agree for 94%.
4. A manual audit of 5 sampled labels (3 `unworked`, 2 skill-check spirals) found all of them
   correct.

### Caveats

- `followed` against `misapplied` is the weakest distinction, as before. Labellers split
  arithmetic slips made inside a skill's step differently. For answers that name a skill and box
  a number with no steps, some used `ignored` and others `followed`; `first_error = unworked`
  identifies those answers reliably.
- The automatic count of answers given without solving includes an answer when fewer than 40
  characters separate its reason paragraph from its final boxed answer. Answers that ran out of tokens
  are never counted.
- The grader has two quirks among the 180 pairs, one in each direction:
  - It accepted a base answer that boxed the unevaluated "C(13,4) + C(13,9)".
  - It rejected a base answer that boxed a congruence chain ending in the correct digit.
  The same grader scores every condition.
- These analyses were chosen after seeing the main results. They explain them; nothing was tuned
  on them.

## Files

| File | Contents |
| --- | --- |
| `codebook.md`, `pair_codebook.md` | Label definitions the labellers followed |
| `labels.jsonl` | One row per wrong answer: model, condition, question, and labels |
| `pair_labels.jsonl` | One row per answer pair: which model was right, and labels |
| `tables.md` | All counts behind this README |

## Figures

All figures are in `reports/figures/`, as PDF for the report and PNG for viewing. Suggested
captions:

- **`grpo_test_accuracy.pdf`.** "Accuracy on the 266 test questions before and after 60 steps
  of GRPO, by what the test prompt shows. The three GRPO runs differ only in their training
  prompts. Error bars are ± one standard error."
- **`grpo_training_curves.pdf`.** "Training curves of the three GRPO runs. At each of the 60
  steps, every run sees the same 8 questions and tries each one 4 times. Dots are single steps;
  lines are 9-step moving averages. (d) counts questions with some right and some wrong tries,
  the only questions GRPO can learn from. Training accuracy comes from randomly sampled tries
  (temperature 1.0), so it is lower than test accuracy, which uses the most likely answer."
- **`grpo_behavior.pdf`.** "How GRPO with skills changed the 0.8B model's answers on the 266 test
  questions. (a) Before training, the model often gave an answer without solving: it named a
  skill, gave a one-line reason, and wrote down a number. After GRPO, it always writes out a
  solution. (b) The first mistake in each wrong answer, labelled by AI
  labellers and spot-checked by hand.
  Answering without solving is the only mistake that disappears."

```bash
python scripts/grpo_behavior.py tables
python scripts/compare_grpo_runs.py
uv run --frozen --with matplotlib python scripts/plot_grpo_accuracy.py
uv run --frozen --with matplotlib python scripts/plot_grpo_curves.py
uv run --frozen --with matplotlib python scripts/plot_grpo_behavior.py
```
