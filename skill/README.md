# Skill construction

These scripts made the skill library in [`data/skills/`](../data/skills/). The final library,
[`v2.jsonl`](../data/skills/v2.jsonl), has one skill for each of the 219 training groups and the
39 test groups. Each skill has a name, when to use it, a numbered procedure, and a pitfall to
check.

## How the library was made

1. **Group problems.** [`cluster_math_methods.py`](cluster_math_methods.py) finds groups of
   similar MATH problems within each subject, by the TF-IDF similarity of their statements and
   solutions. It reads the Hugging Face MATH cache and writes candidate groups to
   `output/skill/clustering/`.
2. **Review the groups by hand.** We kept groups whose problems share a method, and recorded
   them in [`training-groups/`](../data/skills/training-groups/),
   [`cluster_split.json`](../data/skills/cluster_split.json) (the 39 test groups and their 266 test
   problems), and [`assignments.jsonl`](../data/skills/assignments.jsonl). No script does this
   step.
3. **Pilot.** [`build_cluster_skills_pilot.py`](build_cluster_skills_pilot.py) wrote skills for
   65 groups: it solved each group's source problem, checked the solution, wrote a skill, and
   tested the skill on other problems in the group.
   [`review_cluster_skills_pilot.py`](review_cluster_skills_pilot.py) then ran a two-reviewer
   check with up to two rewrites, using the review notes in
   [`pilot-review.json`](../data/skills/pilot-review.json), and
   [`run_cluster_skill_batches.py`](run_cluster_skill_batches.py) processed more groups in
   batches.
4. **Draft every skill (v1).** [`run_all_skill_drafts.py`](run_all_skill_drafts.py) wrote 237
   skills from each group's source problem and reference solution, and kept 21 skills from the
   pilot. The result is [`drafts-v1.jsonl`](../data/skills/drafts-v1.jsonl).
5. **Revise (v2).** [`revise_all_skill_drafts_v2.py`](revise_all_skill_drafts_v2.py) applies 88
   reviewed edits to v1. It writes `v2.jsonl` and the edit records in
   [`review-v2.jsonl`](../data/skills/review-v2.jsonl).
6. **Check.** [`check_skill_revision_v2.py`](check_skill_revision_v2.py) spot-checks formulas in
   the skills and checks that the v1, v2, and review records agree.

Steps 3 and 4 called a language model through the Cursor command-line tool on one author's
account. Their response caches aren't in the repository, so you can't rerun them. They stay
as the record of how the drafts were made. Steps 5 and 6 run offline from the repository root:

```bash
uv run python -m skill.revise_all_skill_drafts_v2   # writes output/skill/all-skill-reviewed-v2/
uv run python -m skill.check_skill_revision_v2
```

The revision reproduces the skills and edit reasons in `data/skills/`; only the recorded date
changes. The 266 test prompts in
[`data/testing/transfer-266/`](../data/testing/transfer-266/) were rendered from `v2.jsonl`
outside this repository.

## Model prompts

The prompts sent to the model are the constants in [`prompts/cluster.py`](prompts/cluster.py),
written in Chinese:

| Constant | What it asks the model to do |
| --- | --- |
| `SOLVE` | Solve a problem from its statement only |
| `AUDIT` | Check a solution's derivation against the reference answer |
| `DISTILL` | Turn a source problem and its solution into a four-part skill |
| `SKILL_AUDIT`, `STATIC` | Check a skill's mathematics, conditions, and steps, and that it doesn't leak the source answer |
| `TRANSFER_AUDIT`, `TRANSFER` | Check how the skill is chosen, applied, and answered on other problems in its group |
| `REWRITE` | Rewrite a skill from those checks |
| `PROMPT` | Extra requirements for drafting a skill from each group's source problem |

The edit reasons in `review-v2.jsonl` and the notes in `pilot-review.json` are also in Chinese.
