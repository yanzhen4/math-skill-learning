# Skill construction

The scripts use the curated groups and source IDs in [`data/skills/`](../data/skills/). The frozen [v2 library](../data/skills/v2.jsonl) contains 219 training-side and 39 evaluation-side skills. The [v1 draft snapshot](../data/skills/drafts-v1.jsonl) and [v2 review records](../data/skills/review-v2.jsonl) preserve the input and exact edits used to create v2.

| Step | Script |
| --- | --- |
| Select pilot groups and distill from their source questions | [`build_cluster_skills_pilot.py`](build_cluster_skills_pilot.py) |
| Audit the pilot and process more groups | [`review_cluster_skills_pilot.py`](review_cluster_skills_pilot.py), [`run_cluster_skill_batches.py`](run_cluster_skill_batches.py) |
| Generate the full source-only draft pool | [`run_all_skill_drafts.py`](run_all_skill_drafts.py) |
| Replay the v2 edits from the frozen draft | [`revise_all_skill_drafts_v2.py`](revise_all_skill_drafts_v2.py) |
| Check formulas and verify the published v2 records | [`check_skill_revision_v2.py`](check_skill_revision_v2.py) |

Run from the repository root. The first command builds the pilot manifest from frozen data. Live generation uses the authenticated Cursor CLI at `~/.local/bin/agent`. Revision and formula checks write into `output/skill/`. The revision records the execution date, so reruns reproduce the skill text and source mapping with a new timestamp.

```bash
python -m skill.build_cluster_skills_pilot --prepare-only
python -m skill.revise_all_skill_drafts_v2
python -m skill.check_skill_revision_v2
```

[Construction and review prompts](prompts/)

[cluster_math_methods.py](cluster_math_methods.py) regenerates the upstream clustering candidates from the original Hugging Face MATH Arrow cache. The scripts above start from the frozen curated groups and assignments.
