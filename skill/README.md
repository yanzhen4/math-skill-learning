# Skill construction pipeline

| Stage | Code |
| --- | --- |
| Cluster questions and allocate source/test groups | [cluster_math_methods.py](cluster_math_methods.py), [prepare_skill_transfer_split.py](prepare_skill_transfer_split.py) |
| Collect source rollouts and build the first skill bank | [collect_rollouts.py](collect_rollouts.py), [build_skill_bank.py](build_skill_bank.py), [skill_bank.py](skill_bank.py) |
| Solve source problems, audit reasoning, and distill skills | [build_cluster_skills_pilot.py](build_cluster_skills_pilot.py), [run_all_skill_drafts.py](run_all_skill_drafts.py), [run_cluster_skill_batches.py](run_cluster_skill_batches.py) |
| Review, revise, and check generated skills | [review_cluster_skills_pilot.py](review_cluster_skills_pilot.py), [revise_all_skill_drafts_v2.py](revise_all_skill_drafts_v2.py), [check_skill_revision_v2.py](check_skill_revision_v2.py) |
| Verify applicability and selection during evaluation | [evaluate_source_skills.py](evaluate_source_skills.py), [evaluate_skill_selection.py](evaluate_skill_selection.py), [evaluate_oracle_skills.py](evaluate_oracle_skills.py) |
| Inspect generation and review templates | [prompts/](prompts/) |

Run these tools from the repository root using their `skill.<module>` entry points. The versioned inputs are under [data/](../data/) and the frozen v1/v2 skill libraries with review records are under [output/runs/cluster-skills-quarter-v1/](../output/runs/cluster-skills-quarter-v1/).
