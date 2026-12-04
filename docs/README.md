# 当前材料与已有结果

截至 2026-12-01。实验设计见 [plan.md](plan.md)，该文件保存最新 Google Doc 的计划原文。

## 文档入口

- [训练复现](TRAINING_RUNS.md) 和 [266 题主表](TRANSFER_266_RESULTS.md)
- [交接指南](codex.md)
- [项目报告](reports/) 和 [Colab notebooks](notebooks/)
- [数据索引](../data/README.md) 和 [skill 构造代码](../skill/README.md)

## 数据与 skill

| 材料 | 数量 | 位置 |
| --- | ---: | --- |
| 训练侧聚类与题目 | 219 组、778 题 | [聚类审核](../data/analysis/training-cluster-quality-v1/full-review/)中的 recommended 与 reserve 文件 |
| 训练侧来源／应用题 | 219／559 | 每组第一条为来源题，其余用于应用 |
| 评估侧来源／测试题 | 39／266 | [固定划分](../data/analysis/skill-transfer-315-v3-one-source/) |
| 全量 skill 原稿 | 258 条 | [v1](../output/runs/cluster-skills-quarter-v1/all-skill-drafts-v1/skills.jsonl) |
| 全量 skill 静态修订稿 | 258 条 | [v2](../output/runs/cluster-skills-quarter-v1/all-skill-reviewed-v2/skills.jsonl) |
| 静态审核修改 | 88 条修订，170 条保留 | [逐条原文、修订文及原因](../output/runs/cluster-skills-quarter-v1/all-skill-reviewed-v2/review_records.jsonl) |
| SFT 多候选轨迹样例 | 10 题预览版本 | [v1](../output/runs/sft-multiskill-preview-10-v1/)／[v2](../output/runs/sft-multiskill-preview-10-v2/) |

219 个训练子组由 148 个推荐组（636题）与71个两题备用子组（142题）组成。

原稿包含21条此前已审核的skill和237条新草稿。为赶全量生成时限，新草稿使用来源题及数据集参考解答直接提炼。v2由Codex逐条静态检查全部258条并修订，另有21项公式及文件一致性检查。静态修订与实际跨题模型验证的记录分别保留。

当前评估划分为39道skill来源题＋266道正式测试题，共305题，覆盖39个聚类。

## 266 题迁移实验

[Base、SFT、GRPO 与 OPD 结果总表](TRANSFER_266_RESULTS.md)。

## 已完成的早期实验

以下为此前475条冻结训练数据、oracle eval50设置的结果，与新的聚类迁移实验分别记录。

| 模型 | 新skill eval50准确率 |
| --- | ---: |
| Base Qwen3.5-0.8B | 30%（15/50） |
| SFT lr=1e-5，60 steps | 28%（14/50） |
| SFT lr=5e-5，60 steps | 32%（16/50） |
| SFT lr=1e-4，60 steps | 30%（15/50） |

采用1条对应skill＋3条干扰，greedy、2048输出token、batch 4、L4 BF16。完整指标、LoRA真实加载校验和逐题分析见 [AWS报告](../output/runs/aws-oracle-sft-v1/REPORT.md)。LoRA校验包括372个张量匹配和启用／禁用后的logits差异。

| GRPO阶段 | 答案准确率 | 选择指定skill | 截断率 |
| --- | ---: | ---: | ---: |
| Base | 30%（15/50） | 88% | 8% |
| Base→GRPO step30 | 34%（17/50） | 70% | 18% |
| Base→GRPO step60 | 32%（16/50） | 68% | 18% |
| SFT→GRPO训练前 | 32%（16/50） | 92% | 14% |

GRPO表按 [已有Google Doc快照第4节](archive/research-settings-results-google-doc.md)保存。该快照同时包含早期31题先导实验、旧50题评估和旧版研究安排。快照中“Sonnet、两个无关skill”的描述保留原文；对应实际oracle50生成与配置为Opus、3条干扰，以运行文件为准。

## 代码入口

| 工作 | 文件 |
| --- | --- |
| 题目聚类与划分 | `skill/cluster_math_methods.py`、`skill/prepare_skill_transfer_split.py` |
| 独立解题、答案审核与skill提炼 | `skill/build_cluster_skills_pilot.py` |
| 静态审核＋跨题验证＋最多两轮重写 | `skill/review_cluster_skills_pilot.py` |
| 按聚类批处理、格式修复与重试 | `skill/run_cluster_skill_batches.py` |
| 全量来源题草稿生成 | `skill/run_all_skill_drafts.py` |
| v2静态修订与公式检查 | `skill/revise_all_skill_drafts_v2.py`、`skill/check_skill_revision_v2.py` |
| SFT轨迹预览 | `scripts/build_sft_preview.py` |
| AWS运行入口与设置 | [AWS README](../scripts/aws/README.md)、`scripts/aws/` |

## 文档快照

- [plan.md](plan.md)：最新数据划分、baseline空表及skill构造计划。
- [早期Google Doc](archive/research-settings-results-google-doc.md)：旧设置、结果和历史计划原文。
- [旧仓库README](archive/legacy-repository-readme.md)：早期Colab CLI流程与使用说明。

模型权重与optimizer文件保存在Drive／AWS EBS。GitHub保存代码、prompt、题目、生成文本、审核记录与实验指标。
