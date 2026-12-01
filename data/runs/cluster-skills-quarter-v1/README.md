# Cluster skills 数据版本

| 版本 | 内容 | 主文件 |
| --- | --- | --- |
| v1 | 258条原始skill，21条沿用已有审核版本、237条来源题草稿 | [skills.jsonl](all-skill-drafts-v1/skills.jsonl) |
| v2 | 258条全量静态审核版本，88条修订、170条原样保留 | [skills.jsonl](all-skill-reviewed-v2/skills.jsonl) |
| v1不可覆盖快照 | 与v1主文件字节一致 | [original-v1/skills.jsonl](all-skill-reviewed-v2/original-v1/skills.jsonl) |
| v2修改明细 | 每条原文、新文及修改原因 | [review_records.jsonl](all-skill-reviewed-v2/review_records.jsonl) |
| v2可读对照 | 可展开查看逐条对比 | [review.html](all-skill-reviewed-v2/review.html) |
| v2检查 | 公式抽查、258条ID映射和原版完整性 | [formula_checks.json](all-skill-reviewed-v2/formula_checks.json) |

每条记录以 `group_id` 标识聚类，`side` 标识training/evaluation，`source_id`对应来源题，`skill`包含name、when_to_use、procedure、pitfall_check四部分。

早期独立解题与双审核记录保存在 `responses/`、`groups/`、`dual-review-v2/`、`opus-cluster-batch-v1/`。`grok47-pilot-v1/`为历史尝试。各版本的状态属于当时运行快照，当前全量产物以v1/v2主文件为准。

全量v1来源于Opus，新增草稿直接使用来源题及数据集参考解答。v2由Codex静态审核修订。已有双审核证据单独保留，v2未新增跨题模型运行。正式评估须绑定使用的skill版本与哈希，保留测试题只用于冻结后的评估。
