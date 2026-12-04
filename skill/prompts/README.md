# Prompt 索引

[cluster_skill_prompts.json](cluster_skill_prompts.json)从脚本常量逐字提取，记录来源、行号与SHA256。修改执行prompt时以脚本为准，并同步更新此快照。

| 常量 | 用途 |
| --- | --- |
| SOLVE | 只给题目的独立解题 |
| AUDIT | 参考答案对照与推导审核 |
| DISTILL | 从来源题和解答提炼四部分skill |
| SKILL_AUDIT / STATIC | 静态数学、条件、步骤与泄露审核 |
| TRANSFER_AUDIT / TRANSFER | 跨题适用性、选择、执行与答案分别审核 |
| REWRITE | 汇总静态及跨题反馈重写 |
| PROMPT | 全量来源题草稿生成使用的附加要求 |

批量请求的JSON封装、格式校验、重试和最终prompt拼接见 `skill/run_cluster_skill_batches.py` 与 `skill/run_all_skill_drafts.py`。解题及训练使用的其他模板见 [grpo/prompts/math.py](../../grpo/prompts/math.py) 和相应实验入口。

每轮skill审核同时考虑静态检查与跨题开发验证，重写最多两轮。全量v1的237条新增草稿采用来源题＋参考解直接提炼；v2记录本地静态修订，保留已有跨题审核来源。

来源题提炼、rollout 提示和 teacher 指令分别见 [oracle.py](oracle.py)、[rollout.py](rollout.py) 与 [teacher.py](teacher.py)。
