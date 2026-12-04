> Google Doc snapshot, retrieved 2026-12-01 UTC. [Source](https://docs.google.com/document/d/1jl6qcIzEeVkCgiql77rUOlOkYWKmVQ585HpcGGIFK4s/edit). Headings and tables converted to Markdown. Current local evaluation split: 39 source questions + 266 test questions.

# Skill迁移：数据划分与实验计划

## 1. 研究目标

检验SFT／RL能否让Qwen3.5-0.8B更准确地选择和执行数学skill，并降低无关候选造成的干扰。较大模型用于验证skill的跨题有效性。

## 2. 数据划分

每个聚类取1道题生成skill，其余题用于应用或测试。训练与评估分别生成skill

| 部分 | 聚类数 | Skill来源题 | 应用／测试题 | 总题数 |
| --- | --- | --- | --- | --- |
| SFT／RL训练侧 | 219个聚类 | 219 | 559 | 778 |
| Inference评估侧 | 39个聚类 | 39 | 266 | 305 |

训练侧由189个原聚类整理为219个子组；共享同一解题方法的子组可进一步合并。训练与评估题目互不重叠。

3. Skill与训练数据构建

根据来源题提炼并审核skill，再用同聚类其他题验证。训练侧验证结果用于修订skill和构建SFT／RL轨迹；评估侧skill冻结后运行266道测试题。

## 4. Baseline与训练对照

2048 token上限

| 模型 | 无skill | 直接提供适用skill | 适用skill＋3条干扰 | 全部39个skill |
| --- | --- | --- | --- | --- |
| Base 0.8B |  |  |  |  |
| 较大模型 |  |  |  |  |
| SFT 0.8B |  |  |  |  |
| RL 0.8B |  |  |  |  |
| SFT→RL 0.8B |  |  |  |  |

## 5. Skill构造

每题独立调用Opus解题；skill提炼只读取每个聚类的来源题及审核通过的解答。Skill统一包含：名称、适用条件、执行步骤、易错点／验算。

| 阶段 | 执行方式 |
| --- | --- |
| 独立解题 | Opus只看题目，输出核心方法、完整推导、结果核验与最终答案。 |
| 答案对照 | 提取最终答案，与ground truth做数学等价比较 |
| 推导审核 | 发现错误后修复并重新核验。答案与推导均通过后进入提炼。 |
| 提炼与审核skill | 从来源题及正确解答提炼四部分skill；检查条件充分、步骤完整、跨题适用，并删除原题数值与答案。 |
| 跨题验证 | 新会话只接收同聚类其他题与skill，并使用skill 解题 检查我们是否拿到了正确答案并使用了skill |
| 修订与冻结 | 训练侧用559道应用题验证并修订；评估侧39个skill冻结后在266题上测试，修订版另记实验版本。 |
