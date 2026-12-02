# Small LM Math Skills

研究如何让小语言模型正确选择、执行可迁移的数学 skill，并降低无关候选的干扰。训练方法包括 SFT 与 GRPO，主要模型为 Qwen3.5-0.8B。

| 内容 | 入口 |
| --- | --- |
| 实验计划与 baseline 对照表 | [plan.md](plan.md) |
| 已有数据、skill版本、代码入口与实验结果 | [docs/README.md](docs/README.md) |
| 生成与审核 prompt | [prompts/README.md](prompts/README.md) |
| 训练／评估题目与聚类 | [data/analysis/](data/analysis/) |
| Skill原稿和修订版 | [data/runs/cluster-skills-quarter-v1/README.md](data/runs/cluster-skills-quarter-v1/README.md) |
| AWS运行说明 | [scripts/aws/README.md](scripts/aws/README.md) |
| 迁移消融：较大模型与RL（Colab任务与结果） | [data/runs/ablations/README.md](data/runs/ablations/README.md) |
| 历史设置与结果文档 | [Google Doc快照](docs/archive/research-settings-results-google-doc.md) |
| 旧版Colab流程 | [历史README](docs/archive/legacy-repository-readme.md) |

当前保存219个训练聚类、39个评估聚类，以及258条skill的原版和静态修订版。代码位于 `src/`、`scripts/`、`experiments/`，配置位于 `configs/`，运行文本与指标位于 `data/runs/`。

模型权重、optimizer、账户凭据与本地会话文件保存在仓库之外。
