# Small LM Math Skills

研究如何让小语言模型正确选择、执行可迁移的数学 skill，并降低无关候选的干扰。训练方法包括 SFT、GRPO 与 OPD，主要模型为 Qwen3.5-0.8B。

| 内容 | 入口 |
| --- | --- |
| 实验计划与 baseline 对照表 | [plan.md](docs/plan.md) |
| 接手指引 | [docs/codex.md](docs/codex.md) |
| 已有数据、skill版本、代码入口与实验结果 | [docs/README.md](docs/README.md) |
| Prompt 模板 | [GRPO](grpo/prompts/) · [SFT](sft/prompts/) · [OPD](opd/prompts/) · [Skill 构造](skill/prompts/) |
| 完整训练／测试数据 | [data/README.md](data/README.md) |
| Skill 构造 | [skill/README.md](skill/README.md) |
| 报告和 notebooks | [docs/reports/](docs/reports/) · [docs/notebooks/](docs/notebooks/) |
| Skill原稿和修订版 | [output/runs/cluster-skills-quarter-v1/README.md](output/runs/cluster-skills-quarter-v1/README.md) |
| AWS运行说明 | [scripts/aws/README.md](scripts/aws/README.md) |
| 迁移消融：较大模型与RL（Modal任务与结果） | [output/runs/ablations/README.md](output/runs/ablations/README.md) |
| 历史设置与结果文档 | [Google Doc快照](docs/archive/research-settings-results-google-doc.md) |
| 旧版Colab流程 | [历史README](docs/archive/legacy-repository-readme.md) |

当前保存219个训练聚类、39个评估聚类，以及258条skill的原版和静态修订版。Prompt 模板和构造代码放在各方法的 `prompts/` 下，逐题填好的冻结输入随训练和测试数据保存在 `data/`。目录按训练方法组织。[9 组训练复现索引](docs/TRAINING_RUNS.md)列出每组入口。

| 目录 | 内容 |
| --- | --- |
| [`grpo/`](grpo/) | TRL 训练、奖励与采样、GRPO 配置、Modal 任务与分析脚本 |
| [`sft/`](sft/) | LoRA SFT 训练和截断补测 |
| [`opd/`](opd/) | OPD 下载、安装、训练和评测 |
| [`common/`](common/) | 三种方法都用到的推理、答案判分、文件读写和项目路径 |
| [`data/`](data/) | `training/` 和 `testing/` 下的冻结输入、题目划分与来源 |
| [`skill/`](skill/) | 聚类、skill 提炼、审核、改写和 prompt 模板 |
| [`docs/`](docs/) | 使用说明、报告和 notebooks |
| [`output/`](output/) | 逐题回答、训练记录、评测指标、生成的图表及新任务的默认输出 |
| [`src/`](src/) | 早期实验与技能生成流程保留的工具接口 |

本地模型权重和续训状态可放在 `output/` 下的运行目录，Git 会忽略这些文件。凭据与私有会话文件保留在本地。
