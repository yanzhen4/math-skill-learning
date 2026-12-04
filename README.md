# Small LM Math Skills

在 266 道迁移题上比较 Qwen3.5-0.8B 基座、SFT、GRPO 和 OPD。三种训练方法各有三种 skill 设置，每种设置使用四种评测条件。

[**主表**](docs/main_table.md) · [逐题回答](output/transfer-266/) · [9 组实验复现](docs/TRAINING_RUNS.md)

| 目录 | 内容 |
| --- | --- |
| [`skill/`](skill/) | Skill 构造、审核脚本和 prompt |
| [`sft/`](sft/)、[`grpo/`](grpo/)、[`opd/`](opd/) | 各方法的训练、评测、配置和 prompt |
| [`common/`](common/) | 三种方法共用的推理、判分和文件工具 |
| [`data/`](data/) | 冻结的训练集、测试集、skill 库和构造输入 |
| [`output/`](output/transfer-266/) | 主表 40 组评测的逐题回答与索引 |
| [`docs/`](docs/) | 主表与实验复现索引 |
