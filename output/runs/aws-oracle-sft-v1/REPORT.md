# AWS L4 Oracle 技能诊断

在 (50) 道题上，固定 Base 答对 15 题，首个 SFT（学习率 `1e-5`）答对 14 题。首个 SFT 更常选到适用技能（49 对 46），但完整正确执行的题数更少（7 对 12）。后两个独立训练的最终成绩分别为 16/50 和 15/50。

| 运行 | 第 0 步 | 第 30 步 | 第 60 步 | 记录耗时 | W&B |
|---|---:|---:|---:|---|---|
| AWS Base | 15/50 | — | — | 约 6 分 48 秒（评估阶段） | [Base](https://forge.coreweave.com/wandb/prsim/cs230-self-derived-skills/runs/oracle-eval50-v2-aws_base) |
| AWS SFT `1e-5`（同步的检查点） | — | — | 14/50 | 约 10 分 46 秒（AWS 评估阶段） | [SFT 评估](https://forge.coreweave.com/wandb/prsim/cs230-self-derived-skills/runs/oracle-eval50-v2-aws_sft_lr1e-5_step60) |
| AWS SFT `5e-5` | 15/50 | 14/50 | 16/50 | 33 分 59 秒（Trainer） | [SFT 5e-5](https://forge.coreweave.com/wandb/prsim/cs230-self-derived-skills/runs/sft-lf-sonnet480-lr5e-5-60steps-seed230) |
| AWS SFT `1e-4` | 15/50 | 16/50 | 15/50 | 19 分 47 秒（Trainer） | [SFT 1e-4](https://forge.coreweave.com/wandb/prsim/cs230-self-derived-skills/runs/sft-lf-sonnet480-lr1e-4-60steps-seed230) |

独立训练从同一 Base 初始化，均实际完成 60 步。Trainer 耗时采用保存的 `train_runtime`，包含训练过程中的回调开销。Base 和首个 SFT 的评估耗时由阶段日志文件的创建与最后写入时间估算。排除反余切分支约定题后，表中每个分数的分子相同，分母为 49。

## Base 与首个 SFT 的逐题复核

| 范围 | Base 答对 | SFT 答对 | 错→对 | 对→错 | 两者都对 | 两者都错 |
|---|---:|---:|---:|---:|---:|---:|
| 全部 50 题 | 15 | 14 | 5 | 6 | 9 | 30 |
| 排除 `997fde6876681f18` 后的 49 题 | 15 | 14 | 5 | 6 | 9 | 29 |

| 逐题指标 | Base（50 / 49 题） | SFT（50 / 49 题） |
|---|---:|---:|
| 选中指定 Oracle ID | 44 / 44 | 46 / 45 |
| 选中适用技能（含可用的其他候选） | 46 / 46 | 49 / 48 |
| 完整、正确执行所选技能 | 12 / 12 | 7 / 7 |
| 有选择标题、理由及结尾答案框 | 45 / 44 | 44 / 43 |
| 生成被截断 | 4 / 4 | 6 / 6 |

| 答案翻转 | 题目及复核原因 |
|---|---|
| 错→对（5） | `3447eebbdcaa37f9` 用组合数得到 6。 `324f53c548e3de45` 答 1/2，但平分线及面积推导有误。 `60898239786b8343` 答 145°，但误用 540° 并无依据地减去 180°。 `8d5123e585877d54` 算出 45/9=5，附带错误等式。 `9c621effde8b49ca` 修正正弦差的顺序得到 0.09，附带无效验算。 |
| 对→错（6） | `f3816a019c5c207c` 漏掉负有理根并误列分子候选。 `5932169135a7e725` 把两个奇数误判为模 2 不相容，越界枚举直至截断。 `4ad5306cd6ea3bad` 选错十进制位数且未求数字和。 `d1e39ceb48a9c9f1` 把超出上界的 3125 计入。 `24cffc732716cb8f` 错把带分数转成 33/8。 `ee7c7225248fbed1` 颠倒单位换算因子。 |

100 条回答的逐题证据见 `paired_review.jsonl`。分支约定题按参考约定计分，两条回答均有数学错误。首个 SFT 正确得到 (2x/(1+x^2))，交叉相乘时漏掉因子 2。

## 检查点与范围

| 学习率 | 最终检查点 | 启用和禁用 LoRA 的最大 logits 差 |
|---|---|---:|
| `1e-5` | `/opt/cs230/checkpoints/sft-lf-sonnet480-lr1e-5-60steps-seed230/final_adapter` | 1.02734375 |
| `5e-5` | `/opt/cs230/checkpoints/sft-lf-sonnet480-lr5e-5-60steps-seed230/final_adapter` | 2.0625 |
| `1e-4` | `/opt/cs230/checkpoints/sft-lf-sonnet480-lr1e-4-60steps-seed230/final_adapter` | 2.67578125 |

三个适配器各有 372 个张量精确匹配，全部保存值均加载，启用和禁用时的 logits 均有限。首个检查点的权重 SHA256 与同步记录一致。后两个运行的检查点设置、`sft_complete.json`、第 60 步状态和各 50 条评估记录均已核验。

- Base 为 `Qwen/Qwen3.5-0.8B`，固定 revision `2fc06364715b967f1860aea9cf38778875588b17`。评估采用 L4 BF16、贪心解码、最多 2048 新 token、批量 4。训练使用同一份冻结的 475 条数据与种子 230。两次新训练的第 0 步输出逐条一致。
- Oracle 题目包含 34 条原始技能和 16 条经复核修订的技能。每题混排 1 个对应技能和 3 个干扰项，标签未送入模型。此结果的适用范围是给定候选技能的 oracle 诊断。test450 未在本套件中评估，训练数据仍待独立人工推理审计。
- Colab oracle v1 对比因 CausalLM 与 ConditionalGeneration 加载路径不一致而作废。表中采用 AWS 修正后的 `AutoModelForImageTextToText` 加载结果。
- 首次 AWS 训练启动时，同步目录缺少 Git 元数据，运行记录写入失败。修复后从第 0 步恢复，详情见 `recovery_log.jsonl`。
