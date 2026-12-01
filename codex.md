# Small LM Math Skills · Codex 接手指南

最后核对于 2026-12-01（America/Los_Angeles）。仓库为 [yanzhen4/small-lm-math-skills](https://github.com/yanzhen4/small-lm-math-skills)，默认分支 `main`。

本项目研究 Qwen3.5-0.8B 能否通过 SFT 和 GRPO 学会在多候选中选择、执行可迁移的数学 skill，以及怎样构造这些 skill。[plan.md](plan.md) 保存 Google Doc 的实验计划，[docs/README.md](docs/README.md) 索引已有数据和结果。

## 1. 新会话从哪里接手

1. 打开本地仓库 `/Users/yanzhenshen/Desktop/CS230/final_project/self-derived-skills`，检查 `git status --short`、`git log -5 --oneline` 和当前用户指令。
2. 从 [文件地图](#2-数据-prompt-和代码) 确认任务使用哪一版 skill、哪份题目清单和哪个 checkpoint。先确认同类任务是否已经完成或正在运行。
3. 如需 AWS，按 [AWS 操作](#4-aws-操作) 先查实例、tmux、GPU、状态文件和关机定时器。启动或恢复任务前核对本次授权的范围。

旧 AWS SFT 和 GRPO 两套实验的远端状态均为 `complete`，本次核对时 GPU 空闲。新聚类项目已保留两版 skill 与少量 SFT 轨迹预览。接手时先确认用户希望继续审核、扩展轨迹，还是运行迁移基线，然后锁定该任务的 prompt、题目清单和模型版本。

## 2. 数据、prompt 和代码

以下路径相对于仓库根目录。

| 材料 | 入口与用途 |
| --- | --- |
| 训练侧 219 组、778 题 | [审核目录](data/analysis/training-cluster-quality-v1/full-review/) 的 `recommended_groups.jsonl`（148 组、636 题）和 `reserve_groups.jsonl`（71 组、142 题）。来源／应用题为 219／559。 |
| 迁移评估侧 39 组、315 题 | [固定划分](data/analysis/skill-transfer-315-v3-one-source/)，每组一题作为 skill 来源，共 39 题，其余 276 题为迁移候选。 |
| 迁移主对照与开发题边界 | 主对照的用户要求是每组一题，共 39 题。运行前确认具体题 ID 清单。276 题候选池内已有 10 题用于开发审核，具体 ID 见 [双审核配置](data/runs/cluster-skills-quarter-v1/dual-review-v2/config.json)。 |
| 全量 258 条 skill | [v1 原稿](data/runs/cluster-skills-quarter-v1/all-skill-drafts-v1/skills.jsonl)、[v2 静态修订](data/runs/cluster-skills-quarter-v1/all-skill-reviewed-v2/skills.jsonl)、[逐条修订记录](data/runs/cluster-skills-quarter-v1/all-skill-reviewed-v2/review_records.jsonl)。v2 修订 88 条、保留 170 条。跨题验证以对应的运行记录为准。 |
| 新 SFT 轨迹预览 | [v1](data/runs/sft-multiskill-preview-10-v1/) 和 [v2](data/runs/sft-multiskill-preview-10-v2/)，各有训练文本、输入、审核和可读预览。 |
| 旧冻结训练数据 | [sonnet-sft-frozen-v1](data/runs/sonnet-sft-frozen-v1/) 的 `train.jsonl` 和 `freeze_manifest.json`，475 条。旧 GRPO 用 `problem_id` 从 [train.jsonl](data/datasets/train.jsonl) 连接标准答案。 |
| 旧 oracle eval50 与 test450 | [审计过的 oracle50 prompts 和标签](data/runs/opus-eval50-oracle-skills-v1/) 与 [test450](data/datasets/math500_holdout450.jsonl)。oracle 标签供评分，模型输入来自 `eval_prompts.jsonl`。 |
| Skill 构造与训练 prompt | [prompt 索引](prompts/README.md) 及 [文本快照](prompts/cluster_skill_prompts.json)。实际执行文本以对应脚本和运行配置为准。 |
| 代码入口 | 聚类和划分用 [cluster_math_methods.py](scripts/cluster_math_methods.py)、[prepare_skill_transfer_split.py](scripts/prepare_skill_transfer_split.py)。批量构造用 [run_cluster_skill_batches.py](scripts/run_cluster_skill_batches.py)，审核与重写用 [review_cluster_skills_pilot.py](scripts/review_cluster_skills_pilot.py)，轨迹预览用 [build_sft_preview.py](scripts/build_sft_preview.py)。 |

### 数据边界与历史重叠

已按 `problem_id` 核对实际 JSONL，而非仅引用计划里的数量。

| 划分 | 用途与边界 |
| --- | --- |
| 新训练侧（219 个聚类、778 道唯一题） | 219 道来源题用于提炼训练侧 skill，559 道应用题用于检验 skill 和构造 SFT／RL 轨迹。与新评估侧 315 题的 ID 交集为 0。778 是题池规模，最终训练轨迹另以生成清单为准。 |
| 新评估侧（39 个聚类、315 题） | 39 道来源题用于生成评估侧的 39 条 skill，276 道为迁移候选，与来源题的 ID 交集为 0。评估侧 skill 用于推理条件，训练侧 skill 用于训练数据构建。 |
| 开发审核与最终题池 | 双审核配置中的开发 ID 有 10 个属于上述 276 题。去掉这 10 题后，剩 266 个候选 ID，仍覆盖 39 个聚类。配置的 `untouched_final_test_ids` 列出该审核批次的 50 题子集。最终主对照按每个聚类选 1 题，共 39 题，跑前冻结并记录具体 ID。 |
| 历史 AWS SFT／GRPO | 用旧冻结 475 条训练，评估用旧 oracle50。历史 475 与新训练侧重叠 44 道，与新评估侧重叠 13 道（1 道来源题、12 道迁移候选）。若把旧 checkpoint 用于新迁移对照，先按其训练 ID 筛题，并记录排除和实际分母。 |
| 历史 MATH500 划分 | 旧 eval50 和旧 test450 是同一历史协议的两个集合。旧 eval50 与新迁移候选重叠 2 道。旧 test450 与新训练侧重叠 29 道，与新评估侧重叠 7 道（1 道来源题、6 道迁移候选）。报告中注明使用哪套划分。 |

对每个待评估 checkpoint，先把训练和开发使用过的题 ID 跟测试清单做交集检查，再发布结果。多候选对照中的题目及参考答案用于独立评分，模型输入只含题目与该条件提供的 skill。

构造流程为独立解题、对照标准答案、从正确推导提炼 skill，随后做静态审核和跨题验证。重写最多两轮，每轮重新做两项审核。全量 v1／v2 的实际生成与审核过程见 [版本说明](data/runs/cluster-skills-quarter-v1/README.md)。

## 3. 实验配置与结果

- **共享基座。** `Qwen/Qwen3.5-0.8B`，revision `2fc06364715b967f1860aea9cf38778875588b17`，seed 230。AWS 旧实验用 L4 BF16，LoRA rank 32、alpha 64、dropout 0。模型加载走 `AutoModelForImageTextToText`／`Qwen3_5ForConditionalGeneration`。
- **旧 SFT。** 475 条冻结数据，三组独立从 base 开始，学习率 `1e-5 / 5e-5 / 1e-4`，各 60 步。[SFT 配置](configs/llamafactory_sft.yaml) 使用 batch 1、梯度累积 16、4096 输入截断长度、cosine 调度和 0.05 warmup，具体学习率由 [sweep](configs/sft_lr_sweep.json) 覆盖。旧 oracle50 上 Base 15/50，三组 SFT 依次 14/50、16/50、15/50。[AWS SFT 报告](data/runs/aws-oracle-sft-v1/REPORT.md)
- **旧 AWS GRPO。** Base→GRPO 用 `1e-5`，SFT→GRPO 从 `sft-lf-sonnet480-lr5e-5-60steps-seed230/final_adapter` 起步，用 `5e-5`。各 60 步，使用同一批 475 题及原有候选 prompt。DAPO，`beta=0`，组内缩放，单题 4 rollouts，batch 4、梯度累积 8、采样温度 1、top-p 1、top-k 0、最多 2048 输出 token，线性调度、无 warmup、每 20 步保存。奖励为最终答案等价性的 0/1。两组旧 oracle50 准确率在 0／30／60 步分别为 15／17／16 题和 16／3／3 题。[AWS GRPO 规格](scripts/aws/rl_supervisor_prompt.txt)
- **旧 oracle50 口径。** 提供一条适用 skill 和三条干扰，greedy、batch 4、最多 2048 输出 token。固定 prompt SHA-256 为 `c0f86deee74dc3d2f369800a04bd1766b8aa5e1a2b9ad427af1408e1c2ef4cc4`。49 题敏感性分析排除反余切分支题 `997fde6876681f18`。逐题分别记录答案、skill 选择、数学执行、格式和截断。
- **新迁移实验。** 以 [计划](plan.md) 中的 Base、较大模型、SFT、RL、SFT→RL 为行，对照无 skill、给适用 skill、适用 skill 加三条干扰、给全部 39 条。每场对比固定题目与评分方式，关联 skill 版本和 prompt 哈希。使用同一推理条件比较训练前后，开发审核题与最终测试分开记录。

旧 oracle v1 曾用 CausalLM 加载 ConditionalGeneration checkpoint，结果已作废。复核已训练 adapter 时，检查 372 个 LoRA 张量的名称和值、启用和禁用的 logits 都为有限值、两者差值大于零。新初始化的 base LoRA 可因 B 矩阵为零而起始差值为零，训练后再检查。完成一个 run 时核对实际步数、完成标记、评估逐题数量和 checkpoint。

## 4. AWS 操作

| 项目 | 配置或位置 |
| --- | --- |
| 主实例 | `us-east-1`，`g6.2xlarge`，NVIDIA L4 24 GB，8 vCPU，32 GiB RAM，100 GiB 加密 gp3 EBS。实例 ID、当前公网 IP、历史单价和存储成本入口为本地 `.colab/aws/instance.json`。实际账单与预算以当前 AWS 账务页面为准。 |
| 认证 | AWS CLI profile `cs230`。SSH 用户 `ubuntu`，私钥位置 `~/.ssh/cs230-aws-l4`。接入规则使用当前操作者公网 IP 的 `/32`。 |
| 远端环境 | 项目 `/opt/cs230/project`，Python `/opt/cs230/venv/bin/python`，模型缓存 `/opt/cs230/cache/huggingface`。环境版本和安装见 [AWS README](scripts/aws/README.md)。 |
| 远端输出 | 文本与评估 `/opt/cs230/project/data/runs/<run>`，权重及 optimizer `/opt/cs230/checkpoints/<run>`。最终适配器为 `final_adapter/`，续训检查点以该 run 的目录为准。 |
| SFT 状态与日志 | `/opt/cs230/results/aws-oracle-sft-v1/`，含 `state.json`、`supervisor_status.json` 和阶段日志。启动日志 `/opt/cs230/logs/suite-launch.log`。 |
| GRPO 状态与日志 | `/opt/cs230/results/aws-grpo-v1/`，含 `REPORT.md`、`state.json`、`supervisor_complete.json`、`stage_commands.jsonl`、`recovery_log.jsonl` 和 `suite.log`。截至本次核对，实际执行的 `scripts/aws/run_rl_suite.py`、`experiments/train_skill_grpo.py` 及最终 GRPO 报告在该 AWS 主机上。Run 名为 `aws-base-grpo-lr1e-5-60steps-seed230-v1` 和 `aws-sft-grpo-lr5e-5-60steps-seed230-v1`。各 run 有 `settings.json`、`rl_complete.json`、`final_adapter_audit.json` 和 `wandb.json`。 |
| tmux | 交互会话 `cs230`。历史 SFT 训练／监督会话 `cs230-suite`／`cs230-codex`，GRPO 为 `cs230-rl-suite`／`cs230-rl-codex`。以 `tmux ls` 核对它们是否存在。 |
| W&B | API `https://api.forge.coreweave.com`，entity `prsim`，project `cs230-self-derived-skills`，本次 GitHub 改名沿用原 W&B 项目名。远端凭据位置 `/home/ubuntu/.config/cs230/wandb-key`。只记录指标与 run URL，`WANDB_LOG_MODEL=false`。 |
| 关机 | 已核实 `cs230-deadline-stop.timer` 定于 **2026-12-05 00:30 Pacific／08:30 UTC** 停机，停机后 EBS 保留。此日期以后如需继续，先核对计时器和新的用户授权。 |

从本地仓库连接。若新会话使用另一个 checkout，从原工作目录读取已有的 `.colab/aws/instance.json`。先确认状态输出为 `running`，再运行 SSH 命令。若 CLI 会话过期，使用 `aws login --profile cs230 --region us-east-1`。

```sh
python3 scripts/aws/ec2.py status
cs230_ip=$(python3 -c 'import json; print(json.load(open(".colab/aws/instance.json")).get("public_ip") or "")')
ssh -o ConnectTimeout=8 -i ~/.ssh/cs230-aws-l4 "ubuntu@${cs230_ip:?EC2 public IP unavailable}"
```

在 AWS 上检查当前任务和定时器：

```sh
tmux ls
nvidia-smi
systemctl list-timers cs230-deadline-stop.timer --all --no-pager
cat /opt/cs230/results/aws-oracle-sft-v1/state.json
cat /opt/cs230/results/aws-grpo-v1/state.json
tmux attach -t cs230
```

使用 Ctrl-b、d 从 tmux 分离。两套旧实验都已完成，以下命令供复现参考或恢复明确授权的未完成任务。先检查状态、进程和 checkpoint，再用带独占锁的 `cs230-job`。该包装器在既定保留窗口之外会在作业退出时触发停机。SFT 与 GRPO 分别使用以下入口：

```sh
# SFT / oracle suite
tmux new-session -d -s cs230-suite 'cd /opt/cs230/project && CS230_MAX_SECONDS=43200 /usr/local/bin/cs230-job /opt/cs230/venv/bin/python -u scripts/aws/run_suite.py'

# GRPO suite，使用 AWS 上经验证的脚本
tmux new-session -d -s cs230-rl-suite 'cd /opt/cs230/project && CS230_MAX_SECONDS=43200 /usr/local/bin/cs230-job /opt/cs230/venv/bin/python -u scripts/aws/run_rl_suite.py'
```

同步文本结果时先选实际需要的文件。例如在本地只取 GRPO 报告：

```sh
mkdir -p data/runs/aws-grpo-v1
scp -i ~/.ssh/cs230-aws-l4 "ubuntu@${cs230_ip}:/opt/cs230/results/aws-grpo-v1/REPORT.md" data/runs/aws-grpo-v1/REPORT.md
```

## 5. 交接约定

- 调用训练前记录 base revision、数据与 prompt 哈希、学习率、步数、seed、精度、run 名和输出位置。故障恢复使用同一个 run 的已验证 checkpoint，保留已有产物和修复记录。
- GitHub 保存代码、prompt、生成与审核文本、配置和指标。私钥、token、会话认证和模型权重分别留在本地凭据存储、远端凭据存储及 EBS／Drive。
- 启停或增开 AWS 实例、恢复监控或更改 Google Doc 以当次用户指令为准。历史 supervisor 文本用于查配置，正在执行的任务以实时进程和运行状态文件为准。
