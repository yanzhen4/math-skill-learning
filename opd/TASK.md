# OPD 训练与评测任务单

用冻结的 **Qwen3.5-2B** teacher 蒸馏 **Qwen3.5-0.8B** student。交付三组训练、每组第 **40、120 步**的四项评测，共 **24 个正确率**。执行代码位于仓库 `main` 的 [`opd/`](https://github.com/yanzhen4/small-lm-math-skills/tree/main/opd)，三种训练设置统一使用该目录的当前版本。

## 要跑的实验

| 训练组 | 训练 prompt | 训练题数 | 训练步数 |
|---|---|---:|---:|
| `no_skill` | 题目与解题指令 | 482 | 121 |
| `one_skill` | 同一题目与解题指令，加 1 个对应的 v2 skill | 482 | 121 |
| `four_skills` | 1 个对应的 v2 skill，加 3 个训练侧干扰 skill | 482 | 121 |

三组各自从同一个 0.8B Base 初始化。teacher 和 student 在训练时收到相同的 prompt，teacher 对 student 实际采样的 token 给出分布，训练用全词表 reverse KL。固定配置为 BF16、LoRA rank 32、alpha 64、dropout 0、学习率 `1e-5`、seed 230、microbatch 1、梯度累积 4。训练 rollout 上限先用 **2048 tokens**。

- 三组各自保留第 **20、40、60、80、100、120 步**的可续训 checkpoint。每组第 120 步已处理 480 题次，第 121 步处理最后 2 道题。报告里用第 120 步和 GRPO 第 60 步的 480 题次对齐。
- 第 **40** 步和第 **120** 步分别在同一批 **266 道迁移题**上测四个设置。候选设置为无 skill、1 个相关 v2 skill、1 个相关 + 3 个干扰、全部 39 个。
- 评测用仓库里冻结的 **AWS v2 prompt**，greedy、thinking off、上限 **2048 新 tokens**。按最终 `\boxed{...}` 答案判分，报告正确题数和百分比。
- 数据随仓库提供。训练见 [`data/training/opd/`](../data/training/opd/)，测试 prompt 和标签见 [冻结评测输入](../data/testing/transfer-266/)。`python -m opd.verify` 检查文件哈希、skill 来源和训练／测试题目隔离。

## 1. 安装环境和下载模型

使用 Linux、Python 3.12、支持 BF16 的 NVIDIA GPU 和兼容 CUDA 12.8 的驱动。原 AWS 实验使用 **L4 23 GiB**。给环境、模型缓存和 checkpoint 预留约 **30 GiB** 磁盘。Ubuntu 24.04 缺少 venv、编译工具或 tmux 时，可运行 `sudo apt-get install python3.12-venv build-essential tmux`。

```bash
nvidia-smi
python3.12 --version

git clone https://github.com/yanzhen4/small-lm-math-skills.git
cd small-lm-math-skills
git rev-parse HEAD

# 如果需要用独立的持久磁盘，在运行 setup.sh 前设置三项路径。
# export HF_HOME=/mnt/persistent/huggingface
# export OPD_VENV=/mnt/persistent/opd-venv
# export OPD_OUTPUT_DIR=/mnt/persistent/opd-out

bash opd/setup.sh
```

`opd/setup.sh` 默认在 `.venv/opd` 创建独立环境，安装 PyTorch 2.10.0 的 CUDA 12.8 wheel，以及 [`opd/requirements.txt`](requirements.txt) 中固定的 Transformers 5.6.0、TRL 0.24.0 和 PEFT 0.18.1 等依赖。模型默认下载到 `~/.cache/huggingface`。运行时沿用安装阶段的三个路径。

| 角色 | 模型 | Hugging Face revision |
|---|---|---|
| Student | Qwen/Qwen3.5-0.8B | `2fc06364715b967f1860aea9cf38778875588b17` |
| Teacher | Qwen/Qwen3.5-2B | `15852e8c16360a2fea060d615a32b45270f8a8fc` |

安装脚本会调用 `opd/download_models.py` 下载指定 revision 的权重和 tokenizer，再运行 CPU 预检。环境已有时，也可以单独下载或验证模型：

```bash
OPD_BIN="${OPD_VENV:-$PWD/.venv/opd}/bin/python"
HF_HUB_OFFLINE=0 "$OPD_BIN" -m opd.download_models
HF_HUB_OFFLINE=1 "$OPD_BIN" -m opd.download_models --offline
HF_HUB_OFFLINE=1 "$OPD_BIN" -m opd.train --preflight
```

预检应通过 **482 道题 × 三个训练组**的 tokenizer 一致性校验，以及 reverse KL 的损失和梯度对照。

## 2. 运行训练和评测

在仓库根目录启动。用 tmux 时，可以先执行 `tmux new-session -s math-opd`，然后在里面运行以下命令。用 `Ctrl-b d` 离开会话，之后用 `tmux attach -t math-opd` 返回。

```bash
mkdir -p "${OPD_OUTPUT_DIR:-output/opd}"
set -o pipefail
bash opd/run.sh all 2>&1 | tee -a "${OPD_OUTPUT_DIR:-output/opd}/run.log"
```

一次只跑一组时，使用 `bash opd/run.sh <arm>`，其中 `<arm>` 是 `no_skill`、`one_skill` 或 `four_skills`。3+1 会先测第 40 步，再续训。`run.sh` 调用 [`train.py`](train.py) 训练，并调用 [`evaluate.py`](evaluate.py) 测该组两个 checkpoint 的四种设置。`all` 汇总三组共 24 个结果。

同一训练中断时，用**同一个输出目录和 rollout 上限**重跑原命令，脚本会从最近的 checkpoint 续训。评测按批次保存，可从已完成的题继续。遇到训练 CUDA OOM 时，可用以下命令从 Base 启动一个独立的 1024-token run。记录实际使用的 rollout 上限，评测仍用 2048。各组若用不同上限，结果表里注明各组配置。

```bash
OPD_ROLLOUT_TOKENS=1024 bash opd/run.sh no_skill
# 根据出错的组，将 no_skill 换成 one_skill。
```

只补一个已有 checkpoint 的评测时，在该 GPU 空闲时运行：

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
OPD_BIN="${OPD_VENV:-$PWD/.venv/opd}/bin/python"
"$OPD_BIN" -m opd.evaluate --arm no_skill --step 40 --rollout-tokens 2048
"$OPD_BIN" -m opd.evaluate --arm all --summarize --rollout-tokens 2048
```

把 `--arm`、`--step` 和 `--rollout-tokens` 换成实际设置。三组各自在不同机器上跑时，先将各自的 `evaluation/<arm>-<rollout_cap>/` 复制到同一个输出目录，再执行 `--summarize`。该命令汇总同一 rollout 上限下的完整结果。

## 3. 交付结果

结果根目录默认为 `output/opd`。请回传结果表、各组训练设置、评测文件和可访问的 checkpoint 位置。

| 文件或目录 | 用途 |
|---|---|
| `summary-2048-no_skill-one_skill-four_skills.json` | 2048-token 训练设置下的完整 24 个准确率 |
| `evaluation/<arm>-<rollout_cap>/step-<step>/<setting>/` | 逐题 `results.jsonl`、实验口径 `protocol.json`、聚合 `metrics.json` |
| `<arm>-<rollout_cap>/settings.json`、`training.json` | 实际训练配置、题数、步数和耗时 |
| `<arm>-<rollout_cap>/checkpoint-{20,40,60,80,100,120}/` | 可续训 checkpoint，提供存放路径 |
| `status.md`、`run.log` | 检查进度、定位失败阶段 |

| OPD 训练组 | Checkpoint | 无 skill | 1 个相关 | 1 相关 + 3 干扰 | 全部 39 个 |
|---|---:|---|---|---|---|
| 无 skill | 40 | 待填 | 待填 | 待填 | 待填 |
| 无 skill | 120 | 待填 | 待填 | 待填 | 待填 |
| 1 个相关 v2 skill | 40 | 待填 | 待填 | 待填 | 待填 |
| 1 个相关 v2 skill | 120 | 待填 | 待填 | 待填 | 待填 |

每格写 `正确题数/266（百分比）`。如使用 1024 上限或有评测未完成，在对应组注明实际配置和缺失项。
| 1 相关 + 3 干扰 | 40 | 待填 | 待填 | 待填 | 待填 |
| 1 相关 + 3 干扰 | 120 | 待填 | 待填 | 待填 | 待填 |
