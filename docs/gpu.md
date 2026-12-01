# 单张 A100 40GB 运行指南

所有命令都在学习包根目录执行。需要 Linux、NVIDIA GPU 和兼容的 CUDA/PyTorch 环境；默认单张 A100 40GB，`--gpus` 固定为 1，主线模型 Qwen2.5-1.5B-Instruct。采用全参数 GRPO、BF16 和 CPU offload；建议至少 64GB 系统内存，并预留 50GB 可用磁盘。显存与吞吐仍需实测。

两天分别执行：第一天完成环境、baseline 和 smoke；第二天运行 train20、checkpoint 重载和两项实验。

## 固定训练框架

使用 verl v0.6.1，commit 为 `d62da4950573d7a4b7ef2362337952e7ab59e78d`。训练入口会检查 commit，避免静默混用版本。

```bash
mkdir -p vendor
git clone --branch v0.6.1 --depth 1 https://github.com/verl-project/verl.git vendor/verl
git -C vendor/verl rev-parse HEAD
nvidia-smi
export CUDA_VISIBLE_DEVICES=0
```

优先使用已经配置好的兼容环境。若新建环境，以下为安装起点，编译 FlashAttention 需要 CUDA toolkit；依赖安装不保证在一小时内完成。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel packaging ninja
python -m pip install -e './vendor/verl[sglang]' -e '.[data]'
python -m pip install flash-attn --no-build-isolation
python -m pip check
```

该 commit 的 `setup.py` 将 SGLang extra 指向 `sglang==0.5.5`、`torch==2.8.0`。它的部分镜像文档仍引用 SGLang 0.5.2；不要直接认定旧镜像与这个 commit 完全匹配。以源码依赖和实际 smoke test 为准。参考[固定版本安装说明](https://github.com/verl-project/verl/blob/v0.6.1/docs/start/install.rst)和[固定版本依赖声明](https://github.com/verl-project/verl/blob/v0.6.1/setup.py)。

从本机搬运时不要复制 macOS 的 `.venv` 到 Linux。保留源码、configs、docs、tests 和已冻结的 data；在服务器上创建自己的环境。

检查实际 CUDA 与工具接口：

```bash
python - <<'PY'
import asyncio
import torch
from omegaconf import OmegaConf
from verl.tools.utils.tool_registry import initialize_tools_from_config
print('torch', torch.__version__, 'CUDA', torch.version.cuda)
print('GPUs', torch.cuda.device_count())
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
print(torch.cuda.get_device_name(0))
print("VRAM GiB", torch.cuda.get_device_properties(0).total_memory / 2**30)
tools = initialize_tools_from_config('configs/calculator.yaml')
async def check():
    tool = tools[0]
    instance, _ = await tool.create()
    result, reward, metrics = await tool.execute(instance, {'expression': '(3+4)*5'})
    assert result.text == '35' and reward == 0
    await tool.release(instance)
    print('Calculator adapter passed:', result.text)
asyncio.run(check())
PY
```

若当前 Python 找不到本包，确认执行了 `pip install -e .`。不要将这个检查通过等同于多轮模型训练通过。

## 冻结模型与数据

建议下载模型到 Hugging Face snapshot 目录，路径包含 revision；后续所有命令使用同一个路径。`snapshot_download` 会下载约数 GB 权重，需要可用磁盘与网络。

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
from pathlib import Path
path = snapshot_download('Qwen/Qwen2.5-1.5B-Instruct')
Path('model-path.txt').write_text(path + '\n')
print(path)
PY
```

下面使用 `MODEL_PATH` 保存此路径，不修改系统环境变量：

```bash
MODEL_PATH="$(cat model-path.txt)"
```

若学习包已经有 `data/train.parquet`、`data/val.parquet` 和 `data/manifest.json`，直接复用；否则执行一次：

```bash
python -m agentic_rl.prepare_data
```

默认 train 256 题，原始 test 中取 64 题作为本课程验证题，seed=42。manifest 记录源数据 fingerprint、原始索引和 parquet SHA256。保持这三个文件作为一个整体；重建数据需指定新的输出目录，以免无意改变评估样本。

可用 `--revision` 指定 Hugging Face 数据集 commit；默认从 main 获取后冻结本地文件。不要把这里的 64 题小样本结果称为完整 GSM8K benchmark。

## 先跑基线并读轨迹

```bash
python -m agentic_rl.run eval --model "$MODEL_PATH" --gpus 1 --name baseline
```

结果在 `runs/baseline/validation/0.jsonl`。每行包含 input、output、gts、score 和评分器附加诊断。gts 是评分标签，不是模型输入。手工看至少 8 条，确认存在实际的工具调用与观察。

`eval` 使用 verl 的 val_only，因此仍会初始化训练相关 worker，启动开销不等于纯推理服务。比较相同运行模式下的结果。

默认不上传 W&B/MLflow，仅写本地 console、JSONL 和 checkpoint。

## 真实模型更新

先运行一步，确认能从 rollout 走到 optimizer 和 checkpoint：

```bash
python -m agentic_rl.run train --model "$MODEL_PATH" --gpus 1 --steps 1 --name smoke
```

再从同一个初始模型新开 20 步实验：

```bash
python -m agentic_rl.run train --model "$MODEL_PATH" --gpus 1 --steps 20 --name train20
```

smoke 和 train20 是两次独立实验，不是续训。每次运行必须取新名字，已有目录不会被覆盖。

主要固定配置（全参数更新，不使用 LoRA）：train batch 8、每题 4 条轨迹、microbatch/GPU 1、lr=1e-6、KL coefficient=0.001、最多 2 次执行工具、最多 3 个 assistant turn。GPU memory utilization=0.4，actor/ref 参数与 optimizer 使用 offload 以降低显存压力。offload 会增加主存和传输开销。验证分批为 8，AgentLoop worker 为 1，推理最大并发序列为 8，开启 eager 模式减少 CUDA graph 常驻开销。

40GB 显存不等于都能分给推理 KV cache；不要为了看起来利用率更高而直接把 gpu_memory_utilization 提到 0.9。

路径：

```text
runs/train20/
  run.json                         实际命令、版本、数据哈希、返回码、总运行时间
  pip-freeze.txt                   实际 Python 依赖
  console.log                     梯度、KL、reward、长度及阶段计时
  rollouts/1.jsonl ...             训练采样文本
  validation/0.jsonl               更新前验证
  validation/20.jsonl              最后更新后的验证
  checkpoints/global_step_20/      模型、优化器等 checkpoint
```

仅有 checkpoint 文件不证明任务表现提高。检查日志里的有限梯度、训练是否执行了优化步骤，并重新加载。若同题各采样都得到同一奖励，GRPO 可能没有有效任务梯度；此时应报告这一事实。

## 对比与 checkpoint 重载

训练前后的最直接对比来自同一 run：

```bash
python -m agentic_rl.report \
  runs/train20/validation/0.jsonl \
  runs/train20/validation/20.jsonl \
  --output runs/train20/comparison.md
```

checkpoint 重载，GPU 数和模型结构保持一致：

```bash
python -m agentic_rl.run eval --model "$MODEL_PATH" --gpus 1 \
  --checkpoint runs/train20/checkpoints/global_step_20 \
  --tool-budget 2 --name reload2
```

重载后的文件通常为 `runs/reload2/validation/20.jsonl`，因为恢复了 global step。确认目录中的实际文件名。可以将其与训练最后一次验证比较；GPU 非确定性可能造成少量不同输出。

报告脚本会拒绝不同题集/标签、空文件或与当前 reward 函数不一致的分数。工具调用解析率分母为 0 时显示 N/A。`tool_call_attempts` 是文本中的请求次数，不代表工具都已实际执行，尤其是达到预算上限时。

## 实验 A 工具预算

不重新训练，只对同一 checkpoint 增加工具预算：

```bash
python -m agentic_rl.run eval --model "$MODEL_PATH" --gpus 1 \
  --checkpoint runs/train20/checkpoints/global_step_20 \
  --tool-budget 4 --name reload4
python -m agentic_rl.report \
  runs/reload2/validation/20.jsonl \
  runs/reload4/validation/20.jsonl \
  --output runs/reload4/budget-comparison.md
```

保留同一题集、greedy 解码和 1,024 response token 上限，只有可执行工具调用轮数变化。response 预算包含观察 token，因此额外轮数未必真的能被利用。检查实际使用次数与截断。

## 实验 B 每题采样数量

从同一个初始模型重新训练，把 GRPO 每题采样数从 4 改为 2。不要加载 train20 的 checkpoint，否则不能比较同一起点的训练。

```bash
python -m agentic_rl.run train --model "$MODEL_PATH" --gpus 1 \
  --steps 20 --generations 2 --name group2
python -m agentic_rl.report \
  runs/train20/validation/20.jsonl \
  runs/group2/validation/20.jsonl \
  --output runs/group2/group-comparison.md
```

两组保持训练题、batch 8、20 步、学习率、奖励、验证解码与工具预算不变。每题采样数不同会同时改变采样轨迹总量和计算量：G=4 的名义轨迹数为 8×4×20=640，G=2 为 320。因此这不是等算力比较，也不能靠单次运行认定一种设置普遍更优。结合非零优势比例、验证表现和耗时解释结果；没有现成非零优势统计时从同题 rollout 分组计算，不编造指标。

## 故障边界

- **OOM：**microbatch 已为 1。先查其他占卡进程，降低 rollout 并发和上下文长度；更换模型后必须重建基线，不能与原模型直接作为训练前后对比。
- **版本不兼容：**保留 `pip check`、完整日志和版本。入口的 commit 检查不会替你解决 CUDA/FlashAttention/SGLang 二进制兼容。
- **没有模型工具调用：**先读 baseline，核对模板与 schema。直接答对不算失败，但不足以验收多轮交互。
- **损坏工具 JSON：**固定版本 parser 可能终止轨迹；合法 JSON 中的除零等错误则由本工具返回 ERROR 观察。
- **未收到服务器连接：**本地能验收数据、奖励与 CPU 数学练习，不能验收真实 checkpoint、显存或训练提升。
