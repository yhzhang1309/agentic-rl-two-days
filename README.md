# 两天 RL 与 Agentic RL 实操教程

适合会 Python、PyTorch 和 LLM 微调、但 RL 基础较少的学习者。使用一张 A100 40GB，按每天约 8 小时、共两天安排。目标是理解 RL 基础并运行「多轮工具调用 → 终局奖励 → GRPO 更新 → 固定题集评估」。主项目使用 Qwen2.5-1.5B-Instruct，训练一个能调用计算器的 GSM8K Agent。

第一天学习 MDP、回报、价值函数、REINFORCE、PPO 与 GRPO，并完成真实训练 smoke test；第二天完成多轮训练、checkpoint 重载、评估和两项小实验。完整目录可直接克隆到 Linux GPU 服务器。

先打开 [逐小时教程](docs/course.md)，按表学习；到上机阶段再打开 [GPU 运行指南](docs/gpu.md)。不要把大部分时间用在从头配置 CUDA 上。

## 立即开始

先克隆仓库，再在根目录执行；已有 `.venv` 时可直接运行练习命令。

```bash
git clone https://github.com/yhzhang1309/agentic-rl-two-days.git
cd agentic-rl-two-days
```

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e '.[lesson,data]'
```

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m agentic_rl.bandit_lesson
.venv/bin/python -m agentic_rl.grpo_lesson
.venv/bin/python -m agentic_rl.run train --steps 1 --name smoke --dry-run
```

第一个命令验证算术、评分、数据隔离、评估和 GRPO 数学边界。第二个命令在 CPU 上执行一次人工张量优化。第三个命令只打印训练命令，不启动 GPU 任务。

**人工张量练习不会训练 LLM。真实的多轮模型训练需要 Linux NVIDIA GPU 服务器，按 GPU 指南执行。**

## 文件导航

| 文件 | 用途 |
|---|---|
| `docs/course.md` | 两天课程、必懂概念、练习、自测答案 |
| `docs/gpu.md` | 固定版本、环境准备、基线、训练、重载、工具预算实验 |
| `agentic_rl/bandit_lesson.py` | 三臂老虎机的 REINFORCE 训练实验 |
| `agentic_rl/grpo_lesson.py` | 可反向传播的 GRPO 教学实现 |
| `agentic_rl/calculator.py` 和 `tool.py` | 四则运算和 verl 工具适配器 |
| `agentic_rl/reward.py` | 最后一行数值答案评分、工具调用文本指标 |
| `agentic_rl/prepare_data.py` | 256 道训练题和 64 道验证题，冻结索引与文件哈希 |
| `agentic_rl/run.py` | 固定 verl 版本的训练及评估入口，记录命令和依赖 |
| `agentic_rl/report.py` | 对比同题集结果，导出失败案例 |
| `docs/verification.md` | 本地验证结果及尚需 GPU 验证的项目 |

## 验收条件

- 能说明 policy、trajectory、reward、advantage、old policy、reference policy 和 loss mask 的含义。
- 能观察到模型生成调用、真实执行计算器、接收结果、继续输出答案。
- 完成一次有限梯度的真实模型更新，保存 checkpoint 并重新加载评估。
- 比较同一组题、同一生成设置和同一工具预算下的训练前后表现。
- 记录失败原因；没有提升也如实记录。64 题仅用于学习和排错。

学习包不会预填真实训练指标或虚构 checkpoint。训练、评估和调参统一使用同一套评分与工具。

## 硬件与默认配置

单张 A100 40GB，Linux，建议至少 64GB 系统内存用于 CPU offload，并预留 50GB 可用磁盘给模型、缓存与 checkpoint（实际需求随实验次数增长）。默认 1.5B 全参数 GRPO、BF16、microbatch 1、每题 4 条轨迹、总 response 预算 1,024 token。一次只运行一个训练或评估任务。显存峰值与吞吐尚需在实际 A100 上验证。

发布包不附带模型权重、数据集内容或训练结果。首次运行 `python -m agentic_rl.prepare_data` 获取并冻结数据；来源与使用条件见 [数据说明](docs/data.md)。
