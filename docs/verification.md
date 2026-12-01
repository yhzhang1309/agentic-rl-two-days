# 本地验证记录

初版验证日期：2026 年 11 月 28 日；两天单卡版复核日期：2026 年 12 月 1 日。环境：macOS ARM64，Python 3.11.15，PyTorch 2.8.0 CPU。本地没有 NVIDIA CUDA，未提供 A100 服务器连接。单卡配置已完成源码核对；真实 A100 显存和吞吐需要上机验证。

## 已通过

- `python -m unittest discover -s tests -v`：16 项测试通过，无跳过。覆盖有界算术、错误观察、终局评分、标签隔离、评估样本匹配、reward 版本不一致、GRPO clipping、mask 和梯度隔离，以及单卡重载配置与采样实验变量隔离。
- `python -m agentic_rl.bandit_lesson`：seed=42、400 步后，高奖励动作的策略概率约为 0.9939；这是三臂老虎机的实际策略训练，不是 LLM 训练。
- `python -m agentic_rl.grpo_lesson`：人工 logits 完成 backward 和 SGD 更新。梯度范数约 0.242789，参数变化范数约 0.024279，观察位置的直接 logits 梯度为 0。这不是 LLM 训练结果。
- 将训练入口生成的所有 overrides 通过 Hydra 与 verl commit `d62da4950573d7a4b7ef2362337952e7ab59e78d` 的 `ppo_trainer` 配置合成，单卡 G=4/G=2 训练模式及工具预算 4 的评估重载模式均通过。这只验证配置键及组合，不证明 GPU runtime 兼容。
- 实际下载并处理 GSM8K，生成 256 行训练集和 64 行验证集。读取 parquet 验证行数、SHA256、prompt 结构与题目无交集。
- 使用临时人工样本验证 report CLI、Markdown 表格和无工具调用时的 N/A；临时样本没有保留为真实训练结果。

## 仍需 GPU 验证

- CUDA、FlashAttention、SGLang 与具体 GPU 的兼容性和显存。
- 在真实 verl worker 中加载工具适配器，并采集模型生成的多轮轨迹。
- 真实 token mask 对齐、有限梯度和模型参数更新。
- 保存、重新加载真实 checkpoint，以及更新前后固定题集评估。
- 最大工具调用次数 2/4 对比、token 截断率和运行耗时。

GPU 指南提供上述操作的入口；在它们实际执行前，不把本学习包标记为真实训练完成。
