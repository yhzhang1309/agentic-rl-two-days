# 两天 RL 与 Agentic RL 学习教程

使用一张 A100 40GB，默认每天约 8 小时，总计约 16 小时，休息和午饭另计。你已经懂 LLM；本课程先补 RL 基础，再使用 Qwen2.5-1.5B-Instruct 完成全参数 GRPO 与计算器 Agent 实验。两天的目标是能解释、运行和排错训练流程，不是掌握所有 RL 算法或保证模型成绩显著提升。

## 第一天 基础与第一次更新

| 学习时段 | 内容 | 产出 |
|---|---|---|
| 第 1 小时 | 按 GPU 指南准备单卡环境、冻结模型与数据 | GPU/软件版本记录；开始下载模型 |
| 第 2 小时 | MDP、策略、回报、价值函数、Bellman 关系、探索 | 将一个简单决策问题写成状态/动作/奖励 |
| 第 3 小时 | REINFORCE、baseline 与三臂老虎机实验 | 策略概率曲线的数值记录，解释探索与利用 |
| 第 4 小时 | Actor-Critic、TD error、GAE 与 PPO clipping | 手算一次 TD error 和一次 clipped surrogate |
| 第 5 小时 | GRPO：分组采样、优势、KL、token mask | 跑通 `grpo_lesson.py`，解释每个张量 |
| 第 6 小时 | 多轮轨迹、计算器、终局奖励、数据隔离 | 手画完整交互，检查工具和评分函数 |
| 第 7 小时 | 在 A100 上运行 baseline，读至少 8 条轨迹 | 基线结果与失败类型 |
| 第 8 小时 | 运行 1 步 smoke test，检查梯度和 checkpoint | 第一次真实模型更新的日志与 checkpoint |

环境安装超过 1 小时则记录阻塞，先学习 CPU 实验；下载可以与阅读重叠。单卡上的 baseline、smoke、正式训练必须顺序运行，不要并发争抢显存。若 smoke 尚未成功，第二天先修复它。

## 第二天 训练与实验

| 学习时段 | 内容 | 产出 |
|---|---|---|
| 第 1 小时 | 追踪 dataset → agent loop → reward → advantage → actor | 能定位每一步对应代码与张量 |
| 第 2–3 小时 | 从初始模型运行 20 步 GRPO，检查非零优势、梯度、KL 和长度 | 真实训练日志、checkpoint；等待时分析已输出轨迹 |
| 第 4 小时 | 对比训练前后，同预算重新加载 checkpoint | 同题集评估表、最多 5 个失败案例 |
| 第 5 小时 | 实验 A：同一 checkpoint，工具预算 2 改为 4 | 推理预算实验，准确率与调用成本对比 |
| 第 6–7 小时 | 实验 B：从同一初始模型训练，每题采样从 4 改为 2，仍为 20 步 | 分组大小实验；记录算力与轨迹数量也发生变化 |
| 第 8 小时 | 回答自测、整理复跑命令，做 5 分钟讲解 | 两天学习验收记录与一个后续研究问题 |

时段是学习预算，不是训练耗时保证。若训练超过两小时，先完成已得到 checkpoint 的评估和错误分析，分组大小实验作为扩展；不能把尚未完成的更新记为成功。不要为赶时间跳过 baseline 或把不同训练步数冒充受控对照。

## 学习范围与主线

这两天覆盖 RL 基础、策略梯度、PPO/GRPO 以及 LLM 工具交互。DQN、SAC、离线 RL、模型式 RL 和多 Agent RL 只认识定位，不要求实现。主线是「三臂老虎机理解策略梯度 → 人工 token 张量理解 GRPO → 1.5B 模型真实训练」。

## 第一课 RL 最小基础

普通 SFT 用已有答案监督每个 token。这里由模型自己采样动作，环境给出结果，评分函数评价最终任务是否完成，再据此调整动作的概率。

| RL 概念 | 在本项目中的具体含义 |
|---|---|
| Policy πθ | 输入聊天历史，输出下一个 token 的模型分布 |
| Observation | 用户题目、计算器结果；模型看到的环境反馈 |
| History h | 已发生的消息与动作；实际环境状态未必完全可观测 |
| Action a | 模型生成的内容，包括调用工具的名称、参数和答案 |
| Trajectory τ | 一次题目从开始到终止的全部交互 |
| Reward R | 最终数值答案正确为 1，否则为 0 |
| Return G | 未来奖励的累积；本实验只有终局奖励且 γ=1，因此等于 R |
| Value V | 给定历史时预期的未来回报；用于理解 baseline，本项目 GRPO 不单独训练 critic |
| Advantage A | 一次采样相对某个基线好多少；GRPO 用同题样本组构造 |

目标是提高期望回报：

```text
J(θ) = E[ R(τ) ]
∇J ≈ E[ (R − baseline) × Σ模型动作 ∇ log πθ(a | h) ]
```

直觉：比基线好的轨迹，其动作概率倾向于上升；比基线差的倾向于下降。baseline 用来降低梯度估计方差，不是标准答案。

这里的 on-policy 指数据来自当前或近期采样策略。更新模型之后，旧轨迹不再完全来自当前分布；PPO/GRPO 用概率比及受限更新缓解这个问题，但不意味着可以无限复用很旧的数据。

**练习：**把一条「题目 → 调用 7×5 → 返回 35 → 输出 35」写成 observation/action/observation/action，指出哪里发生环境转移。

阅读：[Hugging Face LLM Course 第 12 章](https://huggingface.co/learn/llm-course/en/chapter12/1)中的 Reinforcement Learning on LLMs；不需要补完全部传统 RL 课程。

## 基础练习 从 MDP 到策略梯度

MDP 用 (S, A, P, r, γ) 描述状态、动作、转移、奖励和折扣。策略 π(a|s) 决定如何行动。回报 Gₜ = rₜ + γrₜ₊₁ + …；Vπ(s) 是从状态 s 出发的预期回报，Qπ(s,a) 还固定了第一步动作。Advantage Aπ(s,a)=Qπ(s,a)−Vπ(s)。

Bellman 关系把长程问题拆成一步：Vπ(s)=E[rₜ+γVπ(sₜ₊₁)|sₜ=s]。终止状态的后续价值取 0。TD error δₜ=rₜ+γV(sₜ₊₁)−V(sₜ)；例如奖励 1、γ=0.9、下一状态价值 2、当前价值 2.5，则 δ=0.3。

REINFORCE 用完整采样回报更新策略，直观但方差可能较大。Actor-Critic 同时学习策略与价值函数，用价值估计构造优势；GAE 对多步 TD error 做衰减加权，λ 用来调节偏差和方差。PPO 使用 old-policy 概率比与 clipping 控制更新激励，通常配合 critic；GRPO 在本课程中用同题组内奖励替代单独训练的价值基线。

执行一个真实的、但不涉及 LLM 的策略梯度训练：

```bash
python -m agentic_rl.bandit_lesson
```

环境有三种动作，奖励为 1 的概率分别是 0.2、0.5、0.8。策略仅有三个可训练 logits，通过采样动作和奖励更新，不直接读取这三个概率。观察高奖励动作的概率如何上升，同时仍可能抽到低奖励动作。

练习：运行 `--seed 7` 比较随机性；运行 `--baseline none` 比较是否更波动。一次运行不能证明哪个算法更稳定；要比较稳定性，需要多个种子。老虎机没有多步转移，不能用它证明模型已掌握长程信用分配。

PPO 手算：A=1、概率比 r=1.5、clip=0.2，min(rA, clip(r)A)=1.2；A=−1 时同一 r 对应 −1.5。裁剪行为取决于优势正负，并非所有超出区间的样本都被同样截断。

继续阅读：[Sutton 与 Barto 的 Reinforcement Learning](http://incompleteideas.net/book/the-book-2nd.html)第 3、13 章相关概念，以及 [PPO 论文](https://arxiv.org/abs/1707.06347)的 clipped objective。只精读上述概念，不要求两天通读教材。

## 第二课 GRPO

同一道题采样 G 条轨迹，得到奖励 R₁…Rɢ。教学实现使用：

```text
Aᵢ = (Rᵢ − mean(R)) / (std(R) + ε)
rᵢₜ = exp(log πθ(aᵢₜ|hᵢₜ) − log πold(aᵢₜ|hᵢₜ))
Lpolicy = − mean[ min(rᵢₜ Aᵢ, clip(rᵢₜ, 1−c, 1+c) Aᵢ) ]
L = Lpolicy + β × KL估计
```

- **Old policy** 是采样轨迹时的策略快照，用于概率比。它随训练采样阶段更新。
- **Reference policy** 通常固定在初始模型，用于约束偏离。它不是 old policy 的同义词。
- **Clipping** 限制某些方向上的更新激励，不是把最终梯度直接裁剪到某个区间。
- **KL 惩罚** 用来约束分布变化，不是在奖励里偷偷加标准答案。
- **组内优势** 减少对单独 value model 的依赖，但不自动解决多步信用分配。

教学代码采用总体标准差与「每条序列先取平均，再对 batch 取平均」。固定版本 verl 的标准差与 loss reduction 细节可能不同，比较时要看 `core_algos.py`；不要要求两个实现的 loss 数值完全相等。

执行：

```bash
python -m agentic_rl.grpo_lesson
```

需要理解三个观察：

1. 初始标量 loss 可能为 0，但梯度不为 0：正负优势数值可以抵消，不同动作的导数不会因此全部抵消。
2. 将一组 reward 全改为 1，会消除该组终局奖励产生的相对学习信号；KL 仍可能贡献梯度。
3. 本练习让工具位置独立 logits 的梯度为 0。真实 Transformer 仍会利用观察上下文；mask 不意味着「观察不能影响学习」。

**动手任务：**改变奖励顺序；将 clip 从 0.2 改为 0.1；阅读 `tests/test_grpo.py`，手算正优势、概率比为 2 时的 clipped surrogate。不要在真实训练里同时改三个超参数。

## 第三课 从单轮回答到多轮 Agent

手工示例，非模型采样结果：

```text
user: 买 7 件商品，每件 5 元，总价多少？
assistant: <tool_call>{"name":"calculator","arguments":{"expression":"7*5"}}</tool_call>
tool: 35
assistant: #### 35
```

模型生成的调用及答案属于动作，参与策略损失；题目、工具返回值和 padding 不作为模型动作参与该损失。工具结果仍进入下一次生成的上下文。

在 token 级实现中，action 可以是单个 token；在环境层看，完整工具调用是一轮动作。不要将「轨迹有 3 轮」误认为「训练只有 3 个 action token」。

多轮训练比单轮更难，主要是：

- **信用分配：**最终错误可能来自选错工具、参数错误、忽略结果或最终答案格式。一个终局标量无法直接定位原因。
- **探索：**同题四条采样可能全部失败，导致优势为 0；奖励稀疏时尤其明显。
- **系统：**工具执行时间不同，轨迹长短不同；异步 rollout 有助于吞吐，但需要保持采样与训练 token 对齐。
- **评估：**调用更多工具不代表更好；更高 reward 也可能只是学会答案格式。

本项目不奖励「调用次数」。能够直接正确回答也是成功；要证明模型学会合理使用工具，需要单独检查工具使用行为和依赖工具的任务。

## 第四课 看懂数据流与源码

阅读固定版本源码，顺序为数据 → rollout → 工具 → reward → advantage → actor：

1. `agentic_rl/prepare_data.py`：题目进入 prompt，标签只进入 reward_model。数据不提供答案验证工具。
2. verl 的 `experimental/agent_loop/tool_agent_loop.py`：查看 PENDING、GENERATING、PROCESSING_TOOLS、TERMINATED 状态，以及 `response_mask`。
3. 本包 `tool.py`：接收参数，调用有界算术解析器，返回观察；工具自身 reward 恒为 0。
4. verl 的 `workers/reward_manager/naive.py`：从 response 和 ground_truth 调用本包 `compute_score`。
5. verl 的 `trainer/ppo/core_algos.py`：定位 `compute_grpo_outcome_advantage`，看如何按同题分组。
6. 在 actor 更新代码中找到 loss mask、old log probabilities、reference log probabilities 和 optimizer.step。

官方 v0.6.1 GSM8K 工具示例使用 `calc_gsm8k_reward`，能够告诉模型答案对不对。本课程改用不接触标准答案的计算器。两者任务设定不同，不能将结果混为一谈。

运行基线后，打开 `runs/baseline/validation/0.jsonl`，至少读 8 条。给每条写一句：工具为何被调用、参数是否正确、结果是否被使用、最后为何成功或失败。

参考：[固定版本工具 Agent 源码](https://github.com/verl-project/verl/blob/v0.6.1/verl/experimental/agent_loop/tool_agent_loop.py)、[官方 Agentic RL 说明](https://verl.readthedocs.io/en/latest/start/agentic_rl.html)。在线 latest 文档可能变化，配置以固定版本源码为准。

## 第五课 训练与评估

按 GPU 指南运行。先检查一个训练步，再执行 20 步；20 步只是调试规模。每题 4 条轨迹、每批 8 题，即每次 rollout 约 32 条轨迹，实际有效样本受长度过滤等因素影响。

训练日志中重点看 reward、actor 梯度范数、KL、生成长度、截断与 rollout 耗时。必须同时读轨迹：均值无法告诉你是否错误地把答案暴露给工具，或模型是否只输出固定格式。

评估控制三个变量：同一验证题集、同一生成策略、同一工具预算。默认验证 greedy、每题一次，不同预算实验单独报告。生成长度用 token 计，报告脚本里的 `response_chars` 只是文本字符诊断，不能替代 token 长度。

固定版本的 1,024 response 长度预算还包含拼接到轨迹中的观察 token，并非纯模型生成 token。工具结果过长也会压缩剩余交互空间。工具预算 2 通过最多 3 个 assistant turn 和每轮最多执行一个调用来实现；最后一轮再请求工具不会被执行。

本包将完整 JSON 工具调用中的非法算术作为错误观察返回。畸形 JSON 是否恢复由固定版本 parser 决定，可能直接结束轨迹；失败案例应将这两类错误分开。

## 第六课 失败排查与自测

| 现象 | 先查什么 | 下一步 |
|---|---|---|
| reward 全 0 | 答案是否独占最后一行、是否截断、是否真的采到正确答案 | 修评分/格式问题；若任务太难再选更简单训练题 |
| 组内优势全 0 | 同一题四条奖励是否相同 | 检查采样多样性与奖励分辨率，不盲目增大学习率 |
| reward 上升、验证不变 | 是否只学会格式、是否过拟合少量题 | 分开统计格式正确率和答案正确率 |
| 工具调用很多 | 是否奖励了调用、是否重复调用、预算是否限制 | 读轨迹，比较准确率与执行成本 |
| OOM | GPU 可见数量、显存、其他进程、模型与 rollout 并发 | 当前 microbatch 已为 1；优先降低 rollout 并发或用更小模型重新建基线 |
| loss NaN | 梯度、KL、概率比、空 mask、输入超长 | 停止该次实验，保存日志；排除原因后另开 run |
| 模板错误 | 模型 tokenizer 与框架版本是否匹配 | 不直接关闭一致性检查来掩盖问题 |

先自己回答，再看下面参考答案：

1. 为什么不能把工具返回 token 当成模型动作训练？
2. 同题四条 reward 都是 1，为什么未必继续学得更好？
3. 为什么 GRPO 的 old policy 与 reference policy 不同？
4. 为什么 loss 为 0 不足以说明模型没更新？
5. 为什么同一 checkpoint 把工具预算 2 改为 4，不是训练消融？
6. 为什么这里能使用正确率奖励，不需要 reward model？
7. 为什么一次成功工具调用和答案正确不能相互替代？
8. 如何证明完成了真实更新和 checkpoint 重载？

参考答案：

1. 工具输出来自环境，不是策略采样的动作；把它纳入动作似然会优化错误目标。
2. 组内奖励没有差异，终局 reward 的相对优势为 0；仍可能有 KL 等项。
3. old 用于比较当前与采样策略，reference 用于约束与初始模型的偏离。
4. 标量贡献能抵消但梯度不一定抵消；要看梯度和参数变化。
5. 改的是推理资源预算，没有重新优化模型参数。
6. 本任务的最终数值答案可由标签确定性校验；开放式任务不一定适用。
7. 参数正确可能仍解错题，直接答对也可能完全不需要工具。
8. 保存真实 checkpoint，检查有限非零梯度或参数差异，重新加载并完成同题评估；仅打印训练命令和 CPU 张量变化不够。

## 第二天最后一小时的交付模板

将以下内容写入自己的实验记录：

- 环境：GPU/显存、Python、torch、sglang、verl commit、模型路径及 revision。
- 数据：256/64 抽样来源、seed、manifest；实际进入评估的题数。
- 训练：run 名称、更新步数、reward/梯度/KL 是否正常、checkpoint 路径。
- 结果：同预算前后对比、工具预算 2/4 对比、每题采样 4/2 对比；记录轨迹量和总运行成本，缺失指标明确标注。
- 失败：格式、算术、调用、观察使用、预算/截断各至少判断一次。
- 下一步：只写一个可检验假设，例如「对需要两步算术的题，提高可用调用次数能否改善成功率」。

5 分钟讲解顺序：任务和奖励 1 分钟；rollout 和 mask 1 分钟；GRPO 1 分钟；结果与失败 1 分钟；局限与下一步 1 分钟。
