# 学习数据来源与准备

来源：[openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k)，main 配置。训练集取 256 题，原始测试集取 64 题作课程验证。抽样 seed=42，使用条件参见原始数据仓库。

公开仓库不包含数据集内容。安装 data 依赖后，在根目录执行：

```bash
python -m agentic_rl.prepare_data
```

生成的 `data/manifest.json` 保存抽样索引、datasets fingerprint 和输出 parquet SHA256。题目放在 prompt，最终答案放在 reward_model；解题过程不复制到 prompt 或工具参数。标签不会传给计算器。

同一次对比应复用同一组 parquet 和 manifest。不要用这 64 题的小样本准确率代表完整 GSM8K benchmark；反复在它上面调参之后，它也不再是独立最终测试集。
