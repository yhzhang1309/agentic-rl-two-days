"""Compare matched verl validation JSONL files. Never fabricate missing metrics."""
import argparse
from collections import Counter
import json
from pathlib import Path
from agentic_rl.reward import compute_score


def load(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty evaluation file: {path}")
    return rows


def summarize(rows):
    metrics = [compute_score("", row["output"], row["gts"]) for row in rows]
    if any(abs(float(row["score"])-m["score"]) > 1e-6 for row, m in zip(rows, metrics)):
        raise ValueError("Saved reward differs from current scorer; do not mix reward versions")
    attempts = sum(m["tool_call_attempts"] for m in metrics)
    return {
        "questions": len(rows), "accuracy": sum(m["score"] for m in metrics)/len(rows),
        "answer_format_rate": sum(m["answer_valid"] for m in metrics)/len(rows),
        "tool_parse_rate": sum(m["tool_calls_parseable"] for m in metrics)/attempts if attempts else None,
        "mean_tool_attempts": attempts/len(rows),
        "mean_response_chars": sum(m["response_chars"] for m in metrics)/len(rows),
    }


def compare(before, after):
    identity = lambda rows: Counter((r["input"], str(r["gts"])) for r in rows)
    if identity(before) != identity(after):
        raise ValueError("Evaluation question/label sets differ; comparison rejected")
    return summarize(before), summarize(after)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    before, after = load(args.before), load(args.after)
    a, b = compare(before, after)
    lines = ["# Agentic RL 评估对比", "", f"基线：`{args.before}`", f"对照：`{args.after}`", "",
             "| 指标 | 基线 | 对照 |", "|---|---:|---:|"]
    for key in a:
        render = lambda v: "N/A" if v is None else f"{v:.4f}"
        lines.append(f"| {key} | {render(a[key])} | {render(b[key])} |")
    lines += ["", "工具指标由文本解析而来，attempts 不等同于实际成功执行次数。response_chars 包含观察文本，不是生成 token 数。",
              "截断率、生成 token 数和各阶段耗时请查 console.log；总运行耗时位于 run.json，包含模型加载。",
              "问题与标签已校验一致；解码、工具预算、模型和数据版本仍须对照两次 run.json。", "", "## 失败案例", ""]
    failures = [r for r in after if float(r["score"]) == 0][:5]
    if not failures:
        lines.append("本次未发现失败样本。")
    for index, row in enumerate(failures, 1):
        lines += [f"### 案例 {index}", "", f"标准答案：{row['gts']}", "", "输入：", ""]
        lines += ["> " + line for line in row["input"].splitlines()]
        lines += ["", "输出：", ""]
        lines += ["> " + line for line in row["output"].splitlines()]
        lines += ["", "人工归因：格式 / 算术 / 调用参数 / 未使用观察 / 预算或截断 / 其他", ""]
    text = "\n".join(lines) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
