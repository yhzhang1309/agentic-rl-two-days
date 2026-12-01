"""Freeze a small GSM8K split; keep labels out of prompts and tool arguments."""
import argparse
import hashlib
import json
from pathlib import Path
from agentic_rl.reward import extract_answer

SYSTEM = (
    "Solve the math problem. You may use calculator for arithmetic when useful. "
    "Call only one tool at a time. After observing the tool result, continue solving. "
    "Write your final numeric answer on its own last line as #### <number>."
)


def make_row(example, split, index):
    answer = extract_answer(example["answer"])
    if answer is None:
        raise ValueError(f"Missing ground truth in {split}/{index}")
    return {
        "data_source": "agentic_rl/gsm8k_calculator",
        "agent_name": "tool_agent",
        "prompt": [{"role": "system", "content": SYSTEM},
                   {"role": "user", "content": example["question"]}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": str(answer)},
        "extra_info": {"split": split, "index": index},
    }


def main():
    from datasets import Dataset, load_dataset
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / name).exists() for name in ("train.parquet", "val.parquet")):
        parser.error("Data exists; reuse it or choose a fresh output directory")
    dataset = load_dataset("openai/gsm8k", "main", revision=args.revision)
    manifest = {"dataset": "openai/gsm8k", "revision_requested": args.revision, "seed": 42, "files": {}}
    for split, count, name in (("train", 256, "train"), ("test", 64, "val")):
        selected = dataset[split].add_column("source_index", list(range(len(dataset[split])))).shuffle(seed=42).select(range(count))
        rows = [make_row(row, split, row["source_index"]) for row in selected]
        path = args.output / f"{name}.parquet"
        Dataset.from_list(rows).to_parquet(str(path))
        manifest["files"][name] = {
            "count": count, "source_fingerprint": dataset[split]._fingerprint,
            "indices": [row["source_index"] for row in selected],
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
