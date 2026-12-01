"""Build and execute the pinned verl command without shell interpolation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

PIN = "d62da4950573d7a4b7ef2362337952e7ab59e78d"
ROOT = Path(__file__).resolve().parents[1]


def build_command(args):
    run_dir = (ROOT / "runs" / args.name).resolve()
    data = args.data.resolve()
    settings = {
        "algorithm.adv_estimator": "grpo", "algorithm.use_kl_in_reward": False,
        "data.train_files": str(data / "train.parquet"),
        "data.val_files": str(data / "val.parquet"),
        "data.train_batch_size": 8, "data.val_batch_size": 8,
        "data.max_prompt_length": 1024, "data.max_response_length": 1024,
        "data.return_raw_chat": True, "data.filter_overlong_prompts": True,
        "data.truncation": "error", "data.seed": 42,
        "actor_rollout_ref.model.path": args.model,
        "actor_rollout_ref.model.enable_gradient_checkpointing": True,
        "actor_rollout_ref.model.use_remove_padding": True,
        "actor_rollout_ref.actor.optim.lr": 1e-6,
        "actor_rollout_ref.actor.ppo_mini_batch_size": 8,
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 1,
        "actor_rollout_ref.actor.use_kl_loss": True,
        "actor_rollout_ref.actor.kl_loss_coef": 0.001,
        "actor_rollout_ref.actor.kl_loss_type": "low_var_kl",
        "actor_rollout_ref.actor.entropy_coeff": 0,
        "actor_rollout_ref.actor.fsdp_config.param_offload": True,
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload": True,
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": 1,
        "actor_rollout_ref.ref.fsdp_config.param_offload": True,
        "actor_rollout_ref.rollout.name": "sglang",
        "actor_rollout_ref.rollout.mode": "async",
        "actor_rollout_ref.rollout.n": args.generations,
        "actor_rollout_ref.rollout.temperature": 1.0,
        "actor_rollout_ref.rollout.tensor_model_parallel_size": 1,
        "actor_rollout_ref.rollout.gpu_memory_utilization": 0.4,
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 1,
        "actor_rollout_ref.rollout.agent.num_workers": 1,
        "actor_rollout_ref.rollout.max_num_seqs": 8,
        "actor_rollout_ref.rollout.enforce_eager": True,
        "actor_rollout_ref.rollout.multi_turn.enable": True,
        # v0.6.1 checks this limit BEFORE dispatching tools on the last assistant turn.
        "actor_rollout_ref.rollout.multi_turn.max_assistant_turns": args.tool_budget + 1,
        "actor_rollout_ref.rollout.multi_turn.max_parallel_calls": 1,
        "actor_rollout_ref.rollout.multi_turn.tool_config_path": str(ROOT / "configs/calculator.yaml"),
        "actor_rollout_ref.rollout.multi_turn.format": "hermes",
        "actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode": "strict",
        "actor_rollout_ref.rollout.val_kwargs.n": 1,
        "actor_rollout_ref.rollout.val_kwargs.temperature": 0,
        "actor_rollout_ref.rollout.val_kwargs.do_sample": False,
        "custom_reward_function.path": str(ROOT / "agentic_rl/reward.py"),
        "custom_reward_function.name": "compute_score",
        "trainer.logger": ["console"], "trainer.project_name": "agentic-rl-two-days",
        "trainer.experiment_name": args.name,
        "trainer.n_gpus_per_node": args.gpus, "trainer.nnodes": 1,
        "trainer.total_epochs": 1, "trainer.total_training_steps": args.steps,
        "trainer.save_freq": args.steps, "trainer.test_freq": args.steps,
        "trainer.val_before_train": True, "trainer.val_only": args.mode == "eval",
        "trainer.resume_mode": "resume_path" if args.checkpoint else "disable",
        "trainer.default_local_dir": str(run_dir / "checkpoints"),
        "trainer.rollout_data_dir": str(run_dir / "rollouts"),
        "trainer.validation_data_dir": str(run_dir / "validation"),
    }
    if args.checkpoint:
        settings["trainer.resume_from_path"] = str(args.checkpoint.resolve())
    command = [sys.executable, "-m", "verl.trainer.main_ppo"]
    command += [f"{key}={json.dumps(value)}" for key, value in settings.items()]
    return command, run_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "eval"])
    parser.add_argument("--verl", type=Path, default=ROOT / "vendor/verl")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--gpus", type=int, choices=[1], default=1)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--generations", type=int, choices=[2, 4], default=4)
    parser.add_argument("--tool-budget", type=int, choices=[2, 4], default=2)
    parser.add_argument("--name", default="train20")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.steps <= 32:
        parser.error("Use 1–32 steps for this 256-question, batch-8 learning run")
    if not args.name or Path(args.name).name != args.name or args.name in (".", ".."):
        parser.error("--name must be a single directory name")
    if args.checkpoint and args.mode != "eval":
        parser.error("This lab supports checkpoint loading for evaluation only")
    cmd, run_dir = build_command(args)
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return
    if run_dir.exists():
        parser.error(f"Run directory exists: {run_dir}; choose a new --name")
    actual = subprocess.check_output(["git", "-C", str(args.verl), "rev-parse", "HEAD"], text=True).strip()
    if actual != PIN:
        parser.error(f"Expected verl {PIN}, found {actual}")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < args.gpus:
        parser.error("Not enough visible CUDA GPUs; check CUDA_VISIBLE_DEVICES and --gpus")
    if args.checkpoint and not (args.checkpoint / "actor").is_dir():
        parser.error("--checkpoint must point to a global_step_N directory containing actor/")
    manifest = json.loads((args.data / "manifest.json").read_text())
    for name in ("train", "val"):
        actual_hash = hashlib.sha256((args.data / f"{name}.parquet").read_bytes()).hexdigest()
        if actual_hash != manifest["files"][name]["sha256"]:
            parser.error(f"{name}.parquet no longer matches the frozen manifest")
    run_dir.mkdir(parents=True)
    metadata = {"command": cmd, "verl_commit": actual, "model": args.model,
                "tool_budget": args.tool_budget, "generations": args.generations, "mode": args.mode,
                "dataset_manifest": manifest, "checkpoint": str(args.checkpoint) if args.checkpoint else None}
    (run_dir / "run.json").write_text(json.dumps(metadata, indent=2))
    (run_dir / "pip-freeze.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    start = time.monotonic()
    with (run_dir / "console.log").open("w") as log:
        process = subprocess.Popen(cmd, cwd=args.verl.resolve(), env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        code = process.wait()
    metadata.update(returncode=code, elapsed_seconds=time.monotonic()-start)
    (run_dir / "run.json").write_text(json.dumps(metadata, indent=2))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
