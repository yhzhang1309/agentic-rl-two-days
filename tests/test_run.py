import json
from argparse import Namespace
from pathlib import Path
import unittest
from agentic_rl.run import build_command


class SingleGPUConfigTests(unittest.TestCase):
    def config(self, mode="train", generations=4, checkpoint=None, tool_budget=2):
        args = Namespace(name="test", data=Path("data"), model="Qwen/Qwen2.5-1.5B-Instruct",
                         gpus=1, steps=20, tool_budget=tool_budget, generations=generations,
                         mode=mode, checkpoint=checkpoint)
        command, _ = build_command(args)
        return {key: json.loads(value) for key, value in (arg.split("=", 1) for arg in command[3:])}

    def test_eval_resume_preserves_tool_budget(self):
        cfg = self.config(mode="eval", checkpoint=Path("runs/train20/checkpoints/global_step_20"), tool_budget=4)
        self.assertTrue(cfg["trainer.val_only"])
        self.assertEqual(cfg["trainer.resume_mode"], "resume_path")
        self.assertEqual(cfg["actor_rollout_ref.rollout.multi_turn.max_assistant_turns"], 5)
        self.assertEqual(cfg["trainer.n_gpus_per_node"], 1)

    def test_group_experiment_changes_sampling_only(self):
        first, second = self.config(generations=4), self.config(generations=2)
        changed = {key for key in first if first[key] != second[key]}
        self.assertEqual(changed, {"actor_rollout_ref.rollout.n"})
        self.assertEqual(first["actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu"], 1)
