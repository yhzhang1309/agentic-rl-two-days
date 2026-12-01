import math
import unittest
try:
    import torch
    from agentic_rl.grpo_lesson import grpo_loss, group_advantages
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Install the lesson extra for PyTorch tests")
class GRPOTests(unittest.TestCase):
    def test_clipped_positive_advantage(self):
        logp = torch.tensor([[math.log(0.8)]], requires_grad=True)
        old = torch.tensor([[math.log(0.4)]])
        loss = grpo_loss(logp, old, old, torch.ones(1), torch.ones(1, 1), beta=0)
        self.assertAlmostEqual(loss.item(), -1.2, places=5)
        loss.backward()
        self.assertEqual(logp.grad.item(), 0)

    def test_observation_mask(self):
        logp = torch.tensor([[-1., -2.]], requires_grad=True)
        loss = grpo_loss(logp, logp.detach(), logp.detach(), torch.ones(1), torch.tensor([[1., 0.]]))
        loss.backward()
        self.assertLess(logp.grad[0, 0].item(), 0)
        self.assertEqual(logp.grad[0, 1].item(), 0)

    def test_equal_rewards(self):
        self.assertEqual(group_advantages(torch.ones(2, 4)).abs().sum().item(), 0)

    def test_no_gradient_to_old_reference_or_advantage(self):
        current = torch.tensor([[-1.]], requires_grad=True)
        old = torch.tensor([[-1.]], requires_grad=True)
        ref = torch.tensor([[-1.2]], requires_grad=True)
        advantage = torch.ones(1, requires_grad=True)
        grpo_loss(current, old, ref, advantage, torch.ones(1, 1)).backward()
        self.assertIsNone(old.grad)
        self.assertIsNone(ref.grad)
        self.assertIsNone(advantage.grad)
        self.assertIsNotNone(current.grad)
