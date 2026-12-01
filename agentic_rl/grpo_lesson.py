"""CPU GRPO exercise: clipping, masked tokens, detached advantages, and KL."""
import torch


def group_advantages(rewards):
    # [number_of_prompts, samples_per_prompt], population std for this lesson.
    return ((rewards - rewards.mean(-1, keepdim=True)) /
            (rewards.std(-1, keepdim=True, correction=0) + 1e-6)).detach()


def grpo_loss(logp, old_logp, ref_logp, advantages, mask, clip=0.2, beta=0.001):
    # [trajectory, token]. old/ref remain frozen; observations have mask 0.
    ratio = (logp - old_logp.detach()).exp()
    adv = advantages.detach().unsqueeze(-1)
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1-clip, 1+clip) * adv)
    log_ratio = ref_logp.detach() - logp
    kl = log_ratio.exp() - log_ratio - 1
    token_loss = -surrogate + beta * kl
    # Sequence mean then batch mean; production frameworks offer other reductions.
    return ((token_loss * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()


def main():
    torch.manual_seed(42)
    logits = torch.nn.Parameter(torch.randn(4, 6, 5))
    actions = torch.randint(0, 5, (4, 6))
    def action_logp():
        return logits.log_softmax(-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    old = action_logp().detach().clone()
    ref = old.clone()
    adv = group_advantages(torch.tensor([[1., 0., 1., 0.]])).flatten()
    mask = torch.tensor([[1., 1., 0., 0., 1., 1.]]).expand(4, -1)
    optimizer = torch.optim.SGD([logits], lr=0.1)
    before = logits.detach().clone()
    loss = grpo_loss(action_logp(), old, ref, adv, mask)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[:, 2:4].abs().sum() == 0, "Observation tokens received loss gradients"
    assert logits.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(before, logits.detach())
    assert group_advantages(torch.ones(2, 4)).abs().sum() == 0
    print({"advantages": adv.tolist(), "loss": loss.item(),
           "gradient_norm": logits.grad.norm().item(),
           "parameter_delta": (logits.detach()-before).norm().item(),
           "observation_gradient": logits.grad[:, 2:4].abs().sum().item()})
    print("PASS: finite gradients, masked observations, changed parameters, zero equal-reward advantages")
    print("This is an artificial tensor exercise, NOT a trained LLM checkpoint.")


if __name__ == "__main__":
    main()
