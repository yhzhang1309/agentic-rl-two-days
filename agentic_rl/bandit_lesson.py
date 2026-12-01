"""REINFORCE on a three-armed Bernoulli bandit, runnable on CPU."""
import argparse
import torch


def train(seed=42, steps=400, baseline="running"):
    torch.manual_seed(seed)
    reward_probabilities = torch.tensor([0.2, 0.5, 0.8])
    logits = torch.nn.Parameter(torch.zeros(3))
    optimizer = torch.optim.Adam([logits], lr=0.03)
    running_reward = 0.0
    records = []
    for step in range(1, steps + 1):
        policy = torch.distributions.Categorical(logits=logits)
        actions = policy.sample((32,))
        # Environment generates feedback; these probabilities are not inputs to the loss.
        rewards = (torch.rand(32) < reward_probabilities[actions]).float()
        advantage = rewards - (running_reward if baseline == "running" else 0.0)
        loss = -(policy.log_prob(actions) * advantage.detach()).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_reward = 0.9 * running_reward + 0.1 * rewards.mean().item()
        if step == 1 or step % 50 == 0 or step == steps:
            records.append({"step": step, "sample_reward": round(rewards.mean().item(), 4),
                            "policy": [round(x, 4) for x in logits.softmax(-1).detach().tolist()]})
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--baseline", choices=["running", "none"], default="running")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    print("Environment reward probabilities: [0.2, 0.5, 0.8]; initial policy: [1/3, 1/3, 1/3]")
    for record in train(args.seed, args.steps, args.baseline):
        print(record)
    print("This trains a three-action policy, not an LLM. Repeat seeds before comparing variance.")


if __name__ == "__main__":
    main()
