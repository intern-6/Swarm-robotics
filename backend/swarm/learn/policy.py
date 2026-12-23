"""The network every robot shares."""

import numpy as np
import torch
from torch import nn

from swarm.learn.evaluate import Policy
from swarm.learn.observation import observe
from swarm.sim import Action


def _mlp(sizes, last_gain):
    layers = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:], strict=False)):
        last = i == len(sizes) - 2
        linear = nn.Linear(a, b)
        nn.init.orthogonal_(linear.weight, last_gain if last else np.sqrt(2))
        nn.init.zeros_(linear.bias)
        layers += [linear] if last else [linear, nn.Tanh()]
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """The actor picks actions; the critic is only used while training."""

    def __init__(self, obs_size: int, hidden: int):
        super().__init__()
        self.actor = _mlp([obs_size, hidden, hidden, len(Action)], 0.01)
        self.critic = _mlp([obs_size, hidden, hidden, 1], 1.0)

    def forward(self, obs):
        return self.actor(obs), self.critic(obs)[..., 0]


def sample(logits: torch.Tensor, rng: np.random.Generator) -> np.ndarray:
    """Draw actions with a NumPy generator, so runs repeat (Gumbel trick)."""
    return (logits.numpy() + rng.gumbel(size=logits.shape)).argmax(-1)


def as_policy(model: ActorCritic) -> Policy:
    """Wrap for `evaluate`. Samples, because identical robots need randomness to differ."""

    size = model.actor[0].in_features

    @torch.no_grad()
    def policy(sim, sensors, rng):
        return sample(model.actor(torch.from_numpy(observe(sim, sensors, size))), rng)

    return policy
