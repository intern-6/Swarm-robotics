"""PPO with one policy shared by every robot in every world."""

from dataclasses import asdict, dataclass, replace

import numpy as np
import torch
from torch.distributions import Categorical

from swarm.learn.evaluate import EVAL_SEED_START
from swarm.learn.observation import observation_size, observe
from swarm.learn.policy import ActorCritic, sample
from swarm.learn.rewards import RewardConfig, compute_reward
from swarm.sim import SimConfig, SwarmSim

MAPS_PER_SEED = 10_000_000  # each training seed owns its own range of maps


@dataclass(frozen=True)
class PPOConfig:
    rollout: int = 128  # steps per world between updates
    epochs: int = 4
    minibatch: int = 4096
    hidden: int = 64
    lr: float = 5e-4
    gamma: float = 0.995
    lam: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01
    value: float = 0.5
    max_grad: float = 0.5


def advantages(rewards, values, ended, last_value, gamma, lam):
    """Generalised advantage estimates. Arrays are [T, W, N]; `ended` is [T, W]."""
    out = np.zeros_like(rewards)
    running = np.zeros_like(last_value)
    following = last_value
    for t in reversed(range(len(rewards))):
        going = ~ended[t][:, None]
        delta = rewards[t] + gamma * following * going - values[t]
        running = delta + gamma * lam * going * running
        out[t] = running
        following = values[t]
    return out


class Trainer:
    def __init__(
        self,
        sim_cfg: SimConfig,
        ppo: PPOConfig | None = None,
        reward: RewardConfig | None = None,
        seed: int = 0,
        episodes: int = 0,
    ):
        if not 0 <= seed < 1000:
            raise ValueError("training seed must be between 0 and 999")
        self.sim_cfg = sim_cfg
        self.ppo = ppo or PPOConfig()
        self.reward = reward or RewardConfig()
        if sim_cfg.traffic:  # the dispatcher knows where loads are, so roaming earns nothing
            self.reward = replace(self.reward, new_cells=0.0)
        self.seed = seed
        self.episodes = episodes  # started so far; decides which map comes next
        self.robot_steps = 0
        self.rng = np.random.default_rng([seed, episodes])
        torch.manual_seed(seed)
        self.model = ActorCritic(observation_size(sim_cfg), self.ppo.hidden)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.ppo.lr, eps=1e-5)
        self.sim = SwarmSim(sim_cfg)
        self.sim.reset(self._next_maps())
        self._obs = observe(self.sim, self.sim.sense())

    def _next_maps(self, mask=None):
        """Fresh map seeds, from a range evaluation never touches."""
        mask = np.ones(self.sim_cfg.n_worlds, bool) if mask is None else mask
        seeds = np.zeros(len(mask), np.int64)
        start = 2 * EVAL_SEED_START + self.seed * MAPS_PER_SEED + self.episodes
        seeds[mask] = start + np.arange(mask.sum())
        self.episodes += int(mask.sum())
        return seeds

    @torch.no_grad()
    def _collect(self):
        shape = (self.ppo.rollout, self.sim_cfg.n_worlds, self.sim_cfg.n_robots)
        obs = np.zeros((*shape, self._obs.shape[-1]), np.float32)
        actions = np.zeros(shape, np.int64)
        log_probs, values, rewards = (np.zeros(shape, np.float32) for _ in range(3))
        ended = np.zeros(shape[:2], bool)
        finished = []
        for t in range(self.ppo.rollout):
            obs[t] = self._obs
            logits, value = self.model(torch.from_numpy(self._obs))
            actions[t] = sample(logits, self.rng)
            values[t] = value.numpy()
            log_probs[t] = (
                Categorical(logits=logits).log_prob(torch.from_numpy(actions[t])).numpy()
            )
            rewards[t] = compute_reward(self.reward, self.sim.step(actions[t]))

            done = self.sim.done
            if done.any():
                ended[t] = done
                finished += list(self.sim.success[done])
                # Running out of time is not failure: credit what was still to come.
                cut = done & (self.sim.success < 1)
                if cut.any():
                    final = torch.from_numpy(observe(self.sim, self.sim.sense())[cut])
                    rewards[t][cut] += self.ppo.gamma * self.model.critic(final)[..., 0].numpy()
                self.sim.reset(self._next_maps(done), done)
            self._obs = observe(self.sim, self.sim.sense())
        last = self.model.critic(torch.from_numpy(self._obs))[..., 0].numpy()
        return obs, actions, log_probs, values, rewards, ended, last, finished

    def update(self) -> dict[str, float]:
        """Collect one rollout, then improve the policy on it."""
        cfg = self.ppo
        obs, actions, log_probs, values, rewards, ended, last, finished = self._collect()
        adv = advantages(rewards, values, ended, last, cfg.gamma, cfg.lam)
        flat_obs = torch.from_numpy(obs.reshape(-1, obs.shape[-1]))
        flat_actions, flat_log_probs, flat_adv, flat_returns = (
            torch.from_numpy(a.reshape(-1)) for a in (actions, log_probs, adv, adv + values)
        )

        entropies = []
        for _ in range(cfg.epochs):
            order = torch.from_numpy(self.rng.permutation(len(flat_obs)))
            for pick in order.split(cfg.minibatch):
                logits, value = self.model(flat_obs[pick])
                dist = Categorical(logits=logits)
                ratio = (dist.log_prob(flat_actions[pick]) - flat_log_probs[pick]).exp()
                a = flat_adv[pick]
                a = (a - a.mean()) / (a.std(correction=0) + 1e-8)
                clipped = ratio.clamp(1 - cfg.clip, 1 + cfg.clip)
                entropy = dist.entropy().mean()
                loss = (
                    -torch.min(ratio * a, clipped * a).mean()
                    + cfg.value * (value - flat_returns[pick]).pow(2).mean()
                    - cfg.entropy * entropy
                )
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad)
                self.optimizer.step()
                entropies.append(entropy.item())

        self.robot_steps += len(flat_obs)
        stats = {
            "robot_steps": self.robot_steps,
            "reward_per_step": float(rewards.mean()),
            "entropy": float(np.mean(entropies)),
        }
        if finished:
            stats["train_success"] = float(np.mean(finished))
        return stats

    # --- checkpoints ---

    def save(self, path):
        torch.save(
            {
                "sim": asdict(self.sim_cfg),
                "ppo": asdict(self.ppo),
                "reward": asdict(self.reward),
                "seed": self.seed,
                "episodes": self.episodes,
                "robot_steps": self.robot_steps,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path) -> "Trainer":
        """Continue from a checkpoint, on fresh maps."""
        data = torch.load(path, weights_only=True)
        trainer = cls(
            SimConfig(**data["sim"]),
            PPOConfig(**data["ppo"]),
            RewardConfig(**data["reward"]),
            data["seed"],
            data["episodes"],
        )
        trainer.model.load_state_dict(data["model"])
        trainer.optimizer.load_state_dict(data["optimizer"])
        trainer.robot_steps = data["robot_steps"]
        return trainer
