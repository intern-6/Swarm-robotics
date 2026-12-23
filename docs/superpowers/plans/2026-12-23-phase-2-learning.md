# Phase 2: Reinforcement Learning Implementation Plan

**Goal:** a shared policy, trained with PPO, that beats random movement on unseen maps.
**Architecture:** `swarm/learn` reads the simulator through `sense()` and step events only.
Everything except the trainer is plain NumPy.
**Spec:** `docs/superpowers/specs/2026-12-23-swarm-platform-design.md`

## Decisions
- A policy is any `policy(sim, sensors, rng) -> actions [W, N]`, so random, hand-written and
  trained policies are scored by the same code on the same maps.
- Training seeds start at 0 and evaluation seeds at 1,000,000, so test maps are never trained on.
- Reward weights are configurable. They keep the order of the original spec but are scaled down,
  and delivery is rewarded because collecting alone does not finish the task.
- A finished world stops counting towards its score.

## Tasks (each: failing test, code, passing test)
- [x] 1. `learn/observation.py`: `observe(sim, sensors) -> float32 [W, N, D]`, all within [-1, 1]
- [x] 2. `learn/rewards.py`: `RewardConfig`, `compute_reward(cfg, events) -> [W, N]`
- [x] 3. `learn/baselines.py`: `random_policy`, `scripted_policy` (uses onboard readings only)
- [x] 4. `learn/evaluate.py`: `evaluate(policy, cfg, seeds) -> Scores`, `mean_ci`
- [x] 5. `learn/ppo.py`: shared-policy PPO, checkpoints that resume (runs in Docker)
- [ ] 6. Pass condition: beats random on unseen maps across 5 training seeds
