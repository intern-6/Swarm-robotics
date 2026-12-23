from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="PyTorch runs in the Docker container")

from swarm.learn.evaluate import EVAL_SEED_START, evaluate  # noqa: E402
from swarm.learn.policy import as_policy  # noqa: E402
from swarm.learn.ppo import PPOConfig, Trainer, advantages  # noqa: E402
from swarm.sim import SimConfig  # noqa: E402

SIM = SimConfig(n_worlds=2, n_robots=3, n_light=2, n_heavy=1, max_steps=20)
PPO = PPOConfig(rollout=16, epochs=2, minibatch=32, hidden=16)


def weights(trainer):
    return torch.cat([p.detach().flatten() for p in trainer.model.parameters()])


def test_advantages_match_a_hand_worked_example():
    # gamma 0.5, lambda 0.5; the episode ends after the second step
    rewards = np.array([1.0, 2.0, 3.0]).reshape(3, 1, 1)
    values = np.array([0.5, 1.0, 1.5]).reshape(3, 1, 1)
    ended = np.array([False, True, False]).reshape(3, 1)
    out = advantages(rewards, values, ended, np.array([[2.0]]), 0.5, 0.5)
    # step 2: 3 + 0.5*2 - 1.5 = 2.5; step 1: 2 - 1 = 1; step 0: 1 + 0.5*1 - 0.5 + 0.25*1
    assert out.ravel() == pytest.approx([1.25, 1.0, 2.5])


def test_same_seed_trains_to_the_same_weights():
    a, b = (Trainer(SIM, ppo=PPO, seed=3) for _ in range(2))
    for _ in range(2):
        a.update()
        b.update()
    assert torch.equal(weights(a), weights(b))
    c = Trainer(SIM, ppo=PPO, seed=4)
    assert not torch.equal(weights(a), weights(c))


def test_update_changes_weights_and_reports_finite_numbers():
    trainer = Trainer(SIM, ppo=PPO, seed=0)
    before = weights(trainer)
    stats = trainer.update()
    assert not torch.equal(before, weights(trainer))
    assert all(np.isfinite(v) for v in stats.values()), stats
    assert stats["robot_steps"] == 16 * 2 * 3


def test_checkpoint_restores_settings_progress_and_behaviour(tmp_path):
    trainer = Trainer(SIM, ppo=PPO, seed=0)
    trainer.update()
    path = tmp_path / "model.pt"
    trainer.save(path)
    loaded = Trainer.load(path)
    assert (loaded.sim_cfg, loaded.ppo, loaded.reward) == (SIM, PPO, trainer.reward)
    assert loaded.robot_steps == trainer.robot_steps
    assert torch.equal(weights(loaded), weights(trainer))
    loaded.update()
    assert loaded.robot_steps == 2 * trainer.robot_steps

    seeds = EVAL_SEED_START + np.arange(2)
    a = evaluate(as_policy(trainer.model), SIM, seeds)
    b = evaluate(as_policy(Trainer.load(path).model), SIM, seeds)
    assert np.array_equal(a.coverage, b.coverage)


def test_resumed_training_uses_new_maps(tmp_path):
    trainer = Trainer(SIM, ppo=PPO, seed=0)
    first_maps = trainer.sim.resource_pos.copy()
    trainer.update()
    trainer.save(tmp_path / "model.pt")
    resumed = Trainer.load(tmp_path / "model.pt")
    assert not np.allclose(resumed.sim.resource_pos, first_maps)


def test_training_never_uses_evaluation_maps():
    with pytest.raises(ValueError):
        Trainer(SIM, ppo=PPO, seed=10_000)


def test_ppo_learns_a_small_task():
    cfg = SimConfig(
        n_worlds=32, n_robots=1, arena_size=2.5, n_circles=0, n_boxes=0,
        n_light=2, n_heavy=0, max_steps=100,
    )
    trainer = Trainer(cfg, ppo=PPOConfig(rollout=64, minibatch=512, hidden=32, lr=1e-3), seed=0)
    seeds = EVAL_SEED_START + np.arange(32)
    before = evaluate(as_policy(trainer.model), replace(cfg), seeds).success.mean()
    for _ in range(60):
        trainer.update()
    after = evaluate(as_policy(trainer.model), cfg, seeds).success.mean()
    assert after > before + 0.3
