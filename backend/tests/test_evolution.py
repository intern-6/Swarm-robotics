import json
import shutil
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="PyTorch runs in the Docker container")

from swarm.evolution import (  # noqa: E402
    Experiment,
    FitnessWeights,
    Run,
    blend,
    fitness,
    mutate,
)
from swarm.learn.evaluate import EVAL_SEED_START  # noqa: E402
from swarm.learn.ppo import PPOConfig, Trainer  # noqa: E402

TINY = Experiment(
    name="tiny", scenario="open_floor", robots=2, worlds=2, max_steps=20,
    population=4, elites=1, updates=1, fitness_maps=2, test_maps=2, generations=3,
    ppo=PPOConfig(rollout=8, epochs=1, minibatch=64, hidden=8),
)


def test_fitness_weights_change_the_ranking():
    scores = {"success": 0.5, "cooperation": 1.0, "coverage": 0.2, "collisions": 0.1}
    assert fitness(FitnessWeights(1, 0, 0, 0), scores) == pytest.approx(0.5)
    assert fitness(FitnessWeights(1, 2, 0, 3), scores) == pytest.approx(0.5 + 2 - 0.3)


def test_blend_lies_between_parents_and_mutation_touches_the_asked_share():
    rng = np.random.default_rng(0)
    a, b = {"w": torch.zeros(1000)}, {"w": torch.ones(1000)}
    child = blend(a, b, rng)["w"]
    assert 0 <= child.min() and child.max() <= 1
    start = {"w": torch.randn(20000, generator=torch.Generator().manual_seed(0))}
    changed = (mutate(start, rate=0.25, scale=0.1, rng=rng)["w"] != start["w"]).float().mean()
    assert changed == pytest.approx(0.25, abs=0.02)


def test_run_records_every_generation_with_lineage(tmp_path):
    run = Run.create(tmp_path / "r", TINY)
    run.advance_all(workers=1)
    history = run.history
    assert [g["generation"] for g in history] == [0, 1, 2]
    for g in history:
        assert len(g["candidates"]) == 4
        fits = [c["fitness"] for c in g["candidates"]]
        assert (g["best"], g["worst"]) == (max(fits), min(fits))
    assert all(c["parents"] == [] for c in history[0]["candidates"])
    later = history[1]["candidates"]
    best = max(history[0]["candidates"], key=lambda c: c["fitness"])["slot"]
    assert later[0]["kind"] == "elite" and later[0]["parents"] == [best]
    assert all(c["parents"] for c in later)
    assert run.status == "finished"
    assert 0 <= run.result["policy"]["success"]["mean"] <= 1


def test_elite_is_kept_unchanged(tmp_path):
    run = Run.create(tmp_path / "r", TINY)
    run.advance(workers=1)
    best = max(run.history[0]["candidates"], key=lambda c: c["fitness"])["slot"]
    run.advance(workers=1)
    a = Trainer.load(run.checkpoint(0, best)).model.state_dict()
    b = Trainer.load(run.checkpoint(1, 0)).model.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_restart_gives_exactly_the_same_result_as_no_restart(tmp_path):
    whole = Run.create(tmp_path / "whole", TINY)
    whole.advance_all(workers=1)
    parts = Run.create(tmp_path / "parts", TINY)
    parts.advance(workers=1)
    half_written = parts.folder / "gen_0001"
    half_written.mkdir()
    (half_written / "cand_00.pt").write_bytes(b"power cut")
    parts = Run.open(tmp_path / "parts")
    parts.advance_all(workers=2)
    assert parts.history == whole.history
    assert parts.result == whole.result


def test_pause_stops_after_the_current_generation_and_can_continue(tmp_path):
    run = Run.create(tmp_path / "r", TINY)
    run.advance(workers=1)
    run.pause()
    run.advance_all(workers=1)
    assert run.status == "paused" and len(run.history) == 1
    run.unpause()
    run.advance_all(workers=1)
    assert run.status == "finished"


def test_restoring_a_generation_starts_a_new_run_and_keeps_the_old_one(tmp_path):
    run = Run.create(tmp_path / "r", TINY)
    run.advance_all(workers=1)
    before = json.dumps(run.history)
    branch = run.restore(1, tmp_path / "branch")
    assert [g["generation"] for g in branch.history] == [0, 1]
    shutil.rmtree(run.folder / "gen_0001")  # the new run must stand alone
    branch.advance_all(workers=1)
    assert len(branch.history) == 3
    assert json.dumps(run.history) == before


@pytest.mark.parametrize("method", ["evolution", "rl_population", "rl_single"])
def test_every_method_stops_at_the_same_step_budget(tmp_path, method):
    one_generation = TINY.generation_steps
    assert one_generation == 4 * 2 * (8 * 2 + 2 * 20)
    budget = one_generation * 3
    exp = replace(TINY, method=method, generations=1000, budget=budget)
    run = Run.create(tmp_path / method, exp)
    run.advance_all(workers=1)
    assert budget <= run.steps <= budget + one_generation


def test_rl_only_methods_never_select_or_mutate(tmp_path):
    run = Run.create(tmp_path / "r", replace(TINY, method="rl_population"))
    run.advance_all(workers=1)
    for g in run.history[1:]:
        for c in g["candidates"]:
            assert c["kind"] == "continued" and c["parents"] == [c["slot"]]


def test_selection_maps_are_not_test_maps():
    seeds = [TINY.selection_maps(g) for g in range(3)]
    assert all((s < EVAL_SEED_START).all() for s in seeds)
    assert not set(seeds[0]) & set(seeds[1])


@pytest.mark.parametrize("bad", [
    {"population": 0}, {"elites": 4}, {"method": "magic"}, {"scenario": "moon"},
    {"mutation_rate": 1.5}, {"generations": 0}, {"seed": -1}, {"seed": 40}, {"robots": 1},
])
def test_bad_experiments_are_rejected(bad):
    with pytest.raises(ValueError):
        replace(TINY, **bad)


def test_experiment_survives_json():
    assert Experiment.from_dict(json.loads(json.dumps(TINY.to_dict()))) == TINY
