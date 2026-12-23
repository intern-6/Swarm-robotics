"""Evolutionary RL and its RL-only controls, run by one engine.

A run is a folder, and everything needed to continue lives in it:

    experiment.json   settings
    state.json        history of finished generations
    result.json       final scores on unseen maps
    gen_0000/         one checkpoint per candidate
    pause             present while a pause is requested

Each generation starts only from the files of the one before, with its own random seeds,
so a run that is interrupted continues to exactly the same result.
"""

import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np
import torch

from swarm.learn.evaluate import EVAL_SEED_START, evaluate, mean_ci
from swarm.learn.policy import as_policy
from swarm.learn.ppo import PPOConfig, Trainer
from swarm.learn.reflexes import Reflexes
from swarm.learn.rewards import RewardConfig
from swarm.sim import SimConfig
from swarm.sim.scenarios import scenario

METHODS = ("evolution", "rl_population", "rl_single")
EPISODES_PER_GENERATION = 10_000  # spacing that keeps training maps from repeating
SELECTION_SEED_START = 100_000
MAX_SEED = 30  # with up to 32 candidates each, keeps trainer seeds below their limit


@dataclass(frozen=True)
class FitnessWeights:
    """F = w1 success + w2 cooperation + w3 coverage - w4 collisions."""

    success: float = 1.0
    cooperation: float = 0.2
    coverage: float = 0.1
    collisions: float = 0.5


@dataclass(frozen=True)
class Experiment:
    name: str
    method: str = "evolution"  # or rl_population (no selection), rl_single (one long run)
    scenario: str = "everything"
    robots: int = 10
    worlds: int = 32
    max_steps: int = 600
    seed: int = 0
    generations: int = 20
    budget: float | None = None  # stop once this many simulated robot steps are used
    population: int = 8
    elites: int = 1
    tournament: int = 3
    crossover_prob: float = 0.3
    mutation_prob: float = 0.5  # chance that a child is mutated at all
    mutation_rate: float = 0.1  # share of its weights that change
    mutation_scale: float = 0.1  # relative to the spread of each layer
    updates: int = 5  # PPO updates per candidate per generation
    fitness_maps: int = 16
    test_maps: int = 64
    fitness: FitnessWeights = field(default_factory=FitnessWeights)
    reward: RewardConfig = field(default_factory=RewardConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {', '.join(METHODS)}")
        if not self.name.strip():
            raise ValueError("name cannot be empty")
        for name in ("generations", "updates", "fitness_maps", "test_maps", "tournament"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if not 1 <= self.population <= 32:
            raise ValueError("population must be between 1 and 32")
        if self.method == "evolution" and not 0 <= self.elites < self.population:
            raise ValueError("elites must be fewer than the population")
        if not 0 <= self.seed <= MAX_SEED:
            raise ValueError(f"seed must be between 0 and {MAX_SEED}")
        for name in ("crossover_prob", "mutation_prob", "mutation_rate"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.mutation_scale < 0:
            raise ValueError("mutation_scale cannot be negative")
        if self.budget is not None and self.budget <= 0:
            raise ValueError("budget must be positive")
        self.sim()  # checks the scenario and robot settings

    def sim(self) -> SimConfig:
        return scenario(
            self.scenario, n_robots=self.robots, n_worlds=self.worlds, max_steps=self.max_steps
        )

    @property
    def generation_steps(self) -> int:
        """Most robot steps one generation can use."""
        training = self.updates * self.ppo.rollout * self.worlds
        return self.slots * self.robots * (training + self.fitness_maps * self.max_steps)

    @property
    def slots(self) -> int:
        return 1 if self.method == "rl_single" else self.population

    def selection_maps(self, generation: int) -> np.ndarray:
        """New maps every generation, the same for every candidate and method."""
        span = (EVAL_SEED_START - SELECTION_SEED_START) // self.fitness_maps
        first = SELECTION_SEED_START + (generation % span) * self.fitness_maps
        return first + np.arange(self.fitness_maps)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Experiment":
        nested = {"fitness": FitnessWeights, "reward": RewardConfig, "ppo": PPOConfig}
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown settings: {', '.join(sorted(unknown))}")
        return cls(**{k: nested[k](**v) if k in nested else v for k, v in data.items()})


# --- evolutionary operators on network weights ---


def fitness(weights: FitnessWeights, scores: dict) -> float:
    return (
        weights.success * scores["success"]
        + weights.cooperation * scores["cooperation"]
        + weights.coverage * scores["coverage"]
        - weights.collisions * scores["collisions"]
    )


def blend(a: dict, b: dict, rng: np.random.Generator) -> dict:
    """Crossover: a point between two parents. Works because all share one ancestor."""
    mix = float(rng.uniform())
    return {k: a[k] + mix * (b[k] - a[k]) for k in a}


def mutate(weights: dict, rate: float, scale: float, rng: np.random.Generator) -> dict:
    out = {}
    for name, w in weights.items():
        chosen = torch.from_numpy(rng.random(w.shape) < rate)
        noise = torch.from_numpy(rng.standard_normal(w.shape)).to(w.dtype)
        spread = w.std(correction=0) if w.numel() > 1 else w.abs()
        out[name] = torch.where(chosen, w + scale * spread * noise, w)
    return out


# --- one candidate, run in a worker process ---


@dataclass(frozen=True)
class _Job:
    exp: Experiment
    generation: int
    slot: int
    kind: str  # founder, elite, continued, child
    parents: tuple[int, ...]
    parent_files: tuple[Path, ...]
    mutated: bool
    target: Path


def _single_thread():
    torch.set_num_threads(1)


def _develop(job: _Job) -> dict:
    exp, rng = job.exp, np.random.default_rng([job.exp.seed, job.generation, job.slot])
    trainer = Trainer(
        replace(exp.sim(), vary_hazards=True),
        exp.ppo,
        exp.reward,
        seed=exp.seed * 32 + job.slot,
        episodes=job.generation * EPISODES_PER_GENERATION,
    )
    if job.kind == "founder":
        ancestor = Trainer(exp.sim(), exp.ppo, seed=exp.seed * 32).model.state_dict()
        weights = ancestor
    else:
        parents = [torch.load(p, weights_only=True) for p in job.parent_files]
        weights = parents[0]["model"]
        trainer.optimizer.load_state_dict(parents[0]["optimizer"])
        trainer.robot_steps = parents[0]["robot_steps"]
        if len(parents) == 2:
            weights = blend(weights, parents[1]["model"], rng)
    if job.mutated:
        weights = mutate(weights, exp.mutation_rate, exp.mutation_scale, rng)
    trainer.model.load_state_dict(weights)

    begun = trainer.robot_steps
    if job.kind != "elite":
        for _ in range(exp.updates):
            trainer.update()
    trained = trainer.robot_steps - begun

    maps = exp.selection_maps(job.generation)
    s = evaluate(as_policy(trainer.model), exp.sim(), maps, policy_seed=job.generation)
    n_heavy = max(exp.sim().n_heavy, 1)
    contacts = s.robot_hits + s.obstacle_hits + s.person_hits
    scores = {
        "success": float(s.success.mean()),
        "cooperation": float(s.heavy_lifts.mean() / n_heavy),
        "coverage": float(s.coverage.mean()),
        "collisions": float((contacts / s.steps).mean()),
    }
    trainer.save(job.target)
    return {
        "slot": job.slot,
        "kind": job.kind,
        "parents": list(job.parents),
        "mutated": job.mutated,
        "fitness": fitness(exp.fitness, scores),
        **scores,
        "steps": int(trained + s.steps.sum() * exp.robots),
    }


# --- the run ---


def _write_json(path: Path, data):
    """Replace the file in one move, so a power cut never leaves half a file."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=1))
    for wait in (0.05, 0.2, 1, 3, 10):
        try:
            return os.replace(temp, path)
        except PermissionError:  # Windows refuses while the dashboard is reading the file
            time.sleep(wait)
    os.replace(temp, path)


class Run:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.exp = Experiment.from_dict(json.loads((self.folder / "experiment.json").read_text()))

    @classmethod
    def create(cls, folder: Path, exp: Experiment) -> "Run":
        Path(folder).mkdir(parents=True)
        _write_json(Path(folder) / "state.json", [])
        _write_json(Path(folder) / "experiment.json", exp.to_dict())
        return cls(folder)

    @classmethod
    def open(cls, folder: Path) -> "Run":
        return cls(folder)

    @property
    def history(self) -> list[dict]:
        return json.loads((self.folder / "state.json").read_text())

    @property
    def result(self) -> dict | None:
        path = self.folder / "result.json"
        return json.loads(path.read_text()) if path.exists() else None

    @property
    def steps(self) -> int:
        return sum(c["steps"] for g in self.history for c in g["candidates"])

    @property
    def status(self) -> str:
        if self.result:
            return "finished"
        return "paused" if (self.folder / "pause").exists() else "ready"

    def checkpoint(self, generation: int, slot: int) -> Path:
        return self.folder / f"gen_{generation:04d}" / f"cand_{slot:02d}.pt"

    def best_checkpoint(self) -> Path | None:
        history = self.history
        if not history:
            return None
        best = max(history[-1]["candidates"], key=lambda c: c["fitness"])
        return self.checkpoint(history[-1]["generation"], best["slot"])

    def pause(self):
        (self.folder / "pause").touch()

    def unpause(self):
        (self.folder / "pause").unlink(missing_ok=True)

    def _plan(self, history) -> list[_Job]:
        exp, generation = self.exp, len(history)

        def job(slot, kind, parents=(), mutated=False):
            files = tuple(self.checkpoint(generation - 1, p) for p in parents)
            target = self.checkpoint(generation, slot)
            return _Job(exp, generation, slot, kind, tuple(parents), files, mutated, target)

        if generation == 0:
            return [job(s, "founder", mutated=exp.method == "evolution" and s > 0)
                    for s in range(exp.slots)]
        if exp.method != "evolution":
            return [job(s, "continued", (s,)) for s in range(exp.slots)]

        ranked = sorted(history[-1]["candidates"], key=lambda c: -c["fitness"])
        order = [c["slot"] for c in ranked]
        rng = np.random.default_rng([exp.seed, generation, 999])

        def pick():
            """Tournament: the best of a few drawn at random."""
            return order[int(rng.integers(0, len(order), exp.tournament).min())]

        jobs = [job(s, "elite", (order[s],)) for s in range(exp.elites)]
        for s in range(exp.elites, exp.slots):
            parents = (pick(),)
            if rng.uniform() < exp.crossover_prob:
                other = pick()
                parents = parents if other == parents[0] else (*parents, other)
            jobs.append(job(s, "child", parents, bool(rng.uniform() < exp.mutation_prob)))
        return jobs

    def advance(self, workers: int | None = None, pool=None):
        """Run one generation, in `pool` if given so that several runs can share it."""
        history = self.history
        jobs = self._plan(history)
        folder = jobs[0].target.parent
        if folder.exists():  # left over from an interruption
            shutil.rmtree(folder)
        folder.mkdir()
        workers = min(workers or default_workers(), len(jobs))
        if pool:
            candidates = list(pool.map(_develop, jobs))
        elif workers == 1:
            candidates = [_develop(j) for j in jobs]
        else:
            with ProcessPoolExecutor(workers, initializer=_single_thread) as pool:
                candidates = list(pool.map(_develop, jobs))
        fits = [c["fitness"] for c in candidates]
        history.append(
            {
                "generation": len(history),
                "best": max(fits),
                "mean": float(np.mean(fits)),
                "worst": min(fits),
                "candidates": candidates,
            }
        )
        _write_json(self.folder / "state.json", history)

    @property
    def _complete(self) -> bool:
        if self.exp.budget is not None and self.steps >= self.exp.budget:
            return True
        return len(self.history) >= self.exp.generations

    def advance_all(self, workers: int | None = None, report=lambda run: None, pool=None):
        """Run to the end, or until a pause is requested."""
        while self.status == "ready":
            if self._complete:
                self._finish()
                report(self)
                return
            self.advance(workers, pool)
            report(self)

    def _finish(self):
        """Score the final best candidate on maps no part of training has seen."""
        exp = self.exp
        model = Trainer.load(self.best_checkpoint()).model
        maps = EVAL_SEED_START + np.arange(exp.test_maps)
        result = {"steps": self.steps, "generations": len(self.history)}
        plain = as_policy(model)
        for name, policy in (("policy", plain), ("with_reflexes", Reflexes(plain))):
            scores = evaluate(policy, exp.sim(), maps)
            result[name] = {}
            for f in fields(scores):
                mean, low, high = mean_ci(getattr(scores, f.name))
                result[name][f.name] = {"mean": mean, "low": low, "high": high}
        _write_json(self.folder / "result.json", result)

    def restore(self, generation: int, folder: Path) -> "Run":
        """Start a new run from an earlier generation. This run is left as it is."""
        history = self.history
        if not 0 <= generation < len(history):
            raise ValueError(f"generation must be between 0 and {len(history) - 1}")
        branch = Run.create(folder, self.exp)
        for g in range(generation + 1):
            name = f"gen_{g:04d}"
            shutil.copytree(self.folder / name, branch.folder / name)
        _write_json(branch.folder / "state.json", history[: generation + 1])
        return branch


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) // 2)
