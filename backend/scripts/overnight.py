"""The full comparison, sized to fit the time you give it.

    python scripts/overnight.py --hours 8

Trains three methods on "everything" with the same number of simulated robot steps each:
evolution + RL, the best of several RL runs, and one long RL run. Then scores them against
random movement and the hand-written rules, in every situation and with 50 robots.

Safe to stop and run again with the same --name: it continues where it was.
"""

import argparse
import csv
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from swarm.evolution import METHODS, Experiment, Run  # noqa: E402
from swarm.learn.baselines import lane_policy, random_policy, scripted_policy  # noqa: E402
from swarm.learn.evaluate import EVAL_SEED_START, evaluate  # noqa: E402
from swarm.learn.policy import as_policy  # noqa: E402
from swarm.learn.ppo import Trainer  # noqa: E402
from swarm.learn.reflexes import Reflexes  # noqa: E402
from swarm.sim.scenarios import SCENARIOS, scaled  # noqa: E402
from swarm.worker import work  # noqa: E402

NAMES = {
    "random": "Random movement",
    "hand-written": "Roaming rules",
    "lanes": "Lane-following rules",
    "evolution": "Evolution + RL",
    "rl_population": "RL, best of several",
    "rl_single": "RL, one long run",
}
SPARE = 0.75  # share of the time planned for training; the rest covers scoring and surprises


def _setup():
    torch.set_num_threads(1)


def _speed(seconds: float) -> float:
    exp = Experiment("speed test")
    trainer = Trainer(exp.sim(), exp.ppo)
    start = time.perf_counter()
    while (elapsed := time.perf_counter() - start) < seconds:
        trainer.update()
    return trainer.robot_steps / elapsed


def _score(method, checkpoint, situation, robots, reflexes, maps):
    if checkpoint:
        policy = as_policy(Trainer.load(checkpoint).model)
    else:
        rules = {"random": random_policy, "hand-written": scripted_policy, "lanes": lane_policy}
        policy = rules[method]
    s = evaluate(
        Reflexes(policy) if reflexes else policy,
        scaled(situation, robots),
        EVAL_SEED_START + np.arange(maps),
    )
    return {
        "delivered": float(s.success.mean()),
        "heavy_lifts": float(s.heavy_lifts.mean()),
        "explored": float(s.coverage.mean()),
        "steps": float(s.steps.mean()),
        "contacts_per_robot": float((s.robot_hits + s.obstacle_hits).mean()),
        "person_contacts_per_robot": float(s.person_hits.mean()),
        "wrong_way_per_robot": float(s.wrong_way.mean()),
        "failed_robots": float(s.failed_robots.mean()),
        "energy": float(s.energy.mean()),
    }


def plan(folder: Path, args, workers: int) -> dict:
    """Measure this computer once, then fix the budget so a restart does not change it."""
    path = folder / "suite.json"
    if path.exists():
        return json.loads(path.read_text())
    print(f"Measuring training speed with {workers} processes...", flush=True)
    with ProcessPoolExecutor(workers, initializer=_setup) as pool:
        speeds = list(pool.map(_speed, [args.calibrate] * workers))
    seconds = args.hours * 3600 * SPARE
    n_runs = len(METHODS) * args.seeds
    # One long run cannot be split between processes, so its own speed is a limit too.
    budget = seconds * min(sum(speeds) / n_runs, min(speeds))
    # Whole generations only, so no method gets much more than its share.
    size = Experiment("size").generation_steps
    budget = max(round(budget / size), 1) * size
    suite = {
        "robot_steps_per_second": round(sum(speeds)),
        "per_process": round(min(speeds)),
        "workers": workers,
        "hours": args.hours,
        "seeds": args.seeds,
        "budget": budget,
    }
    path.write_text(json.dumps(suite, indent=1))
    return suite


def train_all(runs: list[Run], workers: int):
    def report(run):
        last = run.history[-1]
        print(
            f"{time.strftime('%H:%M')} {run.folder.name:32s} generation {len(run.history):4d}"
            f"  best fitness {last['best']:.3f}  {run.steps / run.exp.budget:4.0%} of budget"
            f"{'  finished' if run.result else ''}",
            flush=True,
        )

    def one(run, pool):
        try:
            work(run.folder, pool=pool, report=report)
        except Exception:
            print(f"{run.folder.name} stopped:\n{traceback.format_exc()}", flush=True)

    for attempt in range(5):  # a crashed process ends its pool, so start a new one
        left = [r for r in runs if not r.result]
        if not left:
            return
        if attempt:
            print(f"Continuing {len(left)} unfinished runs", flush=True)
        for run in left:
            run.unpause()
        pool = ProcessPoolExecutor(workers, initializer=_setup)
        with pool, ThreadPoolExecutor(len(left)) as threads:
            list(threads.map(lambda r, p=pool: one(r, p), left))


def score_all(folder: Path, runs: list[Run], workers: int, maps: int) -> list[dict]:
    agents = [("random", 0, None), ("hand-written", 0, None), ("lanes", 0, None)]
    agents += [(r.exp.method, r.exp.seed, r.best_checkpoint()) for r in runs if r.result]
    settings = [(s, 10) for s in SCENARIOS] + [("everything", 50)]
    rows = []
    with ProcessPoolExecutor(workers, initializer=_setup) as pool:
        jobs = [
            (method, seed, s, n, reflexes, pool.submit(_score, method, path, s, n, reflexes,
                                                       maps if n == 10 else max(maps // 4, 1)))
            for method, seed, path in agents
            for s, n in settings
            for reflexes in (False, True)
        ]
        for method, seed, s, n, reflexes, job in jobs:
            rows.append(
                {"method": method, "seed": seed, "situation": s, "robots": n,
                 "reflexes": reflexes} | job.result()
            )
    with open(folder / "scores.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows


def seed_interval(values: np.ndarray) -> tuple[float, float, float]:
    """Mean with a 95% t-interval, which stays honest with only a handful of seeds."""
    critical = (12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26)
    df = len(values) - 1
    half = (critical[df - 1] if df <= 9 else 2.2) * values.std(ddof=1) / len(values) ** 0.5
    return values.mean(), values.mean() - half, values.mean() + half


def write_report(folder: Path, suite: dict, runs: list[Run], rows: list[dict]):
    methods = [m for m in NAMES if any(r["method"] == m for r in rows)]

    def values(method, situation, robots=10, reflexes=False, key="delivered"):
        return [
            r[key] for r in rows
            if (r["method"], r["situation"], r["robots"], r["reflexes"])
            == (method, situation, robots, reflexes)
        ]

    out = [
        "# Overnight results", "",
        f"- Training speed: {suite['robot_steps_per_second']:,} robot steps per second"
        f" on {suite['workers']} processes ({suite['per_process']:,} each)",
        f"- Budget per run: {suite['budget']:,.0f} robot steps, the same for every method",
        "- Robot steps actually used, on average: "
        + ", ".join(
            f"{NAMES[m]} {np.mean([r.steps for r in runs if r.exp.method == m]):,.0f}"
            for m in METHODS
        ),
        f"- Finished runs: {sum(bool(r.result) for r in runs)} of {len(runs)}",
        "- All scores are from maps never used in training.", "",
        "## Did evolution help?", "",
    ]
    ours = values("evolution", "everything")
    for other in ("rl_population", "rl_single"):
        theirs = values(other, "everything")
        if len(ours) < 2 or len(ours) != len(theirs):
            out.append(f"- Not enough finished seeds to compare with {NAMES[other]}.")
            continue
        mean, low, high = seed_interval(np.array(ours) - np.array(theirs))
        verdict = (
            "evolution delivered more" if low > 0
            else "evolution delivered less" if high < 0
            else "no clear difference"
        )
        out.append(
            f"- Against {NAMES[other]}: {mean * 100:+.1f} points of loads delivered"
            f" [{low * 100:+.1f}, {high * 100:+.1f}], so {verdict}."
        )
    if suite["seeds"] > 1:
        out += ["", f"Intervals are 95% t-intervals over {suite['seeds']} seeds, paired by seed."]
    out.append("")

    for title, reflexes in (("Loads delivered", False),
                            ("Loads delivered, with safety reflexes", True)):
        out += [f"## {title}", "", "| Situation | " + " | ".join(NAMES[m] for m in methods) + " |",
                "|---" * (len(methods) + 1) + "|"]
        for s, n in [(s, 10) for s in SCENARIOS] + [("everything", 50)]:
            name = s.replace("_", " ") + (", 50 robots" if n == 50 else "")
            cells = [f"{np.mean(values(m, s, n, reflexes)):.0%}" for m in methods]
            out.append(f"| {name} | " + " | ".join(cells) + " |")
        out.append("")
    out += ["## In \"everything\", 10 robots", "",
            "| Measure | " + " | ".join(NAMES[m] for m in methods) + " |",
            "|---" * (len(methods) + 1) + "|"]
    for key in list(rows[0])[5:]:
        cells = [f"{np.mean(values(m, 'everything', key=key)):.2f}" for m in methods]
        out.append(f"| {key.replace('_', ' ')} | " + " | ".join(cells) + " |")
    text = "\n".join(out) + "\n"
    (folder / "report.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"Saved in {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=8.0)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--name", default="overnight")
    parser.add_argument("--maps", type=int, default=64, help="unseen maps used for scoring")
    parser.add_argument("--workers", type=int, default=max(1, int((os.cpu_count() or 2) * 0.6)))
    parser.add_argument("--calibrate", type=float, default=30.0, help="seconds of speed test")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2] / "runs"
    folder = root / args.name
    folder.mkdir(parents=True, exist_ok=True)
    suite = plan(folder, args, args.workers)
    print(f"Each run gets {suite['budget']:,.0f} robot steps", flush=True)

    runs = []
    for seed in range(suite["seeds"]):
        for method in METHODS:
            place = root / f"{args.name}-{method}-{seed}".replace("_", "-")
            if (place / "experiment.json").exists():
                runs.append(Run.open(place))
                continue
            exp = Experiment(
                name=f"{NAMES[method]}, seed {seed}", method=method, seed=seed,
                generations=1_000_000, budget=suite["budget"], test_maps=args.maps,
            )
            runs.append(Run.create(place, exp))
    train_all(runs, args.workers)
    write_report(folder, suite, runs, score_all(folder, runs, args.workers, args.maps))


if __name__ == "__main__":
    main()
