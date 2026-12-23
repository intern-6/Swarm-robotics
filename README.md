# Self-Evolving Swarm Robotics

A research platform that asks one question: does evolution make a robot swarm cooperate better
than reinforcement learning alone? Simulated robots search a warehouse, carry loads to the dock
and recharge there. Heavy loads need two robots.

The physical robot is not built yet. Everything here runs in simulation.

## Start the dashboard

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/), running. In this folder:

```powershell
docker compose up -d dashboard
```

Open http://localhost:8000. The first start downloads what it needs. Stop it with
`docker compose down`. There is no login, so it only accepts connections from this computer.

- **Live floor**: watch random, hand-written or trained robots in any situation.
- **Experiments**: set up, start, pause and replay training, or branch from an old generation.
- **Compare**: finished experiments side by side.

## Run the overnight comparison

Plug the computer in and stop it sleeping (Settings > System > Power). Give Docker most of the
processors and memory. Then:

```powershell
docker compose build lab
docker compose run --rm lab python scripts/overnight.py --hours 8
```

It measures the computer's speed first and sizes the training to fit, then trains evolution and
two RL-only controls on the same number of steps, 5 seeds each. Progress prints as it goes and
shows in the dashboard. If it stops for any reason, run the same command again to continue.

Results: `runs/overnight/report.md`, `scores.csv`, and `suite.json` with the measured speed.

To check the whole process first, which takes about 10 minutes:

```powershell
docker compose run --rm lab python scripts/overnight.py --hours 0.05 --seeds 1 --maps 2 --calibrate 5 --name rehearsal
```

Training uses the processor, not the graphics card: the network is small, and most of the time
goes on simulating the warehouse.

## What the robots have to cope with

| Situation | What goes wrong |
|---|---|
| `breakdowns` | A robot stops for good, drops its load and blocks the way |
| `blind_sensors` | Distance sensors fail, readings are noisy, loads go unnoticed |
| `bad_wheels` | Wheels run at the wrong speed and slip |
| `people` | People walk through the aisles |
| `spills` | Obstacles appear during the run |
| `dropped_loads` | Loads fall off |
| `navigation_drift` | The sense of where the dock is gets steadily worse |
| `low_batteries` | Robots start part charged and drain faster |
| `restricted_zones` | Areas they must keep out of |
| `late_orders` | Half the loads arrive during the run |
| `everything` | All of the above at once |

Not simulated: networks failing (the robots do not use one), ramps and stairs, several floors,
loads of different shapes, fire, theft or deliberate interference.

Test any trained robots against all of them:

```powershell
docker compose run --rm lab python scripts/stress_test.py ../runs/<run>/gen_0010/cand_00.pt
```

## Safety reflexes

An optional layer each robot runs by itself on top of any policy. It charges in time, keeps
10 cm clear of anything it can see, backs out when stuck, leaves restricted areas, and drives
back to front if its front sensor goes blind. Results are reported with and without it.

With everything switched on, a trained robot touches a person for about 0.02 steps per run
(32 development maps). It is not zero: a blind sensor can still hide someone. Keeping clear
costs a few loads: 50% delivered, against 55% with the earlier 1 cm margin.

## How it fits together

| Part | Where |
|---|---|
| Simulator and situations | `backend/swarm/sim` |
| Observations, rewards, PPO, hand-written rules, safety reflexes | `backend/swarm/learn` |
| Evolution, and the RL-only controls | `backend/swarm/evolution.py` |
| Clusters and replay | `backend/swarm/analysis.py` |
| Web API | `backend/swarm/api.py` |
| Dashboard | `frontend` |
| Results, not in git | `runs` |

Maps for training, for choosing between candidates and for final scores come from separate
ranges, so final scores always use maps the robots have never met.

## Tests

```powershell
docker compose run --rm lab pytest -q
docker compose run --rm lab ruff check .
docker compose run --rm site
```
