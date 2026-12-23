# Self-Evolving Swarm Robotics

A research platform that asks one question: does evolution make a robot swarm cooperate better
than reinforcement learning alone? Simulated robots fetch loads in a warehouse, carry them to
the dock and recharge there. Heavy loads need two robots.

The goal is to train robots here, pick the best brain, and run that same brain on real robots.

The physical robot is not built yet. Everything here runs in simulation.

What is done and what is left: [PROGRESS.md](PROGRESS.md).

## Start the dashboard

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/), running. In this folder:

```powershell
docker compose up -d dashboard
```

Open http://localhost:8000. The first start downloads what it needs. Stop it with
`docker compose down`. There is no login, so it only accepts connections from this computer.

- **Live floor**: watch rule-driven or trained robots in any situation. Click a robot to see
  where it is heading next.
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

Not simulated: the radio link to traffic control failing, ramps and stairs, several floors,
loads of different shapes, fire, theft or deliberate interference.

Test any trained robots against all of them:

```powershell
docker compose run --rm lab python scripts/stress_test.py ../runs/<run>/gen_0010/cand_00.pt
```

## Traffic control

The warehouse is run much like the ones that use Amazon's drive units:

| Idea | Here |
|---|---|
| Markers on the floor | Robots correct their position at each one |
| One direction per lane | A grid of one-way streets; neighbouring aisles run opposite ways |
| Reserving the way ahead | A robot drives to the next marker only once it holds it |
| Central job allocation | A dispatcher that knows the orders picks the nearest suitable robot |
| Keeping traffic moving | Loads drop while driving past the dock; waiting robots pull over |
| Charging between jobs | Bays in the dock, and parking spots away from the lanes |

It only advises. Trained robots see the next marker, whether they hold it and how far is left,
and learn to drive from that. A real installation needs the same service, sending each robot
its route by radio. Set `traffic=False` in a scenario to compare with robots that roam.

What is different from Amazon: loads lie in the aisles, so robots do not drive under shelves,
and there is one dock. With 50 robots that one dock limits the lane-following rules, which then
deliver less than roaming ones.

## From the simulator to a real robot

```powershell
docker compose run --rm lab python scripts/export_brain.py ../runs/<run> ../robot/brain.json
```

This saves the best robot of a run as one small file, which `robot/brain.py` runs with only
Python and NumPy. [robot/README.md](robot/README.md) lists the sensors it needs. It has not been
tried on hardware.

## Safety reflexes

An optional layer each robot runs by itself on top of any policy. It charges in time, keeps
10 cm clear of anything it can see (4 cm for other robots), backs out when stuck, leaves restricted areas, and drives
back to front if its front sensor goes blind. Results are reported with and without it.

They are not free or perfect. In short trials with everything switched on, a trained robot with
reflexes touched a person for about 0.06 steps per run (36 development maps), usually because a
sensor had failed. Keeping its distance also slows it: in the plain warehouse the same robot
delivered 96% without reflexes and 79% with them.

## How it fits together

| Part | Where |
|---|---|
| Simulator and situations | `backend/swarm/sim` |
| Traffic control: lanes, reservations, dispatcher | `backend/swarm/sim/fleet.py` |
| Brain for a real robot | `robot` |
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
