# Self-Evolving Swarm Robotics

A research platform for testing whether evolution improves swarm coordination beyond
reinforcement learning alone. Design: `docs/superpowers/specs/`. Task plans: `docs/superpowers/plans/`.

**Status:** phase 1 (simulator) is built. Training, evolution, dashboard and robot come next.

## Setup (Windows, Python 3.11+)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e "backend[dev]"
```

## Check it

```powershell
cd backend
..\.venv\Scripts\python -m pytest
..\.venv\Scripts\ruff check .
..\.venv\Scripts\python scripts\benchmark.py
```

The benchmark takes about a minute. Run it on the training PC, plugged in: its result sets the
training budget.

## The simulated task

Robots search a walled arena, pick up resources and bring them to the nest, where they also
recharge. Light resources need one robot. Heavy ones lift only when two free robots are there
together, and each then carries half.
