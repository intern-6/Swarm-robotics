# Phase 1: Simulator Implementation Plan

**Goal:** a fast, repeatable 2D foraging simulator that runs many worlds at once.
**Architecture:** all state is NumPy arrays shaped `[worlds, robots, ...]`. Pure functions do the
geometry; one `SwarmSim` class owns state and advances it.
**Spec:** `docs/superpowers/specs/2026-12-23-swarm-platform-design.md`

## Global constraints
- Python 3.11+, NumPy only at runtime. No drawing code in the simulator.
- Each world has its own seed; the same seed and actions repeat exactly.
- Robots can never end a step inside an obstacle or outside the arena.

## Decisions
- Five actions: forward, turn left, turn right, stop, backward. `step_wheels` takes continuous speeds.
- Obstacles are circles and axis-aligned boxes, generated with gaps a robot can pass through.
- The nest is both the drop-off point and the charging station.
- A heavy resource lifts only when two free robots are at it together; each then carries half.
- Distance sensors read from the robot's body edge, with separate channels for obstacles and robots.
- Rewards and the policy's observation vector belong to phase 2; the simulator only reports events.

## Tasks (each: failing test, code, passing test)
- [x] 1. `sim/config.py`: `SimConfig`, rejecting settings that would break the physics
- [x] 2. `sim/geometry.py`: differential drive, ray casting, overlap push-out
- [x] 3. `sim/layout.py`: `generate_layout(cfg, rng) -> Layout`, clear error when it cannot fit
- [x] 4. `sim/world.py`: `SwarmSim.reset`, `step`, `step_wheels`, `sense`, battery, pickup, delivery
- [x] 5. `scripts/benchmark.py`: robot steps per second for 10 and 50 robots

## Review focus
- Crowded robots pushed into walls; empty batteries; two robots reaching one light resource;
  one robot alone at a heavy resource; resetting only some worlds.
