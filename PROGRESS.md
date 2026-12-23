# Progress: what is done and what is left

Last updated: 23 December 2026. Branch: `feature/training-platform`.

**Goal:** train robots in simulation, pick the best brain, and run it on real robots that work
together and keep improving. Along the way, answer one research question: does evolution make a
swarm cooperate better than reinforcement learning (RL) alone?

**Where we are:** the simulator, training, dashboard and brain export work. The first full
comparison has not been run yet, and nothing has been tried on real hardware.

| Phase | State |
|---|---|
| 1. Simulator | Done |
| 2. Reinforcement learning | Done |
| 3. Evolution and fair RL-only controls | Built; full comparison still to run |
| 4. Dashboard and replay | Done |
| 5. Warehouse problems and traffic control | Built; weak spots listed below |
| 6. Real robots | Brain export done; everything else to do |

## What we did

### Simulator
- Many warehouses run at once, and the same seed always gives the same run.
- Robots have two wheels, a battery, 8 distance sensors and a gripper. Heavy loads need two robots.
- 13 situations: an open floor, a plain warehouse, ten problems one at a time, and all ten
  together. The problems are breakdowns, blind sensors, bad wheels, people, spills, dropped loads,
  navigation drift, low batteries, restricted areas and late orders.
- Laptop speed, measured before the problems and traffic control were added: about 112,000 robot
  steps per second with 10 robots on 4 processes.

### Learning
- One brain (a small neural network) is shared by every robot and trained with PPO.
- Evolution keeps the best brains, mixes and mutates them, and trains them again.
- Two controls get the same training budget: one long RL run, and the best of several RL runs.
- Maps for training, for choosing brains and for final scores never overlap.
- An interrupted run continues to exactly the same result.

### Traffic control, after Amazon's warehouse robots
- One-way lanes, floor markers that correct position, and reservations of the next marker.
- A dispatcher gives each load to the nearest suitable robot, so robots no longer search.
- Robots drop loads while driving past the dock, charge in bays, and pull over while waiting.
- It only advises; the trained brain still does the driving.

### Safety reflexes
- An optional layer that keeps robots clear of things, charges in time, frees stuck robots, leaves
  restricted areas, and drives back to front when the front sensor fails.
- Results are always reported with and without it.

### Dashboard
- Live floor with lanes, experiments with start, pause and replay, and a comparison page.
- Runs at http://localhost:8000, on this computer only.

### Towards real robots
- `backend/scripts/export_brain.py` saves the best brain as one small file.
- `robot/brain.py` runs it with only Python and NumPy. Tests check that it gives the same answers
  as in the simulator.

### Problems found and fixed on the way
- A robot resting against something was counted as touching it on every step.
- Robots stopped closer to people than a person walks in one step.
- People touched by a robot could never step away from it.
- Two robots could reserve the same marker, and two-way links caused gridlock at the dock.

### Checks
- 162 automated tests pass. They are run by hand; GitHub does not run them yet.
- A small rehearsal of the overnight run and brain export worked on a fresh copy from GitHub.

## Results so far

Short trials with one training run each, on 24 maps not used in training. Treat them as hints.

| Loads delivered, trained robots, no reflexes | Roaming | With lanes |
|---|---|---|
| Plain warehouse | 66% | 96% |
| Every problem at once | 44% | 47% |

Not known yet: whether evolution beats RL alone.

## What needs to be done

### 1. Run the full comparison (next)
- [ ] Run it on the RTX 4050 PC, plugged in and with sleep turned off:
  ```powershell
  git pull
  docker compose build lab
  docker compose run --rm lab python scripts/overnight.py --hours 8 --name lanes
  ```
- [ ] Share `runs/lanes/report.md` and `runs/lanes/suite.json`. The `runs` folder is not in git.
- [ ] Decide from the report whether evolution helped, using the intervals over 5 seeds.

### 2. Fix the known weak spots in simulation
- [ ] **Every problem at once:** trained robots deliver only about half the loads. Find which
  problems cost the most and train for them.
- [ ] **Reflexes slow the robots:** 96% drops to 79% in the plain warehouse. Train with the
  reflexes switched on, so robots learn to work with them.
- [ ] **50 robots:** lane-following rules deliver about 30%, against 64% to 75% for roaming ones.
  Add more docks and more lanes leading to them.
- [ ] **People:** about 0.06 steps of contact per robot in each run with every problem on. The
  target is zero. Test extra sensors or slowing down near people.
- [ ] **Lost radio:** simulate traffic control being late or unreachable, and make robots stop or
  carry on safely by themselves.
- [ ] **Open floor:** there are no lanes there, so robots trained with lanes barely deliver. Drop
  this situation from their scores or train for it.

### 3. Get ready for hardware
- [ ] Choose the robot, sensors, computer and budget. `robot/README.md` lists what the brain needs.
- [ ] Match the simulated body to the chosen robot: size, wheels, speed, sensors, then retrain.
- [ ] Vary those values during training, so small differences on the real robot do not matter.
- [ ] Turn traffic control into a service that sends real robots their routes by radio.
- [ ] Work out how a robot tells other robots, loads and its own position apart from obstacles.

### 4. First real robots
- [ ] Fit an emergency stop that works without the brain, such as a bumper wired to the motors.
- [ ] Write the code that reads the sensors and drives the wheels.
- [ ] Test one robot in an empty, closed-off area, then with obstacles, before any people.
- [ ] Compare it with the simulator, correct the simulator and retrain.
- [ ] Add a second robot and test lanes, reservations and a shared heavy load.

### 5. Robots that keep improving
- [ ] Record what real robots sense and do.
- [ ] Use the recordings to make the simulator more realistic and evolve new brains in it.
- [ ] Set a safety test every new brain must pass before it goes onto a robot.
- [ ] Update one robot first, watch it, and keep the old brain ready to go back to.

Evolving directly on real robots is not planned: it would mean driving untested brains near people.

### 6. Project housekeeping
- [ ] Create a `main` branch and review this work through a pull request.
- [ ] Run the tests automatically on GitHub for every push.

## Where to find things
- [README.md](README.md): how to run everything
- [robot/README.md](robot/README.md): sensors and steps for a real robot
- [Build plan](docs/superpowers/specs/2026-12-23-swarm-platform-design.md): design decisions
