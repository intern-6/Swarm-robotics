# Self-Evolving Swarm Robotics: build plan

**Goal:** a working research platform that shows whether evolution improves swarm coordination beyond RL alone, and whether the result transfers to a real robot.
**Starting point:** the folder is empty. Development happens on this laptop (4 cores, 16 GB RAM); long training and final experiments run on your i7-14700HX / RTX 4050 PC (20 cores, 16 GB RAM).

## Approach
- **Recommended: thin end-to-end slice first.** 10 robots, one foraging task, through training, evolution and a basic live view; then widen. Building module by module proves the research idea too late; starting from an existing swarm simulator limits control over sensors and hardware matching.

## Changes I propose to your spec
- **Simulator:** batched NumPy, no per-robot Python objects, so many worlds run at once. Drawing happens only in the browser; Pygame is dropped.
- **Learning:** our own small PPO in PyTorch with one policy shared by all robots. Stable-Baselines3 has no MAPPO; add a centralized critic only if shared PPO stalls.
- **Evolution:** a small custom loop, not DEAP. Each generation: short PPO training, fitness test, elitism, crossover, mutation. All candidates descend from one parent, because crossing unrelated networks usually breaks them.
- **Cooperation:** make it measurable with heavy resources that need two robots to carry, instead of a loosely defined +5 bonus.
- **Robot inputs:** an ESP32 car does not know its position or neighbours, and there is no overhead webcam. Foraging therefore stays in simulation, and a separate obstacle-avoidance policy is trained using only the sensors the real robot carries.
- **Storage:** SQLite first, behind a layer that can move to PostgreSQL. Models and trajectories stay as files. No login at first.

## Phases, each with a pass condition
1. **Simulator:** differential drive, ray-cast sensors, collisions, battery, resources, seeded runs. *Pass: physics tests succeed, the same seed repeats exactly, and speed measured on the RTX 4050 PC sets the training budget.*
2. **RL:** rewards, PPO, checkpoints, random and hand-written baselines. *Pass: beats random on unseen maps across 5 seeds.*
3. **Evolution:** population, configurable fitness, pause/resume, lineage, restore a generation. *Pass: a full run survives a restart, and RL-only gets the same total simulation steps for a fair comparison.*
4. **Backend and dashboard:** FastAPI, WebSockets, background training process, React + TypeScript pages for live swarm, evolution, comparison and replay. *Pass: an experiment runs from creation to replay without a terminal.*
5. **Behaviour analysis:** DBSCAN clusters and coverage only, to fit the close deadline. *Pass: correct on scripted swarms with known behaviour.*
6. **Physical robot:** ESP32 firmware, MQTT, calibration, command timeout, obstacle override, emergency stop. No parts are owned yet, so order them at the start and build against a fake robot until they arrive. *Pass: stops safely when Wi-Fi drops, then runs the learned obstacle-avoidance policy.*
7. **Research:** your five experiments, with swarm sizes limited to 10 and 50 robots, 5+ seeds each with confidence intervals, CSV and PDF export. The simulation vs physical experiment covers obstacle avoidance only, measured by hand. Negative results are reported as found.

**Later:** exploration and formation tasks, 100 robots, flocking, congestion and new-pattern detection, Three.js. **Out of scope:** digital twin, physical swarm.

## Questions for you
- The deadline is close, so phase 5 and swarm size are cut back above. What is the exact date, and must the physical robot be shown by then?
- You have no robot parts, and I took your "no" to rule out the webcam too. What is the budget for parts, and can they be ordered now?
- The RTX 4050 PC is confirmed for final experiments. Evolution candidates will train in parallel across its CPU cores, with the GPU used only if the phase 1 speed test shows it helps. Can it run unattended overnight?

**First step once you approve:** set up the repository and build phase 1 test-first.

## Changes agreed on 2026-12-23
- The deadline and the physical robot (phase 6) are parked. Simulation comes first.
- Robots must cope by themselves with realistic warehouse problems: breakdowns, blind sensors,
  faulty wheels, people, spills, dropped loads, navigation drift, low batteries, keep-out areas
  and late orders. Each is a scenario that can be tested alone or all together.
- Training runs in Docker, because Windows Smart App Control blocks PyTorch on the laptop.

- Robots move on one-way lanes with reservations and a dispatcher, after Amazon's drive units,
  instead of roaming. This replaces searching: the dispatcher knows where the loads are.
- The end goal is to run the best trained brain on real robots, so a brain may only use what a
  real robot can sense or receive by radio.

## Choices made while building
- Traffic control advises and the policy drives, so there is still something to learn and the
  evolution comparison stays meaningful. Exploring earns no reward when it is on.
- Runs are stored as folders of JSON and checkpoints instead of SQLite. A run can be stopped,
  copied to another computer and continued, and there is no second record to keep in step.
- Safety reflexes are a separate layer, and every result is reported with and without them, so
  they never hide what the learned policy can or cannot do.
- Reflexes keep 10 cm clear, because a person can walk 4 cm during one robot step. Fewer
  contacts were judged worth a few points of deliveries.
- RL has two controls with the same step budget as evolution: one long run, and the best of
  several runs without selection. The second separates evolution from simply trying more times.
- 50 robots are tested with policies trained on 10, in a building five times larger.
- PDF reports use the browser's print function.
