# Putting a trained brain on a real robot

1. Train, then save the winner: `docker compose run --rm lab python scripts/export_brain.py ../runs/<run> ../robot/brain.json`
2. Copy `brain.py` and `brain.json` to the robot. It needs Python and NumPy, so a Raspberry Pi
   is enough. Every robot gets the same file.
3. Every 0.2 seconds, fill in the readings, call `brain.act(readings)` and set the wheels.

**Not tried on hardware yet.** The file is tested to give the same answers as in the simulator.
The safety reflexes are not included: before a robot runs near people it needs its own
independent stop, such as a bumper wired to the motors.

| Reading | Meaning | Possible hardware |
|---|---|---|
| `obstacles` | 8 distances from the body edge: ahead, then anticlockwise every 45°, up to 1.5 m | Distance sensors |
| `robots` | The same, for other robots only | Ceiling camera, or robots sharing positions by radio |
| `item`, `item_heavy` | (x, y) of the nearest load within 1 m; whether it needs two robots | Camera |
| `dock` | (x, y) of the dock | Position from floor markers |
| `carrying` | `none`, `light` or `half` | Gripper switch |
| `battery` | 0 to 1 | Battery voltage |
| `bump`, `keep_out` | Touching something; inside a restricted area | Bumper; position |
| `route`, `route_go`, `route_left` | (x, y) of the next marker, whether it is reserved, metres left | Radio, from `backend/swarm/sim/fleet.py` |

x is ahead and y is to the left, in metres. The body in the simulator is a 20 cm wide disc with
two wheels 15 cm apart and a top speed of 0.3 m/s. If the real robot differs, change
`backend/swarm/sim/config.py` and train again.
