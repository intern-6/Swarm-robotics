"""Save the best robot of a run as one small file a real robot can load.

    python scripts/export_brain.py ../runs/<run> ../robot/brain.json

Also accepts a single checkpoint (.pt). The file is used by robot/brain.py.
"""

import argparse
import json
from pathlib import Path

from swarm.evolution import Run
from swarm.learn.ppo import Trainer


def export(source: Path) -> dict:
    path, about = source, {}
    if source.is_dir():
        run = Run.open(source)
        path = run.best_checkpoint()
        if path is None:
            raise SystemExit(f"{source} has no trained robots yet")
        about = {
            "run": source.name,
            "method": run.exp.method,
            "generation": len(run.history),
            "best_fitness": run.history[-1]["best"],
        }
    trainer = Trainer.load(path)
    cfg = trainer.sim_cfg
    actor = trainer.model.actor.state_dict()
    names = sorted({k.split(".")[0] for k in actor}, key=int)
    return {
        "format": 1,
        "about": about | {"checkpoint": path.name, "robot_steps": trainer.robot_steps},
        "body": {
            "rays": cfg.n_rays,
            "ray_range": cfg.ray_range,
            "item_range": cfg.resource_range,
            "floor": cfg.arena_size,
            "traffic": cfg.traffic,
            "robot_radius": cfg.robot_radius,
            "wheel_base": cfg.wheel_base,
            "max_wheel_speed": cfg.max_wheel_speed,
            "seconds_per_step": cfg.dt * cfg.ticks_per_step,
        },
        "layers": [
            {"weight": actor[f"{n}.weight"].tolist(), "bias": actor[f"{n}.bias"].tolist()}
            for n in names
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = export(args.source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data))
    print(f"Saved {args.out} ({args.out.stat().st_size / 1024:.0f} KB): {data['about']}")


if __name__ == "__main__":
    main()
