"""Web API for the dashboard. Meant for this computer only: there is no login."""

import asyncio
import csv
import io
import json
import os
import re
import subprocess
import sys
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles

from swarm.analysis import Recorder
from swarm.evolution import Experiment, Run
from swarm.learn.baselines import lane_policy, random_policy, scripted_policy
from swarm.learn.evaluate import EVAL_SEED_START
from swarm.learn.policy import as_policy
from swarm.learn.ppo import Trainer
from swarm.learn.reflexes import Reflexes
from swarm.sim import SwarmSim
from swarm.sim.scenarios import SCENARIOS, scenario
from swarm.worker import is_alive

BASELINES = {
    "random": random_policy,
    "hand-written": scripted_policy,
    "lanes": lane_policy,
}
MAX_LIVE_ROBOTS = 100


@lru_cache(maxsize=16)
def _model(path: Path, modified: float):
    return Trainer.load(path).model


class Live:
    """One simulation being watched in a browser."""

    def __init__(self, runs: Path):
        self.runs, self.playing, self.speed = runs, True, 1.0
        self.settings = {
            "scenario": "warehouse", "robots": 10, "agent": "lanes",
            "reflexes": True, "seed": 0,
        }

    def configure(self, message: dict) -> bool:
        """Apply a control message. True if the simulation restarted."""
        if "playing" in message:
            self.playing = bool(message["playing"])
        if "speed" in message:
            self.speed = min(max(float(message["speed"]), 0.25), 16.0)
        changes = {k: v for k, v in message.items() if k in self.settings}
        if not changes and not message.get("reset"):
            return False
        new = self.settings | changes
        robots = int(new["robots"])
        if not 2 <= robots <= MAX_LIVE_ROBOTS:
            raise ValueError(f"robots must be between 2 and {MAX_LIVE_ROBOTS}")
        cfg = scenario(str(new["scenario"]), n_robots=robots)
        policy = self._agent(str(new["agent"]))
        sim = SwarmSim(cfg)
        sim.reset(np.array([EVAL_SEED_START + abs(int(new["seed"]))]))
        self.settings, self.sim = new, sim
        self.policy = Reflexes(policy) if new["reflexes"] else policy
        self.recorder, self.rng = Recorder(sim), np.random.default_rng(0)
        return True

    def _agent(self, name: str):
        if name in BASELINES:
            return BASELINES[name]
        path = _find(self.runs, name).best_checkpoint()
        if path is None:
            raise ValueError(f"{name} has no trained robots yet")
        return as_policy(_model(path, path.stat().st_mtime))

    def step(self) -> dict:
        events = None
        if not self.sim.done[0]:
            events = self.sim.step(self.policy(self.sim, self.sim.sense(), self.rng))
        return self.recorder.frame(events)


def _find(runs: Path, run_id: str) -> Run:
    # Ids are plain names, so a request can never reach outside the runs folder.
    known = {p.parent.name: p.parent for p in runs.glob("*/experiment.json")}
    if run_id not in known:
        raise HTTPException(404, f"no experiment called {run_id!r}")
    return Run.open(known[run_id])


def _new_folder(runs: Path, name: str) -> Path:
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60] or "experiment"
    folder, n = runs / base, 2
    while folder.exists():
        folder, n = runs / f"{base}-{n}", n + 1
    return folder


def _summary(run: Run, starting: bool = False) -> dict:
    history, error = run.history, run.folder / "error.txt"
    status = run.status
    if starting or is_alive(run.folder):
        status = "pausing" if status == "paused" else "running"
    elif error.exists():
        status = "failed"
    return {
        "id": run.folder.name,
        "status": status,
        "error": error.read_text().strip().splitlines()[-1] if status == "failed" else None,
        "experiment": run.exp.to_dict(),
        "generation": len(history),
        "steps": sum(c["steps"] for g in history for c in g["candidates"]),
        "best": [g["best"] for g in history],
        "result": run.result,
    }


def create_app(runs: Path, site: Path | None = None) -> FastAPI:
    runs = Path(runs)
    runs.mkdir(parents=True, exist_ok=True)
    workers: dict[str, subprocess.Popen] = {}

    def summary(run: Run) -> dict:
        process = workers.get(run.folder.name)
        return _summary(run, starting=process is not None and process.poll() is None)

    @asynccontextmanager
    async def lifespan(app):
        yield
        for process in workers.values():  # finished work is saved every generation
            if process.poll() is None:
                process.terminate()
                process.wait()

    app = FastAPI(title="Swarm Lab", lifespan=lifespan)

    @app.get("/api/scenarios")
    def scenarios() -> list[str]:
        return list(SCENARIOS)

    @app.get("/api/experiments")
    def list_experiments():
        folders = sorted(runs.glob("*/experiment.json"), key=lambda p: -p.stat().st_mtime)
        return [summary(Run.open(p.parent)) for p in folders]

    @app.post("/api/experiments", status_code=201)
    def create(settings: dict):
        try:
            run = Run.create(
                _new_folder(runs, str(settings.get("name", ""))), Experiment.from_dict(settings)
            )
        except (ValueError, TypeError) as problem:
            raise HTTPException(422, str(problem)) from problem
        return _summary(run)

    @app.get("/api/experiments/{run_id}")
    def detail(run_id: str):
        run = _find(runs, run_id)
        return summary(run) | {"history": run.history}

    @app.post("/api/experiments/{run_id}/start", status_code=202)
    def start(run_id: str):
        run = _find(runs, run_id)
        busy = [p.parent.name for p in runs.glob("*/heartbeat") if is_alive(p.parent)]
        busy += [name for name, p in workers.items() if p.poll() is None]
        if busy:
            raise HTTPException(409, f"{busy[0]} is still running; pause it first")
        run.unpause()
        workers[run_id] = subprocess.Popen(
            [sys.executable, "-m", "swarm.worker", str(run.folder)]
        )
        return {"id": run_id}

    @app.post("/api/experiments/{run_id}/pause", status_code=202)
    def pause(run_id: str):
        _find(runs, run_id).pause()
        return {"id": run_id}

    @app.post("/api/experiments/{run_id}/restore", status_code=201)
    def restore(run_id: str, generation: int = Body(embed=True)):
        run = _find(runs, run_id)
        try:
            branch = run.restore(
                generation, _new_folder(runs, f"{run_id}-from-gen-{generation}")
            )
        except ValueError as problem:
            raise HTTPException(422, str(problem)) from problem
        return _summary(branch)

    @app.get("/api/experiments/{run_id}/export.csv")
    def export(run_id: str):
        out = io.StringIO()
        rows = [
            {"generation": g["generation"]}
            | {k: " ".join(map(str, v)) if isinstance(v, list) else v for k, v in c.items()}
            for g in _find(runs, run_id).history
            for c in g["candidates"]
        ]
        if rows:
            writer = csv.DictWriter(out, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        return PlainTextResponse(
            out.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{run_id}.csv"'},
        )

    @app.get("/api/experiments/{run_id}/replay")
    def replay(run_id: str, generation: int | None = None, seed: int = 0, reflexes: bool = False):
        """The best candidate of a generation, on a map no training has seen."""
        run = _find(runs, run_id)
        history = run.history
        if not history:
            raise HTTPException(409, "nothing to replay until a generation has finished")
        generation = len(history) - 1 if generation is None else generation
        if not 0 <= generation < len(history):
            raise HTTPException(422, f"generation must be between 0 and {len(history) - 1}")
        best = max(history[generation]["candidates"], key=lambda c: c["fitness"])
        path = run.checkpoint(generation, best["slot"])
        policy = as_policy(_model(path, path.stat().st_mtime))
        policy = Reflexes(policy) if reflexes else policy
        sim = SwarmSim(scenario(run.exp.scenario, n_robots=run.exp.robots,
                                max_steps=run.exp.max_steps))
        sim.reset(np.array([EVAL_SEED_START + abs(seed)]))
        recorder, rng = Recorder(sim), np.random.default_rng(0)
        frames = [recorder.frame()]
        while not sim.done[0]:
            frames.append(recorder.frame(sim.step(policy(sim, sim.sense(), rng))))
        return {"generation": generation, "world": recorder.world(), "frames": frames}

    @app.websocket("/ws/live")
    async def live(ws: WebSocket):
        await ws.accept()
        view = Live(runs)
        ready = False

        async def handle(text: str):
            nonlocal ready
            try:
                message = json.loads(text)
                if not isinstance(message, dict):
                    raise ValueError("expected an object")
                if view.configure(message if ready else {"reset": True} | message):
                    ready = True
                    await ws.send_json(
                        {"type": "world", "world": view.recorder.world(),
                         "settings": view.settings}
                    )
                    await ws.send_json({"type": "frame", "frame": view.recorder.frame()})
            except (ValueError, TypeError, HTTPException) as problem:
                text = getattr(problem, "detail", None) or str(problem)
                await ws.send_json({"type": "error", "message": text})

        try:
            await handle(await ws.receive_text())
            inbox = asyncio.create_task(ws.receive_text())
            while True:
                pace = 0.1 / view.speed if ready and view.playing else None
                done, _ = await asyncio.wait([inbox], timeout=pace)
                if done:
                    await handle(inbox.result())
                    inbox = asyncio.create_task(ws.receive_text())
                elif ready and view.playing:
                    await ws.send_json({"type": "frame", "frame": view.step()})
        except (WebSocketDisconnect, RuntimeError):
            pass

    if site and site.exists():
        app.mount("/", StaticFiles(directory=site, html=True))
    return app


def main():
    import uvicorn

    root = Path(__file__).resolve().parents[2]
    app = create_app(
        Path(os.environ.get("SWARM_RUNS", root / "runs")), root / "frontend" / "dist"
    )
    # In Docker this must listen on all interfaces; compose exposes it to this computer only.
    uvicorn.run(app, host=os.environ.get("SWARM_HOST", "127.0.0.1"), port=8000)


if __name__ == "__main__":
    main()
