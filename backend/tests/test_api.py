import csv
import io
import time

import pytest

pytest.importorskip("torch", reason="PyTorch runs in the Docker container")
from fastapi.testclient import TestClient  # noqa: E402

from swarm.api import create_app  # noqa: E402

TINY = {
    "name": "Tiny run!", "scenario": "open_floor", "robots": 2, "worlds": 2, "max_steps": 20,
    "population": 2, "elites": 1, "updates": 1, "fitness_maps": 2, "test_maps": 2,
    "generations": 2, "ppo": {"rollout": 8, "epochs": 1, "minibatch": 64, "hidden": 8},
}


@pytest.fixture
def api(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        yield client


def wait_for(api, run, status, seconds=60):
    for _ in range(seconds * 5):
        got = api.get(f"/api/experiments/{run}").json()
        if got["status"] == status:
            return got
        time.sleep(0.2)
    raise AssertionError(f"stayed {got['status']}: {got.get('error')}")


def test_experiment_from_creation_to_replay(api):
    made = api.post("/api/experiments", json=TINY)
    assert made.status_code == 201
    run = made.json()["id"]
    assert run == "tiny-run"
    assert api.post("/api/experiments", json=TINY).json()["id"] == "tiny-run-2"

    assert api.post(f"/api/experiments/{run}/start").status_code == 202
    assert api.get(f"/api/experiments/{run}").json()["status"] == "running"
    done = wait_for(api, run, "finished")
    assert len(done["history"]) == 2 and done["result"]["generations"] == 2
    assert {e["id"] for e in api.get("/api/experiments").json()} == {"tiny-run", "tiny-run-2"}

    replay = api.get(f"/api/experiments/{run}/replay", params={"generation": 0}).json()
    assert replay["frames"][0]["t"] == 0 and len(replay["frames"]) > 1
    assert replay["generation"] == 0

    rows = list(csv.DictReader(io.StringIO(api.get(f"/api/experiments/{run}/export.csv").text)))
    assert len(rows) == 4 and float(rows[0]["fitness"]) == pytest.approx(
        done["history"][0]["candidates"][0]["fitness"]
    )

    branch = api.post(f"/api/experiments/{run}/restore", json={"generation": 0}).json()["id"]
    assert len(api.get(f"/api/experiments/{branch}").json()["history"]) == 1


def test_bad_requests_get_a_clear_answer(api):
    bad = api.post("/api/experiments", json=TINY | {"population": 0})
    assert bad.status_code == 422 and "population" in bad.json()["detail"]
    assert api.post("/api/experiments", json=TINY | {"typo": 1}).status_code == 422
    assert api.post("/api/experiments", json=TINY | {"robots": "many"}).status_code == 422
    assert api.get("/api/experiments/nothing-here").status_code == 404
    assert api.get("/api/experiments/..").status_code == 404
    assert api.get("/api/experiments/%2e%2e%2f%2e%2e").status_code == 404
    run = api.post("/api/experiments", json=TINY).json()["id"]
    assert api.get(f"/api/experiments/{run}/replay").status_code == 409
    restore = api.post(f"/api/experiments/{run}/restore", json={"generation": 5})
    assert restore.status_code == 422


def test_scenarios_are_listed(api):
    names = api.get("/api/scenarios").json()
    assert "everything" in names and "warehouse" in names


def test_live_simulation_streams_and_obeys_controls(api):
    with api.websocket_connect("/ws/live") as ws:
        ws.send_json({"scenario": "people", "robots": 5, "agent": "hand-written", "seed": 3})
        start = ws.receive_json()
        assert start["type"] == "world" and start["world"]["shelves"]
        frame = ws.receive_json()
        assert frame["type"] == "frame" and len(frame["frame"]["robots"]) == 5
        ws.send_json({"scenario": "nowhere"})
        while (reply := ws.receive_json())["type"] == "frame":
            pass
        assert reply["type"] == "error" and "scenario" in reply["message"]
