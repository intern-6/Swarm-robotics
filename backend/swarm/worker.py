"""Runs one experiment to the end: python -m swarm.worker <run folder>"""

import argparse
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

BEAT = 2.0  # seconds
ALIVE = 15.0  # a run whose last beat is older than this has stopped


def is_alive(folder: Path) -> bool:
    try:
        return time.time() - float((folder / "heartbeat").read_text()) < ALIVE
    except (FileNotFoundError, ValueError):
        return False


@contextmanager
def heartbeat(folder: Path):
    """Show that this run is being worked on, and refuse to work on it twice."""
    if is_alive(folder):
        raise RuntimeError(f"{folder.name} is already running")
    beat, stop = folder / "heartbeat", threading.Event()
    beat.write_text(str(time.time()))

    def loop():
        while not stop.wait(BEAT):
            beat.write_text(str(time.time()))

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        beat.unlink(missing_ok=True)


def work(folder: Path, workers: int | None = None, pool=None, report=lambda run: None):
    from swarm.evolution import Run

    run, error = Run.open(folder), folder / "error.txt"
    with heartbeat(folder):
        error.unlink(missing_ok=True)
        try:
            run.advance_all(workers, report, pool)
        except Exception:
            error.write_text(traceback.format_exc())
            raise
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    try:
        work(args.folder, args.workers)
    except Exception as problem:
        sys.exit(f"stopped: {problem}")
