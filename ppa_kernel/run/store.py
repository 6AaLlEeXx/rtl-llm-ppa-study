"""Stage caches keyed by fingerprint, atomic writes, folder locks, and feature shards with a manifest.

A stage's result lives in ``<out_root>/cache/<stage>/<key>/``, where ``key`` hashes everything the result
depends on (``fingerprint`` of the stage's spec, which includes the stage's code version, ``stages.py``). The
folder is complete once ``done.json`` (holding the full spec and the provenance) is written, always last. So a
rerun reuses complete stages, never mixes settings, and an interrupted stage is redone or resumed (feature
shards resume from their manifest).

A folder being computed holds a ``.lock`` file (process id, host, start time): a second process that wants to
compute the same folder stops instead of interleaving its writes. A lock left by a process that no longer
runs on this host is taken over; a lock from another host must be removed by hand (the message says which).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .provenance import provenance


def fingerprint(obj) -> str:
    """16-character key of a JSON-serialisable object (dict keys sorted)."""
    return hashlib.md5(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _atomic(path: Path, write) -> None:
    """Write through a temporary file in the same folder, then rename (never a half-written file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def save_json(path: Path, obj) -> None:
    """Write JSON atomically."""
    _atomic(path, lambda f: f.write(json.dumps(obj, indent=1, default=str).encode()))


def save_npz(path: Path, **arrays) -> None:
    """Write an ``.npz`` atomically."""
    _atomic(path, lambda f: np.savez(f, **arrays))


def save_npy(path: Path, array: np.ndarray) -> None:
    """Write an ``.npy`` atomically."""
    _atomic(path, lambda f: np.save(f, array))


# ---------------------------------------------------------------------------------------------- locks
def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:                      # exists, owned by someone else
        return True
    return True


def _try_lock(path: Path) -> bool:
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        json.dump({"pid": os.getpid(), "host": socket.gethostname(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    return True


@contextmanager
def folder_lock(folder: Path):
    """Hold ``<folder>/.lock`` while computing into the folder (see the module docstring).

    Raises:
        SystemExit: another live process holds the lock.
    """
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ".lock"
    if not _try_lock(path):
        try:
            holder = json.loads(path.read_text())
        except (OSError, ValueError):
            holder = {}
        stale = holder.get("host") == socket.gethostname() and not _alive(int(holder.get("pid", -1)))
        if not stale:
            raise SystemExit(f"{folder} is being computed by another process (pid {holder.get('pid')} on "
                             f"{holder.get('host')}, since {holder.get('started')}). Wait for it, or if it is not "
                             f"running any more, delete {path}")
        path.unlink(missing_ok=True)
        if not _try_lock(path):
            raise SystemExit(f"{folder}: another process took the lock at the same moment; rerun")
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------------------------- stages
class Stage:
    """One cached stage result: ``<root>/cache/<name>/<key>/``.

    Attributes:
        name: stage name (the cache sub-folder).
        spec: everything the result depends on.
        key: ``fingerprint(spec)``.
        dir: the stage's folder.
    """

    def __init__(self, root: Path, name: str, spec: dict):
        self.name, self.spec, self.key = name, spec, fingerprint(spec)
        self.dir = Path(root) / "cache" / name / self.key

    @property
    def done(self) -> bool:
        return (self.dir / "done.json").exists()

    def finish(self, extra: dict | None = None) -> None:
        """Mark the stage complete (written last), with the spec and the provenance of the code."""
        save_json(self.dir / "done.json", {"stage": self.name, "key": self.key, "spec": self.spec,
                                           "provenance": provenance(), **(extra or {})})

    def info(self) -> dict:
        """The content of ``done.json``."""
        return json.loads((self.dir / "done.json").read_text())

    def lock(self):
        """``with stage.lock():`` while computing the stage (``folder_lock``)."""
        return folder_lock(self.dir)

    def reset(self) -> None:
        """Remove a stage's folder (e.g. features that were deleted after use and are needed again)."""
        shutil.rmtree(self.dir, ignore_errors=True)


class ShardManifest:
    """Resumable shards in a folder: ``shard_<j>/`` plus ``manifest.jsonl`` listing the finished ones."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.path = self.folder / "manifest.jsonl"

    def entries(self) -> list[dict]:
        """One dict per finished shard, in the order they finished."""
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def done(self) -> set[int]:
        """Indices of the finished shards."""
        return {e["shard"] for e in self.entries()}

    def add(self, shard: int, **info) -> None:
        """Record a finished shard (after its files are written)."""
        self.folder.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps({"shard": shard, **info}) + "\n")
