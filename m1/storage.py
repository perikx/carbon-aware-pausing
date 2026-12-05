"""Durable single-node POSIX storage. Not an NFS/distributed-lock protocol."""
from __future__ import annotations
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Callable


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".write-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        fsync_dir(path.parent)
    finally:
        if os.path.exists(name):
            os.unlink(name)


@contextlib.contextmanager
def lock(path: Path, *, blocking: bool = True):
    """The lock inode is permanent: never replace or unlink it during a run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class Store:
    """All trainer/controller state transitions serialize through one durable file."""
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "control.json"
        self.lock_path = self.root / "control.lock"

    def create(self, value: dict) -> dict:
        with lock(self.lock_path):
            if not self.path.exists():
                atomic_json(self.path, value)
            return json.loads(self.path.read_text())

    def read(self) -> dict:
        with lock(self.lock_path):
            return json.loads(self.path.read_text())

    def change(self, edit: Callable[[dict], None]) -> dict:
        with lock(self.lock_path):
            value = json.loads(self.path.read_text())
            original = canonical(value)
            immutable = {key: canonical(value[key]) for key in
                         ("run_id", "config", "deadline", "pause_at", "pause_seconds", "request_id", "recovery_policy", "expected_contract", "carbon_policy", "carbon_start_at", "carbon_pause")
                         if key in value}
            old_epoch = value.get("epoch", 0)
            old_failure = canonical(value.get("failure"))
            old_phase = value.get("phase")
            edit(value)
            if any(canonical(value.get(key)) != saved for key, saved in immutable.items()):
                raise ValueError("immutable run contract changed")
            if value.get("epoch", 0) < old_epoch:
                raise ValueError("attempt epoch cannot decrease")
            if old_failure != b"null" and canonical(value.get("failure")) != old_failure:
                raise ValueError("failure intent cannot change")
            if old_phase in ("COMPLETED", "FAILED") and canonical(value) != original:
                raise ValueError("terminal record cannot change")
            if canonical(value) != original:
                atomic_json(self.path, value)
            return value
