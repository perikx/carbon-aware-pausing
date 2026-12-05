"""Manifest-last checkpoints on one POSIX filesystem, with read-back verification."""
from __future__ import annotations
import io
import json
import os
from pathlib import Path
import re
import tempfile
import torch
from .storage import canonical, digest, fsync_dir

MAX_BYTES = 64 * 1024 * 1024


def _folder(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,100}", name):
        raise ValueError("invalid checkpoint name")
    folder = root / "checkpoints" / name
    if folder.is_symlink() or folder.parent.is_symlink():
        raise ValueError("symlinks are not checkpoint storage")
    return folder


def save(root: Path, name: str, run_id: str, state: dict) -> dict:
    target = _folder(root, name)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError("checkpoints are immutable")
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=target.parent))
    with (staging / "state.pt").open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    payload = (staging / "state.pt").read_bytes()
    if len(payload) > MAX_BYTES:
        raise ValueError("pilot checkpoint exceeds size limit")
    manifest = {"schema": 1, "run_id": run_id, "step": state["step"],
                "contract": state["contract"], "payload": "state.pt",
                "bytes": len(payload), "sha256": digest(payload)}
    data = canonical(manifest)
    with (staging / "manifest.json").open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    fsync_dir(staging)
    os.rename(staging, target)
    fsync_dir(target.parent)
    reference = {"name": name, "manifest_sha256": digest(data)}
    load(root, reference, run_id)
    return reference


def load(root: Path, reference: dict, run_id: str) -> dict:
    if not isinstance(reference, dict) or set(reference) != {"name", "manifest_sha256"}:
        raise ValueError("invalid checkpoint reference")
    folder = _folder(root, reference["name"])
    manifest_path, payload_path = folder / "manifest.json", folder / "state.pt"
    if manifest_path.is_symlink() or payload_path.is_symlink():
        raise ValueError("checkpoint symlinks rejected")
    if manifest_path.stat().st_size > 1024 * 1024:
        raise ValueError("manifest too large")
    data = manifest_path.read_bytes()
    if digest(data) != reference["manifest_sha256"]:
        raise ValueError("manifest digest mismatch")
    manifest = json.loads(data)
    if (set(manifest) != {"schema", "run_id", "step", "contract", "payload", "bytes", "sha256"}
            or manifest["schema"] != 1 or manifest["run_id"] != run_id
            or manifest["payload"] != "state.pt"
            or type(manifest["bytes"]) is not int or not 0 < manifest["bytes"] <= MAX_BYTES):
        raise ValueError("manifest identity/schema mismatch")
    if payload_path.stat().st_size != manifest["bytes"]:
        raise ValueError("payload length mismatch")
    data = payload_path.read_bytes()
    if digest(data) != manifest["sha256"]:
        raise ValueError("payload digest mismatch")
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if (not isinstance(state, dict) or state.get("step") != manifest["step"]
            or state.get("contract") != manifest["contract"]):
        raise ValueError("manifest/payload mismatch")
    return state
