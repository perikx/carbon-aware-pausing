"""Pinned GPU attestation and local POSIX checks; never a CPU fallback.

Only collect_profile touches CUDA. Validation, contracts and controller imports
remain usable in a CPU-only Python 3.13.5 / PyTorch 2.10.0 environment.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import importlib.metadata
import uuid as uuidlib
import re
import subprocess
import time

import torch

from .storage import canonical, digest, fsync_dir
from .training import Config, code_id, environment
from .validation import make_contract

TORCH_BUILD = "2.10.0+cu128"
CUDA_RUNTIME = "12.8"
PYTHON_VERSION = "3.13.5"
# Conservative pilot floor: CUDA 12.8 Update 1 toolkit driver, not a claim that
# CUDA minor-version compatibility always requires this version.
MIN_DRIVER = (570, 124, 6)
LOCAL_FILESYSTEMS = {"ext4", "xfs", "btrfs"}
SHA = re.compile(r"[0-9a-f]{40}")
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")


def write_once(path: Path, value: object) -> str:
    """Create-only AND atomic: a polling reader never sees an empty or partial file.

    The bytes are written and fsynced under a temporary name first, then
    hard-linked to the final name. link() fails if that name exists, so an
    existing file is never replaced (unlike rename).
    """
    data = canonical(value)
    temporary = path.parent / f".write-{uuidlib.uuid4().hex}"
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)
    fsync_dir(path.parent)
    return digest(data)


def read_frozen(path: Path, expected_hash: str) -> dict:
    if path.is_symlink() or path.stat().st_size > 1024 * 1024:
        raise ValueError("unsafe GPU contract file")
    data = path.read_bytes()
    if digest(data) != expected_hash:
        raise ValueError("GPU contract changed after the pre-training probe")
    return json.loads(data)


def local_filesystem(path: Path, *, mountinfo: str | None = None) -> dict:
    """Inspect the effective mount, not just a user's assertion that it is local."""
    target = path.resolve(strict=True)
    text = Path("/proc/self/mountinfo").read_text() if mountinfo is None else mountinfo
    candidates = []
    for index, line in enumerate(text.splitlines()):
        before, after = line.split(" - ", 1)
        fields = before.split()
        mount = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4]))
        if target == mount or mount in target.parents:
            candidates.append((len(mount.parts), index, str(mount), after.split()[0]))
    if not candidates:
        raise ValueError("cannot identify the backing filesystem")
    # Deepest mountpoint wins. Mounts stacked on the same mountpoint are listed
    # in mount order, so the last-listed one is effective (never alphabetical).
    _, _, mount, kind = max(candidates)
    if kind not in LOCAL_FILESYSTEMS:
        raise ValueError(f"unsupported storage {kind}: require local ext4/xfs/btrfs; no NFS/overlay/tmpfs")
    return {"filesystem": kind, "mountpoint": mount}


def _driver_tuple(value: str) -> tuple[int, ...]:
    if not isinstance(value, str) or not re.fullmatch(r"\d+(?:\.\d+){1,3}", value):
        raise ValueError("unknown or malformed NVIDIA driver version")
    return tuple(map(int, value.split(".")))


def validate_profile(profile: dict, *, expected_code: str, source_commit: str) -> dict:
    """Pure CPU validation of a separately measured profile; no checkpoint input."""
    if not isinstance(profile, dict) or profile.get("schema") != 1:
        raise ValueError("invalid GPU profile schema")
    if profile.get("cuda_operation") != {"device": "cuda:0", "matmul_exact": True}:
        raise ValueError("no confirmed CUDA matrix operation; CPU is not a GPU result")
    if profile.get("code_sha256") != expected_code or profile.get("source_commit") != source_commit:
        raise ValueError("worker image and controller code identity differ")
    if not isinstance(source_commit, str) or not SHA.fullmatch(source_commit):
        raise ValueError("source commit must be a full Git SHA")
    env = profile.get("environment", {})
    if (env.get("torch") != TORCH_BUILD or env.get("python") != PYTHON_VERSION
            or env.get("cuda") != CUDA_RUNTIME or env.get("device") != "cuda"
            or env.get("cuda_rng_devices") != 1):
        raise ValueError("wrong GPU runtime: require Python 3.13.5, torch 2.10.0+cu128, CUDA 12.8 and one GPU")
    make_contract(Config(device="cuda"), expected_environment=env)
    gpu = profile.get("gpu", {})
    if not isinstance(gpu.get("uuid"), str) or not GPU_UUID.fullmatch(gpu["uuid"]):
        raise ValueError("physical GPU UUID unknown or MIG device: dedicated full GPU required")
    if not isinstance(gpu.get("name"), str) or not gpu["name"]:
        raise ValueError("GPU model unknown")
    if _driver_tuple(gpu.get("driver")) < MIN_DRIVER:
        raise ValueError("pilot requires NVIDIA Linux driver >= 570.124.06; do not install drivers from the container")
    if profile.get("determinism") != {"algorithms": True, "threads": 1,
            "cudnn_benchmark": False, "matmul_tf32": False, "cudnn_tf32": False,
            "cublas_workspace_config": ":4096:8"}:
        raise ValueError("wrong deterministic runtime settings")
    return env


def collect_profile() -> dict:
    """Run inside the actual worker image. Unknown metadata is never invented."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in worker image; CPU fallback prohibited")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one visible CUDA GPU is required")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG must be :4096:8 before CUDA initialization")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    props = torch.cuda.get_device_properties(0)
    raw_uuid = getattr(props, "uuid", None)
    raw_bytes = getattr(raw_uuid, "bytes", None)
    # PyTorch v2.10.0 exposes _CUuuid.bytes as 16 unsigned bytes. Format
    # those measured bytes, rather than relying on an undocumented str prefix.
    uuid = ("GPU-" + str(uuidlib.UUID(bytes=bytes(raw_bytes)))) if raw_bytes is not None and len(raw_bytes) == 16 else None
    # PyTorch's device properties expose the CUDA physical GPU UUID. Do not
    # substitute device ordinal 0 or select an unrelated nvidia-smi GPU.
    if not isinstance(uuid, str) or not GPU_UUID.fullmatch(uuid):
        raise RuntimeError(f"physical GPU UUID unavailable from PyTorch ({uuid!r})")
    result = subprocess.run(["nvidia-smi", "-i", uuid,
        "--query-gpu=uuid,name,driver_version", "--format=csv,noheader,nounits"],
        text=True, capture_output=True, timeout=10, check=True)
    rows = list(csv.reader(result.stdout.strip().splitlines()))
    if len(rows) != 1 or len(rows[0]) != 3:
        raise RuntimeError("nvidia-smi did not identify exactly the PyTorch-selected GPU")
    smi_uuid, _, driver = (part.strip() for part in rows[0])
    if smi_uuid.lower() != uuid.lower():
        raise RuntimeError("PyTorch and nvidia-smi GPU identity mismatch")
    left = torch.ones((4, 4), dtype=torch.float32, device="cuda:0")
    product = left @ left
    torch.cuda.synchronize()
    if product.device.type != "cuda" or not torch.equal(product.cpu(), torch.full((4, 4), 4.0)):
        raise RuntimeError("CUDA matrix operation failed")
    profile = {"schema": 1, "source_commit": os.environ.get("M1_SOURCE_COMMIT"),
        "code_sha256": code_id(), "environment": environment(Config(device="cuda")),
        "gpu": {"uuid": uuid, "name": props.name, "driver": driver,
                "capability": [props.major, props.minor], "total_memory": props.total_memory},
        "cuda_operation": {"device": str(product.device), "matmul_exact": True},
        "packages": {d.metadata["Name"]: d.version for d in sorted(
            importlib.metadata.distributions(), key=lambda d: d.metadata["Name"].lower())},
        "cudnn_version": torch.backends.cudnn.version(),
        "compiled_architectures": torch.cuda.get_arch_list(),
        "determinism": {"algorithms": torch.are_deterministic_algorithms_enabled(),
            "threads": torch.get_num_threads(), "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}}
    validate_profile(profile, expected_code=code_id(), source_commit=profile["source_commit"])
    return profile


def wait_file(path: Path, until: float) -> dict:
    while time.monotonic() < until:
        if path.exists():
            return json.loads(path.read_text())
        time.sleep(0.05)
    raise TimeoutError("timed out waiting for " + path.name)
