"""External best-effort GPU power sampler; missing readings are never zero energy."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
from .storage import atomic_json, canonical


def parse_power(text: str) -> list[dict]:
    rows = []
    for row in csv.reader(text.splitlines()):
        if len(row) != 2:
            raise ValueError("expected UUID and board-power columns")
        value = None
        try:
            candidate = float(row[1].strip())
            if math.isfinite(candidate) and candidate >= 0:
                value = candidate
        except ValueError:
            pass
        rows.append({"uuid": row[0].strip(), "power_w": value})
    return rows


def integrate(samples: list[dict], uuid: str, max_gap_seconds: float = 2.0) -> dict:
    energy, covered = 0.0, 0.0
    for left, right in zip(samples, samples[1:]):
        dt = (right["monotonic_ns"] - left["monotonic_ns"]) / 1e9
        if dt <= 0:
            raise ValueError("timestamps must increase")
        a = next((d["power_w"] for d in left["devices"] if d["uuid"] == uuid), None)
        b = next((d["power_w"] for d in right["devices"] if d["uuid"] == uuid), None)
        if a is None or b is None or dt > max_gap_seconds:
            continue
        energy += (a + b) * 0.5 * dt / 3_600_000
        covered += dt
    total = (samples[-1]["monotonic_ns"] - samples[0]["monotonic_ns"]) / 1e9 if len(samples) > 1 else 0
    return {"gpu_uuid": uuid, "covered_energy_kwh": energy if covered else None,
            "covered_seconds": covered, "observed_seconds": total,
            "coverage": covered / total if total else 0,
            "boundary": "GPU_BOARD_ONLY_NOT_WHOLE_NODE"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--interval", type=float, default=1)
    args = parser.parse_args()
    if not 0 < args.seconds <= 3600 or not 0.1 <= args.interval <= 60:
        parser.error("invalid duration/interval")
    if args.output.exists():
        parser.error("output exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    samples, until = [], time.monotonic() + args.seconds
    with args.output.open("x") as stream:
        while time.monotonic() < until:
            event = {"utc": time.time(), "monotonic_ns": time.monotonic_ns(), "devices": [], "error": None}
            try:
                if shutil.which("nvidia-smi") is None:
                    raise RuntimeError("nvidia-smi unavailable")
                completed = subprocess.run(["nvidia-smi", "--query-gpu=uuid,power.draw", "--format=csv,noheader,nounits"],
                                           capture_output=True, text=True, timeout=5, check=True)
                event["devices"] = parse_power(completed.stdout)
            except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
                event["error"] = str(exc)
            event["query_end_monotonic_ns"] = time.monotonic_ns()
            samples.append(event)
            stream.write(canonical(event).decode() + "\n")
            stream.flush()
            time.sleep(args.interval)
    devices = sorted({d["uuid"] for sample in samples for d in sample["devices"]})
    atomic_json(args.output.with_suffix(".summary.json"), {
        "samples": len(samples), "errors": sum(s["error"] is not None for s in samples),
        "devices": [integrate(samples, uuid, max_gap_seconds=2 * args.interval + 0.5) for uuid in devices],
        "whole_node_energy": None, "carbon_result": None})


if __name__ == "__main__":
    main()
