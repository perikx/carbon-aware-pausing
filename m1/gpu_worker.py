"""GPU-only entrypoint: attest each granted Pod, then use the unchanged workload."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import signal
import time
import traceback
from .gpu_runtime import collect_profile, read_frozen, write_once
from .worker import log, work


def attest(root: Path, uid: str, state: dict, contract_hash: str) -> None:
    if state["config"]["device"] != "cuda":
        raise ValueError("GPU entrypoint cannot run a CPU contract")
    contract = read_frozen(root / "gpu-contract.json", contract_hash)
    if contract["profile"]["environment"] != state["expected_contract"]["environment"]:
        raise ValueError("GPU profile differs from the frozen M1 run contract")
    profile = collect_profile()
    if profile != contract["profile"]:
        raise ValueError("GPU UUID/driver/build/code/settings differ from the independent probe")
    write_once(root / f"gpu-{uid}.json", {"uid": uid, "epoch": state["epoch"],
        "observed_at": time.time(), "contract_sha256": contract_hash, "profile": profile})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--uid", default=os.environ.get("POD_UID"))
    parser.add_argument("--contract-sha256", required=True)
    args = parser.parse_args()
    if not args.uid:
        parser.error("POD_UID is required")
    def terminate(*_):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, terminate)
    try:
        work(args.root, args.uid,
             before_train=lambda state: attest(args.root, args.uid, state, args.contract_sha256))
    except Exception:
        log(args.root, args.uid, "error", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
