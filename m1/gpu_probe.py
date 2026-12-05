"""Explicit GPU/storage probe Pod; handshake proves flock in BOTH directions."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import traceback
from .gpu_runtime import collect_profile, local_filesystem, wait_file, write_once
from .storage import lock


def probe_storage(root: Path, nonce: str, until: float) -> None:
    challenge = json.loads((root / "challenge.json").read_text())
    if challenge != {"nonce": nonce}:
        raise ValueError("host and Pod do not see the same challenge")
    blocked = False
    try:
        with lock(root / "host.lock", blocking=False):
            pass
    except BlockingIOError:
        blocked = True
    if not blocked:
        raise ValueError("host-held flock did not exclude the Pod")
    write_once(root / "host-blocked.json", {"nonce": nonce})
    while True:
        try:
            with lock(root / "host.lock", blocking=False):
                break
        except BlockingIOError:
            if time.monotonic() >= until:
                raise TimeoutError("host did not release the probe lock")
            time.sleep(0.05)
    with lock(root / "pod.lock", blocking=False):
        write_once(root / "pod-held.json", {"nonce": nonce})
        if wait_file(root / "host-ack.json", until) != {"nonce": nonce}:
            raise ValueError("host lock acknowledgement mismatched")
    write_once(root / "pod-released.json", {"nonce": nonce})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--nonce", required=True)
    parser.add_argument("--timeout", required=True, type=float)
    args = parser.parse_args()
    if not 30 <= args.timeout <= 1800:
        parser.error("probe timeout must be 30..1800 seconds")
    until = time.monotonic() + args.timeout
    try:
        filesystem = local_filesystem(args.root)
        probe_storage(args.root, args.nonce, until)
        profile = collect_profile()
        result = {"status": "passed", "nonce": args.nonce, "filesystem": filesystem,
                  "locks_both_directions": True, "profile": profile}
        write_once(args.root / "result.json", result)
        print(json.dumps(result, sort_keys=True), flush=True)
    except Exception:
        print(traceback.format_exc(), flush=True)
        raise


if __name__ == "__main__":
    main()
