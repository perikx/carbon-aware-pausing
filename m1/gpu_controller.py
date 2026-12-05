"""CPU-capable controller process for the GPU pilot; uses M1's reconciler."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import time
from .controller import Controller
from .gpu_kube import GPUBackend, Kube, Registry, Settings
from .gpu_runtime import read_frozen
from .protocol import TERMINAL, fail
from .storage import Store


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--crash-at", choices=["ACCEPTED"])
    args = parser.parse_args()
    frozen = read_frozen(args.root / "gpu-contract.json", args.contract_sha256)
    series_root = Path(frozen["series_root"])
    if args.root.resolve().parent != series_root.resolve():
        parser.error("case must be a direct child of its recorded series directory")
    settings = Settings(**frozen["settings"])
    registry = Registry(series_root, frozen["series"])
    kube = Kube(settings, registry=registry, cluster_uid=frozen["cluster_uid"], node_uid=frozen["node_uid"],
                audit=args.root / "kubectl.jsonl")
    store = Store(args.root)
    if store.read()["config"]["device"] != "cuda":
        parser.error("GPU controller requires a frozen CUDA run")
    controller = Controller(store, GPUBackend(kube, args.root, frozen, args.contract_sha256))
    until = time.monotonic() + max(0, store.read()["deadline"] - time.time()) + settings.cleanup_seconds + 30
    lock_since = None
    while time.monotonic() < until:
        try:
            read_frozen(args.root / "gpu-contract.json", args.contract_sha256)
            phase = controller.tick()
            lock_since = None
            print(phase, flush=True)
            if phase in TERMINAL:
                raise SystemExit(0 if phase == "COMPLETED" else 1)
            if phase == args.crash_at:
                os._exit(75)  # an actual abrupt process exit, not reconstruction
        except BlockingIOError:
            lock_since = lock_since or time.monotonic()
            if time.monotonic() - lock_since > 30:
                raise SystemExit("controller/storage lock occupied; cleanup unconfirmed")
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            store.change(lambda current: fail(current, str(exc), time.time(), code="gpu_controller_invalid"))
        time.sleep(0.2)
    raise SystemExit("controller watchdog expired; outer launcher must verify cleanup")


if __name__ == "__main__":
    main()
