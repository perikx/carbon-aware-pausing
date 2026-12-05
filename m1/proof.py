"""Run fresh worker processes and independently compare the resulting evidence."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import platform
import time
import torch
from . import checkpoint
from .backend import ProcessBackend
from .controller import Controller
from .protocol import initial
from .storage import Store, atomic_json
from .training import Config, code_id


def run_local(root: Path, pause_at: int | None, *, crash_at: str | None = None) -> dict:
    if root.exists():
        raise FileExistsError("use a fresh run directory")
    store = Store(root)
    store.create(initial(Config(), pause_at=pause_at, pause_seconds=0.1, deadline=time.time() + 90))
    backend = ProcessBackend(root)
    controller = Controller(store, backend)
    reconstructed = False
    until = time.monotonic() + 100
    try:
        while time.monotonic() < until:
            phase = controller.tick()
            if crash_at == phase and not reconstructed:
                # Unit/in-process controller reconstruction only, not a process-crash claim.
                controller = Controller(Store(root), backend)
                reconstructed = True
            if phase in ("COMPLETED", "FAILED"):
                if phase == "FAILED":
                    raise AssertionError(store.read()["failure"])
                break
            time.sleep(0.02)
        else:
            raise TimeoutError("local run exceeded 100 seconds")
    finally:
        backend.close()
    state = store.read()
    atomic_json(root / "processes.json", {"pids": {uid: p.pid for uid, p in backend.processes.items()},
                                         "exits": backend.exits})
    return state


def updates(root: Path) -> list[dict]:
    result = []
    for path in root.glob("worker-*.jsonl"):
        for line in path.read_text().splitlines():
            event = json.loads(line)
            if event["event"] == "update":
                result.append({k: event[k] for k in ("step", "positions", "sample_ids", "loss", "lr")})
    return sorted(result, key=lambda item: item["step"])


def compare(reference_root: Path, resumed_root: Path) -> dict:
    reference, resumed = Store(reference_root).read(), Store(resumed_root).read()
    if reference["phase"] != "COMPLETED" or resumed["phase"] != "COMPLETED":
        raise AssertionError("both runs must have verified platform completion")
    a = checkpoint.load(reference_root, reference["final"], reference["run_id"])
    b = checkpoint.load(resumed_root, resumed["final"], resumed["run_id"])
    def assert_same(left, right, path="state"):
        # Separate comparator from the implementation's training.equal helper.
        if isinstance(left, torch.Tensor):
            if not isinstance(right, torch.Tensor) or left.dtype != right.dtype or left.shape != right.shape or not torch.equal(left, right):
                raise AssertionError("tensor differs: " + path)
        elif isinstance(left, dict):
            if not isinstance(right, dict) or set(left) != set(right):
                raise AssertionError("mapping differs: " + path)
            for key in left:
                assert_same(left[key], right[key], path + "/" + str(key))
        elif isinstance(left, (tuple, list)):
            if type(left) is not type(right) or len(left) != len(right):
                raise AssertionError("sequence differs: " + path)
            for i, (x, y) in enumerate(zip(left, right)):
                assert_same(x, y, path + "/" + str(i))
        elif type(left) is not type(right) or left != right:
            raise AssertionError("scalar differs: " + path)
    assert_same(a, b)
    left, right = updates(reference_root), updates(resumed_root)
    n, batch = resumed["config"]["steps"], resumed["config"]["batch_size"]
    if left != right or [v["step"] for v in right] != list(range(1, n + 1)):
        raise AssertionError("update sequence differs or contains missing/duplicate steps")
    # Positions are derived from the step counter, so this only restates the
    # step check above; it is no independent evidence of data identity.
    if [p for v in right for p in v["positions"]] != list(range(n * batch)):
        raise AssertionError("logical data positions differ")
    # Data identity: the sample IDs each update actually consumed must be the
    # persisted data plan at those positions (log and checkpoint cross-checked).
    plan = b["plan"].tolist()
    if any(v["sample_ids"] != [plan[p] for p in v["positions"]] for v in right):
        raise AssertionError("consumed sample IDs differ from the checkpointed data plan")
    attempts = resumed["attempts"]
    pause = resumed["ack"]["step"] if resumed.get("carbon_policy") and resumed["pause_count"] else resumed["pause_at"]
    if pause is not None:
        if (len(attempts) != 2 or attempts[0]["uid"] == attempts[1]["uid"]
                or [a["start_step"] for a in attempts] != [0, pause]
                or [a["epoch"] for a in attempts] != [1, 2] or resumed["pause_count"] != 1):
            raise AssertionError("not exactly two distinct, correctly fenced attempts")
        history = [event["to"] for event in resumed["history"]]
        required = ["READY", "ACCEPTED", "SUSPENDING", "SUSPENDED", "RESUMING"]
        if sorted(history.index(p) for p in required) != [history.index(p) for p in required]:
            raise AssertionError("protocol order differs")
    def count_tensors(value):
        if isinstance(value, torch.Tensor):
            return 1
        if isinstance(value, dict):
            return sum(map(count_tensors, value.values()))
        if isinstance(value, (list, tuple)):
            return sum(map(count_tensors, value))
        return 0
    return {"state_exact": True, "updates_exact": True, "tensor_count": count_tensors(a),
            "updates": n, "logical_positions": n * batch, "pause_at": pause, "attempts": attempts}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pauses", type=int, nargs="+", default=[1, 8, 13, 31])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory must not exist")
    args.output.mkdir(parents=True)
    run_local(args.output / "reference", None)
    results = []
    for pause in args.pauses:
        root = args.output / f"pause-{pause}"
        run_local(root, pause)
        results.append(compare(args.output / "reference", root))
    report = {"backend": "real_local_processes_NOT_Kubernetes", "code_sha256": code_id(),
              "python": platform.python_version(), "torch": str(torch.__version__),
              "cuda_available": torch.cuda.is_available(), "results": results}
    atomic_json(args.output / "result.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
