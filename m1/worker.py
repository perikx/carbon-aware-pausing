"""Trainer entrypoint. A grant AND the shared POSIX writer lock precede initialization."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import re
import signal
import time
import traceback
from typing import Callable
from . import checkpoint
from .protocol import expire_ready, owns, ready, transition, fail
from .storage import Store, canonical, lock
from .training import Config, Trainer, equal
from .validation import require_run_contract


def log(root: Path, uid: str, event: str, **fields) -> None:
    payload = {"event": event, "uid": uid, "utc": time.time(),
               "monotonic_ns": time.monotonic_ns(), **fields}
    with (root / f"worker-{uid}.jsonl").open("ab") as stream:
        stream.write(canonical(payload) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def publish_validated(store: Store, trainer: Trainer, uid: str, epoch: int,
                      name: str, run_id: str, expected: dict, *, final: bool = False) -> dict:
    """No checkpoint reference or manifest may be published before semantic validation."""
    saved = trainer.snapshot()
    try:
        trainer.validate(saved, expected_contract=expected, require_final=final)
    except (ValueError, TypeError, RuntimeError) as exc:
        def invalid(current):
            if owns(current, uid, epoch):
                fail(current, "worker checkpoint validation: " + str(exc), time.time(),
                     code="evidence_invalid")
        store.change(invalid)
        raise
    return checkpoint.save(store.root, name, run_id, saved)


def work(root: Path, uid: str, *, before_train: Callable[[dict], None] | None = None) -> None:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", uid):
        raise ValueError("invalid attempt UID")
    store = Store(root)
    log(root, uid, "waiting_for_grant")
    while True:
        state = store.read()
        if state["phase"] in ("FAILING", "FAILED", "COMPLETED") or time.time() >= state["deadline"]:
            raise RuntimeError("run stopped or deadline expired before grant")
        if state["grant"] == uid and state["phase"] in ("STARTING", "RESUMING"):
            break
        time.sleep(0.05)
    epoch = state["epoch"]
    with lock(root / "trainer.lock", blocking=False):
        state = store.read()
        if not owns(state, uid, epoch) or state["phase"] not in ("STARTING", "RESUMING"):
            raise RuntimeError("grant changed before initialization")
        expected_contract = require_run_contract(state)
        if before_train is not None:
            before_train(state)  # still under the UID grant and exclusive trainer lock
            state = store.read()
            if (not owns(state, uid, epoch) or state["phase"] not in ("STARTING", "RESUMING")
                    or time.time() >= state["deadline"]):
                raise RuntimeError("grant/deadline changed during pre-training attestation")
            require_run_contract(state)
        trainer = Trainer(Config(**state["config"]))
        if not equal(trainer.contract, expected_contract):
            raise ValueError("worker runtime differs from the predeclared run contract")
        resumed = state["phase"] == "RESUMING"
        if resumed:
            trainer.restore(checkpoint.load(root, state["checkpoint"], state["run_id"]))
            expected_step = state["ack"]["step"] if state.get("carbon_policy") else state["pause_at"]
            if trainer.step != expected_step:
                raise ValueError("resume step differs from accepted checkpoint")
        log(root, uid, "restored" if resumed else "initialized", epoch=epoch, step=trainer.step,
            pid=os.getpid(), checkpoint=state["checkpoint"] if resumed else None)
        def started(current):
            if not owns(current, uid, epoch) or current["phase"] != state["phase"]:
                raise RuntimeError("stale attempt start")
            current["attempts"].append({"uid": uid, "epoch": epoch, "start_step": trainer.step})
            if resumed:
                current["pause_count"] = 1
            if current.get("carbon_policy"):
                current["progress"] = {"step": trainer.step, "at": time.time()}
            transition(current, "RUNNING", time.time())
        store.change(started)
        while trainer.step < trainer.config.steps:
            state = store.read()
            if time.time() >= state["deadline"]:
                raise RuntimeError("absolute deadline expired")
            if not owns(state, uid, epoch):
                raise RuntimeError("attempt lost its grant")
            phase = state["phase"]
            if phase in ("FAILING", "FAILED", "COMPLETED"):
                raise RuntimeError("terminal/stop intent")
            if phase == "READY":
                store.change(lambda current: expire_ready(current, now=time.time()))
                time.sleep(0.05)
                continue
            if phase in ("ACCEPTED", "SUSPENDING", "SUSPENDED"):
                time.sleep(0.05)  # accepted barriers have no local expiry
                continue
            carbon_due = state.get("carbon_policy") and phase == "REQUESTED" and trainer.step > 0
            pause_due = (not state["pause_count"] and not state["pause_aborted"] and
                         (carbon_due or (state["pause_at"] is not None and trainer.step >= state["pause_at"])))
            if pause_due:
                if phase == "RUNNING":
                    time.sleep(0.05)
                    continue
                if phase != "REQUESTED":
                    raise RuntimeError("invalid phase at checkpoint boundary")
                log(root, uid, "checkpoint_begin", step=trainer.step)
                ref = publish_validated(store, trainer, uid, epoch, state["request_id"],
                                        state["run_id"], expected_contract)
                log(root, uid, "checkpoint_committed", step=trainer.step, checkpoint=ref)
                store.change(lambda current: ready(current, uid=uid, epoch=epoch,
                             request_id=state["request_id"], reference=ref, step=trainer.step,
                             now=time.time()))
                continue
            if phase not in ("RUNNING", "REQUESTED"):
                raise RuntimeError("attempt cannot advance in phase " + phase)
            log(root, uid, "update", **trainer.update())
            if state.get("carbon_policy"):
                store.change(lambda current: current.update(progress={"step": trainer.step, "at": time.time()}))
        final = publish_validated(store, trainer, uid, epoch, "final-" + uid,
                                  state["run_id"], expected_contract, final=True)
        def finished(current):
            # A request can arrive during the final update. There is no work left to shift.
            if owns(current, uid, epoch) and current.get("carbon_policy") and current["phase"] == "REQUESTED":
                transition(current, "RUNNING", time.time(), pause_aborted=True)
            if not owns(current, uid, epoch) or current["phase"] != "RUNNING":
                raise RuntimeError("stale completion")
            current["final"] = final
            current["trainer_finished_at"] = time.time()
        store.change(finished)
        log(root, uid, "finished", step=trainer.step)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--uid", default=os.environ.get("POD_UID"))
    args = parser.parse_args()
    if not args.uid:
        parser.error("POD_UID or --uid is required")
    # Suspended Pods must not count as successful completions of the Job.
    def terminate(*_):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, terminate)
    try:
        work(args.root, args.uid)
    except Exception:
        log(args.root, args.uid, "error", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
