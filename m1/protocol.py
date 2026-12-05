"""Persistent single-pause checkpoint handshake; carbon decisions live in carbon.py."""
from __future__ import annotations
from dataclasses import asdict
import math
import time
import uuid
from .training import Config
from .validation import make_contract
from .carbon import Policy

TERMINAL = {"COMPLETED", "FAILED"}
RECOVERY_POLICY = {"retry_seconds": 30.0, "retry_attempts": 150,
                   "cleanup_seconds": 30.0, "cleanup_attempts": 150}


def transition(state: dict, phase: str, now: float, **fields) -> None:
    old = state["phase"]
    if old in TERMINAL and phase != old:
        raise ValueError("terminal outcome cannot change")
    state.update(fields)
    state["phase"] = phase
    if phase != old:
        state["history"].append({"from": old, "to": phase, "at": now})


def initial(config: Config, *, pause_at: int | None, pause_seconds: float,
            deadline: float, run_id: str | None = None,
            expected_environment: dict | None = None, carbon_policy: dict | None = None) -> dict:
    now = time.time()
    if pause_at is not None and (type(pause_at) is not int or not 0 < pause_at < config.steps):
        raise ValueError("pause must be inside training")
    if carbon_policy is not None:
        carbon_policy = asdict(Policy(**carbon_policy))
        if pause_at is not None:
            raise ValueError("manual and forecast pause policies are mutually exclusive")
    if (not math.isfinite(pause_seconds) or not 0 <= pause_seconds <= 3600
            or not math.isfinite(deadline) or not now < deadline < now + 86400):
        raise ValueError("invalid pause/deadline")
    return {"schema": 2, "expected_contract": make_contract(config, expected_environment=expected_environment),
            "run_id": run_id or uuid.uuid4().hex, "config": asdict(config),
            "deadline": deadline, "pause_at": pause_at, "pause_seconds": pause_seconds,
            "request_id": uuid.uuid4().hex if pause_at is not None or carbon_policy is not None else None,
            "carbon_policy": carbon_policy,
            "pause_count": 0, "pause_aborted": False, "phase": "NEW", "epoch": 0,
            "grant": None, "checkpoint": None, "final": None, "history": [],
            "attempts": [], "failure": None, "job_uid": None,
            "outcome": None, "cleanup": None, "retries": {},
            "recovery_policy": dict(RECOVERY_POLICY)}


def owns(state: dict, uid: str, epoch: int) -> bool:
    return state["grant"] == uid and state["epoch"] == epoch


def ready(state: dict, *, uid: str, epoch: int, request_id: str,
          reference: dict, step: int, now: float, timeout: float = 30) -> None:
    valid_step = (type(step) is int and 0 < step < state["config"]["steps"]
                  if state.get("carbon_policy") else step == state["pause_at"])
    if (state["phase"] != "REQUESTED" or not owns(state, uid, epoch)
            or request_id != state["request_id"] or not valid_step):
        raise ValueError("stale or mismatching checkpoint acknowledgement")
    transition(state, "READY", now, checkpoint=reference,
               ack={"uid": uid, "epoch": epoch, "request_id": request_id, "step": step},
               ready_expires=now + timeout)


def accept(state: dict, *, now: float) -> bool:
    if state["phase"] != "READY" or now >= min(state["ready_expires"], state["deadline"]):
        return False
    ack = state["ack"]
    valid_step = (type(ack["step"]) is int and 0 < ack["step"] < state["config"]["steps"]
                  if state.get("carbon_policy") else ack["step"] == state["pause_at"])
    if (not owns(state, ack["uid"], ack["epoch"]) or ack["request_id"] != state["request_id"]
            or not valid_step):
        raise ValueError("invalid Ready identity")
    transition(state, "ACCEPTED", now)
    return True


def expire_ready(state: dict, *, now: float) -> bool:
    if state["phase"] == "READY" and now >= state["ready_expires"]:
        transition(state, "RUNNING", now, pause_aborted=True)
        return True
    return False


def fail(state: dict, reason: str, now: float, *, code: str = "run_failed") -> None:
    if state["phase"] in TERMINAL:
        return
    if state["failure"] is None:
        state["failure"] = {"reason": reason, "at": now}
        state["failure_code"] = code
        state["outcome"] = "failed"
        policy = state.get("recovery_policy", RECOVERY_POLICY)
        state["cleanup"] = {"status": "pending", "started_at": now,
                            "expires_at": now + policy["cleanup_seconds"],
                            "attempts": 0, "active": None, "detail": "not yet observed"}
    transition(state, "FAILING", now)
