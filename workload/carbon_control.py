"""Forecast decisions around the existing ResNet checkpoint/exit/resume path."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import time
import sys

# The Uni Pod mounts workload/ and m1/ read-only beside each other.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m1.carbon import Policy, feasible_resume, plan
from m1.storage import atomic_json


def start(args, log):
    mode = args.carbon_mode
    if args.carbon_policy is None:
        if args.carbon_deadline is not None or mode != "d-vorsichtig":
            raise ValueError("--carbon-deadline/--carbon-mode requires --carbon-policy")
        return None
    if mode == "start-only" and args.resume:
        raise ValueError("start-only does not support --resume")
    if args.stop_at is not None:
        raise ValueError("fixed stop and forecast policy are mutually exclusive")
    policy = Policy(**json.loads(args.carbon_policy.read_text()))
    now = time.time()
    if args.carbon_deadline is None or not now < args.carbon_deadline < now + 86400:
        raise ValueError("forecast run needs an absolute deadline within 24 hours")
    path = args.out / "carbon-state.json"
    contract = {"policy": asdict(policy), "deadline": args.carbon_deadline, "steps": args.steps,
                "mode": mode}
    if path.exists():
        state = json.loads(path.read_text())
        if {"mode": "d-vorsichtig", **state["contract"]} != contract:
            raise ValueError("forecast run contract changed")
        if args.resume:
            pause = state.get("pause")
            if not pause or not pause.get("checkpoint_sha256") or pause.get("aborted"):
                raise ValueError("no committed forecast checkpoint to resume")
            if hashlib.sha256((args.out / "ckpt.pt").read_bytes()).hexdigest() != pause["checkpoint_sha256"]:
                raise ValueError("forecast checkpoint checksum mismatch")
        elif state.get("pause"):
            raise ValueError("forecast run requires --resume")
    else:
        if args.resume:
            raise ValueError("missing forecast run state")
        # The start-only arm never pauses, so its start must not count on a later pause.
        planner = replace(policy, joint_start=False) if mode == "start-only" else policy
        decision = plan(planner, now=now, deadline=args.carbon_deadline, remaining_steps=args.steps, starting=True)
        state = {"contract": contract, "released_at": now,
                 "start_at": decision.get("resume_at", now), "decisions": [decision]}
        state["next_check"] = state["start_at"] + policy.slot_seconds
        atomic_json(path, state)
    target = state["pause"]["resume_at"] if args.resume else state["start_at"]
    log("carbon_wait", until=target)
    while time.time() < target:
        time.sleep(min(1, max(0, target - time.time())))
    if time.time() >= args.carbon_deadline:
        raise RuntimeError("absolute carbon deadline expired")
    return policy, path, state


def expire(control) -> None:
    if time.time() >= control[2]["contract"]["deadline"]:
        raise RuntimeError("absolute carbon deadline expired")


def check(control, step, log) -> bool:
    if control is None:
        return False
    policy, path, state = control
    expire(control)
    if state["contract"].get("mode", "d-vorsichtig") == "start-only":
        return False
    now = time.time()
    if (state.get("pause") or now < state["next_check"] or step == 0
            or step >= state["contract"]["steps"]):
        return False
    decision = plan(policy, now=now, deadline=state["contract"]["deadline"],
                    remaining_steps=state["contract"]["steps"] - step)
    state["decisions"].append(decision)
    state["next_check"] = now + policy.slot_seconds
    if decision["action"] == "pause":
        state["pause"] = {**decision, "step": step}
    atomic_json(path, state)
    log("carbon_decision", **decision)
    return decision["action"] == "pause"


def committed(control, checkpoint: Path, step: int, log) -> bool:
    """Confirm the checkpoint, or abort the only pause if its fixed resume no longer fits."""
    policy, path, state = control
    pause = state["pause"]
    pause["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if not feasible_resume(policy, now=time.time(), resume_at=pause["resume_at"],
                           deadline=state["contract"]["deadline"],
                           remaining_steps=state["contract"]["steps"] - step):
        pause.update(aborted=True, aborted_at=time.time())
        log("carbon_pause_aborted", step=step, resume_at=pause["resume_at"])
    atomic_json(path, state)
    return not pause.get("aborted")
