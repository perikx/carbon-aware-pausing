"""One serialized reconciler, durable intent before platform side effects."""
from __future__ import annotations
import argparse
import os
import math
import pickle
import subprocess
from pathlib import Path
import time
from . import checkpoint
from .carbon import Policy, feasible_resume, plan
from .backend import CleanupObservation, KubernetesBackend, Observation
from .protocol import RECOVERY_POLICY, TERMINAL, accept, fail, transition
from .errors import (EvidenceInvalid, EvidenceUnavailable, PermanentBackendError,
                     ResourceLostError, RetryableBackendError, WriterStillActive)
from .storage import Store, lock, canonical, digest
from .training import Config
from .validation import require_run_contract, validate_state


def completion_evidence(observation: Observation, deadline: float) -> dict:
    """Assess the deadline without inventing a precise local process exit time."""
    exact = observation.completed_at
    earliest, latest = observation.completion_earliest_at, observation.completion_latest_at
    for value in (exact, earliest, latest):
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            raise EvidenceInvalid("invalid completion timestamp")
    if earliest is not None and latest is not None and earliest > latest:
        raise EvidenceInvalid("reversed completion interval")
    if exact is not None:
        verdict = "met" if exact <= deadline else "late"
    elif latest is not None and latest <= deadline:
        verdict = "met"
    elif earliest is not None and earliest > deadline:
        verdict = "late"
    else:
        verdict = "unknown"
    return {"deadline_status": verdict, "completed_at": exact,
            "earliest_at": earliest, "latest_at": latest,
            "observed_at": observation.observed_at, "source": observation.completion_source}


class Controller:
    def __init__(self, store: Store, backend):
        self.store, self.backend = store, backend

    def move(self, expected: str, phase: str, **fields) -> dict:
        def edit(current):
            if current["phase"] == expected:
                transition(current, phase, time.time(), **fields)
        return self.store.change(edit)

    def _failure(self, reason: str, code: str) -> None:
        self.store.change(lambda current: fail(current, reason, time.time(), code=code))

    def _retry(self, category: str, error: Exception, code: str | None = None) -> None:
        now = time.time()
        def edit(current):
            if current["phase"] in TERMINAL or current["failure"] is not None:
                return
            policy = current.get("recovery_policy", RECOVERY_POLICY)
            retries = current.setdefault("retries", {})
            retry = retries.setdefault(category, {"first_seen_at": now, "attempts": 0,
                "expires_at": min(now + policy["retry_seconds"], current["deadline"])})
            retry["attempts"] += 1
            retry["last_error"] = str(error)
            if now >= retry["expires_at"] or retry["attempts"] >= policy["retry_attempts"]:
                fail(current, category + " unavailable within recovery budget: " + str(error),
                     now, code=code or category + "_unavailable")
        self.store.change(edit)

    def _load(self, reference: dict, run_id: str) -> dict:
        try:
            return checkpoint.load(self.store.root, reference, run_id)
        except (FileNotFoundError, ValueError, KeyError, TypeError, EOFError,
                pickle.UnpicklingError, RuntimeError) as exc:
            # A committed immutable local checkpoint cannot legitimately be half-published.
            raise EvidenceInvalid("published checkpoint invalid: " + str(exc)) from exc
        except OSError as exc:
            raise EvidenceUnavailable("checkpoint read unavailable: " + str(exc)) from exc

    def _carbon(self, state: dict, now: float, *, starting: bool = False) -> dict | None:
        policy = Policy(**state["carbon_policy"])
        if not starting and (state["pause_count"] or state["pause_aborted"]
                             or now < state.get("carbon_next_check", 0)):
            return None
        progress = state.get("progress")
        if not starting and (not progress or now - progress["at"] > policy.slot_seconds):
            return None
        steps = state["config"]["steps"] - (0 if starting else progress["step"])
        decision = plan(policy, now=now, deadline=state["deadline"], remaining_steps=steps, starting=starting)
        def record(current):
            current.setdefault("carbon_decisions", []).append(decision)
            current["carbon_next_check"] = now + policy.slot_seconds
            if starting:
                current["carbon_start_at"] = decision.get("resume_at", now)
                current["carbon_next_check"] = current["carbon_start_at"] + policy.slot_seconds
            elif decision["action"] == "pause" and current["phase"] == "RUNNING" and not current["final"]:
                current["carbon_pause"] = decision
                transition(current, "REQUESTED", now)
        self.store.change(record)
        return decision

    def _validate(self, payload: dict, run: dict, *, final: bool = False) -> None:
        try:
            expected = require_run_contract(run)
            validate_state(payload, Config(**run["config"]), expected, require_final=final)
        except (ValueError, TypeError, KeyError) as exc:
            raise EvidenceInvalid("training evidence invalid: " + str(exc)) from exc

    def _cleanup(self, state: dict) -> None:
        """Failure outcome is already durable. Cleanup has its own bounded status."""
        now = time.time()
        policy = state.get("recovery_policy", RECOVERY_POLICY)
        cleanup = state.get("cleanup")
        if cleanup is None:  # recover a failure written by the earlier M1 version
            self.store.change(lambda current: current.update(cleanup={"status": "pending",
                "started_at": current["failure"]["at"],
                "expires_at": current["failure"]["at"] + policy["cleanup_seconds"],
                "attempts": 0, "active": None, "detail": "not yet observed"}))
            state = self.store.read()
            cleanup = state["cleanup"]
        if now >= cleanup["expires_at"] or cleanup["attempts"] >= policy["cleanup_attempts"]:
            def exhausted(current):
                current["cleanup"]["status"] = "unconfirmed"
                transition(current, "FAILED", now)
            self.store.change(exhausted)
            return
        # Persist the attempt before API calls. Restarting cannot reset its budget.
        self.store.change(lambda current: current["cleanup"].update(attempts=cleanup["attempts"] + 1))
        confirmed, active, detail = False, None, ""
        try:
            if hasattr(self.backend, "cleanup"):
                observed = self.backend.cleanup(state)
            else:
                self.backend.suspend(state)
                observed = CleanupObservation(self.backend.observe(state).active)
            active, detail = observed.active, observed.detail
            if not active and not observed.blocked:
                try:
                    with lock(self.store.root / "trainer.lock", blocking=False):
                        confirmed = True
                except BlockingIOError:
                    detail = "; ".join(filter(None, [detail,
                        "trainer.lock still held: a writer may still be running"]))
        except (RuntimeError, OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
            detail = str(exc)
        def record(current):
            current["cleanup"].update(active=active, detail=detail, observed_at=time.time())
            if confirmed:
                current["cleanup"]["status"] = "confirmed"
                transition(current, "FAILED", time.time())
        self.store.change(record)

    def tick(self) -> str:
        # Serialize the whole read/observe/write/side-effect cycle across controllers.
        with lock(self.store.root / "controller.lock", blocking=False):
            try:
                self._tick()
            except ResourceLostError as exc:
                self._failure(str(exc), "owned_job_lost")
            except PermanentBackendError as exc:
                self._failure(str(exc), "backend_contract_broken")
            except EvidenceInvalid as exc:
                self._failure(str(exc), "evidence_invalid")
            except EvidenceUnavailable as exc:
                self._retry("evidence", exc)
            except WriterStillActive as exc:
                self._retry("writer_exit", exc, code="writer_still_active")
            except (RetryableBackendError, subprocess.TimeoutExpired) as exc:
                self._retry("backend", exc)
            else:
                state = self.store.read()
                if state.get("retries") and state["phase"] not in TERMINAL and state["failure"] is None:
                    self.store.change(lambda current: current.update(retries={}))
            return self.store.read()["phase"]

    def _tick(self) -> None:
        state = self.store.read()
        phase, now = state["phase"], time.time()
        if phase in TERMINAL:
            return
        # Failure handling must remain reachable even when the Job is missing.
        if state["failure"] is not None:
            self._cleanup(state)
            return
        try:
            require_run_contract(state)
        except ValueError as exc:
            raise EvidenceInvalid(str(exc)) from exc
        observation = self.backend.observe(state)  # API failure is NOT an empty observation
        # The trainer can publish Ready/final while an API read is in flight.
        state = self.store.read()
        phase, now = state["phase"], time.time()
        if phase in TERMINAL:
            return
        if state["job_uid"] and observation.job_uid != state["job_uid"]:
            raise PermanentBackendError("underlying Job identity changed")
        if state["failure"] is not None:
            self._cleanup(state)
            return
        if observation.succeeded:
            evidence = completion_evidence(observation, state["deadline"])
            self.store.change(lambda current: current.update(completion=evidence))
            verdict = evidence["deadline_status"]
            if verdict != "met":
                self._failure("completion time " + ("is late" if verdict == "late" else "is not classifiable"),
                              "completion_late" if verdict == "late" else "completion_time_unknown")
            elif not state["final"]:
                self._failure("successful execution has no final checkpoint reference", "evidence_invalid")
            else:
                final = self._load(state["final"], state["run_id"])
                self._validate(final, state, final=True)
                def complete(current):
                    # Validate the exact reference we mark complete, not an old
                    # checkpoint if publication changed while validation ran.
                    if (current["phase"] == phase and current["failure"] is None
                            and current["final"] == state["final"]
                            and current["expected_contract"] == state["expected_contract"]):
                        # An expired Ready aborts the planned pause: the training is
                        # complete and valid, but this run is no pause/resume result.
                        outcome = "completed_pause_aborted" if current["pause_aborted"] else "completed"
                        transition(current, "COMPLETED", time.time(), outcome=outcome, retries={},
                                   platform_completed_at=observation.completed_at,
                                   validation={"checkpoint": state["final"],
                                               "contract_sha256": digest(canonical(state["expected_contract"])),
                                               "validator": "m1-state-v2"})
                self.store.change(complete)
            return
        if now >= state["deadline"] or observation.failed:
            self.store.change(lambda current: fail(current,
                "deadline expired without verified platform completion" if now >= state["deadline"]
                else "underlying trainer failed", now))
            return
        if phase == "NEW":
            if state.get("carbon_policy"):
                if "carbon_start_at" not in state:
                    self._carbon(state, now, starting=True)
                    state = self.store.read()
                if now < state["carbon_start_at"]:
                    return
            self.move(phase, "STARTING")
            return
        if phase in ("STARTING", "RESUMING"):
            self.backend.run(state)
            observation = self.backend.observe(state)
            if observation.job_uid and not state["job_uid"]:
                self.store.change(lambda current: current.update(job_uid=observation.job_uid))
            if len(observation.active) > 1:
                self.store.change(lambda current: fail(current, "duplicate trainer attempts", now))
            elif observation.active:
                uid = observation.active[0]
                if state["grant"] is None:
                    if any(a["uid"] == uid for a in state["attempts"]):
                        raise RuntimeError("a resumed attempt must have a new UID")
                    self.move(phase, phase, grant=uid, epoch=state["epoch"] + 1)
                elif state["grant"] != uid:
                    self.store.change(lambda current: fail(current, "unexpected Pod replacement", now))
            return
        if phase == "ACCEPTED":
            self.move(phase, "SUSPENDING")
            return
        if phase == "SUSPENDING":
            self.backend.suspend(state)
            observed = self.backend.observe(state)
            if observed.suspended and not observed.active:
                # Shared-kernel lock is additional confirmation that the writer exited.
                try:
                    with lock(self.store.root / "trainer.lock", blocking=False):
                        resume_at = (state["carbon_pause"]["resume_at"] if state.get("carbon_policy")
                                     else time.time() + state["pause_seconds"])
                        self.move(phase, "SUSPENDED", resume_at=resume_at)
                except BlockingIOError as exc:
                    # The API shows no attempt, yet a writer holds the lock (e.g. a
                    # force-deleted Pod whose container still runs). This is not
                    # controller-lock contention: keep the persisted budget running.
                    raise WriterStillActive("trainer.lock still held although the platform "
                                            "reports no active attempt") from exc
            return
        if phase == "SUSPENDED":
            if now >= state["resume_at"]:
                self.move(phase, "RESUMING", grant=None)
            return
        if phase not in ("RUNNING", "REQUESTED", "READY"):
            raise RuntimeError("unknown phase: " + phase)
        if len(observation.active) != 1 or state["grant"] not in observation.active:
            # A worker may have just exited successfully: wait for platform completion.
            if not observation.active and state["final"]:
                return
            self.store.change(lambda current: fail(current, "lost or duplicate training attempt", now))
            return
        if phase == "RUNNING":
            if state.get("carbon_policy"):
                self._carbon(state, now)
            elif state["pause_at"] is not None and not state["pause_count"] and not state["pause_aborted"]:
                self.move(phase, "REQUESTED")
        elif phase == "READY":
            loaded = self._load(state["checkpoint"], state["run_id"])
            self._validate(loaded, state)
            expected_step = state["ack"]["step"] if state.get("carbon_policy") else state["pause_at"]
            if loaded["step"] != expected_step:
                raise EvidenceInvalid("checkpoint/acknowledgement mismatch")
            if state.get("carbon_policy"):
                if not feasible_resume(Policy(**state["carbon_policy"]), now=time.time(),
                                       resume_at=state["carbon_pause"]["resume_at"],
                                       deadline=state["deadline"],
                                       remaining_steps=state["config"]["steps"] - loaded["step"]):
                    self.move(phase, "RUNNING", pause_aborted=True)
                    return
            self.store.change(lambda current: accept(current, now=time.time()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--claim", required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--worker-root", required=True)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--crash-at", choices=["ACCEPTED", "SUSPENDING", "SUSPENDED", "RESUMING"])
    parser.add_argument("--context", help="kubectl context; default: the current context, "
                                          "resolved once at startup and pinned for every call")
    args = parser.parse_args()
    store = Store(args.root)
    if (store.read()["config"]["device"] == "cuda") != args.gpu:
        parser.error("--gpu must match the persisted device contract")
    try:
        context = args.context or KubernetesBackend.current_context()
    except PermanentBackendError as exc:
        parser.error(str(exc))
    backend = KubernetesBackend(namespace=args.namespace, job_name=args.job, image=args.image,
                                claim=args.claim, node=args.node, worker_root=args.worker_root, gpu=args.gpu,
                                uid=os.getuid(), gid=os.getgid(), context=context)
    print(f"kubectl context pinned: {context}", flush=True)
    controller = Controller(store, backend)
    lock_wait_started = None
    while True:
        try:
            phase = controller.tick()
            lock_wait_started = None
            print(phase, flush=True)
            if phase in TERMINAL:
                raise SystemExit(0 if phase == "COMPLETED" else 1)
            if phase == args.crash_at:
                os._exit(75)  # deliberate abrupt controller-process exit for the CI crash test
        except BlockingIOError as exc:
            # Another reconciler owns the lock. Do not mutate its state or wait forever.
            if lock_wait_started is None:
                lock_wait_started = time.monotonic()
            if time.monotonic() - lock_wait_started >= RECOVERY_POLICY["retry_seconds"]:
                raise SystemExit("controller lock remains occupied; no state was changed") from exc
            print(f"LOCK RETRY: {exc}", flush=True)
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            store.change(lambda current: fail(current, f"protocol validation: {exc}", time.time(),
                                              code="protocol_invalid"))
        except OSError as exc:
            # Control storage itself is unavailable: a durable failure cannot be claimed.
            raise SystemExit(f"control storage unavailable; cleanup unconfirmed: {exc}") from exc
        time.sleep(0.2)


if __name__ == "__main__":
    main()
