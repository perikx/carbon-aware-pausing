"""Process and real Kubernetes transports. kubectl is invoked without a shell."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time
import threading
import uuid
from .storage import atomic_json
from .errors import PermanentBackendError, ResourceLostError, RetryableBackendError


@dataclass
class Observation:
    job_uid: str
    active: list[str] = field(default_factory=list)
    suspended: bool = False
    succeeded: bool = False
    completed_at: float | None = None
    failed: bool = False
    # completed_at is reserved for a platform timestamp, never a local poll time.
    completion_earliest_at: float | None = None
    completion_latest_at: float | None = None
    observed_at: float | None = None
    completion_source: str = "platform"


@dataclass
class CleanupObservation:
    active: list[str] = field(default_factory=list)
    blocked: bool = False
    detail: str = ""


class ProcessBackend:
    """Local integration harness, explicitly NOT a Kubernetes emulator."""
    def __init__(self, root: Path):
        self.root = root
        self.uid = uuid.uuid4().hex
        self.processes = {}
        self.exits = {}
        self.suspended = False
        self.started = False
        self.exit_records = {}
        self._monitors = {}
        self._monitor_errors = {}
        self._started_at = {}
        self._mutex = threading.Lock()

    def _watch_exit(self, uid: str, process: subprocess.Popen) -> None:
        code = process.wait()
        latest = time.time()  # wait-return upper bound, NOT exact kernel exit time
        with self._mutex:
            earliest = self._started_at[uid]  # conservative launch-time lower bound
        record = {"uid": uid, "pid": process.pid, "returncode": code,
                  "earliest_at": earliest, "latest_at": latest,
                  "source": "process_wait_bounds"}
        try:
            atomic_json(self.root / f"exit-{uid}.json", record)
        except OSError as exc:
            with self._mutex:
                self._monitor_errors[uid] = str(exc)
            return
        with self._mutex:
            self.exit_records[uid] = record

    def _start(self, uid: str, command: list[str]) -> None:
        self._started_at[uid] = time.time()
        with (self.root / f"process-{uid}.log").open("wb") as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        self.processes[uid] = process
        monitor = threading.Thread(target=self._watch_exit, args=(uid, process), daemon=True)
        self._monitors[uid] = monitor
        monitor.start()

    def observe(self, state: dict) -> Observation:
        active, success, failed = [], False, False
        earliest, latest = None, None
        for uid, process in self.processes.items():
            checked_at = time.time()
            code = process.poll()
            if code is None:
                active.append(uid)
                # poll(None) can also mean a concurrent wait owns Popen's lock.
                # It is NOT a fresh proof that the child is still alive.
                continue
            with self._mutex:
                record = self.exit_records.get(uid)
                error = self._monitor_errors.get(uid)
            if error:
                raise RetryableBackendError("exit evidence unavailable: " + error)
            if uid in self._monitors and record is None:
                active.append(uid)  # exit has not yet been durably acknowledged
                continue
            if uid not in self.exits:
                # Unmonitored/injected children have no independent completion time.
                # Their first observation provides only an upper bound.
                self.exits[uid] = (code, record["latest_at"] if record else checked_at)
        if self.processes:
            last = next(reversed(self.processes))
            if last in self.exits:
                code, latest = self.exits[last]
                with self._mutex:
                    record = self.exit_records.get(last)
                earliest = record["earliest_at"] if record else None
                success = code == 0
                failed = code != 0 and not self.suspended
        return Observation(self.uid, active, self.suspended, success, None, failed,
                           earliest, latest, time.time(), "process_wait_bounds")

    def run(self, state: dict) -> None:
        observation = self.observe(state)
        self.suspended = False
        if observation.active or observation.succeeded:
            return
        # A dead unexpected process is never silently replaced.
        if self.started and state["phase"] != "RESUMING":
            return
        uid = uuid.uuid4().hex
        self._start(uid, [sys.executable, "-m", "m1.worker", "--root", str(self.root), "--uid", uid])
        self.started = True

    def suspend(self, state: dict) -> None:
        self.suspended = True
        for process in self.processes.values():
            if process.poll() is None:
                process.terminate()

    def close(self) -> None:
        for process in self.processes.values():
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        for monitor in self._monitors.values():
            monitor.join(timeout=5)

    def cleanup(self, state: dict) -> CleanupObservation:
        self.suspend(state)
        return CleanupObservation(self.observe(state).active)


class KubernetesBackend:
    """Single-node, externally mounted PVC; no auto-install or unowned-resource adoption."""
    def __init__(self, *, namespace: str, job_name: str, image: str, claim: str,
                 node: str, worker_root: str, gpu: bool = False, uid: int = 1000, gid: int = 1000,
                 context: str | None = None):
        self.namespace, self.job_name, self.image = namespace, job_name, image
        self.claim, self.node, self.worker_root, self.gpu = claim, node, worker_root, gpu
        if uid <= 0 or gid < 0:
            raise ValueError("the Kubernetes worker must run as a non-root user")
        self.uid, self.gid = uid, gid
        if context is not None and (not isinstance(context, str) or not context
                                    or context.startswith("-") or any(c.isspace() for c in context)):
            raise ValueError("invalid Kubernetes context")
        # Pinned: a later kubeconfig context switch cannot redirect this run's calls.
        self.context = context

    @staticmethod
    def current_context() -> str:
        """Resolve the kubeconfig's current context once, so the caller can pin it."""
        try:
            result = subprocess.run(["kubectl", "config", "current-context"],
                                    text=True, capture_output=True, timeout=20, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise PermanentBackendError("cannot resolve the current kubectl context") from exc
        context = result.stdout.strip()
        if result.returncode or not context:
            raise PermanentBackendError("no current kubectl context to pin")
        return context

    def kubectl(self, *args: str, body: dict | list | None = None) -> str:
        pinned = ["--context", self.context] if self.context else []
        try:
            result = subprocess.run(["kubectl", *pinned, "--request-timeout=10s", "-n", self.namespace, *args],
                                    input=json.dumps(body) if body is not None else None,
                                    text=True, capture_output=True, timeout=20, check=False)
        except subprocess.TimeoutExpired as exc:
            raise RetryableBackendError(f"kubectl {args[0]} timed out") from exc
        except FileNotFoundError as exc:
            raise PermanentBackendError("kubectl executable is missing") from exc
        except OSError as exc:
            raise RetryableBackendError(f"kubectl launch failed: {exc}") from exc
        if result.returncode:
            raise RetryableBackendError(f"kubectl {args[0]} failed: {result.stderr.strip()}")
        return result.stdout

    def job(self, state: dict) -> dict | None:
        raw = self.kubectl("get", "job", self.job_name, "--ignore-not-found", "-o", "json")
        if not raw.strip():
            if state.get("job_uid"):
                raise ResourceLostError("owned Job disappeared; automatic recreation prohibited")
            return None
        job = json.loads(raw)
        if job["metadata"].get("labels", {}).get("ba-run") != state["run_id"]:
            raise PermanentBackendError("refusing unowned Job")
        if state.get("job_uid") and job["metadata"]["uid"] != state["job_uid"]:
            raise PermanentBackendError("Job UID changed")
        return job

    def manifest(self, state: dict) -> dict:
        limits = {"cpu": "1", "memory": "1Gi"}
        if self.gpu:
            # CUDA context + cuBLAS need well over 1Gi host RAM: the resumed pod
            # was OOMKilled on an RTX 5090 (driver 615) with 1Gi.
            limits["memory"] = "4Gi"
            limits["nvidia.com/gpu"] = "1"
        return {"apiVersion": "batch/v1", "kind": "Job",
                "metadata": {"name": self.job_name, "namespace": self.namespace,
                             "labels": {"ba-run": state["run_id"]}},
                "spec": {"suspend": False, "parallelism": 1, "completions": 1,
                         "backoffLimit": 0,
                         "podFailurePolicy": {"rules": [
                             {"action": "Ignore", "onExitCodes": {
                                 "containerName": "trainer", "operator": "In", "values": [143]}}]},
                         "template": {"metadata": {"labels": {"ba-run": state["run_id"]}},
                             "spec": {"restartPolicy": "Never", "automountServiceAccountToken": False,
                                      "terminationGracePeriodSeconds": 10,
                                      "nodeSelector": {"kubernetes.io/hostname": self.node},
                                      "securityContext": {"runAsUser": self.uid, "runAsGroup": self.gid,
                                                          "fsGroup": self.gid, "runAsNonRoot": True},
                                      "containers": [{"name": "trainer", "image": self.image,
                                          "imagePullPolicy": "IfNotPresent",
                                          "command": ["python", "-m", "m1.worker", "--root", self.worker_root],
                                          "env": [{"name": "POD_UID", "valueFrom": {"fieldRef": {"fieldPath": "metadata.uid"}}},
                                                  {"name": "CUBLAS_WORKSPACE_CONFIG", "value": ":4096:8"}],
                                          "resources": {"requests": {"cpu": "250m", "memory": "256Mi"}, "limits": limits},
                                          "securityContext": {"allowPrivilegeEscalation": False,
                                                              "capabilities": {"drop": ["ALL"]}},
                                          "volumeMounts": [{"name": "state", "mountPath": "/data"}]}],
                                      "volumes": [{"name": "state", "persistentVolumeClaim": {"claimName": self.claim}}]}}}}

    def observe(self, state: dict) -> Observation:
        job = self.job(state)
        if job is None:
            return Observation("")
        pods = json.loads(self.kubectl("get", "pods", "-l", "ba-run=" + state["run_id"], "-o", "json"))["items"]
        active = []
        for pod in pods:
            if not any(owner.get("uid") == job["metadata"]["uid"] for owner in pod["metadata"].get("ownerReferences", [])):
                raise PermanentBackendError("unowned Pod carries this run label")
            if pod.get("status", {}).get("phase") not in ("Succeeded", "Failed"):
                active.append(pod["metadata"]["uid"])
        status = job.get("status", {})
        conditions = {c["type"] for c in status.get("conditions", []) if c.get("status") == "True"}
        completed = status.get("completionTime")
        # completionTime has whole-second resolution and is truncated, so the real
        # completion lies in [t, t + 1). It is an interval, never an exact time:
        # a Job finishing at deadline + 0.6 s must not read as on time.
        second = datetime.fromisoformat(completed.replace("Z", "+00:00")).timestamp() if completed else None
        return Observation(job["metadata"]["uid"], active, job["spec"].get("suspend", False),
                           "Complete" in conditions, None,
                           bool({"Failed", "FailureTarget"} & conditions),
                           completion_earliest_at=second,
                           completion_latest_at=None if second is None else second + 1,
                           observed_at=time.time(), completion_source="kubernetes_completionTime")

    def set_suspend(self, state: dict, value: bool) -> None:
        job = self.job(state)
        if job is None:
            if value:
                return
            self.kubectl("create", "-f", "-", body=self.manifest(state))
            return
        if job["spec"].get("suspend", False) == value:
            return
        patch = [{"op": "test", "path": "/metadata/uid", "value": job["metadata"]["uid"]},
                 {"op": "test", "path": "/metadata/resourceVersion", "value": job["metadata"]["resourceVersion"]},
                 {"op": "add", "path": "/spec/suspend", "value": value}]
        self.kubectl("patch", "job", self.job_name, "--type=json", "-p", json.dumps(patch))

    def run(self, state: dict) -> None:
        self.set_suspend(state, False)

    def suspend(self, state: dict) -> None:
        self.set_suspend(state, True)

    def cleanup(self, state: dict) -> CleanupObservation:
        """Inspect orphans independently of Job existence; never delete/adopt by name.

        Cooperating workers see the durable failure and stop. Existing owned Jobs
        are suspended with UID/version preconditions. Unknown writers need manual
        cleanup; their absence is never inferred from a missing Job.
        """
        detail = ""
        try:
            job = self.job(state)
        except (ResourceLostError, PermanentBackendError) as exc:
            job = None
            detail = str(exc)
        if job is not None:
            self.suspend(state)
        raw = self.kubectl("get", "pods", "-o", "json")
        pods = json.loads(raw)["items"]
        known = {state.get("grant")} | {a["uid"] for a in state.get("attempts", [])}
        active, unknown = [], []
        for pod in pods:
            metadata = pod["metadata"]
            owned = metadata["uid"] in known or any(
                owner.get("uid") == state.get("job_uid") and state.get("job_uid")
                for owner in metadata.get("ownerReferences", []))
            if pod.get("status", {}).get("phase") in ("Succeeded", "Failed"):
                continue
            if owned:
                active.append(metadata["uid"])
            elif metadata.get("labels", {}).get("ba-run") == state["run_id"]:
                unknown.append(metadata["uid"])
        if unknown:
            detail += "; unowned run-labelled Pods: " + ",".join(unknown)
        return CleanupObservation(active, bool(unknown), detail)
