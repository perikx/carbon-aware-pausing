"""Context-bound Kubernetes adapter with create-only, UID-preconditioned ownership.

The existing M1 backend/controller protocol is reused. Only deployment,
attestation, bounded kubectl calls and safe evidence capture are added here.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import re
import subprocess
import time
from .backend import KubernetesBackend
from .errors import ConflictError, PermanentBackendError, RetryableBackendError
from .gpu_runtime import GPU_UUID
from .storage import atomic_json, lock

LABEL = "ba-gpu-series"
NAME = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
IMAGE = re.compile(r"[^\s@]+@sha256:[0-9a-f]{64}")


@dataclass(frozen=True)
class Settings:
    context: str
    node: str
    namespace: str
    image: str
    controller_root: str
    host_root: str
    pv: str
    claim: str = "state"
    runtime_class: str | None = None
    uid: int = 1000
    gid: int = 1000
    probe_seconds: int = 180
    case_seconds: int = 300
    cleanup_seconds: int = 90
    expected_gpu_uuid: str | None = None

    def __post_init__(self):
        if self.expected_gpu_uuid is not None and (not isinstance(self.expected_gpu_uuid, str) or not GPU_UUID.fullmatch(self.expected_gpu_uuid)):
            raise ValueError("expected_gpu_uuid must be a physical GPU UUID")
        if not isinstance(self.context, str) or not self.context or self.context.startswith("-") or any(c.isspace() for c in self.context):
            raise ValueError("an explicit, valid Kubernetes context is required")
        for value in (self.namespace, self.pv, self.claim):
            if not isinstance(value, str) or not NAME.fullmatch(value):
                raise ValueError("invalid Kubernetes resource name")
        if not isinstance(self.node, str) or not re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,252}", self.node):
            raise ValueError("invalid Node name")
        if self.runtime_class is not None and (not isinstance(self.runtime_class, str) or not NAME.fullmatch(self.runtime_class)):
            raise ValueError("invalid RuntimeClass")
        if not isinstance(self.image, str) or not IMAGE.fullmatch(self.image):
            raise ValueError("image must be an immutable repository@sha256:manifest-digest, not a tag")
        for value in (self.controller_root, self.host_root):
            if not isinstance(value, str) or not Path(value).is_absolute() or ".." in Path(value).parts or value == "/":
                raise ValueError("explicit absolute local storage roots required")
        if type(self.uid) is not int or self.uid <= 0 or type(self.gid) is not int or self.gid < 0:
            raise ValueError("a non-root worker UID and valid GID are required")
        for value in (self.probe_seconds, self.case_seconds, self.cleanup_seconds):
            if type(value) is not int or not 30 <= value <= 1800:
                raise ValueError("timeouts must be finite integers in 30..1800 seconds")


class Registry:
    """Separate append/update journal: no write can precede its ownership intent."""
    def __init__(self, root: Path, series: str):
        self.root, self.series = root, series
        self.path = root / "resources.json"

    def read(self) -> list[dict]:
        return json.loads(self.path.read_text()) if self.path.exists() else []

    def record(self, entry: dict) -> None:
        with lock(self.root / "resources.lock", blocking=False):
            entries = self.read()
            key = (entry["kind"], entry["name"])
            old = next((e for e in entries if (e["kind"], e["name"]) == key), None)
            if old is None:
                entries.append(entry)
            else:
                if old.get("uid") and entry.get("uid") != old["uid"]:
                    raise PermanentBackendError("registered resource UID cannot change")
                old.update(entry)
            atomic_json(self.path, entries)

    def entry(self, kind: str, name: str) -> dict | None:
        return next((e for e in self.read() if e["kind"] == kind and e["name"] == name), None)


class Kube:
    def __init__(self, settings: Settings, *, registry: Registry | None = None,
                 cluster_uid: str | None = None, node_uid: str | None = None, audit: Path | None = None):
        self.settings, self.registry = settings, registry
        self.cluster_uid, self.node_uid, self.audit = cluster_uid, node_uid, audit

    def _request(self, *args: str, body=None, timeout: float = 20) -> str:
        command = ["kubectl", "--context", self.settings.context,
                   "--request-timeout=10s", "--namespace", self.settings.namespace, *args]
        started = time.monotonic()
        outcome = "unavailable"
        try:
            result = subprocess.run(command, input=json.dumps(body) if body is not None else None,
                text=True, capture_output=True, timeout=timeout, check=False)
            outcome = str(result.returncode)
            if args[:2] == ("auth", "can-i") and result.returncode == 1 and result.stdout.strip() == "no":
                return "no"
            if result.returncode:
                # Do not put exec-auth output, kubeconfig or possible credentials
                # from stderr into an evidence archive.
                reason = next((v for v in ("Forbidden", "Unauthorized", "AlreadyExists", "NotFound", "Conflict")
                               if v in result.stderr), "API request failed")
                kind = (ConflictError if reason == "Conflict"
                        else PermanentBackendError if reason in ("Forbidden", "Unauthorized", "AlreadyExists")
                        else RetryableBackendError)
                raise kind(f"kubectl {args[0]}: {reason} (exit {result.returncode}; authentication output not archived)")
            return result.stdout
        except FileNotFoundError as exc:
            raise PermanentBackendError("kubectl is missing") from exc
        except subprocess.TimeoutExpired as exc:
            outcome = "timeout"
            raise RetryableBackendError("bounded kubectl request timed out") from exc
        finally:
            if self.audit is not None:
                with self.audit.open("a") as stream:
                    stream.write(json.dumps({"at": time.time(), "context": self.settings.context,
                        "verb": args[0], "resource": args[1] if len(args) > 1 else None,
                        "seconds": time.monotonic() - started, "outcome": outcome}) + "\n")

    def guard(self) -> None:
        if self.cluster_uid is not None:
            current = json.loads(self._request("get", "namespace", "kube-system", "-o", "json"))
            if current["metadata"]["uid"] != self.cluster_uid:
                raise PermanentBackendError("Kubernetes context now points at a different cluster")

        if self.node_uid is not None:
            node = json.loads(self._request("get", "node", self.settings.node, "-o", "json"))
            if node["metadata"]["uid"] != self.node_uid:
                raise PermanentBackendError("selected Kubernetes Node has been replaced")
        ns = self.registry.entry("Namespace", self.settings.namespace) if self.registry else None
        if ns and ns.get("uid"):
            raw = self._request("get", "namespace", self.settings.namespace, "--ignore-not-found", "-o", "json")
            if raw.strip():
                meta = json.loads(raw)["metadata"]
                if meta["uid"] != ns["uid"] or meta.get("labels", {}).get(LABEL) != self.registry.series:
                    raise PermanentBackendError("owned namespace UID/label changed")

    def call(self, *args: str, body=None) -> str:
        if args[0] in ("create", "patch", "delete", "replace", "apply"):
            self.guard()
        return self._request(*args, body=body)

    def get(self, kind: str, name: str | None = None) -> dict | None:
        args = ["get", kind] + ([name, "--ignore-not-found"] if name else []) + ["-o", "json"]
        raw = self.call(*args)
        return json.loads(raw) if raw.strip() else None

    def create(self, manifest: dict) -> dict:
        if self.registry is None:
            raise PermanentBackendError("read-only inventory cannot create resources")
        kind, meta = manifest["kind"], manifest["metadata"]
        if meta.get("labels", {}).get(LABEL) != self.registry.series:
            raise PermanentBackendError("missing series ownership label")
        if self.registry.entry(kind, meta["name"]) is not None:
            raise PermanentBackendError("resource name already journalled; no adoption or recreation")
        entry = {"kind": kind, "name": meta["name"], "namespace": meta.get("namespace"),
                 "uid": None, "status": "create_intent"}
        self.registry.record(entry)
        created = json.loads(self.call("create", "-f", "-", "-o", "json", body=manifest))
        entry.update(uid=created["metadata"]["uid"], status="created")
        self.registry.record(entry)
        return created

    def delete_owned(self, entry: dict, until: float) -> dict:
        if not entry.get("uid"):
            return {**entry, "cleanup": "unconfirmed", "detail": "create result unknown; not deleting by name"}
        current = self.get(entry["kind"], entry["name"])
        if current is None:
            return {**entry, "cleanup": "absent"}
        meta = current["metadata"]
        if (meta["uid"] != entry["uid"] or self.registry is None
                or meta.get("labels", {}).get(LABEL) != self.registry.series):
            return {**entry, "cleanup": "unconfirmed", "detail": "ownership/UID mismatch; not deleted"}
        paths = {"Job": f"/apis/batch/v1/namespaces/{self.settings.namespace}/jobs/",
                 "Pod": f"/api/v1/namespaces/{self.settings.namespace}/pods/",
                 "PersistentVolumeClaim": f"/api/v1/namespaces/{self.settings.namespace}/persistentvolumeclaims/",
                 "PersistentVolume": "/api/v1/persistentvolumes/",
                 "Namespace": "/api/v1/namespaces/"}
        options = {"apiVersion": "v1", "kind": "DeleteOptions",
            "preconditions": {"uid": entry["uid"], "resourceVersion": meta["resourceVersion"]},
            "propagationPolicy": "Foreground", "gracePeriodSeconds": 10}
        # --raw + -f - sends DeleteOptions, so a name-reuse race cannot delete a
        # different object. No --force, grace=0, or bulk namespace deletion.
        try:
            self.call("delete", "--raw", paths[entry["kind"]] + entry["name"], "-f", "-", body=options)
        except ConflictError:
            # 409: a status update after our read changed resourceVersion (e.g. the
            # PV turning Released once its PVC is gone). Re-read, re-check
            # ownership, and retry once with the UID precondition alone; it still
            # cannot delete a different object that reuses the name.
            current = self.get(entry["kind"], entry["name"])
            if current is None:
                return {**entry, "cleanup": "absent"}
            meta = current["metadata"]
            if meta["uid"] != entry["uid"]:
                return {**entry, "cleanup": "absent", "detail": "original UID gone; replacement untouched"}
            if meta.get("labels", {}).get(LABEL) != self.registry.series:
                return {**entry, "cleanup": "unconfirmed", "detail": "ownership/UID mismatch; not deleted"}
            self.call("delete", "--raw", paths[entry["kind"]] + entry["name"], "-f", "-",
                      body={**options, "preconditions": {"uid": entry["uid"]}})
        while time.monotonic() < until:
            current = self.get(entry["kind"], entry["name"])
            if current is None:
                return {**entry, "cleanup": "deleted"}
            if current["metadata"]["uid"] != entry["uid"]:
                return {**entry, "cleanup": "absent", "detail": "original UID gone; replacement untouched"}
            time.sleep(0.2)
        return {**entry, "cleanup": "unconfirmed", "detail": "deletion not confirmed before cleanup deadline"}


def pod_evidence(pod: dict) -> dict:
    """Allowlist projection: never persist env, service-account tokens or secrets."""
    meta, spec, status = pod["metadata"], pod.get("spec", {}), pod.get("status", {})
    containers = [{k: c[k] for k in ("name", "image", "imageID", "state", "restartCount") if k in c}
                  for c in status.get("containerStatuses", []) if c.get("name") == "trainer"]
    return {"uid": meta["uid"], "name": meta["name"], "node": spec.get("nodeName"),
            "phase": status.get("phase"), "deletionTimestamp": meta.get("deletionTimestamp"),
            "ownerReferences": meta.get("ownerReferences", []), "containers": containers}


def image_identity(pod: dict) -> str | None:
    entries = [c for c in pod.get("status", {}).get("containerStatuses", []) if c.get("name") == "trainer"]
    return entries[0].get("imageID") or None if len(entries) == 1 else None


def storage_resources(s: Settings, series: str, host_series: str, hostname: str) -> list[dict]:
    def meta(name, namespaced=False):
        return {"name": name, "labels": {LABEL: series}, **({"namespace": s.namespace} if namespaced else {})}
    return [
        {"apiVersion": "v1", "kind": "Namespace", "metadata": meta(s.namespace)},
        {"apiVersion": "v1", "kind": "PersistentVolume", "metadata": meta(s.pv),
         "spec": {"capacity": {"storage": "1Gi"}, "volumeMode": "Filesystem", "accessModes": ["ReadWriteOnce"],
            "persistentVolumeReclaimPolicy": "Retain", "storageClassName": "",
            "claimRef": {"namespace": s.namespace, "name": s.claim},
            "local": {"path": host_series},
            "nodeAffinity": {"required": {"nodeSelectorTerms": [{"matchExpressions": [
                {"key": "kubernetes.io/hostname", "operator": "In", "values": [hostname]}],
                "matchFields": [{"key": "metadata.name", "operator": "In", "values": [s.node]}]}]}}}},
        {"apiVersion": "v1", "kind": "PersistentVolumeClaim", "metadata": meta(s.claim, True),
         "spec": {"accessModes": ["ReadWriteOnce"], "volumeMode": "Filesystem", "storageClassName": "",
                  "volumeName": s.pv, "resources": {"requests": {"storage": "1Gi"}}}}]


def bind_pod(spec: dict, s: Settings, hostname: str) -> None:
    spec["nodeSelector"] = {"kubernetes.io/hostname": hostname}
    spec["affinity"] = {"nodeAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": {
        "nodeSelectorTerms": [{"matchFields": [{"key": "metadata.name", "operator": "In", "values": [s.node]}]}]}}}
    if s.runtime_class:
        spec["runtimeClassName"] = s.runtime_class
    spec["securityContext"]["seccompProfile"] = {"type": "RuntimeDefault"}
    spec["containers"][0]["resources"]["requests"]["nvidia.com/gpu"] = "1"


class GPUBackend(KubernetesBackend):
    def __init__(self, kube: Kube, root: Path, frozen: dict, contract_hash: str):
        s = kube.settings
        self.kube, self.root, self.frozen, self.contract_hash = kube, root, frozen, contract_hash
        self.last_pods = []
        super().__init__(namespace=s.namespace, job_name=frozen["job"], image=s.image,
            claim=s.claim, node=frozen["hostname"], worker_root="/data/" + root.name,
            gpu=True, uid=s.uid, gid=s.gid)

    def kubectl(self, *args, body=None):
        if args[0] == "create":
            try:
                return json.dumps(self.kube.create(body))
            except RetryableBackendError as exc:
                # The create intent is journalled without a UID; the Job may exist
                # with its acknowledgement lost. A retry could neither recreate it
                # (already journalled) nor adopt it (no confirmed UID), so this is
                # final, not a retryable backend error.
                raise PermanentBackendError("GPU Job create unconfirmed (journalled without UID); "
                                            "no retry or adoption: " + str(exc)) from exc
        raw = self.kube.call(*args, body=body)
        if args[:2] == ("get", "pods"):
            self.last_pods = json.loads(raw)["items"]
            for pod in self.last_pods:
                if pod["metadata"].get("labels", {}).get(LABEL) == self.kube.registry.series:
                    atomic_json(self.root / ("pod-" + pod["metadata"]["uid"] + ".json"), pod_evidence(pod))
        return raw

    def job(self, state):
        job = super().job(state)
        if job is not None:
            entry = self.kube.registry.entry("Job", self.job_name)
            if not entry or entry.get("uid") != job["metadata"]["uid"]:
                raise PermanentBackendError("GPU Job has no confirmed creation UID; refusing adoption")
            expected = self.manifest(state)["spec"]["template"]["spec"]
            actual = job["spec"]["template"]["spec"]
            for key in ("nodeSelector", "affinity", "runtimeClassName", "volumes", "securityContext", "automountServiceAccountToken"):
                if actual.get(key) != expected.get(key):
                    raise PermanentBackendError("GPU Job deployment changed: " + key)
            if len(actual.get("containers", [])) != 1 or actual.get("initContainers"):
                raise PermanentBackendError("GPU Job must contain only the planned trainer")
            trainer = next((c for c in actual.get("containers", []) if c["name"] == "trainer"), {})
            target = expected["containers"][0]
            for key in ("image", "command", "resources", "volumeMounts", "securityContext"):
                if trainer.get(key) != target.get(key):
                    raise PermanentBackendError("GPU worker deployment changed: " + key)
        return job

    def manifest(self, state):
        manifest = super().manifest(state)
        manifest["metadata"]["labels"][LABEL] = self.kube.registry.series
        manifest["spec"]["template"]["metadata"]["labels"][LABEL] = self.kube.registry.series
        spec = manifest["spec"]["template"]["spec"]
        bind_pod(spec, self.kube.settings, self.frozen["hostname"])
        spec["activeDeadlineSeconds"] = self.kube.settings.case_seconds + 30
        spec["containers"][0]["command"] = ["python", "-m", "m1.gpu_worker", "--root", self.worker_root,
                                                "--contract-sha256", self.contract_hash]
        return manifest

    def observe(self, state):
        observation = super().observe(state)
        with (self.root / "observations.jsonl").open("a") as stream:
            stream.write(json.dumps({"at": time.time(), "phase": state["phase"],
                "job_uid": observation.job_uid, "active": observation.active,
                "suspended": observation.suspended, "succeeded": observation.succeeded,
                "pod_uids": [p["metadata"]["uid"] for p in self.last_pods]}) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        pending_identity = False
        for pod in self.last_pods:
            if pod["metadata"].get("labels", {}).get("ba-run") != state["run_id"]:
                continue
            if pod.get("spec", {}).get("nodeName") not in (None, self.kube.settings.node):
                raise PermanentBackendError("GPU Pod ran on an unexpected Node")
            identity = image_identity(pod)
            if identity and identity != self.frozen["image_id"]:
                raise PermanentBackendError("GPU Pod imageID differs from the separate probe")
            if pod["metadata"]["uid"] in observation.active and not identity:
                pending_identity = True
        # Count duplicate Pods normally. A sole not-yet-started Pod receives no
        # trainer grant until Kubernetes reports its actual immutable imageID.
        if pending_identity and len(observation.active) == 1 and state["phase"] in ("STARTING", "RESUMING"):
            return replace(observation, active=[])
        return observation

    def suspend(self, state):
        # A suspended Job deletes the old Pod. Preserve its logs BEFORE that.
        if state["phase"] == "SUSPENDING":
            for pod in self.last_pods:
                if pod["metadata"]["uid"] in {a["uid"] for a in state.get("attempts", [])}:
                    capture_log(self.kube, pod, self.root)
        super().suspend(state)


def capture_log(kube: Kube, pod: dict, root: Path) -> None:
    uid = pod["metadata"]["uid"]
    try:
        text = kube.call("logs", pod["metadata"]["name"], "-c", "trainer", "--limit-bytes=1048576", "--timestamps=true")
        (root / f"pod-{uid}.log").write_text(text)
    except (PermanentBackendError, RetryableBackendError) as exc:
        atomic_json(root / f"pod-{uid}-log-error.json", {"error": str(exc)})
