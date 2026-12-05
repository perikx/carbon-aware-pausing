"""Explicit, bounded Single-Node GPU function test on an EXISTING cluster.

No installers, host restarts, paid cloud provisioning or carbon policy. The
normal path is: inspect -> run --execute --dedicated-gpu. A separate probe
command is also available; run always makes its own fresh independent probe.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback
import uuid

from .backend import KubernetesBackend
from .gpu_kube import (LABEL, GPUBackend, Kube, Registry, Settings, bind_pod,
    capture_log, image_identity, pod_evidence, storage_resources)
from .gpu_runtime import (local_filesystem, read_frozen, validate_profile,
    wait_file, write_once)
from .proof import compare, updates
from .protocol import initial
from .storage import Store, atomic_json, digest, lock
from .training import Config, code_id

CASES = (("reference-a", None, False), ("reference-b", None, False),
         ("pause-1", 1, False), ("pause-8", 8, False), ("pause-13", 13, False),
         ("pause-31", 31, False), ("controller-crash", 13, True))
BASE_COMMIT = "5e00112d3c3350874b8f00409a33ad1e548bae2b"


def inventory(s: Settings, kube: Kube) -> dict:
    """Read only. auth can-i uses authorization reviews, never starts workloads."""
    if os.getuid() == 0 or (os.getuid(), os.getgid()) != (s.uid, s.gid):
        raise ValueError("run as the configured non-root UID/GID on the target Node")
    local_root = Path(s.controller_root)
    if local_root.resolve(strict=True) != local_root:
        raise ValueError("controller_root must be a canonical existing path, not a symlink")
    filesystem = local_filesystem(local_root)
    if not os.access(local_root, os.W_OK | os.X_OK):
        raise ValueError("controller cannot write the configured local directory")
    cluster = kube.get("namespace", "kube-system")
    node = kube.get("node", s.node)
    if node is None:
        raise ValueError("selected Node does not exist in the chosen context")
    labels = node["metadata"].get("labels", {})
    if not any(c.get("type") == "Ready" and c.get("status") == "True" for c in node.get("status", {}).get("conditions", [])):
        raise ValueError("selected Node is not Ready")
    if node.get("spec", {}).get("unschedulable"):
        raise ValueError("selected Node is cordoned")
    hostname = labels.get("kubernetes.io/hostname")
    if not hostname:
        raise ValueError("selected Node has no hostname label")
    if node.get("status", {}).get("nodeInfo", {}).get("architecture") != "amd64":
        raise ValueError("this pinned GPU image targets Linux amd64")
    if node.get("status", {}).get("nodeInfo", {}).get("operatingSystem") != "linux":
        raise ValueError("Linux Node required")
    gpu = node.get("status", {}).get("allocatable", {}).get("nvidia.com/gpu", "0")
    if not str(gpu).isdigit() or int(gpu) < 1:
        raise ValueError("Node does not advertise nvidia.com/gpu; coordinate device-plugin setup")
    sharing = labels.get("nvidia.com/gpu.sharing-strategy", "none")
    if sharing not in ("none", "") or int(labels.get("nvidia.com/gpu.replicas", "1")) != 1:
        raise ValueError("shared/time-sliced/MPS GPU resources are not accepted for this proof")
    if kube.get("namespace", s.namespace) is not None or kube.get("pv", s.pv) is not None:
        raise ValueError("resource name collision: namespace/PV must be new, not adopted")
    runtime = None
    if s.runtime_class:
        runtime = kube.get("runtimeclass", s.runtime_class)
        if runtime is None:
            raise ValueError("configured RuntimeClass does not exist")
    required = {"namespaces": ("get", "create", "delete"), "nodes": ("get",),
        "persistentvolumes": ("get", "create", "delete"),
        "persistentvolumeclaims": ("get", "list", "create", "delete"),
        "pods": ("get", "list", "create", "delete"), "pods/log": ("get",),
        "jobs.batch": ("get", "list", "create", "patch", "delete")}
    permissions = []
    for resource, verbs in required.items():
        for verb in verbs:
            result = kube.call("auth", "can-i", verb, resource).strip()
            permissions.append({"verb": verb, "resource": resource, "allowed": result == "yes"})
            if result != "yes":
                raise PermissionError(f"missing Kubernetes permission: {verb} {resource}")
    permissions += cleanup_list_rights(kube)
    # The all-namespace read identifies already scheduled foreign GPU workloads.
    pods = json.loads(kube.call("get", "pods", "--all-namespaces", "-o", "json"))["items"]
    foreign = []
    for pod in pods:
        if pod.get("spec", {}).get("nodeName") != s.node or pod.get("status", {}).get("phase") in ("Failed", "Succeeded"):
            continue
        if any(int(c.get("resources", {}).get("limits", {}).get("nvidia.com/gpu", 0)) > 0
               for c in pod.get("spec", {}).get("containers", []) + pod.get("spec", {}).get("initContainers", [])):
            foreign.append({k: pod["metadata"].get(k) for k in ("name", "namespace", "uid")})
    if foreign:
        raise ValueError("foreign Kubernetes GPU workloads are active on the selected Node; agree a dedicated time slot")
    version = json.loads(kube.call("version", "-o", "json"))
    return {"context": s.context, "cluster_uid": cluster["metadata"]["uid"],
        "node": s.node, "node_uid": node["metadata"]["uid"], "hostname": hostname,
        "gpu_allocatable": gpu, "runtime_class": s.runtime_class,
        "runtime_handler": runtime.get("handler") if runtime else None,
        "node_info": node["status"].get("nodeInfo", {}), "filesystem": filesystem,
        "permissions": permissions, "foreign_gpu_pods": foreign,
        "kubernetes_version": {k: v.get("gitVersion") for k, v in version.items() if isinstance(v, dict)},
        "host_non_kubernetes_gpu_exclusivity": "operator_confirmation_required"}


def source_commit() -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], text=True, capture_output=True, timeout=10, check=True)
    commit = result.stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", "m1", "Dockerfile.m1.gpu", "requirements-m1-gpu.lock"],
                           text=True, capture_output=True, timeout=10, check=True)
    if dirty.stdout.strip() or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("commit GPU runtime/image files before running; dirty code cannot identify the worker image")
    return commit


def wait_pod(kube: Kube, name: str, until: float) -> dict:
    while time.monotonic() < until:
        pod = kube.get("pod", name)
        if pod is None:
            raise RuntimeError("owned probe Pod disappeared")
        phase = pod.get("status", {}).get("phase")
        if phase == "Succeeded":
            return pod
        if phase == "Failed":
            raise RuntimeError("GPU probe Pod failed; inspect preserved trainer log")
        time.sleep(0.2)
    raise TimeoutError("GPU probe did not complete within its deadline")


def probe_manifest(s: Settings, observed: dict, series: str, nonce: str) -> dict:
    backend = KubernetesBackend(namespace=s.namespace, job_name="probe", image=s.image, claim=s.claim,
        node=observed["hostname"], worker_root="/data/probe", gpu=True, uid=s.uid, gid=s.gid)
    spec = backend.manifest({"run_id": series})["spec"]["template"]["spec"]
    bind_pod(spec, s, observed["hostname"])
    spec["activeDeadlineSeconds"] = s.probe_seconds + 30
    spec["containers"][0]["command"] = ["python", "-m", "m1.gpu_probe", "--root", "/data/probe",
        "--nonce", nonce, "--timeout", str(s.probe_seconds)]
    return {"apiVersion": "v1", "kind": "Pod", "metadata": {"name": "gpu-probe", "namespace": s.namespace,
                "labels": {LABEL: series}}, "spec": spec}


def run_probe(s: Settings, kube: Kube, root: Path, observed: dict, commit: str) -> dict:
    folder = root / "probe"
    folder.mkdir()
    nonce = uuid.uuid4().hex
    write_once(folder / "challenge.json", {"nonce": nonce})
    until = time.monotonic() + s.probe_seconds
    manifest = probe_manifest(s, observed, kube.registry.series, nonce)
    atomic_json(folder / "manifest.json", manifest)
    with lock(folder / "host.lock", blocking=False):
        kube.create(manifest)
        if wait_file(folder / "host-blocked.json", until) != {"nonce": nonce}:
            raise ValueError("storage proof nonce mismatch")
    if wait_file(folder / "pod-held.json", until) != {"nonce": nonce}:
        raise ValueError("Pod lock nonce mismatch")
    blocked = False
    try:
        with lock(folder / "pod.lock", blocking=False):
            pass
    except BlockingIOError:
        blocked = True
    if not blocked:
        raise ValueError("Pod-held flock did not exclude the controller")
    write_once(folder / "host-ack.json", {"nonce": nonce})
    if wait_file(folder / "pod-released.json", until) != {"nonce": nonce}:
        raise ValueError("Pod lock release nonce mismatch")
    with lock(folder / "pod.lock", blocking=False):
        pass
    result = wait_file(folder / "result.json", until)
    pod = wait_pod(kube, "gpu-probe", until)
    atomic_json(folder / "pod.json", pod_evidence(pod))
    capture_log(kube, pod, folder)
    if (pod["metadata"]["uid"] != kube.registry.entry("Pod", "gpu-probe")["uid"]
            or pod.get("spec", {}).get("nodeName") != s.node):
        raise ValueError("probe Pod/Node identity changed")
    identity = image_identity(pod)
    if not identity or not re.search(r"sha256:[0-9a-f]{64}", identity):
        raise ValueError("Kubernetes did not report a concrete probe imageID")
    if result.get("status") != "passed" or result.get("nonce") != nonce or result.get("locks_both_directions") is not True:
        raise ValueError("GPU/storage probe did not pass")
    validate_profile(result["profile"], expected_code=code_id(), source_commit=commit)
    if s.expected_gpu_uuid and result["profile"]["gpu"]["uuid"].lower() != s.expected_gpu_uuid.lower():
        raise ValueError("probe received a different GPU than expected_gpu_uuid")
    return {**result, "image": s.image, "image_id": identity, "pod_uid": pod["metadata"]["uid"]}


def run_controller(root: Path, contract_hash: str, s: Settings, *, crash: bool = False) -> int:
    name = "controller-crash" if crash else "controller"
    command = [sys.executable, "-m", "m1.gpu_controller", "--root", str(root), "--contract-sha256", contract_hash]
    if crash:
        command += ["--crash-at", "ACCEPTED"]
    record = {"started_at": time.time(), "pid": None, "returncode": None, "watchdog_timeout": False}
    process = None
    try:
        with (root / (name + ".log")).open("wb") as output:
            process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
            record["pid"] = process.pid
            atomic_json(root / (name + "-process.json"), record)
            try:
                process.wait(timeout=s.case_seconds + s.cleanup_seconds + 45)
            except subprocess.TimeoutExpired:
                record["watchdog_timeout"] = True
                raise TimeoutError("controller exceeded the independent process watchdog")
        return process.returncode
    finally:
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=5)
        record.update(returncode=process.returncode if process is not None else None, ended_at=time.time())
        atomic_json(root / (name + "-process.json"), record)


def verify_gpu_case(root: Path, frozen: dict, contract_hash: str) -> dict:
    state = json.loads((root / "control.json").read_text())
    if state["phase"] != "COMPLETED" or state["config"]["device"] != "cuda":
        raise AssertionError("no validated GPU completion")
    expected_attempts = 2 if state["pause_at"] is not None else 1
    if len(state["attempts"]) != expected_attempts:
        raise AssertionError("unexpected number of training attempts")
    observations = []
    for attempt in state["attempts"]:
        uid = attempt["uid"]
        proof = json.loads((root / f"gpu-{uid}.json").read_text())
        if (proof["uid"] != uid or proof["epoch"] != attempt["epoch"]
                or proof["contract_sha256"] != contract_hash or proof["profile"] != frozen["profile"]):
            raise AssertionError("GPU attempt attestation differs from the independent frozen probe")
        pod = json.loads((root / f"pod-{uid}.json").read_text())
        if pod["node"] != frozen["settings"]["node"] or pod["uid"] != uid or not any(
                c.get("imageID") == frozen["image_id"] for c in pod["containers"]):
            raise AssertionError("attempt lacks matching Node/Pod/imageID evidence")
        observations.append({"pod_uid": uid, "epoch": attempt["epoch"], "gpu_uuid": proof["profile"]["gpu"]["uuid"],
                             "image_id": frozen["image_id"], "start_step": attempt["start_step"]})
    return {"gpu_execution_confirmed": True, "attempts": observations}


def namespaced_listable(kube: Kube) -> list[str]:
    """Namespaced resource types _namespace_empty reads (events are never inventory)."""
    names = kube.call("api-resources", "--namespaced=true", "--verbs=list", "-o", "name").split()
    return [r for r in sorted(set(names)) if r not in ("events", "events.events.k8s.io")]


def cleanup_list_rights(kube: Kube) -> list[dict]:
    """Cleanup deletes the namespace only after listing every namespaced resource type
    in it (_namespace_empty). Check those list rights before any training instead of
    leaving the namespace behind as cleanup_unconfirmed at the end."""
    permissions = []
    for resource in namespaced_listable(kube):
        result = kube.call("auth", "can-i", "list", resource).strip()
        permissions.append({"verb": "list", "resource": resource, "allowed": result == "yes"})
        if result != "yes":
            raise PermissionError(f"missing Kubernetes permission for cleanup: list {resource}")
    return permissions


def _namespace_empty(kube: Kube, until: float) -> tuple[bool, str]:
    """Never delete a namespace containing foreign resources, including CRDs."""
    for resource in namespaced_listable(kube):
        if time.monotonic() >= until:
            return False, "namespace inventory exceeded cleanup budget"
        contents = kube.get(resource)
        for item in contents.get("items", []):
            name = item["metadata"]["name"]
            if (resource, name) in (("configmaps", "kube-root-ca.crt"), ("serviceaccounts", "default")):
                continue
            return False, f"namespace retained: remaining resource {resource}/{name}"
    return True, "empty apart from standard namespace bootstrap objects"


def cleanup(kube: Kube, root: Path) -> dict:
    """Stop only registered UIDs. All uncertainty remains explicit in the report."""
    until = time.monotonic() + kube.settings.cleanup_seconds
    result = {"status": "unconfirmed", "resources": [], "possibly_active_pods": None}
    entries = kube.registry.read()
    known_job_uids = {e["uid"] for e in entries if e["kind"] == "Job" and e.get("uid")}
    known_pod_uids = {e["uid"] for e in entries if e["kind"] == "Pod" and e.get("uid")}
    try:
        namespace = kube.get("namespace", kube.settings.namespace)
        ns_entry = kube.registry.entry("Namespace", kube.settings.namespace)
        if namespace is not None and (not ns_entry or namespace["metadata"]["uid"] != ns_entry.get("uid")):
            result["detail"] = "namespace ownership unconfirmed; no namespaced resources changed"
            return result
        if namespace is not None:
            pods = kube.get("pods")["items"]
            for pod in pods:
                meta = pod["metadata"]
                if meta["uid"] in known_pod_uids or any(o.get("uid") in known_job_uids for o in meta.get("ownerReferences", [])):
                    atomic_json(root / ("cleanup-pod-" + meta["uid"] + ".json"), pod_evidence(pod))
                    capture_log(kube, pod, root)
                    # Generated Job children are owned by the exact recorded Job
                    # UID, not by their name/label alone. Retain their UID so even
                    # an orphan can be cleaned after its Job has disappeared.
                    if kube.registry.entry("Pod", meta["name"]) is None:
                        kube.registry.record({"kind": "Pod", "name": meta["name"],
                            "namespace": kube.settings.namespace, "uid": meta["uid"],
                            "status": "observed_owned_child", "ownerReferences": meta.get("ownerReferences", [])})
            entries = kube.registry.read()
        # Workloads before storage; namespace only after an exhaustive read.
        rank = {"Job": 0, "Pod": 1, "PersistentVolumeClaim": 2, "PersistentVolume": 3, "Namespace": 4}
        for entry in sorted(entries, key=lambda e: rank[e["kind"]]):
            if time.monotonic() >= until:
                result["resources"].append({**entry, "cleanup": "unconfirmed", "detail": "budget exhausted"})
                continue
            try:
                if entry["kind"] == "Namespace" and kube.get("namespace", entry["name"]) is not None:
                    empty, detail = _namespace_empty(kube, until)
                    if not empty:
                        result["resources"].append({**entry, "cleanup": "unconfirmed", "detail": detail})
                        continue
                result["resources"].append(kube.delete_owned(entry, until))
            except Exception as exc:
                result["resources"].append({**entry, "cleanup": "unconfirmed", "detail": str(exc)})
        if kube.get("namespace", kube.settings.namespace) is None:
            result["possibly_active_pods"] = []
        else:
            result["possibly_active_pods"] = [pod_evidence(p) for p in kube.get("pods")["items"]
                if p.get("status", {}).get("phase") not in ("Failed", "Succeeded") and (
                    p["metadata"]["uid"] in known_pod_uids or
                    p["metadata"].get("labels", {}).get(LABEL) == kube.registry.series or
                    any(o.get("uid") in known_job_uids for o in p["metadata"].get("ownerReferences", [])))]
        if not result["possibly_active_pods"] and all(e["cleanup"] in ("deleted", "absent") for e in result["resources"]):
            result["status"] = "confirmed"
    except Exception as exc:
        result["detail"] = str(exc)
    finally:
        atomic_json(root / ("cleanup-" + str(time.time_ns()) + ".json"), result)
    return result


def run_series(s: Settings, *, only_probe: bool = False) -> tuple[Path, dict]:
    series = "gpu-" + uuid.uuid4().hex
    root = Path(s.controller_root) / series
    root.mkdir(mode=0o750, parents=False, exist_ok=False)
    registry = Registry(root, series)
    kube = Kube(s, registry=registry, audit=root / "kubectl.jsonl")
    report = {"schema": 1, "series": series, "status": "incomplete", "base_commit": BASE_COMMIT,
        "source_commit": None, "code_sha256": code_id(), "settings": asdict(s),
        "gpu_training_tested": False, "energy_measured": False, "carbon_policy_tested": False,
        "cases": [{"case": name, "status": "not_executed"} for name, _, _ in CASES] if not only_probe else [],
        "cleanup": {"status": "not_started"}}
    write_once(root / "series.json", {"schema": 1, "series": series, "settings": asdict(s)})
    atomic_json(root / "report.json", report)
    with lock(root / "series.lock", blocking=False):
        try:
            observed = inventory(s, kube)
            kube.cluster_uid, kube.node_uid = observed["cluster_uid"], observed["node_uid"]
            report["inventory"] = observed
            commit = source_commit()
            report["source_commit"] = commit
            host_series = Path(s.host_root) / series
            if not host_series.is_dir():
                raise ValueError("host_root does not expose the newly created controller directory; fix the bind/path mapping")
            resources = storage_resources(s, series, str(host_series), observed["hostname"])
            atomic_json(root / "storage-manifests.json", resources)
            for manifest in resources:
                kube.create(manifest)
            until = time.monotonic() + s.probe_seconds
            while time.monotonic() < until:
                claim = kube.get("pvc", s.claim)
                if claim and claim.get("status", {}).get("phase") == "Bound":
                    if claim["spec"].get("volumeName") != s.pv:
                        raise ValueError("PVC bound an unexpected volume")
                    break
                time.sleep(0.2)
            else:
                raise TimeoutError("local PVC did not bind")
            probe = run_probe(s, kube, root, observed, commit)
            report["probe"] = probe
            atomic_json(root / "report.json", report)
            if not only_probe:
                for index, (name, boundary, crash) in enumerate(CASES):
                    report["cases"][index]["status"] = "incomplete"
                    atomic_json(root / "report.json", report)
                    case = root / name
                    case.mkdir()
                    frozen = {"schema": 1, "series": series, "series_root": str(root), "settings": asdict(s),
                        "cluster_uid": observed["cluster_uid"], "node_uid": observed["node_uid"],
                        "hostname": observed["hostname"], "job": "gpu-" + name,
                        "image": s.image, "image_id": probe["image_id"], "profile": probe["profile"]}
                    contract_hash = write_once(case / "gpu-contract.json", frozen)
                    # Crucially BEFORE Job/worker creation; not derived from a checkpoint.
                    Store(case).create(initial(Config(device="cuda"), pause_at=boundary, pause_seconds=1,
                        deadline=time.time() + s.case_seconds, expected_environment=probe["profile"]["environment"]))
                    if crash:
                        rc = run_controller(case, contract_hash, s, crash=True)
                        state = json.loads((case / "control.json").read_text())
                        if rc != 75 or state["phase"] != "ACCEPTED":
                            raise AssertionError("real controller did not abort after ACCEPTED")
                        before = updates(case)
                        time.sleep(1)
                        after = updates(case)
                        if before != after or len(before) != boundary:
                            raise AssertionError("trainer advanced during the controller outage")
                        atomic_json(case / "crash-proof.json", {"returncode": rc, "phase": state["phase"],
                            "updates_before": len(before), "updates_after": len(after), "outage_seconds": 1,
                            "actual_process_exit": True})
                    rc = run_controller(case, contract_hash, s)
                    if rc != 0:
                        raise AssertionError(f"{name}: controller exit {rc}; see case logs and control.json")
                    attestation = verify_gpu_case(case, frozen, contract_hash)
                    if name == "reference-a":
                        # The baseline is never compared with itself: that would be
                        # trivially exact. reference-b is the determinism check.
                        # The keys stay (None = not applicable) for report readers.
                        comparison = {"role": "reference", "pause_at": None, "state_exact": None,
                                      "updates_exact": None, "updates": None, "tensor_count": None}
                    else:
                        comparison = compare(root / "reference-a", case)
                    report["cases"][index] = {"case": name, "status": "passed", "real_controller_crash": crash,
                        "gpu": attestation, "comparison": comparison}
                    atomic_json(root / "report.json", report)
                report["gpu_training_tested"] = True
            report["status"] = "probe_passed" if only_probe else "passed"
        except BaseException as exc:
            report["status"] = "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
            report["error"] = {"type": type(exc).__name__, "message": str(exc)}
            (root / "launcher-error.log").write_text(traceback.format_exc())
        finally:
            # SIGTERM/SIGINT also enter this path. A second interruption may stop
            # cleanup, but the durable initial report still says incomplete.
            report["cleanup"] = cleanup(kube, root)
            if report["cleanup"]["status"] != "confirmed" and report["status"] in ("passed", "probe_passed"):
                report["status"] = "cleanup_unconfirmed"
            report["finished_at"] = time.time()
            atomic_json(root / "report.json", report)
            hashes = {str(p.relative_to(root)): digest(p.read_bytes()) for p in sorted(root.rglob("*"))
                      if p.is_file() and not p.is_symlink() and p.name != "SHA256SUMS.json"}
            atomic_json(root / "SHA256SUMS.json", hashes)
    return root, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inspect", "probe", "run", "cleanup"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--series", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--dedicated-gpu", action="store_true",
                        help="confirm exclusive, agreed GPU time; no host RL/MPS/MIG/time-slicing")
    args = parser.parse_args()
    if args.action == "cleanup":
        if args.series is None:
            parser.error("cleanup requires --series from a previous run")
        saved = json.loads((args.series / "series.json").read_text())
        s = Settings(**saved["settings"])
        print(json.dumps({"cleanup_plan": Registry(args.series, saved["series"]).read(), "context": s.context}, indent=2))
        if not args.execute:
            return
        report = json.loads((args.series / "report.json").read_text())
        cluster_uid = report.get("inventory", {}).get("cluster_uid")
        with lock(args.series / "series.lock", blocking=False):
            result = cleanup(Kube(s, registry=Registry(args.series, saved["series"]), cluster_uid=cluster_uid, node_uid=report.get("inventory", {}).get("node_uid"),
                                  audit=args.series / "cleanup-kubectl.jsonl"), args.series)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["status"] == "confirmed" else 1)
    if args.config is None:
        parser.error("--config is required")
    s = Settings(**json.loads(args.config.read_text()))
    plan = {"action": args.action, "context": s.context, "node": s.node, "namespace": s.namespace,
        "new_pv": s.pv, "new_claim": s.claim, "image": s.image, "runtime_class": s.runtime_class,
        "storage": {"controller": s.controller_root + "/gpu-<unique-id>",
                    "host": s.host_root + "/gpu-<same-id>", "pod": "/data"},
        "probe": "one explicit GPU Pod, CUDA matmul and two-way POSIX lock handshake",
        "cases": [{"case": n, "pause_at": b, "controller_crash": c} for n, b, c in CASES] if args.action == "run" else [],
        "execution_enabled": args.execute, "dedicated_gpu_confirmed": args.dedicated_gpu}
    print(json.dumps(plan, indent=2), flush=True)
    if args.action == "inspect" or not args.execute:
        print(json.dumps({"read_only_inventory": inventory(s, Kube(s))}, indent=2))
        return
    if not args.dedicated_gpu:
        parser.error("--execute also requires --dedicated-gpu and an agreed exclusive time slot")
    def interrupted(*_):
        raise KeyboardInterrupt("SIGTERM: stop requested")
    signal.signal(signal.SIGTERM, interrupted)
    root, report = run_series(s, only_probe=args.action == "probe")
    print(json.dumps({"evidence": str(root), **report}, indent=2))
    raise SystemExit(0 if report["status"] in ("passed", "probe_passed") else 1)


if __name__ == "__main__":
    main()
