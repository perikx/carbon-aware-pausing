"""Real Kubernetes smoke runner for a DISPOSABLE kind cluster, never production."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from .proof import compare
from .protocol import initial
from .storage import Store, atomic_json
from .training import Config, code_id


def command(*args: str, timeout: int = 120, check: bool = True, data: dict | None = None):
    return subprocess.run(list(args), input=json.dumps(data) if data is not None else None,
                          capture_output=True, text=True, timeout=timeout, check=check)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cluster", default="ba-m1")
    parser.add_argument("--image", required=True)
    parser.add_argument("--allow-disposable-kind", action="store_true")
    args = parser.parse_args()
    if not args.allow_disposable_kind or os.getuid() == 0:
        parser.error("requires explicit disposable-kind consent and non-root execution")
    context = command("kubectl", "config", "current-context").stdout.strip()
    if context != "kind-" + args.cluster:
        parser.error("refusing a nonmatching Kubernetes context")
    out = args.output.resolve()
    if any((out / name).exists() for name in ("reference", "pause", "crash")):
        parser.error("run directories already exist")
    out.mkdir(parents=True, exist_ok=True)
    namespace, node, pv = "ba-m1", args.cluster + "-control-plane", "ba-m1-pv"
    # This fixture must be used with kind extraMounts: output -> /ba-shared.
    resources = [
        {"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": namespace}},
        {"apiVersion": "v1", "kind": "PersistentVolume", "metadata": {"name": pv},
         "spec": {"capacity": {"storage": "1Gi"}, "volumeMode": "Filesystem",
                  "accessModes": ["ReadWriteOnce"], "persistentVolumeReclaimPolicy": "Retain",
                  "storageClassName": "", "local": {"path": "/ba-shared"},
                  "nodeAffinity": {"required": {"nodeSelectorTerms": [{"matchExpressions": [
                      {"key": "kubernetes.io/hostname", "operator": "In", "values": [node]}]}]}}}},
        {"apiVersion": "v1", "kind": "PersistentVolumeClaim", "metadata": {"name": "state", "namespace": namespace},
         "spec": {"accessModes": ["ReadWriteOnce"], "resources": {"requests": {"storage": "1Gi"}},
                  "storageClassName": "", "volumeName": pv}},
    ]
    atomic_json(out / "storage-manifests.json", {"apiVersion": "v1", "kind": "List", "items": resources})
    command("kubectl", "create", "-f", str(out / "storage-manifests.json"))
    command("kubectl", "wait", "--for=jsonpath={.status.phase}=Bound", "pvc/state", "-n", namespace, "--timeout=60s")
    (out / "kubernetes-version.json").write_text(command("kubectl", "version", "-o", "json").stdout)
    (out / "image-inspect.json").write_text(command("docker", "image", "inspect", args.image).stdout)
    reports = []
    try:
        for name, boundary, crash_phase in (("reference", None, None), ("pause", 8, None), ("crash", 13, "ACCEPTED")):
            root = out / name
            Store(root).create(initial(Config(), pause_at=boundary, pause_seconds=1, deadline=time.time() + 240))
            base = [sys.executable, "-m", "m1.controller", "--root", str(root), "--namespace", namespace,
                    "--job", "m1-" + name, "--image", args.image, "--claim", "state", "--node", node,
                    "--worker-root", "/data/" + name]
            if crash_phase:
                crashed = command(*base, "--crash-at", crash_phase, timeout=240, check=False)
                (root / "controller-crash.log").write_text(crashed.stdout + crashed.stderr)
                if crashed.returncode != 75 or Store(root).read()["phase"] != crash_phase:
                    raise AssertionError("controller did not crash at the accepted barrier")
                # Prove the old Pod does not keep training while its controller is dead.
                from .proof import updates
                before = updates(root)
                time.sleep(1)
                if updates(root) != before:
                    raise AssertionError("trainer advanced after accepted barrier")
            finished = command(*base, timeout=240, check=False)
            (root / "controller.log").write_text(finished.stdout + finished.stderr)
            if finished.returncode:
                raise AssertionError(f"{name} failed: {finished.stdout[-2000:]} {finished.stderr[-2000:]}")
            if boundary is not None:
                reports.append({"case": name, "real_controller_process_crash": bool(crash_phase),
                                **compare(out / "reference", root)})
        atomic_json(out / "result.json", {"backend": "real_kind_Kubernetes", "code_sha256": code_id(),
                                          "cases": reports, "gpu_tested": False, "energy_measured": False})
        print(json.dumps(reports, indent=2))
    finally:
        for resource in ("jobs", "pods", "events"):
            response = command("kubectl", "get", resource, "-n", namespace, "-o", "json", check=False)
            (out / f"{resource}.json").write_text(response.stdout or response.stderr)
        # Evidence is retained. CI deletes only the disposable cluster after upload.


if __name__ == "__main__":
    main()
