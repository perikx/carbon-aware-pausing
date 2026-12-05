#!/usr/bin/env bash
# Übungsumgebung Schritt 5: einmalige JSON-Konfiguration für m1.gpu_smoke
# erzeugen (M1_GPU_PILOT.md Abschnitte 3 und 5). Als normaler Benutzer im Repo.
# An der Uni die Werte per Umgebungsvariable setzen, z. B.:
#     CTX=uni-kontext NODE=uni-node RUNTIME_CLASS= IMAGE=registry.uni/.../ba-m1-gpu@sha256:... \
#     STATE_ROOT=/lokaler/pfad bash uebung/50_konfig_schreiben.sh
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
SOURCE_COMMIT="$(git rev-parse HEAD)"
export CTX="${CTX:-ba-k3s}"
export NODE="${NODE:-ba-node}"
export RUNTIME_CLASS="${RUNTIME_CLASS-nvidia}"
export STATE_ROOT="${STATE_ROOT:-$HOME/ba-m1-gpu-state}"
export CONFIG="${CONFIG:-$HOME/ba-m1-gpu-config-${SOURCE_COMMIT:0:12}.json}"
IMAGE_FILE="$HOME/ba-m1-gpu-build-evidence/$SOURCE_COMMIT/worker-image.txt"
if [ -z "${IMAGE:-}" ]; then
  [ -f "$IMAGE_FILE" ] || { echo "ABBRUCH: erst 40_image_bauen.sh für Commit $SOURCE_COMMIT" >&2; exit 1; }
  IMAGE="$(cat "$IMAGE_FILE")"
fi
export IMAGE

mkdir -p "$STATE_ROOT"
STATE_ROOT="$(realpath "$STATE_ROOT")"
export STATE_ROOT
echo "Dateisystem von STATE_ROOT (muss ext4, xfs oder btrfs sein):"
findmnt -T "$STATE_ROOT" -o TARGET,FSTYPE,SOURCE

# Gleicher Erzeuger wie in der Pilot-Doku; open("x") überschreibt nie.
python - <<'PY'
import json, os, uuid
from pathlib import Path
name = "ba-gpu-" + uuid.uuid4().hex[:12]
config = dict(context=os.environ["CTX"], node=os.environ["NODE"], namespace=name,
    pv=name + "-pv", claim="state", image=os.environ["IMAGE"],
    controller_root=os.environ["STATE_ROOT"], host_root=os.environ["STATE_ROOT"],
    runtime_class=os.environ.get("RUNTIME_CLASS") or None, uid=os.getuid(), gid=os.getgid(),
    probe_seconds=600, case_seconds=600, cleanup_seconds=180, expected_gpu_uuid=None)
path = Path(os.environ["CONFIG"])
with path.open("x") as out:
    json.dump(config, out, indent=2)
    out.write("\n")
print(path.read_text())
PY
echo "export CONFIG=$CONFIG"
