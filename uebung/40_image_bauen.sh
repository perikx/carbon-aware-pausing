#!/usr/bin/env bash
# Übungsumgebung Schritt 4: GPU-Worker-Image bauen, in die Registry schieben
# und die unveränderliche Adresse repo@sha256:... ermitteln
# (M1_GPU_PILOT.md Abschnitt 4). Als normaler Benutzer im Repo-Wurzelordner.
#
# Wichtig: Das Image trägt den Git-Commit in sich. Nach JEDEM neuen Commit
# neu bauen, sonst lehnt der Controller das Image ab (Code-Identität).
# An der Uni IMAGE_REPO auf die dort freigegebene Registry setzen.
set -euo pipefail

IMAGE_REPO="${IMAGE_REPO:-localhost:5000/ba-m1-gpu}"
cd "$(git rev-parse --show-toplevel)"
SOURCE_COMMIT="$(git rev-parse HEAD)"
CONFIG_ROOT="${CONFIG_ROOT:-$HOME/ba-m1-gpu-build-evidence/$SOURCE_COMMIT}"

if [ -n "$(git status --porcelain --untracked-files=all -- m1 Dockerfile.m1.gpu requirements-m1-gpu.lock)" ]; then
  echo "ABBRUCH: m1/, Dockerfile.m1.gpu oder Lockfile haben uncommittete Änderungen." >&2
  exit 1
fi
# Docker übernimmt die Dateirechte. Der Worker läuft im Container NICHT als
# Eigentümer: Code ohne Leserecht für "andere" (z. B. nach umask 027) ist dort
# unlesbar. Dann neu klonen nach "umask 022".
unlesbar="$(find m1 Dockerfile.m1.gpu requirements-m1-gpu.lock -type f ! -perm -o=r)"
if [ -n "$unlesbar" ]; then
  echo "ABBRUCH: diese Dateien sind für andere nicht lesbar (umask?):" >&2
  echo "$unlesbar" >&2
  exit 1
fi
mkdir -p "$CONFIG_ROOT"
echo "Commit: $SOURCE_COMMIT"
echo "Belege: $CONFIG_ROOT"

if docker image inspect "$IMAGE_REPO:$SOURCE_COMMIT" >/dev/null 2>&1; then
  # Gleicher Commit = gleicher Code, Dockerfile und Lockfile: nicht neu bauen
  # (z. B. vom USB-Stick geladen). Push und Digest laufen trotzdem.
  echo "Image $IMAGE_REPO:$SOURCE_COMMIT ist schon da, kein neuer Bau." | tee "$CONFIG_ROOT/image-build.log"
else
  docker build --platform linux/amd64 -f Dockerfile.m1.gpu \
    --build-arg M1_SOURCE_COMMIT="$SOURCE_COMMIT" \
    -t "$IMAGE_REPO:$SOURCE_COMMIT" . 2>&1 | tee "$CONFIG_ROOT/image-build.log"
fi
# Die PyTorch/CUDA-Schicht ist über 7 GB groß; ein Push kann beim Abschluss
# in ein Timeout laufen. Fertige Schichten überspringt ein neuer Versuch.
for versuch in 1 2 3; do
  if docker push "$IMAGE_REPO:$SOURCE_COMMIT" 2>&1 | tee -a "$CONFIG_ROOT/image-push.log"; then
    break
  fi
  [ "$versuch" -lt 3 ] || { echo "ABBRUCH: Push dreimal fehlgeschlagen." >&2; exit 1; }
  echo "Push fehlgeschlagen, neuer Versuch ($versuch/3) ..."
  sleep 5
done
docker image inspect "$IMAGE_REPO:$SOURCE_COMMIT" > "$CONFIG_ROOT/image-inspect.json"

# Kein Tag wie "latest": der Pilot verlangt den Manifest-Digest aus der Registry.
mapfile -t digests < <(docker image inspect --format '{{range .RepoDigests}}{{println .}}{{end}}' \
  "$IMAGE_REPO:$SOURCE_COMMIT" | grep -F "$IMAGE_REPO@sha256:")
if [ "${#digests[@]}" -ne 1 ]; then
  echo "ABBRUCH: kein eindeutiger Registry-Digest gefunden." >&2
  exit 1
fi
printf '%s\n' "${digests[0]}" | tee "$CONFIG_ROOT/worker-image.txt"
echo "Image-Adresse steht in $CONFIG_ROOT/worker-image.txt"
