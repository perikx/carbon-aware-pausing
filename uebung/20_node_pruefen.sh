#!/usr/bin/env bash
# Übungsumgebung Schritt 2: nur lesen und ein Test-Pod. Als normaler Benutzer.
# Genau diese Prüfungen machst du morgen an der Uni ZUERST, bevor du irgendwas
# startest. Dort CTX und NODE auf die Werte des Uni-Clusters setzen:
#     CTX=uni-kontext NODE=uni-node RUNTIME_CLASS=nvidia bash uebung/20_node_pruefen.sh
set -euo pipefail

CTX="${CTX:-ba-k3s}"
NODE="${NODE:-ba-node}"
RUNTIME_CLASS="${RUNTIME_CLASS-nvidia}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export KUBECONFIG="${KUBECONFIG:-$HOME/.kube/config}"
export PATH="$PATH:/usr/lib/wsl/lib"  # nvidia-smi unter WSL; auf echten Servern wirkungslos
k() { kubectl --context "$CTX" --request-timeout=10s "$@"; }
schritt() { printf '\n=== %s ===\n' "$*"; }

schritt "Wer bin ich, welcher Kontext"
id
kubectl config get-contexts

schritt "GPU auf dem Host"
nvidia-smi --query-gpu=uuid,name,driver_version,memory.used,memory.total --format=csv

schritt "Node: Ready, Architektur, GPU-Ressource"
k get nodes -o wide
k get node "$NODE" -o jsonpath='{"allocatable nvidia.com/gpu: "}{.status.allocatable.nvidia\.com/gpu}{"\n"}'

schritt "RuntimeClasses"
k get runtimeclass

schritt "Device Plugin"
k -n kube-system get pods -l name=nvidia-device-plugin-ds -o wide || true

schritt "Laufen schon GPU-Pods (fremde Jobs)?"
k get pods -A -o jsonpath='{range .items[*]}{.metadata.namespace}{"/"}{.metadata.name}{" "}{.spec.containers[*].resources.limits.nvidia\.com/gpu}{"\n"}{end}' \
  | awk '$2 != "" {print; found=1} END {if (!found) print "keine"}'

schritt "Test-Pod gpu-hallo (fordert 1 GPU an, ruft nvidia-smi auf)"
manifest="$HERE/manifests/gpu-hallo.yaml"
if [ -z "$RUNTIME_CLASS" ]; then
  manifest="$(mktemp)"; grep -v runtimeClassName "$HERE/manifests/gpu-hallo.yaml" > "$manifest"
fi
k delete pod gpu-hallo --ignore-not-found --wait=true >/dev/null
k create -f "$manifest"
if ! k wait --for=jsonpath='{.status.phase}'=Succeeded pod/gpu-hallo --timeout=300s; then
  k describe pod gpu-hallo | tail -20
  k logs gpu-hallo || true
  exit 1
fi
k logs gpu-hallo
k delete pod gpu-hallo --wait=true
echo
echo "OK: Kubernetes kann einen Pod mit GPU starten."
