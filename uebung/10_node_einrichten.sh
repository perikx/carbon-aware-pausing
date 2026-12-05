#!/usr/bin/env bash
# Übungsumgebung Schritt 1: GPU-fähigen Single-Node-Kubernetes einrichten.
#
# Das ist der "Administrator-Teil" aus M1_GPU_PILOT.md Abschnitt 1. Auf deinem
# PC läuft er in der WSL-Distribution ba-k8s als root:
#     wsl -d ba-k8s -u root -- bash uebung/10_node_einrichten.sh
# An der Uni NUR ausführen, wenn dort noch KEIN Kubernetes läuft und du das
# mit den Verantwortlichen abgesprochen hast (dann: sudo bash ...).
#
# Installiert (Versionen geprüft am 07.10.2026):
#   NVIDIA Container Toolkit 1.20.1, Docker Engine (nur zum Bauen + Registry),
#   lokale Registry auf 127.0.0.1:5000, k3s v1.36.5+k3s1 (stable),
#   NVIDIA Device Plugin v0.20.1.
# Installiert NIE einen GPU-Treiber: der muss vorher schon laufen.
#
# Gemeinschaftsrechner: k3s lauscht auf allen Netzschnittstellen (u. a. 6443/tcp,
# 10250/tcp, 8472/udp). Außerhalb von WSL startet es deshalb nach einem Neustart
# NICHT von selbst (K3S_AUTOSTART=ja ändert das); uni_alles.sh startet es bei Bedarf.
# Stoppen und Entfernen: uebung/README.md, Abschnitt "Aufräumen".
set -euo pipefail

K3S_VERSION="${K3S_VERSION:-v1.36.5+k3s1}"
NVIDIA_CTK_VERSION="${NVIDIA_CTK_VERSION:-1.20.1-1}"
REGISTRY_IMAGE="${REGISTRY_IMAGE:-registry:3.1.2}"
NODE_NAME="${NODE_NAME:-ba-node}"
TARGET_USER="${TARGET_USER:-${SUDO_USER:-ba}}"
CONTEXT_NAME="${CONTEXT_NAME:-ba-k3s}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

schritt() { printf '\n=== %s ===\n' "$*"; }
abbruch() { printf 'ABBRUCH: %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" -eq 0 ] || abbruch "als root ausführen (WSL: wsl -u root, sonst sudo)"
[ "$(dpkg --print-architecture)" = amd64 ] || abbruch "nur amd64 wird unterstützt"
id -u "$TARGET_USER" >/dev/null 2>&1 || abbruch "Benutzer $TARGET_USER existiert nicht"
TARGET_HOME="$(getent passwd "$TARGET_USER" | cut -d: -f6)"

schritt "Vorbedingung: GPU-Treiber auf dem Host"
if [ -e /dev/dxg ]; then
  echo "WSL2 erkannt: Treiber kommt vom Windows-Host (/dev/dxg, /usr/lib/wsl/lib)."
  export PATH="$PATH:/usr/lib/wsl/lib"
fi
command -v nvidia-smi >/dev/null || abbruch "nvidia-smi fehlt: Treiber zuerst vom Admin installieren lassen"
nvidia-smi --query-gpu=uuid,name,driver_version --format=csv,noheader

if [ ! -x /usr/local/bin/k3s ] && { command -v kubelet >/dev/null || [ -d /etc/kubernetes ]; }; then
  abbruch "hier läuft schon ein anderes Kubernetes: nichts verändern, mit dem Admin klären"
fi

TARGET_GROUP="$(id -gn "$TARGET_USER")"
# Eine kaputte fremde Paketquelle soll die Einrichtung nicht stoppen.
apt_update() { apt-get update -qq || echo "WARNUNG: apt-get update meldet Fehler (fremde Quelle?), mache weiter"; }

schritt "Grundpakete"
apt_update
apt-get install -y -qq --no-install-recommends ca-certificates curl gnupg2 git sudo

schritt "NVIDIA Container Toolkit"
if command -v nvidia-ctk >/dev/null; then
  # Vorhandenes Toolkit des Besitzers nicht anfassen (kein Up- oder Downgrade).
  echo "schon installiert, bleibt unverändert: $(nvidia-ctk --version | head -1)"
else
  if [ ! -f /etc/apt/sources.list.d/nvidia-container-toolkit.list ]; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
      | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
      > /etc/apt/sources.list.d/nvidia-container-toolkit.list
    apt_update
  fi
  apt-get install -y -qq \
    "nvidia-container-toolkit=$NVIDIA_CTK_VERSION" "nvidia-container-toolkit-base=$NVIDIA_CTK_VERSION" \
    "libnvidia-container-tools=$NVIDIA_CTK_VERSION" "libnvidia-container1=$NVIDIA_CTK_VERSION"
  nvidia-ctk --version | head -1
fi

schritt "Docker Engine (zum Bauen und für die lokale Registry)"
if [ ! -x /usr/bin/docker ]; then
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/debian/gpg -o /etc/apt/keyrings/docker.asc
  chmod a+r /etc/apt/keyrings/docker.asc
  . /etc/os-release
  cat > /etc/apt/sources.list.d/docker.sources <<EOF
Types: deb
URIs: https://download.docker.com/linux/$ID
Suites: $VERSION_CODENAME
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF
  apt_update
  apt-get install -y -qq docker-ce docker-ce-cli containerd.io docker-buildx-plugin
  systemctl enable --now docker
else
  # Docker des Besitzers: nur für diese Sitzung starten, Autostart nicht ändern.
  systemctl is-active --quiet docker || systemctl start docker
fi
# gpasswd statt usermod: klappt auch bei Konten aus LDAP (nicht in /etc/passwd).
getent group docker | cut -d: -f4 | tr ',' '\n' | grep -qx "$TARGET_USER" || gpasswd -a "$TARGET_USER" docker
# Die lokale Registry legt uni_alles.sh selbst an (freier Port, ohne Autostart).

schritt "k3s $K3S_VERSION"
# Offline-Images vom Stick (falls vorhanden) sparen Downloads von Docker Hub.
# Debian hängt Sticks unter /media/<user> ein, Ubuntu 26.04 unter /run/media/<user>.
# "|| true": ohne Stick schlägt ls fehl und würde wegen pipefail + set -e still abbrechen.
airgap="$(ls /media/"$TARGET_USER"/*/k3s-airgap-images-amd64.tar.zst \
  /run/media/"$TARGET_USER"/*/k3s-airgap-images-amd64.tar.zst \
  "$TARGET_HOME"/k3s-airgap-images-amd64.tar.zst 2>/dev/null | head -1 || true)"
if [ -n "$airgap" ] && [ ! -x /usr/local/bin/k3s ]; then
  install -d -m 0755 /var/lib/rancher/k3s/agent/images
  cp "$airgap" /var/lib/rancher/k3s/agent/images/
  echo "k3s-Systemimages vom Stick: $airgap"
fi
# Keine Registry-Konfiguration nötig: containerd spricht "localhost:<port>"
# von sich aus per HTTP an (am 07.10.2026 mit k3s v1.36.5 geprüft).
if [ ! -x /usr/local/bin/k3s ]; then
  # k3s erst NACH dem Toolkit installieren: dann trägt es die nvidia-Runtime
  # automatisch in sein containerd ein und legt die RuntimeClass "nvidia" an.
  curl -sfL https://get.k3s.io | INSTALL_K3S_VERSION="$K3S_VERSION" sh -s - server \
    --node-name "$NODE_NAME" --disable traefik --disable metrics-server \
    --write-kubeconfig-mode 0600
  # Läuft jetzt, bleibt aber nach einem Neustart aus (WSL: Autostart bleibt an).
  if [ ! -e /dev/dxg ] && [ "${K3S_AUTOSTART:-nein}" != ja ]; then
    systemctl disable k3s
  fi
elif grep -qs -- "--node-name.*$NODE_NAME\|'$NODE_NAME'" /etc/systemd/system/k3s.service; then
  # Unser eigenes k3s (z. B. nach Abbruch oder Neustart gestoppt): nur starten.
  systemctl is-active --quiet k3s || systemctl start k3s
else
  # Ein k3s ohne unseren Node-Namen gehört jemand anderem: nie anfassen.
  abbruch "hier läuft schon ein fremdes k3s: nichts verändern, mit dem Admin klären"
fi
for _ in $(seq 1 90); do
  k3s kubectl get node "$NODE_NAME" >/dev/null 2>&1 && break
  sleep 2
done
k3s kubectl wait --for=condition=Ready "node/$NODE_NAME" --timeout=180s
grep -l nvidia /var/lib/rancher/k3s/agent/etc/containerd/config*.toml >/dev/null \
  || abbruch "k3s hat die nvidia-Runtime nicht erkannt"
# k3s legt die RuntimeClasses ein paar Sekunden nach dem Start an.
for _ in $(seq 1 60); do
  k3s kubectl get runtimeclass nvidia >/dev/null 2>&1 && break
  sleep 2
done
k3s kubectl get runtimeclass nvidia

schritt "kubeconfig für $TARGET_USER (Kontext $CONTEXT_NAME)"
install -d -m 0700 -o "$TARGET_USER" -g "$TARGET_GROUP" "$TARGET_HOME/.kube"
if [ -e "$TARGET_HOME/.kube/config" ]; then
  echo "$TARGET_HOME/.kube/config existiert schon, wird nicht überschrieben."
else
  install -m 0600 -o "$TARGET_USER" -g "$TARGET_GROUP" /etc/rancher/k3s/k3s.yaml "$TARGET_HOME/.kube/config"
  sudo -u "$TARGET_USER" k3s kubectl --kubeconfig "$TARGET_HOME/.kube/config" \
    config rename-context default "$CONTEXT_NAME"
fi
# Das kubectl von k3s nimmt ohne KUBECONFIG immer /etc/rancher/k3s/k3s.yaml
# (nur für root lesbar). Darum KUBECONFIG für den Benutzer fest setzen.
for rc in "$TARGET_HOME/.bashrc" "$TARGET_HOME/.profile"; do
  grep -qs 'KUBECONFIG=' "$rc" || echo 'export KUBECONFIG="$HOME/.kube/config"' >> "$rc"
  chown "$TARGET_USER:$TARGET_GROUP" "$rc"
done

schritt "NVIDIA Device Plugin"
k3s kubectl apply -f "$HERE/manifests/nvidia-device-plugin.yaml"
k3s kubectl -n kube-system rollout status ds/nvidia-device-plugin-daemonset --timeout=300s
for _ in $(seq 1 60); do
  gpus="$(k3s kubectl get node "$NODE_NAME" -o jsonpath='{.status.allocatable.nvidia\.com/gpu}')"
  [ "${gpus:-0}" -ge 1 ] && break
  sleep 2
done
[ "${gpus:-0}" -ge 1 ] || abbruch "Node meldet keine nvidia.com/gpu, Logs: k3s kubectl -n kube-system logs ds/nvidia-device-plugin-daemonset"
echo "Node $NODE_NAME meldet nvidia.com/gpu: $gpus"

schritt "Fertig"
echo "Weiter als normaler Benutzer $TARGET_USER mit: bash uebung/20_node_pruefen.sh"
echo "(Gruppenänderung für docker wirkt erst in einer neuen Shell.)"
if [ ! -e /dev/dxg ]; then
  echo "k3s lauscht auf allen Netzschnittstellen (u. a. 6443/tcp, 10250/tcp, 8472/udp)."
  echo "Nach der Messung stoppen: sudo systemctl disable --now k3s && sudo /usr/local/bin/k3s-killall.sh"
  echo "Ganz entfernen: sudo /usr/local/bin/k3s-uninstall.sh (uebung/README.md, Abschnitt Aufräumen)"
fi
