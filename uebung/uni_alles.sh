#!/usr/bin/env bash
# Messpilot in einem Rutsch, auf dem GPU-Rechner selbst ausführen (direkt oder per SSH):
#     bash uebung/uni_alles.sh            starten, oder laufenden Lauf anzeigen
#     bash uebung/uni_alles.sh --stopp    laufenden Lauf sauber abbrechen (packt Teilergebnisse)
#
# Ablauf: Vorprüfung (nur lesen), Fragen (k3s einrichten? docker-Gruppe? Zeitfenster?),
# Einrichtung mit sudo (nur was fehlt), dann im HINTERGRUND (läuft weiter, auch wenn
# Terminal oder SSH zugehen; Bereitschaft/Suspend ist währenddessen blockiert):
#   GPU-Test-Pod, Controller-Umgebung, CIFAR-10 (vom Stick oder laden), Image (vom
#   USB-Stick oder bauen), vorab ziehen, Schnelltest des Trainings (kurz anhalten,
#   fortsetzen, vergleichen; danach darf man gehen), Leerlauf, Testserien des GPU-Piloten, echtes
#   Training (ResNet-18 auf CIFAR-10, mit WORKLOAD=gpt2 GPT-2 small auf WikiText-103:
#   durchgehend und mit Pausen, dann Bitvergleich),
#   zweiter Leerlauf, Volllast, Auswertung, alles in ~/ba-uni-ergebnis-*.tar.gz packen.
# Steckt ein beschreibbarer USB-Stick, liegt alle USB_INTERVALL Sekunden ein
# Zwischenstand und am Ende das Archiv in <stick>/ba-ergebnisse/. Auf Wunsch kommt
# das Archiv am Ende zusätzlich auf GitHub, in einen eigenen Branch ergebnisse/<lauf>.
#
# Einstellbar per Umgebungsvariable (Standardwerte in Klammern):
#   IDLE_SECONDS (600) Leerlauf am Anfang   SERIES (2) Testserien des Piloten
#   IDLE2_SECONDS (300) Leerlauf danach     LOAD_SECONDS (180) Volllast am Ende
#   ECHTES_TRAINING (ja | nein)             TRAIN_MINUTES (90) Dauer eines Trainingslaufs
#   PAUSES (3) Pausen im zweiten Lauf       PAUSE_SECONDS (600) Länge jeder Pause
#   CARBON_POLICY (leer) JSON für Start-only und D-vorsichtig; siehe m1/CARBON_POLICY.md
#   CARBON_BUDGET_SECONDS (kein Standard) Zeitbudget je Forecast-Arm ab eigener Freigabe
#   TRAIN_BATCH (128; GPT-2: 4)             TRAIN_PRECISION (bf16 | tf32 | fp32)
#   WORKLOAD (resnet | gpt2)                gpt2: GPT-2 small auf WikiText-103 feintunen statt ResNet-18,
#                                           siehe UNI_GPT2.md; Daten kommen aus dem Branch GPT2_BRANCH
#   USB_ZIEL (erster beschreibbarer Stick)  USB_INTERVALL (600)
#   ERGEBNIS_PUSH (frage | ja | nein)       Archiv am Ende auf GitHub hochladen, dann abmelden
#   HERUNTERFAHREN (frage | ja | nein)      Rechner nach dem Lauf ausschalten (auch nach Fehler)
#   RAPL (frage | ja | nein)                CPU-Energie: Zähler per sudo nur für dich, nur während des Laufs
#   WANDMESSUNG (auto | ja | nein)          ganzer PC an der Steckdose über Plugwise-Stick und Circle+;
#                                           auto: nur wenn Stick, dialout-Gruppe und PLUGWISE_VENV da sind
#   PLUGWISE_VENV (~/.venvs/plugwise)       Umgebung mit plugwise-usb, siehe UNI_VERGLEICH.md
#   CTX, NODE, RUNTIME_CLASS, STATE_ROOT    sonst automatisch erkannt
#   K3S_INSTALLIEREN (frage | ja | nein)    nur relevant, wenn kein Kubernetes da ist
#   BESTAETIGT=1  Zeitfenster-Frage überspringen;  TROTZDEM=1  fremde GPU-Prozesse ignorieren
set -uo pipefail
umask 022

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
SELF="$HERE/uni_alles.sh"
VENV="$HOME/.venvs/ba-m1-gpu-controller"
ACTIVE="$HOME/ba-uni-lauf-aktiv"
IDLE_SECONDS="${IDLE_SECONDS:-600}"
IDLE2_SECONDS="${IDLE2_SECONDS:-300}"
LOAD_SECONDS="${LOAD_SECONDS:-180}"
SERIES="${SERIES:-2}"
ECHTES_TRAINING="${ECHTES_TRAINING:-ja}"
HERUNTERFAHREN="${HERUNTERFAHREN:-frage}"
RAPL="${RAPL:-frage}"
TRAIN_MINUTES="${TRAIN_MINUTES:-90}"
PAUSES="${PAUSES:-3}"
PAUSE_SECONDS="${PAUSE_SECONDS:-600}"
WORKLOAD="${WORKLOAD:-resnet}"
if [ "$WORKLOAD" = gpt2 ]; then TRAIN_BATCH="${TRAIN_BATCH:-4}"; else TRAIN_BATCH="${TRAIN_BATCH:-128}"; fi
GPT2_PPL_MAX="${GPT2_PPL_MAX:-100}"
TRAIN_PRECISION="${TRAIN_PRECISION:-bf16}"
TRAIN_WIDTH="${TRAIN_WIDTH:-64}"
USB_INTERVALL="${USB_INTERVALL:-600}"
SAMPLE_INTERVAL="${SAMPLE_INTERVAL:-0.2}"
WANDMESSUNG="${WANDMESSUNG:-auto}"
PLUGWISE_VENV="${PLUGWISE_VENV:-$HOME/.venvs/plugwise}"
PLUGWISE_GERAETE="${PLUGWISE_GERAETE:-/dev/serial/by-id/*}"
REGISTRY_IMAGE="${REGISTRY_IMAGE:-registry:3.1.2}"
export KUBECONFIG="${KUBECONFIG:-$HOME/.kube/config}"
export PATH="$HOME/.local/bin:$PATH:/usr/lib/wsl/lib"

# shellcheck source=uebung/gemeinsam.sh
source "$HERE/gemeinsam.sh"
k() { kubectl --context "$CTX" --request-timeout=15s "$@"; }
in_gruppe() { getent group "$1" | cut -d: -f4 | tr ',' '\n' | grep -qx "$(id -un)"; }
port_belegt() { ss -ltnH "sport = :$1" 2>/dev/null | grep -q .; }

# ---------------------------------------------------------------- Vordergrund

zuschauen() {
  local run="$1"
  info "Log: $run/lauf.log   (Strg+C beendet nur das Zuschauen, der Lauf geht weiter)"
  for _ in $(seq 1 50); do [ -f "$run/pid" ] && break; sleep 0.2; done
  [ -f "$run/pid" ] || abbruch "Hintergrundlauf ist nicht gestartet, siehe $run/lauf.log"
  tail --pid="$(cat "$run/pid")" -n +1 -f "$run/lauf.log"
}

laeuft() {  # gibt den aktiven Laufordner aus, falls ein Lauf lebt
  local run
  run="$(readlink -f "$ACTIVE" 2>/dev/null)" || return 1
  [ -n "$run" ] && [ -f "$run/pid" ] && kill -0 "$(cat "$run/pid")" 2>/dev/null && echo "$run"
}

stoppen() {
  local run pid pgid
  run="$(laeuft)" || { info "Kein laufender Messlauf."; return 0; }
  pid="$(cat "$run/pid")"
  pgid="$(ps -o pgid= -p "$pid" | tr -d ' ')"
  info "Stoppe $(basename "$run"). Aufräumen und Packen dauert bis zu 4 Minuten ..."
  touch "$run/kein-herunterfahren"  # wer von Hand stoppt, sitzt davor
  kill -TERM -- "-$pgid"
  tail --pid="$pid" -n 0 -f "$run/lauf.log"
}

vorpruefung() {
  schritt "Vorprüfung (nur lesen, ändert nichts)"
  [ "$(uname -m)" = x86_64 ] || abbruch "nur x86_64 wird unterstützt"
  [ "$(id -u)" -ne 0 ] || abbruch "nicht als root starten, sondern als normaler Benutzer"
  werkzeuge_pruefen curl git ss ip md5sum sha256sum
  command -v nvidia-smi >/dev/null || abbruch "nvidia-smi fehlt: kein NVIDIA-Treiber auf diesem Rechner"
  local gpu driver apps
  gpu="$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | head -1)"
  driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')"
  info "GPU: $gpu, Treiber $driver"
  if [ "$(printf '%s\n%s\n' 570.124.06 "$driver" | sort -V | head -1)" != 570.124.06 ]; then
    abbruch "Treiber $driver ist älter als 570.124.06 (Vorgabe des Piloten): Admin fragen"
  fi
  apps="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | grep -v '^\s*$' || true)"
  if [ -n "$apps" ] && [ "${TROTZDEM:-0}" != 1 ]; then
    info "Auf der GPU laufen gerade Programme:"; info "$apps"
    abbruch "GPU ist nicht frei (Zeitfenster absprechen; TROTZDEM=1 ignoriert das, verfälscht aber die Messung)"
  fi
  wand_vorpruefung

  INSTALL_K3S=0
  if ! kubectl version --request-timeout=10s >/dev/null 2>&1; then
    info "Kein erreichbares Kubernetes (KUBECONFIG=$KUBECONFIG)."
    [ -x /usr/local/bin/k3s ] && info "k3s ist installiert, aber gestoppt (kein Autostart nach Neustart): die Einrichtung startet es nur."
    [ "${K3S_INSTALLIEREN:-frage}" != nein ] || abbruch "kein Kubernetes und K3S_INSTALLIEREN=nein"
    if [ ! -x /usr/local/bin/k3s ]; then
      local port routes
      for port in 6443 10250; do
        port_belegt "$port" && abbruch "Port $port ist belegt: hier läuft vermutlich ein anderes Kubernetes. Nichts installieren, Besitzer fragen"
      done
      routes="$(ip -4 route 2>/dev/null | grep -E '^10\.4[23]\.' || true)"
      [ -z "$routes" ] || abbruch "Netz 10.42/10.43 ist schon vergeben (k3s braucht es): $routes"
    fi
    INSTALL_K3S=1
  fi

  if docker info >/dev/null 2>&1; then
    DOCKER_STATUS=ok
  elif command -v docker >/dev/null && in_gruppe docker; then
    DOCKER_STATUS=sg       # Gruppe vorhanden, gilt aber erst in einer neuen Sitzung
  elif command -v docker >/dev/null; then
    DOCKER_STATUS=gruppe   # Docker da, Benutzer nicht in der Gruppe
  elif [ "$INSTALL_K3S" = 1 ]; then
    DOCKER_STATUS=neu      # wird mit k3s zusammen installiert
  else
    abbruch "Docker fehlt, Kubernetes ist aber schon da. Installieren: sudo apt-get install -y docker.io"
  fi

  # Image (rund 11 GB) liegt am Ende dreifach vor: Docker, Registry, Kubernetes.
  local free_gb dir
  for dir in "$HOME" /var/lib; do
    free_gb="$(df -BG --output=avail "$dir" | tail -1 | tr -dc 0-9)"
    [ "${free_gb:-0}" -ge 20 ] || abbruch "nur ${free_gb} GB frei unter $dir (gebraucht rund 40 GB): Platz schaffen oder Admin fragen"
    [ "${free_gb:-0}" -ge 40 ] || info "WARNUNG: nur ${free_gb} GB frei unter $dir, rund 40 GB werden gebraucht"
  done
  [ -e /dev/dxg ] && info "Hinweis WSL: freier Platz innen sagt nichts über das Windows-Laufwerk der virtuellen Platte."
  local url urls=(https://registry-1.docker.io/v2/ https://nvcr.io/v2/ https://download.pytorch.org/whl/cu128/ https://github.com/)
  [ "$INSTALL_K3S" = 1 ] && urls+=(https://get.k3s.io/ https://nvidia.github.io/libnvidia-container/gpgkey https://download.docker.com/)
  case "$WORKLOAD" in resnet|gpt2) ;; *) abbruch "WORKLOAD muss resnet oder gpt2 sein" ;; esac
  if [ "$ECHTES_TRAINING" != nein ] && [ "$WORKLOAD" = gpt2 ]; then
    if gpt2_daten_ok; then
      info "GPT-2-Daten gefunden und geprüft: kein Download nötig."
    else
      GIT_TERMINAL_PROMPT=0 git -C "$REPO" ls-remote --exit-code origin "refs/heads/$GPT2_BRANCH" >/dev/null 2>&1 \
        || abbruch "GPT-2-Daten fehlen unter $DATEN/gpt2, und der Branch $GPT2_BRANCH ist auf GitHub nicht erreichbar (angemeldet? gh auth login)"
      info "GPT-2-Daten nicht da: werden von GitHub geholt (Branch $GPT2_BRANCH, rund 800 MB)."
    fi
  elif [ "$ECHTES_TRAINING" != nein ]; then
    if [ -f "$DATEN/$CIFAR_NAME" ] || [ -n "$(stick_datei "$CIFAR_NAME")" ]; then
      info "CIFAR-10 gefunden: kein Download nötig."
    else
      info "CIFAR-10 nicht auf dem Stick: wird geladen (162 MB)."
      urls+=("$CIFAR_URL")
    fi
  fi
  for url in "${urls[@]}"; do
    curl -s -o /dev/null -m 10 "$url" || info "WARNUNG: $url nicht erreichbar (Proxy? Firewall?)"
  done
  [ -n "$(stick_datei "ba-m1-gpu-$(git -C "$REPO" rev-parse --short=12 HEAD).tar.gz")" ] \
    && info "Image auf dem Stick gefunden: kein Download und kein Bau nötig." \
    || info "Kein passendes Image auf dem Stick: wird gebaut (rund 3 GB Download, 10 bis 15 Minuten)."

  info ""
  [ "$INSTALL_K3S" = 1 ] && info "Wird installiert (sudo): NVIDIA Container Toolkit (falls fehlt), Docker (falls fehlt), k3s, NVIDIA Device Plugin"
  [ "$DOCKER_STATUS" = gruppe ] && info "Wird geändert (sudo): dein Benutzer kommt in die Gruppe docker"
  local training_min=0
  if [ "$ECHTES_TRAINING" != nein ]; then
    if [ -n "${CARBON_POLICY:-}" ]; then
      [ -f "$CARBON_POLICY" ] || abbruch "CARBON_POLICY ist keine lesbare Datei"
      [[ "${CARBON_BUDGET_SECONDS:-}" =~ ^[1-9][0-9]{0,4}$ ]] && [ "$CARBON_BUDGET_SECONDS" -lt 86400 ] \
        || abbruch "CARBON_BUDGET_SECONDS muss 1 bis 86399 Sekunden sein"
      training_min=$(( TRAIN_MINUTES + 2 * CARBON_BUDGET_SECONDS / 60 + 10 ))
      info "Plan: Leerlauf ${IDLE_SECONDS}s, ${SERIES} Testserien, Referenz ${TRAIN_MINUTES} min," \
           "Start-only und D-vorsichtig mit je ${CARBON_BUDGET_SECONDS}s Zeitbudget (nacheinander)," \
           "Leerlauf ${IDLE2_SECONDS}s, Volllast ${LOAD_SECONDS}s"
    else
    training_min=$(( 2 * TRAIN_MINUTES + PAUSES * PAUSE_SECONDS / 60 + 10 ))
    info "Plan: Leerlauf ${IDLE_SECONDS}s, ${SERIES} Testserien, echtes Training 2 x ${TRAIN_MINUTES} min" \
         "mit ${PAUSES} Pausen von ${PAUSE_SECONDS}s, Leerlauf ${IDLE2_SECONDS}s, Volllast ${LOAD_SECONDS}s"
    fi
  else
    info "Plan: Leerlauf ${IDLE_SECONDS}s, ${SERIES} Testserien, Leerlauf ${IDLE2_SECONDS}s, Volllast ${LOAD_SECONDS}s"
  fi
  info "Dauer: grob $(( (IDLE_SECONDS + IDLE2_SECONDS + LOAD_SECONDS) / 60 + SERIES * 6 + training_min + 15 + 10 * INSTALL_K3S )) Minuten"
  local ziel
  if ziel="$(usb_ziel)"; then
    info "Sicherung auf den Stick: $ziel/ba-ergebnisse (alle ${USB_INTERVALL}s und am Ende). Stick drin lassen."
  else
    info "Kein beschreibbarer USB-Stick gefunden: Ergebnisse nur unter ~/ (Stick einstecken oder USB_ZIEL=<ordner>)."
  fi
}

vorher_sichern() {  # Zustand VOR jeder Änderung, für einen sauberen Rückbau
  [ -f "$HOME/ba-vorher.txt" ] && return
  {
    echo "# Zustand vor der Einrichtung, $(date)"; id
    dpkg -l 2>/dev/null | grep -E 'docker|containerd|runc|nvidia-container|k3s' || echo "(keine passenden Pakete)"
    for unit in docker containerd k3s; do echo "$unit: $(systemctl is-enabled "$unit" 2>&1) / $(systemctl is-active "$unit" 2>&1)"; done
    getent group docker || echo "(keine Gruppe docker)"
    ls /etc/apt/sources.list.d/
  } > "$HOME/ba-vorher.txt" 2>&1
}

einrichten() {
  if [ "$INSTALL_K3S" = 1 ] || [ "$DOCKER_STATUS" = gruppe ]; then
    vorher_sichern
    info "Zustand vorher gesichert: ~/ba-vorher.txt"
  fi
  if [ "$INSTALL_K3S" = 1 ]; then
    schritt "Einrichtung mit sudo (Toolkit, Docker, k3s, Device Plugin)"
    sudo bash "$HERE/10_node_einrichten.sh" || abbruch "Einrichtung fehlgeschlagen, siehe Meldungen oben"
    kubectl version --request-timeout=10s >/dev/null 2>&1 || abbruch "Kubernetes nach der Einrichtung nicht erreichbar"
  fi
  if [ "$DOCKER_STATUS" = gruppe ]; then
    sudo gpasswd -a "$(id -un)" docker || abbruch "konnte dich nicht zur Gruppe docker hinzufügen"
  fi
  if docker info >/dev/null 2>&1; then
    DOCKER_MODE=direkt
  elif in_gruppe docker && command -v sg >/dev/null; then
    DOCKER_MODE=sg
  elif in_gruppe docker; then
    # Ubuntu 26.04 hat kein sg/newgrp mehr. "sudo -u ich" liest die Gruppen
    # frisch aus /etc/group, damit gilt docker ohne neu anmelden.
    sudo -v || abbruch "sudo nötig, um die neue Gruppe docker ohne neu anmelden zu nutzen"
    sudo -u "$(id -un)" docker info >/dev/null 2>&1 || abbruch "kein Zugriff auf Docker, auch nicht über sudo -u $(id -un)"
    DOCKER_MODE=sudo
  else
    abbruch "kein Zugriff auf Docker"
  fi
}

cluster_erkennen() {
  CTX="${CTX:-$(kubectl config current-context 2>/dev/null)}"
  [ -n "$CTX" ] || abbruch "kein Kubernetes-Kontext gesetzt: CTX=<name> angeben (kubectl config get-contexts)"
  if [ -z "${NODE:-}" ]; then
    mapfile -t gpu_nodes < <(k get nodes -o jsonpath='{range .items[*]}{.metadata.name}{" "}{.status.allocatable.nvidia\.com/gpu}{"\n"}{end}' \
      | awk '$2 ~ /^[0-9]+$/ && $2 > 0 {print $1}')
    [ "${#gpu_nodes[@]}" -ge 1 ] || abbruch "kein Node meldet nvidia.com/gpu (Device Plugin fehlt?)"
    [ "${#gpu_nodes[@]}" -eq 1 ] || abbruch "mehrere GPU-Nodes (${gpu_nodes[*]}): NODE=<name> angeben"
    NODE="${gpu_nodes[0]}"
  fi
  # Controller und Pod teilen sich Dateien: der Node muss DIESER Rechner sein.
  local node_ips ip mine=0
  node_ips="$(k get node "$NODE" -o jsonpath='{range .status.addresses[*]}{.address}{" "}{end}')"
  for ip in $node_ips; do
    case " $(hostname -I 2>/dev/null) $(hostname) $(hostname -f 2>/dev/null) " in *" $ip "*) mine=1 ;; esac
  done
  [ "$mine" = 1 ] || abbruch "GPU-Node $NODE ($node_ips) ist nicht dieser Rechner: Skript auf dem GPU-Node selbst starten"
  if [ -z "${RUNTIME_CLASS+x}" ]; then
    RUNTIME_CLASS=""
    k get runtimeclass nvidia >/dev/null 2>&1 && RUNTIME_CLASS=nvidia
  fi
  if [ -z "${STATE_ROOT:-}" ]; then
    local cand
    for cand in "$HOME/ba-m1-gpu-state" "/var/tmp/$(id -un)-ba-m1-gpu-state"; do
      mkdir -p "$cand" 2>/dev/null || continue
      case "$(findmnt -no FSTYPE -T "$cand")" in ext4|xfs|btrfs) STATE_ROOT="$(realpath "$cand")"; break ;; esac
    done
    [ -n "${STATE_ROOT:-}" ] || abbruch "kein lokaler ext4/xfs/btrfs-Ordner gefunden: STATE_ROOT=<pfad> angeben"
  fi
  info "Kontext $CTX, GPU-Node $NODE, RuntimeClass ${RUNTIME_CLASS:-(keine)}, Daten $STATE_ROOT, Docker $DOCKER_MODE"
}

rapl_lesbar() { cat /sys/class/powercap/intel-rapl:0/energy_uj >/dev/null 2>&1; }

rapl_vorbereiten() {  # klärt vor dem Start, ob die CPU-Zähler für den Lauf freigegeben werden
  if ! ls /sys/class/powercap/intel-rapl:*/energy_uj >/dev/null 2>&1; then
    [ "$RAPL" = ja ] && info "WARNUNG: keine RAPL-Zähler unter /sys/class/powercap, es wird nur die GPU gemessen."
    RAPL=nein; return 0
  fi
  if rapl_lesbar; then
    info "RAPL ist schon lesbar: CPU-Energie wird mitgemessen."; RAPL=nein; return 0
  fi
  if [ "$RAPL" = frage ]; then
    frage "CPU-Energie (RAPL) mitmessen? Die Zähler werden per sudo nur für dich und nur bis zum Ende des Laufs lesbar." \
      && RAPL=ja || RAPL=nein
  fi
  if [ "$RAPL" = ja ]; then
    sudo -v || { info "WARNUNG: ohne sudo kein RAPL, es wird nur die GPU gemessen."; RAPL=nein; }
  fi
}

rapl_freigeben() {  # run: nach dem Start des Hintergrunds, vor dem Sampler; Wächter setzt am Ende zurück
  local pid="" i
  for i in $(seq 1 60); do
    pid="$(cat "$1/pid" 2>/dev/null)" && [ -n "$pid" ] && break
    sleep 1
  done
  if [ -z "$pid" ]; then
    info "WARNUNG: Hintergrundprozess nicht gefunden, RAPL bleibt gesperrt."
  elif sudo bash "$HERE/messung/rapl_rechte.sh" freigeben "$(id -un)" "$pid" >/dev/null && rapl_lesbar; then
    info "RAPL: CPU-Zähler lesbar nur für $(id -un), bis der Lauf endet."
  else
    info "WARNUNG: RAPL-Freigabe fehlgeschlagen, es wird nur die GPU gemessen."
  fi
}

vordergrund() {
  local run
  if run="$(laeuft)"; then
    info "Es läuft bereits ein Messlauf: $run"
    zuschauen "$run"
    return
  fi
  vorpruefung
  echo
  if [ "$INSTALL_K3S" = 1 ] && [ "${K3S_INSTALLIEREN:-frage}" != ja ]; then
    frage "Kubernetes (k3s) mit GPU-Unterstützung einrichten? Braucht sudo, 5 bis 10 Minuten." || abbruch "ohne Kubernetes geht es nicht"
  fi
  if [ "$DOCKER_STATUS" = gruppe ]; then
    frage "Docker ist da, aber ohne Zugriff. Dich mit sudo zur Gruppe docker hinzufügen?" || abbruch "ohne Docker-Zugriff kein Image"
  fi
  if [ "${BESTAETIGT:-0}" != 1 ]; then
    frage "Ist das GPU-Zeitfenster abgesprochen (keine anderen Jobs auf der GPU)?" || abbruch "erst Zeitfenster absprechen"
  fi
  push_vorbereiten
  if [ "$HERUNTERFAHREN" = frage ]; then
    frage "Rechner am Ende ausschalten (auch wenn etwas schiefgeht; Ergebnisse sind dann schon gesichert)?" \
      && HERUNTERFAHREN=ja || HERUNTERFAHREN=nein
  fi
  if [ "$HERUNTERFAHREN" = ja ]; then
    sudo -v || abbruch "sudo nötig, um den Rechner am Ende auszuschalten (oder HERUNTERFAHREN=nein)"
  fi
  rapl_vorbereiten
  einrichten
  cluster_erkennen

  run="$HOME/ba-uni-lauf-$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$run"
  ln -sfn "$run" "$ACTIVE"
  {
    printf 'CTX=%q\nNODE=%q\nRUNTIME_CLASS=%q\nSTATE_ROOT=%q\n' "$CTX" "$NODE" "$RUNTIME_CLASS" "$STATE_ROOT"
    printf 'IDLE_SECONDS=%q\nIDLE2_SECONDS=%q\nLOAD_SECONDS=%q\nSERIES=%q\n' "$IDLE_SECONDS" "$IDLE2_SECONDS" "$LOAD_SECONDS" "$SERIES"
    printf 'ECHTES_TRAINING=%q\nTRAIN_MINUTES=%q\nPAUSES=%q\nPAUSE_SECONDS=%q\nTRAIN_BATCH=%q\nTRAIN_PRECISION=%q\nTRAIN_WIDTH=%q\n' \
      "$ECHTES_TRAINING" "$TRAIN_MINUTES" "$PAUSES" "$PAUSE_SECONDS" "$TRAIN_BATCH" "$TRAIN_PRECISION" "$TRAIN_WIDTH"
    printf 'USB_ZIEL=%q\nUSB_INTERVALL=%q\nERGEBNIS_PUSH=%q\nCIFAR_MD5=%q\n' "${USB_ZIEL:-}" "$USB_INTERVALL" "$ERGEBNIS_PUSH" "$CIFAR_MD5"
    printf 'WORKLOAD=%q\nGPT2_BRANCH=%q\nGPT2_PPL_MAX=%q\n' "$WORKLOAD" "$GPT2_BRANCH" "$GPT2_PPL_MAX"
    printf 'HERUNTERFAHREN=%q\n' "$HERUNTERFAHREN"
    printf 'WANDMESSUNG=%q\nPLUGWISE_VENV=%q\n' "$WANDMESSUNG" "$PLUGWISE_VENV"
    printf 'CARBON_POLICY=%q\nCARBON_BUDGET_SECONDS=%q\n' "${CARBON_POLICY:-}" "${CARBON_BUDGET_SECONDS:-}"
  } > "$run/einstellungen.env"
  # Bereitschaft und Leerlauf-Aktionen blockieren, solange der Lauf lebt.
  local inhibit=""
  if systemd-inhibit --what=sleep:idle --who=BA --why=Test --mode=block true >/dev/null 2>&1; then
    inhibit="systemd-inhibit --what=sleep:idle --who=BA-Messlauf --why=GPU-Messung --mode=block"
  else
    info "WARNUNG: Bereitschaft lässt sich nicht blockieren. Energiesparen von Hand ausschalten!"
  fi
  if [ "$DOCKER_MODE" = sg ]; then
    setsid nohup sg docker -c "$inhibit bash '$SELF' --hintergrund '$run'" > "$run/lauf.log" 2>&1 < /dev/null &
  elif [ "$DOCKER_MODE" = sudo ]; then
    # sudo setzt die Umgebung zurück: was der Hintergrund braucht, per env mitgeben.
    # shellcheck disable=SC2086
    # DBUS/XDG: damit der Hintergrund am Ende das GitHub-Login aus dem Schlüsselbund lesen kann.
    sudo -b -u "$(id -un)" -- env KUBECONFIG="$KUBECONFIG" SAMPLE_INTERVAL="$SAMPLE_INTERVAL" REGISTRY_IMAGE="$REGISTRY_IMAGE" \
      DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-}" XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-}" \
      setsid nohup $inhibit bash "$SELF" --hintergrund "$run" > "$run/lauf.log" 2>&1 < /dev/null
  else
    # shellcheck disable=SC2086
    setsid nohup $inhibit bash "$SELF" --hintergrund "$run" > "$run/lauf.log" 2>&1 < /dev/null &
  fi
  schritt "Messlauf läuft jetzt im Hintergrund"
  [ "$RAPL" = ja ] && rapl_freigeben "$run"
  if [ "$HERUNTERFAHREN" = ja ]; then
    # Als eigener Systemdienst: läuft auch weiter, wenn die Sitzung endet, und klappt per SSH.
    if sudo systemd-run --quiet --collect --unit="ba-herunterfahren-$(basename "$run")" \
        bash "$HERE/herunterfahren_wenn_fertig.sh" "$run"; then
      info "Nach dem Lauf schaltet sich der Rechner aus. Doch nicht: touch $run/kein-herunterfahren"
    else
      info "WARNUNG: Ausschalten am Ende ließ sich nicht vormerken. Der Rechner bleibt an."
    fi
  fi
  info "Wenn \"Schnelltest bestanden\" kommt, darfst du gehen."
  info "Terminal darf zu (nicht abmelden, Sperren geht). Fortschritt: bash ~/BA/uebung/uni_alles.sh"
  zuschauen "$run"
}

# ---------------------------------------------------------------- Hintergrund

RUN=""
STEP="Start"
SAMPLER_PID=""
SAMPLER_WARNUNG=""  # gesetzt, wenn der Sampler vor dem Ende schon weg war
WAND_PID=""
WAND_WARNUNG=""  # gesetzt, wenn die Wandmessung nicht startete oder vorzeitig endete
ABWEICHUNG=""  # Bitvergleiche, die nicht übereinstimmen; der Lauf endet dann als FEHLER
USB_PID=""
NS=""
FINISHED=0

mark() { printf '{"utc": %s, "mark": "%s"}\n' "$(date +%s.%N)" "$1" >> "$RUN/marks.jsonl"; }
fehler() { echo "FEHLER in Schritt \"$STEP\": $*" >&2; exit 1; }

wand_hindernis() {  # gibt aus, was der Wandmessung fehlt; leer, wenn alles da ist
  if [ ! -x "$PLUGWISE_VENV/bin/python" ]; then
    echo "keine Umgebung $PLUGWISE_VENV mit plugwise-usb (siehe UNI_VERGLEICH.md)"
  elif ! compgen -G "$PLUGWISE_GERAETE" >/dev/null; then
    echo "kein Plugwise-Stick eingesteckt"
  elif ! id -nG | tr ' ' '\n' | grep -qx dialout; then
    echo "Gruppe dialout fehlt in dieser Sitzung (sudo usermod -aG dialout \$USER, dann ab- und wieder anmelden)"
  fi
}

wand_vorpruefung() {  # nur lesen
  [ "$WANDMESSUNG" = nein ] && { info "Wandmessung: aus (WANDMESSUNG=nein)"; return 0; }
  local grund
  grund="$(wand_hindernis)"
  if [ -z "$grund" ]; then
    info "Wandmessung: Plugwise-Stick gefunden, der ganze PC wird an der Steckdose mitgemessen"
  elif [ "$WANDMESSUNG" = ja ]; then
    abbruch "WANDMESSUNG=ja, aber $grund"
  else
    info "Wandmessung: aus, $grund"
  fi
}

wandmessung_starten() {  # Plugwise-Logger neben dem Sampler; gleiche Stoppdatei
  [ "$WANDMESSUNG" = nein ] && return 0
  local grund i
  grund="$(wand_hindernis)"
  if [ -z "$grund" ]; then
    "$PLUGWISE_VENV/bin/python" "$HERE/messung/plugwise_logger.py" --output "$RUN/wand.jsonl" \
      --stop-file "$RUN/sampler.stop" --max-seconds 604800 2> "$RUN/wand.log" &
    WAND_PID=$!
    # Verbinden plus bis zu vier Funkversuche ans Circle+ (je bis zu 15 s).
    for i in $(seq 1 120); do
      [ -s "$RUN/wand.jsonl" ] && break
      kill -0 "$WAND_PID" 2>/dev/null || break
      sleep 1
    done
    if [ -s "$RUN/wand.jsonl" ] && kill -0 "$WAND_PID" 2>/dev/null; then
      info "Wandmessung läuft (Plugwise, $(grep -o '"circle": {"mac": "[^"]*"' "$RUN/wand.jsonl" | head -1 | sed 's/.*"mac": //'))"
      return 0
    fi
    kill "$WAND_PID" 2>/dev/null
    wait "$WAND_PID" 2>/dev/null
    WAND_PID=""
    grund="Logger startete nicht: $(tail -2 "$RUN/wand.log" 2>/dev/null | tr '\n' ' ')"
  fi
  [ "$WANDMESSUNG" = ja ] && fehler "Wandmessung verlangt, aber $grund"
  WAND_WARNUNG="ohne Wandmessung, nur GPU und CPU gemessen ($grund)"
  info "WARNUNG: $WAND_WARNUNG"
}

ende() {
  local rc=$?
  [ "$FINISHED" = 1 ] && return
  FINISHED=1
  trap '' TERM INT
  schritt "Auswerten und Ergebnisse packen"
  if [ -n "$SAMPLER_PID" ]; then
    kill -0 "$SAMPLER_PID" 2>/dev/null \
      || SAMPLER_WARNUNG="Messung endete vorzeitig um $(date -d "@$(stat -c %Y "$RUN/samples.jsonl")" '+%d.%m.%Y %H:%M'), Energie danach fehlt"
    touch "$RUN/sampler.stop"
    wait "$SAMPLER_PID" 2>/dev/null
  fi
  if [ -n "$WAND_PID" ]; then
    kill -0 "$WAND_PID" 2>/dev/null \
      || WAND_WARNUNG="Wandmessung endete vorzeitig um $(date -d "@$(stat -c %Y "$RUN/wand.jsonl")" '+%d.%m.%Y %H:%M'), siehe wand.log"
    touch "$RUN/sampler.stop"
    wait "$WAND_PID" 2>/dev/null
  fi
  [ -n "$USB_PID" ] && kill "$USB_PID" 2>/dev/null && wait "$USB_PID" 2>/dev/null
  # Eigene Hilfs-Pods (Vorab, Volllast) nie weiterlaufen lassen.
  [ -n "$NS" ] && k delete namespace "$NS" --wait=false >/dev/null 2>&1
  if [ -x "$VENV/bin/python" ] && [ -f "$RUN/samples.jsonl" ]; then
    "$VENV/bin/python" "$HERE/messung/auswerten.py" "$RUN" > "$RUN/auswertung.log" 2>&1 \
      || echo "Auswertung fehlgeschlagen, siehe auswertung.log"
    if [ -d "$RUN/training/referenz" ]; then
      "$VENV/bin/python" "$HERE/messung/training_auswerten.py" "$RUN" >> "$RUN/auswertung.log" 2>&1 \
        || echo "Auswertung des Trainings fehlgeschlagen, siehe auswertung.log"
    fi
  fi
  if [ -x "$VENV/bin/python" ] && [ -s "$RUN/wand.jsonl" ]; then
    "$VENV/bin/python" "$HERE/messung/wand_auswerten.py" "$RUN" >> "$RUN/auswertung.log" 2>&1 \
      || echo "Auswertung der Wandmessung fehlgeschlagen, siehe auswertung.log"
  fi
  # Checkpoints (ResNet rund 90 MB, GPT-2 rund 1,5 GB) nicht ins Archiv: GitHub nimmt höchstens 100 MB je Datei.
  find "$RUN" -name '*.pt' -delete 2>/dev/null
  local name archive
  name="$(basename "$RUN")"
  archive="$HOME/ba-uni-ergebnis-${name#ba-uni-lauf-}.tar.gz"
  # STATUS und Zusammenfassung zuerst, damit beides im Archiv und im Log steckt.
  if [ "$rc" -eq 0 ]; then
    printf 'FERTIG %s\nArchiv: %s\n' "$(date '+%d.%m.%Y %H:%M')" "$archive" > "$RUN/STATUS"
  else
    printf 'FEHLER in Schritt "%s" (%s). Teilergebnisse: %s\n' "$STEP" "$(date '+%d.%m.%Y %H:%M')" "$archive" > "$RUN/STATUS"
  fi
  [ -n "$SAMPLER_WARNUNG" ] && echo "WARNUNG: $SAMPLER_WARNUNG" >> "$RUN/STATUS"
  [ -n "$WAND_WARNUNG" ] && echo "WARNUNG: $WAND_WARNUNG" >> "$RUN/STATUS"
  [ -f "$RUN/zusammenfassung.md" ] && { echo; cat "$RUN/zusammenfassung.md"; }
  echo; cat "$RUN/STATUS"
  tar -czf "$archive" -C "$(dirname "$RUN")" "$name" && ln -sfn "$archive" "$HOME/ba-uni-ergebnis-neuestes.tar.gz"
  usb_sichern "$archive"
  ergebnis_pushen "$archive"
}

warte_pod() {  # name timeout_s: 0 bei Succeeded, 1 bei Fehler oder Zeitablauf
  local name="$1" end=$((SECONDS + $2)) phase reason
  while [ "$SECONDS" -lt "$end" ]; do
    phase="$(k -n "$NS" get pod "$name" -o jsonpath='{.status.phase}' 2>/dev/null)"
    reason="$(k -n "$NS" get pod "$name" -o jsonpath='{.status.containerStatuses[0].state.waiting.reason}' 2>/dev/null)"
    case "$phase" in Succeeded) return 0 ;; Failed) return 1 ;; esac
    case "$reason" in ImagePullBackOff|InvalidImageName|CreateContainerConfigError|CreateContainerError|RunContainerError) return 1 ;; esac
    sleep 3
  done
  return 1
}

pod_json() {  # name image gpu(0/1) command...; optional CPU_LIMIT, MEM_LIMIT, MOUNTS="host:pod:ro|rw;..."
  NAME="$1" IMAGE_REF="$2" GPU="$3" HOSTLABEL="$HOSTLABEL" RC="$RUNTIME_CLASS" NS="$NS" \
    CPU_LIMIT="${CPU_LIMIT:-1}" MEM_LIMIT="${MEM_LIMIT:-4Gi}" MOUNTS="${MOUNTS:-}" \
    "$VENV/bin/python" - "${@:4}" <<'PY'
import json, os, sys
limits = {"cpu": os.environ["CPU_LIMIT"], "memory": os.environ["MEM_LIMIT"]}
spec = {"restartPolicy": "Never", "automountServiceAccountToken": False,
        "nodeSelector": {"kubernetes.io/hostname": os.environ["HOSTLABEL"]},
        "securityContext": {"runAsUser": os.getuid(), "runAsGroup": os.getgid(), "runAsNonRoot": True,
                            "seccompProfile": {"type": "RuntimeDefault"}},
        "containers": [{"name": "c", "image": os.environ["IMAGE_REF"], "command": sys.argv[1:],
                        "imagePullPolicy": "IfNotPresent",
                        "resources": {"requests": {"cpu": "250m", "memory": "256Mi"}, "limits": limits},
                        "securityContext": {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}}}]}
for i, mount in enumerate(m for m in os.environ["MOUNTS"].split(";") if m):
    host, inside, mode = mount.rsplit(":", 2)
    kind = "Directory" if os.path.isdir(host) else "File"
    spec.setdefault("volumes", []).append({"name": f"v{i}", "hostPath": {"path": host, "type": kind}})
    spec["containers"][0].setdefault("volumeMounts", []).append(
        {"name": f"v{i}", "mountPath": inside, "readOnly": mode == "ro"})
if os.environ["GPU"] == "1":
    limits["nvidia.com/gpu"] = "1"
    if os.environ["RC"]:
        spec["runtimeClassName"] = os.environ["RC"]
print(json.dumps({"apiVersion": "v1", "kind": "Pod",
                  "metadata": {"name": os.environ["NAME"], "namespace": os.environ["NS"]}, "spec": spec}))
PY
}

LOAD_PY='import json,sys,time,torch
s=float(sys.argv[1]); a=torch.randn(8192,8192,device="cuda"); b=torch.randn(8192,8192,device="cuda")
for _ in range(3): a@b
torch.cuda.synchronize(); t0=time.time(); print(json.dumps({"load_start": t0}), flush=True); n=0
while time.time()-t0 < s:
    c=a@b; n+=1
    if n % 10 == 0: torch.cuda.synchronize()
torch.cuda.synchronize(); print(json.dumps({"load_end": time.time(), "matmuls": n}), flush=True)'

leerlauf() {  # marke sekunden: prüft alle 5 s auf fremde GPU-Prozesse, markiert das Fenster dann als gestört
  local ende=$((SECONDS + $2)) apps gestoert=0
  mark "${1}_start"
  while [ "$SECONDS" -lt "$ende" ]; do
    apps="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | grep -v '^[[:space:]]*$')"
    if [ -n "$apps" ] && [ "$gestoert" = 0 ]; then
      gestoert=1
      mark "${1}_gestoert"
      info "WARNUNG: GPU-Prozesse während der Leerlaufmessung, dieses Fenster zählt nicht als Leerlauf:"; info "$apps"
    fi
    sleep "$(( ende - SECONDS < 5 ? (ende - SECONDS > 0 ? ende - SECONDS : 0) : 5 ))"
  done
  mark "${1}_end"
}

registry_bereit() {
  if docker inspect ba-registry >/dev/null 2>&1; then
    docker start ba-registry >/dev/null 2>&1 || docker rm -f -v ba-registry >/dev/null 2>&1
  fi
  if ! docker inspect ba-registry >/dev/null 2>&1; then
    if ! docker image inspect "$REGISTRY_IMAGE" >/dev/null 2>&1; then
      local tar; tar="$(stick_datei "${REGISTRY_IMAGE/:/-}.tar")"
      [ -n "$tar" ] && docker load -i "$tar"
    fi
    local port
    for port in 5000 5001 5002 5003 5004 5005; do
      port_belegt "$port" && continue
      # --restart=no: nach einem Neustart des Rechners bleibt nichts von uns aktiv.
      docker run -d --restart=no --name ba-registry -p "127.0.0.1:$port:5000" "$REGISTRY_IMAGE" >/dev/null && break
      docker rm -f -v ba-registry >/dev/null 2>&1
    done
  fi
  REG_PORT="$(docker port ba-registry 5000/tcp 2>/dev/null | head -1 | sed 's/.*://')"
  [ -n "$REG_PORT" ]
}

# Je Trainingsjob: Skript unter workload/, Daten-Mount und Speicherlimit der Pods.
# GPT-2 lädt und schreibt Checkpoints von rund 1,5 GB, darum mehr Speicher.
train_skript() { [ "$WORKLOAD" = gpt2 ] && echo gpt2_wikitext.py || echo resnet_cifar.py; }
train_speicher() { [ "$WORKLOAD" = gpt2 ] && echo 12Gi || echo 8Gi; }
train_daten() { [ "$WORKLOAD" = gpt2 ] && echo "$DATEN/gpt2:/data/gpt2:ro" || echo "$DATEN/$CIFAR_NAME:/data/$CIFAR_NAME:ro"; }

# Trainings-Pod: Workload-Code und Daten nur lesbar, Ausgabe nach $RUN/training.
train_pod() {  # name gpu(0/1) argumente für das Trainingsskript ...
  local name="$1" gpu="$2"; shift 2
  local carbon_mounts=""
  if [ -n "${CARBON_ARCHIVE:-}" ]; then
    carbon_mounts=";$REPO/m1:/m1:ro;$CARBON_ARCHIVE:/forecast:ro"
  fi
  CPU_LIMIT=2 MEM_LIMIT="$(train_speicher)" \
    MOUNTS="$REPO/workload:/workload:ro;$(train_daten);$RUN/training:/out:rw$carbon_mounts" \
    pod_json "$name" "$IMAGE" "$gpu" python "/workload/$(train_skript)" "$@" | k create -f - >/dev/null
}

train_args() {  # unterordner name: gemeinsame Argumente eines Trainingslaufs
  if [ "$WORKLOAD" = gpt2 ]; then
    printf '%s\n' train --data /data/gpt2 --out "/out/$1" --label "$2" --batch "$TRAIN_BATCH" \
      --precision "$TRAIN_PRECISION"
  else
    printf '%s\n' train --data "/data/$CIFAR_NAME" --out "/out/$1" --label "$2" --batch "$TRAIN_BATCH" \
      --precision "$TRAIN_PRECISION" --width "$TRAIN_WIDTH"
  fi
}

train_lauf() {  # name timeout_s argumente...: Pod starten, warten, Log sichern, Pod löschen; 1 bei Fehler
  local name="$1" timeout="$2" rc=0; shift 2
  mark "${name//-/_}_create"
  train_pod "$name" 1 "$@" || fehler "Pod $name anlegen"
  warte_pod "$name" "$timeout" || rc=1
  k -n "$NS" logs "$name" > "$RUN/training/$name.log" 2>&1
  [ "$rc" -eq 0 ] || { tail -20 "$RUN/training/$name.log"; echo "Trainings-Pod $name lief nicht durch, siehe training/$name.log"; }
  k -n "$NS" delete pod "$name" --wait=true --timeout=120s >/dev/null 2>&1 || rc=1
  return "$rc"
}

letztes_exit() {  # events.jsonl label: utc des letzten exit-Ereignisses dieses Pods
  "$VENV/bin/python" - "$1" "$2" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
print(max(r["utc"] for r in rows if r["event"] == "exit" and r["label"] == sys.argv[2]))
PY
}

train_vergleich() {  # pod-name unterordner [vergleichsarm [ergebnisdatei]]: Bitvergleich auf der CPU
  local name="$1" dir="$2" arm="${3:-pausiert}" result="${4:-vergleich.json}" rc=0
  CPU_LIMIT=2 MEM_LIMIT="$(train_speicher)" MOUNTS="$REPO/workload:/workload:ro;$RUN/training:/out:rw" \
    pod_json "$name" "$IMAGE" 0 python "/workload/$(train_skript)" compare "/out/$dir/referenz" "/out/$dir/$arm" \
    --json-out "/out/$dir/$result" | k create -f - >/dev/null || return 1
  warte_pod "$name" 900 || rc=1
  k -n "$NS" logs "$name" > "$RUN/training/$name.log" 2>&1
  k -n "$NS" delete pod "$name" --wait=true --timeout=120s >/dev/null 2>&1 || rc=1
  [ "$rc" -eq 0 ] || return 1
  "$VENV/bin/python" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["identisch"] else 1)' \
    "$RUN/training/$dir/$result"
}

bitvergleich() {  # pod-name arm ergebnisdatei: Abweichung merken und weitermessen, ohne Ergebnis abbrechen
  train_vergleich "$1" . "$2" "$3" && return 0
  [ -f "$RUN/training/$3" ] || fehler "Bitvergleich $2 ohne Ergebnis, siehe training/$1.log"
  "$VENV/bin/python" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["identisch"] else 1)' \
    "$RUN/training/$3" && return 0
  info "WARNUNG: $2 weicht von der Referenz ab, siehe training/$3. Der Lauf geht weiter und endet als FEHLER."
  ABWEICHUNG="${ABWEICHUNG:+$ABWEICHUNG, }$2"
}

schnelltest_lauf() {  # 60 Schritte durchgehend und mit einem Halt bei 30, dann Vergleich; 1 wenn ein Pod scheitert
  local -a common
  mkdir -p "$RUN/training/schnelltest"
  mapfile -t common < <(train_args schnelltest/referenz train-schnell-ref)
  train_lauf train-schnell-ref 1200 "${common[@]}" --steps 60 || return 1
  mapfile -t common < <(train_args schnelltest/pausiert train-schnell-p0)
  train_lauf train-schnell-p0 1200 "${common[@]}" --steps 60 --stop-at 30 || return 1
  mapfile -t common < <(train_args schnelltest/pausiert train-schnell-p1)
  train_lauf train-schnell-p1 1200 "${common[@]}" --steps 60 --resume || return 1
  train_vergleich train-schnell-vergleich schnelltest
}

# Alles, was das Training später braucht (GPU-Pod, Mounts, Daten, Checkpoint, Fortsetzen,
# Vergleich), einmal im Kleinen: Fehler fallen jetzt auf, nicht erst nach Stunden.
schnelltest() {
  STEP="Schnelltest Training"; schritt "$STEP (60 Schritte, einmal angehalten und fortgesetzt, $TRAIN_PRECISION)"
  if ! schnelltest_lauf; then
    [ "$TRAIN_PRECISION" != fp32 ] || fehler "Schnelltest fehlgeschlagen"
    info "Schnelltest mit $TRAIN_PRECISION fehlgeschlagen, neuer Versuch mit fp32"
    mv "$RUN/training/schnelltest" "$RUN/training/schnelltest-$TRAIN_PRECISION-fehlgeschlagen"
    mv "$RUN"/training/train-schnell-*.log "$RUN/training/schnelltest-$TRAIN_PRECISION-fehlgeschlagen/" 2>/dev/null
    TRAIN_PRECISION=fp32
    schnelltest_lauf || fehler "Schnelltest auch mit fp32 fehlgeschlagen"
  fi
  find "$RUN/training" -path '*schnelltest*' -name '*.pt' -delete
  info "Fortgesetzter Lauf bitgleich zum durchgehenden ($TRAIN_PRECISION)."
  [ "$WORKLOAD" = gpt2 ] && gpt2_perplexity_pruefen
  [ -n "${CARBON_POLICY:-}" ] && forecast_schnelltest
  info "CPU-Energie (RAPL) lesbar: $(rapl_lesbar && echo ja || echo "nein, es wird nur die GPU gemessen")"
  schritt "Schnelltest bestanden"
  info "Ab hier läuft alles allein. Du kannst gehen: Terminal zu, Bildschirm sperren, nicht abmelden."
  [ "${HERUNTERFAHREN:-nein}" = ja ] && info "Am Ende wird der Rechner ausgeschaltet."
  return 0
}

gpt2_perplexity_pruefen() {  # falsche Gewichte oder ein falscher Tokenizer fallen hier auf, nicht nach Stunden
  local ppl
  ppl="$("$VENV/bin/python" - "$RUN/training/schnelltest/referenz/events.jsonl" "$GPT2_PPL_MAX" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
ppl = next(r for r in rows if r["event"] == "initialized")["test_perplexity_start"]
print(f"{ppl:.1f}")
sys.exit(0 if ppl <= float(sys.argv[2]) else 1)
PY
)" || fehler "Perplexity vor dem Training ist ${ppl:-unbekannt} (höchstens $GPT2_PPL_MAX erwartet): Gewichte und Tokendateien passen nicht zusammen"
  info "Perplexity der vortrainierten Gewichte auf dem Testteil: $ppl (ohne Training, rund 30 bis 40 erwartet)."
}

forecast_konfiguration() {  # Einmal vor der langen Referenz prüfen, für beide Arme unverändert verwenden.
  CARBON_ARCHIVE="$("$VENV/bin/python" - "$CARBON_POLICY" "$RUN/training/carbon-policy.json" "$1" "$REPO" <<'PY'
import json, pathlib, sys
sys.path.insert(0, sys.argv[4])
from m1.carbon import Policy
p = json.load(open(sys.argv[1]))
archive = pathlib.Path(p["archive"]).expanduser().resolve()
if not (archive / "manifest").is_dir():
    raise ValueError("Prognose-Archiv mit manifest/ fehlt")
p.update(archive="/forecast", step_seconds=float(sys.argv[3]))
Policy(**p)
pathlib.Path(sys.argv[2]).write_text(json.dumps(p))
print(archive)
PY
)" || fehler "Forecast-Konfiguration"
}

forecast_schnelltest() {  # Policy, Archiv-Mount und frischen Forecast im Pod prüfen, nicht erst nach dem Referenzlauf
  STEP="Schnelltest Forecast"; schritt "$STEP (Policy, Archiv im Pod, aktueller Electricity-Maps-Forecast)"
  forecast_konfiguration 0.01  # vorläufige Schrittzeit; nach der Kalibrierung neu geschrieben
  CPU_LIMIT=1 MEM_LIMIT=1Gi \
    MOUNTS="$REPO/m1:/m1:ro;$CARBON_ARCHIVE:/forecast:ro;$RUN/training:/out:rw" \
    pod_json train-schnell-forecast "$IMAGE" 0 python -c '
import json, math, os, sys, time
m1, out, archive, budget = sys.argv[1:5]
sys.path.insert(0, os.path.dirname(m1))
from m1.carbon import Policy, forecast
p = Policy(**{**json.load(open(os.path.join(out, "carbon-policy.json"))), "archive": archive})
now = time.time()
values, evidence = forecast(p, now, math.floor((float(budget) - p.transition_seconds) / p.slot_seconds))
json.dump({"slots": len(values), "werte": values, "provenienz": evidence},
          open(os.path.join(out, "schnelltest", "forecast.json"), "w"))
age = (now - evidence["retrieved_at"]) / 60
print(f"Forecast ok: {len(values)} Slots, abgerufen vor {age:.0f} min, erster Wert {values[0]:.0f} g/kWh")
' /m1 /out /forecast "$CARBON_BUDGET_SECONDS" | k create -f - >/dev/null || fehler "Forecast-Pod anlegen"
  local rc=0
  warte_pod train-schnell-forecast 300 || rc=1
  k -n "$NS" logs train-schnell-forecast > "$RUN/training/train-schnell-forecast.log" 2>&1
  k -n "$NS" delete pod train-schnell-forecast --wait=true --timeout=120s >/dev/null 2>&1
  tail -3 "$RUN/training/train-schnell-forecast.log"
  [ "$rc" -eq 0 ] || fehler "kein gültiger Forecast im Pod (Archivierer aktiv? Schlüssel? Pfad in CARBON_POLICY?), siehe training/train-schnell-forecast.log"
}

forecast_training() {  # Schritte, Sekunden/Schritt [start-only | d-vorsichtig]
  local steps="$1" step_s="$2" mode="${3:-d-vorsichtig}" deadline timeout k
  local arm=pausiert prefix=train-p max_pauses=1
  if [ "$mode" = start-only ]; then arm=start-only; prefix=train-start; max_pauses=0; fi
  local -a common resume=()
  [ -n "${CARBON_BUDGET_SECONDS:-}" ] || fehler "CARBON_BUDGET_SECONDS für den Forecast-Lauf fehlt"
  [ -n "${CARBON_ARCHIVE:-}" ] || forecast_konfiguration "$step_s"
  deadline="$("$VENV/bin/python" - "$CARBON_BUDGET_SECONDS" <<'PY'
import sys, time
budget = float(sys.argv[1])
if not 0 < budget < 86400:
    raise ValueError("CARBON_BUDGET_SECONDS muss zwischen 0 und 86400 liegen")
print(time.time() + budget)
PY
)" || fehler "Forecast-Deadline"
  timeout="$("$VENV/bin/python" -c 'import math,sys; print(math.ceil(float(sys.argv[1])) + 300)' "$CARBON_BUDGET_SECONDS")"
  "$VENV/bin/python" - "$RUN/training/plan.json" "$deadline" "$mode" "$CARBON_BUDGET_SECONDS" "$max_pauses" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]); plan = json.loads(p.read_text())
deadline, budget = float(sys.argv[2]), float(sys.argv[4])
mode = sys.argv[3]
plan.setdefault("arme", {})[mode] = {"freigabe": deadline - budget, "deadline": deadline,
    "budget_s": budget, "pausen_max": int(sys.argv[5])}
if mode == "d-vorsichtig":
    plan.update(policy="D-vorsichtig", carbon_deadline=deadline, pausen_max=1)
p.write_text(json.dumps(plan))
PY
  for k in $(seq 0 "$max_pauses"); do
    STEP="Training: $mode, Abschnitt $((k + 1))"; schritt "$STEP"
    mapfile -t common < <(train_args "$arm" "$prefix$k")
    train_lauf "$prefix$k" "$timeout" "${common[@]}" --steps "$steps" \
      --carbon-policy /out/carbon-policy.json --carbon-deadline "$deadline" --carbon-mode "$mode" "${resume[@]}" \
      || fehler "Forecast-Training"
    if [ -f "$RUN/training/$arm/final.pt" ]; then
      # Tatsächlich ausgeführte Pausen: 0 ohne oder bei abgebrochener Pause, sonst 1.
      "$VENV/bin/python" - "$RUN/training/plan.json" "$RUN/training/$arm/carbon-state.json" "$mode" "$CARBON_ARCHIVE" <<'PY' \
        || fehler "Pausenzahl in plan.json"
import gzip, hashlib, json, pathlib, shutil, sys
p = pathlib.Path(sys.argv[1]); plan = json.loads(p.read_text())
state = json.loads(pathlib.Path(sys.argv[2]).read_text())
pause = state.get("pause") or {}
count = int(bool(pause.get("checkpoint_sha256")) and not pause.get("aborted"))
plan["arme"][sys.argv[3]]["pausen"] = count
if sys.argv[3] == "d-vorsichtig":
    plan["pausen"] = count
p.write_text(json.dumps(plan))
# Keep the actually used raw snapshots with the run, even if the live archive is later removed.
root = pathlib.Path(sys.argv[4]).resolve()
for decision in state["decisions"]:
    forecast = decision.get("forecast")
    if forecast is None:
        continue
    source = (root / forecast["file"]).resolve()
    source.relative_to(root)
    if hashlib.sha256(gzip.decompress(source.read_bytes())).hexdigest() != forecast["sha256"]:
        raise ValueError("forecast changed before evidence copy")
    target = p.parent / "forecasts" / (forecast["sha256"] + ".json.gz")
    target.parent.mkdir(exist_ok=True)
    shutil.copyfile(source, target)
PY
      return 0
    fi
    [ "$k" -lt "$max_pauses" ] || fehler "Forecast-Lauf ohne finales Ergebnis"
    # Das Training speichert zuerst den Checkpoint und bestätigt dessen Prüfsumme.
    # Erst nach erfolgreichem Prozessende und Pod-Löschung wird wieder gestartet.
    "$VENV/bin/python" - "$RUN/training/pausiert/carbon-state.json" <<'PY'
import json, sys, time
p = json.load(open(sys.argv[1]))["pause"]
if not p.get("checkpoint_sha256") or p.get("aborted"):
    raise ValueError("Forecast-Pause ohne bestätigten Checkpoint")
while time.time() < p["resume_at"]:
    time.sleep(min(1, max(0, p["resume_at"] - time.time())))
PY
    [ "$?" -eq 0 ] || fehler "Forecast-Pause"
    resume=(--resume)
  done
}

echtes_training() {
  local -a common
  mkdir -p "$RUN/training"
  STEP="Training: Kalibrierung"; schritt "$STEP (400 Schritte, misst die Zeit je Schritt)"
  mapfile -t common < <(train_args kalibrierung train-kalibrierung)
  if ! train_lauf train-kalibrierung 1800 "${common[@]}" --steps 400; then
    # Falls bf16/tf32 auf dieser Karte nicht deterministisch geht: lieber fp32 messen als gar nichts.
    [ "$TRAIN_PRECISION" != fp32 ] || fehler "Kalibrierung fehlgeschlagen"
    info "Kalibrierung mit $TRAIN_PRECISION fehlgeschlagen, neuer Versuch mit fp32"
    TRAIN_PRECISION=fp32
    mv "$RUN/training/kalibrierung" "$RUN/training/kalibrierung-fehlgeschlagen"
    mv "$RUN/training/train-kalibrierung.log" "$RUN/training/train-kalibrierung-fehlgeschlagen.log"
    mapfile -t common < <(train_args kalibrierung train-kalibrierung)
    train_lauf train-kalibrierung 1800 "${common[@]}" --steps 400 || fehler "Kalibrierung auch mit fp32 fehlgeschlagen"
  fi
  local step_s steps
  step_s="$("$VENV/bin/python" - "$RUN/training/kalibrierung/events.jsonl" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
fin = next(r for r in rows if r["event"] == "finished")
print(fin["train_seconds"] / (fin["step"] - 1))
PY
)" || fehler "Kalibrierung ohne Ergebnis"
  steps="$("$VENV/bin/python" -c "import sys; print(max(400, round(float(sys.argv[1]) * 60 / float(sys.argv[2]) / 100) * 100))" "$TRAIN_MINUTES" "$step_s")"
  info "$("$VENV/bin/python" -c "import sys; print(f'{float(sys.argv[1]) * 1000:.1f}')" "$step_s") ms je Schritt," \
       "also $steps Schritte für rund $TRAIN_MINUTES min"
  echo "{\"schritt_s\": $step_s, \"schritte\": $steps, \"pausen\": $PAUSES, \"pause_s\": $PAUSE_SECONDS}" > "$RUN/training/plan.json"
  local timeout=$(( TRAIN_MINUTES * 60 * 3 + 1800 ))
  if [ -n "${CARBON_POLICY:-}" ]; then
    forecast_konfiguration "$step_s"
  fi

  STEP="Training: Referenzlauf ohne Pause"; schritt "$STEP ($steps Schritte, rund $TRAIN_MINUTES min)"
  mapfile -t common < <(train_args referenz train-ref)
  train_lauf train-ref "$timeout" "${common[@]}" --steps "$steps" || fehler "Referenzlauf"

  if [ -n "${CARBON_POLICY:-}" ]; then
    forecast_training "$steps" "$step_s" start-only
    # Eine Abweichung von Start-only soll den D-vorsichtig-Arm und die Schlussmessungen nicht kosten.
    bitvergleich train-start-vergleich start-only vergleich-start-only.json
    forecast_training "$steps" "$step_s"
  else
  local k stop resume=() until_s now
  for k in $(seq 0 "$PAUSES"); do
    STEP="Training: Lauf mit Pausen, Abschnitt $((k + 1)) von $((PAUSES + 1))"
    if [ "$k" -lt "$PAUSES" ]; then
      stop=(--stop-at "$(( steps * (k + 1) / (PAUSES + 1) ))")
    else
      stop=()
    fi
    schritt "$STEP ${stop[*]}"
    mapfile -t common < <(train_args pausiert "train-p$k")
    train_lauf "train-p$k" "$timeout" "${common[@]}" --steps "$steps" "${stop[@]}" "${resume[@]}" \
      || fehler "Lauf mit Pausen, Abschnitt $((k + 1))"
    resume=(--resume)
    if [ "$k" -lt "$PAUSES" ]; then
      # Die Pause zählt ab dem Ende des Prozesses, nicht ab dem Moment, in dem Kubernetes es meldet.
      until_s="$("$VENV/bin/python" -c "import sys; print(float(sys.argv[1]) + float(sys.argv[2]))" \
        "$(letztes_exit "$RUN/training/pausiert/events.jsonl" "train-p$k")" "$PAUSE_SECONDS")"
      now="$(date +%s.%N)"
      info "Pause bis $(date -d "@$until_s" +%H:%M:%S)"
      sleep "$("$VENV/bin/python" -c "import sys; print(max(0.0, float(sys.argv[1]) - float(sys.argv[2])))" "$until_s" "$now")"
    fi
  done
  fi

  STEP="Training: Bitvergleich"; schritt "$STEP"
  bitvergleich train-vergleich pausiert vergleich.json
  grep -E '"identisch"|"anzahl_' "$RUN/training/vergleich.json"
  grep -A2 '"inhalt_sha256"' "$RUN/training/vergleich.json" | tr -d '\n' | tr -s ' '; echo
  ( cd "$RUN/training" && find . -name '*.pt' -exec sha256sum {} + ) > "$RUN/training/pruefsummen.txt"
  find "$RUN/training" -name '*.pt' -delete
  usb_sichern
}

hintergrund() {
  RUN="$1"
  echo $$ > "$RUN/pid"
  trap ende EXIT
  trap 'fehler "abgebrochen (Stopp oder Signal)"' TERM INT
  # shellcheck disable=SC1091
  source "$RUN/einstellungen.env"
  export CTX NODE RUNTIME_CLASS STATE_ROOT
  cd "$REPO" || exit 1
  info "Messlauf $(basename "$RUN"), Commit $(git rev-parse --short HEAD), gestartet $(date)"

  STEP="Fakten sammeln"; schritt "$STEP"
  {
    date -u; uname -a; cat /etc/os-release; echo; lscpu | head -20; echo; free -h; echo
    nvidia-smi
    nvidia-smi --query-gpu=display_active,display_mode,persistence_mode,power.limit,power.default_limit,clocks_event_reasons.active --format=csv
    nvidia-smi -q -d POWER,CLOCK,PERFORMANCE | head -100; echo
    kubectl version; k get nodes -o wide; k get runtimeclass; echo
    df -h "$HOME" "$STATE_ROOT"; findmnt -T "$STATE_ROOT"; echo
    echo "RAPL lesbar: $(cat /sys/class/powercap/intel-rapl:0/energy_uj >/dev/null 2>&1 && echo ja || echo nein)"
    loginctl list-sessions --no-legend 2>&1; systemd-inhibit --list --no-legend 2>&1 | head; echo
    git log -1 --format='%H %s'; git status --short; git diff --stat
    echo; cat "$HOME/ba-vorher.txt" 2>/dev/null
  } > "$RUN/fakten.txt" 2>&1
  HOSTLABEL="$(k get node "$NODE" -o jsonpath='{.metadata.labels.kubernetes\.io/hostname}')"
  # Zwischenstand regelmäßig auf den Stick (falls einer steckt).
  ( trap - EXIT; while sleep "$USB_INTERVALL"; do usb_sichern; done ) &
  USB_PID=$!

  # Die Wandmessung läuft ab hier bis zum Ende mit, auch über Image-Bau und Schnelltest:
  # So sieht man vor dem Weggehen, ob sie steht, und die Auswertung schneidet ihre Abschnitte aus.
  STEP="Wandmessung starten"; schritt "$STEP"
  wandmessung_starten

  STEP="GPU-Test-Pod"; schritt "$STEP"
  bash "$HERE/20_node_pruefen.sh" || fehler "Kubernetes kann keinen GPU-Pod starten"

  STEP="Controller-Umgebung"; schritt "$STEP"
  bash "$HERE/30_controller_umgebung.sh" || fehler "Python-Umgebung"
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"

  if [ "$ECHTES_TRAINING" != nein ] && [ "$WORKLOAD" = gpt2 ]; then
    STEP="GPT-2-Daten bereitstellen"; schritt "$STEP"
    gpt2_daten_bereit || fehler "GPT-2-Gewichte oder Tokendateien fehlen oder sind beschädigt"
  elif [ "$ECHTES_TRAINING" != nein ]; then
    STEP="CIFAR-10 bereitstellen"; schritt "$STEP"
    cifar_bereit || fehler "CIFAR-10 fehlt oder ist beschädigt"
  fi

  STEP="Lokale Registry"; schritt "$STEP"
  registry_bereit || fehler "Registry-Container läuft nicht"
  info "Registry: localhost:$REG_PORT"

  # Fertiges Image vom USB-Stick (ba-m1-gpu-<commit12>.tar.gz) spart Download und Bau.
  local tag tarball
  tag="localhost:$REG_PORT/ba-m1-gpu:$(git rev-parse HEAD)"
  if ! docker image inspect "$tag" >/dev/null 2>&1; then
    tarball="$(stick_datei "ba-m1-gpu-$(git rev-parse --short=12 HEAD).tar.gz")"
    if [ -n "$tarball" ]; then
      STEP="Image vom Stick laden"; schritt "$STEP: $tarball (Stick bis zum Ende dieses Schritts drin lassen)"
      docker load -i "$tarball" || fehler "docker load"
      local loaded="localhost:5000/ba-m1-gpu:$(git rev-parse HEAD)"
      [ "$loaded" = "$tag" ] || docker tag "$loaded" "$tag" || fehler "docker tag"
    fi
  fi
  STEP="Image bauen"; schritt "$STEP (ohne Stick-Image 10 bis 15 Minuten)"
  IMAGE_REPO="localhost:$REG_PORT/ba-m1-gpu" bash "$HERE/40_image_bauen.sh" || fehler "Image-Bau"
  IMAGE="$(cat "$HOME/ba-m1-gpu-build-evidence/$(git rev-parse HEAD)/worker-image.txt")"
  curl -sf -o /dev/null -I -H 'Accept: application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json, application/vnd.docker.distribution.manifest.list.v2+json' \
    "http://localhost:$REG_PORT/v2/ba-m1-gpu/manifests/${IMAGE#*@}" || fehler "Digest $IMAGE liegt nicht in der Registry"
  export IMAGE

  NS="ba-mess-$(date +%s)"
  STEP="Image vorab ziehen"; schritt "$STEP (Namespace $NS)"
  k create namespace "$NS" >/dev/null || fehler "Namespace anlegen"
  pod_json vorab "$IMAGE" 0 python -c "print('vorab ok')" | k create -f - >/dev/null || fehler "Vorab-Pod"
  warte_pod vorab 1800 || { k -n "$NS" describe pod vorab | tail -15; fehler "Image konnte nicht gezogen werden"; }
  k -n "$NS" delete pod vorab --wait=true >/dev/null

  if [ "$ECHTES_TRAINING" != nein ]; then
    schnelltest
    STEP="GPU abkühlen lassen"; schritt "$STEP (2 Minuten, damit der Leerlauf sauber startet)"
    sleep 120
  fi

  STEP="Messung starten"; schritt "$STEP"
  # Der Vergleich mit drei Armen dauert bis gut 30 h; die Voreinstellung des Samplers (6 h) reicht nicht.
  "$VENV/bin/python" "$HERE/messung/sampler.py" --output "$RUN/samples.jsonl" \
    --interval "$SAMPLE_INTERVAL" --stop-file "$RUN/sampler.stop" --max-seconds 604800 &
  SAMPLER_PID=$!
  sleep 3
  kill -0 "$SAMPLER_PID" || fehler "Sampler läuft nicht"
  head -1 "$RUN/samples.jsonl"

  STEP="Leerlauf am Anfang"; schritt "$STEP: ${IDLE_SECONDS}s nichts tun"
  leerlauf idle "$IDLE_SECONDS"

  mkdir -p "$RUN/serien"
  local i config log evidence rc
  for i in $(seq 1 "$SERIES"); do
    STEP="Testserie $i von $SERIES"; schritt "$STEP"
    config="$RUN/config-$i.json"
    CONFIG="$config" bash "$HERE/50_konfig_schreiben.sh" > "$RUN/config-$i.log" 2>&1 || fehler "Konfiguration"
    log="$RUN/serie-$i.log"
    mark "series_${i}_start"
    python -m m1.gpu_smoke run --config "$config" --execute --dedicated-gpu > "$log" 2>&1
    rc=$?
    mark "series_${i}_end"
    evidence="$(grep -o '"evidence": "[^"]*"' "$log" | tail -1 | sed 's/.*": "//; s/"$//')"
    if [ -n "$evidence" ] && [ -d "$evidence" ]; then
      cp -a "$evidence" "$RUN/serien/"
      bash "$HERE/60_ergebnis_pruefen.sh" "$evidence" > "$RUN/serie-$i-pruefung.txt" 2>&1
      tail -12 "$RUN/serie-$i-pruefung.txt"
    fi
    [ "$rc" -eq 0 ] || fehler "Testserie $i nicht bestanden (Exit $rc), siehe $(basename "$log")"
    sleep 15  # Namespace der Serie in Ruhe verschwinden lassen
  done

  [ "$ECHTES_TRAINING" != nein ] && echtes_training

  STEP="Leerlauf nach den Serien"; schritt "$STEP: ${IDLE2_SECONDS}s nichts tun"
  leerlauf idle2 "$IDLE2_SECONDS"

  STEP="Volllast"; schritt "$STEP: ${LOAD_SECONDS}s Matrixmultiplikation"
  pod_json last "$IMAGE" 1 python -c "$LOAD_PY" "$LOAD_SECONDS" | k create -f - >/dev/null || fehler "Last-Pod"
  warte_pod last "$((LOAD_SECONDS + 900))" || { k -n "$NS" logs last | tail -20; fehler "Last-Pod lief nicht durch"; }
  k -n "$NS" logs last > "$RUN/last.log"
  "$VENV/bin/python" - "$RUN/last.log" "$RUN/marks.jsonl" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
with open(sys.argv[2], "a") as out:
    for key in ("load_start", "load_end"):
        out.write(json.dumps({"utc": next(r[key] for r in rows if key in r), "mark": key}) + "\n")
PY
  STEP="Bitvergleich"
  [ -z "${ABWEICHUNG:-}" ] || fehler "$ABWEICHUNG weicht von der Referenz ab, siehe training/vergleich*.json"
  STEP="Auswertung"
}

# Tests binden das Skript mit BA_NUR_FUNKTIONEN=1 ein und rufen einzelne Schritte auf.
[ "${BA_NUR_FUNKTIONEN:-0}" = 1 ] && return 0

case "${1:-}" in
  --hintergrund) hintergrund "$2" ;;
  --stopp) stoppen ;;
  "") vordergrund ;;
  *) abbruch "unbekannte Option $1 (erlaubt: --stopp)" ;;
esac
