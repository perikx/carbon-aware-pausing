#!/usr/bin/env bash
# Probelauf ohne Kubernetes, auf einem beliebigen Linux-Rechner (etwa dem Testrechner mit
# AMD-Karte). Prüft alles, was der Messlauf an der Uni neu braucht, außer Kubernetes und
# NVIDIA-Messung:
#     bash uebung/probelauf.sh
#
# Ablauf: fehlende Programme (fragt vor sudo), Python 3.13.5 mit PyTorch (ROCm, CUDA
# oder CPU, je nach Karte), Tests des Repos, CIFAR-10 laden und Prüfsumme prüfen,
# echtes Training durchgehend und mit Pausen, Bitvergleich, Archiv nach
# ~/ba-probe-ergebnis-*.tar.gz, Kopie auf den USB-Stick, auf Wunsch auf GitHub.
#
# Einstellbar per Umgebungsvariable (Standardwerte in Klammern):
#   PROBE_GERAET (auto | rocm | cuda | cpu)   PROBE_SCHRITTE (GPU 2000, CPU 300)
#   PAUSES (2)   PAUSE_SECONDS (30)   TRAIN_BATCH (128)   TRAIN_PRECISION (bf16)
#   TRAIN_WIDTH (GPU 64, CPU 16)   ROCM_INDEX (sonst rocm7.1, rocm7.0, rocm6.4 der Reihe nach)
#   USB_ZIEL (erster beschreibbarer Stick)   ERGEBNIS_PUSH (frage | ja | nein)
set -uo pipefail
umask 022

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
# shellcheck source=uebung/gemeinsam.sh
source "$HERE/gemeinsam.sh"
UV_VERSION="${UV_VERSION:-0.12.22}"
PROBE_GERAET="${PROBE_GERAET:-auto}"
PAUSES="${PAUSES:-2}"
PAUSE_SECONDS="${PAUSE_SECONDS:-30}"
TRAIN_BATCH="${TRAIN_BATCH:-128}"
TRAIN_PRECISION="${TRAIN_PRECISION:-bf16}"
export PATH="$HOME/.local/bin:$PATH"
RUN=""
LEISTUNG_PID=""

[ "$(id -u)" -ne 0 ] || abbruch "nicht als root starten, sondern als normaler Benutzer"
werkzeuge_pruefen curl git tar md5sum sha256sum

if [ "$PROBE_GERAET" = auto ]; then
  if [ -e /dev/kfd ]; then PROBE_GERAET=rocm
  elif command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then PROBE_GERAET=cuda
  else PROBE_GERAET=cpu
  fi
fi
case "$PROBE_GERAET" in
  rocm)
    [ -r /dev/kfd ] && [ -w /dev/kfd ] || abbruch "kein Zugriff auf /dev/kfd: sudo usermod -aG render,video $(id -un), dann ab- und wieder anmelden"
    INDEXE="${ROCM_INDEX:-https://download.pytorch.org/whl/rocm7.1 https://download.pytorch.org/whl/rocm7.0 https://download.pytorch.org/whl/rocm6.4}" ;;
  cuda) INDEXE="https://download.pytorch.org/whl/cu128" ;;
  cpu) INDEXE="https://download.pytorch.org/whl/cpu" ;;
  *) abbruch "PROBE_GERAET muss auto, rocm, cuda oder cpu sein" ;;
esac
VENV="$HOME/.venvs/ba-probe-$PROBE_GERAET"
if [ "$PROBE_GERAET" = cpu ]; then
  STEPS="${PROBE_SCHRITTE:-300}"; TRAIN_WIDTH="${TRAIN_WIDTH:-16}"
else
  STEPS="${PROBE_SCHRITTE:-2000}"; TRAIN_WIDTH="${TRAIN_WIDTH:-64}"
fi

info "Gerät: $PROBE_GERAET. Plan: $STEPS Schritte durchgehend, dann dieselben $STEPS mit $PAUSES Pausen von ${PAUSE_SECONDS}s."
[ "$PROBE_GERAET" = rocm ] && info "PyTorch für ROCm ist ein großer Download (mehrere GB), nur beim ersten Mal."
if ziel="$(usb_ziel)"; then info "Sicherung auf den Stick: $ziel/ba-ergebnisse"; else info "Kein beschreibbarer USB-Stick gefunden."; fi
push_vorbereiten

RUN="$HOME/ba-probe-lauf-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN/training"
exec > >(tee -a "$RUN/lauf.log") 2>&1

abschluss() {
  local rc=$? name archive
  trap '' EXIT INT TERM
  [ -n "$LEISTUNG_PID" ] && kill "$LEISTUNG_PID" 2>/dev/null
  schritt "Packen"
  find "$RUN" -name '*.pt' -delete
  if [ "$rc" -eq 0 ]; then echo "FERTIG $(date '+%d.%m.%Y %H:%M')" > "$RUN/STATUS"
  else echo "FEHLER (Exit $rc) $(date '+%d.%m.%Y %H:%M'), siehe lauf.log" > "$RUN/STATUS"; fi
  name="$(basename "$RUN")"
  archive="$HOME/ba-probe-ergebnis-${name#ba-probe-lauf-}.tar.gz"
  tar -czf "$archive" -C "$(dirname "$RUN")" "$name" && echo "Archiv: $archive"
  usb_sichern "$archive"
  ergebnis_pushen "$archive"
  cat "$RUN/STATUS"
}
trap abschluss EXIT
trap 'exit 130' INT TERM

schritt "Python 3.13.5 und PyTorch 2.10.0 ($PROBE_GERAET)"
if ! command -v uv >/dev/null || [ "$(uv --version | cut -d' ' -f2)" != "$UV_VERSION" ]; then
  curl --fail --location --connect-timeout 10 --max-time 120 "https://astral.sh/uv/$UV_VERSION/install.sh" -o "$RUN/uv-install.sh" \
    || abbruch "uv nicht ladbar"
  UV_NO_MODIFY_PATH=1 sh "$RUN/uv-install.sh" || abbruch "uv-Installation"
fi
uv python install 3.13.5 || abbruch "Python 3.13.5"
[ -x "$VENV/bin/python" ] || uv venv --python 3.13.5 --seed "$VENV" || abbruch "venv"
if ! "$VENV/bin/python" -c 'import torch' 2>/dev/null; then
  for index in $INDEXE; do
    info "PyTorch von $index"
    "$VENV/bin/python" -m pip install --quiet 'torch==2.10.0' --index-url "$index" && break
  done
fi
"$VENV/bin/python" -c 'import torch' || abbruch "PyTorch ließ sich nicht installieren (ROCM_INDEX=<url> angeben?)"
"$VENV/bin/python" - <<'PY' | tee "$RUN/torch.txt"
import platform, torch
print("Python", platform.python_version(), "PyTorch", torch.__version__, "HIP", torch.version.hip, "CUDA", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "keine (CPU)")
PY

schritt "Fakten"
{
  date -u; uname -a; cat /etc/os-release; echo; lscpu | head -20; echo; free -h; echo
  command -v rocm-smi >/dev/null && rocm-smi
  command -v nvidia-smi >/dev/null && nvidia-smi
  git -C "$REPO" log -1 --format='%H %s'; git -C "$REPO" status --short
} > "$RUN/fakten.txt" 2>&1
grep -m1 PRETTY_NAME "$RUN/fakten.txt"

# GPU-Leistung mitschreiben, soweit der Treiber sie anbietet (AMD: hwmon power1_average in µW).
leistung="$(ls /sys/class/drm/card*/device/hwmon/hwmon*/power1_average 2>/dev/null | head -1)"
if [ -n "$leistung" ]; then
  ( while sleep 1; do printf '%s %s\n' "$(date +%s.%N)" "$(cat "$leistung")"; done ) > "$RUN/gpu_leistung_uw.txt" &
  LEISTUNG_PID=$!
fi

schritt "Tests des Repos"
for suite in tests_workload tests_messung; do
  if (cd "$REPO" && "$VENV/bin/python" -m unittest discover -s "$suite") > "$RUN/$suite.log" 2>&1; then
    info "$suite: $(grep -E '^Ran ' "$RUN/$suite.log")  ok"
  else
    info "$suite: FEHLGESCHLAGEN, siehe $suite.log"; tail -15 "$RUN/$suite.log"
  fi
done

schritt "CIFAR-10"
cifar_bereit || abbruch "CIFAR-10 fehlt oder ist beschädigt"

train() {  # unterordner label argumente...
  local out="$1" label="$2"; shift 2
  "$VENV/bin/python" "$REPO/workload/resnet_cifar.py" train --data "$DATEN/$CIFAR_NAME" --out "$RUN/training/$out" \
    --label "$label" --steps "$STEPS" --batch "$TRAIN_BATCH" --width "$TRAIN_WIDTH" --precision "$TRAIN_PRECISION" "$@" \
    > "$RUN/training/$label.log" 2>&1 || { tail -20 "$RUN/training/$label.log"; abbruch "Training $label fehlgeschlagen"; }
}

schritt "Referenzlauf ohne Pause ($STEPS Schritte)"
train referenz ref
"$VENV/bin/python" - "$RUN/training/referenz/events.jsonl" <<'PY'
import json, sys
r = next(json.loads(l) for l in open(sys.argv[1]) if '"finished"' in l)
print(f"Testgenauigkeit {100 * r['test_accuracy']:.1f} %, {1000 * r['train_seconds'] / (r['step'] - 1):.1f} ms je Schritt")
PY

resume=()
for k in $(seq 0 "$PAUSES"); do
  stop=()
  [ "$k" -lt "$PAUSES" ] && stop=(--stop-at "$(( STEPS * (k + 1) / (PAUSES + 1) ))")
  schritt "Lauf mit Pausen, Abschnitt $((k + 1)) von $((PAUSES + 1)) ${stop[*]}"
  train pausiert "p$k" "${stop[@]}" "${resume[@]}"
  resume=(--resume)
  if [ "$k" -lt "$PAUSES" ]; then info "Pause ${PAUSE_SECONDS}s"; sleep "$PAUSE_SECONDS"; fi
done

schritt "Bitvergleich"
"$VENV/bin/python" "$REPO/workload/resnet_cifar.py" compare "$RUN/training/referenz" "$RUN/training/pausiert" \
  --json-out "$RUN/training/vergleich.json" > /dev/null 2>&1
grep -E '"identisch"|"anzahl_' "$RUN/training/vergleich.json"
