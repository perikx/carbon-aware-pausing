#!/usr/bin/env bash
# Läuft als root (systemd-run aus uni_alles.sh): wartet, bis der Hintergrundlauf in
# <laufordner> zu Ende ist (Archiv gepackt, Stick und GitHub erledigt), und schaltet
# den Rechner dann aus. Nicht, wenn <laufordner>/kein-herunterfahren existiert.
#     bash uebung/herunterfahren_wenn_fertig.sh <laufordner> [wartezeit_s (60)]
set -u
run="$1"
warten="${2:-60}"
for _ in $(seq 1 120); do [ -f "$run/pid" ] && break; sleep 1; done
[ -f "$run/pid" ] || { echo "Lauf nicht gestartet, Rechner bleibt an."; exit 0; }
pid="$(cat "$run/pid")"
while kill -0 "$pid" 2>/dev/null; do sleep 15; done
sync
sleep "$warten"
if [ -e "$run/kein-herunterfahren" ]; then
  echo "kein-herunterfahren gesetzt, Rechner bleibt an."
  exit 0
fi
echo "Lauf beendet ($(head -1 "$run/STATUS" 2>/dev/null)), Rechner wird ausgeschaltet."
systemctl poweroff -i || shutdown -h now
