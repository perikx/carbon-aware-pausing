#!/usr/bin/env bash
# Startet einen weiteren Uni-Lauf, sobald der gerade laufende fertig ist: warten, abkühlen
# lassen, starten. Für zwei lange Läufe hintereinander, ohne dass jemand dazwischen da ist.
#
#     ABKUEHLEN=1800 bash uebung/uni_danach.sh VARIABLE=wert ... bash uebung/uni_vergleich.sh
#     bash uebung/uni_danach.sh --stopp        das Warten abbrechen (ein laufender Lauf bleibt)
#
# Alles nach dem Skriptnamen ist der Startbefehl des zweiten Laufs, wie man ihn im Terminal
# eingeben würde. Das Skript legt sich in den Hintergrund und schreibt nach ~/ba-danach.log.
# Der zweite Lauf startet ohne Rückfragen (BESTAETIGT=1). Er darf kein sudo brauchen, also
# RAPL=nein und HERUNTERFAHREN=nein, und kein GitHub: ERGEBNIS_PUSH=nein, weil sich der erste
# Lauf nach seinem Upload abmeldet. Der laufende Lauf wird nicht angefasst.
set -uo pipefail
ACTIVE="$HOME/ba-uni-lauf-aktiv"
LOG="$HOME/ba-danach.log"
PIDFILE="$HOME/ba-danach.pid"
ABKUEHLEN="${ABKUEHLEN:-1800}"

laeuft() {
  local run
  run="$(readlink -f "$ACTIVE" 2>/dev/null)" || return 1
  [ -n "$run" ] && [ -f "$run/pid" ] && kill -0 "$(cat "$run/pid")" 2>/dev/null
}

if [ "${1:-}" = --stopp ]; then
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    kill -TERM -- "-$(ps -o pgid= -p "$(cat "$PIDFILE")" | tr -d ' ')" && echo "Warten abgebrochen."
  else
    echo "Es wartet nichts."
  fi
  rm -f "$PIDFILE"
  exit 0
fi

[ "$#" -gt 0 ] || { sed -n '2,12p' "$0" >&2; exit 1; }
[[ "$ABKUEHLEN" =~ ^[0-9]{1,5}$ ]] || { echo "ABKUEHLEN muss eine Zahl von Sekunden sein." >&2; exit 1; }

if [ "${1:-}" != --hintergrund ]; then
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "Es wartet schon ein Folgelauf (siehe $LOG). Abbrechen: bash $0 --stopp" >&2
    exit 1
  fi
  inhibit=""
  # Auch in der Wartezeit zwischen den Läufen darf der Rechner nicht in Bereitschaft gehen.
  systemd-inhibit --what=sleep:idle --who=BA --why=Test --mode=block true >/dev/null 2>&1 \
    && inhibit="systemd-inhibit --what=sleep:idle --who=BA-Folgelauf --why=wartet-auf-Messlauf --mode=block"
  # shellcheck disable=SC2086
  ABKUEHLEN="$ABKUEHLEN" setsid nohup $inhibit bash "$0" --hintergrund "$@" > "$LOG" 2>&1 < /dev/null &
  for _ in $(seq 1 25); do [ -s "$PIDFILE" ] && break; sleep 0.2; done
  if laeuft; then
    echo "Wartet auf das Ende von $(basename "$(readlink -f "$ACTIVE")"), dann ${ABKUEHLEN}s Pause, dann:"
  else
    echo "Kein Lauf aktiv: startet nach ${ABKUEHLEN}s Pause:"
  fi
  printf '  %s\n' "$*"
  echo "Protokoll: $LOG   Abbrechen: bash $0 --stopp"
  exit 0
fi
shift

echo "$$" > "$PIDFILE"
echo "[$(date '+%d.%m. %H:%M:%S')] Folgelauf wartet. Befehl: $*"
while laeuft; do sleep 30; done
echo "[$(date '+%d.%m. %H:%M:%S')] Erster Lauf beendet: $(cat "$(readlink -f "$ACTIVE" 2>/dev/null)/STATUS" 2>/dev/null | head -1)"
sleep "$ABKUEHLEN"
echo "[$(date '+%d.%m. %H:%M:%S')] Starte den Folgelauf."
rm -f "$PIDFILE"
exec env BESTAETIGT=1 "$@"
