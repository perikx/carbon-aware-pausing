#!/usr/bin/env bash
# RAPL-Energiezähler (CPU) nur für EINEN Benutzer und nur für die Dauer einer Messung lesbar machen.
#
#   sudo bash rapl_rechte.sh freigeben <benutzer> [<pid>]
#       Die Dateien energy_uj gehören danach <benutzer>, der Modus bleibt (0400:
#       andere Benutzer lesen weiterhin nichts). Mit <pid> stellt ein Wächter (root)
#       die alten Rechte wieder her, sobald der Prozess <pid> endet, auch nach
#       Strg+C oder Absturz der Messung.
#   sudo bash rapl_rechte.sh zurueck     alte Eigentümer und Modi wiederherstellen
#   bash rapl_rechte.sh zeigen           aktuelle Rechte anzeigen
#
# Warum nicht "chmod a+r": Seit Linux 5.10 darf nur root die RAPL-Zähler lesen
# (CVE-2020-8694, Angriff "PLATYPUS"). Aus dem fein aufgelösten Energieverbrauch der
# CPU lassen sich Rückschlüsse auf gerade verarbeitete Daten ziehen, bis hin zu
# kryptografischen Schlüsseln. Mit a+r kann das bis zum nächsten Neustart jeder
# lokale Benutzer des Gemeinschaftsrechners. Hier bekommt nur der messende Benutzer
# Leserechte, und nur so lange die Messung läuft. Ein Neustart setzt die Rechte
# ohnehin zurück; die Sicherung liegt deshalb in /run (tmpfs, nur root).
# Nur eine Messung zur Zeit: Der erste Wächter, der endet, nimmt die Rechte zurück.
set -euo pipefail

GLOB="${BA_RAPL_GLOB:-/sys/class/powercap/intel-rapl:*/energy_uj}"   # Umgebung nur für Tests
SICHERUNG="${BA_RAPL_SICHERUNG:-/run/ba-rapl-rechte}"
SELBST="$(readlink -f "${BASH_SOURCE[0]}")"

abbruch() { printf 'rapl_rechte.sh: %s\n' "$*" >&2; exit 1; }
dateien() { local f; for f in $GLOB; do [ -f "$f" ] && printf '%s\n' "$f"; done; return 0; }
als_root() { [ "$(id -u)" -eq 0 ] || abbruch "mit sudo aufrufen"; }

freigeben() {
  local benutzer="$1" pid="${2:-}" f
  als_root
  id -u "$benutzer" >/dev/null 2>&1 || abbruch "Benutzer $benutzer unbekannt"
  [ -z "$pid" ] || [[ "$pid" =~ ^[0-9]+$ ]] || abbruch "PID $pid ungültig"
  mapfile -t liste < <(dateien)
  [ "${#liste[@]}" -gt 0 ] || abbruch "keine RAPL-Zähler unter $GLOB"
  if [ ! -e "$SICHERUNG" ]; then  # nur den Zustand VOR der ersten Freigabe sichern
    (umask 077; for f in "${liste[@]}"; do stat -c '%u %g %a %n' "$f"; done > "$SICHERUNG")
  fi
  for f in "${liste[@]}"; do
    chown "$benutzer" "$f"
    chmod u+r "$f"
  done
  echo "RAPL lesbar nur für $benutzer (${#liste[@]} Zähler). Zurück mit: sudo bash $SELBST zurueck"
  if [ -n "$pid" ]; then
    setsid bash "$SELBST" _waechter "$pid" < /dev/null > /dev/null 2>&1 &
    echo "Die Rechte werden automatisch zurückgesetzt, sobald Prozess $pid endet."
  fi
}

zurueck() {
  local uid gid modus pfad
  als_root
  [ -f "$SICHERUNG" ] || { echo "Keine Sicherung in $SICHERUNG: nichts zurückzusetzen."; return 0; }
  declare -A erlaubt=()
  while IFS= read -r pfad; do erlaubt["$pfad"]=1; done < <(dateien)
  while read -r uid gid modus pfad; do
    [[ "$uid" =~ ^[0-9]+$ && "$gid" =~ ^[0-9]+$ && "$modus" =~ ^[0-7]+$ ]] || continue
    [ -n "${erlaubt[$pfad]+x}" ] || continue  # nur echte RAPL-Zähler anfassen
    chown "$uid:$gid" "$pfad"
    chmod "$modus" "$pfad"
  done < "$SICHERUNG"
  rm -f "$SICHERUNG"
  echo "RAPL-Rechte wiederhergestellt."
}

case "${1:-}" in
  freigeben) [ $# -ge 2 ] || abbruch "Benutzer fehlt: sudo bash rapl_rechte.sh freigeben <benutzer> [<pid>]"
             freigeben "$2" "${3:-}" ;;
  zurueck) zurueck ;;
  zeigen) dateien | while IFS= read -r f; do stat -c '%U:%G %a %n' "$f"; done ;;
  _waechter) while kill -0 "$2" 2>/dev/null; do sleep 5; done; zurueck ;;
  *) sed -n '2,10p' "$SELBST"; exit 2 ;;
esac
