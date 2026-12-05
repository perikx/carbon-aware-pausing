#!/usr/bin/env bash
# Richtet das stündliche Prognose-Archiv als systemd-Timer für den aktuellen
# Benutzer ein (Linux). Aufruf aus dem Repo:  bash prognose_archiv/einrichten.sh
# Ziel ändern:  ZIEL=/mnt/daten/prognose-archiv bash prognose_archiv/einrichten.sh
set -euo pipefail

SKRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/archiv.py"
ZIEL="${ZIEL:-$HOME/prognose-archiv}"
ZUGANG="$HOME/.config/prognose-archiv/zugang.env"
UNITS="$HOME/.config/systemd/user"
PYTHON="$(command -v python3 || true)"

if [ -z "$PYTHON" ] || ! "$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 9))'; then
    echo "Python 3.9 oder neuer fehlt (sudo apt install python3)." >&2
    exit 1
fi

mkdir -p "$(dirname "$ZUGANG")" "$UNITS" "$ZIEL"
if [ ! -f "$ZUGANG" ]; then
    umask 077
    cat > "$ZUGANG" <<'EOF'
# Zugang für das Prognose-Archiv. Leere Zeilen und # werden ignoriert.
# Postleitzahl für den GrünstromIndex (Corrently), z. B. die des Uni-Rechners:
PLZ=
# ENTSO-E Transparency Platform, kostenloser Web-API-Token:
ENTSOE_TOKEN=
# Electricity Maps (optional):
ELECTRICITYMAPS_TOKEN=
EOF
    echo "Vorlage angelegt: $ZUGANG (PLZ und Schlüssel dort eintragen)."
fi
chmod 600 "$ZUGANG"

cat > "$UNITS/prognose-archiv.service" <<EOF
[Unit]
Description=CO2- und Erzeugungsprognosen archivieren
Wants=network-online.target
After=network-online.target

[Service]
Type=oneshot
ExecStart="$PYTHON" "$SKRIPT" holen --ziel "$ZIEL" --zugang "$ZUGANG"
TimeoutStartSec=15min
EOF

cat > "$UNITS/prognose-archiv.timer" <<'EOF'
[Unit]
Description=Prognose-Archiv stündlich

[Timer]
OnCalendar=*-*-* *:05:00
RandomizedDelaySec=60
Persistent=true

[Install]
WantedBy=timers.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now prognose-archiv.timer

# ohne Linger läuft der Timer nur, solange jemand angemeldet ist
if ! loginctl show-user "$USER" -p Linger 2>/dev/null | grep -q yes; then
    echo "Damit das Archiv auch ohne Anmeldung läuft, einmal ausführen:"
    echo "    sudo loginctl enable-linger $USER"
fi

echo "Erster Abruf (dauert gut eineinhalb Minuten wegen der Ratenbegrenzung) ..."
systemctl --user start prognose-archiv.service || true
"$PYTHON" "$SKRIPT" pruefen --ziel "$ZIEL" --stunden 1
echo
systemctl --user list-timers prognose-archiv.timer --no-pager
