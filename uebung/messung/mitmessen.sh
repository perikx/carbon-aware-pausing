#!/usr/bin/env bash
# Begleitmessung: misst GPU- und CPU-Leistung während eines beliebigen Trainingslaufs.
#
# Braucht nur Python 3 und den NVIDIA-Treiber, kein Kubernetes, kein Docker, kein root.
#   bash mitmessen.sh -- python train.py --args ...   Leerlauf, dann Befehl mitmessen
#   bash mitmessen.sh --nur-messen                     läuft schon etwas: messen bis Strg+C
#   bash mitmessen.sh --nur-messen --dauer 8h          ... oder bis die Zeit um ist
# Optionen: --leerlauf SEKUNDEN (Standard 300, mit --nur-messen 0 = ohne; nur angeben,
#           wenn die GPU dann wirklich frei ist), --intervall SEKUNDEN (Standard 1),
#           --gpu INDEX|UUID (welche GPU ausgewertet wird, wie nvidia-smi -i; Standard 0),
#           --rapl (CPU-Energie: Zähler per sudo nur für dich und nur während der Messung)
#
# Ergebnis: ~/ba-begleitmessung-<zeit>.tar.gz mit Rohdaten und lastprofil.md.
# Gemessen werden nur Leistung, Takt, Auslastung und Anzahl der GPU-Prozesse,
# keine Inhalte, keine Dateien und keine Ausgaben des Trainings.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LEERLAUF=""
INTERVALL=1
DAUER=""
NUR_MESSEN=0
GPU=""
RAPL=0
LEERLAUF_MAX_AUSLASTUNG=10  # Prozent: darüber rechnet die GPU, das ist kein Leerlauf
while [ $# -gt 0 ]; do
  case "$1" in
    --leerlauf) LEERLAUF="$2"; shift 2 ;;
    --intervall) INTERVALL="$2"; shift 2 ;;
    --dauer) DAUER="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --rapl) RAPL=1; shift ;;
    --nur-messen) NUR_MESSEN=1; shift ;;
    --) shift; break ;;
    -h|--help) sed -n '2,15p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "Unbekannte Option: $1 (Befehl nach -- angeben)" >&2; exit 2 ;;
  esac
done
[ "$NUR_MESSEN" = 1 ] || [ $# -gt 0 ] || { echo "Befehl fehlt: bash mitmessen.sh -- <befehl>  oder  --nur-messen" >&2; exit 2; }
# Bei --nur-messen läuft der Job womöglich schon: dann gäbe es keinen Leerlauf zu messen.
[ -n "$LEERLAUF" ] || { [ "$NUR_MESSEN" = 1 ] && LEERLAUF=0 || LEERLAUF=300; }
command -v nvidia-smi >/dev/null || { echo "nvidia-smi fehlt: kein NVIDIA-Treiber?" >&2; exit 1; }
command -v python3 >/dev/null || { echo "python3 fehlt" >&2; exit 1; }
SMI_GPU=()
[ -z "$GPU" ] || SMI_GPU=(-i "$GPU")

TS="$(date +%Y%m%d-%H%M%S)"
RUN="$HOME/ba-begleitmessung-$TS"
mkdir -p "$RUN"
jetzt() { date +%s.%N; }
mark() { printf '{"utc": %s, "mark": "%s"}\n' "${2:-$(jetzt)}" "$1" >> "$RUN/marks.jsonl"; }
log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$RUN/ablauf.log"; }
rapl_lesbar() { cat /sys/class/powercap/intel-rapl:0/energy_uj >/dev/null 2>&1; }
gpu_prozesse() { nvidia-smi ${SMI_GPU[@]+"${SMI_GPU[@]}"} --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true; }
# Rechnet die GPU? Wie leerlauf() in uni_alles.sh über die Rechenprozesse, dazu die
# Auslastung, weil auf einem Arbeitsplatz-PC auch Desktop-Programme als Prozess zählen.
gpu_rechnet() {
  local util
  util="$(nvidia-smi ${SMI_GPU[@]+"${SMI_GPU[@]}"} --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
    | tr -dc '0-9\n' | sort -n | tail -1)"
  [ "${util:-0}" -gt "$LEERLAUF_MAX_AUSLASTUNG" ] || [ "$(gpu_prozesse)" -gt "$PROZESSE_VORHER" ]
}

if [ "$RAPL" = 1 ] && ! rapl_lesbar; then
  log "RAPL: CPU-Zähler werden per sudo nur für $(id -un) und nur bis zum Ende dieser Messung lesbar"
  sudo bash "$HERE/rapl_rechte.sh" freigeben "$(id -un)" "$$" \
    || log "RAPL-Freigabe fehlgeschlagen, es wird nur die GPU gemessen"
fi

{
  date; uname -a; grep PRETTY_NAME /etc/os-release || true
  lscpu | grep -E 'Model name|^CPU\(s\)' || true
  nvidia-smi
  nvidia-smi --query-gpu=index,name,uuid,driver_version,power.limit,power.default_limit,display_active,persistence_mode --format=csv
  echo "Ausgewertete GPU: ${GPU:-0 (Standard)}"
  echo "RAPL lesbar: $(rapl_lesbar && echo ja || echo nein)"
  stat -c 'RAPL-Rechte: %U:%G %a %n' /sys/class/powercap/intel-rapl:*/energy_uj 2>/dev/null || true
  [ "$NUR_MESSEN" = 1 ] || echo "Befehl: $*"
} > "$RUN/fakten.txt" 2>&1

if ! rapl_lesbar; then
  log "Hinweis: CPU-Energie (RAPL) nicht lesbar, es wird nur die GPU gemessen. Mit --rapl gibt das"
  log "  Skript die Zähler per sudo nur für dich und nur während der Messung frei (nie chmod a+r)."
fi

python3 "$HERE/sampler.py" --output "$RUN/samples.jsonl" --interval "$INTERVALL" \
  --stop-file "$RUN/sampler.stop" --max-seconds 172800 &
SAMPLER=$!

ende() {
  status=$?
  # Weiteres Strg+C ignorieren, auch in Auswertung und tar (Kinder erben das).
  trap '' INT TERM
  trap - EXIT
  # Erst die Endmarke, dann der Stopp: Der Sampler ignoriert Strg+C und nimmt nach der
  # Stoppdatei noch einen Messpunkt auf, die Endmarke ist also immer eingerahmt.
  mark messung_ende
  touch "$RUN/sampler.stop"
  wait "$SAMPLER" 2>/dev/null || true
  python3 "$HERE/lastprofil.py" "$RUN" ${GPU:+--gpu "$GPU"} > "$RUN/lastprofil.md" 2> "$RUN/lastprofil.log" \
    || log "Auswertung fehlgeschlagen, Rohdaten sind trotzdem vollständig (siehe lastprofil.log)"
  tar -czf "$RUN.tar.gz" -C "$HOME" "$(basename "$RUN")"
  log "Fertig. Bitte diese Datei schicken: $RUN.tar.gz"
  [ -s "$RUN/lastprofil.md" ] && sed -n '1,25p' "$RUN/lastprofil.md"
  exit "$status"
}
trap ende EXIT
trap 'log "abgebrochen (Strg+C), packe Ergebnisse"; exit 130' INT TERM

leerlauf_messen() {
  local ende start letzte_ok rest
  PROZESSE_VORHER="$(gpu_prozesse)"
  if gpu_rechnet; then
    log "GPU rechnet schon (Auslastung über ${LEERLAUF_MAX_AUSLASTUNG} %): kein Leerlauf gemessen"
    return 0
  fi
  log "Leerlauf: ${LEERLAUF}s nichts auf der GPU starten (Bildschirm darf an bleiben)"
  mark leerlauf_start
  start=$SECONDS; ende=$((SECONDS + LEERLAUF)); letzte_ok="$(jetzt)"
  while [ "$SECONDS" -lt "$ende" ]; do
    rest=$((ende - SECONDS))
    sleep "$(( rest < 5 ? rest : 5 ))"
    if gpu_rechnet; then
      mark leerlauf_abbruch
      if [ $((SECONDS - start)) -ge 65 ]; then
        mark leerlauf_ende "$letzte_ok"
        log "GPU wird jetzt benutzt: Leerlauf endet beim letzten freien Stand"
      else
        log "GPU wurde in der ersten Minute benutzt: Leerlauf verworfen"
      fi
      return 0
    fi
    letzte_ok="$(jetzt)"
  done
  mark leerlauf_ende
}

sleep 2
[ "$LEERLAUF" -gt 0 ] && leerlauf_messen

if [ "$NUR_MESSEN" = 1 ]; then
  log "Messe den laufenden Betrieb, Ende mit Strg+C${DAUER:+ oder nach $DAUER}"
  mark lauf_start
  if [ -n "$DAUER" ]; then sleep "$DAUER"; else while :; do sleep 60; done; fi
  mark lauf_ende
else
  log "Starte: $*"
  mark lauf_start
  set +e; "$@"; rc=$?; set -e
  mark lauf_ende
  echo "Exitcode des Befehls: $rc" >> "$RUN/fakten.txt"
  log "Befehl beendet (Exitcode $rc), messe noch 120s Nachlauf"
  mark nachlauf_start; sleep 120; mark nachlauf_ende
  # Der Exitcode des gemessenen Befehls ist auch der dieses Skripts (die EXIT-Falle
  # packt die Ergebnisse und reicht ihn weiter).
  exit "$rc"
fi
