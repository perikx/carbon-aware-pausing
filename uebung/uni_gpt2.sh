#!/usr/bin/env bash
# Zweiter Trainingsjob auf dem Uni-GPU-Rechner: GPT-2 small auf WikiText-103 feintunen,
# einmal durchgehend und einmal mit festen Pausen, dann Bitvergleich. Siehe UNI_GPT2.md.
#     bash uebung/uni_gpt2.sh            starten, oder laufenden Lauf anzeigen
#     bash uebung/uni_gpt2.sh --stopp    laufenden Lauf sauber abbrechen
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${1:-}" = --stopp ]; then
  exec bash "$HERE/uni_alles.sh" --stopp
fi
if [ -n "${CARBON_POLICY:-}" ]; then
  echo 'Dieser Lauf hat feste Pausen. Forecast-Arme mit GPT-2: WORKLOAD=gpt2 bash uebung/uni_vergleich.sh' >&2
  exit 1
fi
export WORKLOAD=gpt2
export ECHTES_TRAINING=ja
export TRAIN_MINUTES="${TRAIN_MINUTES:-60}"
export PAUSES="${PAUSES:-3}"
export PAUSE_SECONDS="${PAUSE_SECONDS:-600}"
# Die Testserien des Piloten sind zweimal gemessen und hängen nicht vom Trainingsjob ab.
export SERIES="${SERIES:-0}"
export RAPL="${RAPL:-ja}"
if ! [[ "$TRAIN_MINUTES" =~ ^[1-9][0-9]{0,3}$ ]] || ! [[ "$PAUSES" =~ ^[1-9][0-9]?$ ]] \
    || ! [[ "$PAUSE_SECONDS" =~ ^[1-9][0-9]{0,4}$ ]]; then
  echo 'TRAIN_MINUTES, PAUSES (mindestens 1) und PAUSE_SECONDS müssen positive ganze Zahlen sein.' >&2
  exit 1
fi
exec bash "$HERE/uni_alles.sh" "$@"
