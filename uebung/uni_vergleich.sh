#!/usr/bin/env bash
# Langer Dreiarm-Vergleich auf dem Uni-GPU-Rechner. Siehe UNI_VERGLEICH.md.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${1:-}" = --stopp ]; then
  exec bash "$HERE/uni_alles.sh" --stopp
fi
export TRAIN_MINUTES="${TRAIN_MINUTES:-360}"
export CARBON_BUDGET_SECONDS="${CARBON_BUDGET_SECONDS:-43200}"
export ECHTES_TRAINING=ja
export RAPL="${RAPL:-ja}"
if [ ! -r "${CARBON_POLICY:-}" ]; then
  echo 'CARBON_POLICY muss auf die kalibrierte JSON-Datei zeigen; siehe uebung/UNI_VERGLEICH.md.' >&2
  exit 1
fi
if ! [[ "$TRAIN_MINUTES" =~ ^[1-9][0-9]{0,3}$ ]] \
    || ! [[ "$CARBON_BUDGET_SECONDS" =~ ^[1-9][0-9]{0,4}$ ]] \
    || [ "$CARBON_BUDGET_SECONDS" -ge 86400 ] \
    || [ "$CARBON_BUDGET_SECONDS" -le "$((TRAIN_MINUTES * 60))" ]; then
  echo 'Positive TRAIN_MINUTES und ein größeres CARBON_BUDGET_SECONDS unter 86400 vorgeben.' >&2
  exit 1
fi
exec bash "$HERE/uni_alles.sh" "$@"
