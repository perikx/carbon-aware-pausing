#!/usr/bin/env bash
# Übungsumgebung Schritt 7: Ergebnis einer Serie unabhängig prüfen
# (M1_GPU_PILOT.md Abschnitt 7). Aufruf mit dem Pfad, den "run" als
# "evidence" ausgegeben hat:
#     bash uebung/60_ergebnis_pruefen.sh /home/ba/ba-m1-gpu-state/gpu-<id>
set -euo pipefail

SERIES="${1:?Pfad der Serie (Ausgabe evidence) angeben}"
export SERIES
python - <<'PY'
import hashlib, json, os
from pathlib import Path
root = Path(os.environ["SERIES"])
r = json.loads((root / "report.json").read_text())
for name, wanted in json.loads((root / "SHA256SUMS.json").read_text()).items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == wanted, "Prüfsumme falsch: " + name
print("Prüfsummen: ok")
print("Status:", r["status"], "| GPU-Training getestet:", r["gpu_training_tested"],
      "| Aufräumen:", r["cleanup"]["status"])
if r.get("probe"):
    gpu = r["probe"]["profile"]["gpu"]
    print("GPU:", gpu["name"], gpu["uuid"], "Treiber", gpu["driver"])
for c in r["cases"]:
    line = f'  {c["case"]:<17} {c["status"]}'
    if c["status"] == "passed" and c["comparison"].get("role") == "reference":
        line += "  Referenzlauf (Vergleichsbasis, nicht mit sich selbst verglichen)"
    elif c["status"] == "passed":
        cmp = c["comparison"]
        pods = [a["pod_uid"][:8] for a in c["gpu"]["attempts"]]
        line += (f'  Pause bei Update {cmp["pause_at"]}  Pods={pods}  Zustand gleich={cmp["state_exact"]}'
                 f'  Updates gleich={cmp["updates_exact"]} ({cmp["updates"]})  Tensoren={cmp["tensor_count"]}')
    print(line)
if r.get("error"):
    print("Fehler:", r["error"])
assert r["status"] == "passed", "Serie nicht bestanden"
assert r["gpu_training_tested"] is True and len(r["cases"]) == 7
assert all(c["status"] == "passed" and c["gpu"]["gpu_execution_confirmed"] for c in r["cases"])
assert r["cleanup"]["status"] == "confirmed", r["cleanup"]
print("ALLES BESTANDEN")
PY
