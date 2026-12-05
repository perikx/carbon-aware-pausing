import csv, json, sys, itertools
from pathlib import Path
code = Path(sys.argv[1]); sys.path.insert(0, str(code))
import numpy as np
from replay import trace_replay as t
hours, series = t.load_trace(code / "research/data/ci_de_2018_2020_hourly.csv")
longest = max(t.LENGTHS) + round(max(t.LENGTHS) * max(t.SLACKS))
rel = t.release_slots(hours, every=3, history=48, tail=longest + t.FIXED_WINDOW_SLOTS)
models = {
    "knoten-gpu (Bildschirme an)": t.ENERGY_MODELS["knoten-gpu"],
    "knoten-gpu ohne Bildschirme": t.EnergyModel("hl", (409.8 - 7.3) / 1000, 7.3 / 1000, 1480 / 3.6e6),
    "zurechenbar (alt)": t.ENERGY_MODELS["zurechenbar"],
    "job inkrementell ohne Bildschirme": t.EnergyModel("job", (409.8 - 7.3) / 1000, 0.0, 1480 / 3.6e6),
}
rows = []
for (name, e), L, s in itertools.product(models.items(), t.LENGTHS, t.SLACKS):
    actual = series["ipcc"]
    shape = t.JobShape(L, s, t.MAX_PAUSES)
    f = t.Perfect(actual)
    o = t.run_policies(actual, rel, shape, e, f, ("A", "C", "D"))
    a = o["A"].emissions_g.sum()
    row = {"modell": name, "L": L, "slack": s, "jobs": len(rel),
           "C_pct": round(100 * (1 - o["C"].emissions_g.sum() / a), 3),
           "D_pct": round(100 * (1 - o["D"].emissions_g.sum() / a), 3),
           "D_minus_C_pp": round(100 * (o["C"].emissions_g.sum() - o["D"].emissions_g.sum()) / a, 3)}
    rows.append(row); print(json.dumps(row, ensure_ascii=False), flush=True)
with open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
