import csv
import json
import sys
from pathlib import Path

import numpy as np

code, old_archive, new_archive, gen_old, gen_new, out = (Path(p) for p in sys.argv[1:7])
sys.path.insert(0, str(code))
from prognose_archiv import nachspielen as n  # noqa: E402

SHAPES = ((12, 18), (12, 24), (14, 22))
ENERGIES = ("knoten-gpu", "job-pc", "knoten-pc")
DRAWS = 2000


def pp(cols, mask):
    return 100 * (cols["C"][mask].sum() - cols["D"][mask].sum()) / cols["A"][mask].sum()


def thinned(releases, horizon, first):
    mask = np.zeros(len(releases), dtype=bool)
    last = None
    for i, r in enumerate(releases):
        if r < first:
            continue
        if last is None or r - last >= horizon:
            mask[i] = True
            last = r
    return mask


def job_interval(cols, mask, rng):
    idx = np.flatnonzero(mask)
    picks = rng.integers(0, len(idx), size=(DRAWS, len(idx)))
    sel = idx[picks]
    vals = 100 * (cols["C"][sel].sum(axis=1) - cols["D"][sel].sum(axis=1)) / cols["A"][sel].sum(axis=1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(float(lo), 2), round(float(hi), 2)


rows = []
for label, archive, gen in (("bis-27.11.", old_archive, gen_old), ("bis-5.12.", new_archive, gen_new)):
    data = n.prepare(archive, gen)
    truth = data.truths["proxy-ipcc"]
    for length, horizon in SHAPES:
        for energy_name in ENERGIES:
            shape = n.JobShape(length, (horizon - length) / length, n.MAX_PAUSES)
            releases = n.valid_releases(data.archived, truth, shape, 25)
            outs = n.run_all(truth, releases, shape, n.ENERGY_MODELS[energy_name], n.ArchivedForecast(data.archived))
            cols = {k: outs[k].emissions_g for k in ("A", "C", "D")}
            per_offset = []
            for k in range(horizon):
                mask = thinned(releases, horizon, releases[0] + k)
                per_offset.append((k, int(mask.sum()), pp(cols, mask), mask))
            values = np.array([v for _, _, v, _ in per_offset])
            k0, jobs0, v0, m0 = per_offset[0]
            lo, hi = job_interval(cols, m0, np.random.default_rng(7))
            row = {"zeitraum": label, "L": length, "H": horizon, "energie": energy_name,
                   "alle_pp": round(pp(cols, np.ones(len(releases), dtype=bool)), 3),
                   "versatz0_jobs": jobs0, "versatz0_pp": round(v0, 3), "versatz0_ci95_jobs": f"[{lo:.2f}, {hi:.2f}]",
                   "versaetze": horizon, "min_pp": round(float(values.min()), 3),
                   "median_pp": round(float(np.median(values)), 3), "max_pp": round(float(values.max()), 3),
                   "anteil_positiv_pct": round(100 * float(np.mean(values > 0)), 1),
                   "jobs_min": min(j for _, j, _, _ in per_offset), "jobs_max": max(j for _, j, _, _ in per_offset)}
            rows.append(row)
            print(json.dumps(row), flush=True)

out.mkdir(parents=True, exist_ok=True)
with (out / "ausduennung.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
