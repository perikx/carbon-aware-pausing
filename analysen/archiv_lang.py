import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

code, old_archive, new_archive, gen_old, gen_new, out = (Path(p) for p in sys.argv[1:7])
sys.path.insert(0, str(code))
from prognose_archiv import nachspielen as n  # noqa: E402
from replay.trace_replay import run_contiguous  # noqa: E402

SHAPES = ((6, 12), (12, 18), (12, 24), (14, 22))
ENERGIES = ("knoten-gpu", "job-pc", "knoten-pc")
DRAWS = 2000


def ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return f"[{lo:.2f}, {hi:.2f}]"


def fixed_blocks(labels, cols, stat, rng):
    u, inv = np.unique(labels, return_inverse=True)
    sums = {k: np.bincount(inv, weights=v, minlength=len(u)) for k, v in cols.items()}
    picks = rng.integers(0, len(u), size=(DRAWS, len(u)))
    return ci(stat({k: v[picks].sum(axis=1) for k, v in sums.items()}))


def circular_hours(releases, cols, stat, rng, block_h):
    order = np.argsort(releases)
    r = releases[order]
    c = {k: v[order] for k, v in cols.items()}
    span = int(r[-1] - r[0] + 1)
    pos = r - r[0]
    per_hour = {k: np.bincount(pos, weights=v, minlength=span) for k, v in c.items()}
    nblocks = int(np.ceil(span / block_h))
    starts = rng.integers(0, span, size=(DRAWS, nblocks))
    idx = ((starts[:, :, None] + np.arange(block_h)[None, None, :]) % span).reshape(DRAWS, -1)[:, :span]
    return ci(stat({k: v[idx].sum(axis=1) for k, v in per_hour.items()}))


def pp(cols, key, mask=None):
    m = slice(None) if mask is None else mask
    return 100 * (cols["C"][m].sum() - cols[key][m].sum()) / cols["A"][m].sum()


def analyse(label, data, rows, decomp, first_hour=None):
    truth = data.truths["proxy-ipcc"]
    for length, horizon in SHAPES:
        for energy_name in ENERGIES:
            energy = n.ENERGY_MODELS[energy_name]
            shape = n.JobShape(length, (horizon - length) / length, n.MAX_PAUSES)
            releases = n.valid_releases(data.archived, truth, shape, 25)
            if first_hour is not None:
                releases = releases[releases >= first_hour]
            if len(releases) == 0:
                continue
            oracle = n.run_dp_policy(truth, releases, shape, energy, n.Perfect(truth), n.issue_committed)
            outs = n.run_all(truth, releases, shape, energy, n.ArchivedForecast(data.archived), oracle=oracle)
            dstart = run_contiguous(truth, releases, shape, energy, outs["D"].start)
            cols = {k: outs[k].emissions_g for k in ("A", "C", "D", "D-vorsichtig", "D-gate")}
            cols["Dstart"] = dstart.emissions_g
            days = releases // 24
            for key in ("D", "D-vorsichtig", "D-gate"):
                stat = lambda t, key=key: 100 * (t["C"] - t[key]) / t["A"]  # noqa: E731
                row = {"zeitraum": label, "L": length, "H": horizon, "energie": energy_name, "politik": key,
                       "jobs": len(releases), "tage": len(np.unique(days)), "punkt_pp": round(pp(cols, key), 3),
                       "schlechter_als_C_pct": round(100 * np.mean(cols[key] > cols["C"] + 1e-9), 1),
                       "mit_pause_pct": round(100 * np.mean(outs[key].pauses > 0), 1)}
                row["tag_1d"] = fixed_blocks(days, cols, stat, np.random.default_rng(7))
                for k in (3, 7):
                    row[f"tage_fest_{k}d"] = fixed_blocks(releases // (24 * k), cols, stat, np.random.default_rng(7))
                for bh in (72, 168):
                    row[f"kreis_{bh}h"] = circular_hours(releases, cols, stat, np.random.default_rng(42), bh)
                thin = np.zeros(len(releases), dtype=bool)
                last = -10**9
                for i, r in enumerate(releases):
                    if r - last >= horizon:
                        thin[i] = True
                        last = r
                row["ausgeduennt_jobs"] = int(thin.sum())
                row["ausgeduennt_pp"] = round(pp(cols, key, thin), 3)
                half = np.median(releases)
                row["erste_haelfte_pp"] = round(pp(cols, key, releases < half), 3)
                row["zweite_haelfte_pp"] = round(pp(cols, key, releases >= half), 3)
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
            a = cols["A"].sum()
            decomp.append({
                "zeitraum": label, "L": length, "H": horizon, "energie": energy_name, "jobs": len(releases),
                "C_minus_Dstart_pp": round(100 * (cols["C"].sum() - cols["Dstart"].sum()) / a, 4),
                "Dstart_minus_D_pp": round(100 * (cols["Dstart"].sum() - cols["D"].sum()) / a, 4),
                "C_minus_D_pp": round(100 * (cols["C"].sum() - cols["D"].sum()) / a, 4),
                "D_anderer_start_pct": round(100 * np.mean(outs["D"].start != outs["C"].start), 1),
                "D_mit_pause_pct": round(100 * np.mean(outs["D"].pauses > 0), 1),
                "D_schlechter_als_C_pct": round(100 * np.mean(cols["D"] > cols["C"] + 1e-9), 1),
            })
            print(json.dumps(decomp[-1]), flush=True)


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


out.mkdir(parents=True, exist_ok=True)
old = n.prepare(old_archive, gen_old)
new = n.prepare(new_archive, gen_new)
assert old.base == new.base, (old.base, new.base)
old_hours = int((~np.isnan(old.archived.values[:, 0])).nonzero()[0].max()) + 1
meta = {"basis_utc": old.base.isoformat(), "stunden_alt": len(old.truths["proxy-ipcc"]),
        "stunden_neu": len(new.truths["proxy-ipcc"]), "letzte_prognosestunde_alt": old_hours,
        "letzte_prognosestunde_neu": int((~np.isnan(new.archived.values[:, 0])).nonzero()[0].max()) + 1}
print(json.dumps(meta), flush=True)
rows, decomp = [], []
analyse("bis-27.11.", old, rows, decomp)
analyse("bis-5.12.", new, rows, decomp)
analyse("nur-neu-ab-27.11.", new, rows, decomp, first_hour=old_hours)
write(out / "archiv-lang.csv", rows)
write(out / "start-pause-zerlegung.csv", decomp)
(out / "archiv-lang.meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
