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
OFFSETS = (-50.0, 50.0)
DRAWS = 2000
WEEKS = 6


def pp(cols, mask):
    return 100 * (cols["C"][mask].sum() - cols["D"][mask].sum()) / cols["A"][mask].sum()


def day_ci(releases, cols, mask):
    days = releases[mask] // 24
    u, inv = np.unique(days, return_inverse=True)
    sums = {k: np.bincount(inv, weights=v[mask], minlength=len(u)) for k, v in cols.items()}
    picks = np.random.default_rng(7).integers(0, len(u), size=(DRAWS, len(u)))
    t = {k: v[picks].sum(axis=1) for k, v in sums.items()}
    lo, hi = np.percentile(100 * (t["C"] - t["D"]) / t["A"], [2.5, 97.5])
    return round(float(lo), 3), round(float(hi), 3)


def replay(data, releases, shape, energy, archived=None):
    truth = data.truths["proxy-ipcc"]
    forecast = n.ArchivedForecast(archived or data.archived)
    oracle = n.run_dp_policy(truth, releases, shape, energy, n.Perfect(truth), n.issue_committed)
    return n.run_all(truth, releases, shape, energy, forecast, oracle=oracle)


def cols_of(outs):
    return {k: outs[k].emissions_g for k in ("A", "C", "D")}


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
truth_new = new.truths["proxy-ipcc"]
truth_old = old.truths["proxy-ipcc"]
shared = min(len(truth_old), len(truth_new))
proxy_changed = np.abs(truth_old[:shared] - truth_new[:shared]) > 1e-9
meta = {"basis_utc": new.base.isoformat(), "stunden_neu": len(truth_new), "letzte_prognosestunde_alt": old_hours,
        "proxy_stunden_geaendert": int(proxy_changed.sum()),
        "proxy_groesste_aenderung_g_per_kwh": round(float(np.abs(truth_old[:shared] - truth_new[:shared]).max()), 3)}
print(json.dumps(meta), flush=True)

weeks, cohorts, losses, offsets = [], [], [], []
for length, horizon in SHAPES:
    shape = n.JobShape(length, (horizon - length) / length, n.MAX_PAUSES)
    rel_old = n.valid_releases(old.archived, truth_old, shape, 25)
    rel_new = n.valid_releases(new.archived, truth_new, shape, 25)
    in_old = np.isin(rel_new, rel_old)
    only_new = rel_new >= old_hours
    boundary = ~in_old & ~only_new
    for energy_name in ENERGIES:
        energy = n.ENERGY_MODELS[energy_name]
        outs = replay(new, rel_new, shape, energy)
        cols = cols_of(outs)
        old_cols = cols_of(replay(old, rel_old, shape, energy))
        all_rel = np.ones(len(rel_new), dtype=bool)
        cohorts.append({
            "L": length, "H": horizon, "energie": energy_name,
            "jobs_bis_27_11": len(rel_old), "jobs_bis_5_12": len(rel_new),
            "davon_wie_bis_27_11": int(in_old.sum()), "davon_am_uebergang": int(boundary.sum()),
            "davon_nur_neu": int(only_new.sum()),
            "erste_freigabe_utc": str(n.dt.timedelta(hours=int(rel_new[0])) + new.base),
            "letzte_freigabe_utc": str(n.dt.timedelta(hours=int(rel_new[-1])) + new.base),
            "pp_bis_27_11_alter_proxy": round(pp(old_cols, np.ones(len(rel_old), dtype=bool)), 4),
            "pp_selbe_jobs_neuer_proxy": round(pp(cols, in_old), 4),
            "pp_am_uebergang": round(pp(cols, boundary), 4),
            "pp_nur_neu": round(pp(cols, only_new), 4),
            "pp_bis_5_12": round(pp(cols, all_rel), 4)})
        print(json.dumps(cohorts[-1]), flush=True)
        week = np.minimum(rel_new // 168, WEEKS - 1)
        for w in np.unique(week):
            m = week == w
            lo, hi = day_ci(rel_new, cols, m)
            daily_range = [np.ptp(truth_new[d * 24:(d + 1) * 24]) for d in np.unique(rel_new[m] // 24)]
            ranks = [np.corrcoef(n.average_ranks(new.archived.values[t, :24]), n.average_ranks(truth_new[t:t + 24]))[0, 1]
                     for t in rel_new[m]]
            weeks.append({
                "L": length, "H": horizon, "energie": energy_name, "woche": int(w) + 1,
                "von_utc": str(n.dt.timedelta(hours=int(w * 168)) + new.base),
                "jobs": int(m.sum()), "tage": len(np.unique(rel_new[m] // 24)),
                "D_minus_C_pp": round(pp(cols, m), 4), "ci_lo": lo, "ci_hi": hi,
                "D_schlechter_als_C_pct": round(100 * np.mean(cols["D"][m] > cols["C"][m] + 1e-9), 1),
                "D_mit_pause_pct": round(100 * np.mean(outs["D"].pauses[m] > 0), 1),
                "bis_utc": str(n.dt.timedelta(hours=int(rel_new[m][-1]) + 1) + new.base),
                "proxy_tagesspanne_g_per_kwh": round(float(np.mean(daily_range)), 1),
                "rangkorrelation_24h_median": round(float(np.median(ranks)), 3)})
            print(json.dumps(weeks[-1]), flush=True)
        loo = [round(pp(cols, week != w), 4) for w in np.unique(week)]
        cohorts[-1]["ohne_eine_woche_min_pp"] = min(loo)
        cohorts[-1]["ohne_eine_woche_max_pp"] = max(loo)
        diff = cols["C"] - cols["D"]
        worse = diff < -1e-9
        losses.append({
            "L": length, "H": horizon, "energie": energy_name, "jobs": len(rel_new),
            "mittlere_ersparnis_D_gegen_C_g": round(float(diff.mean()), 2),
            "mittlere_emission_A_g": round(float(cols["A"].mean()), 1),
            "D_schlechter_pct": round(100 * float(worse.mean()), 1),
            "verlust_median_g": round(float(np.median(-diff[worse])), 2) if worse.any() else 0.0,
            "verlust_p90_g": round(float(np.percentile(-diff[worse], 90)), 2) if worse.any() else 0.0,
            "verlust_max_g": round(float((-diff[worse]).max()), 2) if worse.any() else 0.0,
            "gewinn_median_g": round(float(np.median(diff[diff > 1e-9])), 2) if (diff > 1e-9).any() else 0.0})
        print(json.dumps(losses[-1]), flush=True)
        if (length, horizon) == (12, 24):
            base_outs = replay(old, rel_old, shape, energy)
            base_cols = cols_of(base_outs)
            for b in OFFSETS:
                shifted = n.Archived(old.archived.base, old.archived.values + b, old.archived.age_h, old.archived.held)
                o = replay(old, rel_old, shape, energy, shifted)
                c = cols_of(o)
                offsets.append({
                    "L": length, "H": horizon, "energie": energy_name, "versatz_g_per_kwh": b, "jobs": len(rel_old),
                    "C_anderer_start": int((o["C"].start != base_outs["C"].start).sum()),
                    "D_anderer_start": int((o["D"].start != base_outs["D"].start).sum()),
                    "D_andere_pausen": int((o["D"].pauses != base_outs["D"].pauses).sum()),
                    "C_ersparnis_pct_ohne": round(100 * (1 - base_cols["C"].sum() / base_cols["A"].sum()), 4),
                    "C_ersparnis_pct_mit": round(100 * (1 - c["C"].sum() / c["A"].sum()), 4),
                    "D_minus_C_pp_ohne": round(pp(base_cols, np.ones(len(rel_old), dtype=bool)), 4),
                    "D_minus_C_pp_mit": round(pp(c, np.ones(len(rel_old), dtype=bool)), 4)})
                print(json.dumps(offsets[-1]), flush=True)

write(out / "wochen.csv", weeks)
write(out / "kohorten.csv", cohorts)
write(out / "verluste.csv", losses)
write(out / "versatz.csv", offsets)
(out / "zeitverlauf.meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
