"""Replay the pause rule on the archived Electricity Maps forecasts.

The trace replay (``replay/trace_replay.py``) evaluates the strategies with
synthetic forecasts.  This module feeds it the forecasts that were actually
published and archived (``archiv.py``) and evaluates the plans on a
realized carbon intensity of the same hours.  It answers two questions of
the thesis (sections 6.7 and 7.4.2):

* How often would the rule have paused with real forecasts?
* What does pausing add to a start shift alone, under the measured energy
  figures?

Realized intensity.  ``electricitymaps-latest`` is not a measurement: every
archived record is ``isEstimated`` with method ``FORECASTS_HIERARCHY`` and
was created about 6.7 hours before its hour.  The main reference is
therefore a production-mix proxy from the realized net public generation of
Energy-Charts (Fraunhofer ISE), computed with the same emission factors and
the same rules as the 2018-2020 trace (``replay/ci_de.py``).  ``latest``
is kept as a second reference in the forecast's own units.

Forecast as of a decision.  Slot ``t`` is the UTC hour ``t``.  A decision
at the start of slot ``t`` sees the newest snapshot retrieved before that
moment, i.e. the one retrieved in hour ``t - 1`` (about ``hh:05``); its
value for hour ``t + k`` is the forecast with lead ``k``.  If that snapshot
is missing, the one from hour ``t - 2`` is used (the controller accepts
snapshots up to two hours old); its last target hour is then held for one
more slot and counted.

Usage::

    python -m prognose_archiv.nachspielen raster --ziel <Archiv> \\
        --erzeugung <Energy-Charts-Ordner> --aus <Ordner>
    python -m prognose_archiv.nachspielen laeufe --ziel <Archiv> \\
        --laeufe <Ordner mit ba-uni-lauf-*> --aus <Ordner>
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import shutil
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from m1 import carbon
from prognose_archiv.auswerten import FORECAST, load, read_manifest
from replay.ci_de import IPCC_AR5_MEDIAN
from replay.trace_replay import (
    EnergyModel,
    Forecast,
    JobShape,
    Outcome,
    Perfect,
    issue_committed,
    make_forecast,
    run_contiguous,
    run_dp_policy,
    run_policies,
)

HOUR_S = 3600
MAX_LEAD = 24  # Electricity Maps DE: 25 hourly values from the running hour
UTC = dt.timezone.utc

# Energy-Charts ``public_power`` production types -> ENTSO-E names of ci_de.py.
ENERGY_CHARTS_TYPES = {
    "Hydro Run-of-River": "Hydro Run-of-river and poundage",
    "Biomass": "Biomass",
    "Fossil brown coal / lignite": "Fossil Brown coal/Lignite",
    "Fossil hard coal": "Fossil Hard coal",
    "Fossil oil": "Fossil Oil",
    "Fossil coal-derived gas": "Fossil Coal-derived gas",
    "Fossil gas": "Fossil Gas",
    "Geothermal": "Geothermal",
    "Hydro water reservoir": "Hydro Water Reservoir",
    "Nuclear": "Nuclear",
    "Solar": "Solar",
    "Wind onshore": "Wind Onshore",
    "Wind offshore": "Wind Offshore",
}
# no factor, left out of numerator and denominator (mix average), as in ci_de.EXCLUDED
ENERGY_CHARTS_EXCLUDED = ("Hydro pumped storage", "Others", "Waste")
# series of the same response that are not generation of one technology
ENERGY_CHARTS_OTHER = (
    "Hydro pumped storage consumption", "Cross border electricity trading", "Load",
    "Residual load", "Renewable share of load", "Renewable share of generation",
)

# Measured on the uni RTX 5090 PC, ResNet-18 bf16: powers from the run of
# 10./11.11.2026 (complete wall measurement), transition energy from the run
# with a pause of 19./20.11.2026.  ``work_kwh`` is the energy above idle per
# slot, as in replay.trace_replay.EnergyModel.
ENERGY_MODELS = {
    # C_node, GPU board: 409.8 W training, 7.3 W idle, 1.48 kJ per pause
    "knoten-gpu": EnergyModel("knoten-gpu", (409.8 - 7.3) / 1000, 7.3 / 1000, 1480 / 3.6e6),
    # C_node, whole PC at the wall: 515.1 W training, 78.8 W idle, 2.27 kJ per pause
    "knoten-pc": EnergyModel("knoten-pc", (515.1 - 78.8) / 1000, 78.8 / 1000, 2270 / 3.6e6),
    # C_job, whole PC: only the energy above idle belongs to the job
    "job-pc": EnergyModel("job-pc", (515.1 - 78.8) / 1000, 0.0, 2270 / 3.6e6),
}

# (work slots, slots until the deadline): the uni runs and the replay grid
SHAPES = ((4, 6), (4, 12), (6, 12), (12, 18), (12, 24), (14, 22))
MAX_PAUSES = 1  # the controller allows one pause
BAND_G_PER_KWH = 30.0  # uncertainty band of the controller policy in the uni runs
SYNTHETIC = ("horizont-ar1", "ar1-revidiert")
SEEDS = tuple(range(20261127, 20261137))
POLICIES = ("A", "B", "C", "D", "D-vorsichtig", "D-vorsichtig-0", "D-gate", "D-replan", "O-F", "O-H")


def hour_index(moment: dt.datetime, base: dt.datetime) -> int:
    return int((moment - base).total_seconds() // HOUR_S)


# ---------------------------------------------------------------------------
# realized intensity from Energy-Charts


@dataclass
class Generation:
    """Hourly mean MW per production type on a UTC grid starting at ``start``."""

    start: dt.datetime
    columns: dict[str, np.ndarray]
    files: list[dict]

    @property
    def hours(self) -> int:
        return len(next(iter(self.columns.values())))


def load_generation(folder: Path) -> Generation:
    """Read Energy-Charts ``public_power`` responses (15 min) into hourly means."""

    stamps: list[int] = []
    series: dict[str, list] = {}
    files = []
    for path in sorted(folder.glob("public_power_*.json")):
        raw = path.read_bytes()
        files.append({"file": path.name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
        payload = json.loads(raw)
        if payload.get("deprecated"):
            raise ValueError(f"{path.name}: response marked deprecated")
        count = len(payload["unix_seconds"])
        names = [entry["name"] for entry in payload["production_types"]]
        unknown = set(names) - set(ENERGY_CHARTS_TYPES) - set(ENERGY_CHARTS_EXCLUDED) - set(ENERGY_CHARTS_OTHER)
        if unknown:
            raise ValueError(f"{path.name}: unmapped production types {sorted(unknown)}")
        for name in set(series) | set(names):
            values = next((e["data"] for e in payload["production_types"] if e["name"] == name), None)
            if values is None:
                values = [None] * count
            if len(values) != count:
                raise ValueError(f"{path.name}: {name} has {len(values)} values for {count} stamps")
            series.setdefault(name, [None] * len(stamps)).extend(values)
        stamps.extend(payload["unix_seconds"])
    if not stamps:
        raise ValueError(f"no public_power_*.json in {folder}")
    steps = np.diff(stamps)
    if (steps != 900).any():
        raise ValueError("Energy-Charts series has gaps, duplicates or unordered stamps")
    if stamps[0] % HOUR_S or (stamps[-1] + 900) % HOUR_S:
        raise ValueError("series must start and end on full hours")
    columns = {}
    for name, values in series.items():
        if name in ENERGY_CHARTS_OTHER:
            continue
        array = np.array([np.nan if v is None else float(v) for v in values])
        if np.isnan(array).any():
            raise ValueError(f"missing values in {name}")
        if (array < 0).any():
            raise ValueError(f"negative generation in {name}")
        columns[name] = array.reshape(-1, 4).mean(axis=1)
    start = dt.datetime.fromtimestamp(stamps[0], UTC)
    return Generation(start, columns, files)


def production_mix(generation: Generation, factors: dict[str, float]) -> np.ndarray:
    """Production-mix proxy in gCO2eq/kWh: factor-weighted mean of the mapped types."""

    numerator = np.zeros(generation.hours)
    denominator = np.zeros(generation.hours)
    for name, values in generation.columns.items():
        if name in ENERGY_CHARTS_EXCLUDED:
            continue
        factor = factors[ENERGY_CHARTS_TYPES[name]]
        numerator += factor * values
        denominator += values
    return numerator / denominator


# ---------------------------------------------------------------------------
# archived forecasts as seen at decision time


@dataclass
class Archived:
    """Matrix ``values[t, k]``: forecast for hour ``t + k`` as of the start of hour ``t``."""

    base: dt.datetime
    values: np.ndarray
    age_h: np.ndarray  # hours between the retrieval hour and t: 1, 2, or 0 = none
    held: np.ndarray  # number of trailing leads filled by holding the last target hour


def archived_matrix(issues: dict[dt.datetime, dict[dt.datetime, float]], base: dt.datetime,
                    hours: int, *, max_age_h: int = 2, leads: int = MAX_LEAD) -> Archived:
    values = np.full((hours, leads), np.nan)
    age = np.zeros(hours, dtype=np.int64)
    held = np.zeros(hours, dtype=np.int64)
    for t in range(hours):
        moment = base + dt.timedelta(hours=t)
        for back in range(1, max_age_h + 1):
            issue = issues.get(moment - dt.timedelta(hours=back))
            if issue is None:
                continue
            row = [issue.get(moment + dt.timedelta(hours=k)) for k in range(leads)]
            last = None
            for k, value in enumerate(row):
                if value is None:
                    if last is None:
                        break
                    row[k] = last
                    held[t] += 1
                else:
                    last = value
            if row[0] is None:
                continue
            values[t] = row
            age[t] = back
            break
    return Archived(base, values, age, held)


class ArchivedForecast(Forecast):
    """The archived forecasts behind the replay's ``Forecast`` interface."""

    name = "archiviert"

    def __init__(self, archived: Archived, *, band: float = BAND_G_PER_KWH, offset: int = 0) -> None:
        self.values = archived.values
        self.band = band
        self.offset = offset  # slot index of archived.base in the replay's time axis

    def __call__(self, issue: np.ndarray, slots: np.ndarray) -> np.ndarray:
        lead = slots - issue[:, None]
        if (lead < 0).any() or (lead >= self.values.shape[1]).any():
            raise ValueError("lead outside the archived forecast horizon")
        value = self.values[issue[:, None] - self.offset, lead]
        if np.isnan(value).any():
            raise ValueError("no archived forecast for a decision slot")
        return value

    def half_width(self, issue: np.ndarray, slots: np.ndarray, value: np.ndarray) -> np.ndarray:
        return np.full_like(value, self.band)


def latest_series(latest: dict[dt.datetime, float], base: dt.datetime, hours: int) -> tuple[np.ndarray, int]:
    """Electricity Maps ``latest`` on the grid; single missing hours are interpolated."""

    series = np.full(hours, np.nan)
    for moment, value in latest.items():
        index = hour_index(moment, base)
        if 0 <= index < hours:
            series[index] = value
    known = np.flatnonzero(~np.isnan(series))
    filled = 0
    for index in range(known[0], known[-1] + 1):
        if np.isnan(series[index]):
            if np.isnan(series[index - 1]) or np.isnan(series[index + 1]):
                raise ValueError("more than one consecutive latest hour missing")
            series[index] = (series[index - 1] + series[index + 1]) / 2
            filled += 1
    return series, filled


def valid_releases(archived: Archived, truth: np.ndarray, shape: JobShape, first: int) -> np.ndarray:
    """Releases whose decision slots all have a forecast and whose window has a truth."""

    horizon = shape.horizon
    have = ~np.isnan(archived.values[:, 0])
    releases = []
    for release in range(first, len(truth) - horizon - 5):
        window = slice(release, release + horizon)
        if np.isnan(truth[window]).any() or not have[window].all():
            continue
        # B looks at forecast windows up to H - L + 6 slots from the release
        if np.isnan(truth[release:release + horizon + 6]).any():
            continue
        releases.append(release)
    return np.array(releases, dtype=np.int64)


# ---------------------------------------------------------------------------
# policies and summary


def run_all(truth: np.ndarray, releases: np.ndarray, shape: JobShape, energy: EnergyModel,
            forecast: Forecast, *, oracle: Outcome | None = None) -> dict[str, Outcome]:
    base = ("A", "B", "C", "D", "D-vorsichtig", "D-gate", "D-replan", "O-F", "O-H")
    outcomes = run_policies(truth, releases, shape, energy, forecast, base, oracle=oracle)
    if isinstance(forecast, ArchivedForecast):
        nominal = ArchivedForecast.__new__(ArchivedForecast)
        nominal.values, nominal.band, nominal.offset = forecast.values, 0.0, forecast.offset
        outcomes["D-vorsichtig-0"] = run_dp_policy(
            truth, releases, shape, energy, nominal, issue_committed, gate=True, start_only_start=True)
    elif type(forecast) is Perfect:
        outcomes["D-vorsichtig-0"] = outcomes["D-vorsichtig"]
    else:
        zero = _ZeroBand(forecast)
        outcomes["D-vorsichtig-0"] = run_dp_policy(
            truth, releases, shape, energy, zero, issue_committed, gate=True, start_only_start=True)
    return outcomes


class _ZeroBand(Forecast):
    def __init__(self, inner: Forecast) -> None:
        self.inner, self.name = inner, inner.name

    def __call__(self, issue, slots):
        return self.inner(issue, slots)

    def half_width(self, issue, slots, value):
        return np.zeros_like(value)


def _day_bootstrap(days: np.ndarray, columns: dict[str, np.ndarray], statistic, draws=2000, seed=7):
    labels, inverse = np.unique(days, return_inverse=True)
    sums = {k: np.bincount(inverse, weights=v, minlength=len(labels)) for k, v in columns.items()}
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(labels), size=(draws, len(labels)))
    totals = {k: v[picks].sum(axis=1) for k, v in sums.items()}
    values = statistic(totals)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def summarize(outcomes: dict[str, Outcome], releases: np.ndarray) -> dict:
    a = outcomes["A"].emissions_g
    total = a.sum()
    tolerance = 1e-9 * a
    c = outcomes["C"].emissions_g
    row = {"jobs": int(len(a)), "A_g_je_job": total / len(a)}
    for name in POLICIES[1:]:
        e = outcomes[name].emissions_g
        row[f"{name}_einsparung_pct"] = 100 * (1 - e.sum() / total)
    row["C_schlechter_als_A_pct"] = 100 * float(np.mean(c > a + tolerance))
    row["C_wartet_pct"] = 100 * float(np.mean(outcomes["C"].start > 0))
    for name in ("D", "D-vorsichtig", "D-vorsichtig-0", "D-gate", "D-replan", "O-F", "O-H"):
        out = outcomes[name]
        e = out.emissions_g
        row[f"{name}_minus_C_pp"] = 100 * (c.sum() - e.sum()) / total
        row[f"{name}_mit_pause_pct"] = 100 * float(np.mean(out.pauses > 0))
        row[f"{name}_schlechter_als_C_pct"] = 100 * float(np.mean(e > c + tolerance))
        row[f"{name}_besser_als_C_pct"] = 100 * float(np.mean(e < c - tolerance))
        paused = out.pauses > 0
        # what the jobs that paused gained against C, in % of their immediate start
        row[f"{name}_gewinn_bei_pause_pct"] = (
            100 * float((c[paused] - e[paused]).sum() / a[paused].sum()) if paused.any() else math.nan)
    days = releases // 24
    columns = {k: outcomes[k].emissions_g for k in ("A", "C", "D", "D-vorsichtig", "D-vorsichtig-0", "D-gate", "O-H")}
    for label, key in (("C", None), ("D_minus_C", "D"), ("D-vorsichtig_minus_C", "D-vorsichtig"),
                       ("D-vorsichtig-0_minus_C", "D-vorsichtig-0"), ("D-gate_minus_C", "D-gate")):
        if key is None:
            stat = lambda t: 100 * (1 - t["C"] / t["A"])  # noqa: E731
        else:
            stat = lambda t, key=key: 100 * (t["C"] - t[key]) / t["A"]  # noqa: E731
        low, high = _day_bootstrap(days, columns, stat)
        row[f"{label}_ci95_low"], row[f"{label}_ci95_high"] = low, high
    return row


# ---------------------------------------------------------------------------
# forecast quality against both references


def forecast_quality(archived: Archived, references: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for name, truth in references.items():
        for lead in range(archived.values.shape[1]):
            forecast = archived.values[: len(truth) - lead, lead]
            actual = truth[lead: lead + len(forecast)]
            ok = ~np.isnan(forecast) & ~np.isnan(actual)
            f, y = forecast[ok], actual[ok]
            if len(f) < 10:
                continue
            rows.append({
                "referenz": name, "vorlauf_h": lead, "n": int(len(f)),
                "bias": float(np.mean(f - y)), "mae": float(np.mean(np.abs(f - y))),
                "korrelation": float(np.corrcoef(f, y)[0, 1]),
                # the same after removing the mean level difference (other signal definition)
                "mae_ohne_niveau": float(np.mean(np.abs((f - f.mean()) - (y - y.mean())))),
            })
    return rows


def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    ends = np.r_[starts[1:], len(values)]
    ranks = np.empty(len(values))
    ranks[order] = np.repeat((starts + ends - 1) / 2, ends - starts)
    return ranks


def ranking_quality(archived: Archived, truth: np.ndarray, window: int) -> dict:
    """Spearman correlation between forecast and truth within the next ``window`` hours."""

    values = []
    for t in range(len(truth) - window):
        f = archived.values[t, :window]
        y = truth[t:t + window]
        if np.isnan(f).any() or np.isnan(y).any():
            continue
        rf = average_ranks(f)
        ry = average_ranks(y)
        values.append(np.corrcoef(rf, ry)[0, 1])
    values = np.array(values)
    return {"fenster_h": window, "n": int(len(values)), "median": float(np.median(values)),
            "mittel": float(np.mean(values)), "p10": float(np.percentile(values, 10))}


# ---------------------------------------------------------------------------
# grid


@dataclass
class Data:
    base: dt.datetime
    archived: Archived
    truths: dict[str, np.ndarray]
    latest_filled: int
    generation: Generation


def prepare(archive_root: Path, generation_folder: Path) -> Data:
    archive = load(archive_root)
    if archive.bad_checksum:
        raise ValueError(f"checksum mismatch: {archive.bad_checksum[:3]}")
    generation = load_generation(generation_folder)
    first_latest = min(archive.latest)
    base = max(first_latest, generation.start)
    offset = hour_index(base, generation.start)
    proxy = production_mix(generation, IPCC_AR5_MEDIAN)[offset:]
    hours = len(proxy)
    latest, filled = latest_series(archive.latest, base, hours)
    archived = archived_matrix(archive.issues, base, hours)
    return Data(base, archived, {"proxy-ipcc": proxy, "em-latest": latest}, filled, generation)


def grid(data: Data, *, shapes=SHAPES, energies=ENERGY_MODELS, seeds=SEEDS, first_release: int = 25):
    rows = []
    for truth_name, truth in data.truths.items():
        for (length, horizon), (energy_name, energy) in ((s, e) for s in shapes for e in energies.items()):
            shape = JobShape(length, (horizon - length) / length, MAX_PAUSES)
            assert shape.horizon == horizon
            releases = valid_releases(data.archived, truth, shape, first_release)
            perfect = Perfect(truth)
            oracle = run_dp_policy(truth, releases, shape, energy, perfect, issue_committed)
            forecasts: list[tuple[str, int | None, Forecast]] = [
                ("perfekt", None, perfect),
                ("archiviert", None, ArchivedForecast(data.archived)),
                ("persistenz-24h", None, make_forecast("persistenz-24h", truth, 0)),
            ]
            forecasts += [(name, seed, make_forecast(name, truth, seed)) for name in SYNTHETIC for seed in seeds]
            for forecast_name, seed, forecast in forecasts:
                outcomes = run_all(truth, releases, shape, energy, forecast, oracle=oracle)
                row = {"referenz": truth_name, "energie": energy_name, "L": length, "H": horizon,
                       "K": MAX_PAUSES, "prognose": forecast_name, "seed": seed}
                row.update(summarize(outcomes, releases))
                rows.append(row)
                print(f"{truth_name} {energy_name} L={length} H={horizon} {forecast_name} {seed or ''}: "
                      f"C {row['C_einsparung_pct']:.2f} % D-vorsichtig {row['D-vorsichtig_minus_C_pp']:+.2f} pp "
                      f"({row['D-vorsichtig_mit_pause_pct']:.1f} % mit Pause) D-gate "
                      f"{row['D-gate_minus_C_pp']:+.2f} pp", flush=True)
    return rows


# ---------------------------------------------------------------------------
# recorded uni runs: same decisions on the server archive?


def _em_only_archive(root: Path, target: Path) -> None:
    """A copy of the archive that holds only the Electricity Maps forecast records.

    ``m1.carbon`` reads the whole month manifest on every decision; with the
    other sources left out the simulation is fast and uses the same code.
    """

    (target / "manifest").mkdir(parents=True)
    by_month: dict[str, list[str]] = {}
    for record in read_manifest(root):
        if record.get("source") != FORECAST or record.get("status") != "ok":
            continue
        by_month.setdefault(record["retrieved_at"][:7], []).append(json.dumps(record))
        copy = target / record["file"]
        copy.parent.mkdir(parents=True, exist_ok=True)
        # a copy, not a link: m1.carbon resolves the path and requires it inside the archive
        shutil.copyfile(root / record["file"], copy)
    for month, lines in by_month.items():
        (target / "manifest" / f"{month}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def simulate(policy: carbon.Policy, *, release: float, deadline: float, steps: int, mode: str) -> dict:
    """The decisions of ``workload/carbon_control.py`` without training.

    Work progresses at ``policy.step_seconds`` per step; checks happen once per
    slot after the start, as in ``check``; at most one pause.
    """

    planner = replace(policy, joint_start=False) if mode == "start-only" else policy
    first = carbon.plan(planner, now=release, deadline=deadline, remaining_steps=steps, starting=True)
    start = first.get("resume_at", release)
    decisions = [first]
    segments = []
    now, done = start, 0
    pause = None
    if mode != "start-only":
        check = start + policy.slot_seconds
        while True:
            left = steps - done
            if now + left * policy.step_seconds <= check:
                break
            done += round((check - now) / policy.step_seconds)
            segments.append((now, check))
            now = check
            decision = carbon.plan(policy, now=now, deadline=deadline, remaining_steps=steps - done)
            decisions.append(decision)
            if decision["action"] == "pause":
                pause = {"at": now, "resume_at": decision["resume_at"], "step": done}
                now = decision["resume_at"]
                break
            check = now + policy.slot_seconds
    end = now + (steps - done) * policy.step_seconds
    segments.append((now, end))
    return {"start_at": start, "decisions": decisions, "pause": pause, "segments": segments,
            "completion": end, "deadline_met": end <= deadline}


def recorded_runs(archive_root: Path, runs: Path) -> dict:
    """Re-decide the recorded uni runs on the server archive.

    ``entscheidungen``: every logged decision again, at the logged time and
    with the logged number of remaining slots, on the server's snapshot.
    ``gegenrechnung``: the whole run simulated from its release, with work
    progressing evenly at the calibrated step time, as recorded and with
    ``joint_start``.  The real progress differs by seconds per hour, so a
    decision with a margin of a few tenths of a percent can come out the
    other way; the first part is the check of the archive, the second a
    counterfactual.
    """

    decisions, counterfactual = [], []
    with tempfile.TemporaryDirectory() as tmp:
        em = Path(tmp) / "archiv"
        _em_only_archive(archive_root, em)
        for run in sorted(runs.glob("ba-uni-lauf-*")):
            for arm in ("start-only", "pausiert"):
                path = run / "training" / arm / "carbon-state.json"
                if not path.exists():
                    continue
                state = json.loads(path.read_text(encoding="utf-8"))
                contract = state["contract"]
                if "synthetisch" in json.dumps(state["decisions"][0].get("forecast", {})):
                    continue  # functional test with a prescribed forecast
                fields = {k: v for k, v in contract["policy"].items() if k in carbon.Policy.__dataclass_fields__}
                policy = carbon.Policy(**{**fields, "archive": str(em)})
                mode = contract.get("mode", "d-vorsichtig")
                for index, logged in enumerate(state["decisions"]):
                    starting = index == 0
                    planner = replace(policy, joint_start=False) if mode == "start-only" else policy
                    values, provenance = carbon.forecast(planner, logged["at"], len(logged["values"]))
                    again = carbon.decide(values, logged["remaining_slots"], planner, starting=starting)
                    decisions.append({
                        "lauf": run.name, "arm": arm, "zeit": logged["at"], "start": starting,
                        "slots": logged["remaining_slots"],
                        "aktion_protokoll": logged["action"], "grund_protokoll": logged["reason"],
                        "offset_protokoll": logged.get("offset"),
                        "aktion_archiv": again["action"], "grund_archiv": again["reason"],
                        "offset_archiv": again.get("offset"),
                        "gleiche_ausgabe": abs(provenance["provider_updated_at"]
                                               - logged["forecast"]["provider_updated_at"]) < 1,
                        "max_abweichung_g": max(abs(a - b) for a, b in zip(values, logged["values"])),
                    })
                variants = [("wie im Lauf", policy)]
                if mode != "start-only":
                    variants.append(("joint_start", replace(policy, joint_start=True)))
                for variant, used in variants:
                    sim = simulate(used, release=state["released_at"], deadline=contract["deadline"],
                                   steps=contract["steps"], mode=mode)
                    counterfactual.append({
                        "lauf": run.name, "arm": arm, "modus": mode, "variante": variant,
                        "policy": {k: v for k, v in asdict(used).items() if k != "archive"},
                        "freigabe": state["released_at"], "frist": contract["deadline"],
                        "start_protokoll": state["start_at"], "start_gegenrechnung": sim["start_at"],
                        "pause_protokoll": state.get("pause"), "pause_gegenrechnung": sim["pause"],
                        "entscheidungen": [{k: d.get(k) for k in ("at", "action", "reason", "remaining_slots",
                                                                     "continue_g", "pause_g", "start_only_g",
                                                                     "joint_g", "offset")}
                                           for d in sim["decisions"]],
                        "segmente": sim["segments"], "abschluss": sim["completion"],
                        "frist_gehalten": sim["deadline_met"],
                    })
    return {"entscheidungen": decisions, "gegenrechnung": counterfactual}


def decision_margins(runs: Path) -> list[dict]:
    """Every hourly check of the recorded runs: how far the pause plan was from winning."""

    rows = []
    for run in sorted(runs.glob("ba-uni-lauf-*")):
        path = run / "training" / "pausiert" / "carbon-state.json"
        if not path.exists():
            continue
        state = json.loads(path.read_text(encoding="utf-8"))
        for decision in state["decisions"]:
            if "continue_g" not in decision:
                continue
            keep, pause = decision["continue_g"], decision["pause_g"]
            rows.append({
                "lauf": run.name,
                "zeit_utc": dt.datetime.fromtimestamp(decision["at"], UTC).strftime("%Y-%m-%dT%H:%MZ"),
                "verbleibende_slots": decision["remaining_slots"], "aktion": decision["action"],
                "grund": decision["reason"], "weiter_g": keep, "pause_g": pause,
                "abstand_pct": 100 * (pause - keep) / keep,
                "synthetisch": "synthetisch" in decision.get("forecast", {}).get("file", ""),
            })
    return rows


# ---------------------------------------------------------------------------
# dry run of the controller with the uni-run policies at every hour


@dataclass(frozen=True)
class Power:
    """Measured powers of one system boundary; idle 0 is the C_job accounting."""

    name: str
    training_w: float
    idle_w: float
    transition_j: float


@dataclass(frozen=True)
class DryRun:
    name: str
    policy: dict  # m1.carbon.Policy fields without archive and step_seconds
    work_h: float
    budget_h: float
    powers: tuple[Power, ...]


GPU_CPU_POLICY = dict(slot_seconds=3600, work_kwh=0.397, idle_kwh=0.0207, transition_kwh=0.00034,
                      transition_seconds=300, uncertainty_g_per_kwh=30)
IDLE_ZERO_POLICY = dict(slot_seconds=3600, work_kwh=0.436, idle_kwh=0.0, transition_kwh=0.0007,
                        transition_seconds=300, uncertainty_g_per_kwh=0)
DRY_RUNS = (
    # policy of the runs of 6./7.11. and 10./11.11. (and of the functional test), 6 h work, 12 h budget
    DryRun("6h-12h-band30", GPU_CPU_POLICY, 6, 12, (
        Power("wie-kalibriert", 417.7, 20.7, 1224), Power("ganzer-pc", 515.1, 78.8, 2270))),
    # policy of the chained runs of 12.-16.11.: idle 0, no band, 14 h work, 22 h budget
    DryRun("14h-22h-leerlauf0-band0", IDLE_ZERO_POLICY, 14, 22, (
        Power("job-pc", 515.1 - 78.8, 0.0, 2270), Power("ganzer-pc", 515.1, 78.8, 2270))),
)


def integrate(truth: np.ndarray, base: float, start: float, end: float) -> float:
    """Integral of the hourly intensity over [start, end] in g/kWh times hours."""

    total, moment = 0.0, start
    while moment < end - 1e-9:
        index = int((moment - base) // HOUR_S)
        stop = min(end, base + (index + 1) * HOUR_S)
        total += truth[index] * (stop - moment) / HOUR_S
        moment = stop
    return total


def emissions(sim: dict, release: float, power: Power, truth: np.ndarray, base: float) -> float:
    """Grams: training power while working, idle power from release to completion otherwise."""

    work = sum(integrate(truth, base, a, b) for a, b in sim["segments"])
    whole = integrate(truth, base, release, sim["completion"])
    grams = (power.training_w - power.idle_w) / 1000 * work + power.idle_w / 1000 * whole
    if sim["pause"]:
        index = int((sim["pause"]["at"] - base) // HOUR_S)
        grams += power.transition_j / 3.6e6 * truth[index]
    return grams


def dry_runs(archive_root: Path, data: Data, *, minute: int = 30) -> list[dict]:
    """Every hour of the archive as a release, for each uni-run policy."""

    rows = []
    base = data.base.timestamp()
    with tempfile.TemporaryDirectory() as tmp:
        em = Path(tmp) / "archiv"
        _em_only_archive(archive_root, em)
        hours = len(data.truths["proxy-ipcc"])
        for setup in DRY_RUNS:
            policy = carbon.Policy(archive=str(em), step_seconds=1.0, **setup.policy)
            steps = round(setup.work_h * 3600)
            release = base + HOUR_S + minute * 60
            while release + setup.budget_h * 3600 <= base + hours * HOUR_S:
                deadline = release + setup.budget_h * 3600
                immediate = {"segments": [(release, release + steps)], "pause": None, "completion": release + steps}
                arms = {"sofort": immediate}
                for arm, used, mode in (("start-only", policy, "start-only"),
                                        ("d-vorsichtig", policy, "d-vorsichtig"),
                                        ("joint-start", replace(policy, joint_start=True), "d-vorsichtig")):
                    arms[arm] = simulate(used, release=release, deadline=deadline, steps=steps, mode=mode)
                row = {"lauf": setup.name, "freigabe_utc": dt.datetime.fromtimestamp(release, UTC).isoformat()}
                for arm, sim in arms.items():
                    if arm != "sofort":
                        first = sim["decisions"][0]
                        row[f"{arm}_grund_start"] = first.get("reason")
                        row[f"{arm}_warten_h"] = (sim["start_at"] - release) / 3600
                        row[f"{arm}_pause"] = bool(sim["pause"])
                        row[f"{arm}_pause_h"] = ((sim["pause"]["resume_at"] - sim["pause"]["at"]) / 3600
                                                 if sim["pause"] else 0.0)
                        row[f"{arm}_frist"] = sim["deadline_met"]
                        row[f"{arm}_ohne_prognose"] = sum(d.get("reason") == "forecast_unavailable"
                                                          for d in sim["decisions"])
                    for power in setup.powers:
                        for truth_name, truth in data.truths.items():
                            row[f"{arm}_{power.name}_{truth_name}_g"] = emissions(sim, release, power, truth, base)
                rows.append(row)
                release += HOUR_S
    return rows


def dry_run_summary(rows: list[dict]) -> list[dict]:
    summary = []
    for setup in DRY_RUNS:
        mine = [r for r in rows if r["lauf"] == setup.name]
        days = np.array([dt.datetime.fromisoformat(r["freigabe_utc"]).toordinal() for r in mine])
        for arm in ("start-only", "d-vorsichtig", "joint-start"):
            entry = {"lauf": setup.name, "arm": arm, "freigaben": len(mine),
                     "wartet_pct": 100 * np.mean([r[f"{arm}_warten_h"] > 0 for r in mine]),
                     "warten_mittel_h": float(np.mean([r[f"{arm}_warten_h"] for r in mine])),
                     "pause_pct": 100 * np.mean([r[f"{arm}_pause"] for r in mine]),
                     "pause_mittel_h": float(np.mean([r[f"{arm}_pause_h"] for r in mine if r[f"{arm}_pause"]]
                                                     or [math.nan])),
                     "frist_gehalten_pct": 100 * np.mean([r[f"{arm}_frist"] for r in mine]),
                     "ohne_prognose": int(sum(r[f"{arm}_ohne_prognose"] for r in mine))}
            for power in setup.powers:
                for truth in ("proxy-ipcc", "em-latest"):
                    key = lambda a: np.array([r[f"{a}_{power.name}_{truth}_g"] for r in mine])  # noqa: E731
                    now, only, this = key("sofort"), key("start-only"), key(arm)
                    entry[f"{power.name}_{truth}_gegen_sofort_pct"] = 100 * (1 - this.sum() / now.sum())
                    entry[f"{power.name}_{truth}_gegen_start_only_pp"] = 100 * (only.sum() - this.sum()) / now.sum()
                    entry[f"{power.name}_{truth}_schlechter_als_start_only_pct"] = 100 * float(
                        np.mean(this > only + 1e-9 * now))
                    low, high = _day_bootstrap(days, {"n": now, "o": only, "t": this},
                                               lambda t: 100 * (t["o"] - t["t"]) / t["n"])
                    entry[f"{power.name}_{truth}_gegen_start_only_ci95"] = f"{low:.2f} bis {high:.2f}"
            summary.append(entry)
    return summary


# ---------------------------------------------------------------------------
# command line


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="befehl", required=True)
    raster = sub.add_parser("raster", help="strategies on the archived forecasts")
    raster.add_argument("--ziel", type=Path, required=True, help="archive folder (manifest/, 2026/)")
    raster.add_argument("--erzeugung", type=Path, required=True, help="folder with public_power_*.json")
    raster.add_argument("--aus", type=Path, required=True)
    trocken = sub.add_parser("trockenlauf", help="the controller with the uni-run policies at every hour")
    trocken.add_argument("--ziel", type=Path, required=True)
    trocken.add_argument("--erzeugung", type=Path, required=True)
    trocken.add_argument("--aus", type=Path, required=True)
    laeufe = sub.add_parser("laeufe", help="re-decide the recorded uni runs on the archive")
    laeufe.add_argument("--ziel", type=Path, required=True)
    laeufe.add_argument("--laeufe", type=Path, required=True)
    laeufe.add_argument("--aus", type=Path, required=True)
    args = parser.parse_args()
    args.aus.mkdir(parents=True, exist_ok=True)
    if args.befehl == "laeufe":
        results = recorded_runs(args.ziel, args.laeufe)
        (args.aus / "laeufe-nachgespielt.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
        _write_csv(args.aus / "laeufe-entscheidungen-archiv.csv", results["entscheidungen"])
        _write_csv(args.aus / "entscheidungen.csv", decision_margins(args.laeufe))
        return
    data = prepare(args.ziel, args.erzeugung)
    if args.befehl == "trockenlauf":
        rows = dry_runs(args.ziel, data)
        _write_csv(args.aus / "trockenlauf.csv", rows)
        _write_csv(args.aus / "trockenlauf-zusammenfassung.csv", dry_run_summary(rows))
        return
    hours = [data.base + dt.timedelta(hours=t) for t in range(len(data.truths["proxy-ipcc"]))]
    with (args.aus / "realisiert.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["utc_hour_start", "proxy_ipcc_g_per_kwh", "em_latest_g_per_kwh",
                         "prognose_vorlauf0_g_per_kwh", "prognose_alter_h", "prognose_gehalten"])
        for t, moment in enumerate(hours):
            writer.writerow([moment.strftime("%Y-%m-%dT%H:%MZ"), round(float(data.truths["proxy-ipcc"][t]), 2),
                             data.truths["em-latest"][t], data.archived.values[t, 0],
                             int(data.archived.age_h[t]), int(data.archived.held[t])])
    quality = forecast_quality(data.archived, data.truths)
    _write_csv(args.aus / "prognosefehler.csv", quality)
    ranking = [dict(referenz=name, **ranking_quality(data.archived, truth, window))
               for name, truth in data.truths.items() for window in (6, 12, 24)]
    rows = grid(data)
    _write_csv(args.aus / "raster.csv", rows)
    meta = {
        "basis_utc": data.base.isoformat(), "stunden": len(hours),
        "latest_interpoliert": data.latest_filled,
        "prognose_alter_h": {str(k): int(v) for k, v in zip(*np.unique(data.archived.age_h, return_counts=True))},
        "prognose_gehaltene_werte": int(data.archived.held.sum()),
        "energy_charts_dateien": data.generation.files,
        "energiemodelle": {k: asdict(v) for k, v in ENERGY_MODELS.items()},
        "band_g_per_kwh": BAND_G_PER_KWH, "max_pausen": MAX_PAUSES,
        "seeds": list(SEEDS), "rangkorrelation": ranking,
    }
    (args.aus / "raster.meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
