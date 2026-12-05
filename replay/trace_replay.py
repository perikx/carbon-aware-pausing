"""Trace replay of the thesis policies on an hourly carbon-intensity series.

This is evaluation level 2 of the research report (section 11.2): measured
energy figures combined with a historical carbon trace.  Results are
trace-based counterfactual emission estimates, not executed emissions.

Model (one slot = one hour, as in ``prototype/scheduler_model.py``):

* A job needs ``L`` work slots and must complete by ``release + H`` (slot
  ``H`` is exclusive), ``H = L + round(L * slack)``.  Every work slot is a
  checkpoint boundary.
* A work slot costs ``work_kwh``; from release to completion every slot also
  costs ``idle_kwh`` (whole-node accounting; ``idle_kwh = 0`` is the
  attributable mode).  A pause costs ``transition_kwh`` once, charged in the
  first pause slot, and lasts at least one slot.  This equals the prototype
  with unit segments and ``CheckpointOverhead(checkpoint_energy_kwh=(E,))``.
* At most ``max_pauses`` pauses.

Policies (research report, section 11.1):

* ``A``  immediate start, no pause.
* ``B``  start of the lowest unweighted 6-slot forecast window (issued at
  release), no pause; the window may extend past the deadline.
* ``C``  job-aware start-only on the forecast issued at release.
* ``D``  checkpoint-aware online: the start comes from a plan on the forecast
  issued at release; while running, every slot re-plans on the forecast
  issued then and pauses if that plan pauses now; the resume time of an
  accepted pause is fixed (certified ``resumeAt`` in controller_design.md).
* ``D-vorsichtig``  cautious D: first start exactly as C, and a planned pause
  is taken only if it passes the one-sigma gate heuristic (see
  ``run_dp_policy``).  The gate gives no worst-case guarantee.
* ``D-gate``  D with the same gate, but the start still planned with pauses.
* ``D-replan``  like D, but re-plans in every slot, also while waiting/paused.
* ``O-F`` plan on the release forecast, executed open loop.
* ``O-H`` hindsight optimum on the realized trace (lower bound of the model
  objective).

All planning uses one exact backward dynamic program over the state (work
done, pauses used, phase), vectorized over many jobs.  Realized emissions are
always evaluated on the actual trace.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

FIXED_WINDOW_SLOTS = 6
WAIT, RUN, PAUSED = 0, 1, 2


@dataclass(frozen=True)
class EnergyModel:
    name: str
    work_kwh: float
    idle_kwh: float
    transition_kwh: float


@dataclass(frozen=True)
class JobShape:
    length: int
    slack: float
    max_pauses: int

    @property
    def horizon(self) -> int:
        return self.length + round(self.length * self.slack)


# ---------------------------------------------------------------------------
# forecasts: forecast(issue, slots) with absolute slot indices, issue <= slots


class Forecast:
    name = "abstract"

    def __call__(self, issue: np.ndarray, slots: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def half_width(self, issue: np.ndarray, slots: np.ndarray, value: np.ndarray) -> np.ndarray:
        """One-sigma error the forecaster states for ``value`` (used by D-gate)."""

        raise NotImplementedError


class Perfect(Forecast):
    name = "perfekt"

    def __init__(self, actual: np.ndarray) -> None:
        self.actual = actual

    def __call__(self, issue: np.ndarray, slots: np.ndarray) -> np.ndarray:
        return self.actual[slots]

    def half_width(self, issue: np.ndarray, slots: np.ndarray, value: np.ndarray) -> np.ndarray:
        return np.zeros_like(value)


class GaussianIID(Forecast):
    """Wiesner et al. 2021: actual plus i.i.d. N(0, sigma), sigma = share of the mean."""

    name = "gauss-iid"

    def __init__(self, actual: np.ndarray, *, share: float, max_lead: int, seed: int) -> None:
        self.actual = actual
        self.sigma = share * float(actual.mean())
        self.noise = np.random.default_rng(seed).standard_normal((len(actual), max_lead))

    def __call__(self, issue: np.ndarray, slots: np.ndarray) -> np.ndarray:
        lead = slots - issue[:, None]
        value = self.actual[slots] + self.sigma * self.noise[issue[:, None], lead]
        return np.maximum(value, 0.0)

    def half_width(self, issue: np.ndarray, slots: np.ndarray, value: np.ndarray) -> np.ndarray:
        return np.full_like(value, self.sigma)


class HorizonAR1(Forecast):
    """Relative error growing with lead time and correlated along the horizon.

    ``value = actual * (1 + sigma(h) * z_h)`` with ``sigma(h)`` rising
    linearly from ``sigma0`` at lead 0 to ``sigma_max`` at ``ramp`` slots and
    ``z`` a stationary AR(1) sequence over the lead (unit variance).
    """

    name = "horizont-ar1"

    def __init__(
        self,
        actual: np.ndarray,
        *,
        sigma0: float,
        sigma_max: float,
        ramp: int,
        rho: float,
        max_lead: int,
        seed: int,
    ) -> None:
        self.actual = actual
        rng = np.random.default_rng(seed)
        z = np.empty((len(actual), max_lead))
        z[:, 0] = rng.standard_normal(len(actual))
        scale = math.sqrt(1.0 - rho * rho)
        for lead in range(1, max_lead):
            z[:, lead] = rho * z[:, lead - 1] + scale * rng.standard_normal(len(actual))
        self.sigma = sigma0 + (sigma_max - sigma0) * np.minimum(np.arange(max_lead), ramp) / ramp
        self.relative = self.sigma[None, :] * z

    def __call__(self, issue: np.ndarray, slots: np.ndarray) -> np.ndarray:
        lead = slots - issue[:, None]
        value = self.actual[slots] * (1.0 + self.relative[issue[:, None], lead])
        return np.maximum(value, 0.0)

    def half_width(self, issue: np.ndarray, slots: np.ndarray, value: np.ndarray) -> np.ndarray:
        return self.sigma[slots - issue[:, None]] * value


class HorizonAR1Revised(HorizonAR1):
    """HorizonAR1 whose error for a target hour persists across issue times.

    ``z(issue, target) = sqrt(w) * u[target] + sqrt(1 - w) * z_fresh(issue, lead)``
    with ``u`` a stationary AR(1) over target time (``rho``) and ``z_fresh``
    the per-issue sequence of HorizonAR1; ``sigma(h)`` is unchanged.  Real
    forecasts are revised smoothly, so a share ``w`` of the error stays with
    the target hour.  ``w = 0`` is HorizonAR1.
    """

    name = "ar1-revidiert"

    def __init__(self, actual: np.ndarray, *, persistent_share: float, **kwargs) -> None:
        super().__init__(actual, **kwargs)
        rho = kwargs["rho"]
        rng = np.random.default_rng(kwargs["seed"] + 1)
        target = np.empty(len(actual))
        target[0] = rng.standard_normal()
        scale = math.sqrt(1.0 - rho * rho)
        for slot in range(1, len(actual)):
            target[slot] = rho * target[slot - 1] + scale * rng.standard_normal()
        self.target = target
        self.share = persistent_share
        self.fresh = self.relative / self.sigma[None, :]

    def __call__(self, issue: np.ndarray, slots: np.ndarray) -> np.ndarray:
        lead = slots - issue[:, None]
        z = math.sqrt(self.share) * self.target[slots] + math.sqrt(1.0 - self.share) * self.fresh[
            issue[:, None], lead
        ]
        return np.maximum(self.actual[slots] * (1.0 + self.sigma[lead] * z), 0.0)


class Persistence(Forecast):
    """Value of the same hour one (or more) days earlier that is already known.

    At the start of slot ``t`` the actual values up to ``t - 1`` are known, so
    target ``s`` uses ``s - 24 m`` with the smallest ``m >= 1`` and
    ``s - 24 m <= t - 1``.
    """

    name = "persistenz-24h"

    def __init__(self, actual: np.ndarray, *, period: int = 24) -> None:
        self.actual = actual
        self.period = period
        # in-sample standard deviation of the one-day persistence error
        self.sigma = float(np.std(actual[period:] - actual[:-period]))

    def __call__(self, issue: np.ndarray, slots: np.ndarray) -> np.ndarray:
        lead = slots - issue[:, None]
        days = (lead + self.period) // self.period
        source = slots - self.period * days
        if (source < 0).any():
            raise ValueError("persistence needs history before the first issue time")
        return self.actual[source]

    def half_width(self, issue: np.ndarray, slots: np.ndarray, value: np.ndarray) -> np.ndarray:
        return np.full_like(value, self.sigma)


# ---------------------------------------------------------------------------
# dynamic program


def _values_after(
    future: np.ndarray, shape: JobShape, energy: EnergyModel
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Optimal cost-to-go at the first slot *after* the decision slot.

    ``future[:, s]`` is the carbon value of the s-th slot after the decision
    slot, up to (excluding) the deadline.  Returns ``VR[n, j, k]`` (last slot
    worked, ``j`` slots done, ``k`` pauses used), ``VP[n, j, k]`` (paused) and
    ``VW[n]`` (not started).  ``j = L`` is the completed state with cost 0.
    """

    count, slots = future.shape
    length, budget = shape.length, shape.max_pauses
    run = energy.work_kwh + energy.idle_kwh
    idle = energy.idle_kwh
    pause = energy.idle_kwh + energy.transition_kwh
    value_run = np.full((count, length + 1, budget + 1), np.inf)
    value_run[:, length, :] = 0.0
    value_paused = value_run.copy()
    value_wait = np.full(count, np.inf)
    for s in range(slots - 1, -1, -1):
        c = future[:, s]
        work_next = (run * c)[:, None, None] + value_run[:, 1:, :]
        new_run = work_next.copy()
        if budget:
            np.minimum(
                new_run[:, :, :budget],
                (pause * c)[:, None, None] + value_paused[:, :length, 1:],
                out=new_run[:, :, :budget],
            )
        new_paused = np.minimum((idle * c)[:, None, None] + value_paused[:, :length, :], work_next)
        value_wait = np.minimum(idle * c + value_wait, run * c + value_run[:, 1, 0])
        value_run[:, :length, :] = new_run
        value_paused[:, :length, :] = new_paused
    return value_run, value_paused, value_wait


IssueRule = Callable[[int, np.ndarray, np.ndarray], np.ndarray]


def issue_at_release(m: int, phase: np.ndarray, paused_at: np.ndarray) -> np.ndarray:
    return np.zeros_like(phase, dtype=np.int64)


def issue_now(m: int, phase: np.ndarray, paused_at: np.ndarray) -> np.ndarray:
    return np.full(phase.shape, m, dtype=np.int64)


def issue_committed(m: int, phase: np.ndarray, paused_at: np.ndarray) -> np.ndarray:
    """D: start fixed at release, pause decided now, resume fixed at pause."""

    return np.where(phase == WAIT, 0, np.where(phase == RUN, m, paused_at)).astype(np.int64)


@dataclass
class Outcome:
    emissions_g: np.ndarray
    pauses: np.ndarray
    start: np.ndarray
    completion: np.ndarray


def run_dp_policy(
    actual: np.ndarray,
    releases: np.ndarray,
    shape: JobShape,
    energy: EnergyModel,
    forecast: Forecast,
    issue_rule: IssueRule,
    *,
    gate: bool = False,
    start_only_start: bool = False,
) -> Outcome:
    """Execute a DP-planning policy slot by slot and account on ``actual``.

    With ``gate`` a planned pause is taken only if it still wins in one
    pessimistic scenario: the current slot at the bottom and every later slot
    at the top of the forecaster's one-sigma band, both plans re-optimized,
    idle and transition included.  This is a heuristic, not the robust lower
    bound of ``robust_break_even_lower_bound``: slots in which only the
    continue plan works are pushed to the side that favours the pause, the
    band is only one sigma wide, and the executed resume is the nominal plan,
    not the one the gate evaluated.  Pauses that lose inside the band exist.
    """

    count, horizon, length = len(releases), shape.horizon, shape.length
    if length < 1 or horizon < length:
        raise ValueError("infeasible job shape")
    phase = np.full(count, WAIT, dtype=np.int8)
    done_work = np.zeros(count, dtype=np.int64)
    pauses = np.zeros(count, dtype=np.int64)
    paused_at = np.zeros(count, dtype=np.int64)
    emissions = np.zeros(count)
    start = np.full(count, -1, dtype=np.int64)
    completion = np.full(count, -1, dtype=np.int64)
    run = energy.work_kwh + energy.idle_kwh
    pause = energy.idle_kwh + energy.transition_kwh
    for m in range(horizon):
        active = np.flatnonzero(completion < 0)
        if active.size == 0:
            break
        release = releases[active]
        state = phase[active]
        done, used = done_work[active], pauses[active]
        issue = release + issue_rule(m, state, paused_at[active])
        planned = forecast(issue, release[:, None] + np.arange(m, horizon)[None, :])
        value_run, value_paused, value_wait = _values_after(planned[:, 1:], shape, energy)
        c = planned[:, 0]
        rows = np.arange(active.size)
        work_value = run * c + value_run[rows, np.minimum(done + 1, length), used]
        wait_value = energy.idle_kwh * c + np.where(
            state == WAIT, value_wait, value_paused[rows, done, used]
        )
        pause_value = np.where(
            used < shape.max_pauses,
            pause * c + value_paused[rows, done, np.minimum(used + 1, shape.max_pauses)],
            np.inf,
        )
        works = work_value <= np.where(state == RUN, pause_value, wait_value)
        waiting = np.flatnonzero(state == WAIT)
        if start_only_start and waiting.size:
            # first start exactly as C: planned without any pause
            no_pause = JobShape(shape.length, shape.slack, 0)
            w_run, _, w_wait = _values_after(planned[waiting, 1:], no_pause, energy)
            cw = c[waiting]
            works[waiting] = run * cw + w_run[:, 1, 0] <= energy.idle_kwh * cw + w_wait
        if gate:
            check = np.flatnonzero(~works & (state == RUN))
            if check.size:
                slots = release[check, None] + np.arange(m, horizon)[None, :]
                band = forecast.half_width(issue[check], slots, planned[check])
                future = planned[check, 1:] + band[:, 1:]
                low = np.maximum(planned[check, 0] - band[:, 0], 0.0)
                g_run, g_paused, _ = _values_after(future, shape, energy)
                local = np.arange(check.size)
                d, u = done[check], used[check]
                high = planned[check, 0] + band[:, 0]
                keep_running = run * low + g_run[local, d + 1, u] <= (
                    energy.idle_kwh * low + energy.transition_kwh * high + g_paused[local, d, u + 1]
                )
                works[check[keep_running]] = True
        work = active[works]
        new_pause = active[~works & (state == RUN)]

        realized = actual[releases + m]
        emissions[active] += energy.idle_kwh * realized[active]
        emissions[work] += energy.work_kwh * realized[work]
        emissions[new_pause] += energy.transition_kwh * realized[new_pause]
        pauses[new_pause] += 1
        paused_at[new_pause] = m
        phase[new_pause] = PAUSED
        start[work[phase[work] == WAIT]] = m
        phase[work] = RUN
        done_work[work] += 1
        completion[work[done_work[work] == length]] = m + 1
    if (completion < 0).any():
        raise AssertionError("a DP policy missed the deadline")
    return Outcome(emissions, pauses, start, completion)


def run_contiguous(
    actual: np.ndarray, releases: np.ndarray, shape: JobShape, energy: EnergyModel, start: np.ndarray
) -> Outcome:
    """Account a contiguous run from the relative ``start`` (idle before it)."""

    offsets = np.arange(shape.horizon)[None, :]
    trace = actual[releases[:, None] + offsets]
    working = (offsets >= start[:, None]) & (offsets < start[:, None] + shape.length)
    charged = offsets < start[:, None] + shape.length
    emissions = (trace * (energy.work_kwh * working + energy.idle_kwh * charged)).sum(axis=1)
    return Outcome(emissions, np.zeros(len(releases), dtype=np.int64), start, start + shape.length)


def fixed_window_start(
    releases: np.ndarray, shape: JobShape, forecast: Forecast, window: int = FIXED_WINDOW_SLOTS
) -> np.ndarray:
    latest = shape.horizon - shape.length
    slots = releases[:, None] + np.arange(latest + window)[None, :]
    planned = forecast(releases, slots)
    windows = np.lib.stride_tricks.sliding_window_view(planned, window, axis=1)
    return windows.sum(axis=2).argmin(axis=1).astype(np.int64)


POLICIES = ("A", "B", "C", "D", "D-vorsichtig", "D-gate", "D-replan", "O-F", "O-H")


def run_policies(
    actual: np.ndarray,
    releases: np.ndarray,
    shape: JobShape,
    energy: EnergyModel,
    forecast: Forecast,
    policies: tuple[str, ...] = POLICIES,
    *,
    oracle: Outcome | None = None,
) -> dict[str, Outcome]:
    """Run ``policies``; a precomputed hindsight ``oracle`` may be passed in.

    Under a perfect forecast every DP policy equals O-H (tested), so it is
    computed once and shared.
    """

    result: dict[str, Outcome] = {}
    perfect = Perfect(actual)
    if oracle is None and type(forecast) is Perfect and any(
        policy in policies for policy in ("D", "D-gate", "D-replan", "O-F", "O-H")
    ):
        oracle = run_dp_policy(actual, releases, shape, energy, perfect, issue_at_release)
    shared = ("D", "D-gate", "D-replan", "O-F") if type(forecast) is Perfect else ()
    # with a perfect forecast D-vorsichtig is a start-only start plus exact pauses
    for policy in policies:
        if policy in shared or (policy == "O-H" and oracle is not None):
            assert oracle is not None
            result[policy] = oracle
            continue
        if policy == "A":
            result[policy] = run_contiguous(
                actual, releases, shape, energy, np.zeros(len(releases), dtype=np.int64)
            )
        elif policy == "B":
            result[policy] = run_contiguous(
                actual, releases, shape, energy, fixed_window_start(releases, shape, forecast)
            )
        elif policy == "C":
            start_only = JobShape(shape.length, shape.slack, 0)
            result[policy] = run_dp_policy(
                actual, releases, start_only, energy, forecast, issue_at_release
            )
        elif policy == "D":
            result[policy] = run_dp_policy(actual, releases, shape, energy, forecast, issue_committed)
        elif policy == "D-vorsichtig":
            result[policy] = run_dp_policy(
                actual, releases, shape, energy, forecast, issue_committed,
                gate=True, start_only_start=True,
            )
        elif policy == "D-gate":
            result[policy] = run_dp_policy(
                actual, releases, shape, energy, forecast, issue_committed, gate=True
            )
        elif policy == "D-replan":
            result[policy] = run_dp_policy(actual, releases, shape, energy, forecast, issue_now)
        elif policy == "O-F":
            result[policy] = run_dp_policy(actual, releases, shape, energy, forecast, issue_at_release)
        elif policy == "O-H":
            result[policy] = run_dp_policy(actual, releases, shape, energy, perfect, issue_at_release)
        else:
            raise ValueError(f"unknown policy {policy}")
    return result


# ---------------------------------------------------------------------------
# experiment grid


ENERGY_MODELS = {
    # uni RTX 5090, ResNet-18 bf16, 16 Oct 2026: 417.7 W training, 20.7 W idle,
    # 1.22 kJ per pause (GPU board only; uebung/messung, commit 5a5e76d)
    "zurechenbar": EnergyModel("zurechenbar", 0.4177, 0.0, 1222 / 3.6e6),
    "knoten-gpu": EnergyModel("knoten-gpu", 0.4177 - 0.0207, 0.0207, 1222 / 3.6e6),
    # assumption, not measured: whole PC with 80 W idle and 520 W while training
    "knoten-pc-annahme": EnergyModel("knoten-pc-annahme", 0.44, 0.08, 1222 / 3.6e6),
}

# transition energy scaled up, to find where it starts to matter
TRANSITION_SENSITIVITY = {
    f"knoten-gpu-uebergang-x{factor}": EnergyModel(
        f"knoten-gpu-uebergang-x{factor}", 0.4177 - 0.0207, 0.0207, factor * 1222 / 3.6e6
    )
    for factor in (10, 100, 1000)
}

LENGTHS = (4, 12, 24)
SLACKS = (0.25, 0.5, 1.0)
MAX_PAUSES = 3
MAX_LEAD = 64


def load_trace(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    hours = np.array([np.datetime64(row["utc_hour_start"].rstrip("Z")) for row in rows])
    series = {
        "ipcc": np.array([float(row["ci_ipcc_g_per_kwh"]) for row in rows]),
        "tranberg": np.array([float(row["ci_tranberg_g_per_kwh"]) for row in rows]),
    }
    return hours, series


def release_slots(hours: np.ndarray, *, every: int, history: int, tail: int) -> np.ndarray:
    hour_of_day = (hours - hours.astype("datetime64[D]")).astype("timedelta64[h]").astype(int)
    candidates = np.flatnonzero(hour_of_day % every == 0)
    return candidates[(candidates >= history) & (candidates + tail <= len(hours))]


def make_forecast(name: str, actual: np.ndarray, seed: int) -> Forecast:
    if name == "perfekt":
        return Perfect(actual)
    if name == "gauss-iid":
        return GaussianIID(actual, share=0.05, max_lead=MAX_LEAD, seed=seed)
    if name == "horizont-ar1":
        return HorizonAR1(
            actual, sigma0=0.08, sigma_max=0.16, ramp=72, rho=0.9, max_lead=MAX_LEAD, seed=seed
        )
    if name == "ar1-revidiert":
        return HorizonAR1Revised(
            actual, persistent_share=0.9, sigma0=0.08, sigma_max=0.16, ramp=72, rho=0.9,
            max_lead=MAX_LEAD, seed=seed,
        )
    if name == "persistenz-24h":
        return Persistence(actual)
    raise ValueError(name)


FORECASTS = ("perfekt", "gauss-iid", "horizont-ar1", "ar1-revidiert", "persistenz-24h")


def _bootstrap(weeks: np.ndarray, columns: dict[str, np.ndarray], statistic, draws: int, seed: int):
    labels, inverse = np.unique(weeks, return_inverse=True)
    sums = {key: np.bincount(inverse, weights=value, minlength=len(labels)) for key, value in columns.items()}
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(labels), size=(draws, len(labels)))
    weights = np.zeros((draws, len(labels)))
    np.add.at(weights, (np.repeat(np.arange(draws), len(labels)), picks.ravel()), 1.0)
    totals = {key: weights @ value for key, value in sums.items()}
    values = statistic(totals)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def summarize(outcomes: dict[str, Outcome], releases: np.ndarray, seed: int) -> dict[str, float]:
    a = outcomes["A"].emissions_g
    total_a = a.sum()
    row: dict[str, float] = {"jobs": len(a), "emissionen_A_kg_je_job": total_a / len(a) / 1000}
    for policy, outcome in outcomes.items():
        if policy == "A":
            continue
        row[f"einsparung_{policy}_pct"] = 100 * (1 - outcome.emissions_g.sum() / total_a)
    c = outcomes["C"].emissions_g
    tolerance = 1e-9 * a
    row["C_schlechter_als_A_pct"] = 100 * float(np.mean(c > a + tolerance))
    row["C_schlechter_als_A_1pct_pct"] = 100 * float(np.mean(c > a + 0.01 * a))
    row["C_jct_mittel_h"] = float(outcomes["C"].completion.mean())
    oracle = outcomes["O-H"].emissions_g.sum()
    for name in ("D", "D-vorsichtig", "D-gate", "O-F"):
        if name not in outcomes:
            continue
        d = outcomes[name].emissions_g
        row[f"{name}_minus_C_pp"] = 100 * (c.sum() - d.sum()) / total_a
        row[f"{name}_besser_als_C_pct"] = 100 * float(np.mean(d < c - tolerance))
        row[f"{name}_schlechter_als_C_pct"] = 100 * float(np.mean(d > c + tolerance))
        # worse than C by more than 1 % of the immediate-start emissions
        row[f"{name}_schlechter_als_C_1pct_pct"] = 100 * float(np.mean(d > c + 0.01 * a))
        row[f"{name}_schlechter_als_A_pct"] = 100 * float(np.mean(d > a + tolerance))
        row[f"{name}_pausen_mittel"] = float(outcomes[name].pauses.mean())
        row[f"{name}_mit_pause_pct"] = 100 * float(np.mean(outcomes[name].pauses > 0))
        row[f"{name}_regret_OH_pp"] = 100 * (d.sum() - oracle) / total_a
        row[f"{name}_jct_mittel_h"] = float(outcomes[name].completion.mean())
    d = outcomes["D"].emissions_g
    per_job = 100 * (1 - d / a)
    row["D_job_p10_pct"], row["D_job_median_pct"], row["D_job_p90_pct"] = (
        float(v) for v in np.percentile(per_job, [10, 50, 90])
    )
    weeks = releases // 168
    cols = {"A": a, "C": c, "D": d, "V": outcomes["D-vorsichtig"].emissions_g, "F": outcomes["O-F"].emissions_g}
    for name, statistic in (
        ("C", lambda t: 100 * (1 - t["C"] / t["A"])),
        ("D", lambda t: 100 * (1 - t["D"] / t["A"])),
        ("D_minus_C", lambda t: 100 * (t["C"] - t["D"]) / t["A"]),
        ("D-vorsichtig_minus_C", lambda t: 100 * (t["C"] - t["V"]) / t["A"]),
        ("O-F_minus_C", lambda t: 100 * (t["C"] - t["F"]) / t["A"]),
    ):
        low, high = _bootstrap(weeks, cols, statistic, draws=1000, seed=seed)
        row[f"{name}_ci95_low"], row[f"{name}_ci95_high"] = low, high
    return row


_TRACE: dict[str, np.ndarray] = {}
_RELEASES: np.ndarray | None = None


def _init(trace_path: str, every: int) -> None:
    global _RELEASES
    hours, series = load_trace(Path(trace_path))
    _TRACE.update(series)
    longest = max(LENGTHS) + round(max(LENGTHS) * max(SLACKS))
    _RELEASES = release_slots(hours, every=every, history=48, tail=longest + FIXED_WINDOW_SLOTS)


def _task(task: dict) -> list[dict]:
    """One cell per forecast; the hindsight oracle is shared by all of them."""

    assert _RELEASES is not None
    actual = _TRACE[task["faktoren"]]
    shape = JobShape(task["L"], task["slack"], task["max_pauses"])
    energy = {**ENERGY_MODELS, **TRANSITION_SENSITIVITY}[task["energie"]]
    oracle = run_dp_policy(actual, _RELEASES, shape, energy, Perfect(actual), issue_at_release)
    rows = []
    for name in FORECASTS:
        started = time.perf_counter()
        forecast = make_forecast(name, actual, seed=task["seed"])
        outcomes = run_policies(actual, _RELEASES, shape, energy, forecast, oracle=oracle)
        row = {**task, "forecast": name}
        row.update(summarize(outcomes, _RELEASES, seed=task["seed"]))
        row["sekunden"] = round(time.perf_counter() - started, 2)
        rows.append(row)
    return rows


def grid(scope: str) -> list[dict]:
    tasks = []
    seed = 20261020
    if scope in ("haupt", "alles"):
        for factors, energy, length, slack in itertools.product(
            ("ipcc", "tranberg"), ENERGY_MODELS, LENGTHS, SLACKS
        ):
            tasks.append(
                dict(faktoren=factors, energie=energy, L=length, slack=slack,
                     max_pauses=MAX_PAUSES, seed=seed)
            )
    if scope in ("pausen", "alles"):
        for length, budget in itertools.product((12, 24), (1, 6)):
            tasks.append(
                dict(faktoren="ipcc", energie="knoten-gpu", L=length, slack=0.5,
                     max_pauses=budget, seed=seed)
            )
    if scope in ("uebergang", "alles"):
        for energy, length in itertools.product(TRANSITION_SENSITIVITY, (12, 24)):
            tasks.append(
                dict(faktoren="ipcc", energie=energy, L=length, slack=0.5,
                     max_pauses=MAX_PAUSES, seed=seed)
            )
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Trace replay of policies A-D and the oracles")
    parser.add_argument("--trace", type=Path, default=Path("research/data/ci_de_2018_2020_hourly.csv"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scope", choices=("haupt", "pausen", "uebergang", "alles"), default="alles")
    parser.add_argument("--release-every", type=int, default=3, help="hours between job releases")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    tasks = grid(args.scope)
    tasks.sort(key=lambda t: -(t["L"] * (1 + t["slack"])) ** 2)
    with ProcessPoolExecutor(
        args.workers, initializer=_init, initargs=(str(args.trace), args.release_every)
    ) as pool:
        rows = []
        for index, cells in enumerate(pool.map(_task, tasks), 1):
            rows.extend(cells)
            for row in cells:
                print(f"[{index}/{len(tasks)}] {row['faktoren']} {row['energie']} {row['forecast']} "
                      f"L={row['L']} slack={row['slack']} K={row['max_pauses']}: "
                      f"C {row['einsparung_C_pct']:.2f} % D {row['einsparung_D_pct']:.2f} % "
                      f"D-vorsichtig {row['einsparung_D-vorsichtig_pct']:.2f} % ({row['sekunden']} s)", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    _init(str(args.trace), args.release_every)
    meta = {
        "trace": str(args.trace),
        "release_every_h": args.release_every,
        "jobs_per_cell": int(len(_RELEASES)),
        "energy_models": {name: asdict(model) for name, model in ENERGY_MODELS.items()},
        "fixed_window_slots": FIXED_WINDOW_SLOTS,
    }
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
