"""Discrete analytical model for carbon-aware ML training schedules.

One slot is an arbitrary but fixed time interval.  Energy profiles contain the
energy consumed *during* each slot in kWh; carbon intensities are expressed in
gCO2e/kWh.  Their product is therefore operational emissions in gCO2e. The
objective is offline and has two explicit accounting modes that every policy
in one comparison must share:

* attributable (``idle_energy_kwh_per_slot=0``, the default): only the supplied
  work, checkpoint and restore profiles are charged;
* whole-node (``idle_energy_kwh_per_slot>0``): the supplied profiles are read as
  increments above node idle, and idle energy is charged for every slot from
  the job release up to its completion.  The initial wait before the first
  segment and every pause are therefore charged in exactly the same way.

PUE, Pod startup, scheduling, storage/control energy, and rework stay outside
the objective unless they are folded into the supplied profiles.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Sequence


class InfeasibleScheduleError(ValueError):
    """Raised when a job cannot finish inside its admissible time interval."""


def _finite_non_negative(values: Sequence[float], *, name: str) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if any(not isfinite(value) or value < 0.0 for value in result):
        raise ValueError(f"{name} must contain only finite, non-negative values")
    return result


def _finite_non_negative_scalar(value: float, *, name: str) -> float:
    result = float(value)
    if not isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result


@dataclass(frozen=True)
class Segment:
    """Work between two durable checkpoint boundaries."""

    name: str
    energy_kwh: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("segment name must not be empty")
        energy = _finite_non_negative(self.energy_kwh, name="segment energy")
        if not energy:
            raise ValueError("a segment must occupy at least one slot")
        object.__setattr__(self, "energy_kwh", energy)

    @property
    def duration_slots(self) -> int:
        return len(self.energy_kwh)


@dataclass(frozen=True)
class TrainingJob:
    """A released job with an absolute, exclusive completion deadline."""

    segments: tuple[Segment, ...]
    release_slot: int
    deadline_slot: int

    def __post_init__(self) -> None:
        segments = tuple(self.segments)
        if not segments:
            raise ValueError("a training job must contain at least one segment")
        if any(not isinstance(segment, Segment) for segment in segments):
            raise TypeError("segments must contain Segment instances")
        if self.release_slot < 0:
            raise ValueError("release_slot must be non-negative")
        if self.deadline_slot <= self.release_slot:
            raise ValueError("deadline_slot must be later than release_slot")
        object.__setattr__(self, "segments", segments)

    @property
    def work_duration_slots(self) -> int:
        return sum(segment.duration_slots for segment in self.segments)


@dataclass(frozen=True)
class CheckpointOverhead:
    """Energy profiles for a suspend transition at one checkpoint boundary.

    Checkpoint energy is placed immediately after the preceding segment;
    restore energy is placed immediately before the following segment.  Empty
    profiles represent the zero-overhead analytical special case.
    """

    checkpoint_energy_kwh: tuple[float, ...] = ()
    restore_energy_kwh: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "checkpoint_energy_kwh",
            _finite_non_negative(self.checkpoint_energy_kwh, name="checkpoint energy"),
        )
        object.__setattr__(
            self,
            "restore_energy_kwh",
            _finite_non_negative(self.restore_energy_kwh, name="restore energy"),
        )

    @property
    def duration_slots(self) -> int:
        return len(self.checkpoint_energy_kwh) + len(self.restore_energy_kwh)

    @property
    def energy_kwh(self) -> float:
        return sum(self.checkpoint_energy_kwh) + sum(self.restore_energy_kwh)


@dataclass(frozen=True)
class CarbonInterval:
    """A point forecast with a symmetric absolute error bound."""

    forecast_g_per_kwh: float
    error_bound_g_per_kwh: float

    def __post_init__(self) -> None:
        if (
            not isfinite(self.forecast_g_per_kwh)
            or self.forecast_g_per_kwh < 0.0
            or not isfinite(self.error_bound_g_per_kwh)
            or self.error_bound_g_per_kwh < 0.0
        ):
            raise ValueError("carbon forecasts and error bounds must be finite and non-negative")

    @property
    def lower_g_per_kwh(self) -> float:
        return max(0.0, self.forecast_g_per_kwh - self.error_bound_g_per_kwh)

    @property
    def upper_g_per_kwh(self) -> float:
        return self.forecast_g_per_kwh + self.error_bound_g_per_kwh


@dataclass(frozen=True)
class OverheadItem:
    """Checkpoint, restore, rework, or control energy at an uncertain intensity."""

    name: str
    energy_kwh: float
    carbon: CarbonInterval

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("overhead item name must not be empty")
        if not isfinite(self.energy_kwh) or self.energy_kwh < 0.0:
            raise ValueError("overhead energy must be finite and non-negative")
        if not isinstance(self.carbon, CarbonInterval):
            raise TypeError("overhead carbon must be a CarbonInterval")


@dataclass(frozen=True)
class RobustBreakEvenResult:
    """Worst-case lower bound for the benefit of one pause decision."""

    nominal_work_savings_g: float
    work_savings_lower_bound_g: float
    overhead_upper_bound_g: float
    net_benefit_lower_bound_g: float
    should_pause: bool
    margin_g: float = 0.0


@dataclass(frozen=True)
class Schedule:
    """Observable result of evaluating one feasible segment placement."""

    policy: str
    segment_starts: tuple[int, ...]
    completion_slot: int
    work_energy_kwh: float
    overhead_energy_kwh: float
    work_emissions_g: float
    overhead_emissions_g: float
    paused_boundaries: tuple[int, ...] = ()
    idle_energy_kwh: float = 0.0
    idle_emissions_g: float = 0.0

    @property
    def total_energy_kwh(self) -> float:
        return self.work_energy_kwh + self.overhead_energy_kwh + self.idle_energy_kwh

    @property
    def total_emissions_g(self) -> float:
        return self.work_emissions_g + self.overhead_emissions_g + self.idle_emissions_g


def robust_break_even_lower_bound(
    *,
    shifted_energy_kwh: Sequence[float],
    source_carbon: Sequence[CarbonInterval],
    destination_carbon: Sequence[CarbonInterval],
    overhead_items: Sequence[OverheadItem] = (),
    margin_g: float = 0.0,
) -> RobustBreakEvenResult:
    """Compute a conservative no-regret gate for shifting work.

    The lower bound assumes the source is at the bottom of its forecast
    interval, the destination is at the top of its interval, and every
    overhead item occurs at its upper carbon-intensity bound.  A pause is
    admitted only when this worst-case net benefit strictly exceeds
    ``margin_g`` (the sum of measurement, model and policy margins of the
    research report, section 8.6); the default 0 demands a strictly positive
    bound.  The guarantee is conditional on all intervals holding
    simultaneously, exact shifted-energy profiles, complete overhead
    accounting, and on the work actually running in the certified destination
    slots; ordinary pointwise prediction intervals do not automatically
    provide joint coverage.
    """

    margin = _finite_non_negative_scalar(margin_g, name="margin_g")
    energy = _finite_non_negative(shifted_energy_kwh, name="shifted work energy")
    sources = tuple(source_carbon)
    destinations = tuple(destination_carbon)
    items = tuple(overhead_items)
    if not energy:
        raise ValueError("at least one shifted work slot is required")
    if len(energy) != len(sources) or len(energy) != len(destinations):
        raise ValueError("energy, source, and destination profiles must have equal length")
    if any(not isinstance(interval, CarbonInterval) for interval in sources + destinations):
        raise TypeError("source and destination entries must be CarbonInterval instances")
    if any(not isinstance(item, OverheadItem) for item in items):
        raise TypeError("overhead_items must contain OverheadItem instances")

    nominal_work_savings = sum(
        slot_energy * (source.forecast_g_per_kwh - destination.forecast_g_per_kwh)
        for slot_energy, source, destination in zip(
            energy, sources, destinations, strict=True
        )
    )
    work_savings_lower_bound = sum(
        slot_energy * (source.lower_g_per_kwh - destination.upper_g_per_kwh)
        for slot_energy, source, destination in zip(
            energy, sources, destinations, strict=True
        )
    )
    overhead_upper_bound = sum(
        item.energy_kwh * item.carbon.upper_g_per_kwh for item in items
    )
    net_lower_bound = work_savings_lower_bound - overhead_upper_bound
    return RobustBreakEvenResult(
        nominal_work_savings_g=nominal_work_savings,
        work_savings_lower_bound_g=work_savings_lower_bound,
        overhead_upper_bound_g=overhead_upper_bound,
        net_benefit_lower_bound_g=net_lower_bound,
        should_pause=net_lower_bound > margin,
        margin_g=margin,
    )


def _validate_horizon(job: TrainingJob, carbon_g_per_kwh: Sequence[float]) -> tuple[float, ...]:
    carbon = _finite_non_negative(carbon_g_per_kwh, name="carbon intensity")
    if job.deadline_slot > len(carbon):
        raise ValueError("carbon trace must cover the absolute job deadline")
    return carbon


def _profile_emissions(
    energy_kwh: Sequence[float], carbon_g_per_kwh: Sequence[float], start_slot: int
) -> float:
    return sum(
        energy * carbon_g_per_kwh[start_slot + offset]
        for offset, energy in enumerate(energy_kwh)
    )


def _flatten_work_energy(job: TrainingJob) -> tuple[float, ...]:
    return tuple(energy for segment in job.segments for energy in segment.energy_kwh)


def _idle_emissions(
    job: TrainingJob,
    carbon_g_per_kwh: Sequence[float],
    completion_slot: int,
    idle_energy_kwh_per_slot: float,
) -> float:
    """Whole-node idle baseline over the reservation ``[release, completion)``.

    Profiles are increments above idle, so idle is charged in every slot of
    the reservation: initial wait, work, checkpoint, restore and pause slots
    alike.  The term depends only on the completion slot.
    """

    if idle_energy_kwh_per_slot == 0.0:
        return 0.0
    return idle_energy_kwh_per_slot * sum(
        carbon_g_per_kwh[job.release_slot : completion_slot]
    )


def _contiguous_starts(job: TrainingJob, start: int) -> tuple[int, ...]:
    starts: list[int] = []
    cursor = start
    for segment in job.segments:
        starts.append(cursor)
        cursor += segment.duration_slots
    return tuple(starts)


def lowest_fixed_window_mean_start(
    carbon_g_per_kwh: Sequence[float],
    *,
    window_slots: int,
    release_slot: int = 0,
    latest_start_slot: int | None = None,
) -> int:
    """Return the earliest start of the lowest unweighted fixed-size window.

    This deliberately models a generic carbon-window heuristic.  It knows
    neither the job duration nor the job's per-slot energy profile.
    """

    carbon = _finite_non_negative(carbon_g_per_kwh, name="carbon intensity")
    if window_slots <= 0:
        raise ValueError("window_slots must be positive")
    if release_slot < 0:
        raise ValueError("release_slot must be non-negative")
    horizon_latest = len(carbon) - window_slots
    latest = horizon_latest if latest_start_slot is None else latest_start_slot
    if latest < release_slot or latest > horizon_latest:
        raise ValueError("no complete fixed window exists in the requested range")

    return min(
        range(release_slot, latest + 1),
        key=lambda start: (sum(carbon[start : start + window_slots]), start),
    )


def schedule_fixed_window_start_only(
    job: TrainingJob,
    carbon_g_per_kwh: Sequence[float],
    *,
    window_slots: int,
    idle_energy_kwh_per_slot: float = 0.0,
) -> Schedule:
    """Model a fixed-window abstraction of the paper's start heuristic.

    The score is the unweighted mean of a fixed carbon window and is independent
    of job duration and energy shape. The supplied series may be a forecast or
    realized trace; this offline helper does not reproduce Piontek et al.'s WMA,
    CPU threshold, or 24-hour controller mechanics. The job must finish by its
    absolute deadline; the fixed scoring window only needs to fit in the
    supplied forecast horizon and may extend beyond that job deadline.  The
    heuristic ignores idle power when it chooses the start; the returned
    schedule is accounted in the requested mode like every other policy.
    """

    carbon = _validate_horizon(job, carbon_g_per_kwh)
    latest_start = min(
        job.deadline_slot - job.work_duration_slots,
        len(carbon) - window_slots,
    )
    if latest_start < job.release_slot:
        raise InfeasibleScheduleError(
            "no start has both a complete fixed scoring window and a job completion by the deadline"
        )
    start = lowest_fixed_window_mean_start(
        carbon,
        window_slots=window_slots,
        release_slot=job.release_slot,
        latest_start_slot=latest_start,
    )
    return evaluate_schedule(
        job,
        carbon,
        _contiguous_starts(job, start),
        policy="fixed-window-start-only",
        idle_energy_kwh_per_slot=idle_energy_kwh_per_slot,
    )


def schedule_start_only(
    job: TrainingJob,
    carbon_g_per_kwh: Sequence[float],
    *,
    idle_energy_kwh_per_slot: float = 0.0,
) -> Schedule:
    """Delay once, then execute the full job contiguously.

    Candidate starts are ranked by the cross-correlation of the complete job
    energy profile and the carbon-intensity trace, plus the idle baseline of
    the reservation in whole-node mode.  This is job-specific; an unweighted
    fixed-window mean is only an equivalent score for a constant profile whose
    duration equals that window and without idle accounting.
    """

    carbon = _validate_horizon(job, carbon_g_per_kwh)
    idle = _finite_non_negative_scalar(
        idle_energy_kwh_per_slot, name="idle_energy_kwh_per_slot"
    )
    energy = _flatten_work_energy(job)
    latest_start = job.deadline_slot - len(energy)
    if latest_start < job.release_slot:
        raise InfeasibleScheduleError("job cannot finish before its absolute deadline")

    start = min(
        range(job.release_slot, latest_start + 1),
        key=lambda candidate: (
            _profile_emissions(energy, carbon, candidate)
            + _idle_emissions(job, carbon, candidate + len(energy), idle),
            candidate,
        ),
    )
    return evaluate_schedule(
        job,
        carbon,
        _contiguous_starts(job, start),
        policy="start-only",
        idle_energy_kwh_per_slot=idle,
    )


def _transition_emissions(
    previous_end: int,
    next_start: int,
    carbon_g_per_kwh: Sequence[float],
    overhead: CheckpointOverhead,
) -> float:
    if next_start == previous_end:
        return 0.0
    earliest_after_suspend = previous_end + overhead.duration_slots
    if next_start <= previous_end or next_start < earliest_after_suspend:
        raise InfeasibleScheduleError(
            "a paused transition must leave room for checkpoint and restore"
        )

    checkpoint_emissions = _profile_emissions(
        overhead.checkpoint_energy_kwh, carbon_g_per_kwh, previous_end
    )
    restore_start = next_start - len(overhead.restore_energy_kwh)
    restore_emissions = _profile_emissions(
        overhead.restore_energy_kwh, carbon_g_per_kwh, restore_start
    )
    return checkpoint_emissions + restore_emissions


def evaluate_schedule(
    job: TrainingJob,
    carbon_g_per_kwh: Sequence[float],
    segment_starts: Sequence[int],
    overhead: CheckpointOverhead = CheckpointOverhead(),
    *,
    policy: str = "explicit",
    idle_energy_kwh_per_slot: float = 0.0,
) -> Schedule:
    """Validate and account for an explicit placement of all job segments.

    ``idle_energy_kwh_per_slot`` selects the accounting mode (see the module
    docstring); it must be the same for every policy in one comparison.
    """

    carbon = _validate_horizon(job, carbon_g_per_kwh)
    idle = _finite_non_negative_scalar(
        idle_energy_kwh_per_slot, name="idle_energy_kwh_per_slot"
    )
    starts = tuple(segment_starts)
    if len(starts) != len(job.segments):
        raise ValueError("one start slot is required for every segment")
    if any(not isinstance(start, int) for start in starts):
        raise TypeError("segment start slots must be integers")
    if starts[0] < job.release_slot:
        raise InfeasibleScheduleError("the first segment starts before job release")

    work_emissions = 0.0
    overhead_emissions = 0.0
    paused_boundaries: list[int] = []
    previous_end: int | None = None
    for index, (segment, start) in enumerate(zip(job.segments, starts, strict=True)):
        end = start + segment.duration_slots
        if start < 0 or end > job.deadline_slot:
            raise InfeasibleScheduleError("a segment lies outside the job time interval")
        if previous_end is not None:
            transition_emissions = _transition_emissions(
                previous_end, start, carbon, overhead
            )
            overhead_emissions += transition_emissions
            if start > previous_end:
                paused_boundaries.append(index - 1)
        work_emissions += _profile_emissions(segment.energy_kwh, carbon, start)
        previous_end = end

    assert previous_end is not None
    return Schedule(
        policy=policy,
        segment_starts=starts,
        completion_slot=previous_end,
        work_energy_kwh=sum(sum(segment.energy_kwh) for segment in job.segments),
        overhead_energy_kwh=len(paused_boundaries) * overhead.energy_kwh,
        work_emissions_g=work_emissions,
        overhead_emissions_g=overhead_emissions,
        paused_boundaries=tuple(paused_boundaries),
        idle_energy_kwh=idle * (previous_end - job.release_slot),
        idle_emissions_g=_idle_emissions(job, carbon, previous_end, idle),
    )


def schedule_checkpoint_aware(
    job: TrainingJob,
    carbon_g_per_kwh: Sequence[float],
    overhead: CheckpointOverhead = CheckpointOverhead(),
    *,
    max_pauses: int | None = None,
    min_run_slots: int = 0,
    idle_energy_kwh_per_slot: float = 0.0,
) -> Schedule:
    """Find an offline minimum using checkpoint boundaries.

    The dynamic program may delay the first segment and may insert pauses only
    between segments.  A pause consumes the supplied checkpoint and restore
    profiles.  Completion is constrained by the job's absolute deadline.

    The DP state is ``(segment i, its start slot, pauses used k, run length
    rho)``, where ``rho`` is the contiguous work since the first start or the
    last resume, capped at ``min_run_slots``.  ``max_pauses`` (``None`` means
    unlimited) bounds ``k``; a pause after segment ``i`` is admissible only if
    ``rho >= min_run_slots``.  A state without ``k`` cannot enforce a pause
    budget, because a cheaper prefix with more pauses would dominate a prefix
    that still has budget left.  The run after the final resume is not
    constrained because the job completes.  In whole-node mode the idle
    baseline depends only on the completion slot and is added at the end.
    """

    carbon = _validate_horizon(job, carbon_g_per_kwh)
    idle = _finite_non_negative_scalar(
        idle_energy_kwh_per_slot, name="idle_energy_kwh_per_slot"
    )
    if max_pauses is not None and (not isinstance(max_pauses, int) or max_pauses < 0):
        raise ValueError("max_pauses must be None or a non-negative integer")
    if not isinstance(min_run_slots, int) or min_run_slots < 0:
        raise ValueError("min_run_slots must be a non-negative integer")
    if job.work_duration_slots > job.deadline_slot - job.release_slot:
        raise InfeasibleScheduleError("job cannot finish before its absolute deadline")

    pause_budget = len(job.segments) - 1 if max_pauses is None else max_pauses
    first = job.segments[0]
    remaining_after_first = job.work_duration_slots - first.duration_slots
    latest_first_start = job.deadline_slot - first.duration_slots - remaining_after_first
    # key: (start of the current segment, pauses used, capped run length)
    State = tuple[int, int, int]
    states: dict[State, tuple[float, tuple[int, ...]]] = {}
    first_run = min(min_run_slots, first.duration_slots)
    for start in range(job.release_slot, latest_first_start + 1):
        states[(start, 0, first_run)] = (
            _profile_emissions(first.energy_kwh, carbon, start),
            (start,),
        )

    for segment_index in range(1, len(job.segments)):
        previous_segment = job.segments[segment_index - 1]
        segment = job.segments[segment_index]
        remaining_work = sum(
            later.duration_slots for later in job.segments[segment_index + 1 :]
        )
        latest_start = job.deadline_slot - segment.duration_slots - remaining_work
        next_states: dict[State, tuple[float, tuple[int, ...]]] = {}

        def relax(key: State, candidate: tuple[float, tuple[int, ...]]) -> None:
            current = next_states.get(key)
            if current is None or candidate < current:
                next_states[key] = candidate

        for (previous_start, pauses, run), (cost, path) in states.items():
            previous_end = previous_start + previous_segment.duration_slots
            work = segment.energy_kwh
            if previous_end <= latest_start:
                relax(
                    (previous_end, pauses, min(min_run_slots, run + segment.duration_slots)),
                    (
                        cost + _profile_emissions(work, carbon, previous_end),
                        path + (previous_end,),
                    ),
                )
            if pauses >= pause_budget or run < min_run_slots:
                continue
            first_paused_start = max(previous_end + 1, previous_end + overhead.duration_slots)
            for start in range(first_paused_start, latest_start + 1):
                transition_cost = _transition_emissions(
                    previous_end, start, carbon, overhead
                )
                relax(
                    (start, pauses + 1, min(min_run_slots, segment.duration_slots)),
                    (
                        cost + transition_cost + _profile_emissions(work, carbon, start),
                        path + (start,),
                    ),
                )

        if not next_states:
            raise InfeasibleScheduleError("no checkpoint-aware schedule meets the deadline")
        states = next_states

    last_duration = job.segments[-1].duration_slots
    _, best_path = min(
        (
            cost + _idle_emissions(job, carbon, path[-1] + last_duration, idle),
            path,
        )
        for cost, path in states.values()
    )
    return evaluate_schedule(
        job,
        carbon,
        best_path,
        overhead,
        policy="checkpoint-aware-offline",
        idle_energy_kwh_per_slot=idle,
    )


def schedule_immediate(
    job: TrainingJob,
    carbon_g_per_kwh: Sequence[float],
    *,
    idle_energy_kwh_per_slot: float = 0.0,
) -> Schedule:
    """Run every segment contiguously as soon as the job is released."""

    carbon = _validate_horizon(job, carbon_g_per_kwh)
    if job.release_slot + job.work_duration_slots > job.deadline_slot:
        raise InfeasibleScheduleError("immediate execution misses the absolute deadline")
    return evaluate_schedule(
        job,
        carbon,
        _contiguous_starts(job, job.release_slot),
        policy="immediate",
        idle_energy_kwh_per_slot=idle_energy_kwh_per_slot,
    )
