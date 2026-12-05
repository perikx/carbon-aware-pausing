"""D-vorsichtig for one pause, using as-of Electricity Maps archive snapshots.

The scalar recurrence mirrors replay.trace_replay._values_after with K=1.
The pessimistic scenario is the replay's heuristic, not a worst-case bound.
"""
from __future__ import annotations
from bisect import bisect_right
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import zlib


@dataclass(frozen=True)
class Policy:
    archive: str
    slot_seconds: float
    step_seconds: float
    work_kwh: float
    idle_kwh: float
    transition_kwh: float
    transition_seconds: float
    uncertainty_g_per_kwh: float
    max_age_seconds: float = 7200
    # False: the start is a contiguous start-only plan and a pause is only considered while
    # running (D-vorsichtig). True: the start already minimises over plans with one later pause.
    joint_start: bool = False

    def __post_init__(self):
        if type(self.joint_start) is not bool:
            raise ValueError("invalid carbon policy: joint_start")
        for name, value in asdict(self).items():
            if name not in ("archive", "joint_start") and (type(value) not in (int, float)
                                      or not math.isfinite(value) or value < 0):
                raise ValueError("invalid carbon policy: " + name)
        if (not isinstance(self.archive, str) or not self.archive
                or not 60 <= self.slot_seconds <= 3600 or self.step_seconds <= 0
                or self.work_kwh <= 0 or not 0 < self.max_age_seconds <= 86400):
            raise ValueError("invalid carbon policy calibration/archive")


def _timestamp(value: str) -> float:
    if not isinstance(value, str):
        raise ValueError("forecast timestamp must be a string")
    moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if moment.tzinfo is None:
        raise ValueError("forecast timestamp must include timezone")
    return moment.timestamp()


def _manifest(policy: Policy, root: Path, now: float) -> tuple[list, int]:
    """Fresh successful forecast records, newest first, and the number of unreadable lines.

    An interrupted append can leave a broken line; it must not hide the rest of the month.
    """
    months = {datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m")
              for t in (now, now - policy.max_age_seconds)}
    candidates, skipped = [], 0
    for month in sorted(months):
        manifest = root / "manifest" / (month + ".jsonl")
        if not manifest.exists():
            continue
        for line in manifest.read_text().splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("manifest record is not an object")
                if record.get("source") != "electricitymaps-forecast" or record.get("status") != "ok":
                    continue
                retrieved = _timestamp(record["retrieved_at"])
            except (ValueError, KeyError, TypeError):
                skipped += 1
                continue
            if 0 <= now - retrieved <= policy.max_age_seconds:
                candidates.append((retrieved, record))
    return sorted(candidates, key=lambda item: item[0], reverse=True), skipped


def _snapshot(policy: Policy, root: Path, retrieved: float, record: dict,
              now: float, count: int) -> tuple[list[float], dict]:
    if (record["region"], record["signal_kind"], record["unit"]) != ("DE", "co2-forecast", "g/kWh"):
        raise ValueError("forecast archive signal/region/unit mismatch")
    path = (root / record["file"]).resolve()
    path.relative_to(root)
    raw = gzip.decompress(path.read_bytes())
    if hashlib.sha256(raw).hexdigest() != record["raw_payload_sha256"]:
        raise ValueError("forecast checksum mismatch")
    payload = json.loads(raw)
    issued = _timestamp(payload["updatedAt"])
    # The archiver writes retrieved_at in whole seconds, Electricity Maps updatedAt in
    # milliseconds and often the same second as the request: allow that truncation.
    if (payload["zone"] != "DE" or not -1 < retrieved - issued <= policy.max_age_seconds
            or now - issued > policy.max_age_seconds):
        raise ValueError("forecast zone/issuance is invalid or stale")
    interval = {"hourly": 3600, "15_minutes": 900, "5_minutes": 300}[
        payload.get("temporalGranularity", "hourly")]
    times, values = [], []
    for point in payload["forecast"]:
        times.append(_timestamp(point["datetime"]))
        value = point["carbonIntensity"]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("invalid forecast intensity")
        values.append(value)
    if not times or any(b - a != interval for a, b in zip(times, times[1:])):
        raise ValueError("forecast has gaps, duplicates or unordered timestamps")
    # The forecast may begin at the next interval boundary. A lead of less than one
    # interval is held at the first forecast value and kept in the provenance.
    lead = max(0.0, times[0] - now)
    if lead >= interval or now + count * policy.slot_seconds > times[-1] + interval:
        raise ValueError("forecast does not cover the planning horizon")
    # Integrate slots crossing an hourly forecast boundary, rather than sampling it.
    slots = []
    for slot in range(count):
        start, end = now + slot * policy.slot_seconds, now + (slot + 1) * policy.slot_seconds
        total = 0.0
        while start < end:
            index = max(0, bisect_right(times, start) - 1)
            stop = min(end, times[index] + interval if start >= times[0] else times[0])
            total += (stop - start) * values[index]
            start = stop
        slots.append(total / policy.slot_seconds)
    return slots, {"file": record["file"], "sha256": record["raw_payload_sha256"],
                   "retrieved_at": retrieved, "provider_updated_at": issued,
                   "leading_gap_seconds": lead}


def forecast(policy: Policy, now: float, count: int) -> tuple[list[float], dict]:
    """Use the newest successful, hash-verified snapshot available at decision time.

    An invalid newest snapshot falls back to older ones within the freshness limit.
    """
    root = Path(policy.archive).resolve()
    candidates, skipped = _manifest(policy, root, now)
    if not candidates:
        raise ValueError("no fresh Electricity Maps forecast available as of decision")
    errors = []
    for retrieved, record in candidates:
        try:
            values, provenance = _snapshot(policy, root, retrieved, record, now, count)
        except (OSError, ValueError, KeyError, TypeError, EOFError, OverflowError, zlib.error) as exc:
            errors.append(f"{record.get('file')}: {exc}")
            continue
        return values, {**provenance, "rejected_snapshots": errors, "skipped_manifest_lines": skipped}
    raise ValueError("; ".join(errors))


def min_pause_slots(policy: Policy) -> int:
    """Shortest pause whose fixed resume time still leaves the transition reserve."""
    return math.floor(policy.transition_seconds / policy.slot_seconds) + 1


def _costs(values: list[float], length: int, policy: Policy, *,
           paused_at: int = 0) -> tuple[list, list]:
    """Cost-to-go for running with one pause left (at position 0), and paused with none
    left (at position paused_at). A pause idles for at least min_pause_slots slots."""
    least = min_pause_slots(policy)
    work, idle, overhead = policy.work_kwh + policy.idle_kwh, policy.idle_kwh, policy.transition_kwh
    end = [0.0] + [math.inf] * length
    run, used = end.copy(), end.copy()
    later = [end]  # paused cost-to-go at positions i + 1, i + 2, ..., i + least
    prefix = [0.0]
    for carbon in values:
        prefix.append(prefix[-1] + carbon)
    kept = end if paused_at == len(values) else [0.0] + [math.inf] * length
    for i in range(len(values) - 1, -1, -1):
        carbon = values[i]
        forced = later[least - 1] if least <= len(later) else None
        rest = idle * (prefix[min(i + least, len(values))] - prefix[i + 1])
        paused = [0.0] + [min(idle * carbon + later[0][r], work * carbon + used[r - 1])
                          for r in range(1, length + 1)]
        run = [0.0] + [min(work * carbon + run[r - 1],
                           (idle + overhead) * carbon + rest + forced[r] if forced else math.inf)
                       for r in range(1, length + 1)]
        used = [0.0] + [work * carbon + used[r - 1] for r in range(1, length + 1)]
        later = [paused] + later[:least - 1]
        if i == paused_at:
            kept = paused
    return run, kept


def decide(values: list[float], remaining: int, policy: Policy, *, starting: bool = False) -> dict:
    """Return a fixed start/resume offset. Ties prefer work and the earliest start."""
    if not 1 <= remaining <= len(values):
        return {"action": "run", "reason": "insufficient_deadline_slack"}
    work, idle = policy.work_kwh + policy.idle_kwh, policy.idle_kwh
    least = min_pause_slots(policy)
    offsets = range(0 if starting else least, len(values) - remaining + 1)
    placements = [(idle * sum(values[:s]) + work * sum(values[s:s + remaining]), s) for s in offsets]
    if starting:
        cost, offset = min(placements)
        result = {"action": "wait" if offset else "run", "offset": offset, "reason": "start_only"}
        if policy.joint_start:
            # Wait s slots, then run with one pause still available. A later pause is not fixed
            # here: the hourly check decides it again on the forecast of that moment.
            joint, start = min((idle * sum(values[:s]) + _costs(values[s:], remaining, policy)[0][remaining], s)
                               for s in offsets)
            result.update(start_only_g=cost, start_only_offset=offset, joint_g=joint)
            if joint < cost:
                result.update(action="wait" if start else "run", offset=start, reason="start_with_pause_plan")
        return result
    if not placements:
        return {"action": "run", "reason": "no_pause_slot"}
    # Pausing now idles this slot and least - 1 further slots before the earliest resume.
    run, paused = _costs(values[1:], remaining, policy, paused_at=least - 1)
    keep = work * values[0] + run[remaining - 1]
    pause = (idle + policy.transition_kwh) * values[0] + idle * sum(values[1:least]) + paused[remaining]
    result = {"action": "run", "reason": "nominal_continue", "continue_g": keep, "pause_g": pause}
    if keep <= pause:
        return result
    band = policy.uncertainty_g_per_kwh
    later = [c + band for c in values[1:]]
    run, paused = _costs(later, remaining, policy, paused_at=least - 1)
    low, high = max(0.0, values[0] - band), values[0] + band
    keep = work * low + run[remaining - 1]
    pause = (idle * low + policy.transition_kwh * high + idle * sum(later[:least - 1])
             + paused[remaining])
    result.update(gate_continue_g=keep, gate_pause_g=pause, reason="pessimistic_gate")
    if pause < keep:
        result.update(action="pause", offset=min(placements)[1], reason="D-vorsichtig")
    return result


def feasible_resume(policy: Policy, *, now: float, resume_at: float, deadline: float,
                    remaining_steps: int) -> bool:
    """A confirmed checkpoint may only be accepted if resume and finish still fit."""
    return (now + policy.transition_seconds < resume_at
            and resume_at + remaining_steps * policy.step_seconds + policy.transition_seconds <= deadline)


def plan(policy: Policy, *, now: float, deadline: float, remaining_steps: int,
         starting: bool = False) -> dict:
    count = math.floor((deadline - now - policy.transition_seconds) / policy.slot_seconds)
    remaining = math.ceil(remaining_steps * policy.step_seconds / policy.slot_seconds)
    if count < remaining or remaining < 1:
        return {"at": now, "action": "run", "reason": "insufficient_deadline_slack"}
    try:
        values, provenance = forecast(policy, now, count)
    except (OSError, ValueError, KeyError, TypeError, EOFError, OverflowError, zlib.error) as exc:
        return {"at": now, "action": "run", "reason": "forecast_unavailable", "detail": str(exc)}
    decision = decide(values, remaining, policy, starting=starting)
    return {**decision, "at": now, "remaining_slots": remaining, "forecast": provenance,
            "values": values, "resume_at": now + decision.get("offset", 0) * policy.slot_seconds}
