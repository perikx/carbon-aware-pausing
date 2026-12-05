"""Evaluate the archived Electricity Maps snapshots for Germany.

The archive (``archiv.py``) keeps two Electricity Maps products per hourly
run: ``electricitymaps-forecast`` (the forecast issued in that hour) and
``electricitymaps-latest`` (the value for the running hour).  This module
reads both, checks every payload against the sha256 in the manifest and
reports

* how far a forecast with lead time ``h`` is from the later ``latest`` value
  of the same target hour,
* how much a forecast is revised between issues (needs no reference),
* how a start chosen by the forecast compares with an immediate start, and
* the time-weighted mean of the ``latest`` series over an interval.

The ``latest`` value is itself an estimate (``isEstimated``).  It is the
value a user sees in the running hour, not a measurement.  Every deviation
reported here is therefore a deviation from that estimate.

Standard library only, Python 3.9 or newer.

    python3 -m prognose_archiv.auswerten bericht --ziel ~/prognose-archiv
    python3 -m prognose_archiv.auswerten mittel --ziel ~/prognose-archiv \\
        --von 2026-11-10T16:03:00Z --bis 2026-11-10T22:05:00Z --kwh 3.109
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, median
from typing import Iterable, Optional

HOUR = dt.timedelta(hours=1)
LATEST = "electricitymaps-latest"
FORECAST = "electricitymaps-forecast"


def parse_time(text: str) -> dt.datetime:
    """Parse the UTC timestamps of the manifest and of Electricity Maps."""
    return dt.datetime.strptime(text[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=dt.timezone.utc)


def floor_hour(moment: dt.datetime) -> dt.datetime:
    return moment.replace(minute=0, second=0, microsecond=0)


@dataclass
class Archive:
    """Parsed Electricity Maps part of an archive.

    ``latest`` maps a target hour to the value fetched in that hour.
    ``issues`` maps the hour of retrieval to the forecast fetched in it, a
    mapping from target hour to value.
    """

    latest: dict[dt.datetime, float] = field(default_factory=dict)
    issues: dict[dt.datetime, dict[dt.datetime, float]] = field(default_factory=dict)
    records: Counter = field(default_factory=Counter)
    estimated: Counter = field(default_factory=Counter)
    late: int = 0
    bad_checksum: list[str] = field(default_factory=list)


def read_manifest(root: Path) -> list[dict]:
    records = []
    for path in sorted((root / "manifest").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def load(root: Path) -> Archive:
    """Read both Electricity Maps sources; payloads with a wrong checksum are left out."""
    archive = Archive()
    for record in read_manifest(root):
        source = record.get("source")
        if source not in (LATEST, FORECAST):
            continue
        archive.records[(source, record.get("status"))] += 1
        if record.get("status") != "ok":
            continue
        with gzip.open(root / record["file"], "rb") as handle:
            body = handle.read()
        if hashlib.sha256(body).hexdigest() != record["raw_payload_sha256"]:
            archive.bad_checksum.append(record["file"])
            continue
        payload = json.loads(body)
        retrieved = floor_hour(parse_time(record["retrieved_at"]))
        if source == LATEST:
            target = parse_time(payload["datetime"])
            if target != retrieved:
                archive.late += 1  # value belongs to another hour than the one it was fetched in
                continue
            archive.estimated[(payload.get("isEstimated"), payload.get("estimationMethod"))] += 1
            archive.latest[target] = float(payload["carbonIntensity"])
        else:
            archive.issues[retrieved] = {
                parse_time(point["datetime"]): float(point["carbonIntensity"])
                for point in payload["forecast"] if point.get("carbonIntensity") is not None
            }
    return archive


def _lead(issue: dt.datetime, target: dt.datetime) -> int:
    return int((target - issue).total_seconds() // 3600)


def errors_by_lead(archive: Archive) -> dict[int, list[tuple[float, float]]]:
    """Pairs (forecast, latest) per lead time in hours."""
    pairs: dict[int, list[tuple[float, float]]] = {}
    for issue, forecast in archive.issues.items():
        for target, value in forecast.items():
            if target in archive.latest:
                pairs.setdefault(_lead(issue, target), []).append((value, archive.latest[target]))
    return pairs


def error_stats(pairs: Iterable[tuple[float, float]]) -> dict:
    """Bias, MAE, RMSE (g/kWh), MAPE (%) and quantiles of the absolute error."""
    pairs = list(pairs)
    diff = [forecast - actual for forecast, actual in pairs]
    absolute = sorted(abs(value) for value in diff)
    return {
        "n": len(pairs),
        "bias": mean(diff),
        "mae": mean(absolute),
        "rmse": math.sqrt(mean(value * value for value in diff)),
        "mape": 100 * mean(abs(forecast - actual) / actual for forecast, actual in pairs),
        "median": median(absolute),
        "p90": absolute[int(0.9 * len(absolute))],
        "p95": absolute[int(0.95 * len(absolute))],
    }


def share_within(pairs: Iterable[tuple[float, float]], limit: float) -> float:
    """Share of the pairs whose absolute error is at most ``limit``."""
    pairs = list(pairs)
    return sum(abs(forecast - actual) <= limit for forecast, actual in pairs) / len(pairs)


def persistence_pairs(archive: Archive, hours: int) -> list[tuple[float, float]]:
    """Pairs (latest ``hours`` earlier, latest) as a naive forecast."""
    shift = dt.timedelta(hours=hours)
    return [(archive.latest[target - shift], actual)
            for target, actual in archive.latest.items() if target - shift in archive.latest]


def revisions(archive: Archive, lead: int) -> list[float]:
    """Forecast with lead ``lead`` minus the forecast for the same hour at lead 0."""
    result = []
    for issue, forecast in archive.issues.items():
        target = issue + lead * HOUR
        final = archive.issues.get(target, {})
        if target in forecast and target in final:
            result.append(forecast[target] - final[target])
    return result


def hourly_revisions(archive: Archive) -> list[float]:
    """Absolute change of all common target hours between two consecutive issues."""
    result = []
    for issue, forecast in archive.issues.items():
        following = archive.issues.get(issue + HOUR)
        if following is None:
            continue
        result.extend(abs(following[target] - value) for target, value in forecast.items() if target in following)
    return result


def _relative_errors(archive: Archive, first: int, last: int) -> dict[dt.datetime, dict[int, float]]:
    by_target: dict[dt.datetime, dict[int, float]] = {}
    for issue, forecast in archive.issues.items():
        for target, value in forecast.items():
            lead = _lead(issue, target)
            if first <= lead <= last and target in archive.latest:
                by_target.setdefault(target, {})[lead] = (value - archive.latest[target]) / archive.latest[target]
    return by_target


def target_hour_share(archive: Archive, first: int = 1, last: int = 23) -> float:
    """Share of the variance of the relative error that belongs to the target hour.

    One-way decomposition: variance between the means per target hour divided
    by the total variance, over all issues with a lead from ``first`` to
    ``last``.  A value near 1 means that successive issues repeat the same
    error for an hour; a value near 0 means that every issue errs anew.
    """
    groups = [list(errors.values()) for errors in _relative_errors(archive, first, last).values()]
    values = [value for group in groups for value in group]
    overall = mean(values)
    total = sum((value - overall) ** 2 for value in values)
    between = sum(len(group) * (mean(group) - overall) ** 2 for group in groups)
    return between / total


def _correlation(pairs: list[tuple[float, float]]) -> float:
    xs, ys = [a for a, _ in pairs], [b for _, b in pairs]
    mx, my = mean(xs), mean(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return sum((x - mx) * (y - my) for x, y in pairs) / (sx * sy)


def horizon_correlation(archive: Archive, lag: int, first: int = 1, last: int = 23) -> float:
    """Correlation of the relative errors at lead h and h + lag within one issue."""
    by_issue: dict[dt.datetime, dict[int, float]] = {}
    for target, errors in _relative_errors(archive, first, last + lag).items():
        for lead, value in errors.items():
            by_issue.setdefault(target - lead * HOUR, {})[lead] = value
    pairs = [(errors[lead], errors[lead + lag]) for errors in by_issue.values()
             for lead in range(first, last + 1) if lead in errors and lead + lag in errors]
    return _correlation(pairs)


def issue_correlation(archive: Archive, lag: int, first: int = 1, last: int = 23) -> float:
    """Correlation of the relative errors for one target hour at lead h and h + lag."""
    pairs = [(errors[lead], errors[lead + lag]) for errors in _relative_errors(archive, first, last + lag).values()
             for lead in range(first, last + 1) if lead in errors and lead + lag in errors]
    return _correlation(pairs)


def block_choice(archive: Archive, compute_h: int, window_h: int) -> dict:
    """Start a block of ``compute_h`` hours where the forecast is lowest.

    For every issue the start within ``window_h`` hours is chosen by the
    forecast of that issue and scored with the ``latest`` series.  Idle power
    while waiting is not counted.  The releases overlap, so the cases are not
    independent.
    """
    starts = range(window_h - compute_h + 1)
    gain, regret, level = [], [], []
    worse = immediate = 0
    for issue, forecast in sorted(archive.issues.items()):
        hours = [issue + index * HOUR for index in range(window_h)]
        if not all(hour in forecast and hour in archive.latest for hour in hours):
            continue

        def block(series: dict, start: int) -> float:
            return mean(series[hours[start + index]] for index in range(compute_h))

        chosen = min(starts, key=lambda start: block(forecast, start))
        best = min(block(archive.latest, start) for start in starts)
        now = block(archive.latest, 0)
        realized = block(archive.latest, chosen)
        gain.append(now - realized)
        regret.append(realized - best)
        level.append(now)
        worse += realized > now
        immediate += chosen == 0
    count = len(gain)
    return {
        "n": count, "gain": mean(gain), "level": mean(level), "regret": mean(regret),
        "worse": worse / count, "immediate": immediate / count,
    }


def interval_mean(series: dict[dt.datetime, float], start: dt.datetime, end: dt.datetime) -> float:
    """Time-weighted mean of an hourly series over [start, end)."""
    if end <= start:
        raise ValueError("end must be after start")
    total = 0.0
    hour = floor_hour(start)
    while hour < end:
        if hour not in series:
            raise KeyError(f"no value for {hour.isoformat()}")
        seconds = (min(end, hour + HOUR) - max(start, hour)).total_seconds()
        total += series[hour] * seconds
        hour += HOUR
    return total / (end - start).total_seconds()


def _gaps(hours: Iterable[dt.datetime]) -> list[dt.datetime]:
    ordered = sorted(hours)
    return [hour + HOUR for hour, following in zip(ordered, ordered[1:]) if following - hour != HOUR]


def _number(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def report(root: Path) -> str:
    """German Markdown summary of the Electricity Maps part of the archive."""
    archive = load(root)
    latest_hours = sorted(archive.latest)
    issue_hours = sorted(archive.issues)
    pairs = errors_by_lead(archive)
    lengths = Counter(len(forecast) for forecast in archive.issues.values())
    first_lead = Counter(_lead(issue, min(forecast)) for issue, forecast in archive.issues.items())
    lines = [
        "# Auswertung Electricity Maps im Prognosearchiv",
        "",
        "Referenz ist der Wert `latest` der Zielstunde, abgerufen in dieser Stunde. Er ist selbst ein",
        "Schätzwert und keine Messung. Alle Angaben in g/kWh, Zeiten in UTC.",
        "",
        "## Bestand",
        "",
        f"- Manifestzeilen je Quelle und Status: "
        + ", ".join(f"{source} {status}: {count}" for (source, status), count in sorted(archive.records.items())),
        f"- Prüfsumme falsch: {len(archive.bad_checksum)}",
        f"- `latest`: {len(latest_hours)} Stunden von {latest_hours[0]:%d.%m.%Y %H:%M} bis"
        f" {latest_hours[-1]:%d.%m.%Y %H:%M}, fehlende Stunden: "
        + (", ".join(f"{hour:%d.%m. %H:%M}" for hour in _gaps(latest_hours)) or "keine"),
        "- `latest` geschätzt (isEstimated, Methode): "
        + ", ".join(f"{flag}/{method}: {count}" for (flag, method), count in archive.estimated.items()),
        f"- `latest` für eine andere Stunde als die Abrufstunde: {archive.late}",
        f"- Werte `latest`: Mittel {_number(mean(archive.latest.values()))}, Minimum"
        f" {_number(min(archive.latest.values()), 0)}, Maximum {_number(max(archive.latest.values()), 0)}",
        f"- Prognosen: {len(issue_hours)} Ausgaben; Werte je Ausgabe: "
        + ", ".join(f"{length} ({count})" for length, count in sorted(lengths.items()))
        + "; erster Wert relativ zur Abrufstunde in Stunden: "
        + ", ".join(f"{lead} ({count})" for lead, count in sorted(first_lead.items())),
        "",
        "## Abweichung der Prognose von `latest` nach Vorlauf",
        "",
        "| Vorlauf in h | n | Bias | MAE | RMSE | MAPE in % | Median | P90 | P95 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def row(label: str, data: Iterable[tuple[float, float]]) -> str:
        stats = error_stats(data)
        return (f"| {label} | {stats['n']} | {_number(stats['bias'])} | {_number(stats['mae'])} |"
                f" {_number(stats['rmse'])} | {_number(stats['mape'])} | {_number(stats['median'], 0)} |"
                f" {_number(stats['p90'], 0)} | {_number(stats['p95'], 0)} |")

    for lead in (0, 1, 3, 6, 12, 18, 24):
        if lead in pairs:
            lines.append(row(str(lead), pairs[lead]))
    day = [pair for lead in range(24) for pair in pairs.get(lead, [])]
    for first, last in ((0, 5), (6, 11), (12, 23), (0, 23)):
        lines.append(row(f"{first} bis {last}", [pair for lead in range(first, last + 1) for pair in pairs.get(lead, [])]))
    lines += [
        row("Persistenz 24 h", persistence_pairs(archive, 24)),
        row("Persistenz 1 h", persistence_pairs(archive, 1)),
        "",
        f"- Median der relativen Abweichung, Vorlauf 0 bis 23: {_number(100 * median(abs(f - a) / a for f, a in day))} %",
        "- Anteil der Beträge bis zu einer Grenze, Vorlauf 0 bis 23: "
        + ", ".join(f"{_number(limit)} g/kWh: {_number(100 * share_within(day, limit))} %" for limit in (17, 30, 87.5)),
        "",
        "## Abweichung je Tag (Vorlauf 0)",
        "",
        "| Tag | n | Mittel latest | Mittel Prognose | MAE |",
        "|---|---|---|---|---|",
    ]
    days: dict[dt.date, list[tuple[float, float]]] = {}
    for hour in latest_hours:
        if hour in archive.issues.get(hour, {}):
            days.setdefault(hour.date(), []).append((archive.issues[hour][hour], archive.latest[hour]))
    for day, data in sorted(days.items()):
        lines.append(f"| {day:%d.%m.%Y} | {len(data)} | {_number(mean(actual for _, actual in data), 0)} |"
                     f" {_number(mean(forecast for forecast, _ in data), 0)} |"
                     f" {_number(mean(abs(forecast - actual) for forecast, actual in data))} |")
    lines += [
        "",
        "## Revisionen (ohne Referenz)",
        "",
        "Unterschied zwischen der Prognose mit Vorlauf h und der Prognose derselben Stunde mit Vorlauf 0.",
        "",
        "| Vorlauf in h | n | mittlerer Betrag | Median | P90 | mittlere Differenz |",
        "|---|---|---|---|---|---|",
    ]
    for lead in (1, 2, 3, 6, 9, 12, 18, 24):
        data = revisions(archive, lead)
        if data:
            absolute = sorted(abs(value) for value in data)
            lines.append(f"| {lead} | {len(data)} | {_number(mean(absolute))} | {_number(median(absolute))} |"
                         f" {_number(absolute[int(0.9 * len(absolute))], 0)} | {_number(mean(data))} |")
    hourly = hourly_revisions(archive)
    lines += [
        "",
        f"- Änderung von einer Ausgabe zur nächsten, alle gemeinsamen Zielstunden: mittlerer Betrag"
        f" {_number(mean(hourly))}, Median {_number(median(hourly))}, unverändert"
        f" {_number(100 * sum(value == 0 for value in hourly) / len(hourly))} %",
        f"- Anteil der Zielstunde an der Varianz des relativen Fehlers (Vorlauf 1 bis 23):"
        f" {_number(target_hour_share(archive), 2)}",
        "- Korrelation des relativen Fehlers für dieselbe Zielstunde bei Vorlauf h und h + k: "
        + ", ".join(f"k = {lag}: {_number(issue_correlation(archive, lag), 2)}" for lag in (1, 6, 12)),
        "- Korrelation des relativen Fehlers in derselben Ausgabe bei Vorlauf h und h + k: "
        + ", ".join(f"k = {lag}: {_number(horizon_correlation(archive, lag), 2)}" for lag in (1, 6, 12)),
        "",
        "## Start nach Prognose",
        "",
        "Ein Block wird dort gestartet, wo die Prognose der Ausgabe am niedrigsten ist, und mit `latest`",
        "bewertet. Leerlauf beim Warten ist nicht gerechnet. Die Fälle überlappen und sind nicht unabhängig.",
        "",
        "| Rechenzeit in h | Fenster in h | n | Mittel bei Sofortstart | Gewinn | Regret zum besten Start |"
        " schlechter als sofort in % | Sofortstart gewählt in % |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for compute_h, window_h in ((6, 9), (6, 12), (6, 18), (12, 18), (12, 24)):
        result = block_choice(archive, compute_h, window_h)
        lines.append(f"| {compute_h} | {window_h} | {result['n']} | {_number(result['level'])} |"
                     f" {_number(result['gain'])} | {_number(result['regret'])} |"
                     f" {_number(100 * result['worse'])} | {_number(100 * result['immediate'])} |")
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Auswertung der archivierten Werte von Electricity Maps")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("bericht", "Abweichungen, Revisionen und Start nach Prognose als Markdown"),
                       ("mittel", "zeitgewichtetes Mittel von latest über ein Intervall")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--ziel", type=Path, required=True, help="Archivordner")
    mittel = commands.choices["mittel"]
    mittel.add_argument("--von", required=True, help="Beginn in UTC, z. B. 2026-11-10T16:03:00Z")
    mittel.add_argument("--bis", required=True, help="Ende in UTC")
    mittel.add_argument("--kwh", type=float, help="Energie im Intervall; gibt zusätzlich Gramm aus")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.command == "bericht":
        print(report(args.ziel), end="")
        return 0
    value = interval_mean(load(args.ziel).latest, parse_time(args.von), parse_time(args.bis))
    text = f"{value:.1f} g/kWh"
    if args.kwh is not None:
        text += f", {value * args.kwh:.1f} g bei {args.kwh} kWh"
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
