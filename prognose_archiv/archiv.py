"""Hourly archive of CO2 and generation forecasts for Germany.

Providers only serve their current forecast and overwrite it, so the forecast
errors the thesis needs (FORSCHUNGSBERICHT.md §12.3, RQ4) exist only if the
snapshots are kept.  Every run fetches each configured source once and stores
the response body unchanged (gzip) plus one JSON line of provenance:
provider, endpoint (token removed), region, signal kind, unit,
``retrieved_at``, HTTP status, sha256 of the raw body and the archiver
version.  ``retrieved_at`` is a safe ``available_at``: the forecast was
available at the latest when it was fetched.  ``issued_at`` and the validity
period are parsed later from the stored bodies.

Standard library only, Python 3.9 or newer, Linux or Windows.

    python3 -m prognose_archiv.archiv holen --ziel ~/prognose-archiv
    python3 -m prognose_archiv.archiv pruefen --ziel ~/prognose-archiv
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

VERSION = "1"
USER_AGENT = "prognose-archiv/" + VERSION
TIMEOUT_S = 60
RETRY_PAUSE_S = 10
SECRET_PARAMS = ("securityToken", "token", "auth-token", "api_key", "apikey")


@dataclass(frozen=True)
class Request:
    url: str
    headers: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Source:
    """One forecast endpoint.

    ``build(now, env)`` returns the request for a run at ``now`` (UTC);
    ``needs`` names the configuration key the source cannot run without.
    """

    name: str
    provider: str
    region: str
    signal_kind: str
    unit: str
    extension: str
    build: Callable[[dt.datetime, dict], Request]
    needs: Optional[str] = None
    # calls of one group are spaced by ``spacing_s`` (provider rate limits)
    group: Optional[str] = None
    spacing_s: float = 0.0


# ---------------------------------------------------------------------------
# sources

ENTSOE_URL = "https://web-api.tp.entsoe.eu/api"
ENTSOE_DE_LU = "10Y1001A1001A82H"  # bidding zone DE-LU


def _entsoe_period(now: dt.datetime) -> dict:
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    end = start + dt.timedelta(days=3)
    return {"periodStart": start.strftime("%Y%m%d%H00"), "periodEnd": end.strftime("%Y%m%d%H00")}


def _entsoe(document: str, process: str, domain_key: str) -> Callable[[dt.datetime, dict], Request]:
    def build(now: dt.datetime, env: dict) -> Request:
        params = {"securityToken": env["ENTSOE_TOKEN"], "documentType": document,
                  "processType": process, domain_key: ENTSOE_DE_LU, **_entsoe_period(now)}
        return Request(ENTSOE_URL + "?" + urllib.parse.urlencode(params))

    return build


ENERGY_CHARTS_URL = "https://api.energy-charts.info/v2/"
ENERGY_CHARTS_SPACING_S = 31  # documented default limit: 2 requests per minute and endpoint


def _energy_charts(endpoint: str, **params: str) -> Callable[[dt.datetime, dict], Request]:
    def build(now: dt.datetime, env: dict) -> Request:
        return Request(ENERGY_CHARTS_URL + endpoint + "?" + urllib.parse.urlencode({"country": "de", **params}))

    return build


def _corrently(now: dt.datetime, env: dict) -> Request:
    return Request("https://api.corrently.io/v2.0/gsi/prediction?" + urllib.parse.urlencode({"zip": env["PLZ"]}))


def _electricity_maps(kind: str) -> Callable[[dt.datetime, dict], Request]:
    def build(now: dt.datetime, env: dict) -> Request:
        return Request(f"https://api.electricitymaps.com/v4/carbon-intensity/{kind}?zone=DE",
                       {"auth-token": env["ELECTRICITYMAPS_TOKEN"]})

    return build


SOURCES: list[Source] = [
    # Energy-Charts (Fraunhofer ISE), no key, CC BY 4.0: generation and load forecasts
    *(
        Source(f"energycharts-{kind}-{forecast}", "Energy-Charts", "DE", signal, "MW", "json",
               _energy_charts("public_power_forecast", production_type=kind, forecast_type=forecast),
               group="energycharts-public_power_forecast", spacing_s=ENERGY_CHARTS_SPACING_S)
        for kind, forecast, signal in (
            ("solar", "current", "generation-forecast"),
            ("wind_onshore", "current", "generation-forecast"),
            ("wind_offshore", "current", "generation-forecast"),
            ("load", "day-ahead", "load-forecast"),  # load supports only day-ahead
        )
    ),
    Source("energycharts-ren_share", "Energy-Charts", "DE", "renewable-share-forecast", "%", "json",
           _energy_charts("ren_share_forecast")),
    Source("energycharts-signal", "Energy-Charts", "DE", "renewable-signal", "1", "json",
           _energy_charts("signal")),
    # Corrently GruenstromIndex: regional CO2 forecast in g/kWh, no key
    Source("corrently-gsi", "Corrently", "PLZ", "co2-forecast", "g/kWh", "json", _corrently, needs="PLZ"),
    # ENTSO-E Transparency, free token: inputs for a production-mix proxy forecast
    Source("entsoe-wind-solar-dayahead", "ENTSO-E", "DE-LU", "generation-forecast", "MW", "xml",
           _entsoe("A69", "A01", "in_Domain"), needs="ENTSOE_TOKEN"),
    Source("entsoe-wind-solar-intraday", "ENTSO-E", "DE-LU", "generation-forecast", "MW", "xml",
           _entsoe("A69", "A40", "in_Domain"), needs="ENTSOE_TOKEN"),
    Source("entsoe-load-dayahead", "ENTSO-E", "DE-LU", "load-forecast", "MW", "xml",
           _entsoe("A65", "A01", "outBiddingZone_Domain"), needs="ENTSOE_TOKEN"),
    Source("entsoe-generation-dayahead", "ENTSO-E", "DE-LU", "generation-forecast", "MW", "xml",
           _entsoe("A71", "A01", "in_Domain"), needs="ENTSOE_TOKEN"),
    # Electricity Maps, key needed; whether the free tier serves the forecast is unknown
    Source("electricitymaps-latest", "Electricity Maps", "DE", "co2-latest", "g/kWh", "json",
           _electricity_maps("latest"), needs="ELECTRICITYMAPS_TOKEN"),
    Source("electricitymaps-forecast", "Electricity Maps", "DE", "co2-forecast", "g/kWh", "json",
           _electricity_maps("forecast"), needs="ELECTRICITYMAPS_TOKEN"),
]


# ---------------------------------------------------------------------------
# fetching and storing


def redact(url: str) -> str:
    """URL without secret query values."""

    parts = urllib.parse.urlsplit(url)
    query = [(k, "***" if k in SECRET_PARAMS else v) for k, v in urllib.parse.parse_qsl(parts.query, keep_blank_values=True)]
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query, safe="*")))


Fetcher = Callable[[Request], "tuple[int, bytes]"]


def http_fetch(request: Request) -> tuple[int, bytes]:
    """GET with one retry on network errors and 5xx answers."""

    headers = {"User-Agent": USER_AGENT, **request.headers}
    for attempt in (1, 2):
        try:
            with urllib.request.urlopen(urllib.request.Request(request.url, headers=headers), timeout=TIMEOUT_S) as answer:
                return answer.status, answer.read()
        except urllib.error.HTTPError as error:
            body = error.read() if error.fp else b""
            if error.code < 500 or attempt == 2:
                return error.code, body
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
        time.sleep(RETRY_PAUSE_S)
    raise AssertionError("unreachable")


def snapshot_path(root: Path, now: dt.datetime, source: Source) -> Path:
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    return root / now.strftime("%Y") / now.strftime("%m") / now.strftime("%d") / f"{stamp}_{source.name}.{source.extension}.gz"


def manifest_path(root: Path, now: dt.datetime) -> Path:
    return root / "manifest" / (now.strftime("%Y-%m") + ".jsonl")


def fetch_one(root: Path, source: Source, now: dt.datetime, env: dict, fetch: Fetcher) -> dict:
    record = {
        "source": source.name, "provider": source.provider, "region": source.region,
        "signal_kind": source.signal_kind, "unit": source.unit,
        "archiver_version": VERSION,
    }
    if source.needs and not env.get(source.needs):
        record.update(retrieved_at=_iso(now), status="skipped", error=f"{source.needs} not set")
        return record
    request = source.build(now, env)
    record["endpoint"] = redact(request.url)
    if source.region == "PLZ":
        record["region"] = "DE-PLZ-" + env["PLZ"]
    started = dt.datetime.now(dt.timezone.utc)
    try:
        status, body = fetch(request)
    except Exception as error:  # noqa: BLE001 - one broken source must not stop the others
        record.update(retrieved_at=_iso(started), status="error", error=f"{type(error).__name__}: {error}")
        return record
    retrieved = dt.datetime.now(dt.timezone.utc)
    path = snapshot_path(root, now, source)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as handle:
        handle.write(body)
    record.update(
        retrieved_at=_iso(retrieved), request_started_at=_iso(started), http_status=status,
        status="ok" if 200 <= status < 300 else "http-error", bytes=len(body),
        raw_payload_sha256=hashlib.sha256(body).hexdigest(), file=path.relative_to(root).as_posix(),
    )
    return record


def run(
    root: Path,
    env: dict,
    sources: list[Source],
    fetch: Fetcher,
    now: Optional[dt.datetime] = None,
    sleep: Optional[Callable[[float], None]] = None,
) -> list[dict]:
    now = (now or dt.datetime.now(dt.timezone.utc)).replace(microsecond=0)
    sleep = sleep or time.sleep
    records = []
    last_call: dict[str, float] = {}
    for source in sources:
        if source.group in last_call:
            sleep(max(0.0, source.spacing_s - (time.monotonic() - last_call[source.group])))
        record = fetch_one(root, source, now, env, fetch)
        if source.group and "endpoint" in record:
            last_call[source.group] = time.monotonic()
        records.append(record)
    manifest = manifest_path(root, now)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps({"run_at": _iso(now), **record}, sort_keys=True) + "\n")
    return records


def _iso(moment: dt.datetime) -> str:
    return moment.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# configuration


def load_env(path: Optional[Path]) -> dict:
    """Access keys from the environment, overridden by a KEY=VALUE file."""

    env = {key: value for key, value in os.environ.items() if key.endswith("_TOKEN") or key == "PLZ"}
    if path and path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def default_config() -> Path:
    if sys.platform.startswith("win"):
        return Path(os.environ.get("APPDATA", Path.home())) / "prognose-archiv" / "zugang.env"
    return Path.home() / ".config" / "prognose-archiv" / "zugang.env"


# ---------------------------------------------------------------------------
# summary


def summarize(root: Path, hours: int = 48, now: Optional[dt.datetime] = None) -> str:
    """Per source: runs, successes and the latest success in the last ``hours``."""

    now = now or dt.datetime.now(dt.timezone.utc)
    since = now - dt.timedelta(hours=hours)
    rows: dict[str, dict] = {}
    for manifest in sorted((root / "manifest").glob("*.jsonl")):
        for line in manifest.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            run_at = dt.datetime.strptime(record["run_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
            row = rows.setdefault(record["source"], {"total": 0, "ok": 0, "recent": 0, "recent_ok": 0, "last_ok": None, "last_error": None})
            row["total"] += 1
            recent = run_at >= since
            row["recent"] += recent
            if record["status"] == "ok":
                row["ok"] += 1
                row["recent_ok"] += recent
                row["last_ok"] = record["run_at"]
            else:
                detail = (record["run_at"], record["status"], str(record.get("http_status", "")), record.get("error", ""))
                row["last_error"] = " ".join(part for part in detail if part)
    if not rows:
        return "Noch keine Einträge im Archiv."
    lines = [f"Archiv {root}, letzte {hours} h:"]
    for name, row in sorted(rows.items()):
        lines.append(f"  {name}: {row['recent_ok']}/{row['recent']} ok (gesamt {row['ok']}/{row['total']}), "
                     f"letzter Erfolg {row['last_ok'] or 'nie'}")
        if row["last_error"]:
            lines.append(f"    letzter Fehler: {row['last_error']}")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Archiv für CO2- und Erzeugungsprognosen (Deutschland)")
    parser.add_argument("befehl", choices=("holen", "pruefen", "quellen"))
    parser.add_argument("--ziel", type=Path, default=Path.home() / "prognose-archiv", help="Archivordner")
    parser.add_argument("--zugang", type=Path, default=default_config(), help="Datei mit Zugangsschlüsseln (KEY=VALUE)")
    parser.add_argument("--stunden", type=int, default=48, help="Zeitraum für pruefen")
    args = parser.parse_args(argv)
    if args.befehl == "quellen":
        env = load_env(args.zugang)
        for source in SOURCES:
            state = "bereit" if not source.needs or env.get(source.needs) else f"fehlt: {source.needs}"
            print(f"{source.name:32} {source.provider:18} {state}")
        return 0
    if args.befehl == "pruefen":
        print(summarize(args.ziel, args.stunden))
        return 0
    records = run(args.ziel, load_env(args.zugang), SOURCES, http_fetch)
    for record in records:
        detail = (record["status"], str(record.get("http_status", "")), record.get("error", ""))
        print(f"{record['source']}: " + " ".join(part for part in detail if part))
    return 0 if any(record["status"] == "ok" for record in records) else 1


if __name__ == "__main__":
    sys.exit(main())
