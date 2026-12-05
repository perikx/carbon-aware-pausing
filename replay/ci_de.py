"""Hourly production-mix proxy of the German carbon intensity, 2018-2020.

Source: ENTSO-E "Actual Generation per Production Type" for DE at 15-minute
resolution, as bundled in the elmada 0.1.0 wheel from PyPI
(``elmada/data/safe_cache/{year}_DE_gen_entsoe.parquet``).  The live ENTSO-E,
SMARD and Energy-Charts endpoints were not reachable from the build machine,
so the wheel is the archived copy; its sha256 is pinned below.

The result is a *production-mix proxy*, not a direct carbon intensity: it
weights domestic generation only (no imports/exports, no grid losses) with
per-technology emission factors.  Two factor sets are produced:

* ``ipcc``: IPCC AR5 WG III Annex III life-cycle medians (gCO2eq/kWh), as in
  Wiesner et al. 2021.  AR5 has no oil value; the IPCC SRREN median 840 is used.
  Lignite has no separate AR5 value and gets the coal median.
* ``tranberg``: the DE column of the specific emission factors of Tranberg et
  al. 2019, read from the same wheel.

Pumped storage, waste, "other" and "other renewable" have no factor in either
set and are left out of numerator and denominator alike, i.e. they are
treated as the mix average of the remaining generation.  Gaps in the used
columns are filled by linear interpolation in time: 2018 oil, 1,344
quarter-hours in 11 runs of 23 to 73 hours (oil is about 0.5 % of
generation), and 2019 onshore wind, 3 quarter-hours.

Usage::

    python -m replay.ci_de --wheel elmada-0.1.0-py3-none-any.whl \
        --out research/data/ci_de_2018_2020_hourly.csv
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import pandas as pd

ELMADA_WHEEL_SHA256 = "3cd9a29113a85c87b85ef5a52aeface5a1c16eb2e7fd372a50b2619792a4421a"
YEARS = (2018, 2019, 2020)
GENERATION_MEMBER = "elmada/data/safe_cache/{year}_DE_gen_entsoe.parquet"
TRANBERG_MEMBER = "elmada/data/raw/tranberg/specific_emission_factors.csv"

# IPCC AR5 WG III Annex III, Table A.III.2, life-cycle medians in gCO2eq/kWh.
IPCC_AR5_MEDIAN = {
    "Fossil Brown coal/Lignite": 820.0,  # coal (PC); AR5 has no lignite value
    "Fossil Hard coal": 820.0,
    "Fossil Coal-derived gas": 820.0,  # blast-furnace/coke-oven gas counted as coal
    "Fossil Gas": 490.0,  # combined cycle
    "Fossil Oil": 840.0,  # IPCC SRREN Annex II median, not in AR5
    "Biomass": 230.0,  # dedicated
    "Geothermal": 38.0,
    "Hydro Run-of-river and poundage": 24.0,
    "Hydro Water Reservoir": 24.0,
    "Nuclear": 12.0,
    "Solar": 48.0,  # utility PV
    "Wind Onshore": 11.0,
    "Wind Offshore": 12.0,
}

# ENTSO-E production type -> row of Tranberg et al. 2019, Table "specific
# emission factors" (energy_type column of the CSV in the wheel).
TRANBERG_ROW = {
    "Fossil Brown coal/Lignite": "coal",
    "Fossil Hard coal": "coal",
    "Fossil Coal-derived gas": "coal",
    "Fossil Gas": "gas",
    "Fossil Oil": "oil",
    "Biomass": "biomass_cogeneration",
    "Geothermal": "geothermal",
    "Hydro Run-of-river and poundage": "hydropower_run-of-river",
    "Hydro Water Reservoir": "hydropower_reservoir",
    "Nuclear": "nuclear",
    "Solar": "solar",
    "Wind Onshore": "wind",
    "Wind Offshore": "wind",
}

EXCLUDED = ("Hydro Pumped Storage", "Waste", "Other", "Other renewable")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tranberg_factors(csv_text: str, country: str = "DE") -> dict[str, float]:
    lines = [line for line in csv_text.splitlines() if line and not line.startswith("#")]
    table = pd.read_csv(io.StringIO("\n".join(lines))).set_index("energy_type")
    return {column: float(table.loc[row, country]) for column, row in TRANBERG_ROW.items()}


def hourly_utc(quarter_hourly: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Quarter-hourly mean MW (local time) -> hourly MWh on a UTC grid."""

    used = [column for column in quarter_hourly.columns if column in IPCC_AR5_MEDIAN]
    excluded = [column for column in quarter_hourly.columns if column in EXCLUDED]
    unknown = set(quarter_hourly.columns) - set(used) - set(excluded)
    if unknown - {"Fossil Oil shale", "Fossil Peat", "Marine"}:
        raise ValueError(f"unmapped production types: {sorted(unknown)}")
    frame = quarter_hourly[used + excluded].copy()
    frame.index = frame.index.tz_convert("UTC")
    filled = {column: int(frame[column].isna().sum()) for column in used if frame[column].isna().any()}
    frame[used] = frame[used].interpolate(method="time", limit_area="inside")
    if frame[used].isna().any().any():
        raise ValueError("gaps at the series boundary cannot be interpolated")
    if (frame[used] < 0).any().any():
        raise ValueError("negative generation in a used production type")
    grouped = frame.groupby(frame.index.floor("h"))
    counts = grouped.size()
    if (counts != 4).any():
        raise ValueError("every hour needs exactly four quarter-hours")
    return grouped.mean(), filled


def intensity(hourly: pd.DataFrame, factors: dict[str, float]) -> pd.Series:
    used = [column for column in hourly.columns if column in factors]
    weights = pd.Series({column: factors[column] for column in used})
    generation = hourly[used]
    return (generation * weights).sum(axis=1) / generation.sum(axis=1)


def build(wheel: Path) -> tuple[pd.DataFrame, dict]:
    raw = wheel.read_bytes()
    if _sha256(raw) != ELMADA_WHEEL_SHA256:
        raise ValueError("unexpected elmada wheel (sha256 mismatch)")
    members: dict[str, str] = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        tranberg_csv = archive.read(TRANBERG_MEMBER)
        members[TRANBERG_MEMBER] = _sha256(tranberg_csv)
        parts = []
        filled_total: dict[str, dict[str, int]] = {}
        for year in YEARS:
            name = GENERATION_MEMBER.format(year=year)
            data = archive.read(name)
            members[name] = _sha256(data)
            hourly, filled = hourly_utc(pd.read_parquet(io.BytesIO(data)))
            parts.append(hourly)
            if filled:
                filled_total[str(year)] = filled
    hourly = pd.concat(parts).fillna({"Fossil Coal-derived gas": 0.0})
    step = hourly.index.to_series().diff().dropna()
    if (step != pd.Timedelta("1h")).any():
        raise ValueError("the hourly UTC grid has gaps or duplicates")

    tranberg = tranberg_factors(tranberg_csv.decode())
    used = [column for column in hourly.columns if column in IPCC_AR5_MEDIAN]
    excluded = [column for column in hourly.columns if column in EXCLUDED]
    result = pd.DataFrame(
        {
            "ci_ipcc_g_per_kwh": intensity(hourly, IPCC_AR5_MEDIAN).round(2),
            "ci_tranberg_g_per_kwh": intensity(hourly, tranberg).round(2),
            "generation_used_mwh": hourly[used].sum(axis=1).round(1),
            "generation_excluded_mwh": hourly[excluded].sum(axis=1).round(1),
        }
    )
    result.index.name = "utc_hour_start"
    meta = {
        "description": "Production-mix proxy of the DE carbon intensity (domestic generation only), hourly, UTC",
        "source": "ENTSO-E Transparency, Actual Generation per Production Type, DE, 15 min, as bundled in elmada 0.1.0 (PyPI)",
        "elmada_wheel_sha256": ELMADA_WHEEL_SHA256,
        "member_sha256": members,
        "factors_g_per_kwh": {"ipcc": IPCC_AR5_MEDIAN, "tranberg": tranberg},
        "factor_sources": {
            "ipcc": "IPCC AR5 WG III Annex III Table A.III.2 life-cycle medians; oil from IPCC SRREN Annex II",
            "tranberg": "Tranberg et al. 2019, Energy Strategy Reviews 26, 100367, DE column",
        },
        "excluded_as_mix_average": list(EXCLUDED),
        "gap_filled_quarter_hours": filled_total,
        "hours": int(len(result)),
        "first_hour_utc": result.index[0].isoformat(),
        "last_hour_utc": result.index[-1].isoformat(),
    }
    return result, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result, meta = build(args.wheel)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, date_format="%Y-%m-%dT%H:%MZ")
    meta["csv_sha256"] = _sha256(args.out.read_bytes())
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    for column in ("ci_ipcc_g_per_kwh", "ci_tranberg_g_per_kwh"):
        series = result[column]
        print(f"{column}: mean {series.mean():.1f}, min {series.min():.1f}, max {series.max():.1f}")


if __name__ == "__main__":
    main()
