"""Markdown tables for ERGEBNISSE.md from the replay CSV.

    python -m replay.tabellen replay/ergebnisse/replay.csv
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

FORECAST_LABEL = {
    "perfekt": "perfekt",
    "gauss-iid": "Gauß 5 %",
    "horizont-ar1": "AR(1) unabhängig",
    "ar1-revidiert": "AR(1) revidiert",
    "persistenz-24h": "Persistenz 24 h",
}
SLACK_LABEL = {"0.25": "25 %", "0.5": "50 %", "1.0": "100 %"}
NOISY = ("gauss-iid", "horizont-ar1", "ar1-revidiert", "persistenz-24h")


def pct(value: str, digits: int = 1) -> str:
    return f"{float(value):.{digits}f}".replace(".", ",").replace("-", "−")


def with_ci(row, key: str, digits: int = 2) -> str:
    return f"{pct(row[key + '_pp'], digits)} [{pct(row[key + '_ci95_low'], digits)}; {pct(row[key + '_ci95_high'], digits)}]"


def worse(row, name: str) -> str:
    return f"{pct(row[name + '_schlechter_als_C_pct'], 0)} ({pct(row[name + '_schlechter_als_C_1pct_pct'], 0)})"


def one(rows, **conditions):
    found = [row for row in rows if all(row[key] == str(value) for key, value in conditions.items())]
    if len(found) != 1:
        raise LookupError(f"{len(found)} rows for {conditions}")
    return found[0]


def table(header: list[str], body: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


MAIN = dict(faktoren="ipcc", energie="knoten-gpu", max_pauses=3)
CELLS = [(length, slack) for length in ("4", "12", "24") for slack in ("0.25", "0.5", "1.0")]


def perfect_table(rows) -> str:
    body = []
    for length, slack in CELLS:
        r = one(rows, **MAIN, L=length, slack=slack, forecast="perfekt")
        body.append([
            f"{length} h", SLACK_LABEL[slack], pct(r["emissionen_A_kg_je_job"], 2),
            pct(r["einsparung_B_pct"]), pct(r["einsparung_C_pct"]), pct(r["einsparung_O-H_pct"]),
            pct(r["D_minus_C_pp"]), pct(r["D_pausen_mittel"], 2),
            pct(r["C_jct_mittel_h"]), pct(r["D_jct_mittel_h"]),
        ])
    return table(
        ["Job", "Slack", "A kg CO2-Äq./Job", "B %", "C %", "D = O-H %", "D − C pp", "Pausen je Job",
         "C fertig nach h", "D fertig nach h"],
        body,
    )


def forecast_table(rows, forecast: str) -> str:
    body = []
    for length, slack in CELLS:
        r = one(rows, **MAIN, L=length, slack=slack, forecast=forecast)
        body.append([
            f"{length} h", SLACK_LABEL[slack], pct(r["einsparung_B_pct"]), pct(r["einsparung_C_pct"]),
            pct(r["einsparung_D_pct"]), with_ci(r, "D_minus_C"), worse(r, "D"),
            with_ci(r, "O-F_minus_C"), worse(r, "O-F"),
            with_ci(r, "D-vorsichtig_minus_C"), worse(r, "D-vorsichtig"),
            pct(r["einsparung_O-H_pct"]),
        ])
    return table(
        ["Job", "Slack", "B %", "C %", "D %", "D − C pp [95 %]", "D schlechter als C, % Jobs (> 1 %)",
         "O-F − C pp [95 %]", "O-F schlechter (> 1 %)", "D-vorsichtig − C pp [95 %]",
         "D-vorsichtig schlechter (> 1 %)", "O-H %"],
        body,
    )


def variants_table(rows) -> str:
    body = []
    for length, slack in (("12", "0.5"), ("24", "0.5"), ("24", "1.0")):
        for forecast in NOISY:
            r = one(rows, **MAIN, L=length, slack=slack, forecast=forecast)
            cells = [f"{length} h", SLACK_LABEL[slack], FORECAST_LABEL[forecast]]
            for name in ("D", "D-gate", "D-vorsichtig", "O-F"):
                cells.append(f"{pct(r[name + '_minus_C_pp'], 2)} / {pct(r[name + '_schlechter_als_C_pct'], 0)}")
            body.append(cells)
    return table(
        ["Job", "Slack", "Forecast", "D", "D-gate", "D-vorsichtig", "O-F"], body
    )


def energy_table(rows) -> str:
    body = []
    for energy in ("zurechenbar", "knoten-gpu", "knoten-pc-annahme"):
        for length in ("12", "24"):
            base = dict(faktoren="ipcc", energie=energy, max_pauses=3, L=length, slack="0.5")
            p = one(rows, **base, forecast="perfekt")
            cells = [energy, f"{length} h", pct(p["einsparung_C_pct"]), pct(p["einsparung_D_pct"])]
            for forecast in ("horizont-ar1", "ar1-revidiert"):
                r = one(rows, **base, forecast=forecast)
                cells += [with_ci(r, "D_minus_C"), pct(r["D-vorsichtig_minus_C_pp"], 2)]
            body.append(cells)
    return table(
        ["Bilanz", "Job", "perfekt C %", "perfekt D %", "AR(1) unabh. D − C pp", "AR(1) unabh. D-vorsichtig − C",
         "AR(1) rev. D − C pp", "AR(1) rev. D-vorsichtig − C"],
        body,
    )


def factor_table(rows) -> str:
    body = []
    for factors in ("ipcc", "tranberg"):
        for length in ("12", "24"):
            base = dict(faktoren=factors, energie="knoten-gpu", max_pauses=3, L=length, slack="0.5")
            p = one(rows, **base, forecast="perfekt")
            g = one(rows, **base, forecast="ar1-revidiert")
            body.append([
                factors, f"{length} h", pct(p["emissionen_A_kg_je_job"], 2), pct(p["einsparung_C_pct"]),
                pct(p["einsparung_O-H_pct"]), pct(g["einsparung_C_pct"]), pct(g["einsparung_D_pct"]),
                pct(g["einsparung_D-vorsichtig_pct"]),
            ])
    return table(
        ["Faktoren", "Job", "A kg/Job", "perfekt C %", "perfekt D %", "AR(1) rev. C %", "AR(1) rev. D %",
         "AR(1) rev. D-vorsichtig %"],
        body,
    )


def budget_table(rows) -> str:
    body = []
    for length in ("12", "24"):
        for budget in ("1", "3", "6"):
            cells = [f"{length} h", budget]
            for forecast in ("perfekt", "horizont-ar1", "ar1-revidiert", "persistenz-24h"):
                r = one(rows, faktoren="ipcc", energie="knoten-gpu", max_pauses=budget, L=length,
                        slack="0.5", forecast=forecast)
                cells.append(pct(r["einsparung_D_pct"]))
            body.append(cells)
    return table(
        ["Job", "max. Pausen", "perfekt D %", "AR(1) unabh. D %", "AR(1) rev. D %", "Persistenz D %"], body
    )


def transition_table(rows) -> str:
    body = []
    for factor in ("1", "10", "100", "1000"):
        energy = "knoten-gpu" if factor == "1" else f"knoten-gpu-uebergang-x{factor}"
        for length in ("12", "24"):
            base = dict(faktoren="ipcc", energie=energy, max_pauses=3, L=length, slack="0.5")
            r = one(rows, **base, forecast="perfekt")
            g = one(rows, **base, forecast="ar1-revidiert")
            body.append([
                f"{float(factor) * 1.222:g} kJ".replace(".", ","), f"{length} h", pct(r["einsparung_C_pct"]),
                pct(r["einsparung_D_pct"]), pct(r["D_pausen_mittel"], 2), pct(g["einsparung_D_pct"]),
            ])
    return table(["Übergang je Pause", "Job", "perfekt C %", "perfekt D %", "Pausen je Job", "AR(1) rev. D %"], body)


def jct_table(rows) -> str:
    body = []
    for length, slack in (("12", "0.5"), ("12", "1.0"), ("24", "0.5"), ("24", "1.0")):
        for forecast in ("perfekt", "horizont-ar1", "ar1-revidiert"):
            r = one(rows, **MAIN, L=length, slack=slack, forecast=forecast)
            body.append([
                f"{length} h", SLACK_LABEL[slack], FORECAST_LABEL[forecast], pct(r["C_jct_mittel_h"]),
                pct(r["D_jct_mittel_h"]), pct(r["D-vorsichtig_jct_mittel_h"]), pct(r["O-F_jct_mittel_h"]),
            ])
    return table(["Job", "Slack", "Forecast", "C h", "D h", "D-vorsichtig h", "O-F h"], body)


def main() -> None:
    rows = list(csv.DictReader(Path(sys.argv[1]).open()))
    print("## Perfekt\n\n" + perfect_table(rows))
    for forecast in NOISY:
        print(f"\n## {FORECAST_LABEL[forecast]}\n\n" + forecast_table(rows, forecast))
    for title, function in (
        ("Varianten", variants_table), ("Bilanzgrenze", energy_table), ("Faktorsatz", factor_table),
        ("Pausenbudget", budget_table), ("Übergangsenergie", transition_table), ("Fertigstellung", jct_table),
    ):
        print(f"\n## {title}\n\n" + function(rows))


if __name__ == "__main__":
    main()
