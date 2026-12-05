"""Lastprofil einer Begleitmessung (mitmessen.sh): wie viel zieht echtes Training?

Liest samples.jsonl und marks.jsonl aus dem Messordner und gibt Markdown aus:
Leerlauf, Leistung während des Laufs (Mittel und Verteilung der Minutenwerte),
GPU-Auslastung, CPU-Paket (RAPL) und den Break-even mit der gemessenen Last
statt synthetischer Volllast.

    python lastprofil.py <messordner> [--gpu UUID|INDEX] [--uebergang-gpu-j 704.1]
                         [--uebergang-cpu-j 370] [--uebergang-dauer-s 15.83]

Standardwerte: Übergang je Pause über Leerlauf einschließlich Nachlauf in P0
(GPU-Board, CPU-Paket, jeweils P50) und seine Dauer ohne die geplante Pause,
gemessen an der Uni auf der RTX 5090 am 08.10.2026 (evidence/uni-rtx5090-20261008,
Ausgabe von auswerten.py und tiefenanalyse.py).
Ohne --gpu wird die erste GPU ausgewertet (Index 0 wie bei nvidia-smi); bei
mehreren GPUs steht eine Übersicht aller GPUs in der Ausgabe.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auswerten as A  # noqa: E402

PAUSEN_H = (1, 4, 8)
LEERLAUF_MAX_AUSLASTUNG = 10  # Prozent: darüber hat die GPU im "Leerlauf" gerechnet


def zahl(value, digits=1):
    return "fehlt" if value is None else f"{value:.{digits}f}".replace(".", ",")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("ordner", type=Path)
    parser.add_argument("--gpu", help="UUID oder Index wie bei nvidia-smi -i (Standard: erste GPU)")
    parser.add_argument("--uebergang-gpu-j", type=float, default=704.1)
    parser.add_argument("--uebergang-cpu-j", type=float, default=370.0)
    parser.add_argument("--uebergang-dauer-s", type=float, default=15.83)
    args = parser.parse_args()
    rows = A.read_jsonl(args.ordner / "samples.jsonl")
    s = A.Samples(rows, A.gpu_waehlen(rows, args.gpu))
    marks = {m["mark"]: m["utc"] for m in A.read_jsonl(args.ordner / "marks.jsonl")}
    out = [f"# Lastprofil {args.ordner.name}", "",
           f"Messmethode {s.header.get('method')}, alle {s.interval} s, Treiber {s.header.get('driver')}, "
           f"GPU `{s.uuid}`, {len(s.t)} Messpunkte, Lesefehler: {s.fehler}. "
           "GPU = nur Grafikkarte, CPU = nur Prozessorpaket (RAPL), kein Wert für den ganzen Rechner.", ""]

    def fenster(a, b):
        t0, t1 = marks[a], marks[b]
        e = s.energy_j(t0, t1)
        cpu = s.rapl_j(t0, t1) or {}
        pk = next((v["leistung_w"] for k, v in cpu.items() if k.endswith("package-0")), None)
        return t0, t1, (e / (t1 - t0) if e is not None else None), pk

    def gpu_werte(t0, t1):
        return [g for t, g in zip(s.t, s.g) if t0 <= t <= t1]

    idle = fenster("leerlauf_start", "leerlauf_ende") if "leerlauf_start" in marks and "leerlauf_ende" in marks else None
    ende = marks.get("lauf_ende", marks.get("messung_ende"))
    if "lauf_start" not in marks or ende is None:
        print("\n".join(out + ["Kein Laufabschnitt gemessen."]))
        return
    marks["_lauf_ende"] = ende
    t0, t1, p_lauf, cpu_lauf = fenster("lauf_start", "_lauf_ende")
    im_lauf = gpu_werte(t0, t1)
    minuten = []
    for k in range(int((t1 - t0) // 60)):
        e = s.energy_j(t0 + 60 * k, t0 + 60 * (k + 1))
        if e is not None:
            minuten.append(e / 60)
    util = [g["util_pct"] for g in im_lauf if g.get("util_pct") is not None]
    prozesse = Counter(g.get("compute_processes") for g in im_lauf)

    gpus = A.gpu_liste(rows)
    if len(gpus) > 1:
        def mittel(uuid):
            e = A.Samples(rows, uuid).energy_j(t0, t1)
            return e / (t1 - t0) if e is not None else None
        out += [f"Mehrere GPUs im Rechner, ausgewertet wird `{s.uuid}`. Mittlere Leistung im Lauf je GPU: "
                + ", ".join(f"Index {i} {zahl(mittel(u))} W" for i, u in enumerate(gpus))
                + ". Andere GPU mit --gpu INDEX wählen.", ""]

    idle_ok = idle is not None and idle[2] is not None
    if idle:
        u_idle = [g["util_pct"] for g in gpu_werte(idle[0], idle[1]) if g.get("util_pct") is not None]
        if u_idle and statistics.mean(u_idle) > LEERLAUF_MAX_AUSLASTUNG:
            idle_ok = False
            out += [f"**Leerlauf unplausibel:** GPU-Auslastung im Leerlauffenster im Mittel "
                    f"{zahl(statistics.mean(u_idle), 0)} %, die GPU hat also gerechnet. Kein Break-even.", ""]

    out += ["| Abschnitt | Dauer | GPU-Leistung | CPU-Paket |", "|---|---|---|---|"]
    if idle:
        out.append(f"| Leerlauf vorher | {zahl((idle[1] - idle[0]) / 60)} min | {zahl(idle[2])} W | "
                   f"{zahl(idle[3]) + ' W' if idle[3] is not None else 'nicht lesbar'} |")
    out.append(f"| Trainingslauf | {zahl((t1 - t0) / 3600, 2)} h | {zahl(p_lauf)} W | "
               f"{zahl(cpu_lauf) + ' W' if cpu_lauf is not None else 'nicht lesbar'} |")
    out += ["", f"Minutenwerte der GPU-Leistung im Lauf: P10 {zahl(A.perzentil(minuten, .1))} W, "
            f"P50 {zahl(statistics.median(minuten))} W, P90 {zahl(A.perzentil(minuten, .9))} W, "
            f"Maximum {zahl(max(minuten))} W (n = {len(minuten)}; P50 = Median, sonst Nearest Rank)."
            if minuten else "Lauf kürzer als eine Minute.",
            f"GPU-Auslastung im Mittel {zahl(statistics.mean(util), 0)} %, Anteil der Messpunkte mit 0 %: "
            f"{zahl(100 * sum(u == 0 for u in util) / len(util), 0)} %." if util else "",
            "Rechenprozesse auf der GPU (Anzahl: Anteil der Messpunkte): "
            + ", ".join(f"{k}: {100 * v / len(im_lauf):.0f} %" for k, v in prozesse.most_common()) + ".",
            "Mehr Prozesse als im Leerlauf plus einer heißt: jemand anderes hat mitgerechnet.", ""]

    if idle_ok and p_lauf is not None:
        stufen = [("nur GPU", args.uebergang_gpu_j, idle[2], p_lauf)]
        if idle[3] is not None and cpu_lauf is not None:
            stufen.append(("GPU plus CPU-Paket", args.uebergang_gpu_j + args.uebergang_cpu_j,
                           idle[2] + idle[3], p_lauf + cpu_lauf))
        d = args.uebergang_dauer_s
        out += ["## Break-even mit dieser Last", "",
                "Mindest-Δc/c für eine Pause der Länge T, die R Stunden Rechnen verschiebt. E_Ü (Übergang über "
                f"Leerlauf je Pause, mit Nachlauf) und D_Ü = {zahl(d, 2)} s aus der Uni-Messung (RTX 5090).",
                "Leerlauf zählt nicht (Rechner läuft ohnehin oder ist für andere frei): "
                "E_Ü / ((P_Lauf minus P_Leerlauf) × R). Rechner nur für diesen Job an, sonst aus: "
                "(E_Ü + P_Leerlauf × (D_Ü + T)) / (P_Lauf × R). Spalten T mit R = 1 h.", "",
                "| Systemgrenze | E_Ü | P_Leerlauf | P_Lauf | Leerlauf zählt nicht | "
                + " | ".join(f"nur für diesen Job, T = {t} h" for t in PAUSEN_H) + f" | R = T = {PAUSEN_H[-1]} h |",
                "|---|---|---|---|---|" + "---|" * (len(PAUSEN_H) + 1)]
        for name, e, pi, pl in stufen:
            if pl - pi <= 0:
                out.append(f"| {name} | {zahl(e, 0)} J | {zahl(pi)} W | {zahl(pl)} W | Lauf zieht nicht mehr als Leerlauf |"
                           + " |" * (len(PAUSEN_H) + 1))
                continue
            out.append(f"| {name} | {zahl(e, 0)} J | {zahl(pi)} W | {zahl(pl)} W | "
                       f"{zahl(100 * A.breakeven_leerlauf_zaehlt_nicht(e, pi, pl), 3)} % | "
                       + " | ".join(f"{zahl(100 * A.breakeven_nur_dieser_job(e, d, pi, pl, t))} %" for t in PAUSEN_H)
                       + f" | {zahl(100 * A.breakeven_nur_dieser_job(e, d, pi, pl, PAUSEN_H[-1], PAUSEN_H[-1]))} % |")
        out += ["", "Über 100 % heißt: Verschieben lohnt sich bei dieser Systemgrenze nie. Verschiebt eine Pause etwa "
                "so viel Rechenzeit, wie sie dauert (R = T), liegt die Schwelle nahe P_Leerlauf / P_Lauf.", ""]
    print("\n".join(out))


if __name__ == "__main__":
    main()
