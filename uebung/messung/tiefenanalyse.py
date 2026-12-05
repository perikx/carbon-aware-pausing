"""Tiefenanalyse eines Messlaufs: was zusammenfassung.md nicht zeigt.

Ergänzt auswerten.py um Prüfungen der Messung selbst und um die CPU-Seite:
  1. Datenqualität: Abtastabstände, Lücken, Lesefehler, Energiezähler gegen
     integrierte Leistungswerte, wie oft der NVML-Leistungswert überhaupt neu ist.
  2. Zustand der GPU in Leerlauf und Last: P-State, Bildschirm, fremde
     Prozesse, Temperatur, Taktbremsen.
  3. Profil jeder Übergangsphase: mittlere GPU-Leistung, P-State, Auslastung,
     CPU-Paketleistung (RAPL), Nachlauf in P0 nach Pod-Ende.
  4. CPU-Energie über Leerlauf je Pause und Break-even mit der Systemgrenze
     GPU plus CPU-Paket, abhängig von Pausenlänge T und verschobener Rechenzeit R,
     dazu eine Empfindlichkeit für kleinere Last.

    python tiefenanalyse.py <laufordner> [--gpu UUID|INDEX] [--bild <fallordner> <datei.png>]

Der Laufordner ist ein entpacktes ba-uni-ergebnis-*.tar.gz. Ohne --gpu gilt die
GPU aus messung.json (auswerten.py findet sie über report.json), sonst die
erste GPU. Alle Zahlen rechnet das Skript selbst aus den Rohdaten, mit den
Funktionen aus auswerten.py (Zähler-Interpolation, Perzentile, Break-even).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auswerten as A  # noqa: E402

FENSTER = {"Leerlauf am Anfang": ("idle_start", "idle_end"),
           "Leerlauf nach den Serien": ("idle2_start", "idle2_end"),
           "Volllast": ("load_start", "load_end")}
LEERLAUF = ("Leerlauf am Anfang", "Leerlauf nach den Serien")
PAUSEN_H = (1, 4, 8)


def zahl(value, digits=1):
    return "fehlt" if value is None else f"{value:.{digits}f}".replace(".", ",")


def p50(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


class Lauf:
    def __init__(self, run: Path, gpu: str | None = None):
        self.run = run
        rows = A.read_jsonl(run / "samples.jsonl")
        messung = run / "messung.json"
        self.messung = json.loads(messung.read_text(encoding="utf-8")) if messung.exists() else {}
        uuid = A.gpu_waehlen(rows, gpu) if gpu is not None else (self.messung.get("gpu") or A.gpu_waehlen(rows, None))
        self.samples = A.Samples(rows, uuid)
        self.marks = {m["mark"]: m["utc"] for m in A.read_jsonl(run / "marks.jsonl")}
        self.t, self.g = self.samples.t, self.samples.g
        self.fehler = self.samples.fehler
        # Leerlauf und Last wie in auswerten.py: Leistungswerte über das ganze Fenster, Leerlauf = Mittel beider Fenster.
        idle = [self.gpu_w(name) for name in LEERLAUF]
        self.idle_w = statistics.mean(w for w in idle if w is not None) if any(w is not None for w in idle) else None
        # Wie in auswerten.py: Bei mehreren GPUs ist der ungebundene Lastpod nicht zuordenbar.
        self.load_w = self.gpu_w("Volllast") if len(self.samples.alle_gpus) <= 1 else None
        idle_cpu = [self.cpu_paket(*self.fenster(name)) for name in LEERLAUF if self.fenster(name)]
        idle_cpu = [c[1] for c in idle_cpu if c]
        self.idle_cpu_w = statistics.mean(idle_cpu) if idle_cpu else None
        last = self.fenster("Volllast")
        last_cpu = self.cpu_paket(*last) if last else None
        self.load_cpu_w = last_cpu[1] if last_cpu else None

    def fenster(self, name):
        a, b = FENSTER[name]
        if name in LEERLAUF and A.gestoert(self.marks, a):
            return None  # fremde GPU-Prozesse im Leerlauf: wie in auswerten.py nicht verwenden
        return (self.marks[a], self.marks[b]) if a in self.marks and b in self.marks else None

    def gpu_w(self, name):
        f = self.fenster(name)
        e = self.samples.energy_j(*f) if f else None
        return e / (f[1] - f[0]) if e is not None else None

    def index(self, t0, t1):
        return [i for i, t in enumerate(self.t) if t0 <= t <= t1]

    def cpu_paket(self, t0, t1):
        """(Energie J, Leistung W) des CPU-Pakets; None ohne RAPL. Zähler an den Grenzen interpoliert."""
        r = self.samples.rapl_j(t0, t1)
        key = next((k for k in r or {} if k.endswith("package-0")), None)
        return (r[key]["energie_j"], r[key]["leistung_w"]) if key else None

    def p0_nachlauf(self, t0, t1):
        """(Start, Ende) vom ersten Messpunkt in P0 bis zum nächsten mit anderem P-State, in [t0, t1]."""
        ii = self.index(t0, t1)
        start = next((i for i in ii if self.g[i].get("pstate") == 0), None)
        ende = next((i for i in ii if start is not None and i > start and self.g[i].get("pstate") != 0), None)
        return (self.t[start], self.t[ende]) if ende is not None else None

    def zustand(self, t0, t1):
        ii = self.index(t0, t1)
        if not ii:  # Phase kürzer als ein Abtastintervall
            return {"n": 0, "util": None, "pstate": Counter(), "anzeige": Counter(),
                    "prozesse": Counter(), "temp": (None, None), "gruende": Counter()}
        feld = lambda name: [self.g[i].get(name) for i in ii]
        util = [u for u in feld("util_pct") if u is not None]
        temp = [x for x in feld("temp_c") if x is not None]
        return {"n": len(ii),
                "util": statistics.mean(util) if util else None,
                "pstate": Counter(feld("pstate")), "anzeige": Counter(feld("display_active")),
                "prozesse": Counter(feld("compute_processes")),
                "temp": (min(temp), max(temp)) if temp else (None, None),
                "gruende": Counter(hex(x or 0) for x in feld("clock_reasons"))}


def haeufig(counter: Counter) -> str:
    total = sum(counter.values()) or 1
    return ", ".join(f"{k}: {100 * v / total:.0f} %" for k, v in counter.most_common(4))


def datenqualitaet(lauf: Lauf) -> list[str]:
    dt = sorted(b - a for a, b in zip(lauf.t, lauf.t[1:]))
    e = [g.get("energy_mj") for g in lauf.g]
    p = [g.get("power_w") for g in lauf.g]
    monoton = all(b >= a for a, b in zip(e, e[1:]) if a is not None and b is not None)
    gleich = sum(a == b for a, b in zip(p, p[1:])) / max(1, len(p) - 1)
    neu = [t for t, a, b in zip(lauf.t[1:], p, p[1:]) if a != b]  # Zeitpunkte, an denen ein neuer Wert ankam
    takt = p50(b - a for a, b in zip(neu, neu[1:]))
    out = ["## 1. Datenqualität", "",
           f"* {len(lauf.t)} Messpunkte, Abstand Median {zahl(statistics.median(dt), 3)} s, "
           f"Maximum {zahl(dt[-1], 3)} s, Lücken über 1 s: {sum(d > 1 for d in dt)}, "
           f"Lesefehler: {lauf.fehler} (Messpunkte mit Fehlermeldung oder ohne GPU-Werte).",
           f"* Energiezähler vorhanden: {'ja' if all(x is not None for x in e) else 'nein'}, monoton: {'ja' if monoton else 'nein'}.",
           f"* Leistungswert unverändert zum vorigen Messpunkt: {100 * gleich:.0f} %, ein neuer Wert kommt im "
           f"Median alle {zahl(takt, 2)} s (hoch heißt: NVML liefert seltener neue Werte als abgetastet wird, "
           "kurze Phasen sind dann nur über den Zähler auflösbar).", "",
           "| Fenster | Energie laut Zähler | Integral der Leistungswerte | Verhältnis | "
           "Leistung laut Zähler | Leistung laut Leistungswerten |", "|---|---|---|---|---|---|"]
    for name in FENSTER:
        f = lauf.fenster(name)
        if f:
            d = f[1] - f[0]
            ez, tr = lauf.samples.zaehler_j(*f), lauf.samples.leistung_integral_j(*f)
            out.append(f"| {name} | {zahl(ez, 0)} J | {zahl(tr, 0)} J | {zahl(ez / tr if ez and tr else None, 3)} | "
                       f"{zahl(ez / d if ez is not None else None)} W | {zahl(tr / d if tr is not None else None)} W |")
    out += ["", "Beide Größen kommen von NVML. Ihr Verhältnis zeigt nur, wie gut Zähler und Leistungswert "
            "zueinander passen (innere Konsistenz), nicht wie genau einer von beiden die echte Leistung trifft. "
            "Das kann nur eine Messung an der Steckdose zeigen.", ""]
    return out


def zustaende(lauf: Lauf) -> list[str]:
    out = ["## 2. Zustand der GPU in Leerlauf und Last", "",
           "| Fenster | Leistung | P-State | Bildschirm aktiv | Rechenprozesse | Temperatur | Taktbremse | CPU-Paket |",
           "|---|---|---|---|---|---|---|---|"]
    for name in FENSTER:
        f = lauf.fenster(name)
        if not f:
            continue
        z = lauf.zustand(*f)
        cpu = lauf.cpu_paket(*f)
        out.append(f"| {name} | {zahl(lauf.gpu_w(name))} W | {haeufig(z['pstate'])} | "
                   f"{haeufig(z['anzeige'])} | {haeufig(z['prozesse'])} | {z['temp'][0]} bis {z['temp'][1]} °C | "
                   f"{haeufig(z['gruende'])} | {zahl(cpu[1]) + ' W' if cpu else 'nicht lesbar'} |")
    out += ["", "Taktbremse als Bitmaske von NVML: 0x4 = Leistungsgrenze (Software), "
            "0x1 = GPU im Leerlauf, 0x400 = \"Reliability\" (so zeigt es nvidia-smi -q in fakten.txt).", ""]
    return out


def phasen(lauf: Lauf) -> tuple[list[str], list[dict]]:
    acc, pausen = {}, []
    for serie in sorted((lauf.run / "serien").glob("gpu-*")):
        for case in sorted(p for p in serie.glob("pause-*") if p.is_dir()):
            r = A.analyse_case(case, lauf.samples, lauf.idle_w)
            if not r or "phasen" not in r:
                continue
            for key, w in r["phasen"].items():
                z = lauf.zustand(w["start"], w["ende"])
                d = acc.setdefault(key, {"dauer": [], "p": [], "util": [], "pstate": Counter(), "cpu": []})
                d["dauer"].append(w["dauer_s"])
                if w["gpu_energie_j"] is not None:
                    d["p"].append(w["gpu_energie_j"] / w["dauer_s"])
                if z["util"] is not None:
                    d["util"].append(z["util"])
                d["pstate"].update(z["pstate"])
                if w["dauer_s"] >= 1:  # kürzere Phasen sind für RAPL bei 0,2 s Abtastung zu kurz
                    cpu = lauf.cpu_paket(w["start"], w["ende"])
                    if cpu:
                        d["cpu"].append(cpu[1])
            ph = r["phasen"]
            a, b = ph["checkpoint"]["start"], ph["anlauf"]["ende"]
            pause = {"gpu_ohne_pause_j": r["uebergaenge_ohne_pause"]["gpu_energie_ueber_leerlauf_j"],
                     "gpu_mit_nachlauf_j": r["uebergang_mit_nachlauf"]["gpu_energie_ueber_leerlauf_j"],
                     "nachlauf_j": r["uebergang_mit_nachlauf"]["nachlauf_ueber_leerlauf_j"],
                     "dauer_s": r["uebergaenge_ohne_pause"]["dauer_s"], "pause_s": ph["pause"]["dauer_s"]}
            p0 = lauf.p0_nachlauf(ph["suspend"]["start"], ph["neustart"]["ende"])
            if p0:
                pause["p0_s"] = p0[1] - p0[0]
                pause["p0_endet_nach_resuming"] = p0[1] > ph["pause"]["ende"]
            if lauf.idle_cpu_w is not None:
                vor, nach = lauf.cpu_paket(a, ph["suspend"]["ende"]), lauf.cpu_paket(ph["neustart"]["start"], b)
                ganz = lauf.cpu_paket(a, b)
                if vor and nach:
                    pause["cpu_ohne_pause_j"] = vor[0] + nach[0] - lauf.idle_cpu_w * pause["dauer_s"]
                if ganz:
                    pause["cpu_mit_nachlauf_j"] = ganz[0] - lauf.idle_cpu_w * (b - a)
            pausen.append(pause)
    out = ["## 3. Profil der Übergangsphasen (Pausenfälle ohne Crash)", "",
           "| Phase | Dauer P50 | GPU-Leistung P50 | GPU-Auslastung | P-State | CPU-Paket P50 |", "|---|---|---|---|---|---|"]
    for key, label in A.PAUSE_PHASES:
        d = acc.get(key)
        if not d:
            continue
        out.append(f"| {label} | {zahl(statistics.median(d['dauer']), 2)} s | {zahl(p50(d['p']))} W | "
                   f"{zahl(statistics.mean(d['util']) if d['util'] else None, 0)} % | {haeufig(d['pstate'])} | "
                   f"{zahl(statistics.median(d['cpu'])) + ' W' if d['cpu'] else 'zu kurz'} |")
    out.append("")
    p0 = [x["p0_s"] for x in pausen if "p0_s" in x]
    if p0:
        spaet = sum(x.get("p0_endet_nach_resuming", False) for x in pausen)
        out += [f"Nachlauf: Kurz vor SUSPENDED geht die Karte in P0 und bleibt dort P50 {zahl(p50(p0), 2)} s "
                f"(min {zahl(min(p0), 2)}, max {zahl(max(p0), 2)}, n = {len(p0)}) bis zum nächsten anderen P-State. "
                f"Bei {spaet} von {len(p0)} Pausen endet P0 erst nach RESUMING, also mit dem Start des neuen Pods; "
                "in einer langen Pause kann der Nachlauf länger dauern. Die geplante Pause "
                f"(P50 {zahl(p50(x['pause_s'] for x in pausen), 2)} s) erfasst davon P50 "
                f"{zahl(p50(x['nachlauf_j'] for x in pausen), 0)} J über Leerlauf. Dieser Teil zählt im Break-even "
                f"zum Übergang: GPU-Board P50 {zahl(p50(x['gpu_mit_nachlauf_j'] for x in pausen), 0)} J statt "
                f"{zahl(p50(x['gpu_ohne_pause_j'] for x in pausen), 0)} J.", ""]
    cpu_ohne = [x["cpu_ohne_pause_j"] for x in pausen if "cpu_ohne_pause_j" in x]
    cpu_mit = [x["cpu_mit_nachlauf_j"] for x in pausen if "cpu_mit_nachlauf_j" in x]
    if cpu_ohne and cpu_mit:
        out += [f"CPU-Paket über Leerlauf ({zahl(lauf.idle_cpu_w)} W) je Pause, RAPL-Zähler an den Fenstergrenzen "
                f"interpoliert: alle Übergänge ohne geplante Pause P50 {zahl(p50(cpu_ohne), 0)} J "
                f"(min {zahl(min(cpu_ohne), 0)}, max {zahl(max(cpu_ohne), 0)}, n = {len(cpu_ohne)}); "
                f"einschließlich der geplanten Pause (Nachlauf, so im Break-even) P50 {zahl(p50(cpu_mit), 0)} J "
                f"(min {zahl(min(cpu_mit), 0)}, max {zahl(max(cpu_mit), 0)}).", ""]
    return out, pausen


def breakeven(lauf: Lauf, pausen: list[dict]) -> list[str]:
    e_gpu = p50(x["gpu_mit_nachlauf_j"] for x in pausen)
    d = p50(x["dauer_s"] for x in pausen)
    if e_gpu is None or d is None or lauf.idle_w is None or lauf.load_w is None:
        return ["## 4. Break-even", "", "Nicht berechenbar: Übergänge, Leerlauf oder Last fehlen.", ""]
    grenzen = [("nur GPU-Board", e_gpu, lauf.idle_w, lauf.load_w)]
    cpu = p50(x.get("cpu_mit_nachlauf_j") for x in pausen)
    if cpu is not None and lauf.idle_cpu_w is not None and lauf.load_cpu_w is not None:
        grenzen.append(("GPU-Board plus CPU-Paket", e_gpu + cpu, lauf.idle_w + lauf.idle_cpu_w,
                        lauf.load_w + lauf.load_cpu_w))
    out = ["## 4. Break-even nach Systemgrenze", "",
           "Mindestens nötiger relativer Unterschied Δc/c der CO2-Intensität für eine Pause der Länge T, "
           "die R Stunden Rechnen verschiebt. Last = synthetische Volllast, E_Ü = Übergang über Leerlauf "
           f"mit Nachlauf (P50, bei GPU plus CPU Summe der beiden P50), D_Ü = {zahl(d, 2)} s (P50, ohne geplante Pause).", "",
           "* Leerlauf zählt nicht (Rechner läuft ohnehin oder ist für andere frei): "
           "Δc/c ≥ E_Ü / ((P_Last minus P_Leerlauf) × R).",
           "* Rechner nur für diesen Job an, sonst aus: Δc/c ≥ (E_Ü + P_Leerlauf × (D_Ü + T)) / (P_Last × R). "
           "Verschoben wird dann die ganze Leistung (Forschungsbericht 8.1, 8.5).", "",
           "Je verschobener Rechenstunde (R = 1 h):", "",
           "| Systemgrenze | E_Ü | P_Leerlauf | P_Last | Leerlauf zählt nicht | "
           + " | ".join(f"nur für diesen Job, T = {t} h" for t in PAUSEN_H) + " |",
           "|---|---|---|---|---|" + "---|" * len(PAUSEN_H)]
    for name, e, pi, pl in grenzen:
        out.append(f"| {name} | {zahl(e, 0)} J | {zahl(pi)} W | {zahl(pl)} W | "
                   f"{zahl(100 * A.breakeven_leerlauf_zaehlt_nicht(e, pi, pl), 3)} % | "
                   + " | ".join(f"{zahl(100 * A.breakeven_nur_dieser_job(e, d, pi, pl, t))} %" for t in PAUSEN_H) + " |")
    name, e, pi, pl = grenzen[-1]
    out += ["", f"Zum Vergleich ({name}): E_Ü entspricht {zahl(e / (pl - pi))} s Mehrleistung unter Volllast.", "",
            f"Rechner nur für diesen Job an ({name}): Schwelle nach Pausenlänge T und verschobener Rechenzeit R.", "",
            "| Pause T | " + " | ".join(f"R = {r} h" for r in PAUSEN_H) + " |", "|---|" + "---|" * len(PAUSEN_H)]
    for t in PAUSEN_H:
        out.append(f"| {t} h | " + " | ".join(f"{zahl(100 * A.breakeven_nur_dieser_job(e, d, pi, pl, t, r))} %"
                                               for r in PAUSEN_H) + " |")
    out += ["", f"Die Schwelle hängt am Verhältnis T/R. Auf der Diagonale (R = T, etwa Tag und Nacht) liegt sie "
            f"nahe P_Leerlauf / P_Last = {zahl(100 * pi / pl)} %.", "",
            f"Empfindlichkeit ({name}): echte Trainingslast liegt unter der Volllast. Spalten T mit R = 1 h.", "",
            "| Mehrleistung der Last über Leerlauf | Leerlauf zählt nicht | "
            + " | ".join(f"T = {t} h" for t in PAUSEN_H) + f" | R = T = {PAUSEN_H[-1]} h |",
            "|---|---|" + "---|" * (len(PAUSEN_H) + 1)]
    for dp, label in [(x, f"{x} W") for x in (100, 200, 300)] + [(pl - pi, f"{zahl(pl - pi, 0)} W (Volllast)")]:
        last = pi + dp
        out.append(f"| {label} | {zahl(100 * A.breakeven_leerlauf_zaehlt_nicht(e, pi, last), 2)} % | "
                   + " | ".join(f"{zahl(100 * A.breakeven_nur_dieser_job(e, d, pi, last, t), 0)} %" for t in PAUSEN_H)
                   + f" | {zahl(100 * A.breakeven_nur_dieser_job(e, d, pi, last, PAUSEN_H[-1], PAUSEN_H[-1]), 0)} % |")
    return out + ["", "Über 100 % heißt: das Verschieben lohnt sich bei dieser Systemgrenze nie.", ""]


def bild(lauf: Lauf, case: Path, ziel: Path) -> None:
    """Leistungsverlauf eines Pausenfalls mit Phasen, für die Arbeit."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = A.analyse_case(case, lauf.samples, lauf.idle_w)
    control = json.loads((case / "control.json").read_text())
    t0 = A.first(control["history"], "STARTING")
    t1 = A.first(control["history"], "COMPLETED") + 5
    ii = lauf.index(t0 - 3, t1)
    x = [lauf.t[i] - t0 for i in ii]
    # Leistung aus dem Zähler (fein), nicht aus dem träge aktualisierten Leistungswert
    e = [lauf.g[i]["energy_mj"] for i in ii]
    p = [(e[k + 1] - e[k]) / 1000 / (lauf.t[ii[k + 1]] - lauf.t[ii[k]]) for k in range(len(ii) - 1)]
    rapl = [row for row in lauf.samples.rapl_rows if t0 - 3 <= row["utc"] <= t1]
    key = next((k for k in (rapl[0]["rapl_uj"] if rapl else {}) if k.endswith("package-0")), None)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(x[1:], p, color="#1f6feb", lw=1.4, label="GPU-Board (NVML-Zähler)")
    if key:
        cx = [row["utc"] - t0 for row in rapl[1:]]
        cy = [(b["rapl_uj"][key] - a["rapl_uj"][key]) / 1e6 / (b["utc"] - a["utc"]) for a, b in zip(rapl, rapl[1:])]
        ax.plot(cx, cy, color="#d29922", lw=1.0, label="CPU-Paket (RAPL)")
    ax.axhline(lauf.idle_w, color="#6e7781", ls="--", lw=0.9, label=f"GPU-Leerlauf {zahl(lauf.idle_w)} W")
    farben = {"checkpoint": "#8250df", "bestaetigung": "#8250df", "suspend": "#cf222e", "pause": "#6e7781",
              "neustart": "#1a7f37", "anlauf": "#bf8700"}
    for key_, label in A.PAUSE_PHASES:
        w = r["phasen"][key_]
        ax.axvspan(w["start"] - t0, w["ende"] - t0, color=farben[key_], alpha=0.12, lw=0)
        if w["dauer_s"] > 1:
            ax.text((w["start"] + w["ende"]) / 2 - t0, ax.get_ylim()[1] * 0.97, label.split(" (")[0],
                    ha="center", va="top", fontsize=7, rotation=90)
    ax.set_xlabel(f"Sekunden ab Start des Falls {case.name}")
    ax.set_ylabel("Leistung in W")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(ziel, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("laufordner", type=Path)
    parser.add_argument("--gpu", help="UUID oder Index wie bei nvidia-smi -i (Standard: GPU aus messung.json)")
    parser.add_argument("--bild", nargs=2, metavar=("FALLORDNER", "PNG"))
    args = parser.parse_args()
    lauf = Lauf(args.laufordner, args.gpu)
    zeilen = [f"# Tiefenanalyse {lauf.run.name}", "", f"GPU `{lauf.samples.uuid}`.", ""]
    zeilen += datenqualitaet(lauf) + zustaende(lauf)
    phasen_zeilen, pausen = phasen(lauf)
    zeilen += phasen_zeilen + breakeven(lauf, pausen)
    print("\n".join(zeilen))
    if args.bild:
        bild(lauf, Path(args.bild[0]), Path(args.bild[1]))


if __name__ == "__main__":
    main()
