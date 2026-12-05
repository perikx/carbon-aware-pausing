"""Auswertung des Messpilots: Leerlauf, Last, Übergänge pro Pause, Break-even-Einordnung.

Liest aus einem Laufordner (von uni_alles.sh erzeugt):
  samples.jsonl   Messpunkte von sampler.py
  marks.jsonl     Zeitmarken (Leerlauf am Anfang und nach den Serien, Last)
  serien/gpu-*    Serienordner des GPU-Piloten (report.json, Fälle)
und schreibt zusammenfassung.md und messung.json. Läuft auch nachträglich
auf archivierten Rohdaten.

Energie über ein Zeitfenster = Differenz des NVML-Energiezählers, an den
Fenstergrenzen linear interpoliert. Ohne Zähler: Trapezintegration der Leistung.
RAPL-Zähler (CPU) werden genauso an den Fenstergrenzen interpoliert.
"Über Leerlauf" zieht P_Leerlauf mal Dauer ab.

Perzentile: P50 ist überall der Median (statistics.median), alle anderen
Perzentile nach Nearest Rank (perzentil(), Rang ceil(q·n)). tiefenanalyse.py
und lastprofil.py benutzen dieselben Funktionen.

    python auswerten.py <laufordner>
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
import json
import math
from pathlib import Path
import statistics
import sys

MAX_GAP_S = 5.0
MIN_N_FUER_P95 = 20
PAUSE_PHASES = [
    ("checkpoint", "Checkpoint schreiben und prüfen"),
    ("bestaetigung", "Checkpoint fertig bis ACCEPTED"),
    ("suspend", "Suspend bis alter Pod beendet"),
    ("pause", "geplante Pause (1 s), darin Nachlauf in P0"),
    ("neustart", "neuer Pod bis Checkpoint geladen"),
    ("anlauf", "geladen bis erstes Update"),
]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # abgeschnittene letzte Zeile nach Abbruch
    return rows


def perzentil(values, q: float):
    """Perzentil nach Nearest Rank: Wert an Rang ceil(q·n) der sortierten Werte (0 < q <= 1).

    Mit n = 10 ist P90 der neunte Wert, nicht das Maximum. Der kleine Abzug
    fängt Rundung ab (0,1 · 30 ergibt in Gleitkomma 3,0000000000000004)."""
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    rang = min(len(values), max(1, math.ceil(q * len(values) - 1e-9)))
    return values[rang - 1]


def lesefehler(rows: list[dict]) -> int:
    """Messpunkte, bei denen das Lesen der GPU fehlschlug.

    sampler.py schreibt solche Punkte mit "error" und leerer GPU-Liste. Darum
    hier über alle Messpunkte zählen, bevor leere GPU-Listen aussortiert werden."""
    return sum(1 for r in rows if r.get("type") == "sample" and ("error" in r or not r.get("gpu")))


def gpu_liste(rows: list[dict]) -> list[str]:
    """UUIDs aller GPUs in NVML-Reihenfolge (= Index von nvidia-smi -i)."""
    header = next((r for r in rows if r.get("type") == "header"), {})
    if header.get("gpus"):
        return [u for u in header["gpus"] if u]
    sample = next((r for r in rows if r.get("type") == "sample" and r.get("gpu")), None)
    return [g.get("uuid") for g in sample["gpu"] if g.get("uuid")] if sample else []


def gpu_waehlen(rows: list[dict], wahl: str | None) -> str | None:
    """UUID der auszuwertenden GPU. wahl: UUID oder Index wie bei nvidia-smi -i;
    ohne wahl die erste GPU. Unbekannte Angabe: Abbruch mit Liste der GPUs."""
    gpus = gpu_liste(rows)
    if wahl is None:
        return gpus[0] if gpus else None
    if wahl.isdigit() and int(wahl) < len(gpus):
        return gpus[int(wahl)]
    treffer = [u for u in gpus if u.lower() == wahl.lower()]
    if not treffer:
        raise SystemExit(f"GPU {wahl!r} nicht in den Messdaten, vorhanden: "
                         + ", ".join(f"{i} = {u}" for i, u in enumerate(gpus)))
    return treffer[0]


def interpoliere(ts: list[float], values: list, t: float):
    """Wert zur Zeit t aus den Nachbarpunkten; None bei Lücke, fehlendem Wert oder t außerhalb."""
    if not ts or t < ts[0] or t > ts[-1]:
        return None
    lo = min(bisect_right(ts, t) - 1, max(len(ts) - 2, 0))  # letzter Punkt mit ts[lo] <= t
    hi = min(lo + 1, len(ts) - 1)
    a, b = values[lo], values[hi]
    if a is None or b is None or ts[hi] - ts[lo] > MAX_GAP_S:
        return None
    if ts[hi] == ts[lo]:
        return a
    return a + (b - a) * (t - ts[lo]) / (ts[hi] - ts[lo])


def breakeven_leerlauf_zaehlt_nicht(e_uebergang_j, p_leerlauf_w, p_last_w, rechnen_h=1.0):
    """Mindest-Δc/c, wenn der Rechner ohnehin läuft oder in der Pause für andere frei ist.

    Dem Job gehört dann nur die Mehrenergie über Leerlauf. Verschoben werden
    (P_Last − P_Leerlauf) · R, zusätzlich kostet nur der Übergang über Leerlauf:
        Δc/c ≥ E_Ü / ((P_Last − P_Leerlauf) · R).
    None, wenn die Last nicht über dem Leerlauf liegt."""
    verschoben = (p_last_w - p_leerlauf_w) * rechnen_h * 3600
    return e_uebergang_j / verschoben if verschoben > 0 else None


def breakeven_nur_dieser_job(e_uebergang_j, d_uebergang_s, p_leerlauf_w, p_last_w, pause_h, rechnen_h=1.0):
    """Mindest-Δc/c, wenn der Rechner nur für diesen Job an ist und sonst aus wäre.

    Ohne Pause: R Stunden mit P_Last zur schmutzigen Zeit, danach ist der Rechner aus.
    Mit Pause: Übergang (E_Ü über Leerlauf plus P_Leerlauf · D_Ü), Pause der Länge T
    im Leerlauf (P_Leerlauf · T), dann R Stunden mit P_Last zur sauberen Zeit.
    Verschoben wird also die ganze Leistung P_Last · R (ganzer Rechner,
    Δc_min = C_overhead / E_shifted):
        Δc/c ≥ (E_Ü + P_Leerlauf · (D_Ü + T)) / (P_Last · R).
    Die Schwelle wächst mit T/R; für R ≈ T und kurze Übergänge geht sie gegen
    P_Leerlauf / P_Last. Näherung: Übergang und Leerlauf mit derselben Intensität c."""
    verschoben = p_last_w * rechnen_h * 3600
    if verschoben <= 0:
        return None
    return (e_uebergang_j + p_leerlauf_w * (d_uebergang_s + pause_h * 3600)) / verschoben


class Samples:
    def __init__(self, rows: list[dict], uuid: str | None):
        self.header = next((r for r in rows if r.get("type") == "header"), {})
        self.interval = float(self.header.get("interval_s") or 0.2)
        self.fehler = lesefehler(rows)
        samples = [r for r in rows if r.get("type") == "sample" and r.get("gpu")]
        if uuid is None and samples:
            uuid = samples[0]["gpu"][0]["uuid"]
        self.uuid = uuid
        self.alle_gpus = {(d.get("uuid") or "").lower() for s in samples for d in s["gpu"]} - {""}
        self.t, self.p, self.e, self.g = [], [], [], []
        for s in samples:
            g = next((d for d in s["gpu"] if (d.get("uuid") or "").lower() == (uuid or "").lower()), None)
            if g is None:
                continue
            self.t.append(s["utc"])
            self.p.append(g.get("power_w"))
            self.e.append(g.get("energy_mj"))
            self.g.append(g)
        self.rapl_rows = [r for r in rows if r.get("type") == "sample" and r.get("rapl_uj")]
        self.rapl_max = self.header.get("rapl_max_uj", {})
        # Je RAPL-Domäne: Zeiten und aufsummierter Zähler (µJ) mit herausgerechneten Überläufen.
        self.rapl = {}
        for name in dict.fromkeys(k for r in self.rapl_rows for k in r["rapl_uj"]):
            ts, kum, letzter, summe = [], [], None, 0
            for r in self.rapl_rows:
                ts.append(r["utc"])
                wert = r["rapl_uj"].get(name)
                if wert is None:
                    kum.append(None)
                    continue
                if letzter is not None:
                    diff = wert - letzter
                    if diff < 0:  # Zählerüberlauf
                        diff += self.rapl_max.get(name, 0)
                    summe += diff
                letzter = wert
                kum.append(summe)
            self.rapl[name] = (ts, kum)

    def _interp(self, values, t):
        """Wert zur Zeit t aus den Nachbarpunkten; None bei Lücke oder fehlendem Wert."""
        return interpoliere(self.t, values, t)

    def leistung_integral_j(self, t0: float, t1: float) -> float | None:
        """Trapez über die Leistungswerte, an den Fenstergrenzen interpoliert."""
        if t1 <= t0:
            return None
        points = [(t0, self._interp(self.p, t0))]
        points += [(t, p) for t, p in zip(self.t, self.p) if t0 < t < t1]
        points.append((t1, self._interp(self.p, t1)))
        if any(p is None for _, p in points):
            return None
        if any(b[0] - a[0] > MAX_GAP_S for a, b in zip(points, points[1:])):
            return None
        return sum((a[1] + b[1]) / 2 * (b[0] - a[0]) for a, b in zip(points, points[1:]))

    def energy_j(self, t0: float, t1: float) -> float | None:
        """GPU-Energie im Fenster aus den Leistungswerten; der Zähler nur, wenn sie fehlen.

        Der NVML-Energiezähler bucht nach langer Last verspätet nach: Auf der RTX 5090
        (Treiber 615.71.09, Lauf vom 16.10.2026) zählte er in Pausen und Leerlauf nach dem
        Training 50 bis 90 W, während Leistungswert, P8, Lüfter aus und fallende Temperatur
        rund 21 W zeigen. Über den ganzen Lauf stimmen beide auf 1 % überein."""
        e = self.leistung_integral_j(t0, t1)
        return e if e is not None else self.zaehler_j(t0, t1)

    def zaehler_j(self, t0: float, t1: float) -> float | None:
        """GPU-Energie im Fenster laut NVML-Energiezähler (nur zum Gegenprüfen)."""
        if t1 <= t0:
            return None
        e0, e1 = self._interp(self.e, t0), self._interp(self.e, t1)
        return (e1 - e0) / 1000 if e0 is not None and e1 is not None and e1 >= e0 else None

    def rapl_j(self, t0: float, t1: float) -> dict | None:
        """Energie und mittlere Leistung je RAPL-Domäne im Fenster [t0, t1].

        Die Zählerstände werden an beiden Fenstergrenzen linear interpoliert, so
        passen Energie und Fensterdauer zusammen (vorher fehlte bis zu ein
        Abtastintervall je Rand, der Abzug P_Leerlauf mal Dauer galt aber fürs
        ganze Fenster). None je Domäne bei Lücke, Lesefehler im Fenster oder
        Fenster außerhalb der Messung."""
        if t1 <= t0:
            return None
        result = {}
        for name, (ts, kum) in self.rapl.items():
            e0, e1 = interpoliere(ts, kum, t0), interpoliere(ts, kum, t1)
            if e0 is None or e1 is None:
                continue
            if any(k is None for k in kum[bisect_left(ts, t0):bisect_right(ts, t1)]):
                continue
            energie = (e1 - e0) / 1e6
            result[name] = {"energie_j": energie, "leistung_w": energie / (t1 - t0)}
        return result or None


def window(samples: Samples, t0: float, t1: float, idle_w: float | None) -> dict:
    e = samples.energy_j(t0, t1)
    d = t1 - t0
    z = samples.zaehler_j(t0, t1)
    out = {"start": t0, "ende": t1, "dauer_s": d, "gpu_energie_j": e,
           "gpu_leistung_w": e / d if e is not None and d > 0 else None,
           "zaehler_leistung_w": z / d if z is not None and d > 0 else None,
           "unter_aufloesung": d < 2 * samples.interval}
    out["gpu_energie_ueber_leerlauf_j"] = e - idle_w * d if e is not None and idle_w is not None else None
    out["rapl"] = samples.rapl_j(t0, t1)
    out["cpu_paket_energie_j"] = paket_j(out["rapl"])
    return out


def paket_j(rapl: dict | None) -> float | None:
    """Summe der CPU-Pakete (intel-rapl:N:package-N); Unterdomänen wie core stecken schon darin."""
    pakete = [v["energie_j"] for k, v in (rapl or {}).items()
              if k.count(":") == 2 and k.split(":")[-1].startswith("package")]
    return sum(pakete) if pakete else None


def first(history: list[dict], state: str, after: float = -math.inf) -> float | None:
    return next((h["at"] for h in history if h["to"] == state and h["at"] >= after), None)


def analyse_case(case: Path, samples: Samples, idle_w: float | None) -> dict | None:
    control = case / "control.json"
    if not control.exists():
        return None
    s = json.loads(control.read_text(encoding="utf-8"))
    h = s.get("history", [])
    if s.get("phase") != "COMPLETED" or not s.get("attempts"):
        return {"fall": case.name, "status": s.get("phase")}
    w1 = read_jsonl(case / f"worker-{s['attempts'][0]['uid']}.jsonl")
    updates1 = [e["utc"] for e in w1 if e["event"] == "update"]
    started = first(h, "STARTING")
    result = {"fall": case.name, "status": "COMPLETED", "pause_at": s.get("pause_at"),
              "gesamt_s": first(h, "COMPLETED") - started,
              "start_bis_erstes_update_s": updates1[0] - started if updates1 else None}
    if s.get("pause_at") is None or len(s["attempts"]) < 2:
        return result
    w2 = read_jsonl(case / f"worker-{s['attempts'][1]['uid']}.jsonl")
    begin = next(e["utc"] for e in w1 if e["event"] == "checkpoint_begin")
    committed = next(e["utc"] for e in w1 if e["event"] == "checkpoint_committed")
    restored = next(e["utc"] for e in w2 if e["event"] == "restored")
    upd2 = next(e["utc"] for e in w2 if e["event"] == "update")
    accepted = first(h, "ACCEPTED", begin)
    suspended = first(h, "SUSPENDED", accepted)
    resuming = first(h, "RESUMING", suspended)
    bounds = {"checkpoint": (begin, committed), "bestaetigung": (committed, accepted),
              "suspend": (accepted, suspended), "pause": (suspended, resuming),
              "neustart": (resuming, restored), "anlauf": (restored, upd2)}
    result["phasen"] = {k: window(samples, a, b, idle_w) for k, (a, b) in bounds.items()}
    vor, nach = window(samples, begin, suspended, idle_w), window(samples, resuming, upd2, idle_w)
    over = {"dauer_s": vor["dauer_s"] + nach["dauer_s"]}
    for key in ("gpu_energie_j", "gpu_energie_ueber_leerlauf_j"):
        over[key] = vor[key] + nach[key] if vor[key] is not None and nach[key] is not None else None
    result["uebergaenge_ohne_pause"] = over
    # Nachlauf: Nach dem Ende des alten Pods bleibt die Karte noch in P0. Das fällt bei
    # jeder Pause an, auch bei einer langen. Seine Energie über Leerlauf zählt darum zum
    # Übergang; die Dauer der geplanten Pause zählt dagegen zur Pause T selbst.
    tail = result["phasen"]["pause"]
    e_over, e_tail = over["gpu_energie_ueber_leerlauf_j"], tail["gpu_energie_ueber_leerlauf_j"]
    result["uebergang_mit_nachlauf"] = {
        "dauer_s": over["dauer_s"], "nachlauf_s": tail["dauer_s"], "nachlauf_ueber_leerlauf_j": e_tail,
        "gpu_energie_ueber_leerlauf_j": e_over + e_tail if e_over is not None and e_tail is not None else None}
    return result


def stats(values: list) -> dict | None:
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    out = {"n": len(values), "p50": statistics.median(values), "min": values[0], "max": values[-1]}
    if len(values) >= MIN_N_FUER_P95:
        out["p95"] = perzentil(values, 0.95)
    return out


def fmt(value, digits=2, unit=""):
    if value is None:
        return "fehlt"
    return f"{value:.{digits}f}".replace(".", ",") + (f" {unit}" if unit else "")


def gestoert(mark: dict, start_mark: str) -> bool:
    """Leerlauffenster, in dem uni_alles.sh fremde GPU-Prozesse gesehen hat (Marke <name>_gestoert).
    Solche Fenster fließen nicht in den Leerlaufwert ein."""
    return start_mark.removesuffix("_start") + "_gestoert" in mark


def serien_gpu(series_dirs: list[Path]) -> str | None:
    """Die eine GPU aller Serien. Verschiedene UUIDs brechen ab, statt Übergänge
    einer GPU mit den Messwerten einer anderen auszuwerten."""
    uuids = {}
    for sd in series_dirs:
        report = json.loads((sd / "report.json").read_text(encoding="utf-8"))
        found = report.get("probe", {}).get("profile", {}).get("gpu", {}).get("uuid")
        if found:
            uuids.setdefault(found.lower(), found)
    if len(uuids) > 1:
        raise SystemExit("Serien liefen auf verschiedenen GPUs (" + ", ".join(sorted(uuids.values()))
                         + "); bitte je GPU einen eigenen Laufordner auswerten")
    return next(iter(uuids.values()), None)


def main() -> None:
    run = Path(sys.argv[1])
    mark = {m["mark"]: m["utc"] for m in read_jsonl(run / "marks.jsonl")}
    series_dirs = sorted((run / "serien").glob("gpu-*")) if (run / "serien").exists() else []
    uuid = serien_gpu(series_dirs)
    samples = Samples(read_jsonl(run / "samples.jsonl"), uuid)

    out = {"laufordner": str(run), "messmethode": samples.header.get("method"),
           "abtastintervall_s": samples.interval, "gpu": samples.uuid, "treiber": samples.header.get("driver"),
           "messpunkte": len(samples.t), "lesefehler": samples.fehler,
           "systemgrenze": "GPU-Board (NVML); CPU nur falls RAPL lesbar; kein Ganzrechner-Wert"}
    windows = {}
    for name, a, b in (("leerlauf_anfang", "idle_start", "idle_end"),
                       ("leerlauf_nach_serien", "idle2_start", "idle2_end"),
                       ("last", "load_start", "load_end")):
        if a in mark and b in mark:
            windows[name] = window(samples, mark[a], mark[b], None)
            windows[name]["rapl"] = samples.rapl_j(mark[a], mark[b])
            windows[name]["gestoert"] = name != "last" and gestoert(mark, a)
    if "last" in windows and len(samples.alle_gpus) > 1:
        # Der Lastpod ist an keine GPU-UUID gebunden: Auf einem Rechner mit mehreren
        # GPUs ist nicht belegt, dass er auf der ausgewerteten GPU lief.
        windows["last"]["gpu_leistung_w"] = None
        windows["last"]["hinweis"] = (f"{len(samples.alle_gpus)} GPUs im Rechner, Lastpod nicht an "
                                      f"{samples.uuid} gebunden: Lastfenster nicht zuordenbar")
    out.update(windows)
    idle_values = [windows[k]["gpu_leistung_w"] for k in ("leerlauf_anfang", "leerlauf_nach_serien")
                   if k in windows and windows[k]["gpu_leistung_w"] is not None and not windows[k]["gestoert"]]
    idle_w = statistics.mean(idle_values) if idle_values else None
    load_w = windows.get("last", {}).get("gpu_leistung_w")
    out["leerlauf_w_mittel"] = idle_w

    series, cases = [], []
    for sd in series_dirs:
        report = json.loads((sd / "report.json").read_text(encoding="utf-8"))
        series.append({"serie": sd.name, "status": report.get("status"),
                       "aufraeumen": report.get("cleanup", {}).get("status"),
                       "faelle_bestanden": sum(c.get("status") == "passed" for c in report.get("cases", [])),
                       "fehler": report.get("error")})
        for case in sorted(p for p in sd.iterdir() if p.is_dir()):
            c = analyse_case(case, samples, idle_w)
            if c:
                c["serie"] = sd.name
                cases.append(c)
    out["serien"], out["faelle"] = series, cases

    normal = [c for c in cases if c.get("uebergaenge_ohne_pause") and c["fall"] != "controller-crash"]
    crash = [c for c in cases if c.get("uebergaenge_ohne_pause") and c["fall"] == "controller-crash"]
    agg = {"uebergang_dauer_s": stats([c["uebergaenge_ohne_pause"]["dauer_s"] for c in normal]),
           "uebergang_gpu_energie_j": stats([c["uebergaenge_ohne_pause"]["gpu_energie_j"] for c in normal]),
           "uebergang_ueber_leerlauf_j": stats([c["uebergaenge_ohne_pause"]["gpu_energie_ueber_leerlauf_j"] for c in normal]),
           "uebergang_mit_nachlauf_ueber_leerlauf_j": stats(
               [c["uebergang_mit_nachlauf"]["gpu_energie_ueber_leerlauf_j"] for c in normal])}
    for key, _ in PAUSE_PHASES:
        agg[f"{key}_dauer_s"] = stats([c["phasen"][key]["dauer_s"] for c in normal])
        agg[f"{key}_ueber_leerlauf_j"] = stats([c["phasen"][key]["gpu_energie_ueber_leerlauf_j"] for c in normal])
        agg[f"{key}_unter_aufloesung"] = any(c["phasen"][key]["unter_aufloesung"] for c in normal)
    agg["start_bis_erstes_update_s"] = stats([c.get("start_bis_erstes_update_s") for c in cases])
    out["aggregat_pausen_ohne_crashfall"] = agg

    # Break-even mit dem Übergang einschließlich Nachlauf (P50) und seiner Dauer ohne geplante Pause (P50).
    e_trans = (agg["uebergang_mit_nachlauf_ueber_leerlauf_j"] or {}).get("p50")
    d_trans = (agg["uebergang_dauer_s"] or {}).get("p50")
    breakeven = []
    if e_trans is not None and d_trans is not None and idle_w is not None and load_w is not None and load_w > idle_w:
        for hours in (1, 4, 8):
            breakeven.append({
                "pause_h": hours,
                "leerlauf_zaehlt_nicht_je_rechenstunde": breakeven_leerlauf_zaehlt_nicht(e_trans, idle_w, load_w),
                "nur_dieser_job_je_rechenstunde": breakeven_nur_dieser_job(e_trans, d_trans, idle_w, load_w, hours),
                "nur_dieser_job_r_gleich_t": breakeven_nur_dieser_job(e_trans, d_trans, idle_w, load_w, hours, hours)})
    out["breakeven_eingaben"] = {"e_uebergang_j": e_trans, "d_uebergang_s": d_trans,
                                 "p_leerlauf_w": idle_w, "p_last_w": load_w}
    out["breakeven_relativ"] = breakeven
    (run / "messung.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    n = len(normal)
    spread = "P95" if n >= MIN_N_FUER_P95 else "Max"
    md = ["# Messpilot: Ergebnis", "",
          f"Laufordner `{run.name}`, Messmethode {out['messmethode']} alle {fmt(samples.interval, 1, 's')}, "
          f"GPU `{samples.uuid}`, Treiber {out['treiber']}. "
          f"{len(samples.t)} Messpunkte, Lesefehler: {samples.fehler}.",
          f"Systemgrenze: {out['systemgrenze']}.", "", "## Testserien (GPU-Pilot)", "",
          "| Serie | Status | Fälle bestanden | Aufräumen |", "|---|---|---|---|"]
    md += [f"| {s['serie'][:16]} | {s['status']} | {s['faelle_bestanden']} von 7 | {s['aufraeumen']} |" for s in series]
    if not series:
        md.append("| keine | | | |")
    md += ["", "## Leistung (GPU-Board)", "", "| Zustand | Dauer | mittlere GPU-Leistung | CPU (RAPL) |", "|---|---|---|---|"]
    for name, label in (("leerlauf_anfang", "Leerlauf am Anfang"), ("leerlauf_nach_serien", "Leerlauf nach den Serien"),
                        ("last", "Volllast (synthetisch, Matrixmultiplikation)")):
        w = windows.get(name)
        if w:
            rapl = ", ".join(f"{k.split(':')[-1]} {fmt(v['leistung_w'], 1, 'W')}" for k, v in (w.get("rapl") or {}).items()) or "nicht lesbar"
            hinweis = " (fremde GPU-Prozesse, nicht verwendet)" if w.get("gestoert") else ""
            md.append(f"| {label}{hinweis} | {fmt(w['dauer_s'], 0, 's')} | {fmt(w['gpu_leistung_w'], 1, 'W')} | {rapl} |")
        else:
            md.append(f"| {label} | nicht gemessen | | |")
    md += ["", f"Leerlauf für alle Abzüge: Mittel beider Fenster = {fmt(idle_w, 1, 'W')}. "
           "Ein Unterschied zwischen den Fenstern zeigt Drift (Wärme, Bildschirm, Hintergrund)."]
    zaehler = [(label, windows[name]) for name, label in (("leerlauf_anfang", "Leerlauf am Anfang"),
                                                          ("leerlauf_nach_serien", "Leerlauf nach den Serien"))
               if name in windows and windows[name].get("zaehler_leistung_w") is not None]
    if zaehler:
        md += ["", "Energien aus den Leistungswerten (Trapez). Der NVML-Energiezähler zum Vergleich: " +
               ", ".join(f"{label} {fmt(w['zaehler_leistung_w'], 1, 'W')}" for label, w in zaehler) +
               " (weicht er nach Last stark ab, bucht er verspätet nach)."]
    md += ["", f"## Übergänge einer Pause (n = {n} Pausen, ohne Crashfall)", "",
           f"| Phase | Dauer P50 | Dauer {spread} | GPU-Energie über Leerlauf P50 |", "|---|---|---|---|"]
    for key, label in PAUSE_PHASES:
        d, e = agg[f"{key}_dauer_s"], agg[f"{key}_ueber_leerlauf_j"]
        energy = "unter Auflösung" if agg[f"{key}_unter_aufloesung"] else fmt(e and e["p50"], 1, "J")
        md.append(f"| {label} | {fmt(d and d['p50'], 2, 's')} | {fmt(d and d.get(spread.lower()), 2, 's')} | {energy} |")
    d, e, g = agg["uebergang_dauer_s"], agg["uebergang_ueber_leerlauf_j"], agg["uebergang_gpu_energie_j"]
    en = agg["uebergang_mit_nachlauf_ueber_leerlauf_j"]
    md.append(f"| **alle Übergänge ohne geplante Pause** | **{fmt(d and d['p50'], 2, 's')}** | "
              f"**{fmt(d and d.get(spread.lower()), 2, 's')}** | **{fmt(e and e['p50'], 1, 'J')}** |")
    md.append(f"| **Übergang mit Nachlauf (für den Break-even)** | **{fmt(d and d['p50'], 2, 's')}** | "
              f"**{fmt(d and d.get(spread.lower()), 2, 's')}** | **{fmt(en and en['p50'], 1, 'J')}** |")
    md += ["", "Die fetten Zeilen sind P50 der Summen je Pause, nicht die Summe der Spalte. "
           "Nachlauf: Nach dem Ende des alten Pods braucht die Karte noch einige Sekunden, bis sie den Leerlauf (P8) erreicht. "
           "Darum zählt die Energie über Leerlauf aus der geplanten Pause zum Übergang (letzte Zeile), "
           "ihre Dauer aber zur Pause T. "
           f"GPU-Energie gesamt in den Übergängen ohne geplante Pause (P50): {fmt(g and g['p50'], 1, 'J')}. "
           f"Pod-Start bis zum ersten Trainingsschritt (P50, alle Fälle): "
           f"{fmt(agg['start_bis_erstes_update_s'] and agg['start_bis_erstes_update_s']['p50'], 2, 's')}. "
           f"Bei n unter {MIN_N_FUER_P95} steht statt P95 das Maximum."]
    for c in crash:
        o, mit = c["uebergaenge_ohne_pause"], c["uebergang_mit_nachlauf"]
        md += ["", f"Crashfall in {c['serie'][:16]} (Controller stirbt nach ACCEPTED): Übergänge "
               f"{fmt(o['dauer_s'], 2, 's')}, über Leerlauf {fmt(o['gpu_energie_ueber_leerlauf_j'], 1, 'J')}, "
               f"mit Nachlauf {fmt(mit['gpu_energie_ueber_leerlauf_j'], 1, 'J')}."]
    if breakeven:
        p_ratio = idle_w / load_w
        md += ["", "## Einordnung für den Break-even (Illustration, nur GPU-Board)", "",
               "Mindestens nötiger relativer Unterschied Δc/c der CO2-Intensität, damit sich eine Pause der "
               "Länge T lohnt, die R Stunden Rechnen in eine sauberere Zeit verschiebt. Eingaben: "
               f"E_Ü = {fmt(e_trans, 1, 'J')} über Leerlauf je Pause (P50, mit Nachlauf), "
               f"D_Ü = {fmt(d_trans, 2, 's')}, P_Leerlauf = {fmt(idle_w, 1, 'W')}, "
               f"P_Last = {fmt(load_w, 1, 'W')} (synthetische Volllast).", "",
               "| Pause T | Leerlauf zählt nicht (Rechner läuft ohnehin oder ist für andere frei), R = 1 h | "
               "Rechner nur für diesen Job an, sonst aus, R = 1 h | Rechner nur für diesen Job an, sonst aus, R = T |",
               "|---|---|---|---|"]
        for b in breakeven:
            md.append(f"| {b['pause_h']} h | {fmt(100 * b['leerlauf_zaehlt_nicht_je_rechenstunde'], 2, '%')} | "
                      f"{fmt(100 * b['nur_dieser_job_je_rechenstunde'], 1, '%')} | "
                      f"{fmt(100 * b['nur_dieser_job_r_gleich_t'], 1, '%')} |")
        md += ["", "Formeln: Leerlauf zählt nicht: Δc/c ≥ E_Ü / ((P_Last minus P_Leerlauf) × R). "
               "Rechner nur für diesen Job an: Δc/c ≥ (E_Ü + P_Leerlauf × (D_Ü + T)) / (P_Last × R), "
               "denn verschoben wird dann die ganze Leistung, und Übergang und Pause kosten den vollen Leerlauf. "
               "Diese Schwelle wächst mit T/R: Je verschobener Rechenstunde (R = 1 h) steigt sie mit der Pause, "
               "verschiebt eine Pause aber ungefähr so viel Rechenzeit, wie sie dauert (R = T, etwa Tag und Nacht), "
               f"liegt sie bei etwa P_Leerlauf / P_Last = {fmt(100 * p_ratio, 1, '%')}. "
               "Über 100 % heißt: lohnt sich nie. Volllast ist eine obere Schranke, echtes Training zieht "
               "weniger, die Schwellen liegen also eher höher. Näherung: gleiche CO2-Intensität für Übergang "
               "und Leerlauf. Welche Spalte gilt, hängt von der Systemgrenze ab."]
    md += ["", "## Grenzen", "",
           "* Nur GPU-Board (und CPU, falls RAPL lesbar). Netzteil, Mainboard, Lüfter und Speicher fehlen; "
           "Übergänge sind CPU- und IO-lastig, ihr Gesamtaufwand ist also unterschätzt.",
           "* Spielzeug-Workload: misst die festen Kosten von Kubernetes und Prozessstart, nicht große "
           "Checkpoints. Kein Rework, weil genau an einer Schrittgrenze pausiert wird.",
           "* Die geplante Pause dauert nur 1 s: Die GPU erreicht dazwischen nie wieder den Leerlauf.",
           "* Die Phase \"neuer Pod bis Checkpoint geladen\" enthält Prüfschritte des Piloten (GPU-Attestierung).",
           "* Phasen kürzer als zwei Abtastintervalle sind als \"unter Auflösung\" markiert."]
    (run / "zusammenfassung.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
