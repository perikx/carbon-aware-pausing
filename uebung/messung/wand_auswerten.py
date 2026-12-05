"""Ganzer PC an der Steckdose: Leistung und Energie je Abschnitt aus wand.jsonl.

Liest aus einem Laufordner (von uni_alles.sh erzeugt):
  wand.jsonl                     Messpunkte von plugwise_logger.py (w_1s etwa einmal pro Sekunde)
  marks.jsonl                    Leerlauf, Testserien, Volllast, train_<lauf>_create
  training/<arm>/events.jsonl    Ende jedes Trainingsarms und Ende des Wartens (Ereignis start)
und schreibt wand.json und hängt einen Abschnitt an zusammenfassung.md an.

Energie: Trapez zwischen aufeinanderfolgenden Messpunkten. Lücken über LUECKE_S
werden nicht überbrückt. abdeckung ist der gemessene Anteil des Abschnitts; unter
100 % ist die Energie eine Untergrenze, mittel_w gilt für die gemessene Zeit.

Lauf mit festen Pausen (ein Pod je Abschnitt): je Pause der Übergang an der Steckdose.
Dazu zählen Checkpoint bis Prozessende, NACHLAUF_S Sekunden danach und der Neustart
vom Anlegen des nächsten Pods bis zu dessen erstem Schritt. Der Rest der Pause ist
der Leerlauf in der Pause. Übergang über Leerlauf = Energie des Übergangs minus
dieser Leerlauf über dieselbe Dauer. Die Schwellen rechnet auswerten.py wie für die GPU.

    python wand_auswerten.py <laufordner>
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from auswerten import breakeven_leerlauf_zaehlt_nicht, breakeven_nur_dieser_job  # noqa: E402

LUECKE_S = 5.0
NACHLAUF_S = 30.0  # nach dem Prozessende, bis die Karte wieder im Leerlauf ist
# Ordner, Marke beim Anlegen des ersten Pods, Name in der Ausgabe
ARME = [("referenz", "train_ref_create", "Immediate (Referenz)"),
        ("start-only", "train_start0_create", "Start-only"),
        ("pausiert", "train_p0_create", "Pausiert bzw. D-vorsichtig")]


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # letzte Zeile nach hartem Abbruch halb geschrieben
    return rows


def punkte(rows: list[dict]) -> list[tuple[float, float]]:
    return sorted((r["utc"], r["w_1s"]) for r in rows
                  if r.get("type") == "sample" and r.get("w_1s") is not None)


def abschnitt(pts: list[tuple[float, float]], von: float, bis: float) -> dict:
    """Energie und mittlere Leistung im Fenster [von, bis]."""
    innen = [(t, w) for t, w in pts if von <= t <= bis]
    joule = gemessen = 0.0
    for (t0, w0), (t1, w1) in zip(innen, innen[1:]):
        if t1 - t0 <= LUECKE_S:
            joule += (w0 + w1) / 2 * (t1 - t0)
            gemessen += t1 - t0
    if innen:  # Ränder: bis zum ersten und ab dem letzten Punkt, wenn nah genug
        for rand, (t, w) in ((innen[0][0] - von, innen[0]), (bis - innen[-1][0], innen[-1])):
            if 0 < rand <= LUECKE_S:
                joule += w * rand
                gemessen += rand
    dauer = bis - von
    return {"von": von, "bis": bis, "dauer_s": round(dauer, 1), "punkte": len(innen),
            "abdeckung": round(gemessen / dauer, 4) if dauer > 0 else None,
            "energie_kwh": round(joule / 3.6e6, 5),
            "mittel_w": round(joule / gemessen, 1) if gemessen > 0 else None}


def fenster(run: Path) -> list[tuple[str, float, float]]:
    """Abschnitte des Laufs mit Anfang und Ende (UTC-Sekunden)."""
    marks = {}
    if (run / "marks.jsonl").exists():
        for m in read_jsonl(run / "marks.jsonl"):
            marks.setdefault(m["mark"], m["utc"])
    out = []
    for name, a, b in (("Leerlauf am Anfang", "idle_start", "idle_end"),
                       ("Leerlauf nach dem Training", "idle2_start", "idle2_end"),
                       ("Volllast", "load_start", "load_end")):
        if a in marks and b in marks:
            out.append((name, marks[a], marks[b]))
    serien = sorted(k for k in marks if k.startswith("series_") and k.endswith("_start"))
    if serien and serien[-1].replace("_start", "_end") in marks:
        out.append(("Testserien des Piloten", marks[serien[0]], marks[serien[-1].replace("_start", "_end")]))
    for ordner, marke, name in ARME:
        events_path = run / "training" / ordner / "events.jsonl"
        if marke not in marks or not events_path.exists():
            continue
        events = read_jsonl(events_path)
        if not events:
            continue
        ende = max(e["utc"] for e in events)
        out.append((f"{name}: gesamt", marks[marke], ende))
        start = next((e["utc"] for e in events if e.get("event") == "start"), None)
        if any(e.get("event") == "carbon_wait" for e in events) and start is not None:
            out.append((f"{name}: Warten auf den Start", marks[marke], start))
            out.append((f"{name}: ab Trainingsstart", start, ende))
    return out


def nach_pod(events: list[dict]) -> list[list[dict]]:
    order, groups = [], {}
    for e in events:
        if e.get("label") not in groups:
            order.append(e.get("label"))
            groups[e.get("label")] = []
        groups[e.get("label")].append(e)
    return [groups[label] for label in order]


def zeit(events: list[dict], name: str) -> float | None:
    return next((e["utc"] for e in events if e.get("event") == name), None)


def median(values: list[float]) -> float | None:
    values = sorted(values)
    if not values:
        return None
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2


def pausen(run: Path, pts: list[tuple[float, float]]) -> dict | None:
    """Übergang, Leerlauf in der Pause und Trainingsleistung des ganzen PCs; None ohne feste Pausen."""
    path = run / "training" / "pausiert" / "events.jsonl"
    if not pts or not path.exists() or not (run / "marks.jsonl").exists():
        return None
    marks = {}
    for m in read_jsonl(run / "marks.jsonl"):
        marks.setdefault(m["mark"], m["utc"])
    pods = nach_pod(read_jsonl(path))
    rows = []
    for k in range(len(pods) - 1):
        begin, ende = zeit(pods[k], "checkpoint_begin"), zeit(pods[k], "exit")
        create, schritt = marks.get(f"train_p{k + 1}_create"), zeit(pods[k + 1], "first_update_done")
        if None in (begin, ende, create, schritt) or create - ende < 2 * NACHLAUF_S:
            continue
        teile = [abschnitt(pts, begin, ende + NACHLAUF_S), abschnitt(pts, create, schritt)]
        ruhe = abschnitt(pts, ende + NACHLAUF_S, create)
        if ruhe["mittel_w"] is None or any(t["mittel_w"] is None for t in teile):
            continue
        dauer = sum(t["dauer_s"] for t in teile)
        energie = sum(t["energie_kwh"] for t in teile) * 3.6e6
        rows.append({"pause": k + 1, "uebergang_s": round(dauer, 1), "uebergang_j": round(energie),
                     "leerlauf_in_pause_w": ruhe["mittel_w"],
                     "uebergang_ueber_leerlauf_j": round(energie - ruhe["mittel_w"] * dauer),
                     "abdeckung": min(t["abdeckung"] for t in teile + [ruhe])})
    if not rows:
        return None
    out = {"nachlauf_s": NACHLAUF_S, "pausen": rows,
           "leerlauf_in_pause_w": round(sum(r["leerlauf_in_pause_w"] for r in rows) / len(rows), 1),
           "uebergang_s": median([r["uebergang_s"] for r in rows]),
           "uebergang_ueber_leerlauf_j": median([r["uebergang_ueber_leerlauf_j"] for r in rows]),
           "training_w": None, "breakeven": []}
    ref_path = run / "training" / "referenz" / "events.jsonl"
    ref = read_jsonl(ref_path) if ref_path.exists() else []
    erster, fertig = zeit(ref, "first_update_done"), zeit(ref, "finished")
    if erster is not None and fertig is not None and fertig > erster:
        out["training_w"] = abschnitt(pts, erster, fertig)["mittel_w"]
    p_ruhe, p_train, e_ue, d_ue = out["leerlauf_in_pause_w"], out["training_w"], out["uebergang_ueber_leerlauf_j"], out["uebergang_s"]
    if p_train is not None and p_train > p_ruhe:
        for hours in (1, 4, 8):
            out["breakeven"].append({
                "pause_h": hours,
                "leerlauf_zaehlt_nicht_je_rechenstunde": breakeven_leerlauf_zaehlt_nicht(e_ue, p_ruhe, p_train),
                "nur_dieser_job_je_rechenstunde": breakeven_nur_dieser_job(e_ue, d_ue, p_ruhe, p_train, hours),
                "nur_dieser_job_r_gleich_t": breakeven_nur_dieser_job(e_ue, d_ue, p_ruhe, p_train, hours, hours)})
    return out


def auswerten(run: Path) -> dict:
    rows = read_jsonl(run / "wand.jsonl")
    header = next((r for r in rows if r.get("type") == "header"), {})
    pts = punkte(rows)
    samples = [r for r in rows if r.get("type") == "sample"]
    ergebnis = {"quelle": "wand.jsonl", "circle": header.get("circle"), "bibliothek": header.get("bibliothek"),
                "messpunkte": len(samples), "ohne_antwort": sum(1 for r in samples if r.get("w_1s") is None),
                "neu_verbunden": sum(1 for r in rows if r.get("event") == "neu_verbunden"),
                "luecke_s": LUECKE_S, "abschnitte": {}}
    if pts:
        ergebnis["abschnitte"]["Ganzer Lauf"] = abschnitt(pts, pts[0][0], pts[-1][0])
    for name, von, bis in fenster(run):
        ergebnis["abschnitte"][name] = abschnitt(pts, von, bis)
    ergebnis["pausen"] = pausen(run, pts)
    return ergebnis


def markdown(e: dict) -> str:
    zeilen = ["", "## Ganzer PC an der Steckdose (Plugwise)", "",
              f"Circle {(e.get('circle') or {}).get('mac', '?')}, {e['messpunkte']} Messpunkte, davon "
              f"{e['ohne_antwort']} ohne Antwort; Lücken über {e['luecke_s']:.0f} s nicht überbrückt. "
              "Ohne Monitore, wenn die an einer anderen Steckdose hängen.", "",
              "| Abschnitt | Dauer | mittlere Leistung | Energie | gemessen |", "|---|---|---|---|---|"]
    for name, a in e["abschnitte"].items():
        w = "–" if a["mittel_w"] is None else f"{a['mittel_w']:.1f} W"
        abdeckung = "–" if a["abdeckung"] is None else f"{a['abdeckung'] * 100:.1f} %"
        zeilen.append(f"| {name} | {a['dauer_s'] / 3600:.2f} h | {w} | {a['energie_kwh']:.3f} kWh | {abdeckung} |")
    p = e.get("pausen")
    if p:
        training = "–" if p["training_w"] is None else f"{p['training_w']:.1f} W"
        zeilen += ["", "### Pausen an der Steckdose", "",
                   f"Ganzer PC im Training (Referenzlauf): {training}. Leerlauf in den Pausen: "
                   f"{p['leerlauf_in_pause_w']:.1f} W. Übergang je Pause (Median): {p['uebergang_s']:.1f} s, "
                   f"{p['uebergang_ueber_leerlauf_j']:.0f} J über diesem Leerlauf. Zum Übergang zählen Checkpoint bis "
                   f"Prozessende, {p['nachlauf_s']:.0f} s Nachlauf und der Neustart bis zum ersten Schritt.", "",
                   "| Pause | Übergang | Energie | Leerlauf in der Pause | Übergang über Leerlauf | gemessen |",
                   "|---|---|---|---|---|---|"]
        for r in p["pausen"]:
            zeilen.append(f"| {r['pause']} | {r['uebergang_s']:.1f} s | {r['uebergang_j']:.0f} J | "
                          f"{r['leerlauf_in_pause_w']:.1f} W | {r['uebergang_ueber_leerlauf_j']:.0f} J | "
                          f"{r['abdeckung'] * 100:.1f} % |")
        if p["breakeven"]:
            zeilen += ["", "Break-even für den ganzen PC, gerechnet wie für die GPU:", "",
                       "| Pause T | Leerlauf zählt nicht, R = 1 h | nur dieser Job, R = 1 h | nur dieser Job, R = T |",
                       "|---|---|---|---|"]
            for b in p["breakeven"]:
                zeilen.append(f"| {b['pause_h']} h | {100 * b['leerlauf_zaehlt_nicht_je_rechenstunde']:.2f} % | "
                              f"{100 * b['nur_dieser_job_je_rechenstunde']:.1f} % | "
                              f"{100 * b['nur_dieser_job_r_gleich_t']:.1f} % |")
    return "\n".join(zeilen) + "\n"


def main() -> None:
    run = Path(sys.argv[1])
    ergebnis = auswerten(run)
    (run / "wand.json").write_text(json.dumps(ergebnis, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    text = markdown(ergebnis)
    with (run / "zusammenfassung.md").open("a", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
