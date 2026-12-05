"""Auswertung des echten Trainings im Messlauf (ResNet-18 auf CIFAR-10 oder GPT-2 small
auf WikiText-103; beide Jobs schreiben dieselben Ereignisse).

Liest aus einem Laufordner (von uni_alles.sh erzeugt):
  samples.jsonl                  Messpunkte von sampler.py
  marks.jsonl                    Leerlauf-Marken und train_<lauf>_create (Pod angelegt)
  training/referenz/events.jsonl durchgehender Lauf
  training/pausiert/events.jsonl derselbe Lauf mit Pausen, ein Pod je Abschnitt
  training/vergleich.json        bitgleich? (resnet_cifar.py oder gpt2_wikitext.py compare)
und schreibt training.json und hängt einen Abschnitt an zusammenfassung.md an.

Je Pause k (Pod k endet nach dem Checkpoint, Pod k+1 setzt fort):
  checkpoint   checkpoint_begin bis checkpoint_committed (Pod k)
  pause        exit von Pod k bis Pod k+1 angelegt; darin der Nachlauf, bis die Karte in P8 ist
  kubernetes   Pod k+1 angelegt bis Python-Prozess startet (Planen, Container starten)
  laden        Prozessstart bis Daten auf der GPU (Import von torch, CIFAR lesen)
  restore      Daten geladen bis Checkpoint geladen
  anlauf       Checkpoint geladen bis erster Schritt fertig
Übergang E_Ü = Energie über Leerlauf von checkpoint, kubernetes, laden, restore, anlauf
plus die der ersten 30 s der Pause (Nachlauf). Zusätzlich steht der Übergang mit der
ganzen Pause als Nachlauf da (Tabellen 7.3 und A.1 der Arbeit, feste Pausen von 600 s).
Zum Gegenprüfen: Energie aller Pods des pausierten Laufs minus Energie des Referenzlaufs,
jeweils ab Pod angelegt.

    python training_auswerten.py <laufordner>
"""
from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from auswerten import (Samples, breakeven_leerlauf_zaehlt_nicht, breakeven_nur_dieser_job,  # noqa: E402
                       fmt, gestoert, read_jsonl, stats, window)

NACHLAUF_S = 30.0  # wie wand_auswerten.py: nach dem Prozessende, bis die Karte wieder im Leerlauf ist

PHASEN = [("checkpoint", "Checkpoint schreiben"),
          ("kubernetes", "Pod angelegt bis Prozessstart"),
          ("laden", "Prozessstart bis Daten auf der GPU"),
          ("restore", "Checkpoint laden"),
          ("anlauf", "geladen bis erster Schritt fertig")]


def by_label(events: list[dict]) -> list[list[dict]]:
    """Ereignisse je Pod in der Reihenfolge der Pods."""
    order, groups = [], {}
    for e in events:
        if e["label"] not in groups:
            order.append(e["label"])
            groups[e["label"]] = []
        groups[e["label"]].append(e)
    return [groups[label] for label in order]


def ev(events: list[dict], name: str) -> dict | None:
    return next((e for e in events if e["event"] == name), None)


def lauf_energie(samples: Samples, create: float | None, pod: list[dict], idle_w) -> dict | None:
    end = ev(pod, "exit")
    if create is None or end is None:
        return None
    return window(samples, create, end["utc"], idle_w)


def summe(windows: list[dict | None], key: str):
    values = [w[key] if w else None for w in windows]
    return None if not values or any(v is None for v in values) else sum(values)


def vergleichsarme(train: Path, samples: Samples, mark: dict, idle_w) -> dict:
    """Whole arm energy includes initial waiting, Pod startup, pauses and evaluation."""
    plan = json.loads((train / "plan.json").read_text(encoding="utf-8")) if (train / "plan.json").exists() else {}
    arms = {}
    for name, folder, marker, comparison in (
            ("immediate", "referenz", "train_ref_create", None),
            ("start-only", "start-only", "train_start0_create", "vergleich-start-only.json"),
            ("d-vorsichtig", "pausiert", "train_p0_create", "vergleich.json")):
        rows = read_jsonl(train / folder / "events.jsonl")
        contract = plan.get("arme", {}).get(name, {})
        state_path = train / folder / "carbon-state.json"
        if not rows and not contract:
            continue
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
        released = contract.get("freigabe", mark.get(marker))
        finished = ev(rows, "finished")
        exits = [e["utc"] for e in rows if e["event"] == "exit"]
        end = max(exits) if exits else None
        deadline = contract.get("deadline")
        compare_path = train / comparison if comparison else None
        comparison_result = json.loads(compare_path.read_text(encoding="utf-8")) if compare_path and compare_path.exists() else None
        pause = state.get("pause") or {}
        arms[name] = {
            "freigabe": released, "deadline": deadline, "fertig": finished is not None,
            "deadline_eingehalten": (finished["utc"] <= deadline) if finished and deadline is not None else None,
            "bitgleich_zur_referenz": comparison_result.get("identisch") if comparison_result else None,
            "pausen": int(bool(pause.get("checkpoint_sha256")) and not pause.get("aborted")),
            "forecast_entscheidungen": len(state.get("decisions", [])),
            "forecast_nicht_verfuegbar": sum(d.get("reason") == "forecast_unavailable" for d in state.get("decisions", [])),
            "gesamt_ab_freigabe": window(samples, released, end, idle_w)
                if released is not None and end is not None and end > released else None}
    return arms


def analyse(run: Path) -> dict | None:
    train = run / "training"
    ref_events = read_jsonl(train / "referenz" / "events.jsonl")
    paused_events = read_jsonl(train / "pausiert" / "events.jsonl")
    if not ref_events:
        return None
    mark = {m["mark"]: m["utc"] for m in read_jsonl(run / "marks.jsonl")}
    samples = Samples(read_jsonl(run / "samples.jsonl"), None)
    out = {"gpu": samples.uuid, "hinweis": None}
    if len(samples.alle_gpus) > 1:
        out["hinweis"] = (f"{len(samples.alle_gpus)} GPUs im Rechner, Trainings-Pods nicht an {samples.uuid} "
                          "gebunden: Energiewerte nicht zuordenbar")
    idle = [window(samples, mark[a], mark[b], None)["gpu_leistung_w"]
            for a, b in (("idle_start", "idle_end"), ("idle2_start", "idle2_end"))
            if a in mark and b in mark and not gestoert(mark, a)]
    idle = [v for v in idle if v is not None]
    idle_w = statistics.mean(idle) if idle else None
    out["p_leerlauf_w"] = idle_w

    ref = by_label(ref_events)[0]
    init, first, fin = ev(ref, "initialized"), ev(ref, "first_update_done"), ev(ref, "finished")
    cfg = init["config"] if init else {}
    out["konfiguration"] = cfg
    out["referenz"] = {"fertig": fin is not None}
    if fin and first:
        steady = window(samples, first["utc"], first["utc"] + fin["train_seconds"], idle_w)
        steady["rapl"] = samples.rapl_j(first["utc"], first["utc"] + fin["train_seconds"])
        steps = fin["step"] - first["step"]
        per_epoch = cfg.get("steps_per_epoch") or 50000 // cfg.get("batch", 128)
        out["referenz"].update({
            "schritte": fin["step"], "epochen": fin["step"] / per_epoch,
            "test_genauigkeit": fin.get("test_accuracy"), "test_perplexity": fin.get("test_perplexity"),
            "test_perplexity_start": init.get("test_perplexity_start") if init else None,
            "schritt_s": fin["train_seconds"] / steps if steps else None,
            "training_stetig": steady,
            "gesamt": lauf_energie(samples, mark.get("train_ref_create"), ref, idle_w)})
    p_train = (out["referenz"].get("training_stetig") or {}).get("gpu_leistung_w")
    if out["hinweis"]:
        p_train = None
    out["p_training_w"] = p_train

    pods = by_label(paused_events)
    pausen = []
    for k in range(len(pods) - 1):
        a, b = pods[k], pods[k + 1]
        begin, committed, exit_ = ev(a, "checkpoint_begin"), ev(a, "checkpoint_committed"), ev(a, "exit")
        start, loaded = ev(b, "start"), ev(b, "data_loaded")
        restored, upd = ev(b, "restored"), ev(b, "first_update_done")
        create = mark.get(f"train_p{k + 1}_create")
        if None in (begin, committed, exit_, start, loaded, restored, upd, create):
            pausen.append({"pause": k + 1, "vollstaendig": False})
            continue
        # Zum Übergang zählt nur der Nachlauf am Anfang der Pause. Über die ganze Pause gerechnet
        # ginge bei langen Pausen jede Abweichung des Pausenleerlaufs vom Leerlaufwert mit ein
        # (19.11.2026: 6,5 W in 2 h Pause gegen 8,6 W in den Leerlauffenstern, also -14 kJ).
        bounds = {"checkpoint": (begin["utc"], committed["utc"]), "pause": (exit_["utc"], create),
                  "nachlauf": (exit_["utc"], min(create, exit_["utc"] + NACHLAUF_S)),
                  "kubernetes": (create, start["process_start"]), "laden": (start["process_start"], loaded["utc"]),
                  "restore": (loaded["utc"], restored["utc"]), "anlauf": (restored["utc"], upd["utc"])}
        phasen = {name: window(samples, t0, t1, idle_w) for name, (t0, t1) in bounds.items()}
        aktiv = [phasen[name] for name, _ in PHASEN]
        e_aktiv = summe(aktiv, "gpu_energie_ueber_leerlauf_j")
        e_tail = phasen["nachlauf"]["gpu_energie_ueber_leerlauf_j"]
        e_pause = phasen["pause"]["gpu_energie_ueber_leerlauf_j"]
        pausen.append({"pause": k + 1, "vollstaendig": True, "schritt": committed["step"],
                       "checkpoint_bytes": committed["bytes"], "phasen": phasen,
                       "uebergang_dauer_s": summe(aktiv, "dauer_s"),
                       "uebergang_ueber_leerlauf_j": e_aktiv,
                       "uebergang_mit_nachlauf_ueber_leerlauf_j":
                           e_aktiv + e_tail if e_aktiv is not None and e_tail is not None else None,
                       "uebergang_mit_ganzer_pause_ueber_leerlauf_j":
                           e_aktiv + e_pause if e_aktiv is not None and e_pause is not None else None})
    out["pausen"] = pausen
    voll = [p for p in pausen if p["vollstaendig"]]
    agg = {f"{name}_dauer_s": stats([p["phasen"][name]["dauer_s"] for p in voll]) for name, _ in PHASEN + [("pause", ""), ("nachlauf", "")]}
    agg.update({f"{name}_ueber_leerlauf_j": stats([p["phasen"][name]["gpu_energie_ueber_leerlauf_j"] for p in voll])
                for name, _ in PHASEN + [("pause", ""), ("nachlauf", "")]})
    agg["uebergang_dauer_s"] = stats([p["uebergang_dauer_s"] for p in voll])
    agg["uebergang_mit_nachlauf_ueber_leerlauf_j"] = stats([p["uebergang_mit_nachlauf_ueber_leerlauf_j"] for p in voll])
    agg["uebergang_mit_ganzer_pause_ueber_leerlauf_j"] = stats(
        [p["uebergang_mit_ganzer_pause_ueber_leerlauf_j"] for p in voll])
    out["aggregat"] = agg

    # Gegenprüfung: alle Pods des pausierten Laufs minus Referenz (jeweils ab Pod angelegt bis exit).
    pod_windows = [lauf_energie(samples, mark.get(f"train_p{k}_create"), pod, idle_w) for k, pod in enumerate(pods)]
    ref_total = out["referenz"].get("gesamt")
    e_paused = summe(pod_windows, "gpu_energie_j")
    tails = summe([p["phasen"]["nachlauf"] for p in voll], "gpu_energie_ueber_leerlauf_j") if voll else None
    pause_tails = summe([p["phasen"]["pause"] for p in voll], "gpu_energie_ueber_leerlauf_j") if voll else None
    if e_paused is not None and ref_total and ref_total["gpu_energie_j"] is not None and pods and voll \
            and len(voll) == len(pods) - 1 and tails is not None:
        out["gegenpruefung"] = {"pausiert_aktiv_j": e_paused, "referenz_j": ref_total["gpu_energie_j"],
                                "mehr_je_pause_j": (e_paused - ref_total["gpu_energie_j"] + tails) / len(voll),
                                "mehr_je_pause_ganze_pause_j":
                                    (e_paused - ref_total["gpu_energie_j"] + pause_tails) / len(voll)
                                    if pause_tails is not None else None}
    out["vergleich"] = json.loads((train / "vergleich.json").read_text(encoding="utf-8")) if (train / "vergleich.json").exists() else None
    if (train / "start-only").exists() or "start-only" in (
            json.loads((train / "plan.json").read_text(encoding="utf-8")).get("arme", {}) if (train / "plan.json").exists() else {}):
        out["vergleichsarme"] = vergleichsarme(train, samples, mark, idle_w)

    e_trans = (agg["uebergang_mit_nachlauf_ueber_leerlauf_j"] or {}).get("p50")
    d_trans = (agg["uebergang_dauer_s"] or {}).get("p50")
    out["breakeven"] = []
    if None not in (e_trans, d_trans, idle_w, p_train) and p_train > idle_w:
        for hours in (1, 4, 8):
            out["breakeven"].append({
                "pause_h": hours,
                "leerlauf_zaehlt_nicht_je_rechenstunde": breakeven_leerlauf_zaehlt_nicht(e_trans, idle_w, p_train),
                "nur_dieser_job_je_rechenstunde": breakeven_nur_dieser_job(e_trans, d_trans, idle_w, p_train, hours),
                "nur_dieser_job_r_gleich_t": breakeven_nur_dieser_job(e_trans, d_trans, idle_w, p_train, hours, hours)})
    return out


def markdown(r: dict) -> list[str]:
    ref, cfg = r["referenz"], r["konfiguration"]
    md = ["", f"## Echtes Training ({cfg.get('workload', 'ResNet-18, CIFAR-10')})", ""]
    if r["hinweis"]:
        md += [f"Achtung: {r['hinweis']}.", ""]
    v = r["vergleich"]
    bitgleich = "fehlt" if v is None else ("ja" if v["identisch"] else
                                           f"NEIN ({v['anzahl_tensoren_verschieden']} Tensoren, "
                                           f"{v['anzahl_loss_verschieden']} Loss-Werte verschieden)")
    md.append(f"Konfiguration: {cfg.get('steps')} Schritte, Batch {cfg.get('batch')}, Präzision {cfg.get('precision')}, "
              f"{len(r['pausen'])} Pausen. Pausierter Lauf bitgleich zum durchgehenden: **{bitgleich}**.")
    if ref.get("training_stetig"):
        s = ref["training_stetig"]
        rapl = ", ".join(f"{k.split(':')[-1]} {fmt(x['leistung_w'], 1, 'W')}"
                         for k, x in (s.get("rapl") or {}).items()) or "nicht lesbar"
        if ref.get("test_perplexity") is not None:
            guete = (f"Test-Perplexity {fmt(ref['test_perplexity'], 1)} "
                     f"(vor dem Training {fmt(ref.get('test_perplexity_start'), 1)})")
        else:
            guete = f"Testgenauigkeit {fmt(100 * ref['test_genauigkeit'], 1, '%')}"
        md.append(f"Referenzlauf: {fmt(ref['epochen'], 2 if ref['epochen'] < 10 else 1)} Epochen, {guete}, "
                  f"{fmt(1000 * ref['schritt_s'], 1, 'ms')} je Schritt, "
                  f"GPU im Training {fmt(s['gpu_leistung_w'], 1, 'W')} (CPU: {rapl}), "
                  f"Leerlauf {fmt(r['p_leerlauf_w'], 1, 'W')}.")
    agg = r["aggregat"]
    md += ["", f"| Phase je Pause | Dauer P50 | Dauer Max | GPU über Leerlauf P50 |", "|---|---|---|---|"]
    for name, label in PHASEN + [("pause", "geplante Pause"), ("nachlauf", f"darin Nachlauf (erste {NACHLAUF_S:.0f} s)")]:
        d, e = agg[f"{name}_dauer_s"], agg[f"{name}_ueber_leerlauf_j"]
        md.append(f"| {label} | {fmt(d and d['p50'], 2, 's')} | {fmt(d and d['max'], 2, 's')} | {fmt(e and e['p50'], 1, 'J')} |")
    d, e = agg["uebergang_dauer_s"], agg["uebergang_mit_nachlauf_ueber_leerlauf_j"]
    md.append(f"| **Übergang mit Nachlauf** | **{fmt(d and d['p50'], 2, 's')}** | **{fmt(d and d['max'], 2, 's')}** "
              f"| **{fmt(e and e['p50'], 1, 'J')}** |")
    d, e = agg["uebergang_dauer_s"], agg["uebergang_mit_ganzer_pause_ueber_leerlauf_j"]
    md.append(f"| **Übergang mit ganzer Pause** | **{fmt(d and d['p50'], 2, 's')}** | **{fmt(d and d['max'], 2, 's')}** "
              f"| **{fmt(e and e['p50'], 1, 'J')}** ({fmt(e and e['min'], 1, 'J')} bis {fmt(e and e['max'], 1, 'J')}) |")
    size = next((p["checkpoint_bytes"] for p in r["pausen"] if p.get("vollstaendig")), None)
    md += ["", f"Checkpoint: {fmt(size and size / 1e6, 0, 'MB')}."]
    if r.get("gegenpruefung"):
        md.append(f"Gegenprüfung (alle Pods des pausierten Laufs minus Referenzlauf, plus Nachlauf, je Pause): "
                  f"{fmt(r['gegenpruefung']['mehr_je_pause_j'], 0, 'J')} "
                  f"(mit der ganzen Pause statt des Nachlaufs: {fmt(r['gegenpruefung'].get('mehr_je_pause_ganze_pause_j'), 0, 'J')}). Das ist der Unterschied zweier Läufe von je "
                  f"{fmt(r['gegenpruefung']['referenz_j'] / 1e6, 2, 'MJ')}: Schwankt die Trainingsleistung zwischen den "
                  "Läufen um 0,1 %, verschiebt das ihn schon um rund 1 kJ je Pause. Er zeigt nur die Größenordnung.")
    if r["breakeven"]:
        md += ["", "Break-even mit der gemessenen Trainingsleistung statt synthetischer Volllast:", "",
               "| Pause T | Leerlauf zählt nicht, R = 1 h | nur dieser Job, R = 1 h | nur dieser Job, R = T |",
               "|---|---|---|---|"]
        for b in r["breakeven"]:
            md.append(f"| {b['pause_h']} h | {fmt(100 * b['leerlauf_zaehlt_nicht_je_rechenstunde'], 2, '%')} | "
                      f"{fmt(100 * b['nur_dieser_job_je_rechenstunde'], 1, '%')} | "
                      f"{fmt(100 * b['nur_dieser_job_r_gleich_t'], 1, '%')} |")
    if "vergleichsarme" in r:
        md += ["", "### Drei Vergleichsarme", "",
               "Nacheinander auf derselben GPU, mit eigener Freigabe und gleichem Zeitbudget für die beiden Forecast-Arme. "
               "Die Gesamtenergie umfasst Warten ab Freigabe, Start, Training, Pausen und Evaluation. "
               "Unterschiedliche reale Strommix-Zeitfenster erlauben aus diesem einzelnen Lauf keine kausale CO₂-Einsparungsbehauptung.", "",
               "| Arm | Fertig | Bitgleich zur Referenz | Deadline | Pausen | Forecast fehlt | GPU gesamt | CPU-Pakete gesamt |",
               "|---|---|---|---|---|---|---|---|"]
        for name, arm in r["vergleichsarme"].items():
            yesno = lambda v: "offen" if v is None else ("ja" if v else "NEIN")
            energy = (arm["gesamt_ab_freigabe"] or {}).get("gpu_energie_j")
            cpu = (arm["gesamt_ab_freigabe"] or {}).get("cpu_paket_energie_j")
            md.append(f"| {name} | {yesno(arm['fertig'])} | {yesno(arm['bitgleich_zur_referenz'])} | "
                      f"{yesno(arm['deadline_eingehalten'])} | {arm['pausen']} | {arm['forecast_nicht_verfuegbar']} | "
                      f"{fmt(energy, 1, 'J')} | {fmt(cpu, 1, 'J') if cpu is not None else 'nicht gemessen'} |")
    return md


def main() -> None:
    run = Path(sys.argv[1])
    result = analyse(run)
    if result is None:
        print("Kein echtes Training in diesem Lauf.")
        return
    (run / "training.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    md = markdown(result)
    summary = run / "zusammenfassung.md"
    with summary.open("a", encoding="utf-8") as stream:
        stream.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
