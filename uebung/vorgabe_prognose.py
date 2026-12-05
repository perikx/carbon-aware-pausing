#!/usr/bin/env python3
"""Prognose-Archiv mit vorgegebenem Verlauf für den Funktionstest der Pausierregel.

Das Archiv hat dasselbe Format wie das echte (prognose_archiv), enthält aber keine
Prognose von Electricity Maps: Die CO2-Intensität wechselt nach der Uhrzeit (UTC) im
festen Takt zwischen einem sauberen und einem schmutzigen Wert. Jede Datei und jede
Manifestzeile trägt den Vermerk "synthetisch". Damit lässt sich zeigen, dass die Regel
auf der echten GPU von selbst pausiert, fortsetzt und die Frist hält. Über die Ersparnis
am echten Netz sagt ein solcher Lauf nichts.

    python3 uebung/vorgabe_prognose.py --ziel ~/prognose-vorgabe

Es entstehen Schnappschüsse für die nächsten --stunden Stunden (alle 30 Minuten einer,
jeder mit Abrufzeit in der Zukunft; die Regel nimmt immer den neuesten bereits fälligen).
"""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import time


def wert(t: float, sauber: float, schmutzig: float, sauber_h: int, schmutzig_h: int) -> float:
    return sauber if int(t // 3600) % (sauber_h + schmutzig_h) < sauber_h else schmutzig


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def schreiben(ziel: Path, *, beginn: float, stunden: int, sauber: float, schmutzig: float,
              sauber_h: int, schmutzig_h: int, horizont: int = 48) -> int:
    ziel = ziel.expanduser().resolve()
    if (ziel / "manifest").exists():
        raise SystemExit(f"{ziel} enthält schon ein Archiv; anderes Ziel wählen oder den Ordner löschen")
    (ziel / "manifest").mkdir(parents=True)
    (ziel / "synthetisch").mkdir()
    vermerk = (f"Vorgegebener Verlauf, keine Prognose von Electricity Maps: {sauber_h} h {sauber:g} g/kWh, "
               f"dann {schmutzig_h} h {schmutzig:g} g/kWh, nach UTC-Stunden")
    erster = int(beginn // 1800) * 1800 - 3600
    zeilen = {}
    for abruf in range(erster, erster + stunden * 3600 + 1, 1800):
        stunde = abruf // 3600 * 3600
        daten = {"zone": "DE", "updatedAt": iso(abruf), "temporalGranularity": "hourly",
                 "synthetisch": True, "hinweis": vermerk,
                 "forecast": [{"datetime": iso(stunde + k * 3600),
                               "carbonIntensity": wert(stunde + k * 3600, sauber, schmutzig, sauber_h, schmutzig_h)}
                              for k in range(horizont)]}
        roh = json.dumps(daten).encode()
        name = "synthetisch/" + datetime.fromtimestamp(abruf, timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_vorgabe.json.gz"
        (ziel / name).write_bytes(gzip.compress(roh, mtime=0))
        monat = datetime.fromtimestamp(abruf, timezone.utc).strftime("%Y-%m")
        # source/status/region/signal_kind/unit wie im echten Archiv, sonst liest die Regel die Zeile nicht.
        zeilen.setdefault(monat, []).append(json.dumps({
            "source": "electricitymaps-forecast", "status": "ok", "synthetisch": True, "hinweis": vermerk,
            "retrieved_at": iso(abruf).replace(".000Z", "Z"), "region": "DE", "signal_kind": "co2-forecast",
            "unit": "g/kWh", "file": name, "raw_payload_sha256": hashlib.sha256(roh).hexdigest()}))
    for monat, inhalt in zeilen.items():
        (ziel / "manifest" / (monat + ".jsonl")).write_text("\n".join(inhalt) + "\n", encoding="utf-8")
    (ziel / "LIESMICH.txt").write_text(vermerk + ".\nErzeugt mit uebung/vorgabe_prognose.py.\n", encoding="utf-8")
    return sum(len(v) for v in zeilen.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ziel", type=Path, required=True)
    parser.add_argument("--stunden", type=int, default=96, help="so lange reicht das Archiv ab jetzt")
    parser.add_argument("--sauber", type=float, default=150.0, help="g/kWh in den sauberen Stunden")
    parser.add_argument("--schmutzig", type=float, default=650.0, help="g/kWh in den schmutzigen Stunden")
    parser.add_argument("--sauber-stunden", type=int, default=2)
    parser.add_argument("--schmutzig-stunden", type=int, default=2)
    args = parser.parse_args()
    if not (0 <= args.sauber < args.schmutzig and args.sauber_stunden >= 1 and args.schmutzig_stunden >= 1
            and 1 <= args.stunden <= 24 * 14):
        raise SystemExit("Werte prüfen: 0 <= sauber < schmutzig, Stunden >= 1, --stunden höchstens 336")
    anzahl = schreiben(args.ziel, beginn=time.time(), stunden=args.stunden, sauber=args.sauber,
                       schmutzig=args.schmutzig, sauber_h=args.sauber_stunden, schmutzig_h=args.schmutzig_stunden)
    print(f"{anzahl} Schnappschüsse in {args.ziel.expanduser().resolve()}, gültig für {args.stunden} Stunden ab jetzt.")


if __name__ == "__main__":
    main()
