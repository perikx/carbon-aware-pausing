"""Messung des ganzen PCs an der Steckdose mit einem Plugwise Circle (läuft auf dem Host).

Der Plugwise-USB-Stick fragt den Circle, an dem der PC hängt, etwa einmal pro
Sekunde nach der Wirkleistung. Der Circle mittelt selbst über die letzte Sekunde
und die letzten 8 Sekunden; beide Werte kommen mit den Rohpulsen in eine JSON-Zeile.
Bleibt eine Antwort aus, steht dort null und ein Fehlertext; nichts wird geschätzt.

    python plugwise_logger.py --info            # Stick, Circle+ und alle Circles mit Leistung
    python plugwise_logger.py --funktest        # 20 Pings ans Circle+: kommt jede Anfrage an?
    python plugwise_logger.py --seconds 60      # 60 s lang Watt im Terminal
    python plugwise_logger.py --output wand.jsonl --stop-file STOP --max-seconds 172800

Ende wie bei sampler.py: Stoppdatei, SIGTERM, --max-seconds oder wenn der
Elternprozess verschwindet. Mit --stop-file wird SIGINT ignoriert. Nach dem
Stoppsignal folgt genau ein letzter Messpunkt.

Braucht plugwise-usb 0.47.6 (Python >= 3.13), am besten in einer eigenen Umgebung:
    python3 -m venv ~/.venvs/plugwise && ~/.venvs/plugwise/bin/pip install plugwise-usb==0.47.6
Der Logger liest nur. Das Relais im Circle schaltet er nie.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
from enum import Enum
import glob
from importlib import metadata
import json
import logging
import os
from pathlib import Path
import signal
import sys
import time

BIBLIOTHEK = "plugwise-usb==0.47.6"
# Längste Wartezeit auf eine einzelne Leistungsabfrage (die Bibliothek selbst gibt nach
# 11 s Stick- bzw. 15 s Gerätezeitüberschreitung auf); danach gilt der Punkt als Lücke.
ABFRAGE_SEKUNDEN = 30
# Wie lange auf die erste Verbindung und auf einen gesuchten Circle gewartet wird.
SUCHE_SEKUNDEN = 90
# Nach so vielen Fehlversuchen in Folge baut der Logger die Verbindung neu auf.
NEUAUFBAU_NACH = 30
# So oft wird das Circle+ beim Start angefunkt, bevor der Logger aufgibt (je bis zu 15 s).
VERSUCHE_CIRCLE_PLUS = 4
FUNK_HINWEIS = ("Häufige Ursache ist schlechter Funk: Der Stick steckt hinten am Metallgehäuse oder an einem "
                "USB-3-Anschluss (die stören 2,4 GHz). Abhilfe: USB-Verlängerung, Stick mit Sichtlinie zum "
                "Circle+ und ein bis zwei Meter vom PC weg, oder ein USB-2-Anschluss.")


def finde_port(port: str | None) -> str:
    """Pfad zum Plugwise-Stick: --port, sonst eindeutig aus /dev/serial/by-id."""
    if port:
        return port
    ids = sorted(glob.glob("/dev/serial/by-id/*"))
    for wahl in ([p for p in ids if "plugwise" in p.lower()], [p for p in ids if "ftdi" in p.lower()], ids):
        if len(wahl) == 1:
            return wahl[0]
        if len(wahl) > 1:
            raise SystemExit("Mehrere serielle USB-Geräte gefunden, bitte mit --port wählen:\n  "
                             + "\n  ".join(wahl))
    ttys = sorted(glob.glob("/dev/ttyUSB*"))
    if len(ttys) == 1:
        return ttys[0]
    raise SystemExit("Kein Plugwise-Stick gefunden. Steckt er? Prüfen mit: ls -l /dev/serial/by-id/"
                     if not ttys else "Mehrere /dev/ttyUSB*, bitte mit --port wählen: " + " ".join(ttys))


def json_wert(wert):
    """Werte aus der Bibliothek (datetime, Enum) als JSON-taugliche Zeichenketten."""
    if isinstance(wert, datetime):
        return wert.isoformat()
    if isinstance(wert, Enum):
        return wert.name
    return wert


def knoten_info(node) -> dict:
    info = node.node_info
    return {"mac": node.mac, "typ": json_wert(info.node_type), "modell": info.model,
            "firmware": json_wert(info.firmware), "hardware": info.version}


def bibliothek_version() -> str | None:
    try:
        return metadata.version("plugwise-usb")
    except metadata.PackageNotFoundError:
        return None


def kalibrierung(node) -> dict | None:
    cal = getattr(node, "_calibration", None)
    if cal is None:
        return None
    return {"gain_a": cal.gain_a, "gain_b": cal.gain_b, "off_noise": cal.off_noise, "off_tot": cal.off_tot}


class Plugwise:
    """Dünne Schicht über plugwise-usb: verbinden, Circle laden, Leistung abfragen."""

    def __init__(self, port: str):
        self.port = port
        self.stick = None

    async def verbinden(self, nur_circle_plus: bool = False) -> None:
        """Stick öffnen und das Netz suchen.

        Mit nur_circle_plus wird nur das Circle+ angesprochen. Ohne das fragt die
        Bibliothek im Hintergrund alle 64 Plätze im Netz ab, und diese Anfragen laufen
        über dieselbe Funkstrecke wie die Leistungsabfragen.
        """
        try:
            from plugwise_usb import Stick
            from plugwise_usb.exceptions import StickError
        except ImportError:
            raise SystemExit(f"plugwise-usb fehlt. Installieren mit: pip install {BIBLIOTHEK}")
        self.stick = Stick(self.port, cache_enabled=False)
        # Die Bibliothek schaltet den asyncio-Debugmodus ein; der meldet jede langsame
        # Callback-Ausführung und bremst unnötig.
        asyncio.get_running_loop().set_debug(False)
        try:
            await self.stick.connect()
        except StickError as exc:
            grund = f" ({exc.__cause__})" if exc.__cause__ else ""
            raise SystemExit(f"Keine Verbindung zum Stick an {self.port}: {exc}{grund}\n"
                             "Fehlen die Rechte (groups | grep dialout) oder läuft noch ein alter Logger "
                             "(ps -ef | grep [p]lugwise_logger)?")
        try:
            await self.stick.initialize()
        except StickError as exc:
            netz_aus = "Circle+ is down" in str(exc)
            mac = self.stick.mac_stick if netz_aus else None
            await self.trennen()
            if netz_aus:
                raise SystemExit(f"Der Stick (MAC {mac}) antwortet, hat aber keine Verbindung zu einem Circle+.\n"
                                 "Entweder ist er mit keinem Circle+ gekoppelt, oder das Circle+ hat keinen Strom.")
            raise SystemExit(f"Der Stick antwortet nicht: {exc}")
        coordinator = self.stick.mac_coordinator
        fehler = "keine Antwort auf die Anfrage"
        for _ in range(VERSUCHE_CIRCLE_PLUS):
            try:
                # Bleibt die Antwort aus, legt die Bibliothek das Circle+ einfach nicht an.
                await self.stick.discover_coordinator(load=False)
            except Exception as exc:
                fehler = str(exc)
            if coordinator in self.stick.nodes:
                break
        else:
            await self.trennen()
            raise SystemExit(f"Das Circle+ {coordinator} hat {VERSUCHE_CIRCLE_PLUS}-mal nicht geantwortet "
                             f"({fehler}).\n{FUNK_HINWEIS}")
        if not nur_circle_plus:
            try:  # startet die Suche nach weiteren Geräten im Hintergrund
                await self.stick.discover_nodes(load=False)
            except Exception as exc:
                print(f"Hinweis: Suche nach weiteren Geräten gestört ({exc})", file=sys.stderr)

    async def trennen(self) -> None:
        if self.stick is not None:
            try:
                await self.stick.disconnect()
            except Exception:
                pass

    @property
    def scan_fertig(self) -> bool:
        netz = getattr(self.stick, "_network", None)
        register = getattr(netz, "_register", None)
        return bool(getattr(register, "scan_completed", True))

    async def warte_auf_scan(self, sekunden: float) -> None:
        bis = time.monotonic() + sekunden
        while not self.scan_fertig and time.monotonic() < bis:
            await asyncio.sleep(0.5)

    async def circle(self, mac: str | None):
        """Gibt den geladenen und kalibrierten Circle zurück (Standard: das Circle+)."""
        mac = (mac or self.stick.mac_coordinator).upper()
        bis = time.monotonic() + SUCHE_SEKUNDEN
        while mac not in self.stick.nodes:
            if time.monotonic() > bis or self.scan_fertig:
                bekannt = ", ".join(self.stick.nodes) or "keine"
                raise SystemExit(f"Circle {mac} ist nicht im Netz dieses Sticks. Gefunden: {bekannt}")
            await asyncio.sleep(0.5)
        node = self.stick.nodes[mac]
        await node.load()
        if not node.calibrated and not await node.calibration_update():
            raise SystemExit(f"Circle {mac} liefert keine Kalibrierung, ohne die gibt es keine Watt-Werte.")
        return node

    async def leistung(self, node) -> dict:
        """Eine Abfrage beim Circle. Wirft bei ausbleibender Antwort eine Ausnahme."""
        from plugwise_usb.messages.requests import CirclePowerUsageRequest

        # node.power_update() drosselt auf eine Abfrage pro 5 s; für 1 Hz direkt anfragen.
        anfrage = CirclePowerUsageRequest(node._send, node._mac_in_bytes)
        anfrage.max_retries = 1  # lieber eine Lücke als 45 s Wiederholungen
        antwort = await anfrage.send()
        if antwort is None:
            raise RuntimeError("keine Antwort vom Circle")
        werte = {"w_1s": node._calc_watts(antwort.pulse_1s, 1, antwort.offset),
                 "w_8s": node._calc_watts(antwort.pulse_8s, 8, antwort.offset),
                 "pulse_1s": antwort.pulse_1s, "pulse_8s": antwort.pulse_8s, "offset_ns": antwort.offset}
        try:  # nur ab Protokoll 2.3: Pulse seit Beginn des laufenden Log-Intervalls
            werte["pulse_intervall"] = antwort.consumed_counter
        except AttributeError:
            werte["pulse_intervall"] = None
        return werte


async def info(port: str, mac: str | None) -> None:
    pw = Plugwise(port)
    await pw.verbinden()
    try:
        s = pw.stick
        print(f"Stick:   {port}\n         MAC {s.mac_stick}, Firmware {s.firmware}, Hardware {s.hardware}")
        print(f"Circle+: MAC {s.mac_coordinator}, Netz-ID {s.network_id}")
        print("Suche weitere Geräte im Netz (bis zu einer Minute) ...")
        await pw.warte_auf_scan(70)
        for node_mac in sorted(s.nodes, key=lambda m: m != s.mac_coordinator):
            if mac and node_mac != mac.upper():
                continue
            try:
                node = await asyncio.wait_for(pw.circle(node_mac), 40)
                werte = await asyncio.wait_for(pw.leistung(node), ABFRAGE_SEKUNDEN)
                messung = f"{werte['w_1s']:.1f} W (1 s), {werte['w_8s']:.1f} W (8 s)"
            except (Exception, SystemExit) as exc:
                node, messung = s.nodes[node_mac], f"keine Leistung: {exc}"
            i = knoten_info(node)
            print(f"  {node_mac}  {i['typ'] or '?':12} {i['modell'] or '':10} {messung}")
        print("Der Circle mit der Leistung deines PCs ist der richtige. Ist es nicht das Circle+,"
              " gib seine MAC mit --mac an.")
    finally:
        await pw.trennen()


async def funktest(port: str, anzahl: int = 20) -> None:
    """Pingt das Circle+ einmal pro Sekunde an und zählt die Antworten."""
    pw = Plugwise(port)
    await pw.verbinden(nur_circle_plus=True)
    try:
        node = pw.stick.nodes[pw.stick.mac_coordinator]
        print(f"Funktest mit dem Circle+ {node.mac}: {anzahl} Pings, einer pro Sekunde")
        antworten, zeiten = 0, []
        for i in range(1, anzahl + 1):
            start = time.monotonic()
            try:
                stats = await asyncio.wait_for(node.ping_update(retries=1), ABFRAGE_SEKUNDEN)
            except Exception as exc:
                stats = None
                print(f"  {i:2}: Fehler {exc}")
            dauer = time.monotonic() - start
            if stats is None:
                print(f"  {i:2}: keine Antwort ({dauer:.1f} s gewartet)")
            else:
                antworten += 1
                zeiten.append(dauer)
                print(f"  {i:2}: Antwort nach {dauer * 1000:.0f} ms, Signal rein {stats.rssi_in}, raus {stats.rssi_out}")
            await asyncio.sleep(max(0.0, 1.0 - dauer))
        mittel = f", im Mittel {sum(zeiten) / len(zeiten) * 1000:.0f} ms" if zeiten else ""
        print(f"{antworten} von {anzahl} beantwortet{mittel}.")
        if antworten < anzahl:
            print(FUNK_HINWEIS)
    finally:
        await pw.trennen()


async def messen(args, port: str) -> None:
    stopp = {"jetzt": False}
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, lambda: stopp.update(jetzt=True))
    if args.stop_file:
        # Wie sampler.py: Strg+C trifft die ganze Prozessgruppe, das Skript setzt zuerst
        # seine Endmarke und legt danach die Stoppdatei an.
        loop.add_signal_handler(signal.SIGINT, lambda: None)
    else:
        def strg_c() -> None:
            # Erstes Strg+C: nach dem nächsten Messpunkt aufhören. Zweites: sofort.
            print("Beende nach dem nächsten Messpunkt (nochmal Strg+C beendet sofort) ...", file=sys.stderr)
            stopp.update(jetzt=True)
            loop.remove_signal_handler(signal.SIGINT)
        loop.add_signal_handler(signal.SIGINT, strg_c)
    eltern = os.getppid()
    dauer = args.seconds if args.seconds is not None else args.max_seconds
    bis = time.monotonic() + dauer

    def letzter_punkt() -> bool:
        return (stopp["jetzt"] or time.monotonic() >= bis
                or (args.stop_file is not None and (args.stop_file.exists() or os.getppid() != eltern)))

    pw = Plugwise(port)
    await pw.verbinden(nur_circle_plus=args.mac is None)
    node = await pw.circle(args.mac)
    header = {"type": "header", "utc": time.time(), "method": "plugwise", "interval_s": args.interval,
              "port": port, "bibliothek": f"plugwise-usb {bibliothek_version()}", "stick_mac": pw.stick.mac_stick,
              "circle_plus_mac": pw.stick.mac_coordinator, "circle": knoten_info(node),
              "kalibrierung": kalibrierung(node),
              "note": "Wirkleistung an der Steckdose: ganzer PC hinter dem Circle (ohne Monitore, "
                      "wenn die an einer anderen Dose hängen); w_1s und w_8s mittelt der Circle selbst"}
    out = args.output.open("x") if args.output else None
    if out:
        out.write(json.dumps(header) + "\n")
        out.flush()
    else:
        print(f"Circle {node.mac} ({knoten_info(node)['typ']}), Strg+C beendet")
    fehler_in_folge = 0
    try:
        while True:
            # Erst prüfen, dann messen: nach dem Stoppsignal folgt noch ein letzter Messpunkt.
            letzter = letzter_punkt()
            start = time.monotonic()
            punkt = {"type": "sample", "utc_anfrage": time.time()}
            try:
                punkt.update(await asyncio.wait_for(pw.leistung(node), ABFRAGE_SEKUNDEN))
                fehler_in_folge = 0
            except Exception as exc:  # Messlücke protokollieren statt abbrechen
                punkt.update({"w_1s": None, "w_8s": None, "error": f"{type(exc).__name__}: {exc}"})
                fehler_in_folge += 1
            punkt["utc"] = time.time()
            if out:
                out.write(json.dumps(punkt) + "\n")
                out.flush()
            elif punkt["w_1s"] is None:
                print(f"{time.strftime('%H:%M:%S')}  keine Antwort ({punkt['error']})")
            else:
                print(f"{time.strftime('%H:%M:%S')}  {punkt['w_1s']:7.1f} W   (8 s: {punkt['w_8s']:7.1f} W)")
            if letzter:
                break
            if fehler_in_folge >= NEUAUFBAU_NACH:
                node = await neu_verbinden(pw, args.mac, out, letzter_punkt)
                if node is None:
                    break
                fehler_in_folge = 0
            await asyncio.sleep(max(0.0, args.interval - (time.monotonic() - start)))
    finally:
        if out:
            os.fsync(out.fileno())
            out.close()
        await pw.trennen()


async def neu_verbinden(pw: Plugwise, mac: str | None, out, soll_enden):
    """Nach vielen Fehlern in Folge: Stick neu öffnen, bis es klappt oder das Ende erreicht ist."""
    while True:
        if soll_enden():
            return None
        await pw.trennen()
        try:
            await pw.verbinden(nur_circle_plus=mac is None)
            node = await pw.circle(mac)
        except (Exception, SystemExit) as exc:
            if out:
                out.write(json.dumps({"type": "event", "utc": time.time(), "event": "neuaufbau_fehlgeschlagen",
                                      "error": str(exc)}) + "\n")
                out.flush()
            for _ in range(10):
                if soll_enden():
                    return None
                await asyncio.sleep(1)
            continue
        if out:
            out.write(json.dumps({"type": "event", "utc": time.time(), "event": "neu_verbunden"}) + "\n")
            out.flush()
        return node


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", help="serieller Pfad zum Stick (Standard: automatisch)")
    parser.add_argument("--mac", help="MAC des Circle am PC (Standard: das Circle+)")
    parser.add_argument("--info", action="store_true", help="Netz und Geräte anzeigen, dann beenden")
    parser.add_argument("--funktest", action="store_true", help="20 Pings ans Circle+, dann beenden")
    parser.add_argument("--output", type=Path, help="JSONL-Datei (ohne: Ausgabe im Terminal)")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--seconds", type=float, help="nach so vielen Sekunden aufhören")
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--max-seconds", type=float, default=48 * 3600)
    parser.add_argument("--debug", action="store_true", help="Meldungen der Bibliothek zeigen")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.ERROR, stream=sys.stderr)
    if sys.version_info < (3, 13):
        raise SystemExit(f"plugwise-usb braucht Python 3.13 oder neuer, hier läuft {sys.version.split()[0]}")
    version = bibliothek_version()
    if version not in (None, BIBLIOTHEK.split("==")[1]):
        print(f"Hinweis: getestet mit {BIBLIOTHEK}, installiert ist {version}. Bei Fehlern genau diese "
              "Version installieren.", file=sys.stderr)
    port = finde_port(args.port)
    if args.funktest:
        asyncio.run(funktest(port))
    else:
        asyncio.run(info(port, args.mac) if args.info else messen(args, port))


if __name__ == "__main__":
    main()
