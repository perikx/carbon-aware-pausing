"""Plugwise-Logger gegen eine nachgebaute plugwise-usb-Bibliothek (kein Stick nötig).

    python3 -m unittest tests_messung.test_plugwise_logger -v
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
from enum import Enum
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
import unittest.mock

MESSUNG = Path(__file__).resolve().parents[1] / "uebung" / "messung"
sys.path.insert(0, str(MESSUNG))
import plugwise_logger as L  # noqa: E402

CPLUS = "0098765432101234"
CIRCLE = "000D6F0001234567"


class StickError(Exception):
    pass


class NodeType(Enum):
    CIRCLE_PLUS = 1
    CIRCLE = 2


class FakeAntwort:
    def __init__(self, pulse_1s):
        self.pulse_1s, self.pulse_8s, self.offset, self.consumed_counter = pulse_1s, 8 * pulse_1s, 0, 4711


class FakeNode:
    def __init__(self, mac, typ, stick):
        self.mac, self.stick = mac, stick
        self._mac_in_bytes = mac.encode()
        self._calibration = types.SimpleNamespace(gain_a=1.0, gain_b=0.0, off_noise=0.0, off_tot=0.0)
        self.calibrated = True
        self.node_info = types.SimpleNamespace(node_type=typ, model="Circle", version="000000730007",
                                               firmware=datetime(2011, 6, 27, tzinfo=timezone.utc))

    async def load(self):
        return True

    async def calibration_update(self):
        return True

    async def ping_update(self, retries=1):
        self.stick.pings += 1
        if self.stick.pings in self.stick.ohne_ping:
            return None
        return types.SimpleNamespace(rssi_in=70, rssi_out=72, rtt=120)

    async def _send(self, anfrage, suppress=False):
        self.stick.anfragen += 1
        if self.stick.anfragen in self.stick.ohne_antwort:
            raise StickError("Zeitüberschreitung")
        return FakeAntwort(47)

    def _calc_watts(self, pulses, seconds, offset):
        return pulses / seconds / 468.9385193 * 1000


class FakeStick:
    instanzen: list = []
    netz_online = True
    stumme_suchen = 0  # so oft antwortet das Circle+ beim Start nicht

    def __init__(self, port, cache_enabled=True):
        self.port, self.anfragen, self.ohne_antwort, self.netz_scan = port, 0, set(), False
        self.pings, self.ohne_ping, self.suchen = 0, set(), 0
        self.mac_stick, self.mac_coordinator, self.network_id = "0123456789012345", CPLUS, 0x9876
        self.firmware, self.hardware, self.nodes = None, "Stick", {}
        self._network = types.SimpleNamespace(_register=types.SimpleNamespace(scan_completed=True))
        FakeStick.instanzen.append(self)

    async def connect(self):
        pass

    async def initialize(self):
        if not FakeStick.netz_online:
            raise StickError("Zigbee network connection to Circle+ is down.")

    async def discover_coordinator(self, load=False):
        self.suchen += 1
        if self.suchen > FakeStick.stumme_suchen:
            self.nodes = {CPLUS: FakeNode(CPLUS, NodeType.CIRCLE_PLUS, self)}

    async def discover_nodes(self, load=False):
        self.netz_scan = True
        self.nodes = {CPLUS: FakeNode(CPLUS, NodeType.CIRCLE_PLUS, self), CIRCLE: FakeNode(CIRCLE, NodeType.CIRCLE, self)}

    async def disconnect(self):
        pass


class FakeRequest:
    def __init__(self, send_fn, mac):
        self.send_fn, self.mac, self.max_retries = send_fn, mac, 3

    async def send(self):
        return await self.send_fn(self, False)


def fake_bibliothek():
    pakete = {name: types.ModuleType(name) for name in
              ("plugwise_usb", "plugwise_usb.exceptions", "plugwise_usb.messages", "plugwise_usb.messages.requests")}
    pakete["plugwise_usb"].Stick = FakeStick
    pakete["plugwise_usb.exceptions"].StickError = StickError
    pakete["plugwise_usb.messages.requests"].CirclePowerUsageRequest = FakeRequest
    return unittest.mock.patch.dict(sys.modules, pakete)


def argumente(tmp, **extra):
    werte = dict(port="/dev/fake", mac=None, info=False, output=Path(tmp) / "wand.jsonl", interval=0.01,
                 seconds=None, stop_file=None, max_seconds=0.15, debug=False)
    werte.update(extra)
    return argparse.Namespace(**werte)


def zeilen(path):
    return [json.loads(z) for z in Path(path).read_text().splitlines()]


class PlugwiseLoggerTests(unittest.TestCase):
    def setUp(self):
        FakeStick.instanzen, FakeStick.netz_online, FakeStick.stumme_suchen = [], True, 0
        self.tmp = tempfile.mkdtemp()

    def test_writes_header_and_watts_until_max_seconds(self):
        args = argumente(self.tmp)
        with fake_bibliothek():
            asyncio.run(L.messen(args, "/dev/fake"))
        rows = zeilen(args.output)
        self.assertEqual(rows[0]["type"], "header")
        self.assertEqual(rows[0]["circle_plus_mac"], CPLUS)
        self.assertEqual(rows[0]["circle"]["typ"], "CIRCLE_PLUS")
        self.assertEqual(rows[0]["kalibrierung"]["gain_a"], 1.0)
        samples = [r for r in rows if r["type"] == "sample"]
        self.assertGreater(len(samples), 3)
        self.assertAlmostEqual(samples[0]["w_1s"], 47 / 468.9385193 * 1000)
        self.assertEqual(samples[0]["pulse_intervall"], 4711)
        self.assertTrue(all(s["utc"] >= s["utc_anfrage"] for s in samples))
        # Für das Circle+ keine Netzsuche: deren 64 Anfragen teilen sich die Funkstrecke.
        self.assertFalse(FakeStick.instanzen[0].netz_scan)

    def test_existing_stop_file_gives_exactly_one_final_sample(self):
        stop = Path(self.tmp) / "STOP"
        stop.touch()
        args = argumente(self.tmp, stop_file=stop, max_seconds=60)
        with fake_bibliothek():
            asyncio.run(L.messen(args, "/dev/fake"))
        self.assertEqual([r["type"] for r in zeilen(args.output)], ["header", "sample"])

    def test_plain_circle_by_mac(self):
        args = argumente(self.tmp, mac=CIRCLE.lower())
        with fake_bibliothek():
            asyncio.run(L.messen(args, "/dev/fake"))
        self.assertEqual(zeilen(args.output)[0]["circle"]["mac"], CIRCLE)

    def test_missing_answer_is_null_not_estimated_and_logging_goes_on(self):
        args = argumente(self.tmp)
        with fake_bibliothek():
            original = FakeStick.__init__

            def mit_luecke(stick, *a, **k):
                original(stick, *a, **k)
                stick.ohne_antwort = {2}
            with unittest.mock.patch.object(FakeStick, "__init__", mit_luecke):
                asyncio.run(L.messen(args, "/dev/fake"))
        samples = [r for r in zeilen(args.output) if r["type"] == "sample"]
        self.assertIsNone(samples[1]["w_1s"])
        self.assertIn("Zeitüberschreitung", samples[1]["error"])
        self.assertIsNotNone(samples[2]["w_1s"])

    def test_reconnects_after_many_failures_in_a_row(self):
        args = argumente(self.tmp, max_seconds=0.3)
        with fake_bibliothek(), unittest.mock.patch.object(L, "NEUAUFBAU_NACH", 3):
            original = FakeStick.__init__

            def erster_stick_stumm(stick, *a, **k):
                original(stick, *a, **k)
                if len(FakeStick.instanzen) == 1:
                    stick.ohne_antwort = set(range(1, 10_000))
            with unittest.mock.patch.object(FakeStick, "__init__", erster_stick_stumm):
                asyncio.run(L.messen(args, "/dev/fake"))
        rows = zeilen(args.output)
        self.assertIn("neu_verbunden", [r.get("event") for r in rows])
        self.assertIsNotNone(rows[-1]["w_1s"])

    def test_stick_without_circle_plus_explains_itself(self):
        FakeStick.netz_online = False
        with fake_bibliothek(), self.assertRaises(SystemExit) as ctx:
            asyncio.run(L.messen(argumente(self.tmp), "/dev/fake"))
        self.assertIn("keine Verbindung zu einem Circle+", str(ctx.exception))
        self.assertFalse((Path(self.tmp) / "wand.jsonl").exists())


    def test_circle_plus_answering_late_is_retried(self):
        FakeStick.stumme_suchen = L.VERSUCHE_CIRCLE_PLUS - 1
        args = argumente(self.tmp)
        with fake_bibliothek():
            asyncio.run(L.messen(args, "/dev/fake"))
        self.assertEqual(FakeStick.instanzen[0].suchen, L.VERSUCHE_CIRCLE_PLUS)
        self.assertEqual(zeilen(args.output)[0]["circle"]["mac"], CPLUS)

    def test_silent_circle_plus_points_at_the_radio(self):
        FakeStick.stumme_suchen = L.VERSUCHE_CIRCLE_PLUS
        with fake_bibliothek(), self.assertRaises(SystemExit) as ctx:
            asyncio.run(L.messen(argumente(self.tmp), "/dev/fake"))
        self.assertIn("USB-Verlängerung", str(ctx.exception))
        self.assertFalse((Path(self.tmp) / "wand.jsonl").exists())

    def test_radio_test_counts_answers(self):
        original = FakeStick.__init__

        def mit_luecke(stick, *a, **k):
            original(stick, *a, **k)
            stick.ohne_ping = {2}
        with fake_bibliothek(), unittest.mock.patch.object(FakeStick, "__init__", mit_luecke), \
                unittest.mock.patch.object(L.asyncio, "sleep", unittest.mock.AsyncMock()), \
                unittest.mock.patch("builtins.print") as ausgabe:
            asyncio.run(L.funktest("/dev/fake", anzahl=3))
        text = "\n".join(" ".join(map(str, c.args)) for c in ausgabe.call_args_list)
        self.assertIn("2 von 3 beantwortet", text)
        self.assertIn("keine Antwort", text)


class PortTests(unittest.TestCase):
    def finde(self, by_id, ttys=()):
        def fake_glob(muster):
            return list(by_id) if "by-id" in muster else list(ttys)
        with unittest.mock.patch.object(L.glob, "glob", fake_glob):
            return L.finde_port(None)

    def test_prefers_the_ftdi_stick(self):
        ftdi = "/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_A103J13X-if00-port0"
        self.assertEqual(self.finde(["/dev/serial/by-id/usb-Arduino_x", ftdi]), ftdi)

    def test_two_unknown_devices_need_port(self):
        with self.assertRaises(SystemExit):
            self.finde(["/dev/serial/by-id/usb-a", "/dev/serial/by-id/usb-b"])

    def test_no_device(self):
        with self.assertRaises(SystemExit) as ctx:
            self.finde([])
        self.assertIn("Kein Plugwise-Stick", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
