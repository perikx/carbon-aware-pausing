"""Leistungs- und Energie-Sampler für den Messpilot (läuft auf dem Host, nicht im Pod).

Schreibt pro Messpunkt eine JSON-Zeile:
  GPU über NVML (ctypes, keine Zusatzpakete): Leistung, kumulativer Energiezähler,
      Auslastung, Speicher, SM-Takt, Temperatur, P-State.
      Fallback ohne NVML: nvidia-smi (nur Leistung, gröber).
  CPU/DRAM über RAPL (/sys/class/powercap), falls ohne root lesbar.
  CPU-Auslastung aus /proc/stat.
Fehlende Werte bleiben null; nichts wird geschätzt oder als 0 eingetragen.

    python sampler.py --output samples.jsonl --interval 0.2 --stop-file STOP

Mit --stop-file endet der Sampler nur über die Stoppdatei, SIGTERM, --max-seconds
oder wenn sein Elternprozess verschwindet. SIGINT (Strg+C im Terminal) wird dann
ignoriert: Das aufrufende Skript setzt erst seine Endmarke und legt danach die
Stoppdatei an. Nach dem Stoppsignal nimmt der Sampler noch genau einen
Messpunkt auf, damit jede vorher gesetzte Marke von Messpunkten eingerahmt ist.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import time

NVML_OK = 0


class _Util(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _Mem(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class Nvml:
    def __init__(self):
        lib = None
        for name in ("libnvidia-ml.so.1", "/usr/lib/wsl/lib/libnvidia-ml.so.1"):
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if lib is None:
            raise OSError("libnvidia-ml.so.1 nicht gefunden")
        self.lib = lib
        if lib.nvmlInit_v2() != NVML_OK:
            raise OSError("nvmlInit_v2 fehlgeschlagen")
        count = ctypes.c_uint()
        if lib.nvmlDeviceGetCount_v2(ctypes.byref(count)) != NVML_OK:
            raise OSError("nvmlDeviceGetCount_v2 fehlgeschlagen")
        self.handles = []
        for index in range(count.value):
            handle = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle)) == NVML_OK:
                self.handles.append(handle)
        buf = ctypes.create_string_buffer(96)
        self.driver = buf.value.decode() if lib.nvmlSystemGetDriverVersion(buf, 96) == NVML_OK else None
        self.uuids = []
        for handle in self.handles:
            buf = ctypes.create_string_buffer(96)
            self.uuids.append(buf.value.decode() if lib.nvmlDeviceGetUUID(handle, buf, 96) == NVML_OK else None)

    def _call(self, fn, handle, value, *args):
        """Ein NVML-Aufruf; fehlende Funktion oder Fehlercode ergibt None statt Absturz."""
        try:
            return value.value if getattr(self.lib, fn)(handle, *args, ctypes.byref(value)) == NVML_OK else None
        except AttributeError:
            return None

    def _uint(self, fn, handle, *args):
        return self._call(fn, handle, ctypes.c_uint(), *args)

    def _compute_processes(self, handle):
        count = ctypes.c_uint(0)
        try:
            rc = self.lib.nvmlDeviceGetComputeRunningProcesses_v3(handle, ctypes.byref(count), None)
        except AttributeError:
            return None
        return count.value if rc in (NVML_OK, 7) else None  # 7 = INSUFFICIENT_SIZE, count gesetzt

    def read(self) -> list[dict]:
        rows = []
        for uuid, handle in zip(self.uuids, self.handles):
            util, mem = _Util(), _Mem()
            power_mw = self._uint("nvmlDeviceGetPowerUsage", handle)
            reasons = self._call("nvmlDeviceGetCurrentClocksEventReasons", handle, ctypes.c_ulonglong())
            if reasons is None:
                reasons = self._call("nvmlDeviceGetCurrentClocksThrottleReasons", handle, ctypes.c_ulonglong())
            rows.append({
                "uuid": uuid,
                "power_w": power_mw / 1000 if power_mw is not None else None,
                "energy_mj": self._call("nvmlDeviceGetTotalEnergyConsumption", handle, ctypes.c_ulonglong()),
                "util_pct": util.gpu if self.lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(util)) == NVML_OK else None,
                "mem_used_mib": mem.used // 2**20 if self.lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) == NVML_OK else None,
                "sm_clock_mhz": self._uint("nvmlDeviceGetClockInfo", handle, ctypes.c_int(1)),
                "mem_clock_mhz": self._uint("nvmlDeviceGetClockInfo", handle, ctypes.c_int(2)),
                "temp_c": self._uint("nvmlDeviceGetTemperature", handle, ctypes.c_int(0)),
                "fan_pct": self._uint("nvmlDeviceGetFanSpeed", handle),
                "pstate": self._call("nvmlDeviceGetPerformanceState", handle, ctypes.c_int()),
                "clock_reasons": reasons,
                "display_active": self._call("nvmlDeviceGetDisplayActive", handle, ctypes.c_int()),
                "compute_processes": self._compute_processes(handle),
            })
        return rows


def nvidia_smi() -> list[dict]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=uuid,power.draw,utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, check=True)
    rows = []
    for line in out.stdout.strip().splitlines():
        uuid, power, util = (part.strip() for part in line.split(","))
        def number(text):
            try:
                return float(text)
            except ValueError:
                return None
        rows.append({"uuid": uuid, "power_w": number(power), "energy_mj": None, "util_pct": number(util)})
    return rows


def rapl_domains() -> dict[str, Path]:
    domains = {}
    for path in sorted(Path("/sys/class/powercap").glob("intel-rapl:*")):
        energy = path / "energy_uj"
        try:
            int(energy.read_text())
        except (OSError, ValueError):
            continue
        name = (path / "name").read_text().strip() if (path / "name").exists() else path.name
        domains[f"{path.name}:{name}"] = path
    return domains


def cpu_jiffies() -> tuple[int, int] | None:
    try:
        fields = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
    except (OSError, ValueError, IndexError):
        return None
    idle = fields[3] + (fields[4] if len(fields) > 4 else 0)
    return sum(fields) - idle, sum(fields)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=0.2)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--max-seconds", type=float, default=6 * 3600)
    args = parser.parse_args()
    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    if args.stop_file:
        # Strg+C trifft die ganze Prozessgruppe. Der Sampler darf dann nicht vor dem
        # Skript enden, sonst fehlt der letzte Messpunkt nach der Endmarke.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    else:
        signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))
    parent = os.getppid()
    try:
        nvml, method = Nvml(), "nvml"
    except OSError as exc:
        nvml, method = None, f"nvidia-smi (NVML nicht verfügbar: {exc})"
    rapl = rapl_domains()
    rapl_max = {}
    for name, path in rapl.items():
        try:
            rapl_max[name] = int((path / "max_energy_range_uj").read_text())
        except (OSError, ValueError):
            pass
    header = {"type": "header", "utc": time.time(), "method": method, "interval_s": args.interval,
              "driver": nvml.driver if nvml else None, "gpus": nvml.uuids if nvml else None,
              "rapl_domains": {k: str(v) for k, v in rapl.items()},
              "rapl_max_uj": rapl_max,
              "rapl_hinweis": None if rapl else "RAPL nicht ohne root lesbar: keine CPU-Energie",
              "note": "GPU = nur Grafikkarte; RAPL = nur CPU-Paket/DRAM; kein Ganzrechner-Wert"}
    until = time.monotonic() + args.max_seconds
    with args.output.open("x") as out:
        out.write(json.dumps(header) + "\n")
        while True:
            # Erst prüfen, dann messen: Nach dem Stoppsignal folgt noch ein letzter Messpunkt.
            last = (stop["now"] or time.monotonic() >= until
                    or (args.stop_file is not None and (args.stop_file.exists() or os.getppid() != parent)))
            started = time.monotonic()
            sample = {"type": "sample", "utc": time.time(), "mono_ns": time.monotonic_ns()}
            try:
                sample["gpu"] = nvml.read() if nvml else nvidia_smi()
            except Exception as exc:  # Messlücke protokollieren statt abbrechen
                sample["gpu"], sample["error"] = [], str(exc)
            if rapl:
                sample["rapl_uj"] = {}
                for name, path in rapl.items():
                    try:
                        sample["rapl_uj"][name] = int((path / "energy_uj").read_text())
                    except (OSError, ValueError):
                        sample["rapl_uj"][name] = None
            sample["cpu_jiffies"] = cpu_jiffies()
            out.write(json.dumps(sample) + "\n")
            out.flush()
            if last:
                break
            time.sleep(max(0.0, args.interval - (time.monotonic() - started)))
        os.fsync(out.fileno())


if __name__ == "__main__":
    main()
