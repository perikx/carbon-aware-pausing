"""Nachgebautes kubectl für die Tests von uni_alles.sh: Pods laufen als lokale Prozesse.

Kennt nur, was der Trainingsschritt braucht: create -f - (Pod), get pod NAME -o jsonpath,
logs NAME, delete. hostPath-Mounts werden auf die Pfade des Rechners zurückgebogen,
"python" wird zu FAKE_PYTHON. Zustand liegt in FAKE_KUBE_DIR.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

STATE = Path(os.environ["FAKE_KUBE_DIR"])


def strip(args: list[str]) -> list[str]:
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
        elif a in ("--context", "-n"):
            skip = True
        elif not a.startswith("--request-timeout"):
            out.append(a)
    return out


def command_for(pod: dict) -> list[str]:
    container = pod["spec"]["containers"][0]
    volumes = {v["name"]: v["hostPath"]["path"] for v in pod["spec"].get("volumes", [])}
    mounts = sorted(((m["mountPath"], volumes[m["name"]]) for m in container.get("volumeMounts", [])),
                    key=lambda m: -len(m[0]))
    cmd = []
    for arg in container["command"]:
        for inside, host in mounts:
            if arg == inside or arg.startswith(inside + "/"):
                arg = host + arg[len(inside):]
                break
        cmd.append(arg)
    if cmd[0] == "python":
        cmd[0] = os.environ["FAKE_PYTHON"]
    return cmd


def main() -> int:
    args = strip(sys.argv[1:])
    STATE.mkdir(parents=True, exist_ok=True)
    if args[:1] == ["_run"]:
        name = args[1]
        pod = json.loads((STATE / f"{name}.json").read_text())
        with (STATE / f"{name}.log").open("w") as log:
            rc = subprocess.call(command_for(pod), stdout=log, stderr=subprocess.STDOUT)
        (STATE / f"{name}.rc").write_text(str(rc))
        return 0
    if args[:2] == ["create", "-f"]:
        pod = json.load(sys.stdin)
        name = pod["metadata"]["name"]
        (STATE / f"{name}.json").write_text(json.dumps(pod))
        (STATE / f"{name}.rc").unlink(missing_ok=True)
        subprocess.Popen([sys.executable, __file__, "_run", name], start_new_session=True)
        print(f"pod/{name} created")
        return 0
    if args[:2] == ["get", "pod"]:
        name, path = args[2], args[-1]
        if not (STATE / f"{name}.json").exists():
            return 1
        if path == "jsonpath={.status.phase}":
            rc = STATE / f"{name}.rc"
            print("Running" if not rc.exists() else ("Succeeded" if rc.read_text() == "0" else "Failed"), end="")
        return 0
    if args[:1] == ["logs"]:
        log = STATE / f"{args[1]}.log"
        print(log.read_text() if log.exists() else "", end="")
        return 0
    if args[:1] == ["delete"]:
        return 0
    print("fake kubectl kennt nicht: " + " ".join(args), file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
