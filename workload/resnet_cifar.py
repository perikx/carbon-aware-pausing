"""Echtes Trainingsjob für den Messlauf: ResNet-18 auf CIFAR-10, mit Pause und Fortsetzen.

Läuft im GPU-Image des Piloten (CPython 3.13.5, PyTorch 2.10.0, ohne torchvision und
numpy) und braucht nur die Standardbibliothek und torch. Datei und Daten werden per
hostPath in den Pod gelegt, darum ändert sich am Image und an m1/ nichts.

  train    trainiert bis --steps; mit --stop-at S hält der Prozess an der Schrittgrenze S
           an, schreibt einen Checkpoint und endet (Exit 0). --resume lädt ihn wieder.
  compare  prüft, ob ein unterbrochener Lauf bitgleich zum durchgehenden ist.

Daten: CIFAR-10 in der Binärfassung (cifar-10-binary.tar.gz, ohne pickle). Die
Datenreihenfolge und die Augmentierung hängen nur von Seed und Schritt ab, nicht
vom Prozess. Darum ist der Lauf nach einer Pause bitgleich zum durchgehenden Lauf,
solange GPU, Treiber und Software gleich bleiben.

Ereignisse (eine JSON-Zeile je Ereignis, utc = time.time()) in <out>/events.jsonl:
  start, data_loaded, initialized | restore_begin + restored, first_update_done,
  losses (je --log-every Schritte), checkpoint_begin, checkpoint_committed, exit,
  finished, error.

    python resnet_cifar.py train --data cifar-10-binary.tar.gz --out DIR --steps N [--stop-at S] [--resume]
    python resnet_cifar.py compare REF_DIR PAUSED_DIR [--json-out DATEI]
"""
from __future__ import annotations

import time

PROCESS_START = time.time()  # vor dem Import von torch: der Import gehört zum Neustart

import os

# cuBLAS liest das beim Anlegen seines Handles; im GPU-Image ist es schon gesetzt.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import sys
import tarfile
import traceback

import torch
import torch.nn as nn
import torch.nn.functional as F

TRAIN_MEMBERS = [f"cifar-10-batches-bin/data_batch_{i}.bin" for i in range(1, 6)]
TEST_MEMBER = "cifar-10-batches-bin/test_batch.bin"
RECORD = 1 + 3 * 32 * 32
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
CONFIG_KEYS = ("steps", "seed", "batch", "width", "lr", "momentum", "weight_decay",
               "precision", "data_sha256")


# ---------------------------------------------------------------- Ereignisse

class Events:
    def __init__(self, out: Path, label: str):
        self.path = out / "events.jsonl"
        self.label = label

    def __call__(self, event: str, **fields) -> None:
        row = {"event": event, "utc": time.time(), "monotonic_ns": time.monotonic_ns(),
               "label": self.label, "pid": os.getpid(), **fields}
        with self.path.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            os.fsync(stream.fileno())


# ---------------------------------------------------------------- Daten

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _inhalt(h, obj) -> None:
    if isinstance(obj, torch.Tensor):
        t = obj.detach().cpu().contiguous()
        h.update(f"T{t.dtype}{tuple(t.shape)}".encode())
        n = t.numel() * t.element_size()
        if n:
            h.update((ctypes.c_char * n).from_address(t.data_ptr()))
    elif isinstance(obj, dict):
        h.update(f"D{len(obj)}".encode())
        for key in sorted(obj, key=lambda k: (type(k).__name__, str(k))):
            h.update(f"K{type(key).__name__}:{key};".encode())
            _inhalt(h, obj[key])
    elif isinstance(obj, (list, tuple)):
        h.update(f"L{len(obj)}".encode())
        for item in obj:
            _inhalt(h, item)
    else:
        h.update(f"S{type(obj).__name__}:{obj!r};".encode())


def inhalt_sha256(obj) -> str:
    """Prüfsumme über den Inhalt eines Zustands: jeder Schlüssel, jeder Tensor (Typ, Form, Bytes) und
    jeder Einzelwert, Wörterbücher in sortierter Reihenfolge. Sie hängt nicht davon ab, wie
    torch.save die Datei aufbaut: Zwei Dateien gleichen Inhalts können sich in den Bytes
    unterscheiden, etwa wenn ein mehrfach vorkommendes Objekt einmal als Verweis und einmal als
    Kopie abgelegt ist."""
    h = hashlib.sha256()
    _inhalt(h, obj)
    return h.hexdigest()


def _records(raw: bytes, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    if len(raw) % RECORD:
        raise ValueError(f"{name}: {len(raw)} Bytes sind kein Vielfaches von {RECORD}")
    rows = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(-1, RECORD)
    labels = rows[:, 0].long()
    if int(labels.max()) > 9:
        raise ValueError(f"{name}: Label über 9, keine CIFAR-10-Binärdatei")
    return rows[:, 1:].reshape(-1, 3, 32, 32).clone(), labels.clone()


def load_cifar(tar_path: Path) -> dict:
    """Train- und Testteil als uint8-Tensoren [N, 3, 32, 32] und Labels [N]."""
    parts = {}
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in TRAIN_MEMBERS + [TEST_MEMBER]:
            info = tar.getmember(member)
            if not info.isfile():
                raise ValueError(f"{member} ist keine Datei")
            parts[member] = _records(tar.extractfile(info).read(), member)
    xs, ys = zip(*(parts[m] for m in TRAIN_MEMBERS))
    return {"train_x": torch.cat(xs), "train_y": torch.cat(ys),
            "test_x": parts[TEST_MEMBER][0], "test_y": parts[TEST_MEMBER][1]}


def normalize(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x.float() / 255 - mean) / std


def _generator(seed: int, stream: int, index: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed((seed * 1_000_003 + stream * 7_919 + index) % (2 ** 63))
    return g


def batch_indices(step: int, n: int, batch: int, seed: int) -> torch.Tensor:
    """Indizes des Batches zu einem Schritt: je Epoche eine eigene Permutation, Rest verworfen."""
    per_epoch = n // batch
    epoch, pos = divmod(step, per_epoch)
    perm = torch.randperm(n, generator=_generator(seed, 1, epoch))
    return perm[pos * batch:(pos + 1) * batch]


def augment(x: torch.Tensor, step: int, seed: int) -> torch.Tensor:
    """Zufallsausschnitt (Rand 4) und Spiegelung, Zufall nur aus Seed und Schritt."""
    b = x.shape[0]
    g = _generator(seed, 2, step)
    offsets = torch.randint(0, 9, (b, 2), generator=g).to(x.device)
    flip = (torch.rand(b, generator=g) < 0.5).to(x.device)
    padded = F.pad(x, (4, 4, 4, 4))
    ar = torch.arange(32, device=x.device)
    rows = (offsets[:, 0:1] + ar).view(b, 1, 32, 1)
    cols = (offsets[:, 1:2] + ar).view(b, 1, 1, 32)
    bi = torch.arange(b, device=x.device).view(b, 1, 1, 1)
    ci = torch.arange(3, device=x.device).view(1, 3, 1, 1)
    out = padded[bi, ci, rows, cols]
    return torch.where(flip.view(b, 1, 1, 1), out.flip(3), out)


# ---------------------------------------------------------------- Modell

class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.short = nn.Sequential()
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.short(x))


class ResNet18(nn.Module):
    """CIFAR-Variante: 3x3-Stem ohne Maxpool, Blöcke [2, 2, 2, 2]. width=64 ist das Original."""

    def __init__(self, width: int = 64, classes: int = 10):
        super().__init__()
        w = [width, 2 * width, 4 * width, 8 * width]
        self.stem = nn.Sequential(nn.Conv2d(3, w[0], 3, 1, 1, bias=False), nn.BatchNorm2d(w[0]), nn.ReLU())
        layers, cin = [], w[0]
        for i, cout in enumerate(w):
            for j in range(2):
                layers.append(BasicBlock(cin, cout, 2 if (i > 0 and j == 0) else 1))
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(cin, classes)

    def forward(self, x):
        # mean statt AdaptiveAvgPool2d: dessen CUDA-Rückwärtspass ist nicht deterministisch.
        return self.fc(self.layers(self.stem(x)).mean(dim=(2, 3)))


def loss_fn(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # Nur elementweise Operationen: deterministisch auf jeder Hardware.
    return -(F.log_softmax(logits.float(), dim=1) * F.one_hot(y, logits.shape[1])).sum(1).mean()


def lr_at(step: int, cfg: dict) -> float:
    return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * step / cfg["steps"]))


def setup_determinism(precision: str) -> None:
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    tf32 = precision == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32


# ---------------------------------------------------------------- Checkpoint

def atomic_save(obj, path: Path) -> int:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as stream:
        torch.save(obj, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return path.stat().st_size


def state(model, optimizer, step: int, cfg: dict) -> dict:
    return {"step": step, "config": cfg, "model": model.state_dict(), "optimizer": optimizer.state_dict()}


# ---------------------------------------------------------------- Training

def evaluate(model, data: dict, device, precision: str) -> float:
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(data["test_y"]), 1000):
            x = normalize(data["test_x"][i:i + 1000].to(device))
            with autocast(device, precision):
                logits = model(x)
            correct += int((logits.argmax(1) == data["test_y"][i:i + 1000].to(device)).sum())
    model.train()
    return correct / len(data["test_y"])


def autocast(device, precision: str):
    if precision == "bf16":
        return torch.autocast(device.type, dtype=torch.bfloat16)
    return torch.autocast(device.type, enabled=False)


def train(args) -> int:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    log = Events(out, args.label)
    control = None
    if args.carbon_policy is not None or args.carbon_deadline is not None or args.carbon_mode != "d-vorsichtig":
        # Wait for the planned start before CUDA holds a context: the wait is idle time.
        from carbon_control import start, check, committed, expire
        control = start(args, log)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    log("start", process_start=PROCESS_START, device=str(device), torch=torch.__version__,
        python=sys.version.split()[0], stop_at=args.stop_at, resume=args.resume,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)
    setup_determinism(args.precision)

    data_sha = sha256_file(args.data)
    data = load_cifar(args.data)
    train_x, train_y = data["train_x"].to(device), data["train_y"].to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    log("data_loaded", data_sha256=data_sha, train=len(train_y), test=len(data["test_y"]))

    cfg = {"steps": args.steps, "seed": args.seed, "batch": args.batch, "width": args.width,
           "lr": args.lr, "momentum": 0.9, "weight_decay": 5e-4, "precision": args.precision,
           "data_sha256": data_sha}
    torch.manual_seed(args.seed)
    model = ResNet18(args.width).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"],
                                weight_decay=cfg["weight_decay"])
    ckpt = out / "ckpt.pt"
    step = 0
    if args.resume:
        log("restore_begin", checkpoint=str(ckpt))
        saved = torch.load(ckpt, map_location=device, weights_only=True)
        if {k: saved["config"][k] for k in CONFIG_KEYS} != {k: cfg[k] for k in CONFIG_KEYS}:
            raise ValueError(f"Checkpoint-Konfiguration {saved['config']} passt nicht zu {cfg}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        step = saved["step"]
        if control and step != control[2]["pause"]["step"]:
            raise ValueError("restored step differs from the forecast checkpoint")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        log("restored", step=step, bytes=ckpt.stat().st_size)
    else:
        log("initialized", step=0, config=cfg,
            parameters=sum(p.numel() for p in model.parameters()))

    stop_at = args.stop_at if args.stop_at is not None else cfg["steps"]
    if not step < stop_at <= cfg["steps"]:
        raise ValueError(f"Schritt {step} liegt nicht vor dem Halt bei {stop_at} (gesamt {cfg['steps']})")
    model.train()
    losses = torch.zeros(args.log_every, device=device)
    pending, first_step, t_first, saved = 0, step, None, False
    while step < stop_at:
        if control and check(control, step, log):
            if pending:
                log("losses", first=step - pending, values=losses[:pending].tolist())
                pending = 0
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            log("checkpoint_begin", step=step)
            size = atomic_save(state(model, optimizer, step, cfg), ckpt)
            log("checkpoint_committed", step=step, bytes=size)
            # Like the M1 READY check: exit only if resume and finish still fit.
            if committed(control, ckpt, step, log):
                stop_at, saved = step, True
                break
        idx = batch_indices(step, len(train_y), cfg["batch"], cfg["seed"]).to(device)
        x = augment(normalize(train_x[idx]), step, cfg["seed"])
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, cfg)
        with autocast(device, cfg["precision"]):
            logits = model(x)
        loss = loss_fn(logits, train_y[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses[pending] = loss.detach()
        pending += 1
        step += 1
        if step == first_step + 1:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_first = time.time()
            log("first_update_done", step=step)
        if pending == args.log_every or step == stop_at:
            log("losses", first=step - pending, values=losses[:pending].tolist())
            pending = 0

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_last = time.time()
    if step < cfg["steps"]:
        if not saved:
            log("checkpoint_begin", step=step)
            size = atomic_save(state(model, optimizer, step, cfg), ckpt)
            log("checkpoint_committed", step=step, bytes=size)
        log("exit", step=step, steps_this_process=step - first_step,
            train_seconds=t_last - t_first if t_first else None)
        return 0
    acc = evaluate(model, data, device, cfg["precision"])
    if control:
        expire(control)
    size = atomic_save({"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict()},
                       out / "final.pt")
    if control:
        expire(control)  # a final result written after the deadline does not count
    log("finished", step=step, test_accuracy=acc, final_bytes=size,
        steps_this_process=step - first_step, train_seconds=t_last - t_first if t_first else None)
    log("exit", step=step)
    return 0


# ---------------------------------------------------------------- Vergleich

def losses_by_step(events: Path) -> dict[int, list[float]]:
    found: dict[int, list[float]] = {}
    for line in events.read_text().splitlines():
        row = json.loads(line)
        if row.get("event") == "losses":
            for i, v in enumerate(row["values"]):
                found.setdefault(row["first"] + i, []).append(v)
    return found


def compare(ref: Path, paused: Path) -> dict:
    a = torch.load(ref / "final.pt", map_location="cpu", weights_only=True)
    b = torch.load(paused / "final.pt", map_location="cpu", weights_only=True)
    diff = []
    for k in sorted(set(a["model"]) | set(b["model"])):
        ta, tb = a["model"].get(k), b["model"].get(k)
        if ta is None or tb is None or ta.dtype != tb.dtype or ta.shape != tb.shape or not torch.equal(ta, tb):
            diff.append(f"model.{k}")
    oa, ob = a["optimizer"]["state"], b["optimizer"]["state"]
    for k in sorted(set(oa) | set(ob)):
        for name in sorted(set(oa.get(k, {})) | set(ob.get(k, {}))):
            ta, tb = oa.get(k, {}).get(name), ob.get(k, {}).get(name)
            if isinstance(ta, torch.Tensor) and isinstance(tb, torch.Tensor):
                same = ta.dtype == tb.dtype and ta.shape == tb.shape and torch.equal(ta, tb)
            else:
                same = not isinstance(ta, torch.Tensor) and not isinstance(tb, torch.Tensor) and ta == tb
            if not same:
                diff.append(f"optimizer.{k}.{name}")
    la, lb = losses_by_step(ref / "events.jsonl"), losses_by_step(paused / "events.jsonl")
    trace_valid = all(set(trace) == set(range(final["step"])) and all(len(v) == 1 for v in trace.values())
                      for trace, final in ((la, a), (lb, b)))
    doppelt = sorted(s for s, v in lb.items() if len(v) > 1)
    loss_diff = sorted(s for s in set(la) | set(lb) if la.get(s, [None])[-1] != lb.get(s, [None])[-1])
    inhalt = {"referenz": inhalt_sha256(a), "pausiert": inhalt_sha256(b)}
    result = {"identisch": (not diff and not loss_diff and trace_valid and a["step"] == b["step"]
                            and inhalt["referenz"] == inhalt["pausiert"]),
              "loss_verlauf_vollstaendig_und_eindeutig": trace_valid,
              "schritte": [a["step"], b["step"]], "tensoren_verschieden": diff[:20],
              "anzahl_tensoren_verschieden": len(diff), "loss_schritte": len(la),
              "loss_verschieden": loss_diff[:20], "anzahl_loss_verschieden": len(loss_diff),
              "doppelt_gelaufene_schritte": len(doppelt),
              "inhalt_sha256": inhalt,
              "sha256": {"referenz": sha256_file(ref / "final.pt"), "pausiert": sha256_file(paused / "final.pt")}}
    return result


# ---------------------------------------------------------------- CLI

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--steps", type=int, required=True)
    t.add_argument("--stop-at", type=int)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--carbon-policy", type=Path)
    t.add_argument("--carbon-deadline", type=float)
    t.add_argument("--carbon-mode", choices=("d-vorsichtig", "start-only"), default="d-vorsichtig")
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--batch", type=int, default=128)
    t.add_argument("--width", type=int, default=64)
    t.add_argument("--lr", type=float, default=0.1)
    t.add_argument("--precision", choices=("fp32", "tf32", "bf16"), default="bf16")
    t.add_argument("--device", default="auto")
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--label", default=os.environ.get("HOSTNAME", "lokal"))
    c = sub.add_parser("compare")
    c.add_argument("ref", type=Path)
    c.add_argument("paused", type=Path)
    c.add_argument("--json-out", type=Path, help="Ergebnis zusätzlich in diese Datei")
    args = parser.parse_args(argv)
    if args.cmd == "compare":
        result = compare(args.ref, args.paused)
        print(json.dumps(result, indent=2))
        if args.json_out:
            args.json_out.write_text(json.dumps(result, indent=2) + "\n")
        return 0 if result["identisch"] else 1
    try:
        return train(args)
    except BaseException:
        args.out.mkdir(parents=True, exist_ok=True)
        Events(args.out, args.label)("error", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    sys.exit(main())
