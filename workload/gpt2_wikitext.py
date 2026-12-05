"""Zweiter Trainingsjob für den Messlauf: GPT-2 small auf WikiText-103 feintunen, mit Pause
und Fortsetzen.

Gegenstück zu resnet_cifar.py mit mehr Zustand: AdamW (zwei Puffer je Gewicht), Warmup,
Dropout und ein Checkpoint von rund 1,5 GB statt 89 MB. Gleiche Befehle, gleiche Ereignisse,
gleicher Bitvergleich, darum laufen uni_alles.sh und die Auswertung unverändert darüber.
Braucht nur die Standardbibliothek und torch (kein transformers, kein tiktoken): Die
vortrainierten Gewichte und die fertig tokenisierten Daten liegen als Dateien bereit
(gpt2_daten.py erzeugt sie einmal auf einem Rechner mit Internet).

  train    feintunt bis --steps; --stop-at S hält an der Schrittgrenze S an, schreibt einen
           Checkpoint und endet (Exit 0). --resume lädt ihn wieder.
  compare  prüft, ob ein unterbrochener Lauf bitgleich zum durchgehenden ist.
  pruefe   lädt Gewichte und Testdaten und misst die Perplexity ohne Training (rund 30 bis
           40 erwartet; vertauschte Gewichte oder ein falscher Tokenizer geben weit über 100).

Was nach einer Pause gleich sein muss: Gewichte, AdamW-Zustand, Schrittzähler und der
Zustand des Zufallsgenerators, aus dem die Dropout-Masken kommen. Der Generator-Zustand
steht deshalb im Checkpoint. Lernrate, Datenreihenfolge und Batches hängen nur von Seed
und Schritt ab. Die Attention ist ausgeschrieben (Matrixprodukt, Softmax, Dropout) wie im
ursprünglichen GPT-2-Code, ohne die zusammengefassten Attention-Kernel von PyTorch.

Daten im Ordner --data:
  gpt2-124M.safetensors   Gewichte von Hugging Face (openai-community/gpt2), unverändert
  wikitext103-train.u16   GPT-2-Token als uint16 (little endian), ein Token je zwei Bytes
  wikitext103-test.u16    Testteil, für die Perplexity

    python gpt2_wikitext.py train --data DIR --out DIR --steps N [--stop-at S] [--resume]
    python gpt2_wikitext.py compare REF_DIR PAUSED_DIR [--json-out DATEI]
    python gpt2_wikitext.py pruefe --data DIR [--max-perplexity 100]
"""
from __future__ import annotations

import time

PROCESS_START = time.time()  # vor dem Import von torch: der Import gehört zum Neustart

import argparse
import json
import math
import os
from pathlib import Path
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
import resnet_cifar as R  # noqa: E402  Ereignisse, Checkpoint-Datei, Determinismus, Vergleich

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

WEIGHTS = "gpt2-124M.safetensors"
TRAIN = "wikitext103-train.u16"
TEST = "wikitext103-test.u16"
CONFIG_KEYS = ("steps", "seed", "batch", "block", "lr", "warmup", "weight_decay", "dropout", "clip",
               "precision", "train_sha256", "test_sha256")
# Im Original gespeicherte Puffer (Dreiecksmaske) und das an wte gebundene Ausgabegewicht.
IGNORED = (".attn.bias", ".attn.masked_bias", "lm_head.weight")


# ---------------------------------------------------------------- Daten

def read_safetensors(path: Path) -> dict[str, torch.Tensor]:
    """float32-Tensoren einer safetensors-Datei: 8 Bytes Kopflänge, JSON-Kopf, dann die Rohdaten."""
    raw = bytearray(path.read_bytes())
    n = int.from_bytes(raw[:8], "little")
    if not 2 <= n <= len(raw) - 8:
        raise ValueError(f"{path.name}: keine safetensors-Datei")
    header = json.loads(bytes(raw[8:8 + n]))
    out = {}
    for name, meta in header.items():
        key = name.removeprefix("transformer.")
        if name == "__metadata__" or key.endswith(IGNORED):
            continue
        begin, end = meta["data_offsets"]
        count = math.prod(meta["shape"])
        if meta["dtype"] != "F32" or end - begin != 4 * count or 8 + n + end > len(raw):
            raise ValueError(f"{path.name}: {name} ist kein vollständiger float32-Tensor")
        out[key] = torch.frombuffer(raw, dtype=torch.float32, count=count, offset=8 + n + begin).reshape(meta["shape"])
    return out


def architecture(weights: dict[str, torch.Tensor]) -> dict:
    """Größe des Netzes aus den Formen der Gewichte (GPT-2: 64 Dimensionen je Attention-Kopf)."""
    vocab, n_embd = weights["wte.weight"].shape
    layers = {int(k.split(".")[1]) for k in weights if k.startswith("h.")}
    return {"vocab": vocab, "n_ctx": weights["wpe.weight"].shape[0], "n_embd": n_embd,
            "n_layer": len(layers), "n_head": max(1, n_embd // 64)}


def load_tokens(path: Path, vocab: int | None = None) -> torch.Tensor:
    raw = path.read_bytes()
    if not raw or len(raw) % 2:
        raise ValueError(f"{path.name}: {len(raw)} Bytes sind keine uint16-Tokenfolge")
    if sys.byteorder != "little":
        raise ValueError("Tokendateien sind little endian, dieser Rechner nicht")
    tokens = torch.frombuffer(bytearray(raw), dtype=torch.int16).to(torch.int32) & 0xFFFF
    if vocab is not None and int(tokens.max()) >= vocab:
        raise ValueError(f"{path.name}: Token {int(tokens.max())} liegt außerhalb des Vokabulars ({vocab})")
    return tokens


class Batches:
    """Batch zu einem Schritt: je Epoche eine eigene Permutation der Blöcke, Rest verworfen.
    Hängt nur von Seed und Schritt ab, nicht vom Prozess."""

    def __init__(self, tokens: torch.Tensor, block: int, batch: int, seed: int):
        self.tokens, self.block, self.batch, self.seed = tokens, block, batch, seed
        self.blocks = (len(tokens) - 1) // block
        self.per_epoch = self.blocks // batch
        if self.per_epoch < 1:
            raise ValueError(f"{len(tokens)} Token reichen nicht für einen Batch ({batch} x {block})")
        self.offsets = torch.arange(block + 1, device=tokens.device)
        self._epoch, self._perm = -1, None

    def starts(self, step: int) -> torch.Tensor:
        epoch, pos = divmod(step, self.per_epoch)
        if epoch != self._epoch:
            self._epoch = epoch
            self._perm = torch.randperm(self.blocks, generator=R._generator(self.seed, 1, epoch))
        return self._perm[pos * self.batch:(pos + 1) * self.batch] * self.block

    def __call__(self, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = self.starts(step).to(self.tokens.device).view(-1, 1) + self.offsets
        chunk = self.tokens[idx].long()
        return chunk[:, :-1], chunk[:, 1:]


# ---------------------------------------------------------------- Modell

class Conv1D(nn.Module):
    """Lineare Schicht wie in GPT-2: Gewicht [ein, aus], also ohne Umdrehen aus der Datei ladbar."""

    def __init__(self, nin: int, nout: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(nin, nout))
        self.bias = nn.Parameter(torch.empty(nout))

    def forward(self, x):
        return x @ self.weight + self.bias


class Norm(nn.Module):
    def __init__(self, n: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n))
        self.bias = nn.Parameter(torch.empty(n))

    def forward(self, x):
        return F.layer_norm(x, x.shape[-1:], self.weight, self.bias, 1e-5)


class Table(nn.Module):
    def __init__(self, rows: int, n: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(rows, n))


class Attention(nn.Module):
    def __init__(self, n: int, heads: int, dropout: float):
        super().__init__()
        self.c_attn, self.c_proj = Conv1D(n, 3 * n), Conv1D(n, n)
        self.heads, self.dropout = heads, dropout

    def forward(self, x, mask):
        b, t, c = x.shape
        q, k, v = (part.view(b, t, self.heads, c // self.heads).transpose(1, 2)
                   for part in self.c_attn(x).split(c, dim=2))
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(c // self.heads))
        att = att.masked_fill(mask[:t, :t], float("-inf")).softmax(dim=-1)
        att = F.dropout(att, self.dropout, self.training)
        y = (att @ v).transpose(1, 2).reshape(b, t, c)
        return F.dropout(self.c_proj(y), self.dropout, self.training)


class MLP(nn.Module):
    def __init__(self, n: int, dropout: float):
        super().__init__()
        self.c_fc, self.c_proj = Conv1D(n, 4 * n), Conv1D(4 * n, n)
        self.dropout = dropout

    def forward(self, x):
        return F.dropout(self.c_proj(F.gelu(self.c_fc(x), approximate="tanh")), self.dropout, self.training)


class Block(nn.Module):
    def __init__(self, n: int, heads: int, dropout: float):
        super().__init__()
        self.ln_1, self.attn = Norm(n), Attention(n, heads, dropout)
        self.ln_2, self.mlp = Norm(n), MLP(n, dropout)

    def forward(self, x, mask):
        x = x + self.attn(self.ln_1(x), mask)
        return x + self.mlp(self.ln_2(x))


class GPT2(nn.Module):
    """GPT-2 mit den Parameternamen der Originaldatei. Die Gewichte sind leer, bis sie aus
    der Datei oder dem Checkpoint geladen sind. Die Ausgabeschicht teilt sich wte."""

    def __init__(self, arch: dict, dropout: float):
        super().__init__()
        n = arch["n_embd"]
        self.wte, self.wpe = Table(arch["vocab"], n), Table(arch["n_ctx"], n)
        self.h = nn.ModuleList(Block(n, arch["n_head"], dropout) for _ in range(arch["n_layer"]))
        self.ln_f = Norm(n)
        self.dropout = dropout
        self.register_buffer("mask", torch.ones(arch["n_ctx"], arch["n_ctx"], dtype=torch.bool).triu(1),
                             persistent=False)

    def forward(self, idx):
        x = F.embedding(idx, self.wte.weight) + self.wpe.weight[:idx.shape[1]]
        x = F.dropout(x, self.dropout, self.training)
        for block in self.h:
            x = block(x, self.mask)
        return self.ln_f(x) @ self.wte.weight.t()


def loss_fn(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # Je Zeile genau ein Index: Der Rückwärtspass summiert nichts auf, also keine Reihenfolgefrage.
    logp = F.log_softmax(logits.float().view(-1, logits.shape[-1]), dim=1)
    return -logp.gather(1, y.reshape(-1, 1)).mean()


def lr_at(step: int, cfg: dict) -> float:
    """Linearer Warmup, dann Cosinus bis 0. Reine Funktion des Schritts, also kein Zustand."""
    if step < cfg["warmup"]:
        return cfg["lr"] * (step + 1) / cfg["warmup"]
    return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])))


def make_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    decay = [p for p in model.parameters() if p.dim() >= 2]
    rest = [p for p in model.parameters() if p.dim() < 2]  # Bias und LayerNorm ohne Weight Decay
    return torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                              {"params": rest, "weight_decay": 0.0}], lr=cfg["lr"])


# ---------------------------------------------------------------- Zufall und Checkpoint

def rng_state(device) -> dict:
    out = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        out["cuda"] = torch.cuda.get_rng_state(device)
    return out


def restore_rng(saved: dict, device) -> None:
    torch.set_rng_state(saved["cpu"].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state(saved["cuda"].cpu(), device)


def interned(obj):
    """Gleicher Inhalt, aber alle Schlüssel als internierte Zeichenketten.

    torch.save schreibt eine Zeichenkette nur beim ersten Vorkommen aus und verweist danach
    auf dasselbe Objekt. Nach dem Laden eines Checkpoints sind die Schlüssel des Optimierers
    ("step", "exp_avg") eigene Objekte, im durchgehenden Lauf nicht. Ohne diesen Schritt
    hätte final.pt bei gleichem Inhalt je nach Vorgeschichte andere Bytes und eine andere sha256."""
    if isinstance(obj, dict):
        return {(sys.intern(k) if type(k) is str else k): interned(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(interned(v) for v in obj)
    return obj


def state(model, optimizer, step: int, cfg: dict | None, device) -> dict:
    out = {"step": step, "config": cfg, "model": model.state_dict(), "optimizer": interned(optimizer.state_dict()),
           "rng": rng_state(device)}
    if cfg is None:
        del out["config"]  # final.pt wie beim ResNet-Job ohne Konfiguration
    return out


# ---------------------------------------------------------------- Training

def evaluate(model, tokens: torch.Tensor, block: int, device, precision: str, max_blocks: int | None = None) -> float:
    """Mittlerer Verlust je Token über den Testteil, in Blöcken ohne Überlappung."""
    blocks = (len(tokens) - 1) // block
    if max_blocks:
        blocks = min(blocks, max_blocks)
    if blocks < 1:
        raise ValueError(f"{len(tokens)} Token reichen nicht für einen Testblock ({block})")
    offsets = torch.arange(block + 1, device=device)
    model.eval()
    total = torch.zeros((), dtype=torch.float64, device=device)
    with torch.no_grad():
        for i in range(0, blocks, 8):
            starts = torch.arange(i, min(i + 8, blocks), device=device) * block
            chunk = tokens[starts.view(-1, 1) + offsets].long()
            with R.autocast(device, precision):
                logits = model(chunk[:, :-1])
            total += loss_fn(logits, chunk[:, 1:]).double() * len(starts)
    model.train()
    return float(total / blocks)


def perplexity(loss: float) -> float:
    return math.exp(min(loss, 700.0))


def train(args) -> int:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    log = R.Events(out, args.label)
    control = None
    if args.carbon_policy is not None or args.carbon_deadline is not None or args.carbon_mode != "d-vorsichtig":
        # Wie beim ResNet-Job: Die Wartezeit bis zum geplanten Start liegt vor dem CUDA-Kontext.
        from carbon_control import start, check, committed, expire
        control = start(args, log)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    log("start", process_start=PROCESS_START, device=str(device), torch=torch.__version__,
        python=sys.version.split()[0], stop_at=args.stop_at, resume=args.resume,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)
    R.setup_determinism(args.precision)

    train_sha, test_sha = R.sha256_file(args.data / TRAIN), R.sha256_file(args.data / TEST)
    train_tok, test_tok = load_tokens(args.data / TRAIN).to(device), load_tokens(args.data / TEST).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    log("data_loaded", train_sha256=train_sha, test_sha256=test_sha, train=len(train_tok), test=len(test_tok))

    torch.manual_seed(args.seed)
    ckpt = out / "ckpt.pt"
    saved = weights = None
    if args.resume:
        # Das Fortsetzen braucht die vortrainierten Gewichte nicht mehr, nur den Checkpoint.
        log("restore_begin", checkpoint=str(ckpt))
        saved = torch.load(ckpt, map_location=device, weights_only=True)
        arch, weights_sha = saved["config"]["arch"], saved["config"]["weights_sha256"]
    else:
        weights = read_safetensors(args.data / WEIGHTS)
        arch, weights_sha = architecture(weights), R.sha256_file(args.data / WEIGHTS)
    if int(max(train_tok.max(), test_tok.max())) >= arch["vocab"]:
        raise ValueError(f"Token außerhalb des Vokabulars ({arch['vocab']})")
    block = min(args.block, arch["n_ctx"])
    batches = Batches(train_tok, block, args.batch, args.seed)
    cfg = {"workload": "GPT-2 small, WikiText-103", "steps": args.steps, "seed": args.seed, "batch": args.batch,
           "block": block, "lr": args.lr, "warmup": max(1, args.steps // 50), "weight_decay": 0.01,
           "dropout": args.dropout, "clip": 1.0, "precision": args.precision, "arch": arch,
           "steps_per_epoch": batches.per_epoch, "weights_sha256": weights_sha,
           "train_sha256": train_sha, "test_sha256": test_sha}
    model = GPT2(arch, cfg["dropout"]).to(device)
    optimizer = make_optimizer(model, cfg)
    step = 0
    if saved is not None:
        if {k: saved["config"][k] for k in CONFIG_KEYS} != {k: cfg[k] for k in CONFIG_KEYS}:
            raise ValueError(f"Checkpoint-Konfiguration {saved['config']} passt nicht zu {cfg}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"], device)
        step = saved["step"]
        saved = None
        if control and step != control[2]["pause"]["step"]:
            raise ValueError("restored step differs from the forecast checkpoint")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        log("restored", step=step, bytes=ckpt.stat().st_size)
    else:
        model.load_state_dict(weights)
        weights = None
        # Ohne Training gemessen: zeigt, dass Gewichte und Tokenizer zusammenpassen.
        start_loss = evaluate(model, test_tok, block, device, cfg["precision"])
        log("initialized", step=0, config=cfg, parameters=sum(p.numel() for p in model.parameters()),
            test_loss_start=start_loss, test_perplexity_start=perplexity(start_loss))

    stop_at = args.stop_at if args.stop_at is not None else cfg["steps"]
    if not step < stop_at <= cfg["steps"]:
        raise ValueError(f"Schritt {step} liegt nicht vor dem Halt bei {stop_at} (gesamt {cfg['steps']})")
    model.train()
    losses = torch.zeros(args.log_every, device=device)
    pending, first_step, t_first, written = 0, step, None, False
    while step < stop_at:
        if control and check(control, step, log):
            if pending:
                log("losses", first=step - pending, values=losses[:pending].tolist())
                pending = 0
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            log("checkpoint_begin", step=step)
            size = R.atomic_save(state(model, optimizer, step, cfg, device), ckpt)
            log("checkpoint_committed", step=step, bytes=size)
            # Nur beenden, wenn Fortsetzen und Fertigwerden noch in die Frist passen.
            if committed(control, ckpt, step, log):
                stop_at, written = step, True
                break
        x, y = batches(step)
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, cfg)
        with R.autocast(device, cfg["precision"]):
            logits = model(x)
        loss = loss_fn(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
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
        if not written:
            log("checkpoint_begin", step=step)
            size = R.atomic_save(state(model, optimizer, step, cfg, device), ckpt)
            log("checkpoint_committed", step=step, bytes=size)
        log("exit", step=step, steps_this_process=step - first_step,
            train_seconds=t_last - t_first if t_first else None)
        return 0
    test_loss = evaluate(model, test_tok, block, device, cfg["precision"])
    if control:
        expire(control)
    size = R.atomic_save(state(model, optimizer, step, None, device), out / "final.pt")
    if control:
        expire(control)  # ein Ergebnis nach der Frist zählt nicht
    log("finished", step=step, test_loss=test_loss, test_perplexity=perplexity(test_loss), final_bytes=size,
        steps_this_process=step - first_step, train_seconds=t_last - t_first if t_first else None)
    log("exit", step=step)
    return 0


# ---------------------------------------------------------------- Vergleich und Prüfung

def compare(ref: Path, paused: Path) -> dict:
    """Wie beim ResNet-Job (Gewichte, Optimiererzustand, Loss-Verlauf), dazu der Zufallsgenerator."""
    result = R.compare(ref, paused)
    a = torch.load(ref / "final.pt", map_location="cpu", weights_only=True)["rng"]
    b = torch.load(paused / "final.pt", map_location="cpu", weights_only=True)["rng"]
    diff = sorted(k for k in set(a) | set(b) if k not in a or k not in b or not torch.equal(a[k], b[k]))
    result["zufallsgenerator_verschieden"] = diff
    result["identisch"] = result["identisch"] and not diff
    return result


def pruefe(args) -> int:
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    weights = read_safetensors(args.data / WEIGHTS)
    arch = architecture(weights)
    model = GPT2(arch, 0.0)
    model.load_state_dict(weights)
    model.to(device)
    result = {"architektur": arch, "parameter": sum(p.numel() for p in model.parameters()),
              "sha256": {name: R.sha256_file(args.data / name) for name in (WEIGHTS, TRAIN, TEST)},
              "train_token": len(load_tokens(args.data / TRAIN, arch["vocab"]))}
    test_tok = load_tokens(args.data / TEST, arch["vocab"]).to(device)
    loss = evaluate(model, test_tok, min(args.block, arch["n_ctx"]), device, "fp32", args.blocks)
    result.update(test_token=len(test_tok), test_bloecke=args.blocks, test_perplexity=perplexity(loss))
    result["ok"] = args.max_perplexity is None or result["test_perplexity"] <= args.max_perplexity
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


# ---------------------------------------------------------------- CLI

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True, help="Ordner mit Gewichten und Tokendateien")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--steps", type=int, required=True)
    t.add_argument("--stop-at", type=int)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--carbon-policy", type=Path)
    t.add_argument("--carbon-deadline", type=float)
    t.add_argument("--carbon-mode", choices=("d-vorsichtig", "start-only"), default="d-vorsichtig")
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--block", type=int, default=1024, help="Token je Beispiel, höchstens der Kontext des Netzes")
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--dropout", type=float, default=0.1)
    t.add_argument("--precision", choices=("fp32", "tf32", "bf16"), default="bf16")
    t.add_argument("--device", default="auto")
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--label", default=os.environ.get("HOSTNAME", "lokal"))
    c = sub.add_parser("compare")
    c.add_argument("ref", type=Path)
    c.add_argument("paused", type=Path)
    c.add_argument("--json-out", type=Path, help="Ergebnis zusätzlich in diese Datei")
    p = sub.add_parser("pruefe")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--block", type=int, default=1024)
    p.add_argument("--blocks", type=int, default=16, help="so viele Testblöcke auswerten")
    p.add_argument("--max-perplexity", type=float)
    args = parser.parse_args(argv)
    if args.cmd == "compare":
        result = compare(args.ref, args.paused)
        print(json.dumps(result, indent=2))
        if args.json_out:
            args.json_out.write_text(json.dumps(result, indent=2) + "\n")
        return 0 if result["identisch"] else 1
    if args.cmd == "pruefe":
        return pruefe(args)
    try:
        return train(args)
    except BaseException:
        args.out.mkdir(parents=True, exist_ok=True)
        R.Events(args.out, args.label)("error", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    sys.exit(main())
