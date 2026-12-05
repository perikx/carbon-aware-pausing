"""Daten für den GPT-2-Job einmal vorbereiten, auf einem Rechner mit Internet.

Lädt die vortrainierten Gewichte von GPT-2 small und WikiText-103 von Hugging Face,
tokenisiert den Text mit dem GPT-2-Tokenizer und legt alles so ab, wie
gpt2_wikitext.py es liest. Der GPU-Rechner braucht danach weder Hugging Face noch
transformers oder tiktoken.

    pip install tiktoken pyarrow
    python gpt2_daten.py holen   ZIEL            Gewichte und Daten laden, tokenisieren, Prüfsummen
    python gpt2_daten.py teilen  ZIEL TEILE      in Teile unter 100 MB für den Branch daten-gpt2
    python gpt2_daten.py pruefen ZIEL            Prüfsummen gegen SHA256SUMS

Ergebnis in ZIEL:
  gpt2-124M.safetensors   unveränderte Datei model.safetensors von openai-community/gpt2
  wikitext103-train.u16   Trainingsteil als GPT-2-Token, uint16 little endian
  wikitext103-test.u16    Testteil
  SHA256SUMS, MANIFEST.json (Quellen, Stände, Tokenzahlen)

Lizenzen: GPT-2-Gewichte unter der Modified MIT License von OpenAI. WikiText-103 stammt
aus der Wikipedia (Merity et al. 2016) und steht unter CC BY-SA.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import urllib.request

HF = "https://huggingface.co"
MODEL = "openai-community/gpt2"
DATASET = "Salesforce/wikitext"
SUBSET = "wikitext-103-raw-v1"
FILES = {"weights": "gpt2-124M.safetensors", "train": "wikitext103-train.u16", "test": "wikitext103-test.u16"}
PART_BYTES = 90_000_000  # GitHub nimmt höchstens 100 MB je Datei
VOCAB = 50257
# Zwischen einem Zeichen und dem Leerzeichen vor dem nächsten Wort beginnt bei GPT-2 immer ein
# neues Token. Dort geteilt ergibt sich dieselbe Tokenfolge wie für den Text am Stück.
SAFE_CUT = re.compile(r"\S (?=\S)")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def get_json(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "gpt2-daten"}), timeout=60) as r:
        return json.load(r)


def commit(kind: str, repo: str, revision: str) -> str | None:
    """Commit, auf den revision gerade zeigt (kind: models oder datasets)."""
    try:
        return get_json(f"{HF}/api/{kind}/{repo}/revision/{revision}").get("sha")
    except Exception:
        return None


def download(url: str, target: Path) -> None:
    """Lädt url nach target, über eine .tmp-Datei."""
    tmp = target.with_name(target.name + ".tmp")
    request = urllib.request.Request(url, headers={"User-Agent": "gpt2-daten"})
    with urllib.request.urlopen(request, timeout=60) as response, tmp.open("wb") as stream:
        done, last = 0, time.time()
        for block in iter(lambda: response.read(1 << 20), b""):
            stream.write(block)
            done += len(block)
            if time.time() - last > 5:
                last = time.time()
                print(f"  {target.name}: {done / 1e6:.0f} MB", flush=True)
    tmp.replace(target)


def dataset_files(revision: str) -> dict[str, list[str]]:
    """Parquet-Dateien je Teil (train, test) in der Reihenfolge ihrer Namen."""
    url = f"{HF}/api/datasets/{DATASET}/tree/{revision}/{SUBSET}"
    paths = sorted(entry["path"] for entry in get_json(url) if entry["path"].endswith(".parquet"))
    found = {split: [p for p in paths if Path(p).name.startswith(split + "-")] for split in ("train", "test")}
    if not all(found.values()):
        raise RuntimeError(f"train- oder test-Parquet nicht gefunden unter {url}: {paths}")
    return found


def safe_cut(text: str) -> int:
    """Letzte Stelle in text, an der sich ohne Folgen für die Tokenfolge teilen lässt (0: keine)."""
    tail = max(0, len(text) - 100_000)
    last = None
    for last in SAFE_CUT.finditer(text, tail):
        pass
    return last.start() + 1 if last else 0


def encode_stream(pieces, encode, write) -> int:
    """Tokenisiert die aneinandergehängten Textstücke in Portionen, mit demselben Ergebnis wie am Stück."""
    total, rest = 0, ""
    for piece in pieces:
        rest += piece
        cut = safe_cut(rest)
        if cut:
            ids = encode(rest[:cut])
            write(ids)
            total += len(ids)
            rest = rest[cut:]
    if rest:
        ids = encode(rest)
        write(ids)
        total += len(ids)
    return total


def tokenize(parquets: list[Path], target: Path) -> int:
    """Hängt die Textzeilen aller Dateien aneinander und schreibt die Token als uint16."""
    from array import array
    import pyarrow.parquet as pq
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    if enc.n_vocab != VOCAB:
        raise RuntimeError(f"Tokenizer hat {enc.n_vocab} statt {VOCAB} Token")
    tmp = target.with_name(target.name + ".tmp")
    with tmp.open("wb") as stream:
        def write(ids):
            out = array("H", ids)
            if sys.byteorder != "little":
                out.byteswap()
            stream.write(out.tobytes())

        def pieces():
            for path in parquets:
                for batch in pq.ParquetFile(path).iter_batches(batch_size=20_000, columns=["text"]):
                    yield "".join(batch.column("text").to_pylist())
                print(f"  {target.name}: {path.name} gelesen", flush=True)

        total = encode_stream(pieces(), enc.encode_ordinary, write)
    tmp.replace(target)
    print(f"  {target.name}: {total / 1e6:.1f} Mio. Token", flush=True)
    return total


def write_sums(folder: Path) -> dict[str, str]:
    sums = {name: sha256_file(folder / name) for name in FILES.values()}
    # write_bytes: unter Windows würde write_text Zeilenenden umwandeln, und sha256sum -c läse sie nicht.
    (folder / "SHA256SUMS").write_bytes("".join(f"{digest}  {name}\n" for name, digest in sums.items()).encode())
    return sums


def holen(folder: Path, model_revision: str, data_revision: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    quellen = folder / "quellen"
    quellen.mkdir(exist_ok=True)
    manifest = {"erzeugt_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "dateien": {}, "quellen": {}}

    weights = folder / FILES["weights"]
    url = f"{HF}/{MODEL}/resolve/{model_revision}/model.safetensors"
    print(f"Gewichte: {url}")
    if not weights.exists():
        download(url, weights)
    manifest["quellen"]["gewichte"] = {"url": url, "stand": commit("models", MODEL, model_revision),
                                       "lizenz": "Modified MIT License (OpenAI)"}

    files = dataset_files(data_revision)
    counts = {}
    for split in ("train", "test"):
        local = []
        for remote in files[split]:
            target = quellen / Path(remote).name
            if not target.exists():
                print(f"WikiText-103 {split}: {remote}")
                download(f"{HF}/datasets/{DATASET}/resolve/{data_revision}/{remote}", target)
            local.append(target)
        counts[split] = tokenize(local, folder / FILES[split])
    manifest["quellen"]["wikitext"] = {
        "datensatz": f"{DATASET}/{SUBSET}", "stand": commit("datasets", DATASET, data_revision), "dateien": files,
        "lizenz": "CC BY-SA (Wikipedia-Text)", "tokenizer": "tiktoken gpt2, encode_ordinary"}

    sums = write_sums(folder)
    for key, name in FILES.items():
        manifest["dateien"][name] = {"sha256": sums[name], "bytes": (folder / name).stat().st_size}
        if key in counts:
            manifest["dateien"][name]["token"] = counts[key]
    (folder / "MANIFEST.json").write_bytes((json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    print(json.dumps(manifest["dateien"], indent=2))


LIESMICH = """# Daten für den GPT-2-Job

Vortrainierte Gewichte von GPT-2 small und WikiText-103 als GPT-2-Token, für
`workload/gpt2_wikitext.py` (Branch `gpt2-lauf`, siehe dort `uebung/UNI_GPT2.md`).
Dieser Branch enthält nur Daten und hat keine gemeinsame Geschichte mit `main`.

GitHub nimmt höchstens 100 MB je Datei, darum liegen die Dateien in Teilen
`<name>.partNN` vor. Zusammensetzen und prüfen:

    for f in gpt2-124M.safetensors wikitext103-train.u16 wikitext103-test.u16; do cat "$f".part* > "$f"; done
    sha256sum -c SHA256SUMS

`uebung/uni_gpt2.sh` macht das beim ersten Start von selbst.

| Datei | Inhalt |
|---|---|
| `gpt2-124M.safetensors` | `model.safetensors` von Hugging Face, `openai-community/gpt2`, unverändert |
| `wikitext103-train.u16` | Trainingsteil von WikiText-103 (raw), GPT-2-Token als uint16 little endian |
| `wikitext103-test.u16` | Testteil, gleiches Format |

Erzeugt mit `workload/gpt2_daten.py`. Quellen, Stände, Prüfsummen und Tokenzahlen stehen in `MANIFEST.json`.

Lizenzen: GPT-2-Gewichte unter der Modified MIT License von OpenAI
(https://github.com/openai/gpt-2/blob/master/LICENSE). WikiText-103 (Merity, Xiong,
Bradbury, Socher 2016) besteht aus Wikipedia-Artikeln und steht unter CC BY-SA.
"""


def teilen(folder: Path, parts: Path, part_bytes: int = PART_BYTES) -> list[str]:
    """Kopiert SHA256SUMS und MANIFEST.json und zerlegt die Daten in Teile <name>.partNN."""
    pruefen(folder)
    parts.mkdir(parents=True, exist_ok=True)
    # Ohne Umwandlung von Zeilenenden einchecken, auch unter Windows.
    (parts / ".gitattributes").write_bytes(b"* -text\n")
    (parts / "README.md").write_bytes(LIESMICH.encode("utf-8"))
    written = [".gitattributes", "README.md"]
    for name in ("SHA256SUMS", "MANIFEST.json"):
        if (folder / name).exists():
            (parts / name).write_bytes((folder / name).read_bytes())
            written.append(name)
    for name in FILES.values():
        with (folder / name).open("rb") as stream:
            for i, block in enumerate(iter(lambda: stream.read(part_bytes), b"")):
                (parts / f"{name}.part{i:02d}").write_bytes(block)
                written.append(f"{name}.part{i:02d}")
    return written


def pruefen(folder: Path) -> None:
    expected = dict(reversed(line.split("  ", 1)) for line in (folder / "SHA256SUMS").read_text().splitlines() if line)
    for name in FILES.values():
        if expected.get(name) != sha256_file(folder / name):
            raise SystemExit(f"{name}: Prüfsumme stimmt nicht mit SHA256SUMS überein")
    print("Prüfsummen ok")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("holen")
    h.add_argument("ziel", type=Path)
    h.add_argument("--model-revision", default="main")
    h.add_argument("--data-revision", default="main")
    t = sub.add_parser("teilen")
    t.add_argument("ziel", type=Path)
    t.add_argument("teile", type=Path)
    p = sub.add_parser("pruefen")
    p.add_argument("ziel", type=Path)
    args = parser.parse_args(argv)
    if args.cmd == "holen":
        holen(args.ziel, args.model_revision, args.data_revision)
    elif args.cmd == "teilen":
        print("\n".join(teilen(args.ziel, args.teile)))
    else:
        pruefen(args.ziel)
    return 0


if __name__ == "__main__":
    sys.exit(main())
