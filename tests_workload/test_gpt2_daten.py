"""Vorbereitung der GPT-2-Daten (workload/gpt2_daten.py) ohne Netz: Text in Portionen
tokenisieren, in Teile für GitHub zerlegen, Prüfsummen.

    python -m unittest discover -s tests_workload -v
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import random
import re
import sys
import tempfile
import unittest

WORKLOAD = Path(__file__).resolve().parents[1] / "workload"
sys.path.insert(0, str(WORKLOAD))
import gpt2_daten as D  # noqa: E402

# Zerlegung von GPT-2 vor dem Zusammenfassen zu Token, mit re nachgebaut (ohne \p{L}).
PRETOKEN = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+")


def pretokens(text: str) -> list[str]:
    return PRETOKEN.findall(text)


class DatenTests(unittest.TestCase):
    def test_chunked_tokenization_equals_tokenizing_the_whole_text(self):
        rng = random.Random(0)
        words = ["Senjō", "no", "Valkyria", "3", ":", "it", "'s", "@-@", "1,000", ".", "don't", "\"", "(", "=", "km²"]
        rows = []
        for _ in range(400):  # wie WikiText: Zeilen beginnen mit Leerzeichen und enden mit " \n", dazwischen Leerzeilen
            rows.append(" " + " ".join(rng.choice(words) for _ in range(rng.randint(1, 30))) + " \n")
            if rng.random() < 0.3:
                rows.append(" \n")
        whole = pretokens("".join(rows))
        for size in (1, 7, 50):
            out = []
            pieces = ["".join(rows[i:i + size]) for i in range(0, len(rows), size)]
            total = D.encode_stream(pieces, pretokens, out.extend)
            self.assertEqual(out, whole)
            self.assertEqual(total, len(whole))

    def test_safe_cut_is_after_a_character_before_a_single_space(self):
        self.assertEqual(D.safe_cut("ab cd \n \n ef"), 2)
        self.assertEqual(D.safe_cut(" \n \n"), 0)
        self.assertEqual(D.safe_cut("ab  cd"), 0)  # zwei Leerzeichen gehören zusammen
        text = "x y" + " \n" * 10
        self.assertEqual(text[:D.safe_cut(text)], "x")

    def test_split_into_parts_and_checksums(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, parts = Path(tmp) / "daten", Path(tmp) / "teile"
            folder.mkdir()
            content = {name: bytes(random.Random(i).randrange(256) for _ in range(2500 + 700 * i))
                       for i, name in enumerate(D.FILES.values())}
            for name, raw in content.items():
                (folder / name).write_bytes(raw)
            sums = D.write_sums(folder)
            self.assertEqual(sums[D.FILES["test"]], hashlib.sha256(content[D.FILES["test"]]).hexdigest())
            (folder / "MANIFEST.json").write_text("{}\n")
            written = D.teilen(folder, parts, part_bytes=1000)
            self.assertIn("SHA256SUMS", written)
            self.assertIn("MANIFEST.json", written)
            for name, raw in content.items():
                pieces = sorted(parts.glob(name + ".part*"))
                self.assertTrue(all(p.stat().st_size <= 1000 for p in pieces))
                self.assertEqual(b"".join(p.read_bytes() for p in pieces), raw)
            (folder / D.FILES["train"]).write_bytes(b"anders")
            with self.assertRaises(SystemExit):
                D.pruefen(folder)


if __name__ == "__main__":
    unittest.main()
