#!/usr/bin/env python3
"""Regression tests for the G7 long-output (incremental decode) path.

Covers the small-config real ``wubu_fast --stream-gen`` path:
  * guards off is byte-identical to the pre-guard decode path,
  * repetition / drift guards are config-gated, bounded and deterministic,
  * the output ring stays bounded,
  * the structural 262,144-token path runs end to end with bounded memory.
"""
from __future__ import annotations

import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = ROOT / "wubu_fast"


def load_eval_module():
    path = ROOT / "scripts" / "wubu_long_output_eval.py"
    spec = importlib.util.spec_from_file_location("wubu_long_output_eval", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def train_tiny(workdir: Path, d_model: int, layers: int, heads: int, ff: int,
               ctx: int, window: int, steps: int) -> Path:
    corpus = workdir / "corpus.txt"
    if not corpus.is_file():
        text = "\n".join(
            (ROOT / rel).read_text(errors="replace")[:32768]
            for rel in ("README.md", "docs/NOW.md")
            if (ROOT / rel).is_file()
        )
        corpus.write_text(text or "WuBu long output corpus.\n" * 512, encoding="utf-8")
    ckpt = workdir / f"tiny_d{d_model}_L{layers}.wubu"
    cmd = [
        str(BINARY), "--train", str(corpus), "--val", str(corpus),
        "--d-model", str(d_model), "--n-layers", str(layers),
        "--n-heads", str(heads), "--ff", str(ff), "--ctx-len", str(ctx),
        "--attn-window", str(window), "--vocab-size", "256",
        "--steps", str(steps), "--batch", "2", "--workers", "1",
        "--seed", "1729", "--save", str(ckpt),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0 or not ckpt.is_file():
        raise RuntimeError(proc.stderr.decode("utf-8", errors="replace")[-400:])
    return ckpt


def stream(cmd_extra: list[str], tokens: int = 128) -> tuple[bytes, dict]:
    modulo = load_eval_module()
    cmd = [
        str(BINARY), "--stream-gen", "--tokens", str(tokens),
        "--max-gen", str(tokens), "--prompt", "WuBu", "--temp", "0.7",
        "--top-p", "0.9", "--seed", "1", "--output-ring-slots", "4",
    ] + cmd_extra
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    parsed = modulo.parse_stream(proc.stderr.decode("utf-8", errors="replace"))
    if proc.returncode != 0 or parsed is None:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="replace")[-400:])
    return proc.stdout, parsed


@unittest.skipUnless(BINARY.is_file(), "wubu_fast binary not built")
class LongOutputTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="wubu_long_output_")
        cls.workdir = Path(cls.tmp.name)
        cls.ckpt = train_tiny(cls.workdir, 32, 2, 2, 64, 32, 8, 1)
        cls.load = ["--load", str(cls.ckpt)]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_guards_off_parity_and_defaults(self):
        out_a, st_a = stream(self.load, tokens=128)
        # Explicit no-op guard values must not change the sampled stream.
        out_b, st_b = stream(self.load + [
            "--repeat-window", "0", "--repeat-penalty", "1.0",
            "--frequency-penalty", "0.0", "--ngram-ban", "0",
            "--drift-clip", "0", "--drift-interval", "0",
        ], tokens=128)
        self.assertEqual(out_a, out_b)
        self.assertEqual(len(out_a), 128)
        self.assertEqual(st_a["hist_cap"], 0)
        self.assertEqual(st_a["repeat_penalized"], 0)
        self.assertEqual(st_a["ngram_banned"], 0)
        self.assertEqual(st_a["drift_clamps"], 0)
        self.assertEqual(st_a["ring_bounded"], 1)

    def test_guards_active_and_deterministic(self):
        guards = ["--repeat-window", "64", "--repeat-penalty", "1.3",
                  "--frequency-penalty", "0.05", "--ngram-ban", "4",
                  "--drift-clip", "1.0", "--drift-interval", "4"]
        out_a, st_a = stream(self.load + guards, tokens=256)
        out_b, st_b = stream(self.load + guards, tokens=256)
        self.assertEqual(out_a, out_b)
        self.assertEqual(len(out_a), 256)
        self.assertEqual(st_a["hist_cap"], 64)
        self.assertGreater(st_a["repeat_penalized"], 0)
        self.assertGreater(st_a["drift_clamps"], 0)
        self.assertEqual(st_a["steps"], 256)

    def test_output_ring_bounded(self):
        out, st = stream(self.load, tokens=512)
        self.assertEqual(len(out), 512)
        self.assertLessEqual(st["ring_count"], st["slots"])
        self.assertEqual(st["ring_bounded"], 1)

    def test_structural_256k_real_loop(self):
        tiny = train_tiny(self.workdir, 8, 1, 1, 16, 8, 4, 1)
        short_out, short_st = stream(["--load", str(tiny)], tokens=64)
        self.assertEqual(len(short_out), 64)
        long_out, long_st = stream(["--load", str(tiny)], tokens=262144)
        self.assertEqual(len(long_out), 262144)
        self.assertEqual(long_st["generated"], 262144)
        self.assertEqual(long_st["ring_bounded"], 1)
        self.assertLessEqual(long_st["ring_count"], long_st["slots"])
        self.assertEqual(long_st["steps"], 262144)
        # Memory must not grow with the 262,144-token output length.
        self.assertLess(long_st["peak_rss_mb"] - short_st["peak_rss_mb"], 16.0)


if __name__ == "__main__":
    unittest.main()
