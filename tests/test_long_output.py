#!/usr/bin/env python3
"""Regression tests for the G7 long-output (incremental decode) path.

Covers the small-config real ``wubu_fast --stream-gen`` path:
  * guards off is byte-identical to the pre-guard decode path,
  * repetition / drift guards are config-gated, bounded and deterministic,
  * the output ring stays bounded,
  * the structural 262,144-token path runs end to end with bounded memory.
"""
from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = ROOT / "wubu_fast"
# SHA-256 of the 128-token default ``--stream-gen`` output captured from the
# pre-guard binary built at a3043a7^ (same tiny checkpoint/prompt/seed/temp).
PRE_GUARD_STREAM_SHA256 = "5792d80591dcb717cbfce2bace2640887d890850d799956b2132e64dd3b1b019"


def repeated_ngram_rate(buf: bytes, n: int) -> float:
    if len(buf) < n:
        return 0.0
    seen: set[bytes] = set()
    repeated = 0
    total = 0
    for i in range(len(buf) - n + 1):
        gram = buf[i : i + n]
        total += 1
        if gram in seen:
            repeated += 1
        else:
            seen.add(gram)
    return repeated / total if total else 0.0


def load_eval_module():
    path = ROOT / "scripts" / "wubu_long_output_eval.py"
    spec = importlib.util.spec_from_file_location("wubu_long_output_eval", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def train_tiny(workdir: Path, d_model: int, layers: int, heads: int, ff: int,
               ctx: int, window: int, steps: int, corpus_name: str = "corpus.txt",
               corpus_text: str | None = None) -> Path:
    corpus = workdir / corpus_name
    if corpus_text is not None:
        corpus.write_text(corpus_text, encoding="utf-8")
    elif not corpus.is_file():
        corpus.write_text("WuBu long output parity corpus.\n" * 512, encoding="utf-8")
    ckpt = workdir / f"tiny_d{d_model}_L{layers}_{corpus_name}.wubu"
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


def stream(cmd_extra: list[str], tokens: int = 128, temp: float = 0.7,
           top_p: float = 0.9, prompt: str = "WuBu", seed: int = 1) -> tuple[bytes, dict]:
    modulo = load_eval_module()
    cmd = [
        str(BINARY), "--stream-gen", "--tokens", str(tokens),
        "--max-gen", str(tokens), "--prompt", prompt, "--temp", str(temp),
        "--top-p", str(top_p), "--seed", str(seed), "--output-ring-slots", "4",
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
        cls.rep_ckpt = train_tiny(
            cls.workdir, 8, 1, 1, 16, 8, 4, 2,
            corpus_name="rep.txt", corpus_text="ab" * 4096,
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_guards_off_parity_and_defaults(self):
        out_a, st_a = stream(self.load, tokens=128)
        self.assertEqual(
            hashlib.sha256(out_a).hexdigest(), PRE_GUARD_STREAM_SHA256,
            "default guard-off stream diverged from the pre-guard binary output",
        )
        self.assertEqual(len(out_a), 128)
        self.assertEqual(st_a["hist_cap"], 0)
        self.assertEqual(st_a["repeat_penalized"], 0)
        self.assertEqual(st_a["ngram_banned"], 0)
        self.assertEqual(st_a["drift_clamps"], 0)
        self.assertEqual(st_a["ring_bounded"], 1)
        # Sanity: an active guard must actually change the sampled stream.
        out_g, st_g = stream(self.load + ["--frequency-penalty", "0.05"], tokens=128)
        self.assertNotEqual(out_a, out_g)
        self.assertGreater(st_g["repeat_penalized"], 0)

    def test_frequency_and_repeat_penalties_wire_without_window(self):
        default, _ = stream(self.load, tokens=128)
        for flags in (["--frequency-penalty", "0.05"],
                      ["--repeat-penalty", "1.3"]):
            with self.subTest(flags=flags):
                out, st = stream(self.load + flags, tokens=128)
                self.assertGreater(st["hist_cap"], 0)
                self.assertGreater(st["repeat_penalized"], 0)
                self.assertNotEqual(out, default)

    def test_hard_ngram_ban_blocks_repeats(self):
        load = ["--load", str(self.rep_ckpt)]
        kwargs = dict(tokens=128, temp=0.0, top_p=1.0, prompt="ab")
        unguarded, _ = stream(load, **kwargs)
        base_rate = repeated_ngram_rate(unguarded, 4)
        self.assertGreater(base_rate, 0.1)

        banned, st = stream(load + ["--ngram-ban", "4"], **kwargs)
        self.assertGreaterEqual(st["hist_cap"], 3)
        self.assertGreater(st["ngram_banned"], 0)
        self.assertLess(repeated_ngram_rate(banned, 4), base_rate)
        self.assertNotEqual(banned, unguarded)

        # A ban longer than the penalty window must still get enough ring.
        banned2, st2 = stream(
            load + ["--repeat-window", "2", "--ngram-ban", "4"], **kwargs)
        self.assertGreaterEqual(st2["hist_cap"], 3)
        self.assertGreater(st2["ngram_banned"], 0)
        self.assertLess(repeated_ngram_rate(banned2, 4), base_rate)

        # With a full-size ring the 4-gram set covers this short run exactly.
        banned3, st3 = stream(
            load + ["--repeat-window", "64", "--ngram-ban", "4"], **kwargs)
        self.assertGreater(st3["ngram_banned"], 0)
        self.assertEqual(repeated_ngram_rate(banned3, 4), 0.0)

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


class LongOutputEvalContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_eval_module()

    @staticmethod
    def _run(**overrides):
        run = {
            "budget": 1024,
            "generated": 1024,
            "prompt": "WuBu",
            "seed": 1,
            "checkpoint_sha256": "abc",
            "repeated_10gram_rate": 0.0,
            "unigram_entropy_bits": 1.0,
        }
        run.update(overrides)
        return run

    def test_unmatched_token_budget_is_rejected(self):
        with self.assertRaises(ValueError):
            self.mod.build_matched_controls(
                self._run(), self._run(budget=512, generated=512))
        controls = self.mod.build_matched_controls(self._run(), self._run())
        self.assertTrue(controls["same_tokens"])
        self.assertEqual(controls["unguarded_tokens"], controls["guarded_tokens"])

    def test_mismatched_checkpoint_prompt_seed_rejected(self):
        for key, value in (("checkpoint_sha256", "def"),
                           ("prompt", "other"),
                           ("seed", 2)):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    self.mod.build_matched_controls(
                        self._run(), self._run(**{key: value}))

    def test_flat_cost_separates_ladder_and_single_run_segments(self):
        ladder = [
            {"budget": 512, "tok_per_s": 100.0, "peak_rss_mb": 9.0},
            {"budget": 8192, "tok_per_s": 50.0, "peak_rss_mb": 9.0},
        ]
        long_run = {"segment_tok_per_s": [100.0, 90.0, 80.0, 72.0],
                    "peak_rss_mb": 9.0}
        out = self.mod.summarise_flat_cost(ladder, long_run)
        self.assertEqual(out["ladder_longest_over_shortest_tok_s"], 0.5)
        self.assertEqual(out["long_run_last_over_first_segment"], 0.72)
        self.assertNotIn("late_over_early_tok_s", out)


if __name__ == "__main__":
    unittest.main()
