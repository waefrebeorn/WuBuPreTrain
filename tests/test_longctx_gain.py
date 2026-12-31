#!/usr/bin/env python3
"""Focused regression test for the G7 1M-context staging helpers.

Exercises only the new CLI surface in the real ``wubu_fast`` binary:

* ``--ctx-schedule`` ramps ``ctx_len`` across steps without touching
  ``attn_window``,
* ``max_ctx`` clamps the effective byte window in normal (non-patch) mode,
* ``--ctx-len`` on resume does not grow ``attn_window``,
* ``--eval-carry-tokens`` controls the carry-eval token budget.
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "wubu_fast"


def run(cmd: list[str], timeout: float = 600.0) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, errors="replace", timeout=timeout,
                          check=False)


def check(name: str, cond: bool, detail: str = "") -> bool:
    status = "PASS" if cond else "FAIL"
    print("[%s] %s%s" % (status, name, (" — " + detail) if detail else ""))
    return cond


def main() -> int:
    if not BIN.is_file():
        print("ERROR: %s not built" % BIN, file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="wubu_ctx_gain_") as tmp:
        td = Path(tmp)
        corpus = td / "train.txt"
        corpus.write_text("".join(
            "The archive key_%06d holds secret val_%06d. "
            "Question: what is the secret?\n" % (i, i + 1)
            for i in range(200)), encoding="utf-8")
        ckpt = td / "sched.wubu"
        common = [
            "--train", str(corpus), "--d-model", "16", "--n-layers", "1",
            "--n-heads", "2", "--ff", "32", "--workers", "1", "--batch", "2",
            "--ctx-len", "32", "--attn-window", "8", "--delta-mem",
            "--delta-rank", "4", "--seed", "11", "--lr", "0.001",
            "--steps", "4", "--ctx-schedule", "32,64", "--save", str(ckpt),
        ]
        proc = run([str(BIN)] + common)
        out = proc.stdout + proc.stderr
        ok = check("ctx-schedule training exits 0", proc.returncode == 0,
                   "rc=%d" % proc.returncode)
        ok &= check("header reports fixed window 8", "win=8" in out,
                    out.splitlines()[0] if out else "")
        ok &= check("schedule advances ctx_len to 64",
                    "ctx_len=64" in out,
                    "stages=%d" % out.count("[WuBu CTX]"))

        # max_ctx clamps the effective byte window for normal byte models.
        clamp = td / "clamp.wubu"
        proc2 = run([str(BIN), "--train", str(corpus), "--d-model", "16",
                     "--n-layers", "1", "--n-heads", "2", "--ff", "32",
                     "--workers", "1", "--batch", "2", "--ctx-len", "128",
                     "--max-ctx", "48", "--seed", "12", "--steps", "1",
                     "--save", str(clamp)])
        out2 = proc2.stdout + proc2.stderr
        ok &= check("max_ctx clamps effective byte window",
                    proc2.returncode == 0 and re.search(r"ctx=48\b", out2) is not None,
                    out2.splitlines()[0] if out2 else "rc=%d" % proc2.returncode)

        # Raising ctx_len on resume must not grow attn_window.
        resumed = td / "resumed.wubu"
        proc3 = run([str(BIN), "--train", str(corpus), "--d-model", "16",
                     "--n-layers", "1", "--n-heads", "2", "--ff", "32",
                     "--workers", "1", "--batch", "2", "--ctx-len", "128",
                     "--resume", str(ckpt), "--seed", "11", "--steps", "1",
                     "--save", str(resumed)])
        out3 = proc3.stdout + proc3.stderr
        ok &= check("resume --ctx-len 128 keeps attn_window=8",
                    proc3.returncode == 0 and "win=8" in out3 and "ctx=128" in out3,
                    out3.splitlines()[0] if out3 else "rc=%d" % proc3.returncode)

        # Carry-eval respects --eval-carry-tokens.
        val = td / "val.txt"
        val.write_text(corpus.read_text(encoding="utf-8")[:4096], encoding="utf-8")
        proc4 = run([str(BIN), "--load", str(resumed), "--val", str(val),
                     "--eval-carry", "--eval-carry-tokens", "123"])
        out4 = proc4.stdout + proc4.stderr
        m = re.search(r"CARRY-EVAL\] tokens=(\d+)", out4)
        ok &= check("carry-eval honours --eval-carry-tokens 123",
                    proc4.returncode == 0 and m is not None and m.group(1) == "123",
                    out4.strip().splitlines()[-1] if out4 else "rc=%d" % proc4.returncode)

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
