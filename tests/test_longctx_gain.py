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

import math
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

        # A checkpoint whose attn_window equals its ctx_len must keep that
        # window when resuming at a larger --ctx-len. The pre-fix guard
        # (attn_window == old_ctx) reset it to the new ctx_len, so only a
        # full-window checkpoint actually exercises the regression.
        eq = td / "eqwin.wubu"
        proc5 = run([str(BIN), "--train", str(corpus), "--d-model", "16",
                     "--n-layers", "1", "--n-heads", "2", "--ff", "32",
                     "--workers", "1", "--batch", "2", "--ctx-len", "32",
                     "--attn-window", "32", "--seed", "14", "--steps", "1",
                     "--save", str(eq)])
        out5 = proc5.stdout + proc5.stderr
        ok &= check("full-window checkpoint records win=32",
                    proc5.returncode == 0 and "win=32" in out5,
                    out5.splitlines()[0] if out5 else "rc=%d" % proc5.returncode)
        eq2 = td / "eqwin2.wubu"
        proc6 = run([str(BIN), "--train", str(corpus), "--d-model", "16",
                     "--n-layers", "1", "--n-heads", "2", "--ff", "32",
                     "--workers", "1", "--batch", "2", "--ctx-len", "128",
                     "--resume", str(eq), "--seed", "14", "--steps", "1",
                     "--save", str(eq2)])
        out6 = proc6.stdout + proc6.stderr
        ok &= check("resume --ctx-len 128 keeps attn_window=32 (window == old ctx)",
                    proc6.returncode == 0 and "win=32" in out6 and "ctx=128" in out6,
                    out6.splitlines()[0] if out6 else "rc=%d" % proc6.returncode)

        # Resuming mid-ramp must continue from the global step (m->step), not
        # restart the schedule at stage 0 and shrink ctx_len back to 32.
        mid = td / "midramp.wubu"
        base_seed = ["--d-model", "16", "--n-layers", "1", "--n-heads", "2",
                     "--ff", "32", "--workers", "1", "--batch", "2",
                     "--ctx-len", "32", "--attn-window", "8", "--seed", "13"]
        proc7 = run([str(BIN), "--train", str(corpus)] + base_seed +
                    ["--steps", "2", "--ctx-schedule", "32,64", "--save", str(mid)])
        out7 = proc7.stdout + proc7.stderr
        ok &= check("mid-ramp checkpoint trains to ctx_len=64",
                    proc7.returncode == 0 and "ctx_len=64" in out7,
                    out7.splitlines()[0] if out7 else "rc=%d" % proc7.returncode)
        mid2 = td / "midramp2.wubu"
        proc8 = run([str(BIN), "--train", str(corpus)] + base_seed +
                    ["--resume", str(mid), "--steps", "1",
                     "--ctx-schedule", "32,64", "--save", str(mid2)])
        out8 = proc8.stdout + proc8.stderr
        ok &= check("resume mid-ramp keeps global stage (ctx_len=64, not 32)",
                    proc8.returncode == 0 and "ctx_len=64" in out8,
                    out8.splitlines()[0] if out8 else "rc=%d" % proc8.returncode)
        ok &= check("resume mid-ramp never shrinks ctx_len to 32",
                    "ctx_len=32" not in out8,
                    "shrunk" if "ctx_len=32" in out8 else "")

    ok &= check_context_gain_script()

    return 0 if ok else 1


def check_context_gain_script() -> bool:
    """Pure-Python contracts for scripts/wubu_context_gain.py."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import wubu_context_gain as cg  # noqa: E402

    ok = True

    # 1. The "no-context control" must be matched: removing the needle must
    #    leave keys, values and filler byte-identical.
    for task in ("longctx", "easy"):
        a = cg.build_items(424242, 512, 6, 96, keep_needle=True, task=task)
        b = cg.build_items(424242, 512, 6, 96, keep_needle=False, task=task)
        ok &= check("matched control keeps key/value (%s)" % task,
                    all(x["key"] == y["key"] and x["value"] == y["value"]
                        for x, y in zip(a, b)))
        rows_a = cg.build_choice_rows(a, 424242, task)
        rows_b = cg.build_choice_rows(b, 424242, task)
        ok &= check("matched control keeps candidate set (%s)" % task,
                    [r["continuation"] for r in rows_a]
                    == [r["continuation"] for r in rows_b])
        if task == "longctx":
            needle_tpl = cg.NEEDLE_TEMPLATE
            stripped = [x["prompt"].replace(needle_tpl % (x["key"], x["value"]), "", 1)
                        for x in a]
            ok &= check("matched control differs only by the needle (%s)" % task,
                        stripped == [y["prompt"] for y in b])
        else:
            stripped = [x["prompt"].replace(" K=%s V=%s. " % (x["key"], x["value"]), "", 1)
                        for x in a]
            ok &= check("matched control differs only by the needle (%s)" % task,
                        stripped == [y["prompt"] for y in b])

    # 2. Retrieval scoring: the correct candidate wins argmax and the answer
    #    BPC and one-sided binomial p-value are computed.
    rows = [
        {"continuation": "a", "correct": True},
        {"continuation": "b", "correct": False},
        {"continuation": "c", "correct": False},
        {"continuation": "d", "correct": False},
        {"continuation": "a", "correct": False},
        {"continuation": "b", "correct": True},
        {"continuation": "c", "correct": False},
        {"continuation": "d", "correct": False},
    ]
    scored = [
        {"sum_logp": -2.0, "mean_logp": -2.0},
        {"sum_logp": -3.0, "mean_logp": -3.0},
        {"sum_logp": -4.0, "mean_logp": -4.0},
        {"sum_logp": -5.0, "mean_logp": -5.0},
        {"sum_logp": -2.0, "mean_logp": -2.0},
        {"sum_logp": -1.0, "mean_logp": -0.6931471805599453},
        {"sum_logp": -3.0, "mean_logp": -3.0},
        {"sum_logp": -4.0, "mean_logp": -4.0},
    ]
    got = cg.score_choices(rows, scored, 2)
    ok &= check("retrieval scoring counts argmax wins", got["correct"] == 2,
                "correct=%d" % got["correct"])
    ok &= check("retrieval scoring reports accuracy/p/bpc",
                abs(got["accuracy"] - 1.0) < 1e-12
                and 0.0 <= got["p_value"] <= 1.0
                and abs(got["answer_bpc"] - (2.0 / math.log(2.0) + 1.0) / 2.0) < 1e-9,
                "acc=%.3f bpc=%.3f p=%.4g" % (got["accuracy"], got["answer_bpc"],
                                              got["p_value"]))
    ok &= check("binomial_upper_tail matches exact small case",
                abs(cg.binomial_upper_tail(2, 2, 0.25) - 0.0625) < 1e-12)

    # 3. Memory projection must refuse flat / negative RSS slopes instead of
    #    extrapolating them 1M tokens.
    flat = cg.fit_memory_projection([(128, 14000), (256, 14000), (512, 14000),
                                     (1024, 14000)])
    ok &= check("flat RSS slope is not projected",
                flat["measurable"] is False and flat.get("projected_rss_bytes_1m") is None)
    falling = cg.fit_memory_projection([(128, 16000), (256, 15000), (512, 14000)])
    ok &= check("negative RSS slope is not projected",
                falling["measurable"] is False
                and falling.get("projected_rss_bytes_1m") is None)
    few = cg.fit_memory_projection([(128, 14000), (256, 14100)])
    ok &= check("two-point RSS fit is not extrapolated",
                few["measurable"] is False)
    linear = cg.fit_memory_projection([(128, 14000), (256, 15000), (512, 17000),
                                       (1024, 21000)])
    ok &= check("clean linear RSS fit projects 1M with slope/R2",
                linear["measurable"] is True
                and abs(linear["slope_bytes_per_token"] - 8000.0) < 1.0
                and linear["r2"] > 0.999
                and abs(linear["projected_rss_bytes_1m"] - (21000 + 8000 * (1048576 - 1024) / 1024) * 1024) < 2 * 1024 * 1024,
                "slope=%.1f r2=%.4f" % (linear["slope_bytes_per_token"], linear["r2"]))
    return ok


if __name__ == "__main__":
    sys.exit(main())
