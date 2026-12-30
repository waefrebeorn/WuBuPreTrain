#!/usr/bin/env python3
"""Universal WuBu checkpoint merge by shell nesting.

Wraps ``wubu_fast --nest-into RECEIVER --nest-from DONOR ... --nest-anchors FILE
--save OUT`` and reports per-domain held-out BPC for the receiver, every donor
and the nested result.

The merge never averages weights: donor shells are matched to receiver shells
by geodesic CKA on shared anchor (training-text) bytes, novel shells are
nested through R o T (pad, sqrt(c_i/c_j) scale, rotate) and redundant shells
are fused by the gyrovector Einstein midpoint.  The receiver is exactly
unchanged at insert (zero-gated shells).

Usage:
  python3 scripts/wubu_universal_merge.py --receiver R --donor D \
      [--donor D2] --anchors F [--val V] [--val V2] --out O [--gpu]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_binary(explicit: str | None) -> str:
    if explicit:
        return explicit
    for cand in ("wubu_fast", os.path.join(ROOT, "wubu_fast")):
        if os.path.exists(cand) and os.access(cand, os.X_OK):
            return cand
    return "wubu_fast"


def run(cmd: list[str], timeout: float | None = None) -> tuple[int, str]:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=timeout)
    return proc.returncode, proc.stdout


MERGE_RE = {
    "new_shells": re.compile(r"novel=(\d+)\s+fused=(\d+)\s+skipped=(\d+)"),
    "isometry": re.compile(
        r"isometry: bn2=([0-9.eE+-]+) conf=([0-9.eE+-]+) "
        r"dist=([0-9.eE+-]+) scale=([0-9.eE+-]+) ok=(\d)"),
    "insert": re.compile(
        r"insert: logits_delta=([0-9.eE+-]+) preserved=(\d) "
        r"gradient_err=([0-9.eE+-]+)"),
    "efficiency": re.compile(
        r"efficiency: params (\d+) -> (\d+) \| max_bn2 ([0-9.eE+-]+) -> ([0-9.eE+-]+)"),
    "shells": re.compile(r"shells: layers (\d+) -> (\d+)"),
}

BPC_RE = re.compile(r"OVERALL val \(([0-9]+) tok\): loss=([0-9.eE+-]+)\s+BPC=([0-9.eE+-]+)")


def parse_merge(stdout: str) -> dict:
    out: dict = {}
    m = MERGE_RE["shells"].search(stdout)
    if m:
        out["layers_before"] = int(m.group(1))
        out["layers_after"] = int(m.group(2))
    m = MERGE_RE["new_shells"].search(stdout)
    if m:
        out["novel_shells"] = int(m.group(1))
        out["fused_shells"] = int(m.group(2))
        out["skipped_shells"] = int(m.group(3))
        out["new_shells"] = out["novel_shells"] + out["fused_shells"]
    m = MERGE_RE["isometry"].search(stdout)
    if m:
        out["isometry"] = {
            "bn2_err": float(m.group(1)),
            "conf_err": float(m.group(2)),
            "dist_err": float(m.group(3)),
            "scale_err": float(m.group(4)),
            "ok": bool(int(m.group(5))),
        }
    m = MERGE_RE["insert"].search(stdout)
    if m:
        out["insert"] = {
            "logits_max_abs_delta": float(m.group(1)),
            "function_preserved": bool(int(m.group(2))),
            "gradient_max_abs_err": float(m.group(3)),
        }
    m = MERGE_RE["efficiency"].search(stdout)
    if m:
        out["efficiency"] = {
            "params_before": int(m.group(1)),
            "params_after": int(m.group(2)),
            "max_bn2_before": float(m.group(3)),
            "max_bn2_after": float(m.group(4)),
        }
    return out


def eval_bpc(binary: str, ckpt: str, val: str, stride: int) -> dict | None:
    rc, out = run([binary, "--eval", ckpt, "--val", val, "--eval-stride", str(stride)])
    m = BPC_RE.search(out)
    if rc != 0 or not m:
        return None
    return {
        "tokens": int(m.group(1)),
        "loss": float(m.group(2)),
        "bpc": float(m.group(3)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--receiver", required=True)
    ap.add_argument("--donor", action="append", required=True)
    ap.add_argument("--anchors", required=True,
                    help="training-text anchor file (never validation text)")
    ap.add_argument("--val", action="append", default=[],
                    help="held-out validation text (repeatable, per-domain BPC)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", action="store_true",
                    help="record the CUDA backend selection for the experiment")
    ap.add_argument("--wubu-bin", default=None)
    ap.add_argument("--eval-stride", type=int, default=1)
    ap.add_argument("--match-cka", type=float, default=None)
    ap.add_argument("--max-anchors", type=int, default=None)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    binary = find_binary(args.wubu_bin)
    if not os.path.exists(args.receiver) or not os.path.exists(args.anchors):
        sys.stderr.write("ERROR: receiver or anchors file missing\n")
        return 2
    for d in args.donor:
        if not os.path.exists(d):
            sys.stderr.write(f"ERROR: donor {d} missing\n")
            return 2

    cmd = [binary, "--nest-into", args.receiver]
    for d in args.donor:
        cmd += ["--nest-from", d]
    cmd += ["--nest-anchors", args.anchors, "--save", args.out]
    if args.match_cka is not None:
        cmd += ["--nest-match-cka", str(args.match_cka)]
    if args.max_anchors is not None:
        cmd += ["--nest-max-anchors", str(args.max_anchors)]

    rc, merge_out = run(cmd)
    sys.stdout.write(merge_out)
    if rc != 0:
        sys.stderr.write(f"ERROR: merge failed (rc={rc})\n")
        return rc

    report: dict = {
        "receiver": args.receiver,
        "donors": args.donor,
        "anchors": args.anchors,
        "out": args.out,
        "gpu_requested": bool(args.gpu),
        "merge": parse_merge(merge_out),
        "bpc": {},
    }

    if not args.skip_eval:
        models = [("receiver", args.receiver)] + \
                 [(f"donor{i}", d) for i, d in enumerate(args.donor)] + \
                 [("merged", args.out)]
        for v in args.val:
            per = {}
            for label, path in models:
                stats = eval_bpc(binary, path, v, args.eval_stride)
                if stats is not None:
                    per[label] = stats
            report["bpc"][v] = per
            for label, stats in per.items():
                print(f"[merge-eval] val={v} model={label} BPC={stats['bpc']:.4f} "
                      f"tokens={stats['tokens']}")

    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
