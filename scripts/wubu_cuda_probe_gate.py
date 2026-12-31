#!/usr/bin/env python3
"""Fail-closed gate over a scripts/wubu_cuda_probe.sh probe log.

The probe binary can pass on its own while skipping the real-checkpoint
benchmark (the bench is only reached when WUBU_PROBE_CKPT is set) or while
only checking the batched training path's return code.  This gate reads the
captured log and refuses to print CUDA_PROBE PASS unless:

  * the live-feature and live-checkpoint feature probes ran on device,
  * the batched training path carried a correctness line
    (``[cuda-probe] batched-step``), and
  * the real-checkpoint benchmark produced both loss parity and a measured
    tokens/s at or above the configured threshold.

Exits 0 only when every contract holds.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

BATCHED_RE = re.compile(
    r"^\[cuda-probe\] batched-step B=(\d+) loss_rel=([0-9.eE+-]+) "
    r"gnorm_rel=([0-9.eE+-]+) param_rel_l2=([0-9.eE+-]+)"
)
REAL_LOSS_RE = re.compile(
    r"^\[cuda-probe\] real-ckpt loss cpu=([0-9.eE+-]+) gpu=([0-9.eE+-]+) "
    r"rel=([0-9.eE+-]+)"
)
REAL_PARITY_RE = re.compile(
    r"^\[cuda-probe\] real-ckpt batch-parity B=(\d+) loss_rel=([0-9.eE+-]+) "
    r"gnorm_rel=([0-9.eE+-]+) param_rel_l2=([0-9.eE+-]+)"
)
REAL_TPS_RE = re.compile(
    r"^\[cuda-probe\] real-ckpt batch=(\d+) steps=(\d+) tok_s=([0-9.]+)"
)


def check_log(
    text: str,
    min_tok_s: float | None,
    allow_missing_real_ckpt: bool = False,
) -> list[str]:
    problems: list[str] = []
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines or lines[-1] != "CUDA_PROBE PASS":
        problems.append("probe log does not end in CUDA_PROBE PASS")

    live_features = [ln for ln in lines if ln.startswith("[cuda-probe] live-features ")]
    if not any("on_device=yes" in ln for ln in live_features):
        problems.append("live-features probe did not run on device")

    live_checkpoint = [
        ln for ln in lines if ln.startswith("[cuda-probe] live-checkpoint ")
    ]
    if not any("on_device=yes" in ln for ln in live_checkpoint):
        problems.append("live-checkpoint probe did not run on device")

    batched = [BATCHED_RE.match(ln) for ln in lines]
    batched = [m for m in batched if m]
    if not batched:
        problems.append(
            "batched training path has no correctness gate line (batched-step)"
        )
    else:
        window = int(batched[0].group(1))
        if window < 2:
            problems.append(f"batched-step did not cover B>1 (B={window})")
        loss_rel = float(batched[0].group(2))
        param_rel = float(batched[0].group(4))
        if not loss_rel < 5e-3:
            problems.append(f"batched-step loss_rel {loss_rel:.3e} >= 5e-3")
        if not param_rel < 3e-2:
            problems.append(f"batched-step param_rel_l2 {param_rel:.3e} >= 3e-2")

    if not allow_missing_real_ckpt:
        loss_matches = [REAL_LOSS_RE.match(ln) for ln in lines]
        loss_matches = [m for m in loss_matches if m]
        if not loss_matches:
            problems.append("real-ckpt loss parity line missing")
        else:
            if not float(loss_matches[0].group(3)) < 5e-3:
                problems.append("real-ckpt loss parity rel >= 5e-3")

        parity_matches = [REAL_PARITY_RE.match(ln) for ln in lines]
        parity_matches = [m for m in parity_matches if m]
        if not parity_matches:
            problems.append("real-ckpt batched parity line missing")

        tps_matches = [REAL_TPS_RE.match(ln) for ln in lines]
        tps_matches = [m for m in tps_matches if m]
        if not tps_matches:
            problems.append(
                "real-ckpt throughput line missing (WUBU_PROBE_CKPT not wired?)"
            )
        else:
            tok_s = float(tps_matches[0].group(3))
            steps = int(tps_matches[0].group(2))
            if steps < 1:
                problems.append("real-ckpt benchmark timed zero steps")
            if min_tok_s is None:
                problems.append(
                    "throughput threshold missing (WUBU_PROBE_MIN_TOK_S unset)"
                )
            elif tok_s < min_tok_s:
                problems.append(
                    f"real-ckpt throughput {tok_s:.1f} tok/s < {min_tok_s:.1f} tok/s"
                )

    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--min-tok-s", type=float, default=None)
    parser.add_argument(
        "--allow-missing-real-ckpt",
        action="store_true",
        help="explicit operator opt-out when no checkpoint is available",
    )
    args = parser.parse_args(argv)

    text = args.log.read_text(encoding="utf-8")
    problems = check_log(text, args.min_tok_s, args.allow_missing_real_ckpt)
    if problems:
        for problem in problems:
            print(f"[cuda-probe-gate] FAIL: {problem}", file=sys.stderr)
        return 1
    print(
        "[cuda-probe-gate] PASS: batched parity + real-ckpt throughput gate held"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
