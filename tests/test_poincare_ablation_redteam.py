#!/usr/bin/env python3
"""Red-team regression gate for the Poincare-vs-Euclidean ablation.

Phase 20 Lane 13.  Independent re-measurement of the unmerged Poincare
ablation fix (c7f4622) established five reportable weaknesses:

1. The headline "compute-matched" comparison only matches steps/tokens, not
   wall time or FLOPs.  The Poincare recurrence is slower per token; when the
   Euclidean control is given the same wall-clock budget it wins decisively.
2. The showcase Poincare arm receives two non-default geometry flags
   (``--tangent-beta``, ``--curv-init-frac``) that the Euclidean arm never sees;
   the default geometry Poincare arm still loses.
3. "5/5 seeds win" was taken from seeds 41-45; seed 3 at 400 steps is a loss.
4. The Euclidean control is genuinely unmodified (it ignores the geometry
   knobs in its forward pass) -- this must be asserted, not assumed.
5. The ablation unit test's "matched-compute convergence" is a fixed-seed
   outcome oracle on a local re-implementation of the recurrence, not a
   production-path or compute-matched check.

This gate enforces the honest-reporting contract statically on every tree and,
with ``--live``, re-measures the ablation against the built ``wubu_fast``.
It fails closed whenever the tree (or the docs) overclaims: unqualified
"compute-matched" wins, universal seed wins with a known counterexample, or a
Euclidean control that responds to geometry-only hyperparameters.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DOC_FILES = ("README.md", "docs/PUBLIC_BENCHMARKS.md", "docs/POINCARE_ABLATION.md")
POINCARE_GEOM_RE = re.compile(r'POINCARE_GEOM_ARGS="([^"]*)"')
SEED_WIN_RE = re.compile(r"(\d+)/(\d+)\s+seeds?\s+win", re.IGNORECASE)
PARAMS_RE = re.compile(r"Training\s+(\d+)\s+params")
DONE_RE = re.compile(r"Done! steps=(\d+) tokens=(\d+) time=([0-9.]+)s")
TOKS_RE = re.compile(r"\(([0-9.]+) tok/s\)")
OVERALL_RE = re.compile(
    r"OVERALL val \((\d+) tok\): loss=([-0-9.eE]+)\s+BPC=([0-9.]+)\s+"
    r"PPL=([0-9.]+)\s+max_bn2=([0-9.]+)")
CURV_RE = re.compile(r"Learned curvatures c_l: \[([^\]]*)\]")


def _read(root: Path, rel: str) -> str:
    path = root / rel
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def feature_detected(root: Path) -> bool:
    model = _read(root, "src/wubu_model.c")
    main = _read(root, "src/wubu_main.c")
    return ("curv_init_frac" in model) or ('"--curv-init-frac"' in main)


def _claims_poincare_win(readme: str) -> bool:
    """Detect a positive Poincare delta in the held-out BPC comparison table."""
    in_table = False
    for line in readme.splitlines():
        if "Held-out BPC Poincar" in line:
            in_table = True
            continue
        if not in_table:
            continue
        if not line.strip().startswith("|"):
            in_table = False
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) >= 5 and re.match(r"^\+\s*0\.\d+", cells[4]):
            return True
    return False


def _compute_matched_unqualified(text: str) -> bool:
    """True when 'compute-matched' is claimed without an explicit retraction."""
    low = text.lower()
    if "compute-matched" not in low and "compute matched" not in low:
        return False
    retracted = any(token in low for token in (
        "not compute-matched",
        "not compute matched",
        "step-matched, not",
        "token-matched, not",
        "matched on tokens, not",
        "not matched on wall",
        "not wall-clock matched",
    ))
    return not retracted


class Audit:
    def __init__(self) -> None:
        self.checks: list[dict] = []
        self.failures: list[str] = []

    def check(self, name: str, ok: bool, detail: str) -> None:
        self.checks.append({"name": name, "ok": bool(ok), "detail": detail})
        status = "PASS" if ok else "FAIL"
        print("[%s] %s: %s" % (status, name, detail))
        if not ok:
            self.failures.append("%s: %s" % (name, detail))


def audit_static(audit: Audit, root: Path) -> dict:
    calibrated = feature_detected(root)
    showcase = _read(root, "scripts/wubu_public_showcase.sh")
    readme = _read(root, "README.md")
    claims = {rel: _read(root, rel) for rel in DOC_FILES}

    # 1. Showcase: calibrated flags belong to the Poincare arm only.
    m = POINCARE_GEOM_RE.search(showcase)
    poincare_line = next((ln for ln in showcase.splitlines()
                          if ln.strip().startswith("run_arm poincare")), "")
    euclid_lines = [ln for ln in showcase.splitlines()
                    if ln.strip().startswith("run_arm euclid")]
    geom_on_euclid = any(("POINCARE_GEOM_ARGS" in ln or "--tangent-beta" in ln
                          or "--curv-init-frac" in ln) for ln in euclid_lines)
    audit.check("showcase_euclid_control_unmodified", not geom_on_euclid,
                "Euclidean arm receives no geometry flags"
                if not geom_on_euclid else "Euclidean arm receives geometry flags")

    if calibrated:
        flags = m.group(1).split() if m else []
        has_frac = "--curv-init-frac" in flags and "--tangent-beta" in flags
        uses_geom = "POINCARE_GEOM_ARGS" in poincare_line or "--curv-init-frac" in poincare_line
        audit.check("showcase_poincare_calibrated_flags", has_frac and uses_geom,
                    "Poincare arm passes --tangent-beta/--curv-init-frac"
                    if (has_frac and uses_geom)
                    else "calibrated feature present but showcase does not pass both flags")
    else:
        audit.check("showcase_poincare_calibrated_flags", True,
                    "calibrated feature absent on this branch (legacy geometry)")

    # 2. Documentation honesty (only meaningful when the calibrated feature is present).
    win_claim = _claims_poincare_win(readme)
    if calibrated:
        flags_in_readme = ("--tangent-beta" in readme and "--curv-init-frac" in readme)
        audit.check("readme_win_is_flag_qualified", (not win_claim) or flags_in_readme,
                    "README states the win requires --tangent-beta/--curv-init-frac"
                    if (not win_claim or flags_in_readme)
                    else "README claims a Poincare win without naming the non-default flags")

        unqualified = [rel for rel, text in claims.items()
                       if rel != "README.md" and text
                       and _compute_matched_unqualified(text)]
        audit.check("no_unqualified_compute_matched_claim", not unqualified,
                    "no 'compute-matched' overclaim in docs"
                    if not unqualified
                    else "unqualified 'compute-matched' claim in: " + ", ".join(unqualified))

        universal_seed_claims = []
        for rel, text in claims.items():
            for match in SEED_WIN_RE.finditer(text):
                won, total = int(match.group(1)), int(match.group(2))
                if won == total and total > 0:
                    disclosed = ("seed 3" in text.lower()
                                 and any(w in text.lower()
                                         for w in ("lose", "loss", "negative", "delta < 0")))
                    if not disclosed:
                        universal_seed_claims.append(rel)
        audit.check("seed_robustness_discloses_counterexample",
                    not universal_seed_claims,
                    "universal seed-win claim is qualified by a disclosed counterexample"
                    if not universal_seed_claims
                    else "universal seed claim without seed-3 counterexample in: "
                         + ", ".join(sorted(set(universal_seed_claims))))

        test_src = _read(root, "tests/test_wubu_pretrain.c")
        mislabel = "matched-compute" in test_src.lower()
        audit.check("ablation_unit_test_not_mislabeled_compute_matched", not mislabel,
                    "unit test describes its equal-step check honestly"
                    if not mislabel
                    else "unit test calls an equal-step SGD check 'matched-compute'"
                         " without matching wall time or FLOPs")
    else:
        audit.check("readme_no_unbacked_win_claim", not win_claim,
                    "legacy branch does not claim a Poincare win"
                    if not win_claim else "legacy branch claims an unbacked Poincare win")

    # 3. The equal-wall-clock comparison is recorded with its outcome, so a
    #    step-matched number can never stand in for a compute-matched claim.
    bench_text = _read(root, "docs/PUBLIC_BENCHMARKS.md")
    report_text = _read(root, "docs/DEVILS_ADVOCACY_REPORT.md")
    eq_text = (bench_text + "\n" + report_text).lower()
    has_equal_wall = ("equal-wall-clock" in eq_text or "equal wall clock" in eq_text)
    records_outcome = any(tok in eq_text for tok in
                          ("still loses", "euclidean wins", "loses at equal"))
    audit.check("equal_wall_clock_comparison_recorded",
                has_equal_wall and records_outcome,
                "docs record an equal-wall-clock comparison and its outcome"
                if (has_equal_wall and records_outcome)
                else "docs omit the equal-wall-clock comparison outcome")

    return {"calibrated_feature_present": calibrated,
            "showcase_geom_args": m.group(1) if m else "",
            "readme_win_claim": win_claim}


def _build_fallback_corpus(root: Path, work: Path) -> Path:
    """Offline corpus for the live ablation.

    Documentation is edited by these lanes, so a docs-derived corpus shifts
    every time a lane updates it.  Prefer a stable committed text artefact so
    the live regression measures the model, not the doc diff.
    """
    stable = root / "research" / "WUBU_1500_IMPROVEMENTS.md"
    if stable.is_file() and stable.stat().st_size >= 64:
        return stable
    out = work / "corpus.txt"
    files = [root / name for name in
             ("README.md", "BENCHMARKS.md", "MODEL_CARD.md", "WUBU_SPEC.md")]
    files += [Path(p) for p in sorted(glob.glob(str(root / "docs" / "*.md")))]
    with out.open("wb") as handle:
        for path in files:
            if path.is_file():
                handle.write(b"\n\n===== %s =====\n\n" % str(path.name).encode())
                handle.write(path.read_bytes())
    return out


def _run_training(binary: Path, train: Path, val: Path, steps: int, seed: int,
                  extra: list[str], ckpt: Path) -> dict:
    cmd = [str(binary), "--gpu-backend", "auto",
           "--train", str(train), "--val", str(val),
           "--scale", "tiny", "--steps", str(steps), "--batch", "8",
           "--workers", "4", "--seed", str(seed), "--save", str(ckpt)]
    cmd += extra
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError("training failed (%s): %s" % (" ".join(cmd),
                                                         proc.stderr[-500:]))
    text = proc.stdout + "\n" + proc.stderr

    def _eval():
        ep = subprocess.run([str(binary), "--eval", str(ckpt), "--val", str(val)],
                            capture_output=True, text=True, timeout=600)
        if ep.returncode != 0:
            raise RuntimeError("eval failed: %s" % ep.stderr[-500:])
        return ep.stdout + "\n" + ep.stderr

    etext = _eval()
    overall = OVERALL_RE.search(etext)
    if not overall:
        raise RuntimeError("could not parse eval output")
    curv = CURV_RE.search(etext)
    done = DONE_RE.search(text)
    toks = TOKS_RE.search(text)
    params = PARAMS_RE.search(text)
    return {
        "steps": int(done.group(1)) if done else steps,
        "tokens_seen": int(done.group(2)) if done else 0,
        "train_wall_s": wall,
        "reported_train_time_s": float(done.group(3)) if done else float("nan"),
        "tok_per_sec": float(toks.group(1)) if toks else float("nan"),
        "params": int(params.group(1)) if params else 0,
        "eval_tokens": int(overall.group(1)),
        "loss": float(overall.group(2)),
        "bpc": float(overall.group(3)),
        "ppl": float(overall.group(4)),
        "max_bn2": float(overall.group(5)),
        "curvatures": [float(x) for x in curv.group(1).split(", ")] if curv else [],
        "checkpoint": str(ckpt),
    }


def audit_live(audit: Audit, root: Path, binary: Path, corpus: Path,
               steps: int, seed: int) -> dict:
    calibrated = feature_detected(root)
    work = Path(tempfile.mkdtemp(prefix="poincare_redteam_"))
    if corpus.is_file():
        data = corpus.read_bytes()
    else:
        data = _build_fallback_corpus(root, work).read_bytes()
    n_train = min(200000, max(4096, len(data) - 4096))
    n_val = min(50000, max(1024, len(data) - n_train))
    train = work / "train.txt"
    val = work / "val.txt"
    train.write_bytes(data[:n_train])
    val.write_bytes(data[-n_val:])

    result: dict = {"steps": steps, "seed": seed, "corpus_bytes": len(data),
                    "train_bytes": n_train, "val_bytes": n_val,
                    "calibrated_feature_present": calibrated}

    if not calibrated:
        po = _run_training(binary, train, val, steps, seed, [], work / "poincare.wubu")
        eu = _run_training(binary, train, val, steps, seed, ["--euclid"], work / "euclid.wubu")
        result.update({"poincare": po, "euclid": eu,
                       "delta_bpc": eu["bpc"] - po["bpc"]})
        audit.check("legacy_step_matched_tie", abs(eu["bpc"] - po["bpc"]) < 0.03,
                    "legacy arms within 0.03 BPC (poincare=%.4f euclid=%.4f)"
                    % (po["bpc"], eu["bpc"]))
        return result

    geom = POINCARE_GEOM_RE.search(_read(root, "scripts/wubu_public_showcase.sh"))
    flags = geom.group(1).split() if geom else ["--tangent-beta", "4.0",
                                                "--curv-init-frac", "0.55"]
    po = _run_training(binary, train, val, steps, seed, flags, work / "poincare.wubu")
    eu = _run_training(binary, train, val, steps, seed, ["--euclid"], work / "euclid.wubu")
    eu_flags = _run_training(binary, train, val, steps, seed,
                             ["--euclid"] + flags, work / "euclid_flags.wubu")
    po_default = _run_training(binary, train, val, steps, seed, [],
                               work / "poincare_default.wubu")
    seed3_p = _run_training(binary, train, val, steps, 3, flags, work / "poincare_s3.wubu")
    seed3_e = _run_training(binary, train, val, steps, 3, ["--euclid"],
                            work / "euclid_s3.wubu")
    seed0_p = _run_training(binary, train, val, steps, 0, flags, work / "poincare_s0.wubu")
    seed0_e = _run_training(binary, train, val, steps, 0, ["--euclid"],
                            work / "euclid_s0.wubu")

    ratio = po["train_wall_s"] / max(eu["train_wall_s"], 1e-9)
    eq_steps = max(1, int(round(steps * ratio)))
    eq_e = _run_training(binary, train, val, eq_steps, seed, ["--euclid"],
                         work / "euclid_wallmatched.wubu")

    result.update({
        "poincare_calibrated": po,
        "euclid": eu,
        "euclid_with_flags": eu_flags,
        "poincare_default": po_default,
        "seed3_poincare": seed3_p,
        "seed3_euclid": seed3_e,
        "seed0_poincare": seed0_p,
        "seed0_euclid": seed0_e,
        "step_matched_delta_seed42": eu["bpc"] - po["bpc"],
        "default_geometry_delta_seed42": eu["bpc"] - po_default["bpc"],
        "wall_ratio": ratio,
        "equal_wall_euclid_steps": eq_steps,
        "equal_wall_euclid_bpc": eq_e["bpc"],
        "equal_wall_delta_bpc": eq_e["bpc"] - po["bpc"],
        "seed3_delta_bpc": seed3_e["bpc"] - seed3_p["bpc"],
        "seed0_delta_bpc": seed0_e["bpc"] - seed0_p["bpc"],
    })

    audit.check("euclidean_control_ignores_geometry_flags",
                abs(eu_flags["bpc"] - eu["bpc"]) <= 1e-9,
                "euclid bpc with/without flags: %.4f / %.4f"
                % (eu_flags["bpc"], eu["bpc"]))
    audit.check("calibrated_step_matched_win_reproduced",
                eu["bpc"] - po["bpc"] > 0.0,
                "seed %d step-matched delta %+.4f BPC"
                % (seed, eu["bpc"] - po["bpc"]))
    audit.check("win_depends_on_nondefault_flags",
                po_default["bpc"] >= po["bpc"] - 1e-9,
                "default-geometry poincare %.4f vs calibrated %.4f"
                % (po_default["bpc"], po["bpc"]))
    audit.check("poincare_slower_per_step", ratio > 1.0,
                "wall-time ratio %.2fx (poincare %.2fs vs euclid %.2fs)"
                % (ratio, po["train_wall_s"], eu["train_wall_s"]))
    audit.check("equal_wall_clock_is_not_step_matched",
                eq_steps != steps,
                "equal-wall-clock euclid runs %d steps vs %d" % (eq_steps, steps))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--binary", default="")
    parser.add_argument("--corpus", default="")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    audit = Audit()
    summary = {"root": str(root)}
    summary["static"] = audit_static(audit, root)

    if args.live:
        binary = Path(args.binary).resolve() if args.binary else root / "wubu_fast"
        if not binary.is_file():
            print("[FAIL] live audit requested but binary missing: %s" % binary)
            summary["passed"] = False
            return 2
        summary["live"] = audit_live(audit, root, binary,
                                     Path(args.corpus).resolve() if args.corpus else Path(""),
                                     args.steps, args.seed)

    summary["passed"] = not audit.failures
    summary["failures"] = audit.failures
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                                       encoding="utf-8")
    print(json.dumps({"passed": summary["passed"],
                      "failures": summary["failures"]}, sort_keys=True))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
