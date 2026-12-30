#!/usr/bin/env python3
"""WuBu MP-2S(p=1/2) same-seed optimizer pilot gate.

Drives the existing ``./wubu_fast`` train/eval CLI without changing the model:
runs a baseline ``--opt muon`` (Muon + AdamW) tiny-preset arm and an opt-in
``--opt mp2s`` (MP-2S + AdamW) arm with identical seed, steps, batch, workers,
corpus and token budget, then reports:

  * per-domain held-out BPC/PPL table (never pooled),
  * downstream greedy-byte accuracy,
  * collapse guard,
  * measured wall/CPU time, latency per token, an energy-per-token estimate
    (CPU time x assumed package watts; this box has no hardware power counter),
  * resident bytes (peak RSS), VRAM footprint (0 on CPU), disk footprint,
  * a Pareto position versus accuracy at matched tokens/params/seed.

A negative same-seed result is reported honestly (pareto_improved=false); the
gate only fails on invariant violations (param/token/step mismatch, incomplete
or non-finite table, collapse, missing evidence).

Source: Spin Transformer paper (two-sided Kronecker MP-2S(p=1/2), section 8).
Every paper number is an unreproduced claim until this local gate agrees.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wubu_arm1_curriculum_pilot as arm1  # noqa: E402
import wubu_arm3_self_teacher_pilot as arm3  # noqa: E402

SCHEMA = "wubu.mp2s.pilot/1"
DOMAINS = arm1.DOMAINS

_DONE_RE = arm3._DONE_RE
_PARAMS_RE = arm3._PARAMS_RE
_BPC_RE = arm3._BPC_RE
_DOMAIN_RE = arm3._DOMAIN_RE
_OVERALL_RE = arm3._OVERALL_RE


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def run_with_rusage(cmd: list[str], timeout: int):
    """Run a subprocess and return (rc, stdout, stderr, rusage)."""
    with tempfile.TemporaryFile() as out_f, tempfile.TemporaryFile() as err_f:
        proc = subprocess.Popen(cmd, stdout=out_f, stderr=err_f)
        start = time.time()
        while True:
            pid, status, ru = os.wait4(proc.pid, os.WNOHANG)
            if pid != 0:
                break
            if time.time() - start > timeout:
                proc.kill()
                os.wait4(proc.pid, 0)
                raise RuntimeError("command timed out: %s" % " ".join(cmd))
            time.sleep(0.02)
        rc = os.waitstatus_to_exitcode(status)
        out_f.seek(0)
        err_f.seek(0)
        out = out_f.read().decode("utf-8", errors="replace")
        err = err_f.read().decode("utf-8", errors="replace")
        return rc, out, err, ru


def train_arm(binary: Path, workdir: Path, name: str, train_file: Path,
              val_file: Path, args, opt: str, crms: float | None) -> dict:
    ckpt = workdir / "arms" / name / "checkpoint.wubu"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(binary), "--train", str(train_file),
        "--val", str(val_file),
        "--scale", args.scale,
        "--steps", str(args.steps),
        "--batch", str(args.batch),
        "--workers", str(args.workers),
        "--seed", str(args.seed),
        "--schedule", "1-sqrt",
        "--wsd-decay-frac", str(args.decay_frac),
        "--opt", opt,
        "--save", str(ckpt),
        "--save-opt",
    ]
    if opt == "mp2s" and crms is not None:
        cmd += ["--mp2s", "--mp2s-crms", str(crms)]
    t0 = time.time()
    rc, out, err, ru = run_with_rusage(cmd, args.timeout)
    wall = time.time() - t0
    if rc != 0:
        raise RuntimeError("train failed (%d): %s\n%s" % (rc, " ".join(cmd), err[-800:]))
    m_params = _PARAMS_RE.search(out)
    m_done = _DONE_RE.search(out)
    m_bpc = _BPC_RE.search(out)
    if not m_done:
        raise RuntimeError("missing Done! line for %s" % name)
    tokens = int(m_done.group(2))
    steps_done = int(m_done.group(1))
    disk_bytes = ckpt.stat().st_size if ckpt.exists() else 0
    cpu_seconds = float(ru.ru_utime + ru.ru_stime)
    return {
        "arm": name,
        "opt": opt,
        "crms": crms,
        "params": int(m_params.group(1)) if m_params else None,
        "steps": steps_done,
        "tokens": tokens,
        "train_seconds": float(m_done.group(3)),
        "train_wall_seconds": round(wall, 6),
        "train_cpu_seconds": round(cpu_seconds, 6),
        "tokens_per_second": round(tokens / wall, 3) if wall > 0 else None,
        "latency_per_token_s": round(wall / tokens, 9) if tokens > 0 else None,
        "energy_per_token_j_est": round(cpu_seconds * args.cpu_watts / tokens, 9) if tokens > 0 else None,
        "energy_basis": "estimate: cpu_seconds * %.2f W (no hardware power counter)" % args.cpu_watts,
        "peak_rss_bytes": int(ru.ru_maxrss) * 1024,
        "vram_bytes": 0,
        "vram_note": "CPU-only run; no device allocation measured",
        "disk_bytes": disk_bytes,
        "final_val_bpc": float(m_bpc.group(1)) if m_bpc else None,
        "checkpoint": str(ckpt),
    }


def evaluate_arm(binary: Path, arm: dict, workdir: Path, args) -> dict:
    arm.update(arm3.evaluate_checkpoint(binary, Path(arm["checkpoint"]), workdir, args))
    val_all = (workdir / "val_all.txt").read_bytes().decode("utf-8", errors="replace")
    arm["downstream"] = arm3.downstream_accuracy(
        binary, Path(arm["checkpoint"]), val_all,
        args.downstream_samples, args.seed, args.timeout)
    return arm


def pareto_positions(arms: dict) -> dict:
    """Pareto frontier over (BPC lower better, latency, energy, peak RSS)."""
    names = list(arms.keys())
    keys = ("final_val_bpc", "latency_per_token_s", "energy_per_token_j_est", "peak_rss_bytes")
    dominated = {n: False for n in names}
    for a in names:
        for b in names:
            if a == b:
                continue
            ra, rb = arms[a], arms[b]
            if not all(_finite(ra.get(k)) and _finite(rb.get(k)) for k in keys):
                continue
            no_worse = all(float(rb[k]) <= float(ra[k]) for k in keys)
            strictly_better = any(float(rb[k]) < float(ra[k]) for k in keys)
            if no_worse and strictly_better:
                dominated[a] = True
    pos = {}
    for n in names:
        row = {k: arms[n].get(k) for k in keys}
        row["dominated"] = dominated[n]
        row["on_frontier"] = not dominated[n]
        pos[n] = row
    return pos


def run_pilot(args) -> dict:
    binary = str((ROOT / args.binary).resolve()) if not os.path.isabs(args.binary) else args.binary
    root = Path(args.root).resolve()
    workdir = Path(args.workdir)
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    train_docs, val_docs, split_manifest = arm1.collect_domain_docs(
        root, DOMAINS, args.chunk_bytes, args.val_fraction,
        args.train_budget, args.val_budget)
    for domain in DOMAINS:
        shared = set(split_manifest[domain]["train"]) & set(split_manifest[domain]["val"])
        if shared:
            raise SystemExit("ERROR: train/val source leak in domain %s" % domain)
        content = "".join(d["text"] + "\n" for d in val_docs if d["domain"] == domain).encode("utf-8")
        (workdir / ("val_" + domain + ".txt")).write_bytes(content)
    val_all = b"".join((workdir / ("val_" + d + ".txt")).read_bytes() for d in DOMAINS)
    (workdir / "val_all.txt").write_bytes(val_all)

    docs_by_domain = {d: [x for x in train_docs if x["domain"] == d] for d in DOMAINS}
    real_corpus = arm1.build_baseline_corpus(docs_by_domain, args.corpus_bytes, args.seed)
    if len(real_corpus) < 1024:
        raise SystemExit("ERROR: real corpus too small")
    train_real = workdir / "train_real.txt"
    train_real.write_bytes(real_corpus)

    arms = {}
    baseline = train_arm(binary, workdir, "baseline_muon", train_real,
                         workdir / "val_all.txt", args, "muon", None)
    evaluate_arm(binary, baseline, workdir, args)
    arms["baseline_muon"] = baseline

    crms_list = [float(x) for x in args.crms_sweep.split(",")] if args.crms_sweep else [args.crms]
    for idx, crms in enumerate(crms_list):
        name = "mp2s_crms_%g" % crms if len(crms_list) > 1 else "mp2s"
        arm = train_arm(binary, workdir, name, train_real,
                        workdir / "val_all.txt", args, "mp2s", crms)
        evaluate_arm(binary, arm, workdir, args)
        arms[name] = arm

    # Per-domain table (never pooled).
    per_domain_table = []
    base_rows = arms["baseline_muon"].get("per_domain", {})
    for arm_name, res in arms.items():
        for domain in DOMAINS:
            row = res.get("per_domain", {}).get(domain, {})
            base_row = base_rows.get(domain, {})
            per_domain_table.append({
                "arm": arm_name,
                "domain": domain,
                "bpc": row.get("bpc"),
                "ppl": row.get("ppl"),
                "loss": row.get("loss"),
                "delta_bpc_vs_baseline": (
                    (row["bpc"] - base_row["bpc"])
                    if _finite(row.get("bpc")) and _finite(base_row.get("bpc")) else None),
            })

    failures = []
    params_set = {res["params"] for res in arms.values()}
    if len(params_set) != 1:
        failures.append("param mismatch across arms: %s" % sorted(p for p in params_set if p is not None))
    steps_set = {res["steps"] for res in arms.values()}
    if steps_set != {args.steps}:
        failures.append("step mismatch: %s != %d" % (sorted(steps_set), args.steps))
    tokens_set = {res["tokens"] for res in arms.values()}
    if len(tokens_set) != 1:
        failures.append("token mismatch across arms: %s" % sorted(tokens_set))
    if len(per_domain_table) != len(arms) * len(DOMAINS):
        failures.append("per-domain table incomplete")
    for arm_name, res in arms.items():
        if not _finite(res.get("final_val_bpc")):
            failures.append("%s: missing final val BPC" % arm_name)
        for domain in DOMAINS:
            row = res.get("per_domain", {}).get(domain, {})
            if not all(_finite(row.get(k)) for k in ("bpc", "ppl", "loss")):
                failures.append("%s: missing/non-finite per-domain row for %s" % (arm_name, domain))

    # Collapse guard: no NaN/Inf BPC and not at the 8-bit uniform ceiling.
    collapse = {"max_uniform_bpc": 8.0, "arms": {}}
    for arm_name, res in arms.items():
        bpc = res.get("final_val_bpc")
        collapsed = (not _finite(bpc)) or float(bpc) >= 8.0
        collapse["arms"][arm_name] = {
            "final_val_bpc": bpc,
            "collapsed": bool(collapsed),
        }
        if collapsed:
            failures.append("%s: collapse guard triggered (bpc=%s)" % (arm_name, bpc))

    pareto = pareto_positions(arms)
    mp2s_names = [n for n in arms if n.startswith("mp2s")]
    base_bpc = arms["baseline_muon"].get("final_val_bpc")
    pareto_improved = False
    for name in mp2s_names:
        if pareto[name]["on_frontier"] and not pareto["baseline_muon"]["on_frontier"]:
            pareto_improved = True

    report = {
        "schema": SCHEMA,
        "source": {
            "repo": "https://github.com/evaccorp/spinor_loop_transformer",
            "section": 8,
            "draft_notice": "conceptual LLM-generated working paper; every number is an unreproduced claim until this local same-seed gate agrees",
        },
        "config": {
            "scale": args.scale,
            "seed": args.seed,
            "steps": args.steps,
            "batch": args.batch,
            "workers": args.workers,
            "corpus_bytes": args.corpus_bytes,
            "crms": args.crms,
            "crms_sweep": crms_list,
            "cpu_watts_assumed": args.cpu_watts,
            "schedule": "1-sqrt (5% warmup / 75% plateau / 20% quench to 0.05 eta_max)",
        },
        "arms": arms,
        "per_domain_table": per_domain_table,
        "pareto": pareto,
        "pareto_improved": bool(pareto_improved),
        "collapse": collapse,
        "gate": {"passed": len(failures) == 0, "failures": failures,
                 "note": "negative same-seed result is reported, not hidden; never pooled"},
    }
    return report


def render_markdown(report: dict) -> str:
    lines = [
        "# WuBu MP-2S(p=1/2) same-seed optimizer pilot",
        "",
        "Source: Spin Transformer paper section 8 (draft notice: every paper number is an",
        "unreproduced claim until this local same-seed gate agrees).",
        "",
        "## Config",
        "",
        f"- scale `{report['config']['scale']}`, seed `{report['config']['seed']}`, "
        f"steps `{report['config']['steps']}`, batch `{report['config']['batch']}`, "
        f"workers `{report['config']['workers']}`",
        f"- schedule `{report['config']['schedule']}`",
        f"- energy estimate: `{report['config']['cpu_watts_assumed']} W` assumed package power "
        "(no hardware power counter on this box)",
        "",
        "## Per-domain held-out BPC table",
        "",
        "| arm | domain | BPC | PPL | delta BPC vs baseline |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in report["per_domain_table"]:
        bpc = "n/a" if row["bpc"] is None else f"{row['bpc']:.4f}"
        ppl = "n/a" if row["ppl"] is None else f"{row['ppl']:.2f}"
        d = "n/a" if row["delta_bpc_vs_baseline"] is None else f"{row['delta_bpc_vs_baseline']:+.4f}"
        lines.append(f"| {row['arm']} | {row['domain']} | {bpc} | {ppl} | {d} |")
    lines += [
        "",
        "## Efficiency and Pareto position at matched tokens/params/seed",
        "",
        "| arm | params | peak RSS bytes | VRAM | disk bytes | wall s | CPU s | "
        "latency/token s | energy/token J (est) | final BPC | on frontier |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, arm in report["arms"].items():
        lines.append(
            "| %s | %s | %s | %s | %s | %.3f | %.3f | %.6g | %.6g | %.4f | %s |" % (
                name, arm.get("params"), arm.get("peak_rss_bytes"), arm.get("vram_bytes"),
                arm.get("disk_bytes"), arm.get("train_wall_seconds") or 0.0,
                arm.get("train_cpu_seconds") or 0.0,
                arm.get("latency_per_token_s") or 0.0,
                arm.get("energy_per_token_j_est") or 0.0,
                arm.get("final_val_bpc") or float("nan"),
                "yes" if report["pareto"][name]["on_frontier"] else "no"))
    lines += [
        "",
        "## Verdict",
        "",
        f"- same-seed Pareto improvement: `{report['pareto_improved']}`",
        f"- gate invariants passed: `{report['gate']['passed']}`",
        f"- failures: `{report['gate']['failures'] or 'none'}`",
        "- Negative same-seed results are kept as negative; per-domain rows are never pooled.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--binary", default="./wubu_fast")
    parser.add_argument("--workdir", default="checkpoints/mp2s_pilot")
    parser.add_argument("--scale", default="tiny")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--chunk-bytes", type=int, default=384)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--train-budget", type=int, default=1024 * 1024)
    parser.add_argument("--val-budget", type=int, default=96 * 1024)
    parser.add_argument("--corpus-bytes", type=int, default=128 * 1024)
    parser.add_argument("--downstream-samples", type=int, default=64)
    parser.add_argument("--crms", type=float, default=0.45)
    parser.add_argument("--crms-sweep", default="")
    parser.add_argument("--decay-frac", type=float, default=0.20)
    parser.add_argument("--cpu-watts", type=float, default=15.0)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--json-out", default="checkpoints/mp2s_pilot/report.json")
    parser.add_argument("--markdown-out", default="docs/MP2S_PILOT.md")
    args = parser.parse_args(argv)

    start = time.time()
    report = run_pilot(args)
    report["elapsed_seconds"] = round(time.time() - start, 2)
    json_out = Path(args.json_out)
    md_out = Path(args.markdown_out)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(render_markdown(report))

    g = report["gate"]
    print("[mp2s] gate_passed=%s pareto_improved=%s baseline_bpc=%.4f mp2s_bpc=%s "
          "params=%s tokens=%s" % (
              g["passed"], report["pareto_improved"],
              report["arms"]["baseline_muon"].get("final_val_bpc") or float("nan"),
              ", ".join("%.4f" % report["arms"][n]["final_val_bpc"]
                        for n in report["arms"] if n.startswith("mp2s")),
              report["arms"]["baseline_muon"].get("params"),
              report["arms"]["baseline_muon"].get("tokens")))
    if g["failures"]:
        for failure in g["failures"]:
            print("GATE FAILURE: " + failure, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
