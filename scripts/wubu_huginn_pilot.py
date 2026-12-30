#!/usr/bin/env python3
"""WuBu Huginn fixed-point loop-training same-seed pilot gate.

Drives the existing ``./wubu_fast`` train/eval CLI without changing the model:
runs a baseline fixed-depth looped arm (``--loops R``) and an opt-in
``--huginn`` arm with identical seed, steps, batch, workers, corpus, params,
and token budget, then reports:

  * per-domain held-out BPC/PPL table (never pooled) at the trained depth,
  * test-time loop-depth sweep R=1..8 BPC for both arms (fixed-R blow-up
    detection for the baseline and Huginn stability),
  * downstream greedy-byte accuracy and a collapse guard,
  * measured wall/CPU time, latency per token, an energy-per-token estimate
    (CPU time x assumed package watts; this box has no hardware power counter),
  * resident bytes (peak RSS), VRAM footprint (0 on CPU), disk footprint,
  * a Pareto position versus accuracy at matched tokens/params/seed,
  * the Huginn unit/FD gate result from ``test_huginn``.

A negative same-seed result is reported honestly (pareto_improved=false); the
gate only fails on invariant violations (param/token/step mismatch, incomplete
or non-finite table, collapse, missing unit/FD evidence).

Source: Spin Transformer paper section 7.3 Eq. (7.7); draft notice says
conceptual LLM-generated working paper with no validity claims, so every paper
number is an unreproduced claim until this local same-seed gate agrees.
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

SCHEMA = "wubu.huginn.pilot/1"
DOMAINS = arm1.DOMAINS

_DONE_RE = arm3._DONE_RE
_PARAMS_RE = arm3._PARAMS_RE
_BPC_RE = arm3._BPC_RE
_DOMAIN_RE = arm3._DOMAIN_RE
_OVERALL_RE = arm3._OVERALL_RE

TRAIN_R = 4
SWEEP_R = list(range(1, 9))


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
              val_file: Path, args, huginn: bool) -> dict:
    ckpt = workdir / "arms" / name / "checkpoint.wubu"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(binary), "--train", str(train_file),
        "--val", str(val_file),
        "--scale", args.scale,
        "--n-layers", str(args.n_layers),
        "--loops", str(TRAIN_R),
        "--steps", str(args.steps),
        "--batch", str(args.batch),
        "--workers", str(args.workers),
        "--seed", str(args.seed),
        "--schedule", "1-sqrt",
        "--wsd-decay-frac", str(args.decay_frac),
        "--opt", "muon",
        "--save", str(ckpt),
        "--save-opt",
    ]
    if huginn:
        cmd += [
            "--huginn",
            "--huginn-pre-max", str(args.huginn_pre_max),
            "--huginn-bptt", str(args.huginn_bptt),
            "--huginn-gamma-m", str(args.huginn_gamma_m),
            "--huginn-gamma-a", str(args.huginn_gamma_a),
            "--huginn-lambda-anc", str(args.huginn_lambda_anc),
        ]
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
        "huginn": huginn,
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


def eval_loop_depth(binary: Path, ckpt: Path, val_file: Path, loops: int,
                    args) -> dict:
    cmd = [str(binary), "--eval", str(ckpt), "--val", str(val_file),
           "--loops", str(loops)]
    rc, out, err, ru = run_with_rusage(cmd, args.timeout)
    if rc != 0:
        raise RuntimeError("eval at R=%d failed: %s" % (loops, err[-400:]))
    m = _OVERALL_RE.search(out)
    if not m:
        raise RuntimeError("missing OVERALL line at R=%d" % loops)
    return {
        "loops": loops,
        "loss": float(m.group(1)),
        "bpc": float(m.group(2)),
        "ppl": float(m.group(3)),
        "cpu_seconds": round(float(ru.ru_utime + ru.ru_stime), 6),
    }


def run_sweep(binary: Path, arm: dict, workdir: Path, args) -> dict:
    rows = []
    for R in SWEEP_R:
        row = eval_loop_depth(binary, Path(arm["checkpoint"]),
                              workdir / "val_all.txt", R, args)
        rows.append(row)
    base_at_train = next(r["bpc"] for r in rows if r["loops"] == TRAIN_R)
    for row in rows:
        row["delta_bpc_vs_train_r"] = row["bpc"] - base_at_train
    return {"arm": arm["arm"], "rows": rows, "bpc_at_train_r": base_at_train}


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


def run_unit_gate(binary_dir: Path, args) -> dict:
    test_bin = binary_dir / "test_huginn"
    if not test_bin.exists():
        return {"ran": False, "passed": False, "detail": "test_huginn binary missing"}
    rc, out, err, _ru = run_with_rusage([str(test_bin)], args.timeout)
    tail = out.strip().splitlines()[-1] if out.strip() else ""
    return {"ran": True, "passed": rc == 0, "rc": rc,
            "summary": tail, "stderr_tail": err.strip().splitlines()[-1] if err.strip() else ""}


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
    baseline = train_arm(binary, workdir, "baseline_fixed", train_real,
                         workdir / "val_all.txt", args, False)
    evaluate_arm(binary, baseline, workdir, args)
    arms["baseline_fixed"] = baseline

    hug = train_arm(binary, workdir, "huginn", train_real,
                    workdir / "val_all.txt", args, True)
    evaluate_arm(binary, hug, workdir, args)
    arms["huginn"] = hug

    sweeps = {
        "baseline_fixed": run_sweep(binary, arms["baseline_fixed"], workdir, args),
        "huginn": run_sweep(binary, arms["huginn"], workdir, args),
    }

    per_domain_table = []
    base_rows = arms["baseline_fixed"].get("per_domain", {})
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

    unit_gate = run_unit_gate(Path(binary).resolve().parent, args)

    failures = []
    if not unit_gate.get("passed"):
        failures.append("unit/FD gate failed: %s" % unit_gate)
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
    for arm_name, sw in sweeps.items():
        got = [r["loops"] for r in sw["rows"]]
        if got != SWEEP_R:
            failures.append("%s: sweep rows incomplete %s" % (arm_name, got))
        if not all(_finite(r["bpc"]) for r in sw["rows"]):
            failures.append("%s: non-finite sweep BPC" % arm_name)

    collapse = {"max_uniform_bpc": 8.0, "arms": {}}
    for arm_name, res in arms.items():
        bpc = res.get("final_val_bpc")
        collapsed = (not _finite(bpc)) or float(bpc) >= 8.0
        collapse["arms"][arm_name] = {"final_val_bpc": bpc, "collapsed": bool(collapsed)}
        if collapsed:
            failures.append("%s: collapse guard triggered (bpc=%s)" % (arm_name, bpc))

    def _sweep_blowup(sw):
        by_r = {r["loops"]: r for r in sw["rows"]}
        train_bpc = by_r[TRAIN_R]["bpc"]
        test_rs = [r for r in (4, 6, 8) if r in by_r]
        deltas = {str(r): by_r[r]["bpc"] - train_bpc for r in test_rs}
        worst = max(deltas.values()) if deltas else 0.0
        return {
            "train_r": TRAIN_R,
            "deltas_vs_train_r": deltas,
            "worst_bpc_increase": worst,
            "blowup_present": bool(worst > args.blowup_bpc),
            "max_bpc_over_sweep": max(r["bpc"] for r in sw["rows"]),
            "min_bpc_over_sweep": min(r["bpc"] for r in sw["rows"]),
        }

    sweep_summary = {
        "baseline_fixed": _sweep_blowup(sweeps["baseline_fixed"]),
        "huginn": _sweep_blowup(sweeps["huginn"]),
        "blowup_threshold_bpc": args.blowup_bpc,
    }

    pareto = pareto_positions(arms)
    pareto_improved = bool(
        pareto["huginn"]["on_frontier"] and
        not pareto["baseline_fixed"]["on_frontier"])
    _lb, _ll = arms["baseline_fixed"], arms["huginn"]
    _lat_ratio = (_ll["latency_per_token_s"] / _lb["latency_per_token_s"]
                  if _finite(_lb.get("latency_per_token_s")) and _lb["latency_per_token_s"] > 0
                  and _finite(_ll.get("latency_per_token_s")) else None)
    _en_ratio = (_ll["energy_per_token_j_est"] / _lb["energy_per_token_j_est"]
                 if _finite(_lb.get("energy_per_token_j_est")) and _lb["energy_per_token_j_est"] > 0
                 and _finite(_ll.get("energy_per_token_j_est")) else None)
    bpc_delta = ((_ll["final_val_bpc"] - _lb["final_val_bpc"])
                 if _finite(_ll.get("final_val_bpc")) and _finite(_lb.get("final_val_bpc")) else None)
    if pareto_improved:
        verdict_tag = "strict_pareto_win"
    elif bpc_delta is not None and bpc_delta < 0.0 and _lat_ratio is not None and _lat_ratio > 1.0:
        verdict_tag = "accuracy_gain_efficiency_loss_non_dominated"
    else:
        verdict_tag = "no_gain"

    report = {
        "schema": SCHEMA,
        "source": {
            "paper": "Spin Transformer (conceptual LLM-generated draft; no validity claims)",
            "section": "7.3 Eq. (7.7) and surrounding four-part Huginn loop-training protocol",
        },
        "config": {
            "scale": args.scale,
            "n_layers": args.n_layers,
            "seed": args.seed,
            "steps": args.steps,
            "batch": args.batch,
            "workers": args.workers,
            "train_loops": TRAIN_R,
            "corpus_bytes": args.corpus_bytes,
            "huginn_pre_max": args.huginn_pre_max,
            "huginn_bptt": args.huginn_bptt,
            "huginn_gamma_m": args.huginn_gamma_m,
            "huginn_gamma_a": args.huginn_gamma_a,
            "huginn_lambda_anc": args.huginn_lambda_anc,
            "huginn_bridge": 0,
            "cpu_watts_assumed": args.cpu_watts,
            "schedule": "1-sqrt (5% warmup / 75% plateau / 20% quench to 0.05 eta_max)",
        },
        "arms": arms,
        "per_domain_table": per_domain_table,
        "loop_depth_sweep": sweeps,
        "sweep_summary": sweep_summary,
        "unit_gate": unit_gate,
        "pareto": pareto,
        "pareto_improved": bool(pareto_improved),
        "bpc_delta_vs_baseline": bpc_delta,
        "latency_ratio_vs_baseline": _lat_ratio,
        "energy_ratio_vs_baseline": _en_ratio,
        "verdict": verdict_tag,
        "collapse": collapse,
        "gate": {"passed": len(failures) == 0, "failures": failures,
                 "note": "negative same-seed result is reported, not hidden; never pooled"},
    }
    return report


def render_markdown(report: dict) -> str:
    lines = [
        "# WuBu Huginn fixed-point loop-training same-seed pilot",
        "",
        "Source: Spin Transformer paper section 7.3 Eq. (7.7) and protocol. Draft notice:",
        "conceptual LLM-generated working paper; every paper number is an unreproduced claim",
        "until this local same-seed gate agrees.",
        "",
        "## Mapping to WuBuPreTrain's looped model",
        "",
        "- WuBu looped schedule for n_layers >= 3: layer 0 = prelude, layers 1..L-2 = shared",
        "  core applied R times, layer L-1 = untied coda.",
        "- Opt-in `--huginn` (default off) replaces fixed-depth training with the four-part",
        "  protocol: time-homogeneous gamma_m/gamma_a/lambda_anc injection at every core",
        "  cycle, optional stationary SO(d_head) bridge (off in this pilot -> identity),",
        "  immutable post-prelude anchor with live anchor gradients routed through the",
        "  prelude/front-end, and r_pre ~ Unif{0..5} forward-only stop-gradient pre-loops",
        "  followed by r_bptt = 2 full-BPTT core cycles (effective depth 2..7, fixed",
        "  2-cycle backward graph).",
        "- Baseline arm uses the existing WuBu loop schedule unchanged (default off).",
        "",
        "## Config",
        "",
        f"- scale `{report['config']['scale']}`, n_layers `{report['config']['n_layers']}`, "
        f"seed `{report['config']['seed']}`, steps `{report['config']['steps']}`, "
        f"batch `{report['config']['batch']}`, workers `{report['config']['workers']}`",
        f"- fixed training loop depth R=`{report['config']['train_loops']}`; "
        f"huginn pre_max=`{report['config']['huginn_pre_max']}`, "
        f"bptt=`{report['config']['huginn_bptt']}`, "
        f"gamma_m=`{report['config']['huginn_gamma_m']}`, "
        f"gamma_a=`{report['config']['huginn_gamma_a']}`, "
        f"lambda_anc=`{report['config']['huginn_lambda_anc']}`, "
        f"bridge=0 (identity)",
        f"- energy estimate: `{report['config']['cpu_watts_assumed']} W` assumed package power "
        "(no hardware power counter on this box)",
        "",
        "## Unit / FD gate",
        "",
        f"- ran: `{report['unit_gate'].get('ran')}`, passed: `{report['unit_gate'].get('passed')}`, "
        f"summary: `{report['unit_gate'].get('summary')}`",
        "",
        "## Per-domain held-out BPC table (at trained depth R=4)",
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
        "## Test-time loop-depth sweep R=1..8",
        "",
        "| R | baseline BPC | baseline delta vs R=4 | huginn BPC | huginn delta vs R=4 |",
        "| --- | --- | --- | --- | --- |",
    ]
    b_by_r = {r["loops"]: r for r in report["loop_depth_sweep"]["baseline_fixed"]["rows"]}
    h_by_r = {r["loops"]: r for r in report["loop_depth_sweep"]["huginn"]["rows"]}
    for R in SWEEP_R:
        br = b_by_r[R]
        hr = h_by_r[R]
        lines.append(
            "| %d | %.4f | %+.4f | %.4f | %+.4f |" % (
                R, br["bpc"], br["delta_bpc_vs_train_r"],
                hr["bpc"], hr["delta_bpc_vs_train_r"]))
    lines += [
        "",
        "## Fixed-R blow-up and Huginn stability",
        "",
        f"- baseline blow-up present: `{report['sweep_summary']['baseline_fixed']['blowup_present']}` "
        f"(worst increase `{report['sweep_summary']['baseline_fixed']['worst_bpc_increase']:+.4f}` BPC)",
        f"- huginn blow-up present: `{report['sweep_summary']['huginn']['blowup_present']}` "
        f"(worst increase `{report['sweep_summary']['huginn']['worst_bpc_increase']:+.4f}` BPC)",
        f"- blow-up threshold: `{report['sweep_summary']['blowup_threshold_bpc']}` BPC; "
        "a baseline blow-up is reported as a finding, not hidden.",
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
        f"- verdict tag: `{report.get('verdict')}`",
        f"- overall BPC delta vs baseline: `{report.get('bpc_delta_vs_baseline')}` "
        f"(latency x`{report.get('latency_ratio_vs_baseline')}`, "
        f"energy x`{report.get('energy_ratio_vs_baseline')}`)",
        f"- gate invariants passed: `{report['gate']['passed']}`",
        f"- failures: `{report['gate']['failures'] or 'none'}`",
        "- Negative same-seed results are kept as negative; per-domain rows are never pooled.",
        "- Accuracy-only or efficiency-only headlines are not accepted under the efficiency law.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--binary", default="./wubu_fast")
    parser.add_argument("--workdir", default="checkpoints/huginn_pilot")
    parser.add_argument("--scale", default="tiny")
    parser.add_argument("--n-layers", type=int, default=3)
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
    parser.add_argument("--huginn-pre-max", type=int, default=5)
    parser.add_argument("--huginn-bptt", type=int, default=2)
    parser.add_argument("--huginn-gamma-m", type=float, default=1.0)
    parser.add_argument("--huginn-gamma-a", type=float, default=1.0)
    parser.add_argument("--huginn-lambda-anc", type=float, default=0.25)
    parser.add_argument("--blowup-bpc", type=float, default=0.25)
    parser.add_argument("--decay-frac", type=float, default=0.20)
    parser.add_argument("--cpu-watts", type=float, default=15.0)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--json-out", default="checkpoints/huginn_pilot/report.json")
    parser.add_argument("--markdown-out", default="docs/HUGINN_PILOT.md")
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
    print("[huginn] gate_passed=%s pareto_improved=%s baseline_bpc=%.4f huginn_bpc=%.4f "
          "params=%s tokens=%s unit=%s" % (
              g["passed"], report["pareto_improved"],
              report["arms"]["baseline_fixed"].get("final_val_bpc") or float("nan"),
              report["arms"]["huginn"].get("final_val_bpc") or float("nan"),
              report["arms"]["baseline_fixed"].get("params"),
              report["arms"]["baseline_fixed"].get("tokens"),
              report["unit_gate"].get("passed")))
    if g["failures"]:
        for failure in g["failures"]:
            print("GATE FAILURE: " + failure, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())