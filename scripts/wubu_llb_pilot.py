#!/usr/bin/env python3
"""WuBu Spin Transformer Section 4 True LLB same-seed pilot gate.

Drives the existing ``./wubu_fast`` train/eval CLI without changing the baseline:
runs a default-off (baseline) arm and an opt-in ``--llb`` arm with identical
seed, steps, batch, workers, corpus and token budget, then reports:

  * per-domain held-out BPC/PPL plus per-domain greedy-byte verifier accuracy,
  * overall downstream greedy-byte accuracy at n=256 with Wilson 95% CIs,
  * collapse guard,
  * measured wall/CPU time, latency per token, an energy-per-token estimate
    (CPU seconds x assumed package watts; this box has no hardware power counter),
  * resident bytes (peak RSS), VRAM footprint (0 on CPU), disk footprint,
  * a Pareto position versus accuracy at matched tokens/params/seed.

Source: Spin Transformer paper Section 4 Eqs. (4.1)-(4.4), Proposition 1;
draft notice: conceptual LLM-generated working paper with no validity claims.
Every paper number is an unreproduced claim until this local same-seed gate
agrees. The LLB arm is opt-in and default off; a downstream regression is
reported as mixed axes and never adopted.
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

SCHEMA = "wubu.llb.pilot/1"
DOMAINS = arm1.DOMAINS

_DONE_RE = arm3._DONE_RE
_PARAMS_RE = arm3._PARAMS_RE
_BPC_RE = arm3._BPC_RE
_DOMAIN_RE = arm3._DOMAIN_RE
_OVERALL_RE = arm3._OVERALL_RE


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def wilson_ci(hits: int, n: int, z: float = 1.959963984540054) -> tuple[float | None, float | None]:
    if n <= 0:
        return None, None
    p = hits / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(max(0.0, p * (1.0 - p) / n + z * z / (4.0 * n * n))) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def run_with_rusage(cmd: list[str], timeout: int):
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
              val_file: Path, args, use_llb: bool) -> dict:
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
        "--opt", "muon",
        "--save", str(ckpt),
        "--save-opt",
    ]
    if use_llb:
        cmd += [
            "--llb",
            "--llb-dt", str(args.llb_dt),
            "--llb-omega", str(args.llb_omega),
            "--llb-vtilde-max", str(args.llb_vtilde_max),
            "--llb-gamma-h", str(args.llb_gamma_h),
            "--llb-lambda-anc", str(args.llb_lambda_anc),
            "--llb-lambda-par", str(args.llb_lambda_par),
            "--llb-m-e2-raw", str(args.llb_m_e2_raw),
            "--llb-e-cap", str(args.llb_e_cap),
            "--llb-q-max", str(args.llb_q_max),
            "--llb-stem-r0", str(args.llb_stem_r0),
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
        "llb": use_llb,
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


def downstream_accuracy_ci(binary: Path, ckpt: Path, val_text: str,
                           samples: int, seed: int, timeout: int) -> dict:
    if samples <= 0 or len(val_text) < 128:
        return {"accuracy": None, "samples": 0, "hits": 0,
                "ci95_low": None, "ci95_high": None}
    import random
    rng = random.Random(seed)
    requests = []
    for _ in range(samples):
        start = rng.randrange(8, len(val_text) - 68)
        requests.append({"prompt": val_text[start:start + 64],
                         "continuation": val_text[start + 64]})
    rows = arm3.eval_logprobs(binary, ckpt, requests, timeout)
    hits = sum(1 for row in rows if row.get("is_greedy"))
    lo, hi = wilson_ci(hits, len(rows))
    return {"accuracy": hits / len(rows), "samples": len(rows), "hits": hits,
            "ci95_low": lo, "ci95_high": hi}


def evaluate_arm(binary: Path, arm: dict, workdir: Path, args) -> dict:
    arm.update(arm3.evaluate_checkpoint(binary, Path(arm["checkpoint"]), workdir, args))
    val_all = (workdir / "val_all.txt").read_bytes().decode("utf-8", errors="replace")
    arm["downstream"] = downstream_accuracy_ci(
        binary, Path(arm["checkpoint"]), val_all,
        args.downstream_samples, args.seed, args.timeout)
    per_domain_ds = {}
    for domain in DOMAINS:
        p = workdir / ("val_" + domain + ".txt")
        if not p.exists():
            per_domain_ds[domain] = {"accuracy": None, "samples": 0, "hits": 0,
                                     "ci95_low": None, "ci95_high": None}
            continue
        text = p.read_bytes().decode("utf-8", errors="replace")
        per_domain_ds[domain] = downstream_accuracy_ci(
            binary, Path(arm["checkpoint"]), text,
            args.per_domain_downstream_samples, args.seed, args.timeout)
    arm["per_domain_downstream"] = per_domain_ds
    return arm


def pareto_positions(arms: dict) -> dict:
    """Pareto frontier: lower BPC/latency/energy/RSS/disk, higher accuracy."""
    names = list(arms.keys())
    lower_keys = ("final_val_bpc", "latency_per_token_s",
                  "energy_per_token_j_est", "peak_rss_bytes", "disk_bytes")
    dominated = {n: False for n in names}
    for a in names:
        for b in names:
            if a == b:
                continue
            ra, rb = arms[a], arms[b]
            if not all(_finite(ra.get(k)) and _finite(rb.get(k)) for k in lower_keys):
                continue
            aa = ra.get("downstream", {}).get("accuracy")
            ab = rb.get("downstream", {}).get("accuracy")
            if not (_finite(aa) and _finite(ab)):
                continue
            no_worse = all(float(rb[k]) <= float(ra[k]) for k in lower_keys) and float(ab) >= float(aa)
            strictly_better = (any(float(rb[k]) < float(ra[k]) for k in lower_keys) or
                               float(ab) > float(aa))
            if no_worse and strictly_better:
                dominated[a] = True
    pos = {}
    for n in names:
        row = {k: arms[n].get(k) for k in lower_keys}
        row["downstream_accuracy"] = arms[n].get("downstream", {}).get("accuracy")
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
    baseline = train_arm(binary, workdir, "baseline_llb_off", train_real,
                         workdir / "val_all.txt", args, False)
    evaluate_arm(binary, baseline, workdir, args)
    arms["baseline_llb_off"] = baseline

    llb = train_arm(binary, workdir, "llb", train_real,
                    workdir / "val_all.txt", args, True)
    evaluate_arm(binary, llb, workdir, args)
    arms["llb"] = llb

    per_domain_table = []
    base_rows = arms["baseline_llb_off"].get("per_domain", {})
    for arm_name, res in arms.items():
        for domain in DOMAINS:
            row = res.get("per_domain", {}).get(domain, {})
            base_row = base_rows.get(domain, {})
            ds = res.get("per_domain_downstream", {}).get(domain, {})
            per_domain_table.append({
                "arm": arm_name,
                "domain": domain,
                "bpc": row.get("bpc"),
                "ppl": row.get("ppl"),
                "loss": row.get("loss"),
                "verifier_accuracy": ds.get("accuracy"),
                "verifier_ci95_low": ds.get("ci95_low"),
                "verifier_ci95_high": ds.get("ci95_high"),
                "verifier_samples": ds.get("samples"),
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
        ds = res.get("downstream", {})
        if args.downstream_samples > 0 and not _finite(ds.get("accuracy")):
            failures.append("%s: missing downstream accuracy" % arm_name)
        for domain in DOMAINS:
            row = res.get("per_domain", {}).get(domain, {})
            if not all(_finite(row.get(k)) for k in ("bpc", "ppl", "loss")):
                failures.append("%s: missing/non-finite per-domain row for %s" % (arm_name, domain))
            dsd = res.get("per_domain_downstream", {}).get(domain, {})
            if args.per_domain_downstream_samples > 0 and not _finite(dsd.get("accuracy")):
                failures.append("%s: missing per-domain verifier accuracy for %s" % (arm_name, domain))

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
    base_acc = arms["baseline_llb_off"]["downstream"].get("accuracy")
    llb_acc = arms["llb"]["downstream"].get("accuracy")
    downstream_regressed = bool(
        _finite(base_acc) and _finite(llb_acc) and float(llb_acc) < float(base_acc))
    pareto_improved = bool(
        pareto["llb"]["on_frontier"] and
        not pareto["baseline_llb_off"]["on_frontier"] and
        not downstream_regressed)
    _lb, _ll = arms["baseline_llb_off"], arms["llb"]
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
    elif downstream_regressed:
        verdict_tag = "downstream_regression_mixed_axes_not_adopted"
    elif bpc_delta is not None and bpc_delta < 0.0 and _lat_ratio is not None and _lat_ratio > 1.0:
        verdict_tag = "accuracy_gain_efficiency_loss_non_dominated"
    else:
        verdict_tag = "no_gain"
    adopted = bool(pareto_improved and not downstream_regressed)

    report = {
        "schema": SCHEMA,
        "source": {
            "repo": "https://github.com/evaccorp/spinor_loop_transformer",
            "section": "Section 4 Eqs. (4.1)-(4.4), Proposition 1",
            "draft_notice": "conceptual LLM-generated working paper; every number is an unreproduced claim until this local same-seed gate agrees",
        },
        "config": {
            "scale": args.scale,
            "seed": args.seed,
            "steps": args.steps,
            "batch": args.batch,
            "workers": args.workers,
            "corpus_bytes": args.corpus_bytes,
            "downstream_samples": args.downstream_samples,
            "per_domain_downstream_samples": args.per_domain_downstream_samples,
            "llb_dt": args.llb_dt,
            "llb_omega": args.llb_omega,
            "llb_vtilde_max": args.llb_vtilde_max,
            "llb_gamma_h": args.llb_gamma_h,
            "llb_lambda_anc": args.llb_lambda_anc,
            "llb_lambda_par": args.llb_lambda_par,
            "llb_m_e2_raw": args.llb_m_e2_raw,
            "llb_e_cap": args.llb_e_cap,
            "llb_q_max": args.llb_q_max,
            "llb_stem_r0": args.llb_stem_r0,
            "cpu_watts_assumed": args.cpu_watts,
            "schedule": "1-sqrt (5% warmup / 75% plateau / 20% quench to 0.05 eta_max)",
        },
        "arms": arms,
        "per_domain_table": per_domain_table,
        "pareto": pareto,
        "pareto_improved": bool(pareto_improved),
        "adopted": adopted,
        "downstream_regressed": downstream_regressed,
        "bpc_delta_vs_baseline": bpc_delta,
        "latency_ratio_vs_baseline": _lat_ratio,
        "energy_ratio_vs_baseline": _en_ratio,
        "verdict": verdict_tag,
        "collapse": collapse,
        "loop_sweep": {
            "applicable": False,
            "reason": "default model is single-pass (n_loops=1); no looped model was used",
        },
        "gate": {"passed": len(failures) == 0, "failures": failures,
                 "note": "negative same-seed result is reported, not hidden; never pooled"},
    }
    return report


def render_markdown(report: dict) -> str:
    lines = [
        "# WuBu Spin Transformer Section 4 True LLB same-seed pilot",
        "",
        "Source: Spin Transformer paper Section 4 Eqs. (4.1)-(4.4), Proposition 1",
        "(draft notice: conceptual LLM-generated working paper; every paper number is",
        "an unreproduced claim until this local same-seed gate agrees).",
        "",
        "## Config",
        "",
        f"- scale `{report['config']['scale']}`, seed `{report['config']['seed']}`, "
        f"steps `{report['config']['steps']}`, batch `{report['config']['batch']}`, "
        f"workers `{report['config']['workers']}`",
        f"- schedule `{report['config']['schedule']}`",
        f"- LLB: dt `{report['config']['llb_dt']}`, omega `{report['config']['llb_omega']}`, "
        f"vtilde_max `{report['config']['llb_vtilde_max']}`, gamma_h `{report['config']['llb_gamma_h']}`, "
        f"lambda_anc `{report['config']['llb_lambda_anc']}`, lambda_par `{report['config']['llb_lambda_par']}`, "
        f"m_e2_raw `{report['config']['llb_m_e2_raw']}`, e_cap `{report['config']['llb_e_cap']}`, "
        f"q_max `{report['config']['llb_q_max']}`, stem_r0 `{report['config']['llb_stem_r0']}`",
        f"- downstream greedy-byte samples: `{report['config']['downstream_samples']}` "
        f"(per-domain `{report['config']['per_domain_downstream_samples']}`)",
        f"- energy estimate: `{report['config']['cpu_watts_assumed']} W` assumed package power "
        "(no hardware power counter on this box)",
        "",
        "## Per-domain held-out BPC/PPL and verifier accuracy (never pooled)",
        "",
        "| arm | domain | BPC | PPL | verifier acc | 95% CI | samples | delta BPC vs baseline |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["per_domain_table"]:
        bpc = "n/a" if row["bpc"] is None else f"{row['bpc']:.4f}"
        ppl = "n/a" if row["ppl"] is None else f"{row['ppl']:.2f}"
        acc = "n/a" if row["verifier_accuracy"] is None else f"{row['verifier_accuracy']:.4f}"
        ci = ("n/a" if row["verifier_ci95_low"] is None
              else f"[{row['verifier_ci95_low']:.4f}, {row['verifier_ci95_high']:.4f}]")
        d = "n/a" if row["delta_bpc_vs_baseline"] is None else f"{row['delta_bpc_vs_baseline']:+.4f}"
        lines.append(f"| {row['arm']} | {row['domain']} | {bpc} | {ppl} | {acc} | {ci} | "
                     f"{row['verifier_samples']} | {d} |")
    lines += [
        "",
        "## Downstream greedy-byte accuracy (n=" + str(report["config"]["downstream_samples"]) + ")",
        "",
        "| arm | accuracy | hits/samples | 95% Wilson CI |",
        "| --- | --- | --- | --- |",
    ]
    for name, arm in report["arms"].items():
        ds = arm.get("downstream", {})
        acc = "n/a" if ds.get("accuracy") is None else f"{ds['accuracy']:.4f}"
        cistr = ("n/a" if ds.get("ci95_low") is None
                 else f"[{ds['ci95_low']:.4f}, {ds['ci95_high']:.4f}]")
        lines.append(f"| {name} | {acc} | {ds.get('hits', 0)}/{ds.get('samples', 0)} | {cistr} |")
    lines += [
        "",
        "## Efficiency and Pareto position at matched tokens/params/seed",
        "",
        "| arm | params | peak RSS bytes | VRAM | disk bytes | wall s | CPU s | "
        "latency/token s | energy/token J (est) | final BPC | downstream acc | on frontier |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, arm in report["arms"].items():
        ds = arm.get("downstream", {})
        lines.append(
            "| %s | %s | %s | %s | %s | %.3f | %.3f | %.6g | %.6g | %.4f | %s | %s |" % (
                name, arm.get("params"), arm.get("peak_rss_bytes"), arm.get("vram_bytes"),
                arm.get("disk_bytes"), arm.get("train_wall_seconds") or 0.0,
                arm.get("train_cpu_seconds") or 0.0,
                arm.get("latency_per_token_s") or 0.0,
                arm.get("energy_per_token_j_est") or 0.0,
                arm.get("final_val_bpc") or float("nan"),
                "n/a" if ds.get("accuracy") is None else f"{ds['accuracy']:.4f}",
                "yes" if report["pareto"][name]["on_frontier"] else "no"))
    lines += [
        "",
        "## Verdict",
        "",
        f"- same-seed Pareto improvement: `{report['pareto_improved']}`",
        f"- adopted: `{report['adopted']}`",
        f"- downstream regressed: `{report['downstream_regressed']}`",
        f"- verdict tag: `{report.get('verdict')}`",
        f"- overall BPC delta vs baseline: `{report.get('bpc_delta_vs_baseline')}` "
        f"(latency x`{report.get('latency_ratio_vs_baseline')}`, "
        f"energy x`{report.get('energy_ratio_vs_baseline')}`)",
        f"- gate invariants passed: `{report['gate']['passed']}`",
        f"- failures: `{report['gate']['failures'] or 'none'}`",
        "- The LLB arm is opt-in and default off; baseline behavior is unchanged.",
        "- A downstream regression is mixed axes and never adopted.",
        "- Negative same-seed results are kept as negative; per-domain rows are never pooled.",
        f"- Test-time loop sweep: not applicable ({report['loop_sweep']['reason']}).",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--binary", default="./wubu_fast")
    parser.add_argument("--workdir", default="checkpoints/llb_pilot")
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
    parser.add_argument("--downstream-samples", type=int, default=256)
    parser.add_argument("--per-domain-downstream-samples", type=int, default=256)
    parser.add_argument("--llb-dt", type=float, default=1.0)
    parser.add_argument("--llb-omega", type=float, default=1.0)
    parser.add_argument("--llb-vtilde-max", type=float, default=0.40)
    parser.add_argument("--llb-gamma-h", type=float, default=1.0)
    parser.add_argument("--llb-lambda-anc", type=float, default=0.25)
    parser.add_argument("--llb-lambda-par", type=float, default=0.15)
    parser.add_argument("--llb-m-e2-raw", type=float, default=0.0)
    parser.add_argument("--llb-e-cap", type=float, default=4.0)
    parser.add_argument("--llb-q-max", type=float, default=0.90)
    parser.add_argument("--llb-stem-r0", type=float, default=0.75)
    parser.add_argument("--decay-frac", type=float, default=0.20)
    parser.add_argument("--cpu-watts", type=float, default=15.0)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--json-out", default="checkpoints/llb_pilot/report.json")
    parser.add_argument("--markdown-out", default="docs/LLB_PILOT.md")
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
    print("[llb] gate_passed=%s adopted=%s pareto_improved=%s downstream_regressed=%s "
          "baseline_bpc=%.4f llb_bpc=%.4f params=%s tokens=%s" % (
              g["passed"], report["adopted"], report["pareto_improved"],
              report["downstream_regressed"],
              report["arms"]["baseline_llb_off"].get("final_val_bpc") or float("nan"),
              report["arms"]["llb"].get("final_val_bpc") or float("nan"),
              report["arms"]["baseline_llb_off"].get("params"),
              report["arms"]["baseline_llb_off"].get("tokens")))
    if g["failures"]:
        for failure in g["failures"]:
            print("GATE FAILURE: " + failure, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
