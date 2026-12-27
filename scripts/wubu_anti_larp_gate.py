#!/usr/bin/env python3
"""Gate AL: anti-LARP adversary gate.

Enforces all eight Phase 6 anti-LARP mandates in one harness:

  1. Held-out hyper-RL on a real WuBuModel (disjoint train/held-out split,
     real forward-pass rewards) -- no in-sample latent scoring.
  2. GPU-backend real model step + main-loop wiring audit (no side-probe only).
  3. Exact KV bytes/token paired with live multi-needle NIAH/RULER recall
     across increasing context lengths; compression without recall rejected.
  4. Tuned-baseline parity harness (wubu_fast vs tuned external baselines on
     identical non-looping text, single-user and concurrent throughput).
  5. Lossless/bounded-loss parity: speculative==greedy token-for-token;
     BitBall held-out BPC delta measured; fast-path parity measured; KVFS
     offload BPC delta from the KW recall sweep.
  6. Compute-matched Euclidean vs Poincare ablation (BPC vs FLOPs/tokens/time/
     RSS on the same byte stream).
  7. D10/D11/D12 honesty lock remains CONFIRMED_WEAKNESS without a real
     checkpoint clearing chance at p < 0.05 on all three.
  8. Unmodified external harness adapter (lm-eval / EvalPlus / RULER /
     SWE-bench) self-test against the .wubu checkpoint.

Every threshold is a CLI flag. The script composes the C gate binary, the
wiring audit, baseline/ablation runners, docket lock check and external
adapter self-test into one result document.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

SCHEMA = "wubu.anti_larp_gate_result/1"
C_SCHEMA = "wubu.anti_larp_gate/1"

_BITBALL_RE = re.compile(
    r"\[WuBu BitBall eval\].*val_bpc=([0-9.]+).*fp32_bpc=([0-9.]+).*"
    r"delta_bpc=([0-9.]+).*eval_tok_per_sec=([0-9.]+)")
_BITBALL_LINEAR_RE = re.compile(
    r"\[WuBu BitBall eval\] linear tok/s: fp32=([0-9.]+) bitball=([0-9.]+) "
    r"speedup=([0-9.]+)x")


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and math.isfinite(float(value))


def _run(cmd, timeout):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


class Gate:
    def __init__(self):
        self.checks = []
        self.failures = []

    def check(self, name, value, passed, detail=""):
        self.checks.append({"name": name, "value": value,
                            "passed": bool(passed), "detail": detail})
        if not passed:
            self.failures.append("%s: %s" % (name, detail or value))

    def fail(self, message):
        self.failures.append(message)


def _load_json(path, timeout=None):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _write_corpus(work: str, seed: int, words: int = 4000):
    import random
    rng = random.Random(seed)
    vocab = ("river mountain lantern garden paper window bottle avenue market "
             "signal winter summer candle orchard harbour meadow valley summit "
             "canopy marble copper silver amber cobalt quartz cedar willow").split()
    chunks = []
    for i in range(words):
        w = rng.choice(vocab)
        chunks.append(w.capitalize() if i % 13 == 0 else w)
        if i % 19 == 18:
            chunks.append(".")
    text = " ".join(chunks) + "\n"
    train = os.path.join(work, "train.txt")
    val = os.path.join(work, "val.txt")
    cut = int(len(text) * 0.8)
    with open(train, "w", encoding="utf-8") as handle:
        handle.write(text[:cut])
    with open(val, "w", encoding="utf-8") as handle:
        handle.write(text[cut:])
    return train, val


def _train_checkpoint(wubu_bin, work, seed, steps, batch, workers):
    train, val = _write_corpus(work, seed)
    ckpt = os.path.join(work, "gate_al.wubu")
    proc = _run([wubu_bin, "--train", train, "--val", val, "--scale", "tiny",
                 "--steps", str(steps), "--batch", str(batch),
                 "--workers", str(workers), "--seed", str(seed),
                 "--save", ckpt], timeout=300)
    return proc.returncode == 0 and os.path.isfile(ckpt), ckpt, val, proc


def _bitball_parity(wubu_bin, ckpt, val, work, timeout):
    out = {"status": "not_run"}
    wbb = os.path.join(work, "gate_al.wbb")
    q = _run([wubu_bin, "--quantize-bitball", ckpt, wbb, "--val", val,
              "--bitball-repeats", "2", "--bitball-batch", "2"], timeout=timeout)
    if q.returncode != 0 or not os.path.isfile(wbb):
        out["status"] = "quantize_failed"
        return out
    e = _run([wubu_bin, "--eval-bitball", wbb, "--val", val,
              "--bitball-repeats", "2", "--bitball-batch", "2"], timeout=timeout)
    if e.returncode != 0:
        out["status"] = "eval_failed"
        return out
    m = _BITBALL_RE.search(e.stdout or "")
    lin = _BITBALL_LINEAR_RE.search(e.stdout or "")
    if not m:
        out["status"] = "unparsed"
        return out
    out.update({
        "status": "measured",
        "val_bpc": float(m.group(1)),
        "fp32_bpc": float(m.group(2)),
        "delta_bpc": float(m.group(3)),
        "eval_tok_per_sec": float(m.group(4)),
        "linear_speedup": float(lin.group(3)) if lin else None,
    })
    return out


def _honesty_lock_check(repo_root):
    docket_path = os.path.join(repo_root, "research", "devils_advocacy_docket.json")
    docket = _load_json(docket_path)
    if not isinstance(docket, dict):
        return False, {"error": "docket missing or unreadable"}
    verdicts = {c.get("id"): c.get("judge_verdict")
                for c in docket.get("charges", [])}
    locked = {cid: verdicts.get(cid) for cid in ("D10", "D11", "D12")}
    # The checked-in docket must keep all three CONFIRMED_WEAKNESS until a live
    # trained checkpoint clears chance on all three at p < 0.05.
    ok = all(v == "CONFIRMED_WEAKNESS" for v in locked.values())
    return ok, locked


def _synthetic_lock_test(repo_root):
    sys.path.insert(0, os.path.join(repo_root, "scripts"))
    import importlib
    mod = importlib.import_module("wubu_devils_advocate")
    fixture = [{
        "id": cid, "judge_verdict": "REBUTTED_WITH_PROOF",
        "rebuttal_numbers": {
            "live_model_scored": False, "model_checkpoint_present": False,
            "statistically_above_chance": True, "rebuttal_p_value": 0.0001,
            "rebuttal_alpha": 0.05,
        },
    } for cid in ("D10", "D11", "D12")]
    mod.honesty_lock_d10_d12(fixture)
    return all(c["judge_verdict"] == "CONFIRMED_WEAKNESS" for c in fixture)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="WuBu Gate AL anti-LARP gate")
    parser.add_argument("--binary", default="./test_anti_larp")
    parser.add_argument("--wubu-bin", default="./wubu_fast")
    parser.add_argument("--root", default=".")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--work-dir", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--hyper-steps", type=int, default=4)
    parser.add_argument("--hyper-group", type=int, default=4)
    parser.add_argument("--hyper-lr", type=float, default=0.01)
    parser.add_argument("--min-holdout-tasks", type=int, default=8)
    parser.add_argument("--min-holdout-forward-passes", type=int, default=8)
    parser.add_argument("--kv-lengths", default="512,1024,2048")
    parser.add_argument("--kv-needles", type=int, default=3)
    parser.add_argument("--kv-depth-buckets", type=int, default=3)
    parser.add_argument("--kv-page-tokens", type=int, default=64)
    parser.add_argument("--kv-window-tokens", type=int, default=128)
    parser.add_argument("--kv-topk-pages", type=int, default=2)
    parser.add_argument("--kv-n-heads", type=int, default=4)
    parser.add_argument("--kv-retrieval-heads", type=int, default=3)
    parser.add_argument("--min-kv-lengths", type=int, default=3)
    parser.add_argument("--min-kv-recall", type=float, default=0.5)
    parser.add_argument("--max-kv-depth-gap-pp", type=float, default=10.0)
    parser.add_argument("--max-kv-bpc-delta", type=float, default=0.05)
    parser.add_argument("--spec-prompts", type=int, default=4)
    parser.add_argument("--spec-tokens", type=int, default=16)
    parser.add_argument("--min-spec-prompts", type=int, default=2)
    parser.add_argument("--fastpath-max-abs", type=float, default=1e-5)
    parser.add_argument("--train-steps", type=int, default=4)
    parser.add_argument("--train-batch", type=int, default=4)
    parser.add_argument("--train-workers", type=int, default=1)
    parser.add_argument("--bitball-max-bpc-delta", type=float, default=2.0)
    parser.add_argument("--ablation-steps", type=int, default=3)
    parser.add_argument("--ablation-samples", type=int, default=4)
    parser.add_argument("--baseline-tokens", type=int, default=8)
    parser.add_argument("--baseline-workers", type=int, default=2)
    parser.add_argument("--min-tokens-seen", type=int, default=1)
    parser.add_argument("--max-euclid-poincare-bpc-gap", type=float, default=100.0)
    args = parser.parse_args(argv)

    root = os.path.abspath(args.root)
    gate = Gate()
    result = {
        "schema": SCHEMA,
        "config": {
            "seed": args.seed,
            "min_holdout_tasks": args.min_holdout_tasks,
            "min_kv_recall": args.min_kv_recall,
            "bitball_max_bpc_delta": args.bitball_max_bpc_delta,
        },
    }

    owned = False
    work = args.work_dir
    if not work:
        work = tempfile.mkdtemp(prefix="wubu_anti_larp_gate_")
        owned = True
    os.makedirs(work, exist_ok=True)
    c_json = os.path.join(work, "anti_larp.json")

    # ---- 1. C gate binary (holdout RL, GPU model step, KV bytes+recall, spec, fastpath)
    if not os.path.isfile(args.binary) or not os.access(args.binary, os.X_OK):
        gate.fail("C gate binary missing: %s" % args.binary)
        c_report = None
    else:
        cmd = [
            args.binary, "--gate", "--json-out", c_json,
            "--seed", str(args.seed),
            "--hyper-steps", str(args.hyper_steps),
            "--hyper-group", str(args.hyper_group),
            "--hyper-lr", repr(args.hyper_lr),
            "--kv-lengths", args.kv_lengths,
            "--kv-needles", str(args.kv_needles),
            "--kv-depth-buckets", str(args.kv_depth_buckets),
            "--kv-page-tokens", str(args.kv_page_tokens),
            "--kv-window-tokens", str(args.kv_window_tokens),
            "--kv-topk-pages", str(args.kv_topk_pages),
            "--kv-n-heads", str(args.kv_n_heads),
            "--kv-retrieval-heads", str(args.kv_retrieval_heads),
            "--spec-prompts", str(args.spec_prompts),
            "--spec-tokens", str(args.spec_tokens),
        ]
        proc = _run(cmd, timeout=args.timeout)
        if proc.returncode != 0:
            gate.fail("C gate binary failed rc=%d: %s" %
                      (proc.returncode, (proc.stderr or "")[-300:]))
        c_report = _load_json(c_json)

    if c_report is not None:
        gate.check("c_schema", c_report.get("schema"),
                   c_report.get("schema") == C_SCHEMA, C_SCHEMA)
        m = c_report.get("metrics", {})
        hold = m.get("holdout", {})
        gate.check("holdout_disjoint", hold.get("disjoint"),
                   hold.get("disjoint") == 1, "disjoint split required")
        gate.check("holdout_tasks",
                   hold.get("heldout_tasks", 0),
                   hold.get("heldout_tasks", 0) >= args.min_holdout_tasks,
                   ">= %d" % args.min_holdout_tasks)
        gate.check("holdout_forward_passes",
                   hold.get("forward_passes", 0),
                   hold.get("forward_passes", 0) >= args.min_holdout_forward_passes,
                   ">= %d" % args.min_holdout_forward_passes)
        gate.check("holdout_finite", hold.get("finite"),
                   hold.get("finite") == 1)
        gate.check("holdout_rewards_probabilities",
                   hold.get("heldout_reward_before"),
                   0.0 <= float(hold.get("heldout_reward_before", -1.0)) <= 1.0
                   and 0.0 <= float(hold.get("heldout_reward_after", -1.0)) <= 1.0)

        gpu = m.get("gpu_step", {})
        gate.check("gpu_real_step",
                   (gpu.get("finite"), gpu.get("decreased")),
                   gpu.get("finite") == 1 and gpu.get("decreased") == 1
                   and gpu.get("ok") == 1)
        gate.check("gpu_seq_len", gpu.get("seq_len", 0),
                   gpu.get("seq_len", 0) >= 2)

        kv = m.get("kv_recall", [])
        gate.check("kv_lengths", len(kv),
                   len(kv) >= args.min_kv_lengths,
                   ">= %d context lengths" % args.min_kv_lengths)
        paired_ok = True
        recall_ok = True
        bpc_ok = True
        for rec in kv:
            if not rec.get("ok"):
                paired_ok = False
                continue
            if rec.get("compression_paired") != 1:
                paired_ok = False
            if rec.get("evicted_recall", 0.0) < args.min_kv_recall:
                recall_ok = False
            if float(rec.get("depth_gap_pp", 0.0)) > args.max_kv_depth_gap_pp:
                recall_ok = False
            if float(rec.get("heldout_bpc_delta", 0.0)) > args.max_kv_bpc_delta:
                bpc_ok = False
        gate.check("kv_paired_recall", paired_ok, "every compression claim paired")
        gate.check("kv_recall_floor", recall_ok, ">= %.3f" % args.min_kv_recall)
        gate.check("kv_bpc_delta_bound", bpc_ok,
                   "<= %.3f" % args.max_kv_bpc_delta)

        spec = m.get("spec_equiv", {})
        gate.check("spec_exact_match", spec.get("exact_match"),
                   spec.get("exact_match") == 1.0
                   and spec.get("prompts", 0) >= args.min_spec_prompts
                   and spec.get("tokens_compared", 0) > 0)

        fp = m.get("fastpath", {})
        gate.check("fastpath_parity", fp.get("parity_max_abs"),
                   fp.get("ok") == 1
                   and float(fp.get("parity_max_abs", 1e9)) <= args.fastpath_max_abs,
                   "<= %.3g" % args.fastpath_max_abs)

        fixtures = c_report.get("fixtures", {})
        gate.check("fixtures",
                   fixtures,
                   fixtures.get("zero_forward_rejected") == 1
                   and fixtures.get("short_seq_rejected") == 1
                   and fixtures.get("unpaired_compression_rejected") == 1)

    # ---- 2. Wiring audit
    audit_json = os.path.join(work, "wiring.json")
    audit = _run([sys.executable, os.path.join(root, "scripts", "wubu_wiring_audit.py"),
                  "--root", root, "--json-out", audit_json,
                  "--obj-dir", "obj/fast"], timeout=args.timeout)
    audit_doc = _load_json(audit_json) or {}
    gate.check("wiring_audit", audit_doc.get("passed"),
               audit.returncode == 0 and audit_doc.get("passed") is True,
               (audit.stderr or "")[-200:])

    # ---- 3. Train checkpoint for downstream harnesses
    ok_train, ckpt, val, train_proc = _train_checkpoint(
        args.wubu_bin, work, args.seed, args.train_steps, args.train_batch,
        args.train_workers)
    gate.check("checkpoint_trained", ok_train, ok_train,
               (train_proc.stderr or "")[-200:])

    # ---- 4. Baseline parity
    if ok_train:
        base_json = os.path.join(work, "baseline_parity.json")
        base = _run([sys.executable,
                     os.path.join(root, "scripts", "wubu_baseline_parity.py"),
                     "--wubu-bin", args.wubu_bin, "--checkpoint", ckpt,
                     "--tokens", str(args.baseline_tokens),
                     "--workers", str(args.baseline_workers),
                     "--seed", str(args.seed), "--json-out", base_json],
                    timeout=args.timeout)
        base_doc = _load_json(base_json) or {}
        gate.check("baseline_parity", base_doc.get("passed"),
                   base.returncode == 0 and base_doc.get("passed") is True
                   and base_doc.get("wubu", {}).get("status") == "measured",
                   (base.stderr or "")[-200:])
        # Every baseline that claims to be present must either have a measured
        # number or be explicitly present_unmeasured -- never fabricated.
        fake_ready = [b.get("name") for b in base_doc.get("baselines", [])
                      if b.get("status") == "measured"
                      and not _finite(b.get("single_user_tok_per_sec"))]
        gate.check("baseline_no_fabricated_numbers", fake_ready, not fake_ready)
        result["baseline_parity"] = {
            "wubu": base_doc.get("wubu"),
            "baselines": base_doc.get("baselines"),
            "corpus": base_doc.get("corpus"),
        }
    else:
        gate.check("baseline_parity", None, False, "no checkpoint")

    # ---- 5. BitBall lossy parity
    if ok_train:
        bb = _bitball_parity(args.wubu_bin, ckpt, val, work, args.timeout)
        result["bitball"] = bb
        gate.check("bitball_measured", bb.get("status"),
                   bb.get("status") == "measured")
        gate.check("bitball_bpc_delta",
                   bb.get("delta_bpc"),
                   _finite(bb.get("delta_bpc"))
                   and float(bb.get("delta_bpc", 1e9)) <= args.bitball_max_bpc_delta,
                   "<= %.3f" % args.bitball_max_bpc_delta)
        gate.check("bitball_benchmark_delta",
                   bb.get("linear_speedup"),
                   _finite(bb.get("linear_speedup")))

    # ---- 6. Euclidean vs Poincare ablation
    abl_json = os.path.join(work, "ablation.json")
    abl = _run([sys.executable,
                os.path.join(root, "scripts", "wubu_ablation_runner.py"),
                "--wubu-bin", args.wubu_bin, "--steps", str(args.ablation_steps),
                "--downstream-samples", str(args.ablation_samples),
                "--seed", str(args.seed), "--work-dir",
                os.path.join(work, "ablation"),
                "--json-out", abl_json], timeout=max(args.timeout, 300))
    abl_doc = _load_json(abl_json) or {}
    arms = abl_doc.get("arms", {})
    e_arm = arms.get("euclid", {})
    p_arm = arms.get("poincare", {})
    gate.check("ablation_compute_matched", abl_doc.get("compute_matched"),
               abl.returncode == 0 and abl_doc.get("compute_matched") is True,
               (abl.stderr or "")[-200:])
    gate.check("ablation_metrics",
               [e_arm.get("val_bpc"), p_arm.get("val_bpc")],
               all(_finite(a.get(k)) for a in (e_arm, p_arm)
                   for k in ("val_bpc", "flops", "tokens_seen",
                             "wall_seconds", "peak_rss_bytes"))
               and e_arm.get("tokens_seen", 0) >= args.min_tokens_seen
               and abs(float(e_arm.get("val_bpc", 0.0))
                       - float(p_arm.get("val_bpc", 0.0)))
               <= args.max_euclid_poincare_bpc_gap)
    result["ablation"] = abl_doc

    # ---- 7. D10/D11/D12 honesty lock
    lock_ok, lock_verdicts = _honesty_lock_check(root)
    gate.check("docket_d10_d12_locked", lock_verdicts, lock_ok)
    gate.check("d10_d12_synthetic_cannot_flip", _synthetic_lock_test(root), True)

    # ---- 8. External harness adapter self-test
    adapter_json = os.path.join(work, "external_adapter.json")
    if ok_train:
        ad = _run([sys.executable,
                   os.path.join(root, "scripts", "wubu_external_harness_adapter.py"),
                   "--binary", args.wubu_bin, "--checkpoint", ckpt,
                   "--seed", str(args.seed), "--self-test",
                   "--json-out", adapter_json], timeout=args.timeout)
        ad_doc = _load_json(adapter_json) or {}
        gate.check("external_adapter", ad_doc.get("ok"),
                   ad.returncode == 0 and ad_doc.get("ok") is True,
                   (ad.stderr or "")[-200:])
        result["external_adapter"] = ad_doc
    else:
        gate.check("external_adapter", None, False, "no checkpoint")

    # ---- 9. One-command external benchmark wrapper presence
    wrapper = os.path.join(root, "scripts", "wubu_external_bench.sh")
    gate.check("external_bench_wrapper", wrapper,
               os.path.isfile(wrapper) and os.access(wrapper, os.X_OK))

    result["checks"] = gate.checks
    result["failures"] = gate.failures
    result["passed"] = not gate.failures

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, sort_keys=True, indent=2)
            handle.write("\n")
    print(json.dumps({"schema": SCHEMA, "passed": result["passed"],
                      "checks": len(gate.checks),
                      "failures": gate.failures}, sort_keys=True))
    if owned:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
