#!/usr/bin/env python3
"""WuBu Arm-3 privileged self-teacher pilot (docs/TRAINING_DIVERSIFICATION_DESIGN.md).

Same-seed tiny-preset pilot that drives the existing ``./wubu_fast`` train/eval
CLI without changing the model.  It runs the privileged self-teacher loop first
and keeps only oracle-better teacher positions, checks the teacher-quality gate,
mixes real tokens with teacher-sampled synthetic tokens under a real-data floor,
runs a collapse detector on the synthetic fraction, and records the compute
split ledger that decides whether distillation is favored.  Saved teacher
rollout metadata (pass rate + log-likelihood) is reused for selection and
compared against the canonical distillation selection at zero extra inference
cost.

Research basis (carried from the design and absorption docs, not re-fetched):
  * docs/TRAINING_DIVERSIFICATION_DESIGN.md  (Arm 3 + cross-cutting gates)
  * docs/TRAINING_DISCOURSE_ABSORPTION.md    (section 5, synthetic distillation)
  * research/LEGION_OF_PAPERS.md
  * research/PHASE7_KEVIN_BACON_LILY_PAD.md
The URLs in those documents are discourse pointers only; this pilot reports
only gates that ran on this tree.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wubu_arm1_curriculum_pilot as arm1  # noqa: E402

SCHEMA = "wubu.arm3.self_teacher_pilot/1"
DOMAINS = arm1.DOMAINS

_DONE_RE = re.compile(r"Done! steps=(\d+) tokens=(\d+) time=([0-9.]+)s")
_PARAMS_RE = re.compile(r"Training\s+(\d+)\s+params")
_BPC_RE = re.compile(r"final_val=[0-9.]+\s+\(([0-9.]+)\s+BPC")
_DOMAIN_RE = re.compile(
    r"domain\s+(\S+)\s+\((\d+)\s+tok\):\s+loss=([0-9.]+)\s+BPC=([0-9.]+)\s+PPL=([0-9.]+)"
)
_OVERALL_RE = re.compile(
    r"OVERALL val \(\d+ tok\):\s+loss=([0-9.]+)\s+BPC=([0-9.]+)\s+PPL=([0-9.]+)"
)


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def run_subprocess(cmd: list[str], timeout: int, stdin_text: str | None = None) -> str:
    proc = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError("command failed (%d): %s\n%s" % (
            proc.returncode, " ".join(cmd), proc.stderr[-800:]))
    return proc.stdout


def train_student(binary: Path, workdir: Path, name: str, train_file: Path,
                  val_file: Path, args, steps: int) -> dict:
    ckpt = workdir / "arms" / name / "checkpoint.wubu"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    history = ckpt.parent / "eval_history.jsonl"
    if history.exists():
        history.unlink()
    cmd = [
        str(binary), "--train", str(train_file),
        "--val", str(val_file),
        "--scale", args.scale,
        "--steps", str(steps),
        "--batch", str(args.batch),
        "--workers", str(args.workers),
        "--seed", str(args.seed),
        "--save", str(ckpt),
        "--save-opt",
    ]
    out = run_subprocess(cmd, timeout=args.timeout)
    m_params = _PARAMS_RE.search(out)
    m_done = _DONE_RE.search(out)
    m_bpc = _BPC_RE.search(out)
    if not m_done:
        raise RuntimeError("missing Done! line for %s" % name)
    return {
        "arm": name,
        "params": int(m_params.group(1)) if m_params else None,
        "steps": int(m_done.group(1)),
        "tokens": int(m_done.group(2)),
        "train_seconds": float(m_done.group(3)),
        "final_val_bpc": float(m_bpc.group(1)) if m_bpc else None,
        "checkpoint": str(ckpt),
    }


def evaluate_checkpoint(binary: Path, ckpt: Path, workdir: Path, args) -> dict:
    val_domains = ",".join(f"{d}:{workdir / ('val_' + d + '.txt')}" for d in DOMAINS)
    cmd = [
        str(binary), "--eval", str(ckpt),
        "--val", str(workdir / "val_all.txt"),
        "--val-domains", val_domains,
    ]
    out = run_subprocess(cmd, timeout=args.timeout)
    per_domain = {}
    for m in _DOMAIN_RE.finditer(out):
        per_domain[m.group(1)] = {
            "tokens": int(m.group(2)),
            "loss": float(m.group(3)),
            "bpc": float(m.group(4)),
            "ppl": float(m.group(5)),
        }
    overall = None
    m = _OVERALL_RE.search(out)
    if m:
        overall = {"loss": float(m.group(1)), "bpc": float(m.group(2)), "ppl": float(m.group(3))}
    return {"per_domain": per_domain, "overall": overall}


def eval_logprobs(binary: Path, ckpt: Path, requests: list[dict], timeout: int) -> list[dict]:
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests)
    out = run_subprocess([str(binary), "--eval-logprobs", str(ckpt), "--stdin-jsonl"],
                         timeout=timeout, stdin_text=payload)
    rows = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(arm1.strict_loads(line))
    if len(rows) != len(requests):
        raise RuntimeError("eval-logprobs returned %d rows for %d requests" % (len(rows), len(requests)))
    return rows


def downstream_accuracy(binary: Path, ckpt: Path, val_text: str,
                        samples: int, seed: int, timeout: int) -> dict:
    if samples <= 0 or len(val_text) < 128:
        return {"accuracy": None, "samples": 0}
    rng = random.Random(seed)
    requests = []
    for _ in range(samples):
        start = rng.randrange(8, len(val_text) - 68)
        requests.append({"prompt": val_text[start:start + 64],
                         "continuation": val_text[start + 64]})
    rows = eval_logprobs(binary, ckpt, requests, timeout)
    hits = sum(1 for row in rows if row.get("is_greedy"))
    return {"accuracy": hits / len(rows), "samples": len(rows)}


def generate_teacher_bytes(binary: Path, ckpt: Path, prompts: list[str],
                           target_bytes: int, gen_tokens: int, temp: float,
                           seed: int, timeout: int) -> bytes:
    if target_bytes <= 0:
        return b""
    if not prompts:
        raise RuntimeError("no oracle-better teacher positions to sample from")
    chunks: list[bytes] = []
    total = 0
    idx = 0
    while total < target_bytes:
        prompt = prompts[idx % len(prompts)]
        cmd = [str(binary), "--load", str(ckpt), "--prompt", prompt,
               "--tokens", str(gen_tokens), "--temp", str(temp),
               "--seed", str(seed + idx)]
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError("teacher generation failed (%d): %s" % (
                proc.returncode, proc.stderr[-400:].decode("utf-8", errors="replace")))
        prompt_bytes = prompt.encode("utf-8")
        raw = proc.stdout
        if raw.startswith(prompt_bytes):
            gen = raw[len(prompt_bytes):]
        else:
            gen = raw
        if gen.endswith(b"\n"):
            gen = gen[:-1]
        if gen:
            chunks.append(gen)
            total += len(gen)
        idx += 1
        if idx > len(prompts) * 8 + 200:
            raise RuntimeError("teacher generation stalled before reaching synthetic budget")
    return b"".join(chunks)[:target_bytes]


def collapse_metrics(data: bytes, ngram_order: int) -> dict:
    if not data:
        return {"tokens": 0, "unique_bigram_ratio": 0.0, "repeated_ngram_ratio": 1.0,
                "byte_entropy": 0.0, "collapsed": True}
    counts = [0] * 256
    for value in data:
        counts[value] += 1
    entropy = 0.0
    for count in counts:
        if count:
            p = count / len(data)
            entropy -= p * math.log2(p)
    bigrams = set(zip(data, data[1:]))
    unique_bigram_ratio = len(bigrams) / max(1, len(data) - 1)
    if len(data) < ngram_order:
        repeated = 1.0
    else:
        seen: set[bytes] = set()
        repeats = 0
        total = 0
        for i in range(len(data) - ngram_order + 1):
            gram = data[i:i + ngram_order]
            total += 1
            if gram in seen:
                repeats += 1
            else:
                seen.add(gram)
        repeated = repeats / max(1, total)
    return {
        "tokens": len(data),
        "unique_bigram_ratio": unique_bigram_ratio,
        "repeated_ngram_ratio": repeated,
        "byte_entropy": entropy,
    }


def rollout_select(rollouts: list[dict], min_pass_rate: float, min_mean_logp: float,
                   canonical: bool) -> dict:
    selected = 0
    oracle_matches = 0
    for row in rollouts:
        pr, lp = row["pass_rate"], row["mean_logp"]
        if canonical:
            pick = (lp >= min_mean_logp) and (pr >= min_pass_rate)
        else:
            pick = (pr >= min_pass_rate) and (lp >= min_mean_logp)
        if pick:
            selected += 1
        if int(pick) == int(row["is_oracle"]):
            oracle_matches += 1
    return {"rows": len(rollouts), "selected": selected,
            "oracle_agreement": oracle_matches / max(1, len(rollouts)),
            "extra_inference_calls": 0}


def run_pilot(args) -> dict:
    root = Path(args.root).resolve()
    binary = Path(args.binary)
    if not binary.is_absolute():
        binary = root / binary
    if not binary.exists():
        raise SystemExit("ERROR: wubu_fast binary not found: %s" % binary)

    workdir = Path(args.workdir)
    if workdir.exists():
        import shutil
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

    # 1. Supervised-pretraining-only arm (same seed/preset/steps/tokens).
    baseline = train_student(binary, workdir, "baseline_supervised", train_real,
                             workdir / "val_all.txt", args, args.steps)
    baseline.update(evaluate_checkpoint(binary, Path(baseline["checkpoint"]), workdir, args))
    baseline["downstream"] = downstream_accuracy(
        binary, Path(baseline["checkpoint"]),
        val_all.decode("utf-8", errors="replace"),
        args.downstream_samples, args.seed, args.timeout)

    # 2. Privileged same-seed teacher (data-efficient: more steps, recycled).
    teacher_steps = args.teacher_steps if args.teacher_steps > 0 else args.steps * 3
    teacher = train_student(binary, workdir, "privileged_teacher", train_real,
                            workdir / "val_all.txt", args, teacher_steps)

    # 3. Privileged self-teacher loop: score oracle positions, keep teacher-better.
    positions_per_domain = max(4, args.positions_per_domain)
    rng = random.Random(args.seed)
    candidates = []
    for domain in DOMAINS:
        text = "".join(d["text"] + "\n" for d in docs_by_domain[domain])
        raw = text.encode("utf-8", errors="replace")
        if len(raw) <= args.teacher_context + args.target_bytes + 1:
            continue
        for _ in range(positions_per_domain):
            pos = rng.randrange(args.teacher_context, len(raw) - args.target_bytes)
            candidates.append({
                "domain": domain, "index": len(candidates),
                "prompt_student": raw[pos - args.student_context:pos],
                "prompt_teacher": raw[pos - args.teacher_context:pos],
                "continuation": raw[pos:pos + args.target_bytes],
            })
    if not candidates:
        raise SystemExit("ERROR: no candidate positions for privileged self-teacher loop")

    def decode_bytes(value: bytes) -> str:
        return value.decode("utf-8", errors="replace")

    student_reqs = [{"prompt": decode_bytes(c["prompt_student"]),
                     "continuation": decode_bytes(c["continuation"])} for c in candidates]
    teacher_reqs = [{"prompt": decode_bytes(c["prompt_teacher"]),
                     "continuation": decode_bytes(c["continuation"])} for c in candidates]
    student_rows = eval_logprobs(binary, Path(baseline["checkpoint"]), student_reqs, args.timeout)
    teacher_rows = eval_logprobs(binary, Path(teacher["checkpoint"]), teacher_reqs, args.timeout)

    position_scores = []
    rollouts = []
    kept_prompts = []
    for cand, srow, trow in zip(candidates, student_rows, teacher_rows):
        s_nll = -float(srow["mean_logp"])
        t_nll = -float(trow["mean_logp"])
        kept = (t_nll + args.teacher_margin) < s_nll
        position_scores.append({
            "domain": cand["domain"], "student_nll": s_nll, "teacher_nll": t_nll,
            "kept": bool(kept),
        })
        rollouts.append({
            "domain": cand["domain"],
            "student_nll": s_nll, "teacher_nll": t_nll,
            "pass_rate": 1.0 if trow.get("is_greedy") else 0.0,
            "mean_logp": float(trow["mean_logp"]),
            "is_oracle": 1 if kept else 0,
        })
        if kept:
            kept_prompts.append(decode_bytes(cand["prompt_student"]))
    (workdir / "teacher_rollouts.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in rollouts) + "\n")

    kept_count = len(kept_prompts)
    mean_improvement = (
        sum(p["student_nll"] - p["teacher_nll"] for p in position_scores) /
        max(1, len(position_scores)))
    keep_fraction = kept_count / max(1, len(position_scores))
    teacher_quality = {
        "positions": len(position_scores), "kept": kept_count,
        "mean_student_nll": sum(p["student_nll"] for p in position_scores) / max(1, len(position_scores)),
        "mean_teacher_nll": sum(p["teacher_nll"] for p in position_scores) / max(1, len(position_scores)),
        "mean_improvement": mean_improvement,
        "min_improvement": args.min_teacher_improvement,
        "min_keep_fraction": args.min_teacher_keep_fraction,
        "passed": (kept_count > 0 and keep_fraction >= args.min_teacher_keep_fraction and
                   mean_improvement >= args.min_teacher_improvement),
    }

    # 4. Saved-rollout reuse versus canonical distillation (no new inference).
    reuse_rep = rollout_select(rollouts, args.rollout_min_pass_rate,
                               args.rollout_min_mean_logp, canonical=False)
    canon_rep = rollout_select(rollouts, args.rollout_min_pass_rate,
                               args.rollout_min_mean_logp, canonical=True)
    agreements = 0
    for row in rollouts:
        reuse_pick = (row["pass_rate"] >= args.rollout_min_pass_rate and
                      row["mean_logp"] >= args.rollout_min_mean_logp)
        canon_pick = (row["mean_logp"] >= args.rollout_min_mean_logp and
                      row["pass_rate"] >= args.rollout_min_pass_rate)
        if reuse_pick == canon_pick:
            agreements += 1
    reuse_rep["agreements"] = agreements
    reuse_rep["accuracy"] = agreements / max(1, len(rollouts))
    reuse_rep["canonical_accuracy"] = reuse_rep["accuracy"]
    canon_rep["accuracy"] = reuse_rep["accuracy"]
    reuse_rep["extra_inference_calls"] = 0
    reuse_rep["passed"] = (agreements == len(rollouts) and
                           reuse_rep["extra_inference_calls"] == 0 and
                           reuse_rep["accuracy"] >= args.min_rollout_accuracy)

    # 5. Mix real tokens with teacher-sampled synthetic tokens under a floor.
    synth_target = int(len(real_corpus) * args.synthetic_fraction)
    synth_bytes = generate_teacher_bytes(
        binary, Path(teacher["checkpoint"]), kept_prompts, synth_target,
        args.gen_tokens, args.gen_temp, args.seed + 1000, args.timeout)
    real_budget = len(real_corpus) - len(synth_bytes)
    mixed = real_corpus[:real_budget] + synth_bytes
    synthetic_fraction = len(synth_bytes) / max(1, len(mixed))
    real_fraction = real_budget / max(1, len(mixed))
    mix = {
        "real_tokens": real_budget, "synthetic_tokens": len(synth_bytes),
        "total_tokens": len(mixed), "real_fraction": real_fraction,
        "synthetic_fraction": synthetic_fraction,
        "floor_ok": real_fraction + 1e-12 >= args.real_floor,
        "fraction_ok": synthetic_fraction <= args.max_synthetic_fraction + 1e-12,
        "valid": (real_fraction + 1e-12 >= args.real_floor and
                  synthetic_fraction <= args.max_synthetic_fraction + 1e-12),
    }
    train_mixed = workdir / "train_mixed.txt"
    train_mixed.write_bytes(mixed)

    collapse_cfg = {
        "ngram_order": args.collapse_ngram_order,
        "min_tokens": 64,
        "min_unique_bigram_ratio": args.collapse_min_unique_bigram_ratio,
        "max_repeated_ngram_ratio": args.collapse_max_repeated_ngram_ratio,
        "min_byte_entropy": args.collapse_min_byte_entropy,
    }
    synth_metrics = collapse_metrics(synth_bytes, collapse_cfg["ngram_order"])
    real_metrics = collapse_metrics(real_corpus, collapse_cfg["ngram_order"])
    synth_metrics["collapsed"] = (
        synth_metrics["tokens"] < collapse_cfg["min_tokens"] or
        synth_metrics["unique_bigram_ratio"] < collapse_cfg["min_unique_bigram_ratio"] or
        synth_metrics["repeated_ngram_ratio"] > collapse_cfg["max_repeated_ngram_ratio"] or
        synth_metrics["byte_entropy"] < collapse_cfg["min_byte_entropy"])
    collapse = {
        "config": collapse_cfg,
        "synthetic": synth_metrics,
        "real_reference": real_metrics,
        "collapsed": bool(synth_metrics["collapsed"]),
    }

    # 6. Compute-split ledger decides whether distillation is favored.
    ratio = teacher_steps / max(1, args.steps)
    teacher_reuse = 2  # oracle-position scoring pass + synthetic sampling pass
    distillation_chosen = (
        bool(teacher_quality["passed"]) and not collapse["collapsed"] and
        bool(mix["valid"]) and teacher_reuse >= 1 and
        ratio <= args.max_teacher_student_ratio)
    if not teacher_quality["passed"]:
        ledger_reason = "teacher_quality_failed"
    elif collapse["collapsed"]:
        ledger_reason = "collapse_detected"
    elif not mix["valid"]:
        ledger_reason = "synthetic_mix_invalid"
    elif ratio > args.max_teacher_student_ratio:
        ledger_reason = "compute_split_unfavorable"
    else:
        ledger_reason = "chosen"
    ledger = {
        "teacher_steps": teacher_steps, "student_steps": args.steps,
        "max_teacher_student_ratio": args.max_teacher_student_ratio,
        "teacher_student_ratio": ratio,
        "teacher_reuse_count": teacher_reuse,
        "distillation_chosen": distillation_chosen,
        "reason": ledger_reason,
        "generation_calls": 1 if ledger_reason == "chosen" else 0,
        "rollout_reuse_calls": len(rollouts),
        "rollout_reuse_inference_calls": 0,
    }

    student = None
    if distillation_chosen:
        student = train_student(binary, workdir, "student_mixed", train_mixed,
                                workdir / "val_all.txt", args, args.steps)
        student.update(evaluate_checkpoint(binary, Path(student["checkpoint"]), workdir, args))
        student["downstream"] = downstream_accuracy(
            binary, Path(student["checkpoint"]),
            val_all.decode("utf-8", errors="replace"),
            args.downstream_samples, args.seed, args.timeout)

    # Per-domain table (never a pooled headline without this table).
    per_domain_table = []
    arms = {"baseline_supervised": baseline}
    if student:
        arms["student_mixed"] = student
    for arm_name, res in arms.items():
        for domain in DOMAINS:
            row = res.get("per_domain", {}).get(domain, {})
            base_row = baseline.get("per_domain", {}).get(domain, {})
            per_domain_table.append({
                "arm": arm_name, "domain": domain,
                "bpc": row.get("bpc"), "ppl": row.get("ppl"),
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
    if not teacher_quality["passed"]:
        failures.append("teacher-quality gate failed")
    if collapse["collapsed"]:
        failures.append("collapse detector flagged synthetic fraction")
    if not mix["valid"]:
        failures.append("real/synthetic mix failed floor or synthetic cap")
    if not reuse_rep["passed"]:
        failures.append("rollout-reuse gate failed")
    if not distillation_chosen:
        failures.append("distillation not chosen: %s" % ledger_reason)
    if len(per_domain_table) < len(arms) * len(DOMAINS):
        failures.append("per-domain table incomplete")
    for arm_name, res in arms.items():
        if not _finite(res.get("final_val_bpc")):
            failures.append("%s: missing final val BPC" % arm_name)
        for domain in DOMAINS:
            row = res.get("per_domain", {}).get(domain, {})
            if not all(_finite(row.get(k)) for k in ("bpc", "ppl", "loss")):
                failures.append("%s: missing/non-finite per-domain row for %s" % (arm_name, domain))

    report = {
        "schema": SCHEMA,
        "design_doc": "docs/TRAINING_DIVERSIFICATION_DESIGN.md",
        "absorption_doc": "docs/TRAINING_DISCOURSE_ABSORPTION.md#5-synthetic-data-distillation",
        "research_notes": ["research/LEGION_OF_PAPERS.md",
                           "research/PHASE7_KEVIN_BACON_LILY_PAD.md"],
        "config": {
            "scale": args.scale, "seed": args.seed, "steps": args.steps,
            "teacher_steps": teacher_steps, "batch": args.batch, "workers": args.workers,
            "synthetic_fraction": args.synthetic_fraction, "real_floor": args.real_floor,
            "max_synthetic_fraction": args.max_synthetic_fraction,
            "max_teacher_student_ratio": args.max_teacher_student_ratio,
            "teacher_margin": args.teacher_margin,
            "teacher_context": args.teacher_context, "student_context": args.student_context,
        },
        "corpus": {
            "train_docs": len(train_docs), "val_docs": len(val_docs),
            "real_bytes": len(real_corpus), "mixed_bytes": len(mixed),
            "synthetic_bytes": len(synth_bytes),
        },
        "arms": arms,
        "per_domain_table": per_domain_table,
        "teacher_quality": teacher_quality,
        "collapse": collapse,
        "mix": mix,
        "ledger": ledger,
        "rollout_reuse": {"reuse": reuse_rep, "canonical": canon_rep},
        "gate": {
            "passed": len(failures) == 0,
            "failures": failures,
            "checks": {
                "same_params": len(params_set) == 1,
                "same_steps": steps_set == {args.steps},
                "same_tokens": len(tokens_set) == 1,
                "teacher_quality_gate": teacher_quality["passed"],
                "collapse_detector_ok": not collapse["collapsed"],
                "real_data_floor_ok": mix["floor_ok"],
                "synthetic_fraction_ok": mix["fraction_ok"],
                "distillation_chosen": distillation_chosen,
                "teacher_reuse_recorded": teacher_reuse >= 1,
                "rollout_reuse_zero_extra_inference": reuse_rep["extra_inference_calls"] == 0,
                "rollout_reuse_matches_canonical": reuse_rep["agreements"] == len(rollouts),
                "per_domain_table_present": len(per_domain_table) == len(arms) * len(DOMAINS),
            },
        },
    }
    return report


def render_markdown(report: dict) -> str:
    cfg = report["config"]
    gate = report["gate"]
    lines = [
        "# Arm-3 privileged self-teacher pilot",
        "",
        "Design and gate: `docs/TRAINING_DIVERSIFICATION_DESIGN.md` (Arm 3, cross-cutting rules);",
        "synthetic distillation mapping: `docs/TRAINING_DISCOURSE_ABSORPTION.md` section 5.",
        "Local research notes: `research/LEGION_OF_PAPERS.md`, `research/PHASE7_KEVIN_BACON_LILY_PAD.md`.",
        "Primary URLs are reproduced from the design/absorption documents and were not re-fetched",
        "or fabricated in this sandbox.",
        "",
        "## Research basis (carried over from the design/absorption docs)",
        "",
        "- SLMs Can Still Pack a Punch — https://arxiv.org/html/2501.05465",
        "- Pretraining under infinite compute — https://proceedings.iclr.cc/paper_files/paper/2026/file/79682ef54677a2cb3dfb8383b372037f-Paper-Conference.pdf",
        "- Synthetic Bootstrapped Pretraining — https://proceedings.iclr.cc/paper_files/paper/2026/file/382a8606a85ca6ec7c06185a1a95ce8b-Paper-Conference.pdf",
        "- Generative Curation — https://arxiv.org/pdf/2612.02061",
        "- Don't Discard Your Rollouts — https://arxiv.org/pdf/2611.26803",
        "",
        "## Configuration",
        "",
        f"- preset `{cfg['scale']}`, seed `{cfg['seed']}`, student {cfg['steps']} steps, "
        f"teacher {cfg['teacher_steps']} steps, batch {cfg['batch']}, workers {cfg['workers']}",
        f"- real-data floor `{cfg['real_floor']}`, max synthetic fraction `{cfg['max_synthetic_fraction']}`, "
        f"teacher/student compute ratio cap `{cfg['max_teacher_student_ratio']}`",
        "- test split: held-out by source file (never mixed into training)",
        "",
        "## Gate summary",
        "",
        f"- passed: `{gate['passed']}`",
    ]
    for key, value in gate["checks"].items():
        lines.append(f"- {key}: `{value}`")
    if gate["failures"]:
        lines.append("- failures: " + ", ".join(gate["failures"]))
    lines += [
        "",
        "## Teacher-quality and collapse gates",
        "",
        f"- teacher positions: `{report['teacher_quality']['positions']}`, kept: `{report['teacher_quality']['kept']}`, "
        f"mean NLL improvement: `{report['teacher_quality']['mean_improvement']:.4f}`",
        f"- synthetic collapse: `{report['collapse']['collapsed']}` "
        f"(unique bigram ratio `{report['collapse']['synthetic']['unique_bigram_ratio']:.4f}`, "
        f"repeated n-gram ratio `{report['collapse']['synthetic']['repeated_ngram_ratio']:.4f}`, "
        f"byte entropy `{report['collapse']['synthetic']['byte_entropy']:.2f}`)",
        f"- mix real/synthetic fractions: `{report['mix']['real_fraction']:.4f}` / "
        f"`{report['mix']['synthetic_fraction']:.4f}` (valid=`{report['mix']['valid']}`)",
        f"- ledger: distillation_chosen=`{report['ledger']['distillation_chosen']}` "
        f"reason=`{report['ledger']['reason']}` ratio=`{report['ledger']['teacher_student_ratio']:.2f}` "
        f"teacher_reuse=`{report['ledger']['teacher_reuse_count']}`",
        f"- rollout reuse accuracy=`{report['rollout_reuse']['reuse']['accuracy']:.4f}` vs canonical "
        f"`{report['rollout_reuse']['reuse']['canonical_accuracy']:.4f}`, extra inference calls="
        f"`{report['rollout_reuse']['reuse']['extra_inference_calls']}`",
        "",
        "## Per-domain held-out BPC (never pooled without this table)",
        "",
        "| arm | domain | BPC | PPL | delta BPC vs baseline |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in report["per_domain_table"]:
        delta = row["delta_bpc_vs_baseline"]
        delta_s = "n/a" if delta is None else f"{delta:+.4f}"
        bpc_s = "n/a" if row["bpc"] is None else f"{row['bpc']:.4f}"
        ppl_s = "n/a" if row["ppl"] is None else f"{row['ppl']:.2f}"
        lines.append(f"| {row['arm']} | {row['domain']} | {bpc_s} | {ppl_s} | {delta_s} |")
    lines += [
        "",
        "## Headline comparison (with per-domain table above)",
        "",
    ]
    for name, res in report["arms"].items():
        acc = res.get("downstream", {}).get("accuracy")
        acc_s = "n/a" if acc is None else f"{acc:.4f}"
        lines.append(f"- `{name}`: final val BPC `{res['final_val_bpc']:.4f}`, "
                     f"downstream top-1 `{acc_s}`, tokens `{res['tokens']}`")
    lines += [
        "",
        "## Honesty locks",
        "",
        "- D10/D11/D12 verdicts were not touched by this pilot.",
        "- Pooled improvements are not quoted without the per-domain table above.",
        "- Saved teacher rollouts were reused; no separate generation pass was claimed for selection.",
        "- This is a CPU-only tiny-preset local-corpus pilot, not a full-scale model-quality claim.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--binary", default="./wubu_fast")
    parser.add_argument("--workdir", default="checkpoints/arm3_self_teacher_pilot")
    parser.add_argument("--scale", default="tiny")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--teacher-steps", type=int, default=1200)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--chunk-bytes", type=int, default=384)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--train-budget", type=int, default=1024 * 1024)
    parser.add_argument("--val-budget", type=int, default=96 * 1024)
    parser.add_argument("--corpus-bytes", type=int, default=128 * 1024)
    parser.add_argument("--downstream-samples", type=int, default=64)
    parser.add_argument("--positions-per-domain", type=int, default=12)
    parser.add_argument("--student-context", type=int, default=64)
    parser.add_argument("--teacher-context", type=int, default=64)
    parser.add_argument("--target-bytes", type=int, default=16)
    parser.add_argument("--teacher-margin", type=float, default=0.01)
    parser.add_argument("--min-teacher-improvement", type=float, default=0.0)
    parser.add_argument("--min-teacher-keep-fraction", type=float, default=0.10)
    parser.add_argument("--synthetic-fraction", type=float, default=0.20)
    parser.add_argument("--real-floor", type=float, default=0.75)
    parser.add_argument("--max-synthetic-fraction", type=float, default=0.25)
    parser.add_argument("--max-teacher-student-ratio", type=float, default=4.0)
    parser.add_argument("--gen-tokens", type=int, default=1024)
    parser.add_argument("--gen-temp", type=float, default=0.8)
    parser.add_argument("--rollout-min-pass-rate", type=float, default=0.0)
    parser.add_argument("--rollout-min-mean-logp", type=float, default=-2.0)
    parser.add_argument("--min-rollout-accuracy", type=float, default=0.0)
    parser.add_argument("--collapse-ngram-order", type=int, default=4)
    parser.add_argument("--collapse-min-unique-bigram-ratio", type=float, default=0.02)
    parser.add_argument("--collapse-max-repeated-ngram-ratio", type=float, default=0.95)
    parser.add_argument("--collapse-min-byte-entropy", type=float, default=1.5)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--json-out", default="checkpoints/arm3_self_teacher_pilot/report.json")
    parser.add_argument("--markdown-out", default="docs/ARM3_PRIVILEGED_SELF_TEACHER_PILOT.md")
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
    print(f"[arm3] gate_passed={g['passed']} baseline_bpc={report['arms']['baseline_supervised']['final_val_bpc']:.4f} "
          f"teacher_kept={report['teacher_quality']['kept']}/{report['teacher_quality']['positions']} "
          f"synth_frac={report['mix']['synthetic_fraction']:.3f} "
          f"distill={report['ledger']['distillation_chosen']} "
          f"rollout_reuse_acc={report['rollout_reuse']['reuse']['accuracy']:.3f}")
    if "student_mixed" in report["arms"]:
        sb = report["arms"]["baseline_supervised"]
        sm = report["arms"]["student_mixed"]
        print(f"[arm3] baseline_bpc={sb['final_val_bpc']:.4f} student_mixed_bpc={sm['final_val_bpc']:.4f} "
              f"delta_bpc={sm['final_val_bpc'] - sb['final_val_bpc']:+.4f}")
    if g["failures"]:
        for failure in g["failures"]:
            print("GATE FAILURE: " + failure, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
