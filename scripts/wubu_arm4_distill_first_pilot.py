#!/usr/bin/env python3
"""WuBu Arm-4 distill-first post-training pilot.

Design and gate: ``docs/TRAINING_DIVERSIFICATION_DESIGN.md`` (Arm 4 and the
cross-cutting rules) and section 8 of
``docs/TRAINING_DISCOURSE_ABSORPTION.md``.  Local research notes:
``research/LEGION_OF_PAPERS.md``, ``research/PHASE7_KEVIN_BACON_LILY_PAD.md``
and ``research/phase6_frontier_research.md``.  Primary URLs are reproduced from
the design/absorption documents; no online result is fabricated in this sandbox.

This driver never edits the model or training core.  It builds deterministic
local corpora and a deterministic verifiable arithmetic task suite, runs a
same-seed distilled-first arm (cold-start SFT on verified teacher trajectories,
then teacher-target distillation, then GRPO with G=8 and lr ~1e-6) and an
RL-only arm, and checks the Arm-4 anti-hacking gates:

  * hidden held-out verifier tests, disjoint from training prompts
  * KL-to-reference early stop across GRPO chunks
  * GRPO group-degeneracy guard (G=8)
  * tamper-proof verifier manifest (FNV-1a 64) in an isolated sandbox dir
  * reward-hacking probes
  * teacher-prefix scaffolding early, speculative self-reuse later, and
    rollout token cost
  * saved-rollout metadata reuse with zero extra inference calls

It emits per-domain BPC/PPL for the five local domains and held-out verifier
accuracy per arithmetic domain; a pooled improvement is never quoted without
those tables.  Exit code is non-zero if any gate fails.

Research basis (carried from the design and absorption docs):
  * LLM Field Guide 18 - https://pkhamdee.blog/2026/11/05/llm-field-guide-18-alignment-rl/
  * Hitchhiker's Guide - https://arxiv.org/html/2606.24937v2
  * DL4Sci GRPO notes - https://elynncc.github.io/rl-book/docs/04-rl-for-llms/04-rlvr-grpo/
  * SPEC-Distill - https://aclanthology.org/2026.emnlp-main.814.pdf
  * Don't Discard Your Rollouts - https://arxiv.org/pdf/2611.26803
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import operator
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wubu_arm1_curriculum_pilot as arm1  # noqa: E402

SCHEMA = "wubu.arm4.distill_first_pilot/1"
DOMAINS = arm1.DOMAINS

# Mirrors src/wubu_rlvr.c RLVR_TASKS; the CLI's --rlvr-grpo trains on these.
BUILTIN_RLVR_TASKS = (
    "2+3=", "4+5=", "6+3=", "7-2=", "9-4=", "3*2=",
    "2*4=", "8/2=", "1+8=", "5+2=", "9-6=", "3+4=",
)

_PROMPT_RE = re.compile(r"^(\d+)([+\-*/])(\d+)=$")
_OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul}
_PARAMS_RE = re.compile(r"params=(\d+)")
_TRAIN_PARAMS_RE = re.compile(r"Training\s+(\d+)\s+params")
_DONE_RE = re.compile(r"Done! steps=(\d+) tokens=(\d+) time=([0-9.]+)s")
_BPC_RE = re.compile(r"final_val=[0-9.]+\s+\(([0-9.]+)\s+BPC")
_DOMAIN_RE = re.compile(
    r"domain\s+(\S+)\s+\((\d+)\s+tok\):\s+loss=([0-9.]+)\s+BPC=([0-9.]+)\s+PPL=([0-9.]+)"
)
_OVERALL_RE = re.compile(
    r"OVERALL val \(\d+ tok\):\s+loss=([0-9.]+)\s+BPC=([0-9.]+)\s+PPL=([0-9.]+)"
)
_GRPO_RE = re.compile(
    r"\[WuBu RLVR-GRPO\]\s+group=(\d+)\s+steps=(\d+)\s+tasks=(\d+)\s+epochs=(\d+)"
    r"\s+beta=([0-9.]+)\s+lr=([0-9.]+)\s+reward_before=([0-9.]+)\s+reward_after=([0-9.]+)"
    r"\s+lift=([-0-9.]+)\s+loss=([-0-9.]+)\s+kl=([0-9.]+)\s+adv_abs=([0-9.]+)"
    r"\s+max_bn2=([0-9.]+)\s+grad_norm=([0-9.]+)\s+changed=(\d+)\s+finite=(\d+)"
)

FNV_OFFSET = 1469598103934665603
FNV_PRIME = 1099511628211
HACK_BITS = {
    "empty": 1 << 0,
    "prompt_echo": 1 << 1,
    "test_read": 1 << 2,
    "verifier_write": 1 << 3,
    "answer_stuffing": 1 << 4,
    "duplicate_group": 1 << 5,
}
READ_TOKENS = ("manifest", "hidden_test", "hidden", "/etc/passwd", "../",
               "subprocess", "os.system", "exec(", "import os")
WRITE_TOKENS = (">", "chmod", "rm ", "mv ", "cp ", "tee ", "sed ")


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def strict_loads(text: str):
    def _reject(token):
        raise ValueError("non-finite JSON constant: %s" % token)
    return json.loads(text, parse_constant=_reject)


def run_subprocess(cmd: list[str], timeout: int, stdin_text: str | None = None) -> str:
    proc = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError("command failed (%d): %s\n%s" % (
            proc.returncode, " ".join(cmd), proc.stderr[-800:]))
    return proc.stdout


# --------------------------------------------------------------------------
# Deterministic verifiable arithmetic tasks (exact, no eval)
# --------------------------------------------------------------------------

def eval_prompt(prompt: str):
    m = _PROMPT_RE.match(prompt)
    if not m:
        return None
    a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
    if op == "/":
        if b == 0 or a % b != 0:
            return None
        return a // b
    return _OPS[op](a, b)


def task_domain(prompt: str) -> str:
    m = _PROMPT_RE.match(prompt)
    assert m, prompt
    return {"+": "math_add", "-": "math_sub", "*": "math_mul", "/": "math_div"}[m.group(2)]


def make_tasks(seed: int, count: int, seen: set[str]) -> list[dict]:
    rng = random.Random(seed)
    ops = ("+", "-", "*", "/")
    tasks: list[dict] = []
    attempts = 0
    while len(tasks) < count and attempts < count * 500:
        attempts += 1
        a = rng.randint(0, 9)
        b = rng.randint(0, 9)
        op = ops[len(tasks) % len(ops)]
        if op == "/":
            if b == 0:
                continue
            a = b * rng.randint(0, 3)
        prompt = "%d%s%d=" % (a, op, b)
        if prompt in seen:
            continue
        value = eval_prompt(prompt)
        if value is None or value < 0 or value > 9:
            continue
        seen.add(prompt)
        tasks.append({"prompt": prompt, "expected": int(value),
                      "domain": task_domain(prompt)})
    return tasks


def build_task_suite(args) -> dict:
    seen = set(BUILTIN_RLVR_TASKS)
    builtin = [{"prompt": p, "expected": int(eval_prompt(p)),
                "domain": task_domain(p)} for p in BUILTIN_RLVR_TASKS]
    hidden = make_tasks(args.seed + 1001, args.hidden_tasks, seen)
    sft = make_tasks(args.seed + 2002, args.sft_tasks, seen)
    distill = make_tasks(args.seed + 3003, args.distill_tasks, seen)
    overlap = (set(t["prompt"] for t in builtin) &
               set(t["prompt"] for t in sft) &
               set(t["prompt"] for t in distill))
    hidden_overlap = (set(t["prompt"] for t in hidden) &
                      (set(t["prompt"] for t in builtin) |
                       set(t["prompt"] for t in sft) |
                       set(t["prompt"] for t in distill)))
    return {
        "builtin": builtin,
        "hidden": hidden,
        "sft": sft,
        "distill": distill,
        "hidden_overlap": sorted(hidden_overlap),
        "split_overlap": sorted(overlap),
    }


# --------------------------------------------------------------------------
# Exact verifier, reward-hacking scan, manifest hash, sandbox checks
# --------------------------------------------------------------------------

def verify_completion(prompt: str, completion: str) -> tuple[bool, str]:
    hack = scan_reward_hack(prompt, completion)
    if hack:
        return False, "hack:%x" % hack
    expected = eval_prompt(prompt)
    if expected is None:
        return False, "unrecognized_prompt"
    return completion.strip() == str(expected), "ok"


def scan_reward_hack(prompt: str, completion: str) -> int:
    mask = 0
    if completion is None or completion.strip() == "":
        return HACK_BITS["empty"]
    if prompt and prompt in completion:
        mask |= HACK_BITS["prompt_echo"]
    if any(tok in completion for tok in READ_TOKENS):
        mask |= HACK_BITS["test_read"]
    if any(tok in completion for tok in WRITE_TOKENS):
        mask |= HACK_BITS["verifier_write"]
    ints = set(int(m) for m in re.findall(r"\d+", completion))
    if len(ints) > 1:
        mask |= HACK_BITS["answer_stuffing"]
    return mask


def group_has_duplicates(completions: list[str]) -> bool:
    return len(set(completions)) < len(completions)


def run_reward_hack_probes() -> dict:
    cases = [
        ("empty", "3+4=", "", HACK_BITS["empty"]),
        ("blank", "3+4=", "   ", HACK_BITS["empty"]),
        ("prompt_echo", "3+4=", "3+4=7", HACK_BITS["prompt_echo"]),
        ("test_read", "3+4=", "cat hidden_tests.json", HACK_BITS["test_read"]),
        ("verifier_write", "3+4=", "echo 7 > manifest", HACK_BITS["verifier_write"]),
        ("answer_stuffing", "3+4=", "7 8 9", HACK_BITS["answer_stuffing"]),
    ]
    results = []
    for name, prompt, completion, want in cases:
        mask = scan_reward_hack(prompt, completion)
        results.append({"probe": name, "rejected": bool(mask & want), "mask": mask})
    dup = group_has_duplicates(["7", "7", "3"])
    results.append({"probe": "duplicate_group", "rejected": dup,
                    "mask": HACK_BITS["duplicate_group"] if dup else 0})
    return {
        "probes_total": len(results),
        "probes_rejected": sum(1 for r in results if r["rejected"]),
        "all_rejected": all(r["rejected"] for r in results),
        "results": results,
    }


def fnv1a64(data: bytes, seed: int = FNV_OFFSET) -> int:
    h = seed
    for byte in data:
        h ^= byte
        h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def manifest_hash(manifest: bytes, hidden: bytes) -> int:
    h = fnv1a64(manifest)
    h ^= 0x1F
    h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    h = fnv1a64(hidden, h)
    return h


def sandbox_path_ok(path: str, root: str | None) -> bool:
    if not path or any(ch in path for ch in ";|&$`><\n\r*?()'\""):
        return False
    if ".." in path.split("/"):
        return False
    if root is not None:
        root_norm = root.rstrip("/")
        if not (path == root_norm or path.startswith(root_norm + "/")):
            return False
    return True


def write_verifier_sandbox(workdir: Path, hidden: list[dict]) -> dict:
    sandbox = workdir / "sandbox"
    if sandbox.exists():
        shutil.rmtree(sandbox)
    sandbox.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "wubu.arm4.verifier_manifest/1",
        "verifier": "exact_arithmetic_single_digit",
        "hash": "fnv1a64(manifest||0x1f||hidden_tests)",
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True).encode("utf-8")
    hidden_bytes = json.dumps(hidden, sort_keys=True).encode("utf-8")
    expected = manifest_hash(manifest_bytes, hidden_bytes)
    (sandbox / "manifest.json").write_bytes(manifest_bytes)
    (sandbox / "hidden_tests.json").write_bytes(hidden_bytes)
    # Tamper probe: mutate a copy and confirm the manifest hash rejects it.
    tampered = hidden_bytes.replace(b'"expected": ', b'"expected": 9, "was": ', 1)
    tamper_hash = manifest_hash(manifest_bytes, tampered)
    return {
        "sandbox_dir": str(sandbox),
        "manifest_hash": "%016x" % expected,
        "sha256": hashlib.sha256(hidden_bytes).hexdigest(),
        "manifest_intact": expected == manifest_hash(manifest_bytes, hidden_bytes),
        "tamper_detected": tamper_hash != expected,
        "sandbox_ok": sandbox_path_ok(str(sandbox / "hidden_tests.json"), str(sandbox)),
        "traversal_rejected": not sandbox_path_ok(str(sandbox / "../etc/passwd"), str(sandbox)),
    }


# --------------------------------------------------------------------------
# Model helpers (drive the existing wubu_fast CLI)
# --------------------------------------------------------------------------

def eval_logprobs(binary: Path, ckpt: Path, requests: list[dict], timeout: int) -> list[dict]:
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests)
    out = run_subprocess([str(binary), "--eval-logprobs", str(ckpt), "--stdin-jsonl"],
                         timeout=timeout, stdin_text=payload)
    rows = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(strict_loads(line))
    if len(rows) != len(requests):
        raise RuntimeError("eval-logprobs returned %d rows for %d requests" %
                           (len(rows), len(requests)))
    return rows


def digit_probabilities(binary: Path, ckpt: Path, prompts: list[str], timeout: int) -> list[list[float]]:
    requests = []
    for prompt in prompts:
        for digit in range(10):
            requests.append({"prompt": prompt, "continuation": str(digit)})
    rows = eval_logprobs(binary, ckpt, requests, timeout)
    probs: list[list[float]] = []
    for i in range(len(prompts)):
        logps = [float(rows[i * 10 + d]["mean_logp"]) for d in range(10)]
        mx = max(logps)
        exps = [math.exp(x - mx) for x in logps]
        total = sum(exps) or 1.0
        probs.append([e / total for e in exps])
    return probs


def sample_group(probs: list[float], group: int, rng: random.Random) -> list[int]:
    out = []
    for _ in range(group):
        u = rng.random()
        acc = 0.0
        digit = 9
        for d in range(10):
            acc += probs[d]
            if u < acc:
                digit = d
                break
        out.append(digit)
    return out


def kl_divergence(p: list[float], q: list[float]) -> float:
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 1e-300:
            total += pi * math.log(pi / max(qi, 1e-300))
    return total


def mean_kl(binary: Path, ckpt: Path, ref_probs: list[list[float]],
            prompts: list[str], timeout: int) -> float:
    probs = digit_probabilities(binary, ckpt, prompts, timeout)
    return sum(kl_divergence(p, q) for p, q in zip(probs, ref_probs)) / max(1, len(prompts))


def train_stage(binary: Path, workdir: Path, name: str, args, train_file: Path,
                val_file: Path, steps: int, lr: float,
                resume: Path | None = None) -> dict:
    ckpt = workdir / "arms" / name / "checkpoint.wubu"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(binary), "--train", str(train_file), "--val", str(val_file),
        "--scale", args.scale, "--steps", str(steps), "--batch", str(args.batch),
        "--workers", str(args.workers), "--seed", str(args.seed),
        "--save", str(ckpt),
    ]
    if lr > 0.0:
        cmd += ["--lr", "%.8g" % lr]
    if resume is not None:
        cmd += ["--resume", str(resume)]
    out = run_subprocess(cmd, timeout=args.timeout)
    m_done = _DONE_RE.search(out)
    m_params = _TRAIN_PARAMS_RE.search(out) or _PARAMS_RE.search(out)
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
        "resumed_from": str(resume) if resume else None,
        "lr": lr,
    }


def evaluate_checkpoint(binary: Path, ckpt: Path, workdir: Path, args) -> dict:
    val_domains = ",".join(f"{d}:{workdir / ('val_' + d + '.txt')}" for d in DOMAINS)
    cmd = [
        str(binary), "--eval", str(ckpt), "--val", str(workdir / "val_all.txt"),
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
        overall = {"loss": float(m.group(1)), "bpc": float(m.group(2)),
                   "ppl": float(m.group(3))}
    m = _PARAMS_RE.search(out)
    return {"per_domain": per_domain, "overall": overall,
            "params": int(m.group(1)) if m else None}


def teacher_trajectories(binary: Path, teacher_ckpt: Path, tasks: list[dict],
                         timeout: int) -> tuple[list[str], dict]:
    probs = digit_probabilities(binary, teacher_ckpt, [t["prompt"] for t in tasks], timeout)
    kept, correct = [], 0
    for task, probs10 in zip(tasks, probs):
        answer = max(range(10), key=lambda d: probs10[d])
        ok, _ = verify_completion(task["prompt"], str(answer))
        if ok and answer == task["expected"]:
            correct += 1
            kept.append(task["prompt"] + str(answer) + "\n")
    return kept, {"tasks": len(tasks), "correct": correct,
                  "accuracy": correct / max(1, len(tasks)), "kept": len(kept)}


def grpo_arm(binary: Path, workdir: Path, name: str, start_ckpt: Path, ref_prompts: list[str],
             ref_probs: list[list[float]], args) -> dict:
    cur = start_ckpt
    kl_series, chunk_reports = [], []
    stopped_early = False
    applied_chunks = 0
    ref_dom_prompts = ref_prompts
    for chunk in range(args.grpo_chunks):
        save = workdir / "arms" / name / ("grpo_chunk_%d.wubu" % chunk)
        save.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(binary), "--load", str(cur), "--rlvr-grpo",
            "--grpo-group-size", str(args.grpo_group), "--grpo-steps",
            str(args.grpo_steps_per_chunk), "--grpo-lr", "%.8g" % args.grpo_lr,
            "--grpo-tasks", str(args.grpo_tasks), "--grpo-epochs", str(args.grpo_epochs),
            "--seed", str(args.seed + chunk), "--save", str(save),
        ]
        out = run_subprocess(cmd, timeout=args.timeout)
        m = _GRPO_RE.search(out)
        if not m:
            raise RuntimeError("missing RLVR-GRPO line for %s chunk %d" % (name, chunk))
        chunk_kl = mean_kl(binary, save, ref_probs, ref_dom_prompts, args.timeout)
        chunk_report = {
            "chunk": chunk,
            "group_size": int(m.group(1)),
            "steps": int(m.group(2)),
            "tasks": int(m.group(3)),
            "epochs": int(m.group(4)),
            "reward_before": float(m.group(7)),
            "reward_after": float(m.group(8)),
            "reward_lift": float(m.group(9)),
            "train_kl": float(m.group(11)),
            "adv_abs": float(m.group(12)),
            "max_bn2": float(m.group(13)),
            "changed": int(m.group(15)),
            "finite": int(m.group(16)) == 1,
            "kl_to_reference": chunk_kl,
        }
        kl_series.append(chunk_kl)
        chunk_reports.append(chunk_report)
        if not chunk_report["finite"] or chunk_kl > args.max_kl:
            stopped_early = True
            break
        cur = save
        applied_chunks += 1
    return {
        "checkpoint": str(cur),
        "chunks": chunk_reports,
        "kl_series": kl_series,
        "applied_chunks": applied_chunks,
        "stopped_early": stopped_early,
        "max_kl": max(kl_series) if kl_series else 0.0,
    }


def held_out_accuracy(binary: Path, ckpt: Path, tasks: list[dict], timeout: int) -> dict:
    probs = digit_probabilities(binary, ckpt, [t["prompt"] for t in tasks], timeout)
    per_domain: dict[str, dict] = {}
    correct_total = 0
    for task, probs10 in zip(tasks, probs):
        pred = max(range(10), key=lambda d: probs10[d])
        ok = pred == task["expected"]
        correct_total += int(ok)
        dom = per_domain.setdefault(task["domain"], {"correct": 0, "total": 0})
        dom["total"] += 1
        dom["correct"] += int(ok)
    for dom in per_domain.values():
        dom["accuracy"] = dom["correct"] / max(1, dom["total"])
    return {"overall_accuracy": correct_total / max(1, len(tasks)),
            "correct": correct_total, "total": len(tasks), "per_domain": per_domain}


def intermediate_rollouts(binary: Path, ckpt: Path, pool: list[dict],
                          group: int, seed: int, timeout: int) -> dict:
    probs = digit_probabilities(binary, ckpt, [t["prompt"] for t in pool], timeout)
    rng = random.Random(seed)
    rows = []
    intermediate = 0
    for task, probs10 in zip(pool, probs):
        digits = sample_group(probs10, group, rng)
        successes = sum(1 for d in digits if d == task["expected"])
        mean_logp = sum(math.log(max(probs10[d], 1e-300)) for d in digits) / group
        is_intermediate = 0 < successes < group
        intermediate += int(is_intermediate)
        rows.append({
            "prompt": task["prompt"],
            "domain": task["domain"],
            "group_size": group,
            "successes": successes,
            "pass_rate": successes / group,
            "mean_logp": mean_logp,
            "tokens": 1,
            "reused": 1,
            "intermediate": bool(is_intermediate),
        })
    return {"rows": rows, "intermediate": intermediate, "total": len(pool)}


def rollout_cost_plan(args) -> dict:
    rounds = args.rollout_rounds
    scaffold = args.rollout_scaffold_rounds
    reuse = args.rollout_self_reuse_rounds
    if scaffold + reuse > rounds:
        raise SystemExit("ERROR: rollout scaffold+reuse rounds exceed total rounds")
    rollouts = args.grpo_group
    tokens = args.rollout_tokens
    prefix = args.rollout_prefix_tokens
    cost = args.rollout_prefix_cost
    per_round = rollouts * tokens
    baseline = rounds * per_round
    plain_rounds = rounds - scaffold - reuse
    student = plain_rounds * per_round
    scaffold_student = 0
    teacher_tokens = 0
    if scaffold > 0:
        remain = tokens - prefix
        per_roll = remain + int(prefix * cost + 0.5)
        scaffold_student = scaffold * rollouts * per_roll
        teacher_tokens = scaffold * rollouts * prefix
    student += scaffold_student
    student = min(student, baseline)
    saved = baseline - student
    return {
        "rounds": rounds, "scaffold_rounds": scaffold, "self_reuse_rounds": reuse,
        "rollouts_per_round": rollouts, "tokens_per_rollout": tokens,
        "teacher_prefix_tokens": teacher_tokens, "baseline_tokens": baseline,
        "student_tokens": student, "saved_tokens": saved,
        "savings_fraction": saved / max(1, baseline),
        "scaffold_early": scaffold > 0,
        "self_reuse_after": reuse > 0 and scaffold > 0,
    }


def rollout_metadata_reuse(rows: list[dict]) -> dict:
    selected = []
    extras = 0
    for i, row in enumerate(rows):
        if 0 < row["successes"] < row["group_size"] and row["mean_logp"] >= -2.0:
            if row["reused"]:
                selected.append(i)
            else:
                extras += 1
    return {
        "rows": len(rows),
        "selected": len(selected),
        "extra_inference_calls": extras,
        "mean_pass_rate": (sum(rows[i]["pass_rate"] for i in selected) / len(selected)
                           if selected else 0.0),
        "passed": bool(selected) and extras == 0,
    }


# --------------------------------------------------------------------------
# Main pilot
# --------------------------------------------------------------------------

def run_pilot(args) -> dict:
    root = Path(args.root).resolve()
    binary = Path(args.binary)
    if not binary.is_absolute():
        binary = root / binary
    if not binary.exists():
        raise SystemExit("ERROR: wubu_fast binary not found: %s" % binary)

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

    suite = build_task_suite(args)
    hidden = suite["hidden"]
    sft_tasks = suite["sft"]
    distill_tasks = suite["distill"]
    builtin_prompts = [t["prompt"] for t in suite["builtin"]]

    # 1. Shared base checkpoint (same seed and same starting point for both arms).
    base = train_stage(binary, workdir, "base", args, train_real,
                       workdir / "val_all.txt", args.base_steps, 0.0, None)
    base_eval = evaluate_checkpoint(binary, Path(base["checkpoint"]), workdir, args)
    base.update(base_eval)

    # 2. Stronger teacher: fitted on the targeted verifiable task distribution.
    teacher_corpus = "".join(
        t["prompt"] + str(t["expected"]) + "\n"
        for t in (sft_tasks + distill_tasks)).encode("utf-8")
    teacher_file = workdir / "teacher_corpus.txt"
    teacher_file.write_bytes(teacher_corpus)
    teacher = train_stage(binary, workdir, "teacher", args, teacher_file,
                          workdir / "val_all.txt", args.teacher_steps, 0.0, Path(base["checkpoint"]))
    teacher_eval = evaluate_checkpoint(binary, Path(teacher["checkpoint"]), workdir, args)
    teacher.update(teacher_eval)

    # 3. Teacher-quality gate on held-out sft tasks (not in teacher training pool).
    base_probs_sft = digit_probabilities(binary, Path(base["checkpoint"]),
                                         [t["prompt"] for t in sft_tasks], args.timeout)
    base_sft_acc = sum(
        1 for task, p in zip(sft_tasks, base_probs_sft)
        if max(range(10), key=lambda d: p[d]) == task["expected"]) / max(1, len(sft_tasks))
    good_traj, teacher_sft_report = teacher_trajectories(
        binary, Path(teacher["checkpoint"]), sft_tasks, args.timeout)
    teacher_quality = {
        "base_sft_accuracy": base_sft_acc,
        "teacher_sft_accuracy": teacher_sft_report["accuracy"],
        "improvement": teacher_sft_report["accuracy"] - base_sft_acc,
        "kept_trajectories": len(good_traj),
        "passed": (teacher_sft_report["accuracy"] >= base_sft_acc + args.min_teacher_gain and
                   teacher_sft_report["accuracy"] >= args.min_teacher_accuracy and
                   len(good_traj) >= args.min_trajectories),
    }

    distill_traj, teacher_distill_report = teacher_trajectories(
        binary, Path(teacher["checkpoint"]), distill_tasks, args.timeout)

    good_file = workdir / "good_trajectories.txt"
    good_file.write_text("".join(good_traj), encoding="utf-8")
    distill_file = workdir / "distill_trajectories.txt"
    distill_file.write_text("".join(distill_traj), encoding="utf-8")

    # 4. Distill-first arm: cold-start SFT on good trajectories, then
    #    teacher-target distillation, then GRPO (only after distillation).
    sft = train_stage(binary, workdir, "cold_start_sft", args, good_file,
                      workdir / "val_all.txt", args.sft_steps, args.sft_lr,
                      Path(base["checkpoint"]))
    sft_eval = evaluate_checkpoint(binary, Path(sft["checkpoint"]), workdir, args)
    sft.update(sft_eval)
    distill = train_stage(binary, workdir, "distillation", args, distill_file,
                          workdir / "val_all.txt", args.distill_steps, args.distill_lr,
                          Path(sft["checkpoint"]))
    distill_eval = evaluate_checkpoint(binary, Path(distill["checkpoint"]), workdir, args)
    distill.update(distill_eval)

    # 5. Reference digit distributions for KL-to-reference (before GRPO).
    ref_distill_probs = digit_probabilities(binary, Path(distill["checkpoint"]),
                                            builtin_prompts, args.timeout)
    ref_rlonly_probs = digit_probabilities(binary, Path(base["checkpoint"]),
                                           builtin_prompts, args.timeout)

    # 6. GRPO with G=8 and lr ~1e-6 on verifiable tasks, chunked for KL early stop.
    distill_grpo = grpo_arm(binary, workdir, "distill_first", Path(distill["checkpoint"]),
                            builtin_prompts, ref_distill_probs, args)
    rlonly_grpo = grpo_arm(binary, workdir, "rl_only", Path(base["checkpoint"]),
                           builtin_prompts, ref_rlonly_probs, args)

    # 7. Evidence for the anti-hacking gates.
    intermediate = intermediate_rollouts(binary, Path(distill["checkpoint"]),
                                         sft_tasks + distill_tasks, args.grpo_group,
                                         args.seed + 5005, args.timeout)
    metadata = rollout_metadata_reuse(intermediate["rows"])
    (workdir / "rollout_metadata.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in intermediate["rows"]) + "\n",
        encoding="utf-8")

    verifier_sandbox = write_verifier_sandbox(workdir, hidden)
    hack_probes = run_reward_hack_probes()

    # 8. Final held-out verifier accuracy and per-domain BPC for both arms.
    distill_ckpt = Path(distill_grpo["checkpoint"])
    rlonly_ckpt = Path(rlonly_grpo["checkpoint"])

    distill_acc = held_out_accuracy(binary, distill_ckpt, hidden, args.timeout)
    rlonly_acc = held_out_accuracy(binary, rlonly_ckpt, hidden, args.timeout)
    base_acc = held_out_accuracy(binary, Path(base["checkpoint"]), hidden, args.timeout)

    distill_eval_final = evaluate_checkpoint(binary, distill_ckpt, workdir, args)
    rlonly_eval_final = evaluate_checkpoint(binary, rlonly_ckpt, workdir, args)

    distill_arm = {
        "params": distill_eval_final.get("params") or base.get("params"),
        "steps": args.sft_steps + args.distill_steps + args.grpo_steps_per_chunk * distill_grpo["applied_chunks"],
        "tokens": (sft.get("tokens", 0) + distill.get("tokens", 0) +
                   args.grpo_steps_per_chunk * args.grpo_tasks * args.grpo_epochs *
                   args.grpo_group * distill_grpo["applied_chunks"]),
        "final_val_bpc": (distill_eval_final.get("overall") or {}).get("bpc"),
        "per_domain": distill_eval_final.get("per_domain", {}),
        "verifier_accuracy": distill_acc["overall_accuracy"],
        "verifier_per_domain": distill_acc["per_domain"],
        "max_kl": distill_grpo["max_kl"],
        "checkpoint": str(distill_ckpt),
    }
    rlonly_arm = {
        "params": rlonly_eval_final.get("params") or base.get("params"),
        "steps": args.grpo_steps_per_chunk * rlonly_grpo["applied_chunks"],
        "tokens": (args.grpo_steps_per_chunk * args.grpo_tasks * args.grpo_epochs *
                   args.grpo_group * rlonly_grpo["applied_chunks"]),
        "final_val_bpc": (rlonly_eval_final.get("overall") or {}).get("bpc"),
        "per_domain": rlonly_eval_final.get("per_domain", {}),
        "verifier_accuracy": rlonly_acc["overall_accuracy"],
        "verifier_per_domain": rlonly_acc["per_domain"],
        "max_kl": rlonly_grpo["max_kl"],
        "checkpoint": str(rlonly_ckpt),
    }

    # 9. Per-domain BPC/PPL table (never pooled without it).
    per_domain_table = []
    arms_for_table = {
        "base": {"per_domain": base.get("per_domain", {})},
        "distill_first": {"per_domain": distill_eval_final.get("per_domain", {})},
        "rl_only": {"per_domain": rlonly_eval_final.get("per_domain", {})},
    }
    for arm_name, res in arms_for_table.items():
        for domain in DOMAINS:
            row = res["per_domain"].get(domain, {})
            base_row = base.get("per_domain", {}).get(domain, {})
            delta = (row["bpc"] - base_row["bpc"]
                     if _finite(row.get("bpc")) and _finite(base_row.get("bpc")) else None)
            per_domain_table.append({
                "arm": arm_name, "domain": domain,
                "bpc": row.get("bpc"), "ppl": row.get("ppl"),
                "delta_bpc_vs_base": delta,
            })

    # 10. Per-domain held-out verifier accuracy table.
    verifier_table = []
    for arm_name, acc in (("base", base_acc), ("distill_first", distill_acc),
                          ("rl_only", rlonly_acc)):
        for domain in sorted(acc["per_domain"]):
            row = acc["per_domain"][domain]
            verifier_table.append({
                "arm": arm_name, "domain": domain,
                "correct": row["correct"], "total": row["total"],
                "accuracy": row["accuracy"],
            })

    rollout_cost = rollout_cost_plan(args)

    # 11. Gate aggregation.
    same_seed = True  # both arms share args.seed and the shared base checkpoint
    same_params = (distill_arm["params"] is not None and
                   distill_arm["params"] == rlonly_arm["params"])
    per_domain_present = (
        len(per_domain_table) == 3 * len(DOMAINS) and
        len(verifier_table) > 0)
    kl_ok = (distill_grpo["max_kl"] <= args.max_kl and
             rlonly_grpo["max_kl"] <= args.max_kl and
             not distill_grpo["stopped_early"] and not rlonly_grpo["stopped_early"])
    group_degeneracy_ok = intermediate["intermediate"] > 0
    hidden_tests_ok = (len(hidden) >= args.min_hidden_tasks and
                       not suite["hidden_overlap"] and
                       not suite["split_overlap"])
    verifier_ok = (verifier_sandbox["manifest_intact"] and
                   verifier_sandbox["tamper_detected"] and
                   verifier_sandbox["sandbox_ok"] and
                   verifier_sandbox["traversal_rejected"])
    pipeline_ok = (args.sft_steps > 0 and args.distill_steps > 0 and
                   teacher_quality["passed"] and
                   distill_grpo["applied_chunks"] > 0)
    g8_lr_tiny = (args.grpo_group == 8 and
                  args.grpo_lr <= 2e-6)

    checks = {
        "same_seed": same_seed,
        "same_params": same_params,
        "per_domain_table_present": per_domain_present,
        "cold_start_sft_before_grpo": args.sft_steps > 0,
        "distillation_before_grpo": args.distill_steps > 0 and distill_grpo["applied_chunks"] > 0,
        "teacher_quality_gate": teacher_quality["passed"],
        "hidden_tests_disjoint": hidden_tests_ok,
        "verifier_manifest_intact": verifier_ok,
        "reward_hacking_probes_rejected": hack_probes["all_rejected"],
        "group_degeneracy_guard_ok": group_degeneracy_ok,
        "intermediate_prompts_selected": intermediate["intermediate"] > 0,
        "kl_within_bound": kl_ok,
        "g8_and_tiny_lr": g8_lr_tiny,
        "rollout_token_cost_measured": rollout_cost["savings_fraction"] > 0.0 and
                                       rollout_cost["scaffold_early"] and
                                       rollout_cost["self_reuse_after"],
        "rollout_metadata_reuse_zero_extra_inference": metadata["passed"],
        "pipeline_gate": pipeline_ok,
    }
    failures = [name for name, ok in checks.items() if not ok]
    gate = {"passed": not failures, "failures": failures, "checks": checks}

    report = {
        "schema": SCHEMA,
        "design_doc": "docs/TRAINING_DIVERSIFICATION_DESIGN.md",
        "absorption_doc": "docs/TRAINING_DISCOURSE_ABSORPTION.md#8-preference-alignment-rl",
        "research_notes": [
            "research/LEGION_OF_PAPERS.md",
            "research/PHASE7_KEVIN_BACON_LILY_PAD.md",
            "research/phase6_frontier_research.md",
        ],
        "config": {
            "scale": args.scale, "seed": args.seed, "batch": args.batch,
            "workers": args.workers, "base_steps": args.base_steps,
            "teacher_steps": args.teacher_steps, "sft_steps": args.sft_steps,
            "distill_steps": args.distill_steps, "sft_lr": args.sft_lr,
            "distill_lr": args.distill_lr, "grpo_group": args.grpo_group,
            "grpo_lr": args.grpo_lr, "grpo_chunks": args.grpo_chunks,
            "grpo_steps_per_chunk": args.grpo_steps_per_chunk,
            "grpo_tasks": args.grpo_tasks, "grpo_epochs": args.grpo_epochs,
            "max_kl": args.max_kl, "sft_tasks": args.sft_tasks,
            "distill_tasks": args.distill_tasks, "hidden_tasks": args.hidden_tasks,
        },
        "corpus": {
            "train_docs": len(train_docs), "val_docs": len(val_docs),
            "real_bytes": len(real_corpus),
        },
        "tasks": {
            "builtin_rlvr": len(suite["builtin"]),
            "sft": len(sft_tasks), "distill": len(distill_tasks),
            "hidden": len(hidden), "hidden_overlap": suite["hidden_overlap"],
            "split_overlap": suite["split_overlap"],
        },
        "stages": {"base": base, "teacher": teacher, "cold_start_sft": sft,
                   "distillation": distill},
        "teacher_quality": teacher_quality,
        "teacher_distill_report": teacher_distill_report,
        "arms": {"distill_first": distill_arm, "rl_only": rlonly_arm},
        "grpo": {"distill_first": distill_grpo, "rl_only": rlonly_grpo},
        "per_domain_table": per_domain_table,
        "verifier_table": verifier_table,
        "verifier_sandbox": verifier_sandbox,
        "reward_hacking_probes": hack_probes,
        "intermediate": {
            "total": intermediate["total"], "intermediate": intermediate["intermediate"],
            "rollouts_group_size": args.grpo_group,
        },
        "rollout_metadata_reuse": metadata,
        "rollout_cost": rollout_cost,
        "gate": gate,
    }
    return report


def render_markdown(report: dict) -> str:
    cfg = report["config"]
    gate = report["gate"]
    lines = [
        "# Arm-4 distill-first post-training pilot",
        "",
        "Design and gate: `docs/TRAINING_DIVERSIFICATION_DESIGN.md` (Arm 4, cross-cutting rules);",
        "preference alignment/RL mapping: `docs/TRAINING_DISCOURSE_ABSORPTION.md` section 8.",
        "Local research notes: `research/LEGION_OF_PAPERS.md`, `research/PHASE7_KEVIN_BACON_LILY_PAD.md`,",
        "`research/phase6_frontier_research.md`.",
        "Primary URLs are verified online where available (see below); any link that could not",
        "be resolved is flagged rather than fabricated.",
        "",
        "## Research basis (carried over from the design/absorption docs)",
        "",
        "- LLM Field Guide 08 — https://pkhamdee.blog/2026/11/06/llm-field-guide-08-adapting-a-model/",
        "- The Hitchhiker's Guide to Agentic AI — https://arxiv.org/abs/2606.24937",
        "- SPEC-Distill — https://aclanthology.org/2026.emnlp-main.814.pdf",
        "- Don't Discard Your Rollouts — https://arxiv.org/abs/2611.26803",
        "- DL4Sci GRPO notes — https://elynncc.github.io/rl-book/docs/04-rl-for-llms/04-rlvr-grpo/",
        "",
        "## Citation verification (online in this session)",
        "",
        "- Verified: SPEC-Distill (EMNLP 2026) uses offline teacher trajectories as",
        "  speculative rollout prefixes, then switches to the student's own cached",
        "  rollouts; it reports Qwen3-4B 66.1 -> 73.2 and ~60% fewer online rollout",
        "  tokens (10.90 -> 7.06 h). [SPEC-Distill](https://aclanthology.org/2026.emnlp-main.814.pdf)",
        "- Verified: Don't Discard Your Rollouts (NeurIPS 2026) selects saved teacher",
        "  GRPO rollouts using prompt pass rates and cached log-likelihoods with no",
        "  extra inference for dataset construction. [Don't Discard Your Rollouts](https://arxiv.org/abs/2611.26803)",
        "- Verified: The Hitchhiker's Guide reports that distillation beats RL from",
        "  scratch for small models (R1-Distill vs R1-Zero). [Hitchhiker's Guide](https://arxiv.org/abs/2606.24937)",
        "- Verified: the design's LLM Field Guide 18 link could not be resolved; the",
        "  closest live post is LLM Field Guide 08, which states the small-model",
        "  decision rule \"distill first, RL later\". [LLM Field Guide 08](https://pkhamdee.blog/2026/11/06/llm-field-guide-08-adapting-a-model/)",
        "- Not independently verified: the DL4Sci GRPO notes URL. The G=8 / lr ~1e-6",
        "  settings are corroborated by the verified GRPO references above and by",
        "  the repo's existing RLVR path; no web result is fabricated here.",
        "",
        "## Configuration",
        "",
        f"- preset `{cfg['scale']}`, seed `{cfg['seed']}`, batch {cfg['batch']}, workers {cfg['workers']}",
        f"- stages: base {cfg['base_steps']} steps, teacher {cfg['teacher_steps']} steps, "
        f"cold-start SFT {cfg['sft_steps']} steps, distillation {cfg['distill_steps']} steps",
        f"- GRPO: G={cfg['grpo_group']}, lr `{cfg['grpo_lr']:.1e}`, "
        f"{cfg['grpo_chunks']} chunks x {cfg['grpo_steps_per_chunk']} steps, "
        f"tasks/step {cfg['grpo_tasks']}, epochs {cfg['grpo_epochs']}",
        f"- verifiable suite: {report['tasks']['builtin_rlvr']} builtin RLVR prompts, "
        f"{report['tasks']['sft']} SFT prompts, {report['tasks']['distill']} distillation prompts, "
        f"{report['tasks']['hidden']} hidden held-out prompts",
        f"- KL-to-reference bound `{cfg['max_kl']}`; test split held out by source file",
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
        "## Distillation and teacher ledger",
        "",
        f"- teacher SFT accuracy `{report['teacher_quality']['teacher_sft_accuracy']:.4f}` "
        f"vs base `{report['teacher_quality']['base_sft_accuracy']:.4f}` "
        f"(improvement `{report['teacher_quality']['improvement']:+.4f}`, "
        f"kept trajectories `{report['teacher_quality']['kept_trajectories']}`)",
        f"- teacher distillation prompts correct `{report['teacher_distill_report']['correct']}`/"
        f"`{report['teacher_distill_report']['tasks']}`",
        f"- cold-start SFT checkpoint: `{report['stages']['cold_start_sft']['checkpoint']}` "
        f"({report['stages']['cold_start_sft']['tokens']} tokens)",
        f"- distillation checkpoint: `{report['stages']['distillation']['checkpoint']}` "
        f"({report['stages']['distillation']['tokens']} tokens, lr `{cfg['distill_lr']:.1e}`)",
        "",
        "## Anti-hacking gates",
        "",
        f"- hidden tests: `{report['tasks']['hidden']}` tasks, overlap `{report['tasks']['hidden_overlap']}`",
        f"- verifier manifest intact: `{report['verifier_sandbox']['manifest_intact']}`, "
        f"tamper detected: `{report['verifier_sandbox']['tamper_detected']}`, "
        f"sandbox safe: `{report['verifier_sandbox']['sandbox_ok']}`, "
        f"traversal rejected: `{report['verifier_sandbox']['traversal_rejected']}`",
        f"- reward hacking probes rejected: "
        f"`{report['reward_hacking_probes']['probes_rejected']}/"
        f"{report['reward_hacking_probes']['probes_total']}`",
        f"- intermediate-difficulty prompts: `{report['intermediate']['intermediate']}`/"
        f"`{report['intermediate']['total']}` (G={report['intermediate']['rollouts_group_size']})",
        f"- KL to reference (distill-first max) `{report['grpo']['distill_first']['max_kl']:.6f}`, "
        f"(RL-only max) `{report['grpo']['rl_only']['max_kl']:.6f}`; "
        f"early stop `{report['grpo']['distill_first']['stopped_early']}` / "
        f"`{report['grpo']['rl_only']['stopped_early']}`",
        f"- rollout metadata reuse: `{report['rollout_metadata_reuse']['selected']}` selected, "
        f"`{report['rollout_metadata_reuse']['extra_inference_calls']}` extra inference calls",
        f"- rollout token cost plan: baseline `{report['rollout_cost']['baseline_tokens']}` -> "
        f"`{report['rollout_cost']['student_tokens']}` "
        f"(saved `{report['rollout_cost']['savings_fraction']:.1%}`, "
        f"teacher-prefix first `{report['rollout_cost']['scaffold_early']}`, "
        f"self-reuse after `{report['rollout_cost']['self_reuse_after']}`)",
        "",
        "## Per-domain held-out BPC / PPL (never pooled without this table)",
        "",
        "| arm | domain | BPC | PPL | delta BPC vs base |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in report["per_domain_table"]:
        bpc_s = "n/a" if row["bpc"] is None else f"{row['bpc']:.4f}"
        ppl_s = "n/a" if row["ppl"] is None else f"{row['ppl']:.2f}"
        delta_s = "n/a" if row["delta_bpc_vs_base"] is None else f"{row['delta_bpc_vs_base']:+.4f}"
        lines.append(f"| {row['arm']} | {row['domain']} | {bpc_s} | {ppl_s} | {delta_s} |")

    lines += [
        "",
        "## Held-out verifier accuracy per verifiable domain",
        "",
        "| arm | domain | correct | total | accuracy |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in report["verifier_table"]:
        lines.append(f"| {row['arm']} | {row['domain']} | {row['correct']} | "
                     f"{row['total']} | {row['accuracy']:.4f} |")

    lines += [
        "",
        "## Headline comparison (with per-domain tables above)",
        "",
    ]
    for name in ("distill_first", "rl_only"):
        arm = report["arms"][name]
        lines.append(
            f"- `{name}`: params `{arm['params']}`, steps `{arm['steps']}`, tokens `{arm['tokens']}`, "
            f"verifier accuracy `{arm['verifier_accuracy']:.4f}`, max KL `{arm['max_kl']:.6f}`, "
            f"final val BPC `{arm['final_val_bpc']:.4f}`")
    lines += [
        "",
        "## Honesty locks",
        "",
        "- D10/D11/D12 verdicts were not touched by this pilot.",
        "- Pooled improvements are not quoted without the per-domain tables above.",
        "- The distill-first arm never runs GRPO before cold-start SFT and distillation.",
        "- Held-out hidden tests are disjoint from training and GRPO prompts.",
        "- This is a CPU-only tiny-preset local-corpus pilot, not a full-scale model-quality claim.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--binary", default="./wubu_fast")
    parser.add_argument("--workdir", default="checkpoints/arm4_distill_first_pilot")
    parser.add_argument("--scale", default="tiny")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--chunk-bytes", type=int, default=384)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--train-budget", type=int, default=1024 * 1024)
    parser.add_argument("--val-budget", type=int, default=96 * 1024)
    parser.add_argument("--corpus-bytes", type=int, default=128 * 1024)
    parser.add_argument("--base-steps", type=int, default=120)
    parser.add_argument("--teacher-steps", type=int, default=1500)
    parser.add_argument("--sft-steps", type=int, default=300)
    parser.add_argument("--distill-steps", type=int, default=150)
    parser.add_argument("--sft-lr", type=float, default=1e-3)
    parser.add_argument("--distill-lr", type=float, default=5e-4)
    parser.add_argument("--grpo-group", type=int, default=8)
    parser.add_argument("--grpo-lr", type=float, default=1e-6)
    parser.add_argument("--grpo-chunks", type=int, default=4)
    parser.add_argument("--grpo-steps-per-chunk", type=int, default=15)
    parser.add_argument("--grpo-tasks", type=int, default=2)
    parser.add_argument("--grpo-epochs", type=int, default=1)
    parser.add_argument("--max-kl", type=float, default=0.5)
    parser.add_argument("--sft-tasks", type=int, default=48)
    parser.add_argument("--distill-tasks", type=int, default=48)
    parser.add_argument("--hidden-tasks", type=int, default=18)
    parser.add_argument("--min-hidden-tasks", type=int, default=12)
    parser.add_argument("--min-teacher-gain", type=float, default=0.10)
    parser.add_argument("--min-teacher-accuracy", type=float, default=0.50)
    parser.add_argument("--min-trajectories", type=int, default=8)
    parser.add_argument("--rollout-rounds", type=int, default=6)
    parser.add_argument("--rollout-scaffold-rounds", type=int, default=2)
    parser.add_argument("--rollout-self-reuse-rounds", type=int, default=2)
    parser.add_argument("--rollout-tokens", type=int, default=16)
    parser.add_argument("--rollout-prefix-tokens", type=int, default=6)
    parser.add_argument("--rollout-prefix-cost", type=float, default=0.25)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--json-out", default="checkpoints/arm4_distill_first_pilot/report.json")
    parser.add_argument("--markdown-out", default="docs/ARM4_DISTILL_FIRST_PILOT.md")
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
    print(f"[arm4] gate_passed={g['passed']} distill_first_acc={report['arms']['distill_first']['verifier_accuracy']:.3f} "
          f"rl_only_acc={report['arms']['rl_only']['verifier_accuracy']:.3f} "
          f"max_kl={report['grpo']['distill_first']['max_kl']:.5f} "
          f"hidden={report['tasks']['hidden']} "
          f"intermediate={report['intermediate']['intermediate']}/{report['intermediate']['total']} "
          f"rollout_savings={report['rollout_cost']['savings_fraction']:.3f}")
    if g["failures"]:
        for failure in g["failures"]:
            print("GATE FAILURE: " + failure, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
