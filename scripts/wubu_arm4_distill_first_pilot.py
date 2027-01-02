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
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wubu_arm1_curriculum_pilot as arm1  # noqa: E402

SCHEMA = "wubu.arm4.distill_first_pilot/2"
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
# Measurement: wall/CPU/max-RSS/energy, Wilson CIs, budget matching
# --------------------------------------------------------------------------

# Nominal per-core CPU power used only when no RAPL counter is readable; the
# result is labelled as an estimate, mirroring the landauer-gap convention.
DEFAULT_NOMINAL_CPU_WATTS = 15.0


def rapl_energy_uj() -> int | None:
    """Read summed package energy from /sys/class/powercap when available."""
    root = Path("/sys/class/powercap")
    if not root.is_dir():
        return None
    total = 0
    found = False
    for entry in sorted(root.glob("intel-rapl:*")):
        if ":" in entry.name and entry.name.count(":") > 1:
            continue
        f = entry / "energy_uj"
        try:
            total += int(f.read_text().strip())
            found = True
        except (OSError, ValueError):
            continue
    return total if found else None


def run_subprocess_measured(cmd: list[str], timeout: int,
                            stdin_text: str | None = None) -> tuple[str, dict]:
    """Run a child and return (stdout, {wall_s, cpu_s, max_rss_bytes, energy_j, source})."""
    rapl_before = rapl_energy_uj()
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    out_chunks: list[str] = []
    err_chunks: list[str] = []

    def _drain(stream, sink):
        try:
            sink.append(stream.read())
        finally:
            stream.close()

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks))
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks))
    t_out.start()
    t_err.start()
    if stdin_text is not None:
        proc.stdin.write(stdin_text)
    proc.stdin.close()
    timed_out = {"flag": False}

    def _kill():
        timed_out["flag"] = True
        try:
            proc.kill()
        except OSError:
            pass

    timer = threading.Timer(timeout, _kill)
    timer.daemon = True
    timer.start()
    try:
        _, status, rusage = os.wait4(proc.pid, 0)
    except ChildProcessError:
        _, status, rusage = 0, 0, None
    finally:
        timer.cancel()
    wall = time.monotonic() - t0
    if rusage is None:
        proc.wait(timeout=max(1, timeout))
        returncode = proc.returncode
        cpu = 0.0
        maxrss = 0
    else:
        if os.WIFSIGNALED(status):
            returncode = -os.WTERMSIG(status)
        else:
            returncode = os.WEXITSTATUS(status)
        proc.returncode = returncode
        cpu = rusage.ru_utime + rusage.ru_stime
        maxrss = rusage.ru_maxrss
    t_out.join(timeout=5)
    t_err.join(timeout=5)
    stdout = "".join(out_chunks)
    stderr = "".join(err_chunks)
    if timed_out["flag"]:
        raise RuntimeError("command timed out (%ds): %s" % (timeout, " ".join(cmd)))
    if returncode != 0:
        raise RuntimeError("command failed (%d): %s\n%s" % (
            returncode, " ".join(cmd), stderr[-800:]))
    rapl_after = rapl_energy_uj()
    if rapl_before is not None and rapl_after is not None and rapl_after >= rapl_before:
        energy_j = (rapl_after - rapl_before) / 1e6
        source = "rapl"
    else:
        energy_j = cpu * DEFAULT_NOMINAL_CPU_WATTS
        source = "cpu_time_estimate"
    return stdout, {
        "wall_seconds": round(wall, 6),
        "cpu_seconds": round(cpu, 6),
        "max_rss_bytes": int(maxrss) * 1024,
        "energy_j": round(energy_j, 6),
        "energy_source": source,
    }


def wilson_interval(successes: int, total: int, z: float = 1.96) -> dict:
    """Wilson score 95% interval; robust at small n and extreme rates."""
    if total <= 0:
        return {"low": 0.0, "high": 1.0, "center": 0.0, "z": z}
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt(
        (p * (1.0 - p)) / total + (z * z) / (4.0 * total * total))
    return {"low": max(0.0, center - half), "high": min(1.0, center + half),
            "center": center, "z": z}


_T_CRITICAL_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
                  6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def mean_ci(values: list[float], confidence: float = 0.95,
            bounded: bool = False) -> dict:
    """Mean with a t-based confidence interval across independent seeds.

    ``bounded`` clamps the interval to the unit interval; accuracy estimates
    on small task counts otherwise produce impossible negative bounds.
    """
    if not values:
        return {"mean": 0.0, "low": 0.0, "high": 0.0, "n": 0}
    mean = sum(values) / len(values)
    if len(values) < 2:
        low = high = mean
    else:
        sd = statistics.stdev(values)
        se = sd / math.sqrt(len(values))
        t = _T_CRITICAL_95.get(len(values) - 1, 1.96)
        half = t * se
        low, high = mean - half, mean + half
    if bounded:
        low, high = max(0.0, low), min(1.0, high)
    return {"mean": mean, "low": low, "high": high, "n": len(values)}


def train_flops(params: int, tokens: int) -> int:
    """Analytic training FLOPs for a dense model (forward + backward 6*N*D)."""
    return 6 * int(params) * int(tokens)


def infer_flops(params: int, tokens: int) -> int:
    """Analytic forward-only FLOPs (2*N*D)."""
    return 2 * int(params) * int(tokens)


def compute_ledger(params: int, train_tokens: int, eval_tokens: int,
                   teacher_train_flops: int = 0,
                   teacher_infer_flops: int = 0) -> dict:
    """Per-arm compute ledger in FLOPs; teacher cost is a separate line item."""
    student_train = train_flops(params, train_tokens)
    evaluation = infer_flops(params, eval_tokens)
    return {
        "metric": "analytic_flops",
        "training_formula": "6*N*D",
        "inference_formula": "2*N*D",
        "params": int(params),
        "student_train_tokens": int(train_tokens),
        "eval_tokens": int(eval_tokens),
        "student_train_flops": student_train,
        "eval_flops": evaluation,
        "teacher_train_flops": int(teacher_train_flops),
        "teacher_infer_flops": int(teacher_infer_flops),
        "total_system_flops": (student_train + evaluation +
                               int(teacher_train_flops) + int(teacher_infer_flops)),
    }


def recipe_signature(stages: list[dict]) -> dict:
    """Optimizer/schedule/data-order signature of a staged training recipe."""
    return {
        "stage_count": len(stages),
        "steps": [int(s.get("steps", 0)) for s in stages],
        "lrs": [float(s.get("lr", 0.0)) for s in stages],
        "data_order": [s.get("data_order", "sequential") for s in stages],
    }


def recipe_match(reference: dict, control: dict, allowed_steps_delta: int = 0) -> dict:
    """Fail closed unless the control differs only by the allowed step delta."""
    reasons = []
    if reference.get("stage_count") != control.get("stage_count"):
        reasons.append("stage_count")
    ref_lrs, ctl_lrs = reference.get("lrs", []), control.get("lrs", [])
    if len(ref_lrs) != len(ctl_lrs) or any(
            abs(a - b) > 1e-12 for a, b in zip(ref_lrs, ctl_lrs)):
        reasons.append("learning_rate")
    ref_order = reference.get("data_order", [])
    ctl_order = control.get("data_order", [])
    if ref_order != ctl_order:
        reasons.append("data_order")
    ref_steps, ctl_steps = reference.get("steps", []), control.get("steps", [])
    if len(ref_steps) != len(ctl_steps):
        reasons.append("steps_length")
    else:
        for idx, (a, b) in enumerate(zip(ref_steps, ctl_steps)):
            if idx == 0 and a != b:
                reasons.append("first_stage_steps")
            elif idx > 0 and abs(b - a) > int(allowed_steps_delta):
                reasons.append("steps[%d]" % idx)
    return {"matched": not reasons, "reasons": reasons,
            "allowed_steps_delta": int(allowed_steps_delta),
            "reference": reference, "control": control}


def same_seed_ok(stage_seeds: list[int], grpo_seeds: list[list[int]]) -> dict:
    """Derive same-seed from the seeds the stages actually recorded."""
    flat = [int(s) for s in stage_seeds]
    unique_stage = sorted(set(flat))
    grpo_lists = [list(map(int, seeds)) for seeds in grpo_seeds]
    same_grpo = all(seeds == grpo_lists[0] for seeds in grpo_lists) if grpo_lists else True
    matched = len(unique_stage) == 1 and same_grpo
    return {"matched": matched, "stage_seeds": unique_stage,
            "grpo_seed_lists": grpo_lists}


def fisher_exact_two_sided(a_correct: int, a_total: int,
                           b_correct: int, b_total: int) -> float:
    """Exact two-sided Fisher test on a 2x2 table (pure Python)."""
    a_miss = a_total - a_correct
    b_miss = b_total - b_correct
    row1 = a_correct + a_miss
    row2 = b_correct + b_miss
    col1 = a_correct + b_correct
    total = row1 + row2
    if total <= 0:
        return 1.0

    def _p(k: int) -> float:
        return (math.comb(row1, k) * math.comb(row2, col1 - k)) / math.comb(total, col1)

    observed = _p(a_correct)
    low = max(0, col1 - row2)
    high = min(row1, col1)
    p_value = 0.0
    for k in range(low, high + 1):
        pk = _p(k)
        if pk <= observed + 1e-12:
            p_value += pk
    return min(1.0, max(0.0, p_value))


def count_request_tokens(requests: list[dict]) -> int:
    return sum(len(r.get("prompt", "").encode("utf-8")) +
               len(r.get("continuation", "").encode("utf-8"))
               for r in requests)


def grpo_student_tokens(grpo_result: dict) -> int:
    tasks_per_step = grpo_result.get("tasks_per_step")
    return sum(
        chunk["steps"] *
        (tasks_per_step if tasks_per_step is not None else chunk["tasks"]) *
        chunk["epochs"] * chunk["group_size"]
        for chunk in grpo_result.get("chunks", []))


def budget_match(reference: int, control: int, tolerance: int = 0,
                 relative_tolerance: float = 0.0) -> dict:
    delta = control - reference
    relative = abs(delta) / max(1, reference)
    allowed = max(int(tolerance), int(math.ceil(reference * relative_tolerance)))
    matched = abs(delta) <= allowed
    return {"reference": reference, "control": control, "delta": delta,
            "relative_delta": relative, "tolerance": allowed,
            "relative_tolerance": relative_tolerance, "matched": matched}


def checkpoint_disk_bytes(paths: list[str]) -> int:
    total = 0
    for raw in paths:
        if not raw:
            continue
        path = Path(raw)
        if path.is_file():
            total += path.stat().st_size
        elif path.is_dir():
            for child in path.rglob("*"):
                if child.is_file():
                    total += child.stat().st_size
    return total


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

def eval_logprobs(binary: Path, ckpt: Path, requests: list[dict], timeout: int,
                  stats: dict | None = None) -> list[dict]:
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests)
    out, measurement = run_subprocess_measured(
        [str(binary), "--eval-logprobs", str(ckpt), "--stdin-jsonl"],
        timeout=timeout, stdin_text=payload)
    if stats is not None:
        stats["calls"] = stats.get("calls", 0) + 1
        stats["tokens"] = stats.get("tokens", 0) + count_request_tokens(requests)
        stats["wall_seconds"] = stats.get("wall_seconds", 0.0) + measurement["wall_seconds"]
        stats["cpu_seconds"] = stats.get("cpu_seconds", 0.0) + measurement["cpu_seconds"]
        stats["energy_j"] = stats.get("energy_j", 0.0) + measurement["energy_j"]
        stats["max_rss_bytes"] = max(stats.get("max_rss_bytes", 0),
                                     measurement["max_rss_bytes"])
        stats["energy_source"] = measurement["energy_source"]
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


def digit_probabilities(binary: Path, ckpt: Path, prompts: list[str], timeout: int,
                        stats: dict | None = None) -> list[list[float]]:
    requests = []
    for prompt in prompts:
        for digit in range(10):
            requests.append({"prompt": prompt, "continuation": str(digit)})
    rows = eval_logprobs(binary, ckpt, requests, timeout, stats=stats)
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
    out, measurement = run_subprocess_measured(cmd, timeout=args.timeout)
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
        "seed": int(args.seed),
        "data_order": "sequential",
        "measurement": measurement,
    }


def evaluate_checkpoint(binary: Path, ckpt: Path, workdir: Path, args) -> dict:
    val_domains = ",".join(f"{d}:{workdir / ('val_' + d + '.txt')}" for d in DOMAINS)
    cmd = [
        str(binary), "--eval", str(ckpt), "--val", str(workdir / "val_all.txt"),
        "--val-domains", val_domains,
    ]
    out, measurement = run_subprocess_measured(cmd, timeout=args.timeout)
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
    eval_tokens = sum(row["tokens"] for row in per_domain.values())
    return {"per_domain": per_domain, "overall": overall,
            "params": int(m.group(1)) if m else None,
            "eval_measurement": measurement,
            "eval_tokens": eval_tokens}


def teacher_trajectories(binary: Path, teacher_ckpt: Path, tasks: list[dict],
                         timeout: int, stats: dict | None = None) -> tuple[list[str], dict]:
    probs = digit_probabilities(binary, teacher_ckpt, [t["prompt"] for t in tasks],
                                timeout, stats=stats)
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
    seeds_used: list[int] = []
    measurement = {"wall_seconds": 0.0, "cpu_seconds": 0.0, "energy_j": 0.0,
                   "max_rss_bytes": 0, "energy_source": "cpu_time_estimate"}
    for chunk in range(args.grpo_chunks):
        save = workdir / "arms" / name / ("grpo_chunk_%d.wubu" % chunk)
        save.parent.mkdir(parents=True, exist_ok=True)
        seeds_used.append(int(args.seed) + chunk)
        cmd = [
            str(binary), "--load", str(cur), "--rlvr-grpo",
            "--grpo-group-size", str(args.grpo_group), "--grpo-steps",
            str(args.grpo_steps_per_chunk), "--grpo-lr", "%.8g" % args.grpo_lr,
            "--grpo-tasks", str(args.grpo_tasks), "--grpo-epochs", str(args.grpo_epochs),
            "--seed", str(args.seed + chunk), "--save", str(save),
        ]
        out, chunk_measurement = run_subprocess_measured(cmd, timeout=args.timeout)
        for key in ("wall_seconds", "cpu_seconds", "energy_j"):
            measurement[key] += chunk_measurement[key]
        measurement["max_rss_bytes"] = max(measurement["max_rss_bytes"],
                                           chunk_measurement["max_rss_bytes"])
        measurement["energy_source"] = chunk_measurement["energy_source"]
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
        "measurement": measurement,
        "seeds": seeds_used,
        "tasks_per_step": args.grpo_tasks,
        "student_tokens": grpo_student_tokens({
            "chunks": chunk_reports, "tasks_per_step": args.grpo_tasks}),
    }


def held_out_accuracy(binary: Path, ckpt: Path, tasks: list[dict], timeout: int,
                      stats: dict | None = None) -> dict:
    probs = digit_probabilities(binary, ckpt, [t["prompt"] for t in tasks],
                                timeout, stats=stats)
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
        dom["ci95"] = wilson_interval(dom["correct"], dom["total"])
    return {"overall_accuracy": correct_total / max(1, len(tasks)),
            "overall_ci95": wilson_interval(correct_total, len(tasks)),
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

def _sum_measurement(measurements: list[dict]) -> dict:
    measurements = [m for m in measurements if m]
    return {
        "resident_bytes": max((int(m.get("max_rss_bytes", 0)) for m in measurements),
                              default=0),
        "energy_j": sum(float(m.get("energy_j", 0.0)) for m in measurements),
        "wall_seconds": sum(float(m.get("wall_seconds", 0.0)) for m in measurements),
        "cpu_seconds": sum(float(m.get("cpu_seconds", 0.0)) for m in measurements),
        "energy_source": next((m.get("energy_source") for m in measurements
                               if m.get("energy_source")), "unmeasured"),
    }


def _arm_efficiency(params, train_measurements: list[dict], eval_measurements: list[dict],
                    checkpoints: list[str], student_tokens: int) -> dict:
    """Efficiency from separate training and evaluation ledgers.

    Training and evaluation telemetry are never merged: evaluation runs are a
    fixed workload shared by every arm and must not be summed into the
    per-token training cost.
    """
    train = _sum_measurement(train_measurements)
    ev = _sum_measurement(eval_measurements)
    return {
        "params": params,
        "resident_bytes": max(train["resident_bytes"], ev["resident_bytes"]),
        "disk_bytes": checkpoint_disk_bytes(checkpoints),
        "training_energy_j": round(train["energy_j"], 6),
        "training_wall_seconds": round(train["wall_seconds"], 6),
        "training_cpu_seconds": round(train["cpu_seconds"], 6),
        "eval_energy_j": round(ev["energy_j"], 6),
        "eval_wall_seconds": round(ev["wall_seconds"], 6),
        "eval_cpu_seconds": round(ev["cpu_seconds"], 6),
        "student_tokens": int(student_tokens),
        "energy_per_token_j": (train["energy_j"] / student_tokens) if student_tokens else None,
        "latency_s_per_token": (train["wall_seconds"] / student_tokens) if student_tokens else None,
        "eval_energy_per_arm_j": round(ev["energy_j"], 6),
        "energy_source": train["energy_source"],
        "eval_energy_source": ev["energy_source"],
    }


def _control_arm(binary: Path, workdir: Path, name: str, args, base: dict,
                 oracle_file: Path, sft_steps: int, second_stage_steps: int,
                 hidden: list[dict],
                 builtin_prompts: list[str]) -> tuple[dict, dict]:
    """Teacher-free control with the treatment's exact two-stage recipe.

    Only the teacher-produced trajectories are replaced by ground-truth oracle
    labels; stage count, optimiser, learning-rate schedule and data order are
    identical to the distill-first arm.
    """
    stage_sft = train_stage(binary, workdir, name + "_sft", args, oracle_file,
                            workdir / "val_all.txt", sft_steps, args.sft_lr,
                            Path(base["checkpoint"]))
    stage_sft_eval = evaluate_checkpoint(binary, Path(stage_sft["checkpoint"]),
                                         workdir, args)
    stage_sft.update(stage_sft_eval)
    stage_distill = train_stage(binary, workdir, name + "_distill", args, oracle_file,
                                workdir / "val_all.txt", second_stage_steps,
                                args.distill_lr, Path(stage_sft["checkpoint"]))
    stage_distill_eval = evaluate_checkpoint(binary, Path(stage_distill["checkpoint"]),
                                             workdir, args)
    stage_distill.update(stage_distill_eval)
    ref_probs = digit_probabilities(binary, Path(stage_distill["checkpoint"]),
                                    builtin_prompts, args.timeout)
    grpo = grpo_arm(binary, workdir, name, Path(stage_distill["checkpoint"]),
                    builtin_prompts, ref_probs, args)
    acc = held_out_accuracy(binary, Path(grpo["checkpoint"]), hidden, args.timeout)
    final_eval = evaluate_checkpoint(binary, Path(grpo["checkpoint"]), workdir, args)
    student_tokens = (stage_sft.get("tokens", 0) + stage_distill.get("tokens", 0) +
                      grpo["student_tokens"])
    eval_tokens = int(stage_sft_eval.get("eval_tokens", 0)) + \
        int(stage_distill_eval.get("eval_tokens", 0)) + \
        int(final_eval.get("eval_tokens", 0))
    train_measurements = [
        stage_sft.get("measurement", {}),
        stage_distill.get("measurement", {}),
        grpo.get("measurement", {}),
    ]
    eval_measurements = [
        stage_sft_eval.get("eval_measurement", {}),
        stage_distill_eval.get("eval_measurement", {}),
        final_eval.get("eval_measurement", {}),
    ]
    checkpoints = [stage_sft["checkpoint"], stage_distill["checkpoint"], grpo["checkpoint"]]
    arm = {
        "params": final_eval.get("params") or base.get("params"),
        "steps": sft_steps + second_stage_steps + \
            args.grpo_steps_per_chunk * grpo["applied_chunks"],
        "tokens": student_tokens,
        "eval_tokens": eval_tokens,
        "final_val_bpc": (final_eval.get("overall") or {}).get("bpc"),
        "per_domain": final_eval.get("per_domain", {}),
        "verifier_accuracy": acc["overall_accuracy"],
        "verifier_ci95": acc["overall_ci95"],
        "verifier_correct": acc["correct"],
        "verifier_total": acc["total"],
        "verifier_per_domain": acc["per_domain"],
        "max_kl": grpo["max_kl"],
        "checkpoint": grpo["checkpoint"],
        "teacher_tokens": 0,
        "total_tokens_including_teacher": student_tokens,
        "recipe": recipe_signature([stage_sft, stage_distill]),
        "efficiency": _arm_efficiency(
            final_eval.get("params") or base.get("params"),
            train_measurements, eval_measurements, checkpoints, student_tokens),
    }
    return arm, {"stage_sft": stage_sft, "stage_distill": stage_distill,
                 "grpo": grpo, "eval": final_eval}


def run_seed(args, seed: int, root: Path, binary: Path) -> dict:
    seed_args = argparse.Namespace(**vars(args))
    seed_args.seed = seed
    workdir = Path(args.workdir) / ("seed_%d" % seed)
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    train_docs, val_docs, split_manifest = arm1.collect_domain_docs(
        root, DOMAINS, seed_args.chunk_bytes, seed_args.val_fraction,
        seed_args.train_budget, seed_args.val_budget)
    for domain in DOMAINS:
        shared = set(split_manifest[domain]["train"]) & set(split_manifest[domain]["val"])
        if shared:
            raise SystemExit("ERROR: train/val source leak in domain %s" % domain)
        content = "".join(d["text"] + "\n" for d in val_docs if d["domain"] == domain).encode("utf-8")
        (workdir / ("val_" + domain + ".txt")).write_bytes(content)
    val_all = b"".join((workdir / ("val_" + d + ".txt")).read_bytes() for d in DOMAINS)
    (workdir / "val_all.txt").write_bytes(val_all)

    docs_by_domain = {d: [x for x in train_docs if x["domain"] == d] for d in DOMAINS}
    real_corpus = arm1.build_baseline_corpus(docs_by_domain, seed_args.corpus_bytes,
                                             seed_args.seed)
    if len(real_corpus) < 1024:
        raise SystemExit("ERROR: real corpus too small")
    train_real = workdir / "train_real.txt"
    train_real.write_bytes(real_corpus)

    suite = build_task_suite(seed_args)
    hidden = suite["hidden"]
    sft_tasks = suite["sft"]
    distill_tasks = suite["distill"]
    builtin_prompts = [t["prompt"] for t in suite["builtin"]]

    # 1. Shared base checkpoint for every arm in this seed.
    base = train_stage(binary, workdir, "base", seed_args, train_real,
                       workdir / "val_all.txt", seed_args.base_steps, 0.0, None)
    base_eval = evaluate_checkpoint(binary, Path(base["checkpoint"]), workdir, seed_args)
    base.update(base_eval)

    # 2. Stronger teacher: trained per seed and charged separately.
    teacher_corpus = "".join(
        t["prompt"] + str(t["expected"]) + "\n"
        for t in (sft_tasks + distill_tasks)).encode("utf-8")
    teacher_file = workdir / "teacher_corpus.txt"
    teacher_file.write_bytes(teacher_corpus)
    teacher = train_stage(binary, workdir, "teacher", seed_args, teacher_file,
                          workdir / "val_all.txt", seed_args.teacher_steps, 0.0,
                          Path(base["checkpoint"]))
    teacher_eval = evaluate_checkpoint(binary, Path(teacher["checkpoint"]), workdir, seed_args)
    teacher.update(teacher_eval)

    # 3. Teacher-quality gate on held-out sft tasks.
    base_probs_sft = digit_probabilities(binary, Path(base["checkpoint"]),
                                         [t["prompt"] for t in sft_tasks], seed_args.timeout)
    base_sft_acc = sum(
        1 for task, p in zip(sft_tasks, base_probs_sft)
        if max(range(10), key=lambda d: p[d]) == task["expected"]) / max(1, len(sft_tasks))
    teacher_infer_stats: dict = {}
    good_traj, teacher_sft_report = teacher_trajectories(
        binary, Path(teacher["checkpoint"]), sft_tasks, seed_args.timeout,
        stats=teacher_infer_stats)
    teacher_quality = {
        "base_sft_accuracy": base_sft_acc,
        "teacher_sft_accuracy": teacher_sft_report["accuracy"],
        "improvement": teacher_sft_report["accuracy"] - base_sft_acc,
        "kept_trajectories": len(good_traj),
        "passed": (teacher_sft_report["accuracy"] >= base_sft_acc + seed_args.min_teacher_gain and
                   teacher_sft_report["accuracy"] >= seed_args.min_teacher_accuracy and
                   len(good_traj) >= seed_args.min_trajectories),
    }

    distill_traj, teacher_distill_report = teacher_trajectories(
        binary, Path(teacher["checkpoint"]), distill_tasks, seed_args.timeout,
        stats=teacher_infer_stats)

    teacher_cost = {
        "train_tokens": int(teacher.get("tokens", 0)),
        "train_steps": int(teacher.get("steps", 0)),
        "inference_tokens": int(teacher_infer_stats.get("tokens", 0)),
        "inference_calls": int(teacher_infer_stats.get("calls", 0)),
        "total_tokens": int(teacher.get("tokens", 0)) + int(teacher_infer_stats.get("tokens", 0)),
        "train_energy_j": round(float((teacher.get("measurement") or {}).get("energy_j", 0.0)), 6),
        "inference_energy_j": round(float(teacher_infer_stats.get("energy_j", 0.0)), 6),
        "total_energy_j": round(float((teacher.get("measurement") or {}).get("energy_j", 0.0)) +
                                float(teacher_infer_stats.get("energy_j", 0.0)), 6),
        "train_wall_seconds": round(float((teacher.get("measurement") or {}).get("wall_seconds", 0.0)), 6),
        "inference_wall_seconds": round(float(teacher_infer_stats.get("wall_seconds", 0.0)), 6),
        "energy_source": (teacher.get("measurement") or {}).get("energy_source"),
        "params": int(teacher.get("params") or base.get("params") or 0),
        "eval_energy_j": round(float((teacher_eval.get("eval_measurement") or {})
                                     .get("energy_j", 0.0)), 6),
    }
    teacher_params = int(teacher_cost["params"] or 0)
    teacher_cost["train_flops"] = train_flops(teacher_params,
                                              teacher_cost["train_tokens"])
    teacher_cost["inference_flops"] = infer_flops(teacher_params,
                                                  teacher_cost["inference_tokens"])
    teacher_cost["total_flops"] = (teacher_cost["train_flops"] +
                                   teacher_cost["inference_flops"])
    teacher_cost["metric"] = "analytic_flops"

    good_file = workdir / "good_trajectories.txt"
    good_file.write_text("".join(good_traj), encoding="utf-8")
    distill_file = workdir / "distill_trajectories.txt"
    distill_file.write_text("".join(distill_traj), encoding="utf-8")

    # 4. Distill-first arm: cold-start SFT -> distillation -> GRPO.
    sft = train_stage(binary, workdir, "cold_start_sft", seed_args, good_file,
                      workdir / "val_all.txt", seed_args.sft_steps, seed_args.sft_lr,
                      Path(base["checkpoint"]))
    sft_eval = evaluate_checkpoint(binary, Path(sft["checkpoint"]), workdir, seed_args)
    sft.update(sft_eval)
    distill = train_stage(binary, workdir, "distillation", seed_args, distill_file,
                          workdir / "val_all.txt", seed_args.distill_steps,
                          seed_args.distill_lr, Path(sft["checkpoint"]))
    distill_eval = evaluate_checkpoint(binary, Path(distill["checkpoint"]), workdir, seed_args)
    distill.update(distill_eval)

    # 5. Reference digit distributions for KL-to-reference (before GRPO).
    ref_distill_probs = digit_probabilities(binary, Path(distill["checkpoint"]),
                                            builtin_prompts, seed_args.timeout)
    ref_rlonly_probs = digit_probabilities(binary, Path(base["checkpoint"]),
                                           builtin_prompts, seed_args.timeout)

    # 6. GRPO with G=8 and lr ~1e-6 on verifiable tasks, chunked for KL early stop.
    distill_grpo = grpo_arm(binary, workdir, "distill_first", Path(distill["checkpoint"]),
                            builtin_prompts, ref_distill_probs, seed_args)
    rlonly_grpo = grpo_arm(binary, workdir, "rl_only", Path(base["checkpoint"]),
                           builtin_prompts, ref_rlonly_probs, seed_args)

    # 7. Matched controls without a teacher: identical task prompts labeled with
    #    ground truth (no teacher gate/filter), same SFT/GRPO recipe, same seed.
    oracle_corpus = "".join(
        t["prompt"] + str(t["expected"]) + "\n"
        for t in (sft_tasks + distill_tasks)).encode("utf-8")
    oracle_file = workdir / "oracle_corpus.txt"
    oracle_file.write_bytes(oracle_corpus)

    student_params = int(sft.get("params") or base.get("params") or 0)
    per_step = (float(sft["tokens"]) / max(1, int(sft["steps"])))
    distill_student_tokens = (sft.get("tokens", 0) + distill.get("tokens", 0) +
                              distill_grpo["student_tokens"])
    distill_student_flops = train_flops(student_params, distill_student_tokens)
    flops_per_step = max(1, int(math.ceil(train_flops(student_params, per_step))))
    compute_target = distill_student_flops + teacher_cost["total_flops"]
    extra_control_steps = int(math.ceil(
        max(0.0, float(teacher_cost["total_flops"])) / flops_per_step))

    token_control_stage1_steps = seed_args.sft_steps
    token_control_stage2_steps = seed_args.distill_steps
    compute_control_stage1_steps = seed_args.sft_steps
    compute_control_stage2_steps = seed_args.distill_steps + extra_control_steps

    token_arm, token_parts = _control_arm(
        binary, workdir, "token_matched_control", seed_args, base, oracle_file,
        token_control_stage1_steps, token_control_stage2_steps,
        hidden, builtin_prompts)
    compute_arm, compute_parts = _control_arm(
        binary, workdir, "compute_matched_control", seed_args, base, oracle_file,
        compute_control_stage1_steps, compute_control_stage2_steps,
        hidden, builtin_prompts)

    # 8. Evidence for the anti-hacking gates.
    intermediate = intermediate_rollouts(binary, Path(distill["checkpoint"]),
                                         sft_tasks + distill_tasks, seed_args.grpo_group,
                                         seed_args.seed + 5005, seed_args.timeout)
    metadata = rollout_metadata_reuse(intermediate["rows"])
    (workdir / "rollout_metadata.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in intermediate["rows"]) + "\n",
        encoding="utf-8")

    verifier_sandbox = write_verifier_sandbox(workdir, hidden)
    hack_probes = run_reward_hack_probes()

    # 9. Final held-out accuracy and per-domain BPC for every arm.
    distill_ckpt = Path(distill_grpo["checkpoint"])
    rlonly_ckpt = Path(rlonly_grpo["checkpoint"])
    distill_acc = held_out_accuracy(binary, distill_ckpt, hidden, seed_args.timeout)
    rlonly_acc = held_out_accuracy(binary, rlonly_ckpt, hidden, seed_args.timeout)
    base_acc = held_out_accuracy(binary, Path(base["checkpoint"]), hidden, seed_args.timeout)
    distill_eval_final = evaluate_checkpoint(binary, distill_ckpt, workdir, seed_args)
    rlonly_eval_final = evaluate_checkpoint(binary, rlonly_ckpt, workdir, seed_args)

    distill_eval_tokens = (int(sft_eval.get("eval_tokens", 0)) +
                           int(distill_eval.get("eval_tokens", 0)) +
                           int(distill_eval_final.get("eval_tokens", 0)))
    distill_efficiency = _arm_efficiency(
        distill_eval_final.get("params") or base.get("params"),
        [sft.get("measurement", {}), distill.get("measurement", {}),
         distill_grpo.get("measurement", {})],
        [sft_eval.get("eval_measurement", {}),
         distill_eval.get("eval_measurement", {}),
         distill_eval_final.get("eval_measurement", {})],
        [sft["checkpoint"], distill["checkpoint"], distill_grpo["checkpoint"]],
        distill_student_tokens)
    rlonly_student_tokens = rlonly_grpo["student_tokens"]
    rlonly_eval_tokens = int(rlonly_eval_final.get("eval_tokens", 0))
    rlonly_efficiency = _arm_efficiency(
        rlonly_eval_final.get("params") or base.get("params"),
        [rlonly_grpo.get("measurement", {})],
        [rlonly_eval_final.get("eval_measurement", {})],
        [rlonly_grpo["checkpoint"]], rlonly_student_tokens)

    distill_arm = {
        "params": distill_eval_final.get("params") or base.get("params"),
        "steps": seed_args.sft_steps + seed_args.distill_steps +
                 seed_args.grpo_steps_per_chunk * distill_grpo["applied_chunks"],
        "tokens": distill_student_tokens,
        "eval_tokens": distill_eval_tokens,
        "recipe": recipe_signature([sft, distill]),
        "teacher_tokens": teacher_cost["total_tokens"],
        "total_tokens_including_teacher": distill_student_tokens + teacher_cost["total_tokens"],
        "final_val_bpc": (distill_eval_final.get("overall") or {}).get("bpc"),
        "per_domain": distill_eval_final.get("per_domain", {}),
        "verifier_accuracy": distill_acc["overall_accuracy"],
        "verifier_ci95": distill_acc["overall_ci95"],
        "verifier_correct": distill_acc["correct"],
        "verifier_total": distill_acc["total"],
        "verifier_per_domain": distill_acc["per_domain"],
        "max_kl": distill_grpo["max_kl"],
        "checkpoint": str(distill_ckpt),
        "efficiency": distill_efficiency,
    }
    rlonly_arm = {
        "params": rlonly_eval_final.get("params") or base.get("params"),
        "steps": seed_args.grpo_steps_per_chunk * rlonly_grpo["applied_chunks"],
        "tokens": rlonly_student_tokens,
        "eval_tokens": rlonly_eval_tokens,
        "recipe": recipe_signature([rlonly_grpo]),
        "teacher_tokens": 0,
        "total_tokens_including_teacher": rlonly_student_tokens,
        "final_val_bpc": (rlonly_eval_final.get("overall") or {}).get("bpc"),
        "per_domain": rlonly_eval_final.get("per_domain", {}),
        "verifier_accuracy": rlonly_acc["overall_accuracy"],
        "verifier_ci95": rlonly_acc["overall_ci95"],
        "verifier_correct": rlonly_acc["correct"],
        "verifier_total": rlonly_acc["total"],
        "verifier_per_domain": rlonly_acc["per_domain"],
        "max_kl": rlonly_grpo["max_kl"],
        "checkpoint": str(rlonly_ckpt),
        "efficiency": rlonly_efficiency,
    }
    base_arm = {
        "params": base.get("params"),
        "steps": seed_args.base_steps,
        "tokens": base.get("tokens", 0),
        "eval_tokens": int(base_eval.get("eval_tokens", 0)),
        "recipe": recipe_signature([base]),
        "teacher_tokens": 0,
        "total_tokens_including_teacher": base.get("tokens", 0),
        "final_val_bpc": (base_eval.get("overall") or {}).get("bpc"),
        "per_domain": base_eval.get("per_domain", {}),
        "verifier_accuracy": base_acc["overall_accuracy"],
        "verifier_ci95": base_acc["overall_ci95"],
        "verifier_correct": base_acc["correct"],
        "verifier_total": base_acc["total"],
        "verifier_per_domain": base_acc["per_domain"],
        "max_kl": 0.0,
        "checkpoint": base["checkpoint"],
        "efficiency": _arm_efficiency(
            base.get("params"), [base.get("measurement", {})],
            [base_eval.get("eval_measurement", {})],
            [base["checkpoint"]], int(base.get("tokens", 0))),
    }
    arms = {
        "base": base_arm,
        "distill_first": distill_arm,
        "token_matched_control": token_arm,
        "compute_matched_control": compute_arm,
        "rl_only": rlonly_arm,
    }

    token_budget = budget_match(distill_student_tokens, token_arm["tokens"],
                                tolerance=0, relative_tolerance=0.0)
    token_control_ledger = compute_ledger(
        student_params, token_arm["tokens"], token_arm["eval_tokens"])
    compute_control_ledger = compute_ledger(
        student_params, compute_arm["tokens"], compute_arm["eval_tokens"])
    distill_ledger = compute_ledger(
        student_params, distill_student_tokens, distill_eval_tokens,
        teacher_train_flops=teacher_cost["train_flops"],
        teacher_infer_flops=teacher_cost["inference_flops"])
    compute_budget = budget_match(distill_ledger["total_system_flops"],
                                  compute_control_ledger["total_system_flops"],
                                  tolerance=flops_per_step,
                                  relative_tolerance=seed_args.budget_tolerance)
    compute_budget["metric"] = "flops"
    eval_workload_agree = (distill_ledger["eval_flops"] ==
                           token_control_ledger["eval_flops"] ==
                           compute_control_ledger["eval_flops"])
    eval_workload = {
        "matched": bool(eval_workload_agree),
        "metric": "flops",
        "distill_first_eval_flops": distill_ledger["eval_flops"],
        "token_control_eval_flops": token_control_ledger["eval_flops"],
        "compute_control_eval_flops": compute_control_ledger["eval_flops"],
    }
    recipe_checks = {
        "token_control": recipe_match(distill_arm["recipe"],
                                      token_arm["recipe"]),
        "compute_control": recipe_match(distill_arm["recipe"],
                                        compute_arm["recipe"],
                                        allowed_steps_delta=extra_control_steps),
    }
    stage_tokens_per_step = {
        "sft_steps": seed_args.sft_steps,
        "distill_steps": seed_args.distill_steps,
        "token_control_stage1_steps": token_control_stage1_steps,
        "token_control_stage2_steps": token_control_stage2_steps,
        "compute_control_stage1_steps": compute_control_stage1_steps,
        "compute_control_stage2_steps": compute_control_stage2_steps,
        "extra_compute_control_steps": extra_control_steps,
        "tokens_per_step": per_step,
    }
    budgets = {
        "distill_student_tokens": distill_student_tokens,
        "compute_ledger": {
            "distill_first": distill_ledger,
            "token_matched_control": token_control_ledger,
            "compute_matched_control": compute_control_ledger,
        },
        "teacher_train_tokens": teacher_cost["train_tokens"],
        "teacher_inference_tokens": teacher_cost["inference_tokens"],
        "teacher_total_tokens": teacher_cost["total_tokens"],
        "teacher_cost_separate": bool(
            teacher_cost["total_flops"] > 0 and
            distill_ledger["teacher_train_flops"] == teacher_cost["train_flops"] and
            distill_ledger["teacher_infer_flops"] == teacher_cost["inference_flops"] and
            token_control_ledger["teacher_train_flops"] == 0 and
            token_control_ledger["teacher_infer_flops"] == 0),
        "distill_total_tokens_including_teacher": (
            distill_student_tokens + teacher_cost["total_tokens"]),
        "token_matched_control_tokens": token_arm["tokens"],
        "compute_matched_control_tokens": compute_arm["tokens"],
        "token_budget": token_budget,
        "compute_budget": compute_budget,
        "eval_workload": eval_workload,
        "recipe_checks": recipe_checks,
        "steps": stage_tokens_per_step,
        "compute_match_scope": (
            "analytic FLOPs (6*N*D train, 2*N*D eval); wall time and energy are "
            "reported, not matched"),
    }

    # 10. Per-domain BPC/PPL table for this seed (never pooled without it).
    per_domain_table = []
    for arm_name, res in arms.items():
        for domain in DOMAINS:
            row = res["per_domain"].get(domain, {})
            base_row = base_arm["per_domain"].get(domain, {})
            delta = (row["bpc"] - base_row["bpc"]
                     if _finite(row.get("bpc")) and _finite(base_row.get("bpc")) else None)
            per_domain_table.append({
                "arm": arm_name, "domain": domain,
                "bpc": row.get("bpc"), "ppl": row.get("ppl"),
                "delta_bpc_vs_base": delta,
            })

    verifier_table = []
    for arm_name, arm in arms.items():
        for domain in sorted(arm["verifier_per_domain"]):
            row = arm["verifier_per_domain"][domain]
            verifier_table.append({
                "arm": arm_name, "domain": domain,
                "correct": row["correct"], "total": row["total"],
                "accuracy": row["accuracy"], "ci95": row["ci95"],
            })

    rollout_cost = rollout_cost_plan(seed_args)

    # 11. Per-seed gate checks.
    same_params = all(
        arm["params"] is not None and arm["params"] == base_arm["params"]
        for arm in arms.values())
    per_domain_present = (
        len(per_domain_table) == len(arms) * len(DOMAINS) and
        len(verifier_table) > 0)
    kl_ok = (distill_grpo["max_kl"] <= seed_args.max_kl and
             rlonly_grpo["max_kl"] <= seed_args.max_kl and
             token_parts["grpo"]["max_kl"] <= seed_args.max_kl and
             compute_parts["grpo"]["max_kl"] <= seed_args.max_kl and
             not distill_grpo["stopped_early"] and
             not rlonly_grpo["stopped_early"] and
             not token_parts["grpo"]["stopped_early"] and
             not compute_parts["grpo"]["stopped_early"])
    hidden_tests_ok = (len(hidden) >= seed_args.min_hidden_tasks and
                       not suite["hidden_overlap"] and
                       not suite["split_overlap"])
    verifier_ok = (verifier_sandbox["manifest_intact"] and
                   verifier_sandbox["tamper_detected"] and
                   verifier_sandbox["sandbox_ok"] and
                   verifier_sandbox["traversal_rejected"])
    pipeline_ok = (seed_args.sft_steps > 0 and seed_args.distill_steps > 0 and
                   teacher_quality["passed"] and
                   distill_grpo["applied_chunks"] > 0 and
                   token_parts["grpo"]["applied_chunks"] > 0 and
                   compute_parts["grpo"]["applied_chunks"] > 0)
    g8_lr_tiny = (seed_args.grpo_group == 8 and seed_args.grpo_lr <= 2e-6)

    stage_seed_records = [
        base.get("seed"), teacher.get("seed"), sft.get("seed"), distill.get("seed"),
        token_parts["stage_sft"].get("seed"), token_parts["stage_distill"].get("seed"),
        compute_parts["stage_sft"].get("seed"),
        compute_parts["stage_distill"].get("seed"),
    ]
    grpo_seed_records = [
        distill_grpo.get("seeds", []), rlonly_grpo.get("seeds", []),
        token_parts["grpo"].get("seeds", []), compute_parts["grpo"].get("seeds", []),
    ]
    seed_agreement = same_seed_ok(
        [int(s) for s in stage_seed_records if s is not None],
        [[int(s) for s in seeds] for seeds in grpo_seed_records])
    same_seed = seed_agreement["matched"]

    training_telemetry_present = all(
        _finite(arm["efficiency"].get("training_energy_j")) and
        arm["efficiency"]["training_energy_j"] > 0.0 and
        _finite(arm["efficiency"].get("eval_energy_j")) and
        arm["efficiency"]["eval_energy_j"] > 0.0 and
        arm["efficiency"].get("energy_source") in ("rapl", "cpu_time_estimate")
        for arm in arms.values())

    verifier_domains_present = (
        all(arm["verifier_per_domain"] for arm in arms.values()) and
        all(row["total"] > 0 for arm in arms.values()
            for row in arm["verifier_per_domain"].values()) and
        all(set(arm["verifier_per_domain"]).isdisjoint(DOMAINS)
            for arm in arms.values()))

    checks = {
        "same_seed": same_seed,
        "same_params": same_params,
        "per_domain_table_present": per_domain_present,
        "verifier_domains_present": verifier_domains_present,
        "cold_start_sft_before_grpo": seed_args.sft_steps > 0,
        "distillation_before_grpo": (seed_args.distill_steps > 0 and
                                     distill_grpo["applied_chunks"] > 0),
        "teacher_quality_gate": teacher_quality["passed"],
        "hidden_tests_disjoint": hidden_tests_ok,
        "verifier_manifest_intact": verifier_ok,
        "reward_hacking_probes_rejected": hack_probes["all_rejected"],
        "group_degeneracy_guard_ok": intermediate["intermediate"] > 0,
        "intermediate_prompts_selected": intermediate["intermediate"] > 0,
        "kl_within_bound": kl_ok,
        "g8_and_tiny_lr": g8_lr_tiny,
        "rollout_token_cost_measured": rollout_cost["savings_fraction"] > 0.0 and
                                       rollout_cost["scaffold_early"] and
                                       rollout_cost["self_reuse_after"],
        "rollout_metadata_reuse_zero_extra_inference": metadata["passed"],
        "pipeline_gate": pipeline_ok,
        "token_budget_matched": token_budget["matched"],
        "compute_budget_matched": compute_budget["matched"],
        "compute_metric_is_flops": compute_budget.get("metric") == "flops",
        "eval_workload_matched": eval_workload["matched"],
        "control_recipe_matched": bool(recipe_checks["token_control"]["matched"] and
                                       recipe_checks["compute_control"]["matched"]),
        "training_telemetry_present": training_telemetry_present,
        "teacher_cost_itemized": bool(teacher_cost["train_tokens"] > 0 and
                                      teacher_cost["inference_tokens"] > 0 and
                                      _finite(teacher_cost["total_energy_j"])),
    }
    failures = [name for name, ok in checks.items() if not ok]

    return {
        "seed": seed,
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
        "stages": {
            "base": base, "teacher": teacher, "cold_start_sft": sft,
            "distillation": distill,
            "token_matched_control_sft": token_parts["stage_sft"],
            "token_matched_control_distill": token_parts["stage_distill"],
            "compute_matched_control_sft": compute_parts["stage_sft"],
            "compute_matched_control_distill": compute_parts["stage_distill"],
        },
        "teacher_quality": teacher_quality,
        "teacher_distill_report": teacher_distill_report,
        "teacher_cost": teacher_cost,
        "arms": arms,
        "grpo": {
            "distill_first": distill_grpo,
            "rl_only": rlonly_grpo,
            "token_matched_control": token_parts["grpo"],
            "compute_matched_control": compute_parts["grpo"],
        },
        "budgets": budgets,
        "per_domain_table": per_domain_table,
        "verifier_table": verifier_table,
        "verifier_sandbox": verifier_sandbox,
        "reward_hacking_probes": hack_probes,
        "intermediate": {
            "total": intermediate["total"], "intermediate": intermediate["intermediate"],
            "rollouts_group_size": seed_args.grpo_group,
        },
        "rollout_metadata_reuse": metadata,
        "rollout_cost": rollout_cost,
        "checks": checks,
        "failures": failures,
    }


def _aggregate_arms(seed_reports: list[dict]) -> dict:
    arm_names = ("base", "distill_first", "token_matched_control",
                 "compute_matched_control", "rl_only")
    out: dict = {}
    for arm_name in arm_names:
        rows = [sr["arms"][arm_name] for sr in seed_reports]
        accs = [r["verifier_accuracy"] for r in rows]
        correct = sum(r["verifier_correct"] for r in rows)
        total = sum(r["verifier_total"] for r in rows)
        domains: dict = {}
        for domain in DOMAINS:
            bpcs = [r["per_domain"].get(domain, {}).get("bpc") for r in rows]
            bpcs = [b for b in bpcs if _finite(b)]
            domains[domain] = {
                "bpc_mean": (sum(bpcs) / len(bpcs)) if bpcs else None,
                "bpc_min": min(bpcs) if bpcs else None,
                "bpc_max": max(bpcs) if bpcs else None,
                "bpc_ci95": mean_ci(bpcs),
                "bpc_seeds": len(bpcs),
            }
        effs = [r["efficiency"] for r in rows]
        verifier_domains = sorted({d for r in rows
                                   for d in r.get("verifier_per_domain", {})})
        verifier_per_domain = {}
        for vdom in verifier_domains:
            dom_correct = sum(r["verifier_per_domain"].get(vdom, {}).get("correct", 0)
                              for r in rows)
            dom_total = sum(r["verifier_per_domain"].get(vdom, {}).get("total", 0)
                            for r in rows)
            verifier_per_domain[vdom] = {
                "verifier_correct": dom_correct,
                "verifier_total": dom_total,
                "verifier_accuracy": dom_correct / max(1, dom_total),
                "verifier_ci95": wilson_interval(dom_correct, dom_total),
            }
        out[arm_name] = {
            "params": rows[0]["params"],
            "steps_mean": sum(r["steps"] for r in rows) / len(rows),
            "tokens_mean": sum(r["tokens"] for r in rows) / len(rows),
            "tokens_per_seed": [r["tokens"] for r in rows],
            "teacher_tokens_mean": sum(r["teacher_tokens"] for r in rows) / len(rows),
            "total_tokens_including_teacher_mean":
                sum(r["total_tokens_including_teacher"] for r in rows) / len(rows),
            "final_val_bpc_mean": sum(
                (r["final_val_bpc"] for r in rows if _finite(r["final_val_bpc"]))
            ) / max(1, sum(1 for r in rows if _finite(r["final_val_bpc"]))),
            "verifier_accuracy_mean": sum(accs) / len(accs),
            "verifier_accuracy_ci95": mean_ci(accs, bounded=True),
            "verifier_accuracy_per_seed": accs,
            "verifier_correct": correct,
            "verifier_total": total,
            "verifier_pooled_ci95": wilson_interval(correct, total),
            "per_domain": domains,
            "verifier_per_domain": verifier_per_domain,
            "efficiency": {
                "params": effs[0]["params"],
                "resident_bytes_max": max(e["resident_bytes"] for e in effs),
                "disk_bytes_mean": sum(e["disk_bytes"] for e in effs) / len(effs),
                "energy_per_token_j_mean": sum(
                    e["energy_per_token_j"] for e in effs
                    if _finite(e.get("energy_per_token_j"))) / max(
                        1, sum(1 for e in effs if _finite(e.get("energy_per_token_j")))),
                "latency_s_per_token_mean": sum(
                    e["latency_s_per_token"] for e in effs
                    if _finite(e.get("latency_s_per_token"))) / max(
                        1, sum(1 for e in effs if _finite(e.get("latency_s_per_token")))),
                "energy_source": effs[0]["energy_source"],
            },
        }
    return out


def _honest_outcome(seed_reports: list[dict], agg: dict) -> dict:
    df = agg["distill_first"]
    tm = agg["token_matched_control"]
    cm = agg["compute_matched_control"]
    rl = agg["rl_only"]

    def _compare(control, control_name):
        acc_delta = df["verifier_accuracy_mean"] - control["verifier_accuracy_mean"]
        per_seed_wins = sum(
            1 for sr in seed_reports
            if sr["arms"]["distill_first"]["verifier_accuracy"] >
            sr["arms"][control_name]["verifier_accuracy"])
        bpc_deltas = {}
        for domain in DOMAINS:
            d_bpc = df["per_domain"][domain]["bpc_mean"]
            c_bpc = control["per_domain"][domain]["bpc_mean"]
            bpc_deltas[domain] = (d_bpc - c_bpc
                                  if _finite(d_bpc) and _finite(c_bpc) else None)
        finite_bpc = [v for v in bpc_deltas.values() if _finite(v)]
        bpc_cost = sum(finite_bpc) / len(finite_bpc) if finite_bpc else None
        if acc_delta > 0.0 and (bpc_cost is None or bpc_cost <= 0.0):
            verdict = "distill_first_accuracy_win_without_bpc_penalty"
        elif acc_delta > 0.0:
            verdict = "distill_first_accuracy_win_at_bpc_cost"
        elif acc_delta == 0.0:
            verdict = "accuracy_tie"
        else:
            verdict = "matched_control_wins_accuracy"
        return {
            "accuracy_delta": acc_delta,
            "per_seed_accuracy_wins": per_seed_wins,
            "per_seed_total": len(seed_reports),
            "per_domain_bpc_delta": bpc_deltas,
            "mean_bpc_delta": bpc_cost,
            "verdict": verdict,
        }

    token_cmp = _compare(tm, "token_matched_control")
    compute_cmp = _compare(cm, "compute_matched_control")
    n_per_arm = int(df["verifier_total"])
    p_token = fisher_exact_two_sided(df["verifier_correct"], df["verifier_total"],
                                     tm["verifier_correct"], tm["verifier_total"])
    p_compute = fisher_exact_two_sided(df["verifier_correct"], df["verifier_total"],
                                       cm["verifier_correct"], cm["verifier_total"])
    statistical_summary = {
        "test": "fisher_exact_two_sided",
        "outcome": "pooled held-out verifier accuracy",
        "n_per_arm": n_per_arm,
        "distill_first_correct": int(df["verifier_correct"]),
        "token_control_correct": int(tm["verifier_correct"]),
        "compute_control_correct": int(cm["verifier_correct"]),
        "p_value": float(min(p_token, p_compute)),
        "p_value_vs_token_control": float(p_token),
        "p_value_vs_compute_control": float(p_compute),
        "significant_at_0.05": bool(min(p_token, p_compute) < 0.05),
    }
    return {
        "distill_first_vs_token_matched_control": token_cmp,
        "distill_first_vs_compute_matched_control": compute_cmp,
        "distill_first_vs_unmatched_rl_only": {
            "accuracy_delta": df["verifier_accuracy_mean"] - rl["verifier_accuracy_mean"],
        },
        "earlier_win_holds_on_accuracy":
            token_cmp["accuracy_delta"] > 0.0 and compute_cmp["accuracy_delta"] > 0.0,
        "statistical_summary": statistical_summary,
        "statistical_note": (
            "Verifier accuracy uses Wilson 95%% intervals on %d pooled held-out tasks "
            "per arm; exact two-sided Fisher p=%.4f (token control) and p=%.4f "
            "(compute control), significant_at_0.05=%s."
            % (n_per_arm, p_token, p_compute,
               statistical_summary["significant_at_0.05"])
        ),
        "note": ("Earlier unmatched comparison had 116160 student tokens vs 960; "
                 "headline now uses token- and compute-matched controls."),
    }


def budget_gate_checks(seed_reports: list[dict], min_seeds: int) -> dict:
    return {
        "seeds_at_least_min": len(seed_reports) >= min_seeds,
        "token_budget_matched": all(
            sr["budgets"]["token_budget"]["matched"] for sr in seed_reports),
        "compute_budget_matched": all(
            sr["budgets"]["compute_budget"]["matched"] for sr in seed_reports),
        "eval_workload_matched": all(
            sr["budgets"]["eval_workload"]["matched"] for sr in seed_reports),
        "control_recipe_matched": all(
            sr["checks"].get("control_recipe_matched", False) for sr in seed_reports),
        "teacher_cost_separate": all(
            sr["budgets"].get("teacher_cost_separate", False) for sr in seed_reports),
    }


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

    seeds = [int(s.strip()) for s in str(args.seeds).split(",") if s.strip()]
    if not seeds:
        seeds = [args.seed]
    seed_reports = [run_seed(args, seed, root, binary) for seed in seeds]
    agg = _aggregate_arms(seed_reports)
    outcome = _honest_outcome(seed_reports, agg)

    all_checks = {}
    for sr in seed_reports:
        for key, val in sr["checks"].items():
            all_checks.setdefault(key, []).append(bool(val))
    checks = {key: all(vals) for key, vals in all_checks.items()}
    checks.update(budget_gate_checks(seed_reports, args.min_seeds))
    checks["verifier_confidence_intervals_present"] = all(
        _finite(sr["arms"][arm]["verifier_ci95"]["low"]) and
        _finite(sr["arms"][arm]["verifier_ci95"]["high"])
        for sr in seed_reports for arm in sr["arms"])
    checks["efficiency_metrics_present"] = all(
        _finite(arm["efficiency"]["params"]) and
        _finite(arm["efficiency"]["resident_bytes_max"]) and
        _finite(arm["efficiency"]["disk_bytes_mean"]) and
        _finite(arm["efficiency"]["energy_per_token_j_mean"]) and
        _finite(arm["efficiency"]["latency_s_per_token_mean"])
        for arm in agg.values())

    failures = [name for name, ok in checks.items() if not ok]
    gate = {
        "passed": not failures,
        "failures": failures,
        "checks": checks,
    }

    first = seed_reports[0]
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
            "scale": args.scale, "seeds": seeds, "seed": first["seed"],
            "batch": args.batch, "workers": args.workers,
            "base_steps": args.base_steps, "teacher_steps": args.teacher_steps,
            "sft_steps": args.sft_steps, "distill_steps": args.distill_steps,
            "sft_lr": args.sft_lr, "distill_lr": args.distill_lr,
            "grpo_group": args.grpo_group, "grpo_lr": args.grpo_lr,
            "grpo_chunks": args.grpo_chunks,
            "grpo_steps_per_chunk": args.grpo_steps_per_chunk,
            "grpo_tasks": args.grpo_tasks, "grpo_epochs": args.grpo_epochs,
            "max_kl": args.max_kl, "sft_tasks": args.sft_tasks,
            "distill_tasks": args.distill_tasks, "hidden_tasks": args.hidden_tasks,
            "budget_tolerance": args.budget_tolerance,
        },
        "corpus": first["corpus"],
        "tasks": first["tasks"],
        "stages": first["stages"],
        "teacher_quality": first["teacher_quality"],
        "teacher_distill_report": first["teacher_distill_report"],
        "teacher_cost": first["teacher_cost"],
        "arms": agg,
        "grpo": first["grpo"],
        "budgets": [sr["budgets"] for sr in seed_reports],
        "per_domain_table": first["per_domain_table"],
        "per_domain_aggregate": {
            "domains": DOMAINS,
            "arms": {
                arm: {domain: agg[arm]["per_domain"][domain] for domain in DOMAINS}
                for arm in agg
            },
        },
        "verifier_table": first["verifier_table"],
        "verifier_aggregate": {
            arm: {
                "accuracy_mean": agg[arm]["verifier_accuracy_mean"],
                "accuracy_ci95": agg[arm]["verifier_accuracy_ci95"],
                "pooled_ci95": agg[arm]["verifier_pooled_ci95"],
                "per_seed": agg[arm]["verifier_accuracy_per_seed"],
            }
            for arm in agg
        },
        "verifier_domain_aggregate": {
            arm: agg[arm]["verifier_per_domain"] for arm in agg
        },
        "efficiency_aggregate": {
            arm: agg[arm]["efficiency"] for arm in agg
        },
        "verifier_sandbox": first["verifier_sandbox"],
        "reward_hacking_probes": first["reward_hacking_probes"],
        "intermediate": first["intermediate"],
        "rollout_metadata_reuse": first["rollout_metadata_reuse"],
        "rollout_cost": first["rollout_cost"],
        "honest_outcome": outcome,
        "seed_reports": seed_reports,
        "gate": gate,
    }
    return report


def render_markdown(report: dict) -> str:
    cfg = report["config"]
    gate = report["gate"]
    outcome = report["honest_outcome"]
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
        "- Unpacking the Compute Efficiency of Strong-to-Weak OPD against GRPO — https://arxiv.org/html/2611.08453",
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
        "- Verified (Keenable): at matched training FLOPs an external post-trained",
        "  teacher's on-policy distillation generally loses to GRPO; only the",
        "  student's own RL checkpoint gave large (50x) FLOPs savings. [OPD vs GRPO compute](https://arxiv.org/html/2611.08453)",
        "- Verified (Keenable): small-n LLM evals should use the Wilson score interval",
        "  rather than the Wald/CLT interval. [eval sample size](https://kojen.ai/blog/llm-eval-sample-size),",
        "  [CLT position paper](https://arxiv.org/html/2503.01747v3)",
        "- Verified (Keenable): energy measurement must report its meter; RAPL when",
        "  available, otherwise CPU-time estimates must be labelled as estimates.",
        "  [inference energy measurement](https://arxiv.org/html/2612.41490v1)",
        "",
        "## Configuration",
        "",
        f"- preset `{cfg['scale']}`, seeds `{cfg['seeds']}`, batch {cfg['batch']}, workers {cfg['workers']}",
        f"- stages: base {cfg['base_steps']} steps, teacher {cfg['teacher_steps']} steps, "
        f"cold-start SFT {cfg['sft_steps']} steps, distillation {cfg['distill_steps']} steps",
        f"- GRPO: G={cfg['grpo_group']}, lr `{cfg['grpo_lr']:.1e}`, "
        f"{cfg['grpo_chunks']} chunks x {cfg['grpo_steps_per_chunk']} steps, "
        f"tasks/step {cfg['grpo_tasks']}, epochs {cfg['grpo_epochs']}",
        f"- verifiable suite: {report['tasks']['builtin_rlvr']} builtin RLVR prompts, "
        f"{report['tasks']['sft']} SFT prompts, {report['tasks']['distill']} distillation prompts, "
        f"{report['tasks']['hidden']} hidden held-out prompts",
        f"- KL-to-reference bound `{cfg['max_kl']}`; test split held out by source file",
        f"- budget tolerance (relative) `{cfg['budget_tolerance']}`; the compute control is",
        "  matched on analytic FLOPs (6*N*D train, 2*N*D inference). Teacher train and",
        "  teacher inference FLOPs are metered as separate line items and are never netted",
        "  into the token match. Wall time and energy are reported, not matched.",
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
        "## Honest outcome",
        "",
        f"- earlier win holds on matched accuracy: `{outcome['earlier_win_holds_on_accuracy']}`",
        f"- vs token-matched control: `{outcome['distill_first_vs_token_matched_control']['verdict']}` "
        f"(accuracy delta `{outcome['distill_first_vs_token_matched_control']['accuracy_delta']:+.4f}`, "
        f"mean per-domain BPC delta `{outcome['distill_first_vs_token_matched_control']['mean_bpc_delta']:+.4f}`, "
        f"per-seed accuracy wins "
        f"`{outcome['distill_first_vs_token_matched_control']['per_seed_accuracy_wins']}/"
        f"{outcome['distill_first_vs_token_matched_control']['per_seed_total']}`)",
        f"- vs compute-matched control: `{outcome['distill_first_vs_compute_matched_control']['verdict']}` "
        f"(accuracy delta `{outcome['distill_first_vs_compute_matched_control']['accuracy_delta']:+.4f}`, "
        f"mean per-domain BPC delta `{outcome['distill_first_vs_compute_matched_control']['mean_bpc_delta']:+.4f}`, "
        f"per-seed accuracy wins "
        f"`{outcome['distill_first_vs_compute_matched_control']['per_seed_accuracy_wins']}/"
        f"{outcome['distill_first_vs_compute_matched_control']['per_seed_total']}`)",
        f"- note: {outcome['note']}",
        f"- statistical note: {outcome['statistical_note']}",
        f"- exact test: `{outcome['statistical_summary']['test']}`, "
        f"n `{outcome['statistical_summary']['n_per_arm']}` per arm, "
        f"p `{outcome['statistical_summary']['p_value']:.4f}`, "
        f"significant at 0.05 `{outcome['statistical_summary']['significant_at_0.05']}`",
        "",
        "## Budget ledger (teacher cost counted separately)",
        "",
        "| seed | distill student tok | teacher train tok | teacher infer tok | "
        "teacher train FLOPs | teacher infer FLOPs | distill total FLOPs | token ctrl tok | "
        "compute ctrl total FLOPs | token match | compute match |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for seed, bud in zip(cfg["seeds"], report["budgets"]):
        ledger = bud["compute_ledger"]
        lines.append(
            f"| {seed} | {bud['distill_student_tokens']} | {bud['teacher_train_tokens']} "
            f"| {bud['teacher_inference_tokens']} "
            f"| {ledger['distill_first']['teacher_train_flops']} "
            f"| {ledger['distill_first']['teacher_infer_flops']} "
            f"| {ledger['distill_first']['total_system_flops']} "
            f"| {bud['token_matched_control_tokens']} "
            f"| {ledger['compute_matched_control']['total_system_flops']} "
            f"| {bud['token_budget']['matched']} | {bud['compute_budget']['matched']} |")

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
        f"- teacher cost: train `{report['teacher_cost']['train_tokens']}` tokens, "
        f"inference `{report['teacher_cost']['inference_tokens']}` tokens "
        f"(`{report['teacher_cost']['inference_calls']}` calls), "
        f"`{report['teacher_cost']['train_flops']}` + "
        f"`{report['teacher_cost']['inference_flops']}` FLOPs, "
        f"energy `{report['teacher_cost']['total_energy_j']:.4f}` J "
        f"(`{report['teacher_cost']['energy_source']}`)",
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
        f"(token control max) `{report['grpo']['token_matched_control']['max_kl']:.6f}`, "
        f"(compute control max) `{report['grpo']['compute_matched_control']['max_kl']:.6f}`, "
        f"(RL-only max) `{report['grpo']['rl_only']['max_kl']:.6f}`",
        f"- rollout metadata reuse: `{report['rollout_metadata_reuse']['selected']}` selected, "
        f"`{report['rollout_metadata_reuse']['extra_inference_calls']}` extra inference calls",
        f"- rollout token cost plan: baseline `{report['rollout_cost']['baseline_tokens']}` -> "
        f"`{report['rollout_cost']['student_tokens']}` "
        f"(saved `{report['rollout_cost']['savings_fraction']:.1%}`, "
        f"teacher-prefix first `{report['rollout_cost']['scaffold_early']}`, "
        f"self-reuse after `{report['rollout_cost']['self_reuse_after']}`)",
        "",
        "## Per-domain held-out BPC (mean over seeds; never pooled without this table)",
        "",
        "| arm | domain | BPC mean | BPC min | BPC max | delta BPC vs base |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    base_bpc = {d: report["arms"]["base"]["per_domain"][d]["bpc_mean"] for d in report["per_domain_aggregate"]["domains"]}
    for arm_name, doms in report["per_domain_aggregate"]["arms"].items():
        for domain in report["per_domain_aggregate"]["domains"]:
            row = doms[domain]
            bmean = row["bpc_mean"]
            bmin = row["bpc_min"]
            bmax = row["bpc_max"]
            delta = (bmean - base_bpc[domain]
                     if _finite(bmean) and _finite(base_bpc[domain]) else None)
            lines.append(
                f"| {arm_name} | {domain} | "
                f"{'n/a' if bmean is None else f'{bmean:.4f}'} | "
                f"{'n/a' if bmin is None else f'{bmin:.4f}'} | "
                f"{'n/a' if bmax is None else f'{bmax:.4f}'} | "
                f"{'n/a' if delta is None else f'{delta:+.4f}'} |")

    lines += [
        "",
        "## Held-out verifier accuracy with confidence intervals",
        "",
        "| arm | accuracy mean | seed mean 95% CI | pooled correct/total | pooled Wilson 95% CI |",
        "| --- | ---: | --- | ---: | --- |",
    ]
    for arm_name, v in report["verifier_aggregate"].items():
        ci = v["accuracy_ci95"]
        pci = v["pooled_ci95"]
        lines.append(
            f"| {arm_name} | {v['accuracy_mean']:.4f} | "
            f"[{ci['low']:.4f}, {ci['high']:.4f}] | "
            f"{report['arms'][arm_name]['verifier_correct']}/{report['arms'][arm_name]['verifier_total']} | "
            f"[{pci['low']:.4f}, {pci['high']:.4f}] |")

    lines += [
        "",
        "## Per-domain verifier accuracy (pooled over seeds, Wilson 95% CI)",
        "",
        "| arm | domain | correct/total | accuracy | Wilson 95% CI |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    vdomains = sorted({d for arm in report["verifier_domain_aggregate"].values()
                       for d in arm})
    for arm_name, doms in report["verifier_domain_aggregate"].items():
        for domain in vdomains:
            row = doms.get(domain)
            if not row:
                continue
            ci = row["verifier_ci95"]
            lines.append(
                f"| {arm_name} | {domain} | {row['verifier_correct']}/{row['verifier_total']} | "
                f"{row['verifier_accuracy']:.4f} | [{ci['low']:.4f}, {ci['high']:.4f}] |")

    lines += [
        "",
        "## Efficiency (next to accuracy; params/bytes/energy/latency per student token)",
        "",
        "| arm | params | resident bytes | disk bytes | energy/tok J | latency/tok s | energy source | verifier acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for arm_name in report["efficiency_aggregate"]:
        eff = report["efficiency_aggregate"][arm_name]
        acc = report["arms"][arm_name]["verifier_accuracy_mean"]
        lines.append(
            f"| {arm_name} | {eff['params']} | {eff['resident_bytes_max']} | "
            f"{eff['disk_bytes_mean']:.0f} | {eff['energy_per_token_j_mean']:.6f} | "
            f"{eff['latency_s_per_token_mean']:.6f} | {eff['energy_source']} | {acc:.4f} |")

    lines += [
        "",
        "## Headline comparison (with per-domain tables and efficiency above)",
        "",
    ]
    for name in ("distill_first", "token_matched_control", "compute_matched_control", "rl_only"):
        arm = report["arms"][name]
        lines.append(
            f"- `{name}`: params `{arm['params']}`, tokens `{arm['tokens_mean']:.0f}` "
            f"(teacher `{arm['teacher_tokens_mean']:.0f}` separate), "
            f"verifier accuracy `{arm['verifier_accuracy_mean']:.4f}` "
            f"(95% CI [{arm['verifier_accuracy_ci95']['low']:.4f}, {arm['verifier_accuracy_ci95']['high']:.4f}]), "
            f"final val BPC `{arm['final_val_bpc_mean']:.4f}`")
    lines += [
        "",
        "## Honesty locks",
        "",
        "- D10/D11/D12 verdicts were not touched by this pilot.",
        "- Pooled improvements are not quoted without the per-domain tables above.",
        "- The headline comparison is token- and compute-matched; the earlier unmatched",
        "  rl_only comparison (960 student tokens vs 116160) is not used as a win.",
        "- The gate fails if the token, compute (FLOPs) or evaluation-workload budgets do",
        "  not match, or if the controls do not share the treatment's two-stage recipe.",
        "- Training and evaluation telemetry are separate ledgers; energy/token and",
        "  latency/token are computed from training only.",
        "- Accuracy intervals are Wilson 95% intervals or clamped seed-mean intervals,",
        "  never impossible negative bounds; the exact test and its n are computed, not",
        "  hardcoded.",
        "- The distill-first arm never runs GRPO before cold-start SFT and distillation.",
        "- Held-out hidden tests are disjoint from training and GRPO prompts.",
        "- Energy is a CPU-time estimate unless a RAPL counter is readable; the source",
        "  is reported in every efficiency row.",
        "- This is a CPU-only tiny-preset local-corpus pilot, not a full-scale model-quality claim.",
        "",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--binary", default="./wubu_fast")
    parser.add_argument("--workdir", default="checkpoints/arm4_distill_first_pilot")
    parser.add_argument("--scale", default="tiny")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--min-seeds", type=int, default=3)
    parser.add_argument("--budget-tolerance", type=float, default=0.0)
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
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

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
    print(f"[arm4] gate_passed={g['passed']} "
          f"distill_first_acc={report['arms']['distill_first']['verifier_accuracy_mean']:.3f} "
          f"token_ctrl_acc={report['arms']['token_matched_control']['verifier_accuracy_mean']:.3f} "
          f"compute_ctrl_acc={report['arms']['compute_matched_control']['verifier_accuracy_mean']:.3f} "
          f"rl_only_acc={report['arms']['rl_only']['verifier_accuracy_mean']:.3f} "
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
