#!/usr/bin/env python3
"""WuBu Arm-2 learnability-aware sampling and replay scheduling pilot.

Implements docs/TRAINING_DIVERSIFICATION_DESIGN.md Arm 2 without touching the
C model or training core: it drives the existing ``./wubu_fast`` train/eval
CLI on deterministic local domain corpora and compares matched same-seed arms.

Arms (all same seed, phase-1 steps, phase-2 steps, batch, context, token budget):
  * naive_cpt               -- continue on the new domain with no replay
  * uniform_replay          -- old-domain replay drawn uniformly from the pool
  * spaced_replay           -- SM-2 spaced-repetition scheduling over the pool
  * learnability_uniform    -- uniform replay restricted to the learnability window
  * learnability_spaced     -- SM-2 scheduling over the learnability window
  * baseline_frozen_old     -- phase-1 checkpoint only (old-domain reference)
  * baseline_full_mix       -- from-scratch old+new mix at matched total steps

Learnability window: a chunk is "solved sometimes" when the frozen phase-1
model's greedy byte accuracy on sampled positions lies inside [lo, hi].
Replay quality for SM-2 comes from the same greedy byte accuracy measured on
the current checkpoint (mapped to the 0..5 SM-2 quality scale).

Downstream gate reuses the n=256 Wilson 95% CI harness from
``scripts/wubu_llb_pilot.py`` (greedy byte accuracy via --eval-logprobs).

Research basis is recorded in docs/TRAINING_DIVERSIFICATION_DESIGN.md (Arm 2)
and docs/ARM2_LEARNABILITY_REPLAY_PILOT.md.  This pilot never claims adoption:
it emits measured numbers and completeness gates for the coordinator.
"""
from __future__ import annotations

import argparse
import json
import math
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
import wubu_arm3_self_teacher_pilot as arm3  # noqa: E402

SCHEMA = "wubu.arm2.learnability_replay_pilot/1"
OLD_DOMAINS = ("general", "structured", "code", "reasoning")
NEW_DOMAINS = ("agent",)
ALL_DOMAINS = OLD_DOMAINS + NEW_DOMAINS
CONTROL_ARMS = ("naive_cpt",)
REPLAY_ARMS = (
    "uniform_replay",
    "spaced_replay",
    "learnability_uniform_replay",
    "learnability_spaced_replay",
)
PHASE2_ARMS = CONTROL_ARMS + REPLAY_ARMS

_DONE_RE = re.compile(r"Done! steps=(\d+) tokens=(\d+) time=([0-9.]+)s")
_PARAMS_RE = re.compile(r"Training\s+(\d+)\s+params")
_BPC_RE = re.compile(r"final_val=[0-9.]+\s+\(([0-9.]+)\s+BPC")
_DOMAIN_RE = re.compile(
    r"domain\s+(\S+)\s+\((\d+)\s+tok\):\s+loss=([0-9.]+)\s+BPC=([0-9.]+)\s+PPL=([0-9.]+)"
)
_OVERALL_RE = re.compile(r"OVERALL val \(\d+ tok\):\s+loss=([0-9.]+)\s+BPC=([0-9.]+)\s+PPL=([0-9.]+)")


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def wilson_ci(hits: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return None, None
    p = hits / float(n)
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(max(0.0, p * (1.0 - p) / n + z * z / (4.0 * n * n))) / den
    return max(0.0, centre - half), min(1.0, centre + half)


# --------------------------------------------------------------------------
# Deterministic scheduling helpers (unit-tested without the binary)
# --------------------------------------------------------------------------

def allocate_stages(total_steps: int, n_stages: int) -> list[int]:
    if n_stages <= 0:
        return []
    base, rem = divmod(int(total_steps), int(n_stages))
    return [base + (1 if i < rem else 0) for i in range(n_stages)]


def select_learnability_window(scores: dict[str, float], lo: float, hi: float) -> list[str]:
    if lo > hi:
        raise ValueError("learnability window lo > hi")
    return sorted(k for k, v in scores.items() if v is not None and _finite(v) and lo <= float(v) <= hi)


def sm2_update(ease: float, reps: int, interval: int, quality: int) -> tuple[float, int, int]:
    """SuperMemo-2 update. quality in 0..5; higher quality -> longer interval."""
    q = max(0, min(5, int(quality)))
    if q < 3:
        return max(1.3, float(ease)), 0, 1
    new_ease = float(ease) + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
    new_ease = max(1.3, new_ease)
    new_reps = int(reps) + 1
    if new_reps == 1:
        new_interval = 1
    elif new_reps == 2:
        new_interval = 6
    else:
        new_interval = max(1, int(round(max(1, int(interval)) * new_ease)))
    return new_ease, new_reps, new_interval


def uniform_schedule(pool: list[str], n_stages: int, per_stage: int, seed: int) -> list[list[str]]:
    if not pool or n_stages <= 0 or per_stage <= 0:
        return [[] for _ in range(max(0, n_stages))]
    order = sorted(pool)
    random.Random(seed).shuffle(order)
    schedule: list[list[str]] = []
    cursor = 0
    for _ in range(n_stages):
        stage: list[str] = []
        for _ in range(per_stage):
            stage.append(order[cursor % len(order)])
            cursor += 1
        schedule.append(stage)
    return schedule


def spaced_plan_initial_due(pool: list[str], seed: int) -> dict[str, int]:
    """Spread pool chunks' first review stage deterministically."""
    order = sorted(pool)
    random.Random(seed).shuffle(order)
    return {cid: idx for idx, cid in enumerate(order)}


def choose_due(pool: list[str], state: dict[str, dict], stage: int, per_stage: int) -> list[str]:
    """Pick exactly per_stage ids: due first, then nearest-due fill, deterministic."""
    if not pool or per_stage <= 0:
        return []
    due = [cid for cid in pool if state[cid]["due_stage"] <= stage]
    due.sort(key=lambda cid: (state[cid]["due_stage"], cid))
    chosen = due[:per_stage]
    if len(chosen) < per_stage:
        rest = [cid for cid in pool if cid not in chosen]
        rest.sort(key=lambda cid: (state[cid]["due_stage"], cid))
        chosen.extend(rest[: per_stage - len(chosen)])
    while len(chosen) < per_stage:
        chosen.append(pool[len(chosen) % len(pool)])
    return chosen


# --------------------------------------------------------------------------
# Corpus and binary helpers
# --------------------------------------------------------------------------

def doc_id(doc: dict) -> str:
    return "%s:%s#%s" % (doc["domain"], doc["source"], doc["chunk"])


def pick_replay_pool(docs: list[dict], pool_size: int) -> list[dict]:
    ordered = sorted(docs, key=lambda d: (d["domain"], d["source"], d["chunk"]))
    if pool_size <= 0 or len(ordered) <= pool_size:
        return ordered
    stride = len(ordered) / float(pool_size)
    picked = [ordered[int(i * stride)] for i in range(pool_size)]
    # never duplicate ids
    seen: set[str] = set()
    unique = []
    for doc in picked:
        if doc_id(doc) not in seen:
            seen.add(doc_id(doc))
            unique.append(doc)
    return unique


def stage_new_stream(new_docs: list[dict], stage_idx: int, stage_bytes: int, seed: int) -> list[dict]:
    if not new_docs or stage_bytes <= 0:
        return []
    ordered = sorted(new_docs, key=lambda d: (d["source"], d["chunk"]))
    start = (seed + stage_idx * 7919) % len(ordered)
    picked: list[dict] = []
    used = 0
    i = 0
    while used < stage_bytes and i < len(ordered):
        doc = ordered[(start + i) % len(ordered)]
        picked.append(doc)
        used += len(doc["text"].encode("utf-8"))
        i += 1
    return picked


def build_stage_corpus(new_docs: list[dict], replay_docs: list[dict]) -> bytes:
    parts = [d["text"].encode("utf-8") + b"\n" for d in new_docs]
    parts += [d["text"].encode("utf-8") + b"\n" for d in replay_docs]
    return b"".join(parts)


def run_subprocess(cmd: list[str], timeout: int) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError("command failed (%d): %s\n%s" % (proc.returncode, " ".join(cmd), proc.stderr[-800:]))
    return proc.stdout


def train_stage(binary: Path, train_file: Path, val_file: Path, steps: int, args,
                resume: Path | None = None, save: Path | None = None,
                history: Path | None = None) -> dict:
    cmd = [
        str(binary), "--train", str(train_file),
        "--val", str(val_file),
        "--scale", args.scale,
        "--steps", str(steps),
        "--batch", str(args.batch),
        "--workers", str(args.workers),
        "--seed", str(args.seed),
    ]
    if args.lr is not None:
        cmd += ["--lr", str(args.lr)]
    if save is not None:
        cmd += ["--save", str(save), "--save-opt"]
    if resume is not None:
        cmd += ["--resume", str(resume)]
    if history is not None:
        cmd += ["--eval-history", str(history)]
    if args.eval_stride > 0:
        cmd += ["--eval-stride", str(args.eval_stride)]
    out = run_subprocess(cmd, timeout=args.timeout)
    m_params = _PARAMS_RE.search(out)
    m_done = _DONE_RE.search(out)
    if not m_done:
        raise RuntimeError("missing Done! line for %s" % train_file)
    return {
        "params": int(m_params.group(1)) if m_params else None,
        "steps": int(m_done.group(1)),
        "tokens": int(m_done.group(2)),
        "train_seconds": float(m_done.group(3)),
    }


def evaluate_checkpoint(binary: Path, ckpt: Path, workdir: Path, timeout: int) -> dict:
    val_domains = ",".join("%s:%s" % (d, workdir / ("val_" + d + ".txt")) for d in ALL_DOMAINS)
    out = run_subprocess([
        str(binary), "--eval", str(ckpt),
        "--val", str(workdir / "val_all.txt"),
        "--val-domains", val_domains,
    ], timeout=timeout)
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


def downstream_accuracy_ci(binary: Path, ckpt: Path, val_text: str,
                           samples: int, seed: int, timeout: int) -> dict:
    if samples <= 0 or len(val_text) < 128:
        return {"accuracy": None, "samples": 0, "hits": 0, "ci95_low": None, "ci95_high": None}
    rng = random.Random(seed)
    requests = []
    for _ in range(samples):
        start = rng.randrange(8, len(val_text) - 68)
        requests.append({"prompt": val_text[start:start + 64],
                         "continuation": val_text[start + 64]})
    rows = arm3.eval_logprobs(binary, ckpt, requests, timeout)
    hits = sum(1 for row in rows if row.get("is_greedy"))
    lo, hi = wilson_ci(hits, len(rows))
    return {"accuracy": hits / float(len(rows)), "samples": len(rows), "hits": hits,
            "ci95_low": lo, "ci95_high": hi}


def chunk_accuracy_requests(text: str, positions: int, prompt_bytes: int = 64) -> list[dict]:
    n = len(text)
    if n <= prompt_bytes + 2 or positions <= 0:
        return []
    span = n - prompt_bytes - 1
    step = max(1, span // positions)
    idxs = [min(n - 1, prompt_bytes + i * step) for i in range(positions)]
    return [{"prompt": text[max(0, idx - prompt_bytes):idx],
             "continuation": text[idx]} for idx in idxs]


def evaluate_chunk_accuracy(binary: Path, ckpt: Path, docs: list[dict],
                            positions: int, timeout: int) -> dict[str, float]:
    requests = []
    owners = []
    for doc in docs:
        reqs = chunk_accuracy_requests(doc["text"], positions)
        requests.extend(reqs)
        owners.extend([doc_id(doc)] * len(reqs))
    if not requests:
        return {}
    rows = arm3.eval_logprobs(binary, ckpt, requests, timeout)
    hits: dict[str, int] = {}
    counts: dict[str, int] = {}
    for owner, row in zip(owners, rows):
        counts[owner] = counts.get(owner, 0) + 1
        hits[owner] = hits.get(owner, 0) + (1 if row.get("is_greedy") else 0)
    return {oid: hits[oid] / float(counts[oid]) for oid in counts}


def accuracy_to_quality(accuracy: float | None) -> int:
    if accuracy is None or not _finite(accuracy):
        return 0
    return max(0, min(5, int(float(accuracy) * 5.0 + 0.5)))


# --------------------------------------------------------------------------
# Pilot driver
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

    old_train, old_val, old_manifest = arm1.collect_domain_docs(
        root, OLD_DOMAINS, args.chunk_bytes, args.val_fraction,
        args.train_budget, args.val_budget)
    new_train, new_val, new_manifest = arm1.collect_domain_docs(
        root, NEW_DOMAINS, args.chunk_bytes, args.val_fraction,
        args.train_budget, args.val_budget)

    for manifest in (old_manifest, new_manifest):
        for domain, split in manifest.items():
            shared = set(split["train"]) & set(split["val"])
            if shared:
                raise SystemExit("ERROR: train/val source leak in domain %s" % domain)

    for domain in ALL_DOMAINS:
        docs = [d for d in old_val + new_val if d["domain"] == domain]
        (workdir / ("val_" + domain + ".txt")).write_bytes(
            "".join(d["text"] + "\n" for d in docs).encode("utf-8"))
    val_all = b"".join((workdir / ("val_" + d + ".txt")).read_bytes() for d in ALL_DOMAINS)
    (workdir / "val_all.txt").write_bytes(val_all)
    val_old_text = "".join((workdir / ("val_" + d + ".txt")).read_text() for d in OLD_DOMAINS)
    val_new_text = "".join((workdir / ("val_" + d + ".txt")).read_text() for d in NEW_DOMAINS)

    if not old_train or not new_train:
        raise SystemExit("ERROR: empty old or new training corpus")

    # Phase 1: shared old-domain pre-training checkpoint.
    old_corpus = workdir / "corpus_old.txt"
    old_corpus.write_bytes(b"".join(
        d["text"].encode("utf-8") + b"\n" for d in old_train))
    base_dir = workdir / "arms" / "baseline_frozen_old"
    base_dir.mkdir(parents=True, exist_ok=True)
    base_ckpt = base_dir / "checkpoint.wubu"
    phase1 = train_stage(binary, old_corpus, workdir / "val_all.txt",
                         args.steps, args, save=base_ckpt,
                         history=base_dir / "eval_history.jsonl")

    # Replay pool + learnability window measured on the frozen phase-1 model.
    pool_docs = pick_replay_pool(old_train, args.replay_pool)
    pool_scores = evaluate_chunk_accuracy(binary, base_ckpt, pool_docs,
                                          args.learnability_positions, args.timeout)
    window_ids = select_learnability_window(pool_scores, args.learnability_lo, args.learnability_hi)
    window_docs = [d for d in pool_docs if doc_id(d) in set(window_ids)]
    docs_by_id = {doc_id(d): d for d in pool_docs}

    stages = allocate_stages(args.continue_steps, args.continue_stages)
    per_stage = args.replay_chunks_per_stage
    arm_results: dict[str, dict] = {}

    # Reference arm: phase-1 checkpoint only.
    frozen = {
        "arm": "baseline_frozen_old",
        "params": phase1["params"],
        "steps": phase1["steps"],
        "tokens": phase1["tokens"],
        "train_seconds": phase1["train_seconds"],
        "checkpoint": str(base_ckpt),
        "replay_total": 0,
        "replay_stages": [],
        "phase2_steps": 0,
        "phase2_tokens": 0,
    }
    frozen.update(evaluate_checkpoint(binary, base_ckpt, workdir, args.timeout))
    frozen["downstream_old"] = downstream_accuracy_ci(
        binary, base_ckpt, val_old_text, args.downstream_samples, args.seed, args.timeout)
    frozen["downstream_new"] = downstream_accuracy_ci(
        binary, base_ckpt, val_new_text, args.downstream_samples, args.seed, args.timeout)
    arm_results["baseline_frozen_old"] = frozen

    # Phase-2 arms.
    for arm_name in PHASE2_ARMS:
        arm_dir = workdir / "arms" / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        ckpt = arm_dir / "checkpoint.wubu"
        shutil.copyfile(base_ckpt, ckpt)
        history = arm_dir / "eval_history.jsonl"
        if history.exists():
            history.unlink()

        use_window = arm_name.startswith("learnability")
        spaced = arm_name.endswith("spaced_replay") or arm_name == "spaced_replay"
        pool = window_ids if use_window else [doc_id(d) for d in pool_docs]
        if arm_name == "naive_cpt":
            schedule = [[] for _ in stages]
        elif spaced:
            schedule = None  # computed adaptively below
        else:
            schedule = uniform_schedule(pool, len(stages), per_stage, args.seed)

        state: dict[str, dict] = {}
        if spaced:
            initial_due = spaced_plan_initial_due(pool, args.seed)
            for cid in pool:
                state[cid] = {"ease": 2.5, "reps": 0, "interval": 1,
                              "due_stage": initial_due[cid] % max(1, len(stages))}
            schedule = []

        replay_stages: list[list[str]] = []
        total_steps = 0
        total_tokens = 0
        total_seconds = 0.0
        params = phase1["params"]
        for si, stage_steps in enumerate(stages):
            if spaced:
                chosen = choose_due(pool, state, si, per_stage)
                schedule.append(chosen)
            else:
                chosen = schedule[si]
            new_docs = stage_new_stream(new_train, si, args.stage_bytes, args.seed)
            replay_docs = [docs_by_id[cid] for cid in chosen if cid in docs_by_id]
            stage_file = arm_dir / ("stage_%02d.txt" % si)
            stage_file.write_bytes(build_stage_corpus(new_docs, replay_docs))
            stats = train_stage(binary, stage_file, workdir / "val_all.txt",
                                stage_steps, args, resume=ckpt, save=ckpt, history=history)
            params = stats["params"] or params
            total_steps += stats["steps"]
            total_tokens += stats["tokens"]
            total_seconds += stats["train_seconds"]
            replay_stages.append(list(chosen))
            if spaced and chosen:
                quality_scores = evaluate_chunk_accuracy(
                    binary, ckpt, [docs_by_id[c] for c in chosen if c in docs_by_id],
                    args.learnability_positions, args.timeout)
                for cid in chosen:
                    if cid not in state:
                        continue
                    q = accuracy_to_quality(quality_scores.get(cid))
                    ease, reps, interval = sm2_update(
                        state[cid]["ease"], state[cid]["reps"], state[cid]["interval"], q)
                    state[cid] = {"ease": ease, "reps": reps, "interval": interval,
                                  "due_stage": si + interval}

        res = {
            "arm": arm_name,
            "params": params,
            "phase1_steps": phase1["steps"],
            "phase1_tokens": phase1["tokens"],
            "phase2_steps": total_steps,
            "phase2_tokens": total_tokens,
            "steps": phase1["steps"] + total_steps,
            "tokens": phase1["tokens"] + total_tokens,
            "train_seconds": phase1["train_seconds"] + total_seconds,
            "checkpoint": str(ckpt),
            "replay_total": sum(len(s) for s in replay_stages),
            "replay_stages": replay_stages,
            "pool_size": len(pool),
            "window_size": len(window_ids),
        }
        res.update(evaluate_checkpoint(binary, ckpt, workdir, args.timeout))
        res["downstream_old"] = downstream_accuracy_ci(
            binary, ckpt, val_old_text, args.downstream_samples, args.seed, args.timeout)
        res["downstream_new"] = downstream_accuracy_ci(
            binary, ckpt, val_new_text, args.downstream_samples, args.seed, args.timeout)
        arm_results[arm_name] = res

    # From-scratch matched control on the old+new mixture.
    mix_corpus = workdir / "corpus_mix.txt"
    mix_corpus.write_bytes(b"".join(
        d["text"].encode("utf-8") + b"\n" for d in old_train + new_train))
    mix_dir = workdir / "arms" / "baseline_full_mix"
    mix_dir.mkdir(parents=True, exist_ok=True)
    mix_ckpt = mix_dir / "checkpoint.wubu"
    mix_total = args.steps + args.continue_steps
    mix_stats = train_stage(binary, mix_corpus, workdir / "val_all.txt",
                            mix_total, args, save=mix_ckpt,
                            history=mix_dir / "eval_history.jsonl")
    mix = {
        "arm": "baseline_full_mix",
        "params": mix_stats["params"],
        "steps": mix_stats["steps"],
        "tokens": mix_stats["tokens"],
        "train_seconds": mix_stats["train_seconds"],
        "checkpoint": str(mix_ckpt),
        "replay_total": 0,
        "replay_stages": [],
    }
    mix.update(evaluate_checkpoint(binary, mix_ckpt, workdir, args.timeout))
    mix["downstream_old"] = downstream_accuracy_ci(
        binary, mix_ckpt, val_old_text, args.downstream_samples, args.seed, args.timeout)
    mix["downstream_new"] = downstream_accuracy_ci(
        binary, mix_ckpt, val_new_text, args.downstream_samples, args.seed, args.timeout)
    arm_results["baseline_full_mix"] = mix

    # Gate: completeness and matching invariants (not an efficacy claim).
    failures: list[str] = []
    phase2 = [arm_results[name] for name in PHASE2_ARMS]
    params_set = {r["params"] for r in phase2}
    if len(params_set) != 1:
        failures.append("param mismatch across phase-2 arms: %s" % sorted(params_set))
    p2_steps = {r["phase2_steps"] for r in phase2}
    if p2_steps != {args.continue_steps}:
        failures.append("phase-2 step mismatch: %s != %d" % (sorted(p2_steps), args.continue_steps))
    p2_tokens = {r["phase2_tokens"] for r in phase2}
    if len(p2_tokens) != 1:
        failures.append("phase-2 token mismatch across arms: %s" % sorted(p2_tokens))
    if not window_ids:
        failures.append("learnability window empty for [%g, %g]" % (args.learnability_lo, args.learnability_hi))
    replay_totals = {r["replay_total"] for r in phase2 if r["arm"] in REPLAY_ARMS}
    if len(replay_totals) != 1:
        failures.append("replay budget mismatch across replay arms: %s" % sorted(replay_totals))
    for name, res in arm_results.items():
        for domain in ALL_DOMAINS:
            row = res["per_domain"].get(domain)
            if not row or not all(_finite(row.get(k)) for k in ("bpc", "ppl", "loss")):
                failures.append("%s: missing/non-finite per-domain row for %s" % (name, domain))
        for key in ("downstream_old", "downstream_new"):
            ds = res.get(key, {})
            if args.downstream_samples > 0 and not _finite(ds.get("accuracy")):
                failures.append("%s: missing %s accuracy" % (name, key))

    def acc(arm: str, key: str):
        return arm_results.get(arm, {}).get(key, {}).get("accuracy")

    naive_old = acc("naive_cpt", "downstream_old")
    spaced_old = acc("spaced_replay", "downstream_old")
    uniform_old = acc("uniform_replay", "downstream_old")
    lw_spaced_old = acc("learnability_spaced_replay", "downstream_old")
    lw_uniform_old = acc("learnability_uniform_replay", "downstream_old")
    frozen_new = acc("baseline_frozen_old", "downstream_new")
    naive_new = acc("naive_cpt", "downstream_new")
    spaced_new = acc("spaced_replay", "downstream_new")

    comparisons = {
        "naive_cpt_old_accuracy": naive_old,
        "uniform_replay_old_accuracy": uniform_old,
        "spaced_replay_old_accuracy": spaced_old,
        "learnability_uniform_old_accuracy": lw_uniform_old,
        "learnability_spaced_old_accuracy": lw_spaced_old,
        "spaced_recovery_pp_vs_naive": (
            (spaced_old - naive_old) * 100.0
            if _finite(spaced_old) and _finite(naive_old) else None),
        "learnability_spaced_recovery_pp_vs_naive": (
            (lw_spaced_old - naive_old) * 100.0
            if _finite(lw_spaced_old) and _finite(naive_old) else None),
        "spaced_stability_pp_vs_uniform": (
            (spaced_old - uniform_old) * 100.0
            if _finite(spaced_old) and _finite(uniform_old) else None),
        "naive_new_gain_pp_vs_frozen": (
            (naive_new - frozen_new) * 100.0
            if _finite(naive_new) and _finite(frozen_new) else None),
        "spaced_new_gain_pp_vs_frozen": (
            (spaced_new - frozen_new) * 100.0
            if _finite(spaced_new) and _finite(frozen_new) else None),
    }

    per_domain_table = []
    baseline_bpc = arm_results["baseline_frozen_old"].get("overall", {}).get("bpc") \
        if arm_results["baseline_frozen_old"].get("overall") else None
    for name in sorted(arm_results):
        for domain in ALL_DOMAINS:
            row = arm_results[name]["per_domain"].get(domain, {})
            per_domain_table.append({
                "arm": name,
                "domain": domain,
                "bpc": row.get("bpc"),
                "ppl": row.get("ppl"),
                "tokens": row.get("tokens"),
            })

    report = {
        "schema": SCHEMA,
        "design_doc": "docs/TRAINING_DIVERSIFICATION_DESIGN.md",
        "pilot_doc": "docs/ARM2_LEARNABILITY_REPLAY_PILOT.md",
        "adoption_claim": False,
        "note": ("Single-seed local pilot report. No adoption: coordinator must run the "
                 "same-seed matched controls for seeds 42-44 (docs/ARM2_LEARNABILITY_REPLAY_PILOT.md) "
                 "and check Wilson CIs before any decision."),
        "config": {
            "scale": args.scale,
            "seed": args.seed,
            "steps": args.steps,
            "continue_steps": args.continue_steps,
            "continue_stages": args.continue_stages,
            "stage_steps": stages,
            "batch": args.batch,
            "workers": args.workers,
            "chunk_bytes": args.chunk_bytes,
            "val_fraction": args.val_fraction,
            "stage_bytes": args.stage_bytes,
            "replay_pool": args.replay_pool,
            "replay_chunks_per_stage": args.replay_chunks_per_stage,
            "learnability_lo": args.learnability_lo,
            "learnability_hi": args.learnability_hi,
            "learnability_positions": args.learnability_positions,
            "downstream_samples": args.downstream_samples,
            "lr": args.lr,
        },
        "domains": {"old": list(OLD_DOMAINS), "new": list(NEW_DOMAINS)},
        "corpus": {
            "old_train_docs": len(old_train),
            "old_val_docs": len(old_val),
            "new_train_docs": len(new_train),
            "new_val_docs": len(new_val),
            "replay_pool_docs": len(pool_docs),
            "learnability_window_docs": len(window_ids),
        },
        "learnability_scores": pool_scores,
        "arms": arm_results,
        "baseline_frozen_bpc": baseline_bpc,
        "per_domain_table": per_domain_table,
        "comparisons": comparisons,
        "gate": {
            "passed": not failures,
            "failures": failures,
            "same_params": len(params_set) == 1,
            "same_phase2_steps": p2_steps == {args.continue_steps},
            "same_phase2_tokens": len(p2_tokens) == 1,
            "replay_budget_matched": len(replay_totals) == 1,
            "learnability_window_nonempty": bool(window_ids),
            "no_train_val_source_leak": True,
        },
    }
    return report


def render_markdown(report: dict) -> str:
    lines = ["# Arm-2 learnability/replay pilot: measured report", ""]
    lines.append("No adoption claim. Single-seed local pilot; coordinator must run seeds 42-44.")
    lines.append("")
    lines.append("Learnability pool: %d docs, window selected: %d docs" % (
        report["corpus"]["replay_pool_docs"], report["corpus"]["learnability_window_docs"]))
    lines.append("")
    lines.append("| arm | old downstream acc | new downstream acc | overall BPC | replay total |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for name in sorted(report["arms"]):
        res = report["arms"][name]
        old = res.get("downstream_old", {}) or {}
        new = res.get("downstream_new", {}) or {}
        overall = (res.get("overall") or {}).get("bpc")
        lines.append("| %s | %.4f | %.4f | %s | %d |" % (
            name,
            old.get("accuracy") if _finite(old.get("accuracy")) else float("nan"),
            new.get("accuracy") if _finite(new.get("accuracy")) else float("nan"),
            ("%.4f" % overall) if _finite(overall) else "n/a",
            res.get("replay_total", 0)))
    lines.append("")
    lines.append("Per-domain BPC table (no pooled claim without this table):")
    lines.append("")
    lines.append("| arm | domain | BPC | PPL |")
    lines.append("| --- | --- | ---: | ---: |")
    for row in report["per_domain_table"]:
        lines.append("| %s | %s | %s | %s |" % (
            row["arm"], row["domain"],
            ("%.4f" % row["bpc"]) if _finite(row.get("bpc")) else "n/a",
            ("%.2f" % row["ppl"]) if _finite(row.get("ppl")) else "n/a"))
    lines.append("")
    gate = report["gate"]
    lines.append("Gate passed: %s" % gate["passed"])
    for failure in gate["failures"]:
        lines.append("- FAILURE: %s" % failure)
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--binary", default="./wubu_fast")
    parser.add_argument("--workdir", default="checkpoints/arm2_learnability_replay")
    parser.add_argument("--scale", default="tiny")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--continue-steps", type=int, default=200)
    parser.add_argument("--continue-stages", type=int, default=6)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--eval-stride", type=int, default=0)
    parser.add_argument("--chunk-bytes", type=int, default=384)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--train-budget", type=int, default=1024 * 1024)
    parser.add_argument("--val-budget", type=int, default=96 * 1024)
    parser.add_argument("--stage-bytes", type=int, default=128 * 1024)
    parser.add_argument("--replay-pool", type=int, default=64)
    parser.add_argument("--replay-chunks-per-stage", type=int, default=4)
    parser.add_argument("--learnability-lo", type=float, default=0.15)
    parser.add_argument("--learnability-hi", type=float, default=0.85)
    parser.add_argument("--learnability-positions", type=int, default=8)
    parser.add_argument("--downstream-samples", type=int, default=256)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--json-out", default="")
    parser.add_argument("--markdown-out", default="")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        stages = allocate_stages(200, 6)
        if sum(stages) != 200 or len(stages) != 6:
            print("self-test FAILED: stage allocation")
            return 1
        scores = {"a": 0.0, "b": 0.5, "c": 1.0, "d": 0.2}
        window = select_learnability_window(scores, 0.15, 0.85)
        if window != ["b", "d"]:
            print("self-test FAILED: learnability window %s" % window)
            return 1
        ef_low, _, int_low = sm2_update(2.5, 2, 6, 3)
        ef_high, _, int_high = sm2_update(2.5, 2, 6, 5)
        if not (int_low <= int_high and ef_low <= ef_high):
            print("self-test FAILED: SM-2 monotonicity")
            return 1
        if sm2_update(2.5, 2, 6, 1) != (2.5, 0, 1):
            print("self-test FAILED: SM-2 failure reset")
            return 1
        sched = uniform_schedule(["x", "y", "z"], 3, 2, 42)
        if sum(len(s) for s in sched) != 6:
            print("self-test FAILED: uniform replay budget")
            return 1
        print("self-test OK stages=%s window=%s" % (stages, window))
        return 0

    report = run_pilot(args)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if args.markdown_out:
        md = Path(args.markdown_out)
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(render_markdown(report))

    print("[arm2] gate_passed=%s window=%d/%d arms=%d" % (
        report["gate"]["passed"],
        report["corpus"]["learnability_window_docs"],
        report["corpus"]["replay_pool_docs"],
        len(report["arms"])))
    for name in sorted(report["arms"]):
        res = report["arms"][name]
        old = (res.get("downstream_old") or {}).get("accuracy")
        new = (res.get("downstream_new") or {}).get("accuracy")
        print("[arm2] %-30s old_acc=%s new_acc=%s replay=%d" % (
            name,
            ("%.3f" % old) if _finite(old) else "n/a",
            ("%.3f" % new) if _finite(new) else "n/a",
            res.get("replay_total", 0)))
    if report["gate"]["failures"]:
        for failure in report["gate"]["failures"]:
            print("GATE FAILURE: " + failure, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
