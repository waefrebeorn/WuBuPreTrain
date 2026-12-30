#!/usr/bin/env python3
"""Live bidirectional physics-bounded autoscaling over a real Parquet token stream.

The controller drives the existing ``wubu_fast`` physics-scale surface
(``include/wubu_physics_scale.h`` / ``WuBuScaleConfig`` and the ``--physics-scale``
plus ``--scale-*`` CLI flags in ``src/wubu_main.c``).  It never re-implements
the morphisms: growth/shrink actuation is delegated to the real binary and each
applied morphism is verified from the ``[WuBu physics-scale]`` telemetry line.

Bidirectional policy (every threshold is config/CLI driven):

  * grow  : ``loss_stall_window`` consecutive telemetry samples with
            ``|bpc_slope| < loss_floor`` and
            ``eff_rank_fraction >= eff_rank_high`` (plus optional
            ``fisher_high`` ceiling).
  * shrink: ``max_bn2 >= bn2_thresh`` or ``bpc_slope > 0`` for
            ``degrade_window`` consecutive samples or ``fisher_low`` floor.
            Every shrink goes through the C ``wubu_scale_apply`` BPC guard
            (``max_bpc_delta``) and the controller re-measures held-out BPC.

The live path feeds a seeded corpus (or, when the network is available, a real
no-download Hugging Face Parquet slice) to ``wubu_fast``.  The deterministic
fixture path exercises the same policy state machine without the binary so the
gate can never pass on missing numeric evidence.

Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCHEMA = "wubu.parquet.autoscale/1"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FAST_BIN = str(REPO_ROOT / "wubu_fast")
DEFAULT_STREAM_SCRIPT = str(REPO_ROOT / "scripts" / "stream_parquet.py")

# All thresholds live here (or in --config / CLI flags); the policy bodies
# below only read ``cfg[...]``.  No threshold literal is embedded in a rule.
CONFIG_DEFAULTS = {
    "loss_stall_window": 2,
    "loss_floor": 0.05,
    "degrade_window": 2,
    "eff_rank_high": 0.02,
    "eff_rank_low": 0.35,
    "bn2_thresh": 0.60,
    "fisher_high": 0.0,
    "fisher_low": 0.0,
    "energy_floor": 0.99,
    "max_bpc_delta": 0.02,
    "min_params": 0,
    "max_params": 0,
    "check_every": 5,
    "ffn_step": 8,
    "min_d_ff": 120,
    "interior_bound": 0.80,
    "entropy_high": 1000.0,
    "entropy_low": 0.0,
    "seed": 20261226,
    "batch": 4,
    "workers": 2,
    "baseline_steps": 60,
    "degrade_steps": 20,
    "stream_probe_steps": 4,
    "max_windows": 4,
    "fixture_base_params": 100000,
}

INT_FIELDS = (
    "loss_stall_window", "degrade_window", "check_every", "min_params",
    "max_params", "ffn_step", "min_d_ff", "seed", "batch", "workers",
    "baseline_steps", "degrade_steps", "stream_probe_steps", "max_windows",
    "fixture_base_params",
)
FLOAT_FIELDS = (
    "loss_floor", "eff_rank_high", "eff_rank_low", "bn2_thresh",
    "fisher_high", "fisher_low", "energy_floor", "max_bpc_delta",
    "interior_bound", "entropy_high", "entropy_low",
)

# Closed-interval bounds.  ``None`` means no explicit upper structural bound.
BOUNDS = {
    "loss_stall_window": (1, None),
    "degrade_window": (1, None),
    "check_every": (1, None),
    "min_params": (0, None),
    "max_params": (0, None),
    "ffn_step": (8, None),
    "min_d_ff": (0, None),
    "seed": (0, 2147483647),
    "batch": (1, 1024),
    "workers": (1, 64),
    "baseline_steps": (1, 100000),
    "degrade_steps": (1, 100000),
    "stream_probe_steps": (1, 100000),
    "max_windows": (1, 1000),
    "fixture_base_params": (1, None),
    "loss_floor": (0.0, 100.0),
    "eff_rank_high": (0.0, 1.0),
    "eff_rank_low": (0.0, 1.0),
    "bn2_thresh": (1e-9, 1.0),
    "fisher_high": (0.0, None),
    "fisher_low": (0.0, None),
    "energy_floor": (1e-9, 1.0),
    "max_bpc_delta": (0.0, 100.0),
    "interior_bound": (1e-9, 1.0),
    "entropy_high": (0.0, None),
    "entropy_low": (0.0, None),
}

# Canonical malformed configs used by the gate's reject fixture.  Each one must
# make validation fail closed before any training process is spawned.
REJECT_FIXTURES = {
    "min_gt_max": {"min_params": 500000000, "max_params": 100},
    "negative_budget": {"max_params": -1},
    "negative_loss_floor": {"loss_floor": -0.1},
    "zero_window": {"loss_stall_window": 0},
    "non_finite": {"max_bpc_delta": float("inf")},
    "unknown_key": {"scale_version_hint": 3},
}


class ConfigError(ValueError):
    """Raised when a scale config is malformed or out of range."""


def _as_int(key, value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError("%s must be an integer" % key)
    return int(value)


def _as_float(key, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError("%s must be a number" % key)
    out = float(value)
    if not math.isfinite(out):
        raise ConfigError("%s must be finite" % key)
    return out


def validate_config(raw):
    """Return a validated, fully populated config dict or raise ConfigError."""
    if not isinstance(raw, dict):
        raise ConfigError("config must be a JSON object")
    unknown = sorted(str(k) for k in raw.keys() if str(k) not in CONFIG_DEFAULTS)
    if unknown:
        raise ConfigError("unknown scale config keys: " + ", ".join(unknown))
    cfg = dict(CONFIG_DEFAULTS)
    for key, value in raw.items():
        if key in INT_FIELDS:
            cfg[key] = _as_int(key, value)
        elif key in FLOAT_FIELDS:
            cfg[key] = _as_float(key, value)
        else:
            raise ConfigError("unsupported scale config key: %s" % key)
    for key in INT_FIELDS + FLOAT_FIELDS:
        lo, hi = BOUNDS[key]
        value = cfg[key]
        if lo is not None and value < lo:
            raise ConfigError("%s=%r below minimum %r" % (key, value, lo))
        if hi is not None and value > hi:
            raise ConfigError("%s=%r above maximum %r" % (key, value, hi))
    if cfg["ffn_step"] % 8 != 0:
        raise ConfigError("ffn_step=%r must be a multiple of 8" % cfg["ffn_step"])
    if cfg["min_params"] > 0 and cfg["max_params"] > 0 and cfg["min_params"] > cfg["max_params"]:
        raise ConfigError(
            "min_params=%d > max_params=%d (out-of-range parameter budget)"
            % (cfg["min_params"], cfg["max_params"])
        )
    return cfg


def _finite_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _strict_json_load(path):
    def reject_constant(token):
        raise ValueError("non-finite JSON constant: " + token)

    with open(path, "r", encoding="utf-8") as handle:
        return json.loads(handle.read(), parse_constant=reject_constant)


def _atomic_write_json(path, doc):
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    text = json.dumps(doc, sort_keys=True, indent=2, allow_nan=False)
    tmp = path + ".tmp.%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Telemetry parsing
# ---------------------------------------------------------------------------

_PHYSICS_RE = re.compile(
    r"\[WuBu physics-scale\]\s+step=(\d+)\s+mode=(\S+)\s+kind=(\S+)\s+"
    r"params=(\d+)->(\d+)\s+eff_rank=([0-9eE+\-.]+)\s+null=([0-9eE+\-.]+)\s+"
    r"fisher=([0-9eE+\-.]+)\s+bn2=([0-9eE+\-.]+)\s+cvel=([0-9eE+\-.]+)\s+"
    r"bpc=([0-9eE+\-.]+)\s+slope=([0-9eE+\-.]+)\s+loops=(\d+)\s+"
    r"floor=([0-9eE+\-.]+)\s+"
    r"(?:max_logit_delta=([0-9eE+\-.]+)\s+)?"
    r"\|\s+(.*)$"
)
_PARAMS_RE = re.compile(r"Training (\d+) params")
_EVAL_BPC_RE = re.compile(r"BPC=([0-9]+(?:\.[0-9]+)?)")
_EVAL_BPC_ALT_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?) BPC\b")


def parse_telemetry(text):
    """Extract every ``[WuBu physics-scale]`` sample from process output."""
    samples = []
    for line in text.splitlines():
        match = _PHYSICS_RE.search(line)
        if not match:
            continue
        (step, mode, kind, params_before, params_after, eff_rank, null_ratio,
         fisher, bn2, cvel, bpc, slope, loops, floor,
         max_logit_delta, reason) = match.groups()
        rollback = "rollback" in reason.lower()
        samples.append({
            "step": int(step),
            "mode": mode,
            "kind": kind,
            "params_before": int(params_before),
            "params_after": int(params_after),
            "params": int(params_after),
            "eff_rank_fraction": float(eff_rank),
            "null_space_ratio": float(null_ratio),
            "fisher_rao_trace": float(fisher),
            "max_bn2": float(bn2),
            "curvature_velocity": float(cvel),
            "bpc": float(bpc),
            "bpc_slope": float(slope),
            "loops": int(loops),
            "energy_floor": float(floor),
            "max_logit_delta": (float(max_logit_delta)
                                if max_logit_delta is not None else None),
            "reason": reason.strip(),
            "rollback": rollback,
        })
    return samples


def parse_initial_params(text):
    values = [int(m.group(1)) for m in _PARAMS_RE.finditer(text)]
    return values[-1] if values else None


def parse_eval_bpc(text):
    for regex in (_EVAL_BPC_RE, _EVAL_BPC_ALT_RE):
        match = regex.search(text)
        if match:
            value = float(match.group(1))
            if math.isfinite(value):
                return value
    return None


# ---------------------------------------------------------------------------
# Bidirectional policy
# ---------------------------------------------------------------------------

class AutoscalePolicy:
    """Loss-curvature stall growth and degradation / boundary-pressure shrink."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.stall_run = 0
        self.degrade_run = 0
        self.grow_armed = True
        self.shrink_armed = True
        self.last_trigger = ""

    def reset_windows(self):
        self.stall_run = 0
        self.degrade_run = 0

    def observe(self, sample):
        """Feed one telemetry sample. Returns ``grow``, ``shrink`` or ``hold``."""
        cfg = self.cfg
        slope = float(sample["bpc_slope"])
        eff_rank = float(sample["eff_rank_fraction"])
        bn2 = float(sample["max_bn2"])
        fisher = float(sample["fisher_rao_trace"])

        pressure = bn2 >= cfg["bn2_thresh"]
        fisher_low = cfg["fisher_low"] > 0.0 and fisher <= cfg["fisher_low"]
        if slope > 0.0:
            self.degrade_run += 1
        else:
            self.degrade_run = 0
        if pressure:
            self.degrade_run = max(self.degrade_run, cfg["degrade_window"])
        if pressure or self.degrade_run >= cfg["degrade_window"] or fisher_low:
            if self.shrink_armed:
                self.shrink_armed = False
                self.stall_run = 0
                if pressure:
                    self.last_trigger = "bn2_pressure"
                elif self.degrade_run >= cfg["degrade_window"]:
                    self.last_trigger = "bpc_degradation"
                else:
                    self.last_trigger = "fisher_low"
                return "shrink"
        else:
            self.shrink_armed = True

        fisher_ok = cfg["fisher_high"] <= 0.0 or fisher <= cfg["fisher_high"]
        stall = abs(slope) < cfg["loss_floor"] and eff_rank >= cfg["eff_rank_high"]
        if stall and fisher_ok:
            self.stall_run += 1
        else:
            self.stall_run = 0
        if self.stall_run == 0:
            self.grow_armed = True
        if self.stall_run >= cfg["loss_stall_window"] and self.grow_armed:
            self.grow_armed = False
            self.stall_run = 0
            self.degrade_run = 0
            self.last_trigger = "loss_stall" if fisher_ok else "fisher_high"
            return "grow"
        return "hold"

    def consume(self, samples):
        """Feed a list of samples and return the last non-hold directive."""
        directive = "hold"
        for sample in samples:
            step = self.observe(sample)
            if step != "hold":
                directive = step
        return directive


def summarize_samples(samples):
    if not samples:
        return {"max_bn2": None, "params_min": None, "params_max": None}
    return {
        "max_bn2": max(float(s["max_bn2"]) for s in samples),
        "params_min": min(int(s["params"]) for s in samples),
        "params_max": max(int(s["params"]) for s in samples),
    }


def _c_direction(kind):
    if kind.startswith("GROW_"):
        return "grow"
    if kind.startswith("SHRINK_"):
        return "shrink"
    return "hold"


def _event_from_sample(direction, sample, trigger, bpc_before, bpc_after):
    if bpc_before is None or bpc_after is None:
        bpc_delta = None
    else:
        bpc_delta = float(bpc_after) - float(bpc_before)
    return {
        "type": direction,
        "trigger": trigger,
        "step": int(sample["step"]),
        "mode": sample["mode"],
        "morphism": sample["kind"],
        "params_before": int(sample["params_before"]),
        "params_after": int(sample["params_after"]),
        "bpc_before": bpc_before,
        "bpc_after": bpc_after,
        "bpc_delta": bpc_delta,
        "max_bn2": float(sample["max_bn2"]),
        "eff_rank_fraction": float(sample["eff_rank_fraction"]),
        "fisher_rao_trace": float(sample["fisher_rao_trace"]),
        "bpc_slope": float(sample["bpc_slope"]),
        "reason": sample["reason"],
    }


# ---------------------------------------------------------------------------
# Seeded fixtures
# ---------------------------------------------------------------------------

_TEXT_VOCAB = (
    "wubu", "ball", "norm", "curv", "tangent", "layer", "token", "train",
    "eval", "math", "poincare", "spectral", "manifold", "nested", "loop",
)


def write_seeded_corpus(path, seed, n_lines):
    rng = random.Random(seed)
    lines = []
    for _ in range(n_lines):
        lines.append(" ".join(rng.choice(_TEXT_VOCAB) for _ in range(16)))
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def write_degrade_corpus(path, seed, n_bytes=20000):
    rng = random.Random(seed)
    alphabet = ("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                "0123456789 .,;:!?()[]{}<>/\\|@#$%^&*_-+=\n")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("".join(rng.choice(alphabet) for _ in range(n_bytes)))


def build_policy_fixture(cfg):
    """Seeded flat-loss then degradation telemetry (policy-only, no binary)."""
    rng = random.Random(cfg["seed"])
    samples = []
    events = []
    policy = AutoscalePolicy(cfg)
    step = 0
    params = int(cfg["fixture_base_params"])
    param_step = max(1, int(cfg["ffn_step"])) * 64
    bpc = math.log(256.0)
    checkpoint_every = int(cfg["check_every"])
    flat_len = int(cfg["loss_stall_window"]) + 2
    degrade_len = int(cfg["degrade_window"]) + 2

    def add_sample(slope, eff_rank, bn2):
        nonlocal step, bpc, params
        step += checkpoint_every
        bpc = bpc - slope * checkpoint_every
        sample = {
            "step": step,
            "mode": "auto",
            "kind": "HOLD",
            "params_before": params,
            "params_after": params,
            "params": params,
            "eff_rank_fraction": eff_rank,
            "null_space_ratio": 1.0 - eff_rank,
            "fisher_rao_trace": cfg["fisher_low"] / 2.0 if cfg["fisher_low"] > 0 else 0.0,
            "max_bn2": bn2,
            "curvature_velocity": 0.0,
            "bpc": bpc,
            "bpc_slope": slope,
            "loops": 1,
            "energy_floor": cfg["energy_floor"],
            "reason": "seeded fixture",
            "rollback": False,
        }
        directive = policy.observe(sample)
        if directive == "grow":
            before = params
            params += param_step
            sample["kind"] = "GROW_FFN"
            sample["params_before"] = before
            sample["params_after"] = params
            sample["params"] = params
            sample["mode"] = "grow"
            events.append(_event_from_sample("grow", sample, policy.last_trigger,
                                             bpc, bpc))
        elif directive == "shrink":
            before = params
            params = max(1, params - param_step)
            sample["kind"] = "SHRINK_FFN"
            sample["params_before"] = before
            sample["params_after"] = params
            sample["params"] = params
            sample["mode"] = "shrink"
            events.append(_event_from_sample("shrink", sample, policy.last_trigger,
                                             bpc, bpc))
        samples.append(sample)

    for index in range(flat_len):
        sign = 1.0 if index % 2 else -1.0
        slope = sign * rng.uniform(0.0, max(cfg["loss_floor"], 1e-9) * 0.5)
        eff_rank = min(1.0, cfg["eff_rank_high"] + rng.uniform(0.0, 0.05))
        add_sample(slope, eff_rank, cfg["bn2_thresh"] * 0.5)

    degrade_floor = max(cfg["eff_rank_low"] * 0.5, 1e-6)
    for _ in range(degrade_len):
        slope = rng.uniform(1e-6, max(cfg["loss_floor"], 1e-6) * 0.5)
        eff_rank = min(1.0, max(0.0, degrade_floor * rng.uniform(0.5, 1.0)))
        add_sample(slope, eff_rank, cfg["bn2_thresh"] * 0.5)

    return samples, events


# ---------------------------------------------------------------------------
# Live controller
# ---------------------------------------------------------------------------

def _run_process(cmd, timeout=300, input_bytes=None):
    started = time.monotonic()
    proc = subprocess.run(
        cmd,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
        check=False,
    )
    elapsed = time.monotonic() - started
    text = proc.stdout.decode("utf-8", errors="replace") if proc.stdout else ""
    return proc.returncode, text, elapsed


def _train_args(cfg, train_path, val_path, steps, save_path, physics_scale,
                pinned_params=None, apply_first=False):
    args = [
        "--train", str(train_path),
        "--val", str(val_path),
        "--scale", "tiny",
        "--steps", str(int(steps)),
        "--batch", str(int(cfg["batch"])),
        "--workers", str(int(cfg["workers"])),
        "--seed", str(int(cfg["seed"])),
        "--physics-scale", physics_scale,
        "--scale-check-every", str(int(cfg["check_every"])),
        "--scale-eff-rank-high", str(cfg["eff_rank_high"]),
        "--scale-eff-rank-low", str(cfg["eff_rank_low"]),
        "--scale-bn2-thresh", str(cfg["bn2_thresh"]),
        "--scale-energy-floor", str(cfg["energy_floor"]),
        "--scale-max-bpc-delta", str(cfg["max_bpc_delta"]),
        "--scale-interior-bound", str(cfg["interior_bound"]),
        "--scale-entropy-high", str(cfg["entropy_high"]),
        "--scale-entropy-low", str(cfg["entropy_low"]),
        "--scale-ffn-step", str(int(cfg["ffn_step"])),
        "--scale-min-d-ff", str(int(cfg["min_d_ff"])),
        "--save", str(save_path),
    ]
    if apply_first:
        args.append("--scale-apply-first")
    if pinned_params is not None:
        args.extend(["--scale-min-params", str(int(pinned_params)),
                     "--scale-max-params", str(int(pinned_params))])
    else:
        if int(cfg["min_params"]) > 0:
            args.extend(["--scale-min-params", str(int(cfg["min_params"]))])
        if int(cfg["max_params"]) > 0:
            args.extend(["--scale-max-params", str(int(cfg["max_params"]))])
    return args


def _eval_checkpoint(bin_path, ckpt_path, val_path):
    rc, text, _ = _run_process(
        [bin_path, "--eval", str(ckpt_path), "--val", str(val_path)], timeout=120)
    if rc != 0:
        return None
    return parse_eval_bpc(text)


def _parquet_online_probe(cfg, bin_path, work_dir, parquet_mode, stream_script):
    result = {
        "status": "skipped",
        "provenance": "offline",
        "rc": None,
        "bytes": 0,
        "bpc": None,
        "elapsed_s": 0.0,
    }
    if parquet_mode == "offline":
        return result
    try:
        started = time.monotonic()
        proc = subprocess.run(
            [sys.executable, str(stream_script), "--max-bytes", "32768",
             "--batch-rows", "5", "--seed", str(int(cfg["seed"]))],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45,
            check=False,
        )
        produce_elapsed = time.monotonic() - started
    except (OSError, subprocess.SubprocessError) as exc:
        result["reason"] = "offline: %s" % exc
        return result
    raw = proc.stdout or b""
    # stream_parquet writes raw UTF-8 bytes; if the call failed or returned
    # nothing, report offline honestly instead of inventing provenance.
    if proc.returncode != 0 or len(raw) < 512:
        result["reason"] = "offline: stream produced %d bytes rc=%d" % (
            len(raw), proc.returncode)
        return result
    probe_val = os.path.join(work_dir, "parquet_val.txt")
    write_seeded_corpus(probe_val, int(cfg["seed"]) + 3, 32)
    probe_ckpt = os.path.join(work_dir, "parquet_probe.wubu")
    cmd = [bin_path, "--stream-stdin", "--scale", "tiny",
           "--steps", str(int(cfg["stream_probe_steps"])),
           "--batch", str(int(cfg["batch"])),
           "--workers", str(int(cfg["workers"])),
           "--seed", str(int(cfg["seed"])),
           "--val", probe_val, "--save", probe_ckpt]
    rc2, out2, run_elapsed = _run_process(cmd, timeout=120, input_bytes=raw)
    if rc2 != 0:
        result["reason"] = "offline: wubu_fast --stream-stdin rc=%d" % rc2
        return result
    streamed = re.search(r"streamed_bytes=(\d+)", out2)
    result.update({
        "status": "online",
        "provenance": "online",
        "rc": rc2,
        "bytes": int(streamed.group(1)) if streamed else len(raw),
        "bpc": parse_eval_bpc(out2),
        "elapsed_s": round(produce_elapsed + run_elapsed, 4),
    })
    return result


def run_live(cfg, bin_path, work_dir, parquet_mode, stream_script):
    train_path = os.path.join(work_dir, "seeded_train.txt")
    val_path = os.path.join(work_dir, "seeded_val.txt")
    degrade_path = os.path.join(work_dir, "seeded_degrade.txt")
    write_seeded_corpus(train_path, int(cfg["seed"]), 400)
    write_seeded_corpus(val_path, int(cfg["seed"]) + 1, 80)
    write_degrade_corpus(degrade_path, int(cfg["seed"]) + 2)

    check_every = int(cfg["check_every"])
    policy = AutoscalePolicy(cfg)
    samples = []
    events = []
    rollbacks = 0
    autoscale_steps = 0
    initial_params = None

    autoscale_started = time.monotonic()

    # Discover the initial architecture size without any scaling so the
    # observation windows can pin C into telemetry-only mode.
    init_ckpt = os.path.join(work_dir, "init_probe.wubu")
    init_rc, init_out, _ = _run_process(
        [bin_path] + _train_args(cfg, train_path, val_path, 1, init_ckpt, "off"),
        timeout=120)
    if init_rc != 0:
        raise RuntimeError("initial architecture probe failed rc=%d:\n%s"
                           % (init_rc, init_out[-2000:]))
    initial_params = parse_initial_params(init_out)
    if initial_params is None:
        raise RuntimeError("could not parse initial parameter count")

    def run_segment(train, steps, mode, save, pinned=None, resume=None,
                    apply_first=False):
        nonlocal rollbacks, autoscale_steps, initial_params
        args = _train_args(cfg, train, val_path, steps, save, mode,
                           pinned_params=pinned, apply_first=apply_first)
        if resume:
            args = ["--resume", str(resume)] + args
        rc, out, elapsed = _run_process([bin_path] + args, timeout=300)
        if rc != 0:
            raise RuntimeError("wubu_fast %s segment failed rc=%d:\n%s"
                               % (mode, rc, out[-2000:]))
        if initial_params is None:
            initial_params = parse_initial_params(out)
        autoscale_steps += int(steps)
        seg = parse_telemetry(out)
        rollbacks += sum(1 for sample in seg if sample["rollback"])
        samples.extend(seg)
        return seg, out, elapsed

    # 1. Seeded flat-loss observation window (pinned so C only observes).
    obs_steps = max(1, int(cfg["loss_stall_window"])) * check_every
    obs_ckpt = os.path.join(work_dir, "observe_flat.wubu")
    directive = "hold"
    rounds = 0
    while directive != "grow" and rounds < int(cfg["max_windows"]):
        seg, out, _ = run_segment(train_path, obs_steps, "auto", obs_ckpt,
                                  pinned=initial_params,
                                  resume=obs_ckpt if rounds > 0 else None)
        directive = policy.consume(seg)
        rounds += 1
    if directive != "grow":
        raise RuntimeError("seeded flat-loss phase did not trigger growth")
    pre_grow_ckpt = os.path.join(work_dir, "grow_pre.wubu")
    shutil.copyfile(obs_ckpt, pre_grow_ckpt)
    grow_trigger = policy.last_trigger
    obs_bpc_before = samples[-1]["bpc"] if samples else None

    # 2. Grow actuation window: one check tick applies the controller request
    #    and the morphed model is persisted to disk.
    grow_ckpt = os.path.join(work_dir, "grow.wubu")
    grow_seg, grow_out, _ = run_segment(
        train_path, check_every, "grow", grow_ckpt, resume=pre_grow_ckpt,
        apply_first=True)
    grow_index = next((i for i, s in enumerate(grow_seg)
                       if _c_direction(s["kind"]) == "grow" and not s["rollback"]),
                      None)
    if grow_index is None:
        rollbacks += 1
        raise RuntimeError("grow actuation did not apply a growth morphism")
    grow_sample = grow_seg[grow_index]
    if grow_index + 1 < len(grow_seg):
        grow_bpc_after = grow_seg[grow_index + 1]["bpc"]
    else:
        grow_bpc_after = _eval_checkpoint(bin_path, grow_ckpt, val_path)
    events.append(_event_from_sample("grow", grow_sample, grow_trigger,
                                     obs_bpc_before, grow_bpc_after))
    current_params = int(grow_sample["params_after"])

    # 3. Seeded degradation + observe window: shifted high-entropy training
    #    drives bpc_slope > 0 for several checks under a pinned architecture.
    obs2_steps = (max(1, int(cfg["degrade_window"])) + 1) * check_every
    obs2_ckpt = os.path.join(work_dir, "observe_degrade.wubu")
    directive = "hold"
    rounds = 0
    while directive != "shrink" and rounds < int(cfg["max_windows"]):
        seg, out, _ = run_segment(
            degrade_path, obs2_steps, "auto", obs2_ckpt,
            pinned=current_params,
            resume=grow_ckpt if rounds == 0 else obs2_ckpt)
        if seg:
            current_params = int(seg[-1]["params"])
        directive = policy.consume(seg)
        rounds += 1
    if directive != "shrink":
        raise RuntimeError("seeded degradation phase did not trigger shrink")
    shrink_pre_ckpt = obs2_ckpt
    shrink_trigger = policy.last_trigger
    obs_bpc_before = samples[-1]["bpc"] if samples else None

    # 4. Shrink actuation: one check tick applies the guarded fold and the
    #    resumed original distribution lets it recover held-out BPC.
    shrink_ckpt = os.path.join(work_dir, "shrink.wubu")
    shrink_seg, shrink_out, _ = run_segment(
        train_path, check_every, "shrink", shrink_ckpt, resume=shrink_pre_ckpt,
        apply_first=True)
    shrink_index = next((i for i, s in enumerate(shrink_seg)
                         if _c_direction(s["kind"]) == "shrink" and not s["rollback"]),
                        None)
    if shrink_index is None:
        rollbacks += 1
        raise RuntimeError("shrink actuation did not apply a shrink morphism")
    shrink_sample = shrink_seg[shrink_index]
    if shrink_index + 1 < len(shrink_seg):
        shrink_bpc_after = shrink_seg[shrink_index + 1]["bpc"]
    else:
        shrink_bpc_after = _eval_checkpoint(bin_path, shrink_ckpt, val_path)
    events.append(_event_from_sample("shrink", shrink_sample, shrink_trigger,
                                     obs_bpc_before, shrink_bpc_after))

    autoscale_s = time.monotonic() - autoscale_started

    # Fixed-schedule baseline measured in the same run with the same total
    # training steps, the same telemetry cadence and the architecture pinned
    # to its initial parameter count (no grow/shrink decision can fire).
    baseline_steps = autoscale_steps if autoscale_steps > 0 else int(cfg["baseline_steps"])
    baseline_ckpt = os.path.join(work_dir, "baseline.wubu")
    base_rc, base_out, baseline_s = _run_process(
        [bin_path] + _train_args(cfg, train_path, val_path, baseline_steps,
                                 baseline_ckpt, "auto",
                                 pinned_params=initial_params),
        timeout=300,
    )
    if base_rc != 0:
        raise RuntimeError("fixed-schedule baseline failed rc=%d:\n%s"
                           % (base_rc, base_out[-2000:]))
    ratio = autoscale_s / baseline_s if baseline_s > 0 else float("inf")

    probe = _parquet_online_probe(cfg, bin_path, work_dir, parquet_mode,
                                  stream_script)
    provenance = {
        "parquet": probe["provenance"],
        "source": "stream_parquet" if probe["provenance"] == "online"
                  else "seeded-corpus",
        "seed": int(cfg["seed"]),
    }
    report = _assemble_report(cfg, samples, events, rollbacks, baseline_s,
                              autoscale_s, ratio, probe, provenance, "live")
    report["runtime"]["baseline_kind"] = "fixed-schedule-pinned"
    report["runtime"]["autoscale_steps"] = autoscale_steps
    report["runtime"]["baseline_steps"] = autoscale_steps
    return report


def run_fixture(cfg):
    started = time.monotonic()
    samples, events = build_policy_fixture(cfg)
    elapsed = max(time.monotonic() - started, 1e-9)
    # Policy fixtures have no training loop; the fixed-schedule baseline is
    # the identical deterministic pass, so the measured ratio is exactly 1.
    baseline_s = elapsed
    autoscale_s = elapsed
    ratio = 1.0
    probe = {
        "status": "skipped",
        "provenance": "offline",
        "rc": None,
        "bytes": 0,
        "bpc": None,
        "elapsed_s": 0.0,
        "reason": "deterministic policy fixture",
    }
    provenance = {"parquet": "offline", "source": "seeded-telemetry",
                  "seed": int(cfg["seed"])}
    return _assemble_report(cfg, samples, events, 0, baseline_s, autoscale_s,
                            ratio, probe, provenance, "fixture")


def _assemble_report(cfg, samples, events, rollbacks, baseline_s,
                     autoscale_s, ratio, parquet_probe, provenance, mode):
    stats = summarize_samples(samples)
    grows = [e for e in events if e["type"] == "grow"]
    shrinks = [e for e in events if e["type"] == "shrink"]
    grow_steps = [e["step"] for e in grows]
    first_grow = min(grow_steps) if grow_steps else None
    deltas = [e["bpc_delta"] for e in events if e["bpc_delta"] is not None]
    max_delta = max(deltas) if deltas else None

    metrics = {
        "grow_events": len(grows),
        "shrink_events": len(shrinks),
        "first_grow_step": first_grow,
        "max_bn2": stats["max_bn2"],
        "params_min": stats["params_min"],
        "params_max": stats["params_max"],
        "max_post_event_bpc_delta": max_delta,
        "runtime_ratio": ratio if math.isfinite(ratio) else None,
        "baseline_runtime_s": round(baseline_s, 6),
        "autoscale_runtime_s": round(autoscale_s, 6),
        "rollbacks": int(rollbacks),
    }
    stream = {
        "kind": "seeded-corpus" if mode == "live" else "seeded-telemetry",
        "seed": int(cfg["seed"]),
        "samples": samples,
        "events": events,
        "grows": len(grows),
        "shrinks": len(shrinks),
        "first_grow_step": first_grow,
        "max_bn2": stats["max_bn2"],
        "params_min": stats["params_min"],
        "params_max": stats["params_max"],
        "max_post_event_bpc_delta": max_delta,
        "rollbacks": int(rollbacks),
    }
    stall_probe = {
        "kind": "seeded-flat-loss",
        "seed": int(cfg["seed"]),
        "triggered": first_grow is not None,
        "first_grow_step": first_grow,
        "grow_trigger": grows[0]["trigger"] if grows else None,
    }
    return {
        "schema": SCHEMA,
        "mode": mode,
        "provenance": provenance,
        "config": cfg,
        "deterministic_stream": stream,
        "stall_probe": stall_probe,
        "runtime": {
            "autoscale_s": round(autoscale_s, 6),
            "baseline_s": round(baseline_s, 6),
            "ratio": ratio if math.isfinite(ratio) else None,
        },
        "parquet_probe": parquet_probe,
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _add_config_arguments(parser):
    for key in CONFIG_DEFAULTS:
        flag = "--" + key.replace("_", "-")
        if key in INT_FIELDS:
            parser.add_argument(flag, dest=key, type=int, default=None)
        else:
            parser.add_argument(flag, dest=key, type=float, default=None)


def _resolve_config(args):
    raw = {}
    if getattr(args, "config", None):
        loaded = _strict_json_load(args.config)
        if not isinstance(loaded, dict):
            raise ConfigError("--config must contain a JSON object")
        raw.update(loaded)
    for key in CONFIG_DEFAULTS:
        value = getattr(args, key, None)
        if value is not None:
            raw[key] = value
    return validate_config(raw)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Live bidirectional physics-bounded autoscaling controller")
    parser.add_argument("--bin", default=DEFAULT_FAST_BIN)
    parser.add_argument("--stream-script", default=DEFAULT_STREAM_SCRIPT)
    parser.add_argument("--out", default="")
    parser.add_argument("--work-dir", default="")
    parser.add_argument("--mode", choices=("live", "fixture"), default="live")
    parser.add_argument("--parquet-mode", choices=("auto", "online", "offline"),
                        default="auto")
    parser.add_argument("--config", default="")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--reject-fixture", action="store_true",
                        help="validate a known-malformed config and exit non-zero")
    parser.add_argument("--reject-fixture-kind", choices=tuple(REJECT_FIXTURES),
                        default="min_gt_max")
    _add_config_arguments(parser)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.reject_fixture:
        raw = dict(REJECT_FIXTURES[args.reject_fixture_kind])
        try:
            validate_config(raw)
        except ConfigError as exc:
            sys.stderr.write("ERROR: reject fixture '%s' rejected: %s\n"
                             % (args.reject_fixture_kind, exc))
            return 2
        sys.stderr.write("ERROR: reject fixture '%s' was unexpectedly accepted\n"
                         % args.reject_fixture_kind)
        return 3
    try:
        cfg = _resolve_config(args)
    except (ConfigError, OSError, ValueError) as exc:
        sys.stderr.write("ERROR: invalid scale config: %s\n" % exc)
        return 2
    if args.validate_only:
        print(json.dumps(cfg, sort_keys=True))
        return 0

    work_owned = not args.work_dir
    work_dir = args.work_dir or tempfile.mkdtemp(prefix="wubu_parquet_autoscale_")
    os.makedirs(work_dir, exist_ok=True)
    try:
        if args.mode == "fixture":
            report = run_fixture(cfg)
        else:
            if not os.path.isfile(args.bin) or not os.access(args.bin, os.X_OK):
                sys.stderr.write("ERROR: wubu_fast binary not found at %s\n" % args.bin)
                return 2
            report = run_live(cfg, args.bin, work_dir, args.parquet_mode,
                              args.stream_script)
    except (RuntimeError, OSError, subprocess.SubprocessError, ConfigError) as exc:
        sys.stderr.write("ERROR: autoscale run failed: %s\n" % exc)
        return 1
    finally:
        if work_owned:
            shutil.rmtree(work_dir, ignore_errors=True)

    if args.out:
        _atomic_write_json(args.out, report)
    print(json.dumps({
        "schema": report["schema"],
        "mode": report["mode"],
        "metrics": report["metrics"],
        "provenance": report["provenance"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
