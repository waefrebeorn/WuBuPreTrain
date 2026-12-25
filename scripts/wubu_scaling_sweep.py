#!/usr/bin/env python3
"""Controlled compute-optimal architecture sweep for WuBu pretraining.

Each architecture in the sweep config is trained for the same wall-clock budget
on the same real training corpus, then evaluated on held-out validation data.
The sweep reports exact measured tok/s, parameter count, tokens trained, and
validation BPC so architecture decisions are driven by measurements.

The sweep config is data (JSON), never baked into C defaults: shapes, budget,
optimizer flags and data paths all come from the config or CLI.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time

PARAMS_RE = re.compile(r"Training (\d+) params")
DONE_RE = re.compile(
    r"Done! steps=(\d+) tokens=(\d+) time=([0-9.]+)s \(([0-9.]+) tok/s\)"
)
EVAL_RE = re.compile(
    r"OVERALL val \((\d+) tok\): loss=([0-9.]+)\s+BPC=([0-9.]+)\s+PPL=([0-9.]+)"
)


def run(cmd, timeout):
    started = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    elapsed = time.monotonic() - started
    return proc.returncode, proc.stdout + proc.stderr, elapsed


def train_one(bin_path, cfg, entry, train_path, tmp_dir):
    ckpt = os.path.join(tmp_dir, "wubu_sweep_%s.wubu" % entry["name"])
    cmd = [
        bin_path,
        "--train", train_path,
        "--save", ckpt,
        "--d-model", str(entry["d_model"]),
        "--n-layers", str(entry["n_layers"]),
        "--n-heads", str(entry["n_heads"]),
        "--ctx-len", str(entry["ctx_len"]),
        "--ff", str(entry["ff"]),
        "--batch", str(cfg.get("batch", 16)),
        "--workers", str(cfg.get("workers", 4)),
        "--lr", str(cfg.get("lr", 0.0008)),
        "--seed", str(cfg.get("seed", 42)),
        "--max-seconds", str(cfg.get("max_seconds", 30)),
    ] + list(cfg.get("common_flags", []))
    rc, out, elapsed = run(cmd, timeout=max(60, int(cfg.get("max_seconds", 30)) * 6))
    params_m = PARAMS_RE.search(out)
    done_m = DONE_RE.search(out)
    result = {
        "name": entry["name"],
        "label": entry.get("label", entry["name"]),
        "d_model": entry["d_model"],
        "n_layers": entry["n_layers"],
        "n_heads": entry["n_heads"],
        "ctx_len": entry["ctx_len"],
        "d_ff": entry["ff"],
        "returncode": rc,
        "wall_seconds": round(elapsed, 3),
        "params": int(params_m.group(1)) if params_m else None,
        "steps": int(done_m.group(1)) if done_m else None,
        "tokens": int(done_m.group(2)) if done_m else None,
        "train_seconds": float(done_m.group(3)) if done_m else None,
        "tok_s": float(done_m.group(4)) if done_m else None,
        "checkpoint": ckpt,
    }
    if done_m and done_m.group(2) and params_m:
        tokens = int(done_m.group(2))
        params = int(params_m.group(1))
        result["tokens_per_param"] = round(tokens / max(1, params), 4)
    return result


def eval_one(bin_path, ckpt, val_path):
    rc, out, elapsed = run([bin_path, "--eval", ckpt, "--val", val_path], timeout=300)
    match = EVAL_RE.search(out)
    result = {"returncode": rc, "eval_seconds": round(elapsed, 3), "val_path": val_path}
    if match:
        result.update({
            "val_tokens": int(match.group(1)),
            "val_loss": float(match.group(2)),
            "val_bpc": float(match.group(3)),
            "val_ppl": float(match.group(4)),
        })
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="WuBu compute-optimal architecture sweep")
    parser.add_argument("--config", default="research/scaling_sweep_config.json")
    parser.add_argument("--bin", default="./wubu_fast")
    parser.add_argument("--train", default="/workspace/WuBuPreTrain/data/wubu_train.txt")
    parser.add_argument("--val", default="/workspace/WuBuPreTrain/data/val_fineweb_edu.txt")
    parser.add_argument("--val-secondary", default="/workspace/WuBuPreTrain/data/wubu_val.txt")
    parser.add_argument("--out", default="checkpoints/scaling_sweep.json")
    parser.add_argument("--seconds", type=float, default=None,
                        help="override max_seconds from the sweep config")
    args = parser.parse_args(argv)

    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = json.load(handle)
    if args.seconds is not None:
        cfg["max_seconds"] = args.seconds

    tmp_dir = os.path.join(os.environ.get("TMPDIR", "/tmp"), "wubu_scaling_sweep")
    os.makedirs(tmp_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    results = []
    for entry in cfg["configs"]:
        print("== sweeping %s (%s) ==" % (entry["name"], entry.get("label", "")), file=sys.stderr)
        trained = train_one(args.bin, cfg, entry, args.train, tmp_dir)
        if trained["returncode"] != 0 or not trained["tokens"]:
            results.append(trained)
            print("  training failed rc=%s" % trained["returncode"], file=sys.stderr)
            continue
        trained["primary_val"] = eval_one(args.bin, trained["checkpoint"], args.val)
        trained["secondary_val"] = eval_one(args.bin, trained["checkpoint"], args.val_secondary)
        results.append(trained)
        print("  params=%s tok/s=%s primary_bpc=%s" % (
            trained["params"], trained["tok_s"],
            trained["primary_val"].get("val_bpc"),
        ), file=sys.stderr)

    report = {
        "harness": "wubu_scaling_sweep",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": os.path.abspath(args.config),
        "max_seconds": cfg.get("max_seconds"),
        "batch": cfg.get("batch"),
        "workers": cfg.get("workers"),
        "lr": cfg.get("lr"),
        "seed": cfg.get("seed"),
        "train_data": os.path.abspath(args.train),
        "primary_val_data": os.path.abspath(args.val),
        "secondary_val_data": os.path.abspath(args.val_secondary),
        "results": results,
    }
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    os.replace(tmp, args.out)
    print("wrote %s" % args.out)
    return 0 if all(r.get("returncode") == 0 for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
