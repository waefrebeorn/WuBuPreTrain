#!/usr/bin/env python3
"""WuBu G7 usable-model scorecard.

Reads ``config/usable_targets.json`` and reports, per target, the current
value, the target value and one of ``pass`` / ``fail`` / ``unmeasured``.

Facts come from two places only:

* the real ``wubu_fast`` path (checkpoint metadata, ``--eval --scorecard-json``,
  ``--stream-gen`` and ``--kvfs-bench`` probes), and
* explicitly collected measurement artifacts (for example a trained 1M NIAH,
  BFCL/IFEval or multimodal run).  Missing artifacts, missing fields or sample
  sizes below the target's ``min_n`` stay ``unmeasured`` -- an unmeasured
  target is never reported as passing.

When no checkpoint is supplied and none is found under ``checkpoints/``, the
tool trains a short smoke checkpoint that reproduces the live byte-model
architecture so the checkpoint-config, evaluation, streaming and pager probes
still run.  The smoke provenance is recorded in the JSON report.

Stdlib Python 3 only.  Exit codes: 0 report emitted (default), 1 ``--check``
gated failure, 2 usage/config error.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCHEMA = "wubu.usable_scorecard/1"
ROOT = Path(__file__).resolve().parent.parent

HEADER_FMT = "<8sIIQQddQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
WUBU_MAGIC = b"WUBUWUBU"

KV_U32 = 1
KV_F32 = 2
KV_F64 = 3
KV_STR = 4
KV_U64 = 5
KV_F32_ARR = 6
KV_U32_ARR = 7


def die(msg: str, code: int = 2) -> "NoReturn":  # type: ignore[name-defined]
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(code)


# ── checkpoint metadata (fast: header + KV region only) ─────────────────────


def read_ckpt_kv(path: Path) -> dict:
    """Read header + KV metadata without touching the tensor payload."""
    raw_size = path.stat().st_size
    with path.open("rb") as handle:
        header = handle.read(HEADER_SIZE)
        if len(header) < HEADER_SIZE:
            raise ValueError(f"checkpoint shorter than header: {path}")
        (
            magic,
            n_kv,
            _n_tensors,
            step,
            tokens_seen,
            best_val_bpc,
            _last_train_loss,
            _cksum,
        ) = struct.unpack(HEADER_FMT, header)
        if magic != WUBU_MAGIC:
            raise ValueError(f"bad magic in {path}: {magic!r}")
        kv: dict = {}
        # Bounded by file size so malformed metadata cannot loop forever.
        remaining = raw_size - HEADER_SIZE
        pos = 0
        for _ in range(n_kv):
            if pos + 4 > remaining:
                raise ValueError("truncated KV key length")
            (klen,) = struct.unpack("<I", handle.read(4))
            pos += 4
            if klen > remaining - pos:
                raise ValueError("truncated KV key")
            key = handle.read(klen).decode("utf-8", errors="replace")
            pos += klen
            if pos + 8 > remaining:
                raise ValueError("truncated KV type/length")
            vtype, vlen = struct.unpack("<II", handle.read(8))
            pos += 8
            if vlen > remaining - pos:
                raise ValueError(f"truncated KV value for {key}")
            vbytes = handle.read(vlen)
            pos += vlen
            if vtype == KV_U32 and vlen == 4:
                kv[key] = struct.unpack("<I", vbytes)[0]
            elif vtype == KV_F32 and vlen == 4:
                kv[key] = round(struct.unpack("<f", vbytes)[0], 7)
            elif vtype == KV_F64 and vlen == 8:
                kv[key] = struct.unpack("<d", vbytes)[0]
            elif vtype == KV_STR:
                kv[key] = vbytes.decode("utf-8", errors="replace")
            elif vtype == KV_U64 and vlen == 8:
                kv[key] = struct.unpack("<Q", vbytes)[0]
            # Arrays and unknown types are not needed by the scorecard.
    kv["_step"] = step
    kv["_tokens_seen"] = tokens_seen
    kv["_best_val_bpc"] = best_val_bpc
    return kv


# ── measurement helpers ─────────────────────────────────────────────────────


def run_cmd(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )


def dec(data: bytes | str | None) -> str:
    if data is None:
        return ""
    if isinstance(data, str):
        return data
    return data.decode("utf-8", errors="replace")


def make_smoke_corpus(tmpdir: Path) -> Path:
    pieces = []
    for rel in ("README.md", "docs/NOW.md"):
        path = ROOT / rel
        if path.is_file():
            pieces.append(path.read_text(errors="replace")[:32768])
    text = "\n".join(pieces) or "WuBu usable scorecard smoke corpus.\n" * 512
    corpus = tmpdir / "smoke_train.txt"
    corpus.write_text(text, encoding="utf-8")
    return corpus


def probe_checkpoint(binary: Path, checkpoint: Path, cfg: dict, args) -> dict:
    """Run --eval --scorecard-json and --stream-gen against a real checkpoint."""
    facts: dict = {
        "checkpoint": {
            "path": str(checkpoint),
            "cfg": cfg,
            "step": cfg.get("_step"),
            "tokens_seen": cfg.get("_tokens_seen"),
        },
        "eval": None,
        "stream": None,
    }
    if not binary.is_file():
        facts["errors"] = [f"wubu_fast binary not found: {binary}"]
        return facts

    with tempfile.TemporaryDirectory(prefix="wubu_usable_") as td:
        td_path = Path(td)
        val_path = td_path / "val.txt"
        if args.val and Path(args.val).is_file():
            val_path = Path(args.val)
        else:
            val_path.write_text(
                (ROOT / "docs/NOW.md").read_text(errors="replace")[:8192]
                if (ROOT / "docs/NOW.md").is_file()
                else "WuBu validation text.\n",
                encoding="utf-8",
            )
        sc_path = td_path / "scorecard.json"
        cmd = [
            str(binary),
            "--eval",
            str(checkpoint),
            "--val",
            str(val_path),
            "--eval-stride",
            str(args.eval_stride),
            "--scorecard-json",
            str(sc_path),
        ]
        try:
            proc = run_cmd(cmd, timeout=args.probe_timeout)
            if proc.returncode == 0 and sc_path.is_file():
                facts["eval"] = json.loads(sc_path.read_text(encoding="utf-8"))
            else:
                facts.setdefault("errors", []).append(
                    f"eval rc={proc.returncode}: {dec(proc.stderr).strip()[-300:]}"
                )
        except (subprocess.TimeoutExpired, OSError, json.JSONDecodeError) as exc:
            facts.setdefault("errors", []).append(f"eval failed: {exc}")

        # Streaming generation probe (bounded ring + real throughput).
        stream_cmd = [
            str(binary),
            "--load",
            str(checkpoint),
            "--stream-gen",
            "--tokens",
            str(args.stream_tokens),
            "--max-gen",
            str(args.stream_tokens),
            "--prompt",
            "WuBu",
            "--output-ring-slots",
            "8",
            "--seed",
            "1",
        ]
        try:
            proc = run_cmd(stream_cmd, timeout=args.probe_timeout)
            text = dec(proc.stderr) + "\n" + dec(proc.stdout)
            match = re.search(
                r"generated=(\d+).*?ring_count=(\d+)\s+ring_generated=(\d+)\s+"
                r"slots=(\d+)\s+([0-9.]+)\s+tok/s",
                text,
                re.S,
            )
            if proc.returncode == 0 and match:
                generated, ring_count, ring_generated, slots, tps = match.groups()
                facts["stream"] = {
                    "generated": int(generated),
                    "requested": args.stream_tokens,
                    "ring_count": int(ring_count),
                    "ring_generated": int(ring_generated),
                    "slots": int(slots),
                    "ring_bounded": int(int(ring_count) <= int(slots)),
                    "tok_per_s": float(tps),
                }
            else:
                facts.setdefault("errors", []).append(
                    f"stream-gen rc={proc.returncode}: {dec(proc.stderr).strip()[-300:]}"
                )
        except (subprocess.TimeoutExpired, OSError) as exc:
            facts.setdefault("errors", []).append(f"stream-gen failed: {exc}")
    return facts


def probe_kvfs(binary: Path, args) -> dict | None:
    """Run --kvfs-bench at the configured 1M window (synthetic pager fixture)."""
    if not binary.is_file() or not args.kvfs_probe:
        return None
    cmd = [
        str(binary),
        "--kvfs-bench",
        "--kvfs-bench-tokens",
        str(args.kvfs_tokens),
        "--kvfs-bench-needles",
        str(args.kvfs_needles),
        "--kvfs-bench-topk",
        str(args.kvfs_topk),
    ]
    try:
        proc = run_cmd(cmd, timeout=args.probe_timeout)
    except (subprocess.TimeoutExpired, OSError):
        return None
    match = re.search(
        r"KVFS-BENCH\].*?top1=([0-9.]+)\s+topk=([0-9.]+)\s+payload_verified=(\d+)",
        dec(proc.stdout),
    )
    if proc.returncode != 0 or not match:
        return None
    top1, topk, payload = match.groups()
    return {
        "tokens": args.kvfs_tokens,
        "needles": args.kvfs_needles,
        "topk": args.kvfs_topk,
        "top1_rate": float(top1),
        "topk_rate": float(topk),
        "payload_verified": int(payload),
    }


# ── code-limit parser ───────────────────────────────────────────────────────


def eval_int_expr(expr: str) -> int | None:
    expr = re.sub(r"(?<=\d)[uUlL]{1,3}\b", "", expr.strip())
    try:
        node = ast.parse(expr.strip(), mode="eval").body
    except SyntaxError:
        return None

    def walk(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return int(n.value)
        if isinstance(n, ast.BinOp):
            left, right = walk(n.left), walk(n.right)
            if left is None or right is None:
                return None
            if isinstance(n.op, ast.Add):
                return left + right
            if isinstance(n.op, ast.Sub):
                return left - right
            if isinstance(n.op, ast.Mult):
                return left * right
            if isinstance(n.op, ast.FloorDiv):
                return left // right if right else None
            if isinstance(n.op, ast.Pow):
                return left ** right
            return None
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            v = walk(n.operand)
            return None if v is None else -v
        return None

    return walk(node)


def read_code_limits(specs: list[dict]) -> dict:
    out: dict = {}
    cache: dict[str, str] = {}
    for spec in specs:
        path = ROOT / spec["file"]
        if path not in cache:
            cache[path] = path.read_text(errors="replace") if path.is_file() else ""
        symbol = spec["symbol"]
        match = re.search(
            rf"^\s*#\s*define\s+{re.escape(symbol)}\s+(.+?)\s*(?:/\*.*)?$",
            cache[path],
            re.M,
        )
        if not match:
            continue
        expr = match.group(1).split("//")[0].strip()
        value = eval_int_expr(expr)
        if value is not None:
            out[symbol] = value
    return out


# ── artifact lookup ─────────────────────────────────────────────────────────


def dotted_get(obj, path: str):
    cur = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def lookup_artifact(artifacts: dict | None, spec: dict):
    if not artifacts:
        return None, "artifact not present"
    raw = dotted_get(artifacts, spec["json_path"])
    if raw is None:
        return None, f"artifact field missing: {spec['json_path']}"
    min_n = spec.get("min_n", 0)
    if min_n:
        n_field = spec.get("n_field")
        n_val = dotted_get(artifacts, n_field) if n_field else None
        if n_val is None or float(n_val) < float(min_n):
            return None, f"artifact n={n_val} < min_n={min_n}"
    return raw, f"artifact {spec['json_path']}"


# ── target evaluation ───────────────────────────────────────────────────────


def compare(value, comparator: str, target) -> bool | None:
    try:
        v = float(value)
        t = float(target)
    except (TypeError, ValueError):
        return None
    if comparator == ">=":
        return v >= t
    if comparator == "<=":
        return v <= t
    if comparator == "==":
        return v == t
    if comparator == ">":
        return v > t
    if comparator == "<":
        return v < t
    return None


def measure_target(target: dict, facts: dict):
    spec = target["measurement"]
    kind = spec["type"]
    if kind == "checkpoint_cfg":
        if not facts.get("checkpoint"):
            return None, "no checkpoint"
        field = spec["field"]
        if field == "params":
            ev = facts.get("eval") or {}
            if "params" in ev:
                return ev["params"], "wubu_fast --eval scorecard params"
            return None, "params unavailable"
        val = facts["checkpoint"]["cfg"].get(field)
        return val, f"checkpoint metadata {field}"
    if kind == "eval_scorecard":
        ev = facts.get("eval")
        if not ev:
            return None, "eval scorecard unavailable"
        field = spec["field"]
        if field == "weight_bytes":
            wb = ev.get("weight_mb")
            if wb is None:
                return None, "weight_mb missing"
            return float(wb) * 1024.0 * 1024.0, "eval scorecard weight_mb"
        return ev.get(field), f"eval scorecard {field}"
    if kind == "stream_probe":
        st = facts.get("stream")
        if not st:
            return None, "stream probe unavailable"
        return st.get(spec["field"]), "--stream-gen probe"
    if kind == "kvfs_probe":
        kv = facts.get("kvfs")
        if not kv:
            return None, "kvfs benchmark unavailable"
        return kv.get(spec["field"]), "--kvfs-bench probe"
    if kind == "code_limit":
        val = facts.get("code_limits", {}).get(spec["symbol"])
        return val, f"{spec['file']}:{spec['symbol']}"
    if kind == "artifact":
        val, source = lookup_artifact(facts.get("artifacts"), spec)
        return val, source
    return None, f"unknown measurement type {kind}"


def evaluate(targets: list[dict], facts: dict) -> list[dict]:
    results = []
    for target in targets:
        value, source = measure_target(target, facts)
        if value is None:
            status = "unmeasured"
            current = None
        else:
            verdict = compare(value, target["comparator"], target["target"])
            if verdict is None:
                status = "unmeasured"
                current = None
            else:
                status = "pass" if verdict else "fail"
                current = value
        results.append(
            {
                "id": target["id"],
                "area": target.get("area"),
                "title": target.get("title"),
                "unit": target.get("unit"),
                "comparator": target["comparator"],
                "target": target["target"],
                "current": current,
                "status": status,
                "required": bool(target.get("required", False)),
                "source": source,
                "note": target.get("note", ""),
            }
        )
    return results


# ── main ────────────────────────────────────────────────────────────────────


def resolve_checkpoint(args, binary: Path):
    if args.checkpoint:
        path = Path(args.checkpoint)
        if not path.is_file():
            die(f"checkpoint not found: {path}")
        return path, "explicit"
    ckpt_dir = Path(args.checkpoints_dir)
    if ckpt_dir.is_dir():
        candidates = sorted(
            ckpt_dir.glob("*.wubu"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        if candidates:
            return candidates[0], "newest-in-checkpoints-dir"
    if args.no_smoke_train or not binary.is_file():
        return None, "none"

    tmpdir = Path(tempfile.mkdtemp(prefix="wubu_usable_smoke_"))
    corpus = make_smoke_corpus(tmpdir)
    ckpt = tmpdir / "smoke.wubu"
    cmd = [
        str(binary),
        "--train",
        str(corpus),
        "--val",
        str(corpus),
        "--d-model",
        "128",
        "--n-layers",
        "4",
        "--n-heads",
        "8",
        "--ff",
        "256",
        "--ctx-len",
        "128",
        "--attn-window",
        "16",
        "--vocab-size",
        "256",
        "--steps",
        str(args.smoke_steps),
        "--batch",
        "2",
        "--workers",
        "1",
        "--seed",
        "1729",
        "--save",
        str(ckpt),
    ]
    proc = run_cmd(cmd, timeout=args.probe_timeout)
    if proc.returncode != 0 or not ckpt.is_file():
        print(
            f"WARNING: smoke train failed rc={proc.returncode}: "
            f"{dec(proc.stderr).strip()[-300:]}",
            file=sys.stderr,
        )
        return None, "smoke-train-failed"
    return ckpt, "smoke-train"


def format_current(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        if abs(value) >= 1e9:
            return f"{value:.3e}"
        if abs(value) >= 1000:
            return f"{value:.1f}"
        return f"{value:.4f}"
    return str(value)


def print_table(results: list[dict]) -> None:
    print(f"{'STATUS':<11} {'ID':<40} {'CURRENT':<14} {'TARGET':<14} SOURCE")
    print("-" * 100)
    for item in results:
        badge = {
            "pass": "PASS",
            "fail": "FAIL",
            "unmeasured": "UNMEASURED",
        }[item["status"]]
        current = format_current(item["current"])
        target = f"{item['comparator']} {format_current(item['target'])}"
        print(
            f"{badge:<11} {item['id']:<40} {current:<14} {target:<14} {item['source']}"
        )


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--targets",
        default=str(ROOT / "config/usable_targets.json"),
        help="machine-readable target config",
    )
    parser.add_argument("--bin", default=str(ROOT / "wubu_fast"))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--checkpoints-dir", default=str(ROOT / "checkpoints"))
    parser.add_argument("--val", default=None, help="held-out text for --eval")
    parser.add_argument(
        "--measurements",
        action="append",
        default=[],
        help="collected measurement artifact JSON (repeatable)",
    )
    parser.add_argument(
        "--artifact",
        default=str(ROOT / "obj/gate/usable_measurements.json"),
        help="default collected measurement artifact path",
    )
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--no-smoke-train", action="store_true")
    parser.add_argument("--no-kvfs-probe", dest="kvfs_probe", action="store_false")
    parser.add_argument("--stream-tokens", type=int, default=64)
    parser.add_argument("--kvfs-tokens", type=int, default=1048576)
    parser.add_argument("--kvfs-needles", type=int, default=16)
    parser.add_argument("--kvfs-topk", type=int, default=1)
    parser.add_argument("--eval-stride", type=int, default=16)
    parser.add_argument("--smoke-steps", type=int, default=4)
    parser.add_argument("--probe-timeout", type=float, default=180.0)
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 1 unless every required target is measured and passes",
    )
    args = parser.parse_args(argv)

    targets_path = Path(args.targets)
    if not targets_path.is_file():
        die(f"target config not found: {targets_path}")
    config = json.loads(targets_path.read_text(encoding="utf-8"))
    targets = config.get("targets", [])
    if not targets:
        die("target config has no targets")

    binary = Path(args.bin).resolve()
    ckpt_path, ckpt_kind = resolve_checkpoint(args, binary)
    facts: dict = {"errors": []}
    if ckpt_path is not None:
        try:
            cfg = read_ckpt_kv(ckpt_path)
        except (OSError, ValueError) as exc:
            die(f"cannot read checkpoint metadata: {exc}")
        facts.update(probe_checkpoint(binary, ckpt_path, cfg, args))
        facts["checkpoint"]["kind"] = ckpt_kind
    facts["kvfs"] = probe_kvfs(binary, args)
    if ckpt_kind == "smoke-train" and ckpt_path is not None:
        shutil.rmtree(ckpt_path.parent, ignore_errors=True)

    artifact_sources = []
    artifacts: dict = {}
    for path_str in [args.artifact] + list(args.measurements):
        path = Path(path_str)
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                die(f"invalid measurement artifact {path}: {exc}")
            artifacts = _deep_merge(artifacts, data)
            artifact_sources.append(str(path))
    facts["artifacts"] = artifacts or None
    facts["artifact_sources"] = artifact_sources

    limit_specs = [
        t["measurement"]
        for t in targets
        if t["measurement"].get("type") == "code_limit"
    ]
    facts["code_limits"] = read_code_limits(limit_specs)

    results = evaluate(targets, facts)
    counts = {
        "pass": sum(1 for r in results if r["status"] == "pass"),
        "fail": sum(1 for r in results if r["status"] == "fail"),
        "unmeasured": sum(1 for r in results if r["status"] == "unmeasured"),
    }
    counts["required_unmeasured"] = sum(
        1 for r in results if r["status"] == "unmeasured" and r["required"]
    )
    summary = {
        "checkpoint": (
            {"path": str(ckpt_path), "kind": ckpt_kind} if ckpt_path else None
        ),
        "measurements": {
            "checkpoint_cfg": facts.get("checkpoint", {}).get("cfg"),
            "eval": facts.get("eval"),
            "stream": facts.get("stream"),
            "kvfs": facts.get("kvfs"),
            "code_limits": facts.get("code_limits"),
            "artifacts": artifact_sources,
        },
        "errors": facts.get("errors", []),
    }

    print("WuBu usable-model scorecard (goal G7)")
    print(f"  checkpoint: {summary['checkpoint']}")
    print(f"  artifacts : {artifact_sources or 'none'}")
    if facts.get("errors"):
        print(f"  probe errors: {facts['errors']}")
    print()
    print_table(results)
    print()
    print(
        "Summary: "
        f"{counts['pass']} pass, {counts['fail']} fail, "
        f"{counts['unmeasured']} unmeasured "
        f"({counts['required_unmeasured']} required unmeasured)"
    )

    payload = {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "goal": config.get("goal", "G7"),
        "targets_schema": config.get("schema"),
        "summary": summary,
        "counts": counts,
        "targets": results,
    }
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")
        os.replace(tmp, out)
        print(f"JSON written: {out}")

    if args.check:
        required_failed = [
            r for r in results if r["required"] and r["status"] != "pass"
        ]
        if required_failed:
            print(
                f"CHECK FAILED: {len(required_failed)} required target(s) "
                "are fail or unmeasured"
            )
            return 1
    return 0


def _deep_merge(dst: dict, src: dict) -> dict:
    for key, val in src.items():
        if isinstance(val, dict) and isinstance(dst.get(key), dict):
            _deep_merge(dst[key], val)
        else:
            dst[key] = val
    return dst


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
