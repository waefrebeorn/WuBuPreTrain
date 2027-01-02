#!/usr/bin/env python3
"""Bidirectional checkpoint exchange between independent WuBu training nodes.

Both the cloud CPU host (``grokbot``) and the RTX laptop (``hermes``) run::

    python3 scripts/wubu_peer_sync.py sync \\
        --repo OWNER/NAME --node NAME --ckpt-dir DIR --bin PATH --val PATH [--val PATH]

What ``sync`` does, in order:

1. Publishes this node's ``DIR/wubu.best.wubu`` plus a JSON manifest to
   ``peers/<node>/`` in the shared Hugging Face model repo (or a local
   directory transport when ``WUBU_PEER_SYNC_TRANSPORT=local:<dir>``).
2. Exchanges the small validation files once under ``val/<sha256>.txt`` so
   both nodes always measure the same bytes.
3. Pulls every other node's manifest and checkpoint, verifies the sha256,
   checks geometry compatibility, and re-evaluates *both* the peer and the
   local checkpoint on the union of validation files.
4. Adopts the best peer only when it beats the local overall val BPC and does
   not regress any domain beyond the tolerance; otherwise, when the two
   checkpoints share a common ancestor and shapes match, it tries the existing
   ``wubu_aether_outer`` merge and applies the same acceptance test.
5. Writes an accepted replacement to ``DIR/peer_adopt.wubu`` and backs up the
   replaced local checkpoint to ``DIR/peer_backup.wubu``. ``DIR/wubu.wubu`` is
   never touched directly.

Only the standard library is used. The Hugging Face token is read solely from
the HF_TOKEN environment variable by ``tools/gpu_cluster/transport.py``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.gpu_cluster import ckpt as ckpt_mod
from scripts import wubu_universal_merge as universal_merge_mod
from tools.gpu_cluster.protocol import OuterSpec, sha256_file
from tools.gpu_cluster.transport import (
    LocalDirTransport,
    MissingKey,
    Transport,
    TransportError,
    make_transport,
)

MANIFEST_SCHEMA = "wubu.peer_sync.manifest"
RESULT_SCHEMA = "wubu.peer_sync.result"
STATE_SCHEMA = "wubu.peer_sync.state"
VAL_KEY_TEMPLATE = "val/{sha}.txt"
PEER_KEY_TEMPLATE = "peers/{node}"

OVERALL_RE = re.compile(
    r"OVERALL val \((\d+) tok\): loss=([0-9.eE+-]+)\s+BPC=([0-9.eE+-]+)\s+"
    r"PPL=([0-9.eE+-]+)\s+max_bn2=([0-9.eE+-]+)"
)
DOMAIN_RE = re.compile(
    r"domain\s+(\S+)\s+\((\d+) tok\): loss=([0-9.eE+-]+)\s+BPC=([0-9.eE+-]+)\s+PPL=([0-9.eE+-]+)"
)


class PeerSyncError(RuntimeError):
    """Fatal local setup error (never raised for an unusable peer)."""


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _tolerance() -> float:
    raw = os.environ.get("WUBU_PEER_SYNC_TOLERANCE", "0.0")
    try:
        value = float(raw)
    except ValueError:
        return 0.0
    return value if math.isfinite(value) and value >= 0.0 else 0.0


def _make_transport(repo: str) -> Transport:
    spec = os.environ.get("WUBU_PEER_SYNC_TRANSPORT", "").strip()
    if spec.startswith("local:"):
        return LocalDirTransport(spec[len("local:"):])
    if spec.startswith("hf:"):
        return make_transport(spec, token_env="HF_TOKEN")
    return make_transport(f"hf:{repo}", token_env="HF_TOKEN")


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def _domain_name(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem) or "domain"


def eval_checkpoint(binary: str, checkpoint: Path, vals: list[tuple[str, Path]]) -> dict[str, Any]:
    """Evaluate ``checkpoint`` on every validation file and parse per-domain BPC."""
    if not vals:
        raise PeerSyncError("at least one validation file is required")
    domain_spec = ",".join(f"{name}:{path}" for name, path in vals)
    cmd = [
        str(binary), "--eval", str(checkpoint),
        "--val", str(vals[0][1]),
        "--val-domains", domain_spec,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0:
        raise RuntimeError(
            f"eval failed rc={proc.returncode}: {(proc.stderr or proc.stdout)[-800:]}"
        )
    out = proc.stdout
    domains: dict[str, float] = {}
    tokens: dict[str, int] = {}
    for match in DOMAIN_RE.finditer(out):
        name = match.group(1)
        tokens[name] = int(match.group(2))
        domains[name] = float(match.group(4))
    if not domains:
        overall_match = OVERALL_RE.search(out)
        if overall_match:
            first = vals[0][0]
            domains[first] = float(overall_match.group(3))
            tokens[first] = int(overall_match.group(1))
    if not domains:
        raise RuntimeError("eval produced no finite BPC")
    for value in domains.values():
        if not math.isfinite(value):
            raise RuntimeError("eval produced a non-finite BPC")
    total_tokens = sum(tokens.get(name, 0) for name in domains)
    if total_tokens > 0:
        overall = sum(domains[name] * tokens.get(name, 0) for name in domains) / total_tokens
    else:
        overall = sum(domains.values()) / len(domains)
    return {"bpc": overall, "domains": domains, "tokens": tokens}


def _accepts(local: dict[str, Any], candidate: dict[str, Any], tolerance: float) -> tuple[bool, str]:
    if not math.isfinite(candidate["bpc"]) or not math.isfinite(local["bpc"]):
        return False, "non_finite_bpc"
    if candidate["bpc"] >= local["bpc"]:
        return False, f"not_better_overall:{candidate['bpc']:.6f}>={local['bpc']:.6f}"
    for name, local_bpc in local["domains"].items():
        if name not in candidate["domains"]:
            return False, f"missing_domain:{name}"
        if candidate["domains"][name] > local_bpc + tolerance:
            return False, (
                f"domain_regression:{name}:{candidate['domains'][name]:.6f}"
                f">{local_bpc:.6f}+{tolerance:g}"
            )
    return True, "ok"


# --------------------------------------------------------------------------
# Node state / manifests
# --------------------------------------------------------------------------

def _load_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _record_vals(val_paths: list[str]) -> list[dict[str, Any]]:
    records = []
    for raw in val_paths:
        path = Path(raw)
        if not path.is_file():
            raise PeerSyncError(f"validation file not found: {path}")
        data = path.read_bytes()
        records.append({
            "name": _domain_name(path),
            "path": path,
            "sha256": _sha256_bytes(data),
            "bytes": len(data),
        })
    return records


def _publish(transport: Transport, node: str, ckpt_dir: Path, best: Path,
             val_records: list[dict[str, Any]], local_eval: dict[str, Any],
             summary: dict[str, Any], state: dict[str, Any],
             binary: str) -> dict[str, Any]:
    for rec in val_records:
        key = VAL_KEY_TEMPLATE.format(sha=rec["sha256"])
        if not transport.exists(key):
            transport.put_bytes(key, rec["path"].read_bytes())
    ckpt_key = f"{PEER_KEY_TEMPLATE.format(node=node)}/wubu.best.wubu"
    manifest_key = f"{PEER_KEY_TEMPLATE.format(node=node)}/manifest.json"
    ckpt_sha = sha256_file(best)
    keep_remote = False
    remote_eval = None
    if transport.exists(ckpt_key) and _remote_sha(transport, ckpt_key) != ckpt_sha:
        # Re-score the already published best with this binary and these
        # validation files before replacing it. A later checkpoint, or the
        # same checkpoint scored by a changed evaluator, must not erase a
        # better published best. Archive the published file first.
        with tempfile.TemporaryDirectory(prefix="wubu_peer_best_") as tmp:
            remote_best = Path(tmp) / "remote.best.wubu"
            try:
                transport.get_file(ckpt_key, remote_best)
                remote_sha = sha256_file(remote_best)
                archive_key = (
                    f"{PEER_KEY_TEMPLATE.format(node=node)}/archive/"
                    f"{remote_sha}.wubu"
                )
                if not transport.exists(archive_key):
                    transport.put_file(archive_key, remote_best)
                remote_eval = eval_checkpoint(
                    binary, remote_best,
                    [(rec["name"], rec["path"]) for rec in val_records],
                )
            except (MissingKey, TransportError, OSError, RuntimeError, PeerSyncError):
                remote_eval = None
                remote_sha = ""
            if remote_eval is None:
                keep_remote = True
            elif float(remote_eval["bpc"]) < float(local_eval["bpc"]):
                keep_remote = True
            if keep_remote:
                sys.stderr.write(
                    "[wubu-peer-sync] kept published best "
                    f"{remote_sha[:12]} "
                    f"remote_bpc={None if remote_eval is None else remote_eval['bpc']} "
                    f"local_bpc={local_eval['bpc']:.5f}\n"
                )
                if transport.exists(manifest_key):
                    try:
                        return transport.get_json(manifest_key)
                    except (MissingKey, TransportError, ValueError):
                        pass
                return {
                    "schema": MANIFEST_SCHEMA,
                    "node": node,
                    "sha256": remote_sha,
                    "bpc": None if remote_eval is None else float(remote_eval["bpc"]),
                    "kept_published_best": True,
                }
    if not transport.exists(ckpt_key) or _remote_sha(transport, ckpt_key) != ckpt_sha:
        transport.put_file(ckpt_key, best)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "node": node,
        "git_commit": _git_commit(),
        "step": int(summary.get("step") or 0),
        "tokens_seen": int(summary.get("tokens_seen") or 0),
        "sha256": ckpt_sha,
        "size_bytes": int(best.stat().st_size),
        "bpc": float(local_eval["bpc"]),
        "domains": {k: float(v) for k, v in sorted(local_eval["domains"].items())},
        "val_files": [
            {"name": rec["name"], "sha256": rec["sha256"], "bytes": rec["bytes"]}
            for rec in val_records
        ],
        "checkpoint_key": ckpt_key,
        "base_sha256": state.get("base_sha256", ""),
        "lineage": list(state.get("lineage") or []),
        "updated_at": _utc_now(),
    }
    transport.put_json(f"{PEER_KEY_TEMPLATE.format(node=node)}/manifest.json", manifest)
    return manifest


def _remote_sha(transport: Transport, key: str) -> str:
    try:
        return _sha256_bytes(transport.get_bytes(key))
    except (MissingKey, TransportError):
        return ""


def _peer_checkpoint_key(peer: dict[str, Any]) -> str:
    """Resolve current manifests and legacy hive manifests.

    Legacy hive manifests store a bare filename in "checkpoint", relative to
    peers/<node>/. An explicit checkpoint_key always takes precedence.
    """
    current = peer.get("checkpoint_key")
    if current:
        return str(current)
    legacy = peer.get("checkpoint")
    if not isinstance(legacy, str) or not legacy.strip():
        return ""
    legacy = legacy.strip()
    parts = legacy.split("/")
    if legacy.startswith("/") or chr(92) in legacy or any(part in ("", ".", "..") for part in parts):
        return ""
    if len(parts) == 1:
        node = str(peer.get("node") or "")
        if not node or "/" in node or node in (".", ".."):
            return ""
        return f"{PEER_KEY_TEMPLATE.format(node=node)}/{legacy}"
    if len(parts) >= 3 and parts[0] == "peers":
        return legacy
    return ""


def _peer_manifests(transport: Transport, self_node: str) -> list[dict[str, Any]]:
    manifests = []
    try:
        keys = transport.list_keys("peers/")
    except (TransportError, OSError) as exc:
        sys.stderr.write(f"[wubu-peer-sync] WARN: peer listing failed: {exc}\n")
        return manifests
    for key in keys:
        if not key.endswith("/manifest.json"):
            continue
        try:
            manifest = transport.get_json(key)
        except (MissingKey, TransportError, ValueError):
            continue
        node = str(manifest.get("node") or "")
        if not node or node == self_node:
            continue
        manifests.append(manifest)
    manifests.sort(key=lambda item: str(item.get("node")))
    return manifests


def _resolve_vals(transport: Transport, peer: dict[str, Any], local_records: list[dict[str, Any]],
                  cache_dir: Path) -> list[tuple[str, Path]] | None:
    """Return the union of local and peer validation files as (name, path)."""
    union: dict[str, tuple[str, Path]] = {}
    for rec in local_records:
        union[rec["sha256"]] = (rec["name"], rec["path"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    for rec in peer.get("val_files") or []:
        sha = str(rec.get("sha256") or "")
        name = str(rec.get("name") or "domain")
        if not sha:
            return None
        if sha in union:
            continue
        key = VAL_KEY_TEMPLATE.format(sha=sha)
        dest = cache_dir / f"{sha}.txt"
        try:
            if not dest.is_file():
                data = transport.get_bytes(key)
                if _sha256_bytes(data) != sha:
                    return None
                dest.write_bytes(data)
            elif sha256_file(dest) != sha:
                return None
        except (MissingKey, TransportError, OSError):
            return None
        union[sha] = (name, dest)
    seen_names: dict[str, str] = {}
    out: list[tuple[str, Path]] = []
    for sha, (name, path) in union.items():
        label = name
        if label in seen_names and seen_names[label] != sha:
            label = f"{name}_{sha[:8]}"
        seen_names[label] = sha
        out.append((label, path))
    out.sort(key=lambda item: item[0])
    return out


def _compatible(local_summary: dict[str, Any], peer_summary: dict[str, Any]) -> list[str]:
    reasons = ckpt_mod.validate_summary(peer_summary)
    reasons.extend(ckpt_mod.geometry_mismatches(local_summary, peer_summary))
    return reasons


def _common_ancestor(state: dict[str, Any], peer: dict[str, Any],
                     local_sha: str, peer_sha: str) -> bool:
    local_lineage = {str(item) for item in state.get("lineage") or []}
    peer_lineage = {str(item) for item in peer.get("lineage") or []}
    if local_lineage & peer_lineage:
        return True
    local_base = str(state.get("base_sha256") or "")
    peer_base = str(peer.get("base_sha256") or "")
    if local_base and local_base == peer_base:
        return True
    return peer_sha == local_base or local_sha == peer_base


def _find_outer_bin(binary: str) -> str | None:
    override = os.environ.get("WUBU_PEER_SYNC_OUTER_BIN", "").strip()
    if override:
        return override if Path(override).is_file() else None
    sibling = Path(binary).resolve().parent / "wubu_aether_outer"
    if sibling.is_file():
        return str(sibling)
    return shutil.which("wubu_aether_outer")


def _try_merge(outer_bin: str, local_best: Path, peer_ckpt: Path,
               workdir: Path) -> tuple[Path | None, dict[str, Any]]:
    merged = workdir / "outer_merge.wubu"
    spec = OuterSpec(outer_lr=0.5, momentum=0.0, staleness_decay=0.0, consensus_blend=0.0)
    result = universal_merge_mod.merge(
        local_best,
        [{"path": peer_ckpt, "weight": 1.0, "staleness": 0.0}],
        merged,
        outer_bin=outer_bin,
        outer_spec=spec,
        step_add=0,
        tokens_add=0,
        round_id=0,
        json_out=workdir / "outer_merge.json",
        timeout=600.0,
    )
    if not result.get("accepted"):
        return None, result
    return (merged if merged.is_file() else None), result


def _backup_and_adopt(ckpt_dir: Path, source: Path, local_best: Path) -> Path:
    drop = ckpt_dir / "peer_adopt.wubu"
    backup = ckpt_dir / "peer_backup.wubu"
    shutil.copy2(local_best, backup)
    tmp = drop.with_suffix(".wubu.tmp")
    shutil.copy2(source, tmp)
    os.replace(tmp, drop)
    return drop


# --------------------------------------------------------------------------
# sync command
# --------------------------------------------------------------------------

def cmd_sync(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.ckpt_dir).expanduser().resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best = ckpt_dir / "wubu.best.wubu"
    if not best.is_file():
        alt = ckpt_dir / "wubu.wubu"
        if alt.is_file():
            best = alt
        else:
            raise PeerSyncError(f"no checkpoint found in {ckpt_dir}")
    binary = str(Path(args.bin).resolve())
    if not Path(binary).is_file():
        raise PeerSyncError(f"--bin not found: {binary}")
    val_records = _record_vals(list(args.val))
    transport = _make_transport(args.repo)
    state_path = ckpt_dir / "peer_sync_state.json"
    state = _load_state(state_path)

    local_summary = ckpt_mod.summarize_checkpoint(best)
    local_sha = sha256_file(best)
    if not state.get("base_sha256"):
        state["base_sha256"] = local_sha
    if not state.get("lineage"):
        state["lineage"] = [local_sha]
    if local_sha not in state["lineage"]:
        state["lineage"].append(local_sha)

    local_eval = eval_checkpoint(binary, best, [(rec["name"], rec["path"]) for rec in val_records])
    manifest = _publish(transport, args.node, ckpt_dir, best, val_records,
                        local_eval, local_summary, state, binary)

    tolerance = _tolerance()
    outer_bin = _find_outer_bin(binary)
    attempts: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="wubu_peer_sync_") as tmp:
        workdir = Path(tmp)
        for peer in _peer_manifests(transport, args.node):
            peer_node = str(peer.get("node"))
            record: dict[str, Any] = {
                "peer": peer_node,
                "peer_sha256": peer.get("sha256"),
                "status": "rejected",
                "reason": "",
            }
            attempts.append(record)
            ckpt_key = _peer_checkpoint_key(peer)
            if not ckpt_key:
                record["reason"] = "missing_checkpoint_key"
                continue
            peer_ckpt = workdir / f"peer_{peer_node}.wubu"
            try:
                transport.get_file(ckpt_key, peer_ckpt)
            except (MissingKey, TransportError, OSError):
                record["reason"] = "checkpoint_download_failed"
                continue
            peer_sha = sha256_file(peer_ckpt)
            if peer_sha != str(peer.get("sha256") or ""):
                record["reason"] = "sha256_mismatch"
                continue
            try:
                peer_summary = ckpt_mod.summarize_checkpoint(peer_ckpt)
            except (ckpt_mod.CheckpointError, OSError):
                record["reason"] = "checkpoint_parse_failed"
                continue
            reasons = _compatible(local_summary, peer_summary)
            shape_only = False
            if reasons:
                map_reasons = universal_merge_mod.shape_mapping_reasons(
                    local_summary, peer_summary)
                if map_reasons:
                    record["reason"] = "incompatible:" + ",".join(
                        reasons + [f"shape_mapping:{r}" for r in map_reasons])
                    continue
                shape_only = True
                record["reason"] = "incompatible:" + ",".join(reasons)
            union_vals = _resolve_vals(transport, peer, val_records, workdir / "vals")
            if not union_vals:
                record["reason"] = "validation_files_unavailable"
                continue
            try:
                local_union = eval_checkpoint(binary, best, union_vals)
                peer_union = eval_checkpoint(binary, peer_ckpt, union_vals)
            except (RuntimeError, subprocess.SubprocessError) as exc:
                record["reason"] = f"eval_failed:{str(exc)[:160]}"
                continue
            record["local_bpc"] = local_union["bpc"]
            record["peer_bpc"] = peer_union["bpc"]
            record["domains_local"] = local_union["domains"]
            record["domains_peer"] = peer_union["domains"]
            ok, why = _accepts(local_union, peer_union, tolerance)
            if ok and not shape_only:
                record["status"] = "accepted"
                record["reason"] = "peer_better"
                candidates.append({
                    "peer": peer_node,
                    "source": peer_ckpt,
                    "bpc": peer_union["bpc"],
                    "domains": peer_union["domains"],
                    "mode": "peer",
                })
                continue
            if shape_only:
                record["merge_required"] = "shape_mismatch"
            else:
                record["reason"] = why
            if outer_bin and _common_ancestor(state, peer, local_sha, peer_sha):
                merged, merge_result = _try_merge(outer_bin, best, peer_ckpt, workdir)
                if merged is None:
                    reasons_txt = ",".join(merge_result.get("reasons") or [])
                    record["merge"] = "rejected:" + (reasons_txt or "unknown")
                    continue
                try:
                    merged_summary = ckpt_mod.summarize_checkpoint(merged)
                except (ckpt_mod.CheckpointError, OSError):
                    record["merge"] = "merged_invalid"
                    continue
                merged_reasons = _compatible(local_summary, merged_summary)
                if merged_reasons:
                    record["merge"] = "merged_incompatible:" + ",".join(merged_reasons)
                    continue
                try:
                    merged_eval = eval_checkpoint(binary, merged, union_vals)
                except (RuntimeError, subprocess.SubprocessError) as exc:
                    record["merge"] = f"merged_eval_failed:{str(exc)[:120]}"
                    continue
                mok, mwhy = _accepts(local_union, merged_eval, tolerance)
                record["merged_bpc"] = merged_eval["bpc"]
                record["merge_mode"] = merge_result.get("mode", "native")
                if mok:
                    record["status"] = "accepted"
                    record["reason"] = (
                        "universal_merge_better"
                        if merge_result.get("mode") == "resampled"
                        else "outer_merge_better"
                    )
                    candidates.append({
                        "peer": peer_node,
                        "source": merged,
                        "bpc": merged_eval["bpc"],
                        "domains": merged_eval["domains"],
                        "mode": "merge",
                    })
                else:
                    record["merge"] = mwhy

        adopted = None
        if candidates:
            candidates.sort(key=lambda item: item["bpc"])
            chosen = candidates[0]
            dest = _backup_and_adopt(ckpt_dir, chosen["source"], best)
            adopted = {
                "peer": chosen["peer"],
                "mode": chosen["mode"],
                "bpc": chosen["bpc"],
                "domains": chosen["domains"],
                "path": str(dest),
                "sha256": sha256_file(dest),
            }
    result = {
        "schema": RESULT_SCHEMA,
        "node": args.node,
        "repo": args.repo,
        "local_sha256": local_sha,
        "local_bpc": local_eval["bpc"],
        "local_domains": local_eval["domains"],
        "published": {
            "manifest_key": f"{PEER_KEY_TEMPLATE.format(node=args.node)}/manifest.json",
            "checkpoint_key": manifest["checkpoint_key"],
            "sha256": manifest["sha256"],
        },
        "tolerance": tolerance,
        "attempts": attempts,
        "adopted": adopted,
        "updated_at": _utc_now(),
    }
    transport.put_json(f"{PEER_KEY_TEMPLATE.format(node=args.node)}/last_result.json", result)
    _write_json_atomic(state_path, state)
    _write_json_atomic(ckpt_dir / "peer_sync_result.json", result)
    print(
        f"[wubu-peer-sync] node={args.node} local_bpc={local_eval['bpc']:.4f} "
        f"peers={len(attempts)} adopted={adopted['peer'] + ':' + adopted['mode'] if adopted else 'none'}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="WuBu peer checkpoint exchange")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_sync = sub.add_parser("sync", help="publish local best and pull better peers")
    p_sync.add_argument("--repo", required=True, help="Hugging Face repo OWNER/NAME")
    p_sync.add_argument("--node", required=True, help="unique node name, e.g. grokbot or hermes")
    p_sync.add_argument("--ckpt-dir", required=True, help="directory holding wubu.best.wubu")
    p_sync.add_argument("--bin", required=True, help="path to wubu_fast")
    p_sync.add_argument("--val", action="append", required=True, help="validation text file (repeatable)")
    p_sync.set_defaults(func=cmd_sync)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except PeerSyncError as exc:
        sys.stderr.write(f"[wubu-peer-sync] ERROR: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
