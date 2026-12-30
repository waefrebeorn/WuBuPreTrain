#!/usr/bin/env python3
"""WuBu synchronized low-communication training cluster coordinator.

The coordinator owns the authoritative model, publishes round manifests,
hands out shard assignments and leases, validates worker deltas, runs the C
aether_sync DiLoCo outer optimizer over real ``.wubu`` checkpoints, evaluates
the candidate on a held-out set and rolls back any round whose BPC regresses.

All state lives in a pluggable transport (local directory or HF repo).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.gpu_cluster import (
        SCHEMA_GATE,
        SCHEMA_REPORT,
        SCHEMA_RESULT,
    )
    from tools.gpu_cluster import ckpt as ckpt_mod
    from tools.gpu_cluster import outer as outer_mod
    from tools.gpu_cluster.protocol import (
        Layout,
        OuterSpec,
        ProtocolError,
        TrainingSpec,
        account_allowed,
        atomic_write_json,
        finite,
        make_cluster_config,
        make_lease,
        make_round_manifest,
        node_heartbeat_fresh,
        read_json,
        sha256_bytes,
        sha256_file,
        strict_loads,
        utc_epoch,
        utc_now,
    )
    from tools.gpu_cluster.transport import MissingKey, Transport, TransportError, make_transport
else:
    from . import SCHEMA_GATE, SCHEMA_REPORT, SCHEMA_RESULT
    from . import ckpt as ckpt_mod
    from . import outer as outer_mod
    from .protocol import (
        Layout,
        OuterSpec,
        ProtocolError,
        TrainingSpec,
        account_allowed,
        atomic_write_json,
        finite,
        make_cluster_config,
        make_lease,
        make_round_manifest,
        node_heartbeat_fresh,
        read_json,
        sha256_bytes,
        sha256_file,
        strict_loads,
        utc_epoch,
        utc_now,
    )
    from .transport import MissingKey, Transport, TransportError, make_transport

OVERALL_RE = re.compile(
    r"OVERALL val \((\d+) tok\): loss=([0-9.eE+-]+)\s+BPC=([0-9.eE+-]+)\s+"
    r"PPL=([0-9.eE+-]+)\s+max_bn2=([0-9.eE+-]+)"
)
DOMAIN_RE = re.compile(
    r"domain\s+(\S+)\s+\((\d+) tok\): loss=([0-9.eE+-]+)\s+BPC=([0-9.eE+-]+)\s+PPL=([0-9.eE+-]+)"
)


# --------------------------------------------------------------------------
# Corpus sharding
# --------------------------------------------------------------------------

def make_shards(corpus: bytes, n_shards: int) -> list[bytes]:
    """Split a corpus into pairwise-disjoint contiguous byte shards."""
    if n_shards <= 0:
        raise ProtocolError("n_shards must be positive")
    if len(corpus) == 0:
        raise ProtocolError("corpus is empty")
    n_shards = min(int(n_shards), max(1, len(corpus)))
    base = len(corpus) // n_shards
    rem = len(corpus) % n_shards
    shards: list[bytes] = []
    pos = 0
    for i in range(n_shards):
        size = base + (1 if i < rem else 0)
        end = len(corpus) if i == n_shards - 1 else pos + size
        shards.append(corpus[pos:end])
        pos = end
    return shards


def _shard_records(shards: list[bytes]) -> list[dict[str, Any]]:
    records = []
    for i, data in enumerate(shards):
        records.append({
            "index": i,
            "key": Layout.shard(i),
            "sha256": sha256_bytes(data),
            "size_bytes": len(data),
        })
    return records


# --------------------------------------------------------------------------
# Subprocess evaluation / timing helpers
# --------------------------------------------------------------------------

def _child_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(ru.ru_utime) + float(ru.ru_stime)


def run_eval(
    binary: str | os.PathLike[str],
    checkpoint: str | os.PathLike[str],
    val_path: str | os.PathLike[str],
    *,
    val_domains: dict[str, str] | None = None,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Run the real wubu_fast held-out evaluation and parse BPC per domain."""
    with tempfile.TemporaryDirectory(prefix="wubu_sync_eval_") as tmp:
        scorecard = Path(tmp) / "scorecard.json"
        cmd = [
            str(binary), "--eval", str(checkpoint),
            "--val", str(val_path),
            "--scorecard-json", str(scorecard),
        ]
        if val_domains:
            spec = ",".join(f"{name}:{path}" for name, path in val_domains.items())
            cmd.extend(["--val-domains", spec])
        cpu0 = _child_cpu_seconds()
        t0 = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        wall = time.monotonic() - t0
        cpu = max(0.0, _child_cpu_seconds() - cpu0)
        if proc.returncode != 0:
            raise RuntimeError(
                f"wubu_fast eval failed rc={proc.returncode}: "
                f"{(proc.stderr or proc.stdout)[-1500:]}"
            )
        out = proc.stdout
        overall: dict[str, Any] = {}
        match = OVERALL_RE.search(out)
        if match:
            overall = {
                "tokens": int(match.group(1)),
                "loss": float(match.group(2)),
                "bpc": float(match.group(3)),
                "ppl": float(match.group(4)),
                "max_bn2": float(match.group(5)),
            }
        domains: dict[str, float] = {}
        for dmatch in DOMAIN_RE.finditer(out):
            domains[dmatch.group(1)] = float(dmatch.group(4))
        sc: dict[str, Any] = {}
        if scorecard.is_file():
            try:
                sc = strict_loads(scorecard.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                sc = {}
        bpc = overall.get("bpc", sc.get("bpc"))
        if not finite(bpc):
            raise RuntimeError("wubu_fast eval produced no finite BPC")
        return {
            "bpc": float(bpc),
            "loss": float(overall.get("loss", 0.0)),
            "ppl": float(sc.get("ppl", overall.get("ppl", 0.0))),
            "max_bn2": float(overall.get("max_bn2", 0.0)),
            "tokens": int(overall.get("tokens", sc.get("tokens_seen", 0))),
            "params": int(sc.get("params", 0)),
            "tok_per_sec": float(sc.get("tok_per_sec", 0.0)),
            "state_kb": float(sc.get("state_kb", 0.0)),
            "step": int(sc.get("step", 0)),
            "tokens_seen": int(sc.get("tokens_seen", 0)),
            "domains": domains,
            "wall_seconds": wall,
            "cpu_seconds": cpu,
        }


# --------------------------------------------------------------------------
# Membership / harness
# --------------------------------------------------------------------------

def read_membership(transport: Transport) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = []
    for key in transport.list_keys("membership/nodes/"):
        try:
            nodes.append(transport.get_json(key))
        except (MissingKey, TransportError, ValueError):
            continue
    return nodes


def read_heartbeat(transport: Transport, node_id: str) -> dict[str, Any] | None:
    try:
        return transport.get_json(Layout.heartbeat(node_id))
    except (MissingKey, TransportError, ValueError):
        return None


def active_nodes(
    transport: Transport,
    cluster: dict[str, Any],
    *,
    now: float,
    require_fresh: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (usable, rejected) membership records for this round."""
    usable: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    accounts = cluster.get("provider_accounts") or {}
    ttl = float(cluster.get("lease_ttl", 5.0))
    for node in read_membership(transport):
        if node.get("status") == "left":
            continue
        allowed, reason = account_allowed(
            provider=str(node.get("provider", "")),
            account=str(node.get("account", "")),
            provider_accounts=accounts,
        )
        if not allowed:
            rejected.append({"node_id": node.get("node_id"), "reason": reason})
            continue
        if require_fresh:
            hb = read_heartbeat(transport, str(node.get("node_id")))
            if not node_heartbeat_fresh(hb, now=now, lease_ttl=ttl):
                continue
        if not node.get("node_id"):
            continue
        usable.append(node)
    usable.sort(key=lambda n: str(n.get("node_id")))
    return usable, rejected


def assign_shards(
    nodes: list[dict[str, Any]],
    shards: list[dict[str, Any]],
    round_id: int,
) -> dict[str, dict[str, Any]]:
    if not nodes or not shards:
        return {}
    selected = nodes[:len(shards)]
    assignments: dict[str, dict[str, Any]] = {}
    for i, node in enumerate(selected):
        shard = shards[(i + int(round_id)) % len(shards)]
        assignments[str(node["node_id"])] = {
            "shard_index": int(shard["index"]),
            "shard_key": str(shard["key"]),
            "shard_sha256": str(shard["sha256"]),
            "size_bytes": int(shard.get("size_bytes", 0)),
            "weight": 1.0,
            "node_id": str(node["node_id"]),
            "provider": str(node.get("provider", "")),
            "account": str(node.get("account", "")),
        }
    return assignments


# --------------------------------------------------------------------------
# Coordinator
# --------------------------------------------------------------------------

class Coordinator:
    def __init__(
        self,
        transport: Transport,
        *,
        workdir: Path,
        binary: str,
        outer_bin: str,
    ):
        self.transport = transport
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.binary = str(binary)
        self.outer_bin = str(outer_bin)

    # ---- state helpers ----
    def cluster(self) -> dict[str, Any]:
        return self.transport.get_json(Layout.CLUSTER)

    def current_meta(self) -> dict[str, Any]:
        return self.transport.get_json(Layout.CURRENT_META)

    def _download(self, key: str, dest: Path, expected_sha: str | None = None) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.transport.get_file(key, dest)
        if expected_sha:
            got = sha256_file(dest)
            if got != expected_sha:
                raise ProtocolError(
                    f"checksum mismatch for {key}: got {got}, expected {expected_sha}")
        return dest

    def _used_deltas(self) -> dict[str, str]:
        try:
            payload = self.transport.get_json("state/used_deltas.json")
        except (MissingKey, TransportError, ValueError):
            return {}
        used = payload.get("used")
        return used if isinstance(used, dict) else {}

    def _mark_used(self, used: dict[str, str]) -> None:
        self.transport.put_json("state/used_deltas.json", {"used": used})

    def _velocity_paths(self) -> tuple[Path, Path]:
        return self.workdir / "velocity_in.bin", self.workdir / "velocity_out.bin"

    def _load_velocity(self) -> Path | None:
        v_in, _ = self._velocity_paths()
        try:
            self.transport.get_file("state/velocity.bin", v_in)
            return v_in
        except (MissingKey, TransportError):
            return None

    def _save_velocity(self) -> None:
        _, v_out = self._velocity_paths()
        if v_out.is_file():
            self.transport.put_file("state/velocity.bin", v_out)

    def _terminal_record(
        self,
        round_id: int,
        outcome: dict[str, Any],
        *,
        gate_passed: bool = False,
        rolled_back: bool = False,
    ) -> dict[str, Any]:
        """Write both gate and committed markers for every round exit path."""
        outcome.setdefault("committed", False)
        gate = outcome.get("gate")
        if not isinstance(gate, dict):
            gate = {
                "schema": SCHEMA_GATE,
                "round": round_id,
                "passed": bool(gate_passed),
                "rolled_back": bool(rolled_back),
                "reason": str(outcome.get("reason") or "unknown"),
                "evaluated_at": utc_now(),
            }
            outcome["gate"] = gate
        self.transport.put_json(Layout.gate(round_id), gate)
        self.transport.put_json(Layout.committed(round_id), outcome)
        return outcome

    def _round_base_sha(self, round_id: int, cluster: dict[str, Any]) -> str | None:
        """Return the committed model SHA that a round was based on."""
        if round_id <= 0:
            return str(cluster.get("initial_ckpt_sha256") or "") or None
        try:
            committed = self.transport.get_json(Layout.committed(round_id - 1))
        except (MissingKey, TransportError, ValueError):
            return None
        sha = committed.get("sha256")
        return str(sha) if sha else None

    # ---- delta validation ----
    def validate_delta(
        self,
        *,
        round_id: int,
        node_id: str,
        base_summary: dict[str, Any],
        base_sha256: str,
        max_param_growth: float,
        max_tensor_floor: float = 8.0,
    ) -> tuple[bool, list[str], dict[str, Any] | None]:
        meta_key = Layout.delta_meta(round_id, node_id)
        delta_key = Layout.delta(round_id, node_id)
        try:
            meta = self.transport.get_json(meta_key)
        except (MissingKey, TransportError, ValueError):
            return False, ["delta_meta_missing"], None
        if meta.get("round") != round_id or meta.get("node_id") != node_id:
            return False, ["delta_identity_mismatch"], meta
        if meta.get("base_sha256") != base_sha256:
            return False, ["base_sha_mismatch"], meta
        local = self.workdir / f"delta_r{round_id}_{node_id}.wubu"
        try:
            self.transport.get_file(delta_key, local)
        except (MissingKey, TransportError):
            return False, ["delta_file_missing"], meta
        got_sha = sha256_file(local)
        if got_sha != meta.get("sha256"):
            return False, ["delta_checksum_mismatch"], meta
        size = local.stat().st_size
        if int(meta.get("size_bytes", -1)) != size:
            return False, ["delta_size_mismatch"], meta
        try:
            summary = ckpt_mod.summarize_checkpoint(local)
        except ckpt_mod.CheckpointError as exc:
            return False, [f"checkpoint_parse_failure:{exc}"], meta
        reasons = ckpt_mod.validate_delta_summary(
            base_summary, summary,
            max_param_growth=max_param_growth,
            norm_floor=max_tensor_floor,
        )
        # Cross-check the report metadata against the actual checkpoint.
        if meta.get("checkpoint", {}).get("sha256") not in (None, summary.get("sha256")):
            reasons.append("checkpoint_sha_meta_mismatch")
        if int(summary.get("n_tensors") or 0) != int(base_summary.get("n_tensors") or 0):
            reasons.append("tensor_count_mismatch")
        if not reasons:
            meta = dict(meta)
            meta["_local_path"] = str(local)
            meta["_summary"] = summary
            return True, [], meta
        return False, reasons, meta

    # ---- pre-round setup ----
    def wait_for_nodes(
        self,
        cluster: dict[str, Any],
        *,
        timeout: float,
    ) -> list[dict[str, Any]]:
        """Collect active nodes over a bounded membership window.

        Returns as soon as all ``expected_nodes`` are present (after a short
        settle) so healthy clusters do not idle; otherwise it waits the full
        window to give preempted nodes time to re-register.
        """
        window = max(0.1, float(timeout))
        deadline = utc_epoch() + window
        expected = max(1, int(cluster.get("expected_nodes", 2)))
        settle = min(0.4, window)
        ready_since: float | None = None
        nodes: list[dict[str, Any]] = []
        while True:
            now = utc_epoch()
            nodes, _ = active_nodes(self.transport, cluster, now=now, require_fresh=True)
            if len(nodes) >= expected:
                if ready_since is None:
                    ready_since = now
                elif now - ready_since >= settle:
                    return nodes
            else:
                ready_since = None
            if now >= deadline:
                return nodes
            time.sleep(0.1)

    def start_round(
        self,
        cluster: dict[str, Any],
        round_id: int,
        current_meta: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        join_window = float(cluster.get("join_window", 1.0))
        nodes = self.wait_for_nodes(cluster, timeout=max(join_window, 0.1))
        assignments = assign_shards(nodes, cluster.get("shards") or [], round_id)
        base_key = Layout.CURRENT_MODEL
        base_sha = str(current_meta["sha256"])
        training = TrainingSpec.from_dict(cluster.get("training") or {})
        outer = OuterSpec.from_dict(cluster.get("outer") or {})
        lease_ttl = float(cluster.get("lease_ttl", 5.0))
        deadline = utc_epoch() + float(cluster.get("round_deadline", 30.0))
        tokens_per_worker = (int(training.steps) * int(training.batch)
                             * int(training.ctx_len))
        for node_id, assign in assignments.items():
            lease = make_lease(
                node_id=node_id,
                round_id=round_id,
                lease_id=f"r{round_id:04d}-{node_id}",
                base_sha256=base_sha,
                shard=assign["shard_key"],
                lease_ttl=lease_ttl,
            )
            self.transport.put_json(Layout.lease(round_id, node_id), lease)
        manifest = make_round_manifest(
            round_id=round_id,
            base_key=base_key,
            base_sha256=base_sha,
            assignments=assignments,
            training=training,
            outer=outer,
            min_workers=int(cluster.get("min_workers", 1)),
            lease_ttl=lease_ttl,
            deadline_epoch=deadline,
            provider_accounts=cluster.get("provider_accounts") or {},
            tokens_per_worker=tokens_per_worker,
        )
        self.transport.put_json(Layout.round_manifest(round_id), manifest)
        return manifest, assignments

    # ---- round wait + merge ----
    def wait_for_round(
        self,
        cluster: dict[str, Any],
        round_id: int,
        manifest: dict[str, Any],
        current_meta: dict[str, Any],
    ) -> dict[str, Any]:
        assignments = manifest.get("assignments") or {}
        min_workers = int(manifest.get("min_workers", 1))
        base_sha = str(manifest["base_sha256"])
        base_summary = current_meta.get("summary") or {}
        max_growth = float((cluster.get("outer") or {}).get("max_tensor_growth", 8.0))
        max_floor = float((cluster.get("outer") or {}).get("max_tensor_floor", 8.0))
        deadline = float(manifest.get("deadline_epoch", utc_epoch()))
        validated: dict[str, dict[str, Any]] = {}
        rejected: dict[str, list[str]] = {}
        expired: set[str] = set()
        poll = 0.1
        while True:
            now = utc_epoch()
            for node_id in list(assignments.keys()):
                if node_id in validated or node_id in expired:
                    continue
                ok, reasons, meta = self.validate_delta(
                    round_id=round_id,
                    node_id=node_id,
                    base_summary=base_summary,
                    base_sha256=base_sha,
                    max_param_growth=max_growth,
                    max_tensor_floor=max_floor,
                )
                if ok and meta is not None:
                    validated[node_id] = meta
                    continue
                if reasons and reasons != ["delta_meta_missing"] and \
                        reasons != ["delta_file_missing"]:
                    rejected[node_id] = reasons
                # lease / heartbeat expiry
                lease_key = Layout.lease(round_id, node_id)
                try:
                    lease = self.transport.get_json(lease_key)
                except (MissingKey, TransportError, ValueError):
                    lease = None
                hb = read_heartbeat(self.transport, node_id)
                lease_expired = (
                    lease is None
                    or float(lease.get("expires_epoch", 0.0)) < now
                )
                hb_stale = not node_heartbeat_fresh(
                    hb, now=now, lease_ttl=float(cluster.get("lease_ttl", 5.0)))
                if lease_expired and hb_stale:
                    expired.add(node_id)
                    if lease is not None:
                        lease["status"] = "expired"
                        lease["expired_epoch"] = now
                        self.transport.put_json(lease_key, lease)
            pending = [n for n in assignments if n not in validated
                       and n not in expired and n not in rejected]
            ready = len(validated) >= min_workers and not pending
            if ready or now >= deadline:
                break
            time.sleep(poll)
        return {
            "round": round_id,
            "validated": validated,
            "rejected": rejected,
            "expired": sorted(expired),
            "assigned": sorted(assignments.keys()),
            "deadline_reached": utc_epoch() >= deadline,
        }

    def collect_stale_deltas(
        self,
        cluster: dict[str, Any],
        round_id: int,
        current_meta: dict[str, Any],
        used: dict[str, str],
    ) -> list[dict[str, Any]]:
        """Collect unconsumed valid deltas from earlier rounds within the limit."""
        outer = OuterSpec.from_dict(cluster.get("outer") or {})
        max_staleness = int(outer.max_staleness)
        max_growth = float(outer.max_tensor_growth)
        max_floor = float(outer.max_tensor_floor)
        base_summary = current_meta.get("summary") or {}
        results: list[dict[str, Any]] = []
        for age in range(1, max_staleness + 1):
            prev = round_id - age
            if prev < 0:
                break
            prefix = f"rounds/{prev:04d}/deltas/"
            for key in self.transport.list_keys(prefix):
                if not key.endswith(".json"):
                    continue
                try:
                    meta = self.transport.get_json(key)
                except (MissingKey, TransportError, ValueError):
                    continue
                node_id = str(meta.get("node_id", ""))
                ident = f"{prev}:{node_id}"
                if ident in used:
                    continue
                delta_key = Layout.delta(prev, node_id)
                if not self.transport.exists(delta_key):
                    continue
                try:
                    manifest = self.transport.get_json(Layout.round_manifest(prev))
                except (MissingKey, TransportError, ValueError):
                    continue
                if meta.get("round") != prev:
                    continue
                source_base_sha = str(manifest.get("base_sha256") or "")
                lineage_base_sha = self._round_base_sha(prev, cluster)
                if not source_base_sha or lineage_base_sha is None \
                        or source_base_sha != lineage_base_sha:
                    continue
                shard_meta = self.workdir / f"stale_r{prev}_{node_id}.wubu"
                try:
                    self.transport.get_file(delta_key, shard_meta)
                except (MissingKey, TransportError):
                    continue
                ok, _ = self._validate_stale_delta(
                    base_summary=base_summary,
                    meta=meta,
                    local_path=shard_meta,
                    source_base_sha=source_base_sha,
                    max_growth=max_growth,
                    max_floor=max_floor,
                )
                if not ok:
                    continue
                training = TrainingSpec.from_dict(
                    manifest.get("training") or cluster.get("training") or {})
                tokens = int(meta.get("tokens_trained") or 0)
                if tokens <= 0:
                    tokens = int(manifest.get("tokens_per_worker") or 0)
                if tokens <= 0:
                    tokens = (int(meta.get("steps") or 0)
                              * int(training.batch) * int(training.ctx_len))
                results.append({
                    "round": prev,
                    "node_id": node_id,
                    "ident": ident,
                    "staleness": float(age),
                    "weight": 1.0,
                    "tokens": tokens,
                    "local_path": str(shard_meta),
                    "meta": meta,
                })
        return results

    def _validate_stale_delta(
        self,
        *,
        base_summary: dict[str, Any],
        meta: dict[str, Any],
        local_path: Path,
        source_base_sha: str,
        max_growth: float,
        max_floor: float = 8.0,
    ) -> tuple[bool, list[str]]:
        if sha256_file(local_path) != meta.get("sha256"):
            return False, ["delta_checksum_mismatch"]
        if meta.get("base_sha256") != source_base_sha:
            # The delta must have been trained from the base of its own round,
            # which was verified to lie on the committed lineage chain.
            return False, ["stale_base_mismatch"]
        try:
            summary = ckpt_mod.summarize_checkpoint(local_path)
        except ckpt_mod.CheckpointError as exc:
            return False, [f"checkpoint_parse_failure:{exc}"]
        reasons = ckpt_mod.validate_delta_summary(
            base_summary, summary, max_param_growth=max_growth,
            require_tokens_progress=False, norm_floor=max_floor)
        return not reasons, reasons

    def merge_and_gate(
        self,
        cluster: dict[str, Any],
        round_id: int,
        current_meta: dict[str, Any],
        pending_deltas: list[dict[str, Any]],
        expired: list[str],
    ) -> dict[str, Any]:
        training = TrainingSpec.from_dict(cluster.get("training") or {})
        outer = OuterSpec.from_dict(cluster.get("outer") or {})
        base_key = str(current_meta["key"]) if "key" in current_meta else Layout.CURRENT_MODEL
        base_local = self._download(base_key, self.workdir / f"base_r{round_id}.wubu",
                                    str(current_meta["sha256"]))
        # Download/collect every delta locally.
        deltas_spec: list[dict[str, Any]] = []
        accepted_meta: list[dict[str, Any]] = []
        tokens_add = 0
        for item in pending_deltas:
            local = item.get("local_path")
            if not local:
                node_id = item["node_id"]
                delta_key = Layout.delta(round_id, node_id)
                local = self.workdir / f"merge_r{round_id}_{node_id}.wubu"
                self.transport.get_file(delta_key, local)
                if sha256_file(local) != item["sha256"]:
                    continue
            deltas_spec.append({
                "path": str(local),
                "weight": float(item.get("weight", 1.0)),
                "staleness": float(item.get("staleness", 0.0)),
            })
            meta = item.get("meta") or {}
            base_tokens = int(current_meta.get("tokens_seen", 0))
            tok = int(item.get("tokens") or 0)
            if tok <= 0:
                tok = max(0, int(meta.get("tokens_seen", 0)) - base_tokens)
            if tok <= 0:
                tok = max(0, int(meta.get("tokens_trained", 0)))
            tokens_add += tok
            accepted_meta.append({
                "node_id": item["node_id"],
                "round": item.get("round", round_id),
                "staleness": float(item.get("staleness", 0.0)),
                "tokens": tok,
                "steps": int(meta.get("steps", training.steps)),
                "sha256": meta.get("sha256"),
            })
        if not deltas_spec:
            return self._terminal_record(round_id, {
                "round": round_id,
                "merged": False,
                "reason": "no_valid_deltas",
                "accepted": [],
                "expired": expired,
            })

        merged_local = self.workdir / f"merged_r{round_id}.wubu"
        velocity_in = self._load_velocity()
        _, velocity_out = self._velocity_paths()
        try:
            if velocity_out.exists():
                velocity_out.unlink()
        except OSError:
            pass
        outer_report_path = self.workdir / f"outer_r{round_id}.json"
        tokens_per_worker = (training.steps * training.batch * training.ctx_len)
        try:
            outer_report = outer_mod.run_outer(
                self.outer_bin,
                base_path=base_local,
                deltas=deltas_spec,
                out_path=merged_local,
                outer=outer,
                step_add=1,
                tokens_add=tokens_add,
                round_id=round_id,
                velocity_in=velocity_in,
                velocity_out=velocity_out,
                json_out=outer_report_path,
                tokens_per_worker=tokens_per_worker,
                inner_steps=training.steps,
                shape_agnostic=bool(cluster.get("shape_agnostic_merge", False)),
                timeout=float(cluster.get("outer_timeout", 300.0)),
            )
        except outer_mod.OuterError as exc:
            return self._terminal_record(round_id, {
                "round": round_id,
                "merged": False,
                "reason": f"outer_failed:{exc}",
                "accepted": accepted_meta,
                "expired": expired,
            })

        if not merged_local.is_file():
            return self._terminal_record(round_id, {
                "round": round_id,
                "merged": False,
                "rolled_back": True,
                "reason": "candidate_invalid:missing_output",
                "accepted": accepted_meta,
                "expired": expired,
                "outer": outer_report,
            }, gate_passed=False, rolled_back=True)
        try:
            merged_summary = ckpt_mod.summarize_checkpoint(merged_local)
            merged_reasons = ckpt_mod.validate_summary(merged_summary)
        except (ckpt_mod.CheckpointError, OSError) as exc:
            return self._terminal_record(round_id, {
                "round": round_id,
                "merged": False,
                "rolled_back": True,
                "reason": f"candidate_invalid:checkpoint_parse_failure:{exc}",
                "accepted": accepted_meta,
                "expired": expired,
                "outer": outer_report,
            }, gate_passed=False, rolled_back=True)
        candidate_sha = sha256_file(merged_local)
        if merged_reasons:
            return self._terminal_record(round_id, {
                "round": round_id,
                "merged": False,
                "rolled_back": True,
                "reason": "candidate_invalid:" + ",".join(merged_reasons),
                "accepted": accepted_meta,
                "expired": expired,
                "outer": outer_report,
            }, gate_passed=False, rolled_back=True)

        # Held-out BPC gate with rollback.
        val_path = self._ensure_val(cluster)
        val_domains = self._ensure_val_domains(cluster)
        cand_eval = run_eval(self.binary, merged_local, val_path,
                             val_domains=val_domains)
        current_bpc = float(current_meta.get("bpc", float("nan")))
        if not finite(current_bpc):
            current_local = self._download(
                base_key, self.workdir / f"current_r{round_id}.wubu",
                str(current_meta["sha256"]))
            cur_eval = run_eval(self.binary, current_local, val_path,
                                val_domains=val_domains)
            current_bpc = cur_eval["bpc"]
        tolerance = float(cluster.get("gate_tolerance", 0.0))
        within_tolerance = finite(cand_eval["bpc"]) and \
            cand_eval["bpc"] <= current_bpc + tolerance
        gate = {
            "schema": SCHEMA_GATE,
            "round": round_id,
            "passed": bool(within_tolerance),
            "rolled_back": not bool(within_tolerance),
            "current_bpc": current_bpc,
            "candidate_bpc": cand_eval["bpc"],
            "tolerance": tolerance,
            "delta_bpc": cand_eval["bpc"] - current_bpc,
            "candidate_sha256": candidate_sha,
            "domains": cand_eval.get("domains") or {},
            "max_bn2": cand_eval.get("max_bn2"),
            "evaluated_at": utc_now(),
        }
        if within_tolerance:
            self._save_velocity()
            self.transport.put_file(Layout.CURRENT_MODEL, merged_local)
            new_meta = {
                "schema": "wubu.sync_cluster.current_model",
                "round": round_id,
                "key": Layout.CURRENT_MODEL,
                "sha256": candidate_sha,
                "size_bytes": merged_local.stat().st_size,
                "bpc": cand_eval["bpc"],
                "domains": cand_eval.get("domains") or {},
                "max_bn2": cand_eval.get("max_bn2"),
                "step": int(merged_summary.get("step", 0)),
                "tokens_seen": int(merged_summary.get("tokens_seen", 0)),
                "params": int(merged_summary.get("total_elems", 0)),
                "state_kb": cand_eval.get("state_kb", 0.0),
                "summary": merged_summary,
                "updated_at": utc_now(),
                "source_round": round_id,
            }
            self.transport.put_json(Layout.CURRENT_META, new_meta)
            committed = {
                "round": round_id,
                "committed": True,
                "rolled_back": False,
                "sha256": candidate_sha,
                "bpc": cand_eval["bpc"],
                "previous_bpc": current_bpc,
                "accepted_deltas": accepted_meta,
                "expired_nodes": expired,
                "outer": outer_report,
                "gate": gate,
            }
        else:
            committed = {
                "round": round_id,
                "committed": False,
                "rolled_back": True,
                "reason": "heldout_bpc_regression",
                "sha256": current_meta["sha256"],
                "bpc": current_bpc,
                "candidate_sha256": candidate_sha,
                "candidate_bpc": cand_eval["bpc"],
                "accepted_deltas": accepted_meta,
                "expired_nodes": expired,
                "outer": outer_report,
                "gate": gate,
            }
        return self._terminal_record(
            round_id, committed,
            gate_passed=within_tolerance,
            rolled_back=not within_tolerance)

    def _ensure_val(self, cluster: dict[str, Any]) -> Path:
        dest = self.workdir / "val.txt"
        if not dest.is_file():
            data = self.transport.get_bytes("data/val.txt")
            if sha256_bytes(data) != cluster.get("val_sha256"):
                raise ProtocolError("held-out validation checksum mismatch")
            dest.write_bytes(data)
        return dest

    def _ensure_val_domains(self, cluster: dict[str, Any]) -> dict[str, str]:
        domains: dict[str, str] = {}
        val_path = self._ensure_val(cluster)
        domains["heldout"] = str(val_path)
        for name, meta in (cluster.get("val_domains_meta") or {}).items():
            data = self.transport.get_bytes(str(meta["key"]))
            if sha256_bytes(data) != meta.get("sha256"):
                raise ProtocolError(f"validation domain checksum mismatch: {name}")
            dest = self.workdir / f"val_{name}.txt"
            dest.write_bytes(data)
            domains[str(name)] = str(dest)
        return domains

    def run_rounds(self, max_rounds: int | None = None) -> dict[str, Any]:
        cluster = self.cluster()
        total_rounds = int(cluster.get("rounds", 1))
        if max_rounds is not None:
            total_rounds = min(total_rounds, int(max_rounds))
        results: list[dict[str, Any]] = []
        for round_id in range(total_rounds):
            if self.transport.exists(Layout.committed(round_id)):
                try:
                    committed = self.transport.get_json(Layout.committed(round_id))
                    results.append(committed)
                    continue
                except (MissingKey, TransportError, ValueError):
                    pass
            current_meta = self.current_meta()
            manifest, assignments = self.start_round(cluster, round_id, current_meta)
            waited = self.wait_for_round(cluster, round_id, manifest, current_meta)
            if not waited["validated"]:
                result = {
                    "schema": SCHEMA_RESULT,
                    "round": round_id,
                    "committed": False,
                    "rolled_back": False,
                    "reason": "no_valid_deltas",
                    "assigned": waited["assigned"],
                    "expired": waited["expired"],
                    "rejected": waited["rejected"],
                    "result_at": utc_now(),
                }
                self.transport.put_json(Layout.result(round_id), result)
                self._terminal_record(round_id, {
                    "round": round_id,
                    "committed": False,
                    "rolled_back": False,
                    "reason": "no_valid_deltas",
                    "expired_nodes": waited["expired"],
                })
                results.append(result)
                continue
            used = self._used_deltas()
            stale = self.collect_stale_deltas(cluster, round_id, current_meta, used)
            pending: list[dict[str, Any]] = list(stale)
            for node_id, meta in waited["validated"].items():
                pending.append({
                    "node_id": node_id,
                    "round": round_id,
                    "staleness": 0.0,
                    "weight": 1.0,
                    "sha256": meta.get("sha256"),
                    "tokens_seen": meta.get("tokens_seen", 0),
                    "meta": meta,
                })
            outcome = self.merge_and_gate(
                cluster, round_id, current_meta, pending, waited["expired"])
            result = dict(outcome)
            result["schema"] = SCHEMA_RESULT
            result["assigned"] = waited["assigned"]
            result["expired"] = waited["expired"]
            result["rejected"] = waited["rejected"]
            result["result_at"] = utc_now()
            self.transport.put_json(Layout.result(round_id), result)
            results.append(result)
            for meta in outcome.get("accepted_deltas") or []:
                node_id = str(meta["node_id"])
                r = int(meta.get("round", round_id))
                used[f"{r}:{node_id}"] = str(meta.get("sha256", ""))
            self._mark_used(used)
        report = self._final_report(cluster, results)
        self.transport.put_json(Layout.FINAL_REPORT, report)
        self.transport.put_json(Layout.DONE, {
            "schema": "wubu.sync_cluster.done",
            "done": True,
            "rounds_completed": len(results),
            "finished_at": utc_now(),
        })
        return report

    def _final_report(self, cluster: dict[str, Any], results: list[dict[str, Any]]) -> dict[str, Any]:
        current = self.current_meta()
        initial = cluster.get("initial_model") or {}
        params = int(current.get("params") or initial.get("total_elems") or 0)
        state_kb = float(current.get("state_kb") or 0.0)
        disk_bytes = int(current.get("size_bytes") or 0)
        total_tokens = 0
        total_steps = 0
        total_train_seconds = 0.0
        total_cpu_seconds = 0.0
        accepted_keys: set[tuple[int, str]] = set()
        for res in results:
            if res.get("committed") is not True:
                continue
            for delta in res.get("accepted_deltas") or []:
                round_key = int(delta.get("round", res.get("round", 0)))
                node_key = str(delta.get("node_id", ""))
                accepted_keys.add((round_key, node_key))
                total_tokens += int(delta.get("tokens") or 0)
                total_steps += int(delta.get("steps") or 0)
            disk_bytes += int(res.get("disk_bytes") or 0)
        # Pull worker timings from accepted delta metadata only, matching the
        # accepted-token denominator used for latency and energy.
        for round_id in range(int(cluster.get("rounds", 1))):
            for meta_key in self.transport.list_keys(f"rounds/{round_id:04d}/deltas/"):
                if not meta_key.endswith(".json"):
                    continue
                node_id = Path(meta_key).name[:-len(".json")]
                if (round_id, node_id) not in accepted_keys:
                    continue
                try:
                    meta = self.transport.get_json(meta_key)
                except (MissingKey, TransportError, ValueError):
                    continue
                total_train_seconds += float(meta.get("train_seconds") or 0.0)
                total_cpu_seconds += float(meta.get("cpu_seconds") or 0.0)
                disk_bytes += int(meta.get("size_bytes") or 0)
        latency_per_token_ms = (
            (total_train_seconds * 1000.0 / total_tokens) if total_tokens else 0.0)
        tdp = float(cluster.get("tdp_watts", 65.0))
        energy_per_token_mj = (
            (total_cpu_seconds * tdp * 1000.0 / total_tokens) if total_tokens else 0.0)
        weight_bytes = params * 4
        state_bytes = int(state_kb * 1024)
        return {
            "schema": SCHEMA_REPORT,
            "cluster": {
                "rounds": cluster.get("rounds"),
                "min_workers": cluster.get("min_workers"),
                "provider_accounts": cluster.get("provider_accounts"),
                "gate_tolerance": cluster.get("gate_tolerance"),
                "outer": cluster.get("outer"),
                "training": cluster.get("training"),
            },
            "initial": {
                "sha256": cluster.get("initial_ckpt_sha256"),
                "bpc": cluster.get("initial_bpc"),
                "params": initial.get("total_elems"),
            },
            "final": {
                "sha256": current.get("sha256"),
                "bpc": current.get("bpc"),
                "domains": current.get("domains") or {},
                "round": current.get("round"),
                "step": current.get("step"),
                "tokens_seen": current.get("tokens_seen"),
                "params": params,
            },
            "rounds": results,
            "accepted_tokens": total_tokens,
            "accepted_worker_steps": total_steps,
            "efficiency": {
                "params": params,
                "weight_bytes": weight_bytes,
                "state_bytes": state_bytes,
                "resident_bytes": weight_bytes + state_bytes,
                "disk_bytes": disk_bytes,
                "latency_per_token_ms": latency_per_token_ms,
                "train_cpu_seconds": total_cpu_seconds,
                "train_wall_seconds": total_train_seconds,
                "tdp_watts_assumed": tdp,
                "energy_per_token_mj": energy_per_token_mj,
                "energy_note": "estimate from child CPU seconds * configured tdp_watts; not a power-meter measurement",
            },
            "finished_at": utc_now(),
        }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _parse_extra_args(values: list[str] | None) -> list[str]:
    out: list[str] = []
    for raw in values or []:
        if "=" in raw:
            out.append(raw)
        else:
            out.append(raw)
    return out


def cmd_init(args: argparse.Namespace) -> int:
    transport = make_transport(args.transport)
    if transport.exists(Layout.CLUSTER) and not args.force:
        sys.stderr.write("cluster already initialized (use --force to replace)\n")
        return 2
    init_info = ckpt_mod.summarize_checkpoint(args.init_ckpt)
    reasons = ckpt_mod.validate_summary(init_info)
    if reasons:
        sys.stderr.write(f"invalid init checkpoint: {', '.join(reasons)}\n")
        return 1
    corpus = Path(args.corpus).read_bytes()
    val = Path(args.val).read_bytes()
    shards = make_shards(corpus, args.shards)
    records = _shard_records(shards)
    for record, data in zip(records, shards):
        transport.put_bytes(record["key"], data)
    transport.put_bytes("data/val.txt", val)
    val_domains_meta: dict[str, dict[str, str]] = {}
    for item in args.val_domain:
        if "=" not in item:
            raise ProtocolError("--val-domain expects name=path")
        name, path = item.split("=", 1)
        data = Path(path).read_bytes()
        key = f"data/val_domain_{name}.txt"
        transport.put_bytes(key, data)
        val_domains_meta[name] = {"key": key, "sha256": sha256_bytes(data)}

    # Held-out evaluation of the initial checkpoint.
    val_local = Path(args.val)
    val_domains: dict[str, str] = {"heldout": str(val_local)}
    for item in args.val_domain or []:
        if "=" not in item:
            raise ProtocolError("--val-domain expects name=path")
        name, path = item.split("=", 1)
        val_domains[name] = path
    initial_eval = run_eval(args.binary, args.init_ckpt, val_local,
                            val_domains=val_domains)

    training = TrainingSpec(
        steps=args.steps,
        batch=args.batch,
        lr=args.lr,
        seed=args.seed,
        scale=args.scale,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ctx_len=args.ctx_len,
        d_ff=args.d_ff,
        checkpoint_every_steps=args.checkpoint_every_steps,
        extra_args=_parse_extra_args(args.extra_arg),
    )
    outer = OuterSpec(
        outer_lr=args.outer_lr,
        momentum=args.momentum,
        staleness_decay=args.staleness_decay,
        consensus_blend=args.consensus_blend,
        curvature=args.curvature,
        max_bn2=args.max_bn2,
        eps=args.eps,
        max_tangent_norm=args.max_tangent_norm,
        max_staleness=args.max_staleness,
        max_delta_ratio=args.max_delta_ratio,
        max_tensor_growth=args.max_tensor_growth,
        max_tensor_floor=args.max_tensor_floor,
        max_update_ratio=args.max_update_ratio,
        max_abs_param=args.max_abs_param,
        inner_steps=training.steps,
        tokens_per_worker=training.steps * training.batch * training.ctx_len,
    )
    provider_accounts: dict[str, str] = {}
    for item in args.provider_account or ["local=local"]:
        if "=" not in item:
            raise ProtocolError("--provider-account expects provider=account")
        provider, account = item.split("=", 1)
        if provider in provider_accounts and provider_accounts[provider] != account:
            raise ProtocolError(
                f"one account per provider violated for {provider!r}")
        provider_accounts[provider] = account

    cluster = make_cluster_config(
        binary=args.binary,
        outer_bin=args.outer_bin,
        corpus_sha256=sha256_bytes(corpus),
        val_path=str(val_local),
        val_sha256=sha256_bytes(val),
        shards=records,
        label_shards=[],
        initial_ckpt_sha256=init_info["sha256"],
        initial_bpc=initial_eval["bpc"],
        initial_summary=init_info,
        training=training,
        outer=outer,
        rounds=args.rounds,
        min_workers=args.min_workers,
        expected_nodes=args.expected_nodes or args.shards,
        lease_ttl=args.lease_ttl,
        heartbeat_interval=args.heartbeat_interval,
        round_deadline=args.round_deadline,
        join_window=args.join_window,
        gate_tolerance=args.gate_tolerance,
        provider_accounts=provider_accounts,
        tdp_watts=args.tdp_watts,
        val_domains=val_domains,
    )
    cluster["val_domains_meta"] = val_domains_meta
    transport.put_json(Layout.CLUSTER, cluster)
    transport.put_file(Layout.CURRENT_MODEL, args.init_ckpt)
    transport.put_json(Layout.CURRENT_META, {
        "schema": "wubu.sync_cluster.current_model",
        "round": -1,
        "key": Layout.CURRENT_MODEL,
        "sha256": init_info["sha256"],
        "size_bytes": init_info["file_size"],
        "bpc": initial_eval["bpc"],
        "domains": initial_eval.get("domains") or {},
        "max_bn2": initial_eval.get("max_bn2"),
        "step": init_info.get("step", 0),
        "tokens_seen": init_info.get("tokens_seen", 0),
        "params": init_info.get("total_elems", 0),
        "state_kb": initial_eval.get("state_kb", 0.0),
        "summary": init_info,
        "updated_at": utc_now(),
    })
    print(json.dumps({
        "initialized": True,
        "shards": len(records),
        "initial_bpc": initial_eval["bpc"],
        "domains": initial_eval.get("domains") or {},
        "params": init_info.get("total_elems"),
        "provider_accounts": provider_accounts,
    }, indent=2, sort_keys=True))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    transport = make_transport(args.transport)
    cluster = transport.get_json(Layout.CLUSTER)
    binary = args.binary or cluster.get("binary") or "./wubu_fast"
    outer_bin = args.outer_bin or cluster.get("outer_bin") or "./wubu_aether_outer"
    with tempfile.TemporaryDirectory(prefix="wubu_sync_coord_") as tmp:
        coord = Coordinator(transport, workdir=Path(tmp), binary=binary, outer_bin=outer_bin)
        lock = transport.acquire_lock(
            Layout.COORDINATOR_LOCK,
            owner=f"coordinator-{os.getpid()}",
            ttl_sec=max(60.0, float(cluster.get("round_deadline", 30.0)) * 4),
        )
        if lock is None:
            sys.stderr.write("another coordinator holds the cluster lock\n")
            return 2
        try:
            report = coord.run_rounds(max_rounds=args.max_rounds)
        finally:
            release = getattr(transport, "release_lock", None)
            if release:
                release(Layout.COORDINATOR_LOCK)
        if args.json_out:
            Path(args.json_out).write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({
            "finished": True,
            "final_bpc": report["final"]["bpc"],
            "initial_bpc": report["initial"]["bpc"],
            "accepted_tokens": report["accepted_tokens"],
            "rounds": [
                {
                    "round": r.get("round"),
                    "committed": r.get("committed"),
                    "rolled_back": r.get("rolled_back"),
                    "bpc": r.get("bpc"),
                    "expired": r.get("expired"),
                }
                for r in report["rounds"]
            ],
        }, indent=2, sort_keys=True))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    transport = make_transport(args.transport)
    cluster = transport.get_json(Layout.CLUSTER)
    current = transport.get_json(Layout.CURRENT_META)
    nodes = read_membership(transport)
    print(json.dumps({
        "cluster": {
            "rounds": cluster.get("rounds"),
            "min_workers": cluster.get("min_workers"),
            "shards": len(cluster.get("shards") or []),
        },
        "current": {
            "round": current.get("round"),
            "bpc": current.get("bpc"),
            "sha256": current.get("sha256"),
            "tokens_seen": current.get("tokens_seen"),
        },
        "nodes": [
            {
                "node_id": n.get("node_id"),
                "provider": n.get("provider"),
                "account": n.get("account"),
                "status": n.get("status"),
            }
            for n in nodes
        ],
        "done": transport.exists(Layout.DONE),
    }, indent=2, sort_keys=True))
    return 0


def cmd_tick(args: argparse.Namespace) -> int:
    from tools.gpu_cluster.supervisor import run_tick

    report = run_tick(
        Path(args.repo_root),
        Path(args.state_dir),
        stop_file=args.stop_file or None,
        run_id=args.run_id or None,
        steps=args.steps,
        batch=args.batch,
        workers=args.workers,
        scale=args.scale,
        seed=args.seed,
        bundle_path=args.bundle or None,
        live=bool(args.live),
        seed_ckpt=args.seed_ckpt or None,
        export_ckpt=args.export_ckpt or None,
        session_minutes=args.session_minutes,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("ok") else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="WuBu sync cluster coordinator")
    sub = p.add_subparsers(dest="command", required=True)

    def add_train_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--steps", type=int, default=8)
        sp.add_argument("--batch", type=int, default=4)
        sp.add_argument("--lr", type=float, default=0.003)
        sp.add_argument("--seed", type=int, default=7)
        sp.add_argument("--scale", default="tiny")
        sp.add_argument("--d-model", type=int, default=32)
        sp.add_argument("--n-layers", type=int, default=2)
        sp.add_argument("--n-heads", type=int, default=2)
        sp.add_argument("--ctx-len", type=int, default=32)
        sp.add_argument("--d-ff", type=int, default=64)
        sp.add_argument("--checkpoint-every-steps", type=int, default=0,
                        help="save an intra-round partial checkpoint every N inner "
                             "steps; 0 runs the round in one invocation")
        sp.add_argument("--extra-arg", action="append", default=[])

    def add_outer_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--outer-lr", type=float, default=1.0)
        sp.add_argument("--momentum", type=float, default=0.0)
        sp.add_argument("--staleness-decay", type=float, default=0.0)
        sp.add_argument("--consensus-blend", type=float, default=0.0)
        sp.add_argument("--curvature", type=float, default=1e-8)
        sp.add_argument("--max-bn2", type=float, default=0.9)
        sp.add_argument("--eps", type=float, default=1e-9)
        sp.add_argument("--max-tangent-norm", type=float, default=1.0)
        sp.add_argument("--max-staleness", type=int, default=2)
        sp.add_argument("--max-delta-ratio", type=float, default=4.0)
        sp.add_argument("--max-tensor-growth", type=float, default=8.0)
        sp.add_argument("--max-tensor-floor", type=float, default=8.0)
        sp.add_argument("--max-update-ratio", type=float, default=2.0)
        sp.add_argument("--max-abs-param", type=float, default=1e6)

    p_init = sub.add_parser("init", help="initialize cluster state from a checkpoint")
    p_init.add_argument("--transport", required=True)
    p_init.add_argument("--corpus", required=True)
    p_init.add_argument("--val", required=True, dest="val")
    p_init.add_argument("--val-domain", action="append", default=[])
    p_init.add_argument("--init-ckpt", required=True)
    p_init.add_argument("--shards", type=int, default=3)
    p_init.add_argument("--rounds", type=int, default=2)
    p_init.add_argument("--min-workers", type=int, default=1)
    p_init.add_argument("--expected-nodes", type=int, default=0,
                        help="nodes expected per round; 0 => number of shards")
    p_init.add_argument("--lease-ttl", type=float, default=5.0)
    p_init.add_argument("--heartbeat-interval", type=float, default=0.2)
    p_init.add_argument("--round-deadline", type=float, default=30.0)
    p_init.add_argument("--join-window", type=float, default=1.0)
    p_init.add_argument("--gate-tolerance", type=float, default=0.0)
    p_init.add_argument("--tdp-watts", type=float, default=65.0)
    p_init.add_argument("--provider-account", action="append", default=[])
    p_init.add_argument("--binary", default="./wubu_fast")
    p_init.add_argument("--outer-bin", default="./wubu_aether_outer")
    p_init.add_argument("--force", action="store_true")
    add_train_args(p_init)
    add_outer_args(p_init)
    p_init.set_defaults(func=cmd_init)

    p_run = sub.add_parser("run", help="run cluster rounds")
    p_run.add_argument("--transport", required=True)
    p_run.add_argument("--binary", default="")
    p_run.add_argument("--outer-bin", default="")
    p_run.add_argument("--max-rounds", type=int, default=None)
    p_run.add_argument("--json-out", default="")
    p_run.set_defaults(func=cmd_run)

    p_status = sub.add_parser("status", help="print cluster status")
    p_status.add_argument("--transport", required=True)
    p_status.set_defaults(func=cmd_status)

    p_tick = sub.add_parser(
        "tick",
        help="reconcile the two free GPU nodes against live sessions; cron-safe",
    )
    p_tick.add_argument("--state-dir", required=True)
    p_tick.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    p_tick.add_argument("--stop-file", default="")
    p_tick.add_argument("--run-id", default="")
    p_tick.add_argument("--steps", type=int, default=500)
    p_tick.add_argument("--batch", type=int, default=16)
    p_tick.add_argument("--workers", type=int, default=4)
    p_tick.add_argument("--scale", default="base")
    p_tick.add_argument("--seed", type=int, default=42)
    p_tick.add_argument("--bundle", default="")
    p_tick.add_argument(
        "--seed-ckpt",
        default="",
        help="starting checkpoint when the store is empty; adopted later if it "
             "scores better BPC than the cluster latest on the same validation data",
    )
    p_tick.add_argument(
        "--export-ckpt",
        default="",
        help="atomically export the cluster's latest accepted checkpoint here",
    )
    p_tick.add_argument(
        "--session-minutes",
        type=float,
        default=0.0,
        help="size each session by wall time (minutes), saving before the deadline",
    )
    p_tick.add_argument(
        "--live",
        action="store_true",
        help="actually allocate/stop remote sessions; default is a read-only dry run",
    )
    p_tick.set_defaults(func=cmd_tick)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
