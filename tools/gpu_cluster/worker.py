#!/usr/bin/env python3
"""WuBu synchronized low-communication training cluster worker.

A worker joins the cluster, heartbeats and renews leases, runs real
``wubu_fast`` training on its assigned disjoint data shard from the current
base checkpoint, and uploads the resulting ``.wubu`` delta plus metadata.
Rounds are idempotent: a restarted/preempted worker detects an already
uploaded delta or resumes from its last committed round.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.gpu_cluster import ckpt as ckpt_mod
    from tools.gpu_cluster.protocol import (
        Layout,
        TrainingSpec,
        account_allowed,
        atomic_write_json,
        finite,
        make_delta_meta,
        make_heartbeat,
        make_node_record,
        read_json,
        sha256_file,
        utc_epoch,
        utc_now,
    )
    from tools.gpu_cluster.transport import MissingKey, TransportError, make_transport
else:
    from . import ckpt as ckpt_mod
    from .protocol import (
        Layout,
        TrainingSpec,
        account_allowed,
        atomic_write_json,
        finite,
        make_delta_meta,
        make_heartbeat,
        make_node_record,
        read_json,
        sha256_file,
        utc_epoch,
        utc_now,
    )
    from .transport import MissingKey, TransportError, make_transport


def _child_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(ru.ru_utime) + float(ru.ru_stime)


class Worker:
    def __init__(
        self,
        transport,
        *,
        node_id: str,
        binary: str,
        provider: str,
        account: str,
        workdir: Path,
        heartbeat_interval: float = 0.2,
        poll_interval: float = 0.1,
        train_timeout: float = 600.0,
    ):
        self.transport = transport
        self.node_id = node_id
        self.binary = str(binary)
        self.provider = provider
        self.account = account
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.heartbeat_interval = max(0.05, float(heartbeat_interval))
        self.poll_interval = max(0.02, float(poll_interval))
        self.train_timeout = float(train_timeout)
        self.cluster: dict[str, Any] = {}
        self.current_round = -1
        self.status = "joining"
        self.work_units = 0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    # ---- heartbeat / lease ----
    def _heartbeat_once(self) -> None:
        with self._lock:
            rnd = self.current_round
            status = self.status
            units = self.work_units
        hb = make_heartbeat(
            node_id=self.node_id,
            provider=self.provider,
            account=self.account,
            status=status,
            round_id=rnd,
            work_units=units,
        )
        try:
            self.transport.put_json(Layout.heartbeat(self.node_id), hb)
            if rnd >= 0:
                lease_key = Layout.lease(rnd, self.node_id)
                if self.transport.exists(lease_key):
                    lease = self.transport.get_json(lease_key)
                    if lease.get("node_id") == self.node_id and \
                            lease.get("status") == "active":
                        now = utc_epoch()
                        lease["heartbeat_epoch"] = now
                        lease["expires_epoch"] = (
                            now + float(self.cluster.get("lease_ttl", 5.0)))
                        self.transport.put_json(lease_key, lease)
        except (MissingKey, TransportError, ValueError, OSError):
            pass

    def _heartbeat_loop(self) -> None:
        while not self._stop.is_set():
            self._heartbeat_once()
            self._stop.wait(self.heartbeat_interval)

    def start_heartbeat(self) -> None:
        self._thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._thread.start()

    def stop_heartbeat(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    # ---- registration ----
    def join(self) -> bool:
        self.cluster = self.transport.get_json(Layout.CLUSTER)
        allowed, reason = account_allowed(
            provider=self.provider,
            account=self.account,
            provider_accounts=self.cluster.get("provider_accounts") or {},
        )
        if not allowed:
            sys.stderr.write(f"join rejected: {reason}\n")
            return False
        record = make_node_record(
            node_id=self.node_id,
            provider=self.provider,
            account=self.account,
            pid=os.getpid(),
        )
        existing = None
        try:
            existing = self.transport.get_json(Layout.node(self.node_id))
        except (MissingKey, TransportError, ValueError):
            existing = None
        if existing and existing.get("joined_at"):
            record["joined_at"] = existing["joined_at"]
            record["joined_epoch"] = existing.get("joined_epoch", record["joined_epoch"])
        record["status"] = "active"
        self.transport.put_json(Layout.node(self.node_id), record)
        self.status = "idle"
        self._heartbeat_once()
        return True

    def leave(self) -> None:
        try:
            record = self.transport.get_json(Layout.node(self.node_id))
        except (MissingKey, TransportError, ValueError):
            return
        record["status"] = "left"
        record["left_at"] = utc_now()
        try:
            self.transport.put_json(Layout.node(self.node_id), record)
        except (TransportError, OSError):
            pass

    # ---- round helpers ----
    def _download(self, key: str, dest: Path, expected_sha: str) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file() and sha256_file(dest) == expected_sha:
            return dest
        self.transport.get_file(key, dest)
        got = sha256_file(dest)
        if got != expected_sha:
            raise RuntimeError(
                f"checksum mismatch downloading {key}: got {got} want {expected_sha}")
        return dest

    def _already_submitted(self, round_id: int, base_sha: str) -> bool:
        try:
            meta = self.transport.get_json(Layout.delta_meta(round_id, self.node_id))
        except (MissingKey, TransportError, ValueError):
            return False
        if meta.get("base_sha256") != base_sha:
            return False
        local = self.workdir / f"submitted_r{round_id}.wubu"
        try:
            self.transport.get_file(Layout.delta(round_id, self.node_id), local)
        except (MissingKey, TransportError):
            return False
        return sha256_file(local) == meta.get("sha256")

    def _partial_ready(
        self,
        round_id: int,
        base_sha: str,
        shard_sha: str,
        steps: int,
        base_summary: dict[str, Any],
    ) -> tuple[Path | None, int]:
        part = self.workdir / f"partial_r{round_id}.wubu"
        side = self.workdir / f"partial_r{round_id}.json"
        if not part.is_file() or not side.is_file():
            return None, 0
        try:
            info = read_json(side)
        except (OSError, ValueError):
            return None, 0
        if info.get("base_sha256") != base_sha:
            return None, 0
        if info.get("shard_sha256") != shard_sha:
            return None, 0
        try:
            summary = ckpt_mod.summarize_checkpoint(part)
        except ckpt_mod.CheckpointError:
            return None, 0
        if ckpt_mod.validate_summary(summary):
            return None, 0
        inferred = (int(summary.get("step") or 0)
                    - int(base_summary.get("step") or 0))
        # The checkpoint's internal step counter is not a count of requested
        # training steps (it advances by extra inner steps under the enabled
        # designs), so the sidecar is the authority for how many requested
        # steps completed. The counter is only a monotonicity check.
        done = int(info.get("steps_done") or 0)
        if done <= 0:
            done = inferred
        if done <= 0 or done > steps or inferred <= 0:
            return None, 0
        return part, done

    def process_round(self, round_id: int) -> bool:
        """Process one round; returns True when the round is finished."""
        manifest_key = Layout.round_manifest(round_id)
        if not self.transport.exists(manifest_key):
            return False
        manifest = self.transport.get_json(manifest_key)
        assignments = manifest.get("assignments") or {}
        if self.node_id not in assignments:
            return self.transport.exists(Layout.committed(round_id))
        if self.transport.exists(Layout.committed(round_id)):
            return True

        with self._lock:
            self.current_round = round_id
            self.status = "training"
            self.work_units = round_id
        self._heartbeat_once()

        base_sha = str(manifest["base_sha256"])
        base_key = str(manifest.get("base_key") or Layout.CURRENT_MODEL)
        base_local = self.workdir / "models" / f"{base_sha}.wubu"

        if self._already_submitted(round_id, base_sha):
            with self._lock:
                self.status = "waiting_commit"
            return self.transport.exists(Layout.committed(round_id))

        self._download(base_key, base_local, base_sha)
        base_summary = ckpt_mod.summarize_checkpoint(base_local)

        assign = assignments[self.node_id]
        shard_key = str(assign["shard_key"])
        shard_sha = str(assign["shard_sha256"])
        shard_local = self.workdir / "shards" / f"{shard_sha}.txt"
        self._download(shard_key, shard_local, shard_sha)

        training = TrainingSpec.from_dict(manifest.get("training") or {})
        partial_path = self.workdir / f"partial_r{round_id}.wubu"
        partial_side = self.workdir / f"partial_r{round_id}.json"
        _, done_steps = self._partial_ready(
            round_id, base_sha, shard_sha, int(training.steps), base_summary)
        initial_done = int(done_steps)
        resume_label = "partial" if initial_done > 0 else "base"
        out_local = self.workdir / f"delta_r{round_id}.wubu"
        log_path = self.workdir / f"train_r{round_id}.log"
        checkpoint_every = int(training.checkpoint_every_steps or 0)
        t0 = time.monotonic()
        cpu0 = _child_cpu_seconds()
        with log_path.open("w", encoding="utf-8"):
            pass
        while done_steps < int(training.steps):
            remaining = int(training.steps) - int(done_steps)
            chunk = (remaining if checkpoint_every <= 0
                     else min(checkpoint_every, remaining))
            resume_path = partial_path if done_steps > 0 else base_local
            cmd = [
                self.binary,
                *training.train_args(
                    str(shard_local), str(partial_path),
                    resume_path=str(resume_path),
                    steps=chunk,
                ),
            ]
            with log_path.open("a", encoding="utf-8") as log:
                proc = subprocess.run(
                    cmd, stdout=log, stderr=subprocess.STDOUT,
                    text=True, timeout=self.train_timeout,
                )
            if proc.returncode != 0:
                with self._lock:
                    self.status = "train_failed"
                raise RuntimeError(
                    f"wubu_fast training failed rc={proc.returncode}; "
                    f"see {log_path}")
            done_steps += chunk
            atomic_write_json(partial_side, {
                "round": round_id,
                "node_id": self.node_id,
                "base_sha256": base_sha,
                "shard_sha256": shard_sha,
                "steps_done": int(done_steps),
                "checkpoint_sha256": sha256_file(partial_path),
                "updated_at": utc_now(),
            })
        train_seconds = time.monotonic() - t0
        cpu_seconds = max(0.0, _child_cpu_seconds() - cpu0)
        if not partial_path.is_file():
            raise RuntimeError("training produced no checkpoint")
        shutil.copyfile(partial_path, out_local)

        summary = ckpt_mod.summarize_checkpoint(out_local)
        reasons = ckpt_mod.validate_summary(summary)
        if not reasons:
            try:
                ratio = ckpt_mod.delta_norm_ratio(base_local, out_local)
            except ckpt_mod.CheckpointError as exc:
                ratio = float("nan")
                reasons.append(f"delta_norm_ratio_failed:{exc}")
            outer_cfg = manifest.get("outer") or {}
            reasons = ckpt_mod.validate_delta_summary(
                base_summary, summary,
                max_param_growth=float(outer_cfg.get("max_tensor_growth", 8.0)),
                delta_norm_ratio=ratio,
                max_delta_ratio=float(outer_cfg.get("max_delta_ratio", 4.0)),
                norm_floor=float(outer_cfg.get("max_tensor_floor", 8.0)),
            )
        if reasons:
            # Keep the partial for debugging; do not publish an invalid delta.
            with self._lock:
                self.status = "delta_invalid"
            raise RuntimeError(f"trained delta rejected: {', '.join(reasons)}")

        delta_sha = sha256_file(out_local)
        size_bytes = out_local.stat().st_size
        meta = make_delta_meta(
            round_id=round_id,
            node_id=self.node_id,
            base_sha256=base_sha,
            delta_sha256=delta_sha,
            size_bytes=size_bytes,
            shard_key=shard_key,
            shard_sha256=shard_sha,
            summary=summary,
            training=training,
            steps=int(training.steps),
            tokens_seen=int(summary.get("tokens_seen", 0)),
            steps_done=int(training.steps),
            train_seconds=train_seconds,
            cpu_seconds=cpu_seconds,
            pid=os.getpid(),
            provider=self.provider,
            account=self.account,
            resumed_from=resume_label,
        )
        meta["steps_this_run"] = max(0, int(training.steps) - int(initial_done))
        meta["tokens_trained"] = max(
            0, int(summary.get("tokens_seen", 0))
            - int(base_summary.get("tokens_seen", 0)))
        self.transport.put_file(Layout.delta(round_id, self.node_id), out_local)
        self.transport.put_json(Layout.delta_meta(round_id, self.node_id), meta)
        with self._lock:
            self.status = "waiting_commit"
        self._heartbeat_once()
        state = {
            "node_id": self.node_id,
            "round": round_id,
            "base_sha256": base_sha,
            "shard_sha256": shard_sha,
            "delta_sha256": delta_sha,
            "steps_done": int(training.steps),
            "tokens_seen": int(summary.get("tokens_seen", 0)),
            "submitted_at": utc_now(),
        }
        (self.workdir / "node_state.json").write_text(
            json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return self.transport.exists(Layout.committed(round_id))

    def run(self, max_rounds: int | None = None) -> int:
        if not self.join():
            return 2
        self.start_heartbeat()
        try:
            total_rounds = int(self.cluster.get("rounds", 1))
            if max_rounds is not None:
                total_rounds = min(total_rounds, int(max_rounds))
            round_id = 0
            while round_id < total_rounds:
                if self.transport.exists(Layout.DONE):
                    break
                if self.transport.exists(Layout.committed(round_id)):
                    round_id += 1
                    continue
                if not self.transport.exists(Layout.round_manifest(round_id)):
                    with self._lock:
                        self.current_round = round_id
                        self.status = "waiting_manifest"
                    self._heartbeat_once()
                    time.sleep(self.poll_interval)
                    continue
                manifest = self.transport.get_json(Layout.round_manifest(round_id))
                if self.node_id not in (manifest.get("assignments") or {}):
                    # Joined too late for this round: wait for it to finish.
                    if self.transport.exists(Layout.committed(round_id)) or \
                            self.transport.exists(Layout.DONE):
                        round_id += 1
                        continue
                    time.sleep(self.poll_interval)
                    continue
                self.process_round(round_id)
                while not self.transport.exists(Layout.committed(round_id)) and \
                        not self.transport.exists(Layout.DONE):
                    time.sleep(self.poll_interval)
                round_id += 1
            # Wait briefly for the coordinator's final marker, then exit clean.
            deadline = time.monotonic() + 10.0
            while not self.transport.exists(Layout.DONE) and time.monotonic() < deadline:
                time.sleep(self.poll_interval)
            return 0
        finally:
            self.stop_heartbeat()
            self.leave()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="WuBu sync cluster worker")
    sub = p.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="join cluster and train assigned shards")
    p_run.add_argument("--transport", required=True)
    p_run.add_argument("--node-id", required=True)
    p_run.add_argument("--binary", default="./wubu_fast")
    p_run.add_argument("--provider", default="local")
    p_run.add_argument("--account", default="local")
    p_run.add_argument("--workdir", default="")
    p_run.add_argument("--heartbeat-interval", type=float, default=0.2)
    p_run.add_argument("--poll-interval", type=float, default=0.1)
    p_run.add_argument("--train-timeout", type=float, default=600.0)
    p_run.add_argument("--max-rounds", type=int, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        transport = make_transport(args.transport)
        workdir = Path(args.workdir) if args.workdir else (
            Path("obj") / "sync_cluster_worker" / args.node_id)
        worker = Worker(
            transport,
            node_id=args.node_id,
            binary=args.binary,
            provider=args.provider,
            account=args.account,
            workdir=workdir,
            heartbeat_interval=args.heartbeat_interval,
            poll_interval=args.poll_interval,
            train_timeout=args.train_timeout,
        )
        return worker.run(max_rounds=args.max_rounds)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
