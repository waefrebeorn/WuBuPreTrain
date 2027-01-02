#!/usr/bin/env python3
"""Hive peer manifests publish checkpoint_key; peer sync also reads legacy checkpoint.

Offline: uses the local directory transport and deterministic stub scoring.
No training and no network.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts import wubu_peer_sync as sync  # noqa: E402
import wubu_hive_node as hive  # noqa: E402


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class LocalHub:
    def __init__(self, root: Path):
        self.root = root

    def put_file(self, key, source, message=""):
        dest = self.root / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)


class PeerCheckpointKeyTests(unittest.TestCase):
    def run_case(self, mutate=None):
        with tempfile.TemporaryDirectory(prefix="wubu_peer_key_") as tmp:
            work = Path(tmp)
            hub = work / "hub"
            hub.mkdir()
            peer = work / "peer.wubu"
            peer.write_bytes(b"peer checkpoint bytes")
            local = work / "local"
            local.mkdir()
            (local / "wubu.best.wubu").write_bytes(b"local checkpoint bytes")
            val = work / "val.txt"
            val.write_text("validation text\n", encoding="utf-8")
            published = hive.publish_checkpoint(
                LocalHub(hub), "grokbot", str(peer),
                {"bpc": 2.0, "domains": {}, "sha256": sha(peer.read_bytes()),
                 "bytes": peer.stat().st_size},
                val, share_val=False,
            )
            manifest_path = hub / "peers" / "grokbot" / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest, published)
            if mutate is not None:
                mutate(manifest)
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            binary = work / "fake_wubu"
            binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            binary.chmod(0o755)

            def fake_eval(_binary, path, vals):
                bpc = 2.0 if Path(path).read_bytes() == peer.read_bytes() else 3.0
                return {"bpc": bpc, "domains": {name: bpc for name, _ in vals}}

            args = sync.build_parser().parse_args([
                "sync", "--repo", "owner/repo", "--node", "hermes",
                "--ckpt-dir", str(local), "--bin", str(binary), "--val", str(val),
            ])
            with mock.patch.dict(os.environ, {"WUBU_PEER_SYNC_TRANSPORT": f"local:{hub}"}), \
                 mock.patch.object(sync.ckpt_mod, "summarize_checkpoint",
                                   return_value={"step": 0, "tokens_seen": 0}), \
                 mock.patch.object(sync, "_compatible", return_value=[]), \
                 mock.patch.object(sync, "eval_checkpoint", side_effect=fake_eval), \
                 mock.patch.object(sync, "_find_outer_bin", return_value=None), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()):
                rc = sync.cmd_sync(args)
            self.assertEqual(rc, 0)
            result = json.loads((local / "peer_sync_result.json").read_text(encoding="utf-8"))
            return published, result

    def assert_adopted(self, result):
        self.assertEqual(len(result["attempts"]), 1, result)
        attempt = result["attempts"][0]
        self.assertEqual(attempt["status"], "accepted", attempt)
        self.assertIsNotNone(result["adopted"])
        self.assertEqual(result["adopted"]["peer"], "grokbot")

    def test_writer_emits_checkpoint_key_and_reader_adopts(self):
        published, result = self.run_case()
        self.assertEqual(published["checkpoint_key"], "peers/grokbot/wubu.wubu")
        self.assertEqual(published["checkpoint"], "wubu.wubu")
        self.assert_adopted(result)

    def test_legacy_bare_checkpoint_filename(self):
        _, result = self.run_case(lambda m: m.pop("checkpoint_key"))
        self.assert_adopted(result)

    def test_legacy_full_checkpoint_path(self):
        def mutate(m):
            m.pop("checkpoint_key")
            m["checkpoint"] = "peers/grokbot/wubu.wubu"
        _, result = self.run_case(mutate)
        self.assert_adopted(result)

    def test_current_key_takes_precedence_over_legacy(self):
        _, result = self.run_case(lambda m: m.update(checkpoint="missing.wubu"))
        self.assert_adopted(result)

    def test_legacy_manifest_still_verifies_checksum(self):
        def mutate(m):
            m.pop("checkpoint_key")
            m["sha256"] = sha(b"different")
        _, result = self.run_case(mutate)
        self.assertEqual(result["attempts"][0]["reason"], "sha256_mismatch")
        self.assertIsNone(result["adopted"])

    def test_missing_or_unsafe_checkpoint_is_rejected(self):
        for legacy in (None, "", "../other/wubu.wubu", "/tmp/wubu.wubu", 7):
            with self.subTest(legacy=legacy):
                def mutate(m, legacy=legacy):
                    m.pop("checkpoint_key")
                    m.pop("checkpoint")
                    if legacy is not None:
                        m["checkpoint"] = legacy
                _, result = self.run_case(mutate)
                self.assertEqual(result["attempts"][0]["reason"], "missing_checkpoint_key")
                self.assertIsNone(result["adopted"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
