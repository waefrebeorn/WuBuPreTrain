#!/usr/bin/env python3
"""G6 ingest: real multimodal Parquet streaming test (image, audio, video).

Offline checks cover schema classification, Parquet footer parsing and
order-preserving decoding of an interleaved row.  Live checks stream one real
row from each of three public Hugging Face Parquet datasets (an image dataset,
an audio+transcript dataset and a video dataset) and verify the emitted frame
modality, sniffed codec, row pairing flags and order.

Run: python3 tests/test_ingest_multimodal_parquet.py
"""
from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import hf_omni_catalog as catalog  # noqa: E402
import stream_omni_parquet as omni  # noqa: E402
import wubu_ingest_schema as schema  # noqa: E402

LIVE_IMAGE = ("huggingface/documentation-images", "default", "train", "png")
LIVE_AUDIO = ("hf-internal-testing/librispeech_asr_dummy", "clean",
              "validation", "flac")
LIVE_VIDEO = ("cfahlgren1/tesla-fsd-drive-5min", "videos", "train", "mp4")


def _cfg():
    return catalog.StreamConfig(
        page_size=1, queue_depth=1, workers=1, max_retries=2, timeout_s=30.0,
        max_row_bytes=8 << 20, max_frame_bytes=16 << 20,
        max_buffer_bytes=8 << 20, max_rows=16, max_row_chars=1 << 20).validate()


def _network_available() -> bool:
    try:
        status, _, _ = schema._get(
            f"{schema.DS_SERVER}/info?dataset=hf-internal-testing/librispeech_asr_dummy",
            timeout=8.0)
        return status == 200
    except Exception:
        return False


class SchemaClassificationTest(unittest.TestCase):
    def test_offline_self_test(self):
        self.assertEqual(schema.run_self_test(), 0)

    def test_parquet_footer_and_features_classify_media(self):
        footer = schema.make_file_meta_data([
            schema.make_schema_element("schema", num_children=3),
            schema.make_schema_element("image", num_children=2),
            schema.make_schema_element("bytes", physical=6),
            schema.make_schema_element("path", physical=6, converted=0),
            schema.make_schema_element("audio", num_children=2),
            schema.make_schema_element("bytes", physical=6),
            schema.make_schema_element("path", physical=6, converted=0),
            schema.make_schema_element("text", physical=6, converted=0),
        ], num_rows=3)
        fcols = schema.parquet_footer_columns(footer)["columns"]
        fmap = {c["name"]: c for c in fcols}
        self.assertTrue(fmap["image"]["has_bytes"] and fmap["image"]["has_path"])
        self.assertTrue(fmap["audio"]["nested"])
        self.assertEqual(fmap["text"]["physical_types"], ["BYTE_ARRAY"])

        features = {
            "image": {"_type": "Image"},
            "audio": {"_type": "Audio", "sampling_rate": 16000},
            "text": {"_type": "Value", "dtype": "string"},
            "emotion": {"_type": "ClassLabel", "names": ["neutral", "happy"]},
            "video": {"_type": "Video"},
        }
        cols = {c["name"]: c for c in schema.classify_features(features)}
        self.assertEqual(cols["image"]["modality"], "image")
        self.assertEqual(cols["audio"]["modality"], "audio")
        self.assertEqual(cols["video"]["modality"], "video")
        self.assertEqual(cols["emotion"]["role"], "emotion")
        self.assertEqual(cols["text"]["role"], "transcript")

    def test_offline_interleaved_decode_order_and_pairing(self):
        cfg = _cfg()
        png = base64_png()
        import base64
        row = {
            "image": {"bytes": base64.b64encode(png).decode("ascii")},
            "caption": "a red square",
            "emotion": "happy",
        }
        columns = [
            {"name": "image", "modality": "image", "role": "image", "codec": "auto"},
            {"name": "caption", "modality": "text", "role": "caption", "codec": "utf-8"},
            {"name": "emotion", "modality": "label", "role": "emotion", "codec": "utf-8"},
        ]
        frames, code = omni.decode_omni_row({"row": row}, cfg, columns)
        self.assertEqual(code, catalog.ERR_OK)
        self.assertEqual([f[0] for f in frames],
                         [omni.MOD_IMAGE, omni.MOD_TEXT, omni.MOD_TEXT])
        self.assertTrue(frames[0][2]["flags"] & omni.FLAG_ROW_START)
        self.assertTrue(frames[-1][2]["flags"] & omni.FLAG_ROW_END)
        self.assertIn(b"emotion: happy", frames[-1][1])

    def test_media_frame_keeps_sniffed_codec_in_metadata(self):
        cfg = _cfg()
        import base64
        row = {"image": {"bytes": base64.b64encode(base64_png()).decode("ascii")}}
        columns = [
            {"name": "image", "modality": "image", "role": "image", "codec": "auto"},
        ]
        frames, code = omni.decode_omni_row({"row": row}, cfg, columns)
        self.assertEqual(code, catalog.ERR_OK)
        self.assertEqual(frames[0][2].get("codec"), "png",
                         "emitted frame metadata must carry the sniffed codec")

    def test_media_resolver_never_sends_hf_auth_to_foreign_host(self):
        cfg = _cfg()
        seen = {}

        def fake_fetch(url, headers=None, timeout=0.0, max_retries=0):
            seen["headers"] = dict(headers or {})
            return base64_png(), {}, 0.0

        from unittest import mock
        with mock.patch.object(schema, "_auth_headers",
                               return_value={"Authorization": "Bearer secret"}):
            resolver = omni.MediaResolver(cfg, max_bytes=1024 << 10,
                                          allow_network=True,
                                          fetch_bytes=fake_fetch)
            body = resolver("https://evil.example.com/steal.png")
            self.assertIsNotNone(body)
            self.assertNotIn("Authorization", seen["headers"],
                             "token leaked to a row-supplied foreign host")
            resolver("https://huggingface.co/datasets/a/resolve/main/x.png")
            self.assertEqual(seen["headers"].get("Authorization"),
                             "Bearer secret",
                             "allowlisted HF host still receives auth")

    def test_parquet_logical_type_is_preserved(self):
        footer = schema.make_file_meta_data([
            schema.make_schema_element("schema", num_children=1),
            schema.make_schema_element("ts", physical=2, logical=8),
        ], num_rows=1)
        cols = schema.parquet_footer_columns(footer)["columns"]
        self.assertEqual(len(cols), 1)
        self.assertEqual(cols[0]["logical_types"], ["TIMESTAMP"],
                         "logical-only Parquet type must survive footer parsing")


class IngestReviewFixTest(unittest.TestCase):
    def test_media_resolver_scopes_auth_to_hf_hosts(self):
        calls = []

        def fake_fetch(url, headers=None, timeout=0.0, max_retries=1):
            calls.append((url, dict(headers or {})))
            return b"not-media", {}, 0.0

        cfg = _cfg()
        resolver = omni.MediaResolver(cfg, max_bytes=64, fetch_bytes=fake_fetch)
        with tempfile.NamedTemporaryFile("w", delete=False) as handle:
            handle.write("hf_secret_token")
            token_path = handle.name
        old_token_path = os.environ.get("HF_TOKEN_PATH")
        os.environ["HF_TOKEN_PATH"] = token_path
        try:
            self.assertIsNotNone(resolver("https://evil.example/a.png"))
            self.assertIsNotNone(resolver("http://huggingface.co/a.png"))
            self.assertIsNotNone(resolver("https://huggingface.co/a.png"))
            self.assertIsNotNone(
                resolver("https://datasets-server.huggingface.co/a.png"))
        finally:
            if old_token_path is None:
                os.environ.pop("HF_TOKEN_PATH", None)
            else:
                os.environ["HF_TOKEN_PATH"] = old_token_path
            os.unlink(token_path)
        self.assertEqual(len(calls), 4)
        for url, headers in calls[:2]:
            self.assertNotIn("Authorization", headers, url)
        for url, headers in calls[2:]:
            self.assertEqual(headers.get("Authorization"),
                             "Bearer hf_secret_token", url)

    def test_parquet_logical_type_union_is_parsed(self):
        footer = schema.make_file_meta_data([
            schema.make_schema_element("schema", num_children=1),
            schema.make_schema_element("ts", physical=7, logical=8,
                                       repetition=0),
        ], num_rows=1)
        parsed = schema.parse_parquet_footer(footer)
        self.assertIn(10, parsed["schema"][1])
        self.assertIn(8, parsed["schema"][1][10])
        cols = schema.parquet_footer_columns(footer)["columns"]
        self.assertIn("TIMESTAMP", cols[0]["logical_types"])

    def test_decoded_media_frame_retains_sniffed_codec(self):
        cfg = _cfg()
        png = base64_png()
        row = {"image": {"bytes": base64.b64encode(png).decode("ascii")}}
        columns = [{"name": "image", "modality": "image", "role": "image",
                    "codec": "auto"}]
        frames, code = omni.decode_omni_row({"row": row}, cfg, columns)
        self.assertEqual(code, catalog.ERR_OK)
        self.assertEqual(frames[0][0], omni.MOD_IMAGE)
        self.assertEqual(frames[0][2].get("codec"), "png")

        wav = b"RIFF\x00\x00\x00\x00WAVEfmt " + b"\x00" * 32
        row = {"audio": {"bytes": base64.b64encode(wav).decode("ascii")}}
        columns = [{"name": "audio", "modality": "audio", "role": "audio",
                    "codec": "auto"}]
        frames, code = omni.decode_omni_row({"row": row}, cfg, columns)
        self.assertEqual(code, catalog.ERR_OK)
        self.assertEqual(frames[0][0], omni.MOD_RAW_AUDIO)
        self.assertEqual(frames[0][2].get("codec"), "wav")


def base64_png() -> bytes:
    # 1x1 transparent PNG
    import base64
    return base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
        "YPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==")


@unittest.skipUnless(_network_available(), "public datasets-server unavailable")
class LiveMultimodalParquetTest(unittest.TestCase):
    def _stream(self, dataset, config, split):
        cfg = _cfg()
        plan = schema.classify_dataset(dataset, config, split, timeout=30.0)
        self.assertIn("columns", plan)
        self.assertTrue(plan["columns"], f"no columns classified for {dataset}")
        payload = catalog.fetch_rows(dataset, config, split, offset=0, length=1,
                                     timeout=cfg.timeout_s)
        rows = payload.get("rows") if isinstance(payload, dict) else None
        self.assertTrue(rows, f"no rows for {dataset}")
        resolver = omni.MediaResolver(cfg, max_bytes=4 << 20)
        frames, code = omni.decode_omni_row(rows[0], cfg, plan["columns"],
                                            resolver)
        self.assertEqual(code, catalog.ERR_OK, f"decode failed for {dataset}")
        return plan, frames, resolver

    def test_live_image_column(self):
        plan, frames, resolver = self._stream(*LIVE_IMAGE[:3])
        media = [f for f in frames if f[0] == omni.MOD_IMAGE]
        self.assertTrue(media, "image dataset emitted no image frame")
        self.assertEqual(schema.sniff_codec(media[0][1]), LIVE_IMAGE[3])
        self.assertGreater(resolver.fetched, 0)

    def test_live_audio_and_transcript_pairing(self):
        plan, frames, resolver = self._stream(*LIVE_AUDIO[:3])
        audio = [f for f in frames if f[0] == omni.MOD_RAW_AUDIO]
        text = [f for f in frames if f[0] == omni.MOD_TEXT]
        self.assertTrue(audio, "audio dataset emitted no audio frame")
        self.assertTrue(text, "audio dataset emitted no transcript frame")
        self.assertEqual(schema.sniff_codec(audio[0][1]), "flac")
        rows = [c for c in plan["columns"] if c["modality"] == "audio"]
        self.assertEqual(rows[0]["role"], "audio")
        self.assertIn("librispeech", plan["dataset"])

    def test_live_video_column(self):
        plan, frames, resolver = self._stream(*LIVE_VIDEO[:3])
        video = [f for f in frames if f[0] == omni.MOD_VIDEO]
        self.assertTrue(video, "video dataset emitted no video frame")
        self.assertEqual(schema.sniff_codec(video[0][1]), LIVE_VIDEO[3])
        self.assertGreater(resolver.fetched, 0)

    def test_live_multimodal_catalog_entry_has_media_columns(self):
        plan = schema.classify_dataset(*LIVE_AUDIO[:3], timeout=30.0)
        block = {
            "format": "parquet", "adapter": "parquet-stream",
            "columns": plan["columns"],
            "modalities": plan["modalities"],
            "media_columns": plan["media_columns"],
        }
        self.assertEqual(block["format"], "parquet")
        self.assertIn("audio", block["modalities"])
        self.assertTrue(any(c["column"] == "audio"
                            for c in block["media_columns"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
