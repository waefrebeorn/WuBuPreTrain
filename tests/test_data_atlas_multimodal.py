#!/usr/bin/env python3
"""Data atlas per-column modality classification and live multimodal streaming."""
from __future__ import annotations

import base64
import io
import json
import sys
import unittest
import urllib.request
import urllib.parse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import hf_omni_catalog as catalog  # noqa: E402
import parquet_media as media  # noqa: E402
import stream_omni_parquet as streamer  # noqa: E402

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24
MP4_BYTES = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 24

LIVE_MEDIA = [
    {
        "dataset": "ai-enthusiasm-community/Flickr30k",
        "config": "default",
        "split": "train",
        "modality": "image",
        "frame": streamer.MOD_IMAGE,
        "codecs": ("png", "jpeg", "webp", "gif", "bmp", "tiff"),
        "paired_modality": "caption",
    },
    {
        "dataset": "PolyAI/minds14",
        "config": "all",
        "split": "train",
        "modality": "audio",
        "frame": streamer.MOD_RAW_AUDIO,
        "codecs": ("wav", "flac", "mp3", "ogg"),
        "paired_modality": "transcript",
    },
    {
        "dataset": "nateraw/kinetics",
        "config": "default",
        "split": "train",
        "modality": "video",
        "frame": streamer.MOD_VIDEO,
        "codecs": ("mp4", "webm", "avi", "mpegts"),
        "paired_modality": "label",
    },
]


class ColumnClassificationTest(unittest.TestCase):
    def test_classifies_every_kind_of_column(self):
        features = {
            "caption": {"dtype": "string", "_type": "Value"},
            "image": {"_type": "Image"},
            "audio": {"_type": "Audio", "sampling_rate": 16000},
            "transcript": {"dtype": "string", "_type": "Value"},
            "emotion": {"names": ["neutral", "happy"], "_type": "ClassLabel"},
            "bbox": {"_type": "List", "feature": {"dtype": "float64", "_type": "Value"}},
            "timestamp": {"dtype": "float32", "_type": "Value"},
            "videos": {"_type": "List", "feature": {"_type": "Video"}},
        }
        block = media.classify_parquet_features(features)
        by_name = {c["name"]: c for c in block["columns"]}
        self.assertEqual(by_name["caption"]["modality"], "caption")
        self.assertEqual(by_name["image"]["modality"], "image")
        self.assertEqual(by_name["audio"]["modality"], "audio")
        self.assertEqual(by_name["audio"]["codec"], "wav")
        self.assertEqual(by_name["transcript"]["modality"], "transcript")
        self.assertEqual(by_name["emotion"]["modality"], "emotion")
        self.assertEqual(by_name["bbox"]["modality"], "bbox")
        self.assertEqual(by_name["timestamp"]["modality"], "timestamp")
        self.assertEqual(by_name["videos"]["modality"], "video")
        self.assertTrue(block["has_media"])
        media_modalities = {m["modality"] for m in block["media_columns"]}
        self.assertEqual(media_modalities, {"image", "audio", "video"})
        self.assertTrue(any(p["media"] == "image" for p in block["pairing"]))
        self.assertTrue(any(p["media"] == "audio" for p in block["pairing"]))

    def test_footer_leaf_names_do_not_turn_metadata_into_media(self):
        features = {}
        leaves = [
            {"name": "image_hashes", "path": "image_hashes.list.item",
             "top_level": "image_hashes", "physical_type": "BYTE_ARRAY"},
            {"name": "bytes", "path": "image.bytes",
             "top_level": "image", "physical_type": "BYTE_ARRAY"},
        ]
        block = media.classify_parquet_features(features, leaves)
        by_name = {c["name"]: c for c in block["columns"]}
        self.assertEqual(by_name["image"]["modality"], "image")
        self.assertNotEqual(by_name["image_hashes"]["modality"], "image")

    def test_codec_sniffing(self):
        self.assertEqual(media.sniff_media_codec(PNG_BYTES), "png")
        self.assertEqual(media.sniff_media_codec(MP4_BYTES), "mp4")
        wav = streamer.make_synthetic_wav_pcm16(16000, 0.01, 440.0)
        self.assertEqual(media.sniff_media_codec(wav), "wav")

    def test_decode_preserves_row_pairing_and_order(self):
        cfg = catalog.StreamConfig(
            page_size=1, queue_depth=1, workers=1, max_retries=1, timeout_s=5.0,
            max_row_bytes=1 << 20, max_frame_bytes=1 << 22,
            max_buffer_bytes=1 << 23).validate()
        wav = streamer.make_synthetic_wav_pcm16(16000, 0.01, 440.0)
        row = {"row": {
            "image": {"bytes": base64.b64encode(PNG_BYTES).decode("ascii")},
            "caption": "a caption",
            "audio": {"bytes": base64.b64encode(wav).decode("ascii")},
            "transcript": "a transcript",
            "emotion": "happy",
            "video": base64.b64encode(MP4_BYTES).decode("ascii"),
        }}
        columns = [
            {"name": "image", "modality": "image"},
            {"name": "caption", "modality": "caption"},
            {"name": "audio", "modality": "audio"},
            {"name": "transcript", "modality": "transcript"},
            {"name": "emotion", "modality": "emotion"},
            {"name": "video", "modality": "video"},
        ]
        frames, code = streamer.decode_omni_row(row, cfg, columns)
        self.assertEqual(code, catalog.ERR_OK)
        self.assertEqual(
            [f[0] for f in frames],
            [streamer.MOD_IMAGE, streamer.MOD_TEXT, streamer.MOD_RAW_AUDIO,
             streamer.MOD_TEXT, streamer.MOD_TEXT, streamer.MOD_VIDEO])
        self.assertEqual(media.sniff_media_codec(frames[0][1]), "png")
        self.assertEqual(media.sniff_media_codec(frames[2][1]), "wav")
        self.assertEqual(media.sniff_media_codec(frames[5][1]), "mp4")

    def test_atlas_carries_per_column_modalities(self):
        atlas_path = REPO_ROOT / "data" / "atlas" / "atlas.json"
        self.assertTrue(atlas_path.is_file(), "data/atlas/atlas.json must exist")
        atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
        seen = {}
        for domain, stages in atlas["domains"].items():
            for stage, modalities in stages.items():
                for modality, entries in modalities.items():
                    for entry in entries:
                        if entry.get("has_media"):
                            seen.setdefault(domain, []).append(entry["dataset"])
                        self.assertIn("columns", entry)
        for domain in ("audio_speech", "vision_rgb", "video_omni"):
            self.assertTrue(seen.get(domain), f"{domain} has no media columns")
        entries = streamer.load_atlas_media_entries(
            str(atlas_path), ["audio_speech", "vision_rgb", "video_omni"])
        self.assertTrue(entries)


def _http_json(url: str, timeout: int = 30):
    request = urllib.request.Request(url, headers={"User-Agent": "WuBu-Atlas-Test/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8", errors="replace"))


class LiveMultimodalParquetTest(unittest.TestCase):
    def test_real_public_parquet_streams_media_bytes(self):
        cfg = catalog.StreamConfig(
            page_size=1, queue_depth=1, workers=1, max_retries=1, timeout_s=30.0,
            max_row_bytes=8 << 20, max_frame_bytes=32 << 20,
            max_buffer_bytes=32 << 20, max_rows=8, max_row_chars=1 << 20).validate()
        for spec in LIVE_MEDIA:
            with self.subTest(dataset=spec["dataset"], modality=spec["modality"]):
                dataset = spec["dataset"]
                config = spec["config"]
                split = spec["split"]
                rows_url = (
                    "https://datasets-server.huggingface.co/rows?"
                    + urllib.parse.urlencode({
                        "dataset": dataset, "config": config, "split": split,
                        "offset": 0, "length": 1}))
                try:
                    payload = _http_json(rows_url)
                except Exception as exc:
                    self.skipTest(f"HF datasets-server unreachable: {exc}")
                features = payload.get("features")
                parquet_url = (
                    "https://datasets-server.huggingface.co/parquet?"
                    + urllib.parse.urlencode({"dataset": dataset}))
                leaf_columns = []
                try:
                    parquet_payload = _http_json(parquet_url)
                    files = [f for f in (parquet_payload.get("parquet_files") or [])
                             if isinstance(f, dict) and f.get("url")
                             and f.get("config") == config and f.get("split") == split]
                    if files:
                        footer = media.read_parquet_footer_schema(files[0]["url"])
                        leaf_columns = footer.get("leaf_columns") or []
                except Exception:
                    leaf_columns = []
                block = media.classify_parquet_features(features, leaf_columns)
                columns = block["columns"]
                self.assertTrue(
                    any(c.get("modality") == spec["modality"] for c in columns),
                    f"schema did not classify {spec['modality']} in {dataset}")
                out = io.BytesIO()
                emitted = streamer.stream_hf_rows(
                    dataset, config, split, 1, out, cfg=cfg,
                    source_revision="live", source_license="live",
                    column_columns=columns)
                self.assertEqual(emitted, 1, f"no row admitted from {dataset}")
                frames = streamer.parse_frames(out.getvalue())
                media_frames = [
                    f for f in frames if f["modality"] == spec["frame"]]
                self.assertTrue(
                    media_frames,
                    f"no {spec['modality']} frame for {dataset}: "
                    f"{[f['modality'] for f in frames]}")
                codecs = [media.sniff_media_codec(f["payload"]) for f in media_frames]
                self.assertTrue(
                    any(c in spec["codecs"] for c in codecs),
                    f"unexpected {spec['modality']} codec(s): {codecs}")
                timestamps = {f["timestamp_ms"] for f in frames}
                self.assertEqual(len(timestamps), 1, "row frames must share one timestamp")
                if spec["paired_modality"] in ("caption", "transcript"):
                    self.assertTrue(
                        any(f["modality"] == streamer.MOD_TEXT for f in frames),
                        f"{dataset} media row lost its paired text")


if __name__ == "__main__":
    unittest.main()
