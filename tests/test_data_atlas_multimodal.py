#!/usr/bin/env python3
"""Data atlas per-column modality classification and live multimodal streaming."""
from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.request
import urllib.parse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_data_atlas as atlas_build  # noqa: E402
import hf_omni_catalog as catalog  # noqa: E402
import parquet_media as media  # noqa: E402
import stream_omni_parquet as streamer  # noqa: E402

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24
MP4_BYTES = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64


def _compact_varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _compact_i32(value: int) -> bytes:
    return _compact_varint((value << 1) ^ (value >> 63))


def _schema_element(name: str, num_children=None, physical_type=None) -> bytes:
    """Encode one compact-Thrift Parquet SchemaElement."""
    body = bytearray()
    last = 0
    if physical_type is not None:
        body.append(((1 - last) << 4) | 5)
        body += _compact_i32(physical_type)
        last = 1
    encoded = name.encode("utf-8")
    body.append(((4 - last) << 4) | 8)
    body += _compact_varint(len(encoded))
    body += encoded
    last = 4
    if num_children is not None:
        body.append(((5 - last) << 4) | 5)
        body += _compact_i32(num_children)
    body.append(0)
    return bytes(body)


def _footer_with_schema(elements: list) -> bytes:
    """Encode a compact-Thrift FileMetaData carrying only field 2 (schema)."""
    payload = bytearray()
    payload.append((2 << 4) | 9)
    if len(elements) < 15:
        payload.append((len(elements) << 4) | 12)
    else:
        payload.append((15 << 4) | 12)
        payload += _compact_varint(len(elements))
    for element in elements:
        payload += element
    payload.append(0)
    return bytes(payload)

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
        total = 0
        for domain, stages in atlas["domains"].items():
            for stage, modalities in stages.items():
                for modality, entries in modalities.items():
                    for entry in entries:
                        total += 1
                        self.assertIn("columns", entry)
                        self.assertTrue(
                            entry["columns"],
                            f"{domain}/{entry.get('dataset')} has an empty schema block")
                        for column in entry["columns"]:
                            self.assertTrue(column.get("name"))
                            self.assertTrue(column.get("modality"))
                        self.assertTrue(
                            entry.get("modalities"),
                            f"{domain}/{entry.get('dataset')} has no modalities")
                        if entry.get("has_media"):
                            seen.setdefault(domain, []).append(entry["dataset"])
                            self.assertTrue(entry.get("media_columns"))
        self.assertEqual(total, 129)
        for domain in ("audio_speech", "vision_rgb", "video_omni"):
            self.assertTrue(seen.get(domain), f"{domain} has no media columns")
        entries = streamer.load_atlas_media_entries(
            str(atlas_path), ["audio_speech", "vision_rgb", "video_omni"])
        self.assertTrue(entries)


class AtlasStreamingPathTest(unittest.TestCase):
    def _atlas(self, columns):
        return {"domains": {"vision_rgb": {"stage6_omni_align": {"image": [{
            "dataset": "unit/fixture", "config": "default", "split": "train",
            "role": "train", "license": "unknown", "columns": columns,
        }]}}}}

    def _row_page(self):
        row = {"row": {
            "image": {"bytes": base64.b64encode(PNG_BYTES).decode("ascii")},
            "label": 4,
        }}
        body = json.dumps({"rows": [row]}).encode("utf-8")
        return (lambda *_args: (body, [row]))

    def test_stream_atlas_media_emits_frames_from_atlas_columns(self):
        columns = [
            {"name": "image", "modality": "image"},
            {"name": "label", "modality": "label"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "atlas.json"
            path.write_text(json.dumps(self._atlas(columns)), encoding="utf-8")
            original = streamer._fetch_page
            streamer._fetch_page = self._row_page()
            try:
                out = io.BytesIO()
                report = streamer.stream_atlas_media(
                    str(path), ["vision_rgb"], 1, out,
                    limit_per_dataset=1)
            finally:
                streamer._fetch_page = original
        self.assertEqual(report["rows"], 1)
        self.assertEqual(report["media_datasets"], 1)
        frames = streamer.parse_frames(out.getvalue())
        self.assertEqual([f["modality"] for f in frames],
                         [streamer.MOD_IMAGE, streamer.MOD_TEXT])
        self.assertEqual(frames[1]["payload"], b"label: 4")

    def test_atlas_cli_path_streams_media(self):
        columns = [
            {"name": "image", "modality": "image"},
            {"name": "label", "modality": "label"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "atlas.json"
            path.write_text(json.dumps(self._atlas(columns)), encoding="utf-8")
            original_fetch = streamer._fetch_page
            original_stdout = sys.stdout
            streamer._fetch_page = self._row_page()
            captured = type("Captured", (), {})()
            captured.buffer = io.BytesIO()
            try:
                sys.stdout = captured
                rc = streamer.main([
                    "--atlas", str(path), "--atlas-domains", "vision_rgb",
                    "--limit", "1", "--atlas-limit-per-dataset", "1",
                    "--workers", "1", "--page-size", "1"])
            finally:
                streamer._fetch_page = original_fetch
                sys.stdout = original_stdout
        self.assertEqual(rc, 0)
        frames = streamer.parse_frames(captured.buffer.getvalue())
        self.assertEqual(frames[0]["modality"], streamer.MOD_IMAGE)
        self.assertEqual(frames[1]["payload"], b"label: 4")


class FooterSchemaTest(unittest.TestCase):
    def test_nested_group_does_not_leak_path_into_following_siblings(self):
        metadata = _footer_with_schema([
            _schema_element("schema", num_children=2),
            _schema_element("meta", num_children=2),
            _schema_element("nested", num_children=1),
            _schema_element("leaf_a", physical_type=6),
            _schema_element("leaf_s", physical_type=6),
            _schema_element("top_leaf", physical_type=6),
        ])
        leaves = media.parse_footer_schema(metadata)
        got = [(leaf["name"], leaf["path"], leaf["top_level"]) for leaf in leaves]
        self.assertEqual(got, [
            ("leaf_a", "meta.nested.leaf_a", "meta"),
            ("leaf_s", "meta.leaf_s", "meta"),
            ("top_leaf", "top_leaf", "top_leaf"),
        ])

    def test_group_of_groups_pops_before_top_level_sibling(self):
        metadata = _footer_with_schema([
            _schema_element("schema", num_children=2),
            _schema_element("outer", num_children=1),
            _schema_element("inner", num_children=1),
            _schema_element("leaf", physical_type=6),
            _schema_element("sibling", physical_type=6),
        ])
        leaves = media.parse_footer_schema(metadata)
        self.assertEqual([leaf["path"] for leaf in leaves],
                         ["outer.inner.leaf", "sibling"])
        self.assertEqual([leaf["top_level"] for leaf in leaves],
                         ["outer", "sibling"])


class MediaSeedLicenceTest(unittest.TestCase):
    def test_media_seeds_do_not_claim_unverified_licence(self):
        for seed in atlas_build.VERIFIED_MEDIA_SEEDS:
            self.assertFalse(
                seed.get("license"),
                f"{seed.get('dataset')} hardcodes an unverified licence")
        by_domain = {}
        atlas_build.add_verified_media_seeds(by_domain)
        self.assertTrue(by_domain)
        for domain, entries in by_domain.items():
            for entry in entries:
                self.assertTrue(entry.get("media_seed"))
                self.assertFalse(entry.get("license_verified"))
                self.assertEqual(entry.get("license"), "unknown",
                                 f"{domain} media seed claims a licence")


class ScalarPairingTest(unittest.TestCase):
    def _cfg(self):
        return catalog.StreamConfig(
            page_size=1, queue_depth=1, workers=1, max_retries=1, timeout_s=5.0,
            max_row_bytes=1 << 20, max_frame_bytes=1 << 22,
            max_buffer_bytes=1 << 23).validate()

    def _decode(self, row, columns):
        frames, code = streamer.decode_omni_row({"row": row}, self._cfg(), columns)
        self.assertEqual(code, catalog.ERR_OK)
        return frames

    def test_label_and_timestamp_emit_for_strings_and_numbers(self):
        columns = [
            {"name": "image", "modality": "image", "role": "media"},
            {"name": "label", "modality": "label", "role": "target"},
            {"name": "time_start", "modality": "timestamp", "role": "meta"},
            {"name": "is_cc", "modality": "label", "role": "target"},
        ]
        row = {
            "image": {"bytes": base64.b64encode(PNG_BYTES).decode("ascii")},
            "label": 7,
            "time_start": 12.5,
            "is_cc": "yes",
        }
        frames = self._decode(row, columns)
        self.assertEqual([f[0] for f in frames],
                         [streamer.MOD_IMAGE, streamer.MOD_TEXT,
                          streamer.MOD_TEXT, streamer.MOD_TEXT])
        self.assertEqual([f[1].decode("utf-8") for f in frames[1:]],
                         ["target: 7", "meta: 12.5", "target: yes"])

    def test_label_and_timestamp_emit_when_present_only_as_numbers(self):
        columns = [
            {"name": "label", "modality": "label", "role": "target"},
            {"name": "timestamp", "modality": "timestamp", "role": "meta"},
        ]
        frames = self._decode({"label": 3, "timestamp": 16000}, columns)
        self.assertEqual([f[1].decode("utf-8") for f in frames],
                         ["target: 3", "meta: 16000"])

    def test_columns_summary_reports_label_timestamp_pairing(self):
        columns = [
            {"name": "video", "modality": "video"},
            {"name": "label", "modality": "label"},
            {"name": "time_start", "modality": "timestamp"},
        ]
        summary = media.columns_summary(columns)
        paired = {p["media"]: p["paired_with"] for p in summary["pairing"]}
        self.assertEqual(paired["video"], ["label", "timestamp"])

    def test_columns_summary_keeps_existing_media_pairing(self):
        columns = [
            {"name": "audio", "modality": "audio"},
            {"name": "transcript", "modality": "transcript"},
            {"name": "emotion", "modality": "emotion"},
            {"name": "label", "modality": "label"},
            {"name": "timestamp", "modality": "timestamp"},
        ]
        summary = media.columns_summary(columns)
        paired = {p["media"]: p["paired_with"] for p in summary["pairing"]}
        self.assertEqual(paired["audio"],
                         ["transcript", "emotion", "label", "timestamp"])


def _http_json(url: str, timeout: int = 30):
    request = urllib.request.Request(url, headers={"User-Agent": "WuBu-Atlas-Test/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8", errors="replace"))


def _offline_requested() -> bool:
    return os.environ.get("WUBU_ATLAS_OFFLINE", "").strip().lower() not in (
        "", "0", "false", "no")


class LiveMultimodalParquetTest(unittest.TestCase):
    """Live datasets-server checks.  Opt out explicitly with WUBU_ATLAS_OFFLINE=1."""

    def setUp(self):
        if _offline_requested():
            self.skipTest("WUBU_ATLAS_OFFLINE set: live HF tests skipped")

    def _live_cfg(self):
        return catalog.StreamConfig(
            page_size=1, queue_depth=1, workers=1, max_retries=1, timeout_s=30.0,
            max_row_bytes=8 << 20, max_frame_bytes=32 << 20,
            max_buffer_bytes=32 << 20, max_rows=8, max_row_chars=1 << 20).validate()

    def _classify_live(self, spec):
        dataset = spec["dataset"]
        config = spec["config"]
        split = spec["split"]
        rows_url = (
            "https://datasets-server.huggingface.co/rows?"
            + urllib.parse.urlencode({
                "dataset": dataset, "config": config, "split": split,
                "offset": 0, "length": 1}))
        payload = _http_json(rows_url)
        features = payload.get("features")
        self.assertTrue(features, f"{dataset} /rows returned no features")
        parquet_url = (
            "https://datasets-server.huggingface.co/parquet?"
            + urllib.parse.urlencode({"dataset": dataset}))
        parquet_payload = _http_json(parquet_url)
        files = [f for f in (parquet_payload.get("parquet_files") or [])
                 if isinstance(f, dict) and f.get("url")
                 and f.get("config") == config and f.get("split") == split]
        self.assertTrue(files, f"{dataset} has no parquet file for {config}/{split}")
        footer = media.read_parquet_footer_schema(files[0]["url"])
        leaf_columns = footer.get("leaf_columns") or []
        self.assertTrue(leaf_columns,
                        f"{dataset} parquet footer returned no schema leaves")
        block = media.classify_parquet_features(features, leaf_columns)
        columns = block["columns"]
        self.assertTrue(columns, f"{dataset} produced an empty schema block")
        for column in columns:
            self.assertTrue(column.get("name"))
            self.assertTrue(column.get("modality"))
        return columns

    def test_real_public_parquet_streams_media_bytes(self):
        cfg = self._live_cfg()
        for spec in LIVE_MEDIA:
            with self.subTest(dataset=spec["dataset"], modality=spec["modality"]):
                dataset = spec["dataset"]
                columns = self._classify_live(spec)
                self.assertTrue(
                    any(c.get("modality") == spec["modality"] for c in columns),
                    f"schema did not classify {spec['modality']} in {dataset}")
                out = io.BytesIO()
                emitted = streamer.stream_hf_rows(
                    dataset, spec["config"], spec["split"], 1, out, cfg=cfg,
                    source_revision="live", source_license="live",
                    columns=columns,
                    media_resolver=streamer.MediaResolver(cfg))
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

    def test_atlas_media_path_streams_live_media_seeds(self):
        atlas = json.loads(
            (REPO_ROOT / "data" / "atlas" / "atlas.json").read_text(encoding="utf-8"))
        slim = {"domains": {}}
        found = set()
        for domain, stages in atlas["domains"].items():
            if domain not in ("audio_speech", "vision_rgb"):
                continue
            for stage, modalities in stages.items():
                for modality, entries in modalities.items():
                    for entry in entries:
                        if entry.get("media_seed"):
                            found.add(domain)
                            slim["domains"].setdefault(domain, {}).setdefault(
                                stage, {}).setdefault(modality, []).append(entry)
        self.assertEqual(found, {"audio_speech", "vision_rgb"})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "atlas.json"
            path.write_text(json.dumps(slim), encoding="utf-8")
            out = io.BytesIO()
            report = streamer.stream_atlas_media(
                str(path), ["audio_speech", "vision_rgb"], 2, out,
                cfg=self._live_cfg(), limit_per_dataset=1)
        self.assertEqual(report["rows"], 2, report)
        self.assertEqual(report["media_datasets"], 2, report)
        frames = streamer.parse_frames(out.getvalue())
        self.assertTrue(any(f["modality"] == streamer.MOD_IMAGE for f in frames))
        self.assertTrue(any(f["modality"] == streamer.MOD_RAW_AUDIO for f in frames))


if __name__ == "__main__":
    unittest.main()
