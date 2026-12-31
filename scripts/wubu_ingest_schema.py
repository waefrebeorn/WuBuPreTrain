#!/usr/bin/env python3
"""Schema-aware column classification for WuBu's unified ingest layer (G6).

A Parquet row is not "text with a few extra keys": Hugging Face Parquet rows
carry inline media.  The datasets Image feature is a struct{bytes, path},
Audio is struct{bytes, path} (sometimes sampling_rate/array), video is binary
or a path column, and chat rows nest lists of these interleaved with text.

This module reads the schema from two sources:

  1. datasets-server ``/info`` features (semantic types: Image, Audio, Video,
     Sequence, ClassLabel, Value(dtype), Struct, Translation, Json).
  2. The Parquet footer schema, decoded with a pure-stdlib Thrift compact
     protocol reader from an HTTP Range read (physical types, nesting,
     repetition, logical types).

Every top-level column is classified into ``modality``, ``role`` and
``codec`` so the streaming layer can route text, image, audio, video, label,
transcript, caption, bbox and timestamp columns in place while keeping
row-level pairing and interleaved document order.

No third-party dependencies: stdlib only.
"""
from __future__ import annotations

import dataclasses
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DS_SERVER = "https://datasets-server.huggingface.co"
USER_AGENT = "WuBuIngestSchema/1.0 (+https://github.com/WuBuPreTrain)"

# ---------------------------------------------------------------------------
# Media codecs
# ---------------------------------------------------------------------------
CODEC_IMAGE = ("png", "jpeg", "webp", "gif", "bmp", "tiff")
CODEC_AUDIO = ("wav", "flac", "mp3", "ogg", "opus")
CODEC_VIDEO = ("mp4", "webm", "mkv", "avi", "mov")
CODEC_TEXT = ("utf-8", "jsonl", "html", "markdown", "pdf", "latex")

_EXT_CODEC = {
    ".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".webp": "webp",
    ".gif": "gif", ".bmp": "bmp", ".tif": "tiff", ".tiff": "tiff",
    ".wav": "wav", ".flac": "flac", ".mp3": "mp3", ".ogg": "ogg",
    ".opus": "opus",
    ".mp4": "mp4", ".m4v": "mp4", ".webm": "webm", ".mkv": "mkv",
    ".avi": "avi", ".mov": "mov",
    ".jsonl": "jsonl", ".ndjson": "jsonl", ".json": "utf-8",
    ".html": "html", ".htm": "html", ".md": "markdown",
    ".pdf": "pdf", ".tex": "latex", ".txt": "utf-8",
}


def sniff_codec(data: bytes) -> str:
    """Sniff a media/text codec from leading bytes (mirrors C wubu_omni)."""
    if not data:
        return "empty"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if data.startswith(b"BM"):
        return "bmp"
    if data.startswith((b"II*\x00", b"MM\x00*")):
        return "tiff"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav"
    if data.startswith(b"fLaC"):
        return "flac"
    if data.startswith(b"OggS"):
        return "opus" if b"OpusHead" in data[:64] else "ogg"
    if len(data) >= 8 and data[4:8] == b"ftyp":
        return "mp4"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "webm" if b"webm" in data[:64] else "mkv"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"AVI ":
        return "avi"
    if data.startswith(b"ID3"):
        return "mp3"
    if len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0:
        return "mp3"
    if data.startswith(b"%PDF-"):
        return "pdf"
    if data.startswith(b"\x1f\x8b"):
        return "gzip"
    if data.startswith(b"\x28\xb5\x2f\xfd"):
        return "zstd"
    head = data[:512].lstrip().lower()
    if head.startswith((b"<!doctype html", b"<html")):
        return "html"
    if head.startswith(b"{\\"):
        return "jsonl"
    return "utf-8"


def codec_from_path(path: str) -> str:
    if not isinstance(path, str) or not path:
        return "unknown"
    lowered = path.split("?", 1)[0].lower()
    for ext, codec in _EXT_CODEC.items():
        if lowered.endswith(ext):
            return codec
    return "unknown"


def modality_from_codec(codec: str) -> str:
    if codec in CODEC_IMAGE:
        return "image"
    if codec in CODEC_AUDIO:
        return "audio"
    if codec in CODEC_VIDEO:
        return "video"
    if codec in CODEC_TEXT:
        return "text"
    return "unknown"


# ---------------------------------------------------------------------------
# Role heuristics (column name)
# ---------------------------------------------------------------------------
_ROLE_KEYWORDS = (
    ("caption", ("caption", "alt_text", "alttext", "description", "title")),
    ("transcript", ("transcript", "transcription", "sentence", "utterance",
                    "normalized_text", "translation")),
    ("emotion", ("emotion", "sentiment", "valence", "arousal", "mood")),
    ("bbox", ("bbox", "boxes", "bounding_box", "bboxes", "polygon",
              "segmentation", "mask")),
    ("timestamp", ("timestamp", "timestamps", "duration", "start_s", "end_s",
                   "start_time", "end_time", "offset")),
    ("label", ("label", "labels", "class", "category", "target", "score",
               "rating", "answer", "question")),
    ("id", ("id", "uuid", "key", "url", "uri", "license", "source", "file",
            "path", "filename")),
)


def role_for_name(name: str, siblings: set[str] | None = None) -> str:
    low = (name or "").lower()
    for role, keys in _ROLE_KEYWORDS:
        if any(key == low or key in low for key in keys):
            if role == "label" and low in ("answer", "question"):
                return "text"
            return role
    if siblings:
        if any("audio" in s for s in siblings) and "text" in low:
            return "transcript"
        if any(("image" in s or "video" in s) for s in siblings) and "text" in low:
            return "caption"
    return "text"


# ---------------------------------------------------------------------------
# datasets-server /info features -> column specs
# ---------------------------------------------------------------------------
def _dtype_name(dtype) -> str:
    if isinstance(dtype, str):
        return dtype
    if isinstance(dtype, dict):
        return str(dtype.get("dtype", "string"))
    return str(dtype)


def classify_feature(name: str, feature, siblings: set[str] | None = None,
                     depth: int = 0) -> dict:
    """Classify one HF datasets feature into a column spec."""
    if not isinstance(feature, dict):
        return _spec(name, "text", role_for_name(name, siblings), "utf-8",
                     feature_type=str(type(feature).__name__))
    ftype = feature.get("_type", "Struct" if "_type" not in feature else None)
    if ftype == "Value":
        dtype = _dtype_name(feature.get("dtype", "string"))
        if dtype.startswith(("string", "large_string")):
            return _spec(name, "text", role_for_name(name, siblings), "utf-8",
                         feature_type="Value", dtype=dtype)
        if dtype == "bool":
            return _spec(name, "label", "label", "bool", feature_type="Value",
                         dtype=dtype)
        if dtype.startswith(("float", "double", "int", "uint")):
            role = role_for_name(name, siblings)
            if role in ("label", "emotion", "timestamp"):
                return _spec(name, "label" if role != "timestamp" else "timestamps",
                             role, dtype, feature_type="Value", dtype=dtype)
            return _spec(name, "tensor", role, dtype, feature_type="Value",
                         dtype=dtype)
        return _spec(name, "text", role_for_name(name, siblings), "utf-8",
                     feature_type="Value", dtype=dtype)
    if ftype == "Image":
        return _spec(name, "image", "image", "auto", feature_type="Image")
    if ftype == "Audio":
        return _spec(name, "audio", "audio", "auto",
                     feature_type="Audio",
                     sampling_rate=feature.get("sampling_rate"))
    if ftype == "Video":
        return _spec(name, "video", "video", "auto", feature_type="Video")
    if ftype == "ClassLabel":
        role = role_for_name(name, siblings)
        if role not in ("emotion", "label"):
            role = "label"
        return _spec(name, "label", role, "int",
                     feature_type="ClassLabel",
                     num_classes=len(feature.get("names") or []))
    if ftype == "Sequence":
        inner = feature.get("feature")
        if isinstance(inner, dict):
            elem = classify_feature(name, inner, siblings, depth + 1)
            elem["is_list"] = True
            elem["feature_type"] = f"Sequence[{elem.get('feature_type', '')}]"
            return elem
        return _spec(name, "text", role_for_name(name, siblings), "utf-8",
                     feature_type="Sequence", is_list=True)
    if ftype in ("Translation", "TranslationVariableLanguages"):
        return _spec(name, "text", "translation", "utf-8", feature_type=ftype)
    if ftype == "Json":
        return _spec(name, "text", "text", "jsonl", feature_type="Json")
    if ftype in ("Array2D", "Array3D", "Array4D", "Array5D"):
        return _spec(name, "tensor", "tensor", ftype.lower(), feature_type=ftype)
    if ftype in ("Struct", "LargeList", "List") or "_type" not in feature:
        fields = feature.get("fields") if isinstance(feature.get("fields"), dict) else None
        if fields is None and "_type" not in feature:
            fields = {k: v for k, v in feature.items() if isinstance(v, dict)}
        if fields:
            child_specs = [classify_feature(f"{name}.{k}", v, siblings, depth + 1)
                           for k, v in fields.items()]
            modality = _first_modality(child_specs)
            codec = _first_codec(child_specs)
            return _spec(name, modality,
                         role_for_name(name, siblings), codec,
                         feature_type="Struct", nested=True,
                         children=[c["name"] for c in child_specs])
    if ftype:
        return _spec(name, "unknown", "unknown", "unknown", feature_type=str(ftype))
    return _spec(name, "unknown", "unknown", "unknown", feature_type="?")


def _spec(name: str, modality: str, role: str, codec: str, **extra) -> dict:
    spec = {
        "name": name,
        "modality": modality,
        "role": role,
        "codec": codec,
        "feature_type": extra.pop("feature_type", ""),
        "nested": bool(extra.pop("nested", False)),
        "is_list": bool(extra.pop("is_list", False)),
    }
    for key, value in extra.items():
        if value is not None:
            spec[key] = value
    return spec


def _first_modality(specs: list[dict]) -> str:
    for spec in specs:
        if spec["modality"] not in ("unknown", "label", "tensor"):
            return spec["modality"]
    return specs[0]["modality"] if specs else "unknown"


def _first_codec(specs: list[dict]) -> str:
    for spec in specs:
        if spec["modality"] in ("image", "audio", "video") and spec["codec"] != "auto":
            return spec["codec"]
    return specs[0]["codec"] if specs else "unknown"


def classify_features(features: dict) -> list[dict]:
    """Classify every top-level column from datasets-server /info features."""
    if not isinstance(features, dict):
        return []
    siblings = {str(k) for k in features}
    columns = []
    for name, feature in features.items():
        spec = classify_feature(str(name), feature, siblings)
        columns.append(spec)
    return columns


def _refine_roles(columns: list[dict]) -> list[dict]:
    """Promote generic text columns to transcript/caption when media is paired."""
    has_audio = any(c["modality"] == "audio" for c in columns)
    has_visual = any(c["modality"] in ("image", "video") for c in columns)
    for col in columns:
        if col["modality"] in ("image", "audio", "video") and col.get("role") in (
                "text", "unknown", "", None):
            col["role"] = col["modality"]
        if col["modality"] == "text" and col.get("role") == "text":
            low = col["name"].lower()
            if has_audio and ("text" in low or "sentence" in low):
                col["role"] = "transcript"
            elif has_visual and ("text" in low or "caption" in low):
                col["role"] = "caption"
    return columns


# ---------------------------------------------------------------------------
# Parquet footer -> column specs (pure-stdlib Thrift compact protocol)
# ---------------------------------------------------------------------------
_CT_STOP = 0
_CT_TRUE = 1
_CT_FALSE = 2
_CT_BYTE = 3
_CT_I16 = 4
_CT_I32 = 5
_CT_I64 = 6
_CT_DOUBLE = 7
_CT_BINARY = 8
_CT_LIST = 9
_CT_SET = 10
_CT_MAP = 11
_CT_STRUCT = 12

_PARQUET_PHYSICAL = {
    0: "BOOLEAN", 1: "INT32", 2: "INT64", 3: "INT96",
    4: "FLOAT", 5: "DOUBLE", 6: "BYTE_ARRAY", 7: "FIXED_LEN_BYTE_ARRAY",
}
# ConvertedType enum
_PARQUET_CONVERTED = {
    0: "UTF8", 1: "MAP", 2: "MAP_KEY_VALUE", 3: "LIST", 4: "ENUM",
    5: "DECIMAL", 6: "DATE", 7: "TIME_MILLIS", 8: "TIME_MICROS",
    9: "TIMESTAMP_MILLIS", 10: "TIMESTAMP_MICROS", 11: "UINT_8",
    12: "UINT_16", 13: "UINT_32", 14: "UINT_64", 15: "INT_8",
    16: "INT_16", 17: "INT_32", 18: "INT_64", 19: "JSON", 20: "BSON",
    21: "INTERVAL",
}
# LogicalType union field ids
_PARQUET_LOGICAL = {
    1: "STRING", 2: "MAP", 3: "LIST", 4: "ENUM", 5: "DECIMAL", 6: "DATE",
    7: "TIME", 8: "TIMESTAMP", 9: "INTEGER", 10: "UNKNOWN", 11: "JSON",
    12: "BSON", 13: "UUID", 14: "FLOAT16",
}


class _CompactReader:
    """Minimal Thrift compact protocol reader (parquet FileMetaData only)."""

    def __init__(self, buf: bytes):
        self.buf = buf
        self.pos = 0

    def _byte(self) -> int:
        if self.pos >= len(self.buf):
            raise ValueError("truncated compact protocol stream")
        value = self.buf[self.pos]
        self.pos += 1
        return value

    def varint(self) -> int:
        shift = 0
        result = 0
        while True:
            byte = self._byte()
            result |= (byte & 0x7F) << shift
            if not (byte & 0x80):
                return result
            shift += 7
            if shift > 70:
                raise ValueError("varint overflow")

    def zigzag(self) -> int:
        value = self.varint()
        return (value >> 1) ^ -(value & 1)

    def binary(self) -> bytes:
        length = self.varint()
        if self.pos + length > len(self.buf):
            raise ValueError("truncated binary field")
        out = self.buf[self.pos:self.pos + length]
        self.pos += length
        return out

    def skip(self, ctype: int) -> None:
        if ctype in (_CT_TRUE, _CT_FALSE):
            return
        if ctype == _CT_BYTE:
            self._byte()
            return
        if ctype in (_CT_I16, _CT_I32, _CT_I64):
            self.varint()
            return
        if ctype == _CT_DOUBLE:
            self.pos += 8
            return
        if ctype == _CT_BINARY:
            self.binary()
            return
        if ctype in (_CT_LIST, _CT_SET):
            header = self._byte()
            size = (header >> 4) & 0x0F
            etype = header & 0x0F
            if size == 15:
                size = self.varint()
            for _ in range(size):
                self.skip(etype if etype not in (_CT_TRUE, _CT_FALSE) else _CT_BYTE)
            return
        if ctype == _CT_MAP:
            size = self.varint()
            if size == 0:
                return
            kv = self._byte()
            ktype = (kv >> 4) & 0x0F
            vtype = kv & 0x0F
            for _ in range(size):
                self.skip(ktype if ktype not in (_CT_TRUE, _CT_FALSE) else _CT_BYTE)
                self.skip(vtype if vtype not in (_CT_TRUE, _CT_FALSE) else _CT_BYTE)
            return
        if ctype == _CT_STRUCT:
            self.read_struct(collect=None)
            return
        raise ValueError(f"unknown compact type {ctype}")

    def read_struct(self, collect: set[int] | None) -> dict:
        """Read a struct, materialising only the requested field ids."""
        out: dict = {}
        last_id = 0
        while True:
            header = self._byte()
            if header == _CT_STOP:
                return out
            ctype = header & 0x0F
            delta = (header >> 4) & 0x0F
            if delta == 0:
                field_id = self.zigzag()
            else:
                field_id = last_id + delta
            last_id = field_id
            if collect is None:
                self.skip(ctype)
                continue
            if field_id not in collect:
                self.skip(ctype)
                continue
            out[field_id] = self._read_value(ctype, collect_hint=field_id)
        return out

    def _read_value(self, ctype: int, collect_hint: int = 0):
        if ctype in (_CT_TRUE, _CT_FALSE):
            return ctype == _CT_TRUE
        if ctype == _CT_BYTE:
            value = self._byte()
            return value - 256 if value > 127 else value
        if ctype in (_CT_I16, _CT_I32, _CT_I64):
            return self.zigzag()
        if ctype == _CT_DOUBLE:
            value = struct.unpack_from("<d", self.buf, self.pos)[0]
            self.pos += 8
            return value
        if ctype == _CT_BINARY:
            return self.binary()
        if ctype in (_CT_LIST, _CT_SET):
            header = self._byte()
            size = (header >> 4) & 0x0F
            etype = header & 0x0F
            if size == 15:
                size = self.varint()
            values = []
            for _ in range(size):
                if etype == _CT_STRUCT:
                    values.append(self._read_schema_element())
                else:
                    values.append(self._read_value(etype, collect_hint))
            return values
        if ctype == _CT_STRUCT:
            return self.read_struct(collect=collect_hint_fields(collect_hint))
        if ctype == _CT_MAP:
            size = self.varint()
            result = {}
            if size == 0:
                return result
            kv = self._byte()
            ktype = (kv >> 4) & 0x0F
            vtype = kv & 0x0F
            for _ in range(size):
                key = self._read_value(ktype, collect_hint)
                value = self._read_value(vtype, collect_hint)
                result[key] = value
            return result
        raise ValueError(f"unknown compact type {ctype}")

    def _read_schema_element(self) -> dict:
        """Read one parquet SchemaElement (field ids 1..10)."""
        out: dict = {}
        last_id = 0
        while True:
            header = self._byte()
            if header == _CT_STOP:
                return out
            ctype = header & 0x0F
            delta = (header >> 4) & 0x0F
            if delta == 0:
                field_id = self.zigzag()
            else:
                field_id = last_id + delta
            last_id = field_id
            if field_id in (1, 2, 3, 5, 6, 10):
                out[field_id] = self._read_value(ctype)
            elif field_id == 4:
                out[4] = self._read_value(ctype).decode("utf-8", "replace")
            else:
                self.skip(ctype)


def collect_hint_fields(field_id: int) -> set[int]:
    """Struct fields to materialise for the struct under a given parent field."""
    # FileMetaData field 2 is schema (list) handled by _read_schema_element;
    # logicalType (10) is a union where we only need to know which field was set.
    if field_id == 10:
        return set(range(1, 15))
    return set()


def parse_parquet_footer(footer: bytes) -> dict:
    """Decode schema elements from a Parquet FileMetaData footer.

    Returns {"version", "num_rows", "schema": [SchemaElement dicts]}.
    """
    if not footer:
        return {"version": 0, "num_rows": 0, "schema": []}
    if not footer.endswith(b"PAR1"):
        # Footer bytes may be exactly the footer (without trailing magic).
        pass
    reader = _CompactReader(footer)
    # FileMetaData: 1=version, 2=schema(list<SchemaElement>), 3=num_rows
    out = {"version": 0, "num_rows": 0, "schema": []}
    last_id = 0
    while True:
        try:
            header = reader._byte()
        except ValueError:
            break
        if header == _CT_STOP:
            break
        ctype = header & 0x0F
        delta = (header >> 4) & 0x0F
        if delta == 0:
            field_id = reader.zigzag()
        else:
            field_id = last_id + delta
        last_id = field_id
        if field_id == 1:
            out["version"] = reader._read_value(ctype)
        elif field_id == 2:
            header2 = reader._byte()
            size = (header2 >> 4) & 0x0F
            if size == 15:
                size = reader.varint()
            elements = []
            for _ in range(size):
                elements.append(reader._read_schema_element())
            out["schema"] = elements
        elif field_id == 3:
            out["num_rows"] = reader._read_value(ctype)
        elif field_id == 4:
            # Row groups: not needed; stop once schema + num_rows are decoded.
            break
        else:
            reader.skip(ctype)
    return out


def _schema_element_spec(element: dict, path: list[str],
                         repetition: str) -> dict:
    physical = _PARQUET_PHYSICAL.get(element.get(1, -1), "UNKNOWN")
    converted = _PARQUET_CONVERTED.get(element.get(6)) if 6 in element else None
    logical_field = None
    logical = element.get(10)
    if isinstance(logical, dict) and logical:
        logical_field = _PARQUET_LOGICAL.get(next(iter(logical)), None)
        if isinstance(logical.get(10), dict) and logical_field is None:
            logical_field = "UNKNOWN"
    return {
        "path": path,
        "physical": physical,
        "converted": converted,
        "logical": logical_field,
        "repetition": repetition,
    }


def parquet_footer_columns(footer: bytes) -> dict:
    """Return per-top-level-column footer structure from footer bytes.

    {"columns": [{"name", "nested", "leaves": [...], "has_bytes", "has_path"}],
     "num_rows": int}
    """
    meta = parse_parquet_footer(footer)
    elements = meta.get("schema") or []
    if not elements:
        return {"columns": [], "num_rows": meta.get("num_rows", 0)}
    leaves: list[dict] = []

    def walk(index: int, path: list[str], repetition: str) -> int:
        element = elements[index]
        name = str(element.get(4, ""))
        rep_code = element.get(3, 0)
        rep = {0: "REQUIRED", 1: "OPTIONAL", 2: "REPEATED"}.get(rep_code, "OPTIONAL")
        if repetition != "REQUIRED":
            rep = repetition if repetition == "REPEATED" else rep
        num_children = int(element.get(5, 0))
        if num_children > 0:
            index += 1
            for _ in range(num_children):
                index = walk(index, path + [name], rep)
            return index
        leaves.append({"path": path + [name],
                       **_schema_element_spec(element, path + [name], rep)})
        return index + 1

    index = 1
    root_children = int(elements[0].get(5, 0))
    for _ in range(root_children):
        index = walk(index, [], "REQUIRED")

    by_top: dict[str, dict] = {}
    for leaf in leaves:
        top = leaf["path"][0] if leaf["path"] else ""
        entry = by_top.setdefault(top, {"name": top, "nested": False,
                                        "leaves": []})
        entry["leaves"].append(leaf)
        if len(leaf["path"]) > 1:
            entry["nested"] = True
    columns = []
    for top, entry in by_top.items():
        leaf_names = {leaf["path"][-1] for leaf in entry["leaves"]}
        entry["has_bytes"] = "bytes" in leaf_names
        entry["has_path"] = "path" in leaf_names
        entry["is_list"] = any(
            ("list" in leaf["path"]) or ("element" in leaf["path"])
            for leaf in entry["leaves"])
        leaf_types = sorted({leaf["physical"] for leaf in entry["leaves"]})
        leaf_logical = sorted({leaf["logical"] for leaf in entry["leaves"]
                               if leaf["logical"]})
        entry["physical_types"] = leaf_types
        entry["logical_types"] = leaf_logical
        entry["has_binary"] = "BYTE_ARRAY" in leaf_types or \
            "FIXED_LEN_BYTE_ARRAY" in leaf_types
        columns.append(entry)
    return {"columns": columns, "num_rows": meta.get("num_rows", 0)}


# ---------------------------------------------------------------------------
# Merge features + footer into one column plan
# ---------------------------------------------------------------------------
def _media_modality_from_name(name: str) -> str:
    low = (name or "").lower()
    if any(k in low for k in ("audio", "speech", "sound", "wav", "voice")):
        return "audio"
    if any(k in low for k in ("video", "clip", "movie", "frame")):
        return "video"
    if any(k in low for k in ("image", "img", "photo", "picture", "pixel",
                              "thumbnail")):
        return "image"
    return ""


def merge_columns(feature_columns: list[dict], footer_columns: list[dict]) -> list[dict]:
    """Merge semantic feature classification with Parquet footer structure."""
    footer_by_name = {c["name"]: c for c in footer_columns}
    merged: list[dict] = []
    seen = set()
    for spec in feature_columns:
        col = dict(spec)
        foot = footer_by_name.get(col["name"])
        if foot is not None:
            seen.add(col["name"])
            col["nested"] = col.get("nested") or foot["nested"]
            col["parquet_nested"] = foot["nested"]
            col["parquet_leaves"] = [leaf["path"] for leaf in foot["leaves"]]
            col["physical_types"] = foot.get("physical_types", [])
            col["logical_types"] = foot.get("logical_types", [])
            col["has_bytes_leaf"] = foot.get("has_bytes", False)
            col["has_path_leaf"] = foot.get("has_path", False)
            # A struct{bytes,path} (possibly list<struct{bytes,path}>) is a
            # media column even when /info reported it as a string list.
            media_struct = bool(foot.get("has_bytes") and foot.get("has_path"))
            if media_struct and col["modality"] in ("text", "unknown", "tensor"):
                col["modality"] = _media_modality_from_name(col["name"]) or "image"
                col["codec"] = "auto"
                col["role"] = role_for_name(col["name"])
            elif (col["modality"] == "text" and foot.get("has_binary")
                  and _media_modality_from_name(col["name"])):
                col["modality"] = _media_modality_from_name(col["name"])
                col["codec"] = "auto"
                col["role"] = role_for_name(col["name"])
            if foot.get("is_list"):
                col["is_list"] = True
        else:
            col["parquet_leaves"] = []
        merged.append(col)
    for foot in footer_columns:
        name = foot["name"]
        if name in seen:
            continue
        modality = None
        if foot.get("has_bytes") and foot.get("has_path"):
            modality = _media_modality_from_name(name) or "image"
        if modality is None:
            physicals = foot.get("physical_types", [])
            logicals = foot.get("logical_types", [])
            if "UTF8" in logicals or "STRING" in logicals:
                modality = "text"
            elif foot.get("has_binary") and _media_modality_from_name(name):
                modality = _media_modality_from_name(name)
            else:
                modality = "text"
        codec = "auto" if modality in ("image", "audio", "video") else "utf-8"
        merged.append(_spec(name, modality, role_for_name(name), codec,
                            feature_type="footer", nested=foot["nested"],
                            is_list=foot.get("is_list", False),
                            parquet_leaves=[leaf["path"] for leaf in foot["leaves"]],
                            has_bytes_leaf=foot.get("has_bytes", False),
                            has_path_leaf=foot.get("has_path", False)))
    return _refine_roles(merged)


def page_summary(columns: list[dict]) -> dict:
    """Summarise modalities and media codecs for catalog/atlas entries."""
    modalities = []
    codecs = []
    media = []
    for col in columns:
        mod = col.get("modality", "unknown")
        if mod not in modalities:
            modalities.append(mod)
        codec = col.get("codec", "unknown")
        if codec not in codecs:
            codecs.append(codec)
        if mod in ("image", "audio", "video"):
            media.append({"column": col["name"], "modality": mod,
                          "codec": codec, "role": col.get("role", "")})
    return {
        "columns": columns,
        "modalities": modalities,
        "codecs": codecs,
        "media_columns": media,
    }


# ---------------------------------------------------------------------------
# Network helpers (stdlib only; HF token read at runtime, never logged)
# ---------------------------------------------------------------------------
def _auth_headers() -> dict:
    headers = {"User-Agent": USER_AGENT}
    token_path = os.environ.get("HF_TOKEN_PATH",
                                os.path.expanduser("~/.huggingface/token"))
    try:
        with open(token_path, "r", encoding="utf-8") as handle:
            token = handle.read().strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
    except OSError:
        pass
    return headers


def _get(url: str, headers: dict | None = None, timeout: float = 30.0,
         retries: int = 3) -> tuple[int, dict, bytes]:
    hdrs = _auth_headers()
    if headers:
        hdrs.update(headers)
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, dict(resp.headers.items()), resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(0.4 * (attempt + 1))
                last = exc
                continue
            return exc.code, {}, b""
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            if attempt + 1 < retries:
                time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"request failed: {last}")


def fetch_info(dataset: str, timeout: float = 30.0) -> dict:
    status, _, body = _get(
        f"{DS_SERVER}/info?dataset={urllib.parse.quote(dataset, safe='')}",
        timeout=timeout)
    if status != 200:
        raise RuntimeError(f"/info HTTP {status} for {dataset}")
    return json.loads(body.decode("utf-8"))


def fetch_parquet_index(dataset: str, timeout: float = 30.0) -> list[dict]:
    status, _, body = _get(
        f"{DS_SERVER}/parquet?dataset={urllib.parse.quote(dataset, safe='')}",
        timeout=timeout)
    if status != 200:
        raise RuntimeError(f"/parquet HTTP {status} for {dataset}")
    payload = json.loads(body.decode("utf-8"))
    files = payload.get("parquet_files")
    if not isinstance(files, list):
        raise RuntimeError("parquet index missing")
    return files


def fetch_footer_columns(dataset: str, config: str | None, split: str | None,
                         timeout: float = 30.0,
                         max_footer_bytes: int = 1 << 20) -> dict:
    """Range-read the first parquet shard footer and decode its schema."""
    files = fetch_parquet_index(dataset, timeout=timeout)
    match = None
    for entry in files:
        if config and entry.get("config") != config:
            continue
        if split and entry.get("split") != split:
            continue
        match = entry
        break
    if match is None and files:
        match = files[0]
    if match is None:
        return {"columns": [], "num_rows": 0, "url": ""}
    url = match.get("url", "")
    size = int(match.get("size") or 0)
    if not url or size < 12:
        return {"columns": [], "num_rows": 0, "url": url}
    tail_len = min(max_footer_bytes, size)
    tail_offset = size - tail_len
    status, _, tail = _get(
        url, headers={"Range": f"bytes={tail_offset}-{size - 1}",
                      "Accept-Encoding": "identity"},
        timeout=timeout)
    if status not in (200, 206) or not tail.endswith(b"PAR1"):
        return {"columns": [], "num_rows": 0, "url": url}
    footer_len = struct.unpack_from("<I", tail, len(tail) - 8)[0]
    footer = None
    if footer_len and footer_len + 8 <= len(tail):
        footer = tail[len(tail) - 8 - footer_len:len(tail) - 8]
    elif footer_len and footer_len + 8 > len(tail):
        status2, _, foot = _get(
            url, headers={"Range": f"bytes={size - 8 - footer_len}-{size - 9}",
                          "Accept-Encoding": "identity"},
            timeout=timeout)
        if status2 in (200, 206) and len(foot) == footer_len:
            footer = foot
    if footer is None:
        return {"columns": [], "num_rows": 0, "url": url}
    parsed = parquet_footer_columns(footer)
    parsed["url"] = url
    parsed["footer_bytes"] = len(footer)
    return parsed


def classify_dataset(dataset: str, config: str | None = None,
                     split: str | None = None, timeout: float = 30.0,
                     footer: bool = True) -> dict:
    """Classify every column of a dataset from /info + Parquet footer."""
    result = {"dataset": dataset, "config": config, "split": split,
              "source": [], "features": {}, "columns": [],
              "modalities": [], "codecs": [], "media_columns": [],
              "feature_error": "", "footer_error": "", "footer_url": ""}
    feature_columns: list[dict] = []
    try:
        info = fetch_info(dataset, timeout=timeout)
        dataset_info = info.get("dataset_info", {})
        if not dataset_info:
            raise RuntimeError("no dataset_info")
        cfg_name = config if config in dataset_info else next(iter(dataset_info))
        entry = dataset_info[cfg_name]
        result["config"] = cfg_name
        result["features"] = entry.get("features", {})
        splits = entry.get("splits", {})
        if split is None and splits:
            result["split"] = next(iter(splits))
        elif split is None:
            result["split"] = "train"
        feature_columns = classify_features(result["features"])
        result["source"].append("datasets-server:/info")
    except Exception as exc:  # network or schema unavailable
        result["feature_error"] = str(exc)[:200]
    footer_columns: list[dict] = []
    if footer:
        try:
            fc = fetch_footer_columns(dataset, result["config"], result["split"],
                                      timeout=timeout)
            footer_columns = fc.get("columns", [])
            result["footer_url"] = fc.get("url", "")
            if footer_columns:
                result["source"].append("parquet-footer")
        except Exception as exc:
            result["footer_error"] = str(exc)[:200]
    columns = merge_columns(feature_columns, footer_columns)
    summary = page_summary(columns)
    result.update(summary)
    return result


# ---------------------------------------------------------------------------
# Atlas coordination (data/atlas/atlas.json; add format + adapter per source)
# ---------------------------------------------------------------------------
ADAPTER_BY_FORMAT = {
    "parquet": "parquet-stream",
    "arrow": "arrow-ipc",
    "jsonl": "jsonl",
    "csv": "csv",
    "warc": "warc",
    "wet": "wet",
    "html": "html",
    "pdf": "pdf",
    "latex": "arxiv-latex",
    "git": "git",
    "wikipedia": "wikipedia-dump",
    "wikidata": "wikidata-dump",
    "audio": "audio",
    "image": "image",
    "video": "video",
    "text": "text",
}


def atlas_entry_from_schema(dataset: str, schema: dict, url: str = "") -> dict:
    """Build an atlas source entry with format + adapter + per-column detail."""
    return {
        "dataset": dataset,
        "url": url,
        "format": "parquet",
        "adapter": "parquet-stream",
        "modalities": schema.get("modalities", []),
        "codecs": schema.get("codecs", []),
        "columns": schema.get("columns", []),
        "media_columns": schema.get("media_columns", []),
    }


def _walk_atlas_sources(atlas: dict):
    """Yield every atlassed source dict from either atlas layout."""
    sources = atlas.get("sources")
    if isinstance(sources, list):
        for entry in sources:
            if isinstance(entry, dict):
                yield entry
    domains = atlas.get("domains")
    if isinstance(domains, dict):
        for stages in domains.values():
            if not isinstance(stages, dict):
                continue
            for modalities in stages.values():
                if not isinstance(modalities, dict):
                    continue
                for items in modalities.values():
                    if not isinstance(items, list):
                        continue
                    for entry in items:
                        if isinstance(entry, dict) and "dataset" in entry:
                            yield entry


def update_atlas(path: str, entries: list[dict]) -> dict:
    """Merge ingest format/adapter metadata into an existing atlas JSON.

    Never touches the atlas mixture weights: only fills "format" and
    "adapter" on existing source entries (or appends new ones keyed by
    dataset id).
    """
    atlas: dict = {}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                atlas = json.load(handle)
        except (OSError, ValueError):
            atlas = {}
    # Every existing atlassed source gets format + adapter without touching
    # any mixture, floor or weight field.
    for src in _walk_atlas_sources(atlas):
        if not src.get("format"):
            src["format"] = "parquet"
        if not src.get("adapter"):
            src["adapter"] = "parquet-stream"
    sources = atlas.get("sources")
    if not isinstance(sources, list):
        sources = []
        atlas["sources"] = sources
    by_id = {}
    for src in sources:
        if isinstance(src, dict):
            key = src.get("dataset") or src.get("id") or src.get("url")
            if key:
                by_id[key] = src
    for entry in entries:
        key = entry.get("dataset") or entry.get("id")
        target = by_id.get(key)
        if target is None:
            target = {"dataset": key}
            sources.append(target)
            by_id[key] = target
        target["format"] = entry.get("format", "parquet")
        target["adapter"] = entry.get("adapter", "parquet-stream")
        for field in ("modalities", "codecs", "columns", "media_columns"):
            if field in entry:
                target[field] = entry[field]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(atlas, handle, indent=1)
        handle.write("\n")
    os.replace(tmp, path)
    return atlas


# ---------------------------------------------------------------------------
# Self-test (offline)
# ---------------------------------------------------------------------------
def _encode_compact_field(field_id: int, ctype: int, payload: bytes,
                          last_id: int) -> tuple[bytes, int]:
    delta = field_id - last_id
    if 0 < delta <= 15:
        return bytes([(delta << 4) | ctype]) + payload, field_id
    varint = _zigzag_varint(field_id)
    return bytes([ctype]) + varint + payload, field_id


def _zigzag_varint(value: int) -> bytes:
    z = (value << 1) ^ (value >> 63)
    out = bytearray()
    while True:
        byte = z & 0x7F
        z >>= 7
        if z:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _binary_field(value: bytes) -> bytes:
    return _varint(len(value)) + value


def make_schema_element(name: str, physical: int | None = None,
                        num_children: int | None = None,
                        converted: int | None = None,
                        logical: int | None = None,
                        repetition: int | None = None) -> bytes:
    """Encode one SchemaElement in Thrift compact protocol (for self-test)."""
    body = bytearray()
    last = 0
    if physical is not None:
        chunk, last = _encode_compact_field(1, _CT_I32, _zigzag_varint(physical), last)
        body += chunk
    if repetition is not None:
        chunk, last = _encode_compact_field(3, _CT_I32, _zigzag_varint(repetition), last)
        body += chunk
    chunk, last = _encode_compact_field(4, _CT_BINARY, _binary_field(name.encode("utf-8")), last)
    body += chunk
    if num_children is not None:
        chunk, last = _encode_compact_field(5, _CT_I32, _zigzag_varint(num_children), last)
        body += chunk
    if converted is not None:
        chunk, last = _encode_compact_field(6, _CT_I32, _zigzag_varint(converted), last)
        body += chunk
    if logical is not None:
        chunk, last = _encode_compact_field(10, _CT_STRUCT,
                                            _encode_compact_field(1, _CT_STRUCT, b"\x00", 0)[0],
                                            last)
        body += chunk
        # logical field id inside union is what identifies the type
        body = body[:len(body) - 3] + bytes([(logical << 4) | _CT_STRUCT]) + b"\x00"
    body.append(_CT_STOP)
    return bytes(body)


def make_file_meta_data(schema_elements: list[bytes], num_rows: int = 0) -> bytes:
    body = bytearray()
    last = 0
    chunk, last = _encode_compact_field(1, _CT_I32, _zigzag_varint(1), last)
    body += chunk
    list_header = bytes([(len(schema_elements) << 4) | _CT_STRUCT]) if len(schema_elements) < 15 \
        else bytes([0xF0 | _CT_STRUCT]) + _varint(len(schema_elements))
    chunk, last = _encode_compact_field(2, _CT_LIST, list_header + b"".join(schema_elements), last)
    body += chunk
    chunk, last = _encode_compact_field(3, _CT_I64, _zigzag_varint(num_rows), last)
    body += chunk
    body.append(_CT_STOP)
    return bytes(body)


def run_self_test() -> int:
    failures: list[str] = []

    def check(cond: bool, label: str) -> None:
        print(f"[{'PASS' if cond else 'FAIL'}] {label}")
        if not cond:
            failures.append(label)

    # codec sniffing
    check(sniff_codec(b"\x89PNG\r\n\x1a\nrest") == "png", "sniff png")
    check(sniff_codec(b"\xff\xd8\xff\xe0") == "jpeg", "sniff jpeg")
    check(sniff_codec(b"RIFF\x00\x00\x00\x00WAVEfmt ") == "wav", "sniff wav")
    check(sniff_codec(b"fLaC\x00") == "flac", "sniff flac")
    check(sniff_codec(b"OggS\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
                      b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
                      b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
                      b"OpusHead") == "opus", "sniff opus")
    check(sniff_codec(b"\x00\x00\x00\x18ftypisom") == "mp4", "sniff mp4")
    check(codec_from_path("/a/b/clip.MP4") == "mp4", "codec from path")
    check(modality_from_codec("flac") == "audio", "audio modality")

    # feature classification
    features = {
        "image": {"_type": "Image"},
        "audio": {"_type": "Audio", "sampling_rate": 16000},
        "text": {"_type": "Value", "dtype": "string"},
        "emotion": {"_type": "ClassLabel", "names": ["a", "b"]},
        "boxes": {"_type": "Sequence",
                  "feature": {"_type": "Value", "dtype": "float32"}},
        "video": {"_type": "Video"},
        "caption": {"_type": "Value", "dtype": "string"},
    }
    cols = {c["name"]: c for c in classify_features(features)}
    check(cols["image"]["modality"] == "image", "feature image")
    check(cols["audio"]["modality"] == "audio"
          and cols["audio"].get("sampling_rate") == 16000, "feature audio")
    check(cols["video"]["modality"] == "video", "feature video")
    check(cols["emotion"]["modality"] == "label"
          and cols["emotion"]["role"] == "emotion", "feature classlabel emotion")
    check(cols["text"]["role"] == "transcript", "paired text -> transcript")
    check(cols["caption"]["role"] == "caption", "caption role")

    # parquet footer parse (root + image struct{bytes,path} + text)
    schema = [
        make_schema_element("schema", num_children=3),
        make_schema_element("image", num_children=2),
        make_schema_element("bytes", physical=6, repetition=0),
        make_schema_element("path", physical=6, converted=0, repetition=0),
        make_schema_element("text", physical=6, converted=0, repetition=0),
        make_schema_element("audio", num_children=2),
        make_schema_element("bytes", physical=6, repetition=0),
        make_schema_element("path", physical=6, converted=0, repetition=0),
    ]
    footer = make_file_meta_data(schema, num_rows=7)
    parsed = parquet_footer_columns(footer)
    pcols = {c["name"]: c for c in parsed["columns"]}
    check(parsed["num_rows"] == 7, "footer num_rows")
    check(pcols["image"]["nested"] and pcols["image"]["has_bytes"]
          and pcols["image"]["has_path"], "footer image struct")
    check(pcols["audio"]["has_bytes"], "footer audio struct")
    check(pcols["text"]["physical_types"] == ["BYTE_ARRAY"], "footer text type")

    merged = merge_columns(
        [{"name": "image", "modality": "unknown", "role": "text",
          "codec": "unknown", "feature_type": "", "nested": False,
          "is_list": False},
         {"name": "text", "modality": "text", "role": "text",
          "codec": "utf-8", "feature_type": "Value", "nested": False,
          "is_list": False}],
        parsed["columns"])
    mcols = {c["name"]: c for c in merged}
    check(mcols["image"]["modality"] == "image"
          and mcols["image"]["has_bytes_leaf"], "merge promotes struct media")
    check("audio" in mcols, "merge adds footer-only column")

    print(f"[{'OK' if not failures else 'FAIL'}] wubu_ingest_schema self-test "
          f"failures={len(failures)}")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--self-test" in argv:
        return run_self_test()
    if len(argv) < 2:
        print("usage: wubu_ingest_schema.py <dataset> [--config C] [--split S] "
              "[--no-footer] [--json OUT] [--atlas PATH]", file=sys.stderr)
        return 2
    dataset = argv[0]
    config = split = json_out = atlas_path = None
    use_footer = True
    i = 1
    while i < len(argv):
        if argv[i] == "--config":
            config = argv[i + 1]; i += 2
        elif argv[i] == "--split":
            split = argv[i + 1]; i += 2
        elif argv[i] == "--no-footer":
            use_footer = False; i += 1
        elif argv[i] == "--json":
            json_out = argv[i + 1]; i += 2
        elif argv[i] == "--atlas":
            atlas_path = argv[i + 1]; i += 2
        else:
            print(f"unknown arg: {argv[i]}", file=sys.stderr)
            return 2
    schema = classify_dataset(dataset, config, split, footer=use_footer)
    print(json.dumps(schema, indent=2))
    if json_out:
        with open(json_out, "w", encoding="utf-8") as handle:
            json.dump(schema, handle, indent=2)
    if atlas_path:
        update_atlas(atlas_path, [atlas_entry_from_schema(dataset, schema)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
