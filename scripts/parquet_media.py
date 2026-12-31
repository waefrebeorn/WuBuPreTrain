#!/usr/bin/env python3
"""Per-column Parquet schema, modality and media-codec classification.

Pure Python stdlib.  Two independent schema sources are merged:

* the Hugging Face datasets-server ``/info`` (or ``/rows``) feature list, which
  already carries the logical ``Image`` / ``Audio`` / ``Video`` / nested
  ``List`` / ``Struct`` types, and
* the Parquet footer itself (a Thrift compact ``FileMetaData`` schema), read
  with HTTP Range requests so nothing but the footer is transferred.

Every column is classified into a modality (text, caption, transcript, emotion,
label, bbox, timestamp, image, audio, video, nested, scalar) and media codec so
that multimodal parquet rows can stream their actual bytes in row order instead
of a single flattened text field.
"""
from __future__ import annotations

import json
import struct
import urllib.request

MEDIA_MODALITIES = ("image", "audio", "video")
TEXT_MODALITIES = ("text", "caption", "transcript", "emotion", "label")

PHYSICAL_TYPES = {
    0: "BOOLEAN", 1: "INT32", 2: "INT64", 3: "INT96",
    4: "FLOAT", 5: "DOUBLE", 6: "BYTE_ARRAY", 7: "FIXED_LEN_BYTE_ARRAY",
}

# Thrift compact protocol type ids.
_T_STOP = 0
_T_TRUE = 1
_T_FALSE = 2
_T_BYTE = 3
_T_I16 = 4
_T_I32 = 5
_T_I64 = 6
_T_DOUBLE = 7
_T_BINARY = 8
_T_LIST = 9
_T_SET = 10
_T_MAP = 11
_T_STRUCT = 12

IMAGE_HINTS = ("image", "images", "img", "photo", "pixel", "frame", "picture", "thumbnail")
AUDIO_HINTS = ("audio", "speech", "wav", "voice", "sound", "utterance", "recording", "utts")
VIDEO_HINTS = ("video", "videos", "movie", "clip", "mp4", "footage", "film")
CAPTION_HINTS = ("caption", "captions", "alt_text", "description", "summary", "title")
TRANSCRIPT_HINTS = ("transcript", "transcription", "text", "sentence", "content",
                    "query", "answer", "prompt", "instruction", "completion",
                    "problem", "solution", "body", "article", "document",
                    "dialogue", "conversation", "messages")
EMOTION_HINTS = ("emotion", "emotions", "sentiment", "affect", "mood")
LABEL_HINTS = ("label", "labels", "class", "intent", "category", "target",
               "lang_id", "language", "is_", "has_")
BBOX_HINTS = ("bbox", "bboxes", "box", "boxes", "polygon", "polygons", "mask",
              "masks", "keypoint", "keypoints", "segment", "segments", "objects",
              "detection", "detections")
TIME_HINTS = ("timestamp", "time_start", "time_end", "start", "end", "duration",
              "fps", "seconds", "ms", "sample_rate", "sampling_rate", "frame_id")
ID_HINTS = ("id", "path", "url", "uri", "filename", "sha", "hash", "source",
            "license", "split")


def sniff_media_codec(raw: bytes) -> str:
    """Identify an image/audio/video codec from the leading bytes."""
    if not raw:
        return "empty"
    head = bytes(raw[:64])
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head.startswith(b"GIF87a") or head.startswith(b"GIF89a"):
        return "gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "avi"
    if head.startswith(b"fLaC"):
        return "flac"
    if head.startswith(b"OggS"):
        return "ogg"
    if head.startswith(b"ID3") or (len(head) > 1 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        return "mp3"
    if len(head) >= 8 and head[4:8] == b"ftyp":
        return "mp4"
    if head.startswith(b"\x1aE\xdf\xa3"):
        return "webm"
    if head.startswith(b"BM"):
        return "bmp"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    if head[:1] == b"\x47" and len(head) > 188 and head[188:189] == b"\x47":
        return "mpegts"
    return "unknown"


def _name_has(name: str, hints) -> bool:
    lower = str(name or "").lower()
    return any(hint in lower for hint in hints)


def _feature_modality(name: str, feature) -> tuple:
    """Return (modality, nested) from a datasets-server feature value."""
    if not isinstance(feature, dict):
        if isinstance(feature, str):
            return _name_modality(name), False
        return "", False
    ftype = str(feature.get("_type") or feature.get("type") or "").strip()
    dtype = str(feature.get("dtype") or "").strip().lower()
    nested = False

    if ftype in ("Image", "Audio", "Video"):
        return ftype.lower(), False
    inner = feature.get("feature")
    if isinstance(inner, dict):
        modality, _ = _feature_modality(name, inner)
        if modality in MEDIA_MODALITIES:
            nested = ftype in ("List", "Sequence", "LargeList", "Array")
            return modality, nested
    listed = feature.get("list") or feature.get("sequence")
    if isinstance(listed, list) and listed:
        for item in listed:
            modality, _ = _feature_modality(name, item)
            if modality in MEDIA_MODALITIES:
                return modality, True
    struct = feature.get("struct") or feature.get("fields")
    if isinstance(struct, list) and struct:
        found = []
        for item in struct:
            if isinstance(item, dict):
                sub = _feature_modality(str(item.get("name") or name), item.get("type"))
                if sub[0]:
                    found.append(sub[0])
        if any(m in MEDIA_MODALITIES for m in found):
            return next(m for m in found if m in MEDIA_MODALITIES), True
        return "nested", True
    if ftype in ("ClassLabel",):
        if _name_has(name, EMOTION_HINTS):
            return "emotion", False
        return "label", False
    if dtype == "binary":
        modality = _name_modality(name)
        if modality in MEDIA_MODALITIES:
            return modality, False
        return "binary", False
    if ftype in ("List", "Sequence", "LargeList", "Array"):
        inner_dtype = ""
        if isinstance(inner, dict):
            inner_dtype = str(inner.get("dtype") or "").lower()
        if inner_dtype == "binary":
            return _name_modality(name), True
        if inner_dtype in ("string", "large_string"):
            return _name_modality(name), True
        if inner_dtype in ("int8", "int16", "int32", "int64", "uint8", "uint16",
                           "uint32", "uint64", "float16", "float32", "float64",
                           "bool", "boolean"):
            hinted = _name_modality(name)
            if hinted in ("bbox", "timestamp", "label", "emotion"):
                return hinted, True
        return "nested", True
    if _name_has(name, EMOTION_HINTS):
        return "emotion", False
    if _name_has(name, BBOX_HINTS):
        return "bbox", False
    if _name_has(name, TIME_HINTS):
        return "timestamp", False
    if _name_has(name, CAPTION_HINTS):
        return "caption", False
    if _name_has(name, TRANSCRIPT_HINTS):
        return "transcript", False
    if _name_has(name, LABEL_HINTS):
        return "label", False
    if _name_has(name, ID_HINTS):
        return "id", False
    if dtype in ("string", "large_string"):
        return "text", False
    return "scalar", False


META_SUFFIXES = (
    "_hash", "_hashes", "_metadata", "_meta", "_ids", "_id", "_count",
    "_counts", "_sizes", "_embeddings", "_url", "_path", "_paths", "_names",
)


def _name_modality(name: str) -> str:
    lower = str(name or "").lower()
    if lower.endswith(META_SUFFIXES):
        return "nested"
    if _name_has(name, IMAGE_HINTS):
        return "image"
    if _name_has(name, AUDIO_HINTS):
        return "audio"
    if _name_has(name, VIDEO_HINTS):
        return "video"
    if _name_has(name, CAPTION_HINTS):
        return "caption"
    if _name_has(name, TRANSCRIPT_HINTS):
        return "transcript"
    if _name_has(name, EMOTION_HINTS):
        return "emotion"
    if _name_has(name, BBOX_HINTS):
        return "bbox"
    if _name_has(name, TIME_HINTS):
        return "timestamp"
    if _name_has(name, LABEL_HINTS):
        return "label"
    if _name_has(name, ID_HINTS):
        return "id"
    return "text"


def codec_for(name: str, feature, modality: str) -> dict:
    """Describe the media codec/container expected in a column."""
    info = {"container": "", "sampling_rate": 0, "channels": 0}
    if isinstance(feature, dict):
        rate = feature.get("sampling_rate")
        if rate:
            info["sampling_rate"] = int(rate)
        for key in ("format", "encoding", "codec"):
            if feature.get(key):
                info["container"] = str(feature[key]).lower()
                break
        if not info["container"] and modality == "audio" and info["sampling_rate"]:
            info["container"] = "wav"
    if modality == "image" and not info["container"]:
        info["container"] = "image-bytes"
    if modality == "video" and not info["container"]:
        info["container"] = "video-bytes"
    if modality == "audio" and not info["container"]:
        info["container"] = "audio-bytes"
    return info


def classify_column(name: str, feature=None) -> dict:
    """Classify one column into a modality with codec and role metadata."""
    modality, nested = _feature_modality(name, feature)
    if not modality:
        modality = _name_modality(name)
    codec = codec_for(name, feature, modality)
    if modality in MEDIA_MODALITIES:
        role = "media"
    elif modality in ("text", "caption", "transcript"):
        role = "text"
    elif modality in ("emotion", "label"):
        role = "target"
    elif modality in ("bbox", "timestamp", "id", "scalar", "binary", "nested"):
        role = "meta"
    else:
        role = "meta"
    return {
        "name": str(name),
        "modality": modality,
        "role": role,
        "nested": bool(nested),
        "codec": codec["container"],
        "sampling_rate": codec["sampling_rate"],
        "channels": codec["channels"],
    }


def classify_features(features) -> list:
    """Classify a datasets-server feature list or mapping into columns."""
    columns = []
    if isinstance(features, dict):
        for name, feature in features.items():
            columns.append(classify_column(str(name), feature))
        return columns
    for entry in features or []:
        if isinstance(entry, dict):
            name = str(entry.get("name") or "")
            ftype = entry.get("type") if "type" in entry else entry
            if name:
                columns.append(classify_column(name, ftype))
    return columns


def columns_summary(columns) -> dict:
    """Summarise modalities, media columns and row-level pairings."""
    modalities = []
    media = []
    for column in columns or []:
        modality = str(column.get("modality") or "")
        if modality and modality not in modalities:
            modalities.append(modality)
        if modality in MEDIA_MODALITIES:
            media.append({
                "name": column.get("name"),
                "modality": modality,
                "codec": column.get("codec") or "",
                "nested": bool(column.get("nested")),
            })
    pairing = []
    has = {m: True for m in modalities}
    meta = [m for m in ("label", "timestamp") if has.get(m)]
    if has.get("image") and (has.get("caption") or has.get("text") or meta):
        pairing.append({"media": "image", "paired_with": [
            m for m in ("caption", "text") if has.get(m)] + meta})
    if has.get("audio") and (has.get("transcript") or has.get("emotion")
                             or has.get("text") or meta):
        pairing.append({"media": "audio", "paired_with": [
            m for m in ("transcript", "emotion", "text") if has.get(m)] + meta})
    if has.get("video") and (has.get("audio") or has.get("text")
                             or has.get("caption") or meta):
        pairing.append({"media": "video", "paired_with": [
            m for m in ("audio", "text", "caption") if has.get(m)] + meta})
    return {
        "modalities": modalities,
        "media_columns": media,
        "pairing": pairing,
        "has_media": bool(media),
    }


# ---------------- Parquet footer Thrift compact reader ----------------

class _Buf:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def byte(self) -> int:
        value = self.data[self.pos]
        self.pos += 1
        return value

    def varint(self) -> int:
        result = 0
        shift = 0
        while True:
            byte = self.byte()
            result |= (byte & 0x7F) << shift
            if not (byte & 0x80):
                return result
            shift += 7
            if shift > 70:
                raise ValueError("varint too long")

    def zigzag(self) -> int:
        value = self.varint()
        return (value >> 1) ^ -(value & 1)

    def bytes(self, length: int) -> bytes:
        value = self.data[self.pos:self.pos + length]
        self.pos += length
        return value

    def skip(self, ctype: int) -> None:
        if ctype in (_T_TRUE, _T_FALSE):
            return
        if ctype == _T_BYTE:
            self.pos += 1
            return
        if ctype in (_T_I16, _T_I32, _T_I64):
            self.varint()
            return
        if ctype == _T_DOUBLE:
            self.pos += 8
            return
        if ctype == _T_BINARY:
            length = self.varint()
            self.pos += length
            return
        if ctype in (_T_LIST, _T_SET):
            header = self.byte()
            size = header >> 4
            etype = header & 0x0F
            if size == 15:
                size = self.varint()
            for _ in range(size):
                self.skip(etype)
            return
        if ctype == _T_MAP:
            size = self.varint()
            if size:
                kv = self.byte()
                ktype, vtype = kv >> 4, kv & 0x0F
                for _ in range(size):
                    self.skip(ktype)
                    self.skip(vtype)
            return
        if ctype == _T_STRUCT:
            self.struct_skip()
            return
        raise ValueError("unknown thrift type %r" % ctype)

    def struct_skip(self) -> None:
        last_id = 0
        while True:
            header = self.byte()
            ctype = header & 0x0F
            if ctype == _T_STOP:
                return
            delta = header >> 4
            if delta:
                _fid = last_id + delta
            else:
                _fid = self.zigzag()
            last_id = _fid
            self.skip(ctype)

    def read(self, ctype: int):
        if ctype in (_T_TRUE, _T_FALSE):
            return ctype == _T_TRUE
        if ctype == _T_BYTE:
            value = self.byte()
            return value - 256 if value > 127 else value
        if ctype in (_T_I16, _T_I32, _T_I64):
            return self.zigzag()
        if ctype == _T_DOUBLE:
            raw = self.bytes(8)
            return struct.unpack("<d", raw)[0]
        if ctype == _T_BINARY:
            return self.bytes(self.varint())
        if ctype in (_T_LIST, _T_SET):
            header = self.byte()
            size = header >> 4
            etype = header & 0x0F
            if size == 15:
                size = self.varint()
            return [self.read(etype) for _ in range(size)]
        if ctype == _T_MAP:
            size = self.varint()
            out = {}
            if size:
                kv = self.byte()
                ktype, vtype = kv >> 4, kv & 0x0F
                for _ in range(size):
                    key = self.read(ktype)
                    out[str(key)] = self.read(vtype)
            return out
        if ctype == _T_STRUCT:
            return self.struct_read()
        raise ValueError("unknown thrift type %r" % ctype)

    def struct_read(self, wanted=None) -> dict:
        fields = {}
        last_id = 0
        while True:
            header = self.byte()
            ctype = header & 0x0F
            if ctype == _T_STOP:
                return fields
            delta = header >> 4
            if delta:
                fid = last_id + delta
            else:
                fid = self.zigzag()
            last_id = fid
            if wanted is None or fid in wanted:
                if ctype in (_T_TRUE, _T_FALSE):
                    fields[fid] = ctype == _T_TRUE
                else:
                    fields[fid] = self.read(ctype)
            else:
                self.skip(ctype)


def parse_footer_schema(metadata: bytes) -> list:
    """Parse a Parquet FileMetaData footer into leaf columns."""
    buf = _Buf(metadata)
    fields = buf.struct_read(wanted={2})
    elements = fields.get(2) or []
    leaves = []
    group_stack = []  # [num_children_remaining, name]
    path = []
    root_name = ""
    for index, element in enumerate(elements):
        if not isinstance(element, dict):
            continue
        name = element.get(4, b"")
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="replace")
        name = str(name)
        physical = element.get(1)
        num_children = element.get(5)
        if index == 0 and num_children:
            root_name = name
            group_stack.append([int(num_children), name])
            continue
        while group_stack and group_stack[-1][0] <= 0:
            group_stack.pop()
            if path:
                path.pop()
        if group_stack:
            group_stack[-1][0] -= 1
        if num_children:
            group_stack.append([int(num_children), name])
            path.append(name)
            continue
        rel = ".".join(path + [name]).lstrip(".")
        leaves.append({
            "name": name,
            "path": rel,
            "top_level": rel.split(".")[0] if rel else name,
            "physical_type": PHYSICAL_TYPES.get(physical, "UNKNOWN"),
            "converted_type": element.get(6),
            "root": root_name,
        })
    return leaves


def fetch_range(url: str, start: int, end: int, token: str = "", timeout: int = 20,
                user_agent: str = "WuBu-Parquet-Schema/1.0") -> tuple:
    headers = {"User-Agent": user_agent, "Range": "bytes=%d-%d" % (start, end)}
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read(), response.headers.get("Content-Range", "")


def fetch_tail(url: str, nbytes: int, token: str = "", timeout: int = 20) -> tuple:
    headers = {"User-Agent": "WuBu-Parquet-Schema/1.0", "Range": "bytes=-%d" % nbytes}
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read()
        content_range = response.headers.get("Content-Range", "")
    total = 0
    if "/" in content_range:
        try:
            total = int(content_range.rsplit("/", 1)[1])
        except ValueError:
            total = 0
    return data, total


def read_parquet_footer_schema(url: str, token: str = "", timeout: int = 20,
                               tail_bytes: int = 65536) -> dict:
    """Read a Parquet footer over HTTP Range and return its leaf schema."""
    out = {"leaf_columns": [], "footer_bytes": 0, "total_bytes": 0, "error": ""}
    try:
        tail, total = fetch_tail(url, tail_bytes, token, timeout)
        if not tail or not tail.endswith(b"PAR1") or len(tail) < 8:
            out["error"] = "not_parquet_tail"
            return out
        metadata_len = struct.unpack("<I", tail[-8:-4])[0]
        out["footer_bytes"] = int(metadata_len)
        out["total_bytes"] = int(total)
        if metadata_len <= 0 or metadata_len > 64 * 1024 * 1024:
            out["error"] = "bad_footer_length"
            return out
        if metadata_len + 8 <= len(tail):
            metadata = tail[-(metadata_len + 8):-8]
        else:
            start = max(0, total - 8 - metadata_len)
            metadata, _ = fetch_range(url, start, start + metadata_len - 1, token, timeout)
        out["leaf_columns"] = parse_footer_schema(metadata)
        return out
    except Exception as exc:
        out["error"] = "%s: %s" % (type(exc).__name__, exc)
        return out


def merge_schema_columns(feature_columns: list, leaf_columns: list) -> list:
    """Merge logical feature classification with footer physical column names."""
    by_name = {str(col.get("name")): dict(col) for col in feature_columns or []}
    for leaf in leaf_columns or []:
        top = str(leaf.get("top_level") or leaf.get("name") or "")
        if not top:
            continue
        if top in by_name:
            col = by_name[top]
            col.setdefault("physical_type", leaf.get("physical_type") or "")
            paths = col.setdefault("paths", [])
            path = str(leaf.get("path") or top)
            if path not in paths:
                paths.append(path)
        else:
            col = classify_column(top, None)
            col["physical_type"] = leaf.get("physical_type") or ""
            col["paths"] = [str(leaf.get("path") or top)]
            by_name[top] = col
    return [by_name[name] for name in by_name]


def classify_parquet_features(features, leaf_columns=None) -> dict:
    """Return the full per-column classification block stored in the atlas."""
    columns = merge_schema_columns(classify_features(features), leaf_columns or [])
    summary = columns_summary(columns)
    return {
        "columns": columns,
        "modalities": summary["modalities"],
        "media_columns": summary["media_columns"],
        "media_codecs": sorted({m["codec"] for m in summary["media_columns"] if m.get("codec")}),
        "pairing": summary["pairing"],
        "has_media": summary["has_media"],
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Parquet shard URL")
    parser.add_argument("--token-file", default="")
    args = parser.parse_args()
    token = ""
    if args.token_file:
        try:
            with open(args.token_file, "r", encoding="utf-8") as handle:
                token = handle.read().strip()
        except OSError:
            token = ""
    print(json.dumps(read_parquet_footer_schema(args.url, token), indent=1, sort_keys=True))
