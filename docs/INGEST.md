# WuBu Ingest — one streaming interface for every modality (G6)

WuBu must ingest all kinds of data, keep finding new ways to ingest it, and
stream it into the one shared manifold. This document describes the ingest
layer that sits under the data atlas (`data/atlas/atlas.json`, owned by the
data-atlas lane) and feeds the Omni WBOF path (`src/wubu_omni.c`).

## 1. Shape of the stack

| Layer | Files | Job |
|---|---|---|
| C11 core | `include/wubu_ingest.h`, `src/wubu_ingest.c` | Typed record `{modality, payload, metadata, provenance SHA-256}`, bounded blocking queue (backpressure), per-source resumable checkpoints, safety/quality policy, local text/CSV/TSV/JSONL/HTML adapters, WIBF frames |
| Schema classifier | `scripts/wubu_ingest_schema.py` | Reads datasets-server `/info` features **and** the Parquet footer (Thrift compact protocol, HTTP Range) and classifies every column (text/image/audio/video/label/transcript/emotion/caption/bbox/timestamps/nested list/struct) plus media codec |
| Multimodal Parquet streamer | `scripts/stream_omni_parquet.py` | Schema-driven streaming of real media bytes through the existing WBOF Omni framing (one row = contiguous frames, row-start/row-end flags) |
| Catalog enrichment | `scripts/wubu_ingest_catalog.py` | Writes per-column modality/codec + `format`/`adapter` into the 2,000-entry HF Parquet catalog |
| Discovery probe | `scripts/wubu_ingest_probe.py` | Given a URL / HF / GitHub / Kaggle / Zenodo / Internet Archive id: sniff format -> map to adapter or file a kanban card in `research/math_cards_ingest.json` |

The C core is an ordinary C11 translation unit (no third-party dependencies)
linked into `wubu_fast`; the Python modules are stdlib-only shims where a C
decoder is unreasonable (HTTP/tar/compression/JSON). Python emits WIBF frames
consumed by the C core, and the C core emits/consumes WBOF frames consumed by
the shared encoder-decoder.

## 2. Parquet is not text-only

HF Parquet rows carry media inline. The datasets-server row API returns an
`Image` feature as `{"src": "https://datasets-server.huggingface.co/cached-assets/..."}`
(or as `{bytes, path}` in the Parquet payload), audio as
`{"src": ...}` or `struct{bytes, path}` with an optional `sampling_rate`, and
video as binary or a path column. Chat datasets nest `list<struct{bytes,path}>`
under columns that `/info` only reports as a string list.

`wubu_ingest_schema.py` therefore reads **both**:

1. `https://datasets-server.huggingface.co/info?dataset=...` features
   (`Image`, `Audio`, `Video`, `Sequence`, `ClassLabel`, `Value(dtype)`,
   `Struct`, `Translation`, `Json`).
2. The Parquet footer, range-read from the shard URL and decoded with a
   pure-stdlib Thrift compact reader. This gives physical leaf types,
   `struct{bytes,path}` media columns, `list<...>` nesting and repetition.

Merge rules promote a footer `struct{bytes,path}` (including
`list<struct{bytes,path}>`) to `image`/`audio`/`video` based on the column
name even when `/info` reported it as a string list. Example:
`HuggingFaceM4/the_cauldron.images` is `list<element<bytes,path>>` and is
classified `image` with `is_list=true`; a real row streams a JPEG frame
followed by the paired user/assistant text in original order.

Column classification records `{name, modality, role, codec, nested, is_list,
feature_type, parquet_leaves}`:

- `modality`: `text | image | audio | video | label | timestamps | tensor | unknown`
- `role`: `text | caption | transcript | emotion | label | bbox | timestamp | id`
- `codec`: `png/jpeg/webp/gif/bmp/tiff`, `wav/flac/mp3/ogg/opus`,
  `mp4/webm/mkv/avi/mov`, `utf-8/jsonl/html/markdown/pdf/latex`; `auto` when
  the schema only says "Image/Audio/Video" and the codec is sniffed from the
  first real bytes at stream time.

## 3. Streaming media bytes in place

`stream_omni_parquet.py --dataset <hf> --config <c> --split <s>` classifies the
dataset once, then walks each row in schema order:

- text/caption/transcript columns -> `MOD_TEXT` frames (chat `role/content`
  and `{"user","assistant"}` shapes keep their key order; labels/emotions are
  emitted as `"emotion: happy"` so the value is not lost);
- media columns -> cached-asset URL fetched with a bounded HTTP Range request
  (`--media-max-bytes`, default `cfg.max_frame_bytes`), base64 `bytes`
  decoded, or `{"array": [...], "sampling_rate": N}` encoded as 16-bit PCM WAV;
- codec sniffed from the actual bytes (PNG/JPEG/WebP, WAV/FLAC/MP3/Ogg/Opus,
  MP4/WebM), which selects the WBOF modality (`MOD_IMAGE`, `MOD_RAW_AUDIO`,
  `MOD_VIDEO`);
- interleaved content lists (`{"type": "text"|"image"|"audio"|"video"}`) are
  emitted in original order;
- each row's frames stay contiguous and carry `FLAG_ROW_START` /
  `FLAG_ROW_END`, preserving row-level pairing (image+caption, audio+transcript+
  emotion, video+audio+text).

`MediaResolver` retries transient HTTP failures, respects `cfg.max_retries` and
`cfg.timeout_s`, reads the HF token from `~/.huggingface/token` at runtime and
never logs it, and counts fetched/failed/skipped media into the stats JSON.
Credentials are only attached to HTTPS Hugging Face hosts (`huggingface.co`,
`hf.co`); arbitrary row-supplied URLs are fetched without an Authorization
header. Decoded media frames retain the sniffed `codec` in their metadata, and
the Parquet footer reader preserves `logicalType` unions.

WIBF header string lengths are validated against the destination buffers on
read and capped to buffer size on write; the header flags word records whether
provenance is present. Local adapters apply and persist
`WuBuIngestConfig.checkpoint_path` on open, after each emitted record and on
close, so a reopened source resumes at the next record without duplicates.

## 4. Safety and quality on the stream

Both the C core (`wubu_ingest_policy_apply`) and the Python streamer apply the
same gates. Rejects are counted per source (`WuBuIngestStats` /
`records_rejected` + `error_codes` in the JSONL stats):

- **provenance required**: SHA-256 of payload verified; missing/bad provenance
  rejected (`rejected_missing_provenance`, `rejected_bad_provenance`);
- **license required**: gated/non-permissive sources (`gpl`, `non-commercial`,
  `proprietary`, `restricted`, `eula`, `unknown`, ...) rejected;
- **PII scrubbing**: emails -> `[EMAIL]`, phones -> `[PHONE]` with redaction
  counts;
- **13-gram decontamination** against every val set (`add_val_file` /
  `add_decontam_text`);
- **near-duplicate MinHash dedup** (bounded capacity, Jaccard threshold);
- **language ID** (heuristic, configurable allow list);
- **quality score** 0..1 (printable/alnum ratio, diversity, length, run
  penalty) with a configurable floor.

Every gate is a field of `WuBuIngestConfig`; nothing is a baked-in manifold
constant.

## 5. Discovery

`scripts/wubu_ingest_probe.py <url-or-dataset-id>` recognises Hugging Face
dataset ids/URLs, GitHub, Kaggle, Zenodo, Internet Archive and arbitrary URLs,
sniffs the leading bytes with a 512-byte Range read, and either returns the
adapter (`parquet-stream`, `jsonl`, `csv`, `warc`, `html`, `audio`, `video`,
...) or appends a `todo` card to `research/math_cards_ingest.json`.

## 6. Catalog and atlas coordination

`scripts/wubu_ingest_catalog.py` enriches
`research/hf_parquet_mega_2000.json` in place with `format`, `adapter`,
`columns`, `modalities`, `media_columns` and `media_codecs` (sniffed from a
64-byte Range read of a real row asset). It does **not** touch the adaptive
mixture; the data-atlas lane owns `data/atlas/atlas.json`, and
`wubu_ingest_schema.update_atlas()` only adds `format` and `adapter` (plus
column detail) to existing sources.

Latest enrichment (this 4-core box, live AF datasets-server):

| Measure | Value |
|---|---|
| catalog entries with per-column schema | 2000 / 2000 |
| entries with real media columns | 374 (audio_speech 150, vision_rgb 138, video_omni 65) |
| media columns with sniffed codec | 254 |
| info-only pass | 2000 entries in 72 s (16 workers) |
| footer + sniff pass (3 multimodal domains) | 500 entries in 106 s |

## 7. Measured ingest throughput (4-core box)

`python3 scripts/wubu_ingest_bench.py --mb 4 --parquet-rows 32` on this
4-core box (2026-12-31):

| Adapter | bytes/s | records/s |
|---|---|---|
| text (C core) | 42.1 MB/s | 668k |
| csv (C core) | 46.2 MB/s | 1.06M |
| jsonl (C core) | 26.1 MB/s | 971k |
| html (C core, tag-stripped) | 37.3 MB/s | 932k |
| parquet-stream (schema decode, synthetic rows) | 4.7 MB/s | 85.5k |

Remote cached-asset media is network-bound, not decode-bound: the resolver
issues one bounded Range GET per media cell, retries transient failures and
counts fetched/failed media in the stats JSON. The indexed local core needs
well under 1 second per MB, so the trainer is not waiting on ingest.

## 8. Verification

    python3 scripts/wubu_ingest_schema.py --self-test
    python3 scripts/wubu_ingest_probe.py --self-test
    python3 scripts/stream_omni_parquet.py --self-test
    python3 tests/test_ingest_multimodal_parquet.py   # live image/audio/video rows
    cc -std=c11 -Wall -Wextra -Werror -Iinclude src/wubu_ingest.c tests/test_ingest.c -lpthread -lm -o /tmp/test_ingest && /tmp/test_ingest
    make -j2 wubu-fast
    ./scripts/check_all_headers.sh

The live `--train` path records the corpus SHA-256 through
`wubu_ingest_sha256_hex` and prints `[WuBu ingest] source=... sha256=...`, so
the ingest core is wired into the production entrypoint rather than tests only.

## 9. Known limits

- Remote media is capped per frame (`--media-max-bytes` / `max_frame_bytes`).
  A video larger than the cap is streamed as a bounded prefix; frame sampling
  and audio-track extraction are tracked as a kanban card.
- Language ID and quality are deliberately simple heuristics, reported as
  scores rather than hard claims.
- Dedup is bounded memory (eviction is round-robin) and MinHash is 8-perm
  shingles; tune `dedup_capacity`/`dedup_jaccard` per corpus.
- Arrow IPC, WebDataset, WARC/WET, PDF/LaTeX, git, Wikimedia dumps are mapped
  by the discovery probe and tracked in `research/math_cards_ingest.json`.
