# WuBu Data Atlas

`data/atlas/atlas.json` is the single source of truth: domain -> curriculum stage
-> modality -> datasets with field mapping, quality tier and licence. `config/data_paths.json` maps every goal G1-G7 and every usable target in `config/usable_targets.json` to train and held-out evaluation data.

## Domains

| domain | modality | stages | datasets | media columns | val shard bytes |
| --- | --- | --- | --- | --- | --- |
| web_edu | text | 1 | 10 | - | 8192 |
| code | code | 2 | 12 | image:thumbnail, video:clips | 8192 |
| math | math | 1 | 8 | - | 8192 |
| synthetic_cot | reasoning_cot | 2 | 10 | - | 8192 |
| stem_books | text | 1 | 8 | - | 8192 |
| multilingual | text | 2 | 9 | audio:audio | 8192 |
| agent_tool | agent_tool | 2 | 11 | - | 8192 |
| sft_rlvr | text | 2 | 8 | - | 8192 |
| audio_speech | audio | 1 | 9 | audio:audio, audio:user_audio | 8192 |
| vision_rgb | image | 2 | 11 | image:image, image:images, image:thumbnail | 8192 |
| video_omni | video | 2 | 14 | image:thumbnail, video:video | 8192 |
| long_context | text | 2 | 11 | - | 8192 |
| knowledge_qa | knowledge | 3 | 8 | image:image | 8192 |

## Val shards

Each domain has a real streamed held-out shard under `data/val/atlas_<domain>.txt` with provenance in the matching `.json` sidecar.

## Multimodal columns

Every atlas entry records a `columns` list (name, modality, role, nested, codec, sampling_rate, physical_type, paths) classified from the datasets-server `/info` features and the Parquet footer.  The footer is read over an HTTP Range request (`scripts/parquet_media.py`), whose Thrift schema walker pops a nested group once all of its children (leaf or group) are consumed so sibling paths and `top_level` stay exact.  Image/audio/video bytes stay inline and paired with captions, transcripts, emotion labels and timestamps in row order: label and timestamp columns are emitted as scalar `MOD_TEXT` frames, and `columns_summary` lists them in `pairing`.

Media seed entries (`Flickr30k`, `minds14`, `kinetics`) pin dataset coordinates only.  They carry `license: unknown` and `license_verified: false`; a licence is resolved from the Hub at stream time and is never hardcoded in the seed list.

`python3 scripts/stream_omni_parquet.py --atlas data/atlas/atlas.json --atlas-domains audio_speech,vision_rgb,video_omni --limit 3` streams the real media bytes as WBOF frames (MOD_IMAGE/MOD_RAW_AUDIO/MOD_VIDEO) through the shared encoder-decoder. Video shards need `--max-row-bytes` raised above the base64 row size. Text-only goals still use `stream_parquet.py --atlas`, which skips media-only entries.

## Adaptive mixing (opt-in)

`scripts/stream_parquet.py --atlas data/atlas/atlas.json --goal G1` reads the atlas and routes a floored per-domain mixture. Add `--atlas-mix-state data/atlas/mix_state.json` and `--atlas-feedback <feedback.jsonl>` to update weights from per-domain held-out loss improvement per token; per-dataset offsets stay resumable. The live daemon keeps its current four-dataset mix until a matched-token A/B wins overall held-out BPC.

## Search crawl

`python3 scripts/hf_parquet_search.py` re-runs the per-domain/parquet crawl, enriches candidates (licence, gating, rows, schema, text field, last-modified, streamability), skips gated/non-permissive rows, dedups near-duplicates, decontaminates 13-grams against every `data/val/` shard and appends new arrivals to `docs/HF_PARQUET_CHANGELOG.md`.

## Code-cron

`python3 scripts/data_cron.py --print-cron` prints the weekly crawl and daily BPC table entries. `--daily-bpc` appends measured per-domain BPC from `obj/gate/domain_bpc.json` into `docs/NOW.md` and never estimates missing values.

Uncovered data paths after this build: 0. Kanban cards added: 0.
