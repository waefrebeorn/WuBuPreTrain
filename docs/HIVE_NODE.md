# WuBuHive Node — one loop for both trainers

`bash scripts/wubu_hive_node.sh --node NAME [--repo WaefreBeorn/WuBu-v0.01] [--once]`

Both machines run the exact same command: the RTX 5050 laptop (WuBuHermes,
8 GB VRAM, 96 GB RAM, Linux Mint) is the primary trainer and the cloud CPU
host is a helper that can sleep without losing work. Every cycle is
crash-safe because the hub (Hugging Face model repo, or a local directory for
tests) is the shared state.

## Cycle

1. **Pull main and rebuild.** The wrapper runs `git pull --ff-only origin main`
   and `make -j$(nproc) wubu-fast wubu_aether_outer` before each cycle. Use
   `--no-pull` / `--no-build` for offline or test runs.
2. **Fetch peers.** Everything under `peers/*/` is downloaded into the work
   directory. Both layouts are accepted without extra metadata:
   - Hermes: `peers/hermes/*.wubu` + `peers/hermes/wubu_val.txt` (no manifest).
   - grokbot: `peers/grokbot/wubu.wubu` + `peers/grokbot/manifest.json`.
   Any `*.wubu` checkpoint, `*val*.txt` validation file and optional
   `manifest.json` under `peers/<name>/` is picked up. When the manifest
   carries a `shards` list the checkpoint is fetched shard by shard instead:
   each shard is verified (bytes + SHA-256 leaf) before it is committed, the
   Merkle root and leaf proofs are checked, and the C11 verifier
   (`wubu_fast --shard-verify`) reassembles the file and checks the whole-file
   SHA-256. Already-verified shard files under `<work-dir>/peers/<name>/shards/`
   are reused across cycles, so an interrupted transfer only re-fetches the
   missing shards.
3. **Score every checkpoint on the union of all validation sets.** Distinct
   validation files (by SHA-256) are concatenated into `union_val.txt`; every
   checkpoint is scored with `wubu_fast --eval CKPT --val union_val.txt
   --val-domains ...` and per-domain BPC is reported next to the union BPC.
4. **Merge compatible peers.**
   - Same shape (same `n_layers|d_model|n_heads|d_ff|vocab_size|ctx_len|n_loops|...`
     signature): merged as DiLoCo deltas through `tools/gpu_cluster/outer.py`
     (`wubu_aether_outer`, base = best checkpoint, deltas = the other peers).
   - Different shapes: routed through `scripts/wubu_universal_merge.py` when
     that tool exists in the tree (skipped honestly otherwise).
   A merged checkpoint is adopted only if it strictly lowers union BPC.
5. **Continue training the best checkpoint.** The streaming corpus is the same
   Parquet mix the daemon uses (`hf_omni_catalog.stream_profile_specs("default")`,
   falling back to the daemon's four-basin default), streamed by
   `scripts/stream_parquet.py` (DRR scheduler, quality filter, dedup).
   Each node adds its own deterministic, bounded hash-slot row offset
   (`node_data_offset(NAME)`, overridable with `--data-offset`) to decorrelate
   the two machines' streams. Slots can collide and ranges can still overlap,
   so this is not a disjoint shard. `wubu_fast` runs with
   `--gpu-backend auto --physics-scale grow`; the
   growth ceiling `--scale-max-params` is derived from free VRAM reported by
   `nvidia-smi` when a GPU is present. Training does not override the resumed
   checkpoint's FFN activation, so SwiGLU checkpoints stay trainable on CUDA. A RAM-resident replay store is written
   under `/dev/shm` sized from `MemAvailable` (25% by default, capped at
   256 MiB, `--replay-fraction` / `--replay-cap-bytes` / `--replay-bytes`).
   Replay is built only from training data (`data/wubu_train.txt`); the union
   validation set is never replayed. When that corpus is missing and no
   `--train-file` is given, the cycle fails closed (exit 6) instead of
   writing a placeholder into the replay stream. With `--train-file` the
   stream is a direct `cat` of the file, so the RAM replay store is skipped.
   Matched-token CPU sweep from `mine.wubu` (`scripts/wubu_hive_lr_sweep.py`,
   raw log `docs/hive_lr_sweep_results.log`; 200 steps, batch 8, 204,800
   tokens, physics scaling off so params stay matched, seeds 42-44) compared
   `--lr 1e-4` against `8e-4` on held-out per-domain validation. Mean overall
   BPC was 2.1571 vs 2.1741 (delta 0.0170, paired t=6.55, 3/3 seeds better);
   per domain wubu 2.0131 vs 2.0704 (3/3), fineweb 2.4370 vs 2.4915 (3/3),
   hermes 2.0863 vs 2.0819 (0/3, +0.0044 worse). The default LR is `1e-4` in
   both the hive node and `wubu_daemon.sh`. The runtime chunk defaults (400
   steps, batch 16, `--physics-scale grow`) share that LR but use a different
   budget; this sweep isolates the LR effect at matched tokens and params.
   The CUDA device trainer runs AdamW and Muon natively. If the resumed
   checkpoint stored an optimizer it cannot run (Riemannian-Muon / MP-2S),
   the trainer hands the optimizer state over to AdamW deterministically
   (`wubu_model_convert_optimizer`, momentum buffers reset) instead of
   refusing the chunk. The requested trainer optimizer must match the model's
   optimizer after that handoff; mismatches and unknown optimizer targets fail
   closed, and CLI resume resets state against the loaded optimizer before
   applying the requested handoff. If a GPU training chunk still fails (for example an
   illegal memory access), the node logs the GPU error, retries the same chunk
   with `--gpu-backend cpu`, and records `gpu_fallback: true` plus
   `gpu_failure_hint` in `cycle_report.json`.
6. **Publish on verified improvement only.** After the chunk, the candidate is
   scored again on the same union. Only if its union BPC beats the previous
   best (`--min-bpc-delta`, default 0.0) does the node upload
   `peers/NAME/wubu.wubu` plus `peers/NAME/manifest.json` (BPC, per-domain
   BPC, shape, step, tokens, SHA-256, size, and the shard manifest fields
   below), the shards under `peers/NAME/shards/`, and
   `peers/NAME/wubu_val.txt`.

## Checkpoint shards

`wubu_fast` splits a checkpoint into fixed-size shards with a binary Merkle
tree built from the owner's WuBuCore math: SHA-256 (FIPS 180-4, bit-identical
to `WuBuCore/src/wubucore/wubusha256.c`) and the PennyChain Merkle scheme
(`sha256(left_hex || right_hex)`, odd nodes promote, empty roots to
`sha256("empty")`).

```bash
./wubu_fast --shard-split ckpt.wubu --shard-bytes 67108864 \
            --shard-dir shards/ --shard-manifest manifest.json
./wubu_fast --shard-verify manifest.json --shard-dir shards/ \
            --shard-out reassembled.wubu
```

- `--shard-bytes N` sets the fixed shard size (hive default 64 MiB, `0`
  disables shard publish/fetch). A training run with `--save out.wubu
  --shard-bytes N` also writes `out.wubu.shards/` and `out.wubu.shards.json`.
- `peers/<node>/manifest.json` gains `file_sha256`, `shard_bytes`,
  `shard_count`, `shard_merkle_root` and an ordered `shards` list. Each entry
  carries `index`, `name`, `key` (`peers/<node>/shards/<name>`), `bytes`,
  `sha256` (the leaf) and the Merkle `proof` (sibling `side`/`hash` steps).
- Every check fails closed: a corrupt or missing shard, an invalid proof, a
  bad Merkle root, or a reassembled whole-file SHA that differs from the
  unsharded manifest stops the checkpoint from entering the cycle.
- The shard code is host-side file I/O, so the CPU and CUDA training paths
  share it unchanged; the checkpoint format is untouched.

## Hub access, token, and uploads

- `--local-dir DIR` (or `WUBU_HIVE_LOCAL_DIR`): use a local directory in place
  of Hugging Face. Nothing is uploaded. This is how the tests run.
- Otherwise the repo comes from `--repo`, then `WUBU_HF_REPO`, then the
  single-line config data file `config/hive_hub_repo` (kept out of code so
  timeless gates stay clean).
- `huggingface_hub` is used for listing/downloading/uploading when installed.
- Without `huggingface_hub`, the script speaks the Hub API directly with
  stdlib `urllib`: files under 1 MiB use the base64 NDJSON commit endpoint;
  larger files use the Git-LFS batch upload (`POST
  /<repo>.git/info/lfs/objects/batch`, PUT to the returned action) followed by
  an `lfsFile` NDJSON commit.
- The token is read only from `HF_TOKEN` or `~/.cache/huggingface/token`,
  fresh at call time, never logged.

## Loop and flags

```bash
# One cycle (cron / systemd timer / manual):
bash scripts/wubu_hive_node.sh --node hermes --once

# Continuous loop, 30s between cycles:
bash scripts/wubu_hive_node.sh --node grokbot --repo WaefreBeorn/WuBu-v0.01
```

Wrapper flags: `--node NAME`, `--repo OWNER/REPO`, `--once`,
`--interval SEC`, `--no-pull`, `--no-build`, `--local-dir DIR`.
All other flags go to `scripts/wubu_hive_node.py`: `--no-train`,
`--no-publish`, `--no-merge`, `--steps`, `--batch`, `--workers`, `--lr`,
`--seed`, `--max-bytes`, `--gpu-backend`, `--physics-scale`,
`--scale-check-every`, `--scale-max-params`, `--data-offset`,
`--replay-fraction`, `--replay-cap-bytes`, `--min-bpc-delta`,
`--doremi-weights PATH`, `--shard-bytes N`.

Per-cycle telemetry lands in `<work-dir>/cycle_report.json` (default
`checkpoints/hive/cycle_report.json`) and the training log in
`<work-dir>/train_<node>.log`.

## Tests

```bash
python3 -m unittest tests.test_wubu_hive_node -v
```

The suite uses a temporary local directory in place of Hugging Face (no
uploads): it checks both peer layouts, validation-union dedup, eval parsing,
best-checkpoint selection, same-shape DiLoCo merge through
`wubu_aether_outer`, non-improvement suppression, publish manifest contents,
per-node offsets, replay-store sizing, and the `--once` shell wrapper.
