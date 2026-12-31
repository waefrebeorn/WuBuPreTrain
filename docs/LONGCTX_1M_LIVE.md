# Live 1M-Context Paged-KV + 512K Streaming Output (Phase 11 Lane 3)

This lane wires the two-regime paged-KV recall module (Gate AG, `wubu_kv_recall`)
and the hierarchical hyperbolic WuBuKVFS pager (`wubu_kvfs_pager`) into the live
`wubu_fast` binary, adds bounded-RAM 512K streaming generation, and ships a
live long-context benchmark runner plus a measured KV-bytes/token vs. recall
curve generator.

No version suffix, manifold constant, or hyperparameter is baked in: every
threshold, page size, quantization mode, needle count, context length and ring
depth is a CLI/config value.

## What is wired into `wubu_fast`

| Mode | Flags | Implementation |
| --- | --- | --- |
| Gate AG two-regime recall | `--kv-recall-bench` `[--kvfs-dir D] [--kv-recall-quant ...] [--kv-recall-probe-bytes N] [--kv-recall-needles N] [--kv-recall-depth-buckets N] [--kv-recall-page-tokens N] [--kv-recall-window-tokens N] [--kv-recall-topk-pages N] [--kv-recall-heads N] [--kv-recall-retrieval-heads N]` | Runs `wubu_kv_recall_run` and emits the exact `KV_RECALL_GATE_JSON` Gate AG schema on stdout. |
| WuBuKVFS pager needle bench | `--kvfs-bench` `[--kvfs-bench-tokens N] [--kvfs-bench-needles N] [--kvfs-bench-topk K] [--kvfs-page-tokens N] [--kvfs-ram-pages N] [--kvfs-pager-quant int4\|int8\|fp16]` | Runs `wubu_kvfs_pager_bench_needle` up to `WUBU_KVFS_PAGER_MAX_CTX` (1,048,576) tokens and prints the pager telemetry JSON line, now including `bytes_per_token`, `needle_found`, `needle_payload_verified` and `resident_ram_bytes`. |
| Real-checkpoint pager round-trip | `--kvfs-ckpt-pager <ckpt.wubu>` `[--kvfs-page-tokens N] [--kvfs-ram-pages N] [--kvfs-pager-quant ...]` | Runs `wubu_kvfs_pager_runtime_hook`: loads a real `.wubu`, pages every layer's K/V block through the pager, flushes, reopens and verifies the round-trip. |
| 512K streaming generation | `--load <ckpt.wubu> --stream-gen` `[--max-gen N] [--tokens N] [--prompt S] [--output-ring-slots N]` | Uses `wubu_generate_stream` with a bounded `WuBuKVFSPager` output ring: each token is emitted to stdout immediately (no full-output buffer) and pushed into a ring capped at `--output-ring-slots`; `--max-gen` accepts up to `WUBU_KVFS_MAX_GEN_LIMIT` (524,288). |

`wubu_generate_stream` was implemented but previously unwired; this lane exposes
it through the CLI and verifies the bounded ring in `streaming_output`.

## Live long-context benchmark runner

`scripts/wubu_longctx_1m_live.py` (Make target `make eval-longctx-live`) emits a
`wubu.longctx_1m_live/1` JSON report:

1. **`checkpoint_niah_ruler`** — builds multi-needle NIAH / RULER-style byte
   haystacks, scores each needle's 4-way query with a real `.wubu` checkpoint
   through `wubu_fast --eval-logprobs`, and tests accuracy against the 25%
   chance baseline with a one-sided binomial test.  This is the unpaged probe:
   it feeds the whole prompt and never evicts or reloads a page.
2. **`checkpoint_niah_paged`** — the paged execution harness.  The haystack is
   split into `--paged-page-bytes` pages written to disk with CRC32 headers,
   only a pinned resident tail stays in RAM (`--paged-resident-frac`), and the
   rest are evicted.  Evicted needles are scored only after their page is
   retrieved and re-read from disk (`reloads`, `disk_reads`).  The report splits
   `resident_recall` from `evicted_paged_recall` and fails if paging never
   executed.  See [`LONGCTX_NIAH_RETRIEVAL.md`](LONGCTX_NIAH_RETRIEVAL.md) §5.
3. **`paged_kv_curve`** — sweeps `--kvfs-pager-quant` (int4/int8/fp16) and page
   size at the full 1,048,576-token window. Each point reports measured
   `bytes_per_token` (pager bytes written / haystack tokens), `top1_recall`,
   `topk_recall` and payload verification. This is the KV bytes/token vs. recall
   curve generator.
4. **`gate_ag`** — runs the live `--kv-recall-bench` and embeds the exact Gate AG
   report (metrics + fixtures).
5. **`streaming_output`** — runs `--stream-gen` against the same checkpoint and
   checks the emitted byte count and bounded ring (`ring_count <= ring_slots`,
   `ring_generated == requested`).
6. **`sniff`** (optional, `--with-sniff`) — runs the live D10/D11/D12 Gate S
   sniff suite on the same checkpoint. Each charge stays `CONFIRMED_WEAKNESS`
   unless the real checkpoint clears chance at `p < 0.05`.

The checkpoint is resolved like `scripts/wubu_sniff_tests.py`: explicit
`--checkpoint` -> newest `*.wubu` in `--checkpoints-dir` -> a short deterministic
`wubu_fast --train` run.

The runner writes `--out` atomically (temporary file + `os.replace`).

## Measured on this worktree (2026-12-27, CPU only)

Command:

```sh
python3 scripts/wubu_longctx_1m_live.py --bin ./wubu_fast \
  --checkpoint /tmp/lc_ckpt.wubu --out obj/gate/longctx_1m_live.json
```

Checkpoint: a 20-step `--scale tiny` checkpoint (`lc_ckpt.wubu`, sha256 `1a7c845b21482bc7`)
trained for a deterministic fixture, not a production model.

### Multi-needle NIAH / RULER (real checkpoint)

| Context bytes | Needles | Correct / queries | Accuracy | Chance | p (one-sided) | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 2,146 | 2 | 1 / 2 | 50.0% | 25.0% | 0.4375 | CONFIRMED_WEAKNESS |
| 8,290 | 2 | 1 / 2 | 50.0% | 25.0% | 0.4375 | CONFIRMED_WEAKNESS |
| **aggregate** | 4 | 2 / 4 | 50.0% | 25.0% | 0.2617 | **CONFIRMED_WEAKNESS** |

Unless a real trained checkpoint clears chance at `p < 0.05`, the long-context
recall claim is reported as `CONFIRMED_WEAKNESS` — never as a pass. This
section is the unpaged probe (full prompt through `--eval-logprobs`); the
previous `eval_scorecard` "evicted_paged" bucket was only a depth label and has
been removed.

### Paged NIAH execution harness (real checkpoint, real eviction + reload)

`--context-bytes 2048,8192 --needles 2 --paged-needle-depths 0.1,0.9
--paged-page-bytes 512 --paged-resident-frac 0.25 --paged-top-k 1`, with the
working-set override `--ctx-len 3840 --max-ctx 3840 --attn-window 3840`:

| Metric | Measured |
| --- | --- |
| pages written | 22 |
| evictions | 15 |
| reloads / disk_reads | 2 / 2 |
| bytes written / read | 10,612 / 1,040 |
| retrieval_hits / evicted | 2 / 2 |
| evicted_reload_confirmed | 2 / 2 |
| `resident_recall` | 0 / 2 (`0.0%`, `p = 1.0`) |
| `evicted_paged_recall` | 0 / 2 (`0.0%`, `p = 1.0`) |
| overall | 0 / 4 (`0.0%`, `p = 1.0`) |
| `paging_executed` | true |
| status | `CONFIRMED_WEAKNESS` |

### KV bytes/token vs. recall curve (1,048,576-token window, 16 needles)

| Quant | Page tokens | Bytes/token | top-1 recall | top-k recall | Payload verified | tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| int4 | 256 | 8.46875 | 1.0 | 1.0 | true | 2,335,226 |
| int8 | 256 | 8.50000 | 1.0 | 1.0 | true | 2,227,312 |
| fp16 | 256 | 16.53125 | 1.0 | 1.0 | true | 1,573,018 |

The page quantizer is adaptive per page (curvature-aware landmarks), so the
int4/int8 payload difference at this window is small. `bytes_per_token` is the
measured `io_write_bytes / haystack_tokens` from the pager stats; it is not an
analytic estimate. These are deterministic synthetic pager fixtures and do not
imply trained-checkpoint recall.

### Gate AG live two-regime paged-KV recall (1 MiB probe)

| Metric | Measured |
| --- | --- |
| evicted_paged_recall | 1.000 |
| resident_recall | 1.000 |
| depth_gap_pp | 0.00 |
| disk_reads | 3 |
| page_read_bytes / full_kv_bytes | 335872 / 1048576 |
| kv_bytes_ratio | 0.3203125 |
| paged_kv_bytes_per_token | 41.0 |
| retained_kv_bytes_per_token | 41.0 |
| salient_pages_retained | 1 |
| heldout_bpc_delta | -0.00161 |
| max_bn2 | 0.03760 |
| fixtures | corrupt/truncated page rejected, head split OK, cheat rejected, finite |

The recall module now exposes hyperbolic YaRN/NTK positional scaling plus
salience-preserving page/token retention; see
[`docs/LONGCTX_NIAH_RETRIEVAL.md`](LONGCTX_NIAH_RETRIEVAL.md) for the exact
retention ablation (`retained_kv_bytes_per_token` `38.5 -> 9.625` at a
32-token/page budget with recall held at 1.000) and the audit of the
`--eval-logprobs` context/positional-override bug that was fixed.

### 512K streaming output

| Requested | Emitted | Ring slots | Ring count | Ring generated | tok/s |
| --- | --- | --- | --- | --- | --- |
| 524,288 | 524,288 | 1,024 | 1,024 | 524,288 | 3,802.4 |

Streaming generation is bounded-memory: the ring holds at most `ring_slots`
tokens while `ring_generated` counts the full run.

### Live D10/D11/D12 sniff status

D10 (sycophancy), D11 (procedural overfitting) and D12 (meta-linguistic) remain
`CONFIRMED_WEAKNESS` in `research/devils_advocacy_docket.json` until a real
trained `.wubu` checkpoint clears chance at `p < 0.05` (one-sided binomial test
in `scripts/wubu_live_eval_gate.py` / `scripts/wubu_devils_advocate.py`). The
long-context runner's optional `--with-sniff` re-runs the same live suite on the
same checkpoint and applies the identical rule.

## Live staged context training and carry-eval (2026-12-30)

The live `wubu_fast` path now exposes the first stage of the 1M-context
design without touching `src/wubu_gpu_kernels.cu`:

- `--ctx-schedule L1,L2,...` ramps `cfg.ctx_len` across `--steps` while
  `attn_window` stays at its configured value. Stage lengths are CLI/config
  values, never compiled in. The schedule is parsed before the backend
  dispatch, applied per step on the CPU and device loops, and indexed by the
  resumed global step so a mid-ramp resume continues instead of shrinking back
  to stage 0 (CUDA owner note: the trainer allocates for the largest stage and
  each step passes its own `seq_len`; verify per-stage `seq_len` growth fits
  8 GB VRAM).
- `--max-ctx` caps the effective byte window in normal (non-patch) mode, and
  `ctx_len` validates up to `WUBU_KVFS_MAX_CTX_LIMIT` (1,048,576).
- `--eval-carry --eval-carry-tokens N` evaluates a held-out byte stream with
  recurrent state carried across the whole stream instead of the previous
  hard-coded 2,048-token budget.
- The long-range state is the existing O(1) `--delta-mem` (Gated DeltaNet-2,
  `--delta-rank R`); the paged-KV store is still a side harness.

`scripts/wubu_context_gain.py` measures a treatment checkpoint (long-range
state on) against a matched control on held-out 4-way retrieval and
carry-eval BPC across context lengths. On the 4L d128 H16 pilot (1,228,800
matched tokens, seed 4242) the treatment improved carry-eval BPC by
`-0.0170` from 128 to 1,024 tokens vs `-0.0067` for the control; retrieval
stayed at chance (`p >= 0.35`) and remains **CONFIRMED_WEAKNESS**. Memory is
O(1) in context length: 16,384 B delta state for the 4-layer R=8 model, peak
RSS flat at ~14.4 MB over 128-1,024 tokens. Full numbers, caveats and the
CUDA state-carry contract are in
[`USABLE_MODEL_DESIGN.md`](USABLE_MODEL_DESIGN.md) §1.6 and §6.3.

## Verification

```sh
make -j4 all && make -j4 fast
./scripts/check_all_headers.sh --json
python3 tests/test_longctx_live.py
./scripts/wubu_regression_eval.sh                # includes Gate AG + longctx fixtures
STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh
```

Targeted ASan/UBSan:

```sh
make -j4 test_kvfs_pager_san test_kv_recall_san
./test_kvfs_pager_san && ./test_kv_recall_san
make -j4 test_kvfs_pager_ubsan test_kv_recall_ubsan
./test_kvfs_pager_ubsan && ./test_kv_recall_ubsan
```
