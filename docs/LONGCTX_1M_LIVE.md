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
   chance baseline with a one-sided binomial test.
2. **`paged_kv_curve`** — sweeps `--kvfs-pager-quant` (int4/int8/fp16) and page
   size at the full 1,048,576-token window. Each point reports measured
   `bytes_per_token` (pager bytes written / haystack tokens), `top1_recall`,
   `topk_recall` and payload verification. This is the KV bytes/token vs. recall
   curve generator.
3. **`gate_ag`** — runs the live `--kv-recall-bench` and embeds the exact Gate AG
   report (metrics + fixtures).
4. **`streaming_output`** — runs `--stream-gen` against the same checkpoint and
   checks the emitted byte count and bounded ring (`ring_count <= ring_slots`,
   `ring_generated == requested`).
5. **`sniff`** (optional, `--with-sniff`) — runs the live D10/D11/D12 Gate S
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
recall claim is reported as `CONFIRMED_WEAKNESS` — never as a pass.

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
