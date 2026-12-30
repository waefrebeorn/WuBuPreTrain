# WuBu GPU Launch Readiness

Status date: 2026-12-27 · branch `feat/phase9-l3-gpu-readiness` (off `ca71960`)

This document is the launch checklist for live GPU pretraining (AetherHub
free pools) and the external Qwen2.5-0.5B / Qwen3-0.6B / Gemma 4 E4B
comparison. It records what was verified on this box, how to reproduce it, and
what is still honestly blocked.

---

## 1. One-command pre-flight

```bash
./scripts/wubu_launch_preflight.sh          # human summary, exits 0 only if all pass
./scripts/wubu_launch_preflight.sh --json    # machine-readable report on stdout
make -j4 all && make -j4 fast
./scripts/check_all_headers.sh --json
```

The pre-flight validates, in one deterministic run:

| Check | Pass condition |
|---|---|
| `wubu_fast_build` | `make -j4 fast` succeeds with `-Werror` and `./wubu_fast` is executable |
| `warm_start_load` | checkpoint header step/tokens/best BPC match the `--eval` load, `0 newly initialized`, zero NaN/Inf, finite `max_bn2` |
| `smoke_train` | 10-step CPU resume from a `/tmp` copy; val BPC strictly drops; saved step/tokens advance exactly; `best_val_bpc` never regresses |
| `parquet_stream` | the four-dataset mix emits at least one row from every source |
| `aetherhub_cli` | isolated `/workspace/.venvs/wubu-gpu/bin/aetherhub --version` and `doctor --json` return `ok: true` |

Useful knobs: `--checkpoint PATH`, `--venv DIR`, `--steps N`, `--seed N`,
`--stream-bytes N`, `--skip-build`, `--skip-smoke`, `--skip-stream`,
`--out PATH` (atomic JSON report). The source checkpoint is copied into `/tmp`
first and is never mutated in place.

`scripts/wubu_gpu_full_send.sh preflight --deep` runs the same pre-flight inside
the AetherHub orchestrator and records its result in the `launch_preflight_deep`
check.

The pre-flight exits non-zero on any failure and prints the failing check name
plus a truncated error tail.

---

## 2. Warm-start checkpoint compatibility (verified)

Source checkpoint: `/workspace/WuBuPreTrain/checkpoints/wubu.wubu` (the
worktree keeps checkpoints gitignored; the pre-flight falls back to the
sibling main tree when `checkpoints/wubu.wubu` is absent).

| Field | Value |
|---|---|
| Format | `WUBUWUBU` self-describing, 133 KV entries, 360 tensor descriptors |
| Model | 4 layers, d=128, H=16, ff=256, ctx=128 (1,201,224 params) |
| Step | 42356 |
| Tokens seen | 86,693,888 |
| best_val_bpc (stored) | 3.5687 |
| last_train_loss (stored) | 1.3236 |
| Load result | `loaded 112/112 tensors, 0 newly initialized` |
| Eval `max_bn2` | 0.7632 (finite, no NaN) |

Resume continuity verified on the current `wubu_fast`:

```
[WuBu] Resumed ... at step=42356 tokens=86693888 best_bpc=3.5687
10-step smoke: step 42356 -> 42366, tokens 86693888 -> 86699008 (+5120)
val BPC: 2.4052 -> 2.0332 (strict drop), saved best_val_bpc = 2.0332
```

The smoke train writes to a `/tmp` copy; `checkpoints/wubu.wubu` is untouched.

---

## 3. HF Parquet streaming pipeline (audited and hardened)

Target mix (weights are data, overridable via `--mix-spec` / `loop_config.json`):

| Dataset | Config | Split | Field | Weight |
|---|---|---|---|---|
| `HuggingFaceFW/fineweb-edu` | `default` | `train` | `text` | 0.40 |
| `PleIAs/SYNTH` | `default` | `train` | `query` | 0.25 |
| `codeparrot/codeparrot-clean` | `default` | `train` | `content` | 0.20 |
| `open-r1/OpenR1-Math-220k` | `default` | `train` | `problem` | 0.15 |

Fixes made in this lane:

- `research/hf_parquet_mega_2000.json` listed non-text columns for two of the
  four datasets (`PleIAs/SYNTH` -> `synth_id`, `open-r1/OpenR1-Math-220k` ->
  `content`). Both are corrected to the real text columns (`query`, `problem`),
  so `--mega-stage` slices stream prose instead of IDs or empty text.
- `scripts/stream_parquet.py` now retries a failing source (`--source-retries`,
  default 3) with full-jitter backoff before dropping it, records the error
  text in `error_messages` (and in `--shard-stats-file`), and prints a clear
  "all sources failed" error instead of silently ending the stream.
- `scripts/wubu_daemon.sh` no longer loops silently on `stream_retry`: it
  captures the stream stderr tail into the sitrep `note`, tracks a consecutive
  retry streak, and applies capped exponential backoff (5s, 10s, ... 120s).
  A healthy chunk resets the streak.
- `tools/gpu_full_send/remote_bootstrap.sh` retries the stream+train pipeline
  (`--stream-retries`, default 3) and records `returncode` + `attempts` in
  `bootstrap_result.json`, defaults to resuming `checkpoints/wubu.wubu` when
  present, and no longer aborts before writing the result file.

---

## 4. Exact launch checklist

```bash
# 0. Build + gates
make clean && make -j4 all && make -j4 fast
./scripts/check_all_headers.sh --json
./scripts/wubu_launch_preflight.sh

# 1. Health check + plan
./scripts/wubu_gpu_full_send.sh doctor
./scripts/wubu_gpu_full_send.sh plan

# 2. Build the deterministic source bundle
./scripts/wubu_gpu_full_send.sh bundle

# 3. Provider auth (required before --live; see docs/WUBU_GPU_FULL_SEND.md §5)
/workspace/.venvs/wubu-gpu/bin/aetherhub doctor --json
#   modelscope / radeon / kaggle / colab — log in the pool you intend to use

# 4. Hard validation gate + stamp (commit-bound)
./scripts/wubu_gpu_full_send.sh preflight --run-gate --deep

# 5. Dry-run, then live
./scripts/wubu_gpu_full_send.sh launch --dry-run
./scripts/wubu_gpu_full_send.sh launch --live
```

On the free node, `remote_bootstrap.sh` builds `wubu_fast`, runs the sanity
check, and streams the Parquet mix. To sweep the full curriculum:

```bash
bash remote_bootstrap.sh --steps 500 --batch 16 --workers 4 --scale base \
  --resume checkpoints/wubu.wubu --save checkpoints/wubu.wubu
```

External comparison (Qwen2.5-0.5B / Qwen3-0.6B / Gemma 4 E4B) is driven by
`scripts/wubu_qwen_eval.py` and `scripts/wubu_leaderboard_eval.py` on the same
val files; both are invoked on checkpoints, so they are unaffected by the
streaming changes.

---

## 5. Honest status

Verified on this box:

- `make -j4 all` + `make -j4 fast`: clean under `-Werror`.
- `./scripts/check_all_headers.sh --json`: all 45 public headers compile
  standalone and in one TU.
- `./scripts/wubu_launch_preflight.sh`: all 5 checks pass.
- Warm-start load from the live checkpoint: 112/112 tensors, 0 newly
  initialized, zero NaN, exact step/tokens/BPC continuity.
- 10-step CPU smoke train: val BPC drops and the saved checkpoint advances
  step/tokens exactly.
- All four HF Parquet sources stream live bytes from `datasets-server`.
- AetherHub CLI 0.2.8 in `/workspace/.venvs/wubu-gpu` runs and `doctor` is
  `ok: true`.
- `tools/gpu_full_send/remote_executor.py` implements the real AetherHub
  notebook-gateway lifecycle against a fake local server (Gate DB): allocate →
  upload bundle+resume → run bootstrap → poll → fetch checkpoint → release.
  `launch --live` fails closed when no working executor exists and no longer
  reports `launched` without a remote run.

Still open / requires operator action:

- **Provider auth is unconfigured** (`modelscope`, `radeon`, `kaggle`, `colab`
  all report `unconfigured`). `launch --live` will refuse until at least one
  pool is authenticated.
- **GPU capability is a standalone backend build, not a GPU-wired `wubu_fast`.**
  `make wubu_gpu` (auto-detects `nvcc`/`hipcc`, CPU fallback) builds
  `libwubu_gpu.a` + `test_wubu_gpu_backend` and `remote_bootstrap.sh` now finds
  it, but the CLI binary is still compiled without `WUBU_USE_CUDA`/`WUBU_USE_HIP`,
  so `wubu_fast --gpu-backend auto` resolves to `cpu-fallback` on the node.
  Wiring the device TU into the CLI is a follow-up; no live GPU run has been
  performed. See [`docs/GPU_AND_DORY_READINESS.md`](GPU_AND_DORY_READINESS.md).
- **No Triton kernels** exist in this tree; the comparison scripts depend only
  on `wubu_fast` inference/training.
- **Device math is host-parity gated, but still uncompiled for CUDA/HIP.**
  `src/wubu_gpu_kernel_math.h` is shared by `wubu_gpu_kernels.cu` and `.hip` and
  is gated against the CPU reference by `test_wubu_gpu_kernel_parity` /
  `make eval-gpu-kernel-parity` (71 cases, `worst_max_abs=9.537e-07`,
  `worst_snr=129.27 dB`; gates `<1e-6` and `>=60 dB`). No `nvcc`/`hipcc` was
  available on this host, so the device launchers were not compiled and no
  device launch occurred. See [`docs/GPU_KERNEL_PARITY.md`](GPU_KERNEL_PARITY.md).
  The GPU model train step's AdamW (`beta2=0.999`, no weight decay/Muon) is a
  `CONFIRMED_WEAKNESS` against the production optimizer (`beta2=0.95`).
- **Validation stamp** is written only after `preflight --run-gate` passes for
  the current commit; `launch --live` enforces it.
- The `checkpoints/wubu.wubu` artifact is gitignored and not part of the
  bundle; resume requires either a synced handoff or a checkpoint present on
  the node.

---

## 6. Related files

- `scripts/wubu_launch_preflight.sh` — one-command launch pre-flight.
- `scripts/wubu_gpu_full_send.sh` — AetherHub wrapper; dry-run reports
  `launch_readiness`.
- `tools/gpu_full_send/orchestrator.py` — `preflight --deep` runs the launch
  pre-flight; adds `wubu_fast_binary` / `launch_preflight_script` checks.
- `tools/gpu_full_send/remote_executor.py` — real notebook-gateway executor
  (allocate, upload, run, poll, fetch, always release; fails closed).
- `tools/gpu_full_send/aetherhub_session.py` — AetherHub-venv allocator/release
  helper using the installed AetherHub provider adapters.
- `scripts/stream_parquet.py` — per-source retries + error reporting.
- `scripts/wubu_daemon.sh` — visible `stream_retry` with backoff.
- `tools/gpu_full_send/remote_bootstrap.sh` — retrying stream+train, default
  resume from `checkpoints/wubu.wubu`.
- `docs/WUBU_GPU_FULL_SEND.md` — AetherHub toolset runbook.
