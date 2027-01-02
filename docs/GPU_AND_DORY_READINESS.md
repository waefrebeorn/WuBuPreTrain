# GPU / AetherHub & Dory2.0 4B Mother-Seed Streaming Readiness

Status date: 2026-12-27 · branch `feat/phase20-l2-gpu-dory-readiness` (base `76f736d`)

This lane hardens the live GPU pretraining path, the free-GPU AetherHub pool
dispatch, and the streaming Dory2.0 4B mother-seed graft so a real launch
(and checkpoint handoff back to the C11 CPU `wubu_fast`) is not blocked by
broken builds, missing CLI flags, or schema mismatches.

Everything below was **verified offline / on CPU on this host**. No live GPU
run was performed: this box has no `nvcc`/`hipcc` toolchain and none of the
AetherHub pools are authenticated. That status is stated honestly rather than
implied.

---

## 1. Environment checks (verified on this host)

| Item | Verified value |
|---|---|
| `nvcc` / `hipcc` | **not installed** → `scripts/build_wubu_gpu.sh --mode auto` selects `cpu` |
| AetherHub CLI | `/workspace/.venvs/wubu-gpu/bin/aetherhub` (executable), `--version` → `aetherhub 0.2.8` |
| `aetherhub doctor --json` | `ok: true`, `platform: linux`, `install_mode: wheel/site-packages`, `python: 3.13.5` |
| AetherHub pool auth | `modelscope`, `radeon`, `kaggle`, `colab` all report `unconfigured` |
| AetherHub data root | `~/.aetherhub` (writable), server `http://127.0.0.1:18090` (not running) |
| Warm-start checkpoint | `/workspace/WuBuPreTrain/checkpoints/wubu.wubu` (sibling tree, gitignored) |
| Python venv | `/workspace/.venvs/wubu-gpu/bin/python` |

### The `import aetherhub` quirk

The upstream **distribution** is named `aetherhub`, but the wheel does **not**
install an importable top-level `aetherhub` package. It installs:

- the console entry point `aetherhub = desktop:main` (that is the CLI), and
- top-level modules `desktop`, `providers`, `compute_status`, `mcp_server`,
  `compute`, `kaggle`, `colab_cli`, `amd_oneclick_sdk`, `aetherhub_paths`,
  `aetherhub_assets`.

So `python -c "import aetherhub"` raises `ModuleNotFoundError: No module named
'aetherhub'` — that is expected, not a broken install. All WuBu tooling talks
to AetherHub through the **CLI binary** (`tools/gpu_full_send/orchestrator.py`
`discover_aetherhub()` → `AetherHubAdapter`), never through a Python import.
`tests/test_wubu_gpu_orchestrator.py` asserts both the CLI works and the
import quirk stays as expected.

```bash
/workspace/.venvs/wubu-gpu/bin/aetherhub --version
/workspace/.venvs/wubu-gpu/bin/aetherhub doctor --json
python3 -c 'from tools.gpu_full_send import orchestrator; print(orchestrator.discover_aetherhub())'
python3 -c 'import importlib.metadata as m; print(m.version("aetherhub"))'
```

---

## 2. Verified offline / CPU gate commands

Run from the worktree root. Every command below was executed and passed.

```bash
make -j4 wubu_fast
make wubu_gpu                                  # auto -> cpu fallback on this host
./scripts/build_wubu_gpu.sh --mode cpu --san   # ASan+UBSan standalone lib + parity harness
./scripts/check_all_headers.sh                 # 55 public headers, standalone + combined TU

make -j4 test_wubu_gpu_backend test_aether_sync test_dory_mother_seed test_mother_seed_live
./test_wubu_gpu_backend
./test_aether_sync
./test_dory_mother_seed
./test_mother_seed_live

make -j4 test_wubu_gpu_backend_san test_aether_sync_san \
        test_dory_mother_seed_san test_mother_seed_live_san
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_wubu_gpu_backend_san
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_aether_sync_san
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_dory_mother_seed_san
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_mother_seed_live_san

python3 scripts/wubu_aether_sync_gate.py --self-test
python3 scripts/wubu_aether_sync_gate.py --binary ./test_aether_sync \
  --curator scripts/wubu_omni_curator_pipeline.py --sniff scripts/wubu_sniff_tests.py
python3 scripts/wubu_dory_live_graft.py --self-test
python3 scripts/wubu_dory_ripper.py --offline-self-test
python3 tests/test_wubu_gpu_orchestrator.py      # 34 tests
./scripts/wubu_gpu_full_send.sh --dry-run
```

Observed results on this host:

| Check | Result |
|---|---|
| `make -j4 wubu_fast` | clean under `-Werror` |
| `make wubu_gpu` | `[wubu-gpu] mode=cpu`, parity `worst_max_abs=0.0`, `test_wubu_gpu_backend: ALL PASS` |
| `./scripts/check_all_headers.sh` | PASS — 55 headers standalone + one combined TU |
| `test_wubu_gpu_backend` | ALL PASS (parity, dispatch step, benchmark) |
| `test_aether_sync` | 16 passed, 0 failed (`wubu.aether_sync_gate_report/1`) |
| `test_dory_mother_seed` | 84 passed, 0 failed |
| `test_mother_seed_live` | 46 passed, 0 failed (`bpc_drop=0.1460`, `max_bn2=0.7225`) |
| `test_*_san` (4 suites) | all exit 0, zero leaks / zero UB |
| `wubu_aether_sync_gate.py --self-test` | `passed: true`, `wubu.aether_sync.self_test/1` |
| `wubu_aether_sync_gate.py` full | `passed: true`, `violations: []` |
| `wubu_dory_live_graft.py --self-test` | `PASS blocks=4 rows=256 bpc_drop=0.3496 max_bn2=0.7225` |
| `wubu_dory_ripper.py --offline-self-test` | PASS (default `--out` now creates its parent dir) |
| `test_wubu_gpu_orchestrator.py` | 34 tests OK |
| `wubu_gpu_full_send.sh --dry-run` | `ok: true`, 5-pool manifest, validation gate refuses unvalidated live launch, 0 secret leaks |

---

## 3. Fixes made in this lane

| File | Fix |
|---|---|
| `src/wubu_gpu_backend.c` | Guarded `wubu_gpu_model_train_step` + `gpu_model_adamw_step` with `#if !defined(WUBU_GPU_STANDALONE)` so the standalone `libwubu_gpu.a` no longer has an unresolved `wubu_seq_forward_backward` reference. Production `wubu_fast` builds unchanged. |
| `scripts/build_wubu_gpu.sh` | Downloads standalone backend with `-DWUBU_GPU_STANDALONE`; `--mode cpu` and `--mode cpu --san` now link and pass; host helper TUs are resolved by T-definition from src/*.c compiled with archive-identical flags (COMMON_C/OPT_C/BACKEND_DEFS). Link-check fails closed when the device object leaves no `wubu_*` host symbols; shared predicate in `scripts/wubu_gpu_link_check.sh` (standalone `--self-test`, regression gate EH in `tests/test_gpu_link_gate.sh`), trunk trigger/refusal in `scripts/wubu_gpu_trunk_gate.sh`. |
| `Makefile` | Added `wubu_gpu` target (`WUBU_GPU_MODE ?= auto`) so `tools/gpu_full_send/remote_bootstrap.sh` finds a real GPU target instead of falling through. |
| `scripts/wubu_dory_ripper.py` | `ensure_parent_dir()` for `--out`; `--offline-self-test` / `--live-probe` no longer fail when `checkpoints/` does not exist, and a pre-existing output checkpoint is no longer deleted by the self-test. |
| `scripts/wubu_aether_sync_gate.py` | Added `--self-test` (offline evaluator + planted-failure contract test, no C binary/curator needed). |
| `docs/GPU_LAUNCH_READINESS.md` | Corrected the stale "no GPU target" note. |

---

## 4. Live checks performed (network; no GPU)

The Dory2.0 HTTP-Range path was exercised against the real
`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` repo (OpenMDW 1.1):

```bash
python3 scripts/wubu_dory_ripper.py --live-probe --rows 8 \
  --out /tmp/wubu_dory_live_probe.wubu
python3 scripts/wubu_dory_live_graft.py --live --rows 8 --block-rows 4 \
  --steps 4 --batch 2 --out /tmp/dory_live_probe.json
```

Measured:

- `--live-probe`: PASS — 5 HTTP Range requests, `161368` bytes fetched,
  `model.embed_tokens.weight` slice `[8, 3072]` BF16, projection `max_bn2=0.7225`.
- `--live`: PASS — streamed `2` blocks / `8` rows, C graft `max_bn2=0.7225`,
  `reload_exact=1` (`[wubu_load] loaded 28/28 tensors, 0 newly initialized`),
  `bpc_drop=0.0` at 4 steps (budget too small to claim any held-out drop; this
  proves streaming + closure + reload only).
- The earlier 64-row / 40-step probe recorded `bpc_drop=0.018` (streaming proof,
  not a quality claim).

These are **HTTP-Range streaming probes**, not GPU training runs.

---

## 5. Checkpoint round-trip back to C11 CPU `wubu_fast`

A Dory-shaped embedding slice absorbed by `wubu_fast --absorb-mother-seed` and
reloaded by `wubu_fast --eval`:

```bash
# (slice written via scripts/wubu_dory_live_graft.write_bf16_safetensors)
./wubu_fast --absorb-mother-seed /tmp/dory_roundtrip_slice.safetensors \
  --scale tiny --save /tmp/dory_roundtrip.wubu
./wubu_fast --eval /tmp/dory_roundtrip.wubu --val /tmp/dory_roundtrip_val.txt
```

Observed:

```
[WuBu mother-seed] absorbed=1 rows=32 ... cos_corr_min=1.0000 max_bn2=0.7225
[WuBu mother-seed] saved /tmp/dory_roundtrip.wubu
[wubu_load] /tmp/dory_roundtrip.wubu: loaded 28/28 tensors, 0 newly initialized
OVERALL val (4032 tok): ... max_bn2=0.52765
```

The C suites `test_dory_mother_seed` (`.wubu` 0.00e+00 logits parity) and
`test_mother_seed_live` (`reload_exact=true`) cover the same round-trip.

---

## 5b. CUDA T4 probe repair (`swarm-l114`)

The real Colab T4 probe failed during link, before the model probe ran:

| Before | After |
|---|---|
| `undefined reference to wubu_adamw_config_default()` from the standalone CUDA link | `wubu_adamw_config_default()` is a header-inline helper shared by C and CUDA translation units |
| Probe compared host parameters before calling `wubu_gpu_trainer_sync()` | Probe syncs device weights first, then checks parameter parity and host finiteness |
| Streaming loop read the ring once and never refilled it; `stream_bytes` counted only the initial read | Ring refills per step, wraps safely, and reports cumulative bytes actually read |
| `backend=cuda` was hardcoded; a requested ROCm run could fall back to CUDA/CPU | Backend telemetry is dynamic, and bootstrap/CLI reject unsupported ROCm device training explicitly |
| `finite` was set unconditionally after a successful step | A device scan checks parameter finiteness before reporting it |
| GPU loop dropped `weight_decay`, LR schedule, `batch`/`grad_accum`, and reported zero curvatures | AdamW weight decay, all shared LR schedules, multi-window gradient accumulation, and learned curvature readback are wired; unhandled options fail closed |

The lane runner retests the committed revision on a real T4; this CPU-only
host has no `nvcc`/GPU. The pass criteria are unchanged: on-device training,
CPU parity, and faster-than-CPU tokens/s.

---

## 6. Honest readiness status

| Area | Status |
|---|---|
| C11 CPU build (`make all`, `make fast`) | verified clean under `-Werror` |
| GPU backend standalone lib + parity harness (`make wubu_gpu`) | verified CPU fallback; CUDA/HIP device TU compiles only where SDK exists |
| CUDA / HIP device kernels (`src/wubu_gpu_kernels.cu` / `.hip`) | present; **not compiled or run on this host** (no `nvcc`/`hipcc`) |
| AetherHub CLI | runnable, `doctor --json` ok |
| AetherHub pool auth | `unconfigured` → `launch --live` refuses (by design) |
| Validation-stamp gate | verified refuses unvalidated live launches |
| Dory2.0 HTTP-Range streaming | verified live (small slice) |
| Dory mother-seed graft + checkpoint reload | verified offline + live small-slice |
| **Live GPU pretraining** | **NOT RUN** — no authenticated free-GPU pool and no GPU SDK on this host |

To launch when ready (operator action, no secrets in argv/env logs):

```bash
# 1. Build + offline gates
make clean && make -j4 all && make -j4 fast
make wubu_gpu
./scripts/check_all_headers.sh
./scripts/wubu_gpu_full_send.sh --dry-run

# 2. Authenticate at least one pool through the isolated CLI (never echo tokens)
/workspace/.venvs/wubu-gpu/bin/aetherhub doctor --json
/workspace/.venvs/wubu-gpu/bin/aetherhub auth radeon --start     # or kaggle / colab / modelscope

# 3. Full validation gate for the current commit, then dry-run + live
./scripts/wubu_gpu_full_send.sh preflight --run-gate --deep
./scripts/wubu_gpu_full_send.sh launch --dry-run
./scripts/wubu_gpu_full_send.sh launch --live
```

Note: `wubu_fast` itself is compiled without `WUBU_USE_CUDA`/`WUBU_USE_HIP`;
on a GPU node the standalone `libwubu_gpu.a` + `test_wubu_gpu_backend` device
parity harness is built by `make wubu_gpu`, and the node's `wubu_fast` runs the
CPU path with `--gpu-backend auto` resolving to `cpu-fallback` unless the
device TU is compiled into the CLI. Claim only what the build logs prove.

---

## 7. Related files

- `scripts/build_wubu_gpu.sh` — standalone GPU backend build (auto/cpu/cuda/hip, `--san`).
- `src/wubu_gpu_backend.c` / `src/wubu_gpu_backend.h` — pure-C11 GPU dispatch ABI.
- `src/wubu_gpu_kernels.cu` / `src/wubu_gpu_kernels.hip` — CUDA / ROCm device kernels.
- `scripts/wubu_gpu_full_send.sh` — venv-aware AetherHub wrapper + strict `--dry-run`.
- `tools/gpu_full_send/orchestrator.py` — 5-pool failover, validation-stamp gate, dispatch.
- `tools/gpu_full_send/remote_bootstrap.sh` — on-node build + sanity + Parquet stream.
- `scripts/wubu_aether_sync_gate.py` — Gate AE sync + curation contract (`--self-test`).
- `scripts/wubu_dory_live_graft.py` — streaming Dory2.0 mother-seed graft driver.
- `scripts/wubu_dory_ripper.py` — zero-download HTTP-Range Dory2.0 slice ripper.
- `docs/DORY_MOTHER_SEED_LIVE.md`, `docs/WUBU_GPU_FULL_SEND.md`, `docs/GPU_LAUNCH_READINESS.md`.
