# WuBu GPU Full Send — Free-GPU AetherHub Toolset

Operator runbook for launching, syncing, resuming, and failing over WuBu
training across AetherHub's free cloud GPU pools: ModelScope AMD (192 GB),
Radeon Cloud (48 GB), Kaggle Dual T4 (30 GB), ModelScope NVIDIA A10 (24 GB),
and Google Colab T4 (15 GB, plus L4/A100/H100/G4 on Pro/Ultra).

Everything in this toolset is stdlib-only Python + bash, uses timeless names,
keeps credentials out of the repo, and enforces a zero-spend circuit breaker
and a hard validation preflight gate before any `--live` launch.

---

## 1. Architecture

```
  scripts/wubu_gpu_full_send.sh          (activates /workspace/.venvs/wubu-gpu)
            │
            ▼
  tools/gpu_full_send/orchestrator.py    (status · doctor · plan · bundle ·
            │                             preflight · launch · sync · failover · release)
            ├── provider_registry.py     five free pools, VRAM/vendor/session/idle policy,
            │                            auto-grab retry policy, $0.00 circuit breaker
            ├── bundle.py                deterministic .tar.gz + SHA-256 manifest
            │   └── remote_bootstrap.sh  runs on the free node: backend detect → build →
            │                            sanity check → stream HF Parquet training
            ├── checkpoint_bridge.py     atomic .wubu + sitrep.json publish/verify/resume
            ├── remote_executor.py       real notebook-gateway executor: allocate → upload
            │                            bundle+resume → run bootstrap → poll → fetch
            │                            checkpoint → always release (fails closed)
            ├── us_gpu_executor.py       USA executor for kaggle_dual_t4 (kaggle CLI
            │                            private GPU kernel) and colab_t4 (AetherHub
            │                            compute/colab + colab_runtime helpers)
            ├── us_colab_session.py      helper run under the AetherHub venv: allocates a
            │                            Colab T4 runtime, moves files via the runtime
            │                            proxy, runs scripts, and unassigns
            ├── aetherhub_session.py     helper run under the AetherHub venv: allocates a
            │                            free session via AetherHub's provider adapters
            └── AetherHubAdapter         wraps /workspace/.venvs/wubu-gpu/bin/aetherhub

  Free GPU node (ephemeral)
     bash remote_bootstrap.sh --steps 500 --batch 16 --workers 4 --scale base
       → make wubu-fast (+ GPU target if the repo provides one)
       → sanity training check
       → python3 scripts/stream_parquet.py --mega-catalog research/hf_parquet_mega_2000.json \
           | ./wubu_fast --stream-stdin --resume <ckpt> --save <ckpt> --save-opt ...
```

Failover order is VRAM-descending: `modelscope_amd` (192 GB) → `radeon_cloud`
(48 GB) → `kaggle_dual_t4` (30 GB) → `modelscope_nvidia_a10` (24 GB) →
`colab_t4` (15 GB).

---

## 2. What was verified live on this box

These facts were verified by running the commands, not assumed:

- Isolated virtualenv created at `/workspace/.venvs/wubu-gpu` (Python 3.13.5).
- `pip install "aetherhub[kaggle,colab,radeon]"` installed **aetherhub 0.2.8**
  with optional deps `kaggle`, `google-colab-cli`, `amd-oneclick-sdk`.
- `aetherhub --version` prints `aetherhub 0.2.8`.
- `aetherhub --help` exposes subcommands:
  `up, desktop, serve, open, status, stop, login, doctor, auth, pair,
  sync-export, sync-import`, and auth targets `modelscope`, `radeon`, `colab`,
  `kaggle` (plus `--token-stdin/--token-file`, `--start`, `--poll`, `--code`,
  `--key-file`, `--account`, `--logout`).
- `aetherhub doctor --json` returns valid JSON:
  `ok: true`, `version: "0.2.8"`, `python: "3.13.5"`, `platform: "linux"`,
  `install_mode: "wheel/site-packages"`, `data_root: ~/.aetherhub`,
  and auth state `unconfigured` for all four providers on this fresh box.
- `aetherhub status` reports `AetherHub is not running on http://127.0.0.1:18090`.
- `aetherhub-mcp` is installed (local stdio MCP server, default
  `http://127.0.0.1:18090`); its tools are `aetherhub_status`,
  `aetherhub_compute_status`, `aetherhub_list_models`,
  `aetherhub_inspect_and_plan`, `aetherhub_job_status`, `aetherhub_deploy`,
  `aetherhub_stop_service`, `aetherhub_test_tools`.
- Upstream quirk: the Python distribution is named `aetherhub`, but it does
  **not** expose a top-level `aetherhub` package. The importable modules are
  top-level (`desktop`, `providers`, `compute_status`, `mcp_server`,
  `compute.*`). Use the `aetherhub` CLI for orchestration; do not write
  `import aetherhub`.
- AetherHub's own Colab settings default to `idle_release_sec: 3600`,
  `min_ccu_floor: 2.0`, `gpu_order: [G4, A100, H100, L4]`, and Radeon enforces
  a default credits floor of `5.0` with an 8h auto-reclaim ceiling. The
  provider registry mirrors those policies.
- AetherHub 0.2.8 is an inference/compute orchestrator; its local HTTP server
  has no generic "run arbitrary shell script on the free node" endpoint. Its
  real remote API is the notebook gateway used by `gateway.Notebook`: Jupyter
  contents (`PUT/GET api/contents/<path>`) for uploads/fetches and Jupyter
  terminals over WebSocket (`POST api/terminals` +
  `terminals/websocket/<name>`) for command execution. `remote_executor.py`
  speaks that protocol (stdlib only) and delegates free-session allocation and
  release to AetherHub's own ModelScope/Radeon adapters via
  `aetherhub_session.py` run under the AetherHub venv.
- Supported executor providers: `modelscope_amd`, `modelscope_nvidia_a10`,
  `radeon_cloud` (notebook-gateway providers). `colab_t4` and `kaggle_dual_t4`
  have no notebook-gateway executor yet and fail closed; use
  `WUBU_GPU_REMOTE_LAUNCH_CMD` or a supported provider.

---

## 3. Setup

```bash
# 1. Isolated venv outside the repo
mkdir -p /workspace/.venvs
python3 -m venv /workspace/.venvs/wubu-gpu
/workspace/.venvs/wubu-gpu/bin/pip install --upgrade pip
/workspace/.venvs/wubu-gpu/bin/pip install "aetherhub[kaggle,colab,radeon]"

# 2. Verify the install
/workspace/.venvs/wubu-gpu/bin/aetherhub --help
/workspace/.venvs/wubu-gpu/bin/aetherhub --version
/workspace/.venvs/wubu-gpu/bin/aetherhub doctor --json

# 3. Verify the WuBu toolset (activates the venv automatically)
./scripts/wubu_gpu_full_send.sh doctor
./scripts/wubu_gpu_full_send.sh plan
```

The wrapper looks for `aetherhub` in this order:
`$AETHERHUB_BIN` → `/workspace/.venvs/wubu-gpu/bin/aetherhub` → `PATH`.

Optional configuration (copy outside the repo, then point an env var at it):

```bash
cp tools/gpu_full_send/config.template.json ~/.wubu_gpu_config.json
export WUBU_GPU_PROVIDER_CONFIG=~/.wubu_gpu_config.json
```

---

## 4. The five free GPU pools

| Key | AetherHub provider | VRAM | Vendor | Max session | Idle release | Auth |
|---|---|---|---|---|---|---|
| `modelscope_amd` | `modelscope-amd` | 192 GB | ROCm/HIP | 12 h | — (checkpoint often) | ModelScope access token |
| `radeon_cloud` | `radeon` | 48 GB | ROCm/HIP | 8 h | 480 min auto-reclaim | Radeon device link (RCC) |
| `kaggle_dual_t4` | `kaggle` | 30 GB (2×15) | CUDA | 12 h | — | Kaggle OAuth / `kaggle.json` |
| `modelscope_nvidia_a10` | `modelscope-nvidia` | 24 GB | CUDA | 12 h | — | Same ModelScope token |
| `colab_t4` | `colab` | 15 GB | CUDA | 12 h | 60 min auto-release | Colab OAuth |

Every pool defaults to a **$0.00 budget cap**, auto-grab enabled with
exponential retry, and `release_on_idle` enabled.

Values are data in `provider_registry.py` and can be overridden via
`WUBU_GPU_PROVIDER_CONFIG` without editing code.

---

## 5. Accounts and auth for flipping `--dry-run` → `--live`

All credentials are read from environment variables or stored by AetherHub in
`~/.aetherhub` (outside this repo). Never write tokens into the repository,
logs, bundle, or commits.

### ModelScope (AMD 192 GB + NVIDIA A10 24 GB)
- Account: modelscope.cn account; create an access token at
  `https://modelscope.cn/my/access/token`.
- Headless login (avoids shell history):
  ```bash
  echo "<MODELSCOPE_TOKEN>" | aetherhub auth modelscope --token-stdin
  # or: aetherhub auth modelscope --token-file /path/outside/repo/token.txt
  ```
- One token covers both `modelscope-amd` and `modelscope-nvidia`.

### AMD Radeon Cloud (48 GB)
- Account: Radeon Cloud / AMD developer account. No cookie file needed.
- Non-interactive two-step login:
  ```bash
  aetherhub auth radeon --start        # prints a one-time device link
  aetherhub auth radeon --poll <TX_ID> # poll the transaction once
  ```
- `aetherhub auth radeon --logout` removes the local RCC token.
- AetherHub enforces a 5-credit floor and an 8h auto-reclaim ceiling.

### Kaggle Dual T4 (30 GB)
- Account: kaggle.com account with GPU quota; API key from Kaggle settings.
- Step login:
  ```bash
  aetherhub auth kaggle --start
  aetherhub auth kaggle --code <verification-code>
  ```
- Or key file:
  ```bash
  aetherhub auth kaggle --key-file /path/outside/repo/kaggle.json
  ```
- Or env: `KAGGLE_USERNAME` + `KAGGLE_KEY`.
- `us_gpu_executor.py` drives a private dual-T4 GPU kernel through the
  installed Kaggle CLI: it reads the Kaggle CLI OAuth credentials at
  `~/.kaggle/credentials.json` (override with `WUBU_KAGGLE_CREDENTIALS`),
  stages the bundle + resume checkpoint in a private dataset, pushes
  `kernels push --accelerator NvidiaTeslaT4`, polls `kaggle kernels status`,
  and fetches `kaggle kernels output` before deleting the kernel and dataset.

### Google Colab T4 (15 GB; Pro/Ultra: L4/A100/H100/G4)
- Account: Google account with Colab access.
- Step login:
  ```bash
  aetherhub auth colab --start
  aetherhub auth colab --code <oauth-code>   # optional --account account1
  ```
- On Pro/Ultra, pick higher-VRAM GPUs in AetherHub's compute settings
  (`gpu_order` in Colab settings) before launching.
- AetherHub applies a 60-minute idle release and a 2.0 CCU low-balance floor.
- `us_gpu_executor.py` reads `~/.config/colab-cli/token.account1.json`
  (override with `WUBU_COLAB_ACCOUNT` / `AETHERHUB_COLAB_CONFIG_DIR`) through
  AetherHub's `compute/colab.py` + `compute/colab_runtime.py` helpers run in
  the AetherHub venv; the plain `colab --auth adc` path rejects that file.
  It allocates a T4 runtime, uploads via the runtime contents proxy, runs the
  bootstrap with `execute_script`, polls, fetches the checkpoint, and always
  unassigns the runtime. `aetherhub doctor --json` reports Colab accounts as
  `N account(s)`, which the orchestrator now treats as authenticated.
- Colab remote path contract (single source of truth `COLAB_REMOTE =
  /content/wubu-full-send`): the contents-proxy call is
  `/api/contents/content/<path>` where `<path>` is relative to `/content`
  (`colab_proxy_path` rejects anything outside `/content`), and every script
  path is derived from the same root (`colab_abs_path`). A `prepare` script
  creates `run/`, `checkpoints/` and `src/` before any `PUT`, because the
  runtime contents API returns 404 for uploads into missing directories. Each
  remote script prints `WORKBENCH_JSON=<json>` so the helper returns a step
  result (without it the start step fails closed).
- Kaggle release accounting: a failed `datasets delete` marks the release
  `ok: false` (`dataset_error`), so a leaked private staging dataset is never
  reported as a clean release. Orchestrator auth for `kaggle_dual_t4` now
  delegates to `KaggleCLI.available()` instead of file-existence detection, so
  `plan` agrees with what `launch --live` will accept.

Verify all providers after login:

```bash
aetherhub doctor --json | python3 -c "import json,sys; print(json.load(sys.stdin)['auth'])"
```

---

## 6. Exact "full send" commands

```bash
# 1. Health check and plan
./scripts/wubu_gpu_full_send.sh doctor
./scripts/wubu_gpu_full_send.sh plan

# 2. Build the deterministic source bundle + SHA-256 manifest (dist/ is ephemeral)
./scripts/wubu_gpu_full_send.sh bundle

# 3. Run the hard validation gate and write the validated stamp
./scripts/wubu_gpu_full_send.sh preflight --run-gate

# 4. Dry-run the launch (no validation or auth required)
./scripts/wubu_gpu_full_send.sh launch --dry-run

# 5. Live launch once validated (requires provider auth)
./scripts/wubu_gpu_full_send.sh launch --live
# Explicit provider / vendor pools:
./scripts/wubu_gpu_full_send.sh launch --live --provider modelscope_amd
./scripts/wubu_gpu_full_send.sh launch --live --vendor cuda --min-vram 24

# 6. Sync a finished session's checkpoint + sitrep into the handoff bridge
./scripts/wubu_gpu_full_send.sh sync --source checkpoints --provider colab_t4

# 7. Advance to the next pool when a session expires or is preempted
./scripts/wubu_gpu_full_send.sh failover
./scripts/wubu_gpu_full_send.sh failover --vendor rocm

# 8. Release the session / stop the AetherHub gateway
./scripts/wubu_gpu_full_send.sh release
```

One-liner pipeline (validation → bundle → live launch):

```bash
./scripts/wubu_gpu_full_send.sh preflight --run-gate \
  && ./scripts/wubu_gpu_full_send.sh bundle \
  && ./scripts/wubu_gpu_full_send.sh launch --live
```

The `launch --live` flow:
1. Refuses to run unless a validation stamp is present (or
   `--force-unvalidated` is passed explicitly).
2. Enforces the zero-spend circuit breaker (`--estimated-cost-usd` must be
   `$0.00` while the budget cap is `$0.00`).
3. Selects the highest-VRAM provider that is authenticated (or `--provider`).
4. Ensures the AetherHub gateway is running (`aetherhub serve --daemon`).
5. Writes a dispatch record under
   `checkpoints/gpu_full_send/dispatches/<run_id>.json` containing the bundle
   SHA-256, resume step, and exact bootstrap command.
6. With no `WUBU_GPU_REMOTE_LAUNCH_CMD`, runs `remote_executor.py`: allocate a
   free session through AetherHub's real adapters, upload the bundle and resume
   checkpoint via `api/contents`, clear any stale `run/bootstrap_result.json`,
   run `remote_bootstrap.sh`, poll `bootstrap_result.json`, fetch the
   checkpoint + sitrep back through `checkpoint_bridge.py` (verifying the
   remote SHA-256 when reported), and release the session in a `finally` block.
   Sessions are always released even when the bootstrap fails. A remote
   command that exits nonzero is a failure even if it emitted a status record.
7. Fails closed (non-zero exit, state `executor_unavailable`/`failed`) when no
   working executor exists for the provider; it never reports `launched`
   without a real remote run.
8. If `WUBU_GPU_REMOTE_LAUNCH_CMD` is set, formats and runs it with
   `{bundle}`, `{provider}`, `{provider_key}`, `{bootstrap}`, `{run_id}`
   instead of the built-in executor. A zero-exit hook records
   `status=launched`, `executed=false` and no handoff: without a fetched and
   verified checkpoint it is never reported as `completed`.

Example remote hook (your own SSH/terminal dispatch):

```bash
export WUBU_GPU_REMOTE_LAUNCH_CMD='ssh gpu-node "cd /workspace && bash {bootstrap}"'
./scripts/wubu_gpu_full_send.sh launch --live --provider kaggle_dual_t4
```

On the free node, paste/run the printed command:

```bash
bash remote_bootstrap.sh --steps 500 --batch 16 --workers 4 --scale base
```

---

## 7. Remote bootstrap (`remote_bootstrap.sh`)

The bundle places `remote_bootstrap.sh` at the archive root. It:

1. Detects `hipcc` (ROCm) → `nvcc` (CUDA) → CPU AVX-512 / AVX2 / scalar.
2. Builds `wubu_fast` via `make wubu-fast`, plus a GPU target
   (`wubu_gpu` / `wubu_cuda` / `wubu_rocm`) if the repository's Makefile
   defines one. If no GPU kernel target exists, it says so and runs on the
   node's CPU with `-march=native`.
3. Runs a tiny `wubu_fast` sanity check and requires training telemetry.
4. Streams HF Parquet training from
   `research/hf_parquet_mega_2000.json`:

   ```bash
   python3 scripts/stream_parquet.py --mega-catalog research/hf_parquet_mega_2000.json \
       --mega-stage stage1_base_pretrain \
     | ./wubu_fast --stream-stdin --resume <ckpt> --save <ckpt> --save-opt \
         --steps 500 --batch 16 --workers 4 --scale base
   ```

Knobs (flags or env): `--steps/--batch/--workers/--scale/--stage/--tier/
--limit/--max-bytes/--max-seconds/--resume/--save/--seed/--sanity-steps/--no-sanity`.
Session-deadline budgeting: set `WUBU_SESSION_DEADLINE_EPOCH`; the bootstrap
computes `--max-seconds` from the remaining time minus a safety margin
(`WUBU_SESSION_SAFETY_MARGIN_SEC`, default 180s) so the checkpoint lands before
the free session is reclaimed.

---

## 8. Checkpoint handoff & resume

`checkpoint_bridge.py` owns `checkpoints/gpu_full_send/` (gitignored):

```
checkpoints/gpu_full_send/
  handoff.json                     latest verified handoff
  handoffs/<run_id>.json           per-run handoff metadata
  manifests/<run_id>.json          checkpoint + sitrep SHA-256 manifest
  checkpoints/<run_id>/model.wubu  atomic published checkpoint
  checkpoints/<run_id>/sitrep.json
  transfers/<run_id>.json          resumable transfer manifest
  dispatches/<run_id>.json         live launch dispatch record
  state.json                       orchestrator run state
  validated.stamp                  validation gate stamp (JSON)
```

Behaviour:

- **Atomic**: writes to a temp file, fsyncs, then `os.replace`.
- **Verified**: every publish records SHA-256 + byte size; `verify` recomputes
  and rejects any mismatch (`ChecksumMismatch`).
- **Resumable**: `resumable_copy` copies in chunks and records `bytes_copied`
  in a transfer manifest, resuming from the `.part` offset after interruption.
- **Handoff**: the next node gets `resume_command`
  (`wubu_fast --stream-stdin --resume <ckpt> --save <ckpt> --save-opt --steps ...`)
  and the exact step/tokens, so a timeout or idle release loses nothing.
- `launch --dry-run` / `launch --live` pick up the latest handoff automatically
  (use `--no-resume` to start fresh).

When a remote session finishes, run on the coordinator:

```bash
./scripts/wubu_gpu_full_send.sh sync --source checkpoints --provider <provider>
./scripts/wubu_gpu_full_send.sh sync --show-handoff
```

---

## 9. Zero-spend circuit breaker

- Default cap is `$0.00` (`WUBU_GPU_BUDGET_CAP_USD=0.0`).
- Any non-zero spend request is refused (`CircuitBreakerOpen`) while the cap is
  `$0.00`; `launch --estimated-cost-usd 0.25` exits `2`.
- To allow a budget, set `WUBU_GPU_BUDGET_CAP_USD=<usd>` (and configure provider
  caps in `config.template.json`). Spend is tracked cumulatively.
- Provider-level free safeguards mirrored from AetherHub: Colab
  `min_ccu_floor=2.0`, Radeon `min_credits_floor=5.0`.

---

## 10. Validation preflight gate

`preflight` checks required sources, the AetherHub CLI, registry health,
the zero-spend breaker, bundle round-trip, and the validation stamp.

- `preflight --run-gate` runs
  `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` and writes
  `checkpoints/gpu_full_send/validated.stamp` on success (commit-bound).
- `launch --live` refuses unless the stamp is valid for the current HEAD commit.
- `--force-unvalidated` overrides explicitly (recorded in the dispatch record).
- `WUBU_GPU_VALIDATED_STAMP` can point at an external stamp file.

---

## 11. Configuration and environment

| Variable | Purpose |
|---|---|
| `AETHERHUB_BIN` | Explicit AetherHub CLI path |
| `WUBU_GPU_VENV` | Virtualenv directory (default `/workspace/.venvs/wubu-gpu`) |
| `WUBU_GPU_FULL_SEND_STATE` | State directory (default `<repo>/checkpoints/gpu_full_send`) |
| `WUBU_GPU_VALIDATED_STAMP` | Override validation stamp path |
| `WUBU_GPU_BUDGET_CAP_USD` | Zero-spend circuit breaker cap (default 0.00) |
| `WUBU_GPU_PROVIDER_CONFIG` | JSON registry override file |
| `WUBU_GPU_REMOTE_LAUNCH_CMD` | Optional live dispatch hook template (overrides the built-in executor) |
| `WUBU_GPU_POLL_INTERVAL_SEC` | Remote executor poll interval (default 15s) |
| `WUBU_GPU_RUN_TIMEOUT_SEC` | Remote executor bootstrap timeout (default 4h) |
| `WUBU_GPU_STEP_TIMEOUT_SEC` | Per-step remote command timeout (default 120s) |
| `WUBU_REPO_ROOT` | Repository root override |
| `MODELSCOPE_API_TOKEN` | ModelScope auth env |
| `KAGGLE_USERNAME` / `KAGGLE_KEY` | Kaggle auth env |
| `WUBU_KAGGLE_CREDENTIALS` | Kaggle OAuth credentials path (default `~/.kaggle/credentials.json`) |
| `KAGGLE_BIN` | Explicit `kaggle` CLI path (default: AetherHub venv sibling or PATH) |
| `WUBU_COLAB_ACCOUNT` | Colab token filename (default `token.account1.json`) |
| `AETHERHUB_COLAB_CONFIG_DIR` | Colab token directory (default `~/.config/colab-cli`) |
| `COLAB_CREDENTIALS` | Colab credentials env (if used) |

---

## 12. Troubleshooting

- **`aetherhub CLI not found`** — reinstall into
  `/workspace/.venvs/wubu-gpu` (see Setup) or set `AETHERHUB_BIN`.
- **`aetherhub doctor --json` fails** — run it directly; check
  `~/.aetherhub` is writable.
- **`ModuleNotFoundError: No module named 'aetherhub'`** — expected upstream
  quirk; the distribution installs top-level modules. Use the CLI.
- **`launch --live` refused: preflight gate** — run
  `preflight --run-gate` (or pass `--force-unvalidated`).
- **`not authenticated`** — complete the provider login in section 5 and
  re-check `aetherhub doctor --json`.
- **`circuit breaker open`** — the budget cap is `$0.00`; keep free pools only
  or set `WUBU_GPU_BUDGET_CAP_USD`.
- **`bundle SHA-256 mismatch`** — rebuild with `bundle`; re-verify before
  dispatching.
- **`no checkpoints found` on sync** — pass `--source` pointing at the session's
  checkpoint directory.

---

## 13. Tests and verification

```bash
# Fast toolset tests (venv python and system python)
/workspace/.venvs/wubu-gpu/bin/python -m unittest discover -s tests \
  -p "test_wubu_gpu_orchestrator.py" -v
python3 -m unittest discover -s tests -p "test_wubu_gpu_orchestrator.py" -v
python3 tests/test_wubu_gpu_remote_executor.py -v   # fake AetherHub server lifecycle (Gate DB)
python3 tests/test_wubu_gpu_us_executor.py -v       # fake Kaggle CLI + fake Colab runtime

# CLI smoke checks
./scripts/wubu_gpu_full_send.sh doctor
./scripts/wubu_gpu_full_send.sh plan

# Full WuBu gates
make clean && make -j4 all && make -j4 fast
make -j4 test
make -j4 san
STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh
```

## 14. File map

- `tools/gpu_full_send/provider_registry.py` — 5-pool registry, failover,
  circuit breaker, env/config overrides.
- `tools/gpu_full_send/bundle.py` — deterministic tarball + SHA-256 manifest,
  secret/artifact exclusion.
- `tools/gpu_full_send/checkpoint_bridge.py` — atomic checkpoint/sitrep
  publish, verify, resumable transfer, handoff.
- `tools/gpu_full_send/remote_executor.py` — real notebook-gateway executor
  (allocate, upload, run, poll, fetch, always release; fails closed).
- `tools/gpu_full_send/us_gpu_executor.py` — real Kaggle Dual T4 + Colab T4
  executors (allocate, upload, run bootstrap, poll, fetch checkpoint through
  the bridge, always release).
- `tools/gpu_full_send/us_colab_session.py` — AetherHub-venv helper for the
  Colab runtime (compute/colab.py + compute/colab_runtime.py).
- `tools/gpu_full_send/aetherhub_session.py` — AetherHub-venv helper that
  allocates/releases the free session through AetherHub's provider adapters.
- `tools/gpu_full_send/orchestrator.py` — the full-send CLI.
- `tools/gpu_full_send/remote_bootstrap.sh` — node bootstrap.
- `tools/gpu_full_send/config.template.json` — registry override template.
- `scripts/wubu_gpu_full_send.sh` — venv-aware wrapper.
- `tests/test_wubu_gpu_orchestrator.py` — end-to-end test suite.
- `tests/test_wubu_gpu_us_executor.py` — fake-only US executor tests.

## 15. CUDA training wiring (T4 probe)

The first Colab T4 probe (`/home/box/wubu_swarm_ctl/gpu_probe/colab/out`) built
the kernels but failed at runtime: the build hardcoded `compute_80` PTX (Turing
T4 is `sm_75`, so PTX is not backward-compatible), kernel launches were not
checked with `cudaGetLastError()`, the parity/bench suites were still running on
the CPU backend, `wubu_gpu_run_step` left `grad_norm=0` with an unchanged loss,
and `remote_bootstrap.sh` never passed `--gpu-backend` — training stayed on the
CPU while the result JSON said `backend=cuda`.

What changed:

- **Arch detection** (`Makefile`, `scripts/build_wubu_gpu.sh`) queries
  `nvidia-smi --query-gpu=compute_cap` and emits
  `-gencode arch=compute_CC,code=sm_CC` plus forward-compatible PTX for the
  local GPU (default 75 when no GPU is visible). `compute_80` PTX never runs on
  `sm_75`.
- **Launch error checks**: every CUDA kernel launch is followed by
  `cudaGetLastError()` before `cudaDeviceSynchronize()`.
- **Tests really exercise the device**: `test_wubu_gpu_backend.c` runs the
  benchmark on CUDA when available and leaves CUDA active so the numerical
  parity suite and dispatch step run on the device; the parity summary line now
  prints the backend.
- **Device-resident trainer** (`src/wubu_gpu_kernels.cu`,
  `wubu_gpu_trainer_*` ABI in `src/wubu_gpu_backend.h`): parameters,
  gradients, AdamW moments, activations and the default WuBu Ball-SSM graph
  (embedding, RMSNorm, causal conv+SiLU, Poincare recurrence, SwiGLU FFN,
  LM head, cross-entropy, backward, decoupled AdamW) all run on the GPU. Only
  the token window is staged host->device per step and the loss/grad scalars
  return device->host; parameters are uploaded once and synced back only for
  checkpointing. Unsupported configs fail with `-3` and a reason instead of
  silently running on the CPU.
- **CLI + bootstrap**: `--gpu-backend cuda` routes `wubu_train()` /
  `wubu_train_stream()` through the device trainer; `remote_bootstrap.sh`
  passes `--gpu-backend`, checks the `[WuBu GPU TRAIN] backend=... on_device=yes`
  line, fails on silent fallback, and records the backend that actually ran in
  `bootstrap_result.json`.
- **Probe**: `scripts/wubu_cuda_probe.sh` builds only the probe units at `-O2`
  (not the full `-O3` `wubu-fast`), verifies primitive parity/bench/dispatch on
  CUDA, compares CPU vs CUDA loss/params, reloads a CUDA-written `.wubu`
  checkpoint on the CPU path, and fails unless CUDA beats CPU tokens/s. It
  prints `CUDA_PROBE PASS` or `CUDA_PROBE FAIL` as its last line. The test
  binary includes the backend header via `../src/` so Gate N can compile it,
  and hardware-skips when CUDA is unavailable unless the probe script sets
  `WUBU_PROBE_REQUIRE_CUDA=1`.
- Marker: `tools/gpu_full_send/cuda_train.ok`.
