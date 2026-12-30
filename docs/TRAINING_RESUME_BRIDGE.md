# Training-Resume Bridge (Phase 21 Lane 23)

The unified training-resume bridge is the single path that turns an archived
`.wubu` checkpoint into a warm-started training run on CPU, a streaming
daemon loop, or an AetherHub free-GPU pool without rewriting or corrupting the
source checkpoint. This document records what was **measured on CPU in this
worktree** and what remains **unverified until the merge train lands** (GPU
execution, full regression gate, real Parquet stream).

## 1. Fail-closed live exit save

`wubu --live --continual-train` auto-saves adapted weights when the REPL exits
after at least one committed turn. Previously the exit path called
`wubu_save(&m, save_path, save_opt)` and unconditionally printed
`Saved adapted checkpoint atomically to ...`, so a failed write (for example a
missing parent directory) looked like success.

The fix in `src/wubu_main.c` now:

- checks the return value of `wubu_save(...)` and verifies the destination
  exists with `access(path, F_OK)`;
- on success prints `Saved adapted checkpoint atomically to ...`;
- on failure prints `ERROR: failed to save adapted checkpoint to ...` to
  `stderr`, never prints the success line, and returns exit status `1`;
- applies the same fail-closed check to the interactive `/save` REPL command
  (stderr error instead of silent failure).

A focused case (`save_failure`) was added to `scripts/wubu_live_write_barrier_gate.py`
(`make eval-live-write-barrier`): it drives `--live --continual-train` with
`/accept 1.0` and `--save <tmp>/missing_parent/out.wubu` and asserts non-zero
exit, the stderr error, no `Saved adapted checkpoint` on stdout, and no file
created.

## 2. CPU-verified warm-start smoke (measured)

Source checkpoint copied read-only out of the main worktree:

```bash
cp /workspace/WuBuPreTrain/checkpoints/wubu.best.wubu /tmp/wubu_train_bridge_smoke.wubu
sha256sum /tmp/wubu_train_bridge_smoke.wubu
# e3629435607d3f076350da0514a4ddc3f53c7addffa324b7507645ab3da11fc1  (16,787,296 bytes)
```

Warm-started 5-step CPU run (`wubu_fast`, `-Werror` clean build):

```bash
./wubu_fast \
  --resume /tmp/wubu_train_bridge_smoke.wubu \
  --train /workspace/WuBuPreTrain/data/wubu_train.txt \
  --val /workspace/WuBuPreTrain/data/val_fineweb_edu.txt \
  --steps 5 --batch 4 --workers 4 --lr 8e-4 \
  --save /tmp/wubu_train_bridge_smoke_out.wubu --save-opt
```

Measured output (exact):

- Resume: `Resumed ... at step=34088 tokens=69761024 best_bpc=3.5687`
- Model: `Training 1201224 params (4L, d=128, H=16 x B_c^8, ff=256, ctx=128) | Hive W=4, B=4 (512 tok/step)`
- Step 34089: `tr 1.1786 | val 1.6788 (2.4221 BPC, PPL 5.36) | gn 1.039 | 263 tok/s | c=[0.069,0.099,0.149,0.230] | bn2=0.7632`
- Step 34093: `tr 1.2774 | val 1.6791 (2.4224 BPC, PPL 5.36) | gn 0.756 | 536 tok/s | c=[0.069,0.099,0.149,0.230] | bn2=0.7632`
- Wall time: `steps=5 tokens=2560 time=7.84s (326.7 tok/s)`
- `final_train=1.2774 | best_val=1.6202 (2.3375 BPC, PPL 5.05) | final_val=1.6202 (2.3375 BPC, PPL 5.05)`
- Save: `saved checkpoint (atomic): /tmp/wubu_train_bridge_smoke_out.wubu`

### Round-trip verification

```bash
sha256sum /tmp/wubu_train_bridge_smoke.wubu /tmp/wubu_train_bridge_smoke_out.wubu
# e3629435607d3f076350da0514a4ddc3f53c7addffa324b7507645ab3da11fc1  (input, unchanged)
# b60c428e38771188fb320d02365bb49997e371ea08407a373ce77a9ebe4e2725  (saved output, changed)

./wubu_fast --eval /tmp/wubu_train_bridge_smoke_out.wubu \
  --val /workspace/WuBuPreTrain/data/val_fineweb_edu.txt
```

Reload result:

- `loaded 112/112 tensors, 0 newly initialized`
- `params=1201224 (4L, d=128, H=16, ff=256, ctx=128) | step=34093 tokens=69763584`
- `OVERALL val (32768 tok): loss=1.6309 BPC=2.3528 PPL=5.11 max_bn2=0.76317`
- `Curvature probe: min=0.0690 max=0.2300 mean=0.1369 collapse=no`

The input SHA-256 is unchanged and the saved output SHA-256 differs; reload
succeeds with finite BPC and `max_bn2 < 1`.

Telemetry summary:

| Metric | Value |
|---|---|
| Params | 1,201,224 |
| Steps | 5 (step 34088 -> 34093) |
| Tokens processed | 2,560 |
| Throughput | 326.7 tok/s (7.84 s wall) |
| Train loss | 1.2774 |
| Val loss / BPC | 1.6202 / 2.3375 BPC |
| Max ball norm^2 (`max_bn2`) | 0.7632 |
| Reload val BPC (32768 tok) | 2.3528 |
| Reload `max_bn2` | 0.76317 |

## 3. Daemon audit (`scripts/wubu_daemon.sh`)

The daemon invokes `wubu_fast` for three things: sample generation
(`--load/--prompt/--tokens/--temp/--top-p/--seed`), evaluation
(`--eval ... --val ...`), and streaming training:

```text
wubu_fast --stream-stdin --resume <ckpt> --save <ckpt> --save-opt \
  --steps <chunk_steps> --batch <batch> --workers <workers> --lr <lr> <extra_flags>
```

Every flag consumed by the daemon was checked against the current
`src/wubu_main.c` CLI parser and all remain valid (no stale flags found).
A daemon-style 1-step stream smoke was also executed to confirm the live path:

```bash
head -c 20000 /workspace/WuBuPreTrain/data/wubu_val.txt | ./wubu_fast \
  --stream-stdin --resume /tmp/wubu_train_bridge_smoke.wubu \
  --save /tmp/wubu_daemon_smoke_out.wubu --save-opt \
  --steps 1 --batch 4 --workers 2 --lr 8e-4 \
  --loops 4 --loop-alpha 0.5 --lambda-conf 0.1024 --tangent-beta 0.5 \
  --c-min-base 0.9 --c-min-ratio 0.05 --logit-softcap 0 --ema-decay 0.999 \
  --opt adamw --schedule wsd --wsd-decay-frac 0.0 --ffn-act geglu
```

Measured: exit `0`, `[WuBu STREAM] Zero-download bounded ring=256 KB`,
`step 34089 | tok 69761536 | streamed 19.5 KB | 1417 tok/s | bn2=0.1307`,
`Done! steps=1 tokens=512 time=1.01s (508.0 tok/s)`,
`saved checkpoint (atomic): /tmp/wubu_daemon_smoke_out.wubu`.

Caveat: this was a local-file stream smoke, not a live HF Parquet download,
and the explicit CLI overrides emit the expected config-hash warning because
they intentionally differ from the checkpoint's stored config. The production
daemon only passes flags present in `checkpoints/loop_config.json`.

### Best-checkpoint anchoring, healthy-cycle promotion, and process scoping

Confirmed weakness (Lane 83): `best_val_bpc` was read straight from
`sitrep.json`, so a stale `1.9281` recorded for a now-missing checkpoint blocked
the better current checkpoint (`wubu.wubu` measured `1.9431`) from replacing
`wubu.best.wubu` (freshly re-measured `1.9633`). Promotion also ran on
non-healthy cycles and did not check FineWeb regression, `pkill`/`pgrep`
matched processes in every worktree on the host, and the cycle counter always
restarted at `0`.

Fixed in `scripts/wubu_daemon.sh`:

- startup re-evaluates `wubu.best.wubu` on both validation files and anchors
  `best_val_bpc`/`best_fineweb_val_bpc` on that fresh measurement (`None` when
  the checkpoint is absent, so the next verified healthy checkpoint can promote);
- promotion runs only when `status == "healthy"`, checkpoint verify passes,
  `max_bn2 < 0.99`, the slop gate passes, and FineWeb BPC does not regress vs
  the incumbent best (a missing FineWeb measurement holds promotion);
  `best_val_bpc` is updated only after the copy succeeds;
- `stream_parquet.py` sweeps and `wubu_fast` manual-run detection are scoped to
  `$REPO_DIR` via `/proc/<pid>/cmdline` and `/proc/<pid>/exe`;
- the cycle counter resumes from `checkpoints/loop_state.json`.

Regression: `python3 tests/test_wubu_daemon.py` drives the real script against a
deterministic stub repo (5 cases: startup anchor + healthy promotion + cycle
resume, FineWeb no-regression hold, non-healthy `stream_retry` hold, process
scoping, in-repo manual `wubu_fast` yield). Measured before the fix: 4/5 failed
(stale anchor `1.9281`, promoted a FineWeb-regressing checkpoint, promoted on
`stream_retry`, out-of-repo `wubu_fast` blocked training). After the fix: 5/5
passed.

## 4. AetherHub GPU bridge (`scripts/wubu_gpu_full_send.sh`)

`bash scripts/wubu_gpu_full_send.sh --dry-run` was executed on this worktree
and returned `ok: true` with:

- AetherHub CLI: `/workspace/.venvs/wubu-gpu/bin/aetherhub` (version 0.2.8)
- pool manifest: 5 pools (modelscope_amd 192 GB ROCm, radeon_cloud 48 GB ROCm,
  kaggle_dual_t4 30 GB CUDA, modelscope_nvidia_a10 24 GB CUDA, colab_t4 15 GB CUDA)
- validation stamp gate: enforced (`live` launch refused without a stamp)
- secret scan: 255 bundle candidates, 0 leaks
- launch readiness: `wubu_fast` and `wubu_launch_preflight.sh` present

### Generating the validation stamp after the merge train lands

The stamp is written by the preflight gate only when the full regression gate
passes:

```bash
cd /workspace/WuBuPreTrain
bash scripts/wubu_gpu_full_send.sh preflight --run-gate
```

This runs `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` and, on
success, writes `/workspace/WuBuPreTrain/checkpoints/gpu_full_send/validated.stamp`
(JSON with `validated: true`, the HEAD commit, timestamp and gate command).
The stamp is commit-bound: any new commit makes it stale and it must be
regenerated.

### Launching on AetherHub GPU pools

Prerequisites after the merge train lands:

1. Merge becomes HEAD in `/workspace/WuBuPreTrain` and the full gate passed
   (stamp present and matching `git rev-parse HEAD`).
2. AetherHub CLI installed in `/workspace/.venvs/wubu-gpu` (present, 0.2.8).
3. At least one GPU pool authenticated (all five currently report
   `auth=unconfigured`), e.g.:
   - `aetherhub auth modelscope --token-stdin`
   - `aetherhub auth radeon --start`
   - `aetherhub auth kaggle --start`
4. Zero-spend circuit breaker budget cap configured (`budget_cap_usd: $0.00`).
5. `bash scripts/wubu_gpu_full_send.sh doctor` returns `healthy: True`.

Then launch (dry-run first):

```bash
cd /workspace/WuBuPreTrain
bash scripts/wubu_gpu_full_send.sh launch --dry-run
bash scripts/wubu_gpu_full_send.sh launch --live \
  --provider modelscope_amd --steps 500 --batch 16 --workers 4 --scale base
```

Honest caveat: only the local wrapper, dry-run self-check, flag audit and
CPU warm-start/round-trip were executed here. No GPU session was started and
the full `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` gate was left
to the merge train.

## 5. Verification status in this worktree

| Gate | Result |
|---|---|
| `make clean && make -j4 all && make -j4 fast` | pass, 0 warnings (`-Werror`) |
| `make -j4 test` | pass, 70/70 suites |
| `make -j4 san` (ASan+UBSan+LSan) | pass, 70/70 suites, 0 leaks / 0 UB |
| `./test_continual_train` | pass, 36/36 |
| `python3 scripts/wubu_live_write_barrier_gate.py --binary ./wubu_fast` | pass (includes new `save_failure` case) |
| `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` | not run here (merge train owns it) |
