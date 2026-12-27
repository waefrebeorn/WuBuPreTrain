# Live `wubu_fast` CLI Wiring: Fastpath, Paged-KV Recall & Wizard Distillation

This document covers the three library modules that were previously exercised
only by unit/gate tests and are now reachable from the live `wubu_fast` CLI:

| Module | Gate | CLI switch |
| --- | --- | --- |
| Runtime-dispatched fused control path (`wubu_fastpath.c`) | AH | `--fastpath` / `--no-fastpath` (+ `--fastpath-parity`) |
| Two-regime paged-KV recall (`wubu_kv_recall.c`) | AG | `--kv-recall` |
| Merge-once-then-distill teacher shards (`wubu_wizard_distill.c`) | AJ | `--wizard-distill` |

Every value is config-driven: the CLI builds a library config with the module's
default initializer and overrides only the fields the operator passes. No
manifold constant or model hyperparameter is hardcoded in the wiring.

## 1. Fastpath (`--fastpath` / `--no-fastpath`)

`--fastpath` sets `WuBuConfig.fastpath = 1` on every model the CLI constructs
(training, resume, `--eval`, `--load` inference, `--rlvr-grpo`,
`--eval-needle-len`, `--absorb-mother-seed`). `--no-fastpath` sets it to `0`.
The default remains `0` for backwards compatibility, so existing checkpoints
and commands keep the exact scalar path.

The fused path dispatches at runtime to the best supported ISA
(scalar / AVX2+FMA / AVX-512F+FMA) detected by CPUID + XGETBV. The switch only
changes hot-path dispatch; it never changes weights, parameter layout, or
checkpoint fingerprints.

### Live BPC/logit parity test

Add `--fastpath-parity` to an `--eval` (or `--load`) invocation with real text
(`--val <text>`, falling back to `--train <text>` if no val file is given):

```sh
./wubu_fast --eval model.wubu --val corpus.txt --fastpath --fastpath-parity
./wubu_fast --eval model.wubu --val corpus.txt --fastpath --fastpath-parity \
    --fastpath-parity-tol 1e-6
```

The CLI then:

1. evaluates held-out BPC over the text with `fastpath = 1` and `fastpath = 0`
   (same weights, same windows);
2. computes final-position logits with `wubu_seq_logits` on up to 8 windows of
   `ctx_len + 1` tokens under both settings;
3. prints a single parseable line and exits non-zero if BPC delta or the
   maximum relative logit delta exceeds the tolerance (default `1e-6`).

Measured on this worktree with `wubu_fast` (AVX-512F+FMA host, 2-layer
`d_model=64` tiny checkpoint trained for 2 steps on 135,200 bytes of real text):

```text
[WuBu FASTPATH-PARITY] isa=avx512f_fma windows=8 bpc_fast=7.088045 bpc_scalar=7.088045 \
  bpc_delta=4.773e-09 logit_max_abs=0.000e+00 logit_max_rel=0.000e+00 tol=1.000e-06 ok=1
```

A second run on a 40-step tiny checkpoint over the same text reported
`bpc_fast=2.086471 bpc_scalar=2.086471 bpc_delta=1.792e-10`,
`logit_max_abs=0.000e+00`, `ok=1`.

Honest caveats:

- The numbers above are CPU-only and ISA-specific (AVX-512F+FMA on this box);
  AVX2-only or scalar hosts will print different values, and a host without
  AVX-512 will dispatch to AVX2 or scalar.
- The parity check is a single-process, deterministic comparison on one
  checkpoint and one text file; it is not a multi-hour training regression.
- Fastpath is a control-path fusion (RMSNorm/softmax); it is not a new GEMM or
  quantization scheme.

## 2. Paged-KV Recall (`--kv-recall`)

`--kv-recall` invokes `wubu_kv_recall_run` through the CLI. It can run alone
(using `--scale` / geometry flags for the configuration) or alongside an
existing live path:

```sh
# Standalone two-regime paged-KV recall benchmark
./wubu_fast --kv-recall --scale tiny \
    --kv-recall-tokens 8192 \
    --kv-recall-dir /tmp/wubu_kv_pages \
    --kv-recall-json kv_recall.json

# Wired into a live checkpoint load + generation
./wubu_fast --load model.wubu --prompt "WuBu" --tokens 4 --fastpath \
    --kv-recall --kv-recall-tokens 8192 --kv-recall-dir /tmp/wubu_kv_pages
```

When a model is loaded, the recall config inherits the checkpoint's geometry
(`d_model`, `n_layers`, `n_heads`) and the report includes the model's
per-token KV footprint alongside the harness's own measured paged/full bytes.

Supported knobs (all default to the library's `wubu_kv_recall_default_config`):

| Flag | Meaning |
| --- | --- |
| `--kv-recall-dir D` | Page directory (default `/tmp/wubu_kv_recall_<pid>`) |
| `--kv-recall-json F` | Write the full report as `wubu.kv_recall.cli/1` JSON |
| `--kv-recall-tokens N` | Explicit haystack token count (overrides `--kv-recall-bytes`) |
| `--kv-recall-bytes B` | Approximate full K/V payload size (default config value) |
| `--kv-recall-needles N` | Evicted needles spread across depth buckets |
| `--kv-recall-topk K` | Pager pages pulled per open gate |
| `--kv-recall-page-tokens N` | Tokens per KV page |
| `--kv-recall-window N` | Resident window tokens |
| `--kv-recall-heads N` | Attention heads in the harness |
| `--kv-recall-retrieval-heads N` | Heads allowed to read evicted pages |
| `--kv-recall-depth-buckets N` | Depth buckets for the gap check |
| `--kv-recall-resident-needles N` | Needles planted inside the resident window |
| `--kv-recall-needle-span N` | Tokens per planted needle |
| `--kv-recall-score-floor F` | Gate threshold on `exp(-landmark_distance)` |
| `--kv-recall-seed S` | Deterministic harness seed |

The report line contains the recall metrics and real byte accounting:

```text
[WuBu KV-RECALL] d_model=64 n_layers=2 n_heads=8 retrieval_heads=3 \
  haystack_tokens=8192 haystack_pages=64 needles=9 topk_pages=1 page_tokens=128 \
  window_tokens=256 evicted_paged_recall=1.0000 resident_recall=1.0000 \
  depth_gap_pp=0.000 gate_open=1.000 disk_reads=18 page_read_bytes=1441792 \
  full_kv_bytes=4194304 kv_bytes_ratio=0.3438 full_bytes_per_token=512.00 \
  paged_bytes_per_token=176.00 model_kv_bytes_per_token=512.00 \
  heldout_bpc_resident=0.9603 heldout_bpc_paged=0.9532 heldout_bpc_delta=-0.0071 \
  max_bn2=0.0318 nan_inf=0 head_split_ok=1 corrupt_rejected=1 truncated_rejected=1 \
  cheat_rejected=1 elapsed=0.037s ok=1
```

Honest caveats:

- The haystack, needles and K/V tensors are the deterministic synthetic
  fixtures produced by `wubu_kv_recall_run`; they are not extracted from a
  trained long-context checkpoint. The model geometry only feeds the report's
  `model_kv_bytes_per_token` and the harness dimensions.
- `full_bytes_per_token` / `paged_bytes_per_token` are measured from the
  harness payload (`d_model * 2 * sizeof(float)` per token), not from a real
  trained model's cache. `model_kv_bytes_per_token` is the FP16 K+V estimate
  (`n_layers * 2 * d_model * 2` bytes) for the loaded architecture.
- A very small haystack makes `kv_bytes_ratio` exceed 1 because every query
  reads pages; use a haystack large enough for the requested window and pages
  (8192 tokens at `d_model=64` gives the `0.344` ratio above).
- The module has still not received an independent red-team audit.

## 3. Wizard Distillation (`--wizard-distill`)

`--wizard-distill` runs the full merge-once-then-distill recipe from
`wubu_wizard_distill_run` from the CLI, using real corpus files and, optionally,
a real checkpoint as the warm-start student:

```sh
./wubu_fast --wizard-distill \
    --load model.wubu \
    --train corpus.txt --val corpus.txt \
    --save distilled.wubu \
    --wizard-export-donors 2 --wizard-export-dir /tmp/wubu_donors \
    --wizard-report distill_report.json \
    --wizard-steps 60 --wizard-teacher-steps 80 \
    --wizard-eval-tokens 4096
```

If `--wizard-donor <shard.safetensors>` is supplied (repeatable, up to 8), those
shards are used directly. Otherwise `--wizard-export-donors N` deterministically
trains and exports `N` teacher embedding shards into `--wizard-export-dir`
(default `/tmp`) and feeds them into the pipeline.

`--load <ckpt.wubu>` warm-starts the student from a real checkpoint
(`WuBuWizardDistillConfig.student_init_path`); the checkpoint's geometry is
copied into the wizard config and the teacher is built on the same
architecture. Without `--load`, the student starts from the deterministic
preset init. `--save <out.wubu>` writes the post-distillation student only when
explicitly passed.

Additional overrides: `--wizard-steps`, `--wizard-teacher-steps`,
`--wizard-eval-tokens`, `--wizard-probe-count`, `--wizard-sniff-items`, and
the numeric gates `--wizard-min-bpc-gain`, `--wizard-max-bpc-gap`,
`--wizard-min-teacher-agreement`, `--wizard-min-cont-accuracy`,
`--wizard-max-merge-bpc-delta`, `--wizard-bn2-max`,
`--wizard-max-sniff-regress-pp`.

Measured live runs (tiny `d_model=64` checkpoint, 67,600-byte corpus, real
`wubu_fast`, CPU):

| Run | base BPC | student BPC | teacher BPC | gain | gap | agreement | cont acc | result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2-step ckpt, 1 donor, 2 steps, 1 teacher step, gates relaxed | 7.1936 | 6.8278 | 6.7294 | 0.3658 | 0.0985 | 0.5625 | 0.1875 | `ok=1` (smoke) |
| 40-step ckpt, 1 donor, 60 steps, 20 teacher steps | 2.0109 | 4.4133 | 4.2747 | -2.4024 | 0.1385 | 0.8125 | 0.5312 | `ok=0` (Gate rejects) |
| 40-step ckpt, 1 donor, 40 steps, 80 teacher steps | 2.0109 | 0.6808 | 0.3766 | 1.3300 | 0.3042 | 0.9375 | 0.9062 | `ok=0` (gap gate) |

The second and third rows are the honest caveat: warm-starting a student that
is already better than a short teacher causes the distillation objective to
move BPC in the wrong direction, and the built-in numeric gates correctly
report failure (`ok=0`, non-zero exit). Raising `--wizard-max-bpc-gap` (e.g.
to `0.35`) makes the third row pass all remaining gates; the defaults are
intentionally left at the Gate AJ values.

Honest caveats:

- The teacher in `--wizard-export-donors` is trained from the same corpus for
  `--wizard-teacher-steps`; it is not a downloaded frontier model. Pass real
  safetensors shards with `--wizard-donor` to distil from external teachers.
- The measured rows use a tiny `d_model=64` model and a short deterministic
  corpus; they demonstrate the wiring, not production quality.
- `--wizard-distill` runs the same hard numeric gates as Gate AJ, so a CLI
  invocation can exit non-zero even though the pipeline ran correctly.
- Gate AJ has still not received an independent red-team audit.

## 4. Tool-use RL (`--os-tool-rl`) and speech codec (`--speech`)

Phase 10 Lane 4 also wired the remaining Phase 7/8 modules that failed the
Gate AL main-loop reachability audit:

```sh
./wubu_fast --os-tool-rl --os-tool-rl-steps 20 --os-tool-rl-tasks 16 \
    --os-tool-rl-episodes 32
./wubu_fast --speech --speech-frames 32
```

- `--os-tool-rl` initialises the WuBuOS tool environment, runs the verifiable
  multi-turn GRPO loop and prints the held-out success/control metrics
  (`[WuBu OS-TOOL-RL] ... ok=1`).
- `--speech` runs the streaming hyperbolic DCT codec (with the lossy scalar
  quantization stage) over a deterministic tone and prints SNR/RTF
  (`[WuBu SPEECH] ... ok=1`).

Both modules were removed from the Gate AL library-only allowlist.

## Verification

```sh
make -j4 all && make -j4 fast
./scripts/check_all_headers.sh --json
./scripts/wubu_live_wiring_test.sh ./wubu_fast
WUBU_LIVE_SAN=1 ./scripts/wubu_live_wiring_test.sh ./wubu_fast   # ASan+UBSan+LSan CLI pass
```

`scripts/wubu_live_wiring_test.sh` trains a real checkpoint with `--fastpath`,
checks BPC/logit parity against `--no-fastpath`, runs standalone and
checkpoint-attached `--kv-recall`, and runs `--wizard-distill` from the real
checkpoint with exported donor shards and a JSON report.
