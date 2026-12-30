# WuBu Public Show-and-Tell Benchmarks

One command builds, trains, evaluates, exercises the KV path and `wubuos` tool
turns, and writes a sealed JSON + Markdown report. Nothing in the runner is
pre-recorded: every number is measured live in the worktree.

```bash
./scripts/wubu_public_showcase.sh --quick   # fast profile (~10 s)
./scripts/wubu_public_showcase.sh           # full profile
```

The runner builds `wubu_fast`, `wubuos_fast` and `test_kv_recall`, downloads
Karpathy's canonical TinyShakespeare when network is available (and falls back
to a deterministic repo-Markdown corpus offline), then:

1. trains a Poincaré arm and a parameter-matched Euclidean arm (`--euclid`)
   with the same architecture, steps, batch, workers, seed and corpus slices;
2. runs the live held-out `--eval` path and records BPC / PPL / `max_bn2`;
3. computes the exact model KV bytes/token from the checkpoint config and runs
   the live KVFS exact-needle bench plus the two-regime recall gate probe;
4. runs `wubuos --smoke --json` and seven live `wubuos --tool-eval` turns
   (four accepted expressions and three rejected unsafe/malformed ones);
5. writes `report.json`, `report.md` and `report.sha256` atomically into
   `--out` (default `showcase/`).

Output files are never written directly to the destination path: they are
produced in a scratch directory and renamed into place.

## Reproduced on

| Field | Value |
|---|---|
| Host | Intel Xeon (4 logical CPUs), 7.76 GiB RAM, Linux x86_64 |
| Compiler | `gcc (Debian 14.2.0-19) 14.2.0`, `-std=c11 -O3 -march=native` |
| Device | CPU (`--gpu-backend auto` → `cpu-fallback`) |
| Model preset | `--scale tiny` (2 layers, `d=64`, `H=8`, `ff=128`, `ctx=64`) |
| Corpus | TinyShakespeare, 1,115,394 bytes, SHA-256 `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed` |
| Split | head train / tail held-out val, disjoint |

## Reproduced numbers

### Step-matched Poincaré vs Euclidean

Both arms have **107,842 exact parameters**; the only difference is the
geometry (`euclidean_mode` = 0 vs 1). The Poincaré arm runs with the calibrated
hyperbolic geometry flags `--tangent-beta 4.0 --curv-init-frac 0.55`; the
Euclidean control is unchanged (those flags have no effect on it).  These are
**step-matched** numbers (same steps and tokens), not compute-matched; the
equal-wall-clock comparison is measured separately below.

| Metric | Quick Poincaré | Quick Euclidean | Full Poincaré | Full Euclidean |
|---|---:|---:|---:|---:|
| Steps | 120 | 120 | 400 | 400 |
| Batch × workers | 8 × 4 | 8 × 4 | 8 × 4 | 8 × 4 |
| Tokens seen | 61,440 | 61,440 | 204,800 | 204,800 |
| Train slice / val slice | 200,000 / 50,000 B | 200,000 / 50,000 B | 1,000,000 / 100,000 B | 1,000,000 / 100,000 B |
| Held-out val BPC | 3.4592 | 3.5120 | 2.9639 | 2.9803 |
| Held-out val PPL | 11.00 | 11.41 | 7.80 | 7.89 |
| Training best-val BPC | 3.4379 | 3.4870 | 2.9146 | 2.9401 |
| `max_bn2` | 0.20166 | 0.00000 | 0.20547 | 0.00000 |
| Learned curvatures `c_l` | 0.5950, 0.9276 | n/a | 0.6070, 0.8593 | n/a |
| Train wall time (observed) | 2.48 s | 2.06 s | 5.38 s | 4.65 s |
| Train throughput (observed) | 24,784 tok/s | 29,892 tok/s | 38,069 tok/s | 43,998 tok/s |

**Held-out BPC delta (Euclidean − Poincaré):** `+0.0528` in quick mode and
`+0.0164` in full mode (positive = Poincaré wins). The previous defaults
(`tangent_beta = 0.55`, curvature initialised at the `2·c_min_base` floor) lost
by `−0.0175` / `−0.0068`; see
[`docs/POINCARE_ABLATION.md`](POINCARE_ABLATION.md) for the diagnosis and the
full before/after measurements. The geometric arm holds interior-ball closure
(`max_bn2 ≈ 0.20`) with distinct learned shell curvatures; Euclidean is the
parameter-matched control.

### Equal-wall-clock Poincaré vs Euclidean (Phase 20 Lane 20)

Step-matched rows above are not comparable in compute: the Poincaré recurrence
costs more per token. The Poincaré arm runs 400 steps and the Euclidean arm is
given the wall-clock budget it needs to spend the same number of seconds
(steps scaled by the measured wall ratio). Medians over 5 interleaved runs on
the same corpus (the 4-vCPU host was also running other work, so wall time is
noisy; the CPU-time ratio is given alongside):

| Poincaré arm (400 steps) | Wall ratio | Equal-wall Euclid steps | Euclid BPC | Poincaré BPC | Winner |
|---|---:|---:|---:|---:|---|
| `--tangent-beta 4.0` | 1.342x | 537 | **2.9110** | 2.9702 | Euclidean by 0.0592 |
| default geometry | 1.420x | 568 | **2.8973** | 2.9871 | Euclidean by 0.0898 |

The CPU-time ratio is 1.452x (1.483x default) → 581 (593) Euclidean steps →
2.8955 BPC.  The Euclidean control is not handicapped (it ignores the geometry
flags) and no steps are skipped on either side.  **Verdict: Poincaré still
loses at equal wall clock** even after the C11 speed-up recorded in
[`docs/DEVILS_ADVOCACY_REPORT.md`](DEVILS_ADVOCACY_REPORT.md) (`wubu_model.c`
recurrence loop fusion + removal of per-op SIMD dispatch: Poincaré CPU
4.79 s vs 5.20 s per 400 steps, 1.58x → 1.48x overhead, BPC/`max_bn2`/
curvature unchanged).

### Exact KV footprint + recall

| Metric | Value |
|---|---|
| Exact model KV bytes/token | **1,024 B/token** |
| Formula | `n_layers * 2 * d_model * 4` = `2 * 2 * 64 * 4` (MHA, f32) |
| Two-regime evicted recall | `1.000` |
| Two-regime resident recall | `1.000` |
| Two-regime depth gap | `0.00` pp |
| Two-regime page-read ratio | `0.34375` (360,448 B read / 1,048,576 B full KV) |
| Two-regime probe bytes/token | `128.0` B/token (1,048,576 B / 8,192 tokens) |
| Two-regime `max_bn2` / `nan_inf` | `0.0311` / `0` |
| KVFS exact needle recall (quick) | `1.0000` (3/3 needles, 4,096 tok, 13 disk reads) |
| KVFS exact needle recall (full) | `1.0000` (4/4 needles, 8,192 tok, 39 disk reads) |

The two-regime numbers come from the deterministic 1 MiB high-entropy recall
probe (`test_kv_recall --gate`); the needle numbers come from the live
`wubu_fast --kv-fs-dir` bench. Neither is a trained long-context checkpoint.

### `wubuos` live tool turns

| # | Expression | Valid | Value | Error |
|---:|---|---|---:|---|
| 1 | `2 + 3 * 4` | true | 14 | — |
| 2 | `(10 - 2) * 3 + 1` | true | 25 | — |
| 3 | `100 / 4 - 5` | true | 20 | — |
| 4 | `7 * (8 - 3)` | true | 35 | — |
| 5 | `rm -rf /` | false | — | `unknown symbol` |
| 6 | `1 +` | false | — | `unexpected end of expression` |
| 7 | `$(id)` | false | — | `shell metacharacter` |

Runtime smoke (`wubuos_fast --smoke --json`): `ok=true`, `failures=0`,
`syscalls=1024`, `workers=4`, `result_digest=42cb40b089cd3b51`.

## Verifying the seal

The report JSON is sealed with the SHA-256 of its canonical payload (all
fields except `seal`):

```bash
cd showcase
sha256sum -c report.sha256
python3 - <<'PY'
import hashlib, json
doc = json.load(open("report.json"))
seal = doc.pop("seal")
canon = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
print("seal ok:", hashlib.sha256(canon.encode()).hexdigest() == seal["payload_sha256"])
PY
```

## Honest caveats

- **Small model, short schedule.** `--scale tiny` is 107,842 parameters trained
  for 120–400 steps on byte slices. The Poincaré win is ~0.016 BPC at 400 steps
  and ~0.053 BPC at 120 steps (5/5 seeds at 400 steps, see
  `docs/POINCARE_ABLATION.md`); treat this as a reproducibility harness, not a
  scaling law.
- **Wall-clock cost.** The Poincaré recurrence is slower per token than the
  matched Euclidean arm (about 1.15–1.5x wall time depending on host load); the
  comparison is matched on architecture, tokens, steps and seed, not on wall
  seconds.
- **CPU only here.** All numbers above were measured with
  `--gpu-backend auto` resolving to `cpu-fallback` on a 4-vCPU host. The
  runner accepts `--device cuda|rocm|auto`, but no GPU backend was validated on
  this box.
- **KV recall is a deterministic probe.** The recall/bytes ratio comes from
  synthetic high-entropy KV fixtures, not from the trained model's attention
  on a long document. `wubu_kv_recall` is not wired into the `wubu_fast`
  training/inference loop.
- **`wubuos` tool turns are the standalone verifier.** The seven turns exercise
  `wubuos --tool-eval` and the runtime smoke, not the language-model
  generation loop.
- **Analytical KV footprint.** "Exact KV bytes/token" is computed from the
  checkpoint config (MHA / GQA / MLA aware, f32). It excludes transient
  activations, allocator overhead and pager metadata.
- **Corpus split.** TinyShakespeare is split head/tail into disjoint byte
  slices; no deduplication or overlap scrub beyond that disjointness is done.
- **Wall times vary** with host load; BPC values are deterministic for a fixed
  seed and build.

## Related gates

- `make eval-kv-recall` — Gate AG two-regime paged-KV recall gate.
- `make eval-wubuos` — `wubuos` runtime smoke gate.
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` — full regression suite.

## Scorecard macro `acc_norm` below random: root cause and scoring fix

Measured on a copy of `/workspace/wubu-live/checkpoints/wubu.best.wubu`
(step 50356; 1,201,224 params; 4L, d=128, H=16, ff=256, ctx=128,
`attn_window=16`, byte vocab 256; weights 4.58 MiB; disk 16,796,610 B
including optimizer state; retained KV 524,288 B). Nothing in the runner is
pre-recorded; all numbers below come from live runs in this worktree.

### Diagnosis (scoring, not label alignment or prompt format)

* Label alignment is correct on all seven benchmarks: the parsed gold indices
  match the Hugging Face `answerKey`/`label`/`answer` fields for ARC,
  HellaSwag, PIQA, MMLU-Redux, GSM8K and HumanEval.
* Prompt formatting is the shared structured template (`Question: ...` /
  `Answer:`, `Goal: ...` / `Best solution:`, `ctx` / `Most plausible
  continuation:`), and `acc_norm` ranks on byte-normalised `mean_logp`.
* The below-baseline macro was driven by `humaneval`. Its distractors were two
  one-line stubs (`pass`, `raise NotImplementedError`) plus a functional
  superset of the gold (`canonical + "\n    return None"`). The stubs sit far
  outside the gold's byte-length bucket and the superset is still a correct
  solution, so the byte-normalised log-probability collapsed to **7.32%**
  (12/164) against 25% chance (one-sided p < 1e-8). That alone costs ~2.5 pp on
  the equal-benchmark macro.

### Fix

HumanEval distill now builds the three distractors from *other items'*
canonical solutions in the closest byte-length bucket (`_build_humaneval_items`),
with the mutated-sibling builder kept only as a small-pool fallback. Cross-item
distractors do not carry the lexical prior of a mutation (`==` is more frequent
than `!=` in code), so a model without function-specific knowledge lands near
the 25% chance baseline.

### Before / after on the checkpoint copy (n=200, HumanEval n=164)

| benchmark | before acc_norm | after acc_norm | random |
|---|---:|---:|---:|
| arc_easy | 30.50 | 30.50 | 25.04 |
| arc_challenge | 20.50 | 20.50 | 25.04 |
| hellaswag | 27.00 | 27.00 | 25.00 |
| piqa | 50.50 | 50.50 | 50.00 |
| mmlu_redux | 23.00 | 23.00 | 25.00 |
| gsm8k | 20.50 | 20.50 | 25.00 |
| humaneval | 7.32 | **25.00** | 25.00 |
| equal-benchmark macro | 25.62 | 28.14 | 28.58 |
| stratified macro | 26.00 | 29.54 | 30.01 |

HumanEval rises **+17.68 pp** (`12/164` → `41/164`) and is no longer
statistically below chance (p = 0.50 vs 25%). The macro remains at chance —
**25.00% HumanEval is not a beat-chance claim**, and the equal-benchmark and
stratified macros (`28.14` vs `28.58`; `29.54` vs `30.01`) remain below the
random baseline because ARC-Challenge, MMLU-Redux and GSM8K also sit at or
below chance. No gate threshold was changed.

### Training supervision fix (wired into the daemon default mix)

The default profile streamed prompt-only columns: `PleIAs/SYNTH` `query`
(question, no answer) and `open-r1/OpenR1-Math-220k` `problem` (problem, no
solution) — 40% of the mix carried no supervision. `stream_parquet.py` now
accepts `+`-joined field specs, `hf_omni_catalog.stream_field` prefers the
answer-bearing columns (`query+synthetic_reasoning+synthetic_answer`,
`problem+solution+answer`), and the `wubu_daemon.sh` fallback loop_config uses
the same fields.

Matched pilot (copy of the same checkpoint; 64 steps, 65,536 tokens, batch 8,
workers 2, lr 0.0008, seed 1234, same params/disk; per-domain BPC, never
pooled):

| domain | base | prompt-only fields | answer-bearing fields |
|---|---:|---:|---:|
| fineweb | 2.6124 | 2.6221 | 2.6314 |
| synth | 2.8120 | 2.7281 | **2.3891** |
| code | 2.5335 | 2.6829 | 2.7098 |
| math | 3.1405 | 2.5793 | 2.6666 |
| overall | 2.5628 | 2.5711 | 2.5889 |

The answer-bearing stream is a supervision-correctness fix, not a claimed
Pareto win at matched tokens: it improves `synth` and beats the base model on
`math`, but `fineweb` and the pooled BPC are slightly worse than the prompt-only
arm in this 64-step pilot. Efficiency: 1,201,224 params, 4.58 MiB weights,
16.8 MB checkpoint on disk (with optimizer state), ~37.6 MiB peak RSS during
eval, 1169 tok/s train (0.86 ms/token wall, 0.72 ms/token CPU) and 500 tok/s
generation (2.0 ms/token). Host has no RAPL/perf interface, so energy per
token is not measurable here.

Gate **DB** (`tests/test_eval_scorecard_beat_chance.py`) pins both fixes:
HumanEval choices are unique, stub-free, length-matched, and the default
stream profile carries answer-bearing fields.

### Scoring audit fixes (Gate DB hardening)

- `_build_humaneval_items` now enforces `MAX_CHOICE_SPREAD_BYTES = 64` over the
  chosen set, not just offline rows. On the live 164-row HumanEval pool the
  worst choice spread was **289 bytes (4 items over 64)** before the cap and
  **62 bytes (0 over)** after; every item still has 4 unique choices.
- `resolve_text_field` resolves each `+`-spec part by exact (case-insensitive)
  column name only. Missing parts (`"problem+missing"`) contribute nothing
  instead of aliasing unrelated columns like `answer`/`query`; the old behavior
  duplicated text.
- The HumanEval gate checks `choices[gold]` against the source
  `canonical_solution` rather than the tautological `gold == canonical_index`.
  The degenerate-body fallback is exercised through the live
  `_build_humaneval_items` path; the dead `_make_humaneval_item` helper was
  removed.
- A macro-arithmetic gate recomputes `25.62`/`28.14` from the seven published
  rows, catching the `mmlu_redux` before-value discrepancy (`23.00` in this
  table is the reproducible value; a report quoting `25.00 -> 23.00` was
  stale).
