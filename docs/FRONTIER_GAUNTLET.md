# WuBu Frontier Gauntlet

Status: shipped (Phase 12 Lane 1).

`scripts/wubu_frontier_gauntlet.py` is the automated, **unmodified external**
benchmark gauntlet for sealed `.wubu` checkpoints. It compares WuBu against the
published Qwen2.5-0.5B, Qwen3-0.6B, Gemma 4 E4B, and Claude Opus 5.5 target
rows by driving the upstream benchmark harnesses themselves — never a local
quiz generator — and emits a SHA-256 provenance manifest for every score.

## 1. The six upstream suites

| Suite | Upstream harness (unmodified) | Entrypoint recorded in the plan | Protocol |
|---|---|---|---|
| `lm_eval` | [huggingface/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | `lm_eval --model local-completions` | MMLU, MMLU-Pro, GSM8K, ARC-C, HellaSwag, GPQA-Diamond, AIME 2024/2025 (task list configurable) |
| `evalplus` | [evalplus/evalplus](https://github.com/evalplus/evalplus) | `evalplus.evaluate --backend openai --greedy` | HumanEval+ and MBPP+ pass@1 |
| `ruler` | [NVIDIA/RULER](https://github.com/NVIDIA/RULER) | `bash <ruler-root>/run.sh <model> synthetic` | 13 RULER tasks at 1M context (context list configurable; default ends at 1000000 tokens) |
| `livecodebench` | [LiveCodeBench/LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) | `python -m lcb_runner.runner.main --evaluate --release_version release_v2` | LiveCodeBench pass@1 |
| `swebench` | [SWE-bench/SWE-bench](https://github.com/SWE-bench/SWE-bench) | `python -m swebench.harness.run_evaluation` | SWE-bench Verified (`SWE-bench/SWE-bench_Verified`) |
| `wubuos` | in-repo | `bash scripts/wubu_os_smoke.sh <wubuos>` | WuBuOS runtime smoke gate |

The gauntlet does not generate, paraphrase, or filter benchmark questions. Each
suite plan records the exact upstream `argv` and the SHA-256 of the installed
upstream entrypoint (module tree for Python packages, `run.sh` for RULER,
binary + smoke script for `wubuos`). A missing harness fails closed
(`missing_harness`) instead of producing a synthetic score.

`--model-id` names the model as seen by the harness (default
`wubu-<checkpoint-sha-prefix>`); the checkpoint is served through an
OpenAI-compatible completions endpoint (`--endpoint`, default
`http://127.0.0.1:8000/v1/completions`). SWE-bench requires an agent
predictions JSONL (`--swebench-predictions`); the runner never fabricates
patches.

Every scored metric carries exact Wilson 95% lower/upper bounds and a
fail-closed planted-failure check. The validator recomputes the interval from
its own `correct/n` counts and rejects bounds that do not match, so a
fabricated interval cannot be certified. A candidate passes only when its
Wilson lower bound is strictly above both the random and constant-answer
controls; matching or overlapping either baseline is rejected (for `lm_eval`
rows the constant-answer control is the one-sided 95% Wilson upper limit of the
balanced-key expectation `n / choices` when the answer key is not exposed).
A scored metric must declare `statistical: true` and carry a boolean
planted-failure verdict; only the local `wubuos` smoke gate is exempt. Missing
exact `correct/n` counts from an executed upstream artifact fail validation
rather than producing an approximate interval. A deterministic JSONL scorecard
is written beside the report (override with `--scorecard-jsonl`).

## 2. Published targets and honest nulls

`research/frontier_gauntlet_targets.json` (schema
`wubu.frontier.targets/1`) holds the published rows:

- `Qwen2.5-0.5B`, `Qwen3-0.6B`, `Gemma-4-E4B` — transcribed from
  `research/leaderboard_targets.json` (Qwen3 Technical Report Table 8,
  Qwen2.5 blog, Gemma 4 model card).
- `Claude-Opus-5.5` — transcribed from the Claude Opus 5.5 System Card
  (Table 8.1.A / pp. 174-175), the Kaggle SWE-bench Verified leaderboard
  (Claude Opus 5.5 Max + mini-swe-agent), and the Epoch AI GPQA transparency
  data.

Every non-null target carries a `source` key that resolves to a URL inside the
same model entry. Unreported cells are `null` with an explanatory note and are
never rendered as `0` or guessed. `--verify-targets-only` validates the file and
prints its SHA-256; the same digest is recorded in every report manifest.

## 3. SHA-256 provenance manifest

Each report contains a `manifest` block (`wubu.frontier.manifest/1`) whose
`manifest_sha256` is the SHA-256 of the canonical manifest payload:

- checkpoint source path, size, SHA-256, sealed read-only copy path/SHA-256/mode,
  and before/after verification proving the byte stream never changed;
- `wubu_fast` and `wubuos` binary digests (present or absent);
- the targets file digest and published number count;
- for every suite: upstream repo URL, entrypoint, resolved path, harness
  SHA-256, detected version, and availability;
- the deterministic plan digest (`plan.plan_sha256`, computed with sorted keys
  and no timestamps);
- config fingerprint, seed, Python version/executable, platform, git HEAD;
- SHA-256 of every collected result artifact and every subprocess log;
- per-suite status, metrics, and subprocess exit codes.

The plan digest is a pure function of the configuration and the checkpoint
SHA-256, so two operators replaying the same configuration get a
byte-identical plan.

## 4. Sealed checkpoint handling

- The source checkpoint is hashed, copied to
  `<artifact-dir>/sealed/sealed_checkpoint.wubu`, and chmodded read-only.
- The copy's SHA-256 must equal the source SHA-256; otherwise the run aborts
  with exit code `10`.
- After planning/execution both files are re-hashed and the copy's mode is
  re-checked. Any mutation aborts the run.
- The `-o` report path is **never opened for writing directly**. The report is
  written to a sibling temp file (`.<name>.*.tmp`), fsynced, and atomically
  `os.replace`d only when validation passes. A failed run leaves an existing
  report untouched.

## 5. Usage

```bash
# Deterministic offline self-test (no checkpoint, network, or harness needed)
python3 scripts/wubu_frontier_gauntlet.py --self-test

# Validate the published target document
python3 scripts/wubu_frontier_gauntlet.py --verify-targets-only

# Live checkpoint mode: seal the checkpoint, build the plan, emit provenance
python3 scripts/wubu_frontier_gauntlet.py \
  --checkpoint checkpoints/wubu.wubu \
  --out obj/gate/frontier_gauntlet.json

# Full run: execute the upstream harnesses (requires them to be installed)
python3 scripts/wubu_frontier_gauntlet.py \
  --checkpoint checkpoints/wubu.wubu \
  --endpoint http://127.0.0.1:8000/v1/completions \
  --execute --out obj/gate/frontier_gauntlet.json

# Local WuBuOS suite only (works without any external harness)
python3 scripts/wubu_frontier_gauntlet.py \
  --checkpoint checkpoints/wubu.wubu --suites wubuos --execute

# Makefile wrapper
make eval-frontier-gauntlet
```

Upstream prerequisites for `--execute`:

- `pip install lm-eval evalplus livecodebench swebench`
- `git clone https://github.com/NVIDIA/RULER third_party/RULER`
  (or point `--ruler-root` at an existing checkout)
- `make wubuos` for the local suite
- an OpenAI-compatible completions server serving the sealed checkpoint

## 6. Report shape

`wubu.frontier.report/1` contains:

- `live_checkpoint`, `executed`, `generated_unix`, `seed`, `config`,
  `config_fingerprint`
- `checkpoint` (digests + sealed copy + verification)
- `targets` / `targets_sha256` (models list, reference number count)
- `harnesses` (per-suite detection with entrypoint SHA-256)
- `plan` (deterministic per-suite `argv`, parsers, expected metrics)
- `suites` (status ∈ `planned`, `passed`, `failed`, `missing_harness`; steps
  with exit codes, durations, stdout/stderr digests; parsed metrics)
- `metrics` (flat metric map) and `comparison` (per target model: measured,
  target, `delta_pp`, `win`/`lose`/`tie`, `no_published_target`,
  `target_unreported`)
- `manifest` / `manifest_sha256`
- `validation` (`passed`, `problems`)

## 7. Exit codes

| Code | Meaning |
|---:|---|
| 0 | success / self-test pass |
| 10 | checkpoint missing, empty, or mutated |
| 11 | published targets document invalid |
| 12 | harness missing |
| 13 | executed suite failed or report validation failed |
| 14 | malformed input / self-test failure |
| 16 | invalid configuration |

## 8. Self-test coverage

`--self-test` runs deterministically offline and verifies:

- canonical JSON/digest behaviour and rejection of non-finite JSON;
- exact Wilson 95% lower/upper intervals and rejection of planted random and
  constant-answer baselines;
- deterministic JSONL scorecard rendering bound to the checkpoint and manifest;
- the published targets document plus malformed fixtures (missing schema,
  unknown source, null without note, missing required model, non-finite value);
- config range/duplicate/unknown checks;
- plan determinism and coverage of all six upstream harnesses, including the
  1M RULER context and `SWE-bench/SWE-bench_Verified`;
- the zero-custom-quiz-wrapper invariant (every suite invokes its upstream
  entrypoint and declares `custom_quiz_wrapper: false`);
- atomic `-o` writes: a failed run leaves an existing report untouched and
  leaves no temp files behind;
- read-only checkpoint sealing, digest equality, and mutation detection;
- a live end-to-end `--execute` run of the local `wubuos` suite against a
  sealed checkpoint, plus plan-only mode leaving `executed: false`;
- published-target comparison arithmetic, including unreported/null targets
  never being coerced to zero.

## 9. Verification

```bash
make clean && make -j4 all && make -j4 fast
python3 scripts/wubu_frontier_gauntlet.py --self-test
python3 tests/test_frontier_gauntlet_contract.py
make -j4 test_frontier_gauntlet && ./test_frontier_gauntlet
./scripts/check_all_headers.sh --json
```
