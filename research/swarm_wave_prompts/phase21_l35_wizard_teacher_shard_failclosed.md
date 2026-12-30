You are an Agentastic Swarm worker for ~ WuBu ~ (`WuBuPreTrain`).
MANDATORY INVARIANTS (read AGENTS.md first):
1. ZERO version coding (no numeric version suffixes or dotted version tags) anywhere in filenames, binaries, C structs/functions/macros, or code.
2. ZERO hardcoded manifold constants or hyperparameters — everything must be config/CLI/tensor-driven.
3. For any live web research, use `/home/box/.cargo/bin/keenable search "..."` and `keenable fetch` (and `/home/box/.local/bin/fxread` for X URLs).
4. Before finishing, run the fast feature gates in this worktree and fix any failure:
   - `make -j4 all && make -j4 fast` (0 warnings under `-Werror`)
   - `./scripts/check_all_headers.sh`
   - only the new/modified tests and the targeted gate for this lane
5. Commit cleanly on this branch (do NOT push to GitHub, do NOT touch `/workspace/WuBuPreTrain` main).

--- TASK ---
# Phase 21 Lane 35: fail-closed safetensors teacher-shard validation before wizard absorption

Work in `/workspace/WuBuPreTrain-phase21-l35` on branch
`feat/phase21-l35-wizard-teacher-shard-failclosed`, starting from `main` at commit
`aee0891`.

Do not touch main, push, or use another lane's worktree. This lane is disjoint
from the running lanes and from Lane 34:
- `phase21_l32_wubuos_shell_effect_gate` owns `src/wubu_os_shell.*`,
  `include/wubu_os_shell.h`, `tests/test_wubu_os_shell.c`,
  `scripts/wubu_os_shell_gate.py`, `docs/WUBUOS_SHELL_SESSION.md`.
- `phase21_l33_wizard_training_receipt` owns `include/wubu_wizard_train.h`,
  `src/wubu_wizard_train.c`, `src/wubu_wizard_main.c`,
  `tests/test_wizard_train.c`, `scripts/wubu_wizard_distill_gate.py`,
  `docs/WIZARD_TRAIN.md`.
- `phase21_l34_wubuos_agent_audit_cli` owns `src/wubu_os_main.c` and the
  `--agent-turn` CLI path.
- This lane owns only `include/wubu_wizard_shard.h`,
  `src/wubu_wizard_shard.c`, a new `tests/test_wizard_shard.c`, a new focused
  shard gate under `scripts/`, a new `docs/WIZARD_SHARD.md`, and the README
  entry. Do **not** edit `src/wubu_wizard_train.*`, `src/wubu_wizard_main.c`,
  `src/wubu_wizard_distill.*`, `src/wubu_wizard_trace_ingest.*`, or any
  `src/wubu_os_*` file.

## Measured weakness (verified on aee0891)

The safetensors shard reader that wizard training uses for its teacher inputs
accepts structurally invalid files:

- `wubu_shard_parse_header_buf()` (`src/wubu_wizard_shard.c:250-303`) never
  checks for duplicate tensor names, never checks that `data_offsets` spans are
  disjoint, and never checks that decoded spans fit the file. Crafting an
  in-memory header with two entries both named `"a"` at `[0,8]` gives:
  `duplicate+overlap rc=0 count=2 name0=a name1=a` (and
  `wubu_shard_find()` silently returns the first).
- `wubu_shard_load_header()` (`src/wubu_wizard_shard.c:305-331`) derives
  `file_size` with `fseeko`/`ftello` only **after** parsing and never validates
  the tensor spans against it. A file with `file_size=62`, `data_base=62` and a
  tensor span `[62,70)` returns `load_header rc=0` with
  `out_of_bounds=1` — a truncated teacher shard is accepted as valid.
- `decode_raw_to_f32()` (`src/wubu_wizard_shard.c:354-374`) copies F32/F16/BF16
  bits without a finite check, and `wubu_shard_read_tensor_slice()`
  (`:376-451`) ignores its `shard` argument (`(void)shard;`). Non-finite
  teacher values are therefore accepted into `wubu_plato_absorb_mother_seed_slice()`.
  That contradicts the safetensors spec, which explicitly says tensor values
  are not checked and NaN / ±Inf can be present in an otherwise valid file.
- `__metadata__` is skipped without validation (`src/wubu_wizard_shard.c:275-276`)
  and the header-size cap is a hardcoded 64 MiB literal
  (`src/wubu_wizard_shard.c:314`) rather than a config field.

Reproduce the structural gaps directly (do not leave files in the repo):
1. Build a header-only JSON with two tensors named `"a"` and overlapping
   `[0,8]` spans in Python, then call
   `wubu_shard_parse_header_buf()` from a temporary C probe.
2. Write the same file without the 8-byte payload and call
   `wubu_shard_load_header()`; observe `rc=0`, `file_size=62`, and a tensor
   span extending past EOF.

Consequence: a corrupt/ambiguous/truncated or non-finite teacher shard can
reach the wizard distillation loop instead of failing closed at the input
boundary.

## Research hop (Keenable primary sources, fetched live)

- **safetensors README (format specification)**,
  <https://github.com/safetensors/safetensors/blob/main/README.md> — duplicate
  keys are disallowed, tensor addresses must not overlap, there is a header
  size limit, and tensor values (including NaN / ±Inf) are not checked by the
  format parser.
- **safetensors issue #875 — "deserialize accepts a header with a duplicate key"**,
  <https://github.com/safetensors/safetensors/issues/875> — measured across
  language parsers that duplicate tensor names can be accepted and silently
  resolve to the first or last occurrence; parsers must reject them explicitly.
- **The Illusion of Safe Tensors: Why Valid Model Files Still Need Numerical
  Checks**, <https://m00dy.sh/notes/the-illusion-of-safe-tensors> — a file can
  pass every structural schema check and still carry NaN / ±Inf values that
  poison or corrupt downstream kernels. The native consumer needs a
  value-level boundary check in addition to schema validation.

Design lesson for WuBu: the wizard training pipeline must validate the teacher
shard's manifest (no duplicates, no overlapping/out-of-bounds spans, bounded
header) and optionally stream the selected tensor for NaN / ±Inf **before**
Poincaré absorption, all from config-driven limits.

## Goal

1. **Config-driven validation API** in `include/wubu_wizard_shard.h`:
   - `WuBuShardValidationCfg` with caller-supplied `max_header_bytes`,
     `require_finite`, `max_values_scan`, duplicate/overlap/out-of-bounds
     rejection switches, and a default-config helper.
   - `WuBuShardValidationReport` with counters (`tensors_checked`,
     `duplicate_names`, `overlapping_spans`, `out_of_bounds_spans`,
     `values_scanned`, `nan_values`, `inf_values`, `header_bytes`, `ok`).
   - Validation entry points (names are yours, timeless):
     - manifest/header validation against a known `file_size`;
     - value-level finite scan for one tensor, streaming through the existing
       bounded slice reader in `WUBU_SHARD_SLICE_BUF_BYTES`-bounded chunks.
   - No literal limits in the implementation paths; defaults belong in the
     default-config helper and can be overridden by callers.
2. **Close the measured structural holes.**
   - `wubu_shard_parse_header_buf()` rejects duplicate tensor names and
     overlapping `[begin,end)` tensor spans (and rejects zero-sized/invalid
     dtype/shape/offset combinations it already rejects, preserving those).
   - `wubu_shard_load_header()` obtains the real file size first, rejects a
     header over `max_header_bytes`, and rejects every tensor span whose
     `data_begin + data_len` overflows or exceeds `file_size`.
   - `wubu_shard_read_tensor_slice()` uses `shard->file_size` when `shard` is
     non-NULL to reject out-of-bounds spans before any read, instead of
     ignoring `shard`.
   - Preserve `wubu_shard_write()` output's round-trip, `wubu_shard_stream_*`
     behavior and all existing valid-file reads.
3. **Value-level finite gate.** Add a streaming function that reads a selected
   tensor (or all tensors) in bounded chunks, counts NaN and +Inf/-Inf, and
   fails closed when `require_finite` is set. Keep the existing raw read
   functions' semantics unchanged so callers can opt into validation.
4. **Wire the default path for teacher loads.** Make the hardened structural
   checks apply by default in `wubu_shard_load_header()` so existing wizard
   training callers immediately fail closed on corrupt teacher shards without
   editing `wubu_wizard_train.*` (that file is owned by Lane 33). Provide the
   finite scan as an explicit opt-in call for callers/gates.
5. **Tests** in new `tests/test_wizard_shard.c` (the Makefile pattern rule
   builds `./test_wizard_shard` automatically):
   - clean shard written by `wubu_shard_write()` loads and round-trips;
   - duplicate tensor name rejected;
   - overlapping tensor spans rejected;
   - truncated payload / span past EOF rejected;
   - header larger than `max_header_bytes` rejected;
   - NaN, +Inf and -Inf F32 values counted and rejected under `require_finite`;
   - a clean control passes the same finite scan;
   - malformed shape/offset arithmetic (overflow, dtype size mismatch) still
     rejected; zero-risk large-shape overflow cases do not crash.
6. **Targeted gate** `scripts/wubu_wizard_shard_gate.py --self-test`: create
   temp malformed shards, drive `./test_wizard_shard` (JSON output) and assert
   each planted bad case is rejected while the clean control is accepted.
   Report the validation counters; do not weaken any existing gate.
7. **Measure before and after** with exact commands and numbers: the `13a78ee`
   `duplicate+overlap rc=0` and `load_header rc=0` truncated-file results, then
   the rejected results on the new branch. Optionally show that
   `wubu_wizard_train --teacher <truncated>` now fails at header validation.
   Do not claim a model-quality improvement.
8. Keep D10/D11/D12 and long-context NIAH (`2/4 = 50%`, one-sided
   `p = 0.2617`) as `CONFIRMED_WEAKNESS` unless a real checkpoint beats chance
   at `p < 0.05`.

## Documentation

Add `docs/WIZARD_SHARD.md` and a README entry covering the format invariants
checked, the config/report fields, the finite-scan semantics, exact before/after
commands and numbers, and the honest caveat: this is parser/value validation of
untrusted teacher input, not a provenance or semantic-safety guarantee, and
`__metadata__` remains untrusted text even when well-formed.

## Required feature verification (fast only)

Run only focused checks; never run `scripts/wubu_regression_eval.sh`.

- `make -j4 all && make -j4 fast` with `-Werror` clean.
- `./scripts/check_all_headers.sh`
- `./test_wizard_shard` (and `./test_wizard_shard_san` if available), plus
  `python3 scripts/wubu_wizard_shard_gate.py --self-test`.
- Reproduce the malformed-shard rejection and the clean-shard acceptance.
- NEVER run the full `scripts/wubu_regression_eval.sh`.

## Rules

- Timeless names only; no numeric version suffixes or dotted version tags in
  filenames, binaries, structs, functions, macros, or code.
- No hardcoded manifold constants or hyperparameters — every bound and policy
  switch comes from config, with defaults only in `*_default_cfg`.
- Do not edit `src/wubu_wizard_train.*`, `src/wubu_wizard_main.c`,
  `src/wubu_wizard_distill.*`, `src/wubu_wizard_trace_ingest.*`,
  `tests/test_wizard_train.c`, `tests/test_wizard_distill.c`, or any
  `src/wubu_os_*` file.
- Do not touch `/workspace/WuBuPreTrain` main, do not push, and do not run the
  full regression script.
- Remove untracked test binaries and temporary shards before committing,
  inspect the staged diff for secrets and unrelated changes, and commit cleanly
  on `feat/phase21-l35-wizard-teacher-shard-failclosed` only.
