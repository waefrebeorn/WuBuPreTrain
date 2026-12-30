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
# Phase 21 Lane 33: verified training receipt binding a wizard run to its verified trace, corpus, teacher and checkpoint

Work in `/workspace/WuBuPreTrain-phase21-l33` on branch
`feat/phase21-l33-wizard-training-receipt`, starting from the finished
`phase21_l27_wizard_absorb_baseline` commit `cba4939`
(`feat/phase21-l27-wizard-absorb-baseline`), so the receipt records the
`base_bpc -> absorbed_bpc -> student_bpc` chain that l27 added.

Do not touch main, push, or use another lane's worktree. This lane is disjoint
from the running merge train and from the two running lanes:
- `phase21_l30_wubuos_agent_audit_chain` owns `src/wubu_os_agent.*`,
  `tests/test_wubu_os_agent.c`, `scripts/wubu_os_agent_gate.py`,
  `docs/WUBUOS_AGENT.md`, `docs/WUBUOS_AUDIT_LOG.md`.
- `phase21_l31_wizard_trace_outcome_filter` owns
  `src/wubu_wizard_trace_ingest.*`, `tests/test_wizard_trace_ingest.c`,
  `docs/WIZARD_TRACE_INGEST.md`, and the `--wizard-trace-ingest` path inside
  `src/wubu_os_main.c`.

Therefore: do **not** edit `src/wubu_wizard_distill.*`,
`src/wubu_wizard_shard.*`, `src/wubu_wizard_trace_ingest.*`, `src/wubu_os_*`,
`src/wubu_continual_train.*`, `src/wubu_main.c`, or `src/wubu_wizard_main.c`'s
`--distill` path. Do not relaunch or duplicate finished lanes. Do not run the
full `scripts/wubu_regression_eval.sh`.

## Measured weakness (verified on `aee0891`, unchanged at `cba4939`)

The wizard trainer produces a report and a checkpoint that cannot be tied back
to the inputs that produced them:

- `WuBuWizardTrainReport` (`include/wubu_wizard_train.h:82-114`) and
  `write_report_json()` (`src/wubu_wizard_main.c:418-449`) contain only numeric
  metrics — no corpus digest, teacher digest, warm-start digest, config
  fingerprint, trace head, or checkpoint digest.
- The one digest the CLI does handle is thrown away: `--trace-head` is parsed
  in `wizard_apply_trace_cli()` (`src/wubu_wizard_main.c:111-163`) and used to
  verify the ingested trace, but the verified head is never copied into
  `WuBuWizardTrainConfig` or into the report. `rg -in "sha256|digest"
  src/wubu_wizard_train.c src/wubu_wizard_main.c` returns only that one
  `wubu_wizard_trace_parse_hex` hit.
- The checkpoint writer stores no training provenance beyond `created_unix`
  (`src/wubu_model.c:11501-11519`).
- Consequence: after
  `wubu_wizard_train --trace trace.jsonl --trace-head H --save student.wubu --report report.json`
  neither the report nor `student.wubu` records the verified head, the corpus
  bytes, the teacher shard, or the checkpoint digest. Swapping the corpus (or a
  different trace with the same metrics) is indistinguishable, and an offline
  verifier cannot check that a released checkpoint came from the verified trace
  that was ingested.

Reproduce on `cba4939` (record the exact commands and output): run a short
tiny-preset `wubu_wizard_train` with a verified `--trace` + `--trace-head` and
`--save`; show the report JSON has no `*_sha256`, no `trace_head` and no
`checkpoint_sha256`, and that the checkpoint has only `created_unix`
provenance.

## Research hop (Keenable primary sources, fetched live)

- **Verifiable Fine-Tuning for LLMs: Zero-Knowledge Training Proofs Bound to
  Data Provenance and Policy**, <https://arxiv.org/html/2510.16830> — a policy
  manifest binds dataset commitments, preprocessing, the sampler/seed and the
  optimizer hyperparameters; the manifest hash is a public input and a verifier
  checks data and configuration. WuBu does not need the ZK layer, but the
  manifest/receipt idea is exactly the missing artifact here.
- **OPEN: bitwise-auditable language-model training**,
  <https://raw.githubusercontent.com/gensyn-ai/open-transformers/main/README.md>
  — a commit-keyed audit kit with SHA-256 manifests binding code, artifacts and
  trajectories; verification prints `MATCH` / `MISMATCH` against pinned hashes.
- **shuddhi — prove what your model was trained on**,
  <https://github.com/agentanywhere/shuddhi> — provenance gating over training
  corpora: bind the exact corpus used to the released artifact.

Design lesson for WuBu: a deterministic SHA-256 receipt over the exact input
bytes (corpus, validation corpus, teacher shard, warm-start), the resolved
config, the verified trace head, and the saved checkpoint closes the provenance
gap and composes with the l23 trace export / l26 session persistence / l31
outcome-filtered corpus chain.

## Goal

1. **Digest the real inputs.** In `wubu_wizard_train_run()`, compute SHA-256
   over the exact bytes read for `train_path`, `val_path`, `teacher_path` and
   `warm_start_path` when provided; mark synthetic corpora explicitly (e.g.
   `train_synthetic` / `val_synthetic` flags with a zero digest) so synthetic
   bytes are never confused with a pinned file.
2. **Digest the output and the config.** When `--save` succeeds, hash the
   written checkpoint bytes (`checkpoint_sha256`); compute a canonical
   `config_sha256` over all resolved numeric config fields and the seed; carry
   the CLI's verified `--trace-head` into the report as lowercase hex. Reuse an
   existing SHA-256 primitive or add one local helper — never a stub.
3. **Report fields.** Extend `WuBuWizardTrainReport` with the digest/flags
   fields and emit them in `write_report_json()`; all existing numeric report
   fields and gate decisions must stay unchanged (the no-receipt path is
   byte-identical apart from the new fields).
4. **Receipt file.** Add a config/CLI `--receipt PATH` that writes a
   deterministic JSON receipt with a timeless schema tag (e.g.
   `wubu_wizard_train`), the status, the seed, the l27 chain (`base_bpc`,
   `absorb_bpc_gain`, `absorbed_bpc`, `student_bpc`, `bpc_gain`,
   `retention_bpc_gain`), the digests above, and the verified trace head.
   Deterministic key order, no wall-clock timestamps, no locale-dependent
   formatting.
5. **Fail-closed verification mode.** Add a verify entry point and CLI flag
   (`--verify-receipt PATH`, plus `--expect-train-sha256 HEX` /
   `--expect-checkpoint-sha256 HEX`) that recomputes the digests from the files
   on disk and rejects any mismatch, missing file, malformed receipt, or
   non-finite value with a non-zero exit. Verification must never train.
6. **Backward-compatible API.** No signature changes to
   `wubu_wizard_train_run()`; add report fields and optional config fields only
   so existing callers and tests keep working.
7. **Tests** in `tests/test_wizard_train.c`:
   - report digests equal an independent SHA-256 over the same corpus bytes
     (write known-byte files);
   - receipt write -> verify round-trips cleanly;
   - flipping one corpus byte, one teacher byte, or one checkpoint byte makes
     verification fail closed;
   - a receipt whose trace head disagrees with the pinned head fails;
   - no-receipt behavior reproduces the historical numeric report exactly.
8. **Gate.** Extend `scripts/wubu_wizard_distill_gate.py` (or add a focused
   wizard-train receipt gate) with the new receipt fields and a `--self-test`
   planted failure (tampered corpus / changed checkpoint digest). Do not weaken
   any existing gate bar.
9. **Measure before and after** with exact commands and numbers: the report /
   receipt before (no digests) vs after (digests), and a planted mismatch
   rejection. Do not claim a model-quality win from a provenance change.
10. Keep D10/D11/D12 and long-context NIAH (`2/4 = 50%`, one-sided `p = 0.2617`)
    as `CONFIRMED_WEAKNESS` unless a real checkpoint beats chance at `p < 0.05`.

## Documentation

Update `README.md` and `docs/WIZARD_TRAIN.md` with the receipt schema, the CLI
flags, exact before/after commands and numbers, the verification contract
(MATCH / MISMATCH, fail closed), and the honest caveat that this is a
deterministic SHA-256 manifest — not a cryptographic training proof, and not a
guarantee that the optimizer actually followed the declared config.

## Required feature verification (fast only)

Run only focused checks; never run `scripts/wubu_regression_eval.sh`.

- `make -j4 all && make -j4 fast` with `-Werror` clean.
- `./scripts/check_all_headers.sh`
- `./test_wizard_train` (and its sanitizer build if available),
  `make eval-wizard-train`, and the receipt gate `--self-test`.
- Reproduce the digest round-trip and the planted mismatch rejection.
- NEVER run the full `scripts/wubu_regression_eval.sh`.

## Rules

- Timeless names only; no numeric version suffixes or dotted version tags in
  filenames, binaries, structs, functions, macros, or code.
- No hardcoded manifold constants or hyperparameters — every threshold comes
  from config/CLI.
- Do not edit `src/wubu_wizard_distill.*`, `src/wubu_wizard_shard.*`,
  `src/wubu_wizard_trace_ingest.*`, `src/wubu_os_*`,
  `src/wubu_continual_train.*`, `src/wubu_main.c`, or the `--distill` path in
  `src/wubu_wizard_main.c`.
- Do not touch `/workspace/WuBuPreTrain` main, do not push, and do not run the
  full regression script.
- Remove untracked test binaries and temporary checkpoints before committing,
  inspect the staged diff for secrets and unrelated changes, and commit cleanly
  on `feat/phase21-l33-wizard-training-receipt` only.
