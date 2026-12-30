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
# Phase 21 Lane 31: outcome-aware verified trace ingestion for wizard training corpora

Work in `/workspace/WuBuPreTrain-phase21-l31` on branch
`feat/phase21-l31-wizard-trace-outcome-filter`, starting from `main` at commit
`aee0891`.

Do not touch main, push, or use another lane's worktree. This lane is disjoint
from the running merge train and from the running lanes:
`phase21_l27_wizard_absorb_baseline` (`src/wubu_wizard_train.*`,
`src/wubu_wizard_main.c`), `phase21_l28_wizard_distill_rollback`
(`src/wubu_wizard_distill.*`, wizard-distill flags in `src/wubu_main.c`), and
`phase21_l29_tool_rl_oracle_leak` (`src/wubu_os_tool_rl.*`). Do not relaunch or
duplicate finished lanes l17-l26. Do not edit `src/wubu_wizard_train.*`,
`src/wubu_wizard_distill.*`, `src/wubu_wizard_main.c`, `src/wubu_main.c`, or
`src/wubu_os_tool_rl.*`. Do not run the full `scripts/wubu_regression_eval.sh`.

## Measured weakness (verified on `aee0891`)

The verified trace ingester flattens every accepted record — allow and deny
alike — into one deterministic training corpus with no way to select or
separate outcomes:

- `src/wubu_wizard_trace_ingest.c:699-816`: after full hash-chain verification,
  the ingest loop appends every record with `trace_append_record_line()`
  (`src/wubu_wizard_trace_ingest.c:586-611`, which emits
  `outcome=allow` / `outcome=deny` on the same line) and then labels the whole
  output `records=<accepted>`.
- `src/wubu_wizard_trace_ingest.c:755-756`: the report already computes
  `allow_count` and `deny_count`, but the corpus contains all of them together.
- `docs/WIZARD_TRACE_INGEST.md` describes the deterministic corpus and shows
  `outcome=<allow|deny>` lines in the same training file; no filter exists.
- Consequence: `wubu_wizard_train --trace` (and any caller reading that
  corpus with `wubu_wizard_train` / `wubu_fast --wizard-distill`) trains on
  rejected/denied actions as positive next-byte text with the same weight as
  verified successful actions. There is no accepted-only corpus and no
  rejected/negative corpus to build a rejection-sampling or contrastive set
  from.

Reproduce on `aee0891`: build a verified trace with at least one allow and one
deny record, run `./wubuos --wizard-trace-ingest ...`, and observe that the
output corpus contains both `outcome=allow` and `outcome=deny` lines and that
the report exposes only a single `corpus_digest`. Record the exact counts.

## Research hop (Keenable primary sources, fetched live)

- **Step Rejection Fine-Tuning: A Practical Distillation Recipe**,
  <https://arxiv.org/html/2605.10674> — standard rejection sampling keeps only
  successful trajectories; failed steps should be masked or separated because
  training directly on unresolved trajectories teaches imitation of erroneous
  actions.
- **MetaCurate: Evolving Curation Filters for High-Quality Agentic Coding
  Data**, <https://arxiv.org/pdf/2610.23134> — trajectory curation cannot rely
  on a single coarse signal; successful final states may still contain
  redundant or malformed steps, and filtering decisions must be explicit and
  auditable.
- **Which Trajectories Should an Agent Learn From? Tool-Aware Online Data
  Curation for Agentic Reinforcement Learning**, <https://arxiv.org/html/2606.03762>
  — discarding failed/uninformative rollouts and contrasting successes with
  valid failures changes what the learner is trained to imitate.

Design lesson for WuBu: the verified chain should stay the single source of
truth, but the derived training corpus must be outcome-stratified and
deterministic so wizard training can choose accepted-only bytes (or matched
positive/negative corpora) without re-parsing the trace.

## Goal

1. **Add a config-driven outcome policy** to `WuBuWizardTraceIngestConfig`
   (a new enum + field, validated in `wubu_wizard_trace_validate_config`).
   At minimum support: keep-all (preserves the byte-identical historical
   corpus), allow-only, and partition (accepted and rejected corpora written
   separately). Any policy threshold/filter must come from config, not a
   hardcoded constant.
2. **Keep verification whole-trace.** Always verify the entire hash chain,
   identity pin, step bounds, and expected count before applying the outcome
   policy. Never drop records before verification, and never let a policy hide
   a tampered trace.
3. **Make the corpus deterministic and digest-bound.** Report the digest and
   byte size of each written corpus (for the historical keep-all path keep
   `corpus_digest` and `corpus_bytes` byte-identical). Add counters for
   `records_kept`, `records_filtered`, and per-outcome digests on the report.
4. **Backward-compatible API.** Keep the existing
   `wubu_wizard_trace_ingest_buffer`, `_file`, `_to_file`, and `_cli`
   signatures/semantics working; add the filtered/partitioned entry points or
   new report fields without breaking existing callers and tests.
5. **Wire the policy through the existing CLI hook** in `src/wubu_os_main.c`
   (the `--wizard-trace-ingest` path — do not touch the `--agent-*` or
   `--tool-rl` paths), with fail-closed parsing. Document the exact flags.
6. **Tests** in `tests/test_wizard_trace_ingest.c`:
   - allow-only corpus excludes every `outcome=deny` record while the trace
     chain, owner/task, and head verification still cover the full trace;
   - partition mode writes two deterministic corpora with distinct digests
     whose record counts sum to the verified total;
   - a tampered deny record is still rejected even when the policy would have
     filtered it out (no verification bypass through filtering);
   - empty-result policy fails closed (never emits an empty training corpus
     silently);
   - keep-all mode reproduces the historical corpus byte-for-byte.
7. **Targeted gate.** Add or extend a Python gate that parses the ingest JSON
   report, checks the new outcome fields, and has a `--self-test` with planted
   failures. Do not modify `scripts/wubu_wizard_distill_gate.py` (owned by
   lanes 27/28).
8. **Measure before and after**: show the exact allow/deny counts and corpus
   digests for a fixed fixture (at least one allow and one deny), and show that
   allow-only training bytes no longer contain the denied action. Do not claim
   a model-quality win from this data-curation change.
9. Keep D10/D11/D12 and long-context NIAH (`2/4 = 50%`, one-sided `p = 0.2617`)
   as `CONFIRMED_WEAKNESS` unless a real checkpoint beats chance at `p < 0.05`.

## Documentation

Update `docs/WIZARD_TRACE_INGEST.md` and `README.md` with the new policy
values, CLI flags, report fields, exact before/after counts and digests, and
the honest caveat that outcome filtering is a data-curation control, not a
measured improvement to wizard BPC, and that the full trace is still verified
before filtering.

## Required feature verification (fast only)

Run only focused checks; never run `scripts/wubu_regression_eval.sh`.

- `make -j4 all && make -j4 fast` with `-Werror` clean.
- `./scripts/check_all_headers.sh`
- `./test_wizard_trace_ingest` (and its sanitizer build if available) and the
  new targeted Python gate with `--self-test`.
- NEVER run the full `scripts/wubu_regression_eval.sh`.

## Rules

- Timeless names only; no numeric version suffixes or dotted version tags in
  filenames, binaries, structs, functions, macros, or code.
- No hardcoded manifold constants or hyperparameters — every threshold comes
  from config/CLI.
- Do not edit `src/wubu_wizard_train.*`, `src/wubu_wizard_distill.*`,
  `src/wubu_wizard_main.c`, `src/wubu_wizard_shard.*`, `src/wubu_main.c`,
  `src/wubu_os_agent.*`, or `src/wubu_os_tool_rl.*`.
- Do not touch `/workspace/WuBuPreTrain` main, do not push, and do not run the
  full regression script.
- Remove untracked test binaries and temporary files before committing, inspect
  the staged diff for secrets and unrelated changes, and commit cleanly on
  `feat/phase21-l31-wizard-trace-outcome-filter` only.
