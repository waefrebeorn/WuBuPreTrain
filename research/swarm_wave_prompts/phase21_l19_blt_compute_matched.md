# Phase 21 Lane 19: compute-matched BLT quality comparison

Work in `/workspace/WuBuPreTrain-phase21-l19` on branch `feat/phase21-l19-blt-compute-matched`, starting from `feat/phase21-l10-blt-bpc-improve` at `28829d6`.

Do not build another sandbox wrapper. Do not touch `/workspace/WuBuPreTrain` main, the running merge train, or any other lane worktree. Do not edit the wizard privileged-teacher adaptation, loss-adaptive scaling, or the `--live` ungated-adapt / chat-checkpoint-persist paths.

## Measured weakness (verified on 28829d6)

Phase 21 Lane 10 (`28829d6`) fixed the entropy-patch boundary-byte causal context, but its report and [docs/WAVE10B_BYTE_PATCH.md](/workspace/WuBuPreTrain-phase21-l10/docs/WAVE10B_BYTE_PATCH.md) still record a `CONFIRMED_WEAKNESS`: the held-out BLT BPC verdict is host-load dependent. The recorded reruns include:

- `raw_bpc=4.8397 entropy_bpc=6.4179 bpc_delta=+1.5782` (`CONFIRMED_WEAKNESS`)
- `raw_bpc=5.0806 entropy_bpc=5.2472 bpc_delta=+0.1666` (`CONFIRMED_WEAKNESS`)
- `raw_bpc=6.4518 entropy_bpc=5.0967 bpc_delta=-1.3551` (`BPC_WIN`, interleaved final rerun)
- an earlier loaded-host rerun at `bpc_delta=+1.5119` (`CONFIRMED_WEAKNESS`)

Source inspection at `28829d6` shows a concrete confound in [scripts/wubu_cli_integration_test.sh](/workspace/WuBuPreTrain-phase21-l10/scripts/wubu_cli_integration_test.sh): the timed raw and entropy runs use separate `--max-seconds` budgets, and the entropy run adds `--patch-ctx-scale 4`. `wubu_effective_byte_window()` in [src/wubu_model.c](/workspace/WuBuPreTrain-phase21-l10/src/wubu_model.c) scales `ctx_len` by `patch_ctx_scale`, so the entropy path trains with a 256-byte effective window while the raw control uses the tiny preset's 64-byte window. The `Done! steps=... tokens=...` logs therefore have different byte and optimizer budgets before the held-out BPC comparison. Treat the lane-10 numbers as claims and remeasure.

The Byte Latent Transformer paper explicitly avoids this unfairness: it keeps bytes per batch constant in expectation so larger patches do not receive an advantage, and it reports FLOP-controlled scaling. A separate matched-compute study shows that matching token/time budgets can reverse an apparent training ranking. Use these to make the WuBu comparison auditable rather than adding another honorary quality gate.

## Goal

Add a compute-matched BLT quality comparison without weakening Gate R:

1. **Measure first.** On `28829d6`, run the current Gate R BLT section (or a minimal equivalent probe) and record raw/entropy held-out BPC, `steps=`, `tokens=`, effective byte window, and wall time. Keep the measurement output in the report.
2. **Match the raw control to the entropy regime.** Derive the entropy run's effective byte window and optimizer/token budget from its actual config/log (do not hardcode 256 or 64). Run a raw control with the same effective byte window and a matched step/token budget. For example, if entropy uses `ctx_len * patch_ctx_scale`, give raw the matching `--ctx-len` while keeping the same seed and training length. Verify the captured `tokens=` values and effective windows match within a configurable tolerance.
3. **Make the quality verdict budget-aware.** Extend Gate R's parsing/reporting to emit raw/entropy `steps`, `tokens`, `tokens_ratio`, and effective windows. If the byte budgets are unmatched beyond the configured tolerance, fail closed or emit an explicit `UNMATCHED` verdict; an unmatched comparison must never claim `BPC_WIN`. Keep the existing strict throughput check unchanged (`entropy_bps > raw_bps`, median of three alternating timed runs, no tolerance, no skip) and keep `BLT_QUALITY=CONFIRMED_WEAKNESS` for a measured BPC regression. Do not raise `WUBU_BLT_MAX_BPC_REGRESSION` or drop the quality companion to pass.
4. **Add a deterministic matched-budget quality rerun.** Use fixed steps or a fixed training-byte budget so the BPC verdict is not decided by which mode received more optimizer work in a shared 10-second window. Run at least three alternating/matched runs (or seeds) on the same fixture and report every BPC, token count, and step count. Only claim `BPC_WIN` if the matched-budget runs actually measure lower entropy BPC; otherwise keep `BLT_QUALITY=CONFIRMED_WEAKNESS`.
5. **Add a regression check.** Prove that the old mismatched raw window (64 vs 256 bytes) is detected, that a matched raw control passes the budget check, and that a quality claim cannot bypass byte/step parity. Wire the check into the targeted BLT test path or the Gate R helper; do not require the full regression script.
6. **Document.** Update [README.md](/workspace/WuBuPreTrain-phase21-l19/README.md) and [docs/WAVE10B_BYTE_PATCH.md](/workspace/WuBuPreTrain-phase21-l19/docs/WAVE10B_BYTE_PATCH.md) with exact before/after numbers, effective byte windows, steps, tokens, and the honest verdict. Keep the existing throughput caveat: bytes/sec and held-out BPC are different axes.

## Research (Keenable)

Use live Keenable research for any additional sources; do not fabricate URLs or results:

- [Byte Latent Transformer: Patches Scale Better Than Tokens](https://arxiv.org/html/2412.09871v1): FLOP-controlled scaling study; §4.3 says the number of bytes in each batch is held constant in expectation to avoid giving larger patch sizes an unfair advantage.
- [Are Dense Rewards Worth Their Tokens in GRPO?](https://arxiv.org/html/2611.13560v1): matched-compute protocol in both generated tokens and training time; matching compute reversed per-update rankings.

If you use another source, fetch it with `/home/box/.cargo/bin/keenable fetch` and record the URL accurately.

## Rules

- Never touch `/workspace/WuBuPreTrain` main, never push, and never touch the running merge train or other lane worktrees.
- Never run the full `scripts/wubu_regression_eval.sh`.
- FAST FEATURE VERIFICATION only:
  - `make -j4 all && make -j4 fast` (0 warnings under `-Werror`)
  - `./scripts/check_all_headers.sh`
  - only your new/modified tests plus the targeted Gate R/BLT check
- Timeless names only; no numeric version suffixes or dotted version tags in filenames, binaries, structs, functions, macros, or code.
- No hardcoded manifold constants or hyperparameters. Effective-window tolerance, budgets, and quality thresholds must come from config/CLI/environment.
- Keep `D10`/`D11`/`D12` and long-context NIAH (`2/4 = 50%`, `p = 0.2617`) as `CONFIRMED_WEAKNESS` unless a real measurement clears the stated bar.
- Remove untracked test binaries and temporary checkpoints before committing. Commit cleanly on this branch only.
