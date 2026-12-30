# Single Merge Train: Gates AN (phase8_l2), AP (phase8_l4), AO (phase8_l3), and Phase 3 L6 (D10-D12)

Work in `/workspace/WuBuPreTrain-merge-train-p8-p3` on branch `merge/train-p8-p3` (created off `main` `ca71960`).
Merge these 4 already-verified feature commits sequentially with `git merge --no-ff`:
  1. `dc6af86` — Gate AN (NeMo RL/Gym Pro-Agent, `phase8_l2`)
  2. `5f3de13` — Gate AP (NeMo Geodesic Guardrails / Switchyard / Lens / Evaluator, `phase8_l4`)
  3. `5ae6b22` — Gate AO (NeMo Hyperbolic Curator / DataDesigner / PGM-SDG / Anonymizer / UserSim, `phase8_l3`)
  4. `b1874bc` — Phase 3 Lane 6 (Gate S D10/D11/D12 live-checkpoint sniff gates, honest `CONFIRMED_WEAKNESS`)

Rules:
- Resolve EVERY conflict on shared hot files (`Makefile`, `scripts/wubu_regression_eval.sh`, `scripts/check_all_headers.sh`, `README.md`, `src/wubu_main.c`, `src/wubu_os_main.c`, `docs/`) as a strict UNION — never drop any existing gate (all 43 on `ca71960` must remain, bringing total to 46+ gates), Makefile target, CONFIG_SPEC key, or header check.
- Update `README.md` and relevant `docs/` accurately with the new gate count, module entries, and honest caveats (CPU-only / synthetic fixtures where applicable, unwired modules, no independent red-team audit yet, and keep D10/D11/D12 explicitly `CONFIRMED_WEAKNESS`).
- Run heavy verification through `/workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh` so there is zero CPU contention or `/tmp` collision:
  - `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`)
  - `./scripts/check_all_headers.sh --json` (100% ok)
  - `/workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh make -j4 test`
  - `/workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh make -j4 san` (0 ASan/UBSan/LSan findings)
  - `/workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh env STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- Restore ephemeral Gate S docket diffs (`git checkout -- docs/DEVILS_ADVOCACY_REPORT.md research/devils_advocacy_docket.json` if dirty from regression) and remove untracked test/wubuos binaries before final commit.
- Verify zero secrets in `git diff main...HEAD`. Commit cleanly on `merge/train-p8-p3`. Do NOT push; do NOT touch `/workspace/WuBuPreTrain` `main`.
- Do NOT write directly to the `-o` report path (just return the concise final summary with commit SHA, exact pass counts, gate list, and caveats in your final response).
