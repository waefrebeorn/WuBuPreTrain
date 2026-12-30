# Gate AL — Anti-LARP Adversary Gate

Gate AL is a cross-cutting adversary gate that checks the repository's claims
against live code paths and measured runs instead of trusting static fixture
reports. It enforces the Phase 6 anti-LARP mandates in one harness:

1. **Held-out hyperbolic RL** — disjoint train/held-out tasks scored with real
   `WuBuModel` forward passes.
2. **GPU-backend real model step + main-loop wiring audit** — the real model
   forward/backward/optimizer step is exercised, and a static call-graph audit
   rejects modules or CLI flags that are only reachable from probes.
3. **KV bytes/token paired with recall** — exact KV bytes/token are measured
   together with multi-needle head-retrieval recall across growing context
   lengths; compression without recall is rejected.
4. **Tuned baseline parity** — `wubu_fast` is measured against tuned external
   baselines on identical non-looping text, for single-user and concurrent
   throughput.
5. **Lossless/bounded-loss parity** — speculative decoding must match greedy
   decoding token-for-token; BitBall held-out BPC delta, fast-path parity, and
   KVFS offload BPC delta are measured.
6. **Compute-matched ablation** — Euclidean and nested-Poincaré arms are
   compared on BPC, FLOPs, tokens, wall time, and peak RSS over the same byte
   stream.
7. **D10/D11/D12 honesty lock** — the checked-in docket must keep all three at
   `CONFIRMED_WEAKNESS` until a real trained `.wubu` checkpoint clears chance
   on all three at `p < alpha` in a live board run; synthetic fixtures cannot
   flip the verdicts.
8. **External harness adapter** — an lm-evaluation-harness-compatible adapter
   and one-command external benchmark wrapper run against a `.wubu` checkpoint.

## Running

```bash
make test_anti_larp
make eval-anti-larp
STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh
```

Gate AL runs inside the strict regression harness as gate `AL`. The gate builds
all four production entrypoints (`wubu_fast`, `wubu_pretrain_fast`,
`wubuos_fast`, `wubu_wizard_train`) before running the wiring audit, so its
reachability verdict is independent of artifacts left by parallel gates.

## Configuration

Every threshold is caller supplied. The Makefile exposes `WUBU_AL_*`
variables, the regression harness exposes `gate_al_*` configuration keys, and
`scripts/wubu_anti_larp_gate.py` exposes matching CLI flags. Nothing is
compiled in.

## Honest caveats

- Gate AL uses deterministic synthetic corpora and a tiny freshly trained
  checkpoint on CPU; it is a wiring and anti-LARP harness, not a frontier
  benchmark.
- The GPU-backend model step exercises the real `WuBuModel` forward/backward
  and optimizer path; on CPU-only hosts that path uses CPU reference kernels.
- D10, D11, and D12 remain `CONFIRMED_WEAKNESS`; the lock only clears when a
  real trained `.wubu` checkpoint beats chance on all three at `p < alpha` in a
  live board run.
- Gate AL has not yet received an independent red-team audit.
