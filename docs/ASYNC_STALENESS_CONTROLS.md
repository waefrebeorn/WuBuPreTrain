# Arm 8 — async pipeline with staleness controls

Runtime implementation of `docs/TRAINING_DIVERSIFICATION_DESIGN.md` Arm 8 on the
live `wubu_fast` training path (`wubu_train` and `wubu_train_stream`).

## Controls (config + CLI)

| Config field | CLI | Default | Meaning |
|---|---|---|---|
| `async_step` | `--async-step` | off | bounded delayed-gradient pipeline |
| `async_delay` | `--async-delay 1\|2` | 1 | pipeline depth in parameter versions |
| `async_max_staleness` | `--async-max-staleness N` | 1 | drop gradients older than N versions (`0` = no drop) |
| `async_stale_decay` | `--async-stale-decay F` | 1.0 | per-version step-size downweight for stale gradients (applied to the LR/update, not the gradient raw scale, because AdamW and Muon are scale-invariant) |
| `async_grad_clip` | `--async-grad-clip F` | 0 | gradient clip norm under delay (0 falls back to `--grad-clip`) |
| `async_ef` | `--async-ef` | off | update-level Error Feedback for Muon and AdamW |

Each queued gradient is tagged with the parameter version it was computed on.
At apply time `age = m->step - launch_version`. Gradients with
`age > async_max_staleness` are discarded (counted in `stale_dropped`), and the
others get an effective step size `lr * async_stale_decay^age`.

Error Feedback follows arXiv:2606.30634 (optimizer-agnostic, applied around the
shared optimizer step so it holds for both Muon and AdamW):
`p <- p_before - 2 u_t + u_{t-1}` where `u_t` is the update the optimizer just
applied from the delayed gradient and `u_{t-1}` is the previous update.

Resident overhead: EF adds two `n_params` float buffers (8 B/param); a
`delay=2` pipeline adds one `n_params` double buffer (8 B/param). For the 35,618-param
gate model the EF buffers are ~285 KB; no checkpoint/disk change (same format).

## Gate

`python3 scripts/wubu_async_train_gate.py --binary ./wubu_fast` runs the same
seed through sync, async one-step, and async+EF, parses final-train and
held-out BPC, measures end-to-end wall time, and checks that a `delay=2`
pipeline with `max_staleness=1` actually drops stale gradients.

Representative gate run (steps=5, batch=2, grad-accum=2, workers=2, seed=42, tiny corpus):

| mode | final_train | val BPC | BPC delta | tok/s | speedup |
|---|---|---|---|---|---|
| sync | 4.6369 | 6.5838 | - | 7228.5 | 1.00x |
| async | 4.9308 | 6.7628 | +0.1790 | 8154.1 | 1.13x |
| async+EF | 4.8401 | 6.7246 | +0.1408 | 7388.0 | 1.02x |

`delay=2`, `max_staleness=1`: 3 applied, 1 dropped. The 5-step workload is ~0.1 s, so
the measured throughput ratio varies across reruns (roughly 0.9–1.3x); it is not a
reliable speedup claim at this size.

## Honest result

Error Feedback recovers part of the delayed-training gap (final_train delta
0.2939 -> 0.2032, BPC delta 0.1790 -> 0.1408) but async is still worse than sync
and the measured speedup at this tiny workload is noise-level (the earlier
23dd4be scale finding was -0.1007 BPC for one-step delay). Arm 8 remains a
quality regression: keep sync as the default.

## Verification

```bash
make -j2 wubu-fast
./scripts/check_all_headers.sh
python3 scripts/wubu_async_train_gate.py --binary ./wubu_fast
```
