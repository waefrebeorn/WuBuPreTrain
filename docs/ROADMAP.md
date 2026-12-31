# WuBu Roadmap — Lily Pad Compounding Sequence (G1–G7)

Status: **planning document, not a capability claim.** Current live facts are the
measured snapshot in [`USABLE_MODEL_DESIGN.md`](USABLE_MODEL_DESIGN.md) and
[`NOW.md`](NOW.md): the live model is a ~1.2M-parameter byte-level model with
`ctx_len=128` and `attn_window=16`; the 1M-context and 256K-output paths are
side contracts, not trained behavior, and every G7 target beyond the smoke
fixture is `UNMEASURED` or `FAIL`. This roadmap assumes the owner's standing
order that every implemented WuBu design is enabled and wired into the live CPU
and CUDA paths by default; nothing here asks for a default-off design.

## 0. How this plan was produced (mixture-of-agents pass)

Four independent proposals were written against the same evidence base, then an
aggregator scored them on one axis: does the next step create a measurable
improvement that later steps compound on without rework?

- **P1 — Quality-first (G1):** fix the hidden-path geometry first (nesting
  transition, Riemannian AdamW), then scale. Rejected as the *first* leap: many
  geometry arms are already negative or unmeasured, and the live model cannot
  express a 1M window or a large vocabulary regardless of geometry. It remains
  the right second-order bet after the capacity rung.
- **P2 — Capacity-first (G7):** lift the compile-time ceilings (`MAX_VOCAB`,
  `MAX_LAYERS`, `CKPT_MAX_BYTES`), give the CUDA trainer a state-carry long-context
  contract, and train a real 10M rung. **Adopted as the spine** because every
  G7 target (1M context, 256K output, agentic, knowledge) is blocked by those
  walls and by the absence of a real trained baseline checkpoint to measure.
- **P3 — Multimodal-first (G6):** push ingest/canvas/speech duplex to trained
  recognition/generation. Deferred to a parallel lane: those modules are wired
  and gated as slices, but without P2's trained capacity they cannot clear any
  G6 target either. Runs in parallel on CPU/swarm.
- **P4 — Cluster-first (G2/G3):** hive/federation merge, outage-safe resume,
  Pareto harness. **Adopted as the parallel spine**: it is mostly CPU/swarm and
  is the multiplier that keeps GPU time from being wasted; it must ship its test
  before scale runs depend on it.

Aggregator conclusion: sequence is **measure → unblock capacity → long-context
contract → scale rung → long output / agentic / knowledge → multimodal and
federation in parallel**, with every step gated by a number and every training
arm reported through `scripts/wubu_efficiency_pareto.py` (per-domain BPC, params,
resident/disk bytes, energy and latency per token, matched tokens and seed).

## 1. The Lily Pad sequence

Each lily pad is a capability leap; the next pad may only start when the gate
has a printed number. Existing negative results (Arms 1/3/4/5/6/7, async delay,
nested multi-ball, Loxo-Rel) are treated as closed branches and are not retried
without a new mechanism.

| Pad | Leap | Measurable gate that proves it | Data / compute | Parallel lane |
| --- | --- | --- | --- | --- |
| **L0** | Real usable baseline | `make eval-usable-scorecard` against a real trained `.wubu` checkpoint reports every G7 target with provenance to `obj/gate/usable_scorecard.json`; `scripts/wubu_efficiency_pareto.py measure` emits params, resident/disk bytes, energy/token, latency/token, per-domain BPC. No `UNMEASURED`/smoke value may be reported as live (0 smoke values tolerated). | Existing checkpoint, CPU + RTX 5050, < 1 h | CPU/swarm; GPU idle |
| **L1** | Unblock capacity walls | `WUBU_MODEL_MAX_VOCAB`, `WUBU_MODEL_MAX_LAYERS`, `WUBU_CKPT_MAX_BYTES` become configurable limits: vocab >= 32768, layers >= 36, checkpoint > 2 GiB with backward-compatible load; existing checkpoints load 112/112 tensors. | No training; C tests | Swarm + CPU |
| **L2** | 1M-token live context contract | CUDA accepts `attn_window >= 1024` and streams `1,048,576` tokens with peak device bytes `<= 1.01x` the 8,192-token run and CPU logits `max abs diff <= 1e-3`; the paired training card then requires 1M needle recall at `p<0.05` and short-slice per-domain BPC regression `<= +0.010` at matched tokens/seed. | 1M context slice, `long_context` domain; CPU for contract tests, GPU for training | GPU (train) + swarm (data/eval) |
| **L3** | 10M parameter rung | Rung-1 (~10M params, ~200M tokens planning budget) beats rung-0 on matched-token held-out per-domain BPC with paired 95% CI excluding zero, `max_bn2 < 0.95`, and a Pareto win at matched tokens/params/seed (not accuracy-only). | ~200M unique tokens, RTX 5050 ~tens of GPU-hours; 96 GB host RAM | GPU primary; swarm prepares shards/eval |
| **L4** | 256K coherent output | Real decode of `262,144` tokens: `repetition_rate_256k <= 0.05`, `early_consistency_256k >= 0.80` (smoke is 0.000 / FAIL), `stream_ring_bounded == 1`, and peak RSS growth `<= 0 MB` versus a 512-token run (all from [`usable_targets.json`](../config/usable_targets.json) and [`USABLE_MODEL_DESIGN.md`](USABLE_MODEL_DESIGN.md)). | Eval only after L2/L3; GPU for long decode | GPU with CPU parity check |
| **L5** | Agentic usability (tool calls, multi-step, instruction following) | Live `wubu_fast` agentic scorecard clears chance at `p<0.05` on a held-out suite; tool-call schema validity `>= 0.99`, multi-step task completion `>= 0.50`, and instruction following each printed per task (n and Wilson CI reported). | Curated agent trajectories (`data/atlas` `agent_tool`, `sft_rlvr`) + eval; post-training | Swarm data + GPU training |
| **L6** | Knowledge recall | A measured knowledge base recall score on real held-out facts clears chance at `p<0.05` with distractor controls (target `>= 0.80` per [`usable_targets.json`](../config/usable_targets.json)), reported per domain alongside BPC. | `knowledge_qa` domain; KB index + training | Swarm indexer + GPU |
| **L7** | All-modality shared manifold (G6) | Text/image/video/audio in and out each have a measured recognition or generation target on real atlas data through one encoder-decoder; speech duplex emotion/voice gate stays green on 24-actor RAVDESS. Runs in parallel; no sequential backlog card in this batch (declared in `research/backlog_priority.json` `deferred_pads`). | Existing atlas media shards; per-modality budgets recorded | CPU/swarm per modality; GPU training |
| **L8** | Hive survives outages, merges by nesting | Kill/resume reproduces the uninterrupted next-5-step loss within `max abs delta <= 1e-4` at the same seed with zero corrupted checkpoints; every peer checkpoint round-trips; universal-merge is Pareto-equal-or-better per domain at matched tokens (409,600), params (exact count), and seed 42 with no metric worse by `>0.5%` ([`LIVE_QWEN_BASELINE.md`](LIVE_QWEN_BASELINE.md)). | Hive hub + two nodes; no new GPU cap | CPU/swarm + both GPUs |

## 2. Compute, data and parallelism

- **GPU (RTX 5050, 8 GB, primary):** L2/L3/L4 training and long decode only.
  Planning budget follows the scaling ladder's `D = 20N` rule
  ([`SCALE_LADDER.md`](SCALE_LADDER.md)), not a WuBu scaling claim. Rung 4+
  (600M params) does not fit one 8 GB card; it is out of scope until sharded
  host offload lands.
- **Swarm / CPU (grokbot, 4 cores, 8 GB):** L0/L1/L5/L6/L7/L8 data curation,
  atlas streaming, eval harnesses, checkpoint/gate work, knowledge indexing,
  and candidate proposals. The swarm never duplicates Hermes' long multi-seed
  Arm5–7 pilots.
- **Data:** every atlas domain already has a held-out shard under
  `data/val/atlas_<domain>.txt`; `long_context`, `agent_tool`, `sft_rlvr` and
  `knowledge_qa` are the G7-critical pools. Report per-domain BPC, never pooled.
- **Measure before changing:** any arm must report params, resident bytes, disk
  footprint, energy/token, latency/token and per-domain BPC at matched tokens,
  params and seed through `scripts/wubu_efficiency_pareto.py`.

## 3. Top risks and the test that retires each

| Risk | Retirement test |
| --- | --- |
| A "usable" claim is actually a smoke fixture or side path | `scripts/wubu_usable_scorecard.py` requires a real checkpoint path/SHA and fails closed on `UNMEASURED`; L0 gate (`tests/test_roadmap_backlog.py`). |
| Long-context training silently degrades short-context BPC | `tests/test_longctx_live.py` plus `config/usable_targets.json` per-domain short-slice BPC and 1M needle at `p<0.05`; no pooled-only reporting. |
| CUDA long-context state carry leaks memory or drifts on resume | `tests/test_longctx_live.py` bounded-memory stream and resume-from-checkpoint loss identity (`<= 1e-4`); L2/L4 gates. |
| Scaling only changes parameters, not Pareto position | `scripts/wubu_efficiency_pareto.py compare` must show a Pareto win at matched seed/tokens/params. |
| Agentic/knowledge results come from leaked eval data | Held-out decontaminated shards (13-gram dedup in the atlas crawler) and a fresh fact split (`docs/USABLE_MODEL_DESIGN.md`). |
| Hive merge trades accuracy for size | Universal-merge per-domain non-regression (no metric worse by `>0.5%`) plus params/latency/energy record; L8 gate (`tests/test_roadmap_backlog.py`). |
| Gate thresholds get loosened to make a pad pass | Gate ids from `scripts/check_all_headers.sh` manifest; any threshold change requires a new failing test first (`tests/test_roadmap_backlog.py`). |

## 4. Backlog order

`research/math_cards_roadmap.json` holds the next ten highest-leverage cards
that are not already queued in the existing `research/math_cards*.json` files;
`research/backlog_priority.json` is the id list consumed by
`scripts/wubu_roadmap_scheduler.py`. The scheduler validates pad coverage,
dependency order and numeric gates (`--validate`) and returns the next ready
card for a set of done ids (`--next --done ...`), so the order is derived from
the card graph rather than trusted by filename. L7 is declared in
`deferred_pads` as a parallel lane. Order: baseline measurement → capacity
walls → long-context contract → context training → subword rung → 10M rung →
long output → agentic → knowledge → hive outage resume.

## 5. Live research grounding (keenable, 2026-12-31)

- Mixture-of-agents aggregation is the right pattern for strategy passes, but
  naive iterative re-prompting has large token overhead; structured
  logit/semantic aggregation avoids it (MOSAIC, arXiv:2606.03014; structured
  message passing, arXiv:2606.00405).
- Data-constrained scaling shows repeated tokens beyond a few epochs stop paying
  off, so the rung plan uses unique data and reports actual token counts
  (Scaling Data-Constrained Language Models, arXiv:2305.16264; Prescriptive
  Scaling Laws for Data Constrained Training, arXiv:2605.01640).
