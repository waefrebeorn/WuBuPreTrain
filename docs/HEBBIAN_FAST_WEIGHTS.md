# Bounded Hebbian fast weights and continual-update provenance

This note records the WuBu design review prompted by @Corebear667 public
posts.  Nothing was copied; all mechanisms below are reimplemented from first
principles in WuBu math and WuBu naming.

## Literature

- D. O. Hebb, *The Organization of Behavior*, 1949: correlated pre/post
  activity strengthens an association.
- J. Ba, G. Hinton, V. Mnih, J. Z. Leibo, C. Ionescu, "Using Fast Weights to
  Attend to the Recent Past", NeurIPS 2016, arXiv:1610.06258: a rapidly
  decaying fast-weight matrix stores recent activity.
- I. Schlag, K. Irie, J. Schmidhuber, "Linear Transformers Are Secretly Fast
  Weight Programmers", ICML 2021, arXiv:2102.11174: additive outer-product
  fast weights with novelty-aware gates and delta-rule writes.
- The WuBu DeltaNet-2 `delta_state` is the in-sequence fast state; this module
  supplies the optional persistent cross-interaction fast-weight side memory.

## What was implemented

### 1. Bounded Poincare-ball Hebbian memory (`wubu_hebb_mem`)

`WuBuHebbMem` stores one association row per output class.  A write hashes the
context into a unit tangent feature `x` at the origin, lifts the current row
inside the Poincare ball to the tangent space with
`log_0(p) = atanh(||p|| / R) * p / ||p||`, applies the Hebbian/Oja update

    u' = (1 - decay) * u + lr * gate * (x - decay * u)

and projects back into the ball with

    p' = exp_0(u') = R * tanh(||u'|| / R) * u' / ||u'||.

Every row norm is therefore strictly below `R` after any number of updates;
the radius, rate, decay and write gate are all caller configuration.  Reads
lift the stored point back to the tangent space and take the tangent inner
product with the query feature.  The sidecar is a magic/format binary file;
loads reject non-finite values or any row outside the ball.

The live wiring is the continual trainer: `WuBuContinualCfg.hebb_enabled`
binds the memory lazily in the session (`wubu_continual_session_bind_hebb`),
loading `--continual-hebb-path` when it exists and failing closed on a
corrupt/incompatible sidecar instead of silently zeroing prior state.  Only a
committed verified-win interaction (`wubu_continual_interact`) writes
prefix-to-next-byte associations and persists the sidecar.  The readout
`wubu_continual_session_hebb_bias` is installed as a `WuBuModel` logit-bias
hook for live generation and inference evaluation (`--continual-hebb`,
`--continual-hebb-gain`, default gain 0.02).  It is off by default and enabled
through `--continual-hebb`.

### 2. SHA-256 hash-chained provenance (`WuBuChainLedger`)

Every continual interaction result, including rejected and rolled-back rows,
appends one `WuBuChainRecord` with seq, interaction id, admitted/committed/
rolled-back/rejected flags, pre/post state hashes and pre/post target BPC.
Each row's digest is `SHA-256(tag || row fields || prev_hash)`; the first row
chains from 32 zero bytes.  `wubu_chain_verify` recomputes the whole chain and
`wubu_chain_load_jsonl` rejects an edited or reordered row.  A companion
`<path>.anchor` file stores the row count and tip digest so a trailing
truncation or emptied ledger is rejected on attach; the anchor is rewritten
after each successful append.  `wubu_chain_append_jsonl` only appends new rows
so the on-disk log stays append-only, and append failure is propagated out of
`wubu_continual_interact` instead of being discarded.  The path is configured
with `--continual-ledger`.

### 3. Bounded recurrent state candidate

`wubu_hebb_sin_state_step(state, gain, bias) = sin(gain * state + bias)` bounds
any finite input to `[-1, 1]`.  It is implemented and tested against the
existing norm-clip bound; it is not wired into `delta_state` unless the
matched-token A/B shows a win.

## Mapping onto WuBu

- The transaction gate is `WuBuContinualTrain`: fail-closed admission,
  taint/secret/UTF-8 checks, shadow Adam with KL anchor, canary + disjoint
  locality canaries, and bit-exact rollback.  The new provenance chain records
  every outcome instead of only the committed ones.
- `WuBuMemory` / KVFS remain the long-lived storage layer; the fast weights
  are a small bounded side memory that only grows through committed verified
  wins.
- The Poincare ball radius is a normal WuBu manifold bound, configured through
  `WuBuHebbCfg.ball_radius` rather than compiled in.

## Measured results

- `./test_hebb_mem` (Gate FF): support recall **8/8** vs independent recall
  **0/8**; after 512 writes `max_ball_norm = 0.900000 < R = 0.90`
  (strictly below in double precision; the printed rounded value is equal);
  `gate=0` leaves every score bit-identical; sidecar round-trip difference 0;
  a one-character edit to the JSONL provenance log is rejected.
- `./test_hebb_eval` matched-token A/B on checkpoint `wubu_gpu_base50k.wubu`
  (659,844 params, 4L d128 H16 ff256 ctx128, 2,032 tokens over 16 windows):
  - fineweb held-out split (40 KB support / 25 KB holdout), gain 0.02:
    baseline `3.960697` -> hebb `3.961128` (**+0.000431 BPC, worse**);
    latency `135.564` -> `159.365` us/token; gain 0.05/0.10/0.20 all worse
    (`+0.0021`/`+0.0078`/`+0.0295`).
  - tinyshakespeare held-out split (1 MB support / 100 KB holdout), gain 0.2:
    baseline `6.314722` -> hebb `6.308424` (**-0.006298 BPC**);
    latency `152.327` -> `172.759` us/token.
  - literature held-out split, gain 0.2: baseline `4.356806` ->
    hebb `4.331191` (**-0.025615 BPC**); latency `135.346` -> `165.612`
    us/token.
  - `./wubu_fast --eval` on the full 32,768-token fineweb val file:
    baseline **4.1645 BPC** (`max_bn2=0.76175`).
- Result: the fast-weight side memory is a small domain-matched gain but not
  a fineweb win, so it stays **disabled by default** behind
  `--continual-hebb`.
- Cost at `n_feat=64`, `vocab=256`: 132,096 resident bytes for the association
  matrix plus scratch and a 132,160-byte sidecar; gate+ball projection adds
  one `atanh`/`tanh` per row read/write and the measured latency overhead
  above.  Wall-power energy per token was not measured.
- Bounded recurrent state: `wubu_hebb_sin_state_step` is unit-tested
  (`max_sin = 0.930765 <= 1.0` vs clip `1.000000`); it is not wired into
  `delta_state` because no matched-token A/B win over the existing Frobenius
  clip was established.

## What was not adopted

- No 12-scalar state or fixed sensor encoders: WuBu's nested Poincare state
  and existing encoders are strictly richer.
- No external teacher-LLM policy: WuBu's continual gate already requires a
  verified reward; teacher distillation was measured negative under matched
  budgets (Arm 3/Arm 4).
- No separate mission/gauntlet harness: its trap classes (fake credentials,
  fake admin shells) are already covered by WuBu's taint/effect gates; only
  the explicit support-vs-independent split was added as a regression gate.
