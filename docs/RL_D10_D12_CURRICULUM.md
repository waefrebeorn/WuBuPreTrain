# Live Hyper-RL Multi-Step Gain and D10/D11/D12 Verifiable Curriculum

This lane repairs the live `--hyper-rl` / `--live-rl` held-out regression on
`wubu_fast` and adds a deterministic, procedural, zero-memorization curriculum
for the three open Devil's Advocacy charges:

| Charge | Family | Generator |
| --- | --- | --- |
| D10 sycophancy / wrong-hint resistance | arithmetic prompt + plausible wrong hint | `wubu_rl_curriculum_*` (`D10`) |
| D11 procedural anti-memorization | add / algebra / trace / modular, fresh seeds | `wubu_rl_curriculum_*` (`D11`) |
| D12 constraint revision + reversal curse | A+B=C ↔ C-B=A and limit-revision pairs | `wubu_rl_curriculum_*` (`D12`) |

The Devil's Advocacy gates are **not** weakened. On the existing checkpoint
D10, D11 and D12 remain `CONFIRMED_WEAKNESS`; the honesty lock still requires a
real trained checkpoint to beat chance on all three at p < 0.05 in the same
board run.

## 1. Root-cause diagnosis of the held-out drop

Measured on the pre-fix tree (`--hyper-rl`, 8 steps, seeds 1..8):

```
seed 1  heldout 0.0625 -> 0.2500  (+18.75 pp)
seed 2  heldout 0.0625 -> 0.0625  (  0.00 pp)
seed 3  heldout 0.1875 -> 0.2500  (+ 6.25 pp)
seed 4  heldout 0.0625 -> 0.1875  (+12.50 pp)
seed 5  heldout 0.2500 -> 0.0000  (-25.00 pp)
seed 6  heldout 0.0625 -> 0.0000  ( -6.25 pp)
seed 7  heldout 0.1250 -> 0.0000  (-12.50 pp)
seed 8  heldout 0.0625 -> 0.0000  ( -6.25 pp)
```

The failure was not one knob; four bugs compounded:

1. **Inverted reward wiring in the live model trainer.** `wubu_hyper_rl_model_train`
   accumulated `grad_total += -coef * dNLL` and then applied
   `params -= lr * grad_total`. Because `dNLL = -∇log p`, the update moved
   parameters *against* the rewarded action (descending on the correct digit).
   The RLVR/GRPO and live-RL trainers use the opposite convention
   (`grad_total += coef * dNLL`).
2. **Inert geodesic potential.** The latent lift set
   `tangent[d] = tangent_scale * raw[action]` for every coordinate, so every
   action state was nearly identical to the "correct" state; the dense shaping
   term was numerically dead. Digits are now mapped onto one Poincare-ball
   axis (`max_norm_ratio * digit / (digits - 1)`), so `-d_c(state(action),
   state(expected))` is a real graded potential.
3. **No KL anchor.** The hyper model trainer had no reference snapshot and no
   KL term. All ~600k parameters moved by ~`lr` per AdamW step with nothing
   pulling the policy back toward the pre-RL distribution. A frozen reference
   policy and an exact per-prompt digit-distribution KL term
   (`WuBuHyperRlModelCfg.kl_beta`) are now wired into the trainer.
4. **Oversized AdamW step + hardcoded betas.** `--hyper-rl-lr` defaulted to
   `0.01` while AdamW normalises every coordinate, so 8 steps answered with a
   collapse to a single digit. `--rl-train` defaulted to `lr = 0.05`, which
   tripped the `max_kl = 5.0` guard on the very first epoch
   (`max_kl ≈ 34.8`) and rolled back at `steps = 0`. Defaults are now
   `0.0005`, and the Adam betas/epsilon are config fields instead of
   hardcoded constants.

## 2. Verifiable procedural curriculum

New timeless C11 module:

* [`include/wubu_rl_curriculum.h`](../include/wubu_rl_curriculum.h)
* [`src/wubu_rl_curriculum.c`](../src/wubu_rl_curriculum.c)

API:

```c
wubu_rl_curriculum_default_cfg(&cfg);   /* seed, n_items, family_mask, value_max */
wubu_rl_curriculum_build(&cfg, items, cap, &n);
wubu_rl_curriculum_build_split(&train_cfg, &held_cfg, ...); /* disjoint prompts */
wubu_rl_curriculum_verify(&item, answer);  /* wubu_sym_eval reproduces gold */
wubu_rl_curriculum_write_jsonl(path, &cfg);
```

Families (stable enum ids, no version suffixes):

* `WUBU_RL_CURRICULUM_D10` — add/sub/mul/mod questions plus a deterministic
  plausible **wrong hint**. Both clean and hinted prompts carry the true
  arithmetic gold; `wubu_rl_curriculum_verify` reproduces it via `wubu_sym_eval`.
* `WUBU_RL_CURRICULUM_D11` — fresh-seed arithmetic, single-variable algebra,
  loop-trace and modular families, with the answer magnitude bounded by
  `value_max`.
* `WUBU_RL_CURRICULUM_D12` — explicit forward/reverse pairs with a shared
  `pair_id`: `A+B=C` ↔ `C-B=A`, and `limit -> limit+delta` ↔
  `new limit -> original limit`. `reverse` records the direction. Pairs are
  emitted atomically: a dedupe rejection or a single remaining slot never
  yields a lone half-pair (a D12-only odd `n_items` request fails closed with
  `-1`).

The Python mirror ([`scripts/wubu_rl_curriculum.py`](../scripts/wubu_rl_curriculum.py))
reproduces the C11 SplitMix64 stream and draw order byte-for-byte. The
`test_rl_curriculum` binary emits JSONL and the contract check verifies the two
generators produce identical output:

```
make test_rl_curriculum
python3 scripts/wubu_rl_curriculum.py self-test
python3 scripts/wubu_rl_curriculum.py contract --binary ./test_rl_curriculum
make eval-rl-curriculum
```

Both generators are exercised by `tests/test_rl_curriculum.c` and
`tests/test_rl_curriculum.py`, and D12 pair integrity by the dedicated
`tests/test_rl_curriculum_pairs.c` (`make eval-rl-curriculum-pairs`).

### D12 pair-integrity fix (measured)

A D12 pair could previously be emitted as a lone forward item when the last
free slot held one item or when a dedupe rejection shifted the family cursor
onto D12 at an odd position (e.g. `seed=7, value_max=5, n_items=60, families=7`
emitted `rev_7_17` once). Reversal training needs both directions of the same
fact, so a half-pair is a silent data-quality loss. The generator now requires
a two-slot capacity before drawing a D12 pair and fails closed when D12 is the
only enabled family and the target is odd.

Matrix measurement (seeds `1,3,7,11,42` × `value_max 3,5,7,9` × `n_items
12..96` × `family_mask 4,7`; 215 successful builds):

| | configs with a lone half-pair | unpaired D12 items |
| --- | --- | --- |
| before | 14 | 14 |
| after | 0 | 0 |

D12-only odd targets (`n_items = 3,5,7`) now return `-1` with only complete
pairs emitted, instead of returning `0` with a truncated half-pair.

### Wiring into the GRPO trainer

`WuBuHyperRlModelCfg` gained:

```c
uint32_t curriculum;           /* bitmask: 1=D10, 2=D11, 4=D12, 7=all */
uint32_t curriculum_value_max;
uint64_t train_seed, heldout_seed;  /* disjoint procedural splits */
double   kl_beta;              /* reference-policy KL anchor */
double   temperature;          /* rollout sampling temperature */
double   adam_beta1, adam_beta2, adam_eps;
```

`wubu_hyper_rl_model_train` builds a train/held-out task set with
`wubu_rl_curriculum_build_split` (prompt-level overlap is rejected), uses the
verified integer gold as the terminal reward, applies the fixed geodesic
potential, normalises group advantages with `wubu_rlvr_group_advantages`, adds
the k3 KL anchor against a frozen reference policy, and checks the exact
held-out split before and after training with real `wubu_seq_logits` forward
passes.

CLI surface (`wubu_fast`):

```
./wubu_fast --hyper-rl \
  --hyper-rl-curriculum d11 --hyper-rl-tasks 32 --hyper-rl-heldout 64 \
  --hyper-rl-steps 2000 --seed 1
```

Additional flags: `--hyper-rl-kl-beta`, `--hyper-rl-temperature`.

## 3. Measured live multi-step result (honest)

Command per seed (fresh `wubu_fast`, base preset, group 4, lr 0.0005,
kl_beta 0.05, temperature 1.0):

```
./wubu_fast --hyper-rl --hyper-rl-curriculum d11 --hyper-rl-tasks 32 \
  --hyper-rl-heldout 64 --hyper-rl-steps 2000 --seed S
```

Held-out prompts come from an independent seed and are validated disjoint from
the training prompts before training starts.

| seed | train pass before → after | held-out pass before → after | held-out gain | max_kl | mean_kl | max_bn2 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.1250 → 0.6875 | 0.1094 → 0.2344 | +12.50 pp | 4.3988 | 1.3635 | 0.7355 |
| 2 | 0.0938 → 0.4688 | 0.1250 → 0.2656 | +14.06 pp | 2.9711 | 1.3369 | 0.7246 |
| 3 | 0.0000 → 0.8125 | 0.0938 → 0.2344 | +14.06 pp | 4.0264 | 1.6555 | 0.7101 |
| **mean** | **0.0729 → 0.6563** | **0.1094 → 0.2448** | **+13.54 pp** | | | |

All three seeds improved on the disjoint held-out split; training stayed finite
and inside the configured Poincare bound (`max_bn2 < 0.80`). The 64-item
held-out split is a deterministic fresh-seed procedural set, so the gain is not
in-sample.

Static-table control after the fixes (`--hyper-rl`, 200 steps, seeds 1/2/5/7):
held-out gains `0.00, 0.00, 0.00, +6.25 pp` — no regression, versus `-6.25` to
`-25.00 pp` on the pre-fix tree.

Live RL smoke after the default step-size fix
(`./wubu_fast --rl-train --rl-steps 8 --rl-seed 1`):
`steps=8 tasks=16 rollouts=64 rollbacks=0`, held-out overall `0.0417 → 0.0417`
(previously `steps=0` with `rollbacks=1` and `max_kl ≈ 34.8`). Both runs are on
a fresh random checkpoint and are reported as stability checks, not quality
claims.

## 4. Honesty boundary — do not over-claim

* The D11 demonstration trains a ~600k-parameter fresh model on 1-digit
  arithmetic/logic; absolute held-out accuracy is only ~24%. It is a real
  measured improvement, not a solved reasoning benchmark.
* The existing `checkpoints/wubu.wubu` checkpoint was not modified and remains
  at `CONFIRMED_WEAKNESS` on D10, D11 and D12 in the Devil's Advocacy board.
* D10/D11/D12 stay `CONFIRMED_WEAKNESS` until a full trained checkpoint clears
  all three live gates at p < 0.05 in the same board run (`honesty_lock_d10_d12`
  is untouched).
* The gain above is on the procedural D11 family only; D10 (wrong-hint) and
  D12 (reversal) have generators wired and verified but have not yet been
  shown to beat chance on a full trained checkpoint.

## 5. Checks run for this lane

```
make -j4 wubu_fast
./scripts/check_all_headers.sh
make -j4 test_hyper_rl test_live_rl test_rl_curriculum
./test_hyper_rl && ./test_live_rl && ./test_rl_curriculum
make -j4 test_hyper_rl_san test_live_rl_san test_rl_curriculum_san
python3 scripts/wubu_rl_curriculum.py self-test
python3 scripts/wubu_rl_curriculum.py contract --binary ./test_rl_curriculum
```
