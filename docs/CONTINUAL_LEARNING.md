# WuBu Continual Learning: SDFT / iSDFT On-Policy Self-Distillation

**Status:** mechanism implemented and wired into the interaction-time continual
loop behind `--continual-update sft|sdft|isdft`. Per the owner ALL DESIGNS ON
order (2026-12-31), the **enabled default is `isdft`** with the ICL-strength
probe live: SDFT/iSDFT run only when the measured held-out
teacher-minus-student NLL gap clears `icl_gap_threshold` (default `0.05`);
otherwise the update automatically falls back to SFT with the KL anchor. The
CLI `--continual-update sft` remains available for a temporary control
experiment.

Measured at scale-ladder rung 0 (929,763 params, fresh seeded init, 3 seeds):
SDFT and iSDFT do **not** beat SFT here. This is expected from the source
papers, which report SDFT winning only once in-context learning is strong (it
lost to SFT at 3B and won at 7B and 14B). The design stays enabled by default
with honest reporting.

References:

- Shenfeld, Damani, Hübotter, Agrawal, *Self-Distillation Enables Continual
  Learning*, arXiv:2601.19897 (`https://github.com/idanshen/Self-Distillation`).
- *iSDFT: Information-Proximal Self-Distillation for Continual Learning in LLMs*,
  arXiv:2609.24646.

## 1. Mechanism

One admitted interaction supplies a prompt `x` and a demonstration `c`.  Both
are gated by the existing continual admission gate (taint/secret/malformed/
verified-reward) and the existing transactional shadow: KL anchor, interior
ball check, canary/locality checks, and exact rollback on any failure.

**SFT (control / fallback).** Cross-entropy on the demonstration plus the
KL anchor to the pre-update (base) policy. Selected explicitly with
`--continual-update sft` or automatically by the ICL probe below threshold.

**SDFT (on-policy reverse KL).** The same weights play both roles:

1. The student (prompt only) samples an on-policy rollout `y ~ π(·|x)`.
2. The teacher is the same weights conditioned on the demonstration
   (`x, c`), and gets the student's prefix; both forwards are evaluated on
   `y`.
3. Per prediction position the loss is reverse KL
   `KL(π_student(·|x, y_<t) || π_teacher(·|x, c, y_<t))`.

Implemented in `wubu_seq_reverse_kl_grad` (`src/wubu_model.c`) which returns
the differentiated loss `temperature^2 * KL(softmax(z/T) || softmax(z_t/T))`
and the exact gradient with respect to the student logits (softcap Jacobian
included), then runs the usual backward pass with the CE gradient zeroed
(`ce_scale = 0`). The returned value, `out_kl`, and the reported
`sdft_reverse_kl` are all temperature-scaled, so they match the gradient at
`--continual-sdft-temp != 1`.

**iSDFT (information-proximal target + frozen-base anchor).** Per position:

- `P = softmax(student logits)`, `T = softmax(teacher logits)`
- `η(v) = log T(v) - log P(v)`, budget `γ = ρ · KL(T || P)`
- bisection solves `E_{Q(λ)}[η] = γ` for the local tilt `λ ∈ [0, 1]` with
  `Q(λ) ∝ P · exp(λ η)`, i.e. the closed-form exponential target
  `Q*(v) ∝ P(v)^(1-λ) T(v)^λ`
- student minimises `KL(Q* || P)` plus the frozen-base anchor
  `μ · KL(P_base || P)`, reusing the existing `kl_anchor` term evaluated on
  the identical on-policy sequence.

`wubu_continual_isdft_target` implements the closed-form target; the anchor
reuses the existing `kl_anchor` KL term.

**KV/prefix handling.** The teacher's demonstration prefix is evaluated once
per update step and re-used for all on-policy positions (the shared-weights
"two forwards" pattern): a single teacher forward over
`prompt + demo + student_prefix` aligned to the student rollout rows.  The
student rollout itself is produced incrementally through the recurrent
`WuBuState` (`wubu_step_token`) so the prompt prefix is not re-run per token.

### ICL-strength probe (auto-gating)

`wubu_continual_icl_probe` splits a demonstration after its midpoint and
scores the held-out tail twice: student context `prompt` vs teacher context
`prompt + demo_prefix`.  `gap = student_nll - teacher_nll` (nats/token).
When `--continual-update sdft|isdft` is selected, `icl_probe_enabled` measures
this gap on the interaction and the update **automatically falls back to SFT
with the KL anchor** whenever `gap < icl_gap_threshold` (default `0.05`).
The probe result and the effective update rule are recorded in
`WuBuContinualResult` (`icl_probe_evaluated`, `icl_gap`, `icl_probe_passed`,
`update_mode_used`) and printed by `wubu_fast`.

## 2. CLI wiring

```bash
./wubu_fast --load <ckpt> --continual-train \
  --continual-update sdft \         # sft | sdft | isdft
  --continual-icl-threshold 0.05 \
  --continual-sdft-tokens 24 --continual-sdft-temp 1.0 \
  --continual-sdft-seed 24055 --continual-isdft-rho 0.5 \
  --continual-payload p.txt --continual-response d.txt \
  --continual-canary canary.txt --continual-locality-canary loc.txt \
  --continual-report out.json --save out.wubu
```

The same flags feed the `--live` and chat continual paths.  Everything is
caller-configurable; no thresholds are compiled in.  All existing
taint/provenance/KL-anchor/rollback/verified-win gating is unchanged and
applies to SDFT/iSDFT too.

## 3. Sequential 3-task evaluation

`tests/sdft_seq_eval.c` (`make sdft_seq_eval`) runs a matched-seed sequential
3-task protocol at **scale-ladder rung 0** (`base` preset, current
all-designs-on defaults, **929,763 params**; rungs 1-5 in
`docs/SCALE_LADDER.md` are proposal-only and no larger rung is trained in
this worktree). Tasks are three real data-atlas domains in order:
`math → code → agent_tool`. Task demos come from
`data/val/atlas_<domain>_task.txt`; forgetting is measured as per-domain BPC
(and top-1 byte accuracy) on every atlas val shard
(`data/val/atlas_<domain>.txt`) after each task. Seeds 42, 43, 44; 3 demos
per task; one adapt step per interaction; every interaction is gated by
`wubu_continual_interact`.

**No pretrained checkpoint exists in this worktree**, so every arm starts
from the same fresh seeded initialization (matched seed, matched params,
matched tokens). This is a pilot measurement of the mechanism, not a claim
about a trained model.

### 3.1 Auto-gated run (`--icl-threshold 0.05`, default)

| mode | new-skill acc (math → code → agent_tool) | mean forget BPC (math / code / agent_tool) | commits |
| --- | --- | --- | --- |
| sft | 0.0052 / 0.0315 / 0.0105 | -0.0003 / -0.0010 / -0.0001 | 6/27 |
| sdft | 0.0052 / 0.0315 / 0.0105 | -0.0002 / -0.0010 / -0.0001 | 6/27 |
| isdft | 0.0052 / 0.0315 / 0.0105 | -0.0002 / -0.0010 / -0.0001 | 6/27 |

Because the fresh seeded model has weak ICL, the probe never cleared the
0.05 nat/token gap; all three modes therefore applied the SFT fallback and
produced identical accuracy/BPC at matched seeds.

### 3.2 Forced mechanism run (`--icl-threshold -1e9`, probe always passes)

| mode | new-skill acc (math → code → agent_tool) | mean forget BPC (math / code / agent_tool) | commits |
| --- | --- | --- | --- |
| sft | 0.0052 / 0.0315 / 0.0105 | -0.0003 / -0.0010 / -0.0001 | 6/27 |
| sdft | 0.0052 / 0.0315 / 0.0079 | 0.0000 / 0.0000 / 0.0000 | 0/27 |
| isdft | 0.0052 / 0.0315 / 0.0079 | -0.0000 / -0.0000 / 0.0000 | 1/27 |

When SDFT/iSDFT actually run, the verified-win gate rejects almost every
update (0/27 and 1/27 commits vs 6/27 for SFT) and the agent_tool skill
accuracy is lower. **SDFT/iSDFT are not a win at rung 0 with the current ICL
strength**, but the enabled default stays `isdft` (ICL-probe gated) per the
ALL DESIGNS ON order, with `--continual-update sft` available only for
temporary controls.

### 3.3 Efficiency (same seeds, matched params/tokens)

Measured by `sdft_seq_eval` per run (3 seeds averaged; host under heavy
shared load, so latency/energy are noisy):

| mode | params | resident peak RSS | checkpoint footprint | latency ms/token | energy J/token |
| --- | --- | --- | --- | --- | --- |
| gated sft | 929,763 | 73.3 MB | 3.72 MB | 138.0 | 1.928 |
| gated sdft | 929,763 | 73.3 MB | 3.72 MB | 153.5 | 1.922 |
| gated isdft | 929,763 | 73.3 MB | 3.72 MB | 144.2 | 1.703 |
| forced sft | 929,763 | 73.3 MB | 3.72 MB | 119.8 | 1.683 |
| forced sdft | 929,763 | 73.3 MB | 3.72 MB | 115.1 | 1.625 |
| forced isdft | 929,763 | 73.3 MB | 3.72 MB | 123.5 | 1.623 |

`resident_bytes` is peak process RSS (`getrusage`), `disk_bytes` is the
`wubu_save` checkpoint size, and `energy_j_per_token` uses the same
15 W/core CPU-seconds convention as `scripts/wubu_efficiency_pareto.py`.
Latency includes the evaluation passes and (for gated sdft/isdft) the ICL
probe forward pass. There is no accuracy/Pareto win: SDFT/iSDFT pay extra
forward passes for the teacher and do not improve accuracy at this scale.

## 4. Regression gate

`tests/test_sdft.c` (suite `test_sdft`, Gate **EJ** in
`tests/test_sdft.c` (suite `test_sdft`, Gate **FN** in
`scripts/wubu_regression_eval.sh` / `scripts/check_all_headers.sh`) is the
strict numeric regression:

- reverse-KL gradient descends the loss on one parameter step; an empty
  position mask yields exactly zero KL; the reported loss/`out_kl` equal
  `temperature^2 * KL` and match the gradient at `temperature != 1`;
- iSDFT targets hit `E_Q[log(T/P)] == rho · KL(T || P)` for
  `rho ∈ {0.25, 0.5, 1.0}` and the `rho = 1` target equals the teacher logits
  (`lambda = 1`);
- the ICL probe returns finite, positive NLLs that match an independent
  cross-entropy recomputation, and the demonstration prefix changes the
  teacher NLL;
- the gated interaction path applies SDFT/iSDFT, and the ICL probe passes and
  falls back to SFT at realistic thresholds (`gap ∓ 0.01` and the default);
- the all-designs-on default is `isdft` with the ICL probe enabled.

## 5. Verification

```bash
make -j2 wubu-fast
./scripts/check_all_headers.sh
make -j2 test_sdft && ./test_sdft
make -j2 sdft_seq_eval
./sdft_seq_eval --rung base --seeds 42,43,44 --demos 3 --chunks 1 \
  --out obj/sdft_seq_eval_gated.json
./sdft_seq_eval --rung base --seeds 42,43,44 --demos 3 --chunks 1 \
  --icl-threshold -1000000000 --out obj/sdft_seq_eval_forced.json
```

`./test_sdft` passes 108/108. The pre-existing `test_continual_train` suite is
pinned to `update_mode = sft` for its older contract checks; it reports the
same 65/29 result before and after this change on current main (scale-gate
checks driven by the newer all-designs-on model defaults).
