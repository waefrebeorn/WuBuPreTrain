# Arm-2 learnability-aware sampling and replay pilot (measured negative, not adopted)

Status: seeds 42-44 same-seed matched pilot measured negative; not adopted. Pooled old downstream accuracy is tie or worse for every replay arm (uniform 0.3568 tie, spaced 0.3464, learnability-uniform 0.3516, learnability-spaced 0.3359 versus naive 0.3568, frozen-old 0.3867); new-domain Wilson 95% CIs overlap naive; per-domain BPC is mixed with agent regress in uniform/spaced; no Pareto win. Per-seed reports and per-domain tables are in checkpoints/arm2_learnability_replay/seed{42,43,44}/report.json.

Design and gate: `docs/TRAINING_DIVERSIFICATION_DESIGN.md` Arm 2 (lines 22-31) and G4.
Driver: `scripts/wubu_arm2_learnability_replay_pilot.py`.
Unit checks: `tests/test_arm2_learnability_replay_pilot.py`.

## Research basis

- When to Review: Spaced Repetition for Continual Pre-Training of Language Models —
  https://arxiv.org/abs/2608.17530. Schedules sample rehearsal with SuperMemo-2 (SM-2), maps
  per-example perplexity to a recall-quality signal, recovers 5-37 pp old-knowledge accuracy
  lost by naive continual pre-training across model scales, and improves the
  stability-plasticity trade-off versus uniform replay. This is the basis for the SM-2 arms
  and the old-domain recovery gate.
- Replay on Demand: An Emergent Curriculum for Balancing Adaptation and Forgetting in
  Continued Pretraining — https://arxiv.org/html/2609.40089. Derives replay allocation from
  the model's learning dynamics, prioritising adaptation samples by remaining learning
  potential and replay samples by observed forgetting. Basis for the learnability-window
  pool (chunks the current model solves sometimes, not always/never).
- A Data-Centric Perspective on the Lifecycle of LLMs — https://arxiv.org/html/2612.34128.
  Learnability curricula and late-stage annealing modulate exposure (design-doc basis).
- Forgetting in Language Models — https://arxiv.org/html/2605.26097. Pretraining-data replay
  greatly reduces forgetting; self-generated replay is a fallback when pretraining data is
  unavailable (design-doc basis).
- Beyond Random Sampling: Efficient Language Model Pretraining via Curriculum Learning —
  https://aclanthology.org/2026.eacl-long.271. Model/example difficulty signals guide data
  ordering and pacing (design-doc basis).
- Revisiting Replay and Gradient Alignment for Continual Pre-Training of Large Language
  Models — https://arxiv.org/html/2508.01908. A moderate replay rate (25%) is a more valuable
  compute investment than model size; 50% is less efficient. Basis for a matched replay budget.
- Simple and Scalable Strategies to Continually Pre-train Large Language Models —
  https://arxiv.org/html/2403.08763v4. LR re-warming/re-decay plus replay mitigates forgetting.
  The pilot keeps LR fixed unless `--lr` pins it so LR is not a confound.
- TiC-LM: A Web-Scale Benchmark for Time-Continual LLM Pretraining —
  https://aclanthology.org/2025.acl-long.1551.pdf. Fixed-ratio replay plus schedule works on
  general web data but the optimal balance is domain-dependent; basis for matched-control
  comparisons rather than assuming one replay ratio.

## Located flags and harness (no new C code)

Existing trainer flags (`src/wubu_main.c`):

| flag | line | use in this pilot |
| --- | ---: | --- |
| `--train`, `--val`, `--val-domains` | 5806, 5816, 5817 | stage corpora / per-domain held-out BPC |
| `--resume`, `--load` | 5818, 5820 | phase-2 continual training from phase-1 checkpoint |
| `--eval-logprobs` + `--stdin-jsonl` | 5822, 5823 | per-chunk greedy accuracy (learnability) and downstream256 |
| `--curriculum` | 6018 | existing stream curriculum engine (basin admission at 8640); left OFF here |
| `--save-opt` | 5838 | optimizer state carried across resume stages |
| `--eval-stride`, `--eval-history` | 6640, 7134 | optional eval history during stages |
| `--steps`, `--batch`, `--workers`, `--lr`, `--seed`, `--scale` | 7141-7542 | matched-budget knobs |

There is no native learnability-window, SM-2, or replay-scheduling flag in the trainer; this
pilot therefore controls composition via stage corpora plus `--resume`, exactly like the
Arm-1 pilot. No C source is changed.

Downstream256 harness: `scripts/wubu_llb_pilot.py` `wilson_ci` (line 54) and
`downstream_accuracy_ci` (line 153), using `scripts/wubu_arm3_self_teacher_pilot.py`
`eval_logprobs` (line 122): 256 greedy-byte continuation requests from held-out text with
Wilson 95% CIs. The Arm-2 pilot reuses that mechanism for the old-domain pool and both
old-domain and new-domain gate metrics, with the same request seed across arms.

## Arms (same seed, phase-1 steps, phase-2 steps, batch, context, token budget)

- `naive_cpt`: continue on new domains (`agent`) with no replay.
- `uniform_replay`: replay old-domain chunks uniformly from the pool (same total replay count).
- `spaced_replay`: SM-2 scheduling over the same pool (quality = greedy byte accuracy on the
  reviewed chunk mapped to 0..5; ease clamped at 1.3; quality < 3 resets reps/interval).
- `learnability_uniform_replay`: uniform replay restricted to the learnability window
  (chunks the frozen phase-1 model scores in `[--learnability-lo, --learnability-hi]`).
- `learnability_spaced_replay`: SM-2 scheduling over the learnability window.
- `baseline_frozen_old`: phase-1 checkpoint only (old-domain reference, zero phase-2 steps).
- `baseline_full_mix`: from-scratch old+new mix at matched total steps (control).

Gate (completeness, not efficacy): matched params, phase-2 steps and tokens; learned window
non-empty; equal replay budget across replay arms; per-domain BPC rows finite for every arm
and domain; downstream256 rows present for old and new domains; no train/val source leak.
Reported comparisons: old-domain recovery pp versus naive CPT and uniform replay, new-domain
gain pp versus frozen-old and naive CPT, and per-domain BPC table (no pooled claim without it).

## Exact same-seed matched-control commands (coordinator, heavier compute)

Run from repo root `/home/wubu/WuBuPreTrain` with the `wubu_fast` binary built there; each seed
is independent and matched at the same steps/tokens/batch/worker/seed settings:

```bash
for s in 42 43 44; do
  python3 scripts/wubu_arm2_learnability_replay_pilot.py \
    --root /home/wubu/WuBuPreTrain \
    --binary /home/wubu/WuBuPreTrain/wubu_fast \
    --scale tiny --seed "$s" --steps 400 --continue-steps 200 --continue-stages 6 \
    --batch 4 --workers 2 --chunk-bytes 384 \
    --replay-pool 64 --replay-chunks-per-stage 4 \
    --learnability-lo 0.15 --learnability-hi 0.85 --learnability-positions 8 \
    --downstream-samples 256 \
    --workdir "checkpoints/arm2_learnability_replay/seed${s}" \
    --json-out "checkpoints/arm2_learnability_replay/seed${s}/report.json" \
    --markdown-out "checkpoints/arm2_learnability_replay/seed${s}/ARM2_REPORT.md"
done
```

Artifacts per seed: `checkpoints/arm2_learnability_replay/seed{42,43,44}/report.json`,
`ARM2_REPORT.md`, and per-arm checkpoints under `.../arms/`.

## Local smoke validation (CPU-light, this sandbox)

- `python3 scripts/wubu_arm2_learnability_replay_pilot.py --self-test` -> `self-test OK`.
- `tests/test_arm2_learnability_replay_pilot.py` -> 8/8 deterministic checks pass
  (stage allocation, learnability band, SM-2 monotonicity/reset, uniform schedule budget and
  determinism, due-first selection, quality mapping, request bounds, pool determinism).
- Tiny 2-step smoke run against `/home/wubu/WuBuPreTrain/wubu_fast` (seed 42, 2+2 steps,
  window `[0.15, 0.85]`) completed in ~3.5 s and failed closed on an empty learnability window
  at that scale; with window `[0.0, 1.0]` the gate was green with all replay arms matched at
  replay total 2. These smoke numbers validate wiring only and are not an efficacy result.

## Honesty locks

- This pilot does not claim adoption; `adoption_claim` is false in every report.
- Pooled improvements are not quoted without the per-domain table.
- D10/D11/D12 and NIAH verdicts are untouched.
- Tiny CPU-only local corpora; not a full-scale model-quality claim.
