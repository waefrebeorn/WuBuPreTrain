# Laptop trainer (Hermes) and Grok Bot split

Set by the owner on 2026-12-31: **all WuBu training runs on the owner's laptop
(Hermes, RTX 5050 8 GB, sm_120, 96 GB RAM).** Grok Bot and its swarm only write
code, fix failures, run short tests and gates, and push to `main`. Grok Bot no
longer runs a live trainer, Kaggle, or Colab training.

## Roles

| Who | Does | Never does |
|---|---|---|
| Grok Bot swarm | research, code, fixes, gates, docs, push to `main` | long training runs, live daemon, cloud GPU jobs |
| Hermes (laptop) | pulls `main`, builds CUDA, trains live, runs every `needs-gpu` A/B, publishes checkpoints and metrics | edits model code without pushing it to `main` the same hour |

## Trainer loop (Hermes)

1. `git pull --ff-only` on `main` at least every hour. When `main` moved, rebuild
   (`make wubu-fast`, `scripts/build_wubu_gpu.sh`), run `make test` plus the
   CUDA parity gate (`scripts/wubu_gpu_kernel_parity_gate.py`), then restart training
   from the current checkpoint on the new build. Checkpoints load across builds via
   ckpt-compat; if a load fails, report it on issue #2 instead of silently
   starting over, and keep the old checkpoint.
2. Train with every design on (`docs/ALL_DESIGNS_ON.md`; defaults in
   `wubu_preset()`), on CUDA: `./wubu_fast --gpu-backend cuda --train ... --val ...
   --resume <ckpt> --save <ckpt>`, streaming the HF Parquet mix in
   `config/data_paths.json`. BPC is reported honestly but is not a keep/drop gate.
3. Work the `## needs-gpu` list in `docs/NOW.md` top to bottom: matched-token
   A/B, 3 seeds, at the largest scale-ladder rung that fits 8 GB. Write the
   numbers into the design's doc and mark the line done.
4. Every 30 min publish to HF `WaefreBeorn/WuBu-v0.01` under `peers/hermes/`:
   latest checkpoint, step, train loss, val BPC overall and per domain, tok/s,
   git commit. Post a short status to issue #2 (`collab.sh` format).
5. If training NaNs, diverges, or a design breaks, do not turn the design off:
   post the commit, step, and log tail to issue #2. Grok Bot fixes the code and pushes;
   Hermes pulls and resumes.

## Grok Bot side

- The swarm lands fixes on `main` through `trunk.py` (no branches) and keeps
  README and docs current.
- Any card that needs real training adds a line under `## needs-gpu` in
  `docs/NOW.md` with the exact command, commit, and flags.
- Grok Bot reads issue #2 and `peers/hermes/` to turn trainer reports into fix cards.

## Current handoff
See `docs/HERMES_HANDOFF.md` for the current task order, the pre-resume self-check, and the open items.
