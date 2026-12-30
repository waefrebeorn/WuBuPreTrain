# Phase 21 Lane 20: fail-closed live write barrier for bare `--live`

Work in `/workspace/WuBuPreTrain-phase21-l20` on branch
`feat/phase21-l20-live-write-barrier`, starting from
`feat/phase21-l18-live-safeguard-persist` at `360200a`.

Do not touch main, push, or use another lane's worktree. Do not edit wizard
privileged-teacher adaptation (running `phase21_l16`), loss-adaptive scaling
(running `phase21_l17`), BLT compute-matched quality (running `phase21_l19`),
or the running merge train. Do not add another sandbox wrapper. Do not redo
Lane 18's committed chat-save or `--live --continual-train` gate; this lane
closes the separate, still-open bare `--live` hole.

## Measured weakness (verified on 360200a)

Lane 18 stopped `--live --continual-train` from calling `wubu_adapt_online()`
and made one-shot chat save only a committed turn, but bare `--live` (without
`--continual-train`) still takes the legacy ungated path. This was verified in
the finished Lane 18 worktree at `360200a`:

- `src/wubu_main.c:8419-8423`: for `live_mode && !continual_repl`, every turn
  with at least four bytes calls `wubu_adapt_online()` directly. There is no
  admission gate, KL anchor, verified-win check, or exact rollback.
- `src/wubu_main.c:8465-8467`: once `adapted_any` is true, the REPL auto-saves
  the mutated model on exit with `wubu_save()`.
- `docs/CONTINUAL_INTERACTION_TRAINING.md` records bare `--live` printing
  `[live-adapt 3 steps: BPC 2.8031 -> 1.6813 | bn2=0.7631 | step=34091]` and
  saving SHA-256 `07b087f0...`; the same document states that bare `--live`
  is not safeguarded continual training and its persisted weight updates are
  outside admission, KL anchoring, verified-win commit, and exact rollback.
- A fresh 2-step reproduction in `phase21-l18` on
  `/workspace/WuBuPreTrain/checkpoints/wubu.best.wubu`
  (`e3629435607d3f076350da05...`) using

  ```bash
  printf 'teach the sequence alpha beta gamma delta\n' | \
    ./wubu_fast --load <ckpt> --live --adapt-steps 2 --adapt-lr 1e-3 \
    --tokens 8 --save /tmp/wubu_live_probe.wubu
  ```

  printed `[live-adapt 2 steps: BPC 2.8031 -> 2.0128 | bn2=0.7631 | step=34090]`
  and wrote a changed checkpoint with SHA-256
  `eb36845514ed36817d168cc8...`. The input checkpoint was bit-identical to
  the previously recorded `e3629435607d3f076350da05...` prefix.

That is a silent live weight-write surface: a hostile or unverified interaction
can train the model directly, outside the verified-win contract. This is the
same attack surface identified in [Test-Time Training Undermines Safety
Guardrails](https://arxiv.org/html/2605.22984), where inference-time weight
updates are treated as a security surface.

## Research hop (Keenable primary sources)

Use `/home/box/.cargo/bin/keenable search` and
`/home/box/.cargo/bin/keenable fetch` for any additional research; do not
fabricate URLs or results. Starting points already checked:

- <https://arxiv.org/html/2605.22984> — test-time training adds an attack
  surface because gradients at inference time can erode alignment; it also
  proposes post-update behavioural checks.
- <https://github.com/DMontgomery40/plastic> — a transactional safety harness
  for inference-time writes: each update is measured, then committed, rolled
  back, or quarantined.
- <https://arxiv.org/abs/2512.01899> — provably safe model updates and certified
  locally invariant domains; motivates refusing updates outside the safe set
  rather than checking only the input.

## Goal

1. **Make bare `--live` read-only by default.** Without the continual gate,
   a `--live` REPL turn must not call `wubu_adapt_online()`, must not mutate the
   live weights, and must not auto-save adapted weights. The default banner and
   `print_usage` must say that training requires `--continual-train` (or the
   explicit legacy opt-in below).
2. **Put any legacy ungated path behind an explicit opt-in.** If line
   compatibility is kept, add a clearly named flag such as
   `--allow-ungated-live-adapt`. Validate it fail-closed:
   - the flag requires `--live`;
   - it cannot be combined with `--continual-train` (reject with a clear error
     instead of silently choosing one path);
   - it prints a prominent warning and remains documented as ungated / not
     safeguarded continual training;
   - without the flag, `--live` is read-only.
3. **Keep `--live --continual-train` exactly as Lane 18 fixed it.** Every turn
   must continue to go through admission, shadow update, verified-win gate,
   exact rollback, and committed-only persistence. Do not regress the Lane 18
   chat-save or `--live --continual-train` behaviour.
4. **Make the write barrier structurally testable.** Prefer a small
   config/CLI policy helper (e.g. a decision function for "is live adaptation
   allowed for this mode?") or an equivalent single choke point so a regression
   test can prove the default path never reaches `wubu_adapt_online()`.
5. **Add regression coverage** that:
   - fails on `360200a` (bare `--live` prints `[live-adapt]` / changes the
     saved checkpoint);
   - passes after the fix (bare `--live` does not print `[live-adapt]` and
     `--save` does not write a changed checkpoint);
   - proves the explicit legacy opt-in still reproduces the old
     `[live-adapt]` path;
   - proves `--live --continual-train` still gates updates and preserves the
     committed-only save behaviour;
   - proves contradictory flag combinations fail closed.
6. **Measure before and after** on the same checkpoint and probe input:
   - bare `--live` without the gate: `[live-adapt]` presence, model step, and
     output checkpoint SHA-256 (must be absent / unchanged by default);
   - explicit legacy opt-in: the old `[live-adapt]` behaviour is preserved;
   - `--live --continual-train` rejected and verified turns: unchanged gate
     and persistence results.
   Keep the exact commands and numbers in the lane report and docs.

## Documentation

Update `README.md`, `docs/CONTINUAL_INTERACTION_TRAINING.md`, and the CLI usage
text (`print_usage`) with the new default, the explicit legacy flag, the
before/after measurements, and the honest caveats. Keep the existing
`--live --continual-train` documentation accurate. Do not claim the continual
canary is a genuinely disjoint corpus; that remains a known caveat.

## Required feature verification (fast only)

Run only focused checks; never run the full `scripts/wubu_regression_eval.sh`.

- `make -j4 all && make -j4 fast` with `-Werror` clean.
- `./scripts/check_all_headers.sh`
- Only your new/modified tests plus the targeted live-write-barrier gate.
- Keep `./test_continual_train` and `./test_continual_train_san` green if they
  are touched.

## Rules

- Timeless names only; no numeric version suffixes or dotted version tags in
  filenames, binaries, structs, functions, macros, or code.
- No hardcoded manifold constants or hyperparameters; any new policy or
  threshold must come from config/CLI/tensor state.
- Do not edit D10/D11/D12 quality or NIAH fixtures. Keep D10/D11/D12 and
  long-context NIAH (`2/4 = 50%`, one-sided `p = 0.2617`) as
  `CONFIRMED_WEAKNESS` unless separately measured.
- Do not touch `/workspace/WuBuPreTrain` main, do not push, and do not run the
  full regression script.
- Remove untracked test binaries and temporary checkpoints before committing,
  inspect the staged diff for secrets and unrelated changes, and commit cleanly
  on `feat/phase21-l20-live-write-barrier` only.
