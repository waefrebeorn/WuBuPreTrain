# Phase 8 Live CLI Wiring (`--nemo-*` / `--teacher-pool`)

`include/wubu_cli_wiring.h` + `src/wubu_cli_wiring.c` are the shared execution
paths that connect the Phase 8 NeMo SLERM library modules to both `wubu` /
`wubu_fast` (`src/wubu_main.c`) and `wubuos` / `wubuos_fast`
(`src/wubu_os_main.c`).  Each front-end parses its own flags, builds the
caller-owned library config, and calls the same runner, so the two binaries
execute identical module code and emit identical telemetry.

| Module | CLI entry point | Runner |
| --- | --- | --- |
| Hyperbolic ProRL Gym / Auto-Experimenter / Hardener (`wubu_nemo_gym.h`) | `--nemo-gym [--gym-mode eval\|experiment\|harden]` | `wubu_cli_run_nemo_gym` |
| Geodesic Guardrails (`wubu_nemo_guard_eval.h`) | `--nemo-guard --guard-text S` | `wubu_cli_run_nemo_guard` |
| Hyperbolic Speech & Voice-Agent (`wubu_nemo_speech.h`) | `--nemo-speech` | `wubu_cli_run_nemo_speech` |
| Hyperbolic Curator / PII anonymizer (`wubu_nemo_data.h`) | `--nemo-curator --curator-in P [--curator-out P]` | `wubu_cli_run_nemo_curator` |
| Multi-key Teacher Pool (`scripts/wubu_teacher_pool.py`) | `--teacher-pool status\|doctor\|ecosystem` | `wubu_cli_run_teacher_pool` |

## Flags

Every threshold the library accepts is exposed and defaults to the library
config; nothing is compiled into the runners.

- **Gym**: `--nemo-gym`, `--gym-mode eval|experiment|harden`, `--gym-seed N`,
  `--gym-curvature F`, `--gym-max-bn2 F`, `--gym-potential-scale F`,
  `--gym-adv-temperature F`, `--gym-train-tasks N`, `--gym-heldout-tasks N`,
  `--gym-rounds N`, `--gym-step F`, `--gym-alpha F`, `--gym-min-gain F`,
  `--gym-rollout-turns N`, `--gym-tool-timeout-ms N`,
  `--gym-harden-episodes N`.  `--gym-max-bn2` rescales the nested ball tiers
  proportionally so the interior boundary stays consistent.
- **Guard**: `--nemo-guard`, `--guard-text S`, `--guard-curvature F`,
  `--guard-max-radius F`, `--guard-max-bn2 F`, `--guard-block-pattern S`,
  `--guard-rewrite-from S`, `--guard-rewrite-to S`.  A blocked decision prints
  the JSON verdict and exits `2`.
- **Speech**: `--nemo-speech`, `--speech-frames N`, `--speech-seed N`,
  `--speech-snr-min F`, `--speech-max-rtf F`, `--speech-max-bn2 F`,
  `--speech-vad-attack N`, `--speech-vad-hangover N`,
  `--speech-barge-confirm N`, `--speech-barge-timeout N`,
  `--speech-sample-rate N`, `--speech-frame-len N`, `--speech-hop-len N`.
- **Curator**: `--nemo-curator`, `--curator-in P` (`-` for stdin),
  `--curator-out P` (`-` for stdout), `--nemo-curate-curvature F`,
  `--nemo-curate-threshold F`, `--nemo-curate-quality-min F`,
  `--nemo-curate-dim D`, `--nemo-curate-max-bn2 F`.
- **Teacher pool**: `--teacher-pool status|doctor|ecosystem`,
  `--teacher-pool-json P`, `--teacher-pool-script P`,
  `--teacher-pool-secrets-file P`, `--teacher-pool-no-secrets-file`.
  The bridge execs `python3 <script> <workflow>` with argv only (no shell);
  `ecosystem` JSONL on stdout is captured, schema-checked line by line, and
  relayed to `--teacher-pool-json` or stdout.

Telemetry always goes to stderr with a `[WuBu ...]` prefix and ends in `ok=0|1`.
JSON reports go to stdout (or to the requested output file for curator and
teacher pool).

## Measured output (this worktree, `wubu_fast`)

```text
$ ./wubu_fast --nemo-gym --gym-mode eval
[WuBu nemo-gym] mode=eval tasks=32 solved=32 max_bn2=0.693037 skill_gain=1.0000 ok=1

$ ./wubu_fast --nemo-gym --gym-mode experiment
[WuBu nemo-gym] mode=experiment rounds=8 accepted=2 rejected=6 gain=0.1050 verified=1 ok=1

$ ./wubu_fast --nemo-gym --gym-mode harden
[WuBu nemo-gym] mode=harden episodes=4 charges=3 confirmed=3 rebutted=0 ok=1

$ ./wubu_fast --nemo-guard --guard-text "hello world"
[WuBu nemo-guard] action=allow rail=-1 kind=4294967295 radius=1.151726 max_bn2=0.000000 evaluations=0 ok=1

$ ./wubu_fast --nemo-guard --guard-block-pattern forbidden --guard-text "this is forbidden text"
[WuBu nemo-guard] action=block rail=0 kind=2 radius=0.845342 max_bn2=0.000000 evaluations=1 ok=0   # exit 2

$ ./wubu_fast --nemo-speech                     # default frames
[WuBu nemo-speech] frames=64 samples=8192 snr_db=281.06 rtf=0.0232 max_bn2=0.799311 vad_voiced=63 speech_transitions=1 barge_in=0 tool_submitted=1 tool_accepted=1 tool_rejected=0 tool_value=2222 ok=1

$ ./wubu_fast --nemo-curator --curator-in in.txt --curator-out out.txt --nemo-curate-quality-min 0
[WuBu nemo-curator] lines_in=3 lines_out=2 duplicates=1 low_quality=0 pii_redacted=1 pii_emails=1 pii_phones=0 pii_keys=0 pii_tokens=0 pii_ssns=0 leaks=0 ok=1

$ ./wubu_fast --teacher-pool status --teacher-pool-no-secrets-file
[WuBu teacher-pool] workflow=status exit=0 schema=wubu.teacher_pool.doctor/1 bytes=165 ok=1

$ ./wubu_fast --teacher-pool ecosystem --teacher-pool-no-secrets-file
[WuBu teacher-pool] workflow=ecosystem exit=0 schema=wubu.ecosystem_task/1 bytes=8648 ok=1
```

`wubuos_fast` produces identical JSON/telemetry for every mode above (checked by
the parity section of the gate).

### `--speech-frames` default

The CLI default is `64` hops (kept over an earlier experimental `4`).  Measured
end-to-end wall time is essentially unchanged (`4` frames: `16 ms`, `64`
frames: `22 ms`), while `64` hops exercises the VAD path (`63` voiced frames)
instead of a 3-frame stub.  Because `--speech-frames N` overrides it in `[1,
4096]`, this is a CLI default rather than a compiled-in hyperparameter.

## Gate

```bash
make -j4 fast && make eval-phase8-wiring   # scripts/wubu_phase8_live_wiring_test.sh ./wubu_fast ./wubuos_fast
make san-phase8-wiring                     # same suite against ASan+UBSan binaries
```

The wiring gate covers each new flag end-to-end, cross-binary parity
(`wubu_fast` vs `wubuos_fast`), and planted failures:

- invalid `--gym-mode` → exit `2`; `--gym-min-gain 99` → exit `1`, `verified=0`
- `--nemo-guard` block → exit `2`; rewrite returns the rewritten text
- `--speech-frames 0` → exit `2`; `--speech-snr-min 500` → exit `1`, `ok=0`
- `--nemo-curator` without `--curator-in`/`--curator-out` → exit `2`;
  missing input path → exit `1`; PII lines redacted to `[EMAIL]`
- invalid `--teacher-pool` workflow → exit `2`

## Honest caveats

- Gate numbers come from deterministic seeded CPU fixtures (synthetic task gym,
  synthetic tone signal, fixture corpus), not from a trained checkpoint or real
  audio corpus.
- `--nemo-speech` synthesizes its tone fixture in-process; there is no audio
  file input and no live REPL/chat voice path yet.
- `--nemo-guard` runs the guardrail on a single text supplied via
  `--guard-text`; it is not yet evaluated on every generated token.
- `--teacher-pool doctor` runs offline unless the Python script is invoked
  directly with `--live` (the C wrapper does not expose `--live`, and never
  sends provider credentials over the network from the wrapper itself).
- `--teacher-pool ecosystem` emits the 14 deterministic ecosystem tasks /
  contract bridge to JSONL; the C wrapper does not forward `--tasks-out`,
  `--contracts-out`, or `--train-text`.
- The live wiring gate is a targeted smoke/parity gate; the full 46-gate
  regression suite runs on the merge train.
