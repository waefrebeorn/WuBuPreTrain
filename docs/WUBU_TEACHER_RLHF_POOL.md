# WuBu Teacher / Embedding RLHF Pool (Gate AR)

`scripts/wubu_teacher_pool.py` is the runtime bridge between the local
`~ WuBu ~` training system and the multi-key teacher / embedding API pool. It
feeds **`wubu_fast`** (corpus + distillation) and **`wubuos`** (agentic tool-use
tasks) through three workflows:

| Workflow | Command | Output |
| --- | --- | --- |
| RLHF / GRPO preference + critique | `rlhf` | preference-pair JSONL (`wubu.preference_pair/1`) |
| Hyperbolic teacher embeddings | `embed` | Poincare-ball JSONL (`wubu.ball_embedding/1`) |
| Ecosystem corpus + contract bridge | `ecosystem` | C11 task JSONL (`wubu.ecosystem_task/1`) + contract JSON |

Every knob (base URLs, model routing, curvature, interior norm ratio, epsilon,
boundary `bn2` limit, retry/backoff policy, key slot counts) is supplied via
CLI/config. There are no baked-in manifold constants and no version-coded
filenames or symbols.

## Key pool layout and secret hygiene

- **3 NVIDIA NIM keys** — `NVIDIA_API_KEY_1..3`
- **6 OpenRouter keys** — `OPENROUTER_API_KEY_1..6`

Keys are loaded at runtime from:

1. `/home/box/.wubu_secrets.env` (or `WUBU_SECRETS_ENV`, chmod 600, outside git), then
2. the process environment, which takes precedence.

The secrets file is parsed as plain `KEY=VALUE` data and is never evaluated as
shell code. Key values are **never** printed, logged, echoed, or embedded in any
output artifact:

- `KeyEntry` renders as `nvidia[1]` / `openrouter[1]` and redacts its `repr`.
- Every error, transport message, and traceback string is passed through
  `redact_text()`, which replaces known secret values and any credential-shaped
  substring (`nvapi-`, `sk-`, `sk-or-`, `ghp_`, `hf_`, `keen_`, `xai-`, `AIza`)
  with `[REDACTED]`.
- All JSONL / text artifacts are leak-scanned before and after writing; a leak
  raises `SecretLeakError` and the artifact is never created.
- Gate `D` in `scripts/wubu_regression_eval.sh` scans tracked files for the
  `nvapi-` prefix alongside the existing `ghp_`, `hf_`, `keen_`, `sk-`, `xai-`,
  and `AIza` prefixes.

## Rotation, failover, and deterministic backoff

- Each provider has its own round-robin `KeyPool` ring (`nvidia` period 3,
  `openrouter` period 6). Consecutive calls rotate to the next key.
- Retryable HTTP statuses (`408`, `409`, `425`, `429`, `5xx`) and transport
  errors mark the key with an exponential cooldown and continue with the next
  key. `401`/`403` auth failures rotate to the next key instead of aborting.
- Backoff is deterministic: `min(backoff_max, backoff_base * 2 ** attempt)`
  with no random jitter, so regression tests can assert exact delays.
- When every attempt fails the pool raises `PoolExhaustedError` with a redacted
  message that names only the key label (never the value).

## Workflow: RLHF / GRPO preference and critique generation

Generates candidate responses from rotating teachers (OpenRouter free-tier
models and NVIDIA NIM), then judges them and emits one preference pair per
prompt (`chosen`, `rejected`, `critique`, per-candidate `scores`, and normalised
`grpo_advantages`). Built-in seed prompts cover:

- `D10` — anti-sycophancy / false-premise resistance
- `D11` — procedural execution
- `D12` — meta-linguistic reasoning
- `tool_use` — `wubuos` `TOOL_EXEC` arithmetic tasks

```bash
# Built-in prompts, deterministic heuristic judge
python3 scripts/wubu_teacher_pool.py rlhf \
  --judge none --out /tmp/preferences.jsonl --train-text /tmp/chosen.txt

# Custom prompt JSONL with an LLM judge
python3 scripts/wubu_teacher_pool.py rlhf \
  --prompts prompts.jsonl \
  --teachers "openrouter:<model>:free,nvidia:<model>" \
  --judge "openrouter:<judge-model>:free" \
  --out /tmp/preferences.jsonl
```

## Workflow: hyperbolic teacher embeddings

Calls the NVIDIA NIM `/embeddings` endpoint and projects each teacher vector
`v` onto the Poincare ball `B_c^d` using the exact origin exponential map
`exp_0^c` (matching `wubu_absorb_exp0`):

```
arg      = sqrt(c) * ||v||
scale    = tanh(arg) / arg            (1.0 when arg < eps)
x        = v * scale
bn2(x)   = c * ||x||^2
max_r    = max_norm_ratio / sqrt(c)   (interior clamp)
```

`max_norm_ratio` defaults to `0.9`, giving `max_bn2 <= 0.81 < 0.85`, and the
workflow fails closed unless every projected point satisfies
`max_bn2 < --bn2-max` (`0.85` by default).

```bash
python3 scripts/wubu_teacher_pool.py embed \
  --texts texts.jsonl --model nvidia/nv-embedqa-e5-v5 \
  --curvature 1.0 --max-norm-ratio 0.9 --bn2-max 0.85 \
  --out /tmp/ball_embeddings.jsonl
```

## Workflow: ecosystem corpus and contract bridge

Emits deterministic C11 agentic tasks plus a contract bridge for the sibling
`waefrebeorn` repositories:

| Repository | Contract bridge keys |
| --- | --- |
| `waefrebeorn/WuBuOS` | `.wubu` container, VSL Linux virtualization layer, HolyC JIT |
| `waefrebeorn/slermes` | C11 agent protocol, single-binary agent loop |
| `waefrebeorn/wubuwizard` | `20_PILLARS.md`, KV-as-filesystem, inference blueprint |
| `waefrebeorn/WuBuOffice` | OOXML relationship graph, OpenDocument writer |
| `waefrebeorn/WuBuPad` | piece-table buffer, C/JSON lexers, undo/redo, `AGI_PROTOCOL.md` |
| `waefrebeorn/wubufw-tools` | PE32+ image writer, FAT32 volume writer, UEFI firmware |

Each task carries an explicit C11 acceptance list and a trapped `wubuos`
`TOOL_EXEC` expression with an exact integer oracle. `--train-text` renders the
corpus for `wubu_fast --train`, and `--tasks-out` emits JSONL for `wubuos`
RLHF / tool-use replay.

```bash
python3 scripts/wubu_teacher_pool.py ecosystem \
  --tasks-out /tmp/ecosystem_tasks.jsonl \
  --contracts-out /tmp/ecosystem_contracts.json \
  --train-text /tmp/ecosystem_train.txt
```

## Status, doctor, and tests

```bash
# Availability only (never prints key values)
python3 scripts/wubu_teacher_pool.py status

# Optional authenticated reachability probes
python3 scripts/wubu_teacher_pool.py doctor --live

# Offline deterministic tests (mocked HTTP transport)
python3 tests/test_teacher_pool.py
make eval-teacher-pool

# Optional live provider reachability check
python3 tests/test_teacher_pool.py --live
```

`tests/test_teacher_pool.py` runs offline by default with a mocked HTTP
transport and covers: secrets-file parsing and env precedence, round-robin
rotation, deterministic backoff/failover, transport-error redaction, the
planted-failing secret-leak fixture, RLHF preference output, exact `exp_0`
projection and `max_bn2` verification, ecosystem bridges, and zero-leak CLI
output/artifacts. `--live` additionally probes the configured keys without
printing them.

## Gate AR

`scripts/wubu_regression_eval.sh` runs Gate `AR` (depends on Gate `E`) using
config keys `gate_ar_*`:

- `gate_ar_max_bn2` — interior ball closure bound (default `0.85`)
- `gate_ar_min_tasks` — minimum ecosystem C11 tasks
- `gate_ar_min_pairs` — minimum preference pairs
- `gate_ar_min_rotation_steps` — minimum round-robin rotation checks
- `gate_ar_backoff_base_ms`, `gate_ar_backoff_max_ms`, `gate_ar_max_attempts` —
  retry/backoff policy exercised by the tests

Gate `AR` fails closed unless every check passes, `secret_leaks == 0`, the
planted leak fixture is detected, rotation periods are 3/6, backoff is strictly
increasing, and `max_bn2 < gate_ar_max_bn2`.

## Honest caveats

- Gate `AR` is a Python/CPU-only offline regression that mocks the NVIDIA NIM
  and OpenRouter HTTP transports; it does not prove live provider quality or
  quota behavior.
- The generated preference, embedding, and ecosystem-task artifacts are not yet
  wired into `wubu_fast` training or `wubuos`; `--live` probing is optional and
  outside the regression gate.
- Gate `AR` has not yet received an independent red-team audit.
