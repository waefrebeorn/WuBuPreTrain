# NVIDIA-NeMo → `~ WuBu ~` Non-Euclidean C11 SLERM Blueprint

**Origin:** Complete architectural audit of all 29 active functional repositories in [`github.com/NVIDIA-NeMo`](https://github.com/NVIDIA-NeMo) (fetched live 2026-12-27; excluding `.github`).

**Core Thesis (SLERM, Not Fork):** NVIDIA NeMo's open-source ecosystem is a comprehensive Euclidean PyTorch/Python blueprint stack covering pretraining, emerging optimizers, RL/agentic gyms, synthetic data, PII privacy, guardrails, routing, evaluation, trace diagnostics, and speech/voice agents. `~ WuBu ~` does **not** fork or wrap NeMo's Euclidean stack. Instead, we **SLERM** (ground-up pure C11 reimplementation on nested non-Euclidean Poincaré balls `B_{c_i}^{d_i}` under Plato's Key `y = T_up(F_local(T_down(x)))`) every single blueprint so `~ WuBu ~` natively learns, optimizes, curates, guards, routes, evaluates, and speaks in hyperbolic geometry on CPU and GPU.

---

## Complete 29-Repo Blueprint Mapping (ALL OF THEM)

### Lane 1 — Pretraining, Optimizers, & Experiment Core (`phase8_l1`, Gate `AM`)
| NeMo Blueprint (Euclidean) | `~ WuBu ~` Non-Euclidean C11 SLERM Counterpart |
|---|---|
| `Emerging-Optimizers` | Riemannian Muon / SOAP / orthogonalized tangent-space Newton-Schulz preconditioning (`wubu_nemo_opt.c`) paired with `WuBuHoloGrad` (`g = q·2π + r`) and Cayley `SO(d)` retraction inside `wubu_fast` |
| `Automodel` | Native C11 distributed/sharded atomic ball-shell orchestration with zero-copy `.wubu` named-tensor warm-start |
| `Nemotron` | Curated training recipes, curriculum schedules, and Dory2.0 / Nemotron mother-seed distillation configs |
| `Run` | Deterministic C11/CLI experiment launcher, config snapshotter, and seed/artifact manifest tracker |
| `FW-CI-templates` | Strict `-std=c11 -Wall -Wextra -Werror`, ASan/UBSan, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` permanent CI gate templates |

### Lane 2 — Agentic RL, Gyms, Self-Improvement & Memory (`phase8_l2`, Gate `AN`)
| NeMo Blueprint (Euclidean) | `~ WuBu ~` Non-Euclidean C11 SLERM Counterpart |
|---|---|
| `RL` | Geodesic GRPO / RLVR policy optimization with conformal tangent clipping (`wubu_nemo_gym.c`) |
| `labs-molt` | Lightweight, agentic-first hyperbolic RL loop directly driving `wubu_fast` + `wubuos` |
| `ProRL-Agent-Server` | Multi-turn verifiable tool-execution server with isolated sandbox harness & held-out task streams |
| `Gym` | Verifiable task runner scoring every rollout with deterministic graders (zero in-sample leakage) |
| `labs-agent-experimenter` | Automated hypothesis-proposal → benchmark-eval → keep-if-improved loop on hyperbolic ball configs |
| `agent-hardener` | Adversarial failure-mode red-teamer feeding directly into Devil's Advocacy Board (`Gate S`) |
| `nemo-helix` | Speed/accuracy/safety Pareto optimizer for deployed `wubuos` agents |
| `labs-OO-Agents` | Composable C11 struct-based nested-ball agent primitives with typed tool schemas |
| `labs-agent-memory-datasets` | Persistent hyperbolic filesystem KV-memory (`wubuos` KVFS) episodic recall benchmarks |

### Lane 3 — Data Curation, Synthetic Generation, Privacy & UserSim (`phase8_l3`, Gate `AO`)
| NeMo Blueprint (Euclidean) | `~ WuBu ~` Non-Euclidean C11 SLERM Counterpart |
|---|---|
| `Curator` | Streaming hyperbolic semantic dedup (Poincaré distance clustering) & quality filtering on zero-download Parquet |
| `DataDesigner` | Seed-to-synthetic structured data generator guided by hyperbolic curriculum coverage (`wubu_nemo_data.c`) |
| `DataDesignerPlugins` | Pluggable C11 generator/validator callbacks for math, code, tool-use, and reasoning domains |
| `SDG-PGMs` | Hyperbolic probabilistic graphical models (tree/hierarchy-native factor graphs on `B_c^d`) for structured SDG |
| `Safe-Synthesizer` | Differentially private synthetic data generator with bounded Riemannian sensitivity |
| `Anonymizer` | Context-aware PII detection & structure-preserving replacement in streaming C11 buffers |
| `UserSim` | Population-grounded simulated user personas represented as distinct regions on the Poincaré ball for pre-deployment stress testing |

### Lane 4 — Guardrails, Multi-Shell Routing, Evaluation & Trace Diagnostics (`phase8_l4`, Gate `AP`)
| NeMo Blueprint (Euclidean) | `~ WuBu ~` Non-Euclidean C11 SLERM Counterpart |
|---|---|
| `Guardrails` | Programmable geodesic safety boundaries (hyperbolic radial/angular policy rails) enforced in C11 inference (`wubu_nemo_guard_eval.c`) |
| `Switchyard` | Curvature- and complexity-aware router dispatching queries across atomic WuBu shells / loop depths / backends with unified API schema |
| `Evaluator` | Reproducible external benchmark harness adapter (`lm-evaluation-harness` / EvalPlus / RULER / SWE-bench compatible JSONL) |
| `eval-author` | Automated coverage-gap detector generating new adversarial test families with planted-failing fixtures |
| `nemo-compass` | Hyperbolic trace clustering to surface systematic failure modes across thousands of agent rollouts |
| `Lens` | Real-time manifold telemetry inspector (per-shell curvature, `max_bn2`, effective rank, attention entropy, token latency) |

**Status: landed in Gate `AP`** — [`docs/NEMO_GUARD_SWITCH_EVAL.md`](NEMO_GUARD_SWITCH_EVAL.md) (`include/wubu_nemo_guard_eval.h`, `src/wubu_nemo_guard_eval.c`, `tests/test_nemo_guard_eval.c`). Live wiring: `wubu_fast --guardrails --lens-json`.

### Lane 5 — Speech & Full-Duplex Voice Agents (`phase8_l5`, Gate `AQ`)
| NeMo Blueprint (Euclidean) | `~ WuBu ~` Non-Euclidean C11 SLERM Counterpart |
|---|---|
| `Speech` | Pure C11 acoustic front-end + hyperbolic ASR/TTS ball shells (`wubu_nemo_speech.c`) with strict SNR >= 30 dB and FD gradient < 1e-6 |
| `labs-Voice-Agent` | Full-duplex streaming voice-agent loop nesting VAD, acoustic tokens, and `wubuos` tool turns inside Poincaré shells |

---

## Anti-LARP Enforcement Rules (Mandatory Across All 5 Lanes)
1. **No unwired toys:** Every C11 module must be compiled into `Makefile` and wired into live `wubu_fast` or `wubuos` execution paths (not called only from its own unit test).
2. **Compute-matched Euclidean vs Poincaré ablation:** Every modeling/optimizer lane must compare against an exact parameter- and compute-matched Euclidean baseline with fair compiler flags.
3. **Held-out splits & planted-failing fixtures:** Zero in-sample train/eval reuse; every gate test must include planted-failing fixtures that fail loudly.
4. **Strict numeric gates:** `-std=c11 -O2 -Wall -Wextra -Werror`, ASan+UBSan clean (`0` leaks, `0` UB), FD gradient error `< 1e-6`, SNR `>= 30 dB`, and permanent gates `AM`–`AQ` in `scripts/wubu_regression_eval.sh`.
5. **Timeless naming & zero secrets:** Never bake version numbers into filenames or C symbols; never hardcode manifold constants.
