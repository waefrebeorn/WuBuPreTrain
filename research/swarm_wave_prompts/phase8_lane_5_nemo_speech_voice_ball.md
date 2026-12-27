# Phase 8 Lane 5: NeMo SLERM — Hyperbolic Speech & Full-Duplex Voice-Agent Ball (Gate AQ)

Owned files (disjoint): `include/wubu_nemo_speech.h` (new), `src/wubu_nemo_speech.c` (new), `tests/test_nemo_speech.c` (new), `docs/NEMO_HYPERBOLIC_SPEECH.md` (new), `research/swarm_wave_prompts/phase8_lane_5_nemo_speech_voice_ball.md` (this prompt).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` (`test_nemo_speech`, `test_nemo_speech_san`, link `src/wubu_nemo_speech.c` into `wubu_fast`); `scripts/wubu_regression_eval.sh` Gate `AQ` and `CONFIG_SPEC` keys `gate_aq_*`; `scripts/check_all_headers.sh`.

Goal (SLERM NVIDIA-NeMo `Speech` + `labs-Voice-Agent` into pure C11 non-Euclidean `~ WuBu ~`):
1. Build pure C11 **Hyperbolic Acoustic Front-End & Speech Ball** (`src/wubu_nemo_speech.c`): streaming frame windowing, log-mel / spectral codec projection directly onto Poincaré ball shells `B_{c_i}^{d_i}` with inverse reconstruction (strict **SNR >= 30 dB**), causal streaming VAD + barge-in state machine, and full-duplex Voice-Agent turn controller bridging acoustic tokens to `wubuos` tool turns.
2. Verify central finite-difference gradient error `< 1e-6`, interior ball closure `max_bn2 < 0.85`, streaming frame latency within real-time factor `< 0.10`, and planted-failing fixtures (low-SNR corrupt codec, NaN frame, stalled barge-in) failing loudly. All knobs configurable; zero version numbers.

Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test`, `make -j4 san`, `scripts/check_all_headers.sh --json`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS with Gate `AQ` green; commit cleanly on branch (do NOT push).
