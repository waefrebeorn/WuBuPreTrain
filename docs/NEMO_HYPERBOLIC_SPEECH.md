# NeMo SLERM: Hyperbolic Speech & Full-Duplex Voice-Agent Ball (Gate AQ)

Pure C11 non-Euclidean reimplementation ("SLERM", not a fork) of the NVIDIA-NeMo
`Speech` and `labs-Voice-Agent` blueprints for `~ WuBu ~`.

Owned module: [`include/wubu_nemo_speech.h`](../include/wubu_nemo_speech.h),
[`src/wubu_nemo_speech.c`](../src/wubu_nemo_speech.c),
[`tests/test_nemo_speech.c`](../tests/test_nemo_speech.c).

## Blueprint mapping

| NeMo blueprint (Euclidean) | WuBu hyperbolic SLERM counterpart |
|---|---|
| `Speech` acoustic front-end | Streaming sqrt-Hann windowing, radix-2 FFT log-mel front-end, and an orthonormal DCT-II spectral codec on `B_{c_i}^{d_i}` |
| `Speech` ASR/TTS shells | Nested Poincare shells with per-shell curvature `c_i` and dimension `d_i`; codec inversion recovers the time-domain frame through `log_0 -> DCT^-1 -> overlap-add` |
| `labs-Voice-Agent` | Causal streaming VAD plus a barge-in state machine driving a full-duplex turn controller |
| `labs-Voice-Agent` tool turns | Acoustic tokens are compiled into integer expressions and validated/executed through `wubu_os_tool_eval` (the trapped WuBuOS symbolic tool evaluator) |

## Hyperbolic acoustic geometry

Each shell `i` is a Poincare ball `B_{c_i}^{d_i}` with curvature `c_i > 0`:

- Exponential map at the origin:
  `exp_0(v) = tanh(sqrt(c) ||v||) * v / (sqrt(c) ||v||)`
- Logarithmic map at the origin:
  `log_0(x) = atanh(sqrt(c) ||x||) * x / (sqrt(c) ||x||)`
- Ball closure: `bn2 = c ||x||^2`; the contract requires `max_bn2 < 0.85`.
- Curvatures and dimensions are supplied per shell in `WuBuSpeechCfg`
  (`shell_curvature[]`, `shell_dim[]`); nothing is compiled in.

The codec normalizes each frame's DCT tangent to
`codec_target_radius * atanh(sqrt(max_bn2)) / sqrt(c)` and stores the per-frame
gain, so projection is strictly interior and inversion is lossless to floating
precision. Every nested shell is also projected and bounded on each frame.

### Smooth objective and finite-difference gradient

`wubu_speech_ball_objective()` evaluates
`J(v) = 0.5 ||exp_0(v) - y||^2`; `wubu_speech_ball_objective_grad()` returns
the analytic ambient gradient

```
grad_j = scale * (scale * v_j - y_j) + dscale/dr * (dot / r) * v_j
```

with a stable series branch near `r = 0`. `wubu_speech_fd_gradient_error()`
compares it against central differences and must stay below `1e-6`.

## Streaming front-end and codec

1. **Windowing**: periodic Hann and sqrt-Hann windows. Analysis and synthesis
   use sqrt-Hann at any integer overlap; overlap-add is normalized by `2/k`
   where `k = frame_len / hop_len`, giving perfect reconstruction.
2. **Log-mel**: radix-2 FFT power spectrum, triangular mel filterbank
   (`mel_scale`, `mel_warp`, `mel_fmin`, `mel_fmax` configurable), and
   `log(energy + log_floor)`.
3. **Spectral codec**: orthonormal DCT-II coefficients are normalized and
   projected with `exp_0` into the codec shell (default shell 0, dimension
   `frame_len`), then inverted through `log_0`, inverse DCT and overlap-add.
4. **Streaming alignment**: the stream preloads `frame_len - hop_len` zeros so
   output samples align 1:1 with input samples after the initial frame delay.
5. **Real-time factor**: feed/flush processing time is measured with
   `CLOCK_MONOTONIC`; Gate AQ requires RTF `< 0.10` on the standard build.

### Fast FFT-backed DCT (O(N log N))

The orthonormal DCT-II / DCT-III pair is computed through Makhoul's reduction to
a `2N`-point radix-2 FFT, so the hot path is `O(N log N)` time and `O(N)`
memory instead of a naive `N*N` cosine table (`32 MB` at the maximum supported
`frame_len = 2048`, with RTF growing linearly in `frame_len` to `0.083`). The
stream keeps only `frame_len`-sized cosine/sine tables and a `2N` FFT buffer;
`wubu_speech_dct_forward()` / `wubu_speech_dct_inverse()` expose the transform
for numerical parity tests. Measured on the standard build: RTF `0.0098 ->
0.0041` at `frame_len = 256` and `0.0828 -> 0.0046` at `frame_len = 2048`,
with identical reconstruction SNR.

## Causal VAD and barge-in

The VAD is strictly causal: it updates from the current frame only, with
configurable `vad_energy_floor`, `vad_threshold`, `vad_adapt_rate`,
`vad_attack_frames` and `vad_hangover_frames`.

`WuBuVoiceTurn` implements the full-duplex state machine
(`IDLE`, `LISTENING`, `USER_SPEAKING`, `AGENT_SPEAKING`, `INTERRUPTED`):

- While the agent speaks, an energy ratio above `barge_in_threshold` for
  `barge_in_confirm_frames` raises `WUBU_SPEECH_EVENT_BARGE_IN` and interrupts
  the agent.
- If barge-in energy persists past `barge_in_timeout_frames` without a
  transition (for example when barge-in is disabled), the controller reports
  `WUBU_SPEECH_ESTALL` instead of silently hanging.
- Acoustic tokens collected during a user turn are compiled by
  `wubu_voice_turn_build_expr()` and executed as a WuBuOS tool turn by
  `wubu_voice_turn_commit()` via `wubu_os_tool_eval()`.

## Configuration (all knobs overridable)

`WuBuSpeechCfg` carries every geometry, codec, VAD, barge-in and turn knob:

- Geometry: `shell_count`, `codec_shell`, `shell_curvature[]`, `shell_dim[]`,
  `max_bn2`, `codec_target_radius`, `eps`.
- Front-end: `sample_rate`, `frame_len`, `hop_len`, `mel_bins`, `mel_fmin`,
  `mel_fmax`, `mel_scale`, `mel_warp`, `log_floor`.
- Quality: `min_snr_db`, `max_rtf`.
- VAD: `vad_energy_floor`, `vad_threshold`, `vad_adapt_rate`,
  `vad_attack_frames`, `vad_hangover_frames`.
- Barge-in: `barge_in_threshold`, `barge_in_confirm_frames`,
  `barge_in_timeout_frames`, `barge_in_enabled`.
- Tokens/turns: `token_levels`, `token_count`, `token_low_energy`,
  `token_high_energy`, `max_turns`, `tool_max_depth`, `tool_max_expr_len`,
  `auto_commit`, `seed`.

## Gate AQ and planted-failing fixtures

`tests/test_nemo_speech.c` verifies:

- exp/log round-trip and interior closure `max_bn2 < 0.85`,
- central finite-difference gradient error `< 1e-6`,
- streaming codec reconstruction SNR `>= 30 dB` and RTF `< 0.10`,
- causal VAD attack/speech/hangover transitions,
- barge-in interruption and latency,
- acoustic-token to `wubuos` tool turn acceptance,
- planted failures: corrupt low-SNR codec, NaN frame, stalled barge-in.

`tests/test_nemo_speech_codec.c` (dedicated fast-DCT regression) verifies:

- FFT-backed DCT-II matches a naive `O(N^2)` reference to `< 1e-9` for
  `frame_len` in `{16, 64, 256, 1024}`,
- DCT-II -> DCT-III round-trip error `< 1e-11`,
- a `frame_len = 2048` stream stays O(N) in memory (RSS delta `< 4 MiB`; the
  old `N^2` table was `32 MiB`),
- RTF at `frame_len = 2048` stays `< 0.10` and the `rtf_2048 / rtf_256` ratio
  stays `< 4.0` (the naive `O(N^2)` DCT scaled `~8.4x`),
- 8-bit lossy codec SNR stays in `[30, 80)` dB at both `frame_len` sizes.

Gate `AQ` in [`scripts/wubu_regression_eval.sh`](../scripts/wubu_regression_eval.sh)
exposes `gate_aq_*` config keys and enforces every threshold above.

Run locally:

```bash
make test_nemo_speech && ./test_nemo_speech
make test_nemo_speech_codec && ./test_nemo_speech_codec
make test_nemo_speech_san && ./test_nemo_speech_san
STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh
```

## Status and caveats

- Latest measured Gate AQ headline (128 seeded synthetic frames, seed `20261227`,
  CPU only): 8-bit lossy DCT codec reconstruction SNR `44.96 dB` (`256 kbps`),
  finite-difference gradient error `2.36e-9`, interior closure
  `max_bn2 = 0.7993 < 0.85`, real-time factor `0.0041`, barge-in latency `2`
  frames, and `1/1` acoustic-token `wubuos` tool turns accepted.
- The FFT-backed DCT keeps the real-time factor bounded as `frame_len` grows
  (`rtf 0.0041 -> 0.0046` from `frame_len 256` to `2048`) and drops the
  per-stream cosine table from `32 MiB` to `O(N)` memory.
- The signals are seeded synthetic frames, not recorded speech corpora, so the
  SNR and RTF numbers characterize the codec/streaming implementation rather
  than speech quality.
- The module is wired into `wubu_fast`/`wubuos_fast` via `--nemo-speech` and
  into `wubuos` via `--voice-turn`, but voice turns are not yet wired into the
  live chat loop.
- The Phase 9 red-team findings on Gate AQ (identity-SNR codec, unwired module)
  were closed in Phase 10 L4; the transformation-level and synthetic-fixture
  caveats above remain.
