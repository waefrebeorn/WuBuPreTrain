# Speech Duplex Slice (G6)

Status: minimal end-to-end C11 slice, not a trained ASR/TTS system. The
published [Qwen-Audio-4-Live design](https://help.aliyun.com/en/model-studio/qwen-audio-4-live)
was used only as a public design reference: it is API-only, so no weights,
requests, or teacher outputs were used. The slice is reimplemented from first
principles on WuBu's shared Poincare manifold.

Owned module: [`include/wubu_speech_duplex.h`](../include/wubu_speech_duplex.h),
[`src/wubu_speech_duplex.c`](../src/wubu_speech_duplex.c),
[`tests/test_speech_duplex.c`](../tests/test_speech_duplex.c).

## Published mechanisms and WuBu mapping

| Published Qwen-Audio-4 mechanism | WuBu reuse and implementation |
|---|---|
| Native full-duplex: one timeline, simultaneous listen and speak, semantic turn-taking (hesitation, backchannel, added input, interruption), barge-in both ways | `WuBuSpeechTimeline` records interleaved `(channel, hop_index, timestamp_ms)` entries with acoustic tokens, overlap duration/events and barge-in counting. `wubu_speech_duplex_session_push_hop()` feeds listen/speak PCM hops through two `WuBuSpeechStream` codecs (the same hyperbolic acoustic front-end as Gate AQ), classifies the four turn classes from causal energy/overlap/pause features, and uses the existing `WuBuVoiceTurn` state machine semantics. Standby is a VAD-gated hop loop that skips model steps. |
| Foreground speech model + async background reasoner with separate tool registries; amend/cancel mid-task; progress streams back | Foreground path = the duplex timeline plus `wubu_fast`; multi-step turns dispatch through the existing `wubuos` agent/tool-eval path (`WuBuOSConfig`, `wubu_os_tool_eval`, `wubu_voice_turn_commit`). Cancel/amend are represented by control entries on the speak channel. Full async task wiring is not yet exercised by the speech session tests and is marked UNMEASURED. |
| ASR fused with visual context (no caption-then-transcribe cascade), text cleanup, streaming diarization | Planned through the existing tokens-as-RGB adapter (`wubu_omni`, `--omni-encode-rgb`, `wubu_vision`) and the shared `WuBuOmniToken` stream: screen/slide RGB patches and audio tokens share one ball, and audio spans stay time-causal. Diarization is planned as online Poincare-centroid speaker IDs using `wubu_speech_geodesic_distance`. These paths are UNMEASURED here. |
| TTS with voice identity disentangled from emotion/prosody | `WuBuSpeechEmotionModel` learns a linear softmax head, orthonormalizes its class rows into a tangent direction set, and optionally removes the learned identity vector (Gram-Schmidt). Recognition is the same softmax projection; generation conditioning is `exp_0(condition_scale * direction)` into the codec shell via `wubu_speech_exp0`. One learned space serves emotion-in and emotion-out; voice identity stays orthogonal to the direction set. |

## Smallest end-to-end slice

`WuBuSpeechDuplexSession` wires PCM input to a single timeline:

1. A hop of PCM enters a `WuBuSpeechStream`; log-mel features, VAD and
   acoustic tokens come from the existing Gate AQ hyperbolic codec.
2. A listen entry and an optional speak entry are recorded on one 20 ms
   timeline with acoustic tokens, overlap and barge-in flags.
3. The causal turn heuristic labels each listen hop as hesitation, backchannel,
   added input or interruption. All thresholds (`turn_energy_threshold`,
   `pause_ms`, `backchannel_max_ms`) are in `WuBuSpeechDuplexCfg`.
4. `wubu_speech_duplex_session_features()` exports the documented feature
   vector: normalized `histogram_bins`-wide acoustic-token histogram plus
   energy, speech and energy-delta summaries (rest zero-padded).
   `WuBuSpeechEmotionModel` trains a linear softmax head on those features via
   `wubu_speech_duplex_session_train_emotion()` before pushing hops, and
   `wubu_speech_duplex_session_condition_voice()` maps the class direction
   into the codec Poincare shell for TTS conditioning.

## Public-data emotion experiment

Data: public RAVDESS speech-only WAVs from Zenodo record 1188976
(`Audio_Speech_Actors_01-24.zip`, 16-bit PCM, 48 kHz, all 24 actors, 1,440
clips). The split is actor-disjoint: actors 01-04 train (240 clips), actors
05-24 test (1,200 clips). The feature path is the shipped
`WuBuSpeechDuplexSession` + `wubu_speech_duplex_session_features()` with
default `feature_dim=67` (64-bin acoustic token histogram + energy/speech/
delta), 8 emotion classes, and no transcript text. Training is 400 epochs of
SGD on the linear softmax head (`learning_rate=0.05`, `l2=1e-4`).

Run with the archive present:

```sh
WUBU_RAVDESS_DIR=/tmp/ravdess ./test_speech_duplex
```

Measured (actor-disjoint 01-04 train / 05-24 test, 240 train / 1,200 test,
shipped 67-dim session features):

| Metric | Before (no speech duplex head) | After (linear session head) |
|---|---:|---:|
| 8-class emotion accuracy (shipped path) | 0.125 (chance) | **0.1967** |
| 8-class macro-F1 (shipped path) | 0.125 (chance) | **0.1853** |
| 8-class UAR (shipped path) | 0.125 (chance) | **0.1969** |
| Majority-class baseline | 0.1333 | 0.1333 |
| Wilson 95% lower bound on accuracy | n/a | **0.1752** (> 0.125) |
| Shuffled-label control accuracy | n/a | 0.1642 |
| Train accuracy | n/a | 0.3750 |
| Historical 80-dim mean/std log-mel accuracy (retired, not shipped path) | 0.125 | 0.2975 |

The test asserts actor disjointness and requires the Wilson 95% lower bound
to clear chance, with a shuffled-label control; it no longer accepts a bare
`accuracy > 0.125`. This is a weak, honest positive: above chance (Wilson
95% lower bound > 0.125) but far below the 0.70 / 0.55 target and only
modestly above the 0.1333 majority. It is one linear head on token-histogram
and per-hop summary features over 4 train actors; a larger speaker-disjoint
corpus and a nonlinear/transformer head are required before claiming a
usable emotion classifier. Earlier figures (0.2485 on actors 01-07 and 0.2975
on the full archive) came from a harness-local 80-dim mean/std spectral
extractor and are retired because they did not measure the shipped path.

### Efficiency at the measured operating point

Efficiency is reported next to accuracy because a quality claim alone is not a
Pareto win:

- Emotion head at the default measured operating point (`feature_dim=67`,
  8 classes): 544 learned parameters (`8 * 67` weights + `8` biases), plus
  `8 * 67` orthonormal direction doubles and a 67-double identity vector
  (1,147 doubles, ~9.0 KB total including scratch directions).
- Full duplex session resident arrays (two `WuBuSpeechStream` instances at
  `frame_len=256`, 40 mel bins, plus timeline/feature buffers): peak RSS of
  the `wubu_fast --speech-duplex` binary is 11.2 MB including all linked
  modules; the module object is 30.3 KB on disk.
- Per-hop latency measured by the test: `0.0292 ms` of stream codec CPU for a
  20 ms hop producing 8 acoustic tokens, i.e. `~3.7 us/token` (CPU-only, no
  GPU energy counter was available; the CPU-time proxy is the energy figure).
- Live CLI smoke (`./wubu_fast --speech-duplex --speech-seed 1`): 20 timeline
  entries, 4 barge-in events, 32 ms overlap, 1.000 train accuracy, 2,560
  head steps, conditioned `bn2=0.1131`, 0.009 s wall time and 11.2 MB peak RSS.

## Targets and honest status

| Target | Threshold | Current |
|---|---:|---|
| LibriSpeech test-clean WER | <= 0.20 | UNMEASURED (no trained ASR decoder yet) |
| LibriSpeech test-clean CER | <= 0.10 | UNMEASURED (no trained ASR decoder yet) |
| Duplex turn-taking 4-class macro-F1 (natural overlapping dialogues) | >= 0.65 | UNMEASURED (causal heuristic only; no dialogue corpus yet) |
| Interruption response latency | <= 300 ms | 20 ms hop wired in the timeline; natural-dialogue response rate UNMEASURED |
| Interruption response rate | >= 95% | UNMEASURED (heuristic barge-in is wired; needs duplicated-speech corpus) |
| RAVDESS/CREMA-D emotion accuracy / UAR | >= 0.70 / >= 0.55 | **0.1967 / 0.1969** (actor-disjoint RAVDESS, n=1,200; Wilson 95% low 0.1752 > chance 0.125; target FAIL) |
| TTS intelligibility (WuBu ASR WER round-trip) | <= 0.20 | UNMEASURED (no trained TTS decoder; self-ASR alone would be circular) |
| Shared-manifold cross-modal retrieval | above chance-corrected threshold | UNMEASURED (speech + RGB token path not trained) |

## Wired verification

```sh
make -j2 wubu-fast
./wubu_fast --speech-duplex --speech-seed 1
./scripts/check_all_headers.sh
make -j2 test_speech_duplex
WUBU_RAVDESS_DIR=/tmp/ravdess ./test_speech_duplex
./wubu_fast --speech --speech-frames 8
```

The live `--speech` path runs the duplex session over the same synthesized
tone and reports `duplex_hops`, `duplex_overlap_ms`, barge-ins, and the
emotion/prosody state alongside the codec SNR; `ok=0` fails the command.

## Caveats

- No Qwen-Audio-4 API calls, weights, or distillation; the design is rebuilt
  from public documentation and first principles.
- The turn-taking classifier is causal and rule-based; the learned part is the
  emotion/prosody head. Treat natural-dialogue turn metrics as UNMEASURED until
  a public conversation corpus with event labels is run.
- ASR, fused visual context, streaming diarization, and TTS synthesis are
  mapped to existing WuBu modules but not yet measured end to end. Only the
  streaming duplex timeline and the learned emotion/prosody direction set are
  exercised by the new tests.
- RAVDESS numbers use the full public archive (24 actors, 1,440 clips) with an
  actor-disjoint 01-04/05-24 split; the test set (1,200 clips) is 20 speakers
  the head never saw.
- The session emotion head must be trained through
  `wubu_speech_duplex_session_train_emotion()` (`--speech-duplex` does this
  on synthetic hops) before per-hop `last_emotion_class` predictions are
  emitted; an untrained session leaves the field at 0.
- The RAVDESS split covers all 24 local actors (01-04 train, 05-24 test), not
  only actors 01-07; the test asserts the masks are disjoint.
