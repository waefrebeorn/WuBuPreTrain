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
4. `WuBuSpeechEmotionModel` predicts an emotion class from the mean log-mel
   features, and `wubu_speech_duplex_session_condition_voice()` maps the class
   direction into the codec Poincare shell for TTS conditioning.

## Public-data emotion experiment

Data: public RAVDESS speech-only WAVs from Zenodo record 1188976
(`Audio_Speech_Actors_01-24.zip`, 16-bit PCM, 48 kHz, all 24 actors, 1,440
clips). The split is actor-disjoint: actors 01-04 train (240 clips), actors
05-24 test (1,200 clips). Features are the mean log-mel spectrum from
`WuBuSpeechStream` over each clip (`feature_dim=80`, 8 emotion classes, no
transcript text). Training is 400 epochs of SGD on the linear softmax head
(`learning_rate=0.05`, `l2=1e-4`).

Run with the archive present:

```sh
WUBU_RAVDESS_DIR=/tmp/ravdess ./test_speech_duplex
```

Measured (actor-disjoint 01-04 train / 05-24 test, 240 train / 1,200 test):

| Metric | Before (no speech duplex head) | After (linear mel head) |
|---|---:|---:|
| 8-class emotion accuracy | 0.125 (chance) | **0.2975** |
| 8-class macro-F1 | 0.125 (chance) | **0.2853** |
| 8-class UAR | 0.125 (chance) | **0.2906** |
| Majority-class baseline | 0.1333 | 0.1333 |
| Train accuracy | n/a | 1.0000 (overfit caveat) |

This is a weak, honest positive: above chance (~2.4x) and above the majority
baseline, but far below the 0.70 / 0.55 target. It is one linear head on
mean/std log-mel over only 4 train actors, so the 1.000 train accuracy shows
it memorized speaker identity; a larger speaker-disjoint train corpus and a
nonlinear/transformer head are required before claiming a usable emotion
classifier.

### Efficiency at the measured operating point

Efficiency is reported next to accuracy because a quality claim alone is not a
Pareto win:

- Emotion head parameters at the measured RAVDESS operating point:
  `8 * 80` weights + `8` biases + `8 * 80` orthonormal directions + `80`
  identity = 1,368 doubles ({10.9 KB}); the default config (feature_dim 67)
  is 1,123 doubles (9.0 KB).
- Full duplex session resident arrays (two `WuBuSpeechStream` instances at
  `frame_len=256`, 40 mel bins, plus timeline/feature buffers): peak RSS of
  the complete `test_speech_duplex` binary is 11.2 MB including all linked
  modules; the module object is 22.4 KB on disk.
- Per-hop latency measured by the test: `0.0295 ms` of stream codec CPU for a
  20 ms hop producing 8 acoustic tokens, i.e. `~3.7 us/token` (CPU-only, no
  GPU energy counter was available; the CPU-time proxy is the energy figure).

## Targets and honest status

| Target | Threshold | Current |
|---|---:|---|
| LibriSpeech test-clean WER | <= 0.20 | UNMEASURED (no trained ASR decoder yet) |
| LibriSpeech test-clean CER | <= 0.10 | UNMEASURED (no trained ASR decoder yet) |
| Duplex turn-taking 4-class macro-F1 (natural overlapping dialogues) | >= 0.65 | UNMEASURED (causal heuristic only; no dialogue corpus yet) |
| Interruption response latency | <= 300 ms | 20 ms hop wired in the timeline; natural-dialogue response rate UNMEASURED |
| Interruption response rate | >= 95% | UNMEASURED (heuristic barge-in is wired; needs duplicated-speech corpus) |
| RAVDESS/CREMA-D emotion accuracy / UAR | >= 0.70 / >= 0.55 | **0.2975 / 0.2906** (actor-disjoint RAVDESS, n=1,200; above chance, target FAIL) |
| TTS intelligibility (WuBu ASR WER round-trip) | <= 0.20 | UNMEASURED (no trained TTS decoder; self-ASR alone would be circular) |
| Shared-manifold cross-modal retrieval | above chance-corrected threshold | UNMEASURED (speech + RGB token path not trained) |

## Wired verification

```sh
make -j2 wubu-fast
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
