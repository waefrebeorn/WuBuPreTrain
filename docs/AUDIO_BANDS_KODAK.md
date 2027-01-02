# Perceptual audio bands + Kodak phase-exact layout (G6)

Status: WIRED, default ON in the live WuBuZephyr audio<->image bridge
(`--audio-bands`, `--kodak-layout`; controls `--no-audio-bands`,
`--no-kodak-layout`).

## What landed

- `src/wubu_bands.c` / `include/wubu_bands.h`: 5-band perceptual split
  (default Bass <300 Hz, Mids <4 kHz, Presence <10 kHz, Treble <16 kHz,
  Harmonics to Nyquist), per-band RMS energy over STFT magnitudes, unit-max
  band normalization. The edges are configurable via
  `WuBuZephyrCfg.band_hi_hz` / `--band-edges b0,b1,b2,b3,b4` (Hz, 0 =
  Nyquist); `wubu_band_split` only applies the documented defaults.
- `src/wubu_kodak.c` / `include/wubu_kodak.h`: phase-exact Kodak layout
  `R = sqrt(log1p(mag)) / mag_scale`, `G = (phase+pi)/(2pi)`,
  `B = mag/(1+mag)` with exact 1:1 frame x bin placement only (a grid that
  does not fit the canvas is rejected instead of resampled). The decoder
  recovers magnitude from R and uses B to refine magnitudes where R
  saturates at the top of its log range.
- Live bridge: `WuBuZephyrCfg.kodak_layout` / `.audio_bands` (both default
  ON), header flag bits `WUBU_ZEPHYR_FLAG_KODAK_LAYOUT` (0x10) and
  `WUBU_ZEPHYR_FLAG_AUDIO_BANDS` (0x20), the magnitude scale stored as an f32
  in the protected right peak bar, and the 5-band energy vector emitted as
  5 auxiliary audio tokens after the patch tokens
  (`WuBuOmniBridgeReport.audio_band_energy[_norm]`, `.n_band_tokens`). Both
  header flags are read back: the bridge consumes `AUDIO_BANDS` to gate band
  tokens and fails closed on flag/config mismatch
  (`wubu_zephyr_tile_audio_bands` / `wubu_zephyr_tile_kodak_layout`).
- Kodak integrity: the Kodak carrier has no adaptive bitfield header, so a
  payload checksum (FNV-1a over the active canvas plus the scale slot) is
  stored in the protected peak bar and verified on decode. A corrupted
  payload, scale, checksum or missing header fails closed (decode returns -1)
  instead of producing silent garbage.
- The Kodak layout is used only when `frames <= zone_h && bins <= spec_w`;
  larger grids fall back to the packed bitstream layout (the header flag
  records the layout actually used) because nearest-resampling rows destroys
  phase coherence.
- CLI: `--audio-bands` / `--no-audio-bands`, `--kodak-layout` /
  `--no-kodak-layout`, `--band-edges b0,b1,b2,b3,b4` (parsed in
  `src/wubu_main.c`, passed through `run_omni_bridge` into
  `WuBuOmniBridgeCfg` and `WuBuZephyrCfg`).
- CUDA: the audio front-end is host-side C11 that produces the same modality
  tokens for the CPU and CUDA model paths; there is no device kernel to
  mirror (the Zephyr codec has no CUDA implementation, unchanged by this
  work).

## Measured reconstruction (matched control = packed bitstream layout)

Default 256x256 tile, 16 kHz codec, deterministic held-out probe
(180 Hz bass + chirp to 3.2 kHz + formant harmonics + gated noise, 1 s):

| layout | SNR (dB) | correlation |
|---|---|---|
| bitstream control | 45.44 | 0.999986 |
| Kodak layout | 41.46 | 0.999964 |

Real held-out audio is exercised only by the optional, ungated
`WUBU_AUDIO_PROBE_WAV` probe in `tests/test_audio_bands_kodak.c`; gate AK
does not reproduce any real-clip numbers, so none are claimed here.

Honest read: the Kodak layout **does not** beat the matched control — it
loses 3.98 dB SNR and 0.000021 correlation on the gated deterministic probe
(because phase/magnitude are 8-bit quantized instead of the adaptive
bitstream). The paired win predicate `wubu_audio_layout_win` requires the
candidate to beat the control (SNR >= control + 1 dB, or correlation >=
control + 1e-4), so the measured arm is honestly reported as a non-win. The
5-band energy vector is populated live (e.g. the gated probe emits 5
auxiliary band tokens and a unit-max normalized vector).

Downstream audio-token prediction BPC (matched tokens/params/seeds, per-domain
`data/wubu_val.txt` and FineWeb) is **UNMEASURED** on this CPU box: the GPU
A/B is queued under `docs/NOW.md` `## needs-gpu`.

## Gate

`tests/test_audio_bands_kodak.c` (gate AK, `make test_audio_bands_kodak`,
registered in `scripts/wubu_regression_eval.sh` and the manifest in
`scripts/check_all_headers.sh`):

- 5-band edges, RMS energies and unit-max normalization, plus a cfg/CLI
  band-edge override (`--band-edges` / `WuBuZephyrCfg.band_hi_hz`),
- Kodak pack/unpack magnitude and phase accuracy, rejection of an oversized
  grid (no silent resampling), and the shipped uint8 quantization round trip,
- B-channel magnitude refinement where R saturates,
- deterministic held-out probe: control vs Kodak SNR/correlation reported
  honestly with the paired win predicate (`wubu_audio_layout_win`),
- Kodak integrity: flipped payload byte, corrupted scale, corrupted checksum
  and missing header all fail closed,
- encoded header flag bits (`KODAK_LAYOUT`, `AUDIO_BANDS`) are read back and
  the cleared `AUDIO_BANDS` bit is observed,
- live `wubu_omni_wav_to_tokens` emits exactly 5 auxiliary band tokens with
  the Kodak report correlation, and the control arm emits none.
