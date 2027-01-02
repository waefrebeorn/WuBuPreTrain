# Perceptual audio bands + Kodak phase-exact layout (G6)

Status: WIRED, default ON in the live WuBuZephyr audio<->image bridge
(`--audio-bands`, `--kodak-layout`; controls `--no-audio-bands`,
`--no-kodak-layout`).

## What landed

- `src/wubu_bands.c` / `include/wubu_bands.h`: 5-band perceptual split
  (Bass <300 Hz, Mids <4 kHz, Presence <10 kHz, Treble <16 kHz, Harmonics),
  per-band RMS energy over STFT magnitudes, unit-max band normalization.
- `src/wubu_kodak.c` / `include/wubu_kodak.h`: phase-exact Kodak layout
  `R = sqrt(log1p(mag)) / mag_scale`, `G = (phase+pi)/(2pi)`,
  `B = mag/(1+mag)` with direct 1:1 frame x bin placement when the STFT grid
  fits the active canvas (reference nearest-resample otherwise).
- Live bridge: `WuBuZephyrCfg.kodak_layout` / `.audio_bands` (both default
  ON), header flag bits `WUBU_ZEPHYR_FLAG_KODAK_LAYOUT` (0x10) and
  `WUBU_ZEPHYR_FLAG_AUDIO_BANDS` (0x20), the magnitude scale stored as an f32
  in the protected right peak bar, and the 5-band energy vector emitted as
  5 auxiliary audio tokens after the patch tokens
  (`WuBuOmniBridgeReport.audio_band_energy[_norm]`, `.n_band_tokens`).
- The Kodak layout is used only when `frames <= zone_h && bins <= spec_w`;
  larger grids fall back to the packed bitstream layout (the header flag
  records the layout actually used) because nearest-resampling rows destroys
  phase coherence.
- CLI: `--audio-bands` / `--no-audio-bands`, `--kodak-layout` /
  `--no-kodak-layout` (parsed in `src/wubu_main.c`, passed through
  `run_omni_bridge` into `WuBuOmniBridgeCfg` and `WuBuZephyrCfg`).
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

Real held-out audio clips (each clipped to one tile, same control):

| clip | bitstream SNR / corr | Kodak SNR / corr |
|---|---|---|
| `wubu_click.wav` (22.05 kHz, n=701) | 47.65 / 0.999905 | 44.06 / 0.999855 |
| `wubu_startup.wav` (22.05 kHz, n=30464) | 43.50 / 0.999978 | 42.76 / 0.999977 |
| `mini_audio.wav` (48 kHz, n=30464) | 45.41 / 0.999986 | 41.45 / 0.999965 |

Honest read: the Kodak layout **does not** gain +1 dB SNR (it loses
0.7-4.0 dB because phase/magnitude are 8-bit quantized instead of the
adaptive bitstream), but it clears the alternative correlation clause
(`corr >= 0.99` on every clip, 0.99986 or better). The 5-band energy vector
is populated live (e.g. `mini_audio` norm
`[0.689 1.000 0.012 0.006 0.005]`).

Downstream audio-token prediction BPC (matched tokens/params/seeds, per-domain
`data/wubu_val.txt` and FineWeb) is **UNMEASURED** on this CPU box: the GPU
A/B is queued under `docs/NOW.md` `## needs-gpu`.

## Gate

`tests/test_audio_bands_kodak.c` (gate AK, `make test_audio_bands_kodak`,
registered in `scripts/wubu_regression_eval.sh` and the manifest in
`scripts/check_all_headers.sh`):

- 5-band edges, RMS energies and unit-max normalization,
- Kodak pack/unpack magnitude and phase accuracy,
- deterministic held-out probe: control vs Kodak SNR/correlation,
  `corr_kodak >= 0.99` and `SNR_kodak >= SNR_control + 1 dB or corr >= 0.99`,
- live `wubu_omni_wav_to_tokens` emits exactly 5 auxiliary band tokens with
  the Kodak report correlation, and the control arm emits none.
