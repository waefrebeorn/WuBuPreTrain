# micro: small-tts — 26 KiB offline English TTS

State: FILED -> PLANNED (graft not started).

## Source

- Post: https://x.com/rockyfellr/status/2137812655348035979
- Repo: https://github.com/rockyfellr/small-tts
- Vendored reference: `third_party/small-tts/`, `UPSTREAM_SHA=188e97d9be9b269a5145a2b9e09d9b630873cf77`
- Voice origin: Vox Lilt, adapted from HTS Working Group CMU ARCTIC SLT 1.05, CC BY 3.0; `HTS-COPYING.txt` intact.

## Author’s claims (quote)

> I made a 26 KB neural text-to-speech engine in pure Python. The weights are included!
> The entire program is smaller than one second of the audio it generates.
> Zero imports and dependencies.

README: English TTS in one Python file, about 26 KiB including the voice, offline, imports nothing.
`tts.speak("Hello.")` returns raw 16 kHz mono PCM, signed 16-bit little-endian.
Dictionary and spelling rules turn words into sounds; one network decides duration/pitch;
second predicts spectrum every 5 ms; pulse train and filtered noise supply voice.
Two networks have 15,178 weights between them; long string in tts.py holds all of them.
It sounds synthetic; names gamble; digits read one at a time.

## Measured micro architecture (read from vendored tts.py @ upstream sha)

- Phonemizer: `P/V` phone alphabet, exception dictionary `words`, context rules `rules`, `read()`, `phones()`, `phrases()`; one char per phone, space silence.
- Weight carrier: `unpack(data,freq)` base-92 adaptive LUT stream; state machine `state*92 + c-33-(c>34)-(c>92)`, block/offset divmod 4096; returns shapes `((210,44),(40,44),(41,40),(141,18))` assigned `A,U,O,H`.
- Duration/pitch network `plan(ws,punc)`: phone context feature g, per-phone H slices, tanh hidden, `logdur,a,u` linear heads, frame count clamp 7..47, vowel +4, /t/ shrink .77, pitch interpolation per frame, 13-tap smooth x3, beat Gaussian bumps `(0.18+0.41*y)*e^-((k-j)/25)^2`.
- Spectrum network `predict(l,c,r,b,e,s,d,t)`: A slices rows, time polynomial terms `y*t+w*t*t+u*(1-t)^2/4+v*(1+t)^2/4`, consonant/vowel bias `.65*(b*a+e*f+s*g)`, two tanh layers, O linear head; 40 log bands.
- DSP `spectrum()`: per-phone EQ/gain/release tables, voicing v, gain classes, formant bumps; `phrase/frames/fft/bands/filter_frame/speak`; 16 kHz, 5 ms frames, 256-point FFT band edges `16000*j/256`, WAV u32 16000/32000.
- Math primitives: `dot`, manual `tanh(x)=2/(1+e^-2x)-1`, no numpy/torch.

## Graft plan (PLANNED)

1. Port phonemizer dictionary+rules to a compile-time static table; keep seed bytes under the packed-table owner’s proven closure.
2. Port `A/U/O/H` weights as seed-expansion or static tables; reuse `wubu_ball_linsep` packed-hyperplane seed trick rather than a second expander.
3. Port duration/pitch and spectrum nets as fixed C11 matvecs with the same tanh/scale order; gate against upstream `test_tts.py` vectors and sample.wav PCM.
4. Port pulse-train/filtered-noise source and WAV writer through the audio codec contract; SNR gate before pretrain claims.
5. `make test_micro_small_tts` must fail on pristine main and pass only on the grafted module.
