# micro: tiny-eco — 9.9M-parameter one-thread English ASR

State: FILED -> PLANNED (graft not started).

## Source

- Post: https://x.com/n4ze3m/status/2137911039807123752
- Repo: https://github.com/n4ze3m/tiny-eco
- Vendored reference: `third_party/tiny-eco/`, `UPSTREAM_SHA=9d499f0dcae6baa8b4cc1daad56de899dbe7735f`
- License: Apache-2.0 code and weights; `LICENSE` intact.
- Weights: https://huggingface.co/n4ze3m/tiny-eco (reference only; not vendored here).

## Author’s claims (quote)

> i trained tiny-eco, a 9.9M parameter speech model that runs in the browser on one CPU thread.
> with a small label-context head, word list and context table, it averaged 11.4% WER across 7 open ASR sets used during development, vs 13.6% for the encoder alone.

README: 9,947,502 parameters, 31.7 MB with everything; one CPU thread through ONNX Runtime; live captions update every 400 ms, word final 1.2 s after spoken; 11.37% WER on seven public test sets.

## Measured micro architecture (read from vendored tree @ upstream sha)

- Input: English only, 16 kHz mono WAV; features per spec/READER.md: 512-point radix-2 FFT, bins 0..256 power float32, 80 HTK mel triangles 0–8000 Hz, log floor 1e-10.
- Encoder: 16-layer Conformer with CTC layer scores 256 word pieces per 40 ms; piece 0 no sound. Model files: fp16 encoder 20.1 MB default, int8 14.6 MB, head.bin 0.56 MB, words.tsv.gz 0.98 MB, context.bin 10 MB, model.json.
- Label-context head (`src/tiny_eco/head.py`): D=160 encoder rows, V=256 pieces; k=2 last pieces, p=128 embeddings, j=192 hidden, groups=32; 139,392 parameters. `flag` Embedding(2,192) zero-init, `emb` Embedding(V,128), `ctx` Conv1d(128,128,k=2,groups=32), `enc` Linear(160,192), `dec` Linear(128,192), `out` Linear(192,V) zero-init; residual `out(tanh(h)) + F.linear(x, cw, cb)`; CTC rules preserved.
- Head tensors per spec: `enc` 192×160+bias, `out` 256×192+bias halved on load, `flag` 2×192, `emb` 256×128, `ctx` grouped, `dec` 192×128+bias; frame view, context vector last two pieces, scores `tanh(e+d+flag)+out`; blank penalty subtracts from z[0].
- Reader: prefix search per frame; pieces looked at 0, top twelve logits, then candidate last pieces; rank without table by total share keep 3; with table `ln(total share)+rank`, keep `context.width`, prune; word list and word-context table are stored data, not learned weights; final cost `ln(total share)+unit·units+word_cost·words+penalty·unlisted`.
- Training stages: encoder, label-context head, local attention; word-context table built by `context/build_table.py`.

## Graft plan (PLANNED)

1. Reuse `wubu_nemo_speech` acoustic front-end FFT/mel stream for 16 kHz mono input; do not grow a second FFT/mel owner.
2. Port encoder weights as static/seed tables under the packed-table owner’s proven closure; Conformer+CTC scores per 40 ms frame.
3. Port label-context head as fixed C11 matvecs with exact tanh/residual order and halved `out` load; gate against spec vectors and a reference WAV transcript.
4. Port reader prefix search, word list and context table as stored data tables; keep rank/prune rules exact.
5. `make test_micro_tiny_eco` must fail on pristine main and pass only on the grafted module; ASR WER gate versus upstream README numbers on held-out audio through the all-modality audio contract.
