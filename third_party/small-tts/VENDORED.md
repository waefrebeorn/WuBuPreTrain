# Vendored reference: rockyfellr/small-tts

`UPSTREAM_SHA=188e97d9be9b269a5145a2b9e09d9b630873cf77`

This tree is **documentation, not an execution path**. WuBu never runs this Python
in the training/inference loop. It exists so the micro card in `micros/small-tts.md`
can quote architecture, weight shapes and DSP constants from the exact upstream
commit. The graft is C11 in `src/`, gated by `make test_micro_small_tts`.
Upstream LICENSE (`HTS-COPYING.txt`) is intact; voice terms CC BY 3.0 per upstream README.
