# Vendored reference: n4ze3m/tiny-eco

`UPSTREAM_SHA=9d499f0dcae6baa8b4cc1daad56de899dbe7735f`

This tree is **documentation, not an execution path**. WuBu never runs this
Node/ONNX/PyTorch stack in the training or inference loop. It exists so the micro
card in `micros/tiny-eco.md` can quote architecture, tensor shapes, reader rules and
data tables from the exact upstream commit. The graft is C11 in `src/`, gated by
`make test_micro_tiny_eco`. Upstream `LICENSE` (Apache-2.0 code and weights) is intact.
