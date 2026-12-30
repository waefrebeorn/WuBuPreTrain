# Phase 10 Lane 5: Unified `~ WuBu ~` Multi-Size Base Model Family (Physics-Scaled Across All Sizes)

Goal: Make `~ WuBu ~` a first-class, standalone base-model family (like Qwen or Gemini) that scales seamlessly across every size tier (edge/CPU-nano → small → medium → 4B-class → frontier) from ONE unified pure-C11 non-Euclidean architecture using bidirectional physics-bounded live atomic growth & shrinking (ball nesting, tangent widening, expert addition, loop spin, and Fisher/SVD spectral folding) — never locked to hardcoded static sizes or versioned filenames.

Deliverables:
1. Unified `~ WuBu ~` model-family scaling driver & manifest generator (`scripts/wubu_family_scale.py` + `wubu_fast` integration) that can grow or shrink any `.wubu` base checkpoint along the Riemannian curvature/effective-rank trajectory to target compute/memory budgets (e.g., edge CPU, single-GPU, multi-GPU frontier), emitting a self-describing `.wubu` checkpoint + SHA-256 provenance manifest + exact param/FLOP/VRAM/BPC/parity table.
2. Verified grow-and-shrink round-trip test proving function-preserving capacity expansion and spectral-folding compression without NaN/ball escape (`max_bn2 < 0.85`).
3. `docs/WUBU_MODEL_FAMILY.md` + `README.md` update presenting `~ WuBu ~` as the base-model family with reproduced CPU numbers and honest caveats.

FAST FEATURE VERIFICATION:
- `make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `./scripts/check_all_headers.sh --json`, and your new family scaling tests + ASan/UBSan on modified C code.
- Commit cleanly on your feature branch. Do NOT push; do NOT touch `main`; do NOT write directly to the `-o` output path.
