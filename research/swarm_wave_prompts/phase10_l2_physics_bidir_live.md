# Phase 10 Lane 2: Live Bidirectional Physics-Bounded Growth & Shrinking in `wubu_fast`

Goal: Wire bidirectional live atomic growth (ball nesting, tangent widening, expert addition, loop spin) AND live atomic shrinking (Fisher/SVD spectral folding, geodesic ball-shell fusion, loop relaxation) directly into the live `wubu_fast` training loop, triggered by curvature pressure, effective-rank/null-space saturation, and loss-curvature stall.
Deliverables:
- Live `--physics-scale auto|grow|shrink` CLI mode in `wubu_fast` with real function-preserving parity (`max_logit_delta < 1e-4`), real BPC continuity across grow+shrink round-trips, and JSON telemetry (params, FLOPs, peak RSS, `max_bn2`).
- Document in `docs/PHYSICS_BIDIR_LIVE.md` with exact measured CPU runs.
- FAST FEATURE VERIFICATION: `make -j4 all && make -j4 fast`, `./scripts/check_all_headers.sh --json`, and your new test + ASan/UBSan suite.
- Commit cleanly on your feature branch. Do NOT push; do NOT touch `main`; do NOT write directly to the `-o` output path.
