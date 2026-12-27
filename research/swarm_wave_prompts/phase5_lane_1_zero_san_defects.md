# Phase 5 Lane 1: Fix test_byte_patch_san Heap-Buffer-Overflow & Zero-Defect ASan/UBSan
Owned files (disjoint): `src/wubu_model.c` (byte-patch / BLT buffer sizing and bounds only), `tests/test_byte_patch.c`, `Makefile` (`WUBU_SAN_KNOWN_DEFECTS` removal).
Goal:
1. Reproduce and diagnose the pre-existing `test_byte_patch_san` ASan heap-buffer-overflow (previously observed near `src/wubu_model.c:5658`) without disabling sanitizer checks or weakening test coverage.
2. Fix the root-cause buffer sizing/bounds bug in `src/wubu_model.c` (and any matching invariant in `tests/test_byte_patch.c`) cleanly, preserving timeless naming and zero hardcoded manifold constants.
3. Add a targeted regression subtest in `tests/test_byte_patch.c` covering odd/boundary patch lengths, unaligned byte chunks, and zero/max-length edge cases under ASan + UBSan.
4. Empty `WUBU_SAN_KNOWN_DEFECTS` in `Makefile` so `make -j4 san` enforces 100% pass across all sanitizer suites with zero whitelisted defects.
Strict numeric failing gates (fail loudly, never warn):
- `make -j4 san` must pass 100% of suites with `WUBU_SAN_KNOWN_DEFECTS` empty (0 allowed failures, 0 ASan/UBSan diagnostics).
- `test_byte_patch` and `test_byte_patch_san` must pass 100% of assertions on 3 consecutive runs under load.
- Zero regression in `wubu_fast` Gate O BPC or throughput.
Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test`, `make -j4 san` (100% pass, 0 whitelisted defects), and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS; commit cleanly on branch (keep untracked test binaries out of git).
