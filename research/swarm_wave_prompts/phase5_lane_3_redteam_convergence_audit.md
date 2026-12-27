# Phase 5 Lane 3: Adversarial Red-Team Audit of Phase 3 & Phase 4 Modules ("Loud Is Not Music")
Owned files (disjoint): `scripts/wubu_devils_advocate.py`, `research/devils_advocacy_docket.json`, `docs/DEVILS_ADVOCACY_REPORT.md`, `tests/test_redteam_phase34.py` (new).
Goal:
1. Run an independent adversarial Critic -> Defender -> Judge audit across every module merged in Phases 3 and 4 (`wubu_wizard_train`, `wubuos` syscall kernel, MTP+MLA speculative decode, live D10-D12 sniff gates, ELR/TTC/curriculum/Riemannian CLI flags, KVFS pager, hive mesh, Plato absorb).
2. Hunt specifically for: tautological or no-op assertions, dead CLI flags parsed but ignored, fake/mocked numbers where live `wubu_fast` checkpoint output is required, hardcoded manifold constants, or version numerals baked into timeless identifiers.
3. Add `tests/test_redteam_phase34.py` with planted-fault negative tests (proving each audit check actually fails when given a stubbed flag, dead assertion, or mock score) and wire it into `scripts/wubu_devils_advocate.py`.
4. Regenerate `research/devils_advocacy_docket.json` and `docs/DEVILS_ADVOCACY_REPORT.md` cleanly so both files are 100% in sync (every charge accounted for, no missing D16/D18 rows, live measured numbers recorded, honest status for any newly discovered weakness).
Strict numeric failing gates (fail loudly, never warn):
- `docs/DEVILS_ADVOCACY_REPORT.md` charge count must equal `research/devils_advocacy_docket.json` charge count exactly.
- `tests/test_redteam_phase34.py` must pass 100% including all planted-fault detection tests.
- Zero `CONFIRMED_WEAKNESS` charges left unfixed or hidden.
Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test`, `make -j4 san`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS; commit cleanly on branch (keep untracked test binaries out of git).
