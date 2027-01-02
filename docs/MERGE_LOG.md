# Merge Log

- 2026-12-30 `merge/train-auto-3`: landed f5d2879 (combined train), f0065a3/0c6e5d1 (GPU resilience), 1cbf6be/a050441 (GPU auth-detect + real launch), 0281bf2 (efficiency Pareto), 83e1815 (WUBUOS core dump), e5695c2 (mother-seed geodesic grafting), 0b1d489 (task stop), 6eaad4e (register kernels), d0e58ba (model-distill concurrency); Gate V floors unchanged at 33.3333%/37.5%, colliding gates renumbered `DQ`/`DR`.

- 2026-12-30: folded into main: merge/train-auto-3, feat/phase4-l3-wizard-native-train, feat/phase5-l3-redteam-convergence-audit, merge/phase3-l6, feat/swarm-l79-wubu-nemo-opt, feat/swarm-l81-wubu-os-truncate, feat/swarm-l73-wubu-ball-ssm, feat/swarm-l82-wubu-os-trusted-clock, backup/swarm-control, feat/swarm-l70-wubu-os-resume, feat/swarm-l62-wubu-os-path-revalidate, feat/swarm-l61-main, feat/swarm-l64-wubu-os-versioned-memory, feat/swarm-l66-wubu-omni-world, feat/swarm-l63-wubu-os-unlink.

- 2026-12-30: folded into main: feat/swarm-l65-wubu-plato-absorb, feat/swarm-l67-wubu-hyper-rl, feat/swarm-l68-wubu-hive, feat/swarm-l71-wubu-wizard-trace-ingest, feat/swarm-l72-wubu-os-secret-isolation, feat/swarm-l74-wubu-os-rmdir, feat/swarm-l69-wubu-os-config-integrity, feat/swarm-l76-wubu-os-perm-monitor, feat/swarm-l75-wubu-os-audit-log, feat/swarm-l77-wubu-os-temp-create, feat/swarm-l78-wubu-live-rl, feat/swarm-l80-wubu-os-note-prov, feat/swarm-l92-pareto-harden, feat/swarm-l93-arm4-matched, feat/swarm-l98-us-free-gpu.

- 2026-12-30: folded into main: feat/swarm-l97-seed7, feat/swarm-l99-sync-cluster, feat/swarm-l106-gpu-auth-detect-fix, feat/swarm-l103-async-config, feat/swarm-l104-linsep-sphere-wire, feat/swarm-l107-sync-cluster-fix.

- 2026-12-30: folded into main: feat/swarm-l109-async-config-fix.

- 2026-12-30: folded into main: feat/swarm-l111-cuda-train, swarm-l112-us-free-gpu-fix.

- 2026-12-30: folded into main: feat/swarm-l108-seed7-fix.

- 2026-12-30: folded into main: feat/swarm-l95-niah.

- 2026-12-30: added `src/wubu_llb.c` to the Makefile source list; 4d9bc0f had not included it.
- 2026-12-30: folded into main: swarm-l114-cuda-retest-1.

- 2026-12-30: folded into main: carry/971867bd48, swarm-l115-reconcile-efe420d-0, swarm-l113-sync-cluster-wire.

- 2026-12-30: restored `tools/gpu_cluster/__init__.py` constants. Landing now also checks that key tools still load.

- 2026-12-30: 644b210 missed the constants; this commit includes them.

- 2026-12-30: folded into main: feat/swarm-l94-beat-chance.

- 2026-12-30: gate ids reassigned: EA CUDA link contract, EB NIAH retrieval training, EC US GPU provider registry, ED Arm4 matched budget. Restored DC, DD, DQ. Merges now keep every gate.

- 2026-12-30: folded into main: swarm-l114-cuda-retest-1.

- 2026-12-30: folded into main: swarm-l117-reconcile-bc6f1a7-0.

- 2026-12-30: folded into main: swarm-l118-hermes-ckpt-exchange, swarm-l120-cluster-seed-live.

- 2026-12-30: folded into main: swarm-l123-audit-AL-1798620470.

- 2026-12-30: folded into main: swarm-l122-audit-F1-1798620355.

- 2026-12-30: folded into main: swarm-l126-audit-N-1798624452.

- 2026-12-30: folded into main: swarm-l125-hive-node.

- 2026-12-30: folded into main: swarm-l127-port-db524e6f.

- 2026-12-30: folded into main: swarm-l127-port-db524e6f, swarm-l128-cluster-seed-live-fix.

- 2026-12-30: folded into main: swarm-l130-beat-chance-fix.

- 2026-12-30: folded into main: swarm-l124-universal-merge.

- 2026-12-30: folded into main: swarm-l129-universal-merge-wire.

- 2026-12-30: folded into main: swarm-l134-sync-cluster-wire-fix, swarm-l136-hermes-8218237786.

- 2026-12-30: folded into main: swarm-l136-hermes-8218237786.

- 2026-12-30: folded into main: swarm-l134-sync-cluster-wire-fix, swarm-l135-hermes-8218418268.

- 2026-12-30: folded into main: swarm-l124-universal-merge, swarm-l131-audit-F2-1798622086, swarm-l132-hive-node-fix.

- 2026-12-30: folded into main: swarm-l124-universal-merge.

- 2026-12-30: folded into main: swarm-l143-universal-merge-wire-fix.

- 2026-12-30: folded into main: swarm-l141-hermes-8218237786-fix.

- 2026-12-30: folded into main: swarm-l142-hermes-8219414900.

- 2026-12-30: folded into main: swarm-l138-cuda-real-model, swarm-l145-audit-A2-1798627613.

- 2026-12-30: folded into main: swarm-l138-cuda-real-model, cuda-scratch-fix.

- 2026-12-30: folded into main: swarm-l147-audit-N-1798630957, swarm-l137-hermes-8218218916.

- 2026-12-30: folded into main: swarm-l147-audit-N-1798630957, swarm-l137-hermes-8218218916, swarm-l144-gpu-real-launch-fix, carry/aa88e21d53, swarm-l140-universal-merge-fix.

- 2026-12-30: folded into main: swarm-l147-audit-N-1798630957, swarm-l139-cluster-live-debug.

- 2026-12-30: folded into main: swarm-l147-audit-N-1798630957.

- 2026-12-30: folded into main: swarm-l153-audit-L-retry.

- 2026-12-30: folded into main: swarm-l150-hermes-8219414900-fix.

- 2026-12-30: folded into main: cuda-real-bench.

- 2026-12-30: folded into main: swarm-l148-cuda-coverage.

- 2026-12-30: folded into main: swarm-l151-audit-AS-1798633223.

- 2026-12-30: folded into main: swarm-l156-hive-quality.

- 2026-12-30: folded into main: swarm-l154-cluster-live-debug-fix.

- 2026-12-30: folded into main: swarm-l158-audit-AC-1798630993.

- 2026-12-30: folded into main: swarm-l159-audit-S-1798628175.

- 2026-12-30: folded into main: cuda-bench-lr.

- 2026-12-30: folded into main: swarm-l161-usable-design.

- 2026-12-30: folded into main: swarm-l156-hive-quality.

- 2026-12-30: folded into main: swarm-l149-nest-bench-stage4.

- 2026-12-30: folded into main: swarm-l161-usable-design, swarm-l159-audit-S-1798628175.

- 2026-12-30: folded into main: swarm-l152-hermes-8218218916-fix.

- 2026-12-30: folded into main: swarm-l162-hive-quality-fix.

- 2026-12-30: folded into main: swarm-l163-cluster-busy-gpu.

- 2026-12-30: folded into main: swarm-l146-audit-F2-1798628129, swarm-l162-hive-quality-fix.

- 2026-12-30: folded into main: swarm-l160-audit-AF-budget.

- 2026-12-30: folded into main: swarm-l155-hive-gpu-throughput, swarm-l157-cuda-live-parity.

- 2026-12-30: folded into main: swarm-l170-usable-design-fix.

- 2026-12-30: folded into main: swarm-l168-cluster-busy-gpu-fix.

- 2026-12-30: folded into main: swarm-l165-usable-output, swarm-l162-hive-quality-fix.

- 2026-12-30: folded into main: swarm-l170-usable-design-fix.

- 2026-12-30: folded into main: swarm-l173-math-mine.

- 2026-12-30: folded into main: swarm-l165-usable-output.

- 2026-12-30: folded into main: swarm-l172-hive-gpu-throughput-fix.

- 2026-12-30: folded into main: swarm-l166-audit-N-1798657219.

- 2026-12-30: folded into main: swarm-l164-usable-context.

- 2026-12-30: folded into main: swarm-l176-math-riemannian-readout-adam.

- 2026-12-30: folded into main: swarm-l175-math-product-head-split-ab.

- 2026-12-30: folded into main: swarm-l175-math-product-head-split-ab.

- 2026-12-30: folded into main: swarm-l176-math-riemannian-readout-adam.

- 2026-12-30: folded into main: swarm-l174-usable-output-fix, swarm-l177-math-geodesic-shared-decoding.

- 2026-12-30: folded into main: swarm-l183-math-curvature-moe.

- 2026-12-30: folded into main: swarm-l181-math-layer-parallel-transport.

- 2026-12-30: folded into main: swarm-l176-math-riemannian-readout-adam.

- 2026-12-30: folded into main: swarm-l181-math-layer-parallel-transport.

- 2026-12-30: folded into main: swarm-l175-math-product-head-split-ab, swarm-l182-math-curvature-token-router, swarm-l179-usable-context-fix.

- 2026-12-30: folded into main: swarm-l181-math-layer-parallel-transport.

- 2026-12-31: folded into main: swarm-l189-math-deep-core.

- 2026-12-31: folded into main: swarm-l178-math-hyperbolic-rmsnorm-rope.

- 2026-12-31: folded into main: swarm-l180-math-lorentz-readout-branch, swarm-l175-math-product-head-split-ab.

- 2026-12-31: folded into main: swarm-l180-math-lorentz-readout-branch, swarm-l175-math-product-head-split-ab, swarm-l178-math-hyperbolic-rmsnorm-rope, swarm-l187-math-deep-nn, swarm-l189-math-deep-core, carry/503f2cb1a3.

- 2026-12-31: folded into main: swarm-l180-math-lorentz-readout-branch, swarm-l175-math-product-head-split-ab, swarm-l187-math-deep-nn, carry/503f2cb1a3, swarm-l178-math-hyperbolic-rmsnorm-rope, swarm-l189-math-deep-core, swarm-l177-math-geodesic-shared-decoding, swarm-l186-math-deep-math, carry/1dd174fe90.

- 2026-12-31: folded into main: swarm-l178-math-hyperbolic-rmsnorm-rope, swarm-l186-math-deep-math.

- 2026-12-31: folded into main: swarm-l189-math-deep-core.

- 2026-12-31: folded into main: swarm-l185-math-deep-theory.

- 2026-12-31: folded into main: swarm-l184-beast-box-absorb, swarm-l188-math-deep-signal, swarm-l178-math-hyperbolic-rmsnorm-rope.

- 2026-12-31: folded into main: swarm-l186-math-deep-math, swarm-l187-math-deep-nn.

- 2026-12-31: folded into main: swarm-l188-math-deep-signal, swarm-l191-cuda-grad-parity.

- 2026-12-31: folded into main: swarm-l190-math-deep-tests.

- 2026-12-31: folded into main: swarm-l182-math-curvature-token-router.

- 2026-12-31: folded into main: swarm-l190-math-deep-tests.

- 2026-12-31: folded into main: swarm-l193-math-nested-multiball-ssm.

- 2026-12-31: folded into main: swarm-l196-math-manifold-fd-metric-selfcheck, swarm-l180-math-lorentz-readout-branch, swarm-l197-math-deep-signal-fix, swarm-l192-math-nested-ball-curvature-ladder.

- 2026-12-31: folded into main: swarm-l193-math-nested-multiball-ssm.

- 2026-12-31: folded into main: swarm-l183-math-curvature-moe, swarm-l200-data-atlas.

- 2026-12-31: folded into main: swarm-l200-data-atlas, swarm-l193-math-nested-multiball-ssm, swarm-l195-beast-box-absorb-fix.

- 2026-12-31: folded into main: swarm-l183-math-curvature-moe.

- 2026-12-31: folded into main: swarm-l200-data-atlas.

- 2026-12-31: folded into main: swarm-l201-speech-duplex-slerm, swarm-l193-math-nested-multiball-ssm.

- 2026-12-31: folded into main: swarm-l202-ingest-any.

- 2026-12-31: folded into main: swarm-l183-math-curvature-moe.

- 2026-12-31: folded into main: swarm-l183-math-curvature-moe, swarm-l204-ckpt-compat.

- 2026-12-31: folded into main: swarm-l205-data-atlas-fix, swarm-l183-math-curvature-moe.

- 2026-12-31: folded into main: swarm-l208-ckpt-compat-fix.

- 2026-12-31: folded into main: swarm-l197-math-deep-signal-fix.

- 2026-12-31: folded into main: swarm-l185-math-deep-theory, swarm-l118-hermes-ckpt-exchange.

- 2026-12-31: folded into main: swarm-l215-audit-R-1798705355.

- 2026-12-31: folded into main: swarm-l118-hermes-ckpt-exchange, swarm-l183-math-curvature-moe.

- 2026-12-31: folded into main: swarm-l210-ingest-any-fix.

- 2026-12-31: folded into main: swarm-l194-math-nest-transition-core (e5999bb; conflicts unioned in wubu_model.h/main.c/model.c, wubu-fast + header gate green).

- 2026-12-31: folded into main: swarm-l182-math-curvature-token-router.

- 2026-12-31: folded into main: swarm-l225-gap-round-1.

- 2026-12-31: folded into main: swarm-l201-speech-duplex-slerm, swarm-l216-audit-AL-1798705181.

- 2026-12-31: folded into main: swarm-l227-all-designs-on, swarm-l212-speech-duplex-slerm-fix.

- 2026-12-31: folded into main: feat/swarm-l98-us-free-gpu, swarm-l217-math-nested-ball-curvature-ladder-fix, swarm-l229-port-185e61fd, swarm-l230-audit-M-1798710200, swarm-l211-math-nested-multiball-ssm-fix, swarm-l231-audit-N0-1798704256, swarm-l233-north-star, swarm-l238-math-deep-tests-fix, swarm-l236-math-deep-core-fix, swarm-l235-port-c9d77a1b, swarm-l241-port-46230d0c.

- 2026-12-31: folded into main: swarm-l237-math-deep-signal-fix, swarm-l239-math-deep-nn-fix, swarm-l240-math-manifold-fd-metric-selfcheck, swarm-l235-port-c9d77a1b, swarm-l247-port-c9d32ec4.

- 2026-12-31: folded into main: swarm-l245-gap-round-1-fix.

- 2026-12-31: folded into main: swarm-l251-audit-N0-1798732388.

- 2026-12-31: folded into main: swarm-l250-north-star-fix.

- 2026-12-31: folded into main: swarm-l227-all-designs-on, swarm-l232-audit-F1-1798704269, swarm-l246-port-9f97be8c, swarm-l252-all-designs-runtime-compose.

- 2026-12-31: folded into main: swarm-l234-math-manifold-fd-metric-selfcheck-fix.

- 2026-12-31: folded into main: swarm-l253-math-multihop-ball-message-passing.

- 2026-12-31: folded into main: swarm-l248-math-ball-euclidparam-projection, swarm-l261-fix-grown-checkpoint-reload-all-on.

- 2026-12-31: folded into main: swarm-l242-math-block-onball-invariant-probe.

- 2026-12-31: folded into main: swarm-l243-math-conformal-lr-boundary-clip, swarm-l242-math-block-onball-invariant-probe, swarm-l248-math-ball-euclidparam-projection, swarm-l253-math-multihop-ball-message-passing.

- 2026-12-31: folded into main: swarm-l232-audit-F1-1798704269, swarm-l248-math-ball-euclidparam-projection, swarm-l264-math-block-onball-invariant-probe-fix.

- 2026-12-31: folded into main: swarm-l257-math-ball-flow-matching-aux, swarm-l252-all-designs-runtime-compose.

- 2026-12-31: folded into main: swarm-l260-math-entailment-cone-aux-loss, swarm-l241-port-46230d0c, swarm-l271-math-ball-flow-matching-aux-fix.

- 2026-12-31: folded into main: swarm-l266-deploy-and-restore-latest-grown-checkpoint, swarm-l232-audit-F1-1798704269, swarm-l268-recover-held-kaggle-colab-cluster.

- 2026-12-31: folded into main: swarm-l270-math-multihop-ball-message-passing-fix, swarm-l255-hermes-8258803420, swarm-l266-deploy-and-restore-latest-grown-checkpoint, swarm-l232-audit-F1-1798704269.

- 2027-01-01: folded into main: swarm-l270-math-multihop-ball-message-passing-fix, swarm-l255-hermes-8258803420, swarm-l266-deploy-and-restore-latest-grown-checkpoint, swarm-l268-recover-held-kaggle-colab-cluster, swarm-l264-math-block-onball-invariant-probe-fix, swarm-l267-math-conformal-lr-boundary-clip-fix, swarm-l232-audit-F1-1798704269, swarm-l276-hermes-8258803420-fix, carry/503bca4ffa.

- 2027-01-01: folded into main: swarm-l270-math-multihop-ball-message-passing-fix, swarm-l255-hermes-8258803420, swarm-l266-deploy-and-restore-latest-grown-checkpoint, swarm-l268-recover-held-kaggle-colab-cluster, swarm-l264-math-block-onball-invariant-probe-fix, swarm-l267-math-conformal-lr-boundary-clip-fix, carry/503bca4ffa, swarm-l275-gap-round-2, swarm-l269-math-ball-euclidparam-projection-fix, swarm-l271-math-ball-flow-matching-aux-fix, swarm-l232-audit-F1-1798704269, swarm-l274-port-bca0939b, swarm-l276-hermes-8258803420-fix, carry/4d7e22c653.

- 2027-01-01: folded into main: swarm-l274-port-bca0939b, swarm-l286-gap-round-2-fix, swarm-l283-audit-V-1798738807, swarm-l284-trunk-gpu-link-gate, swarm-l288-hermes-8273163278, swarm-l232-audit-F1-1798704269.

- 2027-01-01: folded into main: swarm-l232-audit-F1-1798704269, swarm-l277-math-entailment-cone-aux-loss-fix, swarm-l278-all-designs-runtime-compose-fix, swarm-l294-beast-box-absorb-fix.
- 2027-01-01: merged swarm-l273-all-designs-on-fix (455acde) into main; build green, `test_all_designs_on` 30/0.

- 2027-01-01: folded into main: swarm-l279-math-ball-contrastive-infonce-loss-fix, swarm-l294-beast-box-absorb-fix, swarm-l277-math-entailment-cone-aux-loss-fix, swarm-l254-audit-P-1798733143, swarm-l232-audit-F1-1798704269, swarm-l307-port-455acde2, swarm-l285-port-df62c26b, swarm-l295-math-hyperbolic-rmsnorm-rope-fix, swarm-l282-audit-Z-1798738690, swarm-l276-hermes-8258803420-fix, swarm-l341-port-54c44a36, swarm-l335-math-deep-theory-fix, swarm-l322-audit-AT-1798790853, swarm-l332-trunk-gpu-link-gate-fix, swarm-l256-audit-G-1798732547.
- 2027-01-01: port b78b7ab1ca merged into main (d135fe6): resolved hop_cap/hop_len state, stream multihop helper, all-on SSM inline path, curv-MoE grow guard; registered gate FM.

- 2027-01-01: folded into main: swarm-l279-math-ball-contrastive-infonce-loss-fix, swarm-l294-beast-box-absorb-fix, swarm-l277-math-entailment-cone-aux-loss-fix, swarm-l254-audit-P-1798733143.
- 2027-01-01: merged swarm-l273-all-designs-on-fix (455acde) into main; build green, `test_all_designs_on` 30/0.

- 2027-01-01: folded into main: swarm-l232-audit-F1-1798704269, swarm-l307-port-455acde2, swarm-l285-port-df62c26b.

- 2027-01-01: folded into main: swarm-l366-bytepatch-allon-diverge, swarm-l368-audit-X-1798800280, swarm-l363-sdft-continual-fix. Combined checks: test_byte_patch 692/0 (two-step run), test_sdft 108/0, test_wizard_train 186/0; the wizard negative warm-start test now uses learning rate 0.5 ([docs/WIZARD_TRAIN.md](docs/WIZARD_TRAIN.md)).
- 2027-01-01: folded into main: swarm-l295-math-hyperbolic-rmsnorm-rope-fix, swarm-l282-audit-Z-1798738690, swarm-l276-hermes-8258803420-fix, swarm-l341-port-54c44a36, swarm-l335-math-deep-theory-fix, swarm-l322-audit-AT-1798790853, swarm-l332-trunk-gpu-link-gate-fix, swarm-l256-audit-G-1798732547, swarm-l323-audit-AU-1798790941, swarm-l343-port-base-350169a1, swarm-l316-audit-CN-1798790986, swarm-l346-math-product-head-split-ab-fix.

- 2027-01-01: folded into main: swarm-l334-math-geodesic-shared-decoding-fix, swarm-l352-math-mine-fix, swarm-l356-audit-AS-1798678141, swarm-l355-audit-FB-1798685218, swarm-l360-pareto-harden-fix, swarm-l359-niah-fix, swarm-l361-arm4-matched-fix, swarm-l351-math-riemannian-readout-adam-fix, swarm-l291-audit-X-1798738592, swarm-l265-audit-AJ-1798749599.

- 2027-01-01: folded into main: carry/125502e8f4.

- 2027-01-01: folded into main: swarm-l366-bytepatch-allon-diverge.

- 2027-01-01: folded into main: swarm-l382-port-b78b7ab1.

- 2027-01-01: folded into main: swarm-l287-hermes-8273324566.
- 2027-01-01: fix regression gate manifest by removing duplicate EH; SDFT regression is Gate EJ, preserving the math inventory Gate FM. Wizard negative warm-start test searches for a regressing learning rate without changing thresholds.

- 2027-01-01: folded into main: carry/verified-bytepatch-allon-diverge-fbf4203.

- 2027-01-01: folded into main: swarm-l364-math-dasgupta-shell-merge, swarm-l369-math-ball-tree-memory-index.

- 2027-01-01: folded into main: carry/ebac921e7b.

- 2027-01-02: folded into main: swarm-l372-port-b6a79cc2, swarm-l371-math-nested-ball-curvature-ladder, swarm-l375-math-nest-tangent-flow.

- 2027-01-02: folded into main: carry/04aa9ad800.

- 2027-01-02: folded into main: swarm-l348-audit-G-1798792470, swarm-l383-gap-round-3, swarm-l398-gap-round-3-fix.

- 2027-01-02: folded into main: carry/8695957ba7.

- 2027-01-02: folded into main: carry/256389ec47.

- 2027-01-02: folded into main: carry/2b244722e7.

- 2027-01-02: folded into main: swarm-l389-math-ball-tree-memory-index-fix, swarm-l386-math-dasgupta-shell-merge-fix, swarm-l395-math-nest-power-tower-radial.

- 2027-01-02: folded into main: swarm-l417-port-f6393efd, swarm-l381-audit-AJ-1798814326, swarm-l396-math-gyromidpoint-attention.

- 2027-01-02: folded into main: swarm-l391-math-nest-descriptor-spread-fix (merge port; tangent-flow and nest-descriptor paths both kept; gates EH/EK/EL/EM/EN/EO registered).
- 2027-01-02: folded into main: swarm-l394-math-nest-tangent-flow-fix, swarm-l408-port-bda5efe8, swarm-l397-math-ball-vae-kl-latent-fix.

- 2027-01-02: folded into main: swarm-l388-math-geodesic-checkpoint-midpoint-fix, swarm-l433-port-02375ec9, swarm-l418-port-e3c7c339.

- 2027-01-02: folded into main: swarm-l441-math-nest-power-tower-radial-fix, swarm-l445-math-euclidparam-embeddings, swarm-l443-port-4da7ee16.

- 2027-01-02: folded into main: carry/287fd037fe.

- 2027-01-02: folded into main: carry/770b0f9989.

- 2027-01-02: folded into main: swarm-l439-audit-AU-1798865790, swarm-l442-port-ceac527a.

- 2027-01-02: folded into main: swarm-l280-audit-R-1798743361 (a0ce0944; kept main's newer streaming/FFN-grow code, added last_pos_only aux guards + snr_db=inf parse; fixed header gate manifest drift).

- 2027-01-02: folded into main: swarm-l459-port-2bf7a960, swarm-l450-audit-X-1798869773, swarm-l436-audit-CN-1798865816.

- 2027-01-02: folded into main: carry/78e60a0650.

- 2027-01-02: folded into main: swarm-l454-port-b04b6ea4, swarm-l473-port-ed5ef936.

- 2027-01-02: folded into main: swarm-l436-audit-CN-1798865816, swarm-l450-audit-X-1798869773, swarm-l453-port-91600886.

- 2027-01-02: folded into main: swarm-l429-wizard-distill-allon-rollback, swarm-l455-port-f04bb42b-b2.

- 2027-01-02: folded into main: swarm-l480-audit-AJ-1798871591, swarm-l449-audit-Z-1798869888.

- 2027-01-02: folded into main: swarm-l499-port-9c31065b, swarm-l491-wizard-distill-allon-rollback-fix.

- 2027-01-02: folded into main: carry/c97ebac8c0.

- 2027-01-02: folded into main: carry/6a97207b48.

- 2027-01-02: folded into main: swarm-l520-port-0d389eb6-b2, swarm-l516-port-02375ec9-b2, swarm-l510-port-ce335a30-b2.

- 2027-01-02: folded into main: carry/cb883728be.

- 2027-01-02: folded into main: carry/b0b3b3656d.
- 2027-01-02: folded into main: swarm-l480-audit-AJ-1798871591, swarm-l498-gap-round-4, swarm-l449-audit-Z-1798869888.

- 2027-01-02: folded into main: carry/1b7d8d9356.
- 2027-01-02: folded into main: swarm-l480-audit-AJ-1798871591, swarm-l498-gap-round-4, swarm-l449-audit-Z-1798869888.
- 2027-01-02: folded into main: swarm-l480-audit-AJ-1798871591, swarm-l449-audit-Z-1798869888.

- 2027-01-02: folded into main: swarm-l530-port-0d3929b0, swarm-l494-port-a0ce0944-b2, swarm-l493-port-b5cc1358, swarm-l534-port-9f0bff28, swarm-l563-port-083e348e, swarm-l574-math-attention-entropy-guard-fix.

- 2027-01-02: folded into main: carry/bf30e962, swarm-l581-math-f16-register-train-path-fix, swarm-l595-math-hyperbolic-residual-vq-fix, swarm-l597-math-hyperbolic-kv-cache-fix, swarm-l613-math-curv-moe-live-ffn-fix, swarm-l619-math-audio-band-perceptual-frontend-fix, swarm-l606-math-complex-2x2-block-gemm-fix, swarm-l542-port-cfb79221, swarm-l538-audit-EG-1798876472, swarm-l550-audit-FK-1798876465, swarm-l549-audit-FG-1798876460, swarm-l545-audit-FB-1798876460.
- 2027-01-02: folded into main: swarm-l560-port-04576e1a (commit 04576e1a already an ancestor via 836d1f15/e448d073; build green, Gate GI 30/0, manifest GK registered).
- 2027-01-02: folded into main: swarm-l480-audit-AJ-1798871591, swarm-l498-gap-round-4, swarm-l449-audit-Z-1798869888.
- 2027-01-02: folded into main: swarm-l480-audit-AJ-1798871591, swarm-l449-audit-Z-1798869888.

- 2027-01-02: folded into main: swarm-l560-port-04576e1a, swarm-l543-audit-FA-1798876452, swarm-l558-audit-DC-1798876450, swarm-l532-audit-G-1798868905, swarm-l573-math-f16-register-train-path, swarm-l551-audit-CR-1798876416, swarm-l569-math-hyperbolic-kv-cache, swarm-l576-math-hyperbolic-residual-vq, swarm-l589-math-curv-moe-live-ffn, swarm-l590-math-ball-moe-live-ffn, swarm-l592-audit-D16-1798881265, swarm-l602-math-riem-adam-all-matrices.

- 2027-01-02: folded into main: swarm-l601-math-tangent-flow-residual, swarm-l584-math-golden-fmatrix-fixed-mixer.

- 2027-01-02: folded into main: carry/ee0d6e058b, swarm-l614-math-tangent-flow-residual-fix, swarm-l624-math-golden-fmatrix-fixed-mixer-fix, swarm-l601-math-tangent-flow-residual, swarm-l645-math-hive-sorted-drop-index, swarm-l640-math-riemannian-sgd-momentum.

- 2027-01-02: folded into main: swarm-l629-math-ssm-attn-layer-schedule, swarm-l611-math-riem-adam-all-matrices-fix, swarm-l625-math-hyp-linear-attention-context.

- 2027-01-02: folded into main: carry/a878d00372.
- 2027-01-02: folded into main: swarm-l651-math-pennychain-shard-manifest.

- 2027-01-02: folded into main: carry/bb82e58735.
