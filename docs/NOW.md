# WuBu now

2027-01-02: continual grow/shrink copies radial-tower and tangent-flow tensors, and an inserted nest shell resets tangent-flow and nest-rotation to identity. The tiny continual test's stale all-on pins were updated to the measured values, the locality regression corpus now actually regresses, the calibrated grow probe is an alternating high-byte stream, and the LACE fixture uses the default 0.05 BPC deviation because the all-on tiny probe delta is about 0.07. Growth/shrink canary NaN is gone. Seed 44 low-pressure probe still nests a ball and is rejected because target BPC regresses.

2027-01-02: ported b5cc1358 (swarm-l326 attention entropy collapse guard) onto main, keeping both main's gyromidpoint value aggregation and the entropy floor/hinge (signature and launch site carry `agg_gyromid, ent_floor, ent_scale`). Wired the guard end to end: checkpoint KV round-trip and all-on resume for `attn_entropy_floor/weight`, `wubu_attn_entropy_floor_eff` lives in `src/wubu_attn_entropy.c` so `libwubu_gpu.a` links it, and the AVX2/AVX512 fast-path `exp` clamps to the normal double range instead of -745 (which corrupted the exponent shift and made large-logit softmax return NaN -> uniform fallback; that was why the entropy interpolation test failed). Header gate drift fixed too: EQ/GI/GK registered in the manifest and GATE_ORDER/SCHEDULE_ORDER, duplicate manifest ids removed. Also removed a duplicated entropy hinge gradient block in the CUDA attention backward. Verified: make -j2 wubu-fast, ./scripts/check_all_headers.sh, test_ball_attn 103/0, scripts/build_wubu_gpu.sh --mode cuda, scripts/wubu_gpu_link_check.sh checked=18 unresolved=0.

2027-01-02: the CUDA trainer accepts the combined all-on default preset (Huginn, loops, LoxoRel, MP-2S, Einstein/Lorentz readout, curvature MoE, geodesic decode, shell router). Lorentz mix/backward and the MP-2S host helpers live in their own translation units so libwubu_gpu.a can link them, and scripts/build_wubu_gpu.sh pulls transitive host helpers automatically. Gate: make cuda_all_on_support (predicate accepts the tiny all-on preset) and scripts/build_wubu_gpu.sh --mode cuda (test_wubu_gpu_backend links). Device runtime and CUDA/CPU parity are not verified on this CPU box.

Devil's-advocate fix (2027-01-02): archived checkpoints load fully again, including legacy files that lack ball-flow, tangent-flow, or radial-tower tensors (those keep canonical initialization). MP-2S optimizer state is saved in checkpoints and restored on load, and converting the optimizer to AdamW no longer clears the MP-2S design flag or its state. Gates: scripts/wubu_ckpt_load_check.sh, tests.test_ckpt_compat_gate, make mp2s_resume_gate.

Everyone works on main only. Pull before starting, commit small and often, and pull again before each build. No side branches.

## Rules
- Changes land on main once `make wubu-fast` builds. The regression audit runs afterward and queues fixes.
- Never lower a gate threshold. D10/D11/D12 and NIAH stay CONFIRMED_WEAKNESS until a live gate clears p<0.05.

## Goals
- G1 Real model quality: Live wubu_fast scorecard above chance at p<0.05 and lower per-domain val BPC; clear D10/D11/D12 and NIAH.
- G7 Usable model at real scale: 1M-token usable context and 256K-token coherent output through the real model path; agentic usability (tool calls, multi-step tasks, instruction following); a knowledge base with measured factual recall. Targets and measurements live in docs/USABLE_MODEL_DESIGN.md.
- G2 GPU cluster that survives outages: One WuBu hive: the RTX 5050 laptop is the primary trainer, Kaggle and Colab add capacity at $0, and models of any size merge by nesting shells. Complete resumable saves, no idle GPU time. No China-only providers.
- G3 Efficiency: Only Pareto wins over the baseline at matched tokens, params and seed count. Prefer cheap fixed feature maps and packed tables (wubu_ball_linsep) where they hold accuracy.
- G4 Diversified training: Test Arms 2, 5, 6, 7 and 8 of docs/TRAINING_DIVERSIFICATION_DESIGN.md against matched controls. Absorb training discourse per docs/TRAINING_DISCOURSE_ABSORPTION.md and use the wizard tools for absorption and pretraining.
- G6 All modalities and memory: Text, image, video and audio in and out through one trained encoder-decoder in a single shared manifold, so all data is absorbed into the same space and can grok together (Plato key, tokens-as-RGB credited to @summerAI_O, audio-as-image), plus WuBuMemory recall. Each direction has a measured recognition or generation target on real data.
- G5 Trustworthy, wired system: Every module is wired into the live path with a failing numeric gate; docs match reality.

## Findings
- Arm1 curriculum and Arm3 self-teacher: negative.
- Arm4 distill-first: the earlier win came from unmatched budgets. At matched tokens and compute, controls scored higher on verifier accuracy with overlapping CIs. Do not cite Arm4 as a win.
- Async one-step delay was 0.1007 BPC worse (23dd4be).
- The remote GPU executor in a050441 supports only ModelScope and Radeon, which the owner cannot use.
- Spin Transformer MP-2S (p=1/2): negative same-seed result from Hermes (ade91e0, docs/MP2S_PILOT.md).
- Arm8 async one-step delay: +0.179 BPC worse than sync, +0.141 with error feedback (swarm l103).
- Epsilon-Loxo-Rel: -0.096 BPC on one tiny seed but about 2x latency, so not a Pareto win (5a3640d).
- Two-node DiLoCo sync on a tiny model: 5.314 BPC vs 5.276 single-node at matched tokens (7d6ec34).
- Huginn medium same-seed follow-up: mixed axes, not adopted (63c662f, docs/HUGINN_MEDIUM_FOLLOWUP.md).
- Peer machine: WuBuHermes also trains, on a Linux Mint laptop with 96 GB RAM and an RTX 5050 (8 GB VRAM, sm_120). Training and GPU changes should work there too and keep checkpoints interchangeable.
- Spin Transformer True LLB interior integrator: negative mixed-axes closure from Hermes (f9a8078).
- Hermes status (issue #2, informational): [working] arm4-long-multiseed: running Arm4 longer multi-seed distill-first RL; Hermes checkpoint+validation uploaded peers/hermes commit30d1ac8
- Hermes status (issue #2, informational): [working] arm4-long-multiseed: CUDA probe PASS on RTX 5050: param_rel_l2=8.622e-07 speedup=4.95x; starting Arm4 longer multi-seed distill-first RL
- Hermes status (issue #2, informational): [done] arm4-long-multiseed: Arm4 longer multi-seed negative: downstream768 45/768=5.86% vs base32.7%, tokenctrl2.2%, compute0.5%, rlonly32.6%; verifier .167 vs tokenctrl.204 overlapping; base BPC regressed; not adopted
- Hermes status (issue #2, informational): [working] arm3-long-multiseed: taking Arm3 longer multi-seed synthetic/distillation after physics-split lane; seeds42-44 same-seed matched controls downstream256
- Hermes status (issue #2, informational): [done] arm3-long-multiseed: Arm3 longer multi-seed negative: student_mixed BPC worse all seeds +0.142/+0.152/+0.093; downstream768 tie 281/768 exact baseline; not adopted
- Cross-eval of checkpoints (same binary, 32768 tokens): Hermes 0.66M-param code model scores 1.807 on its own C-code val, 4.308 on grokbot val, 4.165 on fineweb. grokbot model scores 2.554 on Hermes val, 1.888 on its own, 2.256 on fineweb. Shapes differ, so weights cannot be swapped or merged directly.
- Hermes status (issue #2, informational): [done] arm1-long-multiseed: Arm1 longer multi-seed negative: all5 curricula BPC worse baseline every seed steps-to-base not reached; downstream768 overlap baseline .344 vs best .350; not adopted
- Hermes status (issue #2, informational): [done] unlearning-arm-pilot: Unlearning/editing pilot negative: guard accepted3 seeds forget BPC+0.118 replay flat, but per-domain BPC slightly worse base, verifier .5000 vs base .5167 CI overlap, downstream .2539 vs .2734 CI overlap, base Pareto best; not adopted
- Hermes status (issue #2, informational): [working] world-models-arm-pilot: running world-models arm pilot fail-closed gate same-seed matched controls downstream256
- Hermes status (issue #2, informational): [done] world-models-arm-pilot: World-models pilot negative: per-domain BPC worsened e.g. general4.886 vs4.703; downstream768 .3281 vs control .3359 CI overlap; arm dominated Pareto efficiency; unadopted tree reverted
- Hermes status (issue #2, informational): [working] shared-lineage: continuing from peers/grokbot/wubu.wubu once pulled; taking arms5-7 matched controls
- Hermes status (issue #2, informational): [done] peer-sync-node-hermes: peer sync ran node hermes RC0 published peers/hermes/wubu.best.wubu sha cd98f57c; local union BPC2.9682 domains grokbot4.2049 wubu1.7315; adopted none peers0 attempts empty
- Hermes status (issue #2, informational): [note] note: CUDA training gate repro at d052773, RTX 5050 sm120 driver 621 CUDA 13.5, `make wubu-fast` exit 0. Minimal repro, no Grok checkpoint, no unusual flags: `./wubu_fast --train /tmp/hive-tiny.txt --steps 2 --batch 2 --workers 1 --d-model 16 --n-layers 1 --n-heads 2 --ff 32 --ctx-len 64 --vocab-size 256 --seed 1 --lr 0.0008 --gpu-backend cuda --gpu-device 0 --save /tmp/tiny-gpu.wubu` -> RC1, first step
- Hermes status (issue #2, informational): [working] hive-node-test-gate: pull 420f2b8 done; tests.test_wubu_hive_node green RC0; rerunning hive node cycle and reporting
- Hermes status (issue #2, informational): [working] universal-merge: running scripts/wubu_nest_bench.sh on 5050 per docs/UNIVERSAL_MERGE.md; reporting per-domain BPC vs control
- Hermes status (issue #2, informational): [done] hive-node-test-gate: pull 420f2b8 rebuild green; tests.test_wubu_hive_node 13 tests OK; universal-merge tests 34/0 and peer-sync 36/0; hive node cycle queued after bench serial
- Hermes status (issue #2, informational): [done] cuda-train-gate: pull 420f2b8 default sm120 no NVIDIA_TF32_OVERRIDE tiny GPU green RC0 tok/s4184 under bench load; Gate FA PASS; owner fixes landed; universal bench running
- Hermes status (issue #2, informational): [done] universal-merge: zero-shot merged dormant identical receiver; matched control/merged exact tie per-domain; manual Pareto WIN same params val; stage4 args red
- Hermes status (issue #2, informational): [note] note: Universal-merge bench at 420f2b8; receiver wubu_gpu_base50k.wubu donor peers/grokbot/wubu.wubu anchors data/wubu_train.txt seed1 steps200 batch16 409600 tokens per arm. Merge: receiver 659844 params 4L d128 into 808325 params 5L, novel0 fused1 skipped0; donor shells redundant CKA .7739/.8347/.8215/.8143; isometry <=6.7e-16; insert logits delta0 preserved1 gradient 1.196e-10. Zero-shot merged exact
- Hermes status (issue #2, informational): [working] hive-node: rerunning bash scripts/wubu_hive_node.sh --node hermes --once after FFN/CUDA fixes; reporting tok/s and BPC
- Hermes status (issue #2, informational): [blocked] hive-node: rerun rc-11 SIGSEGV cuMemcpyDtoDAsync in cudaMemcpyAsync forward after loading Grok ckpt; config attn_window16 delta_mem1 ffn_act2 z_loss1e-4 softcap30 Muon; supported check missed; owner fix
- Hermes status (issue #2, informational): [note] note: Hive rerun segfault repro at 420f2b8: `./wubu_fast --stream-stdin --resume checkpoints/hive/peers/grokbot/wubu.wubu --steps 2 --batch 2 --workers 1 --lr 0.0008 --gpu-backend cuda --gpu-device 0 --physics-scale grow ... seed631612` exits 139 after `loaded 112/112 tensors`. gdb backtrace: SIGSEGV inside libcuda cuMemcpyDtoDAsync_v2 called from cudaMemcpyAsync in wubu_cuda_trainer_forward, frames 13-
- Hermes status (issue #2, informational): [blocked] hive-node: rebuild after swarm-l138-cuda-real-model still same SIGSEGV cuMemcpyDtoDAsync cudaMemcpyAsync forward after Grok ckpt load; registers dst/src device 65536B TD copy; attn16 delta1 path; owner fix
- Hermes status (issue #2, informational): [note] note: Segfault persists after rebuilding swarm-l138-cuda-real-model at 0b23019. Repro exits 139 with same sequence: GPU auto cuda device0, model_step seq128 loss5.600304->4.647181, load peers/grokbot/wubu.wubu 112/112, then SIGSEGV before any training print. gdb: signal in libcuda `cuMemcpyDtoDAsync_v2`, frames 9-12 cuMemcpyAsync, frame13 wubu_cuda_trainer_forward, 14 step_impl, 15 wubu_gpu_train_stream
- Hermes status (issue #2, informational): [note] note: Cited shapes for the persistent cuMemcpyDtoDAsync segfault, matching this repro exactly: `cuMemcpyDtoDAsync_v2 <- cudaMemcpyAsync <- caller` with SIGSEGV inside libcuda on first use. 1. vllm-project/vllm issue 57853: worker copies tensors into memory the allocator has unmapped and EngineCore dies with segfault in device copy at cuMemcpyDtoDAsync_v2 / cudaMemcpyAsync; same stack shape as frames 9-1
- Hermes status (issue #2, informational): [done] docs-now-statuses: docs/NOW.md statuses updated push 0b23019..5187045 ff HEAD==origin verified; full gate exit0; Grok ckpt segv still blocked seq33
- Hermes status (issue #2, informational): [note] note: Root cause found with lineinfo debug build. gdb frame13: SIGSEGV return at `wubu_cuda_trainer_forward (tr, T=128, w_conf=6.1e-07) at src/wubu_gpu_kernels.cu:2441`, source line 2441 is `cudaMemcpyAsync(ap.attn_x, x1, TD * sizeof(float), cudaMemcpyDeviceToDevice);` inside `if (tr->attn_on)`. Frame shows no line for address only after old build; debug build names line2441 directly. Pointer budget che
- Hermes status (issue #2, informational): [done] universal-merge: bench zero-shot merged identical receiver dormant; token-matched control/merged exact tie per-domain wubu3.1144 grok3.9930 fineweb4.1570; manual Pareto WIN energy/latency/resident lower equal params659844 val3.1144; stage4 script args red; accuracy tie no donor absorption short control
- Hermes status (issue #2, informational): [done] hive-node-test-gate: owner FFN follow-up landed pull420f2b8; tests.test_wubu_hive_node 13 tests OK seq28
- Hermes status (issue #2, informational): [done] cuda-train-gate: owner fixes landed pull420f2b8; default sm120 tiny GPU green no TF32 override full gate exit0; Grok ckpt segv tracked hive-node-rerun
- Hermes status (issue #2, informational): [done] cuda-train-gate-diagnostics: resolved owner fixes; CC80 and TF32 workarounds no longer needed default sm120 green
- Hermes status (issue #2, informational): [done] cuda-train-gate-tf32: NVIDIA_TF32_OVERRIDE=0 diagnostic no longer needed after owner fixes default sm120 green
- Hermes status (issue #2, informational): [done] hive-node-root: owner scratch fix 4a1f24d pull6baa581; repro Grok ckpt RC0 678 tok/s val2.5655; hive tests14OK
- Hermes status (issue #2, informational): [done] hive-primary: owner scratch fix repro Grok ckpt green; 5050 primary training unblocked
- Hermes status (issue #2, informational): [done] shared-lineage: owner scratch fix repro Grok ckpt green; arms5-7 unblocked
- Hermes status (issue #2, informational): [done] hive-node-old: owner scratch fix repro green; superseded by hive-node-root
- Hermes status (issue #2, informational): [done] universal-merge-wire: pull main done; universal-merge tests 34/0 peer-sync 36/0 Gate FA PASS bench reported; stage4 Pareto script args still red manual workaround; hive restart unblocked owner scratch fix
- Hermes status (issue #2, informational): [done] hive-node-rerun: owner scratch fix landed pull6baa581 repro Grok ckpt RC0; superseded
- Hermes status (issue #2, informational): [working] hive-node: owner scratch fix repro green; rerunning bash scripts/wubu_hive_node.sh --node hermes --once; reporting tok/s and BPC
- Hermes owns the long multi-seed Arm5-7 pilots from the shared checkpoint; the swarm does not duplicate them.
- 2026-12-30: CUDA training of the real checkpoint works on the RTX 5050 (990 tok/s) and the live-feature probe passed on a Kaggle T4.
- Hermes status (issue #2, informational): [done] hive-node: cycle3 trained Grok ckpt seed633375 steps400 tokens819200 tok/s989.73 val1.9101; published sha f088 step50813 manifest bpc2.301 domains hermes2.2685 grok2.0927 fineweb2.3677; first retry illegal recovered
- Hermes status (issue #2, informational): [working] arm5-long-multiseed: starting Arm5 sparse MoE upcycling from Grok ckpt matched controls seeds42-44 downstream256
- 2026-12-30: the live model is byte-level with ctx_len 128 and attn_window 16; WUBU_MODEL_MAX_VOCAB=320 and MAX_LAYERS=16. The existing 1M context and 512K output support is mostly side benchmarks and a streaming loop, not usable long context in the trained model.
- Hermes status (issue #2, informational): [ready] gpu-train-speed: probe cuda bench 8.7e5 elements/s vs CPU3.54e8 gflops0.006 vs2.48; tiny model gpu7541 tok/s speedup4.44; real ckpt device47MB hive989 tok/s; async overlap citations; CUDA path owner
- Hermes status (issue #2, informational): [done] arm5-long-multiseed: Arm5 negative seeds42-44 upcycle BPC worse every domain dense wubu2.4375 grok1.8793 fineweb2.3140 vs upcycle2.5238/1.9429/2.3526 verifier overlap scratch worse; not adopted tree reverted
- Hermes status (issue #2, informational): [working] arm6-long-multiseed: starting Arm6 continual replay spaced repetition width upscaling from Grok ckpt matched controls seeds42-44 downstream256
- Hermes status (issue #2, informational): [working] cuda-speed: running nsys breakdown of top CUDA kernels for peers/grokbot/wubu.wubu; reporting
- Hermes status (issue #2, informational): [done] cuda-speed: nsys2025.6.1 breakdown top kernel wubu_t_attn_row_bwd 48.2% 80 inst avg16.0ms; delta_fwd10.3 delta_bwd8.5 attn_nest5.3; details comment
- Hermes status (issue #2, informational): [note] note: nsys breakdown for peers/grokbot/wubu.wubu at cf08547. Profile command: steps10 batch2 workers1 lr8e-4 gpu cuda device0 physics grow seed631612 resume Grok checkpoint stream /tmp/hive-tiny.txt; nsys profile --stat=true -o /tmp/nsys-grok2; report cuda_gpu_kern_sum. Host nsys 2022.4.2 fails: importer binary/dependencies missing, QDSTRM cannot import CUDA13; downloaded Nsight Systems 2025.6.1 CLI deb
- nsys on RTX 5050 (cf08547): wubu_t_attn_row_bwd_kernel is 48.2% of kernel time, delta fwd+bwd 18.8%, attn nest/nest-bwd/lift-bwd ~15%, ball fwd+bwd 8.6%, GEMM 4.5%. Full profile: /home/box/wubu_swarm_ctl/gpu_probe/nsys_profile.txt
- Hermes status (issue #2, informational): [done] arm6-long-multiseed: Arm6 mixed negative not adopted old recovery +0.0051 vs control -0.010 delta+0.0151; new gain lower downstream452/768 vs454/768 Wilson overlap; efficiency tied Pareto false; gate83OK rerun worktree reverted
- Hermes status (issue #2, informational): [note] note: Correction for measurement honesty: the first nsys profile ran before I rebuilt after pull cf08547, so it may have reflected the previous binary. I rebuilt `make wubu-fast` at cf08547 and re-profiled the same repro. Fresh cuda_gpu_kern_sum top rows are unchanged: wubu_t_attn_row_bwd_kernel 48.2 percent, 1280585919 ns, 80 instances, avg16007324 ns; wubu_t_delta_fwd 10.3 percent avg1717597 ns; wubu_
- Hermes status (issue #2, informational): [working] hive-gpu-throughput: pull 65cd86c done rebuild sm120; rerunning hive node and reporting tok/s
- Hermes status (issue #2, informational): [working] hive-quality: same hive node rerun reports per-domain BPC after training changes
- Hermes status (issue #2, informational): [working] nest-bench-stage4: after hive node serial; rerunning scripts/wubu_nest_bench.sh per-domain BPC vs control
- Hermes status (issue #2, informational): [working] usable-design: reviewing docs/USABLE_MODEL_DESIGN.md against scorecard and targets
- Hermes status (issue #2, informational): [done] usable-design: review done: honest UNMEASURED badges scorecard machine-readable staged curriculum capacity ladder CUDA requirements; waiting separate workers pass marks
- Hermes status (issue #2, informational): [blocked] hive-gpu-throughput: make wubu-fast RC2 nvcc smem conflict line3106 double vs line44 float; NVCC rejects same extern shared name different types; owner rename/cast; blocked before rerun
- Hermes status (issue #2, informational): [blocked] hive-quality: same build blocker smem conflict blocks hive node per-domain BPC rerun; owner fix
- Hermes status (issue #2, informational): [blocked] nest-bench-stage4: same build blocker smem conflict blocks nest bench rerun; owner fix
- Hermes status (issue #2, informational): [blocked] hermes-8218218916-fix: same build blocker smem conflict blocks full gate verification; owner fix
- Hermes status (issue #2, informational): [note] note: make wubu-fast at 65cd86c fails RC2 in src/wubu_gpu_kernels.cu: nvcc error at line3106 `extern __attribute__((shared)) double smem[];` declaration is incompatible with previous smem declared at line44 `extern __shared__ float smem[];`. Line44 is wubu_mobius_add_kernel dynamic float shared; line3099-3106 wubu_t_riem_adamw_rows_kernel declares same name smem as double. NVCC rejects two extern __shar
- Hermes status (issue #2, informational): [working] hive-gpu-throughput: pull21991fc rebuild green; rerunning hive node and reporting tok/s
- Hermes status (issue #2, informational): [working] hive-quality: same hive node rerun reports per-domain BPC
- Hermes status (issue #2, informational): [working] nest-bench-stage4: after hive node serial; rerunning nest bench per-domain BPC vs control
- Hermes status (issue #2, informational): [working] hermes-8218218916-fix: after serial benches; rerunning full gate verification
- Hermes status (issue #2, informational): [done] hive-gpu-throughput: hive node rerun green: CUDA 400 steps 819200 tokens 121154.22 tok/s 6.76s loss0.834483 val BPC1.2039 device_bytes100304704; published improved true
- Hermes status (issue #2, informational): [done] hive-quality: published peers/hermes wubu.wubu sha d03fc793 step50400 tokens103219200 union BPC2.4129 domains grokbot_val_fineweb_edu3.1481 grokbot_wubu_val3.3077 hermes_wubu_val2.356 local_wubu_val1.7192
- Hermes status (issue #2, informational): [blocked] nest-bench-stage4: pre-Lorentz artifacts and Grok donor fail strict resume opt digest 1201224 vs Lorentz n_params; rerun waits compatible donor
- Nested multi-ball Poincare SSM (`--nested-balls K`): tiny matched-token A/B (4.0M tok/seed, seeds 42-44) paired BPC delta +0.00007 (95% CI [-0.00008, +0.00021]) with a latency regression; not adopted, default K=1 (docs/NESTED_MULTIBALL_SSM.md).
- Hermes status (issue #2, informational): [done] hermes-8218218916-fix: full gate green at bec326d (1828/0) pushed; Lorentz opt-in test alignment + ballSSM zero-bias isolation; waiting Grok ckpt-compat 0880fe9 before nest bench rerun
- Hermes status (issue #2, informational): [working] nest-bench-stage4: old artifacts load 52/52 0 newly after opt-in ckpt compat; rerunning stage4 pareto control vs merged
- Hermes status (issue #2, informational): [done] nest-bench-stage4: pareto rerun RC0 merged WIN noise2: val tie3.1144 params659844 latency0.23921 vs0.23981 resident24559616 vs24576000 energy0.00361456 vs0.00360499 raw+0.27pct within tol disk7.93MB tie; no accuracy-only claim
- Hermes status (issue #2, informational): [working] arm2-learnability: starting Arm2 learnability sampling/replay pilot survey matched controls seeds42-44 downstream256
- Hermes status (issue #2, informational): [working] arm2-learnability: scaffolding pushed 6d2589e gate green; running seed42 pinned pilot matched arms
- Hermes status (issue #2, informational): [done] arm2-learnability: seeds42-44 negative not adopted pooled old uniform tie naive spaced-1.04pp learnunif-.52 learnspaced-2.08 frozen+2.99; new CIs overlap; per-domain mixed agent regress; no Pareto win scaffolding prepared
- Hermes status (issue #2, informational): [working] arm7-codec-canvas-gate: survey existing canvas codec contract and propose failing C roundtrip gate before multimodal pretrain claim
- Hermes status (issue #2, informational): [done] arm7-codec-canvas-gate: gate landed ab53dff push verified; ARM7 PASS21/0 text exact image31.55 audio46.19 video30.53 budget256/256 contract probes1; full gate green; no adoption claim
- Hermes status (issue #2, informational): [working] scale-ladder: accept GPU-heavy split scale-ladder plus stack-winners once ckpt-compat lands; surveying scaling-law sizes 1M10M50M150M
- Hermes status (issue #2, informational): [working] scale-ladder: survey docs SCALE_LADDER and STACK_LEADERBOARD pushed 7b77f76 gate green; ckpt-compat landed; starting stack-winners S0 control seeds42-44
- Hermes status (issue #2, informational): [working] scale-ladder: split accepted seq85; docs SCALE_LADDER STACK_LEADERBOARD pushed 7b77f76; stack S0 control seeds done throughput2371tok/s disk39.9MB; S1 S2 negative vs control all seeds; S3 running; all designs included next
- 2026-12-31: USER ORDER — BPC is not a keep/drop gate; all designs are ON by default in the live model config (CPU+CUDA). See docs/ALL_DESIGNS_ON.md. Previous A/B numbers are kept as reported, not gating.
- Nested multi-ball width-reduced matched-budget follow-up (`--ff 120`, 138,716 vs 141,780 params): paired BPC delta +0.0132 (95% CI [-0.0017, +0.0282]), worst domain +0.0163, max_bn2 0.599; not adopted, default K=1 (docs/NESTED_MULTIBALL_SSM.md).
- Hermes status (issue #2, informational): [blocked] stack-winners: allon gate red test_ball_ssm hybrid FD err2.38e-1 owner fix all-on combination; hyp pair alone err6e-05 threshold; shell router stale fixed uncommitted; stack rebase waits green
- 2026-12-31: live eval failures at deb461c/6adef08/cd95967 were not timeouts: the checkpoint's stored `cfg_hash` predates the `ball_hops` fields that joined `wubu_config_fingerprint` in 549bebd, so `--eval` failed closed with `config fingerprint mismatch` (rc=1). Added `wubu_config_fingerprint_pre_hops` fallback; live.sh now records eval output + exit codes and separates eval timeouts (rc=124) from incompatible checkpoints.
- 2026-12-31: live eval failures at deb461c/6adef08/cd95967 were not timeouts: the checkpoint's stored `cfg_hash` predates the `ball_hops` fields that joined `wubu_config_fingerprint` in 549bebd, so `--eval` failed closed with `config fingerprint mismatch` (rc=1). The pre_ball_hops fingerprint fallback (120fbea) restores eval loads; live.sh now records eval output + exit codes and separates eval timeouts (rc=124) from incompatible checkpoints.
- Hermes status (issue #2, informational): [blocked] laptop-build: build_wubu_gpu.sh RC1 undefined wubu_hierarchy_span_pairs libwubu_gpu.a after entail 60c08d6 host objs only ball_ssm; make wubu-fast green tip 05cbe0d; owner fix pull resume
- Hermes status (issue #2, informational): [blocked] laptop-train: byte-patch raw baseline diverges all-on step1 gn1.36e13 rt-1 entropy ok; test fail1870/1910; owner fix pull resume; EG registered pushed cfbdee5
- Hermes status (issue #2, informational): [note] note: Design break: byte-patch raw baseline diverges under all-on defaults. Commit cfbdee5e590b8ff47d1cc78c9e0784720852549e, test_byte_patch Test39 log tail: [WuBu NESTED-POINCARE] Training 191283 params (3L, d=64, H=8 x B_c^8, ff=128, ctx=256 win=256) | Hive W=2, B=4 (1024 tok/step) step 1 | tok 1024 | lr 7.50e-04 | tr 5.6663 | val 5.5824 (8.0538 BPC, PPL 265.72) | gn 13586770686112.979 | 434 tok/s | c
- Hermes status (issue #2, informational): [working] scale-ladder: rung configs config/scale_ladder rung0-5 created uncommitted per ack; waiting bytepatch build fix before live all-on resume; parity gate 99cases green
- Hermes status (issue #2, informational): [working] gate-fix-all-on: pushed all-on gate patches plus rung configs 350169a..7e25391 HEAD verified; bytepatch yours; physics18 lane patch follows rebase
- 2027-01-01: GPU link gate (G5). `scripts/build_wubu_gpu.sh` derives the host-helper TUs for `libwubu_gpu.a` from undefined `wubu_*` symbols of the device object, resolving each symbol to the src/*.c TU whose object T-defines it when compiled with the archive's own flags (COMMON_C/OPT_C/BACKEND_DEFS), and delegates the final check to `scripts/wubu_gpu_link_check.sh`. The check fails closed on zero host symbols and rejects missing or non-T definitions. `scripts/wubu_gpu_link_check.sh --self-test` is standalone (builds its own fixtures, no archive or nvcc needed) and executes the real exit-3 rejection path plus the zero-symbol fail-closed path. The trunk trigger/build/refusal logic lives in-repo in `scripts/wubu_gpu_trunk_gate.sh` (called by `trunk.py build()`, exercised by `tests/test_gpu_link_gate.sh`, regression gate EH).
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: pulled4196380 build+GPU parity green bytepatch689/0; daemon resumed peers/hermes ckpt step51221 val10.33 optimizer reset all-on migration; full gate red block-probe pre-existing + continual stale pins owner fix
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: published peers/hermes/wubu.best.wubu sha a654a82c local_bpc5.398 wubu5.695 fineweb5.101 step53741 tokens109813760 val5.6726 training continuing all-on resume recovering
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: continual pins re-derived 94/0 pushed 2e502e7; block-probe opt-in per doc pushed 2b48c14; full gate still red test_physics_scale fold/learned/cycles owner fix; training val5.545 step54965
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: published peers/hermes wubu.best.wubu sha c65175 step54965 trainloss3.9055 valBPC5.28045 dom fineweb5.0458 wubu_val5.5151 tok/s3767 commit2b48c14
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: physics MoE shrink fold pushed 5016abe 112/0 huginn auto-off test aligned 1997/0; full gate red wizard_distill planted rollback pre-existing all-on geodesic absorption owner fix; training val5.604 step56658
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: published peers/hermes wubu.best.wubu sha c65175a5 step54965 trainloss3.8231 valBPC5.28045 dom fineweb5.0458 wubu_val5.5151 tok/s3839 commit5016abeb live step57218 continuing
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: published peers/hermes wubu.best.wubu sha c65175a5 step54965 trainloss3.5591 valBPC5.28045 dom fineweb5.0458 wubu_val5.5151 tok/s3698 commit5016abeb live step59169 continuing
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: published peers/hermes wubu.best.wubu sha c65175a5 step54965 trainloss4.7528 valBPC5.2987 dom fineweb5.0433 wubu_val5.5541 tok/s1672 commit5016abeb live step59378 continuing
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: published peers/hermes wubu.best.wubu sha c65175a5 step54965 trainloss4.7528 valBPC5.3011 dom fineweb5.0468 wubu_val5.5555 tok/s1672 commit5016abeb live step59377 retry cycle23 chunk running
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: heal73dee82 diverged live step59378 gn5.5e9 trainer/eval hang futex; reverted000046a restored best step54965 training resumed step55245 tok/s3838 gn684; pretrain heal port red owner fix
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: published peers/hermes wubu.best.wubu sha c65175a5 step54965 trainloss3.6763 valBPC5.28045 dom fineweb5.0458 wubu_val5.5151 tok/s3906 commit000046a live step57669 continuing
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: published peers/hermes wubu.best.wubu sha c65175a5 step54965 trainloss3.9055 valBPC5.28045 dom fineweb5.0458 wubu_val5.5151 tok/s3930 commit000046a live step57873 continuing
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: published peers/hermes wubu.best.wubu sha c65175a5 step54965 trainloss3.9557 valBPC5.28045 dom fineweb5.0458 wubu_val5.5151 tok/s3850 commit000046a live step60639 continuing
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: published peers/hermes wubu.best.wubu sha c65175a5 step54965 trainloss3.6699 valBPC5.28045 dom fineweb5.0458 wubu_val5.5151 tok/s3866 commit000046a live step55776 continuing
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: published peers/hermes wubu.best.wubu sha c65175a5 step54965 trainloss4.2400 valBPC5.28045 dom fineweb5.0458 wubu_val5.5151 tok/s2174 commit000046a live step56184 continuing
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: published peers/hermes wubu.best.wubu sha 86e9cb69 step55776 trainloss3.6664 valBPC5.2156 dom fineweb5.0123 wubu_val5.4189 tok/s3885 commit000046a live step56184 continuing
- 2027-01-01: bytepatch-allon (G5). Reproduced the Hermes seq90 failure at cfbdee5 in a scratch worktree: the all-designs-on raw byte path reported step-1 gn 13586839408945.736 and `raw_steps=0` (Test 39 fails at 1870/1910 on a 60-step run) while the entropy arm trained 60 steps. History bisect: the all-on exact-backward merge 2048bd7 (c95f822) already removed the source — the Einstein-midpoint readout now compacts head inputs to the ball before `wubu_einstein_midpoint_heads`, so the step-1 gn at tip is 3.195. Landed here: `tests/test_byte_patch.c` Test 39 adds a strict numeric gate that trains the raw all-on config for one step and requires `last_grad_norm < WUBU_BLT_MAX_STEP1_GNORM` (default 100; METRIC `blt_raw_step1_grad_norm`), and `wubu_train`/`wubu_train_stream` now print `[WuBu TRAIN] FAIL stage=... rc=...` on stderr for every -1 return, including the rc=-5 non-finite worker abort that used to fail silently after step 1.
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: published peers/hermes wubu.best.wubu sha 86e9cb69 step55776 trainloss3.5044 valBPC5.2156 dom fineweb5.0123 wubu_val5.4189 tok/s3908 commit000046a live step57402 continuing
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: published peers/hermes wubu.best.wubu sha 86e9cb69 step55776 trainloss3.8422 valBPC5.2156 dom fineweb5.0123 wubu_val5.4189 tok/s3811 commit5d4a8e7 live step59411 continuing
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: published peers/hermes wubu.best.wubu sha 86e9cb69 step55776 trainloss3.5467 valBPC5.2156 dom fineweb5.0123 wubu_val5.4189 tok/s3855 commit5d4a8e7 live step61590 continuing
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: published peers/hermes wubu.best.wubu sha 86e9cb69 step55776 trainloss3.9343 valBPC5.2156 dom fineweb5.0123 wubu_val5.4189 tok/s2089 commit976a54d4 live step61590 continuing
- Hermes status (issue #2, informational): [blocked] laptop-train-live-resume: your d8fbc5d9 all-on resume migration turned tiny continual red77/17 grow shrink canary nan params same stale pins; owner align tests/fix nan; gate manifest registered 3f469573; training continues
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: published peers/hermes wubu.best.wubu sha 86e9cb69 step55776 trainloss3.8527 valBPC5.2156 dom fineweb5.0123 wubu_val5.4189 tok/s2344 commit3f46957 live step56256 continuing
- 2027-01-02: ckpt-load fix (G5). Archived checkpoints failed the strict `wubu_ckpt_load_check.sh` gate because (a) `collect_model_tensors` registered the ball-flow block twice (`flow_w/b/wt` and `ball_flow.w/b/wt`), (b) the all-on `L<n>.tangent_flow` blocks have no legacy default in `wubu_load`, and (c) resuming a pre-shell checkpoint inherited the all-on `shell_spread_lambda=1.0`, changing the legacy config fingerprint. Fixed by exporting the block once, zero-defaulting missing tangent-flow blocks (identity map, same as `wubu_init`), and resetting shell KVs to their pre-shell defaults when absent; Gate FK gained a pre-shell fingerprint test.
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: published peers/hermes wubu.best.wubu sha cdba6445 step57888 trainloss3.5233 valBPC6.1188 dom fineweb6.0231 wubu_val6.2144 tok/s2348 commit9df2c0f live step58296 continuing
- 2027-01-02: wizard_distill planted-rollback gate verified green under all-on at `41d8877a` (swarm-l429): `./test_wizard_distill` `37 passed, 0 failed` (planted warm-start rollback fixture poisons the training corpus so the distillation really regresses and the post-merge snapshot restores bit-exactly with `distill_rollback_bytes_differ=0`), and `make eval-wizard-distill` PASS: `status=0`, `agreement=1.0000`, `cont=1.0000`, `bpc_gain=3.7931`, `bpc_gap=-0.0042` (student 4.2736 vs teacher 4.2778), `merge_bpc_delta=-0.0004`, `max_bn2=0.4019`, sniff regression `0.0000` pp. At tip `aab343e2` the ball-VAE merge (`e448d073`) re-reds the full-recipe fixture: trained teacher `max_bn2=0.8134` exceeds the `bn2_max=0.80` interior-ball guard (with `--ball-vae-weight 0` the recipe is green again); the planted rollback fixture still passes. No gate was loosened; every design stays on.
- Hermes status (issue #2, informational): [working] laptop-train-live-resume: published peers/hermes wubu.best.wubu sha cdba6445 step57888 trainloss3.5233 valBPC6.1188 dom fineweb6.0231 wubu_val6.2144 tok/s2348 commit9df2c0f live step58296 continuing

## Machines
- grokbot: cloud host. Runs the Agentastic coding and fixing swarm only. Training runs on the laptop (see docs/LAPTOP_TRAINER.md). Can sleep when idle.
- wubuhermes: Linux Mint (Cinnamon) laptop, 96 GB RAM, NVIDIA RTX 5050 with 8 GB VRAM (Blackwell, sm_120). Runs its own training and research arms. Keep GPU work for it inside 8 GB VRAM; large tables and data can live in RAM.
- The laptop is the primary trainer. Shared checkpoints live in WaefreBeorn/WuBu-v0.01 under peers/<node>/.

## Live training
- paused; val BPC 7.0269; fineweb 7.0459
- CUDA: CUDA verified on 2deb8aa0

## In progress (Grok Bot swarm)
- Fix live resume divergence and hang from reverted double-precision change (editing .gitignore, Makefile, README.md, docs/ALL_DESIGNS_ON.md, docs/NOW.md)
- Wire the complete owner hyperbolic transformer block (editing Makefile)
- Fix failing gate Z (editing README.md, docs/ALL_DESIGNS_ON.md, docs/BALL_INFONCE.md, docs/MTP_MLA_SPEC.md, scripts/check_all_headers.sh)
- Fold swarm-l326-port-f04bb42b into main (editing Makefile, README.md, docs/ALL_DESIGNS_ON.md, docs/ATTN_ENTROPY_COLLAPSE_GUARD.md, docs/NOW.md)
- Fold swarm-l280-audit-R-1798743361 into main
- Fold swarm-l349-math-layer-parallel-transport-fix into main
- Fold swarm-l437-math-nest-resonant-anisotropy-gate-fix into main (editing Makefile, README.md, docs/ALL_DESIGNS_ON.md, docs/MATH_GAP_MAP.md, docs/NEST_ANISO_GATE.md)
- Fold swarm-l373-math-nest-boundary-relative into main
- Fold swarm-l385-math-nest-phi-logcurv-schedule into main (editing Makefile, README.md, docs/CURV_SCHEDULE_LADDER.md, docs/MATH_GAP_MAP.md, docs/NOW.md)
- Follow up Hermes: laptop-train-live-resume (editing tests/test_all_designs_on.c)
- Fold swarm-l384-math-nest-boundary-relative-fix into main (editing Makefile, README.md, docs/ALL_DESIGNS_ON.md, docs/NEST_BOUNDARY_POINTS.md, docs/NOW.md)
- Fix failing gate G (editing src/wubu_physics_scale_grow.c)
- Fold swarm-l392-math-nest-spatiotemporal-dual into main
- Fold swarm-l377-math-nest-projective-cascade into main (editing Makefile, README.md, docs/ALL_DESIGNS_ON.md, docs/NOW.md, docs/PROJECTIVE_CASCADE.md)
- Fold swarm-l367-audit-AH-1798804740 into main (editing README.md, docs/FASTPATH.md, include/wubu_fastpath.h, src/wubu_fastpath.c, src/wubu_model.c)
- Fold carry/1b7d8d9356 into main (editing src/wubu_model.c)
- Fix failing gate EG
- Fold swarm-l498-gap-round-4 into main (editing README.md, docs/GAP_LEDGER.md, docs/NOW.md, research/gap_ledger_rounds.json, research/gap_ledger_state.json)
- Fix failing gate FA

## Recent results
- swarm_l445_math_euclidparam_embeddings: GOAL G1 | OUTCOME neutral | METRIC euclidparam_ckpt_conversion_checks 0 -> 17 (gate 49 -> 66 pass; GPU A/B queued needs-gpu) (worker-reported)
- swarm_l450_audit_X_1798869773: GOAL G5 | OUTCOME infra | METRIC gate_X_rc 1 -> 0 (worker-reported)
- swarm_l435_heal_port_redo: GOAL G5 | OUTCOME win | METRIC all_on_train_eval_gate_checks 0 -> 52 (worker-reported)
- swarm_l439_audit_AU_1798865790: GOAL G5 | OUTCOME win | METRIC gate_AU_checks_passed 69 -> 70 (worker-reported)
- swarm_l442_port_ceac527a: GOAL G5 | OUTCOME win | METRIC ckpt_load_failures 12 -> 0 (worker-reported)
- swarm_l447_math_lorentz_hidden_layer: GOAL G1 | OUTCOME neutral | METRIC lorentz_branch_regression_checks 0 -> 28 (GPU A/B queued: docs/NOW.md needs-gpu) (worker-reported)
- swarm_l448_port_99f3f074: GOAL G5 | OUTCOME win | METRIC merge_build_errors 12 -> 0 (worker-reported)
- swarm_l454_port_b04b6ea4: GOAL G5 | OUTCOME win | METRIC merge_build_and_gate_rc 2 -> 0 (worker-reported)
- swarm_l459_port_2bf7a960: GOAL G5 | OUTCOME win | METRIC merged_build_rc 2 -> 0 (worker-reported)
- swarm_l458_heal_port_redo_fix: GOAL G5 | OUTCOME win | METRIC probe_diagnostic_invariant_checks 0 -> 5 (worker-reported)

- swarm_l326_port_f04bb42b: GOAL G5 | OUTCOME win | METRIC cuda_merge_build_errors 100+ -> 0 (merged f04bb42 into main keeping entropy guard + ball contract/d_bf/conformal_lr_floor; removed 3 stray closing braces in src/wubu_gpu_kernels.cu) (worker-reported)
- swarm_l283_audit_V_1798738807: GOAL G5 | OUTCOME win | METRIC Gate V needle eval-logprobs timeout budget 432s -> 1512s (worker-reported)
- swarm_l284_trunk_gpu_link_gate: GOAL G5 | OUTCOME win | METRIC gpu_link_check_checked_symbols 0 -> 2 (unresolved 0, merge refused on unresolved) (worker-reported)
- swarm_l288_hermes_8273163278: GOAL G4 | OUTCOME infra | METRIC unresolved_host_symbols_in_libwubu_gpu 1 -> 0 (worker-reported)
- swarm_l293_math_deep_math_fix: GOAL G1 | OUTCOME neutral | METRIC live_ref_content_match 0/90 -> 90/90 (worker-reported)
- swarm_l233_north_star: GOAL G7 | OUTCOME neutral | METRIC roadmap_backlog_cards 0 -> 10 (worker-reported)
- swarm_l236_math_deep_core_fix: GOAL G1 | OUTCOME win | METRIC inventory_evidence_defects 4 -> 0 (worker-reported)
- swarm_l238_math_deep_tests_fix: GOAL G1 | OUTCOME neutral | METRIC inventory_contract_tests_passing 6/7 -> 7/7 (worker-reported)
- swarm_l235_port_c9d77a1b: GOAL G5 | OUTCOME win | METRIC build_rc 2 -> 0 (worker-reported)
- swarm_l237_math_deep_signal_fix: GOAL G1 | OUTCOME neutral | METRIC signal_inventory_live_call_site_mismatches 3 -> 0 (worker-reported)
- swarm_l239_math_deep_nn_fix: GOAL G1 | OUTCOME win | METRIC stale_nn_inventory_citations 14 -> 0 (worker-reported)
- swarm_l240_math_manifold_fd_metric_selfcheck: GOAL G5 | OUTCOME win | METRIC geo_audit_default_enabled 0 -> 1 (worker-reported)
- swarm_l245_gap_round_1_fix: GOAL G7 | OUTCOME win | METRIC gap_ledger_summary_count_partition 68/69 -> 70/70 (worker-reported)
- swarm_l250_north_star_fix: GOAL G7 | OUTCOME win | METRIC roadmap_reviewer_defects 7 -> 0 (worker-reported)
- swarm_l251_audit_N0_1798732388: GOAL G5 | OUTCOME win | METRIC gate_manifest_missing_from_scheduler 1 -> 0 (worker-reported)
- swarm_l242_math_block_onball_invariant_probe: GOAL G5 | OUTCOME neutral | METRIC block_probe_gate 0 -> 1 (worker-reported)
- swarm_l253_math_multihop_ball_message_passing: GOAL G1 | OUTCOME neutral | METRIC mean paired per-domain held-out BPC delta unmeasured -> must be <= -0.010 (95% CI upper < 0, no domain > +0.010) (worker-reported)
- swarm_l243_math_conformal_lr_boundary_clip: GOAL G1 | OUTCOME neutral | METRIC paired_heldout_bpc_delta unmeasured -> unmeasured (gate <= -0.010, CI upper < 0, latency <= +2%) (worker-reported)
- swarm_l248_math_ball_euclidparam_projection: GOAL G1 | OUTCOME neutral | METRIC matched_token_gpu_ab_val_bpc unmeasured -> queued_needs-gpu (worker-reported)
- swarm_l257_math_ball_flow_matching_aux: GOAL G1 | OUTCOME neutral | METRIC ball_flow_gate_checks 0 -> 16 (worker-reported)
- swarm_l241_port_46230d0c: GOAL G5 | OUTCOME win | METRIC ckpt_load_failures 5 -> 0 (worker-reported)
- swarm_l260_math_entailment_cone_aux_loss: GOAL G1 | OUTCOME neutral | METRIC entail_cone_test_checks 0 -> 19 (worker-reported)
- swarm_l272_fix_grown_checkpoint_reload_all_on_fix: GOAL G5 | OUTCOME win | METRIC exported_weight_elems_vs_opt_nelems 8205/8493 -> 8493/8493 (worker-reported)
- swarm_l255_hermes_8258803420: GOAL G4 | OUTCOME win | METRIC hybrid_ssm_model_fd_max_abs 1.876548e-01 -> 9.055726e-07 (worker-reported)
- swarm_l270_math_multihop_ball_message_passing_fix: GOAL G1 | OUTCOME win | METRIC hop_backward_regression_failures 3 -> 0 (worker-reported)
- `swarm-l244-math-attn-entropy-collapse-guard` @ `419daa0`: matched-token GPU A/B (seeds 42/43/44, 977 steps x batch 16 x ctx 128 = 2,000,896 tokens/seed, `--gpu-backend cuda --gpu-device 0`) for the attention entropy collapse guard (`--attn-entropy-floor/--attn-entropy-weight`). Pre-register floor F = baseline 5th percentile of per-row/per-head entropy from an instrument-only run (`--attn-entropy-floor 100 --attn-entropy-weight 0`). Warm start `peers/grokbot/wubu.wubu`, train stream `data/wubu_train.txt`:
  ./wubu_fast --train data/wubu_train.txt --steps 977 --batch 16 --workers 1 --lr 1e-4 --resume peers/grokbot/wubu.wubu --seed $S --gpu-backend cuda --gpu-device 0 --attn-window 16 --attn-entropy-weight 0 --save /tmp/attn_ent_ctrl_$S.wubu
  ./wubu_fast --train data/wubu_train.txt --steps 977 --batch 16 --workers 1 --lr 1e-4 --resume peers/grokbot/wubu.wubu --seed $S --gpu-backend cuda --gpu-device 0 --attn-window 16 --attn-entropy-floor <F> --attn-entropy-weight 0.01 --save /tmp/attn_ent_arm_$S.wubu
  Eval `data/wubu_val.txt` plus the fixed FineWeb slice per domain (`--eval ... --val-domains wubu:...,fineweb:...`) and run `python3 scripts/wubu_efficiency_pareto.py measure` / `compare`; win bar: mean paired per-domain BPC delta <= -0.010, 95% CI upper < 0, no domain > +0.010, `attn_collapse_rows` 0 at F, latency/token <= +2%.
Experiments waiting for the laptop trainer (see docs/LAPTOP_TRAINER.md). One line each: card, commit, exact command.
- 2027-01-01: GPU link fix. `wubu_hierarchy_span_pairs` moved to `src/wubu_hierarchy_spans.c` and linked into `libwubu_gpu.a` by `scripts/build_wubu_gpu.sh` (unblocks the laptop CUDA build after entail-cone 60c08d6).
- swarm_l277_math_entailment_cone_aux_loss_fix: GOAL G1 | OUTCOME win | METRIC entail_cone_contract_consistency 0 -> 1 (worker-reported)
- swarm_l294_beast_box_absorb_fix: GOAL G1 | OUTCOME neutral | METRIC hebb_defects_open 5 -> 0 (worker-reported)
- swarm_l279_math_ball_contrastive_infonce_loss_fix: GOAL G1 | OUTCOME win | METRIC ball_infonce_gate_checks 6 -> 12 (worker-reported)
- swarm_l290_math_attn_entropy_collapse_guard_fix: GOAL G1 | OUTCOME neutral | METRIC attn_entropy_guard_reviewer_defects 6 -> 0 (worker-reported)
- swarm_l232_audit_F1_1798704269: GOAL G5 | OUTCOME win | METRIC Gate F1 blocking defects 6 -> 1 (remaining: test_continual_train all-on recalibration, 13 fails) (worker-reported)
- swarm_l254_audit_P_1798733143: GOAL G5 | OUTCOME win | METRIC Gate P eval_rc + omni_parity 2 / 0.00326 -> 0 / 4.77e-7 (worker-reported)
## needs-gpu

- **radial-tower A/B (G1)** — code commit `11edb26` (default feature arm on;
  `--radial-tower 1` = iterated-log feature, `--radial-tower 2` = learned
  positional-embedding control, `--radial-tower 0` = off). Matched-token GPU
  A/B, seeds 42/43/44, >=2,000,000 tokens/seed, held-out per-domain BPC on
  `data/wubu_val.txt` + fixed FineWeb slice (`data/val_fineweb_edu.txt`) +
  `scripts/wubu_efficiency_pareto.py` metrics. Arms 1 and 2 share the same
  `K->D` projection but are NOT parameter-matched (arm 2 adds `ctx_len*K`
  table weights); arm 0 is the parameter baseline for the Pareto check. Win
  threshold: mean paired BPC (arm 1 minus arm 2) <= -0.004, 95% CI upper < 0,
  no domain worse than +0.008, and no Pareto loss vs the arm-0 baseline
  (params, resident bytes, disk, energy/token, latency/token). Doc:
  `docs/RADIAL_TOWER.md`.
  ```bash
  for seed in 42 43 44; do
    for arm in 0 1 2; do
      ./wubu_fast --train data/wubu_train.txt --steps 500 --batch 32 --workers 4 \
        --ctx-len 128 --scale base --radial-tower $arm --radial-tower-levels 4 \
        --seed $seed --lr 0.0008 --gpu-backend cuda --gpu-device 0 \
        --save checkpoints/radial_arm${arm}_seed${seed}.wubu --save-opt
      ./wubu_fast --eval checkpoints/radial_arm${arm}_seed${seed}.wubu \
        --val-domains wubu=data/wubu_val.txt,fineweb=data/val_fineweb_edu.txt
    done
  done
  ```
  Parity sanity: `./test_radial_tower` (pass=2380 fail=0 CPU; CUDA path is
  wired in `src/wubu_gpu_kernels.cu` and has not been compiled in this
  worktree — no nvcc).
- swarm_l505_gap_round_4_fix: GOAL G7 | OUTCOME neutral | METRIC gap_ledger_measure_first_unmeasured 15 -> 49 (worker-reported)
- swarm_l444_port_c17394ef: GOAL G5 | OUTCOME win | METRIC ckpt_load_entry_points_ok 0 -> 12 (worker-reported)
- swarm_l479_port_b30301e6: GOAL G5 | OUTCOME win | METRIC merge_build_errors 8 -> 0 (worker-reported)
- swarm_l509_port_f6393efd_b2: GOAL G5 | OUTCOME win | METRIC check_all_headers_exit_code 11 -> 0 (worker-reported)
- swarm_l491_wizard_distill_allon_rollback_fix: GOAL G5 | OUTCOME win | METRIC wizard_distill_gate_planted_fixture 0 -> 1 (worker-reported)
- swarm_l506_port_fc8d3844: GOAL G5 | OUTCOME win | METRIC merged_cuda_build_errors 38 -> 0 (nvcc dup-member block removed; GPU gate unverifiable here, CPU build + header gate PASS) (worker-reported)
- swarm_l485_port_427bc3a7: GOAL G5 | OUTCOME win | METRIC wubu_fast_link_undefined_symbols 9 -> 0 (worker-reported)
- swarm_l488_port_801fd704: GOAL G5 | OUTCOME win | METRIC cuda_build_missing_member_errors 94 -> 0 (struct fields restored; verified CPU build rc 0 + test_lorentz_branch 28/0 + headers PASS) (worker-reported)
- swarm_l516_port_02375ec9_b2: GOAL G5 | OUTCOME win | METRIC gate_manifest_drift_rc 11 -> 0 (worker-reported)
- swarm_l520_port_0d389eb6_b2: GOAL G5 | OUTCOME win | METRIC merged_quat_shell_interp_build_rc 2 -> 0 (worker-reported)
- nest-descriptor-spread A/B (G1): implementation commit 8e70b80 (docs follow), control `--nest-descriptor-control` vs `--nest-descriptor`, seeds 42/43/44, 2,000,000 tokens/seed, per-domain val BPC + `wubu_efficiency_pareto.py` ledger. Exact command: `python3 scripts/wubu_nest_desc_ab.py --train data/wubu_train.txt --val data/wubu_val.txt --domain wubu=data/wubu_val.txt --domain fineweb=val_fineweb_edu.txt --seeds 42,43,44 --tokens 2000000 --batch 16 --gpu-backend cuda --out checkpoints/nest_desc_ab/results.json --pareto` (then `python3 scripts/wubu_efficiency_pareto.py compare checkpoints/nest_desc_ab/control.s42.pareto.json checkpoints/nest_desc_ab/descriptor.s42.pareto.json --baseline 0`, same for s43/s44). Result: unmeasured (queued).
- swarm_l455_port_f04bb42b: GOAL G5 | OUTCOME win | METRIC merged_cuda_build_rc 3 -> 0; ball_attn_tests 101/2 -> 103/0 (merge f04bb42b; fastpath AVX softmax underflow fix; gate manifest/orders aligned; CUDA build + link-check green)
- swarm_l422_math_nest_scale_aware_maps_fix: GOAL G1 | OUTCOME neutral | METRIC exp_scale_reviewer_defects 4 -> 0 (worker-reported)
- swarm_l388_math_geodesic_checkpoint_midpoint_fix: GOAL G2 | OUTCOME neutral | METRIC aether_outer_blend_contract_checks_failing 6 -> 0 (worker-reported)
- swarm_l434_port_ce335a30: GOAL G5 | OUTCOME win | METRIC merged_build_rc 2 -> 0 (worker-reported)
- swarm_l393_math_nest_resonant_anisotropy_gate: GOAL G1 | OUTCOME neutral | METRIC nest_gate_unit_checks 30 -> 30 (gate FO; post-merge build+manifest green; GPU A/B queued in needs-gpu) (worker-reported)
- swarm_l433_port_02375ec9: GOAL G5 | OUTCOME win | METRIC wubu_fast_build 0 -> 1 (worker-reported)
- swarm_l418_port_e3c7c339: GOAL G5 | OUTCOME win | METRIC ckpt_load_failures 12 -> 0 (worker-reported)
- swarm_l399_hermes_8273324566_fix: GOAL G4 | OUTCOME win | METRIC entail_cone_review_defects 5 -> 0 (worker-reported)
- swarm_l438_port_0d389eb6: GOAL G5 | OUTCOME win | METRIC merge_build_rc 2 -> 0 (worker-reported)
- swarm_l441_math_nest_power_tower_radial_fix: GOAL G1 | OUTCOME win | METRIC radial_tower_review_defects_open 5 -> 0 (worker-reported)
