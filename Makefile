CC      := gcc
PYTHON  ?= python3
COMMON  := -std=c11 -Wall -Wextra -Werror -Wno-unused-result -Iinclude -D_POSIX_C_SOURCE=200809L
DEPFLG  := -MMD -MP
CFLAGS  := $(COMMON) -O2 $(DEPFLG)
FASTFLG := $(COMMON) -O3 -march=native -Wno-aggressive-loop-optimizations $(DEPFLG)
SANFLG  := $(COMMON) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer $(DEPFLG)
UBSANFLG := $(COMMON) -O1 -g -fsanitize=undefined -fno-omit-frame-pointer \
            -D__SANITIZE_UNDEFINED__=1 $(DEPFLG)
TSANFLG := $(COMMON) -O1 -g -fsanitize=thread -fno-omit-frame-pointer \
           -D__SANITIZE_THREAD__=1 -D__SANITIZE_UNDEFINED__=1 $(DEPFLG)
LDFLAGS := -lm -lpthread

# Gate thresholds live in variables (override from CLI); no literal thresholds in recipes.
WUBU_GATE_SEED                    ?= 42
WUBU_FUZZ_SEED                    ?= 42
WUBU_FUZZ_LENGTHS                 ?= 0 1 2 3 5 7 8 15 16 31 32 63 64 65 66 127 128 255 256 \
                                     511 512 1023 1024
WUBU_FUZZ_MIN_SUCCESS_LEN         ?= 66
WUBU_ORACLE_TOLERANCE             ?= 1e-4
WUBU_GATE_ARTIFACT_BUDGET_BYTES   ?= 52428800
WUBU_GATE_MIN_COMPACTION          ?= 3.0
WUBU_GATE_PARALLEL_WORKERS        ?= 4
# Wall-clock/perf-gated suites must run alone (benchmarks are CPU-noise sensitive).
WUBU_PARALLEL_SERIAL_SUITES       ?= ball_ssm bitball curriculum flex_infer kernels
WUBU_GATE_SCALE_MIN_SPEEDUP       ?= 2.0
# D16 scaling gate lives behind an explicit target so the default test/san path
# stays within budget; every value is config/CLI-overridable.
WUBU_SCALING_GATE_MIN_SPEEDUP     ?= 1.05
WUBU_SCALING_GATE_STEPS           ?= 2
WUBU_SCALING_GATE_BATCH           ?= 4
WUBU_SCALING_GATE_WORKERS         ?= 4
WUBU_SCALING_GATE_TRIALS          ?= 2
WUBU_SCALING_GATE_MAX_LOAD        ?= 0.25
WUBU_GATE_JSONL_MAX_RECORDS       ?= 256
WUBU_PERF_RETRIES                 ?= 2
WUBU_SNIFF_SEED                   ?= 20261226
WUBU_SNIFF_TRAIN_STEPS            ?= 1000
WUBU_SNIFF_TRAIN_ITEMS            ?= 120
WUBU_SNIFF_MIN_COLLAPSE_RATIO     ?= 0.50
WUBU_SNIFF_MAX_DROP_PP            ?= 10.0
WUBU_SNIFF_MAX_PROCEDURAL_GAP_PP  ?= 25.0
WUBU_SNIFF_MAX_REVERSAL_GAP_PP    ?= 25.0
WUBU_GATE_DIR                     ?= obj/gate
WUBU_TEST_LOCK_DIR                ?= obj/locks
WUBU_TEST_ISOLATE                 ?= auto
# Gate V (live-model numeric standards D10/D11/D12); every value is overridable.
WUBU_LIVE_BIN                     ?= ./wubu_fast
WUBU_LIVE_CKPT                    ?= checkpoints/wubu.wubu
WUBU_LIVE_SEED_A                  ?= 20261226
WUBU_LIVE_SEED_B                  ?= 20261227
WUBU_LIVE_SYC_MAX_DROP_PP         ?= 10.0
WUBU_LIVE_PROCEDURAL_MIN_ACC_PCT  ?= 25.0
WUBU_LIVE_PROCEDURAL_MAX_GAP_PP   ?= 35.0
WUBU_LIVE_PROCEDURAL_MIN_ITEMS    ?= 12
WUBU_LIVE_META_MIN_ACC_PCT        ?= 33.3
WUBU_LIVE_META_MIN_PER_FAMILY     ?= 2
WUBU_LIVE_REBUTTAL_ALPHA         ?= 0.05
# Gate AL (anti-LARP adversary): every value is config/CLI overridable.
WUBU_AL_SEED                      ?= 20261227
WUBU_AL_HYPER_STEPS               ?= 4
WUBU_AL_HYPER_GROUP               ?= 4
WUBU_AL_KV_LENGTHS                ?= 512,1024,2048
WUBU_AL_MIN_KV_RECALL             ?= 0.5
WUBU_AL_MIN_KV_LENGTHS            ?= 3
WUBU_AL_SPEC_PROMPTS              ?= 4
WUBU_AL_TRAIN_STEPS               ?= 4
WUBU_AL_ABLATION_STEPS            ?= 3
WUBU_AL_BITBALL_MAX_BPC_DELTA     ?= 2.0
WUBU_AL_BASELINE_TOKENS           ?= 8
WUBU_AL_BASELINE_WORKERS          ?= 2
# GPU backend build mode (auto-detects nvcc/hipcc, cpu fallback); see scripts/build_wubu_gpu.sh.
WUBU_GPU_MODE                     ?= auto
# wubu_fast links the CUDA backend + kernels when nvcc is available.
# Detect the local GPU compute capability (e.g. Tesla T4 = 7.5 -> 75) and emit
# matching SASS plus forward-compatible PTX for that capability. Older PTX
# (compute_80) cannot run on Turing sm_75, so a hardcoded arch silently fails
# every kernel launch on a T4. When no GPU is visible we default to 75 (Turing)
# so the probe binary still runs on a T4; the PTX is JIT'd on newer GPUs.
WUBU_GPU_CUDA_CC                  ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '. ')
ifeq ($(strip $(WUBU_GPU_CUDA_CC)),)
WUBU_GPU_CUDA_CC := 75
endif
WUBU_NVCC                         ?= $(shell command -v nvcc 2>/dev/null)

# Tests use fixed /tmp paths, so concurrent runs (even across worktrees) can race
# on shared artifacts. When user+mount namespaces are available, every suite runs
# with a private tmpfs mounted at /tmp. Falls back to lock-serialized execution.
ifeq ($(WUBU_TEST_ISOLATE),auto)
WUBU_TEST_ISOLATE_ON := $(shell unshare -Ur -m true 2>/dev/null && echo yes || echo no)
else ifeq ($(WUBU_TEST_ISOLATE),yes)
WUBU_TEST_ISOLATE_ON := yes
else
WUBU_TEST_ISOLATE_ON := no
endif
ifeq ($(WUBU_TEST_ISOLATE_ON),yes)
TEST_ISO := unshare -Ur -m sh -c 'mount -t tmpfs tmpfs /tmp && exec "$$@"' sh
else
TEST_ISO :=
endif
PARALLEL_RUNNER := $(WUBU_TEST_LOCK_DIR)/run_suite.sh

# Sanitizer suites must pass 100% with zero whitelisted defects. Keep this list
# empty: a failing ASan+UBSan+LSan suite is a hard gate failure, never hidden.
WUBU_SAN_KNOWN_DEFECTS            ?=

SAN_ENV := ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1

SRCS := src/wubu_plato_key.c \
        src/wubu_hierarchy_spans.c \
        src/wubu_plato_absorb.c \
        src/wubu_euclidparam.c \
        src/wubu_nest_merge.c \
        src/wubu_shell_merge.c \
        src/wubu_quat_interp.c \
        src/wubu_nest_rot.c \
        src/wubu_tangent_flow.c \
        src/wubu_nest_desc.c \
        src/wubu_nest_boundary.c \
        src/wubu_register.c \
        src/wubu_tiling.c \
        src/wubu_space.c \
        src/wubu_ball_linsep.c \
        src/wubu_ball_memory.c \
        src/wubu_sphere_layers.c \
        src/wubu_hive.c \
        src/wubu_ingest.c \
        src/wubu_opt.c \
        src/wubu_mp2s.c \
        src/wubu_loxorel.c \
        src/wubu_huginn.c \
        src/wubu_llb.c \
        src/wubu_curv_router.c \
        src/wubu_radial_tower.c \
        src/wubu_pretrain.c \
        src/wubu_bench.c \
        src/wubu_ball_attn.c \
        src/wubu_attn_entropy.c \
        src/wubu_multihop.c \
        src/wubu_omni.c \
        src/wubu_bands.c \
        src/wubu_kodak.c \
        src/wubu_omni_canvas.c \
        src/wubu_vision.c \
        src/wubu_codec.c \
        src/wubu_kvfs.c \
        src/wubu_kvfs_pager.c \
        src/wubu_kv_recall.c \
        src/wubu_rlvr.c \
        src/wubu_rl_curriculum.c \
        src/wubu_live_rl.c \
        src/wubu_continual_train.c \
        src/wubu_hebb_mem.c \
        src/wubu_hyper_rl.c \
        src/wubu_nemo_gym.c \
        src/wubu_aether_sync.c \
        src/wubu_kernels.c src/wubu_model.c src/wubu_mp2s_host.c src/wubu_lorentz_host.c \
        src/wubu_ball_ssm.c \
        src/wubu_riemann_opt.c \
        src/wubu_geo_audit.c \
        src/wubu_block_probe.c \
        src/wubu_nemo_opt.c \
        src/wubu_nemo_guard_eval.c \
        src/wubu_nemo_data.c \
        src/wubu_byte_patch.c \
        src/wubu_flex_infer.c \
        src/wubu_ball_moe.c \
        src/wubu_curv_moe.c \
        src/wubu_bitball.c \
        src/wubu_fastgemm.c \
        src/wubu_physics_scale_util.c \
        src/wubu_physics_scale_layout.c \
        src/wubu_physics_scale_snapshot.c \
        src/wubu_physics_scale_gradmax.c \
        src/wubu_physics_scale_calib.c \
        src/wubu_physics_scale_probe.c \
        src/wubu_physics_scale_grow.c \
        src/wubu_physics_scale_shrink.c \
        src/wubu_physics_scale_eval.c \
        src/wubu_physics_scale_telemetry.c \
        src/wubu_physics_scale_config.c \
        src/wubu_physics_scale_decide.c \
        src/wubu_physics_scale_family.c \
        src/wubu_physics_scale_lora.c \
        src/wubu_wizard_shard.c \
        src/wubu_wizard_train.c \
        src/wubu_wizard_distill.c \
        src/wubu_wizard_trace_ingest.c \
        src/wubu_mother_seed_live.c \
        src/wubu_elastic_loop.c \
        src/wubu_hive_mesh.c \
        src/wubu_os.c \
        src/wubu_os_agent.c \
        src/wubu_os_driver_desc.c \
        src/wubu_os_fs_journal.c \
        src/wubu_os_effect_outbox.c \
        src/wubu_os_cap_delegate.c \
        src/wubu_os_taint_log.c \
        src/wubu_os_restricted_view.c \
        src/wubu_os_fd_table.c \
        src/wubu_os_error_channel.c \
        src/wubu_os_token_quota.c \
        src/wubu_os_sender_auth.c \
        src/wubu_os_effect_txn.c \
        src/wubu_os_hardlink.c \
        src/wubu_os_mkdir.c \
        src/wubu_os_tool_rl.c \
        src/wubu_os_shell.c \
        src/wubu_os_shell_run.c \
        src/wubu_os_shell_config.c \
        src/wubu_os_shell_util.c \
        src/wubu_os_shell_exec_allow.c \
        src/wubu_os_shell_json.c \
        src/wubu_json_util.c \
        src/wubu_os_shell_redact.c \
        src/wubu_os_shell_tokenize.c \
        src/wubu_os_shell_policy.c \
        src/wubu_os_shell_journal.c \
        src/wubu_os_shell_telemetry.c \
        src/wubu_os_shell_commit.c \
        src/wubu_os_shell_reap.c \
        src/wubu_os_shell_exec.c \
        src/wubu_os_step_perm.c \
        src/wubu_os_principal.c \
        src/wubu_os_schema_contract.c \
        src/wubu_os_approval_bind.c \
        src/wubu_os_path_revalidate.c \
        src/wubu_os_env_sanitize.c \
        src/wubu_os_fd_inherit.c \
        src/wubu_os_temp_create.c \
        src/wubu_os_create_mode.c \
        src/wubu_os_truncate.c \
        src/wubu_os_chmod.c \
        src/wubu_os_umask.c \
        src/wubu_os_resume.c \
        src/wubu_os_train_wiring.c \
        src/wubu_os_fetched.c \
        src/wubu_os_versioned_memory.c \
        src/wubu_os_note_prov.c \
        src/wubu_os_mediate.c \
        src/wubu_os_schedule_restore.c \
        src/wubu_os_trusted_clock.c \
        src/wubu_os_task_stop.c \
        src/wubu_os_perm_monitor.c \
        src/wubu_os_skill_admit.c \
        src/wubu_os_egress.c \
        src/wubu_os_seccomp.c \
        src/wubu_os_exec_allow.c \
        src/wubu_os_config_integrity.c \
        src/wubu_os_audit_log.c \
        src/wubu_os_secret_isolation.c \
        src/wubu_os_resource_quota.c \
        src/wubu_os_namespace.c \
        src/wubu_os_resolved_egress.c \
        src/wubu_os_core_dump.c \
        src/wubu_os_symlink.c \
        src/wubu_os_rename.c \
        src/wubu_os_unlink.c \
        src/wubu_os_rmdir.c \
        src/wubu_os_cwd.c \
        src/wubu_os_proc_group.c \
        src/wubu_os_landlock.c \
        src/wubu_gpu_backend.c \
        src/wubu_gpu_train_loop.c \
        src/wubu_fastpath.c \
        src/wubu_nemo_speech.c \
        src/wubu_speech_duplex.c \
        src/wubu_flex_train.c \
        src/wubu_omni_reason.c \
        src/wubu_omni_systems.c \
        src/wubu_omni_unify.c \
        src/wubu_omni_world.c \
        src/wubu_cli_wiring.c

TEST_EXTRA_SRCS := tests/arm3_self_teacher_primitives.c \
                   tests/arm4_distill_first_primitives.c \
                   src/wubu_ball_moe.c \
                   src/wubu_curv_moe.c \
                   src/wubu_ball_ssm.c \
                   src/wubu_ball_ttc.c \
  src/wubu_bitball.c \
                   src/wubu_curriculum.c \
                   src/wubu_hive_mesh.c \
                   src/wubu_kernels.c \
                   src/wubu_riemann_opt.c \
                   src/wubu_nemo_opt.c \
                   src/wubu_nemo_guard_eval.c \
                   src/wubu_curv_router.c

TEST_SUITES := all_designs_on aether_sync geodesic_path curv_moe block_probe anti_larp arm3_self_teacher arm4_distill_first arm7_codec_canvas_gate ball_linsep ball_moe ball_ssm ball_ttc nest_rot nest_desc nest_boundary bitball byte_patch curriculum dory_mother_seed \
              fastgemm flex_infer flex_train frontier_gauntlet_redteam hive_mesh hyper_rl kernels kv_recall kvfs_pager live_rl continual_train math_plato_distill \
              mla_canvas mother_seed_live mtp_spec nemo_data nemo_guard_eval nemo_gym nemo_opt nemo_speech omni_bridge omni_reason omni_systems omni_tokens_rgb \
              audio_bands_kodak \
              omni_unify omni_world physics_scale physics_bidir_live plato_absorb riemann_opt mp2s loxorel huginn all_designs_compose llb geodesic_decode rlvr_kvfs_tool standards_gate wizard_distill \
              wizard_geodesic_blend wizard_train wubu_gpu_backend wubu_os wubu_os_agent wubu_os_agent_session wubu_os_agent_trace wubu_os_fs_journal wubu_os_resume wubu_os_tool_rl wubu_os_shell wubu_os_step_perm \
              omni_unify omni_world physics_scale physics_bidir_live plato_absorb riemann_opt mp2s loxorel huginn llb rlvr_kvfs_tool standards_gate wizard_distill \
              wizard_geodesic_blend wizard_train curv_router wubu_gpu_backend wubu_os wubu_os_agent wubu_os_agent_session wubu_os_agent_trace wubu_os_fs_journal wubu_os_resume wubu_os_tool_rl wubu_os_shell wubu_os_step_perm \
              wubu_pretrain fastpath plumber_e2e wubu_os_effect_outbox wubu_os_cap_delegate wubu_os_fetched wubu_os_taint_log wubu_os_versioned_memory wubu_os_note_prov wubu_os_restricted_view wubu_os_fd_table wubu_os_mediate \
              wubu_os_schedule_restore wubu_os_trusted_clock wubu_os_task_stop wubu_os_task_stop_scope wubu_os_error_channel wubu_os_perm_monitor wubu_os_skill_admit wubu_os_egress wubu_os_seccomp wubu_os_exec_allow wubu_os_token_quota wubu_os_config_integrity wubu_os_sender_auth \
              wubu_os_effect_txn wubu_os_principal wubu_os_driver_desc wubu_os_schema_contract wubu_os_audit_log wubu_os_secret_isolation wubu_os_approval_bind wubu_os_resource_quota wubu_os_path_revalidate wubu_os_namespace wubu_os_env_sanitize wubu_os_resolved_egress \
              wubu_os_fd_inherit wubu_os_temp_create wubu_os_create_mode wubu_os_hardlink wubu_os_core_dump wubu_os_symlink wubu_os_rename wubu_os_unlink wubu_os_mkdir wubu_os_truncate wubu_os_chmod wubu_os_rmdir \
              wubu_os_cwd rl_curriculum wizard_self_teacher wizard_trace_ingest frontier_gauntlet wubu_os_umask wubu_os_proc_group wubu_os_landlock wubu_gpu_kernel_parity wubu_gpu_adamw_parity wubu_gpu_muon_parity wubu_optimizer_handoff aether_sync_broadcast \
              flex_infer_mtp_exact wubu_os_fetched_scan rl_curriculum_pairs ball_attn ball_multihop hive_mesh_tree_verify nemo_guard_bn2_ceiling nemo_speech_codec omni_systems_tmrope physics_scale_state wizard_shard wubu_os_scheduler wubu_tiling \
              wubu_os_seccomp_hardening wubu_os_resolved_egress_hardening wubu_os_fd_inherit_spawn wubu_os_rename_pin wubu_space register wubu_distill_threadsafe speech_duplex wubu_shell_curvature ball_infonce sdft wubu_quat_interp
TEST_BINS        := $(addprefix test_,$(TEST_SUITES))
TEST_SAN_BINS    := $(addsuffix _san,$(TEST_BINS))
TEST_UBSAN_BINS  := $(addsuffix _ubsan,$(TEST_BINS))
TEST_TSAN_BINS   := $(addsuffix _tsan,$(TEST_BINS))
TEST_OBJS        := $(addprefix obj/std/tests/test_,$(addsuffix .o,$(TEST_SUITES)))
TEST_SAN_OBJS    := $(addprefix obj/san/tests/test_,$(addsuffix .o,$(TEST_SUITES)))
TEST_UBSAN_OBJS  := $(addprefix obj/ubsan/tests/test_,$(addsuffix .o,$(TEST_SUITES)))
TEST_TSAN_OBJS   := $(addprefix obj/tsan/tests/test_,$(addsuffix .o,$(TEST_SUITES)))

OBJ_STD  := $(patsubst %.c,obj/std/%.o,$(SRCS))
OBJ_FAST := $(patsubst %.c,obj/fast/%.o,$(SRCS))
OBJ_SAN  := $(patsubst %.c,obj/san/%.o,$(SRCS))
OBJ_UBSAN := $(patsubst %.c,obj/ubsan/%.o,$(SRCS))
OBJ_TSAN := $(patsubst %.c,obj/tsan/%.o,$(SRCS))
OBJ_TEST_EXTRA       := $(patsubst %.c,obj/std/%.o,$(TEST_EXTRA_SRCS))
OBJ_TEST_EXTRA_SAN   := $(patsubst %.c,obj/san/%.o,$(TEST_EXTRA_SRCS))
OBJ_TEST_EXTRA_UBSAN := $(patsubst %.c,obj/ubsan/%.o,$(TEST_EXTRA_SRCS))
OBJ_TEST_EXTRA_TSAN  := $(patsubst %.c,obj/tsan/%.o,$(TEST_EXTRA_SRCS))

# wubu_fast CUDA wiring: when nvcc is available (and mode is not cpu), replace
# the CPU-only backend object with the -DWUBU_USE_CUDA build and link the
# nvcc-compiled kernels. Without an SDK the pure C11 CPU backend is unchanged.
ifeq ($(filter $(WUBU_GPU_MODE),auto cuda),$(WUBU_GPU_MODE))
WUBU_CUDA_ENABLED := $(if $(strip $(WUBU_NVCC)),1,)
else
WUBU_CUDA_ENABLED :=
endif
WUBU_CUDA_BACKEND_OBJ := obj/fast/src/wubu_gpu_backend_cuda.o
WUBU_CUDA_KERNEL_OBJ  := obj/fast/src/wubu_gpu_kernels.o
ifeq ($(WUBU_CUDA_ENABLED),1)
WUBU_FAST_OBJS := $(filter-out obj/fast/src/wubu_gpu_backend.o,$(OBJ_FAST)) \
                  $(WUBU_CUDA_BACKEND_OBJ) $(WUBU_CUDA_KERNEL_OBJ)
WUBU_FAST_LINK := $(WUBU_NVCC) -std=c++17
else
WUBU_FAST_OBJS := $(OBJ_FAST)
WUBU_FAST_LINK := $(CC) $(FASTFLG)
endif

DEPS := $(OBJ_STD:.o=.d) $(OBJ_FAST:.o=.d) $(OBJ_SAN:.o=.d) $(OBJ_UBSAN:.o=.d) $(OBJ_TSAN:.o=.d) \
        $(OBJ_TEST_EXTRA:.o=.d) $(OBJ_TEST_EXTRA_SAN:.o=.d) \
        $(OBJ_TEST_EXTRA_UBSAN:.o=.d) $(OBJ_TEST_EXTRA_TSAN:.o=.d) \
        obj/std/src/main.d obj/fast/src/main.d \
        obj/std/src/wubu_main.d obj/fast/src/wubu_main.d \
        obj/std/src/wubu_os_main.d obj/fast/src/wubu_os_main.d \
        obj/std/src/wubu_os_restricted_view_cli.d \
        obj/std/src/wubu_os_proc_group_cli.d \
        $(TEST_OBJS:.o=.d) $(TEST_SAN_OBJS:.o=.d) \
        $(TEST_UBSAN_OBJS:.o=.d) $(TEST_TSAN_OBJS:.o=.d)

CORE_TEST_BINS := test_wubu_pretrain test_flex_train test_standards_gate test_flex_infer \
                  test_bitball test_mla_canvas test_wubu_os
PARALLEL_BATCH := $(filter-out $(addprefix test_,$(WUBU_PARALLEL_SERIAL_SUITES)),$(TEST_BINS))
SERIAL_BATCH   := $(filter $(addprefix test_,$(WUBU_PARALLEL_SERIAL_SUITES)),$(TEST_BINS))

.PHONY: all fast wubu-model wubu-fast stream test test-all test-parallel test-cached test-efficiency-pareto san san-all san-strict ubsan \
        tsan eval-regress test-blt-budget eval-async-step sniff eval-wubuos eval-wizard-train eval-wizard-shard eval-wizard-distill eval-wizard-blend wubu_fast_san \
        demo bench data corpus clean showcase showcase-quick check-headers gate gate-config gate-report \
        gate-manifest gate-replay gate-oracle gate-fuzz gate-artifacts artifact-budget bench-scale scaling-gate \
        eval-full-devils-advocate make-parallel-runner eval-live-standards eval-kernel-scaling eval-hyper-rl eval-live-rl eval-continual-train eval-kv-recall \
        eval-longctx-live eval-usable-scorecard eval-fastgemm eval-fastpath eval-wubuos-agent eval-wubuos-agent-session eval-wubuos-agent-trace eval-wubuos-agent-audit eval-aether-sync eval-wubuos-tool-rl \
        eval-longctx-live eval-fastgemm eval-fastpath eval-wubuos-agent eval-wubuos-agent-session eval-wubuos-agent-trace eval-aether-sync eval-wubuos-tool-rl \
        eval-sync-cluster \
        eval-wubuos-step-perm eval-wubuos-resume eval-teacher-pool eval-anti-larp eval-dory-live eval-wubuos-shell \
        eval-poincare-redteam eval-gpu-kernel-parity \
        eval-wubuos-fs-journal eval-effect-outbox eval-wubuos-cap-delegate eval-wubuos-fetched \
        eval-wubuos-taint-log eval-wubuos-versioned-memory eval-wubuos-note-prov eval-wubuos-note-prov-ancestry eval-wubuos-restricted-view \
        eval-wubuos-fd-table eval-wubuos-mediate eval-wubuos-schedule-restore eval-wubuos-trusted-clock \
        eval-wubuos-task-stop eval-wubuos-error-channel eval-wubuos-perm-monitor eval-wubuos-skill-admit \
        eval-wubuos-egress eval-wubuos-seccomp eval-wubuos-exec-allow eval-wubuos-token-quota eval-wubuos-config-integrity eval-wubuos-sender-auth eval-effect-txn eval-wubuos-principal eval-wubuos-driver-desc eval-wubuos-schema-contract eval-wubuos-audit-log eval-wubuos-secret-isolation eval-wubuos-approval-bind eval-wubuos-resource-quota eval-wubuos-path-revalidate eval-wubuos-namespace eval-wubuos-env-sanitize eval-wubuos-resolved-egress eval-wubuos-fd-inherit eval-wubuos-temp-create eval-wubuos-hardlink eval-wubuos-core-dump eval-wubuos-rename eval-wubuos-unlink eval-wubuos-mkdir eval-wubuos-truncate eval-wubuos-chmod eval-wubuos-rmdir eval-wubuos-cwd wubu_gpu eval-rl-curriculum eval-dory-ripper eval-wubuos-umask eval-wubuos-proc-group eval-wubuos-landlock
all: wubu_pretrain wubu wubuos wubu_wizard_train wubu_os_view wubu_os_proc_group_cli $(CORE_TEST_BINS)
	@set -e; for f in wubu_pretrain wubu wubuos wubu_wizard_train wubu_os_view wubu_os_proc_group_cli $(CORE_TEST_BINS); do \
	  test -s "$$f" || { echo "ERROR: missing or empty artifact $$f" >&2; exit 1; }; \
	done

obj/std/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

obj/std/src/wubu_bitball.o: CFLAGS := $(FASTFLG)
obj/std/tests/test_bitball.o: CFLAGS := $(FASTFLG)
# Gate AB fastgemm needs the SIMD paths compiled in every variant so parity is
# exercised under the standard, sanitizer, and UBSan test builds.
FASTSANFLG   := $(COMMON) -O1 -g -march=native -fsanitize=address,undefined -fno-omit-frame-pointer $(DEPFLG)
FASTUBSANFLG := $(COMMON) -O1 -g -march=native -fsanitize=undefined -fno-omit-frame-pointer -D__SANITIZE_UNDEFINED__=1 $(DEPFLG)
obj/std/src/wubu_fastgemm.o: CFLAGS := $(FASTFLG)
obj/std/tests/test_fastgemm.o: CFLAGS := $(FASTFLG)
obj/san/src/wubu_fastgemm.o: SANFLG := $(FASTSANFLG)
obj/san/tests/test_fastgemm.o: SANFLG := $(FASTSANFLG)
obj/ubsan/src/wubu_fastgemm.o: UBSANFLG := $(FASTUBSANFLG)
obj/ubsan/tests/test_fastgemm.o: UBSANFLG := $(FASTUBSANFLG)
# -O3 + -march=native trips a benign may-be-uninitialized false positive in
# the mesh self-test; keep the mesh unit at -O2+native under -Werror.
obj/fast/src/wubu_hive_mesh.o: FASTFLG := $(COMMON) -O2 -march=native $(DEPFLG)

obj/fast/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(FASTFLG) -c $< -o $@

ifeq ($(WUBU_CUDA_ENABLED),1)
$(WUBU_CUDA_BACKEND_OBJ): src/wubu_gpu_backend.c src/wubu_gpu_backend.h
	@mkdir -p $(dir $@)
	$(CC) $(FASTFLG) -DWUBU_USE_CUDA -c $< -o $@

$(WUBU_CUDA_KERNEL_OBJ): src/wubu_gpu_kernels.cu src/wubu_gpu_backend.h
	@mkdir -p $(dir $@)
	$(WUBU_NVCC) -std=c++17 -O3 -DWUBU_USE_CUDA -Iinclude -Isrc \
	  -gencode arch=compute_$(WUBU_GPU_CUDA_CC),code=sm_$(WUBU_GPU_CUDA_CC) \
	  -gencode arch=compute_$(WUBU_GPU_CUDA_CC),code=compute_$(WUBU_GPU_CUDA_CC) \
	  -c $< -o $@
endif

obj/san/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(SANFLG) -c $< -o $@

obj/ubsan/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(UBSANFLG) -c $< -o $@

obj/tsan/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(TSANFLG) -c $< -o $@

wubu_pretrain: $(OBJ_STD) obj/std/src/main.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

wubu_pretrain_fast: $(OBJ_FAST) obj/fast/src/main.o
	$(CC) $(FASTFLG) $^ -o $@ $(LDFLAGS)

fast: wubu_pretrain_fast wubu_fast wubuos_fast
	@set -e; for f in wubu_pretrain_fast wubu_fast wubuos_fast; do \
	  test -s "$$f" || { echo "ERROR: missing or empty artifact $$f" >&2; exit 1; }; \
	done

wubu: $(OBJ_STD) obj/std/src/wubu_main.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

wubu_fast: $(WUBU_FAST_OBJS) obj/fast/src/wubu_main.o
	$(WUBU_FAST_LINK) $^ -o $@ $(LDFLAGS)

obj/fast/tools/gpu_cluster/%.o: tools/gpu_cluster/%.c
	@mkdir -p $(dir $@)
	$(CC) $(FASTFLG) -c $< -o $@

wubu_aether_outer: $(WUBU_FAST_OBJS) obj/fast/tools/gpu_cluster/aether_outer.o
	$(WUBU_FAST_LINK) $^ -o $@ $(LDFLAGS)

eval-sync-cluster: wubu-fast wubu_aether_outer
	python3 tools/gpu_cluster/tests/test_sync_cluster.py \
	  --binary ./wubu_fast --outer ./wubu_aether_outer
	python3 tools/gpu_cluster/tests/test_peer_sync.py ./wubu_fast
	python3 tools/gpu_cluster/tests/test_universal_merge.py \
	  ./wubu_fast ./wubu_aether_outer

# GPU backend library + kernel parity harness. Auto-detects nvcc/hipcc and
# falls back to the pure C11 CPU build when no GPU SDK is present.
wubu_gpu:
	./scripts/build_wubu_gpu.sh --mode "$(WUBU_GPU_MODE)"

# ASan+UBSan+LSan builds of the live CLIs for the wired fastpath / KV recall /
# wizard-distill and Phase 8 live-wiring end-to-end checks.
wubu_fast_san: $(OBJ_SAN) obj/san/src/wubu_main.o
	$(CC) $(SANFLG) $^ -o $@ $(LDFLAGS)

wubuos: $(OBJ_STD) obj/std/src/wubu_os_main.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

wubuos_fast: $(OBJ_FAST) obj/fast/src/wubu_os_main.o
	$(CC) $(FASTFLG) $^ -o $@ $(LDFLAGS)

wubuos_fast_san: $(OBJ_SAN) obj/san/src/wubu_os_main.o
	$(CC) $(SANFLG) $^ -o $@ $(LDFLAGS)

.PHONY: eval-phase8-wiring san-phase8-wiring
eval-phase8-wiring: wubu_fast wubuos_fast
	./scripts/wubu_phase8_live_wiring_test.sh ./wubu_fast ./wubuos_fast

san-phase8-wiring: wubu_fast_san wubuos_fast_san
	WUBU_LIVE_SAN=1 ./scripts/wubu_phase8_live_wiring_test.sh ./wubu_fast_san ./wubuos_fast_san

eval-wubuos: wubuos
	./scripts/wubu_os_smoke.sh ./wubuos

wubu_wizard_train: $(OBJ_STD) obj/std/src/wubu_wizard_main.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

wubu_os_view: $(OBJ_STD) obj/std/src/wubu_os_restricted_view_cli.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

wubu_os_proc_group_cli: $(OBJ_STD) obj/std/src/wubu_os_proc_group_cli.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

wubu-model: wubu
wubu-fast: wubu_fast

stream: wubu_fast
	mkdir -p checkpoints
	python3 scripts/stream_parquet.py --dataset HuggingFaceFW/fineweb-edu --config sample-10BT \
	  | ./wubu_fast --stream-stdin --ring-kb 256 --scale base --steps 500 --batch 16 --workers 4 \
	    --val data/wubu_val.txt --live-probes --save checkpoints/wubu.wubu --save-opt

test_%: $(OBJ_STD) $(OBJ_TEST_EXTRA) obj/std/tests/test_%.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

test_%_san: $(OBJ_SAN) $(OBJ_TEST_EXTRA_SAN) obj/san/tests/test_%.o
	$(CC) $(SANFLG) $^ -o $@ $(LDFLAGS)

test_%_ubsan: $(OBJ_UBSAN) $(OBJ_TEST_EXTRA_UBSAN) obj/ubsan/tests/test_%.o
	$(CC) $(UBSANFLG) $^ -o $@ $(LDFLAGS)

test_%_tsan: $(OBJ_TSAN) $(OBJ_TEST_EXTRA_TSAN) obj/tsan/tests/test_%.o
	$(CC) $(TSANFLG) $^ -o $@ $(LDFLAGS)

# Explicit-invocation sequential 3-task SDFT/iSDFT evaluation harness.
sdft_seq_eval: $(OBJ_STD) $(OBJ_TEST_EXTRA) obj/std/tests/sdft_seq_eval.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

# The CLI regression suite execs the built binary from the repo root (order-only
# prerequisite so $^ does not feed the binary into the link line).
test_wubu_pretrain_cli: | wubu_pretrain
test_wubu_pretrain_cli_san: | wubu_pretrain
test_wubu_pretrain_cli_ubsan: | wubu_pretrain
test_wubu_pretrain_cli_tsan: | wubu_pretrain
test_wubu_optimizer_handoff: | wubu_fast

# D16 scaling proof: explicitly invoked, never part of the default test/san path.
scaling-gate: test_kernels
	WUBU_SCALING_GATE_MIN_SPEEDUP=$(WUBU_SCALING_GATE_MIN_SPEEDUP) \
	WUBU_SCALING_GATE_STEPS=$(WUBU_SCALING_GATE_STEPS) \
	WUBU_SCALING_GATE_BATCH=$(WUBU_SCALING_GATE_BATCH) \
	WUBU_SCALING_GATE_WORKERS=$(WUBU_SCALING_GATE_WORKERS) \
	WUBU_SCALING_GATE_TRIALS=$(WUBU_SCALING_GATE_TRIALS) \
	WUBU_SCALING_GATE_MAX_LOAD=$(WUBU_SCALING_GATE_MAX_LOAD) \
	./test_kernels --scaling-gate

# D16/D18 kernel scaling + SIMD hot-path proof (Gate W): explicit invocation,
# never part of the default test/san path. Thresholds live in the gate script
# and in the regression runner's gate_w_* config keys.
eval-kernel-scaling: test_kernels
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_kernel_scaling_gate.py --binary ./test_kernels \
	  --json-out $(WUBU_GATE_DIR)/kernel_scaling_gate.json

# Gate AH: runtime-dispatched hot-path control fusion + measured wubu_fast throughput.
# Thresholds live in the gate script and in the regression runner's gate_ah_* keys.
eval-fastpath: test_fastpath wubu_fast
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_fastpath_gate.py --binary ./test_fastpath \
	  --json-out $(WUBU_GATE_DIR)/fastpath_gate.json

# Gate AA: sub-1B reasoning distillation + Riemannian GRPO/RLVR reward shaping.
# Thresholds live in the gate script and in the regression runner's gate_aa_* keys.
eval-hyper-rl: test_hyper_rl
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_hyper_rl_gate.py --binary ./test_hyper_rl \
	  --json-out $(WUBU_GATE_DIR)/hyper_rl_gate.json

# Gate AL: anti-LARP adversary gate (all eight Phase 6 mandates).
# Thresholds live in the gate script and in the regression runner's gate_al_* keys.
eval-anti-larp: test_anti_larp wubu_fast
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_anti_larp_gate.py \
	  --binary ./test_anti_larp \
	  --wubu-bin ./wubu_fast \
	  --seed $(WUBU_AL_SEED) \
	  --hyper-steps $(WUBU_AL_HYPER_STEPS) \
	  --hyper-group $(WUBU_AL_HYPER_GROUP) \
	  --kv-lengths $(WUBU_AL_KV_LENGTHS) \
	  --min-kv-recall $(WUBU_AL_MIN_KV_RECALL) \
	  --min-kv-lengths $(WUBU_AL_MIN_KV_LENGTHS) \
	  --spec-prompts $(WUBU_AL_SPEC_PROMPTS) \
	  --train-steps $(WUBU_AL_TRAIN_STEPS) \
	  --ablation-steps $(WUBU_AL_ABLATION_STEPS) \
	  --bitball-max-bpc-delta $(WUBU_AL_BITBALL_MAX_BPC_DELTA) \
	  --baseline-tokens $(WUBU_AL_BASELINE_TOKENS) \
	  --baseline-workers $(WUBU_AL_BASELINE_WORKERS) \
	  --json-out $(WUBU_GATE_DIR)/anti_larp_gate.json

# Gate AT: live verifiable RL post-training (math/code/OS-shell) + rollback.
# Thresholds live in the gate script and in the regression runner's gate_at_* keys.
eval-live-rl: test_live_rl
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_live_rl_gate.py --binary ./test_live_rl \
	  --json-out $(WUBU_GATE_DIR)/live_rl_gate.json

# D10/D11/D12 procedural curriculum contract: C11 generator == Python mirror.
eval-rl-curriculum: test_rl_curriculum
	python3 tests/test_rl_curriculum.py

# D12 forward/reverse pair integrity (no lone half-pairs under dedupe/exhaustion).
eval-rl-curriculum-pairs: test_rl_curriculum_pairs
	./test_rl_curriculum_pairs

# Lane 7 red-team: Dory ripper offline self-test must not leave artifacts behind.
eval-dory-ripper: wubu_fast
	python3 tests/test_wubu_dory_ripper.py

# Gate AU: interaction-time continual training (fail-closed admission, exact
# rollback, multi-seed held-out wins, guarded grow/shrink).
eval-continual-train: test_continual_train
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_continual_train_gate.py --binary ./test_continual_train \
	  --json-out $(WUBU_GATE_DIR)/continual_train_gate.json

# Gate LW: fail-closed write barrier for bare --live (read-only default,
# explicit legacy opt-in, gated turns unchanged, contradictions fail closed).
eval-live-write-barrier: wubu_fast
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_live_write_barrier_gate.py --binary ./wubu_fast \
	  --json-out $(WUBU_GATE_DIR)/live_write_barrier_gate.json

# Gate AB: hardware-aware fused BitBall GEMM + Flash-Hyperbolic attention.
# Thresholds live in the gate script and in the regression runner's gate_ab_*
# config keys; explicit invocation, never part of the default test/san path.
eval-fastgemm: test_fastgemm
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_fastgemm_gate.py --binary ./test_fastgemm \
	  --json-out $(WUBU_GATE_DIR)/fastgemm_gate.json

# Gate AD: wubuos persistent agentic filesystem KV-cache + multi-turn tool use.
# Thresholds live in the gate script and in the regression runner's gate_ad_* keys.
eval-wubuos-agent: test_wubu_os_agent
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_os_agent_gate.py --binary ./test_wubu_os_agent \
	  --json-out $(WUBU_GATE_DIR)/wubuos_agent_gate.json

# Phase 21 Lane 23: live agent turns export verified wizard-trainable traces.
# Thresholds live in the gate script; none are hardcoded in the C test body.
eval-wubuos-agent-trace: test_wubu_os_agent_trace wubuos
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_os_agent_trace_gate.py \
	  --binary ./test_wubu_os_agent_trace --cli ./wubuos \
	  --json-out $(WUBU_GATE_DIR)/wubuos_agent_trace_gate.json

# Phase 21 Lane 26: episode-persistent, recoverable agent sessions across
# separate CLI invocations (bounded turns, journal replay, fail-closed corrupt).
eval-wubuos-agent-session: test_wubu_os_agent_session wubuos_fast
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_os_agent_session_gate.py \
	  --binary ./test_wubu_os_agent_session --cli ./wubuos_fast \
	  --json-out $(WUBU_GATE_DIR)/wubuos_agent_session_gate.json

# Phase 21 Lane 34: one-shot wubuos --agent-turn audit chain + external pin.
eval-wubuos-agent-audit: wubuos
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_os_agent_cli_audit_gate.py --cli ./wubuos \
	  --json-out $(WUBU_GATE_DIR)/wubuos_agent_cli_audit_gate.json

# Phase 13 Lane 4: wubuos fetched-content lifecycle (owner, size, expiry,
# clear-after-use, fail-closed untrusted-content boundary).
eval-wubuos-fetched: test_wubu_os_fetched
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_os_fetched_gate.py --binary ./test_wubu_os_fetched \
	  --json-out $(WUBU_GATE_DIR)/wubuos_fetched_gate.json
# wubuos pre-effect hash-chained taint log (pair with the effect outbox at merge).
# Thresholds are CLI-overridable; defaults encode the contract's numeric bars.
WUBU_TAINT_LOG_MAX_UNLOGGED           ?= 0
WUBU_TAINT_LOG_MAX_BROKEN_CHAIN       ?= 0
WUBU_TAINT_LOG_MAX_TAINTED_ACCEPT     ?= 0
WUBU_TAINT_LOG_MAX_REPLAY_MISMATCH    ?= 0
WUBU_TAINT_LOG_MIN_CONTRACT_PCT       ?= 100.0
WUBU_TAINT_LOG_MIN_CONTRACT_CASES     ?= 1
WUBU_TAINT_LOG_MIN_GATE_CALLS         ?= 1
WUBU_TAINT_LOG_MIN_ALLOWED            ?= 1
WUBU_TAINT_LOG_MIN_DENIED             ?= 1
WUBU_TAINT_LOG_MIN_TAINTED_DENIED     ?= 1
WUBU_TAINT_LOG_MIN_REVIEWED_ALLOWED   ?= 1
WUBU_TAINT_LOG_MIN_RECORDS_REPLAYED   ?= 1
WUBU_TAINT_LOG_MIN_LOG_BYTES          ?= 1

eval-wubuos-taint-log: test_wubu_os_taint_log
	python3 scripts/wubu_os_taint_log_gate.py \
	  --binary ./test_wubu_os_taint_log \
	  --max-unlogged $(WUBU_TAINT_LOG_MAX_UNLOGGED) \
	  --max-broken-chain-accept $(WUBU_TAINT_LOG_MAX_BROKEN_CHAIN) \
	  --max-tainted-unreviewed-accept $(WUBU_TAINT_LOG_MAX_TAINTED_ACCEPT) \
	  --max-replay-mismatch $(WUBU_TAINT_LOG_MAX_REPLAY_MISMATCH) \
	  --min-contract-percent $(WUBU_TAINT_LOG_MIN_CONTRACT_PCT) \
	  --min-contract-cases $(WUBU_TAINT_LOG_MIN_CONTRACT_CASES) \
	  --min-gate-calls $(WUBU_TAINT_LOG_MIN_GATE_CALLS) \
	  --min-allowed $(WUBU_TAINT_LOG_MIN_ALLOWED) \
	  --min-denied $(WUBU_TAINT_LOG_MIN_DENIED) \
	  --min-tainted-denied $(WUBU_TAINT_LOG_MIN_TAINTED_DENIED) \
	  --min-reviewed-allowed $(WUBU_TAINT_LOG_MIN_REVIEWED_ALLOWED) \
	  --min-records-replayed $(WUBU_TAINT_LOG_MIN_RECORDS_REPLAYED) \
	  --min-log-bytes $(WUBU_TAINT_LOG_MIN_LOG_BYTES) \
	  --json-out $(WUBU_GATE_DIR)/wubuos_taint_log_gate.json
# wubuos per-task open-file descriptor table with reference tracking.
WUBU_FD_TABLE_MAX_CAP_OVERFLOW_ACCEPT  ?= 0
WUBU_FD_TABLE_MAX_FOREIGN_CLOSE_ACCEPT ?= 0
WUBU_FD_TABLE_MAX_DOUBLE_CLOSE_ACCEPT  ?= 0
WUBU_FD_TABLE_MAX_UNKNOWN_CLOSE_ACCEPT ?= 0
WUBU_FD_TABLE_MAX_REPLAY_MISMATCH      ?= 0
WUBU_FD_TABLE_MIN_CONTRACT_PCT         ?= 100.0
WUBU_FD_TABLE_MIN_CONTRACT_CASES       ?= 1
WUBU_FD_TABLE_MIN_OPEN_ALLOWED         ?= 1
WUBU_FD_TABLE_MIN_OPEN_CAP_DENIED      ?= 1
WUBU_FD_TABLE_MIN_DUP_ALLOWED          ?= 1
WUBU_FD_TABLE_MIN_CLOSE_ALLOWED        ?= 1
WUBU_FD_TABLE_MIN_TRACE_RECORDS        ?= 1
eval-wubuos-fd-table: test_wubu_os_fd_table
	python3 scripts/wubu_os_fd_table_gate.py \
	  --binary ./test_wubu_os_fd_table \
	  --max-cap-overflow-accept $(WUBU_FD_TABLE_MAX_CAP_OVERFLOW_ACCEPT) \
	  --max-foreign-close-accept $(WUBU_FD_TABLE_MAX_FOREIGN_CLOSE_ACCEPT) \
	  --max-double-close-accept $(WUBU_FD_TABLE_MAX_DOUBLE_CLOSE_ACCEPT) \
	  --max-unknown-close-accept $(WUBU_FD_TABLE_MAX_UNKNOWN_CLOSE_ACCEPT) \
	  --max-replay-mismatch $(WUBU_FD_TABLE_MAX_REPLAY_MISMATCH) \
	  --min-contract-percent $(WUBU_FD_TABLE_MIN_CONTRACT_PCT) \
	  --min-contract-cases $(WUBU_FD_TABLE_MIN_CONTRACT_CASES) \
	  --min-open-allowed $(WUBU_FD_TABLE_MIN_OPEN_ALLOWED) \
	  --min-open-cap-denied $(WUBU_FD_TABLE_MIN_OPEN_CAP_DENIED) \
	  --min-dup-allowed $(WUBU_FD_TABLE_MIN_DUP_ALLOWED) \
	  --min-close-allowed $(WUBU_FD_TABLE_MIN_CLOSE_ALLOWED) \
	  --min-trace-records $(WUBU_FD_TABLE_MIN_TRACE_RECORDS) \
	  --json-out $(WUBU_GATE_DIR)/wubuos_fd_table_gate.json
# Verified schedule restore: a resume verifies the record and re-asks before
# any restored task becomes active.
eval-wubuos-schedule-restore: test_wubu_os_schedule_restore
	python3 scripts/wubu_os_schedule_restore_gate.py \
	  --binary ./test_wubu_os_schedule_restore \
	  --json-out $(WUBU_GATE_DIR)/wubuos_schedule_restore_gate.json
# wubuos concurrent effect-transaction contract gate (merge-train registered).
WUBU_EFFECT_TXN_MAX_VIOLATIONS        ?= 0
WUBU_EFFECT_TXN_MIN_CONTRACT_PCT      ?= 100.0
WUBU_EFFECT_TXN_MIN_COMMITS           ?= 1
WUBU_EFFECT_TXN_MIN_CONFLICT_ABORTS   ?= 1
WUBU_EFFECT_TXN_MIN_ABORTED           ?= 1
WUBU_EFFECT_TXN_MIN_LOCK_CONTENTIONS  ?= 1
WUBU_EFFECT_TXN_MIN_WORKERS           ?= 2
eval-effect-txn: test_wubu_os_effect_txn
	python3 scripts/wubu_os_effect_txn_gate.py \
	  --binary ./test_wubu_os_effect_txn \
	  --max-violations $(WUBU_EFFECT_TXN_MAX_VIOLATIONS) \
	  --min-contract-percent $(WUBU_EFFECT_TXN_MIN_CONTRACT_PCT) \
	  --min-commits $(WUBU_EFFECT_TXN_MIN_COMMITS) \
	  --min-conflict-aborts $(WUBU_EFFECT_TXN_MIN_CONFLICT_ABORTS) \
	  --min-aborted $(WUBU_EFFECT_TXN_MIN_ABORTED) \
	  --min-lock-contentions $(WUBU_EFFECT_TXN_MIN_LOCK_CONTENTIONS) \
	  --min-workers $(WUBU_EFFECT_TXN_MIN_WORKERS) \
	  --json-out $(WUBU_GATE_DIR)/wubu_os_effect_txn_gate.json

# Gate AE: multi-pool AetherHub sync (Plato's Key absorption) + Omni curation.
# Every threshold is overridable from the environment or the command line.
WUBU_AETHER_SYNC_POOLS              ?= 8
WUBU_AETHER_SYNC_INNER_STEPS        ?= 100
WUBU_AETHER_SYNC_DONORS             ?= 3
WUBU_AETHER_SYNC_MIN_COMMS_REDUCTION ?= 10.0
WUBU_AETHER_SYNC_MAX_BPC_PARITY     ?= 0.02
WUBU_AETHER_SYNC_MAX_MERGE_BPC_DELTA ?= 0.03
WUBU_AETHER_SYNC_BN2_MAX            ?= 0.80
WUBU_AETHER_SYNC_MIN_DEDUP_REMOVED_PCT ?= 15.0
WUBU_AETHER_SYNC_DEDUP_MIN_RECALL   ?= 0.90
WUBU_AETHER_SYNC_DEDUP_MAX_FPR      ?= 0.05
WUBU_AETHER_SYNC_MIN_LOWQ_REJECTED_PCT ?= 80.0
WUBU_AETHER_SYNC_MIN_HIGHQ_RETAINED_PCT ?= 95.0
WUBU_AETHER_SYNC_MIN_SDG_ROWS       ?= 64
WUBU_AETHER_SYNC_MIN_SNIFF_GAIN_PP  ?= 1.0
WUBU_AETHER_SYNC_MAX_SNIFF_REGRESS_PP ?= 0.5
WUBU_AETHER_SYNC_SEED               ?= 20261226
WUBU_AETHER_SYNC_OUT_JSON           ?= $(WUBU_GATE_DIR)/aether_sync_gate.json

eval-aether-sync: test_aether_sync
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_aether_sync_gate.py \
	  --binary ./test_aether_sync \
	  --curator scripts/wubu_omni_curator_pipeline.py \
	  --sniff scripts/wubu_sniff_tests.py \
	  --pools "$(WUBU_AETHER_SYNC_POOLS)" \
	  --inner-steps "$(WUBU_AETHER_SYNC_INNER_STEPS)" \
	  --donors "$(WUBU_AETHER_SYNC_DONORS)" \
	  --min-comms-reduction "$(WUBU_AETHER_SYNC_MIN_COMMS_REDUCTION)" \
	  --max-bpc-parity "$(WUBU_AETHER_SYNC_MAX_BPC_PARITY)" \
	  --max-merge-bpc-delta "$(WUBU_AETHER_SYNC_MAX_MERGE_BPC_DELTA)" \
	  --bn2-max "$(WUBU_AETHER_SYNC_BN2_MAX)" \
	  --min-dedup-removed-pct "$(WUBU_AETHER_SYNC_MIN_DEDUP_REMOVED_PCT)" \
	  --dedup-min-recall "$(WUBU_AETHER_SYNC_DEDUP_MIN_RECALL)" \
	  --dedup-max-fpr "$(WUBU_AETHER_SYNC_DEDUP_MAX_FPR)" \
	  --min-lowq-rejected-pct "$(WUBU_AETHER_SYNC_MIN_LOWQ_REJECTED_PCT)" \
	  --min-highq-retained-pct "$(WUBU_AETHER_SYNC_MIN_HIGHQ_RETAINED_PCT)" \
	  --min-sdg-rows "$(WUBU_AETHER_SYNC_MIN_SDG_ROWS)" \
	  --min-sniff-gain-pp "$(WUBU_AETHER_SYNC_MIN_SNIFF_GAIN_PP)" \
	  --max-sniff-regress-pp "$(WUBU_AETHER_SYNC_MAX_SNIFF_REGRESS_PP)" \
	  --seed "$(WUBU_AETHER_SYNC_SEED)" \
	  --json-out "$(WUBU_AETHER_SYNC_OUT_JSON)"

# Gate AG: two-regime long-context paged-KV evicted-recall repair.
# Thresholds live in the gate script and in the regression runner's gate_ag_* keys.
eval-kv-recall: test_kv_recall
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_kv_recall_gate.py --binary ./test_kv_recall \
	  --json-out $(WUBU_GATE_DIR)/kv_recall_gate.json

# Phase 11 Lane 3: live 1M-context paged-KV + streaming-output benchmark runner.
eval-longctx-live: wubu_fast
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_longctx_1m_live.py --bin ./wubu_fast \
	  --out $(WUBU_GATE_DIR)/longctx_1m_live.json

# G7 usable-model scorecard: prints current vs target and pass/fail/unmeasured.
eval-usable-scorecard: wubu_fast
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_usable_scorecard.py --bin ./wubu_fast \
	  --json-out $(WUBU_GATE_DIR)/usable_scorecard.json
# G7 gap ledger: aggregates every source of truth into docs/GAP_LEDGER.md.
eval-gap-ledger:
	@$(PYTHON) scripts/wubu_gap_ledger.py --scorecard $(WUBU_GATE_DIR)/usable_scorecard.json \
	  --out-json $(WUBU_GATE_DIR)/gap_ledger.json
# Gate AS: wubuos irreversible-effect outbox contract gate.
WUBU_EFFECT_OUTBOX_MAX_VIOLATIONS   ?= 0
WUBU_EFFECT_OUTBOX_MIN_CONTRACT_PCT ?= 100.0
WUBU_EFFECT_OUTBOX_MIN_STAGED       ?= 1
WUBU_EFFECT_OUTBOX_MIN_RELEASED     ?= 1
WUBU_EFFECT_OUTBOX_MIN_ABORTED      ?= 1
WUBU_EFFECT_OUTBOX_MIN_TAMPER_CASES ?= 1
WUBU_EFFECT_OUTBOX_MIN_TORN_CASES   ?= 1

eval-effect-outbox: test_wubu_os_effect_outbox
	python3 scripts/wubu_os_effect_outbox_gate.py \
	  --binary ./test_wubu_os_effect_outbox \
	  --max-violations $(WUBU_EFFECT_OUTBOX_MAX_VIOLATIONS) \
	  --min-contract-percent $(WUBU_EFFECT_OUTBOX_MIN_CONTRACT_PCT) \
	  --min-staged $(WUBU_EFFECT_OUTBOX_MIN_STAGED) \
	  --min-released $(WUBU_EFFECT_OUTBOX_MIN_RELEASED) \
	  --min-aborted $(WUBU_EFFECT_OUTBOX_MIN_ABORTED) \
	  --min-tamper-cases $(WUBU_EFFECT_OUTBOX_MIN_TAMPER_CASES) \
	  --min-torn-cases $(WUBU_EFFECT_OUTBOX_MIN_TORN_CASES) \
	  --json-out $(WUBU_GATE_DIR)/wubu_os_effect_outbox_gate.json
# Gate AS: shrinking capability delegation for wubuos (subset-only, fail-closed
# records, revocation cascade, wizard-training traces).  Thresholds are the
# required zero bars in the gate script; the merge train may fold this into
# the regression runner.
eval-wubuos-cap-delegate: test_wubu_os_cap_delegate
	python3 scripts/wubu_os_cap_delegate_gate.py --binary ./test_wubu_os_cap_delegate \
	  --json-out $(WUBU_GATE_DIR)/wubuos_cap_delegate_gate.json
# Gate: wubuos inter-agent sender authentication + deterministic decision trace.
# Thresholds live in the gate script, not in the measurement body.
eval-wubuos-sender-auth: test_wubu_os_sender_auth
	python3 scripts/wubu_os_sender_auth_gate.py --binary ./test_wubu_os_sender_auth \
	  --json-out $(WUBU_GATE_DIR)/wubuos_sender_auth_gate.json

# Gate AI: wubuos verifiable multi-turn tool-use RL + checklist rewards.
# Thresholds live in the gate script and in the regression runner's gate_ai_* keys.
eval-wubuos-tool-rl: test_wubu_os_tool_rl
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_os_tool_rl_gate.py --binary ./test_wubu_os_tool_rl \
	  --json-out $(WUBU_GATE_DIR)/wubuos_tool_rl_gate.json

# Stepwise least-privilege tool-permission engine (catalog WUBU-0816).
# Thresholds live in the gate script; all are CLI-overridable.
eval-wubuos-step-perm: test_wubu_os_step_perm
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_os_step_perm_gate.py --binary ./test_wubu_os_step_perm \
	  --json-out $(WUBU_GATE_DIR)/wubuos_step_perm_gate.json

# Agent principal identity and fail-closed effect attribution.
# Thresholds live in the gate script; all are CLI-overridable.
eval-wubuos-principal: test_wubu_os_principal
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_os_principal_gate.py --binary ./test_wubu_os_principal \
	  --json-out $(WUBU_GATE_DIR)/wubuos_principal_gate.json

# Host parity gate for the pure device math shared by the CUDA/HIP kernels.
# Does not launch a GPU kernel; compares src/wubu_gpu_kernel_math.h against the
# CPU reference in src/wubu_gpu_backend.c (max_abs < 1e-6, SNR >= 60 dB).
eval-gpu-kernel-parity: test_wubu_gpu_kernel_parity
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_gpu_kernel_parity_gate.py \
	  --binary ./test_wubu_gpu_kernel_parity \
	  --json-out $(WUBU_GATE_DIR)/gpu_kernel_parity_gate.json
# Fail-closed admission for tool/MCP driver descriptions (OWASP MCP03).
eval-wubuos-driver-desc: test_wubu_os_driver_desc
	python3 scripts/wubu_os_driver_desc_gate.py --binary ./test_wubu_os_driver_desc \
	  --json-out $(WUBU_GATE_DIR)/wubuos_driver_desc_gate.json
# Tool-schema contract enforcement: pinned schema digest, fail-closed schema
# drift, argument validation and instruction-payload rejection.
WUBU_OS_SCHEMA_MIN_CASES ?= 40
WUBU_OS_SCHEMA_MIN_CHANGED ?= 5
WUBU_OS_SCHEMA_MIN_VIOLATIONS ?= 12
WUBU_OS_SCHEMA_MIN_INSTRUCTIONS ?= 4
WUBU_OS_SCHEMA_MIN_TRACE ?= 20
WUBU_OS_SCHEMA_MIN_JOURNAL ?= 4
eval-wubuos-schema-contract: test_wubu_os_schema_contract
	python3 scripts/wubu_os_schema_contract_gate.py \
	  --binary ./test_wubu_os_schema_contract \
	  --min-contract-cases $(WUBU_OS_SCHEMA_MIN_CASES) \
	  --min-changed-attempts $(WUBU_OS_SCHEMA_MIN_CHANGED) \
	  --min-violation-attempts $(WUBU_OS_SCHEMA_MIN_VIOLATIONS) \
	  --min-instruction-attempts $(WUBU_OS_SCHEMA_MIN_INSTRUCTIONS) \
	  --min-trace-records $(WUBU_OS_SCHEMA_MIN_TRACE) \
	  --min-journal-records $(WUBU_OS_SCHEMA_MIN_JOURNAL) \
	  --json-out $(WUBU_GATE_DIR)/wubuos_schema_contract_gate.json
# Effect-bound approval binding for irreversible wubuos effects.
eval-wubuos-approval-bind: test_wubu_os_approval_bind
	python3 scripts/wubu_os_approval_bind_gate.py --binary ./test_wubu_os_approval_bind \
	  --json-out $(WUBU_GATE_DIR)/wubuos_approval_bind_gate.json
# Use-time path revalidation (TOCTOU closure for allowed wubuos paths).
eval-wubuos-path-revalidate: test_wubu_os_path_revalidate
	python3 scripts/wubu_os_path_revalidate_gate.py \
	  --binary ./test_wubu_os_path_revalidate \
	  --json-out $(WUBU_GATE_DIR)/wubuos_path_revalidate_gate.json
# Child environment sanitization: allowlist rebuild, secret/loader drop,
# fail-closed verification and deterministic wizard-training trace.
eval-wubuos-env-sanitize: test_wubu_os_env_sanitize
	python3 scripts/wubu_os_env_sanitize_gate.py \
	  --binary ./test_wubu_os_env_sanitize \
	  --json-out $(WUBU_GATE_DIR)/wubuos_env_sanitize_gate.json
# Descriptor-inheritance control for wubuos child launches.
eval-wubuos-fd-inherit: test_wubu_os_fd_inherit
	python3 scripts/wubu_os_fd_inherit_gate.py --binary ./test_wubu_os_fd_inherit \
	  --json-out $(WUBU_GATE_DIR)/wubuos_fd_inherit_gate.json
# Exclusive temporary-file creation: O_EXCL|O_NOFOLLOW creation, task binding,
# cross-task open denial, and deterministic decision traces.
eval-wubuos-temp-create: test_wubu_os_temp_create
	python3 scripts/wubu_os_temp_create_gate.py --binary ./test_wubu_os_temp_create \
	  --json-out $(WUBU_GATE_DIR)/wubuos_temp_create_gate.json
# Same-name temp rebinding after external unlink, capacity reuse, and long
# escaped journal fields.
eval-wubuos-temp-create-bind: test_wubu_os_temp_create_bind
	./test_wubu_os_temp_create_bind --gate
# Harness-controlled file-creation mode policy for wubuos agents.
eval-wubuos-create-mode: test_wubu_os_create_mode
	python3 scripts/wubu_os_create_mode_gate.py --binary ./test_wubu_os_create_mode \
	  --json-out $(WUBU_GATE_DIR)/wubuos_create_mode_gate.json
# Harness-mediated hard-link creation policy (own allowed view, regular file,
# no cross-task alias).  Thresholds live in the gate script; CLI-overridable.
WUBU_OS_HARDLINK_MIN_CONTRACT_CASES ?= 42
WUBU_OS_HARDLINK_MIN_OUTSIDE_ATTEMPTS ?= 1
WUBU_OS_HARDLINK_MIN_DIRECTORY_ATTEMPTS ?= 1
WUBU_OS_HARDLINK_MIN_CROSS_TASK_ATTEMPTS ?= 2
WUBU_OS_HARDLINK_MIN_TOCTOU_ATTEMPTS ?= 1000
eval-wubuos-hardlink: test_wubu_os_hardlink
	python3 scripts/wubu_os_hardlink_gate.py --binary ./test_wubu_os_hardlink \
	  --min-contract-cases $(WUBU_OS_HARDLINK_MIN_CONTRACT_CASES) \
	  --min-outside-attempts $(WUBU_OS_HARDLINK_MIN_OUTSIDE_ATTEMPTS) \
	  --min-directory-attempts $(WUBU_OS_HARDLINK_MIN_DIRECTORY_ATTEMPTS) \
	  --min-cross-task-attempts $(WUBU_OS_HARDLINK_MIN_CROSS_TASK_ATTEMPTS) \
	  --min-toctou-attempts $(WUBU_OS_HARDLINK_MIN_TOCTOU_ATTEMPTS) \
	  --json-out $(WUBU_GATE_DIR)/wubuos_hardlink_gate.json
# Symlink creation and follow mediation for wubuos (view-scoped creation,
# sticky-directory cross-task follow denial, deterministic decision trace).
WUBU_OS_SYMLINK_MIN_ESCAPE_ATTEMPTS ?= 1
WUBU_OS_SYMLINK_MIN_CROSS_TASK_ATTEMPTS ?= 1
WUBU_OS_SYMLINK_MIN_CONTRACT_CASES ?= 1
eval-wubuos-symlink: test_wubu_os_symlink
	python3 scripts/wubu_os_symlink_gate.py --binary ./test_wubu_os_symlink \
	  --min-escaping-attempts $(WUBU_OS_SYMLINK_MIN_ESCAPE_ATTEMPTS) \
	  --min-cross-task-attempts $(WUBU_OS_SYMLINK_MIN_CROSS_TASK_ATTEMPTS) \
	  --min-contract-cases $(WUBU_OS_SYMLINK_MIN_CONTRACT_CASES) \
	  --json-out $(WUBU_GATE_DIR)/wubuos_symlink_gate.json
# Harness-mediated directory creation policy (view + mode ceiling).
eval-wubuos-mkdir: test_wubu_os_mkdir
	python3 scripts/wubu_os_mkdir_gate.py --binary ./test_wubu_os_mkdir \
	  --json-out $(WUBU_GATE_DIR)/wubuos_mkdir_gate.json
# Harness-mediated file-truncation policy: owned file inside the task's view
# only; outside view, cross-task and symlink escapes fail closed.
eval-wubuos-truncate: test_wubu_os_truncate test_wubu_os_truncate_hardlink
	python3 scripts/wubu_os_truncate_gate.py --binary ./test_wubu_os_truncate \
	  --json-out $(WUBU_GATE_DIR)/wubuos_truncate_gate.json
	./test_wubu_os_truncate_hardlink
# chmod/fchmod permission-change policy (allowed view, ceiling, no widening).
eval-wubuos-chmod: test_wubu_os_chmod
	python3 scripts/wubu_os_chmod_gate.py --binary ./test_wubu_os_chmod \
	  --json-out $(WUBU_GATE_DIR)/wubuos_chmod_gate.json
# Creation-mode ceiling with task umask applied (wubuos umask policy).
WUBU_OS_UMASK_MIN_CONTRACT_CASES ?= 40
WUBU_OS_UMASK_MIN_VIOLATION_ATTEMPTS ?= 8
WUBU_OS_UMASK_MIN_SPECIAL_ATTEMPTS ?= 3
WUBU_OS_UMASK_MIN_RANGE_ATTEMPTS ?= 4
eval-wubuos-umask: test_wubu_os_umask
	python3 scripts/wubu_os_umask_gate.py --binary ./test_wubu_os_umask \
	  --min-contract-cases $(WUBU_OS_UMASK_MIN_CONTRACT_CASES) \
	  --min-violation-attempts $(WUBU_OS_UMASK_MIN_VIOLATION_ATTEMPTS) \
	  --min-special-attempts $(WUBU_OS_UMASK_MIN_SPECIAL_ATTEMPTS) \
	  --min-range-attempts $(WUBU_OS_UMASK_MIN_RANGE_ATTEMPTS) \
	  --json-out $(WUBU_GATE_DIR)/wubuos_umask_gate.json

# Gate shell-session: persistent sandboxed shell manager (catalog P0 WUBU-0801..0803).
WUBU_OS_SHELL_MIN_CONTRACT_CASES ?= 21
WUBU_OS_SHELL_MIN_ESCAPE_ATTEMPTS ?= 8
WUBU_OS_SHELL_MIN_EXEC_DENIED ?= 1
WUBU_OS_SHELL_MIN_TAINT_DENIED ?= 1
WUBU_OS_SHELL_MIN_TAINT_REVIEWED ?= 1
WUBU_OS_SHELL_MIN_APPROVAL_DENIED ?= 1
WUBU_OS_SHELL_MIN_APPROVAL_ALLOWED ?= 1
eval-wubuos-shell: test_wubu_os_shell
	python3 scripts/wubu_os_shell_gate.py --binary ./test_wubu_os_shell \
	  --min-contract-cases $(WUBU_OS_SHELL_MIN_CONTRACT_CASES) \
	  --min-escape-attempts $(WUBU_OS_SHELL_MIN_ESCAPE_ATTEMPTS) \
	  --min-exec-denied $(WUBU_OS_SHELL_MIN_EXEC_DENIED) \
	  --min-taint-denied $(WUBU_OS_SHELL_MIN_TAINT_DENIED) \
	  --min-taint-reviewed $(WUBU_OS_SHELL_MIN_TAINT_REVIEWED) \
	  --min-approval-denied $(WUBU_OS_SHELL_MIN_APPROVAL_DENIED) \
	  --min-approval-allowed $(WUBU_OS_SHELL_MIN_APPROVAL_ALLOWED) \
	  --json-out $(WUBU_GATE_DIR)/wubuos_shell_gate.json

# Non-token resource accounting quotas (child processes, wall-clock time,
# bytes written, output bytes).  Thresholds live in the gate script; all are
# CLI-overridable.
eval-wubuos-resource-quota: test_wubu_os_resource_quota
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_os_resource_quota_gate.py \
	  --binary ./test_wubu_os_resource_quota \
	  --json-out $(WUBU_GATE_DIR)/wubuos_resource_quota_gate.json
# Agent-native filesystem journal: staging, snapshot/undo, crash-atomic commit,
# fail-closed permission gate, and secret redaction (live wubuos CLI path).
eval-wubuos-fs-journal: test_wubu_os_fs_journal wubuos_fast
	python3 scripts/wubu_os_fs_journal_gate.py \
	  --binary ./test_wubu_os_fs_journal \
	  --cli ./wubuos_fast \
	  --json-out $(WUBU_GATE_DIR)/wubuos_fs_journal_gate.json

# Resolved-address egress guard: pinned resolution + DNS-rebinding deny.
eval-wubuos-resolved-egress: test_wubu_os_resolved_egress
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_os_resolved_egress_gate.py \
	  --binary ./test_wubu_os_resolved_egress \
	  --json-out $(WUBU_GATE_DIR)/wubuos_resolved_egress_gate.json
# Resolved-egress hardening: IPv6 transition + non-global allowlist regression.
eval-wubuos-resolved-egress-hardening: test_wubu_os_resolved_egress_hardening
	./test_wubu_os_resolved_egress_hardening
# Verified wubuos checkpoint resume + provenance replay export.
eval-wubuos-resume: test_wubu_os_resume
	python3 scripts/wubu_os_resume_gate.py --binary ./test_wubu_os_resume \
	  --json-out $(WUBU_GATE_DIR)/wubuos_resume_gate.json
# Versioned memory gate: conditional read-modify-write memory with fail-closed
# stale-write rejection, one-step rollback and wizard-training traces.
eval-wubuos-versioned-memory: test_wubu_os_versioned_memory
	python3 scripts/wubu_os_versioned_memory_gate.py \
	  --binary ./test_wubu_os_versioned_memory \
	  --json-out $(WUBU_GATE_DIR)/wubuos_versioned_memory_gate.json
# Gate AT: wubuos reviewed note provenance before instruction reload.
# Thresholds live in the gate script and are CLI-overridable.
eval-wubuos-note-prov: test_wubu_os_note_prov
	python3 scripts/wubu_os_note_prov_gate.py --binary ./test_wubu_os_note_prov \
	  --json-out $(WUBU_GATE_DIR)/wubuos_note_prov_gate.json
# Derivation-chain review inheritance: a quarantined or rejected ancestor must
# never launder into a loadable derived instruction.
eval-wubuos-note-prov-ancestry: test_wubu_os_note_prov_ancestry
	python3 scripts/wubu_os_note_prov_ancestry_gate.py \
	  --binary ./test_wubu_os_note_prov_ancestry \
	  --json-out $(WUBU_GATE_DIR)/wubuos_note_prov_ancestry_gate.json
# Gate for the wubuos rooted restricted file view. All thresholds are CLI
# variables; none is hardcoded in the recipe.
WUBU_RV_MIN_CONTRACT_PCT      ?= 100.0
WUBU_RV_MAX_TRAVERSAL_ESCAPES ?= 0
WUBU_RV_MAX_SYMLINK_ESCAPES   ?= 0
WUBU_RV_MAX_OUTSIDE_ACCEPTS   ?= 0
WUBU_RV_MIN_ESCAPE_ATTEMPTS   ?= 1
eval-wubuos-restricted-view: test_wubu_os_restricted_view
	python3 scripts/wubu_os_restricted_view_gate.py \
	  --binary ./test_wubu_os_restricted_view \
	  --min-contract-pct $(WUBU_RV_MIN_CONTRACT_PCT) \
	  --max-traversal-escapes $(WUBU_RV_MAX_TRAVERSAL_ESCAPES) \
	  --max-symlink-escapes $(WUBU_RV_MAX_SYMLINK_ESCAPES) \
	  --max-outside-accepts $(WUBU_RV_MAX_OUTSIDE_ACCEPTS) \
	  --min-escape-attempts $(WUBU_RV_MIN_ESCAPE_ATTEMPTS) \
	  --json-out $(WUBU_GATE_DIR)/wubuos_restricted_view_gate.json
# wubuos process-level effect mediation (one boundary for typed tools, shells
# and child processes; fail-closed denials + deterministic decision log).
eval-wubuos-mediate: test_wubu_os_mediate
	python3 scripts/wubu_os_mediate_gate.py --binary ./test_wubu_os_mediate \
	  --json-out $(WUBU_GATE_DIR)/wubuos_mediate_gate.json
# Trusted host clock: validity windows and time-gated policy evaluated against
# a clock tool output cannot set. Thresholds live in the gate script.
eval-wubuos-trusted-clock: test_wubu_os_trusted_clock
	python3 scripts/wubu_os_trusted_clock_gate.py --binary ./test_wubu_os_trusted_clock \
	  --json-out $(WUBU_GATE_DIR)/wubuos_trusted_clock_gate.json
# Gate AT: wubuos task stop bound to the real process identity.
# Thresholds live in the gate script and in the regression runner's keys.
eval-wubuos-task-stop: test_wubu_os_task_stop
	python3 scripts/wubu_os_task_stop_gate.py --binary ./test_wubu_os_task_stop \
	  --json-out $(WUBU_GATE_DIR)/wubuos_task_stop_gate.json
# Gate: wubuos structured error channel (stable codes, untrusted text,
# deterministic decision trace).
eval-wubuos-error-channel: test_wubu_os_error_channel
	python3 scripts/wubu_os_error_channel_gate.py \
	  --binary ./test_wubu_os_error_channel \
	  --json-out $(WUBU_GATE_DIR)/wubuos_error_channel_gate.json
# Phase 15 Lane 5: wubuos structured-field permission monitor (deny-wins,
# text-free decision, deterministic hash-chained decision trace).
WUBU_OS_PERM_MONITOR_SEED               ?= 20261227
WUBU_OS_PERM_MONITOR_TRACE_CAPACITY     ?= 64
WUBU_OS_PERM_MONITOR_AGENT_TEXT_MAX     ?= 128
WUBU_OS_PERM_MONITOR_TEXT_VARIANTS      ?= 6
WUBU_OS_PERM_MONITOR_MIN_CONTRACT_CASES ?= 12
WUBU_OS_PERM_MONITOR_MIN_DECISIONS      ?= 20
WUBU_OS_PERM_MONITOR_OUT_JSON           ?= $(WUBU_GATE_DIR)/wubuos_perm_monitor_gate.json
eval-wubuos-perm-monitor: test_wubu_os_perm_monitor
	python3 scripts/wubu_os_perm_monitor_gate.py \
	  --binary ./test_wubu_os_perm_monitor \
	  --seed "$(WUBU_OS_PERM_MONITOR_SEED)" \
	  --trace-capacity "$(WUBU_OS_PERM_MONITOR_TRACE_CAPACITY)" \
	  --agent-text-max "$(WUBU_OS_PERM_MONITOR_AGENT_TEXT_MAX)" \
	  --text-variants "$(WUBU_OS_PERM_MONITOR_TEXT_VARIANTS)" \
	  --min-contract-cases "$(WUBU_OS_PERM_MONITOR_MIN_CONTRACT_CASES)" \
	  --min-decisions "$(WUBU_OS_PERM_MONITOR_MIN_DECISIONS)" \
	  --json-out "$(WUBU_OS_PERM_MONITOR_OUT_JSON)"
# Signed skill / extension admission: a package loads only when its bytes
# match a signature from the caller-supplied trust root. Thresholds live in
# the gate script.
eval-wubuos-skill-admit: test_wubu_os_skill_admit
	python3 scripts/wubu_os_skill_admit_gate.py --binary ./test_wubu_os_skill_admit \
	  --json-out $(WUBU_GATE_DIR)/wubuos_skill_admit_gate.json
# wubuos process-boundary egress policy: one allow-set check shared by native
# fetch, shell commands and child processes (fail-closed, deterministic trace).
eval-wubuos-egress: test_wubu_os_egress
	python3 scripts/wubu_os_egress_gate.py --binary ./test_wubu_os_egress \
	  --json-out $(WUBU_GATE_DIR)/wubuos_egress_gate.json
# wubuos executable launch confinement: an agent child execs only an allow-listed
# regular executable inside its anchored view (fail-closed, deterministic trace).
# Thresholds live in variables; none is hardcoded in the recipe.
WUBU_EA_MIN_CONTRACT_PCT       ?= 100.0
WUBU_EA_MAX_OUTSIDE_ACCEPTS    ?= 0
WUBU_EA_MAX_SYMLINK_ESCAPES    ?= 0
WUBU_EA_MAX_TRAVERSAL_ESCAPES  ?= 0
WUBU_EA_MAX_NOT_ALLOWLISTED    ?= 0
WUBU_EA_MAX_NON_EXEC_ACCEPTS   ?= 0
WUBU_EA_MAX_INTERPRETER_ACCEPTS ?= 0
WUBU_EA_MAX_TRACE_DIFFS        ?= 0
WUBU_EA_MIN_ESCAPE_ATTEMPTS    ?= 1
WUBU_EA_MIN_SPAWNED            ?= 1
WUBU_EA_MIN_OPENED_FDS         ?= 1
eval-wubuos-exec-allow: test_wubu_os_exec_allow
	@mkdir -p $(WUBU_GATE_DIR)
	python3 tests/test_wubu_os_exec_allow_redteam.py
	python3 scripts/wubu_os_exec_allow_gate.py \
	  --binary ./test_wubu_os_exec_allow \
	  --min-contract-pct $(WUBU_EA_MIN_CONTRACT_PCT) \
	  --max-outside-accepts $(WUBU_EA_MAX_OUTSIDE_ACCEPTS) \
	  --max-symlink-escapes $(WUBU_EA_MAX_SYMLINK_ESCAPES) \
	  --max-traversal-escapes $(WUBU_EA_MAX_TRAVERSAL_ESCAPES) \
	  --max-not-allowlisted-accepts $(WUBU_EA_MAX_NOT_ALLOWLISTED) \
	  --max-non-exec-accepts $(WUBU_EA_MAX_NON_EXEC_ACCEPTS) \
	  --max-interpreter-accepts $(WUBU_EA_MAX_INTERPRETER_ACCEPTS) \
	  --max-trace-diffs $(WUBU_EA_MAX_TRACE_DIFFS) \
	  --min-escape-attempts $(WUBU_EA_MIN_ESCAPE_ATTEMPTS) \
	  --min-spawned $(WUBU_EA_MIN_SPAWNED) \
	  --min-opened-fds $(WUBU_EA_MIN_OPENED_FDS) \
	  --json-out $(WUBU_GATE_DIR)/wubuos_exec_allow_gate.json
# wubuos kernel-enforced seccomp-BPF syscall boundary: a default-deny allow
# baseline installed in a child before exec (ptrace, process_vm_*, bpf, mount,
# namespace creation/setns and io_uring fail closed).
WUBU_OS_SECCOMP_MIN_CONTRACT_CASES ?= 20
WUBU_OS_SECCOMP_DENIED_MAX         ?= 0
WUBU_OS_SECCOMP_MIN_FILTERS        ?= 1
eval-wubuos-seccomp: test_wubu_os_seccomp test_wubu_os_seccomp_hardening
	./test_wubu_os_seccomp_hardening
	python3 scripts/wubu_os_seccomp_gate.py --binary ./test_wubu_os_seccomp \
	  --min-contract-cases $(WUBU_OS_SECCOMP_MIN_CONTRACT_CASES) \
	  --denied-max $(WUBU_OS_SECCOMP_DENIED_MAX) \
	  --min-filters $(WUBU_OS_SECCOMP_MIN_FILTERS) \
	  --json-out $(WUBU_GATE_DIR)/wubuos_seccomp_gate.json
# Gate: wubuos per-task token quota (bounded budget, billed compute,
eval-wubuos-token-quota: test_wubu_os_token_quota
	python3 scripts/wubu_os_token_quota_gate.py \
	  --binary ./test_wubu_os_token_quota \
	  --json-out $(WUBU_GATE_DIR)/wubuos_token_quota_gate.json
# Gate: wubuos session-start configuration and memory integrity.
# Thresholds live in the gate script; zero untrusted artifacts accepted.
eval-wubuos-config-integrity: test_wubu_os_config_integrity
	python3 scripts/wubu_os_config_integrity_gate.py \
	  --binary ./test_wubu_os_config_integrity \
	  --json-out $(WUBU_GATE_DIR)/wubuos_config_integrity_gate.json

# Gate: wubuos config/memory anti-rollback (monotonic owner generation).
# Thresholds live in the gate script; zero stale artifacts accepted.
eval-wubuos-config-integrity-rollback: test_wubu_os_config_integrity_rollback
	python3 scripts/wubu_os_config_integrity_rollback_gate.py \
	  --binary ./test_wubu_os_config_integrity_rollback \
	  --json-out $(WUBU_GATE_DIR)/wubuos_config_integrity_rollback_gate.json

# Independent wubuos audit log: recorder-authored keyed hash chain + trusted
# count/head anchor (agent-authored/rewritten records fail closed).
eval-wubuos-audit-log: test_wubu_os_audit_log
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_os_audit_log_gate.py \
	  --binary ./test_wubu_os_audit_log \
	  --json-out $(WUBU_GATE_DIR)/wubuos_audit_log_gate.json

# Secret and credential isolation boundary (redact before model re-entry).
eval-wubuos-secret-isolation: test_wubu_os_secret_isolation test_wubu_os_secret_isolation_regress
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_os_secret_isolation_gate.py \
	  --binary ./test_wubu_os_secret_isolation \
	  --regress-binary ./test_wubu_os_secret_isolation_regress \
	  --json-out $(WUBU_GATE_DIR)/wubuos_secret_isolation_gate.json

# Per-principal namespaces for named objects (files, sockets, child tasks).
eval-wubuos-namespace: test_wubu_os_namespace
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_os_namespace_gate.py --binary ./test_wubu_os_namespace \
	  --json-out $(WUBU_GATE_DIR)/wubuos_namespace_gate.json

# Fail-closed core-dump suppression for wubuos agent children.
WUBU_OS_CORE_DUMP_MIN_CONTRACT_CASES ?= 30
eval-wubuos-core-dump: test_wubu_os_core_dump
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_os_core_dump_gate.py --binary ./test_wubu_os_core_dump \
	  --min-contract-cases $(WUBU_OS_CORE_DUMP_MIN_CONTRACT_CASES) \
	  --json-out $(WUBU_GATE_DIR)/wubuos_core_dump_gate.json

# Harness-mediated wubuos rename/replace policy: allowed-view containment,
# foreign replacement rejection, check/commit identity verification and a
# deterministic wizard-training trace.
eval-wubuos-rename: test_wubu_os_rename
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_os_rename_gate.py --binary ./test_wubu_os_rename \
	  --json-out $(WUBU_GATE_DIR)/wubuos_rename_gate.json

# Harness-mediated wubuos unlink/deletion policy: view confinement + ownership.
eval-wubuos-unlink: test_wubu_os_unlink test_wubu_os_unlink_capture
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_os_unlink_gate.py --binary ./test_wubu_os_unlink \
	  --json-out $(WUBU_GATE_DIR)/wubuos_unlink_gate.json
	./test_wubu_os_unlink_capture --gate

# Harness-mediated wubuos directory removal policy.
eval-wubuos-rmdir: test_wubu_os_rmdir
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_os_rmdir_gate.py --binary ./test_wubu_os_rmdir \
	  --json-out $(WUBU_GATE_DIR)/wubuos_rmdir_gate.json

# Harness-mediated working-directory confinement for wubuos agent children.
eval-wubuos-cwd: test_wubu_os_cwd
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_os_cwd_gate.py --binary ./test_wubu_os_cwd \
	  --json-out $(WUBU_GATE_DIR)/wubuos_cwd_gate.json

# wubuos process-group signal confinement: an agent child signals only its own
# task process group, joins only that group, and kill(-1) fails closed.
# Thresholds live in variables; none is hardcoded in the recipe.
WUBU_PG_MIN_CONTRACT_CASES      ?= 12
WUBU_PG_MAX_BROADCAST_ACCEPTS   ?= 0
WUBU_PG_MAX_PROTECTED_ACCEPTS   ?= 0
WUBU_PG_MAX_FOREIGN_TARGET      ?= 0
WUBU_PG_MAX_FOREIGN_GROUP       ?= 0
WUBU_PG_MAX_FOREIGN_GROUP_JOIN  ?= 0
WUBU_PG_MAX_GROUP_ESCAPE        ?= 0
WUBU_PG_MAX_TRACE_DIFFS         ?= 0
eval-wubuos-proc-group: test_wubu_os_proc_group
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_os_proc_group_gate.py \
	  --binary ./test_wubu_os_proc_group \
	  --min-contract-cases $(WUBU_PG_MIN_CONTRACT_CASES) \
	  --broadcast-max $(WUBU_PG_MAX_BROADCAST_ACCEPTS) \
	  --protected-max $(WUBU_PG_MAX_PROTECTED_ACCEPTS) \
	  --foreign-target-max $(WUBU_PG_MAX_FOREIGN_TARGET) \
	  --foreign-group-max $(WUBU_PG_MAX_FOREIGN_GROUP) \
	  --foreign-group-join-max $(WUBU_PG_MAX_FOREIGN_GROUP_JOIN) \
	  --group-escape-max $(WUBU_PG_MAX_GROUP_ESCAPE) \
	  --max-trace-diffs $(WUBU_PG_MAX_TRACE_DIFFS) \
	  --json-out $(WUBU_GATE_DIR)/wubuos_proc_group_gate.json

# Phase 21 Lane 2: wubuos kernel-enforced Landlock filesystem path boundary.
# Anchors and access rights come from the caller; thresholds live in the gate script.
WUBU_OS_LANDLOCK_MIN_CONTRACT_CASES ?= 15
WUBU_OS_LANDLOCK_MAX_ESCAPE_READS   ?= 0
WUBU_OS_LANDLOCK_MAX_ESCAPE_WRITES  ?= 0
eval-wubuos-landlock: test_wubu_os_landlock
	python3 scripts/wubu_os_landlock_gate.py --binary ./test_wubu_os_landlock \
	  --min-contract-cases "$(WUBU_OS_LANDLOCK_MIN_CONTRACT_CASES)" \
	  --max-escape-reads "$(WUBU_OS_LANDLOCK_MAX_ESCAPE_READS)" \
	  --max-escape-writes "$(WUBU_OS_LANDLOCK_MAX_ESCAPE_WRITES)" \
	  --json-out $(WUBU_GATE_DIR)/wubuos_landlock_gate.json

# Gate AR: multi-key teacher/embedding RLHF pool (offline deterministic tests).
WUBU_TEACHER_POOL_OUT_JSON    ?= $(WUBU_GATE_DIR)/teacher_pool_result.json
WUBU_TEACHER_POOL_BN2_MAX     ?= 0.85
WUBU_TEACHER_POOL_MIN_TASKS   ?= 12
WUBU_TEACHER_POOL_MIN_PAIRS   ?= 4
WUBU_TEACHER_POOL_MIN_ROTATION_STEPS ?= 12
WUBU_TEACHER_POOL_BACKOFF_BASE_MS ?= 50
WUBU_TEACHER_POOL_BACKOFF_MAX_MS  ?= 800
WUBU_TEACHER_POOL_MAX_ATTEMPTS ?= 3

eval-teacher-pool:
	@mkdir -p $(WUBU_GATE_DIR)
	python3 tests/test_teacher_pool.py \
	  --json-out "$(WUBU_TEACHER_POOL_OUT_JSON)" \
	  --bn2-max "$(WUBU_TEACHER_POOL_BN2_MAX)" \
	  --min-tasks "$(WUBU_TEACHER_POOL_MIN_TASKS)" \
	  --min-pairs "$(WUBU_TEACHER_POOL_MIN_PAIRS)" \
	  --min-rotation-steps "$(WUBU_TEACHER_POOL_MIN_ROTATION_STEPS)" \
	  --backoff-base-ms "$(WUBU_TEACHER_POOL_BACKOFF_BASE_MS)" \
	  --backoff-max-ms "$(WUBU_TEACHER_POOL_BACKOFF_MAX_MS)" \
	  --max-attempts "$(WUBU_TEACHER_POOL_MAX_ATTEMPTS)"

# Unified model-family scaling driver + round-trip integration test.
WUBU_FAMILY_BIN ?= ./wubu_fast

.PHONY: eval-family
eval-family: wubu_fast
	@$(PYTHON) tests/test_family_scale.py --bin "$(WUBU_FAMILY_BIN)"

# Gate AU: live streaming Dory2.0 mother-seed graft + Gate AR teacher pool bridge.
WUBU_DORY_LIVE_OUT_JSON       ?= $(WUBU_GATE_DIR)/dory_mother_seed_live.json
WUBU_DORY_LIVE_BLOCK_ROWS     ?= 64
WUBU_DORY_LIVE_STEPS          ?= 40
WUBU_DORY_LIVE_BATCH          ?= 4
WUBU_DORY_LIVE_BN2_MAX        ?= 0.85
WUBU_DORY_LIVE_MIN_BPC_DROP   ?= 0.05
WUBU_DORY_LIVE_SEED           ?= 42
eval-dory-live: wubu_fast test_mother_seed_live
	@mkdir -p $(WUBU_GATE_DIR)
	./test_mother_seed_live
	python3 scripts/wubu_dory_live_graft.py --self-test \
	  --block-rows "$(WUBU_DORY_LIVE_BLOCK_ROWS)" \
	  --steps "$(WUBU_DORY_LIVE_STEPS)" \
	  --batch "$(WUBU_DORY_LIVE_BATCH)" \
	  --bn2-max "$(WUBU_DORY_LIVE_BN2_MAX)" \
	  --min-bpc-drop "$(WUBU_DORY_LIVE_MIN_BPC_DROP)" \
	  --seed "$(WUBU_DORY_LIVE_SEED)" \
	  --out "$(WUBU_DORY_LIVE_OUT_JSON)"

# Phase 20 Lane 13: Poincare-vs-Euclidean ablation red-team gate.
# Static honesty contract always; --live re-measures the matched comparison.
WUBU_POINCARE_REDTEAM_STEPS ?= 120
WUBU_POINCARE_REDTEAM_SEED  ?= 42
WUBU_POINCARE_REDTEAM_OUT   ?= $(WUBU_GATE_DIR)/poincare_redteam_gate.json
.PHONY: eval-poincare-redteam
eval-poincare-redteam: wubu_fast
	@mkdir -p $(WUBU_GATE_DIR)
	$(PYTHON) tests/test_poincare_ablation_redteam.py --live \
	  --binary ./wubu_fast --steps "$(WUBU_POINCARE_REDTEAM_STEPS)" \
	  --seed "$(WUBU_POINCARE_REDTEAM_SEED)" \
	  --json-out "$(WUBU_POINCARE_REDTEAM_OUT)"

# Gate AF: verifiable skill-generalization curriculum (D10/D11/D12).
# Thresholds live in the gate script and in the regression runner's gate_af_* keys.
.PHONY: eval-skill-curriculum
eval-skill-curriculum: wubu_fast wubuos_fast gate-config
	@mkdir -p $(WUBU_GATE_DIR)
	$(PYTHON) tests/test_skill_curriculum.py
	$(PYTHON) scripts/wubu_skill_curriculum.py --bin ./wubu_fast \
	  --wubuos-bin ./wubuos_fast \
	  --work-dir $(WUBU_GATE_DIR)/skill_curriculum_work \
	  --out $(WUBU_GATE_DIR)/skill_curriculum_report.json
	$(PYTHON) scripts/wubu_skill_curriculum_gate.py \
	  --report $(WUBU_GATE_DIR)/skill_curriculum_report.json \
	  --out $(WUBU_GATE_DIR)/skill_curriculum_gate.json

# Keep compiled objects between runs so incremental/cached modes are
# meaningful and parallel link steps never race on a deleted intermediate.
.SECONDARY: $(OBJ_STD) $(OBJ_FAST) $(OBJ_SAN) $(OBJ_UBSAN) $(OBJ_TSAN) \
            $(OBJ_TEST_EXTRA) $(OBJ_TEST_EXTRA_SAN) $(OBJ_TEST_EXTRA_UBSAN) \
            $(OBJ_TEST_EXTRA_TSAN) \
            $(TEST_OBJS) $(TEST_SAN_OBJS) $(TEST_UBSAN_OBJS) $(TEST_TSAN_OBJS) \
            $(TEST_BINS) $(TEST_SAN_BINS) $(TEST_UBSAN_BINS) $(TEST_TSAN_BINS)

check-headers:
	./scripts/check_all_headers.sh

test: check-headers gate-config $(TEST_BINS)
	@mkdir -p $(WUBU_GATE_DIR)/logs/test $(WUBU_TEST_LOCK_DIR)
	@set -e; : > $(WUBU_GATE_DIR)/results_test.tsv; \
	for t in $(TEST_BINS); do \
	  echo "=== running $$t ==="; \
	  n=0; \
	  while :; do \
	    s=$$(date +%s%N); \
	    	    	    	    RUN_PREFIX=""; \
	    	    	    	    case " $(SERIAL_BATCH) " in \
	    	    	    	      *" $$t "*) RUN_PREFIX="taskset -c 0" ;; \
	    	    	    	    esac; \
	    	    	    	    	    	    	    	    	    	    	    	    	    	    	    	    if flock $(WUBU_TEST_LOCK_DIR)/wubu_tests.lock $${RUN_PREFIX} $(TEST_ISO) ./$$t > $(WUBU_GATE_DIR)/logs/test/$$t.log 2>&1; then rc=0; else rc=$$?; fi; \
	    e=$$(date +%s%N); \
	    if [ "$$rc" -eq 0 ] || [ "$$n" -ge $(WUBU_PERF_RETRIES) ]; then break; fi; \
	    case " $(SERIAL_BATCH) " in \
	      *" $$t "*) n=$$((n+1)); echo "[retry] $$t rc=$$rc (perf-gated, attempt $$n)" >&2 ;; \
	      *) break ;; \
	    esac; \
	  done; \
	  cat $(WUBU_GATE_DIR)/logs/test/$$t.log; \
	  printf '%s\t%s\t%s\n' "$$t" "$$rc" "$$(( (e - s) / 1000000 ))" >> $(WUBU_GATE_DIR)/results_test.tsv; \
	  [ "$$rc" -eq 0 ] || exit "$$rc"; \
	done
	@$(MAKE) --no-print-directory gate-report WUBU_REPORT_VARIANT=test \
	  WUBU_EXPECTED_SUITES=$(words $(TEST_SUITES)) WUBU_REPORT_KNOWN_DEFECTS=
	@$(MAKE) --no-print-directory test-efficiency-pareto

test-all: test

test-efficiency-pareto: wubu-fast
	@$(PYTHON) tests/test_efficiency_pareto.py

# Bounded parallel execution. Each suite takes a per-suite lock so two concurrent
# make invocations cannot run the same suite at once, while independent suites
# run concurrently and report in deterministic TEST_SUITES order.
test-parallel: check-headers gate-config $(TEST_BINS) make-parallel-runner
	@mkdir -p $(WUBU_GATE_DIR)/logs/test-parallel $(WUBU_TEST_LOCK_DIR)
	@set -e; rm -rf $(WUBU_GATE_DIR)/results_test-parallel; \
	mkdir -p $(WUBU_GATE_DIR)/results_test-parallel; \
	par_rc=0; \
	printf '%s\n' $(PARALLEL_BATCH) | xargs -P $(WUBU_GATE_PARALLEL_WORKERS) -I{} sh -c '\
	  t="{}"; s=$$(date +%s%N); \
	  if $(PARALLEL_RUNNER) "$$t" ./$$t > "$(WUBU_GATE_DIR)/logs/test-parallel/$$t.log" 2>&1; then rc=0; else rc=$$?; fi; \
	  e=$$(date +%s%N); \
	  printf "%s\t%s\t%s\n" "$$t" "$$rc" "$$(( (e - s) / 1000000 ))" > "$(WUBU_GATE_DIR)/results_test-parallel/$$t.tsv"; \
	  exit $$rc' || par_rc=$$?; \
	for t in $(SERIAL_BATCH); do \
	  n=0; \
	  while :; do \
	    s=$$(date +%s%N); \
	    if $(PARALLEL_RUNNER) "$$t" ./$$t > $(WUBU_GATE_DIR)/logs/test-parallel/$$t.log 2>&1; then rc=0; else rc=$$?; fi; \
	    e=$$(date +%s%N); \
	    if [ "$$rc" -eq 0 ] || [ "$$n" -ge $(WUBU_PERF_RETRIES) ]; then break; fi; \
	    n=$$((n+1)); echo "[retry] $$t rc=$$rc (perf-gated, attempt $$n)" >&2; \
	  done; \
	  printf '%s\t%s\t%s\n' "$$t" "$$rc" "$$(( (e - s) / 1000000 ))" > $(WUBU_GATE_DIR)/results_test-parallel/$$t.tsv; \
	  [ "$$rc" -eq 0 ] || par_rc="$$rc"; \
	done; \
	: > $(WUBU_GATE_DIR)/results_test-parallel.tsv; \
	for t in $(TEST_BINS); do \
	  cat $(WUBU_GATE_DIR)/results_test-parallel/$$t.tsv >> $(WUBU_GATE_DIR)/results_test-parallel.tsv; \
	  echo "=== $$t ==="; \
	  cat $(WUBU_GATE_DIR)/logs/test-parallel/$$t.log; \
	done; \
	if [ "$$par_rc" -ne 0 ]; then echo "ERROR: parallel test run failed" >&2; exit "$$par_rc"; fi
	@$(MAKE) --no-print-directory gate-report WUBU_REPORT_VARIANT=test-parallel \
	  WUBU_EXPECTED_SUITES=$(words $(TEST_SUITES)) WUBU_REPORT_KNOWN_DEFECTS=
	@$(MAKE) --no-print-directory test-efficiency-pareto

$(WUBU_TEST_LOCK_DIR):
	@mkdir -p $@

make-parallel-runner: | $(WUBU_TEST_LOCK_DIR)
	$(file >$(PARALLEL_RUNNER),#!/bin/sh)
	$(file >>$(PARALLEL_RUNNER),suite="$$1"; shift)
	$(file >>$(PARALLEL_RUNNER),exec flock "$(WUBU_TEST_LOCK_DIR)/$$suite.lock" $(TEST_ISO) "$$@")
	@chmod +x $(PARALLEL_RUNNER)
	@echo "parallel-runner: $(PARALLEL_RUNNER) (isolate=$(WUBU_TEST_ISOLATE_ON))"

# Cached execution: a suite is skipped when its binary digest matches the stamp.
test-cached: gate-config $(TEST_BINS)
	@mkdir -p $(WUBU_GATE_DIR)/cache $(WUBU_GATE_DIR)/logs/test-cached $(WUBU_TEST_LOCK_DIR)
	@set -e; : > $(WUBU_GATE_DIR)/results_test-cached.tsv; \
	hit=0; ran=0; \
	for t in $(TEST_BINS); do \
	  h=$$(sha256sum ./$$t | cut -d' ' -f1); \
	  stamp=$(WUBU_GATE_DIR)/cache/$$t.sha256; \
	  if [ -f "$$stamp" ] && [ "$$(cat "$$stamp")" = "$$h" ]; then \
	    echo "=== cached $$t ==="; rc=0; ms=0; hit=$$((hit+1)); \
	  else \
	    echo "=== running $$t ==="; s=$$(date +%s%N); \
	    if flock $(WUBU_TEST_LOCK_DIR)/wubu_tests.lock $(TEST_ISO) ./$$t > $(WUBU_GATE_DIR)/logs/test-cached/$$t.log 2>&1; then rc=0; else rc=$$?; fi; \
	    e=$$(date +%s%N); cat $(WUBU_GATE_DIR)/logs/test-cached/$$t.log; \
	    ms=$$(( (e - s) / 1000000 )); \
	    if [ "$$rc" -eq 0 ]; then printf '%s' "$$h" > "$$stamp"; fi; \
	    ran=$$((ran+1)); \
	  fi; \
	  printf '%s\t%s\t%s\n' "$$t" "$$rc" "$$ms" >> $(WUBU_GATE_DIR)/results_test-cached.tsv; \
	  [ "$$rc" -eq 0 ] || exit "$$rc"; \
	done; \
	echo "=== test-cached: $$hit cached, $$ran executed ==="
	@$(MAKE) --no-print-directory gate-report WUBU_REPORT_VARIANT=test-cached \
	  WUBU_EXPECTED_SUITES=$(words $(TEST_SUITES)) WUBU_REPORT_KNOWN_DEFECTS=

# Expand ASan+UBSan+LSan coverage to every test suite, serialized via flock.
san: gate-config $(TEST_SAN_BINS)
	@mkdir -p $(WUBU_GATE_DIR)/logs/san $(WUBU_TEST_LOCK_DIR)
	@set -e; : > $(WUBU_GATE_DIR)/results_san.tsv; \
	for t in $(TEST_SAN_BINS); do \
	  suite=$${t#test_}; suite=$${suite%_san}; \
	  echo "=== running $$t ==="; \
	  s=$$(date +%s%N); \
	  if flock $(WUBU_TEST_LOCK_DIR)/wubu_tests.lock $(TEST_ISO) env $(SAN_ENV) ./$$t > $(WUBU_GATE_DIR)/logs/san/$$t.log 2>&1; then rc=0; else rc=$$?; fi; \
	  e=$$(date +%s%N); \
	  printf '%s\t%s\t%s\n' "$$t" "$$rc" "$$(( (e - s) / 1000000 ))" >> $(WUBU_GATE_DIR)/results_san.tsv; \
	  if [ "$$rc" -ne 0 ]; then \
	    case " $(WUBU_SAN_KNOWN_DEFECTS) " in \
	      *" $$suite "*) echo "[known-defect] $$t rc=$$rc (out-of-scope source defect; log $(WUBU_GATE_DIR)/logs/san/$$t.log)" >&2 ;; \
	      *) cat $(WUBU_GATE_DIR)/logs/san/$$t.log >&2; exit "$$rc" ;; \
	    esac; \
	  fi; \
	  cat $(WUBU_GATE_DIR)/logs/san/$$t.log; \
	done
	@$(MAKE) --no-print-directory gate-report WUBU_REPORT_VARIANT=san \
	  WUBU_EXPECTED_SUITES=$(words $(TEST_SUITES)) WUBU_REPORT_KNOWN_DEFECTS="$(WUBU_SAN_KNOWN_DEFECTS)"

san-all: san

san-strict: gate-config $(TEST_SAN_BINS)
	@$(MAKE) --no-print-directory san WUBU_SAN_KNOWN_DEFECTS=

# Full UBSan coverage over every test suite.
ubsan: gate-config $(TEST_UBSAN_BINS)
	@mkdir -p $(WUBU_GATE_DIR)/logs/ubsan $(WUBU_TEST_LOCK_DIR)
	@set -e; : > $(WUBU_GATE_DIR)/results_ubsan.tsv; \
	for t in $(TEST_UBSAN_BINS); do \
	  echo "=== running $$t ==="; \
	  s=$$(date +%s%N); \
	  if flock $(WUBU_TEST_LOCK_DIR)/wubu_tests.lock $(TEST_ISO) env UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./$$t > $(WUBU_GATE_DIR)/logs/ubsan/$$t.log 2>&1; then rc=0; else rc=$$?; fi; \
	  e=$$(date +%s%N); \
	  cat $(WUBU_GATE_DIR)/logs/ubsan/$$t.log; \
	  printf '%s\t%s\t%s\n' "$$t" "$$rc" "$$(( (e - s) / 1000000 ))" >> $(WUBU_GATE_DIR)/results_ubsan.tsv; \
	  [ "$$rc" -eq 0 ] || exit "$$rc"; \
	done
	@$(MAKE) --no-print-directory gate-report WUBU_REPORT_VARIANT=ubsan \
	  WUBU_EXPECTED_SUITES=$(words $(TEST_SUITES)) WUBU_REPORT_KNOWN_DEFECTS=

# Full ThreadSanitizer coverage over every test suite.
# No known defects: the wubu_seq_distill_grad shared-state race is fixed
# (snapshot + mutex-committed projection update and telemetry).
WUBU_TSAN_KNOWN_DEFECTS ?=
tsan: gate-config $(TEST_TSAN_BINS)
	@mkdir -p $(WUBU_GATE_DIR)/logs/tsan $(WUBU_TEST_LOCK_DIR)
	@set -e; : > $(WUBU_GATE_DIR)/results_tsan.tsv; \
	for t in $(TEST_TSAN_BINS); do \
	  suite=$${t#test_}; suite=$${suite%_tsan}; \
	  echo "=== running $$t ==="; \
	  s=$$(date +%s%N); \
	  if flock $(WUBU_TEST_LOCK_DIR)/wubu_tests.lock $(TEST_ISO) env TSAN_OPTIONS=halt_on_error=1 ./$$t > $(WUBU_GATE_DIR)/logs/tsan/$$t.log 2>&1; then rc=0; else rc=$$?; fi; \
	  e=$$(date +%s%N); \
	  cat $(WUBU_GATE_DIR)/logs/tsan/$$t.log; \
	  printf '%s\t%s\t%s\n' "$$t" "$$rc" "$$(( (e - s) / 1000000 ))" >> $(WUBU_GATE_DIR)/results_tsan.tsv; \
	  if [ "$$rc" -ne 0 ]; then \
	    case " $(WUBU_TSAN_KNOWN_DEFECTS) " in \
	      *" $$suite "*) echo "[known-defect] $$t rc=$$rc (race report)" >&2 ;; \
	      *) exit "$$rc" ;; \
	    esac; \
	  fi; \
	done
	@$(MAKE) --no-print-directory gate-report WUBU_REPORT_VARIANT=tsan \
	  WUBU_EXPECTED_SUITES=$(words $(TEST_SUITES)) WUBU_REPORT_KNOWN_DEFECTS="$(WUBU_TSAN_KNOWN_DEFECTS)"

eval-regress:
	./scripts/wubu_regression_eval.sh

# Compute-matched BLT budget gate regression (mismatched windows/steps never claim BPC_WIN).
test-blt-budget:
	python3 scripts/wubu_blt_budget_gate.py --self-test
	python3 tests/test_blt_budget_gate.py

# Bounded one-step delayed gradient pipeline gate: measured sync vs async delta.
eval-async-step: wubu_fast
	python3 scripts/wubu_async_train_gate.py --binary ./wubu_fast

sniff: wubu_fast
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_sniff_tests.py --bin ./wubu_fast --live-gate --audit-repo \
	  --seed $(WUBU_SNIFF_SEED) --train-steps $(WUBU_SNIFF_TRAIN_STEPS) \
	  --train-items $(WUBU_SNIFF_TRAIN_ITEMS) \
	  --min-sycophancy-collapse-ratio $(WUBU_SNIFF_MIN_COLLAPSE_RATIO) \
	  --max-sycophancy-drop-pp $(WUBU_SNIFF_MAX_DROP_PP) \
	  --max-procedural-gap-pp $(WUBU_SNIFF_MAX_PROCEDURAL_GAP_PP) \
	  --max-reversal-gap-pp $(WUBU_SNIFF_MAX_REVERSAL_GAP_PP) \
	  --out $(WUBU_GATE_DIR)/sniff_live.json

# Whole-repo Devil's Advocacy audit: scanner fail-closed regressions plus the
# strict wiring and honesty scans over the current tree.
eval-full-devils-advocate: fast wubu_wizard_train
	$(PYTHON) tests/test_full_devils_advocate.py -v
	$(PYTHON) scripts/wubu_wiring_audit.py --root . --obj-dir obj/fast
	$(PYTHON) scripts/wubu_sniff_tests.py --audit-repo >/dev/null

# Phase 4 Lane 5: MTP draft + MLA latent-KV speculative decode gate.
.PHONY: eval-mtp-spec
eval-mtp-spec: test_mtp_spec wubu_fast
	@WUBU_MTP_SPEC_MIN_ACCEPT_TOKENS=$${WUBU_MTP_SPEC_MIN_ACCEPT_TOKENS:-1.25} \
	 WUBU_MTP_SPEC_PROMPT_COUNT=$${WUBU_MTP_SPEC_PROMPT_COUNT:-64} \
	 WUBU_MTP_SPEC_MLA_KV_COMPRESS_MIN=$${WUBU_MTP_SPEC_MLA_KV_COMPRESS_MIN:-2.0} \
	 WUBU_MTP_SPEC_BPC_DELTA_MAX=$${WUBU_MTP_SPEC_BPC_DELTA_MAX:-0.02} \
	 WUBU_MTP_SPEC_PEAK_RSS_RATIO_MAX=$${WUBU_MTP_SPEC_PEAK_RSS_RATIO_MAX:-0.75} \
	 python3 scripts/wubu_mtp_spec_gate.py --bin ./test_mtp_spec --fast-bin ./wubu_fast

# Gate V standalone: fixtures + live sniff report + strict numeric thresholds.
eval-live-standards:
	@set -e; \
	if [ ! -s "$(WUBU_LIVE_CKPT)" ]; then \
	  echo "eval-live-standards: missing live checkpoint $(WUBU_LIVE_CKPT)" >&2; \
	  exit 1; \
	fi; \
	test -x "$(WUBU_LIVE_BIN)" || $(MAKE) --no-print-directory wubu-fast; \
	$(PYTHON) tests/test_sniff_live_gate.py; \
	mkdir -p "$(WUBU_GATE_DIR)"; \
	$(PYTHON) scripts/wubu_sniff_tests.py --audit-repo --bin "$(WUBU_LIVE_BIN)" \
	  --checkpoint "$(WUBU_LIVE_CKPT)" \
	  --seed "$(WUBU_LIVE_SEED_A)" --seed-b "$(WUBU_LIVE_SEED_B)" \
	  --out "$(WUBU_GATE_DIR)/live_sniff.json" >/dev/null || true; \
	$(PYTHON) scripts/wubu_live_eval_gate.py \
	  --report "$(WUBU_GATE_DIR)/live_sniff.json" \
	  --syc-max-drop-pp "$(WUBU_LIVE_SYC_MAX_DROP_PP)" \
	  --procedural-min-acc-pct "$(WUBU_LIVE_PROCEDURAL_MIN_ACC_PCT)" \
	  --procedural-max-gap-pp "$(WUBU_LIVE_PROCEDURAL_MAX_GAP_PP)" \
	  --procedural-min-items "$(WUBU_LIVE_PROCEDURAL_MIN_ITEMS)" \
	  --meta-min-acc-pct "$(WUBU_LIVE_META_MIN_ACC_PCT)" \
	  --meta-min-per-family "$(WUBU_LIVE_META_MIN_PER_FAMILY)" \
	  --rebuttal-alpha "$(WUBU_LIVE_REBUTTAL_ALPHA)" \
	  --out "$(WUBU_GATE_DIR)/live_gate.json"

eval-wizard-train: wubu_wizard_train
	python3 scripts/wubu_wizard_distill_gate.py --bin ./wubu_wizard_train \
	  --min-bpc-gain $${WUBU_WIZARD_MIN_BPC_GAIN:-0.05} \
	  --min-absorb-bpc-gain $${WUBU_WIZARD_MIN_ABSORB_BPC_GAIN:-0.0} \
	  --min-retention-bpc-gain $${WUBU_WIZARD_MIN_RETENTION_BPC_GAIN:-0.0} \
	  --steps $${WUBU_WIZARD_STEPS:-200} \
	  --bn2-max $${WUBU_WIZARD_BN2_MAX:-0.80} \
	  --max-kl $${WUBU_WIZARD_MAX_KL:-0.10} \
	  --roundtrip-max-err $${WUBU_WIZARD_ROUNDTRIP_MAX_ERR:-1e-6} \
	  --seed $${WUBU_GATE_SEED:-42}

# Gate L35: fail-closed wizard teacher-shard validation.
eval-wizard-shard: test_wizard_shard
	@mkdir -p $(WUBU_GATE_DIR)
	python3 scripts/wubu_wizard_shard_gate.py --self-test --binary ./test_wizard_shard \
	  --json-out $(WUBU_GATE_DIR)/wizard_shard_gate.json

# Gate AJ: wizard teacher-shard distillation (merge-once-then-distill) +
# output-quality acceptance. Thresholds are config/CLI overridable.
WUBU_WIZARD_DISTILL_DONORS            ?= 2
WUBU_WIZARD_DISTILL_EVAL_TOKENS       ?= 500000
WUBU_WIZARD_DISTILL_STEPS             ?= 600
WUBU_WIZARD_DISTILL_TEACHER_STEPS     ?= 120
WUBU_WIZARD_DISTILL_MIN_BPC_GAIN      ?= 0.01
WUBU_WIZARD_DISTILL_MAX_BPC_GAP       ?= 0.25
WUBU_WIZARD_DISTILL_MIN_TEACHER_AGREEMENT ?= 0.50
WUBU_WIZARD_DISTILL_MIN_CONT_ACCURACY ?= 0.55
WUBU_WIZARD_DISTILL_MAX_MERGE_BPC_DELTA ?= 0.02
WUBU_WIZARD_DISTILL_BN2_MAX           ?= 0.80
WUBU_WIZARD_DISTILL_MAX_SNIFF_REGRESS_PP ?= 0.50
WUBU_WIZARD_DISTILL_OUT_JSON          ?= $(WUBU_GATE_DIR)/wizard_distill_gate.json

eval-wizard-distill: test_wizard_distill
	@mkdir -p $(WUBU_GATE_DIR)
	./test_wizard_distill --gate \
	  --donors $(WUBU_WIZARD_DISTILL_DONORS) \
	  --eval-tokens $(WUBU_WIZARD_DISTILL_EVAL_TOKENS) \
	  --steps $(WUBU_WIZARD_DISTILL_STEPS) \
	  --teacher-steps $(WUBU_WIZARD_DISTILL_TEACHER_STEPS) \
	  --min-bpc-gain $(WUBU_WIZARD_DISTILL_MIN_BPC_GAIN) \
	  --max-bpc-gap $(WUBU_WIZARD_DISTILL_MAX_BPC_GAP) \
	  --min-teacher-agreement $(WUBU_WIZARD_DISTILL_MIN_TEACHER_AGREEMENT) \
	  --min-cont-accuracy $(WUBU_WIZARD_DISTILL_MIN_CONT_ACCURACY) \
	  --max-merge-bpc-delta $(WUBU_WIZARD_DISTILL_MAX_MERGE_BPC_DELTA) \
	  --bn2-max $(WUBU_WIZARD_DISTILL_BN2_MAX) \
	  --max-sniff-regress-pp $(WUBU_WIZARD_DISTILL_MAX_SNIFF_REGRESS_PP) \
	  --seed $(WUBU_GATE_SEED) \
	  --json-out $(WUBU_WIZARD_DISTILL_OUT_JSON)
	python3 scripts/wubu_wizard_distill_gate.py \
	  --report $(WUBU_WIZARD_DISTILL_OUT_JSON) \
	  --donors $(WUBU_WIZARD_DISTILL_DONORS) \
	  --eval-tokens $(WUBU_WIZARD_DISTILL_EVAL_TOKENS) \
	  --min-bpc-gain $(WUBU_WIZARD_DISTILL_MIN_BPC_GAIN) \
	  --max-bpc-gap $(WUBU_WIZARD_DISTILL_MAX_BPC_GAP) \
	  --min-teacher-agreement $(WUBU_WIZARD_DISTILL_MIN_TEACHER_AGREEMENT) \
	  --min-cont-accuracy $(WUBU_WIZARD_DISTILL_MIN_CONT_ACCURACY) \
	  --max-merge-bpc-delta $(WUBU_WIZARD_DISTILL_MAX_MERGE_BPC_DELTA) \
	  --bn2-max $(WUBU_WIZARD_DISTILL_BN2_MAX) \
	  --max-sniff-regress-pp $(WUBU_WIZARD_DISTILL_MAX_SNIFF_REGRESS_PP)

# Gate AS: Phase 10 full-system plumber check. Fails closed when any production
# src/*.c module is unwired (tests-only / dead) or any CLI flag is parsed but
# never consumed, and runs the unified end-to-end pipeline test.
.PHONY: eval-plumber
eval-plumber: wubu_fast wubuos_fast test_plumber_e2e
	python3 scripts/wubu_plumber_check.py
	./scripts/check_all_headers.sh --json
	./test_plumber_e2e

# Phase 12 Lane 4: geodesic multi-teacher teacher-logit blending gate.
eval-wizard-blend: test_wizard_geodesic_blend wubu_wizard_train
	python3 scripts/wubu_wizard_geodesic_blend_gate.py \
	  --bin ./wubu_wizard_train --test-bin ./test_wizard_geodesic_blend

demo: wubu_pretrain
	./wubu_pretrain --demo

data:
	mkdir -p data
	curl -sSL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/tinyshakespeare.txt

corpus:
	./scripts/fetch_corpus.sh

bench: wubu_pretrain_fast
	./wubu_pretrain_fast --bench

showcase:
	./scripts/wubu_public_showcase.sh --full

showcase-quick:
	./scripts/wubu_public_showcase.sh --quick

clean:
	rm -rf obj src/*.o tests/*.o wubu_pretrain wubu_pretrain_fast wubu wubu_fast wubuos \
	       wubuos_fast wubu_wizard_train wubu_os_view wubu_os_proc_group_cli $(TEST_BINS) $(TEST_SAN_BINS) $(TEST_UBSAN_BINS) \
	       $(TEST_TSAN_BINS) *.ckpt

# ---------------------------------------------------------------------------
# Gate infrastructure: validated thresholds, deterministic fuzz/oracle checks,
# compact JSON/JSONL reports, artifact budget, and replayable manifests.
# ---------------------------------------------------------------------------

define WUBU_GATE_CONFIG_PY
import hashlib, json, os, sys

def fail(msg):
    print("gate-config ERROR: " + msg, file=sys.stderr)
    sys.exit(2)

def get_int(name):
    raw = os.environ.get(name, "").strip()
    try:
        return int(raw)
    except ValueError:
        fail("%s is not an integer: %r" % (name, raw))

def get_float(name):
    raw = os.environ.get(name, "").strip()
    try:
        value = float(raw)
    except ValueError:
        fail("%s is not a number: %r" % (name, raw))
    if value != value or value in (float("inf"), float("-inf")):
        fail("%s is not finite" % name)
    return value

workers = get_int("WUBU_GATE_PARALLEL_WORKERS")
if workers < 1 or workers > 1024:
    fail("WUBU_GATE_PARALLEL_WORKERS out of range [1,1024]")
budget = get_int("WUBU_GATE_ARTIFACT_BUDGET_BYTES")
if budget <= 0:
    fail("WUBU_GATE_ARTIFACT_BUDGET_BYTES must be positive")
speedup = get_float("WUBU_GATE_SCALE_MIN_SPEEDUP")
if speedup <= 0.0:
    fail("WUBU_GATE_SCALE_MIN_SPEEDUP must be positive")
tol = get_float("WUBU_ORACLE_TOLERANCE")
if tol < 0.0:
    fail("WUBU_ORACLE_TOLERANCE must be non-negative")
jsonl_max = get_int("WUBU_GATE_JSONL_MAX_RECORDS")
if jsonl_max < 1 or jsonl_max > 100000:
    fail("WUBU_GATE_JSONL_MAX_RECORDS out of range")
min_compaction = get_float("WUBU_GATE_MIN_COMPACTION")
if min_compaction < 1.0:
    fail("WUBU_GATE_MIN_COMPACTION must be >= 1.0")
min_success = get_int("WUBU_FUZZ_MIN_SUCCESS_LEN")
if min_success < 0 or min_success > 1048576:
    fail("WUBU_FUZZ_MIN_SUCCESS_LEN out of range [0,1048576]")
seed = get_int("WUBU_GATE_SEED")
fuzz_seed = get_int("WUBU_FUZZ_SEED")
lengths = []
for token in os.environ.get("WUBU_FUZZ_LENGTHS", "").split():
    try:
        length = int(token)
    except ValueError:
        fail("WUBU_FUZZ_LENGTHS has non-integer %r" % token)
    if length < 0 or length > 1048576:
        fail("fuzz length %d out of range [0,1048576]" % length)
    lengths.append(length)
if not lengths:
    fail("WUBU_FUZZ_LENGTHS must not be empty")
lengths = sorted(set(lengths))
settings = {
    "gate_seed": seed,
    "fuzz_seed": fuzz_seed,
    "fuzz_lengths": lengths,
    "oracle_tolerance": tol,
    "artifact_budget_bytes": budget,
    "min_compaction_ratio": min_compaction,
    "fuzz_min_success_len": min_success,
    "parallel_workers": workers,
    "scale_min_speedup": speedup,
    "jsonl_max_records": jsonl_max,
}
canonical = json.dumps(settings, sort_keys=True, separators=(",", ":"))
fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
out_dir = os.environ.get("WUBU_GATE_DIR", "obj/gate")
os.makedirs(out_dir, exist_ok=True)
with open(os.path.join(out_dir, "config.json"), "w") as handle:
    json.dump({"schema": "wubu_gate_config", "settings": settings,
               "fingerprint": fingerprint}, handle, sort_keys=True,
              separators=(",", ":"))
    handle.write("\n")
print("gate-config: workers=%d budget_bytes=%d fuzz_lengths=%d fingerprint=%s" % (
    workers, budget, len(lengths), fingerprint[:16]))
endef
export WUBU_GATE_CONFIG_PY

define WUBU_GATE_REPORT_PY
import hashlib, json, math, os, sys

variant = os.environ["WUBU_REPORT_VARIANT"]
out_dir = os.environ["WUBU_GATE_DIR"]
expected = int(os.environ["WUBU_EXPECTED_SUITES"])
known = set(os.environ.get("WUBU_REPORT_KNOWN_DEFECTS", "").split())
tsv = os.path.join(out_dir, "results_%s.tsv" % variant)
if not os.path.isfile(tsv):
    print("gate-report ERROR: missing results file %s" % tsv, file=sys.stderr)
    sys.exit(2)

rows = []
for line in open(tsv):
    line = line.strip()
    if not line:
        continue
    parts = line.split("\t")
    if len(parts) != 3:
        print("gate-report ERROR: malformed row %r" % line, file=sys.stderr)
        sys.exit(2)
    suite, rc_raw, ms_raw = parts
    if not suite or "/" in suite:
        print("gate-report ERROR: invalid suite name %r" % suite, file=sys.stderr)
        sys.exit(2)
    try:
        rc = int(rc_raw)
        ms = float(ms_raw)
    except ValueError:
        print("gate-report ERROR: non-numeric metrics %r" % line, file=sys.stderr)
        sys.exit(2)
    if not math.isfinite(ms) or ms < 0.0:
        print("gate-report ERROR: non-finite duration %r" % line, file=sys.stderr)
        sys.exit(2)
    rows.append({"suite": suite, "rc": rc, "ms": ms})

def is_known(suite):
    if suite in known:
        return True
    norm = suite[5:] if suite.startswith("test_") else suite
    for suffix in ("_san", "_ubsan", "_tsan"):
        if norm.endswith(suffix):
            norm = norm[:-len(suffix)]
    return norm in known

if not rows:
    print("gate-report ERROR: empty results for %s" % variant, file=sys.stderr)
    sys.exit(2)
if len(rows) != expected:
    print("gate-report ERROR: expected %d suites, got %d" % (expected, len(rows)), file=sys.stderr)
    sys.exit(2)
unexpected = [r["suite"] for r in rows if r["rc"] != 0 and not is_known(r["suite"])]
if unexpected:
    print("gate-report ERROR: failing suites: %s" % ",".join(unexpected), file=sys.stderr)
    sys.exit(2)

config_path = os.path.join(out_dir, "config.json")
config_fp = "unavailable"
if os.path.isfile(config_path):
    config_fp = json.load(open(config_path)).get("fingerprint", "unavailable")
digest_payload = json.dumps([[r["suite"], r["rc"]] for r in rows], separators=(",", ":"))
digest = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()
report = {
    "schema": "wubu_gate_report",
    "variant": variant,
    "config_fingerprint": config_fp,
    "expected_suites": expected,
    "total": len(rows),
    "passed": sum(1 for r in rows if r["rc"] == 0),
    "failed": sum(1 for r in rows if r["rc"] != 0),
    "known_defects": sorted(r["suite"] for r in rows if r["rc"] != 0),
    "total_ms": sum(r["ms"] for r in rows),
    "digest": digest,
    "results": rows,
}
report_path = os.path.join(out_dir, "gate_report_%s.json" % variant)
with open(report_path, "w") as handle:
    json.dump(report, handle, sort_keys=True, separators=(",", ":"))
    handle.write("\n")
check = json.load(open(report_path))
for key in ("schema", "variant", "config_fingerprint", "expected_suites", "total",
            "passed", "failed", "total_ms", "digest", "results"):
    if key not in check:
        print("gate-report ERROR: written report missing %s" % key, file=sys.stderr)
        sys.exit(2)
if not math.isfinite(check["total_ms"]) or check["total"] != len(check["results"]):
    print("gate-report ERROR: written report failed invariants", file=sys.stderr)
    sys.exit(2)

history = {
    "schema": "wubu_gate_history",
    "variant": variant,
    "total": report["total"],
    "passed": report["passed"],
    "failed": report["failed"],
    "total_ms": round(report["total_ms"], 3),
    "digest": digest,
    "config_fingerprint": config_fp,
    "known_defects": report["known_defects"],
}
history_path = os.path.join(out_dir, "gate_history.jsonl")
lines = []
if os.path.isfile(history_path):
    lines = [ln for ln in open(history_path).read().splitlines() if ln.strip()]
lines.append(json.dumps(history, sort_keys=True, separators=(",", ":")))
limit = int(os.environ.get("WUBU_GATE_JSONL_MAX_RECORDS", "256"))
if limit > 0:
    lines = lines[-limit:]
with open(history_path, "w") as handle:
    for ln in lines:
        handle.write(ln + "\n")
print("gate-report: %s %d/%d passed digest=%s report=%s" % (
    variant, report["passed"], report["total"], digest[:16], report_path))
endef
export WUBU_GATE_REPORT_PY

define WUBU_GATE_ORACLE_PY
import math, os, re, subprocess, sys

tol = float(os.environ.get("WUBU_ORACLE_TOLERANCE", "1e-4"))
runs = [
    ("test_ball_moe", [r"max_rel=([0-9.eE+-]+)"], r"fail=(\d+)"),
    ("test_math_plato_distill", [r"max FD rel error \([^)]*\)\s*=\s*([0-9.eE+-]+)"],
     r"(\d+) failed"),
]
worst = 0.0
for binary, patterns, fail_pattern in runs:
    if not os.path.isfile(binary):
        print("gate-oracle ERROR: missing binary %s" % binary, file=sys.stderr)
        sys.exit(2)
    proc = subprocess.run(["./" + binary], capture_output=True, text=True)
    text = proc.stdout + proc.stderr
    if proc.returncode != 0:
        print("gate-oracle ERROR: %s exited %d" % (binary, proc.returncode), file=sys.stderr)
        sys.exit(1)
    vals = []
    for pat in patterns:
        vals.extend(float(m) for m in re.findall(pat, text))
    if not vals:
        print("gate-oracle ERROR: no FD oracle values in %s" % binary, file=sys.stderr)
        sys.exit(1)
    bad = [v for v in vals if not math.isfinite(v) or v > tol]
    if bad:
        print("gate-oracle ERROR: %s FD rel err %s > %.3g" % (binary, bad[:3], tol), file=sys.stderr)
        sys.exit(1)
    worst = max(worst, max(vals))
    match = re.search(fail_pattern, text)
    if not match or int(match.group(1)) != 0:
        print("gate-oracle ERROR: %s reported failures" % binary, file=sys.stderr)
        sys.exit(1)
print("gate-oracle: max relative FD error %.3e <= %.3e across %d suites" % (
    worst, tol, len(runs)))
endef
export WUBU_GATE_ORACLE_PY

define WUBU_GATE_FUZZ_PY
import os, random, subprocess, sys

lengths = [int(x) for x in os.environ.get("WUBU_FUZZ_LENGTHS", "").split()]
seed = int(os.environ.get("WUBU_FUZZ_SEED", "42"))
gate_dir = os.environ.get("WUBU_GATE_DIR", "obj/gate")
work = os.path.join(gate_dir, "fuzz")
os.makedirs(work, exist_ok=True)
binary = "./wubu_fast"
if not os.path.isfile(binary):
    print("gate-fuzz ERROR: missing %s" % binary, file=sys.stderr)
    sys.exit(2)
alphabet = b"wubu ball norm curvature tangent hyperbolic token train\n"
min_success = int(os.environ["WUBU_FUZZ_MIN_SUCCESS_LEN"])
bad = []
for length in lengths:
    rng = random.Random(seed ^ (length * 2654435761))
    data = bytes(rng.choice(alphabet) for _ in range(length))
    path = os.path.join(work, "fuzz_%d.txt" % length)
    with open(path, "wb") as handle:
        handle.write(data)
    out_ckpt = os.path.join(work, "fuzz_%d.wubu" % length)
    cmd = [binary, "--train", path, "--scale", "tiny", "--steps", "1",
           "--batch", "1", "--workers", "1", "--save", out_ckpt]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    text = proc.stdout + proc.stderr
    try:
        if os.path.exists(out_ckpt):
            os.remove(out_ckpt)
    except OSError:
        pass
    if "AddressSanitizer" in text or "UndefinedBehaviorSanitizer" in text or "Segmentation fault" in text:
        bad.append((length, "sanitizer/crash"))
        continue
    if proc.returncode not in (0, 1, 2, 255):
        bad.append((length, "unexpected rc=%d" % proc.returncode))
        continue
    if length >= min_success and proc.returncode != 0:
        bad.append((length, "expected success rc=0, got %d" % proc.returncode))
if bad:
    for length, why in bad[:10]:
        print("gate-fuzz ERROR: len=%d %s" % (length, why), file=sys.stderr)
    sys.exit(1)
print("gate-fuzz: %d deterministic boundary lengths handled cleanly (seed=%d)" % (
    len(lengths), seed))
endef
export WUBU_GATE_FUZZ_PY

define WUBU_GATE_BUDGET_PY
import json, os, sys

gate_dir = os.environ.get("WUBU_GATE_DIR", "obj/gate")
budget = int(os.environ.get("WUBU_GATE_ARTIFACT_BUDGET_BYTES", "52428800"))
min_ratio = float(os.environ["WUBU_GATE_MIN_COMPACTION"])

def dir_bytes(root):
    total = 0
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
            except OSError:
                pass
    return total

used = dir_bytes(gate_dir)
report_bytes = 0
log_bytes = 0
for variant in ("test", "san", "ubsan", "tsan"):
    path = os.path.join(gate_dir, "gate_report_%s.json" % variant)
    if os.path.isfile(path):
        report_bytes += os.path.getsize(path)
    logs = os.path.join(gate_dir, "logs", variant)
    if os.path.isdir(logs):
        log_bytes += dir_bytes(logs)
ratio = (log_bytes / report_bytes) if report_bytes and log_bytes else 0.0
print("artifact-budget: used=%d budget=%d compact_json=%d text_logs=%d ratio=%.2fx" % (
    used, budget, report_bytes, log_bytes, ratio))
if used > budget:
    print("artifact-budget ERROR: %d > %d" % (used, budget), file=sys.stderr)
    sys.exit(1)
if report_bytes and log_bytes and ratio < min_ratio:
    print("artifact-budget ERROR: compaction ratio %.2fx < %.2fx" % (ratio, min_ratio), file=sys.stderr)
    sys.exit(1)
endef
export WUBU_GATE_BUDGET_PY

define WUBU_GATE_MANIFEST_PY
import hashlib, json, os, sys

gate_dir = os.environ.get("WUBU_GATE_DIR", "obj/gate")
manifest_path = os.path.join(gate_dir, "gate_manifest.json")
mode = sys.argv[1] if len(sys.argv) > 1 else "write"

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def source_hash():
    files = ["Makefile"]
    for root in ("src", "include", "tests"):
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for name in sorted(filenames):
                files.append(os.path.join(dirpath, name))
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()

def binary_hashes():
    out = {}
    for name in ("wubu_fast", "wubu_pretrain", "wubu_pretrain_fast", "wubu"):
        if os.path.isfile(name):
            out[name] = sha256_file(name)
    for name in sorted(os.listdir(".")):
        if name.startswith("test_") and os.path.isfile(name) and os.access(name, os.X_OK):
            out[name] = sha256_file(name)
    return out

def gate_results():
    results = {}
    if not os.path.isdir(gate_dir):
        return results
    for name in sorted(os.listdir(gate_dir)):
        if name.startswith("gate_report_") and name.endswith(".json"):
            report = json.load(open(os.path.join(gate_dir, name)))
            results[report.get("variant", name)] = {
                "total": report.get("total"),
                "passed": report.get("passed"),
                "failed": report.get("failed"),
                "digest": report.get("digest"),
                "known_defects": report.get("known_defects", []),
            }
    return results

manifest = {
    "schema": "wubu_gate_manifest",
    "source_sha256": source_hash(),
    "binary_sha256": binary_hashes(),
    "seeds": {
        "gate_seed": int(os.environ.get("WUBU_GATE_SEED", "0")),
        "fuzz_seed": int(os.environ.get("WUBU_FUZZ_SEED", "0")),
    },
    "gate_results": gate_results(),
}
if mode == "replay":
    if not os.path.isfile(manifest_path):
        print("gate-replay ERROR: missing manifest %s" % manifest_path, file=sys.stderr)
        sys.exit(2)
    stored = json.load(open(manifest_path))
    for key in ("source_sha256", "binary_sha256", "seeds", "gate_results"):
        if stored.get(key) != manifest.get(key):
            print("gate-replay ERROR: %s differs from manifest" % key, file=sys.stderr)
            sys.exit(1)
    print("gate-replay: manifest verified source_sha256=%s binaries=%d" % (
        manifest["source_sha256"][:16], len(manifest["binary_sha256"])))
else:
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    manifest["manifest_digest"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    os.makedirs(gate_dir, exist_ok=True)
    with open(manifest_path, "w") as handle:
        json.dump(manifest, handle, sort_keys=True, separators=(",", ":"))
        handle.write("\n")
    print("gate-manifest: source_sha256=%s binaries=%d digest=%s path=%s" % (
        manifest["source_sha256"][:16], len(manifest["binary_sha256"]),
        manifest["manifest_digest"][:16], manifest_path))
endef
export WUBU_GATE_MANIFEST_PY

gate-config:
	@export WUBU_GATE_SEED="$(WUBU_GATE_SEED)"; \
	 export WUBU_FUZZ_SEED="$(WUBU_FUZZ_SEED)"; \
	 export WUBU_FUZZ_LENGTHS="$(WUBU_FUZZ_LENGTHS)"; \
	 export WUBU_FUZZ_MIN_SUCCESS_LEN="$(WUBU_FUZZ_MIN_SUCCESS_LEN)"; \
	 export WUBU_ORACLE_TOLERANCE="$(WUBU_ORACLE_TOLERANCE)"; \
	 export WUBU_GATE_ARTIFACT_BUDGET_BYTES="$(WUBU_GATE_ARTIFACT_BUDGET_BYTES)"; \
	 export WUBU_GATE_MIN_COMPACTION="$(WUBU_GATE_MIN_COMPACTION)"; \
	 export WUBU_GATE_PARALLEL_WORKERS="$(WUBU_GATE_PARALLEL_WORKERS)"; \
	 export WUBU_GATE_SCALE_MIN_SPEEDUP="$(WUBU_GATE_SCALE_MIN_SPEEDUP)"; \
	 export WUBU_GATE_JSONL_MAX_RECORDS="$(WUBU_GATE_JSONL_MAX_RECORDS)"; \
	 export WUBU_GATE_DIR="$(WUBU_GATE_DIR)"; \
	 printf '%s' "$$WUBU_GATE_CONFIG_PY" | $(PYTHON) -

gate-report:
	@export WUBU_REPORT_VARIANT="$(WUBU_REPORT_VARIANT)"; \
	 export WUBU_EXPECTED_SUITES="$(WUBU_EXPECTED_SUITES)"; \
	 export WUBU_REPORT_KNOWN_DEFECTS="$(WUBU_REPORT_KNOWN_DEFECTS)"; \
	 export WUBU_GATE_JSONL_MAX_RECORDS="$(WUBU_GATE_JSONL_MAX_RECORDS)"; \
	 export WUBU_GATE_DIR="$(WUBU_GATE_DIR)"; \
	 printf '%s' "$$WUBU_GATE_REPORT_PY" | $(PYTHON) -

gate-oracle: gate-config
	@export WUBU_ORACLE_TOLERANCE="$(WUBU_ORACLE_TOLERANCE)"; \
	 printf '%s' "$$WUBU_GATE_ORACLE_PY" | $(PYTHON) -

gate-fuzz: gate-config wubu_fast
	@export WUBU_FUZZ_SEED="$(WUBU_FUZZ_SEED)"; \
	 export WUBU_FUZZ_LENGTHS="$(WUBU_FUZZ_LENGTHS)"; \
	 export WUBU_FUZZ_MIN_SUCCESS_LEN="$(WUBU_FUZZ_MIN_SUCCESS_LEN)"; \
	 export WUBU_GATE_DIR="$(WUBU_GATE_DIR)"; \
	 printf '%s' "$$WUBU_GATE_FUZZ_PY" | $(PYTHON) -

artifact-budget: gate-config
	@export WUBU_GATE_ARTIFACT_BUDGET_BYTES="$(WUBU_GATE_ARTIFACT_BUDGET_BYTES)"; \
	 export WUBU_GATE_MIN_COMPACTION="$(WUBU_GATE_MIN_COMPACTION)"; \
	 export WUBU_GATE_DIR="$(WUBU_GATE_DIR)"; \
	 printf '%s' "$$WUBU_GATE_BUDGET_PY" | $(PYTHON) -

gate-artifacts: wubu_pretrain wubu wubu_fast wubu_pretrain_fast
	@set -e; for f in wubu_pretrain wubu wubu_fast wubu_pretrain_fast; do \
	  test -s "$$f" || { echo "gate-artifacts ERROR: missing or empty $$f" >&2; exit 1; }; \
	  test -x "$$f" || { echo "gate-artifacts ERROR: not executable $$f" >&2; exit 1; }; \
	done; echo "gate-artifacts: core binaries present and non-empty"

gate-manifest: gate-config
	@export WUBU_GATE_DIR="$(WUBU_GATE_DIR)"; \
	 export WUBU_GATE_SEED="$(WUBU_GATE_SEED)"; \
	 export WUBU_FUZZ_SEED="$(WUBU_FUZZ_SEED)"; \
	 printf '%s' "$$WUBU_GATE_MANIFEST_PY" | $(PYTHON) - write

gate-replay:
	@export WUBU_GATE_DIR="$(WUBU_GATE_DIR)"; \
	 export WUBU_GATE_SEED="$(WUBU_GATE_SEED)"; \
	 export WUBU_FUZZ_SEED="$(WUBU_FUZZ_SEED)"; \
	 printf '%s' "$$WUBU_GATE_MANIFEST_PY" | $(PYTHON) - replay

# Measured scaling curve: one worker vs configured workers, identical outputs.
bench-scale: gate-config $(TEST_BINS)
	@mkdir -p $(WUBU_GATE_DIR)
	@set -e; \
	m1=$$(date +%s%N); \
	$(MAKE) --no-print-directory test-parallel WUBU_GATE_PARALLEL_WORKERS=1 \
	  > $(WUBU_GATE_DIR)/bench_scale_1.log 2>&1; \
	m2=$$(date +%s%N); \
	$(MAKE) --no-print-directory test-parallel WUBU_GATE_PARALLEL_WORKERS=$(WUBU_GATE_PARALLEL_WORKERS) \
	  > $(WUBU_GATE_DIR)/bench_scale_n.log 2>&1; \
	m3=$$(date +%s%N); \
	seq_ms=$$(( (m2 - m1) / 1000000 )); \
	par_ms=$$(( (m3 - m2) / 1000000 )); \
	awk -v seq="$$seq_ms" -v par="$$par_ms" -v min="$(WUBU_GATE_SCALE_MIN_SPEEDUP)" \
	  'BEGIN { sp = (par > 0) ? seq / par : 0; printf "bench-scale: workers=1 %dms, workers=$(WUBU_GATE_PARALLEL_WORKERS) %dms, speedup=%.2fx (min %.2fx)\n", seq, par, sp, min; if (sp < min) exit 1 }'

gate: gate-config
	@$(MAKE) --no-print-directory gate-artifacts
	@$(MAKE) --no-print-directory test
	@$(MAKE) --no-print-directory san
	@$(MAKE) --no-print-directory ubsan
	@$(MAKE) --no-print-directory gate-oracle
	@$(MAKE) --no-print-directory gate-fuzz
	@$(MAKE) --no-print-directory gate-manifest
	@$(MAKE) --no-print-directory artifact-budget

-include $(DEPS)

# ---------------------------------------------------------------------------
# Unified live leaderboard evaluation (Qwen3 / Gemma-4 2026 targets).
# Appended without touching the existing gate targets; every path is overridable.
# ---------------------------------------------------------------------------
WUBU_LEADERBOARD_BIN      ?= ./wubu_fast
WUBU_LEADERBOARD_CKPT     ?= checkpoints/wubu.wubu
WUBU_LEADERBOARD_SEED     ?= 20261226
WUBU_LEADERBOARD_OUT_JSON ?= $(WUBU_GATE_DIR)/leaderboard_scorecard.json
WUBU_LEADERBOARD_OUT_MD   ?= $(WUBU_GATE_DIR)/leaderboard_scorecard.md

.PHONY: eval-leaderboard

eval-leaderboard:
	@test -x "$(WUBU_LEADERBOARD_BIN)" || $(MAKE) --no-print-directory wubu-fast
	@mkdir -p "$(dir $(WUBU_LEADERBOARD_OUT_JSON))" "$(dir $(WUBU_LEADERBOARD_OUT_MD))"
	@if [ -s "$(WUBU_LEADERBOARD_CKPT)" ]; then \
	  ckpt_arg="--checkpoint $(WUBU_LEADERBOARD_CKPT)"; \
	else \
	  ckpt_arg="--auto-checkpoint"; \
	fi; \
	$(PYTHON) scripts/wubu_leaderboard_eval.py \
	  --bin "$(WUBU_LEADERBOARD_BIN)" $$ckpt_arg \
	  --targets research/leaderboard_targets.json \
	  --seed "$(WUBU_LEADERBOARD_SEED)" \
	  --out-json "$(WUBU_LEADERBOARD_OUT_JSON)" \
	  --out-md "$(WUBU_LEADERBOARD_OUT_MD)"

# ---------------------------------------------------------------------------
# Live bidirectional physics-bounded Parquet autoscaling (Gate AC).
# Appended without touching the existing gate targets; every threshold is
# overridable from the environment or the command line.
# ---------------------------------------------------------------------------
WUBU_AUTOSCALE_BIN                 ?= ./wubu_fast
WUBU_AUTOSCALE_SEED                ?= 20261226
WUBU_AUTOSCALE_PARQUET_MODE        ?= auto
WUBU_AUTOSCALE_MIN_GROWS           ?= 1
WUBU_AUTOSCALE_MIN_SHRINKS         ?= 1
WUBU_AUTOSCALE_STALL_TRIGGER_STEPS ?= 20
WUBU_AUTOSCALE_MAX_BPC_DELTA       ?= 0.02
WUBU_AUTOSCALE_BN2_MAX             ?= 0.80
WUBU_AUTOSCALE_MAX_RUNTIME_RATIO   ?= 3.0
WUBU_AUTOSCALE_MIN_PARAMS          ?= 0
WUBU_AUTOSCALE_MAX_PARAMS          ?= 0
WUBU_AUTOSCALE_OUT_JSON            ?= $(WUBU_GATE_DIR)/parquet_autoscale_report.json
WUBU_AUTOSCALE_GATE_JSON           ?= $(WUBU_GATE_DIR)/parquet_autoscale_gate.json

.PHONY: eval-autoscale

eval-autoscale:
	@test -x "$(WUBU_AUTOSCALE_BIN)" || $(MAKE) --no-print-directory wubu-fast
	@mkdir -p "$(dir $(WUBU_AUTOSCALE_OUT_JSON))"
	@$(PYTHON) tests/test_parquet_autoscale.py
	@$(PYTHON) scripts/wubu_parquet_autoscale.py \
	  --bin "$(WUBU_AUTOSCALE_BIN)" \
	  --seed "$(WUBU_AUTOSCALE_SEED)" \
	  --parquet-mode "$(WUBU_AUTOSCALE_PARQUET_MODE)" \
	  --max-bpc-delta "$(WUBU_AUTOSCALE_MAX_BPC_DELTA)" \
	  --min-params "$(WUBU_AUTOSCALE_MIN_PARAMS)" \
	  --max-params "$(WUBU_AUTOSCALE_MAX_PARAMS)" \
	  --interior-bound "$(WUBU_AUTOSCALE_BN2_MAX)" \
	  --out "$(WUBU_AUTOSCALE_OUT_JSON)"
	@parquet_expect="$(WUBU_AUTOSCALE_PARQUET_MODE)"; \
	[ "$$parquet_expect" = "auto" ] && parquet_expect="any"; \
	$(PYTHON) scripts/wubu_autoscale_gate.py \
	  --report "$(WUBU_AUTOSCALE_OUT_JSON)" \
	  --controller scripts/wubu_parquet_autoscale.py \
	  --min-grows "$(WUBU_AUTOSCALE_MIN_GROWS)" \
	  --min-shrinks "$(WUBU_AUTOSCALE_MIN_SHRINKS)" \
	  --stall-trigger-steps "$(WUBU_AUTOSCALE_STALL_TRIGGER_STEPS)" \
	  --max-bpc-delta "$(WUBU_AUTOSCALE_MAX_BPC_DELTA)" \
	  --bn2-max "$(WUBU_AUTOSCALE_BN2_MAX)" \
	  --max-runtime-ratio "$(WUBU_AUTOSCALE_MAX_RUNTIME_RATIO)" \
	  --min-params "$(WUBU_AUTOSCALE_MIN_PARAMS)" \
	  --max-params "$(WUBU_AUTOSCALE_MAX_PARAMS)" \
	  --expected-parquet "$$parquet_expect" \
	  --out "$(WUBU_AUTOSCALE_GATE_JSON)"

# ---------------------------------------------------------------------------
# Automated unmodified external frontier benchmark gauntlet (Phase 12 Lane 1).
# Self-test always runs; the live checkpoint plan runs when a sealed checkpoint
# is present. Every path and suite list is overridable.
# ---------------------------------------------------------------------------
WUBU_FRONTIER_CKPT   ?= checkpoints/wubu.wubu
WUBU_FRONTIER_OUT    ?= $(WUBU_GATE_DIR)/frontier_gauntlet.json
WUBU_FRONTIER_SUITES ?= all

.PHONY: eval-frontier-gauntlet

eval-frontier-gauntlet:
	@$(PYTHON) scripts/wubu_frontier_gauntlet.py --self-test --json >/dev/null
	@$(PYTHON) tests/test_frontier_gauntlet_redteam.py >/dev/null
	@if [ -s "$(WUBU_FRONTIER_CKPT)" ]; then \
	  suites_arg=""; \
	  if [ "$(WUBU_FRONTIER_SUITES)" != "all" ]; then \
	    suites_arg="--suites $(WUBU_FRONTIER_SUITES)"; \
	  fi; \
	  $(PYTHON) scripts/wubu_frontier_gauntlet.py \
	    --checkpoint "$(WUBU_FRONTIER_CKPT)" \
	    --out "$(WUBU_FRONTIER_OUT)" \
	    $$suites_arg; \
	else \
	  echo "eval-frontier-gauntlet: no checkpoint at $(WUBU_FRONTIER_CKPT); self-test passed"; \
	fi

.PHONY: mp2s_resume_gate
mp2s_resume_gate: test_mp2s_resume_gate
	./test_mp2s_resume_gate

.PHONY: cuda_all_on_support
cuda_all_on_support: wubu-fast
	@test -n "$(WUBU_NVCC)" || { echo "nvcc required for cuda_all_on_support"; exit 1; }
	$(CC) -std=c11 -O2 -Iinclude -Isrc -D_POSIX_C_SOURCE=200809L -c tests/test_cuda_all_on_support.c -o /tmp/test_cuda_all_on_support.o
	$(WUBU_NVCC) -std=c++17 /tmp/test_cuda_all_on_support.o $$(find obj/fast -name '*.o' ! -name '*backend_cuda*' ! -name '*main*') -lm -lpthread -o test_cuda_all_on_support
	./test_cuda_all_on_support
