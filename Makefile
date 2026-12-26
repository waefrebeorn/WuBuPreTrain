CC      := gcc
COMMON  := -std=c11 -Wall -Wextra -Werror -Iinclude -D_POSIX_C_SOURCE=200809L
DEPFLG  := -MMD -MP
CFLAGS  := $(COMMON) -O2 $(DEPFLG)
FASTFLG := $(COMMON) -O3 -march=native $(DEPFLG)
SANFLG  := $(COMMON) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer $(DEPFLG)
TSANFLG := $(COMMON) -O1 -g -fsanitize=thread -fno-omit-frame-pointer $(DEPFLG)
LDFLAGS := -lm -lpthread

SRCS := src/wubu_plato_key.c \
        src/wubu_plato_absorb.c \
        src/wubu_register.c \
        src/wubu_tiling.c \
        src/wubu_space.c \
        src/wubu_hive.c \
        src/wubu_opt.c \
        src/wubu_pretrain.c \
        src/wubu_bench.c \
        src/wubu_ball_attn.c \
        src/wubu_omni.c \
        src/wubu_kvfs.c \
        src/wubu_kvfs_pager.c \
        src/wubu_rlvr.c \
        src/wubu_kernels.c src/wubu_model.c \
        src/wubu_ball_ssm.c \
        src/wubu_riemann_opt.c \
        src/wubu_byte_patch.c \
        src/wubu_flex_infer.c \
        src/wubu_ball_moe.c \
        src/wubu_bitball.c \
        src/wubu_physics_scale.c \
        src/wubu_wizard_shard.c \
        src/wubu_elastic_loop.c

TEST_EXTRA_SRCS := src/wubu_ball_moe.c \
                   src/wubu_ball_ssm.c \
                   src/wubu_ball_ttc.c \
  src/wubu_flex_train.c \
  src/wubu_bitball.c \
                   src/wubu_curriculum.c \
                   src/wubu_hive_mesh.c \
                   src/wubu_kernels.c \
                   src/wubu_omni_reason.c \
                   src/wubu_omni_systems.c \
                   src/wubu_omni_unify.c \
                   src/wubu_omni_world.c \
                   src/wubu_riemann_opt.c

TEST_SUITES := ball_moe ball_ssm ball_ttc byte_patch curriculum dory_mother_seed hive_mesh \
               kernels kvfs_pager math_plato_distill mla_canvas omni_bridge omni_reason omni_systems omni_unify \
               omni_world physics_scale plato_absorb riemann_opt rlvr_kvfs_tool wubu_pretrain
TEST_BINS     := $(addprefix test_,$(TEST_SUITES))
TEST_SAN_BINS := $(addsuffix _san,$(TEST_BINS))
TEST_OBJS     := $(addprefix obj/std/tests/test_,$(addsuffix .o,$(TEST_SUITES)))
TEST_SAN_OBJS := $(addprefix obj/san/tests/test_,$(addsuffix .o,$(TEST_SUITES)))

OBJ_STD  := $(patsubst %.c,obj/std/%.o,$(SRCS))
OBJ_FAST := $(patsubst %.c,obj/fast/%.o,$(SRCS))
OBJ_SAN  := $(patsubst %.c,obj/san/%.o,$(SRCS))
OBJ_TSAN := $(patsubst %.c,obj/tsan/%.o,$(SRCS))
OBJ_TEST_EXTRA     := $(patsubst %.c,obj/std/%.o,$(TEST_EXTRA_SRCS))
OBJ_TEST_EXTRA_SAN := $(patsubst %.c,obj/san/%.o,$(TEST_EXTRA_SRCS))

DEPS := $(OBJ_STD:.o=.d) $(OBJ_FAST:.o=.d) $(OBJ_SAN:.o=.d) \
        $(OBJ_TEST_EXTRA:.o=.d) $(OBJ_TEST_EXTRA_SAN:.o=.d) \
        obj/std/src/main.d obj/fast/src/main.d \
        obj/std/src/wubu_main.d obj/fast/src/wubu_main.d \
        $(TEST_OBJS:.o=.d) $(TEST_SAN_OBJS:.o=.d) \
        obj/tsan/tests/test_wubu_pretrain.d

.PHONY: all fast wubu-model wubu-fast stream test test-all san san-all tsan eval-regress demo bench data corpus clean check-headers

all: wubu_pretrain wubu test_wubu_pretrain test_flex_train test_standards_gate test_flex_infer test_bitball test_mla_canvas

obj/std/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

obj/std/src/wubu_bitball.o: CFLAGS := $(FASTFLG)
obj/std/tests/test_bitball.o: CFLAGS := $(FASTFLG)

obj/fast/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(FASTFLG) -c $< -o $@

obj/san/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(SANFLG) -c $< -o $@

obj/tsan/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(TSANFLG) -c $< -o $@

wubu_pretrain: $(OBJ_STD) obj/std/src/main.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

wubu_pretrain_fast: $(OBJ_FAST) obj/fast/src/main.o
	$(CC) $(FASTFLG) $^ -o $@ $(LDFLAGS)

fast: wubu_pretrain_fast wubu_fast

wubu: $(OBJ_STD) obj/std/src/wubu_main.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

wubu_fast: $(OBJ_FAST) obj/fast/src/wubu_main.o
	$(CC) $(FASTFLG) $^ -o $@ $(LDFLAGS)

wubu-model: wubu
wubu-fast: wubu_fast

stream: wubu_fast
	mkdir -p checkpoints
	python3 scripts/stream_parquet.py --dataset HuggingFaceFW/fineweb-edu --config sample-10BT \
	  | ./wubu_fast --stream-stdin --ring-kb 256 --scale base --steps 500 --batch 16 --workers 4 \
	    --val data/wubu_val.txt --live-probes --save checkpoints/wubu.wubu --save-opt

test_%: $(OBJ_STD) $(OBJ_TEST_EXTRA) obj/std/tests/test_%.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

check-headers:
	./scripts/check_all_headers.sh

test: check-headers $(TEST_BINS)
	@set -e; for t in $(TEST_BINS); do \
	  echo "=== running $$t ==="; \
	  ./$$t; \
	done

test-all: test

test-all: $(TEST_BINS)
	@set -e; for t in $(TEST_BINS); do \
	  echo "=== running $$t ==="; \
	  ./$$t; \
	done

test_%_san: $(OBJ_SAN) $(OBJ_TEST_EXTRA_SAN) obj/san/tests/test_%.o
	$(CC) $(SANFLG) $^ -o $@ $(LDFLAGS)

test_flex_train_san: obj/san/src/wubu_flex_train.o obj/san/tests/test_flex_train.o
	$(CC) $(SANFLG) $^ -o $@ $(LDFLAGS)

san: test_wubu_pretrain_san test_kvfs_pager_san test_plato_absorb_san test_flex_train_san test_omni_bridge_san test_rlvr_kvfs_tool_san test_mla_canvas_san test_physics_scale_san test_dory_mother_seed_san test_math_plato_distill_san
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_wubu_pretrain_san
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_kvfs_pager_san
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_plato_absorb_san
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_flex_train_san
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_omni_bridge_san
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_rlvr_kvfs_tool_san
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_mla_canvas_san
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_physics_scale_san
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_dory_mother_seed_san
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_math_plato_distill_san

san-all: san

san-all: $(TEST_SAN_BINS)
	@set -e; for t in $(TEST_SAN_BINS); do \
	  echo "=== running $$t ==="; \
	  ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./$$t; \
	done

test_wubu_pretrain_tsan: $(OBJ_TSAN) obj/tsan/tests/test_wubu_pretrain.o
	$(CC) $(TSANFLG) $^ -o $@ $(LDFLAGS)

tsan: test_wubu_pretrain_tsan
	TSAN_OPTIONS=halt_on_error=1 ./test_wubu_pretrain_tsan

eval-regress:
	./scripts/wubu_regression_eval.sh

demo: wubu_pretrain
	./wubu_pretrain --demo

data:
	mkdir -p data
	curl -sSL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/tinyshakespeare.txt

corpus:
	./scripts/fetch_corpus.sh

bench: wubu_pretrain_fast
	./wubu_pretrain_fast --bench

clean:
	rm -rf obj src/*.o tests/*.o wubu_pretrain wubu_pretrain_fast wubu wubu_fast \
	       $(TEST_BINS) $(TEST_SAN_BINS) test_wubu_pretrain_tsan *.ckpt

-include $(DEPS)
