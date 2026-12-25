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
        src/wubu_model.c \
        src/wubu_flex_infer.c

OBJ_STD  := $(patsubst %.c,obj/std/%.o,$(SRCS))
OBJ_FAST := $(patsubst %.c,obj/fast/%.o,$(SRCS))
OBJ_SAN  := $(patsubst %.c,obj/san/%.o,$(SRCS))
OBJ_TSAN := $(patsubst %.c,obj/tsan/%.o,$(SRCS))

DEPS := $(OBJ_STD:.o=.d) $(OBJ_FAST:.o=.d) $(OBJ_SAN:.o=.d) \
        obj/std/src/main.d obj/fast/src/main.d \
        obj/std/src/wubu_main.d obj/fast/src/wubu_main.d \
        obj/std/tests/test_wubu_pretrain.d obj/san/tests/test_wubu_pretrain.d \
        obj/std/tests/test_kvfs_pager.d obj/san/tests/test_kvfs_pager.d \
        obj/std/tests/test_plato_absorb.d obj/san/tests/test_plato_absorb.d \
        obj/std/tests/test_flex_infer.d obj/san/tests/test_flex_infer.d

TEST_SUITES   := wubu_pretrain kvfs_pager plato_absorb flex_infer
TEST_BINS     := $(addprefix test_,$(TEST_SUITES))
TEST_SAN_BINS := $(addsuffix _san,$(TEST_BINS))

.PHONY: all fast wubu-model wubu-fast stream test test-all san san-all tsan eval-regress demo bench data corpus clean

all: wubu_pretrain wubu test_wubu_pretrain

obj/std/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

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

test_wubu_pretrain: $(OBJ_STD) obj/std/tests/test_wubu_pretrain.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

test_kvfs_pager: obj/std/src/wubu_kvfs_pager.o obj/std/tests/test_kvfs_pager.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

test_plato_absorb: $(OBJ_STD) obj/std/tests/test_plato_absorb.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

test_flex_infer: $(OBJ_STD) obj/std/tests/test_flex_infer.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

test: test_wubu_pretrain test_kvfs_pager test_plato_absorb test_flex_infer
	./test_wubu_pretrain
	./test_kvfs_pager
	./test_plato_absorb
	./test_flex_infer

test-all: $(TEST_BINS)
	@set -e; for t in $(TEST_BINS); do \
	  echo "=== $$t ==="; \
	  ./$$t; \
	done

test_wubu_pretrain_san: $(OBJ_SAN) obj/san/tests/test_wubu_pretrain.o
	$(CC) $(SANFLG) $^ -o $@ $(LDFLAGS)

test_kvfs_pager_san: obj/san/src/wubu_kvfs_pager.o obj/san/tests/test_kvfs_pager.o
	$(CC) $(SANFLG) $^ -o $@ $(LDFLAGS)

test_plato_absorb_san: $(OBJ_SAN) obj/san/tests/test_plato_absorb.o
	$(CC) $(SANFLG) $^ -o $@ $(LDFLAGS)

test_flex_infer_san: $(OBJ_SAN) obj/san/tests/test_flex_infer.o
	$(CC) $(SANFLG) $^ -o $@ $(LDFLAGS)

san: test_wubu_pretrain_san test_kvfs_pager_san test_plato_absorb_san test_flex_infer_san
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_wubu_pretrain_san
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_kvfs_pager_san
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_plato_absorb_san
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_flex_infer_san

san-all: $(TEST_SAN_BINS)
	@set -e; for t in $(TEST_SAN_BINS); do \
	  echo "=== $$t ==="; \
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
	rm -rf obj src/*.o tests/*.o wubu_pretrain wubu_pretrain_fast wubu wubu_fast test_wubu_pretrain test_wubu_pretrain_san test_wubu_pretrain_tsan test_kvfs_pager test_kvfs_pager_san test_plato_absorb test_plato_absorb_san test_flex_infer test_flex_infer_san *.ckpt

-include $(DEPS)
