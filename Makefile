CC      := gcc
CFLAGS  := -std=c11 -O2 -Wall -Wextra -Werror -Iinclude -D_POSIX_C_SOURCE=200809L
FASTFLG := -std=c11 -O3 -march=native -Wall -Wextra -Werror -Iinclude -D_POSIX_C_SOURCE=200809L
LDFLAGS := -lm -lpthread

SRCS := src/wubu_plato_key.c \
        src/wubu_register.c \
        src/wubu_tiling.c \
        src/wubu_space.c \
        src/wubu_hive.c \
        src/wubu_opt.c \
        src/wubu_pretrain.c \
        src/wubu_bench.c \
        src/wubu_model.c

OBJS := $(SRCS:.c=.o)

.PHONY: all fast wubu-model wubu-fast stream test san demo bench data corpus clean

all: wubu_pretrain wubu test_wubu_pretrain

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

wubu_pretrain: $(OBJS) src/main.o
	$(CC) $(CFLAGS) $(OBJS) src/main.o -o $@ $(LDFLAGS)

wubu_pretrain_fast: $(SRCS) src/main.c
	$(CC) $(FASTFLG) $(SRCS) src/main.c -o $@ $(LDFLAGS)

fast: wubu_pretrain_fast

wubu: $(OBJS) src/wubu_main.o
	$(CC) $(CFLAGS) $(OBJS) src/wubu_main.o -o $@ $(LDFLAGS)

wubu_fast: $(SRCS) src/wubu_main.c
	$(CC) $(FASTFLG) $(SRCS) src/wubu_main.c -o $@ $(LDFLAGS)

wubu-model: wubu
wubu-fast: wubu_fast

stream: wubu_fast
	mkdir -p checkpoints
	python3 scripts/stream_parquet.py --dataset HuggingFaceFW/fineweb-edu --config sample-10BT \
	  | ./wubu_fast --stream-stdin --ring-kb 256 --scale base --steps 500 --batch 16 --workers 4 \
	    --val data/wubu_val.txt --live-probes --save checkpoints/wubu.wubu --save-opt

test_wubu_pretrain: $(OBJS) tests/test_wubu_pretrain.o
	$(CC) $(CFLAGS) $(OBJS) tests/test_wubu_pretrain.o -o $@ $(LDFLAGS)

test: test_wubu_pretrain
	./test_wubu_pretrain

san:
	$(CC) -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude -D_POSIX_C_SOURCE=200809L $(SRCS) tests/test_wubu_pretrain.c -o test_wubu_pretrain_san $(LDFLAGS)
	./test_wubu_pretrain_san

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
	rm -f $(OBJS) src/main.o src/wubu_main.o tests/test_wubu_pretrain.o wubu_pretrain wubu_pretrain_fast wubu wubu_fast test_wubu_pretrain test_wubu_pretrain_san *.ckpt
