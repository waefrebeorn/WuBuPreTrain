CC      := gcc
CFLAGS  := -std=c11 -O2 -Wall -Wextra -Werror -Iinclude -D_POSIX_C_SOURCE=200809L
LDFLAGS := -lm -lpthread

SRCS := src/wubu_plato_key.c \
        src/wubu_register.c \
        src/wubu_tiling.c \
        src/wubu_space.c \
        src/wubu_hive.c \
        src/wubu_pretrain.c

OBJS := $(SRCS:.c=.o)

.PHONY: all test san demo clean

all: wubu_pretrain test_wubu_pretrain

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

wubu_pretrain: $(OBJS) src/main.o
	$(CC) $(CFLAGS) $(OBJS) src/main.o -o $@ $(LDFLAGS)

test_wubu_pretrain: $(OBJS) tests/test_wubu_pretrain.o
	$(CC) $(CFLAGS) $(OBJS) tests/test_wubu_pretrain.o -o $@ $(LDFLAGS)

test: test_wubu_pretrain
	./test_wubu_pretrain

san:
	$(CC) -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude -D_POSIX_C_SOURCE=200809L $(SRCS) tests/test_wubu_pretrain.c -o test_wubu_pretrain_san $(LDFLAGS)
	./test_wubu_pretrain_san

demo: wubu_pretrain
	./wubu_pretrain --demo

clean:
	rm -f $(OBJS) src/main.o tests/test_wubu_pretrain.o wubu_pretrain test_wubu_pretrain test_wubu_pretrain_san *.ckpt
