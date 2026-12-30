/*
 * wubu_os_shell_util.c -- time, hashing, CRC32, durable write and path helpers
 *
 * Leaf of the wubu_os_shell session manager; cross-leaf contracts
 * live in wubu_os_shell_internal.h.
 */
#include "wubu_os_shell_internal.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* Time / hashing / small utilities                                          */
/* ------------------------------------------------------------------------- */

uint64_t shell_now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)(ts.tv_nsec / 1000);
}

void shell_sleep_us(uint64_t us)
{
    struct timespec ts;
    ts.tv_sec = (time_t)(us / 1000000ull);
    ts.tv_nsec = (long)((us % 1000000ull) * 1000ull);
    (void)nanosleep(&ts, NULL);
}

static uint64_t shell_fnv_mix_byte(uint64_t h, unsigned char c)
{
    h ^= (uint64_t)c;
    h *= 1099511628211ull;
    return h;
}

uint64_t shell_fnv_mix_u64(uint64_t h, uint64_t v)
{
    for (uint32_t i = 0u; i < 8u; i++) {
        h = shell_fnv_mix_byte(h, (unsigned char)((v >> (i * 8u)) & 0xFFu));
    }
    return h;
}

uint64_t shell_fnv_mix_str(uint64_t h, const char *s)
{
    if (!s) s = "";
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h = shell_fnv_mix_byte(h, *p);
    }
    return shell_fnv_mix_byte(h, 0u);
}

uint64_t shell_state_seed(const char *session_id, const char *root)
{
    uint64_t h = 1469598103934665603ull;
    h = shell_fnv_mix_str(h, session_id);
    h = shell_fnv_mix_str(h, root);
    return h;
}

uint32_t shell_crc32(const void *data, size_t len)
{
    const unsigned char *p = (const unsigned char *)data;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = (uint32_t)(-(int)(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

bool shell_write_all(int fd, const void *buf, size_t len)
{
    const unsigned char *p = (const unsigned char *)buf;
    size_t written = 0u;
    while (written < len) {
        ssize_t n = write(fd, p + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        written += (size_t)n;
    }
    return true;
}

int shell_mkdir_p(const char *path, mode_t mode)
{
    char tmp[WUBU_OS_SHELL_PATH_MAX];
    size_t len = strlen(path);
    if (len == 0u || len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1u);
    for (size_t i = 1u; i < len; i++) {
        if (tmp[i] != '/') continue;
        tmp[i] = '\0';
        if (mkdir(tmp, mode) != 0 && errno != EEXIST) return -1;
        tmp[i] = '/';
    }
    if (mkdir(tmp, mode) != 0 && errno != EEXIST) return -1;
    return 0;
}

bool shell_path_within(const char *root, const char *path)
{
    if (!root || !path) return false;
    size_t rlen = strlen(root);
    if (rlen == 0u || strcmp(root, "/") == 0) return false;
    if (strncmp(path, root, rlen) != 0) return false;
    return path[rlen] == '\0' || path[rlen] == '/';
}

bool shell_join_path(char *out, size_t cap, const char *base,
                            const char *leaf)
{
    size_t blen = strlen(base);
    size_t llen = strlen(leaf);
    if (blen + 1u + llen + 1u > cap) return false;
    memcpy(out, base, blen);
    out[blen] = '/';
    memcpy(out + blen + 1u, leaf, llen + 1u);
    return true;
}

/* Split an absolute executable path into parent directory and basename. */
bool shell_split_exec_path(const char *path, char *dir, size_t dir_cap,
                                  char *base, size_t base_cap)
{
    const char *slash = strrchr(path, '/');
    if (!slash) return false;
    size_t dlen = (size_t)(slash - path);
    size_t blen = strlen(slash + 1);
    if (dlen == 0u || blen == 0u) return false;
    if (dlen + 1u > dir_cap || blen + 1u > base_cap) return false;
    memcpy(dir, path, dlen);
    dir[dlen] = '\0';
    memcpy(base, slash + 1, blen + 1u);
    return true;
}
