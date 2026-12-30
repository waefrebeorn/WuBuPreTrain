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

/* ------------------------------------------------------------------------- */
/* SHA-256 (effect payload digest)                                           */
/* ------------------------------------------------------------------------- */

static uint32_t shell_rotr32(uint32_t x, unsigned n)
{
    return (x >> n) | (x << (32u - n));
}

void shell_put_u32_le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void shell_sha256_block(ShellSha256 *s, const uint8_t *p)
{
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t w[64];
    for (size_t i = 0u; i < 16u; i++) {
        w[i] = ((uint32_t)p[i * 4u] << 24) |
               ((uint32_t)p[i * 4u + 1u] << 16) |
               ((uint32_t)p[i * 4u + 2u] << 8) |
               (uint32_t)p[i * 4u + 3u];
    }
    for (size_t i = 16u; i < 64u; i++) {
        uint32_t s0 = shell_rotr32(w[i - 15u], 7u) ^
                      shell_rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3);
        uint32_t s1 = shell_rotr32(w[i - 2u], 17u) ^
                      shell_rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3];
    uint32_t e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (size_t i = 0u; i < 64u; i++) {
        uint32_t s1 = shell_rotr32(e, 6u) ^ shell_rotr32(e, 11u) ^
                      shell_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + k[i] + w[i];
        uint32_t s0 = shell_rotr32(a, 2u) ^ shell_rotr32(a, 13u) ^
                      shell_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
    s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

void shell_sha256_init(ShellSha256 *s)
{
    s->h[0] = 0x6a09e667u; s->h[1] = 0xbb67ae85u;
    s->h[2] = 0x3c6ef372u; s->h[3] = 0xa54ff53au;
    s->h[4] = 0x510e527fu; s->h[5] = 0x9b05688cu;
    s->h[6] = 0x1f83d9abu; s->h[7] = 0x5be0cd19u;
    s->bits = 0u;
    s->used = 0u;
}

void shell_sha256_update(ShellSha256 *s, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    if (!p || len == 0u) return;
    s->bits += (uint64_t)len * 8ull;
    while (len > 0u) {
        size_t room = 64u - s->used;
        size_t take = (len < room) ? len : room;
        memcpy(s->block + s->used, p, take);
        s->used += take;
        p += take;
        len -= take;
        if (s->used == 64u) {
            shell_sha256_block(s, s->block);
            s->used = 0u;
        }
    }
}

void shell_sha256_final(ShellSha256 *s, uint8_t out[32])
{
    uint64_t bits = s->bits;
    uint8_t pad = 0x80u;
    shell_sha256_update(s, &pad, 1u);
    uint8_t zero = 0u;
    while (s->used != 56u) shell_sha256_update(s, &zero, 1u);
    uint8_t len_be[8];
    for (size_t i = 0u; i < 8u; i++) {
        len_be[i] = (uint8_t)(bits >> (56u - 8u * i));
    }
    for (size_t i = 0u; i < 8u; i++) {
        s->block[s->used++] = len_be[i];
        if (s->used == 64u) {
            shell_sha256_block(s, s->block);
            s->used = 0u;
        }
    }
    for (size_t i = 0u; i < 8u; i++) {
        out[i * 4u] = (uint8_t)(s->h[i] >> 24);
        out[i * 4u + 1u] = (uint8_t)(s->h[i] >> 16);
        out[i * 4u + 2u] = (uint8_t)(s->h[i] >> 8);
        out[i * 4u + 3u] = (uint8_t)(s->h[i]);
    }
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
