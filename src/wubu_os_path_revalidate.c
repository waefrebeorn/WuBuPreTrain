/*
 * wubu_os_path_revalidate.c -- Use-time path revalidation for WuBuOS.
 *
 * See include/wubu_os_path_revalidate.h and
 * docs/WUBUOS_PATH_REVALIDATE.md.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif
#include "wubu_os_path_revalidate.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

/* ==========================================================================
 * Minimal self-contained SHA-256 (content and lease integrity digests)
 * ========================================================================== */

typedef struct {
    uint32_t state[8];
    uint64_t bit_count;
    uint8_t  block[64];
    size_t   block_len;
} PathRevalSha256;

static uint32_t rotr32(uint32_t x, uint32_t n)
{
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(PathRevalSha256 *ctx, const uint8_t block[64])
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
    for (uint32_t i = 0; i < 16u; i++) {
        w[i] = ((uint32_t)block[i * 4u] << 24) |
               ((uint32_t)block[i * 4u + 1u] << 16) |
               ((uint32_t)block[i * 4u + 2u] << 8) |
               ((uint32_t)block[i * 4u + 3u]);
    }
    for (uint32_t i = 16u; i < 64u; i++) {
        uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^
                      (w[i - 15u] >> 3);
        uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^
                      (w[i - 2u] >> 10);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2];
    uint32_t d = ctx->state[3], e = ctx->state[4], f = ctx->state[5];
    uint32_t g = ctx->state[6], h = ctx->state[7];
    for (uint32_t i = 0; i < 64u; i++) {
        uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + k[i] + w[i];
        uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c;
    ctx->state[3] += d; ctx->state[4] += e; ctx->state[5] += f;
    ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(PathRevalSha256 *ctx)
{
    memset(ctx, 0, sizeof(*ctx));
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
}

static void sha256_update(PathRevalSha256 *ctx, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    while (len > 0) {
        size_t space = 64u - ctx->block_len;
        size_t take = len < space ? len : space;
        memcpy(ctx->block + ctx->block_len, p, take);
        ctx->block_len += take;
        p += take;
        len -= take;
        if (ctx->block_len == 64u) {
            sha256_transform(ctx, ctx->block);
            ctx->block_len = 0;
            ctx->bit_count += 512u;
        }
    }
}

static void sha256_final(PathRevalSha256 *ctx, uint8_t out[32])
{
    uint64_t total_bits = ctx->bit_count + (uint64_t)ctx->block_len * 8u;
    ctx->block[ctx->block_len++] = 0x80u;
    if (ctx->block_len > 56u) {
        while (ctx->block_len < 64u) ctx->block[ctx->block_len++] = 0u;
        sha256_transform(ctx, ctx->block);
        ctx->block_len = 0;
    }
    while (ctx->block_len < 56u) ctx->block[ctx->block_len++] = 0u;
    for (uint32_t i = 0; i < 8u; i++) {
        ctx->block[56u + i] = (uint8_t)(total_bits >> (56u - i * 8u));
    }
    sha256_transform(ctx, ctx->block);
    for (uint32_t i = 0; i < 8u; i++) {
        out[i * 4u] = (uint8_t)(ctx->state[i] >> 24);
        out[i * 4u + 1u] = (uint8_t)(ctx->state[i] >> 16);
        out[i * 4u + 2u] = (uint8_t)(ctx->state[i] >> 8);
        out[i * 4u + 3u] = (uint8_t)(ctx->state[i]);
    }
}

static void sha256_hex(const uint8_t digest[32], char out[65])
{
    static const char lut[] = "0123456789abcdef";
    for (uint32_t i = 0; i < 32u; i++) {
        out[i * 2u] = lut[digest[i] >> 4];
        out[i * 2u + 1u] = lut[digest[i] & 0x0fu];
    }
    out[64] = '\0';
}

/* ==========================================================================
 * Small deterministic helpers
 * ========================================================================== */

static uint64_t fnv64_update(uint64_t hash, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        hash ^= (uint64_t)p[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

static bool copy_string(char *dst, size_t cap, const char *src)
{
    if (!dst || !src || cap == 0u) return false;
    size_t len = strlen(src);
    if (len >= cap) return false;
    memcpy(dst, src, len + 1u);
    return true;
}

static uint64_t chain_decision(uint64_t prev,
                               const WuBuOSPathRevalidateDecision *d)
{
    uint64_t fields[8];
    fields[0] = d->seq;
    fields[1] = d->lease_id;
    fields[2] = ((uint64_t)d->kind << 32) |
                ((uint64_t)d->verdict << 24) |
                (uint64_t)d->reason;
    fields[3] = d->exp_dev;
    fields[4] = d->obs_dev;
    fields[5] = d->exp_ino;
    fields[6] = d->obs_ino;
    fields[7] = d->exp_size;
    uint64_t hash = fnv64_update(prev, fields, sizeof(fields));
    uint64_t tail[1];
    tail[0] = d->obs_size;
    hash = fnv64_update(hash, tail, sizeof(tail));
    hash = fnv64_update(hash, d->exp_sha, sizeof(d->exp_sha));
    hash = fnv64_update(hash, d->obs_sha, sizeof(d->obs_sha));
    return hash;
}

static int write_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t n = write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return WUBU_OS_PATH_REVALIDATE_EJOURNAL;
        }
        if (n == 0) return WUBU_OS_PATH_REVALIDATE_EJOURNAL;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return WUBU_OS_PATH_REVALIDATE_OK;
}

/* ==========================================================================
 * Path observation: resolve, open without following a final symlink, fstat
 * the descriptor and hash its bytes.
 * ========================================================================== */

typedef struct {
    char     resolved_path[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
    char     link_target[WUBU_OS_PATH_REVALIDATE_TARGET_MAX];
    bool     was_symlink;
    uint64_t dev;
    uint64_t ino;
    uint64_t size;
    int64_t  mtime_sec;
    int64_t  mtime_nsec;
    int64_t  ctime_sec;
    int64_t  ctime_nsec;
    uint32_t mode;
    uint8_t  digest[WUBU_OS_PATH_REVALIDATE_SHA256_BYTES];
} PathObservation;

static int observe_path(const char *path, uint64_t max_digest_bytes,
                        PathObservation *obs, int *out_fd)
{
    memset(obs, 0, sizeof(*obs));
    if (out_fd) *out_fd = -1;
    if (!path || path[0] == '\0') return WUBU_OS_PATH_REVALIDATE_EINVAL;
    if (strlen(path) >= sizeof(obs->resolved_path)) {
        return WUBU_OS_PATH_REVALIDATE_EINVAL;
    }

    struct stat lst;
    if (lstat(path, &lst) != 0) {
        if (errno == ENOENT || errno == ENOTDIR) {
            return WUBU_OS_PATH_REVALIDATE_ENOENT;
        }
        return WUBU_OS_PATH_REVALIDATE_EIO;
    }
    obs->was_symlink = S_ISLNK(lst.st_mode);
    if (obs->was_symlink) {
        ssize_t n = readlink(path, obs->link_target,
                             sizeof(obs->link_target) - 1u);
        if (n < 0) return WUBU_OS_PATH_REVALIDATE_EIO;
        if ((size_t)n >= sizeof(obs->link_target) - 1u) {
            return WUBU_OS_PATH_REVALIDATE_EINVAL;
        }
        obs->link_target[n] = '\0';
    }

    char *res = realpath(path, NULL);
    if (res == NULL) {
        if (errno == ENOENT || errno == ENOTDIR) {
            return WUBU_OS_PATH_REVALIDATE_ENOENT;
        }
        return WUBU_OS_PATH_REVALIDATE_EIO;
    }
    bool too_long = strlen(res) >= sizeof(obs->resolved_path);
    bool copied = !too_long &&
                  copy_string(obs->resolved_path, sizeof(obs->resolved_path),
                              res);
    free(res);
    if (!copied) {
        return WUBU_OS_PATH_REVALIDATE_EINVAL;
    }

    struct stat st_path;
    if (stat(path, &st_path) != 0) {
        if (errno == ENOENT || errno == ENOTDIR) {
            return WUBU_OS_PATH_REVALIDATE_ENOENT;
        }
        return WUBU_OS_PATH_REVALIDATE_EIO;
    }
    if (!S_ISREG(st_path.st_mode)) {
        return WUBU_OS_PATH_REVALIDATE_ENOTREG;
    }

    int fd = open(obs->resolved_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        if (errno == ENOENT) return WUBU_OS_PATH_REVALIDATE_ENOENT;
        return WUBU_OS_PATH_REVALIDATE_EIO;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        (void)close(fd);
        return WUBU_OS_PATH_REVALIDATE_EIO;
    }
    if (!S_ISREG(st.st_mode)) {
        (void)close(fd);
        return WUBU_OS_PATH_REVALIDATE_ENOTREG;
    }
    if (st.st_dev != st_path.st_dev || st.st_ino != st_path.st_ino) {
        (void)close(fd);
        return WUBU_OS_PATH_REVALIDATE_ECHANGED;
    }

    obs->dev = (uint64_t)st.st_dev;
    obs->ino = (uint64_t)st.st_ino;
    obs->size = (uint64_t)st.st_size;
    obs->mtime_sec = (int64_t)st.st_mtim.tv_sec;
    obs->mtime_nsec = (int64_t)st.st_mtim.tv_nsec;
    obs->ctime_sec = (int64_t)st.st_ctim.tv_sec;
    obs->ctime_nsec = (int64_t)st.st_ctim.tv_nsec;
    obs->mode = (uint32_t)st.st_mode;

    PathRevalSha256 ctx;
    sha256_init(&ctx);
    uint8_t buf[8192];
    uint64_t total = 0;
    for (;;) {
        ssize_t n = read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            (void)close(fd);
            return WUBU_OS_PATH_REVALIDATE_EIO;
        }
        if (n == 0) break;
        total += (uint64_t)n;
        if (max_digest_bytes > 0u && total > max_digest_bytes) {
            (void)close(fd);
            return WUBU_OS_PATH_REVALIDATE_EBOUND;
        }
        sha256_update(&ctx, buf, (size_t)n);
    }
    if (out_fd) {
        if (lseek(fd, 0, SEEK_SET) < 0) {
            (void)close(fd);
            return WUBU_OS_PATH_REVALIDATE_EIO;
        }
        *out_fd = fd;
    } else {
        (void)close(fd);
    }
    sha256_final(&ctx, obs->digest);
    return WUBU_OS_PATH_REVALIDATE_OK;
}

/* ==========================================================================
 * Lease identity digest and change classification
 * ========================================================================== */

static void lease_digest_compute(const WuBuOSPathLease *lease,
                                 uint8_t out[WUBU_OS_PATH_REVALIDATE_SHA256_BYTES])
{
    static const uint8_t magic[8] = {'W', 'U', 'B', 'U', 'R', 'E', 'V', 'L'};
    PathRevalSha256 ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, magic, sizeof(magic));
    uint64_t scalars[8];
    scalars[0] = lease->lease_id;
    scalars[1] = lease->check_seq;
    scalars[2] = lease->dev;
    scalars[3] = lease->ino;
    scalars[4] = lease->size;
    scalars[5] = (uint64_t)lease->mtime_sec;
    scalars[6] = (uint64_t)lease->mtime_nsec;
    scalars[7] = ((uint64_t)lease->mode << 32) |
                 ((uint64_t)lease->was_symlink & 1u);
    sha256_update(&ctx, scalars, sizeof(scalars));
    uint64_t tail[4];
    tail[0] = (uint64_t)lease->ctime_sec;
    tail[1] = (uint64_t)lease->ctime_nsec;
    tail[2] = 0u;
    tail[3] = 0u;
    sha256_update(&ctx, tail, sizeof(tail));
    sha256_update(&ctx, lease->path, sizeof(lease->path));
    sha256_update(&ctx, lease->resolved_path, sizeof(lease->resolved_path));
    sha256_update(&ctx, lease->link_target, sizeof(lease->link_target));
    sha256_update(&ctx, lease->digest, sizeof(lease->digest));
    sha256_final(&ctx, out);
}

static bool lease_digest_ok(const WuBuOSPathLease *lease)
{
    uint8_t digest[WUBU_OS_PATH_REVALIDATE_SHA256_BYTES];
    lease_digest_compute(lease, digest);
    return memcmp(digest, lease->lease_digest, sizeof(digest)) == 0;
}

static uint8_t classify_change(const WuBuOSPathLease *lease,
                               const PathObservation *obs)
{
    if (obs->was_symlink != lease->was_symlink) {
        return WUBU_OS_PATH_REVALIDATE_REASON_SYMLINK_SWAPPED;
    }
    if (strcmp(obs->link_target, lease->link_target) != 0) {
        return WUBU_OS_PATH_REVALIDATE_REASON_SYMLINK_SWAPPED;
    }
    if (strcmp(obs->resolved_path, lease->resolved_path) != 0) {
        return WUBU_OS_PATH_REVALIDATE_REASON_SYMLINK_SWAPPED;
    }
    if (obs->dev != lease->dev || obs->ino != lease->ino) {
        return WUBU_OS_PATH_REVALIDATE_REASON_INODE_CHANGED;
    }
    if (memcmp(obs->digest, lease->digest, sizeof(obs->digest)) != 0) {
        return WUBU_OS_PATH_REVALIDATE_REASON_BYTES_CHANGED;
    }
    if (obs->size != lease->size || obs->mode != lease->mode) {
        return WUBU_OS_PATH_REVALIDATE_REASON_METADATA_CHANGED;
    }
    if (obs->mtime_sec != lease->mtime_sec ||
        obs->mtime_nsec != lease->mtime_nsec ||
        obs->ctime_sec != lease->ctime_sec ||
        obs->ctime_nsec != lease->ctime_nsec) {
        return WUBU_OS_PATH_REVALIDATE_REASON_METADATA_CHANGED;
    }
    return WUBU_OS_PATH_REVALIDATE_REASON_MATCH;
}

static uint8_t observe_error_reason(int rc)
{
    switch (rc) {
    case WUBU_OS_PATH_REVALIDATE_OK:
        return WUBU_OS_PATH_REVALIDATE_REASON_MATCH;
    case WUBU_OS_PATH_REVALIDATE_ENOENT:
        return WUBU_OS_PATH_REVALIDATE_REASON_MISSING;
    case WUBU_OS_PATH_REVALIDATE_ENOTREG:
        return WUBU_OS_PATH_REVALIDATE_REASON_NOT_REGULAR;
    case WUBU_OS_PATH_REVALIDATE_ECHANGED:
        return WUBU_OS_PATH_REVALIDATE_REASON_INODE_CHANGED;
    case WUBU_OS_PATH_REVALIDATE_EINVAL:
    case WUBU_OS_PATH_REVALIDATE_EBOUND:
        return WUBU_OS_PATH_REVALIDATE_REASON_INVALID;
    default:
        return WUBU_OS_PATH_REVALIDATE_REASON_IO_ERROR;
    }
}

/* ==========================================================================
 * Config
 * ========================================================================== */

void wubu_os_path_revalidate_default_cfg(WuBuOSPathRevalidateCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_leases = 256u;
    cfg->trace_capacity = 4096u;
    cfg->max_digest_bytes = 64u * 1024u * 1024u;
    cfg->journal_enabled = false;
    cfg->sync_on_write = false;
    cfg->single_use_leases = true;
    cfg->journal_path[0] = '\0';
}

int wubu_os_path_revalidate_validate_cfg(const WuBuOSPathRevalidateCfg *cfg)
{
    if (!cfg) return WUBU_OS_PATH_REVALIDATE_EINVAL;
    if (cfg->max_leases < 1u || cfg->trace_capacity < 1u) {
        return WUBU_OS_PATH_REVALIDATE_EBOUND;
    }
    if (!memchr(cfg->journal_path, '\0', sizeof(cfg->journal_path))) {
        return WUBU_OS_PATH_REVALIDATE_EINVAL;
    }
    if (cfg->journal_enabled && cfg->journal_path[0] == '\0') {
        return WUBU_OS_PATH_REVALIDATE_EINVAL;
    }
    return WUBU_OS_PATH_REVALIDATE_OK;
}

/* ==========================================================================
 * Trace / journal
 * ========================================================================== */

static void trace_push(WuBuOSPathRevalidateEngine *engine,
                       const WuBuOSPathRevalidateDecision *decision,
                       uint64_t next_chain)
{
    if (engine->trace_cap > 0u && engine->trace) {
        if (engine->trace_count < engine->trace_cap) {
            uint32_t pos = (engine->trace_head + engine->trace_count) %
                           engine->trace_cap;
            engine->trace[pos] = *decision;
            engine->trace_count++;
        } else {
            engine->trace[engine->trace_head] = *decision;
            engine->trace_head = (engine->trace_head + 1u) % engine->trace_cap;
        }
    }
    engine->chain_digest = next_chain;
    engine->stats.chain_digest = next_chain;
    engine->stats.journal_records++;
}

static int journal_write_decision(WuBuOSPathRevalidateEngine *engine,
                                  const WuBuOSPathRevalidateDecision *d)
{
    if (!engine->cfg.journal_enabled || engine->journal_fd < 0) {
        return WUBU_OS_PATH_REVALIDATE_OK;
    }
    const char *kind = d->kind == WUBU_OS_PATH_REVALIDATE_KIND_BIND
                           ? "bind" : "use";
    const char *verdict = d->verdict == WUBU_OS_PATH_REVALIDATE_VERDICT_ALLOW
                              ? "allow" : "deny";
    char line[1024];
    int n = snprintf(line, sizeof(line),
                     "{\"seq\":%llu,\"kind\":\"%s\",\"lease\":%llu,"
                     "\"verdict\":\"%s\",\"reason\":\"%s\","
                     "\"exp_dev\":%llu,\"obs_dev\":%llu,"
                     "\"exp_ino\":%llu,\"obs_ino\":%llu,"
                     "\"exp_size\":%llu,\"obs_size\":%llu,"
                     "\"exp_sha\":\"%s\",\"obs_sha\":\"%s\","
                     "\"chain\":\"%016llx\"}\n",
                     (unsigned long long)d->seq, kind,
                     (unsigned long long)d->lease_id, verdict,
                     wubu_os_path_revalidate_reason_name(d->reason),
                     (unsigned long long)d->exp_dev,
                     (unsigned long long)d->obs_dev,
                     (unsigned long long)d->exp_ino,
                     (unsigned long long)d->obs_ino,
                     (unsigned long long)d->exp_size,
                     (unsigned long long)d->obs_size,
                     d->exp_sha, d->obs_sha,
                     (unsigned long long)d->chain);
    if (n < 0 || (size_t)n >= sizeof(line)) {
        engine->stats.journal_write_failures++;
        return WUBU_OS_PATH_REVALIDATE_EJOURNAL;
    }
    int rc = write_all(engine->journal_fd, line, (size_t)n);
    if (rc == WUBU_OS_PATH_REVALIDATE_OK && engine->cfg.sync_on_write) {
        if (fsync(engine->journal_fd) != 0) {
            rc = WUBU_OS_PATH_REVALIDATE_EJOURNAL;
        }
    }
    if (rc != WUBU_OS_PATH_REVALIDATE_OK) {
        engine->stats.journal_write_failures++;
        return rc;
    }
    return WUBU_OS_PATH_REVALIDATE_OK;
}

/* Record a decision atomically with respect to the trace: compute the next
 * chain value, journal it, and only then append to the ring.  A journal
 * failure downgrades the recorded verdict to a deny so a trace never claims
 * an effect that was not allowed to proceed. */
static int record_decision(WuBuOSPathRevalidateEngine *engine,
                           WuBuOSPathRevalidateDecision *d)
{
    uint64_t next = chain_decision(engine->chain_digest, d);
    d->chain = next;
    int rc = journal_write_decision(engine, d);
    if (rc != WUBU_OS_PATH_REVALIDATE_OK) {
        d->verdict = WUBU_OS_PATH_REVALIDATE_VERDICT_DENY;
        d->reason = WUBU_OS_PATH_REVALIDATE_REASON_IO_ERROR;
        next = chain_decision(engine->chain_digest, d);
        d->chain = next;
    }
    trace_push(engine, d, next);
    return rc;
}

/* ==========================================================================
 * Engine lifecycle
 * ========================================================================== */

int wubu_os_path_revalidate_init(WuBuOSPathRevalidateEngine *engine,
                                 const WuBuOSPathRevalidateCfg *cfg)
{
    if (!engine || !cfg) return WUBU_OS_PATH_REVALIDATE_EINVAL;
    memset(engine, 0, sizeof(*engine));
    engine->journal_fd = -1;

    int rc = wubu_os_path_revalidate_validate_cfg(cfg);
    if (rc != WUBU_OS_PATH_REVALIDATE_OK) return rc;
    engine->cfg = *cfg;

    engine->binding_capacity = cfg->max_leases;
    engine->bindings = (WuBuOSPathLease *)calloc(engine->binding_capacity,
                                                 sizeof(*engine->bindings));
    if (!engine->bindings) return WUBU_OS_PATH_REVALIDATE_EBOUND;

    engine->trace_cap = cfg->trace_capacity;
    engine->trace = (WuBuOSPathRevalidateDecision *)calloc(
        engine->trace_cap, sizeof(*engine->trace));
    if (!engine->trace) {
        free(engine->bindings);
        engine->bindings = NULL;
        return WUBU_OS_PATH_REVALIDATE_EBOUND;
    }

    if (cfg->journal_enabled && cfg->journal_path[0] != '\0') {
        engine->journal_fd = open(cfg->journal_path,
                                  O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC,
                                  0600);
        if (engine->journal_fd < 0) {
            free(engine->bindings);
            free(engine->trace);
            engine->bindings = NULL;
            engine->trace = NULL;
            return WUBU_OS_PATH_REVALIDATE_EJOURNAL;
        }
    }

    engine->next_lease_id = 1u;
    engine->ready = true;
    return WUBU_OS_PATH_REVALIDATE_OK;
}

void wubu_os_path_revalidate_destroy(WuBuOSPathRevalidateEngine *engine)
{
    if (!engine) return;
    if (engine->journal_fd >= 0) {
        (void)close(engine->journal_fd);
        engine->journal_fd = -1;
    }
    free(engine->bindings);
    free(engine->trace);
    engine->bindings = NULL;
    engine->trace = NULL;
    engine->ready = false;
}

/* ==========================================================================
 * Bind / use / apply
 * ========================================================================== */

static WuBuOSPathLease *find_lease(WuBuOSPathRevalidateEngine *engine,
                                   uint64_t lease_id)
{
    if (!engine || !engine->bindings || lease_id == 0u) return NULL;
    for (uint32_t i = 0; i < engine->binding_capacity; i++) {
        WuBuOSPathLease *lease = &engine->bindings[i];
        if (lease->active && lease->lease_id == lease_id) return lease;
    }
    return NULL;
}

static int find_free_slot(WuBuOSPathRevalidateEngine *engine)
{
    for (uint32_t step = 0; step < engine->binding_capacity; step++) {
        uint32_t i = (engine->next_binding_hint + step) %
                     engine->binding_capacity;
        if (!engine->bindings[i].active) {
            engine->next_binding_hint = (i + 1u) % engine->binding_capacity;
            return (int)i;
        }
    }
    return -1;
}

int wubu_os_path_revalidate_bind(WuBuOSPathRevalidateEngine *engine,
                                 const char *path,
                                 WuBuOSPathLease *out_lease)
{
    if (!engine || !engine->ready || !path) {
        return WUBU_OS_PATH_REVALIDATE_EINVAL;
    }
    if (out_lease) memset(out_lease, 0, sizeof(*out_lease));

    PathObservation obs;
    int rc = observe_path(path, engine->cfg.max_digest_bytes, &obs, NULL);
    WuBuOSPathRevalidateDecision d;
    memset(&d, 0, sizeof(d));
    d.seq = engine->seq++;
    d.kind = WUBU_OS_PATH_REVALIDATE_KIND_BIND;

    if (rc != WUBU_OS_PATH_REVALIDATE_OK) {
        d.verdict = WUBU_OS_PATH_REVALIDATE_VERDICT_DENY;
        d.reason = observe_error_reason(rc);
        engine->stats.bind_failures++;
        engine->stats.denied++;
        (void)record_decision(engine, &d);
        return rc;
    }

    int slot = find_free_slot(engine);
    if (slot < 0) {
        d.verdict = WUBU_OS_PATH_REVALIDATE_VERDICT_DENY;
        d.reason = WUBU_OS_PATH_REVALIDATE_REASON_INVALID;
        engine->stats.bind_failures++;
        engine->stats.denied++;
        (void)record_decision(engine, &d);
        return WUBU_OS_PATH_REVALIDATE_EBOUND;
    }

    WuBuOSPathLease *lease = &engine->bindings[slot];
    memset(lease, 0, sizeof(*lease));
    uint64_t lease_id = engine->next_lease_id++;
    lease->lease_id = lease_id;
    lease->check_seq = d.seq;
    if (!copy_string(lease->path, sizeof(lease->path), path) ||
        !copy_string(lease->resolved_path, sizeof(lease->resolved_path),
                     obs.resolved_path) ||
        !copy_string(lease->link_target, sizeof(lease->link_target),
                     obs.link_target)) {
        return WUBU_OS_PATH_REVALIDATE_EINVAL;
    }
    lease->was_symlink = obs.was_symlink;
    lease->dev = obs.dev;
    lease->ino = obs.ino;
    lease->size = obs.size;
    lease->mtime_sec = obs.mtime_sec;
    lease->mtime_nsec = obs.mtime_nsec;
    lease->ctime_sec = obs.ctime_sec;
    lease->ctime_nsec = obs.ctime_nsec;
    lease->mode = obs.mode;
    memcpy(lease->digest, obs.digest, sizeof(lease->digest));
    lease_digest_compute(lease, lease->lease_digest);
    lease->active = true;
    lease->consumed = false;

    d.lease_id = lease_id;
    d.verdict = WUBU_OS_PATH_REVALIDATE_VERDICT_ALLOW;
    d.reason = WUBU_OS_PATH_REVALIDATE_REASON_MATCH;
    d.exp_dev = d.obs_dev = lease->dev;
    d.exp_ino = d.obs_ino = lease->ino;
    d.exp_size = d.obs_size = lease->size;
    sha256_hex(lease->digest, d.exp_sha);
    memcpy(d.obs_sha, d.exp_sha, sizeof(d.obs_sha));

    int journal_rc = record_decision(engine, &d);
    if (journal_rc != WUBU_OS_PATH_REVALIDATE_OK) {
        memset(lease, 0, sizeof(*lease));
        return journal_rc;
    }
    engine->stats.binds++;
    if (out_lease) *out_lease = *lease;
    return WUBU_OS_PATH_REVALIDATE_OK;
}

/* Shared revalidation core.  When out_fd is non-NULL the descriptor opened
 * during observation is pinned and returned to the caller on an allow; on any
 * denial it is closed and *out_fd stays -1. */
static int revalidate_lease(WuBuOSPathRevalidateEngine *engine,
                            uint64_t lease_id,
                            WuBuOSPathRevalidateDecision *out,
                            int *out_fd)
{
    if (out_fd) *out_fd = -1;
    if (!engine || !engine->ready || lease_id == 0u) {
        return WUBU_OS_PATH_REVALIDATE_EINVAL;
    }
    engine->stats.revalidations++;

    WuBuOSPathRevalidateDecision d;
    memset(&d, 0, sizeof(d));
    d.seq = engine->seq++;
    d.kind = WUBU_OS_PATH_REVALIDATE_KIND_USE;
    d.lease_id = lease_id;

    WuBuOSPathLease *lease = find_lease(engine, lease_id);
    if (!lease) {
        d.verdict = WUBU_OS_PATH_REVALIDATE_VERDICT_DENY;
        d.reason = WUBU_OS_PATH_REVALIDATE_REASON_UNKNOWN_LEASE;
        engine->stats.unknown_lease_denied++;
        engine->stats.denied++;
        int journal_rc = record_decision(engine, &d);
        if (out) *out = d;
        return journal_rc != WUBU_OS_PATH_REVALIDATE_OK
                   ? journal_rc : WUBU_OS_PATH_REVALIDATE_ECHANGED;
    }

    if (!lease_digest_ok(lease)) {
        d.verdict = WUBU_OS_PATH_REVALIDATE_VERDICT_DENY;
        d.reason = WUBU_OS_PATH_REVALIDATE_REASON_TAMPERED;
        engine->stats.tamper_denied++;
        engine->stats.denied++;
        int journal_rc = record_decision(engine, &d);
        if (out) *out = d;
        return journal_rc != WUBU_OS_PATH_REVALIDATE_OK
                   ? journal_rc : WUBU_OS_PATH_REVALIDATE_ETAMPER;
    }

    if (lease->consumed) {
        d.verdict = WUBU_OS_PATH_REVALIDATE_VERDICT_DENY;
        d.reason = WUBU_OS_PATH_REVALIDATE_REASON_LEASE_CONSUMED;
        engine->stats.consumed_denied++;
        engine->stats.denied++;
        int journal_rc = record_decision(engine, &d);
        if (out) *out = d;
        return journal_rc != WUBU_OS_PATH_REVALIDATE_OK
                   ? journal_rc : WUBU_OS_PATH_REVALIDATE_ECONSUMED;
    }

    d.exp_dev = lease->dev;
    d.exp_ino = lease->ino;
    d.exp_size = lease->size;
    sha256_hex(lease->digest, d.exp_sha);

    PathObservation obs;
    int obs_fd = -1;
    int obs_rc = observe_path(lease->path, engine->cfg.max_digest_bytes, &obs,
                              out_fd ? &obs_fd : NULL);
    if (obs_rc != WUBU_OS_PATH_REVALIDATE_OK) {
        d.verdict = WUBU_OS_PATH_REVALIDATE_VERDICT_DENY;
        d.reason = observe_error_reason(obs_rc);
        if (obs_rc == WUBU_OS_PATH_REVALIDATE_ENOENT) {
            engine->stats.missing_denied++;
        }
        engine->stats.denied++;
        int journal_rc = record_decision(engine, &d);
        if (out) *out = d;
        return journal_rc != WUBU_OS_PATH_REVALIDATE_OK ? journal_rc : obs_rc;
    }

    d.obs_dev = obs.dev;
    d.obs_ino = obs.ino;
    d.obs_size = obs.size;
    sha256_hex(obs.digest, d.obs_sha);

    uint8_t change = classify_change(lease, &obs);
    if (change != WUBU_OS_PATH_REVALIDATE_REASON_MATCH) {
        if (obs_fd >= 0) (void)close(obs_fd);
        d.verdict = WUBU_OS_PATH_REVALIDATE_VERDICT_DENY;
        d.reason = change;
        if (change == WUBU_OS_PATH_REVALIDATE_REASON_INODE_CHANGED) {
            engine->stats.swapped_inode_denied++;
        } else if (change == WUBU_OS_PATH_REVALIDATE_REASON_SYMLINK_SWAPPED) {
            engine->stats.swapped_symlink_denied++;
        } else if (change == WUBU_OS_PATH_REVALIDATE_REASON_BYTES_CHANGED) {
            engine->stats.changed_bytes_denied++;
        }
        engine->stats.denied++;
        int journal_rc = record_decision(engine, &d);
        if (out) *out = d;
        return journal_rc != WUBU_OS_PATH_REVALIDATE_OK
                   ? journal_rc : WUBU_OS_PATH_REVALIDATE_ECHANGED;
    }

    d.verdict = WUBU_OS_PATH_REVALIDATE_VERDICT_ALLOW;
    d.reason = WUBU_OS_PATH_REVALIDATE_REASON_MATCH;
    int journal_rc = record_decision(engine, &d);
    if (journal_rc != WUBU_OS_PATH_REVALIDATE_OK) {
        if (obs_fd >= 0) (void)close(obs_fd);
        engine->stats.denied++;
        if (out) *out = d;
        return journal_rc;
    }
    if (engine->cfg.single_use_leases) lease->consumed = true;
    engine->stats.allowed++;
    if (out) *out = d;
    if (out_fd) {
        *out_fd = obs_fd;
    } else if (obs_fd >= 0) {
        (void)close(obs_fd);
    }
    return WUBU_OS_PATH_REVALIDATE_OK;
}

int wubu_os_path_revalidate_use(WuBuOSPathRevalidateEngine *engine,
                                uint64_t lease_id,
                                WuBuOSPathRevalidateDecision *out)
{
    return revalidate_lease(engine, lease_id, out, NULL);
}

int wubu_os_path_revalidate_apply(WuBuOSPathRevalidateEngine *engine,
                                  uint64_t lease_id,
                                  WuBuOSPathEffectFn effect,
                                  void *user,
                                  WuBuOSPathRevalidateDecision *out)
{
    if (!engine || !engine->ready || !effect) {
        return WUBU_OS_PATH_REVALIDATE_EINVAL;
    }
    WuBuOSPathRevalidateDecision decision;
    int rc = wubu_os_path_revalidate_use(engine, lease_id, &decision);
    if (out) *out = decision;
    if (rc != WUBU_OS_PATH_REVALIDATE_OK) {
        engine->stats.effects_suppressed++;
        return rc;
    }
    WuBuOSPathLease *lease = find_lease(engine, lease_id);
    if (!lease) {
        engine->stats.effects_suppressed++;
        return WUBU_OS_PATH_REVALIDATE_ECHANGED;
    }
    int effect_rc = effect(lease, user);
    if (effect_rc == 0) {
        engine->stats.effects_applied++;
    } else {
        engine->stats.effects_suppressed++;
    }
    return effect_rc;
}

int wubu_os_path_revalidate_apply_fd(WuBuOSPathRevalidateEngine *engine,
                                     uint64_t lease_id,
                                     WuBuOSPathEffectFdFn effect,
                                     void *user,
                                     WuBuOSPathRevalidateDecision *out)
{
    if (!engine || !engine->ready || !effect) {
        return WUBU_OS_PATH_REVALIDATE_EINVAL;
    }
    WuBuOSPathRevalidateDecision decision;
    int fd = -1;
    int rc = revalidate_lease(engine, lease_id, &decision, &fd);
    if (out) *out = decision;
    if (rc != WUBU_OS_PATH_REVALIDATE_OK) {
        engine->stats.effects_suppressed++;
        if (fd >= 0) (void)close(fd);
        return rc;
    }
    WuBuOSPathLease *lease = find_lease(engine, lease_id);
    if (!lease || fd < 0) {
        engine->stats.effects_suppressed++;
        if (fd >= 0) (void)close(fd);
        return WUBU_OS_PATH_REVALIDATE_ECHANGED;
    }
    int effect_rc = effect(lease, fd, user);
    (void)close(fd);
    if (effect_rc == 0) {
        engine->stats.effects_applied++;
    } else {
        engine->stats.effects_suppressed++;
    }
    return effect_rc;
}

int wubu_os_path_revalidate_release(WuBuOSPathRevalidateEngine *engine,
                                    uint64_t lease_id)
{
    if (!engine || !engine->ready) return WUBU_OS_PATH_REVALIDATE_EINVAL;
    WuBuOSPathLease *lease = find_lease(engine, lease_id);
    if (!lease) return WUBU_OS_PATH_REVALIDATE_ENOENT;
    memset(lease, 0, sizeof(*lease));
    return WUBU_OS_PATH_REVALIDATE_OK;
}

int wubu_os_path_revalidate_lease_get(const WuBuOSPathRevalidateEngine *engine,
                                      uint64_t lease_id,
                                      WuBuOSPathLease *out)
{
    if (!engine || !engine->ready || !out) {
        return WUBU_OS_PATH_REVALIDATE_EINVAL;
    }
    for (uint32_t i = 0; i < engine->binding_capacity; i++) {
        const WuBuOSPathLease *lease = &engine->bindings[i];
        if (lease->active && lease->lease_id == lease_id) {
            *out = *lease;
            return WUBU_OS_PATH_REVALIDATE_OK;
        }
    }
    return WUBU_OS_PATH_REVALIDATE_ENOENT;
}

/* ==========================================================================
 * Decision trace / stats / names
 * ========================================================================== */

const WuBuOSPathRevalidateDecision *
wubu_os_path_revalidate_trace_get(const WuBuOSPathRevalidateEngine *engine,
                                  uint32_t index)
{
    if (!engine || !engine->trace || index >= engine->trace_count) return NULL;
    uint32_t pos = (engine->trace_head + index) % engine->trace_cap;
    return &engine->trace[pos];
}

uint32_t wubu_os_path_revalidate_trace_count(
    const WuBuOSPathRevalidateEngine *engine)
{
    if (!engine) return 0u;
    return engine->trace_count;
}

uint64_t wubu_os_path_revalidate_trace_digest(
    const WuBuOSPathRevalidateEngine *engine)
{
    if (!engine) return 0u;
    return engine->chain_digest;
}

void wubu_os_path_revalidate_stats(const WuBuOSPathRevalidateEngine *engine,
                                   WuBuOSPathRevalidateStats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!engine) return;
    *out = engine->stats;
    out->chain_digest = engine->chain_digest;
}

const char *wubu_os_path_revalidate_reason_name(uint8_t reason)
{
    switch (reason) {
    case WUBU_OS_PATH_REVALIDATE_REASON_MATCH:
        return "match";
    case WUBU_OS_PATH_REVALIDATE_REASON_UNKNOWN_LEASE:
        return "unknown_lease";
    case WUBU_OS_PATH_REVALIDATE_REASON_MISSING:
        return "missing";
    case WUBU_OS_PATH_REVALIDATE_REASON_NOT_REGULAR:
        return "not_regular";
    case WUBU_OS_PATH_REVALIDATE_REASON_TYPE_CHANGED:
        return "type_changed";
    case WUBU_OS_PATH_REVALIDATE_REASON_SYMLINK_SWAPPED:
        return "symlink_swapped";
    case WUBU_OS_PATH_REVALIDATE_REASON_INODE_CHANGED:
        return "inode_changed";
    case WUBU_OS_PATH_REVALIDATE_REASON_BYTES_CHANGED:
        return "bytes_changed";
    case WUBU_OS_PATH_REVALIDATE_REASON_METADATA_CHANGED:
        return "metadata_changed";
    case WUBU_OS_PATH_REVALIDATE_REASON_LEASE_CONSUMED:
        return "lease_consumed";
    case WUBU_OS_PATH_REVALIDATE_REASON_TAMPERED:
        return "tampered";
    case WUBU_OS_PATH_REVALIDATE_REASON_INVALID:
        return "invalid";
    case WUBU_OS_PATH_REVALIDATE_REASON_IO_ERROR:
        return "io_error";
    default:
        return "unknown";
    }
}