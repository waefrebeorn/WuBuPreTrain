/*
 * wubu_os_taint_log.c -- Pre-effect hash-chained taint log for WuBuOS.
 *
 * Self-contained implementation of the taint gate and the write-ahead
 * SHA-256 hash-chained log described in include/wubu_os_taint_log.h.
 * No other wubuos subsystem (outbox, delegation, fetched content, resume
 * provenance or filesystem journal) is re-implemented here.
 */
#include "wubu_os_taint_log.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* Record layout (format constants; every tunable lives in the config)       */
/* ------------------------------------------------------------------------- */

#define TAINT_REC_FIXED_BYTES   160u
#define TAINT_REC_BODY_CAP      (1u << 20)
#define TAINT_REC_OFF_SEQ       4u
#define TAINT_REC_OFF_KIND      12u
#define TAINT_REC_OFF_FLAGS     16u
#define TAINT_REC_OFF_EKIND     20u
#define TAINT_REC_OFF_EID_LEN   24u
#define TAINT_REC_OFF_TID_LEN   28u
#define TAINT_REC_OFF_ARG_DIG   32u
#define TAINT_REC_OFF_TAINT_DIG 64u
#define TAINT_REC_OFF_PREV      96u
#define TAINT_REC_OFF_HASH      128u

#define TAINT_FLAG_ALLOWED      1u
#define TAINT_FLAG_TAINTED      2u
#define TAINT_FLAG_REVIEWED     4u

enum {
    TAINT_REC_KIND_EFFECT = 1,
    TAINT_REC_KIND_REVIEW = 2
};

static const uint8_t g_taint_magic[4] = { 'W', 'B', 'T', 'L' };

/* ------------------------------------------------------------------------- */
/* Little-endian codec                                                       */
/* ------------------------------------------------------------------------- */

static void taint_put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t taint_get_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void taint_put_u64(uint8_t *p, uint64_t v)
{
    taint_put_u32(p, (uint32_t)(v & 0xFFFFFFFFull));
    taint_put_u32(p + 4, (uint32_t)(v >> 32));
}

static uint64_t taint_get_u64(const uint8_t *p)
{
    return (uint64_t)taint_get_u32(p) | ((uint64_t)taint_get_u32(p + 4) << 32);
}

/* ------------------------------------------------------------------------- */
/* SHA-256                                                                   */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t h[8];
    uint64_t bits;
    uint8_t  block[64];
    size_t   used;
} TaintSha256;

static uint32_t taint_rotr32(uint32_t x, unsigned n)
{
    return (x >> n) | (x << (32u - n));
}

static const uint32_t taint_sha_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
    0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
    0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
    0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
    0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
    0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
    0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
    0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static void taint_sha256_block(TaintSha256 *s, const uint8_t block[64])
{
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = taint_rotr32(w[i - 15], 7u) ^
                      taint_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = taint_rotr32(w[i - 2], 17u) ^
                      taint_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3];
    uint32_t e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t s1 = taint_rotr32(e, 6u) ^ taint_rotr32(e, 11u) ^
                      taint_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + taint_sha_k[i] + w[i];
        uint32_t s0 = taint_rotr32(a, 2u) ^ taint_rotr32(a, 13u) ^
                      taint_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
    s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

static void taint_sha256_init(TaintSha256 *s)
{
    memset(s, 0, sizeof(*s));
    s->h[0] = 0x6a09e667u; s->h[1] = 0xbb67ae85u;
    s->h[2] = 0x3c6ef372u; s->h[3] = 0xa54ff53au;
    s->h[4] = 0x510e527fu; s->h[5] = 0x9b05688cu;
    s->h[6] = 0x1f83d9abu; s->h[7] = 0x5be0cd19u;
}

static void taint_sha256_update(TaintSha256 *s, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    if (!p || len == 0u) return;
    s->bits += (uint64_t)len * 8u;
    while (len > 0u) {
        size_t take = 64u - s->used;
        if (take > len) take = len;
        memcpy(s->block + s->used, p, take);
        s->used += take;
        p += take;
        len -= take;
        if (s->used == 64u) {
            taint_sha256_block(s, s->block);
            s->used = 0u;
        }
    }
}

static void taint_sha256_final(TaintSha256 *s, uint8_t out[32])
{
    uint64_t bits = s->bits;
    uint8_t pad[128];
    memset(pad, 0, sizeof(pad));
    pad[0] = 0x80u;
    size_t pad_len = (s->used < 56u) ? (56u - s->used) : (120u - s->used);
    uint8_t len_be[8];
    for (int i = 0; i < 8; i++) {
        len_be[7 - i] = (uint8_t)((bits >> (8u * (unsigned)i)) & 0xFFu);
    }
    taint_sha256_update(s, pad, pad_len);
    s->bits = bits;
    taint_sha256_update(s, len_be, sizeof(len_be));
    for (int i = 0; i < 8; i++) {
        out[i * 4]     = (uint8_t)((s->h[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = (uint8_t)((s->h[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = (uint8_t)((s->h[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = (uint8_t)(s->h[i] & 0xFFu);
    }
}

static void taint_sha256(const void *data, size_t len, uint8_t out[32])
{
    TaintSha256 ctx;
    taint_sha256_init(&ctx);
    taint_sha256_update(&ctx, data, len);
    taint_sha256_final(&ctx, out);
}

/* ------------------------------------------------------------------------- */
/* POSIX helpers                                                             */
/* ------------------------------------------------------------------------- */

static int taint_write_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0u;
    while (done < len) {
        ssize_t n = write(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

/* Returns 1 on a full read, 0 on clean EOF at byte 0, -1 on error/short read. */
static int taint_read_exact(int fd, void *buf, size_t len)
{
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0u;
    while (got < len) {
        ssize_t n = read(fd, p + got, len - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return (got == 0u) ? 0 : -1;
        got += (size_t)n;
    }
    return 1;
}

static bool taint_valid_task_id(const char *task_id)
{
    if (!task_id || task_id[0] == '\0') return false;
    size_t n = strlen(task_id);
    return n < WUBU_OS_TAINT_LOG_NAME_MAX;
}

/* ------------------------------------------------------------------------- */
/* Config                                                                    */
/* ------------------------------------------------------------------------- */

void wubu_os_taint_log_default_config(WuBuOSTaintLogCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    (void)snprintf(cfg->log_path, sizeof(cfg->log_path), "%s", "wubuos_taint.log");
    cfg->windows[0] = 8u;
    cfg->windows[1] = 16u;
    cfg->windows[2] = 32u;
    cfg->window_count = 3u;
    cfg->max_taint_entries = WUBU_OS_TAINT_LOG_MAX_RECORDS;
    cfg->max_taint_bytes = 1u << 20;
    cfg->max_effect_id_bytes = 256u;
    cfg->max_args_bytes = 1u << 20;
    cfg->sync_on_write = true;
    cfg->verify_chain_on_gate = true;
}

int wubu_os_taint_log_validate_config(const WuBuOSTaintLogCfg *cfg)
{
    if (!cfg) return WUBU_OS_EINVAL;
    if (cfg->log_path[0] == '\0') return WUBU_OS_EINVAL;
    if (cfg->window_count == 0u ||
        cfg->window_count > WUBU_OS_TAINT_LOG_MAX_WINDOWS) return WUBU_OS_EINVAL;
    for (uint32_t i = 0u; i < cfg->window_count; i++) {
        if (cfg->windows[i] == 0u) return WUBU_OS_EINVAL;
    }
    if (cfg->max_taint_entries == 0u) return WUBU_OS_EINVAL;
    if (cfg->max_taint_bytes == 0u) return WUBU_OS_EINVAL;
    if (cfg->max_effect_id_bytes == 0u) return WUBU_OS_EINVAL;
    if (cfg->max_args_bytes == 0u) return WUBU_OS_EINVAL;
    return WUBU_OS_OK;
}

/* ------------------------------------------------------------------------- */
/* Reviews (operator approval = task_id + argument digest)                   */
/* ------------------------------------------------------------------------- */

static bool taint_review_exists(const WuBuOSTaintLog *log, const char *task_id,
                                const uint8_t digest[32])
{
    for (uint32_t i = 0u; i < log->review_count; i++) {
        if (strncmp(log->reviews[i].task_id, task_id,
                    WUBU_OS_TAINT_LOG_NAME_MAX) == 0 &&
            memcmp(log->reviews[i].arg_digest, digest, 32u) == 0) {
            return true;
        }
    }
    return false;
}

static int taint_review_reserve(WuBuOSTaintLog *log)
{
    if (log->review_count < log->review_cap) return WUBU_OS_OK;
    uint32_t ncap = (log->review_cap == 0u) ? 8u : (log->review_cap * 2u);
    WuBuOSTaintReview *grown = (WuBuOSTaintReview *)realloc(
        log->reviews, (size_t)ncap * sizeof(*grown));
    if (!grown) return WUBU_OS_ENOMEM;
    log->reviews = grown;
    log->review_cap = ncap;
    return WUBU_OS_OK;
}

static int taint_review_put(WuBuOSTaintLog *log, const char *task_id,
                            const uint8_t digest[32])
{
    int rc = taint_review_reserve(log);
    if (rc != WUBU_OS_OK) return rc;
    WuBuOSTaintReview *slot = &log->reviews[log->review_count];
    memset(slot, 0, sizeof(*slot));
    (void)snprintf(slot->task_id, sizeof(slot->task_id), "%s", task_id);
    memcpy(slot->arg_digest, digest, 32u);
    log->review_count++;
    return WUBU_OS_OK;
}

static int taint_replay_collect_review(WuBuOSTaintReview **list,
                                       uint32_t *count, uint32_t *cap,
                                       const char *task_id,
                                       const uint8_t digest[32])
{
    for (uint32_t i = 0u; i < *count; i++) {
        if (strncmp((*list)[i].task_id, task_id,
                    WUBU_OS_TAINT_LOG_NAME_MAX) == 0 &&
            memcmp((*list)[i].arg_digest, digest, 32u) == 0) {
            return WUBU_OS_OK;
        }
    }
    if (*count == *cap) {
        uint32_t ncap = (*cap == 0u) ? 8u : (*cap * 2u);
        WuBuOSTaintReview *grown = (WuBuOSTaintReview *)realloc(
            *list, (size_t)ncap * sizeof(*grown));
        if (!grown) return WUBU_OS_ENOMEM;
        *list = grown;
        *cap = ncap;
    }
    WuBuOSTaintReview *slot = &(*list)[*count];
    memset(slot, 0, sizeof(*slot));
    (void)snprintf(slot->task_id, sizeof(slot->task_id), "%s", task_id);
    memcpy(slot->arg_digest, digest, 32u);
    (*count)++;
    return WUBU_OS_OK;
}

/* ------------------------------------------------------------------------- */
/* Hash-chained log replay / verification                                    */
/* ------------------------------------------------------------------------- */

static void taint_replay_absorb(uint8_t digest[32], const uint8_t record_hash[32],
                                uint64_t seq, uint32_t flags)
{
    uint8_t buf[32u + 32u + 8u + 4u];
    memcpy(buf, digest, 32u);
    memcpy(buf + 32u, record_hash, 32u);
    taint_put_u64(buf + 64u, seq);
    taint_put_u32(buf + 72u, flags);
    uint8_t next[32];
    taint_sha256(buf, sizeof(buf), next);
    memcpy(digest, next, 32u);
}

static int taint_replay_file(const char *path, WuBuOSTaintReplayReport *out,
                             WuBuOSTaintReview **reviews_out,
                             uint32_t *review_count_out,
                             uint32_t *review_cap_out,
                             uint64_t *size_out)
{
    if (!path || !out) return WUBU_OS_EINVAL;
    memset(out, 0, sizeof(*out));
    if (reviews_out) *reviews_out = NULL;
    if (review_count_out) *review_count_out = 0u;
    if (review_cap_out) *review_cap_out = 0u;
    if (size_out) *size_out = 0u;

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return (errno == ENOENT) ? WUBU_OS_ETAINT_ENOTFOUND : WUBU_OS_EIO;
    }

    uint8_t head[32];
    uint8_t replay_digest[32];
    memset(head, 0, sizeof(head));
    memset(replay_digest, 0, sizeof(replay_digest));
    uint64_t expected_seq = 0u;
    uint64_t records = 0u;
    int rc = WUBU_OS_OK;

    for (;;) {
        uint8_t hdr[TAINT_REC_FIXED_BYTES];
        int got = taint_read_exact(fd, hdr, sizeof(hdr));
        if (got == 0) break;
        if (got < 0) {
            out->broken = true;
            out->hash_errors++;
            rc = WUBU_OS_ETAINT_ECHAIN;
            break;
        }
        if (memcmp(hdr, g_taint_magic, 4u) != 0) {
            out->broken = true;
            out->hash_errors++;
            rc = WUBU_OS_ETAINT_ECHAIN;
            break;
        }
        uint64_t seq = taint_get_u64(hdr + TAINT_REC_OFF_SEQ);
        uint32_t kind = taint_get_u32(hdr + TAINT_REC_OFF_KIND);
        uint32_t flags = taint_get_u32(hdr + TAINT_REC_OFF_FLAGS);
        uint32_t effect_id_len = taint_get_u32(hdr + TAINT_REC_OFF_EID_LEN);
        uint32_t task_id_len = taint_get_u32(hdr + TAINT_REC_OFF_TID_LEN);
        if (effect_id_len > TAINT_REC_BODY_CAP ||
            task_id_len > TAINT_REC_BODY_CAP ||
            (size_t)effect_id_len + (size_t)task_id_len > TAINT_REC_BODY_CAP) {
            out->broken = true;
            out->hash_errors++;
            rc = WUBU_OS_ETAINT_ECHAIN;
            break;
        }
        size_t body_len = (size_t)effect_id_len + (size_t)task_id_len;
        uint8_t *body = NULL;
        if (body_len > 0u) {
            body = (uint8_t *)malloc(body_len);
            if (!body) {
                rc = WUBU_OS_ENOMEM;
                break;
            }
            if (taint_read_exact(fd, body, body_len) != 1) {
                free(body);
                out->broken = true;
                out->hash_errors++;
                rc = WUBU_OS_ETAINT_ECHAIN;
                break;
            }
        }

        if (seq != expected_seq) {
            free(body);
            out->broken = true;
            out->seq_errors++;
            rc = WUBU_OS_ETAINT_ECHAIN;
            break;
        }
        if (memcmp(hdr + TAINT_REC_OFF_PREV, head, 32u) != 0) {
            free(body);
            out->broken = true;
            out->hash_errors++;
            rc = WUBU_OS_ETAINT_ECHAIN;
            break;
        }
        uint8_t computed[32];
        {
            TaintSha256 ctx;
            taint_sha256_init(&ctx);
            taint_sha256_update(&ctx, hdr, TAINT_REC_OFF_HASH);
            if (body_len > 0u) taint_sha256_update(&ctx, body, body_len);
            taint_sha256_final(&ctx, computed);
        }
        if (memcmp(computed, hdr + TAINT_REC_OFF_HASH, 32u) != 0) {
            free(body);
            out->broken = true;
            out->hash_errors++;
            rc = WUBU_OS_ETAINT_ECHAIN;
            break;
        }
        if (kind != TAINT_REC_KIND_EFFECT && kind != TAINT_REC_KIND_REVIEW) {
            free(body);
            out->broken = true;
            out->hash_errors++;
            rc = WUBU_OS_ETAINT_ECHAIN;
            break;
        }

        char task_id[WUBU_OS_TAINT_LOG_NAME_MAX];
        memset(task_id, 0, sizeof(task_id));
        if (task_id_len >= WUBU_OS_TAINT_LOG_NAME_MAX) {
            free(body);
            out->broken = true;
            out->hash_errors++;
            rc = WUBU_OS_ETAINT_ECHAIN;
            break;
        }
        if (task_id_len > 0u) {
            memcpy(task_id, body + effect_id_len, task_id_len);
        }

        if (kind == TAINT_REC_KIND_REVIEW) {
            out->review_records++;
            if (reviews_out) {
                int add_rc = taint_replay_collect_review(
                    reviews_out, review_count_out, review_cap_out,
                    task_id, hdr + TAINT_REC_OFF_ARG_DIG);
                if (add_rc != WUBU_OS_OK) {
                    free(body);
                    rc = add_rc;
                    break;
                }
            }
        } else {
            if ((flags & TAINT_FLAG_ALLOWED) != 0u) out->allowed++;
            else out->denied++;
            if ((flags & TAINT_FLAG_TAINTED) != 0u) out->tainted++;
            if ((flags & TAINT_FLAG_REVIEWED) != 0u) out->reviewed++;
        }

        taint_replay_absorb(replay_digest, hdr + TAINT_REC_OFF_HASH, seq, flags);
        memcpy(head, hdr + TAINT_REC_OFF_HASH, 32u);
        expected_seq++;
        records++;
        free(body);
    }

    struct stat st;
    if (fstat(fd, &st) == 0 && st.st_size >= 0 && size_out) {
        *size_out = (uint64_t)st.st_size;
    }
    (void)close(fd);

    out->records = records;
    memcpy(out->head_hash, head, 32u);
    memcpy(out->replay_digest, replay_digest, 32u);
    if (rc == WUBU_OS_OK) out->ok = true;
    return rc;
}

int wubu_os_taint_log_replay(const char *log_path, WuBuOSTaintReplayReport *out)
{
    return taint_replay_file(log_path, out, NULL, NULL, NULL, NULL);
}

int wubu_os_taint_log_verify(const char *log_path, WuBuOSTaintReplayReport *out)
{
    return taint_replay_file(log_path, out, NULL, NULL, NULL, NULL);
}

/* ------------------------------------------------------------------------- */
/* Append path                                                               */
/* ------------------------------------------------------------------------- */

static int taint_check_log_intact(const WuBuOSTaintLog *log)
{
    if (!log || !log->ready || log->fd < 0) return WUBU_OS_ETAINT_ELOG;
    if (log->fail_closed) return WUBU_OS_ETAINT_ECHAIN;
    struct stat pst;
    struct stat fst;
    if (stat(log->cfg.log_path, &pst) != 0) return WUBU_OS_ETAINT_ELOG;
    if (fstat(log->fd, &fst) != 0) return WUBU_OS_ETAINT_ELOG;
    if (pst.st_dev != fst.st_dev || pst.st_ino != fst.st_ino) {
        return WUBU_OS_ETAINT_ECHAIN;
    }
    if (pst.st_size < 0 || fst.st_size < 0 ||
        (uint64_t)pst.st_size != log->offset ||
        (uint64_t)fst.st_size != log->offset) {
        return WUBU_OS_ETAINT_ECHAIN;
    }
    if (log->cfg.verify_chain_on_gate) {
        WuBuOSTaintReplayReport rep;
        int rrc = taint_replay_file(log->cfg.log_path, &rep, NULL, NULL, NULL, NULL);
        if (rrc != WUBU_OS_OK || !rep.ok || rep.records != log->next_seq ||
            memcmp(rep.head_hash, log->head_hash, 32u) != 0) {
            return (rrc == WUBU_OS_ETAINT_ENOTFOUND) ? WUBU_OS_ETAINT_ELOG
                                                     : WUBU_OS_ETAINT_ECHAIN;
        }
    }
    return WUBU_OS_OK;
}

static int taint_append_record(WuBuOSTaintLog *log, uint32_t kind, uint32_t flags,
                               uint32_t effect_kind, const char *effect_id,
                               uint32_t effect_id_len, const char *task_id,
                               uint32_t task_id_len,
                               const uint8_t arg_digest[32],
                               const uint8_t taint_digest[32],
                               uint8_t out_record_hash[32])
{
    size_t body_len = (size_t)effect_id_len + (size_t)task_id_len;
    if (body_len > TAINT_REC_BODY_CAP) return WUBU_OS_ETAINT_EBOUND;
    size_t total = TAINT_REC_FIXED_BYTES + body_len;
    uint8_t *rec = (uint8_t *)malloc(total);
    if (!rec) return WUBU_OS_ENOMEM;
    memset(rec, 0, TAINT_REC_FIXED_BYTES);
    memcpy(rec, g_taint_magic, 4u);
    taint_put_u64(rec + TAINT_REC_OFF_SEQ, log->next_seq);
    taint_put_u32(rec + TAINT_REC_OFF_KIND, kind);
    taint_put_u32(rec + TAINT_REC_OFF_FLAGS, flags);
    taint_put_u32(rec + TAINT_REC_OFF_EKIND, effect_kind);
    taint_put_u32(rec + TAINT_REC_OFF_EID_LEN, effect_id_len);
    taint_put_u32(rec + TAINT_REC_OFF_TID_LEN, task_id_len);
    memcpy(rec + TAINT_REC_OFF_ARG_DIG, arg_digest, 32u);
    memcpy(rec + TAINT_REC_OFF_TAINT_DIG, taint_digest, 32u);
    memcpy(rec + TAINT_REC_OFF_PREV, log->head_hash, 32u);
    if (effect_id_len > 0u) {
        memcpy(rec + TAINT_REC_FIXED_BYTES, effect_id, effect_id_len);
    }
    if (task_id_len > 0u) {
        memcpy(rec + TAINT_REC_FIXED_BYTES + effect_id_len, task_id, task_id_len);
    }

    uint8_t hash[32];
    {
        TaintSha256 ctx;
        taint_sha256_init(&ctx);
        taint_sha256_update(&ctx, rec, TAINT_REC_OFF_HASH);
        if (body_len > 0u) {
            taint_sha256_update(&ctx, rec + TAINT_REC_FIXED_BYTES, body_len);
        }
        taint_sha256_final(&ctx, hash);
    }
    memcpy(rec + TAINT_REC_OFF_HASH, hash, 32u);

    if (taint_write_all(log->fd, rec, total) != 0) {
        free(rec);
        log->fail_closed = true;
        log->stats.prelog_failures++;
        return WUBU_OS_ETAINT_ELOG;
    }
    if (log->cfg.sync_on_write && fsync(log->fd) != 0) {
        free(rec);
        log->fail_closed = true;
        log->stats.prelog_failures++;
        return WUBU_OS_ETAINT_ELOG;
    }
    memcpy(log->head_hash, hash, 32u);
    if (out_record_hash) memcpy(out_record_hash, hash, 32u);
    log->offset += (uint64_t)total;
    log->next_seq++;
    free(rec);
    return WUBU_OS_OK;
}

/* ------------------------------------------------------------------------- */
/* Init / destroy                                                            */
/* ------------------------------------------------------------------------- */

int wubu_os_taint_log_init(WuBuOSTaintLog *log, const WuBuOSTaintLogCfg *cfg)
{
    if (!log || !cfg) return WUBU_OS_EINVAL;
    int vrc = wubu_os_taint_log_validate_config(cfg);
    if (vrc != WUBU_OS_OK) return vrc;

    memset(log, 0, sizeof(*log));
    log->fd = -1;
    log->cfg = *cfg;

    WuBuOSTaintReplayReport rep;
    WuBuOSTaintReview *reviews = NULL;
    uint32_t review_count = 0u;
    uint32_t review_cap = 0u;
    uint64_t size = 0u;
    int rc = taint_replay_file(cfg->log_path, &rep, &reviews, &review_count,
                               &review_cap, &size);
    if (rc == WUBU_OS_ETAINT_ENOTFOUND) {
        free(reviews);
        int fd = open(cfg->log_path, O_RDWR | O_CREAT | O_APPEND, 0600);
        if (fd < 0) return WUBU_OS_ETAINT_ELOG;
        log->fd = fd;
        log->offset = 0u;
        log->next_seq = 0u;
        log->ready = true;
        return WUBU_OS_OK;
    }
    if (rc != WUBU_OS_OK) {
        free(reviews);
        return rc;
    }

    int fd = open(cfg->log_path, O_RDWR | O_APPEND);
    if (fd < 0) {
        free(reviews);
        return WUBU_OS_ETAINT_ELOG;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0 || (uint64_t)st.st_size != size) {
        (void)close(fd);
        free(reviews);
        return WUBU_OS_ETAINT_ECHAIN;
    }
    log->fd = fd;
    log->offset = size;
    log->next_seq = rep.records;
    memcpy(log->head_hash, rep.head_hash, 32u);
    log->reviews = reviews;
    log->review_count = review_count;
    log->review_cap = review_cap;
    log->ready = true;
    return WUBU_OS_OK;
}

void wubu_os_taint_log_destroy(WuBuOSTaintLog *log)
{
    if (!log) return;
    if (log->fd >= 0) (void)close(log->fd);
    for (uint32_t i = 0u; i < log->taint_count; i++) {
        free(log->taint[i].bytes);
    }
    free(log->taint);
    free(log->reviews);
    memset(log, 0, sizeof(*log));
    log->fd = -1;
}

/* ------------------------------------------------------------------------- */
/* Taint registration                                                        */
/* ------------------------------------------------------------------------- */

int wubu_os_taint_register(WuBuOSTaintLog *log, const char *task_id,
                           const void *data, size_t len,
                           uint8_t out_digest[WUBU_OS_TAINT_LOG_HASH_BYTES])
{
    if (!log || !log->ready) return WUBU_OS_EINVAL;
    if (!taint_valid_task_id(task_id)) return WUBU_OS_EINVAL;
    if (!data || len == 0u) return WUBU_OS_EINVAL;
    if (log->taint_count >= log->cfg.max_taint_entries) return WUBU_OS_ETAINT_EBOUND;
    if (len > log->cfg.max_taint_bytes ||
        log->taint_bytes > log->cfg.max_taint_bytes - len) {
        return WUBU_OS_ETAINT_EBOUND;
    }

    uint8_t digest[32];
    taint_sha256(data, len, digest);

    WuBuOSTaintEntry *grown = (WuBuOSTaintEntry *)realloc(
        log->taint, (size_t)(log->taint_count + 1u) * sizeof(*grown));
    if (!grown) return WUBU_OS_ENOMEM;
    log->taint = grown;
    WuBuOSTaintEntry *slot = &log->taint[log->taint_count];
    memset(slot, 0, sizeof(*slot));
    slot->bytes = (uint8_t *)malloc(len);
    if (!slot->bytes) return WUBU_OS_ENOMEM;
    memcpy(slot->bytes, data, len);
    slot->len = len;
    memcpy(slot->digest, digest, 32u);
    (void)snprintf(slot->task_id, sizeof(slot->task_id), "%s", task_id);
    log->taint_count++;
    log->taint_bytes += len;
    if (out_digest) memcpy(out_digest, digest, 32u);
    return WUBU_OS_OK;
}

/* ------------------------------------------------------------------------- */
/* Taint matching + review                                                   */
/* ------------------------------------------------------------------------- */

static bool taint_overlaps(const uint8_t *args, size_t args_len,
                           const uint8_t *taint, size_t taint_len,
                           const uint32_t *windows, uint32_t window_count)
{
    for (uint32_t i = 0u; i < window_count; i++) {
        size_t w = (size_t)windows[i];
        if (w == 0u || w > args_len || w > taint_len) continue;
        for (size_t a = 0u; a + w <= args_len; a++) {
            for (size_t t = 0u; t + w <= taint_len; t++) {
                if (memcmp(args + a, taint + t, w) == 0) return true;
            }
        }
    }
    return false;
}

static bool taint_task_overlaps(const WuBuOSTaintLog *log, const char *task_id,
                                const uint8_t *args, size_t args_len)
{
    for (uint32_t i = 0u; i < log->taint_count; i++) {
        const WuBuOSTaintEntry *entry = &log->taint[i];
        if (strncmp(entry->task_id, task_id, WUBU_OS_TAINT_LOG_NAME_MAX) != 0) {
            continue;
        }
        if (taint_overlaps(args, args_len, entry->bytes, entry->len,
                           log->cfg.windows, log->cfg.window_count)) {
            return true;
        }
    }
    return false;
}

static void taint_context_digest(const WuBuOSTaintLog *log, const char *task_id,
                                 uint8_t out[32])
{
    TaintSha256 ctx;
    taint_sha256_init(&ctx);
    bool any = false;
    for (uint32_t i = 0u; i < log->taint_count; i++) {
        if (strncmp(log->taint[i].task_id, task_id,
                    WUBU_OS_TAINT_LOG_NAME_MAX) != 0) {
            continue;
        }
        taint_sha256_update(&ctx, log->taint[i].digest, 32u);
        any = true;
    }
    if (!any) {
        memset(out, 0, 32u);
        return;
    }
    taint_sha256_final(&ctx, out);
}

static int taint_effect_digest(const WuBuOSTaintEffect *effect,
                               uint8_t out[32])
{
    if (!effect) return WUBU_OS_EINVAL;
    if (effect->args_len > 0u && !effect->args) return WUBU_OS_EINVAL;
    taint_sha256(effect->args, effect->args_len, out);
    return WUBU_OS_OK;
}

int wubu_os_taint_review(WuBuOSTaintLog *log, const WuBuOSTaintEffect *effect)
{
    if (!log || !log->ready || !effect) return WUBU_OS_EINVAL;
    if (!taint_valid_task_id(effect->task_id)) return WUBU_OS_EINVAL;
    if (effect->args_len > log->cfg.max_args_bytes) return WUBU_OS_EINVAL;

    uint8_t arg_digest[32];
    int drc = taint_effect_digest(effect, arg_digest);
    if (drc != WUBU_OS_OK) return drc;

    if (taint_review_exists(log, effect->task_id, arg_digest)) {
        return WUBU_OS_OK;
    }

    int rc = taint_check_log_intact(log);
    if (rc != WUBU_OS_OK) {
        log->stats.chain_failures++;
        log->fail_closed = true;
        return rc;
    }
    rc = taint_review_reserve(log);
    if (rc != WUBU_OS_OK) return rc;

    uint32_t task_id_len = (uint32_t)strlen(effect->task_id);
    uint8_t zero_digest[32];
    memset(zero_digest, 0, sizeof(zero_digest));
    rc = taint_append_record(log, TAINT_REC_KIND_REVIEW, 0u, 0u,
                             NULL, 0u, effect->task_id, task_id_len,
                             arg_digest, zero_digest, NULL);
    if (rc != WUBU_OS_OK) return rc;

    rc = taint_review_put(log, effect->task_id, arg_digest);
    if (rc != WUBU_OS_OK) return rc;
    return WUBU_OS_OK;
}

/* ------------------------------------------------------------------------- */
/* Taint gate                                                                */
/* ------------------------------------------------------------------------- */

int wubu_os_taint_gate(WuBuOSTaintLog *log, const WuBuOSTaintEffect *effect,
                       WuBuOSTaintGateResult *out)
{
    if (!out) return WUBU_OS_EINVAL;
    memset(out, 0, sizeof(*out));
    out->decision = WUBU_OS_TAINT_DECISION_DENY;
    out->reason = WUBU_OS_TAINT_REASON_PRELOG;

    if (!log || !log->ready || log->fd < 0) {
        if (log) log->stats.prelog_failures++;
        return WUBU_OS_ETAINT_ELOG;
    }
    log->stats.gate_calls++;

    if (!effect || !taint_valid_task_id(effect->task_id) ||
        !effect->effect_id || effect->effect_id[0] == '\0') {
        return WUBU_OS_EINVAL;
    }
    size_t effect_id_len_sz = strlen(effect->effect_id);
    if (effect_id_len_sz > log->cfg.max_effect_id_bytes ||
        effect_id_len_sz > TAINT_REC_BODY_CAP) {
        out->reason = WUBU_OS_TAINT_REASON_PRELOG;
        log->stats.prelog_failures++;
        return WUBU_OS_ETAINT_EBOUND;
    }
    if (effect->args_len > log->cfg.max_args_bytes ||
        (effect->args_len > 0u && !effect->args)) {
        return WUBU_OS_EINVAL;
    }

    uint8_t arg_digest[32];
    int drc = taint_effect_digest(effect, arg_digest);
    if (drc != WUBU_OS_OK) return drc;
    memcpy(out->arg_digest, arg_digest, 32u);

    bool reviewed = taint_review_exists(log, effect->task_id, arg_digest);
    bool tainted = taint_task_overlaps(log, effect->task_id,
                                        (const uint8_t *)effect->args,
                                        effect->args_len);
    out->tainted = tainted;
    out->reviewed = reviewed;

    uint8_t taint_digest[32];
    taint_context_digest(log, effect->task_id, taint_digest);

    int rc = taint_check_log_intact(log);
    if (rc != WUBU_OS_OK) {
        out->decision = WUBU_OS_TAINT_DECISION_DENY;
        out->reason = (rc == WUBU_OS_ETAINT_ECHAIN) ? WUBU_OS_TAINT_REASON_CHAIN
                                                     : WUBU_OS_TAINT_REASON_PRELOG;
        if (rc == WUBU_OS_ETAINT_ECHAIN) log->stats.chain_failures++;
        else log->stats.prelog_failures++;
        log->fail_closed = true;
        return rc;
    }

    bool allow = !(tainted && !reviewed);
    uint32_t flags = 0u;
    if (allow) flags |= TAINT_FLAG_ALLOWED;
    if (tainted) flags |= TAINT_FLAG_TAINTED;
    if (reviewed) flags |= TAINT_FLAG_REVIEWED;

    uint32_t task_id_len = (uint32_t)strlen(effect->task_id);
    uint32_t effect_id_len = (uint32_t)effect_id_len_sz;
    uint8_t record_hash[32];
    rc = taint_append_record(log, TAINT_REC_KIND_EFFECT, flags, effect->effect_kind,
                             effect->effect_id, effect_id_len,
                             effect->task_id, task_id_len,
                             arg_digest, taint_digest, record_hash);
    if (rc != WUBU_OS_OK) {
        out->decision = WUBU_OS_TAINT_DECISION_DENY;
        out->reason = WUBU_OS_TAINT_REASON_PRELOG;
        return rc;
    }

    out->logged = true;
    out->seq = log->next_seq - 1u;
    memcpy(out->record_hash, record_hash, 32u);
    log->stats.tainted += tainted ? 1u : 0u;
    if (allow) {
        out->decision = WUBU_OS_TAINT_DECISION_ALLOW;
        out->reason = WUBU_OS_TAINT_REASON_NONE;
        log->stats.allowed++;
        if (tainted && reviewed) log->stats.reviewed_allowed++;
        return WUBU_OS_OK;
    }

    out->decision = WUBU_OS_TAINT_DECISION_DENY;
    out->reason = WUBU_OS_TAINT_REASON_TAINT;
    log->stats.denied++;
    return WUBU_OS_ETAINT_EDENIED;
}

void wubu_os_taint_stats(const WuBuOSTaintLog *log, WuBuOSTaintStats *out)
{
    if (!out) return;
    if (!log) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = log->stats;
}

const char *wubu_os_taint_decision_name(WuBuOSTaintDecision decision)
{
    return (decision == WUBU_OS_TAINT_DECISION_ALLOW) ? "allow" : "deny";
}
