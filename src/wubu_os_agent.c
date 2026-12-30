/*
 * wubu_os_agent.c -- Episode-persistent agentic session layer on top of the
 *                    WuBuOS kernel substrate and hierarchical KVFS pager.
 *
 * Reuses wubu_os.h (syscall ABI, trapped symbolic tool evaluator, KV mount)
 * and wubu_kvfs_pager.h (paged KV store, hierarchical index, needle bench)
 * directly.  No pager or ABI logic is forked here.
 */
#include "wubu_os_agent.h"
#include "wubu_os_resume.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* Structural record layout (format constants, never tuning hyperparameters) */
/* ------------------------------------------------------------------------- */

#define AGENT_REC_HDR_BYTES    18u
#define AGENT_REC_TRL_BYTES    8u
#define AGENT_REC_MAX_PAYLOAD  (1u << 20)
#define AGENT_TURN_RECORD_BYTES 24u
#define AGENT_PATH_EXTRA       16u

/*
 * Per-turn trace payload: step u64, turn u64, outcome u32, reserved u32,
 * value u64, latency_us u64, tool[64], detail[192].  The tool/detail bounds
 * are the resume provenance bounds, not new literals.
 */
#define AGENT_TURN_TRACE_RECORD_BYTES \
    (8u + 8u + 4u + 4u + 8u + 8u + \
     WUBU_OS_RESUME_TOOL_MAX + WUBU_OS_RESUME_DETAIL_MAX)

static const uint8_t agent_rec_magic[4]    = { 'W', 'A', 'G', 'J' };
static const uint8_t agent_commit_magic[4] = { 'W', 'A', 'G', 'C' };

/* ------------------------------------------------------------------------- */
/* Little-endian codec                                                       */
/* ------------------------------------------------------------------------- */

static void agent_put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t agent_get_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void agent_put_u64(uint8_t *p, uint64_t v)
{
    agent_put_u32(p, (uint32_t)(v & 0xFFFFFFFFull));
    agent_put_u32(p + 4, (uint32_t)(v >> 32));
}

static uint64_t agent_get_u64(const uint8_t *p)
{
    return (uint64_t)agent_get_u32(p) | ((uint64_t)agent_get_u32(p + 4) << 32);
}

static uint64_t agent_monotonic_us(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0u;
    return (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)ts.tv_nsec / 1000ull;
}

/* ------------------------------------------------------------------------- */
/* SHA-256 (used for byte-exact state equality checks)                       */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t h[8];
    uint64_t bits;
    uint8_t  block[64];
    size_t   used;
} AgentSha256;

static uint32_t agent_rotr32(uint32_t x, unsigned n)
{
    return (x >> n) | (x << (32u - n));
}

static const uint32_t agent_sha_k[64] = {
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

static void agent_sha256_block(AgentSha256 *s, const uint8_t block[64])
{
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = agent_rotr32(w[i - 15], 7u) ^
                      agent_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = agent_rotr32(w[i - 2], 17u) ^
                      agent_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3];
    uint32_t e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t s1 = agent_rotr32(e, 6u) ^ agent_rotr32(e, 11u) ^
                      agent_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + agent_sha_k[i] + w[i];
        uint32_t s0 = agent_rotr32(a, 2u) ^ agent_rotr32(a, 13u) ^
                      agent_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
    s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

static void agent_sha256_init(AgentSha256 *s)
{
    memset(s, 0, sizeof(*s));
    s->h[0] = 0x6a09e667u; s->h[1] = 0xbb67ae85u;
    s->h[2] = 0x3c6ef372u; s->h[3] = 0xa54ff53au;
    s->h[4] = 0x510e527fu; s->h[5] = 0x9b05688cu;
    s->h[6] = 0x1f83d9abu; s->h[7] = 0x5be0cd19u;
}

static void agent_sha256_update(AgentSha256 *s, const void *data, size_t len)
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
            agent_sha256_block(s, s->block);
            s->used = 0u;
        }
    }
}

static void agent_sha256_final(AgentSha256 *s, uint8_t out[32])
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
    agent_sha256_update(s, pad, pad_len);
    /* agent_sha256_update just added pad bytes to the bit counter; the digest
     * itself is unaffected because only the message length is encoded here. */
    s->bits = bits;
    agent_sha256_update(s, len_be, sizeof(len_be));
    for (int i = 0; i < 8; i++) {
        out[i * 4]     = (uint8_t)((s->h[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = (uint8_t)((s->h[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = (uint8_t)((s->h[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = (uint8_t)(s->h[i] & 0xFFu);
    }
}

int wubu_os_agent_sha256(const void *data, size_t len,
                         uint8_t out[WUBU_OS_AGENT_SHA256_BYTES])
{
    if (!out) return WUBU_OS_EINVAL;
    if (!data && len > 0u) return WUBU_OS_EINVAL;
    AgentSha256 ctx;
    agent_sha256_init(&ctx);
    agent_sha256_update(&ctx, data, len);
    agent_sha256_final(&ctx, out);
    return WUBU_OS_OK;
}

int wubu_os_agent_sha256_file(const char *path,
                              uint8_t out[WUBU_OS_AGENT_SHA256_BYTES])
{
    if (!path || !out) return WUBU_OS_EINVAL;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return (errno == ENOENT) ? WUBU_OS_AGENT_ENOTFOUND : WUBU_OS_EIO;
    AgentSha256 ctx;
    agent_sha256_init(&ctx);
    uint8_t buf[65536];
    for (;;) {
        ssize_t n = read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            (void)close(fd);
            return WUBU_OS_EIO;
        }
        if (n == 0) break;
        agent_sha256_update(&ctx, buf, (size_t)n);
    }
    (void)close(fd);
    agent_sha256_final(&ctx, out);
    return WUBU_OS_OK;
}

/* ------------------------------------------------------------------------- */
/* Small POSIX helpers                                                       */
/* ------------------------------------------------------------------------- */

static int agent_write_all(int fd, const void *buf, size_t len)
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

static int agent_read_at(int fd, void *buf, size_t len, off_t off)
{
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0u;
    while (got < len) {
        ssize_t n = pread(fd, p + got, len - got, off + (off_t)got);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        got += (size_t)n;
    }
    return 0;
}

static int agent_mkdir_p(const char *path)
{
    char tmp[WUBU_OS_AGENT_PATH_MAX + WUBU_OS_AGENT_NAME_MAX + AGENT_PATH_EXTRA];
    size_t n = strlen(path);
    if (n == 0u || n >= sizeof(tmp)) return WUBU_OS_EINVAL;
    memcpy(tmp, path, n + 1u);
    for (size_t i = 1u; i < n; i++) {
        if (tmp[i] != '/') continue;
        tmp[i] = '\0';
        if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return WUBU_OS_EIO;
        tmp[i] = '/';
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return WUBU_OS_EIO;
    struct stat st;
    if (stat(tmp, &st) != 0 || !S_ISDIR(st.st_mode)) return WUBU_OS_EIO;
    return WUBU_OS_OK;
}

static int agent_file_exists(const char *path)
{
    struct stat st;
    return (stat(path, &st) == 0 && S_ISREG(st.st_mode));
}

/* ------------------------------------------------------------------------- */
/* Config                                                                    */
/* ------------------------------------------------------------------------- */

void wubu_os_agent_default_config(WuBuOSAgentCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    wubu_os_default_config(&cfg->os);
    snprintf(cfg->workspace_root, sizeof(cfg->workspace_root),
             "/tmp/wubuos_agent_workspace");
    snprintf(cfg->continuation_name, sizeof(cfg->continuation_name),
             "continuation.txt");
    cfg->max_turns              = 64u;
    cfg->context_resets         = 3u;
    cfg->kv_budget_pages        = 64u;
    cfg->interior_bound         = 0.80;
    cfg->continuation_max_bytes = 1u << 20;
    cfg->needle_count           = 8u;
    cfg->seed                   = 1u;
    cfg->journal_enabled        = true;
    cfg->sync_on_write          = false;
    cfg->audit_enabled          = false;
    wubu_os_audit_default_config(&cfg->audit);
    cfg->audit_kind             = 0u;
    cfg->audit_target           = 0u;
    cfg->os.kv_journal          = true;
    cfg->os.kv_sync             = false;
    cfg->os.kv_recover          = true;
}

static void agent_audit_config(const WuBuOSAgentCfg *cfg,
                               WuBuOSAuditConfig *out)
{
    *out = cfg->audit;
    snprintf(out->agent_root, sizeof(out->agent_root), "%s",
             cfg->workspace_root);
}

int wubu_os_agent_validate_config(const WuBuOSAgentCfg *cfg)
{
    if (!cfg) return WUBU_OS_EINVAL;
    if (cfg->workspace_root[0] == '\0') return WUBU_OS_EINVAL;
    if (cfg->continuation_name[0] == '\0') return WUBU_OS_EINVAL;
    if (strchr(cfg->continuation_name, '/') != NULL) return WUBU_OS_EINVAL;
    if (strcmp(cfg->continuation_name, ".") == 0 ||
        strcmp(cfg->continuation_name, "..") == 0) return WUBU_OS_EINVAL;
    if (cfg->max_turns == 0u) return WUBU_OS_EINVAL;
    if (cfg->kv_budget_pages == 0u) return WUBU_OS_EINVAL;
    if (cfg->needle_count == 0u) return WUBU_OS_EINVAL;
    if (!isfinite(cfg->interior_bound) || !(cfg->interior_bound > 0.0) ||
        !(cfg->interior_bound < 1.0)) return WUBU_OS_EINVAL;
    if (cfg->continuation_max_bytes < 64u) return WUBU_OS_EINVAL;
    if ((uint64_t)cfg->continuation_max_bytes > (uint64_t)AGENT_REC_MAX_PAYLOAD) {
        return WUBU_OS_EINVAL;
    }
    if (cfg->audit_enabled) {
        WuBuOSAuditConfig audit;
        agent_audit_config(cfg, &audit);
        int arc = wubu_os_audit_validate_config(&audit);
        if (arc != WUBU_OS_AUDIT_OK) return arc;
        if (cfg->audit_kind == 0u) return WUBU_OS_EINVAL;
    }
    return wubu_os_validate_config(&cfg->os);
}

/* ------------------------------------------------------------------------- */
/* Journal: atomic mutation records (pending header -> payload -> commit)    */
/* ------------------------------------------------------------------------- */

static int agent_journal_write(WuBuOSAgent *a, uint32_t kind,
                               const void *payload, size_t payload_len)
{
    if (!a->cfg.journal_enabled) return WUBU_OS_OK;
    if (a->journal_fd < 0) return WUBU_OS_EIO;
    if (payload_len > (size_t)AGENT_REC_MAX_PAYLOAD) return WUBU_OS_EBOUND;
    if (payload_len > 0u && !payload) return WUBU_OS_EINVAL;

    size_t total = AGENT_REC_HDR_BYTES + payload_len + AGENT_REC_TRL_BYTES;
    uint8_t *rec = (uint8_t *)calloc(total, 1u);
    if (!rec) return WUBU_OS_ENOMEM;

    memcpy(rec, agent_rec_magic, 4u);
    rec[4] = (uint8_t)kind;
    rec[5] = 0u;
    agent_put_u32(rec + 6u, (uint32_t)payload_len);
    agent_put_u32(rec + 10u, wubu_kvfs_pager_crc32c(payload, payload_len));
    agent_put_u32(rec + 14u, (uint32_t)(a->journal_seq & 0xFFFFFFFFull));
    if (payload_len > 0u) {
        memcpy(rec + AGENT_REC_HDR_BYTES, payload, payload_len);
    }
    size_t trl_off = AGENT_REC_HDR_BYTES + payload_len;
    memcpy(rec + trl_off, agent_commit_magic, 4u);
    uint32_t rec_crc = wubu_kvfs_pager_crc32c(rec, trl_off);
    agent_put_u32(rec + trl_off + 4u, rec_crc);

    /* Three-phase commit: pending header, payload, then the commit trailer. */
    int rc = WUBU_OS_OK;
    if (agent_write_all(a->journal_fd, rec, AGENT_REC_HDR_BYTES) != 0) {
        rc = WUBU_OS_EIO;
    }
    if (rc == WUBU_OS_OK && payload_len > 0u &&
        agent_write_all(a->journal_fd, rec + AGENT_REC_HDR_BYTES, payload_len) != 0) {
        rc = WUBU_OS_EIO;
    }
    if (rc == WUBU_OS_OK && a->cfg.sync_on_write) {
        if (fsync(a->journal_fd) != 0) rc = WUBU_OS_EIO;
    }
    if (rc == WUBU_OS_OK &&
        agent_write_all(a->journal_fd, rec + trl_off, AGENT_REC_TRL_BYTES) != 0) {
        rc = WUBU_OS_EIO;
    }
    if (rc == WUBU_OS_OK && a->cfg.sync_on_write) {
        if (fsync(a->journal_fd) != 0) rc = WUBU_OS_EIO;
    }
    free(rec);
    if (rc != WUBU_OS_OK) return rc;
    a->journal_seq++;
    a->stats.journal_records++;
    a->stats.journal_commits++;
    return WUBU_OS_OK;
}

/* ------------------------------------------------------------------------- */
/* Replay state                                                              */
/* ------------------------------------------------------------------------- */

typedef struct {
    char    *buf;
    size_t   len;
    size_t   cap;
    uint32_t turn;
    uint32_t accepted;
    uint32_t rejected;
    uint64_t last_value;
} AgentState;

static int agent_state_apply(AgentState *s, uint32_t kind,
                             const uint8_t *payload, size_t payload_len)
{
    switch (kind) {
    case (uint32_t)WUBU_OS_AGENT_MUT_APPEND:
        if (payload_len == 0u) return WUBU_OS_AGENT_ECORRUPT;
        if (s->len + payload_len > s->cap) return WUBU_OS_AGENT_ECORRUPT;
        memcpy(s->buf + s->len, payload, payload_len);
        s->len += payload_len;
        return WUBU_OS_OK;
    case (uint32_t)WUBU_OS_AGENT_MUT_REVISE:
        if (payload_len > s->cap) return WUBU_OS_AGENT_ECORRUPT;
        if (payload_len > 0u) memcpy(s->buf, payload, payload_len);
        s->len = payload_len;
        return WUBU_OS_OK;
    case (uint32_t)WUBU_OS_AGENT_MUT_TURN:
        if (payload_len != AGENT_TURN_RECORD_BYTES) return WUBU_OS_AGENT_ECORRUPT;
        s->turn       = agent_get_u32(payload);
        s->accepted   = agent_get_u32(payload + 4u);
        s->rejected   = agent_get_u32(payload + 8u);
        s->last_value = agent_get_u64(payload + 16u);
        return WUBU_OS_OK;
    case (uint32_t)WUBU_OS_AGENT_MUT_TURN_TRACE: {
        if (payload_len != AGENT_TURN_TRACE_RECORD_BYTES) {
            return WUBU_OS_AGENT_ECORRUPT;
        }
        uint64_t turn = agent_get_u64(payload + 8u);
        uint32_t outcome = agent_get_u32(payload + 16u);
        uint64_t value = agent_get_u64(payload + 24u);
        if (turn > UINT32_MAX) return WUBU_OS_AGENT_ECORRUPT;
        s->turn = (uint32_t)turn;
        if (outcome == WUBU_OS_PROV_ALLOW) {
            s->accepted++;
            s->last_value = value;
        } else if (outcome == WUBU_OS_PROV_DENY) {
            s->rejected++;
        } else {
            return WUBU_OS_AGENT_ECORRUPT;
        }
        return WUBU_OS_OK;
    }
    case (uint32_t)WUBU_OS_AGENT_MUT_RESET:
        if (payload_len != 0u) return WUBU_OS_AGENT_ECORRUPT;
        return WUBU_OS_OK;
    default:
        return WUBU_OS_AGENT_ECORRUPT;
    }
}

static void agent_digest_state(const WuBuOSAgent *a,
                               uint8_t out[WUBU_OS_AGENT_SHA256_BYTES])
{
    static const char tag[] = "WUBUOSAGENTSTATE";
    AgentSha256 ctx;
    agent_sha256_init(&ctx);
    agent_sha256_update(&ctx, tag, sizeof(tag) - 1u);
    uint8_t meta[32];
    agent_put_u64(meta, (uint64_t)a->continuation_len);
    agent_put_u32(meta + 8u, a->turn);
    agent_put_u32(meta + 12u, a->accepted);
    agent_put_u32(meta + 16u, a->rejected);
    agent_put_u32(meta + 20u, 0u);
    agent_put_u64(meta + 24u, a->last_value);
    agent_sha256_update(&ctx, meta, sizeof(meta));
    agent_sha256_update(&ctx, a->continuation, a->continuation_len);
    agent_sha256_final(&ctx, out);
}

/* ------------------------------------------------------------------------- */
/* Continuation file persistence                                             */
/* ------------------------------------------------------------------------- */

static int agent_write_continuation_file(WuBuOSAgent *a)
{
    char tmp[sizeof(a->continuation_path) + 8u];
    int n = snprintf(tmp, sizeof(tmp), "%s.tmp", a->continuation_path);
    if (n <= 0 || (size_t)n >= sizeof(tmp)) return WUBU_OS_EINVAL;

    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return WUBU_OS_EIO;
    int rc = WUBU_OS_OK;
    if (a->continuation_len > 0u &&
        agent_write_all(fd, a->continuation, a->continuation_len) != 0) {
        rc = WUBU_OS_EIO;
    }
    if (rc == WUBU_OS_OK && a->cfg.sync_on_write) {
        if (fsync(fd) != 0) rc = WUBU_OS_EIO;
    }
    (void)close(fd);
    if (rc != WUBU_OS_OK) {
        (void)unlink(tmp);
        return rc;
    }
    if (rename(tmp, a->continuation_path) != 0) {
        (void)unlink(tmp);
        return WUBU_OS_EIO;
    }
    return WUBU_OS_OK;
}

static int agent_load_continuation_file(WuBuOSAgent *a)
{
    int fd = open(a->continuation_path, O_RDONLY);
    if (fd < 0) return (errno == ENOENT) ? WUBU_OS_OK : WUBU_OS_EIO;
    struct stat st;
    if (fstat(fd, &st) != 0) { (void)close(fd); return WUBU_OS_EIO; }
    if (st.st_size < 0 || (uint64_t)st.st_size > (uint64_t)a->continuation_cap) {
        (void)close(fd);
        return WUBU_OS_EBOUND;
    }
    size_t len = (size_t)st.st_size;
    size_t got = 0u;
    while (got < len) {
        ssize_t n = read(fd, a->continuation + got, len - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            (void)close(fd);
            return WUBU_OS_EIO;
        }
        if (n == 0) break;
        got += (size_t)n;
    }
    (void)close(fd);
    a->continuation_len = got;
    return WUBU_OS_OK;
}

/* ------------------------------------------------------------------------- */
/* Recovery                                                                  */
/* ------------------------------------------------------------------------- */

int wubu_os_agent_recover(WuBuOSAgent *a, WuBuOSAgentRecoveryReport *out)
{
    if (!a || !a->ready) return WUBU_OS_EINVAL;
    WuBuOSAgentRecoveryReport rep;
    memset(&rep, 0, sizeof(rep));

    if (!a->cfg.journal_enabled) {
        if (a->cfg.audit_enabled) {
            WuBuOSAuditInfo info;
            memset(&info, 0, sizeof(info));
            int av = wubu_os_audit_verify(&a->audit, &info);
            rep.audit_records = info.record_count;
            memcpy(rep.audit_head, info.head_hash, WUBU_OS_AGENT_SHA256_BYTES);
            if (av != WUBU_OS_AUDIT_OK || info.record_count != 0u) {
                rep.audit_verified = false;
                if (out) *out = rep;
                return WUBU_OS_AGENT_EAUDIT;
            }
            rep.audit_verified = true;
            a->stats.audit_records = info.record_count;
            memcpy(a->stats.audit_head, info.head_hash,
                   WUBU_OS_AGENT_SHA256_BYTES);
            a->stats.audit_verified = true;
        }
        if (out) *out = rep;
        return WUBU_OS_OK;
    }

    int fd = open(a->journal_path, O_RDWR);
    if (fd < 0) {
        if (errno == ENOENT) {
            if (out) *out = rep;
            return WUBU_OS_OK;
        }
        return WUBU_OS_EIO;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0) {
        (void)close(fd);
        return WUBU_OS_EIO;
    }
    uint64_t file_size = (uint64_t)st.st_size;

    AgentState state;
    memset(&state, 0, sizeof(state));
    state.cap = a->continuation_cap;
    state.buf = (char *)calloc(state.cap > 0u ? state.cap : 1u, 1u);
    if (!state.buf) {
        (void)close(fd);
        return WUBU_OS_ENOMEM;
    }

    uint64_t off = 0u;
    uint64_t committed = 0u;
    bool torn = false;
    bool corrupt = false;

    while (off + (uint64_t)AGENT_REC_HDR_BYTES <= file_size) {
        uint8_t hdr[AGENT_REC_HDR_BYTES];
        if (agent_read_at(fd, hdr, sizeof(hdr), (off_t)off) != 0) {
            corrupt = true;
            break;
        }
        if (memcmp(hdr, agent_rec_magic, 4u) != 0) {
            corrupt = true;
            break;
        }
        uint32_t kind = (uint32_t)hdr[4];
        uint32_t payload_len = agent_get_u32(hdr + 6u);
        uint32_t payload_crc = agent_get_u32(hdr + 10u);
        if (payload_len > AGENT_REC_MAX_PAYLOAD) {
            corrupt = true;
            break;
        }
        uint64_t rec_total = (uint64_t)AGENT_REC_HDR_BYTES +
                             (uint64_t)payload_len + (uint64_t)AGENT_REC_TRL_BYTES;
        if (off + rec_total > file_size) {
            torn = true;
            break;
        }
        uint8_t *pl = (uint8_t *)calloc(payload_len > 0u ? payload_len : 1u, 1u);
        if (!pl) {
            free(state.buf);
            (void)close(fd);
            return WUBU_OS_ENOMEM;
        }
        uint8_t trl[AGENT_REC_TRL_BYTES];
        if (agent_read_at(fd, pl, payload_len, (off_t)(off + AGENT_REC_HDR_BYTES)) != 0 ||
            agent_read_at(fd, trl, sizeof(trl),
                          (off_t)(off + AGENT_REC_HDR_BYTES + payload_len)) != 0) {
            free(pl);
            corrupt = true;
            break;
        }
        if (memcmp(trl, agent_commit_magic, 4u) != 0) {
            free(pl);
            torn = true;
            break;
        }
        uint32_t rec_crc = agent_get_u32(trl + 4u);
        uint8_t *hb = (uint8_t *)malloc((size_t)AGENT_REC_HDR_BYTES + payload_len);
        if (!hb) {
            free(pl);
            free(state.buf);
            (void)close(fd);
            return WUBU_OS_ENOMEM;
        }
        memcpy(hb, hdr, AGENT_REC_HDR_BYTES);
        if (payload_len > 0u) memcpy(hb + AGENT_REC_HDR_BYTES, pl, payload_len);
        uint32_t calc = wubu_kvfs_pager_crc32c(hb, (size_t)AGENT_REC_HDR_BYTES + payload_len);
        free(hb);
        if (calc != rec_crc ||
            wubu_kvfs_pager_crc32c(pl, payload_len) != payload_crc) {
            free(pl);
            corrupt = true;
            break;
        }
        int arc = agent_state_apply(&state, kind, pl, payload_len);
        free(pl);
        if (arc != WUBU_OS_OK) {
            corrupt = true;
            break;
        }
        committed++;
        off += rec_total;
    }
    if (!corrupt && !torn && off < file_size) torn = true;

    if (corrupt) {
        free(state.buf);
        (void)close(fd);
        rep.records_scanned = off;
        rep.committed_replayed = committed;
        rep.corruption_detected = true;
        rep.applied = false;
        if (out) *out = rep;
        return WUBU_OS_ECRC;
    }

    if (a->cfg.audit_enabled) {
        WuBuOSAuditInfo info;
        memset(&info, 0, sizeof(info));
        int av = wubu_os_audit_verify(&a->audit, &info);
        rep.audit_records = info.record_count;
        memcpy(rep.audit_head, info.head_hash, WUBU_OS_AGENT_SHA256_BYTES);
        if (av != WUBU_OS_AUDIT_OK ||
            info.record_count != (uint64_t)state.turn) {
            free(state.buf);
            (void)close(fd);
            rep.records_scanned = off;
            rep.committed_replayed = committed;
            rep.torn_tail = torn;
            rep.audit_verified = false;
            rep.corruption_detected = false;
            rep.applied = false;
            if (out) *out = rep;
            return WUBU_OS_AGENT_EAUDIT;
        }
        rep.audit_verified = true;
    }

    uint64_t rolled = 0u;
    uint64_t truncated = 0u;
    if (torn) {
        rolled = 1u;
        truncated = file_size - off;
        if (ftruncate(fd, (off_t)off) != 0) {
            free(state.buf);
            (void)close(fd);
            return WUBU_OS_EIO;
        }
        (void)fsync(fd);
    }
    (void)close(fd);

    memcpy(a->continuation, state.buf, state.len);
    a->continuation_len = state.len;
    a->turn = state.turn;
    a->accepted = state.accepted;
    a->rejected = state.rejected;
    a->last_value = state.last_value;
    free(state.buf);

    int wrc = agent_write_continuation_file(a);
    if (wrc != WUBU_OS_OK) return wrc;

    a->stats.turns = (uint64_t)a->turn;
    a->stats.tool_submitted = (uint64_t)a->turn;
    a->stats.tool_accepted = (uint64_t)a->accepted;
    a->stats.tool_rejected = (uint64_t)a->rejected;
    a->stats.last_value = a->last_value;

    agent_digest_state(a, a->state_sha256);
    memcpy(a->stats.state_sha256, a->state_sha256, WUBU_OS_AGENT_SHA256_BYTES);
    a->journal_seq = committed;
    a->stats.journal_replayed += committed;
    a->stats.journal_rollbacks += rolled;
    if (a->cfg.audit_enabled) {
        a->stats.audit_records = rep.audit_records;
        memcpy(a->stats.audit_head, rep.audit_head,
               WUBU_OS_AGENT_SHA256_BYTES);
        a->stats.audit_verified = true;
    }
    a->stats.recovered = true;

    rep.records_scanned = committed + rolled;
    rep.committed_replayed = committed;
    rep.rolled_back = rolled;
    rep.truncated_bytes = truncated;
    rep.continuation_bytes = (uint64_t)a->continuation_len;
    memcpy(rep.state_sha256, a->state_sha256, WUBU_OS_AGENT_SHA256_BYTES);
    rep.torn_tail = torn;
    rep.corruption_detected = false;
    rep.applied = true;
    if (out) *out = rep;
    return WUBU_OS_OK;
}

/* ------------------------------------------------------------------------- */
/* Continuation memory operations                                            */
/* ------------------------------------------------------------------------- */

int wubu_os_agent_continuation_append(WuBuOSAgent *a, const char *text, size_t len)
{
    if (!a || !a->ready) return WUBU_OS_EINVAL;
    if (!text || len == 0u) return WUBU_OS_EINVAL;
    if (len > a->continuation_cap - a->continuation_len) return WUBU_OS_EBOUND;

    int rc = agent_journal_write(a, (uint32_t)WUBU_OS_AGENT_MUT_APPEND, text, len);
    if (rc != WUBU_OS_OK) return rc;

    memcpy(a->continuation + a->continuation_len, text, len);
    a->continuation_len += len;
    a->stats.continuation_writes++;
    a->stats.continuation_bytes_written += (uint64_t)len;
    agent_digest_state(a, a->state_sha256);
    memcpy(a->stats.state_sha256, a->state_sha256, WUBU_OS_AGENT_SHA256_BYTES);
    return agent_write_continuation_file(a);
}

int wubu_os_agent_continuation_revise(WuBuOSAgent *a, const char *text, size_t len)
{
    if (!a || !a->ready) return WUBU_OS_EINVAL;
    if (len > 0u && !text) return WUBU_OS_EINVAL;
    if (len > a->continuation_cap) return WUBU_OS_EBOUND;

    int rc = agent_journal_write(a, (uint32_t)WUBU_OS_AGENT_MUT_REVISE, text, len);
    if (rc != WUBU_OS_OK) return rc;

    if (len > 0u) memcpy(a->continuation, text, len);
    a->continuation_len = len;
    a->stats.continuation_writes++;
    a->stats.continuation_bytes_written += (uint64_t)len;
    agent_digest_state(a, a->state_sha256);
    memcpy(a->stats.state_sha256, a->state_sha256, WUBU_OS_AGENT_SHA256_BYTES);
    return agent_write_continuation_file(a);
}

int wubu_os_agent_continuation_search(const WuBuOSAgent *a, const char *needle,
                                      size_t *out_offset)
{
    if (!a || !a->ready || !needle || !out_offset) return WUBU_OS_EINVAL;
    size_t nlen = strlen(needle);
    if (nlen == 0u || nlen > a->continuation_len) return WUBU_OS_AGENT_ENOTFOUND;
    for (size_t i = 0u; i + nlen <= a->continuation_len; i++) {
        if (memcmp(a->continuation + i, needle, nlen) == 0) {
            *out_offset = i;
            return WUBU_OS_OK;
        }
    }
    return WUBU_OS_AGENT_ENOTFOUND;
}

int wubu_os_agent_continuation_read(const WuBuOSAgent *a, char *out, size_t cap,
                                    size_t *out_len)
{
    if (!a || !a->ready) return WUBU_OS_EINVAL;
    if (!out && cap > 0u) return WUBU_OS_EINVAL;
    size_t n = (a->continuation_len < cap) ? a->continuation_len : cap;
    if (n > 0u) memcpy(out, a->continuation, n);
    if (out_len) *out_len = n;
    return (n == a->continuation_len) ? WUBU_OS_OK : WUBU_OS_EBOUND;
}

/* ------------------------------------------------------------------------- */
/* KV memory (delegates to wubu_os_kv_store / wubu_os_kv_fetch)              */
/* ------------------------------------------------------------------------- */

int wubu_os_agent_kv_store(WuBuOSAgent *a, uint64_t salt, uint64_t *out_pos)
{
    if (!a || !a->ready) return WUBU_OS_EINVAL;
    uint64_t budget_tokens = (uint64_t)a->cfg.kv_budget_pages *
                             (uint64_t)a->cfg.os.kv_page_tokens;
    if (a->stats.kv_stores >= budget_tokens) return WUBU_OS_EBUDGET;
    uint64_t pos = 0u;
    int rc = wubu_os_kv_store(&a->os, 0u, salt, &pos);
    if (rc != WUBU_OS_OK) return rc;
    a->stats.kv_stores++;
    if (out_pos) *out_pos = pos;
    return WUBU_OS_OK;
}

int wubu_os_agent_kv_fetch(WuBuOSAgent *a, uint32_t page_idx, uint64_t *out_sum)
{
    if (!a || !a->ready) return WUBU_OS_EINVAL;
    uint64_t sum = 0u;
    int rc = wubu_os_kv_fetch(&a->os, 0u, page_idx, &sum);
    if (rc != WUBU_OS_OK) return rc;
    a->stats.kv_fetches++;
    if (out_sum) *out_sum = sum;
    return WUBU_OS_OK;
}

double wubu_os_agent_max_bn2(const WuBuOSAgent *a)
{
    if (!a || !a->ready) return 0.0;
    const WuBuKVFSPager *p = &a->os.pager;
    if (!p->opened || p->cfg.d_model == 0u || p->cfg.page_tokens == 0u) return 0.0;
    uint32_t max_pages = p->cfg.max_ctx / p->cfg.page_tokens + 1u;
    double mx = 0.0;
    for (uint32_t layer = 0u; layer < p->cfg.n_layers; layer++) {
        for (uint32_t page = 0u; page < max_pages; page++) {
            WuBuKVFSPagerPageInfo info;
            memset(&info, 0, sizeof(info));
            if (wubu_kvfs_pager_page_info(p, layer, page, &info) != 0) break;
            double v = (double)info.landmark_norm2;
            if (isfinite(v) && v > mx) mx = v;
        }
    }
    return mx;
}

int wubu_os_agent_eval_needle(WuBuOSAgent *a, uint32_t haystack_tokens,
                              WuBuOSAgentNeedleReport *out)
{
    if (!a || !a->ready || !out) return WUBU_OS_EINVAL;
    if (haystack_tokens == 0u || haystack_tokens > WUBU_KVFS_PAGER_MAX_CTX) {
        return WUBU_OS_EINVAL;
    }
    memset(out, 0, sizeof(*out));

    WuBuKVFSPagerConfig pcfg = a->os.pager.cfg;
    int pn = snprintf(pcfg.dir_path, sizeof(pcfg.dir_path), "%s/needle",
                      a->workspace_dir);
    if (pn <= 0 || (size_t)pn >= sizeof(pcfg.dir_path)) return WUBU_OS_EINVAL;
    if (!a->cfg.os.kv_journal) pcfg.journal_enabled = false;

    uint32_t n_needles = a->cfg.needle_count;
    uint32_t page_tokens = pcfg.page_tokens;
    if (page_tokens > haystack_tokens) page_tokens = haystack_tokens;

    WuBuKVFSPagerNeedleConfig ncfg;
    memset(&ncfg, 0, sizeof(ncfg));
    ncfg.haystack_tokens = haystack_tokens;
    ncfg.needle_pos = 0u;
    ncfg.needle_tokens = page_tokens;
    ncfg.n_queries = n_needles;
    ncfg.n_needles = n_needles;
    ncfg.seed = a->cfg.seed;
    ncfg.noise_amplitude = 0.05;
    ncfg.needle_amplitude = 1.0;

    WuBuKVFSPagerNeedleReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_kvfs_pager_bench_needle(&pcfg, &ncfg, &rep);
    if (rc != 0) return WUBU_OS_EIO;

    out->haystack_tokens = rep.haystack_tokens;
    out->n_needles = rep.n_needles;
    out->top1_hits = rep.needle_top1_hits;
    out->topk_hits = rep.needle_topk_hits;
    out->pages = rep.pages;
    double denom = (double)(rep.n_needles ? rep.n_needles : 1u);
    double recall = (double)rep.needle_top1_hits / denom;
    if (!isfinite(recall)) recall = 0.0;
    if (recall > 1.0) recall = 1.0;
    out->recall = recall;
    out->payload_verified = rep.needle_payload_verified;
    out->crc_valid = (rep.needles_payload_verified == rep.n_needles) &&
                     rep.needle_payload_verified;
    return WUBU_OS_OK;
}

/* ------------------------------------------------------------------------- */
/* Multi-turn tool execution                                                 */
/* ------------------------------------------------------------------------- */

int wubu_os_agent_turn(WuBuOSAgent *a, const char *expr,
                       WuBuOSAgentTurnResult *out)
{
    if (!a || !a->ready) return WUBU_OS_EINVAL;
    if (!expr) return WUBU_OS_EINVAL;
    if (a->turn >= a->cfg.max_turns) return WUBU_OS_EBOUND;

    WuBuOSAgentTurnResult res;
    memset(&res, 0, sizeof(res));
    res.turn = a->turn + 1u;
    res.schema_valid = true;

    size_t len = strlen(expr);
    bool envelope_ok = (len > 0u && len <= a->cfg.os.tool_max_expr_len);
    if (!envelope_ok) {
        a->stats.schema_failures++;
        res.schema_valid = false;
    }

    WuBuOSStats before;
    memset(&before, 0, sizeof(before));
    wubu_os_stats(&a->os, &before);
    uint64_t t0_us = agent_monotonic_us();

    WuBuOSSyscall call;
    memset(&call, 0, sizeof(call));
    call.op = WUBU_OS_SYSCALL_TOOL_EXEC;
    call.arg_a = res.turn;
    call.arg_b = a->rejected;
    call.arg_u64 = a->turn;
    call.expr = expr;
    call.expr_len = len;

    int sub = wubu_os_submit(&a->os, &call);
    if (sub != WUBU_OS_OK) return sub;
    uint64_t dispatched = 0u;
    int rrc = wubu_os_run_pending(&a->os, &dispatched);
    if (rrc != WUBU_OS_OK) return rrc;

    WuBuOSStats after;
    memset(&after, 0, sizeof(after));
    wubu_os_stats(&a->os, &after);

    bool os_accepted = (after.tool_accepted > before.tool_accepted);
    bool os_rejected = (after.tool_rejected > before.tool_rejected);

    WuBuOSToolResult tr;
    memset(&tr, 0, sizeof(tr));
    int erc = wubu_os_tool_eval(&a->cfg.os, expr, len, &tr);
    res.tool_valid = (erc == WUBU_OS_OK && tr.valid);
    res.value = res.tool_valid ? (uint64_t)tr.value : 0u;
    if (!res.tool_valid) {
        snprintf(res.error, sizeof(res.error), "%s",
                 tr.error[0] ? tr.error : "rejected");
    }

    if (os_accepted != res.tool_valid || os_accepted == os_rejected ||
        dispatched != 1u) {
        a->stats.schema_failures++;
        res.schema_valid = false;
    }

    uint64_t t1_us = agent_monotonic_us();
    uint64_t latency_us = (t1_us >= t0_us) ? (t1_us - t0_us) : 0u;

    uint32_t next_accepted = a->accepted + (os_accepted ? 1u : 0u);
    uint32_t next_rejected = a->rejected + (os_rejected ? 1u : 0u);
    uint8_t payload[AGENT_TURN_TRACE_RECORD_BYTES];
    memset(payload, 0, sizeof(payload));
    agent_put_u64(payload, (uint64_t)res.turn);
    agent_put_u64(payload + 8u, (uint64_t)res.turn);
    agent_put_u32(payload + 16u,
                  res.tool_valid ? (uint32_t)WUBU_OS_PROV_ALLOW
                                 : (uint32_t)WUBU_OS_PROV_DENY);
    agent_put_u32(payload + 20u, 0u);
    agent_put_u64(payload + 24u, res.value);
    agent_put_u64(payload + 32u, latency_us);
    size_t tool_copy = len;
    if (tool_copy >= (size_t)WUBU_OS_RESUME_TOOL_MAX) {
        tool_copy = (size_t)WUBU_OS_RESUME_TOOL_MAX - 1u;
    }
    if (tool_copy > 0u) memcpy(payload + 40u, expr, tool_copy);
    size_t err_copy = strlen(res.error);
    if (err_copy >= (size_t)WUBU_OS_RESUME_DETAIL_MAX) {
        err_copy = (size_t)WUBU_OS_RESUME_DETAIL_MAX - 1u;
    }
    if (err_copy > 0u) {
        memcpy(payload + 40u + WUBU_OS_RESUME_TOOL_MAX, res.error, err_copy);
    }

    int jrc = agent_journal_write(a, (uint32_t)WUBU_OS_AGENT_MUT_TURN_TRACE,
                                  payload, sizeof(payload));
    if (jrc != WUBU_OS_OK) return jrc;

    if (a->cfg.audit_enabled) {
        WuBuOSAuditEvent ev;
        memset(&ev, 0, sizeof(ev));
        ev.tick = (uint64_t)res.turn;
        ev.kind = a->cfg.audit_kind;
        ev.verdict = os_accepted ? (uint32_t)WUBU_OS_AUDIT_VERDICT_ALLOW
                                 : (uint32_t)WUBU_OS_AUDIT_VERDICT_DENY;
        ev.target = a->cfg.audit_target;
        size_t audit_tool = len;
        if (audit_tool >= sizeof(ev.tool)) audit_tool = sizeof(ev.tool) - 1u;
        if (audit_tool > 0u) memcpy(ev.tool, expr, audit_tool);
        if (res.tool_valid) {
            snprintf(ev.detail, sizeof(ev.detail), "turn=%u value=%llu",
                     res.turn, (unsigned long long)res.value);
        } else {
            snprintf(ev.detail, sizeof(ev.detail), "turn=%u error=%s",
                     res.turn, res.error);
        }
        int arc = wubu_os_audit_append(&a->audit, &ev);
        if (arc != WUBU_OS_AUDIT_OK) return arc;
        a->stats.audit_appended++;
        a->stats.audit_records = a->audit.record_count;
        memcpy(a->stats.audit_head, a->audit.head_hash,
               WUBU_OS_AGENT_SHA256_BYTES);
        a->stats.audit_verified = true;
    }

    a->turn = res.turn;
    if (os_accepted) {
        a->accepted = next_accepted;
        a->last_value = res.value;
        a->stats.tool_accepted++;
    }
    if (os_rejected) {
        a->rejected = next_rejected;
        a->stats.tool_rejected++;
    }
    a->stats.tool_submitted++;
    a->stats.turns++;
    a->stats.last_value = a->last_value;
    res.accepted = a->accepted;
    res.rejected = a->rejected;

    agent_digest_state(a, a->state_sha256);
    memcpy(a->stats.state_sha256, a->state_sha256, WUBU_OS_AGENT_SHA256_BYTES);

    if (out) *out = res;
    return res.tool_valid ? WUBU_OS_OK : WUBU_OS_EUNSAFE;
}

/* ------------------------------------------------------------------------- */
/* Lifetime and context reset                                                */
/* ------------------------------------------------------------------------- */

static void agent_release(WuBuOSAgent *a)
{
    if (!a) return;
    if (a->journal_fd >= 0) {
        (void)close(a->journal_fd);
        a->journal_fd = -1;
    }
    if (a->audit_ready) {
        wubu_os_audit_destroy(&a->audit);
        a->audit_ready = false;
    }
    if (a->ready) {
        wubu_os_destroy(&a->os);
    }
    free(a->continuation);
    a->continuation = NULL;
    a->continuation_len = 0u;
    a->continuation_cap = 0u;
    a->ready = false;
}

int wubu_os_agent_init(WuBuOSAgent *a, const WuBuOSAgentCfg *cfg)
{
    if (!a || !cfg) return WUBU_OS_EINVAL;
    memset(a, 0, sizeof(*a));
    a->journal_fd = -1;

    int vrc = wubu_os_agent_validate_config(cfg);
    if (vrc != WUBU_OS_OK) return vrc;
    a->cfg = *cfg;

    snprintf(a->workspace_dir, sizeof(a->workspace_dir), "%s", cfg->workspace_root);
    snprintf(a->continuation_path, sizeof(a->continuation_path), "%s/%s",
             a->workspace_dir, cfg->continuation_name);
    snprintf(a->journal_path, sizeof(a->journal_path), "%s/%s.journal",
             a->workspace_dir, cfg->continuation_name);
    int kn = snprintf(a->kv_dir, sizeof(a->kv_dir), "%s/kv", a->workspace_dir);
    if (kn <= 0 || (size_t)kn >= sizeof(a->kv_dir)) return WUBU_OS_EINVAL;

    int mrc = agent_mkdir_p(a->workspace_dir);
    if (mrc != WUBU_OS_OK) return mrc;

    if (cfg->audit_enabled) {
        WuBuOSAuditConfig acfg;
        agent_audit_config(cfg, &acfg);
        int arc = wubu_os_audit_init(&a->audit, &acfg);
        if (arc != WUBU_OS_AUDIT_OK) {
            agent_release(a);
            return arc;
        }
        a->audit_ready = true;
        a->stats.audit_records = a->audit.record_count;
        memcpy(a->stats.audit_head, a->audit.head_hash,
               WUBU_OS_AGENT_SHA256_BYTES);
    }

    a->continuation_cap = (size_t)cfg->continuation_max_bytes;
    a->continuation = (char *)calloc(a->continuation_cap, 1u);
    if (!a->continuation) return WUBU_OS_ENOMEM;

    WuBuOSConfig ocfg = cfg->os;
    snprintf(ocfg.kv_dir, sizeof(ocfg.kv_dir), "%s", a->kv_dir);
    ocfg.max_norm2_ratio = cfg->interior_bound;
    if (wubu_os_init(&a->os, &ocfg) != WUBU_OS_OK) {
        free(a->continuation);
        a->continuation = NULL;
        return WUBU_OS_EIO;
    }

    if (cfg->journal_enabled) {
        a->journal_fd = open(a->journal_path, O_RDWR | O_CREAT | O_APPEND, 0644);
        if (a->journal_fd < 0) {
            agent_release(a);
            return WUBU_OS_EIO;
        }
    }

    a->ready = true;
    if (wubu_os_tool_audit(&a->os) != WUBU_OS_OK) {
        agent_release(a);
        return WUBU_OS_EIO;
    }
    {
        WuBuOSStats ost;
        memset(&ost, 0, sizeof(ost));
        wubu_os_stats(&a->os, &ost);
        a->stats.tool_audit_rejected = ost.tool_malformed_rejected;
    }

    if (cfg->journal_enabled) {
        struct stat st;
        bool has_records = (fstat(a->journal_fd, &st) == 0 && st.st_size > 0);
        if (!has_records && agent_file_exists(a->continuation_path)) {
            int lrc = agent_load_continuation_file(a);
            if (lrc != WUBU_OS_OK) {
                agent_release(a);
                return lrc;
            }
        }
    } else if (agent_file_exists(a->continuation_path)) {
        int lrc = agent_load_continuation_file(a);
        if (lrc != WUBU_OS_OK) {
            agent_release(a);
            return lrc;
        }
    }

    agent_digest_state(a, a->state_sha256);
    memcpy(a->stats.state_sha256, a->state_sha256, WUBU_OS_AGENT_SHA256_BYTES);
    return WUBU_OS_OK;
}

void wubu_os_agent_destroy(WuBuOSAgent *a)
{
    if (!a) return;
    agent_release(a);
}

int wubu_os_agent_context_reset(WuBuOSAgent *a)
{
    if (!a || !a->ready) return WUBU_OS_EINVAL;

    uint8_t before[WUBU_OS_AGENT_SHA256_BYTES];
    agent_digest_state(a, before);
    size_t before_len = a->continuation_len;

    WuBuOSAgentCfg cfg = a->cfg;
    WuBuOSAgentStats saved = a->stats;
    uint32_t resets = a->resets;

    if (wubu_kvfs_pager_flush(&a->os.pager) != 0) return WUBU_OS_EIO;
    wubu_os_agent_destroy(a);

    int rc = wubu_os_agent_init(a, &cfg);
    if (rc != WUBU_OS_OK) return rc;

    int rec_rc = wubu_os_agent_recover(a, NULL);
    if (rec_rc != WUBU_OS_OK) return rec_rc;

    uint64_t replayed = a->stats.journal_replayed;
    a->stats = saved;
    a->stats.journal_replayed += replayed;
    a->resets = resets;

    uint8_t after[WUBU_OS_AGENT_SHA256_BYTES];
    agent_digest_state(a, after);
    if (a->continuation_len != before_len ||
        memcmp(before, after, WUBU_OS_AGENT_SHA256_BYTES) != 0) {
        return WUBU_OS_ECRC;
    }

    int jrc = agent_journal_write(a, (uint32_t)WUBU_OS_AGENT_MUT_RESET, NULL, 0u);
    if (jrc != WUBU_OS_OK) return jrc;
    a->resets++;
    a->stats.context_resets++;
    return WUBU_OS_OK;
}

/* ------------------------------------------------------------------------- */
/* Introspection                                                             */
/* ------------------------------------------------------------------------- */

int wubu_os_agent_state_digest(const WuBuOSAgent *a,
                               uint8_t out[WUBU_OS_AGENT_SHA256_BYTES])
{
    if (!a || !a->ready || !out) return WUBU_OS_EINVAL;
    agent_digest_state(a, out);
    return WUBU_OS_OK;
}

void wubu_os_agent_stats(const WuBuOSAgent *a, WuBuOSAgentStats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!a) return;
    *out = a->stats;
    out->max_bn2 = wubu_os_agent_max_bn2(a);
    memcpy(out->state_sha256, a->state_sha256, WUBU_OS_AGENT_SHA256_BYTES);
}

/* ------------------------------------------------------------------------- */
/* Wizard-trace export                                                       */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint64_t step;
    uint64_t turn;
    uint32_t outcome;
    uint64_t value;
    uint64_t latency_us;
    char     tool[WUBU_OS_RESUME_TOOL_MAX];
    char     detail[WUBU_OS_RESUME_DETAIL_MAX];
} AgentTurnTraceEvent;

void wubu_os_agent_trace_default_config(WuBuOSAgentTraceConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->min_step = 0u;
    cfg->max_step = UINT64_MAX;
    cfg->max_records = 1024u;
}

int wubu_os_agent_trace_validate_config(const WuBuOSAgentTraceConfig *cfg)
{
    if (!cfg) return WUBU_OS_EINVAL;
    if (!cfg->owner || cfg->owner[0] == '\0') return WUBU_OS_EINVAL;
    if (!cfg->task_id || cfg->task_id[0] == '\0') return WUBU_OS_EINVAL;
    if (strlen(cfg->owner) >= WUBU_OS_RESUME_OWNER_MAX) return WUBU_OS_EINVAL;
    if (strlen(cfg->task_id) >= WUBU_OS_RESUME_TASK_MAX) return WUBU_OS_EINVAL;
    if (cfg->min_step > cfg->max_step) return WUBU_OS_EBOUND;
    if (cfg->max_records == 0u) return WUBU_OS_EINVAL;
    return WUBU_OS_OK;
}

static int agent_collect_turn_traces(const WuBuOSAgent *a,
                                     const WuBuOSAgentTraceConfig *cfg,
                                     AgentTurnTraceEvent **out_events,
                                     size_t *out_count)
{
    if (!a || !a->ready || !cfg || !out_events || !out_count) {
        return WUBU_OS_EINVAL;
    }
    *out_events = NULL;
    *out_count = 0u;
    if (!a->cfg.journal_enabled) return WUBU_OS_EINVAL;

    int fd = open(a->journal_path, O_RDONLY);
    if (fd < 0) {
        if (errno == ENOENT) return WUBU_OS_OK;
        return WUBU_OS_EIO;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0) {
        (void)close(fd);
        return WUBU_OS_EIO;
    }
    uint64_t file_size = (uint64_t)st.st_size;
    uint64_t off = 0u;
    size_t count = 0u;
    size_t cap = 0u;
    AgentTurnTraceEvent *events = NULL;
    int rc = WUBU_OS_OK;

    while (off + (uint64_t)AGENT_REC_HDR_BYTES <= file_size) {
        uint8_t hdr[AGENT_REC_HDR_BYTES];
        if (agent_read_at(fd, hdr, sizeof(hdr), (off_t)off) != 0) {
            rc = WUBU_OS_AGENT_ECORRUPT;
            break;
        }
        if (memcmp(hdr, agent_rec_magic, 4u) != 0) {
            rc = WUBU_OS_AGENT_ECORRUPT;
            break;
        }
        uint32_t kind = (uint32_t)hdr[4];
        uint32_t payload_len = agent_get_u32(hdr + 6u);
        uint32_t payload_crc = agent_get_u32(hdr + 10u);
        if (payload_len > AGENT_REC_MAX_PAYLOAD) {
            rc = WUBU_OS_AGENT_ECORRUPT;
            break;
        }
        uint64_t rec_total = (uint64_t)AGENT_REC_HDR_BYTES +
                             (uint64_t)payload_len + (uint64_t)AGENT_REC_TRL_BYTES;
        if (off + rec_total > file_size) break; /* torn tail stops export */

        uint8_t *pl = (uint8_t *)calloc(payload_len > 0u ? payload_len : 1u, 1u);
        if (!pl) { rc = WUBU_OS_ENOMEM; break; }
        uint8_t trl[AGENT_REC_TRL_BYTES];
        if (agent_read_at(fd, pl, payload_len,
                          (off_t)(off + AGENT_REC_HDR_BYTES)) != 0 ||
            agent_read_at(fd, trl, sizeof(trl),
                          (off_t)(off + AGENT_REC_HDR_BYTES + payload_len)) != 0) {
            free(pl);
            rc = WUBU_OS_AGENT_ECORRUPT;
            break;
        }
        if (memcmp(trl, agent_commit_magic, 4u) != 0) {
            free(pl);
            break; /* uncommitted trailing record */
        }
        uint32_t rec_crc = agent_get_u32(trl + 4u);
        uint8_t *hb = (uint8_t *)malloc((size_t)AGENT_REC_HDR_BYTES + payload_len);
        if (!hb) { free(pl); rc = WUBU_OS_ENOMEM; break; }
        memcpy(hb, hdr, AGENT_REC_HDR_BYTES);
        if (payload_len > 0u) memcpy(hb + AGENT_REC_HDR_BYTES, pl, payload_len);
        uint32_t calc = wubu_kvfs_pager_crc32c(
            hb, (size_t)AGENT_REC_HDR_BYTES + payload_len);
        free(hb);
        if (calc != rec_crc ||
            wubu_kvfs_pager_crc32c(pl, payload_len) != payload_crc) {
            free(pl);
            rc = WUBU_OS_AGENT_ECORRUPT;
            break;
        }
        if (kind == (uint32_t)WUBU_OS_AGENT_MUT_TURN_TRACE) {
            if (payload_len != AGENT_TURN_TRACE_RECORD_BYTES) {
                free(pl);
                rc = WUBU_OS_AGENT_ECORRUPT;
                break;
            }
            if ((uint64_t)count >= cfg->max_records) {
                free(pl);
                rc = WUBU_OS_EBOUND;
                break;
            }
            if (count == cap) {
                size_t ncap = cap ? cap * 2u : 8u;
                AgentTurnTraceEvent *tmp =
                    (AgentTurnTraceEvent *)realloc(events, ncap * sizeof(*tmp));
                if (!tmp) { free(pl); rc = WUBU_OS_ENOMEM; break; }
                events = tmp;
                cap = ncap;
            }
            AgentTurnTraceEvent *ev = &events[count];
            memset(ev, 0, sizeof(*ev));
            ev->step = agent_get_u64(pl);
            ev->turn = agent_get_u64(pl + 8u);
            ev->outcome = agent_get_u32(pl + 16u);
            ev->value = agent_get_u64(pl + 24u);
            ev->latency_us = agent_get_u64(pl + 32u);
            memcpy(ev->tool, pl + 40u, WUBU_OS_RESUME_TOOL_MAX);
            memcpy(ev->detail, pl + 40u + WUBU_OS_RESUME_TOOL_MAX,
                   WUBU_OS_RESUME_DETAIL_MAX);
            ev->tool[WUBU_OS_RESUME_TOOL_MAX - 1u] = '\0';
            ev->detail[WUBU_OS_RESUME_DETAIL_MAX - 1u] = '\0';
            if (ev->outcome != WUBU_OS_PROV_ALLOW &&
                ev->outcome != WUBU_OS_PROV_DENY) {
                free(pl);
                rc = WUBU_OS_AGENT_ECORRUPT;
                break;
            }
            count++;
        }
        free(pl);
        off += rec_total;
    }

    (void)close(fd);
    if (rc != WUBU_OS_OK) {
        free(events);
        return rc;
    }
    *out_events = events;
    *out_count = count;
    return WUBU_OS_OK;
}

static int agent_open_trace_log(const WuBuOSAgent *a,
                                const WuBuOSAgentTraceConfig *cfg,
                                WuBuOSResumeLog *log,
                                WuBuOSAgentTraceStats *stats)
{
    int vrc = wubu_os_agent_trace_validate_config(cfg);
    if (vrc != WUBU_OS_OK) return vrc;
    if (!a || !a->ready) return WUBU_OS_EINVAL;

    AgentTurnTraceEvent *events = NULL;
    size_t count = 0u;
    int rc = agent_collect_turn_traces(a, cfg, &events, &count);
    if (rc != WUBU_OS_OK) return rc;
    if (count == 0u) {
        free(events);
        return WUBU_OS_AGENT_ENOTFOUND;
    }

    WuBuOSResumeConfig rcfg;
    memset(&rcfg, 0, sizeof(rcfg));
    rcfg.owner = cfg->owner;
    rcfg.task_id = cfg->task_id;
    rcfg.min_step = cfg->min_step;
    rcfg.max_step = cfg->max_step;
    rcfg.max_records = cfg->max_records;
    rcfg.require_sealed = false;
    rcfg.sync_on_write = a->cfg.sync_on_write;

    memset(log, 0, sizeof(*log));
    rc = wubu_os_resume_init(log, &rcfg);
    if (rc != WUBU_OS_OK) {
        free(events);
        return rc;
    }

    WuBuOSAgentTraceStats local;
    memset(&local, 0, sizeof(local));
    for (size_t i = 0u; i < count; i++) {
        WuBuOSProvenanceRecord rec;
        memset(&rec, 0, sizeof(rec));
        rec.step = events[i].step;
        rec.kind = WUBU_OS_PROV_TOOL_STEP;
        rec.outcome = events[i].outcome;
        rec.value = events[i].value;
        rec.latency_us = events[i].latency_us;
        memcpy(rec.tool, events[i].tool, WUBU_OS_RESUME_TOOL_MAX);
        memcpy(rec.detail, events[i].detail, WUBU_OS_RESUME_DETAIL_MAX);
        rc = wubu_os_resume_append(log, &rec);
        if (rc != WUBU_OS_OK) break;
        local.records++;
        if (rec.outcome == WUBU_OS_PROV_ALLOW) local.allow_count++;
        else if (rec.outcome == WUBU_OS_PROV_DENY) local.deny_count++;
        local.last_step = rec.step;
    }
    free(events);
    if (rc != WUBU_OS_OK) {
        wubu_os_resume_destroy(log);
        return rc;
    }
    memcpy(local.chain_head, log->head_hash, WUBU_OS_AGENT_SHA256_BYTES);
    if (stats) *stats = local;
    return WUBU_OS_OK;
}

int wubu_os_agent_export_wizard_trace_buffer(
        const WuBuOSAgent *agent,
        const WuBuOSAgentTraceConfig *cfg,
        char **out_jsonl,
        size_t *out_len,
        WuBuOSAgentTraceStats *stats)
{
    if (!out_jsonl || !out_len) return WUBU_OS_EINVAL;
    *out_jsonl = NULL;
    *out_len = 0u;
    WuBuOSResumeLog log;
    int rc = agent_open_trace_log(agent, cfg, &log, stats);
    if (rc != WUBU_OS_OK) return rc;
    rc = wubu_os_resume_export_buffer(&log, out_jsonl, out_len);
    wubu_os_resume_destroy(&log);
    return rc;
}

int wubu_os_agent_export_wizard_trace(const WuBuOSAgent *agent,
                                      const WuBuOSAgentTraceConfig *cfg,
                                      const char *path,
                                      WuBuOSAgentTraceStats *stats)
{
    if (!path || path[0] == '\0') return WUBU_OS_EINVAL;
    struct stat pst;
    if (stat(path, &pst) == 0 && S_ISDIR(pst.st_mode)) return WUBU_OS_EINVAL;
    WuBuOSResumeLog log;
    int rc = agent_open_trace_log(agent, cfg, &log, stats);
    if (rc != WUBU_OS_OK) return rc;
    rc = wubu_os_resume_export_jsonl(&log, path);
    wubu_os_resume_destroy(&log);
    return rc;
}
