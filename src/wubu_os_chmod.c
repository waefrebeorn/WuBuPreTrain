/*
 * wubu_os_chmod.c -- Permission-change policy for WuBuOS chmod/fchmod
 *                    mediation.
 *
 * See include/wubu_os_chmod.h and docs/WUBUOS_CHMOD.md.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "wubu_os_chmod.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

/* ==========================================================================
 * Small deterministic helpers
 * ========================================================================== */

static uint64_t chmod_fnv64(const void *data, size_t len)
{
    static const uint64_t offset_basis = 1469598103934665603ULL;
    static const uint64_t prime = 1099511628211ULL;
    const uint8_t *p = (const uint8_t *)data;
    uint64_t hash = offset_basis;
    for (size_t i = 0u; i < len; i++) {
        hash ^= (uint64_t)p[i];
        hash *= prime;
    }
    return hash;
}

static uint64_t chmod_chain_record(uint64_t hash,
                                   const WuBuOSChmodDecision *d)
{
    uint64_t fields[10];
    fields[0] = d->seq;
    fields[1] = ((uint64_t)d->op << 32) | (uint64_t)d->verdict;
    fields[2] = ((uint64_t)d->reason << 32) | (uint64_t)(uint32_t)d->root_index;
    fields[3] = ((uint64_t)d->current_mode << 32) | (uint64_t)d->requested_mode;
    fields[4] = ((uint64_t)d->ceiling_mode << 32) | (uint64_t)d->forbidden_bits;
    fields[5] = d->path_digest;
    fields[6] = d->chain_digest;
    fields[7] = 0x43484D4F44545241ULL; /* "CHMODTRA" */
    fields[8] = 0u;
    fields[9] = 0u;
    return chmod_fnv64(fields, sizeof(fields)) ^ hash;
}

static int write_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0u) {
        ssize_t n = write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return WUBU_OS_CHMOD_EJOURNAL;
        }
        if (n == 0) return WUBU_OS_CHMOD_EJOURNAL;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return WUBU_OS_CHMOD_OK;
}

/* ==========================================================================
 * Configuration and lifecycle
 * ========================================================================== */

void wubu_os_chmod_default_cfg(WuBuOSChmodCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->ceiling_mode = WUBU_OS_CHMOD_PERM_MASK;
    cfg->forbidden_bits = WUBU_OS_CHMOD_BIT_SETUID |
                          WUBU_OS_CHMOD_BIT_SETGID |
                          WUBU_OS_CHMOD_BIT_WORLD_WRITE;
    cfg->root_count = 0u;
    cfg->trace_capacity = 4096u;
    cfg->journal_enabled = false;
    cfg->sync_on_write = false;
    cfg->journal_path[0] = '\0';
}

int wubu_os_chmod_validate_cfg(const WuBuOSChmodCfg *cfg)
{
    if (!cfg) return WUBU_OS_CHMOD_EINVAL;
    if ((cfg->ceiling_mode & ~WUBU_OS_CHMOD_PERM_MASK) != 0u) {
        return WUBU_OS_CHMOD_EINVAL;
    }
    if ((cfg->forbidden_bits & ~WUBU_OS_CHMOD_PERM_MASK) != 0u) {
        return WUBU_OS_CHMOD_EINVAL;
    }
    if (cfg->root_count > WUBU_OS_CHMOD_MAX_ROOTS) {
        return WUBU_OS_CHMOD_EBOUND;
    }
    if (cfg->trace_capacity < 1u) return WUBU_OS_CHMOD_EBOUND;
    for (uint32_t i = 0u; i < cfg->root_count; i++) {
        if (cfg->roots[i][0] == '\0') return WUBU_OS_CHMOD_EINVAL;
        if (!memchr(cfg->roots[i], '\0', WUBU_OS_CHMOD_PATH_MAX)) {
            return WUBU_OS_CHMOD_EINVAL;
        }
    }
    if (!memchr(cfg->journal_path, '\0', WUBU_OS_CHMOD_PATH_MAX)) {
        return WUBU_OS_CHMOD_EINVAL;
    }
    if (cfg->journal_enabled && cfg->journal_path[0] == '\0') {
        return WUBU_OS_CHMOD_EINVAL;
    }
    return WUBU_OS_CHMOD_OK;
}

static bool chmod_within_root(const char *root, const char *candidate)
{
    if (!root || !candidate || candidate[0] != '/') return false;
    if (strcmp(root, "/") == 0) return true;
    size_t rlen = strlen(root);
    if (strncmp(candidate, root, rlen) != 0) return false;
    return candidate[rlen] == '\0' || candidate[rlen] == '/';
}

static int32_t chmod_match_root(const WuBuOSChmodEngine *engine,
                                const char *resolved)
{
    for (uint32_t i = 0u; i < engine->root_count; i++) {
        if (chmod_within_root(engine->root_real[i], resolved)) {
            return (int32_t)i;
        }
    }
    return -1;
}

int wubu_os_chmod_init(WuBuOSChmodEngine *engine, const WuBuOSChmodCfg *cfg)
{
    if (!engine || !cfg) return WUBU_OS_CHMOD_EINVAL;
    memset(engine, 0, sizeof(*engine));
    engine->journal_fd = -1;

    int rc = wubu_os_chmod_validate_cfg(cfg);
    if (rc != WUBU_OS_CHMOD_OK) return rc;

    for (uint32_t i = 0u; i < cfg->root_count; i++) {
        char *real = realpath(cfg->roots[i], NULL);
        if (!real) {
            wubu_os_chmod_destroy(engine);
            return WUBU_OS_CHMOD_EINVAL;
        }
        struct stat st;
        if (stat(real, &st) != 0 || !S_ISDIR(st.st_mode)) {
            free(real);
            wubu_os_chmod_destroy(engine);
            return WUBU_OS_CHMOD_EINVAL;
        }
        size_t len = strlen(real);
        if (len >= WUBU_OS_CHMOD_PATH_MAX) {
            free(real);
            wubu_os_chmod_destroy(engine);
            return WUBU_OS_CHMOD_EBOUND;
        }
        memcpy(engine->root_real[i], real, len + 1u);
        free(real);
        engine->root_count++;
    }

    engine->cfg = *cfg;
    engine->trace_cap = cfg->trace_capacity;
    engine->trace = (WuBuOSChmodDecision *)calloc(engine->trace_cap,
                                                  sizeof(*engine->trace));
    if (!engine->trace) {
        wubu_os_chmod_destroy(engine);
        return WUBU_OS_CHMOD_EBOUND;
    }

    if (cfg->journal_enabled) {
        engine->journal_fd = open(cfg->journal_path,
                                  O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (engine->journal_fd < 0) {
            wubu_os_chmod_destroy(engine);
            return WUBU_OS_CHMOD_EJOURNAL;
        }
    }

    engine->chain_digest = 1469598103934665603ULL;
    engine->stats.chain_digest = engine->chain_digest;
    engine->ready = true;
    return WUBU_OS_CHMOD_OK;
}

void wubu_os_chmod_destroy(WuBuOSChmodEngine *engine)
{
    if (!engine) return;
    if (engine->journal_fd >= 0) {
        (void)close(engine->journal_fd);
        engine->journal_fd = -1;
    }
    free(engine->trace);
    memset(engine, 0, sizeof(*engine));
    engine->journal_fd = -1;
}

/* ==========================================================================
 * Target resolution (fail closed)
 * ========================================================================== */

static int chmod_resolve_target(const WuBuOSChmodEngine *engine,
                                const WuBuOSChmodRequest *req,
                                char *resolved, size_t cap,
                                int32_t *root_idx,
                                uint32_t *current_mode_out)
{
    if (!engine || !req || !resolved || cap == 0u) return WUBU_OS_CHMOD_EINVAL;
    *root_idx = -1;
    *current_mode_out = 0u;

    if (req->op == WUBU_OS_CHMOD_OP_PATH) {
        if (!req->path || req->path[0] == '\0') return WUBU_OS_CHMOD_EINVAL;
        char *real = realpath(req->path, NULL);
        if (!real) return WUBU_OS_CHMOD_ERESOLVE;
        struct stat st;
        if (stat(real, &st) != 0) {
            free(real);
            return WUBU_OS_CHMOD_ERESOLVE;
        }
        size_t len = strlen(real);
        if (len >= cap) {
            free(real);
            return WUBU_OS_CHMOD_EBOUND;
        }
        memcpy(resolved, real, len + 1u);
        free(real);
        *current_mode_out = (uint32_t)st.st_mode & WUBU_OS_CHMOD_PERM_MASK;
    } else if (req->op == WUBU_OS_CHMOD_OP_FD) {
        if (req->fd < 0) return WUBU_OS_CHMOD_EINVAL;
        struct stat fst;
        if (fstat(req->fd, &fst) != 0) return WUBU_OS_CHMOD_ERESOLVE;

        char *real = NULL;
        if (req->path && req->path[0] != '\0') {
            real = realpath(req->path, NULL);
            if (!real) return WUBU_OS_CHMOD_ERESOLVE;
            struct stat pst;
            if (stat(real, &pst) != 0 ||
                pst.st_dev != fst.st_dev || pst.st_ino != fst.st_ino) {
                free(real);
                return WUBU_OS_CHMOD_ERESOLVE;
            }
        } else {
            char link_path[64];
            char buf[WUBU_OS_CHMOD_PATH_MAX + 64u];
            int n = snprintf(link_path, sizeof(link_path), "/proc/self/fd/%d",
                             req->fd);
            if (n < 0 || (size_t)n >= sizeof(link_path)) {
                return WUBU_OS_CHMOD_ERESOLVE;
            }
            ssize_t got = readlink(link_path, buf, sizeof(buf) - 1u);
            if (got <= 0) return WUBU_OS_CHMOD_ERESOLVE;
            buf[got] = '\0';
            real = realpath(buf, NULL);
            if (!real) return WUBU_OS_CHMOD_ERESOLVE;
        }
        size_t len = strlen(real);
        if (len >= cap) {
            free(real);
            return WUBU_OS_CHMOD_EBOUND;
        }
        memcpy(resolved, real, len + 1u);
        free(real);
        *current_mode_out = (uint32_t)fst.st_mode & WUBU_OS_CHMOD_PERM_MASK;
    } else {
        return WUBU_OS_CHMOD_EINVAL;
    }

    *root_idx = chmod_match_root(engine, resolved);
    return WUBU_OS_CHMOD_OK;
}

/* ==========================================================================
 * Decision trace / journal
 * ========================================================================== */

static void trace_push(WuBuOSChmodEngine *engine,
                       const WuBuOSChmodDecision *decision)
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
            engine->stats.journal_dropped++;
        }
    }
    engine->stats.journal_records++;
}

static int journal_write_decision(WuBuOSChmodEngine *engine,
                                  const WuBuOSChmodDecision *d)
{
    if (!engine->cfg.journal_enabled || engine->journal_fd < 0) {
        return WUBU_OS_CHMOD_OK;
    }
    const char *verdict = d->verdict == WUBU_OS_CHMOD_VERDICT_ALLOW
                          ? "allow" : "deny";
    char line[512];
    int n = snprintf(line, sizeof(line),
                     "{\"seq\":%llu,\"op\":\"%s\",\"verdict\":\"%s\","
                     "\"reason\":\"%s\",\"root\":%d,\"current\":%u,"
                     "\"requested\":%u,\"ceiling\":%u,\"forbidden\":%u,"
                     "\"path_digest\":\"%016llx\",\"chain\":\"%016llx\"}\n",
                     (unsigned long long)d->seq,
                     wubu_os_chmod_op_name(d->op), verdict,
                     wubu_os_chmod_reason_name(d->reason),
                     (int)d->root_index, d->current_mode, d->requested_mode,
                     d->ceiling_mode, d->forbidden_bits,
                     (unsigned long long)d->path_digest,
                     (unsigned long long)d->chain_digest);
    if (n < 0 || (size_t)n >= sizeof(line)) {
        return WUBU_OS_CHMOD_EJOURNAL;
    }
    int rc = write_all(engine->journal_fd, line, (size_t)n);
    if (rc == WUBU_OS_CHMOD_OK && engine->cfg.sync_on_write) {
        if (fsync(engine->journal_fd) != 0) rc = WUBU_OS_CHMOD_EJOURNAL;
    }
    return rc;
}

static int chmod_finish(WuBuOSChmodEngine *engine, WuBuOSChmodDecision *d,
                        WuBuOSChmodDecision *out)
{
    engine->chain_digest = chmod_chain_record(engine->chain_digest, d);
    d->chain_digest = engine->chain_digest;
    engine->stats.chain_digest = engine->chain_digest;

    int jrc = journal_write_decision(engine, d);
    if (jrc != WUBU_OS_CHMOD_OK) {
        engine->stats.journal_write_failures++;
        d->verdict = WUBU_OS_CHMOD_VERDICT_DENY;
        d->reason = WUBU_OS_CHMOD_REASON_JOURNAL;
    }

    if (d->verdict == WUBU_OS_CHMOD_VERDICT_ALLOW) engine->stats.allowed++;
    else engine->stats.denied++;

    trace_push(engine, d);
    engine->seq++;
    if (out) *out = *d;
    if (jrc != WUBU_OS_CHMOD_OK) return WUBU_OS_CHMOD_EJOURNAL;
    return d->verdict == WUBU_OS_CHMOD_VERDICT_ALLOW
           ? WUBU_OS_CHMOD_OK : WUBU_OS_CHMOD_EDENIED;
}

/* ==========================================================================
 * Policy evaluation and mediation
 * ========================================================================== */

int wubu_os_chmod_evaluate(WuBuOSChmodEngine *engine,
                           const WuBuOSChmodRequest *req,
                           WuBuOSChmodDecision *out)
{
    if (!engine || !engine->ready || !req) return WUBU_OS_CHMOD_EINVAL;

    WuBuOSChmodDecision d;
    memset(&d, 0, sizeof(d));
    d.seq = engine->seq;
    d.op = (uint8_t)req->op;
    d.verdict = WUBU_OS_CHMOD_VERDICT_DENY;
    d.reason = WUBU_OS_CHMOD_REASON_INVALID;
    d.root_index = -1;
    d.requested_mode = req->requested_mode;
    d.ceiling_mode = engine->cfg.ceiling_mode;
    d.forbidden_bits = engine->cfg.forbidden_bits;
    engine->stats.checks++;

    if ((uint32_t)req->op > (uint32_t)WUBU_OS_CHMOD_OP_FD ||
        (req->requested_mode & ~WUBU_OS_CHMOD_PERM_MASK) != 0u) {
        engine->stats.invalid_denied++;
        return chmod_finish(engine, &d, out);
    }
    if (req->op == WUBU_OS_CHMOD_OP_PATH &&
        (!req->path || req->path[0] == '\0')) {
        engine->stats.invalid_denied++;
        return chmod_finish(engine, &d, out);
    }
    if (req->op == WUBU_OS_CHMOD_OP_FD && req->fd < 0) {
        engine->stats.invalid_denied++;
        return chmod_finish(engine, &d, out);
    }

    char resolved[WUBU_OS_CHMOD_PATH_MAX];
    resolved[0] = '\0';
    uint32_t current_mode = 0u;
    int32_t root_idx = -1;
    int rc = chmod_resolve_target(engine, req, resolved, sizeof(resolved),
                                  &root_idx, &current_mode);
    if (rc != WUBU_OS_CHMOD_OK) {
        d.reason = (rc == WUBU_OS_CHMOD_ERESOLVE)
                   ? WUBU_OS_CHMOD_REASON_UNRESOLVABLE
                   : WUBU_OS_CHMOD_REASON_INVALID;
        if (d.reason == WUBU_OS_CHMOD_REASON_UNRESOLVABLE) {
            engine->stats.unresolvable_denied++;
        } else {
            engine->stats.invalid_denied++;
        }
        return chmod_finish(engine, &d, out);
    }

    d.current_mode = current_mode;
    d.path_digest = chmod_fnv64(resolved, strlen(resolved));

    if (root_idx < 0) {
        d.reason = WUBU_OS_CHMOD_REASON_OUTSIDE_VIEW;
        engine->stats.outside_view_denied++;
        return chmod_finish(engine, &d, out);
    }
    d.root_index = root_idx;

    if ((d.requested_mode & d.forbidden_bits) != 0u) {
        d.reason = WUBU_OS_CHMOD_REASON_FORBIDDEN_BIT;
        engine->stats.forbidden_bit_denied++;
        return chmod_finish(engine, &d, out);
    }
    if ((d.requested_mode & ~d.ceiling_mode) != 0u) {
        d.reason = WUBU_OS_CHMOD_REASON_CEILING;
        engine->stats.ceiling_denied++;
        return chmod_finish(engine, &d, out);
    }
    if ((d.requested_mode & ~current_mode) != 0u) {
        d.reason = WUBU_OS_CHMOD_REASON_WIDENING;
        engine->stats.widening_denied++;
        return chmod_finish(engine, &d, out);
    }

    d.verdict = WUBU_OS_CHMOD_VERDICT_ALLOW;
    d.reason = WUBU_OS_CHMOD_REASON_ALLOWED;
    return chmod_finish(engine, &d, out);
}

int wubu_os_chmod_mediate(WuBuOSChmodEngine *engine,
                          const WuBuOSChmodRequest *req,
                          WuBuOSChmodDecision *out)
{
    if (!engine || !engine->ready || !req) return WUBU_OS_CHMOD_EINVAL;

    WuBuOSChmodDecision d;
    int rc = wubu_os_chmod_evaluate(engine, req, &d);
    if (out) *out = d;
    if (rc != WUBU_OS_CHMOD_OK) return rc;
    if (d.verdict != WUBU_OS_CHMOD_VERDICT_ALLOW) return WUBU_OS_CHMOD_EDENIED;

    mode_t mode = (mode_t)(d.requested_mode & WUBU_OS_CHMOD_PERM_MASK);
    int apply_rc = -1;
    if (req->op == WUBU_OS_CHMOD_OP_FD) {
        apply_rc = fchmod(req->fd, mode);
    } else {
        char resolved[WUBU_OS_CHMOD_PATH_MAX];
        int32_t root_idx = -1;
        uint32_t cur = 0u;
        int rrc = chmod_resolve_target(engine, req, resolved, sizeof(resolved),
                                       &root_idx, &cur);
        if (rrc == WUBU_OS_CHMOD_OK && root_idx >= 0) {
            int fd = open(resolved, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
            if (fd >= 0) {
                struct stat st;
                if (fstat(fd, &st) == 0 &&
                    ((uint32_t)st.st_mode & WUBU_OS_CHMOD_PERM_MASK) == cur) {
                    apply_rc = fchmod(fd, mode);
                }
                (void)close(fd);
            }
        }
    }
    if (apply_rc != 0) return WUBU_OS_CHMOD_EIO;
    return WUBU_OS_CHMOD_OK;
}

/* ==========================================================================
 * Introspection
 * ========================================================================== */

const WuBuOSChmodDecision *
wubu_os_chmod_trace_get(const WuBuOSChmodEngine *engine, uint32_t index)
{
    if (!engine || !engine->trace || index >= engine->trace_count) return NULL;
    uint32_t pos = (engine->trace_head + index) % engine->trace_cap;
    return &engine->trace[pos];
}

uint32_t wubu_os_chmod_trace_count(const WuBuOSChmodEngine *engine)
{
    if (!engine) return 0u;
    return engine->trace_count;
}

uint64_t wubu_os_chmod_trace_digest(const WuBuOSChmodEngine *engine)
{
    if (!engine) return 0u;
    return engine->chain_digest;
}

void wubu_os_chmod_stats(const WuBuOSChmodEngine *engine,
                         WuBuOSChmodStats *out)
{
    if (!out) return;
    if (!engine) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = engine->stats;
}

int wubu_os_chmod_status_json(FILE *f, const WuBuOSChmodEngine *engine)
{
    if (!f || !engine) return WUBU_OS_CHMOD_EINVAL;
    int n = fprintf(f,
                    "{\"ready\":%s,\"roots\":%u,\"ceiling_mode\":%u,"
                    "\"forbidden_bits\":%u,\"checks\":%llu,\"allowed\":%llu,"
                    "\"denied\":%llu,\"outside_view_denied\":%llu,"
                    "\"widening_denied\":%llu,\"ceiling_denied\":%llu,"
                    "\"forbidden_bit_denied\":%llu,\"invalid_denied\":%llu,"
                    "\"unresolvable_denied\":%llu,\"trace_records\":%u,"
                    "\"journal_records\":%llu,\"journal_dropped\":%llu,"
                    "\"chain_digest\":\"%016llx\"}\n",
                    engine->ready ? "true" : "false", engine->root_count,
                    engine->cfg.ceiling_mode, engine->cfg.forbidden_bits,
                    (unsigned long long)engine->stats.checks,
                    (unsigned long long)engine->stats.allowed,
                    (unsigned long long)engine->stats.denied,
                    (unsigned long long)engine->stats.outside_view_denied,
                    (unsigned long long)engine->stats.widening_denied,
                    (unsigned long long)engine->stats.ceiling_denied,
                    (unsigned long long)engine->stats.forbidden_bit_denied,
                    (unsigned long long)engine->stats.invalid_denied,
                    (unsigned long long)engine->stats.unresolvable_denied,
                    engine->trace_count,
                    (unsigned long long)engine->stats.journal_records,
                    (unsigned long long)engine->stats.journal_dropped,
                    (unsigned long long)engine->chain_digest);
    return (n < 0) ? WUBU_OS_CHMOD_EIO : WUBU_OS_CHMOD_OK;
}

const char *wubu_os_chmod_reason_name(uint8_t reason)
{
    switch (reason) {
    case WUBU_OS_CHMOD_REASON_ALLOWED: return "allowed";
    case WUBU_OS_CHMOD_REASON_OUTSIDE_VIEW: return "outside_view";
    case WUBU_OS_CHMOD_REASON_WIDENING: return "widening";
    case WUBU_OS_CHMOD_REASON_CEILING: return "ceiling";
    case WUBU_OS_CHMOD_REASON_FORBIDDEN_BIT: return "forbidden_bit";
    case WUBU_OS_CHMOD_REASON_INVALID: return "invalid";
    case WUBU_OS_CHMOD_REASON_UNRESOLVABLE: return "unresolvable";
    case WUBU_OS_CHMOD_REASON_JOURNAL: return "journal";
    default: return "unknown";
    }
}

const char *wubu_os_chmod_op_name(uint8_t op)
{
    switch (op) {
    case WUBU_OS_CHMOD_OP_PATH: return "path";
    case WUBU_OS_CHMOD_OP_FD: return "fd";
    default: return "unknown";
    }
}
