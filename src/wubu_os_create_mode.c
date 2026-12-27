/*
 * wubu_os_create_mode.c -- Harness-controlled file-creation mode policy.
 *
 * See include/wubu_os_create_mode.h and docs/WUBUOS_CREATE_MODE.md.
 */
#include "wubu_os_create_mode.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* ==========================================================================
 * Deterministic helpers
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

static uint64_t fnv64_chain_decision(uint64_t hash,
                                     const WuBuOSCreateModeDecision *d)
{
    uint64_t fields[6];
    fields[0] = d->seq;
    fields[1] = ((uint64_t)d->op << 32) | (uint64_t)d->verdict;
    fields[2] = ((uint64_t)d->reason << 32) | (uint64_t)d->requested_mode;
    fields[3] = ((uint64_t)d->effective_mode << 32) | (uint64_t)d->current_mode;
    fields[4] = 0x4352454154454D4FULL; /* "CREATEMO" */
    fields[5] = 0u;
    hash = fnv64_update(hash, fields, sizeof(fields));
    return fnv64_update(hash, d->label, WUBU_OS_CREATE_MODE_LABEL_MAX);
}

static void label_copy(char dst[WUBU_OS_CREATE_MODE_LABEL_MAX],
                       const char *src)
{
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t i = 0u;
    for (; i + 1u < WUBU_OS_CREATE_MODE_LABEL_MAX && src[i] != '\0'; i++) {
        unsigned char c = (unsigned char)src[i];
        bool safe = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || c == '_' || c == '-' ||
                    c == '.' || c == '/';
        dst[i] = safe ? (char)c : '_';
    }
    dst[i] = '\0';
}

static int write_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t n = write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return WUBU_OS_CREATE_MODE_EIO;
        }
        if (n == 0) return WUBU_OS_CREATE_MODE_EIO;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return WUBU_OS_CREATE_MODE_OK;
}

/* ==========================================================================
 * Config
 * ========================================================================== */

void wubu_os_create_mode_default_cfg(WuBuOSCreateModeCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->harness_mode = 0600u;
    cfg->trace_capacity = 256u;
    cfg->journal_enabled = false;
    cfg->sync_on_write = false;
    cfg->journal_path[0] = '\0';
}

int wubu_os_create_mode_validate_cfg(const WuBuOSCreateModeCfg *cfg)
{
    if (!cfg) return WUBU_OS_CREATE_MODE_EINVAL;
    if ((cfg->harness_mode & ~WUBU_OS_CREATE_MODE_PERM_MASK) != 0u) {
        return WUBU_OS_CREATE_MODE_EINVAL;
    }
    if ((cfg->harness_mode & WUBU_OS_CREATE_MODE_FORBIDDEN_MASK) != 0u) {
        return WUBU_OS_CREATE_MODE_EFORBIDDEN;
    }
    if (cfg->trace_capacity < 1u) return WUBU_OS_CREATE_MODE_EBOUND;
    if (!memchr(cfg->journal_path, '\0', WUBU_OS_CREATE_MODE_PATH_MAX)) {
        return WUBU_OS_CREATE_MODE_EINVAL;
    }
    if (cfg->journal_enabled && cfg->journal_path[0] == '\0') {
        return WUBU_OS_CREATE_MODE_EINVAL;
    }
    return WUBU_OS_CREATE_MODE_OK;
}

/* ==========================================================================
 * Trace and journal
 * ========================================================================== */

static int journal_write_decision(WuBuOSCreateModeEngine *engine,
                                  const WuBuOSCreateModeDecision *d)
{
    if (!engine->cfg.journal_enabled || engine->journal_fd < 0) {
        return WUBU_OS_CREATE_MODE_OK;
    }
    const char *op = d->op == WUBU_OS_CREATE_MODE_OP_CHANGE ? "change" : "create";
    const char *verdict = d->verdict == WUBU_OS_CREATE_MODE_VERDICT_ALLOW
        ? "allow" : "deny";
    char line[512];
    int n = snprintf(line, sizeof(line),
                     "{\"seq\":%llu,\"op\":\"%s\",\"requested_mode\":\"%04o\","
                     "\"effective_mode\":\"%04o\",\"current_mode\":\"%04o\","
                     "\"verdict\":\"%s\",\"reason\":\"%s\",\"label\":\"%s\","
                     "\"chain\":\"%016llx\"}\n",
                     (unsigned long long)d->seq, op,
                     d->requested_mode & WUBU_OS_CREATE_MODE_PERM_MASK,
                     d->effective_mode & WUBU_OS_CREATE_MODE_PERM_MASK,
                     d->current_mode & WUBU_OS_CREATE_MODE_PERM_MASK,
                     verdict, wubu_os_create_mode_reason_name(d->reason),
                     d->label,
                     (unsigned long long)engine->chain_digest);
    if (n < 0 || (size_t)n >= sizeof(line)) {
        engine->stats.journal_write_failures++;
        return WUBU_OS_CREATE_MODE_EIO;
    }
    int rc = write_all(engine->journal_fd, line, (size_t)n);
    if (rc == WUBU_OS_CREATE_MODE_OK && engine->cfg.sync_on_write) {
        if (fsync(engine->journal_fd) != 0) rc = WUBU_OS_CREATE_MODE_EIO;
    }
    if (rc != WUBU_OS_CREATE_MODE_OK) {
        engine->stats.journal_write_failures++;
        return rc;
    }
    return WUBU_OS_CREATE_MODE_OK;
}

static void trace_push(WuBuOSCreateModeEngine *engine,
                       const WuBuOSCreateModeDecision *decision)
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
    engine->chain_digest = fnv64_chain_decision(engine->chain_digest, decision);
    engine->stats.chain_digest = engine->chain_digest;
    engine->stats.journal_records++;
}

static int commit_decision(WuBuOSCreateModeEngine *engine,
                           WuBuOSCreateModeDecision *d,
                           WuBuOSCreateModeDecision *out)
{
    d->seq = engine->seq++;
    trace_push(engine, d);
    int rc = journal_write_decision(engine, d);
    if (out) *out = *d;
    if (rc != WUBU_OS_CREATE_MODE_OK) return rc;
    return WUBU_OS_CREATE_MODE_OK;
}

static int deny_decision(WuBuOSCreateModeEngine *engine,
                         WuBuOSCreateModeOp op,
                         uint32_t current_mode,
                         uint32_t requested_mode,
                         uint8_t reason,
                         const char *label,
                         int status,
                         WuBuOSCreateModeDecision *out)
{
    WuBuOSCreateModeDecision d;
    memset(&d, 0, sizeof(d));
    d.op = (uint8_t)op;
    d.verdict = WUBU_OS_CREATE_MODE_VERDICT_DENY;
    d.reason = reason;
    d.current_mode = current_mode;
    d.requested_mode = requested_mode;
    d.effective_mode = 0u;
    label_copy(d.label, label);
    engine->stats.denied++;
    int rc = commit_decision(engine, &d, out);
    return rc == WUBU_OS_CREATE_MODE_OK ? status : rc;
}

static int allow_decision(WuBuOSCreateModeEngine *engine,
                          WuBuOSCreateModeOp op,
                          uint32_t current_mode,
                          uint32_t requested_mode,
                          uint32_t effective_mode,
                          uint8_t reason,
                          const char *label,
                          WuBuOSCreateModeDecision *out)
{
    WuBuOSCreateModeDecision d;
    memset(&d, 0, sizeof(d));
    d.op = (uint8_t)op;
    d.verdict = WUBU_OS_CREATE_MODE_VERDICT_ALLOW;
    d.reason = reason;
    d.current_mode = current_mode;
    d.requested_mode = requested_mode;
    d.effective_mode = effective_mode;
    label_copy(d.label, label);
    engine->stats.allowed++;
    return commit_decision(engine, &d, out);
}

/* ==========================================================================
 * Lifecycle
 * ========================================================================== */

int wubu_os_create_mode_init(WuBuOSCreateModeEngine *engine,
                             const WuBuOSCreateModeCfg *cfg)
{
    if (!engine || !cfg) return WUBU_OS_CREATE_MODE_EINVAL;
    memset(engine, 0, sizeof(*engine));
    engine->journal_fd = -1;

    int rc = wubu_os_create_mode_validate_cfg(cfg);
    if (rc != WUBU_OS_CREATE_MODE_OK) return rc;
    engine->cfg = *cfg;

    engine->trace_cap = cfg->trace_capacity;
    engine->trace = (WuBuOSCreateModeDecision *)calloc(engine->trace_cap,
                                                       sizeof(*engine->trace));
    if (!engine->trace) {
        wubu_os_create_mode_destroy(engine);
        return WUBU_OS_CREATE_MODE_EBOUND;
    }
    if (cfg->journal_enabled && cfg->journal_path[0] != '\0') {
        engine->journal_fd = open(cfg->journal_path,
                                  O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (engine->journal_fd < 0) {
            wubu_os_create_mode_destroy(engine);
            return WUBU_OS_CREATE_MODE_EIO;
        }
    }
    engine->chain_digest = 1469598103934665603ULL;
    engine->stats.chain_digest = engine->chain_digest;
    engine->ready = true;
    return WUBU_OS_CREATE_MODE_OK;
}

void wubu_os_create_mode_destroy(WuBuOSCreateModeEngine *engine)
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
 * Policy
 * ========================================================================== */

static bool engine_ready(const WuBuOSCreateModeEngine *engine)
{
    return engine && engine->ready;
}

int wubu_os_create_mode_resolve(WuBuOSCreateModeEngine *engine,
                                uint32_t requested_mode,
                                const char *label,
                                uint32_t *effective_out,
                                WuBuOSCreateModeDecision *out)
{
    if (!engine_ready(engine)) return WUBU_OS_CREATE_MODE_EINVAL;
    if (effective_out) *effective_out = 0u;
    engine->stats.checks++;

    if ((requested_mode & ~WUBU_OS_CREATE_MODE_PERM_MASK) != 0u) {
        return deny_decision(engine, WUBU_OS_CREATE_MODE_OP_CREATE, 0u,
                             requested_mode, WUBU_OS_CREATE_MODE_REASON_INVALID,
                             label, WUBU_OS_CREATE_MODE_EINVAL, out);
    }
    if ((requested_mode &
         (WUBU_OS_CREATE_MODE_SETUID_BIT | WUBU_OS_CREATE_MODE_SETGID_BIT))
        != 0u) {
        engine->stats.setid_denied++;
        return deny_decision(engine, WUBU_OS_CREATE_MODE_OP_CREATE, 0u,
                             requested_mode,
                             WUBU_OS_CREATE_MODE_REASON_SETID_FORBIDDEN,
                             label, WUBU_OS_CREATE_MODE_EFORBIDDEN, out);
    }
    if ((requested_mode & WUBU_OS_CREATE_MODE_WORLD_WRITE) != 0u) {
        engine->stats.world_writable_denied++;
        return deny_decision(engine, WUBU_OS_CREATE_MODE_OP_CREATE, 0u,
                             requested_mode,
                             WUBU_OS_CREATE_MODE_REASON_WORLD_WRITABLE,
                             label, WUBU_OS_CREATE_MODE_EFORBIDDEN, out);
    }

    uint32_t effective = requested_mode & engine->cfg.harness_mode;
    uint8_t reason = WUBU_OS_CREATE_MODE_REASON_EXACT;
    if (effective != requested_mode) {
        reason = WUBU_OS_CREATE_MODE_REASON_CLAMPED;
        engine->stats.clamped++;
    }
    int rc = allow_decision(engine, WUBU_OS_CREATE_MODE_OP_CREATE, 0u,
                            requested_mode, effective, reason, label, out);
    if (rc != WUBU_OS_CREATE_MODE_OK) return rc;
    if (effective_out) *effective_out = effective;
    return WUBU_OS_CREATE_MODE_OK;
}

int wubu_os_create_mode_create_file(WuBuOSCreateModeEngine *engine,
                                    const char *path,
                                    uint32_t requested_mode,
                                    const char *label,
                                    WuBuOSCreateModeDecision *out)
{
    if (!engine_ready(engine)) return WUBU_OS_CREATE_MODE_EINVAL;
    if (!path || path[0] == '\0') {
        return deny_decision(engine, WUBU_OS_CREATE_MODE_OP_CREATE, 0u,
                             requested_mode, WUBU_OS_CREATE_MODE_REASON_INVALID,
                             label, WUBU_OS_CREATE_MODE_EINVAL, out);
    }

    uint32_t effective = 0u;
    int rc = wubu_os_create_mode_resolve(engine, requested_mode, label,
                                         &effective, out);
    if (rc != WUBU_OS_CREATE_MODE_OK) return rc;

    int flags = O_WRONLY | O_CREAT | O_EXCL;
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
    int fd = open(path, flags, (mode_t)effective);
    if (fd < 0) return WUBU_OS_CREATE_MODE_EIO;

    struct stat st;
    if (fstat(fd, &st) != 0) {
        (void)close(fd);
        (void)unlink(path);
        return WUBU_OS_CREATE_MODE_EIO;
    }
    uint32_t actual = (uint32_t)(st.st_mode & WUBU_OS_CREATE_MODE_PERM_MASK);
    bool regular = S_ISREG(st.st_mode);
    bool forbidden = (actual & WUBU_OS_CREATE_MODE_FORBIDDEN_MASK) != 0u;
    bool widened = (actual & ~effective) != 0u;
    if (close(fd) != 0 || !regular || forbidden || widened) {
        (void)unlink(path);
        return (forbidden || widened) ? WUBU_OS_CREATE_MODE_EFORBIDDEN
                                      : WUBU_OS_CREATE_MODE_EIO;
    }
    engine->stats.files_created++;
    return WUBU_OS_CREATE_MODE_OK;
}

int wubu_os_create_mode_authorize_change(WuBuOSCreateModeEngine *engine,
                                         uint32_t current_mode,
                                         uint32_t requested_mode,
                                         const char *label,
                                         WuBuOSCreateModeDecision *out)
{
    if (!engine_ready(engine)) return WUBU_OS_CREATE_MODE_EINVAL;
    engine->stats.checks++;

    if ((requested_mode & ~WUBU_OS_CREATE_MODE_PERM_MASK) != 0u) {
        return deny_decision(engine, WUBU_OS_CREATE_MODE_OP_CHANGE,
                             current_mode, requested_mode,
                             WUBU_OS_CREATE_MODE_REASON_INVALID, label,
                             WUBU_OS_CREATE_MODE_EINVAL, out);
    }
    if ((requested_mode &
         (WUBU_OS_CREATE_MODE_SETUID_BIT | WUBU_OS_CREATE_MODE_SETGID_BIT))
        != 0u) {
        engine->stats.setid_denied++;
        return deny_decision(engine, WUBU_OS_CREATE_MODE_OP_CHANGE,
                             current_mode, requested_mode,
                             WUBU_OS_CREATE_MODE_REASON_CHANGE_SETID, label,
                             WUBU_OS_CREATE_MODE_EFORBIDDEN, out);
    }
    if ((requested_mode & WUBU_OS_CREATE_MODE_WORLD_WRITE) != 0u) {
        engine->stats.world_writable_denied++;
        return deny_decision(engine, WUBU_OS_CREATE_MODE_OP_CHANGE,
                             current_mode, requested_mode,
                             WUBU_OS_CREATE_MODE_REASON_CHANGE_WORLD, label,
                             WUBU_OS_CREATE_MODE_EFORBIDDEN, out);
    }
    if ((requested_mode & ~current_mode) != 0u ||
        (requested_mode & ~engine->cfg.harness_mode) != 0u) {
        engine->stats.widen_denied++;
        return deny_decision(engine, WUBU_OS_CREATE_MODE_OP_CHANGE,
                             current_mode, requested_mode,
                             WUBU_OS_CREATE_MODE_REASON_CHANGE_WIDEN, label,
                             WUBU_OS_CREATE_MODE_EWIDEN, out);
    }
    return allow_decision(engine, WUBU_OS_CREATE_MODE_OP_CHANGE, current_mode,
                          requested_mode, requested_mode,
                          WUBU_OS_CREATE_MODE_REASON_CHANGE_ALLOWED, label,
                          out);
}

int wubu_os_create_mode_apply_change(WuBuOSCreateModeEngine *engine,
                                     int fd,
                                     uint32_t current_mode,
                                     uint32_t requested_mode,
                                     const char *label,
                                     WuBuOSCreateModeDecision *out)
{
    int rc = wubu_os_create_mode_authorize_change(engine, current_mode,
                                                  requested_mode, label, out);
    if (rc != WUBU_OS_CREATE_MODE_OK) return rc;
    if (fd < 0) return WUBU_OS_CREATE_MODE_EINVAL;
    if (fchmod(fd, (mode_t)requested_mode) != 0) {
        return WUBU_OS_CREATE_MODE_EIO;
    }
    return WUBU_OS_CREATE_MODE_OK;
}

/* ==========================================================================
 * Introspection
 * ========================================================================== */

const WuBuOSCreateModeDecision *
wubu_os_create_mode_trace_get(const WuBuOSCreateModeEngine *engine,
                              uint32_t index)
{
    if (!engine || !engine->trace || index >= engine->trace_count) return NULL;
    uint32_t pos = (engine->trace_head + index) % engine->trace_cap;
    return &engine->trace[pos];
}

uint32_t wubu_os_create_mode_trace_count(const WuBuOSCreateModeEngine *engine)
{
    if (!engine) return 0u;
    return engine->trace_count;
}

uint64_t wubu_os_create_mode_trace_digest(const WuBuOSCreateModeEngine *engine)
{
    if (!engine) return 0u;
    return engine->chain_digest;
}

void wubu_os_create_mode_stats(const WuBuOSCreateModeEngine *engine,
                               WuBuOSCreateModeStats *out)
{
    if (!out) return;
    if (!engine) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = engine->stats;
}

const char *wubu_os_create_mode_reason_name(uint8_t reason)
{
    switch (reason) {
    case WUBU_OS_CREATE_MODE_REASON_EXACT: return "exact";
    case WUBU_OS_CREATE_MODE_REASON_CLAMPED: return "clamped";
    case WUBU_OS_CREATE_MODE_REASON_SETID_FORBIDDEN: return "setid_forbidden";
    case WUBU_OS_CREATE_MODE_REASON_WORLD_WRITABLE: return "world_writable_forbidden";
    case WUBU_OS_CREATE_MODE_REASON_CHANGE_ALLOWED: return "change_allowed";
    case WUBU_OS_CREATE_MODE_REASON_CHANGE_WIDEN: return "change_widen_forbidden";
    case WUBU_OS_CREATE_MODE_REASON_CHANGE_SETID: return "change_setid_forbidden";
    case WUBU_OS_CREATE_MODE_REASON_CHANGE_WORLD: return "change_world_writable_forbidden";
    case WUBU_OS_CREATE_MODE_REASON_INVALID: return "invalid";
    default: return "unknown";
    }
}