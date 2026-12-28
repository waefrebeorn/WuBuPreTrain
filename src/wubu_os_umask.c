/*
 * wubu_os_umask.c -- Creation-mode ceiling with task umask applied.
 *
 * See include/wubu_os_umask.h and docs/WUBUOS_UMASK.md.
 */
#include "wubu_os_umask.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Individual POSIX mode bits used for category classification. */
#define UMASK_BIT_SETUID 04000u
#define UMASK_BIT_SETGID 02000u
#define UMASK_BIT_STICKY 01000u
#define UMASK_BIT_GRP_WR 00020u
#define UMASK_BIT_OTH_WR 00002u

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
                                     const WuBuOSUmaskDecision *d)
{
    uint64_t fields[8];
    fields[0] = d->seq;
    fields[1] = ((uint64_t)d->kind << 32) | (uint64_t)d->requested_mode;
    fields[2] = ((uint64_t)d->umask_bits << 32) | (uint64_t)d->ceiling_bits;
    fields[3] = ((uint64_t)d->effective_mode << 32) | (uint64_t)d->masked_bits;
    fields[4] = ((uint64_t)d->offending_bits << 32) | (uint64_t)d->categories;
    fields[5] = ((uint64_t)d->verdict << 32) | (uint64_t)d->reason;
    fields[6] = 0x554d41534b504f4cULL; /* "UMASKPOL" */
    fields[7] = 0u;
    return fnv64_update(hash, fields, sizeof(fields));
}

static int write_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t n = write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return WUBU_OS_UMASK_EJOURNAL;
        }
        if (n == 0) return WUBU_OS_UMASK_EJOURNAL;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return WUBU_OS_UMASK_OK;
}

/* ==========================================================================
 * Config
 * ========================================================================== */

void wubu_os_umask_default_cfg(WuBuOSUmaskCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->umask_bits = 0022u;
    cfg->ceiling_bits = 00755u;
    cfg->journal_capacity = 1024u;
    cfg->journal_enabled = false;
    cfg->sync_on_write = false;
    cfg->journal_path[0] = '\0';
}

int wubu_os_umask_validate_cfg(const WuBuOSUmaskCfg *cfg)
{
    if (!cfg) return WUBU_OS_UMASK_EINVAL;
    if ((cfg->umask_bits & ~WUBU_OS_UMASK_PERM_MASK) != 0u) {
        return WUBU_OS_UMASK_ERANGE;
    }
    if ((cfg->ceiling_bits & ~WUBU_OS_UMASK_MODE_MASK) != 0u) {
        return WUBU_OS_UMASK_ERANGE;
    }
    if (cfg->journal_capacity < 1u) return WUBU_OS_UMASK_EBOUND;
    if (!memchr(cfg->journal_path, '\0', WUBU_OS_UMASK_PATH_MAX)) {
        return WUBU_OS_UMASK_EINVAL;
    }
    if (cfg->journal_enabled && cfg->journal_path[0] == '\0') {
        return WUBU_OS_UMASK_EINVAL;
    }
    return WUBU_OS_UMASK_OK;
}

/* ==========================================================================
 * Policy evaluation (pure)
 * ========================================================================== */

static uint32_t classify_outside(uint32_t outside)
{
    uint32_t cats = 0u;

    if (outside & UMASK_BIT_SETUID) cats |= WUBU_OS_UMASK_CAT_SETUID;
    if (outside & UMASK_BIT_SETGID) cats |= WUBU_OS_UMASK_CAT_SETGID;
    if (outside & UMASK_BIT_STICKY) cats |= WUBU_OS_UMASK_CAT_STICKY;
    if (outside & UMASK_BIT_GRP_WR) cats |= WUBU_OS_UMASK_CAT_GROUP_WRITE;
    if (outside & UMASK_BIT_OTH_WR) cats |= WUBU_OS_UMASK_CAT_OTHER_WRITE;
    if ((outside & WUBU_OS_UMASK_PERM_MASK) != 0u) {
        uint32_t perm = outside & WUBU_OS_UMASK_PERM_MASK;
        if ((perm & ~(UMASK_BIT_GRP_WR | UMASK_BIT_OTH_WR)) != 0u) {
            cats |= WUBU_OS_UMASK_CAT_PERMISSION;
        }
    }
    if (cats == 0u) cats |= WUBU_OS_UMASK_CAT_PERMISSION;
    return cats;
}

static uint8_t reason_for_categories(uint32_t cats)
{
    if (cats & WUBU_OS_UMASK_CAT_GROUP_WRITE) return WUBU_OS_UMASK_REASON_GROUP_WRITE;
    if (cats & WUBU_OS_UMASK_CAT_OTHER_WRITE) return WUBU_OS_UMASK_REASON_OTHER_WRITE;
    if (cats & WUBU_OS_UMASK_CAT_SETUID) return WUBU_OS_UMASK_REASON_SETUID;
    if (cats & WUBU_OS_UMASK_CAT_SETGID) return WUBU_OS_UMASK_REASON_SETGID;
    if (cats & WUBU_OS_UMASK_CAT_STICKY) return WUBU_OS_UMASK_REASON_STICKY;
    if (cats & WUBU_OS_UMASK_CAT_OUT_OF_RANGE) return WUBU_OS_UMASK_REASON_OUT_OF_RANGE;
    return WUBU_OS_UMASK_REASON_PERMISSION;
}

static void decision_reset(const WuBuOSUmaskCfg *cfg, uint32_t kind,
                           uint32_t requested_mode, WuBuOSUmaskDecision *d)
{
    memset(d, 0, sizeof(*d));
    d->seq = 0u;
    d->kind = kind;
    d->requested_mode = requested_mode;
    d->umask_bits = cfg ? cfg->umask_bits : 0u;
    d->ceiling_bits = cfg ? cfg->ceiling_bits : 0u;
    d->verdict = WUBU_OS_UMASK_VERDICT_DENY;
    d->reason = WUBU_OS_UMASK_REASON_OUT_OF_RANGE;
}

static int decision_out_of_range(WuBuOSUmaskDecision *d, uint32_t offending)
{
    d->effective_mode = 0u;
    d->masked_bits = 0u;
    d->offending_bits = offending;
    d->categories = WUBU_OS_UMASK_CAT_OUT_OF_RANGE;
    d->verdict = WUBU_OS_UMASK_VERDICT_DENY;
    d->reason = WUBU_OS_UMASK_REASON_OUT_OF_RANGE;
    return WUBU_OS_UMASK_ERANGE;
}

static int evaluate_internal(const WuBuOSUmaskCfg *cfg, uint32_t kind,
                             uint32_t requested_mode, WuBuOSUmaskDecision *d)
{
    decision_reset(cfg, kind, requested_mode, d);

    if (cfg == NULL) return WUBU_OS_UMASK_EINVAL;

    if ((cfg->umask_bits & ~WUBU_OS_UMASK_PERM_MASK) != 0u ||
        (cfg->ceiling_bits & ~WUBU_OS_UMASK_MODE_MASK) != 0u) {
        uint32_t bad = (cfg->umask_bits & ~WUBU_OS_UMASK_PERM_MASK) |
                       (cfg->ceiling_bits & ~WUBU_OS_UMASK_MODE_MASK);
        return decision_out_of_range(d, bad);
    }

    if (kind != WUBU_OS_UMASK_KIND_FILE && kind != WUBU_OS_UMASK_KIND_DIR) {
        d->verdict = WUBU_OS_UMASK_VERDICT_DENY;
        d->reason = WUBU_OS_UMASK_REASON_INVALID_KIND;
        return WUBU_OS_UMASK_EINVAL;
    }

    if ((requested_mode & ~WUBU_OS_UMASK_MODE_MASK) != 0u) {
        return decision_out_of_range(d,
                                     requested_mode & ~WUBU_OS_UMASK_MODE_MASK);
    }

    uint32_t masked = requested_mode & cfg->umask_bits;
    uint32_t effective = requested_mode & ~cfg->umask_bits;
    uint32_t outside = effective & ~cfg->ceiling_bits;

    d->masked_bits = masked;
    d->effective_mode = effective;

    if (outside != 0u) {
        d->offending_bits = outside;
        d->categories = classify_outside(outside);
        d->verdict = WUBU_OS_UMASK_VERDICT_DENY;
        d->reason = reason_for_categories(d->categories);
        return WUBU_OS_UMASK_EDENIED;
    }

    d->offending_bits = 0u;
    d->categories = 0u;
    d->verdict = WUBU_OS_UMASK_VERDICT_ALLOW;
    d->reason = WUBU_OS_UMASK_REASON_ALLOWED;
    return WUBU_OS_UMASK_OK;
}

int wubu_os_umask_evaluate(const WuBuOSUmaskCfg *cfg, uint32_t kind,
                           uint32_t requested_mode,
                           WuBuOSUmaskDecision *out)
{
    if (!out) return WUBU_OS_UMASK_EINVAL;
    return evaluate_internal(cfg, kind, requested_mode, out);
}

int wubu_os_umask_effective_mode(const WuBuOSUmaskCfg *cfg, uint32_t kind,
                                 uint32_t requested_mode,
                                 uint32_t *effective_out)
{
    if (!effective_out) return WUBU_OS_UMASK_EINVAL;
    WuBuOSUmaskDecision d;
    int rc = evaluate_internal(cfg, kind, requested_mode, &d);
    if (rc != WUBU_OS_UMASK_OK) {
        *effective_out = 0u;
        return rc;
    }
    *effective_out = d.effective_mode;
    return WUBU_OS_UMASK_OK;
}

/* ==========================================================================
 * Trace and journal
 * ========================================================================== */

static void trace_push(WuBuOSUmaskEngine *engine,
                       const WuBuOSUmaskDecision *decision)
{
    if (engine->trace_cap > 0u && engine->trace) {
        if (engine->trace_count < engine->trace_cap) {
            uint32_t pos =
                (engine->trace_head + engine->trace_count) % engine->trace_cap;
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

static void stats_record(WuBuOSUmaskEngine *engine,
                         const WuBuOSUmaskDecision *d)
{
    engine->stats.decisions++;
    if (d->verdict == WUBU_OS_UMASK_VERDICT_ALLOW) {
        engine->stats.allowed++;
        if (d->masked_bits != 0u) engine->stats.masked_creates++;
        return;
    }
    engine->stats.denied++;
    if (d->reason == WUBU_OS_UMASK_REASON_OUT_OF_RANGE &&
        d->categories == WUBU_OS_UMASK_CAT_OUT_OF_RANGE) {
        engine->stats.out_of_range_rejected++;
    }
    if (d->reason == WUBU_OS_UMASK_REASON_INVALID_KIND) {
        engine->stats.invalid_kind_rejected++;
    }
    if (d->categories & WUBU_OS_UMASK_CAT_GROUP_WRITE) {
        engine->stats.group_write_denied++;
    }
    if (d->categories & WUBU_OS_UMASK_CAT_OTHER_WRITE) {
        engine->stats.other_write_denied++;
    }
    if (d->categories & WUBU_OS_UMASK_CAT_SETUID) {
        engine->stats.setuid_denied++;
    }
    if (d->categories & WUBU_OS_UMASK_CAT_SETGID) {
        engine->stats.setgid_denied++;
    }
    if (d->categories & WUBU_OS_UMASK_CAT_STICKY) {
        engine->stats.sticky_denied++;
    }
    if (d->categories & WUBU_OS_UMASK_CAT_PERMISSION) {
        engine->stats.permission_denied++;
    }
}

static int journal_write_decision(WuBuOSUmaskEngine *engine,
                                  const WuBuOSUmaskDecision *d)
{
    if (!engine->cfg.journal_enabled || engine->journal_fd < 0) {
        return WUBU_OS_UMASK_OK;
    }
    const char *verdict =
        d->verdict == WUBU_OS_UMASK_VERDICT_ALLOW ? "allow" : "deny";
    char line[512];
    int n = snprintf(line, sizeof(line),
                     "{\"seq\":%llu,\"kind\":\"%s\",\"requested\":\"%04o\","
                     "\"umask\":\"%04o\",\"ceiling\":\"%04o\","
                     "\"effective\":\"%04o\",\"masked\":\"%04o\","
                     "\"offending\":\"%04o\",\"cats\":%u,"
                     "\"verdict\":\"%s\",\"reason\":\"%s\","
                     "\"chain\":\"%016llx\"}\n",
                     (unsigned long long)d->seq,
                     wubu_os_umask_kind_name(d->kind),
                     d->requested_mode & WUBU_OS_UMASK_MODE_MASK,
                     d->umask_bits & WUBU_OS_UMASK_PERM_MASK,
                     d->ceiling_bits & WUBU_OS_UMASK_MODE_MASK,
                     d->effective_mode & WUBU_OS_UMASK_MODE_MASK,
                     d->masked_bits & WUBU_OS_UMASK_PERM_MASK,
                     d->offending_bits & WUBU_OS_UMASK_MODE_MASK,
                     d->categories, verdict,
                     wubu_os_umask_reason_name(d->reason),
                     (unsigned long long)engine->chain_digest);
    if (n < 0 || (size_t)n >= sizeof(line)) {
        engine->stats.journal_write_failures++;
        return WUBU_OS_UMASK_EJOURNAL;
    }
    int rc = write_all(engine->journal_fd, line, (size_t)n);
    if (rc == WUBU_OS_UMASK_OK && engine->cfg.sync_on_write) {
        if (fsync(engine->journal_fd) != 0) rc = WUBU_OS_UMASK_EJOURNAL;
    }
    if (rc != WUBU_OS_UMASK_OK) {
        engine->stats.journal_write_failures++;
        return rc;
    }
    return WUBU_OS_UMASK_OK;
}

/* ==========================================================================
 * Engine lifecycle and stateful decisions
 * ========================================================================== */

int wubu_os_umask_init(WuBuOSUmaskEngine *engine, const WuBuOSUmaskCfg *cfg)
{
    if (!engine || !cfg) return WUBU_OS_UMASK_EINVAL;
    memset(engine, 0, sizeof(*engine));
    engine->journal_fd = -1;
    engine->seq = 0u;
    engine->chain_digest = 1469598103934665603ULL;

    int rc = wubu_os_umask_validate_cfg(cfg);
    if (rc != WUBU_OS_UMASK_OK) return rc;

    engine->cfg = *cfg;
    engine->trace_cap = cfg->journal_capacity;
    engine->trace = (WuBuOSUmaskDecision *)calloc(engine->trace_cap,
                                                  sizeof(*engine->trace));
    if (!engine->trace) {
        engine->trace_cap = 0u;
        return WUBU_OS_UMASK_EBOUND;
    }

    if (cfg->journal_enabled) {
        int flags = O_WRONLY | O_CREAT | O_APPEND;
#ifdef O_CLOEXEC
        flags |= O_CLOEXEC;
#endif
        engine->journal_fd = open(cfg->journal_path, flags, 0600);
        if (engine->journal_fd < 0) {
            free(engine->trace);
            engine->trace = NULL;
            engine->trace_cap = 0u;
            return WUBU_OS_UMASK_EJOURNAL;
        }
    }

    engine->stats.chain_digest = engine->chain_digest;
    engine->ready = true;
    return WUBU_OS_UMASK_OK;
}

void wubu_os_umask_destroy(WuBuOSUmaskEngine *engine)
{
    if (!engine) return;
    if (engine->journal_fd >= 0) {
        close(engine->journal_fd);
        engine->journal_fd = -1;
    }
    free(engine->trace);
    engine->trace = NULL;
    engine->trace_count = 0u;
    engine->trace_head = 0u;
    engine->trace_cap = 0u;
    engine->ready = false;
}

int wubu_os_umask_decide(WuBuOSUmaskEngine *engine, uint32_t kind,
                         uint32_t requested_mode, WuBuOSUmaskDecision *out)
{
    if (!engine || !out) return WUBU_OS_UMASK_EINVAL;
    if (!engine->ready) return WUBU_OS_UMASK_EINVAL;

    WuBuOSUmaskDecision d;
    int rc = evaluate_internal(&engine->cfg, kind, requested_mode, &d);

    d.seq = engine->seq++;
    trace_push(engine, &d);
    stats_record(engine, &d);
    *out = d;

    int jrc = journal_write_decision(engine, &d);
    if (jrc != WUBU_OS_UMASK_OK) return jrc;
    return rc;
}

/* ==========================================================================
 * Accessors
 * ========================================================================== */

const WuBuOSUmaskDecision *
wubu_os_umask_trace_get(const WuBuOSUmaskEngine *engine, uint32_t index)
{
    if (!engine || !engine->trace || index >= engine->trace_count) return NULL;
    uint32_t pos = (engine->trace_head + index) % engine->trace_cap;
    return &engine->trace[pos];
}

uint32_t wubu_os_umask_trace_count(const WuBuOSUmaskEngine *engine)
{
    return engine ? engine->trace_count : 0u;
}

uint64_t wubu_os_umask_trace_digest(const WuBuOSUmaskEngine *engine)
{
    return engine ? engine->chain_digest : 0u;
}

void wubu_os_umask_stats(const WuBuOSUmaskEngine *engine,
                         WuBuOSUmaskStats *out)
{
    if (!out) return;
    if (!engine) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = engine->stats;
}

const char *wubu_os_umask_reason_name(uint8_t reason)
{
    switch (reason) {
    case WUBU_OS_UMASK_REASON_ALLOWED: return "allowed";
    case WUBU_OS_UMASK_REASON_GROUP_WRITE: return "group_write";
    case WUBU_OS_UMASK_REASON_OTHER_WRITE: return "other_write";
    case WUBU_OS_UMASK_REASON_SETUID: return "setuid";
    case WUBU_OS_UMASK_REASON_SETGID: return "setgid";
    case WUBU_OS_UMASK_REASON_STICKY: return "sticky";
    case WUBU_OS_UMASK_REASON_PERMISSION: return "permission";
    case WUBU_OS_UMASK_REASON_OUT_OF_RANGE: return "out_of_range";
    case WUBU_OS_UMASK_REASON_INVALID_KIND: return "invalid_kind";
    default: return "unknown";
    }
}

const char *wubu_os_umask_kind_name(uint32_t kind)
{
    switch (kind) {
    case WUBU_OS_UMASK_KIND_FILE: return "file";
    case WUBU_OS_UMASK_KIND_DIR: return "dir";
    default: return "invalid";
    }
}