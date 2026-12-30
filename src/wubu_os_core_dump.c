/*
 * wubu_os_core_dump.c -- Fail-closed core-dump suppression for WuBuOS agent
 * children.
 *
 * See include/wubu_os_core_dump.h and docs/WUBUOS_CORE_DUMP.md.
 */
#include "wubu_os_core_dump.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <fnmatch.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef __linux__
#include <sys/prctl.h>
#endif

#ifndef WCOREDUMP
/* Linux wait(2) status bit 0x80 is the core-dump flag; glibc hides the macro
 * when only POSIX features are requested. */
#define WCOREDUMP(status) (((status) & 0x80) != 0)
#endif

/* Child exit codes used by the spawn helper. */
#define WUBU_OS_CORE_DUMP_CHILD_APPLY_EXIT 125
#define WUBU_OS_CORE_DUMP_CHILD_CHDIR_EXIT 126
#define WUBU_OS_CORE_DUMP_CHILD_EXEC_EXIT  127

/* ==========================================================================
 * Small deterministic helpers
 * ========================================================================== */

static void copy_cstr(char *dst, size_t cap, const char *src)
{
    if (!dst || cap == 0u) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t n = strlen(src);
    if (n >= cap) n = cap - 1u;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static uint64_t fnv64_update(uint64_t hash, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        hash ^= (uint64_t)p[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

static uint64_t fnv64_string(const char *s)
{
    if (!s) return 0u;
    return fnv64_update(1469598103934665603ULL, s, strlen(s));
}

static uint64_t fnv64_chain_decision(uint64_t hash,
                                     const WuBuOSCoreDumpDecision *d)
{
    uint64_t fields[6];
    fields[0] = d->seq;
    fields[1] = ((uint64_t)d->kind << 32) | (uint64_t)d->verdict;
    fields[2] = ((uint64_t)d->reason << 32) | (uint64_t)(uint32_t)d->pid;
    fields[3] = ((uint64_t)(uint32_t)d->exit_code << 32) |
                (uint64_t)(uint32_t)d->term_signal;
    fields[4] = d->detail_hash;
    fields[5] = 0x434f524544554d50ULL; /* "COREDUMP" */
    return fnv64_update(hash, fields, sizeof(fields));
}

static int write_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0u) {
        ssize_t n = write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return WUBU_OS_CORE_DUMP_ETRACE;
        }
        if (n == 0) return WUBU_OS_CORE_DUMP_ETRACE;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return WUBU_OS_CORE_DUMP_OK;
}

/* ==========================================================================
 * Trace vocabulary
 * ========================================================================== */

const char *wubu_os_core_dump_kind_name(uint32_t kind)
{
    switch (kind) {
    case WUBU_OS_CORE_DUMP_KIND_LAUNCH:      return "launch";
    case WUBU_OS_CORE_DUMP_KIND_CHILD_APPLY: return "child_apply";
    case WUBU_OS_CORE_DUMP_KIND_ARTIFACT:    return "artifact";
    default:                                 return "unknown";
    }
}

const char *wubu_os_core_dump_verdict_name(uint32_t verdict)
{
    switch (verdict) {
    case WUBU_OS_CORE_DUMP_VERDICT_DENY:  return "deny";
    case WUBU_OS_CORE_DUMP_VERDICT_ALLOW: return "allow";
    default:                              return "unknown";
    }
}

const char *wubu_os_core_dump_reason_name(uint32_t reason)
{
    switch (reason) {
    case WUBU_OS_CORE_DUMP_REASON_LAUNCH_OK:
        return "launch_ok";
    case WUBU_OS_CORE_DUMP_REASON_DISABLED_BY_POLICY:
        return "disabled_by_policy";
    case WUBU_OS_CORE_DUMP_REASON_NONZERO_LIMIT:
        return "nonzero_limit";
    case WUBU_OS_CORE_DUMP_REASON_HOOK_DISABLED:
        return "hook_disabled";
    case WUBU_OS_CORE_DUMP_REASON_CORE_PATTERN_PIPE:
        return "core_pattern_pipe";
    case WUBU_OS_CORE_DUMP_REASON_CORE_PATTERN_UNREADABLE:
        return "core_pattern_unreadable";
    case WUBU_OS_CORE_DUMP_REASON_RLIMIT_UNREADABLE:
        return "rlimit_unreadable";
    case WUBU_OS_CORE_DUMP_REASON_CHILD_APPLIED:
        return "child_applied";
    case WUBU_OS_CORE_DUMP_REASON_CHILD_APPLY_FAILED:
        return "child_apply_failed";
    case WUBU_OS_CORE_DUMP_REASON_ARTIFACT_NONE:
        return "artifact_none";
    case WUBU_OS_CORE_DUMP_REASON_ARTIFACT_FOUND:
        return "artifact_found";
    case WUBU_OS_CORE_DUMP_REASON_ARTIFACT_UNREADABLE:
        return "artifact_unreadable";
    case WUBU_OS_CORE_DUMP_REASON_CHILD_CORE_REPORTED:
        return "child_core_reported";
    default:
        return "unknown";
    }
}

/* ==========================================================================
 * Configuration
 * ========================================================================== */

void wubu_os_core_dump_default_cfg(WuBuOSCoreDumpCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->enforce_disable = true;
    cfg->apply_before_exec = true;
    cfg->harden_dumpable = true;
    cfg->soft_limit = 0u;
    cfg->hard_limit = 0u;
    cfg->trace_capacity = 256u;
    cfg->trace_enabled = false;
    cfg->trace_sync = false;
    cfg->trace_path[0] = '\0';
    cfg->artifact_dir[0] = '\0';
    cfg->core_pattern_override[0] = '\0';
    cfg->artifact_pattern_count = 3u;
    copy_cstr(cfg->artifact_patterns[0], WUBU_OS_CORE_DUMP_PATTERN_MAX, "core");
    copy_cstr(cfg->artifact_patterns[1], WUBU_OS_CORE_DUMP_PATTERN_MAX, "core.*");
    copy_cstr(cfg->artifact_patterns[2], WUBU_OS_CORE_DUMP_PATTERN_MAX, "*.core");
}

int wubu_os_core_dump_validate_cfg(const WuBuOSCoreDumpCfg *cfg)
{
    if (!cfg) return WUBU_OS_CORE_DUMP_EINVAL;
    if (cfg->soft_limit > cfg->hard_limit) return WUBU_OS_CORE_DUMP_EINVAL;
    if (cfg->artifact_pattern_count > WUBU_OS_CORE_DUMP_PATTERNS_MAX) {
        return WUBU_OS_CORE_DUMP_EBOUND;
    }
    if (!memchr(cfg->trace_path, '\0', sizeof(cfg->trace_path))) {
        return WUBU_OS_CORE_DUMP_EINVAL;
    }
    if (!memchr(cfg->artifact_dir, '\0', sizeof(cfg->artifact_dir))) {
        return WUBU_OS_CORE_DUMP_EINVAL;
    }
    if (!memchr(cfg->core_pattern_override, '\0',
                sizeof(cfg->core_pattern_override))) {
        return WUBU_OS_CORE_DUMP_EINVAL;
    }
    if (cfg->trace_enabled && cfg->trace_path[0] == '\0') {
        return WUBU_OS_CORE_DUMP_ETRACE;
    }
    for (uint32_t i = 0; i < cfg->artifact_pattern_count; i++) {
        if (!memchr(cfg->artifact_patterns[i], '\0',
                    sizeof(cfg->artifact_patterns[i]))) {
            return WUBU_OS_CORE_DUMP_EINVAL;
        }
        if (cfg->artifact_patterns[i][0] == '\0') {
            return WUBU_OS_CORE_DUMP_EINVAL;
        }
    }
    return WUBU_OS_CORE_DUMP_OK;
}

/* ==========================================================================
 * Trace push / NDJSON
 * ========================================================================== */

static int trace_write_line(WuBuOSCoreDumpEngine *engine,
                            const WuBuOSCoreDumpDecision *d)
{
    if (!engine->cfg.trace_enabled || engine->trace_fd < 0) {
        return WUBU_OS_CORE_DUMP_OK;
    }
    char line[512];
    int n = snprintf(line, sizeof(line),
                     "{\"chain\":\"%016llx\",\"detail_hash\":%llu,"
                     "\"exit_code\":%d,\"kind\":\"%s\",\"pid\":%d,"
                     "\"reason\":\"%s\",\"seq\":%llu,\"signal\":%d,"
                     "\"verdict\":\"%s\"}\n",
                     (unsigned long long)d->chain,
                     (unsigned long long)d->detail_hash,
                     (int)d->exit_code,
                     wubu_os_core_dump_kind_name(d->kind),
                     (int)d->pid,
                     wubu_os_core_dump_reason_name(d->reason),
                     (unsigned long long)d->seq,
                     (int)d->term_signal,
                     wubu_os_core_dump_verdict_name(d->verdict));
    if (n < 0 || (size_t)n >= sizeof(line)) {
        return WUBU_OS_CORE_DUMP_ETRACE;
    }
    int rc = write_all(engine->trace_fd, line, (size_t)n);
    if (rc == WUBU_OS_CORE_DUMP_OK && engine->cfg.trace_sync) {
        if (fsync(engine->trace_fd) != 0) rc = WUBU_OS_CORE_DUMP_ETRACE;
    }
    return rc;
}

static void trace_push(WuBuOSCoreDumpEngine *engine,
                       WuBuOSCoreDumpDecision *d)
{
    engine->seq++;
    d->seq = engine->seq;
    d->chain = fnv64_chain_decision(engine->trace_hash, d);
    engine->trace_hash = d->chain;

    if (engine->trace_cap > 0u && engine->trace) {
        if (engine->trace_count < engine->trace_cap) {
            uint32_t pos = (engine->trace_head + engine->trace_count) %
                           engine->trace_cap;
            engine->trace[pos] = *d;
            engine->trace_count++;
        } else {
            engine->trace[engine->trace_head] = *d;
            engine->trace_head = (engine->trace_head + 1u) % engine->trace_cap;
            engine->stats.trace_dropped++;
        }
    }
    engine->stats.trace_records++;
    (void)trace_write_line(engine, d);
}

uint32_t wubu_os_core_dump_trace_count(const WuBuOSCoreDumpEngine *engine)
{
    if (!engine) return 0u;
    return engine->trace_count;
}

const WuBuOSCoreDumpDecision *wubu_os_core_dump_trace_get(
    const WuBuOSCoreDumpEngine *engine, uint32_t index)
{
    if (!engine || !engine->trace || engine->trace_cap == 0u) return NULL;
    if (index >= engine->trace_count) return NULL;
    uint32_t pos = (engine->trace_head + index) % engine->trace_cap;
    return &engine->trace[pos];
}

uint64_t wubu_os_core_dump_trace_digest(const WuBuOSCoreDumpEngine *engine)
{
    if (!engine) return 0u;
    return engine->trace_hash;
}

int wubu_os_core_dump_export_ndjson(const WuBuOSCoreDumpEngine *engine,
                                    FILE *fp)
{
    if (!engine || !fp) return WUBU_OS_CORE_DUMP_EINVAL;
    for (uint32_t i = 0; i < engine->trace_count; i++) {
        const WuBuOSCoreDumpDecision *d =
            wubu_os_core_dump_trace_get(engine, i);
        if (!d) break;
        int n = fprintf(fp,
                        "{\"chain\":\"%016llx\",\"detail_hash\":%llu,"
                        "\"exit_code\":%d,\"kind\":\"%s\",\"pid\":%d,"
                        "\"reason\":\"%s\",\"seq\":%llu,\"signal\":%d,"
                        "\"verdict\":\"%s\"}\n",
                        (unsigned long long)d->chain,
                        (unsigned long long)d->detail_hash,
                        (int)d->exit_code,
                        wubu_os_core_dump_kind_name(d->kind),
                        (int)d->pid,
                        wubu_os_core_dump_reason_name(d->reason),
                        (unsigned long long)d->seq,
                        (int)d->term_signal,
                        wubu_os_core_dump_verdict_name(d->verdict));
        if (n < 0) return WUBU_OS_CORE_DUMP_ETRACE;
    }
    if (fflush(fp) != 0) return WUBU_OS_CORE_DUMP_ETRACE;
    return WUBU_OS_CORE_DUMP_OK;
}

const WuBuOSCoreDumpStats *wubu_os_core_dump_stats(
    const WuBuOSCoreDumpEngine *engine)
{
    if (!engine) return NULL;
    return &engine->stats;
}

/* ==========================================================================
 * Engine lifecycle
 * ========================================================================== */

static void baseline_free(WuBuOSCoreDumpEngine *engine)
{
    if (engine->artifact_baseline) {
        for (uint32_t i = 0; i < engine->artifact_baseline_count; i++) {
            free(engine->artifact_baseline[i]);
        }
        free(engine->artifact_baseline);
    }
    engine->artifact_baseline = NULL;
    engine->artifact_baseline_count = 0u;
}

int wubu_os_core_dump_init(WuBuOSCoreDumpEngine *engine,
                           const WuBuOSCoreDumpCfg *cfg)
{
    if (!engine || !cfg) return WUBU_OS_CORE_DUMP_EINVAL;
    memset(engine, 0, sizeof(*engine));
    engine->trace_fd = -1;

    int rc = wubu_os_core_dump_validate_cfg(cfg);
    if (rc != WUBU_OS_CORE_DUMP_OK) return rc;
    engine->cfg = *cfg;

    engine->trace_cap = cfg->trace_capacity;
    if (engine->trace_cap > 0u) {
        engine->trace = (WuBuOSCoreDumpDecision *)calloc(
            engine->trace_cap, sizeof(*engine->trace));
        if (!engine->trace) {
            wubu_os_core_dump_destroy(engine);
            return WUBU_OS_CORE_DUMP_EBOUND;
        }
    }
    if (cfg->trace_enabled && cfg->trace_path[0] != '\0') {
        engine->trace_fd = open(cfg->trace_path,
                                O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (engine->trace_fd < 0) {
            wubu_os_core_dump_destroy(engine);
            return WUBU_OS_CORE_DUMP_ETRACE;
        }
    }
    engine->trace_hash = 1469598103934665603ULL;
    engine->seq = 0u;
    engine->ready = true;
    return WUBU_OS_CORE_DUMP_OK;
}

void wubu_os_core_dump_destroy(WuBuOSCoreDumpEngine *engine)
{
    if (!engine) return;
    if (engine->trace_fd >= 0) {
        (void)close(engine->trace_fd);
        engine->trace_fd = -1;
    }
    free(engine->trace);
    engine->trace = NULL;
    baseline_free(engine);
    memset(engine, 0, sizeof(*engine));
    engine->trace_fd = -1;
}

/* ==========================================================================
 * Core pattern + launch decision
 * ========================================================================== */

static int read_core_pattern(const WuBuOSCoreDumpCfg *cfg, char *buf,
                             size_t cap)
{
    if (cap == 0u) return WUBU_OS_CORE_DUMP_EINVAL;
    buf[0] = '\0';
    if (cfg->core_pattern_override[0] != '\0') {
        copy_cstr(buf, cap, cfg->core_pattern_override);
        return WUBU_OS_CORE_DUMP_OK;
    }
    FILE *fp = fopen("/proc/sys/kernel/core_pattern", "r");
    if (!fp) return WUBU_OS_CORE_DUMP_EIO;
    if (!fgets(buf, (int)cap, fp)) {
        (void)fclose(fp);
        return WUBU_OS_CORE_DUMP_EIO;
    }
    (void)fclose(fp);
    size_t n = strlen(buf);
    while (n > 0u && (buf[n - 1u] == '\n' || buf[n - 1u] == '\r')) {
        buf[--n] = '\0';
    }
    return WUBU_OS_CORE_DUMP_OK;
}

int wubu_os_core_dump_check_launch(WuBuOSCoreDumpEngine *engine,
                                   WuBuOSCoreDumpDecision *out)
{
    if (!engine || !engine->ready) return WUBU_OS_CORE_DUMP_EINVAL;

    WuBuOSCoreDumpDecision d;
    memset(&d, 0, sizeof(d));
    d.kind = WUBU_OS_CORE_DUMP_KIND_LAUNCH;
    d.verdict = WUBU_OS_CORE_DUMP_VERDICT_DENY;

    const WuBuOSCoreDumpCfg *cfg = &engine->cfg;
    bool enabled = false;
    if (!cfg->enforce_disable) {
        enabled = true;
        d.reason = WUBU_OS_CORE_DUMP_REASON_DISABLED_BY_POLICY;
    } else if (cfg->soft_limit != 0u || cfg->hard_limit != 0u) {
        enabled = true;
        d.reason = WUBU_OS_CORE_DUMP_REASON_NONZERO_LIMIT;
    } else if (!cfg->apply_before_exec) {
        enabled = true;
        d.reason = WUBU_OS_CORE_DUMP_REASON_HOOK_DISABLED;
    } else {
        struct rlimit rl;
        if (getrlimit(RLIMIT_CORE, &rl) != 0) {
            enabled = true;
            d.reason = WUBU_OS_CORE_DUMP_REASON_RLIMIT_UNREADABLE;
        } else {
            char pattern[WUBU_OS_CORE_DUMP_PATH_MAX];
            if (read_core_pattern(cfg, pattern, sizeof(pattern)) !=
                WUBU_OS_CORE_DUMP_OK) {
                enabled = true;
                d.reason = WUBU_OS_CORE_DUMP_REASON_CORE_PATTERN_UNREADABLE;
            } else if (pattern[0] == '|') {
                /* A piped core_pattern ignores RLIMIT_CORE: the kernel hands
                 * the dump to a user-space collector regardless of the limit. */
                enabled = true;
                d.reason = WUBU_OS_CORE_DUMP_REASON_CORE_PATTERN_PIPE;
            } else {
                d.verdict = WUBU_OS_CORE_DUMP_VERDICT_ALLOW;
                d.reason = WUBU_OS_CORE_DUMP_REASON_LAUNCH_OK;
            }
        }
    }

    engine->stats.launch_attempts++;
    if (enabled) {
        engine->stats.dump_enabled_attempts++;
        engine->stats.launch_rejected++;
        engine->stats.dump_enabled_rejected++;
        if (d.reason == WUBU_OS_CORE_DUMP_REASON_CORE_PATTERN_PIPE) {
            engine->stats.pipe_handler_rejected++;
        }
        if (d.verdict == WUBU_OS_CORE_DUMP_VERDICT_ALLOW) {
            /* Unreachable by construction: keep the invariant observable. */
            engine->stats.dump_enabled_accept_count++;
        }
    } else {
        engine->stats.launch_accepted++;
    }

    trace_push(engine, &d);
    if (out) *out = d;
    if (d.verdict != WUBU_OS_CORE_DUMP_VERDICT_ALLOW) {
        return WUBU_OS_CORE_DUMP_ELAUNCH;
    }
    return WUBU_OS_CORE_DUMP_OK;
}

/* ==========================================================================
 * Child pre-exec hook
 * ========================================================================== */

int wubu_os_core_dump_child_apply(const WuBuOSCoreDumpCfg *cfg)
{
    if (!cfg) return WUBU_OS_CORE_DUMP_EINVAL;
    if (!cfg->enforce_disable || !cfg->apply_before_exec) {
        return WUBU_OS_CORE_DUMP_ELAUNCH;
    }
    if (cfg->soft_limit != 0u || cfg->hard_limit != 0u) {
        return WUBU_OS_CORE_DUMP_ELAUNCH;
    }

    struct rlimit rl;
    rl.rlim_cur = (rlim_t)cfg->soft_limit;
    rl.rlim_max = (rlim_t)cfg->hard_limit;
    if (setrlimit(RLIMIT_CORE, &rl) != 0) {
        return WUBU_OS_CORE_DUMP_EAPPLY;
    }
    struct rlimit readback;
    if (getrlimit(RLIMIT_CORE, &readback) != 0) {
        return WUBU_OS_CORE_DUMP_EVERIFY;
    }
    if (readback.rlim_cur != 0 || readback.rlim_max != 0) {
        return WUBU_OS_CORE_DUMP_EVERIFY;
    }
#ifdef __linux__
    if (cfg->harden_dumpable) {
        if (prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0) {
            return WUBU_OS_CORE_DUMP_EAPPLY;
        }
        if (prctl(PR_GET_DUMPABLE, 0, 0, 0, 0) != 0) {
            return WUBU_OS_CORE_DUMP_EVERIFY;
        }
    }
#endif
    return WUBU_OS_CORE_DUMP_OK;
}

/* ==========================================================================
 * Dump artifact baseline + post-launch check
 * ========================================================================== */

static bool name_matches_artifact(const WuBuOSCoreDumpCfg *cfg,
                                  const char *name)
{
    for (uint32_t i = 0; i < cfg->artifact_pattern_count; i++) {
        if (fnmatch(cfg->artifact_patterns[i], name, 0) == 0) return true;
    }
    return false;
}

static const char *artifact_dir_of(const WuBuOSCoreDumpEngine *engine)
{
    if (engine->cfg.artifact_dir[0] != '\0') {
        return engine->cfg.artifact_dir;
    }
    return ".";
}

/* A relative core_pattern is resolved against the crashing process's cwd.
 * When the caller gives spawn() a cwd and leaves artifact_dir empty, the
 * effective artifact directory is that child cwd, not the parent's ".". */
static const char *spawn_artifact_dir_of(const WuBuOSCoreDumpEngine *engine,
                                         const char *cwd)
{
    if (engine->cfg.artifact_dir[0] != '\0') {
        return engine->cfg.artifact_dir;
    }
    if (cwd && cwd[0] != '\0') {
        return cwd;
    }
    return ".";
}

static bool baseline_contains(const WuBuOSCoreDumpEngine *engine,
                              const char *name)
{
    for (uint32_t i = 0; i < engine->artifact_baseline_count; i++) {
        if (strcmp(engine->artifact_baseline[i], name) == 0) return true;
    }
    return false;
}

static int baseline_push(WuBuOSCoreDumpEngine *engine, const char *name)
{
    char **grown = (char **)realloc(
        engine->artifact_baseline,
        (size_t)(engine->artifact_baseline_count + 1u) * sizeof(char *));
    if (!grown) return WUBU_OS_CORE_DUMP_EBOUND;
    engine->artifact_baseline = grown;
    size_t n = strlen(name) + 1u;
    char *copy = (char *)malloc(n);
    if (!copy) return WUBU_OS_CORE_DUMP_EBOUND;
    memcpy(copy, name, n);
    engine->artifact_baseline[engine->artifact_baseline_count++] = copy;
    return WUBU_OS_CORE_DUMP_OK;
}

static int snapshot_artifacts_in_dir(WuBuOSCoreDumpEngine *engine,
                                     const char *dir_path)
{
    baseline_free(engine);

    DIR *dir = opendir(dir_path);
    if (!dir) return WUBU_OS_CORE_DUMP_EIO;
    struct dirent *ent;
    int rc = WUBU_OS_CORE_DUMP_OK;
    while ((ent = readdir(dir)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
            continue;
        }
        if (!name_matches_artifact(&engine->cfg, ent->d_name)) continue;
        rc = baseline_push(engine, ent->d_name);
        if (rc != WUBU_OS_CORE_DUMP_OK) break;
    }
    (void)closedir(dir);
    if (rc != WUBU_OS_CORE_DUMP_OK) baseline_free(engine);
    return rc;
}

int wubu_os_core_dump_snapshot_artifacts(WuBuOSCoreDumpEngine *engine)
{
    if (!engine || !engine->ready) return WUBU_OS_CORE_DUMP_EINVAL;
    return snapshot_artifacts_in_dir(engine, artifact_dir_of(engine));
}

static int scan_new_artifacts(WuBuOSCoreDumpEngine *engine, const char *dir_path,
                              char *found, size_t found_cap, uint32_t *count)
{
    *count = 0u;
    if (found && found_cap > 0u) found[0] = '\0';

    DIR *dir = opendir(dir_path);
    if (!dir) return WUBU_OS_CORE_DUMP_EIO;
    struct dirent *ent;
    int rc = WUBU_OS_CORE_DUMP_OK;
    while ((ent = readdir(dir)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
            continue;
        }
        if (!name_matches_artifact(&engine->cfg, ent->d_name)) continue;
        if (baseline_contains(engine, ent->d_name)) continue;
        if (*count == 0u && found && found_cap > 0u) {
            copy_cstr(found, found_cap, ent->d_name);
        }
        (*count)++;
    }
    (void)closedir(dir);
    return rc;
}

static int check_artifacts_in_dir(WuBuOSCoreDumpEngine *engine,
                                  const char *dir_path,
                                  WuBuOSCoreDumpDecision *out,
                                  char *artifact_name,
                                  size_t artifact_name_cap,
                                  uint32_t *new_artifact_count)
{
    if (artifact_name && artifact_name_cap > 0u) artifact_name[0] = '\0';
    if (new_artifact_count) *new_artifact_count = 0u;

    WuBuOSCoreDumpDecision d;
    memset(&d, 0, sizeof(d));
    d.kind = WUBU_OS_CORE_DUMP_KIND_ARTIFACT;
    d.verdict = WUBU_OS_CORE_DUMP_VERDICT_DENY;

    engine->stats.artifact_checks++;

    char found[WUBU_OS_CORE_DUMP_NAME_MAX];
    found[0] = '\0';
    uint32_t count = 0u;
    int rc = scan_new_artifacts(engine, dir_path, found, sizeof(found), &count);
    if (rc != WUBU_OS_CORE_DUMP_OK) {
        d.reason = WUBU_OS_CORE_DUMP_REASON_ARTIFACT_UNREADABLE;
        engine->stats.artifact_rejections++;
        trace_push(engine, &d);
        if (out) *out = d;
        return WUBU_OS_CORE_DUMP_EIO;
    }
    if (count > 0u) {
        d.reason = WUBU_OS_CORE_DUMP_REASON_ARTIFACT_FOUND;
        d.detail_hash = fnv64_string(found);
        engine->stats.artifact_rejections++;
        trace_push(engine, &d);
        if (out) *out = d;
        if (artifact_name && artifact_name_cap > 0u) {
            copy_cstr(artifact_name, artifact_name_cap, found);
        }
        if (new_artifact_count) *new_artifact_count = count;
        return WUBU_OS_CORE_DUMP_EARTIFACT;
    }
    d.verdict = WUBU_OS_CORE_DUMP_VERDICT_ALLOW;
    d.reason = WUBU_OS_CORE_DUMP_REASON_ARTIFACT_NONE;
    trace_push(engine, &d);
    if (out) *out = d;
    return WUBU_OS_CORE_DUMP_OK;
}

int wubu_os_core_dump_check_artifacts(WuBuOSCoreDumpEngine *engine,
                                      WuBuOSCoreDumpDecision *out,
                                      char *artifact_name,
                                      size_t artifact_name_cap,
                                      uint32_t *new_artifact_count)
{
    if (!engine || !engine->ready) return WUBU_OS_CORE_DUMP_EINVAL;
    return check_artifacts_in_dir(engine, artifact_dir_of(engine), out,
                                  artifact_name, artifact_name_cap,
                                  new_artifact_count);
}

/* ==========================================================================
 * Spawn helper: launch check -> child hook -> execve -> artifact check
 * ========================================================================== */

int wubu_os_core_dump_spawn(WuBuOSCoreDumpEngine *engine,
                            char *const argv[],
                            char *const envp[],
                            const char *cwd,
                            WuBuOSCoreDumpSpawnResult *out)
{
    if (!engine || !engine->ready || !argv || !argv[0] || !out) {
        return WUBU_OS_CORE_DUMP_EINVAL;
    }
    memset(out, 0, sizeof(*out));

    int rc = wubu_os_core_dump_check_launch(engine, NULL);
    out->launch_rc = rc;
    if (rc != WUBU_OS_CORE_DUMP_OK) return rc;

    const char *artifact_dir = spawn_artifact_dir_of(engine, cwd);
    rc = snapshot_artifacts_in_dir(engine, artifact_dir);
    if (rc != WUBU_OS_CORE_DUMP_OK) return rc;

    pid_t pid = fork();
    if (pid < 0) return WUBU_OS_CORE_DUMP_ECHILD;
    if (pid == 0) {
        if (cwd && chdir(cwd) != 0) {
            _exit(WUBU_OS_CORE_DUMP_CHILD_CHDIR_EXIT);
        }
        if (wubu_os_core_dump_child_apply(&engine->cfg) !=
            WUBU_OS_CORE_DUMP_OK) {
            _exit(WUBU_OS_CORE_DUMP_CHILD_APPLY_EXIT);
        }
        extern char **environ;
        execve(argv[0], argv, envp ? envp : environ);
        _exit(WUBU_OS_CORE_DUMP_CHILD_EXEC_EXIT);
    }
    out->pid = pid;

    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            return WUBU_OS_CORE_DUMP_ECHILD;
        }
    }
    if (WIFEXITED(status)) out->exit_code = WEXITSTATUS(status);
    if (WIFSIGNALED(status)) out->term_signal = WTERMSIG(status);
    out->core_dumped = WCOREDUMP(status);

    engine->stats.child_apply_attempts++;
    WuBuOSCoreDumpDecision cd;
    memset(&cd, 0, sizeof(cd));
    cd.kind = WUBU_OS_CORE_DUMP_KIND_CHILD_APPLY;
    cd.pid = (int32_t)pid;
    cd.exit_code = out->exit_code;
    cd.term_signal = out->term_signal;
    if (out->exit_code == WUBU_OS_CORE_DUMP_CHILD_APPLY_EXIT) {
        cd.verdict = WUBU_OS_CORE_DUMP_VERDICT_DENY;
        cd.reason = WUBU_OS_CORE_DUMP_REASON_CHILD_APPLY_FAILED;
        engine->stats.child_apply_failures++;
    } else {
        cd.verdict = WUBU_OS_CORE_DUMP_VERDICT_ALLOW;
        cd.reason = WUBU_OS_CORE_DUMP_REASON_CHILD_APPLIED;
    }
    trace_push(engine, &cd);

    if (out->term_signal != 0) {
        engine->stats.crashing_children++;
        if (out->core_dumped) {
            engine->stats.crashing_children_with_core++;
        }
    }

    WuBuOSCoreDumpDecision ad;
    uint32_t new_count = 0u;
    rc = check_artifacts_in_dir(engine, artifact_dir, &ad,
                                out->artifact_name,
                                sizeof(out->artifact_name), &new_count);
    out->artifact_rc = rc;
    out->new_artifact_count = new_count;
    if (out->core_dumped) {
        WuBuOSCoreDumpDecision kd;
        memset(&kd, 0, sizeof(kd));
        kd.kind = WUBU_OS_CORE_DUMP_KIND_ARTIFACT;
        kd.verdict = WUBU_OS_CORE_DUMP_VERDICT_DENY;
        kd.reason = WUBU_OS_CORE_DUMP_REASON_CHILD_CORE_REPORTED;
        kd.pid = (int32_t)pid;
        kd.term_signal = out->term_signal;
        trace_push(engine, &kd);
        return WUBU_OS_CORE_DUMP_ECORE;
    }
    if (rc != WUBU_OS_CORE_DUMP_OK) return WUBU_OS_CORE_DUMP_EARTIFACT;
    return WUBU_OS_CORE_DUMP_OK;
}
