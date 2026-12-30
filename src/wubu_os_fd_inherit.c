/*
 * wubu_os_fd_inherit.c -- Descriptor-inheritance control for WuBuOS launches.
 *
 * The module compiles an explicit pass list into an immutable plan, closes
 * every descriptor that is not in that pass list before execve(), and aborts
 * the launch (fail closed) if a forbidden descriptor cannot be closed or a
 * pass-list entry would cross a task ownership boundary.
 *
 * Nothing about the launching environment is hardcoded: pass-list bounds,
 * scan bounds, trace capacity, task identity, journal path and optional test
 * hooks all come from WuBuOSFdInheritCfg.
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "wubu_os_fd_inherit.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* Small helpers                                                             */
/* ------------------------------------------------------------------------- */

static uint64_t mix_u64(uint64_t h, uint64_t v)
{
    for (uint32_t i = 0u; i < 8u; i++) {
        h ^= (uint64_t)((v >> (i * 8u)) & 0xFFu);
        h *= 1099511628211ull;
    }
    return h;
}

static uint64_t mix_bytes(uint64_t h, const void *data, size_t len)
{
    const unsigned char *p = (const unsigned char *)data;
    for (size_t i = 0u; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static uint32_t fd_to_u32(int fd)
{
    return (uint32_t)fd;
}

static int cmp_pass(const void *a, const void *b)
{
    const WuBuOSFdPassEntry *pa = (const WuBuOSFdPassEntry *)a;
    const WuBuOSFdPassEntry *pb = (const WuBuOSFdPassEntry *)b;
    if (pa->fd < pb->fd) return -1;
    if (pa->fd > pb->fd) return 1;
    return 0;
}

static int cmp_decision(const void *a, const void *b)
{
    const WuBuOSFdInheritDecision *da = (const WuBuOSFdInheritDecision *)a;
    const WuBuOSFdInheritDecision *db = (const WuBuOSFdInheritDecision *)b;
    if (da->fd < db->fd) return -1;
    if (da->fd > db->fd) return 1;
    return 0;
}

static int fd_probe(int fd, const WuBuOSFdInheritCfg *cfg)
{
    if (cfg->probe_hook) return cfg->probe_hook(fd, cfg->hook_ctx);
    int fl = fcntl(fd, F_GETFD);
    if (fl < 0) return (errno == EBADF) ? 0 : -1;
    return 1;
}

static int fd_close_now(int fd, const WuBuOSFdInheritCfg *cfg)
{
    if (cfg->close_hook) return cfg->close_hook(fd, cfg->hook_ctx);
    return (close(fd) == 0) ? 0 : -1;
}

static void clear_cloexec(int fd)
{
    int fl = fcntl(fd, F_GETFD);
    if (fl >= 0 && (fl & FD_CLOEXEC) != 0) {
        (void)fcntl(fd, F_SETFD, fl & ~FD_CLOEXEC);
    }
}

/* ------------------------------------------------------------------------- */
/* Names                                                                     */
/* ------------------------------------------------------------------------- */

const char *wubu_os_fd_inherit_action_name(uint8_t action)
{
    switch (action) {
    case WUBU_OS_FD_ACTION_CLOSE: return "close";
    case WUBU_OS_FD_ACTION_ALLOW: return "allow";
    case WUBU_OS_FD_ACTION_DENY:  return "deny";
    default: return "unknown";
    }
}

const char *wubu_os_fd_inherit_reason_name(uint8_t reason)
{
    switch (reason) {
    case WUBU_OS_FD_INHERIT_REASON_PASSED:       return "passed";
    case WUBU_OS_FD_INHERIT_REASON_UNLISTED:     return "unlisted";
    case WUBU_OS_FD_INHERIT_REASON_CROSS_TASK:   return "cross_task";
    case WUBU_OS_FD_INHERIT_REASON_CLOSE_FAILED: return "close_failed";
    case WUBU_OS_FD_INHERIT_REASON_LEAK:         return "leak";
    case WUBU_OS_FD_INHERIT_REASON_INVALID:      return "invalid";
    default: return "unknown";
    }
}

const char *wubu_os_fd_inherit_stage_name(uint8_t stage)
{
    switch (stage) {
    case WUBU_OS_FD_STAGE_PLAN:    return "plan";
    case WUBU_OS_FD_STAGE_ENFORCE: return "enforce";
    case WUBU_OS_FD_STAGE_VERIFY:  return "verify";
    case WUBU_OS_FD_STAGE_SPAWN:   return "spawn";
    default: return "unknown";
    }
}

/* ------------------------------------------------------------------------- */
/* Config                                                                    */
/* ------------------------------------------------------------------------- */

void wubu_os_fd_inherit_default_cfg(WuBuOSFdInheritCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_pass_fds = 16u;
    cfg->trace_capacity = 64u;
    cfg->max_scan_fds = 1024u;
    cfg->task_id = 0u;
    cfg->journal_enabled = false;
    cfg->sync_on_write = false;
    cfg->close_hook = NULL;
    cfg->probe_hook = NULL;
    cfg->hook_ctx = NULL;
}

int wubu_os_fd_inherit_validate_cfg(const WuBuOSFdInheritCfg *cfg)
{
    if (!cfg) return WUBU_OS_FD_INHERIT_EINVAL;
    if (cfg->max_pass_fds == 0u) return WUBU_OS_FD_INHERIT_EINVAL;
    if (cfg->trace_capacity == 0u) return WUBU_OS_FD_INHERIT_EINVAL;
    if (cfg->max_scan_fds == 0u) return WUBU_OS_FD_INHERIT_EINVAL;
    if (cfg->journal_enabled && cfg->journal_path[0] == '\0') {
        return WUBU_OS_FD_INHERIT_EJOURNAL;
    }
    return WUBU_OS_FD_INHERIT_OK;
}

/* ------------------------------------------------------------------------- */
/* Decision trace (bounded ring + chained digest + optional NDJSON journal)  */
/* ------------------------------------------------------------------------- */

static uint64_t digest_trace_record(uint64_t h,
                                    const WuBuOSFdInheritTrace *rec)
{
    h = mix_u64(h, rec->seq);
    h = mix_u64(h, (uint64_t)rec->fd);
    h = mix_u64(h, (uint64_t)rec->owner_task);
    h = mix_u64(h, (uint64_t)rec->stage);
    h = mix_u64(h, (uint64_t)rec->action);
    h = mix_u64(h, (uint64_t)rec->reason);
    return h;
}

static void trace_append(WuBuOSFdInheritEngine *engine, uint32_t fd,
                         uint32_t owner_task, uint8_t stage, uint8_t action,
                         uint8_t reason)
{
    if (!engine || !engine->trace || engine->trace_cap == 0u) return;
    WuBuOSFdInheritTrace rec;
    memset(&rec, 0, sizeof(rec));
    rec.seq = engine->seq++;
    rec.fd = fd;
    rec.owner_task = owner_task;
    rec.stage = stage;
    rec.action = action;
    rec.reason = reason;

    engine->chain_digest = digest_trace_record(engine->chain_digest, &rec);

    engine->trace[engine->trace_head] = rec;
    engine->trace_head = (engine->trace_head + 1u) % engine->trace_cap;
    if (engine->trace_count < engine->trace_cap) {
        engine->trace_count++;
    } else {
        engine->stats.journal_dropped++;
    }

    if (engine->journal_fd >= 0) {
        char line[256];
        int n = snprintf(line, sizeof(line),
                         "{\"seq\":%llu,\"fd\":%u,\"owner\":%u,"
                         "\"stage\":\"%s\",\"action\":\"%s\","
                         "\"reason\":\"%s\",\"chain\":\"%016llx\"}\n",
                         (unsigned long long)rec.seq, rec.fd,
                         rec.owner_task, wubu_os_fd_inherit_stage_name(stage),
                         wubu_os_fd_inherit_action_name(action),
                         wubu_os_fd_inherit_reason_name(reason),
                         (unsigned long long)engine->chain_digest);
        if (n > 0 && (size_t)n < sizeof(line)) {
            ssize_t written = write(engine->journal_fd, line, (size_t)n);
            if (written == (ssize_t)n) {
                engine->stats.journal_records++;
                if (engine->cfg.sync_on_write) {
                    (void)fsync(engine->journal_fd);
                }
            } else {
                engine->stats.journal_write_failures++;
            }
        } else {
            engine->stats.journal_write_failures++;
        }
    }
}

const WuBuOSFdInheritTrace *wubu_os_fd_inherit_trace_get(
    const WuBuOSFdInheritEngine *engine, uint32_t index)
{
    if (!engine || !engine->trace || engine->trace_cap == 0u) return NULL;
    if (index >= engine->trace_count) return NULL;
    uint32_t start = (engine->trace_count < engine->trace_cap)
                         ? 0u : engine->trace_head;
    uint32_t pos = (start + index) % engine->trace_cap;
    return &engine->trace[pos];
}

uint32_t wubu_os_fd_inherit_trace_count(const WuBuOSFdInheritEngine *engine)
{
    return engine ? engine->trace_count : 0u;
}

uint64_t wubu_os_fd_inherit_trace_digest(const WuBuOSFdInheritEngine *engine)
{
    return engine ? engine->chain_digest : 0u;
}

/* ------------------------------------------------------------------------- */
/* Engine lifecycle                                                          */
/* ------------------------------------------------------------------------- */

int wubu_os_fd_inherit_engine_init(WuBuOSFdInheritEngine *engine,
                                   const WuBuOSFdInheritCfg *cfg)
{
    if (!engine || !cfg) return WUBU_OS_FD_INHERIT_EINVAL;
    memset(engine, 0, sizeof(*engine));
    engine->journal_fd = -1;
    int rc = wubu_os_fd_inherit_validate_cfg(cfg);
    if (rc != WUBU_OS_FD_INHERIT_OK) return rc;

    engine->cfg = *cfg;
    engine->trace = (WuBuOSFdInheritTrace *)calloc(cfg->trace_capacity,
                                                   sizeof(*engine->trace));
    if (!engine->trace) return WUBU_OS_FD_INHERIT_ESYS;
    engine->trace_cap = cfg->trace_capacity;
    engine->trace_count = 0u;
    engine->trace_head = 0u;

    if (cfg->journal_enabled && cfg->journal_path[0] != '\0') {
        int flags = O_WRONLY | O_CREAT | O_APPEND;
#ifdef O_CLOEXEC
        flags |= O_CLOEXEC;
#endif
        int fd = open(cfg->journal_path, flags, 0600);
        if (fd < 0) {
            free(engine->trace);
            memset(engine, 0, sizeof(*engine));
            engine->journal_fd = -1;
            return WUBU_OS_FD_INHERIT_EJOURNAL;
        }
        engine->journal_fd = fd;
    }
    engine->ready = true;
    return WUBU_OS_FD_INHERIT_OK;
}

void wubu_os_fd_inherit_engine_destroy(WuBuOSFdInheritEngine *engine)
{
    if (!engine) return;
    if (engine->journal_fd >= 0) {
        (void)close(engine->journal_fd);
        engine->journal_fd = -1;
    }
    free(engine->trace);
    engine->trace = NULL;
    engine->trace_count = 0u;
    engine->trace_head = 0u;
    engine->trace_cap = 0u;
    engine->ready = false;
}

void wubu_os_fd_inherit_stats(const WuBuOSFdInheritEngine *engine,
                              WuBuOSFdInheritStats *out)
{
    if (!out) return;
    if (!engine) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = engine->stats;
    out->chain_digest = engine->chain_digest;
}

/* ------------------------------------------------------------------------- */
/* Plan compilation                                                          */
/* ------------------------------------------------------------------------- */

void wubu_os_fd_inherit_plan_free(WuBuOSFdInheritPlan *plan)
{
    if (!plan) return;
    free(plan->pass);
    free(plan->decisions);
    memset(plan, 0, sizeof(*plan));
}

static uint64_t digest_plan(const WuBuOSFdInheritPlan *plan)
{
    uint64_t h = 1469598103934665603ull;
    h = mix_u64(h, (uint64_t)plan->task_id);
    h = mix_u64(h, (uint64_t)plan->inventory_count);
    h = mix_u64(h, (uint64_t)plan->decision_count);
    h = mix_u64(h, (uint64_t)plan->pass_count);
    h = mix_u64(h, (uint64_t)plan->allowed_count);
    h = mix_u64(h, (uint64_t)plan->close_count);
    for (uint32_t i = 0u; i < plan->pass_count; i++) {
        h = mix_u64(h, (uint64_t)(uint32_t)plan->pass[i].fd);
        h = mix_u64(h, (uint64_t)plan->pass[i].owner_task);
        h = mix_bytes(h, plan->pass[i].label, strlen(plan->pass[i].label));
    }
    for (uint32_t i = 0u; i < plan->decision_count; i++) {
        h = mix_u64(h, (uint64_t)plan->decisions[i].fd);
        h = mix_u64(h, (uint64_t)plan->decisions[i].owner_task);
        h = mix_u64(h, (uint64_t)plan->decisions[i].action);
        h = mix_u64(h, (uint64_t)plan->decisions[i].reason);
    }
    return h;
}

static const WuBuOSFdInheritDecision *plan_find_decision(
    const WuBuOSFdInheritPlan *plan, int fd)
{
    uint32_t lo = 0u;
    uint32_t hi = plan->decision_count;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        int cur = (int)plan->decisions[mid].fd;
        if (cur == fd) return &plan->decisions[mid];
        if (cur < fd) lo = mid + 1u;
        else hi = mid;
    }
    return NULL;
}

int wubu_os_fd_inherit_plan_compile(WuBuOSFdInheritEngine *engine,
                                    const WuBuOSFdInheritSpec *spec,
                                    WuBuOSFdInheritPlan *out)
{
    if (!engine || !engine->ready || !spec || !out) {
        return WUBU_OS_FD_INHERIT_EINVAL;
    }
    memset(out, 0, sizeof(*out));
    const WuBuOSFdInheritCfg *cfg = &engine->cfg;
    engine->stats.checks++;

    if (spec->task_id != cfg->task_id) {
        engine->stats.fail_closed++;
        trace_append(engine, UINT32_MAX, spec->task_id,
                     WUBU_OS_FD_STAGE_PLAN, WUBU_OS_FD_ACTION_DENY,
                     WUBU_OS_FD_INHERIT_REASON_INVALID);
        return WUBU_OS_FD_INHERIT_EDENIED;
    }
    if (spec->pass_count > cfg->max_pass_fds) {
        engine->stats.fail_closed++;
        trace_append(engine, UINT32_MAX, spec->task_id,
                     WUBU_OS_FD_STAGE_PLAN, WUBU_OS_FD_ACTION_DENY,
                     WUBU_OS_FD_INHERIT_REASON_INVALID);
        return WUBU_OS_FD_INHERIT_EBOUND;
    }
    if (spec->pass_count > 0u && !spec->pass) {
        return WUBU_OS_FD_INHERIT_EINVAL;
    }
    if (spec->open_count > 0u && !spec->open) {
        return WUBU_OS_FD_INHERIT_EINVAL;
    }

    out->task_id = spec->task_id;
    out->pass_count = spec->pass_count;
    out->inventory_count = spec->open_count;

    if (spec->pass_count > 0u) {
        out->pass = (WuBuOSFdPassEntry *)calloc(spec->pass_count,
                                                sizeof(*out->pass));
        if (!out->pass) return WUBU_OS_FD_INHERIT_ESYS;
        memcpy(out->pass, spec->pass,
               (size_t)spec->pass_count * sizeof(*out->pass));
    }

    /* Validate pass entries: valid descriptor, same-task ownership, no
     * duplicates, and present in the inventory snapshot when one was given. */
    for (uint32_t i = 0u; i < spec->pass_count; i++) {
        const WuBuOSFdPassEntry *p = &spec->pass[i];
        if (p->fd < 0) {
            wubu_os_fd_inherit_plan_free(out);
            return WUBU_OS_FD_INHERIT_EINVAL;
        }
        if (p->owner_task != spec->task_id) {
            engine->stats.cross_task_attempts++;
            engine->stats.fail_closed++;
            trace_append(engine, fd_to_u32(p->fd), p->owner_task,
                         WUBU_OS_FD_STAGE_PLAN, WUBU_OS_FD_ACTION_DENY,
                         WUBU_OS_FD_INHERIT_REASON_CROSS_TASK);
            wubu_os_fd_inherit_plan_free(out);
            return WUBU_OS_FD_INHERIT_EDENIED;
        }
        for (uint32_t j = 0u; j < i; j++) {
            if (spec->pass[j].fd == p->fd) {
                wubu_os_fd_inherit_plan_free(out);
                return WUBU_OS_FD_INHERIT_EDUP;
            }
        }
        if (spec->open_count > 0u) {
            bool found = false;
            for (uint32_t k = 0u; k < spec->open_count; k++) {
                if (spec->open[k].fd != p->fd) continue;
                found = true;
                if (spec->open[k].owner_task != spec->task_id) {
                    engine->stats.cross_task_attempts++;
                    engine->stats.fail_closed++;
                    trace_append(engine, fd_to_u32(p->fd),
                                 spec->open[k].owner_task,
                                 WUBU_OS_FD_STAGE_PLAN, WUBU_OS_FD_ACTION_DENY,
                                 WUBU_OS_FD_INHERIT_REASON_CROSS_TASK);
                    wubu_os_fd_inherit_plan_free(out);
                    return WUBU_OS_FD_INHERIT_EDENIED;
                }
                break;
            }
            if (!found) {
                engine->stats.fail_closed++;
                trace_append(engine, fd_to_u32(p->fd), p->owner_task,
                             WUBU_OS_FD_STAGE_PLAN, WUBU_OS_FD_ACTION_DENY,
                             WUBU_OS_FD_INHERIT_REASON_INVALID);
                wubu_os_fd_inherit_plan_free(out);
                return WUBU_OS_FD_INHERIT_EMISSING;
            }
        }
    }
    if (spec->pass_count > 1u) {
        qsort(out->pass, spec->pass_count, sizeof(*out->pass), cmp_pass);
    }

    if (spec->open_count > 0u) {
        out->decisions = (WuBuOSFdInheritDecision *)calloc(
            spec->open_count, sizeof(*out->decisions));
        if (!out->decisions) {
            wubu_os_fd_inherit_plan_free(out);
            return WUBU_OS_FD_INHERIT_ESYS;
        }
        for (uint32_t k = 0u; k < spec->open_count; k++) {
            const WuBuOSFdOpenEntry *o = &spec->open[k];
            if (o->fd < 0) {
                wubu_os_fd_inherit_plan_free(out);
                return WUBU_OS_FD_INHERIT_EINVAL;
            }
            WuBuOSFdInheritDecision d;
            memset(&d, 0, sizeof(d));
            d.fd = fd_to_u32(o->fd);
            d.owner_task = o->owner_task;
            bool in_pass = false;
            for (uint32_t i = 0u; i < spec->pass_count; i++) {
                if (out->pass[i].fd == o->fd) { in_pass = true; break; }
            }
            if (in_pass) {
                d.action = WUBU_OS_FD_ACTION_ALLOW;
                d.reason = WUBU_OS_FD_INHERIT_REASON_PASSED;
                out->allowed_count++;
                engine->stats.allowed++;
            } else {
                d.action = WUBU_OS_FD_ACTION_CLOSE;
                d.reason = (o->owner_task != spec->task_id)
                               ? WUBU_OS_FD_INHERIT_REASON_CROSS_TASK
                               : WUBU_OS_FD_INHERIT_REASON_UNLISTED;
                out->close_count++;
                engine->stats.forbidden_attempts++;
                if (o->owner_task != spec->task_id) {
                    engine->stats.cross_task_attempts++;
                }
            }
            out->decisions[k] = d;
        }
        out->decision_count = spec->open_count;
        if (out->decision_count > 1u) {
            qsort(out->decisions, out->decision_count,
                  sizeof(*out->decisions), cmp_decision);
        }
    } else {
        out->allowed_count = spec->pass_count;
    }

    out->digest = digest_plan(out);
    for (uint32_t i = 0u; i < out->decision_count; i++) {
        trace_append(engine, out->decisions[i].fd,
                     out->decisions[i].owner_task, WUBU_OS_FD_STAGE_PLAN,
                     out->decisions[i].action, out->decisions[i].reason);
    }
    out->compiled = true;
    return WUBU_OS_FD_INHERIT_OK;
}

bool wubu_os_fd_inherit_plan_allows(const WuBuOSFdInheritPlan *plan, int fd)
{
    if (!plan || !plan->compiled || !plan->pass) return false;
    uint32_t lo = 0u;
    uint32_t hi = plan->pass_count;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        int cur = plan->pass[mid].fd;
        if (cur == fd) return true;
        if (cur < fd) lo = mid + 1u;
        else hi = mid;
    }
    return false;
}

/* ------------------------------------------------------------------------- */
/* Enforcement                                                               */
/* ------------------------------------------------------------------------- */

static void fail_deny(WuBuOSFdInheritEngine *engine, int fd, uint32_t owner,
                      uint8_t stage, uint8_t reason)
{
    engine->stats.fail_closed++;
    trace_append(engine, fd_to_u32(fd), owner, stage,
                 WUBU_OS_FD_ACTION_DENY, reason);
}

int wubu_os_fd_inherit_enforce_inventory(WuBuOSFdInheritEngine *engine,
                                         const WuBuOSFdInheritPlan *plan)
{
    if (!engine || !engine->ready || !plan || !plan->compiled) {
        return WUBU_OS_FD_INHERIT_EINVAL;
    }
    if (plan->task_id != engine->cfg.task_id) {
        fail_deny(engine, -1, plan->task_id, WUBU_OS_FD_STAGE_ENFORCE,
                  WUBU_OS_FD_INHERIT_REASON_CROSS_TASK);
        return WUBU_OS_FD_INHERIT_EDENIED;
    }
    engine->stats.checks++;

    for (uint32_t i = 0u; i < plan->decision_count; i++) {
        const WuBuOSFdInheritDecision *d = &plan->decisions[i];
        int fd = (int)d->fd;
        if (d->action == WUBU_OS_FD_ACTION_ALLOW) {
            clear_cloexec(fd);
            trace_append(engine, d->fd, d->owner_task,
                         WUBU_OS_FD_STAGE_ENFORCE, WUBU_OS_FD_ACTION_ALLOW,
                         WUBU_OS_FD_INHERIT_REASON_PASSED);
            continue;
        }
        if (d->action != WUBU_OS_FD_ACTION_CLOSE) {
            engine->stats.denied++;
            fail_deny(engine, fd, d->owner_task, WUBU_OS_FD_STAGE_ENFORCE,
                      d->reason);
            return WUBU_OS_FD_INHERIT_EDENIED;
        }
        if (fd_close_now(fd, &engine->cfg) < 0) {
            engine->stats.close_failures++;
        }
        trace_append(engine, d->fd, d->owner_task, WUBU_OS_FD_STAGE_ENFORCE,
                     WUBU_OS_FD_ACTION_CLOSE, d->reason);
        if (fd_probe(fd, &engine->cfg) > 0) {
            engine->stats.leak_detected++;
            engine->stats.denied++;
            fail_deny(engine, fd, d->owner_task, WUBU_OS_FD_STAGE_VERIFY,
                      WUBU_OS_FD_INHERIT_REASON_LEAK);
            return WUBU_OS_FD_INHERIT_ELEAK;
        }
        engine->stats.closed++;
    }
    return WUBU_OS_FD_INHERIT_OK;
}

static int collect_process_fds(const WuBuOSFdInheritCfg *cfg, int *fds,
                               uint32_t cap, uint32_t *out_count)
{
    uint32_t count = 0u;
    *out_count = 0u;

    if (cfg->probe_hook) {
        for (uint32_t fd = 0u; fd < cap; fd++) {
            if (fd_probe((int)fd, cfg) > 0) fds[count++] = (int)fd;
        }
        *out_count = count;
        return WUBU_OS_FD_INHERIT_OK;
    }

    DIR *dir = opendir("/proc/self/fd");
    if (dir) {
        int self_dir_fd = dirfd(dir);
        struct dirent *ent;
        while ((ent = readdir(dir)) != NULL) {
            const char *name = ent->d_name;
            if (name[0] < '0' || name[0] > '9') continue;
            char *end = NULL;
            long v = strtol(name, &end, 10);
            if (!end || *end != '\0' || v < 0 || v > 1000000000L) continue;
            if ((int)v == self_dir_fd) continue;
            if (count >= cap) {
                closedir(dir);
                return WUBU_OS_FD_INHERIT_EBOUND;
            }
            fds[count++] = (int)v;
        }
        closedir(dir);
        for (uint32_t i = 1u; i < count; i++) {
            int key = fds[i];
            uint32_t j = i;
            while (j > 0u && fds[j - 1u] > key) {
                fds[j] = fds[j - 1u];
                j--;
            }
            fds[j] = key;
        }
        *out_count = count;
        return WUBU_OS_FD_INHERIT_OK;
    }

    for (uint32_t fd = 0u; fd < cap; fd++) {
        if (fd_probe((int)fd, cfg) > 0) fds[count++] = (int)fd;
    }
    *out_count = count;
    return WUBU_OS_FD_INHERIT_OK;
}

static int enforce_process_impl(WuBuOSFdInheritEngine *engine,
                                const WuBuOSFdInheritPlan *plan, int keep_fd)
{
    if (!engine || !engine->ready || !plan || !plan->compiled) {
        return WUBU_OS_FD_INHERIT_EINVAL;
    }
    if (plan->task_id != engine->cfg.task_id) {
        fail_deny(engine, -1, plan->task_id, WUBU_OS_FD_STAGE_ENFORCE,
                  WUBU_OS_FD_INHERIT_REASON_CROSS_TASK);
        return WUBU_OS_FD_INHERIT_EDENIED;
    }
    engine->stats.checks++;

    int *fds = (int *)calloc(engine->cfg.max_scan_fds, sizeof(int));
    if (!fds) return WUBU_OS_FD_INHERIT_ESYS;
    uint32_t count = 0u;
    int rc = collect_process_fds(&engine->cfg, fds, engine->cfg.max_scan_fds,
                                 &count);
    if (rc != WUBU_OS_FD_INHERIT_OK) {
        free(fds);
        fail_deny(engine, -1, engine->cfg.task_id, WUBU_OS_FD_STAGE_ENFORCE,
                  WUBU_OS_FD_INHERIT_REASON_INVALID);
        return rc;
    }

    for (uint32_t i = 0u; i < count; i++) {
        int fd = fds[i];
        if (fd == keep_fd) continue; /* internal CLOEXEC status channel */
        const WuBuOSFdInheritDecision *d = plan_find_decision(plan, fd);
        uint32_t owner = d ? d->owner_task : engine->cfg.task_id;
        if (wubu_os_fd_inherit_plan_allows(plan, fd)) {
            clear_cloexec(fd);
            trace_append(engine, fd_to_u32(fd), owner,
                         WUBU_OS_FD_STAGE_ENFORCE, WUBU_OS_FD_ACTION_ALLOW,
                         WUBU_OS_FD_INHERIT_REASON_PASSED);
            engine->stats.allowed++;
            continue;
        }
        uint8_t reason = (d && d->reason == WUBU_OS_FD_INHERIT_REASON_CROSS_TASK)
                             ? WUBU_OS_FD_INHERIT_REASON_CROSS_TASK
                             : WUBU_OS_FD_INHERIT_REASON_UNLISTED;
        if (fd_close_now(fd, &engine->cfg) < 0) {
            engine->stats.close_failures++;
        }
        trace_append(engine, fd_to_u32(fd), owner, WUBU_OS_FD_STAGE_ENFORCE,
                     WUBU_OS_FD_ACTION_CLOSE, reason);
        engine->stats.forbidden_attempts++;
        if (reason == WUBU_OS_FD_INHERIT_REASON_CROSS_TASK) {
            engine->stats.cross_task_attempts++;
        }
        if (fd_probe(fd, &engine->cfg) > 0) {
            engine->stats.leak_detected++;
            engine->stats.denied++;
            free(fds);
            fail_deny(engine, fd, owner, WUBU_OS_FD_STAGE_VERIFY,
                      WUBU_OS_FD_INHERIT_REASON_LEAK);
            return WUBU_OS_FD_INHERIT_ELEAK;
        }
        engine->stats.closed++;
    }

    free(fds);
    return WUBU_OS_FD_INHERIT_OK;
}

int wubu_os_fd_inherit_enforce_process(WuBuOSFdInheritEngine *engine,
                                       const WuBuOSFdInheritPlan *plan)
{
    return enforce_process_impl(engine, plan, -1);
}

/* ------------------------------------------------------------------------- */
/* Fork + enforce + execve                                                   */
/* ------------------------------------------------------------------------- */

static int make_status_pipe(int pfd[2])
{
    if (pipe(pfd) != 0) return -1;
    (void)fcntl(pfd[0], F_SETFD, FD_CLOEXEC);
    (void)fcntl(pfd[1], F_SETFD, FD_CLOEXEC);
    return 0;
}

int wubu_os_fd_inherit_spawn(WuBuOSFdInheritEngine *engine,
                             const WuBuOSFdInheritPlan *plan,
                             const char *path, char *const argv[],
                             char *const envp[], pid_t *out_pid,
                             int *out_status)
{
    if (out_pid) *out_pid = (pid_t)-1;
    if (out_status) *out_status = 0;
    if (!engine || !engine->ready || !plan || !plan->compiled ||
        !path || !argv) {
        return WUBU_OS_FD_INHERIT_EINVAL;
    }
    if (plan->task_id != engine->cfg.task_id) {
        fail_deny(engine, -1, plan->task_id, WUBU_OS_FD_STAGE_SPAWN,
                  WUBU_OS_FD_INHERIT_REASON_CROSS_TASK);
        return WUBU_OS_FD_INHERIT_EDENIED;
    }

    int pfd[2] = { -1, -1 };
    if (make_status_pipe(pfd) != 0) {
        fail_deny(engine, -1, engine->cfg.task_id, WUBU_OS_FD_STAGE_SPAWN,
                  WUBU_OS_FD_INHERIT_REASON_INVALID);
        return WUBU_OS_FD_INHERIT_ESYS;
    }

    pid_t pid = fork();
    if (pid < 0) {
        (void)close(pfd[0]);
        (void)close(pfd[1]);
        fail_deny(engine, -1, engine->cfg.task_id, WUBU_OS_FD_STAGE_SPAWN,
                  WUBU_OS_FD_INHERIT_REASON_INVALID);
        return WUBU_OS_FD_INHERIT_ESYS;
    }
    if (pid == 0) {
        (void)close(pfd[0]);
        int rc = enforce_process_impl(engine, plan, pfd[1]);
        if (rc != WUBU_OS_FD_INHERIT_OK) {
            ssize_t ignored = write(pfd[1], &rc, sizeof(rc));
            (void)ignored;
            _exit(126);
        }
        execve(path, argv, envp);
        int err = WUBU_OS_FD_INHERIT_ECHILD;
        ssize_t ignored = write(pfd[1], &err, sizeof(err));
        (void)ignored;
        _exit(127);
    }

    (void)close(pfd[1]);
    int child_rc = 0;
    ssize_t got;
    do {
        got = read(pfd[0], &child_rc, sizeof(child_rc));
    } while (got < 0 && errno == EINTR);
    (void)close(pfd[0]);

    if (got > 0) {
        /* Child reported a fail-closed error before reaching execve().  The
         * child exits 126 immediately, so reaping it cannot block. */
        int status = 0;
        pid_t waited = waitpid(pid, &status, 0);
        if (out_pid) *out_pid = pid;
        if (out_status) *out_status = status;
        if (waited < 0) {
            fail_deny(engine, -1, engine->cfg.task_id, WUBU_OS_FD_STAGE_SPAWN,
                      WUBU_OS_FD_INHERIT_REASON_INVALID);
            return WUBU_OS_FD_INHERIT_ESYS;
        }
        engine->stats.fail_closed++;
        trace_append(engine, UINT32_MAX, engine->cfg.task_id,
                     WUBU_OS_FD_STAGE_SPAWN, WUBU_OS_FD_ACTION_DENY,
                     WUBU_OS_FD_INHERIT_REASON_LEAK);
        return (child_rc < 0) ? child_rc : WUBU_OS_FD_INHERIT_ECHILD;
    }
    if (got < 0) {
        /* Status channel read failed: fail closed and destroy the child so
         * it cannot linger unreaped. */
        (void)kill(pid, SIGKILL);
        int status = 0;
        (void)waitpid(pid, &status, 0);
        if (out_pid) *out_pid = pid;
        if (out_status) *out_status = status;
        fail_deny(engine, -1, engine->cfg.task_id, WUBU_OS_FD_STAGE_SPAWN,
                  WUBU_OS_FD_INHERIT_REASON_INVALID);
        return WUBU_OS_FD_INHERIT_ESYS;
    }
    /* EOF on the CLOEXEC status pipe means execve() closed it: the new
     * program image is running.  spawn() is asynchronous and must not wait
     * for the child to terminate; the caller owns *out_pid and reaps it. */
    if (out_pid) *out_pid = pid;
    if (out_status) *out_status = 0;
    engine->stats.spawns++;
    trace_append(engine, UINT32_MAX, engine->cfg.task_id,
                 WUBU_OS_FD_STAGE_SPAWN, WUBU_OS_FD_ACTION_ALLOW,
                 WUBU_OS_FD_INHERIT_REASON_PASSED);
    return WUBU_OS_FD_INHERIT_OK;
}
