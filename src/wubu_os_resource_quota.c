/*
 * wubu_os_resource_quota.c -- Non-token resource accounting quotas for wubuos.
 *
 * See include/wubu_os_resource_quota.h and docs/WUBUOS_RESOURCE_QUOTA.md.
 */
#include "wubu_os_resource_quota.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ==========================================================================
 * Small helpers
 * ========================================================================== */

static uint64_t budget_get(const WuBuOSResourceBudgets *budgets, uint32_t kind)
{
    switch (kind) {
    case WUBU_OS_RESOURCE_CHILD_PROCESSES: return budgets->child_processes;
    case WUBU_OS_RESOURCE_WALL_CLOCK_MS:   return budgets->wall_clock_ms;
    case WUBU_OS_RESOURCE_BYTES_WRITTEN:   return budgets->bytes_written;
    case WUBU_OS_RESOURCE_OUTPUT_BYTES:    return budgets->output_bytes;
    default: return 0u;
    }
}

static uint64_t usage_get(const WuBuOSResourceUsage *usage, uint32_t kind)
{
    switch (kind) {
    case WUBU_OS_RESOURCE_CHILD_PROCESSES: return usage->child_processes;
    case WUBU_OS_RESOURCE_WALL_CLOCK_MS:   return usage->wall_clock_ms;
    case WUBU_OS_RESOURCE_BYTES_WRITTEN:   return usage->bytes_written;
    case WUBU_OS_RESOURCE_OUTPUT_BYTES:    return usage->output_bytes;
    default: return 0u;
    }
}

static void usage_set(WuBuOSResourceUsage *usage, uint32_t kind, uint64_t value)
{
    switch (kind) {
    case WUBU_OS_RESOURCE_CHILD_PROCESSES: usage->child_processes = value; break;
    case WUBU_OS_RESOURCE_WALL_CLOCK_MS:   usage->wall_clock_ms = value; break;
    case WUBU_OS_RESOURCE_BYTES_WRITTEN:   usage->bytes_written = value; break;
    case WUBU_OS_RESOURCE_OUTPUT_BYTES:    usage->output_bytes = value; break;
    default: break;
    }
}

static uint64_t request_get(const WuBuOSResourceRequest *request, uint32_t kind)
{
    switch (kind) {
    case WUBU_OS_RESOURCE_CHILD_PROCESSES: return request->child_processes;
    case WUBU_OS_RESOURCE_WALL_CLOCK_MS:   return request->wall_clock_ms;
    case WUBU_OS_RESOURCE_BYTES_WRITTEN:   return request->bytes_written;
    case WUBU_OS_RESOURCE_OUTPUT_BYTES:    return request->output_bytes;
    default: return 0u;
    }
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

static uint64_t fnv64_chain_decision(uint64_t hash,
                                     const WuBuOSResourceQuotaDecision *d)
{
    uint64_t out = hash;
    out = fnv64_update(out, &d->seq, sizeof(d->seq));
    out = fnv64_update(out, &d->task_id, sizeof(d->task_id));
    uint64_t flags = (uint64_t)d->verdict |
                     ((uint64_t)d->reason << 8) |
                     ((uint64_t)d->over_mask << 16) |
                     ((uint64_t)d->exhausted_mask << 24);
    out = fnv64_update(out, &flags, sizeof(flags));
    for (uint32_t k = 0; k < WUBU_OS_RESOURCE_KIND_COUNT; k++) {
        out = fnv64_update(out, &d->requested[k], sizeof(d->requested[k]));
        out = fnv64_update(out, &d->usage_before[k], sizeof(d->usage_before[k]));
        out = fnv64_update(out, &d->usage_after[k], sizeof(d->usage_after[k]));
        out = fnv64_update(out, &d->budgets[k], sizeof(d->budgets[k]));
    }
    return out;
}

uint64_t wubu_os_resource_quota_chain_digest(
    uint64_t prev_digest, const WuBuOSResourceQuotaDecision *decision)
{
    if (!decision) return prev_digest;
    return fnv64_chain_decision(prev_digest, decision);
}

static int write_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t n = write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return WUBU_OS_RESOURCE_QUOTA_EJOURNAL;
        }
        if (n == 0) return WUBU_OS_RESOURCE_QUOTA_EJOURNAL;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return WUBU_OS_RESOURCE_QUOTA_OK;
}

/* ==========================================================================
 * Config
 * ========================================================================== */

void wubu_os_resource_quota_default_cfg(WuBuOSResourceQuotaCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_tasks = 64u;
    cfg->trace_capacity = 4096u;
    cfg->journal_enabled = false;
    cfg->sync_on_write = false;
    cfg->journal_path[0] = '\0';
}

int wubu_os_resource_quota_validate_cfg(const WuBuOSResourceQuotaCfg *cfg)
{
    if (!cfg) return WUBU_OS_RESOURCE_QUOTA_EINVAL;
    if (cfg->max_tasks < 1u || cfg->trace_capacity < 1u) {
        return WUBU_OS_RESOURCE_QUOTA_EBOUND;
    }
    if (!memchr(cfg->journal_path, '\0', WUBU_OS_RESOURCE_QUOTA_PATH_MAX)) {
        return WUBU_OS_RESOURCE_QUOTA_EINVAL;
    }
    if (cfg->journal_enabled && cfg->journal_path[0] == '\0') {
        return WUBU_OS_RESOURCE_QUOTA_EINVAL;
    }
    return WUBU_OS_RESOURCE_QUOTA_OK;
}

/* ==========================================================================
 * Trace and journal
 * ========================================================================== */

static uint64_t trace_push(WuBuOSResourceQuotaEngine *engine,
                           WuBuOSResourceQuotaDecision *decision)
{
    uint64_t digest = fnv64_chain_decision(engine->chain_digest, decision);
    engine->chain_digest = digest;
    engine->stats.chain_digest = digest;
    decision->chain_digest = digest;
    if (engine->trace_cap > 0u && engine->trace) {
        if (engine->trace_count < engine->trace_cap) {
            uint32_t pos = (engine->trace_head + engine->trace_count) % engine->trace_cap;
            engine->trace[pos] = *decision;
            engine->trace_count++;
        } else {
            engine->trace[engine->trace_head] = *decision;
            engine->trace_head = (engine->trace_head + 1u) % engine->trace_cap;
            engine->stats.trace_dropped++;
        }
    }
    engine->stats.trace_records++;
    return digest;
}

static int journal_write_decision(WuBuOSResourceQuotaEngine *engine,
                                  const WuBuOSResourceQuotaDecision *d)
{
    if (!engine->cfg.journal_enabled || engine->journal_fd < 0) {
        return WUBU_OS_RESOURCE_QUOTA_OK;
    }
    const char *verdict = d->verdict == WUBU_OS_RESOURCE_QUOTA_VERDICT_ALLOW
                          ? "allow" : "refuse";
    char line[1024];
    int n = snprintf(line, sizeof(line),
                     "{\"seq\":%llu,\"task\":%llu,\"verdict\":\"%s\","
                     "\"reason\":\"%s\",\"over_mask\":%u,\"exhausted_mask\":%u,"
                     "\"req\":[%llu,%llu,%llu,%llu],"
                     "\"before\":[%llu,%llu,%llu,%llu],"
                     "\"after\":[%llu,%llu,%llu,%llu],"
                     "\"budget\":[%llu,%llu,%llu,%llu],"
                     "\"chain\":\"%016llx\"}\n",
                     (unsigned long long)d->seq, (unsigned long long)d->task_id,
                     verdict, wubu_os_resource_quota_reason_name(d->reason),
                     (unsigned)d->over_mask, (unsigned)d->exhausted_mask,
                     (unsigned long long)d->requested[0],
                     (unsigned long long)d->requested[1],
                     (unsigned long long)d->requested[2],
                     (unsigned long long)d->requested[3],
                     (unsigned long long)d->usage_before[0],
                     (unsigned long long)d->usage_before[1],
                     (unsigned long long)d->usage_before[2],
                     (unsigned long long)d->usage_before[3],
                     (unsigned long long)d->usage_after[0],
                     (unsigned long long)d->usage_after[1],
                     (unsigned long long)d->usage_after[2],
                     (unsigned long long)d->usage_after[3],
                     (unsigned long long)d->budgets[0],
                     (unsigned long long)d->budgets[1],
                     (unsigned long long)d->budgets[2],
                     (unsigned long long)d->budgets[3],
                     (unsigned long long)engine->chain_digest);
    if (n < 0 || (size_t)n >= sizeof(line)) {
        engine->stats.journal_write_failures++;
        return WUBU_OS_RESOURCE_QUOTA_EJOURNAL;
    }
    int rc = write_all(engine->journal_fd, line, (size_t)n);
    if (rc == WUBU_OS_RESOURCE_QUOTA_OK && engine->cfg.sync_on_write) {
        if (fsync(engine->journal_fd) != 0) {
            rc = WUBU_OS_RESOURCE_QUOTA_EJOURNAL;
        }
    }
    if (rc != WUBU_OS_RESOURCE_QUOTA_OK) {
        engine->stats.journal_write_failures++;
        return rc;
    }
    engine->stats.journal_records++;
    return WUBU_OS_RESOURCE_QUOTA_OK;
}

/* ==========================================================================
 * Engine lifecycle
 * ========================================================================== */

int wubu_os_resource_quota_init(WuBuOSResourceQuotaEngine *engine,
                                const WuBuOSResourceQuotaCfg *cfg)
{
    if (!engine || !cfg) return WUBU_OS_RESOURCE_QUOTA_EINVAL;
    memset(engine, 0, sizeof(*engine));
    engine->journal_fd = -1;

    int rc = wubu_os_resource_quota_validate_cfg(cfg);
    if (rc != WUBU_OS_RESOURCE_QUOTA_OK) return rc;

    engine->cfg = *cfg;
    engine->task_cap = cfg->max_tasks;
    engine->tasks = (WuBuOSResourceQuotaTask *)calloc(engine->task_cap,
                                                      sizeof(*engine->tasks));
    if (!engine->tasks) {
        return WUBU_OS_RESOURCE_QUOTA_EBOUND;
    }
    engine->trace_cap = cfg->trace_capacity;
    engine->trace = (WuBuOSResourceQuotaDecision *)calloc(engine->trace_cap,
                                                          sizeof(*engine->trace));
    if (!engine->trace) {
        free(engine->tasks);
        engine->tasks = NULL;
        return WUBU_OS_RESOURCE_QUOTA_EBOUND;
    }
    if (cfg->journal_enabled && cfg->journal_path[0] != '\0') {
        engine->journal_fd = open(cfg->journal_path,
                                  O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (engine->journal_fd < 0) {
            free(engine->trace);
            free(engine->tasks);
            memset(engine, 0, sizeof(*engine));
            engine->journal_fd = -1;
            return WUBU_OS_RESOURCE_QUOTA_EJOURNAL;
        }
    }
    engine->chain_digest = 1469598103934665603ULL;
    engine->stats.chain_digest = engine->chain_digest;
    engine->ready = true;
    return WUBU_OS_RESOURCE_QUOTA_OK;
}

void wubu_os_resource_quota_destroy(WuBuOSResourceQuotaEngine *engine)
{
    if (!engine) return;
    if (engine->journal_fd >= 0) {
        (void)close(engine->journal_fd);
        engine->journal_fd = -1;
    }
    free(engine->trace);
    free(engine->tasks);
    memset(engine, 0, sizeof(*engine));
    engine->journal_fd = -1;
}

/* ==========================================================================
 * Task lookup and lifecycle
 * ========================================================================== */

static WuBuOSResourceQuotaTask *
task_find(WuBuOSResourceQuotaEngine *engine, uint64_t task_id)
{
    for (uint32_t i = 0; i < engine->task_cap; i++) {
        WuBuOSResourceQuotaTask *task = &engine->tasks[i];
        if (task->in_use && task->task_id == task_id) return task;
    }
    return NULL;
}

static const WuBuOSResourceQuotaTask *
task_find_const(const WuBuOSResourceQuotaEngine *engine, uint64_t task_id)
{
    for (uint32_t i = 0; i < engine->task_cap; i++) {
        const WuBuOSResourceQuotaTask *task = &engine->tasks[i];
        if (task->in_use && task->task_id == task_id) return task;
    }
    return NULL;
}

int wubu_os_resource_quota_task_open(WuBuOSResourceQuotaEngine *engine,
                                     uint64_t task_id,
                                     const WuBuOSResourceBudgets *budgets)
{
    if (!engine || !engine->ready || !budgets) {
        return WUBU_OS_RESOURCE_QUOTA_EINVAL;
    }
    if (task_find(engine, task_id) != NULL) {
        return WUBU_OS_RESOURCE_QUOTA_EDUP;
    }
    WuBuOSResourceQuotaTask *slot = NULL;
    for (uint32_t i = 0; i < engine->task_cap; i++) {
        if (!engine->tasks[i].in_use) {
            slot = &engine->tasks[i];
            break;
        }
    }
    if (!slot) return WUBU_OS_RESOURCE_QUOTA_EBOUND;
    memset(slot, 0, sizeof(*slot));
    slot->task_id = task_id;
    slot->budgets = *budgets;
    slot->exhausted_mask = 0u;
    slot->in_use = true;
    engine->stats.tasks_opened++;
    return WUBU_OS_RESOURCE_QUOTA_OK;
}

int wubu_os_resource_quota_task_reset(WuBuOSResourceQuotaEngine *engine,
                                      uint64_t task_id)
{
    if (!engine || !engine->ready) return WUBU_OS_RESOURCE_QUOTA_EINVAL;
    WuBuOSResourceQuotaTask *task = task_find(engine, task_id);
    if (!task) return WUBU_OS_RESOURCE_QUOTA_ETASK;
    memset(&task->usage, 0, sizeof(task->usage));
    task->exhausted_mask = 0u;
    engine->stats.tasks_reset++;
    return WUBU_OS_RESOURCE_QUOTA_OK;
}

int wubu_os_resource_quota_task_close(WuBuOSResourceQuotaEngine *engine,
                                      uint64_t task_id)
{
    if (!engine || !engine->ready) return WUBU_OS_RESOURCE_QUOTA_EINVAL;
    WuBuOSResourceQuotaTask *task = task_find(engine, task_id);
    if (!task) return WUBU_OS_RESOURCE_QUOTA_ETASK;
    memset(task, 0, sizeof(*task));
    engine->stats.tasks_closed++;
    return WUBU_OS_RESOURCE_QUOTA_OK;
}

int wubu_os_resource_quota_task_get(const WuBuOSResourceQuotaEngine *engine,
                                    uint64_t task_id,
                                    WuBuOSResourceBudgets *budgets,
                                    WuBuOSResourceUsage *usage,
                                    uint8_t *exhausted_mask)
{
    if (!engine || !engine->ready) return WUBU_OS_RESOURCE_QUOTA_EINVAL;
    const WuBuOSResourceQuotaTask *task = task_find_const(engine, task_id);
    if (!task) return WUBU_OS_RESOURCE_QUOTA_ETASK;
    if (budgets) *budgets = task->budgets;
    if (usage) *usage = task->usage;
    if (exhausted_mask) *exhausted_mask = task->exhausted_mask;
    return WUBU_OS_RESOURCE_QUOTA_OK;
}

/* ==========================================================================
 * Admission control
 * ========================================================================== */

/* Evaluate request against the task's current state without mutating it.
 * Sets over_mask (would exceed a budget) and sticky_mask (already exhausted
 * and actually being charged) for every charged kind. */
static void evaluate(const WuBuOSResourceQuotaTask *task,
                     const uint64_t requested[WUBU_OS_RESOURCE_KIND_COUNT],
                     uint8_t *over_mask, uint8_t *sticky_mask)
{
    uint8_t over = 0u;
    uint8_t sticky = 0u;
    for (uint32_t k = 0; k < WUBU_OS_RESOURCE_KIND_COUNT; k++) {
        uint64_t req = requested[k];
        if (req == 0u) continue;
        uint8_t bit = (uint8_t)(1u << k);
        if ((task->exhausted_mask & bit) != 0u) {
            sticky |= bit;
            continue;
        }
        uint64_t usage = usage_get(&task->usage, k);
        uint64_t budget = budget_get(&task->budgets, k);
        if (budget == WUBU_OS_RESOURCE_QUOTA_UNLIMITED) {
            if (usage > UINT64_MAX - req) over |= bit;
        } else if (usage > budget || req > budget - usage) {
            over |= bit;
        }
    }
    *over_mask = over;
    *sticky_mask = sticky;
}

static void fill_decision(const WuBuOSResourceQuotaEngine *engine,
                          const WuBuOSResourceQuotaTask *task,
                          uint64_t task_id,
                          const uint64_t requested[WUBU_OS_RESOURCE_KIND_COUNT],
                          uint8_t over_mask, uint8_t sticky_mask,
                          WuBuOSResourceQuotaDecision *d)
{
    memset(d, 0, sizeof(*d));
    d->seq = engine->seq;
    d->task_id = task_id;
    d->over_mask = over_mask;
    for (uint32_t k = 0; k < WUBU_OS_RESOURCE_KIND_COUNT; k++) {
        d->requested[k] = requested[k];
        d->budgets[k] = budget_get(&task->budgets, k);
        d->usage_before[k] = usage_get(&task->usage, k);
        d->usage_after[k] = d->usage_before[k];
    }
    if (over_mask != 0u || sticky_mask != 0u) {
        d->verdict = WUBU_OS_RESOURCE_QUOTA_VERDICT_REFUSE;
        d->reason = sticky_mask != 0u
                    ? WUBU_OS_RESOURCE_QUOTA_REASON_EXHAUSTED
                    : WUBU_OS_RESOURCE_QUOTA_REASON_OVER_BUDGET;
        d->exhausted_mask = (uint8_t)(task->exhausted_mask | over_mask | sticky_mask);
    } else {
        d->verdict = WUBU_OS_RESOURCE_QUOTA_VERDICT_ALLOW;
        d->reason = WUBU_OS_RESOURCE_QUOTA_REASON_OK;
        d->exhausted_mask = task->exhausted_mask;
    }
}

int wubu_os_resource_quota_request(WuBuOSResourceQuotaEngine *engine,
                                   uint64_t task_id,
                                   const WuBuOSResourceRequest *request,
                                   WuBuOSResourceQuotaDecision *out)
{
    if (!engine || !engine->ready || !request) {
        return WUBU_OS_RESOURCE_QUOTA_EINVAL;
    }
    uint64_t requested[WUBU_OS_RESOURCE_KIND_COUNT];
    for (uint32_t k = 0; k < WUBU_OS_RESOURCE_KIND_COUNT; k++) {
        requested[k] = request_get(request, k);
    }

    WuBuOSResourceQuotaTask *task = task_find(engine, task_id);
    engine->stats.requests++;
    if (!task) {
        WuBuOSResourceQuotaDecision d;
        memset(&d, 0, sizeof(d));
        d.seq = engine->seq;
        d.task_id = task_id;
        d.verdict = WUBU_OS_RESOURCE_QUOTA_VERDICT_REFUSE;
        d.reason = WUBU_OS_RESOURCE_QUOTA_REASON_UNKNOWN_TASK;
        for (uint32_t k = 0; k < WUBU_OS_RESOURCE_KIND_COUNT; k++) {
            d.requested[k] = requested[k];
        }
        engine->stats.unknown_task_requests++;
        engine->stats.refused++;
        (void)trace_push(engine, &d);
        int jrc = journal_write_decision(engine, &d);
        engine->seq++;
        if (out) *out = d;
        return jrc == WUBU_OS_RESOURCE_QUOTA_OK ? WUBU_OS_RESOURCE_QUOTA_ETASK
                                                : WUBU_OS_RESOURCE_QUOTA_EJOURNAL;
    }

    uint8_t over = 0u, sticky = 0u;
    evaluate(task, requested, &over, &sticky);

    WuBuOSResourceQuotaDecision d;
    fill_decision(engine, task, task_id, requested, over, sticky, &d);
    if (d.verdict == WUBU_OS_RESOURCE_QUOTA_VERDICT_REFUSE) {
        /* No partial debit: usage was never touched, only exhaustion latched. */
        task->exhausted_mask = d.exhausted_mask;
        if (d.reason == WUBU_OS_RESOURCE_QUOTA_REASON_EXHAUSTED) {
            engine->stats.exhausted_refusals++;
        } else {
            engine->stats.over_budget_refusals++;
        }
        engine->stats.refused++;
        (void)trace_push(engine, &d);
        int jrc = journal_write_decision(engine, &d);
        engine->seq++;
        if (out) *out = d;
        return jrc == WUBU_OS_RESOURCE_QUOTA_OK ? WUBU_OS_RESOURCE_QUOTA_EREFUSED
                                                : WUBU_OS_RESOURCE_QUOTA_EJOURNAL;
    }

    /* All budgets admit the full request; debit atomically. */
    for (uint32_t k = 0; k < WUBU_OS_RESOURCE_KIND_COUNT; k++) {
        uint64_t req = requested[k];
        if (req == 0u) continue;
        uint64_t used = usage_get(&task->usage, k) + req;
        usage_set(&task->usage, k, used);
        d.usage_after[k] = used;
        uint64_t budget = d.budgets[k];
        if (budget != WUBU_OS_RESOURCE_QUOTA_UNLIMITED && used >= budget) {
            task->exhausted_mask = (uint8_t)(task->exhausted_mask | (1u << k));
        }
    }
    d.exhausted_mask = task->exhausted_mask;
    engine->stats.allowed++;
    trace_push(engine, &d);
    int jrc = journal_write_decision(engine, &d);
    engine->seq++;
    if (out) *out = d;
    return jrc == WUBU_OS_RESOURCE_QUOTA_OK ? WUBU_OS_RESOURCE_QUOTA_OK
                                            : WUBU_OS_RESOURCE_QUOTA_EJOURNAL;
}

int wubu_os_resource_quota_charge(WuBuOSResourceQuotaEngine *engine,
                                  uint64_t task_id,
                                  WuBuOSResourceKind kind,
                                  uint64_t amount,
                                  WuBuOSResourceQuotaDecision *out)
{
    if (!engine || !engine->ready) return WUBU_OS_RESOURCE_QUOTA_EINVAL;
    if ((uint32_t)kind >= WUBU_OS_RESOURCE_KIND_COUNT) {
        engine->stats.invalid_requests++;
        return WUBU_OS_RESOURCE_QUOTA_EINVAL;
    }
    WuBuOSResourceRequest request;
    memset(&request, 0, sizeof(request));
    switch (kind) {
    case WUBU_OS_RESOURCE_CHILD_PROCESSES: request.child_processes = amount; break;
    case WUBU_OS_RESOURCE_WALL_CLOCK_MS:   request.wall_clock_ms = amount; break;
    case WUBU_OS_RESOURCE_BYTES_WRITTEN:   request.bytes_written = amount; break;
    case WUBU_OS_RESOURCE_OUTPUT_BYTES:    request.output_bytes = amount; break;
    default: return WUBU_OS_RESOURCE_QUOTA_EINVAL;
    }
    return wubu_os_resource_quota_request(engine, task_id, &request, out);
}

int wubu_os_resource_quota_check(const WuBuOSResourceQuotaEngine *engine,
                                 uint64_t task_id,
                                 const WuBuOSResourceRequest *request,
                                 WuBuOSResourceQuotaDecision *out)
{
    if (!engine || !engine->ready || !request) {
        return WUBU_OS_RESOURCE_QUOTA_EINVAL;
    }
    uint64_t requested[WUBU_OS_RESOURCE_KIND_COUNT];
    for (uint32_t k = 0; k < WUBU_OS_RESOURCE_KIND_COUNT; k++) {
        requested[k] = request_get(request, k);
    }
    const WuBuOSResourceQuotaTask *task = task_find_const(engine, task_id);
    if (!task) {
        if (out) {
            memset(out, 0, sizeof(*out));
            out->seq = engine->seq;
            out->task_id = task_id;
            out->verdict = WUBU_OS_RESOURCE_QUOTA_VERDICT_REFUSE;
            out->reason = WUBU_OS_RESOURCE_QUOTA_REASON_UNKNOWN_TASK;
        }
        return WUBU_OS_RESOURCE_QUOTA_ETASK;
    }
    uint8_t over = 0u, sticky = 0u;
    evaluate(task, requested, &over, &sticky);
    WuBuOSResourceQuotaDecision d;
    fill_decision(engine, task, task_id, requested, over, sticky, &d);
    if (out) *out = d;
    return d.verdict == WUBU_OS_RESOURCE_QUOTA_VERDICT_ALLOW
           ? WUBU_OS_RESOURCE_QUOTA_OK : WUBU_OS_RESOURCE_QUOTA_EREFUSED;
}

/* ==========================================================================
 * Introspection
 * ========================================================================== */

const WuBuOSResourceQuotaDecision *
wubu_os_resource_quota_trace_get(const WuBuOSResourceQuotaEngine *engine,
                                 uint32_t index)
{
    if (!engine || !engine->trace || index >= engine->trace_count) return NULL;
    uint32_t pos = (engine->trace_head + index) % engine->trace_cap;
    return &engine->trace[pos];
}

uint32_t wubu_os_resource_quota_trace_count(const WuBuOSResourceQuotaEngine *engine)
{
    if (!engine) return 0u;
    return engine->trace_count;
}

uint64_t wubu_os_resource_quota_trace_digest(const WuBuOSResourceQuotaEngine *engine)
{
    if (!engine) return 0u;
    return engine->chain_digest;
}

void wubu_os_resource_quota_stats(const WuBuOSResourceQuotaEngine *engine,
                                  WuBuOSResourceQuotaStats *out)
{
    if (!out) return;
    if (!engine) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = engine->stats;
}

const char *wubu_os_resource_quota_reason_name(uint8_t reason)
{
    switch (reason) {
    case WUBU_OS_RESOURCE_QUOTA_REASON_OK:           return "ok";
    case WUBU_OS_RESOURCE_QUOTA_REASON_OVER_BUDGET:  return "over_budget";
    case WUBU_OS_RESOURCE_QUOTA_REASON_EXHAUSTED:    return "exhausted";
    case WUBU_OS_RESOURCE_QUOTA_REASON_INVALID:      return "invalid";
    case WUBU_OS_RESOURCE_QUOTA_REASON_UNKNOWN_TASK: return "unknown_task";
    default: return "unknown";
    }
}

const char *wubu_os_resource_quota_kind_name(uint32_t kind)
{
    switch (kind) {
    case WUBU_OS_RESOURCE_CHILD_PROCESSES: return "child_processes";
    case WUBU_OS_RESOURCE_WALL_CLOCK_MS:   return "wall_clock_ms";
    case WUBU_OS_RESOURCE_BYTES_WRITTEN:   return "bytes_written";
    case WUBU_OS_RESOURCE_OUTPUT_BYTES:    return "output_bytes";
    default: return "unknown";
    }
}