/*
 * wubu_os_fd_table.c -- Per-task open-file descriptor table for WuBuOS.
 *
 * The module owns per-task descriptor slots, global open-file descriptions
 * with reference counts, and a bounded deterministic decision trace.  It does
 * not open host descriptors, interpret paths, or re-implement any other
 * WuBuOS subsystem: the object id is opaque to this table.
 */
#include "wubu_os_fd_table.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FD_FNV_OFFSET 1469598103934665603ull
#define FD_FNV_PRIME  1099511628211ull

typedef struct {
    bool     active;
    uint64_t token;
    uint64_t retired_token;
    uint64_t file_index;
} WuBuOSFdSlot;

typedef struct {
    bool     in_use;
    char    *task_id;
    uint64_t task_digest;
    uint32_t fd_cap;
    uint32_t active_count;
    WuBuOSFdSlot *slots;
} WuBuOSFdTaskImpl;

typedef struct {
    bool     in_use;
    uint64_t refcount;
    uint64_t object;
    uint32_t flags;
    uint64_t open_seq;
} WuBuOSFdOpenFileImpl;

struct WuBuOSFdTask {
    WuBuOSFdTaskImpl impl;
};

struct WuBuOSFdOpenFile {
    WuBuOSFdOpenFileImpl impl;
};

typedef struct {
    bool     found_active;
    bool     found_retired;
    uint32_t owner_task;
    uint32_t slot_index;
    uint64_t file_index;
} FdResolved;

static WuBuOSFdTaskImpl *fd_task_at(WuBuOSFdTable *table, uint32_t index)
{
    WuBuOSFdTask *row = &table->tasks[index];
    return &row->impl;
}

static const WuBuOSFdTaskImpl *fd_task_at_const(const WuBuOSFdTable *table,
                                                uint32_t index)
{
    const WuBuOSFdTask *row = &table->tasks[index];
    return &row->impl;
}

static WuBuOSFdOpenFileImpl *fd_file_at(WuBuOSFdTable *table, uint64_t index)
{
    WuBuOSFdOpenFile *row = &table->files[index];
    return &row->impl;
}

static const WuBuOSFdOpenFileImpl *fd_file_at_const(const WuBuOSFdTable *table,
                                                    uint64_t index)
{
    const WuBuOSFdOpenFile *row = &table->files[index];
    return &row->impl;
}

static uint64_t fd_mix64(uint64_t hash, uint64_t value)
{
    hash ^= value;
    hash *= FD_FNV_PRIME;
    return hash;
}

static uint64_t fd_name_digest(const char *text)
{
    uint64_t hash = FD_FNV_OFFSET;
    if (!text) return hash;
    for (const unsigned char *p = (const unsigned char *)text; *p != '\0'; p++) {
        hash = fd_mix64(hash, (uint64_t)*p);
    }
    return hash;
}

static uint64_t fd_trace_mix(uint64_t hash, const WuBuOSFdTraceRecord *record)
{
    hash = fd_mix64(hash, record->seq);
    hash = fd_mix64(hash, (uint64_t)record->task_index);
    hash = fd_mix64(hash, record->task_digest);
    hash = fd_mix64(hash, record->token);
    hash = fd_mix64(hash, record->object);
    hash = fd_mix64(hash, (uint64_t)record->flags);
    hash = fd_mix64(hash, record->refcount);
    hash = fd_mix64(hash, (uint64_t)record->op);
    hash = fd_mix64(hash, (uint64_t)record->reason);
    hash = fd_mix64(hash, record->allowed ? 1u : 0u);
    return hash;
}

static size_t fd_bounded_strlen(const char *text, size_t cap)
{
    size_t len = 0u;
    if (!text) return 0u;
    while (len < cap && text[len] != '\0') len++;
    return len;
}

static char *fd_dup_string(const char *text, size_t len)
{
    char *copy = (char *)malloc(len + 1u);
    if (!copy) return NULL;
    memcpy(copy, text, len);
    copy[len] = '\0';
    return copy;
}

static void fd_trace_append(WuBuOSFdTable *table, uint32_t task_index,
                            uint64_t task_digest, WuBuOSFdOp op,
                            WuBuOSFdReason reason, bool allowed,
                            uint64_t token, uint64_t object, uint32_t flags,
                            uint64_t refcount)
{
    if (table->trace_count >= (size_t)table->cfg.trace_capacity) {
        table->stats.trace_dropped++;
        return;
    }
    WuBuOSFdTraceRecord *record = &table->trace[table->trace_count];
    memset(record, 0, sizeof(*record));
    record->seq = (uint64_t)table->trace_count;
    record->task_index = task_index;
    record->task_digest = task_digest;
    record->token = token;
    record->object = object;
    record->flags = flags;
    record->refcount = refcount;
    record->op = (uint32_t)op;
    record->reason = (uint32_t)reason;
    record->allowed = allowed;
    table->trace_count++;
}

static int fd_trace_deny(WuBuOSFdTable *table, uint32_t task_index,
                         uint64_t task_digest, WuBuOSFdOp op,
                         WuBuOSFdReason reason, uint64_t token,
                         uint64_t object, uint32_t flags, uint64_t refcount,
                         int rc)
{
    fd_trace_append(table, task_index, task_digest, op, reason, false,
                    token, object, flags, refcount);
    return rc;
}

static void fd_resolve_token(const WuBuOSFdTable *table, uint64_t token,
                             FdResolved *out)
{
    memset(out, 0, sizeof(*out));
    out->owner_task = UINT32_MAX;
    out->slot_index = UINT32_MAX;
    if (token == 0u) return;
    for (uint32_t ti = 0u; ti < table->cfg.max_tasks; ti++) {
        const WuBuOSFdTaskImpl *task = fd_task_at_const(table, ti);
        if (!task->in_use) continue;
        for (uint32_t si = 0u; si < task->fd_cap; si++) {
            const WuBuOSFdSlot *slot = &task->slots[si];
            if (slot->active && slot->token == token) {
                out->found_active = true;
                out->owner_task = ti;
                out->slot_index = si;
                out->file_index = slot->file_index;
                return;
            }
            if (!slot->active && slot->retired_token == token &&
                !out->found_retired) {
                out->found_retired = true;
                out->owner_task = ti;
                out->slot_index = si;
            }
        }
    }
}

static uint64_t fd_count_active_files(const WuBuOSFdTable *table)
{
    uint64_t count = 0u;
    for (uint32_t i = 0u; i < table->cfg.max_open_files; i++) {
        if (fd_file_at_const(table, i)->in_use) count++;
    }
    return count;
}

static uint64_t fd_count_active_descriptors(const WuBuOSFdTable *table)
{
    uint64_t count = 0u;
    for (uint32_t ti = 0u; ti < table->cfg.max_tasks; ti++) {
        const WuBuOSFdTaskImpl *task = fd_task_at_const(table, ti);
        if (!task->in_use) continue;
        for (uint32_t si = 0u; si < task->fd_cap; si++) {
            if (task->slots[si].active) count++;
        }
    }
    return count;
}

static uint64_t fd_count_live_tasks(const WuBuOSFdTable *table)
{
    uint64_t count = 0u;
    for (uint32_t ti = 0u; ti < table->cfg.max_tasks; ti++) {
        if (fd_task_at_const(table, ti)->in_use) count++;
    }
    return count;
}

static uint32_t fd_find_free_file(const WuBuOSFdTable *table)
{
    for (uint32_t i = 0u; i < table->cfg.max_open_files; i++) {
        if (!fd_file_at_const(table, i)->in_use) return i;
    }
    return UINT32_MAX;
}

static uint32_t fd_find_free_slot(const WuBuOSFdTaskImpl *task)
{
    for (uint32_t i = 0u; i < task->fd_cap; i++) {
        if (!task->slots[i].active) return i;
    }
    return UINT32_MAX;
}

void wubu_os_fd_table_default_config(WuBuOSFdTableCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_tasks = 16u;
    cfg->max_open_files = 64u;
    cfg->max_task_fd_cap = 16u;
    cfg->trace_capacity = 256u;
    cfg->token_origin = 1u;
}

static bool fd_alloc_overflow(uint64_t count, size_t elem_size)
{
    return elem_size != 0u && count > (uint64_t)(SIZE_MAX / elem_size);
}

int wubu_os_fd_table_validate_config(const WuBuOSFdTableCfg *cfg)
{
    if (!cfg) return WUBU_OS_FD_EINVAL;
    if (cfg->max_tasks == 0u || cfg->max_open_files == 0u ||
        cfg->max_task_fd_cap == 0u || cfg->trace_capacity == 0u) {
        return WUBU_OS_FD_EINVAL;
    }
    if (cfg->token_origin == 0u) return WUBU_OS_FD_EINVAL;
    if (fd_alloc_overflow((uint64_t)cfg->max_tasks, sizeof(WuBuOSFdTask))) {
        return WUBU_OS_FD_EINVAL;
    }
    if (fd_alloc_overflow((uint64_t)cfg->max_open_files,
                          sizeof(WuBuOSFdOpenFile))) {
        return WUBU_OS_FD_EINVAL;
    }
    if (fd_alloc_overflow((uint64_t)cfg->trace_capacity,
                          sizeof(WuBuOSFdTraceRecord))) {
        return WUBU_OS_FD_EINVAL;
    }
    if (fd_alloc_overflow((uint64_t)cfg->max_task_fd_cap,
                          sizeof(WuBuOSFdSlot))) {
        return WUBU_OS_FD_EINVAL;
    }
    return WUBU_OS_FD_OK;
}

int wubu_os_fd_table_init(WuBuOSFdTable *table, const WuBuOSFdTableCfg *cfg)
{
    if (!table || !cfg) return WUBU_OS_FD_EINVAL;
    memset(table, 0, sizeof(*table));
    int vrc = wubu_os_fd_table_validate_config(cfg);
    if (vrc != WUBU_OS_FD_OK) return vrc;

    table->cfg = *cfg;
    table->tasks = (WuBuOSFdTask *)calloc(cfg->max_tasks, sizeof(WuBuOSFdTask));
    table->files = (WuBuOSFdOpenFile *)calloc(cfg->max_open_files,
                                               sizeof(WuBuOSFdOpenFile));
    table->trace = (WuBuOSFdTraceRecord *)calloc(
        cfg->trace_capacity, sizeof(WuBuOSFdTraceRecord));
    if (!table->tasks || !table->files || !table->trace) {
        wubu_os_fd_table_destroy(table);
        return WUBU_OS_FD_ENOMEM;
    }
    table->next_token = cfg->token_origin;
    table->next_open_seq = 0u;
    table->ready = true;
    return WUBU_OS_FD_OK;
}

void wubu_os_fd_table_destroy(WuBuOSFdTable *table)
{
    if (!table) return;
    if (table->tasks) {
        for (uint32_t ti = 0u; ti < table->cfg.max_tasks; ti++) {
            WuBuOSFdTaskImpl *task = fd_task_at(table, ti);
            free(task->task_id);
            free(task->slots);
            task->task_id = NULL;
            task->slots = NULL;
            task->in_use = false;
        }
    }
    free(table->tasks);
    free(table->files);
    free(table->trace);
    table->tasks = NULL;
    table->files = NULL;
    table->trace = NULL;
    table->trace_count = 0u;
    table->ready = false;
}

int wubu_os_fd_table_add_task(WuBuOSFdTable *table, const char *task_id,
                              uint32_t fd_cap, uint32_t *out_task)
{
    if (!table || !table->ready || !task_id || task_id[0] == '\0' ||
        !out_task || fd_cap == 0u || fd_cap > table->cfg.max_task_fd_cap) {
        return WUBU_OS_FD_EINVAL;
    }
    size_t id_len = fd_bounded_strlen(task_id, WUBU_OS_FD_TABLE_TASK_NAME_MAX);
    if (id_len == 0u || id_len >= WUBU_OS_FD_TABLE_TASK_NAME_MAX) {
        return WUBU_OS_FD_EINVAL;
    }

    uint32_t free_index = UINT32_MAX;
    for (uint32_t ti = 0u; ti < table->cfg.max_tasks; ti++) {
        WuBuOSFdTaskImpl *task = fd_task_at(table, ti);
        if (task->in_use && task->task_id &&
            strcmp(task->task_id, task_id) == 0) {
            return WUBU_OS_FD_EEXIST;
        }
        if (!task->in_use && free_index == UINT32_MAX) free_index = ti;
    }
    if (free_index == UINT32_MAX) return WUBU_OS_FD_EBOUND;

    WuBuOSFdSlot *slots = (WuBuOSFdSlot *)calloc(fd_cap, sizeof(WuBuOSFdSlot));
    char *copy = fd_dup_string(task_id, id_len);
    if (!slots || !copy) {
        free(slots);
        free(copy);
        return WUBU_OS_FD_ENOMEM;
    }

    WuBuOSFdTaskImpl *task = fd_task_at(table, free_index);
    memset(task, 0, sizeof(*task));
    task->in_use = true;
    task->task_id = copy;
    task->task_digest = fd_name_digest(copy);
    task->fd_cap = fd_cap;
    task->active_count = 0u;
    task->slots = slots;
    *out_task = free_index;
    return WUBU_OS_FD_OK;
}

int wubu_os_fd_table_release_task(WuBuOSFdTable *table, uint32_t task_index)
{
    if (!table || !table->ready) return WUBU_OS_FD_EINVAL;
    if (task_index >= table->cfg.max_tasks ||
        !fd_task_at(table, task_index)->in_use) {
        return WUBU_OS_FD_ETASK;
    }
    WuBuOSFdTaskImpl *task = fd_task_at(table, task_index);
    for (uint32_t si = 0u; si < task->fd_cap; si++) {
        WuBuOSFdSlot *slot = &task->slots[si];
        if (!slot->active) continue;
        WuBuOSFdOpenFileImpl *file = fd_file_at(table, slot->file_index);
        uint64_t object = file->object;
        uint32_t flags = file->flags;
        if (file->refcount == 0u) {
            fd_trace_append(table, task_index, task->task_digest,
                            WUBU_OS_FD_OP_CLOSE, WUBU_OS_FD_REASON_BOUND,
                            false, slot->token, object, flags, 0u);
            return WUBU_OS_FD_EBOUND;
        }
        file->refcount--;
        uint64_t remaining = file->refcount;
        if (remaining == 0u) {
            file->in_use = false;
            file->object = 0u;
            file->flags = 0u;
        }
        slot->active = false;
        slot->retired_token = slot->token;
        slot->token = 0u;
        slot->file_index = 0u;
        task->active_count--;
        table->stats.close_allowed++;
        fd_trace_append(table, task_index, task->task_digest,
                        WUBU_OS_FD_OP_CLOSE, WUBU_OS_FD_REASON_ALLOW,
                        true, slot->retired_token, object, flags, remaining);
    }
    free(task->slots);
    free(task->task_id);
    memset(task, 0, sizeof(*task));
    return WUBU_OS_FD_OK;
}

int wubu_os_fd_table_task_cap(const WuBuOSFdTable *table, uint32_t task,
                              uint32_t *out_cap)
{
    if (!table || !table->ready || !out_cap || task >= table->cfg.max_tasks) {
        return WUBU_OS_FD_EINVAL;
    }
    const WuBuOSFdTaskImpl *impl = fd_task_at_const(table, task);
    if (!impl->in_use) return WUBU_OS_FD_ETASK;
    *out_cap = impl->fd_cap;
    return WUBU_OS_FD_OK;
}

int wubu_os_fd_table_task_active(const WuBuOSFdTable *table, uint32_t task,
                                 uint32_t *out_active)
{
    if (!table || !table->ready || !out_active || task >= table->cfg.max_tasks) {
        return WUBU_OS_FD_EINVAL;
    }
    const WuBuOSFdTaskImpl *impl = fd_task_at_const(table, task);
    if (!impl->in_use) return WUBU_OS_FD_ETASK;
    *out_active = impl->active_count;
    return WUBU_OS_FD_OK;
}

int wubu_os_fd_table_open(WuBuOSFdTable *table, uint32_t task,
                          uint64_t object, uint32_t flags,
                          uint64_t *out_fd)
{
    if (!table || !table->ready || !out_fd) return WUBU_OS_FD_EINVAL;
    *out_fd = 0u;
    table->stats.opens++;

    if (task >= table->cfg.max_tasks ||
        !fd_task_at(table, task)->in_use) {
        return fd_trace_deny(table, task, 0u, WUBU_OS_FD_OP_OPEN,
                             WUBU_OS_FD_REASON_TASK, 0u, object, flags, 0u,
                             WUBU_OS_FD_ETASK);
    }
    WuBuOSFdTaskImpl *impl = fd_task_at(table, task);
    bool cap_exceeded = impl->active_count >= impl->fd_cap;
    if (cap_exceeded) {
        table->stats.open_cap_denied++;
        return fd_trace_deny(table, task, impl->task_digest,
                             WUBU_OS_FD_OP_OPEN, WUBU_OS_FD_REASON_CAP, 0u,
                             object, flags, 0u, WUBU_OS_FD_ECAP);
    }
    if (table->next_token == 0u) {
        return fd_trace_deny(table, task, impl->task_digest,
                             WUBU_OS_FD_OP_OPEN, WUBU_OS_FD_REASON_BOUND, 0u,
                             object, flags, 0u, WUBU_OS_FD_EBOUND);
    }
    uint32_t file_index = fd_find_free_file(table);
    if (file_index == UINT32_MAX) {
        table->stats.open_full_denied++;
        return fd_trace_deny(table, task, impl->task_digest,
                             WUBU_OS_FD_OP_OPEN, WUBU_OS_FD_REASON_FULL, 0u,
                             object, flags, 0u, WUBU_OS_FD_EFULL);
    }
    uint32_t slot_index = fd_find_free_slot(impl);
    if (slot_index == UINT32_MAX) {
        table->stats.open_cap_denied++;
        return fd_trace_deny(table, task, impl->task_digest,
                             WUBU_OS_FD_OP_OPEN, WUBU_OS_FD_REASON_CAP, 0u,
                             object, flags, 0u, WUBU_OS_FD_ECAP);
    }

    WuBuOSFdOpenFileImpl *file = fd_file_at(table, file_index);
    file->in_use = true;
    file->refcount = 1u;
    file->object = object;
    file->flags = flags;
    file->open_seq = table->next_open_seq++;

    uint64_t token = table->next_token++;
    WuBuOSFdSlot *slot = &impl->slots[slot_index];
    slot->active = true;
    slot->token = token;
    slot->file_index = file_index;
    impl->active_count++;

    table->stats.open_allowed++;
    table->stats.descriptor_tokens_issued++;
    uint64_t active_files = fd_count_active_files(table);
    if (active_files > table->stats.peak_open_files) {
        table->stats.peak_open_files = active_files;
    }
    if (file->refcount > table->stats.peak_refcount) {
        table->stats.peak_refcount = file->refcount;
    }
    *out_fd = token;
    fd_trace_append(table, task, impl->task_digest, WUBU_OS_FD_OP_OPEN,
                    WUBU_OS_FD_REASON_ALLOW, true, token, object, flags,
                    file->refcount);
    return WUBU_OS_FD_OK;
}

int wubu_os_fd_table_dup(WuBuOSFdTable *table, uint32_t task,
                         uint64_t src_fd, uint64_t *out_fd)
{
    if (!table || !table->ready || !out_fd) return WUBU_OS_FD_EINVAL;
    *out_fd = 0u;
    table->stats.dups++;

    if (task >= table->cfg.max_tasks ||
        !fd_task_at(table, task)->in_use) {
        return fd_trace_deny(table, task, 0u, WUBU_OS_FD_OP_DUP,
                             WUBU_OS_FD_REASON_TASK, src_fd, 0u, 0u, 0u,
                             WUBU_OS_FD_ETASK);
    }
    WuBuOSFdTaskImpl *impl = fd_task_at(table, task);
    FdResolved resolved;
    fd_resolve_token(table, src_fd, &resolved);
    if (!resolved.found_active) {
        table->stats.dup_denied++;
        WuBuOSFdReason reason = resolved.found_retired
            ? WUBU_OS_FD_REASON_DOUBLE_CLOSE
            : WUBU_OS_FD_REASON_UNKNOWN;
        int rc = resolved.found_retired ? WUBU_OS_FD_ECLOSED
                                        : WUBU_OS_FD_EUNKNOWN;
        return fd_trace_deny(table, task, impl->task_digest,
                             WUBU_OS_FD_OP_DUP, reason, src_fd, 0u, 0u, 0u,
                             rc);
    }
    if (resolved.owner_task != task) {
        table->stats.dup_denied++;
        return fd_trace_deny(table, task, impl->task_digest,
                             WUBU_OS_FD_OP_DUP, WUBU_OS_FD_REASON_FOREIGN,
                             src_fd, 0u, 0u, 0u, WUBU_OS_FD_EFOREIGN);
    }
    if (impl->active_count >= impl->fd_cap) {
        table->stats.dup_denied++;
        return fd_trace_deny(table, task, impl->task_digest,
                             WUBU_OS_FD_OP_DUP, WUBU_OS_FD_REASON_CAP,
                             src_fd, 0u, 0u, 0u, WUBU_OS_FD_ECAP);
    }
    if (table->next_token == 0u) {
        table->stats.dup_denied++;
        return fd_trace_deny(table, task, impl->task_digest,
                             WUBU_OS_FD_OP_DUP, WUBU_OS_FD_REASON_BOUND,
                             src_fd, 0u, 0u, 0u, WUBU_OS_FD_EBOUND);
    }
    uint32_t slot_index = fd_find_free_slot(impl);
    if (slot_index == UINT32_MAX) {
        table->stats.dup_denied++;
        return fd_trace_deny(table, task, impl->task_digest,
                             WUBU_OS_FD_OP_DUP, WUBU_OS_FD_REASON_CAP,
                             src_fd, 0u, 0u, 0u, WUBU_OS_FD_ECAP);
    }

    WuBuOSFdOpenFileImpl *file = fd_file_at(table, resolved.file_index);
    if (file->refcount == UINT64_MAX) {
        table->stats.dup_denied++;
        return fd_trace_deny(table, task, impl->task_digest,
                             WUBU_OS_FD_OP_DUP, WUBU_OS_FD_REASON_BOUND,
                             src_fd, file->object, file->flags, file->refcount,
                             WUBU_OS_FD_EBOUND);
    }
    file->refcount++;

    uint64_t token = table->next_token++;
    WuBuOSFdSlot *slot = &impl->slots[slot_index];
    slot->active = true;
    slot->token = token;
    slot->file_index = resolved.file_index;
    impl->active_count++;

    table->stats.dup_allowed++;
    table->stats.descriptor_tokens_issued++;
    if (file->refcount > table->stats.peak_refcount) {
        table->stats.peak_refcount = file->refcount;
    }
    *out_fd = token;
    fd_trace_append(table, task, impl->task_digest, WUBU_OS_FD_OP_DUP,
                    WUBU_OS_FD_REASON_ALLOW, true, token, file->object,
                    file->flags, file->refcount);
    return WUBU_OS_FD_OK;
}

int wubu_os_fd_table_close(WuBuOSFdTable *table, uint32_t task,
                           uint64_t fd)
{
    if (!table || !table->ready) return WUBU_OS_FD_EINVAL;
    table->stats.closes++;

    if (task >= table->cfg.max_tasks ||
        !fd_task_at(table, task)->in_use) {
        return fd_trace_deny(table, task, 0u, WUBU_OS_FD_OP_CLOSE,
                             WUBU_OS_FD_REASON_TASK, fd, 0u, 0u, 0u,
                             WUBU_OS_FD_ETASK);
    }
    WuBuOSFdTaskImpl *impl = fd_task_at(table, task);
    FdResolved resolved;
    fd_resolve_token(table, fd, &resolved);
    if (!resolved.found_active) {
        if (resolved.found_retired) {
            table->stats.close_double_denied++;
            return fd_trace_deny(table, task, impl->task_digest,
                                 WUBU_OS_FD_OP_CLOSE,
                                 WUBU_OS_FD_REASON_DOUBLE_CLOSE, fd, 0u, 0u,
                                 0u, WUBU_OS_FD_ECLOSED);
        }
        table->stats.close_unknown_denied++;
        return fd_trace_deny(table, task, impl->task_digest,
                             WUBU_OS_FD_OP_CLOSE, WUBU_OS_FD_REASON_UNKNOWN,
                             fd, 0u, 0u, 0u, WUBU_OS_FD_EUNKNOWN);
    }
    if (resolved.owner_task != task) {
        table->stats.close_foreign_denied++;
        const WuBuOSFdOpenFileImpl *file = fd_file_at_const(table,
                                                            resolved.file_index);
        return fd_trace_deny(table, task, impl->task_digest,
                             WUBU_OS_FD_OP_CLOSE, WUBU_OS_FD_REASON_FOREIGN,
                             fd, file->object, file->flags, file->refcount,
                             WUBU_OS_FD_EFOREIGN);
    }

    WuBuOSFdSlot *slot = &impl->slots[resolved.slot_index];
    WuBuOSFdOpenFileImpl *file = fd_file_at(table, resolved.file_index);
    if (file->refcount == 0u) {
        return fd_trace_deny(table, task, impl->task_digest,
                             WUBU_OS_FD_OP_CLOSE, WUBU_OS_FD_REASON_BOUND,
                             fd, file->object, file->flags, 0u,
                             WUBU_OS_FD_EBOUND);
    }
    uint64_t object = file->object;
    uint32_t flags = file->flags;
    file->refcount--;
    uint64_t remaining = file->refcount;
    if (remaining == 0u) {
        file->in_use = false;
        file->object = 0u;
        file->flags = 0u;
    }
    slot->active = false;
    slot->retired_token = fd;
    slot->token = 0u;
    slot->file_index = 0u;
    impl->active_count--;
    table->stats.close_allowed++;
    fd_trace_append(table, task, impl->task_digest, WUBU_OS_FD_OP_CLOSE,
                    WUBU_OS_FD_REASON_ALLOW, true, fd, object, flags,
                    remaining);
    return WUBU_OS_FD_OK;
}

int wubu_os_fd_table_get(const WuBuOSFdTable *table, uint32_t task,
                         uint64_t fd, WuBuOSFdInfo *out)
{
    if (!table || !table->ready || !out) return WUBU_OS_FD_EINVAL;
    memset(out, 0, sizeof(*out));
    if (task >= table->cfg.max_tasks ||
        !fd_task_at_const(table, task)->in_use) {
        return WUBU_OS_FD_ETASK;
    }
    FdResolved resolved;
    fd_resolve_token(table, fd, &resolved);
    if (!resolved.found_active) {
        if (resolved.found_retired) return WUBU_OS_FD_ECLOSED;
        return WUBU_OS_FD_EUNKNOWN;
    }
    if (resolved.owner_task != task) return WUBU_OS_FD_EFOREIGN;
    const WuBuOSFdOpenFileImpl *file = fd_file_at_const(table,
                                                        resolved.file_index);
    out->task_index = resolved.owner_task;
    out->slot_index = resolved.slot_index;
    out->token = fd;
    out->object = file->object;
    out->flags = file->flags;
    out->open_seq = file->open_seq;
    out->refcount = file->refcount;
    return WUBU_OS_FD_OK;
}

size_t wubu_os_fd_table_trace_count(const WuBuOSFdTable *table)
{
    if (!table || !table->ready) return 0u;
    return table->trace_count;
}

int wubu_os_fd_table_trace_get(const WuBuOSFdTable *table, size_t index,
                               WuBuOSFdTraceRecord *out)
{
    if (!table || !table->ready || !out ||
        index >= table->trace_count) {
        return WUBU_OS_FD_EINVAL;
    }
    *out = table->trace[index];
    return WUBU_OS_FD_OK;
}

int wubu_os_fd_table_trace_digest(const WuBuOSFdTable *table,
                                  uint64_t *out_digest)
{
    if (!table || !table->ready || !out_digest) return WUBU_OS_FD_EINVAL;
    uint64_t hash = FD_FNV_OFFSET;
    for (size_t i = 0u; i < table->trace_count; i++) {
        hash = fd_trace_mix(hash, &table->trace[i]);
    }
    *out_digest = hash;
    return WUBU_OS_FD_OK;
}

int wubu_os_fd_table_trace_replay(const WuBuOSFdTable *table,
                                  WuBuOSFdReplayReport *out)
{
    if (!table || !table->ready || !out) return WUBU_OS_FD_EINVAL;
    memset(out, 0, sizeof(*out));

    uint64_t hash = FD_FNV_OFFSET;
    uint64_t expected_seq = 0u;
    bool seq_ok = true;
    bool reason_ok = true;
    for (size_t i = 0u; i < table->trace_count; i++) {
        const WuBuOSFdTraceRecord *record = &table->trace[i];
        if (record->seq != expected_seq) seq_ok = false;
        expected_seq = record->seq + 1u;
        bool should_allow = record->reason == (uint32_t)WUBU_OS_FD_REASON_ALLOW;
        bool valid_op = record->op >= (uint32_t)WUBU_OS_FD_OP_OPEN &&
                        record->op <= (uint32_t)WUBU_OS_FD_OP_DUP;
        if (record->allowed != should_allow || !valid_op) reason_ok = false;
        if (record->allowed) {
            out->allowed++;
        } else {
            out->denied++;
            switch ((WuBuOSFdReason)record->reason) {
            case WUBU_OS_FD_REASON_CAP:
                out->cap_denied++;
                break;
            case WUBU_OS_FD_REASON_FULL:
                out->full_denied++;
                break;
            case WUBU_OS_FD_REASON_UNKNOWN:
                out->unknown_denied++;
                break;
            case WUBU_OS_FD_REASON_FOREIGN:
                out->foreign_denied++;
                break;
            case WUBU_OS_FD_REASON_DOUBLE_CLOSE:
                out->double_close_denied++;
                break;
            case WUBU_OS_FD_REASON_ALLOW:
            case WUBU_OS_FD_REASON_TASK:
            case WUBU_OS_FD_REASON_BOUND:
            case WUBU_OS_FD_REASON_INVALID:
                break;
            default:
                reason_ok = false;
                break;
            }
        }
        hash = fd_trace_mix(hash, record);
    }

    uint64_t direct = 0u;
    int drc = wubu_os_fd_table_trace_digest(table, &direct);
    out->records = table->trace_count;
    out->dropped = table->stats.trace_dropped;
    out->digest = hash;
    out->seq_contiguous = seq_ok;
    out->allowed_reason_consistent = reason_ok;
    out->digest_matches = (drc == WUBU_OS_FD_OK && direct == hash);
    out->ok = seq_ok && reason_ok && out->digest_matches &&
              table->trace_count <= (size_t)table->cfg.trace_capacity;
    return out->ok ? WUBU_OS_FD_OK : WUBU_OS_FD_EBOUND;
}

void wubu_os_fd_table_stats(const WuBuOSFdTable *table,
                            WuBuOSFdTableStats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!table || !table->ready) return;
    *out = table->stats;
    out->active_descriptors = fd_count_active_descriptors(table);
    out->active_open_files = fd_count_active_files(table);
    out->live_tasks = fd_count_live_tasks(table);
    out->trace_records = (uint64_t)table->trace_count;
}

const char *wubu_os_fd_table_op_name(WuBuOSFdOp op)
{
    switch (op) {
    case WUBU_OS_FD_OP_OPEN:  return "open";
    case WUBU_OS_FD_OP_CLOSE: return "close";
    case WUBU_OS_FD_OP_DUP:   return "dup";
    }
    return "unknown";
}

const char *wubu_os_fd_table_reason_name(WuBuOSFdReason reason)
{
    switch (reason) {
    case WUBU_OS_FD_REASON_ALLOW:        return "allow";
    case WUBU_OS_FD_REASON_CAP:          return "cap";
    case WUBU_OS_FD_REASON_FULL:         return "full";
    case WUBU_OS_FD_REASON_UNKNOWN:      return "unknown";
    case WUBU_OS_FD_REASON_FOREIGN:      return "foreign";
    case WUBU_OS_FD_REASON_DOUBLE_CLOSE: return "double_close";
    case WUBU_OS_FD_REASON_TASK:         return "task";
    case WUBU_OS_FD_REASON_BOUND:        return "bound";
    case WUBU_OS_FD_REASON_INVALID:      return "invalid";
    }
    return "invalid";
}
