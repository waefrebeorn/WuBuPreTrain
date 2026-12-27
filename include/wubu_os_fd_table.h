/*
 * wubu_os_fd_table.h -- Per-task open-file descriptor table for WuBuOS.
 *
 * The table separates two layers, mirroring a classical UNIX file table:
 *
 *   1. Per-task descriptor slots bounded by a configurable cap.  Every open
 *      or dup consumes one slot for its calling task; an open past the cap is
 *      denied fail-closed with WUBU_OS_FD_ECAP.
 *   2. Open-file descriptions shared by a reference count.  Each open creates
 *      one description with refcount 1; dup adds another descriptor reference;
 *      close drops one refcount and only recycles the description at zero.
 *
 * Descriptors are opaque, globally unique tokens instead of raw per-task
 * indices so a close can distinguish an untracked token, a double close, and
 * a token owned by another task.  No foreign or retired descriptor is ever
 * mutated.
 *
 * Every allow/deny decision is appended to a bounded deterministic trace so a
 * later wizard-training loop can learn open/close policy from decisions.  The
 * trace digest and replay report verify sequence continuity and decision
 * consistency without re-implementing any other WuBuOS subsystem.
 *
 * All capacities, trace bounds and token origin are carried by
 * WuBuOSFdTableCfg; nothing is compiled into the module.  The object id passed
 * to open is opaque and is not a path or a restricted-view handle.
 */
#ifndef WUBU_OS_FD_TABLE_H
#define WUBU_OS_FD_TABLE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "wubu_os.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_FD_TABLE_TASK_NAME_MAX 96u

/* Descriptor-table status codes (negative, disjoint from other WuBuOS lanes). */
#define WUBU_OS_FD_OK        0
#define WUBU_OS_FD_EINVAL    (-30)
#define WUBU_OS_FD_ENOMEM    (-31)
#define WUBU_OS_FD_ECAP      (-32)  /* caller task would exceed its fd cap      */
#define WUBU_OS_FD_EFULL     (-33)  /* global open-file description table full  */
#define WUBU_OS_FD_EUNKNOWN  (-34)  /* token was never issued                   */
#define WUBU_OS_FD_EFOREIGN  (-35)  /* token belongs to a different task        */
#define WUBU_OS_FD_ECLOSED   (-36)  /* token was already closed (double close)  */
#define WUBU_OS_FD_ETASK     (-37)  /* task handle is not active                */
#define WUBU_OS_FD_EBOUND    (-38)  /* trace/token bound exhausted              */
#define WUBU_OS_FD_EEXIST    (-39)  /* duplicate task id                        */

typedef enum {
    WUBU_OS_FD_OP_OPEN  = 1,
    WUBU_OS_FD_OP_CLOSE = 2,
    WUBU_OS_FD_OP_DUP   = 3
} WuBuOSFdOp;

typedef enum {
    WUBU_OS_FD_REASON_ALLOW        = 0,
    WUBU_OS_FD_REASON_CAP          = 1,
    WUBU_OS_FD_REASON_FULL         = 2,
    WUBU_OS_FD_REASON_UNKNOWN      = 3,
    WUBU_OS_FD_REASON_FOREIGN      = 4,
    WUBU_OS_FD_REASON_DOUBLE_CLOSE = 5,
    WUBU_OS_FD_REASON_TASK         = 6,
    WUBU_OS_FD_REASON_BOUND        = 7,
    WUBU_OS_FD_REASON_INVALID      = 8
} WuBuOSFdReason;

typedef struct {
    uint32_t max_tasks;          /* task slots in the table                  */
    uint32_t max_open_files;     /* global open-file descriptions            */
    uint32_t max_task_fd_cap;    /* largest per-task descriptor cap accepted */
    uint32_t trace_capacity;     /* retained decision records                */
    uint64_t token_origin;       /* first issued token; must be non-zero     */
} WuBuOSFdTableCfg;

typedef struct {
    uint32_t task_index;
    uint32_t slot_index;
    uint64_t token;
    uint64_t object;
    uint32_t flags;
    uint64_t open_seq;
    uint64_t refcount;
} WuBuOSFdInfo;

typedef struct {
    uint64_t seq;
    uint64_t task_digest;
    uint64_t token;
    uint64_t object;
    uint64_t refcount;
    uint32_t task_index;
    uint32_t flags;
    uint32_t op;
    uint32_t reason;
    bool     allowed;
} WuBuOSFdTraceRecord;

typedef struct {
    uint64_t records;
    uint64_t allowed;
    uint64_t denied;
    uint64_t cap_denied;
    uint64_t full_denied;
    uint64_t unknown_denied;
    uint64_t foreign_denied;
    uint64_t double_close_denied;
    uint64_t dropped;
    uint64_t digest;
    bool     seq_contiguous;
    bool     allowed_reason_consistent;
    bool     digest_matches;
    bool     ok;
} WuBuOSFdReplayReport;

typedef struct {
    uint64_t opens;
    uint64_t open_allowed;
    uint64_t open_cap_denied;
    uint64_t open_full_denied;
    uint64_t closes;
    uint64_t close_allowed;
    uint64_t close_unknown_denied;
    uint64_t close_foreign_denied;
    uint64_t close_double_denied;
    uint64_t dups;
    uint64_t dup_allowed;
    uint64_t dup_denied;
    uint64_t cap_overflow_accept_count;
    uint64_t foreign_close_accept_count;
    uint64_t double_close_accept_count;
    uint64_t descriptor_tokens_issued;
    uint64_t active_descriptors;
    uint64_t active_open_files;
    uint64_t peak_open_files;
    uint64_t peak_refcount;
    uint64_t live_tasks;
    uint64_t trace_records;
    uint64_t trace_dropped;
} WuBuOSFdTableStats;

typedef struct WuBuOSFdTask WuBuOSFdTask;
typedef struct WuBuOSFdOpenFile WuBuOSFdOpenFile;

typedef struct {
    WuBuOSFdTableCfg cfg;
    WuBuOSFdTask *tasks;
    WuBuOSFdOpenFile *files;
    WuBuOSFdTraceRecord *trace;
    size_t trace_count;
    uint64_t next_token;
    uint64_t next_open_seq;
    WuBuOSFdTableStats stats;
    bool ready;
} WuBuOSFdTable;

void  wubu_os_fd_table_default_config(WuBuOSFdTableCfg *cfg);
int   wubu_os_fd_table_validate_config(const WuBuOSFdTableCfg *cfg);
int   wubu_os_fd_table_init(WuBuOSFdTable *table, const WuBuOSFdTableCfg *cfg);
void  wubu_os_fd_table_destroy(WuBuOSFdTable *table);

int   wubu_os_fd_table_add_task(WuBuOSFdTable *table, const char *task_id,
                                uint32_t fd_cap, uint32_t *out_task);
int   wubu_os_fd_table_release_task(WuBuOSFdTable *table, uint32_t task);
int   wubu_os_fd_table_task_cap(const WuBuOSFdTable *table, uint32_t task,
                                uint32_t *out_cap);
int   wubu_os_fd_table_task_active(const WuBuOSFdTable *table, uint32_t task,
                                   uint32_t *out_active);

int   wubu_os_fd_table_open(WuBuOSFdTable *table, uint32_t task,
                            uint64_t object, uint32_t flags,
                            uint64_t *out_fd);
int   wubu_os_fd_table_dup(WuBuOSFdTable *table, uint32_t task,
                           uint64_t src_fd, uint64_t *out_fd);
int   wubu_os_fd_table_close(WuBuOSFdTable *table, uint32_t task,
                             uint64_t fd);
int   wubu_os_fd_table_get(const WuBuOSFdTable *table, uint32_t task,
                           uint64_t fd, WuBuOSFdInfo *out);

size_t wubu_os_fd_table_trace_count(const WuBuOSFdTable *table);
int   wubu_os_fd_table_trace_get(const WuBuOSFdTable *table, size_t index,
                                 WuBuOSFdTraceRecord *out);
int   wubu_os_fd_table_trace_digest(const WuBuOSFdTable *table,
                                    uint64_t *out_digest);
int   wubu_os_fd_table_trace_replay(const WuBuOSFdTable *table,
                                    WuBuOSFdReplayReport *out);

void  wubu_os_fd_table_stats(const WuBuOSFdTable *table,
                             WuBuOSFdTableStats *out);
const char *wubu_os_fd_table_op_name(WuBuOSFdOp op);
const char *wubu_os_fd_table_reason_name(WuBuOSFdReason reason);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_FD_TABLE_H */
