/*
 * wubu_os.h -- WuBuOS: a small LLM-agent kernel substrate.
 *
 * The kernel composes the existing WuBu KVFS pager (KV page mount + storage),
 * the WuBuHive mesh bounded queue (deterministic scheduler), and the exact
 * symbolic evaluator (trapped tool syscalls) behind a typed syscall ABI.
 * Every queue bound, worker count, KV budget, manifold parameter and policy
 * is supplied through WuBuOSConfig; nothing is compiled into the module.
 */
#ifndef WUBU_OS_H
#define WUBU_OS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "wubu_hive_mesh.h"
#include "wubu_kvfs_pager.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_OK      0
#define WUBU_OS_EINVAL  (-1)
#define WUBU_OS_ENOMEM  (-2)
#define WUBU_OS_EBOUND  (-3)
#define WUBU_OS_EIO     (-4)
#define WUBU_OS_ECRC    (-5)
#define WUBU_OS_EUNSAFE (-6)
#define WUBU_OS_EPERF   (-7)
#define WUBU_OS_EBUDGET (-8)
#define WUBU_OS_SAFETY_PATH_MAX 512u

#define WUBU_OS_ROOT_TASK_ID 1ull

typedef enum {
    WUBU_OS_POLICY_ROUND_ROBIN = 0,
    WUBU_OS_POLICY_LEAST_LOADED = 1,
    WUBU_OS_POLICY_AFFINITY = 2
} WuBuOSPolicy;

typedef enum {
    WUBU_OS_SYSCALL_NOP = 0,
    WUBU_OS_SYSCALL_GENERATE = 1,
    WUBU_OS_SYSCALL_MEM_MOUNT = 2,
    WUBU_OS_SYSCALL_KV_STORE = 3,
    WUBU_OS_SYSCALL_KV_FETCH = 4,
    WUBU_OS_SYSCALL_TOOL_EXEC = 5,
    WUBU_OS_SYSCALL_SCHED_YIELD = 6,
    WUBU_OS_SYSCALL_SHELL_EXEC = 7,
    WUBU_OS_SYSCALL_EGRESS = 8
} WuBuOSSyscallOp;

typedef struct {
    uint32_t queue_depth;              /* bounded scheduler queue (power of two) */
    uint32_t workers;                  /* worker lanes                          */
    uint32_t policy;                   /* WuBuOSPolicy                          */
    size_t   kv_budget_bytes;          /* retained KV resident byte bound       */
    uint32_t kv_layers;                /* KV mount geometry                     */
    uint32_t kv_d_model;
    uint32_t kv_page_tokens;
    uint32_t kv_ram_pages;
    uint32_t kv_quant_mode;            /* WuBuKVFSPagerQuantMode                */
    uint32_t kv_max_ctx;
    uint32_t kv_max_gen;
    uint32_t kv_top_k;
    uint32_t kv_search_beam;
    uint32_t kv_index_fanout;
    uint32_t kv_prefetch_depth;
    uint32_t kv_output_ring;
    double   curvature;                /* Poincare ball curvature (config)      */
    double   max_norm2_ratio;
    double   recency_decay;
    double   centrality_weight;
    double   frequency_weight;
    double   recency_weight;
    double   position_weight;
    double   retrieval_recency_weight;
    double   norm_threshold;
    uint32_t tool_max_depth;           /* trapped symbolic tool nesting cap     */
    size_t   tool_max_expr_len;        /* trapped symbolic tool expression cap  */
    uint64_t seed;                     /* deterministic generator seed          */
    uint64_t smoke_syscalls;           /* default deterministic workload size   */
    double   max_dispatch_us;          /* 0 disables the dispatch overhead gate */
    double   max_fairness_skew;        /* max worker share skew                 */
    double   min_tool_reject_rate;     /* minimum malformed-tool reject rate    */
    bool     kv_journal;
    bool     kv_sync;
    bool     kv_recover;
    bool     safety_enabled;           /* core policy boundary enabled          */
    char     safety_work_dir[WUBU_OS_SAFETY_PATH_MAX]; /* empty = temporary   */
    char     kv_dir[WUBU_KVFS_PAGER_PATH_MAX];
} WuBuOSConfig;

typedef struct {
    uint32_t op;                       /* WuBuOSSyscallOp                       */
    uint32_t arg_a;
    uint32_t arg_b;
    uint64_t arg_u64;
    const char *expr;                  /* valid until wubu_os_run_pending       */
    size_t expr_len;
    const char *task_id;               /* optional task scope                   */
    const char *instruction_id;        /* optional reviewed provenance note     */
    const char *target;                /* egress host for EGRESS/SHELL effects  */
    uint16_t target_port;              /* egress port (0 = any)                 */
    uint64_t effect_id;                /* optional trace id (0 = generated)     */
} WuBuOSSyscall;

typedef struct {
    int      rc;
    int64_t  value;
    bool     tool_valid;
} WuBuOSSyscallResult;

typedef struct {
    bool    valid;
    int64_t value;
    char    error[96];
} WuBuOSToolResult;

typedef struct {
    uint64_t syscalls_submitted;
    uint64_t syscalls_dispatched;
    uint64_t syscalls_failed;
    uint64_t queue_overflows;
    uint64_t queue_max_depth;
    uint64_t queue_violations;
    uint64_t fairness_violations;
    double   avg_dispatch_us;
    double   max_worker_share;
    double   min_worker_share;
    double   fairness_skew;
    uint64_t kv_stores;
    uint64_t kv_fetches;
    uint64_t retained_kv_bytes;
    uint64_t peak_kv_bytes;
    uint64_t kv_budget_bytes;
    uint64_t kv_budget_violations;
    uint64_t kv_crc_errors;
    uint64_t tool_execs;
    uint64_t tool_accepted;
    uint64_t tool_rejected;
    uint64_t tool_malformed_total;
    uint64_t tool_malformed_rejected;
    double   tool_reject_rate;
    uint64_t safety_checks;
    uint64_t safety_allowed;
    uint64_t safety_denied;
    uint64_t safety_permission_denied;
    uint64_t safety_egress_denied;
    uint64_t safety_taint_denied;
    uint64_t safety_provenance_denied;
    uint64_t safety_shell_denied;
    uint64_t result_digest;
} WuBuOSStats;

typedef struct WuBuOSSafety WuBuOSSafety;

typedef struct {
    WuBuOSConfig cfg;
    WuBuKVFSPager pager;
    WuBuMeshMpscQueue queue;
    WuBuOSSyscall *slots;
    uint32_t *free_slots;
    uint32_t free_count;
    uint32_t slot_capacity;
    uint64_t *worker_counts;
    uint64_t dispatch_window_ns;
    uint64_t dispatch_window_count;
    uint64_t pager_crc_seen;
    uint64_t result_digest;
    float *scratch_k;
    float *scratch_v;
    float *scratch_page_k;
    float *scratch_page_v;
    WuBuOSSafety *safety;
    WuBuOSStats stats;
    bool ready;
} WuBuOS;

typedef struct {
    bool     ok;
    uint64_t failures;
    uint64_t syscalls;
    uint64_t dispatched;
    uint64_t queue_max_depth;
    uint64_t queue_violations;
    uint64_t queue_overflows;
    double   avg_dispatch_us;
    double   fairness_skew;
    uint64_t fairness_violations;
    uint64_t retained_kv_bytes;
    uint64_t peak_kv_bytes;
    uint64_t kv_budget_violations;
    uint64_t kv_crc_errors;
    double   tool_reject_rate;
    uint64_t tool_malformed_total;
    uint64_t tool_malformed_rejected;
    uint64_t result_digest;
    double   elapsed_sec;
} WuBuOSSmokeReport;

void  wubu_os_default_config(WuBuOSConfig *cfg);
int   wubu_os_validate_config(const WuBuOSConfig *cfg);
int   wubu_os_init(WuBuOS *os, const WuBuOSConfig *cfg);
void  wubu_os_destroy(WuBuOS *os);
int   wubu_os_submit(WuBuOS *os, const WuBuOSSyscall *call);
int   wubu_os_run_pending(WuBuOS *os, uint64_t *out_dispatched);
int   wubu_os_kv_store(WuBuOS *os, uint32_t layer, uint64_t salt, uint64_t *out_pos);
int   wubu_os_kv_fetch(WuBuOS *os, uint32_t layer, uint32_t page_idx,
                       uint64_t *out_checksum);
int   wubu_os_tool_eval(const WuBuOSConfig *cfg, const char *expr, size_t len,
                        WuBuOSToolResult *out);
int   wubu_os_tool_audit(WuBuOS *os);
int   wubu_os_smoke(WuBuOS *os, uint64_t total_syscalls,
                    WuBuOSSmokeReport *out);
void  wubu_os_stats(const WuBuOS *os, WuBuOSStats *out);
const char *wubu_os_policy_name(uint32_t policy);

/* Runtime policy boundary helpers.  Policy state is core-owned and is
 * consulted for every tool, shell and egress syscall. */
int   wubu_os_safety_allow_egress(WuBuOS *os, const char *host, uint16_t port);
int   wubu_os_safety_register_untrusted(WuBuOS *os, const char *task_id,
                                        const void *data, size_t len);
int   wubu_os_safety_review_effect(WuBuOS *os, const char *task_id,
                                   const void *args, size_t len);
int   wubu_os_safety_revoke(WuBuOS *os, uint64_t task_id);
int   wubu_os_provenance_submit(WuBuOS *os, const char *note_id,
                                const char *task_id, const char *content,
                                const char *author, const char *source,
                                const char *source_kind);
int   wubu_os_provenance_review(WuBuOS *os, const char *note_id,
                                const char *reviewer);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_H */