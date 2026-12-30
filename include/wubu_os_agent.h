/*
 * wubu_os_agent.h -- Episode-persistent agentic session layer for WuBuOS.
 *
 * Sits directly on top of the WuBuOS kernel substrate (include/wubu_os.h) and
 * the hierarchical KVFS pager (include/wubu_kvfs_pager.h).  It does NOT
 * re-implement the pager or the syscall ABI: every KV store / fetch / tool
 * execution is routed through wubu_os_kv_store(), wubu_os_kv_fetch(),
 * wubu_os_submit() + wubu_os_run_pending() and wubu_os_tool_eval().
 *
 * The layer adds three MemGPT-style capabilities:
 *
 *   1. Filesystem-as-memory across context resets: a bounded continuation
 *      file lives in an episode-persistent workspace directory and can be
 *      appended, revised and searched.  A context reset drops every in-memory
 *      structure and re-derives the state byte-exactly from disk.
 *   2. Multi-turn tool use: each turn submits a WUBU_OS_SYSCALL_TOOL_EXEC
 *      expression through the exact symbolic evaluator; unsafe expressions
 *      are rejected by wubu_os_tool_audit()/wubu_os_tool_eval() and counted.
 *   3. Crash-safe journal replay: every state mutation is appended as an
 *      atomic record (pending header -> payload -> commit trailer).  Recovery
 *      replays exactly the committed prefix, rolls back a torn tail and
 *      rejects committed-record corruption instead of silently repairing it.
 *
 * All bounds, budgets and interior-ball limits are carried by WuBuOSAgentCfg;
 * nothing is compiled into the module.
 */
#ifndef WUBU_OS_AGENT_H
#define WUBU_OS_AGENT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "wubu_kvfs_pager.h"
#include "wubu_os.h"
#include "wubu_os_audit_log.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_AGENT_PATH_MAX       WUBU_KVFS_PAGER_PATH_MAX
#define WUBU_OS_AGENT_NAME_MAX       128u
#define WUBU_OS_AGENT_SHA256_BYTES   32u

/* Agent-layer status codes (negative, disjoint from the kernel codes). */
#define WUBU_OS_AGENT_ENOTFOUND  (-9)
#define WUBU_OS_AGENT_ECORRUPT   (-10)
#define WUBU_OS_AGENT_EFORMAT    (-11)
#define WUBU_OS_AGENT_EAUDIT     (-12)

typedef enum {
    WUBU_OS_AGENT_MUT_APPEND = 1,
    WUBU_OS_AGENT_MUT_REVISE = 2,
    WUBU_OS_AGENT_MUT_TURN   = 3,
    WUBU_OS_AGENT_MUT_RESET  = 4,
    WUBU_OS_AGENT_MUT_TURN_TRACE = 5
} WuBuOSAgentMutation;

typedef struct {
    WuBuOSConfig os;                                   /* embedded kernel config   */
    char     workspace_root[WUBU_OS_AGENT_PATH_MAX];   /* episode workspace root   */
    char     continuation_name[WUBU_OS_AGENT_NAME_MAX];/* continuation file name   */
    uint32_t max_turns;                                /* bounded tool-turn budget */
    uint32_t context_resets;                           /* expected context resets  */
    uint32_t kv_budget_pages;                          /* agent KV page budget     */
    double   interior_bound;                           /* Poincare interior bound  */
    uint32_t continuation_max_bytes;                   /* bounded continuation cap */
    uint32_t needle_count;                             /* needles in recall probe  */
    uint64_t seed;                                     /* deterministic seed       */
    bool     journal_enabled;                          /* atomic state journal     */
    bool     sync_on_write;                            /* fsync journal/file writes*/
    bool     audit_enabled;                            /* recorder-authored audit  */
    WuBuOSAuditConfig audit;                           /* recorder configuration   */
    uint32_t audit_kind;                               /* audit event kind         */
    uint64_t audit_target;                             /* audit event target       */
} WuBuOSAgentCfg;

typedef struct {
    uint32_t turn;                                     /* 1-based turn number      */
    uint32_t accepted;                                 /* cumulative accepted turns*/
    uint32_t rejected;                                 /* cumulative rejected turns*/
    uint64_t value;                                    /* exact tool result value  */
    bool     tool_valid;                               /* evaluator accepted       */
    bool     schema_valid;                             /* turn envelope schema ok  */
    char     error[96];                                /* evaluator error text     */
} WuBuOSAgentTurnResult;

typedef struct {
    uint64_t records_scanned;
    uint64_t committed_replayed;
    uint64_t rolled_back;
    uint64_t truncated_bytes;
    uint64_t continuation_bytes;
    uint8_t  state_sha256[WUBU_OS_AGENT_SHA256_BYTES];
    uint64_t audit_records;
    uint8_t  audit_head[WUBU_OS_AGENT_SHA256_BYTES];
    bool     audit_verified;
    bool     torn_tail;
    bool     corruption_detected;
    bool     applied;
} WuBuOSAgentRecoveryReport;

typedef struct {
    uint32_t haystack_tokens;
    uint32_t n_needles;
    uint32_t top1_hits;
    uint32_t topk_hits;
    uint32_t pages;
    double   recall;
    bool     payload_verified;
    bool     crc_valid;
} WuBuOSAgentNeedleReport;

typedef struct {
    uint64_t turns;
    uint64_t tool_submitted;
    uint64_t tool_accepted;
    uint64_t tool_rejected;
    uint64_t tool_audit_rejected;
    uint64_t schema_failures;
    uint64_t context_resets;
    uint64_t continuation_writes;
    uint64_t continuation_bytes_written;
    uint64_t continuation_bytes_read;
    uint64_t journal_records;
    uint64_t journal_commits;
    uint64_t journal_replayed;
    uint64_t journal_rollbacks;
    uint64_t kv_stores;
    uint64_t kv_fetches;
    uint64_t last_value;
    uint64_t audit_records;
    uint64_t audit_appended;
    double   max_bn2;
    uint8_t  state_sha256[WUBU_OS_AGENT_SHA256_BYTES];
    uint8_t  audit_head[WUBU_OS_AGENT_SHA256_BYTES];
    bool     audit_verified;
    bool     recovered;
} WuBuOSAgentStats;

typedef struct {
    WuBuOSAgentCfg cfg;
    WuBuOS os;
    char   workspace_dir[WUBU_OS_AGENT_PATH_MAX];
    char   continuation_path[WUBU_OS_AGENT_PATH_MAX + WUBU_OS_AGENT_NAME_MAX + 16u];
    char   journal_path[WUBU_OS_AGENT_PATH_MAX + WUBU_OS_AGENT_NAME_MAX + 16u];
    char   kv_dir[WUBU_KVFS_PAGER_PATH_MAX];
    char  *continuation;
    size_t continuation_len;
    size_t continuation_cap;
    uint32_t turn;
    uint32_t accepted;
    uint32_t rejected;
    uint64_t last_value;
    uint32_t resets;
    uint64_t journal_seq;
    int    journal_fd;
    WuBuOSAuditLog audit;
    bool   audit_ready;
    uint8_t state_sha256[WUBU_OS_AGENT_SHA256_BYTES];
    WuBuOSAgentStats stats;
    bool   ready;
} WuBuOSAgent;

void wubu_os_agent_default_config(WuBuOSAgentCfg *cfg);
int  wubu_os_agent_validate_config(const WuBuOSAgentCfg *cfg);
int  wubu_os_agent_init(WuBuOSAgent *agent, const WuBuOSAgentCfg *cfg);
void wubu_os_agent_destroy(WuBuOSAgent *agent);

/* Filesystem-as-memory: bounded continuation file in the workspace. */
int  wubu_os_agent_continuation_append(WuBuOSAgent *agent, const char *text, size_t len);
int  wubu_os_agent_continuation_revise(WuBuOSAgent *agent, const char *text, size_t len);
int  wubu_os_agent_continuation_search(const WuBuOSAgent *agent, const char *needle,
                                       size_t *out_offset);
int  wubu_os_agent_continuation_read(const WuBuOSAgent *agent, char *out, size_t cap,
                                     size_t *out_len);

/* Drop every in-memory structure and re-derive state from the workspace. */
int  wubu_os_agent_context_reset(WuBuOSAgent *agent);

/* Crash-safe journal replay (committed prefix only; corrupt records rejected). */
int  wubu_os_agent_recover(WuBuOSAgent *agent, WuBuOSAgentRecoveryReport *out);

/* Multi-turn tool use through the trapped WUBU_OS_SYSCALL_TOOL_EXEC syscall. */
int  wubu_os_agent_turn(WuBuOSAgent *agent, const char *expr,
                        WuBuOSAgentTurnResult *out);

/* KV cache memory backed by the WuBuOS pager (episode persistent workspace). */
int  wubu_os_agent_kv_store(WuBuOSAgent *agent, uint64_t salt, uint64_t *out_pos);
int  wubu_os_agent_kv_fetch(WuBuOSAgent *agent, uint32_t page_idx, uint64_t *out_sum);
int  wubu_os_agent_eval_needle(WuBuOSAgent *agent, uint32_t haystack_tokens,
                               WuBuOSAgentNeedleReport *out);

double wubu_os_agent_max_bn2(const WuBuOSAgent *agent);
int  wubu_os_agent_state_digest(const WuBuOSAgent *agent,
                                uint8_t out[WUBU_OS_AGENT_SHA256_BYTES]);
void wubu_os_agent_stats(const WuBuOSAgent *agent, WuBuOSAgentStats *out);

/*
 * Wizard-trace export from the agent journal.  The exporter replays the
 * committed journal prefix and emits canonical `wubu_wizard_trace` JSON Lines
 * using the exact resume provenance chain construction, so
 * wubu_wizard_trace_ingest_*() accepts the output with zero rejections.
 *
 * owner / task_id identify the trajectory and are mandatory; step bounds and
 * max_records are supplied by the caller.
 */
typedef struct {
    const char *owner;
    const char *task_id;
    uint64_t min_step;
    uint64_t max_step;
    uint64_t max_records;
} WuBuOSAgentTraceConfig;

typedef struct {
    uint64_t records;
    uint64_t allow_count;
    uint64_t deny_count;
    uint64_t last_step;
    uint8_t  chain_head[WUBU_OS_AGENT_SHA256_BYTES];
} WuBuOSAgentTraceStats;

void wubu_os_agent_trace_default_config(WuBuOSAgentTraceConfig *cfg);
int  wubu_os_agent_trace_validate_config(const WuBuOSAgentTraceConfig *cfg);

/* Export the agent journal to a JSONL file (atomic temp + rename). */
int  wubu_os_agent_export_wizard_trace(const WuBuOSAgent *agent,
                                       const WuBuOSAgentTraceConfig *cfg,
                                       const char *path,
                                       WuBuOSAgentTraceStats *stats);

/* Export the agent journal to a caller-freed JSONL buffer (NUL-terminated). */
int  wubu_os_agent_export_wizard_trace_buffer(
        const WuBuOSAgent *agent,
        const WuBuOSAgentTraceConfig *cfg,
        char **out_jsonl,
        size_t *out_len,
        WuBuOSAgentTraceStats *stats);

/* Byte-level digest helpers shared by the recovery / gate audit paths. */
int  wubu_os_agent_sha256(const void *data, size_t len,
                          uint8_t out[WUBU_OS_AGENT_SHA256_BYTES]);
int  wubu_os_agent_sha256_file(const char *path,
                               uint8_t out[WUBU_OS_AGENT_SHA256_BYTES]);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_AGENT_H */
