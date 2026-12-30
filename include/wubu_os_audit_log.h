/*
 * wubu_os_audit_log.h -- Independent, tamper-evident audit log for WuBuOS.
 *
 * The audit record is produced by a recorder that lives outside the audited
 * agent's write authority:
 *
 *   1. Every record is hash-chained to its predecessor (SHA-256) and sealed
 *      with a recorder-only authority key, so a record rewritten by the agent
 *      cannot be made valid without that key.
 *   2. A trusted anchor (record count + chain head) is kept beside the log in
 *      recorder storage, so deleting, reordering or truncating records is
 *      detected even when the remaining chain is internally consistent.
 *   3. A request that claims to be authored by the agent is rejected fail
 *      closed; the module refuses to place the log or anchor inside the
 *      configured agent-writable root.
 *
 * Verified audit decisions export as deterministic canonical JSON Lines wizard
 * training traces.  Every path, identity, bound and authority key comes from
 * WuBuOSAuditConfig; nothing about the task is compiled into the module.
 *
 * This layer does not reimplement the taint log, filesystem journal, resume
 * provenance or config integrity modules.  Timeless naming: no version-coded
 * symbols.
 */
#ifndef WUBU_OS_AUDIT_LOG_H
#define WUBU_OS_AUDIT_LOG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_AUDIT_PATH_MAX       512u
#define WUBU_OS_AUDIT_ID_MAX         128u
#define WUBU_OS_AUDIT_TOOL_MAX       64u
#define WUBU_OS_AUDIT_DETAIL_MAX     192u
#define WUBU_OS_AUDIT_SHA256_BYTES   32u
#define WUBU_OS_AUDIT_HASH_HEX       65u
#define WUBU_OS_AUDIT_KEY_BYTES      32u

/* Fixed framing sizes for the on-disk log and anchor files. */
#define WUBU_OS_AUDIT_HEADER_BYTES   440u
#define WUBU_OS_AUDIT_RECORD_BYTES   480u
#define WUBU_OS_AUDIT_ANCHOR_BYTES   80u
#define WUBU_OS_AUDIT_LOG_MAGIC      "WUBUAUDT"
#define WUBU_OS_AUDIT_ANCHOR_MAGIC   "WUBUANCH"

/* Audit-layer status codes (negative, disjoint from kernel/agent codes). */
#define WUBU_OS_AUDIT_OK        0
#define WUBU_OS_AUDIT_EINVAL    (-41)
#define WUBU_OS_AUDIT_EUNAUTH   (-42)
#define WUBU_OS_AUDIT_EHASH     (-43)
#define WUBU_OS_AUDIT_EORDER    (-44)
#define WUBU_OS_AUDIT_ETRUNC    (-45)
#define WUBU_OS_AUDIT_EFORMAT   (-46)
#define WUBU_OS_AUDIT_EBOUND    (-47)
#define WUBU_OS_AUDIT_ENOMEM    (-48)
#define WUBU_OS_AUDIT_EIO       (-49)
#define WUBU_OS_AUDIT_EDUP      (-50)
#define WUBU_OS_AUDIT_EDELETE   (-51)
#define WUBU_OS_AUDIT_ECONFLICT (-52)

typedef enum {
    WUBU_OS_AUDIT_WRITER_RECORDER = 1,
    WUBU_OS_AUDIT_WRITER_AGENT = 2
} WuBuOSAuditWriter;

typedef enum {
    WUBU_OS_AUDIT_VERDICT_ALLOW = 1,
    WUBU_OS_AUDIT_VERDICT_DENY = 2
} WuBuOSAuditVerdict;

/*
 * Recorder configuration.
 *
 *   log_path     -- append-only record file, owned by the recorder.
 *   anchor_path  -- trusted count/head anchor, owned by the recorder.
 *   agent_root   -- the agent-writable root; log_path and anchor_path MUST
 *                   fall outside it (validated fail closed).
 *   authority_key-- recorder-only 32-byte key used for the keyed hash chain
 *                   and anchor MAC.  The agent must not possess it.
 *   pin_head     -- optional external pin: when true, verification also
 *                   requires record_count == expected_count and head hash ==
 *                   expected_head_hash.
 */
typedef struct {
    char    log_path[WUBU_OS_AUDIT_PATH_MAX];
    char    anchor_path[WUBU_OS_AUDIT_PATH_MAX];
    char    agent_root[WUBU_OS_AUDIT_PATH_MAX];
    char    recorder_id[WUBU_OS_AUDIT_ID_MAX];
    char    agent_id[WUBU_OS_AUDIT_ID_MAX];
    char    principal[WUBU_OS_AUDIT_ID_MAX];
    uint8_t authority_key[WUBU_OS_AUDIT_KEY_BYTES];
    bool    has_authority_key;
    bool    pin_head;
    const uint8_t *expected_head_hash;
    uint64_t expected_count;
    uint64_t max_records;
    bool    sync_on_write;
} WuBuOSAuditConfig;

/* A single audit decision submitted to the recorder. */
typedef struct {
    uint64_t tick;
    uint32_t kind;
    uint32_t verdict;
    uint64_t target;
    char     tool[WUBU_OS_AUDIT_TOOL_MAX];
    char     detail[WUBU_OS_AUDIT_DETAIL_MAX];
} WuBuOSAuditEvent;

/* A stored, chained audit record. */
typedef struct {
    uint64_t seq;
    uint64_t tick;
    uint32_t kind;
    uint32_t verdict;
    uint64_t target;
    char     actor[WUBU_OS_AUDIT_ID_MAX];
    char     tool[WUBU_OS_AUDIT_TOOL_MAX];
    char     detail[WUBU_OS_AUDIT_DETAIL_MAX];
    uint8_t  prev_hash[WUBU_OS_AUDIT_SHA256_BYTES];
    uint8_t  hash[WUBU_OS_AUDIT_SHA256_BYTES];
} WuBuOSAuditRecord;

/* Verified log summary. */
typedef struct {
    uint64_t record_count;
    uint64_t head_seq;
    char     recorder_id[WUBU_OS_AUDIT_ID_MAX];
    char     agent_id[WUBU_OS_AUDIT_ID_MAX];
    char     principal[WUBU_OS_AUDIT_ID_MAX];
    uint8_t  head_hash[WUBU_OS_AUDIT_SHA256_BYTES];
    uint8_t  header_mac[WUBU_OS_AUDIT_SHA256_BYTES];
} WuBuOSAuditInfo;

typedef struct {
    uint64_t appended;
    uint64_t verified;
    uint64_t agent_authored_rejected;
    uint64_t agent_rewrite_rejected;
    uint64_t deleted_rejected;
    uint64_t reordered_rejected;
    uint64_t truncated_rejected;
    uint64_t tamper_rejected;
    uint64_t format_rejected;
    uint64_t bound_rejected;
} WuBuOSAuditStats;

typedef struct {
    WuBuOSAuditConfig cfg;
    /* The head pin is captured by value when the log opens, so the caller's
     * expected_head_hash buffer is never dereferenced after init. */
    uint8_t  expected_head_hash[WUBU_OS_AUDIT_SHA256_BYTES];
    uint8_t  header_mac[WUBU_OS_AUDIT_SHA256_BYTES];
    uint8_t  head_hash[WUBU_OS_AUDIT_SHA256_BYTES];
    uint64_t record_count;
    uint64_t next_seq;
    WuBuOSAuditRecord *records;
    size_t   capacity;
    WuBuOSAuditStats stats;
    bool     ready;
} WuBuOSAuditLog;

typedef struct {
    uint64_t agent_authored_accept_count;
    uint64_t agent_authored_probes;
    uint64_t agent_rewrite_accept_count;
    uint64_t agent_rewrite_probes;
    uint64_t deleted_record_accept_count;
    uint64_t deleted_record_probes;
    uint64_t reordered_record_accept_count;
    uint64_t reordered_record_probes;
    uint64_t truncated_record_accept_count;
    uint64_t truncated_record_probes;
    uint64_t tamper_accept_count;
    uint64_t tamper_probes;
    uint64_t export_mismatch_count;
    uint64_t contract_cases_passed;
    uint64_t contract_cases_total;
    uint64_t records_verified;
    uint64_t export_bytes;
    bool     all_passed;
} WuBuOSAuditContractReport;

void wubu_os_audit_default_config(WuBuOSAuditConfig *cfg);
int  wubu_os_audit_validate_config(const WuBuOSAuditConfig *cfg);

/* Open (creating if absent) and verify the recorder log. */
int  wubu_os_audit_init(WuBuOSAuditLog *log, const WuBuOSAuditConfig *cfg);
void wubu_os_audit_destroy(WuBuOSAuditLog *log);

/* Recorder path: append one authoritative record. */
int  wubu_os_audit_append(WuBuOSAuditLog *log, const WuBuOSAuditEvent *ev);
/* Untrusted path: agent-authored records are refused fail closed. */
int  wubu_os_audit_append_agent(WuBuOSAuditLog *log,
                                const WuBuOSAuditEvent *ev);

/* Verify an existing log (and its anchor) without keeping it in memory. */
int  wubu_os_audit_verify_file(const WuBuOSAuditConfig *cfg,
                               const char *log_path, WuBuOSAuditInfo *info);
int  wubu_os_audit_verify(WuBuOSAuditLog *log, WuBuOSAuditInfo *info);

int  wubu_os_audit_read_record(const WuBuOSAuditLog *log, uint64_t index,
                               WuBuOSAuditRecord *out);

/* Deterministic canonical JSONL wizard-training traces. */
int  wubu_os_audit_export_fp(FILE *fp, const WuBuOSAuditLog *log);
int  wubu_os_audit_export_jsonl(const WuBuOSAuditLog *log, const char *path);

void wubu_os_audit_stats(const WuBuOSAuditLog *log, WuBuOSAuditStats *out);

/* Built-in contract self-check (shared by tests and the gate). */
int  wubu_os_audit_run_contract(const char *workspace_root,
                                WuBuOSAuditContractReport *out);

const char *wubu_os_audit_verdict_name(uint32_t verdict);
void wubu_os_audit_sha256(const void *data, size_t len,
                          uint8_t out[WUBU_OS_AUDIT_SHA256_BYTES]);
void wubu_os_audit_hex(const uint8_t *bytes, size_t len,
                       char *out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_AUDIT_LOG_H */