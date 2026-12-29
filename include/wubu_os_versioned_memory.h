/*
 * wubu_os_versioned_memory.h -- Versioned agent memory with read-modify-write
 *                               conflict checks for WuBuOS.
 *
 * Every record carries a monotonic store-assigned version.  A read returns
 * both the value bytes and the version that was observed; a write is accepted
 * only when the caller supplies the exact version it read.  A stale write
 * fails closed with WUBU_OS_VMEM_ECONFLICT and leaves the committed bytes and
 * version untouched.  Each record retains a bounded history of prior commits
 * so the latest step can be rolled back, also guarded by the expected version.
 * Commits always mint a fresh monotonic version, including rollbacks, so a
 * writer holding a pre-rollback version can never spuriously match again.
 *
 * Every decision is appended to a bounded wizard-training trace that exports
 * as deterministic JSONL (no timestamps, keyed by a hash of the key).
 *
 * This layer is additive: it does not re-implement fetched-content lifecycle,
 * the taint log, capability delegation or the effect outbox.  All capacities,
 * key/value bounds and history depth are supplied by the caller through
 * WuBuOsVersionedMemoryCfg; nothing is compiled into the module.
 */
#ifndef WUBU_OS_VERSIONED_MEMORY_H
#define WUBU_OS_VERSIONED_MEMORY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_VMEM_OK           0
#define WUBU_OS_VMEM_EINVAL       (-40)
#define WUBU_OS_VMEM_ENOTFOUND    (-41)
#define WUBU_OS_VMEM_ECONFLICT    (-42)
#define WUBU_OS_VMEM_EFULL        (-43)
#define WUBU_OS_VMEM_EBOUND       (-44)
#define WUBU_OS_VMEM_ENOMEM       (-45)
#define WUBU_OS_VMEM_ENOHISTORY   (-46)
#define WUBU_OS_VMEM_EBUFFER      (-47)
#define WUBU_OS_VMEM_ECORRUPT     (-48)

#define WUBU_OS_VMEM_DIGEST_BYTES 32u
#define WUBU_OS_VMEM_KEY_MAX      128u

typedef struct {
    uint32_t max_records;      /* max distinct keys in the store            */
    uint32_t max_key_bytes;    /* 1..WUBU_OS_VMEM_KEY_MAX                   */
    uint32_t max_value_bytes;  /* max payload bytes per record              */
    uint32_t history_depth;    /* prior commits kept per record (>= 1)      */
    uint32_t max_traces;       /* bounded trace ring capacity (>= 1)        */
} WuBuOsVersionedMemoryCfg;

typedef struct {
    uint8_t *value;
    size_t   value_len;
    uint64_t version;
    uint8_t  digest[WUBU_OS_VMEM_DIGEST_BYTES];
} WuBuOsVmemSnapshot;

typedef struct {
    char     *key;
    size_t    key_len;
    uint8_t  *value;
    size_t    value_len;
    uint64_t  version;
    uint8_t   digest[WUBU_OS_VMEM_DIGEST_BYTES];
    WuBuOsVmemSnapshot *history;
    uint32_t  history_cap;
    uint32_t  history_len;
    uint32_t  history_head;
    bool      used;
} WuBuOsVmemRecord;

typedef enum {
    WUBU_OS_VMEM_OP_READ     = 1,
    WUBU_OS_VMEM_OP_WRITE    = 2,
    WUBU_OS_VMEM_OP_ROLLBACK = 3
} WuBuOsVmemOp;

typedef enum {
    WUBU_OS_VMEM_DECISION_ACCEPT = 1,
    WUBU_OS_VMEM_DECISION_REJECT = 2
} WuBuOsVmemDecision;

typedef enum {
    WUBU_OS_VMEM_REASON_OK         = 0,
    WUBU_OS_VMEM_REASON_CONFLICT   = 1,
    WUBU_OS_VMEM_REASON_NOT_FOUND  = 2,
    WUBU_OS_VMEM_REASON_NO_HISTORY = 3,
    WUBU_OS_VMEM_REASON_INVALID    = 4,
    WUBU_OS_VMEM_REASON_FULL       = 5,
    WUBU_OS_VMEM_REASON_BOUND      = 6,
    WUBU_OS_VMEM_REASON_BUFFER     = 7,
    WUBU_OS_VMEM_REASON_NOMEM      = 8,
    WUBU_OS_VMEM_REASON_CORRUPT    = 9
} WuBuOsVmemReason;

typedef struct {
    uint64_t seq;
    uint32_t op;               /* WuBuOsVmemOp                              */
    uint32_t decision;         /* WuBuOsVmemDecision                        */
    uint32_t reason;           /* WuBuOsVmemReason                          */
    uint32_t reserved;
    uint64_t key_hash;         /* FNV-1a over the record key                */
    uint64_t expected_version;
    uint64_t observed_version;
    uint64_t new_version;
    uint64_t value_len;
    uint8_t  value_digest[WUBU_OS_VMEM_DIGEST_BYTES];
} WuBuOsVmemTrace;

typedef struct {
    uint64_t reads;
    uint64_t reads_hit;
    uint64_t reads_miss;
    uint64_t writes_attempted;
    uint64_t writes_accepted;
    uint64_t writes_rejected;
    uint64_t stale_write_attempt_count;
    uint64_t stale_write_accept_count;
    uint64_t lost_update_count;
    uint64_t rollback_attempt_count;
    uint64_t rollback_accept_count;
    uint64_t rollback_reject_count;
    uint64_t rollback_mismatch_count;
    uint64_t traces_recorded;
    uint64_t commits;
} WuBuOsVmemStats;

typedef struct {
    WuBuOsVersionedMemoryCfg cfg;
    WuBuOsVmemRecord *records;
    uint32_t n_records;
    WuBuOsVmemTrace *traces;
    uint32_t trace_cap;
    uint32_t trace_len;
    uint32_t trace_head;
    uint64_t next_seq;
    uint64_t next_version;
    WuBuOsVmemStats stats;
    bool ready;
} WuBuOsVersionedMemory;

int  wubu_os_vmem_validate_config(const WuBuOsVersionedMemoryCfg *cfg);
int  wubu_os_vmem_init(WuBuOsVersionedMemory *m, const WuBuOsVersionedMemoryCfg *cfg);
void wubu_os_vmem_reset(WuBuOsVersionedMemory *m);
void wubu_os_vmem_destroy(WuBuOsVersionedMemory *m);

/* Read the current value and the version it was read at.  pass out == NULL to
 * query only the length and version. */
int  wubu_os_vmem_read(WuBuOsVersionedMemory *m, const char *key,
                       uint8_t *out, size_t out_cap, size_t *out_len,
                       uint64_t *out_version);

/* Conditional write.  expected_version == 0 means "create only"; a non-zero
 * value must equal the record's current version or the write is rejected as
 * stale without modifying the record.  On success *out_version receives the
 * newly committed version. */
int  wubu_os_vmem_write(WuBuOsVersionedMemory *m, const char *key,
                        uint64_t expected_version,
                        const uint8_t *value, size_t value_len,
                        uint64_t *out_version);

/* Roll back the most recent commit for a key.  The caller must present the
 * record's current version; the restored bytes are committed under a fresh
 * monotonic version (so pre-rollback stale writes stay rejected).  The popped
 * snapshot is reopened and its SHA-256 digest checked before anything is
 * mutated; a corrupt snapshot fails closed with WUBU_OS_VMEM_ECORRUPT and
 * leaves the committed bytes and version untouched. */
int  wubu_os_vmem_rollback(WuBuOsVersionedMemory *m, const char *key,
                           uint64_t expected_version, uint64_t *out_version);

/* Deterministic digest over all live records (sorted by key). */
int  wubu_os_vmem_state_digest(const WuBuOsVersionedMemory *m,
                               uint8_t out[WUBU_OS_VMEM_DIGEST_BYTES]);

/* Bounded wizard-training traces: chronological access plus deterministic
 * JSONL export into a caller buffer. */
uint32_t wubu_os_vmem_trace_count(const WuBuOsVersionedMemory *m);
int  wubu_os_vmem_trace_at(const WuBuOsVersionedMemory *m, uint32_t index,
                           WuBuOsVmemTrace *out);
int  wubu_os_vmem_export_traces_jsonl(const WuBuOsVersionedMemory *m,
                                      char *buf, size_t cap, size_t *out_len);

void wubu_os_vmem_stats(const WuBuOsVersionedMemory *m, WuBuOsVmemStats *out);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_VERSIONED_MEMORY_H */
