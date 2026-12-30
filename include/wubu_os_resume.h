/*
 * wubu_os_resume.h -- Verified checkpoint resume + provenance replay for
 * wubuos wizard traces.
 *
 * This layer sits beside the WuBuOS agent/journal/permission primitives; it
 * does not implement shell sessions, filesystem journaling or permission
 * policy.  It consumes already-decided provenance events (allow/deny
 * permission outcomes and tool-step records) and adds two capabilities:
 *
 *   1. Verified resume: a checkpoint file carries a SHA-256 hash chain over
 *      every provenance record plus a manifest digest over header + records.
 *      Resume verifies the chain, the manifest, the owner, the task id and
 *      the configured step bounds, and fails closed on forged, torn or
 *      cross-task records.
 *   2. Provenance replay export: the verified records are serialised as
 *      canonical JSON Lines wizard-training traces, byte-identical across
 *      repeated exports and reloads.
 *   3. Keyed checkpoint authentication: when the caller supplies a non-empty
 *      auth_key, the manifest digest is HMAC-SHA256 (RFC 2104) under that key
 *      instead of a plain SHA-256, so an attacker who rewrites the whole file
 *      cannot re-seal it without the key.  Keyless checkpoints keep the plain
 *      SHA-256 manifest.
 *   4. Rollback floor: min_head_step bounds the checkpoint head on its own,
 *      separately from min_step (which bounds every historical record), so a
 *      stale but still self-consistent checkpoint can be refused on resume.
 *
 * Every bound and identity is supplied by WuBuOSResumeConfig; nothing about a
 * task (owner, task id, step range, record budget) is compiled into the
 * module.  Timeless naming: no version-coded symbols.
 */
#ifndef WUBU_OS_RESUME_H
#define WUBU_OS_RESUME_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_RESUME_MAGIC          "WUBURSVP"
#define WUBU_OS_RESUME_SHA256_BYTES   32u
#define WUBU_OS_RESUME_HASH_HEX       65u
#define WUBU_OS_RESUME_OWNER_MAX      128u
#define WUBU_OS_RESUME_TASK_MAX       128u
#define WUBU_OS_RESUME_TOOL_MAX       64u
#define WUBU_OS_RESUME_DETAIL_MAX     192u

/* Resume-layer status codes (negative, disjoint from the kernel/agent codes). */
#define WUBU_OS_RESUME_OK       0
#define WUBU_OS_RESUME_EINVAL   (-20)
#define WUBU_OS_RESUME_EFORMAT  (-21)
#define WUBU_OS_RESUME_EHASH    (-22)
#define WUBU_OS_RESUME_EOWNER   (-23)
#define WUBU_OS_RESUME_ETASK    (-24)
#define WUBU_OS_RESUME_EBOUND   (-25)
#define WUBU_OS_RESUME_ETORN    (-26)
#define WUBU_OS_RESUME_ENOMEM   (-27)
#define WUBU_OS_RESUME_EIO      (-28)

typedef enum {
    WUBU_OS_PROV_TOOL_STEP = 1,
    WUBU_OS_PROV_PERMISSION = 2
} WuBuOSProvKind;

typedef enum {
    WUBU_OS_PROV_ALLOW = 1,
    WUBU_OS_PROV_DENY = 2
} WuBuOSProvOutcome;

/*
 * Identity + bounds for a verified resume.  owner and task_id are mandatory.
 * The step interval [min_step, max_step] bounds every record step and the
 * checkpoint head step.  max_records bounds the provenance chain length.
 *
 * min_head_step is an optional rollback floor: the checkpoint head step must
 * be at least this value.  It is separate from min_step because min_step also
 * bounds historical records in the chain, while min_head_step only bounds the
 * head, so a caller that knows the last observed step can refuse a stale but
 * otherwise valid checkpoint.
 *
 * pin_head is optional: when true the caller supplies a trusted 32-byte chain
 * head from outside the checkpoint (for example a protected receipt or CI
 * artifact).  A hash chain alone detects edits, but an attacker who can
 * rewrite the whole file can also recompute a self-consistent chain; pinning
 * the head is what authenticates history.
 *
 * auth_key is optional: when non-NULL and auth_key_len is non-zero, save
 * writes an HMAC-SHA256 manifest under that key and load requires the same
 * key.  The key bytes are referenced, not copied, and must outlive the log
 * and any save/load call that uses the config.  Checkpoints written with and
 * without a key are not interchangeable (mode mismatch fails closed).
 */
typedef struct {
    const char *owner;
    const char *task_id;
    uint64_t min_step;
    uint64_t max_step;
    uint64_t min_head_step;
    uint64_t max_records;
    bool     require_sealed;
    bool     pin_head;
    const uint8_t *expected_head_hash; /* 32 bytes when pin_head is true */
    const uint8_t *auth_key;           /* optional HMAC-SHA256 key          */
    size_t        auth_key_len;
    bool     sync_on_write;
} WuBuOSResumeConfig;

/*
 * One provenance event.  kind selects a tool-step record or a permission
 * allow/deny record; outcome is always an allow/deny verdict.  seq,
 * prev_hash and hash are filled by wubu_os_resume_append().
 */
typedef struct {
    uint64_t seq;
    uint64_t step;
    uint32_t kind;
    uint32_t outcome;
    uint64_t value;
    uint64_t latency_us;
    char     tool[WUBU_OS_RESUME_TOOL_MAX];
    char     detail[WUBU_OS_RESUME_DETAIL_MAX];
    uint8_t  prev_hash[WUBU_OS_RESUME_SHA256_BYTES];
    uint8_t  hash[WUBU_OS_RESUME_SHA256_BYTES];
} WuBuOSProvenanceRecord;

/* Verified checkpoint summary returned by load/verify. */
typedef struct {
    uint64_t step;
    uint64_t record_count;
    uint64_t max_step;
    uint64_t max_records;
    bool     sealed;
    bool     keyed;
    char     owner[WUBU_OS_RESUME_OWNER_MAX];
    char     task_id[WUBU_OS_RESUME_TASK_MAX];
    uint8_t  chain_head[WUBU_OS_RESUME_SHA256_BYTES];
    uint8_t  manifest_hash[WUBU_OS_RESUME_SHA256_BYTES];
} WuBuOSResumeInfo;

/* In-memory verified provenance chain. */
typedef struct {
    char     owner[WUBU_OS_RESUME_OWNER_MAX];
    char     task_id[WUBU_OS_RESUME_TASK_MAX];
    uint64_t min_step;
    uint64_t max_step;
    uint64_t max_records;
    uint64_t step;
    uint64_t record_count;
    bool     require_sealed;
    bool     pin_head;
    uint8_t  expected_head_hash[WUBU_OS_RESUME_SHA256_BYTES];
    const uint8_t *auth_key;
    size_t   auth_key_len;
    bool     sync_on_write;
    uint8_t  head_hash[WUBU_OS_RESUME_SHA256_BYTES];
    WuBuOSProvenanceRecord *records;
} WuBuOSResumeLog;

/* Deterministic replay summary of a verified chain. */
typedef struct {
    uint64_t records;
    uint64_t allow_count;
    uint64_t deny_count;
    uint64_t tool_step_count;
    uint64_t permission_count;
    uint64_t last_step;
    uint8_t  head_hash[WUBU_OS_RESUME_SHA256_BYTES];
} WuBuOSResumeReplayStats;

void wubu_os_resume_default_config(WuBuOSResumeConfig *cfg);
int  wubu_os_resume_validate_config(const WuBuOSResumeConfig *cfg);

int  wubu_os_resume_init(WuBuOSResumeLog *log, const WuBuOSResumeConfig *cfg);
void wubu_os_resume_destroy(WuBuOSResumeLog *log);

int  wubu_os_resume_append(WuBuOSResumeLog *log, WuBuOSProvenanceRecord *rec);

int  wubu_os_resume_save(const WuBuOSResumeLog *log, const char *path);
int  wubu_os_resume_load(WuBuOSResumeLog *log,
                         const WuBuOSResumeConfig *cfg,
                         const char *path,
                         WuBuOSResumeInfo *info);
int  wubu_os_resume_verify_file(const WuBuOSResumeConfig *cfg,
                                const char *path,
                                WuBuOSResumeInfo *info);

int  wubu_os_resume_replay(const WuBuOSResumeLog *log,
                           WuBuOSResumeReplayStats *stats);
int  wubu_os_resume_export_jsonl(const WuBuOSResumeLog *log, const char *path);
int  wubu_os_resume_export_fp(const WuBuOSResumeLog *log, FILE *fp);
int  wubu_os_resume_export_buffer(const WuBuOSResumeLog *log,
                                  char **out_buf, size_t *out_len);

int  wubu_os_resume_sha256(const void *data, size_t len,
                           uint8_t out[WUBU_OS_RESUME_SHA256_BYTES]);
void wubu_os_resume_hex(const uint8_t *bytes, size_t n,
                        char *out, size_t out_cap);

const char *wubu_os_resume_kind_name(uint32_t kind);
const char *wubu_os_resume_outcome_name(uint32_t outcome);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_RESUME_H */