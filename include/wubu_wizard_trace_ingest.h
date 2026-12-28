/*
 * wubu_wizard_trace_ingest.h -- Verified WuBuOS wizard-trace ingestion.
 *
 * Consumes the canonical JSON Lines wizard-training traces exported by
 * wubu_os_resume (schema "wubu_wizard_trace") and turns the verified records
 * into a deterministic byte corpus that wubu_wizard_train and
 * wubu_fast --wizard-distill can read directly.
 *
 * Verification is fail-closed and re-derives the provenance hash chain from
 * scratch: every record must carry the exact schema, an intact
 * SHA-256(tag || prev_hash || canonical_body) digest linked to the previous
 * record, a contiguous seq, a monotonic in-bounds step, and a matching
 * owner/task identity.  A torn tail (missing newline or short line), a
 * tampered field, a wrong schema, a cross-task record, or a pinned-head /
 * expected-count mismatch makes the whole export rejected with no corpus.
 *
 * Every identity and bound is supplied by WuBuWizardTraceIngestConfig; nothing
 * about a task is compiled into the module.  Timeless naming: no version
 * symbols.
 */
#ifndef WUBU_WIZARD_TRACE_INGEST_H
#define WUBU_WIZARD_TRACE_INGEST_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "wubu_os_resume.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_WIZARD_TRACE_SCHEMA    "wubu_wizard_trace"
#define WUBU_WIZARD_TRACE_LINE_MAX  8192u

/* Ingest-layer status codes (negative, disjoint from the resume codes). */
#define WUBU_WIZARD_TRACE_OK       0
#define WUBU_WIZARD_TRACE_EINVAL   (-40)
#define WUBU_WIZARD_TRACE_EFORMAT  (-41)
#define WUBU_WIZARD_TRACE_EHASH    (-42)
#define WUBU_WIZARD_TRACE_EOWNER   (-43)
#define WUBU_WIZARD_TRACE_ETASK    (-44)
#define WUBU_WIZARD_TRACE_EBOUND   (-45)
#define WUBU_WIZARD_TRACE_ETORN    (-46)
#define WUBU_WIZARD_TRACE_ENOMEM   (-47)
#define WUBU_WIZARD_TRACE_EIO      (-48)
#define WUBU_WIZARD_TRACE_ESCHEMA  (-49)
#define WUBU_WIZARD_TRACE_EEMPTY   (-50)

/* Outcome policy for the derived training corpus.  The trace itself is always
 * verified in full before any policy is applied; the policy only decides which
 * verified records are rendered into the derived corpus or corpora. */
typedef enum {
    WUBU_WIZARD_TRACE_OUTCOME_KEEP_ALL = 0,
    WUBU_WIZARD_TRACE_OUTCOME_ALLOW_ONLY,
    WUBU_WIZARD_TRACE_OUTCOME_PARTITION
} WuBuWizardTraceOutcomePolicy;

/*
 * Ingest contract.  owner / task_id are optional pins: when empty the first
 * verified record establishes the identity and every later record must match.
 * min_step/max_step bound every record step (max_step may be UINT64_MAX to
 * disable the upper bound).  max_records bounds the chain length.
 *
 * pin_head compares the final record digest against a trusted 32-byte head
 * supplied from outside the trace; expected_records > 0 enforces the exact
 * record count.  Either pin is what catches a cleanly truncated tail, because
 * a hash chain alone cannot tell that records were removed from the end.
 *
 * outcome_policy selects the derived corpus rendering (see the enum above).
 * No policy filters records before verification, and a policy that would
 * leave an empty corpus fails closed (WUBU_WIZARD_TRACE_EEMPTY).
 */
typedef struct {
    const char *owner;
    const char *task_id;
    uint64_t min_step;
    uint64_t max_step;
    uint64_t max_records;
    bool     pin_head;
    const uint8_t *expected_head_hash;
    uint64_t expected_records;
    WuBuWizardTraceOutcomePolicy outcome_policy;
} WuBuWizardTraceIngestConfig;

typedef struct {
    uint64_t accepted;
    uint64_t rejected;
    uint64_t allow_count;
    uint64_t deny_count;
    uint64_t tool_step_count;
    uint64_t permission_count;
    uint64_t last_step;
    uint64_t records_kept;
    uint64_t records_filtered;
    uint8_t  chain_head[WUBU_OS_RESUME_SHA256_BYTES];
    uint8_t  corpus_digest[WUBU_OS_RESUME_SHA256_BYTES];
    size_t   corpus_bytes;
    uint8_t  allow_corpus_digest[WUBU_OS_RESUME_SHA256_BYTES];
    size_t   allow_corpus_bytes;
    uint8_t  deny_corpus_digest[WUBU_OS_RESUME_SHA256_BYTES];
    size_t   deny_corpus_bytes;
    int      status;
} WuBuWizardTraceIngestReport;

/* Fill cfg with conservative defaults (unbounded step window, 1024 records). */
void wubu_wizard_trace_default_config(WuBuWizardTraceIngestConfig *cfg);
int  wubu_wizard_trace_validate_config(const WuBuWizardTraceIngestConfig *cfg);

/*
 * Verify an in-memory JSONL trace and build the deterministic corpus.
 * On success returns WUBU_WIZARD_TRACE_OK and hands back a malloc'd corpus
 * (caller frees with wubu_wizard_trace_free).  On any failure returns a
 * negative code, sets *corpus_out = NULL / *corpus_len = 0, and leaves the
 * partial counters in report for diagnostics.
 */
int  wubu_wizard_trace_ingest_buffer(const WuBuWizardTraceIngestConfig *cfg,
                                     const char *jsonl, size_t len,
                                     uint8_t **corpus_out, size_t *corpus_len,
                                     WuBuWizardTraceIngestReport *report);

int  wubu_wizard_trace_ingest_file(const WuBuWizardTraceIngestConfig *cfg,
                                   const char *path,
                                   uint8_t **corpus_out, size_t *corpus_len,
                                   WuBuWizardTraceIngestReport *report);

/* Verify `jsonl_path` and atomically write the corpus to `corpus_path`. */
int  wubu_wizard_trace_ingest_to_file(const WuBuWizardTraceIngestConfig *cfg,
                                      const char *jsonl_path,
                                      const char *corpus_path,
                                      WuBuWizardTraceIngestReport *report);

/*
 * Partition mode: verify the full trace and build the accepted-only and
 * rejected-only corpora in memory.  Requires outcome_policy == PARTITION and
 * both outcomes to be present (otherwise WUBU_WIZARD_TRACE_EEMPTY).  The two
 * corpora are disjoint, deterministic and digest-bound.
 */
int  wubu_wizard_trace_ingest_partition_buffer(
        const WuBuWizardTraceIngestConfig *cfg,
        const char *jsonl, size_t len,
        uint8_t **allow_out, size_t *allow_len,
        uint8_t **deny_out, size_t *deny_len,
        WuBuWizardTraceIngestReport *report);

/* Verify `jsonl_path` and atomically write both partitioned corpora. */
int  wubu_wizard_trace_ingest_partition_files(
        const WuBuWizardTraceIngestConfig *cfg,
        const char *jsonl_path,
        const char *allow_path,
        const char *deny_path,
        WuBuWizardTraceIngestReport *report);

void wubu_wizard_trace_free(uint8_t *corpus);

/* Verify `jsonl_path`, write the deterministic corpus to `corpus_path`, and
 * emit one canonical JSON summary line to `out` (when non-NULL).  Returns the
 * ingest status (0 on success).  Rejects partition mode (use the partition
 * CLI entry point, which needs both corpus paths). */
int  wubu_wizard_trace_ingest_cli(const WuBuWizardTraceIngestConfig *cfg,
                                  const char *jsonl_path,
                                  const char *corpus_path,
                                  FILE *out);

/* Verify `jsonl_path`, write the accepted-only and rejected-only corpora to
 * `allow_path` / `deny_path`, and emit one canonical JSON summary line. */
int  wubu_wizard_trace_ingest_cli_partition(
        const WuBuWizardTraceIngestConfig *cfg,
        const char *jsonl_path,
        const char *allow_path,
        const char *deny_path,
        FILE *out);

/* Outcome policy name/parse helpers for config-driven CLI wiring. */
const char *wubu_wizard_trace_outcome_policy_name(
        WuBuWizardTraceOutcomePolicy policy);
int  wubu_wizard_trace_outcome_policy_parse(
        const char *text, WuBuWizardTraceOutcomePolicy *out);

/* Hex helpers for a 32-byte SHA-256 digest (64 hex chars + NUL). */
int  wubu_wizard_trace_parse_hex(const char *hex,
                                 uint8_t out[WUBU_OS_RESUME_SHA256_BYTES]);
void wubu_wizard_trace_format_hex(const uint8_t in[WUBU_OS_RESUME_SHA256_BYTES],
                                  char out[WUBU_OS_RESUME_HASH_HEX]);

const char *wubu_wizard_trace_status_name(int status);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_WIZARD_TRACE_INGEST_H */
