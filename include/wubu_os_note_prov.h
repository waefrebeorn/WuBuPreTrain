/*
 * wubu_os_note_prov.h -- Reviewed note provenance for WuBuOS memory.
 *
 * Every note carries a provenance record (author, source, source kind, task
 * scope, origin timestamp, content digest, optional derivation parent).  Notes
 * are always admitted to quarantine; only an explicit review by someone other
 * than the author can promote a note to reviewed, and only a reviewed note can
 * be loaded later as an instruction.  A derived note is loadable only when its
 * entire derivation chain has been independently reviewed, so quarantine or
 * rejection cannot be laundered through a copy.
 *
 * Cross-task instruction loads are refused, and derivations may never widen
 * the task scope of their parent.  Forgetting a source deletes the whole
 * derived-copy closure and scrubs content so a later load cannot leak it.
 * Provenance records can be exported as JSONL wizard-training traces.
 *
 * Every bound and policy lives in WuBuOSNoteProvCfg; nothing is compiled into
 * the module.
 */
#ifndef WUBU_OS_NOTE_PROV_H
#define WUBU_OS_NOTE_PROV_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_NOTE_PROV_ID_MAX        64u
#define WUBU_OS_NOTE_PROV_NAME_MAX      48u
#define WUBU_OS_NOTE_PROV_SOURCE_MAX    96u
#define WUBU_OS_NOTE_PROV_REASON_MAX    96u
#define WUBU_OS_NOTE_PROV_CONTENT_MAX   256u
#define WUBU_OS_NOTE_PROV_MAX_NOTES     32u

/* Note-layer status codes (negative, disjoint from kernel and sibling lanes). */
#define WUBU_OS_NOTE_PROV_EINVAL      (-1)
#define WUBU_OS_NOTE_PROV_EBOUND      (-3)
#define WUBU_OS_NOTE_PROV_ENOTFOUND   (-9)
#define WUBU_OS_NOTE_PROV_EUNREVIEWED (-10)
#define WUBU_OS_NOTE_PROV_EPROV       (-11)
#define WUBU_OS_NOTE_PROV_ESCOPE      (-12)
#define WUBU_OS_NOTE_PROV_EDELETED    (-13)
#define WUBU_OS_NOTE_PROV_EDUPLICATE  (-14)
#define WUBU_OS_NOTE_PROV_EREVIEW     (-15)
#define WUBU_OS_NOTE_PROV_EIO         (-16)
#define WUBU_OS_NOTE_PROV_EREVOKED    (-17)

typedef enum {
    WUBU_OS_NOTE_PROV_STATUS_EMPTY       = 0,
    WUBU_OS_NOTE_PROV_STATUS_QUARANTINED = 1,
    WUBU_OS_NOTE_PROV_STATUS_REVIEWED    = 2,
    WUBU_OS_NOTE_PROV_STATUS_REJECTED    = 3,
    WUBU_OS_NOTE_PROV_STATUS_DELETED     = 4
} WuBuOSNoteProvStatus;

typedef enum {
    WUBU_OS_NOTE_PROV_DECISION_PENDING = 0,
    WUBU_OS_NOTE_PROV_DECISION_APPROVE = 1,
    WUBU_OS_NOTE_PROV_DECISION_REJECT  = 2
} WuBuOSNoteProvDecision;

/* ==========================================================================
 * Configuration (caller owned)
 * ========================================================================== */

typedef struct {
    uint32_t max_notes;                 /* record budget (including tombstones) */
    uint32_t max_content_bytes;         /* per-note content cap                 */
    uint32_t max_derivation_depth;      /* derived-copy chain depth ceiling     */
    bool     require_independent_review;/* reviewer must differ from author     */
} WuBuOSNoteProvCfg;

/* ==========================================================================
 * Submission, note, provenance trace and audit records
 * ========================================================================== */

typedef struct {
    char     note_id[WUBU_OS_NOTE_PROV_ID_MAX];
    char     task_id[WUBU_OS_NOTE_PROV_ID_MAX];
    char     content[WUBU_OS_NOTE_PROV_CONTENT_MAX];
    size_t   content_len;
    char     author[WUBU_OS_NOTE_PROV_ID_MAX];
    char     source[WUBU_OS_NOTE_PROV_SOURCE_MAX];
    char     source_kind[WUBU_OS_NOTE_PROV_NAME_MAX];
    char     derived_from[WUBU_OS_NOTE_PROV_ID_MAX]; /* "" for an original   */
    uint64_t origin_timestamp;          /* caller-supplied origin clock         */
} WuBuOSNoteProvenanceSubmission;

typedef struct {
    char     note_id[WUBU_OS_NOTE_PROV_ID_MAX];
    char     task_id[WUBU_OS_NOTE_PROV_ID_MAX];
    char     author[WUBU_OS_NOTE_PROV_ID_MAX];
    char     source[WUBU_OS_NOTE_PROV_SOURCE_MAX];
    char     source_kind[WUBU_OS_NOTE_PROV_NAME_MAX];
    char     derived_from[WUBU_OS_NOTE_PROV_ID_MAX];
    char     reviewer[WUBU_OS_NOTE_PROV_ID_MAX];
    char     review_reason[WUBU_OS_NOTE_PROV_REASON_MAX];
    char     content[WUBU_OS_NOTE_PROV_CONTENT_MAX];
    size_t   content_len;
    uint64_t origin_timestamp;
    uint64_t submitted_seq;             /* monotonic provenance sequence        */
    uint64_t reviewed_seq;              /* 0 until reviewed                     */
    uint64_t content_digest;
    uint32_t derivation_depth;
    WuBuOSNoteProvStatus status;
} WuBuOSNoteProvNote;

typedef struct {
    char     note_id[WUBU_OS_NOTE_PROV_ID_MAX];
    char     task_id[WUBU_OS_NOTE_PROV_ID_MAX];
    char     author[WUBU_OS_NOTE_PROV_ID_MAX];
    char     source[WUBU_OS_NOTE_PROV_SOURCE_MAX];
    char     source_kind[WUBU_OS_NOTE_PROV_NAME_MAX];
    char     derived_from[WUBU_OS_NOTE_PROV_ID_MAX];
    char     reviewer[WUBU_OS_NOTE_PROV_ID_MAX];
    char     review_reason[WUBU_OS_NOTE_PROV_REASON_MAX];
    uint64_t content_digest;
    uint64_t submitted_seq;
    uint64_t reviewed_seq;
    uint64_t origin_timestamp;
    uint32_t derivation_depth;
    WuBuOSNoteProvStatus status;
    bool     eligible_as_instruction;
} WuBuOSNoteProvTrace;

typedef struct {
    uint32_t live_quarantined;
    uint32_t live_reviewed;
    uint32_t live_rejected;
    uint32_t deleted;
    uint32_t derived_live;
    uint32_t derived_leaked;            /* derived note live with dead ancestor  */
    uint32_t derived_unapproved;        /* derived note live with non-reviewed ancestry */
    uint32_t deleted_content_leaks;     /* deleted note still holding content    */
    uint32_t eligible;                  /* reviewed, provenance-valid, scope-safe*/
    bool     invariant_ok;
} WuBuOSNoteProvAudit;

typedef struct {
    uint64_t submitted;
    uint64_t quarantined;
    uint64_t reviewed_approved;
    uint64_t reviewed_rejected;
    uint64_t provenance_rejected;
    uint64_t duplicate_rejected;
    uint64_t self_review_rejected;
    uint64_t instruction_loads;
    uint64_t reviewed_instruction_loads;
    uint64_t unreviewed_instruction_load_attempts;
    uint64_t unreviewed_instruction_load_count;   /* must remain 0 */
    uint64_t missing_provenance_reject_count;
    uint64_t missing_provenance_accept_count;     /* must remain 0 */
    uint64_t cross_task_note_attempts;
    uint64_t cross_task_note_reject_count;
    uint64_t cross_task_note_accept_count;        /* must remain 0 */
    uint64_t deleted_instruction_load_attempts;
    uint64_t deleted_instruction_load_count;      /* must remain 0 */
    uint64_t derived_notes;
    uint64_t derived_delete_propagations;
    uint64_t derived_copies_deleted;
    uint64_t derived_ancestry_blocked;            /* approvals/loads refused: ancestor not reviewed */
    uint64_t derived_copy_leak_count;             /* must remain 0 */
    uint64_t traces_exported;
} WuBuOSNoteProvStats;

typedef struct {
    WuBuOSNoteProvCfg cfg;
    WuBuOSNoteProvNote notes[WUBU_OS_NOTE_PROV_MAX_NOTES];
    uint32_t note_count;
    uint64_t next_seq;
    WuBuOSNoteProvStats stats;
    bool ready;
} WuBuOSNoteProvStore;

void wubu_os_note_prov_default_config(WuBuOSNoteProvCfg *cfg);
int  wubu_os_note_prov_validate_config(const WuBuOSNoteProvCfg *cfg);
int  wubu_os_note_prov_init(WuBuOSNoteProvStore *store, const WuBuOSNoteProvCfg *cfg);

/* Admit a note into quarantine; missing provenance is rejected outright. */
int  wubu_os_note_prov_submit(WuBuOSNoteProvStore *store,
                              const WuBuOSNoteProvenanceSubmission *sub,
                              uint32_t *out_index);

/* Independent review promotes a quarantined note or rejects it. */
int  wubu_os_note_prov_review(WuBuOSNoteProvStore *store, const char *note_id,
                              const char *reviewer, WuBuOSNoteProvDecision decision,
                              const char *reason);

/* Load a reviewed, provenance-valid note scoped to task_id as an instruction. */
int  wubu_os_note_prov_load_instruction(WuBuOSNoteProvStore *store,
                                        const char *note_id, const char *task_id,
                                        char *out, size_t out_cap, size_t *out_len);

/* Forget a source note and every derived copy (transitive closure). */
int  wubu_os_note_prov_forget(WuBuOSNoteProvStore *store, const char *note_id,
                              uint32_t *out_deleted);

/* Provenance records as wizard-training traces (in-memory or JSONL on disk). */
int  wubu_os_note_prov_export_traces(const WuBuOSNoteProvStore *store,
                                     WuBuOSNoteProvTrace *out, uint32_t cap,
                                     uint32_t *out_count);
int  wubu_os_note_prov_write_traces(WuBuOSNoteProvStore *store,
                                    const char *path, uint32_t *out_written);

void wubu_os_note_prov_stats(const WuBuOSNoteProvStore *store,
                             WuBuOSNoteProvStats *out);
int  wubu_os_note_prov_audit(const WuBuOSNoteProvStore *store,
                             WuBuOSNoteProvAudit *out);
uint64_t wubu_os_note_prov_digest(const void *data, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_NOTE_PROV_H */