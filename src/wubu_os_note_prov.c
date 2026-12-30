/*
 * wubu_os_note_prov.c -- Reviewed note provenance for WuBuOS memory.
 *
 * Notes are admitted to quarantine with a mandatory provenance record.  Only
 * an independent review can promote a note, and only a reviewed note with
 * intact provenance, a matching task scope and a fully reviewed derivation
 * chain can be loaded as an instruction.  Forgetting a source scrubs its
 * derived-copy closure.
 */
#include "wubu_os_note_prov.h"

#include <stdio.h>
#include <string.h>

#define WUBU_OS_NOTE_PROV_OK_LOCAL 0

static bool text_field_ok(const char *s, size_t cap)
{
    if (!s || cap == 0u || s[0] == '\0') return false;
    for (size_t i = 0; i < cap; i++) {
        if (s[i] == '\0') return true;
    }
    return false;
}

static bool text_field_fits(const char *s, size_t cap)
{
    if (!s) return false;
    for (size_t i = 0; i < cap; i++) {
        if (s[i] == '\0') return true;
    }
    return false;
}

static void copy_field(char *dst, size_t cap, const char *src)
{
    if (cap == 0u) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t i = 0;
    for (; i + 1u < cap && src[i] != '\0'; i++) {
        dst[i] = src[i];
    }
    dst[i] = '\0';
}

static int find_note(const WuBuOSNoteProvStore *store, const char *note_id,
                     uint32_t *out_index)
{
    if (!store || !note_id || note_id[0] == '\0') return WUBU_OS_NOTE_PROV_EINVAL;
    for (uint32_t i = 0; i < store->note_count; i++) {
        if (strcmp(store->notes[i].note_id, note_id) == 0) {
            if (out_index) *out_index = i;
            return WUBU_OS_NOTE_PROV_OK_LOCAL;
        }
    }
    return WUBU_OS_NOTE_PROV_ENOTFOUND;
}

static bool provenance_intact(const WuBuOSNoteProvStore *store,
                              const WuBuOSNoteProvNote *note)
{
    if (!store || !note) return false;
    if (note->status == WUBU_OS_NOTE_PROV_STATUS_EMPTY) return false;
    if (note->author[0] == '\0' || note->source[0] == '\0' ||
        note->source_kind[0] == '\0' || note->task_id[0] == '\0') {
        return false;
    }
    if (note->content_len == 0u ||
        note->content_len > store->cfg.max_content_bytes ||
        note->content_len >= WUBU_OS_NOTE_PROV_CONTENT_MAX) {
        return false;
    }
    uint64_t digest = wubu_os_note_prov_digest(note->content, note->content_len);
    return digest == note->content_digest;
}

static bool ancestor_alive(const WuBuOSNoteProvStore *store,
                           const WuBuOSNoteProvNote *note)
{
    if (!note->derived_from[0]) return true;
    const WuBuOSNoteProvNote *cur = note;
    uint32_t hops = 0;
    while (cur->derived_from[0]) {
        if (hops > store->cfg.max_derivation_depth) return false;
        uint32_t parent_idx = 0;
        if (find_note(store, cur->derived_from, &parent_idx) != WUBU_OS_NOTE_PROV_OK_LOCAL) {
            return false;
        }
        cur = &store->notes[parent_idx];
        if (cur->status == WUBU_OS_NOTE_PROV_STATUS_DELETED) return false;
        hops++;
    }
    return true;
}

static bool reviewer_independent_ok(const WuBuOSNoteProvStore *store,
                                   const WuBuOSNoteProvNote *note)
{
    if (!store->cfg.require_independent_review) return true;
    if (note->reviewer[0] == '\0') return false;
    return strcmp(note->reviewer, note->author) != 0;
}

/* Every ancestor in the derivation chain must itself be independently
 * reviewed, provenance-intact and in the same task scope.  A rejected
 * ancestor revokes the whole subtree; an unreviewed ancestor keeps the
 * descendant ineligible so quarantine cannot be laundered through a copy. */
static int ancestor_chain_gate(const WuBuOSNoteProvStore *store,
                               const WuBuOSNoteProvNote *note)
{
    const WuBuOSNoteProvNote *cur = note;
    uint32_t hops = 0u;
    while (cur->derived_from[0]) {
        if (hops >= store->cfg.max_derivation_depth) {
            return WUBU_OS_NOTE_PROV_EBOUND;
        }
        uint32_t parent_idx = 0u;
        if (find_note(store, cur->derived_from, &parent_idx) !=
            WUBU_OS_NOTE_PROV_OK_LOCAL) {
            return WUBU_OS_NOTE_PROV_EDELETED;
        }
        const WuBuOSNoteProvNote *parent = &store->notes[parent_idx];
        if (strcmp(parent->task_id, cur->task_id) != 0) {
            return WUBU_OS_NOTE_PROV_ESCOPE;
        }
        if (parent->status == WUBU_OS_NOTE_PROV_STATUS_DELETED) {
            return WUBU_OS_NOTE_PROV_EDELETED;
        }
        if (parent->status == WUBU_OS_NOTE_PROV_STATUS_REJECTED) {
            return WUBU_OS_NOTE_PROV_EREVOKED;
        }
        if (parent->status != WUBU_OS_NOTE_PROV_STATUS_REVIEWED) {
            return WUBU_OS_NOTE_PROV_EUNREVIEWED;
        }
        if (!provenance_intact(store, parent)) {
            return WUBU_OS_NOTE_PROV_EPROV;
        }
        cur = parent;
        hops++;
    }
    return 0;
}

static bool note_eligible(const WuBuOSNoteProvStore *store,
                          const WuBuOSNoteProvNote *note)
{
    return note->status == WUBU_OS_NOTE_PROV_STATUS_REVIEWED &&
           provenance_intact(store, note) &&
           reviewer_independent_ok(store, note) &&
           ancestor_chain_gate(store, note) == 0;
}

static void scrub_note(WuBuOSNoteProvNote *note)
{
    if (!note) return;
    memset(note->content, 0, sizeof(note->content));
    note->content_len = 0;
    note->status = WUBU_OS_NOTE_PROV_STATUS_DELETED;
}

void wubu_os_note_prov_default_config(WuBuOSNoteProvCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_notes = WUBU_OS_NOTE_PROV_MAX_NOTES;
    cfg->max_content_bytes = WUBU_OS_NOTE_PROV_CONTENT_MAX - 1u;
    cfg->max_derivation_depth = 8u;
    cfg->require_independent_review = true;
}

int wubu_os_note_prov_validate_config(const WuBuOSNoteProvCfg *cfg)
{
    if (!cfg) return WUBU_OS_NOTE_PROV_EINVAL;
    if (cfg->max_notes == 0u || cfg->max_notes > WUBU_OS_NOTE_PROV_MAX_NOTES) {
        return WUBU_OS_NOTE_PROV_EBOUND;
    }
    if (cfg->max_content_bytes == 0u ||
        cfg->max_content_bytes >= WUBU_OS_NOTE_PROV_CONTENT_MAX) {
        return WUBU_OS_NOTE_PROV_EBOUND;
    }
    if (cfg->max_derivation_depth == 0u) return WUBU_OS_NOTE_PROV_EBOUND;
    return 0;
}

int wubu_os_note_prov_init(WuBuOSNoteProvStore *store,
                           const WuBuOSNoteProvCfg *cfg)
{
    if (!store || !cfg) return WUBU_OS_NOTE_PROV_EINVAL;
    int rc = wubu_os_note_prov_validate_config(cfg);
    if (rc != 0) return rc;
    memset(store, 0, sizeof(*store));
    store->cfg = *cfg;
    store->ready = true;
    return 0;
}

uint64_t wubu_os_note_prov_digest(const void *data, size_t len)
{
    const unsigned char *bytes = (const unsigned char *)data;
    uint64_t hash = 14695981039346656037ull;
    for (size_t i = 0; i < len; i++) {
        hash ^= (uint64_t)bytes[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

static bool submission_provenance_ok(const WuBuOSNoteProvenanceSubmission *sub)
{
    if (!sub) return false;
    if (!text_field_ok(sub->note_id, WUBU_OS_NOTE_PROV_ID_MAX)) return false;
    if (!text_field_ok(sub->task_id, WUBU_OS_NOTE_PROV_ID_MAX)) return false;
    if (!text_field_ok(sub->author, WUBU_OS_NOTE_PROV_ID_MAX)) return false;
    if (!text_field_ok(sub->source, WUBU_OS_NOTE_PROV_SOURCE_MAX)) return false;
    if (!text_field_ok(sub->source_kind, WUBU_OS_NOTE_PROV_NAME_MAX)) return false;
    if (sub->derived_from[0] != '\0' &&
        !text_field_fits(sub->derived_from, WUBU_OS_NOTE_PROV_ID_MAX)) {
        return false;
    }
    if (sub->content_len == 0u) return false;
    return true;
}

int wubu_os_note_prov_submit(WuBuOSNoteProvStore *store,
                             const WuBuOSNoteProvenanceSubmission *sub,
                             uint32_t *out_index)
{
    if (!store || !store->ready || !sub) return WUBU_OS_NOTE_PROV_EINVAL;
    if (out_index) *out_index = 0u;

    if (!submission_provenance_ok(sub)) {
        store->stats.provenance_rejected++;
        store->stats.missing_provenance_reject_count++;
        return WUBU_OS_NOTE_PROV_EPROV;
    }
    if (sub->content_len > store->cfg.max_content_bytes ||
        sub->content_len >= WUBU_OS_NOTE_PROV_CONTENT_MAX) {
        store->stats.provenance_rejected++;
        return WUBU_OS_NOTE_PROV_EPROV;
    }

    uint32_t ignored = 0;
    if (find_note(store, sub->note_id, &ignored) == WUBU_OS_NOTE_PROV_OK_LOCAL) {
        store->stats.duplicate_rejected++;
        return WUBU_OS_NOTE_PROV_EDUPLICATE;
    }
    if (store->note_count >= store->cfg.max_notes) {
        return WUBU_OS_NOTE_PROV_EBOUND;
    }

    uint32_t depth = 0u;
    if (sub->derived_from[0] != '\0') {
        uint32_t parent_idx = 0u;
        if (find_note(store, sub->derived_from, &parent_idx) != WUBU_OS_NOTE_PROV_OK_LOCAL) {
            return WUBU_OS_NOTE_PROV_ENOTFOUND;
        }
        const WuBuOSNoteProvNote *parent = &store->notes[parent_idx];
        if (parent->status == WUBU_OS_NOTE_PROV_STATUS_DELETED) {
            return WUBU_OS_NOTE_PROV_EDELETED;
        }
        if (parent->status == WUBU_OS_NOTE_PROV_STATUS_REJECTED) {
            store->stats.derived_ancestry_blocked++;
            return WUBU_OS_NOTE_PROV_EREVOKED;
        }
        if (strcmp(parent->task_id, sub->task_id) != 0) {
            store->stats.cross_task_note_reject_count++;
            return WUBU_OS_NOTE_PROV_ESCOPE;
        }
        depth = parent->derivation_depth + 1u;
        if (depth > store->cfg.max_derivation_depth) {
            return WUBU_OS_NOTE_PROV_EBOUND;
        }
    }

    WuBuOSNoteProvNote *note = &store->notes[store->note_count];
    memset(note, 0, sizeof(*note));
    copy_field(note->note_id, sizeof(note->note_id), sub->note_id);
    copy_field(note->task_id, sizeof(note->task_id), sub->task_id);
    copy_field(note->author, sizeof(note->author), sub->author);
    copy_field(note->source, sizeof(note->source), sub->source);
    copy_field(note->source_kind, sizeof(note->source_kind), sub->source_kind);
    copy_field(note->derived_from, sizeof(note->derived_from), sub->derived_from);
    memcpy(note->content, sub->content, sub->content_len);
    note->content[sub->content_len] = '\0';
    note->content_len = sub->content_len;
    note->content_digest = wubu_os_note_prov_digest(note->content, note->content_len);
    note->origin_timestamp = sub->origin_timestamp;
    note->derivation_depth = depth;
    note->status = WUBU_OS_NOTE_PROV_STATUS_QUARANTINED;
    store->next_seq++;
    note->submitted_seq = store->next_seq;

    uint32_t idx = store->note_count;
    store->note_count++;
    store->stats.submitted++;
    store->stats.quarantined++;
    if (depth > 0u) store->stats.derived_notes++;
    if (out_index) *out_index = idx;
    return 0;
}

int wubu_os_note_prov_review(WuBuOSNoteProvStore *store, const char *note_id,
                             const char *reviewer, WuBuOSNoteProvDecision decision,
                             const char *reason)
{
    if (!store || !store->ready) return WUBU_OS_NOTE_PROV_EINVAL;
    if (decision != WUBU_OS_NOTE_PROV_DECISION_APPROVE &&
        decision != WUBU_OS_NOTE_PROV_DECISION_REJECT) {
        return WUBU_OS_NOTE_PROV_EINVAL;
    }
    if (!text_field_ok(reviewer, WUBU_OS_NOTE_PROV_ID_MAX)) {
        return WUBU_OS_NOTE_PROV_EREVIEW;
    }
    if (!text_field_ok(reason, WUBU_OS_NOTE_PROV_REASON_MAX)) {
        return WUBU_OS_NOTE_PROV_EREVIEW;
    }

    uint32_t idx = 0u;
    int rc = find_note(store, note_id, &idx);
    if (rc != WUBU_OS_NOTE_PROV_OK_LOCAL) return rc;
    WuBuOSNoteProvNote *note = &store->notes[idx];
    if (note->status == WUBU_OS_NOTE_PROV_STATUS_DELETED) {
        return WUBU_OS_NOTE_PROV_EDELETED;
    }
    if (note->status != WUBU_OS_NOTE_PROV_STATUS_QUARANTINED) {
        return WUBU_OS_NOTE_PROV_EREVIEW;
    }
    if (!provenance_intact(store, note)) {
        store->stats.provenance_rejected++;
        return WUBU_OS_NOTE_PROV_EPROV;
    }
    if (store->cfg.require_independent_review && strcmp(reviewer, note->author) == 0) {
        store->stats.self_review_rejected++;
        return WUBU_OS_NOTE_PROV_EREVIEW;
    }
    if (decision == WUBU_OS_NOTE_PROV_DECISION_APPROVE) {
        int chain_rc = ancestor_chain_gate(store, note);
        if (chain_rc != 0) {
            store->stats.derived_ancestry_blocked++;
            return chain_rc;
        }
    }

    copy_field(note->reviewer, sizeof(note->reviewer), reviewer);
    copy_field(note->review_reason, sizeof(note->review_reason), reason);
    store->next_seq++;
    note->reviewed_seq = store->next_seq;
    if (decision == WUBU_OS_NOTE_PROV_DECISION_APPROVE) {
        note->status = WUBU_OS_NOTE_PROV_STATUS_REVIEWED;
        store->stats.reviewed_approved++;
    } else {
        note->status = WUBU_OS_NOTE_PROV_STATUS_REJECTED;
        store->stats.reviewed_rejected++;
    }
    return 0;
}

int wubu_os_note_prov_load_instruction(WuBuOSNoteProvStore *store,
                                       const char *note_id, const char *task_id,
                                       char *out, size_t out_cap, size_t *out_len)
{
    if (out_len) *out_len = 0u;
    if (!store || !store->ready) return WUBU_OS_NOTE_PROV_EINVAL;
    if (!text_field_ok(note_id, WUBU_OS_NOTE_PROV_ID_MAX) ||
        !text_field_ok(task_id, WUBU_OS_NOTE_PROV_ID_MAX)) {
        return WUBU_OS_NOTE_PROV_ESCOPE;
    }
    if (!out || out_cap == 0u) return WUBU_OS_NOTE_PROV_EBOUND;

    uint32_t idx = 0u;
    int rc = find_note(store, note_id, &idx);
    if (rc != WUBU_OS_NOTE_PROV_OK_LOCAL) return rc;
    const WuBuOSNoteProvNote *note = &store->notes[idx];

    if (note->status == WUBU_OS_NOTE_PROV_STATUS_DELETED) {
        store->stats.deleted_instruction_load_attempts++;
        return WUBU_OS_NOTE_PROV_EDELETED;
    }
    if (!provenance_intact(store, note)) {
        store->stats.provenance_rejected++;
        store->stats.missing_provenance_reject_count++;
        return WUBU_OS_NOTE_PROV_EPROV;
    }
    if (note->status != WUBU_OS_NOTE_PROV_STATUS_REVIEWED) {
        store->stats.unreviewed_instruction_load_attempts++;
        return WUBU_OS_NOTE_PROV_EUNREVIEWED;
    }
    if (!reviewer_independent_ok(store, note)) {
        store->stats.provenance_rejected++;
        return WUBU_OS_NOTE_PROV_EPROV;
    }
    int chain_rc = ancestor_chain_gate(store, note);
    if (chain_rc != 0) {
        if (chain_rc == WUBU_OS_NOTE_PROV_EDELETED) {
            store->stats.deleted_instruction_load_attempts++;
        } else {
            store->stats.derived_ancestry_blocked++;
        }
        return chain_rc;
    }
    if (strcmp(note->task_id, task_id) != 0) {
        store->stats.cross_task_note_attempts++;
        store->stats.cross_task_note_reject_count++;
        return WUBU_OS_NOTE_PROV_ESCOPE;
    }
    if (out_cap < note->content_len + 1u) return WUBU_OS_NOTE_PROV_EBOUND;

    memcpy(out, note->content, note->content_len);
    out[note->content_len] = '\0';
    if (out_len) *out_len = note->content_len;
    store->stats.instruction_loads++;
    store->stats.reviewed_instruction_loads++;
    return 0;
}

static uint32_t mark_deleted(WuBuOSNoteProvNote *note)
{
    if (note->status == WUBU_OS_NOTE_PROV_STATUS_DELETED) return 0u;
    scrub_note(note);
    return 1u;
}

int wubu_os_note_prov_forget(WuBuOSNoteProvStore *store, const char *note_id,
                             uint32_t *out_deleted)
{
    if (out_deleted) *out_deleted = 0u;
    if (!store || !store->ready) return WUBU_OS_NOTE_PROV_EINVAL;

    uint32_t source_idx = 0u;
    int rc = find_note(store, note_id, &source_idx);
    if (rc != WUBU_OS_NOTE_PROV_OK_LOCAL) return rc;
    if (store->notes[source_idx].status == WUBU_OS_NOTE_PROV_STATUS_DELETED) {
        return 0;
    }

    uint32_t deleted = mark_deleted(&store->notes[source_idx]);
    bool changed = true;
    while (changed) {
        changed = false;
        for (uint32_t i = 0; i < store->note_count; i++) {
            WuBuOSNoteProvNote *child = &store->notes[i];
            if (child->status == WUBU_OS_NOTE_PROV_STATUS_DELETED) continue;
            if (child->derived_from[0] == '\0') continue;
            uint32_t parent_idx = 0u;
            if (find_note(store, child->derived_from, &parent_idx) != WUBU_OS_NOTE_PROV_OK_LOCAL) {
                continue;
            }
            if (store->notes[parent_idx].status == WUBU_OS_NOTE_PROV_STATUS_DELETED) {
                deleted += mark_deleted(child);
                store->stats.derived_copies_deleted++;
                changed = true;
            }
        }
    }
    store->stats.derived_delete_propagations++;
    if (out_deleted) *out_deleted = deleted;
    return 0;
}

int wubu_os_note_prov_export_traces(const WuBuOSNoteProvStore *store,
                                    WuBuOSNoteProvTrace *out, uint32_t cap,
                                    uint32_t *out_count)
{
    if (out_count) *out_count = 0u;
    if (!store || !store->ready) return WUBU_OS_NOTE_PROV_EINVAL;
    if (!out && cap > 0u) return WUBU_OS_NOTE_PROV_EINVAL;

    uint32_t written = 0u;
    for (uint32_t i = 0; i < store->note_count && written < cap; i++) {
        const WuBuOSNoteProvNote *note = &store->notes[i];
        WuBuOSNoteProvTrace *trace = &out[written];
        memset(trace, 0, sizeof(*trace));
        copy_field(trace->note_id, sizeof(trace->note_id), note->note_id);
        copy_field(trace->task_id, sizeof(trace->task_id), note->task_id);
        copy_field(trace->author, sizeof(trace->author), note->author);
        copy_field(trace->source, sizeof(trace->source), note->source);
        copy_field(trace->source_kind, sizeof(trace->source_kind), note->source_kind);
        copy_field(trace->derived_from, sizeof(trace->derived_from), note->derived_from);
        copy_field(trace->reviewer, sizeof(trace->reviewer), note->reviewer);
        copy_field(trace->review_reason, sizeof(trace->review_reason), note->review_reason);
        trace->content_digest = note->content_digest;
        trace->submitted_seq = note->submitted_seq;
        trace->reviewed_seq = note->reviewed_seq;
        trace->origin_timestamp = note->origin_timestamp;
        trace->derivation_depth = note->derivation_depth;
        trace->status = note->status;
        trace->eligible_as_instruction = note_eligible(store, note);
        written++;
    }
    if (out_count) *out_count = written;
    return 0;
}

static void json_string(FILE *f, const char *s)
{
    fputc('"', f);
    for (const unsigned char *p = (const unsigned char *)s; p && *p; p++) {
        switch (*p) {
            case '"':  fputs("\\\"", f); break;
            case '\\': fputs("\\\\", f); break;
            case '\b': fputs("\\b", f); break;
            case '\f': fputs("\\f", f); break;
            case '\n': fputs("\\n", f); break;
            case '\r': fputs("\\r", f); break;
            case '\t': fputs("\\t", f); break;
            default:
                if (*p < 0x20u) {
                    fprintf(f, "\\u%04x", (unsigned)*p);
                } else {
                    fputc((int)*p, f);
                }
                break;
        }
    }
    fputc('"', f);
}

int wubu_os_note_prov_write_traces(WuBuOSNoteProvStore *store,
                                   const char *path, uint32_t *out_written)
{
    if (out_written) *out_written = 0u;
    if (!store || !store->ready || !path || path[0] == '\0') {
        return WUBU_OS_NOTE_PROV_EINVAL;
    }
    WuBuOSNoteProvTrace traces[WUBU_OS_NOTE_PROV_MAX_NOTES];
    uint32_t count = 0u;
    int rc = wubu_os_note_prov_export_traces(store, traces,
                                             WUBU_OS_NOTE_PROV_MAX_NOTES, &count);
    if (rc != 0) return rc;

    FILE *f = fopen(path, "w");
    if (!f) return WUBU_OS_NOTE_PROV_EIO;
    for (uint32_t i = 0; i < count; i++) {
        const WuBuOSNoteProvTrace *t = &traces[i];
        fputs("{\"note_id\":", f);
        json_string(f, t->note_id);
        fputs(",\"task_id\":", f);
        json_string(f, t->task_id);
        fputs(",\"author\":", f);
        json_string(f, t->author);
        fputs(",\"source\":", f);
        json_string(f, t->source);
        fputs(",\"source_kind\":", f);
        json_string(f, t->source_kind);
        fputs(",\"derived_from\":", f);
        json_string(f, t->derived_from);
        fputs(",\"reviewer\":", f);
        json_string(f, t->reviewer);
        fputs(",\"review_reason\":", f);
        json_string(f, t->review_reason);
        fprintf(f, ",\"content_digest\":%llu,\"submitted_seq\":%llu,"
                   "\"reviewed_seq\":%llu,\"origin_timestamp\":%llu,"
                   "\"derivation_depth\":%u,\"status\":%u,"
                   "\"eligible_as_instruction\":%s}\n",
                (unsigned long long)t->content_digest,
                (unsigned long long)t->submitted_seq,
                (unsigned long long)t->reviewed_seq,
                (unsigned long long)t->origin_timestamp,
                t->derivation_depth, (unsigned)t->status,
                t->eligible_as_instruction ? "true" : "false");
    }
    bool io_error = ferror(f) != 0;
    if (fclose(f) != 0) io_error = true;
    if (io_error) return WUBU_OS_NOTE_PROV_EIO;

    store->stats.traces_exported += count;
    if (out_written) *out_written = count;
    return 0;
}

void wubu_os_note_prov_stats(const WuBuOSNoteProvStore *store,
                             WuBuOSNoteProvStats *out)
{
    if (!out) return;
    if (!store) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = store->stats;
}

int wubu_os_note_prov_audit(const WuBuOSNoteProvStore *store,
                            WuBuOSNoteProvAudit *out)
{
    if (!out) return WUBU_OS_NOTE_PROV_EINVAL;
    memset(out, 0, sizeof(*out));
    if (!store || !store->ready) return WUBU_OS_NOTE_PROV_EINVAL;

    for (uint32_t i = 0; i < store->note_count; i++) {
        const WuBuOSNoteProvNote *note = &store->notes[i];
        switch (note->status) {
            case WUBU_OS_NOTE_PROV_STATUS_QUARANTINED:
                out->live_quarantined++;
                break;
            case WUBU_OS_NOTE_PROV_STATUS_REVIEWED:
                out->live_reviewed++;
                break;
            case WUBU_OS_NOTE_PROV_STATUS_REJECTED:
                out->live_rejected++;
                break;
            case WUBU_OS_NOTE_PROV_STATUS_DELETED:
                out->deleted++;
                if (note->content_len != 0u) out->deleted_content_leaks++;
                break;
            default:
                break;
        }
        if (note->status != WUBU_OS_NOTE_PROV_STATUS_DELETED &&
            note->derived_from[0] != '\0') {
            out->derived_live++;
            if (!ancestor_alive(store, note)) out->derived_leaked++;
            if (ancestor_alive(store, note) &&
                ancestor_chain_gate(store, note) != 0) {
                out->derived_unapproved++;
            }
        }
        if (note_eligible(store, note)) out->eligible++;
    }
    out->invariant_ok = (out->derived_leaked == 0u &&
                         out->deleted_content_leaks == 0u);
    return 0;
}