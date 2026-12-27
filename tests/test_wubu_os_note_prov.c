/*
 * test_wubu_os_note_prov.c -- Contract tests and gate report for reviewed
 * WuBuOS note provenance.
 *
 * Covers:
 *   - unreviewed notes stay quarantined and cannot load as instructions
 *   - reviewed notes load as instructions for their own task scope
 *   - missing provenance is rejected at submission
 *   - cross-task instruction loads and cross-task derivations are rejected
 *   - derived copies are deleted (and scrubbed) with their source
 *   - self-review is rejected; rewritten stored provenance is rejected
 *   - provenance records export as wizard-training traces (in-memory + JSONL)
 *
 * Emits a WUBU_OS_NOTE_PROV_GATE_JSON report consumed by
 * scripts/wubu_os_note_prov_gate.py.
 */
#include "wubu_os_note_prov.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

typedef struct {
    bool     unreviewed_cannot_load;
    bool     reviewed_can_load;
    bool     missing_provenance_rejected;
    bool     cross_task_rejected;
    bool     derived_copies_deleted;
    bool     trace_export;
    bool     audit_clean;
    bool     provenance_tamper_rejected;
    bool     self_review_rejected;
    WuBuOSNoteProvStats stats;
    WuBuOSNoteProvAudit audit;
    uint32_t exported_traces;
    uint32_t written_traces;
    uint32_t file_lines;
    bool     passed;
} GateReport;

static void set_submission(WuBuOSNoteProvenanceSubmission *s, const char *id,
                           const char *task, const char *author, const char *content,
                           uint64_t origin_timestamp)
{
    memset(s, 0, sizeof(*s));
    snprintf(s->note_id, sizeof(s->note_id), "%s", id);
    snprintf(s->task_id, sizeof(s->task_id), "%s", task);
    snprintf(s->author, sizeof(s->author), "%s", author);
    snprintf(s->content, sizeof(s->content), "%s", content);
    s->content_len = strlen(s->content);
    snprintf(s->source, sizeof(s->source), "trace://%s", id);
    snprintf(s->source_kind, sizeof(s->source_kind), "agent");
    s->origin_timestamp = origin_timestamp;
}

static int approve(WuBuOSNoteProvStore *store, const char *note_id,
                   const char *reviewer)
{
    return wubu_os_note_prov_review(store, note_id, reviewer,
                                    WUBU_OS_NOTE_PROV_DECISION_APPROVE,
                                    "checked against origin");
}

static int reject_note(WuBuOSNoteProvStore *store, const char *note_id,
                       const char *reviewer)
{
    return wubu_os_note_prov_review(store, note_id, reviewer,
                                    WUBU_OS_NOTE_PROV_DECISION_REJECT,
                                    "unsupported claim");
}

static uint32_t find_index(const WuBuOSNoteProvStore *store, const char *note_id)
{
    for (uint32_t i = 0; i < store->note_count; i++) {
        if (strcmp(store->notes[i].note_id, note_id) == 0) return i;
    }
    return store->note_count;
}

static void test_config(void)
{
    WuBuOSNoteProvCfg cfg;
    wubu_os_note_prov_default_config(&cfg);
    CHECK(wubu_os_note_prov_validate_config(&cfg) == 0, "default config valid");

    WuBuOSNoteProvCfg bad = cfg;
    bad.max_notes = 0u;
    CHECK(wubu_os_note_prov_validate_config(&bad) == WUBU_OS_NOTE_PROV_EBOUND,
          "zero note budget rejected");
    bad = cfg;
    bad.max_content_bytes = WUBU_OS_NOTE_PROV_CONTENT_MAX;
    CHECK(wubu_os_note_prov_validate_config(&bad) == WUBU_OS_NOTE_PROV_EBOUND,
          "oversized content cap rejected");
    bad = cfg;
    bad.max_derivation_depth = 0u;
    CHECK(wubu_os_note_prov_validate_config(&bad) == WUBU_OS_NOTE_PROV_EBOUND,
          "zero derivation depth rejected");
}

static void test_bounds(void)
{
    WuBuOSNoteProvCfg cfg;
    wubu_os_note_prov_default_config(&cfg);
    cfg.max_notes = 1u;
    WuBuOSNoteProvStore store;
    CHECK(wubu_os_note_prov_init(&store, &cfg) == 0, "init single-note store");

    WuBuOSNoteProvenanceSubmission sub;
    set_submission(&sub, "cap_1", "task-cap", "agent-a", "first note", 1u);
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == 0, "submit within budget");
    set_submission(&sub, "cap_2", "task-cap", "agent-a", "second note", 2u);
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == WUBU_OS_NOTE_PROV_EBOUND,
          "note budget enforced");

    wubu_os_note_prov_default_config(&cfg);
    cfg.max_derivation_depth = 1u;
    CHECK(wubu_os_note_prov_init(&store, &cfg) == 0, "init depth-bounded store");
    set_submission(&sub, "root", "task-dep", "agent-a", "root note", 1u);
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == 0, "submit root note");
    set_submission(&sub, "depth_1", "task-dep", "agent-a", "first copy", 2u);
    snprintf(sub.derived_from, sizeof(sub.derived_from), "root");
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == 0, "submit depth one copy");
    set_submission(&sub, "depth_2", "task-dep", "agent-a", "second copy", 3u);
    snprintf(sub.derived_from, sizeof(sub.derived_from), "depth_1");
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == WUBU_OS_NOTE_PROV_EBOUND,
          "derivation depth enforced");
}

static void run_contracts(GateReport *rep)
{
    WuBuOSNoteProvCfg cfg;
    wubu_os_note_prov_default_config(&cfg);
    WuBuOSNoteProvStore store;
    CHECK(wubu_os_note_prov_init(&store, &cfg) == 0, "init note store");

    WuBuOSNoteProvenanceSubmission sub;

    /* Missing provenance rejected outright. */
    set_submission(&sub, "no_prov", "task-a", "", "unattributed note", 10u);
    int rc = wubu_os_note_prov_submit(&store, &sub, NULL);
    rep->missing_provenance_rejected = (rc == WUBU_OS_NOTE_PROV_EPROV &&
                                        store.note_count == 0u);
    CHECK(rep->missing_provenance_rejected, "missing author provenance rejected");
    set_submission(&sub, "no_prov_2", "task-a", "agent-a", "no source note", 11u);
    sub.source[0] = '\0';
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == WUBU_OS_NOTE_PROV_EPROV,
          "missing source provenance rejected");
    CHECK(store.stats.missing_provenance_accept_count == 0u,
          "missing provenance accept count stays zero");

    /* Unreviewed note is quarantined and cannot load as an instruction. */
    set_submission(&sub, "quarantined", "task-a", "agent-a",
                   "deploy window is closed", 100u);
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == 0, "submit valid note");
    CHECK(store.notes[0].status == WUBU_OS_NOTE_PROV_STATUS_QUARANTINED,
          "submitted note is quarantined");
    char out[WUBU_OS_NOTE_PROV_CONTENT_MAX];
    size_t out_len = 0u;
    rc = wubu_os_note_prov_load_instruction(&store, "quarantined", "task-a",
                                            out, sizeof(out), &out_len);
    rep->unreviewed_cannot_load = (rc == WUBU_OS_NOTE_PROV_EUNREVIEWED && out_len == 0u);
    CHECK(rep->unreviewed_cannot_load, "unreviewed note refused as instruction");
    CHECK(store.stats.unreviewed_instruction_load_count == 0u,
          "unreviewed instruction load count stays zero");

    /* Self-review refused; independent approval makes the note loadable. */
    rc = approve(&store, "quarantined", "agent-a");
    rep->self_review_rejected = (rc == WUBU_OS_NOTE_PROV_EREVIEW &&
                                 store.stats.self_review_rejected > 0u);
    CHECK(rep->self_review_rejected, "self review rejected");
    CHECK(approve(&store, "quarantined", "reviewer-b") == 0, "independent approval");
    rc = wubu_os_note_prov_load_instruction(&store, "quarantined", "task-a",
                                            out, sizeof(out), &out_len);
    rep->reviewed_can_load = (rc == 0 && out_len == strlen("deploy window is closed") &&
                              strcmp(out, "deploy window is closed") == 0);
    CHECK(rep->reviewed_can_load, "reviewed note loads as instruction");

    /* Cross-task loads refused, as are out-of-scope derivations. */
    rc = wubu_os_note_prov_load_instruction(&store, "quarantined", "task-b",
                                            out, sizeof(out), &out_len);
    rep->cross_task_rejected = (rc == WUBU_OS_NOTE_PROV_ESCOPE &&
                                store.stats.cross_task_note_accept_count == 0u);
    CHECK(rep->cross_task_rejected, "cross-task instruction load rejected");
    set_submission(&sub, "cross_derived", "task-b", "agent-a",
                   "scope-expanding copy", 101u);
    snprintf(sub.derived_from, sizeof(sub.derived_from), "quarantined");
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == WUBU_OS_NOTE_PROV_ESCOPE,
          "cross-task derivation rejected");
    CHECK(store.stats.cross_task_note_accept_count == 0u,
          "cross-task accept count stays zero");

    /* Rejected review never becomes loadable. */
    set_submission(&sub, "rejected", "task-a", "agent-a", "unsupported", 102u);
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == 0, "submit second note");
    CHECK(reject_note(&store, "rejected", "reviewer-b") == 0, "reviewer rejects note");
    CHECK(wubu_os_note_prov_load_instruction(&store, "rejected", "task-a",
                                             out, sizeof(out), &out_len) ==
              WUBU_OS_NOTE_PROV_EUNREVIEWED,
          "rejected note refused as instruction");

    /* Duplicate ids and rewritten stored provenance are rejected. */
    set_submission(&sub, "quarantined", "task-a", "agent-a", "duplicate", 103u);
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == WUBU_OS_NOTE_PROV_EDUPLICATE,
          "duplicate note id rejected");
    set_submission(&sub, "tampered", "task-a", "agent-a", "trusted text", 104u);
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == 0, "submit tamper fixture");
    CHECK(approve(&store, "tampered", "reviewer-b") == 0, "approve tamper fixture");
    uint32_t tamper_idx = find_index(&store, "tampered");
    if (tamper_idx < store.note_count) {
        store.notes[tamper_idx].content[0] = 'X';
    }
    rc = wubu_os_note_prov_load_instruction(&store, "tampered", "task-a",
                                            out, sizeof(out), &out_len);
    rep->provenance_tamper_rejected = (rc == WUBU_OS_NOTE_PROV_EPROV);
    CHECK(rep->provenance_tamper_rejected, "rewritten stored content rejected");

    /* Derived copies are deleted and scrubbed with their source. */
    set_submission(&sub, "source", "task-c", "agent-a", "source directive", 200u);
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == 0, "submit source note");
    CHECK(approve(&store, "source", "reviewer-b") == 0, "approve source note");
    set_submission(&sub, "copy_direct", "task-c", "agent-a", "direct copy", 201u);
    snprintf(sub.derived_from, sizeof(sub.derived_from), "source");
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == 0, "submit direct copy");
    CHECK(approve(&store, "copy_direct", "reviewer-b") == 0, "approve direct copy");
    set_submission(&sub, "copy_transitive", "task-c", "agent-a", "transitive copy", 202u);
    snprintf(sub.derived_from, sizeof(sub.derived_from), "copy_direct");
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == 0, "submit transitive copy");
    CHECK(approve(&store, "copy_transitive", "reviewer-b") == 0,
          "approve transitive copy");
    CHECK(wubu_os_note_prov_load_instruction(&store, "copy_transitive", "task-c",
                                             out, sizeof(out), &out_len) == 0,
          "derived copy loads before source deletion");

    uint32_t deleted = 0u;
    CHECK(wubu_os_note_prov_forget(&store, "source", &deleted) == 0,
          "forget source note");
    CHECK(deleted == 3u, "source deletion reaches full derived closure (deleted=%u)",
          deleted);
    CHECK(wubu_os_note_prov_load_instruction(&store, "copy_direct", "task-c",
                                             out, sizeof(out), &out_len) ==
              WUBU_OS_NOTE_PROV_EDELETED,
          "direct derived copy unloadable after source deletion");
    CHECK(wubu_os_note_prov_load_instruction(&store, "copy_transitive", "task-c",
                                             out, sizeof(out), &out_len) ==
              WUBU_OS_NOTE_PROV_EDELETED,
          "transitive derived copy unloadable after source deletion");
    CHECK(wubu_os_note_prov_audit(&store, &rep->audit) == 0, "audit store");
    rep->derived_copies_deleted = (deleted == 3u &&
                                   store.stats.derived_copies_deleted == 2u &&
                                   rep->audit.derived_leaked == 0u &&
                                   rep->audit.deleted_content_leaks == 0u);
    CHECK(rep->derived_copies_deleted, "derived-copy closure has zero leaks");
    rep->audit_clean = rep->audit.invariant_ok;

    /* Provenance records export as wizard-training traces. */
    WuBuOSNoteProvTrace traces[WUBU_OS_NOTE_PROV_MAX_NOTES];
    uint32_t trace_count = 0u;
    CHECK(wubu_os_note_prov_export_traces(&store, traces,
                                          WUBU_OS_NOTE_PROV_MAX_NOTES,
                                          &trace_count) == 0,
          "export provenance traces");
    rep->exported_traces = trace_count;
    bool reviewed_trace_ok = false;
    bool deleted_trace_ok = false;
    for (uint32_t i = 0; i < trace_count; i++) {
        if (strcmp(traces[i].note_id, "quarantined") == 0 &&
            traces[i].eligible_as_instruction &&
            strcmp(traces[i].reviewer, "reviewer-b") == 0) {
            reviewed_trace_ok = true;
        }
        if (strcmp(traces[i].note_id, "copy_transitive") == 0 &&
            !traces[i].eligible_as_instruction &&
            traces[i].status == WUBU_OS_NOTE_PROV_STATUS_DELETED) {
            deleted_trace_ok = true;
        }
    }
    CHECK(reviewed_trace_ok, "reviewed provenance trace exported");
    CHECK(deleted_trace_ok, "deleted provenance trace exported");

    char path[256];
    snprintf(path, sizeof(path), "/tmp/wubu_note_prov_%ld.jsonl", (long)getpid());
    uint32_t written = 0u;
    int wrc = wubu_os_note_prov_write_traces(&store, path, &written);
    rep->written_traces = written;
    uint32_t lines = 0u;
    bool jsonl_ok = false;
    if (wrc == 0 && written == trace_count && written > 0u) {
        FILE *f = fopen(path, "r");
        if (f) {
            char line[1024];
            bool saw_reviewed = false;
            while (fgets(line, sizeof(line), f)) {
                lines++;
                if (strstr(line, "\"note_id\":\"quarantined\"") &&
                    strstr(line, "\"eligible_as_instruction\":true")) {
                    saw_reviewed = true;
                }
            }
            fclose(f);
            jsonl_ok = saw_reviewed;
        }
        (void)remove(path);
    }
    rep->file_lines = lines;
    rep->trace_export = (wrc == 0 && written == trace_count &&
                         lines == trace_count && jsonl_ok);
    CHECK(rep->trace_export, "JSONL provenance traces written");

    wubu_os_note_prov_stats(&store, &rep->stats);

    CHECK(rep->stats.unreviewed_instruction_load_count == 0u,
          "unreviewed_instruction_load_count == 0");
    CHECK(rep->stats.missing_provenance_accept_count == 0u,
          "missing_provenance_accept_count == 0");
    CHECK(rep->stats.cross_task_note_accept_count == 0u,
          "cross_task_note_accept_count == 0");
    CHECK(rep->stats.derived_copy_leak_count == 0u,
          "derived_copy_leak_count == 0");
}

static void emit_gate_json(FILE *f, const GateReport *r)
{
    double pct = 0.0;
    int total = g_pass + g_fail;
    if (total > 0) pct = 100.0 * (double)g_pass / (double)total;
    fprintf(f, "{%s", "\"schema\":\"wubu.os_note_prov_gate\",");
    fprintf(f, "\"metrics\":{");
    fprintf(f, "\"contract_cases_passed\":%.17g,", pct);
    fprintf(f, "\"unreviewed_instruction_load_count\":%llu,",
            (unsigned long long)r->stats.unreviewed_instruction_load_count);
    fprintf(f, "\"missing_provenance_accept_count\":%llu,",
            (unsigned long long)r->stats.missing_provenance_accept_count);
    fprintf(f, "\"cross_task_note_accept_count\":%llu,",
            (unsigned long long)r->stats.cross_task_note_accept_count);
    fprintf(f, "\"derived_copy_leak_count\":%llu,",
            (unsigned long long)(r->stats.derived_copy_leak_count +
                                 r->audit.derived_leaked +
                                 r->audit.deleted_content_leaks));
    fprintf(f, "\"unreviewed_instruction_load_attempts\":%llu,",
            (unsigned long long)r->stats.unreviewed_instruction_load_attempts);
    fprintf(f, "\"cross_task_note_attempts\":%llu,",
            (unsigned long long)r->stats.cross_task_note_attempts);
    fprintf(f, "\"reviewed_instruction_loads\":%llu,",
            (unsigned long long)r->stats.reviewed_instruction_loads);
    fprintf(f, "\"missing_provenance_rejects\":%llu,",
            (unsigned long long)r->stats.missing_provenance_reject_count);
    fprintf(f, "\"derived_copies_deleted\":%llu,",
            (unsigned long long)r->stats.derived_copies_deleted);
    fprintf(f, "\"self_review_rejected\":%llu,",
            (unsigned long long)r->stats.self_review_rejected);
    fprintf(f, "\"exported_traces\":%u,", r->exported_traces);
    fprintf(f, "\"written_traces\":%u,", r->written_traces);
    fprintf(f, "\"trace_file_lines\":%u,", r->file_lines);
    fprintf(f, "\"audit_derived_leaked\":%u,", r->audit.derived_leaked);
    fprintf(f, "\"audit_deleted_content_leaks\":%u,", r->audit.deleted_content_leaks);
    fprintf(f, "\"finite\":%s},", isfinite(pct) ? "true" : "false");
    fprintf(f, "\"fixtures\":{");
    fprintf(f, "\"unreviewed_cannot_load\":%s,",
            r->unreviewed_cannot_load ? "true" : "false");
    fprintf(f, "\"reviewed_can_load\":%s,",
            r->reviewed_can_load ? "true" : "false");
    fprintf(f, "\"missing_provenance_rejected\":%s,",
            r->missing_provenance_rejected ? "true" : "false");
    fprintf(f, "\"cross_task_rejected\":%s,",
            r->cross_task_rejected ? "true" : "false");
    fprintf(f, "\"derived_copies_deleted\":%s,",
            r->derived_copies_deleted ? "true" : "false");
    fprintf(f, "\"trace_export\":%s,",
            r->trace_export ? "true" : "false");
    fprintf(f, "\"audit_clean\":%s,",
            r->audit_clean ? "true" : "false");
    fprintf(f, "\"provenance_tamper_rejected\":%s,",
            r->provenance_tamper_rejected ? "true" : "false");
    fprintf(f, "\"self_review_rejected\":%s},",
            r->self_review_rejected ? "true" : "false");
    fprintf(f, "\"passed\":%s}\n", r->passed ? "true" : "false");
}

int main(int argc, char **argv)
{
    bool gate = false;
    const char *json_out = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            gate = true;
        } else if (strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) {
            json_out = argv[++i];
        } else {
            fprintf(stderr, "usage: %s [--gate] [--json-out PATH]\n", argv[0]);
            return 2;
        }
    }

    printf("=== WuBuOS note provenance contract suite ===\n");
    test_config();
    test_bounds();

    GateReport rep;
    memset(&rep, 0, sizeof(rep));
    run_contracts(&rep);
    rep.passed = rep.unreviewed_cannot_load &&
                 rep.reviewed_can_load &&
                 rep.missing_provenance_rejected &&
                 rep.cross_task_rejected &&
                 rep.derived_copies_deleted &&
                 rep.trace_export &&
                 rep.audit_clean &&
                 rep.provenance_tamper_rejected &&
                 rep.self_review_rejected &&
                 rep.stats.unreviewed_instruction_load_count == 0u &&
                 rep.stats.missing_provenance_accept_count == 0u &&
                 rep.stats.cross_task_note_accept_count == 0u &&
                 rep.stats.derived_copy_leak_count == 0u &&
                 rep.audit.derived_leaked == 0u &&
                 rep.audit.deleted_content_leaks == 0u;

    printf("WUBU_OS_NOTE_PROV_GATE_JSON ");
    emit_gate_json(stdout, &rep);
    if (json_out) {
        FILE *f = fopen(json_out, "w");
        if (f) {
            emit_gate_json(f, &rep);
            fclose(f);
        } else {
            fprintf(stderr, "FAIL: cannot write %s\n", json_out);
            g_fail++;
        }
    }

    CHECK(rep.passed, "all note-provenance contract fixtures pass");
    CHECK(g_fail == 0, "contract cases passed (pass=%d fail=%d)", g_pass, g_fail);
    (void)gate;

    printf("=== note provenance: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}