/*
 * test_wubu_os_note_prov_ancestry.c -- Regression suite for derivation-chain
 * review inheritance in the WuBuOS note provenance store.
 *
 * Pins the confirmed weakness: before this test, a derived child could be
 * approved and loaded as an instruction while its parent was still
 * quarantined or had been rejected, laundering an unreviewed or revoked note
 * past the review gate.
 *
 * Emits a WUBU_OS_NOTE_PROV_ANCESTRY_GATE_JSON report consumed by
 * scripts/wubu_os_note_prov_ancestry_gate.py.
 */
#include "wubu_os_note_prov.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

typedef struct {
    bool     quarantined_ancestor_blocked;
    bool     rejected_ancestor_blocked;
    bool     revoked_derivation_refused;
    bool     tampered_ancestor_blocked;
    bool     reviewed_chain_loads;
    bool     audit_tracks_unapproved;
    uint32_t ancestry_blocks;
    uint32_t unapproved_before;
    uint32_t unapproved_after;
    bool     passed;
} GateReport;

static void set_submission(WuBuOSNoteProvenanceSubmission *s, const char *id,
                           const char *task, const char *content)
{
    memset(s, 0, sizeof(*s));
    snprintf(s->note_id, sizeof(s->note_id), "%s", id);
    snprintf(s->task_id, sizeof(s->task_id), "%s", task);
    snprintf(s->author, sizeof(s->author), "agent-a");
    snprintf(s->content, sizeof(s->content), "%s", content);
    s->content_len = strlen(s->content);
    snprintf(s->source, sizeof(s->source), "trace://%s", id);
    snprintf(s->source_kind, sizeof(s->source_kind), "agent");
    s->origin_timestamp = 1u;
}

static void set_derived(WuBuOSNoteProvenanceSubmission *s, const char *id,
                        const char *task, const char *content,
                        const char *parent_id)
{
    set_submission(s, id, task, content);
    snprintf(s->derived_from, sizeof(s->derived_from), "%s", parent_id);
}

static int approve(WuBuOSNoteProvStore *store, const char *note_id)
{
    return wubu_os_note_prov_review(store, note_id, "reviewer-b",
                                    WUBU_OS_NOTE_PROV_DECISION_APPROVE,
                                    "checked against origin");
}

static int reject_note(WuBuOSNoteProvStore *store, const char *note_id)
{
    return wubu_os_note_prov_review(store, note_id, "reviewer-b",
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

static bool load_ok(WuBuOSNoteProvStore *store, const char *note_id,
                    const char *task_id, int *out_rc)
{
    char out[WUBU_OS_NOTE_PROV_CONTENT_MAX];
    size_t out_len = 0u;
    int rc = wubu_os_note_prov_load_instruction(store, note_id, task_id, out,
                                                sizeof(out), &out_len);
    if (out_rc) *out_rc = rc;
    if (rc != 0) return false;
    return out_len > 0u && strcmp(out, store->notes[find_index(store, note_id)].content) == 0;
}

/* A staged child of a still-quarantined parent cannot be approved, and its
 * audit counter exposes the dangling dependency until the chain is reviewed. */
static void test_quarantined_ancestor(GateReport *rep)
{
    WuBuOSNoteProvCfg cfg;
    wubu_os_note_prov_default_config(&cfg);
    WuBuOSNoteProvStore store;
    CHECK(wubu_os_note_prov_init(&store, &cfg) == 0, "init quarantine store");

    WuBuOSNoteProvenanceSubmission sub;
    set_submission(&sub, "parent_q", "task-q", "unreviewed directive");
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == 0, "submit quarantined parent");
    set_derived(&sub, "child_q", "task-q", "unreviewed directive", "parent_q");
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == 0,
          "stage child derived from quarantined parent");

    int rc = approve(&store, "child_q");
    bool blocked = (rc == WUBU_OS_NOTE_PROV_EUNREVIEWED);
    CHECK(blocked, "child of quarantined parent cannot be approved (rc=%d)", rc);

    WuBuOSNoteProvAudit audit;
    CHECK(wubu_os_note_prov_audit(&store, &audit) == 0, "audit staged chain");
    rep->unapproved_before = audit.derived_unapproved;
    CHECK(audit.derived_unapproved == 1u,
          "audit counts dangling derived note (got %u)", audit.derived_unapproved);

    CHECK(approve(&store, "parent_q") == 0, "approve quarantined parent");
    CHECK(approve(&store, "child_q") == 0, "approve child after parent review");
    CHECK(wubu_os_note_prov_audit(&store, &audit) == 0, "audit reviewed chain");
    rep->unapproved_after = audit.derived_unapproved;
    CHECK(audit.derived_unapproved == 0u, "audit clean after chain review");

    int load_rc = 0;
    bool loaded = load_ok(&store, "child_q", "task-q", &load_rc);
    rep->quarantined_ancestor_blocked =
        blocked && load_rc == 0 && loaded && audit.derived_unapproved == 0u;
    rep->reviewed_chain_loads = loaded;
    CHECK(rep->quarantined_ancestor_blocked, "fully reviewed chain still loads");
}

/* A rejected parent revokes its descendants: no further derivation is
 * admitted, approval is refused, and a previously reviewed child is refused
 * at load time even if the parent status was changed out of band. */
static void test_rejected_ancestor(GateReport *rep)
{
    WuBuOSNoteProvCfg cfg;
    wubu_os_note_prov_default_config(&cfg);
    WuBuOSNoteProvStore store;
    CHECK(wubu_os_note_prov_init(&store, &cfg) == 0, "init rejection store");

    WuBuOSNoteProvenanceSubmission sub;
    set_submission(&sub, "parent_r", "task-r", "poison claim");
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == 0, "submit parent_r");
    set_derived(&sub, "child_r", "task-r", "poison claim", "parent_r");
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == 0, "stage child_r");
    CHECK(reject_note(&store, "parent_r") == 0, "reviewer rejects parent_r");

    int rc = approve(&store, "child_r");
    bool approve_blocked = (rc == WUBU_OS_NOTE_PROV_EREVOKED);
    CHECK(approve_blocked, "child of rejected parent cannot be approved (rc=%d)", rc);

    set_derived(&sub, "child_r2", "task-r", "poison claim", "parent_r");
    rc = wubu_os_note_prov_submit(&store, &sub, NULL);
    bool derive_refused = (rc == WUBU_OS_NOTE_PROV_EREVOKED);
    CHECK(derive_refused, "new derivation from rejected parent refused (rc=%d)", rc);
    rep->revoked_derivation_refused = derive_refused;

    /* Out-of-band revocation of an already-approved parent must fail closed. */
    set_submission(&sub, "parent_r2", "task-r", "later revoked claim");
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == 0, "submit parent_r2");
    CHECK(approve(&store, "parent_r2") == 0, "approve parent_r2");
    set_derived(&sub, "child_r3", "task-r", "later revoked claim", "parent_r2");
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == 0, "stage child_r3");
    CHECK(approve(&store, "child_r3") == 0, "approve child_r3");
    uint32_t parent_idx = find_index(&store, "parent_r2");
    CHECK(parent_idx < store.note_count, "find approved parent");
    if (parent_idx < store.note_count) {
        store.notes[parent_idx].status = WUBU_OS_NOTE_PROV_STATUS_REJECTED;
    }
    int load_rc = 0;
    char out[WUBU_OS_NOTE_PROV_CONTENT_MAX];
    size_t out_len = 0u;
    int lr = wubu_os_note_prov_load_instruction(&store, "child_r3", "task-r",
                                                out, sizeof(out), &out_len);
    load_rc = lr;
    bool load_blocked = (lr == WUBU_OS_NOTE_PROV_EREVOKED);
    CHECK(load_blocked, "load refused when ancestor revoked out of band (rc=%d)", load_rc);

    rep->rejected_ancestor_blocked = approve_blocked && derive_refused && load_blocked;
}

/* Tampering an ancestor's stored content must taint every descendant even
 * when the descendant's own content and digest are intact. */
static void test_tampered_ancestor(GateReport *rep)
{
    WuBuOSNoteProvCfg cfg;
    wubu_os_note_prov_default_config(&cfg);
    WuBuOSNoteProvStore store;
    CHECK(wubu_os_note_prov_init(&store, &cfg) == 0, "init tamper store");

    WuBuOSNoteProvenanceSubmission sub;
    set_submission(&sub, "root_t", "task-t", "authentic root");
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == 0, "submit root_t");
    CHECK(approve(&store, "root_t") == 0, "approve root_t");
    set_derived(&sub, "leaf_t", "task-t", "derived copy", "root_t");
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == 0, "submit leaf_t");
    CHECK(approve(&store, "leaf_t") == 0, "approve leaf_t");

    int load_rc = 0;
    CHECK(load_ok(&store, "leaf_t", "task-t", &load_rc), "leaf loads before tamper");

    uint32_t root_idx = find_index(&store, "root_t");
    CHECK(root_idx < store.note_count, "find root_t");
    if (root_idx < store.note_count) store.notes[root_idx].content[0] = 'X';

    char out[WUBU_OS_NOTE_PROV_CONTENT_MAX];
    size_t out_len = 0u;
    int rc = wubu_os_note_prov_load_instruction(&store, "leaf_t", "task-t",
                                                out, sizeof(out), &out_len);
    bool blocked = (rc == WUBU_OS_NOTE_PROV_EPROV);
    CHECK(blocked, "tampered ancestor blocks descendant load (rc=%d)", rc);
    rep->tampered_ancestor_blocked = blocked;
}

int main(int argc, char **argv)
{
    const char *json_out = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) {
            json_out = argv[++i];
        } else {
            fprintf(stderr, "usage: %s [--json-out PATH]\n", argv[0]);
            return 2;
        }
    }

    printf("=== WuBuOS note provenance derivation-ancestry suite ===\n");
    GateReport rep;
    memset(&rep, 0, sizeof(rep));
    test_quarantined_ancestor(&rep);
    test_rejected_ancestor(&rep);
    test_tampered_ancestor(&rep);

    WuBuOSNoteProvCfg cfg;
    wubu_os_note_prov_default_config(&cfg);
    WuBuOSNoteProvStore store;
    CHECK(wubu_os_note_prov_init(&store, &cfg) == 0, "init stats store");
    WuBuOSNoteProvenanceSubmission sub;
    set_submission(&sub, "p", "task-s", "root body");
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == 0, "submit stats parent");
    set_derived(&sub, "c", "task-s", "child body", "p");
    CHECK(wubu_os_note_prov_submit(&store, &sub, NULL) == 0, "submit stats child");
    int arc = approve(&store, "c");
    CHECK(arc == WUBU_OS_NOTE_PROV_EUNREVIEWED,
          "stats child approval blocked until parent review");
    rep.ancestry_blocks = (uint32_t)store.stats.derived_ancestry_blocked;
    CHECK(rep.ancestry_blocks >= 1u, "derived_ancestry_blocked counted (%u)",
          rep.ancestry_blocks);

    rep.audit_tracks_unapproved = (rep.unapproved_before == 1u &&
                                   rep.unapproved_after == 0u);
    rep.passed = rep.quarantined_ancestor_blocked &&
                 rep.rejected_ancestor_blocked &&
                 rep.revoked_derivation_refused &&
                 rep.tampered_ancestor_blocked &&
                 rep.reviewed_chain_loads &&
                 rep.audit_tracks_unapproved &&
                 rep.ancestry_blocks >= 1u;

    double pct = 0.0;
    int total = g_pass + g_fail;
    if (total > 0) pct = 100.0 * (double)g_pass / (double)total;
    FILE *json = stdout;
    if (json_out) {
        json = fopen(json_out, "w");
        if (!json) {
            fprintf(stderr, "FAIL: cannot write %s\n", json_out);
            g_fail++;
            json = stdout;
        }
    }
    fprintf(json, "{%s", "\"schema\":\"wubu.os_note_prov_ancestry_gate\",");
    fprintf(json, "\"metrics\":{");
    fprintf(json, "\"contract_cases_passed\":%.17g,", pct);
    fprintf(json, "\"ancestry_blocks\":%u,", rep.ancestry_blocks);
    fprintf(json, "\"unapproved_before\":%u,", rep.unapproved_before);
    fprintf(json, "\"unapproved_after\":%u,", rep.unapproved_after);
    fprintf(json, "\"finite\":%s},", isfinite(pct) ? "true" : "false");
    fprintf(json, "\"fixtures\":{");
    fprintf(json, "\"quarantined_ancestor_blocked\":%s,",
            rep.quarantined_ancestor_blocked ? "true" : "false");
    fprintf(json, "\"rejected_ancestor_blocked\":%s,",
            rep.rejected_ancestor_blocked ? "true" : "false");
    fprintf(json, "\"revoked_derivation_refused\":%s,",
            rep.revoked_derivation_refused ? "true" : "false");
    fprintf(json, "\"tampered_ancestor_blocked\":%s,",
            rep.tampered_ancestor_blocked ? "true" : "false");
    fprintf(json, "\"reviewed_chain_loads\":%s,",
            rep.reviewed_chain_loads ? "true" : "false");
    fprintf(json, "\"audit_tracks_unapproved\":%s},",
            rep.audit_tracks_unapproved ? "true" : "false");
    fprintf(json, "\"passed\":%s}\n", rep.passed ? "true" : "false");
    if (json != stdout) fclose(json);

    CHECK(rep.passed, "all ancestry regression fixtures pass");
    CHECK(g_fail == 0, "ancestry cases passed (pass=%d fail=%d)", g_pass, g_fail);
    printf("=== note provenance ancestry: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
