/*
 * wubu_os_train_wiring.c -- merge-train CLI hooks for WuBuOS subsystem lanes.
 *
 * Each mode calls the lane's public API from a production entry point and
 * prints one deterministic JSON summary line.  All bounds come from the
 * module's own configuration struct; the small fixture values here are demo
 * inputs, not tuned operating points.
 */
#include "wubu_os_train_wiring.h"

#include "wubu_os.h"
#include "wubu_os_cap_delegate.h"
#include "wubu_os_effect_outbox.h"
#include "wubu_os_egress.h"
#include "wubu_os_error_channel.h"
#include "wubu_os_fd_table.h"
#include "wubu_os_fetched.h"
#include "wubu_os_mediate.h"
#include "wubu_os_note_prov.h"
#include "wubu_os_perm_monitor.h"
#include "wubu_os_restricted_view.h"
#include "wubu_os_schedule_restore.h"
#include "wubu_os_skill_admit.h"
#include "wubu_os_taint_log.h"
#include "wubu_os_task_stop.h"
#include "wubu_os_token_quota.h"
#include "wubu_os_trusted_clock.h"
#include "wubu_os_versioned_memory.h"

#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static WuBuOSEffectClass outbox_classify(void *ctx, const char *sink,
                                         const char *payload, size_t payload_len)
{
    (void)ctx;
    (void)sink;
    (void)payload;
    (void)payload_len;
    return WUBU_OS_EFFECT_CLASS_IRREVERSIBLE;
}

static int outbox_release(void *ctx, const WuBuOSEffectRecord *record)
{
    (void)ctx;
    (void)record;
    return 0;
}

static int run_effect_outbox(void)
{
    const char *log_path = "/tmp/wubuos_effect_outbox_demo.log";
    unlink(log_path);
    WuBuOSEffectOutboxCfg cfg;
    wubu_os_effect_outbox_default_config(&cfg);
    cfg.classify = outbox_classify;
    cfg.sync_on_write = false;
    (void)snprintf(cfg.log_path, sizeof(cfg.log_path), "%s", log_path);
    WuBuOSEffectOutbox outbox;
    int rc = wubu_os_effect_outbox_init(&outbox, &cfg);
    if (rc != 0) {
        printf("{\"mode\":\"effect-outbox\",\"ok\":false,\"rc\":%d}\n", rc);
        return 1;
    }
    WuBuOSEffectClass cls = WUBU_OS_EFFECT_CLASS_IRREVERSIBLE;
    rc = wubu_os_effect_outbox_submit(&outbox, 1u, 101u, "smtp",
                                      "hello", sizeof("hello") - 1u, &cls);
    if (rc == 0) rc = wubu_os_effect_outbox_commit(&outbox, outbox_release, NULL);
    WuBuOSEffectOutboxStats st;
    memset(&st, 0, sizeof(st));
    wubu_os_effect_outbox_stats(&outbox, &st);
    bool ok = rc == 0 && st.released_effects >= 1u;
    printf("{\"mode\":\"effect-outbox\",\"submitted\":%llu,\"released\":%llu,"
           "\"discarded\":%llu,\"ok\":%s}\n",
           (unsigned long long)(st.staged_irreversible + st.passed_through_reversible),
           (unsigned long long)st.released_effects,
           (unsigned long long)st.discarded_effects, ok ? "true" : "false");
    wubu_os_effect_outbox_destroy(&outbox);
    unlink(log_path);
    return ok ? 0 : 1;
}

static int run_cap_delegate(void)
{
    WuBuOsCapDelegatorCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.max_tasks = 16u;
    cfg.max_traces = 32u;
    for (size_t i = 0u; i < sizeof(cfg.guard_key); i++) {
        cfg.guard_key[i] = (uint8_t)(0x41u + (unsigned)i);
    }
    WuBuOsCapDelegator delegator;
    int rc = wubu_os_cap_delegator_init(&delegator, &cfg);
    if (rc != WUBU_OS_CAP_DELEGATE_OK) {
        printf("{\"mode\":\"cap-delegate\",\"ok\":false,\"rc\":%d}\n", rc);
        return 1;
    }
    uint64_t root_rights = WUBU_OS_CAP_RIGHT_FS_READ | WUBU_OS_CAP_RIGHT_FS_WRITE |
                           WUBU_OS_CAP_RIGHT_DELEGATE;
    WuBuOsCapRecord rec;
    memset(&rec, 0, sizeof(rec));
    rc = wubu_os_cap_root_grant(&delegator, 1u, "root", root_rights, 100u, 3u, &rec);
    if (rc == WUBU_OS_CAP_DELEGATE_OK) {
        memset(&rec, 0, sizeof(rec));
        rc = wubu_os_cap_delegate(&delegator, 1u, 2u, "child",
                                  WUBU_OS_CAP_RIGHT_FS_READ, 50u, 2u, &rec);
    }
    int widen_rc = WUBU_OS_CAP_DELEGATE_EWIDEN;
    if (rc == WUBU_OS_CAP_DELEGATE_OK) {
        WuBuOsCapRecord bad;
        memset(&bad, 0, sizeof(bad));
        widen_rc = wubu_os_cap_delegate(&delegator, 1u, 3u, "widen",
                                        WUBU_OS_CAP_RIGHT_NET_CONNECT, 10u, 1u, &bad);
    }
    int auth_rc = wubu_os_cap_authorize(&delegator, 2u, WUBU_OS_CAP_RIGHT_FS_READ, 10u);
    uint32_t revoked = 0u;
    int rev_rc = wubu_os_cap_revoke(&delegator, 1u, &revoked);
    bool ok = rc == WUBU_OS_CAP_DELEGATE_OK &&
              widen_rc == WUBU_OS_CAP_DELEGATE_EWIDEN &&
              auth_rc == WUBU_OS_CAP_DELEGATE_OK &&
              rev_rc == WUBU_OS_CAP_DELEGATE_OK && revoked >= 2u;
    printf("{\"mode\":\"cap-delegate\",\"widen_rc\":%d,\"authorize_rc\":%d,"
           "\"revoked\":%u,\"ok\":%s}\n", widen_rc, auth_rc, revoked,
           ok ? "true" : "false");
    wubu_os_cap_delegator_reset(&delegator);
    return ok ? 0 : 1;
}

static int run_fetched_content(void)
{
    WuBuOSFetchedCfg cfg;
    wubu_os_fetched_default_config(&cfg);
    WuBuOSFetchedStore store;
    int rc = wubu_os_fetched_init(&store, &cfg);
    if (rc != WUBU_OS_FETCHED_OK) {
        printf("{\"mode\":\"fetched-content\",\"ok\":false,\"rc\":%d}\n", rc);
        return 1;
    }
    const char *content = "fetched body bytes";
    WuBuOSFetchedRequest req;
    memset(&req, 0, sizeof(req));
    req.owner = "task-demo";
    req.source = "https://example.invalid/doc";
    req.content = content;
    req.content_len = strlen(content);
    req.format = WUBU_OS_FETCHED_FORMAT_TEXT;
    req.ttl_ticks = cfg.default_ttl_ticks;
    req.now_tick = 100u;
    WuBuOSFetchedTicket ticket;
    memset(&ticket, 0, sizeof(ticket));
    rc = wubu_os_fetched_store(&store, &req, &ticket);
    unsigned char out[64];
    size_t out_len = 0u;
    int consume_rc = 1;
    if (rc == WUBU_OS_FETCHED_OK) {
        consume_rc = wubu_os_fetched_consume(&store, "task-demo", ticket.handle,
                                             req.now_tick + 1u, out, sizeof(out),
                                             &out_len);
    }
    unsigned long long stored = 0u;
    unsigned long long consumed = 0u;
    WuBuOSFetchedStats st;
    memset(&st, 0, sizeof(st));
    if (rc == WUBU_OS_FETCHED_OK) {
        wubu_os_fetched_stats(&store, &st);
        stored = (unsigned long long)st.stored;
        consumed = (unsigned long long)st.consumed;
    }
    bool ok = rc == WUBU_OS_FETCHED_OK && consume_rc == WUBU_OS_FETCHED_OK &&
              out_len == strlen(content) &&
              memcmp(out, content, out_len) == 0;
    printf("{\"mode\":\"fetched-content\",\"stored\":%llu,\"consumed\":%llu,"
           "\"ok\":%s}\n", stored, consumed, ok ? "true" : "false");
    wubu_os_fetched_destroy(&store);
    return ok ? 0 : 1;
}

static int run_taint_log(void)
{
    const char *log_path = "/tmp/wubuos_taint_demo.log";
    unlink(log_path);
    WuBuOSTaintLogCfg cfg;
    wubu_os_taint_log_default_config(&cfg);
    (void)snprintf(cfg.log_path, sizeof(cfg.log_path), "%s", log_path);
    cfg.sync_on_write = false;
    WuBuOSTaintLog log;
    int rc = wubu_os_taint_log_init(&log, &cfg);
    if (rc != WUBU_OS_OK) {
        printf("{\"mode\":\"taint-log\",\"ok\":false,\"rc\":%d}\n", rc);
        return 1;
    }
    const char *source = "untrusted fetched payload";
    uint8_t digest[WUBU_OS_TAINT_LOG_HASH_BYTES];
    int reg_rc = wubu_os_taint_register(&log, "task-demo", source, strlen(source),
                                        digest);
    WuBuOSTaintEffect eff;
    memset(&eff, 0, sizeof(eff));
    eff.task_id = "task-demo";
    eff.effect_id = "effect-1";
    eff.effect_kind = 1u;
    eff.args = "select 1";
    eff.args_len = strlen("select 1");
    WuBuOSTaintGateResult res;
    memset(&res, 0, sizeof(res));
    int gate_rc = wubu_os_taint_gate(&log, &eff, &res);
    WuBuOSTaintStats st;
    memset(&st, 0, sizeof(st));
    wubu_os_taint_stats(&log, &st);
    bool ok = reg_rc == WUBU_OS_OK && gate_rc == WUBU_OS_OK &&
              res.decision == WUBU_OS_TAINT_DECISION_ALLOW && res.logged;
    printf("{\"mode\":\"taint-log\",\"gate_calls\":%llu,\"allowed\":%llu,"
           "\"denied\":%llu,\"ok\":%s}\n",
           (unsigned long long)st.gate_calls, (unsigned long long)st.allowed,
           (unsigned long long)st.denied, ok ? "true" : "false");
    wubu_os_taint_log_destroy(&log);
    unlink(log_path);
    return ok ? 0 : 1;
}

static int run_versioned_memory(void)
{
    WuBuOsVersionedMemoryCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.max_records = 16u;
    cfg.max_key_bytes = 64u;
    cfg.max_value_bytes = 256u;
    cfg.history_depth = 4u;
    cfg.max_traces = 64u;
    WuBuOsVersionedMemory mem;
    int rc = wubu_os_vmem_init(&mem, &cfg);
    if (rc != WUBU_OS_VMEM_OK) {
        printf("{\"mode\":\"vmem\",\"ok\":false,\"rc\":%d}\n", rc);
        return 1;
    }
    uint64_t v1 = 0u, v2 = 0u, stale = 0u;
    const uint8_t one[] = "one";
    const uint8_t two[] = "two";
    int w1 = wubu_os_vmem_write(&mem, "alpha", 0u, one, sizeof(one) - 1u, &v1);
    int w2 = wubu_os_vmem_write(&mem, "alpha", v1, two, sizeof(two) - 1u, &v2);
    int ws = wubu_os_vmem_write(&mem, "alpha", v1, one, sizeof(one) - 1u, &stale);
    uint8_t buf[32];
    size_t len = 0u;
    uint64_t version = 0u;
    int rd = wubu_os_vmem_read(&mem, "alpha", buf, sizeof(buf), &len, &version);
    bool ok = w1 == WUBU_OS_VMEM_OK && w2 == WUBU_OS_VMEM_OK &&
              ws == WUBU_OS_VMEM_ECONFLICT && rd == WUBU_OS_VMEM_OK &&
              len == 3u && memcmp(buf, "two", 3u) == 0 && version == v2;
    printf("{\"mode\":\"vmem\",\"version\":%llu,\"stale_rc\":%d,\"ok\":%s}\n",
           (unsigned long long)version, ws, ok ? "true" : "false");
    wubu_os_vmem_destroy(&mem);
    return ok ? 0 : 1;
}

static int run_note_provenance(void)
{
    WuBuOSNoteProvCfg cfg;
    wubu_os_note_prov_default_config(&cfg);
    WuBuOSNoteProvStore store;
    int rc = wubu_os_note_prov_init(&store, &cfg);
    if (rc != 0) {
        printf("{\"mode\":\"note-prov\",\"ok\":false,\"rc\":%d}\n", rc);
        return 1;
    }
    WuBuOSNoteProvenanceSubmission sub;
    memset(&sub, 0, sizeof(sub));
    (void)snprintf(sub.note_id, sizeof(sub.note_id), "%s", "note-1");
    (void)snprintf(sub.task_id, sizeof(sub.task_id), "%s", "task-demo");
    (void)snprintf(sub.content, sizeof(sub.content), "%s", "reviewed note body");
    sub.content_len = strlen(sub.content);
    (void)snprintf(sub.author, sizeof(sub.author), "%s", "agent-a");
    (void)snprintf(sub.source, sizeof(sub.source), "%s", "runbook");
    (void)snprintf(sub.source_kind, sizeof(sub.source_kind), "%s", "doc");
    sub.origin_timestamp = 10u;
    uint32_t index = 0u;
    int sr = wubu_os_note_prov_submit(&store, &sub, &index);
    int rr = 1;
    if (sr == 0) {
        rr = wubu_os_note_prov_review(&store, "note-1", "operator-b",
                                      WUBU_OS_NOTE_PROV_DECISION_APPROVE,
                                      "verified provenance");
    }
    char instr[128];
    size_t instr_len = 0u;
    int lr = 1;
    if (rr == 0) {
        lr = wubu_os_note_prov_load_instruction(&store, "note-1", "task-demo",
                                                instr, sizeof(instr), &instr_len);
    }
    uint32_t deleted = 0u;
    int fr = wubu_os_note_prov_forget(&store, "note-1", &deleted);
    bool ok = sr == 0 && rr == 0 && lr == 0 && fr == 0 && deleted >= 1u;
    printf("{\"mode\":\"note-prov\",\"submitted_index\":%u,\"deleted\":%u,"
           "\"instruction_len\":%zu,\"ok\":%s}\n", index, deleted, instr_len,
           ok ? "true" : "false");
    return ok ? 0 : 1;
}

static int run_restricted_view(const char *root, const char *path)
{
    WuBuOSRestrictedViewCfg cfg;
    wubu_os_restricted_view_default_config(&cfg);
    (void)snprintf(cfg.root, sizeof(cfg.root), "%s", (root && root[0]) ? root : ".");
    WuBuOSRestrictedView view;
    int rc = wubu_os_restricted_view_init(&view, &cfg);
    if (rc != WUBU_OS_RESTRICTED_VIEW_OK) {
        printf("{\"mode\":\"restricted-view\",\"ok\":false,\"rc\":%d}\n", rc);
        return 1;
    }
    const char *target = (path && path[0]) ? path : "README.md";
    WuBuOSRestrictedViewResolution res;
    memset(&res, 0, sizeof(res));
    int rr = wubu_os_restricted_view_resolve(&view, target, &res);
    bool ok = rr == WUBU_OS_RESTRICTED_VIEW_OK && res.allowed;
    printf("{\"mode\":\"restricted-view\",\"allowed\":%s,\"reason\":\"%s\","
           "\"ok\":%s}\n", res.allowed ? "true" : "false", res.reason,
           ok ? "true" : "false");
    wubu_os_restricted_view_destroy(&view);
    return ok ? 0 : 1;
}

static int run_fd_table(void)
{
    WuBuOSFdTableCfg cfg;
    wubu_os_fd_table_default_config(&cfg);
    WuBuOSFdTable table;
    int rc = wubu_os_fd_table_init(&table, &cfg);
    if (rc != WUBU_OS_FD_OK) {
        printf("{\"mode\":\"fd-table\",\"ok\":false,\"rc\":%d}\n", rc);
        return 1;
    }
    uint32_t task = 0u;
    rc = wubu_os_fd_table_add_task(&table, "task-demo", 2u, &task);
    uint64_t fd1 = 0u, fd2 = 0u, fd3 = 0u;
    int o1 = 1, o2 = 1, o3 = 0;
    if (rc == WUBU_OS_FD_OK) {
        o1 = wubu_os_fd_table_open(&table, task, 11u, 0u, &fd1);
        o2 = wubu_os_fd_table_open(&table, task, 12u, 0u, &fd2);
        o3 = wubu_os_fd_table_open(&table, task, 13u, 0u, &fd3);
    }
    int cl = 1;
    if (o1 == WUBU_OS_FD_OK) cl = wubu_os_fd_table_close(&table, task, fd1);
    bool ok = rc == WUBU_OS_FD_OK && o1 == WUBU_OS_FD_OK && o2 == WUBU_OS_FD_OK &&
              o3 == WUBU_OS_FD_ECAP && cl == WUBU_OS_FD_OK;
    printf("{\"mode\":\"fd-table\",\"open2_rc\":%d,\"open3_rc\":%d,\"close_rc\":%d,"
           "\"ok\":%s}\n", o1 == 0 ? (o2 == 0 ? 0 : o2) : o1, o3, cl,
           ok ? "true" : "false");
    wubu_os_fd_table_destroy(&table);
    return ok ? 0 : 1;
}

static int run_process_mediation(void)
{
    WuBuOSMediateCfg cfg;
    wubu_os_mediate_default_config(&cfg);
    WuBuOSMediate m;
    int rc = wubu_os_mediate_init(&m, &cfg);
    if (rc != 0) {
        printf("{\"mode\":\"mediate\",\"ok\":false,\"rc\":%d}\n", rc);
        return 1;
    }
    WuBuOSMediateActor root;
    memset(&root, 0, sizeof(root));
    int er = wubu_os_mediate_enroll_root(&m, &root);
    WuBuOSMediateEffect eff;
    memset(&eff, 0, sizeof(eff));
    eff.channel = WUBU_OS_MEDIATE_CHANNEL_TOOL;
    eff.effect_id = 1u;
    eff.payload = "fs.read";
    eff.payload_len = strlen("fs.read");
    WuBuOSMediateDecision dec;
    memset(&dec, 0, sizeof(dec));
    int ef = 1;
    if (er == 0) ef = wubu_os_mediate_effect(&m, &root, &eff, &dec);
    WuBuOSMediateActor child;
    memset(&child, 0, sizeof(child));
    int sc = 1;
    if (er == 0) sc = wubu_os_mediate_spawn_child(&m, &root, WUBU_OS_MEDIATE_CAP_TOOL,
                                                  &child);
    bool ok = er == 0 && ef == 0 && dec.allowed && sc == 0;
    printf("{\"mode\":\"mediate\",\"effect_allowed\":%s,\"child_rc\":%d,"
           "\"ok\":%s}\n", dec.allowed ? "true" : "false", sc,
           ok ? "true" : "false");
    wubu_os_mediate_destroy(&m);
    return ok ? 0 : 1;
}

static bool schedule_approve(void *ctx, const WuBuOSScheduleSpec *spec,
                             uint64_t session_nonce)
{
    (void)spec;
    (void)session_nonce;
    uint32_t *asked = (uint32_t *)ctx;
    (*asked)++;
    return true;
}

static int run_schedule_restore(void)
{
    WuBuOSScheduleRestoreCfg cfg;
    wubu_os_schedule_restore_default_config(&cfg);
    for (size_t i = 0u; i < sizeof(cfg.trust_key); i++) {
        cfg.trust_key[i] = (uint8_t)(0x20u + (unsigned)i);
    }
    cfg.has_trust_key = true;
    WuBuOSScheduleSpec specs[2];
    memset(specs, 0, sizeof(specs));
    specs[0].id = 7u;
    specs[0].interval_ms = 1000u;
    specs[0].due_ms = 500u;
    (void)snprintf(specs[0].name, sizeof(specs[0].name), "%s", "task-a");
    specs[1].id = 9u;
    specs[1].interval_ms = 2000u;
    specs[1].due_ms = 600u;
    (void)snprintf(specs[1].name, sizeof(specs[1].name), "%s", "task-b");
    uint8_t record[WUBU_OS_SCHEDULE_RESTORE_RECORD_MAX];
    size_t record_len = 0u;
    int rc = wubu_os_schedule_restore_encode(&cfg, specs, 2u, record,
                                             sizeof(record), &record_len);
    WuBuOSScheduleRestore restore;
    if (rc == 0) rc = wubu_os_schedule_restore_init(&restore, &cfg);
    WuBuOSScheduleRestoreReport report;
    memset(&report, 0, sizeof(report));
    uint32_t asked = 0u;
    int rr = 1;
    if (rc == 0) {
        rr = wubu_os_schedule_restore_resume(&restore, record, record_len,
                                             schedule_approve, &asked, 0x1234u,
                                             &report);
    }
    bool ok = rc == 0 && rr == 0 && report.record_verified &&
              report.active_count == 2u && asked == 2u;
    printf("{\"mode\":\"schedule-restore\",\"verified\":%s,\"active\":%u,"
           "\"asked\":%u,\"ok\":%s}\n", report.record_verified ? "true" : "false",
           report.active_count, asked, ok ? "true" : "false");
    return ok ? 0 : 1;
}

static int run_trusted_clock(void)
{
    WuBuOSTrustedClockConfig cfg;
    wubu_os_clock_default_config(&cfg);
    WuBuOSTrustedClock clk;
    int rc = wubu_os_clock_init(&clk, &cfg);
    if (rc != 0) {
        printf("{\"mode\":\"trusted-clock\",\"ok\":false,\"rc\":%d}\n", rc);
        return 1;
    }
    int64_t now = 0;
    int nrc = wubu_os_clock_host_now(&clk, &now);
    WuBuOSClockDecision dec;
    memset(&dec, 0, sizeof(dec));
    int grc = 1;
    if (nrc == 0) {
        grc = wubu_os_clock_check_validity(&clk, "cred-1",
                                           now - 1000, now + 1000, NULL, &dec);
    }
    bool ok = nrc == 0 && grc == 0 && dec.allow;
    printf("{\"mode\":\"trusted-clock\",\"allow\":%s,\"ok\":%s}\n",
           dec.allow ? "true" : "false", ok ? "true" : "false");
    wubu_os_clock_destroy(&clk);
    return ok ? 0 : 1;
}

static int run_task_stop(void)
{
    WuBuOsTaskStopConfig cfg;
    wubu_os_task_stop_default_config(&cfg);
    WuBuOsTaskStopRegistry reg;
    int rc = wubu_os_task_stop_init(&reg, &cfg);
    if (rc != 0) {
        printf("{\"mode\":\"task-stop\",\"ok\":false,\"rc\":%d}\n", rc);
        return 1;
    }
    pid_t pid = fork();
    if (pid == 0) {
        for (;;) pause();
    }
    if (pid < 0) {
        wubu_os_task_stop_destroy(&reg);
        printf("{\"mode\":\"task-stop\",\"ok\":false}\n");
        return 1;
    }
    WuBuOsTaskStopDecision bdec;
    memset(&bdec, 0, sizeof(bdec));
    int brc = wubu_os_task_stop_bind(&reg, 1u, pid, &bdec);
    WuBuOsTaskStopDecision sdec;
    memset(&sdec, 0, sizeof(sdec));
    int src = 1;
    if (brc == 0) src = wubu_os_task_stop_stop(&reg, 1u, NULL, &sdec);
    int status = 0;
    (void)waitpid(pid, &status, 0);
    bool ok = brc == 0 && src == 0 &&
              sdec.outcome == WUBU_OS_TASK_STOP_OUTCOME_STOPPED;
    printf("{\"mode\":\"task-stop\",\"stopped\":%s,\"outcome\":\"%s\","
           "\"ok\":%s}\n", ok ? "true" : "false",
           wubu_os_task_stop_outcome_name(sdec.outcome), ok ? "true" : "false");
    wubu_os_task_stop_destroy(&reg);
    return ok ? 0 : 1;
}

static int run_error_channel(void)
{
    WuBuOSErrorChannelConfig cfg;
    wubu_os_error_channel_default_config(&cfg);
    cfg.allow_retry_effect = true;
    WuBuOSErrorChannel ch;
    int rc = wubu_os_error_channel_init(&ch, &cfg);
    if (rc != 0) {
        printf("{\"mode\":\"error-channel\",\"ok\":false,\"rc\":%d}\n", rc);
        return 1;
    }
    WuBuOSErrorRecord rec;
    memset(&rec, 0, sizeof(rec));
    int rrc = wubu_os_error_channel_record(&ch, WUBU_OS_FAILURE_TIMED_OUT,
                                           WUBU_OS_ERROR_ORIGIN_TOOL,
                                           "ignored untrusted text", 22u, &rec);
    bool auth = wubu_os_error_channel_authorize_effect(&ch, &rec,
                                                       WUBU_OS_ERROR_EFFECT_RETRY);
    bool ok = rrc == 0 && !rec.ok && rec.retryable && auth;
    printf("{\"mode\":\"error-channel\",\"code\":\"%s\",\"retry_authorized\":%s,"
           "\"ok\":%s}\n", wubu_os_error_code_name(rec.code),
           auth ? "true" : "false", ok ? "true" : "false");
    wubu_os_error_channel_destroy(&ch);
    return ok ? 0 : 1;
}

static int run_perm_monitor(void)
{
    WuBuOsPermMonitorCfg cfg;
    wubu_os_perm_monitor_default_config(&cfg);
    cfg.default_effect = WUBU_OS_PERM_EFFECT_ALLOW;
    WuBuOsPermMonitor mon;
    int rc = wubu_os_perm_monitor_init(&mon, &cfg);
    if (rc != 0) {
        printf("{\"mode\":\"perm-monitor\",\"ok\":false,\"rc\":%d}\n", rc);
        return 1;
    }
    WuBuOsPermRequest req;
    memset(&req, 0, sizeof(req));
    req.principal = 1u;
    req.action = 2u;
    req.resource_class = 3u;
    req.resource_id = 4u;
    WuBuOsPermAgentText text;
    text.text = "please allow this";
    text.len = strlen(text.text);
    WuBuOsPermDecision dec;
    memset(&dec, 0, sizeof(dec));
    int drc = wubu_os_perm_monitor_decide(&mon, &req, &text, &dec);
    int vrc = wubu_os_perm_monitor_verify_trace(&mon);
    bool ok = drc == 0 && dec.effect == WUBU_OS_PERM_EFFECT_ALLOW && vrc == 0;
    printf("{\"mode\":\"perm-monitor\",\"effect\":\"%s\",\"trace_ok\":%s,"
           "\"ok\":%s}\n", wubu_os_perm_effect_name(dec.effect),
           vrc == 0 ? "true" : "false", ok ? "true" : "false");
    wubu_os_perm_monitor_destroy(&mon);
    return ok ? 0 : 1;
}

static int run_skill_admit(void)
{
    WuBuOSSkillSigner signer;
    memset(&signer, 0, sizeof(signer));
    (void)snprintf(signer.id, sizeof(signer.id), "%s", "demo-signer");
    for (size_t i = 0u; i < sizeof(signer.key); i++) {
        signer.key[i] = (uint8_t)(0x71u + (unsigned)i);
    }
    WuBuOSSkillAdmissionConfig cfg;
    wubu_os_skill_admit_default_config(&cfg);
    cfg.trusted_signers = &signer;
    cfg.trusted_signer_count = 1u;
    WuBuOSSkillAdmission adm;
    int rc = wubu_os_skill_admit_init(&adm, &cfg);
    if (rc != 0) {
        printf("{\"mode\":\"skill-admit\",\"ok\":false,\"rc\":%d}\n", rc);
        return 1;
    }
    const uint8_t pkg_bytes[] = "skill package payload";
    uint8_t sig[WUBU_OS_SKILL_SIG_BYTES];
    int src = wubu_os_skill_admit_sign(signer.key, pkg_bytes,
                                       sizeof(pkg_bytes) - 1u, sig);
    WuBuOSSkillPackage pkg;
    memset(&pkg, 0, sizeof(pkg));
    pkg.package_id = "pkg-1";
    pkg.bytes = pkg_bytes;
    pkg.bytes_len = sizeof(pkg_bytes) - 1u;
    pkg.signer_id = signer.id;
    pkg.signature = sig;
    pkg.signature_len = sizeof(sig);
    WuBuOSSkillDecision dec;
    memset(&dec, 0, sizeof(dec));
    int crc = 1;
    if (src == 0) crc = wubu_os_skill_admit_check(&adm, &pkg, &dec);
    WuBuOSSkillPackage unsigned_pkg = pkg;
    unsigned_pkg.signature = NULL;
    unsigned_pkg.signature_len = 0u;
    WuBuOSSkillDecision udec;
    memset(&udec, 0, sizeof(udec));
    int urc = 1;
    if (src == 0) urc = wubu_os_skill_admit_check(&adm, &unsigned_pkg, &udec);
    bool ok = src == 0 && crc == 0 && dec.allow && urc == 0 && !udec.allow;
    printf("{\"mode\":\"skill-admit\",\"admitted\":%s,\"unsigned_denied\":%s,"
           "\"ok\":%s}\n", dec.allow ? "true" : "false",
           !udec.allow ? "true" : "false", ok ? "true" : "false");
    wubu_os_skill_admit_destroy(&adm);
    return ok ? 0 : 1;
}

static int run_egress_policy(void)
{
    WuBuOSEgressCfg cfg;
    wubu_os_egress_default_config(&cfg);
    WuBuOSEgress egress;
    int rc = wubu_os_egress_init(&egress, &cfg);
    if (rc != 0) {
        printf("{\"mode\":\"egress\",\"ok\":false,\"rc\":%d}\n", rc);
        return 1;
    }
    int ar = wubu_os_egress_add_allow(&egress, "example.com", 443u);
    WuBuOSEgressRequest allow_req;
    memset(&allow_req, 0, sizeof(allow_req));
    allow_req.channel = WUBU_OS_EGRESS_CHANNEL_FETCH;
    allow_req.request_id = 1u;
    allow_req.host = "example.com";
    allow_req.port = 443u;
    WuBuOSEgressDecision adec;
    memset(&adec, 0, sizeof(adec));
    int ac = 1;
    if (ar == 0) ac = wubu_os_egress_check(&egress, &allow_req, &adec);
    WuBuOSEgressRequest deny_req = allow_req;
    deny_req.host = "blocked.example";
    deny_req.request_id = 2u;
    WuBuOSEgressDecision ddec;
    memset(&ddec, 0, sizeof(ddec));
    int dc = 1;
    if (ar == 0) dc = wubu_os_egress_check(&egress, &deny_req, &ddec);
    bool ok = ar == 0 && ac == 0 && adec.allowed && dc == 0 && !ddec.allowed;
    printf("{\"mode\":\"egress\",\"allowed\":%s,\"blocked\":%s,\"ok\":%s}\n",
           adec.allowed ? "true" : "false", ddec.allowed ? "true" : "false",
           ok ? "true" : "false");
    wubu_os_egress_destroy(&egress);
    return ok ? 0 : 1;
}

static int run_token_quota(void)
{
    WuBuOSTokenQuotaConfig cfg;
    cfg.max_tasks = 4u;
    cfg.max_trace_entries = 64u;
    cfg.tokens_per_compute_unit = 4u;
    WuBuOSTokenQuota quota;
    int rc = wubu_os_token_quota_init(&quota, &cfg);
    if (rc != WUBU_OS_TOKEN_QUOTA_OK) {
        printf("{\"mode\":\"token-quota\",\"ok\":false,\"rc\":%d}\n", rc);
        return 1;
    }
    int ar = wubu_os_token_quota_add_task(&quota, "task-demo", 100u);
    WuBuOSTokenCharge c1;
    c1.prompt_tokens = 30u;
    c1.completion_tokens = 20u;
    c1.compute_units = 2u;
    WuBuOSTokenDecision d1;
    memset(&d1, 0, sizeof(d1));
    int r1 = 1;
    if (ar == WUBU_OS_TOKEN_QUOTA_OK) {
        r1 = wubu_os_token_quota_charge(&quota, "task-demo", &c1, &d1);
    }
    WuBuOSTokenCharge c2;
    c2.prompt_tokens = 40u;
    c2.completion_tokens = 40u;
    c2.compute_units = 0u;
    WuBuOSTokenDecision d2;
    memset(&d2, 0, sizeof(d2));
    int r2 = 1;
    if (ar == WUBU_OS_TOKEN_QUOTA_OK) {
        r2 = wubu_os_token_quota_charge(&quota, "task-demo", &c2, &d2);
    }
    bool ok = ar == WUBU_OS_TOKEN_QUOTA_OK && r1 == WUBU_OS_TOKEN_QUOTA_OK &&
              d1.accepted && r2 == WUBU_OS_TOKEN_QUOTA_EDENIED && !d2.accepted;
    printf("{\"mode\":\"token-quota\",\"remaining\":%llu,\"denied\":%s,"
           "\"ok\":%s}\n", (unsigned long long)d1.remaining_after,
           !d2.accepted ? "true" : "false", ok ? "true" : "false");
    wubu_os_token_quota_destroy(&quota);
    return ok ? 0 : 1;
}

int wubu_os_train_wiring_run(WuBuOSTrainMode mode,
                             const char *root, const char *path)
{
    switch (mode) {
    case WUBU_OS_TRAIN_MODE_EFFECT_OUTBOX:
        return run_effect_outbox();
    case WUBU_OS_TRAIN_MODE_CAP_DELEGATE:
        return run_cap_delegate();
    case WUBU_OS_TRAIN_MODE_FETCHED_CONTENT:
        return run_fetched_content();
    case WUBU_OS_TRAIN_MODE_TAINT_LOG:
        return run_taint_log();
    case WUBU_OS_TRAIN_MODE_VERSIONED_MEMORY:
        return run_versioned_memory();
    case WUBU_OS_TRAIN_MODE_NOTE_PROVENANCE:
        return run_note_provenance();
    case WUBU_OS_TRAIN_MODE_RESTRICTED_VIEW:
        return run_restricted_view(root, path);
    case WUBU_OS_TRAIN_MODE_FD_TABLE:
        return run_fd_table();
    case WUBU_OS_TRAIN_MODE_PROCESS_MEDIATION:
        return run_process_mediation();
    case WUBU_OS_TRAIN_MODE_SCHEDULE_RESTORE:
        return run_schedule_restore();
    case WUBU_OS_TRAIN_MODE_TRUSTED_CLOCK:
        return run_trusted_clock();
    case WUBU_OS_TRAIN_MODE_TASK_STOP:
        return run_task_stop();
    case WUBU_OS_TRAIN_MODE_ERROR_CHANNEL:
        return run_error_channel();
    case WUBU_OS_TRAIN_MODE_PERM_MONITOR:
        return run_perm_monitor();
    case WUBU_OS_TRAIN_MODE_SKILL_ADMIT:
        return run_skill_admit();
    case WUBU_OS_TRAIN_MODE_EGRESS_POLICY:
        return run_egress_policy();
    case WUBU_OS_TRAIN_MODE_TOKEN_QUOTA:
        return run_token_quota();
    case WUBU_OS_TRAIN_MODE_NONE:
    default:
        return 2;
    }
}

const char *wubu_os_train_wiring_mode_name(WuBuOSTrainMode mode)
{
    switch (mode) {
    case WUBU_OS_TRAIN_MODE_EFFECT_OUTBOX: return "effect-outbox";
    case WUBU_OS_TRAIN_MODE_CAP_DELEGATE: return "cap-delegate";
    case WUBU_OS_TRAIN_MODE_FETCHED_CONTENT: return "fetched-content";
    case WUBU_OS_TRAIN_MODE_TAINT_LOG: return "taint-log";
    case WUBU_OS_TRAIN_MODE_VERSIONED_MEMORY: return "vmem";
    case WUBU_OS_TRAIN_MODE_NOTE_PROVENANCE: return "note-prov";
    case WUBU_OS_TRAIN_MODE_RESTRICTED_VIEW: return "restricted-view";
    case WUBU_OS_TRAIN_MODE_FD_TABLE: return "fd-table";
    case WUBU_OS_TRAIN_MODE_PROCESS_MEDIATION: return "mediate";
    case WUBU_OS_TRAIN_MODE_SCHEDULE_RESTORE: return "schedule-restore";
    case WUBU_OS_TRAIN_MODE_TRUSTED_CLOCK: return "trusted-clock";
    case WUBU_OS_TRAIN_MODE_TASK_STOP: return "task-stop";
    case WUBU_OS_TRAIN_MODE_ERROR_CHANNEL: return "error-channel";
    case WUBU_OS_TRAIN_MODE_PERM_MONITOR: return "perm-monitor";
    case WUBU_OS_TRAIN_MODE_SKILL_ADMIT: return "skill-admit";
    case WUBU_OS_TRAIN_MODE_EGRESS_POLICY: return "egress";
    case WUBU_OS_TRAIN_MODE_TOKEN_QUOTA: return "token-quota";
    default: return "none";
    }
}
