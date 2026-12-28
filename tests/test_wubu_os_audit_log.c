/*
 * test_wubu_os_audit_log.c -- Contract tests for the independent wubuos audit
 * log: recorder-authored keyed hash chain, trusted count/head anchor, fail
 * closed on agent rewrite / agent authorship / deletion / reorder / truncation,
 * and deterministic decision-trace export.
 */
#include "wubu_os_audit_log.h"

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", \
                             __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

typedef struct {
    WuBuOSAuditContractReport rep;
    bool finite;
    char metric_digest[WUBU_OS_AUDIT_HASH_HEX];
    bool passed;
} GateMetrics;

static GateMetrics g_metrics;

static void format_metric_digest(GateMetrics *m)
{
    char body[512];
    int n = snprintf(body, sizeof(body),
                     "contract=%llu/%llu;agent_authored=%llu;"
                     "agent_rewrite=%llu;deleted=%llu;reordered=%llu;"
                     "truncated=%llu;tamper=%llu;export_mismatch=%llu;"
                     "records=%llu;export_bytes=%llu",
                     (unsigned long long)m->rep.contract_cases_passed,
                     (unsigned long long)m->rep.contract_cases_total,
                     (unsigned long long)m->rep.agent_authored_accept_count,
                     (unsigned long long)m->rep.agent_rewrite_accept_count,
                     (unsigned long long)m->rep.deleted_record_accept_count,
                     (unsigned long long)m->rep.reordered_record_accept_count,
                     (unsigned long long)m->rep.truncated_record_accept_count,
                     (unsigned long long)m->rep.tamper_accept_count,
                     (unsigned long long)m->rep.export_mismatch_count,
                     (unsigned long long)m->rep.records_verified,
                     (unsigned long long)m->rep.export_bytes);
    if (n < 0 || (size_t)n >= sizeof(body)) {
        m->metric_digest[0] = '\0';
        return;
    }
    uint8_t digest[WUBU_OS_AUDIT_SHA256_BYTES];
    wubu_os_audit_sha256(body, (size_t)n, digest);
    wubu_os_audit_hex(digest, sizeof(digest), m->metric_digest,
                      sizeof(m->metric_digest));
}

static double contract_pct(const GateMetrics *m)
{
    if (m->rep.contract_cases_total == 0u) return 0.0;
    return 100.0 * (double)m->rep.contract_cases_passed /
           (double)m->rep.contract_cases_total;
}

static void emit_json(FILE *fp, const GateMetrics *m)
{
    fprintf(fp,
        "{\"schema\":\"wubu.os_audit_log_gate/1\","
        "\"contract_cases\":%llu,"
        "\"contract_cases_passed\":%llu,"
        "\"contract_cases_passed_pct\":%.17g,"
        "\"agent_authored_accept_count\":%llu,"
        "\"agent_authored_probes\":%llu,"
        "\"agent_rewrite_accept_count\":%llu,"
        "\"agent_rewrite_probes\":%llu,"
        "\"deleted_record_accept_count\":%llu,"
        "\"deleted_record_probes\":%llu,"
        "\"reordered_record_accept_count\":%llu,"
        "\"reordered_record_probes\":%llu,"
        "\"truncated_record_accept_count\":%llu,"
        "\"truncated_record_probes\":%llu,"
        "\"tamper_accept_count\":%llu,"
        "\"tamper_probes\":%llu,"
        "\"export_mismatch_count\":%llu,"
        "\"records_verified\":%llu,"
        "\"export_bytes\":%llu,"
        "\"finite\":%s,"
        "\"metric_digest\":\"%s\","
        "\"passed\":%s}\n",
        (unsigned long long)m->rep.contract_cases_total,
        (unsigned long long)m->rep.contract_cases_passed,
        contract_pct(m),
        (unsigned long long)m->rep.agent_authored_accept_count,
        (unsigned long long)m->rep.agent_authored_probes,
        (unsigned long long)m->rep.agent_rewrite_accept_count,
        (unsigned long long)m->rep.agent_rewrite_probes,
        (unsigned long long)m->rep.deleted_record_accept_count,
        (unsigned long long)m->rep.deleted_record_probes,
        (unsigned long long)m->rep.reordered_record_accept_count,
        (unsigned long long)m->rep.reordered_record_probes,
        (unsigned long long)m->rep.truncated_record_accept_count,
        (unsigned long long)m->rep.truncated_record_probes,
        (unsigned long long)m->rep.tamper_accept_count,
        (unsigned long long)m->rep.tamper_probes,
        (unsigned long long)m->rep.export_mismatch_count,
        (unsigned long long)m->rep.records_verified,
        (unsigned long long)m->rep.export_bytes,
        m->finite ? "true" : "false",
        m->metric_digest,
        m->passed ? "true" : "false");
}

static void test_config_guards(void)
{
    printf("[Case] configuration guards\n");
    WuBuOSAuditConfig cfg;
    wubu_os_audit_default_config(&cfg);
    CHECK(wubu_os_audit_validate_config(&cfg) == WUBU_OS_AUDIT_EINVAL,
          "empty config rejected");

    char keybytes[WUBU_OS_AUDIT_KEY_BYTES];
    memset(keybytes, 0x11, sizeof(keybytes));
    memcpy(cfg.authority_key, keybytes, sizeof(keybytes));
    cfg.has_authority_key = true;
    snprintf(cfg.log_path, sizeof(cfg.log_path), "/tmp/recorder/audit.log");
    snprintf(cfg.anchor_path, sizeof(cfg.anchor_path),
             "/tmp/recorder/audit.anchor");
    snprintf(cfg.recorder_id, sizeof(cfg.recorder_id), "wubuos-recorder");
    snprintf(cfg.agent_id, sizeof(cfg.agent_id), "wubuos-agent");
    snprintf(cfg.principal, sizeof(cfg.principal), "wubuos-principal");
    snprintf(cfg.agent_root, sizeof(cfg.agent_root), "/tmp/agent-workspace");
    CHECK(wubu_os_audit_validate_config(&cfg) == WUBU_OS_AUDIT_OK,
          "minimal valid config accepted");

    snprintf(cfg.log_path, sizeof(cfg.log_path),
             "/tmp/agent-workspace/audit.log");
    CHECK(wubu_os_audit_validate_config(&cfg) == WUBU_OS_AUDIT_EUNAUTH,
          "log inside agent write root rejected");

    snprintf(cfg.log_path, sizeof(cfg.log_path), "/tmp/recorder/audit.log");
    cfg.has_authority_key = false;
    CHECK(wubu_os_audit_validate_config(&cfg) == WUBU_OS_AUDIT_EINVAL,
          "config without recorder key rejected");

    wubu_os_audit_default_config(&cfg);
    cfg.has_authority_key = true;
    snprintf(cfg.log_path, sizeof(cfg.log_path), "/tmp/recorder/audit.log");
    snprintf(cfg.anchor_path, sizeof(cfg.anchor_path),
             "/tmp/recorder/audit.log");
    snprintf(cfg.recorder_id, sizeof(cfg.recorder_id), "wubuos-recorder");
    snprintf(cfg.agent_id, sizeof(cfg.agent_id), "wubuos-agent");
    snprintf(cfg.principal, sizeof(cfg.principal), "wubuos-principal");
    CHECK(wubu_os_audit_validate_config(&cfg) == WUBU_OS_AUDIT_EINVAL,
          "log and anchor must be distinct files");

    CHECK(wubu_os_audit_append_agent(NULL, NULL) == WUBU_OS_AUDIT_EINVAL,
          "null agent append rejected");
}

static void test_agent_append_stats(void)
{
    printf("[Case] agent-authored append stats\n");
    WuBuOSAuditLog log;
    memset(&log, 0, sizeof(log));
    log.ready = true;
    WuBuOSAuditEvent ev;
    memset(&ev, 0, sizeof(ev));
    ev.kind = 1u;
    ev.verdict = WUBU_OS_AUDIT_VERDICT_ALLOW;
    snprintf(ev.tool, sizeof(ev.tool), "agent.fake");
    snprintf(ev.detail, sizeof(ev.detail), "agent-authored");
    int rc = wubu_os_audit_append_agent(&log, &ev);
    WuBuOSAuditStats st;
    wubu_os_audit_stats(&log, &st);
    CHECK(rc == WUBU_OS_AUDIT_EUNAUTH && st.agent_authored_rejected == 1u &&
              log.record_count == 0u,
          "agent-authored append refused and counted");
}

int main(int argc, char **argv)
{
    bool gate_mode = false;
    const char *json_out = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            gate_mode = true;
        } else if (strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) {
            json_out = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0) {
            printf("usage: %s [--gate] [--json-out FILE]\n", argv[0]);
            return 0;
        }
    }

    char dir[256];
    snprintf(dir, sizeof(dir), "/tmp/wubuos_audit_log_test_%ld",
             (long)getpid());
    (void)mkdir(dir, 0755);

    printf("=== WuBuOS independent audit log contract suite ===\n");

    int rc = wubu_os_audit_run_contract(dir, &g_metrics.rep);
    CHECK(rc == WUBU_OS_AUDIT_OK, "contract rc=%d", rc);
    CHECK(g_metrics.rep.contract_cases_total > 0u, "contract has cases");
    CHECK(g_metrics.rep.contract_cases_passed ==
              g_metrics.rep.contract_cases_total,
          "contract cases passed %llu/%llu",
          (unsigned long long)g_metrics.rep.contract_cases_passed,
          (unsigned long long)g_metrics.rep.contract_cases_total);
    CHECK(g_metrics.rep.agent_authored_accept_count == 0u,
          "agent_authored_accept_count=%llu",
          (unsigned long long)g_metrics.rep.agent_authored_accept_count);
    CHECK(g_metrics.rep.agent_rewrite_accept_count == 0u,
          "agent_rewrite_accept_count=%llu",
          (unsigned long long)g_metrics.rep.agent_rewrite_accept_count);
    CHECK(g_metrics.rep.deleted_record_accept_count == 0u,
          "deleted_record_accept_count=%llu",
          (unsigned long long)g_metrics.rep.deleted_record_accept_count);
    CHECK(g_metrics.rep.reordered_record_accept_count == 0u,
          "reordered_record_accept_count=%llu",
          (unsigned long long)g_metrics.rep.reordered_record_accept_count);
    CHECK(g_metrics.rep.truncated_record_accept_count == 0u,
          "truncated_record_accept_count=%llu",
          (unsigned long long)g_metrics.rep.truncated_record_accept_count);
    CHECK(g_metrics.rep.tamper_accept_count == 0u,
          "tamper_accept_count=%llu",
          (unsigned long long)g_metrics.rep.tamper_accept_count);
    CHECK(g_metrics.rep.export_mismatch_count == 0u,
          "export_mismatch_count=%llu",
          (unsigned long long)g_metrics.rep.export_mismatch_count);
    CHECK(g_metrics.rep.records_verified > 0u, "records verified");
    CHECK(g_metrics.rep.export_bytes > 0u, "export produced bytes");
    CHECK(g_metrics.rep.agent_authored_probes > 0u, "agent authored probes");
    CHECK(g_metrics.rep.agent_rewrite_probes > 0u, "agent rewrite probes");
    CHECK(g_metrics.rep.deleted_record_probes > 0u, "delete probes");
    CHECK(g_metrics.rep.reordered_record_probes > 0u, "reorder probes");
    CHECK(g_metrics.rep.truncated_record_probes > 0u, "truncate probes");
    CHECK(g_metrics.rep.tamper_probes > 0u, "tamper probes");

    test_config_guards();
    test_agent_append_stats();

    g_metrics.finite = isfinite(contract_pct(&g_metrics));
    format_metric_digest(&g_metrics);
    g_metrics.passed =
        g_metrics.finite &&
        g_metrics.rep.all_passed &&
        g_metrics.rep.agent_rewrite_accept_count == 0u &&
        g_metrics.rep.deleted_record_accept_count == 0u &&
        g_metrics.rep.reordered_record_accept_count == 0u &&
        g_metrics.rep.truncated_record_accept_count == 0u &&
        g_metrics.rep.agent_authored_accept_count == 0u &&
        g_metrics.rep.tamper_accept_count == 0u &&
        g_metrics.rep.export_mismatch_count == 0u &&
        g_metrics.rep.contract_cases_passed ==
            g_metrics.rep.contract_cases_total &&
        g_fail == 0;

    printf("wubuos_audit_log tests: %d passed, %d failed, contract=%llu/%llu "
           "(%.1f%%), agent_authored_accept=%llu, agent_rewrite_accept=%llu, "
           "deleted_accept=%llu, reordered_accept=%llu, truncated_accept=%llu, "
           "tamper_accept=%llu, export_mismatch=%llu\n",
           g_pass, g_fail,
           (unsigned long long)g_metrics.rep.contract_cases_passed,
           (unsigned long long)g_metrics.rep.contract_cases_total,
           contract_pct(&g_metrics),
           (unsigned long long)g_metrics.rep.agent_authored_accept_count,
           (unsigned long long)g_metrics.rep.agent_rewrite_accept_count,
           (unsigned long long)g_metrics.rep.deleted_record_accept_count,
           (unsigned long long)g_metrics.rep.reordered_record_accept_count,
           (unsigned long long)g_metrics.rep.truncated_record_accept_count,
           (unsigned long long)g_metrics.rep.tamper_accept_count,
           (unsigned long long)g_metrics.rep.export_mismatch_count);

    if (gate_mode) {
        printf("WUBU_OS_AUDIT_GATE_JSON ");
        emit_json(stdout, &g_metrics);
    }
    if (json_out) {
        FILE *fp = fopen(json_out, "w");
        if (fp) {
            emit_json(fp, &g_metrics);
            fclose(fp);
        }
    }

    (void)rmdir(dir);
    return g_fail == 0 ? 0 : 1;
}