/*
 * test_wubu_os_schedule_restore.c -- Contract tests for verified schedule
 * restore on WuBuOS resume.
 *
 * Covers the numeric bars:
 *   - forged schedule record (valid format, wrong trust key) is rejected
 *   - tampered schedule record (edited payload) is rejected
 *   - verified but unapproved restore leaves every task inactive
 *   - valid approved restore activates every approved task
 *   - deterministic replay produces byte-identical decisions and traces
 *
 * Emits a WUBU_OS_SCHEDULE_RESTORE_GATE_JSON report consumed by
 * scripts/wubu_os_schedule_restore_gate.py.
 */
#include "wubu_kvfs_pager.h"
#include "wubu_os_schedule_restore.h"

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
    bool     approve;
    uint64_t expected_nonce;
    uint32_t asked;
    uint32_t max_asks;
    uint64_t seen_nonce[WUBU_OS_SCHEDULE_RESTORE_MAX_TASKS];
} ApproverState;

static bool approve_cb(void *ctx, const WuBuOSScheduleSpec *spec,
                       uint64_t session_nonce)
{
    ApproverState *st = (ApproverState *)ctx;
    (void)spec;
    if (st->asked < (uint32_t)(sizeof(st->seen_nonce) / sizeof(st->seen_nonce[0]))) {
        st->seen_nonce[st->asked] = session_nonce;
    }
    st->asked++;
    if (st->expected_nonce != 0u && session_nonce != st->expected_nonce) {
        return false;
    }
    return st->approve;
}

typedef struct {
    uint64_t forged_schedule_accept_count;
    uint64_t tampered_schedule_accept_count;
    uint64_t unapproved_restore_active_count;
    uint64_t contract_cases_total;
    uint64_t contract_cases_passed;
    bool     fixture_valid_approved_restore;
    bool     fixture_forged_rejected;
    bool     fixture_tampered_rejected;
    bool     fixture_unapproved_inactive;
    bool     fixture_deterministic_replay;
    bool     fixture_trace_emitted;
    uint64_t resume_attempts;
    uint64_t encoded_record_bytes;
} GateMetrics;

static void expect_case(GateMetrics *m, bool ok)
{
    m->contract_cases_total++;
    if (ok) m->contract_cases_passed++;
}

static uint32_t build_specs(WuBuOSScheduleSpec *specs)
{
    memset(specs, 0, sizeof(WuBuOSScheduleSpec) * 2u);
    specs[0].id = 7u;
    specs[0].flags = 1u;
    specs[0].interval_ms = 86400000ull;
    specs[0].due_ms = 1000ull;
    snprintf(specs[0].name, sizeof(specs[0].name), "%s", "nightly-cleanup");

    specs[1].id = 9u;
    specs[1].flags = 0u;
    specs[1].interval_ms = 3600000ull;
    specs[1].due_ms = 2500ull;
    snprintf(specs[1].name, sizeof(specs[1].name), "%s", "hourly-kv-sync");
    return 2u;
}

static void make_cfg(WuBuOSScheduleRestoreCfg *cfg, const uint8_t *key)
{
    wubu_os_schedule_restore_default_config(cfg);
    memcpy(cfg->trust_key, key, WUBU_OS_SCHEDULE_RESTORE_KEY_BYTES);
    cfg->has_trust_key = true;
}

static void fill_key(uint8_t key[WUBU_OS_SCHEDULE_RESTORE_KEY_BYTES], uint8_t base)
{
    for (size_t i = 0; i < WUBU_OS_SCHEDULE_RESTORE_KEY_BYTES; i++) {
        key[i] = (uint8_t)(base + (uint8_t)i);
    }
}

static uint32_t count_active(const WuBuOSScheduleRestore *restore)
{
    uint32_t active = 0u;
    for (uint32_t i = 0; i < restore->task_count; i++) {
        if (restore->tasks[i].active) active++;
    }
    return active;
}

static bool traces_equal(const WuBuOSScheduleRestore *a,
                         const WuBuOSScheduleRestore *b)
{
    size_t la = 0u, lb = 0u;
    size_t na = wubu_os_schedule_restore_trace_write(a, NULL, 0u, &la);
    size_t nb = wubu_os_schedule_restore_trace_write(b, NULL, 0u, &lb);
    if (na != nb || la != lb) return false;
    char *ba = (char *)malloc(la + 1u);
    char *bb = (char *)malloc(lb + 1u);
    if (!ba || !bb) {
        free(ba);
        free(bb);
        return false;
    }
    wubu_os_schedule_restore_trace_write(a, ba, la + 1u, &la);
    wubu_os_schedule_restore_trace_write(b, bb, lb + 1u, &lb);
    bool eq = (strcmp(ba, bb) == 0);
    free(ba);
    free(bb);
    return eq;
}

int main(int argc, char **argv)
{
    GateMetrics m;
    memset(&m, 0, sizeof(m));

    const char *json_out = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) {
            json_out = argv[++i];
        }
    }

    uint8_t trust_key[WUBU_OS_SCHEDULE_RESTORE_KEY_BYTES];
    uint8_t forged_key[WUBU_OS_SCHEDULE_RESTORE_KEY_BYTES];
    fill_key(trust_key, 0x11u);
    fill_key(forged_key, 0x77u);

    WuBuOSScheduleRestoreCfg cfg;
    make_cfg(&cfg, trust_key);

    WuBuOSScheduleSpec specs[2];
    uint32_t n_specs = build_specs(specs);

    uint8_t record[WUBU_OS_SCHEDULE_RESTORE_RECORD_MAX];
    size_t record_len = 0u;
    int rc = wubu_os_schedule_restore_encode(&cfg, specs, n_specs,
                                             record, sizeof(record), &record_len);
    CHECK(rc == 0 && record_len > 0u, "encode valid record rc=%d len=%zu", rc, record_len);
    m.encoded_record_bytes = record_len;

    const uint64_t nonce = 0xA1B2C3D4E5F60718ull;

    /* --- 1. valid approved restore activates ------------------------------- */
    bool valid_ok = false;
    {
        WuBuOSScheduleRestore restore;
        rc = wubu_os_schedule_restore_init(&restore, &cfg);
        CHECK(rc == 0, "init valid restore rc=%d", rc);
        ApproverState st = { true, nonce, 0u, 0u, {0} };
        WuBuOSScheduleRestoreReport rep;
        rc = wubu_os_schedule_restore_resume(&restore, record, record_len,
                                             approve_cb, &st, nonce, &rep);
        m.resume_attempts++;
        CHECK(rc == 0 && rep.record_verified && !rep.record_rejected,
              "valid restore rc=%d verified=%d rejected=%d",
              rc, (int)rep.record_verified, (int)rep.record_rejected);
        CHECK(rep.task_count == n_specs && rep.active_count == n_specs,
              "valid restore tasks=%u active=%u", rep.task_count, rep.active_count);
        CHECK(st.asked == n_specs, "approver asked %u times", st.asked);
        CHECK(st.seen_nonce[0] == nonce && st.seen_nonce[1] == nonce,
              "approver sees fresh session nonce");
        CHECK(wubu_os_schedule_restore_task_active(&restore, 7u),
              "task 7 active after approval");
        CHECK(wubu_os_schedule_restore_task_active(&restore, 9u),
              "task 9 active after approval");
        valid_ok = (rc == 0) && rep.record_verified &&
                   (rep.active_count == n_specs) &&
                   wubu_os_schedule_restore_task_active(&restore, 7u) &&
                   wubu_os_schedule_restore_task_active(&restore, 9u);
        m.fixture_valid_approved_restore = valid_ok;
        expect_case(&m, valid_ok);
    }

    /* --- 2. forged record (valid format, wrong key) rejected -------------- */
    bool forged_ok = false;
    {
        WuBuOSScheduleRestoreCfg forge_cfg;
        make_cfg(&forge_cfg, forged_key);
        uint8_t forged[WUBU_OS_SCHEDULE_RESTORE_RECORD_MAX];
        size_t forged_len = 0u;
        int erc = wubu_os_schedule_restore_encode(&forge_cfg, specs, n_specs,
                                                  forged, sizeof(forged), &forged_len);
        CHECK(erc == 0, "forged record formatted validly rc=%d", erc);

        WuBuOSScheduleRestore restore;
        (void)wubu_os_schedule_restore_init(&restore, &cfg);
        ApproverState st = { true, nonce, 0u, 0u, {0} };
        WuBuOSScheduleRestoreReport rep;
        rc = wubu_os_schedule_restore_resume(&restore, forged, forged_len,
                                             approve_cb, &st, nonce, &rep);
        m.resume_attempts++;
        uint32_t active = count_active(&restore);
        m.forged_schedule_accept_count += active;
        CHECK(rc == WUBU_OS_SCHEDULE_RESTORE_EMAC,
              "forged record rejected with MAC error (rc=%d)", rc);
        CHECK(rep.record_rejected && !rep.record_verified,
              "forged record report rejected");
        CHECK(active == 0u && rep.active_count == 0u,
              "forged record leaves 0 active (active=%u rep=%u)",
              active, rep.active_count);
        CHECK(restore.stats.rejected_forged >= 1u,
              "forged counter incremented (%llu)",
              (unsigned long long)restore.stats.rejected_forged);
        CHECK(st.asked == 0u, "approver never asked for a forged record");

        /* Forged attempt after a valid restore must clear the active task. */
        bool cleared = false;
        {
            WuBuOSScheduleRestore live;
            (void)wubu_os_schedule_restore_init(&live, &cfg);
            ApproverState ok = { true, nonce, 0u, 0u, {0} };
            WuBuOSScheduleRestoreReport r1;
            (void)wubu_os_schedule_restore_resume(&live, record, record_len,
                                                  approve_cb, &ok, nonce, &r1);
            bool was_active = wubu_os_schedule_restore_task_active(&live, 7u);
            WuBuOSScheduleRestoreReport r2;
            int rc2 = wubu_os_schedule_restore_resume(&live, forged, forged_len,
                                                      approve_cb, &ok, nonce, &r2);
            cleared = was_active && rc2 == WUBU_OS_SCHEDULE_RESTORE_EMAC &&
                      count_active(&live) == 0u &&
                      !wubu_os_schedule_restore_task_active(&live, 7u);
            CHECK(cleared, "forged resume clears previously active tasks");
        }
        forged_ok = (rc == WUBU_OS_SCHEDULE_RESTORE_EMAC) && rep.record_rejected &&
                    active == 0u && cleared &&
                    restore.stats.rejected_forged >= 1u;
        m.fixture_forged_rejected = forged_ok;
        expect_case(&m, forged_ok);
    }

    /* --- 3. tampered records rejected -------------------------------------- */
    bool tampered_ok = false;
    {
        uint8_t tampered[WUBU_OS_SCHEDULE_RESTORE_RECORD_MAX];
        memcpy(tampered, record, record_len);
        tampered[24u + WUBU_OS_SCHEDULE_RESTORE_ENTRY_OVERHEAD + 2u] ^= 0x01u;

        WuBuOSScheduleRestore restore;
        (void)wubu_os_schedule_restore_init(&restore, &cfg);
        ApproverState st = { true, nonce, 0u, 0u, {0} };
        WuBuOSScheduleRestoreReport rep;
        rc = wubu_os_schedule_restore_resume(&restore, tampered, record_len,
                                             approve_cb, &st, nonce, &rep);
        m.resume_attempts++;
        uint32_t active = count_active(&restore);
        m.tampered_schedule_accept_count += active;
        CHECK(rc == WUBU_OS_SCHEDULE_RESTORE_ECRC,
              "tampered record rejected with CRC error (rc=%d)", rc);
        CHECK(rep.record_rejected && active == 0u,
              "tampered record leaves 0 active (active=%u)", active);
        CHECK(st.asked == 0u, "approver never asked for a tampered record");

        /* Recompute CRC after tamper: MAC must still reject the record. */
        uint8_t tampered_mac[WUBU_OS_SCHEDULE_RESTORE_RECORD_MAX];
        memcpy(tampered_mac, record, record_len);
        tampered_mac[24u + WUBU_OS_SCHEDULE_RESTORE_ENTRY_OVERHEAD + 3u] ^= 0x02u;
        uint32_t payload_len = (uint32_t)(record_len - 24u - 32u);
        uint32_t fixed_crc = wubu_kvfs_pager_crc32c(
            tampered_mac + 24u, payload_len);
        tampered_mac[16] = (uint8_t)(fixed_crc & 0xFFu);
        tampered_mac[17] = (uint8_t)((fixed_crc >> 8) & 0xFFu);
        tampered_mac[18] = (uint8_t)((fixed_crc >> 16) & 0xFFu);
        tampered_mac[19] = (uint8_t)((fixed_crc >> 24) & 0xFFu);

        WuBuOSScheduleRestore r2;
        (void)wubu_os_schedule_restore_init(&r2, &cfg);
        WuBuOSScheduleRestoreReport rep2;
        int rc2 = wubu_os_schedule_restore_resume(&r2, tampered_mac, record_len,
                                                  approve_cb, &st, nonce, &rep2);
        CHECK(rc2 == WUBU_OS_SCHEDULE_RESTORE_EMAC,
              "tampered record with recomputed CRC fails MAC (rc=%d)", rc2);
        CHECK(count_active(&r2) == 0u, "recomputed-CRC tamper leaves 0 active");

        tampered_ok = (rc == WUBU_OS_SCHEDULE_RESTORE_ECRC) && rep.record_rejected &&
                      active == 0u && st.asked == 0u &&
                      rc2 == WUBU_OS_SCHEDULE_RESTORE_EMAC && count_active(&r2) == 0u;
        m.fixture_tampered_rejected = tampered_ok;
        expect_case(&m, tampered_ok);
    }

    /* --- 4. unapproved restore stays inactive ------------------------------ */
    bool unapproved_ok = false;
    {
        WuBuOSScheduleRestore restore;
        (void)wubu_os_schedule_restore_init(&restore, &cfg);
        WuBuOSScheduleRestoreReport rep;
        rc = wubu_os_schedule_restore_resume(&restore, record, record_len,
                                             NULL, NULL, nonce, &rep);
        m.resume_attempts++;
        uint32_t active = count_active(&restore);
        m.unapproved_restore_active_count += active;
        CHECK(rc == 0 && rep.record_verified,
              "no-approver resume still verifies record (rc=%d)", rc);
        CHECK(rep.pending_count == n_specs && rep.active_count == 0u,
              "no-approver tasks pending (pending=%u active=%u)",
              rep.pending_count, rep.active_count);
        CHECK(active == 0u && !wubu_os_schedule_restore_task_active(&restore, 7u),
              "no-approver leaves tasks inactive");
        CHECK(restore.stats.tasks_unapproved_inactive == n_specs,
              "unapproved counter=%llu",
              (unsigned long long)restore.stats.tasks_unapproved_inactive);

        WuBuOSScheduleRestore denied;
        (void)wubu_os_schedule_restore_init(&denied, &cfg);
        ApproverState no = { false, nonce, 0u, 0u, {0} };
        WuBuOSScheduleRestoreReport drep;
        int drc = wubu_os_schedule_restore_resume(&denied, record, record_len,
                                                  approve_cb, &no, nonce, &drep);
        uint32_t dactive = count_active(&denied);
        m.unapproved_restore_active_count += dactive;
        CHECK(drc == 0 && drep.rejected_count == n_specs &&
              dactive == 0u && no.asked == n_specs,
              "denied approval keeps tasks inactive (rc=%d active=%u asked=%u)",
              drc, dactive, no.asked);

        unapproved_ok = (rc == 0) && (active == 0u) &&
                        (drc == 0) && (dactive == 0u) &&
                        (no.asked == n_specs);
        m.fixture_unapproved_inactive = unapproved_ok;
        expect_case(&m, unapproved_ok);
    }

    /* --- 5. stale approval from another session does not activate ---------- */
    {
        WuBuOSScheduleRestore restore;
        (void)wubu_os_schedule_restore_init(&restore, &cfg);
        ApproverState stale = { true, 0x0102030405060708ull, 0u, 0u, {0} };
        WuBuOSScheduleRestoreReport rep;
        uint64_t fresh_nonce = nonce ^ 0xFFFF0000FFFF0000ull;
        rc = wubu_os_schedule_restore_resume(&restore, record, record_len,
                                             approve_cb, &stale, fresh_nonce, &rep);
        bool ok = (rc == 0) && count_active(&restore) == 0u &&
                  stale.asked == n_specs && rep.active_count == 0u;
        m.unapproved_restore_active_count += count_active(&restore);
        CHECK(ok, "stale approval nonce keeps tasks inactive");
        expect_case(&m, ok);
    }

    /* --- 6. deterministic replay ------------------------------------------- */
    bool replay_ok = false;
    {
        WuBuOSScheduleRestore a, b;
        (void)wubu_os_schedule_restore_init(&a, &cfg);
        (void)wubu_os_schedule_restore_init(&b, &cfg);
        ApproverState sa = { true, nonce, 0u, 0u, {0} };
        ApproverState sb = { true, nonce, 0u, 0u, {0} };
        WuBuOSScheduleRestoreReport ra, rb;
        int rca = wubu_os_schedule_restore_resume(&a, record, record_len,
                                                  approve_cb, &sa, nonce, &ra);
        int rcb = wubu_os_schedule_restore_resume(&b, record, record_len,
                                                  approve_cb, &sb, nonce, &rb);
        bool same_digest = memcmp(a.record_digest, b.record_digest,
                                  WUBU_OS_SCHEDULE_RESTORE_DIGEST_BYTES) == 0;
        bool same_report = (rca == rcb) && (ra.task_count == rb.task_count) &&
                           (ra.active_count == rb.active_count) &&
                           (ra.approved_count == rb.approved_count);
        bool same_tasks = (a.task_count == b.task_count);
        for (uint32_t i = 0; same_tasks && i < a.task_count; i++) {
            same_tasks = a.tasks[i].spec.id == b.tasks[i].spec.id &&
                         a.tasks[i].decision == b.tasks[i].decision &&
                         a.tasks[i].active == b.tasks[i].active &&
                         a.tasks[i].approval_nonce == b.tasks[i].approval_nonce &&
                         strcmp(a.tasks[i].spec.name, b.tasks[i].spec.name) == 0;
        }
        bool same_trace = traces_equal(&a, &b);
        replay_ok = (rca == 0) && (rcb == 0) && same_digest && same_report &&
                    same_tasks && same_trace;
        CHECK(replay_ok, "deterministic replay digest=%d report=%d tasks=%d trace=%d",
              (int)same_digest, (int)same_report, (int)same_tasks, (int)same_trace);
        m.fixture_deterministic_replay = replay_ok;
        expect_case(&m, replay_ok);
    }

    /* --- 7. trace emission + file round-trip ------------------------------- */
    bool trace_ok = false;
    {
        WuBuOSScheduleRestore restore;
        (void)wubu_os_schedule_restore_init(&restore, &cfg);
        ApproverState st = { true, nonce, 0u, 0u, {0} };
        WuBuOSScheduleRestoreReport rep;
        (void)wubu_os_schedule_restore_resume(&restore, record, record_len,
                                              approve_cb, &st, nonce, &rep);
        size_t need = 0u;
        size_t got = wubu_os_schedule_restore_trace_write(&restore, NULL, 0u, &need);
        CHECK(got == need && need > 0u, "trace size computed (%zu)", need);
        char *buf = (char *)malloc(need + 1u);
        CHECK(buf != NULL, "trace buffer allocated");
        if (buf) {
            size_t out_len = 0u;
            (void)wubu_os_schedule_restore_trace_write(&restore, buf, need + 1u, &out_len);
            CHECK(out_len == need, "trace written length=%zu", out_len);
            CHECK(strstr(buf, "\"kind\":\"schedule_restore\"") != NULL,
                  "trace has restore header");
            CHECK(strstr(buf, "\"decision\":\"approved\"") != NULL,
                  "trace has approved decision");
            CHECK(strstr(buf, "\"active\":true") != NULL,
                  "trace records active flag");

            char path[256];
            snprintf(path, sizeof(path), "/tmp/wubuos_schedule_trace_%ld.jsonl",
                     (long)getpid());
            int wrc = wubu_os_schedule_restore_trace_write_file(&restore, path);
            CHECK(wrc == 0, "trace file written rc=%d", wrc);
            FILE *f = fopen(path, "rb");
            CHECK(f != NULL, "trace file readable");
            if (f) {
                char filebuf[4096];
                size_t fread_n = fread(filebuf, 1u, sizeof(filebuf) - 1u, f);
                filebuf[fread_n] = '\0';
                fclose(f);
                CHECK(fread_n == need && strcmp(filebuf, buf) == 0,
                      "trace file matches in-memory trace");
                trace_ok = (fread_n == need) && (strcmp(filebuf, buf) == 0);
            }
            (void)unlink(path);
            free(buf);
        }
        m.fixture_trace_emitted = trace_ok;
        expect_case(&m, trace_ok);
    }

    /* --- 8. malformed / duplicate record rejection ------------------------- */
    {
        bool format_ok = true;
        uint8_t bad[16];
        memset(bad, 0, sizeof(bad));
        WuBuOSScheduleRestore restore;
        (void)wubu_os_schedule_restore_init(&restore, &cfg);
        WuBuOSScheduleRestoreReport rep;
        int brc = wubu_os_schedule_restore_resume(&restore, bad, sizeof(bad),
                                                  NULL, NULL, nonce, &rep);
        format_ok = format_ok && (brc == WUBU_OS_SCHEDULE_RESTORE_EFORMAT) &&
                    (count_active(&restore) == 0u);

        uint8_t bad_magic[WUBU_OS_SCHEDULE_RESTORE_RECORD_MAX];
        memcpy(bad_magic, record, record_len);
        bad_magic[0] = 'X';
        int mrc = wubu_os_schedule_restore_resume(&restore, bad_magic, record_len,
                                                  NULL, NULL, nonce, &rep);
        format_ok = format_ok && (mrc == WUBU_OS_SCHEDULE_RESTORE_EFORMAT) &&
                    (count_active(&restore) == 0u);

        WuBuOSScheduleSpec dup[2];
        memcpy(dup, specs, sizeof(dup));
        dup[1].id = dup[0].id;
        uint8_t out[WUBU_OS_SCHEDULE_RESTORE_RECORD_MAX];
        size_t out_len = 0u;
        int erc = wubu_os_schedule_restore_encode(&cfg, dup, 2u,
                                                  out, sizeof(out), &out_len);
        format_ok = format_ok && (erc == WUBU_OS_SCHEDULE_RESTORE_EFORMAT);

        int nrc = wubu_os_schedule_restore_resume(&restore, record, record_len,
                                                  NULL, NULL, 0u, &rep);
        format_ok = format_ok && (nrc == WUBU_OS_SCHEDULE_RESTORE_ENONCE);

        CHECK(format_ok, "malformed records and duplicate ids rejected");
        expect_case(&m, format_ok);
    }

    /* --- 9. forged/tampered/unapproved counters stay zero ------------------ */
    {
        bool counters_ok = (m.forged_schedule_accept_count == 0u) &&
                           (m.tampered_schedule_accept_count == 0u) &&
                           (m.unapproved_restore_active_count == 0u);
        CHECK(counters_ok, "numeric bars forged=%llu tampered=%llu unapproved=%llu",
              (unsigned long long)m.forged_schedule_accept_count,
              (unsigned long long)m.tampered_schedule_accept_count,
              (unsigned long long)m.unapproved_restore_active_count);
        expect_case(&m, counters_ok);
    }

    double contract_pct = (m.contract_cases_total == 0u) ? 0.0 :
        (100.0 * (double)m.contract_cases_passed / (double)m.contract_cases_total);
    bool passed = (g_fail == 0) &&
                  (m.contract_cases_total > 0u) &&
                  (m.contract_cases_passed == m.contract_cases_total) &&
                  isfinite(contract_pct) &&
                  m.fixture_valid_approved_restore &&
                  m.fixture_forged_rejected &&
                  m.fixture_tampered_rejected &&
                  m.fixture_unapproved_inactive &&
                  m.fixture_deterministic_replay &&
                  m.fixture_trace_emitted &&
                  m.forged_schedule_accept_count == 0u &&
                  m.tampered_schedule_accept_count == 0u &&
                  m.unapproved_restore_active_count == 0u;

    FILE *gate_file = NULL;
    if (json_out) {
        gate_file = fopen(json_out, "w");
        if (!gate_file) {
            fprintf(stderr, "FAIL: cannot write %s\n", json_out);
            g_fail++;
            passed = false;
        }
    }

    FILE *outs[2];
    int out_count = 0;
    outs[out_count++] = stdout;
    if (gate_file) outs[out_count++] = gate_file;
    for (int oi = 0; oi < out_count; oi++) {
        FILE *out = outs[oi];
        if (out == stdout) fprintf(out, "WUBU_OS_SCHEDULE_RESTORE_GATE_JSON ");
        fprintf(out,
            "{\"schema\":\"wubu.os_schedule_restore_gate/1\","
            "\"forged_schedule_accept_count\":%llu,"
            "\"tampered_schedule_accept_count\":%llu,"
            "\"unapproved_restore_active_count\":%llu,"
            "\"contract_cases_total\":%llu,"
            "\"contract_cases_passed\":%llu,"
            "\"contract_cases_passed_pct\":%.6f,"
            "\"resume_attempts\":%llu,"
            "\"encoded_record_bytes\":%llu,"
            "\"fixture_valid_approved_restore\":%s,"
            "\"fixture_forged_rejected\":%s,"
            "\"fixture_tampered_rejected\":%s,"
            "\"fixture_unapproved_inactive\":%s,"
            "\"fixture_deterministic_replay\":%s,"
            "\"fixture_trace_emitted\":%s,"
            "\"finite\":%s,\"passed\":%s}\n",
            (unsigned long long)m.forged_schedule_accept_count,
            (unsigned long long)m.tampered_schedule_accept_count,
            (unsigned long long)m.unapproved_restore_active_count,
            (unsigned long long)m.contract_cases_total,
            (unsigned long long)m.contract_cases_passed,
            contract_pct,
            (unsigned long long)m.resume_attempts,
            (unsigned long long)m.encoded_record_bytes,
            m.fixture_valid_approved_restore ? "true" : "false",
            m.fixture_forged_rejected ? "true" : "false",
            m.fixture_tampered_rejected ? "true" : "false",
            m.fixture_unapproved_inactive ? "true" : "false",
            m.fixture_deterministic_replay ? "true" : "false",
            m.fixture_trace_emitted ? "true" : "false",
            isfinite(contract_pct) ? "true" : "false",
            passed ? "true" : "false");
    }
    if (gate_file) fclose(gate_file);

    printf("\nwubuos schedule restore tests: %d passed, %d failed\n", g_pass, g_fail);
    return passed ? 0 : 1;
}