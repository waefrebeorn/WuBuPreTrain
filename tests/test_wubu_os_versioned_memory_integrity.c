/*
 * test_wubu_os_versioned_memory_integrity.c -- Integrity regression for the
 * versioned agent memory store.
 *
 * The confirmed weakness this binary pins is a fail-open rollback: the store
 * computed a SHA-256 digest over a popped history snapshot, counted a
 * mismatch, and then committed the corrupt bytes under a fresh version while
 * returning success.  A snapshot whose bytes no longer match its stored digest
 * must never become the live value.
 *
 * Each scenario is deterministic and the numeric bars are printed as
 * WUBU_OS_VMEM_INTEGRITY_JSON:
 *
 *   corrupt_rollback_accepts == 0   (corrupt snapshots never commit)
 *   corrupt_state_mutations  == 0   (live bytes/version are untouched)
 *   corrupt_rollback_rejects == corrupt_snapshots_injected == 3
 *   corrupt_traces           == corrupt_rollback_rejects
 *   recovered_rollbacks      == 1   (a dropped corrupt snapshot does not
 *                                    wedge the healthy history below it)
 *   checks_failed            == 0
 */
#include "wubu_os_versioned_memory.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;
static int g_checks_failed = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; g_checks_failed++; \
           fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

typedef struct {
    uint64_t corrupt_snapshots_injected;
    uint64_t corrupt_rollback_accepts;
    uint64_t corrupt_rollback_rejects;
    uint64_t corrupt_state_mutations;
    uint64_t corrupt_traces;
    uint64_t recovered_rollbacks;
} IntegrityMetrics;

static int write_str(WuBuOsVersionedMemory *m, const char *key,
                     uint64_t expected, const char *value, uint64_t *out_version)
{
    return wubu_os_vmem_write(m, key, expected, (const uint8_t *)value,
                              strlen(value), out_version);
}

static bool read_exact(WuBuOsVersionedMemory *m, const char *key,
                       char *buf, size_t cap, size_t *out_len,
                       uint64_t *out_version)
{
    size_t len = 0u;
    uint64_t version = 0u;
    int rc = wubu_os_vmem_read(m, key, (uint8_t *)buf, cap, &len, &version);
    if (rc != WUBU_OS_VMEM_OK) return false;
    if (len + 1u > cap) return false;
    buf[len] = '\0';
    if (out_len) *out_len = len;
    if (out_version) *out_version = version;
    return true;
}

static WuBuOsVmemSnapshot *newest_snapshot(WuBuOsVmemRecord *r)
{
    if (!r || !r->history || r->history_cap == 0u || r->history_len == 0u)
        return NULL;
    uint32_t idx = (r->history_head + r->history_len - 1u) % r->history_cap;
    return &r->history[idx];
}

static void make_cfg(WuBuOsVersionedMemoryCfg *cfg)
{
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_records = 4u;
    cfg->max_key_bytes = 32u;
    cfg->max_value_bytes = 64u;
    cfg->history_depth = 4u;
    cfg->max_traces = 64u;
}

static bool scenario_corrupt_digest_rejected(IntegrityMetrics *mx)
{
    int fail0 = g_fail;
    WuBuOsVersionedMemoryCfg cfg;
    make_cfg(&cfg);
    WuBuOsVersionedMemory m;
    CHECK(wubu_os_vmem_init(&m, &cfg) == WUBU_OS_VMEM_OK, "init");

    uint64_t v0 = 0u, v1 = 0u, v2 = 0u;
    CHECK(write_str(&m, "k", 0u, "v0", &v0) == WUBU_OS_VMEM_OK, "write v0");
    CHECK(write_str(&m, "k", v0, "v1", &v1) == WUBU_OS_VMEM_OK, "write v1");
    CHECK(write_str(&m, "k", v1, "v2", &v2) == WUBU_OS_VMEM_OK, "write v2");

    WuBuOsVmemSnapshot *snap = newest_snapshot(&m.records[0]);
    CHECK(snap != NULL, "newest snapshot exists");
    if (snap) {
        snap->digest[0] ^= 0x01u;
        mx->corrupt_snapshots_injected++;
    }

    uint64_t out_version = 0xDEADBEEFu;
    int rc = wubu_os_vmem_rollback(&m, "k", v2, &out_version);
    if (rc == WUBU_OS_VMEM_OK) mx->corrupt_rollback_accepts++;
    if (rc == WUBU_OS_VMEM_ECORRUPT) mx->corrupt_rollback_rejects++;
    CHECK(rc == WUBU_OS_VMEM_ECORRUPT,
          "corrupt snapshot rollback returns ECORRUPT (rc=%d)", rc);
    CHECK(out_version == 0xDEADBEEFu,
          "corrupt rollback does not report a new version");

    char buf[64];
    size_t len = 0u;
    uint64_t seen = 0u;
    CHECK(read_exact(&m, "k", buf, sizeof(buf), &len, &seen),
          "read after corrupt rollback");
    if (strcmp(buf, "v2") != 0 || seen != v2) mx->corrupt_state_mutations++;
    CHECK(strcmp(buf, "v2") == 0, "live bytes untouched (got=%s)", buf);
    CHECK(seen == v2, "live version untouched (got=%" PRIu64 ")", seen);

    WuBuOsVmemStats s;
    wubu_os_vmem_stats(&m, &s);
    CHECK(s.rollback_mismatch_count == 1u, "mismatch counted (got=%" PRIu64 ")",
          s.rollback_mismatch_count);
    CHECK(s.rollback_reject_count == 1u, "reject counted (got=%" PRIu64 ")",
          s.rollback_reject_count);
    CHECK(s.rollback_accept_count == 0u, "no rollback accepted");
    CHECK(s.commits == 3u, "no commit minted by rejected rollback");

    uint32_t corrupt_traces = 0u;
    uint32_t traces = wubu_os_vmem_trace_count(&m);
    for (uint32_t i = 0; i < traces; i++) {
        WuBuOsVmemTrace t;
        if (wubu_os_vmem_trace_at(&m, i, &t) == WUBU_OS_VMEM_OK &&
            t.op == WUBU_OS_VMEM_OP_ROLLBACK &&
            t.decision == WUBU_OS_VMEM_DECISION_REJECT &&
            t.reason == WUBU_OS_VMEM_REASON_CORRUPT) {
            corrupt_traces++;
        }
    }
    mx->corrupt_traces += corrupt_traces;
    CHECK(corrupt_traces == 1u, "corrupt rejection traced (got=%u)", corrupt_traces);

    wubu_os_vmem_destroy(&m);
    return g_fail == fail0;
}

static bool scenario_corrupt_null_payload_rejected(IntegrityMetrics *mx)
{
    int fail0 = g_fail;
    WuBuOsVersionedMemoryCfg cfg;
    make_cfg(&cfg);
    WuBuOsVersionedMemory m;
    CHECK(wubu_os_vmem_init(&m, &cfg) == WUBU_OS_VMEM_OK, "init");

    uint64_t v0 = 0u, v1 = 0u;
    CHECK(write_str(&m, "k", 0u, "v0", &v0) == WUBU_OS_VMEM_OK, "write v0");
    CHECK(write_str(&m, "k", v0, "v1", &v1) == WUBU_OS_VMEM_OK, "write v1");

    WuBuOsVmemSnapshot *snap = newest_snapshot(&m.records[0]);
    CHECK(snap != NULL, "newest snapshot exists");
    if (snap) {
        free(snap->value);
        snap->value = NULL;
        snap->value_len = 16u;
        mx->corrupt_snapshots_injected++;
    }

    uint64_t out_version = 0u;
    int rc = wubu_os_vmem_rollback(&m, "k", v1, &out_version);
    if (rc == WUBU_OS_VMEM_OK) mx->corrupt_rollback_accepts++;
    if (rc == WUBU_OS_VMEM_ECORRUPT) mx->corrupt_rollback_rejects++;
    CHECK(rc == WUBU_OS_VMEM_ECORRUPT,
          "null payload rollback returns ECORRUPT (rc=%d)", rc);
    CHECK(out_version == 0u, "null payload rollback reports no version");

    char buf[64];
    size_t len = 0u;
    uint64_t seen = 0u;
    CHECK(read_exact(&m, "k", buf, sizeof(buf), &len, &seen),
          "read after null payload rollback");
    if (strcmp(buf, "v1") != 0 || seen != v1) mx->corrupt_state_mutations++;
    CHECK(strcmp(buf, "v1") == 0, "live bytes untouched (got=%s)", buf);
    CHECK(seen == v1, "live version untouched (got=%" PRIu64 ")", seen);

    uint32_t corrupt_traces = 0u;
    uint32_t traces = wubu_os_vmem_trace_count(&m);
    for (uint32_t i = 0; i < traces; i++) {
        WuBuOsVmemTrace t;
        if (wubu_os_vmem_trace_at(&m, i, &t) == WUBU_OS_VMEM_OK &&
            t.op == WUBU_OS_VMEM_OP_ROLLBACK &&
            t.decision == WUBU_OS_VMEM_DECISION_REJECT &&
            t.reason == WUBU_OS_VMEM_REASON_CORRUPT) {
            corrupt_traces++;
        }
    }
    mx->corrupt_traces += corrupt_traces;
    CHECK(corrupt_traces == 1u, "null payload rejection traced (got=%u)",
          corrupt_traces);

    wubu_os_vmem_destroy(&m);
    return g_fail == fail0;
}

static bool scenario_healthy_rollback_after_corrupt(IntegrityMetrics *mx)
{
    int fail0 = g_fail;
    WuBuOsVersionedMemoryCfg cfg;
    make_cfg(&cfg);
    cfg.history_depth = 4u;
    WuBuOsVersionedMemory m;
    CHECK(wubu_os_vmem_init(&m, &cfg) == WUBU_OS_VMEM_OK, "init");

    uint64_t version = 0u;
    CHECK(write_str(&m, "k", 0u, "v0", &version) == WUBU_OS_VMEM_OK, "write v0");
    CHECK(write_str(&m, "k", version, "v1", &version) == WUBU_OS_VMEM_OK, "write v1");
    CHECK(write_str(&m, "k", version, "v2", &version) == WUBU_OS_VMEM_OK, "write v2");
    CHECK(write_str(&m, "k", version, "v3", &version) == WUBU_OS_VMEM_OK, "write v3");

    WuBuOsVmemSnapshot *snap = newest_snapshot(&m.records[0]);
    CHECK(snap != NULL, "newest snapshot exists");
    if (snap) {
        snap->digest[0] ^= 0x80u;
        mx->corrupt_snapshots_injected++;
    }

    uint64_t rolled = 0u;
    int rc = wubu_os_vmem_rollback(&m, "k", version, &rolled);
    if (rc == WUBU_OS_VMEM_OK) mx->corrupt_rollback_accepts++;
    if (rc == WUBU_OS_VMEM_ECORRUPT) mx->corrupt_rollback_rejects++;
    CHECK(rc == WUBU_OS_VMEM_ECORRUPT, "corrupt newest rejected (rc=%d)", rc);

    uint32_t corrupt_traces = 0u;
    uint32_t traces = wubu_os_vmem_trace_count(&m);
    for (uint32_t i = 0; i < traces; i++) {
        WuBuOsVmemTrace t;
        if (wubu_os_vmem_trace_at(&m, i, &t) == WUBU_OS_VMEM_OK &&
            t.op == WUBU_OS_VMEM_OP_ROLLBACK &&
            t.decision == WUBU_OS_VMEM_DECISION_REJECT &&
            t.reason == WUBU_OS_VMEM_REASON_CORRUPT) {
            corrupt_traces++;
        }
    }
    mx->corrupt_traces += corrupt_traces;
    CHECK(corrupt_traces == 1u, "recovery-path rejection traced (got=%u)",
          corrupt_traces);

    /* The corrupted snapshot was discarded, so the healthy snapshot below it
     * is still reachable at the unchanged live version. */
    rc = wubu_os_vmem_rollback(&m, "k", version, &rolled);
    CHECK(rc == WUBU_OS_VMEM_OK, "healthy rollback after corrupt (rc=%d)", rc);
    if (rc == WUBU_OS_VMEM_OK) mx->recovered_rollbacks++;

    char buf[64];
    size_t len = 0u;
    uint64_t seen = 0u;
    CHECK(read_exact(&m, "k", buf, sizeof(buf), &len, &seen),
          "read after recovery rollback");
    CHECK(strcmp(buf, "v1") == 0, "recovered rollback restored v1 (got=%s)", buf);
    CHECK(rolled == seen && seen > version, "recovered version advanced");

    wubu_os_vmem_destroy(&m);
    return g_fail == fail0;
}

int main(void)
{
    IntegrityMetrics mx;
    memset(&mx, 0, sizeof(mx));

    bool s1 = scenario_corrupt_digest_rejected(&mx);
    bool s2 = scenario_corrupt_null_payload_rejected(&mx);
    bool s3 = scenario_healthy_rollback_after_corrupt(&mx);

    static const uint32_t scenarios_total = 3u;
    uint32_t scenarios_passed = 0u;
    if (s1) scenarios_passed++;
    if (s2) scenarios_passed++;
    if (s3) scenarios_passed++;

    bool numeric_ok =
        mx.corrupt_rollback_accepts == 0u &&
        mx.corrupt_state_mutations == 0u &&
        mx.corrupt_snapshots_injected == 3u &&
        mx.corrupt_rollback_rejects == mx.corrupt_snapshots_injected &&
        mx.corrupt_traces == mx.corrupt_rollback_rejects &&
        mx.recovered_rollbacks == 1u &&
        g_checks_failed == 0 &&
        scenarios_passed == scenarios_total;

    printf("WUBU_OS_VMEM_INTEGRITY_JSON {");
    printf("\"schema\":\"wubu.os_versioned_memory_integrity/1\",");
    printf("\"metrics\":{");
    printf("\"scenarios_total\":%" PRIu32 ",", scenarios_total);
    printf("\"scenarios_passed\":%" PRIu32 ",", scenarios_passed);
    printf("\"checks_passed\":%d,", g_pass);
    printf("\"checks_failed\":%d,", g_checks_failed);
    printf("\"corrupt_snapshots_injected\":%" PRIu64 ",",
           mx.corrupt_snapshots_injected);
    printf("\"corrupt_rollback_accepts\":%" PRIu64 ",",
           mx.corrupt_rollback_accepts);
    printf("\"corrupt_rollback_rejects\":%" PRIu64 ",",
           mx.corrupt_rollback_rejects);
    printf("\"corrupt_state_mutations\":%" PRIu64 ",",
           mx.corrupt_state_mutations);
    printf("\"corrupt_traces\":%" PRIu64 ",", mx.corrupt_traces);
    printf("\"recovered_rollbacks\":%" PRIu64 ",", mx.recovered_rollbacks);
    printf("\"numeric_ok\":%s,", numeric_ok ? "true" : "false");
    printf("\"finite\":true");
    printf("}}\n");

    printf("wubu_os_versioned_memory_integrity: scenarios=%" PRIu32 "/%" PRIu32
           " checks_passed=%d checks_failed=%d\n",
           scenarios_passed, scenarios_total, g_pass, g_checks_failed);

    if (!numeric_ok || g_fail != 0) return 1;
    return 0;
}
