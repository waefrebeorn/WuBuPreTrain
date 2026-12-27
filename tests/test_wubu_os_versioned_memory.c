/*
 * test_wubu_os_versioned_memory.c -- Contract tests for versioned agent
 * memory with read-modify-write conflict checks in WuBuOS.
 *
 * Exercises the required contract:
 *   - matching-version writes succeed and advance the version
 *   - stale writes fail closed and leave committed bytes untouched
 *   - two readers of the same version cannot silently overwrite each other
 *   - rollback restores the prior bytes under a fresh monotonic version
 *   - pre-rollback versions stay stale (no ABA)
 *   - history depth is bounded and older snapshots are dropped
 *   - deterministic replay produces identical state and trace JSONL
 *   - invalid config, oversize keys/values, missing keys and short buffers
 *     fail closed
 *   - wizard-training traces export deterministically without leaking keys
 *   - store capacity is bounded and reset clears committed state
 *
 * Emits a WUBU_OS_VMEM_GATE_JSON report consumed by
 * scripts/wubu_os_versioned_memory_gate.py.
 */
#include "wubu_os_versioned_memory.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

static WuBuOsVmemStats g_totals;

static void accumulate_stats(const WuBuOsVersionedMemory *m)
{
    WuBuOsVmemStats s;
    wubu_os_vmem_stats(m, &s);
    g_totals.reads += s.reads;
    g_totals.reads_hit += s.reads_hit;
    g_totals.reads_miss += s.reads_miss;
    g_totals.writes_attempted += s.writes_attempted;
    g_totals.writes_accepted += s.writes_accepted;
    g_totals.writes_rejected += s.writes_rejected;
    g_totals.stale_write_attempt_count += s.stale_write_attempt_count;
    g_totals.stale_write_accept_count += s.stale_write_accept_count;
    g_totals.lost_update_count += s.lost_update_count;
    g_totals.rollback_attempt_count += s.rollback_attempt_count;
    g_totals.rollback_accept_count += s.rollback_accept_count;
    g_totals.rollback_reject_count += s.rollback_reject_count;
    g_totals.rollback_mismatch_count += s.rollback_mismatch_count;
    g_totals.traces_recorded += s.traces_recorded;
    g_totals.commits += s.commits;
}

static void make_cfg(WuBuOsVersionedMemoryCfg *cfg, uint32_t seed)
{
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_records = 16u + (seed % 16u);
    cfg->max_key_bytes = 64u;
    cfg->max_value_bytes = 256u;
    cfg->history_depth = 4u;
    cfg->max_traces = 256u + (seed % 64u);
}

static int write_str(WuBuOsVersionedMemory *m, const char *key,
                     uint64_t expected, const char *value, uint64_t *out_version)
{
    return wubu_os_vmem_write(m, key, expected, (const uint8_t *)value,
                              strlen(value), out_version);
}

static bool read_str(WuBuOsVersionedMemory *m, const char *key,
                     char *out, size_t out_cap, size_t *out_len,
                     uint64_t *out_version)
{
    if (out_cap == 0u) return false;
    size_t len = 0u;
    int rc = wubu_os_vmem_read(m, key, (uint8_t *)out, out_cap - 1u,
                               &len, out_version);
    if (rc != WUBU_OS_VMEM_OK) return false;
    out[len] = '\0';
    if (out_len) *out_len = len;
    return true;
}

/* ------------------------------------------------------------------------- */
/* Contract fixtures                                                         */
/* ------------------------------------------------------------------------- */

static bool fixture_matching_version_writes(uint32_t seed)
{
    int fail0 = g_fail;
    WuBuOsVersionedMemoryCfg cfg;
    make_cfg(&cfg, seed);
    WuBuOsVersionedMemory m;
    CHECK(wubu_os_vmem_init(&m, &cfg) == WUBU_OS_VMEM_OK, "init");

    uint64_t version_a = 0u;
    uint64_t version_b = 0u;
    CHECK(write_str(&m, "alpha", 0u, "one", &version_a) == WUBU_OS_VMEM_OK,
          "create alpha");
    CHECK(version_a > 0u, "created version non-zero");

    char buf[64];
    size_t len = 0u;
    uint64_t seen = 0u;
    CHECK(read_str(&m, "alpha", buf, sizeof(buf), &len, &seen),
          "read alpha");
    CHECK(seen == version_a && len == 3u && strcmp(buf, "one") == 0,
          "read returns created version and bytes");

    CHECK(write_str(&m, "alpha", version_a, "two", &version_b) == WUBU_OS_VMEM_OK,
          "matching version write");
    CHECK(version_b > version_a, "version advances");
    CHECK(read_str(&m, "alpha", buf, sizeof(buf), &len, &seen),
          "read alpha after update");
    CHECK(seen == version_b && strcmp(buf, "two") == 0,
          "update visible at new version");

    uint64_t version_beta = 0u;
    CHECK(write_str(&m, "beta", 0u, "first-beta", &version_beta) == WUBU_OS_VMEM_OK,
          "create beta");
    CHECK(write_str(&m, "beta", 0u, "duplicate", &version_beta) ==
              WUBU_OS_VMEM_ECONFLICT,
          "create on existing key rejected");
    CHECK(write_str(&m, "beta", version_b, "overwrite", &version_beta) ==
              WUBU_OS_VMEM_ECONFLICT,
          "mismatched expected version rejected");

    accumulate_stats(&m);
    wubu_os_vmem_destroy(&m);
    return g_fail == fail0;
}

static bool fixture_stale_write_rejected(uint32_t seed)
{
    int fail0 = g_fail;
    WuBuOsVersionedMemoryCfg cfg;
    make_cfg(&cfg, seed);
    WuBuOsVersionedMemory m;
    CHECK(wubu_os_vmem_init(&m, &cfg) == WUBU_OS_VMEM_OK, "init");

    uint64_t version_read = 0u;
    uint64_t version_new = 0u;
    CHECK(write_str(&m, "note", 0u, "base", &version_read) == WUBU_OS_VMEM_OK,
          "create note");

    CHECK(write_str(&m, "note", version_read, "newer", &version_new) ==
              WUBU_OS_VMEM_OK,
          "advance note");
    CHECK(version_new > version_read, "advance version");

    uint64_t ignored = 0u;
    int rc = write_str(&m, "note", version_read, "stale", &ignored);
    CHECK(rc == WUBU_OS_VMEM_ECONFLICT, "stale write rejected (rc=%d)", rc);

    char buf[64];
    size_t len = 0u;
    uint64_t seen = 0u;
    CHECK(read_str(&m, "note", buf, sizeof(buf), &len, &seen),
          "read note after conflict");
    CHECK(strcmp(buf, "newer") == 0, "stale write did not overwrite bytes");
    CHECK(seen == version_new, "stale write did not alter version");

    WuBuOsVmemStats s;
    wubu_os_vmem_stats(&m, &s);
    CHECK(s.stale_write_attempt_count >= 1u, "stale attempt counted");
    CHECK(s.stale_write_accept_count == 0u, "stale accept count zero");
    CHECK(s.lost_update_count == 0u, "lost update count zero");

    accumulate_stats(&m);
    wubu_os_vmem_destroy(&m);
    return g_fail == fail0;
}

static bool fixture_concurrent_overwrite_prevented(uint32_t seed)
{
    int fail0 = g_fail;
    WuBuOsVersionedMemoryCfg cfg;
    make_cfg(&cfg, seed);
    WuBuOsVersionedMemory m;
    CHECK(wubu_os_vmem_init(&m, &cfg) == WUBU_OS_VMEM_OK, "init");

    uint64_t version_initial = 0u;
    CHECK(write_str(&m, "budget", 0u, "100", &version_initial) == WUBU_OS_VMEM_OK,
          "create budget");

    char snapshot_a[64];
    char snapshot_b[64];
    size_t len_a = 0u, len_b = 0u;
    uint64_t version_a = 0u, version_b = 0u;
    bool got_a = read_str(&m, "budget", snapshot_a, sizeof(snapshot_a),
                          &len_a, &version_a);
    bool got_b = read_str(&m, "budget", snapshot_b, sizeof(snapshot_b),
                          &len_b, &version_b);
    CHECK(got_a && got_b, "two readers observe budget");
    CHECK(version_a == version_b && version_initial == version_a,
          "both readers observe same version");

    uint64_t version_winner = 0u;
    CHECK(write_str(&m, "budget", version_a, "70", &version_winner) ==
              WUBU_OS_VMEM_OK,
          "first writer commits");

    uint64_t version_loser = 0u;
    int loser_rc = write_str(&m, "budget", version_b, "50", &version_loser);
    CHECK(loser_rc == WUBU_OS_VMEM_ECONFLICT,
          "second writer with same expected version rejected (rc=%d)", loser_rc);

    char current[64];
    size_t current_len = 0u;
    uint64_t current_version = 0u;
    CHECK(read_str(&m, "budget", current, sizeof(current), &current_len,
                   &current_version),
          "read after concurrent writers");
    CHECK(strcmp(current, "70") == 0,
          "lost update prevented: winner bytes preserved");
    CHECK(current_version == version_winner,
          "lost update prevented: winner version preserved");

    if (strcmp(current, "50") == 0) {
        g_totals.lost_update_count++;
        CHECK(false, "planted concurrent overwrite was accepted");
    }

    uint64_t version_retry = 0u;
    CHECK(write_str(&m, "budget", current_version, "50", &version_retry) ==
              WUBU_OS_VMEM_OK,
          "re-read and retry succeeds with current version");
    CHECK(read_str(&m, "budget", current, sizeof(current), &current_len,
                   &current_version),
          "read after retry");
    CHECK(strcmp(current, "50") == 0, "retry writes merged decision");

    accumulate_stats(&m);
    wubu_os_vmem_destroy(&m);
    return g_fail == fail0;
}

static bool fixture_rollback_restores_prior_bytes(uint32_t seed)
{
    int fail0 = g_fail;
    WuBuOsVersionedMemoryCfg cfg;
    make_cfg(&cfg, seed);
    WuBuOsVersionedMemory m;
    CHECK(wubu_os_vmem_init(&m, &cfg) == WUBU_OS_VMEM_OK, "init");

    uint64_t version_first = 0u;
    uint64_t version_second = 0u;
    uint64_t version_third = 0u;
    CHECK(write_str(&m, "doc", 0u, "first", &version_first) == WUBU_OS_VMEM_OK,
          "create doc");
    CHECK(write_str(&m, "doc", version_first, "second", &version_second) ==
              WUBU_OS_VMEM_OK,
          "write second");
    CHECK(write_str(&m, "doc", version_second, "third", &version_third) ==
              WUBU_OS_VMEM_OK,
          "write third");

    uint64_t version_restored = 0u;
    CHECK(wubu_os_vmem_rollback(&m, "doc", version_third, &version_restored) ==
              WUBU_OS_VMEM_OK,
          "rollback last commit");
    CHECK(version_restored > version_third,
          "rollback commits a fresh monotonic version");

    char buf[64];
    size_t len = 0u;
    uint64_t seen = 0u;
    CHECK(read_str(&m, "doc", buf, sizeof(buf), &len, &seen), "read after rollback");
    CHECK(strcmp(buf, "second") == 0, "rollback restored prior bytes");
    CHECK(seen == version_restored, "read reports rollback version");

    uint64_t ignored = 0u;
    CHECK(wubu_os_vmem_rollback(&m, "doc", version_third, &ignored) ==
              WUBU_OS_VMEM_ECONFLICT,
          "stale rollback rejected");
    CHECK(read_str(&m, "doc", buf, sizeof(buf), &len, &seen), "read after stale rollback");
    CHECK(strcmp(buf, "second") == 0, "stale rollback left bytes untouched");

    WuBuOsVmemStats s;
    wubu_os_vmem_stats(&m, &s);
    CHECK(s.rollback_accept_count >= 1u, "rollback accepted counted");
    CHECK(s.rollback_mismatch_count == 0u, "rollback bytes match snapshot");

    accumulate_stats(&m);
    wubu_os_vmem_destroy(&m);
    return g_fail == fail0;
}

static bool fixture_rollback_stale_write_rejected(uint32_t seed)
{
    int fail0 = g_fail;
    WuBuOsVersionedMemoryCfg cfg;
    make_cfg(&cfg, seed);
    WuBuOsVersionedMemory m;
    CHECK(wubu_os_vmem_init(&m, &cfg) == WUBU_OS_VMEM_OK, "init");

    uint64_t version_draft = 0u;
    uint64_t version_review = 0u;
    CHECK(write_str(&m, "report", 0u, "draft", &version_draft) == WUBU_OS_VMEM_OK,
          "create report");
    CHECK(write_str(&m, "report", version_draft, "review", &version_review) ==
              WUBU_OS_VMEM_OK,
          "write review");

    uint64_t version_rolled = 0u;
    CHECK(wubu_os_vmem_rollback(&m, "report", version_review, &version_rolled) ==
              WUBU_OS_VMEM_OK,
          "rollback review");

    uint64_t version_stale = 0u;
    int rc = write_str(&m, "report", version_review, "approved", &version_stale);
    CHECK(rc == WUBU_OS_VMEM_ECONFLICT,
          "pre-rollback version stays stale (rc=%d)", rc);

    char buf[64];
    size_t len = 0u;
    uint64_t seen = 0u;
    CHECK(read_str(&m, "report", buf, sizeof(buf), &len, &seen),
          "read after pre-rollback write attempt");
    CHECK(strcmp(buf, "draft") == 0, "rolled-back bytes preserved");

    accumulate_stats(&m);
    wubu_os_vmem_destroy(&m);
    return g_fail == fail0;
}

static bool fixture_history_bounded(uint32_t seed)
{
    int fail0 = g_fail;
    WuBuOsVersionedMemoryCfg cfg;
    make_cfg(&cfg, seed);
    cfg.history_depth = 2u;
    WuBuOsVersionedMemory m;
    CHECK(wubu_os_vmem_init(&m, &cfg) == WUBU_OS_VMEM_OK, "init");

    uint64_t version = 0u;
    CHECK(write_str(&m, "log", 0u, "a", &version) == WUBU_OS_VMEM_OK, "write a");
    CHECK(write_str(&m, "log", version, "b", &version) == WUBU_OS_VMEM_OK, "write b");
    CHECK(write_str(&m, "log", version, "c", &version) == WUBU_OS_VMEM_OK, "write c");
    CHECK(write_str(&m, "log", version, "d", &version) == WUBU_OS_VMEM_OK, "write d");

    uint64_t rolled = 0u;
    uint64_t first_rollback_version = version;
    CHECK(wubu_os_vmem_rollback(&m, "log", first_rollback_version, &rolled) ==
              WUBU_OS_VMEM_OK,
          "rollback to c");
    char buf[64];
    size_t len = 0u;
    uint64_t seen = 0u;
    CHECK(read_str(&m, "log", buf, sizeof(buf), &len, &seen), "read c");
    CHECK(strcmp(buf, "c") == 0, "first bounded rollback restores c");

    CHECK(wubu_os_vmem_rollback(&m, "log", rolled, &rolled) == WUBU_OS_VMEM_OK,
          "rollback to b");
    CHECK(read_str(&m, "log", buf, sizeof(buf), &len, &seen), "read b");
    CHECK(strcmp(buf, "b") == 0, "second bounded rollback restores b");

    CHECK(wubu_os_vmem_rollback(&m, "log", rolled, &rolled) ==
              WUBU_OS_VMEM_ENOHISTORY,
          "history depth bound stops further rollback");
    CHECK(read_str(&m, "log", buf, sizeof(buf), &len, &seen), "read after bound");
    CHECK(strcmp(buf, "b") == 0, "bounded history failure left bytes untouched");

    accumulate_stats(&m);
    wubu_os_vmem_destroy(&m);
    return g_fail == fail0;
}

static void replay_sequence(WuBuOsVersionedMemory *m)
{
    uint64_t version_notes = 0u;
    uint64_t version_plan = 0u;
    uint64_t ignored = 0u;
    (void)write_str(m, "notes", 0u, "alpha", &version_notes);
    (void)write_str(m, "notes", version_notes, "beta", &version_notes);
    (void)write_str(m, "notes", version_notes, "stale-zap", &ignored);
    uint64_t rolled = 0u;
    (void)wubu_os_vmem_rollback(m, "notes", version_notes, &rolled);
    (void)write_str(m, "plan", 0u, "gamma", &version_plan);
    (void)write_str(m, "plan", version_plan, "stale-plan", &ignored);
    char buf[64];
    size_t len = 0u;
    uint64_t seen = 0u;
    (void)read_str(m, "notes", buf, sizeof(buf), &len, &seen);
    (void)read_str(m, "plan", buf, sizeof(buf), &len, &seen);
}

static bool fixture_deterministic_replay(uint32_t seed)
{
    int fail0 = g_fail;
    WuBuOsVersionedMemoryCfg cfg;
    make_cfg(&cfg, seed);
    WuBuOsVersionedMemory first;
    WuBuOsVersionedMemory second;
    CHECK(wubu_os_vmem_init(&first, &cfg) == WUBU_OS_VMEM_OK, "init first");
    CHECK(wubu_os_vmem_init(&second, &cfg) == WUBU_OS_VMEM_OK, "init second");

    replay_sequence(&first);
    replay_sequence(&second);

    uint8_t digest_first[WUBU_OS_VMEM_DIGEST_BYTES];
    uint8_t digest_second[WUBU_OS_VMEM_DIGEST_BYTES];
    CHECK(wubu_os_vmem_state_digest(&first, digest_first) == WUBU_OS_VMEM_OK,
          "digest first");
    CHECK(wubu_os_vmem_state_digest(&second, digest_second) == WUBU_OS_VMEM_OK,
          "digest second");
    CHECK(memcmp(digest_first, digest_second, WUBU_OS_VMEM_DIGEST_BYTES) == 0,
          "replayed state digests match");

    size_t len_first = 0u;
    size_t len_second = 0u;
    CHECK(wubu_os_vmem_export_traces_jsonl(&first, NULL, 0u, &len_first) ==
              WUBU_OS_VMEM_EBUFFER,
          "trace length query");
    CHECK(wubu_os_vmem_export_traces_jsonl(&second, NULL, 0u, &len_second) ==
              WUBU_OS_VMEM_EBUFFER,
          "trace length query second");
    CHECK(len_first == len_second && len_first > 0u, "trace lengths match");
    char *json_first = (char *)malloc(len_first + 1u);
    char *json_second = (char *)malloc(len_second + 1u);
    CHECK(json_first != NULL && json_second != NULL, "allocate trace buffers");
    if (json_first && json_second) {
        CHECK(wubu_os_vmem_export_traces_jsonl(&first, json_first, len_first + 1u,
                                                &len_first) == WUBU_OS_VMEM_OK,
              "export first");
        CHECK(wubu_os_vmem_export_traces_jsonl(&second, json_second, len_second + 1u,
                                                &len_second) == WUBU_OS_VMEM_OK,
              "export second");
        CHECK(strcmp(json_first, json_second) == 0,
              "replayed trace JSONL is byte-identical");
    }
    free(json_first);
    free(json_second);

    accumulate_stats(&first);
    accumulate_stats(&second);
    wubu_os_vmem_destroy(&first);
    wubu_os_vmem_destroy(&second);
    return g_fail == fail0;
}

static bool fixture_config_and_bounds(uint32_t seed)
{
    int fail0 = g_fail;
    WuBuOsVersionedMemoryCfg bad;
    make_cfg(&bad, seed);
    bad.max_records = 0u;
    CHECK(wubu_os_vmem_validate_config(&bad) != WUBU_OS_VMEM_OK,
          "zero records rejected");
    make_cfg(&bad, seed);
    bad.max_key_bytes = 0u;
    CHECK(wubu_os_vmem_validate_config(&bad) != WUBU_OS_VMEM_OK,
          "zero key bound rejected");
    make_cfg(&bad, seed);
    bad.max_key_bytes = WUBU_OS_VMEM_KEY_MAX + 1u;
    CHECK(wubu_os_vmem_validate_config(&bad) != WUBU_OS_VMEM_OK,
          "oversize key bound rejected");
    make_cfg(&bad, seed);
    bad.max_value_bytes = 0u;
    CHECK(wubu_os_vmem_validate_config(&bad) != WUBU_OS_VMEM_OK,
          "zero value bound rejected");
    make_cfg(&bad, seed);
    bad.history_depth = 0u;
    CHECK(wubu_os_vmem_validate_config(&bad) != WUBU_OS_VMEM_OK,
          "zero history rejected");
    make_cfg(&bad, seed);
    bad.max_traces = 0u;
    CHECK(wubu_os_vmem_validate_config(&bad) != WUBU_OS_VMEM_OK,
          "zero traces rejected");
    CHECK(wubu_os_vmem_validate_config(NULL) != WUBU_OS_VMEM_OK,
          "null config rejected");

    WuBuOsVersionedMemoryCfg cfg;
    make_cfg(&cfg, seed);
    WuBuOsVersionedMemory m;
    CHECK(wubu_os_vmem_init(&m, &cfg) == WUBU_OS_VMEM_OK, "init");

    char long_key[WUBU_OS_VMEM_KEY_MAX + 8u];
    memset(long_key, 'k', sizeof(long_key));
    long_key[sizeof(long_key) - 1u] = '\0';
    uint64_t ignored = 0u;
    CHECK(write_str(&m, long_key, 0u, "x", &ignored) != WUBU_OS_VMEM_OK,
          "oversize key rejected");

    size_t big_len = (size_t)cfg.max_value_bytes + 1u;
    uint8_t *big = (uint8_t *)malloc(big_len);
    CHECK(big != NULL, "allocate oversize value");
    if (big) {
        memset(big, 0x5Au, big_len);
        CHECK(wubu_os_vmem_write(&m, "big", 0u, big, big_len, &ignored) ==
                  WUBU_OS_VMEM_EBOUND,
              "oversize value rejected");
        free(big);
    }

    char buf[64];
    size_t len = 0u;
    uint64_t seen = 0u;
    CHECK(wubu_os_vmem_read(&m, "missing", (uint8_t *)buf, sizeof(buf),
                            &len, &seen) == WUBU_OS_VMEM_ENOTFOUND,
          "missing key read rejected");
    CHECK(write_str(&m, "tiny", 9u, "value", &ignored) == WUBU_OS_VMEM_ENOTFOUND,
          "conditional write on missing key rejected");
    CHECK(write_str(&m, "", 0u, "value", &ignored) == WUBU_OS_VMEM_EINVAL,
          "empty key rejected");

    uint64_t version = 0u;
    CHECK(write_str(&m, "buffer", 0u, "payload", &version) == WUBU_OS_VMEM_OK,
          "create buffer fixture");
    uint8_t small[2];
    size_t required = 0u;
    CHECK(wubu_os_vmem_read(&m, "buffer", small, sizeof(small), &required, &seen) ==
              WUBU_OS_VMEM_EBUFFER,
          "short read buffer rejected");
    CHECK(required == 7u, "short read reports required length");

    accumulate_stats(&m);
    wubu_os_vmem_destroy(&m);
    return g_fail == fail0;
}

static bool fixture_trace_export(uint32_t seed)
{
    int fail0 = g_fail;
    WuBuOsVersionedMemoryCfg cfg;
    make_cfg(&cfg, seed);
    WuBuOsVersionedMemory m;
    CHECK(wubu_os_vmem_init(&m, &cfg) == WUBU_OS_VMEM_OK, "init");

    uint64_t version = 0u;
    CHECK(write_str(&m, "private-agent-key", 0u, "secret-payload", &version) ==
              WUBU_OS_VMEM_OK,
          "trace write");
    uint64_t ignored = 0u;
    CHECK(write_str(&m, "private-agent-key", 0u, "stale", &ignored) ==
              WUBU_OS_VMEM_ECONFLICT,
          "trace conflict");
    CHECK(wubu_os_vmem_rollback(&m, "private-agent-key", version, &ignored) ==
              WUBU_OS_VMEM_ENOHISTORY,
          "trace no-history rollback");

    uint32_t count = wubu_os_vmem_trace_count(&m);
    CHECK(count >= 3u, "traces recorded (count=%u)", count);

    size_t needed = 0u;
    CHECK(wubu_os_vmem_export_traces_jsonl(&m, NULL, 0u, &needed) ==
              WUBU_OS_VMEM_EBUFFER,
          "trace export length query");
    CHECK(needed > 0u, "trace export non-empty");
    char *json = (char *)malloc(needed + 1u);
    CHECK(json != NULL, "allocate trace export");
    if (json) {
        CHECK(wubu_os_vmem_export_traces_jsonl(&m, json, needed + 1u, &needed) ==
                  WUBU_OS_VMEM_OK,
              "trace export succeeds");
        CHECK(strstr(json, "\"op\":\"write\"") != NULL, "write trace present");
        CHECK(strstr(json, "\"decision\":\"reject\"") != NULL, "reject trace present");
        CHECK(strstr(json, "\"reason\":\"conflict\"") != NULL, "conflict reason present");
        CHECK(strstr(json, "\"reason\":\"no_history\"") != NULL,
              "no-history reason present");
        CHECK(strstr(json, "private-agent-key") == NULL,
              "trace never leaks the raw key");
        CHECK(strstr(json, "secret-payload") == NULL,
              "trace never leaks the raw value");
        uint32_t lines = 0u;
        for (size_t i = 0; i < needed; i++) {
            if (json[i] == '\n') lines++;
        }
        CHECK(lines == count, "trace JSONL line count matches trace count");
        free(json);
    }

    accumulate_stats(&m);
    wubu_os_vmem_destroy(&m);
    return g_fail == fail0;
}

static bool fixture_full_and_reset(uint32_t seed)
{
    int fail0 = g_fail;
    WuBuOsVersionedMemoryCfg cfg;
    make_cfg(&cfg, seed);
    cfg.max_records = 2u;
    WuBuOsVersionedMemory m;
    CHECK(wubu_os_vmem_init(&m, &cfg) == WUBU_OS_VMEM_OK, "init");

    uint64_t ignored = 0u;
    CHECK(write_str(&m, "slot-a", 0u, "one", &ignored) == WUBU_OS_VMEM_OK,
          "create slot-a");
    CHECK(write_str(&m, "slot-b", 0u, "two", &ignored) == WUBU_OS_VMEM_OK,
          "create slot-b");
    CHECK(write_str(&m, "slot-c", 0u, "three", &ignored) == WUBU_OS_VMEM_EFULL,
          "capacity bound rejects third record");

    char buf[32];
    size_t len = 0u;
    uint64_t seen = 0u;
    CHECK(wubu_os_vmem_read(&m, "slot-c", (uint8_t *)buf, sizeof(buf),
                            &len, &seen) == WUBU_OS_VMEM_ENOTFOUND,
          "rejected record not present");
    CHECK(write_str(&m, "slot-a", 0u, "rewrite", &ignored) ==
              WUBU_OS_VMEM_ECONFLICT,
          "existing record cannot be created twice");

    wubu_os_vmem_reset(&m);
    CHECK(wubu_os_vmem_trace_count(&m) == 0u, "reset clears traces");
    CHECK(wubu_os_vmem_read(&m, "slot-a", (uint8_t *)buf, sizeof(buf),
                            &len, &seen) == WUBU_OS_VMEM_EINVAL,
          "reset store is not ready");
    CHECK(wubu_os_vmem_init(&m, &cfg) == WUBU_OS_VMEM_OK, "re-init after reset");
    CHECK(wubu_os_vmem_read(&m, "slot-a", (uint8_t *)buf, sizeof(buf),
                            &len, &seen) == WUBU_OS_VMEM_ENOTFOUND,
          "reset cleared committed records");
    uint64_t version = 0u;
    CHECK(write_str(&m, "slot-a", 0u, "one", &version) == WUBU_OS_VMEM_OK,
          "re-create after reset");
    CHECK(version == 1u, "fresh store restarts version sequence");

    accumulate_stats(&m);
    wubu_os_vmem_destroy(&m);
    return g_fail == fail0;
}

/* ------------------------------------------------------------------------- */
/* Gate report                                                               */
/* ------------------------------------------------------------------------- */

typedef struct {
    bool matching_version_writes;
    bool stale_write_rejected;
    bool concurrent_overwrite_prevented;
    bool rollback_restores_prior_bytes;
    bool rollback_stale_write_rejected;
    bool history_bounded;
    bool deterministic_replay;
    bool config_and_bounds;
    bool trace_export;
    bool full_and_reset;
} VmemFixtures;

int main(int argc, char **argv)
{
    bool gate = false;
    uint32_t seed = 0x14u;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            gate = true;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = (uint32_t)strtoul(argv[++i], NULL, 0);
        } else {
            fprintf(stderr, "usage: %s [--gate] [--seed N]\n", argv[0]);
            return 2;
        }
    }

    VmemFixtures fx;
    fx.matching_version_writes = fixture_matching_version_writes(seed);
    fx.stale_write_rejected = fixture_stale_write_rejected(seed);
    fx.concurrent_overwrite_prevented = fixture_concurrent_overwrite_prevented(seed);
    fx.rollback_restores_prior_bytes = fixture_rollback_restores_prior_bytes(seed);
    fx.rollback_stale_write_rejected = fixture_rollback_stale_write_rejected(seed);
    fx.history_bounded = fixture_history_bounded(seed);
    fx.deterministic_replay = fixture_deterministic_replay(seed);
    fx.config_and_bounds = fixture_config_and_bounds(seed);
    fx.trace_export = fixture_trace_export(seed);
    fx.full_and_reset = fixture_full_and_reset(seed);

    uint32_t contract_total = 10u;
    uint32_t contract_passed = 0u;
    if (fx.matching_version_writes) contract_passed++;
    if (fx.stale_write_rejected) contract_passed++;
    if (fx.concurrent_overwrite_prevented) contract_passed++;
    if (fx.rollback_restores_prior_bytes) contract_passed++;
    if (fx.rollback_stale_write_rejected) contract_passed++;
    if (fx.history_bounded) contract_passed++;
    if (fx.deterministic_replay) contract_passed++;
    if (fx.config_and_bounds) contract_passed++;
    if (fx.trace_export) contract_passed++;
    if (fx.full_and_reset) contract_passed++;

    double contract_pct = (contract_total == 0u)
        ? 0.0
        : (100.0 * (double)contract_passed) / (double)contract_total;

    if (gate) {
        printf("WUBU_OS_VMEM_GATE_JSON {");
        printf("\"schema\":\"wubu.os_versioned_memory_gate/1\",");
        printf("\"metrics\":{");
        printf("\"reads\":%" PRIu64 ",", g_totals.reads);
        printf("\"reads_hit\":%" PRIu64 ",", g_totals.reads_hit);
        printf("\"reads_miss\":%" PRIu64 ",", g_totals.reads_miss);
        printf("\"writes_attempted\":%" PRIu64 ",", g_totals.writes_attempted);
        printf("\"writes_accepted\":%" PRIu64 ",", g_totals.writes_accepted);
        printf("\"writes_rejected\":%" PRIu64 ",", g_totals.writes_rejected);
        printf("\"stale_write_attempt_count\":%" PRIu64 ",",
               g_totals.stale_write_attempt_count);
        printf("\"stale_write_accept_count\":%" PRIu64 ",",
               g_totals.stale_write_accept_count);
        printf("\"lost_update_count\":%" PRIu64 ",", g_totals.lost_update_count);
        printf("\"rollback_attempt_count\":%" PRIu64 ",",
               g_totals.rollback_attempt_count);
        printf("\"rollback_accept_count\":%" PRIu64 ",",
               g_totals.rollback_accept_count);
        printf("\"rollback_reject_count\":%" PRIu64 ",",
               g_totals.rollback_reject_count);
        printf("\"rollback_mismatch_count\":%" PRIu64 ",",
               g_totals.rollback_mismatch_count);
        printf("\"traces_recorded\":%" PRIu64 ",", g_totals.traces_recorded);
        printf("\"commits\":%" PRIu64 ",", g_totals.commits);
        printf("\"contract_cases_total\":%" PRIu32 ",", contract_total);
        printf("\"contract_cases_passed\":%" PRIu32 ",", contract_passed);
        printf("\"contract_cases_passed_pct\":%.4f,", contract_pct);
        printf("\"checks_passed\":%d,", g_pass);
        printf("\"checks_failed\":%d,", g_fail);
        printf("\"finite\":true");
        printf("},");
        printf("\"fixtures\":{");
        printf("\"matching_version_writes\":%s,",
               fx.matching_version_writes ? "true" : "false");
        printf("\"stale_write_rejected\":%s,",
               fx.stale_write_rejected ? "true" : "false");
        printf("\"concurrent_overwrite_prevented\":%s,",
               fx.concurrent_overwrite_prevented ? "true" : "false");
        printf("\"rollback_restores_prior_bytes\":%s,",
               fx.rollback_restores_prior_bytes ? "true" : "false");
        printf("\"rollback_stale_write_rejected\":%s,",
               fx.rollback_stale_write_rejected ? "true" : "false");
        printf("\"history_bounded\":%s,", fx.history_bounded ? "true" : "false");
        printf("\"deterministic_replay\":%s,",
               fx.deterministic_replay ? "true" : "false");
        printf("\"config_and_bounds\":%s,", fx.config_and_bounds ? "true" : "false");
        printf("\"trace_export\":%s,", fx.trace_export ? "true" : "false");
        printf("\"full_and_reset\":%s", fx.full_and_reset ? "true" : "false");
        printf("}}\n");
    }

    printf("wubu_os_versioned_memory: checks passed=%d failed=%d contract=%" PRIu32
           "/%" PRIu32 " (%.1f%%)\n",
           g_pass, g_fail, contract_passed, contract_total, contract_pct);

    if (g_fail != 0 || contract_passed != contract_total) return 1;
    return 0;
}
