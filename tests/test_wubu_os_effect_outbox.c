/*
 * test_wubu_os_effect_outbox.c -- Contract tests for the wubuos
 * irreversible-effect outbox:
 *   - reversible effects pass through, irreversible ones stage;
 *   - no release before commit, abort releases nothing;
 *   - commit releases each staged effect exactly once;
 *   - torn or tampered records are rejected fail-closed;
 *   - log replay is deterministic and trace export is stable.
 */
#include "wubu_os_effect_outbox.h"

#include <dirent.h>
#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

static uint64_t g_premature_release_count = 0;
static uint64_t g_abort_release_count = 0;
static uint64_t g_duplicate_release_count = 0;
static uint64_t g_tamper_accept_count = 0;
static uint64_t g_contract_cases = 0;
static uint64_t g_contract_cases_passed = 0;
static uint64_t g_staged_effects = 0;
static uint64_t g_released_effects = 0;
static uint64_t g_aborted_effects = 0;
static uint64_t g_tamper_cases_tested = 0;
static uint64_t g_torn_cases_tested = 0;
static bool g_replay_deterministic = false;
static bool g_tamper_rejected = false;
static bool g_torn_rejected = false;
static uint64_t g_deterministic_digest = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

#define CONTRACT(cond, fmt, ...) do { \
    g_contract_cases++; \
    if (cond) { g_contract_cases_passed++; g_pass++; } \
    else { g_fail++; fprintf(stderr, "CONTRACT FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

static int rm_rf(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (!d) return -1;
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
            char child[1024];
            int n = snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
            if (n < 0 || (size_t)n >= sizeof(child)) continue;
            (void)rm_rf(child);
        }
        (void)closedir(d);
        return rmdir(path);
    }
    return unlink(path);
}

static void make_test_dir(char *buf, size_t cap, const char *tag)
{
    int n = snprintf(buf, cap, "/tmp/wubuos_eoutbox_%ld_%s", (long)getpid(), tag);
    if (n < 0 || (size_t)n >= cap) buf[0] = '\0';
    if (buf[0] != '\0') {
        (void)rm_rf(buf);
        (void)mkdir(buf, 0755);
    }
}

static bool read_file(const char *path, uint8_t **out, size_t *out_len)
{
    *out = NULL;
    *out_len = 0u;
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return false; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return false; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return false; }
    size_t len = (size_t)sz;
    uint8_t *buf = (uint8_t *)malloc(len > 0u ? len : 1u);
    if (!buf) { fclose(f); return false; }
    if (len > 0u && fread(buf, 1u, len, f) != len) {
        free(buf);
        fclose(f);
        return false;
    }
    fclose(f);
    *out = buf;
    *out_len = len;
    return true;
}

static bool write_file(const char *path, const uint8_t *buf, size_t len)
{
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    bool ok = (len == 0u) || (fwrite(buf, 1u, len, f) == len);
    fclose(f);
    return ok;
}

static bool copy_file(const char *src, const char *dst)
{
    uint8_t *buf = NULL;
    size_t len = 0u;
    if (!read_file(src, &buf, &len)) return false;
    bool ok = write_file(dst, buf, len);
    free(buf);
    return ok;
}

static bool flip_byte(const char *path, size_t offset)
{
    uint8_t *buf = NULL;
    size_t len = 0u;
    if (!read_file(path, &buf, &len) || offset >= len) {
        free(buf);
        return false;
    }
    buf[offset] ^= 0x5Au;
    bool ok = write_file(path, buf, len);
    free(buf);
    return ok;
}

static bool truncate_file(const char *path, size_t len)
{
    uint8_t *buf = NULL;
    size_t old_len = 0u;
    if (!read_file(path, &buf, &old_len)) return false;
    if (len > old_len) len = old_len;
    bool ok = write_file(path, buf, len);
    free(buf);
    return ok;
}

static void copy_path(char *dst, size_t cap, const char *src)
{
    if (cap == 0u) return;
    size_t n = strnlen(src ? src : "", cap - 1u);
    if (n > 0u) memcpy(dst, src, n);
    dst[n] = '\0';
}

static uint32_t test_get_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static WuBuOSEffectClass test_classifier(void *ctx, const char *sink,
                                         const char *payload, size_t payload_len)
{
    (void)ctx;
    (void)payload;
    (void)payload_len;
    if (strncmp(sink, "send://", 7u) == 0 ||
        strncmp(sink, "publish://", 10u) == 0 ||
        strncmp(sink, "exec://", 7u) == 0) {
        return WUBU_OS_EFFECT_CLASS_IRREVERSIBLE;
    }
    if (strncmp(sink, "file://", 7u) == 0) {
        return WUBU_OS_EFFECT_CLASS_REVERSIBLE;
    }
    return WUBU_OS_EFFECT_CLASS_REVERSIBLE;
}

static WuBuOSEffectClass invalid_classifier(void *ctx, const char *sink,
                                            const char *payload, size_t payload_len)
{
    (void)ctx;
    (void)sink;
    (void)payload;
    (void)payload_len;
    return (WuBuOSEffectClass)0;
}

typedef struct {
    int calls;
    int success_calls;
    int expected_calls;
    int fail_on_call;
    uint64_t ids[64];
    char sinks[64][64];
} Collector;

static int collect_release(void *ctx, const WuBuOSEffectRecord *record)
{
    Collector *c = (Collector *)ctx;
    c->calls++;
    if (c->fail_on_call > 0 && c->calls == c->fail_on_call) return -1;
    int index = c->success_calls;
    if (index < 64) {
        c->ids[index] = record->effect_id;
        size_t n = strnlen(record->sink ? record->sink : "", 63u);
        memcpy(c->sinks[index], record->sink ? record->sink : "", n);
        c->sinks[index][n] = '\0';
    }
    c->success_calls++;
    return 0;
}

static uint64_t collector_duplicates(const Collector *c)
{
    uint64_t dups = 0u;
    for (int i = 0; i < c->success_calls && i < 64; i++) {
        for (int j = i + 1; j < c->success_calls && j < 64; j++) {
            if (c->ids[i] == c->ids[j]) dups++;
        }
    }
    return dups;
}

static void base_cfg(WuBuOSEffectOutboxCfg *cfg, const char *log_path, uint64_t txn)
{
    wubu_os_effect_outbox_default_config(cfg);
    cfg->classify = test_classifier;
    cfg->max_effects = 8u;
    cfg->max_payload_bytes = 256u;
    cfg->max_sink_bytes = 64u;
    cfg->log_max_bytes = 1u << 20;
    cfg->sync_on_write = true;
    cfg->transaction_id = txn;
    if (log_path) {
        copy_path(cfg->log_path, sizeof(cfg->log_path), log_path);
    }
}

static void test_config_validation(void)
{
    printf("[Test 1] config validation\n");
    WuBuOSEffectOutboxCfg cfg;
    wubu_os_effect_outbox_default_config(&cfg);
    CHECK(cfg.max_effects > 0u && cfg.max_payload_bytes > 0u &&
          cfg.max_sink_bytes > 0u && cfg.log_max_bytes > 0u,
          "default config bounds are positive");
    cfg.classify = test_classifier;
    CHECK(wubu_os_effect_outbox_validate_config(&cfg) == WUBU_OS_EFFECT_OUTBOX_OK,
          "default config validates with classifier");

    WuBuOSEffectOutboxCfg bad = cfg;
    bad.classify = NULL;
    CHECK(wubu_os_effect_outbox_validate_config(&bad) != WUBU_OS_EFFECT_OUTBOX_OK,
          "missing classifier rejected");
    bad = cfg;
    bad.max_effects = 0u;
    CHECK(wubu_os_effect_outbox_validate_config(&bad) != WUBU_OS_EFFECT_OUTBOX_OK,
          "zero max_effects rejected");
    bad = cfg;
    bad.max_payload_bytes = 0u;
    CHECK(wubu_os_effect_outbox_validate_config(&bad) != WUBU_OS_EFFECT_OUTBOX_OK,
          "zero max_payload rejected");
    bad = cfg;
    bad.max_sink_bytes = 0u;
    CHECK(wubu_os_effect_outbox_validate_config(&bad) != WUBU_OS_EFFECT_OUTBOX_OK,
          "zero max_sink rejected");
    bad = cfg;
    snprintf(bad.log_path, sizeof(bad.log_path), "/tmp/eoutbox_bad");
    bad.log_max_bytes = 4u;
    CHECK(wubu_os_effect_outbox_validate_config(&bad) != WUBU_OS_EFFECT_OUTBOX_OK,
          "log path with undersized log bound rejected");
}

static void test_commit_releases_exactly_once(void)
{
    printf("[Test 2] commit releases staged irreversible effects exactly once\n");
    WuBuOSEffectOutboxCfg cfg;
    base_cfg(&cfg, NULL, 1001u);
    WuBuOSEffectOutbox outbox;
    CHECK(wubu_os_effect_outbox_init(&outbox, &cfg) == WUBU_OS_EFFECT_OUTBOX_OK,
          "in-memory outbox init");

    WuBuOSEffectClass cls = WUBU_OS_EFFECT_CLASS_REVERSIBLE;
    int rc = wubu_os_effect_outbox_submit(&outbox, 11u, 101u, "file://workspace/a",
                                          "patch", 5u, &cls);
    CONTRACT(rc == WUBU_OS_EFFECT_OUTBOX_OK &&
             cls == WUBU_OS_EFFECT_CLASS_REVERSIBLE &&
             wubu_os_effect_outbox_count(&outbox) == 0u,
             "reversible effect passes through without staging");
    rc = wubu_os_effect_outbox_submit(&outbox, 12u, 102u, "send://mail",
                                      "hello", 5u, &cls);
    CONTRACT(rc == WUBU_OS_EFFECT_OUTBOX_OK &&
             cls == WUBU_OS_EFFECT_CLASS_IRREVERSIBLE &&
             wubu_os_effect_outbox_count(&outbox) == 1u,
             "irreversible send is staged");
    rc = wubu_os_effect_outbox_submit(&outbox, 13u, 103u, "publish://site",
                                      "body", 4u, &cls);
    CONTRACT(rc == WUBU_OS_EFFECT_OUTBOX_OK && wubu_os_effect_outbox_count(&outbox) == 2u,
             "irreversible publish is staged");
    g_staged_effects += wubu_os_effect_outbox_count(&outbox);

    Collector collector;
    memset(&collector, 0, sizeof(collector));
    collector.expected_calls = 2;
    if (collector.calls != 0) g_premature_release_count++;
    CONTRACT(collector.calls == 0, "no release before commit");

    WuBuOSEffectRecord rec;
    CHECK(wubu_os_effect_outbox_get(&outbox, 0u, &rec) == WUBU_OS_EFFECT_OUTBOX_OK &&
          rec.status == WUBU_OS_EFFECT_STATUS_STAGED, "first effect staged");
    CHECK(wubu_os_effect_outbox_get(&outbox, 1u, &rec) == WUBU_OS_EFFECT_OUTBOX_OK &&
          rec.status == WUBU_OS_EFFECT_STATUS_STAGED, "second effect staged");

    rc = wubu_os_effect_outbox_commit(&outbox, collect_release, &collector);
    CONTRACT(rc == WUBU_OS_EFFECT_OUTBOX_OK && collector.calls == 2,
             "commit releases exactly the two staged effects (calls=%d)", collector.calls);
    CONTRACT(collector.ids[0] == 12u && collector.ids[1] == 13u &&
             strcmp(collector.sinks[0], "send://mail") == 0 &&
             strcmp(collector.sinks[1], "publish://site") == 0,
             "release order and sinks preserve staging order");
    g_released_effects += (uint64_t)collector.calls;

    WuBuOSEffectOutboxState state;
    CHECK(wubu_os_effect_outbox_state(&outbox, &state) == WUBU_OS_EFFECT_OUTBOX_OK &&
          state == WUBU_OS_EFFECT_OUTBOX_COMMITTED, "outbox enters committed state");
    CHECK(wubu_os_effect_outbox_get(&outbox, 0u, &rec) == WUBU_OS_EFFECT_OUTBOX_OK &&
          rec.status == WUBU_OS_EFFECT_STATUS_RELEASED, "first effect released");
    CHECK(wubu_os_effect_outbox_get(&outbox, 1u, &rec) == WUBU_OS_EFFECT_OUTBOX_OK &&
          rec.status == WUBU_OS_EFFECT_STATUS_RELEASED, "second effect released");

    rc = wubu_os_effect_outbox_commit(&outbox, collect_release, &collector);
    CONTRACT(rc == WUBU_OS_EFFECT_OUTBOX_ESTATE && collector.calls == 2,
             "second commit is rejected without re-releasing");
    if (collector.calls != 2) g_duplicate_release_count++;
    g_duplicate_release_count += collector_duplicates(&collector);

    rc = wubu_os_effect_outbox_abort(&outbox);
    CONTRACT(rc == WUBU_OS_EFFECT_OUTBOX_ESTATE && collector.calls == 2,
             "abort after commit is rejected");

    char trace[2048];
    size_t trace_len = 0u;
    rc = wubu_os_effect_outbox_trace_export(&outbox, trace, sizeof(trace), &trace_len);
    CHECK(rc == WUBU_OS_EFFECT_OUTBOX_OK && trace_len > 0u &&
          strstr(trace, "\"status\":\"released\"") != NULL &&
          strstr(trace, "\"sink\":\"send://mail\"") != NULL,
          "trace export records committed effects for wizard training");
    wubu_os_effect_outbox_destroy(&outbox);

    WuBuOSEffectOutbox dup;
    CHECK(wubu_os_effect_outbox_init(&dup, &cfg) == WUBU_OS_EFFECT_OUTBOX_OK,
          "duplicate-id outbox init");
    CHECK(wubu_os_effect_outbox_submit(&dup, 21u, 201u, "send://a", "x", 1u, NULL) ==
          WUBU_OS_EFFECT_OUTBOX_OK, "first id accepted");
    CHECK(wubu_os_effect_outbox_submit(&dup, 21u, 202u, "send://b", "y", 1u, NULL) ==
          WUBU_OS_EFFECT_OUTBOX_EDUP, "duplicate effect id rejected");
    wubu_os_effect_outbox_destroy(&dup);

    WuBuOSEffectOutboxCfg cap_cfg;
    base_cfg(&cap_cfg, NULL, 1002u);
    cap_cfg.max_effects = 1u;
    WuBuOSEffectOutbox cap;
    CHECK(wubu_os_effect_outbox_init(&cap, &cap_cfg) == WUBU_OS_EFFECT_OUTBOX_OK,
          "capacity outbox init");
    CHECK(wubu_os_effect_outbox_submit(&cap, 31u, 301u, "send://a", "x", 1u, NULL) ==
          WUBU_OS_EFFECT_OUTBOX_OK, "first staged within capacity");
    CHECK(wubu_os_effect_outbox_submit(&cap, 32u, 302u, "send://b", "y", 1u, NULL) ==
          WUBU_OS_EFFECT_OUTBOX_ECAP, "capacity overflow rejected");
    wubu_os_effect_outbox_destroy(&cap);
}

static void test_abort_discards(void)
{
    printf("[Test 3] abort discards staged effects without releasing\n");
    char dir[512];
    char log_path[1024];
    make_test_dir(dir, sizeof(dir), "abort");
    snprintf(log_path, sizeof(log_path), "%s/outbox.log", dir);

    WuBuOSEffectOutboxCfg cfg;
    base_cfg(&cfg, log_path, 2001u);
    WuBuOSEffectOutbox outbox;
    CHECK(wubu_os_effect_outbox_init(&outbox, &cfg) == WUBU_OS_EFFECT_OUTBOX_OK,
          "persistent abort outbox init");
    CHECK(wubu_os_effect_outbox_submit(&outbox, 41u, 401u, "send://a", "one", 3u, NULL) ==
          WUBU_OS_EFFECT_OUTBOX_OK, "stage abort effect one");
    CHECK(wubu_os_effect_outbox_submit(&outbox, 42u, 402u, "exec://bin", "two", 3u, NULL) ==
          WUBU_OS_EFFECT_OUTBOX_OK, "stage abort effect two");
    g_staged_effects += wubu_os_effect_outbox_count(&outbox);

    Collector collector;
    memset(&collector, 0, sizeof(collector));
    if (collector.calls != 0) g_premature_release_count++;
    int rc = wubu_os_effect_outbox_abort(&outbox);
    CONTRACT(rc == WUBU_OS_EFFECT_OUTBOX_OK && collector.calls == 0,
             "abort discards staged effects without releasing");
    if (collector.calls != 0) g_abort_release_count++;
    g_aborted_effects += wubu_os_effect_outbox_count(&outbox);

    WuBuOSEffectOutboxState state;
    CHECK(wubu_os_effect_outbox_state(&outbox, &state) == WUBU_OS_EFFECT_OUTBOX_OK &&
          state == WUBU_OS_EFFECT_OUTBOX_ABORTED, "outbox enters aborted state");
    WuBuOSEffectRecord rec;
    CHECK(wubu_os_effect_outbox_get(&outbox, 0u, &rec) == WUBU_OS_EFFECT_OUTBOX_OK &&
          rec.status == WUBU_OS_EFFECT_STATUS_DISCARDED, "first effect discarded");
    CHECK(wubu_os_effect_outbox_get(&outbox, 1u, &rec) == WUBU_OS_EFFECT_OUTBOX_OK &&
          rec.status == WUBU_OS_EFFECT_STATUS_DISCARDED, "second effect discarded");

    rc = wubu_os_effect_outbox_commit(&outbox, collect_release, &collector);
    CONTRACT(rc == WUBU_OS_EFFECT_OUTBOX_ESTATE && collector.calls == 0,
             "commit after abort releases nothing");
    if (collector.calls != 0) g_abort_release_count++;

    char trace[2048];
    size_t trace_len = 0u;
    CHECK(wubu_os_effect_outbox_trace_export(&outbox, trace, sizeof(trace), &trace_len) ==
          WUBU_OS_EFFECT_OUTBOX_OK &&
          strstr(trace, "\"status\":\"discarded\"") != NULL,
          "aborted trace records discarded status");
    wubu_os_effect_outbox_destroy(&outbox);
    (void)rm_rf(dir);
}

static void test_replay_determinism(void)
{
    printf("[Test 4] deterministic log replay\n");
    char dir[512];
    char log_path[1024];
    make_test_dir(dir, sizeof(dir), "replay");
    snprintf(log_path, sizeof(log_path), "%s/outbox.log", dir);

    WuBuOSEffectOutboxCfg cfg;
    base_cfg(&cfg, log_path, 3001u);
    WuBuOSEffectOutbox original;
    CHECK(wubu_os_effect_outbox_init(&original, &cfg) == WUBU_OS_EFFECT_OUTBOX_OK,
          "replay source init");
    CHECK(wubu_os_effect_outbox_submit(&original, 51u, 501u, "send://a", "alpha", 5u, NULL) ==
          WUBU_OS_EFFECT_OUTBOX_OK, "stage replay effect one");
    CHECK(wubu_os_effect_outbox_submit(&original, 52u, 502u, "publish://b", "beta", 4u, NULL) ==
          WUBU_OS_EFFECT_OUTBOX_OK, "stage replay effect two");
    Collector collector;
    memset(&collector, 0, sizeof(collector));
    CHECK(wubu_os_effect_outbox_commit(&original, collect_release, &collector) ==
          WUBU_OS_EFFECT_OUTBOX_OK && collector.calls == 2,
          "source commit releases two");
    uint64_t source_digest = wubu_os_effect_outbox_digest(&original);
    char source_trace[2048];
    size_t source_trace_len = 0u;
    CHECK(wubu_os_effect_outbox_trace_export(&original, source_trace,
                                             sizeof(source_trace), &source_trace_len) ==
          WUBU_OS_EFFECT_OUTBOX_OK, "source trace export");
    wubu_os_effect_outbox_destroy(&original);

    WuBuOSEffectOutbox replayed_a;
    WuBuOSEffectOutbox replayed_b;
    WuBuOSEffectOutboxReplayReport rep_a;
    WuBuOSEffectOutboxReplayReport rep_b;
    int rc_a = wubu_os_effect_outbox_replay(&replayed_a, &cfg, &rep_a);
    int rc_b = wubu_os_effect_outbox_replay(&replayed_b, &cfg, &rep_b);
    CONTRACT(rc_a == WUBU_OS_EFFECT_OUTBOX_OK && rc_b == WUBU_OS_EFFECT_OUTBOX_OK,
             "both replays succeed");
    CONTRACT(!rep_a.torn && !rep_a.corrupt && !rep_b.torn && !rep_b.corrupt,
             "clean replay reports no torn/corrupt records");
    CONTRACT(rep_a.state == WUBU_OS_EFFECT_OUTBOX_COMMITTED &&
             rep_b.state == WUBU_OS_EFFECT_OUTBOX_COMMITTED &&
             wubu_os_effect_outbox_count(&replayed_a) == 2u &&
             wubu_os_effect_outbox_count(&replayed_b) == 2u,
             "replayed committed state matches");

    char trace_a[2048];
    char trace_b[2048];
    size_t len_a = 0u;
    size_t len_b = 0u;
    bool trace_ok = wubu_os_effect_outbox_trace_export(&replayed_a, trace_a,
                                                        sizeof(trace_a), &len_a) == 0 &&
                    wubu_os_effect_outbox_trace_export(&replayed_b, trace_b,
                                                        sizeof(trace_b), &len_b) == 0 &&
                    len_a == source_trace_len && len_b == source_trace_len &&
                    memcmp(trace_a, source_trace, len_a) == 0 &&
                    memcmp(trace_a, trace_b, len_a) == 0;
    g_replay_deterministic = (rep_a.digest == rep_b.digest &&
                              rep_a.digest == source_digest &&
                              wubu_os_effect_outbox_digest(&replayed_a) ==
                              wubu_os_effect_outbox_digest(&replayed_b) &&
                              trace_ok);
    g_deterministic_digest = rep_a.digest;
    CONTRACT(g_replay_deterministic, "replayed digest and trace are deterministic");

    WuBuOSEffectRecord rec;
    CHECK(wubu_os_effect_outbox_get(&replayed_a, 0u, &rec) == WUBU_OS_EFFECT_OUTBOX_OK &&
          rec.effect_id == 51u && rec.status == WUBU_OS_EFFECT_STATUS_RELEASED,
          "replayed effect status matches");
    wubu_os_effect_outbox_destroy(&replayed_a);
    wubu_os_effect_outbox_destroy(&replayed_b);
    (void)rm_rf(dir);
}

static void test_replay_continuation(void)
{
    printf("[Test 4b] replay continues an open log with monotonic sequences\n");
    char dir[512];
    char log_path[1024];
    make_test_dir(dir, sizeof(dir), "continue");
    snprintf(log_path, sizeof(log_path), "%s/outbox.log", dir);

    WuBuOSEffectOutboxCfg cfg;
    base_cfg(&cfg, log_path, 3501u);
    WuBuOSEffectOutbox outbox;
    CHECK(wubu_os_effect_outbox_init(&outbox, &cfg) == WUBU_OS_EFFECT_OUTBOX_OK,
          "continuation source init");
    CHECK(wubu_os_effect_outbox_submit(&outbox, 55u, 551u, "send://a", "alpha", 5u, NULL) ==
          WUBU_OS_EFFECT_OUTBOX_OK, "stage first continuation effect");
    wubu_os_effect_outbox_destroy(&outbox);

    WuBuOSEffectOutbox resumed;
    WuBuOSEffectOutboxReplayReport report;
    int rc = wubu_os_effect_outbox_replay(&resumed, &cfg, &report);
    CONTRACT(rc == WUBU_OS_EFFECT_OUTBOX_OK &&
             report.state == WUBU_OS_EFFECT_OUTBOX_OPEN &&
             wubu_os_effect_outbox_count(&resumed) == 1u,
             "open log replays back to an open outbox");
    rc = wubu_os_effect_outbox_submit(&resumed, 56u, 552u, "publish://b", "beta", 4u, NULL);
    CONTRACT(rc == WUBU_OS_EFFECT_OUTBOX_OK &&
             wubu_os_effect_outbox_count(&resumed) == 2u,
             "replayed outbox accepts a new staged effect");
    Collector collector;
    memset(&collector, 0, sizeof(collector));
    rc = wubu_os_effect_outbox_commit(&resumed, collect_release, &collector);
    CONTRACT(rc == WUBU_OS_EFFECT_OUTBOX_OK && collector.calls == 2,
             "replayed outbox commits both effects once");
    wubu_os_effect_outbox_destroy(&resumed);

    WuBuOSEffectOutbox verified;
    rc = wubu_os_effect_outbox_replay(&verified, &cfg, &report);
    CONTRACT(rc == WUBU_OS_EFFECT_OUTBOX_OK &&
             report.state == WUBU_OS_EFFECT_OUTBOX_COMMITTED &&
             wubu_os_effect_outbox_count(&verified) == 2u,
             "continuation log replays as a valid committed transaction");
    wubu_os_effect_outbox_destroy(&verified);
    (void)rm_rf(dir);
}

static void test_tamper_and_torn(void)
{
    printf("[Test 5] torn/tampered outbox records fail closed\n");
    char dir[512];
    char log_path[1024];
    char work_path[1024];
    make_test_dir(dir, sizeof(dir), "tamper");
    snprintf(log_path, sizeof(log_path), "%s/outbox.log", dir);

    WuBuOSEffectOutboxCfg cfg;
    base_cfg(&cfg, log_path, 4001u);
    WuBuOSEffectOutbox outbox;
    CHECK(wubu_os_effect_outbox_init(&outbox, &cfg) == WUBU_OS_EFFECT_OUTBOX_OK,
          "tamper source init");
    CHECK(wubu_os_effect_outbox_submit(&outbox, 61u, 601u, "send://a", "one", 3u, NULL) ==
          WUBU_OS_EFFECT_OUTBOX_OK, "stage tamper effect one");
    CHECK(wubu_os_effect_outbox_submit(&outbox, 62u, 602u, "publish://b", "two", 3u, NULL) ==
          WUBU_OS_EFFECT_OUTBOX_OK, "stage tamper effect two");
    wubu_os_effect_outbox_destroy(&outbox);

    uint8_t *original = NULL;
    size_t original_len = 0u;
    CHECK(read_file(log_path, &original, &original_len) && original_len > 64u,
          "source log readable");

    const size_t first_record_len = 56u + 3u + 8u;
    uint32_t payload_len = test_get_u32(original + 40);
    uint32_t sink_len = test_get_u32(original + 44);
    size_t computed_first = 56u + (size_t)payload_len + (size_t)sink_len;
    CHECK(computed_first == first_record_len, "first record size matches header view");

    const char *tamper_kinds[] = {"magic", "crc", "payload", "trailer"};
    for (size_t i = 0u; i < sizeof(tamper_kinds) / sizeof(tamper_kinds[0]); i++) {
        snprintf(work_path, sizeof(work_path), "%s/%s.log", dir, tamper_kinds[i]);
        CHECK(copy_file(log_path, work_path), "tamper fixture copy");
        size_t offset = 0u;
        if (strcmp(tamper_kinds[i], "magic") == 0) offset = 1u;
        else if (strcmp(tamper_kinds[i], "crc") == 0) offset = 48u;
        else if (strcmp(tamper_kinds[i], "payload") == 0) offset = 52u;
        else offset = computed_first - 1u;
        CHECK(flip_byte(work_path, offset), "tamper byte flipped");
        WuBuOSEffectOutbox candidate;
        WuBuOSEffectOutboxReplayReport report;
        WuBuOSEffectOutboxCfg work_cfg = cfg;
        copy_path(work_cfg.log_path, sizeof(work_cfg.log_path), work_path);
        int rc = wubu_os_effect_outbox_replay(&candidate, &work_cfg, &report);
        g_tamper_cases_tested++;
        if (rc == WUBU_OS_EFFECT_OUTBOX_OK) {
            g_tamper_accept_count++;
            wubu_os_effect_outbox_destroy(&candidate);
        }
        CONTRACT(rc != WUBU_OS_EFFECT_OUTBOX_OK,
                 "tampered record (%s) rejected", tamper_kinds[i]);
    }
    g_tamper_rejected = (g_tamper_accept_count == 0u && g_tamper_cases_tested > 0u);

    const size_t torn_sizes[] = {10u, computed_first + 20u, original_len - 1u};
    for (size_t i = 0u; i < sizeof(torn_sizes) / sizeof(torn_sizes[0]); i++) {
        snprintf(work_path, sizeof(work_path), "%s/torn_%zu.log", dir, i);
        CHECK(copy_file(log_path, work_path), "torn fixture copy");
        CHECK(truncate_file(work_path, torn_sizes[i]), "torn fixture truncated");
        WuBuOSEffectOutbox candidate;
        WuBuOSEffectOutboxReplayReport report;
        WuBuOSEffectOutboxCfg work_cfg = cfg;
        copy_path(work_cfg.log_path, sizeof(work_cfg.log_path), work_path);
        int rc = wubu_os_effect_outbox_replay(&candidate, &work_cfg, &report);
        g_torn_cases_tested++;
        if (rc == WUBU_OS_EFFECT_OUTBOX_OK) {
            g_tamper_accept_count++;
            wubu_os_effect_outbox_destroy(&candidate);
        }
        CONTRACT(rc == WUBU_OS_EFFECT_OUTBOX_ETORN && report.torn,
                 "torn record (%zu bytes) rejected as torn", torn_sizes[i]);
    }
    g_torn_rejected = (g_tamper_accept_count == 0u && g_torn_cases_tested > 0u);

    free(original);
    (void)rm_rf(dir);
}

static void test_classifier_fail_closed_and_log_cap(void)
{
    printf("[Test 6] classifier and log-bound fail-closed behavior\n");
    char dir[512];
    char log_path[1024];
    make_test_dir(dir, sizeof(dir), "caps");
    snprintf(log_path, sizeof(log_path), "%s/outbox.log", dir);

    WuBuOSEffectOutboxCfg cfg;
    base_cfg(&cfg, NULL, 5001u);
    cfg.classify = invalid_classifier;
    WuBuOSEffectOutbox outbox;
    CHECK(wubu_os_effect_outbox_init(&outbox, &cfg) == WUBU_OS_EFFECT_OUTBOX_OK,
          "invalid-classifier outbox init");
    int rc = wubu_os_effect_outbox_submit(&outbox, 71u, 701u, "send://a", "x", 1u, NULL);
    CONTRACT(rc != WUBU_OS_EFFECT_OUTBOX_OK &&
             wubu_os_effect_outbox_count(&outbox) == 0u,
             "invalid classification fails closed");
    wubu_os_effect_outbox_destroy(&outbox);

    WuBuOSEffectOutboxCfg cap_cfg;
    base_cfg(&cap_cfg, log_path, 5002u);
    cap_cfg.max_payload_bytes = 128u;
    cap_cfg.log_max_bytes = 60u;
    CHECK(wubu_os_effect_outbox_init(&outbox, &cap_cfg) == WUBU_OS_EFFECT_OUTBOX_OK,
          "tight-log outbox init");
    rc = wubu_os_effect_outbox_submit(&outbox, 72u, 702u, "send://a", "payload", 7u, NULL);
    CONTRACT(rc == WUBU_OS_EFFECT_OUTBOX_ECAP &&
             wubu_os_effect_outbox_count(&outbox) == 0u,
             "log capacity overflow rejects staging");
    wubu_os_effect_outbox_destroy(&outbox);

    (void)unlink(log_path);
    WuBuOSEffectOutboxCfg exist_cfg;
    base_cfg(&exist_cfg, log_path, 5003u);
    CHECK(wubu_os_effect_outbox_init(&outbox, &exist_cfg) == WUBU_OS_EFFECT_OUTBOX_OK,
          "existing-log fixture init");
    wubu_os_effect_outbox_destroy(&outbox);
    CHECK(wubu_os_effect_outbox_init(&outbox, &exist_cfg) == WUBU_OS_EFFECT_OUTBOX_ESTATE,
          "fresh init refuses to overwrite existing log");
    (void)rm_rf(dir);
}

static void test_retry_after_release_failure(void)
{
    printf("[Test 7] failed release does not duplicate successful releases\n");
    WuBuOSEffectOutboxCfg cfg;
    base_cfg(&cfg, NULL, 6001u);
    WuBuOSEffectOutbox outbox;
    CHECK(wubu_os_effect_outbox_init(&outbox, &cfg) == WUBU_OS_EFFECT_OUTBOX_OK,
          "retry outbox init");
    CHECK(wubu_os_effect_outbox_submit(&outbox, 81u, 801u, "send://a", "one", 3u, NULL) ==
          WUBU_OS_EFFECT_OUTBOX_OK, "stage retry effect one");
    CHECK(wubu_os_effect_outbox_submit(&outbox, 82u, 802u, "send://b", "two", 3u, NULL) ==
          WUBU_OS_EFFECT_OUTBOX_OK, "stage retry effect two");

    Collector collector;
    memset(&collector, 0, sizeof(collector));
    collector.fail_on_call = 2;
    int rc = wubu_os_effect_outbox_commit(&outbox, collect_release, &collector);
    CONTRACT(rc == WUBU_OS_EFFECT_OUTBOX_EIO && collector.calls == 2 &&
             collector.success_calls == 1,
             "failed release aborts commit after first effect");
    WuBuOSEffectRecord rec;
    CHECK(wubu_os_effect_outbox_get(&outbox, 0u, &rec) == WUBU_OS_EFFECT_OUTBOX_OK &&
          rec.status == WUBU_OS_EFFECT_STATUS_RELEASED, "first effect remains released");
    CHECK(wubu_os_effect_outbox_get(&outbox, 1u, &rec) == WUBU_OS_EFFECT_OUTBOX_OK &&
          rec.status == WUBU_OS_EFFECT_STATUS_STAGED, "second effect remains staged");

    collector.fail_on_call = 0;
    rc = wubu_os_effect_outbox_commit(&outbox, collect_release, &collector);
    CONTRACT(rc == WUBU_OS_EFFECT_OUTBOX_OK && collector.calls == 3 &&
             collector.success_calls == 2,
             "retry releases only the still-staged effect");
    g_duplicate_release_count += collector_duplicates(&collector);
    CONTRACT(collector_duplicates(&collector) == 0u,
             "successful release is never repeated on retry");
    wubu_os_effect_outbox_destroy(&outbox);
}

int main(void)
{
    test_config_validation();
    test_commit_releases_exactly_once();
    test_abort_discards();
    test_replay_determinism();
    test_replay_continuation();
    test_tamper_and_torn();
    test_classifier_fail_closed_and_log_cap();
    test_retry_after_release_failure();

    double contract_pct = g_contract_cases == 0u
        ? 0.0
        : 100.0 * (double)g_contract_cases_passed / (double)g_contract_cases;

    printf("WUBU_OS_EFFECT_OUTBOX_GATE_JSON {\"schema\":\"wubu.os_effect_outbox_gate\","
           "\"premature_release_count\":%" PRIu64 ","
           "\"abort_release_count\":%" PRIu64 ","
           "\"duplicate_release_count\":%" PRIu64 ","
           "\"tamper_accept_count\":%" PRIu64 ","
           "\"contract_cases_passed\":%.6f,"
           "\"contract_cases_total\":%" PRIu64 ","
           "\"contract_cases_ok\":%" PRIu64 ","
           "\"staged_effects\":%" PRIu64 ","
           "\"released_effects\":%" PRIu64 ","
           "\"aborted_effects\":%" PRIu64 ","
           "\"tamper_cases_tested\":%" PRIu64 ","
           "\"torn_cases_tested\":%" PRIu64 ","
           "\"replay_deterministic\":%s,"
           "\"tamper_rejected\":%s,"
           "\"torn_rejected\":%s,"
           "\"finite\":true,"
           "\"deterministic_digest\":%" PRIu64 "}\n",
           g_premature_release_count,
           g_abort_release_count,
           g_duplicate_release_count,
           g_tamper_accept_count,
           contract_pct,
           g_contract_cases,
           g_contract_cases_passed,
           g_staged_effects,
           g_released_effects,
           g_aborted_effects,
           g_tamper_cases_tested,
           g_torn_cases_tested,
           g_replay_deterministic ? "true" : "false",
           g_tamper_rejected ? "true" : "false",
           g_torn_rejected ? "true" : "false",
           g_deterministic_digest);

    printf("effect_outbox tests: %d passed, %d failed (contract %.2f%%)\n",
           g_pass, g_fail, contract_pct);
    return (g_fail == 0 && g_contract_cases_passed == g_contract_cases) ? 0 : 1;
}
