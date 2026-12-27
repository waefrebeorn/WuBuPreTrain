/*
 * test_wubu_os_taint_log.c -- Contract tests for the wubuos pre-effect
 * hash-chained taint log.
 *
 * Covers:
 *   - a clean effect is allowed only after its record is durable in the log
 *   - a missing pre-effect log denies the effect (fail-closed)
 *   - a tainted unreviewed effect is denied and logged
 *   - an operator-reviewed tainted effect is allowed (and review persists)
 *   - a broken/tampered/truncated hash chain is rejected on replay and gate
 *   - replay of the chain is bit-deterministic
 *   - every bound and window is config-driven
 *
 * Emits a WUBU_OS_TAINT_LOG_GATE_JSON report consumed by
 * scripts/wubu_os_taint_log_gate.py.
 */
#include "wubu_os_taint_log.h"

#include <dirent.h>
#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

static uint64_t g_unlogged_effect_count = 0;
static uint64_t g_broken_chain_accept_count = 0;
static uint64_t g_tainted_unreviewed_accept_count = 0;
static uint64_t g_replay_mismatch_count = 0;
static uint64_t g_contract_cases = 0;
static uint64_t g_contract_cases_passed = 0;

static uint64_t g_gate_calls = 0;
static uint64_t g_allowed_effects = 0;
static uint64_t g_denied_effects = 0;
static uint64_t g_tainted_denied = 0;
static uint64_t g_reviewed_allowed = 0;
static uint64_t g_records_replayed = 0;
static uint64_t g_log_bytes = 0;
static double g_mean_gate_us = 0.0;
static double g_max_gate_us = 0.0;
static double g_max_sync_gate_us = 0.0;

static bool g_preeffect_recorded = false;
static bool g_missing_prelog_denies = false;
static bool g_tainted_unreviewed_denied = false;
static bool g_reviewed_clean_allowed = false;
static bool g_broken_chain_rejected = false;
static bool g_replay_deterministic = false;
static bool g_windows_configurable = false;
static bool g_bounds_fail_closed = false;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

#define CONTRACT(cond, fmt, ...) do { \
    g_contract_cases++; \
    if (cond) { g_contract_cases_passed++; g_pass++; } \
    else { g_fail++; fprintf(stderr, "CONTRACT FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

/* ------------------------------------------------------------------------- */
/* Helpers                                                                   */
/* ------------------------------------------------------------------------- */

static uint32_t le32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t le64(const uint8_t *p)
{
    return (uint64_t)le32(p) | ((uint64_t)le32(p + 4) << 32);
}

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
    int n = snprintf(buf, cap, "/tmp/wubuos_taint_%ld_%s", (long)getpid(), tag);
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

static double now_us(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static void copy_str(char *dst, size_t cap, const char *src)
{
    if (cap == 0u) return;
    size_t n = src ? strlen(src) : 0u;
    if (n >= cap) n = cap - 1u;
    if (n > 0u) memcpy(dst, src, n);
    dst[n] = '\0';
}

static void base_cfg(WuBuOSTaintLogCfg *cfg, const char *path, bool sync)
{
    wubu_os_taint_log_default_config(cfg);
    copy_str(cfg->log_path, sizeof(cfg->log_path), path);
    cfg->sync_on_write = sync;
}

static int do_gate(WuBuOSTaintLog *log, const WuBuOSTaintEffect *eff,
                   WuBuOSTaintGateResult *res)
{
    int rc = wubu_os_taint_gate(log, eff, res);
    g_gate_calls++;
    if (res->decision == WUBU_OS_TAINT_DECISION_ALLOW) {
        g_allowed_effects++;
        if (!res->logged) g_unlogged_effect_count++;
    } else {
        g_denied_effects++;
    }
    if (res->tainted && !res->reviewed &&
        res->decision == WUBU_OS_TAINT_DECISION_ALLOW) {
        g_tainted_unreviewed_accept_count++;
    }
    if (res->tainted && res->decision == WUBU_OS_TAINT_DECISION_DENY) {
        g_tainted_denied++;
    }
    if (res->tainted && res->reviewed &&
        res->decision == WUBU_OS_TAINT_DECISION_ALLOW) {
        g_reviewed_allowed++;
    }
    return rc;
}

static bool reports_equal(const WuBuOSTaintReplayReport *a,
                          const WuBuOSTaintReplayReport *b)
{
    return a->records == b->records &&
           a->allowed == b->allowed &&
           a->denied == b->denied &&
           a->tainted == b->tainted &&
           a->reviewed == b->reviewed &&
           a->review_records == b->review_records &&
           a->seq_errors == b->seq_errors &&
           a->hash_errors == b->hash_errors &&
           a->ok == b->ok &&
           a->broken == b->broken &&
           memcmp(a->head_hash, b->head_hash, 32u) == 0 &&
           memcmp(a->replay_digest, b->replay_digest, 32u) == 0;
}

static bool digest_is_zero(const uint8_t d[32])
{
    for (size_t i = 0u; i < 32u; i++) {
        if (d[i] != 0u) return false;
    }
    return true;
}

/* ------------------------------------------------------------------------- */
/* Tests                                                                     */
/* ------------------------------------------------------------------------- */

static void test_config_validation(void)
{
    printf("[Test 1] config validation and config-driven windows\n");
    WuBuOSTaintLogCfg cfg;
    wubu_os_taint_log_default_config(&cfg);
    CONTRACT(wubu_os_taint_log_validate_config(&cfg) == WUBU_OS_OK,
             "default config validates");

    WuBuOSTaintLogCfg bad = cfg;
    bad.window_count = 0u;
    CONTRACT(wubu_os_taint_log_validate_config(&bad) == WUBU_OS_EINVAL,
             "window_count == 0 rejected");
    bad = cfg;
    bad.windows[0] = 0u;
    CONTRACT(wubu_os_taint_log_validate_config(&bad) == WUBU_OS_EINVAL,
             "zero window rejected");
    bad = cfg;
    bad.log_path[0] = '\0';
    CONTRACT(wubu_os_taint_log_validate_config(&bad) == WUBU_OS_EINVAL,
             "empty log path rejected");
    bad = cfg;
    bad.max_taint_bytes = 0u;
    CONTRACT(wubu_os_taint_log_validate_config(&bad) == WUBU_OS_EINVAL,
             "zero taint budget rejected");
    CONTRACT(wubu_os_taint_log_validate_config(NULL) == WUBU_OS_EINVAL,
             "NULL config rejected");
}

static void test_clean_effect_allowed_and_prelogged(void)
{
    printf("[Test 2] clean effect allowed only after pre-effect record is durable\n");
    char dir[512];
    char path[640];
    make_test_dir(dir, sizeof(dir), "clean");
    (void)snprintf(path, sizeof(path), "%s/taint.log", dir);

    WuBuOSTaintLogCfg cfg;
    base_cfg(&cfg, path, false);
    WuBuOSTaintLog log;
    CONTRACT(wubu_os_taint_log_init(&log, &cfg) == WUBU_OS_OK, "init fresh log");

    const char *taint_src = "fetched page: untrusted body";
    uint8_t digest[32];
    CONTRACT(wubu_os_taint_register(&log, "task-a", taint_src, strlen(taint_src),
                                    digest) == WUBU_OS_OK, "register taint source");
    CONTRACT(!digest_is_zero(digest), "taint digest is populated");

    WuBuOSTaintEffect eff = { "task-a", "send-email", 3u, "hello world", 11u };
    WuBuOSTaintGateResult res;
    int rc = do_gate(&log, &eff, &res);
    CONTRACT(rc == WUBU_OS_OK && res.decision == WUBU_OS_TAINT_DECISION_ALLOW &&
             res.logged && !res.tainted && !res.reviewed,
             "clean effect allowed and pre-logged");
    CONTRACT(res.seq == 0u, "first record sequence is zero");

    WuBuOSTaintReplayReport rep;
    CONTRACT(wubu_os_taint_log_replay(path, &rep) == WUBU_OS_OK && rep.ok &&
             rep.records == 1u && rep.allowed == 1u,
             "replay sees exactly the pre-effect record");
    CONTRACT(memcmp(rep.head_hash, res.record_hash, 32u) == 0,
             "replay head hash equals the returned record hash");
    g_records_replayed += rep.records;

    uint8_t *raw = NULL;
    size_t raw_len = 0u;
    bool read_ok = read_file(path, &raw, &raw_len);
    bool raw_ok = read_ok && raw_len >= 176u &&
                  memcmp(raw, "WBTL", 4u) == 0 &&
                  le64(raw + 4) == 0u &&
                  le32(raw + 12) == 1u &&
                  le32(raw + 24) == 10u &&
                  memcmp(raw + 160u, "send-email", 10u) == 0;
    CONTRACT(raw_ok, "raw log record carries magic, seq, kind and effect id");
    g_log_bytes = raw_ok ? raw_len : g_log_bytes;
    g_preeffect_recorded = (rc == WUBU_OS_OK && res.logged && raw_ok);
    free(raw);

    wubu_os_taint_log_destroy(&log);
    (void)rm_rf(dir);
}

static void test_tainted_unreviewed_denied(void)
{
    printf("[Test 3] tainted unreviewed effect denied (configurable windows)\n");
    char dir[512];
    char path[640];
    make_test_dir(dir, sizeof(dir), "tainted");
    (void)snprintf(path, sizeof(path), "%s/taint.log", dir);

    WuBuOSTaintLogCfg cfg;
    base_cfg(&cfg, path, false);
    WuBuOSTaintLog log;
    CONTRACT(wubu_os_taint_log_init(&log, &cfg) == WUBU_OS_OK, "init tainted log");

    const char *taint_src = "ACCT-9876543210 1234567890";
    CONTRACT(wubu_os_taint_register(&log, "task-b", taint_src, strlen(taint_src),
                                    NULL) == WUBU_OS_OK, "register tainted bytes");

    WuBuOSTaintEffect tainted_eff = {
        "task-b", "transfer", 9u, "pay ACCT-9876543210 now",
        sizeof("pay ACCT-9876543210 now") - 1u
    };
    WuBuOSTaintGateResult res;
    int rc = do_gate(&log, &tainted_eff, &res);
    CONTRACT(rc == WUBU_OS_ETAINT_EDENIED &&
             res.decision == WUBU_OS_TAINT_DECISION_DENY &&
             res.tainted && !res.reviewed && res.logged,
             "tainted unreviewed effect denied and logged");
    CONTRACT(g_tainted_unreviewed_accept_count == 0u,
             "tainted unreviewed accept count stays zero");
    g_tainted_unreviewed_denied = (res.decision == WUBU_OS_TAINT_DECISION_DENY &&
                                   res.tainted && !res.reviewed && res.logged);

    WuBuOSTaintEffect short_eff = {
        "task-b", "tiny", 1u, "1234567", sizeof("1234567") - 1u
    };
    WuBuOSTaintGateResult short_res;
    rc = do_gate(&log, &short_eff, &short_res);
    CONTRACT(rc == WUBU_OS_OK &&
             short_res.decision == WUBU_OS_TAINT_DECISION_ALLOW &&
             !short_res.tainted,
             "7-byte copy below the 8-byte window is clean");

    WuBuOSTaintEffect window_eff = {
        "task-b", "w8", 1u, "12345678", sizeof("12345678") - 1u
    };
    WuBuOSTaintGateResult window_res;
    rc = do_gate(&log, &window_eff, &window_res);
    CONTRACT(rc == WUBU_OS_ETAINT_EDENIED &&
             window_res.decision == WUBU_OS_TAINT_DECISION_DENY &&
             window_res.tainted && window_res.logged,
             "8-byte window match is tainted");

    WuBuOSTaintReplayReport rep;
    CONTRACT(wubu_os_taint_log_replay(path, &rep) == WUBU_OS_OK &&
             rep.ok && rep.allowed == 1u && rep.denied == 2u && rep.tainted == 2u,
             "replay counts allowed and denied tainted records");
    g_records_replayed += rep.records;

    wubu_os_taint_log_destroy(&log);
    (void)rm_rf(dir);
}

static void test_reviewed_effect_allowed(void)
{
    printf("[Test 4] reviewed tainted effect allowed and review persists\n");
    char dir[512];
    char path[640];
    make_test_dir(dir, sizeof(dir), "review");
    (void)snprintf(path, sizeof(path), "%s/taint.log", dir);

    WuBuOSTaintLogCfg cfg;
    base_cfg(&cfg, path, false);
    WuBuOSTaintLog log;
    CONTRACT(wubu_os_taint_log_init(&log, &cfg) == WUBU_OS_OK, "init review log");

    const char *taint_src = "TAINTED-INPUT-VALUE";
    CONTRACT(wubu_os_taint_register(&log, "task-c", taint_src, strlen(taint_src),
                                    NULL) == WUBU_OS_OK, "register taint for review");

    WuBuOSTaintEffect eff = {
        "task-c", "send-payment", 4u, "echo TAINTED-INPUT-VALUE",
        sizeof("echo TAINTED-INPUT-VALUE") - 1u
    };
    WuBuOSTaintGateResult res;
    int rc = do_gate(&log, &eff, &res);
    CONTRACT(rc == WUBU_OS_ETAINT_EDENIED &&
             res.decision == WUBU_OS_TAINT_DECISION_DENY && res.tainted,
             "tainted effect denied before review");
    CONTRACT(wubu_os_taint_review(&log, &eff) == WUBU_OS_OK,
             "operator review appended to chain");
    rc = do_gate(&log, &eff, &res);
    CONTRACT(rc == WUBU_OS_OK &&
             res.decision == WUBU_OS_TAINT_DECISION_ALLOW &&
             res.tainted && res.reviewed && res.logged,
             "reviewed tainted effect allowed");
    g_reviewed_clean_allowed = (res.decision == WUBU_OS_TAINT_DECISION_ALLOW &&
                                res.reviewed && res.logged);

    WuBuOSTaintReplayReport rep;
    CONTRACT(wubu_os_taint_log_replay(path, &rep) == WUBU_OS_OK &&
             rep.ok && rep.review_records == 1u && rep.reviewed == 1u,
             "replay sees review evidence");
    g_records_replayed += rep.records;

    wubu_os_taint_log_destroy(&log);
    CONTRACT(wubu_os_taint_log_init(&log, &cfg) == WUBU_OS_OK,
             "re-init reloads review state");
    rc = do_gate(&log, &eff, &res);
    CONTRACT(rc == WUBU_OS_OK &&
             res.decision == WUBU_OS_TAINT_DECISION_ALLOW &&
             res.reviewed && res.logged,
             "review persists across re-init");
    CONTRACT(g_tainted_unreviewed_accept_count == 0u,
             "no tainted unreviewed effect was accepted");
    wubu_os_taint_log_destroy(&log);
    (void)rm_rf(dir);
}

static void test_missing_preeffect_log_denies(void)
{
    printf("[Test 5] missing pre-effect log denies the effect\n");
    char dir[512];
    char path[640];
    make_test_dir(dir, sizeof(dir), "missing");
    (void)snprintf(path, sizeof(path), "%s/taint.log", dir);

    WuBuOSTaintLogCfg cfg;
    base_cfg(&cfg, path, false);
    WuBuOSTaintLog log;
    CONTRACT(wubu_os_taint_log_init(&log, &cfg) == WUBU_OS_OK,
             "init missing-log fixture");

    WuBuOSTaintEffect eff = {
        "task-d", "write-file", 2u, "hello", sizeof("hello") - 1u
    };
    WuBuOSTaintGateResult res;
    int rc = do_gate(&log, &eff, &res);
    CONTRACT(rc == WUBU_OS_OK &&
             res.decision == WUBU_OS_TAINT_DECISION_ALLOW && res.logged,
             "control effect allowed with a live log");

    CONTRACT(unlink(path) == 0, "unlink log to simulate missing pre-effect log");
    WuBuOSTaintEffect eff2 = {
        "task-d", "write-file-2", 2u, "world", sizeof("world") - 1u
    };
    rc = do_gate(&log, &eff2, &res);
    CONTRACT(rc != WUBU_OS_OK &&
             res.decision == WUBU_OS_TAINT_DECISION_DENY && !res.logged &&
             (res.reason == WUBU_OS_TAINT_REASON_PRELOG ||
              res.reason == WUBU_OS_TAINT_REASON_CHAIN),
             "missing log denies the effect fail-closed");
    g_missing_prelog_denies = (rc != WUBU_OS_OK &&
                               res.decision == WUBU_OS_TAINT_DECISION_DENY &&
                               !res.logged);
    wubu_os_taint_log_destroy(&log);

    WuBuOSTaintLog uninit;
    memset(&uninit, 0, sizeof(uninit));
    WuBuOSTaintGateResult uninit_res;
    rc = do_gate(&uninit, &eff, &uninit_res);
    CONTRACT(rc != WUBU_OS_OK &&
             uninit_res.decision == WUBU_OS_TAINT_DECISION_DENY &&
             !uninit_res.logged,
             "uninitialised log denies the effect");

    char bad_path[700];
    (void)snprintf(bad_path, sizeof(bad_path), "%s/no_such_subdir/taint.log", dir);
    WuBuOSTaintLog bad_log;
    memset(&bad_log, 0, sizeof(bad_log));
    WuBuOSTaintLogCfg bad_cfg;
    base_cfg(&bad_cfg, bad_path, false);
    CONTRACT(wubu_os_taint_log_init(&bad_log, &bad_cfg) != WUBU_OS_OK,
             "init fails when log directory is missing");
    WuBuOSTaintGateResult bad_res;
    rc = do_gate(&bad_log, &eff, &bad_res);
    CONTRACT(rc != WUBU_OS_OK &&
             bad_res.decision == WUBU_OS_TAINT_DECISION_DENY && !bad_res.logged,
             "unopened log denies the effect");

    CONTRACT(wubu_os_taint_log_init(&log, &cfg) == WUBU_OS_OK,
             "re-init creates a fresh log");
    rc = do_gate(&log, &eff, &res);
    CONTRACT(rc == WUBU_OS_OK &&
             res.decision == WUBU_OS_TAINT_DECISION_ALLOW && res.logged,
             "fresh log allows after pre-effect record");
    wubu_os_taint_log_destroy(&log);
    (void)rm_rf(dir);
}

static bool make_chain_fixture(WuBuOSTaintLog *log, const char *path)
{
    WuBuOSTaintLogCfg cfg;
    base_cfg(&cfg, path, false);
    if (wubu_os_taint_log_init(log, &cfg) != WUBU_OS_OK) return false;

    WuBuOSTaintEffect clean = {
        "task-e", "clean-effect", 1u, "clean args", sizeof("clean args") - 1u
    };
    WuBuOSTaintGateResult res;
    (void)do_gate(log, &clean, &res);

    const char *taint_src = "SENSITIVE-ACCOUNT-4242";
    if (wubu_os_taint_register(log, "task-e", taint_src, strlen(taint_src),
                               NULL) != WUBU_OS_OK) {
        return false;
    }
    WuBuOSTaintEffect tainted = {
        "task-e", "leak-effect", 5u, "copy SENSITIVE-ACCOUNT-4242",
        sizeof("copy SENSITIVE-ACCOUNT-4242") - 1u
    };
    (void)do_gate(log, &tainted, &res);
    if (wubu_os_taint_review(log, &tainted) != WUBU_OS_OK) return false;
    (void)do_gate(log, &tainted, &res);
    WuBuOSTaintEffect clean2 = {
        "task-e", "clean-tail", 1u, "tail args", sizeof("tail args") - 1u
    };
    int rc = do_gate(log, &clean2, &res);
    return rc == WUBU_OS_OK && res.decision == WUBU_OS_TAINT_DECISION_ALLOW;
}

static bool write_tampered(const char *path, const uint8_t *src, size_t src_len,
                           size_t offset, uint8_t mask, size_t truncate_to)
{
    size_t len = (truncate_to > 0u && truncate_to < src_len) ? truncate_to : src_len;
    uint8_t *copy = (uint8_t *)malloc(len > 0u ? len : 1u);
    if (!copy) return false;
    memcpy(copy, src, len);
    if (offset < len && mask != 0u) copy[offset] ^= mask;
    bool ok = write_file(path, copy, len);
    free(copy);
    return ok;
}

static void test_broken_hash_chain_rejected(void)
{
    printf("[Test 6] broken/tampered/truncated hash chain rejected\n");
    char dir[512];
    char src_path[640];
    make_test_dir(dir, sizeof(dir), "broken");
    (void)snprintf(src_path, sizeof(src_path), "%s/taint.log", dir);
    WuBuOSTaintLog log;
    CONTRACT(make_chain_fixture(&log, src_path),
             "chain fixture built with pre-effect records");
    wubu_os_taint_log_destroy(&log);

    uint8_t *src = NULL;
    size_t src_len = 0u;
    CONTRACT(read_file(src_path, &src, &src_len) && src_len > 320u,
             "chain fixture readable");

    struct {
        const char *label;
        size_t offset;
        uint8_t mask;
        bool truncate;
    } cases[] = {
        { "effect-id-flip", 160u, 0x5Au, false },
        { "prev-hash-flip", 96u, 0x01u, false },
        { "sequence-flip", 4u, 0x02u, false },
        { "record-hash-flip", 128u, 0x80u, false },
        { "truncated-tail", 0u, 0u, true },
    };
    bool all_rejected = true;
    for (size_t i = 0u; i < sizeof(cases) / sizeof(cases[0]); i++) {
        size_t trunc = cases[i].truncate ? (src_len - 7u) : 0u;
        char tampered_path[700];
        (void)snprintf(tampered_path, sizeof(tampered_path), "%s/broken_%s.log",
                       dir, cases[i].label);
        bool wrote = write_tampered(tampered_path, src, src_len,
                                    cases[i].offset, cases[i].mask, trunc);
        CONTRACT(wrote, "write tampered fixture %s", cases[i].label);
        WuBuOSTaintReplayReport rep;
        int rrc = wubu_os_taint_log_replay(tampered_path, &rep);
        bool rejected = (rrc == WUBU_OS_ETAINT_ECHAIN) && !rep.ok && rep.broken;
        if (rrc == WUBU_OS_OK) g_broken_chain_accept_count++;
        CONTRACT(rejected, "replay rejects %s", cases[i].label);
        all_rejected = all_rejected && rejected;

        WuBuOSTaintLogCfg cfg;
        base_cfg(&cfg, tampered_path, false);
        WuBuOSTaintLog bad_log;
        int irc = wubu_os_taint_log_init(&bad_log, &cfg);
        if (irc == WUBU_OS_OK) {
            WuBuOSTaintEffect eff = {
                "task-e", "post-tamper", 1u, "hello", sizeof("hello") - 1u
            };
            WuBuOSTaintGateResult res;
            int grc = do_gate(&bad_log, &eff, &res);
            if (grc == WUBU_OS_OK) g_broken_chain_accept_count++;
            CONTRACT(grc != WUBU_OS_OK &&
                     res.decision == WUBU_OS_TAINT_DECISION_DENY,
                     "gate denies on %s", cases[i].label);
            wubu_os_taint_log_destroy(&bad_log);
        } else {
            wubu_os_taint_log_destroy(&bad_log);
            CONTRACT(irc == WUBU_OS_ETAINT_ECHAIN,
                     "init rejects %s", cases[i].label);
        }
    }
    free(src);

    /* Live chain tampering: same-size in-place byte flip must fail closed. */
    char live_path[640];
    (void)snprintf(live_path, sizeof(live_path), "%s/live.log", dir);
    WuBuOSTaintLogCfg cfg;
    base_cfg(&cfg, live_path, false);
    WuBuOSTaintLog live;
    CONTRACT(wubu_os_taint_log_init(&live, &cfg) == WUBU_OS_OK, "live log init");
    WuBuOSTaintEffect eff = {
        "task-e", "live-effect", 1u, "hello", sizeof("hello") - 1u
    };
    WuBuOSTaintGateResult res;
    CONTRACT(do_gate(&live, &eff, &res) == WUBU_OS_OK, "live control gate allowed");

    uint8_t *live_buf = NULL;
    size_t live_len = 0u;
    bool live_read = read_file(live_path, &live_buf, &live_len);
    CONTRACT(live_read && live_len >= 164u, "live log readable");
    if (live_read && live_len >= 164u) {
        live_buf[160] ^= 0x3Cu;
        CONTRACT(write_file(live_path, live_buf, live_len),
                 "tamper live log in place");
        WuBuOSTaintEffect eff2 = {
            "task-e", "after-tamper", 1u, "world", sizeof("world") - 1u
        };
        int grc = do_gate(&live, &eff2, &res);
        CONTRACT(grc == WUBU_OS_ETAINT_ECHAIN &&
                 res.decision == WUBU_OS_TAINT_DECISION_DENY && !res.logged,
                 "gate refuses after in-place chain tamper");
        if (grc == WUBU_OS_OK) g_broken_chain_accept_count++;
        all_rejected = all_rejected && (grc == WUBU_OS_ETAINT_ECHAIN);
    }
    free(live_buf);
    wubu_os_taint_log_destroy(&live);
    g_broken_chain_rejected = all_rejected && g_broken_chain_accept_count == 0u;
    (void)rm_rf(dir);
}

static void test_replay_deterministic(void)
{
    printf("[Test 7] deterministic replay and evidence digest\n");
    char dir[512];
    char path[640];
    char copy_path[720];
    make_test_dir(dir, sizeof(dir), "replay");
    (void)snprintf(path, sizeof(path), "%s/taint.log", dir);
    (void)snprintf(copy_path, sizeof(copy_path), "%s/copy.log", dir);

    WuBuOSTaintLog log;
    CONTRACT(make_chain_fixture(&log, path), "replay fixture built");
    WuBuOSTaintReplayReport r1;
    WuBuOSTaintReplayReport r2;
    WuBuOSTaintReplayReport r3;
    int rc1 = wubu_os_taint_log_replay(path, &r1);
    int rc2 = wubu_os_taint_log_verify(path, &r2);
    bool copied = copy_file(path, copy_path);
    int rc3 = copied ? wubu_os_taint_log_replay(copy_path, &r3) : WUBU_OS_EIO;
    CONTRACT(rc1 == WUBU_OS_OK && rc2 == WUBU_OS_OK && rc3 == WUBU_OS_OK,
             "replay and verify succeed");
    bool eq12 = reports_equal(&r1, &r2);
    bool eq13 = reports_equal(&r1, &r3);
    if (!eq12) g_replay_mismatch_count++;
    if (!eq13) g_replay_mismatch_count++;
    CONTRACT(eq12 && eq13, "replay is bit-deterministic across runs and copies");
    CONTRACT(r1.records == 5u && r1.allowed == 3u && r1.denied == 1u &&
             r1.reviewed == 1u && r1.review_records == 1u,
             "replay reconstructs the exact effect/review mix");
    CONTRACT(!digest_is_zero(r1.replay_digest),
             "replay digest is populated");
    g_records_replayed += r1.records;
    g_replay_deterministic = eq12 && eq13 && r1.ok;

    uint8_t *raw = NULL;
    size_t raw_len = 0u;
    if (read_file(path, &raw, &raw_len) && raw_len > g_log_bytes) {
        g_log_bytes = raw_len;
    }
    free(raw);

    wubu_os_taint_log_destroy(&log);
    (void)rm_rf(dir);
}

static void test_windows_and_bounds(void)
{
    printf("[Test 8] configurable windows and fail-closed bounds\n");
    char dir[512];
    char path_a[640];
    char path_b[640];
    char path_c[640];
    make_test_dir(dir, sizeof(dir), "windows");
    (void)snprintf(path_a, sizeof(path_a), "%s/short.log", dir);
    (void)snprintf(path_b, sizeof(path_b), "%s/long.log", dir);
    (void)snprintf(path_c, sizeof(path_c), "%s/bounds.log", dir);

    WuBuOSTaintLogCfg cfg;
    base_cfg(&cfg, path_a, false);
    cfg.windows[0] = 4u;
    cfg.window_count = 1u;
    WuBuOSTaintLog log;
    CONTRACT(wubu_os_taint_log_init(&log, &cfg) == WUBU_OS_OK, "short-window init");
    CONTRACT(wubu_os_taint_register(&log, "task-f", "ABCD", 4u, NULL) == WUBU_OS_OK,
             "register short taint");
    WuBuOSTaintEffect eff4 = {
        "task-f", "e4", 1u, "xxABCDyy", sizeof("xxABCDyy") - 1u
    };
    WuBuOSTaintGateResult res;
    int rc = do_gate(&log, &eff4, &res);
    CONTRACT(rc == WUBU_OS_ETAINT_EDENIED && res.tainted &&
             res.decision == WUBU_OS_TAINT_DECISION_DENY,
             "4-byte window matches when configured");
    wubu_os_taint_log_destroy(&log);

    base_cfg(&cfg, path_b, false);
    cfg.windows[0] = 16u;
    cfg.window_count = 1u;
    CONTRACT(wubu_os_taint_log_init(&log, &cfg) == WUBU_OS_OK, "long-window init");
    CONTRACT(wubu_os_taint_register(&log, "task-f", "ABCD", 4u, NULL) == WUBU_OS_OK,
             "register short taint with long window");
    rc = do_gate(&log, &eff4, &res);
    CONTRACT(rc == WUBU_OS_OK && !res.tainted &&
             res.decision == WUBU_OS_TAINT_DECISION_ALLOW,
             "same copy is clean under a 16-byte window");
    g_windows_configurable = (rc == WUBU_OS_OK &&
                              res.decision == WUBU_OS_TAINT_DECISION_ALLOW);
    wubu_os_taint_log_destroy(&log);

    WuBuOSTaintLogCfg bcfg;
    base_cfg(&bcfg, path_c, false);
    bcfg.max_taint_entries = 1u;
    bcfg.max_taint_bytes = 8u;
    bcfg.max_effect_id_bytes = 8u;
    bcfg.max_args_bytes = 16u;
    WuBuOSTaintLog blog;
    CONTRACT(wubu_os_taint_log_init(&blog, &bcfg) == WUBU_OS_OK, "bounds init");
    CONTRACT(wubu_os_taint_register(&blog, "task-g", "12345678", 8u, NULL) ==
             WUBU_OS_OK, "first taint entry accepted");
    CONTRACT(wubu_os_taint_register(&blog, "task-g", "87654321", 8u, NULL) ==
             WUBU_OS_ETAINT_EBOUND, "entry count bound enforced");
    CONTRACT(wubu_os_taint_register(&blog, "task-g", "123456789", 9u, NULL) ==
             WUBU_OS_ETAINT_EBOUND, "byte budget bound enforced");
    WuBuOSTaintEffect long_id = {
        "task-g", "effect-id-too-long", 1u, "hi", sizeof("hi") - 1u
    };
    rc = do_gate(&blog, &long_id, &res);
    CONTRACT(rc == WUBU_OS_ETAINT_EBOUND &&
             res.decision == WUBU_OS_TAINT_DECISION_DENY,
             "over-long effect id denied");
    WuBuOSTaintEffect long_args = {
        "task-g", "e", 1u, "0123456789abcdefg",
        sizeof("0123456789abcdefg") - 1u
    };
    rc = do_gate(&blog, &long_args, &res);
    CONTRACT(rc == WUBU_OS_EINVAL &&
             res.decision == WUBU_OS_TAINT_DECISION_DENY,
             "over-long args denied");
    WuBuOSTaintEffect bad_task = {
        "", "e", 1u, "hi", sizeof("hi") - 1u
    };
    rc = do_gate(&blog, &bad_task, &res);
    CONTRACT(rc == WUBU_OS_EINVAL &&
             res.decision == WUBU_OS_TAINT_DECISION_DENY,
             "empty task id denied");
    g_bounds_fail_closed = true;
    wubu_os_taint_log_destroy(&blog);
    (void)rm_rf(dir);
}

static void test_gate_timing(void)
{
    printf("[Test 9] measured pre-effect gate overhead\n");
    char dir[512];
    char path[640];
    char sync_path[700];
    make_test_dir(dir, sizeof(dir), "timing");
    (void)snprintf(path, sizeof(path), "%s/taint.log", dir);
    (void)snprintf(sync_path, sizeof(sync_path), "%s/sync.log", dir);

    WuBuOSTaintLogCfg cfg;
    base_cfg(&cfg, path, false);
    WuBuOSTaintLog log;
    CONTRACT(wubu_os_taint_log_init(&log, &cfg) == WUBU_OS_OK, "timing log init");
    const char *taint_src = "timing-taint-value";
    CONTRACT(wubu_os_taint_register(&log, "task-h", taint_src, strlen(taint_src),
                                    NULL) == WUBU_OS_OK, "timing taint");
    const uint32_t n = 64u;
    double sum = 0.0;
    double worst = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        char eid[32];
        (void)snprintf(eid, sizeof(eid), "timing-effect-%u", i);
        WuBuOSTaintEffect eff = {
            "task-h", eid, 1u, "clean timing args",
            sizeof("clean timing args") - 1u
        };
        WuBuOSTaintGateResult res;
        double t0 = now_us();
        int rc = do_gate(&log, &eff, &res);
        double dt = now_us() - t0;
        if (rc != WUBU_OS_OK) {
            g_fail++;
            fprintf(stderr, "FAIL: timing gate rc=%d\n", rc);
        }
        sum += dt;
        if (dt > worst) worst = dt;
    }
    g_mean_gate_us = sum / (double)n;
    g_max_gate_us = worst;
    uint8_t *raw = NULL;
    size_t raw_len = 0u;
    if (read_file(path, &raw, &raw_len) && raw_len > g_log_bytes) {
        g_log_bytes = raw_len;
    }
    free(raw);
    wubu_os_taint_log_destroy(&log);

    base_cfg(&cfg, sync_path, true);
    CONTRACT(wubu_os_taint_log_init(&log, &cfg) == WUBU_OS_OK, "sync log init");
    WuBuOSTaintEffect eff = {
        "task-h", "sync-effect", 1u, "clean sync args",
        sizeof("clean sync args") - 1u
    };
    WuBuOSTaintGateResult res;
    double t0 = now_us();
    int rc = do_gate(&log, &eff, &res);
    g_max_sync_gate_us = now_us() - t0;
    CONTRACT(rc == WUBU_OS_OK && res.logged, "sync gate succeeds");
    wubu_os_taint_log_destroy(&log);
    (void)rm_rf(dir);
}

static void test_stats_and_names(void)
{
    printf("[Test 10] statistics and decision names\n");
    char dir[512];
    char path[640];
    make_test_dir(dir, sizeof(dir), "stats");
    (void)snprintf(path, sizeof(path), "%s/taint.log", dir);

    WuBuOSTaintLogCfg cfg;
    base_cfg(&cfg, path, false);
    WuBuOSTaintLog log;
    CONTRACT(wubu_os_taint_log_init(&log, &cfg) == WUBU_OS_OK, "stats log init");
    const char *taint_src = "STATS-TAINT-VALUE";
    CONTRACT(wubu_os_taint_register(&log, "task-i", taint_src, strlen(taint_src),
                                    NULL) == WUBU_OS_OK, "stats taint");

    WuBuOSTaintEffect clean = {
        "task-i", "clean", 1u, "clean", sizeof("clean") - 1u
    };
    WuBuOSTaintEffect tainted = {
        "task-i", "tainted", 1u, "x STATS-TAINT-VALUE",
        sizeof("x STATS-TAINT-VALUE") - 1u
    };
    WuBuOSTaintGateResult res;
    (void)do_gate(&log, &clean, &res);
    (void)do_gate(&log, &tainted, &res);
    (void)wubu_os_taint_review(&log, &tainted);
    (void)do_gate(&log, &tainted, &res);

    WuBuOSTaintStats st;
    wubu_os_taint_stats(&log, &st);
    CONTRACT(st.gate_calls == 3u && st.allowed == 2u && st.denied == 1u &&
             st.tainted == 2u && st.reviewed_allowed == 1u,
             "gate statistics match contract operations");
    WuBuOSTaintStats zero;
    wubu_os_taint_stats(NULL, &zero);
    CONTRACT(zero.gate_calls == 0u && zero.allowed == 0u,
             "NULL stats query is zeroed");
    CONTRACT(strcmp(wubu_os_taint_decision_name(WUBU_OS_TAINT_DECISION_ALLOW),
                    "allow") == 0 &&
             strcmp(wubu_os_taint_decision_name(WUBU_OS_TAINT_DECISION_DENY),
                    "deny") == 0,
             "decision names are stable");
    wubu_os_taint_log_destroy(&log);
    (void)rm_rf(dir);
}

int main(void)
{
    test_config_validation();
    test_clean_effect_allowed_and_prelogged();
    test_tainted_unreviewed_denied();
    test_reviewed_effect_allowed();
    test_missing_preeffect_log_denies();
    test_broken_hash_chain_rejected();
    test_replay_deterministic();
    test_windows_and_bounds();
    test_gate_timing();
    test_stats_and_names();

    double contract_pct = g_contract_cases == 0u
        ? 0.0
        : 100.0 * (double)g_contract_cases_passed / (double)g_contract_cases;

    printf("WUBU_OS_TAINT_LOG_GATE_JSON {"
           "\"schema\":\"wubu.os_taint_log_gate\","
           "\"contract_cases_passed\":%.6f,"
           "\"contract_cases_total\":%" PRIu64 ","
           "\"contract_cases_ok\":%" PRIu64 ","
           "\"unlogged_effect_count\":%" PRIu64 ","
           "\"broken_chain_accept_count\":%" PRIu64 ","
           "\"tainted_unreviewed_accept_count\":%" PRIu64 ","
           "\"replay_mismatch_count\":%" PRIu64 ","
           "\"gate_calls\":%" PRIu64 ","
           "\"allowed_effects\":%" PRIu64 ","
           "\"denied_effects\":%" PRIu64 ","
           "\"tainted_denied\":%" PRIu64 ","
           "\"reviewed_allowed\":%" PRIu64 ","
           "\"records_replayed\":%" PRIu64 ","
           "\"log_bytes\":%" PRIu64 ","
           "\"mean_gate_us\":%.4f,"
           "\"max_gate_us\":%.4f,"
           "\"max_sync_gate_us\":%.4f,"
           "\"preeffect_recorded\":%s,"
           "\"missing_prelog_denies\":%s,"
           "\"tainted_unreviewed_denied\":%s,"
           "\"reviewed_clean_allowed\":%s,"
           "\"broken_chain_rejected\":%s,"
           "\"replay_deterministic\":%s,"
           "\"windows_configurable\":%s,"
           "\"bounds_fail_closed\":%s,"
           "\"finite\":true}\n",
           contract_pct,
           g_contract_cases,
           g_contract_cases_passed,
           g_unlogged_effect_count,
           g_broken_chain_accept_count,
           g_tainted_unreviewed_accept_count,
           g_replay_mismatch_count,
           g_gate_calls,
           g_allowed_effects,
           g_denied_effects,
           g_tainted_denied,
           g_reviewed_allowed,
           g_records_replayed,
           g_log_bytes,
           g_mean_gate_us,
           g_max_gate_us,
           g_max_sync_gate_us,
           g_preeffect_recorded ? "true" : "false",
           g_missing_prelog_denies ? "true" : "false",
           g_tainted_unreviewed_denied ? "true" : "false",
           g_reviewed_clean_allowed ? "true" : "false",
           g_broken_chain_rejected ? "true" : "false",
           g_replay_deterministic ? "true" : "false",
           g_windows_configurable ? "true" : "false",
           g_bounds_fail_closed ? "true" : "false");

    printf("taint_log tests: %d passed, %d failed (contract %.2f%%)\n",
           g_pass, g_fail, contract_pct);
    bool ok = g_fail == 0 &&
              g_contract_cases > 0u &&
              g_contract_cases_passed == g_contract_cases &&
              g_unlogged_effect_count == 0u &&
              g_broken_chain_accept_count == 0u &&
              g_tainted_unreviewed_accept_count == 0u &&
              g_replay_mismatch_count == 0u &&
              g_preeffect_recorded &&
              g_missing_prelog_denies &&
              g_tainted_unreviewed_denied &&
              g_reviewed_clean_allowed &&
              g_broken_chain_rejected &&
              g_replay_deterministic &&
              g_windows_configurable &&
              g_bounds_fail_closed;
    return ok ? 0 : 1;
}

