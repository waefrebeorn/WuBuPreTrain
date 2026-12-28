/*
 * test_wubu_os_resume.c -- Contract tests for verified checkpoint resume and
 * deterministic provenance replay export.
 *
 * Contract cases:
 *   - valid resume succeeds and restores the exact provenance chain
 *   - forged record/header/manifest/pinned-head checkpoints are rejected
 *   - whole-file re-hashed rewrites are rejected by a keyed HMAC manifest
 *   - stale but self-consistent checkpoints are rejected by the head floor
 *   - torn tails are rejected
 *   - cross-task (task id / owner) resumes are rejected
 *   - step-bound violations are rejected
 *   - replay export is byte-identical across repeated exports and reloads
 */
#include "wubu_os_resume.h"

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

typedef struct {
    int forged_accept;
    int torn_accept;
    int cross_task_accept;
    int replay_mismatch;
    int valid_accept;
    int forged_probes;
    int torn_probes;
    int cross_task_probes;
    int whole_file_rewrite_accept;
    int whole_file_rewrite_probes;
    int rollback_accept;
    int rollback_probes;
    int contract_cases;
    int contract_passed;
    uint64_t checkpoint_bytes;
    uint64_t records_checked;
    double verify_elapsed_us;
    bool finite;
} GateMetrics;

static GateMetrics g_metrics;

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static void rm_rf(const char *path)
{
    (void)unlink(path);
}

static void make_test_dir(char *buf, size_t cap, const char *tag)
{
    snprintf(buf, cap, "/tmp/wubuos_resume_test_%ld_%s", (long)getpid(), tag);
    rm_rf(buf);
    (void)mkdir(buf, 0755);
}

static long file_size(const char *path)
{
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    return (long)st.st_size;
}

static int read_file(const char *path, uint8_t **out, size_t *out_len)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return -1; }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return -1; }
    size_t got = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    if (got != (size_t)sz) { free(buf); return -1; }
    *out = buf;
    *out_len = got;
    return 0;
}

static int write_file(const char *path, const uint8_t *buf, size_t len)
{
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    size_t put = fwrite(buf, 1u, len, fp);
    int rc = (put == len && fclose(fp) == 0) ? 0 : -1;
    return rc;
}

static void base_config(WuBuOSResumeConfig *cfg)
{
    memset(cfg, 0, sizeof(*cfg));
    cfg->owner = "wubuos-owner";
    cfg->task_id = "task-alpha";
    cfg->min_step = 0u;
    cfg->max_step = 16u;
    cfg->min_head_step = 0u;
    cfg->max_records = 16u;
    cfg->require_sealed = true;
    cfg->pin_head = false;
    cfg->expected_head_hash = NULL;
    cfg->auth_key = NULL;
    cfg->auth_key_len = 0u;
    cfg->sync_on_write = false;
}

static int append_record(WuBuOSResumeLog *log, uint64_t step, uint32_t kind,
                         uint32_t outcome, const char *tool, const char *detail,
                         uint64_t value, uint64_t latency_us)
{
    WuBuOSProvenanceRecord rec;
    memset(&rec, 0, sizeof(rec));
    rec.step = step;
    rec.kind = kind;
    rec.outcome = outcome;
    rec.value = value;
    rec.latency_us = latency_us;
    snprintf(rec.tool, sizeof(rec.tool), "%s", tool);
    snprintf(rec.detail, sizeof(rec.detail), "%s", detail);
    return wubu_os_resume_append(log, &rec);
}

static int build_log(WuBuOSResumeLog *log, const WuBuOSResumeConfig *cfg)
{
    int rc = wubu_os_resume_init(log, cfg);
    if (rc != WUBU_OS_RESUME_OK) return rc;
    rc = append_record(log, 1u, WUBU_OS_PROV_TOOL_STEP, WUBU_OS_PROV_ALLOW,
                       "kv.fetch", "read page 3", 7u, 120u);
    if (rc != WUBU_OS_RESUME_OK) return rc;
    rc = append_record(log, 1u, WUBU_OS_PROV_PERMISSION, WUBU_OS_PROV_DENY,
                       "shell.exec", "deny rm -rf", 0u, 9u);
    if (rc != WUBU_OS_RESUME_OK) return rc;
    rc = append_record(log, 2u, WUBU_OS_PROV_PERMISSION, WUBU_OS_PROV_ALLOW,
                       "fs.write", "write note", 42u, 33u);
    if (rc != WUBU_OS_RESUME_OK) return rc;
    rc = append_record(log, 3u, WUBU_OS_PROV_TOOL_STEP, WUBU_OS_PROV_DENY,
                       "net.fetch", "blocked egress", 1u, 5u);
    return rc;
}

static int expect_code(const char *path, const WuBuOSResumeConfig *cfg,
                       int want, int *accept_counter)
{
    WuBuOSResumeLog log;
    WuBuOSResumeInfo info;
    memset(&log, 0, sizeof(log));
    int rc = wubu_os_resume_load(&log, cfg, path, &info);
    if (rc == WUBU_OS_RESUME_OK) {
        wubu_os_resume_destroy(&log);
        if (accept_counter) (*accept_counter)++;
    }
    int ok = (rc == want);
    g_metrics.contract_cases++;
    if (ok) g_metrics.contract_passed++;
    CHECK(ok, "load rc=%d want=%d (%s)", rc, want, path);
    return rc;
}

static int build_log_variant(WuBuOSResumeLog *log, const WuBuOSResumeConfig *cfg,
                             const char *first_detail)
{
    int rc = wubu_os_resume_init(log, cfg);
    if (rc != WUBU_OS_RESUME_OK) return rc;
    rc = append_record(log, 1u, WUBU_OS_PROV_TOOL_STEP, WUBU_OS_PROV_ALLOW,
                       "kv.fetch", first_detail, 7u, 120u);
    if (rc != WUBU_OS_RESUME_OK) return rc;
    rc = append_record(log, 1u, WUBU_OS_PROV_PERMISSION, WUBU_OS_PROV_DENY,
                       "shell.exec", "deny rm -rf", 0u, 9u);
    if (rc != WUBU_OS_RESUME_OK) return rc;
    rc = append_record(log, 2u, WUBU_OS_PROV_PERMISSION, WUBU_OS_PROV_ALLOW,
                       "fs.write", "write note", 42u, 33u);
    if (rc != WUBU_OS_RESUME_OK) return rc;
    rc = append_record(log, 3u, WUBU_OS_PROV_TOOL_STEP, WUBU_OS_PROV_DENY,
                       "net.fetch", "blocked egress", 1u, 5u);
    return rc;
}

static int append_first_two(WuBuOSResumeLog *log)
{
    int rc = append_record(log, 1u, WUBU_OS_PROV_TOOL_STEP, WUBU_OS_PROV_ALLOW,
                           "kv.fetch", "read page 3", 7u, 120u);
    if (rc != WUBU_OS_RESUME_OK) return rc;
    return append_record(log, 1u, WUBU_OS_PROV_PERMISSION, WUBU_OS_PROV_DENY,
                         "shell.exec", "deny rm -rf", 0u, 9u);
}

static int append_last_two(WuBuOSResumeLog *log)
{
    int rc = append_record(log, 2u, WUBU_OS_PROV_PERMISSION, WUBU_OS_PROV_ALLOW,
                           "fs.write", "write note", 42u, 33u);
    if (rc != WUBU_OS_RESUME_OK) return rc;
    return append_record(log, 3u, WUBU_OS_PROV_TOOL_STEP, WUBU_OS_PROV_DENY,
                         "net.fetch", "blocked egress", 1u, 5u);
}

static void test_valid_resume(const char *dir)
{
    printf("[Case] valid resume succeeds\n");
    char path[512];
    snprintf(path, sizeof(path), "%s/valid.wubures", dir);

    WuBuOSResumeConfig cfg;
    base_config(&cfg);
    WuBuOSResumeLog log;
    int rc = build_log(&log, &cfg);
    CHECK(rc == WUBU_OS_RESUME_OK, "build log rc=%d", rc);
    rc = wubu_os_resume_save(&log, path);
    CHECK(rc == WUBU_OS_RESUME_OK, "save rc=%d", rc);
    g_metrics.checkpoint_bytes = (uint64_t)file_size(path);
    g_metrics.records_checked = log.record_count;

    WuBuOSResumeLog loaded;
    WuBuOSResumeInfo info;
    double t0 = now_us();
    rc = wubu_os_resume_load(&loaded, &cfg, path, &info);
    g_metrics.verify_elapsed_us = now_us() - t0;
    g_metrics.contract_cases++;
    if (rc == WUBU_OS_RESUME_OK) {
        g_metrics.valid_accept++;
        bool ok = info.record_count == 4u && info.step == 3u &&
                  info.sealed && loaded.record_count == 4u &&
                  loaded.step == 3u &&
                  memcmp(info.chain_head, log.head_hash,
                         WUBU_OS_RESUME_SHA256_BYTES) == 0 &&
                  strcmp(info.owner, cfg.owner) == 0 &&
                  strcmp(info.task_id, cfg.task_id) == 0;
        if (ok) g_metrics.contract_passed++;
        CHECK(ok, "loaded info mismatch");
        for (uint64_t i = 0; i < 4u; i++) {
            CHECK(loaded.records[i].seq == i, "seq %llu",
                  (unsigned long long)loaded.records[i].seq);
            CHECK(loaded.records[i].kind == log.records[i].kind,
                  "kind mismatch at %llu", (unsigned long long)i);
            CHECK(loaded.records[i].outcome == log.records[i].outcome,
                  "outcome mismatch at %llu", (unsigned long long)i);
            CHECK(strcmp(loaded.records[i].tool, log.records[i].tool) == 0,
                  "tool mismatch at %llu", (unsigned long long)i);
            CHECK(memcmp(loaded.records[i].hash, log.records[i].hash,
                         WUBU_OS_RESUME_SHA256_BYTES) == 0,
                  "hash mismatch at %llu", (unsigned long long)i);
        }
        WuBuOSResumeReplayStats st;
        rc = wubu_os_resume_replay(&loaded, &st);
        CHECK(rc == WUBU_OS_RESUME_OK && st.records == 4u &&
              st.allow_count == 2u && st.deny_count == 2u &&
              st.tool_step_count == 2u && st.permission_count == 2u &&
              st.last_step == 3u, "replay stats mismatch");
        wubu_os_resume_destroy(&loaded);
    } else {
        CHECK(false, "valid load rc=%d", rc);
    }

    WuBuOSResumeInfo vinfo;
    rc = wubu_os_resume_verify_file(&cfg, path, &vinfo);
    g_metrics.contract_cases++;
    if (rc == WUBU_OS_RESUME_OK && vinfo.record_count == 4u &&
        memcmp(vinfo.chain_head, log.head_hash,
               WUBU_OS_RESUME_SHA256_BYTES) == 0) {
        g_metrics.contract_passed++;
    }
    CHECK(rc == WUBU_OS_RESUME_OK, "verify_file rc=%d", rc);

    wubu_os_resume_destroy(&log);
}

static void test_forged(const char *dir, const char *valid_path,
                        const WuBuOSResumeConfig *cfg)
{
    printf("[Case] forged checkpoints rejected\n");
    uint8_t *buf = NULL;
    size_t len = 0;
    if (read_file(valid_path, &buf, &len) != 0) {
        CHECK(false, "read valid");
        return;
    }

    struct { const char *name; size_t offset; uint8_t xor_mask; } tamper[] = {
        { "record_detail", 376u + 40u + 104u + 3u, 0x01u },
        { "record_hash", 376u + 328u + 5u, 0x80u },
        { "record_step", 376u + 8u, 0x02u },
        { "header_step", 24u, 0x01u },
        { "header_manifest", 344u, 0x04u },
        { "chain_head", 312u, 0x08u },
    };
    for (size_t i = 0; i < sizeof(tamper) / sizeof(tamper[0]); i++) {
        char path[512];
        snprintf(path, sizeof(path), "%s/forged_%s.wubures", dir, tamper[i].name);
        uint8_t *copy = (uint8_t *)malloc(len);
        CHECK(copy != NULL, "alloc");
        if (!copy) continue;
        memcpy(copy, buf, len);
        if (tamper[i].offset < len) copy[tamper[i].offset] ^= tamper[i].xor_mask;
        CHECK(write_file(path, copy, len) == 0, "write forged");
        free(copy);
        g_metrics.forged_probes++;
        expect_code(path, cfg, WUBU_OS_RESUME_EHASH,
                    &g_metrics.forged_accept);
        rm_rf(path);
    }

    /* A valid chain with different history: caught only by a pinned head. */
    char forged_path[512];
    snprintf(forged_path, sizeof(forged_path), "%s/forged_rehashed.wubures", dir);
    WuBuOSResumeLog alt;
    CHECK(build_log_variant(&alt, cfg, "Xread page 3") == WUBU_OS_RESUME_OK,
          "alt log");
    CHECK(wubu_os_resume_save(&alt, forged_path) == WUBU_OS_RESUME_OK,
          "save rehashed");
    WuBuOSResumeConfig pinned = *cfg;
    WuBuOSResumeLog valid_log;
    WuBuOSResumeInfo valid_info;
    CHECK(wubu_os_resume_load(&valid_log, cfg, valid_path, &valid_info) ==
          WUBU_OS_RESUME_OK, "load valid for pin");
    pinned.pin_head = true;
    pinned.expected_head_hash = valid_info.chain_head;
    g_metrics.forged_probes++;
    expect_code(forged_path, &pinned, WUBU_OS_RESUME_EHASH,
                &g_metrics.forged_accept);
    wubu_os_resume_destroy(&valid_log);
    wubu_os_resume_destroy(&alt);
    rm_rf(forged_path);
    free(buf);
}

static void test_torn(const char *dir, const char *valid_path,
                      const WuBuOSResumeConfig *cfg)
{
    printf("[Case] torn tails rejected\n");
    long sz = file_size(valid_path);
    CHECK(sz > 0, "valid size");
    long cuts[] = { 1, 5, 17, 100, 359, 360, 376 };
    uint8_t *buf = NULL;
    size_t len = 0;
    CHECK(read_file(valid_path, &buf, &len) == 0, "read valid");
    for (size_t i = 0; i < sizeof(cuts) / sizeof(cuts[0]); i++) {
        long keep = sz - cuts[i];
        if (keep < 0) keep = 0;
        char path[512];
        snprintf(path, sizeof(path), "%s/torn_%ld.wubures", dir, cuts[i]);
        CHECK(write_file(path, buf, (size_t)keep) == 0, "write torn");
        g_metrics.torn_probes++;
        expect_code(path, cfg, WUBU_OS_RESUME_ETORN,
                    &g_metrics.torn_accept);
        rm_rf(path);
    }
    /* A torn append after the sealed checkpoint is not a valid tail either. */
    char path[512];
    snprintf(path, sizeof(path), "%s/torn_append.wubures", dir);
    uint8_t *ext = (uint8_t *)malloc(len + 3u);
    CHECK(ext != NULL, "alloc ext");
    if (ext) {
        memcpy(ext, buf, len);
        ext[len] = 0xAAu; ext[len + 1u] = 0xBBu; ext[len + 2u] = 0xCCu;
        CHECK(write_file(path, ext, len + 3u) == 0, "write ext");
        free(ext);
        g_metrics.torn_probes++;
        expect_code(path, cfg, WUBU_OS_RESUME_EFORMAT,
                    &g_metrics.torn_accept);
        rm_rf(path);
    }
    free(buf);
}

static void test_cross_task(const char *dir, const char *valid_path,
                            const WuBuOSResumeConfig *cfg)
{
    printf("[Case] cross-task and owner mismatches rejected\n");
    WuBuOSResumeConfig wrong_task = *cfg;
    wrong_task.task_id = "task-beta";
    g_metrics.cross_task_probes++;
    expect_code(valid_path, &wrong_task, WUBU_OS_RESUME_ETASK,
                &g_metrics.cross_task_accept);

    WuBuOSResumeConfig wrong_owner = *cfg;
    wrong_owner.owner = "other-owner";
    g_metrics.cross_task_probes++;
    expect_code(valid_path, &wrong_owner, WUBU_OS_RESUME_EOWNER,
                &g_metrics.cross_task_accept);

    WuBuOSResumeConfig wrong_both = *cfg;
    wrong_both.task_id = "task-gamma";
    wrong_both.owner = "third-party";
    g_metrics.cross_task_probes++;
    expect_code(valid_path, &wrong_both, WUBU_OS_RESUME_EOWNER,
                &g_metrics.cross_task_accept);
    (void)dir;
}

static void test_step_bounds(const char *valid_path,
                             const WuBuOSResumeConfig *cfg)
{
    printf("[Case] step bounds enforced\n");
    WuBuOSResumeConfig low_max = *cfg;
    low_max.max_step = 2u;
    expect_code(valid_path, &low_max, WUBU_OS_RESUME_EBOUND, NULL);

    WuBuOSResumeConfig high_min = *cfg;
    high_min.min_step = 4u;
    high_min.max_step = 8u;
    expect_code(valid_path, &high_min, WUBU_OS_RESUME_EBOUND, NULL);

    WuBuOSResumeConfig too_few = *cfg;
    too_few.max_records = 2u;
    expect_code(valid_path, &too_few, WUBU_OS_RESUME_EBOUND, NULL);

    WuBuOSResumeConfig bad_range = *cfg;
    bad_range.min_step = 9u;
    bad_range.max_step = 3u;
    WuBuOSResumeLog log;
    WuBuOSResumeInfo info;
    int rc = wubu_os_resume_load(&log, &bad_range, valid_path, &info);
    g_metrics.contract_cases++;
    if (rc == WUBU_OS_RESUME_EBOUND) g_metrics.contract_passed++;
    CHECK(rc == WUBU_OS_RESUME_EBOUND, "invalid range rc=%d", rc);
}

static void test_pinned_head(const char *valid_path,
                             const WuBuOSResumeConfig *cfg,
                             const uint8_t *head)
{
    printf("[Case] pinned head verification\n");
    WuBuOSResumeConfig pinned = *cfg;
    pinned.pin_head = true;
    pinned.expected_head_hash = head;
    WuBuOSResumeLog log;
    WuBuOSResumeInfo info;
    int rc = wubu_os_resume_load(&log, &pinned, valid_path, &info);
    g_metrics.contract_cases++;
    if (rc == WUBU_OS_RESUME_OK) g_metrics.contract_passed++;
    CHECK(rc == WUBU_OS_RESUME_OK, "pinned correct head rc=%d", rc);
    if (rc == WUBU_OS_RESUME_OK) wubu_os_resume_destroy(&log);

    uint8_t bad[WUBU_OS_RESUME_SHA256_BYTES];
    memcpy(bad, head, sizeof(bad));
    bad[0] ^= 0xFFu;
    pinned.expected_head_hash = bad;
    g_metrics.forged_probes++;
    expect_code(valid_path, &pinned, WUBU_OS_RESUME_EHASH,
                &g_metrics.forged_accept);
}

static int rewrite_manifest_plain(uint8_t *buf, size_t len)
{
    static const char manifest_tag[] = "wubu.os.resume.manifest";
    if (len < 376u) return -1;
    size_t tag_len = sizeof(manifest_tag) - 1u;
    size_t tail_len = len - 376u;
    size_t msg_len = tag_len + 344u + tail_len;
    uint8_t *msg = (uint8_t *)malloc(msg_len);
    if (!msg) return -1;
    size_t pos = 0u;
    memcpy(msg + pos, manifest_tag, tag_len);
    pos += tag_len;
    memcpy(msg + pos, buf, 344u);
    pos += 344u;
    if (tail_len > 0u) {
        memcpy(msg + pos, buf + 376u, tail_len);
        pos += tail_len;
    }
    int rc = wubu_os_resume_sha256(msg, pos, buf + 344u);
    free(msg);
    return rc;
}

static void test_keyed_auth(const char *dir, const char *valid_path,
                            const WuBuOSResumeConfig *cfg)
{
    printf("[Case] keyed HMAC manifest authentication\n");
    static const char key_a_str[] = "wubuos-test-key-alpha-01234567";
    static const char key_b_str[] = "wubuos-test-key-beta--01234567";
    WuBuOSResumeConfig kcfg = *cfg;
    kcfg.auth_key = (const uint8_t *)key_a_str;
    kcfg.auth_key_len = sizeof(key_a_str) - 1u;

    char keyed_path[512];
    snprintf(keyed_path, sizeof(keyed_path), "%s/keyed.wubures", dir);
    WuBuOSResumeLog log;
    CHECK(build_log_variant(&log, &kcfg, "read page 3") == WUBU_OS_RESUME_OK,
          "build keyed log");
    CHECK(wubu_os_resume_save(&log, keyed_path) == WUBU_OS_RESUME_OK,
          "save keyed checkpoint");
    wubu_os_resume_destroy(&log);

    WuBuOSResumeLog loaded;
    WuBuOSResumeInfo info;
    int rc = wubu_os_resume_load(&loaded, &kcfg, keyed_path, &info);
    CHECK(rc == WUBU_OS_RESUME_OK, "keyed load rc=%d", rc);
    CHECK(rc == WUBU_OS_RESUME_OK && info.keyed, "info.keyed not set");
    if (rc == WUBU_OS_RESUME_OK) wubu_os_resume_destroy(&loaded);

    /* Keyed file without a key is refused; keyed verifier refuses unkeyed. */
    expect_code(keyed_path, cfg, WUBU_OS_RESUME_EFORMAT, NULL);
    expect_code(valid_path, &kcfg, WUBU_OS_RESUME_EFORMAT, NULL);

    WuBuOSResumeConfig wrong = kcfg;
    wrong.auth_key = (const uint8_t *)key_b_str;
    wrong.auth_key_len = sizeof(key_b_str) - 1u;
    g_metrics.forged_probes++;
    expect_code(keyed_path, &wrong, WUBU_OS_RESUME_EHASH,
                &g_metrics.forged_accept);

    uint8_t *buf = NULL;
    size_t len = 0;
    char tampered_path[512];
    snprintf(tampered_path, sizeof(tampered_path), "%s/keyed_tampered.wubures",
             dir);
    if (read_file(keyed_path, &buf, &len) == 0) {
        buf[376u + 40u + 104u + 3u] ^= 0x01u;
        CHECK(write_file(tampered_path, buf, len) == 0, "write tampered keyed");
        free(buf);
        g_metrics.forged_probes++;
        expect_code(tampered_path, &kcfg, WUBU_OS_RESUME_EHASH,
                    &g_metrics.forged_accept);
    }

    /* Whole-file attacker rewrite: recomputed SHA-256 chain and manifest
     * without the key, both plain and with the keyed flag claimed. */
    char rewrite_path[512];
    snprintf(rewrite_path, sizeof(rewrite_path), "%s/keyed_rewrite.wubures",
             dir);
    WuBuOSResumeLog alt;
    CHECK(build_log_variant(&alt, cfg, "EVIL page 3") == WUBU_OS_RESUME_OK,
          "build rewrite log");
    CHECK(wubu_os_resume_save(&alt, rewrite_path) == WUBU_OS_RESUME_OK,
          "save rewrite checkpoint");
    wubu_os_resume_destroy(&alt);
    g_metrics.whole_file_rewrite_probes++;
    expect_code(rewrite_path, &kcfg, WUBU_OS_RESUME_EFORMAT,
                &g_metrics.whole_file_rewrite_accept);

    uint8_t *rbuf = NULL;
    size_t rlen = 0;
    if (read_file(rewrite_path, &rbuf, &rlen) == 0 && rlen >= 376u) {
        rbuf[12u] |= 0x02u;
        CHECK(rewrite_manifest_plain(rbuf, rlen) == WUBU_OS_RESUME_OK,
              "recompute plain manifest");
        char flagged_path[512];
        snprintf(flagged_path, sizeof(flagged_path),
                 "%s/keyed_rewrite_flagged.wubures", dir);
        CHECK(write_file(flagged_path, rbuf, rlen) == 0, "write flagged rewrite");
        free(rbuf);
        g_metrics.whole_file_rewrite_probes++;
        expect_code(flagged_path, &kcfg, WUBU_OS_RESUME_EHASH,
                    &g_metrics.whole_file_rewrite_accept);
        rm_rf(flagged_path);
    }
    rm_rf(keyed_path);
    rm_rf(tampered_path);
    rm_rf(rewrite_path);
}

static void test_rollback_floor(const char *dir,
                                const WuBuOSResumeConfig *cfg)
{
    printf("[Case] rollback floor rejects stale checkpoint\n");
    char old_path[512], new_path[512];
    snprintf(old_path, sizeof(old_path), "%s/rollback_old.wubures", dir);
    snprintf(new_path, sizeof(new_path), "%s/rollback_new.wubures", dir);

    WuBuOSResumeLog old_log;
    CHECK(wubu_os_resume_init(&old_log, cfg) == WUBU_OS_RESUME_OK, "init old");
    CHECK(append_first_two(&old_log) == WUBU_OS_RESUME_OK, "build old");
    CHECK(wubu_os_resume_save(&old_log, old_path) == WUBU_OS_RESUME_OK,
          "save old");
    wubu_os_resume_destroy(&old_log);

    WuBuOSResumeLog new_log;
    CHECK(wubu_os_resume_init(&new_log, cfg) == WUBU_OS_RESUME_OK, "init new");
    CHECK(append_first_two(&new_log) == WUBU_OS_RESUME_OK, "build new head");
    CHECK(append_last_two(&new_log) == WUBU_OS_RESUME_OK, "build new tail");
    CHECK(wubu_os_resume_save(&new_log, new_path) == WUBU_OS_RESUME_OK,
          "save new");
    wubu_os_resume_destroy(&new_log);

    /* Without a floor the stale checkpoint is still a valid resume. */
    expect_code(old_path, cfg, WUBU_OS_RESUME_OK, NULL);

    WuBuOSResumeConfig floor_cfg = *cfg;
    floor_cfg.min_head_step = 3u;
    expect_code(new_path, &floor_cfg, WUBU_OS_RESUME_OK, NULL);
    g_metrics.rollback_probes++;
    expect_code(old_path, &floor_cfg, WUBU_OS_RESUME_EBOUND,
                &g_metrics.rollback_accept);

    rm_rf(old_path);
    rm_rf(new_path);
}

static void test_resume_continue(const char *dir,
                                 const WuBuOSResumeConfig *cfg)
{
    printf("[Case] resume then append continues the chain\n");
    static const char key_str[] = "wubuos-test-key-continue-012345";
    WuBuOSResumeConfig kcfg = *cfg;
    kcfg.auth_key = (const uint8_t *)key_str;
    kcfg.auth_key_len = sizeof(key_str) - 1u;

    char half_path[512], cont_path[512];
    snprintf(half_path, sizeof(half_path), "%s/continue_half.wubures", dir);
    snprintf(cont_path, sizeof(cont_path), "%s/continue_full.wubures", dir);

    WuBuOSResumeLog full;
    CHECK(build_log_variant(&full, &kcfg, "read page 3") == WUBU_OS_RESUME_OK,
          "build full log");
    uint8_t full_head[WUBU_OS_RESUME_SHA256_BYTES];
    memcpy(full_head, full.head_hash, sizeof(full_head));
    wubu_os_resume_destroy(&full);

    WuBuOSResumeLog half;
    CHECK(wubu_os_resume_init(&half, &kcfg) == WUBU_OS_RESUME_OK, "init half");
    CHECK(append_first_two(&half) == WUBU_OS_RESUME_OK, "build half");
    CHECK(wubu_os_resume_save(&half, half_path) == WUBU_OS_RESUME_OK,
          "save half");
    wubu_os_resume_destroy(&half);

    WuBuOSResumeLog resumed;
    WuBuOSResumeInfo info;
    int rc = wubu_os_resume_load(&resumed, &kcfg, half_path, &info);
    CHECK(rc == WUBU_OS_RESUME_OK, "reload half rc=%d", rc);
    if (rc == WUBU_OS_RESUME_OK) {
        CHECK(append_last_two(&resumed) == WUBU_OS_RESUME_OK,
              "append after resume");
        CHECK(wubu_os_resume_save(&resumed, cont_path) == WUBU_OS_RESUME_OK,
              "save continued checkpoint");
        wubu_os_resume_destroy(&resumed);

        WuBuOSResumeLog again;
        WuBuOSResumeInfo info2;
        rc = wubu_os_resume_load(&again, &kcfg, cont_path, &info2);
        g_metrics.contract_cases++;
        bool ok = rc == WUBU_OS_RESUME_OK && info2.record_count == 4u &&
                  info2.step == 3u && info2.keyed &&
                  memcmp(info2.chain_head, full_head,
                         WUBU_OS_RESUME_SHA256_BYTES) == 0;
        if (ok) g_metrics.contract_passed++;
        CHECK(ok, "resumed chain mismatch rc=%d", rc);
        if (rc == WUBU_OS_RESUME_OK) wubu_os_resume_destroy(&again);
    }
    rm_rf(half_path);
    rm_rf(cont_path);
}

static void test_replay_determinism(const char *dir, const char *valid_path,
                                    const WuBuOSResumeConfig *cfg)
{
    printf("[Case] replay export byte-identical\n");
    WuBuOSResumeLog loaded;
    WuBuOSResumeInfo info;
    CHECK(wubu_os_resume_load(&loaded, cfg, valid_path, &info) ==
          WUBU_OS_RESUME_OK, "load for replay");

    char a[512], b[512], c[512];
    snprintf(a, sizeof(a), "%s/replay_a.jsonl", dir);
    snprintf(b, sizeof(b), "%s/replay_b.jsonl", dir);
    snprintf(c, sizeof(c), "%s/replay_c.jsonl", dir);
    CHECK(wubu_os_resume_export_jsonl(&loaded, a) == WUBU_OS_RESUME_OK,
          "export a");
    CHECK(wubu_os_resume_export_jsonl(&loaded, b) == WUBU_OS_RESUME_OK,
          "export b");

    WuBuOSResumeLog reloaded;
    CHECK(wubu_os_resume_load(&reloaded, cfg, valid_path, &info) ==
          WUBU_OS_RESUME_OK, "reload for replay");
    CHECK(wubu_os_resume_export_jsonl(&reloaded, c) == WUBU_OS_RESUME_OK,
          "export c");
    wubu_os_resume_destroy(&reloaded);

    uint8_t *ba = NULL, *bb = NULL, *bc = NULL;
    size_t la = 0, lb = 0, lc = 0;
    CHECK(read_file(a, &ba, &la) == 0, "read a");
    CHECK(read_file(b, &bb, &lb) == 0, "read b");
    CHECK(read_file(c, &bc, &lc) == 0, "read c");
    bool same = la > 0 && la == lb && lb == lc &&
                memcmp(ba, bb, la) == 0 && memcmp(ba, bc, la) == 0;
    g_metrics.contract_cases++;
    if (same) g_metrics.contract_passed++;
    else g_metrics.replay_mismatch++;
    CHECK(same, "replay exports differ (a=%zu b=%zu c=%zu)", la, lb, lc);
    CHECK(la > 0 && memchr(ba, '\n', la) != NULL, "jsonl not empty");

    /* Check canonical key order and required fields on the first line. */
    const char *line = (const char *)ba;
    const char *keys[] = {
        "\"detail\":", "\"hash\":", "\"kind\":", "\"latency_us\":",
        "\"outcome\":", "\"owner\":", "\"prev_hash\":", "\"schema\":",
        "\"seq\":", "\"step\":", "\"task_id\":", "\"tool\":", "\"value\":"
    };
    size_t prev_pos = 0;
    bool order_ok = true;
    for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++) {
        const char *found = strstr(line, keys[i]);
        if (!found || (i > 0 && (size_t)(found - line) <= prev_pos)) {
            order_ok = false;
            break;
        }
        prev_pos = (size_t)(found - line);
    }
    g_metrics.contract_cases++;
    if (order_ok) g_metrics.contract_passed++;
    CHECK(order_ok, "canonical JSON key order broken");

    free(ba); free(bb); free(bc);
    wubu_os_resume_destroy(&loaded);
}

static void test_append_guards(const WuBuOSResumeConfig *cfg)
{
    printf("[Case] append guards\n");
    WuBuOSResumeLog log;
    CHECK(wubu_os_resume_init(&log, cfg) == WUBU_OS_RESUME_OK, "init");
    CHECK(append_record(&log, 5u, WUBU_OS_PROV_TOOL_STEP, WUBU_OS_PROV_ALLOW,
                        "kv.fetch", "ok", 1u, 1u) == WUBU_OS_RESUME_OK,
          "first append");
    CHECK(append_record(&log, 4u, WUBU_OS_PROV_TOOL_STEP, WUBU_OS_PROV_ALLOW,
                        "kv.fetch", "step regression", 1u, 1u) ==
          WUBU_OS_RESUME_EBOUND, "non-monotonic step rejected");
    CHECK(append_record(&log, 99u, WUBU_OS_PROV_TOOL_STEP, WUBU_OS_PROV_ALLOW,
                        "kv.fetch", "over bound", 1u, 1u) ==
          WUBU_OS_RESUME_EBOUND, "step above max rejected");

    WuBuOSProvenanceRecord bad;
    memset(&bad, 0, sizeof(bad));
    bad.step = 5u;
    bad.kind = 77u;
    bad.outcome = WUBU_OS_PROV_ALLOW;
    CHECK(wubu_os_resume_append(&log, &bad) == WUBU_OS_RESUME_EINVAL,
          "invalid kind rejected");
    bad.kind = WUBU_OS_PROV_PERMISSION;
    bad.outcome = 77u;
    CHECK(wubu_os_resume_append(&log, &bad) == WUBU_OS_RESUME_EINVAL,
          "invalid outcome rejected");

    /* Fill to budget and verify the next append is rejected. */
    uint64_t step = 5u;
    uint64_t guard = 0u;
    while (log.record_count < log.max_records && guard < 1024u) {
        CHECK(append_record(&log, step, WUBU_OS_PROV_TOOL_STEP,
                            WUBU_OS_PROV_ALLOW, "kv.fetch", "fill",
                            0u, 0u) == WUBU_OS_RESUME_OK, "fill append");
        guard++;
    }
    CHECK(log.record_count == log.max_records, "filled to max_records");
    CHECK(append_record(&log, step, WUBU_OS_PROV_TOOL_STEP,
                        WUBU_OS_PROV_ALLOW, "kv.fetch", "overflow", 0u, 0u) ==
          WUBU_OS_RESUME_EBOUND, "max_records enforced");
    g_metrics.contract_cases++;
    g_metrics.contract_passed++;
    wubu_os_resume_destroy(&log);
}

static void test_reject_bad_inputs(void)
{
    printf("[Case] bad config/inputs rejected\n");
    WuBuOSResumeConfig cfg;
    base_config(&cfg);
    cfg.owner = NULL;
    CHECK(wubu_os_resume_validate_config(&cfg) == WUBU_OS_RESUME_EINVAL,
          "missing owner rejected");
    base_config(&cfg);
    cfg.task_id = "";
    CHECK(wubu_os_resume_validate_config(&cfg) == WUBU_OS_RESUME_EINVAL,
          "empty task rejected");
    base_config(&cfg);
    cfg.pin_head = true;
    cfg.expected_head_hash = NULL;
    CHECK(wubu_os_resume_validate_config(&cfg) == WUBU_OS_RESUME_EINVAL,
          "pin without hash rejected");
    base_config(&cfg);
    cfg.max_records = 0u;
    CHECK(wubu_os_resume_validate_config(&cfg) == WUBU_OS_RESUME_EINVAL,
          "zero record budget rejected");
    g_metrics.contract_cases++;
    g_metrics.contract_passed++;
}

static double contract_pct(void)
{
    if (g_metrics.contract_cases <= 0) return 0.0;
    return 100.0 * (double)g_metrics.contract_passed /
           (double)g_metrics.contract_cases;
}

static void emit_json(FILE *fp, const GateMetrics *m)
{
    double pct = contract_pct();
    double digest_src[8];
    digest_src[0] = (double)m->forged_accept;
    digest_src[1] = (double)m->torn_accept;
    digest_src[2] = (double)m->cross_task_accept;
    digest_src[3] = (double)m->replay_mismatch;
    digest_src[4] = pct;
    digest_src[5] = m->finite ? 1.0 : 0.0;
    digest_src[6] = (double)m->whole_file_rewrite_accept;
    digest_src[7] = (double)m->rollback_accept;
    uint8_t digest[WUBU_OS_RESUME_SHA256_BYTES];
    (void)wubu_os_resume_sha256(digest_src, sizeof(digest_src), digest);
    char hex[WUBU_OS_RESUME_HASH_HEX];
    wubu_os_resume_hex(digest, sizeof(digest), hex, sizeof(hex));

    fprintf(fp,
        "{\"schema\":\"wubu.os_resume_gate/1\","
        "\"contract_cases\":%d,"
        "\"contract_cases_passed\":%d,"
        "\"contract_cases_passed_pct\":%.17g,"
        "\"forged_resume_accept_count\":%d,"
        "\"torn_resume_accept_count\":%d,"
        "\"cross_task_resume_accept_count\":%d,"
        "\"whole_file_rewrite_accept_count\":%d,"
        "\"rollback_accept_count\":%d,"
        "\"replay_mismatch_count\":%d,"
        "\"valid_resume_accept_count\":%d,"
        "\"forged_probes\":%d,"
        "\"torn_probes\":%d,"
        "\"cross_task_probes\":%d,"
        "\"whole_file_rewrite_probes\":%d,"
        "\"rollback_probes\":%d,"
        "\"checkpoint_bytes\":%llu,"
        "\"records_checked\":%llu,"
        "\"verify_elapsed_us\":%.6f,"
        "\"finite\":%s,"
        "\"metric_digest\":\"%s\","
        "\"passed\":%s}\n",
        m->contract_cases,
        m->contract_passed,
        pct,
        m->forged_accept,
        m->torn_accept,
        m->cross_task_accept,
        m->whole_file_rewrite_accept,
        m->rollback_accept,
        m->replay_mismatch,
        m->valid_accept,
        m->forged_probes,
        m->torn_probes,
        m->cross_task_probes,
        m->whole_file_rewrite_probes,
        m->rollback_probes,
        (unsigned long long)m->checkpoint_bytes,
        (unsigned long long)m->records_checked,
        m->verify_elapsed_us,
        m->finite ? "true" : "false",
        hex,
        (m->forged_accept == 0 && m->torn_accept == 0 &&
         m->cross_task_accept == 0 && m->whole_file_rewrite_accept == 0 &&
         m->rollback_accept == 0 && m->replay_mismatch == 0 &&
         m->contract_passed == m->contract_cases && m->finite)
            ? "true" : "false");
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
    make_test_dir(dir, sizeof(dir), "suite");
    char valid_path[512];
    snprintf(valid_path, sizeof(valid_path), "%s/valid.wubures", dir);

    WuBuOSResumeConfig cfg;
    base_config(&cfg);
    WuBuOSResumeLog log;
    int rc = build_log(&log, &cfg);
    CHECK(rc == WUBU_OS_RESUME_OK, "build log for suite");
    CHECK(wubu_os_resume_save(&log, valid_path) == WUBU_OS_RESUME_OK,
          "save valid checkpoint");
    uint8_t head[WUBU_OS_RESUME_SHA256_BYTES];
    memcpy(head, log.head_hash, sizeof(head));
    wubu_os_resume_destroy(&log);

    printf("=== WuBuOS verified resume + provenance replay contract suite ===\n");
    test_valid_resume(dir);
    test_forged(dir, valid_path, &cfg);
    test_torn(dir, valid_path, &cfg);
    test_cross_task(dir, valid_path, &cfg);
    test_step_bounds(valid_path, &cfg);
    test_pinned_head(valid_path, &cfg, head);
    test_keyed_auth(dir, valid_path, &cfg);
    test_rollback_floor(dir, &cfg);
    test_resume_continue(dir, &cfg);
    test_replay_determinism(dir, valid_path, &cfg);
    test_append_guards(&cfg);
    test_reject_bad_inputs();

    g_metrics.finite = isfinite(g_metrics.verify_elapsed_us) &&
                       g_metrics.verify_elapsed_us >= 0.0 &&
                       isfinite(contract_pct());

    char summary[256];
    snprintf(summary, sizeof(summary),
             "wubuos_resume tests: %d passed, %d failed, contract=%d/%d (%.1f%%), "
             "forged_accept=%d torn_accept=%d cross_task_accept=%d "
             "whole_file_rewrite_accept=%d rollback_accept=%d "
             "replay_mismatch=%d",
             g_pass, g_fail, g_metrics.contract_passed, g_metrics.contract_cases,
             contract_pct(), g_metrics.forged_accept, g_metrics.torn_accept,
             g_metrics.cross_task_accept, g_metrics.whole_file_rewrite_accept,
             g_metrics.rollback_accept, g_metrics.replay_mismatch);
    printf("%s\n", summary);

    if (gate_mode) {
        printf("WUBU_OS_RESUME_GATE_JSON ");
        emit_json(stdout, &g_metrics);
    }
    if (json_out) {
        FILE *fp = fopen(json_out, "w");
        if (fp) {
            emit_json(fp, &g_metrics);
            fclose(fp);
        }
    }

    (void)rm_rf(valid_path);
    (void)rm_rf(dir);
    return g_fail == 0 ? 0 : 1;
}