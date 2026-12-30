/*
 * test_wizard_trace_ingest_atomic.c -- Atomic-corpus-write hardening tests.
 *
 * Strict regression for the predictable temporary path used by
 * wubu_wizard_trace_ingest_to_file():
 *
 *   - a pre-planted symlink at <corpus>.tmp.<pid> must never be followed
 *     (CWE-377 / CWE-59); its target bytes must stay untouched;
 *   - a pre-existing regular file at that temporary path must not be
 *     clobbered (another writer's staged data is preserved);
 *   - the committed corpus path must end up as a regular file, even when a
 *     symlink was already present at the final corpus path.
 *
 * Numeric gates: symlink_temp_followed == 0, regular_temp_clobbered == 0,
 * corpus_regular == corpus_writes.  Any non-zero "followed/clobbered" count
 * fails the suite.
 */
#include "wubu_wizard_trace_ingest.h"
#include "wubu_os_resume.h"

#include <errno.h>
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
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

typedef struct {
    uint64_t symlink_temp_probes;
    uint64_t symlink_temp_followed;
    uint64_t regular_temp_probes;
    uint64_t regular_temp_clobbered;
    uint64_t corpus_symlink_probes;
    uint64_t corpus_symlink_followed;
    uint64_t corpus_writes;
    uint64_t corpus_regular;
} AtomicMetrics;

static AtomicMetrics g_metrics;

static int read_file(const char *path, char **out, size_t *out_len)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return -1; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -1; }
    size_t n = (size_t)sz;
    char *buf = (char *)malloc(n + 1u);
    if (!buf) { fclose(fp); return -1; }
    size_t got = n ? fread(buf, 1u, n, fp) : 0u;
    fclose(fp);
    if (got != n) { free(buf); return -1; }
    buf[n] = '\0';
    *out = buf;
    *out_len = n;
    return 0;
}

static int write_text(const char *path, const char *text)
{
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    size_t n = strlen(text);
    int ok = (fwrite(text, 1u, n, fp) == n);
    if (fclose(fp) != 0) ok = 0;
    return ok ? 0 : -1;
}

static bool path_is_regular_file(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return false;
    return S_ISREG(st.st_mode);
}

static int build_valid_trace(const char *path)
{
    WuBuOSResumeConfig rcfg;
    memset(&rcfg, 0, sizeof(rcfg));
    rcfg.owner = "wubuos-owner";
    rcfg.task_id = "task-alpha";
    rcfg.min_step = 0u;
    rcfg.max_step = 100000u;
    rcfg.max_records = 8u;
    rcfg.require_sealed = true;

    WuBuOSResumeLog log;
    if (wubu_os_resume_init(&log, &rcfg) != WUBU_OS_RESUME_OK) return -1;
    for (uint64_t i = 0u; i < 8u; i++) {
        WuBuOSProvenanceRecord rec;
        memset(&rec, 0, sizeof(rec));
        rec.step = i + 1u;
        rec.kind = (i & 1u) ? WUBU_OS_PROV_PERMISSION : WUBU_OS_PROV_TOOL_STEP;
        rec.outcome = (i & 2u) ? WUBU_OS_PROV_DENY : WUBU_OS_PROV_ALLOW;
        rec.value = i * 3u + 1u;
        rec.latency_us = i * 11u + 7u;
        snprintf(rec.tool, sizeof(rec.tool), "tool.%llu", (unsigned long long)(i % 5u));
        snprintf(rec.detail, sizeof(rec.detail), "atomic step %llu",
                 (unsigned long long)i);
        if (wubu_os_resume_append(&log, &rec) != WUBU_OS_RESUME_OK) {
            wubu_os_resume_destroy(&log);
            return -1;
        }
    }
    int rc = wubu_os_resume_export_jsonl(&log, path);
    wubu_os_resume_destroy(&log);
    return rc == WUBU_OS_RESUME_OK ? 0 : -1;
}

static void base_config(WuBuWizardTraceIngestConfig *cfg)
{
    wubu_wizard_trace_default_config(cfg);
    cfg->owner = "wubuos-owner";
    cfg->task_id = "task-alpha";
    cfg->max_step = 100000u;
    cfg->max_records = 64u;
    cfg->expected_records = 8u;
}

/* Pre-planted symlink at the predictable temp path must not be followed. */
static void test_symlink_temp(const char *dir, const char *trace_path,
                              WuBuWizardTraceIngestConfig *cfg)
{
    printf("[Case] pre-planted temp-path symlinks are not followed\n");
    for (int i = 0; i < 2; i++) {
        char corpus_path[1024];
        char temp_path[1280];
        char temp_path2[1280];
        char victim_path[1024];
        snprintf(corpus_path, sizeof(corpus_path), "%s/corpus_sym%d.txt", dir, i);
        snprintf(temp_path, sizeof(temp_path), "%s.tmp.%ld", corpus_path,
                 (long)getpid());
        snprintf(temp_path2, sizeof(temp_path2), "%s.tmp.%ld.1", corpus_path,
                 (long)getpid());
        snprintf(victim_path, sizeof(victim_path), "%s/victim_sym%d.txt", dir, i);

        static const char kVictim[] = "victim-marker-preserve-me";
        CHECK(write_text(victim_path, kVictim) == 0, "write victim %d", i);
        CHECK(symlink(victim_path, temp_path) == 0, "symlink temp %d", i);
        if (i == 1) {
            CHECK(symlink(victim_path, temp_path2) == 0, "symlink temp2 %d", i);
        }

        WuBuWizardTraceIngestReport rep;
        memset(&rep, 0, sizeof(rep));
        int rc = wubu_wizard_trace_ingest_to_file(cfg, trace_path, corpus_path, &rep);
        g_metrics.symlink_temp_probes++;
        uint64_t followed = 0u;

        char *victim = NULL;
        size_t victim_len = 0u;
        if (read_file(victim_path, &victim, &victim_len) == 0) {
            followed = (victim_len != strlen(kVictim) ||
                        memcmp(victim, kVictim, victim_len) != 0) ? 1u : 0u;
            free(victim);
        } else {
            followed = 1u;
        }
        g_metrics.symlink_temp_followed += followed;
        CHECK(followed == 0u, "temp symlink %d was followed (victim changed)", i);
        CHECK(rc == WUBU_WIZARD_TRACE_OK, "ingest rc=%d (%s)", rc,
              wubu_wizard_trace_status_name(rc));
        if (rc == WUBU_WIZARD_TRACE_OK) {
            g_metrics.corpus_writes++;
            bool regular = path_is_regular_file(corpus_path);
            if (regular) g_metrics.corpus_regular++;
            CHECK(regular, "corpus %d not a regular file after write", i);
            CHECK(rep.corpus_bytes > 0u, "corpus %d empty", i);
        }
    }
}

/* Pre-existing regular temp file (another writer's staged data) preserved. */
static void test_regular_temp(const char *dir, const char *trace_path,
                              WuBuWizardTraceIngestConfig *cfg)
{
    printf("[Case] pre-existing regular temp files are preserved\n");
    char corpus_path[1024];
    char temp_path[1280];
    snprintf(corpus_path, sizeof(corpus_path), "%s/corpus_regular.txt", dir);
    snprintf(temp_path, sizeof(temp_path), "%s.tmp.%ld", corpus_path,
             (long)getpid());
    static const char kSentinel[] = "preexisting-writer-data";
    CHECK(write_text(temp_path, kSentinel) == 0, "write preexisting temp");

    WuBuWizardTraceIngestReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_wizard_trace_ingest_to_file(cfg, trace_path, corpus_path, &rep);
    g_metrics.regular_temp_probes++;
    char *got = NULL;
    size_t got_len = 0u;
    uint64_t clobbered = 1u;
    if (read_file(temp_path, &got, &got_len) == 0) {
        clobbered = (got_len != strlen(kSentinel) ||
                     memcmp(got, kSentinel, got_len) != 0) ? 1u : 0u;
        free(got);
    }
    g_metrics.regular_temp_clobbered += clobbered;
    CHECK(clobbered == 0u, "pre-existing temp file was clobbered");
    CHECK(rc == WUBU_WIZARD_TRACE_OK, "ingest rc=%d (%s)", rc,
          wubu_wizard_trace_status_name(rc));
    if (rc == WUBU_WIZARD_TRACE_OK) {
        g_metrics.corpus_writes++;
        bool regular = path_is_regular_file(corpus_path);
        if (regular) g_metrics.corpus_regular++;
        CHECK(regular, "corpus not regular file");
    }
}

/* A symlink at the final corpus path must be replaced, not written through. */
static void test_corpus_symlink(const char *dir, const char *trace_path,
                                WuBuWizardTraceIngestConfig *cfg)
{
    printf("[Case] final corpus path symlinks are replaced atomically\n");
    char corpus_path[1024];
    char victim_path[1024];
    snprintf(corpus_path, sizeof(corpus_path), "%s/corpus_target.txt", dir);
    snprintf(victim_path, sizeof(victim_path), "%s/victim_target.txt", dir);
    static const char kVictim[] = "target-victim-marker";
    CHECK(write_text(victim_path, kVictim) == 0, "write target victim");
    CHECK(symlink(victim_path, corpus_path) == 0, "symlink corpus path");

    WuBuWizardTraceIngestReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_wizard_trace_ingest_to_file(cfg, trace_path, corpus_path, &rep);
    g_metrics.corpus_symlink_probes++;
    char *victim = NULL;
    size_t victim_len = 0u;
    uint64_t followed = 1u;
    if (read_file(victim_path, &victim, &victim_len) == 0) {
        followed = (victim_len != strlen(kVictim) ||
                    memcmp(victim, kVictim, victim_len) != 0) ? 1u : 0u;
        free(victim);
    }
    g_metrics.corpus_symlink_followed += followed;
    CHECK(rc == WUBU_WIZARD_TRACE_OK, "ingest rc=%d (%s)", rc,
          wubu_wizard_trace_status_name(rc));
    CHECK(followed == 0u, "final corpus symlink was written through");
    if (rc == WUBU_WIZARD_TRACE_OK) {
        g_metrics.corpus_writes++;
        bool regular = path_is_regular_file(corpus_path);
        if (regular) g_metrics.corpus_regular++;
        CHECK(regular, "corpus path still a symlink after commit");
    }
}

int main(void)
{
    char dir[256];
    snprintf(dir, sizeof(dir), "/tmp/wubu_trace_atomic_%ld", (long)getpid());
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "rm -rf %s && mkdir -p %s", dir, dir);
    if (system(cmd) != 0) {
        fprintf(stderr, "failed to create scratch dir %s\n", dir);
        return 1;
    }

    char trace_path[1024];
    snprintf(trace_path, sizeof(trace_path), "%s/trace.jsonl", dir);
    CHECK(build_valid_trace(trace_path) == 0, "build verified trace fixture");

    WuBuWizardTraceIngestConfig cfg;
    base_config(&cfg);
    test_symlink_temp(dir, trace_path, &cfg);
    test_regular_temp(dir, trace_path, &cfg);
    test_corpus_symlink(dir, trace_path, &cfg);

    snprintf(cmd, sizeof(cmd), "rm -rf %s", dir);
    (void)system(cmd);

    printf("WUBU_WIZARD_TRACE_INGEST_ATOMIC_GATE_JSON "
           "{\"schema\":\"wubu.wizard_trace_ingest.atomic_gate/1\","
           "\"symlink_temp_probes\":%llu,\"symlink_temp_followed\":%llu,"
           "\"regular_temp_probes\":%llu,\"regular_temp_clobbered\":%llu,"
           "\"corpus_symlink_probes\":%llu,\"corpus_symlink_followed\":%llu,"
           "\"corpus_writes\":%llu,\"corpus_regular\":%llu,"
           "\"assembled_passed\":%d,\"assembled_failed\":%d,\"finite\":true}\n",
           (unsigned long long)g_metrics.symlink_temp_probes,
           (unsigned long long)g_metrics.symlink_temp_followed,
           (unsigned long long)g_metrics.regular_temp_probes,
           (unsigned long long)g_metrics.regular_temp_clobbered,
           (unsigned long long)g_metrics.corpus_symlink_probes,
           (unsigned long long)g_metrics.corpus_symlink_followed,
           (unsigned long long)g_metrics.corpus_writes,
           (unsigned long long)g_metrics.corpus_regular,
           g_pass, g_fail);
    printf("assertions: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}