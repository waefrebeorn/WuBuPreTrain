/*
 * test_wizard_trace_ingest.c -- Contract tests for verified WuBuOS wizard
 * trace ingestion.
 *
 * Contract cases:
 *   - a valid wubu_wizard_trace JSONL export is accepted and converted into a
 *     deterministic, non-empty training corpus
 *   - repeated ingest reproduces the corpus byte-for-byte
 *   - tampered detail / hash / prev_hash / seq / step / schema / duplicate or
 *     unknown key
 *     records are rejected fail-closed (no corpus emitted)
 *   - a torn tail (missing newline, empty file) is rejected
 *   - a cleanly truncated tail is caught by a pinned head or expected count
 *   - cross-task (owner / task id) records are rejected
 *   - step bounds and config validation are enforced
 *
 * `--emit-trace PATH [records] [seed] [owner] [task]` writes a deterministic
 * verified trace for the live ingest + train/eval measurement.
 */
#include "wubu_wizard_trace_ingest.h"
#include "wubu_os_resume.h"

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
    uint64_t valid_accept;
    uint64_t valid_invalid_accept;
    uint64_t tamper_probes;
    uint64_t tamper_accept;
    uint64_t torn_probes;
    uint64_t torn_accept;
    uint64_t cross_task_probes;
    uint64_t cross_task_accept;
    uint64_t schema_probes;
    uint64_t schema_accept;
    uint64_t outcome_probes;
    uint64_t outcome_accept;
    uint64_t empty_probes;
    uint64_t empty_accept;
    uint64_t partition_probes;
    uint64_t partition_mismatch;
    uint64_t corpus_bytes;
    uint64_t total_records;
    uint64_t allow_records;
    uint64_t deny_records;
    uint64_t allow_corpus_bytes;
    uint64_t deny_corpus_bytes;
    char     allow_corpus_sha256[WUBU_OS_RESUME_HASH_HEX];
    char     deny_corpus_sha256[WUBU_OS_RESUME_HASH_HEX];
    bool     deterministic;
    bool     keep_all_identical;
    bool     finite;
} GateMetrics;

static GateMetrics g_metrics;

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

static void base_config(WuBuWizardTraceIngestConfig *cfg, const char *owner,
                        const char *task, uint64_t max_step, uint64_t max_records)
{
    wubu_wizard_trace_default_config(cfg);
    cfg->owner = owner;
    cfg->task_id = task;
    cfg->min_step = 0u;
    cfg->max_step = max_step;
    cfg->max_records = max_records;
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

static int build_trace_log(WuBuOSResumeLog *log, WuBuOSResumeConfig *rcfg,
                           const char *owner, const char *task, int records,
                           uint64_t seed)
{
    memset(rcfg, 0, sizeof(*rcfg));
    rcfg->owner = owner;
    rcfg->task_id = task;
    rcfg->min_step = 0u;
    rcfg->max_step = 100000u;
    rcfg->max_records = (uint64_t)(records > 0 ? records : 1);
    rcfg->require_sealed = true;
    if (wubu_os_resume_init(log, rcfg) != WUBU_OS_RESUME_OK) return -1;
    uint64_t rng = seed ? seed : 0x5755425554524143ULL;
    for (int i = 0; i < records; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        uint32_t kind = ((i + (int)(rng >> 33)) & 1) ? WUBU_OS_PROV_PERMISSION
                                                     : WUBU_OS_PROV_TOOL_STEP;
        uint32_t outcome = ((rng >> 29) & 1) ? WUBU_OS_PROV_ALLOW
                                             : WUBU_OS_PROV_DENY;
        char tool[32];
        char detail[64];
        snprintf(tool, sizeof(tool), "tool.%llu", (unsigned long long)(i % 5));
        snprintf(detail, sizeof(detail), "verified step %d latency ok", i);
        if (append_record(log, (uint64_t)i + 1u, kind, outcome, tool, detail,
                          (uint64_t)(i * 3 + 1), (uint64_t)(i * 11 + 7)) !=
            WUBU_OS_RESUME_OK) {
            return -1;
        }
    }
    return 0;
}

/* Build a trace whose records all carry the same outcome. */
static int build_uniform_trace_log(WuBuOSResumeLog *log, WuBuOSResumeConfig *rcfg,
                                   const char *owner, const char *task,
                                   int records, uint32_t outcome)
{
    memset(rcfg, 0, sizeof(*rcfg));
    rcfg->owner = owner;
    rcfg->task_id = task;
    rcfg->min_step = 0u;
    rcfg->max_step = 100000u;
    rcfg->max_records = (uint64_t)(records > 0 ? records : 1);
    rcfg->require_sealed = true;
    if (wubu_os_resume_init(log, rcfg) != WUBU_OS_RESUME_OK) return -1;
    for (int i = 0; i < records; i++) {
        char tool[32];
        char detail[64];
        snprintf(tool, sizeof(tool), "tool.%d", i % 5);
        snprintf(detail, sizeof(detail), "uniform outcome step %d", i);
        if (append_record(log, (uint64_t)i + 1u, WUBU_OS_PROV_TOOL_STEP,
                          outcome, tool, detail,
                          (uint64_t)(i + 1), (uint64_t)(i * 7 + 3)) !=
            WUBU_OS_RESUME_OK) {
            return -1;
        }
    }
    return 0;
}

/* Replace the first occurrence of `needle` within line `line_idx` of `buf`. */
static int tamper_line(char *buf, size_t len, int line_idx, const char *needle,
                       const char *repl)
{
    size_t start = 0u;
    int idx = 0;
    while (idx < line_idx) {
        char *nl = (char *)memchr(buf + start, '\n', len - start);
        if (!nl) return -1;
        start = (size_t)(nl - buf) + 1u;
        idx++;
    }
    char *nl = (char *)memchr(buf + start, '\n', len - start);
    size_t end = nl ? (size_t)(nl - buf) : len;
    size_t nlen = strlen(needle);
    if (end - start < nlen) return -1;
    for (size_t i = start; i + nlen <= end; i++) {
        if (memcmp(buf + i, needle, nlen) == 0) {
            size_t rlen = strlen(repl);
            if (rlen != nlen) return -1;
            memcpy(buf + i, repl, rlen);
            return 0;
        }
    }
    return -1;
}

static int drop_last_line(char *buf, size_t *len)
{
    if (*len == 0u) return -1;
    size_t i = *len;
    if (buf[i - 1u] == '\n') i--;
    while (i > 0u && buf[i - 1u] != '\n') i--;
    if (i == 0u) return -1;
    *len = i;
    buf[i] = '\0';
    return 0;
}

/* Count corpus lines that start with "seq=" (one per rendered record). */
static uint64_t count_record_lines(const uint8_t *buf, size_t len)
{
    uint64_t n = 0u;
    size_t pos = 0u;
    while (pos < len) {
        if (len - pos >= 4u && memcmp(buf + pos, "seq=", 4u) == 0) n++;
        const uint8_t *nl = (const uint8_t *)memchr(buf + pos, '\n', len - pos);
        if (!nl) break;
        pos = (size_t)(nl - buf) + 1u;
    }
    return n;
}

/* Return the 0-based line index containing `needle`, or -1. */
static int find_line_with(const char *buf, size_t len, const char *needle)
{
    size_t nlen = strlen(needle);
    size_t start = 0u;
    int line = 0;
    while (start < len) {
        const char *nl = (const char *)memchr(buf + start, '\n', len - start);
        size_t end = nl ? (size_t)(nl - buf) : len;
        for (size_t i = start; i + nlen <= end; i++) {
            if (memcmp(buf + i, needle, nlen) == 0) return line;
        }
        if (!nl) break;
        start = end + 1u;
        line++;
    }
    return -1;
}

static uint64_t corpus_occurrences(const uint8_t *buf, size_t len,
                                   const char *needle)
{
    uint64_t n = 0u;
    size_t olen = strlen(needle);
    if (olen == 0u || len < olen) return 0u;
    for (size_t i = 0u; i + olen <= len; i++) {
        if (memcmp(buf + i, needle, olen) == 0) {
            n++;
            i += olen - 1u;
        }
    }
    return n;
}

static void test_valid(const char *dir)
{
    printf("[Case] valid verified trace ingests\n");
    WuBuOSResumeLog log;
    WuBuOSResumeConfig rcfg;
    CHECK(build_trace_log(&log, &rcfg, "wubuos-owner", "task-alpha", 8, 42u) == 0,
          "build trace log");
    char path[512];
    snprintf(path, sizeof(path), "%s/valid.jsonl", dir);
    CHECK(wubu_os_resume_export_jsonl(&log, path) == WUBU_OS_RESUME_OK,
          "export valid jsonl");

    WuBuWizardTraceIngestConfig cfg;
    base_config(&cfg, "wubuos-owner", "task-alpha", 100000u, 64u);
    cfg.expected_records = 8u;

    uint8_t *corpus = NULL;
    size_t corpus_len = 0u;
    WuBuWizardTraceIngestReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_wizard_trace_ingest_file(&cfg, path, &corpus, &corpus_len, &rep);
    CHECK(rc == WUBU_WIZARD_TRACE_OK, "valid ingest rc=%d (%s)", rc,
          wubu_wizard_trace_status_name(rc));
    if (rc == WUBU_WIZARD_TRACE_OK) {
        g_metrics.valid_accept++;
        g_metrics.total_records += rep.accepted;
        g_metrics.corpus_bytes = corpus_len;
        CHECK(rep.accepted == 8u && rep.rejected == 0u,
              "accepted=%llu rejected=%llu",
              (unsigned long long)rep.accepted,
              (unsigned long long)rep.rejected);
        CHECK(rep.allow_count + rep.deny_count == 8u,
              "allow+deny=%llu",
              (unsigned long long)(rep.allow_count + rep.deny_count));
        CHECK(rep.tool_step_count + rep.permission_count == 8u,
              "tool+perm=%llu",
              (unsigned long long)(rep.tool_step_count + rep.permission_count));
        CHECK(memcmp(rep.chain_head, log.head_hash,
                     WUBU_OS_RESUME_SHA256_BYTES) == 0,
              "chain head matches resume provenance");
        CHECK(corpus_len > 0u, "corpus non-empty");
        char *text = (char *)malloc(corpus_len + 1u);
        CHECK(text != NULL, "corpus text alloc");
        if (text) {
            memcpy(text, corpus, corpus_len);
            text[corpus_len] = '\0';
            CHECK(strstr(text, "wubu_wizard_trace") != NULL,
                  "corpus header schema");
            CHECK(strstr(text, "tool.0") != NULL, "corpus carries tool field");
            CHECK(strstr(text, "trace_head=") != NULL, "corpus carries head");
            free(text);
        }

        /* Repeat ingest must be byte-identical. */
        uint8_t *corpus2 = NULL;
        size_t corpus2_len = 0u;
        WuBuWizardTraceIngestReport rep2;
        memset(&rep2, 0, sizeof(rep2));
        int rc2 = wubu_wizard_trace_ingest_file(&cfg, path, &corpus2,
                                                &corpus2_len, &rep2);
        CHECK(rc2 == WUBU_WIZARD_TRACE_OK, "repeat ingest rc=%d", rc2);
        bool same = rc2 == WUBU_WIZARD_TRACE_OK && corpus2_len == corpus_len &&
                    memcmp(corpus2, corpus, corpus_len) == 0 &&
                    memcmp(rep2.corpus_digest, rep.corpus_digest,
                           WUBU_OS_RESUME_SHA256_BYTES) == 0;
        g_metrics.deterministic = same;
        CHECK(same, "corpus not deterministic across repeated ingest");
        wubu_wizard_trace_free(corpus2);
    }
    wubu_wizard_trace_free(corpus);
    wubu_os_resume_destroy(&log);

    /* Ingest with unpinned identity adopts record 0 and still verifies. */
    char *jsonl = NULL;
    size_t jsonl_len = 0u;
    CHECK(read_file(path, &jsonl, &jsonl_len) == 0, "read valid jsonl");
    if (jsonl) {
        WuBuWizardTraceIngestConfig open_cfg;
        wubu_wizard_trace_default_config(&open_cfg);
        open_cfg.expected_records = 8u;
        uint8_t *c2 = NULL;
        size_t c2_len = 0u;
        WuBuWizardTraceIngestReport r2;
        memset(&r2, 0, sizeof(r2));
        int rc3 = wubu_wizard_trace_ingest_buffer(&open_cfg, jsonl, jsonl_len,
                                                  &c2, &c2_len, &r2);
        CHECK(rc3 == WUBU_WIZARD_TRACE_OK && r2.accepted == 8u,
              "adopted-identity ingest rc=%d accepted=%llu", rc3,
              (unsigned long long)r2.accepted);
        wubu_wizard_trace_free(c2);
    }
    free(jsonl);
    (void)dir;
}

static int expect_reject(const char *jsonl, size_t len,
                         const WuBuWizardTraceIngestConfig *cfg, int want,
                         uint64_t *accept_counter)
{
    uint8_t *corpus = NULL;
    size_t corpus_len = 123u;
    WuBuWizardTraceIngestReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_wizard_trace_ingest_buffer(cfg, jsonl, len, &corpus,
                                             &corpus_len, &rep);
    if (rc == WUBU_WIZARD_TRACE_OK) {
        if (accept_counter) (*accept_counter)++;
    }
    bool ok = (rc == want) && corpus == NULL && corpus_len == 0u;
    CHECK(ok, "ingest rc=%d want=%d (%s) corpus=%p len=%zu", rc, want,
          wubu_wizard_trace_status_name(rc), (void *)corpus, corpus_len);
    wubu_wizard_trace_free(corpus);
    return rc;
}

static void test_tamper(const char *path, const WuBuWizardTraceIngestConfig *cfg)
{
    printf("[Case] tampered traces rejected\n");
    char *jsonl = NULL;
    size_t len = 0u;
    CHECK(read_file(path, &jsonl, &len) == 0, "read valid jsonl");
    if (!jsonl) return;

    struct {
        const char *name;
        int line;
        const char *needle;
        const char *repl;
        int want;
    } cases[] = {
        { "detail",        0, "verified step 0 latency ok",
                             "verified step X latency ok", WUBU_WIZARD_TRACE_EHASH },
        { "tool",          1, "tool.1", "tool.X", WUBU_WIZARD_TRACE_EHASH },
        { "seq",           2, "\"seq\":2", "\"seq\":5", WUBU_WIZARD_TRACE_EFORMAT },
        { "step",          3, "\"step\":4", "\"step\":9", WUBU_WIZARD_TRACE_EHASH },
        { "value",         4, "\"value\":13", "\"value\":14", WUBU_WIZARD_TRACE_EHASH },
        { "latency",       5, "\"latency_us\":62", "\"latency_us\":63",
                             WUBU_WIZARD_TRACE_EHASH },
        { "unknown_key",   6, "\"tool\":", "\"toxl\":", WUBU_WIZARD_TRACE_EFORMAT },
    };

    for (size_t i = 0u; i < sizeof(cases) / sizeof(cases[0]); i++) {
        char *copy = (char *)malloc(len + 1u);
        CHECK(copy != NULL, "copy alloc");
        if (!copy) continue;
        memcpy(copy, jsonl, len + 1u);
        int trc = tamper_line(copy, len, cases[i].line, cases[i].needle,
                              cases[i].repl);
        CHECK(trc == 0, "tamper %s substitution", cases[i].name);
        g_metrics.tamper_probes++;
        expect_reject(copy, len, cfg, cases[i].want, &g_metrics.tamper_accept);
        free(copy);
    }

    /* Hash tamper: flip a hex digit in record 1's hash. */
    char *copy = (char *)malloc(len + 1u);
    CHECK(copy != NULL, "hash copy alloc");
    if (copy) {
        memcpy(copy, jsonl, len + 1u);
        /* Locate the hash field on line 1 and flip its first digit. */
        size_t start = 0u;
        int line = 0;
        while (line < 1) {
            char *nl = (char *)memchr(copy + start, '\n', len - start);
            if (!nl) break;
            start = (size_t)(nl - copy) + 1u;
            line++;
        }
        char *hp = strstr(copy + start, "\"hash\":\"");
        CHECK(hp != NULL, "locate hash field");
        if (hp) {
            char *d = hp + strlen("\"hash\":\"");
            char got = d[0];
            d[0] = (got == '0') ? '1' : '0';
            g_metrics.tamper_probes++;
            expect_reject(copy, len, cfg, WUBU_WIZARD_TRACE_EHASH,
                          &g_metrics.tamper_accept);
        }
        free(copy);
    }

    /* prev_hash tamper: break the backward chain link on record 2 while the
     * record's own declared hash stays untouched. */
    char *copy3 = (char *)malloc(len + 1u);
    CHECK(copy3 != NULL, "prev_hash copy alloc");
    if (copy3) {
        memcpy(copy3, jsonl, len + 1u);
        size_t start = 0u;
        int line = 0;
        while (line < 2) {
            char *nl = (char *)memchr(copy3 + start, '\n', len - start);
            if (!nl) break;
            start = (size_t)(nl - copy3) + 1u;
            line++;
        }
        char *pp = strstr(copy3 + start, "\"prev_hash\":\"");
        CHECK(pp != NULL, "locate prev_hash field");
        if (pp) {
            char *d = pp + strlen("\"prev_hash\":\"");
            char got = d[0];
            d[0] = (got == '0') ? '1' : '0';
            g_metrics.tamper_probes++;
            expect_reject(copy3, len, cfg, WUBU_WIZARD_TRACE_EHASH,
                          &g_metrics.tamper_accept);
        }
        free(copy3);
    }

    /* Duplicate a key on line 0. */
    char *copy2 = (char *)malloc(len + 128u);
    if (copy2) {
        memcpy(copy2, jsonl, len + 1u);
        char *nl = strchr(copy2, '\n');
        if (nl) {
            /* Insert a duplicate "kind" key before the closing brace. */
            char *brace = nl - 1;
            const char *dup = ",\"kind\":\"tool_step\"";
            if (*brace == '}') {
                size_t dlen = strlen(dup);
                memmove(brace + dlen, brace, (size_t)(len - (size_t)(brace - copy2)) + 1u);
                memcpy(brace, dup, dlen);
                len += dlen;
                g_metrics.tamper_probes++;
                expect_reject(copy2, len, cfg, WUBU_WIZARD_TRACE_EFORMAT,
                              &g_metrics.tamper_accept);
            }
        }
        free(copy2);
    }
    free(jsonl);
}

static void test_torn(const char *path, const WuBuWizardTraceIngestConfig *cfg)
{
    printf("[Case] torn and truncated traces rejected\n");
    char *jsonl = NULL;
    size_t len = 0u;
    CHECK(read_file(path, &jsonl, &len) == 0, "read valid jsonl");
    if (!jsonl) return;

    /* Empty input. */
    g_metrics.torn_probes++;
    expect_reject("", 0u, cfg, WUBU_WIZARD_TRACE_ETORN, &g_metrics.torn_accept);

    /* Missing final newline (mid-append tear). */
    for (size_t cut = 1u; cut <= 12u && cut < len; cut += 5u) {
        g_metrics.torn_probes++;
        expect_reject(jsonl, len - cut, cfg, WUBU_WIZARD_TRACE_ETORN,
                      &g_metrics.torn_accept);
    }

    /* Cleanly dropped tail: only a pinned head or expected count catches it. */
    char *copy = (char *)malloc(len + 1u);
    CHECK(copy != NULL, "tail copy alloc");
    if (copy) {
        memcpy(copy, jsonl, len + 1u);
        size_t dlen = len;
        int drc = drop_last_line(copy, &dlen);
        CHECK(drc == 0, "drop last line");

        WuBuWizardTraceIngestConfig unpinned = *cfg;
        unpinned.pin_head = false;
        unpinned.expected_records = 0u;
        uint8_t *c = NULL;
        size_t clen = 0u;
        WuBuWizardTraceIngestReport rep;
        memset(&rep, 0, sizeof(rep));
        int rc = wubu_wizard_trace_ingest_buffer(&unpinned, copy, dlen, &c, &clen,
                                                 &rep);
        CHECK(rc == WUBU_WIZARD_TRACE_OK && rep.accepted == 7u,
              "unpinned truncated chain accepts 7 (rc=%d)", rc);
        wubu_wizard_trace_free(c);

        WuBuWizardTraceIngestConfig by_count = *cfg;
        by_count.expected_records = 8u;
        g_metrics.torn_probes++;
        expect_reject(copy, dlen, &by_count, WUBU_WIZARD_TRACE_ETORN,
                      &g_metrics.torn_accept);

        WuBuWizardTraceIngestConfig pinned = *cfg;
        pinned.pin_head = true;
        uint8_t head[WUBU_OS_RESUME_SHA256_BYTES];
        WuBuWizardTraceIngestConfig full = *cfg;
        full.pin_head = false;
        full.expected_records = 0u;
        uint8_t *fc = NULL;
        size_t fclen = 0u;
        WuBuWizardTraceIngestReport frep;
        memset(&frep, 0, sizeof(frep));
        int frc = wubu_wizard_trace_ingest_buffer(&full, jsonl, len, &fc, &fclen,
                                                  &frep);
        CHECK(frc == WUBU_WIZARD_TRACE_OK, "full ingest for head pin");
        memcpy(head, frep.chain_head, sizeof(head));
        wubu_wizard_trace_free(fc);
        pinned.expected_head_hash = head;
        g_metrics.torn_probes++;
        expect_reject(copy, dlen, &pinned, WUBU_WIZARD_TRACE_EHASH,
                      &g_metrics.torn_accept);
        free(copy);
    }
    free(jsonl);
}

static void test_schema_and_cross_task(const char *path,
                                       const WuBuWizardTraceIngestConfig *cfg)
{
    printf("[Case] schema and cross-task checks\n");
    char *jsonl = NULL;
    size_t len = 0u;
    CHECK(read_file(path, &jsonl, &len) == 0, "read valid jsonl");
    if (!jsonl) return;

    /* Wrong schema string (same length so offsets stay stable). */
    char *copy = (char *)malloc(len + 1u);
    CHECK(copy != NULL, "schema copy alloc");
    if (copy) {
        memcpy(copy, jsonl, len + 1u);
        CHECK(tamper_line(copy, len, 0, "wubu_wizard_trace",
                          "wubu_other_trace_") == 0, "schema tamper");
        g_metrics.schema_probes++;
        expect_reject(copy, len, cfg, WUBU_WIZARD_TRACE_ESCHEMA,
                      &g_metrics.schema_accept);
        free(copy);
    }

    /* Cross-task owner pin. */
    WuBuWizardTraceIngestConfig wrong_owner = *cfg;
    wrong_owner.owner = "other-owner";
    g_metrics.cross_task_probes++;
    expect_reject(jsonl, len, &wrong_owner, WUBU_WIZARD_TRACE_EOWNER,
                  &g_metrics.cross_task_accept);

    /* Cross-task task pin. */
    WuBuWizardTraceIngestConfig wrong_task = *cfg;
    wrong_task.task_id = "task-beta";
    g_metrics.cross_task_probes++;
    expect_reject(jsonl, len, &wrong_task, WUBU_WIZARD_TRACE_ETASK,
                  &g_metrics.cross_task_accept);

    /* Mixed task ids inside one export (unpinned caller). */
    char *copy2 = (char *)malloc(len + 1u);
    CHECK(copy2 != NULL, "mixed copy alloc");
    if (copy2) {
        memcpy(copy2, jsonl, len + 1u);
        CHECK(tamper_line(copy2, len, 2, "\"task_id\":\"task-alpha\"",
                          "\"task_id\":\"task-beta_\"") == 0,
              "mixed task substitution");
        WuBuWizardTraceIngestConfig open_cfg;
        wubu_wizard_trace_default_config(&open_cfg);
        g_metrics.cross_task_probes++;
        expect_reject(copy2, len, &open_cfg, WUBU_WIZARD_TRACE_ETASK,
                      &g_metrics.cross_task_accept);
        free(copy2);
    }
    free(jsonl);
}

static void test_bounds_and_config(const char *path,
                                   const WuBuWizardTraceIngestConfig *cfg)
{
    printf("[Case] step bounds and config validation\n");
    WuBuWizardTraceIngestConfig tight = *cfg;
    tight.max_step = 3u;
    uint8_t *c = NULL;
    size_t clen = 0u;
    WuBuWizardTraceIngestReport rep;
    memset(&rep, 0, sizeof(rep));
    char *jsonl = NULL;
    size_t len = 0u;
    CHECK(read_file(path, &jsonl, &len) == 0, "read valid jsonl");
    int rc = wubu_wizard_trace_ingest_buffer(&tight, jsonl, len, &c, &clen, &rep);
    CHECK(rc == WUBU_WIZARD_TRACE_EBOUND, "step bound rc=%d", rc);
    wubu_wizard_trace_free(c);
    free(jsonl);

    WuBuWizardTraceIngestConfig bad = *cfg;
    bad.min_step = 9u;
    bad.max_step = 3u;
    CHECK(wubu_wizard_trace_validate_config(&bad) == WUBU_WIZARD_TRACE_EBOUND,
          "min>max rejected");

    WuBuWizardTraceIngestConfig zero = *cfg;
    zero.max_records = 0u;
    CHECK(wubu_wizard_trace_validate_config(&zero) == WUBU_WIZARD_TRACE_EINVAL,
          "max_records=0 rejected");

    WuBuWizardTraceIngestConfig pin = *cfg;
    pin.pin_head = true;
    pin.expected_head_hash = NULL;
    CHECK(wubu_wizard_trace_validate_config(&pin) == WUBU_WIZARD_TRACE_EINVAL,
          "pin without head rejected");

    WuBuWizardTraceIngestConfig too_many = *cfg;
    too_many.max_records = 4u;
    uint8_t *c2 = NULL;
    size_t c2len = 0u;
    WuBuWizardTraceIngestReport r2;
    memset(&r2, 0, sizeof(r2));
    char *jsonl2 = NULL;
    size_t len2 = 0u;
    CHECK(read_file(path, &jsonl2, &len2) == 0, "read valid jsonl 2");
    rc = wubu_wizard_trace_ingest_buffer(&too_many, jsonl2, len2, &c2, &c2len, &r2);
    CHECK(rc == WUBU_WIZARD_TRACE_EBOUND, "max_records bound rc=%d", rc);
    wubu_wizard_trace_free(c2);
    free(jsonl2);
}

static void test_write_file(const char *dir, const char *jsonl_path)
{
    printf("[Case] ingest_to_file writes readable corpus\n");
    char out[512];
    snprintf(out, sizeof(out), "%s/corpus.txt", dir);
    WuBuWizardTraceIngestConfig cfg;
    base_config(&cfg, "wubuos-owner", "task-alpha", 100000u, 64u);
    WuBuWizardTraceIngestReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_wizard_trace_ingest_to_file(&cfg, jsonl_path, out, &rep);
    CHECK(rc == WUBU_WIZARD_TRACE_OK, "ingest_to_file rc=%d", rc);
    if (rc == WUBU_WIZARD_TRACE_OK) {
        struct stat st;
        CHECK(stat(out, &st) == 0 && (uint64_t)st.st_size == rep.corpus_bytes,
              "written corpus size matches");
    } else {
        /* No corpus may be written when verification fails. */
        struct stat st;
        CHECK(stat(out, &st) != 0, "no corpus on failure");
    }
}

/* Outcome-aware ingestion: keep-all / allow-only / partition / tamper / empty. */
static void test_outcome_policy(const char *dir, const char *valid_path)
{
    printf("[Case] outcome policy: allow-only, partition, keep-all, tamper, empty\n");
    char *jsonl = NULL;
    size_t len = 0u;
    CHECK(read_file(valid_path, &jsonl, &len) == 0, "read outcome fixture");
    if (!jsonl) return;

    WuBuWizardTraceIngestConfig base;
    base_config(&base, "wubuos-owner", "task-alpha", 100000u, 64u);
    base.expected_records = 8u;

    uint8_t full_head[WUBU_OS_RESUME_SHA256_BYTES];
    memset(full_head, 0, sizeof(full_head));

    /* Keep-all must reproduce the historical corpus byte-for-byte (8-record
     * seed-42 fixture: 1022 bytes, digest 304eedf7...dec57d). */
    {
        WuBuWizardTraceIngestConfig cfg = base;
        cfg.outcome_policy = WUBU_WIZARD_TRACE_OUTCOME_KEEP_ALL;
        uint8_t *corpus = NULL;
        size_t clen = 0u;
        WuBuWizardTraceIngestReport rep;
        memset(&rep, 0, sizeof(rep));
        int rc = wubu_wizard_trace_ingest_buffer(&cfg, jsonl, len, &corpus,
                                                 &clen, &rep);
        char hex[WUBU_OS_RESUME_HASH_HEX];
        wubu_wizard_trace_format_hex(rep.corpus_digest, hex);
        bool ok = rc == WUBU_WIZARD_TRACE_OK && clen == 1022u &&
                  rep.records_kept == 8u && rep.records_filtered == 0u &&
                  strcmp(hex,
                         "304eedf71dacd4436cabb6bb46ee4ec4e2dc1b397975bb03ef910eadb9dec57d") == 0;
        g_metrics.keep_all_identical = ok;
        CHECK(ok, "keep-all byte-identical to historical corpus rc=%d bytes=%zu digest=%s",
              rc, clen, hex);
        memcpy(full_head, rep.chain_head, sizeof(full_head));
        wubu_wizard_trace_free(corpus);
    }

    WuBuWizardTraceIngestConfig allow_cfg = base;
    allow_cfg.outcome_policy = WUBU_WIZARD_TRACE_OUTCOME_ALLOW_ONLY;

    /* Allow-only excludes every deny record while verification still covers
     * the entire chain (head and accepted count match keep-all). */
    {
        uint8_t *corpus = NULL;
        size_t clen = 0u;
        WuBuWizardTraceIngestReport rep;
        memset(&rep, 0, sizeof(rep));
        int rc = wubu_wizard_trace_ingest_buffer(&allow_cfg, jsonl, len,
                                                 &corpus, &clen, &rep);
        CHECK(rc == WUBU_WIZARD_TRACE_OK, "allow-only rc=%d", rc);
        if (rc == WUBU_WIZARD_TRACE_OK) {
            g_metrics.allow_records = rep.records_kept;
            g_metrics.deny_records = rep.records_filtered;
            g_metrics.allow_corpus_bytes = rep.allow_corpus_bytes;
            g_metrics.deny_corpus_bytes = rep.deny_corpus_bytes;
            wubu_wizard_trace_format_hex(rep.allow_corpus_digest,
                                         g_metrics.allow_corpus_sha256);
            wubu_wizard_trace_format_hex(rep.deny_corpus_digest,
                                         g_metrics.deny_corpus_sha256);

            CHECK(rep.accepted == 8u, "allow-only accepted=%llu",
                  (unsigned long long)rep.accepted);
            CHECK(rep.allow_count == 3u && rep.deny_count == 5u,
                  "allow-only counts allow=%llu deny=%llu",
                  (unsigned long long)rep.allow_count,
                  (unsigned long long)rep.deny_count);
            CHECK(rep.records_kept == 3u && rep.records_filtered == 5u,
                  "allow-only kept=%llu filtered=%llu",
                  (unsigned long long)rep.records_kept,
                  (unsigned long long)rep.records_filtered);
            CHECK(memcmp(rep.chain_head, full_head,
                         WUBU_OS_RESUME_SHA256_BYTES) == 0,
                  "allow-only head still covers full trace");
            CHECK(memcmp(rep.corpus_digest, rep.allow_corpus_digest,
                         WUBU_OS_RESUME_SHA256_BYTES) == 0,
                  "allow-only corpus digest equals allow digest");
            CHECK(memcmp(rep.allow_corpus_digest, rep.deny_corpus_digest,
                         WUBU_OS_RESUME_SHA256_BYTES) != 0,
                  "allow and deny digests differ");
            CHECK(corpus_occurrences(corpus, clen, "outcome=deny") == 0u,
                  "allow-only corpus has no deny records");
            CHECK(corpus_occurrences(corpus, clen, "outcome=allow") == 3u,
                  "allow-only corpus has 3 allow records");
            CHECK(count_record_lines(corpus, clen) == 3u,
                  "allow-only record line count 3");
            CHECK(clen == rep.allow_corpus_bytes,
                  "allow-only corpus bytes match report");
            char head_hex[WUBU_OS_RESUME_HASH_HEX];
            wubu_wizard_trace_format_hex(full_head, head_hex);
            char *text = (char *)malloc(clen + 1u);
            CHECK(text != NULL, "allow-only text alloc");
            if (text) {
                memcpy(text, corpus, clen);
                text[clen] = '\0';
                CHECK(strstr(text, "records=3") != NULL,
                      "allow-only header records=3");
                CHECK(strstr(text, head_hex) != NULL,
                      "allow-only header carries full trace head");
                free(text);
            }
        }
        wubu_wizard_trace_free(corpus);
    }

    /* Partition writes two disjoint deterministic corpora whose record
     * counts sum to the verified total. */
    {
        WuBuWizardTraceIngestConfig cfg = base;
        cfg.outcome_policy = WUBU_WIZARD_TRACE_OUTCOME_PARTITION;
        uint8_t *ac = NULL;
        uint8_t *dc = NULL;
        size_t alen = 0u;
        size_t dlen = 0u;
        WuBuWizardTraceIngestReport rep;
        memset(&rep, 0, sizeof(rep));
        g_metrics.partition_probes++;
        int rc = wubu_wizard_trace_ingest_partition_buffer(
            &cfg, jsonl, len, &ac, &alen, &dc, &dlen, &rep);
        CHECK(rc == WUBU_WIZARD_TRACE_OK, "partition rc=%d", rc);
        if (rc == WUBU_WIZARD_TRACE_OK) {
            uint64_t a_rec = count_record_lines(ac, alen);
            uint64_t d_rec = count_record_lines(dc, dlen);
            bool distinct = memcmp(rep.allow_corpus_digest,
                                   rep.deny_corpus_digest,
                                   WUBU_OS_RESUME_SHA256_BYTES) != 0;
            bool sum_ok = (a_rec + d_rec) == rep.accepted;
            bool ok = alen > 0u && dlen > 0u && distinct && sum_ok &&
                      a_rec == rep.allow_count && d_rec == rep.deny_count &&
                      corpus_occurrences(ac, alen, "outcome=deny") == 0u &&
                      corpus_occurrences(dc, dlen, "outcome=allow") == 0u &&
                      memcmp(rep.chain_head, full_head,
                             WUBU_OS_RESUME_SHA256_BYTES) == 0;
            if (!ok) g_metrics.partition_mismatch++;
            CHECK(ok, "partition distinct/sum: allow=%llu deny=%llu total=%llu",
                  (unsigned long long)a_rec, (unsigned long long)d_rec,
                  (unsigned long long)rep.accepted);

            /* Repeated partition must be byte-identical. */
            uint8_t *ac2 = NULL;
            uint8_t *dc2 = NULL;
            size_t alen2 = 0u;
            size_t dlen2 = 0u;
            WuBuWizardTraceIngestReport rep2;
            memset(&rep2, 0, sizeof(rep2));
            int rc2 = wubu_wizard_trace_ingest_partition_buffer(
                &cfg, jsonl, len, &ac2, &alen2, &dc2, &dlen2, &rep2);
            bool same = rc2 == WUBU_WIZARD_TRACE_OK && alen2 == alen &&
                        dlen2 == dlen &&
                        memcmp(ac2, ac, alen) == 0 &&
                        memcmp(dc2, dc, dlen) == 0 &&
                        memcmp(rep2.allow_corpus_digest, rep.allow_corpus_digest,
                               WUBU_OS_RESUME_SHA256_BYTES) == 0 &&
                        memcmp(rep2.deny_corpus_digest, rep.deny_corpus_digest,
                               WUBU_OS_RESUME_SHA256_BYTES) == 0;
            CHECK(same, "partition deterministic across repeats");
            wubu_wizard_trace_free(ac2);
            wubu_wizard_trace_free(dc2);
        }
        wubu_wizard_trace_free(ac);
        wubu_wizard_trace_free(dc);
    }

    /* A tampered deny record is still rejected under allow-only: filtering
     * never bypasses whole-trace verification. */
    {
        int deny_line = find_line_with(jsonl, len, "\"outcome\":\"deny\"");
        CHECK(deny_line >= 0, "locate deny record");
        if (deny_line >= 0) {
            char *copy = (char *)malloc(len + 1u);
            CHECK(copy != NULL, "deny tamper copy alloc");
            if (copy) {
                memcpy(copy, jsonl, len + 1u);
                int trc = tamper_line(copy, len, deny_line, "verified step",
                                      "VERIFIED STEP");
                CHECK(trc == 0, "tamper deny detail substitution");
                g_metrics.outcome_probes++;
                expect_reject(copy, len, &allow_cfg,
                              WUBU_WIZARD_TRACE_EHASH,
                              &g_metrics.outcome_accept);
                free(copy);
            }
        }
    }

    /* Empty-result policies fail closed (no silent empty corpus). */
    {
        WuBuWizardTraceIngestConfig empty_cfg = allow_cfg;
        empty_cfg.expected_records = 0u;
        char path[512];
        snprintf(path, sizeof(path), "%s/all_deny.jsonl", dir);
        WuBuOSResumeLog log;
        WuBuOSResumeConfig rcfg;
        CHECK(build_uniform_trace_log(&log, &rcfg, "wubuos-owner", "task-alpha",
                                      4, WUBU_OS_PROV_DENY) == 0,
              "build all-deny trace");
        CHECK(wubu_os_resume_export_jsonl(&log, path) == WUBU_OS_RESUME_OK,
              "export all-deny trace");
        wubu_os_resume_destroy(&log);
        char *djsonl = NULL;
        size_t dlen = 0u;
        CHECK(read_file(path, &djsonl, &dlen) == 0, "read all-deny trace");
        if (djsonl) {
            g_metrics.empty_probes++;
            expect_reject(djsonl, dlen, &empty_cfg,
                          WUBU_WIZARD_TRACE_EEMPTY, &g_metrics.empty_accept);
            free(djsonl);
        }

        char apath[512];
        snprintf(apath, sizeof(apath), "%s/all_allow.jsonl", dir);
        CHECK(build_uniform_trace_log(&log, &rcfg, "wubuos-owner", "task-alpha",
                                      4, WUBU_OS_PROV_ALLOW) == 0,
              "build all-allow trace");
        CHECK(wubu_os_resume_export_jsonl(&log, apath) == WUBU_OS_RESUME_OK,
              "export all-allow trace");
        wubu_os_resume_destroy(&log);
        char *ajsonl = NULL;
        size_t alen = 0u;
        CHECK(read_file(apath, &ajsonl, &alen) == 0, "read all-allow trace");
        if (ajsonl) {
            /* allow-only accepts the all-allow trace. */
            uint8_t *ac = NULL;
            size_t aclen = 0u;
            WuBuWizardTraceIngestReport arep;
            memset(&arep, 0, sizeof(arep));
            int arc = wubu_wizard_trace_ingest_buffer(
                &empty_cfg, ajsonl, alen, &ac, &aclen, &arep);
            CHECK(arc == WUBU_WIZARD_TRACE_OK && arep.records_kept == 4u,
                  "all-allow allow-only rc=%d kept=%llu", arc,
                  (unsigned long long)arep.records_kept);
            wubu_wizard_trace_free(ac);

            /* partition fails closed when one side is empty. */
            WuBuWizardTraceIngestConfig pcfg = empty_cfg;
            pcfg.outcome_policy = WUBU_WIZARD_TRACE_OUTCOME_PARTITION;
            uint8_t *pac = NULL;
            uint8_t *pdc = NULL;
            size_t paclen = 0u;
            size_t pdclen = 0u;
            WuBuWizardTraceIngestReport prep;
            memset(&prep, 0, sizeof(prep));
            int prc = wubu_wizard_trace_ingest_partition_buffer(
                &pcfg, ajsonl, alen, &pac, &paclen, &pdc, &pdclen, &prep);
            g_metrics.empty_probes++;
            bool ok = prc == WUBU_WIZARD_TRACE_EEMPTY && pac == NULL &&
                      pdc == NULL && paclen == 0u && pdclen == 0u;
            if (!ok) g_metrics.empty_accept++;
            CHECK(ok, "empty partition fails closed rc=%d", prc);
            wubu_wizard_trace_free(pac);
            wubu_wizard_trace_free(pdc);
            free(ajsonl);
        }
    }
    free(jsonl);
}

/* Emit a deterministic verified trace for the live ingest measurement. */
static int emit_trace(const char *path, int records, uint64_t seed,
                      const char *owner, const char *task)
{
    if (records < 1) records = 1;
    WuBuOSResumeLog log;
    WuBuOSResumeConfig rcfg;
    if (build_trace_log(&log, &rcfg, owner && owner[0] ? owner : "wubuos-owner",
                        task && task[0] ? task : "task-alpha", records, seed) != 0) {
        fprintf(stderr, "emit-trace: failed to build provenance log\n");
        return 1;
    }
    int rc = wubu_os_resume_export_jsonl(&log, path);
    char hex[WUBU_OS_RESUME_HASH_HEX];
    wubu_os_resume_hex(log.head_hash, WUBU_OS_RESUME_SHA256_BYTES, hex, sizeof(hex));
    if (rc != WUBU_OS_RESUME_OK) {
        fprintf(stderr, "emit-trace: export failed rc=%d\n", rc);
        wubu_os_resume_destroy(&log);
        return 1;
    }
    printf("{\"trace\":\"%s\",\"records\":%d,\"head\":\"%s\"}\n",
           path, records, hex);
    wubu_os_resume_destroy(&log);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc >= 3 && strcmp(argv[1], "--emit-trace") == 0) {
        int records = (argc >= 4) ? atoi(argv[3]) : 24;
        uint64_t seed = (argc >= 5) ? strtoull(argv[4], NULL, 10) : 42u;
        const char *owner = (argc >= 6) ? argv[5] : "wubuos-owner";
        const char *task = (argc >= 7) ? argv[6] : "task-alpha";
        return emit_trace(argv[2], records, seed, owner, task);
    }

    char dir[256];
    snprintf(dir, sizeof(dir), "/tmp/wubu_trace_ingest_test_%ld", (long)getpid());
    (void)mkdir(dir, 0755);

    char valid_path[512];
    snprintf(valid_path, sizeof(valid_path), "%s/valid.jsonl", dir);
    {
        WuBuOSResumeLog log;
        WuBuOSResumeConfig rcfg;
        CHECK(build_trace_log(&log, &rcfg, "wubuos-owner", "task-alpha", 8, 42u) == 0,
              "build valid trace for cases");
        CHECK(wubu_os_resume_export_jsonl(&log, valid_path) == WUBU_OS_RESUME_OK,
              "export valid trace for cases");
        wubu_os_resume_destroy(&log);
    }

    test_valid(dir);
    WuBuWizardTraceIngestConfig cfg;
    base_config(&cfg, "wubuos-owner", "task-alpha", 100000u, 64u);
    cfg.expected_records = 8u;
    test_tamper(valid_path, &cfg);
    test_torn(valid_path, &cfg);
    test_schema_and_cross_task(valid_path, &cfg);
    test_bounds_and_config(valid_path, &cfg);
    test_write_file(dir, valid_path);
    test_outcome_policy(dir, valid_path);

    g_metrics.finite = true;
    char report[2048];
    snprintf(report, sizeof(report),
        "{\"schema\":\"wubu.wizard_trace_ingest.gate/1\","
        "\"valid_accept\":%llu,\"tamper_probes\":%llu,\"tamper_accept\":%llu,"
        "\"torn_probes\":%llu,\"torn_accept\":%llu,"
        "\"cross_task_probes\":%llu,\"cross_task_accept\":%llu,"
        "\"schema_probes\":%llu,\"schema_accept\":%llu,"
        "\"outcome_probes\":%llu,\"outcome_accept\":%llu,"
        "\"empty_probes\":%llu,\"empty_accept\":%llu,"
        "\"partition_probes\":%llu,\"partition_mismatch\":%llu,"
        "\"allow_records\":%llu,\"deny_records\":%llu,"
        "\"allow_corpus_bytes\":%llu,\"allow_corpus_sha256\":\"%s\","
        "\"deny_corpus_bytes\":%llu,\"deny_corpus_sha256\":\"%s\","
        "\"corpus_bytes\":%llu,\"records\":%llu,"
        "\"deterministic\":%s,\"keep_all_identical\":%s,"
        "\"assembled_cases\":%d,\"assembled_passed\":%d,\"finite\":%s}\n",
        (unsigned long long)g_metrics.valid_accept,
        (unsigned long long)g_metrics.tamper_probes,
        (unsigned long long)g_metrics.tamper_accept,
        (unsigned long long)g_metrics.torn_probes,
        (unsigned long long)g_metrics.torn_accept,
        (unsigned long long)g_metrics.cross_task_probes,
        (unsigned long long)g_metrics.cross_task_accept,
        (unsigned long long)g_metrics.schema_probes,
        (unsigned long long)g_metrics.schema_accept,
        (unsigned long long)g_metrics.outcome_probes,
        (unsigned long long)g_metrics.outcome_accept,
        (unsigned long long)g_metrics.empty_probes,
        (unsigned long long)g_metrics.empty_accept,
        (unsigned long long)g_metrics.partition_probes,
        (unsigned long long)g_metrics.partition_mismatch,
        (unsigned long long)g_metrics.allow_records,
        (unsigned long long)g_metrics.deny_records,
        (unsigned long long)g_metrics.allow_corpus_bytes,
        g_metrics.allow_corpus_sha256,
        (unsigned long long)g_metrics.deny_corpus_bytes,
        g_metrics.deny_corpus_sha256,
        (unsigned long long)g_metrics.corpus_bytes,
        (unsigned long long)g_metrics.total_records,
        g_metrics.deterministic ? "true" : "false",
        g_metrics.keep_all_identical ? "true" : "false",
        g_fail + g_pass, g_pass,
        g_metrics.finite ? "true" : "false");
    printf("WUBU_WIZARD_TRACE_INGEST_GATE_JSON %s", report);
    printf("assertions: %d passed, %d failed\n", g_pass, g_fail);

    /* Best-effort cleanup of the temp fixture files. */
    char cmd[600];
    snprintf(cmd, sizeof(cmd), "rm -rf %s", dir);
    if (system(cmd) == 0) {}
    return g_fail == 0 ? 0 : 1;
}
