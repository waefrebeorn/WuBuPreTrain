/*
 * test_wubu_os_agent_trace.c -- Phase 21 Lane 23: verified wizard-trace export
 * from live wubuos agent turns.
 *
 * Covers:
 *   - per-turn trace journal record replay (new journal format)
 *   - legacy 24-byte WUBU_OS_AGENT_MUT_TURN journals still replay bit-identically
 *   - wubu_os_agent_export_wizard_trace_buffer / _file produce canonical JSONL
 *     accepted by wubu_wizard_trace_ingest_buffer with zero rejections
 *   - repeated exports are byte-identical; corpus digest is deterministic
 *   - tampered / truncated / broken-chain traces are rejected fail-closed
 *   - rejected tool expressions export a deny outcome that chains correctly
 *   - empty and over-long expressions are bounded and escaped
 *
 * Emits WUBU_OS_AGENT_TRACE_GATE_JSON for scripts/wubu_os_agent_trace_gate.py.
 */
#include "wubu_kvfs_pager.h"
#include "wubu_os_agent.h"
#include "wubu_os_resume.h"
#include "wubu_wizard_trace_ingest.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

/* ------------------------------------------------------------------------- */
/* Helpers                                                                   */
/* ------------------------------------------------------------------------- */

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
            snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
            (void)rm_rf(child);
        }
        (void)closedir(d);
        return rmdir(path);
    }
    return unlink(path);
}

static void make_workspace(char *buf, size_t cap, const char *tag)
{
    snprintf(buf, cap, "/tmp/wubuos_agent_trace_test_%ld_%s", (long)getpid(), tag);
    (void)rm_rf(buf);
    (void)mkdir(buf, 0755);
}

static void agent_cfg(WuBuOSAgentCfg *cfg, const char *root, uint32_t max_turns)
{
    wubu_os_agent_default_config(cfg);
    snprintf(cfg->workspace_root, sizeof(cfg->workspace_root), "%s", root);
    cfg->max_turns = max_turns;
    cfg->context_resets = 3u;
    cfg->kv_budget_pages = 64u;
    cfg->interior_bound = 0.80;
    cfg->continuation_max_bytes = 1u << 20;
    cfg->needle_count = 8u;
    cfg->seed = 42u;
    cfg->journal_enabled = true;
    cfg->sync_on_write = false;
    cfg->os.queue_depth = 16u;
    cfg->os.workers = 4u;
    cfg->os.kv_d_model = 16u;
    cfg->os.kv_page_tokens = 256u;
    cfg->os.kv_ram_pages = 16u;
    cfg->os.kv_max_ctx = 16384u;
    cfg->os.kv_max_gen = 1024u;
    cfg->os.kv_output_ring = 64u;
    cfg->os.kv_budget_bytes = 4u * 1024u * 1024u;
    cfg->os.kv_journal = true;
    cfg->os.kv_sync = false;
    cfg->os.kv_recover = true;
}

static void trace_cfg(WuBuOSAgentTraceConfig *cfg, const char *owner,
                      const char *task)
{
    wubu_os_agent_trace_default_config(cfg);
    cfg->owner = owner;
    cfg->task_id = task;
}

static void put_u32_le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void put_u64_le(uint8_t *p, uint64_t v)
{
    put_u32_le(p, (uint32_t)(v & 0xFFFFFFFFull));
    put_u32_le(p + 4, (uint32_t)(v >> 32));
}

static int write_all_fd(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0u;
    while (off < len) {
        ssize_t n = write(fd, p + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        off += (size_t)n;
    }
    return 0;
}

static int append_journal_record(int fd, uint8_t kind, uint32_t seq,
                                 const void *payload, size_t payload_len)
{
    uint8_t hdr[18];
    memset(hdr, 0, sizeof(hdr));
    memcpy(hdr, "WAGJ", 4u);
    hdr[4] = kind;
    put_u32_le(hdr + 6, (uint32_t)payload_len);
    put_u32_le(hdr + 10, wubu_kvfs_pager_crc32c(payload, payload_len));
    put_u32_le(hdr + 14, seq);

    size_t combined_len = sizeof(hdr) + payload_len;
    uint8_t *combined = (uint8_t *)malloc(combined_len);
    if (!combined) return -1;
    memcpy(combined, hdr, sizeof(hdr));
    if (payload_len > 0u) memcpy(combined + sizeof(hdr), payload, payload_len);

    uint8_t trl[8];
    memcpy(trl, "WAGC", 4u);
    put_u32_le(trl + 4, wubu_kvfs_pager_crc32c(combined, combined_len));
    free(combined);

    if (write_all_fd(fd, hdr, sizeof(hdr)) != 0) return -1;
    if (payload_len > 0u && write_all_fd(fd, payload, payload_len) != 0) return -1;
    if (write_all_fd(fd, trl, sizeof(trl)) != 0) return -1;
    return 0;
}

static int write_legacy_journal(const char *ws)
{
    char path[1024];
    snprintf(path, sizeof(path), "%s/continuation.txt.journal", ws);

    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return -1;

    const char *memory = "legacy-memory";
    if (append_journal_record(fd, (uint8_t)WUBU_OS_AGENT_MUT_APPEND, 0u,
                              memory, strlen(memory)) != 0) {
        (void)close(fd);
        return -1;
    }

    uint8_t turn_a[24];
    memset(turn_a, 0, sizeof(turn_a));
    put_u32_le(turn_a, 1u);
    put_u32_le(turn_a + 4u, 1u);
    put_u32_le(turn_a + 8u, 0u);
    put_u64_le(turn_a + 16u, 42u);
    if (append_journal_record(fd, (uint8_t)WUBU_OS_AGENT_MUT_TURN, 1u,
                              turn_a, sizeof(turn_a)) != 0) {
        (void)close(fd);
        return -1;
    }

    uint8_t turn_b[24];
    memset(turn_b, 0, sizeof(turn_b));
    put_u32_le(turn_b, 2u);
    put_u32_le(turn_b + 4u, 1u);
    put_u32_le(turn_b + 8u, 1u);
    put_u64_le(turn_b + 16u, 0u);
    if (append_journal_record(fd, (uint8_t)WUBU_OS_AGENT_MUT_TURN, 2u,
                              turn_b, sizeof(turn_b)) != 0) {
        (void)close(fd);
        return -1;
    }
    return close(fd);
}

static char *read_file_all(const char *path, size_t *out_len)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    size_t n = (size_t)sz;
    char *buf = (char *)malloc(n + 1u);
    if (!buf) { fclose(fp); return NULL; }
    size_t got = n ? fread(buf, 1u, n, fp) : 0u;
    fclose(fp);
    if (got != n) { free(buf); return NULL; }
    buf[n] = '\0';
    *out_len = n;
    return buf;
}

static int ingest_trace(const char *jsonl, size_t len,
                        const char *owner, const char *task,
                        uint64_t expected_records,
                        uint8_t **corpus, size_t *corpus_len,
                        WuBuWizardTraceIngestReport *report)
{
    WuBuWizardTraceIngestConfig cfg;
    wubu_wizard_trace_default_config(&cfg);
    cfg.owner = owner;
    cfg.task_id = task;
    cfg.expected_records = expected_records;
    return wubu_wizard_trace_ingest_buffer(&cfg, jsonl, len,
                                           corpus, corpus_len, report);
}

static char *find_last_line(char *buf, size_t len, size_t *line_start)
{
    if (!buf || len == 0u) return NULL;
    size_t p = len;
    if (p > 0u && buf[p - 1u] == '\n') p--;
    while (p > 0u && buf[p - 1u] != '\n') p--;
    *line_start = p;
    return buf + p;
}

static bool buffer_has_token(const char *buf, size_t len, const char *token)
{
    size_t tlen = strlen(token);
    if (tlen == 0u || tlen > len) return false;
    for (size_t i = 0u; i + tlen <= len; i++) {
        if (memcmp(buf + i, token, tlen) == 0) return true;
    }
    return false;
}

/* ------------------------------------------------------------------------- */
/* Report                                                                    */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint64_t records;
    uint64_t accepted;
    uint64_t rejected;
    uint64_t allow_records;
    uint64_t deny_records;
    bool deterministic;
    bool file_deterministic;
    bool tamper_rejected;
    bool truncate_rejected;
    bool clean_drop_rejected;
    bool absent_chain_rejected;
    bool old_journal_replay_ok;
    bool old_journal_reset_ok;
    bool old_journal_no_trace;
    bool new_journal_recover_ok;
    bool new_journal_reset_ok;
    bool deny_outcome_ok;
    bool empty_turn_bounded;
    bool overlong_bounded;
    bool config_validation_ok;
    uint8_t chain_head[WUBU_OS_AGENT_SHA256_BYTES];
    uint8_t corpus_digest[WUBU_OS_AGENT_SHA256_BYTES];
} TraceMetrics;

static void hash_hex(const uint8_t digest[WUBU_OS_AGENT_SHA256_BYTES], char out[65])
{
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0u; i < WUBU_OS_AGENT_SHA256_BYTES; i++) {
        out[i * 2u] = hex[(digest[i] >> 4) & 0x0Fu];
        out[i * 2u + 1u] = hex[digest[i] & 0x0Fu];
    }
    out[64] = '\0';
}

/* ------------------------------------------------------------------------- */
/* Test 1: live agent journal -> wizard trace -> ingest round trip           */
/* ------------------------------------------------------------------------- */

static bool run_roundtrip(TraceMetrics *m)
{
    char ws[512];
    make_workspace(ws, sizeof(ws), "roundtrip");
    WuBuOSAgentCfg acfg;
    agent_cfg(&acfg, ws, 8u);

    WuBuOSAgent agent;
    int rc = wubu_os_agent_init(&agent, &acfg);
    CHECK(rc == WUBU_OS_OK, "agent init rc=%d", rc);
    if (rc != WUBU_OS_OK) { (void)rm_rf(ws); return false; }

    WuBuOSAgentTurnResult tr;
    memset(&tr, 0, sizeof(tr));
    CHECK(wubu_os_agent_turn(&agent, "2+3*4", &tr) == WUBU_OS_OK && tr.tool_valid,
          "valid turn accepted");
    CHECK(wubu_os_agent_turn(&agent, "1; rm -rf /", &tr) == WUBU_OS_EUNSAFE &&
          !tr.tool_valid, "unsafe turn rejected");
    CHECK(wubu_os_agent_turn(&agent, "pow(2,10)", &tr) == WUBU_OS_OK && tr.tool_valid,
          "second valid turn accepted");

    WuBuOSAgentTraceConfig tcfg;
    trace_cfg(&tcfg, "wubuos-cli", "agent-turn");

    char *jsonl_a = NULL;
    size_t len_a = 0u;
    WuBuOSAgentTraceStats stats_a;
    memset(&stats_a, 0, sizeof(stats_a));
    int erc = wubu_os_agent_export_wizard_trace_buffer(&agent, &tcfg,
                                                       &jsonl_a, &len_a, &stats_a);
    CHECK(erc == WUBU_OS_OK && jsonl_a && len_a > 0u,
          "export buffer ok (rc=%d len=%zu)", erc, len_a);

    char *jsonl_b = NULL;
    size_t len_b = 0u;
    WuBuOSAgentTraceStats stats_b;
    memset(&stats_b, 0, sizeof(stats_b));
    int erc2 = wubu_os_agent_export_wizard_trace_buffer(&agent, &tcfg,
                                                        &jsonl_b, &len_b, &stats_b);
    CHECK(erc2 == WUBU_OS_OK, "second export ok (rc=%d)", erc2);
    bool buf_det = (len_a == len_b) && (len_a > 0u) &&
                   (memcmp(jsonl_a, jsonl_b, len_a) == 0);
    CHECK(buf_det, "repeated buffer export byte-identical");

    /* Ingest #1 */
    uint8_t *corpus_a = NULL;
    size_t corpus_len_a = 0u;
    WuBuWizardTraceIngestReport rep_a;
    memset(&rep_a, 0, sizeof(rep_a));
    int irc = ingest_trace(jsonl_a, len_a, "wubuos-cli", "agent-turn", 3u,
                           &corpus_a, &corpus_len_a, &rep_a);
    CHECK(irc == WUBU_WIZARD_TRACE_OK && rep_a.accepted == 3u && rep_a.rejected == 0u,
          "ingest accepted=%llu rejected=%llu rc=%d",
          (unsigned long long)rep_a.accepted,
          (unsigned long long)rep_a.rejected, irc);
    CHECK(corpus_a && corpus_len_a > 0u, "corpus produced");

    /* Ingest #2 -> identical corpus digest. */
    uint8_t *corpus_b = NULL;
    size_t corpus_len_b = 0u;
    WuBuWizardTraceIngestReport rep_b;
    memset(&rep_b, 0, sizeof(rep_b));
    int irc2 = ingest_trace(jsonl_b, len_b, "wubuos-cli", "agent-turn", 3u,
                            &corpus_b, &corpus_len_b, &rep_b);
    CHECK(irc2 == WUBU_WIZARD_TRACE_OK && rep_b.accepted == 3u && rep_b.rejected == 0u,
          "repeat ingest ok");
    bool corpus_det = (corpus_len_a == corpus_len_b) && (corpus_len_a > 0u) &&
                      (memcmp(corpus_a, corpus_b, corpus_len_a) == 0) &&
                      (memcmp(rep_a.corpus_digest, rep_b.corpus_digest,
                              WUBU_OS_RESUME_SHA256_BYTES) == 0);
    CHECK(corpus_det, "repeated ingest corpus byte-identical");

    CHECK(memcmp(stats_a.chain_head, rep_a.chain_head,
                 WUBU_OS_AGENT_SHA256_BYTES) == 0,
          "export chain head equals ingest chain head");
    CHECK(stats_a.records == 3u && stats_a.allow_count == 2u &&
          stats_a.deny_count == 1u,
          "stats records=%llu allow=%llu deny=%llu",
          (unsigned long long)stats_a.records,
          (unsigned long long)stats_a.allow_count,
          (unsigned long long)stats_a.deny_count);

    m->records = rep_a.accepted;
    m->accepted = rep_a.accepted;
    m->rejected = rep_a.rejected;
    m->allow_records = rep_a.allow_count;
    m->deny_records = rep_a.deny_count;
    m->deterministic = buf_det && corpus_det;
    memcpy(m->chain_head, rep_a.chain_head, WUBU_OS_AGENT_SHA256_BYTES);
    memcpy(m->corpus_digest, rep_a.corpus_digest, WUBU_OS_AGENT_SHA256_BYTES);

    /* File export round trip + determinism. */
    char path_a[1024], path_b[1024];
    snprintf(path_a, sizeof(path_a), "%s/trace_a.jsonl", ws);
    snprintf(path_b, sizeof(path_b), "%s/trace_b.jsonl", ws);
    int fe1 = wubu_os_agent_export_wizard_trace(&agent, &tcfg, path_a, NULL);
    int fe2 = wubu_os_agent_export_wizard_trace(&agent, &tcfg, path_b, NULL);
    CHECK(fe1 == WUBU_OS_OK && fe2 == WUBU_OS_OK, "file exports ok");
    size_t size_a = 0u, size_b = 0u;
    char *file_a = read_file_all(path_a, &size_a);
    char *file_b = read_file_all(path_b, &size_b);
    bool file_det = file_a && file_b && size_a == len_a &&
                    size_b == len_b && memcmp(file_a, jsonl_a, size_a) == 0 &&
                    memcmp(file_b, jsonl_b, size_b) == 0;
    CHECK(file_det, "file export matches buffer export and is deterministic");
    m->file_deterministic = file_det;

    free(file_a);
    free(file_b);
    free(jsonl_a);
    free(jsonl_b);
    wubu_wizard_trace_free(corpus_a);
    wubu_wizard_trace_free(corpus_b);
    wubu_os_agent_destroy(&agent);
    (void)rm_rf(ws);
    return irc == WUBU_WIZARD_TRACE_OK && rep_a.rejected == 0u;
}

/* ------------------------------------------------------------------------- */
/* Test 2: reject tampered / truncated / broken-chain traces                 */
/* ------------------------------------------------------------------------- */

static bool run_rejections(TraceMetrics *m)
{
    char ws[512];
    make_workspace(ws, sizeof(ws), "reject");
    WuBuOSAgentCfg acfg;
    agent_cfg(&acfg, ws, 8u);

    WuBuOSAgent agent;
    int rc = wubu_os_agent_init(&agent, &acfg);
    CHECK(rc == WUBU_OS_OK, "rejection agent init rc=%d", rc);
    if (rc != WUBU_OS_OK) { (void)rm_rf(ws); return false; }

    WuBuOSAgentTurnResult tr;
    memset(&tr, 0, sizeof(tr));
    (void)wubu_os_agent_turn(&agent, "2+3*4", &tr);
    (void)wubu_os_agent_turn(&agent, "1; rm -rf /", &tr);
    (void)wubu_os_agent_turn(&agent, "pow(2,10)", &tr);

    WuBuOSAgentTraceConfig tcfg;
    trace_cfg(&tcfg, "wubuos-cli", "agent-turn");
    char *jsonl = NULL;
    size_t len = 0u;
    int erc = wubu_os_agent_export_wizard_trace_buffer(&agent, &tcfg,
                                                       &jsonl, &len, NULL);
    CHECK(erc == WUBU_OS_OK && jsonl && len > 0u, "rejection fixture export");

    /* 1. Tamper one hash digit. */
    char *tampered = (char *)malloc(len + 1u);
    memcpy(tampered, jsonl, len);
    tampered[len] = '\0';
    char *hash_key = strstr(tampered, "\"hash\":\"");
    bool tamper_rejected = false;
    if (hash_key) {
        size_t pos = (size_t)(hash_key - tampered) + strlen("\"hash\":\"");
        tampered[pos] = (tampered[pos] == '0') ? '1' : '0';
        uint8_t *corpus = NULL;
        size_t corpus_len = 0u;
        WuBuWizardTraceIngestReport rep;
        memset(&rep, 0, sizeof(rep));
        int irc = ingest_trace(tampered, len, "wubuos-cli", "agent-turn", 3u,
                               &corpus, &corpus_len, &rep);
        tamper_rejected = (irc != WUBU_WIZARD_TRACE_OK) && !corpus && corpus_len == 0u;
        wubu_wizard_trace_free(corpus);
    }
    CHECK(tamper_rejected, "tampered hash digit rejected with no corpus");
    free(tampered);
    m->tamper_rejected = tamper_rejected;

    /* 2. Truncate mid-line. */
    bool truncate_rejected = false;
    if (len > 8u) {
        uint8_t *corpus = NULL;
        size_t corpus_len = 0u;
        WuBuWizardTraceIngestReport rep;
        memset(&rep, 0, sizeof(rep));
        int irc = ingest_trace(jsonl, len - 8u, "wubuos-cli", "agent-turn", 0u,
                               &corpus, &corpus_len, &rep);
        truncate_rejected = (irc != WUBU_WIZARD_TRACE_OK) && !corpus && corpus_len == 0u;
        wubu_wizard_trace_free(corpus);
    }
    CHECK(truncate_rejected, "mid-line truncated trace rejected");
    m->truncate_rejected = truncate_rejected;

    /* 3. Cleanly dropped tail rejected by expected_records. */
    bool clean_drop_rejected = false;
    {
        char *dropped = (char *)malloc(len + 1u);
        memcpy(dropped, jsonl, len);
        dropped[len] = '\0';
        size_t line_start = 0u;
        (void)find_last_line(dropped, len, &line_start);
        uint8_t *corpus = NULL;
        size_t corpus_len = 0u;
        WuBuWizardTraceIngestReport rep;
        memset(&rep, 0, sizeof(rep));
        int irc = ingest_trace(dropped, line_start, "wubuos-cli", "agent-turn", 3u,
                               &corpus, &corpus_len, &rep);
        clean_drop_rejected = (irc != WUBU_WIZARD_TRACE_OK) && !corpus && corpus_len == 0u;
        wubu_wizard_trace_free(corpus);
        free(dropped);
    }
    CHECK(clean_drop_rejected, "cleanly dropped tail rejected by expected_records");
    m->clean_drop_rejected = clean_drop_rejected;

    /* 4. Absent chain link: second record prev_hash zeroed out. */
    bool absent_chain_rejected = false;
    {
        char *broken = (char *)malloc(len + 1u);
        memcpy(broken, jsonl, len);
        broken[len] = '\0';
        char *nl = strchr(broken, '\n');
        if (nl) {
            char *prev_key = strstr(nl + 1, "\"prev_hash\":\"");
            if (prev_key) {
                size_t pos = (size_t)(prev_key - broken) + strlen("\"prev_hash\":\"");
                memset(broken + pos, '0', WUBU_OS_RESUME_SHA256_BYTES * 2u);
            }
        }
        uint8_t *corpus = NULL;
        size_t corpus_len = 0u;
        WuBuWizardTraceIngestReport rep;
        memset(&rep, 0, sizeof(rep));
        int irc = ingest_trace(broken, len, "wubuos-cli", "agent-turn", 3u,
                               &corpus, &corpus_len, &rep);
        absent_chain_rejected = (irc != WUBU_WIZARD_TRACE_OK) && !corpus && corpus_len == 0u;
        wubu_wizard_trace_free(corpus);
        free(broken);
    }
    CHECK(absent_chain_rejected, "broken prev_hash chain rejected");
    m->absent_chain_rejected = absent_chain_rejected;

    free(jsonl);
    wubu_os_agent_destroy(&agent);
    (void)rm_rf(ws);
    return tamper_rejected && truncate_rejected && clean_drop_rejected &&
           absent_chain_rejected;
}

/* ------------------------------------------------------------------------- */
/* Test 3: legacy 24-byte MUT_TURN journal backward compatibility            */
/* ------------------------------------------------------------------------- */

static bool run_legacy_journal(TraceMetrics *m)
{
    char ws[512];
    make_workspace(ws, sizeof(ws), "legacy");
    CHECK(write_legacy_journal(ws) == 0, "legacy journal written");

    WuBuOSAgentCfg acfg;
    agent_cfg(&acfg, ws, 8u);
    WuBuOSAgent agent;
    int rc = wubu_os_agent_init(&agent, &acfg);
    CHECK(rc == WUBU_OS_OK, "legacy agent init rc=%d", rc);
    if (rc != WUBU_OS_OK) { (void)rm_rf(ws); return false; }

    WuBuOSAgentRecoveryReport rep;
    memset(&rep, 0, sizeof(rep));
    int rrc = wubu_os_agent_recover(&agent, &rep);
    bool replay_ok = (rrc == WUBU_OS_OK) && rep.committed_replayed == 3u &&
                     rep.corruption_detected == false && rep.applied &&
                     agent.turn == 2u && agent.accepted == 1u &&
                     agent.rejected == 1u;
    CHECK(replay_ok, "legacy journal replayed (rc=%d committed=%llu turn=%u "
          "acc=%u rej=%u)",
          rrc, (unsigned long long)rep.committed_replayed,
          agent.turn, agent.accepted, agent.rejected);

    size_t cont_len = 0u;
    char cont[64];
    memset(cont, 0, sizeof(cont));
    int crc = wubu_os_agent_continuation_read(&agent, cont, sizeof(cont) - 1u,
                                              &cont_len);
    CHECK(crc == WUBU_OS_OK && cont_len == strlen("legacy-memory") &&
          memcmp(cont, "legacy-memory", cont_len) == 0,
          "legacy continuation bytes replayed");
    m->old_journal_replay_ok = replay_ok;

    uint8_t digest_before[WUBU_OS_AGENT_SHA256_BYTES];
    uint8_t digest_after[WUBU_OS_AGENT_SHA256_BYTES];
    (void)wubu_os_agent_state_digest(&agent, digest_before);
    int rsc = wubu_os_agent_context_reset(&agent);
    (void)wubu_os_agent_state_digest(&agent, digest_after);
    bool reset_ok = (rsc == WUBU_OS_OK) &&
                    (memcmp(digest_before, digest_after,
                            WUBU_OS_AGENT_SHA256_BYTES) == 0) &&
                    agent.turn == 2u && agent.accepted == 1u &&
                    agent.rejected == 1u;
    CHECK(reset_ok, "legacy journal context reset deterministic (rc=%d)", rsc);
    m->old_journal_reset_ok = reset_ok;

    /* Legacy journals carry no trace payload: export must fail closed. */
    WuBuOSAgentTraceConfig tcfg;
    trace_cfg(&tcfg, "wubuos-cli", "legacy");
    char *jsonl = NULL;
    size_t len = 0u;
    int erc = wubu_os_agent_export_wizard_trace_buffer(&agent, &tcfg,
                                                       &jsonl, &len, NULL);
    bool no_trace = (erc == WUBU_OS_AGENT_ENOTFOUND) && !jsonl && len == 0u;
    CHECK(no_trace, "legacy journal has no trace records (rc=%d)", erc);
    m->old_journal_no_trace = no_trace;

    free(jsonl);
    wubu_os_agent_destroy(&agent);
    (void)rm_rf(ws);
    return replay_ok && reset_ok && no_trace;
}

/* ------------------------------------------------------------------------- */
/* Test 4: new journal recovery + context reset determinism                  */
/* ------------------------------------------------------------------------- */

static bool run_new_journal_recovery(TraceMetrics *m)
{
    char ws[512];
    make_workspace(ws, sizeof(ws), "newrecover");
    WuBuOSAgentCfg acfg;
    agent_cfg(&acfg, ws, 8u);

    WuBuOSAgent agent;
    int rc = wubu_os_agent_init(&agent, &acfg);
    CHECK(rc == WUBU_OS_OK, "new-recovery agent init rc=%d", rc);
    if (rc != WUBU_OS_OK) { (void)rm_rf(ws); return false; }

    WuBuOSAgentTurnResult tr;
    memset(&tr, 0, sizeof(tr));
    (void)wubu_os_agent_turn(&agent, "2+3*4", &tr);
    (void)wubu_os_agent_turn(&agent, "1; rm -rf /", &tr);
    (void)wubu_os_agent_turn(&agent, "pow(2,10)", &tr);

    uint8_t digest_live[WUBU_OS_AGENT_SHA256_BYTES];
    (void)wubu_os_agent_state_digest(&agent, digest_live);
    uint32_t live_turn = agent.turn;
    uint32_t live_accepted = agent.accepted;
    uint32_t live_rejected = agent.rejected;
    uint64_t live_value = agent.last_value;

    WuBuOSAgentTraceConfig tcfg;
    trace_cfg(&tcfg, "wubuos-cli", "agent-turn");
    char *jsonl_live = NULL;
    size_t len_live = 0u;
    int erc = wubu_os_agent_export_wizard_trace_buffer(&agent, &tcfg,
                                                       &jsonl_live, &len_live, NULL);
    CHECK(erc == WUBU_OS_OK && jsonl_live && len_live > 0u, "live export ok");

    int rsc = wubu_os_agent_context_reset(&agent);
    uint8_t digest_reset[WUBU_OS_AGENT_SHA256_BYTES];
    (void)wubu_os_agent_state_digest(&agent, digest_reset);
    bool reset_ok = (rsc == WUBU_OS_OK) &&
                    (memcmp(digest_live, digest_reset,
                            WUBU_OS_AGENT_SHA256_BYTES) == 0) &&
                    agent.turn == live_turn &&
                    agent.accepted == live_accepted &&
                    agent.rejected == live_rejected &&
                    agent.last_value == live_value;
    CHECK(reset_ok, "new-format journal context reset deterministic (rc=%d)", rsc);
    m->new_journal_reset_ok = reset_ok;

    /* A fresh agent recovering the same workspace must reproduce the state
     * and the exact same trace bytes. */
    wubu_os_agent_destroy(&agent);
    WuBuOSAgent recovered;
    int rrc = wubu_os_agent_init(&recovered, &acfg);
    CHECK(rrc == WUBU_OS_OK, "recovery agent init rc=%d", rrc);
    if (rrc == WUBU_OS_OK) {
        WuBuOSAgentRecoveryReport rep;
        memset(&rep, 0, sizeof(rep));
        int rec_rc = wubu_os_agent_recover(&recovered, &rep);
        uint8_t digest_rec[WUBU_OS_AGENT_SHA256_BYTES];
        (void)wubu_os_agent_state_digest(&recovered, digest_rec);
        bool recover_ok = (rec_rc == WUBU_OS_OK) && rep.committed_replayed >= 3u &&
                          (memcmp(digest_live, digest_rec,
                                  WUBU_OS_AGENT_SHA256_BYTES) == 0);
        CHECK(recover_ok, "fresh recovery reproduces state digest (rc=%d)", rec_rc);

        char *jsonl_rec = NULL;
        size_t len_rec = 0u;
        int erc2 = wubu_os_agent_export_wizard_trace_buffer(
            &recovered, &tcfg, &jsonl_rec, &len_rec, NULL);
        bool export_same = (erc2 == WUBU_OS_OK) && len_rec == len_live &&
                           len_rec > 0u &&
                           memcmp(jsonl_rec, jsonl_live, len_rec) == 0;
        CHECK(export_same, "recovered agent exports identical trace bytes");
        m->new_journal_recover_ok = recover_ok && export_same;
        free(jsonl_rec);
        wubu_os_agent_destroy(&recovered);
    }

    free(jsonl_live);
    (void)rm_rf(ws);
    return m->new_journal_reset_ok && m->new_journal_recover_ok;
}

/* ------------------------------------------------------------------------- */
/* Test 5: rejected expression -> deny outcome, empty/overlong bounded       */
/* ------------------------------------------------------------------------- */

static bool run_deny_and_bounds(TraceMetrics *m)
{
    char ws[512];
    make_workspace(ws, sizeof(ws), "bounds");
    WuBuOSAgentCfg acfg;
    agent_cfg(&acfg, ws, 8u);

    WuBuOSAgent agent;
    int rc = wubu_os_agent_init(&agent, &acfg);
    CHECK(rc == WUBU_OS_OK, "bounds agent init rc=%d", rc);
    if (rc != WUBU_OS_OK) { (void)rm_rf(ws); return false; }

    WuBuOSAgentTurnResult tr;
    memset(&tr, 0, sizeof(tr));

    /* Empty expression: rejected, bounded tool field. */
    int empty_rc = wubu_os_agent_turn(&agent, "", &tr);
    CHECK(empty_rc != WUBU_OS_OK && !tr.tool_valid, "empty expression rejected");

    /* Over-long expression with JSON-hostile bytes. */
    char long_expr[256];
    size_t pos = 0u;
    for (size_t i = 0u; i < 30u && pos + 6u < sizeof(long_expr); i++) {
        long_expr[pos++] = '"';
        long_expr[pos++] = 'A';
        long_expr[pos++] = '\\';
        long_expr[pos++] = 'B';
        long_expr[pos++] = '\n';
        long_expr[pos++] = '\t';
    }
    long_expr[pos] = '\0';
    int long_rc = wubu_os_agent_turn(&agent, long_expr, &tr);
    CHECK(long_rc != WUBU_OS_OK && !tr.tool_valid, "over-long expression rejected");

    WuBuOSAgentTraceConfig tcfg;
    trace_cfg(&tcfg, "wubuos-cli", "agent-bounds");
    char *jsonl = NULL;
    size_t len = 0u;
    WuBuOSAgentTraceStats stats;
    memset(&stats, 0, sizeof(stats));
    int erc = wubu_os_agent_export_wizard_trace_buffer(&agent, &tcfg,
                                                       &jsonl, &len, &stats);
    CHECK(erc == WUBU_OS_OK && jsonl && len > 0u, "bounds export ok (rc=%d)", erc);

    bool empty_deny = false;
    if (jsonl) {
        /* Exactly two JSONL lines, each terminated by a single newline. */
        size_t newlines = 0u;
        for (size_t i = 0u; i < len; i++) {
            if (jsonl[i] == '\n') newlines++;
        }
        empty_deny = (newlines == 2u) && (jsonl[len - 1u] == '\n') &&
                     buffer_has_token(jsonl, len, "\"outcome\":\"deny\"") &&
                     buffer_has_token(jsonl, len, "\"tool\":\"\"");
    }
    CHECK(empty_deny, "empty turn bounded and serialized as deny");

    uint8_t *corpus = NULL;
    size_t corpus_len = 0u;
    WuBuWizardTraceIngestReport rep;
    memset(&rep, 0, sizeof(rep));
    int irc = ingest_trace(jsonl, len, "wubuos-cli", "agent-bounds", 2u,
                           &corpus, &corpus_len, &rep);
    bool ingest_ok = (irc == WUBU_WIZARD_TRACE_OK) && rep.accepted == 2u &&
                     rep.rejected == 0u && rep.deny_count == 2u;
    CHECK(ingest_ok, "escaped over-long trace ingests (accepted=%llu rejected=%llu)",
          (unsigned long long)rep.accepted, (unsigned long long)rep.rejected);
    m->empty_turn_bounded = empty_deny;
    m->overlong_bounded = ingest_ok;
    m->deny_outcome_ok = ingest_ok && rep.deny_count >= 1u;

    wubu_wizard_trace_free(corpus);
    free(jsonl);
    wubu_os_agent_destroy(&agent);
    (void)rm_rf(ws);
    return empty_deny && ingest_ok;
}

/* ------------------------------------------------------------------------- */
/* Test 6: config / path validation                                          */
/* ------------------------------------------------------------------------- */

static bool run_validation(void)
{
    WuBuOSAgentTraceConfig cfg;
    wubu_os_agent_trace_default_config(&cfg);
    bool ok = (wubu_os_agent_trace_validate_config(&cfg) != WUBU_OS_OK);

    cfg.owner = "owner";
    cfg.task_id = "task";
    ok = ok && (wubu_os_agent_trace_validate_config(&cfg) == WUBU_OS_OK);

    WuBuOSAgentTraceConfig bad = cfg;
    bad.max_records = 0u;
    ok = ok && (wubu_os_agent_trace_validate_config(&bad) != WUBU_OS_OK);

    bad = cfg;
    bad.min_step = 10u;
    bad.max_step = 5u;
    ok = ok && (wubu_os_agent_trace_validate_config(&bad) != WUBU_OS_OK);

    char long_owner[WUBU_OS_RESUME_OWNER_MAX + 4u];
    memset(long_owner, 'o', sizeof(long_owner) - 1u);
    long_owner[sizeof(long_owner) - 1u] = '\0';
    bad = cfg;
    bad.owner = long_owner;
    ok = ok && (wubu_os_agent_trace_validate_config(&bad) != WUBU_OS_OK);

    char ws[512];
    make_workspace(ws, sizeof(ws), "validate");
    WuBuOSAgentCfg acfg;
    agent_cfg(&acfg, ws, 8u);
    WuBuOSAgent agent;
    if (wubu_os_agent_init(&agent, &acfg) == WUBU_OS_OK) {
        char *jsonl = NULL;
        size_t len = 0u;
        /* No turns yet: export fails closed. */
        ok = ok && (wubu_os_agent_export_wizard_trace_buffer(
                        &agent, &cfg, &jsonl, &len, NULL) ==
                    WUBU_OS_AGENT_ENOTFOUND);
        ok = ok && jsonl == NULL && len == 0u;
        /* Directory path is rejected. */
        ok = ok && (wubu_os_agent_export_wizard_trace(
                        &agent, &cfg, ws, NULL) == WUBU_OS_EINVAL);
        wubu_os_agent_destroy(&agent);
    } else {
        ok = false;
    }
    (void)rm_rf(ws);
    CHECK(ok, "trace config and fail-closed path validation");
    return ok;
}

/* ------------------------------------------------------------------------- */
/* Gate report                                                               */
/* ------------------------------------------------------------------------- */

static void emit_gate_json(FILE *fp, const TraceMetrics *m)
{
    char head_hex[65];
    char corpus_hex[65];
    hash_hex(m->chain_head, head_hex);
    hash_hex(m->corpus_digest, corpus_hex);
    bool passed = m->records > 0u && m->accepted > 0u && m->rejected == 0u &&
                  m->deny_records > 0u && m->allow_records > 0u &&
                  m->deterministic && m->file_deterministic &&
                  m->tamper_rejected && m->truncate_rejected &&
                  m->clean_drop_rejected && m->absent_chain_rejected &&
                  m->old_journal_replay_ok && m->old_journal_reset_ok &&
                  m->old_journal_no_trace && m->new_journal_recover_ok &&
                  m->new_journal_reset_ok && m->deny_outcome_ok &&
                  m->empty_turn_bounded && m->overlong_bounded &&
                  m->config_validation_ok;
    fprintf(fp, "{\"schema\":\"wubu.os_agent_trace_gate/1\",\"metrics\":{"
                "\"records\":%llu,\"accepted\":%llu,\"rejected\":%llu,"
                "\"allow_records\":%llu,\"deny_records\":%llu,"
                "\"chain_head\":\"%s\",\"corpus_sha256\":\"%s\"},"
                "\"fixtures\":{"
                "\"deterministic_export\":%s,"
                "\"file_deterministic\":%s,"
                "\"tamper_rejected\":%s,"
                "\"truncate_rejected\":%s,"
                "\"clean_drop_rejected\":%s,"
                "\"absent_chain_rejected\":%s,"
                "\"old_journal_replay_ok\":%s,"
                "\"old_journal_reset_ok\":%s,"
                "\"old_journal_no_trace\":%s,"
                "\"new_journal_recover_ok\":%s,"
                "\"new_journal_reset_ok\":%s,"
                "\"deny_outcome_ok\":%s,"
                "\"empty_turn_bounded\":%s,"
                "\"overlong_bounded\":%s,"
                "\"config_validation_ok\":%s},"
                "\"passed\":%s}\n",
            (unsigned long long)m->records,
            (unsigned long long)m->accepted,
            (unsigned long long)m->rejected,
            (unsigned long long)m->allow_records,
            (unsigned long long)m->deny_records,
            head_hex, corpus_hex,
            m->deterministic ? "true" : "false",
            m->file_deterministic ? "true" : "false",
            m->tamper_rejected ? "true" : "false",
            m->truncate_rejected ? "true" : "false",
            m->clean_drop_rejected ? "true" : "false",
            m->absent_chain_rejected ? "true" : "false",
            m->old_journal_replay_ok ? "true" : "false",
            m->old_journal_reset_ok ? "true" : "false",
            m->old_journal_no_trace ? "true" : "false",
            m->new_journal_recover_ok ? "true" : "false",
            m->new_journal_reset_ok ? "true" : "false",
            m->deny_outcome_ok ? "true" : "false",
            m->empty_turn_bounded ? "true" : "false",
            m->overlong_bounded ? "true" : "false",
            m->config_validation_ok ? "true" : "false",
            passed ? "true" : "false");
}

int main(int argc, char **argv)
{
    bool gate = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) gate = true;
    }

    TraceMetrics metrics;
    memset(&metrics, 0, sizeof(metrics));

    (void)run_roundtrip(&metrics);
    (void)run_rejections(&metrics);
    (void)run_legacy_journal(&metrics);
    (void)run_new_journal_recovery(&metrics);
    (void)run_deny_and_bounds(&metrics);
    metrics.config_validation_ok = run_validation();

    if (gate) {
        printf("WUBU_OS_AGENT_TRACE_GATE_JSON ");
        emit_gate_json(stdout, &metrics);
    }

    printf("wubuos_agent_trace tests: %d passed, %d failed\n", g_pass, g_fail);
    bool all_fixtures = metrics.records > 0u && metrics.accepted > 0u &&
                        metrics.rejected == 0u &&
                        metrics.allow_records > 0u &&
                        metrics.deny_records > 0u &&
                        metrics.deterministic && metrics.file_deterministic &&
                        metrics.tamper_rejected && metrics.truncate_rejected &&
                        metrics.clean_drop_rejected &&
                        metrics.absent_chain_rejected &&
                        metrics.old_journal_replay_ok &&
                        metrics.old_journal_reset_ok &&
                        metrics.old_journal_no_trace &&
                        metrics.new_journal_recover_ok &&
                        metrics.new_journal_reset_ok &&
                        metrics.deny_outcome_ok &&
                        metrics.empty_turn_bounded &&
                        metrics.overlong_bounded &&
                        metrics.config_validation_ok;
    return (g_fail == 0 && all_fixtures) ? 0 : 1;
}
