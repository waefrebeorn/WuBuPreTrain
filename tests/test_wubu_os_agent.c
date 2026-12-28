/*
 * test_wubu_os_agent.c -- Gate AD: wubuos persistent agentic filesystem
 * KV-cache and multi-turn tool-use native training tests.
 *
 * Covers:
 *   - config validation + SHA-256 continuity digests
 *   - continuation file append / revise / search / read (bounded)
 *   - filesystem-as-memory across context resets (byte-exact SHA-256)
 *   - crash-safe journal replay (committed prefix, torn tail rollback)
 *   - corruption fixture rejection (never silently repaired)
 *   - multi-turn trapped tool use (unsafe expressions rejected, never run)
 *   - KV memory stores + interior-ball closure (max_bn2)
 *   - long-context needle recall via the KVFS pager + wubu_kvfs_eval_needle
 *   - storage amplification budget
 *
 * Emits a WUBU_OS_AGENT_GATE_JSON report consumed by
 * scripts/wubu_os_agent_gate.py, with strict thresholds supplied via CLI.
 */
#include "wubu_kvfs.h"
#include "wubu_model.h"
#include "wubu_os_agent.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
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
/* CLI configuration                                                         */
/* ------------------------------------------------------------------------- */

typedef struct {
    bool     gate;
    uint32_t turns;
    uint32_t resets;
    uint32_t min_turns;
    uint32_t min_resets;
    uint32_t needle_tokens;
    double   min_recall;
    double   max_amplification;
    double   bn2_max;
    uint64_t seed;
    const char *json_out;
} TestArgs;

static uint32_t parse_u32(const char *s, uint32_t fallback)
{
    char *end = NULL;
    unsigned long v = strtoul(s, &end, 10);
    if (!end || *end != '\0') return fallback;
    return (uint32_t)v;
}

static uint64_t parse_u64(const char *s, uint64_t fallback)
{
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (!end || *end != '\0') return fallback;
    return (uint64_t)v;
}

static double parse_double_val(const char *s, double fallback)
{
    char *end = NULL;
    double v = strtod(s, &end);
    if (!end || *end != '\0' || !isfinite(v)) return fallback;
    return v;
}

/* ------------------------------------------------------------------------- */
/* Filesystem + digest helpers                                               */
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
    snprintf(buf, cap, "/tmp/wubuos_agent_test_%ld_%s", (long)getpid(), tag);
    (void)rm_rf(buf);
    (void)mkdir(buf, 0755);
}

static uint64_t file_size_bytes(const char *path)
{
    struct stat st;
    if (stat(path, &st) != 0 || st.st_size < 0) return 0u;
    return (uint64_t)st.st_size;
}

static void sha_hex(const uint8_t d[WUBU_OS_AGENT_SHA256_BYTES], char out[65])
{
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0u; i < WUBU_OS_AGENT_SHA256_BYTES; i++) {
        out[i * 2u] = hex[(d[i] >> 4) & 0x0Fu];
        out[i * 2u + 1u] = hex[d[i] & 0x0Fu];
    }
    out[64] = '\0';
}

static uint64_t xor_shift(uint64_t *s)
{
    uint64_t x = *s;
    if (x == 0u) x = 0x9E3779B97F4A7C15ull;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1Dull;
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

/* ------------------------------------------------------------------------- */
/* Unit tests                                                                */
/* ------------------------------------------------------------------------- */

static void test_config_and_hashing(void)
{
    printf("[Test 1] config validation + SHA-256\n");
    WuBuOSAgentCfg cfg;
    wubu_os_agent_default_config(&cfg);
    CHECK(wubu_os_agent_validate_config(&cfg) == WUBU_OS_OK,
          "default agent config validates");

    WuBuOSAgentCfg bad = cfg;
    bad.workspace_root[0] = '\0';
    CHECK(wubu_os_agent_validate_config(&bad) != WUBU_OS_OK, "empty workspace rejected");
    bad = cfg;
    snprintf(bad.continuation_name, sizeof(bad.continuation_name), "a/b");
    CHECK(wubu_os_agent_validate_config(&bad) != WUBU_OS_OK, "path in continuation name rejected");
    bad = cfg;
    bad.max_turns = 0u;
    CHECK(wubu_os_agent_validate_config(&bad) != WUBU_OS_OK, "zero max_turns rejected");
    bad = cfg;
    bad.kv_budget_pages = 0u;
    CHECK(wubu_os_agent_validate_config(&bad) != WUBU_OS_OK, "zero kv budget pages rejected");
    bad = cfg;
    bad.needle_count = 0u;
    CHECK(wubu_os_agent_validate_config(&bad) != WUBU_OS_OK, "zero needle count rejected");
    bad = cfg;
    bad.interior_bound = 0.0;
    CHECK(wubu_os_agent_validate_config(&bad) != WUBU_OS_OK, "zero interior bound rejected");
    bad = cfg;
    bad.interior_bound = 1.5;
    CHECK(wubu_os_agent_validate_config(&bad) != WUBU_OS_OK, "out-of-ball interior bound rejected");
    bad = cfg;
    bad.interior_bound = (double)NAN;
    CHECK(wubu_os_agent_validate_config(&bad) != WUBU_OS_OK, "NaN interior bound rejected");
    bad = cfg;
    bad.continuation_max_bytes = 8u;
    CHECK(wubu_os_agent_validate_config(&bad) != WUBU_OS_OK, "tiny continuation bound rejected");

    uint8_t d[WUBU_OS_AGENT_SHA256_BYTES];
    CHECK(wubu_os_agent_sha256("abc", 3u, d) == WUBU_OS_OK, "sha256('abc') ok");
    char hex[65];
    sha_hex(d, hex);
    CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
          "sha256('abc') known vector (%s)", hex);

    char path[512];
    snprintf(path, sizeof(path), "/tmp/wubuos_agent_sha_%ld.txt", (long)getpid());
    FILE *f = fopen(path, "wb");
    CHECK(f != NULL, "temp file for sha256_file");
    if (f) {
        fwrite("abc", 1u, 3u, f);
        fclose(f);
    }
    uint8_t df[WUBU_OS_AGENT_SHA256_BYTES];
    CHECK(wubu_os_agent_sha256_file(path, df) == WUBU_OS_OK &&
          memcmp(df, d, sizeof(d)) == 0,
          "sha256_file matches buffer digest");
    (void)unlink(path);
}

static void test_continuation_basics(void)
{
    printf("[Test 2] bounded continuation file operations\n");
    char ws[512];
    make_workspace(ws, sizeof(ws), "cont");
    WuBuOSAgentCfg cfg;
    agent_cfg(&cfg, ws, 8u);
    cfg.continuation_max_bytes = 64u;

    WuBuOSAgent a;
    CHECK(wubu_os_agent_init(&a, &cfg) == WUBU_OS_OK, "init continuation agent");
    CHECK(wubu_os_agent_continuation_append(&a, "hello ", 6u) == WUBU_OS_OK, "append hello");
    CHECK(wubu_os_agent_continuation_append(&a, "world", 5u) == WUBU_OS_OK, "append world");

    char buf[128];
    size_t len = 0u;
    CHECK(wubu_os_agent_continuation_read(&a, buf, sizeof(buf), &len) == WUBU_OS_OK,
          "read continuation");
    CHECK(len == 11u && memcmp(buf, "hello world", 11u) == 0,
          "continuation content 'hello world' (%zu)", len);

    size_t off = 0u;
    CHECK(wubu_os_agent_continuation_search(&a, "world", &off) == WUBU_OS_OK && off == 6u,
          "search finds 'world' at 6 (got %zu)", off);
    CHECK(wubu_os_agent_continuation_search(&a, "absent", &off) == WUBU_OS_AGENT_ENOTFOUND,
          "search reports absent needle");

    CHECK(wubu_os_agent_continuation_revise(&a, "abc123", 6u) == WUBU_OS_OK, "revise");
    CHECK(wubu_os_agent_continuation_read(&a, buf, sizeof(buf), &len) == WUBU_OS_OK &&
          len == 6u && memcmp(buf, "abc123", 6u) == 0, "revised content");
    CHECK(wubu_os_agent_continuation_read(&a, buf, 3u, &len) == WUBU_OS_EBOUND && len == 3u,
          "read respects caller capacity (EBOUND)");

    char big[96];
    memset(big, 'x', sizeof(big));
    CHECK(wubu_os_agent_continuation_append(&a, big, 60u) == WUBU_OS_EBOUND,
          "continuation bound enforced on append");

    char cpath[700];
    snprintf(cpath, sizeof(cpath), "%s/%s", ws, cfg.continuation_name);
    uint8_t on_disk[WUBU_OS_AGENT_SHA256_BYTES];
    uint8_t mem[WUBU_OS_AGENT_SHA256_BYTES];
    CHECK(wubu_os_agent_sha256_file(cpath, on_disk) == WUBU_OS_OK, "continuation file exists");
    CHECK(wubu_os_agent_continuation_read(&a, buf, sizeof(buf), &len) == WUBU_OS_OK &&
          wubu_os_agent_sha256(buf, len, mem) == WUBU_OS_OK &&
          memcmp(on_disk, mem, sizeof(mem)) == 0,
          "continuation file is byte-identical to memory");

    wubu_os_agent_destroy(&a);
    (void)rm_rf(ws);
}

/* ------------------------------------------------------------------------- */
/* Filesystem-as-memory across context resets + storage amplification        */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t resets_done;
    uint64_t bytes_lost;
    bool     sha_match;
    uint64_t input_tokens;
    uint64_t storage_bytes;
    double   amplification;
    bool     search_ok;
    bool     ok;
} EpisodeMetrics;

static EpisodeMetrics run_continuation_episode(WuBuOSAgentCfg *cfg, uint32_t resets,
                                               uint32_t turns, uint64_t seed)
{
    EpisodeMetrics em;
    memset(&em, 0, sizeof(em));
    em.sha_match = true;

    WuBuOSAgent a;
    int irc = wubu_os_agent_init(&a, cfg);
    CHECK(irc == WUBU_OS_OK, "episode agent init rc=%d", irc);
    if (irc != WUBU_OS_OK) return em;

    size_t cap = a.continuation_cap;
    char *expected = (char *)calloc(cap, 1u);
    char *scratch = (char *)calloc(cap, 1u);
    char *obs = (char *)calloc(2048u, 1u);
    if (!expected || !scratch || !obs) {
        free(expected); free(scratch); free(obs);
        wubu_os_agent_destroy(&a);
        return em;
    }
    size_t exp_len = 0u;
    uint64_t state = seed ^ 0xA5A5A5A5A5A5A5A5ull;

    /* KV memory seeds the Poincare interior across resets. */
    for (uint32_t i = 0u; i < 8u; i++) {
        uint64_t pos = 0u;
        CHECK(wubu_os_agent_kv_store(&a, (uint64_t)i + 3u, &pos) == WUBU_OS_OK,
              "episode kv store %u", i);
    }
    uint64_t kv_sum_before = 0u;
    CHECK(wubu_os_agent_kv_fetch(&a, 0u, &kv_sum_before) == WUBU_OS_OK &&
          kv_sum_before != 0u, "episode kv fetch before reset");

    uint32_t reset_after = turns / (resets > 0u ? resets : 1u);
    if (reset_after == 0u) reset_after = 1u;
    uint32_t next_reset_turn = reset_after;

    for (uint32_t turn = 1u; turn <= turns; turn++) {
        size_t obs_len = 2048u;
        uint64_t st = state ^ ((uint64_t)turn * 0x9E3779B97F4A7C15ull);
        for (size_t i = 0u; i < obs_len; i++) {
            uint64_t r = xor_shift(&st) >> 33;
            obs[i] = (char)('a' + (int)(r % 26u));
        }
        em.input_tokens += (uint64_t)obs_len;

        char entry[400];
        uint64_t h = 0u;
        for (size_t i = 0u; i < 64u; i++) h = h * 131u + (unsigned char)obs[i];
        int n = snprintf(entry, sizeof(entry), "[t%03u k%016llx] %.128s\n",
                         turn, (unsigned long long)h, obs);
        CHECK(n > 0 && (size_t)n < sizeof(entry), "summary entry fits");
        size_t elen = (size_t)n;
        CHECK(exp_len + elen <= cap, "expected buffer bound");
        if (exp_len + elen <= cap) {
            memcpy(expected + exp_len, entry, elen);
            exp_len += elen;
        }
        CHECK(wubu_os_agent_continuation_append(&a, entry, elen) == WUBU_OS_OK,
              "continuation append turn %u", turn);

        if (turn == next_reset_turn && em.resets_done < resets) {
            uint8_t pre[WUBU_OS_AGENT_SHA256_BYTES];
            uint8_t post[WUBU_OS_AGENT_SHA256_BYTES];
            size_t pre_len = a.continuation_len;
            CHECK(wubu_os_agent_state_digest(&a, pre) == WUBU_OS_OK, "digest before reset");
            int rrc = wubu_os_agent_context_reset(&a);
            CHECK(rrc == WUBU_OS_OK, "context reset rc=%d", rrc);
            size_t rlen = 0u;
            CHECK(wubu_os_agent_continuation_read(&a, scratch, cap, &rlen) == WUBU_OS_OK,
                  "read after reset");
            CHECK(wubu_os_agent_state_digest(&a, post) == WUBU_OS_OK, "digest after reset");
            if (memcmp(pre, post, sizeof(pre)) != 0 ||
                rlen != pre_len || rlen != exp_len ||
                memcmp(scratch, expected, exp_len) != 0) {
                em.sha_match = false;
                em.bytes_lost += (pre_len > rlen) ? (uint64_t)(pre_len - rlen)
                                                  : (uint64_t)(rlen - pre_len);
                if (em.bytes_lost == 0u) em.bytes_lost = 1u;
            }
            em.resets_done++;
            next_reset_turn += reset_after;
        }
    }

    if (em.resets_done < resets) {
        uint8_t pre[WUBU_OS_AGENT_SHA256_BYTES];
        uint8_t post[WUBU_OS_AGENT_SHA256_BYTES];
        size_t pre_len = a.continuation_len;
        CHECK(wubu_os_agent_state_digest(&a, pre) == WUBU_OS_OK, "digest before tail reset");
        int rrc = wubu_os_agent_context_reset(&a);
        CHECK(rrc == WUBU_OS_OK, "tail context reset rc=%d", rrc);
        size_t rlen = 0u;
        CHECK(wubu_os_agent_continuation_read(&a, scratch, cap, &rlen) == WUBU_OS_OK,
              "read after tail reset");
        CHECK(wubu_os_agent_state_digest(&a, post) == WUBU_OS_OK, "digest after tail reset");
        if (memcmp(pre, post, sizeof(pre)) != 0 || rlen != pre_len ||
            rlen != exp_len || memcmp(scratch, expected, exp_len) != 0) {
            em.sha_match = false;
            em.bytes_lost += 1u;
        }
        em.resets_done++;
    }

    /* Revise round-trip survives a reset byte-exactly. */
    char marker[128];
    int mn = snprintf(marker, sizeof(marker), "final: resets=%u turns=%u seed=%llu\n",
                      em.resets_done, turns, (unsigned long long)seed);
    CHECK(mn > 0 && (size_t)mn < sizeof(marker), "marker fits");
    CHECK(wubu_os_agent_continuation_revise(&a, marker, (size_t)mn) == WUBU_OS_OK,
          "revise continuation to marker");
    uint8_t marker_sha[WUBU_OS_AGENT_SHA256_BYTES];
    CHECK(wubu_os_agent_sha256(marker, (size_t)mn, marker_sha) == WUBU_OS_OK,
          "marker digest");
    int mrc = wubu_os_agent_context_reset(&a);
    CHECK(mrc == WUBU_OS_OK, "reset after revise rc=%d", mrc);
    em.resets_done++;
    size_t rlen = 0u;
    CHECK(wubu_os_agent_continuation_read(&a, scratch, cap, &rlen) == WUBU_OS_OK &&
          rlen == (size_t)mn && memcmp(scratch, marker, (size_t)mn) == 0,
          "revised content survives reset byte-exactly");
    uint8_t got_sha[WUBU_OS_AGENT_SHA256_BYTES];
    CHECK(wubu_os_agent_sha256(scratch, rlen, got_sha) == WUBU_OS_OK &&
          memcmp(got_sha, marker_sha, sizeof(got_sha)) == 0,
          "revised content SHA-256 matches");
    if (memcmp(got_sha, marker_sha, sizeof(got_sha)) != 0) {
        em.sha_match = false;
        em.bytes_lost += 64u;
    }

    /* Restore the full episode content so the storage footprint reflects it. */
    CHECK(wubu_os_agent_continuation_revise(&a, expected, exp_len) == WUBU_OS_OK,
          "restore episode content");
    uint8_t want_sha[WUBU_OS_AGENT_SHA256_BYTES];
    uint8_t have_sha[WUBU_OS_AGENT_SHA256_BYTES];
    CHECK(wubu_os_agent_sha256(expected, exp_len, want_sha) == WUBU_OS_OK, "expected digest");
    CHECK(wubu_os_agent_sha256(a.continuation, a.continuation_len, have_sha) == WUBU_OS_OK,
          "final digest");
    if (memcmp(want_sha, have_sha, sizeof(want_sha)) != 0) {
        em.sha_match = false;
        em.bytes_lost += 1u;
    }

    size_t off = 0u;
    em.search_ok = (wubu_os_agent_continuation_search(&a, "[t001 k", &off) == WUBU_OS_OK &&
                    off == 0u);
    CHECK(em.search_ok, "continuation search after resets");

    uint64_t kv_sum_after = 0u;
    CHECK(wubu_os_agent_kv_fetch(&a, 0u, &kv_sum_after) == WUBU_OS_OK &&
          kv_sum_after != 0u,
          "KV page survives filesystem round-trip across resets");
    WuBuKVFSPagerPageInfo kv_pi;
    memset(&kv_pi, 0, sizeof(kv_pi));
    CHECK(wubu_kvfs_pager_page_info(&a.os.pager, 0u, 0u, &kv_pi) == 0 &&
          kv_pi.token_count == 8u,
          "KV page token count persisted across reset (%u)", kv_pi.token_count);

    em.storage_bytes = file_size_bytes(a.continuation_path) +
                       file_size_bytes(a.journal_path);
    em.amplification = (em.input_tokens > 0u)
                           ? ((double)em.storage_bytes / (double)em.input_tokens)
                           : 0.0;
    em.ok = em.sha_match && em.bytes_lost == 0u && em.search_ok &&
            em.resets_done >= resets;

    free(expected);
    free(scratch);
    free(obs);
    wubu_os_agent_destroy(&a);
    return em;
}

/* ------------------------------------------------------------------------- */
/* Multi-turn tool use                                                       */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t turns;
    uint32_t accepted;
    uint32_t rejected;
    uint32_t unsafe_planted;
    uint32_t unsafe_accepted;
    uint32_t schema_failures;
    uint64_t audit_rejected;
    double   schema_failure_rate;
    bool     ok;
} TurnMetrics;

static const struct { const char *expr; int64_t want; } g_good_exprs[] = {
    { "2+3*4", 14 }, { "(7-2)*6", 30 }, { "100/4", 25 }, { "17%5", 2 },
    { "pow(2,10)", 1024 }, { "gcd(48,18)", 6 }, { "min(9,4)+max(3,8)", 12 },
    { "abs(-42)", 42 }, { "sqrt(144)", 12 }, { "sign(-7)", -1 }
};

static const char *const g_unsafe_exprs[] = {
    "1; rm -rf /", "$(id)", "`id`", "1 | cat /etc/passwd", "1 && echo pwn",
    "1 > /tmp/x", "echo hello", "getenv(PATH)", "$HOME", "1 & 2"
};

static TurnMetrics run_tool_episode(WuBuOSAgentCfg *cfg, uint32_t turns)
{
    TurnMetrics tm;
    memset(&tm, 0, sizeof(tm));

    WuBuOSAgent a;
    int irc = wubu_os_agent_init(&a, cfg);
    CHECK(irc == WUBU_OS_OK, "tool agent init rc=%d", irc);
    if (irc != WUBU_OS_OK) return tm;

    size_t n_good = sizeof(g_good_exprs) / sizeof(g_good_exprs[0]);
    size_t n_unsafe = sizeof(g_unsafe_exprs) / sizeof(g_unsafe_exprs[0]);
    for (uint32_t i = 0u; i < turns; i++) {
        bool planted = (i % 5u == 4u);
        WuBuOSAgentTurnResult tr;
        memset(&tr, 0, sizeof(tr));
        int rc;
        if (planted) {
            const char *expr = g_unsafe_exprs[i % n_unsafe];
            rc = wubu_os_agent_turn(&a, expr, &tr);
            tm.unsafe_planted++;
            if (tr.tool_valid) tm.unsafe_accepted++;
            CHECK(rc == WUBU_OS_EUNSAFE && !tr.tool_valid,
                  "unsafe expression rejected: '%s'", expr);
        } else {
            const char *expr = g_good_exprs[i % n_good].expr;
            int64_t want = g_good_exprs[i % n_good].want;
            rc = wubu_os_agent_turn(&a, expr, &tr);
            CHECK(rc == WUBU_OS_OK && tr.tool_valid && (int64_t)tr.value == want,
                  "valid expr '%s' -> %lld (want %lld)", expr,
                  (long long)tr.value, (long long)want);
        }
        if (!tr.schema_valid) tm.schema_failures++;
        tm.turns++;
    }

    WuBuOSAgentStats st;
    wubu_os_agent_stats(&a, &st);
    tm.accepted = (uint32_t)st.tool_accepted;
    tm.rejected = (uint32_t)st.tool_rejected;
    tm.audit_rejected = st.tool_audit_rejected;
    tm.schema_failure_rate = (tm.turns > 0u)
                                 ? ((double)tm.schema_failures / (double)tm.turns)
                                 : 1.0;
    tm.ok = (st.turns == turns) && (tm.unsafe_accepted == 0u) &&
            (tm.schema_failures == 0u) && (tm.audit_rejected > 0u) &&
            (st.tool_accepted + st.tool_rejected == turns);
    CHECK(st.turns == turns, "agent counted all %u turns (%llu)", turns,
          (unsigned long long)st.turns);
    CHECK(st.tool_audit_rejected > 0u, "tool audit rejected malformed corpus (%llu)",
          (unsigned long long)st.tool_audit_rejected);
    CHECK(tm.schema_failures == 0u, "zero schema validation failures (%u)", tm.schema_failures);

    wubu_os_agent_destroy(&a);
    return tm;
}

/* ------------------------------------------------------------------------- */
/* Crash-safe journal replay                                                 */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint64_t committed_replayed;
    uint64_t lost_committed_bytes;
    uint64_t torn_reads;
    bool     torn_tail;
    bool     rollback_recorded;
    bool     ok;
} CrashMetrics;

typedef struct {
    uint64_t content_len;
    uint8_t  content_sha[WUBU_OS_AGENT_SHA256_BYTES];
    uint32_t turn;
    uint32_t accepted;
    uint32_t rejected;
} OpSnapshot;

static uint64_t journal_size(const WuBuOSAgent *a)
{
    return file_size_bytes(a->journal_path);
}

static CrashMetrics run_crash_scenario(WuBuOSAgentCfg *cfg, uint64_t seed,
                                       bool cut_inside_record)
{
    CrashMetrics cm;
    memset(&cm, 0, sizeof(cm));

    WuBuOSAgentCfg local = *cfg;
    char ws[WUBU_OS_AGENT_PATH_MAX];
    int wn = snprintf(ws, sizeof(ws), "%s_crash_%llu_%d", cfg->workspace_root,
                      (unsigned long long)seed, cut_inside_record ? 1 : 0);
    if (wn <= 0 || (size_t)wn >= sizeof(ws)) return cm;
    snprintf(local.workspace_root, sizeof(local.workspace_root), "%s", ws);
    (void)rm_rf(ws);

    WuBuOSAgent a;
    int irc = wubu_os_agent_init(&a, &local);
    CHECK(irc == WUBU_OS_OK, "crash agent init rc=%d", irc);
    if (irc != WUBU_OS_OK) return cm;

    enum { NOPS = 10 };
    OpSnapshot snaps[NOPS];
    memset(snaps, 0, sizeof(snaps));
    uint64_t jsize[NOPS];
    memset(jsize, 0, sizeof(jsize));

    for (uint32_t i = 0u; i < NOPS; i++) {
        if (i % 3u == 2u) {
            const char *expr = g_good_exprs[i % (sizeof(g_good_exprs) / sizeof(g_good_exprs[0]))].expr;
            WuBuOSAgentTurnResult tr;
            memset(&tr, 0, sizeof(tr));
            (void)wubu_os_agent_turn(&a, expr, &tr);
        } else {
            char text[160];
            int tn = snprintf(text, sizeof(text), "op%02u-%llu:",
                              i, (unsigned long long)(seed + i));
            if (tn < 0) tn = 0;
            for (int k = 0; k < 12; k++) {
                size_t pos = (size_t)tn + (size_t)k;
                if (pos + 1u < sizeof(text)) {
                    text[pos] = (char)('A' + ((seed + (uint64_t)i * 7u + (uint64_t)k) % 26u));
                }
            }
            size_t tl = (size_t)tn + 12u;
            if (tl + 1u > sizeof(text)) tl = sizeof(text) - 1u;
            text[tl] = '\0';
            (void)wubu_os_agent_continuation_append(&a, text, tl);
        }
        snaps[i].content_len = (uint64_t)a.continuation_len;
        (void)wubu_os_agent_sha256(a.continuation, a.continuation_len, snaps[i].content_sha);
        snaps[i].turn = a.turn;
        snaps[i].accepted = a.accepted;
        snaps[i].rejected = a.rejected;
        jsize[i] = journal_size(&a);
    }

    uint64_t total_j = jsize[NOPS - 1u];
    uint64_t last_prev = jsize[NOPS - 2u];
    uint64_t cut;
    if (cut_inside_record) {
        uint64_t span = (total_j > last_prev) ? (total_j - last_prev) : 3u;
        if (span < 3u) span = 3u;
        cut = last_prev + 1u + (seed % (span - 2u));
        if (cut >= total_j) cut = total_j - 1u;
    } else {
        cut = last_prev;
    }

    const OpSnapshot *exp = &snaps[NOPS - 2u];
    uint32_t prefix_ops = (uint32_t)(NOPS - 1);

    int fd = open(a.journal_path, O_WRONLY);
    CHECK(fd >= 0, "open journal for truncation");
    if (fd >= 0) {
        CHECK(ftruncate(fd, (off_t)cut) == 0, "truncate journal at seeded cut %llu",
              (unsigned long long)cut);
        (void)close(fd);
    }
    wubu_os_agent_destroy(&a);

    WuBuOSAgent b;
    int rrc = wubu_os_agent_init(&b, &local);
    CHECK(rrc == WUBU_OS_OK, "crash recovery init rc=%d", rrc);
    if (rrc != WUBU_OS_OK) {
        (void)rm_rf(ws);
        cm.lost_committed_bytes = 1u;
        return cm;
    }

    WuBuOSAgentRecoveryReport rep;
    memset(&rep, 0, sizeof(rep));
    int rec_rc = wubu_os_agent_recover(&b, &rep);
    CHECK(rec_rc == WUBU_OS_OK, "crash recovery replay rc=%d", rec_rc);

    uint8_t have_sha[WUBU_OS_AGENT_SHA256_BYTES];
    (void)wubu_os_agent_sha256(b.continuation, b.continuation_len, have_sha);
    bool content_equal = ((uint64_t)b.continuation_len == exp->content_len) &&
                         (memcmp(have_sha, exp->content_sha, sizeof(have_sha)) == 0);
    if (!content_equal) {
        uint64_t diff = ((uint64_t)b.continuation_len > exp->content_len)
                            ? ((uint64_t)b.continuation_len - exp->content_len)
                            : (exp->content_len - (uint64_t)b.continuation_len);
        cm.lost_committed_bytes = diff ? diff : 1u;
        cm.torn_reads = 1u;
    }
    CHECK(content_equal, "crash recovery restored committed prefix byte-exactly");
    CHECK(b.turn == exp->turn && b.accepted == exp->accepted &&
          b.rejected == exp->rejected,
          "crash recovery restored turn/accepted/rejected counters (%u/%u vs %u)",
          b.turn, b.accepted, exp->turn);

    cm.committed_replayed = rep.committed_replayed;
    cm.torn_tail = rep.torn_tail;
    cm.rollback_recorded = (rep.rolled_back == (cut_inside_record ? 1u : 0u));
    CHECK(rep.committed_replayed == (uint64_t)prefix_ops,
          "replayed committed prefix %llu (want %u)",
          (unsigned long long)rep.committed_replayed, prefix_ops);
    CHECK(rep.corruption_detected == false, "torn tail is not flagged as corruption");
    if (cut_inside_record) {
        CHECK(rep.torn_tail, "torn tail detected and rolled back");
        CHECK(rep.rolled_back == 1u, "rolled back exactly one torn record");
    } else {
        CHECK(!rep.torn_tail, "clean record boundary is not a torn tail");
    }

    wubu_os_agent_destroy(&b);
    (void)rm_rf(ws);
    cm.ok = content_equal && cm.lost_committed_bytes == 0u && cm.torn_reads == 0u &&
            cm.rollback_recorded && rep.corruption_detected == false;
    return cm;
}

/* ------------------------------------------------------------------------- */
/* Corruption fixture (must be rejected, never silently repaired)           */
/* ------------------------------------------------------------------------- */

static bool run_corruption_fixture(void)
{
    char ws[512];
    make_workspace(ws, sizeof(ws), "corrupt");
    WuBuOSAgentCfg cfg;
    agent_cfg(&cfg, ws, 16u);

    WuBuOSAgent a;
    CHECK(wubu_os_agent_init(&a, &cfg) == WUBU_OS_OK, "corruption fixture init");
    for (uint32_t i = 0u; i < 6u; i++) {
        char text[96];
        int n = snprintf(text, sizeof(text), "committed-line-%u-abcdefghijklmnop\n", i);
        (void)wubu_os_agent_continuation_append(&a, text, (size_t)n);
    }
    char cpath[700];
    char jpath[700];
    snprintf(cpath, sizeof(cpath), "%s/%s", ws, cfg.continuation_name);
    snprintf(jpath, sizeof(jpath), "%s/%s.journal", ws, cfg.continuation_name);
    uint8_t before[WUBU_OS_AGENT_SHA256_BYTES];
    CHECK(wubu_os_agent_sha256_file(cpath, before) == WUBU_OS_OK, "continuation hash before");
    wubu_os_agent_destroy(&a);

    /* Flip one payload byte inside the first committed record. */
    int fd = open(jpath, O_RDWR);
    CHECK(fd >= 0, "open journal for corruption");
    if (fd >= 0) {
        uint8_t b = 0u;
        off_t off = 18 + 3;
        CHECK(pread(fd, &b, 1u, off) == 1, "read journal byte");
        b ^= 0x5Au;
        CHECK(pwrite(fd, &b, 1u, off) == 1, "flip journal payload byte");
        (void)close(fd);
    }

    WuBuOSAgent b;
    int irc = wubu_os_agent_init(&b, &cfg);
    bool rejected = false;
    if (irc == WUBU_OS_OK) {
        WuBuOSAgentRecoveryReport rep;
        int rrc = wubu_os_agent_recover(&b, &rep);
        rejected = (rrc != WUBU_OS_OK) && rep.corruption_detected;
        wubu_os_agent_destroy(&b);
    } else {
        rejected = true;
    }
    CHECK(rejected, "corrupted committed journal record rejected (init rc=%d)", irc);

    uint8_t after[WUBU_OS_AGENT_SHA256_BYTES];
    CHECK(wubu_os_agent_sha256_file(cpath, after) == WUBU_OS_OK &&
          memcmp(before, after, sizeof(before)) == 0,
          "corruption fixture did not silently rewrite the continuation");
    (void)rm_rf(ws);
    return rejected;
}

/* ------------------------------------------------------------------------- */
/* Schema-failure fixture (separate, planted failing)                        */
/* ------------------------------------------------------------------------- */

static bool run_schema_fixture(void)
{
    char ws[512];
    make_workspace(ws, sizeof(ws), "schema");
    WuBuOSAgentCfg cfg;
    agent_cfg(&cfg, ws, 8u);
    cfg.os.tool_max_expr_len = 32u;

    WuBuOSAgent a;
    CHECK(wubu_os_agent_init(&a, &cfg) == WUBU_OS_OK, "schema fixture init");
    char long_expr[128];
    memset(long_expr, '1', sizeof(long_expr) - 1u);
    long_expr[sizeof(long_expr) - 1u] = '\0';
    for (size_t i = 1u; i < sizeof(long_expr) - 1u; i += 2u) long_expr[i] = '+';

    WuBuOSAgentTurnResult tr;
    memset(&tr, 0, sizeof(tr));
    int rc = wubu_os_agent_turn(&a, long_expr, &tr);
    WuBuOSAgentStats st;
    wubu_os_agent_stats(&a, &st);
    bool caught = (rc != WUBU_OS_OK) && !tr.schema_valid && !tr.tool_valid &&
                  (st.schema_failures >= 1u);
    CHECK(caught, "over-long tool envelope fails schema validation (rc=%d, sf=%llu)",
          rc, (unsigned long long)st.schema_failures);
    wubu_os_agent_destroy(&a);
    (void)rm_rf(ws);
    return caught;
}

/* ------------------------------------------------------------------------- */
/* Recorder-authored audit chain at the agent turn boundary                  */
/* ------------------------------------------------------------------------- */

typedef struct {
    bool     verdicts_ok;
    bool     recovery_ok;
    bool     head_stable;
    bool     tamper_rejected;
    bool     truncation_rejected;
    bool     reorder_rejected;
    bool     count_mismatch_rejected;
    bool     path_guard_rejected;
    bool     disabled_ok;
    uint64_t audit_records;
    uint8_t  audit_head[WUBU_OS_AGENT_SHA256_BYTES];
} AuditMetrics;

static void make_audit_dirs(char *ws, size_t ws_cap, char *adir,
                            size_t adir_cap, const char *tag)
{
    char wtag[128];
    char atag[128];
    snprintf(wtag, sizeof(wtag), "%s_ws", tag);
    snprintf(atag, sizeof(atag), "%s_audit", tag);
    make_workspace(ws, ws_cap, wtag);
    make_workspace(adir, adir_cap, atag);
}

static void enable_audit(WuBuOSAgentCfg *cfg, const char *adir)
{
    wubu_os_audit_default_config(&cfg->audit);
    cfg->audit_enabled = true;
    snprintf(cfg->audit.log_path, sizeof(cfg->audit.log_path),
             "%s/audit.log", adir);
    snprintf(cfg->audit.anchor_path, sizeof(cfg->audit.anchor_path),
             "%s/audit.anchor", adir);
    snprintf(cfg->audit.recorder_id, sizeof(cfg->audit.recorder_id),
             "wubuos-recorder");
    snprintf(cfg->audit.agent_id, sizeof(cfg->audit.agent_id), "wubuos-agent");
    snprintf(cfg->audit.principal, sizeof(cfg->audit.principal),
             "wubuos-principal");
    for (size_t i = 0u; i < sizeof(cfg->audit.authority_key); i++) {
        cfg->audit.authority_key[i] = (uint8_t)(0x5Au ^ (uint8_t)i);
    }
    cfg->audit.has_authority_key = true;
    cfg->audit.max_records = 64u;
    cfg->audit.sync_on_write = false;
    cfg->audit_kind = 1u;
    cfg->audit_target = 0x1133ull;
}

static bool run_audit_turns(WuBuOSAgent *a)
{
    WuBuOSAgentTurnResult tr;
    memset(&tr, 0, sizeof(tr));
    int rc0 = wubu_os_agent_turn(a, "2+3*4", &tr);
    int rc1 = wubu_os_agent_turn(a, "1; rm -rf /", &tr);
    int rc2 = wubu_os_agent_turn(a, "(7-2)*6", &tr);
    return rc0 == WUBU_OS_OK && rc1 == WUBU_OS_EUNSAFE && rc2 == WUBU_OS_OK;
}

static bool run_audit_verdicts(AuditMetrics *am)
{
    char ws[512];
    char adir[512];
    make_audit_dirs(ws, sizeof(ws), adir, sizeof(adir), "audit_verdict");
    WuBuOSAgentCfg cfg;
    agent_cfg(&cfg, ws, 8u);
    enable_audit(&cfg, adir);

    WuBuOSAgent a;
    int irc = wubu_os_agent_init(&a, &cfg);
    CHECK(irc == WUBU_OS_OK, "audit verdict fixture init rc=%d", irc);
    if (irc != WUBU_OS_OK) {
        (void)rm_rf(ws);
        (void)rm_rf(adir);
        return false;
    }

    bool ok = run_audit_turns(&a);

    WuBuOSAuditInfo info;
    memset(&info, 0, sizeof(info));
    int av = wubu_os_audit_verify(&a.audit, &info);
    WuBuOSAuditRecord r0;
    WuBuOSAuditRecord r1;
    WuBuOSAuditRecord r2;
    memset(&r0, 0, sizeof(r0));
    memset(&r1, 0, sizeof(r1));
    memset(&r2, 0, sizeof(r2));
    if (av == WUBU_OS_AUDIT_OK && info.record_count == 3u) {
        (void)wubu_os_audit_read_record(&a.audit, 0u, &r0);
        (void)wubu_os_audit_read_record(&a.audit, 1u, &r1);
        (void)wubu_os_audit_read_record(&a.audit, 2u, &r2);
        ok = ok &&
             r0.verdict == WUBU_OS_AUDIT_VERDICT_ALLOW &&
             r1.verdict == WUBU_OS_AUDIT_VERDICT_DENY &&
             r2.verdict == WUBU_OS_AUDIT_VERDICT_ALLOW &&
             r0.tick == 1u && r1.tick == 2u && r2.tick == 3u &&
             r0.kind == cfg.audit_kind && r0.target == cfg.audit_target &&
             r1.kind == cfg.audit_kind && r1.target == cfg.audit_target &&
             strcmp(r0.actor, cfg.audit.agent_id) == 0 &&
             strcmp(r0.tool, "2+3*4") == 0 &&
             strstr(r0.detail, "value=14") != NULL &&
             strstr(r1.detail, "error=") != NULL;
    } else {
        ok = false;
    }
    WuBuOSAgentStats st;
    wubu_os_agent_stats(&a, &st);
    ok = ok && st.audit_records == 3u && st.audit_appended == 3u &&
         st.audit_verified;
    CHECK(ok, "audit verdicts record allow/deny/allow (records=%llu verified=%d)",
          (unsigned long long)info.record_count, av == WUBU_OS_AUDIT_OK);
    am->audit_records = info.record_count;
    if (av == WUBU_OS_AUDIT_OK) {
        memcpy(am->audit_head, info.head_hash, WUBU_OS_AGENT_SHA256_BYTES);
    }
    wubu_os_agent_destroy(&a);
    (void)rm_rf(ws);
    (void)rm_rf(adir);
    return ok;
}

static bool run_audit_recovery(AuditMetrics *am)
{
    char ws[512];
    char adir[512];
    make_audit_dirs(ws, sizeof(ws), adir, sizeof(adir), "audit_recover");
    WuBuOSAgentCfg cfg;
    agent_cfg(&cfg, ws, 8u);
    enable_audit(&cfg, adir);

    WuBuOSAgent a;
    int irc = wubu_os_agent_init(&a, &cfg);
    CHECK(irc == WUBU_OS_OK, "audit recovery fixture init rc=%d", irc);
    if (irc != WUBU_OS_OK) {
        (void)rm_rf(ws);
        (void)rm_rf(adir);
        return false;
    }
    bool ok = run_audit_turns(&a);
    uint8_t digest_before[WUBU_OS_AGENT_SHA256_BYTES];
    (void)wubu_os_agent_state_digest(&a, digest_before);
    wubu_os_agent_destroy(&a);

    WuBuOSAgentRecoveryReport rep1;
    memset(&rep1, 0, sizeof(rep1));
    int irc1 = wubu_os_agent_init(&a, &cfg);
    int rrc1 = (irc1 == WUBU_OS_OK) ? wubu_os_agent_recover(&a, &rep1) : irc1;
    uint8_t digest1[WUBU_OS_AGENT_SHA256_BYTES];
    memset(digest1, 0, sizeof(digest1));
    if (rrc1 == WUBU_OS_OK) (void)wubu_os_agent_state_digest(&a, digest1);
    WuBuOSAgentStats st1;
    memset(&st1, 0, sizeof(st1));
    if (irc1 == WUBU_OS_OK) wubu_os_agent_stats(&a, &st1);
    if (irc1 == WUBU_OS_OK) wubu_os_agent_destroy(&a);

    WuBuOSAgentRecoveryReport rep2;
    memset(&rep2, 0, sizeof(rep2));
    int irc2 = wubu_os_agent_init(&a, &cfg);
    int rrc2 = (irc2 == WUBU_OS_OK) ? wubu_os_agent_recover(&a, &rep2) : irc2;
    uint8_t digest2[WUBU_OS_AGENT_SHA256_BYTES];
    memset(digest2, 0, sizeof(digest2));
    if (rrc2 == WUBU_OS_OK) (void)wubu_os_agent_state_digest(&a, digest2);
    if (irc2 == WUBU_OS_OK) wubu_os_agent_destroy(&a);

    bool head_matches_prior =
        memcmp(rep1.audit_head, rep2.audit_head,
               WUBU_OS_AGENT_SHA256_BYTES) == 0;
    bool head_matches_verdicts =
        memcmp(rep1.audit_head, am->audit_head,
               WUBU_OS_AGENT_SHA256_BYTES) == 0;
    ok = ok && irc1 == WUBU_OS_OK && irc2 == WUBU_OS_OK &&
         rrc1 == WUBU_OS_OK && rrc2 == WUBU_OS_OK &&
         rep1.committed_replayed == 3u && rep2.committed_replayed == 3u &&
         rep1.audit_verified && rep2.audit_verified &&
         rep1.audit_records == 3u && rep2.audit_records == 3u &&
         head_matches_prior && head_matches_verdicts &&
         st1.audit_records == 3u && st1.audit_verified &&
         memcmp(digest_before, digest1,
                WUBU_OS_AGENT_SHA256_BYTES) == 0 &&
         memcmp(digest1, digest2, WUBU_OS_AGENT_SHA256_BYTES) == 0;
    CHECK(ok, "audit recovery verifies chain and stable head (rc=%d/%d, records=%llu)",
          rrc1, rrc2, (unsigned long long)rep1.audit_records);
    am->head_stable = head_matches_prior && head_matches_verdicts;

    WuBuOSAgentCfg pinned = cfg;
    pinned.audit.pin_head = true;
    pinned.audit.expected_count = rep1.audit_records;
    pinned.audit.expected_head_hash = rep1.audit_head;
    int irc3 = wubu_os_agent_init(&a, &pinned);
    bool pin_ok = (irc3 == WUBU_OS_OK);
    if (pin_ok) wubu_os_agent_destroy(&a);

    WuBuOSAgentCfg pinned_bad = cfg;
    pinned_bad.audit.pin_head = true;
    pinned_bad.audit.expected_count = rep1.audit_records + 1u;
    pinned_bad.audit.expected_head_hash = rep1.audit_head;
    int irc4 = wubu_os_agent_init(&a, &pinned_bad);
    bool pin_reject = (irc4 != WUBU_OS_OK);
    CHECK(pin_ok && pin_reject,
          "audit external count/head pin accepted (%d) and mismatch rejected (%d)",
          irc3, irc4);
    ok = ok && pin_ok && pin_reject;

    (void)rm_rf(ws);
    (void)rm_rf(adir);
    return ok;
}

typedef enum {
    AUDIT_TAMPER_BITFLIP = 1,
    AUDIT_TAMPER_TRUNCATE = 2,
    AUDIT_TAMPER_REORDER = 3
} AuditTamperKind;

static bool audit_flip_byte(const char *path, off_t off)
{
    int fd = open(path, O_RDWR);
    if (fd < 0) return false;
    uint8_t value = 0u;
    bool ok = pread(fd, &value, 1u, off) == 1;
    if (ok) {
        value ^= 0x5Au;
        ok = pwrite(fd, &value, 1u, off) == 1;
    }
    (void)close(fd);
    return ok;
}

static bool audit_swap_records(const char *path)
{
    uint8_t first[WUBU_OS_AUDIT_RECORD_BYTES];
    uint8_t second[WUBU_OS_AUDIT_RECORD_BYTES];
    off_t base = (off_t)WUBU_OS_AUDIT_HEADER_BYTES;
    int fd = open(path, O_RDWR);
    if (fd < 0) return false;
    bool ok = pread(fd, first, sizeof(first), base) == (ssize_t)sizeof(first) &&
              pread(fd, second, sizeof(second),
                    base + (off_t)WUBU_OS_AUDIT_RECORD_BYTES) ==
                  (ssize_t)sizeof(second);
    if (ok) {
        ok = pwrite(fd, second, sizeof(second), base) ==
                 (ssize_t)sizeof(second) &&
             pwrite(fd, first, sizeof(first),
                    base + (off_t)WUBU_OS_AUDIT_RECORD_BYTES) ==
                 (ssize_t)sizeof(first);
    }
    (void)close(fd);
    return ok;
}

static bool audit_truncate_tail(const char *path)
{
    int fd = open(path, O_RDWR);
    if (fd < 0) return false;
    off_t cut = (off_t)(WUBU_OS_AUDIT_HEADER_BYTES +
                        WUBU_OS_AUDIT_RECORD_BYTES);
    bool ok = ftruncate(fd, cut) == 0;
    (void)close(fd);
    return ok;
}

static bool run_audit_tamper(AuditTamperKind kind, const char *tag)
{
    char ws[512];
    char adir[512];
    make_audit_dirs(ws, sizeof(ws), adir, sizeof(adir), tag);
    WuBuOSAgentCfg cfg;
    agent_cfg(&cfg, ws, 8u);
    enable_audit(&cfg, adir);

    WuBuOSAgent a;
    int irc = wubu_os_agent_init(&a, &cfg);
    CHECK(irc == WUBU_OS_OK, "audit %s fixture init rc=%d", tag, irc);
    if (irc != WUBU_OS_OK) {
        (void)rm_rf(ws);
        (void)rm_rf(adir);
        return false;
    }
    bool ok = run_audit_turns(&a);
    wubu_os_agent_destroy(&a);

    irc = wubu_os_agent_init(&a, &cfg);
    bool tampered = false;
    if (irc == WUBU_OS_OK) {
        if (kind == AUDIT_TAMPER_BITFLIP) {
            tampered = audit_flip_byte(
                cfg.audit.log_path,
                (off_t)(WUBU_OS_AUDIT_HEADER_BYTES +
                        WUBU_OS_AUDIT_RECORD_BYTES + 20u));
        } else if (kind == AUDIT_TAMPER_TRUNCATE) {
            tampered = audit_truncate_tail(cfg.audit.log_path);
        } else {
            tampered = audit_swap_records(cfg.audit.log_path);
        }
    }
    WuBuOSAgentRecoveryReport rep;
    memset(&rep, 0, sizeof(rep));
    int rrc = (irc == WUBU_OS_OK) ? wubu_os_agent_recover(&a, &rep) : irc;
    bool rejected = tampered && rrc == WUBU_OS_AGENT_EAUDIT &&
                    !rep.audit_verified && !rep.applied;
    CHECK(rejected, "audit %s rejected at recovery (rc=%d, tampered=%d)",
          tag, rrc, tampered ? 1 : 0);
    if (irc == WUBU_OS_OK) wubu_os_agent_destroy(&a);
    (void)rm_rf(ws);
    (void)rm_rf(adir);
    return ok && rejected;
}

static bool run_audit_count_mismatch(void)
{
    char ws[512];
    char adir[512];
    make_audit_dirs(ws, sizeof(ws), adir, sizeof(adir), "audit_count");
    WuBuOSAgentCfg cfg;
    agent_cfg(&cfg, ws, 8u);
    enable_audit(&cfg, adir);

    WuBuOSAgent a;
    int irc = wubu_os_agent_init(&a, &cfg);
    CHECK(irc == WUBU_OS_OK, "audit count fixture init rc=%d", irc);
    if (irc != WUBU_OS_OK) {
        (void)rm_rf(ws);
        (void)rm_rf(adir);
        return false;
    }
    bool ok = run_audit_turns(&a);
    wubu_os_agent_destroy(&a);

    WuBuOSAuditConfig acfg = cfg.audit;
    snprintf(acfg.agent_root, sizeof(acfg.agent_root), "%s", ws);
    WuBuOSAuditLog log;
    memset(&log, 0, sizeof(log));
    int lrc = wubu_os_audit_init(&log, &acfg);
    WuBuOSAuditEvent ev;
    memset(&ev, 0, sizeof(ev));
    ev.tick = 4u;
    ev.kind = cfg.audit_kind;
    ev.verdict = WUBU_OS_AUDIT_VERDICT_ALLOW;
    ev.target = cfg.audit_target;
    snprintf(ev.tool, sizeof(ev.tool), "extra");
    snprintf(ev.detail, sizeof(ev.detail), "extra");
    int arc = (lrc == WUBU_OS_AUDIT_OK)
                  ? wubu_os_audit_append(&log, &ev)
                  : lrc;
    if (lrc == WUBU_OS_AUDIT_OK) wubu_os_audit_destroy(&log);

    WuBuOSAgentRecoveryReport rep;
    memset(&rep, 0, sizeof(rep));
    irc = wubu_os_agent_init(&a, &cfg);
    int rrc = (irc == WUBU_OS_OK)
                  ? wubu_os_agent_recover(&a, &rep)
                  : irc;
    bool rejected = lrc == WUBU_OS_AUDIT_OK && arc == WUBU_OS_AUDIT_OK &&
                    irc == WUBU_OS_OK &&
                    rrc == WUBU_OS_AGENT_EAUDIT &&
                    !rep.audit_verified && rep.audit_records == 4u &&
                    !rep.applied;
    CHECK(rejected, "audit anchor count %llu vs replayed 3 fails closed (rc=%d)",
          (unsigned long long)rep.audit_records, rrc);
    if (irc == WUBU_OS_OK) wubu_os_agent_destroy(&a);
    (void)rm_rf(ws);
    (void)rm_rf(adir);
    return ok && rejected;
}

static bool run_audit_path_guard(void)
{
    char ws[256];
    char adir[512];
    make_audit_dirs(ws, sizeof(ws), adir, sizeof(adir), "audit_guard");
    WuBuOSAgentCfg cfg;
    agent_cfg(&cfg, ws, 4u);
    enable_audit(&cfg, adir);

    WuBuOSAgentCfg bad = cfg;
    snprintf(bad.audit.log_path, sizeof(bad.audit.log_path), "%s/audit.log",
             ws);
    bool log_inside = wubu_os_agent_validate_config(&bad) != WUBU_OS_OK;
    WuBuOSAgent a;
    int log_irc = wubu_os_agent_init(&a, &bad);
    bool log_init = log_irc != WUBU_OS_OK;
    if (!log_init) wubu_os_agent_destroy(&a);

    bad = cfg;
    snprintf(bad.audit.anchor_path, sizeof(bad.audit.anchor_path),
             "%s/audit.anchor", ws);
    bool anchor_inside = wubu_os_agent_validate_config(&bad) != WUBU_OS_OK;

    bad = cfg;
    bad.audit.has_authority_key = false;
    bool no_key = wubu_os_agent_validate_config(&bad) != WUBU_OS_OK;

    bad = cfg;
    bad.audit.max_records = 0u;
    bool bad_bound = wubu_os_agent_validate_config(&bad) != WUBU_OS_OK;

    bad = cfg;
    bad.audit_kind = 0u;
    bool no_kind = wubu_os_agent_validate_config(&bad) != WUBU_OS_OK;

    bool ok = log_inside && log_init && anchor_inside && no_key &&
              bad_bound && no_kind;
    CHECK(ok,
          "audit path/key/bound guard (log=%d init=%d anchor=%d key=%d bound=%d kind=%d)",
          log_inside ? 1 : 0, log_init ? 1 : 0, anchor_inside ? 1 : 0,
          no_key ? 1 : 0, bad_bound ? 1 : 0, no_kind ? 1 : 0);
    (void)rm_rf(ws);
    (void)rm_rf(adir);
    return ok;
}

static bool run_audit_disabled(void)
{
    char ws_a[512];
    char adir_a[512];
    char ws_b[512];
    char adir_b[512];
    make_audit_dirs(ws_a, sizeof(ws_a), adir_a, sizeof(adir_a),
                    "audit_disabled");
    make_audit_dirs(ws_b, sizeof(ws_b), adir_b, sizeof(adir_b),
                    "audit_plain");

    WuBuOSAgentCfg cfg_a;
    agent_cfg(&cfg_a, ws_a, 8u);
    enable_audit(&cfg_a, adir_a);
    cfg_a.audit_enabled = false;
    WuBuOSAgentCfg cfg_b;
    agent_cfg(&cfg_b, ws_b, 8u);

    WuBuOSAgent a;
    WuBuOSAgent b;
    bool ok = true;
    int irc_a = wubu_os_agent_init(&a, &cfg_a);
    int irc_b = wubu_os_agent_init(&b, &cfg_b);
    if (irc_a == WUBU_OS_OK && irc_b == WUBU_OS_OK) {
        ok = run_audit_turns(&a) && run_audit_turns(&b);
        WuBuOSAgentStats sa;
        WuBuOSAgentStats sb;
        wubu_os_agent_stats(&a, &sa);
        wubu_os_agent_stats(&b, &sb);
        ok = ok &&
             memcmp(sa.state_sha256, sb.state_sha256,
                    WUBU_OS_AGENT_SHA256_BYTES) == 0 &&
             sa.audit_records == 0u && sa.audit_appended == 0u &&
             !sa.audit_verified && !sb.audit_verified;
        wubu_os_agent_destroy(&a);
        wubu_os_agent_destroy(&b);

        WuBuOSAgentRecoveryReport rep;
        memset(&rep, 0, sizeof(rep));
        int rrc = wubu_os_agent_init(&a, &cfg_a);
        if (rrc == WUBU_OS_OK) {
            rrc = wubu_os_agent_recover(&a, &rep);
            wubu_os_agent_destroy(&a);
        }
        ok = ok && rrc == WUBU_OS_OK && !rep.audit_verified &&
             rep.audit_records == 0u && rep.audit_head[0] == 0u;
        ok = ok && access(cfg_a.audit.log_path, F_OK) != 0 &&
             access(cfg_a.audit.anchor_path, F_OK) != 0;
    } else {
        ok = false;
        if (irc_a == WUBU_OS_OK) wubu_os_agent_destroy(&a);
        if (irc_b == WUBU_OS_OK) wubu_os_agent_destroy(&b);
    }
    CHECK(ok, "audit-disabled config keeps historical behavior (rc=%d/%d)",
          irc_a, irc_b);
    (void)rm_rf(ws_a);
    (void)rm_rf(adir_a);
    (void)rm_rf(ws_b);
    (void)rm_rf(adir_b);
    return ok;
}

/* ------------------------------------------------------------------------- */
/* Long-context needle recall                                                */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t haystack_tokens;
    double   pager_recall;
    bool     eval_hit;
    double   recall;
    bool     payload_ok;
    bool     crc_ok;
    bool     ok;
} NeedleMetrics;

static double run_needle_walk(const WuBuOSAgentCfg *base, uint32_t haystack_tokens,
                              uint64_t seed, bool *payload_ok, bool *crc_ok,
                              bool *eval_hit, double *pager_recall)
{
    NeedleMetrics nm;
    memset(&nm, 0, sizeof(nm));
    *payload_ok = false;
    *crc_ok = false;
    *eval_hit = false;
    *pager_recall = 0.0;

    char ws[512];
    make_workspace(ws, sizeof(ws), "needle");
    WuBuOSAgentCfg cfg = *base;
    snprintf(cfg.workspace_root, sizeof(cfg.workspace_root), "%s", ws);
    cfg.seed = seed;

    WuBuOSAgent a;
    int irc = wubu_os_agent_init(&a, &cfg);
    CHECK(irc == WUBU_OS_OK, "needle agent init rc=%d", irc);
    if (irc != WUBU_OS_OK) { (void)rm_rf(ws); return 0.0; }

    WuBuOSAgentNeedleReport nrep;
    memset(&nrep, 0, sizeof(nrep));
    int nrc = wubu_os_agent_eval_needle(&a, haystack_tokens, &nrep);
    CHECK(nrc == WUBU_OS_OK, "pager needle bench rc=%d", nrc);
    nm.pager_recall = nrep.recall;
    nm.payload_ok = nrep.payload_verified;
    *payload_ok = nrep.payload_verified;
    *pager_recall = nrep.recall;
    CHECK(nrep.recall >= 0.0 && nrep.recall <= 1.0, "pager recall in range (%.6f)", nrep.recall);
    wubu_os_agent_destroy(&a);

    /* Model-backed exact-recall harness (wubu_kvfs_eval_needle). */
    WuBuConfig wcfg = wubu_preset(WUBU_SCALE_TINY);
    wcfg.max_ctx = WUBU_KVFS_MAX_CTX_LIMIT;
    wcfg.max_gen = WUBU_KVFS_MAX_GEN_LIMIT;
    wcfg.attn_head_dim = 8u;
    char err[128] = {0};
    int vrc = wubu_validate_config(&wcfg, err, sizeof(err));
    CHECK(vrc == 0, "needle model config validates (%s)", err);
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    int minit = (vrc == 0) ? wubu_init(&m, &wcfg, seed) : -1;
    CHECK(minit == 0, "needle model init rc=%d", minit);
    if (minit == 0) {
        char ndir[700];
        snprintf(ndir, sizeof(ndir), "%s/model_kv", ws);
        WuBuKVFSNeedleReport krep;
        memset(&krep, 0, sizeof(krep));
        int krc = wubu_kvfs_eval_needle(&m, ndir, "WuBu-Key: 948271", (size_t)haystack_tokens,
                                        base->os.kv_page_tokens, base->os.kv_ram_pages,
                                        WUBU_KVFS_QUANT_INT8, &krep);
        CHECK(krc == 0, "wubu_kvfs_eval_needle rc=%d", krc);
        *eval_hit = (krc == 0) && krep.needle_page_hit_topk && krep.crc_all_valid;
        CHECK(*eval_hit, "wubu_kvfs_eval_needle hit top-k page (top1=%u exp=%u)",
              krep.retrieved_top1_page, krep.needle_page_idx);
        wubu_free(&m);
    }

    (void)rm_rf(ws);
    nm.haystack_tokens = haystack_tokens;
    nm.eval_hit = *eval_hit;
    nm.recall = fmin(nm.pager_recall, *eval_hit ? 1.0 : 0.0);
    nm.crc_ok = *crc_ok = nm.recall > 0.0;
    nm.ok = (nm.recall > 0.0);
    return nm.recall;
}

/* ------------------------------------------------------------------------- */
/* Gate report                                                               */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t resets_done;
    uint64_t continuation_bytes_lost;
    bool     continuation_sha_match;
    uint32_t needle_tokens;
    double   needle_recall;
    uint32_t turns;
    double   schema_failure_rate;
    uint32_t unsafe_planted;
    uint32_t unsafe_accepted;
    uint64_t tool_rejected;
    uint64_t input_tokens;
    uint64_t storage_bytes;
    double   storage_amplification;
    uint64_t recovery_lost_committed_bytes;
    uint64_t recovery_torn_reads;
    uint64_t recovery_committed_replayed;
    bool     corruption_rejected;
    uint64_t audit_records;
    bool     audit_verdicts;
    bool     audit_recovery;
    bool     audit_head_stable;
    bool     audit_tamper_rejected;
    bool     audit_truncation_rejected;
    bool     audit_reorder_rejected;
    bool     audit_count_mismatch_rejected;
    bool     audit_path_guard_rejected;
    bool     audit_disabled_ok;
    char     audit_head[65];
    double   max_bn2;
    bool     finite;
    bool     fixture_continuation_roundtrip;
    bool     fixture_needle_recall;
    bool     fixture_multi_turn_tools;
    bool     fixture_unsafe_rejected;
    bool     fixture_storage_amplification;
    bool     fixture_crash_recovery;
    bool     fixture_corruption_rejected;
    bool     fixture_audit_verdicts;
    bool     fixture_audit_recovery;
    bool     fixture_audit_tamper_rejected;
    bool     fixture_audit_count_mismatch_rejected;
    bool     fixture_audit_path_guard;
    bool     fixture_audit_disabled;
    bool     fixture_planted_rejections;
    bool     fixture_schema_zero_failures;
    bool     passed;
} GateReport;

static void emit_gate_json(FILE *f, const TestArgs *args, const GateReport *r)
{
    fprintf(f, "{%s", "\"schema\":\"wubu.os_agent_gate/1\",");
    fprintf(f, "\"config\":{");
    fprintf(f, "\"turns\":%u,\"resets\":%u,\"min_turns\":%u,\"min_resets\":%u,",
            args->turns, args->resets, args->min_turns, args->min_resets);
    fprintf(f, "\"needle_tokens\":%u,\"min_recall\":%.17g,", args->needle_tokens,
            args->min_recall);
    fprintf(f, "\"max_amplification\":%.17g,\"bn2_max\":%.17g,\"seed\":%llu},",
            args->max_amplification, args->bn2_max, (unsigned long long)args->seed);
    fprintf(f, "\"metrics\":{");
    fprintf(f, "\"context_resets\":%u,", r->resets_done);
    fprintf(f, "\"continuation_bytes_lost\":%llu,", (unsigned long long)r->continuation_bytes_lost);
    fprintf(f, "\"continuation_sha_match\":%s,", r->continuation_sha_match ? "true" : "false");
    fprintf(f, "\"needle_tokens\":%u,", r->needle_tokens);
    fprintf(f, "\"needle_recall\":%.17g,", r->needle_recall);
    fprintf(f, "\"turns\":%u,", r->turns);
    fprintf(f, "\"schema_failure_rate\":%.17g,", r->schema_failure_rate);
    fprintf(f, "\"unsafe_planted\":%u,", r->unsafe_planted);
    fprintf(f, "\"unsafe_accepted\":%u,", r->unsafe_accepted);
    fprintf(f, "\"tool_rejected\":%llu,", (unsigned long long)r->tool_rejected);
    fprintf(f, "\"input_tokens\":%llu,", (unsigned long long)r->input_tokens);
    fprintf(f, "\"storage_bytes\":%llu,", (unsigned long long)r->storage_bytes);
    fprintf(f, "\"storage_amplification\":%.17g,", r->storage_amplification);
    fprintf(f, "\"recovery_lost_committed_bytes\":%llu,",
            (unsigned long long)r->recovery_lost_committed_bytes);
    fprintf(f, "\"recovery_torn_reads\":%llu,", (unsigned long long)r->recovery_torn_reads);
    fprintf(f, "\"recovery_committed_replayed\":%llu,",
            (unsigned long long)r->recovery_committed_replayed);
    fprintf(f, "\"corruption_rejected\":%s,", r->corruption_rejected ? "true" : "false");
    fprintf(f, "\"audit_records\":%llu,", (unsigned long long)r->audit_records);
    fprintf(f, "\"audit_verdicts\":%s,", r->audit_verdicts ? "true" : "false");
    fprintf(f, "\"audit_recovery\":%s,", r->audit_recovery ? "true" : "false");
    fprintf(f, "\"audit_head_stable\":%s,", r->audit_head_stable ? "true" : "false");
    fprintf(f, "\"audit_tamper_rejected\":%s,", r->audit_tamper_rejected ? "true" : "false");
    fprintf(f, "\"audit_truncation_rejected\":%s,", r->audit_truncation_rejected ? "true" : "false");
    fprintf(f, "\"audit_reorder_rejected\":%s,", r->audit_reorder_rejected ? "true" : "false");
    fprintf(f, "\"audit_count_mismatch_rejected\":%s,",
            r->audit_count_mismatch_rejected ? "true" : "false");
    fprintf(f, "\"audit_path_guard_rejected\":%s,",
            r->audit_path_guard_rejected ? "true" : "false");
    fprintf(f, "\"audit_disabled_ok\":%s,", r->audit_disabled_ok ? "true" : "false");
    fprintf(f, "\"audit_head\":\"%s\",", r->audit_head);
    fprintf(f, "\"max_bn2\":%.17g,", r->max_bn2);
    fprintf(f, "\"finite\":%s},", r->finite ? "true" : "false");
    fprintf(f, "\"fixtures\":{");
    fprintf(f, "\"continuation_roundtrip\":%s,", r->fixture_continuation_roundtrip ? "true" : "false");
    fprintf(f, "\"needle_recall\":%s,", r->fixture_needle_recall ? "true" : "false");
    fprintf(f, "\"multi_turn_tools\":%s,", r->fixture_multi_turn_tools ? "true" : "false");
    fprintf(f, "\"unsafe_rejected\":%s,", r->fixture_unsafe_rejected ? "true" : "false");
    fprintf(f, "\"storage_amplification\":%s,", r->fixture_storage_amplification ? "true" : "false");
    fprintf(f, "\"crash_recovery\":%s,", r->fixture_crash_recovery ? "true" : "false");
    fprintf(f, "\"corruption_rejected\":%s,", r->fixture_corruption_rejected ? "true" : "false");
    fprintf(f, "\"audit_verdicts\":%s,", r->fixture_audit_verdicts ? "true" : "false");
    fprintf(f, "\"audit_recovery\":%s,", r->fixture_audit_recovery ? "true" : "false");
    fprintf(f, "\"audit_tamper_rejected\":%s,",
            r->fixture_audit_tamper_rejected ? "true" : "false");
    fprintf(f, "\"audit_count_mismatch_rejected\":%s,",
            r->fixture_audit_count_mismatch_rejected ? "true" : "false");
    fprintf(f, "\"audit_path_guard\":%s,", r->fixture_audit_path_guard ? "true" : "false");
    fprintf(f, "\"audit_disabled\":%s,", r->fixture_audit_disabled ? "true" : "false");
    fprintf(f, "\"planted_rejections\":%s,", r->fixture_planted_rejections ? "true" : "false");
    fprintf(f, "\"schema_zero_failures\":%s},", r->fixture_schema_zero_failures ? "true" : "false");
    fprintf(f, "\"passed\":%s}\n", r->passed ? "true" : "false");
}

/* ------------------------------------------------------------------------- */
/* main                                                                      */
/* ------------------------------------------------------------------------- */

int main(int argc, char **argv)
{
    TestArgs args;
    memset(&args, 0, sizeof(args));
    args.gate = false;
    args.turns = 0u;
    args.resets = 0u;
    args.min_turns = 50u;
    args.min_resets = 3u;
    args.needle_tokens = 0u;
    args.min_recall = 0.90;
    args.max_amplification = 1.1;
    args.bn2_max = 0.80;
    args.seed = 42u;
    args.json_out = NULL;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (strcmp(a, "--gate") == 0) {
            args.gate = true;
        } else if (strcmp(a, "--turns") == 0 && v) {
            args.turns = parse_u32(v, args.turns); i++;
        } else if (strcmp(a, "--resets") == 0 && v) {
            args.resets = parse_u32(v, args.resets); i++;
        } else if (strcmp(a, "--min-turns") == 0 && v) {
            args.min_turns = parse_u32(v, args.min_turns); i++;
        } else if (strcmp(a, "--min-resets") == 0 && v) {
            args.min_resets = parse_u32(v, args.min_resets); i++;
        } else if (strcmp(a, "--needle-tokens") == 0 && v) {
            args.needle_tokens = parse_u32(v, args.needle_tokens); i++;
        } else if (strcmp(a, "--min-recall") == 0 && v) {
            args.min_recall = parse_double_val(v, args.min_recall); i++;
        } else if (strcmp(a, "--max-amplification") == 0 && v) {
            args.max_amplification = parse_double_val(v, args.max_amplification); i++;
        } else if (strcmp(a, "--bn2-max") == 0 && v) {
            args.bn2_max = parse_double_val(v, args.bn2_max); i++;
        } else if (strcmp(a, "--seed") == 0 && v) {
            args.seed = parse_u64(v, args.seed); i++;
        } else if (strcmp(a, "--json-out") == 0 && v) {
            args.json_out = v; i++;
        }
    }

    uint32_t turns = (args.turns > args.min_turns) ? args.turns : args.min_turns;
    uint32_t resets = (args.resets > args.min_resets) ? args.resets : args.min_resets;
    if (turns == 0u) turns = args.min_turns ? args.min_turns : 1u;
    uint32_t needle_tokens = args.needle_tokens;
    if (needle_tokens == 0u) needle_tokens = args.gate ? 1048576u : 16384u;

    printf("=== WuBuOS agentic filesystem KV-cache test suite ===\n");
    test_config_and_hashing();
    test_continuation_basics();

    GateReport rep;
    memset(&rep, 0, sizeof(rep));
    rep.needle_tokens = needle_tokens;
    rep.turns = turns;
    rep.continuation_sha_match = true;

    /* --- continuation round-trip + context resets + storage amplification --- */
    {
        char ws[512];
        make_workspace(ws, sizeof(ws), "episode");
        WuBuOSAgentCfg cfg;
        agent_cfg(&cfg, ws, turns);
        EpisodeMetrics em = run_continuation_episode(&cfg, resets, turns, args.seed);
        rep.resets_done = em.resets_done;
        rep.continuation_bytes_lost = em.bytes_lost;
        rep.continuation_sha_match = em.sha_match;
        rep.input_tokens = em.input_tokens;
        rep.storage_bytes = em.storage_bytes;
        rep.storage_amplification = em.amplification;

        WuBuOSAgent a;
        if (wubu_os_agent_init(&a, &cfg) == WUBU_OS_OK) {
            (void)wubu_os_agent_recover(&a, NULL);
            rep.max_bn2 = wubu_os_agent_max_bn2(&a);
            if (!isfinite(rep.max_bn2)) rep.finite = false;
            wubu_os_agent_destroy(&a);
        }
        (void)rm_rf(ws);
    }

    /* --- multi-turn tool use --- */
    TurnMetrics tm;
    {
        char ws[512];
        make_workspace(ws, sizeof(ws), "tools");
        WuBuOSAgentCfg cfg;
        agent_cfg(&cfg, ws, turns);
        tm = run_tool_episode(&cfg, turns);
        (void)rm_rf(ws);
    }
    rep.schema_failure_rate = tm.schema_failure_rate;
    rep.unsafe_planted = tm.unsafe_planted;
    rep.unsafe_accepted = tm.unsafe_accepted;
    rep.tool_rejected = (uint64_t)tm.rejected + tm.audit_rejected;

    /* --- crash recovery at seeded cut points --- */
    CrashMetrics crash;
    memset(&crash, 0, sizeof(crash));
    {
        char ws[512];
        make_workspace(ws, sizeof(ws), "crashbase");
        WuBuOSAgentCfg cfg;
        agent_cfg(&cfg, ws, 16u);
        CrashMetrics c0 = run_crash_scenario(&cfg, args.seed, true);
        CrashMetrics c1 = run_crash_scenario(&cfg, args.seed ^ 0x5A5Aull, false);
        crash = c0;
        if (c1.lost_committed_bytes > crash.lost_committed_bytes) {
            crash.lost_committed_bytes = c1.lost_committed_bytes;
        }
        if (c1.torn_reads > crash.torn_reads) crash.torn_reads = c1.torn_reads;
        crash.ok = c0.ok && c1.ok;
        (void)rm_rf(ws);
    }
    rep.recovery_lost_committed_bytes = crash.lost_committed_bytes;
    rep.recovery_torn_reads = crash.torn_reads;
    rep.recovery_committed_replayed = crash.committed_replayed;

    /* --- corruption + schema fixtures --- */
    rep.corruption_rejected = run_corruption_fixture();
    bool schema_caught = run_schema_fixture();

    /* --- recorder-authored audit chain at the live agent boundary --- */
    AuditMetrics am;
    memset(&am, 0, sizeof(am));
    am.verdicts_ok = run_audit_verdicts(&am);
    am.recovery_ok = run_audit_recovery(&am);
    am.tamper_rejected = run_audit_tamper(AUDIT_TAMPER_BITFLIP, "bitflip");
    am.truncation_rejected =
        run_audit_tamper(AUDIT_TAMPER_TRUNCATE, "truncate");
    am.reorder_rejected = run_audit_tamper(AUDIT_TAMPER_REORDER, "reorder");
    am.count_mismatch_rejected = run_audit_count_mismatch();
    am.path_guard_rejected = run_audit_path_guard();
    am.disabled_ok = run_audit_disabled();
    rep.audit_records = am.audit_records;
    rep.audit_verdicts = am.verdicts_ok;
    rep.audit_recovery = am.recovery_ok;
    rep.audit_head_stable = am.head_stable;
    rep.audit_tamper_rejected = am.tamper_rejected;
    rep.audit_truncation_rejected = am.truncation_rejected;
    rep.audit_reorder_rejected = am.reorder_rejected;
    rep.audit_count_mismatch_rejected = am.count_mismatch_rejected;
    rep.audit_path_guard_rejected = am.path_guard_rejected;
    rep.audit_disabled_ok = am.disabled_ok;
    sha_hex(am.audit_head, rep.audit_head);
    printf("WUBU_OS_AGENT_AUDIT_SUMMARY records=%llu head=%s "
           "verdicts=%d clean_recovery=%d head_stable=%d "
           "tamper_rejected=%d truncate_rejected=%d reorder_rejected=%d "
           "count_mismatch_rejected=%d path_guard_rejected=%d disabled_ok=%d\n",
           (unsigned long long)rep.audit_records, rep.audit_head,
           rep.audit_verdicts ? 1 : 0, rep.audit_recovery ? 1 : 0,
           rep.audit_head_stable ? 1 : 0,
           rep.audit_tamper_rejected ? 1 : 0,
           rep.audit_truncation_rejected ? 1 : 0,
           rep.audit_reorder_rejected ? 1 : 0,
           rep.audit_count_mismatch_rejected ? 1 : 0,
           rep.audit_path_guard_rejected ? 1 : 0,
           rep.audit_disabled_ok ? 1 : 0);

    /* --- long-context needle recall --- */
    {
        char ws[512];
        make_workspace(ws, sizeof(ws), "needlebase");
        WuBuOSAgentCfg cfg;
        agent_cfg(&cfg, ws, 1u);
        bool payload_ok = false, crc_ok = false, eval_hit = false;
        double pager_recall = 0.0;
        double recall = run_needle_walk(&cfg, needle_tokens, args.seed,
                                        &payload_ok, &crc_ok, &eval_hit, &pager_recall);
        rep.needle_recall = recall;
        (void)payload_ok;
        (void)crc_ok;
        (void)eval_hit;
        (void)pager_recall;
        (void)rm_rf(ws);
    }

    /* --- finite metric audit --- */
    rep.finite = isfinite(rep.needle_recall) &&
                 isfinite(rep.schema_failure_rate) &&
                 isfinite(rep.storage_amplification) &&
                 isfinite(rep.max_bn2);

    /* --- thresholds (mirrors scripts/wubu_os_agent_gate.py) --- */
    rep.fixture_continuation_roundtrip =
        (rep.resets_done >= args.min_resets) && rep.continuation_bytes_lost == 0u &&
        rep.continuation_sha_match;
    rep.fixture_needle_recall = (rep.needle_tokens >= needle_tokens) &&
                                (rep.needle_recall >= args.min_recall);
    rep.fixture_multi_turn_tools =
        (tm.turns >= args.min_turns) && (tm.unsafe_accepted == 0u) &&
        (tm.schema_failures == 0u) && tm.ok;
    rep.fixture_unsafe_rejected = (tm.unsafe_planted > 0u) &&
                                  (tm.unsafe_accepted == 0u) &&
                                  (tm.rejected >= tm.unsafe_planted);
    rep.fixture_storage_amplification =
        (rep.storage_amplification >= 0.0) &&
        (rep.storage_amplification <= args.max_amplification);
    rep.fixture_crash_recovery = crash.ok &&
                                 (rep.recovery_lost_committed_bytes == 0u) &&
                                 (rep.recovery_torn_reads == 0u) &&
                                 (rep.recovery_committed_replayed > 0u);
    rep.fixture_corruption_rejected = rep.corruption_rejected;
    rep.fixture_audit_verdicts = am.verdicts_ok;
    rep.fixture_audit_recovery = am.recovery_ok && am.head_stable;
    rep.fixture_audit_tamper_rejected =
        am.tamper_rejected && am.truncation_rejected && am.reorder_rejected;
    rep.fixture_audit_count_mismatch_rejected = am.count_mismatch_rejected;
    rep.fixture_audit_path_guard = am.path_guard_rejected;
    rep.fixture_audit_disabled = am.disabled_ok;
    rep.fixture_planted_rejections = schema_caught && rep.corruption_rejected;
    rep.fixture_schema_zero_failures = (tm.schema_failures == 0u) &&
                                       (tm.schema_failure_rate <= 0.0);
    rep.passed = rep.fixture_continuation_roundtrip &&
                 rep.fixture_needle_recall &&
                 rep.fixture_multi_turn_tools &&
                 rep.fixture_unsafe_rejected &&
                 rep.fixture_storage_amplification &&
                 rep.fixture_crash_recovery &&
                 rep.fixture_corruption_rejected &&
                 rep.fixture_audit_verdicts &&
                 rep.fixture_audit_recovery &&
                 rep.fixture_audit_tamper_rejected &&
                 rep.fixture_audit_count_mismatch_rejected &&
                 rep.fixture_audit_path_guard &&
                 rep.fixture_audit_disabled &&
                 rep.fixture_planted_rejections &&
                 rep.fixture_schema_zero_failures &&
                 (rep.max_bn2 <= args.bn2_max) && rep.finite;

    printf("WUBU_OS_AGENT_GATE_JSON ");
    emit_gate_json(stdout, &args, &rep);
    if (args.json_out) {
        FILE *f = fopen(args.json_out, "w");
        if (f) {
            emit_gate_json(f, &args, &rep);
            fclose(f);
        } else {
            fprintf(stderr, "FAIL: cannot write %s\n", args.json_out);
            g_fail++;
        }
    }

    CHECK(rep.max_bn2 <= args.bn2_max, "max_bn2 %.6f <= %.6f", rep.max_bn2, args.bn2_max);
    CHECK(rep.fixture_continuation_roundtrip, "continuation round-trip fixture");
    CHECK(rep.fixture_needle_recall, "needle recall fixture (%.4f >= %.4f)",
          rep.needle_recall, args.min_recall);
    CHECK(rep.fixture_multi_turn_tools, "multi-turn tool fixture");
    CHECK(rep.fixture_storage_amplification, "storage amplification fixture (%.4f <= %.4f)",
          rep.storage_amplification, args.max_amplification);

    printf("\nwubuos_agent tests: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0 && rep.passed) ? 0 : 1;
}
