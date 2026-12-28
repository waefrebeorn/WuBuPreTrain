/*
 * test_wubu_os_agent_session.c -- Phase 21 Lane 26: episode-persistent and
 * recoverable WuBuOS agent sessions across separate init + recover lifetimes.
 *
 * Covers:
 *   - two turns across two independent init + recover sessions on one
 *     workspace (turns 1 -> 2, continuation bytes and state digest preserved
 *     and continued deterministically)
 *   - max_turns fails closed on the next turn without mutating state
 *   - tampered committed journal record rejected fail-closed
 *   - torn tail rolled back exactly (only the torn bytes are truncated)
 *   - zero-record recovery fixture still yields turn 1
 *
 * Emits WUBU_OS_AGENT_SESSION_GATE_JSON for
 * scripts/wubu_os_agent_session_gate.py.
 */
#include "wubu_os_agent.h"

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
static int g_checks = 0;

#define CHECK(cond, fmt, ...) do { \
    g_checks++; \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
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
            if (strcmp(ent->d_name, ".") == 0 ||
                strcmp(ent->d_name, "..") == 0) continue;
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
    snprintf(buf, cap, "/tmp/wubuos_agent_session_test_%ld_%s",
             (long)getpid(), tag);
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

static uint64_t file_size_bytes(const char *path)
{
    struct stat st;
    if (stat(path, &st) != 0 || st.st_size < 0) return 0u;
    return (uint64_t)st.st_size;
}

static int session_init_recover(WuBuOSAgent *a, const WuBuOSAgentCfg *cfg,
                                WuBuOSAgentRecoveryReport *rep)
{
    memset(rep, 0, sizeof(*rep));
    int irc = wubu_os_agent_init(a, cfg);
    if (irc != WUBU_OS_OK) return irc;
    return wubu_os_agent_recover(a, rep);
}

static void session_journal_path(const WuBuOSAgentCfg *cfg, char *out,
                                 size_t cap)
{
    snprintf(out, cap, "%s/%s.journal", cfg->workspace_root,
             cfg->continuation_name);
}

static void session_continuation_path(const WuBuOSAgentCfg *cfg, char *out,
                                      size_t cap)
{
    snprintf(out, cap, "%s/%s", cfg->workspace_root,
             cfg->continuation_name);
}

/* ------------------------------------------------------------------------- */
/* Two turns across two independent sessions                                 */
/* ------------------------------------------------------------------------- */

static bool test_two_sessions(void)
{
    printf("[Test 1] persistent episode across separate init + recover sessions\n");
    char ws[512];
    make_workspace(ws, sizeof(ws), "two");
    WuBuOSAgentCfg cfg;
    agent_cfg(&cfg, ws, 4u);

    WuBuOSAgent a;
    WuBuOSAgentRecoveryReport rep_a;
    int irc_a = session_init_recover(&a, &cfg, &rep_a);
    CHECK(irc_a == WUBU_OS_OK, "session A init+recover rc=%d", irc_a);
    if (irc_a != WUBU_OS_OK) { (void)rm_rf(ws); return false; }
    CHECK(a.turn == 0u, "fresh session starts at turn 0 (%u)", a.turn);

    CHECK(wubu_os_agent_continuation_append(&a, "2+3", 3u) == WUBU_OS_OK,
          "session A continuation append");
    WuBuOSAgentTurnResult tr1;
    memset(&tr1, 0, sizeof(tr1));
    int t1 = wubu_os_agent_turn(&a, "2+3", &tr1);
    CHECK(t1 == WUBU_OS_OK && tr1.tool_valid && tr1.value == 5u,
          "session A turn 1 evaluator (rc=%d value=%llu)", t1,
          (unsigned long long)tr1.value);

    WuBuOSAgentStats st1;
    wubu_os_agent_stats(&a, &st1);
    CHECK(st1.turns == 1u && st1.tool_accepted == 1u && st1.tool_rejected == 0u,
          "session A stats turns/accepted/rejected (%llu/%llu/%llu)",
          (unsigned long long)st1.turns,
          (unsigned long long)st1.tool_accepted,
          (unsigned long long)st1.tool_rejected);
    uint8_t d1[WUBU_OS_AGENT_SHA256_BYTES];
    CHECK(wubu_os_agent_state_digest(&a, d1) == WUBU_OS_OK,
          "session A state digest");
    char cont_a[64];
    size_t len_a = 0u;
    CHECK(wubu_os_agent_continuation_read(&a, cont_a, sizeof(cont_a),
                                          &len_a) == WUBU_OS_OK &&
          len_a == 3u && memcmp(cont_a, "2+3", 3u) == 0,
          "session A continuation bytes '%s' (%zu)", cont_a, len_a);
    wubu_os_agent_destroy(&a);

    WuBuOSAgent b;
    WuBuOSAgentRecoveryReport rep_b;
    int irc_b = session_init_recover(&b, &cfg, &rep_b);
    CHECK(irc_b == WUBU_OS_OK, "session B init+recover rc=%d", irc_b);
    if (irc_b != WUBU_OS_OK) { (void)rm_rf(ws); return false; }
    CHECK(rep_b.committed_replayed >= 2u,
          "session B replayed committed journal records (%llu)",
          (unsigned long long)rep_b.committed_replayed);
    CHECK(b.turn == 1u && b.accepted == 1u && b.rejected == 0u &&
          b.last_value == 5u,
          "session B restored turn/accepted/rejected/last_value (%u/%u/%u/%llu)",
          b.turn, b.accepted, b.rejected, (unsigned long long)b.last_value);

    WuBuOSAgentStats st_b;
    wubu_os_agent_stats(&b, &st_b);
    CHECK(st_b.turns == 1u && st_b.tool_accepted == 1u,
          "session B stats restored from journal (%llu/%llu)",
          (unsigned long long)st_b.turns,
          (unsigned long long)st_b.tool_accepted);

    char cont_b[64];
    size_t len_b = 0u;
    CHECK(wubu_os_agent_continuation_read(&b, cont_b, sizeof(cont_b),
                                          &len_b) == WUBU_OS_OK &&
          len_b == len_a && memcmp(cont_b, cont_a, len_a) == 0,
          "session B continuation bytes preserved");

    uint8_t d1_b[WUBU_OS_AGENT_SHA256_BYTES];
    CHECK(wubu_os_agent_state_digest(&b, d1_b) == WUBU_OS_OK &&
          memcmp(d1, d1_b, sizeof(d1)) == 0,
          "session B state digest equals session A");

    CHECK(wubu_os_agent_continuation_append(&b, "2+3*4", 5u) == WUBU_OS_OK,
          "session B continuation append");
    WuBuOSAgentTurnResult tr2;
    memset(&tr2, 0, sizeof(tr2));
    int t2 = wubu_os_agent_turn(&b, "2+3*4", &tr2);
    CHECK(t2 == WUBU_OS_OK && tr2.tool_valid && tr2.value == 14u &&
          tr2.turn == 2u,
          "session B turn 2 evaluator (rc=%d turn=%u value=%llu)",
          t2, tr2.turn, (unsigned long long)tr2.value);

    WuBuOSAgentStats st2;
    wubu_os_agent_stats(&b, &st2);
    CHECK(st2.turns == 2u && st2.tool_accepted == 2u,
          "session B turns 1 -> 2 (%llu)", (unsigned long long)st2.turns);

    uint8_t d2[WUBU_OS_AGENT_SHA256_BYTES];
    CHECK(wubu_os_agent_state_digest(&b, d2) == WUBU_OS_OK &&
          memcmp(d1, d2, sizeof(d1)) != 0,
          "session B state digest changed after turn 2");

    char cont_b2[64];
    size_t len_b2 = 0u;
    CHECK(wubu_os_agent_continuation_read(&b, cont_b2, sizeof(cont_b2),
                                          &len_b2) == WUBU_OS_OK &&
          len_b2 == 8u && memcmp(cont_b2, "2+32+3*4", 8u) == 0,
          "session B continuation grew to 8 bytes (%zu)", len_b2);
    wubu_os_agent_destroy(&b);

    WuBuOSAgent c;
    WuBuOSAgentRecoveryReport rep_c;
    int irc_c = session_init_recover(&c, &cfg, &rep_c);
    CHECK(irc_c == WUBU_OS_OK, "session C init+recover rc=%d", irc_c);
    if (irc_c == WUBU_OS_OK) {
        CHECK(c.turn == 2u && c.accepted == 2u,
              "session C restored turn 2 (%u/%u)", c.turn, c.accepted);
        uint8_t d2_c[WUBU_OS_AGENT_SHA256_BYTES];
        CHECK(wubu_os_agent_state_digest(&c, d2_c) == WUBU_OS_OK &&
              memcmp(d2, d2_c, sizeof(d2)) == 0,
              "session C state digest is deterministic after recovery");
        char cont_c[64];
        size_t len_c = 0u;
        CHECK(wubu_os_agent_continuation_read(&c, cont_c, sizeof(cont_c),
                                              &len_c) == WUBU_OS_OK &&
              len_c == len_b2 && memcmp(cont_c, cont_b2, len_c) == 0,
              "session C continuation bytes deterministic");
        wubu_os_agent_destroy(&c);
    }
    (void)rm_rf(ws);
    return g_fail == 0;
}

/* ------------------------------------------------------------------------- */
/* Bounded turn budget fails closed across invocations                       */
/* ------------------------------------------------------------------------- */

static bool test_max_turns_fail_closed(void)
{
    printf("[Test 2] max_turns fails closed across invocations\n");
    int fail_before = g_fail;
    char ws[512];
    make_workspace(ws, sizeof(ws), "max");
    WuBuOSAgentCfg cfg;
    agent_cfg(&cfg, ws, 2u);

    WuBuOSAgent a;
    WuBuOSAgentRecoveryReport rep_a;
    int irc = session_init_recover(&a, &cfg, &rep_a);
    CHECK(irc == WUBU_OS_OK, "budget session A init rc=%d", irc);
    if (irc != WUBU_OS_OK) { (void)rm_rf(ws); return false; }

    WuBuOSAgentTurnResult tr;
    CHECK(wubu_os_agent_turn(&a, "1+1", &tr) == WUBU_OS_OK,
          "budget turn 1 accepted");
    CHECK(wubu_os_agent_turn(&a, "2+2", &tr) == WUBU_OS_OK,
          "budget turn 2 accepted");
    memset(&tr, 0, sizeof(tr));
    int over = wubu_os_agent_turn(&a, "3+3", &tr);
    CHECK(over == WUBU_OS_EBOUND && a.turn == 2u,
          "in-process turn 3 fails closed (rc=%d turn=%u)", over, a.turn);
    wubu_os_agent_destroy(&a);

    WuBuOSAgent b;
    WuBuOSAgentRecoveryReport rep_b;
    int irc_b = session_init_recover(&b, &cfg, &rep_b);
    CHECK(irc_b == WUBU_OS_OK, "budget session B init rc=%d", irc_b);
    if (irc_b == WUBU_OS_OK) {
        CHECK(b.turn == 2u, "budget restored turn 2 (%u)", b.turn);
        uint8_t before[WUBU_OS_AGENT_SHA256_BYTES];
        (void)wubu_os_agent_state_digest(&b, before);
        char jpath[700];
        session_journal_path(&cfg, jpath, sizeof(jpath));
        uint64_t jsize = file_size_bytes(jpath);
        memset(&tr, 0, sizeof(tr));
        int over2 = wubu_os_agent_turn(&b, "4+4", &tr);
        CHECK(over2 == WUBU_OS_EBOUND && b.turn == 2u,
              "separate-process turn 3 fails closed (rc=%d turn=%u)",
              over2, b.turn);
        uint8_t after[WUBU_OS_AGENT_SHA256_BYTES];
        (void)wubu_os_agent_state_digest(&b, after);
        CHECK(memcmp(before, after, sizeof(before)) == 0,
              "budget rejection does not mutate the state digest");
        CHECK(file_size_bytes(jpath) == jsize,
              "budget rejection writes no journal records");
        wubu_os_agent_destroy(&b);
    }
    (void)rm_rf(ws);
    return g_fail == fail_before;
}

/* ------------------------------------------------------------------------- */
/* Tampered committed journal record is rejected fail-closed                 */
/* ------------------------------------------------------------------------- */

static bool test_tampered_journal(void)
{
    printf("[Test 3] tampered committed journal record rejected\n");
    int fail_before = g_fail;
    char ws[512];
    make_workspace(ws, sizeof(ws), "tamper");
    WuBuOSAgentCfg cfg;
    agent_cfg(&cfg, ws, 4u);

    WuBuOSAgent a;
    WuBuOSAgentRecoveryReport rep_a;
    int irc = session_init_recover(&a, &cfg, &rep_a);
    CHECK(irc == WUBU_OS_OK, "tamper session A init rc=%d", irc);
    if (irc != WUBU_OS_OK) { (void)rm_rf(ws); return false; }
    (void)wubu_os_agent_continuation_append(&a, "2+3", 3u);
    WuBuOSAgentTurnResult tr;
    memset(&tr, 0, sizeof(tr));
    (void)wubu_os_agent_turn(&a, "2+3", &tr);
    wubu_os_agent_destroy(&a);

    char cpath[700];
    char jpath[700];
    session_continuation_path(&cfg, cpath, sizeof(cpath));
    session_journal_path(&cfg, jpath, sizeof(jpath));
    uint8_t cont_before[WUBU_OS_AGENT_SHA256_BYTES];
    CHECK(wubu_os_agent_sha256_file(cpath, cont_before) == WUBU_OS_OK,
          "continuation digest before tamper");

    int fd = open(jpath, O_RDWR);
    CHECK(fd >= 0, "open journal for tamper");
    if (fd >= 0) {
        uint8_t b = 0u;
        off_t off = 18 + 2;
        CHECK(pread(fd, &b, 1u, off) == 1, "read journal payload byte");
        b ^= 0x5Au;
        CHECK(pwrite(fd, &b, 1u, off) == 1, "flip journal payload byte");
        (void)close(fd);
    }

    WuBuOSAgent b;
    WuBuOSAgentRecoveryReport rep_b;
    memset(&rep_b, 0, sizeof(rep_b));
    int irc_b = wubu_os_agent_init(&b, &cfg);
    CHECK(irc_b == WUBU_OS_OK, "tamper session B init rc=%d", irc_b);
    int rrc = (irc_b == WUBU_OS_OK) ? wubu_os_agent_recover(&b, &rep_b)
                                    : WUBU_OS_EIO;
    CHECK(rrc == WUBU_OS_ECRC, "tampered journal recovery rc=%d", rrc);
    CHECK(rep_b.corruption_detected, "tampered journal sets corruption_detected");
    CHECK(!rep_b.applied, "tampered journal is not applied");
    if (irc_b == WUBU_OS_OK) wubu_os_agent_destroy(&b);

    uint8_t cont_after[WUBU_OS_AGENT_SHA256_BYTES];
    CHECK(wubu_os_agent_sha256_file(cpath, cont_after) == WUBU_OS_OK &&
          memcmp(cont_before, cont_after, sizeof(cont_before)) == 0,
          "tampered journal did not silently rewrite the continuation");
    (void)rm_rf(ws);
    return g_fail == fail_before;
}

/* ------------------------------------------------------------------------- */
/* Torn tail rolls back exactly                                              */
/* ------------------------------------------------------------------------- */

static bool test_torn_tail_rollback(void)
{
    printf("[Test 4] torn tail rolls back exactly\n");
    int fail_before = g_fail;
    char ws[512];
    make_workspace(ws, sizeof(ws), "torn");
    WuBuOSAgentCfg cfg;
    agent_cfg(&cfg, ws, 4u);

    WuBuOSAgent a;
    WuBuOSAgentRecoveryReport rep_a;
    int irc = session_init_recover(&a, &cfg, &rep_a);
    CHECK(irc == WUBU_OS_OK, "torn session A init rc=%d", irc);
    if (irc != WUBU_OS_OK) { (void)rm_rf(ws); return false; }
    (void)wubu_os_agent_continuation_append(&a, "2+3", 3u);
    WuBuOSAgentTurnResult tr;
    memset(&tr, 0, sizeof(tr));
    (void)wubu_os_agent_turn(&a, "2+3", &tr);
    uint8_t d_a[WUBU_OS_AGENT_SHA256_BYTES];
    (void)wubu_os_agent_state_digest(&a, d_a);
    wubu_os_agent_destroy(&a);

    char jpath[700];
    session_journal_path(&cfg, jpath, sizeof(jpath));
    uint64_t committed_size = file_size_bytes(jpath);
    CHECK(committed_size > 0u, "committed journal is non-empty");

    const char torn_bytes[7] = { 'T', 'O', 'R', 'N', 'T', 'A', 'L' };
    int fd = open(jpath, O_WRONLY | O_APPEND);
    CHECK(fd >= 0, "open journal for torn tail");
    if (fd >= 0) {
        CHECK(write(fd, torn_bytes, sizeof(torn_bytes)) ==
                  (ssize_t)sizeof(torn_bytes),
              "append torn tail bytes");
        (void)close(fd);
    }

    WuBuOSAgent b;
    WuBuOSAgentRecoveryReport rep_b;
    int irc_b = session_init_recover(&b, &cfg, &rep_b);
    CHECK(irc_b == WUBU_OS_OK, "torn session B init+recover rc=%d", irc_b);
    if (irc_b == WUBU_OS_OK) {
        CHECK(rep_b.torn_tail, "torn tail detected");
        CHECK(rep_b.rolled_back == 1u,
              "torn tail rolled back once (%llu)",
              (unsigned long long)rep_b.rolled_back);
        CHECK(rep_b.truncated_bytes == sizeof(torn_bytes),
              "torn tail truncated exactly %zu bytes (%llu)",
              sizeof(torn_bytes),
              (unsigned long long)rep_b.truncated_bytes);
        CHECK(!rep_b.corruption_detected, "torn tail is not corruption");
        CHECK(file_size_bytes(jpath) == committed_size,
              "journal restored to committed prefix size (%llu vs %llu)",
              (unsigned long long)file_size_bytes(jpath),
              (unsigned long long)committed_size);
        uint8_t d_b[WUBU_OS_AGENT_SHA256_BYTES];
        (void)wubu_os_agent_state_digest(&b, d_b);
        CHECK(memcmp(d_a, d_b, sizeof(d_a)) == 0,
              "rolled-back state equals the committed prefix state");
        CHECK(b.turn == 1u, "rolled-back session resumes at turn 1");

        WuBuOSAgentTurnResult tr2;
        memset(&tr2, 0, sizeof(tr2));
        int t2 = wubu_os_agent_turn(&b, "1+1", &tr2);
        CHECK(t2 == WUBU_OS_OK && tr2.turn == 2u,
              "resumed session continues to turn 2 (rc=%d turn=%u)",
              t2, tr2.turn);
        wubu_os_agent_destroy(&b);
    }
    (void)rm_rf(ws);
    return g_fail == fail_before;
}

/* ------------------------------------------------------------------------- */
/* Zero-record recovery fixture still yields turn 1                          */
/* ------------------------------------------------------------------------- */

static bool test_zero_record_recovery(void)
{
    printf("[Test 5] zero-record recovery fixture yields turn 1\n");
    int fail_before = g_fail;
    char ws[512];
    make_workspace(ws, sizeof(ws), "zero");
    WuBuOSAgentCfg cfg;
    agent_cfg(&cfg, ws, 4u);

    WuBuOSAgent a;
    WuBuOSAgentRecoveryReport rep_a;
    CHECK(session_init_recover(&a, &cfg, &rep_a) == WUBU_OS_OK,
          "zero-record session A init");
    CHECK(rep_a.committed_replayed == 0u,
          "empty journal replays zero records (%llu)",
          (unsigned long long)rep_a.committed_replayed);
    wubu_os_agent_destroy(&a);

    WuBuOSAgent b;
    WuBuOSAgentRecoveryReport rep_b;
    int irc_b = session_init_recover(&b, &cfg, &rep_b);
    CHECK(irc_b == WUBU_OS_OK, "zero-record session B init+recover rc=%d", irc_b);
    if (irc_b == WUBU_OS_OK) {
        CHECK(rep_b.committed_replayed == 0u && b.turn == 0u,
              "zero-record fixture starts at turn 0 (%u)", b.turn);
        WuBuOSAgentTurnResult tr;
        memset(&tr, 0, sizeof(tr));
        int t1 = wubu_os_agent_turn(&b, "2+3", &tr);
        CHECK(t1 == WUBU_OS_OK && tr.turn == 1u && tr.value == 5u,
              "zero-record fixture still yields turn 1 (rc=%d turn=%u)",
              t1, tr.turn);
        wubu_os_agent_destroy(&b);
    }
    (void)rm_rf(ws);
    return g_fail == fail_before;
}

int main(void)
{
    int failures_before = g_fail;
    (void)test_two_sessions();
    (void)test_max_turns_fail_closed();
    (void)test_tampered_journal();
    (void)test_torn_tail_rollback();
    (void)test_zero_record_recovery();

    bool ok = (g_fail == failures_before);
    printf("WUBU_OS_AGENT_SESSION_GATE_JSON "
           "{\"schema\":\"wubu.os_agent_session_gate/1\",\"passed\":%s,"
           "\"checks\":%d,\"passed_checks\":%d,\"failed_checks\":%d}\n",
           ok ? "true" : "false", g_checks, g_pass, g_fail);
    if (ok) {
        printf("agent session tests PASS (%d checks)\n", g_checks);
        return 0;
    }
    fprintf(stderr, "agent session tests FAIL (%d/%d checks failed)\n",
            g_fail, g_checks);
    return 1;
}
