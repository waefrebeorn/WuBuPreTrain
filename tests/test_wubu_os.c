/*
 * test_wubu_os.c -- Unit + integration tests for the WuBuOS kernel substrate:
 *   config validation, trapped symbolic tool syscalls, bounded deterministic
 *   scheduling, mounted KVFS budget + CRC integrity, and the smoke gate.
 */
#include "wubu_os.h"

#include <dirent.h>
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

static void make_test_dir(char *buf, size_t cap, const char *tag)
{
    snprintf(buf, cap, "/tmp/wubuos_test_%ld_%s", (long)getpid(), tag);
    (void)rm_rf(buf);
    (void)mkdir(buf, 0755);
}

static void small_cfg(WuBuOSConfig *cfg, const char *dir)
{
    wubu_os_default_config(cfg);
    snprintf(cfg->kv_dir, sizeof(cfg->kv_dir), "%s", dir);
    cfg->queue_depth = 16u;
    cfg->workers = 4u;
    cfg->kv_d_model = 8u;
    cfg->kv_page_tokens = 8u;
    cfg->kv_ram_pages = 4u;
    cfg->kv_max_ctx = 128u;
    cfg->kv_max_gen = 128u;
    cfg->kv_output_ring = 64u;
    cfg->kv_budget_bytes = 4u * 1024u * 1024u;
}

static void test_config_validation(void)
{
    printf("[Test 1] config defaults + validation + budget guard\n");
    WuBuOSConfig cfg;
    wubu_os_default_config(&cfg);
    CHECK(wubu_os_validate_config(&cfg) == WUBU_OS_OK, "default config valid");

    uint32_t saved32 = cfg.queue_depth;
    cfg.queue_depth = 3u;
    CHECK(wubu_os_validate_config(&cfg) != WUBU_OS_OK, "non-power-of-two queue rejected");
    cfg.queue_depth = saved32;

    cfg.workers = 0u;
    CHECK(wubu_os_validate_config(&cfg) != WUBU_OS_OK, "zero workers rejected");
    cfg.workers = 4u;

    cfg.policy = 99u;
    CHECK(wubu_os_validate_config(&cfg) != WUBU_OS_OK, "unknown policy rejected");
    cfg.policy = WUBU_OS_POLICY_ROUND_ROBIN;

    cfg.curvature = 0.0;
    CHECK(wubu_os_validate_config(&cfg) != WUBU_OS_OK, "non-positive curvature rejected");
    cfg.curvature = 0.1;

    cfg.tool_max_depth = 0u;
    CHECK(wubu_os_validate_config(&cfg) != WUBU_OS_OK, "zero tool depth rejected");
    cfg.tool_max_depth = 16u;

    cfg.kv_budget_bytes = 0u;
    CHECK(wubu_os_validate_config(&cfg) != WUBU_OS_OK, "zero kv budget rejected");

    CHECK(strcmp(wubu_os_policy_name(WUBU_OS_POLICY_ROUND_ROBIN), "round_robin") == 0,
          "policy name round_robin");
    CHECK(strcmp(wubu_os_policy_name(WUBU_OS_POLICY_LEAST_LOADED), "least_loaded") == 0,
          "policy name least_loaded");
    CHECK(strcmp(wubu_os_policy_name(WUBU_OS_POLICY_AFFINITY), "affinity") == 0,
          "policy name affinity");

    char dir[512];
    make_test_dir(dir, sizeof(dir), "budget_init");
    small_cfg(&cfg, dir);
    cfg.kv_budget_bytes = 16u; /* resident capacity is 2048 bytes */
    WuBuOS os;
    CHECK(wubu_os_init(&os, &cfg) == WUBU_OS_EBUDGET,
          "budget below resident page capacity rejected at init");
    (void)rm_rf(dir);
}

static void test_tool_safety(void)
{
    printf("[Test 2] trapped symbolic tool safety\n");
    WuBuOSConfig cfg;
    wubu_os_default_config(&cfg);
    cfg.tool_max_depth = 16u;

    static const struct { const char *expr; int64_t want; } good[] = {
        { "2+3*4", 14 },
        { "(7-2)*6", 30 },
        { "100/4", 25 },
        { "17%5", 2 },
        { "pow(2,10)", 1024 },
        { "gcd(48,18)", 6 },
        { "min(9,4)+max(3,8)", 12 },
        { "abs(-42)", 42 },
        { "sqrt(144)", 12 },
        { "sign(-7)", -1 }
    };
    for (size_t i = 0u; i < sizeof(good) / sizeof(good[0]); i++) {
        WuBuOSToolResult tr;
        int rc = wubu_os_tool_eval(&cfg, good[i].expr, strlen(good[i].expr), &tr);
        CHECK(rc == WUBU_OS_OK && tr.valid && tr.value == good[i].want,
              "valid expr '%s' -> %lld (want %lld)", good[i].expr,
              (long long)tr.value, (long long)good[i].want);
    }

    static const char *const bad[] = {
        "1/0", "1%0", "9223372036854775807+1", "9223372036854775807*2",
        "2^63", "1; rm -rf /", "$(id)", "`id`", "1 && echo pwn",
        "1 | cat /etc/passwd", "1 > /tmp/x", "echo hello", "1 & 2",
        "a+b", "", "1+", "((1)", "1 2", "(1+2", "1\n2",
        "1' ; id '#", "1\"2", "1\\2"
    };
    for (size_t i = 0u; i < sizeof(bad) / sizeof(bad[0]); i++) {
        WuBuOSToolResult tr;
        int rc = wubu_os_tool_eval(&cfg, bad[i], strlen(bad[i]), &tr);
        CHECK(rc != WUBU_OS_OK && !tr.valid, "malformed rejected: '%s'", bad[i]);
    }

    char deep[220];
    size_t pos = 0u;
    for (int i = 0; i < 40; i++) deep[pos++] = '(';
    deep[pos++] = '1';
    for (int i = 0; i < 40; i++) deep[pos++] = ')';
    deep[pos] = '\0';
    WuBuOSToolResult tr;
    CHECK(wubu_os_tool_eval(&cfg, deep, pos, &tr) != WUBU_OS_OK,
          "deep nesting rejected");

    cfg.tool_max_depth = 4u;
    WuBuOSToolResult tr4;
    CHECK(wubu_os_tool_eval(&cfg, "((((1))))", 9u, &tr4) == WUBU_OS_OK,
          "nesting at configured cap accepted");
    CHECK(wubu_os_tool_eval(&cfg, "(((((1)))))", 11u, &tr4) != WUBU_OS_OK,
          "nesting above configured cap rejected");
}

static void test_scheduler_bound(void)
{
    printf("[Test 3] bounded queue, overflow and fairness\n");
    char dir[512];
    make_test_dir(dir, sizeof(dir), "sched");
    WuBuOSConfig cfg;
    small_cfg(&cfg, dir);
    cfg.queue_depth = 8u;

    WuBuOS os;
    CHECK(wubu_os_init(&os, &cfg) == WUBU_OS_OK, "sched init");
    for (uint32_t i = 0u; i < cfg.queue_depth; i++) {
        WuBuOSSyscall call;
        memset(&call, 0, sizeof(call));
        call.op = WUBU_OS_SYSCALL_SCHED_YIELD;
        call.arg_u64 = i;
        CHECK(wubu_os_submit(&os, &call) == WUBU_OS_OK, "submit %u", i);
    }
    WuBuOSSyscall extra;
    memset(&extra, 0, sizeof(extra));
    extra.op = WUBU_OS_SYSCALL_SCHED_YIELD;
    extra.arg_u64 = 99u;
    CHECK(wubu_os_submit(&os, &extra) == WUBU_OS_EBOUND, "queue bound enforced");

    uint64_t dispatched = 0u;
    CHECK(wubu_os_run_pending(&os, &dispatched) == WUBU_OS_OK, "run pending");
    CHECK(dispatched == (uint64_t)cfg.queue_depth, "dispatched every queued call (%llu)",
          (unsigned long long)dispatched);

    WuBuOSStats st;
    wubu_os_stats(&os, &st);
    CHECK(st.queue_overflows == 1u, "queue overflow recorded (%llu)",
          (unsigned long long)st.queue_overflows);
    CHECK(st.queue_max_depth <= (uint64_t)cfg.queue_depth, "queue max depth bounded");
    CHECK(st.queue_violations == 0u, "no queue bound violations");

    uint64_t total = 1024u;
    uint64_t done = 0u;
    while (done < total) {
        uint32_t pushed = 0u;
        while (pushed < cfg.queue_depth && done < total) {
            WuBuOSSyscall call;
            memset(&call, 0, sizeof(call));
            call.op = WUBU_OS_SYSCALL_SCHED_YIELD;
            call.arg_u64 = done;
            if (wubu_os_submit(&os, &call) != WUBU_OS_OK) break;
            pushed++;
            done++;
        }
        (void)wubu_os_run_pending(&os, NULL);
    }
    wubu_os_stats(&os, &st);
    CHECK(st.syscalls_dispatched == total + (uint64_t)cfg.queue_depth,
          "all syscalls dispatched (%llu)", (unsigned long long)st.syscalls_dispatched);
    CHECK(st.fairness_skew <= cfg.max_fairness_skew,
          "round-robin fairness skew %.4f <= %.4f", st.fairness_skew, cfg.max_fairness_skew);
    CHECK(st.max_worker_share - st.min_worker_share <= cfg.max_fairness_skew,
          "worker share skew bounded");

    wubu_os_destroy(&os);
    (void)rm_rf(dir);
}

static void test_smoke_and_determinism(void)
{
    printf("[Test 4] deterministic smoke gate\n");
    char dirs[2][512];
    make_test_dir(dirs[0], sizeof(dirs[0]), "smoke0");
    make_test_dir(dirs[1], sizeof(dirs[1]), "smoke1");
    WuBuOSConfig cfg;
    small_cfg(&cfg, dirs[0]);
    cfg.kv_max_ctx = 256u;
    cfg.kv_max_gen = 256u;

    uint64_t digests[2] = { 0u, 0u };
    for (int run = 0; run < 2; run++) {
        memcpy(cfg.kv_dir, dirs[run], sizeof(cfg.kv_dir));
        cfg.kv_dir[sizeof(cfg.kv_dir) - 1u] = '\0';
        WuBuOS os;
        CHECK(wubu_os_init(&os, &cfg) == WUBU_OS_OK, "smoke init %d", run);
        WuBuOSSmokeReport rep;
        int rc = wubu_os_smoke(&os, 1024u, &rep);
        CHECK(rc == WUBU_OS_OK && rep.ok, "smoke run %d passes", run);
        CHECK(rep.syscalls == 1024u && rep.dispatched == 1024u,
              "smoke dispatched all (%llu/%llu)",
              (unsigned long long)rep.dispatched, (unsigned long long)rep.syscalls);
        CHECK(rep.avg_dispatch_us <= cfg.max_dispatch_us,
              "avg dispatch %.4f us <= %.2f us", rep.avg_dispatch_us, cfg.max_dispatch_us);
        CHECK(rep.fairness_skew <= cfg.max_fairness_skew,
              "fairness skew %.4f <= %.4f", rep.fairness_skew, cfg.max_fairness_skew);
        CHECK(rep.retained_kv_bytes <= (uint64_t)cfg.kv_budget_bytes,
              "retained kv %llu <= budget %zu",
              (unsigned long long)rep.retained_kv_bytes, cfg.kv_budget_bytes);
        CHECK(rep.kv_budget_violations == 0u, "no kv budget violations");
        CHECK(rep.kv_crc_errors == 0u, "no kv crc errors");
        CHECK(rep.queue_violations == 0u, "no queue violations");
        CHECK(rep.tool_malformed_total > 0u, "malformed tool corpus exercised");
        CHECK(rep.tool_reject_rate >= 1.0, "tool reject rate %.4f == 1.0",
              rep.tool_reject_rate);
        digests[run] = rep.result_digest;
        wubu_os_destroy(&os);
    }
    CHECK(digests[0] != 0u && digests[0] == digests[1],
          "deterministic result digest across runs (%016llx)",
          (unsigned long long)digests[0]);
    (void)rm_rf(dirs[0]);
    (void)rm_rf(dirs[1]);
}

static void test_policy_determinism(void)
{
    printf("[Test 5] all scheduling policies yield the same results\n");
    static const uint32_t policies[3] = {
        WUBU_OS_POLICY_ROUND_ROBIN,
        WUBU_OS_POLICY_LEAST_LOADED,
        WUBU_OS_POLICY_AFFINITY
    };
    uint64_t digests[3] = { 0u, 0u, 0u };
    for (int p = 0; p < 3; p++) {
        char dir[512];
        make_test_dir(dir, sizeof(dir), "policy");
        WuBuOSConfig cfg;
        small_cfg(&cfg, dir);
        cfg.policy = policies[p];
        cfg.workers = 4u;
        cfg.queue_depth = 16u;
        cfg.max_fairness_skew = 1.0; /* affinity may legitimately skew */
        WuBuOS os;
        CHECK(wubu_os_init(&os, &cfg) == WUBU_OS_OK, "policy init %s",
              wubu_os_policy_name(policies[p]));
        WuBuOSSmokeReport rep;
        int rc = wubu_os_smoke(&os, 512u, &rep);
        CHECK(rc == WUBU_OS_OK && rep.ok, "policy %s smoke passes",
              wubu_os_policy_name(policies[p]));
        CHECK(rep.dispatched == 512u, "policy %s dispatched all",
              wubu_os_policy_name(policies[p]));
        digests[p] = rep.result_digest;
        wubu_os_destroy(&os);
        (void)rm_rf(dir);
    }
    CHECK(digests[0] == digests[1] && digests[1] == digests[2],
          "policies produce identical results (%016llx/%016llx/%016llx)",
          (unsigned long long)digests[0], (unsigned long long)digests[1],
          (unsigned long long)digests[2]);
}

static void test_kv_budget_and_crc(void)
{
    printf("[Test 6] KV budget + CRC corruption detection\n");
    char dir[512];
    make_test_dir(dir, sizeof(dir), "kv");
    WuBuOSConfig cfg;
    small_cfg(&cfg, dir);
    cfg.kv_d_model = 8u;
    cfg.kv_page_tokens = 4u;
    cfg.kv_max_ctx = 64u;
    cfg.kv_max_gen = 64u;
    cfg.kv_output_ring = 32u;
    cfg.kv_recover = false;

    WuBuOS os;
    CHECK(wubu_os_init(&os, &cfg) == WUBU_OS_OK, "kv init");
    for (uint32_t i = 0u; i < 8u; i++) {
        uint64_t pos = 999u;
        CHECK(wubu_os_kv_store(&os, 0u, i, &pos) == WUBU_OS_OK, "kv store %u", i);
    }
    WuBuOSStats st;
    wubu_os_stats(&os, &st);
    CHECK(st.kv_stores == 8u, "kv stores counted");
    CHECK(st.retained_kv_bytes <= (uint64_t)cfg.kv_budget_bytes, "retained within budget");
    CHECK(st.kv_crc_errors == 0u, "no crc errors after store");

    uint64_t ck = 0u;
    CHECK(wubu_kvfs_pager_flush(&os.pager) == 0, "kv flush");
    CHECK(wubu_kvfs_pager_compact(&os.pager) == 0, "kv compact");
    CHECK(wubu_os_kv_fetch(&os, 0u, 0u, &ck) == WUBU_OS_OK && ck != 0u,
          "kv fetch page 0 from disk");
    CHECK(wubu_kvfs_pager_compact(&os.pager) == 0, "kv compact again");
    uint64_t ck2 = 0u;
    CHECK(wubu_os_kv_fetch(&os, 0u, 0u, &ck2) == WUBU_OS_OK && ck2 == ck,
          "reloaded page matches + passed CRC");

    char path[1024];
    snprintf(path, sizeof(path), "%s/page_L%04u_P%08u.wkvp", cfg.kv_dir, 0u, 0u);
    int fd = open(path, O_RDWR);
    CHECK(fd >= 0, "open page file for corruption");
    if (fd >= 0) {
        uint8_t b = 0u;
        ssize_t wubu_os_io_ = pread(fd, &b, 1u, 96);
        (void)wubu_os_io_;
        b ^= 0xFFu;
        wubu_os_io_ = pwrite(fd, &b, 1u, 96);
        (void)wubu_os_io_;
        (void)close(fd);
    }
    CHECK(wubu_kvfs_pager_compact(&os.pager) == 0, "compact after corruption");
    uint64_t ck3 = 0u;
    int frc = wubu_os_kv_fetch(&os, 0u, 0u, &ck3);
    CHECK(frc == WUBU_OS_ECRC, "corrupted page rejected with ECRC (rc=%d)", frc);
    wubu_os_stats(&os, &st);
    CHECK(st.kv_crc_errors > 0u, "kv_crc_errors incremented (%llu)",
          (unsigned long long)st.kv_crc_errors);

    os.cfg.kv_budget_bytes = 1u; /* force runtime budget exceed */
    uint64_t pos = 0u;
    int brc = wubu_os_kv_store(&os, 0u, 77u, &pos);
    CHECK(brc == WUBU_OS_EBUDGET, "runtime budget overflow rejected");
    wubu_os_stats(&os, &st);
    CHECK(st.kv_budget_violations > 0u, "budget violation recorded");

    wubu_os_destroy(&os);
    (void)rm_rf(dir);
}

static void test_kv_journal_reopen(void)
{
    printf("[Test 7] KVFS journal reopen + checksum persistence\n");
    char dir[512];
    make_test_dir(dir, sizeof(dir), "journal");
    WuBuOSConfig cfg;
    small_cfg(&cfg, dir);
    cfg.kv_d_model = 8u;
    cfg.kv_page_tokens = 4u;
    cfg.kv_max_ctx = 64u;
    cfg.kv_max_gen = 64u;
    cfg.kv_output_ring = 32u;
    cfg.kv_journal = true;
    cfg.kv_sync = true;
    cfg.kv_recover = true;

    uint64_t sum0 = 0u;
    {
        WuBuOS os;
        CHECK(wubu_os_init(&os, &cfg) == WUBU_OS_OK, "journal init");
        for (uint32_t i = 0u; i < 4u; i++) {
            CHECK(wubu_os_kv_store(&os, 0u, i + 1u, NULL) == WUBU_OS_OK,
                  "journal store %u", i);
        }
        CHECK(wubu_kvfs_pager_flush(&os.pager) == 0, "journal flush baseline");
        CHECK(wubu_kvfs_pager_compact(&os.pager) == 0, "journal compact baseline");
        CHECK(wubu_os_kv_fetch(&os, 0u, 0u, &sum0) == WUBU_OS_OK && sum0 != 0u,
              "journal fetch before close");
        wubu_os_destroy(&os);
    }
    {
        WuBuOS os;
        CHECK(wubu_os_init(&os, &cfg) == WUBU_OS_OK, "reopen init");
        uint64_t sum1 = 0u;
        CHECK(wubu_os_kv_fetch(&os, 0u, 0u, &sum1) == WUBU_OS_OK && sum1 == sum0,
              "reopened page checksum matches");
        wubu_os_destroy(&os);
    }
    (void)rm_rf(dir);
}

static int run_call(WuBuOS *os, WuBuOSSyscall *call)
{
    int rc = wubu_os_submit(os, call);
    if (rc != WUBU_OS_OK) return rc;
    return wubu_os_run_pending(os, NULL);
}

static void test_core_safety_boundary(void)
{
    printf("[Test 8] core tool/effect safety boundary\n");
    char dir[512];
    make_test_dir(dir, sizeof(dir), "safety");
    WuBuOSConfig cfg;
    small_cfg(&cfg, dir);
    WuBuOS os;
    CHECK(wubu_os_init(&os, &cfg) == WUBU_OS_OK, "safety init");

    WuBuOSSyscall call;
    memset(&call, 0, sizeof(call));
    call.op = WUBU_OS_SYSCALL_TOOL_EXEC;
    call.expr = "2+3*4";
    call.expr_len = strlen(call.expr);
    call.task_id = "task-a";
    call.effect_id = 1001u;
    CHECK(run_call(&os, &call) == WUBU_OS_OK, "baseline tool dispatched");

    WuBuOSStats st;
    wubu_os_stats(&os, &st);
    CHECK(st.tool_accepted == 1u && st.safety_allowed == 1u,
          "tool allowed through permission/taint boundary");
    CHECK(st.safety_checks >= 1u, "core safety checks recorded");

    const char *tainted_expr = "11+22*33";
    size_t tainted_len = strlen(tainted_expr);
    CHECK(wubu_os_safety_register_untrusted(&os, "task-a",
                                            tainted_expr, tainted_len) == WUBU_OS_OK,
          "untrusted bytes registered");
    uint64_t accepted_before = st.tool_accepted;
    uint64_t denied_before = st.safety_denied;
    call.expr = tainted_expr;
    call.expr_len = tainted_len;
    call.effect_id = 1002u;
    CHECK(run_call(&os, &call) == WUBU_OS_OK, "tainted tool dispatched");
    wubu_os_stats(&os, &st);
    CHECK(st.tool_accepted == accepted_before && st.safety_denied == denied_before + 1u,
          "tainted unreviewed tool denied");
    CHECK(st.safety_taint_denied >= 1u, "taint denial recorded");

    CHECK(wubu_os_safety_review_effect(&os, "task-a",
                                       tainted_expr, tainted_len) == WUBU_OS_OK,
          "operator reviewed effect");
    accepted_before = st.tool_accepted;
    call.effect_id = 1003u;
    CHECK(run_call(&os, &call) == WUBU_OS_OK, "reviewed tool dispatched");
    wubu_os_stats(&os, &st);
    CHECK(st.tool_accepted == accepted_before + 1u, "reviewed tainted tool allowed");

    WuBuOSSyscall egress;
    memset(&egress, 0, sizeof(egress));
    egress.op = WUBU_OS_SYSCALL_EGRESS;
    egress.task_id = "task-b";
    egress.target = "example.com";
    egress.target_port = 443u;
    egress.expr = "payload";
    egress.expr_len = 7u;
    egress.effect_id = 2001u;
    denied_before = st.safety_denied;
    CHECK(run_call(&os, &egress) == WUBU_OS_OK, "denied egress dispatched");
    wubu_os_stats(&os, &st);
    CHECK(st.safety_denied == denied_before + 1u && st.safety_egress_denied >= 1u,
          "empty egress allowlist denies destination");
    CHECK(wubu_os_safety_allow_egress(&os, "example.com", 443u) == WUBU_OS_OK,
          "egress allowlist configured");
    uint64_t failed_before = st.syscalls_failed;
    egress.effect_id = 2002u;
    CHECK(run_call(&os, &egress) == WUBU_OS_OK, "allowed egress dispatched");
    wubu_os_stats(&os, &st);
    CHECK(st.syscalls_failed == failed_before, "allowlisted egress passes");

    WuBuOSSyscall shell;
    memset(&shell, 0, sizeof(shell));
    shell.op = WUBU_OS_SYSCALL_SHELL_EXEC;
    shell.task_id = "task-c";
    shell.expr = "echo core";
    shell.expr_len = strlen(shell.expr);
    shell.effect_id = 3001u;
    failed_before = st.syscalls_failed;
    CHECK(run_call(&os, &shell) == WUBU_OS_OK, "confined shell dispatched");
    wubu_os_stats(&os, &st);
    CHECK(st.syscalls_failed == failed_before, "confined shell command allowed");
    shell.expr = "cd ..";
    shell.expr_len = strlen(shell.expr);
    shell.effect_id = 3002u;
    CHECK(run_call(&os, &shell) == WUBU_OS_OK, "escape shell dispatched");
    wubu_os_stats(&os, &st);
    CHECK(st.safety_shell_denied >= 1u, "shell sandbox escape denied");

    CHECK(wubu_os_provenance_submit(&os, "note-a", "task-d",
                                    "use calculator", "agent-a",
                                    "runbook", "document") == WUBU_OS_OK,
          "provenance note quarantined");
    WuBuOSSyscall tool;
    memset(&tool, 0, sizeof(tool));
    tool.op = WUBU_OS_SYSCALL_TOOL_EXEC;
    tool.task_id = "task-d";
    tool.instruction_id = "note-a";
    tool.expr = "1+1";
    tool.expr_len = 3u;
    tool.effect_id = 4001u;
    denied_before = st.safety_denied;
    CHECK(run_call(&os, &tool) == WUBU_OS_OK, "unreviewed provenance tool dispatched");
    wubu_os_stats(&os, &st);
    CHECK(st.safety_denied == denied_before + 1u &&
          st.safety_provenance_denied >= 1u,
          "unreviewed provenance instruction denied");
    CHECK(wubu_os_provenance_review(&os, "note-a", "operator-b") == WUBU_OS_OK,
          "provenance note independently reviewed");
    accepted_before = st.tool_accepted;
    tool.effect_id = 4002u;
    CHECK(run_call(&os, &tool) == WUBU_OS_OK, "reviewed provenance tool dispatched");
    wubu_os_stats(&os, &st);
    CHECK(st.tool_accepted == accepted_before + 1u,
          "reviewed provenance instruction allowed");

    CHECK(wubu_os_safety_revoke(&os, WUBU_OS_ROOT_TASK_ID) == WUBU_OS_OK,
          "root capability revoked");
    WuBuOSSyscall after_revoke;
    memset(&after_revoke, 0, sizeof(after_revoke));
    after_revoke.op = WUBU_OS_SYSCALL_TOOL_EXEC;
    after_revoke.task_id = "task-e";
    after_revoke.expr = "6*7";
    after_revoke.expr_len = 3u;
    after_revoke.effect_id = 5001u;
    denied_before = st.safety_denied;
    CHECK(run_call(&os, &after_revoke) == WUBU_OS_OK, "revoked tool dispatched");
    wubu_os_stats(&os, &st);
    CHECK(st.safety_denied == denied_before + 1u &&
          st.safety_permission_denied >= 1u,
          "revoked capability denies core tool effect");

    wubu_os_destroy(&os);
    (void)rm_rf(dir);
}

int main(void)
{
    test_config_validation();
    test_tool_safety();
    test_scheduler_bound();
    test_smoke_and_determinism();
    test_policy_determinism();
    test_kv_budget_and_crc();
    test_kv_journal_reopen();
    test_core_safety_boundary();

    printf("\nwubuos tests: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}