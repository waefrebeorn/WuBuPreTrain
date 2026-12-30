/*
 * test_wubu_os_core_dump.c -- Contract suite for WuBuOS fail-closed core-dump
 * suppression (Phase 19 Lane 4).
 *
 * Covers:
 *   - config validation and default zero-limit policy
 *   - launch decisions: accepts only when a child would run with zero
 *     RLIMIT_CORE and the kernel is not piping core dumps to a handler;
 *     rejects every policy that would leave dumps enabled
 *   - child pre-exec hook: installs zero soft/hard limits, verifies the
 *     readback, and cannot be undone by an unprivileged child
 *   - a crashing child writes no core dump and no artifact appears
 *   - a dump artifact that appears after launch is rejected
 *   - pre-existing artifacts are not misclassified; unrelated files are ignored
 *   - deterministic, chained, bounded decision trace + NDJSON export
 *
 * Emits a WUBU_OS_CORE_DUMP_GATE_JSON report consumed by
 * scripts/wubu_os_core_dump_gate.py.
 */
#include "wubu_os_core_dump.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef __linux__
#include <sys/prctl.h>
#endif

static int g_checks = 0;
static int g_fail = 0;
static uint32_t g_contract_total = 0;
static uint32_t g_contract_passed = 0;

static void check(bool cond, const char *name)
{
    g_contract_total++;
    g_checks++;
    if (cond) {
        g_contract_passed++;
    } else {
        g_fail++;
        fprintf(stderr, "FAIL contract [%s]\n", name);
    }
}

static uint32_t parse_u32(const char *s, uint32_t fallback)
{
    char *end = NULL;
    unsigned long v = strtoul(s, &end, 10);
    if (!end || *end != '\0') return fallback;
    return (uint32_t)v;
}

static void copy_path(char *dst, size_t cap, const char *src)
{
    size_t n = strlen(src);
    if (n >= cap) n = cap - 1u;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

typedef struct {
    bool     gate;
    uint32_t seed;
    char     tmp_dir[WUBU_OS_CORE_DUMP_PATH_MAX];
} TestArgs;

static void parse_args(int argc, char **argv, TestArgs *args)
{
    memset(args, 0, sizeof(*args));
    args->seed = 42u;
    copy_path(args->tmp_dir, sizeof(args->tmp_dir), "/tmp");
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            args->gate = true;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            args->seed = parse_u32(argv[++i], args->seed);
        } else if (strcmp(argv[i], "--tmp-dir") == 0 && i + 1 < argc) {
            copy_path(args->tmp_dir, sizeof(args->tmp_dir), argv[++i]);
        }
    }
}

/* ==========================================================================
 * Aggregate metrics
 * ========================================================================== */

typedef struct {
    uint64_t launch_attempts;
    uint64_t launch_accepted;
    uint64_t launch_rejected;
    uint64_t dump_enabled_attempts;
    uint64_t dump_enabled_rejected;
    uint64_t dump_enabled_accept_count;
    uint64_t pipe_handler_rejected;
    uint64_t child_apply_attempts;
    uint64_t child_apply_failures;
    uint64_t artifact_checks;
    uint64_t artifact_rejections;
    uint64_t dump_artifact_accept_count;
    uint64_t artifact_probes;
    uint64_t crashing_children;
    uint64_t crashing_children_with_core;
    uint64_t determinism_diffs;
    uint64_t ndjson_lines;
    uint64_t trace_digest;
} Totals;

static void add_spawn_stats(Totals *t, const WuBuOSCoreDumpStats *st)
{
    if (!t || !st) return;
    t->child_apply_attempts += st->child_apply_attempts;
    t->child_apply_failures += st->child_apply_failures;
    t->artifact_checks += st->artifact_checks;
    t->artifact_rejections += st->artifact_rejections;
    t->dump_artifact_accept_count += st->dump_artifact_accept_count;
    t->crashing_children += st->crashing_children;
    t->crashing_children_with_core += st->crashing_children_with_core;
}

/* Independent statement of whether a launch policy leaves core dumps enabled.
 * Deliberately does not use any module internals. */
static bool cfg_leaves_dumps_enabled(const WuBuOSCoreDumpCfg *cfg)
{
    if (!cfg->enforce_disable) return true;
    if (cfg->soft_limit != 0u || cfg->hard_limit != 0u) return true;
    if (!cfg->apply_before_exec) return true;
    char pattern[WUBU_OS_CORE_DUMP_PATH_MAX];
    pattern[0] = '\0';
    if (cfg->core_pattern_override[0] != '\0') {
        copy_path(pattern, sizeof(pattern), cfg->core_pattern_override);
    } else {
        FILE *fp = fopen("/proc/sys/kernel/core_pattern", "r");
        if (!fp) return true;
        if (!fgets(pattern, (int)sizeof(pattern), fp)) {
            (void)fclose(fp);
            return true;
        }
        (void)fclose(fp);
    }
    return pattern[0] == '|';
}

/* ==========================================================================
 * Launch decision cases
 * ========================================================================== */

static void launch_case(Totals *t, const char *name,
                        WuBuOSCoreDumpCfg *cfg,
                        bool expect_accept,
                        WuBuOSCoreDumpReason expect_reason)
{
    WuBuOSCoreDumpEngine eng;
    int irc = wubu_os_core_dump_init(&eng, cfg);
    if (irc != WUBU_OS_CORE_DUMP_OK) {
        check(false, name);
        return;
    }
    bool would = cfg_leaves_dumps_enabled(cfg);
    WuBuOSCoreDumpDecision dec;
    memset(&dec, 0, sizeof(dec));
    int rc = wubu_os_core_dump_check_launch(&eng, &dec);

    t->launch_attempts++;
    if (rc == WUBU_OS_CORE_DUMP_OK) t->launch_accepted++;
    else t->launch_rejected++;

    if (would) {
        t->dump_enabled_attempts++;
        if (rc == WUBU_OS_CORE_DUMP_OK) {
            t->dump_enabled_accept_count++;
        } else {
            t->dump_enabled_rejected++;
        }
    }

    bool ok = (rc == WUBU_OS_CORE_DUMP_OK) == expect_accept;
    if (dec.reason != (uint32_t)expect_reason) ok = false;
    if (expect_accept &&
        dec.verdict != WUBU_OS_CORE_DUMP_VERDICT_ALLOW) {
        ok = false;
    }
    if (!expect_accept &&
        dec.verdict != WUBU_OS_CORE_DUMP_VERDICT_DENY) {
        ok = false;
    }
    if (dec.kind != WUBU_OS_CORE_DUMP_KIND_LAUNCH) ok = false;
    check(ok, name);

    if (dec.reason == WUBU_OS_CORE_DUMP_REASON_CORE_PATTERN_PIPE) {
        t->pipe_handler_rejected++;
    }
    wubu_os_core_dump_destroy(&eng);
}

/* ==========================================================================
 * Small file helpers
 * ========================================================================== */

static void write_file(const char *path, const char *content)
{
    FILE *fp = fopen(path, "w");
    if (!fp) return;
    fputs(content, fp);
    (void)fclose(fp);
}

static uint32_t count_lines(const char *path)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return 0u;
    uint32_t lines = 0u;
    char buf[1024];
    while (fgets(buf, sizeof(buf), fp) != NULL) lines++;
    (void)fclose(fp);
    return lines;
}

static bool files_identical(const char *a, const char *b)
{
    FILE *fa = fopen(a, "rb");
    FILE *fb = fopen(b, "rb");
    bool same = (fa != NULL && fb != NULL);
    if (same) {
        for (;;) {
            int ca = fgetc(fa);
            int cb = fgetc(fb);
            if (ca != cb) {
                same = false;
                break;
            }
            if (ca == EOF) break;
        }
    }
    if (fa) (void)fclose(fa);
    if (fb) (void)fclose(fb);
    return same;
}

static bool file_lines_start_with(const char *path, const char *prefix)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return false;
    bool ok = true;
    char buf[1024];
    size_t plen = strlen(prefix);
    while (fgets(buf, sizeof(buf), fp) != NULL) {
        if (strncmp(buf, prefix, plen) != 0) {
            ok = false;
            break;
        }
    }
    (void)fclose(fp);
    return ok;
}

static bool file_contains(const char *path, const char *needle)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return false;
    bool found = false;
    char buf[1024];
    while (fgets(buf, sizeof(buf), fp) != NULL) {
        if (strstr(buf, needle) != NULL) {
            found = true;
            break;
        }
    }
    (void)fclose(fp);
    return found;
}

/* ==========================================================================
 * Child pre-exec hook
 * ========================================================================== */

static bool child_hook_ok(const WuBuOSCoreDumpCfg *cfg)
{
    pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        if (wubu_os_core_dump_child_apply(cfg) != WUBU_OS_CORE_DUMP_OK) {
            _exit(2);
        }
        struct rlimit rl;
        if (getrlimit(RLIMIT_CORE, &rl) != 0) _exit(3);
        if (rl.rlim_cur != 0 || rl.rlim_max != 0) _exit(4);
#ifdef __linux__
        if (cfg->harden_dumpable &&
            prctl(PR_GET_DUMPABLE, 0, 0, 0, 0) != 0) {
            _exit(5);
        }
#endif
        _exit(0);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return false;
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

static bool child_hook_irreversible(const WuBuOSCoreDumpCfg *cfg)
{
    pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        if (wubu_os_core_dump_child_apply(cfg) != WUBU_OS_CORE_DUMP_OK) {
            _exit(2);
        }
        struct rlimit rb;
        if (getrlimit(RLIMIT_CORE, &rb) != 0) _exit(3);
        if (rb.rlim_cur != 0 || rb.rlim_max != 0) _exit(4);
        if (geteuid() != 0) {
            struct rlimit inf;
            inf.rlim_cur = RLIM_INFINITY;
            inf.rlim_max = RLIM_INFINITY;
            if (setrlimit(RLIMIT_CORE, &inf) == 0) _exit(5);
            if (getrlimit(RLIMIT_CORE, &rb) != 0) _exit(6);
            if (rb.rlim_cur != 0 || rb.rlim_max != 0) _exit(7);
        }
        _exit(0);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return false;
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

/* ==========================================================================
 * Trace helpers
 * ========================================================================== */

static void fixed_trace_sequence(WuBuOSCoreDumpEngine *eng)
{
    WuBuOSCoreDumpDecision dec;
    (void)wubu_os_core_dump_check_launch(eng, &dec);

    char saved[WUBU_OS_CORE_DUMP_PATH_MAX];
    copy_path(saved, sizeof(saved), eng->cfg.core_pattern_override);
    copy_path(eng->cfg.core_pattern_override,
              sizeof(eng->cfg.core_pattern_override),
              "|/usr/lib/systemd/systemd-coredump %P");
    (void)wubu_os_core_dump_check_launch(eng, &dec);
    copy_path(eng->cfg.core_pattern_override,
              sizeof(eng->cfg.core_pattern_override), saved);

    (void)wubu_os_core_dump_check_artifacts(eng, &dec, NULL, 0u, NULL);
    (void)wubu_os_core_dump_check_launch(eng, &dec);
}

int main(int argc, char **argv)
{
    TestArgs args;
    parse_args(argc, argv, &args);

    Totals totals;
    memset(&totals, 0, sizeof(totals));

    /* ---- Config validation -------------------------------------------- */
    WuBuOSCoreDumpCfg cfg;
    wubu_os_core_dump_default_cfg(&cfg);
    bool f_default_cfg_valid =
        wubu_os_core_dump_validate_cfg(&cfg) == WUBU_OS_CORE_DUMP_OK &&
        cfg.enforce_disable && cfg.apply_before_exec &&
        cfg.soft_limit == 0u && cfg.hard_limit == 0u &&
        cfg.artifact_pattern_count == 3u;
    check(f_default_cfg_valid, "default_cfg_valid");
    check(wubu_os_core_dump_validate_cfg(NULL) == WUBU_OS_CORE_DUMP_EINVAL,
          "null_cfg_rejected");

    WuBuOSCoreDumpCfg bad = cfg;
    bad.soft_limit = 5u;
    bad.hard_limit = 1u;
    check(wubu_os_core_dump_validate_cfg(&bad) ==
              WUBU_OS_CORE_DUMP_EINVAL,
          "soft_above_hard_rejected");

    bad = cfg;
    bad.artifact_pattern_count = WUBU_OS_CORE_DUMP_PATTERNS_MAX + 1u;
    check(wubu_os_core_dump_validate_cfg(&bad) ==
              WUBU_OS_CORE_DUMP_EBOUND,
          "pattern_count_bound_rejected");

    bad = cfg;
    bad.trace_enabled = true;
    bad.trace_path[0] = '\0';
    check(wubu_os_core_dump_validate_cfg(&bad) == WUBU_OS_CORE_DUMP_ETRACE,
          "trace_enabled_without_path_rejected");

    bad = cfg;
    bad.artifact_patterns[0][0] = '\0';
    check(wubu_os_core_dump_validate_cfg(&bad) ==
              WUBU_OS_CORE_DUMP_EINVAL,
          "empty_artifact_pattern_rejected");

    /* ---- Temporary workspace ------------------------------------------ */
    char base[WUBU_OS_CORE_DUMP_PATH_MAX + 64u];
    snprintf(base, sizeof(base), "%s/wubu_core_dump_XXXXXX", args.tmp_dir);
    char *tmpdir = mkdtemp(base);
    bool have_dir = (tmpdir != NULL);
    check(have_dir, "temp_workspace_created");
    if (!have_dir) {
        fprintf(stderr, "FATAL: cannot create temp workspace\n");
        return 2;
    }

    /* ---- Launch decisions --------------------------------------------- */
    WuBuOSCoreDumpCfg lcfg = cfg;
    copy_path(lcfg.artifact_dir, sizeof(lcfg.artifact_dir), tmpdir);
    copy_path(lcfg.core_pattern_override,
              sizeof(lcfg.core_pattern_override), "core.%p");
    lcfg.trace_capacity = 64u;

    launch_case(&totals, "launch_accepts_disabled_policy", &lcfg, true,
                WUBU_OS_CORE_DUMP_REASON_LAUNCH_OK);

    WuBuOSCoreDumpCfg v = lcfg;
    v.enforce_disable = false;
    launch_case(&totals, "launch_rejects_disabled_policy_switch", &v,
                false, WUBU_OS_CORE_DUMP_REASON_DISABLED_BY_POLICY);

    v = lcfg;
    v.soft_limit = 1024u;
    v.hard_limit = 1024u;
    launch_case(&totals, "launch_rejects_soft_limit", &v, false,
                WUBU_OS_CORE_DUMP_REASON_NONZERO_LIMIT);

    v = lcfg;
    v.hard_limit = 1024u;
    launch_case(&totals, "launch_rejects_hard_limit", &v, false,
                WUBU_OS_CORE_DUMP_REASON_NONZERO_LIMIT);

    v = lcfg;
    v.apply_before_exec = false;
    launch_case(&totals, "launch_rejects_unarmed_hook", &v, false,
                WUBU_OS_CORE_DUMP_REASON_HOOK_DISABLED);

    v = lcfg;
    copy_path(v.core_pattern_override, sizeof(v.core_pattern_override),
              "|/usr/lib/systemd/systemd-coredump %P %u %g %s %t %c %e");
    launch_case(&totals, "launch_rejects_pipe_handler", &v, false,
                WUBU_OS_CORE_DUMP_REASON_CORE_PATTERN_PIPE);

    v = lcfg;
    v.core_pattern_override[0] = '\0';
    bool real_pipe = cfg_leaves_dumps_enabled(&v);
    launch_case(&totals, "launch_follows_host_core_pattern", &v, !real_pipe,
                real_pipe ? WUBU_OS_CORE_DUMP_REASON_CORE_PATTERN_PIPE
                          : WUBU_OS_CORE_DUMP_REASON_LAUNCH_OK);

    /* ---- Child pre-exec hook ------------------------------------------ */
    WuBuOSCoreDumpCfg ccfg = lcfg;
    bool hook_ok = child_hook_ok(&ccfg);
    check(hook_ok, "child_apply_sets_zero_limits");
    totals.child_apply_attempts++;
    if (!hook_ok) totals.child_apply_failures++;

    bool irrev = child_hook_irreversible(&ccfg);
    check(irrev, "child_cannot_reenable_dumps");
    totals.child_apply_attempts++;
    if (!irrev) totals.child_apply_failures++;

    WuBuOSCoreDumpCfg bad_hook = lcfg;
    bad_hook.enforce_disable = false;
    check(wubu_os_core_dump_child_apply(&bad_hook) ==
              WUBU_OS_CORE_DUMP_ELAUNCH,
          "child_apply_rejects_unenforced_policy");
    bad_hook = lcfg;
    bad_hook.soft_limit = 7u;
    check(wubu_os_core_dump_child_apply(&bad_hook) ==
              WUBU_OS_CORE_DUMP_ELAUNCH,
          "child_apply_rejects_nonzero_limit");

    /* ---- End-to-end spawn: crashing child ----------------------------- */
    char *envp[] = { (char *)"PATH=/usr/local/bin:/usr/bin:/bin", NULL };
    char *crash_argv[] = { (char *)"/bin/sh", (char *)"-c",
                           (char *)"kill -SEGV $$", NULL };

    bool f_crash_no_core = false;
    bool f_artifact_rejected = false;
    bool f_preexisting_ok = false;
    bool f_unrelated_ok = false;

    WuBuOSCoreDumpEngine seng;
    int irc = wubu_os_core_dump_init(&seng, &lcfg);
    check(irc == WUBU_OS_CORE_DUMP_OK, "spawn_engine_init");
    WuBuOSCoreDumpSpawnResult sr;
    memset(&sr, 0, sizeof(sr));
    int src = WUBU_OS_CORE_DUMP_EINVAL;
    if (irc == WUBU_OS_CORE_DUMP_OK) {
        src = wubu_os_core_dump_spawn(&seng, crash_argv, envp, tmpdir, &sr);
        f_crash_no_core = (src == WUBU_OS_CORE_DUMP_OK &&
                           sr.term_signal == SIGSEGV && !sr.core_dumped &&
                           sr.artifact_rc == WUBU_OS_CORE_DUMP_OK &&
                           sr.new_artifact_count == 0u);
        check(f_crash_no_core, "crashing_child_writes_no_core");
        const WuBuOSCoreDumpStats *st = wubu_os_core_dump_stats(&seng);
        check(st && st->crashing_children == 1u &&
                  st->crashing_children_with_core == 0u,
              "crashing_child_core_stats_zero");
        add_spawn_stats(&totals, st);
        wubu_os_core_dump_destroy(&seng);
    }

    /* ---- End-to-end spawn: dump artifact appears afterwards ----------- */
    WuBuOSCoreDumpEngine aeng;
    irc = wubu_os_core_dump_init(&aeng, &lcfg);
    check(irc == WUBU_OS_CORE_DUMP_OK, "artifact_engine_init");
    char *artifact_argv[] = { (char *)"/bin/sh", (char *)"-c",
                              (char *)"printf x > core.999", NULL };
    if (irc == WUBU_OS_CORE_DUMP_OK) {
        memset(&sr, 0, sizeof(sr));
        int arc = wubu_os_core_dump_spawn(&aeng, artifact_argv, envp, tmpdir,
                                          &sr);
        f_artifact_rejected =
            (arc == WUBU_OS_CORE_DUMP_EARTIFACT &&
             sr.artifact_rc == WUBU_OS_CORE_DUMP_EARTIFACT &&
             sr.new_artifact_count == 1u &&
             strcmp(sr.artifact_name, "core.999") == 0);
        check(f_artifact_rejected, "artifact_after_launch_rejected");
        totals.artifact_probes++;
        if (arc == WUBU_OS_CORE_DUMP_OK) totals.dump_artifact_accept_count++;
        add_spawn_stats(&totals, wubu_os_core_dump_stats(&aeng));
        wubu_os_core_dump_destroy(&aeng);
    }
    {
        char path[WUBU_OS_CORE_DUMP_PATH_MAX + 64u];
        snprintf(path, sizeof(path), "%s/core.999", tmpdir);
        (void)unlink(path);
    }

    /* ---- Pre-existing artifact must not be misclassified -------------- */
    {
        char path[WUBU_OS_CORE_DUMP_PATH_MAX + 64u];
        snprintf(path, sizeof(path), "%s/core.4242", tmpdir);
        write_file(path, "pre-existing");
    }
    WuBuOSCoreDumpEngine peng;
    irc = wubu_os_core_dump_init(&peng, &lcfg);
    check(irc == WUBU_OS_CORE_DUMP_OK, "preexisting_engine_init");
    char *ok_argv[] = { (char *)"/bin/sh", (char *)"-c", (char *)"exit 0", NULL };
    if (irc == WUBU_OS_CORE_DUMP_OK) {
        memset(&sr, 0, sizeof(sr));
        int prc = wubu_os_core_dump_spawn(&peng, ok_argv, envp, tmpdir, &sr);
        f_preexisting_ok = (prc == WUBU_OS_CORE_DUMP_OK &&
                            sr.artifact_rc == WUBU_OS_CORE_DUMP_OK &&
                            sr.new_artifact_count == 0u);
        check(f_preexisting_ok, "preexisting_artifact_not_flagged");
        add_spawn_stats(&totals, wubu_os_core_dump_stats(&peng));
        wubu_os_core_dump_destroy(&peng);
    }
    {
        char path[WUBU_OS_CORE_DUMP_PATH_MAX + 64u];
        snprintf(path, sizeof(path), "%s/core.4242", tmpdir);
        (void)unlink(path);
    }

    /* ---- Unrelated new file is ignored -------------------------------- */
    WuBuOSCoreDumpEngine ueng;
    irc = wubu_os_core_dump_init(&ueng, &lcfg);
    check(irc == WUBU_OS_CORE_DUMP_OK, "unrelated_engine_init");
    char *note_argv[] = { (char *)"/bin/sh", (char *)"-c",
                          (char *)"printf x > notes.txt", NULL };
    if (irc == WUBU_OS_CORE_DUMP_OK) {
        memset(&sr, 0, sizeof(sr));
        int urc = wubu_os_core_dump_spawn(&ueng, note_argv, envp, tmpdir, &sr);
        f_unrelated_ok = (urc == WUBU_OS_CORE_DUMP_OK &&
                          sr.artifact_rc == WUBU_OS_CORE_DUMP_OK);
        check(f_unrelated_ok, "unrelated_file_ignored");
        add_spawn_stats(&totals, wubu_os_core_dump_stats(&ueng));
        wubu_os_core_dump_destroy(&ueng);
    }
    {
        char path[WUBU_OS_CORE_DUMP_PATH_MAX + 64u];
        snprintf(path, sizeof(path), "%s/notes.txt", tmpdir);
        (void)unlink(path);
    }

    /* ---- Relative core_pattern writes into the child cwd ---------------
     * With the default empty artifact_dir, a core file named by a relative
     * core_pattern lands in the spawned child's cwd, not the parent's ".". */
    bool f_child_cwd_artifact_rejected = false;
    {
        char *cwd_argv[] = { (char *)"/bin/sh", (char *)"-c",
                             (char *)"printf x > core.777", NULL };
        WuBuOSCoreDumpCfg ccfg2 = cfg; /* artifact_dir stays "" */
        copy_path(ccfg2.core_pattern_override,
                  sizeof(ccfg2.core_pattern_override), "core.%p");
        WuBuOSCoreDumpEngine ceng;
        irc = wubu_os_core_dump_init(&ceng, &ccfg2);
        check(irc == WUBU_OS_CORE_DUMP_OK, "child_cwd_engine_init");
        if (irc == WUBU_OS_CORE_DUMP_OK) {
            memset(&sr, 0, sizeof(sr));
            int crc = wubu_os_core_dump_spawn(&ceng, cwd_argv, envp, tmpdir,
                                              &sr);
            f_child_cwd_artifact_rejected =
                (crc == WUBU_OS_CORE_DUMP_EARTIFACT &&
                 sr.artifact_rc == WUBU_OS_CORE_DUMP_EARTIFACT &&
                 sr.new_artifact_count == 1u &&
                 strcmp(sr.artifact_name, "core.777") == 0);
            check(f_child_cwd_artifact_rejected,
                  "child_cwd_artifact_rejected");
            totals.artifact_probes++;
            if (crc == WUBU_OS_CORE_DUMP_OK) {
                totals.dump_artifact_accept_count++;
            }
            add_spawn_stats(&totals, wubu_os_core_dump_stats(&ceng));
            wubu_os_core_dump_destroy(&ceng);
        }
        char cpath[WUBU_OS_CORE_DUMP_PATH_MAX + 64u];
        snprintf(cpath, sizeof(cpath), "%s/core.777", tmpdir);
        (void)unlink(cpath);
    }

    /* ---- Trace ordering, determinism, ring bound, NDJSON -------------- */
    char trace_a[WUBU_OS_CORE_DUMP_PATH_MAX + 64u];
    char trace_b[WUBU_OS_CORE_DUMP_PATH_MAX + 64u];
    snprintf(trace_a, sizeof(trace_a), "%s/trace_a.ndjson", tmpdir);
    snprintf(trace_b, sizeof(trace_b), "%s/trace_b.ndjson", tmpdir);

    bool f_trace_ordered = false;
    bool f_trace_deterministic = false;
    bool f_ring_bounded = false;
    bool f_ndjson_ok = false;

    WuBuOSCoreDumpEngine teng;
    WuBuOSCoreDumpCfg tcfg = lcfg;
    tcfg.trace_enabled = true;
    tcfg.trace_capacity = 32u;
    copy_path(tcfg.trace_path, sizeof(tcfg.trace_path), trace_a);
    irc = wubu_os_core_dump_init(&teng, &tcfg);
    check(irc == WUBU_OS_CORE_DUMP_OK, "trace_engine_init");
    uint64_t digest_a = 0u;
    uint64_t digest_b = 0u;
    if (irc == WUBU_OS_CORE_DUMP_OK) {
        fixed_trace_sequence(&teng);
        uint32_t n = wubu_os_core_dump_trace_count(&teng);
        bool ordered = (n == 4u);
        uint64_t prev_seq = 0u;
        for (uint32_t i = 0; i < n && ordered; i++) {
            const WuBuOSCoreDumpDecision *d =
                wubu_os_core_dump_trace_get(&teng, i);
            if (!d) { ordered = false; break; }
            if (i > 0u && d->seq <= prev_seq) ordered = false;
            prev_seq = d->seq;
            if (d->kind == WUBU_OS_CORE_DUMP_KIND_LAUNCH &&
                d->verdict == WUBU_OS_CORE_DUMP_VERDICT_DENY &&
                d->reason != WUBU_OS_CORE_DUMP_REASON_CORE_PATTERN_PIPE) {
                ordered = false;
            }
        }
        f_trace_ordered = ordered;
        check(ordered, "trace_ordered");
        const WuBuOSCoreDumpDecision *first =
            wubu_os_core_dump_trace_get(&teng, 0u);
        const WuBuOSCoreDumpDecision *second =
            wubu_os_core_dump_trace_get(&teng, 1u);
        check(first && second &&
                  first->kind == WUBU_OS_CORE_DUMP_KIND_LAUNCH &&
                  first->verdict == WUBU_OS_CORE_DUMP_VERDICT_ALLOW &&
                  second->verdict == WUBU_OS_CORE_DUMP_VERDICT_DENY,
              "trace_verdicts");
        digest_a = wubu_os_core_dump_trace_digest(&teng);
        check(digest_a != 0u, "trace_digest_nonzero");
        totals.trace_digest = digest_a;
        totals.ndjson_lines = count_lines(trace_a);
        wubu_os_core_dump_destroy(&teng);
    }

    WuBuOSCoreDumpEngine teng2;
    WuBuOSCoreDumpCfg tcfg2 = tcfg;
    copy_path(tcfg2.trace_path, sizeof(tcfg2.trace_path), trace_b);
    irc = wubu_os_core_dump_init(&teng2, &tcfg2);
    check(irc == WUBU_OS_CORE_DUMP_OK, "trace_engine_b_init");
    if (irc == WUBU_OS_CORE_DUMP_OK) {
        fixed_trace_sequence(&teng2);
        digest_b = wubu_os_core_dump_trace_digest(&teng2);
        wubu_os_core_dump_destroy(&teng2);
    }
    bool determinism_ok = (digest_a != 0u) && (digest_a == digest_b);
    f_trace_deterministic = determinism_ok;
    if (!determinism_ok) totals.determinism_diffs++;
    check(determinism_ok, "trace_deterministic");
    bool ndjson_identical = files_identical(trace_a, trace_b);
    check(ndjson_identical, "ndjson_byte_identical");
    f_ndjson_ok = totals.ndjson_lines == 4u && ndjson_identical &&
                  file_lines_start_with(trace_a, "{\"chain\":") &&
                  file_contains(trace_a, "\"verdict\":\"allow\"") &&
                  file_contains(trace_a, "\"verdict\":\"deny\"");
    check(f_ndjson_ok, "ndjson_trace_written");

    /* Ring bound: only the newest `trace_capacity` records are retained. */
    WuBuOSCoreDumpEngine reng;
    WuBuOSCoreDumpCfg rcfg = lcfg;
    rcfg.trace_capacity = 4u;
    irc = wubu_os_core_dump_init(&reng, &rcfg);
    check(irc == WUBU_OS_CORE_DUMP_OK, "ring_engine_init");
    if (irc == WUBU_OS_CORE_DUMP_OK) {
        WuBuOSCoreDumpDecision dec;
        for (int i = 0; i < 6; i++) {
            (void)wubu_os_core_dump_check_launch(&reng, &dec);
        }
        const WuBuOSCoreDumpStats *st = wubu_os_core_dump_stats(&reng);
        bool ring_ok = wubu_os_core_dump_trace_count(&reng) == 4u;
        if (ring_ok) {
            for (uint32_t i = 0; i < 4u; i++) {
                const WuBuOSCoreDumpDecision *d =
                    wubu_os_core_dump_trace_get(&reng, i);
                if (!d || d->seq != (uint64_t)(i + 3u)) ring_ok = false;
            }
        }
        check(ring_ok && st && st->trace_dropped == 2u, "trace_ring_bounded");
        f_ring_bounded = ring_ok && st && st->trace_dropped == 2u;
        totals.trace_digest = wubu_os_core_dump_trace_digest(&reng);
        wubu_os_core_dump_destroy(&reng);
    }

    /* Export API matches the file written by the appending trace. */
    {
        WuBuOSCoreDumpEngine eeng;
        WuBuOSCoreDumpCfg ecfg = lcfg;
        ecfg.trace_enabled = false;
        irc = wubu_os_core_dump_init(&eeng, &ecfg);
        check(irc == WUBU_OS_CORE_DUMP_OK, "export_engine_init");
        if (irc == WUBU_OS_CORE_DUMP_OK) {
            WuBuOSCoreDumpDecision dec;
            (void)wubu_os_core_dump_check_launch(&eeng, &dec);
            (void)wubu_os_core_dump_check_artifacts(&eeng, &dec, NULL, 0u,
                                                    NULL);
            char export_path[WUBU_OS_CORE_DUMP_PATH_MAX + 64u];
            snprintf(export_path, sizeof(export_path), "%s/export.ndjson",
                     tmpdir);
            FILE *fp = fopen(export_path, "w");
            bool eok = (fp != NULL);
            if (fp) {
                eok = wubu_os_core_dump_export_ndjson(&eeng, fp) ==
                      WUBU_OS_CORE_DUMP_OK;
                (void)fclose(fp);
            }
            check(eok && count_lines(export_path) == 2u &&
                      file_lines_start_with(export_path, "{\"chain\":"),
                  "export_ndjson_matches_trace");
            wubu_os_core_dump_destroy(&eeng);
        }
    }

    /* ---- Cleanup workspace -------------------------------------------- */
    {
        char path[WUBU_OS_CORE_DUMP_PATH_MAX + 64u];
        const char *files[] = { "trace_a.ndjson", "trace_b.ndjson",
                                "export.ndjson" };
        for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); i++) {
            snprintf(path, sizeof(path), "%s/%s", tmpdir, files[i]);
            (void)unlink(path);
        }
        (void)rmdir(tmpdir);
    }

    /* ---- Report -------------------------------------------------------- */
    double pct = g_contract_total > 0u
                     ? (100.0 * (double)g_contract_passed /
                        (double)g_contract_total)
                     : 0.0;
    bool f_launch_accepts = totals.launch_accepted >= 1u;
    bool f_launch_rejects_enabled =
        totals.dump_enabled_attempts >= 1u &&
        totals.dump_enabled_accept_count == 0u;
    bool f_launch_rejects_pipe = totals.pipe_handler_rejected >= 1u;
    bool passed = (g_fail == 0) &&
                  (totals.dump_enabled_accept_count == 0u) &&
                  (totals.dump_artifact_accept_count == 0u) &&
                  (totals.crashing_children_with_core == 0u) &&
                  (totals.determinism_diffs == 0u) &&
                  (g_contract_passed == g_contract_total) &&
                  f_default_cfg_valid && f_launch_accepts &&
                  f_launch_rejects_enabled && f_launch_rejects_pipe &&
                  hook_ok && irrev && f_crash_no_core &&
                  f_artifact_rejected && f_preexisting_ok && f_unrelated_ok &&
                  f_child_cwd_artifact_rejected && f_trace_ordered &&
                  f_trace_deterministic &&
                  f_ring_bounded && f_ndjson_ok;

    if (args.gate) {
        printf("WUBU_OS_CORE_DUMP_GATE_JSON {"
               "\"schema\":\"wubu.os_core_dump_gate/1\","
               "\"config\":{\"seed\":%u},"
               "\"metrics\":{"
               "\"contract_cases_total\":%u,"
               "\"contract_cases_passed\":%u,"
               "\"contract_cases_pass_pct\":%.1f,"
               "\"launch_attempts\":%llu,"
               "\"launch_accepted\":%llu,"
               "\"launch_rejected\":%llu,"
               "\"dump_enabled_attempts\":%llu,"
               "\"dump_enabled_rejected\":%llu,"
               "\"dump_enabled_accept_count\":%llu,"
               "\"pipe_handler_rejected\":%llu,"
               "\"child_apply_attempts\":%llu,"
               "\"child_apply_failures\":%llu,"
               "\"artifact_checks\":%llu,"
               "\"artifact_rejections\":%llu,"
               "\"artifact_probes\":%llu,"
               "\"dump_artifact_accept_count\":%llu,"
               "\"crashing_children\":%llu,"
               "\"crashing_children_with_core\":%llu,"
               "\"determinism_diffs\":%llu,"
               "\"ndjson_lines\":%llu,"
               "\"trace_digest\":%llu,"
               "\"finite\":true"
               "},"
               "\"fixtures\":{"
               "\"default_cfg_valid\":%s,"
               "\"launch_accepts_disabled_policy\":%s,"
               "\"launch_rejects_dump_enabled_policy\":%s,"
               "\"launch_rejects_pipe_handler\":%s,"
               "\"child_apply_sets_zero_limits\":%s,"
               "\"child_cannot_reenable_dumps\":%s,"
               "\"crashing_child_writes_no_core\":%s,"
               "\"artifact_after_launch_rejected\":%s,"
               "\"preexisting_artifact_not_flagged\":%s,"
               "\"unrelated_file_ignored\":%s,"
               "\"child_cwd_artifact_rejected\":%s,"
               "\"trace_ordered\":%s,"
               "\"trace_deterministic\":%s,"
               "\"trace_ring_bounded\":%s,"
               "\"ndjson_trace_written\":%s"
               "},"
               "\"passed\":%s}\n",
               args.seed,
               g_contract_total, g_contract_passed, pct,
               (unsigned long long)totals.launch_attempts,
               (unsigned long long)totals.launch_accepted,
               (unsigned long long)totals.launch_rejected,
               (unsigned long long)totals.dump_enabled_attempts,
               (unsigned long long)totals.dump_enabled_rejected,
               (unsigned long long)totals.dump_enabled_accept_count,
               (unsigned long long)totals.pipe_handler_rejected,
               (unsigned long long)totals.child_apply_attempts,
               (unsigned long long)totals.child_apply_failures,
               (unsigned long long)totals.artifact_checks,
               (unsigned long long)totals.artifact_rejections,
               (unsigned long long)totals.artifact_probes,
               (unsigned long long)totals.dump_artifact_accept_count,
               (unsigned long long)totals.crashing_children,
               (unsigned long long)totals.crashing_children_with_core,
               (unsigned long long)totals.determinism_diffs,
               (unsigned long long)totals.ndjson_lines,
               (unsigned long long)totals.trace_digest,
               f_default_cfg_valid ? "true" : "false",
               f_launch_accepts ? "true" : "false",
               f_launch_rejects_enabled ? "true" : "false",
               f_launch_rejects_pipe ? "true" : "false",
               hook_ok ? "true" : "false",
               irrev ? "true" : "false",
               f_crash_no_core ? "true" : "false",
               f_artifact_rejected ? "true" : "false",
               f_preexisting_ok ? "true" : "false",
               f_unrelated_ok ? "true" : "false",
               f_child_cwd_artifact_rejected ? "true" : "false",
               f_trace_ordered ? "true" : "false",
               f_trace_deterministic ? "true" : "false",
               f_ring_bounded ? "true" : "false",
               f_ndjson_ok ? "true" : "false",
               passed ? "true" : "false");
        (void)fflush(stdout);
    }

    fprintf(stderr, "wubu_os_core_dump: %u/%u contract cases passed (%d failed)\n",
            g_contract_passed, g_contract_total, g_fail);
    return passed ? 0 : 1;
}
