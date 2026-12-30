/*
 * test_wubu_os_fd_inherit_spawn.c -- Numeric regression suite for the
 * asynchronous semantics of wubu_os_fd_inherit_spawn().
 *
 * Regression locked in here:
 *   - spawn() must return as soon as execve() succeeds, NOT wait for the
 *     launched child to terminate.  A long-lived child (sleep) must still be
 *     running when spawn() returns and the call must complete well before the
 *     child's sleep duration.
 *   - a fail-closed launch must still reap the aborted child and report its
 *     exit status, leaving no zombie behind.
 *   - a caller-reapable pid is returned on the success path.
 *
 * Emits a WUBU_OS_FD_INHERIT_SPAWN_GATE_JSON report when --gate is passed.
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "wubu_os_fd_inherit.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static int g_total = 0;
static int g_failed = 0;

static void check(bool cond, const char *name)
{
    g_total++;
    if (!cond) {
        g_failed++;
        fprintf(stderr, "FAIL spawn-contract [%s]\n", name);
    }
}

static double now_ms(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

typedef struct {
    int skip_fd;
} SkipCloseCtx;

static int skip_close_hook(int fd, void *ctx)
{
    SkipCloseCtx *sc = (SkipCloseCtx *)ctx;
    if (fd == sc->skip_fd) return 0; /* pretend success, leave it open */
    return (close(fd) == 0) ? 0 : -1;
}

static bool pid_alive(pid_t pid)
{
    if (pid <= 0) return false;
    return (kill(pid, 0) == 0);
}

static void kill_and_reap(pid_t pid)
{
    if (pid <= 0) return;
    (void)kill(pid, SIGKILL);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
}

int main(int argc, char **argv)
{
    uint32_t child_sleep_ms = 2000u;
    uint32_t max_spawn_ms = 1000u;
    bool gate = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            gate = true;
        } else if (strcmp(argv[i], "--child-sleep-ms") == 0 && i + 1 < argc) {
            child_sleep_ms = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--max-spawn-ms") == 0 && i + 1 < argc) {
            max_spawn_ms = (uint32_t)strtoul(argv[++i], NULL, 10);
        }
    }
    if (child_sleep_ms < 100u) child_sleep_ms = 100u;
    if (max_spawn_ms < 1u) max_spawn_ms = 1u;

    WuBuOSFdInheritCfg cfg;
    wubu_os_fd_inherit_default_cfg(&cfg);
    cfg.task_id = 7u;
    WuBuOSFdInheritEngine engine;
    int rc = wubu_os_fd_inherit_engine_init(&engine, &cfg);
    check(rc == WUBU_OS_FD_INHERIT_OK, "engine_init");

    WuBuOSFdInheritSpec spec;
    memset(&spec, 0, sizeof(spec));
    spec.task_id = cfg.task_id;
    WuBuOSFdInheritPlan plan;
    rc = wubu_os_fd_inherit_plan_compile(&engine, &spec, &plan);
    check(rc == WUBU_OS_FD_INHERIT_OK && plan.compiled, "plan_compile");

    char child_sleep_s[32];
    snprintf(child_sleep_s, sizeof(child_sleep_s), "%u.%03u",
             child_sleep_ms / 1000u, child_sleep_ms % 1000u);

    /* 1. Async spawn: long-lived child, spawn must return promptly and the
     *    child must still be alive afterwards. */
    char *sleep_argv[4];
    sleep_argv[0] = (char *)"/bin/sleep";
    sleep_argv[1] = child_sleep_s;
    sleep_argv[2] = NULL;
    char *envp[1];
    envp[0] = NULL;
    pid_t pid = (pid_t)-1;
    int status = -1;
    double t0 = now_ms();
    rc = wubu_os_fd_inherit_spawn(&engine, &plan, "/bin/sleep", sleep_argv,
                                  envp, &pid, &status);
    double spawn_ms = now_ms() - t0;
    bool alive_after = pid_alive(pid);
    check(rc == WUBU_OS_FD_INHERIT_OK, "long_lived_spawn_ok");
    check(pid > 0, "long_lived_spawn_pid");
    check(status == 0, "long_lived_spawn_status_zero");
    check(alive_after, "child_still_alive_after_spawn");
    check(spawn_ms <= (double)max_spawn_ms, "spawn_returns_before_child_exits");
    kill_and_reap(pid);

    /* 2. Success path returns a pid the caller can reap itself. */
    char *true_argv[2];
    true_argv[0] = (char *)"/bin/true";
    true_argv[1] = NULL;
    pid_t true_pid = (pid_t)-1;
    int true_status = -1;
    rc = wubu_os_fd_inherit_spawn(&engine, &plan, "/bin/true", true_argv,
                                  envp, &true_pid, &true_status);
    check(rc == WUBU_OS_FD_INHERIT_OK && true_pid > 0, "quick_spawn_ok");
    int reaped_status = 0;
    pid_t reaped = (true_pid > 0) ? waitpid(true_pid, &reaped_status, 0)
                                  : (pid_t)-1;
    check(reaped == true_pid && WIFEXITED(reaped_status) &&
              WEXITSTATUS(reaped_status) == 0,
          "caller_reaps_success_child");

    /* 3. Fail-closed launch still reaps the aborted child (no zombie). */
    char tmpl[] = "/tmp/wubu_fd_spawn_leak.XXXXXX";
    int leak_fd = mkstemp(tmpl);
    check(leak_fd >= 0, "leak_fixture_open");
    if (leak_fd >= 0) {
        SkipCloseCtx skip_ctx;
        skip_ctx.skip_fd = leak_fd;
        WuBuOSFdInheritCfg cfg_leak = cfg;
        cfg_leak.close_hook = skip_close_hook;
        cfg_leak.hook_ctx = &skip_ctx;
        WuBuOSFdInheritEngine eng_leak;
        int lrc = wubu_os_fd_inherit_engine_init(&eng_leak, &cfg_leak);
        check(lrc == WUBU_OS_FD_INHERIT_OK, "leak_engine_init");
        if (lrc == WUBU_OS_FD_INHERIT_OK) {
            WuBuOSFdOpenEntry inv[1];
            inv[0] = (WuBuOSFdOpenEntry){ leak_fd, cfg.task_id };
            WuBuOSFdInheritSpec spec_leak;
            memset(&spec_leak, 0, sizeof(spec_leak));
            spec_leak.task_id = cfg.task_id;
            spec_leak.open = inv;
            spec_leak.open_count = 1u;
            WuBuOSFdInheritPlan plan_leak;
            int prc = wubu_os_fd_inherit_plan_compile(&eng_leak, &spec_leak,
                                                       &plan_leak);
            check(prc == WUBU_OS_FD_INHERIT_OK, "leak_plan_compile");
            if (prc == WUBU_OS_FD_INHERIT_OK) {
                pid_t lpid = (pid_t)-1;
                int lstatus = -1;
                int src = wubu_os_fd_inherit_spawn(&eng_leak, &plan_leak,
                                                   "/bin/true", true_argv,
                                                   envp, &lpid, &lstatus);
                check(src == WUBU_OS_FD_INHERIT_ELEAK,
                      "fail_closed_spawn_reports_leak");
                check(lpid > 0 && WIFEXITED(lstatus) &&
                          WEXITSTATUS(lstatus) == 126,
                      "fail_closed_child_exit_status");
                int wstatus = 0;
                pid_t again = (lpid > 0) ? waitpid(lpid, &wstatus, WNOHANG)
                                         : (pid_t)-1;
                check(again < 0 && errno == ECHILD,
                      "fail_closed_child_already_reaped");
                wubu_os_fd_inherit_plan_free(&plan_leak);
            }
            wubu_os_fd_inherit_engine_destroy(&eng_leak);
        }
        close(leak_fd);
        unlink(tmpl);
    }

    wubu_os_fd_inherit_plan_free(&plan);
    wubu_os_fd_inherit_engine_destroy(&engine);

    bool passed = (g_failed == 0) && (g_total > 0);
    printf("fd_inherit spawn: passed=%d/%d failures=%d spawn_ms=%.1f "
           "max_spawn_ms=%u child_alive_after_spawn=%d\n",
           g_total - g_failed, g_total, g_failed, spawn_ms, max_spawn_ms,
           alive_after ? 1 : 0);
    if (gate) {
        printf("WUBU_OS_FD_INHERIT_SPAWN_GATE_JSON "
               "{\"schema\":\"wubu.os_fd_inherit_spawn_gate/1\","
               "\"metrics\":{\"cases_total\":%d,\"cases_failed\":%d,"
               "\"spawn_ms\":%.3f,\"max_spawn_ms\":%u,"
               "\"child_sleep_ms\":%u,\"child_alive_after_spawn\":%d},"
               "\"passed\":%s}\n",
               g_total, g_failed, spawn_ms, max_spawn_ms, child_sleep_ms,
               alive_after ? 1 : 0, passed ? "true" : "false");
    }
    return passed ? 0 : 1;
}
