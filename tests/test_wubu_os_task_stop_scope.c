/*
 * test_wubu_os_task_stop_scope.c -- process-group vs session scope isolation.
 *
 * A task root that leads only its own process group inside a larger session
 * must capture that group and its descendants, never unrelated members of the
 * surrounding session.  Topology used here:
 *
 *   session leader L (sid = L)
 *     |- wrapper W (pgid = W, its own process group) -> child C
 *     `- bystander B (pgid = B, unrelated process group)
 *
 * Binding W must record exactly W and C.  Stopping the task must terminate
 * W and C while leaving L and B alive.  Before the scope fix the scan ORed the
 * session scope into a process-group-only root and pulled in L and B.
 */
#include "wubu_os_task_stop.h"

#include <errno.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif

typedef struct {
    pid_t wrapper;
    pid_t child;
    pid_t bystander;
} ScopeIds;

static uint64_t g_cases = 0u;
static uint64_t g_passed = 0u;
static uint64_t g_failures = 0u;

#define CONTRACT(cond, fmt, ...) do { \
    g_cases++; \
    if (cond) { g_passed++; } \
    else { \
        g_failures++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", \
                __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static void sleep_ms(unsigned ms)
{
    struct timespec ts;
    ts.tv_sec = (time_t)(ms / 1000u);
    ts.tv_nsec = (long)(ms % 1000u) * 1000000L;
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {}
}

static bool proc_alive(pid_t pid)
{
    if (pid <= 0) return false;
    char path[64];
    snprintf(path, sizeof(path), "/proc/%ld/stat", (long)pid);
    FILE *f = fopen(path, "r");
    if (!f) return false;
    char buf[1024];
    size_t got = fread(buf, 1u, sizeof(buf) - 1u, f);
    fclose(f);
    if (got == 0u) return false;
    buf[got] = '\0';
    char *rp = strrchr(buf, ')');
    if (!rp || rp[1] != ' ') return false;
    char state = rp[2];
    return state != 'Z' && state != 'X' && state != 'x';
}

static bool wait_proc_gone(pid_t pid, unsigned timeout_ms)
{
    unsigned waited = 0u;
    while (proc_alive(pid) && waited < timeout_ms) {
        sleep_ms(1u);
        waited++;
    }
    return !proc_alive(pid);
}

static bool write_full(int fd, const void *buf, size_t len)
{
    const unsigned char *p = (const unsigned char *)buf;
    while (len > 0u) {
        ssize_t n = write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return true;
}

static bool read_full(int fd, void *buf, size_t len)
{
    unsigned char *p = (unsigned char *)buf;
    while (len > 0u) {
        ssize_t n = read(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return true;
}

static void reap_all(void)
{
    int status;
    while (waitpid(-1, &status, WNOHANG) > 0) {}
}

static pid_t spawn_leader(ScopeIds *ids)
{
    int ids_pipe[2];
    int go_pipe[2];
    int cpid_pipe[2];
    if (pipe(ids_pipe) != 0) return -1;
    if (pipe(go_pipe) != 0) {
        close(ids_pipe[0]);
        close(ids_pipe[1]);
        return -1;
    }
    if (pipe(cpid_pipe) != 0) {
        close(ids_pipe[0]);
        close(ids_pipe[1]);
        close(go_pipe[0]);
        close(go_pipe[1]);
        return -1;
    }

    pid_t leader = fork();
    if (leader < 0) {
        close(ids_pipe[0]);
        close(ids_pipe[1]);
        close(go_pipe[0]);
        close(go_pipe[1]);
        close(cpid_pipe[0]);
        close(cpid_pipe[1]);
        return -1;
    }
    if (leader == 0) {
        close(ids_pipe[0]);
        if (setsid() < 0) _exit(2);

        pid_t wrapper = fork();
        if (wrapper < 0) _exit(2);
        if (wrapper == 0) {
            close(ids_pipe[1]);
            close(cpid_pipe[0]);
            close(go_pipe[1]);
            char go = 0;
            if (!read_full(go_pipe[0], &go, 1u)) _exit(2);
            close(go_pipe[0]);
            pid_t child = fork();
            if (child < 0) _exit(2);
            if (child == 0) {
                close(cpid_pipe[1]);
                for (;;) pause();
            }
            pid_t report = child;
            (void)write_full(cpid_pipe[1], &report, sizeof(report));
            close(cpid_pipe[1]);
            for (;;) pause();
        }

        close(go_pipe[0]);
        close(cpid_pipe[1]);
        (void)setpgid(wrapper, wrapper);
        char go = 1;
        if (!write_full(go_pipe[1], &go, 1u)) _exit(2);
        close(go_pipe[1]);

        pid_t child = -1;
        if (!read_full(cpid_pipe[0], &child, sizeof(child)) ||
            child <= 0) {
            _exit(2);
        }
        close(cpid_pipe[0]);

        pid_t bystander = fork();
        if (bystander < 0) _exit(2);
        if (bystander == 0) {
            close(ids_pipe[1]);
            for (;;) pause();
        }
        (void)setpgid(bystander, bystander);

        ScopeIds out;
        out.wrapper = wrapper;
        out.child = child;
        out.bystander = bystander;
        if (!write_full(ids_pipe[1], &out, sizeof(out))) _exit(2);
        close(ids_pipe[1]);
        for (;;) pause();
    }

    close(ids_pipe[1]);
    close(go_pipe[0]);
    close(go_pipe[1]);
    close(cpid_pipe[0]);
    close(cpid_pipe[1]);

    ScopeIds got;
    memset(&got, 0, sizeof(got));
    bool ok = read_full(ids_pipe[0], &got, sizeof(got));
    close(ids_pipe[0]);
    if (!ok) {
        kill(leader, SIGKILL);
        (void)waitpid(leader, NULL, 0);
        return -1;
    }
    *ids = got;
    return leader;
}

static void teardown(pid_t leader, const ScopeIds *ids)
{
    if (ids) {
        pid_t pids[3] = { ids->child, ids->bystander, ids->wrapper };
        for (size_t i = 0; i < 3u; i++) {
            if (pids[i] > 0) kill(pids[i], SIGKILL);
        }
    }
    if (leader > 0) {
        kill(leader, SIGKILL);
        (void)waitpid(leader, NULL, 0);
    }
    sleep_ms(10u);
    reap_all();
}

int main(void)
{
#ifdef __linux__
    (void)prctl(PR_SET_CHILD_SUBREAPER, 1L, 0L, 0L, 0L);
#endif

    ScopeIds ids;
    memset(&ids, 0, sizeof(ids));
    pid_t leader = spawn_leader(&ids);
    CONTRACT(leader > 0 && ids.wrapper > 0 && ids.child > 0 &&
             ids.bystander > 0,
             "session leader and task/bystander processes spawned");
    if (leader <= 0 || ids.wrapper <= 0 || ids.child <= 0 ||
        ids.bystander <= 0) {
        teardown(leader, &ids);
        printf("task stop scope: %llu/%llu passed\n",
               (unsigned long long)g_passed,
               (unsigned long long)g_cases);
        return 1;
    }
    CONTRACT(proc_alive(leader) && proc_alive(ids.wrapper) &&
             proc_alive(ids.child) && proc_alive(ids.bystander),
             "all topology processes alive before bind");

    WuBuOsTaskStopConfig cfg;
    wubu_os_task_stop_default_config(&cfg);
    WuBuOsTaskStopRegistry reg;
    int rc = wubu_os_task_stop_init(&reg, &cfg);
    CONTRACT(rc == WUBU_OS_OK, "registry init");

    WuBuOsTaskStopDecision bind_dec;
    memset(&bind_dec, 0, sizeof(bind_dec));
    const uint64_t task_id = 0x601u;
    rc = wubu_os_task_stop_bind(&reg, task_id, ids.wrapper, &bind_dec);
    CONTRACT(rc == WUBU_OS_OK && bind_dec.outcome == WUBU_OS_TASK_STOP_OUTCOME_BOUND,
             "bind wrapper in own process group inside a wider session");
    CONTRACT(bind_dec.pgid == ids.wrapper && bind_dec.sid != getsid(0),
             "binding recorded pgrp-only root in a foreign session (pgid=%ld sid=%ld)",
             (long)bind_dec.pgid, (long)bind_dec.sid);
    CONTRACT(bind_dec.pgid != bind_dec.sid,
             "scope fixture is pgrp-only, not a session leader");
    CONTRACT(bind_dec.real_pid == ids.child,
             "real process resolved to wrapper's child (%ld vs %ld)",
             (long)bind_dec.real_pid, (long)ids.child);

    const uint32_t expected_members = 2u;
    uint32_t observed_members = bind_dec.initial_members;
    uint32_t extra_members = observed_members > expected_members
        ? observed_members - expected_members : 0u;
    CONTRACT(observed_members == expected_members,
             "exactly wrapper+child captured (observed=%u expected=%u)",
             observed_members, expected_members);

    WuBuOsTaskStopDecision stop_dec;
    memset(&stop_dec, 0, sizeof(stop_dec));
    rc = wubu_os_task_stop_stop(&reg, task_id, NULL, &stop_dec);
    CONTRACT(rc == WUBU_OS_OK && stop_dec.accepted &&
             stop_dec.outcome == WUBU_OS_TASK_STOP_OUTCOME_STOPPED,
             "stop task group accepted");
    CONTRACT(wait_proc_gone(ids.wrapper, 500u) &&
             wait_proc_gone(ids.child, 500u),
             "wrapper and child terminated");

    bool leader_alive = proc_alive(leader);
    bool bystander_alive = proc_alive(ids.bystander);
    uint32_t unrelated_killed =
        (leader_alive ? 0u : 1u) + (bystander_alive ? 0u : 1u);
    CONTRACT(leader_alive, "session leader outside task group survived");
    CONTRACT(bystander_alive, "unrelated session bystander survived");

    bool passed = g_failures == 0u && extra_members == 0u &&
                  unrelated_killed == 0u && observed_members == expected_members;
    printf("task stop scope: %llu/%llu passed; "
           "expected_members=%u observed_members=%u extra_members_included=%u "
           "unrelated_kept=%u/%u passed=%s\n",
           (unsigned long long)g_passed, (unsigned long long)g_cases,
           expected_members, observed_members, extra_members,
           (unsigned)((leader_alive ? 1u : 0u) + (bystander_alive ? 1u : 0u)),
           2u, passed ? "true" : "false");

    wubu_os_task_stop_destroy(&reg);
    teardown(leader, &ids);
    return passed ? 0 : 1;
}
