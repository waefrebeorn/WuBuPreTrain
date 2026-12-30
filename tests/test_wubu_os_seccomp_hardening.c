/*
 * test_wubu_os_seccomp_hardening.c -- Numeric regression checks for two
 * confirmed wubuos seccomp-BPF weaknesses:
 *
 *   1. deny_errno was unvalidated: 0 (and values that truncate to 0 through
 *      SECCOMP_RET_DATA) made every denied syscall return 0 (success).
 *      init / deny_name_errno / compile must reject them fail-closed.
 *   2. The clone() namespace guard mask omitted CLONE_NEWTIME (0x80), so a
 *      confined child could still create a time namespace with
 *      clone(CLONE_NEWTIME | SIGCHLD).
 *
 * This binary is self-contained (no shared test edits) and exits non-zero on
 * any failed check.
 */
#define _GNU_SOURCE
#include "wubu_os_seccomp.h"

#include <errno.h>
#include <sched.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef CLONE_NEWNS
#define CLONE_NEWNS 0x00020000u
#endif
#ifndef CLONE_NEWCGROUP
#define CLONE_NEWCGROUP 0x02000000u
#endif
#ifndef CLONE_NEWUTS
#define CLONE_NEWUTS 0x04000000u
#endif
#ifndef CLONE_NEWIPC
#define CLONE_NEWIPC 0x08000000u
#endif
#ifndef CLONE_NEWUSER
#define CLONE_NEWUSER 0x10000000u
#endif
#ifndef CLONE_NEWPID
#define CLONE_NEWPID 0x20000000u
#endif
#ifndef CLONE_NEWNET
#define CLONE_NEWNET 0x40000000u
#endif
#ifndef CLONE_NEWTIME
#define CLONE_NEWTIME 0x00000080u
#endif

static const uint32_t k_expected_clone_ns_mask =
    CLONE_NEWTIME | CLONE_NEWNS | CLONE_NEWCGROUP | CLONE_NEWUTS |
    CLONE_NEWIPC | CLONE_NEWUSER | CLONE_NEWPID | CLONE_NEWNET;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

typedef struct {
    int32_t install_rc;
    int32_t clone_ok;
    int32_t clone_newtime_errno;
    int32_t clone_newns_errno;
} CloneProbe;

static void probe_clone_flags(CloneProbe *out)
{
    errno = 0;
    long fork_rc = syscall(SYS_clone, (unsigned long)SIGCHLD, 0ul, 0ul, 0ul, 0ul);
    if (fork_rc == 0) {
        syscall(SYS_exit_group, 0);
        for (;;) {
        }
    }
    if (fork_rc > 0) {
        int status = 0;
        if (waitpid((pid_t)fork_rc, &status, 0) == (pid_t)fork_rc) {
            out->clone_ok = 1;
        }
    }

    errno = 0;
    long time_rc = syscall(SYS_clone,
                           (unsigned long)(CLONE_NEWTIME | SIGCHLD),
                           0ul, 0ul, 0ul, 0ul);
    if (time_rc == 0) {
        syscall(SYS_exit_group, 0);
        for (;;) {
        }
    }
    if (time_rc > 0) {
        int status = 0;
        (void)waitpid((pid_t)time_rc, &status, 0);
        out->clone_newtime_errno = 0;
    } else {
        out->clone_newtime_errno = errno;
    }

    errno = 0;
    long ns_rc = syscall(SYS_clone,
                         (unsigned long)(CLONE_NEWNS | SIGCHLD),
                         0ul, 0ul, 0ul, 0ul);
    if (ns_rc == 0) {
        syscall(SYS_exit_group, 0);
        for (;;) {
        }
    }
    if (ns_rc > 0) {
        int status = 0;
        (void)waitpid((pid_t)ns_rc, &status, 0);
        out->clone_newns_errno = 0;
    } else {
        out->clone_newns_errno = errno;
    }
}

static int run_clone_probe(const WuBuOSSeccompPolicy *policy, CloneProbe *out)
{
    int fds[2];
    if (pipe(fds) != 0) {
        return -1;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(fds[0]);
        close(fds[1]);
        return -1;
    }
    if (pid == 0) {
        close(fds[0]);
        CloneProbe probe;
        memset(&probe, 0, sizeof(probe));
        probe.install_rc = wubu_os_seccomp_install(policy);
        if (probe.install_rc == WUBU_OS_SECCOMP_OK) {
            probe_clone_flags(&probe);
        }
        const char *bytes = (const char *)&probe;
        size_t sent = 0u;
        while (sent < sizeof(probe)) {
            ssize_t n = write(fds[1], bytes + sent, sizeof(probe) - sent);
            if (n <= 0) {
                break;
            }
            sent += (size_t)n;
        }
        close(fds[1]);
        _exit(0);
    }

    close(fds[1]);
    CloneProbe probe;
    memset(&probe, 0, sizeof(probe));
    size_t got = 0u;
    while (got < sizeof(probe)) {
        ssize_t n = read(fds[0], (char *)&probe + got, sizeof(probe) - got);
        if (n <= 0) {
            break;
        }
        got += (size_t)n;
    }
    close(fds[0]);
    int status = 0;
    (void)waitpid(pid, &status, 0);
    if (got != sizeof(probe)) {
        return -1;
    }
    if (out) {
        *out = probe;
    }
    return 0;
}

static bool mask_contains_clone_namespaces(const struct sock_filter *insns,
                                           uint32_t len)
{
    for (uint32_t i = 0u; i < len; i++) {
        if (insns[i].code == (BPF_ALU | BPF_AND | BPF_K) &&
            (insns[i].k & k_expected_clone_ns_mask) ==
                k_expected_clone_ns_mask) {
            return true;
        }
    }
    return false;
}

int main(void)
{
    WuBuOSSeccompCfg base;
    wubu_os_seccomp_default_config(&base);
    CHECK(base.deny_errno == (uint32_t)EPERM,
          "default deny_errno is EPERM (got %u)", base.deny_errno);

    WuBuOSSeccompPolicy policy;
    CHECK(wubu_os_seccomp_init(&policy, &base) == WUBU_OS_SECCOMP_OK,
          "default cfg initializes");

    const uint32_t bad_errnos[] = {
        0u,
        WUBU_OS_SECCOMP_MAX_ERRNO + 1u,
        0x00010000u,
        0xffffffffu,
    };
    for (size_t i = 0u; i < sizeof(bad_errnos) / sizeof(bad_errnos[0]); i++) {
        WuBuOSSeccompCfg cfg = base;
        cfg.deny_errno = bad_errnos[i];
        WuBuOSSeccompPolicy rejected;
        int rc = wubu_os_seccomp_init(&rejected, &cfg);
        CHECK(rc == WUBU_OS_SECCOMP_EINVAL,
              "init rejects deny_errno=%u (rc=%d)", bad_errnos[i], rc);
    }

    WuBuOSSeccompCfg bad_zero = base;
    bad_zero.deny_errno = 0u;
    WuBuOSSeccompPolicy zero_policy;
    CHECK(wubu_os_seccomp_init(&zero_policy, &bad_zero) == WUBU_OS_SECCOMP_EINVAL,
          "deny_errno=0 policy is not constructible");

    CHECK(wubu_os_seccomp_deny_name_errno(&policy, "ptrace", 0u) ==
              WUBU_OS_SECCOMP_OK,
          "per-rule errno 0 still means cfg default");
    CHECK(wubu_os_seccomp_deny_name_errno(&policy, "ptrace",
                                           WUBU_OS_SECCOMP_MAX_ERRNO + 1u) ==
              WUBU_OS_SECCOMP_EINVAL,
          "per-rule errno above MAX_ERRNO rejected");
    CHECK(wubu_os_seccomp_deny_name_errno(&policy, "ptrace", 0x00010000u) ==
              WUBU_OS_SECCOMP_EINVAL,
          "per-rule errno that truncates to 0 rejected");

    struct sock_filter insns[WUBU_OS_SECCOMP_MAX_PROG];
    WuBuOSSeccompProgram program;
    CHECK(wubu_os_seccomp_compile(&policy, insns, WUBU_OS_SECCOMP_MAX_PROG,
                                  &program) == WUBU_OS_SECCOMP_OK,
          "default policy compiles");
    CHECK(program.clone_guard_rules == 7u,
          "clone guard emits 7 rules (got %u)", program.clone_guard_rules);
    CHECK(mask_contains_clone_namespaces(insns, program.length),
          "clone namespace mask contains every CLONE_NEW* bit incl. CLONE_NEWTIME");

    WuBuOSSeccompPolicy poisoned = policy;
    poisoned.cfg.deny_errno = 0u;
    CHECK(wubu_os_seccomp_compile(&poisoned, insns, WUBU_OS_SECCOMP_MAX_PROG,
                                  &program) == WUBU_OS_SECCOMP_EINVAL,
          "compile rejects poisoned deny_errno=0 policy");
    CHECK(wubu_os_seccomp_install(&poisoned) == WUBU_OS_SECCOMP_EINVAL,
          "install rejects poisoned deny_errno=0 policy");

    WuBuOSSeccompPolicy overflow = policy;
    overflow.allow_count = WUBU_OS_SECCOMP_MAX_ALLOW + 1u;
    CHECK(wubu_os_seccomp_compile(&overflow, insns, WUBU_OS_SECCOMP_MAX_PROG,
                                  &program) == WUBU_OS_SECCOMP_EINVAL,
          "compile rejects allow_count past array bounds");

    CloneProbe probe;
    memset(&probe, 0, sizeof(probe));
    int probe_rc = run_clone_probe(&policy, &probe);
    CHECK(probe_rc == 0 && probe.install_rc == WUBU_OS_SECCOMP_OK,
          "filter installs in clone probe child (rc=%d install_rc=%d)",
          probe_rc, probe.install_rc);
    CHECK(probe.clone_ok == 1,
          "plain clone(SIGCHLD) still allowed (clone_ok=%d)", probe.clone_ok);
    CHECK(probe.clone_newtime_errno == EPERM,
          "clone(CLONE_NEWTIME) denied by seccomp (errno=%d)",
          probe.clone_newtime_errno);
    CHECK(probe.clone_newns_errno == EPERM,
          "clone(CLONE_NEWNS) denied by seccomp (errno=%d)",
          probe.clone_newns_errno);

    printf("wubuos seccomp hardening: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
