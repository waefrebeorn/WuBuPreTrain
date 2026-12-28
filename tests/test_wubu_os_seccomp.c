/*
 * test_wubu_os_seccomp.c -- Contract tests for the wubuos seccomp-BPF syscall
 * boundary (include/wubu_os_seccomp.h).
 *
 * Covers:
 *   - default-deny policy compiles to a verifiable BPF program
 *   - filter is installed in a forked child (Seccomp: 2, Seccomp_filters: 1)
 *   - ptrace / process_vm_readv / process_vm_writev / bpf / mount / umount2
 *     / unshare / setns / clone-with-namespace-flags / io_uring are denied
 *   - an unlisted syscall (getpriority) is denied by default
 *   - the named FILE / PROCESS / IO baseline stays usable (file, pipe, fork)
 *   - the filter is inherited across execve
 *   - deny-wins precedence survives an explicit allow of ptrace
 *   - a caller-built minimal policy changes the allowed surface
 *   - arch guard and x86-64 x32 guard are emitted
 *   - config validation and compile buffer bounds fail closed
 *
 * Emits a WUBU_OS_SECCOMP_GATE_JSON report consumed by
 * scripts/wubu_os_seccomp_gate.py.
 */
#define _GNU_SOURCE
#include "wubu_os_seccomp.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/audit.h>
#include <linux/bpf.h>
#include <linux/io_uring.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/ptrace.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef CLONE_NEWNS
#define CLONE_NEWNS 0x00020000
#endif

extern char **environ;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

typedef struct {
    int32_t install_rc;
    int32_t seccomp_mode;
    int32_t seccomp_filters;
    int32_t getpid_ok;
    int32_t write_pipe_ok;
    int32_t file_roundtrip_ok;
    int32_t fork_ok;
    int32_t getcwd_errno;
    int32_t ptrace_errno;
    int32_t pvm_readv_errno;
    int32_t pvm_writev_errno;
    int32_t bpf_errno;
    int32_t mount_errno;
    int32_t umount2_errno;
    int32_t unshare_errno;
    int32_t setns_errno;
    int32_t clone_ns_errno;
    int32_t io_uring_setup_errno;
    int32_t io_uring_enter_errno;
    int32_t io_uring_register_errno;
    int32_t getpriority_errno;
} ProbeResult;

typedef struct {
    uint32_t cases_total;
    uint32_t cases_passed;
    bool     seccomp_available;
    bool     filter_installed;
    bool     default_action_deny;
    bool     arch_guard_present;
    bool     x32_guard_present;
    bool     deny_wins;
    bool     deny_before_allow;
    bool     allow_baseline_ok;
    bool     fork_ok;
    bool     file_io_ok;
    bool     exec_inherited;
    bool     default_deny_unlisted;
    bool     config_driven_minimal;
    bool     compile_bounds;
    bool     config_validation;
    uint32_t allow_rules;
    uint32_t deny_rules;
    uint32_t program_length;
    uint32_t kernel_arch;
    int32_t  seccomp_mode;
    int32_t  seccomp_filters;
    int32_t  ptrace_errno;
    int32_t  pvm_readv_errno;
    int32_t  pvm_writev_errno;
    int32_t  bpf_errno;
    int32_t  mount_errno;
    int32_t  umount2_errno;
    int32_t  unshare_errno;
    int32_t  setns_errno;
    int32_t  clone_ns_errno;
    int32_t  io_uring_setup_errno;
    int32_t  io_uring_enter_errno;
    int32_t  io_uring_register_errno;
    int32_t  getpriority_errno;
    uint32_t denied_accept_count;
} ContractResult;

static bool denied_errno(int32_t err)
{
    return err == EPERM || err == ENOSYS;
}

static void read_seccomp_status(int *mode, int *filters)
{
    *mode = -1;
    *filters = -1;
    int fd = open("/proc/self/status", O_RDONLY);
    if (fd < 0) {
        return;
    }
    char buf[4096];
    ssize_t got = read(fd, buf, sizeof(buf) - 1u);
    close(fd);
    if (got <= 0) {
        return;
    }
    buf[got] = '\0';
    char *cursor = strstr(buf, "Seccomp:");
    if (cursor) {
        *mode = atoi(cursor + 8);
    }
    cursor = strstr(buf, "Seccomp_filters:");
    if (cursor) {
        *filters = atoi(cursor + 16);
    }
}

static void fill_probes(ProbeResult *res)
{
    read_seccomp_status(&res->seccomp_mode, &res->seccomp_filters);

    res->getpid_ok = (getpid() > 0) ? 1 : 0;

    int pfd[2];
    if (pipe(pfd) == 0) {
        char byte = 'x';
        char back = 0;
        ssize_t written = write(pfd[1], &byte, 1u);
        ssize_t readback = read(pfd[0], &back, 1u);
        res->write_pipe_ok = (written == 1 && readback == 1 && back == 'x') ? 1 : 0;
        close(pfd[0]);
        close(pfd[1]);
    }

    char path[] = "seccomp_probe_cwd_file";
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd >= 0) {
        const char *word = "seccomp-ok";
        ssize_t w = write(fd, word, strlen(word));
        lseek(fd, 0, SEEK_SET);
        char back[32];
        memset(back, 0, sizeof(back));
        ssize_t r = read(fd, back, sizeof(back) - 1u);
        res->file_roundtrip_ok = (w == (ssize_t)strlen(word) && r == w &&
                                  strcmp(back, word) == 0) ? 1 : 0;
        close(fd);
        unlink(path);
    }

    long fork_rc = syscall(SYS_clone, (unsigned long)SIGCHLD, 0ul, 0ul, 0ul, 0ul);
    if (fork_rc == 0) {
        syscall(SYS_exit_group, 42);
        for (;;) {
        }
    }
    if (fork_rc > 0) {
        int status = 0;
        if (waitpid((pid_t)fork_rc, &status, 0) == (pid_t)fork_rc &&
            WIFEXITED(status) && WEXITSTATUS(status) == 42) {
            res->fork_ok = 1;
        }
    }

    errno = 0;
    char cwd[256];
    res->getcwd_errno = (getcwd(cwd, sizeof(cwd)) != NULL) ? 0 : errno;

    errno = 0;
    res->ptrace_errno = (ptrace(PTRACE_TRACEME, 0, 0, 0) == 0) ? 0 : errno;

    char local_buf[8] = { 0 };
    struct iovec local = { .iov_base = local_buf, .iov_len = sizeof(local_buf) };
    struct iovec remote = { .iov_base = local_buf, .iov_len = sizeof(local_buf) };
    errno = 0;
    long pvm_r = syscall(SYS_process_vm_readv, (long)getpid(), &local, 1ul,
                         &remote, 1ul, 0ul);
    res->pvm_readv_errno = (pvm_r < 0) ? errno : 0;

    errno = 0;
    long pvm_w = syscall(SYS_process_vm_writev, (long)getpid(), &local, 1ul,
                         &remote, 1ul, 0ul);
    res->pvm_writev_errno = (pvm_w < 0) ? errno : 0;

    union bpf_attr attr;
    memset(&attr, 0, sizeof(attr));
    errno = 0;
    res->bpf_errno = (syscall(SYS_bpf, 0 /* BPF_MAP_CREATE */, &attr,
                              sizeof(attr)) < 0) ? errno : 0;

    errno = 0;
    res->mount_errno = (mount("none", "/nonexistent", "tmpfs", 0, NULL) < 0)
                           ? errno : 0;

    errno = 0;
    res->umount2_errno = (umount2("/nonexistent", 0) < 0) ? errno : 0;

    errno = 0;
    res->unshare_errno = (unshare(CLONE_NEWNS) < 0) ? errno : 0;

    errno = 0;
    res->setns_errno = (syscall(SYS_setns, -1, 0) < 0) ? errno : 0;

    errno = 0;
    long clone_rc = syscall(SYS_clone, (unsigned long)(CLONE_NEWNS | SIGCHLD),
                            0ul, 0ul, 0ul, 0ul);
    if (clone_rc == 0) {
        _exit(0);
    }
    if (clone_rc > 0) {
        int status = 0;
        (void)waitpid((pid_t)clone_rc, &status, 0);
        res->clone_ns_errno = 0;
    } else {
        res->clone_ns_errno = errno;
    }

    struct io_uring_params params;
    memset(&params, 0, sizeof(params));
    errno = 0;
    long uring_setup = syscall(SYS_io_uring_setup, 2, &params);
    res->io_uring_setup_errno = (uring_setup < 0) ? errno : 0;
    if (uring_setup >= 0) {
        close((int)uring_setup);
    }

    errno = 0;
    long uring_enter = syscall(SYS_io_uring_enter, 0, 0, 0, 0, 0ul, 0ul);
    res->io_uring_enter_errno = (uring_enter < 0) ? errno : 0;

    errno = 0;
    long uring_register = syscall(SYS_io_uring_register, 0, 0, NULL, 0);
    res->io_uring_register_errno = (uring_register < 0) ? errno : 0;

    errno = 0;
    long nice = syscall(SYS_getpriority, PRIO_PROCESS, 0);
    res->getpriority_errno = (nice < 0) ? errno : 0;
}

static int run_confined_probe(const WuBuOSSeccompPolicy *policy,
                              ProbeResult *out)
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
        ProbeResult res;
        memset(&res, 0, sizeof(res));
        res.install_rc = wubu_os_seccomp_install(policy);
        if (res.install_rc == WUBU_OS_SECCOMP_OK) {
            fill_probes(&res);
        }
        const char *bytes = (const char *)&res;
        size_t sent = 0u;
        while (sent < sizeof(res)) {
            ssize_t n = write(fds[1], bytes + sent, sizeof(res) - sent);
            if (n <= 0) {
                break;
            }
            sent += (size_t)n;
        }
        close(fds[1]);
        _exit(0);
    }

    close(fds[1]);
    ProbeResult res;
    memset(&res, 0, sizeof(res));
    size_t got = 0u;
    while (got < sizeof(res)) {
        ssize_t n = read(fds[0], (char *)&res + got, sizeof(res) - got);
        if (n <= 0) {
            break;
        }
        got += (size_t)n;
    }
    close(fds[0]);
    int status = 0;
    (void)waitpid(pid, &status, 0);
    if (got != sizeof(res)) {
        return -1;
    }
    if (out) {
        *out = res;
    }
    return 0;
}

static int run_minimal_probe(const WuBuOSSeccompPolicy *policy,
                             ProbeResult *out)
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
        ProbeResult res;
        memset(&res, 0, sizeof(res));
        res.install_rc = wubu_os_seccomp_install(policy);
        if (res.install_rc == WUBU_OS_SECCOMP_OK) {
            long pid_rc = syscall(SYS_getpid);
            res.getpid_ok = (pid_rc > 0) ? 1 : 0;
            char cwd[256];
            errno = 0;
            long cwd_rc = syscall(SYS_getcwd, cwd, sizeof(cwd));
            res.getcwd_errno = (cwd_rc < 0) ? errno : 0;
            errno = 0;
            long ptrace_rc = syscall(SYS_ptrace, (long)PTRACE_TRACEME, 0l, 0l, 0l);
            res.ptrace_errno = (ptrace_rc < 0) ? errno : 0;
        }
        (void)syscall(SYS_write, fds[1], &res, sizeof(res));
        syscall(SYS_exit_group, 0);
        for (;;) {
        }
    }

    close(fds[1]);
    ProbeResult res;
    memset(&res, 0, sizeof(res));
    size_t got = 0u;
    while (got < sizeof(res)) {
        ssize_t n = read(fds[0], (char *)&res + got, sizeof(res) - got);
        if (n <= 0) {
            break;
        }
        got += (size_t)n;
    }
    close(fds[0]);
    int status = 0;
    (void)waitpid(pid, &status, 0);
    if (got != sizeof(res)) {
        return -1;
    }
    if (out) {
        *out = res;
    }
    return 0;
}

static bool check_exec_inheritance(const WuBuOSSeccompPolicy *policy)
{
    int fds[2];
    if (pipe(fds) != 0) {
        return false;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(fds[0]);
        close(fds[1]);
        return false;
    }
    if (pid == 0) {
        close(fds[0]);
        if (wubu_os_seccomp_install(policy) != WUBU_OS_SECCOMP_OK) {
            _exit(126);
        }
        if (dup2(fds[1], STDOUT_FILENO) < 0) {
            _exit(125);
        }
        if (fds[1] > STDERR_FILENO) {
            close(fds[1]);
        }
        char *argv[] = { (char *)"/bin/sh", (char *)"-c",
                         (char *)"grep Seccomp /proc/self/status", NULL };
        execve(argv[0], argv, environ);
        _exit(127);
    }
    close(fds[1]);
    char buf[1024];
    memset(buf, 0, sizeof(buf));
    size_t got = 0u;
    while (got < sizeof(buf) - 1u) {
        ssize_t n = read(fds[0], buf + got, sizeof(buf) - 1u - got);
        if (n <= 0) {
            break;
        }
        got += (size_t)n;
    }
    close(fds[0]);
    int status = 0;
    (void)waitpid(pid, &status, 0);
    bool exited_ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
    return exited_ok && strstr(buf, "Seccomp:\t2") != NULL;
}

static int run_contract(ContractResult *result)
{
    memset(result, 0, sizeof(*result));

    result->seccomp_available = wubu_os_seccomp_available();
    result->kernel_arch = wubu_os_seccomp_kernel_arch();

    WuBuOSSeccompPolicy policy;
    int rc = wubu_os_seccomp_build_default(&policy);
    result->cases_total++;
    bool build_ok = (rc == WUBU_OS_SECCOMP_OK &&
                     policy.allow_count > 0u && policy.deny_count > 0u);
    if (build_ok) {
        result->cases_passed++;
    }
    CHECK(build_ok, "default policy builds (rc=%d allow=%u deny=%u)", rc,
          policy.allow_count, policy.deny_count);

    struct sock_filter instructions[WUBU_OS_SECCOMP_MAX_PROG];
    WuBuOSSeccompProgram program;
    rc = wubu_os_seccomp_compile(&policy, instructions,
                                 WUBU_OS_SECCOMP_MAX_PROG, &program);
    result->cases_total++;
    bool compile_ok = (rc == WUBU_OS_SECCOMP_OK && program.length > 0u &&
                       program.length <= WUBU_OS_SECCOMP_MAX_PROG);
    if (compile_ok) {
        result->cases_passed++;
    }
    CHECK(compile_ok, "default policy compiles (rc=%d len=%u)", rc, program.length);

    result->allow_rules = program.allow_rules;
    result->deny_rules = program.deny_rules;
    result->program_length = program.length;
    result->default_action_deny =
        (program.default_action == (SECCOMP_RET_ERRNO | (uint32_t)EPERM));
    result->arch_guard_present =
        (program.arch_guard_rules >= 3u &&
         instructions[0].code == (BPF_LD | BPF_W | BPF_ABS) &&
         instructions[0].k == 4u &&
         instructions[1].code == (BPF_JMP | BPF_JEQ | BPF_K) &&
         instructions[1].k == program.arch);
#if defined(__x86_64__) && !defined(__ILP32__)
    result->x32_guard_present = program.x32_guard_rules >= 5u;
#else
    result->x32_guard_present = true;
#endif
    result->deny_before_allow = program.deny_before_allow;

    result->cases_total += 3u;
    result->cases_passed += (result->default_action_deny ? 1u : 0u) +
                            (result->arch_guard_present ? 1u : 0u) +
                            (result->x32_guard_present ? 1u : 0u);
    CHECK(result->default_action_deny, "default action is ERRNO(EPERM)");
    CHECK(result->arch_guard_present, "arch guard emitted");
    CHECK(result->x32_guard_present, "x32 guard emitted");

    ProbeResult probe;
    memset(&probe, 0, sizeof(probe));
    rc = run_confined_probe(&policy, &probe);
    result->cases_total++;
    if (rc == 0 && probe.install_rc == WUBU_OS_SECCOMP_OK) {
        result->cases_passed++;
    }
    CHECK(rc == 0 && probe.install_rc == WUBU_OS_SECCOMP_OK,
          "filter installs in child (probe rc=%d install_rc=%d)",
          rc, probe.install_rc);

    result->seccomp_mode = probe.seccomp_mode;
    result->seccomp_filters = probe.seccomp_filters;
    result->filter_installed = (probe.seccomp_mode == 2 &&
                                probe.seccomp_filters >= 1);
    result->cases_total++;
    if (result->filter_installed) {
        result->cases_passed++;
    }
    CHECK(result->filter_installed,
          "child Seccomp: 2 with >=1 filter (mode=%d filters=%d)",
          probe.seccomp_mode, probe.seccomp_filters);

    result->allow_baseline_ok =
        (probe.getpid_ok == 1 && probe.write_pipe_ok == 1 &&
         probe.file_roundtrip_ok == 1);
    result->fork_ok = (probe.fork_ok == 1);
    result->file_io_ok = (probe.write_pipe_ok == 1 &&
                          probe.file_roundtrip_ok == 1);
    result->cases_total += 3u;
    result->cases_passed += (result->allow_baseline_ok ? 1u : 0u) +
                            (result->fork_ok ? 1u : 0u) +
                            (result->file_io_ok ? 1u : 0u);
    CHECK(result->allow_baseline_ok,
          "baseline getpid/pipe/file allowed (getpid=%d pipe=%d file=%d)",
          probe.getpid_ok, probe.write_pipe_ok, probe.file_roundtrip_ok);
    CHECK(result->fork_ok, "baseline fork/wait allowed (fork_ok=%d)",
          probe.fork_ok);
    CHECK(result->file_io_ok, "file IO roundtrip allowed");

    result->ptrace_errno = probe.ptrace_errno;
    result->pvm_readv_errno = probe.pvm_readv_errno;
    result->pvm_writev_errno = probe.pvm_writev_errno;
    result->bpf_errno = probe.bpf_errno;
    result->mount_errno = probe.mount_errno;
    result->umount2_errno = probe.umount2_errno;
    result->unshare_errno = probe.unshare_errno;
    result->setns_errno = probe.setns_errno;
    result->clone_ns_errno = probe.clone_ns_errno;
    result->io_uring_setup_errno = probe.io_uring_setup_errno;
    result->io_uring_enter_errno = probe.io_uring_enter_errno;
    result->io_uring_register_errno = probe.io_uring_register_errno;
    result->getpriority_errno = probe.getpriority_errno;

    const int32_t denied_errnos[] = {
        probe.ptrace_errno, probe.pvm_readv_errno, probe.pvm_writev_errno,
        probe.bpf_errno, probe.mount_errno, probe.umount2_errno,
        probe.unshare_errno, probe.setns_errno, probe.clone_ns_errno,
        probe.io_uring_setup_errno, probe.io_uring_enter_errno,
        probe.io_uring_register_errno
    };
    uint32_t denied_ok = 0u;
    for (size_t i = 0u; i < sizeof(denied_errnos) / sizeof(denied_errnos[0]); i++) {
        if (denied_errno(denied_errnos[i])) {
            denied_ok++;
        } else {
            result->denied_accept_count++;
        }
    }
    result->cases_total += (uint32_t)(sizeof(denied_errnos) / sizeof(denied_errnos[0]));
    result->cases_passed += denied_ok;
    CHECK(denied_ok == 12u,
          "all 12 forbidden probes denied (denied=%u ptrace=%d pvm_r=%d pvm_w=%d "
          "bpf=%d mount=%d umount2=%d unshare=%d setns=%d clone_ns=%d "
          "uring=%d/%d/%d)",
          denied_ok, probe.ptrace_errno, probe.pvm_readv_errno,
          probe.pvm_writev_errno, probe.bpf_errno, probe.mount_errno,
          probe.umount2_errno, probe.unshare_errno, probe.setns_errno,
          probe.clone_ns_errno, probe.io_uring_setup_errno,
          probe.io_uring_enter_errno, probe.io_uring_register_errno);

    result->default_deny_unlisted = (probe.getpriority_errno == EPERM);
    result->cases_total++;
    if (result->default_deny_unlisted) {
        result->cases_passed++;
    }
    CHECK(result->default_deny_unlisted,
          "unlisted syscall getpriority denied by default (errno=%d)",
          probe.getpriority_errno);

    result->exec_inherited = check_exec_inheritance(&policy);
    result->cases_total++;
    if (result->exec_inherited) {
        result->cases_passed++;
    }
    CHECK(result->exec_inherited, "filter inherited across execve");

    WuBuOSSeccompPolicy deny_wins_policy;
    rc = wubu_os_seccomp_build_default(&deny_wins_policy);
    if (rc == WUBU_OS_SECCOMP_OK) {
        (void)wubu_os_seccomp_allow_name(&deny_wins_policy, "ptrace");
    }
    ProbeResult deny_probe;
    memset(&deny_probe, 0, sizeof(deny_probe));
    rc = run_confined_probe(&deny_wins_policy, &deny_probe);
    result->deny_wins =
        (result->deny_before_allow && rc == 0 &&
         deny_probe.install_rc == WUBU_OS_SECCOMP_OK &&
         denied_errno(deny_probe.ptrace_errno));
    result->cases_total++;
    if (result->deny_wins) {
        result->cases_passed++;
    }
    CHECK(result->deny_wins, "deny wins over explicit allow of ptrace (errno=%d)",
          deny_probe.ptrace_errno);

    WuBuOSSeccompCfg minimal_cfg;
    memset(&minimal_cfg, 0, sizeof(minimal_cfg));
    minimal_cfg.max_allow = 8u;
    minimal_cfg.max_deny = 4u;
    minimal_cfg.default_action = WUBU_OS_SECCOMP_ACTION_ERRNO;
    minimal_cfg.deny_errno = (uint32_t)EPERM;
    minimal_cfg.deny_wins = true;
    WuBuOSSeccompPolicy minimal;
    rc = wubu_os_seccomp_init(&minimal, &minimal_cfg);
    if (rc == WUBU_OS_SECCOMP_OK) {
        (void)wubu_os_seccomp_allow_name(&minimal, "write");
        (void)wubu_os_seccomp_allow_name(&minimal, "exit_group");
        (void)wubu_os_seccomp_allow_name(&minimal, "getpid");
    }
    ProbeResult minimal_probe;
    memset(&minimal_probe, 0, sizeof(minimal_probe));
    rc = (rc == WUBU_OS_SECCOMP_OK)
             ? run_minimal_probe(&minimal, &minimal_probe)
             : -1;
    result->config_driven_minimal =
        (rc == 0 && minimal_probe.install_rc == WUBU_OS_SECCOMP_OK &&
         minimal_probe.getpid_ok == 1 &&
         minimal_probe.getcwd_errno == EPERM &&
         minimal_probe.ptrace_errno == EPERM);
    result->cases_total++;
    if (result->config_driven_minimal) {
        result->cases_passed++;
    }
    CHECK(result->config_driven_minimal,
          "caller-built minimal policy enforces its own surface "
          "(install=%d getpid=%d getcwd_errno=%d ptrace_errno=%d)",
          minimal_probe.install_rc, minimal_probe.getpid_ok,
          minimal_probe.getcwd_errno, minimal_probe.ptrace_errno);

    struct sock_filter tiny[1];
    WuBuOSSeccompProgram tiny_program;
    rc = wubu_os_seccomp_compile(&policy, tiny, 1u, &tiny_program);
    result->compile_bounds =
        (rc == WUBU_OS_SECCOMP_EFULL &&
         wubu_os_seccomp_compile(NULL, instructions,
                                 WUBU_OS_SECCOMP_MAX_PROG, &program) == WUBU_OS_SECCOMP_EINVAL);
    result->cases_total++;
    if (result->compile_bounds) {
        result->cases_passed++;
    }
    CHECK(result->compile_bounds, "compile bounds and NULL fail closed (rc=%d)", rc);

    WuBuOSSeccompCfg bad_cfg;
    memset(&bad_cfg, 0, sizeof(bad_cfg));
    bad_cfg.max_allow = WUBU_OS_SECCOMP_MAX_ALLOW + 1u;
    WuBuOSSeccompPolicy bad_policy;
    uint32_t nr_out = 0u;
    bool config_validation =
        (wubu_os_seccomp_init(NULL, NULL) == WUBU_OS_SECCOMP_EINVAL) &&
        (wubu_os_seccomp_init(&bad_policy, &bad_cfg) == WUBU_OS_SECCOMP_EINVAL) &&
        (wubu_os_seccomp_name_to_nr("ptrace", &nr_out) == WUBU_OS_SECCOMP_OK &&
         nr_out == (uint32_t)SYS_ptrace) &&
        (wubu_os_seccomp_name_to_nr("no_such_syscall_xyz", &nr_out) ==
         WUBU_OS_SECCOMP_EINVAL) &&
        (wubu_os_seccomp_name_to_nr("39", &nr_out) == WUBU_OS_SECCOMP_OK &&
         nr_out == 39u);
    result->config_validation = config_validation;
    result->cases_total++;
    if (config_validation) {
        result->cases_passed++;
    }
    CHECK(config_validation, "config validation and name lookup");

    return 0;
}

static double pass_pct(const ContractResult *result)
{
    if (result->cases_total == 0u) {
        return 0.0;
    }
    return 100.0 * (double)result->cases_passed / (double)result->cases_total;
}

static void emit_gate_json(FILE *out, const ContractResult *r)
{
    bool passed = (g_fail == 0 && r->cases_total > 0u &&
                   r->cases_passed == r->cases_total &&
                   r->denied_accept_count == 0u &&
                   r->seccomp_available && r->filter_installed &&
                   r->default_action_deny && r->arch_guard_present &&
                   r->x32_guard_present && r->deny_wins &&
                   r->allow_baseline_ok && r->fork_ok && r->file_io_ok &&
                   r->exec_inherited && r->default_deny_unlisted &&
                   r->config_driven_minimal && r->compile_bounds &&
                   r->config_validation);
    fprintf(out, "{\"schema\":\"wubu.os_seccomp_gate\","
                 "\"metrics\":{"
                 "\"contract_cases_total\":%u,"
                 "\"contract_cases_passed\":%u,"
                 "\"contract_cases_passed_pct\":%.2f,"
                 "\"denied_accept_count\":%u,"
                 "\"seccomp_available\":%s,"
                 "\"filter_installed\":%s,"
                 "\"seccomp_mode\":%d,"
                 "\"seccomp_filters\":%d,"
                 "\"allow_rules\":%u,"
                 "\"deny_rules\":%u,"
                 "\"program_length\":%u,"
                 "\"kernel_arch\":%u,"
                 "\"ptrace_errno\":%d,"
                 "\"pvm_readv_errno\":%d,"
                 "\"pvm_writev_errno\":%d,"
                 "\"bpf_errno\":%d,"
                 "\"mount_errno\":%d,"
                 "\"umount2_errno\":%d,"
                 "\"unshare_errno\":%d,"
                 "\"setns_errno\":%d,"
                 "\"clone_ns_errno\":%d,"
                 "\"io_uring_setup_errno\":%d,"
                 "\"io_uring_enter_errno\":%d,"
                 "\"io_uring_register_errno\":%d,"
                 "\"getpriority_errno\":%d"
                 "},\"fixtures\":{"
                 "\"seccomp_available\":%s,"
                 "\"filter_installed\":%s,"
                 "\"default_action_deny\":%s,"
                 "\"arch_guard\":%s,"
                 "\"x32_guard\":%s,"
                 "\"deny_wins\":%s,"
                 "\"allow_baseline\":%s,"
                 "\"fork_allowed\":%s,"
                 "\"file_io_allowed\":%s,"
                 "\"exec_inherited\":%s,"
                 "\"default_deny_unlisted\":%s,"
                 "\"config_driven_minimal\":%s,"
                 "\"compile_bounds\":%s,"
                 "\"config_validation\":%s"
                 "},\"passed\":%s}\n",
            r->cases_total, r->cases_passed, pass_pct(r),
            r->denied_accept_count,
            r->seccomp_available ? "true" : "false",
            r->filter_installed ? "true" : "false",
            r->seccomp_mode, r->seccomp_filters,
            r->allow_rules, r->deny_rules, r->program_length, r->kernel_arch,
            r->ptrace_errno, r->pvm_readv_errno, r->pvm_writev_errno,
            r->bpf_errno, r->mount_errno, r->umount2_errno,
            r->unshare_errno, r->setns_errno, r->clone_ns_errno,
            r->io_uring_setup_errno, r->io_uring_enter_errno,
            r->io_uring_register_errno, r->getpriority_errno,
            r->seccomp_available ? "true" : "false",
            r->filter_installed ? "true" : "false",
            r->default_action_deny ? "true" : "false",
            r->arch_guard_present ? "true" : "false",
            r->x32_guard_present ? "true" : "false",
            r->deny_wins ? "true" : "false",
            r->allow_baseline_ok ? "true" : "false",
            r->fork_ok ? "true" : "false",
            r->file_io_ok ? "true" : "false",
            r->exec_inherited ? "true" : "false",
            r->default_deny_unlisted ? "true" : "false",
            r->config_driven_minimal ? "true" : "false",
            r->compile_bounds ? "true" : "false",
            r->config_validation ? "true" : "false",
            passed ? "true" : "false");
}

int main(int argc, char **argv)
{
    bool gate = false;
    const char *json_out = NULL;

    for (int index = 1; index < argc; index++) {
        if (strcmp(argv[index], "--gate") == 0) {
            gate = true;
        } else if (strcmp(argv[index], "--json-out") == 0 && index + 1 < argc) {
            json_out = argv[++index];
        } else {
            fprintf(stderr, "usage: %s [--gate] [--json-out PATH]\n", argv[0]);
            return 2;
        }
    }

    ContractResult result;
    run_contract(&result);

    if (gate) {
        printf("WUBU_OS_SECCOMP_GATE_JSON ");
        emit_gate_json(stdout, &result);
    }
    if (json_out) {
        FILE *handle = fopen(json_out, "w");
        if (handle) {
            emit_gate_json(handle, &result);
            fclose(handle);
        } else {
            fprintf(stderr, "FAIL: cannot write %s\n", json_out);
            g_fail++;
        }
    }

    printf("\nwubuos seccomp contract tests: %d passed, %d failed "
           "(cases %u/%u, seccomp_mode=%d filters=%d, allow=%u deny=%u)\n",
           g_pass, g_fail, result.cases_passed, result.cases_total,
           result.seccomp_mode, result.seccomp_filters,
           result.allow_rules, result.deny_rules);

    if (!result.seccomp_available) {
        fprintf(stderr, "FAIL: seccomp is not available on this host\n");
        return 1;
    }
    return (g_fail == 0 && result.cases_passed == result.cases_total) ? 0 : 1;
}
