/*
 * wubu_os_shell_exec.c -- fork/exec of one validated command
 *
 * Leaf of the wubu_os_shell session manager; cross-leaf contracts
 * live in wubu_os_shell_internal.h.
 */
#include "wubu_os_shell_internal.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

int shell_exec_command(WuBuOSShellSession *s, const char *cmd,
                              WuBuOSShellResult *out, int interp_fd)
{
    uint64_t t0 = shell_now_us();
    struct rusage ru0;
    memset(&ru0, 0, sizeof(ru0));
    (void)getrusage(RUSAGE_CHILDREN, &ru0);

    if (interp_fd < 0) return WUBU_OS_SHELL_EDENIED;
    if (shell_effective_policy(s) == NULL || !s->exec_path_ready) {
        (void)close(interp_fd);
        return WUBU_OS_SHELL_EDENIED;
    }

    int pfd[2];
    if (pipe(pfd) != 0) {
        (void)close(interp_fd);
        return WUBU_OS_SHELL_ESTATE;
    }

    char env_path[WUBU_OS_SHELL_PATH_MAX + 8u];
    char env_home[WUBU_OS_SHELL_PATH_MAX + 8u];
    char env_tmp[WUBU_OS_SHELL_PATH_MAX + 8u];
    char env_lang[] = "LANG=C";
    if ((!s->cfg.allow_unconfined_exec || s->exec_allow != NULL) &&
        s->exec_path_ready) {
        snprintf(env_path, sizeof(env_path), "PATH=%s", s->exec_path_dir);
    } else {
        /* Only the explicit legacy compatibility mode (allow_unconfined_exec)
         * reaches this branch; it is documented as not confined. */
        snprintf(env_path, sizeof(env_path), "PATH=/usr/local/bin:/usr/bin:/bin");
    }
    snprintf(env_home, sizeof(env_home), "HOME=%s", s->root_real);
    snprintf(env_tmp, sizeof(env_tmp), "TMPDIR=%s", s->root_real);
    char *const envp[] = { env_path, env_home, env_tmp, env_lang, NULL };

    pid_t pid = fork();
    if (pid < 0) {
        (void)close(interp_fd);
        close(pfd[0]);
        close(pfd[1]);
        return WUBU_OS_SHELL_ESTATE;
    }
    if (pid == 0) {
        (void)setpgid(0, 0);
        (void)prctl(PR_SET_PDEATHSIG, SIGKILL);
        if (getppid() == 1) _exit(127);
        close(pfd[0]);
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            (void)dup2(devnull, STDIN_FILENO);
            if (devnull > STDERR_FILENO) close(devnull);
        }
        (void)dup2(pfd[1], STDOUT_FILENO);
        (void)dup2(pfd[1], STDERR_FILENO);
        if (pfd[1] > STDERR_FILENO) close(pfd[1]);

        struct rlimit rl;
        rl.rlim_cur = rl.rlim_max = (rlim_t)s->cfg.max_rss_kb * 1024u;
        (void)setrlimit(RLIMIT_AS, &rl);
        rl.rlim_cur = rl.rlim_max = (rlim_t)s->cfg.max_cpu_seconds;
        (void)setrlimit(RLIMIT_CPU, &rl);
        rl.rlim_cur = rl.rlim_max = (rlim_t)s->cfg.max_procs;
        (void)setrlimit(RLIMIT_NPROC, &rl);
        rl.rlim_cur = rl.rlim_max = 0;
        (void)setrlimit(RLIMIT_CORE, &rl);

        if (chdir(s->cwd_abs) != 0) _exit(126);
        if (s->landlock_domain) {
            WuBuOSLandlockReport lrep;
            if (wubu_os_landlock_enforce(s->landlock_domain, &lrep) !=
                WUBU_OS_LANDLOCK_OK) {
                _exit(126);
            }
        }
        if (s->seccomp_policy &&
            wubu_os_seccomp_install(s->seccomp_policy) != WUBU_OS_SECCOMP_OK) {
            _exit(126);
        }
        char *const argv[] = { (char *)s->cfg.exec_interpreter,
                               (char *)"-c", (char *)cmd, NULL };
        (void)fcntl(interp_fd, F_SETFD, 0);
        fexecve(interp_fd, argv, envp);
        _exit(127);
    }

    (void)close(interp_fd);
    (void)setpgid(pid, pid);
    close(pfd[1]);

    pid_t pgid = pid;
    if (s->proc_group) {
        if (wubu_os_proc_group_enroll_task(s->proc_group,
                                           s->proc_group_task_id,
                                           (int32_t)pgid) !=
            WUBU_OS_PROC_GROUP_OK) {
            (void)kill(-pgid, SIGKILL);
            (void)waitpid(pid, NULL, 0);
            close(pfd[0]);
            return WUBU_OS_SHELL_ESTATE;
        }
    }
    char *capture = (char *)malloc(s->cfg.max_output_bytes);
    if (!capture) {
        shell_signal_group(s, pgid, SIGKILL);
        (void)waitpid(pid, NULL, 0);
        close(pfd[0]);
        if (s->proc_group) {
            (void)wubu_os_proc_group_release_task(s->proc_group,
                                                  s->proc_group_task_id);
        }
        return WUBU_OS_SHELL_ESTATE;
    }
    size_t cap = s->cfg.max_output_bytes;
    size_t cap_bytes = 0u;
    bool truncated = false;
    bool pipe_open = true;
    bool shell_done = false;
    int wstatus = 0;
    bool timed_out = false;
    bool cancelled = false;
    bool killed = false;
    uint64_t deadline = t0 + (uint64_t)s->cfg.timeout_ms * 1000ull;
    uint64_t drain_deadline = 0u;

    while (!shell_done || pipe_open) {
        if (!shell_done) {
            pid_t w = waitpid(pid, &wstatus, WNOHANG);
            if (w == pid) {
                shell_done = true;
                if (!killed) {
                    /* Owner exited: terminate background descendants so the
                     * output pipe closes and no orphan survives the command. */
                    shell_signal_group(s, pgid, SIGKILL);
                    killed = true;
                }
                drain_deadline = shell_now_us() + 500000ull;
            }
        }
        if (!shell_done) {
            if (__atomic_load_n(&s->cancel_requested, __ATOMIC_RELAXED)) {
                cancelled = true;
                if (!killed) {
                    shell_signal_group(s, pgid, SIGKILL);
                    killed = true;
                    drain_deadline = shell_now_us() + 500000ull;
                }
            } else if (shell_now_us() >= deadline) {
                timed_out = true;
                if (!killed) {
                    shell_signal_group(s, pgid, SIGKILL);
                    killed = true;
                    drain_deadline = shell_now_us() + 500000ull;
                }
            }
        }
        if (shell_done && pipe_open && drain_deadline != 0u &&
            shell_now_us() >= drain_deadline) {
            /* A descendant that escaped its process group still holds the
             * write end; stop draining rather than block the turn forever. */
            pipe_open = false;
        }
        if (pipe_open) {
            struct pollfd pfd_poll;
            pfd_poll.fd = pfd[0];
            pfd_poll.events = POLLIN;
            pfd_poll.revents = 0;
            int pr = poll(&pfd_poll, 1, (int)s->cfg.poll_slice_ms);
            if (pr > 0 && (pfd_poll.revents & (POLLIN | POLLHUP))) {
                char chunk[4096];
                ssize_t n = read(pfd[0], chunk, sizeof(chunk));
                if (n > 0) {
                    size_t take = (size_t)n;
                    if (cap_bytes + take > cap) {
                        take = cap - cap_bytes;
                        truncated = true;
                    }
                    if (take > 0u) {
                        memcpy(capture + cap_bytes, chunk, take);
                        cap_bytes += take;
                    }
                    if ((size_t)n > take) truncated = true;
                } else if (n == 0) {
                    pipe_open = false;
                } else if (errno != EINTR && errno != EAGAIN) {
                    pipe_open = false;
                }
            }
        } else if (!shell_done) {
            shell_sleep_us(1000u);
        }
        if (timed_out || cancelled) {
            /* Drain whatever is left, but bound the post-kill wait. */
            if (!shell_done) {
                pid_t w = waitpid(pid, &wstatus, WNOHANG);
                if (w == pid) shell_done = true;
            }
            if (!pipe_open || shell_done) {
                if (pipe_open) {
                    /* close read end after we stopped caring */
                    pipe_open = false;
                }
            }
        }
    }
    if (!shell_done) {
        (void)waitpid(pid, &wstatus, 0);
    }
    close(pfd[0]);

    bool leftover = false;
    uint64_t orphans = shell_reap_group(s, pgid, pid, &leftover);
    if (s->proc_group) {
        (void)wubu_os_proc_group_release_task(s->proc_group,
                                              s->proc_group_task_id);
    }
    s->stats.orphan_reaped += orphans;
    if (leftover) s->stats.orphan_process_count++;

    struct rusage ru1;
    memset(&ru1, 0, sizeof(ru1));
    (void)getrusage(RUSAGE_CHILDREN, &ru1);
    uint64_t cpu_us = shell_rusage_cpu_us(&ru1) - shell_rusage_cpu_us(&ru0);

    int exit_code = 0;
    int term_signal = 0;
    if (WIFEXITED(wstatus)) {
        exit_code = WEXITSTATUS(wstatus);
    } else if (WIFSIGNALED(wstatus)) {
        term_signal = WTERMSIG(wstatus);
        exit_code = 128 + term_signal;
    }
    if (timed_out) exit_code = 124;
    if (cancelled) exit_code = 130;

    out->timed_out = timed_out;
    out->cancelled = cancelled;
    out->exit_code = exit_code;
    out->term_signal = term_signal;
    out->background = false;
    out->output_bytes = (uint32_t)cap_bytes;
    out->output_truncated = truncated;
    out->duration_us = shell_now_us() - t0;
    out->cpu_us = cpu_us;
    out->max_rss_kb = (uint64_t)ru1.ru_maxrss;
    out->orphan_reaped = orphans;
    size_t preview = cap_bytes;
    if (preview >= sizeof(out->output)) preview = sizeof(out->output) - 1u;
    memcpy(out->output, capture, preview);
    out->output[preview] = '\0';

    /* Complete artifact capture (bounded by max_output_bytes). */
    char artifact[WUBU_OS_SHELL_PATH_MAX];
    char leaf[64];
    snprintf(leaf, sizeof(leaf), "%llu.out", (unsigned long long)(s->seq + 1u));
    if (shell_join_path(artifact, sizeof(artifact), s->artifact_dir, leaf)) {
        int afd = open(artifact, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (afd >= 0) {
            if (cap_bytes > 0u) (void)shell_write_all(afd, capture, cap_bytes);
            close(afd);
            snprintf(out->artifact_path, sizeof(out->artifact_path), "%s", artifact);
        } else {
            out->artifact_path[0] = '\0';
        }
    } else {
        out->artifact_path[0] = '\0';
    }
    free(capture);
    return WUBU_OS_SHELL_OK;
}
