/*
 * wubu_os_shell_reap.c -- child rusage, process-group signalling and orphan reaping
 *
 * Leaf of the wubu_os_shell session manager; cross-leaf contracts
 * live in wubu_os_shell_internal.h.
 */
#include "wubu_os_shell_internal.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* Process execution + orphan reaping                                        */
/* ------------------------------------------------------------------------- */

uint64_t shell_rusage_cpu_us(const struct rusage *ru)
{
    uint64_t sec = (uint64_t)ru->ru_utime.tv_sec + (uint64_t)ru->ru_stime.tv_sec;
    uint64_t usec = (uint64_t)ru->ru_utime.tv_usec + (uint64_t)ru->ru_stime.tv_usec;
    return sec * 1000000ull + usec;
}

/* Signal the command process group.  When a process-group confinement table
 * is attached, the signal is checked and routed through the module so a denied
 * request never reaches kill(2). */
void shell_signal_group(WuBuOSShellSession *s, pid_t pgid, int sig)
{
    if (pgid <= 0) return;
    if (s->proc_group) {
        WuBuOSProcGroupDecision decision;
        (void)wubu_os_proc_group_killpg(s->proc_group, s->proc_group_task_id,
                                        (int32_t)pgid, sig, &decision);
        return;
    }
    (void)kill(-pgid, sig);
}

/* Kill the whole process group and reap every descendant reparented to us. */
uint64_t shell_reap_group(WuBuOSShellSession *s, pid_t pgid,
                                 pid_t direct_pid, bool *leftover)
{
    uint64_t reaped = 0u;

    for (int attempt = 0; attempt < 400; attempt++) {
        if (pgid > 0) shell_signal_group(s, pgid, SIGKILL);
        bool any = false;
        for (;;) {
            int st = 0;
            pid_t w = waitpid(-1, &st, WNOHANG);
            if (w > 0) {
                if (w != direct_pid) reaped++;
                any = true;
                continue;
            }
            if (w < 0 && errno == EINTR) continue;
            break;
        }
        bool group_alive = false;
        if (pgid > 0) {
            if (kill(-pgid, 0) == 0 || errno == EPERM) {
                /* If only zombies remain, waitpid drains them next loop. */
                group_alive = true;
            }
        }
        if (!group_alive && !any) break;
        shell_sleep_us(2000u);
    }

    bool alive = (pgid > 0 && (kill(-pgid, 0) == 0 || errno == EPERM));
    if (leftover) *leftover = alive;
    return reaped;
}
