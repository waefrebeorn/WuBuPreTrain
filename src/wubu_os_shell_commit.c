/*
 * wubu_os_shell_commit.c -- record one action: journal + telemetry + stats
 *
 * Leaf of the wubu_os_shell session manager; cross-leaf contracts
 * live in wubu_os_shell_internal.h.
 */
#include "wubu_os_shell_internal.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* Record one action: journal + telemetry + stats                            */
/* ------------------------------------------------------------------------- */

int shell_commit_action(WuBuOSShellSession *s, const char *cwd_rel,
                        const char *cmd_redacted, WuBuOSShellPolicy policy,
                        bool escape, int exit_code, int term_signal,
                        bool timed_out, bool cancelled, uint64_t duration_us,
                        const ShellTelemetry *tmpl, uint64_t *out_seq)
{
    if (s->journal_records >= s->cfg.max_journal_records) {
        return WUBU_OS_SHELL_EFULL;
    }
    ShellRecord r;
    memset(&r, 0, sizeof(r));
    r.seq = s->seq + 1u;
    snprintf(r.cwd, sizeof(r.cwd), "%s", cwd_rel);
    snprintf(r.cmd, sizeof(r.cmd), "%s", cmd_redacted);
    r.policy = (int)policy;
    r.escape = escape ? 1 : 0;
    r.exit_code = exit_code;
    r.term_signal = term_signal;
    r.timed_out = timed_out ? 1 : 0;
    r.cancelled = cancelled ? 1 : 0;
    r.duration_us = duration_us;
    r.state_hash = shell_digest_record(s->state_hash, &r);

    char line[WUBU_OS_SHELL_LINE_MAX];
    int n = shell_record_build(&r, line, sizeof(line));
    if (n < 0) return WUBU_OS_SHELL_EFULL;
    if (!shell_write_all(s->journal_fd, line, (size_t)n)) {
        return WUBU_OS_SHELL_ESTATE;
    }
    if (s->cfg.journal_sync && fsync(s->journal_fd) != 0) {
        return WUBU_OS_SHELL_ESTATE;
    }
    s->seq = r.seq;
    s->state_hash = r.state_hash;
    s->journal_records++;
    s->journal_bytes += (uint64_t)n;
    s->stats.journal_records = s->journal_records;
    s->stats.journal_bytes = s->journal_bytes;
    s->stats.state_hash = s->state_hash;
    if (out_seq) *out_seq = r.seq;

    ShellTelemetry t = *tmpl;
    t.seq = r.seq;
    t.policy = policy == WUBU_OS_SHELL_POLICY_ALLOW ? "allow" : "deny";
    t.escape = escape;
    t.exit_code = exit_code;
    t.term_signal = term_signal;
    t.timed_out = timed_out;
    t.cancelled = cancelled;
    t.duration_us = duration_us;
    return shell_write_telemetry(s, &t);
}
