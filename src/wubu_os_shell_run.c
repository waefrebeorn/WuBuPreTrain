/*
 * wubu_os_shell_run.c -- session run, journal replay, stats and policy naming
 *
 * Leaf of the wubu_os_shell session manager; cross-leaf contracts
 * live in wubu_os_shell_internal.h.
 */
#include "wubu_os_shell_internal.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

int wubu_os_shell_session_run(WuBuOSShellSession *session, const char *command,
                              WuBuOSShellResult *out)
{
    if (!session || !command || !out) return WUBU_OS_SHELL_EINVAL;
    if (!session->ready) return WUBU_OS_SHELL_ESTATE;
    memset(out, 0, sizeof(*out));
    __atomic_store_n(&session->cancel_requested, 0, __ATOMIC_RELAXED);

    if (session->seq >= session->cfg.max_commands) {
        out->denied = true;
        out->policy = WUBU_OS_SHELL_POLICY_DENY;
        return WUBU_OS_SHELL_EFULL;
    }

    char redacted[WUBU_OS_SHELL_CMD_MAX];
    shell_redact_command(command, redacted, sizeof(redacted));

    ShellPolicyVerdict verdict;
    shell_policy_eval(session, command, &verdict);

    ShellTelemetry tmpl;
    memset(&tmpl, 0, sizeof(tmpl));
    tmpl.action = "exec";
    tmpl.cmd_redacted = redacted;
    tmpl.cpu_us = 0u;
    tmpl.max_rss_kb = 0u;
    tmpl.output_bytes = 0u;

    if (verdict.denied) {
        out->policy = WUBU_OS_SHELL_POLICY_DENY;
        out->denied = true;
        out->escape_attempt = verdict.escape;
        out->exit_code = 126;
        out->duration_us = 0u;
        tmpl.action = verdict.escape ? "deny_escape" : "deny_policy";
        uint64_t seq = 0u;
        int crc = shell_commit_action(session, session->cwd_rel, redacted, WUBU_OS_SHELL_POLICY_DENY,
                                      verdict.escape, 126, 0, false, false, 0u,
                                      &tmpl, &seq);
        out->seq = seq;
        session->stats.commands++;
        session->stats.denied++;
        session->stats.exec_denied++;
        if (verdict.escape) session->stats.sandbox_escapes++;
        return (crc == WUBU_OS_SHELL_OK) ? WUBU_OS_SHELL_EDENIED : crc;
    }

    /* Persistent `cd` builtin (single segment, no compound operators). */
    ShellTokens tokens;
    shell_tokenize(command, &tokens);
    bool is_cd = false;
    if (tokens.count >= 1u && tokens.kind[0] == SHELL_TOK_WORD &&
        strcmp(tokens.word[0], "cd") == 0 && !tokens.has_compound &&
        !tokens.has_background && !tokens.has_redirect && tokens.count <= 2u) {
        is_cd = true;
    }

    if (is_cd) {
        const char *target = (tokens.count == 2u) ? tokens.word[1] : ".";
        char resolved[PATH_MAX];
        char normalized[WUBU_OS_SHELL_PATH_MAX];
        bool escape = false;
        if (strcmp(target, "-") == 0 || target[0] == '~' ||
            !shell_lexical_join(session->cwd_abs, target, normalized,
                                sizeof(normalized)) ||
            !shell_path_within(session->root_real, normalized) ||
            shell_path_within(session->state_real, normalized)) {
            escape = true;
        }
        if (!escape && realpath(normalized, resolved) != NULL) {
            if (strlen(resolved) >= sizeof(normalized) ||
                !shell_path_within(session->root_real, resolved) ||
                shell_path_within(session->state_real, resolved)) {
                escape = true;
            } else {
                memcpy(normalized, resolved, strlen(resolved) + 1u);
            }
        }
        if (escape) {
            out->policy = WUBU_OS_SHELL_POLICY_DENY;
            out->denied = true;
            out->escape_attempt = true;
            out->exit_code = 126;
            tmpl.action = "deny_escape";
            uint64_t seq = 0u;
            int crc = shell_commit_action(session, session->cwd_rel, redacted, WUBU_OS_SHELL_POLICY_DENY,
                                          true, 126, 0, false, false, 0u, &tmpl,
                                          &seq);
            out->seq = seq;
            session->stats.commands++;
            session->stats.denied++;
            session->stats.sandbox_escapes++;
            return (crc == WUBU_OS_SHELL_OK) ? WUBU_OS_SHELL_EDENIED : crc;
        }
        const char *rel = normalized + strlen(session->root_real);
        if (rel[0] == '/') rel++;
        char newcwd[WUBU_OS_SHELL_PATH_MAX];
        snprintf(newcwd, sizeof(newcwd), "%s", rel[0] ? rel : ".");
        uint64_t seq = 0u;
        tmpl.action = "cd";
        int crc = shell_commit_action(session, newcwd, redacted, WUBU_OS_SHELL_POLICY_ALLOW, false, 0, 0,
                                      false, false, 0u, &tmpl, &seq);
        if (crc != WUBU_OS_SHELL_OK) return crc;
        snprintf(session->cwd_rel, sizeof(session->cwd_rel), "%s", newcwd);
        int rc2 = shell_cwd_abs_from_rel(session);
        if (rc2 != WUBU_OS_SHELL_OK) return rc2;
        out->seq = seq;
        out->policy = WUBU_OS_SHELL_POLICY_ALLOW;
        out->exit_code = 0;
        out->duration_us = 0u;
        session->stats.commands++;
        session->stats.allowed++;
        return WUBU_OS_SHELL_OK;
    }

    /* Every launch is authorized by the exec-allow module.  An attached
     * policy governs command-position paths and the interpreter.  Without an
     * attached policy the implicit single-entry interpreter view is still an
     * allowlist; when neither exists the launch fails closed. */
    WuBuOSExecAllow *policy = shell_effective_policy(session);
    char exec_reason[128];
    exec_reason[0] = '\0';
    bool exec_ok = true;
    if (policy == NULL) {
        exec_ok = false;
        snprintf(exec_reason, sizeof(exec_reason),
                 "no executable allow policy (fail closed)");
    }
    if (exec_ok &&
        !shell_exec_allow_validate(session, policy, command, exec_reason,
                                   sizeof(exec_reason))) {
        exec_ok = false;
    }
    if (exec_ok && !session->exec_path_ready) {
        exec_ok = false;
        snprintf(exec_reason, sizeof(exec_reason),
                 "exec allow path view unavailable");
    }
    int interp_fd = -1;
    WuBuOSExecAllowDecision idec;
    if (exec_ok) {
        const char *interp = (policy == &session->implicit_exec)
            ? session->implicit_interpreter : session->cfg.exec_interpreter;
        int irc = wubu_os_exec_allow_authorize_fd(policy, interp, &idec,
                                                  &interp_fd);
        if (irc != WUBU_OS_EXEC_ALLOW_OK) {
            exec_ok = false;
            snprintf(exec_reason, sizeof(exec_reason),
                     "interpreter not allowed: %.80s", idec.reason);
        }
    }
    if (!exec_ok) {
        out->policy = WUBU_OS_SHELL_POLICY_DENY;
        out->denied = true;
        out->escape_attempt = false;
        out->exit_code = 126;
        out->duration_us = 0u;
        tmpl.action = "deny_exec_allow";
        uint64_t seq = 0u;
        int crc = shell_commit_action(session, session->cwd_rel, redacted, WUBU_OS_SHELL_POLICY_DENY,
                                      false, 126, 0, false, false, 0u, &tmpl,
                                      &seq);
        out->seq = seq;
        session->stats.commands++;
        session->stats.denied++;
        session->stats.exec_denied++;
        return (crc == WUBU_OS_SHELL_OK) ? WUBU_OS_SHELL_EDENIED : crc;
    }

    /* Execute the validated command through the authorized interpreter fd. */
    int exec_rc = shell_exec_command(session, command, out, interp_fd);
    if (exec_rc != WUBU_OS_SHELL_OK) return exec_rc;

    out->policy = WUBU_OS_SHELL_POLICY_ALLOW;
    out->denied = false;
    out->escape_attempt = false;
    out->seq = session->seq + 1u;
    session->stats.commands++;
    session->stats.allowed++;
    session->stats.output_bytes += out->output_bytes;
    session->stats.cpu_us += out->cpu_us;
    if (out->max_rss_kb > session->stats.max_rss_kb) {
        session->stats.max_rss_kb = out->max_rss_kb;
    }
    if (out->timed_out) session->stats.timeouts++;
    if (out->cancelled) session->stats.cancellations++;

    tmpl.action = out->timed_out ? "timeout" : (out->cancelled ? "cancel" : "exec");
    tmpl.cpu_us = out->cpu_us;
    tmpl.max_rss_kb = out->max_rss_kb;
    tmpl.output_bytes = out->output_bytes;
    int crc = shell_commit_action(session, session->cwd_rel, redacted, WUBU_OS_SHELL_POLICY_ALLOW, false,
                                  out->exit_code, out->term_signal,
                                  out->timed_out, out->cancelled,
                                  out->duration_us, &tmpl, &out->seq);
    if (crc != WUBU_OS_SHELL_OK) return crc;
    if (out->timed_out) return WUBU_OS_SHELL_ETIMEOUT;
    if (out->cancelled) return WUBU_OS_SHELL_ECANCEL;
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_session_replay(const WuBuOSShellSession *session,
                                 WuBuOSShellReplayReport *out)
{
    if (!session || !out) return WUBU_OS_SHELL_EINVAL;
    memset(out, 0, sizeof(*out));
    uint64_t seed = shell_state_seed(session->cfg.session_id, session->root_real);
    ShellScanReport scan;
    int rc = shell_scan_journal(session->journal_path, seed, &scan);
    if (rc != WUBU_OS_SHELL_OK) return rc;
    out->records = scan.records;
    out->last_seq = scan.last_seq;
    out->state_hash = scan.state_hash;
    out->torn_tail_bytes = scan.torn_bytes;
    out->corruption_detected = scan.corruption;
    snprintf(out->cwd_rel, sizeof(out->cwd_rel), "%s", scan.cwd);
    if (scan.corruption) {
        out->ok = false;
        out->mismatches = 1u;
        return WUBU_OS_SHELL_ECORRUPT;
    }
    out->ok = (scan.last_seq == session->seq) &&
              (scan.state_hash == session->state_hash) &&
              (strcmp(scan.cwd, session->cwd_rel) == 0);
    out->mismatches = out->ok ? 0u : 1u;
    return WUBU_OS_SHELL_OK;
}

void wubu_os_shell_stats(const WuBuOSShellSession *session, WuBuOSShellStats *out)
{
    if (!session || !out) return;
    *out = session->stats;
    out->journal_records = session->journal_records;
    out->journal_bytes = session->journal_bytes;
    out->telemetry_events = session->telemetry_events;
    out->telemetry_bytes = session->telemetry_bytes;
    out->state_hash = session->state_hash;
}

const WuBuOSShellStats *wubu_os_shell_session_stats(
    const WuBuOSShellSession *session)
{
    return session ? &session->stats : NULL;
}

uint64_t wubu_os_shell_session_seq(const WuBuOSShellSession *session)
{
    return session ? session->seq : 0u;
}

const char *wubu_os_shell_session_dir(const WuBuOSShellSession *session)
{
    return session ? session->session_dir : NULL;
}

const char *wubu_os_shell_session_cwd_rel(const WuBuOSShellSession *session)
{
    return session ? session->cwd_rel : NULL;
}

const char *wubu_os_shell_session_artifact_dir(
    const WuBuOSShellSession *session)
{
    return session ? session->artifact_dir : NULL;
}

const char *wubu_os_shell_session_journal_path(
    const WuBuOSShellSession *session)
{
    return session ? session->journal_path : NULL;
}

const char *wubu_os_shell_session_telemetry_path(
    const WuBuOSShellSession *session)
{
    return session ? session->telemetry_path : NULL;
}

const char *wubu_os_shell_session_exec_path_dir(
    const WuBuOSShellSession *session)
{
    return session ? session->exec_path_dir : NULL;
}

bool wubu_os_shell_session_exec_path_ready(
    const WuBuOSShellSession *session)
{
    return session ? session->exec_path_ready : false;
}

uint32_t wubu_os_shell_session_recover_rolled_back(
    const WuBuOSShellSession *session)
{
    return session ? session->recover_rolled_back : 0u;
}

uint64_t wubu_os_shell_session_recover_torn_bytes(
    const WuBuOSShellSession *session)
{
    return session ? session->recover_torn_bytes : 0u;
}

const char *wubu_os_shell_policy_name(WuBuOSShellPolicy policy)
{
    return (policy == WUBU_OS_SHELL_POLICY_ALLOW) ? "allow" : "deny";
}
