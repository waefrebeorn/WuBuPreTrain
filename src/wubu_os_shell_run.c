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

/* ------------------------------------------------------------------------- */
/* Pre-effect gates: taint + effect-bound approval                           */
/* ------------------------------------------------------------------------- */

static size_t shell_canonical_field_size(const char *s)
{
    return 4u + (s ? strlen(s) : 0u);
}

static uint8_t *shell_canonical_put(uint8_t *p, const char *s)
{
    size_t n = s ? strlen(s) : 0u;
    shell_put_u32_le(p, (uint32_t)n);
    if (n > 0u) memcpy(p + 4u, s, n);
    return p + 4u + n;
}

static size_t shell_taint_args_required(const WuBuOSShellSession *s,
                                        const char *command)
{
    return 4u + shell_canonical_field_size(command) +
           shell_canonical_field_size(s->cwd_abs) +
           shell_canonical_field_size(s->cfg.exec_interpreter) +
           shell_canonical_field_size(s->taint_task_id);
}

static void shell_taint_args_write(const WuBuOSShellSession *s,
                                   const char *command, uint8_t *buf)
{
    memcpy(buf, "WBSH", 4u);
    uint8_t *p = buf + 4u;
    p = shell_canonical_put(p, command);
    p = shell_canonical_put(p, s->cwd_abs);
    p = shell_canonical_put(p, s->cfg.exec_interpreter);
    p = shell_canonical_put(p, s->taint_task_id);
}

int wubu_os_shell_next_effect_id(const WuBuOSShellSession *session,
                                 char *buf, size_t cap)
{
    if (!session || !buf || cap == 0u) return WUBU_OS_SHELL_EINVAL;
    if (!session->ready) return WUBU_OS_SHELL_ESTATE;
    int n = snprintf(buf, cap, "shell-%llu",
                     (unsigned long long)(session->seq + 1u));
    if (n < 0 || (size_t)n >= cap) return WUBU_OS_SHELL_EFULL;
    if (session->taint_log &&
        (size_t)n > session->taint_log->cfg.max_effect_id_bytes) {
        return WUBU_OS_SHELL_ETAINT;
    }
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_serialize_taint_args(const WuBuOSShellSession *session,
                                       const char *command,
                                       void *buf, size_t cap, size_t *out_len)
{
    if (!session || !command) return WUBU_OS_SHELL_EINVAL;
    if (!session->ready) return WUBU_OS_SHELL_ESTATE;
    if (!session->taint_log) return WUBU_OS_SHELL_EINVAL;
    size_t need = shell_taint_args_required(session, command);
    if (out_len) *out_len = need;
    if (!buf || cap < need) return WUBU_OS_SHELL_EFULL;
    if (need > session->taint_log->cfg.max_args_bytes) {
        return WUBU_OS_SHELL_ETAINT;
    }
    shell_taint_args_write(session, command, (uint8_t *)buf);
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_build_effect(const WuBuOSShellSession *session,
                               const WuBuOSShellApprovalConfig *cfg,
                               const char *command,
                               WuBuOSApprovalEffect *out)
{
    if (!session || !cfg || !command || !out) return WUBU_OS_SHELL_EINVAL;
    if (!session->ready) return WUBU_OS_SHELL_ESTATE;
    if (cfg->effect_kind == 0u) return WUBU_OS_SHELL_EINVAL;

    memset(out, 0, sizeof(*out));
    out->kind = cfg->effect_kind;
    out->target_kind = cfg->target_kind;
    const char *interp = session->cfg.exec_interpreter;
    const char *base = strrchr(interp, '/');
    base = (base && base[1] != '\0') ? base + 1 : interp;
    if (base[0] == '\0') base = "shell";
    (void)snprintf(out->target, sizeof(out->target), "%.*s",
                   (int)(sizeof(out->target) - 1u), base);

    static const uint8_t magic[8] = {'W', 'B', 'S', 'H', 'E', 'F', 'F', 'X'};
    ShellSha256 ctx;
    shell_sha256_init(&ctx);
    shell_sha256_update(&ctx, magic, sizeof(magic));
    char lenbuf[4];
    const char *fields[4];
    fields[0] = command;
    fields[1] = session->cwd_abs;
    fields[2] = interp;
    fields[3] = session->taint_task_id;
    for (size_t i = 0u; i < 4u; i++) {
        size_t n = fields[i] ? strlen(fields[i]) : 0u;
        shell_put_u32_le((uint8_t *)lenbuf, (uint32_t)n);
        shell_sha256_update(&ctx, lenbuf, sizeof(lenbuf));
        shell_sha256_update(&ctx, fields[i], n);
    }
    shell_sha256_final(&ctx, out->payload_digest);
    uint64_t effect_id = 0u;
    for (size_t i = 0u; i < 8u; i++) {
        effect_id = (effect_id << 8) | (uint64_t)out->payload_digest[i];
    }
    out->effect_id = (effect_id == 0u) ? 1u : effect_id;
    return WUBU_OS_SHELL_OK;
}

static int shell_gate_deny(WuBuOSShellSession *s, WuBuOSShellResult *out,
                           ShellTelemetry *tmpl, const char *action, bool taint)
{
    out->policy = WUBU_OS_SHELL_POLICY_DENY;
    out->denied = true;
    out->escape_attempt = false;
    out->exit_code = 126;
    out->duration_us = 0u;
    tmpl->action = action;
    uint64_t seq = 0u;
    int crc = shell_commit_action(s, s->cwd_rel, tmpl->cmd_redacted,
                                  WUBU_OS_SHELL_POLICY_DENY, false,
                                  126, 0, false, false, 0u, tmpl, &seq);
    out->seq = seq;
    s->stats.commands++;
    s->stats.denied++;
    if (taint) {
        s->stats.taint_denied++;
    } else {
        s->stats.approval_denied++;
    }
    if (crc != WUBU_OS_SHELL_OK) return crc;
    return taint ? WUBU_OS_SHELL_ETAINT : WUBU_OS_SHELL_EAPPROVAL;
}

int shell_taint_precheck(WuBuOSShellSession *s, const char *command,
                         WuBuOSShellResult *out, ShellTelemetry *tmpl)
{
    char effect_id[64];
    if (wubu_os_shell_next_effect_id(s, effect_id, sizeof(effect_id)) !=
        WUBU_OS_SHELL_OK) {
        return shell_gate_deny(s, out, tmpl, "deny_taint", true);
    }
    size_t args_len = 0u;
    if (wubu_os_shell_serialize_taint_args(s, command, NULL, 0u, &args_len) !=
        WUBU_OS_SHELL_EFULL) {
        return shell_gate_deny(s, out, tmpl, "deny_taint", true);
    }
    uint8_t *args = (uint8_t *)malloc(args_len);
    if (!args) {
        return shell_gate_deny(s, out, tmpl, "deny_taint", true);
    }
    if (wubu_os_shell_serialize_taint_args(s, command, args, args_len,
                                           &args_len) != WUBU_OS_SHELL_OK) {
        free(args);
        return shell_gate_deny(s, out, tmpl, "deny_taint", true);
    }
    WuBuOSTaintEffect eff;
    memset(&eff, 0, sizeof(eff));
    eff.task_id = s->taint_task_id;
    eff.effect_id = effect_id;
    eff.effect_kind = WUBU_OS_SHELL_TAINT_EFFECT_KIND;
    eff.args = args;
    eff.args_len = args_len;

    WuBuOSTaintGateResult gres;
    int grc = wubu_os_taint_gate(s->taint_log, &eff, &gres);
    free(args);
    s->stats.taint_checked++;
    if (grc != WUBU_OS_OK || gres.decision != WUBU_OS_TAINT_DECISION_ALLOW) {
        return shell_gate_deny(s, out, tmpl, "deny_taint", true);
    }
    return WUBU_OS_SHELL_OK;
}

static bool shell_approval_cfg_matches(const WuBuOSShellApprovalConfig *ac,
                                       const WuBuOSApproval *ap)
{
    if (ac->require_approver &&
        strncmp(ap->approver, ac->approver, WUBU_OS_APPROVAL_NAME_MAX) != 0) {
        return false;
    }
    if (ac->require_policy_digest &&
        memcmp(ap->policy_digest, ac->policy_digest,
               WUBU_OS_APPROVAL_SHA256_BYTES) != 0) {
        return false;
    }
    if (ac->max_validity_window > 0u) {
        if (ap->expires_at <= ap->issued_at ||
            (ap->expires_at - ap->issued_at) > ac->max_validity_window) {
            return false;
        }
    }
    return true;
}

int shell_approval_precheck(WuBuOSShellSession *s, const char *command,
                            WuBuOSShellResult *out, ShellTelemetry *tmpl)
{
    const WuBuOSShellApprovalConfig *ac = &s->approval_cfg;
    if (!ac->classify) return WUBU_OS_SHELL_OK;
    if (!ac->classify(ac->classify_ctx, command, s->cwd_abs,
                      s->cfg.exec_interpreter)) {
        return WUBU_OS_SHELL_OK;
    }
    s->stats.approval_checked++;

    WuBuOSApprovalEffect eff;
    if (wubu_os_shell_build_effect(s, ac, command, &eff) != WUBU_OS_SHELL_OK) {
        return shell_gate_deny(s, out, tmpl, "deny_approval", false);
    }
    WuBuOSApproval approval;
    memset(&approval, 0, sizeof(approval));
    uint64_t now = 0u;
    int lrc = ac->lookup ? ac->lookup(ac->lookup_ctx, &eff, &approval, &now)
                         : -1;
    if (lrc != 0) {
        memset(&approval, 0, sizeof(approval));
    } else if (!wubu_os_approval_is_missing(&approval) &&
               !shell_approval_cfg_matches(ac, &approval)) {
        return shell_gate_deny(s, out, tmpl, "deny_approval", false);
    }

    WuBuOSApprovalDecision dec;
    memset(&dec, 0, sizeof(dec));
    int arc = wubu_os_approval_commit(s->approval_engine, &eff, &approval,
                                      now, NULL, NULL, &dec);
    if (arc != WUBU_OS_APPROVAL_OK) {
        return shell_gate_deny(s, out, tmpl, "deny_approval", false);
    }
    return WUBU_OS_SHELL_OK;
}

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

    /* Pre-effect gates: taint then effect-bound approval.  Both are opt-in;
     * with neither attached the historical path below is unchanged.  Any
     * denial closes the authorized interpreter fd and never launches. */
    if (session->taint_log) {
        int trc = shell_taint_precheck(session, command, out, &tmpl);
        if (trc != WUBU_OS_SHELL_OK) {
            (void)close(interp_fd);
            return trc;
        }
    }
    if (session->approval_engine) {
        int arc = shell_approval_precheck(session, command, out, &tmpl);
        if (arc != WUBU_OS_SHELL_OK) {
            (void)close(interp_fd);
            return arc;
        }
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
