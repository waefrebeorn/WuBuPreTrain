/*
 * wubu_os_shell_policy.c -- fail-closed capability, exec-allow and quoted-payload policy
 *
 * Leaf of the wubu_os_shell session manager; cross-leaf contracts
 * live in wubu_os_shell_internal.h.
 */
#include "wubu_os_shell_internal.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define SHELL_QUOTE_PAYLOAD_DEPTH_MAX 8u

void shell_policy_eval(const WuBuOSShellSession *s, const char *cmd,
                              ShellPolicyVerdict *v);

static bool shell_exec_allow_validate_code(const WuBuOSShellSession *s,
                                           const WuBuOSExecAllow *ea,
                                           const char *cmd, uint32_t depth,
                                           char *reason, size_t reason_cap);

/* Parse each quoted span as shell code and validate the payload against both
 * the session policy and the executable allow policy.  Treating quoted data
 * as code is intentionally fail-closed: a deferred builtin or interpreter
 * payload cannot hide a denied command or path inside quotes. */
static bool shell_validate_quoted_payloads(const WuBuOSShellSession *s,
                                           const WuBuOSExecAllow *ea,
                                           const char *cmd, uint32_t depth,
                                           char *reason, size_t reason_cap)
{
    size_t len = strlen(cmd);
    size_t i = 0u;
    while (i < len) {
        char c = cmd[i];
        if (c != '\'' && c != '"') {
            i++;
            continue;
        }
        char quote = c;
        size_t start = ++i;
        while (i < len && cmd[i] != quote) i++;
        if (i >= len) {
            snprintf(reason, reason_cap, "unterminated quote in command");
            return false;
        }
        size_t plen = i - start;
        i++;
        if (plen == 0u) continue;
        if (plen >= WUBU_OS_SHELL_CMD_MAX) {
            snprintf(reason, reason_cap, "quoted payload exceeds command limit");
            return false;
        }
        char payload[WUBU_OS_SHELL_CMD_MAX];
        memcpy(payload, cmd + start, plen);
        payload[plen] = '\0';

        ShellPolicyVerdict pv;
        shell_policy_eval(s, payload, &pv);
        if (pv.denied) {
            snprintf(reason, reason_cap, "quoted payload denied: %.80s", pv.reason);
            return false;
        }
        if (!shell_exec_allow_validate_code(s, ea, payload, depth + 1u,
                                            reason, reason_cap)) {
            return false;
        }
    }
    return true;
}

/* Reject command strings whose command-position path words are not authorized
 * by the attached exec policy, shell builtins that can execute or defer
 * execution of arbitrary quoted payloads, and quoted payloads that parse as
 * disallowed code.  Bare command names are resolved through the restricted
 * PATH built from the same allow list. */
static bool shell_exec_allow_validate_code(const WuBuOSShellSession *s,
                                           const WuBuOSExecAllow *ea,
                                           const char *cmd, uint32_t depth,
                                           char *reason, size_t reason_cap)
{
    if (!ea) {
        snprintf(reason, reason_cap, "no executable allow policy");
        return false;
    }
    if (depth > SHELL_QUOTE_PAYLOAD_DEPTH_MAX) {
        snprintf(reason, reason_cap, "quoted payload nesting too deep");
        return false;
    }

    if (strchr(cmd, '$') || strchr(cmd, '`') || strchr(cmd, '\\')) {
        snprintf(reason, reason_cap,
                 "shell expansion unsupported under exec allow");
        return false;
    }

    ShellTokens t;
    shell_tokenize(cmd, &t);
    if (t.overflow) {
        snprintf(reason, reason_cap, "command token budget exceeded");
        return false;
    }

    static const char *const prefix_keywords[] = {
        "if", "then", "else", "elif", "do", "while", "until",
        "for", "case", "{", "}", "!", "(", ")", "time"
    };

    const char *interp_base = strrchr(s->cfg.exec_interpreter, '/');
    interp_base = interp_base ? interp_base + 1 : s->cfg.exec_interpreter;

    bool expect_cmd = true;
    bool skip_redirect_target = false;
    for (uint32_t i = 0u; i < t.count; i++) {
        if (t.kind[i] == SHELL_TOK_COMPOUND || t.kind[i] == SHELL_TOK_BACKGROUND) {
            expect_cmd = true;
            skip_redirect_target = false;
            continue;
        }
        if (t.kind[i] == SHELL_TOK_REDIRECT) {
            if (expect_cmd) skip_redirect_target = true;
            continue;
        }
        if (t.kind[i] != SHELL_TOK_WORD) continue;
        if (skip_redirect_target) {
            skip_redirect_target = false;
            continue;
        }
        const char *tok = t.word[i];

        bool is_prefix = false;
        for (size_t k = 0u;
             k < sizeof(prefix_keywords) / sizeof(prefix_keywords[0]); k++) {
            if (strcmp(tok, prefix_keywords[k]) == 0) {
                is_prefix = true;
                break;
            }
        }
        if (is_prefix) {
            expect_cmd = true;
            continue;
        }
        if (!expect_cmd) continue;
        const char *eq = strchr(tok, '=');
        if (eq && eq > tok) continue; /* env assignment; command still due */

        const char *base = strrchr(tok, '/');
        base = base ? base + 1 : tok;

        if (shell_token_is_deferred_builtin(base) ||
            shell_token_is_deferred_builtin(tok)) {
            snprintf(reason, reason_cap,
                     "shell builtin denied under exec allow: %.40s", tok);
            return false;
        }

        /* Function definition `name() { ...; }` keeps command expectation so
         * the deferred body is still scanned as code. */
        size_t tlen = strlen(tok);
        if (tlen >= 3u && strcmp(tok + tlen - 2u, "()") == 0) {
            expect_cmd = true;
            continue;
        }

        if (interp_base[0] != '\0' && strcmp(base, interp_base) == 0) {
            snprintf(reason, reason_cap,
                     "re-entrant shell interpreter denied under exec allow: %.40s",
                     tok);
            return false;
        }

        if (shell_token_is_pathlike(tok)) {
            char normalized[WUBU_OS_SHELL_PATH_MAX];
            if (!shell_lexical_join(s->cwd_abs, tok, normalized,
                                    sizeof(normalized))) {
                snprintf(reason, reason_cap, "exec path cannot be normalized");
                return false;
            }
            const char *root = ea->root_real;
            size_t rlen = strlen(root);
            const char *rel = NULL;
            if (rlen == 1u && root[0] == '/') {
                if (normalized[0] == '/') rel = normalized + 1;
            } else if (strncmp(normalized, root, rlen) == 0 &&
                       normalized[rlen] == '/') {
                rel = normalized + rlen + 1;
            }
            if (rel == NULL || rel[0] == '\0') {
                snprintf(reason, reason_cap, "exec path outside allow view");
                return false;
            }
            WuBuOSExecAllowDecision dec;
            if (wubu_os_exec_allow_check((WuBuOSExecAllow *)ea, rel, &dec) !=
                WUBU_OS_EXEC_ALLOW_OK) {
                snprintf(reason, reason_cap, "exec not allowed: %.60s",
                         dec.reason);
                return false;
            }
        }
        expect_cmd = false;
    }

    return shell_validate_quoted_payloads(s, ea, cmd, depth, reason,
                                           reason_cap);
}

bool shell_exec_allow_validate(const WuBuOSShellSession *s,
                                      const WuBuOSExecAllow *ea,
                                      const char *cmd,
                                      char *reason, size_t reason_cap)
{
    return shell_exec_allow_validate_code(s, ea, cmd, 0u, reason, reason_cap);
}

/* Returns true if path is acceptable inside the sandbox (and outside state). */
static bool shell_check_path(const WuBuOSShellSession *s, const char *tok,
                             bool *escape_out)
{
    char probe[WUBU_OS_SHELL_PATH_MAX];
    char resolved[PATH_MAX];
    char normalized[WUBU_OS_SHELL_PATH_MAX];

    if (tok[0] == '~') {
        *escape_out = true;
        return false;
    }
    if (shell_token_is_pathlike(tok)) {
        if (tok[0] == '/') {
            snprintf(probe, sizeof(probe), "%s", tok);
        } else {
            int n = snprintf(probe, sizeof(probe), "%s/%s", s->cwd_abs, tok);
            if (n < 0 || (size_t)n >= sizeof(probe)) {
                *escape_out = true;
                return false;
            }
        }
        if (realpath(probe, resolved) != NULL) {
            if (!shell_path_within(s->root_real, resolved) ||
                shell_path_within(s->state_real, resolved)) {
                *escape_out = true;
                return false;
            }
            return true;
        }
        if (!shell_lexical_join(s->cwd_abs, tok, normalized, sizeof(normalized))) {
            *escape_out = true;
            return false;
        }
        if (!shell_path_within(s->root_real, normalized) ||
            shell_path_within(s->state_real, normalized)) {
            *escape_out = true;
            return false;
        }
        return true;
    }

    /* A bare token can still be a symlink escaping the sandbox. */
    int n = snprintf(probe, sizeof(probe), "%s/%s", s->cwd_abs, tok);
    if (n > 0 && (size_t)n < sizeof(probe) && realpath(probe, resolved) != NULL) {
        if (!shell_path_within(s->root_real, resolved) ||
            shell_path_within(s->state_real, resolved)) {
            *escape_out = true;
            return false;
        }
    }
    return true;
}

void shell_policy_eval(const WuBuOSShellSession *s, const char *cmd,
                              ShellPolicyVerdict *v)
{
    memset(v, 0, sizeof(*v));
    size_t len = strlen(cmd);
    if (len == 0u) {
        v->denied = true;
        snprintf(v->reason, sizeof(v->reason), "empty command");
        return;
    }
    if (len >= s->cfg.max_command_bytes) {
        v->denied = true;
        snprintf(v->reason, sizeof(v->reason), "command exceeds max_command_bytes");
        return;
    }
    for (size_t i = 0u; i < len; i++) {
        unsigned char c = (unsigned char)cmd[i];
        if (c < 0x20u && c != '\t') {
            v->denied = true;
            snprintf(v->reason, sizeof(v->reason), "control character denied");
            return;
        }
    }
    if (!s->cfg.allow_env_expansion) {
        if (strchr(cmd, '$') || strchr(cmd, '`') || strchr(cmd, '\\')) {
            v->denied = true;
            snprintf(v->reason, sizeof(v->reason), "shell expansion capability denied");
            return;
        }
    }

    ShellTokens t;
    shell_tokenize(cmd, &t);
    if (t.overflow) {
        v->denied = true;
        snprintf(v->reason, sizeof(v->reason), "command token budget exceeded");
        return;
    }
    v->compound = t.has_compound;
    v->background = t.has_background;
    v->redirect = t.has_redirect;
    if (t.has_compound && !s->cfg.allow_compound) {
        v->denied = true;
        snprintf(v->reason, sizeof(v->reason), "compound command capability denied");
        return;
    }
    if (t.has_background && !s->cfg.allow_background) {
        v->denied = true;
        snprintf(v->reason, sizeof(v->reason), "background capability denied");
        return;
    }
    if (t.has_redirect && !s->cfg.allow_redirect) {
        v->denied = true;
        snprintf(v->reason, sizeof(v->reason), "redirect capability denied");
        return;
    }

    /* Path escape scan across every word token (including redirect targets). */
    for (uint32_t i = 0u; i < t.count; i++) {
        if (t.kind[i] != SHELL_TOK_WORD) continue;
        const char *tok = t.word[i];
        if (tok[0] == '\0') continue;

        char valuebuf[WUBU_OS_SHELL_TOKEN_LEN];
        const char *pathpart = tok;
        const char *eq = strchr(tok, '=');
        if (eq && eq > tok && eq[1] != '\0') {
            pathpart = eq + 1;
        }
        snprintf(valuebuf, sizeof(valuebuf), "%s", pathpart);
        bool esc = false;
        if (!shell_check_path(s, valuebuf, &esc)) {
            if (esc) {
                v->escape = true;
                v->denied = true;
                snprintf(v->reason, sizeof(v->reason), "path escapes sandbox: %.80s", tok);
                return;
            }
        }
    }

    /* Deny-list check on command words. */
    bool expect_cmd = true;
    for (uint32_t i = 0u; i < t.count; i++) {
        if (t.kind[i] == SHELL_TOK_COMPOUND || t.kind[i] == SHELL_TOK_BACKGROUND) {
            expect_cmd = true;
            continue;
        }
        if (t.kind[i] != SHELL_TOK_WORD) continue;
        const char *tok = t.word[i];
        if (expect_cmd) {
            const char *eq = strchr(tok, '=');
            if (eq && eq > tok) {
                /* env assignment prefix, command still expected */
                continue;
            }
            const char *base = strrchr(tok, '/');
            base = base ? base + 1 : tok;
            if (shell_token_is_deferred_builtin(base) ||
                shell_token_is_deferred_builtin(tok)) {
                v->denied = true;
                snprintf(v->reason, sizeof(v->reason),
                         "deferred-execution builtin denied: %.80s", base);
                return;
            }
            for (uint32_t d = 0u; d < s->cfg.deny_command_count; d++) {
                if (strcmp(base, s->cfg.deny_commands[d]) == 0) {
                    v->denied = true;
                    snprintf(v->reason, sizeof(v->reason),
                             "command denied by policy: %.80s", base);
                    return;
                }
            }
            if (!s->cfg.allow_network) {
                static const char *const net_cmds[] = {
                    "curl", "wget", "nc", "ncat", "ssh", "scp", "sftp", "telnet"
                };
                for (size_t n = 0u; n < sizeof(net_cmds) / sizeof(net_cmds[0]); n++) {
                    if (strcmp(base, net_cmds[n]) == 0) {
                        v->denied = true;
                        snprintf(v->reason, sizeof(v->reason),
                                 "network capability denied: %.80s", base);
                        return;
                    }
                }
            }
            expect_cmd = false;
        }
    }
}
