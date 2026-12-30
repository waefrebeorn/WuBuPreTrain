/*
 * wubu_os_shell_redact.c -- secret-name detection and command redaction
 *
 * Leaf of the wubu_os_shell session manager; cross-leaf contracts
 * live in wubu_os_shell_internal.h.
 */
#include "wubu_os_shell_internal.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

/* ------------------------------------------------------------------------- */
/* Secret redaction                                                          */
/* ------------------------------------------------------------------------- */

static bool shell_name_is_secret(const char *name, size_t len)
{
    static const char *const needles[] = {
        "KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "AUTH"
    };
    char upper[128];
    size_t n = len < sizeof(upper) - 1u ? len : sizeof(upper) - 1u;
    for (size_t i = 0u; i < n; i++) {
        upper[i] = (char)toupper((unsigned char)name[i]);
    }
    upper[n] = '\0';
    for (size_t i = 0u; i < sizeof(needles) / sizeof(needles[0]); i++) {
        if (strstr(upper, needles[i]) != NULL) return true;
    }
    return false;
}

size_t shell_redact_command(const char *cmd, char *out, size_t cap)
{
    size_t pos = 0u;
    size_t i = 0u;
    size_t len = strlen(cmd);
    while (i < len && pos + 1u < cap) {
        /* NAME=value assignment with a secret-looking name */
        size_t start = i;
        size_t eq = (size_t)-1;
        while (i < len && !isspace((unsigned char)cmd[i]) &&
               cmd[i] != ';' && cmd[i] != '&' && cmd[i] != '|') {
            if (cmd[i] == '=' && eq == (size_t)-1) eq = i;
            i++;
        }
        size_t toklen = i - start;
        if (eq != (size_t)-1 && shell_name_is_secret(cmd + start, eq - start)) {
            size_t namelen = eq - start;
            if (pos + namelen + 12u >= cap) break;
            memcpy(out + pos, cmd + start, namelen);
            pos += namelen;
            memcpy(out + pos, "=[REDACTED]", 11u);
            pos += 11u;
            continue;
        }
        /* --flag secretvalue / --password=value */
        if (toklen > 2u && cmd[start] == '-' && cmd[start + 1u] == '-') {
            size_t flag_end = eq != (size_t)-1 ? eq : i;
            if (shell_name_is_secret(cmd + start, flag_end - start)) {
                if (pos + toklen + 1u < cap) {
                    memcpy(out + pos, cmd + start, toklen);
                    pos += toklen;
                }
                /* swallow a following whitespace-separated secret value */
                while (i < len && isspace((unsigned char)cmd[i])) {
                    if (pos + 1u < cap) out[pos++] = cmd[i];
                    i++;
                }
                size_t vs = i;
                while (i < len && !isspace((unsigned char)cmd[i])) i++;
                if (i > vs) {
                    if (pos + 11u >= cap) break;
                    memcpy(out + pos, "[REDACTED]", 10u);
                    pos += 10u;
                }
                continue;
            }
        }
        if (toklen >= 3u &&
            (strncmp(cmd + start, "sk-", 3u) == 0 ||
             strncmp(cmd + start, "ghp_", 4u) == 0 ||
             strncmp(cmd + start, "xoxb-", 5u) == 0)) {
            if (pos + 11u >= cap) break;
            memcpy(out + pos, "[REDACTED]", 10u);
            pos += 10u;
            continue;
        }
        if (toklen > 0u) {
            if (pos + toklen + 1u >= cap) break;
            memcpy(out + pos, cmd + start, toklen);
            pos += toklen;
        }
        if (i < len && pos + 1u < cap) {
            out[pos++] = cmd[i++];
        }
    }
    out[pos] = '\0';
    return pos;
}
