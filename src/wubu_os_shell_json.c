/*
 * wubu_os_shell_json.c -- minimal JSON string/number scan helpers
 *
 * Leaf of the wubu_os_shell session manager; cross-leaf contracts
 * live in wubu_os_shell_internal.h.
 */
#include "wubu_os_shell_internal.h"

#include <errno.h>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------- */
/* JSON string helpers                                                       */
/* ------------------------------------------------------------------------- */

size_t shell_json_escape(char *out, size_t cap, const char *src)
{
    size_t pos = 0u;
    if (!src) src = "";
    for (const unsigned char *p = (const unsigned char *)src; *p; p++) {
        const char *rep = NULL;
        char esc[8];
        switch (*p) {
        case '"':  rep = "\\\""; break;
        case '\\': rep = "\\\\"; break;
        case '\n': rep = "\\n"; break;
        case '\r': rep = "\\r"; break;
        case '\t': rep = "\\t"; break;
        default:
            if (*p < 0x20u) {
                snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)*p);
                rep = esc;
            }
            break;
        }
        if (rep) {
            size_t rlen = strlen(rep);
            if (pos + rlen + 1u >= cap) break;
            memcpy(out + pos, rep, rlen);
            pos += rlen;
        } else {
            if (pos + 1u >= cap) break;
            out[pos++] = (char)*p;
        }
    }
    out[pos] = '\0';
    return pos;
}

int shell_hex_val(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* Find "key": in line and copy the decoded string value into out. */
bool shell_json_get_str(const char *line, const char *key,
                               char *out, size_t cap)
{
    char pat[128];
    int pn = snprintf(pat, sizeof(pat), "\"%s\":\"", key);
    if (pn < 0 || (size_t)pn >= sizeof(pat)) return false;
    const char *p = strstr(line, pat);
    if (!p) return false;
    p += pn;
    size_t pos = 0u;
    while (*p) {
        unsigned char c = (unsigned char)*p;
        if (c == '"') {
            if (pos < cap) out[pos] = '\0';
            return true;
        }
        if (c == '\\') {
            p++;
            if (!*p) return false;
            char decoded = *p;
            if (*p == 'n') decoded = '\n';
            else if (*p == 'r') decoded = '\r';
            else if (*p == 't') decoded = '\t';
            else if (*p == 'u') {
                int h0 = shell_hex_val(p[1]);
                int h1 = shell_hex_val(p[2]);
                if (h0 < 0 || h1 < 0) return false;
                decoded = (char)((h0 << 4) | h1);
                p += 2;
            }
            if (pos + 1u < cap) out[pos++] = decoded;
            p++;
            continue;
        }
        if (pos + 1u < cap) out[pos++] = (char)c;
        p++;
    }
    return false;
}

bool shell_json_get_u64(const char *line, const char *key, uint64_t *out)
{
    char pat[128];
    int pn = snprintf(pat, sizeof(pat), "\"%s\":", key);
    if (pn < 0 || (size_t)pn >= sizeof(pat)) return false;
    const char *p = strstr(line, pat);
    if (!p) return false;
    p += pn;
    while (*p == ' ') p++;
    if (!isdigit((unsigned char)*p)) return false;
    char *end = NULL;
    errno = 0;
    unsigned long long v = strtoull(p, &end, 10);
    if (errno != 0 || end == p) return false;
    *out = (uint64_t)v;
    return true;
}
