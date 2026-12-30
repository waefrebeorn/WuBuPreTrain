#include "wubu_json_util.h"

#include <string.h>

void wubu_json_escape_fp(FILE *fp, const char *s)
{
    if (!fp || !s) return;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
        case '"':  fputs("\\\"", fp); break;
        case '\\': fputs("\\\\", fp); break;
        case '\b': fputs("\\b", fp);  break;
        case '\f': fputs("\\f", fp);  break;
        case '\n': fputs("\\n", fp);  break;
        case '\r': fputs("\\r", fp);  break;
        case '\t': fputs("\\t", fp);  break;
        default:
            if (*p < 0x20u) fprintf(fp, "\\u%04x", (unsigned)*p);
            else fputc((int)*p, fp);
            break;
        }
    }
}

void wubu_json_write_quoted(FILE *fp, const char *s)
{
    if (!fp) return;
    fputc('"', fp);
    wubu_json_escape_fp(fp, s ? s : "");
    fputc('"', fp);
}

bool wubu_json_escape_buf(char *dst, size_t cap, const char *src)
{
    if (!dst || cap == 0u) return false;
    if (!src) src = "";
    size_t out = 0u;
    bool ok = true;
    for (const unsigned char *p = (const unsigned char *)src; *p; p++) {
        const char *rep = NULL;
        char buf[8];
        switch (*p) {
        case '"':  rep = "\\\""; break;
        case '\\': rep = "\\\\"; break;
        case '\b': rep = "\\b"; break;
        case '\f': rep = "\\f"; break;
        case '\n': rep = "\\n"; break;
        case '\r': rep = "\\r"; break;
        case '\t': rep = "\\t"; break;
        default:
            if (*p < 0x20u) {
                snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)*p);
                rep = buf;
            }
            break;
        }
        size_t rlen = rep ? strlen(rep) : 1u;
        if (out + rlen + 1u > cap) {
            ok = false;
            break;
        }
        if (rep) memcpy(dst + out, rep, rlen);
        else dst[out] = (char)*p;
        out += rlen;
    }
    dst[out] = '\0';
    return ok;
}