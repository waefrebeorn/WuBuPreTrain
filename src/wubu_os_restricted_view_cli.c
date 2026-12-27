/*
 * wubu_os_restricted_view_cli.c -- dedicated CLI entry for the wubuos rooted
 * restricted file view.
 *
 * Standalone so the running CLI lanes stay untouched; the merge train can fold
 * these same calls into `wubuos --restricted-root` when it wires the lane.
 */
#define _XOPEN_SOURCE 700
#include "wubu_os_restricted_view.h"

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(const char *prog)
{
    fprintf(stderr,
            "usage: %s --root DIR [--read] [--json] PATH [PATH ...]\n"
            "  resolves every PATH inside the restricted root; exit 0 only when\n"
            "  every path is allowed.\n", prog);
}

static void json_escape(FILE *out, const char *text)
{
    for (const unsigned char *p = (const unsigned char *)text; *p; p++) {
        switch (*p) {
        case '"':  fputs("\\\"", out); break;
        case '\\': fputs("\\\\", out); break;
        case '\n': fputs("\\n", out); break;
        case '\r': fputs("\\r", out); break;
        case '\t': fputs("\\t", out); break;
        default:
            if (*p < 0x20u) fprintf(out, "\\u%04x", (unsigned)*p);
            else fputc((int)*p, out);
            break;
        }
    }
}

int main(int argc, char **argv)
{
    const char *root = NULL;
    bool read_mode = false;
    bool json_mode = false;
    int first_path = argc;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--root") == 0) {
            if (i + 1 >= argc) {
                usage(argv[0]);
                return 2;
            }
            root = argv[++i];
        } else if (strcmp(argv[i], "--read") == 0) {
            read_mode = true;
        } else if (strcmp(argv[i], "--json") == 0) {
            json_mode = true;
        } else if (strcmp(argv[i], "--help") == 0 ||
                   strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else if (argv[i][0] == '-' && argv[i][1] != '\0') {
            fprintf(stderr, "unknown option: %s\n", argv[i]);
            usage(argv[0]);
            return 2;
        } else {
            first_path = i;
            break;
        }
    }
    if (!root || first_path >= argc) {
        usage(argv[0]);
        return 2;
    }

    size_t root_len = strlen(root);
    if (root_len >= WUBU_OS_RESTRICTED_VIEW_PATH_MAX) {
        fprintf(stderr, "ERROR: root path too long\n");
        return 2;
    }

    WuBuOSRestrictedViewCfg cfg;
    wubu_os_restricted_view_default_config(&cfg);
    memcpy(cfg.root, root, root_len + 1u);

    WuBuOSRestrictedView view;
    int init_rc = wubu_os_restricted_view_init(&view, &cfg);
    if (init_rc != WUBU_OS_RESTRICTED_VIEW_OK) {
        fprintf(stderr, "ERROR: cannot open restricted root %s (rc=%d)\n",
                root, init_rc);
        return 2;
    }

    char *buf = NULL;
    if (read_mode) {
        buf = malloc((size_t)cfg.max_read_bytes + 1u);
        if (!buf) {
            fprintf(stderr, "ERROR: out of memory\n");
            wubu_os_restricted_view_destroy(&view);
            return 2;
        }
    }

    int denied = 0;
    for (int i = first_path; i < argc; i++) {
        WuBuOSRestrictedViewResolution res;
        int resolve_rc = wubu_os_restricted_view_resolve(&view, argv[i], &res);
        if (resolve_rc != WUBU_OS_RESTRICTED_VIEW_OK || !res.allowed) denied++;

        size_t read_len = 0u;
        int read_rc = 0;
        if (read_mode && res.allowed) {
            WuBuOSRestrictedViewResolution read_res;
            read_rc = wubu_os_restricted_view_read_file(
                &view, argv[i], buf, (size_t)cfg.max_read_bytes, &read_len,
                &read_res);
            if (read_rc != WUBU_OS_RESTRICTED_VIEW_OK) denied++;
        }

        if (json_mode) {
            fputs("{\"path\":\"", stdout);
            json_escape(stdout, argv[i]);
            fputs("\",\"allowed\":", stdout);
            fputs(res.allowed ? "true" : "false", stdout);
            fprintf(stdout, ",\"status\":%d,\"reason\":\"", res.status);
            json_escape(stdout, res.reason);
            fputs("\",\"relative\":\"", stdout);
            json_escape(stdout, res.relative);
            fputs("\",\"resolved\":\"", stdout);
            json_escape(stdout, res.resolved);
            fputs("\"", stdout);
            if (read_mode && res.allowed) {
                fprintf(stdout, ",\"read_status\":%d,\"read_bytes\":%zu,\"content\":\"",
                        read_rc, read_len);
                if (read_rc == WUBU_OS_RESTRICTED_VIEW_OK) {
                    buf[read_len] = '\0';
                    json_escape(stdout, buf);
                }
                fputs("\"", stdout);
            }
            fputs("}\n", stdout);
        } else {
            printf("%s %s (%s)", res.allowed ? "ALLOW" : "DENY", argv[i],
                   res.reason);
            if (res.allowed) printf(" -> %s", res.resolved);
            printf("\n");
            if (read_mode && res.allowed && read_rc == WUBU_OS_RESTRICTED_VIEW_OK) {
                printf("READ %zu bytes\n", read_len);
                fwrite(buf, 1u, read_len, stdout);
                if (read_len == 0u || buf[read_len - 1u] != '\n') fputc('\n', stdout);
            } else if (read_mode && res.allowed) {
                fprintf(stderr, "READ FAIL %s (rc=%d)\n", argv[i], read_rc);
            }
        }
    }

    uint8_t digest[WUBU_OS_RESTRICTED_VIEW_SHA256_BYTES];
    if (wubu_os_restricted_view_trace_digest(&view, digest) ==
        WUBU_OS_RESTRICTED_VIEW_OK) {
        if (json_mode) {
            fputs("{\"trace_records\":", stdout);
            fprintf(stdout, "%llu",
                    (unsigned long long)wubu_os_restricted_view_trace_count(&view));
            fputs(",\"trace_digest\":\"", stdout);
            for (size_t i = 0u; i < sizeof(digest); i++) {
                fprintf(stdout, "%02x", (unsigned)digest[i]);
            }
            fputs("\"}\n", stdout);
        } else {
            printf("TRACES %llu DIGEST ",
                   (unsigned long long)wubu_os_restricted_view_trace_count(&view));
            for (size_t i = 0u; i < sizeof(digest); i++) {
                printf("%02x", (unsigned)digest[i]);
            }
            printf("\n");
        }
    }

    free(buf);
    wubu_os_restricted_view_destroy(&view);
    return denied ? 1 : 0;
}
