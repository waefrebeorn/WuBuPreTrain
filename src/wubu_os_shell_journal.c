/*
 * wubu_os_shell_journal.c -- action journal record serialization, CRC and crash scan
 *
 * Leaf of the wubu_os_shell session manager; cross-leaf contracts
 * live in wubu_os_shell_internal.h.
 */
#include "wubu_json_util.h"
#include "wubu_os_shell_internal.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* Journal record serialization                                              */
/* ------------------------------------------------------------------------- */

uint64_t shell_digest_record(uint64_t h, const ShellRecord *r)
{
    h = shell_fnv_mix_u64(h, r->seq);
    h = shell_fnv_mix_str(h, r->cwd);
    h = shell_fnv_mix_str(h, r->cmd);
    h = shell_fnv_mix_u64(h, (uint64_t)(uint32_t)r->policy);
    h = shell_fnv_mix_u64(h, (uint64_t)(uint32_t)r->escape);
    h = shell_fnv_mix_u64(h, (uint64_t)(uint32_t)r->exit_code);
    h = shell_fnv_mix_u64(h, (uint64_t)(uint32_t)r->term_signal);
    h = shell_fnv_mix_u64(h, (uint64_t)(uint32_t)r->timed_out);
    h = shell_fnv_mix_u64(h, (uint64_t)(uint32_t)r->cancelled);
    h = shell_fnv_mix_u64(h, r->duration_us);
    return h;
}

int shell_record_build(const ShellRecord *r, char *line, size_t cap)
{
    char cwd_esc[2u * WUBU_OS_SHELL_PATH_MAX];
    char cmd_esc[2u * WUBU_OS_SHELL_CMD_MAX];
    wubu_json_escape_buf(cwd_esc, sizeof(cwd_esc), r->cwd);
    wubu_json_escape_buf(cmd_esc, sizeof(cmd_esc), r->cmd);
    int n = snprintf(line, cap,
        "{\"seq\":%llu,\"cwd\":\"%s\",\"cmd\":\"%s\",\"policy\":%d,\"escape\":%d,"
        "\"exit\":%d,\"sig\":%d,\"timed_out\":%d,\"cancelled\":%d,\"dur_us\":%llu,"
        "\"state\":\"%016llx\"",
        (unsigned long long)r->seq, cwd_esc, cmd_esc, r->policy, r->escape,
        r->exit_code, r->term_signal, r->timed_out, r->cancelled,
        (unsigned long long)r->duration_us,
        (unsigned long long)r->state_hash);
    if (n < 0 || (size_t)n >= cap) return -1;
    uint32_t crc = shell_crc32(line, (size_t)n);
    int m = snprintf(line + n, cap - (size_t)n, ",\"crc\":\"%08x\"}\n", crc);
    if (m < 0 || (size_t)m >= cap - (size_t)n) return -1;
    return n + m;
}

static bool shell_line_crc_ok(const char *line, size_t linelen, char *crc_out,
                              size_t crc_cap)
{
    if (linelen == 0u || line[linelen - 1u] != '\n') return false;
    /* pattern: ,"crc":"XXXXXXXX"}\n */
    static const char marker[] = ",\"crc\":\"";
    const char *p = NULL;
    for (size_t i = linelen; i >= sizeof(marker) - 1u; i--) {
        if (memcmp(line + i - (sizeof(marker) - 1u), marker,
                   sizeof(marker) - 1u) == 0) {
            p = line + i - (sizeof(marker) - 1u);
            break;
        }
    }
    if (!p) return false;
    const char *hexp = p + sizeof(marker) - 1u;
    if (strlen(hexp) < 11u) return false; /* 8 hex + "}\n" */
    if (hexp[8] != '"' || hexp[9] != '}' || hexp[10] != '\n') return false;
    uint32_t want = 0u;
    for (int i = 0; i < 8; i++) {
        int hv = shell_hex_val(hexp[i]);
        if (hv < 0) return false;
        want = (want << 4) | (uint32_t)hv;
    }
    uint32_t got = shell_crc32(line, (size_t)(p - line));
    if (got != want) return false;
    if (crc_out && crc_cap >= 9u) {
        memcpy(crc_out, hexp, 8u);
        crc_out[8] = '\0';
    }
    return true;
}

static bool shell_record_parse(const char *line, size_t linelen, ShellRecord *r)
{
    memset(r, 0, sizeof(*r));
    if (!shell_line_crc_ok(line, linelen, NULL, 0u)) return false;
    if (!shell_json_get_u64(line, "seq", &r->seq)) return false;
    if (!shell_json_get_str(line, "cwd", r->cwd, sizeof(r->cwd))) return false;
    if (!shell_json_get_str(line, "cmd", r->cmd, sizeof(r->cmd))) return false;
    uint64_t v = 0u;
    if (!shell_json_get_u64(line, "policy", &v)) return false;
    r->policy = (int)v;
    if (!shell_json_get_u64(line, "escape", &v)) return false;
    r->escape = (int)v;
    if (!shell_json_get_u64(line, "exit", &v)) return false;
    r->exit_code = (int)v;
    if (!shell_json_get_u64(line, "sig", &v)) return false;
    r->term_signal = (int)v;
    if (!shell_json_get_u64(line, "timed_out", &v)) return false;
    r->timed_out = (int)v;
    if (!shell_json_get_u64(line, "cancelled", &v)) return false;
    r->cancelled = (int)v;
    if (!shell_json_get_u64(line, "dur_us", &r->duration_us)) return false;
    char state_hex[32];
    if (!shell_json_get_str(line, "state", state_hex, sizeof(state_hex))) return false;
    char *endp = NULL;
    r->state_hash = strtoull(state_hex, &endp, 16);
    if (endp == state_hex) return false;
    return true;
}

/* Read a file line-by-line; stop at torn tail or corruption. */

int shell_scan_journal(const char *path, uint64_t seed,
                              ShellScanReport *rep)
{
    memset(rep, 0, sizeof(*rep));
    rep->state_hash = seed;
    snprintf(rep->cwd, sizeof(rep->cwd), ".");
    FILE *f = fopen(path, "rb");
    if (!f) {
        if (errno == ENOENT) return WUBU_OS_SHELL_OK;
        return WUBU_OS_SHELL_ESTATE;
    }
    char line[WUBU_OS_SHELL_LINE_MAX];
    uint64_t offset = 0u;
    uint64_t last_complete = 0u;
    for (;;) {
        if (!fgets(line, sizeof(line), f)) break;
        size_t len = strlen(line);
        bool has_nl = (len > 0u && line[len - 1u] == '\n');
        if (!has_nl) {
            /* Torn tail: record truncated and every later byte rolled back. */
            rep->torn_bytes = 0u;
            long cur = ftell(f);
            if (cur > 0) rep->torn_bytes = (uint64_t)cur - offset;
            rep->truncate_to = offset;
            break;
        }
        ShellRecord r;
        if (!shell_record_parse(line, len, &r)) {
            rep->corruption = true;
            break;
        }
        if (r.seq != rep->records + 1u) {
            rep->corruption = true;
            break;
        }
        uint64_t h = shell_digest_record(rep->state_hash, &r);
        if (h != r.state_hash) {
            rep->corruption = true;
            break;
        }
        rep->state_hash = h;
        rep->records++;
        rep->last_seq = r.seq;
        snprintf(rep->cwd, sizeof(rep->cwd), "%s", r.cwd);
        offset += len;
        last_complete = offset;
    }
    (void)last_complete;
    fclose(f);
    return WUBU_OS_SHELL_OK;
}
