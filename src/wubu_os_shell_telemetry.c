/*
 * wubu_os_shell_telemetry.c -- NDJSON action telemetry emit
 *
 * Leaf of the wubu_os_shell session manager; cross-leaf contracts
 * live in wubu_os_shell_internal.h.
 */
#include "wubu_json_util.h"
#include "wubu_os_shell_internal.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* Telemetry                                                                 */
/* ------------------------------------------------------------------------- */

int shell_write_telemetry(WuBuOSShellSession *s, const ShellTelemetry *t)
{
    if (!s->cfg.telemetry_enabled || s->telemetry_fd < 0) return WUBU_OS_SHELL_OK;
    if (s->telemetry_events >= s->cfg.max_telemetry_records) return WUBU_OS_SHELL_OK;

    char cmd_esc[2u * WUBU_OS_SHELL_CMD_MAX];
    wubu_json_escape_buf(cmd_esc, sizeof(cmd_esc), t->cmd_redacted);
    char line[WUBU_OS_SHELL_LINE_MAX];
    int n = snprintf(line, sizeof(line),
        "{\"session_id\":\"%s\",\"seq\":%llu,\"action\":\"%s\","
        "\"argv_redacted\":\"%s\",\"duration_us\":%llu,\"exit_code\":%d,"
        "\"term_signal\":%d,\"cpu_us\":%llu,\"max_rss_kb\":%llu,"
        "\"policy\":\"%s\",\"escape_attempt\":%s,\"timed_out\":%s,"
        "\"cancelled\":%s,\"background\":%s,\"output_bytes\":%u}\n",
        s->cfg.session_id, (unsigned long long)t->seq, t->action, cmd_esc,
        (unsigned long long)t->duration_us, t->exit_code, t->term_signal,
        (unsigned long long)t->cpu_us, (unsigned long long)t->max_rss_kb,
        t->policy, t->escape ? "true" : "false", t->timed_out ? "true" : "false",
        t->cancelled ? "true" : "false", t->background ? "true" : "false",
        t->output_bytes);
    if (n < 0 || (size_t)n >= sizeof(line)) return WUBU_OS_SHELL_EFULL;
    if (!shell_write_all(s->telemetry_fd, line, (size_t)n)) return WUBU_OS_SHELL_ESTATE;
    if (s->cfg.journal_sync && fsync(s->telemetry_fd) != 0) {
        return WUBU_OS_SHELL_ESTATE;
    }
    s->telemetry_events++;
    s->telemetry_bytes += (uint64_t)n;
    s->stats.telemetry_events = s->telemetry_events;
    s->stats.telemetry_bytes = s->telemetry_bytes;
    return WUBU_OS_SHELL_OK;
}
