/*
 * wubu_os_shell_config.c -- default configuration and validation
 *
 * Leaf of the wubu_os_shell session manager; cross-leaf contracts
 * live in wubu_os_shell_internal.h.
 */
#include "wubu_os_shell_internal.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>

/* ------------------------------------------------------------------------- */
/* Default config + validation                                               */
/* ------------------------------------------------------------------------- */

void wubu_os_shell_default_config(WuBuOSShellConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    snprintf(cfg->sandbox_root, sizeof(cfg->sandbox_root), "/tmp/wubuos_shell_sandbox");
    snprintf(cfg->state_dir, sizeof(cfg->state_dir), "/tmp/wubuos_shell_state");
    snprintf(cfg->session_id, sizeof(cfg->session_id), "default");
    cfg->max_command_bytes      = 1024u;
    cfg->max_output_bytes       = 65536u;
    cfg->timeout_ms             = 5000u;
    cfg->poll_slice_ms          = 20u;
    cfg->max_commands           = 256u;
    cfg->max_journal_records    = 256u;
    cfg->max_telemetry_records  = 256u;
    cfg->max_rss_kb             = 256u * 1024u;
    cfg->max_procs              = 4096u;
    cfg->max_cpu_seconds        = 10u;
    cfg->allow_network          = false;
    cfg->allow_env_expansion    = false;
    cfg->allow_background       = true;
    cfg->allow_compound         = true;
    cfg->allow_redirect         = true;
    cfg->allow_unconfined_exec  = false;
    cfg->journal_sync           = false;
    cfg->telemetry_enabled      = true;
    cfg->deny_command_count     = 0u;
    snprintf(cfg->exec_interpreter, sizeof(cfg->exec_interpreter), "%s",
             "/bin/sh");
    static const char *const denied[] = {
        "sudo", "su", "chroot", "mount", "umount", "unshare", "nsenter",
        "setpriv", "curl", "wget", "nc", "ssh", "scp", "pkill"
    };
    for (size_t i = 0u; i < sizeof(denied) / sizeof(denied[0]) &&
                       cfg->deny_command_count < WUBU_OS_SHELL_DENY_MAX; i++) {
        snprintf(cfg->deny_commands[cfg->deny_command_count],
                 WUBU_OS_SHELL_DENY_LEN, "%s", denied[i]);
        cfg->deny_command_count++;
    }
}

int wubu_os_shell_validate_config(const WuBuOSShellConfig *cfg)
{
    if (!cfg) return WUBU_OS_SHELL_EINVAL;
    if (cfg->sandbox_root[0] == '\0' || strcmp(cfg->sandbox_root, "/") == 0) {
        return WUBU_OS_SHELL_EINVAL;
    }
    if (cfg->state_dir[0] == '\0') return WUBU_OS_SHELL_EINVAL;
    if (strcmp(cfg->sandbox_root, cfg->state_dir) == 0) return WUBU_OS_SHELL_EINVAL;
    if (cfg->session_id[0] == '\0') return WUBU_OS_SHELL_EINVAL;
    for (const char *p = cfg->session_id; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (!(isalnum(c) || c == '.' || c == '_' || c == '-')) {
            return WUBU_OS_SHELL_EINVAL;
        }
    }
    if (strstr(cfg->session_id, "..") != NULL) return WUBU_OS_SHELL_EINVAL;
    if (cfg->max_command_bytes == 0u || cfg->max_command_bytes > WUBU_OS_SHELL_CMD_MAX) {
        return WUBU_OS_SHELL_EINVAL;
    }
    if (cfg->max_output_bytes == 0u) return WUBU_OS_SHELL_EINVAL;
    if (cfg->timeout_ms == 0u) return WUBU_OS_SHELL_EINVAL;
    if (cfg->poll_slice_ms == 0u) return WUBU_OS_SHELL_EINVAL;
    if (cfg->max_commands == 0u) return WUBU_OS_SHELL_EINVAL;
    if (cfg->max_journal_records == 0u) return WUBU_OS_SHELL_EINVAL;
    if (cfg->max_telemetry_records == 0u) return WUBU_OS_SHELL_EINVAL;
    if (cfg->max_rss_kb == 0u) return WUBU_OS_SHELL_EINVAL;
    if (cfg->max_procs == 0u) return WUBU_OS_SHELL_EINVAL;
    if (cfg->max_cpu_seconds == 0u) return WUBU_OS_SHELL_EINVAL;
    if (cfg->deny_command_count > WUBU_OS_SHELL_DENY_MAX) {
        return WUBU_OS_SHELL_EINVAL;
    }
    if (cfg->exec_interpreter[0] == '\0') return WUBU_OS_SHELL_EINVAL;
    if (memchr(cfg->exec_interpreter, '\0',
               sizeof(cfg->exec_interpreter)) == NULL) {
        return WUBU_OS_SHELL_EINVAL;
    }
    for (uint32_t i = 0u; i < cfg->deny_command_count; i++) {
        if (cfg->deny_commands[i][0] == '\0') return WUBU_OS_SHELL_EINVAL;
        if (strchr(cfg->deny_commands[i], '/') != NULL) return WUBU_OS_SHELL_EINVAL;
    }
    return WUBU_OS_SHELL_OK;
}
