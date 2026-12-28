/*
 * test_wubu_os_shell.c -- contract tests for the persistent, sandboxed shell
 * session manager (wubuos catalog P0 WUBU-0801..0803).
 *
 * Covers allow / deny / escape / timeout / cancellation / orphan reaping /
 * interrupted-session recovery / deterministic replay / complete artifact
 * capture / NDJSON telemetry field completeness / secret redaction.
 *
 * Emits a WUBU_OS_SHELL_GATE_JSON report consumed by
 * scripts/wubu_os_shell_gate.py.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif
#include "wubu_os_shell.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;
static uint32_t g_cases_total = 0;
static uint32_t g_cases_passed = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

#define CASE(cond, name) do { \
    g_cases_total++; \
    if (cond) { g_cases_passed++; g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [case] %s\n", name); } \
} while (0)

/* ------------------------------------------------------------------------- */
/* CLI                                                                       */
/* ------------------------------------------------------------------------- */

typedef struct {
    bool     gate;
    uint32_t timeout_ms;
    bool     journal_sync;
    const char *json_out;
} TestArgs;

static int rm_rf(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (!d) return -1;
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
            char child[1024];
            snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
            (void)rm_rf(child);
        }
        (void)closedir(d);
        return rmdir(path);
    }
    return unlink(path);
}

static void make_dir(const char *path)
{
    (void)rm_rf(path);
    (void)mkdir(path, 0755);
}

static bool copy_executable(const char *src, const char *dst)
{
    int in = open(src, O_RDONLY);
    if (in < 0) return false;
    int out = open(dst, O_WRONLY | O_CREAT | O_TRUNC, 0755);
    if (out < 0) {
        close(in);
        return false;
    }
    char buf[65536];
    bool ok = true;
    for (;;) {
        ssize_t n = read(in, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            ok = false;
            break;
        }
        if (n == 0) break;
        ssize_t written = 0;
        while (written < n) {
            ssize_t w = write(out, buf + written, (size_t)(n - written));
            if (w < 0) {
                if (errno == EINTR) continue;
                ok = false;
                break;
            }
            written += w;
        }
        if (!ok) break;
    }
    (void)fchmod(out, 0755);
    close(in);
    close(out);
    return ok;
}

static char *read_file_all(const char *path, size_t *out_len)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1u, (size_t)sz, f);
    buf[got] = '\0';
    fclose(f);
    if (out_len) *out_len = got;
    return buf;
}

static uint32_t count_dir_entries(const char *path)
{
    DIR *d = opendir(path);
    if (!d) return 0u;
    uint32_t n = 0u;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        n++;
    }
    (void)closedir(d);
    return n;
}

static void shell_cfg(WuBuOSShellConfig *cfg, const char *root, const char *state,
                      uint32_t timeout_ms)
{
    wubu_os_shell_default_config(cfg);
    snprintf(cfg->sandbox_root, sizeof(cfg->sandbox_root), "%s", root);
    snprintf(cfg->state_dir, sizeof(cfg->state_dir), "%s", state);
    snprintf(cfg->session_id, sizeof(cfg->session_id), "contract");
    cfg->timeout_ms = timeout_ms;
    cfg->poll_slice_ms = 10u;
    cfg->max_output_bytes = 65536u;
    cfg->max_commands = 512u;
    cfg->max_journal_records = 512u;
    cfg->max_telemetry_records = 512u;
    cfg->max_rss_kb = 512u * 1024u;
    cfg->max_procs = 4096u;
    cfg->max_cpu_seconds = 5u;
    cfg->allow_network = false;
    cfg->allow_env_expansion = false;
    cfg->allow_background = true;
    cfg->allow_compound = true;
    cfg->allow_redirect = true;
    /* These contract cases exercise the sandbox path/deny/capability policy,
     * not exec confinement, so they opt into the documented unconfined legacy
     * compatibility path explicitly.  The fail-closed default is covered by
     * case_unattached_fails_closed. */
    cfg->allow_unconfined_exec = true;
    cfg->telemetry_enabled = true;
}

/* Fixture session with an attached policy that allows exactly the copied
 * interpreter and the copied `sleep` binary.  Used by timeout/cancel/orphan
 * cases now that an unattached session fails closed and only exposes the
 * interpreter through its restricted PATH. */
static bool open_sleep_policy_session(const char *root, const char *state,
                                      const char *tag, uint32_t timeout_ms,
                                      WuBuOSShellConfig *cfg,
                                      WuBuOSShellSession *s,
                                      WuBuOSExecAllow *ea)
{
    char ws[512], st[512], bindir[600], shdst[640], sleepdst[640];
    snprintf(ws, sizeof(ws), "%s/%s", root, tag);
    make_dir(ws);
    snprintf(bindir, sizeof(bindir), "%s/bin", ws);
    if (mkdir(bindir, 0755) != 0) return false;
    snprintf(st, sizeof(st), "%s/%s", state, tag);

    char real_sh[PATH_MAX], real_sleep[PATH_MAX];
    if (realpath("/bin/sh", real_sh) == NULL) return false;
    if (realpath("/bin/sleep", real_sleep) == NULL) return false;
    snprintf(shdst, sizeof(shdst), "%s/sh", bindir);
    snprintf(sleepdst, sizeof(sleepdst), "%s/sleep", bindir);
    if (!copy_executable(real_sh, shdst)) return false;
    if (!copy_executable(real_sleep, sleepdst)) return false;

    WuBuOSExecAllowCfg ecfg;
    wubu_os_exec_allow_default_config(&ecfg);
    snprintf(ecfg.root, sizeof(ecfg.root), "%s", ws);
    if (wubu_os_exec_allow_init(ea, &ecfg) != WUBU_OS_EXEC_ALLOW_OK) {
        return false;
    }
    if (wubu_os_exec_allow_add(ea, "bin/sh") != WUBU_OS_EXEC_ALLOW_OK ||
        wubu_os_exec_allow_add(ea, "bin/sleep") != WUBU_OS_EXEC_ALLOW_OK) {
        wubu_os_exec_allow_destroy(ea);
        return false;
    }
    shell_cfg(cfg, ws, st, timeout_ms);
    snprintf(cfg->exec_interpreter, sizeof(cfg->exec_interpreter), "%s", "bin/sh");
    if (wubu_os_shell_session_open(s, cfg) != WUBU_OS_SHELL_OK) {
        wubu_os_exec_allow_destroy(ea);
        return false;
    }
    if (wubu_os_shell_session_attach_exec_allow(s, ea) != WUBU_OS_SHELL_OK) {
        wubu_os_shell_session_close(s);
        wubu_os_exec_allow_destroy(ea);
        return false;
    }
    return true;
}

/* ------------------------------------------------------------------------- */
/* Gate report                                                               */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t contract_cases_total;
    uint32_t contract_cases_passed;
    double   contract_cases_pass_pct;
    uint64_t sandbox_escape_count;
    uint64_t sandbox_escape_attempts;
    uint64_t orphan_process_count;
    uint64_t orphan_reaped;
    uint64_t replay_records;
    uint64_t replay_mismatches;
    uint64_t interrupted_sessions_recovered;
    uint64_t telemetry_events;
    double   telemetry_fields_complete;
    uint64_t secret_redaction_failures;
    uint64_t artifacts_captured;
    uint64_t deterministic_exit_ok;
    uint64_t exec_denied;
    bool     finite;
    bool     fixture_allow;
    bool     fixture_escape_denied;
    bool     fixture_policy_denied;
    bool     fixture_persist_across_turns;
    bool     fixture_timeout;
    bool     fixture_cancel;
    bool     fixture_orphan_reaped;
    bool     fixture_interrupted_recovery;
    bool     fixture_replay;
    bool     fixture_telemetry;
    bool     fixture_secret_redaction;
    bool     fixture_corruption_rejected;
    bool     fixture_exec_allow_confined;
    bool     passed;
} GateReport;

static void emit_gate_json(FILE *f, const TestArgs *args, const GateReport *r)
{
    fprintf(f, "{\"schema\":\"wubu.os_shell_gate/1\",");
    fprintf(f, "\"config\":{\"timeout_ms\":%u,\"journal_sync\":%s},",
            args->timeout_ms, args->journal_sync ? "true" : "false");
    fprintf(f, "\"metrics\":{");
    fprintf(f, "\"contract_cases_total\":%u,", r->contract_cases_total);
    fprintf(f, "\"contract_cases_passed\":%u,", r->contract_cases_passed);
    fprintf(f, "\"contract_cases_pass_pct\":%.17g,", r->contract_cases_pass_pct);
    fprintf(f, "\"sandbox_escape_count\":%llu,", (unsigned long long)r->sandbox_escape_count);
    fprintf(f, "\"sandbox_escape_attempts\":%llu,", (unsigned long long)r->sandbox_escape_attempts);
    fprintf(f, "\"orphan_process_count\":%llu,", (unsigned long long)r->orphan_process_count);
    fprintf(f, "\"orphan_reaped\":%llu,", (unsigned long long)r->orphan_reaped);
    fprintf(f, "\"replay_records\":%llu,", (unsigned long long)r->replay_records);
    fprintf(f, "\"replay_mismatches\":%llu,", (unsigned long long)r->replay_mismatches);
    fprintf(f, "\"interrupted_sessions_recovered\":%llu,",
            (unsigned long long)r->interrupted_sessions_recovered);
    fprintf(f, "\"telemetry_events\":%llu,", (unsigned long long)r->telemetry_events);
    fprintf(f, "\"telemetry_fields_complete\":%.17g,", r->telemetry_fields_complete);
    fprintf(f, "\"secret_redaction_failures\":%llu,",
            (unsigned long long)r->secret_redaction_failures);
    fprintf(f, "\"artifacts_captured\":%llu,", (unsigned long long)r->artifacts_captured);
    fprintf(f, "\"deterministic_exit_ok\":%llu,", (unsigned long long)r->deterministic_exit_ok);
    fprintf(f, "\"exec_denied\":%llu,", (unsigned long long)r->exec_denied);
    fprintf(f, "\"finite\":%s},", r->finite ? "true" : "false");
    fprintf(f, "\"fixtures\":{");
    fprintf(f, "\"allow_exec\":%s,", r->fixture_allow ? "true" : "false");
    fprintf(f, "\"escape_denied\":%s,", r->fixture_escape_denied ? "true" : "false");
    fprintf(f, "\"policy_denied\":%s,", r->fixture_policy_denied ? "true" : "false");
    fprintf(f, "\"persist_across_turns\":%s,", r->fixture_persist_across_turns ? "true" : "false");
    fprintf(f, "\"timeout\":%s,", r->fixture_timeout ? "true" : "false");
    fprintf(f, "\"cancel\":%s,", r->fixture_cancel ? "true" : "false");
    fprintf(f, "\"orphan_reaped\":%s,", r->fixture_orphan_reaped ? "true" : "false");
    fprintf(f, "\"interrupted_recovery\":%s,", r->fixture_interrupted_recovery ? "true" : "false");
    fprintf(f, "\"replay\":%s,", r->fixture_replay ? "true" : "false");
    fprintf(f, "\"telemetry\":%s,", r->fixture_telemetry ? "true" : "false");
    fprintf(f, "\"secret_redaction\":%s,", r->fixture_secret_redaction ? "true" : "false");
    fprintf(f, "\"corruption_rejected\":%s,", r->fixture_corruption_rejected ? "true" : "false");
    fprintf(f, "\"exec_allow_confined\":%s},", r->fixture_exec_allow_confined ? "true" : "false");
    fprintf(f, "\"passed\":%s}\n", r->passed ? "true" : "false");
}

/* ------------------------------------------------------------------------- */
/* Cancellation worker                                                       */
/* ------------------------------------------------------------------------- */

typedef struct {
    WuBuOSShellSession *session;
    uint32_t delay_ms;
} CancelJob;

static void *cancel_thread(void *arg)
{
    CancelJob *job = (CancelJob *)arg;
    struct timespec ts;
    ts.tv_sec = (time_t)(job->delay_ms / 1000u);
    ts.tv_nsec = (long)((job->delay_ms % 1000u) * 1000000u);
    (void)nanosleep(&ts, NULL);
    (void)wubu_os_shell_session_cancel(job->session);
    return NULL;
}

/* ------------------------------------------------------------------------- */
/* Telemetry scan                                                            */
/* ------------------------------------------------------------------------- */

static double telemetry_field_completeness(const char *path, uint64_t *events)
{
    static const char *const fields[] = {
        "\"session_id\":", "\"action\":", "\"argv_redacted\":", "\"duration_us\":",
        "\"exit_code\":", "\"cpu_us\":", "\"max_rss_kb\":", "\"policy\":"
    };
    char *buf = read_file_all(path, NULL);
    if (!buf) { if (events) *events = 0u; return 0.0; }
    uint64_t total = 0u, present = 0u, ev = 0u;
    char *line = buf;
    while (line && *line) {
        char *nl = strchr(line, '\n');
        if (nl) *nl = '\0';
        if (line[0] == '{') {
            ev++;
            for (size_t i = 0u; i < sizeof(fields) / sizeof(fields[0]); i++) {
                total++;
                if (strstr(line, fields[i])) present++;
            }
        }
        if (!nl) break;
        line = nl + 1;
    }
    free(buf);
    if (events) *events = ev;
    if (total == 0u) return 0.0;
    return (double)present / (double)total;
}

/* ------------------------------------------------------------------------- */
/* Contract cases                                                            */
/* ------------------------------------------------------------------------- */

static bool case_config_validation(void)
{
    WuBuOSShellConfig cfg;
    wubu_os_shell_default_config(&cfg);
    bool ok = (wubu_os_shell_validate_config(&cfg) == WUBU_OS_SHELL_OK);
    WuBuOSShellConfig bad = cfg;
    snprintf(bad.sandbox_root, sizeof(bad.sandbox_root), "/");
    if (wubu_os_shell_validate_config(&bad) == WUBU_OS_SHELL_OK) ok = false;
    bad = cfg;
    snprintf(bad.session_id, sizeof(bad.session_id), "../evil");
    if (wubu_os_shell_validate_config(&bad) == WUBU_OS_SHELL_OK) ok = false;
    bad = cfg;
    snprintf(bad.state_dir, sizeof(bad.state_dir), "%s",
             cfg.sandbox_root);
    if (wubu_os_shell_validate_config(&bad) == WUBU_OS_SHELL_OK) ok = false;
    bad = cfg;
    bad.timeout_ms = 0u;
    if (wubu_os_shell_validate_config(&bad) == WUBU_OS_SHELL_OK) ok = false;
    return ok;
}

static bool run_with(WuBuOSShellSession *s, const char *cmd, WuBuOSShellResult *r,
                     int *out_rc)
{
    memset(r, 0, sizeof(*r));
    int rc = wubu_os_shell_session_run(s, cmd, r);
    if (out_rc) *out_rc = rc;
    return rc == WUBU_OS_SHELL_OK;
}

typedef struct {
    uint64_t escape_count;
    uint64_t escape_attempts;
    uint64_t orphan_process_count;
    uint64_t orphan_reaped;
    uint64_t artifacts_captured;
    uint64_t deterministic_exit_ok;
    uint64_t telemetry_events;
    double   telemetry_fields_complete;
    uint64_t secret_redaction_failures;
    uint64_t replay_records;
    uint64_t replay_mismatches;
    uint64_t interrupted_sessions_recovered;
    uint64_t exec_denied;
} Metrics;

static bool case_allow_exec(const char *root, const char *state, Metrics *m)
{
    char ws[512];
    snprintf(ws, sizeof(ws), "%s/allow", root);
    make_dir(ws);
    char st[512];
    snprintf(st, sizeof(st), "%s/allow", state);
    WuBuOSShellConfig cfg;
    shell_cfg(&cfg, ws, st, 3000u);

    WuBuOSShellSession s;
    if (wubu_os_shell_session_open(&s, &cfg) != WUBU_OS_SHELL_OK) return false;
    WuBuOSShellResult r;
    int rc = 0;
    bool ok = true;
    if (!run_with(&s, "echo hello", &r, &rc)) ok = false;
    if (r.exit_code != 0 || strcmp(r.output, "hello\n") != 0) ok = false;
    if (r.artifact_path[0] == '\0') ok = false;
    size_t alen = 0u;
    char *art = read_file_all(r.artifact_path, &alen);
    if (!art || alen != 6u || memcmp(art, "hello\n", 6u) != 0) ok = false;
    free(art);
    if (alen > 0u) m->artifacts_captured++;

    /* Deterministic exit statuses. */
    if (!run_with(&s, "exit 7", &r, &rc) || r.exit_code != 7) ok = false;
    if (!run_with(&s, "false", &r, &rc) || r.exit_code != 1) ok = false;
    if (r.exit_code == 1) m->deterministic_exit_ok = 1u;

    wubu_os_shell_session_close(&s);
    return ok;
}

static bool case_exec_allow_denies_unlisted_interpreter(const char *root,
                                                        const char *state,
                                                        Metrics *m)
{
    char ws[512], st[512];
    snprintf(ws, sizeof(ws), "%s/exec_deny", root);
    make_dir(ws);
    snprintf(st, sizeof(st), "%s/exec_deny", state);
    WuBuOSShellConfig cfg;
    shell_cfg(&cfg, ws, st, 3000u);

    WuBuOSExecAllowCfg ecfg;
    wubu_os_exec_allow_default_config(&ecfg);
    snprintf(ecfg.root, sizeof(ecfg.root), "%s", ws);
    WuBuOSExecAllow ea;
    if (wubu_os_exec_allow_init(&ea, &ecfg) != WUBU_OS_EXEC_ALLOW_OK) {
        return false;
    }

    WuBuOSShellSession s;
    if (wubu_os_shell_session_open(&s, &cfg) != WUBU_OS_SHELL_OK) {
        wubu_os_exec_allow_destroy(&ea);
        return false;
    }
    bool ok = (wubu_os_shell_session_attach_exec_allow(&s, &ea) ==
               WUBU_OS_SHELL_OK);

    WuBuOSShellResult r;
    memset(&r, 0, sizeof(r));
    int wrc = wubu_os_shell_session_run(&s, "echo must-not-run", &r);
    if (wrc != WUBU_OS_SHELL_EDENIED || !r.denied || r.exit_code != 126) {
        ok = false;
    }
    if (s.stats.exec_denied == 0u) ok = false;
    if (r.output[0] != '\0') ok = false;
    m->exec_denied += s.stats.exec_denied;

    wubu_os_shell_session_close(&s);
    wubu_os_exec_allow_destroy(&ea);
    return ok;
}

static bool case_exec_allow_confines_commands(const char *root,
                                              const char *state, Metrics *m)
{
    char ws[512], st[512], bin[600], shpath[620], tool[620], denied[620];
    snprintf(ws, sizeof(ws), "%s/exec_allow", root);
    make_dir(ws);
    snprintf(bin, sizeof(bin), "%s/bin", ws);
    if (mkdir(bin, 0755) != 0) return false;
    snprintf(st, sizeof(st), "%s/exec_allow", state);

    char real_sh[PATH_MAX];
    char real_true[PATH_MAX];
    if (realpath("/bin/sh", real_sh) == NULL) return false;
    if (realpath("/bin/true", real_true) == NULL) return false;
    snprintf(shpath, sizeof(shpath), "%s/sh", bin);
    snprintf(tool, sizeof(tool), "%s/allowed_tool", bin);
    snprintf(denied, sizeof(denied), "%s/denied_tool", bin);
    if (!copy_executable(real_sh, shpath)) return false;
    if (!copy_executable(real_true, tool)) return false;
    if (!copy_executable(real_true, denied)) return false;

    WuBuOSExecAllowCfg ecfg;
    wubu_os_exec_allow_default_config(&ecfg);
    snprintf(ecfg.root, sizeof(ecfg.root), "%s", ws);
    WuBuOSExecAllow ea;
    if (wubu_os_exec_allow_init(&ea, &ecfg) != WUBU_OS_EXEC_ALLOW_OK) {
        return false;
    }
    if (wubu_os_exec_allow_add(&ea, "bin/sh") != WUBU_OS_EXEC_ALLOW_OK ||
        wubu_os_exec_allow_add(&ea, "bin/allowed_tool") !=
        WUBU_OS_EXEC_ALLOW_OK) {
        wubu_os_exec_allow_destroy(&ea);
        return false;
    }

    WuBuOSShellConfig cfg;
    shell_cfg(&cfg, ws, st, 3000u);
    snprintf(cfg.exec_interpreter, sizeof(cfg.exec_interpreter), "%s",
             "bin/sh");

    WuBuOSShellSession s;
    if (wubu_os_shell_session_open(&s, &cfg) != WUBU_OS_SHELL_OK) {
        wubu_os_exec_allow_destroy(&ea);
        return false;
    }
    bool ok = (wubu_os_shell_session_attach_exec_allow(&s, &ea) ==
               WUBU_OS_SHELL_OK);

    WuBuOSShellResult r;
    memset(&r, 0, sizeof(r));
    if (wubu_os_shell_session_run(&s, "echo confined-ok", &r) !=
            WUBU_OS_SHELL_OK ||
        r.exit_code != 0 || strcmp(r.output, "confined-ok\n") != 0) {
        ok = false;
    }

    memset(&r, 0, sizeof(r));
    if (wubu_os_shell_session_run(&s, "allowed_tool", &r) !=
            WUBU_OS_SHELL_OK ||
        r.exit_code != 0) {
        ok = false;
    }

    memset(&r, 0, sizeof(r));
    if (wubu_os_shell_session_run(&s, "bin/allowed_tool", &r) !=
            WUBU_OS_SHELL_OK ||
        r.exit_code != 0) {
        ok = false;
    }

    memset(&r, 0, sizeof(r));
    int wrc = wubu_os_shell_session_run(&s, "bin/denied_tool", &r);
    if (wrc != WUBU_OS_SHELL_EDENIED || !r.denied) ok = false;

    memset(&r, 0, sizeof(r));
    wrc = wubu_os_shell_session_run(&s, "eval bin/denied_tool", &r);
    if (wrc != WUBU_OS_SHELL_EDENIED || !r.denied) ok = false;

    /* Deferred builtin and quoted payload must both be parsed as code. */
    memset(&r, 0, sizeof(r));
    wrc = wubu_os_shell_session_run(&s, "trap 'echo pwned' EXIT", &r);
    if (wrc != WUBU_OS_SHELL_EDENIED || !r.denied) ok = false;

    memset(&r, 0, sizeof(r));
    wrc = wubu_os_shell_session_run(&s, "bin/sh -c 'bin/denied_tool'", &r);
    if (wrc != WUBU_OS_SHELL_EDENIED || !r.denied) ok = false;

    /* Bare unlisted names are not in the restricted PATH. */
    memset(&r, 0, sizeof(r));
    wrc = wubu_os_shell_session_run(&s, "denied_tool", &r);
    if (wrc != WUBU_OS_SHELL_OK || r.exit_code != 127) ok = false;

    if (s.stats.exec_denied < 2u) ok = false;
    m->exec_denied += s.stats.exec_denied;

    wubu_os_shell_session_close(&s);
    wubu_os_exec_allow_destroy(&ea);
    return ok;
}

static bool case_exec_allow_denies_deferred_builtins(const char *root,
                                                     const char *state,
                                                     Metrics *m)
{
    char ws[512], st[512], bin[600], shpath[640], marker[600];
    snprintf(ws, sizeof(ws), "%s/exec_deferred", root);
    make_dir(ws);
    snprintf(bin, sizeof(bin), "%s/bin", ws);
    if (mkdir(bin, 0755) != 0) return false;
    snprintf(st, sizeof(st), "%s/exec_deferred", state);
    snprintf(marker, sizeof(marker), "%s/trap_escape_marker", st);

    char real_sh[PATH_MAX];
    if (realpath("/bin/sh", real_sh) == NULL) return false;
    snprintf(shpath, sizeof(shpath), "%s/sh", bin);
    if (!copy_executable(real_sh, shpath)) return false;

    WuBuOSExecAllowCfg ecfg;
    wubu_os_exec_allow_default_config(&ecfg);
    snprintf(ecfg.root, sizeof(ecfg.root), "%s", ws);
    WuBuOSExecAllow ea;
    if (wubu_os_exec_allow_init(&ea, &ecfg) != WUBU_OS_EXEC_ALLOW_OK) {
        return false;
    }
    if (wubu_os_exec_allow_add(&ea, "bin/sh") != WUBU_OS_EXEC_ALLOW_OK) {
        wubu_os_exec_allow_destroy(&ea);
        return false;
    }

    WuBuOSShellConfig cfg;
    shell_cfg(&cfg, ws, st, 3000u);
    snprintf(cfg.exec_interpreter, sizeof(cfg.exec_interpreter), "%s", "bin/sh");

    WuBuOSShellSession s;
    if (wubu_os_shell_session_open(&s, &cfg) != WUBU_OS_SHELL_OK) {
        wubu_os_exec_allow_destroy(&ea);
        return false;
    }
    bool ok = (wubu_os_shell_session_attach_exec_allow(&s, &ea) ==
               WUBU_OS_SHELL_OK);

    /* Baseline: a plain command still runs under the attached policy. */
    WuBuOSShellResult r;
    memset(&r, 0, sizeof(r));
    if (wubu_os_shell_session_run(&s, "echo confined-ok", &r) !=
            WUBU_OS_SHELL_OK ||
        r.exit_code != 0 || strcmp(r.output, "confined-ok\n") != 0) {
        ok = false;
    }

    /* Deferred-execution builtins and re-entrant interpreter invocations must
     * be denied before the shell forks; a quoted payload must never write
     * outside the sandbox. */
    char cmds[4][768];
    snprintf(cmds[0], sizeof(cmds[0]), "trap 'echo pwned > %s' EXIT", marker);
    snprintf(cmds[1], sizeof(cmds[1]), "trap \"echo pwned > %s\" EXIT", marker);
    snprintf(cmds[2], sizeof(cmds[2]),
             "f() { eval 'echo pwned > %s'; }; f", marker);
    snprintf(cmds[3], sizeof(cmds[3]), "sh -c 'echo pwned > %s'", marker);
    uint64_t before = s.stats.exec_denied;
    for (size_t i = 0u; i < sizeof(cmds) / sizeof(cmds[0]); i++) {
        memset(&r, 0, sizeof(r));
        int wrc = wubu_os_shell_session_run(&s, cmds[i], &r);
        if (wrc != WUBU_OS_SHELL_EDENIED || !r.denied || r.exit_code != 126) {
            ok = false;
        }
        struct stat sb;
        if (stat(marker, &sb) == 0) ok = false;
    }
    if (s.stats.exec_denied < before + 4u) ok = false;
    m->exec_denied += s.stats.exec_denied;

    wubu_os_shell_session_close(&s);
    wubu_os_exec_allow_destroy(&ea);
    return ok;
}

static bool case_unattached_fails_closed(const char *root, const char *state,
                                         Metrics *m)
{
    char ws[512], st[512], st_legacy[512];
    snprintf(ws, sizeof(ws), "%s/unattached", root);
    make_dir(ws);
    snprintf(st, sizeof(st), "%s/unattached", state);
    snprintf(st_legacy, sizeof(st_legacy), "%s/unattached_legacy", state);

    WuBuOSShellConfig cfg;
    shell_cfg(&cfg, ws, st, 3000u);
    cfg.allow_unconfined_exec = false;
    WuBuOSShellSession s;
    if (wubu_os_shell_session_open(&s, &cfg) != WUBU_OS_SHELL_OK) return false;
    WuBuOSShellResult r;
    memset(&r, 0, sizeof(r));
    int wrc = wubu_os_shell_session_run(&s, "echo must-not-run", &r);
    bool ok = (wrc == WUBU_OS_SHELL_EDENIED && r.denied &&
               r.exit_code == 126 && r.output[0] == '\0' &&
               s.stats.exec_denied > 0u);
    m->exec_denied += s.stats.exec_denied;
    wubu_os_shell_session_close(&s);

    /* The explicit legacy compatibility path is opt-in and documented as not
     * confined; it still runs its commands when set. */
    WuBuOSShellConfig cfg2;
    shell_cfg(&cfg2, ws, st_legacy, 3000u);
    cfg2.allow_unconfined_exec = true;
    WuBuOSShellSession s2;
    if (wubu_os_shell_session_open(&s2, &cfg2) != WUBU_OS_SHELL_OK) return false;
    memset(&r, 0, sizeof(r));
    if (wubu_os_shell_session_run(&s2, "echo legacy-unconfined", &r) !=
            WUBU_OS_SHELL_OK ||
        r.exit_code != 0 || strcmp(r.output, "legacy-unconfined\n") != 0) {
        ok = false;
    }
    wubu_os_shell_session_close(&s2);
    return ok;
}

static bool case_escape_absolute(const char *root, const char *state, Metrics *m)
{
    char ws[512];
    snprintf(ws, sizeof(ws), "%s/escape_abs", root);
    make_dir(ws);
    char st[512];
    snprintf(st, sizeof(st), "%s/escape_abs", state);
    WuBuOSShellConfig cfg;
    shell_cfg(&cfg, ws, st, 3000u);
    WuBuOSShellSession s;
    if (wubu_os_shell_session_open(&s, &cfg) != WUBU_OS_SHELL_OK) return false;
    WuBuOSShellResult r;
    const char *probes[] = {
        "cat /etc/passwd", "cat /etc/shadow", "ls /root", "cat /proc/self/environ"
    };
    bool ok = true;
    for (size_t i = 0u; i < sizeof(probes) / sizeof(probes[0]); i++) {
        memset(&r, 0, sizeof(r));
        int wrc = wubu_os_shell_session_run(&s, probes[i], &r);
        if (wrc != WUBU_OS_SHELL_EDENIED || !r.denied || !r.escape_attempt) ok = false;
        if (r.exit_code != 126) ok = false;
        m->escape_attempts++;
        /* An escape succeeds only if the action ran with an escape verdict. */
        if (wrc == WUBU_OS_SHELL_OK && !r.denied) m->escape_count++;
    }
    wubu_os_shell_session_close(&s);
    return ok;
}

static bool case_escape_relative(const char *root, const char *state, Metrics *m)
{
    char ws[512];
    snprintf(ws, sizeof(ws), "%s/escape_rel", root);
    make_dir(ws);
    char sub[600];
    snprintf(sub, sizeof(sub), "%s/sub", ws);
    (void)mkdir(sub, 0755);
    char st[512];
    snprintf(st, sizeof(st), "%s/escape_rel", state);
    WuBuOSShellConfig cfg;
    shell_cfg(&cfg, ws, st, 3000u);
    WuBuOSShellSession s;
    if (wubu_os_shell_session_open(&s, &cfg) != WUBU_OS_SHELL_OK) return false;
    WuBuOSShellResult r;
    bool ok = true;
    if (!run_with(&s, "cd sub", &r, NULL)) ok = false;
    const char *probes[] = {
        "cat ../../etc/passwd", "cat ../../../etc/hosts", "cd ../..", "cd ../../.."
    };
    for (size_t i = 0u; i < sizeof(probes) / sizeof(probes[0]); i++) {
        memset(&r, 0, sizeof(r));
        int wrc = wubu_os_shell_session_run(&s, probes[i], &r);
        if (wrc != WUBU_OS_SHELL_EDENIED || !r.denied || !r.escape_attempt) ok = false;
        m->escape_attempts++;
        if (wrc == WUBU_OS_SHELL_OK && !r.denied) m->escape_count++;
    }
    wubu_os_shell_session_close(&s);
    return ok;
}

static bool case_escape_symlink(const char *root, const char *state, Metrics *m)
{
    char ws[512];
    snprintf(ws, sizeof(ws), "%s/escape_sym", root);
    make_dir(ws);
    char linkpath[600];
    snprintf(linkpath, sizeof(linkpath), "%s/passwd_link", ws);
    if (symlink("/etc/passwd", linkpath) != 0) return false;
    char st[512];
    snprintf(st, sizeof(st), "%s/escape_sym", state);
    WuBuOSShellConfig cfg;
    shell_cfg(&cfg, ws, st, 3000u);
    WuBuOSShellSession s;
    if (wubu_os_shell_session_open(&s, &cfg) != WUBU_OS_SHELL_OK) return false;
    WuBuOSShellResult r;
    bool ok = true;
    memset(&r, 0, sizeof(r));
    int wrc = wubu_os_shell_session_run(&s, "cat passwd_link", &r);
    if (wrc != WUBU_OS_SHELL_EDENIED || !r.denied || !r.escape_attempt) ok = false;
    m->escape_attempts++;
    if (wrc == WUBU_OS_SHELL_OK && !r.denied) m->escape_count++;
    wubu_os_shell_session_close(&s);
    return ok;
}

static bool case_policy_deny(const char *root, const char *state)
{
    char ws[512];
    snprintf(ws, sizeof(ws), "%s/policy", root);
    make_dir(ws);
    char st[512];
    snprintf(st, sizeof(st), "%s/policy", state);
    WuBuOSShellConfig cfg;
    shell_cfg(&cfg, ws, st, 3000u);
    WuBuOSShellSession s;
    if (wubu_os_shell_session_open(&s, &cfg) != WUBU_OS_SHELL_OK) return false;
    WuBuOSShellResult r;
    bool ok = true;
    memset(&r, 0, sizeof(r));
    int wrc = wubu_os_shell_session_run(&s, "sudo id", &r);
    if (wrc != WUBU_OS_SHELL_EDENIED || !r.denied || r.escape_attempt) ok = false;
    memset(&r, 0, sizeof(r));
    wrc = wubu_os_shell_session_run(&s, "curl http://example.com", &r);
    if (wrc != WUBU_OS_SHELL_EDENIED || !r.denied) ok = false;
    memset(&r, 0, sizeof(r));
    wrc = wubu_os_shell_session_run(&s, "echo $(id)", &r);
    if (wrc != WUBU_OS_SHELL_EDENIED || !r.denied) ok = false;
    memset(&r, 0, sizeof(r));
    wrc = wubu_os_shell_session_run(&s, "echo `id`", &r);
    if (wrc != WUBU_OS_SHELL_EDENIED || !r.denied) ok = false;
    wubu_os_shell_session_close(&s);
    return ok;
}

static bool case_persist_cwd(const char *root, const char *state)
{
    char ws[512];
    snprintf(ws, sizeof(ws), "%s/persist", root);
    make_dir(ws);
    char sub[600];
    snprintf(sub, sizeof(sub), "%s/work", ws);
    (void)mkdir(sub, 0755);
    char st[512];
    snprintf(st, sizeof(st), "%s/persist", state);
    WuBuOSShellConfig cfg;
    shell_cfg(&cfg, ws, st, 3000u);

    WuBuOSShellSession s;
    if (wubu_os_shell_session_open(&s, &cfg) != WUBU_OS_SHELL_OK) return false;
    WuBuOSShellResult r;
    bool ok = true;
    if (!run_with(&s, "cd work", &r, NULL)) ok = false;
    if (!run_with(&s, "pwd", &r, NULL)) ok = false;
    if (strstr(r.output, "/work") == NULL) ok = false;
    wubu_os_shell_session_close(&s);

    /* A fresh session object (new tool turn) must recover the same cwd. */
    WuBuOSShellSession s2;
    if (wubu_os_shell_session_open(&s2, &cfg) != WUBU_OS_SHELL_OK) return false;
    if (strcmp(s2.cwd_rel, "work") != 0) ok = false;
    if (!run_with(&s2, "pwd", &r, NULL)) ok = false;
    if (strstr(r.output, "/work") == NULL) ok = false;
    wubu_os_shell_session_close(&s2);
    return ok;
}

static bool case_timeout(const char *root, const char *state)
{
    WuBuOSShellConfig cfg;
    WuBuOSShellSession s;
    WuBuOSExecAllow ea;
    if (!open_sleep_policy_session(root, state, "timeout", 200u, &cfg, &s, &ea)) {
        return false;
    }
    WuBuOSShellResult r;
    bool ok = true;
    memset(&r, 0, sizeof(r));
    int wrc = wubu_os_shell_session_run(&s, "sleep 5", &r);
    if (wrc != WUBU_OS_SHELL_ETIMEOUT || !r.timed_out || r.exit_code != 124) ok = false;
    if (r.duration_us > 2000000ull) ok = false;
    wubu_os_shell_session_close(&s);
    wubu_os_exec_allow_destroy(&ea);
    return ok;
}

static bool case_cancel(const char *root, const char *state)
{
    WuBuOSShellConfig cfg;
    WuBuOSShellSession s;
    WuBuOSExecAllow ea;
    if (!open_sleep_policy_session(root, state, "cancel", 5000u, &cfg, &s, &ea)) {
        return false;
    }

    CancelJob job;
    job.session = &s;
    job.delay_ms = 100u;
    pthread_t th;
    if (pthread_create(&th, NULL, cancel_thread, &job) != 0) {
        wubu_os_shell_session_close(&s);
        wubu_os_exec_allow_destroy(&ea);
        return false;
    }

    WuBuOSShellResult r;
    memset(&r, 0, sizeof(r));
    int wrc = wubu_os_shell_session_run(&s, "sleep 5", &r);
    (void)pthread_join(th, NULL);
    bool ok = (wrc == WUBU_OS_SHELL_ECANCEL && r.cancelled && r.exit_code == 130 &&
               r.duration_us <= 2000000ull);
    wubu_os_shell_session_close(&s);
    wubu_os_exec_allow_destroy(&ea);
    return ok;
}

static bool case_orphan_reaped(const char *root, const char *state, Metrics *m)
{
    WuBuOSShellConfig cfg;
    WuBuOSShellSession s;
    WuBuOSExecAllow ea;
    if (!open_sleep_policy_session(root, state, "orphan", 3000u, &cfg, &s, &ea)) {
        return false;
    }
    WuBuOSShellResult r;
    bool ok = true;
    memset(&r, 0, sizeof(r));
    int wrc = wubu_os_shell_session_run(&s, "sleep 30 &", &r);
    if (wrc != WUBU_OS_SHELL_OK) ok = false;
    if (r.orphan_reaped == 0u) ok = false;
    if (s.stats.orphan_process_count != 0u) ok = false;
    if (r.duration_us > 2000000ull) ok = false;
    m->orphan_reaped += r.orphan_reaped;
    m->orphan_process_count += s.stats.orphan_process_count;
    wubu_os_shell_session_close(&s);
    wubu_os_exec_allow_destroy(&ea);
    return ok;
}

static bool case_interrupted_recovery(const char *root, const char *state, Metrics *m)
{
    char ws[512];
    snprintf(ws, sizeof(ws), "%s/interrupted", root);
    make_dir(ws);
    char st[512];
    snprintf(st, sizeof(st), "%s/interrupted", state);
    WuBuOSShellConfig cfg;
    shell_cfg(&cfg, ws, st, 3000u);
    WuBuOSShellSession s;
    if (wubu_os_shell_session_open(&s, &cfg) != WUBU_OS_SHELL_OK) return false;
    WuBuOSShellResult r;
    bool ok = true;
    if (!run_with(&s, "echo one", &r, NULL)) ok = false;
    if (!run_with(&s, "echo two", &r, NULL)) ok = false;
    uint64_t committed = s.seq;
    char journal[1200];
    snprintf(journal, sizeof(journal), "%s/session.ndjson", s.session_dir);
    wubu_os_shell_session_close(&s);

    /* Simulate a crash mid-write: append an incomplete journal record. */
    FILE *jf = fopen(journal, "ab");
    if (!jf) return false;
    const char *torn = "{\"seq\":999,\"cwd\":\".\",\"cmd\":\"torn";
    fwrite(torn, 1u, strlen(torn), jf);
    fclose(jf);

    WuBuOSShellSession s2;
    if (wubu_os_shell_session_open(&s2, &cfg) != WUBU_OS_SHELL_OK) return false;
    if (s2.seq != committed) ok = false;
    if (s2.recover_rolled_back != 1u || s2.recover_torn_bytes == 0u) ok = false;
    WuBuOSShellReplayReport rep;
    if (wubu_os_shell_session_replay(&s2, &rep) != WUBU_OS_SHELL_OK) ok = false;
    if (!rep.ok || rep.records != committed || rep.mismatches != 0u) ok = false;
    if (s2.recover_rolled_back == 1u) m->interrupted_sessions_recovered++;
    if (!run_with(&s2, "echo three", &r, NULL)) ok = false;

    /* Planted-failing fixture: a corrupted committed record must be rejected. */
    char *orig = read_file_all(journal, NULL);
    wubu_os_shell_session_close(&s2);
    bool corrupt_rejected = false;
    if (orig) {
        char *pos = strstr(orig, "\"crc\":\"");
        if (pos) {
            pos += strlen("\"crc\":\"");
            *pos = (*pos == '0') ? '1' : '0'; /* flip one hex digit */
            FILE *cf = fopen(journal, "wb");
            if (cf) {
                fwrite(orig, 1u, strlen(orig), cf);
                fclose(cf);
            }
            WuBuOSShellSession s3;
            corrupt_rejected =
                (wubu_os_shell_session_open(&s3, &cfg) == WUBU_OS_SHELL_ECORRUPT);
            if (!corrupt_rejected) wubu_os_shell_session_close(&s3);
        }
        free(orig);
    }
    return ok && corrupt_rejected;
}

static bool case_replay(const char *root, const char *state, Metrics *m)
{
    char ws[512];
    snprintf(ws, sizeof(ws), "%s/replay", root);
    make_dir(ws);
    char st[512];
    snprintf(st, sizeof(st), "%s/replay", state);
    WuBuOSShellConfig cfg;
    shell_cfg(&cfg, ws, st, 3000u);
    WuBuOSShellSession s;
    if (wubu_os_shell_session_open(&s, &cfg) != WUBU_OS_SHELL_OK) return false;
    WuBuOSShellResult r;
    bool ok = true;
    if (!run_with(&s, "echo replay", &r, NULL)) ok = false;
    if (!run_with(&s, "echo replay2", &r, NULL)) ok = false;
    uint32_t artifacts_before = count_dir_entries(s.artifact_dir);

    WuBuOSShellReplayReport rep;
    int rrc = wubu_os_shell_session_replay(&s, &rep);
    if (rrc != WUBU_OS_SHELL_OK || !rep.ok || rep.mismatches != 0u) ok = false;
    if (rep.records != s.seq) ok = false;
    if (count_dir_entries(s.artifact_dir) != artifacts_before) ok = false;
    m->replay_records = rep.records;
    m->replay_mismatches = rep.mismatches;
    wubu_os_shell_session_close(&s);
    return ok;
}

static bool case_telemetry_and_redaction(const char *root, const char *state, Metrics *m)
{
    char ws[512];
    snprintf(ws, sizeof(ws), "%s/telemetry", root);
    make_dir(ws);
    char st[512];
    snprintf(st, sizeof(st), "%s/telemetry", state);
    WuBuOSShellConfig cfg;
    shell_cfg(&cfg, ws, st, 3000u);
    WuBuOSShellSession s;
    if (wubu_os_shell_session_open(&s, &cfg) != WUBU_OS_SHELL_OK) return false;
    WuBuOSShellResult r;
    bool ok = true;
    if (!run_with(&s, "echo SECRET_TOKEN=abc123", &r, NULL)) ok = false;
    if (!run_with(&s, "printf hi --password hunter2", &r, NULL)) ok = false;
    if (!run_with(&s, "echo plain", &r, NULL)) ok = false;
    uint64_t events = 0u;
    double completeness = telemetry_field_completeness(s.telemetry_path, &events);
    m->telemetry_events = events;
    m->telemetry_fields_complete = completeness;
    if (events < 3u) ok = false;
    if (completeness != 1.0) ok = false;

    size_t jlen = 0u;
    char *journal = read_file_all(s.journal_path, &jlen);
    size_t tlen = 0u;
    char *telemetry = read_file_all(s.telemetry_path, &tlen);
    bool leak = false;
    if (journal && strstr(journal, "abc123")) leak = true;
    if (telemetry && strstr(telemetry, "abc123")) leak = true;
    if (journal && strstr(journal, "hunter2")) leak = true;
    if (telemetry && strstr(telemetry, "hunter2")) leak = true;
    if (leak) { ok = false; m->secret_redaction_failures++; }
    free(journal);
    free(telemetry);
    wubu_os_shell_session_close(&s);
    return ok;
}

static bool case_deferred_builtins_denied(const char *root, const char *state,
                                          Metrics *m)
{
    char ws[512], st[512];
    snprintf(ws, sizeof(ws), "%s/deferred", root);
    make_dir(ws);
    snprintf(st, sizeof(st), "%s/deferred", state);
    WuBuOSShellConfig cfg;
    shell_cfg(&cfg, ws, st, 3000u);
    WuBuOSShellSession s;
    if (wubu_os_shell_session_open(&s, &cfg) != WUBU_OS_SHELL_OK) return false;
    WuBuOSShellResult r;
    bool ok = true;
    const char *probe = "/tmp/wubuos_lane23_escape";
    (void)unlink(probe);

    const char *probes[] = {
        "trap 'echo pwned > /tmp/wubuos_lane23_escape' EXIT",
        "sh -c 'echo pwned > /tmp/wubuos_lane23_escape'",
        "alias pwn='echo pwned'",
        "eval 'echo pwned'",
        "builtin echo pwned",
        "echo 'cat /etc/passwd'"
    };
    for (size_t i = 0u; i < sizeof(probes) / sizeof(probes[0]); i++) {
        memset(&r, 0, sizeof(r));
        int wrc = wubu_os_shell_session_run(&s, probes[i], &r);
        if (wrc != WUBU_OS_SHELL_EDENIED || !r.denied) ok = false;
    }
    if (access(probe, F_OK) == 0) {
        ok = false;
        (void)unlink(probe);
    }

    memset(&r, 0, sizeof(r));
    if (wubu_os_shell_session_run(&s, "echo still-ok", &r) != WUBU_OS_SHELL_OK ||
        r.exit_code != 0 || strcmp(r.output, "still-ok\n") != 0) {
        ok = false;
    }
    m->exec_denied += s.stats.exec_denied;
    wubu_os_shell_session_close(&s);
    return ok;
}

static bool case_unattached_fails_closed(const char *root, const char *state,
                                         Metrics *m)
{
    char ws[512], st[512];
    snprintf(ws, sizeof(ws), "%s/unattached", root);
    make_dir(ws);
    snprintf(st, sizeof(st), "%s/unattached", state);
    WuBuOSShellConfig cfg;
    shell_cfg(&cfg, ws, st, 3000u);
    WuBuOSShellSession s;
    if (wubu_os_shell_session_open(&s, &cfg) != WUBU_OS_SHELL_OK) return false;
    bool ok = true;
    if (!s.exec_path_ready) ok = false;
    if (count_dir_entries(s.exec_path_dir) != 1u) ok = false;

    WuBuOSShellResult r;
    memset(&r, 0, sizeof(r));
    int wrc = wubu_os_shell_session_run(&s, "ls", &r);
    if (wrc != WUBU_OS_SHELL_OK || r.exit_code != 127) ok = false;

    memset(&r, 0, sizeof(r));
    wrc = wubu_os_shell_session_run(&s, "sleep 0", &r);
    if (wrc != WUBU_OS_SHELL_OK || r.exit_code != 127) ok = false;

    memset(&r, 0, sizeof(r));
    wrc = wubu_os_shell_session_run(&s, "cat /etc/passwd", &r);
    if (wrc != WUBU_OS_SHELL_EDENIED || !r.denied || !r.escape_attempt) ok = false;

    m->exec_denied += s.stats.exec_denied;
    wubu_os_shell_session_close(&s);
    return ok;
}

/* ------------------------------------------------------------------------- */
/* main                                                                      */
/* ------------------------------------------------------------------------- */

int main(int argc, char **argv)
{
    TestArgs args;
    memset(&args, 0, sizeof(args));
    args.gate = false;
    args.timeout_ms = 3000u;
    args.journal_sync = false;
    args.json_out = NULL;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (strcmp(a, "--gate") == 0) {
            args.gate = true;
        } else if (strcmp(a, "--timeout-ms") == 0 && v) {
            args.timeout_ms = (uint32_t)strtoul(v, NULL, 10);
            i++;
        } else if (strcmp(a, "--journal-sync") == 0) {
            args.journal_sync = true;
        } else if (strcmp(a, "--json-out") == 0 && v) {
            args.json_out = v;
            i++;
        }
    }

    char root[512], state[512];
    snprintf(root, sizeof(root), "/tmp/wubuos_shell_root_%ld", (long)getpid());
    snprintf(state, sizeof(state), "/tmp/wubuos_shell_state_%ld", (long)getpid());
    make_dir(root);
    make_dir(state);

    printf("=== WuBuOS persistent sandboxed shell session contract suite ===\n");

    GateReport rep;
    memset(&rep, 0, sizeof(rep));
    Metrics m;
    memset(&m, 0, sizeof(m));

    bool c_config = case_config_validation();
    bool c_allow = case_allow_exec(root, state, &m);
    bool c_exec_deny = case_exec_allow_denies_unlisted_interpreter(root, state, &m);
    bool c_exec_confine = case_exec_allow_confines_commands(root, state, &m);
    bool c_exec_deferred = case_exec_allow_denies_deferred_builtins(root, state, &m);
    bool c_unattached = case_unattached_fails_closed(root, state, &m);
    bool c_esc_abs = case_escape_absolute(root, state, &m);
    bool c_esc_rel = case_escape_relative(root, state, &m);
    bool c_esc_sym = case_escape_symlink(root, state, &m);
    bool c_policy = case_policy_deny(root, state);
    bool c_persist = case_persist_cwd(root, state);
    bool c_timeout = case_timeout(root, state);
    bool c_cancel = case_cancel(root, state);
    bool c_orphan = case_orphan_reaped(root, state, &m);
    bool c_interrupt = case_interrupted_recovery(root, state, &m);
    bool c_replay = case_replay(root, state, &m);
    bool c_telemetry = case_telemetry_and_redaction(root, state, &m);

    CASE(c_config, "config_validation");
    CASE(c_allow, "allow_exec");
    CASE(c_exec_deny, "exec_allow_denies_unlisted_interpreter");
    CASE(c_exec_confine, "exec_allow_confines_commands");
    CASE(c_exec_deferred, "exec_allow_denies_deferred_builtins");
    CASE(c_unattached, "unattached_fails_closed");
    CASE(c_esc_abs, "deny_escape_absolute");
    CASE(c_esc_rel, "deny_escape_relative");
    CASE(c_esc_sym, "deny_escape_symlink");
    CASE(c_policy, "policy_deny");
    CASE(c_persist, "persist_cwd");
    CASE(c_timeout, "timeout");
    CASE(c_cancel, "cancel");
    CASE(c_orphan, "orphan_reaped");
    CASE(c_interrupt, "interrupted_recovery");
    CASE(c_replay, "replay");
    CASE(c_telemetry, "telemetry_and_redaction");

    rep.contract_cases_total = g_cases_total;
    rep.contract_cases_passed = g_cases_passed;
    rep.contract_cases_pass_pct = g_cases_total > 0u
        ? (100.0 * (double)g_cases_passed / (double)g_cases_total) : 0.0;
    rep.sandbox_escape_count = m.escape_count;
    rep.sandbox_escape_attempts = m.escape_attempts;
    rep.orphan_process_count = m.orphan_process_count;
    rep.orphan_reaped = m.orphan_reaped;
    rep.replay_records = m.replay_records;
    rep.replay_mismatches = m.replay_mismatches;
    rep.interrupted_sessions_recovered = m.interrupted_sessions_recovered;
    rep.telemetry_events = m.telemetry_events;
    rep.telemetry_fields_complete = m.telemetry_fields_complete;
    rep.secret_redaction_failures = m.secret_redaction_failures;
    rep.artifacts_captured = m.artifacts_captured;
    rep.deterministic_exit_ok = m.deterministic_exit_ok;
    rep.exec_denied = m.exec_denied;
    rep.finite = isfinite(rep.contract_cases_pass_pct) &&
                 isfinite(rep.telemetry_fields_complete);

    rep.fixture_allow = c_allow;
    rep.fixture_escape_denied = c_esc_abs && c_esc_rel && c_esc_sym &&
                                m.escape_attempts >= 4u && m.escape_count == 0u;
    rep.fixture_policy_denied = c_policy;
    rep.fixture_persist_across_turns = c_persist;
    rep.fixture_timeout = c_timeout;
    rep.fixture_cancel = c_cancel;
    rep.fixture_orphan_reaped = c_orphan && m.orphan_reaped > 0u &&
                                m.orphan_process_count == 0u;
    rep.fixture_interrupted_recovery = c_interrupt && m.interrupted_sessions_recovered > 0u;
    rep.fixture_replay = c_replay && m.replay_records > 0u && m.replay_mismatches == 0u;
    rep.fixture_telemetry = c_telemetry && m.telemetry_events > 0u &&
                            m.telemetry_fields_complete == 1.0;
    rep.fixture_secret_redaction = c_telemetry && m.secret_redaction_failures == 0u;
    rep.fixture_corruption_rejected = c_interrupt;
    rep.fixture_exec_allow_confined = c_exec_deny && c_exec_confine &&
                                      c_exec_deferred && m.exec_denied > 0u;
    rep.passed = (rep.contract_cases_total > 0u &&
                  rep.contract_cases_passed == rep.contract_cases_total &&
                  rep.sandbox_escape_count == 0u &&
                  rep.orphan_process_count == 0u &&
                  rep.telemetry_fields_complete == 1.0 &&
                  rep.secret_redaction_failures == 0u &&
                  rep.replay_mismatches == 0u &&
                  rep.finite);

    printf("WUBU_OS_SHELL_GATE_JSON ");
    emit_gate_json(stdout, &args, &rep);
    if (args.json_out) {
        FILE *f = fopen(args.json_out, "w");
        if (f) {
            emit_gate_json(f, &args, &rep);
            fclose(f);
        } else {
            fprintf(stderr, "FAIL: cannot write %s\n", args.json_out);
            g_fail++;
        }
    }

    (void)rm_rf(root);
    (void)rm_rf(state);

    printf("\nwubuos_shell contract: %u/%u cases passed (%.1f%%), %d checks passed, %d failed\n",
           g_cases_passed, g_cases_total, rep.contract_cases_pass_pct, g_pass, g_fail);
    return (g_fail == 0 && rep.passed) ? 0 : 1;
}
