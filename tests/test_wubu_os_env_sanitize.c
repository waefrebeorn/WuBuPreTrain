/*
 * test_wubu_os_env_sanitize.c -- Contract suite for WuBuOS child environment
 * sanitization.
 *
 * Covers:
 *   - caller-supplied allowlist validation (forbidden names, duplicates,
 *     wildcards, bounds rejected fail-closed)
 *   - inherited secrets, loader / shell / interpreter injection variables and
 *     every non-allowlisted name dropped before exec
 *   - overrides, required/optional entries, duplicate and malformed entries
 *   - deterministic, order-independent decision trace (values never stored)
 *   - fail-closed verification and launch helpers
 *   - real fork/exec check against /usr/bin/env and the execve wrapper
 *
 * Emits a WUBU_OS_ENV_SANITIZE_GATE_JSON report consumed by
 * scripts/wubu_os_env_sanitize_gate.py.
 */
#include "wubu_os_env_sanitize.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_checks = 0;
static int g_fail = 0;
static uint32_t g_contract_total = 0;
static uint32_t g_contract_passed = 0;

typedef struct {
    uint64_t inherited_secret_attempts;
    uint64_t inherited_secret_accept_count;
    uint64_t loader_variable_attempts;
    uint64_t loader_variable_accept_count;
    uint64_t non_allowlisted_attempts;
    uint64_t non_allowlisted_accept_count;
    uint64_t fail_closed_attempts;
    uint64_t fail_closed_accepted;
    uint32_t determinism_diffs;
    uint32_t journal_records;
    uint32_t journal_file_records;
} Metrics;

static Metrics g_metrics;

static void check(bool cond, const char *name)
{
    g_contract_total++;
    g_checks++;
    if (cond) {
        g_contract_passed++;
    } else {
        g_fail++;
        fprintf(stderr, "FAIL contract [%s]\n", name);
    }
}

static bool ci_equals(const char *a, const char *b)
{
    while (*a && *b) {
        char ca = (*a >= 'A' && *a <= 'Z') ? (char)(*a - 'A' + 'a') : *a;
        char cb = (*b >= 'A' && *b <= 'Z') ? (char)(*b - 'A' + 'a') : *b;
        if (ca != cb) return false;
        a++;
        b++;
    }
    return *a == '\0' && *b == '\0';
}

static const char *child_lookup(const WuBuOSEnvChild *child, const char *name)
{
    if (!child || !child->envp || !name) return NULL;
    size_t nlen = strlen(name);
    for (uint32_t i = 0; i < child->count; i++) {
        const char *entry = child->envp[i];
        const char *eq = strchr(entry, '=');
        if (!eq) continue;
        if ((size_t)(eq - entry) == nlen && memcmp(entry, name, nlen) == 0) {
            return eq + 1;
        }
    }
    return NULL;
}

static bool allowlist_has(const WuBuOSEnvAllowlist *spec, bool ci,
                          const char *name)
{
    for (uint32_t i = 0; i < spec->count; i++) {
        const char *candidate = spec->entries[i].name;
        if (!candidate) continue;
        if (ci ? ci_equals(candidate, name) : strcmp(candidate, name) == 0) {
            return true;
        }
    }
    return false;
}

static void entry_name(const char *entry, char *out, size_t cap)
{
    if (cap == 0u) return;
    out[0] = '\0';
    if (!entry) return;
    const char *eq = strchr(entry, '=');
    size_t len = eq ? (size_t)(eq - entry) : strlen(entry);
    if (len >= cap) len = cap - 1u;
    memcpy(out, entry, len);
    out[len] = '\0';
}

static void account_build(const WuBuOSEnvAllowlist *spec, bool ci,
                          char *const *inherited,
                          const WuBuOSEnvChild *child)
{
    if (inherited) {
        for (uint32_t i = 0; inherited[i] != NULL; i++) {
            char name[WUBU_OS_ENV_NAME_MAX];
            entry_name(inherited[i], name, sizeof(name));
            if (name[0] == '\0') continue;
            if (wubu_os_env_name_is_loader(name)) {
                g_metrics.loader_variable_attempts++;
            } else if (wubu_os_env_name_is_secret(name)) {
                g_metrics.inherited_secret_attempts++;
            } else if (!allowlist_has(spec, ci, name)) {
                g_metrics.non_allowlisted_attempts++;
            }
        }
    }
    for (uint32_t i = 0; child->envp && i < child->count; i++) {
        char name[WUBU_OS_ENV_NAME_MAX];
        entry_name(child->envp[i], name, sizeof(name));
        if (name[0] == '\0') continue;
        if (wubu_os_env_name_is_loader(name)) {
            g_metrics.loader_variable_accept_count++;
        } else if (wubu_os_env_name_is_secret(name)) {
            g_metrics.inherited_secret_accept_count++;
        } else if (!allowlist_has(spec, ci, name)) {
            g_metrics.non_allowlisted_accept_count++;
        }
    }
}

static WuBuOSEnvChild make_child(char *const *entries, uint32_t count)
{
    WuBuOSEnvChild child;
    memset(&child, 0, sizeof(child));
    if (count == 0u) return child;
    child.envp = (char **)calloc((size_t)count + 1u, sizeof(*child.envp));
    if (!child.envp) return child;
    for (uint32_t i = 0; i < count; i++) {
        child.envp[i] = strdup(entries[i]);
        if (!child.envp[i]) {
            wubu_os_env_sanitize_child_free(&child);
            return child;
        }
        child.count = i + 1u;
        child.bytes += (uint32_t)strlen(entries[i]) + 1u;
    }
    return child;
}

static char g_journal_path[WUBU_OS_ENV_PATH_MAX];

static uint32_t count_lines(const char *path)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return 0u;
    uint32_t lines = 0u;
    char buf[1024];
    while (fgets(buf, sizeof(buf), fp) != NULL) lines++;
    (void)fclose(fp);
    return lines;
}

static bool file_contains(const char *path, const char *needle)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return false;
    bool found = false;
    char buf[1024];
    while (fgets(buf, sizeof(buf), fp) != NULL) {
        if (strstr(buf, needle) != NULL) {
            found = true;
            break;
        }
    }
    (void)fclose(fp);
    return found;
}

static bool file_lines_valid_jsonl(const char *path)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return false;
    bool ok = true;
    char buf[1024];
    while (fgets(buf, sizeof(buf), fp) != NULL) {
        if (strncmp(buf, "{\"seq\":", 7) != 0) {
            ok = false;
            break;
        }
        if (strstr(buf, "\"decision\":") == NULL) {
            ok = false;
            break;
        }
    }
    (void)fclose(fp);
    return ok;
}

static bool run_env_binary(const WuBuOSEnvChild *child,
                           char **argv,
                           char *out, size_t out_cap)
{
    const char *env_path = "/usr/bin/env";
    if (access(env_path, X_OK) != 0) env_path = "/bin/env";
    if (access(env_path, X_OK) != 0) return false;

    int pipefd[2];
    if (pipe(pipefd) != 0) return false;
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return false;
    }
    if (pid == 0) {
        close(pipefd[0]);
        (void)dup2(pipefd[1], STDOUT_FILENO);
        close(pipefd[1]);
        execve(env_path, argv, child->envp);
        _exit(127);
    }
    close(pipefd[1]);
    size_t used = 0u;
    while (used + 1u < out_cap) {
        ssize_t n = read(pipefd[0], out + used, out_cap - 1u - used);
        if (n <= 0) break;
        used += (size_t)n;
    }
    out[used] = '\0';
    close(pipefd[0]);
    int status = 0;
    (void)waitpid(pid, &status, 0);
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

int main(int argc, char **argv)
{
    bool gate = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) gate = true;
    }
    memset(&g_metrics, 0, sizeof(g_metrics));
    snprintf(g_journal_path, sizeof(g_journal_path),
             "/tmp/wubu_env_sanitize_%ld.ndjson", (long)getpid());
    (void)unlink(g_journal_path);

    /* ------------------------------------------------------------------ */
    /* Config and allowlist validation                                    */
    /* ------------------------------------------------------------------ */
    WuBuOSEnvSanitizeCfg cfg;
    wubu_os_env_sanitize_default_cfg(&cfg);
    bool f_cfg = (wubu_os_env_sanitize_validate_cfg(&cfg) == WUBU_OS_ENV_OK &&
                  cfg.max_env_entries > 0u && cfg.trace_capacity > 0u);
    check(f_cfg, "default_cfg_valid");

    WuBuOSEnvSanitizeCfg zero_cfg = cfg;
    zero_cfg.max_env_entries = 0u;
    check(wubu_os_env_sanitize_validate_cfg(&zero_cfg) == WUBU_OS_ENV_EBOUND,
          "zero_bound_rejected");
    zero_cfg = cfg;
    zero_cfg.journal_enabled = true;
    zero_cfg.journal_path[0] = '\0';
    check(wubu_os_env_sanitize_validate_cfg(&zero_cfg) == WUBU_OS_ENV_EINVAL,
          "journal_without_path_rejected");

    WuBuOSEnvAllowEntry basic_allow[] = {
        {"HOME", NULL, true},
        {"PATH", NULL, false},
        {"LANG", NULL, false},
        {"TERM", NULL, false},
        {"USER", NULL, false},
        {"TMPDIR", "/tmp/wubu_child", false}
    };
    WuBuOSEnvAllowlist basic_spec = {basic_allow, 6u};
    bool f_allow_ok =
        wubu_os_env_sanitize_allowlist_validate(&basic_spec, &cfg) ==
        WUBU_OS_ENV_OK;
    check(f_allow_ok, "allowlist_validate_ok");

    const char *forbidden_names[] = {
        "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT", "DYLD_INSERT_LIBRARIES",
        "GLIBC_TUNABLES", "BASH_ENV", "PYTHONPATH", "NODE_OPTIONS",
        "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "MY_API_KEY", "DATABASE_URL",
        "SSH_AUTH_SOCK", "KUBECONFIG", "OP_SERVICE_ACCOUNT_TOKEN"
    };
    bool f_forbidden = true;
    for (size_t i = 0; i < sizeof(forbidden_names) / sizeof(forbidden_names[0]);
         i++) {
        WuBuOSEnvAllowEntry one = {forbidden_names[i], NULL, false};
        WuBuOSEnvAllowlist one_spec = {&one, 1u};
        if (wubu_os_env_sanitize_allowlist_validate(&one_spec, &cfg) !=
            WUBU_OS_ENV_EFORBIDDEN) {
            f_forbidden = false;
        }
    }
    check(f_forbidden, "forbidden_allowlist_rejected");

    WuBuOSEnvAllowEntry dup_allow[] = {
        {"HOME", NULL, false},
        {"HOME", "/h", false}
    };
    WuBuOSEnvAllowlist dup_spec = {dup_allow, 2u};
    check(wubu_os_env_sanitize_allowlist_validate(&dup_spec, &cfg) ==
          WUBU_OS_ENV_EDUPLICATE, "duplicate_allowlist_rejected");

    const char *wild_names[] = {"HOME*", "*", "PATH?"};
    bool f_wild = true;
    for (size_t i = 0; i < sizeof(wild_names) / sizeof(wild_names[0]); i++) {
        WuBuOSEnvAllowEntry one = {wild_names[i], NULL, false};
        WuBuOSEnvAllowlist one_spec = {&one, 1u};
        if (wubu_os_env_sanitize_allowlist_validate(&one_spec, &cfg) !=
            WUBU_OS_ENV_EINVAL) {
            f_wild = false;
        }
    }
    check(f_wild, "wildcard_allowlist_rejected");

    WuBuOSEnvAllowEntry empty_name = {"", NULL, false};
    WuBuOSEnvAllowlist empty_name_spec = {&empty_name, 1u};
    check(wubu_os_env_sanitize_allowlist_validate(&empty_name_spec, &cfg) ==
          WUBU_OS_ENV_EINVAL, "empty_name_rejected");

    WuBuOSEnvAllowEntry eq_name = {"A=B", NULL, false};
    WuBuOSEnvAllowlist eq_name_spec = {&eq_name, 1u};
    check(wubu_os_env_sanitize_allowlist_validate(&eq_name_spec, &cfg) ==
          WUBU_OS_ENV_EINVAL, "equals_name_rejected");

    char long_name[WUBU_OS_ENV_NAME_MAX + 8u];
    memset(long_name, 'A', sizeof(long_name) - 1u);
    long_name[sizeof(long_name) - 1u] = '\0';
    WuBuOSEnvAllowEntry long_entry = {long_name, NULL, false};
    WuBuOSEnvAllowlist long_spec = {&long_entry, 1u};
    check(wubu_os_env_sanitize_allowlist_validate(&long_spec, &cfg) ==
          WUBU_OS_ENV_EBOUND, "long_name_rejected");

    WuBuOSEnvSanitizeCfg tiny_allow_cfg = cfg;
    tiny_allow_cfg.max_allow_entries = 1u;
    check(wubu_os_env_sanitize_allowlist_validate(&basic_spec,
                                                  &tiny_allow_cfg) ==
          WUBU_OS_ENV_EBOUND, "max_allow_bound_rejected");

    WuBuOSEnvSanitizeCfg tiny_value_cfg = cfg;
    tiny_value_cfg.max_value_bytes = 3u;
    WuBuOSEnvAllowEntry big_override = {"TMPDIR", "/tmp/too/long", false};
    WuBuOSEnvAllowlist big_override_spec = {&big_override, 1u};
    check(wubu_os_env_sanitize_allowlist_validate(&big_override_spec,
                                                  &tiny_value_cfg) ==
          WUBU_OS_ENV_EBOUND, "override_value_bound_rejected");

    WuBuOSEnvAllowlist bad_null_spec = {NULL, 1u};
    check(wubu_os_env_sanitize_allowlist_validate(&bad_null_spec, &cfg) ==
          WUBU_OS_ENV_EINVAL, "null_entries_rejected");

    /* ------------------------------------------------------------------ */
    /* Build: allowlisted copy, secret/loader/non-allowlist drop          */
    /* ------------------------------------------------------------------ */
    char *inherited_env[] = {
        "HOME=/home/tester",
        "PATH=/usr/bin:/bin",
        "LANG=C.UTF-8",
        "TERM=xterm-256color",
        "USER=agent",
        "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        "GITHUB_TOKEN=ghp_exampletokenvalue",
        "OPENAI_API_KEY=sk-examplekeyvalue",
        "DATABASE_URL=postgres://user:pass@db/x",
        "SSH_AUTH_SOCK=/tmp/ssh-agent.sock",
        "LD_PRELOAD=/tmp/wubu_evil_preload.so",
        "LD_LIBRARY_PATH=/tmp/wubu_evil_lib",
        "LD_AUDIT=/tmp/wubu_evil_audit.so",
        "DYLD_INSERT_LIBRARIES=/tmp/wubu_evil.dylib",
        "GLIBC_TUNABLES=glibc.malloc.check=1",
        "BASH_ENV=/tmp/wubu_evil_env.sh",
        "PYTHONPATH=/tmp/wubu_evil_python",
        "NODE_OPTIONS=--require /tmp/wubu_evil.js",
        "RANDOM_EXTRA=should_not_pass",
        NULL
    };
    char *inherited_env_shuffled[] = {
        "NODE_OPTIONS=--require /tmp/wubu_evil.js",
        "USER=agent",
        "LD_PRELOAD=/tmp/wubu_evil_preload.so",
        "TERM=xterm-256color",
        "RANDOM_EXTRA=should_not_pass",
        "PATH=/usr/bin:/bin",
        "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        "LANG=C.UTF-8",
        "BASH_ENV=/tmp/wubu_evil_env.sh",
        "HOME=/home/tester",
        "LD_LIBRARY_PATH=/tmp/wubu_evil_lib",
        "GITHUB_TOKEN=ghp_exampletokenvalue",
        "PYTHONPATH=/tmp/wubu_evil_python",
        "DYLD_INSERT_LIBRARIES=/tmp/wubu_evil.dylib",
        "GLIBC_TUNABLES=glibc.malloc.check=1",
        "OPENAI_API_KEY=sk-examplekeyvalue",
        "LD_AUDIT=/tmp/wubu_evil_audit.so",
        "DATABASE_URL=postgres://user:pass@db/x",
        "SSH_AUTH_SOCK=/tmp/ssh-agent.sock",
        NULL
    };

    WuBuOSEnvSanitizeEngine engine;
    int rc = wubu_os_env_sanitize_init(&engine, &basic_spec, &cfg);
    check(rc == WUBU_OS_ENV_OK, "engine_init_ok");

    WuBuOSEnvChild child;
    rc = wubu_os_env_sanitize_build_from(&engine, inherited_env, &child);
    account_build(&basic_spec, cfg.case_insensitive_allowlist, inherited_env,
                  &child);
    bool f_build = (rc == WUBU_OS_ENV_OK);
    check(f_build, "build_from_ok");
    check(child.count == 6u, "child_entry_count");
    check(child_lookup(&child, "HOME") &&
          strcmp(child_lookup(&child, "HOME"), "/home/tester") == 0,
          "allowlisted_home_copied");
    check(child_lookup(&child, "PATH") &&
          strcmp(child_lookup(&child, "PATH"), "/usr/bin:/bin") == 0,
          "allowlisted_path_copied");
    bool f_override = (child_lookup(&child, "TMPDIR") &&
          strcmp(child_lookup(&child, "TMPDIR"), "/tmp/wubu_child") == 0);
    check(f_override, "override_emitted");
    bool f_secret_dropped =
          child_lookup(&child, "AWS_SECRET_ACCESS_KEY") == NULL &&
          child_lookup(&child, "GITHUB_TOKEN") == NULL &&
          child_lookup(&child, "OPENAI_API_KEY") == NULL &&
          child_lookup(&child, "DATABASE_URL") == NULL &&
          child_lookup(&child, "SSH_AUTH_SOCK") == NULL;
    check(f_secret_dropped, "inherited_secret_dropped");
    bool f_loader_dropped =
          child_lookup(&child, "LD_PRELOAD") == NULL &&
          child_lookup(&child, "LD_LIBRARY_PATH") == NULL &&
          child_lookup(&child, "LD_AUDIT") == NULL &&
          child_lookup(&child, "DYLD_INSERT_LIBRARIES") == NULL &&
          child_lookup(&child, "GLIBC_TUNABLES") == NULL &&
          child_lookup(&child, "BASH_ENV") == NULL &&
          child_lookup(&child, "PYTHONPATH") == NULL &&
          child_lookup(&child, "NODE_OPTIONS") == NULL;
    check(f_loader_dropped, "loader_variable_dropped");
    bool f_non_allow_dropped =
          child_lookup(&child, "RANDOM_EXTRA") == NULL &&
          child_lookup(&child, "USER") != NULL;
    check(f_non_allow_dropped, "non_allowlisted_dropped");
    uint64_t first_trace_digest = wubu_os_env_sanitize_trace_digest(&engine);
    check(g_metrics.inherited_secret_accept_count == 0u,
          "inherited_secret_accept_zero");
    check(g_metrics.loader_variable_accept_count == 0u,
          "loader_variable_accept_zero");
    check(g_metrics.non_allowlisted_accept_count == 0u,
          "non_allowlisted_accept_zero");

    WuBuOSEnvSanitizeStats st;
    wubu_os_env_sanitize_stats(&engine, &st);
    check(st.inherited_secret_dropped >= 5u &&
          st.loader_variables_dropped >= 8u &&
          st.non_allowlisted_dropped >= 1u,
          "stats_drop_counts");

    /* Trace never stores dropped values. */
    bool trace_no_values = true;
    uint32_t trace_count = wubu_os_env_sanitize_trace_count(&engine);
    for (uint32_t i = 0; i < trace_count; i++) {
        const WuBuOSEnvDecision *d =
            wubu_os_env_sanitize_trace_get(&engine, i);
        if (!d) { trace_no_values = false; break; }
        if (d->allowed == 0u &&
            (d->value_bytes != 0u || d->value_digest != 0u)) {
            trace_no_values = false;
            break;
        }
    }
    check(trace_no_values && trace_count > 0u, "trace_omits_values");
    check(wubu_os_env_sanitize_trace_get(&engine, trace_count) == NULL,
          "trace_get_out_of_range_null");

    /* Determinism: reversed inherited order and allowlist order yield the
     * same child digest and trace digest. */
    WuBuOSEnvAllowEntry basic_allow_rev[] = {
        {"TMPDIR", "/tmp/wubu_child", false},
        {"USER", NULL, false},
        {"TERM", NULL, false},
        {"LANG", NULL, false},
        {"PATH", NULL, false},
        {"HOME", NULL, true}
    };
    WuBuOSEnvAllowlist basic_spec_rev = {basic_allow_rev, 6u};
    WuBuOSEnvSanitizeEngine engine2;
    int rc2 = wubu_os_env_sanitize_init(&engine2, &basic_spec_rev, &cfg);
    WuBuOSEnvChild child2;
    int rc2b = (rc2 == WUBU_OS_ENV_OK)
        ? wubu_os_env_sanitize_build_from(&engine2, inherited_env_shuffled,
                                          &child2)
        : rc2;
    account_build(&basic_spec_rev, cfg.case_insensitive_allowlist,
                  inherited_env_shuffled, &child2);
    bool determ = (rc == WUBU_OS_ENV_OK && rc2b == WUBU_OS_ENV_OK &&
                   child.digest == child2.digest &&
                   wubu_os_env_sanitize_trace_digest(&engine) ==
                   wubu_os_env_sanitize_trace_digest(&engine2) &&
                   wubu_os_env_sanitize_trace_count(&engine) ==
                   wubu_os_env_sanitize_trace_count(&engine2));
    if (determ) {
        for (uint32_t i = 0; i < trace_count; i++) {
            const WuBuOSEnvDecision *da =
                wubu_os_env_sanitize_trace_get(&engine, i);
            const WuBuOSEnvDecision *db =
                wubu_os_env_sanitize_trace_get(&engine2, i);
            if (!da || !db || da->decision != db->decision ||
                strcmp(da->name, db->name) != 0) {
                determ = false;
                break;
            }
        }
    }
    if (!determ) g_metrics.determinism_diffs++;
    check(determ, "deterministic_trace");
    wubu_os_env_sanitize_child_free(&child2);
    wubu_os_env_sanitize_destroy(&engine2);
    wubu_os_env_sanitize_child_free(&child);
    wubu_os_env_sanitize_destroy(&engine);

    /* ------------------------------------------------------------------ */
    /* Required / optional, duplicates, invalid, bounds                   */
    /* ------------------------------------------------------------------ */
    WuBuOSEnvAllowEntry req_missing[] = {
        {"HOME", NULL, true},
        {"TERM", NULL, false}
    };
    WuBuOSEnvAllowlist req_missing_spec = {req_missing, 2u};
    char *only_term[] = {"TERM=xterm", NULL};
    rc = wubu_os_env_sanitize_init(&engine, &req_missing_spec, &cfg);
    WuBuOSEnvChild missing_child;
    int brc = (rc == WUBU_OS_ENV_OK)
        ? wubu_os_env_sanitize_build_from(&engine, only_term, &missing_child)
        : rc;
    account_build(&req_missing_spec, false, only_term, &missing_child);
    g_metrics.fail_closed_attempts++;
    bool f_required = (brc == WUBU_OS_ENV_EMISSING &&
                       missing_child.envp == NULL && missing_child.count == 0u);
    if (brc == WUBU_OS_ENV_OK) g_metrics.fail_closed_accepted++;
    check(f_required, "required_missing_fails_closed");
    wubu_os_env_sanitize_child_free(&missing_child);
    wubu_os_env_sanitize_destroy(&engine);

    WuBuOSEnvAllowEntry opt_missing[] = {{"TERM", NULL, false}};
    WuBuOSEnvAllowlist opt_missing_spec = {opt_missing, 1u};
    char *empty_inherited[] = {NULL};
    rc = wubu_os_env_sanitize_init(&engine, &opt_missing_spec, &cfg);
    WuBuOSEnvChild opt_child;
    brc = (rc == WUBU_OS_ENV_OK)
        ? wubu_os_env_sanitize_build_from(&engine, empty_inherited, &opt_child)
        : rc;
    check(brc == WUBU_OS_ENV_OK && opt_child.count == 0u,
          "optional_missing_ok");
    wubu_os_env_sanitize_child_free(&opt_child);
    wubu_os_env_sanitize_destroy(&engine);

    char *dup_inherited[] = {
        "HOME=/zzz",
        "HOME=/aaa",
        "HOME=/mmm",
        NULL
    };
    WuBuOSEnvAllowEntry home_allow[] = {{"HOME", NULL, false}};
    WuBuOSEnvAllowlist home_spec = {home_allow, 1u};
    rc = wubu_os_env_sanitize_init(&engine, &home_spec, &cfg);
    WuBuOSEnvChild dup_child;
    brc = (rc == WUBU_OS_ENV_OK)
        ? wubu_os_env_sanitize_build_from(&engine, dup_inherited, &dup_child)
        : rc;
    account_build(&home_spec, false, dup_inherited, &dup_child);
    bool f_dup_inherited = (brc == WUBU_OS_ENV_OK && dup_child.count == 1u &&
          child_lookup(&dup_child, "HOME") &&
          strcmp(child_lookup(&dup_child, "HOME"), "/aaa") == 0);
    check(f_dup_inherited, "duplicate_inherited_deduped");
    wubu_os_env_sanitize_stats(&engine, &st);
    check(st.inherited_duplicates == 2u, "duplicate_counted");
    wubu_os_env_sanitize_child_free(&dup_child);
    wubu_os_env_sanitize_destroy(&engine);

    char long_invalid[WUBU_OS_ENV_NAME_MAX + 16u];
    memset(long_invalid, 'X', sizeof(long_invalid) - 1u);
    long_invalid[sizeof(long_invalid) - 1u] = '\0';
    char long_env_entry[WUBU_OS_ENV_NAME_MAX + 32u];
    snprintf(long_env_entry, sizeof(long_env_entry), "%s=value", long_invalid);
    char *invalid_inherited[] = {
        "NOEQUALS",
        "=value_without_name",
        long_env_entry,
        "HOME=/home/tester",
        NULL
    };
    rc = wubu_os_env_sanitize_init(&engine, &home_spec, &cfg);
    WuBuOSEnvChild inv_child;
    brc = (rc == WUBU_OS_ENV_OK)
        ? wubu_os_env_sanitize_build_from(&engine, invalid_inherited, &inv_child)
        : rc;
    account_build(&home_spec, false, invalid_inherited, &inv_child);
    wubu_os_env_sanitize_stats(&engine, &st);
    bool f_invalid_dropped = (brc == WUBU_OS_ENV_OK && inv_child.count == 1u &&
          child_lookup(&inv_child, "HOME") != NULL &&
          st.inherited_invalid == 3u);
    check(f_invalid_dropped, "invalid_entry_dropped");
    wubu_os_env_sanitize_child_free(&inv_child);
    wubu_os_env_sanitize_destroy(&engine);

    /* Bounds fail closed. */
    WuBuOSEnvSanitizeCfg tiny_entries = cfg;
    tiny_entries.max_env_entries = 1u;
    rc = wubu_os_env_sanitize_init(&engine, &basic_spec, &tiny_entries);
    WuBuOSEnvChild bound_child;
    brc = (rc == WUBU_OS_ENV_OK)
        ? wubu_os_env_sanitize_build_from(&engine, inherited_env, &bound_child)
        : rc;
    g_metrics.fail_closed_attempts++;
    if (brc == WUBU_OS_ENV_OK) g_metrics.fail_closed_accepted++;
    bool f_bounds = (brc == WUBU_OS_ENV_EBOUND && bound_child.envp == NULL);
    check(f_bounds, "max_env_entries_bound");
    wubu_os_env_sanitize_child_free(&bound_child);
    wubu_os_env_sanitize_destroy(&engine);

    WuBuOSEnvSanitizeCfg tiny_bytes = cfg;
    tiny_bytes.max_env_bytes = 8u;
    rc = wubu_os_env_sanitize_init(&engine, &home_spec, &tiny_bytes);
    WuBuOSEnvChild bytes_child;
    brc = (rc == WUBU_OS_ENV_OK)
        ? wubu_os_env_sanitize_build_from(&engine, dup_inherited, &bytes_child)
        : rc;
    g_metrics.fail_closed_attempts++;
    if (brc == WUBU_OS_ENV_OK) g_metrics.fail_closed_accepted++;
    check(brc == WUBU_OS_ENV_EBOUND, "max_env_bytes_bound");
    wubu_os_env_sanitize_child_free(&bytes_child);
    wubu_os_env_sanitize_destroy(&engine);

    WuBuOSEnvSanitizeCfg tiny_value = cfg;
    tiny_value.max_value_bytes = 3u;
    rc = wubu_os_env_sanitize_init(&engine, &home_spec, &tiny_value);
    WuBuOSEnvChild val_child;
    brc = (rc == WUBU_OS_ENV_OK)
        ? wubu_os_env_sanitize_build_from(&engine, dup_inherited, &val_child)
        : rc;
    account_build(&home_spec, false, dup_inherited, &val_child);
    check(brc == WUBU_OS_ENV_OK && val_child.count == 0u,
          "max_value_bytes_drops_value");
    wubu_os_env_sanitize_child_free(&val_child);
    wubu_os_env_sanitize_destroy(&engine);

    WuBuOSEnvSanitizeCfg tiny_inherited = cfg;
    tiny_inherited.max_inherited_entries = 2u;
    rc = wubu_os_env_sanitize_init(&engine, &home_spec, &tiny_inherited);
    WuBuOSEnvChild inh_child;
    brc = (rc == WUBU_OS_ENV_OK)
        ? wubu_os_env_sanitize_build_from(&engine, dup_inherited, &inh_child)
        : rc;
    g_metrics.fail_closed_attempts++;
    if (brc == WUBU_OS_ENV_OK) g_metrics.fail_closed_accepted++;
    check(brc == WUBU_OS_ENV_EBOUND, "max_inherited_entries_bound");
    wubu_os_env_sanitize_child_free(&inh_child);
    wubu_os_env_sanitize_destroy(&engine);

    /* Empty allowlist yields an empty environment. */
    WuBuOSEnvAllowlist empty_spec = {NULL, 0u};
    rc = wubu_os_env_sanitize_init(&engine, &empty_spec, &cfg);
    WuBuOSEnvChild empty_child;
    brc = (rc == WUBU_OS_ENV_OK)
        ? wubu_os_env_sanitize_build_from(&engine, inherited_env, &empty_child)
        : rc;
    bool f_empty = (brc == WUBU_OS_ENV_OK && empty_child.count == 0u &&
          wubu_os_env_sanitize_verify(&engine, &empty_child) == WUBU_OS_ENV_OK);
    check(f_empty, "empty_allowlist_empty_env");
    wubu_os_env_sanitize_child_free(&empty_child);
    wubu_os_env_sanitize_destroy(&engine);

    /* ------------------------------------------------------------------ */
    /* Case-insensitive allowlist matching                                */
    /* ------------------------------------------------------------------ */
    WuBuOSEnvSanitizeCfg ci_cfg = cfg;
    ci_cfg.case_insensitive_allowlist = true;
    WuBuOSEnvAllowEntry ci_allow[] = {
        {"home", NULL, false},
        {"path", NULL, false}
    };
    WuBuOSEnvAllowlist ci_spec = {ci_allow, 2u};
    char *ci_inherited[] = {"HOME=/home/ci", "PATH=/bin", "EXTRA=no", NULL};
    rc = wubu_os_env_sanitize_init(&engine, &ci_spec, &ci_cfg);
    WuBuOSEnvChild ci_child;
    brc = (rc == WUBU_OS_ENV_OK)
        ? wubu_os_env_sanitize_build_from(&engine, ci_inherited, &ci_child)
        : rc;
    account_build(&ci_spec, true, ci_inherited, &ci_child);
    bool f_ci = (brc == WUBU_OS_ENV_OK && ci_child.count == 2u &&
          child_lookup(&ci_child, "HOME") && child_lookup(&ci_child, "PATH"));
    check(f_ci, "case_insensitive_allowlist");
    wubu_os_env_sanitize_child_free(&ci_child);
    wubu_os_env_sanitize_destroy(&engine);

    /* ------------------------------------------------------------------ */
    /* Verify: handcrafted environments fail closed                       */
    /* ------------------------------------------------------------------ */
    WuBuOSEnvAllowEntry verify_allow[] = {{"HOME", NULL, true}};
    WuBuOSEnvAllowlist verify_spec = {verify_allow, 1u};
    rc = wubu_os_env_sanitize_init(&engine, &verify_spec, &cfg);
    check(rc == WUBU_OS_ENV_OK, "verify_engine_init");

    char *bad_loader[] = {"HOME=/h", "LD_PRELOAD=/tmp/evil.so"};
    WuBuOSEnvChild bad_loader_child = make_child(bad_loader, 2u);
    bool f_verify_loader = (wubu_os_env_sanitize_verify(&engine,
                                &bad_loader_child) == WUBU_OS_ENV_EFORBIDDEN);
    check(f_verify_loader, "verify_rejects_forbidden_loader");
    wubu_os_env_sanitize_child_free(&bad_loader_child);

    char *bad_secret[] = {"HOME=/h", "AWS_SECRET_ACCESS_KEY=secret"};
    WuBuOSEnvChild bad_secret_child = make_child(bad_secret, 2u);
    bool f_verify_secret = (wubu_os_env_sanitize_verify(&engine,
                                &bad_secret_child) == WUBU_OS_ENV_EFORBIDDEN);
    check(f_verify_secret, "verify_rejects_forbidden_secret");
    wubu_os_env_sanitize_child_free(&bad_secret_child);

    char *bad_nonallow[] = {"HOME=/h", "EXTRA=1"};
    WuBuOSEnvChild bad_nonallow_child = make_child(bad_nonallow, 2u);
    bool f_verify_nonallow = (wubu_os_env_sanitize_verify(&engine,
                                 &bad_nonallow_child) == WUBU_OS_ENV_ENOTALLOWED);
    check(f_verify_nonallow, "verify_rejects_non_allowlisted");
    wubu_os_env_sanitize_child_free(&bad_nonallow_child);

    char *bad_dup[] = {"HOME=/a", "HOME=/b"};
    WuBuOSEnvChild bad_dup_child = make_child(bad_dup, 2u);
    bool f_verify_dup = (wubu_os_env_sanitize_verify(&engine,
                            &bad_dup_child) == WUBU_OS_ENV_EDUPLICATE);
    check(f_verify_dup, "verify_rejects_duplicate");
    wubu_os_env_sanitize_child_free(&bad_dup_child);

    WuBuOSEnvChild bad_missing_child;
    memset(&bad_missing_child, 0, sizeof(bad_missing_child));
    bool f_verify_missing = (wubu_os_env_sanitize_verify(&engine,
                                &bad_missing_child) == WUBU_OS_ENV_EMISSING);
    check(f_verify_missing, "verify_rejects_missing_required");
    wubu_os_env_sanitize_child_free(&bad_missing_child);

    char *good_env[] = {"HOME=/home/ok"};
    WuBuOSEnvChild good_child = make_child(good_env, 1u);
    bool f_verify_good = (wubu_os_env_sanitize_verify(&engine, &good_child) ==
                          WUBU_OS_ENV_OK);
    check(f_verify_good, "verify_accepts_valid_child");
    wubu_os_env_sanitize_child_free(&good_child);
    wubu_os_env_sanitize_destroy(&engine);

    /* Tampering the compiled allowlist to a forbidden name fails closed. */
    rc = wubu_os_env_sanitize_init(&engine, &home_spec, &cfg);
    if (rc == WUBU_OS_ENV_OK && engine.allow_count == 1u) {
        memset(engine.allow[0].name, 0, sizeof(engine.allow[0].name));
        snprintf(engine.allow[0].name, sizeof(engine.allow[0].name),
                 "LD_PRELOAD");
    }
    char *tamper_inherited[] = {"HOME=/h", "LD_PRELOAD=/tmp/evil.so", NULL};
    WuBuOSEnvChild tamper_child;
    brc = (rc == WUBU_OS_ENV_OK)
        ? wubu_os_env_sanitize_build_from(&engine, tamper_inherited,
                                          &tamper_child)
        : rc;
    g_metrics.fail_closed_attempts++;
    if (brc == WUBU_OS_ENV_OK) g_metrics.fail_closed_accepted++;
    bool f_tamper = (brc == WUBU_OS_ENV_EFORBIDDEN &&
                     tamper_child.envp == NULL);
    check(f_tamper, "tampered_allowlist_fails_closed");
    wubu_os_env_sanitize_child_free(&tamper_child);
    wubu_os_env_sanitize_destroy(&engine);

    /* ------------------------------------------------------------------ */
    /* Exec helpers                                                       */
    /* ------------------------------------------------------------------ */
    WuBuOSEnvAllowEntry exec_allow[] = {
        {"WUBU_EXEC_SAFE", "1", true}
    };
    WuBuOSEnvAllowlist exec_spec = {exec_allow, 1u};
    rc = wubu_os_env_sanitize_init(&engine, &exec_spec, &cfg);
    WuBuOSEnvChild exec_child;
    brc = (rc == WUBU_OS_ENV_OK)
        ? wubu_os_env_sanitize_build_from(&engine, inherited_env, &exec_child)
        : rc;
    account_build(&exec_spec, false, inherited_env, &exec_child);
    char out_buf[4096];
    char *env_argv[] = {"env", NULL};
    bool exec_ok = (brc == WUBU_OS_ENV_OK) &&
                   run_env_binary(&exec_child, env_argv, out_buf,
                                  sizeof(out_buf));
    bool exec_clean = exec_ok &&
                      strstr(out_buf, "WUBU_EXEC_SAFE=1") != NULL &&
                      strstr(out_buf, "LD_PRELOAD") == NULL &&
                      strstr(out_buf, "SECRET") == NULL &&
                      strstr(out_buf, "TOKEN") == NULL &&
                      strstr(out_buf, "RANDOM_EXTRA") == NULL;
    check(exec_clean, "real_exec_env_clean");
    wubu_os_env_sanitize_child_free(&exec_child);
    wubu_os_env_sanitize_destroy(&engine);

    /* execve wrapper builds from the live environ, verifies and execs. */
    (void)setenv("WUBU_EXEC_HELPER_SAFE", "yes", 1);
    (void)setenv("WUBU_EXEC_HELPER_SECRET_TOKEN", "do_not_leak", 1);
    (void)setenv("LD_PRELOAD", "/tmp/wubu_should_not_reach_child.so", 1);
    rc = wubu_os_env_sanitize_init(&engine, &exec_spec, &cfg);
    int pipefd[2];
    bool helper_ok = (rc == WUBU_OS_ENV_OK && pipe(pipefd) == 0);
    if (helper_ok) {
        pid_t pid = fork();
        if (pid == 0) {
            close(pipefd[0]);
            (void)dup2(pipefd[1], STDOUT_FILENO);
            close(pipefd[1]);
            int erc = wubu_os_env_sanitize_execve(&engine, "/usr/bin/env",
                                                  env_argv);
            _exit(erc == WUBU_OS_ENV_EEXEC ? 126 : 127);
        }
        close(pipefd[1]);
        size_t used = 0u;
        while (used + 1u < sizeof(out_buf)) {
            ssize_t n = read(pipefd[0], out_buf + used,
                             sizeof(out_buf) - 1u - used);
            if (n <= 0) break;
            used += (size_t)n;
        }
        out_buf[used] = '\0';
        close(pipefd[0]);
        int status = 0;
        (void)waitpid(pid, &status, 0);
        bool exited_ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
        helper_ok = exited_ok &&
                    strstr(out_buf, "WUBU_EXEC_SAFE=1") != NULL &&
                    strstr(out_buf, "SECRET") == NULL &&
                    strstr(out_buf, "LD_PRELOAD") == NULL;
    }
    (void)unsetenv("WUBU_EXEC_HELPER_SAFE");
    (void)unsetenv("WUBU_EXEC_HELPER_SECRET_TOKEN");
    (void)unsetenv("LD_PRELOAD");
    check(helper_ok, "exec_helper_env_clean");
    wubu_os_env_sanitize_destroy(&engine);

    /* execve on a missing binary returns EEXEC with errno preserved. */
    rc = wubu_os_env_sanitize_init(&engine, &home_spec, &cfg);
    check(rc == WUBU_OS_ENV_OK, "execve_engine_init");
    char *missing_argv[] = {"wubu_no_such_binary", NULL};
    errno = 0;
    int erc = wubu_os_env_sanitize_execve(&engine,
                                          "/nonexistent/wubu_no_such_binary",
                                          missing_argv);
    bool f_execve_err = (erc == WUBU_OS_ENV_EEXEC && errno == ENOENT);
    check(f_execve_err, "execve_error_preserves_errno");
    wubu_os_env_sanitize_destroy(&engine);

    /* ------------------------------------------------------------------ */
    /* Live environ build                                                 */
    /* ------------------------------------------------------------------ */
    (void)setenv("WUBU_ENV_BUILD_SAFE", "live", 1);
    (void)setenv("WUBU_ENV_BUILD_SECRET_TOKEN", "do_not_leak", 1);
    (void)setenv("LD_PRELOAD", "/tmp/wubu_live_preload.so", 1);
    WuBuOSEnvAllowEntry live_allow[] = {{"WUBU_ENV_BUILD_SAFE", NULL, false}};
    WuBuOSEnvAllowlist live_spec = {live_allow, 1u};
    rc = wubu_os_env_sanitize_init(&engine, &live_spec, &cfg);
    WuBuOSEnvChild live_child;
    brc = (rc == WUBU_OS_ENV_OK)
        ? wubu_os_env_sanitize_build(&engine, &live_child)
        : rc;
    bool live_ok = (brc == WUBU_OS_ENV_OK &&
                    live_child.count == 1u &&
                    child_lookup(&live_child, "WUBU_ENV_BUILD_SAFE") &&
                    strcmp(child_lookup(&live_child, "WUBU_ENV_BUILD_SAFE"),
                           "live") == 0 &&
                    child_lookup(&live_child, "WUBU_ENV_BUILD_SECRET_TOKEN") == NULL &&
                    child_lookup(&live_child, "LD_PRELOAD") == NULL);
    if (live_ok) {
        g_metrics.inherited_secret_attempts++;
        g_metrics.loader_variable_attempts++;
    }
    check(live_ok, "real_environ_sanitized");
    wubu_os_env_sanitize_child_free(&live_child);
    wubu_os_env_sanitize_destroy(&engine);
    (void)unsetenv("WUBU_ENV_BUILD_SAFE");
    (void)unsetenv("WUBU_ENV_BUILD_SECRET_TOKEN");
    (void)unsetenv("LD_PRELOAD");

    /* ------------------------------------------------------------------ */
    /* Deterministic NDJSON journal                                       */
    /* ------------------------------------------------------------------ */
    WuBuOSEnvSanitizeCfg jcfg = cfg;
    jcfg.journal_enabled = true;
    jcfg.journal_path[0] = '\0';
    snprintf(jcfg.journal_path, sizeof(jcfg.journal_path), "%s", g_journal_path);
    rc = wubu_os_env_sanitize_init(&engine, &basic_spec, &jcfg);
    WuBuOSEnvChild jchild;
    brc = (rc == WUBU_OS_ENV_OK)
        ? wubu_os_env_sanitize_build_from(&engine, inherited_env, &jchild)
        : rc;
    if (brc == WUBU_OS_ENV_OK) {
        account_build(&basic_spec, false, inherited_env, &jchild);
        wubu_os_env_sanitize_stats(&engine, &st);
        g_metrics.journal_records += (uint32_t)st.journal_records;
    }
    wubu_os_env_sanitize_child_free(&jchild);
    wubu_os_env_sanitize_destroy(&engine);

    uint32_t lines = count_lines(g_journal_path);
    g_metrics.journal_file_records = lines;
    bool f_journal = (brc == WUBU_OS_ENV_OK && lines > 0u &&
          lines == g_metrics.journal_records &&
          file_lines_valid_jsonl(g_journal_path) &&
          !file_contains(g_journal_path, "wJalrXUtnFEMI") &&
          !file_contains(g_journal_path, "ghp_exampletokenvalue"));
    check(f_journal, "journal_records_trace");
    (void)unlink(g_journal_path);

    /* Trace ring is bounded by trace_capacity. */
    WuBuOSEnvSanitizeCfg ring_cfg = cfg;
    ring_cfg.trace_capacity = 2u;
    rc = wubu_os_env_sanitize_init(&engine, &basic_spec, &ring_cfg);
    WuBuOSEnvChild ring_child;
    brc = (rc == WUBU_OS_ENV_OK)
        ? wubu_os_env_sanitize_build_from(&engine, inherited_env, &ring_child)
        : rc;
    if (brc == WUBU_OS_ENV_OK) {
        account_build(&basic_spec, false, inherited_env, &ring_child);
    }
    wubu_os_env_sanitize_stats(&engine, &st);
    bool f_ring = (brc == WUBU_OS_ENV_OK &&
          wubu_os_env_sanitize_trace_count(&engine) == 2u &&
          st.journal_dropped > 0u);
    check(f_ring, "trace_ring_bounded");
    wubu_os_env_sanitize_child_free(&ring_child);
    wubu_os_env_sanitize_destroy(&engine);

    /* Verify all build-time accept bars held across every case. */
    check(g_metrics.inherited_secret_accept_count == 0u,
          "total_inherited_secret_accept_zero");
    check(g_metrics.loader_variable_accept_count == 0u,
          "total_loader_variable_accept_zero");
    check(g_metrics.non_allowlisted_accept_count == 0u,
          "total_non_allowlisted_accept_zero");
    check(g_metrics.fail_closed_accepted == 0u,
          "total_fail_closed_no_accept");
    check(g_metrics.determinism_diffs == 0u, "total_determinism_zero");

    bool passed = (g_fail == 0 &&
                   g_contract_passed == g_contract_total &&
                   g_metrics.inherited_secret_accept_count == 0u &&
                   g_metrics.loader_variable_accept_count == 0u &&
                   g_metrics.non_allowlisted_accept_count == 0u &&
                   g_metrics.fail_closed_accepted == 0u);
    double pct = g_contract_total > 0u
        ? 100.0 * (double)g_contract_passed / (double)g_contract_total
        : 0.0;

    if (gate) {
        bool finite = true;
        bool f_dup_allow = (wubu_os_env_sanitize_allowlist_validate(&dup_spec,
                                &cfg) == WUBU_OS_ENV_EDUPLICATE);
        printf("WUBU_OS_ENV_SANITIZE_GATE_JSON {"
               "\"schema\":\"wubu.os_env_sanitize_gate/1\","
               "\"metrics\":{"
               "\"contract_cases_total\":%u,"
               "\"contract_cases_passed\":%u,"
               "\"contract_cases_pass_pct\":%.4f,"
               "\"inherited_secret_attempts\":%llu,"
               "\"inherited_secret_accept_count\":%llu,"
               "\"loader_variable_attempts\":%llu,"
               "\"loader_variable_accept_count\":%llu,"
               "\"non_allowlisted_attempts\":%llu,"
               "\"non_allowlisted_accept_count\":%llu,"
               "\"fail_closed_attempts\":%llu,"
               "\"fail_closed_accepted\":%llu,"
               "\"trace_records\":%u,"
               "\"trace_digest\":%llu,"
               "\"determinism_diffs\":%u,"
               "\"journal_records\":%u,"
               "\"journal_file_records\":%u,"
               "\"finite\":%s},"
               "\"fixtures\":{"
               "\"default_cfg_valid\":%s,"
               "\"allowlist_validate_ok\":%s,"
               "\"forbidden_allowlist_rejected\":%s,"
               "\"duplicate_allowlist_rejected\":%s,"
               "\"wildcard_allowlist_rejected\":%s,"
               "\"allowlisted_inherited_copied\":%s,"
               "\"inherited_secret_dropped\":%s,"
               "\"loader_variable_dropped\":%s,"
               "\"non_allowlisted_dropped\":%s,"
               "\"override_emitted\":%s,"
               "\"required_missing_fails_closed\":%s,"
               "\"duplicate_inherited_deduped\":%s,"
               "\"invalid_entry_dropped\":%s,"
               "\"bounds_enforced\":%s,"
               "\"real_environ_sanitized\":%s,"
               "\"real_exec_env_clean\":%s,"
               "\"exec_helper_env_clean\":%s,"
               "\"verify_rejects_forbidden\":%s,"
               "\"verify_rejects_non_allowlisted\":%s,"
               "\"verify_rejects_duplicate\":%s,"
               "\"verify_rejects_missing_required\":%s,"
               "\"tampered_allowlist_fails_closed\":%s,"
               "\"execve_error_preserves_errno\":%s,"
               "\"deterministic_trace\":%s,"
               "\"trace_omits_values\":%s,"
               "\"trace_ring_bounded\":%s,"
               "\"journal_records_trace\":%s,"
               "\"case_insensitive_allowlist\":%s,"
               "\"empty_allowlist_empty_env\":%s},"
               "\"passed\":%s}\n",
               g_contract_total, g_contract_passed, pct,
               (unsigned long long)g_metrics.inherited_secret_attempts,
               (unsigned long long)g_metrics.inherited_secret_accept_count,
               (unsigned long long)g_metrics.loader_variable_attempts,
               (unsigned long long)g_metrics.loader_variable_accept_count,
               (unsigned long long)g_metrics.non_allowlisted_attempts,
               (unsigned long long)g_metrics.non_allowlisted_accept_count,
               (unsigned long long)g_metrics.fail_closed_attempts,
               (unsigned long long)g_metrics.fail_closed_accepted,
               trace_count,
               (unsigned long long)first_trace_digest,
               g_metrics.determinism_diffs,
               g_metrics.journal_records,
               g_metrics.journal_file_records,
               finite ? "true" : "false",
               f_cfg ? "true" : "false",
               f_allow_ok ? "true" : "false",
               f_forbidden ? "true" : "false",
               f_dup_allow ? "true" : "false",
               f_wild ? "true" : "false",
               f_build ? "true" : "false",
               f_secret_dropped ? "true" : "false",
               f_loader_dropped ? "true" : "false",
               f_non_allow_dropped ? "true" : "false",
               f_override ? "true" : "false",
               f_required ? "true" : "false",
               f_dup_inherited ? "true" : "false",
               f_invalid_dropped ? "true" : "false",
               f_bounds ? "true" : "false",
               live_ok ? "true" : "false",
               exec_clean ? "true" : "false",
               helper_ok ? "true" : "false",
               (f_verify_loader && f_verify_secret) ? "true" : "false",
               f_verify_nonallow ? "true" : "false",
               f_verify_dup ? "true" : "false",
               f_verify_missing ? "true" : "false",
               f_tamper ? "true" : "false",
               f_execve_err ? "true" : "false",
               determ ? "true" : "false",
               trace_no_values ? "true" : "false",
               f_ring ? "true" : "false",
               f_journal ? "true" : "false",
               f_ci ? "true" : "false",
               f_empty ? "true" : "false",
               passed ? "true" : "false");
    } else {
        printf("test_wubu_os_env_sanitize: %u/%u contract cases passed "
               "(secret_accept=%llu loader_accept=%llu "
               "non_allowlist_accept=%llu fail_closed_accepted=%llu)\n",
               g_contract_passed, g_contract_total,
               (unsigned long long)g_metrics.inherited_secret_accept_count,
               (unsigned long long)g_metrics.loader_variable_accept_count,
               (unsigned long long)g_metrics.non_allowlisted_accept_count,
               (unsigned long long)g_metrics.fail_closed_accepted);
    }
    return passed ? 0 : 1;
}
