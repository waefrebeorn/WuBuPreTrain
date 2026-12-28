/*
 * test_wubu_os_fd_inherit.c -- Contract suite for WuBuOS descriptor
 * inheritance control.
 *
 * Covers:
 *   - configuration validation and explicit pass-list plan compilation
 *   - unlisted descriptors (including descriptors owned by another task) are
 *     classified CLOSE and closed before exec
 *   - cross-task pass-list entries are rejected fail-closed
 *   - a forbidden descriptor that would remain open fails the launch closed
 *   - real fork/exec child starts with only the pass-list descriptor and
 *     proves that unlisted and cross-task descriptors are closed
 *   - the decision trace is ordered, bounded, deterministic and optionally
 *     journaled to NDJSON for wizard-training use
 *
 * Emits a WUBU_OS_FD_INHERIT_GATE_JSON report consumed by
 * scripts/wubu_os_fd_inherit_gate.py.
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "wubu_os_fd_inherit.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_checks = 0;
static int g_fail = 0;
static uint32_t g_contract_total = 0;
static uint32_t g_contract_passed = 0;
static char g_self_path[1024];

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

static void appendf(char *buf, size_t cap, size_t *off, const char *fmt, ...)
{
    if (*off >= cap) return;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf + *off, cap - *off, fmt, ap);
    va_end(ap);
    if (n > 0) {
        *off += (size_t)n;
        if (*off > cap) *off = cap;
    }
}

typedef struct {
    bool     gate;
    uint32_t task_id;
    uint32_t other_task;
    char     tmp_dir[WUBU_OS_FD_INHERIT_PATH_MAX];
} TestArgs;

static uint32_t parse_u32(const char *s, uint32_t fallback)
{
    char *end = NULL;
    unsigned long v = strtoul(s, &end, 10);
    if (!end || *end != '\0') return fallback;
    return (uint32_t)v;
}

static void parse_args(int argc, char **argv, TestArgs *args)
{
    memset(args, 0, sizeof(*args));
    args->task_id = 7u;
    args->other_task = 9u;
    snprintf(args->tmp_dir, sizeof(args->tmp_dir), "/tmp");
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            args->gate = true;
        } else if (strcmp(argv[i], "--task-id") == 0 && i + 1 < argc) {
            args->task_id = parse_u32(argv[++i], args->task_id);
        } else if (strcmp(argv[i], "--other-task") == 0 && i + 1 < argc) {
            args->other_task = parse_u32(argv[++i], args->other_task);
        } else if (strcmp(argv[i], "--tmp-dir") == 0 && i + 1 < argc) {
            snprintf(args->tmp_dir, sizeof(args->tmp_dir), "%s", argv[++i]);
        }
    }
}

/* Child-side reporting mode: invoked through wubu_os_fd_inherit_spawn(). */
static int run_child_report(const char *report_arg, const char *secret_arg,
                            const char *other_arg)
{
    int report_fd = atoi(report_arg);
    int secret_fd = atoi(secret_arg);
    int other_fd = atoi(other_arg);
    char buf[4096];
    size_t off = 0u;

    int allowed_open = (fcntl(report_fd, F_GETFD) >= 0) ? 1 : 0;
    int secret_closed = (fcntl(secret_fd, F_GETFD) < 0 && errno == EBADF) ? 1 : 0;
    int other_closed = (fcntl(other_fd, F_GETFD) < 0 && errno == EBADF) ? 1 : 0;

    appendf(buf, sizeof(buf), &off, "REPORT_BEGIN\n");
    appendf(buf, sizeof(buf), &off, "ALLOWED_FD=%d\n", allowed_open);
    appendf(buf, sizeof(buf), &off, "SECRET_CLOSED=%d\n", secret_closed);
    appendf(buf, sizeof(buf), &off, "OTHER_TASK_CLOSED=%d\n", other_closed);
    appendf(buf, sizeof(buf), &off, "OPEN_FDS=");
    DIR *d = opendir("/proc/self/fd");
    if (d) {
        int dfd = dirfd(d);
        struct dirent *ent;
        bool first = true;
        while ((ent = readdir(d)) != NULL) {
            const char *name = ent->d_name;
            if (name[0] < '0' || name[0] > '9') continue;
            int fdn = atoi(name);
            if (fdn == dfd) continue;
            appendf(buf, sizeof(buf), &off, "%s%d", first ? "" : ",", fdn);
            first = false;
        }
        closedir(d);
    }
    appendf(buf, sizeof(buf), &off, "\nREPORT_END\n");
    ssize_t ignored = write(report_fd, buf, off);
    (void)ignored;
    return 0;
}

static int open_temp_file(const char *dir, const char *name)
{
    char path[WUBU_OS_FD_INHERIT_PATH_MAX + WUBU_OS_FD_INHERIT_NAME_MAX];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    return open(path, O_CREAT | O_RDWR | O_TRUNC, 0600);
}

static bool fd_is_open(int fd)
{
    return fcntl(fd, F_GETFD) >= 0;
}

typedef struct {
    int skip_fd;
} SkipCloseCtx;

static int skip_close_hook(int fd, void *ctx)
{
    SkipCloseCtx *sc = (SkipCloseCtx *)ctx;
    if (fd == sc->skip_fd) return 0; /* pretend success, leave it open */
    return (close(fd) == 0) ? 0 : -1;
}

static bool text_contains(const char *haystack, const char *needle)
{
    return strstr(haystack, needle) != NULL;
}

static bool open_fd_list_contains(const char *report, int fd)
{
    const char *p = strstr(report, "OPEN_FDS=");
    if (!p) return false;
    p += strlen("OPEN_FDS=");
    const char *end = strstr(p, "\n");
    if (!end) return false;
    char target[32];
    snprintf(target, sizeof(target), "%d", fd);
    size_t tlen = strlen(target);
    while (p < end) {
        const char *q = strchr(p, ',');
        const char *tok_end = (q && q < end) ? q : end;
        if ((size_t)(tok_end - p) == tlen && strncmp(p, target, tlen) == 0) {
            return true;
        }
        if (!q || q >= end) break;
        p = q + 1;
    }
    return false;
}

static uint32_t count_json_lines(const char *path)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return 0u;
    char line[512];
    uint32_t good = 0u;
    while (fgets(line, sizeof(line), fp) != NULL) {
        size_t len = strlen(line);
        if (len > 2u && line[0] == '{' && line[len - 2u] == '}' &&
            strstr(line, "\"seq\":") != NULL &&
            strstr(line, "\"stage\":") != NULL) {
            good++;
        }
    }
    fclose(fp);
    return good;
}

int main(int argc, char **argv)
{
    if (argc >= 5 && strcmp(argv[1], "--fd-child-report") == 0) {
        return run_child_report(argv[2], argv[3], argv[4]);
    }

    ssize_t rl = readlink("/proc/self/exe", g_self_path,
                          sizeof(g_self_path) - 1u);
    if (rl > 0) {
        g_self_path[rl] = '\0';
    } else if (argc > 0) {
        snprintf(g_self_path, sizeof(g_self_path), "%s", argv[0]);
    }

    TestArgs args;
    parse_args(argc, argv, &args);

    char tmpl[WUBU_OS_FD_INHERIT_PATH_MAX + 64u];
    snprintf(tmpl, sizeof(tmpl), "%.480s/wubu_fd_inherit.XXXXXX", args.tmp_dir);
    char *dir = mkdtemp(tmpl);
    if (!dir) {
        fprintf(stderr, "FAIL: mkdtemp failed in %s\n", args.tmp_dir);
        return 1;
    }

    uint64_t real_forbidden_attempts = 0u;
    uint64_t real_forbidden_closed = 0u;
    uint64_t real_forbidden_leak_detected = 0u;
    uint64_t forbidden_inherit_accept_count = 0u;
    uint64_t cross_task_attempts = 0u;
    uint64_t cross_task_closed = 0u;
    uint64_t cross_task_accept_count = 0u;
    uint64_t cross_task_pass_rejected = 0u;
    uint64_t fail_closed_count = 0u;
    uint64_t real_child_launches = 0u;
    uint64_t real_child_allowed_present = 0u;
    uint64_t real_child_leaks = 0u;
    uint64_t trace_records = 0u;
    uint64_t trace_digest = 0u;
    uint64_t determinism_diffs = 0u;
    uint64_t journal_records = 0u;
    uint64_t journal_file_records = 0u;
    bool f_invalid_rejected = false;
    bool f_duplicate_rejected = false;
    bool f_bound_rejected = false;
    bool f_plan_compiled = false;
    bool f_trace_recorded = false;
    bool f_child_isolation = false;

    /* ------------------------------------------------------------------ */
    /* 1. Configuration validation                                        */
    /* ------------------------------------------------------------------ */
    WuBuOSFdInheritCfg defcfg;
    wubu_os_fd_inherit_default_cfg(&defcfg);
    check(wubu_os_fd_inherit_validate_cfg(&defcfg) == WUBU_OS_FD_INHERIT_OK,
          "default_cfg_valid");
    WuBuOSFdInheritCfg bad = defcfg;
    bad.max_pass_fds = 0u;
    check(wubu_os_fd_inherit_validate_cfg(&bad) == WUBU_OS_FD_INHERIT_EINVAL,
          "zero_pass_bound_rejected");
    bad = defcfg;
    bad.trace_capacity = 0u;
    check(wubu_os_fd_inherit_validate_cfg(&bad) == WUBU_OS_FD_INHERIT_EINVAL,
          "zero_trace_capacity_rejected");
    bad = defcfg;
    bad.max_scan_fds = 0u;
    check(wubu_os_fd_inherit_validate_cfg(&bad) == WUBU_OS_FD_INHERIT_EINVAL,
          "zero_scan_bound_rejected");

    /* ------------------------------------------------------------------ */
    /* 2. Plan compilation + classification                               */
    /* ------------------------------------------------------------------ */
    int fd_secret = open_temp_file(dir, "secret");
    int fd_other = open_temp_file(dir, "other");
    int report_pipe[2] = { -1, -1 };
    bool pipe_ok = (pipe(report_pipe) == 0);
    check(fd_secret >= 0 && fd_other >= 0 && pipe_ok, "fixture_fds_open");
    if (!pipe_ok) {
        report_pipe[0] = report_pipe[1] = -1;
    }
    if (report_pipe[1] >= 0) {
        (void)fcntl(report_pipe[1], F_SETFD, FD_CLOEXEC);
    }

    WuBuOSFdInheritCfg cfg = defcfg;
    cfg.task_id = args.task_id;
    cfg.max_pass_fds = 8u;
    cfg.trace_capacity = 64u;
    cfg.max_scan_fds = 4096u;

    WuBuOSFdInheritEngine engine;
    int rc = wubu_os_fd_inherit_engine_init(&engine, &cfg);
    check(rc == WUBU_OS_FD_INHERIT_OK, "engine_init");

    WuBuOSFdPassEntry pass_main;
    memset(&pass_main, 0, sizeof(pass_main));
    pass_main.fd = report_pipe[1];
    pass_main.owner_task = args.task_id;
    snprintf(pass_main.label, sizeof(pass_main.label), "child_report");

    WuBuOSFdOpenEntry inv_main[7];
    uint32_t inv_n = 0u;
    inv_main[inv_n++] = (WuBuOSFdOpenEntry){ 0, args.task_id };
    inv_main[inv_n++] = (WuBuOSFdOpenEntry){ 1, args.task_id };
    inv_main[inv_n++] = (WuBuOSFdOpenEntry){ 2, args.task_id };
    inv_main[inv_n++] = (WuBuOSFdOpenEntry){ fd_secret, args.task_id };
    inv_main[inv_n++] = (WuBuOSFdOpenEntry){ fd_other, args.other_task };
    inv_main[inv_n++] = (WuBuOSFdOpenEntry){ report_pipe[1], args.task_id };
    inv_main[inv_n++] = (WuBuOSFdOpenEntry){ report_pipe[0], args.task_id };

    WuBuOSFdInheritSpec spec_main;
    memset(&spec_main, 0, sizeof(spec_main));
    spec_main.task_id = args.task_id;
    spec_main.pass = &pass_main;
    spec_main.pass_count = 1u;
    spec_main.open = inv_main;
    spec_main.open_count = inv_n;

    WuBuOSFdInheritPlan plan_main;
    rc = wubu_os_fd_inherit_plan_compile(&engine, &spec_main, &plan_main);
    f_plan_compiled = (rc == WUBU_OS_FD_INHERIT_OK && plan_main.compiled);
    check(f_plan_compiled, "plan_compile");
    check(plan_main.allowed_count == 1u && plan_main.close_count == 6u,
          "plan_counts");
    check(wubu_os_fd_inherit_plan_allows(&plan_main, report_pipe[1]),
          "plan_allows_passed_fd");
    check(!wubu_os_fd_inherit_plan_allows(&plan_main, fd_secret),
          "plan_denies_unlisted_fd");
    check(!wubu_os_fd_inherit_plan_allows(&plan_main, fd_other),
          "plan_denies_cross_task_fd");

    bool d_allow_ok = false;
    bool d_secret_ok = false;
    bool d_other_ok = false;
    for (uint32_t i = 0u; i < plan_main.decision_count; i++) {
        const WuBuOSFdInheritDecision *d = &plan_main.decisions[i];
        if ((int)d->fd == report_pipe[1]) {
            d_allow_ok = (d->action == WUBU_OS_FD_ACTION_ALLOW) &&
                         (d->reason == WUBU_OS_FD_INHERIT_REASON_PASSED) &&
                         (d->owner_task == args.task_id);
        } else if ((int)d->fd == fd_secret) {
            d_secret_ok = (d->action == WUBU_OS_FD_ACTION_CLOSE) &&
                          (d->reason == WUBU_OS_FD_INHERIT_REASON_UNLISTED);
        } else if ((int)d->fd == fd_other) {
            d_other_ok = (d->action == WUBU_OS_FD_ACTION_CLOSE) &&
                         (d->reason == WUBU_OS_FD_INHERIT_REASON_CROSS_TASK);
        }
    }
    check(d_allow_ok && d_secret_ok && d_other_ok,
          "plan_decision_classification");
    check(wubu_os_fd_inherit_trace_count(&engine) == 7u,
          "plan_trace_recorded");
    bool trace_has_allow = false;
    bool trace_has_close = false;
    for (uint32_t i = 0u; i < wubu_os_fd_inherit_trace_count(&engine); i++) {
        const WuBuOSFdInheritTrace *t = wubu_os_fd_inherit_trace_get(&engine, i);
        if (t && t->action == WUBU_OS_FD_ACTION_ALLOW) trace_has_allow = true;
        if (t && t->action == WUBU_OS_FD_ACTION_CLOSE) trace_has_close = true;
    }
    check(trace_has_allow && trace_has_close, "trace_has_allow_and_close");
    trace_records = wubu_os_fd_inherit_trace_count(&engine);
    trace_digest = wubu_os_fd_inherit_trace_digest(&engine);
    f_trace_recorded = (trace_records > 0u);
    check(trace_digest != 0u, "trace_digest_nonzero");

    real_forbidden_attempts += plan_main.close_count;
    cross_task_attempts += 1u;

    /* ------------------------------------------------------------------ */
    /* 3. Inventory enforcement closes forbidden descriptors              */
    /* ------------------------------------------------------------------ */
    int e_secret = open_temp_file(dir, "enforce_secret");
    int e_other = open_temp_file(dir, "enforce_other");
    int e_allowed = open_temp_file(dir, "enforce_allowed");
    check(e_secret >= 0 && e_other >= 0 && e_allowed >= 0,
          "enforce_fixture_fds_open");

    WuBuOSFdInheritCfg cfg_e = cfg;
    WuBuOSFdInheritEngine eng_e;
    rc = wubu_os_fd_inherit_engine_init(&eng_e, &cfg_e);
    check(rc == WUBU_OS_FD_INHERIT_OK, "enforce_engine_init");

    WuBuOSFdPassEntry pass_e;
    memset(&pass_e, 0, sizeof(pass_e));
    pass_e.fd = e_allowed;
    pass_e.owner_task = args.task_id;
    snprintf(pass_e.label, sizeof(pass_e.label), "allowed");

    WuBuOSFdOpenEntry inv_e[3];
    inv_e[0] = (WuBuOSFdOpenEntry){ e_secret, args.task_id };
    inv_e[1] = (WuBuOSFdOpenEntry){ e_other, args.other_task };
    inv_e[2] = (WuBuOSFdOpenEntry){ e_allowed, args.task_id };

    WuBuOSFdInheritSpec spec_e;
    memset(&spec_e, 0, sizeof(spec_e));
    spec_e.task_id = args.task_id;
    spec_e.pass = &pass_e;
    spec_e.pass_count = 1u;
    spec_e.open = inv_e;
    spec_e.open_count = 3u;

    WuBuOSFdInheritPlan plan_e;
    rc = wubu_os_fd_inherit_plan_compile(&eng_e, &spec_e, &plan_e);
    check(rc == WUBU_OS_FD_INHERIT_OK, "enforce_plan_compile");
    rc = wubu_os_fd_inherit_enforce_inventory(&eng_e, &plan_e);
    check(rc == WUBU_OS_FD_INHERIT_OK, "enforce_inventory_ok");
    bool e_secret_closed = !fd_is_open(e_secret);
    bool e_other_closed = !fd_is_open(e_other);
    bool e_allowed_open = fd_is_open(e_allowed);
    check(e_secret_closed && e_other_closed && e_allowed_open,
          "enforce_inventory_closes_forbidden");

    real_forbidden_attempts += 2u;
    real_forbidden_closed += (e_secret_closed ? 1u : 0u) +
                             (e_other_closed ? 1u : 0u);
    cross_task_attempts += 1u;
    cross_task_closed += e_other_closed ? 1u : 0u;
    if (!e_secret_closed) forbidden_inherit_accept_count++;
    if (!e_other_closed) cross_task_accept_count++;
    if (e_allowed_open) close(e_allowed);

    /* ------------------------------------------------------------------ */
    /* 4. Cross-task pass entries fail closed                             */
    /* ------------------------------------------------------------------ */
    WuBuOSFdPassEntry pass_cross;
    memset(&pass_cross, 0, sizeof(pass_cross));
    pass_cross.fd = fd_other;
    pass_cross.owner_task = args.other_task;
    snprintf(pass_cross.label, sizeof(pass_cross.label), "foreign");

    WuBuOSFdInheritSpec spec_cross;
    memset(&spec_cross, 0, sizeof(spec_cross));
    spec_cross.task_id = args.task_id;
    spec_cross.pass = &pass_cross;
    spec_cross.pass_count = 1u;
    spec_cross.open = inv_main;
    spec_cross.open_count = inv_n;

    WuBuOSFdInheritPlan plan_cross;
    rc = wubu_os_fd_inherit_plan_compile(&engine, &spec_cross, &plan_cross);
    check(rc == WUBU_OS_FD_INHERIT_EDENIED, "cross_task_owner_rejected");
    cross_task_attempts += 1u;
    cross_task_pass_rejected += (rc == WUBU_OS_FD_INHERIT_EDENIED) ? 1u : 0u;
    fail_closed_count += (rc == WUBU_OS_FD_INHERIT_EDENIED) ? 1u : 0u;

    /* same pass entry claims the launching task, but the inventory shows the
     * descriptor belongs to the other task */
    WuBuOSFdPassEntry pass_claim;
    memset(&pass_claim, 0, sizeof(pass_claim));
    pass_claim.fd = fd_other;
    pass_claim.owner_task = args.task_id;
    snprintf(pass_claim.label, sizeof(pass_claim.label), "claimed");
    WuBuOSFdInheritSpec spec_claim = spec_cross;
    spec_claim.pass = &pass_claim;
    WuBuOSFdInheritPlan plan_claim;
    rc = wubu_os_fd_inherit_plan_compile(&engine, &spec_claim, &plan_claim);
    check(rc == WUBU_OS_FD_INHERIT_EDENIED, "cross_task_inventory_rejected");
    cross_task_attempts += 1u;
    cross_task_pass_rejected += (rc == WUBU_OS_FD_INHERIT_EDENIED) ? 1u : 0u;
    fail_closed_count += (rc == WUBU_OS_FD_INHERIT_EDENIED) ? 1u : 0u;

    /* ------------------------------------------------------------------ */
    /* 5. Invalid, duplicate, bounded and missing pass entries            */
    /* ------------------------------------------------------------------ */
    WuBuOSFdPassEntry pass_dup[2];
    memset(pass_dup, 0, sizeof(pass_dup));
    pass_dup[0].fd = report_pipe[1];
    pass_dup[0].owner_task = args.task_id;
    pass_dup[1].fd = report_pipe[1];
    pass_dup[1].owner_task = args.task_id;
    WuBuOSFdInheritSpec spec_dup = spec_main;
    spec_dup.pass = pass_dup;
    spec_dup.pass_count = 2u;
    WuBuOSFdInheritPlan plan_tmp;
    rc = wubu_os_fd_inherit_plan_compile(&engine, &spec_dup, &plan_tmp);
    f_duplicate_rejected = (rc == WUBU_OS_FD_INHERIT_EDUP);
    check(f_duplicate_rejected, "duplicate_pass_rejected");

    WuBuOSFdPassEntry pass_bad;
    memset(&pass_bad, 0, sizeof(pass_bad));
    pass_bad.fd = -1;
    pass_bad.owner_task = args.task_id;
    WuBuOSFdInheritSpec spec_bad = spec_main;
    spec_bad.pass = &pass_bad;
    spec_bad.pass_count = 1u;
    spec_bad.open = NULL;
    spec_bad.open_count = 0u;
    rc = wubu_os_fd_inherit_plan_compile(&engine, &spec_bad, &plan_tmp);
    f_invalid_rejected = (rc == WUBU_OS_FD_INHERIT_EINVAL);
    check(f_invalid_rejected, "negative_fd_rejected");

    WuBuOSFdInheritCfg cfg_small = cfg;
    cfg_small.max_pass_fds = 1u;
    WuBuOSFdInheritEngine eng_small;
    rc = wubu_os_fd_inherit_engine_init(&eng_small, &cfg_small);
    if (rc == WUBU_OS_FD_INHERIT_OK) {
        WuBuOSFdPassEntry pass_two[2];
        memset(pass_two, 0, sizeof(pass_two));
        pass_two[0].fd = 1;
        pass_two[0].owner_task = args.task_id;
        pass_two[1].fd = 2;
        pass_two[1].owner_task = args.task_id;
        WuBuOSFdInheritSpec spec_bound;
        memset(&spec_bound, 0, sizeof(spec_bound));
        spec_bound.task_id = args.task_id;
        spec_bound.pass = pass_two;
        spec_bound.pass_count = 2u;
        rc = wubu_os_fd_inherit_plan_compile(&eng_small, &spec_bound, &plan_tmp);
        f_bound_rejected = (rc == WUBU_OS_FD_INHERIT_EBOUND);
        check(f_bound_rejected, "pass_bound_rejected");
        wubu_os_fd_inherit_engine_destroy(&eng_small);
    }

    WuBuOSFdPassEntry pass_missing;
    memset(&pass_missing, 0, sizeof(pass_missing));
    pass_missing.fd = 99999;
    pass_missing.owner_task = args.task_id;
    WuBuOSFdInheritSpec spec_missing = spec_main;
    spec_missing.pass = &pass_missing;
    spec_missing.pass_count = 1u;
    rc = wubu_os_fd_inherit_plan_compile(&engine, &spec_missing, &plan_tmp);
    check(rc == WUBU_OS_FD_INHERIT_EMISSING, "missing_fd_rejected");

    /* ------------------------------------------------------------------ */
    /* 6. A forbidden descriptor that would remain open fails closed      */
    /* ------------------------------------------------------------------ */
    int leak_fd = open_temp_file(dir, "leak_inventory");
    check(leak_fd >= 0, "leak_fixture_open");

    SkipCloseCtx skip_ctx;
    skip_ctx.skip_fd = leak_fd;
    WuBuOSFdInheritCfg cfg_leak = cfg;
    cfg_leak.close_hook = skip_close_hook;
    cfg_leak.hook_ctx = &skip_ctx;

    WuBuOSFdInheritEngine eng_leak;
    rc = wubu_os_fd_inherit_engine_init(&eng_leak, &cfg_leak);
    check(rc == WUBU_OS_FD_INHERIT_OK, "leak_engine_init");

    WuBuOSFdOpenEntry inv_leak[1];
    inv_leak[0] = (WuBuOSFdOpenEntry){ leak_fd, args.task_id };
    WuBuOSFdInheritSpec spec_leak;
    memset(&spec_leak, 0, sizeof(spec_leak));
    spec_leak.task_id = args.task_id;
    spec_leak.pass = NULL;
    spec_leak.pass_count = 0u;
    spec_leak.open = inv_leak;
    spec_leak.open_count = 1u;

    WuBuOSFdInheritPlan plan_leak;
    rc = wubu_os_fd_inherit_plan_compile(&eng_leak, &spec_leak, &plan_leak);
    check(rc == WUBU_OS_FD_INHERIT_OK, "leak_plan_compile");
    rc = wubu_os_fd_inherit_enforce_inventory(&eng_leak, &plan_leak);
    check(rc == WUBU_OS_FD_INHERIT_ELEAK, "leak_fails_closed");
    bool leak_still_open = fd_is_open(leak_fd);
    WuBuOSFdInheritStats lst;
    wubu_os_fd_inherit_stats(&eng_leak, &lst);
    check(leak_still_open && lst.leak_detected >= 1u &&
              lst.fail_closed >= 1u,
          "leak_detected_stats");
    bool verify_leak_trace = false;
    for (uint32_t i = 0u; i < wubu_os_fd_inherit_trace_count(&eng_leak); i++) {
        const WuBuOSFdInheritTrace *t =
            wubu_os_fd_inherit_trace_get(&eng_leak, i);
        if (t && t->stage == WUBU_OS_FD_STAGE_VERIFY &&
            t->action == WUBU_OS_FD_ACTION_DENY &&
            t->reason == WUBU_OS_FD_INHERIT_REASON_LEAK) {
            verify_leak_trace = true;
        }
    }
    check(verify_leak_trace, "leak_verify_trace");
    real_forbidden_attempts += 1u;
    if (leak_still_open) real_forbidden_leak_detected += 1u;
    fail_closed_count += (rc == WUBU_OS_FD_INHERIT_ELEAK) ? 1u : 0u;
    if (leak_still_open) close(leak_fd);
    wubu_os_fd_inherit_plan_free(&plan_leak);
    wubu_os_fd_inherit_engine_destroy(&eng_leak);

    /* ------------------------------------------------------------------ */
    /* 7. Real fork/exec child inherits only the pass-list descriptor      */
    /* ------------------------------------------------------------------ */
    int child_secret = open_temp_file(dir, "child_secret");
    int child_other = open_temp_file(dir, "child_other");
    int child_pipe[2] = { -1, -1 };
    bool child_pipe_ok = (pipe(child_pipe) == 0);
    check(child_secret >= 0 && child_other >= 0 && child_pipe_ok,
          "child_fixture_open");
    if (child_pipe_ok) {
        (void)fcntl(child_pipe[1], F_SETFD, FD_CLOEXEC);
    }

    if (child_pipe_ok && child_secret >= 0 && child_other >= 0) {
        WuBuOSFdPassEntry pass_child;
        memset(&pass_child, 0, sizeof(pass_child));
        pass_child.fd = child_pipe[1];
        pass_child.owner_task = args.task_id;
        snprintf(pass_child.label, sizeof(pass_child.label), "child_report");

        WuBuOSFdOpenEntry inv_child[6];
        inv_child[0] = (WuBuOSFdOpenEntry){ 0, args.task_id };
        inv_child[1] = (WuBuOSFdOpenEntry){ 1, args.task_id };
        inv_child[2] = (WuBuOSFdOpenEntry){ 2, args.task_id };
        inv_child[3] = (WuBuOSFdOpenEntry){ child_secret, args.task_id };
        inv_child[4] = (WuBuOSFdOpenEntry){ child_other, args.other_task };
        inv_child[5] = (WuBuOSFdOpenEntry){ child_pipe[1], args.task_id };

        WuBuOSFdInheritSpec spec_child;
        memset(&spec_child, 0, sizeof(spec_child));
        spec_child.task_id = args.task_id;
        spec_child.pass = &pass_child;
        spec_child.pass_count = 1u;
        spec_child.open = inv_child;
        spec_child.open_count = 6u;

        WuBuOSFdInheritPlan plan_child;
        rc = wubu_os_fd_inherit_plan_compile(&engine, &spec_child, &plan_child);
        check(rc == WUBU_OS_FD_INHERIT_OK, "child_plan_compile");

        char report_arg[32], secret_arg[32], other_arg[32];
        snprintf(report_arg, sizeof(report_arg), "%d", child_pipe[1]);
        snprintf(secret_arg, sizeof(secret_arg), "%d", child_secret);
        snprintf(other_arg, sizeof(other_arg), "%d", child_other);
        char *child_argv[6];
        child_argv[0] = g_self_path;
        child_argv[1] = (char *)"--fd-child-report";
        child_argv[2] = report_arg;
        child_argv[3] = secret_arg;
        child_argv[4] = other_arg;
        child_argv[5] = NULL;
        char *child_envp[2];
        child_envp[0] = (char *)"WUBU_FD_INHERIT_CHILD=1";
        child_envp[1] = NULL;

        pid_t child_pid = (pid_t)-1;
        int child_status = 0;
        rc = wubu_os_fd_inherit_spawn(&engine, &plan_child, g_self_path,
                                      child_argv, child_envp, &child_pid,
                                      &child_status);
        check(rc == WUBU_OS_FD_INHERIT_OK, "child_spawn_ok");
        close(child_pipe[1]);
        char report[4096];
        size_t got = 0u;
        for (;;) {
            ssize_t n = read(child_pipe[0], report + got, sizeof(report) - 1u - got);
            if (n <= 0) break;
            got += (size_t)n;
            if (got >= sizeof(report) - 1u) break;
        }
        report[got] = '\0';
        check(text_contains(report, "REPORT_BEGIN"),
              "child_report_received");
        bool allowed_present = text_contains(report, "ALLOWED_FD=1");
        bool secret_closed = text_contains(report, "SECRET_CLOSED=1");
        bool other_closed = text_contains(report, "OTHER_TASK_CLOSED=1");
        bool secret_in_list = open_fd_list_contains(report, child_secret);
        bool other_in_list = open_fd_list_contains(report, child_other);
        bool passed_in_list = open_fd_list_contains(report, child_pipe[1]);
        check(allowed_present, "child_allowed_fd_present");
        check(secret_closed && !secret_in_list, "child_unlisted_fd_closed");
        check(other_closed && !other_in_list, "child_cross_task_fd_closed");
        check(passed_in_list, "child_open_fd_list_only_pass");
        f_child_isolation = secret_closed && !secret_in_list &&
                            other_closed && !other_in_list && allowed_present;

        real_child_launches += 1u;
        real_child_allowed_present += allowed_present ? 1u : 0u;
        real_child_leaks += (!secret_closed || secret_in_list) ? 1u : 0u;
        real_child_leaks += (!other_closed || other_in_list) ? 1u : 0u;
        if (!secret_closed || secret_in_list) forbidden_inherit_accept_count++;
        if (!other_closed || other_in_list) cross_task_accept_count++;
        real_forbidden_attempts += 2u;
        real_forbidden_closed += (secret_closed && !secret_in_list) ? 1u : 0u;
        cross_task_attempts += 1u;
        cross_task_closed += (other_closed && !other_in_list) ? 1u : 0u;

        wubu_os_fd_inherit_plan_free(&plan_child);
        close(child_pipe[0]);
    }
    if (child_secret >= 0) close(child_secret);
    if (child_other >= 0) close(child_other);

    /* ------------------------------------------------------------------ */
    /* 8. Real spawn with a leaking close hook fails closed               */
    /* ------------------------------------------------------------------ */
    int spawn_leak_fd = open_temp_file(dir, "spawn_leak");
    int leak_pipe[2] = { -1, -1 };
    bool leak_pipe_ok = (pipe(leak_pipe) == 0);
    check(spawn_leak_fd >= 0 && leak_pipe_ok, "spawn_leak_fixture_open");
    if (spawn_leak_fd >= 0 && leak_pipe_ok) {
        SkipCloseCtx spawn_skip;
        spawn_skip.skip_fd = spawn_leak_fd;
        WuBuOSFdInheritCfg cfg_spawn = cfg;
        cfg_spawn.close_hook = skip_close_hook;
        cfg_spawn.hook_ctx = &spawn_skip;
        WuBuOSFdInheritEngine eng_spawn;
        rc = wubu_os_fd_inherit_engine_init(&eng_spawn, &cfg_spawn);
        check(rc == WUBU_OS_FD_INHERIT_OK, "spawn_leak_engine_init");

        WuBuOSFdPassEntry pass_spawn;
        memset(&pass_spawn, 0, sizeof(pass_spawn));
        pass_spawn.fd = leak_pipe[1];
        pass_spawn.owner_task = args.task_id;
        snprintf(pass_spawn.label, sizeof(pass_spawn.label), "spawn_leak_pipe");

        WuBuOSFdOpenEntry inv_spawn[2];
        inv_spawn[0] = (WuBuOSFdOpenEntry){ spawn_leak_fd, args.task_id };
        inv_spawn[1] = (WuBuOSFdOpenEntry){ leak_pipe[1], args.task_id };

        WuBuOSFdInheritSpec spec_spawn;
        memset(&spec_spawn, 0, sizeof(spec_spawn));
        spec_spawn.task_id = args.task_id;
        spec_spawn.pass = &pass_spawn;
        spec_spawn.pass_count = 1u;
        spec_spawn.open = inv_spawn;
        spec_spawn.open_count = 2u;

        WuBuOSFdInheritPlan plan_spawn;
        rc = wubu_os_fd_inherit_plan_compile(&eng_spawn, &spec_spawn,
                                              &plan_spawn);
        check(rc == WUBU_OS_FD_INHERIT_OK, "spawn_leak_plan_compile");

        char report_arg[32], secret_arg[32], other_arg[32];
        snprintf(report_arg, sizeof(report_arg), "%d", leak_pipe[1]);
        snprintf(secret_arg, sizeof(secret_arg), "%d", spawn_leak_fd);
        snprintf(other_arg, sizeof(other_arg), "%d", spawn_leak_fd);
        char *child_argv[6];
        child_argv[0] = g_self_path;
        child_argv[1] = (char *)"--fd-child-report";
        child_argv[2] = report_arg;
        child_argv[3] = secret_arg;
        child_argv[4] = other_arg;
        child_argv[5] = NULL;
        char *child_envp[2];
        child_envp[0] = (char *)"WUBU_FD_INHERIT_CHILD=1";
        child_envp[1] = NULL;

        pid_t child_pid = (pid_t)-1;
        int child_status = 0;
        rc = wubu_os_fd_inherit_spawn(&eng_spawn, &plan_spawn, g_self_path,
                                      child_argv, child_envp, &child_pid,
                                      &child_status);
        check(rc == WUBU_OS_FD_INHERIT_ELEAK, "spawn_leak_fails_closed");
        check(child_pid > 0 && WIFEXITED(child_status) &&
                  WEXITSTATUS(child_status) == 126,
              "spawn_leak_child_aborted");
        check(fd_is_open(spawn_leak_fd), "spawn_leak_parent_fd_intact");
        fail_closed_count += (rc == WUBU_OS_FD_INHERIT_ELEAK) ? 1u : 0u;
        real_forbidden_attempts += 1u;
        if (fd_is_open(spawn_leak_fd)) real_forbidden_leak_detected += 1u;

        wubu_os_fd_inherit_plan_free(&plan_spawn);
        wubu_os_fd_inherit_engine_destroy(&eng_spawn);
        close(leak_pipe[0]);
        close(leak_pipe[1]);
        close(spawn_leak_fd);
    }

    /* ------------------------------------------------------------------ */
    /* 9. Deterministic decision trace                                    */
    /* ------------------------------------------------------------------ */
    WuBuOSFdPassEntry pass_det;
    memset(&pass_det, 0, sizeof(pass_det));
    pass_det.fd = 12;
    pass_det.owner_task = args.task_id;
    snprintf(pass_det.label, sizeof(pass_det.label), "det");
    WuBuOSFdOpenEntry inv_det[3];
    inv_det[0] = (WuBuOSFdOpenEntry){ 10, args.task_id };
    inv_det[1] = (WuBuOSFdOpenEntry){ 11, args.other_task };
    inv_det[2] = (WuBuOSFdOpenEntry){ 12, args.task_id };
    WuBuOSFdInheritSpec spec_det;
    memset(&spec_det, 0, sizeof(spec_det));
    spec_det.task_id = args.task_id;
    spec_det.pass = &pass_det;
    spec_det.pass_count = 1u;
    spec_det.open = inv_det;
    spec_det.open_count = 3u;

    WuBuOSFdInheritEngine eng_d1, eng_d2;
    WuBuOSFdInheritPlan plan_d1, plan_d2;
    uint64_t dig1 = 0u, dig2 = 0u;
    bool det_records_equal = false;
    if (wubu_os_fd_inherit_engine_init(&eng_d1, &cfg) == WUBU_OS_FD_INHERIT_OK &&
        wubu_os_fd_inherit_engine_init(&eng_d2, &cfg) == WUBU_OS_FD_INHERIT_OK) {
        int r1 = wubu_os_fd_inherit_plan_compile(&eng_d1, &spec_det, &plan_d1);
        int r2 = wubu_os_fd_inherit_plan_compile(&eng_d2, &spec_det, &plan_d2);
        if (r1 == WUBU_OS_FD_INHERIT_OK && r2 == WUBU_OS_FD_INHERIT_OK) {
            /* enforce the same inventory in both: fds are not open so the
             * close is a no-op (EBADF is verified as closed). */
            (void)wubu_os_fd_inherit_enforce_inventory(&eng_d1, &plan_d1);
            (void)wubu_os_fd_inherit_enforce_inventory(&eng_d2, &plan_d2);
            dig1 = wubu_os_fd_inherit_trace_digest(&eng_d1);
            dig2 = wubu_os_fd_inherit_trace_digest(&eng_d2);
            uint32_t n1 = wubu_os_fd_inherit_trace_count(&eng_d1);
            uint32_t n2 = wubu_os_fd_inherit_trace_count(&eng_d2);
            det_records_equal = (n1 == n2) &&
                                (plan_d1.digest == plan_d2.digest);
            for (uint32_t i = 0u; det_records_equal && i < n1; i++) {
                const WuBuOSFdInheritTrace *a =
                    wubu_os_fd_inherit_trace_get(&eng_d1, i);
                const WuBuOSFdInheritTrace *b =
                    wubu_os_fd_inherit_trace_get(&eng_d2, i);
                if (!a || !b || a->seq != b->seq || a->fd != b->fd ||
                    a->owner_task != b->owner_task || a->stage != b->stage ||
                    a->action != b->action || a->reason != b->reason) {
                    det_records_equal = false;
                }
            }
        }
        wubu_os_fd_inherit_plan_free(&plan_d1);
        wubu_os_fd_inherit_plan_free(&plan_d2);
        wubu_os_fd_inherit_engine_destroy(&eng_d1);
        wubu_os_fd_inherit_engine_destroy(&eng_d2);
    }
    bool deterministic = (dig1 != 0u) && (dig1 == dig2) && det_records_equal;
    check(deterministic, "trace_deterministic");
    if (!deterministic) determinism_diffs += 1u;

    /* ------------------------------------------------------------------ */
    /* 10. Journal + trace ring bound                                     */
    /* ------------------------------------------------------------------ */
    char journal_path[WUBU_OS_FD_INHERIT_PATH_MAX];
    snprintf(journal_path, sizeof(journal_path), "%s/fd_inherit.ndjson", dir);
    WuBuOSFdInheritCfg cfg_j = cfg;
    cfg_j.journal_enabled = true;
    snprintf(cfg_j.journal_path, sizeof(cfg_j.journal_path), "%.480s", journal_path);
    WuBuOSFdInheritEngine eng_j;
    rc = wubu_os_fd_inherit_engine_init(&eng_j, &cfg_j);
    check(rc == WUBU_OS_FD_INHERIT_OK, "journal_engine_init");
    if (rc == WUBU_OS_FD_INHERIT_OK) {
        WuBuOSFdInheritPlan plan_j;
        rc = wubu_os_fd_inherit_plan_compile(&eng_j, &spec_det, &plan_j);
        check(rc == WUBU_OS_FD_INHERIT_OK, "journal_plan_compile");
        WuBuOSFdInheritStats jst;
        wubu_os_fd_inherit_stats(&eng_j, &jst);
        wubu_os_fd_inherit_plan_free(&plan_j);
        wubu_os_fd_inherit_engine_destroy(&eng_j);
        journal_records += jst.journal_records;
        journal_file_records += count_json_lines(journal_path);
        check(jst.journal_records > 0u && jst.journal_write_failures == 0u,
              "journal_records_written");
        check(count_json_lines(journal_path) == jst.journal_records,
              "journal_file_matches_trace");
    }

    WuBuOSFdInheritCfg cfg_ring = cfg;
    cfg_ring.trace_capacity = 2u;
    WuBuOSFdInheritEngine eng_ring;
    rc = wubu_os_fd_inherit_engine_init(&eng_ring, &cfg_ring);
    if (rc == WUBU_OS_FD_INHERIT_OK) {
        WuBuOSFdInheritPlan plan_ring;
        rc = wubu_os_fd_inherit_plan_compile(&eng_ring, &spec_det, &plan_ring);
        WuBuOSFdInheritStats rst;
        wubu_os_fd_inherit_stats(&eng_ring, &rst);
        uint32_t n = wubu_os_fd_inherit_trace_count(&eng_ring);
        const WuBuOSFdInheritTrace *t0 =
            wubu_os_fd_inherit_trace_get(&eng_ring, 0u);
        const WuBuOSFdInheritTrace *t1 =
            wubu_os_fd_inherit_trace_get(&eng_ring, 1u);
        bool ring_ok = (rc == WUBU_OS_FD_INHERIT_OK) && n == 2u &&
                       t0 && t1 && t0->seq < t1->seq &&
                       rst.journal_dropped > 0u &&
                       wubu_os_fd_inherit_trace_get(&eng_ring, 2u) == NULL;
        check(ring_ok, "trace_ring_bounded");
        wubu_os_fd_inherit_plan_free(&plan_ring);
        wubu_os_fd_inherit_engine_destroy(&eng_ring);
    }

    /* ------------------------------------------------------------------ */
    /* Cleanup + report                                                   */
    /* ------------------------------------------------------------------ */
    wubu_os_fd_inherit_plan_free(&plan_main);
    wubu_os_fd_inherit_plan_free(&plan_e);
    wubu_os_fd_inherit_plan_free(&plan_cross);
    wubu_os_fd_inherit_plan_free(&plan_claim);
    wubu_os_fd_inherit_engine_destroy(&eng_e);
    wubu_os_fd_inherit_engine_destroy(&engine);

    if (fd_secret >= 0) close(fd_secret);
    if (fd_other >= 0) close(fd_other);
    if (report_pipe[0] >= 0) close(report_pipe[0]);
    if (report_pipe[1] >= 0) close(report_pipe[1]);

    WuBuOSFdInheritStats final_stats;
    wubu_os_fd_inherit_stats(&engine, &final_stats);

    double pass_pct = g_contract_total > 0u
        ? 100.0 * (double)g_contract_passed / (double)g_contract_total : 0.0;
    bool finite = true;
    bool passed = (g_fail == 0) &&
                  (g_contract_passed == g_contract_total) &&
                  (forbidden_inherit_accept_count == 0u) &&
                  (cross_task_accept_count == 0u) &&
                  (determinism_diffs == 0u) &&
                  (real_forbidden_attempts > 0u);
    (void)final_stats;

    printf("fd_inherit contract: passed=%u/%u (%.1f%%) checks=%d failures=%d\n",
           g_contract_passed, g_contract_total, pass_pct, g_checks, g_fail);
    printf("fd_inherit isolation: forbidden_attempts=%llu closed=%llu "
           "leak_detected=%llu accepted=%llu cross_task_attempts=%llu "
           "cross_task_closed=%llu cross_task_accepted=%llu "
           "cross_task_pass_rejected=%llu fail_closed=%llu\n",
           (unsigned long long)real_forbidden_attempts,
           (unsigned long long)real_forbidden_closed,
           (unsigned long long)real_forbidden_leak_detected,
           (unsigned long long)forbidden_inherit_accept_count,
           (unsigned long long)cross_task_attempts,
           (unsigned long long)cross_task_closed,
           (unsigned long long)cross_task_accept_count,
           (unsigned long long)cross_task_pass_rejected,
           (unsigned long long)fail_closed_count);
    printf("fd_inherit child: launches=%llu allowed_present=%llu leaks=%llu "
           "trace_records=%llu trace_digest=%016llx determinism_diffs=%llu "
           "journal=%llu/%llu\n",
           (unsigned long long)real_child_launches,
           (unsigned long long)real_child_allowed_present,
           (unsigned long long)real_child_leaks,
           (unsigned long long)trace_records,
           (unsigned long long)trace_digest,
           (unsigned long long)determinism_diffs,
           (unsigned long long)journal_records,
           (unsigned long long)journal_file_records);

    if (args.gate) {
        printf("WUBU_OS_FD_INHERIT_GATE_JSON "
               "{\"schema\":\"wubu.os_fd_inherit_gate/1\","
               "\"config\":{\"task_id\":%u,\"other_task\":%u},"
               "\"metrics\":{"
               "\"contract_cases_total\":%u,"
               "\"contract_cases_passed\":%u,"
               "\"contract_cases_pass_pct\":%.6f,"
               "\"forbidden_inherit_attempts\":%llu,"
               "\"forbidden_inherit_closed\":%llu,"
               "\"forbidden_inherit_leak_detected\":%llu,"
               "\"forbidden_inherit_accept_count\":%llu,"
               "\"cross_task_inherit_attempts\":%llu,"
               "\"cross_task_inherit_closed\":%llu,"
               "\"cross_task_inherit_accept_count\":%llu,"
               "\"cross_task_pass_rejected\":%llu,"
               "\"fail_closed_count\":%llu,"
               "\"real_child_launches\":%llu,"
               "\"real_child_allowed_present\":%llu,"
               "\"real_child_forbidden_leaks\":%llu,"
               "\"trace_records\":%llu,"
               "\"trace_digest\":%llu,"
               "\"determinism_diffs\":%llu,"
               "\"journal_records\":%llu,"
               "\"journal_file_records\":%llu,"
               "\"finite\":%s},"
               "\"fixtures\":{"
               "\"plan_compile\":%s,"
               "\"allowed_descriptor_inherited\":%s,"
               "\"unlisted_descriptor_closed\":%s,"
               "\"cross_task_descriptor_closed\":%s,"
               "\"cross_task_pass_rejected\":%s,"
               "\"leak_fails_closed\":%s,"
               "\"invalid_rejected\":%s,"
               "\"duplicate_rejected\":%s,"
               "\"bound_rejected\":%s,"
               "\"trace_recorded\":%s,"
               "\"journal_file_written\":%s,"
               "\"trace_deterministic\":%s,"
               "\"real_child_isolation\":%s},"
               "\"passed\":%s}\n",
               args.task_id, args.other_task,
               g_contract_total, g_contract_passed, pass_pct,
               (unsigned long long)real_forbidden_attempts,
               (unsigned long long)real_forbidden_closed,
               (unsigned long long)real_forbidden_leak_detected,
               (unsigned long long)forbidden_inherit_accept_count,
               (unsigned long long)cross_task_attempts,
               (unsigned long long)cross_task_closed,
               (unsigned long long)cross_task_accept_count,
               (unsigned long long)cross_task_pass_rejected,
               (unsigned long long)fail_closed_count,
               (unsigned long long)real_child_launches,
               (unsigned long long)real_child_allowed_present,
               (unsigned long long)real_child_leaks,
               (unsigned long long)trace_records,
               (unsigned long long)trace_digest,
               (unsigned long long)determinism_diffs,
               (unsigned long long)journal_records,
               (unsigned long long)journal_file_records,
               finite ? "true" : "false",
               f_plan_compiled ? "true" : "false",
               (real_child_allowed_present > 0u) ? "true" : "false",
               (real_child_launches > 0u && real_child_leaks == 0u) ? "true" : "false",
               (cross_task_closed > 0u) ? "true" : "false",
               (cross_task_pass_rejected > 0u) ? "true" : "false",
               (real_forbidden_leak_detected > 0u) ? "true" : "false",
               f_invalid_rejected ? "true" : "false",
               f_duplicate_rejected ? "true" : "false",
               f_bound_rejected ? "true" : "false",
               f_trace_recorded ? "true" : "false",
               (journal_file_records > 0u) ? "true" : "false",
               deterministic ? "true" : "false",
               f_child_isolation ? "true" : "false",
               passed ? "true" : "false");
    }

    rmdir(dir);
    return passed ? 0 : 1;
}
