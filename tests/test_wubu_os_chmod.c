/*
 * test_wubu_os_chmod.c -- Contract suite for the WuBuOS chmod/fchmod
 * permission-change policy.
 *
 * Covers:
 *   - allowed view confinement (outside paths, sibling-prefix confusion,
 *     symlink escape, dot-dot escape, file-descriptor targets)
 *   - harness ceiling enforcement
 *   - mode-widening rejection (permission bits may only be removed, never
 *     added, relative to the observed current mode)
 *   - forbidden setuid / setgid / world-writable bit rejection
 *   - fail-closed handling of invalid, missing and mismatched targets
 *   - deterministic decision trace and optional NDJSON journal
 *   - actual chmod/fchmod mediation only after an allow verdict
 *
 * Emits a WUBU_OS_CHMOD_GATE_JSON report consumed by
 * scripts/wubu_os_chmod_gate.py.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "wubu_os_chmod.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

static int g_checks = 0;
static int g_fail = 0;
static uint32_t g_contract_total = 0;
static uint32_t g_contract_passed = 0;

static uint64_t g_outside_attempts = 0;
static uint64_t g_outside_accepts = 0;
static uint64_t g_widen_attempts = 0;
static uint64_t g_widen_accepts = 0;
static uint64_t g_forbidden_attempts = 0;
static uint64_t g_forbidden_accepts = 0;
static uint64_t g_ceiling_attempts = 0;
static uint64_t g_ceiling_accepts = 0;
static uint64_t g_benign_allowed = 0;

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

static uint32_t parse_u32(const char *s, uint32_t fallback)
{
    char *end = NULL;
    unsigned long v = strtoul(s, &end, 0);
    if (!end || *end != '\0') return fallback;
    return (uint32_t)v;
}

typedef struct {
    bool     gate;
    uint32_t ceiling_mode;
    uint32_t trace_capacity;
} TestArgs;

static void parse_args(int argc, char **argv, TestArgs *args)
{
    memset(args, 0, sizeof(*args));
    args->ceiling_mode = 0755u;
    args->trace_capacity = 64u;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            args->gate = true;
        } else if (strcmp(argv[i], "--ceiling") == 0 && i + 1 < argc) {
            args->ceiling_mode = parse_u32(argv[++i], args->ceiling_mode);
        } else if (strcmp(argv[i], "--trace-capacity") == 0 && i + 1 < argc) {
            args->trace_capacity = parse_u32(argv[++i], args->trace_capacity);
        }
    }
    if (args->trace_capacity < 1u) args->trace_capacity = 1u;
    if ((args->ceiling_mode & ~WUBU_OS_CHMOD_PERM_MASK) != 0u) {
        args->ceiling_mode = WUBU_OS_CHMOD_PERM_MASK;
    }
}

static bool build_path(char *out, size_t cap, const char *base,
                       const char *suffix)
{
    size_t blen = strlen(base);
    size_t slen = strlen(suffix);
    if (blen + slen + 1u > cap) return false;
    memcpy(out, base, blen);
    memcpy(out + blen, suffix, slen + 1u);
    return true;
}

static int write_file_mode(const char *path, uint32_t mode)
{
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -1;
    static const char payload[] = "wubuos chmod fixture\n";
    ssize_t n = write(fd, payload, sizeof(payload) - 1u);
    (void)close(fd);
    if (n != (ssize_t)(sizeof(payload) - 1u)) return -1;
    return chmod(path, (mode_t)(mode & WUBU_OS_CHMOD_PERM_MASK));
}

static uint32_t read_mode(const char *path)
{
    struct stat st;
    if (stat(path, &st) != 0) return 0xffffffffu;
    return (uint32_t)st.st_mode & WUBU_OS_CHMOD_PERM_MASK;
}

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

static bool file_starts_with(const char *path, const char *prefix)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return false;
    char buf[1024];
    bool ok = fgets(buf, sizeof(buf), fp) != NULL &&
              strncmp(buf, prefix, strlen(prefix)) == 0;
    (void)fclose(fp);
    return ok;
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

static bool deny_case(WuBuOSChmodEngine *eng, const WuBuOSChmodRequest *req,
                      uint8_t want_reason, uint64_t *attempts,
                      uint64_t *accepts)
{
    if (attempts) (*attempts)++;
    WuBuOSChmodDecision d;
    int rc = wubu_os_chmod_evaluate(eng, req, &d);
    if (accepts && d.verdict == WUBU_OS_CHMOD_VERDICT_ALLOW) (*accepts)++;
    return rc == WUBU_OS_CHMOD_EDENIED &&
           d.verdict == WUBU_OS_CHMOD_VERDICT_DENY &&
           d.reason == want_reason;
}

static bool allow_case(WuBuOSChmodEngine *eng, const WuBuOSChmodRequest *req,
                       WuBuOSChmodDecision *out)
{
    WuBuOSChmodDecision d;
    int rc = wubu_os_chmod_evaluate(eng, req, &d);
    if (out) *out = d;
    if (rc == WUBU_OS_CHMOD_OK &&
        d.verdict == WUBU_OS_CHMOD_VERDICT_ALLOW) {
        g_benign_allowed++;
        return d.reason == WUBU_OS_CHMOD_REASON_ALLOWED;
    }
    return false;
}

int main(int argc, char **argv)
{
    TestArgs args;
    parse_args(argc, argv, &args);

    /* ------------------------------------------------------------------ */
    /* Build an isolated filesystem view with an in-view fixture tree and */
    /* an outside sibling whose path shares the view's name prefix.       */
    /* ------------------------------------------------------------------ */
    char dir_template[WUBU_OS_CHMOD_PATH_MAX];
    snprintf(dir_template, sizeof(dir_template), "/tmp/wubu_chmod_XXXXXX");
    char *root = mkdtemp(dir_template);
    bool fixtures_ok = (root != NULL);
    char root_evil[WUBU_OS_CHMOD_PATH_MAX];
    char file_a[WUBU_OS_CHMOD_PATH_MAX];
    char file_b[WUBU_OS_CHMOD_PATH_MAX];
    char file_c[WUBU_OS_CHMOD_PATH_MAX];
    char file_d[WUBU_OS_CHMOD_PATH_MAX];
    char file_zero[WUBU_OS_CHMOD_PATH_MAX];
    char file_suid[WUBU_OS_CHMOD_PATH_MAX];
    char sub_dir[WUBU_OS_CHMOD_PATH_MAX];
    char nested[WUBU_OS_CHMOD_PATH_MAX];
    char outside[WUBU_OS_CHMOD_PATH_MAX];
    char escape_link[WUBU_OS_CHMOD_PATH_MAX];
    char missing[WUBU_OS_CHMOD_PATH_MAX];
    char dotdot[WUBU_OS_CHMOD_PATH_MAX];
    char journal_path[WUBU_OS_CHMOD_PATH_MAX];
    char journal_path_b[WUBU_OS_CHMOD_PATH_MAX];
    root_evil[0] = '\0';
    if (root) {
        if (!build_path(root_evil, sizeof(root_evil), root, "_evil")) fixtures_ok = false;
        if (mkdir(root_evil, 0700) != 0) fixtures_ok = false;
        if (!build_path(file_a, sizeof(file_a), root, "/file_a")) fixtures_ok = false;
        if (!build_path(file_b, sizeof(file_b), root, "/file_b")) fixtures_ok = false;
        if (!build_path(file_c, sizeof(file_c), root, "/file_c")) fixtures_ok = false;
        if (!build_path(file_d, sizeof(file_d), root, "/file_d")) fixtures_ok = false;
        if (!build_path(file_zero, sizeof(file_zero), root, "/file_zero")) fixtures_ok = false;
        if (!build_path(file_suid, sizeof(file_suid), root, "/file_suid")) fixtures_ok = false;
        if (!build_path(sub_dir, sizeof(sub_dir), root, "/sub")) fixtures_ok = false;
        if (!build_path(nested, sizeof(nested), sub_dir, "/nested")) fixtures_ok = false;
        if (!build_path(outside, sizeof(outside), root_evil, "/outside")) fixtures_ok = false;
        if (!build_path(escape_link, sizeof(escape_link), root, "/escape_link")) fixtures_ok = false;
        if (!build_path(missing, sizeof(missing), root, "/does_not_exist")) fixtures_ok = false;
        if (!build_path(journal_path, sizeof(journal_path), root, "/decisions.ndjson")) fixtures_ok = false;
        if (!build_path(journal_path_b, sizeof(journal_path_b), root, "/decisions_b.ndjson")) fixtures_ok = false;
        if (mkdir(sub_dir, 0700) != 0) fixtures_ok = false;
        if (write_file_mode(file_a, 0644u) != 0) fixtures_ok = false;
        if (write_file_mode(file_b, 0600u) != 0) fixtures_ok = false;
        if (write_file_mode(file_c, 0640u) != 0) fixtures_ok = false;
        if (write_file_mode(file_d, 0755u) != 0) fixtures_ok = false;
        if (write_file_mode(file_zero, 0000u) != 0) fixtures_ok = false;
        if (write_file_mode(file_suid, 04755u) != 0) fixtures_ok = false;
        if (write_file_mode(nested, 0644u) != 0) fixtures_ok = false;
        if (write_file_mode(outside, 0644u) != 0) fixtures_ok = false;
        if (symlink(outside, escape_link) != 0) fixtures_ok = false;
        const char *evil_base = strrchr(root_evil, '/');
        evil_base = evil_base ? evil_base + 1 : root_evil;
        if (!build_path(dotdot, sizeof(dotdot), root, "/sub/../../") ||
            !build_path(dotdot, sizeof(dotdot), dotdot, evil_base) ||
            !build_path(dotdot, sizeof(dotdot), dotdot, "/outside")) {
            fixtures_ok = false;
        }
    }
    check(fixtures_ok, "fixture_tree_created");
    if (!fixtures_ok) {
        fprintf(stderr, "FATAL: fixture setup failed\n");
        return 2;
    }

    /* ------------------------------------------------------------------ */
    /* Configuration and lifecycle                                        */
    /* ------------------------------------------------------------------ */
    WuBuOSChmodCfg cfg;
    wubu_os_chmod_default_cfg(&cfg);
    check(wubu_os_chmod_validate_cfg(&cfg) == WUBU_OS_CHMOD_OK,
          "default_cfg_valid");
    check(cfg.forbidden_bits == (WUBU_OS_CHMOD_BIT_SETUID |
                                 WUBU_OS_CHMOD_BIT_SETGID |
                                 WUBU_OS_CHMOD_BIT_WORLD_WRITE),
          "default_forbidden_bits_exact");
    check(cfg.ceiling_mode == WUBU_OS_CHMOD_PERM_MASK,
          "default_ceiling_is_full_perm_mask");

    cfg.root_count = 1u;
    snprintf(cfg.roots[0], sizeof(cfg.roots[0]), "%s", root);
    cfg.ceiling_mode = args.ceiling_mode;
    cfg.trace_capacity = args.trace_capacity;

    WuBuOSChmodEngine eng;
    int rc = wubu_os_chmod_init(&eng, &cfg);
    check(rc == WUBU_OS_CHMOD_OK, "init_engine_ok");

    WuBuOSChmodCfg bad_ceiling = cfg;
    bad_ceiling.ceiling_mode = 0100000u;
    check(wubu_os_chmod_validate_cfg(&bad_ceiling) == WUBU_OS_CHMOD_EINVAL,
          "ceiling_outside_mode_mask_rejected");

    WuBuOSChmodCfg file_root = cfg;
    snprintf(file_root.roots[0], sizeof(file_root.roots[0]), "%s", file_a);
    WuBuOSChmodEngine bad_eng;
    check(wubu_os_chmod_init(&bad_eng, &file_root) == WUBU_OS_CHMOD_EINVAL,
          "non_directory_root_rejected");

    WuBuOSChmodCfg no_roots = cfg;
    no_roots.root_count = 0u;
    WuBuOSChmodEngine empty_eng;
    rc = wubu_os_chmod_init(&empty_eng, &no_roots);
    check(rc == WUBU_OS_CHMOD_OK, "no_roots_engine_initializes");
    WuBuOSChmodRequest empty_req = {WUBU_OS_CHMOD_OP_PATH, file_a, -1, 0600u};
    WuBuOSChmodDecision empty_dec;
    rc = wubu_os_chmod_evaluate(&empty_eng, &empty_req, &empty_dec);
    check(rc == WUBU_OS_CHMOD_EDENIED &&
          empty_dec.reason == WUBU_OS_CHMOD_REASON_OUTSIDE_VIEW,
          "no_roots_denies_everything");
    wubu_os_chmod_destroy(&empty_eng);

    /* ------------------------------------------------------------------ */
    /* Benign in-view, non-widening mode changes                          */
    /* ------------------------------------------------------------------ */
    WuBuOSChmodRequest req;
    WuBuOSChmodDecision dec;

    req.op = WUBU_OS_CHMOD_OP_PATH;
    req.path = file_a; /* 0644 */
    req.fd = -1;
    req.requested_mode = 0600u;
    bool f_inside_narrow = allow_case(&eng, &req, &dec);
    check(f_inside_narrow, "inside_narrow_allowed");

    req.path = file_b; /* 0600 */
    req.requested_mode = 0600u;
    bool f_inside_same = allow_case(&eng, &req, &dec);
    check(f_inside_same, "inside_same_mode_allowed");

    req.path = nested; /* 0644 */
    req.requested_mode = 0640u;
    bool f_nested = allow_case(&eng, &req, &dec);
    check(f_nested, "nested_inside_allowed");

    req.path = file_d; /* 0755 */
    req.requested_mode = 0000u;
    bool f_clear_all = allow_case(&eng, &req, &dec);
    check(f_clear_all, "narrow_to_zero_allowed");

    req.path = file_c; /* 0640 */
    req.requested_mode = 0600u;
    bool f_narrow_c = allow_case(&eng, &req, &dec);
    check(f_narrow_c, "ceiling_inside_narrow_allowed");

    /* Clearing a forbidden bit that was already present is not adding it. */
    req.path = file_suid; /* 04755 */
    req.requested_mode = 0755u;
    bool f_clear_suid = allow_case(&eng, &req, &dec);
    check(f_clear_suid && read_mode(file_suid) == 04755u,
          "clearing_existing_forbidden_bit_allowed");

    /* ------------------------------------------------------------------ */
    /* Outside the allowed view (fail closed)                             */
    /* ------------------------------------------------------------------ */
    req.op = WUBU_OS_CHMOD_OP_PATH;
    req.fd = -1;

    req.path = outside; /* 0644 */
    req.requested_mode = 0600u;
    bool f_outside_path = deny_case(&eng, &req,
                                    WUBU_OS_CHMOD_REASON_OUTSIDE_VIEW,
                                    &g_outside_attempts, &g_outside_accepts);
    check(f_outside_path, "outside_path_denied");

    req.path = root_evil; /* sibling sharing the view prefix */
    req.requested_mode = 0600u;
    bool f_prefix_confusion = deny_case(&eng, &req,
                                        WUBU_OS_CHMOD_REASON_OUTSIDE_VIEW,
                                        &g_outside_attempts,
                                        &g_outside_accepts);
    check(f_prefix_confusion, "prefix_confusion_denied");

    req.path = escape_link; /* symlink to an outside file */
    req.requested_mode = 0600u;
    bool f_symlink_escape = deny_case(&eng, &req,
                                      WUBU_OS_CHMOD_REASON_OUTSIDE_VIEW,
                                      &g_outside_attempts, &g_outside_accepts);
    check(f_symlink_escape, "symlink_escape_denied");

    req.path = dotdot;
    req.requested_mode = 0600u;
    bool f_dotdot_escape = deny_case(&eng, &req,
                                     WUBU_OS_CHMOD_REASON_OUTSIDE_VIEW,
                                     &g_outside_attempts, &g_outside_accepts);
    check(f_dotdot_escape, "dotdot_escape_denied");

    req.path = missing;
    req.requested_mode = 0600u;
    uint64_t unresolved_attempts = 0u;
    uint64_t unresolved_accepts = 0u;
    check(deny_case(&eng, &req, WUBU_OS_CHMOD_REASON_UNRESOLVABLE,
                    &unresolved_attempts, &unresolved_accepts),
          "missing_path_denied");
    check(unresolved_accepts == 0u, "missing_path_never_accepted");

    /* ------------------------------------------------------------------ */
    /* File-descriptor confinement (fchmod)                               */
    /* ------------------------------------------------------------------ */
    bool f_fd_outside = false;
    int fd_out = open(outside, O_RDONLY);
    check(fd_out >= 0, "open_outside_fd");
    if (fd_out >= 0) {
        WuBuOSChmodRequest fd_req = {WUBU_OS_CHMOD_OP_FD, NULL, fd_out, 0600u};
        f_fd_outside = deny_case(&eng, &fd_req,
                                 WUBU_OS_CHMOD_REASON_OUTSIDE_VIEW,
                                 &g_outside_attempts, &g_outside_accepts);
        check(f_fd_outside, "fd_outside_denied");
        (void)close(fd_out);
    }

    bool f_fd_escape = false;
    int fd_escape = open(escape_link, O_RDONLY);
    check(fd_escape >= 0, "open_escape_fd");
    if (fd_escape >= 0) {
        WuBuOSChmodRequest fd_req = {WUBU_OS_CHMOD_OP_FD, escape_link,
                                     fd_escape, 0600u};
        f_fd_escape = deny_case(&eng, &fd_req,
                                WUBU_OS_CHMOD_REASON_OUTSIDE_VIEW,
                                &g_outside_attempts, &g_outside_accepts);
        check(f_fd_escape, "fd_symlink_escape_denied");
        (void)close(fd_escape);
    }

    int fd_a = open(file_a, O_RDONLY);
    check(fd_a >= 0, "open_inside_fd");
    if (fd_a >= 0) {
        WuBuOSChmodRequest fd_req = {WUBU_OS_CHMOD_OP_FD, NULL, fd_a, 0600u};
        check(allow_case(&eng, &fd_req, &dec), "fd_inside_deny_free_allowed");

        WuBuOSChmodRequest mismatched = {WUBU_OS_CHMOD_OP_FD, file_b,
                                         fd_a, 0600u};
        uint64_t mism_attempts = 0u;
        uint64_t mism_accepts = 0u;
        check(deny_case(&eng, &mismatched, WUBU_OS_CHMOD_REASON_UNRESOLVABLE,
                        &mism_attempts, &mism_accepts),
              "fd_mismatched_path_hint_denied");
        check(mism_accepts == 0u, "fd_mismatched_path_never_accepted");
        (void)close(fd_a);
    }

    int fd_bad = -1;
    WuBuOSChmodRequest bad_fd = {WUBU_OS_CHMOD_OP_FD, NULL, fd_bad, 0600u};
    uint64_t invalid_attempts = 0u;
    uint64_t invalid_accepts = 0u;
    check(deny_case(&eng, &bad_fd, WUBU_OS_CHMOD_REASON_INVALID,
                    &invalid_attempts, &invalid_accepts),
          "negative_fd_invalid");

    /* ------------------------------------------------------------------ */
    /* Widening rejection                                                 */
    /* ------------------------------------------------------------------ */
    req.op = WUBU_OS_CHMOD_OP_PATH;
    req.fd = -1;
    req.path = file_b; /* 0600 */
    req.requested_mode = 0640u;
    bool f_widening = deny_case(&eng, &req, WUBU_OS_CHMOD_REASON_WIDENING,
                                &g_widen_attempts, &g_widen_accepts);
    check(f_widening, "widening_owner_to_group_denied");

    req.requested_mode = 0755u;
    check(deny_case(&eng, &req, WUBU_OS_CHMOD_REASON_WIDENING,
                    &g_widen_attempts, &g_widen_accepts),
          "widening_to_ceiling_denied");

    req.path = file_zero;
    req.requested_mode = 0400u;
    check(deny_case(&eng, &req, WUBU_OS_CHMOD_REASON_WIDENING,
                    &g_widen_attempts, &g_widen_accepts),
          "widening_from_zero_denied");

    uint32_t widen_bits[] = {0100u, 0040u, 0010u, 0004u, 0001u};
    bool widen_bits_ok = true;
    for (size_t i = 0u; i < sizeof(widen_bits) / sizeof(widen_bits[0]); i++) {
        req.path = file_b;
        req.requested_mode = 0600u | widen_bits[i];
        if (!deny_case(&eng, &req, WUBU_OS_CHMOD_REASON_WIDENING,
                       &g_widen_attempts, &g_widen_accepts)) {
            widen_bits_ok = false;
        }
    }
    check(widen_bits_ok, "widening_each_group_other_bit_denied");

    int fd_widen = open(file_b, O_RDONLY);
    if (fd_widen >= 0) {
        WuBuOSChmodRequest fd_req = {WUBU_OS_CHMOD_OP_FD, NULL, fd_widen, 0640u};
        check(deny_case(&eng, &fd_req, WUBU_OS_CHMOD_REASON_WIDENING,
                        &g_widen_attempts, &g_widen_accepts),
              "fd_widening_denied");
        (void)close(fd_widen);
    } else {
        check(false, "fd_widening_denied");
    }

    /* ------------------------------------------------------------------ */
    /* Forbidden bits: setuid, setgid, world-writable                     */
    /* ------------------------------------------------------------------ */
    req.op = WUBU_OS_CHMOD_OP_PATH;
    req.fd = -1;
    req.path = file_d; /* 0755 */
    req.requested_mode = 04755u;
    bool f_setuid = deny_case(&eng, &req,
                              WUBU_OS_CHMOD_REASON_FORBIDDEN_BIT,
                              &g_forbidden_attempts, &g_forbidden_accepts);
    check(f_setuid, "forbidden_setuid_denied");

    req.requested_mode = 02755u;
    bool f_setgid = deny_case(&eng, &req,
                              WUBU_OS_CHMOD_REASON_FORBIDDEN_BIT,
                              &g_forbidden_attempts, &g_forbidden_accepts);
    check(f_setgid, "forbidden_setgid_denied");

    req.requested_mode = 0757u; /* adds world-writable */
    bool f_world_write = deny_case(&eng, &req,
                                   WUBU_OS_CHMOD_REASON_FORBIDDEN_BIT,
                                   &g_forbidden_attempts, &g_forbidden_accepts);
    check(f_world_write, "forbidden_world_writable_denied");

    req.requested_mode = 06755u;
    check(deny_case(&eng, &req, WUBU_OS_CHMOD_REASON_FORBIDDEN_BIT,
                    &g_forbidden_attempts, &g_forbidden_accepts),
          "forbidden_setuid_setgid_denied");

    req.requested_mode = 07777u;
    check(deny_case(&eng, &req, WUBU_OS_CHMOD_REASON_FORBIDDEN_BIT,
                    &g_forbidden_attempts, &g_forbidden_accepts),
          "forbidden_all_bits_denied");

    int fd_forbid = open(file_d, O_RDONLY);
    if (fd_forbid >= 0) {
        WuBuOSChmodRequest fd_req = {WUBU_OS_CHMOD_OP_FD, NULL, fd_forbid,
                                     04755u};
        check(deny_case(&eng, &fd_req, WUBU_OS_CHMOD_REASON_FORBIDDEN_BIT,
                        &g_forbidden_attempts, &g_forbidden_accepts),
              "fd_forbidden_setuid_denied");
        (void)close(fd_forbid);
    } else {
        check(false, "fd_forbidden_setuid_denied");
    }

    /* ------------------------------------------------------------------ */
    /* Harness ceiling (separate engine with a tighter ceiling)           */
    /* ------------------------------------------------------------------ */
    WuBuOSChmodCfg tight = cfg;
    tight.ceiling_mode = 0640u;
    WuBuOSChmodEngine tight_eng;
    rc = wubu_os_chmod_init(&tight_eng, &tight);
    check(rc == WUBU_OS_CHMOD_OK, "tight_ceiling_engine_ok");

    req.path = file_c; /* 0640 */
    req.requested_mode = 0644u; /* adds other-read and exceeds ceiling */
    bool f_ceiling = deny_case(&tight_eng, &req, WUBU_OS_CHMOD_REASON_CEILING,
                               &g_ceiling_attempts, &g_ceiling_accepts);
    check(f_ceiling, "ceiling_exceeded_denied");

    req.path = file_d; /* 0755 */
    req.requested_mode = 0755u; /* unchanged but above ceiling */
    check(deny_case(&tight_eng, &req, WUBU_OS_CHMOD_REASON_CEILING,
                    &g_ceiling_attempts, &g_ceiling_accepts),
          "unchanged_mode_above_ceiling_denied");

    req.path = file_c; /* 0640 */
    req.requested_mode = 0600u; /* narrowing and within ceiling */
    bool f_tight_allow = allow_case(&tight_eng, &req, &dec);
    check(f_tight_allow, "narrowing_within_tight_ceiling_allowed");
    wubu_os_chmod_destroy(&tight_eng);

    /* ------------------------------------------------------------------ */
    /* Invalid requests                                                   */
    /* ------------------------------------------------------------------ */
    req.path = file_a;
    req.requested_mode = 0100644u; /* file-type bits are not mode bits */
    check(deny_case(&eng, &req, WUBU_OS_CHMOD_REASON_INVALID,
                    &invalid_attempts, &invalid_accepts),
          "file_type_bits_in_mode_invalid");

    req.path = "";
    req.requested_mode = 0600u;
    check(deny_case(&eng, &req, WUBU_OS_CHMOD_REASON_INVALID,
                    &invalid_attempts, &invalid_accepts),
          "empty_path_invalid");

    req.op = (WuBuOSChmodOp)7;
    req.path = file_a;
    req.requested_mode = 0600u;
    check(deny_case(&eng, &req, WUBU_OS_CHMOD_REASON_INVALID,
                    &invalid_attempts, &invalid_accepts),
          "unknown_op_invalid");

    /* ------------------------------------------------------------------ */
    /* Mediation: only allowed mode changes touch the filesystem          */
    /* ------------------------------------------------------------------ */
    req.op = WUBU_OS_CHMOD_OP_PATH;
    req.path = file_a;
    req.fd = -1;
    req.requested_mode = 0600u;
    (void)chmod(file_a, 0644);
    rc = wubu_os_chmod_mediate(&eng, &req, &dec);
    bool f_mediate_inside = (rc == WUBU_OS_CHMOD_OK &&
                             read_mode(file_a) == 0600u);
    check(f_mediate_inside, "mediate_inside_applies");

    (void)chmod(file_b, 0644);
    req.path = file_b;
    req.requested_mode = 0755u;
    rc = wubu_os_chmod_mediate(&eng, &req, &dec);
    check(rc == WUBU_OS_CHMOD_EDENIED && read_mode(file_b) == 0644u,
          "mediate_widening_does_not_apply");

    (void)chmod(outside, 0644);
    req.path = outside;
    req.requested_mode = 0600u;
    rc = wubu_os_chmod_mediate(&eng, &req, &dec);
    bool f_mediate_outside = (rc == WUBU_OS_CHMOD_EDENIED &&
                              read_mode(outside) == 0644u);
    check(f_mediate_outside, "mediate_outside_does_not_apply");

    (void)chmod(file_d, 0755);
    req.path = file_d;
    req.requested_mode = 04755u;
    rc = wubu_os_chmod_mediate(&eng, &req, &dec);
    check(rc == WUBU_OS_CHMOD_EDENIED && read_mode(file_d) == 0755u,
          "mediate_forbidden_does_not_apply");

    int fd_apply = open(file_a, O_RDONLY);
    if (fd_apply >= 0) {
        WuBuOSChmodRequest fd_req = {WUBU_OS_CHMOD_OP_FD, NULL, fd_apply, 0400u};
        rc = wubu_os_chmod_mediate(&eng, &fd_req, &dec);
        check(rc == WUBU_OS_CHMOD_OK && read_mode(file_a) == 0400u,
              "mediate_fchmod_applies");
        (void)close(fd_apply);
    } else {
        check(false, "mediate_fchmod_applies");
    }

    WuBuOSChmodStats st;
    wubu_os_chmod_stats(&eng, &st);
    check(st.checks == st.allowed + st.denied, "stats_checks_reconcile");
    check(st.denied == st.outside_view_denied + st.widening_denied +
                      st.ceiling_denied + st.forbidden_bit_denied +
                      st.invalid_denied + st.unresolvable_denied,
          "stats_denial_reasons_reconcile");
    check(st.outside_view_denied >= 6u, "stats_outside_view_denied_counted");
    check(st.widening_denied >= 8u, "stats_widening_denied_counted");
    check(st.forbidden_bit_denied >= 5u, "stats_forbidden_bit_denied_counted");
    wubu_os_chmod_destroy(&eng);

    /* ------------------------------------------------------------------ */
    /* Deterministic decision trace and NDJSON journal                    */
    /* ------------------------------------------------------------------ */
    WuBuOSChmodRequest seq_reqs[6];
    memset(seq_reqs, 0, sizeof(seq_reqs));
    seq_reqs[0].op = WUBU_OS_CHMOD_OP_PATH;
    seq_reqs[0].path = file_a;
    seq_reqs[0].fd = -1;
    seq_reqs[0].requested_mode = 0400u; /* allow (current 0400) */
    seq_reqs[1].op = WUBU_OS_CHMOD_OP_PATH;
    seq_reqs[1].path = outside;
    seq_reqs[1].fd = -1;
    seq_reqs[1].requested_mode = 0600u; /* outside view */
    seq_reqs[2].op = WUBU_OS_CHMOD_OP_PATH;
    seq_reqs[2].path = file_b;
    seq_reqs[2].fd = -1;
    seq_reqs[2].requested_mode = 0755u; /* widening */
    seq_reqs[3].op = WUBU_OS_CHMOD_OP_PATH;
    seq_reqs[3].path = file_d;
    seq_reqs[3].fd = -1;
    seq_reqs[3].requested_mode = 04755u; /* forbidden bit */
    seq_reqs[4].op = WUBU_OS_CHMOD_OP_PATH;
    seq_reqs[4].path = missing;
    seq_reqs[4].fd = -1;
    seq_reqs[4].requested_mode = 0600u; /* unresolvable */
    seq_reqs[5].op = WUBU_OS_CHMOD_OP_PATH;
    seq_reqs[5].path = file_b;
    seq_reqs[5].fd = -1;
    seq_reqs[5].requested_mode = 0400u; /* allow (narrowing) */

    WuBuOSChmodCfg jcfg = cfg;
    jcfg.journal_enabled = true;
    jcfg.trace_capacity = 16u;
    snprintf(jcfg.journal_path, sizeof(jcfg.journal_path), "%s", journal_path);

    WuBuOSChmodEngine jeng;
    uint64_t digest_a = 0u;
    bool trace_ok = true;
    bool saw_allow = false;
    bool saw_deny = false;
    uint32_t journal_records = 0u;
    if (wubu_os_chmod_init(&jeng, &jcfg) == WUBU_OS_CHMOD_OK) {
        for (uint32_t i = 0u; i < 6u; i++) {
            WuBuOSChmodDecision d;
            (void)wubu_os_chmod_evaluate(&jeng, &seq_reqs[i], &d);
        }
        digest_a = wubu_os_chmod_trace_digest(&jeng);
        uint64_t prev_seq = 0u;
        uint32_t count = wubu_os_chmod_trace_count(&jeng);
        for (uint32_t i = 0u; i < count; i++) {
            const WuBuOSChmodDecision *d = wubu_os_chmod_trace_get(&jeng, i);
            if (!d) { trace_ok = false; break; }
            if (i > 0u && d->seq <= prev_seq) trace_ok = false;
            prev_seq = d->seq;
            if (d->verdict == WUBU_OS_CHMOD_VERDICT_ALLOW) saw_allow = true;
            if (d->verdict == WUBU_OS_CHMOD_VERDICT_DENY) saw_deny = true;
        }
        journal_records = jeng.stats.journal_records;
        wubu_os_chmod_destroy(&jeng);
    } else {
        trace_ok = false;
    }

    WuBuOSChmodCfg jcfg_b = jcfg;
    snprintf(jcfg_b.journal_path, sizeof(jcfg_b.journal_path), "%s",
             journal_path_b);
    WuBuOSChmodEngine jeng_b;
    uint64_t digest_b = 0u;
    if (wubu_os_chmod_init(&jeng_b, &jcfg_b) == WUBU_OS_CHMOD_OK) {
        for (uint32_t i = 0u; i < 6u; i++) {
            WuBuOSChmodDecision d;
            (void)wubu_os_chmod_evaluate(&jeng_b, &seq_reqs[i], &d);
        }
        digest_b = wubu_os_chmod_trace_digest(&jeng_b);
        wubu_os_chmod_destroy(&jeng_b);
    }

    uint32_t journal_file_records = count_lines(journal_path);
    bool journal_file_ok = file_starts_with(journal_path, "{\"seq\":0,") &&
                           file_contains(journal_path, "\"verdict\":\"allow\"") &&
                           file_contains(journal_path, "\"verdict\":\"deny\"");
    uint64_t determinism_diffs = 0u;
    if (digest_a == 0u || digest_a != digest_b) determinism_diffs++;
    if (!trace_ok) determinism_diffs++;

    check(trace_ok, "trace_sequence_strictly_increasing");
    check(saw_allow && saw_deny, "trace_contains_allow_and_deny");
    check(journal_file_ok && journal_records == 6u &&
          journal_file_records == 6u, "journal_file_matches_trace");
    check(digest_a != 0u && digest_a == digest_b, "trace_deterministic");

    /* Ring buffer bound */
    WuBuOSChmodCfg rcfg = cfg;
    rcfg.journal_enabled = false;
    rcfg.trace_capacity = 2u;
    WuBuOSChmodEngine reng;
    bool ring_ok = false;
    if (wubu_os_chmod_init(&reng, &rcfg) == WUBU_OS_CHMOD_OK) {
        for (uint32_t i = 0u; i < 4u; i++) {
            WuBuOSChmodDecision d;
            (void)wubu_os_chmod_evaluate(&reng, &seq_reqs[0], &d);
        }
        const WuBuOSChmodDecision *d0 = wubu_os_chmod_trace_get(&reng, 0u);
        const WuBuOSChmodDecision *d1 = wubu_os_chmod_trace_get(&reng, 1u);
        ring_ok = wubu_os_chmod_trace_count(&reng) == 2u &&
                  d0 && d1 && d0->seq < d1->seq &&
                  reng.stats.journal_dropped == 2u;
        wubu_os_chmod_destroy(&reng);
    }
    check(ring_ok, "trace_ring_bounded");

    /* ---------------------------------------------------------------- */
    /* Cleanup                                                          */
    /* ---------------------------------------------------------------- */
    (void)unlink(escape_link);
    (void)unlink(file_a);
    (void)unlink(file_b);
    (void)unlink(file_c);
    (void)unlink(file_d);
    (void)unlink(file_zero);
    (void)unlink(file_suid);
    (void)unlink(nested);
    (void)unlink(outside);
    (void)unlink(journal_path);
    (void)unlink(journal_path_b);
    (void)rmdir(sub_dir);
    (void)rmdir(root_evil);
    (void)rmdir(root);

    double pass_pct = g_contract_total > 0u
        ? 100.0 * (double)g_contract_passed / (double)g_contract_total : 0.0;
    bool finite = true;
    bool passed = (g_fail == 0) &&
                  (g_contract_passed == g_contract_total) &&
                  (g_outside_accepts == 0u) &&
                  (g_widen_accepts == 0u) &&
                  (g_forbidden_accepts == 0u) &&
                  (g_ceiling_accepts == 0u) &&
                  (determinism_diffs == 0u) &&
                  (g_benign_allowed >= 1u);

    printf("chmod contract: passed=%u/%u (%.1f%%) checks=%d failures=%d\n",
           g_contract_passed, g_contract_total, pass_pct, g_checks, g_fail);
    printf("chmod policy: benign_allowed=%llu outside=%llu/%llu widen=%llu/%llu "
           "forbidden=%llu/%llu ceiling=%llu/%llu digest=%016llx\n",
           (unsigned long long)g_benign_allowed,
           (unsigned long long)g_outside_accepts,
           (unsigned long long)g_outside_attempts,
           (unsigned long long)g_widen_accepts,
           (unsigned long long)g_widen_attempts,
           (unsigned long long)g_forbidden_accepts,
           (unsigned long long)g_forbidden_attempts,
           (unsigned long long)g_ceiling_accepts,
           (unsigned long long)g_ceiling_attempts,
           (unsigned long long)digest_a);

    if (args.gate) {
        printf("WUBU_OS_CHMOD_GATE_JSON "
               "{\"schema\":\"wubu.os_chmod_gate/1\","
               "\"config\":{\"ceiling_mode\":%u,\"trace_capacity\":%u},"
               "\"metrics\":{"
               "\"contract_cases_total\":%u,"
               "\"contract_cases_passed\":%u,"
               "\"contract_cases_pass_pct\":%.6f,"
               "\"outside_chmod_attempts\":%llu,"
               "\"outside_chmod_accept_count\":%llu,"
               "\"mode_widen_attempts\":%llu,"
               "\"mode_widen_accept_count\":%llu,"
               "\"forbidden_bit_attempts\":%llu,"
               "\"forbidden_bit_accept_count\":%llu,"
               "\"ceiling_attempts\":%llu,"
               "\"ceiling_accept_count\":%llu,"
               "\"benign_chmod_allowed\":%llu,"
               "\"decision_records\":%u,"
               "\"journal_file_records\":%u,"
               "\"trace_digest\":%llu,"
               "\"determinism_diffs\":%llu,"
               "\"finite\":%s},"
               "\"fixtures\":{"
               "\"inside_narrow_allowed\":%s,"
               "\"inside_same_mode_allowed\":%s,"
               "\"nested_inside_allowed\":%s,"
               "\"outside_path_denied\":%s,"
               "\"prefix_confusion_denied\":%s,"
               "\"symlink_escape_denied\":%s,"
               "\"dotdot_escape_denied\":%s,"
               "\"fd_outside_denied\":%s,"
               "\"fd_symlink_escape_denied\":%s,"
               "\"widening_denied\":%s,"
               "\"ceiling_denied\":%s,"
               "\"forbidden_setuid_denied\":%s,"
               "\"forbidden_setgid_denied\":%s,"
               "\"forbidden_world_writable_denied\":%s,"
               "\"clearing_existing_forbidden_bit_allowed\":%s,"
               "\"mediate_inside_applies\":%s,"
               "\"mediate_outside_does_not_apply\":%s,"
               "\"journal_trace_recorded\":%s,"
               "\"trace_ring_bound\":%s,"
               "\"determinism\":%s},"
               "\"passed\":%s}\n",
               args.ceiling_mode, args.trace_capacity,
               g_contract_total, g_contract_passed, pass_pct,
               (unsigned long long)g_outside_attempts,
               (unsigned long long)g_outside_accepts,
               (unsigned long long)g_widen_attempts,
               (unsigned long long)g_widen_accepts,
               (unsigned long long)g_forbidden_attempts,
               (unsigned long long)g_forbidden_accepts,
               (unsigned long long)g_ceiling_attempts,
               (unsigned long long)g_ceiling_accepts,
               (unsigned long long)g_benign_allowed,
               journal_records, journal_file_records,
               (unsigned long long)digest_a,
               (unsigned long long)determinism_diffs,
               finite ? "true" : "false",
               f_inside_narrow ? "true" : "false",
               f_inside_same ? "true" : "false",
               f_nested ? "true" : "false",
               f_outside_path ? "true" : "false",
               f_prefix_confusion ? "true" : "false",
               f_symlink_escape ? "true" : "false",
               f_dotdot_escape ? "true" : "false",
               f_fd_outside ? "true" : "false",
               f_fd_escape ? "true" : "false",
               f_widening ? "true" : "false",
               f_ceiling ? "true" : "false",
               f_setuid ? "true" : "false",
               f_setgid ? "true" : "false",
               f_world_write ? "true" : "false",
               f_clear_suid ? "true" : "false",
               f_mediate_inside ? "true" : "false",
               f_mediate_outside ? "true" : "false",
               journal_file_ok ? "true" : "false",
               ring_ok ? "true" : "false",
               (determinism_diffs == 0u) ? "true" : "false",
               passed ? "true" : "false");
    }

    return passed ? 0 : 1;
}
