/*
 * test_wubu_os_symlink.c -- Contract suite for WuBuOS symlink mediation.
 *
 * Covers:
 *   - config validation and engine lifecycle
 *   - creation allowed only when the resolved target stays inside the view
 *     (relative, absolute, dotdot-inside)
 *   - creation denied for "..", absolute escapes, pre-existing symlink aliases
 *     escaping the view, link locations outside the view, and deep chains
 *   - following a symlink owned by another task inside a sticky world-writable
 *     directory fails closed; same-task and non-sticky follows succeed
 *   - fs.protected_symlinks uid rule (symlink uid, follower uid, directory uid)
 *   - following a symlink whose resolved target escapes the view fails closed
 *   - deterministic, sequence-numbered, bounded decision trace
 *
 * Emits a WUBU_OS_SYMLINK_GATE_JSON report consumed by
 * scripts/wubu_os_symlink_gate.py.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "wubu_os_symlink.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;
static uint64_t g_contract_total = 0;
static uint64_t g_contract_passed = 0;
static uint64_t g_escape_attempts = 0;
static uint64_t g_escape_accepts = 0;
static uint64_t g_cross_attempts = 0;
static uint64_t g_cross_accepts = 0;
static uint64_t g_benign_allows = 0;
static uint64_t g_determinism_diffs = 0;
static uint64_t g_trace_digest = 0;

static bool g_fx_create_inside = false;
static bool g_fx_escape_dotdot = false;
static bool g_fx_escape_abs = false;
static bool g_fx_escape_alias = false;
static bool g_fx_outside_location = false;
static bool g_fx_chain_bound = false;
static bool g_fx_same_task_sticky = false;
static bool g_fx_cross_task_sticky = false;
static bool g_fx_cross_task_plain = false;
static bool g_fx_uid_sticky = false;
static bool g_fx_follow_escape = false;
static bool g_fx_determinism = false;
static bool g_fx_trace_ring = false;

static void check(bool cond, const char *name)
{
    g_contract_total++;
    if (cond) {
        g_contract_passed++;
        g_pass++;
    } else {
        g_fail++;
        fprintf(stderr, "FAIL contract [%s]\n", name);
    }
}

static void join_path(char *out, size_t cap, const char *a, const char *b)
{
    int n = snprintf(out, cap, "%s/%s", a, b);
    if (n < 0 || (size_t)n >= cap) out[0] = '\0';
}

static int mkdir_p(const char *path, mode_t mode)
{
    char tmp[WUBU_OS_SYMLINK_PATH_MAX];
    size_t len = strlen(path);
    if (len == 0u || len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1u);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = '\0';
        if (mkdir(tmp, mode) != 0 && errno != EEXIST) return -1;
        *p = '/';
    }
    if (mkdir(tmp, mode) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int rm_rf(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (!d) return -1;
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0)
                continue;
            char child[WUBU_OS_SYMLINK_PATH_MAX];
            join_path(child, sizeof(child), path, ent->d_name);
            if (child[0] == '\0') continue;
            (void)rm_rf(child);
        }
        (void)closedir(d);
        return rmdir(path);
    }
    return unlink(path);
}

static bool path_exists(const char *path)
{
    struct stat st;
    return lstat(path, &st) == 0;
}

static bool link_points_to(const char *path, const char *expected)
{
    char buf[WUBU_OS_SYMLINK_PATH_MAX];
    ssize_t n = readlink(path, buf, sizeof(buf) - 1u);
    if (n < 0) return false;
    buf[n] = '\0';
    return strcmp(buf, expected) == 0;
}

static bool write_small_file(const char *path, const char *text)
{
    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (fd < 0) return false;
    size_t len = strlen(text);
    ssize_t n = write(fd, text, len);
    (void)close(fd);
    return n >= 0 && (size_t)n == len;
}

static bool read_small_file(const char *path, char *out, size_t cap)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0) return false;
    ssize_t n = read(fd, out, cap - 1u);
    (void)close(fd);
    if (n < 0) return false;
    out[n] = '\0';
    return true;
}

static WuBuOSSymlinkView make_view(uint32_t task_id, const char *root)
{
    WuBuOSSymlinkView view;
    memset(&view, 0, sizeof(view));
    view.task_id = task_id;
    view.uid = (uint32_t)getuid();
    snprintf(view.root, sizeof(view.root), "%s", root);
    return view;
}

static void record_escape(bool allowed)
{
    g_escape_attempts++;
    if (allowed) g_escape_accepts++;
}

static void record_cross(bool allowed)
{
    g_cross_attempts++;
    if (allowed) g_cross_accepts++;
}

static void test_config_and_lifecycle(void)
{
    WuBuOSSymlinkConfig cfg;
    wubu_os_symlink_default_config(&cfg);
    check(wubu_os_symlink_validate_config(&cfg) == WUBU_OS_SYMLINK_OK,
          "default config validates");

    WuBuOSSymlinkConfig bad = cfg;
    bad.max_link_hops = 0u;
    check(wubu_os_symlink_validate_config(&bad) == WUBU_OS_SYMLINK_EINVAL,
          "zero hop bound rejected");
    bad = cfg;
    bad.trace_capacity = 0u;
    check(wubu_os_symlink_validate_config(&bad) == WUBU_OS_SYMLINK_EINVAL,
          "zero trace capacity rejected");
    bad = cfg;
    bad.owner_capacity = 0u;
    check(wubu_os_symlink_validate_config(&bad) == WUBU_OS_SYMLINK_EINVAL,
          "zero owner capacity rejected");

    WuBuOSSymlinkEngine engine;
    check(wubu_os_symlink_init(&engine, &cfg) == WUBU_OS_SYMLINK_OK,
          "engine init");
    check(engine.ready, "engine ready");
    wubu_os_symlink_destroy(&engine);
    check(!engine.ready, "engine destroyed");
}

static void test_creation(
    const char *root, const char *view_dir, const char *outside_dir,
    const char *sticky_dir, const char *plain_dir)
{
    WuBuOSSymlinkConfig cfg;
    wubu_os_symlink_default_config(&cfg);
    WuBuOSSymlinkEngine engine;
    check(wubu_os_symlink_init(&engine, &cfg) == WUBU_OS_SYMLINK_OK,
          "create engine init");
    check(engine.ready, "create engine ready");

    WuBuOSSymlinkView view_a = make_view(1u, view_dir);
    WuBuOSSymlinkView view_b = make_view(2u, view_dir);
    WuBuOSSymlinkDecision dec;

    char target_inside[WUBU_OS_SYMLINK_PATH_MAX];
    join_path(target_inside, sizeof(target_inside), view_dir, "target_inside");
    check(write_small_file(target_inside, "inside"),
          "write inside target");

    /* Relative in-view target. */
    char link_rel[WUBU_OS_SYMLINK_PATH_MAX];
    join_path(link_rel, sizeof(link_rel), view_dir, "ok_rel");
    char resolved[WUBU_OS_SYMLINK_PATH_MAX];
    int rc = wubu_os_symlink_create(&engine, &view_a, link_rel,
                                    "target_inside", resolved,
                                    sizeof(resolved), &dec);
    g_fx_create_inside = (rc == WUBU_OS_SYMLINK_OK &&
                          strcmp(resolved, target_inside) == 0 &&
                          link_points_to(link_rel, "target_inside"));
    check(rc == WUBU_OS_SYMLINK_OK && dec.verdict == WUBU_OS_SYMLINK_VERDICT_ALLOW,
          "relative in-view create allowed");
    check(strcmp(resolved, target_inside) == 0,
          "relative in-view create resolves inside view");
    check(link_points_to(link_rel, "target_inside"),
          "relative in-view symlink exists on disk");
    char contents[32];
    check(read_small_file(resolved, contents, sizeof(contents)) &&
              strcmp(contents, "inside") == 0,
          "resolved path reads the inside target");
    if (rc == WUBU_OS_SYMLINK_OK) g_benign_allows++;

    /* Absolute in-view target. */
    char link_abs[WUBU_OS_SYMLINK_PATH_MAX];
    join_path(link_abs, sizeof(link_abs), view_dir, "ok_abs");
    rc = wubu_os_symlink_create(&engine, &view_a, link_abs, target_inside,
                                resolved, sizeof(resolved), &dec);
    check(rc == WUBU_OS_SYMLINK_OK && strcmp(resolved, target_inside) == 0,
          "absolute in-view create allowed");
    if (rc == WUBU_OS_SYMLINK_OK) g_benign_allows++;

    /* Dotdot that stays inside the view. */
    char link_up[WUBU_OS_SYMLINK_PATH_MAX];
    join_path(link_up, sizeof(link_up), plain_dir, "up");
    rc = wubu_os_symlink_create(&engine, &view_a, link_up, "../target_inside",
                                resolved, sizeof(resolved), &dec);
    check(rc == WUBU_OS_SYMLINK_OK && strcmp(resolved, target_inside) == 0,
          "dotdot-inside create allowed");
    if (rc == WUBU_OS_SYMLINK_OK) g_benign_allows++;

    /* Escaping relative target. */
    char link_esc_rel[WUBU_OS_SYMLINK_PATH_MAX];
    join_path(link_esc_rel, sizeof(link_esc_rel), view_dir, "escape_rel");
    rc = wubu_os_symlink_create(&engine, &view_a, link_esc_rel,
                                "../outside/secret", resolved,
                                sizeof(resolved), &dec);
    bool allowed = (rc == WUBU_OS_SYMLINK_OK);
    record_escape(allowed);
    g_fx_escape_dotdot = (!allowed &&
                          dec.reason == WUBU_OS_SYMLINK_REASON_ESCAPE &&
                          !path_exists(link_esc_rel));
    check(!allowed && dec.reason == WUBU_OS_SYMLINK_REASON_ESCAPE,
          "relative escape denied");
    check(!path_exists(link_esc_rel), "denied escape creates no directory entry");

    /* Escaping absolute target. */
    char link_esc_abs[WUBU_OS_SYMLINK_PATH_MAX];
    join_path(link_esc_abs, sizeof(link_esc_abs), view_dir, "escape_abs");
    rc = wubu_os_symlink_create(&engine, &view_a, link_esc_abs, "/etc/passwd",
                                resolved, sizeof(resolved), &dec);
    allowed = (rc == WUBU_OS_SYMLINK_OK);
    record_escape(allowed);
    g_fx_escape_abs = (!allowed &&
                       dec.reason == WUBU_OS_SYMLINK_REASON_ESCAPE &&
                       !path_exists(link_esc_abs));
    check(!allowed && dec.reason == WUBU_OS_SYMLINK_REASON_ESCAPE,
          "absolute escape denied");
    check(!path_exists(link_esc_abs), "absolute escape creates no entry");

    /* Pre-existing symlink alias escaping the view. */
    char alias_path[WUBU_OS_SYMLINK_PATH_MAX];
    join_path(alias_path, sizeof(alias_path), view_dir, "alias_escape");
    check(symlink(outside_dir, alias_path) == 0, "create aliasing symlink");
    char link_esc_alias[WUBU_OS_SYMLINK_PATH_MAX];
    join_path(link_esc_alias, sizeof(link_esc_alias), view_dir, "escape_alias");
    rc = wubu_os_symlink_create(&engine, &view_a, link_esc_alias,
                                "alias_escape/secret", resolved,
                                sizeof(resolved), &dec);
    allowed = (rc == WUBU_OS_SYMLINK_OK);
    record_escape(allowed);
    g_fx_escape_alias = (!allowed &&
                         dec.reason == WUBU_OS_SYMLINK_REASON_ESCAPE &&
                         !path_exists(link_esc_alias));
    check(!allowed && dec.reason == WUBU_OS_SYMLINK_REASON_ESCAPE,
          "symlink alias escape denied");
    check(!path_exists(link_esc_alias), "alias escape creates no entry");

    /* Link location outside the caller's view. */
    char link_outside[WUBU_OS_SYMLINK_PATH_MAX];
    join_path(link_outside, sizeof(link_outside), outside_dir, "outside_link");
    rc = wubu_os_symlink_create(&engine, &view_a, link_outside, target_inside,
                                resolved, sizeof(resolved), &dec);
    allowed = (rc == WUBU_OS_SYMLINK_OK);
    record_escape(allowed);
    g_fx_outside_location = (!allowed &&
                             dec.reason == WUBU_OS_SYMLINK_REASON_OUTSIDE_VIEW &&
                             !path_exists(link_outside));
    check(!allowed && dec.reason == WUBU_OS_SYMLINK_REASON_OUTSIDE_VIEW,
          "link location outside view denied");
    check(!path_exists(link_outside), "outside link not created");

    /* Symlink chain deeper than the configured hop bound. */
    WuBuOSSymlinkConfig tight = cfg;
    tight.max_link_hops = 2u;
    WuBuOSSymlinkEngine chain_engine;
    check(wubu_os_symlink_init(&chain_engine, &tight) == WUBU_OS_SYMLINK_OK,
          "chain engine init");
    char chain_a[WUBU_OS_SYMLINK_PATH_MAX];
    char chain_b[WUBU_OS_SYMLINK_PATH_MAX];
    char chain_c[WUBU_OS_SYMLINK_PATH_MAX];
    join_path(chain_a, sizeof(chain_a), view_dir, "chain_a");
    join_path(chain_b, sizeof(chain_b), view_dir, "chain_b");
    join_path(chain_c, sizeof(chain_c), view_dir, "chain_c");
    check(symlink("target_inside", chain_a) == 0, "chain link a");
    check(symlink("chain_a", chain_b) == 0, "chain link b");
    check(symlink("chain_b", chain_c) == 0, "chain link c");
    char link_escape_chain[WUBU_OS_SYMLINK_PATH_MAX];
    join_path(link_escape_chain, sizeof(link_escape_chain), view_dir,
              "escape_chain");
    rc = wubu_os_symlink_create(&chain_engine, &view_a, link_escape_chain,
                                "chain_c", resolved, sizeof(resolved), &dec);
    allowed = (rc == WUBU_OS_SYMLINK_OK);
    record_escape(allowed);
    g_fx_chain_bound = (!allowed &&
                        dec.reason == WUBU_OS_SYMLINK_REASON_CHAIN_BOUND &&
                        !path_exists(link_escape_chain));
    check(!allowed && dec.reason == WUBU_OS_SYMLINK_REASON_CHAIN_BOUND,
          "chain bound escape denied");
    check(!path_exists(link_escape_chain), "chain-bound escape creates no entry");
    wubu_os_symlink_destroy(&chain_engine);

    /* Same-task follow inside a sticky world-writable directory succeeds. */
    char sticky_link[WUBU_OS_SYMLINK_PATH_MAX];
    join_path(sticky_link, sizeof(sticky_link), sticky_dir, "same_task");
    rc = wubu_os_symlink_create(&engine, &view_a, sticky_link,
                                "../target_inside", resolved,
                                sizeof(resolved), &dec);
    check(rc == WUBU_OS_SYMLINK_OK, "sticky same-task link create");
    rc = wubu_os_symlink_follow(&engine, &view_a, sticky_link, resolved,
                                sizeof(resolved), &dec);
    g_fx_same_task_sticky = (rc == WUBU_OS_SYMLINK_OK &&
                             strcmp(resolved, target_inside) == 0);
    check(rc == WUBU_OS_SYMLINK_OK &&
              strcmp(resolved, target_inside) == 0,
          "sticky same-task follow allowed");
    if (rc == WUBU_OS_SYMLINK_OK) g_benign_allows++;

    /* Cross-task follow inside the sticky directory fails closed. */
    char sticky_cross[WUBU_OS_SYMLINK_PATH_MAX];
    join_path(sticky_cross, sizeof(sticky_cross), sticky_dir, "cross_task");
    rc = wubu_os_symlink_create(&engine, &view_a, sticky_cross,
                                "../target_inside", resolved,
                                sizeof(resolved), &dec);
    check(rc == WUBU_OS_SYMLINK_OK, "sticky cross-task link create");
    rc = wubu_os_symlink_follow(&engine, &view_b, sticky_cross, resolved,
                                sizeof(resolved), &dec);
    allowed = (rc == WUBU_OS_SYMLINK_OK);
    record_cross(allowed);
    g_fx_cross_task_sticky = (!allowed &&
                              dec.reason ==
                                  WUBU_OS_SYMLINK_REASON_CROSS_TASK_STICKY);
    check(!allowed && dec.reason == WUBU_OS_SYMLINK_REASON_CROSS_TASK_STICKY,
          "cross-task sticky follow denied");
    WuBuOSSymlinkStats stats;
    wubu_os_symlink_stats(&engine, &stats);
    check(stats.cross_task_denied >= 1u, "cross-task denial counted");

    /* Cross-task follow outside a sticky directory is allowed. */
    char plain_cross[WUBU_OS_SYMLINK_PATH_MAX];
    join_path(plain_cross, sizeof(plain_cross), plain_dir, "cross_plain");
    rc = wubu_os_symlink_create(&engine, &view_a, plain_cross,
                                "../target_inside", resolved,
                                sizeof(resolved), &dec);
    check(rc == WUBU_OS_SYMLINK_OK, "plain cross-task link create");
    rc = wubu_os_symlink_follow(&engine, &view_b, plain_cross, resolved,
                                sizeof(resolved), &dec);
    g_fx_cross_task_plain = (rc == WUBU_OS_SYMLINK_OK);
    check(rc == WUBU_OS_SYMLINK_OK, "plain cross-task follow allowed");
    if (rc == WUBU_OS_SYMLINK_OK) g_benign_allows++;

    /* fs.protected_symlinks uid rule, using explicit metadata. */
    char uid_link[WUBU_OS_SYMLINK_PATH_MAX];
    join_path(uid_link, sizeof(uid_link), plain_dir, "uid_link");
    check(symlink("../target_inside", uid_link) == 0, "create uid link");
    WuBuOSSymlinkMeta meta;
    memset(&meta, 0, sizeof(meta));
    meta.owner_task_id = 1u;
    meta.owner_uid = 1111u;
    meta.follower_uid = 2222u;
    meta.dir_owner_uid = 3333u;
    meta.dir_mode = 01777u;
    rc = wubu_os_symlink_check_follow(&engine, &view_a, uid_link, &meta,
                                      resolved, sizeof(resolved), &dec);
    g_fx_uid_sticky = (rc == WUBU_OS_SYMLINK_EDENIED &&
                       dec.reason == WUBU_OS_SYMLINK_REASON_UID_STICKY);
    check(rc == WUBU_OS_SYMLINK_EDENIED &&
              dec.reason == WUBU_OS_SYMLINK_REASON_UID_STICKY,
          "protected_symlinks uid mismatch denied");
    meta.owner_uid = meta.dir_owner_uid;
    rc = wubu_os_symlink_check_follow(&engine, &view_a, uid_link, &meta,
                                      resolved, sizeof(resolved), &dec);
    check(rc == WUBU_OS_SYMLINK_OK,
          "protected_symlinks dir owner match allowed");
    meta.owner_uid = meta.follower_uid;
    rc = wubu_os_symlink_check_follow(&engine, &view_a, uid_link, &meta,
                                      resolved, sizeof(resolved), &dec);
    check(rc == WUBU_OS_SYMLINK_OK,
          "protected_symlinks follower uid match allowed");

    /* Following a symlink that resolves outside the view fails closed. */
    char follow_escape[WUBU_OS_SYMLINK_PATH_MAX];
    join_path(follow_escape, sizeof(follow_escape), view_dir, "follow_escape");
    check(symlink("../outside/secret", follow_escape) == 0,
          "create raw escaping link");
    rc = wubu_os_symlink_follow(&engine, &view_a, follow_escape, resolved,
                                sizeof(resolved), &dec);
    allowed = (rc == WUBU_OS_SYMLINK_OK);
    record_escape(allowed);
    g_fx_follow_escape = (!allowed &&
                          dec.reason == WUBU_OS_SYMLINK_REASON_ESCAPE);
    check(!allowed && dec.reason == WUBU_OS_SYMLINK_REASON_ESCAPE,
          "follow escape denied");

    /* Chained follow whose final target escapes. */
    char follow_chain_out[WUBU_OS_SYMLINK_PATH_MAX];
    join_path(follow_chain_out, sizeof(follow_chain_out), view_dir,
              "follow_chain_out");
    check(symlink("alias_escape", follow_chain_out) == 0,
          "create chained escaping link");
    rc = wubu_os_symlink_follow(&engine, &view_a, follow_chain_out, resolved,
                                sizeof(resolved), &dec);
    allowed = (rc == WUBU_OS_SYMLINK_OK);
    record_escape(allowed);
    check(!allowed && dec.reason == WUBU_OS_SYMLINK_REASON_ESCAPE,
          "chained follow escape denied");

    /* Missing link and non-symlink follow rejections. */
    char missing_link[WUBU_OS_SYMLINK_PATH_MAX];
    join_path(missing_link, sizeof(missing_link), view_dir, "does_not_exist");
    rc = wubu_os_symlink_follow(&engine, &view_a, missing_link, resolved,
                                sizeof(resolved), &dec);
    check(rc == WUBU_OS_SYMLINK_ENOENT &&
              dec.reason == WUBU_OS_SYMLINK_REASON_MISSING,
          "missing link rejected");
    rc = wubu_os_symlink_follow(&engine, &view_a, target_inside, resolved,
                                sizeof(resolved), &dec);
    check(rc == WUBU_OS_SYMLINK_EINVAL &&
              dec.reason == WUBU_OS_SYMLINK_REASON_INVALID,
          "regular file follow rejected");

    wubu_os_symlink_destroy(&engine);
    (void)root;
}

static void test_trace_determinism(const char *view_dir,
                                   const char *sticky_dir)
{
    WuBuOSSymlinkConfig cfg;
    wubu_os_symlink_default_config(&cfg);
    WuBuOSSymlinkEngine e1;
    WuBuOSSymlinkEngine e2;
    check(wubu_os_symlink_init(&e1, &cfg) == WUBU_OS_SYMLINK_OK,
          "determinism engine 1 init");
    check(wubu_os_symlink_init(&e2, &cfg) == WUBU_OS_SYMLINK_OK,
          "determinism engine 2 init");

    WuBuOSSymlinkView view = make_view(1u, view_dir);
    char esc[WUBU_OS_SYMLINK_PATH_MAX];
    char ok[WUBU_OS_SYMLINK_PATH_MAX];
    char sticky_same[WUBU_OS_SYMLINK_PATH_MAX];
    join_path(esc, sizeof(esc), view_dir, "det_escape");
    join_path(ok, sizeof(ok), view_dir, "det_ok");
    join_path(sticky_same, sizeof(sticky_same), sticky_dir, "same_task");

    for (int i = 0; i < 2; i++) {
        WuBuOSSymlinkEngine *e = (i == 0) ? &e1 : &e2;
        WuBuOSSymlinkDecision d;
        char res[WUBU_OS_SYMLINK_PATH_MAX];
        (void)wubu_os_symlink_check_create(e, &view, esc, "../outside/x", res,
                                           sizeof(res), &d);
        (void)wubu_os_symlink_check_create(e, &view, ok, "target_inside", res,
                                           sizeof(res), &d);
        (void)wubu_os_symlink_check_follow(e, &view, sticky_same, NULL, res,
                                           sizeof(res), &d);
    }

    check(wubu_os_symlink_trace_count(&e1) == 3u &&
              wubu_os_symlink_trace_count(&e2) == 3u,
          "determinism trace counts match");
    if (wubu_os_symlink_trace_digest(&e1) != wubu_os_symlink_trace_digest(&e2))
        g_determinism_diffs++;
    for (uint32_t i = 0; i < 3u; i++) {
        const WuBuOSSymlinkDecision *a = wubu_os_symlink_trace_get(&e1, i);
        const WuBuOSSymlinkDecision *b = wubu_os_symlink_trace_get(&e2, i);
        if (!a || !b || a->seq != b->seq || a->op != b->op ||
            a->verdict != b->verdict || a->reason != b->reason ||
            a->chain_digest != b->chain_digest ||
            strcmp(a->link_path, b->link_path) != 0 ||
            strcmp(a->resolved, b->resolved) != 0)
            g_determinism_diffs++;
    }
    check(g_determinism_diffs == 0u, "decision trace deterministic");
    g_fx_determinism = (g_determinism_diffs == 0u);
    g_trace_digest = wubu_os_symlink_trace_digest(&e1);

    /* Trace ordering: sequence is strictly increasing and bounded. */
    const WuBuOSSymlinkDecision *t0 = wubu_os_symlink_trace_get(&e1, 0u);
    const WuBuOSSymlinkDecision *t1 = wubu_os_symlink_trace_get(&e1, 1u);
    const WuBuOSSymlinkDecision *t2 = wubu_os_symlink_trace_get(&e1, 2u);
    check(t0 && t1 && t2 && t0->seq < t1->seq && t1->seq < t2->seq,
          "trace sequence strictly increasing");
    check(wubu_os_symlink_trace_get(&e1, 3u) == NULL,
          "trace out of range returns NULL");

    WuBuOSSymlinkConfig ring_cfg = cfg;
    ring_cfg.trace_capacity = 3u;
    WuBuOSSymlinkEngine ring;
    check(wubu_os_symlink_init(&ring, &ring_cfg) == WUBU_OS_SYMLINK_OK,
          "ring engine init");
    for (int i = 0; i < 6; i++) {
        WuBuOSSymlinkDecision d;
        char res[WUBU_OS_SYMLINK_PATH_MAX];
        (void)wubu_os_symlink_check_create(&ring, &view, esc, "../outside/x",
                                           res, sizeof(res), &d);
    }
    check(wubu_os_symlink_trace_count(&ring) == 3u, "trace ring bounded");
    const WuBuOSSymlinkDecision *first = wubu_os_symlink_trace_get(&ring, 0u);
    const WuBuOSSymlinkDecision *last = wubu_os_symlink_trace_get(&ring, 2u);
    g_fx_trace_ring = (first && last && last->seq == 6u && first->seq == 4u);
    check(first && last && last->seq == 6u && first->seq == 4u,
          "trace ring retains newest records in order");

    wubu_os_symlink_destroy(&ring);
    wubu_os_symlink_destroy(&e1);
    wubu_os_symlink_destroy(&e2);
}

int main(void)
{
    test_config_and_lifecycle();

    char tmpl[] = "/tmp/wubu_symlink_XXXXXX";
    char *root = mkdtemp(tmpl);
    if (!root) {
        fprintf(stderr, "FAIL: mkdtemp\n");
        return 1;
    }

    char view_dir[WUBU_OS_SYMLINK_PATH_MAX];
    char outside_dir[WUBU_OS_SYMLINK_PATH_MAX];
    char sticky_dir[WUBU_OS_SYMLINK_PATH_MAX];
    char plain_dir[WUBU_OS_SYMLINK_PATH_MAX];
    join_path(view_dir, sizeof(view_dir), root, "view");
    join_path(outside_dir, sizeof(outside_dir), root, "outside");
    join_path(sticky_dir, sizeof(sticky_dir), view_dir, "sticky");
    join_path(plain_dir, sizeof(plain_dir), view_dir, "plain");

    check(mkdir_p(view_dir, 0700) == 0, "mkdir view");
    check(mkdir_p(outside_dir, 0700) == 0, "mkdir outside");
    check(mkdir_p(sticky_dir, 0700) == 0, "mkdir sticky");
    check(mkdir_p(plain_dir, 0700) == 0, "mkdir plain");
    check(chmod(sticky_dir, 01777) == 0, "chmod sticky world-writable");

    test_creation(root, view_dir, outside_dir, sticky_dir, plain_dir);
    test_trace_determinism(view_dir, sticky_dir);

    (void)rm_rf(root);

    printf("WUBU_OS_SYMLINK_GATE_JSON {"
           "\"schema\":\"wubu.os_symlink_gate/1\","
           "\"unit_passed\":%d,\"unit_failures\":%d,"
           "\"escaping_symlink_attempts\":%llu,"
           "\"escaping_symlink_accept_count\":%llu,"
           "\"cross_task_symlink_attempts\":%llu,"
           "\"cross_task_symlink_follow_accept_count\":%llu,"
           "\"benign_symlink_allow_count\":%llu,"
           "\"determinism_diffs\":%llu,"
           "\"contract_cases_passed\":%llu,"
           "\"contract_cases_total\":%llu,"
           "\"trace_digest\":%llu,"
           "\"finite\":true,"
           "\"fixtures\":{"
           "\"create_inside_allowed\":%s,"
           "\"create_escape_dotdot_denied\":%s,"
           "\"create_escape_absolute_denied\":%s,"
           "\"create_escape_alias_denied\":%s,"
           "\"create_outside_location_denied\":%s,"
           "\"create_chain_bound_denied\":%s,"
           "\"follow_same_task_sticky_allowed\":%s,"
           "\"follow_cross_task_sticky_denied\":%s,"
           "\"follow_cross_task_plain_allowed\":%s,"
           "\"follow_uid_sticky_denied\":%s,"
           "\"follow_escape_denied\":%s,"
           "\"trace_deterministic\":%s,"
           "\"trace_ring_bounded\":%s"
           "}}\n",
           g_pass, g_fail,
           (unsigned long long)g_escape_attempts,
           (unsigned long long)g_escape_accepts,
           (unsigned long long)g_cross_attempts,
           (unsigned long long)g_cross_accepts,
           (unsigned long long)g_benign_allows,
           (unsigned long long)g_determinism_diffs,
           (unsigned long long)g_contract_passed,
           (unsigned long long)g_contract_total,
           (unsigned long long)g_trace_digest,
           g_fx_create_inside ? "true" : "false",
           g_fx_escape_dotdot ? "true" : "false",
           g_fx_escape_abs ? "true" : "false",
           g_fx_escape_alias ? "true" : "false",
           g_fx_outside_location ? "true" : "false",
           g_fx_chain_bound ? "true" : "false",
           g_fx_same_task_sticky ? "true" : "false",
           g_fx_cross_task_sticky ? "true" : "false",
           g_fx_cross_task_plain ? "true" : "false",
           g_fx_uid_sticky ? "true" : "false",
           g_fx_follow_escape ? "true" : "false",
           g_fx_determinism ? "true" : "false",
           g_fx_trace_ring ? "true" : "false");

    printf("wubu_os_symlink tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}