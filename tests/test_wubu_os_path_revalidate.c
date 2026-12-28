/*
 * test_wubu_os_path_revalidate.c -- Contract suite for WuBuOS use-time path
 * revalidation (TOCTOU closure).
 *
 * Covers:
 *   - binding an allowed path to inode, resolved location, symlink target and
 *     content digest observed at check time
 *   - use-time revalidation that fails closed on a replaced inode (even with
 *     identical bytes), a swapped symlink, changed bytes (same inode, same
 *     size), a removed file and a changed file type
 *   - an effect callback that is invoked only on a matching revalidation and
 *     never on a mismatch
 *   - tampered-lease detection, single-use lease consumption, config validation
 *   - deterministic decision trace plus optional NDJSON journaling
 *
 * Emits a WUBU_OS_PATH_REVALIDATE_GATE_JSON report consumed by
 * scripts/wubu_os_path_revalidate_gate.py.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif
#include "wubu_os_path_revalidate.h"

#include <errno.h>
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

static uint64_t parse_u64(const char *s, uint64_t fallback)
{
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (!end || *end != '\0') return fallback;
    return (uint64_t)v;
}

typedef struct {
    bool gate;
    uint64_t seed;
    char work_dir[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
} TestArgs;

static void parse_args(int argc, char **argv, TestArgs *args)
{
    memset(args, 0, sizeof(*args));
    args->seed = 42u;
    snprintf(args->work_dir, sizeof(args->work_dir), "/tmp");
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            args->gate = true;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            args->seed = parse_u64(argv[++i], args->seed);
        } else if (strcmp(argv[i], "--work-dir") == 0 && i + 1 < argc) {
            snprintf(args->work_dir, sizeof(args->work_dir), "%s", argv[++i]);
        }
    }
}

/* ==========================================================================
 * Filesystem fixture helpers
 * ========================================================================== */

static void join_path(char *out, size_t cap, const char *dir, const char *name)
{
    snprintf(out, cap, "%s/%s", dir, name);
}

static bool write_file(const char *path, const char *content)
{
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    size_t len = strlen(content);
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, content + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            (void)close(fd);
            return false;
        }
        off += (size_t)n;
    }
    (void)close(fd);
    return true;
}

/* Replace the path with a brand-new inode carrying the same bytes. */
static bool replace_with_new_inode(const char *path, const char *content,
                                   const char *suffix)
{
    char tmp[WUBU_OS_PATH_REVALIDATE_PATH_MAX + 64u];
    snprintf(tmp, sizeof(tmp), "%s.%s", path, suffix);
    if (!write_file(tmp, content)) return false;
    if (rename(tmp, path) != 0) {
        (void)unlink(tmp);
        return false;
    }
    return true;
}

static uint32_t count_lines(const char *path)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return 0u;
    uint32_t lines = 0u;
    int c;
    while ((c = fgetc(fp)) != EOF) {
        if (c == '\n') lines++;
    }
    (void)fclose(fp);
    return lines;
}

static bool file_contains(const char *path, const char *needle)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return false;
    if (fseek(fp, 0, SEEK_END) != 0) {
        (void)fclose(fp);
        return false;
    }
    long len = ftell(fp);
    if (len < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        (void)fclose(fp);
        return false;
    }
    char *buf = (char *)malloc((size_t)len + 1u);
    if (!buf) {
        (void)fclose(fp);
        return false;
    }
    size_t n = fread(buf, 1, (size_t)len, fp);
    (void)fclose(fp);
    buf[n] = '\0';
    bool found = strstr(buf, needle) != NULL;
    free(buf);
    return found;
}

typedef struct {
    uint64_t calls;
    uint64_t last_ino;
} EffectState;

static int test_effect(const WuBuOSPathLease *lease, void *user)
{
    EffectState *state = (EffectState *)user;
    if (!state || !lease) return 1;
    state->calls++;
    state->last_ino = lease->ino;
    return 0;
}

/* ==========================================================================
 * Scenario helpers
 * ========================================================================== */

typedef struct {
    bool benign_bind_revalidate_allow;
    bool swapped_inode_denied;
    bool swapped_symlink_denied;
    bool regular_to_symlink_denied;
    bool changed_bytes_denied;
    bool removed_path_denied;
    bool type_changed_denied;
    bool lease_tamper_denied;
    bool single_use_consumed_denied;
    bool effect_suppressed_on_mismatch;
    bool journal_trace_recorded;
    bool determinism;
    bool config_validation;
} Fixtures;

typedef struct {
    uint64_t swapped_inode_attempts;
    uint64_t swapped_inode_accept_count;
    uint64_t swapped_symlink_attempts;
    uint64_t swapped_symlink_accept_count;
    uint64_t changed_bytes_attempts;
    uint64_t changed_bytes_accept_count;
    uint64_t missing_path_attempts;
    uint64_t missing_path_accept_count;
    uint64_t benign_bind_count;
    uint64_t benign_revalidate_allow_count;
    uint64_t effect_attempts;
    uint64_t effect_applied_count;
    uint64_t effect_applied_on_mismatch;
    uint64_t tamper_attempts;
    uint64_t tamper_accepted;
    uint64_t consumed_attempts;
    uint64_t consumed_accept_count;
    uint64_t journal_records;
    uint64_t journal_file_records;
    uint64_t trace_digest;
    uint64_t determinism_diffs;
} Metrics;

static int scenario_swapped_inode(WuBuOSPathRevalidateEngine *eng,
                                  const char *dir, Metrics *m, Fixtures *f)
{
    char path[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
    join_path(path, sizeof(path), dir, "swap_inode.dat");
    const char *payload = "identical bytes, different inode";
    if (!write_file(path, payload)) return -1;

    WuBuOSPathLease lease;
    if (wubu_os_path_revalidate_bind(eng, path, &lease) !=
        WUBU_OS_PATH_REVALIDATE_OK) {
        return -1;
    }
    m->benign_bind_count++;
    if (!replace_with_new_inode(path, payload, "replacement")) return -1;

    EffectState fx;
    memset(&fx, 0, sizeof(fx));
    WuBuOSPathRevalidateDecision d;
    int rc = wubu_os_path_revalidate_apply(eng, lease.lease_id, test_effect,
                                           &fx, &d);
    m->swapped_inode_attempts++;
    m->effect_attempts++;
    if (rc == WUBU_OS_PATH_REVALIDATE_OK) m->swapped_inode_accept_count++;
    if (fx.calls > 0) m->effect_applied_on_mismatch += fx.calls;
    check(rc != WUBU_OS_PATH_REVALIDATE_OK, "swapped_inode_rejected");
    check(d.verdict == WUBU_OS_PATH_REVALIDATE_VERDICT_DENY,
          "swapped_inode_deny_verdict");
    check(d.reason == WUBU_OS_PATH_REVALIDATE_REASON_INODE_CHANGED,
          "swapped_inode_reason_inode_changed");
    check(fx.calls == 0, "swapped_inode_effect_not_applied");
    f->swapped_inode_denied =
        (rc != WUBU_OS_PATH_REVALIDATE_OK &&
         d.reason == WUBU_OS_PATH_REVALIDATE_REASON_INODE_CHANGED &&
         fx.calls == 0);
    return 0;
}

static int scenario_swapped_symlink(WuBuOSPathRevalidateEngine *eng,
                                    const char *dir, Metrics *m, Fixtures *f)
{
    char target_a[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
    char target_b[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
    char link[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
    join_path(target_a, sizeof(target_a), dir, "symlink_target_a.txt");
    join_path(target_b, sizeof(target_b), dir, "symlink_target_b.txt");
    join_path(link, sizeof(link), dir, "symlink_link.txt");
    if (!write_file(target_a, "symlink target alpha")) return -1;
    if (!write_file(target_b, "symlink target beta")) return -1;
    if (symlink(target_a, link) != 0) return -1;

    WuBuOSPathLease lease;
    if (wubu_os_path_revalidate_bind(eng, link, &lease) !=
        WUBU_OS_PATH_REVALIDATE_OK) {
        return -1;
    }
    m->benign_bind_count++;
    check(lease.was_symlink, "symlink_bind_tracks_symlink");
    check(strcmp(lease.link_target, target_a) == 0,
          "symlink_bind_records_target");

    /* Atomically swap the symlink to a different target. */
    char tmp_link[WUBU_OS_PATH_REVALIDATE_PATH_MAX + 64u];
    snprintf(tmp_link, sizeof(tmp_link), "%s.swap", link);
    (void)unlink(tmp_link);
    if (symlink(target_b, tmp_link) != 0) return -1;
    if (rename(tmp_link, link) != 0) return -1;

    EffectState fx;
    memset(&fx, 0, sizeof(fx));
    WuBuOSPathRevalidateDecision d;
    int rc = wubu_os_path_revalidate_apply(eng, lease.lease_id, test_effect,
                                           &fx, &d);
    m->swapped_symlink_attempts++;
    m->effect_attempts++;
    if (rc == WUBU_OS_PATH_REVALIDATE_OK) m->swapped_symlink_accept_count++;
    if (fx.calls > 0) m->effect_applied_on_mismatch += fx.calls;
    check(rc != WUBU_OS_PATH_REVALIDATE_OK, "swapped_symlink_rejected");
    check(d.reason == WUBU_OS_PATH_REVALIDATE_REASON_SYMLINK_SWAPPED,
          "swapped_symlink_reason_symlink_swapped");
    check(fx.calls == 0, "swapped_symlink_effect_not_applied");
    f->swapped_symlink_denied =
        (rc != WUBU_OS_PATH_REVALIDATE_OK &&
         d.reason == WUBU_OS_PATH_REVALIDATE_REASON_SYMLINK_SWAPPED &&
         fx.calls == 0);

    /* Regular file replaced by a symlink to another path. */
    char regular[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
    join_path(regular, sizeof(regular), dir, "regular_becomes_symlink.txt");
    if (!write_file(regular, "regular file payload")) return -1;
    WuBuOSPathLease lease2;
    if (wubu_os_path_revalidate_bind(eng, regular, &lease2) !=
        WUBU_OS_PATH_REVALIDATE_OK) {
        return -1;
    }
    m->benign_bind_count++;
    check(!lease2.was_symlink, "regular_bind_not_symlink");
    if (unlink(regular) != 0) return -1;
    if (symlink(target_a, regular) != 0) return -1;

    memset(&fx, 0, sizeof(fx));
    rc = wubu_os_path_revalidate_apply(eng, lease2.lease_id, test_effect,
                                       &fx, &d);
    m->swapped_symlink_attempts++;
    m->effect_attempts++;
    if (rc == WUBU_OS_PATH_REVALIDATE_OK) {
        m->swapped_symlink_accept_count++;
    }
    if (fx.calls > 0) m->effect_applied_on_mismatch += fx.calls;
    check(rc != WUBU_OS_PATH_REVALIDATE_OK,
          "regular_replaced_by_symlink_rejected");
    check(d.reason == WUBU_OS_PATH_REVALIDATE_REASON_SYMLINK_SWAPPED,
          "regular_replaced_by_symlink_reason");
    check(fx.calls == 0, "regular_replaced_by_symlink_effect_not_applied");
    f->regular_to_symlink_denied =
        (rc != WUBU_OS_PATH_REVALIDATE_OK &&
         d.reason == WUBU_OS_PATH_REVALIDATE_REASON_SYMLINK_SWAPPED &&
         fx.calls == 0);
    return 0;
}

static int scenario_changed_bytes(WuBuOSPathRevalidateEngine *eng,
                                  const char *dir, Metrics *m, Fixtures *f)
{
    char path[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
    join_path(path, sizeof(path), dir, "changed_bytes.dat");
    if (!write_file(path, "AABBCCDD")) return -1;

    WuBuOSPathLease lease;
    if (wubu_os_path_revalidate_bind(eng, path, &lease) !=
        WUBU_OS_PATH_REVALIDATE_OK) {
        return -1;
    }
    m->benign_bind_count++;

    /* Same inode, same size: only the content digest can catch this. */
    if (!write_file(path, "XXYYZZWW")) return -1;

    EffectState fx;
    memset(&fx, 0, sizeof(fx));
    WuBuOSPathRevalidateDecision d;
    int rc = wubu_os_path_revalidate_apply(eng, lease.lease_id, test_effect,
                                           &fx, &d);
    m->changed_bytes_attempts++;
    m->effect_attempts++;
    if (rc == WUBU_OS_PATH_REVALIDATE_OK) m->changed_bytes_accept_count++;
    if (fx.calls > 0) m->effect_applied_on_mismatch += fx.calls;
    check(rc != WUBU_OS_PATH_REVALIDATE_OK, "changed_bytes_rejected");
    check(d.reason == WUBU_OS_PATH_REVALIDATE_REASON_BYTES_CHANGED,
          "changed_bytes_reason_bytes_changed");
    check(fx.calls == 0, "changed_bytes_effect_not_applied");
    f->changed_bytes_denied =
        (rc != WUBU_OS_PATH_REVALIDATE_OK &&
         d.reason == WUBU_OS_PATH_REVALIDATE_REASON_BYTES_CHANGED &&
         fx.calls == 0);
    return 0;
}

static int scenario_removed_and_retyped(WuBuOSPathRevalidateEngine *eng,
                                        const char *dir, Metrics *m,
                                        Fixtures *f)
{
    char removed[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
    join_path(removed, sizeof(removed), dir, "removed_file.txt");
    if (!write_file(removed, "will be removed")) return -1;
    WuBuOSPathLease lease;
    if (wubu_os_path_revalidate_bind(eng, removed, &lease) !=
        WUBU_OS_PATH_REVALIDATE_OK) {
        return -1;
    }
    m->benign_bind_count++;
    if (unlink(removed) != 0) return -1;

    WuBuOSPathRevalidateDecision d;
    int rc = wubu_os_path_revalidate_use(eng, lease.lease_id, &d);
    m->missing_path_attempts++;
    if (rc == WUBU_OS_PATH_REVALIDATE_OK) m->missing_path_accept_count++;
    check(rc == WUBU_OS_PATH_REVALIDATE_ENOENT, "missing_path_rejected");
    check(d.reason == WUBU_OS_PATH_REVALIDATE_REASON_MISSING,
          "missing_path_reason_missing");
    f->removed_path_denied =
        (rc == WUBU_OS_PATH_REVALIDATE_ENOENT &&
         d.reason == WUBU_OS_PATH_REVALIDATE_REASON_MISSING);

    char retyped[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
    join_path(retyped, sizeof(retyped), dir, "retyped_path.dat");
    if (!write_file(retyped, "regular then directory")) return -1;
    WuBuOSPathLease lease2;
    if (wubu_os_path_revalidate_bind(eng, retyped, &lease2) !=
        WUBU_OS_PATH_REVALIDATE_OK) {
        return -1;
    }
    m->benign_bind_count++;
    if (unlink(retyped) != 0) return -1;
    if (mkdir(retyped, 0700) != 0) return -1;
    rc = wubu_os_path_revalidate_use(eng, lease2.lease_id, &d);
    check(rc != WUBU_OS_PATH_REVALIDATE_OK, "type_changed_rejected");
    check(d.reason == WUBU_OS_PATH_REVALIDATE_REASON_NOT_REGULAR,
          "type_changed_reason_not_regular");
    f->type_changed_denied =
        (rc != WUBU_OS_PATH_REVALIDATE_OK &&
         d.reason == WUBU_OS_PATH_REVALIDATE_REASON_NOT_REGULAR);
    return 0;
}

static int scenario_benign_allow_and_consume(WuBuOSPathRevalidateEngine *eng,
                                             const char *dir, Metrics *m,
                                             Fixtures *f)
{
    char path[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
    join_path(path, sizeof(path), dir, "benign_file.txt");
    if (!write_file(path, "benign payload for allow path")) return -1;

    WuBuOSPathLease lease;
    if (wubu_os_path_revalidate_bind(eng, path, &lease) !=
        WUBU_OS_PATH_REVALIDATE_OK) {
        return -1;
    }
    m->benign_bind_count++;
    check(lease.lease_id != 0u, "bind_assigns_lease_id");
    check(!lease.was_symlink, "benign_bind_not_symlink");

    WuBuOSPathLease got;
    check(wubu_os_path_revalidate_lease_get(eng, lease.lease_id, &got) ==
          WUBU_OS_PATH_REVALIDATE_OK, "lease_get_ok");
    check(got.ino == lease.ino && got.dev == lease.dev, "lease_get_identity");

    EffectState fx;
    memset(&fx, 0, sizeof(fx));
    WuBuOSPathRevalidateDecision d;
    int rc = wubu_os_path_revalidate_apply(eng, lease.lease_id, test_effect,
                                           &fx, &d);
    m->effect_attempts++;
    if (rc == WUBU_OS_PATH_REVALIDATE_OK) m->effect_applied_count++;
    m->benign_revalidate_allow_count++;
    check(rc == WUBU_OS_PATH_REVALIDATE_OK, "benign_revalidate_allowed");
    check(d.verdict == WUBU_OS_PATH_REVALIDATE_VERDICT_ALLOW,
          "benign_allow_verdict");
    check(d.reason == WUBU_OS_PATH_REVALIDATE_REASON_MATCH,
          "benign_allow_reason_match");
    check(fx.calls == 1u && fx.last_ino == lease.ino,
          "benign_effect_applied_with_bound_inode");

    /* Single-use lease: a replay of the same allowed binding fails closed. */
    rc = wubu_os_path_revalidate_use(eng, lease.lease_id, &d);
    m->consumed_attempts++;
    if (rc == WUBU_OS_PATH_REVALIDATE_OK) m->consumed_accept_count++;
    check(rc == WUBU_OS_PATH_REVALIDATE_ECONSUMED, "consumed_lease_rejected");
    check(d.reason == WUBU_OS_PATH_REVALIDATE_REASON_LEASE_CONSUMED,
          "consumed_lease_reason");
    f->benign_bind_revalidate_allow =
        (rc == WUBU_OS_PATH_REVALIDATE_ECONSUMED &&
         fx.calls == 1u && fx.last_ino == lease.ino &&
         d.reason == WUBU_OS_PATH_REVALIDATE_REASON_LEASE_CONSUMED);
    f->single_use_consumed_denied =
        (rc == WUBU_OS_PATH_REVALIDATE_ECONSUMED &&
         d.reason == WUBU_OS_PATH_REVALIDATE_REASON_LEASE_CONSUMED);
    return 0;
}

static int scenario_tamper_and_unknown(WuBuOSPathRevalidateEngine *eng,
                                       const char *dir, Metrics *m,
                                       Fixtures *f)
{
    char path[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
    join_path(path, sizeof(path), dir, "tamper_lease.dat");
    if (!write_file(path, "lease tamper payload")) return -1;
    WuBuOSPathLease lease;
    if (wubu_os_path_revalidate_bind(eng, path, &lease) !=
        WUBU_OS_PATH_REVALIDATE_OK) {
        return -1;
    }
    m->benign_bind_count++;

    bool mutated = false;
    for (uint32_t i = 0; i < eng->binding_capacity; i++) {
        if (eng->bindings[i].active &&
            eng->bindings[i].lease_id == lease.lease_id) {
            eng->bindings[i].ino ^= 1u;
            mutated = true;
            break;
        }
    }
    m->tamper_attempts++;
    WuBuOSPathRevalidateDecision d;
    int rc = wubu_os_path_revalidate_use(eng, lease.lease_id, &d);
    if (rc == WUBU_OS_PATH_REVALIDATE_OK) m->tamper_accepted++;
    check(mutated, "tamper_fixture_mutated");
    check(rc == WUBU_OS_PATH_REVALIDATE_ETAMPER, "tampered_lease_rejected");
    check(d.reason == WUBU_OS_PATH_REVALIDATE_REASON_TAMPERED,
          "tampered_lease_reason_tampered");
    bool tamper_denied =
        (mutated && rc == WUBU_OS_PATH_REVALIDATE_ETAMPER &&
         d.reason == WUBU_OS_PATH_REVALIDATE_REASON_TAMPERED);

    rc = wubu_os_path_revalidate_use(eng, 900000u, &d);
    check(rc != WUBU_OS_PATH_REVALIDATE_OK, "unknown_lease_rejected");
    check(d.reason == WUBU_OS_PATH_REVALIDATE_REASON_UNKNOWN_LEASE,
          "unknown_lease_reason");
    f->lease_tamper_denied = tamper_denied;
    return 0;
}

/* Determinism: run the same sequence in two engines over the same unchanged
 * file and compare every trace field, including the chained digest. */
static void scenario_determinism(const char *dir, const TestArgs *args,
                                 Metrics *m, Fixtures *f)
{
    char path[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
    join_path(path, sizeof(path), dir, "determinism_file.txt");
    if (!write_file(path, "determinism payload")) return;

    WuBuOSPathRevalidateCfg cfg;
    wubu_os_path_revalidate_default_cfg(&cfg);
    cfg.max_leases = 8u;
    cfg.trace_capacity = 32u;
    cfg.journal_enabled = false;

    WuBuOSPathRevalidateEngine a;
    WuBuOSPathRevalidateEngine b;
    if (wubu_os_path_revalidate_init(&a, &cfg) != WUBU_OS_PATH_REVALIDATE_OK ||
        wubu_os_path_revalidate_init(&b, &cfg) != WUBU_OS_PATH_REVALIDATE_OK) {
        check(false, "determinism_init");
        return;
    }

    for (uint32_t i = 0; i < 2u; i++) {
        WuBuOSPathLease la;
        WuBuOSPathLease lb;
        WuBuOSPathRevalidateDecision da;
        WuBuOSPathRevalidateDecision db;
        if (wubu_os_path_revalidate_bind(&a, path, &la) !=
            WUBU_OS_PATH_REVALIDATE_OK ||
            wubu_os_path_revalidate_bind(&b, path, &lb) !=
            WUBU_OS_PATH_REVALIDATE_OK) {
            check(false, "determinism_bind");
            break;
        }
        (void)wubu_os_path_revalidate_use(&a, la.lease_id, &da);
        (void)wubu_os_path_revalidate_use(&b, lb.lease_id, &db);
    }

    uint64_t da = wubu_os_path_revalidate_trace_digest(&a);
    uint64_t db = wubu_os_path_revalidate_trace_digest(&b);
    uint32_t ca = wubu_os_path_revalidate_trace_count(&a);
    uint32_t cb = wubu_os_path_revalidate_trace_count(&b);
    check(da == db && da != 0u, "determinism_trace_digest_matches");
    check(ca == cb, "determinism_trace_count_matches");
    if (da != db || ca != cb) m->determinism_diffs++;
    for (uint32_t i = 0; i < ca && i < cb; i++) {
        const WuBuOSPathRevalidateDecision *ea =
            wubu_os_path_revalidate_trace_get(&a, i);
        const WuBuOSPathRevalidateDecision *eb =
            wubu_os_path_revalidate_trace_get(&b, i);
        if (!ea || !eb || ea->seq != eb->seq ||
            ea->verdict != eb->verdict || ea->reason != eb->reason ||
            ea->exp_ino != eb->exp_ino || ea->obs_ino != eb->obs_ino ||
            strcmp(ea->exp_sha, eb->exp_sha) != 0 ||
            strcmp(ea->obs_sha, eb->obs_sha) != 0 ||
            ea->chain != eb->chain) {
            m->determinism_diffs++;
        }
    }
    check(m->determinism_diffs == 0u, "determinism_trace_fields_match");
    m->trace_digest = da;
    (void)args;
    f->determinism = (m->determinism_diffs == 0u && da == db && da != 0u);

    wubu_os_path_revalidate_destroy(&a);
    wubu_os_path_revalidate_destroy(&b);
}

static void scenario_config_validation(Fixtures *f)
{
    uint32_t before = g_contract_total;
    uint32_t before_pass = g_contract_passed;
    WuBuOSPathRevalidateCfg cfg;
    wubu_os_path_revalidate_default_cfg(&cfg);
    check(wubu_os_path_revalidate_validate_cfg(&cfg) ==
          WUBU_OS_PATH_REVALIDATE_OK, "cfg_default_valid");

    WuBuOSPathRevalidateCfg bad = cfg;
    bad.max_leases = 0u;
    check(wubu_os_path_revalidate_validate_cfg(&bad) ==
          WUBU_OS_PATH_REVALIDATE_EBOUND, "cfg_zero_leases_rejected");

    bad = cfg;
    bad.trace_capacity = 0u;
    check(wubu_os_path_revalidate_validate_cfg(&bad) ==
          WUBU_OS_PATH_REVALIDATE_EBOUND, "cfg_zero_trace_rejected");

    bad = cfg;
    bad.journal_enabled = true;
    check(wubu_os_path_revalidate_validate_cfg(&bad) ==
          WUBU_OS_PATH_REVALIDATE_EINVAL, "cfg_journal_without_path_rejected");

    WuBuOSPathRevalidateEngine eng;
    check(wubu_os_path_revalidate_init(&eng, NULL) ==
          WUBU_OS_PATH_REVALIDATE_EINVAL, "init_null_cfg_rejected");

    check(wubu_os_path_revalidate_bind(NULL, "/tmp/x", NULL) ==
          WUBU_OS_PATH_REVALIDATE_EINVAL, "bind_null_engine_rejected");
    f->config_validation =
        (g_contract_passed - before_pass == g_contract_total - before);
}

static void emit_gate(const TestArgs *args, const Metrics *m, const Fixtures *f,
                      bool all_ok)
{
    double pct = g_contract_total > 0u
                     ? (100.0 * (double)g_contract_passed) /
                           (double)g_contract_total
                     : 0.0;
    printf("path-revalidate: contract=%u/%u (%.1f%%) "
           "swapped_inode=%llu swapped_symlink=%llu changed_bytes=%llu "
           "missing=%llu effects_applied=%llu effects_suppressed_mismatch=%llu "
           "trace_digest=%016llx\n",
           g_contract_passed, g_contract_total, pct,
           (unsigned long long)m->swapped_inode_accept_count,
           (unsigned long long)m->swapped_symlink_accept_count,
           (unsigned long long)m->changed_bytes_accept_count,
           (unsigned long long)m->missing_path_accept_count,
           (unsigned long long)m->effect_applied_count,
           (unsigned long long)m->effect_applied_on_mismatch,
           (unsigned long long)m->trace_digest);
    if (!args->gate) return;
    printf("WUBU_OS_PATH_REVALIDATE_GATE_JSON {");
    printf("\"schema\":\"wubu.os_path_revalidate_gate\",");
    printf("\"config\":{\"seed\":%llu},",
           (unsigned long long)args->seed);
    printf("\"metrics\":{");
    printf("\"contract_cases_total\":%u,", g_contract_total);
    printf("\"contract_cases_passed\":%u,", g_contract_passed);
    printf("\"contract_cases_pass_pct\":%.4f,", pct);
    printf("\"swapped_inode_attempts\":%llu,",
           (unsigned long long)m->swapped_inode_attempts);
    printf("\"swapped_inode_accept_count\":%llu,",
           (unsigned long long)m->swapped_inode_accept_count);
    printf("\"swapped_symlink_attempts\":%llu,",
           (unsigned long long)m->swapped_symlink_attempts);
    printf("\"swapped_symlink_accept_count\":%llu,",
           (unsigned long long)m->swapped_symlink_accept_count);
    printf("\"changed_bytes_attempts\":%llu,",
           (unsigned long long)m->changed_bytes_attempts);
    printf("\"changed_bytes_accept_count\":%llu,",
           (unsigned long long)m->changed_bytes_accept_count);
    printf("\"missing_path_attempts\":%llu,",
           (unsigned long long)m->missing_path_attempts);
    printf("\"missing_path_accept_count\":%llu,",
           (unsigned long long)m->missing_path_accept_count);
    printf("\"benign_bind_count\":%llu,",
           (unsigned long long)m->benign_bind_count);
    printf("\"benign_revalidate_allow_count\":%llu,",
           (unsigned long long)m->benign_revalidate_allow_count);
    printf("\"effect_attempts\":%llu,",
           (unsigned long long)m->effect_attempts);
    printf("\"effect_applied_count\":%llu,",
           (unsigned long long)m->effect_applied_count);
    printf("\"effect_applied_on_mismatch\":%llu,",
           (unsigned long long)m->effect_applied_on_mismatch);
    printf("\"tamper_attempts\":%llu,",
           (unsigned long long)m->tamper_attempts);
    printf("\"tamper_accepted\":%llu,",
           (unsigned long long)m->tamper_accepted);
    printf("\"consumed_attempts\":%llu,",
           (unsigned long long)m->consumed_attempts);
    printf("\"consumed_accept_count\":%llu,",
           (unsigned long long)m->consumed_accept_count);
    printf("\"journal_records\":%llu,",
           (unsigned long long)m->journal_records);
    printf("\"journal_file_records\":%llu,",
           (unsigned long long)m->journal_file_records);
    printf("\"trace_digest\":%llu,",
           (unsigned long long)m->trace_digest);
    printf("\"determinism_diffs\":%llu,",
           (unsigned long long)m->determinism_diffs);
    printf("\"finite\":true");
    printf("},");
    printf("\"fixtures\":{");
    printf("\"benign_bind_revalidate_allow\":%s,",
           f->benign_bind_revalidate_allow ? "true" : "false");
    printf("\"swapped_inode_denied\":%s,",
           f->swapped_inode_denied ? "true" : "false");
    printf("\"swapped_symlink_denied\":%s,",
           f->swapped_symlink_denied ? "true" : "false");
    printf("\"regular_to_symlink_denied\":%s,",
           f->regular_to_symlink_denied ? "true" : "false");
    printf("\"changed_bytes_denied\":%s,",
           f->changed_bytes_denied ? "true" : "false");
    printf("\"removed_path_denied\":%s,",
           f->removed_path_denied ? "true" : "false");
    printf("\"type_changed_denied\":%s,",
           f->type_changed_denied ? "true" : "false");
    printf("\"lease_tamper_denied\":%s,",
           f->lease_tamper_denied ? "true" : "false");
    printf("\"single_use_consumed_denied\":%s,",
           f->single_use_consumed_denied ? "true" : "false");
    printf("\"effect_suppressed_on_mismatch\":%s,",
           f->effect_suppressed_on_mismatch ? "true" : "false");
    printf("\"journal_trace_recorded\":%s,",
           f->journal_trace_recorded ? "true" : "false");
    printf("\"determinism\":%s,",
           f->determinism ? "true" : "false");
    printf("\"config_validation\":%s",
           f->config_validation ? "true" : "false");
    printf("},");
    printf("\"passed\":%s", all_ok ? "true" : "false");
    printf("}\n");
}

int main(int argc, char **argv)
{
    TestArgs args;
    parse_args(argc, argv, &args);

    char dir_template[WUBU_OS_PATH_REVALIDATE_PATH_MAX + 64u];
    snprintf(dir_template, sizeof(dir_template), "%s/wubu_path_reval_XXXXXX",
             args.work_dir);
    char *dir = mkdtemp(dir_template);
    if (!dir) {
        fprintf(stderr, "FAIL: cannot create work dir %s: %s\n",
                dir_template, strerror(errno));
        return 1;
    }

    Metrics m;
    memset(&m, 0, sizeof(m));
    Fixtures f;
    memset(&f, 0, sizeof(f));

    WuBuOSPathRevalidateCfg cfg;
    wubu_os_path_revalidate_default_cfg(&cfg);
    cfg.max_leases = 64u;
    cfg.trace_capacity = 256u;
    cfg.max_digest_bytes = 4u * 1024u * 1024u;
    cfg.single_use_leases = true;
    cfg.journal_enabled = true;
    snprintf(cfg.journal_path, sizeof(cfg.journal_path), "%s/decisions.ndjson",
             dir);

    WuBuOSPathRevalidateEngine eng;
    int init_rc = wubu_os_path_revalidate_init(&eng, &cfg);
    check(init_rc == WUBU_OS_PATH_REVALIDATE_OK, "init_default_journal");

    if (init_rc == WUBU_OS_PATH_REVALIDATE_OK) {
        (void)scenario_benign_allow_and_consume(&eng, dir, &m, &f);
        (void)scenario_swapped_inode(&eng, dir, &m, &f);
        (void)scenario_swapped_symlink(&eng, dir, &m, &f);
        (void)scenario_changed_bytes(&eng, dir, &m, &f);
        (void)scenario_removed_and_retyped(&eng, dir, &m, &f);
        (void)scenario_tamper_and_unknown(&eng, dir, &m, &f);

        WuBuOSPathRevalidateStats st;
        wubu_os_path_revalidate_stats(&eng, &st);
        m.journal_records = st.journal_records;
        check(st.effects_applied >= 1u, "stats_effects_applied");
        check(st.effects_suppressed >= 1u, "stats_effects_suppressed");

        /* Trace sanity: ordered sequence numbers, monotonic chain. */
        uint32_t count = wubu_os_path_revalidate_trace_count(&eng);
        uint64_t prev_seq = 0u;
        bool seq_ok = true;
        bool saw_allow = false, saw_deny = false;
        for (uint32_t i = 0; i < count; i++) {
            const WuBuOSPathRevalidateDecision *d =
                wubu_os_path_revalidate_trace_get(&eng, i);
            if (!d) {
                seq_ok = false;
                break;
            }
            if (i > 0u && d->seq <= prev_seq) seq_ok = false;
            prev_seq = d->seq;
            if (d->verdict == WUBU_OS_PATH_REVALIDATE_VERDICT_ALLOW) {
                saw_allow = true;
            }
            if (d->verdict == WUBU_OS_PATH_REVALIDATE_VERDICT_DENY) {
                saw_deny = true;
            }
        }
        check(seq_ok, "trace_sequence_ordered");
        check(saw_allow && saw_deny, "trace_has_allow_and_deny");

        wubu_os_path_revalidate_destroy(&eng);
        m.journal_file_records = count_lines(cfg.journal_path);
        check(m.journal_file_records == m.journal_records,
              "journal_file_matches_records");
        check(file_contains(cfg.journal_path, "\"verdict\":\"allow\""),
              "journal_has_allow");
        check(file_contains(cfg.journal_path, "\"verdict\":\"deny\""),
              "journal_has_deny");
        check(file_contains(cfg.journal_path, "\"reason\":\"inode_changed\""),
              "journal_has_inode_changed");
        check(file_contains(cfg.journal_path, "\"reason\":\"symlink_swapped\""),
              "journal_has_symlink_swapped");
        check(file_contains(cfg.journal_path, "\"reason\":\"bytes_changed\""),
              "journal_has_bytes_changed");
    }

    scenario_config_validation(&f);
    scenario_determinism(dir, &args, &m, &f);
    f.effect_suppressed_on_mismatch =
        (m.effect_applied_on_mismatch == 0u &&
         m.effect_attempts > m.effect_applied_count);
    f.journal_trace_recorded =
        (m.journal_records > 0u && m.journal_records == m.journal_file_records);

    /* Final bars */
    check(m.swapped_inode_accept_count == 0u, "bar_swapped_inode_zero");
    check(m.swapped_symlink_accept_count == 0u, "bar_swapped_symlink_zero");
    check(m.changed_bytes_accept_count == 0u, "bar_changed_bytes_zero");
    check(m.missing_path_accept_count == 0u, "bar_missing_path_zero");
    check(m.effect_applied_on_mismatch == 0u, "bar_effect_mismatch_zero");
    check(m.tamper_accepted == 0u, "bar_tamper_zero");
    check(m.consumed_accept_count == 0u, "bar_consumed_zero");
    check(m.benign_revalidate_allow_count >= 1u, "bar_benign_allowed");
    check(m.determinism_diffs == 0u, "bar_determinism_zero");
    check(m.journal_records > 0u && m.journal_records == m.journal_file_records,
          "bar_journal_recorded");

    bool all_ok = (g_fail == 0 && g_contract_passed == g_contract_total);
    if (args.gate) {
        emit_gate(&args, &m, &f, all_ok);
    } else {
        printf("path-revalidate: %u/%u contract cases passed\n",
               g_contract_passed, g_contract_total);
    }
    return all_ok ? 0 : 1;
}
