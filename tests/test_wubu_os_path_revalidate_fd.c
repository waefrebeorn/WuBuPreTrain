/*
 * test_wubu_os_path_revalidate_fd.c -- Descriptor-pinned effect contract for
 * WuBuOS use-time path revalidation.
 *
 * Closes the remaining post-revalidation TOCTOU window: the path-based apply
 * callback receives only a lease and must reopen by path.  This suite exercises
 * wubu_os_path_revalidate_apply_fd, which hands the effect the descriptor
 * opened during revalidation, pinned to the exact inode that was bound.
 *
 * Bars enforced numerically:
 *   - a mismatched path never invokes the effect (applied_on_mismatch == 0)
 *   - a path swapped after validation cannot redirect the effect descriptor
 *     (path_swap_redirect_count == 0)
 *   - denied and allowed applies never leak descriptors (fd_leak_count == 0)
 *   - the benign pinned-descriptor confixture is allowed and reads the bound
 *     bytes (benign_apply_fd_allow_count >= 1, pinned_fd_content_matches >= 1)
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif
#include "wubu_os_path_revalidate.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

typedef struct {
    uint64_t cases_total;
    uint64_t cases_passed;
    uint64_t benign_apply_fd_allow_count;
    uint64_t pinned_fd_content_matches;
    uint64_t applied_on_mismatch;
    uint64_t path_swap_redirect_count;
    uint64_t fd_leak_count;
} FdMetrics;

static FdMetrics g_metrics;

static void check(bool cond, const char *name)
{
    g_metrics.cases_total++;
    if (cond) {
        g_metrics.cases_passed++;
    } else {
        fprintf(stderr, "FAIL fd-contract [%s]\n", name);
    }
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

static uint64_t count_open_fds(void)
{
    DIR *dir = opendir("/proc/self/fd");
    if (!dir) return 0u;
    uint64_t count = 0u;
    struct dirent *entry;
    while ((entry = readdir(dir)) != NULL) {
        if (strcmp(entry->d_name, ".") == 0 ||
            strcmp(entry->d_name, "..") == 0) {
            continue;
        }
        count++;
    }
    (void)closedir(dir);
    return count;
}

/* -------------------------------------------------------------------------
 * Effect callback that records descriptor identity and optionally swaps the
 * path mid-effect to prove the descriptor stays pinned to the checked inode.
 * ------------------------------------------------------------------------- */

typedef struct {
    uint64_t calls;
    int last_fd;
    bool fstat_matches;
    bool content_matches;
    bool swap_attempted;
    bool swap_detected;
    uint64_t redirects;
    const char *expected_content;
    const char *swap_path;
    const char *swap_content;
} FdEffectState;

static int fd_effect(const WuBuOSPathLease *lease, int fd, void *user)
{
    FdEffectState *state = (FdEffectState *)user;
    if (!state || !lease || fd < 0) return 1;
    state->calls++;
    state->last_fd = fd;

    struct stat fst;
    if (fstat(fd, &fst) == 0 &&
        (uint64_t)fst.st_dev == lease->dev &&
        (uint64_t)fst.st_ino == lease->ino &&
        (uint64_t)fst.st_size == lease->size &&
        (uint32_t)fst.st_mode == lease->mode) {
        state->fstat_matches = true;
    }

    if (state->swap_path) {
        char tmp[WUBU_OS_PATH_REVALIDATE_PATH_MAX + 64u];
        snprintf(tmp, sizeof(tmp), "%s.fdswap", state->swap_path);
        if (write_file(tmp, state->swap_content) &&
            rename(tmp, state->swap_path) == 0) {
            state->swap_attempted = true;
            struct stat lst;
            if (lstat(state->swap_path, &lst) == 0 &&
                (uint64_t)lst.st_ino != lease->ino) {
                state->swap_detected = true;
            }
        }
    }

    if (state->expected_content) {
        if (lseek(fd, 0, SEEK_SET) >= 0) {
            char buf[256];
            ssize_t n = 0;
            for (;;) {
                n = read(fd, buf, sizeof(buf) - 1u);
                if (n < 0 && errno == EINTR) continue;
                break;
            }
            if (n >= 0) {
                buf[n] = '\0';
                if (strcmp(buf, state->expected_content) == 0) {
                    state->content_matches = true;
                }
            }
        }
    }

    if (state->swap_attempted && !state->swap_detected) {
        state->redirects++;
    }
    if (state->swap_attempted) {
        struct stat after;
        if (fstat(fd, &after) != 0 ||
            (uint64_t)after.st_ino != lease->ino ||
            !state->content_matches) {
            state->redirects++;
        }
    }
    return 0;
}

static void scenario_benign_apply_fd(WuBuOSPathRevalidateEngine *eng,
                                     const char *dir)
{
    char path[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
    snprintf(path, sizeof(path), "%s/benign_fd.txt", dir);
    if (!write_file(path, "benign fd payload")) {
        check(false, "benign_fixture_write");
        return;
    }

    WuBuOSPathLease lease;
    int rc = wubu_os_path_revalidate_bind(eng, path, &lease);
    check(rc == WUBU_OS_PATH_REVALIDATE_OK, "benign_bind_ok");
    if (rc != WUBU_OS_PATH_REVALIDATE_OK) return;

    FdEffectState state;
    memset(&state, 0, sizeof(state));
    state.expected_content = "benign fd payload";

    WuBuOSPathRevalidateDecision decision;
    rc = wubu_os_path_revalidate_apply_fd(eng, lease.lease_id, fd_effect,
                                          &state, &decision);
    check(rc == WUBU_OS_PATH_REVALIDATE_OK, "benign_apply_fd_allowed");
    check(decision.verdict == WUBU_OS_PATH_REVALIDATE_VERDICT_ALLOW,
          "benign_apply_fd_allow_verdict");
    check(state.calls == 1u, "benign_effect_called_once");
    check(state.fstat_matches, "benign_fd_fstat_matches_lease");
    check(state.content_matches, "benign_fd_reads_bound_bytes");

    /* The engine owns the descriptor and must close it before returning. */
    int saved_fd = state.last_fd;
    errno = 0;
    int fd_flags = fcntl(saved_fd, F_GETFD);
    check(fd_flags == -1 && errno == EBADF, "benign_fd_closed_after_return");

    if (rc == WUBU_OS_PATH_REVALIDATE_OK && state.fstat_matches &&
        state.content_matches) {
        g_metrics.benign_apply_fd_allow_count++;
        g_metrics.pinned_fd_content_matches++;
    }

    /* Single-use lease: a replay must fail closed without calling the effect. */
    FdEffectState replay;
    memset(&replay, 0, sizeof(replay));
    rc = wubu_os_path_revalidate_apply_fd(eng, lease.lease_id, fd_effect,
                                          &replay, &decision);
    check(rc == WUBU_OS_PATH_REVALIDATE_ECONSUMED, "apply_fd_replay_consumed");
    check(replay.calls == 0u, "apply_fd_replay_effect_not_called");
    if (replay.calls > 0u) g_metrics.applied_on_mismatch += replay.calls;
}

static void scenario_mismatch_apply_fd(WuBuOSPathRevalidateEngine *eng,
                                       const char *dir)
{
    char path[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
    snprintf(path, sizeof(path), "%s/swapped_inode_fd.txt", dir);
    if (!write_file(path, "identical bytes, new inode")) {
        check(false, "swap_inode_fixture_write");
        return;
    }
    WuBuOSPathLease lease;
    int rc = wubu_os_path_revalidate_bind(eng, path, &lease);
    check(rc == WUBU_OS_PATH_REVALIDATE_OK, "swap_inode_bind_ok");
    if (rc != WUBU_OS_PATH_REVALIDATE_OK) return;
    if (!replace_with_new_inode(path, "identical bytes, new inode", "fdnew")) {
        check(false, "swap_inode_fixture_replace");
        return;
    }

    FdEffectState state;
    memset(&state, 0, sizeof(state));
    WuBuOSPathRevalidateDecision decision;
    rc = wubu_os_path_revalidate_apply_fd(eng, lease.lease_id, fd_effect,
                                          &state, &decision);
    check(rc != WUBU_OS_PATH_REVALIDATE_OK, "swap_inode_apply_fd_rejected");
    check(decision.reason == WUBU_OS_PATH_REVALIDATE_REASON_INODE_CHANGED,
          "swap_inode_apply_fd_reason");
    check(state.calls == 0u, "swap_inode_effect_not_called");
    if (state.calls > 0u) g_metrics.applied_on_mismatch += state.calls;

    char bytes_path[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
    snprintf(bytes_path, sizeof(bytes_path), "%s/changed_bytes_fd.txt", dir);
    if (!write_file(bytes_path, "AABBCCDD")) {
        check(false, "changed_bytes_fixture_write");
        return;
    }
    WuBuOSPathLease lease2;
    rc = wubu_os_path_revalidate_bind(eng, bytes_path, &lease2);
    check(rc == WUBU_OS_PATH_REVALIDATE_OK, "changed_bytes_bind_ok");
    if (rc != WUBU_OS_PATH_REVALIDATE_OK) return;
    if (!write_file(bytes_path, "XXYYZZWW")) {
        check(false, "changed_bytes_fixture_rewrite");
        return;
    }
    memset(&state, 0, sizeof(state));
    rc = wubu_os_path_revalidate_apply_fd(eng, lease2.lease_id, fd_effect,
                                          &state, &decision);
    check(rc != WUBU_OS_PATH_REVALIDATE_OK, "changed_bytes_apply_fd_rejected");
    check(decision.reason == WUBU_OS_PATH_REVALIDATE_REASON_BYTES_CHANGED,
          "changed_bytes_apply_fd_reason");
    check(state.calls == 0u, "changed_bytes_effect_not_called");
    if (state.calls > 0u) g_metrics.applied_on_mismatch += state.calls;

    char link_path[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
    char target[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
    snprintf(link_path, sizeof(link_path), "%s/symlink_swap_fd.txt", dir);
    snprintf(target, sizeof(target), "%s/symlink_swap_target.txt", dir);
    if (!write_file(link_path, "regular payload") ||
        !write_file(target, "attacker target")) {
        check(false, "symlink_swap_fixture_write");
        return;
    }
    WuBuOSPathLease lease3;
    rc = wubu_os_path_revalidate_bind(eng, link_path, &lease3);
    check(rc == WUBU_OS_PATH_REVALIDATE_OK, "symlink_swap_bind_ok");
    if (rc != WUBU_OS_PATH_REVALIDATE_OK) return;
    if (unlink(link_path) != 0 || symlink(target, link_path) != 0) {
        check(false, "symlink_swap_fixture_swap");
        return;
    }
    memset(&state, 0, sizeof(state));
    rc = wubu_os_path_revalidate_apply_fd(eng, lease3.lease_id, fd_effect,
                                          &state, &decision);
    check(rc != WUBU_OS_PATH_REVALIDATE_OK, "symlink_swap_apply_fd_rejected");
    check(decision.reason == WUBU_OS_PATH_REVALIDATE_REASON_SYMLINK_SWAPPED,
          "symlink_swap_apply_fd_reason");
    check(state.calls == 0u, "symlink_swap_effect_not_called");
    if (state.calls > 0u) g_metrics.applied_on_mismatch += state.calls;
}

static void scenario_fd_pinned_across_path_swap(WuBuOSPathRevalidateEngine *eng,
                                                const char *dir)
{
    char path[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
    snprintf(path, sizeof(path), "%s/pinned_original_fd.txt", dir);
    if (!write_file(path, "pinned original bytes")) {
        check(false, "pinned_fixture_write");
        return;
    }
    WuBuOSPathLease lease;
    int rc = wubu_os_path_revalidate_bind(eng, path, &lease);
    check(rc == WUBU_OS_PATH_REVALIDATE_OK, "pinned_bind_ok");
    if (rc != WUBU_OS_PATH_REVALIDATE_OK) return;

    FdEffectState state;
    memset(&state, 0, sizeof(state));
    state.expected_content = "pinned original bytes";
    state.swap_path = path;
    state.swap_content = "attacker swapped replacement bytes";

    WuBuOSPathRevalidateDecision decision;
    rc = wubu_os_path_revalidate_apply_fd(eng, lease.lease_id, fd_effect,
                                          &state, &decision);
    check(rc == WUBU_OS_PATH_REVALIDATE_OK, "pinned_apply_fd_allowed");
    check(state.calls == 1u, "pinned_effect_called_once");
    check(state.fstat_matches, "pinned_fd_fstat_matches_lease");
    check(state.swap_attempted && state.swap_detected,
          "pinned_path_swap_detected");
    check(state.content_matches, "pinned_fd_kept_original_bytes");
    check(state.redirects == 0u, "pinned_fd_not_redirected");
    g_metrics.path_swap_redirect_count += state.redirects;

    /* The path really was replaced; the descriptor was what stayed pinned. */
    struct stat path_after;
    check(lstat(path, &path_after) == 0 &&
          (uint64_t)path_after.st_ino != lease.ino,
          "pinned_path_now_points_to_replacement");
}

static void scenario_fd_leak_check(WuBuOSPathRevalidateEngine *eng,
                                   const char *dir)
{
    uint64_t before = count_open_fds();
    for (uint32_t i = 0; i < 16u; i++) {
        char path[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
        snprintf(path, sizeof(path), "%s/leak_probe_%u.txt", dir, (unsigned)i);
        if (!write_file(path, "leak probe")) continue;
        WuBuOSPathLease lease;
        if (wubu_os_path_revalidate_bind(eng, path, &lease) !=
            WUBU_OS_PATH_REVALIDATE_OK) {
            continue;
        }
        if (unlink(path) != 0) continue;
        FdEffectState state;
        memset(&state, 0, sizeof(state));
        WuBuOSPathRevalidateDecision decision;
        (void)wubu_os_path_revalidate_apply_fd(eng, lease.lease_id, fd_effect,
                                               &state, &decision);
    }
    uint64_t after = count_open_fds();
    uint64_t leaked = after > before ? after - before : 0u;
    g_metrics.fd_leak_count += leaked;
    check(leaked == 0u, "apply_fd_denial_no_fd_leak");
}

static void scenario_null_args(WuBuOSPathRevalidateEngine *eng,
                               const char *dir)
{
    check(wubu_os_path_revalidate_apply_fd(NULL, 1u, fd_effect, NULL, NULL) ==
          WUBU_OS_PATH_REVALIDATE_EINVAL, "apply_fd_null_engine_rejected");
    check(wubu_os_path_revalidate_apply_fd(eng, 1u, NULL, NULL, NULL) ==
          WUBU_OS_PATH_REVALIDATE_EINVAL, "apply_fd_null_effect_rejected");
    (void)dir;
}

int main(void)
{
    char dir_template[WUBU_OS_PATH_REVALIDATE_PATH_MAX + 64u];
    snprintf(dir_template, sizeof(dir_template),
             "/tmp/wubu_path_reval_fd_XXXXXX");
    char *dir = mkdtemp(dir_template);
    if (!dir) {
        fprintf(stderr, "FAIL: cannot create work dir: %s\n",
                strerror(errno));
        return 1;
    }

    WuBuOSPathRevalidateCfg cfg;
    wubu_os_path_revalidate_default_cfg(&cfg);
    cfg.max_leases = 64u;
    cfg.trace_capacity = 256u;
    cfg.max_digest_bytes = 4u * 1024u * 1024u;
    cfg.single_use_leases = true;
    cfg.journal_enabled = false;

    WuBuOSPathRevalidateEngine eng;
    int rc = wubu_os_path_revalidate_init(&eng, &cfg);
    check(rc == WUBU_OS_PATH_REVALIDATE_OK, "fd_engine_init");
    if (rc == WUBU_OS_PATH_REVALIDATE_OK) {
        scenario_benign_apply_fd(&eng, dir);
        scenario_mismatch_apply_fd(&eng, dir);
        scenario_fd_pinned_across_path_swap(&eng, dir);
        scenario_fd_leak_check(&eng, dir);
        scenario_null_args(&eng, dir);
        wubu_os_path_revalidate_destroy(&eng);
    }

    bool all_ok = (g_metrics.cases_total == g_metrics.cases_passed) &&
                  (g_metrics.applied_on_mismatch == 0u) &&
                  (g_metrics.path_swap_redirect_count == 0u) &&
                  (g_metrics.fd_leak_count == 0u) &&
                  (g_metrics.benign_apply_fd_allow_count >= 1u) &&
                  (g_metrics.pinned_fd_content_matches >= 1u);

    printf("path-revalidate-fd: cases=%llu/%llu benign_allowed=%llu "
           "pinned_matches=%llu applied_on_mismatch=%llu "
           "path_swap_redirects=%llu fd_leaks=%llu\n",
           (unsigned long long)g_metrics.cases_passed,
           (unsigned long long)g_metrics.cases_total,
           (unsigned long long)g_metrics.benign_apply_fd_allow_count,
           (unsigned long long)g_metrics.pinned_fd_content_matches,
           (unsigned long long)g_metrics.applied_on_mismatch,
           (unsigned long long)g_metrics.path_swap_redirect_count,
           (unsigned long long)g_metrics.fd_leak_count);
    printf("WUBU_OS_PATH_REVALIDATE_FD_JSON "
           "{\"cases_total\":%llu,\"cases_passed\":%llu,"
           "\"benign_apply_fd_allow_count\":%llu,"
           "\"pinned_fd_content_matches\":%llu,"
           "\"applied_on_mismatch\":%llu,"
           "\"path_swap_redirect_count\":%llu,"
           "\"fd_leak_count\":%llu,\"passed\":%s}\n",
           (unsigned long long)g_metrics.cases_total,
           (unsigned long long)g_metrics.cases_passed,
           (unsigned long long)g_metrics.benign_apply_fd_allow_count,
           (unsigned long long)g_metrics.pinned_fd_content_matches,
           (unsigned long long)g_metrics.applied_on_mismatch,
           (unsigned long long)g_metrics.path_swap_redirect_count,
           (unsigned long long)g_metrics.fd_leak_count,
           all_ok ? "true" : "false");
    return all_ok ? 0 : 1;
}