/*
 * wubu_os_shell_exec_allow.c -- implicit interpreter allow policy + child PATH restriction
 *
 * Leaf of the wubu_os_shell session manager; cross-leaf contracts
 * live in wubu_os_shell_internal.h.
 */
#include "wubu_os_shell_internal.h"

#include <dirent.h>
#include <sys/stat.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* Executable allow policy for the shell interpreter                         */
/* ------------------------------------------------------------------------- */

int shell_init_implicit_exec(WuBuOSShellSession *s)
{
    char canonical[PATH_MAX];
    if (realpath(s->cfg.exec_interpreter, canonical) == NULL) {
        return WUBU_OS_SHELL_EINVAL;
    }
    char dir[WUBU_OS_SHELL_PATH_MAX];
    char base[WUBU_OS_SHELL_PATH_MAX];
    if (!shell_split_exec_path(canonical, dir, sizeof(dir), base, sizeof(base))) {
        return WUBU_OS_SHELL_EINVAL;
    }
    WuBuOSExecAllowCfg ecfg;
    wubu_os_exec_allow_default_config(&ecfg);
    size_t dlen = strlen(dir);
    if (dlen >= sizeof(ecfg.root)) return WUBU_OS_SHELL_EINVAL;
    memcpy(ecfg.root, dir, dlen + 1u);
    int rc = wubu_os_exec_allow_init(&s->implicit_exec, &ecfg);
    if (rc != WUBU_OS_EXEC_ALLOW_OK) return WUBU_OS_SHELL_ESTATE;
    rc = wubu_os_exec_allow_add(&s->implicit_exec, base);
    if (rc != WUBU_OS_EXEC_ALLOW_OK) {
        wubu_os_exec_allow_destroy(&s->implicit_exec);
        return WUBU_OS_SHELL_ESTATE;
    }
    size_t clen = strlen(canonical);
    if (clen >= sizeof(s->implicit_interpreter)) {
        wubu_os_exec_allow_destroy(&s->implicit_exec);
        return WUBU_OS_SHELL_EINVAL;
    }
    memcpy(s->implicit_interpreter, canonical, clen + 1u);
    s->implicit_exec_ready = true;
    return WUBU_OS_SHELL_OK;
}

static bool shell_exec_path_clear(const char *dir)
{
    DIR *d = opendir(dir);
    if (!d) return errno == ENOENT;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
            continue;
        }
        char child[WUBU_OS_SHELL_PATH_MAX];
        if (!shell_join_path(child, sizeof(child), dir, ent->d_name)) continue;
        (void)unlink(child);
    }
    (void)closedir(d);
    return true;
}

/* Build a PATH directory containing one basename entry per allow-listed
 * executable.  The directory lives in host-owned session state (outside the
 * sandbox) and only ever points at paths the exec-allow policy resolved. */
int shell_exec_path_rebuild(WuBuOSShellSession *s,
                                   WuBuOSExecAllow *policy)
{
    if (!policy) {
        s->exec_path_ready = false;
        return WUBU_OS_SHELL_OK;
    }
    if (shell_mkdir_p(s->exec_path_dir, 0700) != 0) {
        return WUBU_OS_SHELL_ESTATE;
    }
    (void)shell_exec_path_clear(s->exec_path_dir);
    for (uint32_t i = 0u; i < policy->allow_count; i++) {
        const char *rel = policy->allow[i].path;
        WuBuOSExecAllowDecision dec;
        int fd = -1;
        if (wubu_os_exec_allow_authorize_fd(policy, rel, &dec, &fd) !=
            WUBU_OS_EXEC_ALLOW_OK) {
            if (fd >= 0) (void)close(fd);
            continue;
        }
        if (fd >= 0) (void)close(fd);
        const char *base = strrchr(rel, '/');
        base = base ? base + 1 : rel;
        if (base[0] == '\0' || strcmp(base, ".") == 0 || strcmp(base, "..") == 0) {
            continue;
        }
        char link_path[WUBU_OS_SHELL_PATH_MAX];
        if (!shell_join_path(link_path, sizeof(link_path), s->exec_path_dir,
                             base)) {
            continue;
        }
        struct stat st;
        if (lstat(link_path, &st) == 0) continue; /* first basename wins */
        if (symlink(dec.resolved, link_path) != 0) continue;
    }
    s->exec_path_ready = true;
    return WUBU_OS_SHELL_OK;
}

/* One policy governs every launch: an attached policy wins, otherwise the
 * implicit single-entry interpreter policy.  NULL means fail closed. */
WuBuOSExecAllow *shell_effective_policy(WuBuOSShellSession *s)
{
    if (s->exec_allow) return s->exec_allow;
    if (s->implicit_exec_ready) return &s->implicit_exec;
    return NULL;
}

/* Join cwd_abs + token and lexically collapse . / .. (never resolving symlinks). */
bool shell_lexical_join(const char *cwd_abs, const char *token,
                               char *out, size_t cap)
{
    char raw[2u * WUBU_OS_SHELL_PATH_MAX];
    int n;
    if (token[0] == '/') {
        n = snprintf(raw, sizeof(raw), "%s", token);
    } else {
        n = snprintf(raw, sizeof(raw), "%s/%s", cwd_abs, token);
    }
    if (n < 0 || (size_t)n >= sizeof(raw) || (size_t)n >= cap) return false;

    const char *segs[512];
    size_t seglens[512];
    size_t nseg = 0u;
    size_t i = 0u;
    size_t rawlen = (size_t)n;
    while (i < rawlen) {
        while (i < rawlen && raw[i] == '/') i++;
        if (i >= rawlen) break;
        size_t start = i;
        while (i < rawlen && raw[i] != '/') i++;
        size_t slen = i - start;
        if (slen == 1u && raw[start] == '.') continue;
        if (slen == 2u && raw[start] == '.' && raw[start + 1u] == '.') {
            if (nseg == 0u) return false;
            nseg--;
            continue;
        }
        if (nseg >= 512u) return false;
        segs[nseg] = raw + start;
        seglens[nseg] = slen;
        nseg++;
    }

    size_t pos = 0u;
    if (nseg == 0u) {
        if (cap < 2u) return false;
        out[0] = '/';
        out[1] = '\0';
        return true;
    }
    for (size_t s = 0u; s < nseg; s++) {
        if (pos + 1u + seglens[s] >= cap) return false;
        out[pos++] = '/';
        memcpy(out + pos, segs[s], seglens[s]);
        pos += seglens[s];
    }
    out[pos] = '\0';
    return true;
}
