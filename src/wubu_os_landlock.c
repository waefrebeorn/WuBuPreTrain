/*
 * wubu_os_landlock.c -- Unprivileged Landlock filesystem boundary for WuBuOS.
 *
 * A domain is built from caller-supplied anchor roots.  Every filesystem
 * access right known to the detected Landlock ABI is handled by the ruleset,
 * so paths outside the anchors are denied by the kernel while anchors allow
 * read (and optionally write/execute).  The domain is installed on the
 * calling thread with PR_SET_NO_NEW_PRIVS and inherited by every descendant,
 * including interpreters that a userspace exec allow list cannot inspect.
 *
 * Fail-closed contract: wubu_os_landlock_enforce() returns OK only after
 * landlock_restrict_self() succeeds.  When Landlock is unavailable or any
 * step fails, it returns a negative status, report->enforced stays false, and
 * the caller must not exec.
 */
#define _GNU_SOURCE

#include "wubu_os_landlock_internal.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/landlock.h>
#ifndef LANDLOCK_ACCESS_FS_IOCTL_DEV
#define LANDLOCK_ACCESS_FS_IOCTL_DEV (1ULL << 15)
#endif
#ifndef LANDLOCK_ACCESS_FS_RESOLVE_UNIX
#define LANDLOCK_ACCESS_FS_RESOLVE_UNIX (1ULL << 16)
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef O_PATH
#define O_PATH 010000000
#endif

#ifndef O_CLOEXEC
#define O_CLOEXEC 02000000
#endif

#ifndef PR_SET_NO_NEW_PRIVS
#define PR_SET_NO_NEW_PRIVS 38
#endif

#ifndef SYS_landlock_create_ruleset
#define SYS_landlock_create_ruleset 444
#endif
#ifndef SYS_landlock_add_rule
#define SYS_landlock_add_rule 445
#endif
#ifndef SYS_landlock_restrict_self
#define SYS_landlock_restrict_self 446
#endif

/* Filesystem rights available from Landlock ABI 1 (bits 0..12). */
#define WUBU_OS_LANDLOCK_FS_BASE_RIGHTS \
    (LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_WRITE_FILE | \
     LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR | \
     LANDLOCK_ACCESS_FS_REMOVE_DIR | LANDLOCK_ACCESS_FS_REMOVE_FILE | \
     LANDLOCK_ACCESS_FS_MAKE_CHAR | LANDLOCK_ACCESS_FS_MAKE_DIR | \
     LANDLOCK_ACCESS_FS_MAKE_REG | LANDLOCK_ACCESS_FS_MAKE_SOCK | \
     LANDLOCK_ACCESS_FS_MAKE_FIFO | LANDLOCK_ACCESS_FS_MAKE_BLOCK | \
     LANDLOCK_ACCESS_FS_MAKE_SYM)

static uint64_t fs_rights_for_abi(uint32_t abi)
{
    uint64_t rights = WUBU_OS_LANDLOCK_FS_BASE_RIGHTS;
    if (abi >= 2u) {
        rights |= LANDLOCK_ACCESS_FS_REFER;
    }
    if (abi >= 3u) {
        rights |= LANDLOCK_ACCESS_FS_TRUNCATE;
    }
    if (abi >= 5u) {
        rights |= LANDLOCK_ACCESS_FS_IOCTL_DEV;
    }
    if (abi >= 9u) {
        rights |= LANDLOCK_ACCESS_FS_RESOLVE_UNIX;
    }
    return rights;
}

static int map_errno(int error, int fallback)
{
    switch (error) {
    case ENOSYS:
    case EOPNOTSUPP:
        return WUBU_OS_LANDLOCK_ENOSYS;
    case ENOMEM:
        return WUBU_OS_LANDLOCK_ENOMEM;
    case EINVAL:
    case E2BIG:
        return WUBU_OS_LANDLOCK_EABI;
    default:
        return fallback;
    }
}

uint32_t wubu_os_landlock_query_abi(bool *supported)
{
    long abi;

    if (supported != NULL) {
        *supported = false;
    }
    errno = 0;
    abi = syscall(SYS_landlock_create_ruleset, NULL, (size_t)0,
                  LANDLOCK_CREATE_RULESET_VERSION);
    if (abi < 1) {
        return 0u;
    }
    if (supported != NULL) {
        *supported = true;
    }
    return (uint32_t)abi;
}

void wubu_os_landlock_default_config(WuBuOSLandlockCfg *cfg)
{
    if (cfg == NULL) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_roots = 16u;
    cfg->max_path_bytes = WUBU_OS_LANDLOCK_PATH_MAX;
    cfg->abi_override = 0;
}

int wubu_os_landlock_validate_config(const WuBuOSLandlockCfg *cfg)
{
    if (cfg == NULL) {
        return WUBU_OS_LANDLOCK_EINVAL;
    }
    if (cfg->max_roots == 0u) {
        return WUBU_OS_LANDLOCK_ECONFIG;
    }
    if (cfg->max_path_bytes == 0u ||
        cfg->max_path_bytes > WUBU_OS_LANDLOCK_PATH_MAX) {
        return WUBU_OS_LANDLOCK_ECONFIG;
    }
    return WUBU_OS_LANDLOCK_OK;
}

int wubu_os_landlock_init(WuBuOSLandlockDomain *domain,
                          const WuBuOSLandlockCfg *cfg)
{
    WuBuOSLandlockCfg resolved;
    int status;

    if (domain == NULL) {
        return WUBU_OS_LANDLOCK_EINVAL;
    }
    memset(domain, 0, sizeof(*domain));
    if (cfg == NULL) {
        wubu_os_landlock_default_config(&resolved);
    } else {
        resolved = *cfg;
    }
    status = wubu_os_landlock_validate_config(&resolved);
    if (status != WUBU_OS_LANDLOCK_OK) {
        return status;
    }
    domain->roots = calloc((size_t)resolved.max_roots,
                           sizeof(*domain->roots));
    if (domain->roots == NULL) {
        return WUBU_OS_LANDLOCK_ENOMEM;
    }
    domain->cfg = resolved;
    domain->root_cap = resolved.max_roots;
    domain->root_count = 0u;
    return WUBU_OS_LANDLOCK_OK;
}

WuBuOSLandlockDomain *wubu_os_landlock_create(const WuBuOSLandlockCfg *cfg)
{
    WuBuOSLandlockDomain *domain = calloc(1u, sizeof(*domain));
    if (domain == NULL) return NULL;
    if (wubu_os_landlock_init(domain, cfg) != WUBU_OS_LANDLOCK_OK) {
        free(domain);
        return NULL;
    }
    return domain;
}

static bool path_has_parent_component(const char *path)
{
    size_t index = 0;

    while (path[index] != '\0') {
        size_t start;
        while (path[index] == '/') {
            index++;
        }
        start = index;
        while (path[index] != '\0' && path[index] != '/') {
            index++;
        }
        if (index - start == 2u && path[start] == '.' &&
            path[start + 1u] == '.') {
            return true;
        }
    }
    return false;
}

int wubu_os_landlock_add_root(WuBuOSLandlockDomain *domain,
                              const char *path, uint32_t access)
{
    size_t length;

    if (domain == NULL || path == NULL || domain->roots == NULL) {
        return WUBU_OS_LANDLOCK_EINVAL;
    }
    if (domain->root_count >= domain->root_cap) {
        return WUBU_OS_LANDLOCK_EFULL;
    }
    if (access == 0u ||
        (access & ~(WUBU_OS_LANDLOCK_ACCESS_READ |
                    WUBU_OS_LANDLOCK_ACCESS_WRITE |
                    WUBU_OS_LANDLOCK_ACCESS_EXECUTE)) != 0u) {
        return WUBU_OS_LANDLOCK_EINVAL;
    }
    length = strlen(path);
    if (length == 0u || length >= (size_t)domain->cfg.max_path_bytes) {
        return WUBU_OS_LANDLOCK_EINVAL;
    }
    if (path[0] != '/' || path_has_parent_component(path)) {
        return WUBU_OS_LANDLOCK_EINVAL;
    }
    memcpy(domain->roots[domain->root_count].path, path, length + 1u);
    domain->roots[domain->root_count].access = access;
    domain->root_count++;
    return WUBU_OS_LANDLOCK_OK;
}

static uint64_t root_access_rights(uint32_t access, uint64_t handled,
                                   bool is_directory)
{
    uint64_t rights = 0;

    if ((access & WUBU_OS_LANDLOCK_ACCESS_READ) != 0u) {
        rights |= LANDLOCK_ACCESS_FS_READ_FILE;
        if (is_directory) {
            rights |= LANDLOCK_ACCESS_FS_READ_DIR;
        }
    }
    if ((access & WUBU_OS_LANDLOCK_ACCESS_WRITE) != 0u) {
        rights |= LANDLOCK_ACCESS_FS_WRITE_FILE |
                  LANDLOCK_ACCESS_FS_TRUNCATE;
        if (is_directory) {
            rights |= LANDLOCK_ACCESS_FS_REMOVE_DIR |
                      LANDLOCK_ACCESS_FS_REMOVE_FILE |
                      LANDLOCK_ACCESS_FS_MAKE_DIR |
                      LANDLOCK_ACCESS_FS_MAKE_REG |
                      LANDLOCK_ACCESS_FS_MAKE_SYM |
                      LANDLOCK_ACCESS_FS_REFER;
        }
    }
    if ((access & WUBU_OS_LANDLOCK_ACCESS_EXECUTE) != 0u) {
        rights |= LANDLOCK_ACCESS_FS_EXECUTE;
    }
    return rights & handled;
}

static uint32_t effective_abi(const WuBuOSLandlockCfg *cfg, bool *supported)
{
    bool kernel_supported = false;
    uint32_t abi;

    if (cfg->abi_override < 0) {
        *supported = false;
        return 0u;
    }
    abi = wubu_os_landlock_query_abi(&kernel_supported);
    if (!kernel_supported) {
        *supported = false;
        return 0u;
    }
    if (cfg->abi_override > 0 && (uint32_t)cfg->abi_override < abi) {
        abi = (uint32_t)cfg->abi_override;
    }
    *supported = true;
    return abi;
}

static void fill_report(WuBuOSLandlockReport *report, bool supported,
                        bool enforced, uint32_t abi, uint64_t handled,
                        uint32_t root_count, int status)
{
    if (report == NULL) {
        return;
    }
    report->supported = supported;
    report->enforced = enforced;
    report->abi = abi;
    report->handled_access_fs = handled;
    report->root_count = root_count;
    report->status = status;
}

int wubu_os_landlock_enforce(WuBuOSLandlockDomain *domain,
                             WuBuOSLandlockReport *report)
{
    struct landlock_ruleset_attr ruleset_attr;
    uint32_t abi;
    uint64_t handled;
    bool supported = false;
    long ruleset_fd;
    long rc;
    uint32_t index;

    if (domain == NULL || domain->roots == NULL) {
        fill_report(report, false, false, 0u, 0u, 0u,
                    WUBU_OS_LANDLOCK_EINVAL);
        return WUBU_OS_LANDLOCK_EINVAL;
    }
    if (domain->enforced) {
        fill_report(report, true, true, domain->abi,
                    domain->handled_access_fs, domain->root_count,
                    WUBU_OS_LANDLOCK_OK);
        return WUBU_OS_LANDLOCK_OK;
    }

    abi = effective_abi(&domain->cfg, &supported);
    if (!supported || abi == 0u) {
        fill_report(report, false, false, 0u, 0u, domain->root_count,
                    WUBU_OS_LANDLOCK_ENOSYS);
        return WUBU_OS_LANDLOCK_ENOSYS;
    }
    handled = fs_rights_for_abi(abi);

    memset(&ruleset_attr, 0, sizeof(ruleset_attr));
    ruleset_attr.handled_access_fs = handled;
    errno = 0;
    ruleset_fd = syscall(SYS_landlock_create_ruleset, &ruleset_attr,
                         sizeof(ruleset_attr), 0u);
    if (ruleset_fd < 0) {
        int status = map_errno(errno, WUBU_OS_LANDLOCK_ECREATE);
        fill_report(report, true, false, abi, handled, domain->root_count,
                    status);
        return status;
    }

    for (index = 0u; index < domain->root_count; index++) {
        const WuBuOSLandlockRoot *root = &domain->roots[index];
        struct landlock_path_beneath_attr path_attr;
        struct stat root_stat;
        uint64_t rights;
        long root_fd;

        errno = 0;
        root_fd = syscall(SYS_openat, AT_FDCWD, root->path,
                          O_PATH | O_CLOEXEC, 0);
        if (root_fd < 0) {
            int status = map_errno(errno, WUBU_OS_LANDLOCK_EOPEN);
            close((int)ruleset_fd);
            fill_report(report, true, false, abi, handled,
                        domain->root_count, status);
            return status;
        }
        if (fstat((int)root_fd, &root_stat) != 0) {
            int status = map_errno(errno, WUBU_OS_LANDLOCK_EOPEN);
            close((int)root_fd);
            close((int)ruleset_fd);
            fill_report(report, true, false, abi, handled,
                        domain->root_count, status);
            return status;
        }
        rights = root_access_rights(root->access, handled,
                                    S_ISDIR(root_stat.st_mode));
        if (rights == 0u) {
            close((int)root_fd);
            close((int)ruleset_fd);
            fill_report(report, true, false, abi, handled,
                        domain->root_count, WUBU_OS_LANDLOCK_EABI);
            return WUBU_OS_LANDLOCK_EABI;
        }
        path_attr.allowed_access = rights;
        path_attr.parent_fd = (int32_t)root_fd;
        errno = 0;
        rc = syscall(SYS_landlock_add_rule, ruleset_fd,
                     LANDLOCK_RULE_PATH_BENEATH, &path_attr, 0u);
        close((int)root_fd);
        if (rc < 0) {
            int status = map_errno(errno, WUBU_OS_LANDLOCK_ERULE);
            close((int)ruleset_fd);
            fill_report(report, true, false, abi, handled,
                        domain->root_count, status);
            return status;
        }
    }

    errno = 0;
    rc = syscall(SYS_prctl, PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
    if (rc < 0) {
        int status = map_errno(errno, WUBU_OS_LANDLOCK_ESYS);
        close((int)ruleset_fd);
        fill_report(report, true, false, abi, handled, domain->root_count,
                    status);
        return status;
    }

    errno = 0;
    rc = syscall(SYS_landlock_restrict_self, ruleset_fd, 0u);
    close((int)ruleset_fd);
    if (rc < 0) {
        int status = map_errno(errno, WUBU_OS_LANDLOCK_ERESTRICT);
        fill_report(report, true, false, abi, handled, domain->root_count,
                    status);
        return status;
    }

    domain->abi = abi;
    domain->handled_access_fs = handled;
    domain->enforced = true;
    fill_report(report, true, true, abi, handled, domain->root_count,
                WUBU_OS_LANDLOCK_OK);
    return WUBU_OS_LANDLOCK_OK;
}

void wubu_os_landlock_destroy(WuBuOSLandlockDomain *domain)
{
    if (domain == NULL) {
        return;
    }
    free(domain->roots);
    free(domain);
}
