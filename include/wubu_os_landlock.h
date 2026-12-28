/*
 * wubu_os_landlock.h -- Kernel-enforced filesystem path boundary for WuBuOS.
 *
 * Builds an unprivileged Landlock ruleset from caller-supplied anchors,
 * allows read (and optionally read-write/execute) under those anchors, and
 * denies the rest of the filesystem.  The domain is installed on the calling
 * thread before exec so every descendant inherits it from the kernel LSM.
 *
 * All anchors, access rights and capacities come from
 * WuBuOSLandlockCfg / wubu_os_landlock_add_root(); nothing is compiled in.
 * If the running kernel does not support Landlock, enforce fails closed and
 * the report says so honestly.
 *
 * This lane is the kernel filesystem path surface only.  It does not
 * reimplement the userspace anchored fd walk, the seccomp-BPF syscall
 * surface, umask, cwd confinement or process-group signal confinement.
 */
#ifndef WUBU_OS_LANDLOCK_H
#define WUBU_OS_LANDLOCK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes (negative, disjoint from kernel errno values). */
#define WUBU_OS_LANDLOCK_OK        0
#define WUBU_OS_LANDLOCK_EINVAL   (-1)
#define WUBU_OS_LANDLOCK_ENOMEM   (-2)
#define WUBU_OS_LANDLOCK_ENOSYS   (-3)  /* Landlock not available on kernel   */
#define WUBU_OS_LANDLOCK_EABI     (-4)  /* requested rights need newer ABI    */
#define WUBU_OS_LANDLOCK_EOPEN    (-5)  /* anchor path could not be opened    */
#define WUBU_OS_LANDLOCK_ERULE    (-6)  /* landlock_add_rule failed           */
#define WUBU_OS_LANDLOCK_ECREATE  (-7)  /* landlock_create_ruleset failed     */
#define WUBU_OS_LANDLOCK_ERESTRICT (-8) /* landlock_restrict_self failed      */
#define WUBU_OS_LANDLOCK_ECONFIG  (-9)
#define WUBU_OS_LANDLOCK_EFULL    (-10)
#define WUBU_OS_LANDLOCK_ESYS     (-11) /* other kernel failure               */

#define WUBU_OS_LANDLOCK_PATH_MAX 1024u

/* Per-anchor access rights. */
#define WUBU_OS_LANDLOCK_ACCESS_READ    (1u << 0)
#define WUBU_OS_LANDLOCK_ACCESS_WRITE   (1u << 1)
#define WUBU_OS_LANDLOCK_ACCESS_EXECUTE (1u << 2)

typedef struct {
    uint32_t max_roots;      /* capacity of the caller-supplied anchor list    */
    uint32_t max_path_bytes; /* longest accepted anchor path (1..PATH_MAX)     */
    int32_t  abi_override;   /* 0 = query kernel; <0 = simulate unsupported;   */
                             /* >0 = cap effective ABI for older-kernel tests  */
} WuBuOSLandlockCfg;

typedef struct {
    char     path[WUBU_OS_LANDLOCK_PATH_MAX];
    uint32_t access;         /* bitmask of WUBU_OS_LANDLOCK_ACCESS_*           */
} WuBuOSLandlockRoot;

typedef struct {
    bool     supported;      /* kernel Landlock LSM answered the ABI query     */
    bool     enforced;       /* domain is active on the calling thread         */
    uint32_t abi;            /* effective Landlock ABI (0 when unsupported)    */
    uint64_t handled_access_fs; /* filesystem rights denied by default         */
    uint32_t root_count;     /* anchors actually attached to the ruleset       */
    int      status;         /* WUBU_OS_LANDLOCK_* (OK on success)             */
} WuBuOSLandlockReport;

typedef struct {
    WuBuOSLandlockCfg   cfg;
    WuBuOSLandlockRoot *roots;
    uint32_t            root_count;
    uint32_t            root_cap;
    uint32_t            abi;
    uint64_t            handled_access_fs;
    bool                enforced;
} WuBuOSLandlockDomain;

/* Probe the running kernel.  Returns the Landlock ABI (>= 1) and sets
 * *supported = true, or returns 0 with *supported = false when Landlock is
 * disabled or the kernel is too old.  Never aborts. */
uint32_t wubu_os_landlock_query_abi(bool *supported);

void wubu_os_landlock_default_config(WuBuOSLandlockCfg *cfg);
int  wubu_os_landlock_validate_config(const WuBuOSLandlockCfg *cfg);

int  wubu_os_landlock_init(WuBuOSLandlockDomain *domain,
                           const WuBuOSLandlockCfg *cfg);

/* Add one absolute anchor path.  access is a non-zero bitmask of
 * WUBU_OS_LANDLOCK_ACCESS_READ / _WRITE / _EXECUTE. */
int  wubu_os_landlock_add_root(WuBuOSLandlockDomain *domain,
                               const char *path, uint32_t access);

/* Build the ruleset, attach every anchor, set no_new_privs and install the
 * Landlock domain on the calling thread.  Returns OK only when the kernel
 * domain is active.  Any failure (including Landlock being unsupported)
 * returns a non-zero status with report->enforced == false, and the caller
 * must refuse to exec (fail closed). */
int  wubu_os_landlock_enforce(WuBuOSLandlockDomain *domain,
                              WuBuOSLandlockReport *report);

void wubu_os_landlock_destroy(WuBuOSLandlockDomain *domain);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_LANDLOCK_H */