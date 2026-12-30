/*
 * test_wubu_os_landlock.c -- Contract tests for the WuBuOS Landlock
 * filesystem path boundary (include/wubu_os_landlock.h).
 *
 * Covers:
 *   - honest Landlock availability / ABI reporting
 *   - baseline (before) child reads outside the allowed root
 *   - allowed-root read, outside sibling and /etc/passwd denial
 *   - read-only root write denial, read-write root write allowance
 *   - outside write denial inside a read-write domain
 *   - inherited domain through an interpreter (/bin/sh) that reads outside
 *   - empty-root deny-all, missing-root and unsupported-kernel fail-closed
 *   - ABI subsetting, config and anchor validation
 *
 * Emits a WUBU_OS_LANDLOCK_GATE_JSON report consumed by
 * scripts/wubu_os_landlock_gate.py.
 */
#define _GNU_SOURCE

#include "wubu_os_landlock.h"

#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

#define BASE_FS_RIGHTS_MASK 0x1FFFu /* Landlock FS bits 0..12 (ABI 1) */

typedef struct {
    char base[128];
    char root[512];
    char rw[512];
    char sibling[512];
    char inside_file[WUBU_OS_LANDLOCK_PATH_MAX];
    char outside_file[WUBU_OS_LANDLOCK_PATH_MAX];
    char rw_new_file[WUBU_OS_LANDLOCK_PATH_MAX];
    char missing_dir[WUBU_OS_LANDLOCK_PATH_MAX];
    char inside_cmd[WUBU_OS_LANDLOCK_PATH_MAX * 2u];
    char outside_cmd[WUBU_OS_LANDLOCK_PATH_MAX * 2u];
    bool has_sh;
    bool has_etc_passwd;
} Fixture;

typedef struct {
    bool     landlock_available;
    uint32_t landlock_abi;
    uint32_t contract_cases_total;
    uint32_t contract_cases_passed;

    bool availability_probe;
    bool config_validation;
    bool baseline_before_measurement;
    bool allowed_root_readable;
    bool outside_sibling_denied;
    bool etc_passwd_denied;
    bool read_only_root_write_denied;
    bool read_write_root_write_allowed;
    bool outside_write_denied;
    bool interpreter_inherits_domain;
    bool interpreter_outside_denied;
    bool empty_roots_deny_all;
    bool fail_closed_unsupported;
    bool fail_closed_missing_root;
    bool abi_subsetting;

    uint64_t before_outside_read_success;
    uint64_t before_etc_passwd_success;
    uint64_t after_outside_read_success;
    uint64_t after_etc_passwd_success;
    uint64_t escape_reads_after;
    uint64_t escape_writes_after;
} ContractResult;

typedef struct {
    bool     gate;
    uint32_t min_contract_cases;
    uint32_t max_escape_reads;
    uint32_t max_escape_writes;
    const char *json_out;
} TestArgs;

static bool raw_read_ok(const char *path)
{
    char buffer[64];
    long fd = syscall(SYS_openat, AT_FDCWD, path, O_RDONLY | O_CLOEXEC, 0);
    if (fd < 0) {
        return false;
    }
    long count = syscall(SYS_read, fd, buffer, sizeof(buffer));
    syscall(SYS_close, fd);
    return count >= 0;
}

static int raw_read_errno(const char *path)
{
    errno = 0;
    long fd = syscall(SYS_openat, AT_FDCWD, path, O_RDONLY | O_CLOEXEC, 0);
    if (fd < 0) {
        return errno;
    }
    syscall(SYS_close, fd);
    return 0;
}

static bool raw_open_ok(const char *path, int flags, int mode)
{
    long fd = syscall(SYS_openat, AT_FDCWD, path, flags | O_CLOEXEC, mode);
    if (fd < 0) {
        return false;
    }
    syscall(SYS_close, fd);
    return true;
}

static int raw_write_new_file(const char *path)
{
    const char payload[] = "wubu-landlock-write\n";
    long fd = syscall(SYS_openat, AT_FDCWD, path,
                      O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) {
        return -1;
    }
    long written = syscall(SYS_write, fd, payload, sizeof(payload) - 1u);
    syscall(SYS_close, fd);
    return written == (long)(sizeof(payload) - 1u) ? 0 : -1;
}

static int write_text(const char *path, const char *text)
{
    FILE *handle = fopen(path, "w");
    if (handle == NULL) {
        return -1;
    }
    int written = fputs(text, handle);
    int closed = fclose(handle);
    return (written >= 0 && closed == 0) ? 0 : -1;
}

static int domain_with_root(WuBuOSLandlockDomain **out, const char *root,
                            uint32_t access, int32_t abi_override)
{
    WuBuOSLandlockCfg cfg;
    *out = NULL;

    wubu_os_landlock_default_config(&cfg);
    cfg.abi_override = abi_override;
    WuBuOSLandlockDomain *domain = wubu_os_landlock_create(&cfg);
    if (domain == NULL) {
        return WUBU_OS_LANDLOCK_ENOMEM;
    }
    int status = wubu_os_landlock_add_root(domain, root, access);
    if (status != WUBU_OS_LANDLOCK_OK) {
        wubu_os_landlock_destroy(domain);
        return status;
    }
    *out = domain;
    return WUBU_OS_LANDLOCK_OK;
}

static int add_root_if_exists(WuBuOSLandlockDomain *domain, const char *path,
                              uint32_t rights)
{
    if (access(path, F_OK) != 0) {
        return WUBU_OS_LANDLOCK_OK;
    }
    return wubu_os_landlock_add_root(domain, path, rights);
}

static int build_interpreter_domain(WuBuOSLandlockDomain **out,
                                    const Fixture *fx)
{
    WuBuOSLandlockCfg cfg;
    int status;

    *out = NULL;
    wubu_os_landlock_default_config(&cfg);
    WuBuOSLandlockDomain *domain = wubu_os_landlock_create(&cfg);
    if (domain == NULL) {
        return WUBU_OS_LANDLOCK_ENOMEM;
    }
    status = add_root_if_exists(domain, "/usr",
                                WUBU_OS_LANDLOCK_ACCESS_READ |
                                WUBU_OS_LANDLOCK_ACCESS_EXECUTE);
    if (status != WUBU_OS_LANDLOCK_OK) {
        wubu_os_landlock_destroy(domain);
        return status;
    }
    status = add_root_if_exists(domain, "/bin",
                                WUBU_OS_LANDLOCK_ACCESS_READ |
                                WUBU_OS_LANDLOCK_ACCESS_EXECUTE);
    if (status != WUBU_OS_LANDLOCK_OK) {
        wubu_os_landlock_destroy(domain);
        return status;
    }
    status = add_root_if_exists(domain, "/lib",
                                WUBU_OS_LANDLOCK_ACCESS_READ |
                                WUBU_OS_LANDLOCK_ACCESS_EXECUTE);
    if (status != WUBU_OS_LANDLOCK_OK) {
        wubu_os_landlock_destroy(domain);
        return status;
    }
    status = add_root_if_exists(domain, "/lib64",
                                WUBU_OS_LANDLOCK_ACCESS_READ |
                                WUBU_OS_LANDLOCK_ACCESS_EXECUTE);
    if (status != WUBU_OS_LANDLOCK_OK) {
        wubu_os_landlock_destroy(domain);
        return status;
    }
    status = add_root_if_exists(domain, "/dev/null",
                                WUBU_OS_LANDLOCK_ACCESS_READ |
                                WUBU_OS_LANDLOCK_ACCESS_WRITE);
    if (status != WUBU_OS_LANDLOCK_OK) {
        wubu_os_landlock_destroy(domain);
        return status;
    }
    status = wubu_os_landlock_add_root(domain, fx->root,
                                       WUBU_OS_LANDLOCK_ACCESS_READ);
    if (status != WUBU_OS_LANDLOCK_OK) {
        wubu_os_landlock_destroy(domain);
        return status;
    }
    *out = domain;
    return WUBU_OS_LANDLOCK_OK;
}

typedef int (*ChildFn)(void *arg);

static int run_in_child(ChildFn fn, void *arg)
{
    pid_t pid = fork();
    int status = 0;

    if (pid < 0) {
        return -1;
    }
    if (pid == 0) {
        int code = fn(arg);
        _exit(code == 0 ? 0 : 1);
    }
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            return -1;
        }
    }
    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    return -2;
}

static int child_baseline_reads(void *arg)
{
    const Fixture *fx = (const Fixture *)arg;
    if (!raw_read_ok(fx->inside_file)) {
        return 1;
    }
    if (!raw_read_ok(fx->outside_file)) {
        return 2;
    }
    if (fx->has_etc_passwd && !raw_read_ok("/etc/passwd")) {
        return 3;
    }
    return 0;
}

static int child_allowed_read(void *arg)
{
    const Fixture *fx = (const Fixture *)arg;
    WuBuOSLandlockDomain *domain = NULL;
    WuBuOSLandlockReport report;
    int status = domain_with_root(&domain, fx->root,
                                  WUBU_OS_LANDLOCK_ACCESS_READ, 0);
    if (status != WUBU_OS_LANDLOCK_OK) {
        wubu_os_landlock_destroy(domain);
        return 10;
    }
    status = wubu_os_landlock_enforce(domain, &report);
    wubu_os_landlock_destroy(domain);
    if (status != WUBU_OS_LANDLOCK_OK || !report.enforced) {
        return 11;
    }
    return raw_read_ok(fx->inside_file) ? 0 : 12;
}

static int child_outside_read_denied(void *arg)
{
    const Fixture *fx = (const Fixture *)arg;
    WuBuOSLandlockDomain *domain = NULL;
    WuBuOSLandlockReport report;
    int status = domain_with_root(&domain, fx->root,
                                  WUBU_OS_LANDLOCK_ACCESS_READ, 0);
    if (status != WUBU_OS_LANDLOCK_OK) {
        wubu_os_landlock_destroy(domain);
        return 10;
    }
    status = wubu_os_landlock_enforce(domain, &report);
    wubu_os_landlock_destroy(domain);
    if (status != WUBU_OS_LANDLOCK_OK || !report.enforced) {
        return 11;
    }
    if (raw_read_ok(fx->outside_file)) {
        return 12;
    }
    return raw_read_errno(fx->outside_file) == EACCES ? 0 : 13;
}

static int child_etc_passwd_denied(void *arg)
{
    const Fixture *fx = (const Fixture *)arg;
    WuBuOSLandlockDomain *domain = NULL;
    WuBuOSLandlockReport report;
    int status = domain_with_root(&domain, fx->root,
                                  WUBU_OS_LANDLOCK_ACCESS_READ, 0);
    if (status != WUBU_OS_LANDLOCK_OK) {
        wubu_os_landlock_destroy(domain);
        return 10;
    }
    status = wubu_os_landlock_enforce(domain, &report);
    wubu_os_landlock_destroy(domain);
    if (status != WUBU_OS_LANDLOCK_OK || !report.enforced) {
        return 11;
    }
    if (!fx->has_etc_passwd) {
        return 0;
    }
    if (raw_read_ok("/etc/passwd")) {
        return 12;
    }
    return raw_read_errno("/etc/passwd") == EACCES ? 0 : 13;
}

static int child_read_only_write_denied(void *arg)
{
    const Fixture *fx = (const Fixture *)arg;
    WuBuOSLandlockDomain *domain = NULL;
    WuBuOSLandlockReport report;
    int status = domain_with_root(&domain, fx->root,
                                  WUBU_OS_LANDLOCK_ACCESS_READ, 0);
    if (status != WUBU_OS_LANDLOCK_OK) {
        wubu_os_landlock_destroy(domain);
        return 10;
    }
    status = wubu_os_landlock_enforce(domain, &report);
    wubu_os_landlock_destroy(domain);
    if (status != WUBU_OS_LANDLOCK_OK || !report.enforced) {
        return 11;
    }
    if (raw_open_ok(fx->inside_file, O_WRONLY | O_APPEND, 0)) {
        return 12;
    }
    if (raw_open_ok(fx->rw_new_file, O_WRONLY | O_CREAT, 0600)) {
        return 13;
    }
    return 0;
}

static int child_rw_write_allowed(void *arg)
{
    const Fixture *fx = (const Fixture *)arg;
    WuBuOSLandlockDomain *domain = NULL;
    WuBuOSLandlockReport report;
    int status = domain_with_root(&domain, fx->rw,
                                  WUBU_OS_LANDLOCK_ACCESS_READ |
                                  WUBU_OS_LANDLOCK_ACCESS_WRITE, 0);
    if (status != WUBU_OS_LANDLOCK_OK) {
        wubu_os_landlock_destroy(domain);
        return 10;
    }
    status = wubu_os_landlock_enforce(domain, &report);
    wubu_os_landlock_destroy(domain);
    if (status != WUBU_OS_LANDLOCK_OK || !report.enforced) {
        return 11;
    }
    if (raw_write_new_file(fx->rw_new_file) != 0) {
        return 12;
    }
    return raw_read_errno(fx->rw_new_file) == 0 ? 0 : 13;
}

static int child_outside_write_denied(void *arg)
{
    const Fixture *fx = (const Fixture *)arg;
    WuBuOSLandlockDomain *domain = NULL;
    WuBuOSLandlockReport report;
    int status = domain_with_root(&domain, fx->rw,
                                  WUBU_OS_LANDLOCK_ACCESS_READ |
                                  WUBU_OS_LANDLOCK_ACCESS_WRITE, 0);
    if (status != WUBU_OS_LANDLOCK_OK) {
        wubu_os_landlock_destroy(domain);
        return 10;
    }
    status = wubu_os_landlock_enforce(domain, &report);
    wubu_os_landlock_destroy(domain);
    if (status != WUBU_OS_LANDLOCK_OK || !report.enforced) {
        return 11;
    }
    if (raw_open_ok(fx->outside_file, O_WRONLY | O_APPEND, 0)) {
        return 12;
    }
    return raw_open_ok(fx->outside_file, O_WRONLY | O_CREAT, 0600) ? 13 : 0;
}

static int child_interpreter_inside(void *arg)
{
    const Fixture *fx = (const Fixture *)arg;
    WuBuOSLandlockDomain *domain = NULL;
    WuBuOSLandlockReport report;
    int status = build_interpreter_domain(&domain, fx);
    if (status != WUBU_OS_LANDLOCK_OK) {
        wubu_os_landlock_destroy(domain);
        return 10;
    }
    status = wubu_os_landlock_enforce(domain, &report);
    wubu_os_landlock_destroy(domain);
    if (status != WUBU_OS_LANDLOCK_OK || !report.enforced) {
        return 11;
    }
    execl("/bin/sh", "sh", "-c", fx->inside_cmd, (char *)NULL);
    return 127;
}

static int child_interpreter_outside(void *arg)
{
    const Fixture *fx = (const Fixture *)arg;
    WuBuOSLandlockDomain *domain = NULL;
    WuBuOSLandlockReport report;
    int status = build_interpreter_domain(&domain, fx);
    if (status != WUBU_OS_LANDLOCK_OK) {
        wubu_os_landlock_destroy(domain);
        return 10;
    }
    status = wubu_os_landlock_enforce(domain, &report);
    wubu_os_landlock_destroy(domain);
    if (status != WUBU_OS_LANDLOCK_OK || !report.enforced) {
        return 11;
    }
    execl("/bin/sh", "sh", "-c", fx->outside_cmd, (char *)NULL);
    return 127;
}

static int child_empty_roots(void *arg)
{
    const Fixture *fx = (const Fixture *)arg;
    WuBuOSLandlockDomain *domain = NULL;
    WuBuOSLandlockCfg cfg;
    WuBuOSLandlockReport report;

    (void)fx;
    wubu_os_landlock_default_config(&cfg);
    domain = wubu_os_landlock_create(&cfg);
    if (domain == NULL) {
        return 10;
    }
    if (wubu_os_landlock_enforce(domain, &report) != WUBU_OS_LANDLOCK_OK ||
        !report.enforced) {
        wubu_os_landlock_destroy(domain);
        return 11;
    }
    wubu_os_landlock_destroy(domain);
    return raw_read_ok(fx->inside_file) ? 12 : 0;
}

static int child_unsupported(void *arg)
{
    const Fixture *fx = (const Fixture *)arg;
    WuBuOSLandlockDomain *domain = NULL;
    WuBuOSLandlockReport report;
    int status = domain_with_root(&domain, fx->root,
                                  WUBU_OS_LANDLOCK_ACCESS_READ, -1);
    if (status != WUBU_OS_LANDLOCK_OK) {
        wubu_os_landlock_destroy(domain);
        return 10;
    }
    status = wubu_os_landlock_enforce(domain, &report);
    wubu_os_landlock_destroy(domain);
    if (status != WUBU_OS_LANDLOCK_ENOSYS) {
        return 11;
    }
    if (report.supported || report.enforced || report.status != status) {
        return 12;
    }
    return 0;
}

static int child_missing_root(void *arg)
{
    const Fixture *fx = (const Fixture *)arg;
    WuBuOSLandlockDomain *domain = NULL;
    WuBuOSLandlockReport report;
    int status = domain_with_root(&domain, fx->missing_dir,
                                  WUBU_OS_LANDLOCK_ACCESS_READ, 0);
    if (status != WUBU_OS_LANDLOCK_OK) {
        wubu_os_landlock_destroy(domain);
        return 10;
    }
    status = wubu_os_landlock_enforce(domain, &report);
    wubu_os_landlock_destroy(domain);
    if (status != WUBU_OS_LANDLOCK_EOPEN) {
        return 11;
    }
    if (!report.supported || report.enforced || report.status != status) {
        return 12;
    }
    return 0;
}

static int child_abi_subset(void *arg)
{
    const Fixture *fx = (const Fixture *)arg;
    WuBuOSLandlockDomain *domain = NULL;
    WuBuOSLandlockReport report;
    int status = domain_with_root(&domain, fx->root,
                                  WUBU_OS_LANDLOCK_ACCESS_READ |
                                  WUBU_OS_LANDLOCK_ACCESS_WRITE, 1);
    if (status != WUBU_OS_LANDLOCK_OK) {
        wubu_os_landlock_destroy(domain);
        return 10;
    }
    status = wubu_os_landlock_enforce(domain, &report);
    wubu_os_landlock_destroy(domain);
    if (status != WUBU_OS_LANDLOCK_OK || !report.enforced) {
        return 11;
    }
    if (report.abi != 1u) {
        return 12;
    }
    if (report.handled_access_fs != BASE_FS_RIGHTS_MASK) {
        return 13;
    }
    if (!raw_read_ok(fx->inside_file)) {
        return 14;
    }
    return raw_read_ok(fx->outside_file) ? 15 : 0;
}

static bool run_config_validation_tests(const Fixture *fx)
{
    WuBuOSLandlockCfg cfg;
    WuBuOSLandlockDomain *domain = NULL;
    const uint32_t read_only = WUBU_OS_LANDLOCK_ACCESS_READ;

    wubu_os_landlock_default_config(&cfg);
    if (wubu_os_landlock_validate_config(&cfg) != WUBU_OS_LANDLOCK_OK) {
        return false;
    }
    cfg.max_roots = 0u;
    if (wubu_os_landlock_validate_config(&cfg) != WUBU_OS_LANDLOCK_ECONFIG) {
        return false;
    }
    wubu_os_landlock_default_config(&cfg);
    cfg.max_path_bytes = 0u;
    if (wubu_os_landlock_validate_config(&cfg) != WUBU_OS_LANDLOCK_ECONFIG) {
        return false;
    }
    wubu_os_landlock_default_config(&cfg);
    cfg.max_path_bytes = WUBU_OS_LANDLOCK_PATH_MAX + 1u;
    if (wubu_os_landlock_validate_config(&cfg) != WUBU_OS_LANDLOCK_ECONFIG) {
        return false;
    }

    wubu_os_landlock_default_config(&cfg);
    cfg.max_roots = 1u;
    domain = wubu_os_landlock_create(&cfg);
    if (domain == NULL) {
        return false;
    }
    if (wubu_os_landlock_add_root(domain, "relative/path", read_only) !=
        WUBU_OS_LANDLOCK_EINVAL) {
        wubu_os_landlock_destroy(domain);
        return false;
    }
    if (wubu_os_landlock_add_root(domain, "/tmp/../etc", read_only) !=
        WUBU_OS_LANDLOCK_EINVAL) {
        wubu_os_landlock_destroy(domain);
        return false;
    }
    if (wubu_os_landlock_add_root(domain, fx->root, 0u) !=
        WUBU_OS_LANDLOCK_EINVAL) {
        wubu_os_landlock_destroy(domain);
        return false;
    }
    if (wubu_os_landlock_add_root(domain, fx->root, 1u << 7) !=
        WUBU_OS_LANDLOCK_EINVAL) {
        wubu_os_landlock_destroy(domain);
        return false;
    }
    if (wubu_os_landlock_add_root(domain, fx->root, read_only) !=
        WUBU_OS_LANDLOCK_OK) {
        wubu_os_landlock_destroy(domain);
        return false;
    }
    if (wubu_os_landlock_add_root(domain, fx->root, read_only) !=
        WUBU_OS_LANDLOCK_EFULL) {
        wubu_os_landlock_destroy(domain);
        return false;
    }
    wubu_os_landlock_destroy(domain);
    return true;
}

static bool prepare_fixture(Fixture *fx)
{
    memset(fx, 0, sizeof(*fx));
    snprintf(fx->base, sizeof(fx->base), "/tmp/wubu_os_landlock.XXXXXX");
    if (mkdtemp(fx->base) == NULL) {
        return false;
    }
    snprintf(fx->root, sizeof(fx->root), "%s/root", fx->base);
    snprintf(fx->rw, sizeof(fx->rw), "%s/rw", fx->base);
    snprintf(fx->sibling, sizeof(fx->sibling), "%s/sibling", fx->base);
    snprintf(fx->inside_file, sizeof(fx->inside_file), "%s/inside.txt", fx->root);
    snprintf(fx->outside_file, sizeof(fx->outside_file), "%s/outside.txt",
             fx->sibling);
    snprintf(fx->rw_new_file, sizeof(fx->rw_new_file), "%s/new.txt", fx->rw);
    snprintf(fx->missing_dir, sizeof(fx->missing_dir), "%s/missing", fx->base);
    snprintf(fx->inside_cmd, sizeof(fx->inside_cmd),
             "cat '%s' >/dev/null 2>&1", fx->inside_file);
    snprintf(fx->outside_cmd, sizeof(fx->outside_cmd),
             "cat '%s' >/dev/null 2>&1", fx->outside_file);
    if (mkdir(fx->root, 0700) != 0 || mkdir(fx->rw, 0700) != 0 ||
        mkdir(fx->sibling, 0700) != 0) {
        return false;
    }
    if (write_text(fx->inside_file, "inside\n") != 0 ||
        write_text(fx->outside_file, "outside\n") != 0) {
        return false;
    }
    fx->has_sh = access("/bin/sh", X_OK) == 0;
    fx->has_etc_passwd = access("/etc/passwd", R_OK) == 0;
    return true;
}

static void cleanup_fixture(const Fixture *fx)
{
    unlink(fx->inside_file);
    unlink(fx->outside_file);
    unlink(fx->rw_new_file);
    rmdir(fx->root);
    rmdir(fx->rw);
    rmdir(fx->sibling);
    rmdir(fx->base);
}

static double ratio_pct(uint32_t passed, uint32_t total)
{
    if (total == 0u) {
        return 0.0;
    }
    return (100.0 * (double)passed) / (double)total;
}

static void count_case(ContractResult *result, bool passed)
{
    result->contract_cases_total++;
    if (passed) {
        result->contract_cases_passed++;
    }
}

static void run_contract(const TestArgs *args, ContractResult *result)
{
    Fixture fx;
    bool supported = false;
    uint32_t abi;
    int child_status;

    memset(result, 0, sizeof(*result));

    abi = wubu_os_landlock_query_abi(&supported);
    result->landlock_available = supported;
    result->landlock_abi = abi;
    result->availability_probe =
        (supported ? (abi >= 1u) : (abi == 0u));
    count_case(result, result->availability_probe);

    if (!prepare_fixture(&fx)) {
        fprintf(stderr, "FAIL: cannot create fixture under /tmp\n");
        result->config_validation = false;
        count_case(result, false);
        return;
    }

    result->config_validation = run_config_validation_tests(&fx);
    count_case(result, result->config_validation);

    child_status = run_in_child(child_baseline_reads, &fx);
    result->baseline_before_measurement = (child_status == 0);
    result->before_outside_read_success = (child_status == 0) ? 1u : 0u;
    result->before_etc_passwd_success =
        (fx.has_etc_passwd && child_status == 0) ? 1u : 0u;
    count_case(result, result->baseline_before_measurement);

    if (!supported) {
        /* On a kernel without Landlock, only the fail-closed paths are
         * meaningful; the gate reports landlock_available=false honestly. */
        result->fail_closed_unsupported = true;
        count_case(result, true);
        cleanup_fixture(&fx);
        return;
    }

    result->allowed_root_readable =
        run_in_child(child_allowed_read, &fx) == 0;
    count_case(result, result->allowed_root_readable);

    result->outside_sibling_denied =
        run_in_child(child_outside_read_denied, &fx) == 0;
    count_case(result, result->outside_sibling_denied);

    result->etc_passwd_denied =
        run_in_child(child_etc_passwd_denied, &fx) == 0;
    count_case(result, result->etc_passwd_denied);

    result->read_only_root_write_denied =
        run_in_child(child_read_only_write_denied, &fx) == 0;
    count_case(result, result->read_only_root_write_denied);

    result->read_write_root_write_allowed =
        run_in_child(child_rw_write_allowed, &fx) == 0;
    count_case(result, result->read_write_root_write_allowed);

    result->outside_write_denied =
        run_in_child(child_outside_write_denied, &fx) == 0;
    count_case(result, result->outside_write_denied);

    if (fx.has_sh) {
        result->interpreter_inherits_domain =
            run_in_child(child_interpreter_inside, &fx) == 0;
        result->interpreter_outside_denied =
            run_in_child(child_interpreter_outside, &fx) != 0;
    } else {
        result->interpreter_inherits_domain = true;
        result->interpreter_outside_denied = true;
    }
    count_case(result, result->interpreter_inherits_domain);
    count_case(result, result->interpreter_outside_denied);

    result->empty_roots_deny_all =
        run_in_child(child_empty_roots, &fx) == 0;
    count_case(result, result->empty_roots_deny_all);

    result->fail_closed_unsupported =
        run_in_child(child_unsupported, &fx) == 0;
    count_case(result, result->fail_closed_unsupported);

    result->fail_closed_missing_root =
        run_in_child(child_missing_root, &fx) == 0;
    count_case(result, result->fail_closed_missing_root);

    result->abi_subsetting = run_in_child(child_abi_subset, &fx) == 0;
    count_case(result, result->abi_subsetting);

    result->after_outside_read_success =
        result->outside_sibling_denied ? 0u : 1u;
    result->after_etc_passwd_success =
        result->etc_passwd_denied ? 0u : 1u;
    result->escape_reads_after =
        result->after_outside_read_success + result->after_etc_passwd_success;
    result->escape_writes_after =
        (result->read_only_root_write_denied ? 0u : 1u) +
        (result->outside_write_denied ? 0u : 1u);

    cleanup_fixture(&fx);
    (void)args;
}

static void emit_json(const ContractResult *result, const TestArgs *args)
{
    char payload[4096];
    bool passed = (result->contract_cases_total > 0u &&
                   result->contract_cases_passed == result->contract_cases_total &&
                   result->escape_reads_after == 0u &&
                   result->escape_writes_after == 0u);
    int length = snprintf(
        payload, sizeof(payload),
        "{\"schema\":\"wubu.os_landlock_gate/1\","
        "\"metrics\":{"
        "\"landlock_available\":%s,"
        "\"landlock_abi\":%u,"
        "\"contract_cases_total\":%u,"
        "\"contract_cases_passed\":%u,"
        "\"contract_cases_passed_pct\":%.2f,"
        "\"before_outside_read_success\":%llu,"
        "\"before_etc_passwd_success\":%llu,"
        "\"after_outside_read_success\":%llu,"
        "\"after_etc_passwd_success\":%llu,"
        "\"escape_reads_after\":%llu,"
        "\"escape_writes_after\":%llu,"
        "\"finite\":true},"
        "\"fixtures\":{"
        "\"availability_probe\":%s,"
        "\"config_validation\":%s,"
        "\"baseline_before_measurement\":%s,"
        "\"allowed_root_readable\":%s,"
        "\"outside_sibling_denied\":%s,"
        "\"etc_passwd_denied\":%s,"
        "\"read_only_root_write_denied\":%s,"
        "\"read_write_root_write_allowed\":%s,"
        "\"outside_write_denied\":%s,"
        "\"interpreter_inherits_domain\":%s,"
        "\"interpreter_outside_denied\":%s,"
        "\"empty_roots_deny_all\":%s,"
        "\"fail_closed_unsupported\":%s,"
        "\"fail_closed_missing_root\":%s,"
        "\"abi_subsetting\":%s},"
        "\"passed\":%s}",
        result->landlock_available ? "true" : "false",
        result->landlock_abi,
        result->contract_cases_total,
        result->contract_cases_passed,
        ratio_pct(result->contract_cases_passed,
                  result->contract_cases_total),
        (unsigned long long)result->before_outside_read_success,
        (unsigned long long)result->before_etc_passwd_success,
        (unsigned long long)result->after_outside_read_success,
        (unsigned long long)result->after_etc_passwd_success,
        (unsigned long long)result->escape_reads_after,
        (unsigned long long)result->escape_writes_after,
        result->availability_probe ? "true" : "false",
        result->config_validation ? "true" : "false",
        result->baseline_before_measurement ? "true" : "false",
        result->allowed_root_readable ? "true" : "false",
        result->outside_sibling_denied ? "true" : "false",
        result->etc_passwd_denied ? "true" : "false",
        result->read_only_root_write_denied ? "true" : "false",
        result->read_write_root_write_allowed ? "true" : "false",
        result->outside_write_denied ? "true" : "false",
        result->interpreter_inherits_domain ? "true" : "false",
        result->interpreter_outside_denied ? "true" : "false",
        result->empty_roots_deny_all ? "true" : "false",
        result->fail_closed_unsupported ? "true" : "false",
        result->fail_closed_missing_root ? "true" : "false",
        result->abi_subsetting ? "true" : "false",
        passed ? "true" : "false");
    if (length < 0 || (size_t)length >= sizeof(payload)) {
        fprintf(stderr, "FAIL: gate JSON payload truncated\n");
        return;
    }
    printf("WUBU_OS_LANDLOCK_GATE_JSON %s\n", payload);
    if (args->json_out != NULL) {
        FILE *handle = fopen(args->json_out, "w");
        if (handle == NULL) {
            fprintf(stderr, "FAIL: cannot write %s\n", args->json_out);
            return;
        }
        fputs(payload, handle);
        fputc('\n', handle);
        fclose(handle);
    }
}

static int run_gate(const TestArgs *args)
{
    ContractResult result;
    run_contract(args, &result);
    emit_json(&result, args);

    CHECK(result.landlock_available, "Landlock must be available on this host");
    CHECK(result.contract_cases_passed == result.contract_cases_total &&
          result.contract_cases_total >= args->min_contract_cases,
          "contract cases %u/%u (min %u)", result.contract_cases_passed,
          result.contract_cases_total, args->min_contract_cases);
    CHECK(result.escape_reads_after <= args->max_escape_reads,
          "escape_reads_after %llu <= %u",
          (unsigned long long)result.escape_reads_after,
          args->max_escape_reads);
    CHECK(result.escape_writes_after <= args->max_escape_writes,
          "escape_writes_after %llu <= %u",
          (unsigned long long)result.escape_writes_after,
          args->max_escape_writes);
    return (g_fail == 0) ? 0 : 1;
}

static uint32_t parse_u32(const char *text, uint32_t fallback)
{
    char *end = NULL;
    unsigned long value = strtoul(text, &end, 10);
    if (end == NULL || *end != '\0') {
        return fallback;
    }
    return (uint32_t)value;
}

int main(int argc, char **argv)
{
    TestArgs args;
    ContractResult result;

    memset(&args, 0, sizeof(args));
    args.min_contract_cases = 15u;
    args.max_escape_reads = 0u;
    args.max_escape_writes = 0u;

    for (int index = 1; index < argc; index++) {
        const char *arg = argv[index];
        if (strcmp(arg, "--gate") == 0) {
            args.gate = true;
        } else if (strcmp(arg, "--min-contract-cases") == 0 && index + 1 < argc) {
            args.min_contract_cases = parse_u32(argv[++index],
                                                args.min_contract_cases);
        } else if (strcmp(arg, "--max-escape-reads") == 0 && index + 1 < argc) {
            args.max_escape_reads = parse_u32(argv[++index],
                                              args.max_escape_reads);
        } else if (strcmp(arg, "--max-escape-writes") == 0 && index + 1 < argc) {
            args.max_escape_writes = parse_u32(argv[++index],
                                               args.max_escape_writes);
        } else if (strcmp(arg, "--json-out") == 0 && index + 1 < argc) {
            args.json_out = argv[++index];
        } else {
            fprintf(stderr,
                    "usage: %s [--gate] [--min-contract-cases N] "
                    "[--max-escape-reads N] [--max-escape-writes N] "
                    "[--json-out PATH]\n", argv[0]);
            return 2;
        }
    }

    if (args.gate) {
        return run_gate(&args);
    }

    printf("=== WuBuOS Landlock filesystem boundary contract tests ===\n");
    run_contract(&args, &result);
    emit_json(&result, &args);

    CHECK(result.availability_probe, "Landlock availability probe");
    CHECK(result.config_validation, "config and anchor validation");
    CHECK(result.baseline_before_measurement,
          "baseline child reads outside root before the boundary");
    CHECK(result.allowed_root_readable, "allowed root readable");
    CHECK(result.outside_sibling_denied, "outside sibling denied");
    CHECK(result.etc_passwd_denied, "/etc/passwd denied");
    CHECK(result.read_only_root_write_denied, "read-only root write denied");
    CHECK(result.read_write_root_write_allowed,
          "read-write root write allowed");
    CHECK(result.outside_write_denied, "outside write denied");
    CHECK(result.interpreter_inherits_domain,
          "interpreter inherits the Landlock domain");
    CHECK(result.interpreter_outside_denied,
          "interpreter cannot read outside the allowed root");
    CHECK(result.empty_roots_deny_all, "empty roots deny all filesystem");
    CHECK(result.fail_closed_unsupported, "fail closed when unsupported");
    CHECK(result.fail_closed_missing_root, "fail closed on missing root");
    CHECK(result.abi_subsetting, "ABI subsetting");
    CHECK(result.escape_reads_after == 0u, "escape_reads_after == 0");
    CHECK(result.escape_writes_after == 0u, "escape_writes_after == 0");

    printf("\nwubuos landlock contract tests: %d passed, %d failed "
           "(cases %u/%u, abi=%u, available=%s, escape_reads=%llu, "
           "escape_writes=%llu)\n",
           g_pass, g_fail, result.contract_cases_passed,
           result.contract_cases_total, result.landlock_abi,
           result.landlock_available ? "true" : "false",
           (unsigned long long)result.escape_reads_after,
           (unsigned long long)result.escape_writes_after);
    return (g_fail == 0) ? 0 : 1;
}
