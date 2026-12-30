/*
 * wubu_os_seccomp.h -- Kernel-enforced syscall boundary for WuBuOS children.
 *
 * A WuBuOS child process must not inherit a fully unrestricted syscall
 * surface.  This module compiles a caller-configured, default-deny seccomp-BPF
 * program and installs it in a child before exec (PR_SET_NO_NEW_PRIVS plus
 * SECCOMP_SET_MODE_FILTER).  The filter is inherited by every descendant and
 * cannot be removed once installed.
 *
 * Policy is entirely caller supplied through WuBuOSSeccompCfg and the
 * allow/deny entry helpers.  The named FILE / PROCESS / IO groups are an
 * opt-in baseline of ordinary syscalls; the named DANGEROUS group denies
 * ptrace, process_vm_readv/writev, bpf, mount/umount, namespace creation and
 * setns, and io_uring.  Deny entries take precedence over allow entries.
 *
 * seccomp-bpf is not a complete sandbox: it filters syscall numbers and
 * scalar arguments only (no pointer inspection, no filesystem/network policy).
 * Pair it with the other WuBuOS boundaries.  There is no user-notification
 * supervisor in this module.
 */
#ifndef WUBU_OS_SECCOMP_H
#define WUBU_OS_SECCOMP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <linux/filter.h>
#include <linux/seccomp.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_SECCOMP_OK      0
#define WUBU_OS_SECCOMP_EINVAL  (-1)
#define WUBU_OS_SECCOMP_ENOMEM  (-2)
#define WUBU_OS_SECCOMP_EFULL   (-3)
#define WUBU_OS_SECCOMP_ENOSYS  (-4)
#define WUBU_OS_SECCOMP_EPERM   (-5)
#define WUBU_OS_SECCOMP_ECONF   (-6)

#define WUBU_OS_SECCOMP_MAX_ALLOW  192u
#define WUBU_OS_SECCOMP_MAX_DENY   64u
#define WUBU_OS_SECCOMP_MAX_PROG   640u
#define WUBU_OS_SECCOMP_NAME_MAX   32u
/* SECCOMP_RET_ERRNO passes data as the errno; the kernel caps it at
 * MAX_ERRNO (4095) and data 0 makes the denied syscall return 0 (success). */
#define WUBU_OS_SECCOMP_MAX_ERRNO  4095u

typedef enum {
    WUBU_OS_SECCOMP_ACTION_ALLOW = 0,
    WUBU_OS_SECCOMP_ACTION_ERRNO = 1,
    WUBU_OS_SECCOMP_ACTION_KILL_PROCESS = 2,
    WUBU_OS_SECCOMP_ACTION_KILL_THREAD = 3,
    WUBU_OS_SECCOMP_ACTION_TRAP = 4
} WuBuOSSeccompAction;

typedef enum {
    WUBU_OS_SECCOMP_GROUP_NONE = 0,
    WUBU_OS_SECCOMP_GROUP_FILE = 1,
    WUBU_OS_SECCOMP_GROUP_PROCESS = 2,
    WUBU_OS_SECCOMP_GROUP_IO = 3,
    WUBU_OS_SECCOMP_GROUP_DANGEROUS = 4
} WuBuOSSeccompGroup;

typedef struct {
    uint32_t max_allow;              /* upper bound on allow entries             */
    uint32_t max_deny;               /* upper bound on deny entries              */
    uint32_t default_action;         /* WuBuOSSeccompAction for unlisted calls   */
    uint32_t deny_errno;             /* errno returned by deny actions           */
    bool     include_file;           /* add the named FILE allow group           */
    bool     include_process;        /* add the named PROCESS allow group        */
    bool     include_io;             /* add the named IO allow group             */
    bool     include_dangerous;      /* add the named DANGEROUS deny group       */
    bool     guard_clone_namespaces; /* deny clone() with namespace flags        */
    bool     deny_wins;              /* evaluate deny list before allow list     */
} WuBuOSSeccompCfg;

typedef struct {
    uint32_t nr;                     /* Linux syscall number (ABI constant)      */
    uint32_t errno_value;            /* errno data for deny actions (0 = cfg)    */
    uint32_t group;                  /* WuBuOSSeccompGroup                       */
} WuBuOSSeccompRule;

typedef struct WuBuOSSeccompPolicy {
    WuBuOSSeccompCfg cfg;
    WuBuOSSeccompRule allow[WUBU_OS_SECCOMP_MAX_ALLOW];
    uint32_t allow_count;
    WuBuOSSeccompRule deny[WUBU_OS_SECCOMP_MAX_DENY];
    uint32_t deny_count;
} WuBuOSSeccompPolicy;

typedef struct {
    uint32_t length;                 /* emitted BPF instruction count            */
    uint32_t arch;                   /* verified AUDIT_ARCH_* value              */
    uint32_t default_action;         /* resolved SECCOMP_RET_* default           */
    uint32_t allow_rules;            /* allow entries encoded                    */
    uint32_t deny_rules;             /* deny entries encoded                     */
    uint32_t arch_guard_rules;       /* arch verification instructions           */
    uint32_t x32_guard_rules;        /* explicit x32 ABI guard instructions      */
    uint32_t clone_guard_rules;      /* clone namespace flag guard instructions  */
    bool     deny_before_allow;      /* deny list precedes allow list            */
} WuBuOSSeccompProgram;

/* Fill cfg with the default-deny policy: ERRNO(EPERM), all three allow
 * groups, the DANGEROUS deny group, clone namespace guard, deny-wins. */
void wubu_os_seccomp_default_config(WuBuOSSeccompCfg *cfg);

/* Validate cfg and add the groups named by its include_* switches.  cfg may
 * be NULL, in which case the default configuration is used. */
int  wubu_os_seccomp_init(WuBuOSSeccompPolicy *policy, const WuBuOSSeccompCfg *cfg);

/* Convenience: init with the default configuration. */
int  wubu_os_seccomp_build_default(WuBuOSSeccompPolicy *policy);

/* Add one named group.  GROUP_DANGEROUS adds deny entries; FILE / PROCESS /
 * IO add allow entries.  Duplicate numbers are ignored. */
int  wubu_os_seccomp_add_group(WuBuOSSeccompPolicy *policy, WuBuOSSeccompGroup group);

/* Policy entry helpers.  Additions are bounded by cfg.max_allow / cfg.max_deny
 * and return WUBU_OS_SECCOMP_EFULL when the caller budget is exhausted. */
int  wubu_os_seccomp_allow_name(WuBuOSSeccompPolicy *policy, const char *name);
int  wubu_os_seccomp_allow_nr(WuBuOSSeccompPolicy *policy, uint32_t nr);
int  wubu_os_seccomp_deny_name(WuBuOSSeccompPolicy *policy, const char *name);
int  wubu_os_seccomp_deny_name_errno(WuBuOSSeccompPolicy *policy, const char *name,
                                     uint32_t errno_value);
int  wubu_os_seccomp_deny_nr(WuBuOSSeccompPolicy *policy, uint32_t nr);

/* Name / number lookup for CLI-driven policy assembly. */
int  wubu_os_seccomp_name_to_nr(const char *name, uint32_t *nr_out);
const char *wubu_os_seccomp_nr_to_name(uint32_t nr);
const char *wubu_os_seccomp_group_name(WuBuOSSeccompGroup group);

/* Compile the policy into BPF instructions.  out_cap is the number of
 * struct sock_filter slots available.  program receives the emitted shape. */
int  wubu_os_seccomp_compile(const WuBuOSSeccompPolicy *policy,
                             struct sock_filter *out, uint32_t out_cap,
                             WuBuOSSeccompProgram *program);

/* Kernel/host capability probes. */
bool     wubu_os_seccomp_available(void);
bool     wubu_os_seccomp_supported_arch(void);
uint32_t wubu_os_seccomp_kernel_arch(void);

/* Install the filter in the calling process (typically a child after fork,
 * before exec).  Sets PR_SET_NO_NEW_PRIVS and calls SECCOMP_SET_MODE_FILTER.
 * The calling thread must not have installed a stricter filter already. */
int  wubu_os_seccomp_install(const WuBuOSSeccompPolicy *policy);
int  wubu_os_seccomp_install_default(void);

/* Thin reference caller: fork, install the filter in the child, execve.
 * Does not manage process groups or signals (those are separate boundaries).
 * exit_code_out receives the child's wait status decoded to an exit code. */
int  wubu_os_seccomp_spawn(const WuBuOSSeccompPolicy *policy,
                           char *const argv[], char *const envp[],
                           int *exit_code_out);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_SECCOMP_H */
