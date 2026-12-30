/*
 * wubu_os_seccomp.c -- Kernel-enforced syscall boundary for WuBuOS children.
 *
 * The filter is a default-deny allow list: the arch is verified first, then
 * (on x86-64) x32 ABI syscalls and namespace-creating clone() arguments are
 * rejected, then deny entries are checked, then allow entries, then the
 * configured default action.  Nothing here is a manifold constant; the
 * syscall table is the Linux ABI name/number map and every policy decision
 * (default action, errno, which groups, extra entries) comes from cfg.
 */
#define _GNU_SOURCE
#include "wubu_os_seccomp.h"

#include <errno.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <linux/audit.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>

#ifndef PR_SET_NO_NEW_PRIVS
#define PR_SET_NO_NEW_PRIVS 38
#endif
#ifndef PR_SET_SECCOMP
#define PR_SET_SECCOMP 22
#endif
#ifndef PR_GET_SECCOMP
#define PR_GET_SECCOMP 21
#endif
#ifndef CLONE_NEWNS
#define CLONE_NEWNS 0x00020000u
#endif
#ifndef CLONE_NEWTIME
#define CLONE_NEWTIME 0x00000080u
#endif
#ifndef CLONE_NEWCGROUP
#define CLONE_NEWCGROUP 0x02000000u
#endif
#ifndef CLONE_NEWUTS
#define CLONE_NEWUTS 0x04000000u
#endif
#ifndef CLONE_NEWIPC
#define CLONE_NEWIPC 0x08000000u
#endif
#ifndef CLONE_NEWUSER
#define CLONE_NEWUSER 0x10000000u
#endif
#ifndef CLONE_NEWPID
#define CLONE_NEWPID 0x20000000u
#endif
#ifndef CLONE_NEWNET
#define CLONE_NEWNET 0x40000000u
#endif
#ifndef __X32_SYSCALL_BIT
#define __X32_SYSCALL_BIT 0x40000000u
#endif

#define WUBU_OS_SECCOMP_CLONE_NS_MASK \
    ((uint32_t)(CLONE_NEWTIME | CLONE_NEWNS | CLONE_NEWCGROUP | CLONE_NEWUTS | \
                CLONE_NEWIPC | CLONE_NEWUSER | CLONE_NEWPID | CLONE_NEWNET))

typedef struct {
    const char *name;
    uint32_t    nr;
    uint32_t    group;
    uint32_t    deny_errno; /* 0 = policy cfg.deny_errno */
} WuBuSyscallAbi;

/* Linux syscall ABI name/number map.  This is not policy: which entries are
 * emitted is decided by the caller's WuBuOSSeccompCfg and entry helpers. */
static const WuBuSyscallAbi k_syscalls[] = {
    /* ---- FILE ---- */
#ifdef __NR_open
    { "open", (uint32_t)__NR_open, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_openat
    { "openat", (uint32_t)__NR_openat, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_openat2
    { "openat2", (uint32_t)__NR_openat2, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_close
    { "close", (uint32_t)__NR_close, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_close_range
    { "close_range", (uint32_t)__NR_close_range, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_stat
    { "stat", (uint32_t)__NR_stat, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_fstat
    { "fstat", (uint32_t)__NR_fstat, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_lstat
    { "lstat", (uint32_t)__NR_lstat, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_newfstatat
    { "newfstatat", (uint32_t)__NR_newfstatat, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_statx
    { "statx", (uint32_t)__NR_statx, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_access
    { "access", (uint32_t)__NR_access, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_faccessat
    { "faccessat", (uint32_t)__NR_faccessat, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_faccessat2
    { "faccessat2", (uint32_t)__NR_faccessat2, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_readlink
    { "readlink", (uint32_t)__NR_readlink, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_readlinkat
    { "readlinkat", (uint32_t)__NR_readlinkat, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_getcwd
    { "getcwd", (uint32_t)__NR_getcwd, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_chdir
    { "chdir", (uint32_t)__NR_chdir, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_fchdir
    { "fchdir", (uint32_t)__NR_fchdir, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_mkdir
    { "mkdir", (uint32_t)__NR_mkdir, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_mkdirat
    { "mkdirat", (uint32_t)__NR_mkdirat, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_rmdir
    { "rmdir", (uint32_t)__NR_rmdir, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_unlink
    { "unlink", (uint32_t)__NR_unlink, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_unlinkat
    { "unlinkat", (uint32_t)__NR_unlinkat, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_rename
    { "rename", (uint32_t)__NR_rename, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_renameat
    { "renameat", (uint32_t)__NR_renameat, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_renameat2
    { "renameat2", (uint32_t)__NR_renameat2, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_link
    { "link", (uint32_t)__NR_link, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_linkat
    { "linkat", (uint32_t)__NR_linkat, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_symlink
    { "symlink", (uint32_t)__NR_symlink, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_symlinkat
    { "symlinkat", (uint32_t)__NR_symlinkat, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_chmod
    { "chmod", (uint32_t)__NR_chmod, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_fchmod
    { "fchmod", (uint32_t)__NR_fchmod, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_fchmodat
    { "fchmodat", (uint32_t)__NR_fchmodat, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_fchmodat2
    { "fchmodat2", (uint32_t)__NR_fchmodat2, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_chown
    { "chown", (uint32_t)__NR_chown, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_fchown
    { "fchown", (uint32_t)__NR_fchown, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_lchown
    { "lchown", (uint32_t)__NR_lchown, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_fchownat
    { "fchownat", (uint32_t)__NR_fchownat, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_truncate
    { "truncate", (uint32_t)__NR_truncate, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_ftruncate
    { "ftruncate", (uint32_t)__NR_ftruncate, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_fallocate
    { "fallocate", (uint32_t)__NR_fallocate, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_fsync
    { "fsync", (uint32_t)__NR_fsync, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_fdatasync
    { "fdatasync", (uint32_t)__NR_fdatasync, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_sync
    { "sync", (uint32_t)__NR_sync, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_syncfs
    { "syncfs", (uint32_t)__NR_syncfs, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_getdents
    { "getdents", (uint32_t)__NR_getdents, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_getdents64
    { "getdents64", (uint32_t)__NR_getdents64, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_fcntl
    { "fcntl", (uint32_t)__NR_fcntl, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_flock
    { "flock", (uint32_t)__NR_flock, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_utimensat
    { "utimensat", (uint32_t)__NR_utimensat, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_utime
    { "utime", (uint32_t)__NR_utime, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_utimes
    { "utimes", (uint32_t)__NR_utimes, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_umask
    { "umask", (uint32_t)__NR_umask, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_statfs
    { "statfs", (uint32_t)__NR_statfs, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_fstatfs
    { "fstatfs", (uint32_t)__NR_fstatfs, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_mknod
    { "mknod", (uint32_t)__NR_mknod, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif
#ifdef __NR_mknodat
    { "mknodat", (uint32_t)__NR_mknodat, WUBU_OS_SECCOMP_GROUP_FILE, 0u },
#endif

    /* ---- PROCESS ---- */
#ifdef __NR_fork
    { "fork", (uint32_t)__NR_fork, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_vfork
    { "vfork", (uint32_t)__NR_vfork, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_clone
    { "clone", (uint32_t)__NR_clone, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_execve
    { "execve", (uint32_t)__NR_execve, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_execveat
    { "execveat", (uint32_t)__NR_execveat, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_exit
    { "exit", (uint32_t)__NR_exit, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_exit_group
    { "exit_group", (uint32_t)__NR_exit_group, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_wait4
    { "wait4", (uint32_t)__NR_wait4, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_waitid
    { "waitid", (uint32_t)__NR_waitid, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_getpid
    { "getpid", (uint32_t)__NR_getpid, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_getppid
    { "getppid", (uint32_t)__NR_getppid, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_gettid
    { "gettid", (uint32_t)__NR_gettid, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_getuid
    { "getuid", (uint32_t)__NR_getuid, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_geteuid
    { "geteuid", (uint32_t)__NR_geteuid, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_getgid
    { "getgid", (uint32_t)__NR_getgid, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_getegid
    { "getegid", (uint32_t)__NR_getegid, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_getresuid
    { "getresuid", (uint32_t)__NR_getresuid, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_getresgid
    { "getresgid", (uint32_t)__NR_getresgid, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_getgroups
    { "getgroups", (uint32_t)__NR_getgroups, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_setpgid
    { "setpgid", (uint32_t)__NR_setpgid, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_getpgid
    { "getpgid", (uint32_t)__NR_getpgid, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_getpgrp
    { "getpgrp", (uint32_t)__NR_getpgrp, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_getsid
    { "getsid", (uint32_t)__NR_getsid, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_setsid
    { "setsid", (uint32_t)__NR_setsid, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_kill
    { "kill", (uint32_t)__NR_kill, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_tkill
    { "tkill", (uint32_t)__NR_tkill, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_tgkill
    { "tgkill", (uint32_t)__NR_tgkill, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_rt_sigaction
    { "rt_sigaction", (uint32_t)__NR_rt_sigaction, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_rt_sigprocmask
    { "rt_sigprocmask", (uint32_t)__NR_rt_sigprocmask, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_rt_sigreturn
    { "rt_sigreturn", (uint32_t)__NR_rt_sigreturn, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_rt_sigpending
    { "rt_sigpending", (uint32_t)__NR_rt_sigpending, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_rt_sigtimedwait
    { "rt_sigtimedwait", (uint32_t)__NR_rt_sigtimedwait, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_rt_sigsuspend
    { "rt_sigsuspend", (uint32_t)__NR_rt_sigsuspend, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_sigaltstack
    { "sigaltstack", (uint32_t)__NR_sigaltstack, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_pause
    { "pause", (uint32_t)__NR_pause, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_alarm
    { "alarm", (uint32_t)__NR_alarm, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_getitimer
    { "getitimer", (uint32_t)__NR_getitimer, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_setitimer
    { "setitimer", (uint32_t)__NR_setitimer, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_set_tid_address
    { "set_tid_address", (uint32_t)__NR_set_tid_address, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_set_robust_list
    { "set_robust_list", (uint32_t)__NR_set_robust_list, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_rseq
    { "rseq", (uint32_t)__NR_rseq, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_arch_prctl
    { "arch_prctl", (uint32_t)__NR_arch_prctl, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_prlimit64
    { "prlimit64", (uint32_t)__NR_prlimit64, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_getrlimit
    { "getrlimit", (uint32_t)__NR_getrlimit, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_setrlimit
    { "setrlimit", (uint32_t)__NR_setrlimit, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_sched_yield
    { "sched_yield", (uint32_t)__NR_sched_yield, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_sched_getaffinity
    { "sched_getaffinity", (uint32_t)__NR_sched_getaffinity, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_sched_setaffinity
    { "sched_setaffinity", (uint32_t)__NR_sched_setaffinity, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_sched_getparam
    { "sched_getparam", (uint32_t)__NR_sched_getparam, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_sched_getscheduler
    { "sched_getscheduler", (uint32_t)__NR_sched_getscheduler, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_uname
    { "uname", (uint32_t)__NR_uname, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_sysinfo
    { "sysinfo", (uint32_t)__NR_sysinfo, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_prctl
    { "prctl", (uint32_t)__NR_prctl, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_seccomp
    { "seccomp", (uint32_t)__NR_seccomp, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_capget
    { "capget", (uint32_t)__NR_capget, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_capset
    { "capset", (uint32_t)__NR_capset, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_personality
    { "personality", (uint32_t)__NR_personality, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_membarrier
    { "membarrier", (uint32_t)__NR_membarrier, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_mmap
    { "mmap", (uint32_t)__NR_mmap, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_munmap
    { "munmap", (uint32_t)__NR_munmap, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_mprotect
    { "mprotect", (uint32_t)__NR_mprotect, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_mremap
    { "mremap", (uint32_t)__NR_mremap, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_brk
    { "brk", (uint32_t)__NR_brk, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_madvise
    { "madvise", (uint32_t)__NR_madvise, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_msync
    { "msync", (uint32_t)__NR_msync, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif
#ifdef __NR_mincore
    { "mincore", (uint32_t)__NR_mincore, WUBU_OS_SECCOMP_GROUP_PROCESS, 0u },
#endif

    /* ---- IO ---- */
#ifdef __NR_read
    { "read", (uint32_t)__NR_read, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_write
    { "write", (uint32_t)__NR_write, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_readv
    { "readv", (uint32_t)__NR_readv, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_writev
    { "writev", (uint32_t)__NR_writev, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_pread64
    { "pread64", (uint32_t)__NR_pread64, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_pwrite64
    { "pwrite64", (uint32_t)__NR_pwrite64, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_preadv
    { "preadv", (uint32_t)__NR_preadv, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_pwritev
    { "pwritev", (uint32_t)__NR_pwritev, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_preadv2
    { "preadv2", (uint32_t)__NR_preadv2, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_pwritev2
    { "pwritev2", (uint32_t)__NR_pwritev2, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_lseek
    { "lseek", (uint32_t)__NR_lseek, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_dup
    { "dup", (uint32_t)__NR_dup, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_dup2
    { "dup2", (uint32_t)__NR_dup2, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_dup3
    { "dup3", (uint32_t)__NR_dup3, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_pipe
    { "pipe", (uint32_t)__NR_pipe, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_pipe2
    { "pipe2", (uint32_t)__NR_pipe2, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_poll
    { "poll", (uint32_t)__NR_poll, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_ppoll
    { "ppoll", (uint32_t)__NR_ppoll, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_select
    { "select", (uint32_t)__NR_select, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_pselect6
    { "pselect6", (uint32_t)__NR_pselect6, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_epoll_create
    { "epoll_create", (uint32_t)__NR_epoll_create, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_epoll_create1
    { "epoll_create1", (uint32_t)__NR_epoll_create1, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_epoll_ctl
    { "epoll_ctl", (uint32_t)__NR_epoll_ctl, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_epoll_wait
    { "epoll_wait", (uint32_t)__NR_epoll_wait, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_epoll_pwait
    { "epoll_pwait", (uint32_t)__NR_epoll_pwait, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_epoll_pwait2
    { "epoll_pwait2", (uint32_t)__NR_epoll_pwait2, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_eventfd
    { "eventfd", (uint32_t)__NR_eventfd, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_eventfd2
    { "eventfd2", (uint32_t)__NR_eventfd2, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_timerfd_create
    { "timerfd_create", (uint32_t)__NR_timerfd_create, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_timerfd_settime
    { "timerfd_settime", (uint32_t)__NR_timerfd_settime, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_timerfd_gettime
    { "timerfd_gettime", (uint32_t)__NR_timerfd_gettime, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_nanosleep
    { "nanosleep", (uint32_t)__NR_nanosleep, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_clock_nanosleep
    { "clock_nanosleep", (uint32_t)__NR_clock_nanosleep, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_clock_gettime
    { "clock_gettime", (uint32_t)__NR_clock_gettime, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_clock_getres
    { "clock_getres", (uint32_t)__NR_clock_getres, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_gettimeofday
    { "gettimeofday", (uint32_t)__NR_gettimeofday, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_time
    { "time", (uint32_t)__NR_time, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_futex
    { "futex", (uint32_t)__NR_futex, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_getrandom
    { "getrandom", (uint32_t)__NR_getrandom, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_ioctl
    { "ioctl", (uint32_t)__NR_ioctl, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_sendfile
    { "sendfile", (uint32_t)__NR_sendfile, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_copy_file_range
    { "copy_file_range", (uint32_t)__NR_copy_file_range, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_splice
    { "splice", (uint32_t)__NR_splice, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_tee
    { "tee", (uint32_t)__NR_tee, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_memfd_create
    { "memfd_create", (uint32_t)__NR_memfd_create, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif
#ifdef __NR_sync_file_range
    { "sync_file_range", (uint32_t)__NR_sync_file_range, WUBU_OS_SECCOMP_GROUP_IO, 0u },
#endif

    /* ---- DANGEROUS (explicit deny list; default-deny also covers unlisted) ---- */
#ifdef __NR_ptrace
    { "ptrace", (uint32_t)__NR_ptrace, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_process_vm_readv
    { "process_vm_readv", (uint32_t)__NR_process_vm_readv, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_process_vm_writev
    { "process_vm_writev", (uint32_t)__NR_process_vm_writev, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_process_madvise
    { "process_madvise", (uint32_t)__NR_process_madvise, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_process_mrelease
    { "process_mrelease", (uint32_t)__NR_process_mrelease, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_pidfd_getfd
    { "pidfd_getfd", (uint32_t)__NR_pidfd_getfd, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_bpf
    { "bpf", (uint32_t)__NR_bpf, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_mount
    { "mount", (uint32_t)__NR_mount, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_umount
    { "umount", (uint32_t)__NR_umount, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_umount2
    { "umount2", (uint32_t)__NR_umount2, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_pivot_root
    { "pivot_root", (uint32_t)__NR_pivot_root, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_chroot
    { "chroot", (uint32_t)__NR_chroot, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_unshare
    { "unshare", (uint32_t)__NR_unshare, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_setns
    { "setns", (uint32_t)__NR_setns, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_clone3
    { "clone3", (uint32_t)__NR_clone3, WUBU_OS_SECCOMP_GROUP_DANGEROUS, (uint32_t)ENOSYS },
#endif
#ifdef __NR_io_uring_setup
    { "io_uring_setup", (uint32_t)__NR_io_uring_setup, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_io_uring_enter
    { "io_uring_enter", (uint32_t)__NR_io_uring_enter, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_io_uring_register
    { "io_uring_register", (uint32_t)__NR_io_uring_register, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_userfaultfd
    { "userfaultfd", (uint32_t)__NR_userfaultfd, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_perf_event_open
    { "perf_event_open", (uint32_t)__NR_perf_event_open, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_kexec_load
    { "kexec_load", (uint32_t)__NR_kexec_load, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_kexec_file_load
    { "kexec_file_load", (uint32_t)__NR_kexec_file_load, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_reboot
    { "reboot", (uint32_t)__NR_reboot, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_swapon
    { "swapon", (uint32_t)__NR_swapon, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_swapoff
    { "swapoff", (uint32_t)__NR_swapoff, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_init_module
    { "init_module", (uint32_t)__NR_init_module, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_finit_module
    { "finit_module", (uint32_t)__NR_finit_module, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_delete_module
    { "delete_module", (uint32_t)__NR_delete_module, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_keyctl
    { "keyctl", (uint32_t)__NR_keyctl, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_add_key
    { "add_key", (uint32_t)__NR_add_key, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_request_key
    { "request_key", (uint32_t)__NR_request_key, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_acct
    { "acct", (uint32_t)__NR_acct, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_quotactl
    { "quotactl", (uint32_t)__NR_quotactl, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_lookup_dcookie
    { "lookup_dcookie", (uint32_t)__NR_lookup_dcookie, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_vhangup
    { "vhangup", (uint32_t)__NR_vhangup, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_modify_ldt
    { "modify_ldt", (uint32_t)__NR_modify_ldt, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_uselib
    { "uselib", (uint32_t)__NR_uselib, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_iopl
    { "iopl", (uint32_t)__NR_iopl, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_ioperm
    { "ioperm", (uint32_t)__NR_ioperm, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_syslog
    { "syslog", (uint32_t)__NR_syslog, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_open_by_handle_at
    { "open_by_handle_at", (uint32_t)__NR_open_by_handle_at, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_move_mount
    { "move_mount", (uint32_t)__NR_move_mount, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_open_tree
    { "open_tree", (uint32_t)__NR_open_tree, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_fsopen
    { "fsopen", (uint32_t)__NR_fsopen, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_fsconfig
    { "fsconfig", (uint32_t)__NR_fsconfig, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_fsmount
    { "fsmount", (uint32_t)__NR_fsmount, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_fspick
    { "fspick", (uint32_t)__NR_fspick, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_mount_setattr
    { "mount_setattr", (uint32_t)__NR_mount_setattr, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_sethostname
    { "sethostname", (uint32_t)__NR_sethostname, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
#ifdef __NR_setdomainname
    { "setdomainname", (uint32_t)__NR_setdomainname, WUBU_OS_SECCOMP_GROUP_DANGEROUS, 0u },
#endif
};

static const size_t k_syscall_count = sizeof(k_syscalls) / sizeof(k_syscalls[0]);

static bool seccomp_action_valid(uint32_t action)
{
    return action <= WUBU_OS_SECCOMP_ACTION_TRAP;
}

static bool seccomp_errno_valid(uint32_t errno_value)
{
    return errno_value >= 1u && errno_value <= WUBU_OS_SECCOMP_MAX_ERRNO;
}

static int seccomp_deny_nr_errno(WuBuOSSeccompPolicy *policy, uint32_t nr,
                                 uint32_t errno_value);

static uint32_t seccomp_ret_value(uint32_t action, uint32_t errno_value)
{
    switch (action) {
    case WUBU_OS_SECCOMP_ACTION_ALLOW:
        return SECCOMP_RET_ALLOW;
    case WUBU_OS_SECCOMP_ACTION_KILL_PROCESS:
        return SECCOMP_RET_KILL_PROCESS;
    case WUBU_OS_SECCOMP_ACTION_KILL_THREAD:
        return SECCOMP_RET_KILL_THREAD;
    case WUBU_OS_SECCOMP_ACTION_TRAP:
        return SECCOMP_RET_TRAP;
    case WUBU_OS_SECCOMP_ACTION_ERRNO:
    default:
        return SECCOMP_RET_ERRNO | (errno_value & SECCOMP_RET_DATA);
    }
}

void wubu_os_seccomp_default_config(WuBuOSSeccompCfg *cfg)
{
    if (!cfg) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_allow = WUBU_OS_SECCOMP_MAX_ALLOW;
    cfg->max_deny = WUBU_OS_SECCOMP_MAX_DENY;
    cfg->default_action = WUBU_OS_SECCOMP_ACTION_ERRNO;
    cfg->deny_errno = (uint32_t)EPERM;
    cfg->include_file = true;
    cfg->include_process = true;
    cfg->include_io = true;
    cfg->include_dangerous = true;
    cfg->guard_clone_namespaces = true;
    cfg->deny_wins = true;
}

int wubu_os_seccomp_init(WuBuOSSeccompPolicy *policy, const WuBuOSSeccompCfg *cfg)
{
    if (!policy) {
        return WUBU_OS_SECCOMP_EINVAL;
    }
    memset(policy, 0, sizeof(*policy));
    if (cfg) {
        if (cfg->max_allow > WUBU_OS_SECCOMP_MAX_ALLOW ||
            cfg->max_deny > WUBU_OS_SECCOMP_MAX_DENY ||
            cfg->deny_errno == 0u ||
            cfg->deny_errno > WUBU_OS_SECCOMP_MAX_ERRNO ||
            !seccomp_action_valid(cfg->default_action)) {
            return WUBU_OS_SECCOMP_EINVAL;
        }
        policy->cfg = *cfg;
    } else {
        wubu_os_seccomp_default_config(&policy->cfg);
    }

    int rc = WUBU_OS_SECCOMP_OK;
    if (policy->cfg.include_file) {
        rc = wubu_os_seccomp_add_group(policy, WUBU_OS_SECCOMP_GROUP_FILE);
        if (rc != WUBU_OS_SECCOMP_OK) {
            return rc;
        }
    }
    if (policy->cfg.include_process) {
        rc = wubu_os_seccomp_add_group(policy, WUBU_OS_SECCOMP_GROUP_PROCESS);
        if (rc != WUBU_OS_SECCOMP_OK) {
            return rc;
        }
    }
    if (policy->cfg.include_io) {
        rc = wubu_os_seccomp_add_group(policy, WUBU_OS_SECCOMP_GROUP_IO);
        if (rc != WUBU_OS_SECCOMP_OK) {
            return rc;
        }
    }
    if (policy->cfg.include_dangerous) {
        rc = wubu_os_seccomp_add_group(policy, WUBU_OS_SECCOMP_GROUP_DANGEROUS);
        if (rc != WUBU_OS_SECCOMP_OK) {
            return rc;
        }
    }
    return WUBU_OS_SECCOMP_OK;
}

int wubu_os_seccomp_build_default(WuBuOSSeccompPolicy *policy)
{
    return wubu_os_seccomp_init(policy, NULL);
}

static bool policy_allow_has(const WuBuOSSeccompPolicy *policy, uint32_t nr)
{
    for (uint32_t i = 0u; i < policy->allow_count; i++) {
        if (policy->allow[i].nr == nr) {
            return true;
        }
    }
    return false;
}

int wubu_os_seccomp_allow_nr(WuBuOSSeccompPolicy *policy, uint32_t nr)
{
    if (!policy) {
        return WUBU_OS_SECCOMP_EINVAL;
    }
    if (policy_allow_has(policy, nr)) {
        return WUBU_OS_SECCOMP_OK;
    }
    if (policy->allow_count >= policy->cfg.max_allow ||
        policy->allow_count >= WUBU_OS_SECCOMP_MAX_ALLOW) {
        return WUBU_OS_SECCOMP_EFULL;
    }
    policy->allow[policy->allow_count].nr = nr;
    policy->allow[policy->allow_count].errno_value = 0u;
    policy->allow[policy->allow_count].group = WUBU_OS_SECCOMP_GROUP_NONE;
    policy->allow_count++;
    return WUBU_OS_SECCOMP_OK;
}

static int seccomp_deny_nr_errno(WuBuOSSeccompPolicy *policy, uint32_t nr,
                                 uint32_t errno_value)
{
    if (!policy) {
        return WUBU_OS_SECCOMP_EINVAL;
    }
    if (errno_value != 0u && !seccomp_errno_valid(errno_value)) {
        return WUBU_OS_SECCOMP_EINVAL;
    }
    for (uint32_t i = 0u; i < policy->deny_count; i++) {
        if (policy->deny[i].nr == nr) {
            if (errno_value != 0u) {
                policy->deny[i].errno_value = errno_value;
            }
            return WUBU_OS_SECCOMP_OK;
        }
    }
    if (policy->deny_count >= policy->cfg.max_deny ||
        policy->deny_count >= WUBU_OS_SECCOMP_MAX_DENY) {
        return WUBU_OS_SECCOMP_EFULL;
    }
    policy->deny[policy->deny_count].nr = nr;
    policy->deny[policy->deny_count].errno_value = errno_value;
    policy->deny[policy->deny_count].group = WUBU_OS_SECCOMP_GROUP_NONE;
    policy->deny_count++;
    return WUBU_OS_SECCOMP_OK;
}

int wubu_os_seccomp_deny_nr(WuBuOSSeccompPolicy *policy, uint32_t nr)
{
    return seccomp_deny_nr_errno(policy, nr, 0u);
}

int wubu_os_seccomp_add_group(WuBuOSSeccompPolicy *policy,
                              WuBuOSSeccompGroup group)
{
    if (!policy || group == WUBU_OS_SECCOMP_GROUP_NONE) {
        return WUBU_OS_SECCOMP_EINVAL;
    }
    for (size_t i = 0u; i < k_syscall_count; i++) {
        const WuBuSyscallAbi *entry = &k_syscalls[i];
        if (entry->group != (uint32_t)group) {
            continue;
        }
        int rc;
        if (group == WUBU_OS_SECCOMP_GROUP_DANGEROUS) {
            rc = seccomp_deny_nr_errno(policy, entry->nr, entry->deny_errno);
        } else {
            rc = wubu_os_seccomp_allow_nr(policy, entry->nr);
        }
        if (rc != WUBU_OS_SECCOMP_OK) {
            return rc;
        }
    }
    return WUBU_OS_SECCOMP_OK;
}

int wubu_os_seccomp_name_to_nr(const char *name, uint32_t *nr_out)
{
    if (!name || !nr_out || name[0] == '\0') {
        return WUBU_OS_SECCOMP_EINVAL;
    }
    bool numeric = true;
    for (const char *cursor = name; *cursor != '\0'; cursor++) {
        if (*cursor < '0' || *cursor > '9') {
            numeric = false;
            break;
        }
    }
    if (numeric) {
        char *end = NULL;
        unsigned long value = strtoul(name, &end, 10);
        if (!end || *end != '\0' || value > 0xfffffffful) {
            return WUBU_OS_SECCOMP_EINVAL;
        }
        *nr_out = (uint32_t)value;
        return WUBU_OS_SECCOMP_OK;
    }
    for (size_t i = 0u; i < k_syscall_count; i++) {
        if (strcmp(k_syscalls[i].name, name) == 0) {
            *nr_out = k_syscalls[i].nr;
            return WUBU_OS_SECCOMP_OK;
        }
    }
    return WUBU_OS_SECCOMP_EINVAL;
}

const char *wubu_os_seccomp_nr_to_name(uint32_t nr)
{
    for (size_t i = 0u; i < k_syscall_count; i++) {
        if (k_syscalls[i].nr == nr) {
            return k_syscalls[i].name;
        }
    }
    return NULL;
}

const char *wubu_os_seccomp_group_name(WuBuOSSeccompGroup group)
{
    switch (group) {
    case WUBU_OS_SECCOMP_GROUP_FILE:
        return "file";
    case WUBU_OS_SECCOMP_GROUP_PROCESS:
        return "process";
    case WUBU_OS_SECCOMP_GROUP_IO:
        return "io";
    case WUBU_OS_SECCOMP_GROUP_DANGEROUS:
        return "dangerous";
    case WUBU_OS_SECCOMP_GROUP_NONE:
    default:
        return "none";
    }
}

int wubu_os_seccomp_allow_name(WuBuOSSeccompPolicy *policy, const char *name)
{
    uint32_t nr = 0u;
    int rc = wubu_os_seccomp_name_to_nr(name, &nr);
    if (rc != WUBU_OS_SECCOMP_OK) {
        return rc;
    }
    return wubu_os_seccomp_allow_nr(policy, nr);
}

int wubu_os_seccomp_deny_name_errno(WuBuOSSeccompPolicy *policy, const char *name,
                                    uint32_t errno_value)
{
    uint32_t nr = 0u;
    int rc = wubu_os_seccomp_name_to_nr(name, &nr);
    if (rc != WUBU_OS_SECCOMP_OK) {
        return rc;
    }
    return seccomp_deny_nr_errno(policy, nr, errno_value);
}

int wubu_os_seccomp_deny_name(WuBuOSSeccompPolicy *policy, const char *name)
{
    return wubu_os_seccomp_deny_name_errno(policy, name, 0u);
}

typedef struct {
    struct sock_filter *insns;
    uint32_t cap;
    uint32_t len;
} WuBuProgBuilder;

static int prog_emit(WuBuProgBuilder *builder, uint16_t code, uint32_t k,
                     uint8_t jt, uint8_t jf)
{
    if (builder->len >= builder->cap) {
        return WUBU_OS_SECCOMP_EFULL;
    }
    builder->insns[builder->len].code = code;
    builder->insns[builder->len].jt = jt;
    builder->insns[builder->len].jf = jf;
    builder->insns[builder->len].k = k;
    builder->len++;
    return WUBU_OS_SECCOMP_OK;
}

static int emit_allow_list(WuBuProgBuilder *builder,
                           const WuBuOSSeccompPolicy *policy)
{
    for (uint32_t i = 0u; i < policy->allow_count; i++) {
        int rc = prog_emit(builder, BPF_JMP | BPF_JEQ | BPF_K,
                           policy->allow[i].nr, 0u, 1u);
        if (rc != WUBU_OS_SECCOMP_OK) {
            return rc;
        }
        rc = prog_emit(builder, BPF_RET | BPF_K, SECCOMP_RET_ALLOW, 0u, 0u);
        if (rc != WUBU_OS_SECCOMP_OK) {
            return rc;
        }
    }
    return WUBU_OS_SECCOMP_OK;
}

static int emit_deny_list(WuBuProgBuilder *builder,
                          const WuBuOSSeccompPolicy *policy)
{
    for (uint32_t i = 0u; i < policy->deny_count; i++) {
        uint32_t errno_value = policy->deny[i].errno_value;
        if (errno_value == 0u) {
            errno_value = policy->cfg.deny_errno;
        }
        int rc = prog_emit(builder, BPF_JMP | BPF_JEQ | BPF_K,
                           policy->deny[i].nr, 0u, 1u);
        if (rc != WUBU_OS_SECCOMP_OK) {
            return rc;
        }
        rc = prog_emit(builder, BPF_RET | BPF_K,
                       seccomp_ret_value(WUBU_OS_SECCOMP_ACTION_ERRNO, errno_value),
                       0u, 0u);
        if (rc != WUBU_OS_SECCOMP_OK) {
            return rc;
        }
    }
    return WUBU_OS_SECCOMP_OK;
}

int wubu_os_seccomp_compile(const WuBuOSSeccompPolicy *policy,
                            struct sock_filter *out, uint32_t out_cap,
                            WuBuOSSeccompProgram *program)
{
    if (!policy || !out || !program || out_cap == 0u) {
        return WUBU_OS_SECCOMP_EINVAL;
    }
    if (!seccomp_action_valid(policy->cfg.default_action)) {
        return WUBU_OS_SECCOMP_EINVAL;
    }
    if (!seccomp_errno_valid(policy->cfg.deny_errno) ||
        policy->allow_count > WUBU_OS_SECCOMP_MAX_ALLOW ||
        policy->deny_count > WUBU_OS_SECCOMP_MAX_DENY) {
        return WUBU_OS_SECCOMP_EINVAL;
    }
    for (uint32_t i = 0u; i < policy->deny_count; i++) {
        if (policy->deny[i].errno_value != 0u &&
            !seccomp_errno_valid(policy->deny[i].errno_value)) {
            return WUBU_OS_SECCOMP_EINVAL;
        }
    }
    uint32_t arch = wubu_os_seccomp_kernel_arch();
    if (arch == 0u) {
        return WUBU_OS_SECCOMP_ECONF;
    }

    memset(program, 0, sizeof(*program));
    program->arch = arch;

    WuBuProgBuilder builder;
    builder.insns = out;
    builder.cap = out_cap;
    builder.len = 0u;

    const uint32_t nr_off = (uint32_t)offsetof(struct seccomp_data, nr);
    const uint32_t arch_off = (uint32_t)offsetof(struct seccomp_data, arch);
    const uint32_t default_ret = seccomp_ret_value(policy->cfg.default_action,
                                                   policy->cfg.deny_errno);
    const uint32_t deny_ret = seccomp_ret_value(WUBU_OS_SECCOMP_ACTION_ERRNO,
                                                policy->cfg.deny_errno);
    program->default_action = default_ret;

    int rc = prog_emit(&builder, BPF_LD | BPF_W | BPF_ABS, arch_off, 0u, 0u);
    if (rc != WUBU_OS_SECCOMP_OK) {
        return rc;
    }
    rc = prog_emit(&builder, BPF_JMP | BPF_JEQ | BPF_K, arch, 1u, 0u);
    if (rc != WUBU_OS_SECCOMP_OK) {
        return rc;
    }
    rc = prog_emit(&builder, BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS, 0u, 0u);
    if (rc != WUBU_OS_SECCOMP_OK) {
        return rc;
    }
    program->arch_guard_rules = 3u;

#if defined(__x86_64__) && !defined(__ILP32__)
    rc = prog_emit(&builder, BPF_LD | BPF_W | BPF_ABS, nr_off, 0u, 0u);
    if (rc != WUBU_OS_SECCOMP_OK) {
        return rc;
    }
    rc = prog_emit(&builder, BPF_ALU | BPF_AND | BPF_K, __X32_SYSCALL_BIT, 0u, 0u);
    if (rc != WUBU_OS_SECCOMP_OK) {
        return rc;
    }
    rc = prog_emit(&builder, BPF_JMP | BPF_JEQ | BPF_K, 0u, 1u, 0u);
    if (rc != WUBU_OS_SECCOMP_OK) {
        return rc;
    }
    rc = prog_emit(&builder, BPF_RET | BPF_K, deny_ret, 0u, 0u);
    if (rc != WUBU_OS_SECCOMP_OK) {
        return rc;
    }
    rc = prog_emit(&builder, BPF_LD | BPF_W | BPF_ABS, nr_off, 0u, 0u);
    if (rc != WUBU_OS_SECCOMP_OK) {
        return rc;
    }
    program->x32_guard_rules = 5u;
#endif

    if (policy->cfg.guard_clone_namespaces) {
#ifdef __NR_clone
        rc = prog_emit(&builder, BPF_LD | BPF_W | BPF_ABS, nr_off, 0u, 0u);
        if (rc != WUBU_OS_SECCOMP_OK) {
            return rc;
        }
        rc = prog_emit(&builder, BPF_JMP | BPF_JEQ | BPF_K, (uint32_t)__NR_clone,
                       0u, 5u);
        if (rc != WUBU_OS_SECCOMP_OK) {
            return rc;
        }
        rc = prog_emit(&builder, BPF_LD | BPF_W | BPF_ABS,
                       (uint32_t)offsetof(struct seccomp_data, args[0]), 0u, 0u);
        if (rc != WUBU_OS_SECCOMP_OK) {
            return rc;
        }
        rc = prog_emit(&builder, BPF_ALU | BPF_AND | BPF_K,
                       WUBU_OS_SECCOMP_CLONE_NS_MASK, 0u, 0u);
        if (rc != WUBU_OS_SECCOMP_OK) {
            return rc;
        }
        rc = prog_emit(&builder, BPF_JMP | BPF_JEQ | BPF_K, 0u, 1u, 0u);
        if (rc != WUBU_OS_SECCOMP_OK) {
            return rc;
        }
        rc = prog_emit(&builder, BPF_RET | BPF_K, deny_ret, 0u, 0u);
        if (rc != WUBU_OS_SECCOMP_OK) {
            return rc;
        }
        rc = prog_emit(&builder, BPF_LD | BPF_W | BPF_ABS, nr_off, 0u, 0u);
        if (rc != WUBU_OS_SECCOMP_OK) {
            return rc;
        }
        program->clone_guard_rules = 7u;
#endif
    }

    if (policy->cfg.deny_wins) {
        rc = emit_deny_list(&builder, policy);
        if (rc != WUBU_OS_SECCOMP_OK) {
            return rc;
        }
        rc = emit_allow_list(&builder, policy);
        if (rc != WUBU_OS_SECCOMP_OK) {
            return rc;
        }
    } else {
        rc = emit_allow_list(&builder, policy);
        if (rc != WUBU_OS_SECCOMP_OK) {
            return rc;
        }
        rc = emit_deny_list(&builder, policy);
        if (rc != WUBU_OS_SECCOMP_OK) {
            return rc;
        }
    }

    rc = prog_emit(&builder, BPF_RET | BPF_K, default_ret, 0u, 0u);
    if (rc != WUBU_OS_SECCOMP_OK) {
        return rc;
    }

    program->length = builder.len;
    program->allow_rules = policy->allow_count;
    program->deny_rules = policy->deny_count;
    program->deny_before_allow = policy->cfg.deny_wins;
    return WUBU_OS_SECCOMP_OK;
}

bool wubu_os_seccomp_supported_arch(void)
{
    return wubu_os_seccomp_kernel_arch() != 0u;
}

uint32_t wubu_os_seccomp_kernel_arch(void)
{
#if defined(__x86_64__) && !defined(__ILP32__)
    return (uint32_t)AUDIT_ARCH_X86_64;
#elif defined(__aarch64__)
    return (uint32_t)AUDIT_ARCH_AARCH64;
#elif defined(__riscv) && (__riscv_xlen == 64)
    return (uint32_t)AUDIT_ARCH_RISCV64;
#else
    return 0u;
#endif
}

bool wubu_os_seccomp_available(void)
{
    if (prctl(PR_GET_SECCOMP, 0, 0, 0, 0) < 0) {
        return false;
    }
#ifdef __NR_seccomp
    uint32_t action = SECCOMP_RET_ERRNO;
    if (syscall(__NR_seccomp, SECCOMP_GET_ACTION_AVAIL, 0, &action) == 0) {
        return true;
    }
    if (errno == EINVAL || errno == ENOSYS) {
        return true;
    }
    return false;
#else
    return true;
#endif
}

int wubu_os_seccomp_install(const WuBuOSSeccompPolicy *policy)
{
    if (!policy) {
        return WUBU_OS_SECCOMP_EINVAL;
    }
    if (!wubu_os_seccomp_supported_arch()) {
        return WUBU_OS_SECCOMP_ECONF;
    }

    struct sock_filter instructions[WUBU_OS_SECCOMP_MAX_PROG];
    WuBuOSSeccompProgram program;
    int rc = wubu_os_seccomp_compile(policy, instructions,
                                     WUBU_OS_SECCOMP_MAX_PROG, &program);
    if (rc != WUBU_OS_SECCOMP_OK) {
        return rc;
    }

    struct sock_fprog filter;
    memset(&filter, 0, sizeof(filter));
    filter.len = (unsigned short)program.length;
    filter.filter = instructions;

    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
        return (errno == ENOSYS) ? WUBU_OS_SECCOMP_ENOSYS : WUBU_OS_SECCOMP_EPERM;
    }

#ifdef __NR_seccomp
    if (syscall(__NR_seccomp, SECCOMP_SET_MODE_FILTER, 0, &filter) == 0) {
        return WUBU_OS_SECCOMP_OK;
    }
    if (errno == ENOSYS) {
        if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &filter) == 0) {
            return WUBU_OS_SECCOMP_OK;
        }
    }
    if (errno == EACCES || errno == EPERM) {
        return WUBU_OS_SECCOMP_EPERM;
    }
    if (errno == EINVAL) {
        return WUBU_OS_SECCOMP_EINVAL;
    }
    return WUBU_OS_SECCOMP_EPERM;
#else
    if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &filter) == 0) {
        return WUBU_OS_SECCOMP_OK;
    }
    if (errno == EACCES || errno == EPERM) {
        return WUBU_OS_SECCOMP_EPERM;
    }
    return WUBU_OS_SECCOMP_EINVAL;
#endif
}

int wubu_os_seccomp_install_default(void)
{
    WuBuOSSeccompPolicy policy;
    int rc = wubu_os_seccomp_build_default(&policy);
    if (rc != WUBU_OS_SECCOMP_OK) {
        return rc;
    }
    return wubu_os_seccomp_install(&policy);
}

int wubu_os_seccomp_spawn(const WuBuOSSeccompPolicy *policy,
                          char *const argv[], char *const envp[],
                          int *exit_code_out)
{
    if (!policy || !argv || !argv[0]) {
        return WUBU_OS_SECCOMP_EINVAL;
    }
    pid_t pid = fork();
    if (pid < 0) {
        return WUBU_OS_SECCOMP_EPERM;
    }
    if (pid == 0) {
        int rc = wubu_os_seccomp_install(policy);
        if (rc != WUBU_OS_SECCOMP_OK) {
            _exit(126);
        }
        execve(argv[0], argv, envp ? envp : environ);
        _exit(127);
    }

    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            return WUBU_OS_SECCOMP_EPERM;
        }
    }
    if (exit_code_out) {
        if (WIFEXITED(status)) {
            *exit_code_out = WEXITSTATUS(status);
        } else if (WIFSIGNALED(status)) {
            *exit_code_out = 128 + WTERMSIG(status);
        } else {
            *exit_code_out = -1;
        }
    }
    return WUBU_OS_SECCOMP_OK;
}
