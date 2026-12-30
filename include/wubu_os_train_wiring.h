/*
 * wubu_os_train_wiring.h -- merge-train CLI hooks for WuBuOS subsystem lanes.
 *
 * Each mode exercises one lane's public API from a production entry point so
 * the library-only modules are reachable from `wubuos` and emit deterministic
 * JSON evidence for smoke checks.  No thresholds live here: every bound comes
 * from the module's own config struct.
 */
#ifndef WUBU_OS_TRAIN_WIRING_H
#define WUBU_OS_TRAIN_WIRING_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    WUBU_OS_TRAIN_MODE_NONE = 0,
    WUBU_OS_TRAIN_MODE_EFFECT_OUTBOX,
    WUBU_OS_TRAIN_MODE_CAP_DELEGATE,
    WUBU_OS_TRAIN_MODE_FETCHED_CONTENT,
    WUBU_OS_TRAIN_MODE_TAINT_LOG,
    WUBU_OS_TRAIN_MODE_VERSIONED_MEMORY,
    WUBU_OS_TRAIN_MODE_NOTE_PROVENANCE,
    WUBU_OS_TRAIN_MODE_RESTRICTED_VIEW,
    WUBU_OS_TRAIN_MODE_FD_TABLE,
    WUBU_OS_TRAIN_MODE_PROCESS_MEDIATION,
    WUBU_OS_TRAIN_MODE_SCHEDULE_RESTORE,
    WUBU_OS_TRAIN_MODE_TRUSTED_CLOCK,
    WUBU_OS_TRAIN_MODE_TASK_STOP,
    WUBU_OS_TRAIN_MODE_ERROR_CHANNEL,
    WUBU_OS_TRAIN_MODE_PERM_MONITOR,
    WUBU_OS_TRAIN_MODE_SKILL_ADMIT,
    WUBU_OS_TRAIN_MODE_EGRESS_POLICY,
    WUBU_OS_TRAIN_MODE_TOKEN_QUOTA,
    WUBU_OS_TRAIN_MODE_CONFIG_INTEGRITY,
    WUBU_OS_TRAIN_MODE_SENDER_AUTH,
    WUBU_OS_TRAIN_MODE_EFFECT_TXN,
    WUBU_OS_TRAIN_MODE_PRINCIPAL,
    WUBU_OS_TRAIN_MODE_DRIVER_DESC,
    WUBU_OS_TRAIN_MODE_SCHEMA_CONTRACT,
    WUBU_OS_TRAIN_MODE_AUDIT_LOG,
    WUBU_OS_TRAIN_MODE_SECRET_ISOLATION,
    WUBU_OS_TRAIN_MODE_APPROVAL_BIND,
    WUBU_OS_TRAIN_MODE_RESOURCE_QUOTA,
    WUBU_OS_TRAIN_MODE_PATH_REVALIDATE,
    WUBU_OS_TRAIN_MODE_NAMESPACE,
    WUBU_OS_TRAIN_MODE_ENV_SANITIZE,
    WUBU_OS_TRAIN_MODE_RESOLVED_EGRESS,
    WUBU_OS_TRAIN_MODE_FD_INHERIT,
    WUBU_OS_TRAIN_MODE_TEMP_CREATE,
    WUBU_OS_TRAIN_MODE_CREATE_MODE,
    WUBU_OS_TRAIN_MODE_HARDLINK,
    WUBU_OS_TRAIN_MODE_CORE_DUMP,
    WUBU_OS_TRAIN_MODE_SYMLINK,
    WUBU_OS_TRAIN_MODE_RENAME,
    WUBU_OS_TRAIN_MODE_UNLINK,
    WUBU_OS_TRAIN_MODE_MKDIR,
    WUBU_OS_TRAIN_MODE_TRUNCATE,
    WUBU_OS_TRAIN_MODE_CHMOD,
    WUBU_OS_TRAIN_MODE_RMDIR,
    WUBU_OS_TRAIN_MODE_CWD,
    WUBU_OS_TRAIN_MODE_UMASK,
    WUBU_OS_TRAIN_MODE_CORE_SAFETY
} WuBuOSTrainMode;

/* Run one merge-train wiring mode.  `root` is the optional root directory for
 * the restricted-view mode; `path` is the optional target path for it.  Every
 * other mode ignores the extra arguments.  Returns 0 when the demo succeeds. */
int wubu_os_train_wiring_run(WuBuOSTrainMode mode,
                             const char *root, const char *path);

/* Trusted-clock wiring with an explicit wall/monotonic skew tolerance.
 * A tolerance <= 0 leaves the paired monotonic sideband disabled. */
int wubu_os_train_wiring_run_trusted_clock(int64_t max_wall_mono_skew_ns);

const char *wubu_os_train_wiring_mode_name(WuBuOSTrainMode mode);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_TRAIN_WIRING_H */
