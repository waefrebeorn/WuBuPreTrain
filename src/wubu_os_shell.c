/*
 * wubu_os_shell.c -- persistent, sandboxed shell session manager for WuBuOS.
 *
 * The manager owns three durability surfaces per session, all under the
 * host-controlled state directory:
 *
 *   session.ndjson    append-only action journal (one committed record/line)
 *   telemetry.ndjson  NDJSON action + resource telemetry
 *   artifacts/        complete captured output per executed action
 *
 * Execution uses a dedicated process group per command, a child subreaper on
 * the manager and an explicit capability + path policy evaluated before any
 * fork.  Nothing is executed when the policy denies an action.
 */
#include "wubu_os_shell_internal.h"

#include <sys/prctl.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* Session open / close / run / replay                                       */
/* ------------------------------------------------------------------------- */

static int shell_resolve_dir(const char *path, char *out, size_t cap, bool create)
{
    if (create && shell_mkdir_p(path, 0755) != 0) return WUBU_OS_SHELL_ESTATE;
    char resolved[PATH_MAX];
    if (realpath(path, resolved) == NULL) return WUBU_OS_SHELL_ESTATE;
    if (strlen(resolved) >= cap) return WUBU_OS_SHELL_EINVAL;
    snprintf(out, cap, "%s", resolved);
    return WUBU_OS_SHELL_OK;
}

int shell_cwd_abs_from_rel(WuBuOSShellSession *s)
{
    int n;
    if (strcmp(s->cwd_rel, ".") == 0 || s->cwd_rel[0] == '\0') {
        n = snprintf(s->cwd_abs, sizeof(s->cwd_abs), "%s", s->root_real);
    } else {
        n = snprintf(s->cwd_abs, sizeof(s->cwd_abs), "%s/%s",
                     s->root_real, s->cwd_rel);
    }
    if (n < 0 || (size_t)n >= sizeof(s->cwd_abs)) return WUBU_OS_SHELL_EINVAL;
    if (!shell_path_within(s->root_real, s->cwd_abs) ||
        shell_path_within(s->state_real, s->cwd_abs)) {
        return WUBU_OS_SHELL_EDENIED;
    }
    return WUBU_OS_SHELL_OK;
}

static int shell_session_open_into(WuBuOSShellSession *session,
                                   const WuBuOSShellConfig *cfg)
{
    if (!session || !cfg) return WUBU_OS_SHELL_EINVAL;
    int vrc = wubu_os_shell_validate_config(cfg);
    if (vrc != WUBU_OS_SHELL_OK) return vrc;

    memset(session, 0, sizeof(*session));
    session->cfg = *cfg;
    session->journal_fd = -1;
    session->telemetry_fd = -1;
    __atomic_store_n(&session->cancel_requested, 0, __ATOMIC_RELAXED);

    int rc = shell_resolve_dir(cfg->sandbox_root, session->root_real,
                               sizeof(session->root_real), true);
    if (rc != WUBU_OS_SHELL_OK) return rc;
    rc = shell_resolve_dir(cfg->state_dir, session->state_real,
                           sizeof(session->state_real), true);
    if (rc != WUBU_OS_SHELL_OK) return rc;
    if (shell_path_within(session->root_real, session->state_real)) {
        /* Host-owned state is outside the command sandbox by construction. */
        return WUBU_OS_SHELL_EINVAL;
    }
    (void)chmod(session->state_real, 0700);

    if (!shell_join_path(session->session_dir, sizeof(session->session_dir),
                         session->state_real, cfg->session_id)) {
        return WUBU_OS_SHELL_EINVAL;
    }
    if (shell_mkdir_p(session->session_dir, 0700) != 0) return WUBU_OS_SHELL_ESTATE;
    if (!shell_join_path(session->journal_path, sizeof(session->journal_path),
                         session->session_dir, "session.ndjson")) {
        return WUBU_OS_SHELL_EINVAL;
    }
    if (!shell_join_path(session->telemetry_path, sizeof(session->telemetry_path),
                         session->session_dir, "telemetry.ndjson")) {
        return WUBU_OS_SHELL_EINVAL;
    }
    if (!shell_join_path(session->artifact_dir, sizeof(session->artifact_dir),
                         session->session_dir, "artifacts")) {
        return WUBU_OS_SHELL_EINVAL;
    }
    if (shell_mkdir_p(session->artifact_dir, 0700) != 0) return WUBU_OS_SHELL_ESTATE;
    if (!shell_join_path(session->exec_path_dir, sizeof(session->exec_path_dir),
                         session->session_dir, "exec-path")) {
        return WUBU_OS_SHELL_EINVAL;
    }
    session->exec_allow = NULL;
    session->exec_path_ready = false;

    /* Become a child subreaper so background descendants reparent to us. */
    (void)prctl(PR_SET_CHILD_SUBREAPER, 1);

    snprintf(session->cwd_rel, sizeof(session->cwd_rel), ".");
    rc = shell_cwd_abs_from_rel(session);
    if (rc != WUBU_OS_SHELL_OK) return rc;

    /* Recover the committed journal prefix; reject corruption. */
    uint64_t seed = shell_state_seed(cfg->session_id, session->root_real);
    ShellScanReport scan;
    rc = shell_scan_journal(session->journal_path, seed, &scan);
    if (rc != WUBU_OS_SHELL_OK) return rc;
    if (scan.corruption) return WUBU_OS_SHELL_ECORRUPT;

    if (scan.torn_bytes > 0u) {
        int tfd = open(session->journal_path, O_WRONLY);
        if (tfd < 0) return WUBU_OS_SHELL_ESTATE;
        if (ftruncate(tfd, (off_t)scan.truncate_to) != 0) {
            close(tfd);
            return WUBU_OS_SHELL_ESTATE;
        }
        close(tfd);
        session->recover_rolled_back = 1u;
        session->recover_torn_bytes = scan.torn_bytes;
    }
    session->seq = scan.last_seq;
    session->state_hash = scan.state_hash;
    session->journal_records = scan.records;
    snprintf(session->cwd_rel, sizeof(session->cwd_rel), "%s", scan.cwd);
    session->recovered = (scan.records > 0u || scan.torn_bytes > 0u);
    rc = shell_cwd_abs_from_rel(session);
    if (rc != WUBU_OS_SHELL_OK) return rc;

    session->journal_fd = open(session->journal_path,
                               O_WRONLY | O_CREAT | O_APPEND, 0600);
    if (session->journal_fd < 0) return WUBU_OS_SHELL_ESTATE;
    if (cfg->telemetry_enabled) {
        session->telemetry_fd = open(session->telemetry_path,
                                     O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (session->telemetry_fd < 0) {
            close(session->journal_fd);
            session->journal_fd = -1;
            return WUBU_OS_SHELL_ESTATE;
        }
    }
    session->journal_bytes = 0u;
    session->stats.journal_records = session->journal_records;
    session->stats.state_hash = session->state_hash;
    if (cfg->exec_interpreter[0] == '/') {
        rc = shell_init_implicit_exec(session);
        if (rc != WUBU_OS_SHELL_OK) {
            if (session->telemetry_fd >= 0) {
                close(session->telemetry_fd);
                session->telemetry_fd = -1;
            }
            close(session->journal_fd);
            session->journal_fd = -1;
            return rc;
        }
        rc = shell_exec_path_rebuild(session, &session->implicit_exec);
        if (rc != WUBU_OS_SHELL_OK) {
            wubu_os_exec_allow_destroy(&session->implicit_exec);
            session->implicit_exec_ready = false;
            if (session->telemetry_fd >= 0) {
                close(session->telemetry_fd);
                session->telemetry_fd = -1;
            }
            close(session->journal_fd);
            session->journal_fd = -1;
            return rc;
        }
    }
    session->ready = true;
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_session_create(WuBuOSShellSession **out,
                                 const WuBuOSShellConfig *cfg)
{
    if (out == NULL || cfg == NULL) return WUBU_OS_SHELL_EINVAL;
    *out = NULL;
    WuBuOSShellSession *session = calloc(1u, sizeof(*session));
    if (session == NULL) return WUBU_OS_SHELL_EINVAL;
    int rc = shell_session_open_into(session, cfg);
    if (rc != WUBU_OS_SHELL_OK) {
        free(session);
        return rc;
    }
    *out = session;
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_session_attach_exec_allow(WuBuOSShellSession *session,
                                            WuBuOSExecAllow *exec_allow)
{
    if (!session || !session->ready) return WUBU_OS_SHELL_ESTATE;
    session->exec_allow = exec_allow;
    session->exec_path_ready = false;
    WuBuOSExecAllow *effective = shell_effective_policy(session);
    if (!effective) return WUBU_OS_SHELL_OK;
    return shell_exec_path_rebuild(session, effective);
}

int wubu_os_shell_session_attach_seccomp(WuBuOSShellSession *session,
                                         const WuBuOSSeccompPolicy *policy)
{
    if (!session || !session->ready) return WUBU_OS_SHELL_ESTATE;
    session->seccomp_policy = policy;
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_session_attach_landlock(WuBuOSShellSession *session,
                                          WuBuOSLandlockDomain *domain)
{
    if (!session || !session->ready) return WUBU_OS_SHELL_ESTATE;
    session->landlock_domain = domain;
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_session_attach_proc_group(WuBuOSShellSession *session,
                                            WuBuOSProcGroup *group,
                                            uint64_t task_id)
{
    if (!session || !session->ready) return WUBU_OS_SHELL_ESTATE;
    session->proc_group = group;
    session->proc_group_task_id = task_id;
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_session_attach_taint(WuBuOSShellSession *session,
                                       WuBuOSTaintLog *log,
                                       const char *task_id)
{
    if (!session || !session->ready) return WUBU_OS_SHELL_ESTATE;
    if (!log) {
        session->taint_log = NULL;
        memset(session->taint_task_id, 0, sizeof(session->taint_task_id));
        return WUBU_OS_SHELL_OK;
    }
    if (!log->ready || !task_id || task_id[0] == '\0') {
        return WUBU_OS_SHELL_EINVAL;
    }
    if (strlen(task_id) >= sizeof(session->taint_task_id)) {
        return WUBU_OS_SHELL_EINVAL;
    }
    session->taint_log = log;
    memset(session->taint_task_id, 0, sizeof(session->taint_task_id));
    snprintf(session->taint_task_id, sizeof(session->taint_task_id), "%s",
             task_id);
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_session_attach_approval(WuBuOSShellSession *session,
                                          WuBuOSApprovalEngine *engine,
                                          const WuBuOSShellApprovalConfig *cfg)
{
    if (!session || !session->ready) return WUBU_OS_SHELL_ESTATE;
    if (!engine) {
        session->approval_engine = NULL;
        memset(&session->approval_cfg, 0, sizeof(session->approval_cfg));
        return WUBU_OS_SHELL_OK;
    }
    if (!cfg || !engine->ready || cfg->effect_kind == 0u ||
        !cfg->classify || !cfg->lookup) {
        return WUBU_OS_SHELL_EINVAL;
    }
    if (!memchr(cfg->approver, '\0', WUBU_OS_APPROVAL_NAME_MAX)) {
        return WUBU_OS_SHELL_EINVAL;
    }
    if (cfg->require_approver && cfg->approver[0] == '\0') {
        return WUBU_OS_SHELL_EINVAL;
    }
    session->approval_engine = engine;
    session->approval_cfg = *cfg;
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_session_cancel(WuBuOSShellSession *session)
{
    if (!session) return WUBU_OS_SHELL_EINVAL;
    __atomic_store_n(&session->cancel_requested, 1, __ATOMIC_RELAXED);
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_session_close(WuBuOSShellSession *session)
{
    if (!session) return WUBU_OS_SHELL_EINVAL;
    if (session->journal_fd >= 0) {
        (void)fsync(session->journal_fd);
        close(session->journal_fd);
        session->journal_fd = -1;
    }
    if (session->telemetry_fd >= 0) {
        (void)fsync(session->telemetry_fd);
        close(session->telemetry_fd);
        session->telemetry_fd = -1;
    }
    if (session->implicit_exec_ready) {
        wubu_os_exec_allow_destroy(&session->implicit_exec);
        session->implicit_exec_ready = false;
    }
    session->exec_allow = NULL;
    session->seccomp_policy = NULL;
    session->landlock_domain = NULL;
    session->proc_group = NULL;
    session->proc_group_task_id = 0u;
    session->taint_log = NULL;
    memset(session->taint_task_id, 0, sizeof(session->taint_task_id));
    session->approval_engine = NULL;
    memset(&session->approval_cfg, 0, sizeof(session->approval_cfg));
    session->exec_path_ready = false;
    session->ready = false;
    return WUBU_OS_SHELL_OK;
}

void wubu_os_shell_session_destroy(WuBuOSShellSession *session)
{
    if (session == NULL) return;
    (void)wubu_os_shell_session_close(session);
    free(session);
}
