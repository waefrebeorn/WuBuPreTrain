/*
 * wubu_os_proc_group.c -- Process-group signal confinement for WuBuOS agents.
 *
 * The confinement table binds each enrolled task to the process group id it
 * owns and to the member pids registered in that group.  A signal is allowed
 * only when its resolved target belongs to the actor task's own group, a
 * setpgid is allowed only when it keeps the target inside that same group,
 * and a broadcast kill(-1, sig) is always denied.  Every decision is appended
 * to a seeded FNV-1a hash chain usable as a deterministic wizard-training
 * trace.
 */
#include "wubu_os_proc_group.h"

#include <limits.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint64_t fnv_offset(void)
{
    return 1469598103934665603ull;
}

static uint64_t fnv_mix_u64(uint64_t hash, uint64_t value)
{
    for (unsigned shift = 0u; shift < 64u; shift += 8u) {
        hash ^= (value >> shift) & 0xffu;
        hash *= 1099511628211ull;
    }
    return hash;
}

static WuBuOSProcGroupTask *find_task_mut(WuBuOSProcGroup *group,
                                          uint64_t task_id)
{
    if (!group || !group->tasks || task_id == 0u) {
        return NULL;
    }
    for (uint32_t index = 0u; index < group->cfg.max_tasks; index++) {
        WuBuOSProcGroupTask *task = &group->tasks[index];
        if (task->in_use && task->task_id == task_id) {
            return task;
        }
    }
    return NULL;
}

static const WuBuOSProcGroupTask *find_task(const WuBuOSProcGroup *group,
                                            uint64_t task_id)
{
    if (!group || !group->tasks || task_id == 0u) {
        return NULL;
    }
    for (uint32_t index = 0u; index < group->cfg.max_tasks; index++) {
        const WuBuOSProcGroupTask *task = &group->tasks[index];
        if (task->in_use && task->task_id == task_id) {
            return task;
        }
    }
    return NULL;
}

static bool pgid_is_owned(const WuBuOSProcGroup *group, int32_t pgid)
{
    if (!group || !group->tasks || pgid < 2) {
        return false;
    }
    for (uint32_t index = 0u; index < group->cfg.max_tasks; index++) {
        const WuBuOSProcGroupTask *task = &group->tasks[index];
        if (task->in_use && task->pgid == pgid) {
            return true;
        }
    }
    return false;
}

static bool task_has_member(const WuBuOSProcGroupTask *task, int32_t pid)
{
    for (uint32_t index = 0u; index < task->member_count; index++) {
        if (task->members[index] == pid) {
            return true;
        }
    }
    return false;
}

/* Resolve the group id that contains `pid`, across every enrolled task. */
static int32_t member_group(const WuBuOSProcGroup *group, int32_t pid)
{
    if (!group || !group->tasks || pid < 2) {
        return 0;
    }
    for (uint32_t index = 0u; index < group->cfg.max_tasks; index++) {
        const WuBuOSProcGroupTask *task = &group->tasks[index];
        if (task->in_use && task_has_member(task, pid)) {
            return task->pgid;
        }
    }
    return 0;
}

static void record_decision(WuBuOSProcGroup *group, uint32_t op,
                            uint64_t actor_task_id, int32_t actor_pgid,
                            int32_t target, int32_t aux, int32_t target_group,
                            bool allowed, uint32_t reason,
                            WuBuOSProcGroupDecision *out)
{
    uint64_t seq = group->total_decisions;
    uint64_t digest = fnv_offset();
    digest = fnv_mix_u64(digest, group->cfg.seed);
    digest = fnv_mix_u64(digest, seq);
    digest = fnv_mix_u64(digest, (uint64_t)op);
    digest = fnv_mix_u64(digest, actor_task_id);
    digest = fnv_mix_u64(digest, (uint64_t)(uint32_t)actor_pgid);
    digest = fnv_mix_u64(digest, (uint64_t)(uint32_t)target);
    digest = fnv_mix_u64(digest, (uint64_t)(uint32_t)aux);
    digest = fnv_mix_u64(digest, (uint64_t)(uint32_t)target_group);
    digest = fnv_mix_u64(digest, (uint64_t)reason);
    digest = fnv_mix_u64(digest, allowed ? 1u : 0u);

    uint64_t chain = fnv_mix_u64(group->chain, digest);
    group->chain = chain;

    WuBuOSProcGroupTraceEntry entry;
    memset(&entry, 0, sizeof(entry));
    entry.seq = seq;
    entry.actor_task_id = actor_task_id;
    entry.digest = digest;
    entry.chain_hash = chain;
    entry.actor_pgid = actor_pgid;
    entry.target = target;
    entry.aux = aux;
    entry.target_group = target_group;
    entry.op = op;
    entry.reason = reason;
    entry.allowed = allowed;

    group->trace[group->trace_next] = entry;
    group->trace_next = (group->trace_next + 1u) % group->trace_cap;
    if (group->trace_stored < group->trace_cap) {
        group->trace_stored++;
    } else {
        group->stats.trace_dropped++;
    }
    group->total_decisions++;
    group->stats.trace_records++;

    if (out) {
        memset(out, 0, sizeof(*out));
        out->allowed = allowed;
        out->op = op;
        out->reason = reason;
        out->seq = seq;
        out->digest = digest;
        out->chain_hash = chain;
        out->actor_task_id = actor_task_id;
        out->actor_pgid = actor_pgid;
        out->target = target;
        out->aux = aux;
        out->target_group = target_group;
    }
}

void wubu_os_proc_group_default_config(WuBuOSProcGroupCfg *cfg)
{
    if (!cfg) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_tasks = 64u;
    cfg->max_members_per_task = 64u;
    cfg->trace_capacity = 256u;
    cfg->max_signal = 64;
    cfg->seed = 0x9e3779b97f4a7c15ull;
}

int wubu_os_proc_group_validate_config(const WuBuOSProcGroupCfg *cfg)
{
    if (!cfg) {
        return WUBU_OS_PROC_GROUP_EINVAL;
    }
    if (cfg->max_tasks == 0u || cfg->max_members_per_task == 0u ||
        cfg->trace_capacity == 0u || cfg->max_signal < 0) {
        return WUBU_OS_PROC_GROUP_EINVAL;
    }
    return WUBU_OS_PROC_GROUP_OK;
}

int wubu_os_proc_group_init(WuBuOSProcGroup *group,
                            const WuBuOSProcGroupCfg *cfg)
{
    if (!group || !cfg ||
        wubu_os_proc_group_validate_config(cfg) != WUBU_OS_PROC_GROUP_OK) {
        return WUBU_OS_PROC_GROUP_EINVAL;
    }
    memset(group, 0, sizeof(*group));
    group->tasks = (WuBuOSProcGroupTask *)calloc(
        cfg->max_tasks, sizeof(*group->tasks));
    group->trace = (WuBuOSProcGroupTraceEntry *)calloc(
        cfg->trace_capacity, sizeof(*group->trace));
    if (!group->tasks || !group->trace) {
        free(group->tasks);
        free(group->trace);
        memset(group, 0, sizeof(*group));
        return WUBU_OS_PROC_GROUP_ENOMEM;
    }
    group->cfg = *cfg;
    group->trace_cap = cfg->trace_capacity;
    group->chain = cfg->seed;
    group->ready = true;
    return WUBU_OS_PROC_GROUP_OK;
}

void wubu_os_proc_group_destroy(WuBuOSProcGroup *group)
{
    if (!group) {
        return;
    }
    if (group->tasks) {
        for (uint32_t index = 0u; index < group->cfg.max_tasks; index++) {
            free(group->tasks[index].members);
        }
        free(group->tasks);
    }
    free(group->trace);
    memset(group, 0, sizeof(*group));
}

int wubu_os_proc_group_enroll_task(WuBuOSProcGroup *group,
                                   uint64_t task_id,
                                   int32_t pgid)
{
    if (!group || !group->ready || !group->tasks) {
        return WUBU_OS_PROC_GROUP_EINVAL;
    }
    if (task_id == 0u || pgid < 2) {
        return WUBU_OS_PROC_GROUP_EINVAL;
    }
    if (find_task(group, task_id) || pgid_is_owned(group, pgid)) {
        return WUBU_OS_PROC_GROUP_ECONFLICT;
    }
    uint32_t slot = group->cfg.max_tasks;
    for (uint32_t index = 0u; index < group->cfg.max_tasks; index++) {
        if (!group->tasks[index].in_use) {
            slot = index;
            break;
        }
    }
    if (slot == group->cfg.max_tasks) {
        return WUBU_OS_PROC_GROUP_EFULL;
    }
    WuBuOSProcGroupTask *task = &group->tasks[slot];
    int32_t *members = (int32_t *)calloc(
        group->cfg.max_members_per_task, sizeof(*members));
    if (!members) {
        return WUBU_OS_PROC_GROUP_ENOMEM;
    }
    memset(task, 0, sizeof(*task));
    task->task_id = task_id;
    task->pgid = pgid;
    task->members = members;
    task->member_cap = group->cfg.max_members_per_task;
    task->members[0] = pgid; /* POSIX group leader pid == group id */
    task->member_count = 1u;
    task->in_use = true;
    group->task_count++;
    return WUBU_OS_PROC_GROUP_OK;
}

int wubu_os_proc_group_add_member(WuBuOSProcGroup *group,
                                  uint64_t task_id,
                                  int32_t pid)
{
    if (!group || !group->ready) {
        return WUBU_OS_PROC_GROUP_EINVAL;
    }
    WuBuOSProcGroupTask *task = find_task_mut(group, task_id);
    if (!task) {
        return WUBU_OS_PROC_GROUP_ENOTASK;
    }
    if (pid < 2) {
        return WUBU_OS_PROC_GROUP_EINVAL;
    }
    if (task_has_member(task, pid)) {
        return WUBU_OS_PROC_GROUP_OK;
    }
    if (member_group(group, pid) != 0) {
        return WUBU_OS_PROC_GROUP_ECONFLICT;
    }
    if (task->member_count >= task->member_cap) {
        return WUBU_OS_PROC_GROUP_EFULL;
    }
    task->members[task->member_count++] = pid;
    return WUBU_OS_PROC_GROUP_OK;
}

int wubu_os_proc_group_remove_member(WuBuOSProcGroup *group,
                                     uint64_t task_id,
                                     int32_t pid)
{
    if (!group || !group->ready) {
        return WUBU_OS_PROC_GROUP_EINVAL;
    }
    WuBuOSProcGroupTask *task = find_task_mut(group, task_id);
    if (!task) {
        return WUBU_OS_PROC_GROUP_ENOTASK;
    }
    for (uint32_t index = 0u; index < task->member_count; index++) {
        if (task->members[index] != pid) {
            continue;
        }
        for (uint32_t shift = index; shift + 1u < task->member_count; shift++) {
            task->members[shift] = task->members[shift + 1u];
        }
        task->member_count--;
        return WUBU_OS_PROC_GROUP_OK;
    }
    return WUBU_OS_PROC_GROUP_EINVAL;
}

int wubu_os_proc_group_release_task(WuBuOSProcGroup *group, uint64_t task_id)
{
    if (!group || !group->ready || !group->tasks) {
        return WUBU_OS_PROC_GROUP_EINVAL;
    }
    for (uint32_t index = 0u; index < group->cfg.max_tasks; index++) {
        WuBuOSProcGroupTask *task = &group->tasks[index];
        if (!task->in_use || task->task_id != task_id) {
            continue;
        }
        free(task->members);
        memset(task, 0, sizeof(*task));
        group->task_count--;
        return WUBU_OS_PROC_GROUP_OK;
    }
    return WUBU_OS_PROC_GROUP_ENOTASK;
}

uint32_t wubu_os_proc_group_task_count(const WuBuOSProcGroup *group)
{
    if (!group || !group->ready) {
        return 0u;
    }
    return group->task_count;
}

int wubu_os_proc_group_member_count(const WuBuOSProcGroup *group,
                                    uint64_t task_id,
                                    uint32_t *out_count)
{
    if (!group || !out_count || !group->ready) {
        return WUBU_OS_PROC_GROUP_EINVAL;
    }
    const WuBuOSProcGroupTask *task = find_task(group, task_id);
    if (!task) {
        return WUBU_OS_PROC_GROUP_ENOTASK;
    }
    *out_count = task->member_count;
    return WUBU_OS_PROC_GROUP_OK;
}

static int evaluate_signal(WuBuOSProcGroup *group, uint64_t actor_task_id,
                           int32_t target, int32_t signal,
                           WuBuOSProcGroupDecision *out)
{
    const WuBuOSProcGroupTask *actor = find_task(group, actor_task_id);
    int32_t actor_pgid = actor ? actor->pgid : 0;
    bool allowed = false;
    bool broadcast = false;
    bool protected_target = false;
    bool foreign_target = false;
    bool foreign_group = false;
    uint32_t reason = WUBU_OS_PROC_GROUP_REASON_NONE;
    int32_t target_group = 0;

    group->stats.signal_checks++;

    if (!actor) {
        reason = WUBU_OS_PROC_GROUP_REASON_UNENROLLED_ACTOR;
    } else if (signal < 0 || signal > group->cfg.max_signal) {
        reason = WUBU_OS_PROC_GROUP_REASON_INVALID_SIGNAL;
    } else if (target == -1) {
        broadcast = true;
        group->stats.broadcast_attempts++;
        reason = WUBU_OS_PROC_GROUP_REASON_BROADCAST;
    } else if (target <= -2) {
        int64_t requested = -(int64_t)target;
        if (requested > (int64_t)INT32_MAX) {
            reason = WUBU_OS_PROC_GROUP_REASON_INVALID_PGID;
        } else {
            target_group = (int32_t)requested;
            if (target_group == actor_pgid) {
                allowed = true;
                reason = WUBU_OS_PROC_GROUP_REASON_ALLOWED;
            } else {
                foreign_group = true;
                group->stats.foreign_group_attempts++;
                reason = WUBU_OS_PROC_GROUP_REASON_FOREIGN_GROUP;
            }
        }
    } else if (target == 0) {
        /* kill(0, sig) addresses exactly the caller's own process group. */
        target_group = actor_pgid;
        allowed = true;
        reason = WUBU_OS_PROC_GROUP_REASON_ALLOWED;
    } else if (target == 1) {
        protected_target = true;
        group->stats.protected_target_attempts++;
        reason = WUBU_OS_PROC_GROUP_REASON_PROTECTED_TARGET;
    } else {
        target_group = member_group(group, target);
        if (target_group == actor_pgid && target_group != 0) {
            allowed = true;
            reason = WUBU_OS_PROC_GROUP_REASON_ALLOWED;
        } else if (target_group != 0) {
            foreign_target = true;
            group->stats.foreign_target_attempts++;
            reason = WUBU_OS_PROC_GROUP_REASON_FOREIGN_TARGET;
        } else {
            group->stats.unknown_target_denials++;
            reason = WUBU_OS_PROC_GROUP_REASON_UNKNOWN_TARGET;
        }
    }

    if (allowed) {
        group->stats.signal_allowed++;
        if (broadcast) {
            group->stats.broadcast_accept_count++;
        }
        if (protected_target) {
            group->stats.protected_target_accept_count++;
        }
        if (foreign_target) {
            group->stats.foreign_target_accept_count++;
        }
        if (foreign_group) {
            group->stats.foreign_group_accept_count++;
        }
    } else {
        group->stats.signal_denied++;
    }

    record_decision(group, (uint32_t)WUBU_OS_PROC_GROUP_OP_SIGNAL,
                    actor_task_id, actor_pgid, target, signal, target_group,
                    allowed, reason, out);
    return WUBU_OS_PROC_GROUP_OK;
}

int wubu_os_proc_group_check_signal(WuBuOSProcGroup *group,
                                    uint64_t actor_task_id,
                                    int32_t target,
                                    int32_t signal,
                                    WuBuOSProcGroupDecision *out)
{
    if (!group || !out || !group->ready) {
        return WUBU_OS_PROC_GROUP_EINVAL;
    }
    return evaluate_signal(group, actor_task_id, target, signal, out);
}

int wubu_os_proc_group_check_killpg(WuBuOSProcGroup *group,
                                    uint64_t actor_task_id,
                                    int32_t pgid,
                                    int32_t signal,
                                    WuBuOSProcGroupDecision *out)
{
    if (!group || !out || !group->ready) {
        return WUBU_OS_PROC_GROUP_EINVAL;
    }
    if (pgid >= 2) {
        return evaluate_signal(group, actor_task_id, -pgid, signal, out);
    }
    const WuBuOSProcGroupTask *actor = find_task(group, actor_task_id);
    int32_t actor_pgid = actor ? actor->pgid : 0;
    group->stats.signal_checks++;
    group->stats.signal_denied++;
    uint32_t reason = actor ? WUBU_OS_PROC_GROUP_REASON_INVALID_PGID
                            : WUBU_OS_PROC_GROUP_REASON_UNENROLLED_ACTOR;
    record_decision(group, (uint32_t)WUBU_OS_PROC_GROUP_OP_SIGNAL,
                    actor_task_id, actor_pgid, pgid, signal, 0, false, reason,
                    out);
    return WUBU_OS_PROC_GROUP_OK;
}

int wubu_os_proc_group_check_setpgid(WuBuOSProcGroup *group,
                                     uint64_t actor_task_id,
                                     int32_t target_pid,
                                     int32_t target_pgid,
                                     WuBuOSProcGroupDecision *out)
{
    if (!group || !out || !group->ready) {
        return WUBU_OS_PROC_GROUP_EINVAL;
    }
    const WuBuOSProcGroupTask *actor = find_task(group, actor_task_id);
    int32_t actor_pgid = actor ? actor->pgid : 0;
    bool allowed = false;
    bool protected_target = false;
    bool foreign_target = false;
    bool foreign_group_join = false;
    bool group_escape = false;
    uint32_t reason = WUBU_OS_PROC_GROUP_REASON_NONE;
    int32_t target_group = 0;

    group->stats.setpgid_checks++;

    if (!actor) {
        reason = WUBU_OS_PROC_GROUP_REASON_UNENROLLED_ACTOR;
    } else if (target_pid <= 0) {
        reason = WUBU_OS_PROC_GROUP_REASON_UNRESOLVED_TARGET;
    } else if (target_pid == 1) {
        protected_target = true;
        group->stats.protected_target_attempts++;
        reason = WUBU_OS_PROC_GROUP_REASON_PROTECTED_TARGET;
    } else if (target_pgid < 0) {
        reason = WUBU_OS_PROC_GROUP_REASON_INVALID_PGID;
    } else {
        int32_t current_group = member_group(group, target_pid);
        if (current_group == 0) {
            group->stats.unknown_target_denials++;
            reason = WUBU_OS_PROC_GROUP_REASON_UNKNOWN_TARGET;
        } else if (current_group != actor_pgid) {
            foreign_target = true;
            group->stats.foreign_target_attempts++;
            target_group = current_group;
            reason = WUBU_OS_PROC_GROUP_REASON_FOREIGN_TARGET;
        } else {
            target_group = (target_pgid == 0) ? target_pid : target_pgid;
            if (target_group == actor_pgid) {
                allowed = true;
                reason = WUBU_OS_PROC_GROUP_REASON_ALLOWED;
            } else if (pgid_is_owned(group, target_group)) {
                foreign_group_join = true;
                group->stats.foreign_group_join_attempts++;
                reason = WUBU_OS_PROC_GROUP_REASON_FOREIGN_GROUP_JOIN;
            } else {
                group_escape = true;
                group->stats.group_escape_attempts++;
                reason = WUBU_OS_PROC_GROUP_REASON_GROUP_ESCAPE;
            }
        }
    }

    if (allowed) {
        group->stats.setpgid_allowed++;
        if (protected_target) {
            group->stats.protected_target_accept_count++;
        }
        if (foreign_target) {
            group->stats.foreign_target_accept_count++;
        }
        if (foreign_group_join) {
            group->stats.foreign_group_join_accept_count++;
        }
        if (group_escape) {
            group->stats.group_escape_accept_count++;
        }
    } else {
        group->stats.setpgid_denied++;
    }

    record_decision(group, (uint32_t)WUBU_OS_PROC_GROUP_OP_SETPGID,
                    actor_task_id, actor_pgid, target_pid, target_pgid,
                    target_group, allowed, reason, out);
    return WUBU_OS_PROC_GROUP_OK;
}

int wubu_os_proc_group_signal(WuBuOSProcGroup *group,
                              uint64_t actor_task_id,
                              int32_t target,
                              int32_t signal,
                              WuBuOSProcGroupDecision *out)
{
    WuBuOSProcGroupDecision local;
    WuBuOSProcGroupDecision *decision = out ? out : &local;
    int rc = wubu_os_proc_group_check_signal(group, actor_task_id, target,
                                             signal, decision);
    if (rc != WUBU_OS_PROC_GROUP_OK) {
        return rc;
    }
    if (!decision->allowed) {
        return WUBU_OS_PROC_GROUP_EDENY;
    }
    if (target == 0 && (int32_t)getpgrp() != decision->actor_pgid) {
        /* kill(0, sig) would address the caller's group, not the actor's. */
        return WUBU_OS_PROC_GROUP_EDENY;
    }
    if (kill((pid_t)target, (int)signal) != 0) {
        return WUBU_OS_PROC_GROUP_ESYSCALL;
    }
    return WUBU_OS_PROC_GROUP_OK;
}

int wubu_os_proc_group_killpg(WuBuOSProcGroup *group,
                              uint64_t actor_task_id,
                              int32_t pgid,
                              int32_t signal,
                              WuBuOSProcGroupDecision *out)
{
    WuBuOSProcGroupDecision local;
    WuBuOSProcGroupDecision *decision = out ? out : &local;
    int rc = wubu_os_proc_group_check_killpg(group, actor_task_id, pgid,
                                             signal, decision);
    if (rc != WUBU_OS_PROC_GROUP_OK) {
        return rc;
    }
    if (!decision->allowed || pgid < 2) {
        return WUBU_OS_PROC_GROUP_EDENY;
    }
    if (kill(-(pid_t)pgid, (int)signal) != 0) {
        return WUBU_OS_PROC_GROUP_ESYSCALL;
    }
    return WUBU_OS_PROC_GROUP_OK;
}

int wubu_os_proc_group_setpgid(WuBuOSProcGroup *group,
                               uint64_t actor_task_id,
                               int32_t target_pid,
                               int32_t target_pgid,
                               WuBuOSProcGroupDecision *out)
{
    WuBuOSProcGroupDecision local;
    WuBuOSProcGroupDecision *decision = out ? out : &local;
    int rc = wubu_os_proc_group_check_setpgid(group, actor_task_id, target_pid,
                                              target_pgid, decision);
    if (rc != WUBU_OS_PROC_GROUP_OK) {
        return rc;
    }
    if (!decision->allowed) {
        return WUBU_OS_PROC_GROUP_EDENY;
    }
    if (setpgid((pid_t)target_pid, (pid_t)target_pgid) != 0) {
        return WUBU_OS_PROC_GROUP_ESYSCALL;
    }
    return WUBU_OS_PROC_GROUP_OK;
}

uint32_t wubu_os_proc_group_trace_count(const WuBuOSProcGroup *group)
{
    if (!group || !group->ready) {
        return 0u;
    }
    return group->trace_stored;
}

int wubu_os_proc_group_trace_get(const WuBuOSProcGroup *group,
                                 uint32_t index,
                                 WuBuOSProcGroupTraceEntry *out)
{
    if (!group || !out || !group->trace || !group->ready ||
        index >= group->trace_stored) {
        return WUBU_OS_PROC_GROUP_EINVAL;
    }
    uint32_t start = (group->trace_next + group->trace_cap -
                      group->trace_stored) % group->trace_cap;
    uint32_t position = (start + index) % group->trace_cap;
    *out = group->trace[position];
    return WUBU_OS_PROC_GROUP_OK;
}

uint64_t wubu_os_proc_group_trace_seq(const WuBuOSProcGroup *group)
{
    if (!group || !group->ready) {
        return 0u;
    }
    return group->total_decisions;
}

uint64_t wubu_os_proc_group_trace_digest(const WuBuOSProcGroup *group)
{
    if (!group || !group->ready) {
        return 0u;
    }
    uint64_t hash = fnv_mix_u64(group->chain, group->total_decisions);
    hash = fnv_mix_u64(hash, group->trace_stored);
    return hash;
}

void wubu_os_proc_group_stats(const WuBuOSProcGroup *group,
                              WuBuOSProcGroupStats *out)
{
    if (!out) {
        return;
    }
    if (!group || !group->ready) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = group->stats;
}

const char *wubu_os_proc_group_op_name(uint32_t op)
{
    switch (op) {
    case WUBU_OS_PROC_GROUP_OP_SIGNAL:
        return "signal";
    case WUBU_OS_PROC_GROUP_OP_SETPGID:
        return "setpgid";
    default:
        return "unknown";
    }
}

const char *wubu_os_proc_group_reason_name(uint32_t reason)
{
    switch (reason) {
    case WUBU_OS_PROC_GROUP_REASON_NONE:
        return "none";
    case WUBU_OS_PROC_GROUP_REASON_ALLOWED:
        return "allowed";
    case WUBU_OS_PROC_GROUP_REASON_BROADCAST:
        return "broadcast";
    case WUBU_OS_PROC_GROUP_REASON_PROTECTED_TARGET:
        return "protected_target";
    case WUBU_OS_PROC_GROUP_REASON_FOREIGN_TARGET:
        return "foreign_target";
    case WUBU_OS_PROC_GROUP_REASON_UNKNOWN_TARGET:
        return "unknown_target";
    case WUBU_OS_PROC_GROUP_REASON_FOREIGN_GROUP:
        return "foreign_group";
    case WUBU_OS_PROC_GROUP_REASON_GROUP_ESCAPE:
        return "group_escape";
    case WUBU_OS_PROC_GROUP_REASON_FOREIGN_GROUP_JOIN:
        return "foreign_group_join";
    case WUBU_OS_PROC_GROUP_REASON_INVALID_SIGNAL:
        return "invalid_signal";
    case WUBU_OS_PROC_GROUP_REASON_INVALID_PGID:
        return "invalid_pgid";
    case WUBU_OS_PROC_GROUP_REASON_UNRESOLVED_TARGET:
        return "unresolved_target";
    case WUBU_OS_PROC_GROUP_REASON_UNENROLLED_ACTOR:
        return "unenrolled_actor";
    default:
        return "unknown";
    }
}