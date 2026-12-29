/*
 * wubu_os_task_stop.c -- WuBuOS task stop bound to the real process identity.
 *
 * Identity is the Linux /proc pair (pid, start-time ticks) plus the boot id.
 * A pid alone is never trusted: after exit the kernel may reuse it for an
 * unrelated process, and signalling that process would be a misbind.  Binding
 * walks the live process tree (descendants by exact parent identity, plus the
 * session/process group when the root leads one) and records the deepest live
 * descendant as the task's real process.
 */
#include "wubu_os_task_stop.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define WUBU_OS_TASK_STOP_PATH_MAX 64u
#define WUBU_OS_TASK_STOP_STAT_MAX 1024u

typedef struct {
    pid_t    pid;
    pid_t    ppid;
    pid_t    pgrp;
    pid_t    sid;
    char     state;
    uint64_t start_ticks;
} WuBuOsProcSample;

struct WuBuOsTaskStopEntry {
    bool     valid;
    uint64_t task_id;
    pid_t    root_pid;
    pid_t    real_pid;
    pid_t    pgid;
    pid_t    sid;
    WuBuOsProcessIdentity root_ident;
    WuBuOsProcessIdentity real_ident;
    WuBuOsProcessIdentity *members;
    uint32_t member_count;
    uint32_t member_cap;
    bool     stopped;
    uint64_t stop_count;
};

static uint64_t monotonic_ms(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000u + (uint64_t)ts.tv_nsec / 1000000u;
}

static void sleep_ms(uint32_t ms)
{
    if (ms == 0u) return;
    struct timespec ts;
    ts.tv_sec = (time_t)(ms / 1000u);
    ts.tv_nsec = (long)(ms % 1000u) * 1000000L;
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {
        /* finish the configured poll interval */
    }
}

static int read_boot_id(char *out, size_t cap)
{
    if (!out || cap < WUBU_OS_TASK_STOP_BOOT_ID_MAX) return WUBU_OS_EINVAL;
    FILE *f = fopen("/proc/sys/kernel/random/boot_id", "r");
    if (!f) return WUBU_OS_TASK_STOP_EUNSUPPORTED;
    if (!fgets(out, (int)cap, f)) {
        fclose(f);
        return WUBU_OS_TASK_STOP_EUNSUPPORTED;
    }
    fclose(f);
    size_t len = strlen(out);
    while (len > 0u && (out[len - 1u] == '\n' || out[len - 1u] == '\r')) {
        out[--len] = '\0';
    }
    if (len == 0u) return WUBU_OS_TASK_STOP_EUNSUPPORTED;
    return WUBU_OS_OK;
}

static int read_proc_sample(pid_t pid, WuBuOsProcSample *out)
{
    if (pid <= 0 || !out) return WUBU_OS_EINVAL;
    char path[WUBU_OS_TASK_STOP_PATH_MAX];
    int n = snprintf(path, sizeof(path), "/proc/%ld/stat", (long)pid);
    if (n <= 0 || (size_t)n >= sizeof(path)) return WUBU_OS_EINVAL;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return WUBU_OS_TASK_STOP_EUNSUPPORTED;
    char buf[WUBU_OS_TASK_STOP_STAT_MAX];
    ssize_t got = read(fd, buf, sizeof(buf) - 1u);
    close(fd);
    if (got <= 0) return WUBU_OS_TASK_STOP_EUNSUPPORTED;
    buf[got] = '\0';

    char *rp = strrchr(buf, ')');
    if (!rp || rp[1] != ' ') return WUBU_OS_EINVAL;
    char *p = rp + 2;
    char state = *p;
    if (state == '\0') return WUBU_OS_EINVAL;
    p++;

    unsigned long long fields[19];
    for (size_t i = 0; i < 19u; i++) {
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\0') return WUBU_OS_EINVAL;
        char *end = NULL;
        errno = 0;
        unsigned long long value = strtoull(p, &end, 10);
        if (end == p || errno != 0) return WUBU_OS_EINVAL;
        fields[i] = value;
        p = end;
    }

    out->pid = pid;
    out->state = state;
    out->ppid = (pid_t)fields[0];
    out->pgrp = (pid_t)fields[1];
    out->sid = (pid_t)fields[2];
    out->start_ticks = (uint64_t)fields[18];
    return WUBU_OS_OK;
}

static bool proc_state_live(char state)
{
    return state != 'Z' && state != 'X' && state != 'x';
}

void wubu_os_task_stop_default_config(WuBuOsTaskStopConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_tasks = 64u;
    cfg->max_tree_members = 64u;
    cfg->poll_ms = 5u;
    cfg->term_grace_ms = 200u;
    cfg->kill_grace_ms = 200u;
    cfg->term_signal = SIGTERM;
    cfg->kill_signal = SIGKILL;
}

int wubu_os_task_stop_validate_config(const WuBuOsTaskStopConfig *cfg)
{
    if (!cfg) return WUBU_OS_EINVAL;
    if (cfg->max_tasks == 0u) return WUBU_OS_EINVAL;
    if (cfg->max_tree_members == 0u) return WUBU_OS_EINVAL;
    if (cfg->poll_ms == 0u) return WUBU_OS_EINVAL;
    if (cfg->term_signal <= 0 || cfg->kill_signal <= 0) return WUBU_OS_EINVAL;
    if (cfg->term_signal == cfg->kill_signal) return WUBU_OS_EINVAL;
    return WUBU_OS_OK;
}

int wubu_os_task_stop_init(WuBuOsTaskStopRegistry *reg,
                           const WuBuOsTaskStopConfig *cfg)
{
    if (!reg || !cfg) return WUBU_OS_EINVAL;
    int rc = wubu_os_task_stop_validate_config(cfg);
    if (rc != WUBU_OS_OK) return rc;
    memset(reg, 0, sizeof(*reg));
    reg->cfg = *cfg;
    reg->entries = calloc(cfg->max_tasks, sizeof(*reg->entries));
    if (!reg->entries) return WUBU_OS_ENOMEM;
    rc = read_boot_id(reg->boot_id, sizeof(reg->boot_id));
    if (rc != WUBU_OS_OK) {
        free(reg->entries);
        reg->entries = NULL;
        return rc;
    }
    reg->boot_id_ok = true;
    return WUBU_OS_OK;
}

void wubu_os_task_stop_destroy(WuBuOsTaskStopRegistry *reg)
{
    if (!reg) return;
    if (reg->entries) {
        for (uint32_t i = 0; i < reg->cfg.max_tasks; i++) {
            free(reg->entries[i].members);
        }
        free(reg->entries);
    }
    memset(reg, 0, sizeof(*reg));
}

int wubu_os_task_stop_read_identity(pid_t pid, WuBuOsProcessIdentity *out)
{
    if (!out || pid <= 0) return WUBU_OS_EINVAL;
    memset(out, 0, sizeof(*out));
    char boot[WUBU_OS_TASK_STOP_BOOT_ID_MAX];
    int rc = read_boot_id(boot, sizeof(boot));
    if (rc != WUBU_OS_OK) return rc;
    WuBuOsProcSample sample;
    rc = read_proc_sample(pid, &sample);
    if (rc != WUBU_OS_OK) return rc;
    out->valid = true;
    out->pid = sample.pid;
    out->start_ticks = sample.start_ticks;
    memcpy(out->boot_id, boot, sizeof(out->boot_id));
    return WUBU_OS_OK;
}

bool wubu_os_task_stop_identity_equal(const WuBuOsProcessIdentity *a,
                                      const WuBuOsProcessIdentity *b)
{
    if (!a || !b || !a->valid || !b->valid) return false;
    if (a->pid != b->pid) return false;
    if (a->start_ticks != b->start_ticks) return false;
    return strncmp(a->boot_id, b->boot_id, WUBU_OS_TASK_STOP_BOOT_ID_MAX) == 0;
}

int wubu_os_task_stop_identity_live(const WuBuOsProcessIdentity *id)
{
    if (!id || !id->valid || id->pid <= 0) return 0;
    char boot[WUBU_OS_TASK_STOP_BOOT_ID_MAX];
    int rc = read_boot_id(boot, sizeof(boot));
    if (rc != WUBU_OS_OK) return rc;
    if (strncmp(boot, id->boot_id, WUBU_OS_TASK_STOP_BOOT_ID_MAX) != 0) return 0;
    WuBuOsProcSample sample;
    rc = read_proc_sample(id->pid, &sample);
    if (rc != WUBU_OS_OK) return 0;
    if (!proc_state_live(sample.state)) return 0;
    if (sample.start_ticks != id->start_ticks) return 0;
    return 1;
}

static int load_procs(WuBuOsProcSample **out, size_t *out_n)
{
    DIR *dir = opendir("/proc");
    if (!dir) return WUBU_OS_TASK_STOP_EUNSUPPORTED;
    WuBuOsProcSample *arr = NULL;
    size_t n = 0u;
    size_t cap = 0u;
    struct dirent *ent;
    while ((ent = readdir(dir)) != NULL) {
        const char *name = ent->d_name;
        size_t d = 0u;
        while (name[d] != '\0' && isdigit((unsigned char)name[d])) d++;
        if (d == 0u || name[d] != '\0') continue;
        errno = 0;
        long value = strtol(name, NULL, 10);
        if (errno != 0 || value <= 0 || value > 2147483647L) continue;
        WuBuOsProcSample sample;
        if (read_proc_sample((pid_t)value, &sample) != WUBU_OS_OK) continue;
        if (n == cap) {
            size_t next = cap == 0u ? 64u : cap * 2u;
            WuBuOsProcSample *grown = realloc(arr, next * sizeof(*arr));
            if (!grown) {
                free(arr);
                closedir(dir);
                return WUBU_OS_ENOMEM;
            }
            arr = grown;
            cap = next;
        }
        arr[n++] = sample;
    }
    closedir(dir);
    *out = arr;
    *out_n = n;
    return WUBU_OS_OK;
}

static int identity_cmp(const void *a, const void *b)
{
    const WuBuOsProcessIdentity *ia = (const WuBuOsProcessIdentity *)a;
    const WuBuOsProcessIdentity *ib = (const WuBuOsProcessIdentity *)b;
    if (ia->pid < ib->pid) return -1;
    if (ia->pid > ib->pid) return 1;
    if (ia->start_ticks < ib->start_ticks) return -1;
    if (ia->start_ticks > ib->start_ticks) return 1;
    return 0;
}

/*
 * A root only owns the wider scope it actually leads: its process group when
 * it is the group leader, its session when it is the session leader.  The two
 * scopes stay separate so a group leader inside a larger session does not pull
 * in unrelated session members.
 */
static bool sample_in_scope(const WuBuOsProcSample *p,
                            bool scan_pgrp, pid_t pgid,
                            bool scan_sid, pid_t sid)
{
    if (scan_pgrp && p->pgrp == pgid) return true;
    if (scan_sid && p->sid == sid) return true;
    return false;
}

/*
 * Collect the live process tree rooted at the given identities.  Descendants
 * are reached by exact parent pid while the parent is included; when the root
 * leads its own process group or session, members of that led scope are
 * included too so children reparented after a wrapper exits remain owned by
 * the task.  A scope the root does not lead is never scanned.
 */
static int scan_tree(const WuBuOsTaskStopRegistry *reg,
                     const WuBuOsProcessIdentity *roots, uint32_t nroots,
                     bool scan_pgrp, pid_t pgid,
                     bool scan_sid, pid_t sid,
                     uint64_t min_start, uint32_t max_members,
                     WuBuOsProcessIdentity **out_ids, uint32_t *out_n)
{
    WuBuOsProcSample *procs = NULL;
    size_t nprocs = 0u;
    int rc = load_procs(&procs, &nprocs);
    if (rc != WUBU_OS_OK) return rc;

    bool *included = calloc(nprocs == 0u ? 1u : nprocs, sizeof(bool));
    if (!included) {
        free(procs);
        return WUBU_OS_ENOMEM;
    }

    size_t included_n = 0u;
    for (uint32_t r = 0; r < nroots; r++) {
        if (!roots[r].valid) continue;
        if (strncmp(roots[r].boot_id, reg->boot_id,
                    WUBU_OS_TASK_STOP_BOOT_ID_MAX) != 0) continue;
        for (size_t i = 0; i < nprocs; i++) {
            WuBuOsProcSample *p = &procs[i];
            if (included[i] || p->pid != roots[r].pid) continue;
            if (!proc_state_live(p->state)) continue;
            if (p->start_ticks != roots[r].start_ticks) continue;
            included[i] = true;
            included_n++;
            break;
        }
    }

    bool group_valid = false;
    if (scan_pgrp || scan_sid) {
        for (size_t i = 0; i < nprocs; i++) {
            if (included[i] &&
                sample_in_scope(&procs[i], scan_pgrp, pgid, scan_sid, sid)) {
                group_valid = true;
                break;
            }
        }
    }

    bool changed = true;
    while (changed) {
        changed = false;
        for (size_t i = 0; i < nprocs; i++) {
            if (included[i]) continue;
            WuBuOsProcSample *p = &procs[i];
            if (!proc_state_live(p->state)) continue;
            bool take = false;
            if (group_valid && p->start_ticks >= min_start &&
                sample_in_scope(p, scan_pgrp, pgid, scan_sid, sid)) {
                take = true;
            }
            if (!take && p->ppid > 0) {
                for (size_t j = 0; j < nprocs; j++) {
                    if (!included[j]) continue;
                    if (procs[j].pid == p->ppid) {
                        take = true;
                        break;
                    }
                }
            }
            if (take) {
                included[i] = true;
                included_n++;
                changed = true;
                if (included_n > (size_t)max_members) {
                    free(included);
                    free(procs);
                    return WUBU_OS_TASK_STOP_EBOUND;
                }
            }
        }
    }

    WuBuOsProcessIdentity *ids = NULL;
    if (included_n > 0u) {
        ids = calloc(included_n, sizeof(*ids));
        if (!ids) {
            free(included);
            free(procs);
            return WUBU_OS_ENOMEM;
        }
        size_t k = 0u;
        for (size_t i = 0; i < nprocs; i++) {
            if (!included[i]) continue;
            ids[k].valid = true;
            ids[k].pid = procs[i].pid;
            ids[k].start_ticks = procs[i].start_ticks;
            memcpy(ids[k].boot_id, reg->boot_id,
                   sizeof(ids[k].boot_id));
            k++;
        }
        qsort(ids, included_n, sizeof(*ids), identity_cmp);
    }
    free(included);
    free(procs);
    *out_ids = ids;
    *out_n = (uint32_t)included_n;
    return WUBU_OS_OK;
}

static uint32_t tree_depth(const WuBuOsProcessIdentity *ids, uint32_t n,
                           uint32_t idx)
{
    uint32_t depth = 0u;
    pid_t pid = ids[idx].pid;
    for (uint32_t step = 0u; step < n && step < 256u; step++) {
        WuBuOsProcSample sample;
        if (read_proc_sample(pid, &sample) != WUBU_OS_OK) break;
        if (!proc_state_live(sample.state)) break;
        if (sample.ppid <= 0 || sample.ppid == pid) break;
        bool found = false;
        for (uint32_t i = 0; i < n; i++) {
            if (ids[i].pid != sample.ppid) continue;
            /* The parent must itself be a live member of this tree. */
            WuBuOsProcSample parent;
            if (read_proc_sample(ids[i].pid, &parent) != WUBU_OS_OK) break;
            if (!proc_state_live(parent.state)) break;
            if (parent.start_ticks != ids[i].start_ticks) break;
            found = true;
            pid = ids[i].pid;
            break;
        }
        if (!found) break;
        depth++;
    }
    return depth;
}

static uint32_t pick_real_index(const WuBuOsProcessIdentity *ids, uint32_t n)
{
    uint32_t best = 0u;
    uint32_t best_depth = 0u;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t depth = tree_depth(ids, n, i);
        if (depth > best_depth ||
            (depth == best_depth &&
             (ids[i].start_ticks > ids[best].start_ticks ||
              (ids[i].start_ticks == ids[best].start_ticks &&
               ids[i].pid < ids[best].pid)))) {
            best = i;
            best_depth = depth;
        }
    }
    return best;
}

static struct WuBuOsTaskStopEntry *find_entry(WuBuOsTaskStopRegistry *reg,
                                              uint64_t task_id)
{
    if (!reg || !reg->entries) return NULL;
    for (uint32_t i = 0; i < reg->cfg.max_tasks; i++) {
        struct WuBuOsTaskStopEntry *e = &reg->entries[i];
        if (e->valid && e->task_id == task_id) return e;
    }
    return NULL;
}

static struct WuBuOsTaskStopEntry *find_or_alloc_entry(WuBuOsTaskStopRegistry *reg)
{
    for (uint32_t i = 0; i < reg->cfg.max_tasks; i++) {
        if (!reg->entries[i].valid) {
            memset(&reg->entries[i], 0, sizeof(reg->entries[i]));
            reg->task_count++;
            return &reg->entries[i];
        }
    }
    return NULL;
}

static void trace_add(WuBuOsTaskStopDecision *d, uint32_t code,
                      uint32_t member, int32_t detail)
{
    if (!d || d->trace_len >= WUBU_OS_TASK_STOP_TRACE_MAX) return;
    d->trace[d->trace_len].seq = d->trace_len + 1u;
    d->trace[d->trace_len].code = code;
    d->trace[d->trace_len].member = member;
    d->trace[d->trace_len].detail = detail;
    d->trace_len++;
}

static uint64_t fnv_update(uint64_t hash, const void *data, size_t len)
{
    const unsigned char *bytes = (const unsigned char *)data;
    for (size_t i = 0; i < len; i++) {
        hash ^= (uint64_t)bytes[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

static uint64_t fnv_u64(uint64_t hash, uint64_t value)
{
    return fnv_update(hash, &value, sizeof(value));
}

uint64_t wubu_os_task_stop_trace_digest(const WuBuOsTaskStopDecision *d)
{
    if (!d) return 0u;
    uint64_t hash = 1469598103934665603ull;
    hash = fnv_u64(hash, d->task_id);
    hash = fnv_u64(hash, (uint64_t)(int64_t)d->rc);
    hash = fnv_u64(hash, d->outcome);
    hash = fnv_u64(hash, d->accepted ? 1u : 0u);
    hash = fnv_u64(hash, d->wrapper_only ? 1u : 0u);
    hash = fnv_u64(hash, d->pid_reuse ? 1u : 0u);
    hash = fnv_u64(hash, d->real_resolved ? 1u : 0u);
    hash = fnv_u64(hash, d->initial_members);
    hash = fnv_u64(hash, d->final_members);
    hash = fnv_u64(hash, d->signals_sent);
    hash = fnv_u64(hash, d->surviving_processes);
    hash = fnv_u64(hash, d->trace_len);
    for (uint32_t i = 0; i < d->trace_len && i < WUBU_OS_TASK_STOP_TRACE_MAX; i++) {
        hash = fnv_u64(hash, d->trace[i].seq);
        hash = fnv_u64(hash, d->trace[i].code);
        hash = fnv_u64(hash, d->trace[i].member);
        hash = fnv_u64(hash, (uint64_t)(int64_t)d->trace[i].detail);
    }
    return hash;
}

static void decision_init(WuBuOsTaskStopDecision *d, uint64_t task_id)
{
    if (!d) return;
    memset(d, 0, sizeof(*d));
    d->task_id = task_id;
    d->rc = WUBU_OS_OK;
    d->outcome = WUBU_OS_TASK_STOP_OUTCOME_NONE;
}

static int decision_assign_out(const WuBuOsTaskStopDecision *d,
                               WuBuOsTaskStopDecision *out)
{
    if (!d || !out) return WUBU_OS_EINVAL;
    *out = *d;
    return d->rc;
}

int wubu_os_task_stop_bind(WuBuOsTaskStopRegistry *reg, uint64_t task_id,
                           pid_t root_pid, WuBuOsTaskStopDecision *out)
{
    if (!reg || !reg->boot_id_ok || root_pid <= 0) return WUBU_OS_EINVAL;
    if (find_entry(reg, task_id)) return WUBU_OS_TASK_STOP_EBOUND;

    WuBuOsTaskStopDecision d;
    decision_init(&d, task_id);

    WuBuOsProcSample root_sample;
    int rc = read_proc_sample(root_pid, &root_sample);
    if (rc != WUBU_OS_OK) return rc;
    if (!proc_state_live(root_sample.state)) return WUBU_OS_EINVAL;

    WuBuOsProcessIdentity root_ident;
    memset(&root_ident, 0, sizeof(root_ident));
    root_ident.valid = true;
    root_ident.pid = root_pid;
    root_ident.start_ticks = root_sample.start_ticks;
    memcpy(root_ident.boot_id, reg->boot_id, sizeof(root_ident.boot_id));

    bool scan_pgrp = (root_sample.pgrp == root_pid);
    bool scan_sid = (root_sample.sid == root_pid);
    WuBuOsProcessIdentity *ids = NULL;
    uint32_t nids = 0u;
    rc = scan_tree(reg, &root_ident, 1u, scan_pgrp, root_sample.pgrp,
                   scan_sid, root_sample.sid, root_sample.start_ticks,
                   reg->cfg.max_tree_members, &ids, &nids);
    if (rc != WUBU_OS_OK) return rc;
    if (nids == 0u || !ids) {
        free(ids);
        return WUBU_OS_TASK_STOP_ENOTFOUND;
    }

    uint32_t real_idx = pick_real_index(ids, nids);
    WuBuOsProcessIdentity real_ident = ids[real_idx];

    struct WuBuOsTaskStopEntry *entry = find_or_alloc_entry(reg);
    if (!entry) {
        free(ids);
        return WUBU_OS_TASK_STOP_EBOUND;
    }
    entry->members = ids;
    entry->member_count = nids;
    entry->member_cap = reg->cfg.max_tree_members;
    entry->valid = true;
    entry->task_id = task_id;
    entry->root_pid = root_pid;
    entry->real_pid = real_ident.pid;
    entry->pgid = root_sample.pgrp;
    entry->sid = root_sample.sid;
    entry->root_ident = root_ident;
    entry->real_ident = real_ident;
    entry->stopped = false;
    entry->stop_count = 0u;

    reg->stats.tasks_bound++;

    d.rc = WUBU_OS_OK;
    d.outcome = WUBU_OS_TASK_STOP_OUTCOME_BOUND;
    d.accepted = true;
    d.real_resolved = real_ident.valid;
    d.root_pid = root_pid;
    d.real_pid = real_ident.pid;
    d.pgid = root_sample.pgrp;
    d.sid = root_sample.sid;
    d.initial_members = nids;
    d.final_members = nids;
    trace_add(&d, WUBU_OS_TASK_STOP_EVENT_BIND, 0u, (int32_t)nids);
    d.trace_digest = wubu_os_task_stop_trace_digest(&d);
    reg->last = d;
    return decision_assign_out(&d, out);
}

static int refresh_entry(WuBuOsTaskStopRegistry *reg,
                         struct WuBuOsTaskStopEntry *entry)
{
    if (!entry || entry->member_count == 0u) return WUBU_OS_OK;
    WuBuOsProcessIdentity *ids = NULL;
    uint32_t nids = 0u;
    bool scan_pgrp = (entry->pgid == entry->root_pid);
    bool scan_sid = (entry->sid == entry->root_pid);
    int rc = scan_tree(reg, entry->members, entry->member_count,
                       scan_pgrp, entry->pgid, scan_sid, entry->sid,
                       entry->root_ident.start_ticks,
                       entry->member_cap, &ids, &nids);
    if (rc != WUBU_OS_OK) return rc;
    free(entry->members);
    entry->members = ids;
    entry->member_count = nids;
    return WUBU_OS_OK;
}

static uint64_t signal_members(const WuBuOsProcessIdentity *ids, uint32_t n,
                               int sig)
{
    uint64_t sent = 0u;
    for (uint32_t i = 0; i < n; i++) {
        if (wubu_os_task_stop_identity_live(&ids[i]) != 1) continue;
        if (kill(ids[i].pid, sig) == 0) sent++;
    }
    return sent;
}

static int stop_wait_until_gone(WuBuOsTaskStopRegistry *reg,
                                struct WuBuOsTaskStopEntry *entry,
                                uint32_t grace_ms)
{
    uint64_t deadline = monotonic_ms() + (uint64_t)grace_ms;
    for (;;) {
        int rc = refresh_entry(reg, entry);
        if (rc != WUBU_OS_OK) return rc;
        if (entry->member_count == 0u) return WUBU_OS_OK;
        if (monotonic_ms() >= deadline) return WUBU_OS_OK;
        sleep_ms(reg->cfg.poll_ms);
    }
}

static int classify_request(const WuBuOsTaskStopRegistry *reg,
                            const struct WuBuOsTaskStopEntry *entry,
                            const WuBuOsProcessIdentity *requested,
                            bool *wrapper_only, bool *pid_reuse)
{
    *wrapper_only = false;
    *pid_reuse = false;
    if (!requested) return WUBU_OS_OK;
    if (!requested->valid) return WUBU_OS_TASK_STOP_EIDENTITY;
    if (wubu_os_task_stop_identity_equal(requested, &entry->real_ident)) {
        return WUBU_OS_OK;
    }
    if (wubu_os_task_stop_identity_equal(requested, &entry->root_ident) &&
        entry->root_pid != entry->real_pid) {
        *wrapper_only = true;
        return WUBU_OS_TASK_STOP_EWRAPPER;
    }
    if (requested->pid == entry->root_pid || requested->pid == entry->real_pid) {
        WuBuOsProcSample sample;
        if (read_proc_sample(requested->pid, &sample) == WUBU_OS_OK &&
            proc_state_live(sample.state) &&
            sample.start_ticks != requested->start_ticks &&
            strncmp(requested->boot_id, reg->boot_id,
                    WUBU_OS_TASK_STOP_BOOT_ID_MAX) == 0) {
            *pid_reuse = true;
        }
        return WUBU_OS_TASK_STOP_EIDENTITY;
    }
    for (uint32_t i = 0; i < entry->member_count; i++) {
        if (entry->members[i].pid == requested->pid) {
            WuBuOsProcSample sample;
            if (read_proc_sample(requested->pid, &sample) == WUBU_OS_OK &&
                proc_state_live(sample.state) &&
                sample.start_ticks != requested->start_ticks) {
                *pid_reuse = true;
                return WUBU_OS_TASK_STOP_EIDENTITY;
            }
            *wrapper_only = true;
            return WUBU_OS_TASK_STOP_EWRAPPER;
        }
    }
    /* A different pid is simply not this task's identity. */
    return WUBU_OS_TASK_STOP_EIDENTITY;
}

int wubu_os_task_stop_stop(WuBuOsTaskStopRegistry *reg, uint64_t task_id,
                           const WuBuOsProcessIdentity *requested,
                           WuBuOsTaskStopDecision *out)
{
    if (!reg || !reg->boot_id_ok) return WUBU_OS_EINVAL;
    struct WuBuOsTaskStopEntry *entry = find_entry(reg, task_id);
    WuBuOsTaskStopDecision d;
    decision_init(&d, task_id);
    d.rc = WUBU_OS_OK;
    if (!entry) {
        d.outcome = WUBU_OS_TASK_STOP_OUTCOME_NOT_BOUND;
        d.rc = WUBU_OS_TASK_STOP_ENOTFOUND;
        d.trace_digest = wubu_os_task_stop_trace_digest(&d);
        reg->last = d;
        return decision_assign_out(&d, out);
    }

    d.root_pid = entry->root_pid;
    d.real_pid = entry->real_pid;
    d.pgid = entry->pgid;
    d.sid = entry->sid;
    d.real_resolved = entry->real_ident.valid;

    if (entry->stopped) {
        d.outcome = WUBU_OS_TASK_STOP_OUTCOME_ALREADY_STOPPED;
        d.initial_members = 0u;
        d.final_members = 0u;
        trace_add(&d, WUBU_OS_TASK_STOP_EVENT_ALREADY_STOPPED, 0u, 0);
        d.trace_digest = wubu_os_task_stop_trace_digest(&d);
        reg->last = d;
        return decision_assign_out(&d, out);
    }

    reg->stats.stop_requests++;
    bool wrapper_only = false;
    bool pid_reuse = false;
    int req_rc = classify_request(reg, entry, requested, &wrapper_only, &pid_reuse);
    d.wrapper_only = wrapper_only;
    d.pid_reuse = pid_reuse;
    if (req_rc == WUBU_OS_TASK_STOP_EWRAPPER) {
        reg->stats.wrapper_only_stop_requests++;
        d.outcome = WUBU_OS_TASK_STOP_OUTCOME_REJECTED_WRAPPER;
        d.rc = WUBU_OS_TASK_STOP_EWRAPPER;
        trace_add(&d, WUBU_OS_TASK_STOP_EVENT_WRAPPER_REJECTED, 0u,
                  (int32_t)entry->real_pid);
        d.trace_digest = wubu_os_task_stop_trace_digest(&d);
        reg->last = d;
        return decision_assign_out(&d, out);
    }
    if (req_rc != WUBU_OS_OK) {
        reg->stats.identity_mismatches++;
        if (pid_reuse) reg->stats.pid_reuse_rejections++;
        d.outcome = WUBU_OS_TASK_STOP_OUTCOME_REJECTED_IDENTITY;
        d.rc = req_rc;
        trace_add(&d, WUBU_OS_TASK_STOP_EVENT_IDENTITY_REJECTED, 0u,
                  pid_reuse ? 1 : 0);
        d.trace_digest = wubu_os_task_stop_trace_digest(&d);
        reg->last = d;
        return decision_assign_out(&d, out);
    }
    trace_add(&d, requested ? WUBU_OS_TASK_STOP_EVENT_REQUEST_REAL
                            : WUBU_OS_TASK_STOP_EVENT_REQUEST_TASK,
              0u, 0);

    int rc = refresh_entry(reg, entry);
    if (rc != WUBU_OS_OK) {
        d.rc = rc;
        d.outcome = WUBU_OS_TASK_STOP_OUTCOME_UNSUPPORTED;
        d.trace_digest = wubu_os_task_stop_trace_digest(&d);
        reg->last = d;
        return decision_assign_out(&d, out);
    }
    d.initial_members = entry->member_count;
    if (entry->member_count == 0u) {
        entry->stopped = true;
        d.outcome = WUBU_OS_TASK_STOP_OUTCOME_ALREADY_STOPPED;
        d.final_members = 0u;
        trace_add(&d, WUBU_OS_TASK_STOP_EVENT_ALREADY_STOPPED, 0u, 0);
        d.trace_digest = wubu_os_task_stop_trace_digest(&d);
        reg->last = d;
        return decision_assign_out(&d, out);
    }

    uint64_t sent = signal_members(entry->members, entry->member_count,
                                   reg->cfg.term_signal);
    d.signals_sent += sent;
    trace_add(&d, WUBU_OS_TASK_STOP_EVENT_TERM_SIGNAL, 0u,
              (int32_t)entry->member_count);
    rc = stop_wait_until_gone(reg, entry, reg->cfg.term_grace_ms);
    if (rc != WUBU_OS_OK) {
        d.rc = rc;
        d.outcome = WUBU_OS_TASK_STOP_OUTCOME_UNSUPPORTED;
        d.trace_digest = wubu_os_task_stop_trace_digest(&d);
        reg->last = d;
        return decision_assign_out(&d, out);
    }

    if (entry->member_count > 0u) {
        sent = signal_members(entry->members, entry->member_count,
                              reg->cfg.kill_signal);
        d.signals_sent += sent;
        trace_add(&d, WUBU_OS_TASK_STOP_EVENT_KILL_SIGNAL, 0u,
                  (int32_t)entry->member_count);
        rc = stop_wait_until_gone(reg, entry, reg->cfg.kill_grace_ms);
        if (rc != WUBU_OS_OK) {
            d.rc = rc;
            d.outcome = WUBU_OS_TASK_STOP_OUTCOME_UNSUPPORTED;
            d.trace_digest = wubu_os_task_stop_trace_digest(&d);
            reg->last = d;
            return decision_assign_out(&d, out);
        }
    }

    d.final_members = entry->member_count;
    d.surviving_processes = entry->member_count;
    if (entry->member_count > 0u) {
        reg->stats.surviving_process_after_stop++;
        d.outcome = WUBU_OS_TASK_STOP_OUTCOME_SURVIVOR;
        d.accepted = false;
        d.rc = WUBU_OS_TASK_STOP_ESURVIVOR;
        trace_add(&d, WUBU_OS_TASK_STOP_EVENT_SURVIVOR, 0u,
                  (int32_t)entry->member_count);
    } else {
        entry->stopped = true;
        entry->stop_count++;
        reg->stats.tasks_stopped++;
        d.outcome = WUBU_OS_TASK_STOP_OUTCOME_STOPPED;
        d.accepted = true;
        d.rc = WUBU_OS_OK;
        trace_add(&d, WUBU_OS_TASK_STOP_EVENT_STOPPED, 0u,
                  (int32_t)d.signals_sent);
    }
    d.trace_digest = wubu_os_task_stop_trace_digest(&d);
    reg->last = d;
    return decision_assign_out(&d, out);
}

int wubu_os_task_stop_unbind(WuBuOsTaskStopRegistry *reg, uint64_t task_id)
{
    if (!reg) return WUBU_OS_EINVAL;
    struct WuBuOsTaskStopEntry *entry = find_entry(reg, task_id);
    if (!entry) return WUBU_OS_TASK_STOP_ENOTFOUND;
    free(entry->members);
    memset(entry, 0, sizeof(*entry));
    if (reg->task_count > 0u) reg->task_count--;
    return WUBU_OS_OK;
}

void wubu_os_task_stop_stats(const WuBuOsTaskStopRegistry *reg,
                             WuBuOsTaskStopStats *out)
{
    if (!out) return;
    if (!reg) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = reg->stats;
}

const char *wubu_os_task_stop_outcome_name(uint32_t outcome)
{
    switch (outcome) {
    case WUBU_OS_TASK_STOP_OUTCOME_BOUND: return "bound";
    case WUBU_OS_TASK_STOP_OUTCOME_STOPPED: return "stopped";
    case WUBU_OS_TASK_STOP_OUTCOME_ALREADY_STOPPED: return "already_stopped";
    case WUBU_OS_TASK_STOP_OUTCOME_REJECTED_WRAPPER: return "rejected_wrapper";
    case WUBU_OS_TASK_STOP_OUTCOME_REJECTED_IDENTITY: return "rejected_identity";
    case WUBU_OS_TASK_STOP_OUTCOME_SURVIVOR: return "survivor";
    case WUBU_OS_TASK_STOP_OUTCOME_UNSUPPORTED: return "unsupported";
    case WUBU_OS_TASK_STOP_OUTCOME_NOT_BOUND: return "not_bound";
    default: return "none";
    }
}

static int json_append(char *out, size_t cap, size_t *len, const char *fmt, ...)
{
    if (!out || !len || *len >= cap) return WUBU_OS_ENOMEM;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(out + *len, cap - *len, fmt, ap);
    va_end(ap);
    if (n < 0) return WUBU_OS_EINVAL;
    if ((size_t)n >= cap - *len) return WUBU_OS_ENOMEM;
    *len += (size_t)n;
    return WUBU_OS_OK;
}

int wubu_os_task_stop_decision_json(const WuBuOsTaskStopDecision *decision,
                                    char *out, size_t cap, size_t *out_len)
{
    if (!decision || !out || cap == 0u) return WUBU_OS_EINVAL;
    size_t len = 0u;
    int rc = json_append(out, cap, &len,
        "{\"task_id\":%llu,\"rc\":%d,\"outcome\":\"%s\",\"accepted\":%s,"
        "\"wrapper_only\":%s,\"pid_reuse\":%s,\"real_resolved\":%s,"
        "\"root_pid\":%ld,\"real_pid\":%ld,\"initial_members\":%u,"
        "\"final_members\":%u,\"signals_sent\":%llu,"
        "\"surviving_processes\":%u,\"trace_digest\":\"%016llx\","
        "\"events\":[",
        (unsigned long long)decision->task_id,
        decision->rc,
        wubu_os_task_stop_outcome_name(decision->outcome),
        decision->accepted ? "true" : "false",
        decision->wrapper_only ? "true" : "false",
        decision->pid_reuse ? "true" : "false",
        decision->real_resolved ? "true" : "false",
        (long)decision->root_pid,
        (long)decision->real_pid,
        decision->initial_members,
        decision->final_members,
        (unsigned long long)decision->signals_sent,
        decision->surviving_processes,
        (unsigned long long)decision->trace_digest);
    if (rc != WUBU_OS_OK) return rc;
    for (uint32_t i = 0; i < decision->trace_len &&
                         i < WUBU_OS_TASK_STOP_TRACE_MAX; i++) {
        rc = json_append(out, cap, &len,
            "%s{\"seq\":%u,\"code\":%u,\"member\":%u,\"detail\":%d}",
            i == 0u ? "" : ",",
            decision->trace[i].seq,
            decision->trace[i].code,
            decision->trace[i].member,
            decision->trace[i].detail);
        if (rc != WUBU_OS_OK) return rc;
    }
    rc = json_append(out, cap, &len, "]}");
    if (rc != WUBU_OS_OK) return rc;
    if (out_len) *out_len = len;
    return WUBU_OS_OK;
}