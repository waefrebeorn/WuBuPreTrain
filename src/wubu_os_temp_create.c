/*
 * wubu_os_temp_create.c -- Exclusive temporary-file creation for WuBuOS.
 *
 * Every creation is an atomic openat(dir_fd, name, O_CREAT|O_EXCL|O_NOFOLLOW)
 * anchored at the harness-owned directory descriptor: an existing regular
 * file or a symlink planted at the temporary name fails with EEXIST and is
 * never followed.  Accepted files are bound to the creating task's identity
 * (task id + device/inode) so a later open by a different task fails closed.
 * All decisions are retained in an ordered trace and optionally an NDJSON
 * journal for later wizard-training signal.
 */
#include "wubu_os_temp_create.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define TEMP_FNV_OFFSET     1469598103934665603ULL
#define TEMP_FNV_PRIME      1099511628211ULL
#define TEMP_JOURNAL_LINE_MAX \
    (WUBU_OS_TEMP_TASK_MAX * 6u + WUBU_OS_TEMP_NAME_MAX * 6u + 256u)

/* ==========================================================================
 * Small deterministic helpers
 * ========================================================================== */

static uint64_t fnv64_update(uint64_t hash, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        hash ^= (uint64_t)p[i];
        hash *= TEMP_FNV_PRIME;
    }
    return hash;
}

static uint64_t fnv64_str(uint64_t hash, const char *s)
{
    if (!s) return hash;
    return fnv64_update(hash, s, strlen(s));
}

static void le32_store(uint8_t *dst, uint32_t v)
{
    dst[0] = (uint8_t)(v & 0xffu);
    dst[1] = (uint8_t)((v >> 8) & 0xffu);
    dst[2] = (uint8_t)((v >> 16) & 0xffu);
    dst[3] = (uint8_t)((v >> 24) & 0xffu);
}

static void le64_store(uint8_t *dst, uint64_t v)
{
    for (unsigned i = 0; i < 8u; i++) {
        dst[i] = (uint8_t)((v >> (8u * i)) & 0xffu);
    }
}

static uint64_t fnv64_u64(uint64_t hash, uint64_t v)
{
    uint8_t buf[8];
    le64_store(buf, v);
    return fnv64_update(hash, buf, sizeof(buf));
}

static uint64_t fnv64_u32(uint64_t hash, uint32_t v)
{
    uint8_t buf[4];
    le32_store(buf, v);
    return fnv64_update(hash, buf, sizeof(buf));
}

static uint64_t decision_digest(uint64_t hash, const WuBuOSTempDecision *d)
{
    /* Deterministic fields only: device/inode identity is run-local. */
    hash = fnv64_u64(hash, d->seq);
    hash = fnv64_u32(hash, d->op);
    hash = fnv64_u32(hash, d->verdict);
    hash = fnv64_u32(hash, d->reason);
    hash = fnv64_u32(hash, (uint32_t)(d->sys_errno < 0 ? -d->sys_errno : d->sys_errno));
    hash = fnv64_u32(hash, d->attempts);
    hash = fnv64_str(hash, d->task_id);
    hash = fnv64_u32(hash, 0x7cu); /* field separator */
    hash = fnv64_str(hash, d->name);
    return hash;
}

static int write_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0u) {
        ssize_t n = write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return WUBU_OS_TEMP_EIO;
        }
        if (n == 0) return WUBU_OS_TEMP_EIO;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return WUBU_OS_TEMP_OK;
}

static bool task_id_valid(const char *task_id)
{
    if (!task_id || task_id[0] == '\0') return false;
    size_t len = strlen(task_id);
    return len < WUBU_OS_TEMP_TASK_MAX;
}

static bool temp_name_valid(const char *name)
{
    if (!name || name[0] == '\0') return false;
    size_t len = strlen(name);
    if (len >= WUBU_OS_TEMP_NAME_MAX) return false;
    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) return false;
    return strchr(name, '/') == NULL;
}

static void json_escape(const char *src, char *dst, size_t cap)
{
    size_t out = 0u;
    if (cap == 0u) return;
    for (const unsigned char *p = (const unsigned char *)src; p && *p; p++) {
        const char *esc = NULL;
        char one[8];
        if (*p == '"') esc = "\\\"";
        else if (*p == '\\') esc = "\\\\";
        else if (*p == '\n') esc = "\\n";
        else if (*p == '\r') esc = "\\r";
        else if (*p == '\t') esc = "\\t";
        else if (*p < 0x20u) {
            snprintf(one, sizeof(one), "\\u%04x", (unsigned)*p);
            esc = one;
        }
        size_t need = esc ? strlen(esc) : 1u;
        if (out + need + 1u > cap) break;
        if (esc) {
            memcpy(dst + out, esc, need);
            out += need;
        } else {
            dst[out++] = (char)*p;
        }
    }
    dst[out] = '\0';
}

/* ==========================================================================
 * Config
 * ========================================================================== */

void wubu_os_temp_default_cfg(WuBuOSTempCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->file_mode = 0600u;
    cfg->max_files = 1024u;
    cfg->max_name_attempts = 64u;
    cfg->trace_capacity = 4096u;
    cfg->seed = 0x5eedu;
    cfg->journal_enabled = false;
    cfg->sync_on_write = false;
}

int wubu_os_temp_validate_cfg(const WuBuOSTempCfg *cfg)
{
    if (!cfg) return WUBU_OS_TEMP_EINVAL;
    if (!memchr(cfg->root_dir, '\0', WUBU_OS_TEMP_PATH_MAX)) return WUBU_OS_TEMP_EINVAL;
    if (cfg->root_dir[0] == '\0') return WUBU_OS_TEMP_EINVAL;
    if (!memchr(cfg->name_prefix, '\0', WUBU_OS_TEMP_NAME_MAX)) return WUBU_OS_TEMP_EINVAL;
    if (strchr(cfg->name_prefix, '/') != NULL) return WUBU_OS_TEMP_EINVAL;
    if (cfg->file_mode == 0u || (cfg->file_mode & ~0777u) != 0u) {
        return WUBU_OS_TEMP_EINVAL;
    }
    if (cfg->max_files < 1u) return WUBU_OS_TEMP_EBOUND;
    if (cfg->max_name_attempts < 1u) return WUBU_OS_TEMP_EBOUND;
    if (cfg->trace_capacity < 1u) return WUBU_OS_TEMP_EBOUND;
    if (!memchr(cfg->journal_path, '\0', WUBU_OS_TEMP_PATH_MAX)) {
        return WUBU_OS_TEMP_EINVAL;
    }
    if (cfg->journal_enabled && cfg->journal_path[0] == '\0') {
        return WUBU_OS_TEMP_EINVAL;
    }
    return WUBU_OS_TEMP_OK;
}

/* ==========================================================================
 * Decision trace / journal
 * ========================================================================== */

static void trace_push(WuBuOSTempCreator *creator,
                       const WuBuOSTempDecision *decision)
{
    if (creator->trace_cap > 0u && creator->trace) {
        if (creator->trace_count < creator->trace_cap) {
            uint32_t pos = (creator->trace_head + creator->trace_count) %
                           creator->trace_cap;
            creator->trace[pos] = *decision;
            creator->trace_count++;
        } else {
            creator->trace[creator->trace_head] = *decision;
            creator->trace_head = (creator->trace_head + 1u) % creator->trace_cap;
            creator->stats.trace_dropped++;
        }
    }
    creator->trace_digest = decision_digest(creator->trace_digest, decision);
    creator->stats.trace_digest = creator->trace_digest;
    creator->stats.trace_records++;
}

static int journal_write_decision(WuBuOSTempCreator *creator,
                                  const WuBuOSTempDecision *d)
{
    if (!creator->cfg.journal_enabled || creator->journal_fd < 0) {
        return WUBU_OS_TEMP_OK;
    }
    char task_esc[WUBU_OS_TEMP_TASK_MAX * 6u + 1u];
    char name_esc[WUBU_OS_TEMP_NAME_MAX * 6u + 1u];
    json_escape(d->task_id, task_esc, sizeof(task_esc));
    json_escape(d->name, name_esc, sizeof(name_esc));
    const char *verdict = d->verdict == WUBU_OS_TEMP_VERDICT_ALLOW ? "allow" : "deny";
    char line[TEMP_JOURNAL_LINE_MAX];
    int n = snprintf(line, sizeof(line),
                     "{\"seq\":%llu,\"op\":\"%s\",\"verdict\":\"%s\","
                     "\"reason\":\"%s\",\"errno\":%d,\"attempts\":%u,"
                     "\"task\":\"%s\",\"name\":\"%s\",\"digest\":\"%016llx\"}\n",
                     (unsigned long long)d->seq,
                     d->op == WUBU_OS_TEMP_OP_CREATE ? "create" : "open",
                     verdict, wubu_os_temp_reason_name(d->reason), (int)d->sys_errno,
                     d->attempts, task_esc, name_esc,
                     (unsigned long long)creator->trace_digest);
    if (n < 0 || (size_t)n >= sizeof(line)) {
        creator->stats.journal_write_failures++;
        return WUBU_OS_TEMP_EIO;
    }
    int rc = write_all(creator->journal_fd, line, (size_t)n);
    if (rc == WUBU_OS_TEMP_OK && creator->cfg.sync_on_write) {
        if (fsync(creator->journal_fd) != 0) rc = WUBU_OS_TEMP_EIO;
    }
    if (rc != WUBU_OS_TEMP_OK) {
        creator->stats.journal_write_failures++;
        return rc;
    }
    creator->stats.journal_records++;
    return WUBU_OS_TEMP_OK;
}

static void decision_record(WuBuOSTempCreator *creator,
                            WuBuOSTempDecision *d)
{
    d->seq = ++creator->seq;
    trace_push(creator, d);
    (void)journal_write_decision(creator, d);
}

static WuBuOSTempDecision *decision_emit(WuBuOSTempCreator *creator,
                                         WuBuOSTempDecision *out,
                                         uint32_t op, const char *task_id,
                                         const char *name, uint32_t attempts,
                                         uint8_t verdict, uint8_t reason,
                                         int32_t sys_errno,
                                         uint64_t dev, uint64_t ino)
{
    WuBuOSTempDecision local;
    memset(&local, 0, sizeof(local));
    local.op = op;
    local.verdict = verdict;
    local.reason = reason;
    local.sys_errno = sys_errno;
    local.attempts = attempts;
    local.dev = dev;
    local.ino = ino;
    snprintf(local.task_id, sizeof(local.task_id), "%s", task_id ? task_id : "");
    snprintf(local.name, sizeof(local.name), "%s", name ? name : "");
    decision_record(creator, &local);
    if (out) *out = local;
    return out;
}

/* ==========================================================================
 * Lifecycle
 * ========================================================================== */

int wubu_os_temp_init(WuBuOSTempCreator *creator, const WuBuOSTempCfg *cfg)
{
    if (!creator || !cfg) return WUBU_OS_TEMP_EINVAL;
    memset(creator, 0, sizeof(*creator));
    creator->dir_fd = -1;
    creator->journal_fd = -1;

    int rc = wubu_os_temp_validate_cfg(cfg);
    if (rc != WUBU_OS_TEMP_OK) return rc;
    creator->cfg = *cfg;

    creator->dir_fd = open(cfg->root_dir,
                           O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (creator->dir_fd < 0) {
        wubu_os_temp_destroy(creator);
        return WUBU_OS_TEMP_EIO;
    }

    creator->record_cap = cfg->max_files;
    creator->records = (WuBuOSTempRecord *)calloc(creator->record_cap,
                                                  sizeof(*creator->records));
    if (!creator->records) {
        wubu_os_temp_destroy(creator);
        return WUBU_OS_TEMP_ENOMEM;
    }

    creator->trace_cap = cfg->trace_capacity;
    creator->trace = (WuBuOSTempDecision *)calloc(creator->trace_cap,
                                                  sizeof(*creator->trace));
    if (!creator->trace) {
        wubu_os_temp_destroy(creator);
        return WUBU_OS_TEMP_ENOMEM;
    }

    if (cfg->journal_enabled && cfg->journal_path[0] != '\0') {
        creator->journal_fd = open(cfg->journal_path,
                                   O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC,
                                   0600);
        if (creator->journal_fd < 0) {
            wubu_os_temp_destroy(creator);
            return WUBU_OS_TEMP_EIO;
        }
    }

    creator->trace_digest = TEMP_FNV_OFFSET;
    creator->stats.trace_digest = creator->trace_digest;
    creator->ready = true;
    return WUBU_OS_TEMP_OK;
}

void wubu_os_temp_destroy(WuBuOSTempCreator *creator)
{
    if (!creator) return;
    if (creator->journal_fd >= 0) {
        (void)close(creator->journal_fd);
        creator->journal_fd = -1;
    }
    if (creator->dir_fd >= 0) {
        (void)close(creator->dir_fd);
        creator->dir_fd = -1;
    }
    free(creator->records);
    free(creator->trace);
    memset(creator, 0, sizeof(*creator));
    creator->dir_fd = -1;
    creator->journal_fd = -1;
}

/* ==========================================================================
 * Bound-record lookup
 * ========================================================================== */

static int64_t record_find_index(const WuBuOSTempCreator *creator,
                                  const char *name)
{
    for (uint32_t i = 0; i < creator->record_count; i++) {
        if (strcmp(creator->records[i].name, name) == 0) {
            return (int64_t)i;
        }
    }
    return -1;
}

static WuBuOSTempRecord *record_find(WuBuOSTempCreator *creator, const char *name)
{
    int64_t idx = record_find_index(creator, name);
    return idx < 0 ? NULL : &creator->records[(uint32_t)idx];
}

static int record_add(WuBuOSTempCreator *creator, const char *name,
                      const char *task_id, uint64_t dev, uint64_t ino)
{
    int64_t existing = record_find_index(creator, name);
    uint32_t idx;
    if (existing >= 0) {
        /* The name was unlinked and recreated; the old inode binding is stale. */
        idx = (uint32_t)existing;
    } else {
        if (creator->record_count >= creator->record_cap) {
            return WUBU_OS_TEMP_EBOUND;
        }
        idx = creator->record_count++;
    }
    WuBuOSTempRecord *r = &creator->records[idx];
    memset(r, 0, sizeof(*r));
    snprintf(r->name, sizeof(r->name), "%s", name);
    snprintf(r->task_id, sizeof(r->task_id), "%s", task_id);
    r->dev = dev;
    r->ino = ino;
    creator->stats.active_files = creator->record_count;
    return WUBU_OS_TEMP_OK;
}

int wubu_os_temp_bind_check(const WuBuOSTempCreator *creator,
                            const char *task_id, const char *name)
{
    if (!creator || !creator->ready || !task_id || !name) return WUBU_OS_TEMP_EINVAL;
    for (uint32_t i = 0; i < creator->record_count; i++) {
        const WuBuOSTempRecord *r = &creator->records[i];
        if (strcmp(r->name, name) == 0) {
            return strcmp(r->task_id, task_id) == 0 ? WUBU_OS_TEMP_OK
                                                    : WUBU_OS_TEMP_EDENIED;
        }
    }
    return WUBU_OS_TEMP_EDENIED;
}

/* ==========================================================================
 * Exclusive creation
 * ========================================================================== */

static int create_named(WuBuOSTempCreator *creator, const char *task_id,
                        const char *name, uint32_t attempts,
                        int *out_fd, WuBuOSTempDecision *out_decision)
{
    if (out_fd) *out_fd = -1;
    bool task_ok = task_id_valid(task_id);
    bool name_ok = temp_name_valid(name);
    if (!task_ok || !name_ok) {
        creator->stats.denied++;
        creator->stats.invalid_rejected++;
        decision_emit(creator, out_decision, WUBU_OS_TEMP_OP_CREATE, task_id,
                      name, attempts, WUBU_OS_TEMP_VERDICT_DENY,
                      WUBU_OS_TEMP_REASON_INVALID, EINVAL, 0u, 0u);
        return WUBU_OS_TEMP_EINVAL;
    }
    if (record_find_index(creator, name) < 0 &&
        creator->record_count >= creator->record_cap) {
        creator->stats.denied++;
        creator->stats.bound_rejected++;
        decision_emit(creator, out_decision, WUBU_OS_TEMP_OP_CREATE, task_id,
                      name, attempts, WUBU_OS_TEMP_VERDICT_DENY,
                      WUBU_OS_TEMP_REASON_BOUND, EMFILE, 0u, 0u);
        return WUBU_OS_TEMP_EBOUND;
    }

    creator->stats.create_attempts++;
    int fd = openat(creator->dir_fd, name,
                    O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                    (mode_t)creator->cfg.file_mode);
    if (fd >= 0) {
        struct stat st;
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            int saved = errno ? errno : EIO;
            (void)close(fd);
            (void)unlinkat(creator->dir_fd, name, 0);
            creator->stats.denied++;
            decision_emit(creator, out_decision, WUBU_OS_TEMP_OP_CREATE,
                          task_id, name, attempts, WUBU_OS_TEMP_VERDICT_DENY,
                          WUBU_OS_TEMP_REASON_IO, saved, 0u, 0u);
            return WUBU_OS_TEMP_EIO;
        }
        uint64_t dev = (uint64_t)st.st_dev;
        uint64_t ino = (uint64_t)st.st_ino;
        int rc = record_add(creator, name, task_id, dev, ino);
        if (rc != WUBU_OS_TEMP_OK) {
            (void)close(fd);
            (void)unlinkat(creator->dir_fd, name, 0);
            creator->stats.denied++;
            creator->stats.bound_rejected++;
            decision_emit(creator, out_decision, WUBU_OS_TEMP_OP_CREATE,
                          task_id, name, attempts, WUBU_OS_TEMP_VERDICT_DENY,
                          WUBU_OS_TEMP_REASON_BOUND, EMFILE, 0u, 0u);
            return WUBU_OS_TEMP_EBOUND;
        }
        creator->stats.created++;
        decision_emit(creator, out_decision, WUBU_OS_TEMP_OP_CREATE, task_id,
                      name, attempts, WUBU_OS_TEMP_VERDICT_ALLOW,
                      WUBU_OS_TEMP_REASON_CREATED, 0, dev, ino);
        if (out_fd) *out_fd = fd;
        else (void)close(fd);
        return WUBU_OS_TEMP_OK;
    }

    int err = errno;
    uint8_t reason = WUBU_OS_TEMP_REASON_IO;
    int rc = WUBU_OS_TEMP_EIO;
    if (err == EEXIST || err == ELOOP) {
        struct stat st;
        bool is_link = false;
        if (fstatat(creator->dir_fd, name, &st, AT_SYMLINK_NOFOLLOW) == 0) {
            is_link = S_ISLNK(st.st_mode);
        }
        if (is_link || err == ELOOP) {
            reason = WUBU_OS_TEMP_REASON_SYMLINK;
            rc = WUBU_OS_TEMP_ESYMLINK;
            creator->stats.symlink_rejected++;
        } else {
            reason = WUBU_OS_TEMP_REASON_PREEXISTING;
            rc = WUBU_OS_TEMP_EPREEXIST;
            creator->stats.preexisting_rejected++;
        }
    }
    creator->stats.denied++;
    decision_emit(creator, out_decision, WUBU_OS_TEMP_OP_CREATE, task_id,
                  name, attempts, WUBU_OS_TEMP_VERDICT_DENY, reason, err,
                  0u, 0u);
    return rc;
}

int wubu_os_temp_create(WuBuOSTempCreator *creator, const char *task_id,
                        const char *name, int *out_fd,
                        WuBuOSTempDecision *out_decision)
{
    if (out_fd) *out_fd = -1;
    if (!creator || !creator->ready) {
        if (out_decision) memset(out_decision, 0, sizeof(*out_decision));
        return WUBU_OS_TEMP_EINVAL;
    }
    return create_named(creator, task_id, name, 1u, out_fd, out_decision);
}

int wubu_os_temp_name_preview(const WuBuOSTempCreator *creator,
                              const char *task_id, uint64_t ordinal,
                              char *out, size_t cap)
{
    if (!creator || !task_id_valid(task_id) || !out || cap == 0u) {
        return WUBU_OS_TEMP_EINVAL;
    }
    uint64_t h = TEMP_FNV_OFFSET;
    h = fnv64_u64(h, creator->cfg.seed);
    h = fnv64_str(h, task_id);
    h = fnv64_u64(h, ordinal);
    int n = snprintf(out, cap, "%s%016llx", creator->cfg.name_prefix,
                     (unsigned long long)h);
    if (n < 0 || (size_t)n >= cap) return WUBU_OS_TEMP_EBOUND;
    if (!temp_name_valid(out)) return WUBU_OS_TEMP_EINVAL;
    return WUBU_OS_TEMP_OK;
}

int wubu_os_temp_create_auto(WuBuOSTempCreator *creator, const char *task_id,
                             char *out_name, size_t out_cap, int *out_fd,
                             WuBuOSTempDecision *out_decision)
{
    if (out_fd) *out_fd = -1;
    if (out_name && out_cap > 0u) out_name[0] = '\0';
    if (!creator || !creator->ready) {
        if (out_decision) memset(out_decision, 0, sizeof(*out_decision));
        return WUBU_OS_TEMP_EINVAL;
    }
    if (!task_id_valid(task_id)) {
        creator->stats.denied++;
        creator->stats.invalid_rejected++;
        decision_emit(creator, out_decision, WUBU_OS_TEMP_OP_CREATE, task_id,
                      "", 0u, WUBU_OS_TEMP_VERDICT_DENY,
                      WUBU_OS_TEMP_REASON_INVALID, EINVAL, 0u, 0u);
        return WUBU_OS_TEMP_EINVAL;
    }

    char candidate[WUBU_OS_TEMP_NAME_MAX];
    WuBuOSTempDecision last;
    memset(&last, 0, sizeof(last));
    for (uint32_t attempt = 1u; attempt <= creator->cfg.max_name_attempts; attempt++) {
        uint64_t ordinal = creator->auto_ordinal++;
        int rc = wubu_os_temp_name_preview(creator, task_id, ordinal,
                                           candidate, sizeof(candidate));
        if (rc != WUBU_OS_TEMP_OK) return rc;
        WuBuOSTempDecision decision;
        rc = create_named(creator, task_id, candidate, attempt, out_fd, &decision);
        last = decision;
        if (rc == WUBU_OS_TEMP_OK) {
            if (out_name && out_cap > 0u) {
                snprintf(out_name, out_cap, "%s", candidate);
            }
            if (out_decision) *out_decision = decision;
            return WUBU_OS_TEMP_OK;
        }
        if (rc != WUBU_OS_TEMP_EPREEXIST && rc != WUBU_OS_TEMP_ESYMLINK) {
            if (out_decision) *out_decision = decision;
            return rc;
        }
    }
    creator->stats.denied++;
    creator->stats.bound_rejected++;
    decision_emit(creator, out_decision, WUBU_OS_TEMP_OP_CREATE, task_id,
                  candidate, creator->cfg.max_name_attempts,
                  WUBU_OS_TEMP_VERDICT_DENY, WUBU_OS_TEMP_REASON_BOUND,
                  EEXIST, 0u, 0u);
    return WUBU_OS_TEMP_EBOUND;
}

/* ==========================================================================
 * Same-task open with identity check
 * ========================================================================== */

int wubu_os_temp_open(WuBuOSTempCreator *creator, const char *task_id,
                      const char *name, int *out_fd,
                      WuBuOSTempDecision *out_decision)
{
    if (out_fd) *out_fd = -1;
    if (!creator || !creator->ready) {
        if (out_decision) memset(out_decision, 0, sizeof(*out_decision));
        return WUBU_OS_TEMP_EINVAL;
    }
    if (!task_id_valid(task_id) || !temp_name_valid(name)) {
        creator->stats.denied++;
        creator->stats.invalid_rejected++;
        decision_emit(creator, out_decision, WUBU_OS_TEMP_OP_OPEN, task_id,
                      name, 0u, WUBU_OS_TEMP_VERDICT_DENY,
                      WUBU_OS_TEMP_REASON_INVALID, EINVAL, 0u, 0u);
        return WUBU_OS_TEMP_EINVAL;
    }
    creator->stats.open_attempts++;

    WuBuOSTempRecord *rec = record_find(creator, name);
    if (!rec) {
        creator->stats.denied++;
        creator->stats.unknown_rejected++;
        decision_emit(creator, out_decision, WUBU_OS_TEMP_OP_OPEN, task_id,
                      name, 0u, WUBU_OS_TEMP_VERDICT_DENY,
                      WUBU_OS_TEMP_REASON_UNKNOWN, ENOENT, 0u, 0u);
        return WUBU_OS_TEMP_EDENIED;
    }
    if (strcmp(rec->task_id, task_id) != 0) {
        creator->stats.denied++;
        creator->stats.cross_task_rejected++;
        decision_emit(creator, out_decision, WUBU_OS_TEMP_OP_OPEN, task_id,
                      name, 0u, WUBU_OS_TEMP_VERDICT_DENY,
                      WUBU_OS_TEMP_REASON_CROSS_TASK, EPERM, 0u, 0u);
        return WUBU_OS_TEMP_EDENIED;
    }

    int fd = openat(creator->dir_fd, name,
                    O_RDWR | O_NOFOLLOW | O_CLOEXEC | O_NOCTTY | O_NONBLOCK);
    if (fd < 0) {
        int err = errno;
        uint8_t reason = WUBU_OS_TEMP_REASON_IO;
        if (err == ELOOP) {
            reason = WUBU_OS_TEMP_REASON_SYMLINK;
            creator->stats.symlink_rejected++;
        } else if (err == ENOENT) {
            reason = WUBU_OS_TEMP_REASON_REPLACED;
            creator->stats.replaced_rejected++;
        }
        creator->stats.denied++;
        decision_emit(creator, out_decision, WUBU_OS_TEMP_OP_OPEN, task_id,
                      name, 0u, WUBU_OS_TEMP_VERDICT_DENY, reason, err,
                      0u, 0u);
        return WUBU_OS_TEMP_EDENIED;
    }
    struct stat st;
    int stat_rc = fstat(fd, &st);
    if (stat_rc != 0 || !S_ISREG(st.st_mode) ||
        (uint64_t)st.st_dev != rec->dev || (uint64_t)st.st_ino != rec->ino) {
        int err = stat_rc != 0 ? errno : ESTALE;
        (void)close(fd);
        creator->stats.denied++;
        creator->stats.replaced_rejected++;
        decision_emit(creator, out_decision, WUBU_OS_TEMP_OP_OPEN, task_id,
                      name, 0u, WUBU_OS_TEMP_VERDICT_DENY,
                      WUBU_OS_TEMP_REASON_REPLACED, err, 0u, 0u);
        return WUBU_OS_TEMP_EDENIED;
    }

    creator->stats.opened++;
    decision_emit(creator, out_decision, WUBU_OS_TEMP_OP_OPEN, task_id, name,
                  0u, WUBU_OS_TEMP_VERDICT_ALLOW, WUBU_OS_TEMP_REASON_OPENED,
                  0, rec->dev, rec->ino);
    if (out_fd) *out_fd = fd;
    else (void)close(fd);
    return WUBU_OS_TEMP_OK;
}

/* ==========================================================================
 * Trace / stats accessors
 * ========================================================================== */

const WuBuOSTempDecision *wubu_os_temp_trace_get(const WuBuOSTempCreator *creator,
                                                 uint32_t index)
{
    if (!creator || !creator->trace || index >= creator->trace_count) return NULL;
    uint32_t pos = (creator->trace_head + index) % creator->trace_cap;
    return &creator->trace[pos];
}

uint32_t wubu_os_temp_trace_count(const WuBuOSTempCreator *creator)
{
    return creator ? creator->trace_count : 0u;
}

uint64_t wubu_os_temp_trace_digest(const WuBuOSTempCreator *creator)
{
    return creator ? creator->trace_digest : 0u;
}

void wubu_os_temp_stats(const WuBuOSTempCreator *creator, WuBuOSTempStats *out)
{
    if (!out) return;
    if (!creator) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = creator->stats;
}

const char *wubu_os_temp_reason_name(uint8_t reason)
{
    switch (reason) {
    case WUBU_OS_TEMP_REASON_CREATED:     return "created";
    case WUBU_OS_TEMP_REASON_OPENED:      return "opened";
    case WUBU_OS_TEMP_REASON_PREEXISTING: return "preexisting";
    case WUBU_OS_TEMP_REASON_SYMLINK:     return "symlink";
    case WUBU_OS_TEMP_REASON_CROSS_TASK:  return "cross_task";
    case WUBU_OS_TEMP_REASON_UNKNOWN:     return "unknown";
    case WUBU_OS_TEMP_REASON_REPLACED:    return "replaced";
    case WUBU_OS_TEMP_REASON_INVALID:     return "invalid";
    case WUBU_OS_TEMP_REASON_BOUND:       return "bound";
    case WUBU_OS_TEMP_REASON_IO:          return "io";
    default:                              return "invalid";
    }
}