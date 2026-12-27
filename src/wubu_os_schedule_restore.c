/*
 * wubu_os_schedule_restore.c -- Verified scheduled-task restore for WuBuOS.
 *
 * The record is verified before any task field is parsed: structural checks,
 * CRC32C over the payload, then HMAC-SHA256 under the configured host trust
 * key.  A structurally valid record produced without the key is a forgery;
 * a record edited after signing is tampering.  Both fail closed and clear
 * any previously active restored schedule.  A verified record still waits
 * for the per-resume approver callback before a task becomes active.
 */
#include "wubu_os_schedule_restore.h"

#include "wubu_kvfs_pager.h"
#include "wubu_os_agent.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SCHED_MAGIC          "WUBUSCHD"
#define SCHED_MAGIC_BYTES    8u
#define SCHED_HEADER_BYTES   24u
#define SCHED_MAC_BYTES      32u
#define SCHED_HMAC_BLOCK     64u

static uint32_t sched_get_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t sched_get_u64(const uint8_t *p)
{
    return (uint64_t)sched_get_u32(p) | ((uint64_t)sched_get_u32(p + 4u) << 32);
}

static void sched_put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void sched_put_u64(uint8_t *p, uint64_t v)
{
    sched_put_u32(p, (uint32_t)(v & 0xFFFFFFFFu));
    sched_put_u32(p + 4u, (uint32_t)(v >> 32));
}

static bool sched_name_valid(const char *name, size_t len, size_t max_name_bytes)
{
    if (len == 0u || len > max_name_bytes || len >= WUBU_OS_SCHEDULE_RESTORE_NAME_MAX) {
        return false;
    }
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)name[i];
        if (c < 0x21u || c > 0x7Eu || c == '"' || c == '\\') return false;
    }
    return true;
}

static void sched_hmac_sha256(const uint8_t *key, size_t key_len,
                              const uint8_t *msg, size_t msg_len,
                              uint8_t out[SCHED_MAC_BYTES])
{
    uint8_t kblock[SCHED_HMAC_BLOCK];
    uint8_t ipad[SCHED_HMAC_BLOCK];
    uint8_t opad[SCHED_HMAC_BLOCK];
    uint8_t buf[SCHED_HMAC_BLOCK + WUBU_OS_SCHEDULE_RESTORE_RECORD_MAX];
    uint8_t inner[SCHED_MAC_BYTES];

    memset(kblock, 0, sizeof(kblock));
    if (key_len > SCHED_HMAC_BLOCK) {
        (void)wubu_os_agent_sha256(key, key_len, kblock);
    } else if (key_len > 0u) {
        memcpy(kblock, key, key_len);
    }
    for (size_t i = 0; i < SCHED_HMAC_BLOCK; i++) {
        ipad[i] = (uint8_t)(kblock[i] ^ 0x36u);
        opad[i] = (uint8_t)(kblock[i] ^ 0x5Cu);
    }

    memcpy(buf, ipad, SCHED_HMAC_BLOCK);
    if (msg_len > 0u) memcpy(buf + SCHED_HMAC_BLOCK, msg, msg_len);
    (void)wubu_os_agent_sha256(buf, SCHED_HMAC_BLOCK + msg_len, inner);

    memcpy(buf, opad, SCHED_HMAC_BLOCK);
    memcpy(buf + SCHED_HMAC_BLOCK, inner, SCHED_MAC_BYTES);
    (void)wubu_os_agent_sha256(buf, SCHED_HMAC_BLOCK + SCHED_MAC_BYTES, out);
}

static bool sched_bytes_equal(const uint8_t *a, const uint8_t *b, size_t len)
{
    unsigned diff = 0u;
    for (size_t i = 0; i < len; i++) diff |= (unsigned)(a[i] ^ b[i]);
    return diff == 0u;
}

void wubu_os_schedule_restore_default_config(WuBuOSScheduleRestoreCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_tasks = WUBU_OS_SCHEDULE_RESTORE_MAX_TASKS;
    cfg->max_name_bytes = WUBU_OS_SCHEDULE_RESTORE_NAME_MAX - 1u;
}

static bool sched_cfg_valid(const WuBuOSScheduleRestoreCfg *cfg)
{
    if (!cfg) return false;
    if (cfg->max_tasks == 0u || cfg->max_tasks > WUBU_OS_SCHEDULE_RESTORE_MAX_TASKS) {
        return false;
    }
    if (cfg->max_name_bytes == 0u ||
        cfg->max_name_bytes >= WUBU_OS_SCHEDULE_RESTORE_NAME_MAX) {
        return false;
    }
    return true;
}

int wubu_os_schedule_restore_init(WuBuOSScheduleRestore *restore,
                                  const WuBuOSScheduleRestoreCfg *cfg)
{
    if (!restore || !sched_cfg_valid(cfg)) return WUBU_OS_SCHEDULE_RESTORE_EINVAL;
    memset(restore, 0, sizeof(*restore));
    restore->cfg = *cfg;
    return 0;
}

size_t wubu_os_schedule_restore_record_size(const WuBuOSScheduleSpec *tasks,
                                            uint32_t task_count)
{
    size_t payload = 0u;
    if (!tasks) return 0u;
    for (uint32_t i = 0; i < task_count; i++) {
        size_t n = strnlen(tasks[i].name, WUBU_OS_SCHEDULE_RESTORE_NAME_MAX);
        payload += WUBU_OS_SCHEDULE_RESTORE_ENTRY_OVERHEAD + n;
    }
    return SCHED_HEADER_BYTES + payload + SCHED_MAC_BYTES;
}

static int sched_validate_specs(const WuBuOSScheduleRestoreCfg *cfg,
                                const WuBuOSScheduleSpec *tasks,
                                uint32_t task_count,
                                size_t *out_payload_len)
{
    if (!tasks && task_count > 0u) return WUBU_OS_SCHEDULE_RESTORE_EINVAL;
    if (task_count > cfg->max_tasks) return WUBU_OS_SCHEDULE_RESTORE_EBOUND;

    size_t payload = 0u;
    for (uint32_t i = 0; i < task_count; i++) {
        size_t n = strnlen(tasks[i].name, WUBU_OS_SCHEDULE_RESTORE_NAME_MAX);
        if (!sched_name_valid(tasks[i].name, n, cfg->max_name_bytes)) {
            return WUBU_OS_SCHEDULE_RESTORE_EFORMAT;
        }
        for (uint32_t j = 0; j < i; j++) {
            if (tasks[j].id == tasks[i].id) return WUBU_OS_SCHEDULE_RESTORE_EFORMAT;
        }
        payload += WUBU_OS_SCHEDULE_RESTORE_ENTRY_OVERHEAD + n;
    }
    if (SCHED_HEADER_BYTES + payload + SCHED_MAC_BYTES >
        WUBU_OS_SCHEDULE_RESTORE_RECORD_MAX) {
        return WUBU_OS_SCHEDULE_RESTORE_EBOUND;
    }
    if (out_payload_len) *out_payload_len = payload;
    return 0;
}

int wubu_os_schedule_restore_encode(const WuBuOSScheduleRestoreCfg *cfg,
                                    const WuBuOSScheduleSpec *tasks,
                                    uint32_t task_count,
                                    uint8_t *out, size_t out_cap,
                                    size_t *out_len)
{
    if (!sched_cfg_valid(cfg) || !cfg->has_trust_key || !out || !out_len) {
        return WUBU_OS_SCHEDULE_RESTORE_EINVAL;
    }

    size_t payload_len = 0u;
    int rc = sched_validate_specs(cfg, tasks, task_count, &payload_len);
    if (rc != 0) return rc;

    size_t total = SCHED_HEADER_BYTES + payload_len + SCHED_MAC_BYTES;
    if (out_cap < total) return WUBU_OS_SCHEDULE_RESTORE_EBOUND;

    memcpy(out, SCHED_MAGIC, SCHED_MAGIC_BYTES);
    sched_put_u32(out + 8u, task_count);
    sched_put_u32(out + 12u, (uint32_t)payload_len);
    sched_put_u32(out + 20u, 0u);

    size_t pos = SCHED_HEADER_BYTES;
    for (uint32_t i = 0; i < task_count; i++) {
        size_t n = strnlen(tasks[i].name, WUBU_OS_SCHEDULE_RESTORE_NAME_MAX);
        sched_put_u32(out + pos, tasks[i].id);
        sched_put_u32(out + pos + 4u, (uint32_t)n);
        sched_put_u32(out + pos + 8u, tasks[i].flags);
        sched_put_u32(out + pos + 12u, 0u);
        sched_put_u64(out + pos + 16u, tasks[i].interval_ms);
        sched_put_u64(out + pos + 24u, tasks[i].due_ms);
        memcpy(out + pos + WUBU_OS_SCHEDULE_RESTORE_ENTRY_OVERHEAD, tasks[i].name, n);
        pos += WUBU_OS_SCHEDULE_RESTORE_ENTRY_OVERHEAD + n;
    }

    sched_put_u32(out + 16u,
                  wubu_kvfs_pager_crc32c(out + SCHED_HEADER_BYTES, payload_len));
    sched_hmac_sha256(cfg->trust_key, WUBU_OS_SCHEDULE_RESTORE_KEY_BYTES,
                      out, SCHED_HEADER_BYTES + payload_len,
                      out + SCHED_HEADER_BYTES + payload_len);
    *out_len = total;
    return 0;
}

static int sched_verify_record(const WuBuOSScheduleRestoreCfg *cfg,
                               const uint8_t *record, size_t record_len,
                               uint32_t *out_count,
                               WuBuOSScheduleSpec *out_specs,
                               uint8_t digest[WUBU_OS_SCHEDULE_RESTORE_DIGEST_BYTES],
                               bool *out_forged, bool *out_tampered)
{
    if (out_forged) *out_forged = false;
    if (out_tampered) *out_tampered = false;

    if (record_len < SCHED_HEADER_BYTES + SCHED_MAC_BYTES) {
        return WUBU_OS_SCHEDULE_RESTORE_EFORMAT;
    }
    if (memcmp(record, SCHED_MAGIC, SCHED_MAGIC_BYTES) != 0) {
        return WUBU_OS_SCHEDULE_RESTORE_EFORMAT;
    }
    if (sched_get_u32(record + 20u) != 0u) {
        return WUBU_OS_SCHEDULE_RESTORE_EFORMAT;
    }

    uint32_t task_count = sched_get_u32(record + 8u);
    uint32_t payload_len = sched_get_u32(record + 12u);
    uint32_t payload_crc = sched_get_u32(record + 16u);

    if (task_count > cfg->max_tasks || task_count > WUBU_OS_SCHEDULE_RESTORE_MAX_TASKS) {
        return WUBU_OS_SCHEDULE_RESTORE_EBOUND;
    }
    if ((size_t)payload_len != record_len - SCHED_HEADER_BYTES - SCHED_MAC_BYTES) {
        return WUBU_OS_SCHEDULE_RESTORE_EFORMAT;
    }
    if (payload_len > WUBU_OS_SCHEDULE_RESTORE_RECORD_MAX) {
        return WUBU_OS_SCHEDULE_RESTORE_EBOUND;
    }

    const uint8_t *payload = record + SCHED_HEADER_BYTES;
    if (wubu_kvfs_pager_crc32c(payload, payload_len) != payload_crc) {
        if (out_tampered) *out_tampered = true;
        return WUBU_OS_SCHEDULE_RESTORE_ECRC;
    }

    uint8_t mac[SCHED_MAC_BYTES];
    sched_hmac_sha256(cfg->trust_key, WUBU_OS_SCHEDULE_RESTORE_KEY_BYTES,
                      record, SCHED_HEADER_BYTES + payload_len, mac);
    if (!sched_bytes_equal(mac, record + SCHED_HEADER_BYTES + payload_len,
                           SCHED_MAC_BYTES)) {
        if (out_forged) *out_forged = true;
        return WUBU_OS_SCHEDULE_RESTORE_EMAC;
    }

    /* Integrity is established; now parse the canonical payload strictly. */
    size_t pos = 0u;
    for (uint32_t i = 0; i < task_count; i++) {
        if (payload_len - pos < WUBU_OS_SCHEDULE_RESTORE_ENTRY_OVERHEAD) {
            return WUBU_OS_SCHEDULE_RESTORE_EFORMAT;
        }
        const uint8_t *e = payload + pos;
        uint32_t id = sched_get_u32(e);
        uint32_t name_len = sched_get_u32(e + 4u);
        uint32_t flags = sched_get_u32(e + 8u);
        uint32_t entry_reserved = sched_get_u32(e + 12u);
        uint64_t interval_ms = sched_get_u64(e + 16u);
        uint64_t due_ms = sched_get_u64(e + 24u);

        if (entry_reserved != 0u) return WUBU_OS_SCHEDULE_RESTORE_EFORMAT;
        if (name_len > cfg->max_name_bytes ||
            name_len >= WUBU_OS_SCHEDULE_RESTORE_NAME_MAX) {
            return WUBU_OS_SCHEDULE_RESTORE_EFORMAT;
        }
        pos += WUBU_OS_SCHEDULE_RESTORE_ENTRY_OVERHEAD;
        if (payload_len - pos < name_len) return WUBU_OS_SCHEDULE_RESTORE_EFORMAT;

        char name[WUBU_OS_SCHEDULE_RESTORE_NAME_MAX];
        memcpy(name, payload + pos, name_len);
        name[name_len] = '\0';
        if (!sched_name_valid(name, name_len, cfg->max_name_bytes)) {
            return WUBU_OS_SCHEDULE_RESTORE_EFORMAT;
        }
        pos += name_len;

        for (uint32_t j = 0; j < i; j++) {
            if (out_specs[j].id == id) return WUBU_OS_SCHEDULE_RESTORE_EFORMAT;
        }

        WuBuOSScheduleSpec *spec = &out_specs[i];
        memset(spec, 0, sizeof(*spec));
        spec->id = id;
        spec->flags = flags;
        spec->interval_ms = interval_ms;
        spec->due_ms = due_ms;
        memcpy(spec->name, name, name_len + 1u);
    }
    if (pos != payload_len) return WUBU_OS_SCHEDULE_RESTORE_EFORMAT;

    (void)wubu_os_agent_sha256(record, record_len, digest);
    *out_count = task_count;
    return 0;
}

static const char *sched_decision_name(WuBuOSScheduleDecision d)
{
    switch (d) {
        case WUBU_OS_SCHEDULE_DECISION_APPROVED: return "approved";
        case WUBU_OS_SCHEDULE_DECISION_REJECTED: return "rejected";
        case WUBU_OS_SCHEDULE_DECISION_PENDING:  return "pending";
        default: return "unknown";
    }
}

int wubu_os_schedule_restore_resume(WuBuOSScheduleRestore *restore,
                                    const uint8_t *record, size_t record_len,
                                    WuBuOSScheduleApprover approver,
                                    void *approver_ctx,
                                    uint64_t session_nonce,
                                    WuBuOSScheduleRestoreReport *report)
{
    if (!restore || !sched_cfg_valid(&restore->cfg)) {
        return WUBU_OS_SCHEDULE_RESTORE_EINVAL;
    }
    if (!record) return WUBU_OS_SCHEDULE_RESTORE_EINVAL;
    if (session_nonce == 0u) return WUBU_OS_SCHEDULE_RESTORE_ENONCE;
    if (!restore->cfg.has_trust_key) return WUBU_OS_SCHEDULE_RESTORE_EINVAL;

    /* Every resume attempt starts from an inert state: a rejected attempt
     * must never leave a previously active schedule running. */
    WuBuOSScheduleRestoreStats prior_stats = restore->stats;
    memset(restore->tasks, 0, sizeof(restore->tasks));
    memset(restore->record_digest, 0, sizeof(restore->record_digest));
    restore->task_count = 0u;
    restore->session_nonce = session_nonce;
    restore->restored = false;
    restore->record_verified = false;
    restore->record_rejected = false;
    restore->stats = prior_stats;
    restore->stats.resumes++;

    WuBuOSScheduleRestoreReport local;
    memset(&local, 0, sizeof(local));
    local.session_nonce = session_nonce;

    WuBuOSScheduleSpec specs[WUBU_OS_SCHEDULE_RESTORE_MAX_TASKS];
    memset(specs, 0, sizeof(specs));
    uint32_t task_count = 0u;
    bool forged = false;
    bool tampered = false;
    int rc = sched_verify_record(&restore->cfg, record, record_len,
                                 &task_count, specs, local.record_digest,
                                 &forged, &tampered);
    if (rc != 0) {
        restore->stats.rejected_forged += forged ? 1u : 0u;
        restore->stats.rejected_tampered += tampered ? 1u : 0u;
        restore->stats.rejected_format += (!forged && !tampered) ? 1u : 0u;
        local.record_verified = false;
        local.record_rejected = true;
        restore->record_rejected = true;
        if (report) *report = local;
        return rc;
    }

    restore->stats.verified++;
    restore->stats.tasks_unapproved_inactive = 0u;
    local.record_verified = true;
    local.record_rejected = false;
    restore->record_verified = true;
    local.task_count = task_count;
    memcpy(restore->record_digest, local.record_digest,
           WUBU_OS_SCHEDULE_RESTORE_DIGEST_BYTES);
    restore->task_count = task_count;
    restore->restored = true;

    for (uint32_t i = 0; i < task_count; i++) {
        WuBuOSRestoredTask *task = &restore->tasks[i];
        task->spec = specs[i];
        task->decision_seq = i + 1u;

        if (approver && approver(approver_ctx, &task->spec, session_nonce)) {
            task->decision = WUBU_OS_SCHEDULE_DECISION_APPROVED;
            task->active = true;
            task->approval_nonce = session_nonce;
            local.approved_count++;
            local.active_count++;
        } else if (approver) {
            task->decision = WUBU_OS_SCHEDULE_DECISION_REJECTED;
            task->active = false;
            local.rejected_count++;
            restore->stats.tasks_unapproved_inactive++;
        } else {
            task->decision = WUBU_OS_SCHEDULE_DECISION_PENDING;
            task->active = false;
            local.pending_count++;
            restore->stats.tasks_unapproved_inactive++;
        }
    }

    if (report) *report = local;
    return 0;
}

bool wubu_os_schedule_restore_task_active(const WuBuOSScheduleRestore *restore,
                                          uint32_t task_id)
{
    if (!restore) return false;
    for (uint32_t i = 0; i < restore->task_count; i++) {
        if (restore->tasks[i].spec.id == task_id) {
            return restore->tasks[i].active;
        }
    }
    return false;
}

typedef struct {
    char  *buf;
    size_t cap;
    size_t len;
} SchedSink;

static void sched_sink_printf(SchedSink *sink, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) {
        va_end(ap2);
        return;
    }
    if (sink->buf && sink->cap > sink->len) {
        (void)vsnprintf(sink->buf + sink->len, sink->cap - sink->len, fmt, ap2);
    }
    va_end(ap2);
    sink->len += (size_t)need;
}

static void sched_hex(const uint8_t *bytes, size_t len, char *out)
{
    static const char digits[] = "0123456789abcdef";
    for (size_t i = 0; i < len; i++) {
        out[i * 2u] = digits[(bytes[i] >> 4) & 0x0Fu];
        out[i * 2u + 1u] = digits[bytes[i] & 0x0Fu];
    }
    out[len * 2u] = '\0';
}

static size_t sched_trace_render(const WuBuOSScheduleRestore *restore,
                                 char *buf, size_t cap)
{
    char digest_hex[WUBU_OS_SCHEDULE_RESTORE_DIGEST_BYTES * 2u + 1u];
    sched_hex(restore->record_digest,
              WUBU_OS_SCHEDULE_RESTORE_DIGEST_BYTES, digest_hex);

    SchedSink sink = { buf, cap, 0u };
    uint32_t approved = 0u, rejected = 0u, pending = 0u, active = 0u;
    for (uint32_t i = 0; i < restore->task_count; i++) {
        if (restore->tasks[i].decision == WUBU_OS_SCHEDULE_DECISION_APPROVED) approved++;
        else if (restore->tasks[i].decision == WUBU_OS_SCHEDULE_DECISION_REJECTED) rejected++;
        else pending++;
        if (restore->tasks[i].active) active++;
    }

    sched_sink_printf(&sink,
        "{\"kind\":\"schedule_restore\",\"record_verified\":%s,"
        "\"record_rejected\":%s,\"record_digest\":\"%s\","
        "\"session_nonce\":\"0x%016llx\",\"task_count\":%u,"
        "\"approved_count\":%u,\"rejected_count\":%u,\"pending_count\":%u,"
        "\"active_count\":%u}\n",
        (restore->record_verified) ? "true" : "false",
        (restore->record_rejected) ? "true" : "false",
        digest_hex, (unsigned long long)restore->session_nonce,
        restore->task_count, approved, rejected, pending, active);

    for (uint32_t i = 0; i < restore->task_count; i++) {
        const WuBuOSRestoredTask *task = &restore->tasks[i];
        sched_sink_printf(&sink,
            "{\"kind\":\"schedule_decision\",\"record_digest\":\"%s\","
            "\"session_nonce\":\"0x%016llx\",\"seq\":%u,\"task_id\":%u,"
            "\"name\":\"%s\",\"decision\":\"%s\",\"active\":%s}\n",
            digest_hex, (unsigned long long)restore->session_nonce,
            task->decision_seq, task->spec.id, task->spec.name,
            sched_decision_name(task->decision),
            task->active ? "true" : "false");
    }
    return sink.len;
}

size_t wubu_os_schedule_restore_trace_write(const WuBuOSScheduleRestore *restore,
                                            char *buf, size_t cap,
                                            size_t *out_len)
{
    if (!restore) {
        if (out_len) *out_len = 0u;
        return 0u;
    }
    size_t need = sched_trace_render(restore, NULL, 0u);
    if (buf && cap > 0u) {
        size_t written = sched_trace_render(restore, buf, cap);
        if (written < cap) buf[written] = '\0';
        else buf[cap - 1u] = '\0';
    }
    if (out_len) *out_len = need;
    return need;
}

int wubu_os_schedule_restore_trace_write_file(const WuBuOSScheduleRestore *restore,
                                              const char *path)
{
    if (!restore || !path) return WUBU_OS_SCHEDULE_RESTORE_EINVAL;
    size_t need = sched_trace_render(restore, NULL, 0u);
    char *buf = (char *)malloc(need + 1u);
    if (!buf) return WUBU_OS_SCHEDULE_RESTORE_EINVAL;
    size_t written = sched_trace_render(restore, buf, need + 1u);
    buf[written] = '\0';

    FILE *f = fopen(path, "wb");
    if (!f) {
        free(buf);
        return WUBU_OS_SCHEDULE_RESTORE_EINVAL;
    }
    size_t stored = fwrite(buf, 1u, written, f);
    int close_rc = fclose(f);
    free(buf);
    return (stored == written && close_rc == 0) ? 0 : WUBU_OS_SCHEDULE_RESTORE_EINVAL;
}