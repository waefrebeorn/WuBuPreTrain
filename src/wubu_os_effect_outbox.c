/*
 * wubu_os_effect_outbox.c -- Irreversible-effect outbox for wubuos semantic
 * transactions.  The implementation is self-contained: classification,
 * staging, commit release, abort discard, tamper/torn rejection and trace
 * export all live behind include/wubu_os_effect_outbox.h.
 */
#include "wubu_os_effect_outbox.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define WUBU_OS_EFFECT_HEADER_BYTES  52u
#define WUBU_OS_EFFECT_TRAILER_BYTES 4u
#define WUBU_OS_EFFECT_RECORD_MIN    (WUBU_OS_EFFECT_HEADER_BYTES + WUBU_OS_EFFECT_TRAILER_BYTES)
#define WUBU_OS_EFFECT_MAGIC_0 'W'
#define WUBU_OS_EFFECT_MAGIC_1 'E'
#define WUBU_OS_EFFECT_MAGIC_2 'O'
#define WUBU_OS_EFFECT_MAGIC_3 'X'
#define WUBU_OS_EFFECT_TRAILER_0 'W'
#define WUBU_OS_EFFECT_TRAILER_1 'E'
#define WUBU_OS_EFFECT_TRAILER_2 'O'
#define WUBU_OS_EFFECT_TRAILER_3 'C'

enum {
    WUBU_OS_EFFECT_RECORD_STAGE = 1,
    WUBU_OS_EFFECT_RECORD_RELEASE = 2,
    WUBU_OS_EFFECT_RECORD_COMMIT = 3,
    WUBU_OS_EFFECT_RECORD_ABORT = 4
};

static const uint8_t g_header_magic[4] = {
    WUBU_OS_EFFECT_MAGIC_0, WUBU_OS_EFFECT_MAGIC_1,
    WUBU_OS_EFFECT_MAGIC_2, WUBU_OS_EFFECT_MAGIC_3
};

static const uint8_t g_trailer_magic[4] = {
    WUBU_OS_EFFECT_TRAILER_0, WUBU_OS_EFFECT_TRAILER_1,
    WUBU_OS_EFFECT_TRAILER_2, WUBU_OS_EFFECT_TRAILER_3
};

static uint32_t get_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t get_u64(const uint8_t *p)
{
    return (uint64_t)get_u32(p) | ((uint64_t)get_u32(p + 4) << 32);
}

static void put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void put_u64(uint8_t *p, uint64_t v)
{
    put_u32(p, (uint32_t)(v & 0xFFFFFFFFu));
    put_u32(p + 4, (uint32_t)(v >> 32));
}

static uint32_t crc32c_update(uint32_t crc, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)p[i];
        for (int bit = 0; bit < 8; bit++) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0x82F63B78u & mask);
        }
    }
    return crc;
}

static uint32_t crc32c_compute(const void *data, size_t len)
{
    return crc32c_update(0xFFFFFFFFu, data, len) ^ 0xFFFFFFFFu;
}

static int write_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    size_t written = 0;
    while (written < len) {
        ssize_t n = write(fd, p + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        written += (size_t)n;
    }
    return 0;
}

static char *dup_bytes(const char *src, size_t len)
{
    char *dst = (char *)malloc(len + 1u);
    if (!dst) return NULL;
    if (len > 0u && src) memcpy(dst, src, len);
    dst[len] = '\0';
    return dst;
}

static void free_entry(WuBuOSEffectOutboxEntry *e)
{
    free(e->sink);
    free(e->payload);
    e->sink = NULL;
    e->payload = NULL;
    e->sink_len = 0u;
    e->payload_len = 0u;
}

static void entry_view(const WuBuOSEffectOutboxEntry *e, WuBuOSEffectRecord *out)
{
    out->effect_id = e->effect_id;
    out->idempotency_key = e->idempotency_key;
    out->effect_class = e->effect_class;
    out->status = e->status;
    out->sink = e->sink ? e->sink : "";
    out->payload = e->payload ? e->payload : "";
    out->payload_len = e->payload_len;
}

void wubu_os_effect_outbox_default_config(WuBuOSEffectOutboxCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_effects = 256u;
    cfg->max_payload_bytes = 4096u;
    cfg->max_sink_bytes = 256u;
    cfg->log_max_bytes = (size_t)1u << 20;
    cfg->sync_on_write = true;
}

int wubu_os_effect_outbox_validate_config(const WuBuOSEffectOutboxCfg *cfg)
{
    if (!cfg) return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    if (!cfg->classify) return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    if (cfg->max_effects == 0u) return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    if (cfg->max_payload_bytes == 0u) return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    if (cfg->max_sink_bytes == 0u) return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    if (cfg->max_payload_bytes > (size_t)UINT32_MAX) return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    if (cfg->max_sink_bytes > (size_t)UINT32_MAX) return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    if (cfg->max_effects > SIZE_MAX / sizeof(WuBuOSEffectOutboxEntry)) {
        return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    }
    if (!memchr(cfg->log_path, '\0', sizeof(cfg->log_path))) {
        return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    }
    if (cfg->log_path[0] != '\0' && cfg->log_max_bytes < WUBU_OS_EFFECT_RECORD_MIN) {
        return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    }
    if (cfg->log_max_bytes > 0u && cfg->log_max_bytes < WUBU_OS_EFFECT_RECORD_MIN) {
        return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    }
    return WUBU_OS_EFFECT_OUTBOX_OK;
}

static int init_empty(WuBuOSEffectOutbox *outbox, const WuBuOSEffectOutboxCfg *cfg)
{
    memset(outbox, 0, sizeof(*outbox));
    outbox->cfg = *cfg;
    outbox->entries = (WuBuOSEffectOutboxEntry *)calloc(cfg->max_effects,
                                                         sizeof(WuBuOSEffectOutboxEntry));
    if (!outbox->entries) return WUBU_OS_EFFECT_OUTBOX_ENOMEM;
    outbox->capacity = cfg->max_effects;
    outbox->next_seq = 1u;
    outbox->state = WUBU_OS_EFFECT_OUTBOX_OPEN;
    outbox->log_fd = -1;
    outbox->ready = true;
    return WUBU_OS_EFFECT_OUTBOX_OK;
}

int wubu_os_effect_outbox_init(WuBuOSEffectOutbox *outbox,
                               const WuBuOSEffectOutboxCfg *cfg)
{
    if (!outbox) return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    int vrc = wubu_os_effect_outbox_validate_config(cfg);
    if (vrc != WUBU_OS_EFFECT_OUTBOX_OK) return vrc;

    int rc = init_empty(outbox, cfg);
    if (rc != WUBU_OS_EFFECT_OUTBOX_OK) return rc;

    if (cfg->log_path[0] != '\0') {
        int fd = open(cfg->log_path, O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd < 0) {
            int err = (errno == EEXIST) ? WUBU_OS_EFFECT_OUTBOX_ESTATE
                                        : WUBU_OS_EFFECT_OUTBOX_EIO;
            wubu_os_effect_outbox_destroy(outbox);
            return err;
        }
        outbox->log_fd = fd;
    }
    return WUBU_OS_EFFECT_OUTBOX_OK;
}

void wubu_os_effect_outbox_destroy(WuBuOSEffectOutbox *outbox)
{
    if (!outbox) return;
    if (outbox->entries) {
        for (size_t i = 0; i < outbox->count; i++) free_entry(&outbox->entries[i]);
        free(outbox->entries);
    }
    if (outbox->log_fd >= 0) {
        (void)close(outbox->log_fd);
        outbox->log_fd = -1;
    }
    memset(outbox, 0, sizeof(*outbox));
    outbox->log_fd = -1;
}

static int append_record(WuBuOSEffectOutbox *outbox, uint32_t type,
                         uint64_t effect_id, uint64_t idempotency_key,
                         uint32_t effect_class, const char *payload,
                         size_t payload_len, const char *sink, size_t sink_len)
{
    if (payload_len > (size_t)UINT32_MAX || sink_len > (size_t)UINT32_MAX) {
        return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    }
    size_t total = WUBU_OS_EFFECT_HEADER_BYTES + payload_len + sink_len +
                   WUBU_OS_EFFECT_TRAILER_BYTES;
    if (outbox->log_fd >= 0) {
        if (outbox->log_bytes > outbox->cfg.log_max_bytes ||
            total > outbox->cfg.log_max_bytes - outbox->log_bytes) {
            return WUBU_OS_EFFECT_OUTBOX_ECAP;
        }
    }

    uint8_t *buf = (uint8_t *)calloc(1u, total);
    if (!buf) return WUBU_OS_EFFECT_OUTBOX_ENOMEM;

    memcpy(buf, g_header_magic, 4u);
    put_u32(buf + 4, type);
    put_u32(buf + 8, 0u);
    put_u64(buf + 12, outbox->next_seq);
    put_u64(buf + 20, effect_id);
    put_u64(buf + 28, idempotency_key);
    put_u32(buf + 36, effect_class);
    put_u32(buf + 40, (uint32_t)payload_len);
    put_u32(buf + 44, (uint32_t)sink_len);
    put_u32(buf + 48, 0u);
    if (payload_len > 0u && payload) {
        memcpy(buf + WUBU_OS_EFFECT_HEADER_BYTES, payload, payload_len);
    }
    if (sink_len > 0u && sink) {
        memcpy(buf + WUBU_OS_EFFECT_HEADER_BYTES + payload_len, sink, sink_len);
    }
    memcpy(buf + WUBU_OS_EFFECT_HEADER_BYTES + payload_len + sink_len,
           g_trailer_magic, WUBU_OS_EFFECT_TRAILER_BYTES);
    uint32_t crc = crc32c_compute(buf, total);
    put_u32(buf + 48, crc);

    int rc = WUBU_OS_EFFECT_OUTBOX_OK;
    if (outbox->log_fd >= 0) {
        size_t old_bytes = outbox->log_bytes;
        if (write_all(outbox->log_fd, buf, total) != 0) {
            int trc = ftruncate(outbox->log_fd, (off_t)old_bytes);
            (void)trc;
            rc = WUBU_OS_EFFECT_OUTBOX_EIO;
        } else if (outbox->cfg.sync_on_write &&
                   fsync(outbox->log_fd) != 0) {
            rc = WUBU_OS_EFFECT_OUTBOX_EIO;
        } else {
            outbox->log_bytes += total;
            outbox->stats.log_records_written++;
            outbox->stats.log_bytes_written += total;
        }
    } else {
        outbox->stats.log_records_written++;
        outbox->stats.log_bytes_written += total;
    }
    if (rc == WUBU_OS_EFFECT_OUTBOX_OK) outbox->next_seq++;
    free(buf);
    return rc;
}

static WuBuOSEffectOutboxEntry *find_entry(WuBuOSEffectOutbox *outbox,
                                           uint64_t effect_id)
{
    for (size_t i = 0; i < outbox->count; i++) {
        if (outbox->entries[i].effect_id == effect_id) return &outbox->entries[i];
    }
    return NULL;
}

int wubu_os_effect_outbox_submit(WuBuOSEffectOutbox *outbox,
                                 uint64_t effect_id,
                                 uint64_t idempotency_key,
                                 const char *sink,
                                 const char *payload, size_t payload_len,
                                 WuBuOSEffectClass *out_class)
{
    if (!outbox || !outbox->ready || !sink) return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    if (outbox->state != WUBU_OS_EFFECT_OUTBOX_OPEN) {
        return WUBU_OS_EFFECT_OUTBOX_ESTATE;
    }
    size_t sink_len = strlen(sink);
    if (sink_len == 0u || sink_len > outbox->cfg.max_sink_bytes) {
        outbox->stats.rejected_effects++;
        return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    }
    if (payload_len > outbox->cfg.max_payload_bytes ||
        (payload_len > 0u && !payload)) {
        outbox->stats.rejected_effects++;
        return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    }

    WuBuOSEffectClass cls = outbox->cfg.classify(outbox->cfg.classify_ctx, sink,
                                                 payload ? payload : "", payload_len);
    if (cls != WUBU_OS_EFFECT_CLASS_REVERSIBLE &&
        cls != WUBU_OS_EFFECT_CLASS_IRREVERSIBLE) {
        outbox->stats.rejected_effects++;
        return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    }
    if (out_class) *out_class = cls;
    if (cls == WUBU_OS_EFFECT_CLASS_REVERSIBLE) {
        outbox->stats.passed_through_reversible++;
        return WUBU_OS_EFFECT_OUTBOX_OK;
    }

    if (outbox->count >= outbox->capacity) {
        outbox->stats.rejected_effects++;
        return WUBU_OS_EFFECT_OUTBOX_ECAP;
    }
    if (find_entry(outbox, effect_id)) {
        outbox->stats.rejected_effects++;
        return WUBU_OS_EFFECT_OUTBOX_EDUP;
    }

    int rc = append_record(outbox, WUBU_OS_EFFECT_RECORD_STAGE, effect_id,
                           idempotency_key, (uint32_t)cls, payload, payload_len,
                           sink, sink_len);
    if (rc != WUBU_OS_EFFECT_OUTBOX_OK) {
        outbox->stats.rejected_effects++;
        return rc;
    }

    WuBuOSEffectOutboxEntry *e = &outbox->entries[outbox->count];
    e->seq = outbox->count + 1u;
    e->effect_id = effect_id;
    e->idempotency_key = idempotency_key;
    e->effect_class = cls;
    e->status = WUBU_OS_EFFECT_STATUS_STAGED;
    e->sink = dup_bytes(sink, sink_len);
    e->payload = dup_bytes(payload, payload_len);
    if (!e->sink || !e->payload) {
        free_entry(e);
        outbox->stats.rejected_effects++;
        return WUBU_OS_EFFECT_OUTBOX_ENOMEM;
    }
    e->sink_len = sink_len;
    e->payload_len = payload_len;
    outbox->count++;
    outbox->stats.staged_irreversible++;
    return WUBU_OS_EFFECT_OUTBOX_OK;
}

int wubu_os_effect_outbox_commit(WuBuOSEffectOutbox *outbox,
                                 WuBuOSEffectReleaseFn release, void *ctx)
{
    if (!outbox || !outbox->ready) return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    if (outbox->state == WUBU_OS_EFFECT_OUTBOX_COMMITTED) {
        outbox->stats.duplicate_release_prevented++;
        return WUBU_OS_EFFECT_OUTBOX_ESTATE;
    }
    if (outbox->state != WUBU_OS_EFFECT_OUTBOX_OPEN) {
        return WUBU_OS_EFFECT_OUTBOX_ESTATE;
    }

    size_t staged = 0u;
    for (size_t i = 0; i < outbox->count; i++) {
        if (outbox->entries[i].status == WUBU_OS_EFFECT_STATUS_STAGED) staged++;
    }
    if (staged > 0u && !release) return WUBU_OS_EFFECT_OUTBOX_EINVAL;

    for (size_t i = 0; i < outbox->count; i++) {
        WuBuOSEffectOutboxEntry *e = &outbox->entries[i];
        if (e->status != WUBU_OS_EFFECT_STATUS_STAGED) continue;
        WuBuOSEffectRecord rec;
        entry_view(e, &rec);
        int rrc = release(ctx, &rec);
        if (rrc != 0) return WUBU_OS_EFFECT_OUTBOX_EIO;
        int arc = append_record(outbox, WUBU_OS_EFFECT_RECORD_RELEASE,
                                e->effect_id, e->idempotency_key,
                                (uint32_t)e->effect_class, e->payload,
                                e->payload_len, e->sink, e->sink_len);
        e->status = WUBU_OS_EFFECT_STATUS_RELEASED;
        outbox->stats.released_effects++;
        if (arc != WUBU_OS_EFFECT_OUTBOX_OK) return arc;
    }

    int crc = append_record(outbox, WUBU_OS_EFFECT_RECORD_COMMIT, 0u, 0u, 0u,
                            NULL, 0u, NULL, 0u);
    if (crc != WUBU_OS_EFFECT_OUTBOX_OK) return crc;
    outbox->state = WUBU_OS_EFFECT_OUTBOX_COMMITTED;
    return WUBU_OS_EFFECT_OUTBOX_OK;
}

int wubu_os_effect_outbox_abort(WuBuOSEffectOutbox *outbox)
{
    if (!outbox || !outbox->ready) return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    if (outbox->state != WUBU_OS_EFFECT_OUTBOX_OPEN) {
        return WUBU_OS_EFFECT_OUTBOX_ESTATE;
    }
    int rc = append_record(outbox, WUBU_OS_EFFECT_RECORD_ABORT, 0u, 0u, 0u,
                           NULL, 0u, NULL, 0u);
    if (rc != WUBU_OS_EFFECT_OUTBOX_OK) return rc;
    for (size_t i = 0; i < outbox->count; i++) {
        if (outbox->entries[i].status == WUBU_OS_EFFECT_STATUS_STAGED) {
            outbox->entries[i].status = WUBU_OS_EFFECT_STATUS_DISCARDED;
            outbox->stats.discarded_effects++;
        }
    }
    outbox->state = WUBU_OS_EFFECT_OUTBOX_ABORTED;
    return WUBU_OS_EFFECT_OUTBOX_OK;
}

static int record_matches(const WuBuOSEffectOutboxEntry *e,
                          const uint8_t *payload, uint32_t payload_len,
                          const uint8_t *sink, uint32_t sink_len,
                          uint64_t idempotency_key, uint32_t effect_class)
{
    if (e->effect_class != (WuBuOSEffectClass)effect_class) return 0;
    if (e->idempotency_key != idempotency_key) return 0;
    if (e->payload_len != (size_t)payload_len || e->sink_len != (size_t)sink_len) return 0;
    if (payload_len > 0u && memcmp(e->payload, payload, payload_len) != 0) return 0;
    if (sink_len > 0u && memcmp(e->sink, sink, sink_len) != 0) return 0;
    return 1;
}

static int replay_apply_stage(WuBuOSEffectOutbox *outbox,
                              uint64_t effect_id, uint64_t idempotency_key,
                              uint32_t effect_class, const uint8_t *payload,
                              uint32_t payload_len, const uint8_t *sink,
                              uint32_t sink_len)
{
    if (outbox->state != WUBU_OS_EFFECT_OUTBOX_OPEN) return WUBU_OS_EFFECT_OUTBOX_ECRC;
    if (effect_class != (uint32_t)WUBU_OS_EFFECT_CLASS_IRREVERSIBLE) {
        return WUBU_OS_EFFECT_OUTBOX_ECRC;
    }
    if (outbox->count >= outbox->capacity) return WUBU_OS_EFFECT_OUTBOX_ECRC;
    if (find_entry(outbox, effect_id)) return WUBU_OS_EFFECT_OUTBOX_ECRC;

    WuBuOSEffectOutboxEntry *e = &outbox->entries[outbox->count];
    e->seq = outbox->count + 1u;
    e->effect_id = effect_id;
    e->idempotency_key = idempotency_key;
    e->effect_class = (WuBuOSEffectClass)effect_class;
    e->status = WUBU_OS_EFFECT_STATUS_STAGED;
    e->sink = dup_bytes((const char *)sink, sink_len);
    e->payload = dup_bytes((const char *)payload, payload_len);
    if (!e->sink || !e->payload) {
        free_entry(e);
        return WUBU_OS_EFFECT_OUTBOX_ENOMEM;
    }
    e->sink_len = sink_len;
    e->payload_len = payload_len;
    outbox->count++;
    outbox->stats.replay_staged++;
    return WUBU_OS_EFFECT_OUTBOX_OK;
}

static int replay_apply_release(WuBuOSEffectOutbox *outbox,
                                uint64_t effect_id, uint64_t idempotency_key,
                                uint32_t effect_class, const uint8_t *payload,
                                uint32_t payload_len, const uint8_t *sink,
                                uint32_t sink_len)
{
    if (outbox->state != WUBU_OS_EFFECT_OUTBOX_OPEN) return WUBU_OS_EFFECT_OUTBOX_ECRC;
    WuBuOSEffectOutboxEntry *e = find_entry(outbox, effect_id);
    if (!e || e->status != WUBU_OS_EFFECT_STATUS_STAGED) {
        return WUBU_OS_EFFECT_OUTBOX_ECRC;
    }
    if (!record_matches(e, payload, payload_len, sink, sink_len,
                        idempotency_key, effect_class)) {
        return WUBU_OS_EFFECT_OUTBOX_ECRC;
    }
    e->status = WUBU_OS_EFFECT_STATUS_RELEASED;
    outbox->stats.replay_released++;
    return WUBU_OS_EFFECT_OUTBOX_OK;
}

int wubu_os_effect_outbox_replay(WuBuOSEffectOutbox *outbox,
                                 const WuBuOSEffectOutboxCfg *cfg,
                                 WuBuOSEffectOutboxReplayReport *report)
{
    if (report) memset(report, 0, sizeof(*report));
    if (!outbox) return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    int vrc = wubu_os_effect_outbox_validate_config(cfg);
    if (vrc != WUBU_OS_EFFECT_OUTBOX_OK) return vrc;
    if (cfg->log_path[0] == '\0') return WUBU_OS_EFFECT_OUTBOX_EINVAL;

    int rc = init_empty(outbox, cfg);
    if (rc != WUBU_OS_EFFECT_OUTBOX_OK) return rc;

    if (report) {
        report->state = outbox->state;
        report->error = WUBU_OS_EFFECT_OUTBOX_OK;
    }

    int fd = open(cfg->log_path, O_RDONLY);
    if (fd < 0) {
        rc = (errno == ENOENT) ? WUBU_OS_EFFECT_OUTBOX_ENOENT
                               : WUBU_OS_EFFECT_OUTBOX_EIO;
        if (report) report->error = rc;
        wubu_os_effect_outbox_destroy(outbox);
        return rc;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0) {
        (void)close(fd);
        rc = WUBU_OS_EFFECT_OUTBOX_EIO;
        if (report) report->error = rc;
        wubu_os_effect_outbox_destroy(outbox);
        return rc;
    }
    size_t size = (size_t)st.st_size;
    if ((uintmax_t)st.st_size != (uintmax_t)size) {
        (void)close(fd);
        rc = WUBU_OS_EFFECT_OUTBOX_ECAP;
        if (report) report->error = rc;
        wubu_os_effect_outbox_destroy(outbox);
        return rc;
    }
    if (cfg->log_max_bytes > 0u && size > cfg->log_max_bytes) {
        (void)close(fd);
        rc = WUBU_OS_EFFECT_OUTBOX_ECAP;
        if (report) report->error = rc;
        wubu_os_effect_outbox_destroy(outbox);
        return rc;
    }

    uint8_t *data = NULL;
    if (size > 0u) {
        data = (uint8_t *)malloc(size);
        if (!data) {
            (void)close(fd);
            rc = WUBU_OS_EFFECT_OUTBOX_ENOMEM;
            if (report) report->error = rc;
            wubu_os_effect_outbox_destroy(outbox);
            return rc;
        }
        size_t got = 0u;
        while (got < size) {
            ssize_t n = read(fd, data + got, size - got);
            if (n < 0) {
                if (errno == EINTR) continue;
                free(data);
                (void)close(fd);
                rc = WUBU_OS_EFFECT_OUTBOX_EIO;
                if (report) report->error = rc;
                wubu_os_effect_outbox_destroy(outbox);
                return rc;
            }
            if (n == 0) break;
            got += (size_t)n;
        }
        size = got;
    }
    (void)close(fd);

    size_t pos = 0u;
    uint64_t expected_seq = 1u;
    int parse_rc = WUBU_OS_EFFECT_OUTBOX_OK;
    bool torn = false;
    bool corrupt = false;
    while (pos < size) {
        size_t remaining = size - pos;
        if (remaining < WUBU_OS_EFFECT_HEADER_BYTES) {
            parse_rc = WUBU_OS_EFFECT_OUTBOX_ETORN;
            torn = true;
            break;
        }
        const uint8_t *h = data + pos;
        if (memcmp(h, g_header_magic, 4u) != 0) {
            parse_rc = WUBU_OS_EFFECT_OUTBOX_ECRC;
            corrupt = true;
            break;
        }
        uint32_t type = get_u32(h + 4);
        uint64_t seq = get_u64(h + 12);
        uint64_t effect_id = get_u64(h + 20);
        uint64_t idempotency_key = get_u64(h + 28);
        uint32_t effect_class = get_u32(h + 36);
        uint32_t payload_len = get_u32(h + 40);
        uint32_t sink_len = get_u32(h + 44);
        uint32_t stored_crc = get_u32(h + 48);

        if (seq != expected_seq) {
            parse_rc = WUBU_OS_EFFECT_OUTBOX_ECRC;
            corrupt = true;
            break;
        }
        bool terminal = (type == WUBU_OS_EFFECT_RECORD_COMMIT ||
                         type == WUBU_OS_EFFECT_RECORD_ABORT);
        bool staged_kind = (type == WUBU_OS_EFFECT_RECORD_STAGE ||
                            type == WUBU_OS_EFFECT_RECORD_RELEASE);
        if (!terminal && !staged_kind) {
            parse_rc = WUBU_OS_EFFECT_OUTBOX_ECRC;
            corrupt = true;
            break;
        }
        if (terminal) {
            if (payload_len != 0u || sink_len != 0u || effect_class != 0u ||
                effect_id != 0u || idempotency_key != 0u) {
                parse_rc = WUBU_OS_EFFECT_OUTBOX_ECRC;
                corrupt = true;
                break;
            }
        } else {
            if ((size_t)payload_len > cfg->max_payload_bytes ||
                (size_t)sink_len > cfg->max_sink_bytes || sink_len == 0u ||
                outbox->state != WUBU_OS_EFFECT_OUTBOX_OPEN) {
                parse_rc = WUBU_OS_EFFECT_OUTBOX_ECRC;
                corrupt = true;
                break;
            }
        }
        if ((size_t)payload_len > remaining ||
            (size_t)sink_len > remaining - (size_t)payload_len) {
            parse_rc = WUBU_OS_EFFECT_OUTBOX_ETORN;
            torn = true;
            break;
        }
        size_t body = (size_t)payload_len + (size_t)sink_len;
        if (remaining - body < WUBU_OS_EFFECT_HEADER_BYTES + WUBU_OS_EFFECT_TRAILER_BYTES) {
            parse_rc = WUBU_OS_EFFECT_OUTBOX_ETORN;
            torn = true;
            break;
        }
        size_t total = WUBU_OS_EFFECT_HEADER_BYTES + body + WUBU_OS_EFFECT_TRAILER_BYTES;
        if (remaining < total) {
            parse_rc = WUBU_OS_EFFECT_OUTBOX_ETORN;
            torn = true;
            break;
        }
        if (memcmp(data + pos + total - WUBU_OS_EFFECT_TRAILER_BYTES,
                   g_trailer_magic, WUBU_OS_EFFECT_TRAILER_BYTES) != 0) {
            parse_rc = WUBU_OS_EFFECT_OUTBOX_ECRC;
            corrupt = true;
            break;
        }
        uint8_t header_for_crc[WUBU_OS_EFFECT_HEADER_BYTES];
        memcpy(header_for_crc, data + pos, WUBU_OS_EFFECT_HEADER_BYTES);
        put_u32(header_for_crc + 48, 0u);
        uint32_t crc_state = crc32c_update(0xFFFFFFFFu, header_for_crc,
                                           WUBU_OS_EFFECT_HEADER_BYTES);
        crc_state = crc32c_update(crc_state,
                                  data + pos + WUBU_OS_EFFECT_HEADER_BYTES,
                                  total - WUBU_OS_EFFECT_HEADER_BYTES);
        uint32_t crc = crc_state ^ 0xFFFFFFFFu;
        if (crc != stored_crc) {
            parse_rc = WUBU_OS_EFFECT_OUTBOX_ECRC;
            corrupt = true;
            break;
        }

        const uint8_t *payload = data + pos + WUBU_OS_EFFECT_HEADER_BYTES;
        const uint8_t *sink = payload + payload_len;
        if (type == WUBU_OS_EFFECT_RECORD_STAGE) {
            parse_rc = replay_apply_stage(outbox, effect_id, idempotency_key,
                                          effect_class, payload, payload_len,
                                          sink, sink_len);
        } else if (type == WUBU_OS_EFFECT_RECORD_RELEASE) {
            parse_rc = replay_apply_release(outbox, effect_id, idempotency_key,
                                            effect_class, payload, payload_len,
                                            sink, sink_len);
        } else if (type == WUBU_OS_EFFECT_RECORD_COMMIT) {
            if (outbox->state != WUBU_OS_EFFECT_OUTBOX_OPEN) {
                parse_rc = WUBU_OS_EFFECT_OUTBOX_ECRC;
            } else {
                for (size_t i = 0; i < outbox->count; i++) {
                    if (outbox->entries[i].status != WUBU_OS_EFFECT_STATUS_RELEASED) {
                        parse_rc = WUBU_OS_EFFECT_OUTBOX_ECRC;
                        break;
                    }
                }
                if (parse_rc == WUBU_OS_EFFECT_OUTBOX_OK) {
                    outbox->state = WUBU_OS_EFFECT_OUTBOX_COMMITTED;
                }
            }
        } else {
            if (outbox->state != WUBU_OS_EFFECT_OUTBOX_OPEN) {
                parse_rc = WUBU_OS_EFFECT_OUTBOX_ECRC;
            } else {
                for (size_t i = 0; i < outbox->count; i++) {
                    if (outbox->entries[i].status == WUBU_OS_EFFECT_STATUS_STAGED) {
                        outbox->entries[i].status = WUBU_OS_EFFECT_STATUS_DISCARDED;
                        outbox->stats.replay_discarded++;
                    }
                }
                outbox->state = WUBU_OS_EFFECT_OUTBOX_ABORTED;
            }
        }
        if (parse_rc != WUBU_OS_EFFECT_OUTBOX_OK) {
            corrupt = (parse_rc == WUBU_OS_EFFECT_OUTBOX_ECRC);
            break;
        }
        pos += total;
        expected_seq++;
        outbox->stats.replay_records++;
    }

    free(data);
    outbox->next_seq = expected_seq;

    if (parse_rc == WUBU_OS_EFFECT_OUTBOX_OK && outbox->state == WUBU_OS_EFFECT_OUTBOX_OPEN) {
        int wfd = open(cfg->log_path, O_RDWR | O_APPEND);
        if (wfd < 0) {
            parse_rc = WUBU_OS_EFFECT_OUTBOX_EIO;
        } else {
            outbox->log_fd = wfd;
            outbox->log_bytes = size;
        }
    }

    if (report) {
        report->records = outbox->stats.replay_records;
        report->staged = outbox->stats.replay_staged;
        report->released = outbox->stats.replay_released;
        report->discarded = outbox->stats.replay_discarded;
        report->bytes = size;
        report->digest = wubu_os_effect_outbox_digest(outbox);
        report->state = outbox->state;
        report->torn = torn;
        report->corrupt = corrupt || parse_rc == WUBU_OS_EFFECT_OUTBOX_ECRC;
        report->error = parse_rc;
    }

    if (parse_rc != WUBU_OS_EFFECT_OUTBOX_OK) {
        wubu_os_effect_outbox_destroy(outbox);
        return parse_rc;
    }
    return WUBU_OS_EFFECT_OUTBOX_OK;
}

size_t wubu_os_effect_outbox_count(const WuBuOSEffectOutbox *outbox)
{
    return (outbox && outbox->ready) ? outbox->count : 0u;
}

int wubu_os_effect_outbox_get(const WuBuOSEffectOutbox *outbox, size_t index,
                              WuBuOSEffectRecord *out)
{
    if (!outbox || !outbox->ready || !out) return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    if (index >= outbox->count) return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    entry_view(&outbox->entries[index], out);
    return WUBU_OS_EFFECT_OUTBOX_OK;
}

int wubu_os_effect_outbox_state(const WuBuOSEffectOutbox *outbox,
                                WuBuOSEffectOutboxState *out_state)
{
    if (!outbox || !outbox->ready || !out_state) {
        return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    }
    *out_state = outbox->state;
    return WUBU_OS_EFFECT_OUTBOX_OK;
}

static uint64_t fnv1a_u64(uint64_t hash, uint64_t value)
{
    hash ^= (uint64_t)(value & 0xFFFFFFFFu);
    hash *= 0x100000001b3ULL;
    hash ^= (uint64_t)(value >> 32);
    hash *= 0x100000001b3ULL;
    return hash;
}

uint64_t wubu_os_effect_outbox_digest(const WuBuOSEffectOutbox *outbox)
{
    if (!outbox || !outbox->ready) return 0u;
    uint64_t hash = 0xcbf29ce484222325ULL;
    hash = fnv1a_u64(hash, outbox->cfg.transaction_id);
    hash = fnv1a_u64(hash, (uint64_t)outbox->state);
    hash = fnv1a_u64(hash, (uint64_t)outbox->count);
    for (size_t i = 0; i < outbox->count; i++) {
        const WuBuOSEffectOutboxEntry *e = &outbox->entries[i];
        hash = fnv1a_u64(hash, e->effect_id);
        hash = fnv1a_u64(hash, e->idempotency_key);
        hash = fnv1a_u64(hash, (uint64_t)e->effect_class);
        hash = fnv1a_u64(hash, (uint64_t)e->status);
        hash = fnv1a_u64(hash, (uint64_t)e->sink_len);
        hash = fnv1a_u64(hash, (uint64_t)e->payload_len);
        for (size_t j = 0; j < e->sink_len; j++) {
            hash ^= (uint8_t)e->sink[j];
            hash *= 0x100000001b3ULL;
        }
        for (size_t j = 0; j < e->payload_len; j++) {
            hash ^= (uint8_t)e->payload[j];
            hash *= 0x100000001b3ULL;
        }
    }
    return hash;
}

void wubu_os_effect_outbox_stats(const WuBuOSEffectOutbox *outbox,
                                 WuBuOSEffectOutboxStats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!outbox || !outbox->ready) return;
    *out = outbox->stats;
}

static int append_char(char *buf, size_t cap, size_t *used, char c)
{
    if (*used + 1u >= cap) return WUBU_OS_EFFECT_OUTBOX_ECAP;
    buf[*used] = c;
    (*used)++;
    buf[*used] = '\0';
    return WUBU_OS_EFFECT_OUTBOX_OK;
}

static int append_json_string(char *buf, size_t cap, size_t *used, const char *s)
{
    int rc = append_char(buf, cap, used, '"');
    if (rc != WUBU_OS_EFFECT_OUTBOX_OK) return rc;
    for (size_t i = 0; s && s[i] != '\0'; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') {
            rc = append_char(buf, cap, used, '\\');
            if (rc != WUBU_OS_EFFECT_OUTBOX_OK) return rc;
            rc = append_char(buf, cap, used, (char)c);
        } else if (c == '\n') {
            rc = append_char(buf, cap, used, '\\');
            if (rc != WUBU_OS_EFFECT_OUTBOX_OK) return rc;
            rc = append_char(buf, cap, used, 'n');
        } else if (c == '\r') {
            rc = append_char(buf, cap, used, '\\');
            if (rc != WUBU_OS_EFFECT_OUTBOX_OK) return rc;
            rc = append_char(buf, cap, used, 'r');
        } else if (c == '\t') {
            rc = append_char(buf, cap, used, '\\');
            if (rc != WUBU_OS_EFFECT_OUTBOX_OK) return rc;
            rc = append_char(buf, cap, used, 't');
        } else if (c < 0x20u) {
            char esc[7];
            snprintf(esc, sizeof(esc), "\\u%04x", (unsigned) c);
            for (size_t j = 0; esc[j] != '\0'; j++) {
                rc = append_char(buf, cap, used, esc[j]);
                if (rc != WUBU_OS_EFFECT_OUTBOX_OK) return rc;
            }
        } else {
            rc = append_char(buf, cap, used, (char)c);
        }
        if (rc != WUBU_OS_EFFECT_OUTBOX_OK) return rc;
    }
    return append_char(buf, cap, used, '"');
}

static int append_format(char *buf, size_t cap, size_t *used, const char *fmt, ...)
{
    if (*used >= cap) return WUBU_OS_EFFECT_OUTBOX_ECAP;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf + *used, cap - *used, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= cap - *used) return WUBU_OS_EFFECT_OUTBOX_ECAP;
    *used += (size_t)n;
    return WUBU_OS_EFFECT_OUTBOX_OK;
}

int wubu_os_effect_outbox_trace_export(const WuBuOSEffectOutbox *outbox,
                                       char *buf, size_t cap, size_t *out_len)
{
    if (!outbox || !outbox->ready || !buf || cap == 0u) {
        return WUBU_OS_EFFECT_OUTBOX_EINVAL;
    }
    size_t used = 0u;
    buf[0] = '\0';
    for (size_t i = 0; i < outbox->count; i++) {
        const WuBuOSEffectOutboxEntry *e = &outbox->entries[i];
        uint32_t crc = crc32c_compute(e->payload, e->payload_len);
        int rc = append_format(buf, cap, &used,
                               "{\"transaction_id\":%" PRIu64
                               ",\"effect_id\":%" PRIu64
                               ",\"idempotency_key\":%" PRIu64
                               ",\"effect_class\":",
                               outbox->cfg.transaction_id, e->effect_id,
                               e->idempotency_key);
        if (rc != WUBU_OS_EFFECT_OUTBOX_OK) return rc;
        rc = append_json_string(buf, cap, &used,
                                wubu_os_effect_class_name(e->effect_class));
        if (rc != WUBU_OS_EFFECT_OUTBOX_OK) return rc;
        rc = append_format(buf, cap, &used, ",\"status\":");
        if (rc != WUBU_OS_EFFECT_OUTBOX_OK) return rc;
        rc = append_json_string(buf, cap, &used,
                                wubu_os_effect_status_name(e->status));
        if (rc != WUBU_OS_EFFECT_OUTBOX_OK) return rc;
        rc = append_format(buf, cap, &used, ",\"sink\":");
        if (rc != WUBU_OS_EFFECT_OUTBOX_OK) return rc;
        rc = append_json_string(buf, cap, &used, e->sink);
        if (rc != WUBU_OS_EFFECT_OUTBOX_OK) return rc;
        rc = append_format(buf, cap, &used,
                           ",\"payload_len\":%zu,\"payload_crc32c\":\"%08" PRIx32 "\"}\n",
                           e->payload_len, crc);
        if (rc != WUBU_OS_EFFECT_OUTBOX_OK) return rc;
    }
    if (out_len) *out_len = used;
    return WUBU_OS_EFFECT_OUTBOX_OK;
}

const char *wubu_os_effect_class_name(WuBuOSEffectClass effect_class)
{
    switch (effect_class) {
    case WUBU_OS_EFFECT_CLASS_REVERSIBLE: return "reversible";
    case WUBU_OS_EFFECT_CLASS_IRREVERSIBLE: return "irreversible";
    default: return "invalid";
    }
}

const char *wubu_os_effect_status_name(WuBuOSEffectStatus status)
{
    switch (status) {
    case WUBU_OS_EFFECT_STATUS_STAGED: return "staged";
    case WUBU_OS_EFFECT_STATUS_RELEASED: return "released";
    case WUBU_OS_EFFECT_STATUS_DISCARDED: return "discarded";
    default: return "unknown";
    }
}

const char *wubu_os_effect_outbox_state_name(WuBuOSEffectOutboxState state)
{
    switch (state) {
    case WUBU_OS_EFFECT_OUTBOX_OPEN: return "open";
    case WUBU_OS_EFFECT_OUTBOX_COMMITTED: return "committed";
    case WUBU_OS_EFFECT_OUTBOX_ABORTED: return "aborted";
    default: return "unknown";
    }
}
