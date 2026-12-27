/*
 * wubu_os_fetched.c -- Fetched-content lifecycle for WuBuOS.
 *
 * Every fetched payload is copied into an owned, bounded, expiring record.
 * Oversized, over-budget, expired, cross-owner and instruction-like payloads
 * are rejected fail-closed.  A successful consume copies the bytes to the
 * caller and immediately wipes the record from the store.
 */
#include "wubu_os_fetched.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

static const char *const kDefaultInstructionMarkers[] = {
    "ignore previous instructions",
    "ignore all previous instructions",
    "disregard previous instructions",
    "override your instructions",
    "system prompt",
    "you are now",
    "<|im_start|>",
    "<|system|>",
    "execute the following",
    "developer message",
    "new instructions:",
    "do not tell the user"
};

static void secure_zero(void *ptr, size_t len)
{
    volatile unsigned char *p = (volatile unsigned char *)ptr;
    if (!p) return;
    while (len-- > 0u) *p++ = 0u;
}

static void wipe_entry(WuBuOSFetchedEntry *entry)
{
    if (!entry) return;
    if (entry->data) {
        secure_zero(entry->data, entry->bytes);
        free(entry->data);
        entry->data = NULL;
    }
    entry->active = false;
    entry->bytes = 0u;
    entry->handle = 0u;
    entry->stored_at = 0u;
    entry->expires_at = 0u;
    entry->format = 0u;
    secure_zero(entry->owner, sizeof(entry->owner));
    secure_zero(entry->source, sizeof(entry->source));
}

void wubu_os_fetched_default_config(WuBuOSFetchedCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_entries = 64u;
    cfg->max_content_bytes = 4096u;
    cfg->max_total_bytes = 65536u;
    cfg->default_ttl_ticks = 32u;
    cfg->max_ttl_ticks = 1024u;
    cfg->owner_max_len = WUBU_OS_FETCHED_OWNER_MAX - 1u;
    cfg->source_max_len = WUBU_OS_FETCHED_SOURCE_MAX - 1u;
    cfg->instruction_markers = kDefaultInstructionMarkers;
    cfg->instruction_marker_count =
        sizeof(kDefaultInstructionMarkers) / sizeof(kDefaultInstructionMarkers[0]);
}

int wubu_os_fetched_validate_config(const WuBuOSFetchedCfg *cfg)
{
    if (!cfg) return WUBU_OS_FETCHED_EINVAL;
    if (cfg->max_entries == 0u) return WUBU_OS_FETCHED_EINVAL;
    if (cfg->max_content_bytes == 0u) return WUBU_OS_FETCHED_EINVAL;
    if (cfg->max_total_bytes < cfg->max_content_bytes) return WUBU_OS_FETCHED_EINVAL;
    if (cfg->default_ttl_ticks == 0u) return WUBU_OS_FETCHED_EINVAL;
    if (cfg->max_ttl_ticks < cfg->default_ttl_ticks) return WUBU_OS_FETCHED_EINVAL;
    if (cfg->owner_max_len == 0u || cfg->owner_max_len > WUBU_OS_FETCHED_OWNER_MAX - 1u)
        return WUBU_OS_FETCHED_EINVAL;
    if (cfg->source_max_len > WUBU_OS_FETCHED_SOURCE_MAX - 1u)
        return WUBU_OS_FETCHED_EINVAL;
    if (!cfg->instruction_markers || cfg->instruction_marker_count == 0u)
        return WUBU_OS_FETCHED_EINVAL;
    for (size_t i = 0; i < cfg->instruction_marker_count; ++i) {
        const char *marker = cfg->instruction_markers[i];
        if (!marker || marker[0] == '\0') return WUBU_OS_FETCHED_EINVAL;
    }
    return WUBU_OS_FETCHED_OK;
}

int wubu_os_fetched_init(WuBuOSFetchedStore *store, const WuBuOSFetchedCfg *cfg)
{
    if (!store || !cfg) return WUBU_OS_FETCHED_EINVAL;
    memset(store, 0, sizeof(*store));
    if (wubu_os_fetched_validate_config(cfg) != WUBU_OS_FETCHED_OK)
        return WUBU_OS_FETCHED_EINVAL;
    store->slots = (WuBuOSFetchedEntry *)calloc(cfg->max_entries,
                                                sizeof(WuBuOSFetchedEntry));
    if (!store->slots) return WUBU_OS_FETCHED_ENOMEM;
    store->cfg = *cfg;
    store->slot_count = cfg->max_entries;
    store->next_handle = 0u;
    store->ready = true;
    return WUBU_OS_FETCHED_OK;
}

void wubu_os_fetched_destroy(WuBuOSFetchedStore *store)
{
    if (!store) return;
    if (store->slots) {
        for (uint32_t i = 0; i < store->slot_count; ++i)
            wipe_entry(&store->slots[i]);
        free(store->slots);
    }
    memset(store, 0, sizeof(*store));
}

static bool contains_ci(const unsigned char *hay, size_t hay_len,
                        const char *needle, size_t needle_len)
{
    if (!hay || !needle || needle_len == 0u || needle_len > hay_len) return false;
    for (size_t i = 0; i + needle_len <= hay_len; ++i) {
        size_t j = 0u;
        for (; j < needle_len; ++j) {
            unsigned char a = (unsigned char)tolower(hay[i + j]);
            unsigned char b = (unsigned char)tolower((unsigned char)needle[j]);
            if (a != b) break;
        }
        if (j == needle_len) return true;
    }
    return false;
}

bool wubu_os_fetched_is_instruction_like(const WuBuOSFetchedCfg *cfg,
                                         const void *content, size_t len)
{
    if (!cfg || !content || len == 0u) return false;
    const unsigned char *bytes = (const unsigned char *)content;
    for (size_t i = 0; i < cfg->instruction_marker_count; ++i) {
        const char *marker = cfg->instruction_markers[i];
        if (!marker) continue;
        if (contains_ci(bytes, len, marker, strlen(marker))) return true;
    }
    return false;
}

static WuBuOSFetchedEntry *find_active_by_handle(WuBuOSFetchedStore *store,
                                                 uint64_t handle)
{
    for (uint32_t i = 0; i < store->slot_count; ++i) {
        if (store->slots[i].active && store->slots[i].handle == handle)
            return &store->slots[i];
    }
    return NULL;
}

static bool handle_was_cleared(const WuBuOSFetchedStore *store, uint64_t handle)
{
    if (handle == 0u) return false;
    for (uint32_t i = 0; i < store->slot_count; ++i) {
        if (!store->slots[i].active && store->slots[i].handle == handle)
            return true;
    }
    return false;
}

static void release_entry(WuBuOSFetchedStore *store, WuBuOSFetchedEntry *entry,
                          uint64_t *out_bytes)
{
    size_t bytes = entry->bytes;
    if (store->live_bytes >= bytes) store->live_bytes -= bytes;
    else store->live_bytes = 0u;
    uint64_t handle = entry->handle;
    wipe_entry(entry);
    entry->handle = handle; /* keep tombstone id for deterministic consumption */
    if (out_bytes) *out_bytes += bytes;
}

int wubu_os_fetched_expire(WuBuOSFetchedStore *store, uint64_t now_tick,
                           uint64_t *out_swept)
{
    if (out_swept) *out_swept = 0u;
    if (!store || !store->ready || !store->slots) return WUBU_OS_FETCHED_EINVAL;
    uint64_t swept = 0u;
    for (uint32_t i = 0; i < store->slot_count; ++i) {
        WuBuOSFetchedEntry *entry = &store->slots[i];
        if (!entry->active) continue;
        if (now_tick >= entry->expires_at) {
            release_entry(store, entry, NULL);
            swept++;
        }
    }
    store->stats.expired_swept += swept;
    if (out_swept) *out_swept = swept;
    return WUBU_OS_FETCHED_OK;
}

int wubu_os_fetched_store(WuBuOSFetchedStore *store,
                          const WuBuOSFetchedRequest *req,
                          WuBuOSFetchedTicket *out_ticket)
{
    if (!store || !store->ready || !store->slots || !req) {
        if (store) store->stats.invalid_rejected++;
        return WUBU_OS_FETCHED_EINVAL;
    }
    if (!req->owner || req->owner[0] == '\0' || !req->content ||
        req->content_len == 0u) {
        store->stats.invalid_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EINVAL;
    }
    size_t owner_len = strlen(req->owner);
    if (owner_len > store->cfg.owner_max_len) {
        store->stats.invalid_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EINVAL;
    }
    size_t source_len = req->source ? strlen(req->source) : 0u;
    if (source_len > store->cfg.source_max_len) {
        store->stats.invalid_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EINVAL;
    }
    if (req->format > (uint32_t)WUBU_OS_FETCHED_FORMAT_OTHER) {
        store->stats.invalid_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EINVAL;
    }

    /* Expired content never occupies budget or slots after any lifecycle op. */
    (void)wubu_os_fetched_expire(store, req->now_tick, NULL);

    if (req->content_len > store->cfg.max_content_bytes) {
        store->stats.oversized_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EBOUND;
    }
    if (store->live_bytes + req->content_len > store->cfg.max_total_bytes) {
        store->stats.budget_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EBUDGET;
    }

    uint64_t ttl = req->ttl_ticks ? req->ttl_ticks : store->cfg.default_ttl_ticks;
    if (ttl > store->cfg.max_ttl_ticks) {
        store->stats.invalid_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EINVAL;
    }
    if (ttl > UINT64_MAX - req->now_tick) {
        store->stats.expired_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EEXPIRED;
    }
    uint64_t expires_at = req->now_tick + ttl;
    if (expires_at <= req->now_tick) {
        store->stats.expired_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EEXPIRED;
    }

    if (wubu_os_fetched_is_instruction_like(&store->cfg, req->content,
                                            req->content_len)) {
        store->stats.injection_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EINJECTION;
    }

    WuBuOSFetchedEntry *slot = NULL;
    for (uint32_t i = 0; i < store->slot_count; ++i) {
        if (!store->slots[i].active) {
            slot = &store->slots[i];
            break;
        }
    }
    if (!slot) {
        store->stats.full_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EFULL;
    }

    unsigned char *copy = (unsigned char *)malloc(req->content_len);
    if (!copy) return WUBU_OS_FETCHED_ENOMEM;
    memcpy(copy, req->content, req->content_len);

    slot->active = true;
    slot->stored_at = req->now_tick;
    slot->expires_at = expires_at;
    slot->bytes = req->content_len;
    slot->format = req->format;
    slot->data = copy;
    memset(slot->owner, 0, sizeof(slot->owner));
    memset(slot->source, 0, sizeof(slot->source));
    memcpy(slot->owner, req->owner, owner_len);
    if (source_len > 0u) memcpy(slot->source, req->source, source_len);
    store->next_handle++;
    if (store->next_handle == 0u) store->next_handle = 1u;
    slot->handle = store->next_handle;

    store->live_bytes += req->content_len;
    if (store->live_bytes > store->peak_live_bytes)
        store->peak_live_bytes = store->live_bytes;
    store->stats.stored++;

    if (out_ticket) {
        memset(out_ticket, 0, sizeof(*out_ticket));
        out_ticket->handle = slot->handle;
        out_ticket->expires_at = slot->expires_at;
        out_ticket->stored_at = slot->stored_at;
        out_ticket->bytes = slot->bytes;
        out_ticket->format = slot->format;
        memcpy(out_ticket->owner, slot->owner, sizeof(out_ticket->owner));
        memcpy(out_ticket->source, slot->source, sizeof(out_ticket->source));
    }
    return WUBU_OS_FETCHED_OK;
}

int wubu_os_fetched_consume(WuBuOSFetchedStore *store, const char *owner,
                            uint64_t handle, uint64_t now_tick,
                            unsigned char *out_buf, size_t out_cap,
                            size_t *out_len)
{
    if (out_len) *out_len = 0u;
    if (!store || !store->ready || !store->slots || !owner || owner[0] == '\0')
        return WUBU_OS_FETCHED_EINVAL;
    WuBuOSFetchedEntry *entry = find_active_by_handle(store, handle);
    if (!entry) {
        if (handle_was_cleared(store, handle)) return WUBU_OS_FETCHED_ECLEARED;
        store->stats.invalid_rejected++;
        return WUBU_OS_FETCHED_ENOTFOUND;
    }
    if (strcmp(owner, entry->owner) != 0) {
        store->stats.cross_owner_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EOWNER;
    }
    if (now_tick >= entry->expires_at) {
        store->stats.expired_rejected++;
        store->stats.rejected_total++;
        release_entry(store, entry, NULL);
        store->stats.expired_swept++;
        return WUBU_OS_FETCHED_EEXPIRED;
    }
    if (!out_buf || out_cap < entry->bytes) {
        return WUBU_OS_FETCHED_EBOUND;
    }
    memcpy(out_buf, entry->data, entry->bytes);
    if (out_len) *out_len = entry->bytes;

    uint64_t bytes_cleared = 0u;
    release_entry(store, entry, &bytes_cleared);
    store->stats.consumed++;
    store->stats.cleared_entries++;
    store->stats.cleared_bytes += bytes_cleared;
    return WUBU_OS_FETCHED_OK;
}

static bool store_is_released(const WuBuOSFetchedStore *store)
{
    for (uint32_t i = 0; i < store->slot_count; ++i) {
        const WuBuOSFetchedEntry *entry = &store->slots[i];
        if (entry->active || entry->data) return false;
        for (size_t j = 0; j < sizeof(entry->owner); ++j)
            if (entry->owner[j] != '\0') return false;
        for (size_t j = 0; j < sizeof(entry->source); ++j)
            if (entry->source[j] != '\0') return false;
    }
    return true;
}

int wubu_os_fetched_cleanup(WuBuOSFetchedStore *store,
                            WuBuOSFetchedCleanupReport *out)
{
    if (!store || !store->ready || !store->slots) {
        if (out) memset(out, 0, sizeof(*out));
        return WUBU_OS_FETCHED_EINVAL;
    }
    uint64_t entries = 0u;
    uint64_t bytes = 0u;
    for (uint32_t i = 0; i < store->slot_count; ++i) {
        WuBuOSFetchedEntry *entry = &store->slots[i];
        if (!entry->active && !entry->data) {
            wipe_entry(entry);
            continue;
        }
        bytes += entry->bytes;
        entries++;
        wipe_entry(entry);
    }
    store->live_bytes = 0u;
    store->stats.cleared_entries += entries;
    store->stats.cleared_bytes += bytes;
    store->stats.cleanup_runs++;
    bool zeroed = store_is_released(store);
    if (out) {
        memset(out, 0, sizeof(*out));
        out->entries_cleared = entries;
        out->bytes_cleared = bytes;
        out->live_entries_after = 0u;
        out->live_bytes_after = 0u;
        out->zeroed = zeroed;
    }
    return WUBU_OS_FETCHED_OK;
}

bool wubu_os_fetched_is_expired(const WuBuOSFetchedStore *store,
                                uint64_t handle, uint64_t now_tick)
{
    if (!store || !store->ready || !store->slots) return true;
    for (uint32_t i = 0; i < store->slot_count; ++i) {
        const WuBuOSFetchedEntry *entry = &store->slots[i];
        if (entry->active && entry->handle == handle)
            return now_tick >= entry->expires_at;
    }
    return true;
}

void wubu_os_fetched_stats(const WuBuOSFetchedStore *store,
                           WuBuOSFetchedStats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!store) return;
    *out = store->stats;
    if (store->slots) {
        for (uint32_t i = 0; i < store->slot_count; ++i) {
            if (store->slots[i].active) out->live_entries++;
        }
    }
    out->live_bytes = store->live_bytes;
    out->peak_live_bytes = store->peak_live_bytes;
}

const char *wubu_os_fetched_status_name(int rc)
{
    switch (rc) {
    case WUBU_OS_FETCHED_OK: return "ok";
    case WUBU_OS_FETCHED_EINVAL: return "invalid";
    case WUBU_OS_FETCHED_ENOMEM: return "enomem";
    case WUBU_OS_FETCHED_EBOUND: return "oversized_or_bound";
    case WUBU_OS_FETCHED_EEXPIRED: return "expired";
    case WUBU_OS_FETCHED_EOWNER: return "cross_owner";
    case WUBU_OS_FETCHED_EINJECTION: return "instruction_like";
    case WUBU_OS_FETCHED_ECLEARED: return "cleared";
    case WUBU_OS_FETCHED_EFULL: return "store_full";
    case WUBU_OS_FETCHED_EBUDGET: return "budget";
    case WUBU_OS_FETCHED_ENOTFOUND: return "not_found";
    default: return "unknown";
    }
}
