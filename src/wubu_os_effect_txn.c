/*
 * wubu_os_effect_txn.c -- Concurrency control for concurrent wubuos effects.
 *
 * Optimistic validation (per-resource versions) plus optional exclusive
 * resource locks.  Every public entry point takes the manager mutex, so
 * concurrent callers serialize on the decision boundary while still observing
 * conflict aborts when their transaction footprints overlap.  Validation runs
 * over the whole footprint before the first resource mutation, so an aborted
 * transaction leaves no partial effect.
 */
#include "wubu_os_effect_txn.h"

#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t fnv1a_bytes(uint64_t hash, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        hash ^= (uint64_t)p[i];
        hash *= 0x100000001b3ULL;
    }
    return hash;
}

void wubu_os_effect_txn_default_config(WuBuOSEffectTxnConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_resources = 32u;
    cfg->max_transactions = 8u;
    cfg->max_reads_per_txn = 8u;
    cfg->max_effects_per_txn = 4u;
    cfg->max_locks_per_txn = 4u;
    cfg->max_name_bytes = WUBU_OS_EFFECT_TXN_NAME_MAX;
    cfg->max_payload_bytes = WUBU_OS_EFFECT_TXN_PAYLOAD_MAX;
    cfg->max_trace_entries = 256u;
}

int wubu_os_effect_txn_validate_config(const WuBuOSEffectTxnConfig *cfg)
{
    if (!cfg) return WUBU_OS_EFFECT_TXN_EINVAL;
    if (cfg->max_resources == 0u) return WUBU_OS_EFFECT_TXN_EINVAL;
    if (cfg->max_resources > WUBU_OS_EFFECT_TXN_MAX_RESOURCES) {
        return WUBU_OS_EFFECT_TXN_EINVAL;
    }
    if (cfg->max_transactions == 0u) return WUBU_OS_EFFECT_TXN_EINVAL;
    if (cfg->max_transactions > WUBU_OS_EFFECT_TXN_MAX_TXNS) {
        return WUBU_OS_EFFECT_TXN_EINVAL;
    }
    if (cfg->max_reads_per_txn == 0u) return WUBU_OS_EFFECT_TXN_EINVAL;
    if (cfg->max_reads_per_txn > WUBU_OS_EFFECT_TXN_MAX_READS) {
        return WUBU_OS_EFFECT_TXN_EINVAL;
    }
    if (cfg->max_effects_per_txn == 0u) return WUBU_OS_EFFECT_TXN_EINVAL;
    if (cfg->max_effects_per_txn > WUBU_OS_EFFECT_TXN_MAX_EFFECTS) {
        return WUBU_OS_EFFECT_TXN_EINVAL;
    }
    if (cfg->max_locks_per_txn == 0u) return WUBU_OS_EFFECT_TXN_EINVAL;
    if (cfg->max_locks_per_txn > WUBU_OS_EFFECT_TXN_MAX_LOCKS) {
        return WUBU_OS_EFFECT_TXN_EINVAL;
    }
    if (cfg->max_name_bytes == 0u) return WUBU_OS_EFFECT_TXN_EINVAL;
    if (cfg->max_name_bytes > WUBU_OS_EFFECT_TXN_NAME_MAX) {
        return WUBU_OS_EFFECT_TXN_EINVAL;
    }
    if (cfg->max_payload_bytes == 0u) return WUBU_OS_EFFECT_TXN_EINVAL;
    if (cfg->max_payload_bytes > WUBU_OS_EFFECT_TXN_PAYLOAD_MAX) {
        return WUBU_OS_EFFECT_TXN_EINVAL;
    }
    if (cfg->max_trace_entries == 0u) return WUBU_OS_EFFECT_TXN_EINVAL;
    if (cfg->max_trace_entries > WUBU_OS_EFFECT_TXN_MAX_TRACE) {
        return WUBU_OS_EFFECT_TXN_EINVAL;
    }
    return WUBU_OS_EFFECT_TXN_OK;
}

int wubu_os_effect_txn_init(WuBuOSEffectTxn *mgr,
                           const WuBuOSEffectTxnConfig *cfg)
{
    if (!mgr || !cfg) return WUBU_OS_EFFECT_TXN_EINVAL;
    int rc = wubu_os_effect_txn_validate_config(cfg);
    if (rc != WUBU_OS_EFFECT_TXN_OK) return rc;

    memset(mgr, 0, sizeof(*mgr));
    mgr->resources = (WuBuOSEffectTxnResource *)calloc(
        cfg->max_resources, sizeof(WuBuOSEffectTxnResource));
    mgr->slots = (WuBuOSEffectTxnSlot *)calloc(
        cfg->max_transactions, sizeof(WuBuOSEffectTxnSlot));
    mgr->trace = (WuBuOSEffectTxnTraceEntry *)calloc(
        cfg->max_trace_entries, sizeof(WuBuOSEffectTxnTraceEntry));
    if (!mgr->resources || !mgr->slots || !mgr->trace) {
        free(mgr->resources);
        free(mgr->slots);
        free(mgr->trace);
        memset(mgr, 0, sizeof(*mgr));
        return WUBU_OS_EFFECT_TXN_ENOMEM;
    }
    if (pthread_mutex_init(&mgr->mutex, NULL) != 0) {
        free(mgr->resources);
        free(mgr->slots);
        free(mgr->trace);
        memset(mgr, 0, sizeof(*mgr));
        return WUBU_OS_EFFECT_TXN_ENOMEM;
    }
    mgr->cfg = *cfg;
    mgr->slot_capacity = cfg->max_transactions;
    mgr->ready = true;
    return WUBU_OS_EFFECT_TXN_OK;
}

void wubu_os_effect_txn_destroy(WuBuOSEffectTxn *mgr)
{
    if (!mgr || !mgr->ready) return;
    pthread_mutex_lock(&mgr->mutex);
    mgr->ready = false;
    pthread_mutex_unlock(&mgr->mutex);
    pthread_mutex_destroy(&mgr->mutex);
    free(mgr->resources);
    free(mgr->slots);
    free(mgr->trace);
    memset(mgr, 0, sizeof(*mgr));
}

static uint32_t trace_append_locked(WuBuOSEffectTxn *mgr, uint32_t event,
                                    const WuBuOSEffectTxnSlot *slot,
                                    uint32_t resource_index,
                                    const char *resource,
                                    uint64_t observed_version,
                                    uint64_t effect_id)
{
    if (mgr->trace_count >= mgr->cfg.max_trace_entries) {
        mgr->stats.trace_overflow++;
        return UINT32_MAX;
    }
    WuBuOSEffectTxnTraceEntry *e = &mgr->trace[mgr->trace_count];
    memset(e, 0, sizeof(*e));
    e->seq = ++mgr->next_trace_seq;
    e->epoch = slot ? slot->epoch : mgr->next_epoch;
    e->txn_id = slot ? slot->txn_id : 0u;
    e->event = event;
    e->resource_index = resource_index;
    e->observed_version = observed_version;
    e->effect_id = effect_id;
    if (resource) {
        size_t n = strlen(resource);
        if (n >= sizeof(e->resource)) n = sizeof(e->resource) - 1u;
        memcpy(e->resource, resource, n);
    }
    uint32_t index = (uint32_t)mgr->trace_count;
    mgr->trace_count++;
    mgr->stats.trace_events = (uint64_t)mgr->trace_count;
    return index;
}

static int resource_intern_locked(WuBuOSEffectTxn *mgr, const char *name,
                                  uint32_t *out_index)
{
    if (!name || name[0] == '\0') return WUBU_OS_EFFECT_TXN_EINVAL;
    size_t len = strlen(name);
    if (len >= mgr->cfg.max_name_bytes || len >= WUBU_OS_EFFECT_TXN_NAME_MAX) {
        return WUBU_OS_EFFECT_TXN_EINVAL;
    }
    for (size_t i = 0; i < mgr->resource_count; i++) {
        if (strcmp(mgr->resources[i].name, name) == 0) {
            if (out_index) *out_index = (uint32_t)i;
            return WUBU_OS_EFFECT_TXN_OK;
        }
    }
    if (mgr->resource_count >= mgr->cfg.max_resources) {
        return WUBU_OS_EFFECT_TXN_ECAP;
    }
    size_t index = mgr->resource_count++;
    WuBuOSEffectTxnResource *r = &mgr->resources[index];
    memset(r, 0, sizeof(*r));
    memcpy(r->name, name, len + 1u);
    r->present = false;
    r->version = 0u;
    if (out_index) *out_index = (uint32_t)index;
    return WUBU_OS_EFFECT_TXN_OK;
}

static int resource_find_locked(const WuBuOSEffectTxn *mgr, const char *name)
{
    if (!name) return -1;
    for (size_t i = 0; i < mgr->resource_count; i++) {
        if (strcmp(mgr->resources[i].name, name) == 0) {
            return (int)i;
        }
    }
    return -1;
}

static WuBuOSEffectTxnSlot *slot_locked(WuBuOSEffectTxn *mgr, size_t index)
{
    if (index >= mgr->slot_capacity) return NULL;
    WuBuOSEffectTxnSlot *slot = &mgr->slots[index];
    if (!slot->used) return NULL;
    return slot;
}

static bool txn_live(const WuBuOSEffectTxnSlot *slot)
{
    return slot && slot->used &&
           (slot->state == WUBU_OS_EFFECT_TXN_STATE_OPEN ||
            slot->state == WUBU_OS_EFFECT_TXN_STATE_SEALED);
}

static bool resource_locked_by_other_locked(const WuBuOSEffectTxn *mgr,
                                            uint32_t resource_index,
                                            size_t self_index)
{
    for (size_t i = 0; i < mgr->slot_capacity; i++) {
        if (i == self_index) continue;
        const WuBuOSEffectTxnSlot *other = &mgr->slots[i];
        if (!txn_live(other)) continue;
        for (size_t j = 0; j < other->lock_count; j++) {
            if (other->locks[j] == resource_index) return true;
        }
    }
    return false;
}

static bool read_observed_locked(const WuBuOSEffectTxnSlot *slot,
                                 uint32_t resource_index,
                                 uint64_t *out_version)
{
    for (size_t i = 0; i < slot->read_count; i++) {
        if (slot->reads[i].resource_index == resource_index) {
            if (out_version) *out_version = slot->reads[i].observed_version;
            return true;
        }
    }
    return false;
}

static int add_read_locked(WuBuOSEffectTxn *mgr, WuBuOSEffectTxnSlot *slot,
                           uint32_t resource_index, uint64_t observed_version)
{
    uint64_t existing = 0u;
    if (read_observed_locked(slot, resource_index, &existing)) {
        return WUBU_OS_EFFECT_TXN_OK;
    }
    if (slot->read_count >= mgr->cfg.max_reads_per_txn) {
        return WUBU_OS_EFFECT_TXN_ECAP;
    }
    WuBuOSEffectTxnRead *read = &slot->reads[slot->read_count++];
    read->resource_index = resource_index;
    read->observed_version = observed_version;
    return WUBU_OS_EFFECT_TXN_OK;
}

static void release_locks_locked(WuBuOSEffectTxnSlot *slot)
{
    slot->lock_count = 0u;
}

static int fail_conflict_locked(WuBuOSEffectTxn *mgr, size_t txn_index,
                                WuBuOSEffectTxnSlot *slot,
                                int32_t conflict_resource, uint64_t version)
{
    slot->state = WUBU_OS_EFFECT_TXN_STATE_ABORTED;
    slot->decision = WUBU_OS_EFFECT_TXN_DECISION_CONFLICT_ABORT;
    mgr->stats.conflicting_commit_rejected++;
    mgr->stats.transactions_aborted++;
    mgr->stats.effects_discarded += (uint64_t)slot->effect_count;
    if (conflict_resource >= 0 && (size_t)conflict_resource < mgr->resource_count) {
        const WuBuOSEffectTxnResource *r =
            &mgr->resources[(size_t)conflict_resource];
        trace_append_locked(mgr, WUBU_OS_EFFECT_TXN_EVENT_CONFLICT_ABORT, slot,
                            (uint32_t)conflict_resource, r->name, version, 0u);
    } else {
        trace_append_locked(mgr, WUBU_OS_EFFECT_TXN_EVENT_CONFLICT_ABORT, slot,
                            UINT32_MAX, "", version, 0u);
    }
    release_locks_locked(slot);
    (void)txn_index;
    return WUBU_OS_EFFECT_TXN_ECONFLICT;
}

static int commit_locked(WuBuOSEffectTxn *mgr, size_t txn_index)
{
    WuBuOSEffectTxnSlot *slot = slot_locked(mgr, txn_index);
    if (!slot) return WUBU_OS_EFFECT_TXN_EINVAL;
    if (slot->state != WUBU_OS_EFFECT_TXN_STATE_OPEN &&
        slot->state != WUBU_OS_EFFECT_TXN_STATE_SEALED) {
        return WUBU_OS_EFFECT_TXN_ESTATE;
    }
    if (slot->state == WUBU_OS_EFFECT_TXN_STATE_OPEN) {
        slot->state = WUBU_OS_EFFECT_TXN_STATE_SEALED;
        trace_append_locked(mgr, WUBU_OS_EFFECT_TXN_EVENT_SEAL, slot,
                            UINT32_MAX, "", 0u, 0u);
    }

    bool conflict = false;
    int32_t conflict_resource = -1;
    uint64_t conflict_version = 0u;

    for (size_t i = 0; i < slot->read_count; i++) {
        uint32_t ri = slot->reads[i].resource_index;
        const WuBuOSEffectTxnResource *r = &mgr->resources[ri];
        if (r->version != slot->reads[i].observed_version) {
            mgr->stats.read_conflicts++;
            conflict = true;
            if (conflict_resource < 0) {
                conflict_resource = (int32_t)ri;
                conflict_version = r->version;
            }
        }
    }
    for (size_t i = 0; i < slot->effect_count; i++) {
        uint32_t ri = slot->effects[i].resource_index;
        const WuBuOSEffectTxnResource *r = &mgr->resources[ri];
        if (r->version != slot->effects[i].observed_version) {
            mgr->stats.write_conflicts++;
            conflict = true;
            if (conflict_resource < 0) {
                conflict_resource = (int32_t)ri;
                conflict_version = r->version;
            }
        }
        if (resource_locked_by_other_locked(mgr, ri, txn_index)) {
            mgr->stats.lock_contentions++;
            conflict = true;
            if (conflict_resource < 0) {
                conflict_resource = (int32_t)ri;
                conflict_version = r->version;
            }
        }
    }
    for (size_t i = 0; i < slot->read_count; i++) {
        uint32_t ri = slot->reads[i].resource_index;
        if (resource_locked_by_other_locked(mgr, ri, txn_index)) {
            mgr->stats.lock_contentions++;
            conflict = true;
            if (conflict_resource < 0) {
                conflict_resource = (int32_t)ri;
                conflict_version = mgr->resources[ri].version;
            }
        }
    }

    if (conflict) {
        return fail_conflict_locked(mgr, txn_index, slot, conflict_resource,
                                    conflict_version);
    }

    /* Validation passed for the whole footprint: apply every effect.  The
     * loop cannot fail, so a committed transaction is all-or-nothing. */
    for (size_t i = 0; i < slot->effect_count; i++) {
        const WuBuOSEffectTxnEffect *effect = &slot->effects[i];
        WuBuOSEffectTxnResource *r =
            &mgr->resources[effect->resource_index];
        r->present = true;
        r->version++;
        r->commit_count++;
        r->last_txn_id = slot->txn_id;
        r->last_effect_id = effect->effect_id;
        r->last_idempotency_key = effect->idempotency_key;
        r->payload_len = effect->payload_len;
        if (effect->payload_len > 0u) {
            memcpy(r->payload, effect->payload, effect->payload_len);
        }
    }

    slot->state = WUBU_OS_EFFECT_TXN_STATE_COMMITTED;
    slot->decision = WUBU_OS_EFFECT_TXN_DECISION_COMMIT;
    mgr->stats.transactions_committed++;
    mgr->stats.effects_committed += (uint64_t)slot->effect_count;
    release_locks_locked(slot);
    trace_append_locked(mgr, WUBU_OS_EFFECT_TXN_EVENT_COMMIT, slot,
                        UINT32_MAX, "", 0u, 0u);
    return WUBU_OS_EFFECT_TXN_OK;
}

int wubu_os_effect_txn_begin(WuBuOSEffectTxn *mgr, uint64_t txn_id,
                             size_t *out_index)
{
    if (!mgr || !mgr->ready) return WUBU_OS_EFFECT_TXN_EINVAL;
    pthread_mutex_lock(&mgr->mutex);
    for (size_t i = 0; i < mgr->slot_capacity; i++) {
        WuBuOSEffectTxnSlot *slot = &mgr->slots[i];
        if (txn_live(slot) && slot->txn_id == txn_id) {
            pthread_mutex_unlock(&mgr->mutex);
            return WUBU_OS_EFFECT_TXN_EINVAL;
        }
    }
    size_t chosen = SIZE_MAX;
    for (size_t i = 0; i < mgr->slot_capacity; i++) {
        if (!mgr->slots[i].used) {
            chosen = i;
            break;
        }
    }
    if (chosen == SIZE_MAX) {
        for (size_t i = 0; i < mgr->slot_capacity; i++) {
            uint32_t st = mgr->slots[i].state;
            if (st == WUBU_OS_EFFECT_TXN_STATE_COMMITTED ||
                st == WUBU_OS_EFFECT_TXN_STATE_ABORTED) {
                chosen = i;
                break;
            }
        }
    }
    if (chosen == SIZE_MAX) {
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_ECAP;
    }
    WuBuOSEffectTxnSlot *slot = &mgr->slots[chosen];
    memset(slot, 0, sizeof(*slot));
    slot->used = true;
    slot->txn_id = txn_id;
    slot->epoch = ++mgr->next_epoch;
    slot->state = WUBU_OS_EFFECT_TXN_STATE_OPEN;
    slot->decision = WUBU_OS_EFFECT_TXN_DECISION_NONE;
    mgr->stats.transactions_begun++;
    trace_append_locked(mgr, WUBU_OS_EFFECT_TXN_EVENT_BEGIN, slot,
                        UINT32_MAX, "", 0u, 0u);
    if (out_index) *out_index = chosen;
    pthread_mutex_unlock(&mgr->mutex);
    return WUBU_OS_EFFECT_TXN_OK;
}

int wubu_os_effect_txn_read(WuBuOSEffectTxn *mgr, size_t txn_index,
                            const char *resource)
{
    if (!mgr || !mgr->ready) return WUBU_OS_EFFECT_TXN_EINVAL;
    pthread_mutex_lock(&mgr->mutex);
    WuBuOSEffectTxnSlot *slot = slot_locked(mgr, txn_index);
    if (!slot) {
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_EINVAL;
    }
    if (slot->state != WUBU_OS_EFFECT_TXN_STATE_OPEN) {
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_ESTATE;
    }
    uint32_t ri = 0u;
    int rc = resource_intern_locked(mgr, resource, &ri);
    if (rc != WUBU_OS_EFFECT_TXN_OK) {
        pthread_mutex_unlock(&mgr->mutex);
        return rc;
    }
    uint64_t existing = 0u;
    if (read_observed_locked(slot, ri, &existing)) {
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_OK;
    }
    uint64_t version = mgr->resources[ri].version;
    rc = add_read_locked(mgr, slot, ri, version);
    if (rc == WUBU_OS_EFFECT_TXN_OK) {
        trace_append_locked(mgr, WUBU_OS_EFFECT_TXN_EVENT_READ, slot, ri,
                            mgr->resources[ri].name, version, 0u);
    }
    pthread_mutex_unlock(&mgr->mutex);
    return rc;
}

int wubu_os_effect_txn_lock(WuBuOSEffectTxn *mgr, size_t txn_index,
                            const char *resource)
{
    if (!mgr || !mgr->ready) return WUBU_OS_EFFECT_TXN_EINVAL;
    pthread_mutex_lock(&mgr->mutex);
    WuBuOSEffectTxnSlot *slot = slot_locked(mgr, txn_index);
    if (!slot) {
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_EINVAL;
    }
    if (slot->state != WUBU_OS_EFFECT_TXN_STATE_OPEN) {
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_ESTATE;
    }
    uint32_t ri = 0u;
    int rc = resource_intern_locked(mgr, resource, &ri);
    if (rc != WUBU_OS_EFFECT_TXN_OK) {
        pthread_mutex_unlock(&mgr->mutex);
        return rc;
    }
    for (size_t i = 0; i < slot->lock_count; i++) {
        if (slot->locks[i] == ri) {
            pthread_mutex_unlock(&mgr->mutex);
            return WUBU_OS_EFFECT_TXN_OK;
        }
    }
    if (resource_locked_by_other_locked(mgr, ri, txn_index)) {
        mgr->stats.lock_contentions++;
        trace_append_locked(mgr, WUBU_OS_EFFECT_TXN_EVENT_LOCK_FAIL, slot, ri,
                            mgr->resources[ri].name,
                            mgr->resources[ri].version, 0u);
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_EBUSY;
    }
    if (slot->lock_count >= mgr->cfg.max_locks_per_txn) {
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_ECAP;
    }
    slot->locks[slot->lock_count++] = ri;
    trace_append_locked(mgr, WUBU_OS_EFFECT_TXN_EVENT_LOCK, slot, ri,
                        mgr->resources[ri].name,
                        mgr->resources[ri].version, 0u);
    pthread_mutex_unlock(&mgr->mutex);
    return WUBU_OS_EFFECT_TXN_OK;
}

int wubu_os_effect_txn_unlock(WuBuOSEffectTxn *mgr, size_t txn_index,
                              const char *resource)
{
    if (!mgr || !mgr->ready) return WUBU_OS_EFFECT_TXN_EINVAL;
    pthread_mutex_lock(&mgr->mutex);
    WuBuOSEffectTxnSlot *slot = slot_locked(mgr, txn_index);
    if (!slot) {
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_EINVAL;
    }
    if (slot->state != WUBU_OS_EFFECT_TXN_STATE_OPEN) {
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_ESTATE;
    }
    int found = resource_find_locked(mgr, resource);
    if (found < 0) {
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_ENOENT;
    }
    uint32_t ri = (uint32_t)found;
    size_t lock_index = SIZE_MAX;
    for (size_t i = 0; i < slot->lock_count; i++) {
        if (slot->locks[i] == ri) {
            lock_index = i;
            break;
        }
    }
    if (lock_index == SIZE_MAX) {
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_ENOENT;
    }
    for (size_t i = lock_index + 1u; i < slot->lock_count; i++) {
        slot->locks[i - 1u] = slot->locks[i];
    }
    slot->lock_count--;
    trace_append_locked(mgr, WUBU_OS_EFFECT_TXN_EVENT_UNLOCK, slot, ri,
                        mgr->resources[ri].name,
                        mgr->resources[ri].version, 0u);
    pthread_mutex_unlock(&mgr->mutex);
    return WUBU_OS_EFFECT_TXN_OK;
}

int wubu_os_effect_txn_stage(WuBuOSEffectTxn *mgr, size_t txn_index,
                             uint64_t effect_id, uint64_t idempotency_key,
                             const char *resource,
                             const void *payload, size_t payload_len)
{
    if (!mgr || !mgr->ready) return WUBU_OS_EFFECT_TXN_EINVAL;
    pthread_mutex_lock(&mgr->mutex);
    WuBuOSEffectTxnSlot *slot = slot_locked(mgr, txn_index);
    if (!slot) {
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_EINVAL;
    }
    if (slot->state != WUBU_OS_EFFECT_TXN_STATE_OPEN) {
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_ESTATE;
    }
    if (payload_len > 0u && !payload) {
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_EINVAL;
    }
    if (payload_len > mgr->cfg.max_payload_bytes ||
        payload_len > WUBU_OS_EFFECT_TXN_PAYLOAD_MAX) {
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_ECAP;
    }
    uint32_t ri = 0u;
    int rc = resource_intern_locked(mgr, resource, &ri);
    if (rc != WUBU_OS_EFFECT_TXN_OK) {
        pthread_mutex_unlock(&mgr->mutex);
        return rc;
    }
    if (resource_locked_by_other_locked(mgr, ri, txn_index)) {
        mgr->stats.lock_contentions++;
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_EBUSY;
    }
    for (size_t i = 0; i < slot->effect_count; i++) {
        if (slot->effects[i].effect_id == effect_id) {
            pthread_mutex_unlock(&mgr->mutex);
            return WUBU_OS_EFFECT_TXN_EINVAL;
        }
    }
    if (slot->effect_count >= mgr->cfg.max_effects_per_txn) {
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_ECAP;
    }
    uint64_t observed = 0u;
    if (!read_observed_locked(slot, ri, &observed)) {
        observed = mgr->resources[ri].version;
    }
    WuBuOSEffectTxnEffect *effect = &slot->effects[slot->effect_count++];
    memset(effect, 0, sizeof(*effect));
    effect->resource_index = ri;
    effect->effect_id = effect_id;
    effect->idempotency_key = idempotency_key;
    effect->observed_version = observed;
    effect->payload_len = payload_len;
    if (payload_len > 0u) {
        memcpy(effect->payload, payload, payload_len);
    }
    mgr->stats.effects_staged++;
    trace_append_locked(mgr, WUBU_OS_EFFECT_TXN_EVENT_STAGE, slot, ri,
                        mgr->resources[ri].name, observed, effect_id);
    pthread_mutex_unlock(&mgr->mutex);
    return WUBU_OS_EFFECT_TXN_OK;
}

int wubu_os_effect_txn_seal(WuBuOSEffectTxn *mgr, size_t txn_index)
{
    if (!mgr || !mgr->ready) return WUBU_OS_EFFECT_TXN_EINVAL;
    pthread_mutex_lock(&mgr->mutex);
    WuBuOSEffectTxnSlot *slot = slot_locked(mgr, txn_index);
    if (!slot) {
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_EINVAL;
    }
    if (slot->state != WUBU_OS_EFFECT_TXN_STATE_OPEN) {
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_ESTATE;
    }
    slot->state = WUBU_OS_EFFECT_TXN_STATE_SEALED;
    trace_append_locked(mgr, WUBU_OS_EFFECT_TXN_EVENT_SEAL, slot,
                        UINT32_MAX, "", 0u, 0u);
    pthread_mutex_unlock(&mgr->mutex);
    return WUBU_OS_EFFECT_TXN_OK;
}

int wubu_os_effect_txn_commit(WuBuOSEffectTxn *mgr, size_t txn_index)
{
    if (!mgr || !mgr->ready) return WUBU_OS_EFFECT_TXN_EINVAL;
    pthread_mutex_lock(&mgr->mutex);
    int rc = commit_locked(mgr, txn_index);
    pthread_mutex_unlock(&mgr->mutex);
    return rc;
}

int wubu_os_effect_txn_abort(WuBuOSEffectTxn *mgr, size_t txn_index)
{
    if (!mgr || !mgr->ready) return WUBU_OS_EFFECT_TXN_EINVAL;
    pthread_mutex_lock(&mgr->mutex);
    WuBuOSEffectTxnSlot *slot = slot_locked(mgr, txn_index);
    if (!slot) {
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_EINVAL;
    }
    if (slot->state != WUBU_OS_EFFECT_TXN_STATE_OPEN &&
        slot->state != WUBU_OS_EFFECT_TXN_STATE_SEALED) {
        pthread_mutex_unlock(&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_ESTATE;
    }
    slot->state = WUBU_OS_EFFECT_TXN_STATE_ABORTED;
    slot->decision = WUBU_OS_EFFECT_TXN_DECISION_EXPLICIT_ABORT;
    mgr->stats.transactions_aborted++;
    mgr->stats.effects_discarded += (uint64_t)slot->effect_count;
    release_locks_locked(slot);
    trace_append_locked(mgr, WUBU_OS_EFFECT_TXN_EVENT_ABORT, slot,
                        UINT32_MAX, "", 0u, 0u);
    pthread_mutex_unlock(&mgr->mutex);
    return WUBU_OS_EFFECT_TXN_OK;
}

int wubu_os_effect_txn_state(const WuBuOSEffectTxn *mgr, size_t txn_index,
                             WuBuOSEffectTxnState *out_state,
                             WuBuOSEffectTxnDecision *out_decision)
{
    if (!mgr || !mgr->ready) return WUBU_OS_EFFECT_TXN_EINVAL;
    pthread_mutex_lock((pthread_mutex_t *)&mgr->mutex);
    if (txn_index >= mgr->slot_capacity || !mgr->slots[txn_index].used) {
        pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_EINVAL;
    }
    const WuBuOSEffectTxnSlot *slot = &mgr->slots[txn_index];
    if (out_state) *out_state = (WuBuOSEffectTxnState)slot->state;
    if (out_decision) *out_decision =
        (WuBuOSEffectTxnDecision)slot->decision;
    pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
    return WUBU_OS_EFFECT_TXN_OK;
}

int wubu_os_effect_txn_resource_view(const WuBuOSEffectTxn *mgr,
                                     const char *resource,
                                     WuBuOSEffectTxnResourceView *out)
{
    if (!mgr || !mgr->ready || !resource || !out) {
        return WUBU_OS_EFFECT_TXN_EINVAL;
    }
    pthread_mutex_lock((pthread_mutex_t *)&mgr->mutex);
    int found = resource_find_locked(mgr, resource);
    if (found < 0 || !mgr->resources[found].present) {
        pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
        return WUBU_OS_EFFECT_TXN_ENOENT;
    }
    const WuBuOSEffectTxnResource *r = &mgr->resources[found];
    memset(out, 0, sizeof(*out));
    out->version = r->version;
    out->commit_count = r->commit_count;
    out->last_txn_id = r->last_txn_id;
    out->last_effect_id = r->last_effect_id;
    out->last_idempotency_key = r->last_idempotency_key;
    out->payload_len = r->payload_len;
    out->payload = r->payload_len > 0u ? r->payload : NULL;
    pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
    return WUBU_OS_EFFECT_TXN_OK;
}

size_t wubu_os_effect_txn_trace_count(const WuBuOSEffectTxn *mgr)
{
    if (!mgr || !mgr->ready) return 0u;
    pthread_mutex_lock((pthread_mutex_t *)&mgr->mutex);
    size_t count = mgr->trace_count;
    pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
    return count;
}

static int append_char(char *buf, size_t cap, size_t *used, char c)
{
    if (*used + 1u >= cap) return WUBU_OS_EFFECT_TXN_ECAP;
    buf[*used] = c;
    (*used)++;
    buf[*used] = '\0';
    return WUBU_OS_EFFECT_TXN_OK;
}

static int append_json_string(char *buf, size_t cap, size_t *used, const char *s)
{
    int rc = append_char(buf, cap, used, '"');
    if (rc != WUBU_OS_EFFECT_TXN_OK) return rc;
    for (size_t i = 0; s && s[i] != '\0'; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') {
            rc = append_char(buf, cap, used, '\\');
            if (rc != WUBU_OS_EFFECT_TXN_OK) return rc;
            rc = append_char(buf, cap, used, (char)c);
        } else if (c == '\n') {
            rc = append_char(buf, cap, used, '\\');
            if (rc != WUBU_OS_EFFECT_TXN_OK) return rc;
            rc = append_char(buf, cap, used, 'n');
        } else if (c == '\r') {
            rc = append_char(buf, cap, used, '\\');
            if (rc != WUBU_OS_EFFECT_TXN_OK) return rc;
            rc = append_char(buf, cap, used, 'r');
        } else if (c == '\t') {
            rc = append_char(buf, cap, used, '\\');
            if (rc != WUBU_OS_EFFECT_TXN_OK) return rc;
            rc = append_char(buf, cap, used, 't');
        } else if (c < 0x20u) {
            char esc[7];
            snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
            for (size_t j = 0; esc[j] != '\0'; j++) {
                rc = append_char(buf, cap, used, esc[j]);
                if (rc != WUBU_OS_EFFECT_TXN_OK) return rc;
            }
        } else {
            rc = append_char(buf, cap, used, (char)c);
        }
        if (rc != WUBU_OS_EFFECT_TXN_OK) return rc;
    }
    return append_char(buf, cap, used, '"');
}

static int append_format(char *buf, size_t cap, size_t *used, const char *fmt, ...)
{
    if (*used >= cap) return WUBU_OS_EFFECT_TXN_ECAP;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf + *used, cap - *used, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= cap - *used) return WUBU_OS_EFFECT_TXN_ECAP;
    *used += (size_t)n;
    return WUBU_OS_EFFECT_TXN_OK;
}

int wubu_os_effect_txn_trace_export(const WuBuOSEffectTxn *mgr,
                                    char *buf, size_t cap, size_t *out_len)
{
    if (!mgr || !mgr->ready || !buf || cap == 0u) {
        return WUBU_OS_EFFECT_TXN_EINVAL;
    }
    pthread_mutex_lock((pthread_mutex_t *)&mgr->mutex);
    size_t used = 0u;
    buf[0] = '\0';
    for (size_t i = 0; i < mgr->trace_count; i++) {
        const WuBuOSEffectTxnTraceEntry *e = &mgr->trace[i];
        int rc = append_format(buf, cap, &used,
                               "{\"seq\":%" PRIu64 ",\"epoch\":%" PRIu64
                               ",\"txn_id\":%" PRIu64 ",\"event\":",
                               e->seq, e->epoch, e->txn_id);
        if (rc != WUBU_OS_EFFECT_TXN_OK) {
            pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
            return rc;
        }
        rc = append_json_string(buf, cap, &used,
                                wubu_os_effect_txn_event_name(
                                    (WuBuOSEffectTxnEvent)e->event));
        if (rc != WUBU_OS_EFFECT_TXN_OK) {
            pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
            return rc;
        }
        rc = append_format(buf, cap, &used, ",\"resource\":");
        if (rc != WUBU_OS_EFFECT_TXN_OK) {
            pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
            return rc;
        }
        rc = append_json_string(buf, cap, &used, e->resource);
        if (rc != WUBU_OS_EFFECT_TXN_OK) {
            pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
            return rc;
        }
        rc = append_format(buf, cap, &used,
                           ",\"observed_version\":%" PRIu64
                           ",\"effect_id\":%" PRIu64 "}\n",
                           e->observed_version, e->effect_id);
        if (rc != WUBU_OS_EFFECT_TXN_OK) {
            pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
            return rc;
        }
    }
    pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
    if (out_len) *out_len = used;
    return WUBU_OS_EFFECT_TXN_OK;
}

uint64_t wubu_os_effect_txn_trace_digest(const WuBuOSEffectTxn *mgr)
{
    if (!mgr || !mgr->ready) return 0u;
    pthread_mutex_lock((pthread_mutex_t *)&mgr->mutex);
    uint64_t hash = 0xcbf29ce484222325ULL;
    char line[192];
    for (size_t i = 0; i < mgr->trace_count; i++) {
        const WuBuOSEffectTxnTraceEntry *e = &mgr->trace[i];
        int n = snprintf(line, sizeof(line),
                         "%" PRIu64 "|%" PRIu64 "|%" PRIu64 "|%u|%u|%" PRIu64
                         "|%" PRIu64 "|",
                         e->seq, e->epoch, e->txn_id, e->event,
                         e->resource_index, e->observed_version, e->effect_id);
        if (n < 0) continue;
        size_t len = (size_t)n;
        if (len >= sizeof(line)) len = sizeof(line) - 1u;
        hash = fnv1a_bytes(hash, line, len);
        hash = fnv1a_bytes(hash, e->resource, strlen(e->resource));
    }
    pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
    return hash;
}

void wubu_os_effect_txn_stats(const WuBuOSEffectTxn *mgr,
                              WuBuOSEffectTxnStats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!mgr || !mgr->ready) return;
    pthread_mutex_lock((pthread_mutex_t *)&mgr->mutex);
    *out = mgr->stats;
    pthread_mutex_unlock((pthread_mutex_t *)&mgr->mutex);
}

const char *wubu_os_effect_txn_state_name(WuBuOSEffectTxnState state)
{
    switch (state) {
    case WUBU_OS_EFFECT_TXN_STATE_OPEN: return "open";
    case WUBU_OS_EFFECT_TXN_STATE_SEALED: return "sealed";
    case WUBU_OS_EFFECT_TXN_STATE_COMMITTED: return "committed";
    case WUBU_OS_EFFECT_TXN_STATE_ABORTED: return "aborted";
    default: return "unknown";
    }
}

const char *wubu_os_effect_txn_decision_name(WuBuOSEffectTxnDecision decision)
{
    switch (decision) {
    case WUBU_OS_EFFECT_TXN_DECISION_NONE: return "none";
    case WUBU_OS_EFFECT_TXN_DECISION_COMMIT: return "commit";
    case WUBU_OS_EFFECT_TXN_DECISION_CONFLICT_ABORT: return "conflict_abort";
    case WUBU_OS_EFFECT_TXN_DECISION_EXPLICIT_ABORT: return "explicit_abort";
    default: return "unknown";
    }
}

const char *wubu_os_effect_txn_event_name(WuBuOSEffectTxnEvent event)
{
    switch (event) {
    case WUBU_OS_EFFECT_TXN_EVENT_BEGIN: return "begin";
    case WUBU_OS_EFFECT_TXN_EVENT_READ: return "read";
    case WUBU_OS_EFFECT_TXN_EVENT_LOCK: return "lock";
    case WUBU_OS_EFFECT_TXN_EVENT_LOCK_FAIL: return "lock_fail";
    case WUBU_OS_EFFECT_TXN_EVENT_UNLOCK: return "unlock";
    case WUBU_OS_EFFECT_TXN_EVENT_STAGE: return "stage";
    case WUBU_OS_EFFECT_TXN_EVENT_SEAL: return "seal";
    case WUBU_OS_EFFECT_TXN_EVENT_COMMIT: return "commit";
    case WUBU_OS_EFFECT_TXN_EVENT_ABORT: return "abort";
    case WUBU_OS_EFFECT_TXN_EVENT_CONFLICT_ABORT: return "conflict_abort";
    default: return "unknown";
    }
}
