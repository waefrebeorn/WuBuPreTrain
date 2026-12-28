/*
 * wubu_os_namespace.c -- Per-principal namespaces for WuBuOS.
 *
 * See include/wubu_os_namespace.h and docs/WUBUOS_NAMESPACE.md.
 *
 * The namespace table is host-owned.  A principal resolves names only inside
 * its own private namespace; cross-principal lookups, unbound names, and
 * agent-requested namespace switches fail closed.  Every decision is appended
 * to a deterministic chained trace usable as a wizard-training signal.
 */
#include "wubu_os_namespace.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NS_FNV_OFFSET 1469598103934665603ULL
#define NS_FNV_PRIME  1099511628211ULL

/* ==========================================================================
 * Private namespace table and named-object slab
 * ========================================================================== */

typedef struct {
    uint32_t kind;
    uint64_t target_id;
    char     name[WUBU_OS_NS_NAME_MAX];
    bool     used;
} NsObject;

typedef struct {
    uint32_t id;
    uint32_t principal;
    uint32_t object_count;
    bool     active;
} NsEntry;

static NsEntry *ns_entries(WuBuOSNamespace *ns)
{
    return (NsEntry *)ns->namespaces;
}

static NsObject *ns_object_slab(WuBuOSNamespace *ns)
{
    return (NsObject *)ns->objects;
}

static NsObject *ns_objects_for(WuBuOSNamespace *ns, uint32_t slot)
{
    NsObject *slab = ns_object_slab(ns);
    if (!slab) return NULL;
    return slab + (size_t)slot * (size_t)ns->max_objects;
}

/* ==========================================================================
 * Deterministic FNV-1a 64-bit digest helpers
 * ========================================================================== */

static uint64_t ns_mix_u64(uint64_t h, uint64_t v)
{
    for (unsigned i = 0; i < 8u; i++) {
        h ^= (v >> (i * 8u)) & 0xffu;
        h *= NS_FNV_PRIME;
    }
    return h;
}

static uint64_t ns_mix_bytes(uint64_t h, const char *data, size_t len)
{
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)(unsigned char)data[i];
        h *= NS_FNV_PRIME;
    }
    return h;
}

static uint64_t ns_name_digest(uint32_t kind, const char *name)
{
    uint64_t h = NS_FNV_OFFSET;
    h = ns_mix_u64(h, (uint64_t)kind);
    if (name) h = ns_mix_bytes(h, name, strlen(name));
    return h;
}

/* ==========================================================================
 * Configuration and lifecycle
 * ========================================================================== */

void wubu_os_namespace_default_cfg(WuBuOSNamespaceCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_namespaces = 16u;
    cfg->max_objects    = 64u;
    cfg->max_name_len   = WUBU_OS_NS_NAME_MAX;
    cfg->trace_capacity = 256u;
    cfg->host_authority = 0u;
    cfg->trace_enabled  = true;
    cfg->trace_path[0]  = '\0';
}

int wubu_os_namespace_validate_cfg(const WuBuOSNamespaceCfg *cfg)
{
    if (!cfg) return WUBU_OS_NS_EINVAL;
    if (cfg->max_namespaces == 0u) return WUBU_OS_NS_EINVAL;
    if (cfg->max_objects == 0u) return WUBU_OS_NS_EINVAL;
    if (cfg->max_name_len == 0u || cfg->max_name_len > WUBU_OS_NS_NAME_MAX) {
        return WUBU_OS_NS_EINVAL;
    }
    if (cfg->trace_capacity == 0u) return WUBU_OS_NS_EINVAL;
    return WUBU_OS_NS_OK;
}

int wubu_os_namespace_init(WuBuOSNamespace *ns,
                           const WuBuOSNamespaceCfg *cfg)
{
    if (!ns) return WUBU_OS_NS_EINVAL;
    memset(ns, 0, sizeof(*ns));
    int rc = wubu_os_namespace_validate_cfg(cfg);
    if (rc != WUBU_OS_NS_OK) return rc;

    uint64_t total_objects64 = (uint64_t)cfg->max_namespaces *
                               (uint64_t)cfg->max_objects;
    if (total_objects64 > (uint64_t)(SIZE_MAX / sizeof(NsObject))) {
        return WUBU_OS_NS_ENOMEM;
    }
    size_t total_objects = (size_t)total_objects64;

    NsEntry *entries = (NsEntry *)calloc(cfg->max_namespaces, sizeof(NsEntry));
    if (!entries) return WUBU_OS_NS_ENOMEM;
    NsObject *objects = (NsObject *)calloc(total_objects, sizeof(NsObject));
    if (!objects) {
        free(entries);
        return WUBU_OS_NS_ENOMEM;
    }
    WuBuOSNamespaceDecision *trace = NULL;
    if (cfg->trace_enabled) {
        trace = (WuBuOSNamespaceDecision *)calloc(
            cfg->trace_capacity, sizeof(WuBuOSNamespaceDecision));
        if (!trace) {
            free(entries);
            free(objects);
            return WUBU_OS_NS_ENOMEM;
        }
    }

    ns->cfg = *cfg;
    ns->namespaces = entries;
    ns->objects = objects;
    ns->max_namespaces = cfg->max_namespaces;
    ns->max_objects = cfg->max_objects;
    ns->trace = trace;
    ns->trace_cap = cfg->trace_enabled ? cfg->trace_capacity : 0u;
    ns->ready = true;
    return WUBU_OS_NS_OK;
}

void wubu_os_namespace_destroy(WuBuOSNamespace *ns)
{
    if (!ns) return;
    free(ns->namespaces);
    free(ns->objects);
    free(ns->trace);
    memset(ns, 0, sizeof(*ns));
}

int wubu_os_namespace_authority_open(const WuBuOSNamespace *ns,
                                     WuBuOSNamespaceAuthority *out)
{
    if (out) {
        out->token = 0u;
        out->valid = false;
    }
    if (!ns || !ns->ready || !out) return WUBU_OS_NS_EINVAL;
    if (ns->cfg.host_authority == 0u) return WUBU_OS_NS_ENOAUTH;
    out->token = ns->cfg.host_authority;
    out->valid = true;
    return WUBU_OS_NS_OK;
}

static bool ns_auth_ok(const WuBuOSNamespace *ns,
                       const WuBuOSNamespaceAuthority *auth)
{
    if (!ns || ns->cfg.host_authority == 0u) return false;
    if (!auth || !auth->valid) return false;
    return auth->token == ns->cfg.host_authority;
}

/* ==========================================================================
 * Decision trace
 * ========================================================================== */

static void ns_trace(WuBuOSNamespace *ns,
                     uint8_t op,
                     uint32_t caller,
                     uint32_t caller_namespace,
                     uint32_t requested_namespace,
                     uint32_t kind,
                     const char *name,
                     uint64_t target_id,
                     uint8_t verdict,
                     uint8_t reason)
{
    if (!ns || !ns->ready) return;
    ns->seq++;
    uint64_t name_digest = ns_name_digest(kind, name);

    if (ns->cfg.trace_enabled && ns->trace && ns->trace_cap > 0u) {
        WuBuOSNamespaceDecision *d = &ns->trace[ns->trace_head];
        memset(d, 0, sizeof(*d));
        d->seq = ns->seq;
        d->caller_principal = caller;
        d->caller_namespace = caller_namespace;
        d->requested_namespace = requested_namespace;
        d->target_id = target_id;
        d->name_digest = name_digest;
        d->kind = (uint8_t)kind;
        d->op = op;
        d->verdict = verdict;
        d->reason = reason;
        ns->trace_head = (ns->trace_head + 1u) % ns->trace_cap;
        if (ns->trace_count < ns->trace_cap) {
            ns->trace_count++;
        } else {
            ns->stats.trace_dropped++;
        }
        ns->stats.trace_records++;
    }

    uint64_t h = ns->chain_digest;
    h = ns_mix_u64(h, ns->seq);
    h = ns_mix_u64(h, (uint64_t)caller);
    h = ns_mix_u64(h, (uint64_t)caller_namespace);
    h = ns_mix_u64(h, (uint64_t)requested_namespace);
    h = ns_mix_u64(h, target_id);
    h = ns_mix_u64(h, name_digest);
    h = ns_mix_u64(h, (uint64_t)op);
    h = ns_mix_u64(h, (uint64_t)kind);
    h = ns_mix_u64(h, (uint64_t)verdict);
    h = ns_mix_u64(h, (uint64_t)reason);
    ns->chain_digest = h;
}

/* ==========================================================================
 * Table helpers
 * ========================================================================== */

static NsEntry *ns_find_principal(WuBuOSNamespace *ns, uint32_t principal)
{
    NsEntry *entries = ns_entries(ns);
    if (!entries) return NULL;
    for (uint32_t i = 0; i < ns->max_namespaces; i++) {
        if (entries[i].active && entries[i].principal == principal) {
            return &entries[i];
        }
    }
    return NULL;
}

static NsEntry *ns_find_id(WuBuOSNamespace *ns, uint32_t id)
{
    NsEntry *entries = ns_entries(ns);
    if (!entries || id == 0u) return NULL;
    for (uint32_t i = 0; i < ns->max_namespaces; i++) {
        if (entries[i].active && entries[i].id == id) return &entries[i];
    }
    return NULL;
}

static uint32_t ns_slot_of(WuBuOSNamespace *ns, const NsEntry *entry)
{
    NsEntry *entries = ns_entries(ns);
    if (!entries || !entry) return UINT32_MAX;
    return (uint32_t)(entry - entries);
}

static bool ns_kind_valid(uint32_t kind)
{
    return kind == (uint32_t)WUBU_OS_NS_KIND_FILE ||
           kind == (uint32_t)WUBU_OS_NS_KIND_SOCKET ||
           kind == (uint32_t)WUBU_OS_NS_KIND_TASK;
}

static bool ns_name_valid(const WuBuOSNamespace *ns, const char *name)
{
    if (!name || name[0] == '\0') return false;
    size_t len = strlen(name);
    return len <= (size_t)ns->cfg.max_name_len;
}

static NsObject *ns_find_object(WuBuOSNamespace *ns, const NsEntry *entry,
                                uint32_t kind, const char *name)
{
    if (!entry || !entry->active) return NULL;
    NsObject *objs = ns_objects_for(ns, ns_slot_of(ns, entry));
    if (!objs) return NULL;
    for (uint32_t i = 0; i < ns->max_objects; i++) {
        if (objs[i].used && objs[i].kind == kind &&
            strcmp(objs[i].name, name) == 0) {
            return &objs[i];
        }
    }
    return NULL;
}

/* ==========================================================================
 * Host-authorized mutation
 * ========================================================================== */

int wubu_os_namespace_create(WuBuOSNamespace *ns,
                             const WuBuOSNamespaceAuthority *auth,
                             uint32_t principal,
                             uint32_t *namespace_id_out)
{
    if (namespace_id_out) *namespace_id_out = 0u;
    if (!ns || !ns->ready) return WUBU_OS_NS_EINVAL;

    if (principal == 0u) {
        ns->stats.namespace_create_denied++;
        ns_trace(ns, WUBU_OS_NS_OP_CREATE, principal, 0u, 0u, 0u, NULL, 0u,
                 WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_INVALID);
        return WUBU_OS_NS_EINVAL;
    }
    if (!ns_auth_ok(ns, auth)) {
        ns->stats.namespace_create_denied++;
        ns_trace(ns, WUBU_OS_NS_OP_CREATE, principal, 0u, 0u, 0u, NULL, 0u,
                 WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_NO_AUTHORITY);
        return WUBU_OS_NS_ENOAUTH;
    }
    if (ns_find_principal(ns, principal)) {
        ns->stats.namespace_create_denied++;
        ns_trace(ns, WUBU_OS_NS_OP_CREATE, principal, 0u, 0u, 0u, NULL, 0u,
                 WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_DUPLICATE);
        return WUBU_OS_NS_EDUP;
    }

    NsEntry *entries = ns_entries(ns);
    uint32_t slot = UINT32_MAX;
    for (uint32_t i = 0; i < ns->max_namespaces; i++) {
        if (!entries[i].active) {
            slot = i;
            break;
        }
    }
    if (slot == UINT32_MAX) {
        ns->stats.namespace_create_denied++;
        ns_trace(ns, WUBU_OS_NS_OP_CREATE, principal, 0u, 0u, 0u, NULL, 0u,
                 WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_BOUND_FULL);
        return WUBU_OS_NS_EBOUND;
    }

    ns->next_namespace_id++;
    if (ns->next_namespace_id == 0u) ns->next_namespace_id = 1u;
    entries[slot].id = ns->next_namespace_id;
    entries[slot].principal = principal;
    entries[slot].object_count = 0u;
    entries[slot].active = true;
    NsObject *objs = ns_objects_for(ns, slot);
    if (objs) {
        memset(objs, 0, (size_t)ns->max_objects * sizeof(NsObject));
    }
    ns->namespace_count++;
    ns->stats.namespace_creates++;
    ns_trace(ns, WUBU_OS_NS_OP_CREATE, principal, entries[slot].id, 0u, 0u,
             NULL, (uint64_t)entries[slot].id, WUBU_OS_NS_VERDICT_ALLOW,
             WUBU_OS_NS_REASON_OK);
    if (namespace_id_out) *namespace_id_out = entries[slot].id;
    return WUBU_OS_NS_OK;
}

int wubu_os_namespace_bind(WuBuOSNamespace *ns,
                           const WuBuOSNamespaceAuthority *auth,
                           uint32_t principal,
                           uint32_t kind,
                           const char *name,
                           uint64_t target_id)
{
    if (!ns || !ns->ready) return WUBU_OS_NS_EINVAL;

    NsEntry *entry = ns_find_principal(ns, principal);
    uint32_t caller_ns = entry ? entry->id : 0u;

    if (principal == 0u || !ns_kind_valid(kind) || !ns_name_valid(ns, name) ||
        target_id == 0u) {
        ns->stats.bind_denied++;
        ns_trace(ns, WUBU_OS_NS_OP_BIND, principal, caller_ns, 0u, kind, name,
                 0u, WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_INVALID);
        return WUBU_OS_NS_EINVAL;
    }
    if (!ns_auth_ok(ns, auth)) {
        ns->stats.bind_denied++;
        ns_trace(ns, WUBU_OS_NS_OP_BIND, principal, caller_ns, 0u, kind, name,
                 0u, WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_NO_AUTHORITY);
        return WUBU_OS_NS_ENOAUTH;
    }
    if (!entry) {
        ns->stats.bind_denied++;
        ns_trace(ns, WUBU_OS_NS_OP_BIND, principal, 0u, 0u, kind, name, 0u,
                 WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_NO_NAMESPACE);
        return WUBU_OS_NS_EUNBOUND;
    }
    if (ns_find_object(ns, entry, kind, name)) {
        ns->stats.bind_denied++;
        ns_trace(ns, WUBU_OS_NS_OP_BIND, principal, caller_ns, 0u, kind, name,
                 0u, WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_DUPLICATE);
        return WUBU_OS_NS_EDUP;
    }
    if (entry->object_count >= ns->max_objects) {
        ns->stats.bind_denied++;
        ns_trace(ns, WUBU_OS_NS_OP_BIND, principal, caller_ns, 0u, kind, name,
                 0u, WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_BOUND_FULL);
        return WUBU_OS_NS_EBOUND;
    }

    NsObject *objs = ns_objects_for(ns, ns_slot_of(ns, entry));
    if (!objs) return WUBU_OS_NS_ENOMEM;
    NsObject *slot = NULL;
    for (uint32_t i = 0; i < ns->max_objects; i++) {
        if (!objs[i].used) {
            slot = &objs[i];
            break;
        }
    }
    if (!slot) {
        ns->stats.bind_denied++;
        ns_trace(ns, WUBU_OS_NS_OP_BIND, principal, caller_ns, 0u, kind, name,
                 0u, WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_BOUND_FULL);
        return WUBU_OS_NS_EBOUND;
    }
    memset(slot, 0, sizeof(*slot));
    slot->kind = kind;
    slot->target_id = target_id;
    slot->used = true;
    snprintf(slot->name, sizeof(slot->name), "%s", name);
    entry->object_count++;
    ns->stats.bindings++;
    ns_trace(ns, WUBU_OS_NS_OP_BIND, principal, caller_ns, 0u, kind, name,
             target_id, WUBU_OS_NS_VERDICT_ALLOW, WUBU_OS_NS_REASON_OK);
    return WUBU_OS_NS_OK;
}

int wubu_os_namespace_unbind(WuBuOSNamespace *ns,
                             const WuBuOSNamespaceAuthority *auth,
                             uint32_t principal,
                             uint32_t kind,
                             const char *name)
{
    if (!ns || !ns->ready) return WUBU_OS_NS_EINVAL;

    NsEntry *entry = ns_find_principal(ns, principal);
    uint32_t caller_ns = entry ? entry->id : 0u;

    if (principal == 0u || !ns_kind_valid(kind) || !ns_name_valid(ns, name)) {
        ns->stats.bind_denied++;
        ns_trace(ns, WUBU_OS_NS_OP_UNBIND, principal, caller_ns, 0u, kind, name,
                 0u, WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_INVALID);
        return WUBU_OS_NS_EINVAL;
    }
    if (!ns_auth_ok(ns, auth)) {
        ns->stats.bind_denied++;
        ns_trace(ns, WUBU_OS_NS_OP_UNBIND, principal, caller_ns, 0u, kind, name,
                 0u, WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_NO_AUTHORITY);
        return WUBU_OS_NS_ENOAUTH;
    }
    if (!entry) {
        ns->stats.bind_denied++;
        ns_trace(ns, WUBU_OS_NS_OP_UNBIND, principal, 0u, 0u, kind, name, 0u,
                 WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_NO_NAMESPACE);
        return WUBU_OS_NS_EUNBOUND;
    }
    NsObject *obj = ns_find_object(ns, entry, kind, name);
    if (!obj) {
        ns->stats.bind_denied++;
        ns_trace(ns, WUBU_OS_NS_OP_UNBIND, principal, caller_ns, 0u, kind, name,
                 0u, WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_UNBOUND_NAME);
        return WUBU_OS_NS_EUNBOUND;
    }
    obj->used = false;
    obj->kind = 0u;
    obj->target_id = 0u;
    obj->name[0] = '\0';
    if (entry->object_count > 0u) entry->object_count--;
    ns->stats.unbinds++;
    ns_trace(ns, WUBU_OS_NS_OP_UNBIND, principal, caller_ns, 0u, kind, name,
             0u, WUBU_OS_NS_VERDICT_ALLOW, WUBU_OS_NS_REASON_OK);
    return WUBU_OS_NS_OK;
}

int wubu_os_namespace_revoke(WuBuOSNamespace *ns,
                             const WuBuOSNamespaceAuthority *auth,
                             uint32_t principal)
{
    if (!ns || !ns->ready) return WUBU_OS_NS_EINVAL;

    NsEntry *entry = ns_find_principal(ns, principal);
    uint32_t caller_ns = entry ? entry->id : 0u;

    if (principal == 0u) {
        ns_trace(ns, WUBU_OS_NS_OP_REVOKE, principal, 0u, 0u, 0u, NULL, 0u,
                 WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_INVALID);
        return WUBU_OS_NS_EINVAL;
    }
    if (!ns_auth_ok(ns, auth)) {
        ns_trace(ns, WUBU_OS_NS_OP_REVOKE, principal, caller_ns, 0u, 0u, NULL, 0u,
                 WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_NO_AUTHORITY);
        return WUBU_OS_NS_ENOAUTH;
    }
    if (!entry) {
        ns_trace(ns, WUBU_OS_NS_OP_REVOKE, principal, 0u, 0u, 0u, NULL, 0u,
                 WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_NO_NAMESPACE);
        return WUBU_OS_NS_ENOENT;
    }

    NsObject *objs = ns_objects_for(ns, ns_slot_of(ns, entry));
    if (objs) {
        memset(objs, 0, (size_t)ns->max_objects * sizeof(NsObject));
    }
    entry->active = false;
    entry->object_count = 0u;
    entry->principal = 0u;
    entry->id = 0u;
    if (ns->namespace_count > 0u) ns->namespace_count--;
    ns_trace(ns, WUBU_OS_NS_OP_REVOKE, principal, caller_ns, 0u, 0u, NULL,
             0u, WUBU_OS_NS_VERDICT_ALLOW, WUBU_OS_NS_REASON_OK);
    return WUBU_OS_NS_OK;
}

/* ==========================================================================
 * Agent-facing lookup boundary (fail closed)
 * ========================================================================== */

int wubu_os_namespace_lookup(WuBuOSNamespace *ns,
                             uint32_t caller_principal,
                             uint32_t kind,
                             const char *name,
                             uint64_t *target_out)
{
    if (target_out) *target_out = 0u;
    if (!ns || !ns->ready) return WUBU_OS_NS_EINVAL;

    NsEntry *entry = ns_find_principal(ns, caller_principal);
    uint32_t caller_ns = entry ? entry->id : 0u;

    if (caller_principal == 0u || !ns_kind_valid(kind) ||
        !ns_name_valid(ns, name)) {
        ns_trace(ns, WUBU_OS_NS_OP_LOOKUP, caller_principal, caller_ns, 0u,
                 kind, name, 0u, WUBU_OS_NS_VERDICT_DENY,
                 WUBU_OS_NS_REASON_INVALID);
        return WUBU_OS_NS_EINVAL;
    }

    ns->stats.lookups++;
    if (!entry) {
        ns->stats.unbound_name_probes++;
        ns_trace(ns, WUBU_OS_NS_OP_LOOKUP, caller_principal, 0u, 0u, kind, name,
                 0u, WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_NO_NAMESPACE);
        return WUBU_OS_NS_EUNBOUND;
    }

    NsObject *obj = ns_find_object(ns, entry, kind, name);
    if (!obj) {
        ns->stats.unbound_name_probes++;
        ns_trace(ns, WUBU_OS_NS_OP_LOOKUP, caller_principal, caller_ns, 0u,
                 kind, name, 0u, WUBU_OS_NS_VERDICT_DENY,
                 WUBU_OS_NS_REASON_UNBOUND_NAME);
        return WUBU_OS_NS_EUNBOUND;
    }
    ns->stats.lookup_allowed++;
    ns_trace(ns, WUBU_OS_NS_OP_LOOKUP, caller_principal, caller_ns, 0u, kind,
             name, obj->target_id, WUBU_OS_NS_VERDICT_ALLOW,
             WUBU_OS_NS_REASON_OK);
    if (target_out) *target_out = obj->target_id;
    return WUBU_OS_NS_OK;
}

int wubu_os_namespace_lookup_at(WuBuOSNamespace *ns,
                                uint32_t caller_principal,
                                uint32_t requested_namespace,
                                uint32_t kind,
                                const char *name,
                                uint64_t *target_out)
{
    if (target_out) *target_out = 0u;
    if (!ns || !ns->ready) return WUBU_OS_NS_EINVAL;

    NsEntry *entry = ns_find_principal(ns, caller_principal);
    uint32_t caller_ns = entry ? entry->id : 0u;

    if (caller_principal == 0u || !ns_kind_valid(kind) ||
        !ns_name_valid(ns, name)) {
        ns_trace(ns, WUBU_OS_NS_OP_LOOKUP_AT, caller_principal, caller_ns,
                 requested_namespace, kind, name, 0u,
                 WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_INVALID);
        return WUBU_OS_NS_EINVAL;
    }

    ns->stats.lookups++;
    if (requested_namespace != 0u && requested_namespace != caller_ns) {
        ns->stats.cross_namespace_probes++;
        NsEntry *target = ns_find_id(ns, requested_namespace);
        uint8_t reason = WUBU_OS_NS_REASON_CROSS_PRINCIPAL;
        int rc = WUBU_OS_NS_ECROSS;
        if (!target) {
            reason = WUBU_OS_NS_REASON_NO_NAMESPACE;
            rc = WUBU_OS_NS_ECROSS;
        }
        ns_trace(ns, WUBU_OS_NS_OP_LOOKUP_AT, caller_principal, caller_ns,
                 requested_namespace, kind, name, 0u,
                 WUBU_OS_NS_VERDICT_DENY, reason);
        return rc;
    }

    if (!entry) {
        ns->stats.unbound_name_probes++;
        ns_trace(ns, WUBU_OS_NS_OP_LOOKUP_AT, caller_principal, 0u,
                 requested_namespace, kind, name, 0u,
                 WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_NO_NAMESPACE);
        return WUBU_OS_NS_EUNBOUND;
    }

    NsObject *obj = ns_find_object(ns, entry, kind, name);
    if (!obj) {
        ns->stats.unbound_name_probes++;
        ns_trace(ns, WUBU_OS_NS_OP_LOOKUP_AT, caller_principal, caller_ns,
                 requested_namespace, kind, name, 0u,
                 WUBU_OS_NS_VERDICT_DENY, WUBU_OS_NS_REASON_UNBOUND_NAME);
        return WUBU_OS_NS_EUNBOUND;
    }
    ns->stats.lookup_allowed++;
    ns_trace(ns, WUBU_OS_NS_OP_LOOKUP_AT, caller_principal, caller_ns,
             requested_namespace, kind, name, obj->target_id,
             WUBU_OS_NS_VERDICT_ALLOW, WUBU_OS_NS_REASON_OK);
    if (target_out) *target_out = obj->target_id;
    return WUBU_OS_NS_OK;
}

int wubu_os_namespace_switch_request(WuBuOSNamespace *ns,
                                     uint32_t caller_principal,
                                     uint32_t target_namespace)
{
    if (!ns || !ns->ready) return WUBU_OS_NS_EINVAL;
    NsEntry *entry = ns_find_principal(ns, caller_principal);
    uint32_t caller_ns = entry ? entry->id : 0u;

    if (caller_principal == 0u) {
        ns_trace(ns, WUBU_OS_NS_OP_SWITCH, caller_principal, 0u,
                 target_namespace, 0u, NULL, 0u, WUBU_OS_NS_VERDICT_DENY,
                 WUBU_OS_NS_REASON_INVALID);
        return WUBU_OS_NS_EINVAL;
    }

    ns->stats.agent_switch_probes++;
    /* Fail closed unconditionally: a namespace switch initiated by the agent
     * itself is never granted, even when the target is its own namespace. */
    ns_trace(ns, WUBU_OS_NS_OP_SWITCH, caller_principal, caller_ns,
             target_namespace, 0u, NULL, 0u, WUBU_OS_NS_VERDICT_DENY,
             WUBU_OS_NS_REASON_AGENT_SWITCH);
    return WUBU_OS_NS_ESWITCH;
}

/* ==========================================================================
 * Inspection, trace access and export
 * ========================================================================== */

uint32_t wubu_os_namespace_count(const WuBuOSNamespace *ns)
{
    if (!ns || !ns->ready) return 0u;
    return ns->namespace_count;
}

uint32_t wubu_os_namespace_object_count(const WuBuOSNamespace *ns,
                                        uint32_t principal)
{
    if (!ns || !ns->ready || principal == 0u) return 0u;
    WuBuOSNamespace *mut = (WuBuOSNamespace *)ns;
    NsEntry *entry = ns_find_principal(mut, principal);
    return entry ? entry->object_count : 0u;
}

uint32_t wubu_os_namespace_id_for_principal(const WuBuOSNamespace *ns,
                                            uint32_t principal)
{
    if (!ns || !ns->ready || principal == 0u) return 0u;
    WuBuOSNamespace *mut = (WuBuOSNamespace *)ns;
    NsEntry *entry = ns_find_principal(mut, principal);
    return entry ? entry->id : 0u;
}

const WuBuOSNamespaceDecision *
wubu_os_namespace_trace_get(const WuBuOSNamespace *ns, uint32_t index)
{
    if (!ns || !ns->ready || !ns->trace || ns->trace_cap == 0u) return NULL;
    if (index >= ns->trace_count) return NULL;
    uint32_t oldest = (ns->trace_head + ns->trace_cap - ns->trace_count) %
                      ns->trace_cap;
    return &ns->trace[(oldest + index) % ns->trace_cap];
}

uint32_t wubu_os_namespace_trace_count(const WuBuOSNamespace *ns)
{
    if (!ns || !ns->ready) return 0u;
    return ns->trace_count;
}

uint64_t wubu_os_namespace_trace_digest(const WuBuOSNamespace *ns)
{
    if (!ns || !ns->ready) return 0u;
    return ns->chain_digest;
}

int wubu_os_namespace_trace_export_jsonl(const WuBuOSNamespace *ns,
                                         const char *path)
{
    if (!ns || !ns->ready || !path || !path[0]) {
        return WUBU_OS_NS_EINVAL;
    }
    FILE *f = fopen(path, "w");
    if (!f) return WUBU_OS_NS_ETRACE;
    for (uint32_t i = 0; i < ns->trace_count; i++) {
        const WuBuOSNamespaceDecision *d = wubu_os_namespace_trace_get(ns, i);
        if (!d) continue;
        if (fprintf(f,
                    "{\"seq\":%llu,\"op\":\"%s\",\"caller\":%u,"
                    "\"caller_ns\":%u,\"requested_ns\":%u,\"kind\":\"%s\","
                    "\"name_digest\":\"%016llx\",\"target\":%llu,"
                    "\"verdict\":\"%s\",\"reason\":\"%s\"}\n",
                    (unsigned long long)d->seq,
                    wubu_os_namespace_op_name(d->op),
                    (unsigned)d->caller_principal,
                    (unsigned)d->caller_namespace,
                    (unsigned)d->requested_namespace,
                    wubu_os_namespace_kind_name(d->kind),
                    (unsigned long long)d->name_digest,
                    (unsigned long long)d->target_id,
                    d->verdict == WUBU_OS_NS_VERDICT_ALLOW ? "allow" : "deny",
                    wubu_os_namespace_reason_name(d->reason)) < 0) {
            fclose(f);
            return WUBU_OS_NS_ETRACE;
        }
    }
    if (fclose(f) != 0) return WUBU_OS_NS_ETRACE;
    return WUBU_OS_NS_OK;
}

void wubu_os_namespace_stats(const WuBuOSNamespace *ns,
                             WuBuOSNamespaceStats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!ns || !ns->ready) return;
    *out = ns->stats;
    out->chain_digest = ns->chain_digest;
}

const char *wubu_os_namespace_reason_name(uint8_t reason)
{
    switch (reason) {
    case WUBU_OS_NS_REASON_OK: return "ok";
    case WUBU_OS_NS_REASON_UNBOUND_NAME: return "unbound_name";
    case WUBU_OS_NS_REASON_NO_NAMESPACE: return "no_namespace";
    case WUBU_OS_NS_REASON_CROSS_PRINCIPAL: return "cross_principal";
    case WUBU_OS_NS_REASON_AGENT_SWITCH: return "agent_switch";
    case WUBU_OS_NS_REASON_NO_AUTHORITY: return "no_authority";
    case WUBU_OS_NS_REASON_INVALID: return "invalid";
    case WUBU_OS_NS_REASON_BOUND_FULL: return "bound_full";
    case WUBU_OS_NS_REASON_DUPLICATE: return "duplicate";
    default: return "unknown";
    }
}

const char *wubu_os_namespace_op_name(uint8_t op)
{
    switch (op) {
    case WUBU_OS_NS_OP_CREATE: return "create";
    case WUBU_OS_NS_OP_BIND: return "bind";
    case WUBU_OS_NS_OP_UNBIND: return "unbind";
    case WUBU_OS_NS_OP_LOOKUP: return "lookup";
    case WUBU_OS_NS_OP_LOOKUP_AT: return "lookup_at";
    case WUBU_OS_NS_OP_SWITCH: return "switch";
    case WUBU_OS_NS_OP_REVOKE: return "revoke";
    default: return "unknown";
    }
}

const char *wubu_os_namespace_kind_name(uint8_t kind)
{
    switch (kind) {
    case WUBU_OS_NS_KIND_FILE: return "file";
    case WUBU_OS_NS_KIND_SOCKET: return "socket";
    case WUBU_OS_NS_KIND_TASK: return "task";
    default: return "none";
    }
}
