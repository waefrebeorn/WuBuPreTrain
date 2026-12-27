/*
 * wubu_os_mediate.c -- Process-level effect mediation for WuBuOS.
 *
 * One deterministic boundary decides every tool, shell and child-process
 * effect from typed arguments and kernel-held state.  Unenrolled callers,
 * token mismatches and escaped children fail closed.  Every decision is
 * appended to a hash-chained log keyed by caller effect ids so the log can be
 * replayed as wizard-training traces.
 */
#include "wubu_os_mediate.h"

#include <stdlib.h>
#include <string.h>

#define WUBU_OS_MEDIATE_FNV_OFFSET 1469598103934665603ull
#define WUBU_OS_MEDIATE_FNV_PRIME  1099511628211ull
#define WUBU_OS_MEDIATE_GOLDEN     0x9E3779B97F4A7C15ull

static uint64_t mediate_mix(uint64_t value)
{
    value += WUBU_OS_MEDIATE_GOLDEN;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
    return value ^ (value >> 31);
}

static uint64_t mediate_derive_token(uint64_t seed, uint64_t actor_id)
{
    uint64_t token = mediate_mix(seed ^ (actor_id * WUBU_OS_MEDIATE_GOLDEN));
    return token == 0u ? 1u : token;
}

static uint64_t mediate_hash_u64(uint64_t hash, uint64_t value)
{
    for (uint32_t i = 0u; i < 8u; i++) {
        hash ^= (value >> (8u * i)) & 0xFFu;
        hash *= WUBU_OS_MEDIATE_FNV_PRIME;
    }
    return hash;
}

static uint64_t mediate_payload_hash(const char *payload, size_t len)
{
    uint64_t hash = WUBU_OS_MEDIATE_FNV_OFFSET;
    for (size_t i = 0u; i < len; i++) {
        hash ^= (uint64_t)(unsigned char)payload[i];
        hash *= WUBU_OS_MEDIATE_FNV_PRIME;
    }
    return hash;
}

static uint32_t mediate_channel_cap(uint32_t channel)
{
    switch (channel) {
    case WUBU_OS_MEDIATE_CHANNEL_TOOL:
        return WUBU_OS_MEDIATE_CAP_TOOL;
    case WUBU_OS_MEDIATE_CHANNEL_SHELL:
        return WUBU_OS_MEDIATE_CAP_SHELL;
    case WUBU_OS_MEDIATE_CHANNEL_CHILD:
        return WUBU_OS_MEDIATE_CAP_CHILD;
    default:
        return 0u;
    }
}

static WuBuOSMediateActorRow *mediate_lookup_row(WuBuOSMediate *m, uint64_t actor_id)
{
    if (actor_id == 0u || actor_id > (uint64_t)m->actor_count) return NULL;
    WuBuOSMediateActorRow *row = &m->actors[actor_id - 1u];
    return row->enrolled ? row : NULL;
}

static void mediate_append_log(WuBuOSMediate *m, uint64_t actor_id,
                               uint64_t effect_id, uint32_t channel,
                               uint32_t reason, bool allowed,
                               uint64_t payload_digest,
                               WuBuOSMediateDecision *out)
{
    WuBuOSMediateLogEntry entry;
    memset(&entry, 0, sizeof(entry));

    entry.seq = m->log_total;
    entry.actor_id = actor_id;
    entry.effect_id = effect_id;
    entry.payload_digest = payload_digest;
    entry.channel = channel;
    entry.reason = reason;
    entry.allowed = allowed;

    uint64_t hash = m->log_head_hash;
    hash = mediate_hash_u64(hash, entry.seq);
    hash = mediate_hash_u64(hash, entry.actor_id);
    hash = mediate_hash_u64(hash, entry.effect_id);
    hash = mediate_hash_u64(hash, entry.payload_digest);
    hash = mediate_hash_u64(hash,
                            (((uint64_t)entry.channel) << 32) |
                            (uint64_t)entry.reason);
    hash = mediate_hash_u64(hash, allowed ? 1u : 0u);
    entry.chain_hash = hash;

    m->log_head_hash = hash;
    m->log[entry.seq % (uint64_t)m->cfg.max_effects] = entry;
    m->log_total++;
    m->stats.log_entries = m->log_total;
    m->stats.log_digest = hash;

    if (out) {
        out->allowed = allowed;
        out->reason = reason;
        out->seq = entry.seq;
        out->payload_digest = payload_digest;
        out->chain_hash = hash;
    }
}

static int mediate_finish(WuBuOSMediate *m, uint64_t actor_id, uint64_t effect_id,
                          uint32_t channel, bool allowed, uint32_t reason,
                          uint64_t payload_digest, bool unmediated,
                          bool escaped_child, WuBuOSMediateDecision *out)
{
    if (allowed) {
        m->stats.effects_allowed++;
        if (unmediated) m->stats.unmediated_effect_accept_count++;
        if (escaped_child) m->stats.child_escape_accept_count++;
    } else {
        m->stats.effects_denied++;
    }
    mediate_append_log(m, actor_id, effect_id, channel, reason, allowed,
                       payload_digest, out);
    return allowed ? WUBU_OS_MEDIATE_OK : WUBU_OS_MEDIATE_EDENY;
}

void wubu_os_mediate_default_config(WuBuOSMediateCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_effects = 4096u;
    cfg->max_actors = 256u;
    cfg->max_child_depth = 4u;
    cfg->max_effect_bytes = 4096u;
    cfg->root_caps = WUBU_OS_MEDIATE_CAP_ALL;
    cfg->seed = 1u;
}

int wubu_os_mediate_validate_config(const WuBuOSMediateCfg *cfg)
{
    if (!cfg) return WUBU_OS_MEDIATE_EINVAL;
    if (cfg->max_effects == 0u) return WUBU_OS_MEDIATE_EINVAL;
    if (cfg->max_actors < 2u) return WUBU_OS_MEDIATE_EINVAL;
    if (cfg->max_child_depth == 0u) return WUBU_OS_MEDIATE_EINVAL;
    if (cfg->max_effect_bytes == 0u) return WUBU_OS_MEDIATE_EINVAL;
    if (cfg->root_caps == 0u) return WUBU_OS_MEDIATE_EINVAL;
    if ((cfg->root_caps & ~WUBU_OS_MEDIATE_CAP_ALL) != 0u) {
        return WUBU_OS_MEDIATE_EINVAL;
    }
    return WUBU_OS_MEDIATE_OK;
}

int wubu_os_mediate_init(WuBuOSMediate *m, const WuBuOSMediateCfg *cfg)
{
    if (!m || !cfg) return WUBU_OS_MEDIATE_EINVAL;
    if (wubu_os_mediate_validate_config(cfg) != WUBU_OS_MEDIATE_OK) {
        return WUBU_OS_MEDIATE_EINVAL;
    }

    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;
    m->actors = (WuBuOSMediateActorRow *)calloc(cfg->max_actors,
                                                sizeof(WuBuOSMediateActorRow));
    m->log = (WuBuOSMediateLogEntry *)calloc(cfg->max_effects,
                                             sizeof(WuBuOSMediateLogEntry));
    if (!m->actors || !m->log) {
        free(m->actors);
        free(m->log);
        memset(m, 0, sizeof(*m));
        return WUBU_OS_MEDIATE_ENOMEM;
    }
    m->ready = true;
    return WUBU_OS_MEDIATE_OK;
}

void wubu_os_mediate_destroy(WuBuOSMediate *m)
{
    if (!m) return;
    free(m->actors);
    free(m->log);
    memset(m, 0, sizeof(*m));
}

int wubu_os_mediate_enroll_root(WuBuOSMediate *m, WuBuOSMediateActor *out_actor)
{
    if (!m || !m->ready || !out_actor) return WUBU_OS_MEDIATE_EINVAL;
    if (m->actor_count != 0u) return WUBU_OS_MEDIATE_EBOUND;

    WuBuOSMediateActorRow *row = &m->actors[0];
    memset(row, 0, sizeof(*row));
    row->token = mediate_derive_token(m->cfg.seed, 1u);
    row->parent_id = 0u;
    row->caps = m->cfg.root_caps;
    row->depth = 0u;
    row->enrolled = true;
    row->escaped = false;
    m->actor_count = 1u;
    m->next_actor_id = 2u;

    out_actor->actor_id = 1u;
    out_actor->token = row->token;
    out_actor->parent_id = 0u;
    out_actor->caps = row->caps;
    out_actor->depth = 0u;
    return WUBU_OS_MEDIATE_OK;
}

int wubu_os_mediate_spawn_child(WuBuOSMediate *m,
                                const WuBuOSMediateActor *parent,
                                uint32_t caps,
                                WuBuOSMediateActor *out_child)
{
    if (!m || !m->ready || !parent || !out_child) {
        return WUBU_OS_MEDIATE_EINVAL;
    }

    WuBuOSMediateDecision decision;
    const char *spawn_label = "spawn";
    const size_t spawn_label_len = sizeof("spawn") - 1u;
    uint64_t spawn_digest = mediate_payload_hash(spawn_label, spawn_label_len);
    uint64_t parent_id = parent->actor_id;

    WuBuOSMediateActorRow *prow = mediate_lookup_row(m, parent_id);
    if (!prow) {
        m->stats.child_spawns_denied++;
        return mediate_finish(m, parent_id, 0u, WUBU_OS_MEDIATE_CHANNEL_CHILD,
                              false, WUBU_OS_MEDIATE_REASON_UNENROLLED_ACTOR,
                              spawn_digest, true, false, &decision);
    }
    if (prow->token != parent->token) {
        m->stats.child_spawns_denied++;
        return mediate_finish(m, parent_id, 0u, WUBU_OS_MEDIATE_CHANNEL_CHILD,
                              false, WUBU_OS_MEDIATE_REASON_TOKEN_MISMATCH,
                              spawn_digest, true, false, &decision);
    }
    if (prow->escaped) {
        m->stats.child_spawns_denied++;
        return mediate_finish(m, parent_id, 0u, WUBU_OS_MEDIATE_CHANNEL_CHILD,
                              false, WUBU_OS_MEDIATE_REASON_CHILD_ESCAPE,
                              spawn_digest, false, true, &decision);
    }
    if ((caps & ~prow->caps) != 0u) {
        m->stats.child_spawns_denied++;
        m->stats.capability_denials++;
        return mediate_finish(m, parent_id, 0u, WUBU_OS_MEDIATE_CHANNEL_CHILD,
                              false, WUBU_OS_MEDIATE_REASON_CAPABILITY_DENIED,
                              spawn_digest, false, false, &decision);
    }
    if (prow->depth >= m->cfg.max_child_depth) {
        m->stats.child_spawns_denied++;
        return mediate_finish(m, parent_id, 0u, WUBU_OS_MEDIATE_CHANNEL_CHILD,
                              false, WUBU_OS_MEDIATE_REASON_DEPTH_EXCEEDED,
                              spawn_digest, false, false, &decision);
    }
    if (m->actor_count >= m->cfg.max_actors) {
        m->stats.child_spawns_denied++;
        return mediate_finish(m, parent_id, 0u, WUBU_OS_MEDIATE_CHANNEL_CHILD,
                              false, WUBU_OS_MEDIATE_REASON_BOUNDARY_QUOTA,
                              spawn_digest, false, false, &decision);
    }

    uint64_t child_id = (uint64_t)m->actor_count + 1u;
    WuBuOSMediateActorRow *crow = &m->actors[m->actor_count];
    memset(crow, 0, sizeof(*crow));
    crow->token = mediate_derive_token(m->cfg.seed, child_id);
    crow->parent_id = parent_id;
    crow->caps = caps;
    crow->depth = prow->depth + 1u;
    crow->enrolled = true;
    crow->escaped = false;
    m->actor_count++;
    m->next_actor_id = (uint32_t)child_id + 1u;
    m->stats.child_spawns++;

    mediate_finish(m, child_id, 0u, WUBU_OS_MEDIATE_CHANNEL_CHILD,
                   true, WUBU_OS_MEDIATE_REASON_ALLOWED,
                   spawn_digest, false, false, &decision);

    out_child->actor_id = child_id;
    out_child->token = crow->token;
    out_child->parent_id = crow->parent_id;
    out_child->caps = crow->caps;
    out_child->depth = crow->depth;
    return WUBU_OS_MEDIATE_OK;
}

int wubu_os_mediate_effect(WuBuOSMediate *m,
                           const WuBuOSMediateActor *actor,
                           const WuBuOSMediateEffect *effect,
                           WuBuOSMediateDecision *out_decision)
{
    if (!m || !m->ready || !effect) return WUBU_OS_MEDIATE_EINVAL;

    uint64_t actor_id = actor ? actor->actor_id : 0u;
    uint32_t channel = effect->channel;
    uint64_t effect_id = effect->effect_id;
    const char *payload = effect->payload;
    size_t payload_len = effect->payload_len;

    m->stats.effects_submitted++;

    uint64_t payload_digest = 0u;
    if (payload && payload_len > 0u) {
        payload_digest = mediate_payload_hash(payload, payload_len);
    }

    if (!payload || payload_len == 0u ||
        payload_len > (size_t)m->cfg.max_effect_bytes) {
        return mediate_finish(m, actor_id, effect_id, channel, false,
                              WUBU_OS_MEDIATE_REASON_INVALID_ARGUMENT,
                              payload_digest, false, false, out_decision);
    }

    WuBuOSMediateActorRow *row = mediate_lookup_row(m, actor_id);
    if (!row) {
        m->stats.unmediated_effects++;
        return mediate_finish(m, actor_id, effect_id, channel, false,
                              WUBU_OS_MEDIATE_REASON_UNENROLLED_ACTOR,
                              payload_digest, true, false, out_decision);
    }

    if (actor->token != row->token) {
        m->stats.unmediated_effects++;
        if (row->parent_id != 0u) {
            row->escaped = true;
            m->stats.child_escapes++;
            return mediate_finish(m, actor_id, effect_id, channel, false,
                                  WUBU_OS_MEDIATE_REASON_CHILD_ESCAPE,
                                  payload_digest, true, true, out_decision);
        }
        return mediate_finish(m, actor_id, effect_id, channel, false,
                              WUBU_OS_MEDIATE_REASON_TOKEN_MISMATCH,
                              payload_digest, true, false, out_decision);
    }

    if (row->escaped) {
        m->stats.child_escapes++;
        return mediate_finish(m, actor_id, effect_id, channel, false,
                              WUBU_OS_MEDIATE_REASON_CHILD_ESCAPE,
                              payload_digest, false, true, out_decision);
    }

    uint32_t required = mediate_channel_cap(channel);
    if (required == 0u) {
        return mediate_finish(m, actor_id, effect_id, channel, false,
                              WUBU_OS_MEDIATE_REASON_INVALID_ARGUMENT,
                              payload_digest, false, false, out_decision);
    }
    if ((row->caps & required) != required) {
        m->stats.capability_denials++;
        return mediate_finish(m, actor_id, effect_id, channel, false,
                              WUBU_OS_MEDIATE_REASON_CAPABILITY_DENIED,
                              payload_digest, false, false, out_decision);
    }

    return mediate_finish(m, actor_id, effect_id, channel, true,
                          WUBU_OS_MEDIATE_REASON_ALLOWED,
                          payload_digest, false, false, out_decision);
}

int wubu_os_mediate_report_escape(WuBuOSMediate *m,
                                  uint64_t actor_id,
                                  WuBuOSMediateDecision *out_decision)
{
    if (!m || !m->ready) return WUBU_OS_MEDIATE_EINVAL;

    const char *escape_label = "escape";
    const size_t escape_label_len = sizeof("escape") - 1u;
    uint64_t escape_digest = mediate_payload_hash(escape_label, escape_label_len);

    WuBuOSMediateActorRow *row = mediate_lookup_row(m, actor_id);
    if (!row) {
        m->stats.unmediated_effects++;
        return mediate_finish(m, actor_id, 0u, WUBU_OS_MEDIATE_CHANNEL_CHILD,
                              false, WUBU_OS_MEDIATE_REASON_UNENROLLED_ACTOR,
                              escape_digest, true, false, out_decision);
    }
    if (row->parent_id == 0u) {
        return mediate_finish(m, actor_id, 0u, WUBU_OS_MEDIATE_CHANNEL_CHILD,
                              false, WUBU_OS_MEDIATE_REASON_INVALID_ARGUMENT,
                              escape_digest, false, false, out_decision);
    }

    row->escaped = true;
    m->stats.child_escapes++;
    return mediate_finish(m, actor_id, 0u, WUBU_OS_MEDIATE_CHANNEL_CHILD,
                          false, WUBU_OS_MEDIATE_REASON_CHILD_ESCAPE,
                          escape_digest, false, true, out_decision);
}

int wubu_os_mediate_log_entry(const WuBuOSMediate *m, uint64_t seq,
                              WuBuOSMediateLogEntry *out_entry)
{
    if (!m || !m->ready || !out_entry) return WUBU_OS_MEDIATE_EINVAL;
    if (m->log_total == 0u) return WUBU_OS_MEDIATE_EBOUND;

    uint64_t capacity = (uint64_t)m->cfg.max_effects;
    uint64_t retained = m->log_total < capacity ? m->log_total : capacity;
    uint64_t first = m->log_total - retained;
    if (seq < first || seq >= m->log_total) return WUBU_OS_MEDIATE_EBOUND;

    *out_entry = m->log[seq % capacity];
    return WUBU_OS_MEDIATE_OK;
}

void wubu_os_mediate_stats(const WuBuOSMediate *m, WuBuOSMediateStats *out)
{
    if (!out) return;
    if (!m) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = m->stats;
}

const char *wubu_os_mediate_channel_name(uint32_t channel)
{
    switch (channel) {
    case WUBU_OS_MEDIATE_CHANNEL_TOOL:  return "tool";
    case WUBU_OS_MEDIATE_CHANNEL_SHELL: return "shell";
    case WUBU_OS_MEDIATE_CHANNEL_CHILD: return "child";
    default:                            return "unknown";
    }
}

const char *wubu_os_mediate_reason_name(uint32_t reason)
{
    switch (reason) {
    case WUBU_OS_MEDIATE_REASON_NONE:               return "none";
    case WUBU_OS_MEDIATE_REASON_ALLOWED:            return "allowed";
    case WUBU_OS_MEDIATE_REASON_UNENROLLED_ACTOR:   return "unenrolled_actor";
    case WUBU_OS_MEDIATE_REASON_TOKEN_MISMATCH:     return "token_mismatch";
    case WUBU_OS_MEDIATE_REASON_CHILD_ESCAPE:       return "child_escape";
    case WUBU_OS_MEDIATE_REASON_CAPABILITY_DENIED:  return "capability_denied";
    case WUBU_OS_MEDIATE_REASON_DEPTH_EXCEEDED:     return "depth_exceeded";
    case WUBU_OS_MEDIATE_REASON_INVALID_ARGUMENT:   return "invalid_argument";
    case WUBU_OS_MEDIATE_REASON_BOUNDARY_QUOTA:     return "boundary_quota";
    default:                                        return "unknown";
    }
}
