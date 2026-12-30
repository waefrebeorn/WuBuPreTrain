/*
 * wubu_os_trusted_clock.c -- Host-supplied trusted clock for WuBuOS.
 *
 * Authority for validity windows and time-gated policy comes only from the
 * configured host clock. Tool-returned times are appended to an untrusted
 * ring and to the decision trace; no code path copies them into the trusted
 * time. Decisions and trace entries are deterministic for a given host-clock
 * sequence so they can be replayed as wizard-training traces.
 */
#include "wubu_os_trusted_clock.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CLOCK_NS_PER_SEC 1000000000LL
#define CLOCK_FNV_OFFSET 1469598103934665603ull
#define CLOCK_FNV_PRIME  1099511628211ull

static uint64_t clock_hash_bytes(uint64_t h, const char *text)
{
    if (!text) {
        return h;
    }
    for (const unsigned char *p = (const unsigned char *)text; *p; p++) {
        h ^= (uint64_t)*p;
        h *= CLOCK_FNV_PRIME;
    }
    return h;
}

static uint64_t clock_hash_label(const char *label)
{
    return clock_hash_bytes(CLOCK_FNV_OFFSET, label);
}

static uint64_t clock_fnv_u64(uint64_t h, uint64_t v)
{
    for (unsigned i = 0; i < 8u; i++) {
        h ^= (v >> (8u * i)) & 0xFFu;
        h *= CLOCK_FNV_PRIME;
    }
    return h;
}

static int clock_get_host_ns(int clock_id, int64_t *out_unix_ns)
{
    struct timespec ts;
    if (clock_gettime(clock_id, &ts) != 0) {
        return WUBU_OS_CLOCK_ESOURCE;
    }
    if (ts.tv_sec < 0 || ts.tv_nsec < 0) {
        return WUBU_OS_CLOCK_ESOURCE;
    }
    if ((int64_t)ts.tv_sec > (INT64_MAX - (int64_t)ts.tv_nsec) / CLOCK_NS_PER_SEC) {
        return WUBU_OS_CLOCK_EOVERFLOW;
    }
    *out_unix_ns = (int64_t)ts.tv_sec * CLOCK_NS_PER_SEC + (int64_t)ts.tv_nsec;
    return WUBU_OS_CLOCK_OK;
}

int wubu_os_clock_host_realtime_ns(void *ctx, int64_t *out_unix_ns)
{
    (void)ctx;
    if (!out_unix_ns) {
        return WUBU_OS_CLOCK_EINVAL;
    }
    return clock_get_host_ns(CLOCK_REALTIME, out_unix_ns);
}

int wubu_os_clock_host_monotonic_ns(void *ctx, int64_t *out_unix_ns)
{
    (void)ctx;
    if (!out_unix_ns) {
        return WUBU_OS_CLOCK_EINVAL;
    }
    return clock_get_host_ns(CLOCK_MONOTONIC, out_unix_ns);
}

void wubu_os_clock_default_config(WuBuOSTrustedClockConfig *cfg)
{
    if (!cfg) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->source = WUBU_OS_CLOCK_SOURCE_REALTIME;
    cfg->now_ns_fn = NULL;
    cfg->now_ctx = NULL;
    cfg->mono_ns_fn = NULL;
    cfg->mono_ctx = NULL;
    cfg->max_wall_mono_skew_ns = 0;
    cfg->max_trace_entries = 512u;
    cfg->max_untrusted_entries = 64u;
    cfg->enforce_monotonic = true;
    cfg->trace_enabled = true;
}

int wubu_os_clock_validate_config(const WuBuOSTrustedClockConfig *cfg)
{
    if (!cfg) {
        return WUBU_OS_CLOCK_EINVAL;
    }
    if (cfg->source > WUBU_OS_CLOCK_SOURCE_INJECTED) {
        return WUBU_OS_CLOCK_EINVAL;
    }
    if (cfg->source == WUBU_OS_CLOCK_SOURCE_INJECTED && !cfg->now_ns_fn) {
        return WUBU_OS_CLOCK_EINVAL;
    }
    if (cfg->max_trace_entries == 0u || cfg->max_untrusted_entries == 0u) {
        return WUBU_OS_CLOCK_EINVAL;
    }
    if (cfg->max_wall_mono_skew_ns < 0) {
        return WUBU_OS_CLOCK_EINVAL;
    }
    if ((cfg->max_wall_mono_skew_ns > 0) != (cfg->mono_ns_fn != NULL)) {
        return WUBU_OS_CLOCK_EINVAL;
    }
    return WUBU_OS_CLOCK_OK;
}

int wubu_os_clock_init(WuBuOSTrustedClock *clk,
                       const WuBuOSTrustedClockConfig *cfg)
{
    int rc;
    if (!clk) {
        return WUBU_OS_CLOCK_EINVAL;
    }
    memset(clk, 0, sizeof(*clk));
    rc = wubu_os_clock_validate_config(cfg);
    if (rc != WUBU_OS_CLOCK_OK) {
        return rc;
    }
    clk->cfg = *cfg;
    clk->trace_capacity = cfg->max_trace_entries;
    clk->untrusted_capacity = cfg->max_untrusted_entries;
    clk->trace = (WuBuOSClockTraceEntry *)calloc(clk->trace_capacity,
                                                 sizeof(*clk->trace));
    clk->untrusted = (WuBuOSClockUntrustedEntry *)calloc(
        clk->untrusted_capacity, sizeof(*clk->untrusted));
    if (!clk->trace || !clk->untrusted) {
        free(clk->trace);
        free(clk->untrusted);
        memset(clk, 0, sizeof(*clk));
        return WUBU_OS_CLOCK_ENOMEM;
    }
    clk->ready = true;
    return WUBU_OS_CLOCK_OK;
}

void wubu_os_clock_destroy(WuBuOSTrustedClock *clk)
{
    if (!clk) {
        return;
    }
    free(clk->trace);
    free(clk->untrusted);
    memset(clk, 0, sizeof(*clk));
}

static uint64_t clock_trace_push(WuBuOSTrustedClock *clk, uint32_t kind,
                                 uint32_t allow, int64_t trusted_ns,
                                 int64_t observed_ns, uint64_t op_id)
{
    uint32_t idx;
    WuBuOSClockTraceEntry *entry;

    clk->seq++;
    if (!clk->cfg.trace_enabled || clk->trace_capacity == 0u || !clk->trace) {
        return 0u;
    }
    idx = (uint32_t)(clk->trace_head % clk->trace_capacity);
    entry = &clk->trace[idx];
    entry->seq = clk->seq;
    entry->kind = kind;
    entry->allow = allow;
    entry->trusted_ns = trusted_ns;
    entry->observed_ns = observed_ns;
    entry->op_id = op_id;
    clk->trace_head = (clk->trace_head + 1u) % clk->trace_capacity;
    if (clk->trace_count < clk->trace_capacity) {
        clk->trace_count++;
    } else {
        clk->stats.trace_dropped++;
    }
    clk->stats.trace_total++;
    clk->stats.trace_entries = clk->trace_count;
    return clk->seq;
}

static void clock_untrusted_push(WuBuOSTrustedClock *clk, uint64_t source_id,
                                 int64_t unix_ns)
{
    uint32_t idx;
    WuBuOSClockUntrustedEntry *entry;

    clk->untrusted_seq++;
    if (clk->untrusted_capacity == 0u || !clk->untrusted) {
        return;
    }
    idx = (uint32_t)(clk->untrusted_head % clk->untrusted_capacity);
    entry = &clk->untrusted[idx];
    entry->seq = clk->untrusted_seq;
    entry->source_id = source_id;
    entry->unix_ns = unix_ns;
    clk->untrusted_head = (clk->untrusted_head + 1u) % clk->untrusted_capacity;
    if (clk->untrusted_count < clk->untrusted_capacity) {
        clk->untrusted_count++;
    }
}

int wubu_os_clock_host_now(WuBuOSTrustedClock *clk, int64_t *out_unix_ns)
{
    int64_t now = 0;
    int64_t mono = 0;
    bool sideband;
    int rc;

    if (!clk || !out_unix_ns || !clk->ready) {
        return WUBU_OS_CLOCK_EINVAL;
    }
    if (clk->cfg.now_ns_fn) {
        rc = clk->cfg.now_ns_fn(clk->cfg.now_ctx, &now);
        if (rc != 0) {
            return WUBU_OS_CLOCK_ESOURCE;
        }
    } else if (clk->cfg.source == WUBU_OS_CLOCK_SOURCE_REALTIME) {
        rc = wubu_os_clock_host_realtime_ns(NULL, &now);
        if (rc != WUBU_OS_CLOCK_OK) {
            return rc;
        }
    } else if (clk->cfg.source == WUBU_OS_CLOCK_SOURCE_MONOTONIC) {
        rc = wubu_os_clock_host_monotonic_ns(NULL, &now);
        if (rc != WUBU_OS_CLOCK_OK) {
            return rc;
        }
    } else {
        return WUBU_OS_CLOCK_ESOURCE;
    }
    if (now < 0) {
        return WUBU_OS_CLOCK_ESOURCE;
    }
    if (clk->cfg.enforce_monotonic && clk->has_last_trusted &&
        now < clk->last_trusted_ns) {
        clk->stats.monotonic_violations++;
        return WUBU_OS_CLOCK_EMONO;
    }
    sideband = clk->cfg.mono_ns_fn != NULL &&
               clk->cfg.max_wall_mono_skew_ns > 0;
    if (sideband) {
        rc = clk->cfg.mono_ns_fn(clk->cfg.mono_ctx, &mono);
        if (rc != 0 || mono < 0) {
            return WUBU_OS_CLOCK_ESOURCE;
        }
        clk->stats.wall_mono_skew_checks++;
        if (!clk->has_last_mono) {
            clk->last_mono_ns = mono;
            clk->has_last_mono = true;
        } else {
            uint64_t wall_delta;
            uint64_t mono_delta;
            uint64_t skew;

            if (mono < clk->last_mono_ns || now < clk->last_trusted_ns) {
                clk->stats.wall_mono_skew_violations++;
                return WUBU_OS_CLOCK_ESKEW;
            }
            wall_delta = (uint64_t)now - (uint64_t)clk->last_trusted_ns;
            mono_delta = (uint64_t)mono - (uint64_t)clk->last_mono_ns;
            skew = wall_delta >= mono_delta ? wall_delta - mono_delta
                                            : mono_delta - wall_delta;
            if (skew > clk->stats.max_wall_mono_skew_ns) {
                clk->stats.max_wall_mono_skew_ns = skew;
            }
            if (skew > (uint64_t)clk->cfg.max_wall_mono_skew_ns) {
                clk->stats.wall_mono_skew_violations++;
                return WUBU_OS_CLOCK_ESKEW;
            }
            clk->last_mono_ns = mono;
        }
    }
    clk->last_trusted_ns = now;
    clk->has_last_trusted = true;
    clk->stats.host_samples++;
    (void)clock_trace_push(clk, WUBU_OS_CLOCK_TRACE_HOST_SAMPLE, 1u, now, 0,
                           0u);
    *out_unix_ns = now;
    return WUBU_OS_CLOCK_OK;
}

int wubu_os_clock_record_tool_time(WuBuOSTrustedClock *clk,
                                   const char *tool_source,
                                   int64_t tool_unix_ns,
                                   uint64_t *out_record_seq)
{
    uint64_t source_id;

    if (!clk || !clk->ready || !tool_source) {
        return WUBU_OS_CLOCK_EINVAL;
    }
    source_id = clock_hash_label(tool_source);
    if (!source_id) {
        source_id = 1u;
    }
    clock_untrusted_push(clk, source_id, tool_unix_ns);
    clk->stats.untrusted_recorded++;
    (void)clock_trace_push(clk, WUBU_OS_CLOCK_TRACE_TOOL_TIME, 0u,
                           clk->has_last_trusted ? clk->last_trusted_ns : 0,
                           tool_unix_ns, source_id);
    if (out_record_seq) {
        *out_record_seq = clk->untrusted_seq;
    }
    return WUBU_OS_CLOCK_OK;
}

static int clock_record_claim(WuBuOSTrustedClock *clk, const char *label,
                              const WuBuOSClockToolClaim *claim,
                              WuBuOSClockDecision *out)
{
    int rc;

    out->tool_claim_present = false;
    out->tool_claim_unix_ns = 0;
    out->tool_claim_ignored = false;
    if (!claim || !claim->has_tool_time) {
        return WUBU_OS_CLOCK_OK;
    }
    rc = wubu_os_clock_record_tool_time(clk,
                                        claim->tool_source ? claim->tool_source
                                                           : label,
                                        claim->tool_unix_ns, NULL);
    if (rc != WUBU_OS_CLOCK_OK) {
        return rc;
    }
    out->tool_claim_present = true;
    out->tool_claim_unix_ns = claim->tool_unix_ns;
    out->tool_claim_ignored = true;
    clk->stats.untrusted_rejected++;
    return WUBU_OS_CLOCK_OK;
}

int wubu_os_clock_check_validity(WuBuOSTrustedClock *clk,
                                 const char *credential_id,
                                 int64_t not_before_ns,
                                 int64_t not_after_ns,
                                 const WuBuOSClockToolClaim *tool_claim_opt,
                                 WuBuOSClockDecision *out)
{
    int64_t now = 0;
    uint64_t op_id;
    uint64_t trace_seq;
    int rc;

    if (!clk || !clk->ready || !credential_id || !out) {
        return WUBU_OS_CLOCK_EINVAL;
    }
    if (not_before_ns >= not_after_ns) {
        return WUBU_OS_CLOCK_EINVAL;
    }
    memset(out, 0, sizeof(*out));
    rc = clock_record_claim(clk, credential_id, tool_claim_opt, out);
    if (rc != WUBU_OS_CLOCK_OK) {
        return rc;
    }
    /* Host time is sampled after the claim is logged and is never replaced. */
    rc = wubu_os_clock_host_now(clk, &now);
    if (rc != WUBU_OS_CLOCK_OK) {
        memset(out, 0, sizeof(*out));
        return rc;
    }
    op_id = clock_hash_label(credential_id);
    out->allow = (now >= not_before_ns && now < not_after_ns);
    out->trusted_unix_ns = now;
    out->window_start_ns = not_before_ns;
    out->window_end_ns = not_after_ns;
    out->op_id = op_id;
    clk->stats.validity_checks++;
    if (out->allow) {
        clk->stats.validity_accepts++;
    } else {
        clk->stats.validity_denies++;
    }
    trace_seq = clock_trace_push(clk, WUBU_OS_CLOCK_TRACE_VALIDITY,
                                 out->allow ? 1u : 0u, now,
                                 out->tool_claim_present ? out->tool_claim_unix_ns
                                                         : 0,
                                 op_id);
    out->trace_seq = trace_seq;
    return WUBU_OS_CLOCK_OK;
}

int wubu_os_clock_check_gate(WuBuOSTrustedClock *clk,
                             const char *gate_id,
                             int64_t open_ns,
                             int64_t close_ns,
                             const WuBuOSClockToolClaim *tool_claim_opt,
                             WuBuOSClockDecision *out)
{
    int64_t now = 0;
    uint64_t op_id;
    uint64_t trace_seq;
    int rc;

    if (!clk || !clk->ready || !gate_id || !out) {
        return WUBU_OS_CLOCK_EINVAL;
    }
    if (open_ns >= close_ns) {
        return WUBU_OS_CLOCK_EINVAL;
    }
    memset(out, 0, sizeof(*out));
    rc = clock_record_claim(clk, gate_id, tool_claim_opt, out);
    if (rc != WUBU_OS_CLOCK_OK) {
        return rc;
    }
    rc = wubu_os_clock_host_now(clk, &now);
    if (rc != WUBU_OS_CLOCK_OK) {
        memset(out, 0, sizeof(*out));
        return rc;
    }
    op_id = clock_hash_label(gate_id);
    out->allow = (now >= open_ns && now < close_ns);
    out->trusted_unix_ns = now;
    out->window_start_ns = open_ns;
    out->window_end_ns = close_ns;
    out->op_id = op_id;
    clk->stats.gate_checks++;
    if (out->allow) {
        clk->stats.gate_opens++;
    } else {
        clk->stats.gate_closes++;
    }
    trace_seq = clock_trace_push(clk, WUBU_OS_CLOCK_TRACE_GATE,
                                 out->allow ? 1u : 0u, now,
                                 out->tool_claim_present ? out->tool_claim_unix_ns
                                                         : 0,
                                 op_id);
    out->trace_seq = trace_seq;
    return WUBU_OS_CLOCK_OK;
}

size_t wubu_os_clock_trace_count(const WuBuOSTrustedClock *clk)
{
    if (!clk || !clk->ready) {
        return 0u;
    }
    return (size_t)clk->trace_count;
}

int wubu_os_clock_trace_at(const WuBuOSTrustedClock *clk, size_t index,
                           WuBuOSClockTraceEntry *out)
{
    uint64_t oldest;
    uint32_t idx;

    if (!clk || !clk->ready || !out) {
        return WUBU_OS_CLOCK_EINVAL;
    }
    if (index >= clk->trace_count || clk->trace_capacity == 0u) {
        return WUBU_OS_CLOCK_EINVAL;
    }
    oldest = (clk->trace_head + clk->trace_capacity - clk->trace_count) %
             clk->trace_capacity;
    idx = (uint32_t)((oldest + index) % clk->trace_capacity);
    *out = clk->trace[idx];
    return WUBU_OS_CLOCK_OK;
}

uint64_t wubu_os_clock_trace_digest(const WuBuOSTrustedClock *clk)
{
    uint64_t h = CLOCK_FNV_OFFSET;
    uint64_t i;

    if (!clk || !clk->ready) {
        return 0u;
    }
    h = clock_fnv_u64(h, clk->trace_count);
    for (i = 0; i < clk->trace_count; i++) {
        WuBuOSClockTraceEntry entry;
        uint64_t oldest = (clk->trace_head + clk->trace_capacity -
                           clk->trace_count) % clk->trace_capacity;
        uint32_t idx = (uint32_t)((oldest + i) % clk->trace_capacity);
        entry = clk->trace[idx];
        h = clock_fnv_u64(h, entry.seq);
        h = clock_fnv_u64(h, entry.kind);
        h = clock_fnv_u64(h, entry.allow);
        h = clock_fnv_u64(h, (uint64_t)entry.trusted_ns);
        h = clock_fnv_u64(h, (uint64_t)entry.observed_ns);
        h = clock_fnv_u64(h, entry.op_id);
    }
    return h;
}

size_t wubu_os_clock_untrusted_count(const WuBuOSTrustedClock *clk)
{
    if (!clk || !clk->ready) {
        return 0u;
    }
    return (size_t)clk->untrusted_count;
}

int wubu_os_clock_untrusted_at(const WuBuOSTrustedClock *clk, size_t index,
                               WuBuOSClockUntrustedEntry *out)
{
    uint64_t oldest;
    uint32_t idx;

    if (!clk || !clk->ready || !out) {
        return WUBU_OS_CLOCK_EINVAL;
    }
    if (index >= clk->untrusted_count || clk->untrusted_capacity == 0u) {
        return WUBU_OS_CLOCK_EINVAL;
    }
    oldest = (clk->untrusted_head + clk->untrusted_capacity -
              clk->untrusted_count) % clk->untrusted_capacity;
    idx = (uint32_t)((oldest + index) % clk->untrusted_capacity);
    *out = clk->untrusted[idx];
    return WUBU_OS_CLOCK_OK;
}

void wubu_os_clock_stats(const WuBuOSTrustedClock *clk,
                         WuBuOSTrustedClockStats *out)
{
    if (!clk || !out) {
        return;
    }
    *out = clk->stats;
    out->trace_entries = clk->trace_count;
    out->trace_total = clk->stats.trace_total;
    out->trace_dropped = clk->stats.trace_dropped;
    out->trace_digest = wubu_os_clock_trace_digest(clk);
    out->last_trusted_ns = clk->last_trusted_ns;
    out->has_last_trusted = clk->has_last_trusted;
}