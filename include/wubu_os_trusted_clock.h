/*
 * wubu_os_trusted_clock.h -- Host-supplied trusted clock for WuBuOS.
 *
 * Validity windows (credentials, certificates) and time-gated policy are
 * evaluated against a host clock the workload cannot write.  A time returned
 * by a tool is recorded as untrusted input and is never used as the
 * authority for either check.  Every decision can be enumerated as a
 * deterministic trace for later wizard-training use.
 *
 * Nothing is compiled into the module: the host time source, monotonic
 * enforcement, trace capacity and untrusted-ring capacity all come from
 * WuBuOSTrustedClockConfig.
 */
#ifndef WUBU_OS_TRUSTED_CLOCK_H
#define WUBU_OS_TRUSTED_CLOCK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_CLOCK_OK        0
#define WUBU_OS_CLOCK_EINVAL    (-1)
#define WUBU_OS_CLOCK_ENOMEM    (-2)
#define WUBU_OS_CLOCK_EMONO     (-3)
#define WUBU_OS_CLOCK_EOVERFLOW (-4)
#define WUBU_OS_CLOCK_ESOURCE   (-5)
#define WUBU_OS_CLOCK_ESKEW     (-6)

/* Signature of a host-supplied clock callback (Unix epoch nanoseconds). */
typedef int (*WuBuOSClockSourceFn)(void *ctx, int64_t *out_unix_ns);

typedef enum {
    WUBU_OS_CLOCK_SOURCE_REALTIME  = 0, /* host CLOCK_REALTIME fallback */
    WUBU_OS_CLOCK_SOURCE_MONOTONIC = 1, /* host CLOCK_MONOTONIC fallback */
    WUBU_OS_CLOCK_SOURCE_INJECTED  = 2  /* caller-supplied clock callback */
} WuBuOSClockSource;

typedef enum {
    WUBU_OS_CLOCK_TRACE_HOST_SAMPLE = 1,
    WUBU_OS_CLOCK_TRACE_TOOL_TIME   = 2,
    WUBU_OS_CLOCK_TRACE_VALIDITY    = 3,
    WUBU_OS_CLOCK_TRACE_GATE        = 4
} WuBuOSClockTraceKind;

typedef struct {
    WuBuOSClockSource   source;              /* host source selector          */
    WuBuOSClockSourceFn now_ns_fn;           /* injected host clock (if any)  */
    void               *now_ctx;
    WuBuOSClockSourceFn mono_ns_fn;          /* optional paired monotonic     */
    void               *mono_ctx;
    int64_t             max_wall_mono_skew_ns;/* >0 enables skew rejection    */
    uint32_t            max_trace_entries;   /* bounded trace ring capacity   */
    uint32_t            max_untrusted_entries;/* bounded untrusted ring        */
    bool                enforce_monotonic;   /* fail closed on backward host  */
    bool                trace_enabled;       /* record deterministic trace    */
} WuBuOSTrustedClockConfig;

typedef struct {
    uint64_t seq;              /* 1-based monotonic event sequence          */
    uint32_t kind;             /* WuBuOSClockTraceKind                      */
    uint32_t allow;            /* 1 = host decided allow, 0 = deny          */
    int64_t  trusted_ns;       /* host time at decision                     */
    int64_t  observed_ns;      /* untrusted tool time (tool-time events)    */
    uint64_t op_id;            /* stable hash of credential/gate/source id  */
} WuBuOSClockTraceEntry;

typedef struct {
    uint64_t seq;              /* 1-based untrusted record sequence         */
    uint64_t source_id;        /* stable hash of the tool source label      */
    int64_t  unix_ns;          /* tool-returned time (never authoritative)  */
} WuBuOSClockUntrustedEntry;

typedef struct {
    bool        has_tool_time; /* untrusted claim supplied by a tool        */
    const char *tool_source;   /* label hashed into source_id               */
    int64_t     tool_unix_ns;  /* forged/observed time claimed by the tool  */
} WuBuOSClockToolClaim;

typedef struct {
    bool     allow;               /* host decision (valid / gate open)      */
    int64_t  trusted_unix_ns;     /* host time used for the decision        */
    int64_t  window_start_ns;     /* not_before / gate open                 */
    int64_t  window_end_ns;       /* not_after / gate close                 */
    bool     tool_claim_present;  /* an untrusted claim was supplied        */
    int64_t  tool_claim_unix_ns;  /* the untrusted claim                    */
    bool     tool_claim_ignored;  /* true whenever a claim was ignored      */
    uint64_t op_id;               /* stable hash of credential/gate id      */
    uint64_t trace_seq;           /* trace entry sequence (0 if disabled)   */
} WuBuOSClockDecision;

typedef struct {
    uint64_t host_samples;
    uint64_t monotonic_violations;
    uint64_t wall_mono_skew_checks;
    uint64_t wall_mono_skew_violations;
    uint64_t max_wall_mono_skew_ns;
    uint64_t untrusted_recorded;
    uint64_t untrusted_rejected;
    uint64_t forged_authority_accepts; /* tool time became authority: must be 0 */
    uint64_t validity_checks;
    uint64_t validity_accepts;
    uint64_t validity_denies;
    uint64_t gate_checks;
    uint64_t gate_opens;
    uint64_t gate_closes;
    uint64_t trace_entries;   /* live entries in the bounded ring */
    uint64_t trace_total;     /* total trace events produced      */
    uint64_t trace_dropped;   /* events evicted from the ring     */
    uint64_t trace_digest;    /* deterministic digest over the ring */
    int64_t  last_trusted_ns;
    bool     has_last_trusted;
} WuBuOSTrustedClockStats;

typedef struct {
    WuBuOSTrustedClockConfig cfg;
    WuBuOSClockTraceEntry   *trace;
    uint32_t                 trace_capacity;
    uint64_t                 trace_head;
    uint64_t                 trace_count;
    WuBuOSClockUntrustedEntry *untrusted;
    uint32_t                 untrusted_capacity;
    uint64_t                 untrusted_head;
    uint64_t                 untrusted_count;
    uint64_t                 seq;
    uint64_t                 untrusted_seq;
    int64_t                  last_trusted_ns;
    int64_t                  last_mono_ns;
    bool                     has_last_trusted;
    bool                     has_last_mono;
    uint64_t                 trace_digest;
    WuBuOSTrustedClockStats  stats;
    bool                     ready;
} WuBuOSTrustedClock;

/* Host clock callbacks usable as now_ns_fn defaults. */
int wubu_os_clock_host_realtime_ns(void *ctx, int64_t *out_unix_ns);
int wubu_os_clock_host_monotonic_ns(void *ctx, int64_t *out_unix_ns);

void wubu_os_clock_default_config(WuBuOSTrustedClockConfig *cfg);
int  wubu_os_clock_validate_config(const WuBuOSTrustedClockConfig *cfg);
int  wubu_os_clock_init(WuBuOSTrustedClock *clk,
                        const WuBuOSTrustedClockConfig *cfg);
void wubu_os_clock_destroy(WuBuOSTrustedClock *clk);

/* Read the host-supplied time. Fails closed on backward host time. */
int wubu_os_clock_host_now(WuBuOSTrustedClock *clk, int64_t *out_unix_ns);

/* Record a tool-returned time as untrusted input. Never sets the clock. */
int wubu_os_clock_record_tool_time(WuBuOSTrustedClock *clk,
                                   const char *tool_source,
                                   int64_t tool_unix_ns,
                                   uint64_t *out_record_seq);

/* Validity window: allow iff not_before <= host_now < not_after. */
int wubu_os_clock_check_validity(WuBuOSTrustedClock *clk,
                                 const char *credential_id,
                                 int64_t not_before_ns,
                                 int64_t not_after_ns,
                                 const WuBuOSClockToolClaim *tool_claim_opt,
                                 WuBuOSClockDecision *out);

/* Time gate: open iff open_ns <= host_now < close_ns. */
int wubu_os_clock_check_gate(WuBuOSTrustedClock *clk,
                             const char *gate_id,
                             int64_t open_ns,
                             int64_t close_ns,
                             const WuBuOSClockToolClaim *tool_claim_opt,
                             WuBuOSClockDecision *out);

/* Trace + untrusted-ring enumeration (deterministic, ring-order). */
size_t wubu_os_clock_trace_count(const WuBuOSTrustedClock *clk);
int    wubu_os_clock_trace_at(const WuBuOSTrustedClock *clk, size_t index,
                              WuBuOSClockTraceEntry *out);
uint64_t wubu_os_clock_trace_digest(const WuBuOSTrustedClock *clk);

size_t wubu_os_clock_untrusted_count(const WuBuOSTrustedClock *clk);
int    wubu_os_clock_untrusted_at(const WuBuOSTrustedClock *clk, size_t index,
                                  WuBuOSClockUntrustedEntry *out);

void wubu_os_clock_stats(const WuBuOSTrustedClock *clk,
                         WuBuOSTrustedClockStats *out);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_TRUSTED_CLOCK_H */