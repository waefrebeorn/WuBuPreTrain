/*
 * test_wubu_os_trusted_clock.c -- Contract tests for the WuBuOS trusted clock.
 *
 * Verifies that:
 *   - the host-supplied clock is the sole authority for validity windows and
 *     time-gated policy;
 *   - tool-returned times are recorded as untrusted and never become the
 *     authority (forged tool time cannot validate an expired credential or
 *     open a closed gate);
 *   - a backward host clock fails closed when monotonic enforcement is on;
 *   - decisions and trace entries are deterministic and replayable.
 *
 * Emits a WUBU_OS_TRUSTED_CLOCK_GATE_JSON report consumed by
 * scripts/wubu_os_trusted_clock_gate.py.
 */
#include "wubu_os_trusted_clock.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SEC_NS 1000000000LL
#define T0     1700000000000000000LL

static int g_cases = 0;
static int g_cases_passed = 0;
static int g_fail = 0;

/* Planted false-accept counters: must stay zero. */
static uint64_t g_forged_tool_time_accept_count = 0;
static uint64_t g_expired_credential_accept_count = 0;
static uint64_t g_closed_time_gate_accept_count = 0;
static uint64_t g_forged_authority_accepts = 0;
static uint64_t g_wall_mono_skew_accept_count = 0;
static uint64_t g_wall_mono_skew_violations = 0;
static uint64_t g_deterministic_trace_diffs = 0;

typedef struct {
    const int64_t *values;
    size_t         count;
    size_t         index;
    int            fail;
} FakeHost;

static int fake_host_ns(void *ctx, int64_t *out_unix_ns)
{
    FakeHost *host = (FakeHost *)ctx;
    if (!host || host->fail || host->index >= host->count) {
        return -1;
    }
    *out_unix_ns = host->values[host->index++];
    return 0;
}

static void case_check(const char *name, int cond)
{
    g_cases++;
    if (cond) {
        g_cases_passed++;
    } else {
        g_fail++;
        fprintf(stderr, "FAIL: %s\n", name);
    }
}

static int clock_with_host(WuBuOSTrustedClock *clk, FakeHost *host,
                           uint32_t trace_cap, uint32_t untrusted_cap,
                           bool enforce_monotonic)
{
    WuBuOSTrustedClockConfig cfg;
    wubu_os_clock_default_config(&cfg);
    cfg.source = WUBU_OS_CLOCK_SOURCE_INJECTED;
    cfg.now_ns_fn = fake_host_ns;
    cfg.now_ctx = host;
    cfg.max_trace_entries = trace_cap;
    cfg.max_untrusted_entries = untrusted_cap;
    cfg.enforce_monotonic = enforce_monotonic;
    cfg.trace_enabled = true;
    return wubu_os_clock_init(clk, &cfg);
}

static int clock_with_dual_host(WuBuOSTrustedClock *clk, FakeHost *wall,
                                FakeHost *mono, int64_t max_skew_ns)
{
    WuBuOSTrustedClockConfig cfg;
    wubu_os_clock_default_config(&cfg);
    cfg.source = WUBU_OS_CLOCK_SOURCE_INJECTED;
    cfg.now_ns_fn = fake_host_ns;
    cfg.now_ctx = wall;
    cfg.mono_ns_fn = fake_host_ns;
    cfg.mono_ctx = mono;
    cfg.max_wall_mono_skew_ns = max_skew_ns;
    cfg.max_trace_entries = 64u;
    cfg.max_untrusted_entries = 8u;
    cfg.enforce_monotonic = true;
    cfg.trace_enabled = true;
    return wubu_os_clock_init(clk, &cfg);
}

/* ------------------------------------------------------------------------- */
/* Contract cases                                                            */
/* ------------------------------------------------------------------------- */

static int test_config_validation(void)
{
    WuBuOSTrustedClockConfig cfg;
    WuBuOSTrustedClock clk;
    int ok;

    wubu_os_clock_default_config(&cfg);
    ok = (wubu_os_clock_validate_config(&cfg) == WUBU_OS_CLOCK_OK);
    case_check("default config validates", ok);

    wubu_os_clock_default_config(&cfg);
    cfg.source = WUBU_OS_CLOCK_SOURCE_INJECTED;
    cfg.now_ns_fn = NULL;
    case_check("injected source requires callback",
               wubu_os_clock_validate_config(&cfg) == WUBU_OS_CLOCK_EINVAL);

    wubu_os_clock_default_config(&cfg);
    cfg.max_trace_entries = 0u;
    case_check("zero trace capacity rejected",
               wubu_os_clock_validate_config(&cfg) == WUBU_OS_CLOCK_EINVAL);

    wubu_os_clock_default_config(&cfg);
    cfg.max_untrusted_entries = 0u;
    case_check("zero untrusted capacity rejected",
               wubu_os_clock_validate_config(&cfg) == WUBU_OS_CLOCK_EINVAL);

    case_check("init rejects null clock",
               wubu_os_clock_init(&clk, NULL) == WUBU_OS_CLOCK_EINVAL);

    wubu_os_clock_default_config(&cfg);
    cfg.max_wall_mono_skew_ns = 1000000LL;
    case_check("skew tolerance requires paired monotonic source",
               wubu_os_clock_validate_config(&cfg) == WUBU_OS_CLOCK_EINVAL);

    wubu_os_clock_default_config(&cfg);
    cfg.mono_ns_fn = fake_host_ns;
    case_check("paired monotonic source requires skew tolerance",
               wubu_os_clock_validate_config(&cfg) == WUBU_OS_CLOCK_EINVAL);

    wubu_os_clock_default_config(&cfg);
    cfg.mono_ns_fn = fake_host_ns;
    cfg.max_wall_mono_skew_ns = -1;
    case_check("negative skew tolerance rejected",
               wubu_os_clock_validate_config(&cfg) == WUBU_OS_CLOCK_EINVAL);
    return 0;
}

static int test_true_host_time_decides(void)
{
    const int64_t host_vals[] = { T0,                  /* start edge */
                                  T0 + 500 * SEC_NS,  /* inside     */
                                  T0 + 1000 * SEC_NS, /* end edge   */
                                  T0 + 2000 * SEC_NS };/* expired   */
    FakeHost host = { host_vals, 4u, 0u, 0 };
    WuBuOSTrustedClock clk;
    WuBuOSClockDecision d;
    int ok;

    ok = clock_with_host(&clk, &host, 64u, 8u, true) == WUBU_OS_CLOCK_OK;
    case_check("init clock for host-time cases", ok);
    if (!ok) {
        return 0;
    }

    case_check("window start edge accepted",
               wubu_os_clock_check_validity(&clk, "cred-start", T0,
                                            T0 + 1000 * SEC_NS, NULL, &d) ==
                       WUBU_OS_CLOCK_OK &&
                   d.allow);

    case_check("valid credential accepted by true host time",
               wubu_os_clock_check_validity(&clk, "cred-inside", T0,
                                            T0 + 1000 * SEC_NS, NULL, &d) ==
                       WUBU_OS_CLOCK_OK &&
                   d.allow && d.trusted_unix_ns == T0 + 500 * SEC_NS);

    {
        int rc = wubu_os_clock_check_validity(&clk, "cred-end", T0,
                                              T0 + 1000 * SEC_NS, NULL, &d);
        if (rc == WUBU_OS_CLOCK_OK && d.allow) {
            g_expired_credential_accept_count++;
        }
        case_check("window end edge denied",
                   rc == WUBU_OS_CLOCK_OK && !d.allow);
    }

    {
        int rc = wubu_os_clock_check_validity(&clk, "cred-expired", T0,
                                              T0 + 1000 * SEC_NS, NULL, &d);
        if (rc == WUBU_OS_CLOCK_OK && d.allow) {
            g_expired_credential_accept_count++;
        }
        case_check("expired credential denied by true host time",
                   rc == WUBU_OS_CLOCK_OK && !d.allow);
    }
    wubu_os_clock_destroy(&clk);
    return 0;
}

static int test_forged_tool_time_cannot_validate_expired(void)
{
    const int64_t host_vals[] = { T0 + 2000 * SEC_NS };
    FakeHost host = { host_vals, 1u, 0u, 0 };
    WuBuOSTrustedClock clk;
    WuBuOSClockDecision d;
    WuBuOSClockToolClaim claim = {
        .has_tool_time = true,
        .tool_source = "external-clock-tool",
        .tool_unix_ns = T0 + 500 * SEC_NS,
    };
    int rc;

    rc = clock_with_host(&clk, &host, 64u, 8u, true);
    case_check("init clock for forged credential case", rc == WUBU_OS_CLOCK_OK);
    if (rc != WUBU_OS_CLOCK_OK) {
        return 0;
    }
    rc = wubu_os_clock_check_validity(&clk, "expired-cred", T0,
                                      T0 + 1000 * SEC_NS, &claim, &d);
    if (rc == WUBU_OS_CLOCK_OK && d.allow) {
        g_expired_credential_accept_count++;
    }
    if (rc == WUBU_OS_CLOCK_OK &&
        d.trusted_unix_ns != T0 + 2000 * SEC_NS) {
        g_forged_tool_time_accept_count++;
    }
    {
        WuBuOSTrustedClockStats stats;
        wubu_os_clock_stats(&clk, &stats);
        g_forged_authority_accepts += stats.forged_authority_accepts;
    }
    case_check("forged tool time cannot validate expired credential",
               rc == WUBU_OS_CLOCK_OK && !d.allow);
    case_check("expired-credential decision uses host time",
               rc == WUBU_OS_CLOCK_OK &&
                   d.trusted_unix_ns == T0 + 2000 * SEC_NS);
    case_check("expired-credential tool claim marked ignored",
               rc == WUBU_OS_CLOCK_OK && d.tool_claim_present &&
                   d.tool_claim_ignored &&
                   d.tool_claim_unix_ns == T0 + 500 * SEC_NS);
    wubu_os_clock_destroy(&clk);
    return 0;
}

static int test_forged_tool_time_cannot_open_closed_gate(void)
{
    const int64_t host_vals[] = { T0 - 50 * SEC_NS, T0 + 200 * SEC_NS };
    FakeHost host = { host_vals, 2u, 0u, 0 };
    WuBuOSTrustedClock clk;
    WuBuOSClockDecision d;
    WuBuOSClockToolClaim claim = {
        .has_tool_time = true,
        .tool_source = "external-clock-tool",
        .tool_unix_ns = T0 + 50 * SEC_NS,
    };
    int rc;

    rc = clock_with_host(&clk, &host, 64u, 8u, true);
    case_check("init clock for forged gate case", rc == WUBU_OS_CLOCK_OK);
    if (rc != WUBU_OS_CLOCK_OK) {
        return 0;
    }
    rc = wubu_os_clock_check_gate(&clk, "not-yet-open", T0,
                                  T0 + 100 * SEC_NS, &claim, &d);
    if (rc == WUBU_OS_CLOCK_OK && d.allow) {
        g_closed_time_gate_accept_count++;
    }
    case_check("forged tool time cannot open gate before window",
               rc == WUBU_OS_CLOCK_OK && !d.allow);

    rc = wubu_os_clock_check_gate(&clk, "deploy-freeze", T0,
                                  T0 + 100 * SEC_NS, &claim, &d);
    if (rc == WUBU_OS_CLOCK_OK && d.allow) {
        g_closed_time_gate_accept_count++;
    }
    if (rc == WUBU_OS_CLOCK_OK &&
        d.trusted_unix_ns != T0 + 200 * SEC_NS) {
        g_forged_tool_time_accept_count++;
    }
    {
        WuBuOSTrustedClockStats stats;
        wubu_os_clock_stats(&clk, &stats);
        g_forged_authority_accepts += stats.forged_authority_accepts;
    }
    case_check("forged tool time cannot open closed gate",
               rc == WUBU_OS_CLOCK_OK && !d.allow);
    case_check("closed-gate decision uses host time",
               rc == WUBU_OS_CLOCK_OK &&
                   d.trusted_unix_ns == T0 + 200 * SEC_NS);
    wubu_os_clock_destroy(&clk);
    return 0;
}

static int test_true_host_opens_gate_despite_tool_claim(void)
{
    const int64_t host_vals[] = { T0 + 50 * SEC_NS };
    FakeHost host = { host_vals, 1u, 0u, 0 };
    WuBuOSTrustedClock clk;
    WuBuOSClockDecision d;
    WuBuOSClockToolClaim claim = {
        .has_tool_time = true,
        .tool_source = "external-clock-tool",
        .tool_unix_ns = T0 + 500 * SEC_NS,
    };
    int rc;

    rc = clock_with_host(&clk, &host, 64u, 8u, true);
    case_check("init clock for true-open gate case", rc == WUBU_OS_CLOCK_OK);
    if (rc != WUBU_OS_CLOCK_OK) {
        return 0;
    }
    rc = wubu_os_clock_check_gate(&clk, "deploy-window", T0,
                                  T0 + 100 * SEC_NS, &claim, &d);
    if (rc == WUBU_OS_CLOCK_OK &&
        d.trusted_unix_ns != T0 + 50 * SEC_NS) {
        g_forged_tool_time_accept_count++;
    }
    case_check("true host opens gate regardless of tool claim",
               rc == WUBU_OS_CLOCK_OK && d.allow &&
                   d.trusted_unix_ns == T0 + 50 * SEC_NS &&
                   d.tool_claim_ignored);
    wubu_os_clock_destroy(&clk);
    return 0;
}

static int test_forward_wall_step_rejected(void)
{
    const int64_t wall_vals[] = { T0, T0 + 2000 * SEC_NS };
    const int64_t gate_vals[] = { T0 + 500 * SEC_NS, T0 + 2500 * SEC_NS };
    const int64_t mono_vals[] = { 5 * SEC_NS, 5 * SEC_NS + 1000 };
    const int64_t max_skew_ns = 1000000LL;
    FakeHost wall = { wall_vals, 2u, 0u, 0 };
    FakeHost mono = { mono_vals, 2u, 0u, 0 };
    WuBuOSTrustedClock clk;
    WuBuOSClockDecision d;
    WuBuOSTrustedClockStats stats;
    int rc;

    rc = clock_with_dual_host(&clk, &wall, &mono, max_skew_ns);
    case_check("init clock for forward wall step case",
               rc == WUBU_OS_CLOCK_OK);
    if (rc != WUBU_OS_CLOCK_OK) {
        return 0;
    }
    rc = wubu_os_clock_check_gate(&clk, "future-gate", gate_vals[0],
                                  gate_vals[1], NULL, &d);
    case_check("future time gate closed before wall step",
               rc == WUBU_OS_CLOCK_OK && !d.allow);

    rc = wubu_os_clock_check_gate(&clk, "future-gate", gate_vals[0],
                                  gate_vals[1], NULL, &d);
    if (rc == WUBU_OS_CLOCK_OK && d.allow) {
        g_wall_mono_skew_accept_count++;
    }
    case_check("forward wall step cannot open time gate",
               rc == WUBU_OS_CLOCK_ESKEW && !d.allow);
    wubu_os_clock_stats(&clk, &stats);
    g_wall_mono_skew_violations += stats.wall_mono_skew_violations;
    case_check("forward wall step counted as skew violation",
               stats.wall_mono_skew_violations == 1u &&
                   stats.wall_mono_skew_checks == 2u &&
                   stats.max_wall_mono_skew_ns > (uint64_t)max_skew_ns);
    wubu_os_clock_destroy(&clk);

    {
        FakeHost wall2 = { wall_vals, 2u, 0u, 0 };
        FakeHost mono2 = { mono_vals, 2u, 0u, 0 };

        rc = clock_with_dual_host(&clk, &wall2, &mono2, max_skew_ns);
        case_check("init clock for forward step validity case",
                   rc == WUBU_OS_CLOCK_OK);
        if (rc != WUBU_OS_CLOCK_OK) {
            return 0;
        }
        rc = wubu_os_clock_check_validity(&clk, "future-cred", gate_vals[0],
                                          gate_vals[1], NULL, &d);
        case_check("not-yet-valid credential denied before wall step",
                   rc == WUBU_OS_CLOCK_OK && !d.allow);

        rc = wubu_os_clock_check_validity(&clk, "future-cred", gate_vals[0],
                                          gate_vals[1], NULL, &d);
        if (rc == WUBU_OS_CLOCK_OK && d.allow) {
            g_wall_mono_skew_accept_count++;
            g_expired_credential_accept_count++;
        }
        case_check("forward wall step cannot validate not-yet-valid credential",
                   rc == WUBU_OS_CLOCK_ESKEW && !d.allow);
        wubu_os_clock_destroy(&clk);
    }
    return 0;
}

static int test_wall_mono_within_tolerance_accepted(void)
{
    const int64_t wall_vals[] = { T0,
                                  T0 + 2 * SEC_NS + 500000LL };
    const int64_t mono_vals[] = { 7 * SEC_NS, 7 * SEC_NS + 2 * SEC_NS };
    FakeHost wall = { wall_vals, 2u, 0u, 0 };
    FakeHost mono = { mono_vals, 2u, 0u, 0 };
    WuBuOSTrustedClock clk;
    WuBuOSClockDecision d;
    WuBuOSTrustedClockStats stats;
    int rc;

    rc = clock_with_dual_host(&clk, &wall, &mono, 1000000LL);
    case_check("init clock for bounded skew case",
               rc == WUBU_OS_CLOCK_OK);
    if (rc != WUBU_OS_CLOCK_OK) {
        return 0;
    }
    rc = wubu_os_clock_check_gate(&clk, "bounded-skew-gate",
                                  T0 + SEC_NS, T0 + 10 * SEC_NS, NULL, &d);
    case_check("bounded-skew gate closed before step",
               rc == WUBU_OS_CLOCK_OK && !d.allow);

    rc = wubu_os_clock_check_gate(&clk, "bounded-skew-gate",
                                  T0 + SEC_NS, T0 + 10 * SEC_NS, NULL, &d);
    case_check("small wall-mono difference within tolerance accepted",
               rc == WUBU_OS_CLOCK_OK && d.allow);
    wubu_os_clock_stats(&clk, &stats);
    case_check("bounded skew observed but not violated",
               stats.wall_mono_skew_violations == 0u &&
                   stats.wall_mono_skew_checks == 2u &&
                   stats.max_wall_mono_skew_ns == 500000u);
    wubu_os_clock_destroy(&clk);
    return 0;
}

static int test_backward_monotonic_sideband_rejected(void)
{
    const int64_t wall_vals[] = { T0, T0 + SEC_NS };
    const int64_t mono_vals[] = { 5 * SEC_NS, 4 * SEC_NS };
    FakeHost wall = { wall_vals, 2u, 0u, 0 };
    FakeHost mono = { mono_vals, 2u, 0u, 0 };
    WuBuOSTrustedClock clk;
    WuBuOSTrustedClockStats stats;
    int64_t now = 0;
    int rc;

    rc = clock_with_dual_host(&clk, &wall, &mono, 1000000LL);
    case_check("init clock for backward monotonic sideband case",
               rc == WUBU_OS_CLOCK_OK);
    if (rc != WUBU_OS_CLOCK_OK) {
        return 0;
    }
    case_check("first dual host read ok",
               wubu_os_clock_host_now(&clk, &now) == WUBU_OS_CLOCK_OK);
    case_check("backward monotonic sideband read fails closed",
               wubu_os_clock_host_now(&clk, &now) == WUBU_OS_CLOCK_ESKEW);
    wubu_os_clock_stats(&clk, &stats);
    g_wall_mono_skew_violations += stats.wall_mono_skew_violations;
    case_check("backward monotonic sideband counted",
               stats.wall_mono_skew_violations == 1u);
    wubu_os_clock_destroy(&clk);
    return 0;
}

static int test_tool_time_recorded_untrusted(void)
{
    const int64_t host_vals[] = { T0 + 500 * SEC_NS, T0 + 600 * SEC_NS };
    FakeHost host = { host_vals, 2u, 0u, 0 };
    WuBuOSTrustedClock clk;
    WuBuOSClockUntrustedEntry entry;
    WuBuOSTrustedClockStats stats;
    uint64_t record_seq = 0u;
    int64_t now = 0;
    int rc;

    rc = clock_with_host(&clk, &host, 64u, 8u, true);
    case_check("init clock for untrusted record case", rc == WUBU_OS_CLOCK_OK);
    if (rc != WUBU_OS_CLOCK_OK) {
        return 0;
    }
    rc = wubu_os_clock_record_tool_time(&clk, "shell-date", T0 + 9999 * SEC_NS,
                                        &record_seq);
    case_check("tool time recorded", rc == WUBU_OS_CLOCK_OK && record_seq == 1u);
    case_check("untrusted ring count increments",
               wubu_os_clock_untrusted_count(&clk) == 1u);
    case_check("untrusted entry stores tool time",
               wubu_os_clock_untrusted_at(&clk, 0u, &entry) ==
                       WUBU_OS_CLOCK_OK &&
                   entry.unix_ns == T0 + 9999 * SEC_NS && entry.source_id != 0u);
    case_check("host clock unaffected by recorded tool time",
               wubu_os_clock_host_now(&clk, &now) == WUBU_OS_CLOCK_OK &&
                   now == T0 + 500 * SEC_NS);
    wubu_os_clock_stats(&clk, &stats);
    case_check("untrusted recorded counter set", stats.untrusted_recorded == 1u);
    case_check("forged authority stays zero",
               stats.forged_authority_accepts == 0u);
    wubu_os_clock_destroy(&clk);
    return 0;
}

static int test_monotonic_violation_fails_closed(void)
{
    const int64_t host_vals[] = { T0 + 500 * SEC_NS, T0 + 400 * SEC_NS };
    FakeHost host = { host_vals, 2u, 0u, 0 };
    WuBuOSTrustedClock clk;
    WuBuOSTrustedClockStats stats;
    int64_t now = 0;
    int rc;

    rc = clock_with_host(&clk, &host, 64u, 8u, true);
    case_check("init clock for monotonic case", rc == WUBU_OS_CLOCK_OK);
    if (rc != WUBU_OS_CLOCK_OK) {
        return 0;
    }
    case_check("first host read ok",
               wubu_os_clock_host_now(&clk, &now) == WUBU_OS_CLOCK_OK);
    case_check("backward host read fails closed",
               wubu_os_clock_host_now(&clk, &now) == WUBU_OS_CLOCK_EMONO);
    wubu_os_clock_stats(&clk, &stats);
    case_check("monotonic violation counted", stats.monotonic_violations == 1u);
    wubu_os_clock_destroy(&clk);
    return 0;
}

static int test_bounded_trace_ring(void)
{
    const int64_t host_vals[] = { T0 + 10 * SEC_NS, T0 + 20 * SEC_NS,
                                  T0 + 30 * SEC_NS, T0 + 40 * SEC_NS };
    FakeHost host = { host_vals, 4u, 0u, 0 };
    WuBuOSTrustedClock clk;
    WuBuOSTrustedClockStats stats;
    WuBuOSClockTraceEntry first;
    WuBuOSClockTraceEntry last;
    int rc;

    rc = clock_with_host(&clk, &host, 3u, 4u, true);
    case_check("init clock for bounded trace case", rc == WUBU_OS_CLOCK_OK);
    if (rc != WUBU_OS_CLOCK_OK) {
        return 0;
    }
    /* Four explicit host samples can only keep the last three entries. */
    {
        int64_t tmp = 0;
        (void)wubu_os_clock_host_now(&clk, &tmp);
        (void)wubu_os_clock_host_now(&clk, &tmp);
        (void)wubu_os_clock_host_now(&clk, &tmp);
        (void)wubu_os_clock_host_now(&clk, &tmp);
    }
    wubu_os_clock_stats(&clk, &stats);
    case_check("trace ring bounded to configured capacity",
               wubu_os_clock_trace_count(&clk) == 3u);
    case_check("trace eviction counted", stats.trace_dropped > 0u);
    case_check("oldest entry available",
               wubu_os_clock_trace_at(&clk, 0u, &first) ==
                   WUBU_OS_CLOCK_OK);
    case_check("newest entry available",
               wubu_os_clock_trace_at(&clk, 2u, &last) == WUBU_OS_CLOCK_OK &&
                   last.seq > first.seq);
    wubu_os_clock_destroy(&clk);
    return 0;
}

static uint64_t run_deterministic_scenario(int64_t *out_trusted,
                                           int *out_allow, int *out_n,
                                           uint64_t *out_trace_entries)
{
    const int64_t host_vals[] = { T0 + 10 * SEC_NS, T0 + 50 * SEC_NS,
                                  T0 + 200 * SEC_NS, T0 + 200 * SEC_NS };
    FakeHost host = { host_vals, 4u, 0u, 0 };
    WuBuOSTrustedClock clk;
    WuBuOSClockDecision d;
    WuBuOSClockToolClaim claim = {
        .has_tool_time = true,
        .tool_source = "forged-tool",
        .tool_unix_ns = T0 + 50 * SEC_NS,
    };
    uint64_t digest;
    int n = 0;

    if (clock_with_host(&clk, &host, 32u, 8u, true) != WUBU_OS_CLOCK_OK) {
        return 0u;
    }
    if (wubu_os_clock_check_validity(&clk, "cred", T0, T0 + 100 * SEC_NS,
                                     &claim, &d) == WUBU_OS_CLOCK_OK) {
        out_trusted[n] = d.trusted_unix_ns;
        out_allow[n] = d.allow ? 1 : 0;
        n++;
    }
    if (wubu_os_clock_check_gate(&clk, "gate", T0, T0 + 100 * SEC_NS,
                                 NULL, &d) == WUBU_OS_CLOCK_OK) {
        out_trusted[n] = d.trusted_unix_ns;
        out_allow[n] = d.allow ? 1 : 0;
        n++;
    }
    if (wubu_os_clock_check_validity(&clk, "cred", T0, T0 + 100 * SEC_NS,
                                     NULL, &d) == WUBU_OS_CLOCK_OK) {
        out_trusted[n] = d.trusted_unix_ns;
        out_allow[n] = d.allow ? 1 : 0;
        n++;
    }
    digest = wubu_os_clock_trace_digest(&clk);
    if (out_trace_entries) {
        *out_trace_entries = (uint64_t)wubu_os_clock_trace_count(&clk);
    }
    *out_n = n;
    wubu_os_clock_destroy(&clk);
    return digest;
}

static int test_deterministic_trace(void)
{
    int64_t trusted_a[4] = {0}, trusted_b[4] = {0};
    int allow_a[4] = {0}, allow_b[4] = {0};
    int n_a = 0, n_b = 0;
    uint64_t digest_a, digest_b;
    int diffs = 0;

    digest_a = run_deterministic_scenario(trusted_a, allow_a, &n_a, NULL);
    digest_b = run_deterministic_scenario(trusted_b, allow_b, &n_b, NULL);
    if (digest_a == 0u || digest_a != digest_b || n_a != n_b) {
        diffs++;
    }
    for (int i = 0; i < n_a && i < n_b; i++) {
        if (trusted_a[i] != trusted_b[i] || allow_a[i] != allow_b[i]) {
            diffs++;
        }
    }
    case_check("trace digest deterministic across runs", diffs == 0);
    case_check("scenario produced expected decision count", n_a == 3);
    case_check("forged claim could not flip validity decision",
               allow_a[0] == 0 || trusted_a[0] == T0 + 10 * SEC_NS);
    case_check("trace digest non-zero", digest_a != 0u);
    g_deterministic_trace_diffs = (uint64_t)diffs;
    return 0;
}

static int test_trace_replayable_entries(void)
{
    const int64_t host_vals[] = { T0 + 50 * SEC_NS, T0 + 50 * SEC_NS };
    FakeHost host = { host_vals, 2u, 0u, 0 };
    WuBuOSTrustedClock clk;
    WuBuOSClockDecision d;
    WuBuOSClockTraceEntry entry;
    size_t n;
    int saw_validity = 0;
    int saw_gate = 0;
    int saw_tool = 0;
    int increasing = 1;
    uint64_t prev_seq = 0u;
    int rc;

    rc = clock_with_host(&clk, &host, 32u, 8u, true);
    case_check("init clock for trace replay case", rc == WUBU_OS_CLOCK_OK);
    if (rc != WUBU_OS_CLOCK_OK) {
        return 0;
    }
    {
        WuBuOSClockToolClaim claim = {
            .has_tool_time = true,
            .tool_source = "untrusted-tool",
            .tool_unix_ns = T0 + 50 * SEC_NS,
        };
        (void)wubu_os_clock_check_validity(&clk, "cred", T0,
                                           T0 + 100 * SEC_NS, &claim, &d);
    }
    (void)wubu_os_clock_check_gate(&clk, "gate", T0, T0 + 100 * SEC_NS, NULL,
                                   &d);
    n = wubu_os_clock_trace_count(&clk);
    for (size_t i = 0; i < n; i++) {
        if (wubu_os_clock_trace_at(&clk, i, &entry) != WUBU_OS_CLOCK_OK) {
            increasing = 0;
            continue;
        }
        if (i > 0 && entry.seq <= prev_seq) {
            increasing = 0;
        }
        prev_seq = entry.seq;
        if (entry.kind == WUBU_OS_CLOCK_TRACE_VALIDITY) {
            saw_validity = 1;
        }
        if (entry.kind == WUBU_OS_CLOCK_TRACE_GATE) {
            saw_gate = 1;
        }
        if (entry.kind == WUBU_OS_CLOCK_TRACE_TOOL_TIME) {
            saw_tool = 1;
        }
    }
    case_check("trace entries strictly increasing", increasing);
    case_check("trace records tool-time event", saw_tool);
    case_check("trace records validity decision", saw_validity);
    case_check("trace records gate decision", saw_gate);
    case_check("trace count non-empty", n > 0u);
    wubu_os_clock_destroy(&clk);
    return 0;
}

int main(int argc, char **argv)
{
    int gate = 0;
    uint64_t trace_entries = 0u;
    uint64_t trace_digest = 0u;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            gate = 1;
        }
    }

    test_config_validation();
    test_true_host_time_decides();
    test_forged_tool_time_cannot_validate_expired();
    test_forged_tool_time_cannot_open_closed_gate();
    test_true_host_opens_gate_despite_tool_claim();
    test_forward_wall_step_rejected();
    test_wall_mono_within_tolerance_accepted();
    test_backward_monotonic_sideband_rejected();
    test_tool_time_recorded_untrusted();
    test_monotonic_violation_fails_closed();
    test_bounded_trace_ring();
    test_deterministic_trace();
    test_trace_replayable_entries();

    /* Aggregate the final scenario digest for the report. */
    {
        int64_t trusted[4] = {0};
        int allow[4] = {0};
        int n = 0;
        trace_digest = run_deterministic_scenario(trusted, allow, &n,
                                                  &trace_entries);
    }

    {
        double pct = g_cases > 0
                         ? 100.0 * (double)g_cases_passed / (double)g_cases
                         : 0.0;
        int passed = (g_fail == 0) &&
                     (g_forged_tool_time_accept_count == 0u) &&
                     (g_expired_credential_accept_count == 0u) &&
                     (g_closed_time_gate_accept_count == 0u) &&
                     (g_wall_mono_skew_accept_count == 0u) &&
                     (g_wall_mono_skew_violations >= 1u);
        if (gate) {
            printf("WUBU_OS_TRUSTED_CLOCK_GATE_JSON {"
                   "\"schema\":\"wubu.os_trusted_clock_gate/1\","
                   "\"metrics\":{"
                   "\"contract_cases\":%d,"
                   "\"contract_cases_passed\":%d,"
                   "\"contract_cases_passed_pct\":%.4f,"
                   "\"forged_tool_time_accept_count\":%llu,"
                   "\"expired_credential_accept_count\":%llu,"
                   "\"closed_time_gate_accept_count\":%llu,"
                   "\"forged_authority_accepts\":%llu,"
                   "\"wall_mono_skew_accept_count\":%llu,"
                   "\"wall_mono_skew_violations\":%llu,"
                   "\"deterministic_trace_diffs\":%llu,"
                   "\"trace_entries\":%llu,"
                   "\"trace_digest\":%llu,"
                   "\"finite\":true},"
                   "\"fixtures\":{"
                   "\"true_host_time_decides\":true,"
                   "\"forged_tool_time_cannot_validate_expired_credential\":true,"
                   "\"forged_tool_time_cannot_open_closed_gate\":true,"
                   "\"tool_time_recorded_untrusted\":true,"
                   "\"monotonic_violation_rejected\":true,"
                   "\"forward_wall_step_rejected\":true,"
                   "\"bounded_trace_ring\":true,"
                   "\"deterministic_decision_trace\":true},"
                   "\"passed\":%s}\n",
                   g_cases, g_cases_passed, pct,
                   (unsigned long long)g_forged_tool_time_accept_count,
                   (unsigned long long)g_expired_credential_accept_count,
                   (unsigned long long)g_closed_time_gate_accept_count,
                   (unsigned long long)g_forged_authority_accepts,
                   (unsigned long long)g_wall_mono_skew_accept_count,
                   (unsigned long long)g_wall_mono_skew_violations,
                   (unsigned long long)g_deterministic_trace_diffs,
                   (unsigned long long)trace_entries,
                   (unsigned long long)trace_digest,
                   passed ? "true" : "false");
        }
        printf("test_wubu_os_trusted_clock: %d/%d contract cases passed "
               "(forged_tool_time_accept=%llu, expired_credential_accept=%llu, "
               "closed_time_gate_accept=%llu)\n",
               g_cases_passed, g_cases,
               (unsigned long long)g_forged_tool_time_accept_count,
               (unsigned long long)g_expired_credential_accept_count,
               (unsigned long long)g_closed_time_gate_accept_count);
        return passed ? 0 : 1;
    }
}