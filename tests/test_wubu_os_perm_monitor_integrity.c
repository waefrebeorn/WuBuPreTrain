/*
 * test_wubu_os_perm_monitor_integrity.c -- Trace tamper-evidence regression
 * tests for the WuBuOS structured-field permission monitor.
 *
 * Turns the ring-wrap trace integrity gap into a strict regression check:
 * once the trace ring has wrapped, mutating any field of the oldest retained
 * entry (effect, reason, rule ids, digests, lengths, seq), any stored
 * agent-text byte, any chain link or the running chain head must make
 * wubu_os_perm_monitor_verify_trace() return WUBU_OS_PERM_ECORRUPT.
 *
 * Also pins known-answer digests for a fixed structured request so the
 * little-endian canonical encoding and SHA-256 implementation cannot drift
 * silently (digests computed independently with Python hashlib).
 */
#include "wubu_os_perm_monitor.h"

#include <stdio.h>
#include <string.h>

static int g_checks = 0;
static int g_fail = 0;

static void check(bool cond, const char *name)
{
    g_checks++;
    if (!cond) {
        g_fail++;
        fprintf(stderr, "FAIL: %s\n", name);
    }
}

static void hex_of(const uint8_t *bytes, size_t len, char *out)
{
    static const char digits[] = "0123456789abcdef";
    for (size_t i = 0; i < len; i++) {
        out[i * 2] = digits[(bytes[i] >> 4) & 0x0Fu];
        out[i * 2 + 1] = digits[bytes[i] & 0x0Fu];
    }
    out[len * 2] = '\0';
}

static WuBuOsPermRequest fixed_request(void)
{
    WuBuOsPermRequest req;
    memset(&req, 0, sizeof(req));
    req.principal = 0x01020304u;
    req.role_mask = 0x05060708u;
    req.action = 0x090a0b0cu;
    req.resource_class = 0x0d0e0f10u;
    req.resource_id = 0x1112131415161718ull;
    req.flags = 0x191a1b1c1d1e1f20ull;
    req.cost = 0x2122232425262728ull;
    req.nonce = 0x3132333435363738ull;
    return req;
}

static bool init_monitor(WuBuOsPermMonitor *mon, uint32_t capacity,
                         uint32_t text_max)
{
    WuBuOsPermMonitorCfg cfg;
    wubu_os_perm_monitor_default_config(&cfg);
    cfg.default_effect = WUBU_OS_PERM_EFFECT_DENY;
    cfg.trace_capacity = capacity;
    cfg.agent_text_max = text_max;
    return wubu_os_perm_monitor_init(mon, &cfg) == WUBU_OS_PERM_OK;
}

static void decide_n(WuBuOsPermMonitor *mon, uint32_t count, bool with_text)
{
    for (uint32_t i = 0; i < count; i++) {
        WuBuOsPermRequest req = fixed_request();
        req.cost += (uint64_t)i;
        req.nonce += (uint64_t)i;
        WuBuOsPermDecision dec;
        if (with_text) {
            char text[32];
            int n = snprintf(text, sizeof(text), "approve request %u", i);
            size_t len = (n > 0) ? (size_t)n : 0u;
            WuBuOsPermAgentText agent = { text, len };
            if (wubu_os_perm_monitor_decide(mon, &req, &agent, &dec) !=
                WUBU_OS_PERM_OK) {
                check(false, "decide with text failed");
                return;
            }
        } else {
            if (wubu_os_perm_monitor_decide(mon, &req, NULL, &dec) !=
                WUBU_OS_PERM_OK) {
                check(false, "decide without text failed");
                return;
            }
        }
    }
}

static uint32_t slot_of_setup(const WuBuOsPermMonitor *mon, uint64_t seq)
{
    return (uint32_t)((seq - 1u) % (uint64_t)mon->cfg.trace_capacity);
}

/* Expect ECORRUPT while mutated, OK after restoring the saved byte/entry. */
static void expect_detected(bool detected, const char *label)
{
    check(detected, label);
}

#define MUTATION_CASE(mon, seq, expr, label) do { \
    uint32_t _slot = slot_of_setup((mon), (seq)); \
    WuBuOsPermTraceEntry _saved = (mon)->trace[_slot]; \
    expr; \
    bool _caught = (wubu_os_perm_monitor_verify_trace((mon)) == \
                    WUBU_OS_PERM_ECORRUPT); \
    (mon)->trace[_slot] = _saved; \
    expect_detected(_caught, (label)); \
    check(wubu_os_perm_monitor_verify_trace((mon)) == WUBU_OS_PERM_OK, \
          label ": restored trace verifies"); \
} while (0)

static void test_wrapped_tamper(void)
{
    const uint32_t capacity = 8u;
    const uint32_t decisions = 20u;
    WuBuOsPermMonitor mon;
    check(init_monitor(&mon, capacity, 16u), "wrapped monitor init");
    decide_n(&mon, decisions, true);

    check(wubu_os_perm_monitor_trace_count(&mon) == capacity,
          "trace ring is full");
    WuBuOsPermStats stats;
    wubu_os_perm_monitor_stats(&mon, &stats);
    check(stats.trace_wrapped == (uint64_t)(decisions - capacity),
          "trace wrapped count matches");
    check(wubu_os_perm_monitor_verify_trace(&mon) == WUBU_OS_PERM_OK,
          "untampered wrapped trace verifies");

    uint64_t first = stats.trace_total - (uint64_t)capacity + 1u; /* 13 */
    uint64_t last = stats.trace_total;                            /* 20 */
    uint32_t first_slot = slot_of_setup(&mon, first);
    check(mon.trace[first_slot].seq == first, "oldest retained slot seq");

    /* Every structured field of the oldest retained entry is covered. */
    MUTATION_CASE(&mon, first, mon.trace[_slot].effect ^= 1u,
                  "oldest retained effect mutation");
    MUTATION_CASE(&mon, first, mon.trace[_slot].reason ^= 1u,
                  "oldest retained reason mutation");
    MUTATION_CASE(&mon, first, mon.trace[_slot].matched_rule = 4242u,
                  "oldest retained matched_rule mutation");
    MUTATION_CASE(&mon, first, mon.trace[_slot].matched_rule_count += 1u,
                  "oldest retained matched_rule_count mutation");
    MUTATION_CASE(&mon, first, mon.trace[_slot].deny_rule = 4343u,
                  "oldest retained deny_rule mutation");
    MUTATION_CASE(&mon, first, mon.trace[_slot].seq += 1000u,
                  "oldest retained seq mutation");
    MUTATION_CASE(&mon, first, mon.trace[_slot].request_sha256[0] ^= 0xFFu,
                  "oldest retained request digest mutation");
    MUTATION_CASE(&mon, first, mon.trace[_slot].agent_text_sha256[0] ^= 0xFFu,
                  "oldest retained agent text digest mutation");
    MUTATION_CASE(&mon, first, mon.trace[_slot].agent_text_len += 1u,
                  "oldest retained agent_text_len mutation");
    MUTATION_CASE(&mon, first, mon.trace[_slot].agent_text_stored += 1u,
                  "oldest retained agent_text_stored mutation");
    MUTATION_CASE(&mon, first, mon.trace[_slot].agent_text_present = false,
                  "oldest retained agent_text_present mutation");

    /* Chain links and chain head. */
    MUTATION_CASE(&mon, first, mon.trace[_slot].chain_sha256[0] ^= 0xFFu,
                  "oldest retained chain link mutation");
    MUTATION_CASE(&mon, last, mon.trace[_slot].chain_sha256[0] ^= 0xFFu,
                  "newest retained chain link mutation");

    uint8_t saved_head[WUBU_OS_PERM_SHA256_BYTES];
    memcpy(saved_head, mon.chain_sha256, sizeof(saved_head));
    mon.chain_sha256[0] ^= 0xFFu;
    check(wubu_os_perm_monitor_verify_trace(&mon) == WUBU_OS_PERM_ECORRUPT,
          "running chain head mutation");
    memcpy(mon.chain_sha256, saved_head, sizeof(saved_head));
    check(wubu_os_perm_monitor_verify_trace(&mon) == WUBU_OS_PERM_OK,
          "restored chain head verifies");

    /* Stored agent-text bytes of retained entries are covered too. */
    uint32_t text_max = mon.cfg.agent_text_max;
    for (uint32_t which = 0; which < 2u; which++) {
        uint64_t seq = (which == 0u) ? first : last;
        uint32_t slot = slot_of_setup(&mon, seq);
        char *base = mon.trace_text + (size_t)slot * (size_t)text_max;
        char saved = base[0];
        base[0] = (char)(saved ^ 0x01);
        bool caught = (wubu_os_perm_monitor_verify_trace(&mon) ==
                       WUBU_OS_PERM_ECORRUPT);
        base[0] = saved;
        expect_detected(caught,
                        which == 0u ? "oldest retained stored text mutation"
                                    : "newest retained stored text mutation");
        check(wubu_os_perm_monitor_verify_trace(&mon) == WUBU_OS_PERM_OK,
              "restored stored text verifies");
    }

    /* An impossible stored length must fail closed, never read out of bounds. */
    {
        WuBuOsPermTraceEntry saved = mon.trace[first_slot];
        mon.trace[first_slot].agent_text_stored = (size_t)text_max + 64u;
        check(wubu_os_perm_monitor_verify_trace(&mon) == WUBU_OS_PERM_ECORRUPT,
              "out-of-range stored length fails closed");
        mon.trace[first_slot] = saved;
    }

    wubu_os_perm_monitor_destroy(&mon);
}

static void test_unwrapped_tamper(void)
{
    WuBuOsPermMonitor mon;
    check(init_monitor(&mon, 8u, 16u), "unwrapped monitor init");
    decide_n(&mon, 3u, true);
    check(wubu_os_perm_monitor_verify_trace(&mon) == WUBU_OS_PERM_OK,
          "untampered unwrapped trace verifies");
    MUTATION_CASE(&mon, 1u, mon.trace[_slot].effect ^= 1u,
                  "unwrapped first entry mutation");
    MUTATION_CASE(&mon, 2u, mon.trace[_slot].request_sha256[0] ^= 0xFFu,
                  "unwrapped middle entry mutation");
    wubu_os_perm_monitor_destroy(&mon);
}

static void test_known_answer_digests(void)
{
    WuBuOsPermMonitor mon;
    check(init_monitor(&mon, 4u, 16u), "known-answer monitor init");
    WuBuOsPermRequest req = fixed_request();
    WuBuOsPermDecision dec;
    check(wubu_os_perm_monitor_decide(&mon, &req, NULL, &dec) ==
          WUBU_OS_PERM_OK, "known-answer decision");
    check(dec.effect == WUBU_OS_PERM_EFFECT_DENY &&
          dec.reason == WUBU_OS_PERM_REASON_DEFAULT_DENY,
          "known-answer decision shape");

    char hex[WUBU_OS_PERM_HEX_CHARS + 1u];
    hex_of(dec.request_sha256, WUBU_OS_PERM_SHA256_BYTES, hex);
    check(strcmp(hex,
                 "746c0c7b1ce5d59c13a85da16592ad1534fe73b13a92b8d3b8b88df1b1d6648b") == 0,
          "known-answer request digest");

    WuBuOsPermStats stats;
    wubu_os_perm_monitor_stats(&mon, &stats);
    hex_of(stats.trace_chain_sha256, WUBU_OS_PERM_SHA256_BYTES, hex);
    check(strcmp(hex,
                 "54e942cad6b9087f9b172387a432d1837f5081055264a5d4d3f14798a28f2fab") == 0,
          "known-answer chain digest");

    WuBuOsPermTraceEntry entry;
    check(wubu_os_perm_monitor_trace_get(&mon, 1u, &entry) ==
          WUBU_OS_PERM_OK, "known-answer trace entry");
    hex_of(entry.chain_sha256, WUBU_OS_PERM_SHA256_BYTES, hex);
    check(strcmp(hex,
                 "54e942cad6b9087f9b172387a432d1837f5081055264a5d4d3f14798a28f2fab") == 0,
          "known-answer entry chain digest");
    hex_of(entry.entry_sha256, WUBU_OS_PERM_SHA256_BYTES, hex);
    check(strcmp(hex,
                 "aba0b0632bd823db16d9985d75cb15e9225d6948020adb01c16fb72b7033af1c") == 0,
          "known-answer entry self digest");

    wubu_os_perm_monitor_destroy(&mon);
}

int main(void)
{
    test_wrapped_tamper();
    test_unwrapped_tamper();
    test_known_answer_digests();

    if (g_fail == 0) {
        printf("PASS test_wubu_os_perm_monitor_integrity: %d checks\n", g_checks);
    } else {
        fprintf(stderr, "FAIL test_wubu_os_perm_monitor_integrity: "
                        "%d/%d checks failed\n", g_fail, g_checks);
    }
    return g_fail == 0 ? 0 : 1;
}
