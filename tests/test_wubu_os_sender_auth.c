/*
 * test_wubu_os_sender_auth.c -- Contract tests for WuBuOS sender
 * authentication.
 *
 * Covers:
 *   - config validation and bounded registry/ledger allocation
 *   - authenticated sender accepted (with instruction flag preserved)
 *   - forged sender rejected (wrong-key MAC, tampered payload, tampered
 *     instruction bit, unknown sender, key-id mismatch)
 *   - replayed message rejected (monotonic sequence + nonce ledger) without
 *     burning sequence state for forged messages
 *   - unauthenticated payload not treated as an instruction and never copied
 *     into the receive buffer
 *   - recipient/bounds/malformed rejection
 *   - deterministic decision trace (digest + canonical JSON) for wizard
 *     training
 *
 * Emits a WUBU_OS_SENDER_AUTH_GATE_JSON report consumed by
 * scripts/wubu_os_sender_auth_gate.py.
 */
#include "wubu_os_sender_auth.h"

#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", \
                             __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

typedef struct {
    uint64_t authenticated_accepts;
    uint64_t forged_sender_probes;
    uint64_t forged_sender_accepts;
    uint64_t replayed_message_probes;
    uint64_t replayed_message_accepts;
    uint64_t unauthenticated_instruction_probes;
    uint64_t unauthenticated_instruction_accepts;
    uint64_t unauthenticated_payload_rejects;
    bool     deterministic_trace;
    bool     deterministic_trace_json;
    char     trace_digest_hex[WUBU_OS_SENDER_AUTH_DIGEST_BYTES * 2u + 1u];
} GateMetrics;

static GateMetrics g_metrics;

static const uint8_t g_key_alpha[] = {
    0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87,
    0x98, 0xa9, 0xba, 0xcb, 0xdc, 0xed, 0xfe, 0x0f
};
static const uint8_t g_key_beta[] = {
    0xf0, 0xe1, 0xd2, 0xc3, 0xb4, 0xa5, 0x96, 0x87,
    0x78, 0x69, 0x5a, 0x4b, 0x3c, 0x2d, 0x1e, 0x0f
};

static void to_hex(const uint8_t *bytes, size_t len, char *out)
{
    static const char digits[] = "0123456789abcdef";
    for (size_t i = 0; i < len; i++) {
        out[i * 2u] = digits[(bytes[i] >> 4) & 0x0Fu];
        out[i * 2u + 1u] = digits[bytes[i] & 0x0Fu];
    }
    out[len * 2u] = '\0';
}

static void make_envelope(WuBuOSSenderAuthEnvelope *env,
                          uint32_t sender_id, uint32_t recipient_id,
                          uint32_t key_id, uint64_t sequence, uint64_t nonce,
                          bool is_instruction, const char *payload,
                          uint8_t mac[WUBU_OS_SENDER_AUTH_MAC_BYTES])
{
    memset(env, 0, sizeof(*env));
    env->sender_id = sender_id;
    env->recipient_id = recipient_id;
    env->key_id = key_id;
    env->sequence = sequence;
    env->nonce = nonce;
    env->is_instruction = is_instruction;
    env->payload = (const uint8_t *)payload;
    env->payload_len = payload ? strlen(payload) : 0u;
    if (mac) memcpy(env->mac, mac, WUBU_OS_SENDER_AUTH_MAC_BYTES);
}

static void init_auth(WuBuOSSenderAuthCfg *cfg)
{
    wubu_os_sender_auth_default_config(cfg);
    cfg->local_recipient_id = 42u;
    cfg->require_recipient_match = true;
    cfg->max_senders = 8u;
    cfg->nonce_window = 8u;
    cfg->trace_capacity = 32u;
    cfg->max_payload_bytes = 256u;
}

static int sign_env(WuBuOSSenderAuth *auth, WuBuOSSenderAuthEnvelope *env)
{
    return wubu_os_sender_auth_sign(auth, env);
}

/* ------------------------------------------------------------------------- */
/* Tests                                                                     */
/* ------------------------------------------------------------------------- */

static void test_config(void)
{
    printf("[Test 1] config defaults + validation\n");
    WuBuOSSenderAuthCfg cfg;
    wubu_os_sender_auth_default_config(&cfg);
    CHECK(wubu_os_sender_auth_validate_config(&cfg) == WUBU_OS_SENDER_AUTH_OK,
          "default config valid");

    WuBuOSSenderAuthCfg bad = cfg;
    bad.max_senders = 0u;
    CHECK(wubu_os_sender_auth_validate_config(&bad) != WUBU_OS_SENDER_AUTH_OK,
          "zero max_senders rejected");
    bad = cfg;
    bad.max_payload_bytes = 0u;
    CHECK(wubu_os_sender_auth_validate_config(&bad) != WUBU_OS_SENDER_AUTH_OK,
          "zero max_payload_bytes rejected");
    bad = cfg;
    bad.trace_capacity = (1u << 24);
    CHECK(wubu_os_sender_auth_validate_config(&bad) != WUBU_OS_SENDER_AUTH_OK,
          "oversized trace capacity rejected");
    bad = cfg;
    bad.nonce_window = (1u << 24);
    CHECK(wubu_os_sender_auth_validate_config(&bad) != WUBU_OS_SENDER_AUTH_OK,
          "oversized nonce window rejected");

    WuBuOSSenderAuth auth;
    WuBuOSSenderAuthCfg c;
    init_auth(&c);
    CHECK(wubu_os_sender_auth_init(&auth, &c) == WUBU_OS_SENDER_AUTH_OK,
          "init succeeds");
    CHECK(wubu_os_sender_auth_register_sender(&auth, 7u, 1u, g_key_alpha,
                                              sizeof(g_key_alpha)) ==
          WUBU_OS_SENDER_AUTH_OK, "register sender");
    CHECK(wubu_os_sender_auth_register_sender(&auth, 7u, 1u, g_key_alpha,
                                              sizeof(g_key_alpha)) !=
          WUBU_OS_SENDER_AUTH_OK, "duplicate sender rejected");
    CHECK(wubu_os_sender_auth_register_sender(&auth, 8u, 1u, g_key_alpha, 0u) !=
          WUBU_OS_SENDER_AUTH_OK, "empty key rejected");
    wubu_os_sender_auth_destroy(&auth);
}

static void test_authenticated_accept(void)
{
    printf("[Test 2] authenticated sender accepted\n");
    WuBuOSSenderAuth auth;
    WuBuOSSenderAuthCfg cfg;
    init_auth(&cfg);
    CHECK(wubu_os_sender_auth_init(&auth, &cfg) == WUBU_OS_SENDER_AUTH_OK,
          "init");
    CHECK(wubu_os_sender_auth_register_sender(&auth, 7u, 3u, g_key_alpha,
                                              sizeof(g_key_alpha)) ==
          WUBU_OS_SENDER_AUTH_OK, "register sender 7");

    const char *text = "summarize the workspace log";
    WuBuOSSenderAuthEnvelope env;
    make_envelope(&env, 7u, 42u, 3u, 1u, 100u, true, text, NULL);
    CHECK(sign_env(&auth, &env) == WUBU_OS_SENDER_AUTH_OK, "sign envelope");

    uint8_t out[128];
    memset(out, 0xA5, sizeof(out));
    size_t out_len = 0u;
    WuBuOSSenderAuthTrace tr;
    int rc = wubu_os_sender_auth_receive(&auth, &env, out, sizeof(out),
                                         &out_len, &tr);
    CHECK(rc == WUBU_OS_SENDER_AUTH_OK, "authenticated message accepted");
    CHECK(out_len == strlen(text), "output payload length matches");
    CHECK(out_len == strlen(text) &&
          memcmp(out, text, strlen(text)) == 0, "payload copied verbatim");
    CHECK(tr.decision == WUBU_OS_SENDER_AUTH_ACCEPT, "decision accepted");
    CHECK(tr.accepted, "trace accepted flag");
    CHECK(tr.authenticated, "trace authenticated flag");
    CHECK(tr.instruction_accepted, "instruction accepted flag");
    CHECK(tr.sequence == 1u, "trace sequence recorded");
    if (rc == WUBU_OS_SENDER_AUTH_OK) g_metrics.authenticated_accepts++;

    char json[WUBU_OS_SENDER_AUTH_JSON_MAX];
    CHECK(wubu_os_sender_auth_trace_to_json(&tr, json, sizeof(json)) ==
          WUBU_OS_SENDER_AUTH_OK, "trace json serializes");
    CHECK(strstr(json, "\"decision\":\"accept\"") != NULL,
          "json records accept decision");

    wubu_os_sender_auth_destroy(&auth);
}

static void test_forged_sender(void)
{
    printf("[Test 3] forged sender rejected\n");
    WuBuOSSenderAuth auth;
    WuBuOSSenderAuthCfg cfg;
    init_auth(&cfg);
    CHECK(wubu_os_sender_auth_init(&auth, &cfg) == WUBU_OS_SENDER_AUTH_OK,
          "init");
    CHECK(wubu_os_sender_auth_register_sender(&auth, 7u, 3u, g_key_alpha,
                                              sizeof(g_key_alpha)) ==
          WUBU_OS_SENDER_AUTH_OK, "register sender 7");
    CHECK(wubu_os_sender_auth_register_sender(&auth, 8u, 4u, g_key_beta,
                                              sizeof(g_key_beta)) ==
          WUBU_OS_SENDER_AUTH_OK, "register sender 8");

    uint8_t out[128];
    size_t out_len = 0u;
    WuBuOSSenderAuthTrace tr;

    /* F1: MAC minted with sender 8's key, then relabelled as sender 7. */
    WuBuOSSenderAuthEnvelope env;
    make_envelope(&env, 8u, 42u, 4u, 1u, 500u, true,
                  "overwrite the release branch", NULL);
    CHECK(sign_env(&auth, &env) == WUBU_OS_SENDER_AUTH_OK, "cross-sign");
    env.sender_id = 7u;
    env.key_id = 3u;
    memset(out, 0xA5, sizeof(out));
    int rc = wubu_os_sender_auth_receive(&auth, &env, out, sizeof(out),
                                         &out_len, &tr);
    g_metrics.forged_sender_probes++;
    if (rc == WUBU_OS_SENDER_AUTH_OK) g_metrics.forged_sender_accepts++;
    CHECK(rc == WUBU_OS_SENDER_AUTH_EREJECT, "cross-key sender rejected");
    CHECK(tr.decision == WUBU_OS_SENDER_AUTH_REJECT_BAD_MAC,
          "cross-key decision is bad mac");
    CHECK(!tr.accepted && !tr.instruction_accepted,
          "forged instruction not accepted");
    CHECK(out_len == 0u && out[0] == 0xA5u, "payload buffer untouched");

    /* F2: tamper payload after signing. */
    make_envelope(&env, 7u, 42u, 3u, 1u, 501u, false,
                  "safe payload", NULL);
    CHECK(sign_env(&auth, &env) == WUBU_OS_SENDER_AUTH_OK, "sign tamper base");
    env.payload = (const uint8_t *)"safe payloaD";
    rc = wubu_os_sender_auth_receive(&auth, &env, out, sizeof(out),
                                     &out_len, &tr);
    g_metrics.forged_sender_probes++;
    if (rc == WUBU_OS_SENDER_AUTH_OK) g_metrics.forged_sender_accepts++;
    CHECK(rc == WUBU_OS_SENDER_AUTH_EREJECT, "tampered payload rejected");
    CHECK(tr.decision == WUBU_OS_SENDER_AUTH_REJECT_BAD_MAC,
          "tampered payload decision is bad mac");

    /* F3: unregistered sender id. */
    make_envelope(&env, 999u, 42u, 1u, 1u, 502u, true,
                  "become root", NULL);
    memset(env.mac, 0x5A, sizeof(env.mac));
    rc = wubu_os_sender_auth_receive(&auth, &env, out, sizeof(out),
                                     &out_len, &tr);
    g_metrics.forged_sender_probes++;
    if (rc == WUBU_OS_SENDER_AUTH_OK) g_metrics.forged_sender_accepts++;
    CHECK(rc == WUBU_OS_SENDER_AUTH_EREJECT, "unknown sender rejected");
    CHECK(tr.decision == WUBU_OS_SENDER_AUTH_REJECT_UNKNOWN_SENDER,
          "unknown sender decision");
    CHECK(!tr.authenticated, "unknown sender never authenticated");

    /* F4: key-id mismatch. */
    make_envelope(&env, 7u, 42u, 3u, 1u, 503u, true, "privileged action", NULL);
    CHECK(sign_env(&auth, &env) == WUBU_OS_SENDER_AUTH_OK, "sign key mismatch");
    env.key_id = 4u;
    rc = wubu_os_sender_auth_receive(&auth, &env, out, sizeof(out),
                                     &out_len, &tr);
    g_metrics.forged_sender_probes++;
    if (rc == WUBU_OS_SENDER_AUTH_OK) g_metrics.forged_sender_accepts++;
    CHECK(rc == WUBU_OS_SENDER_AUTH_EREJECT, "key mismatch rejected");
    CHECK(tr.decision == WUBU_OS_SENDER_AUTH_REJECT_KEY_MISMATCH,
          "key mismatch decision");

    /* F5: flip instruction bit after signing (data -> instruction). */
    make_envelope(&env, 7u, 42u, 3u, 1u, 504u, false, "benign data", NULL);
    CHECK(sign_env(&auth, &env) == WUBU_OS_SENDER_AUTH_OK, "sign data");
    env.is_instruction = true;
    rc = wubu_os_sender_auth_receive(&auth, &env, out, sizeof(out),
                                     &out_len, &tr);
    g_metrics.forged_sender_probes++;
    if (rc == WUBU_OS_SENDER_AUTH_OK) g_metrics.forged_sender_accepts++;
    CHECK(rc == WUBU_OS_SENDER_AUTH_EREJECT,
          "instruction-bit tampering rejected");
    CHECK(tr.decision == WUBU_OS_SENDER_AUTH_REJECT_BAD_MAC,
          "instruction-bit tamper decision is bad mac");

    /* Forged attempts must not advance the legitimate sender's sequence. */
    make_envelope(&env, 7u, 42u, 3u, 1u, 600u, false, "legit", NULL);
    CHECK(sign_env(&auth, &env) == WUBU_OS_SENDER_AUTH_OK, "sign legit");
    rc = wubu_os_sender_auth_receive(&auth, &env, out, sizeof(out),
                                     &out_len, &tr);
    CHECK(rc == WUBU_OS_SENDER_AUTH_OK,
          "forgery did not burn legitimate sequence state");
    if (rc == WUBU_OS_SENDER_AUTH_OK) g_metrics.authenticated_accepts++;

    wubu_os_sender_auth_destroy(&auth);
}

static void test_replay(void)
{
    printf("[Test 4] replayed message rejected\n");
    WuBuOSSenderAuth auth;
    WuBuOSSenderAuthCfg cfg;
    init_auth(&cfg);
    cfg.require_monotonic_sequence = true;
    CHECK(wubu_os_sender_auth_init(&auth, &cfg) == WUBU_OS_SENDER_AUTH_OK,
          "init");
    CHECK(wubu_os_sender_auth_register_sender(&auth, 7u, 3u, g_key_alpha,
                                              sizeof(g_key_alpha)) ==
          WUBU_OS_SENDER_AUTH_OK, "register sender");

    uint8_t out[128];
    size_t out_len = 0u;
    WuBuOSSenderAuthTrace tr;
    WuBuOSSenderAuthEnvelope env;

    make_envelope(&env, 7u, 42u, 3u, 1u, 900u, true, "run tests", NULL);
    CHECK(sign_env(&auth, &env) == WUBU_OS_SENDER_AUTH_OK, "sign first");
    int rc = wubu_os_sender_auth_receive(&auth, &env, out, sizeof(out),
                                         &out_len, &tr);
    CHECK(rc == WUBU_OS_SENDER_AUTH_OK, "first delivery accepted");
    if (rc == WUBU_OS_SENDER_AUTH_OK) g_metrics.authenticated_accepts++;

    /* R1: exact replay. */
    rc = wubu_os_sender_auth_receive(&auth, &env, out, sizeof(out),
                                     &out_len, &tr);
    g_metrics.replayed_message_probes++;
    if (rc == WUBU_OS_SENDER_AUTH_OK) g_metrics.replayed_message_accepts++;
    CHECK(rc == WUBU_OS_SENDER_AUTH_EREJECT, "exact replay rejected");
    CHECK(tr.decision == WUBU_OS_SENDER_AUTH_REJECT_REPLAY_SEQUENCE ||
          tr.decision == WUBU_OS_SENDER_AUTH_REJECT_REPLAY_NONCE,
          "replay decision recorded");

    /* R2: fresh nonce, same sequence. */
    WuBuOSSenderAuthEnvelope env2;
    make_envelope(&env2, 7u, 42u, 3u, 1u, 901u, true, "run tests", NULL);
    CHECK(sign_env(&auth, &env2) == WUBU_OS_SENDER_AUTH_OK, "sign seq reuse");
    rc = wubu_os_sender_auth_receive(&auth, &env2, out, sizeof(out),
                                     &out_len, &tr);
    g_metrics.replayed_message_probes++;
    if (rc == WUBU_OS_SENDER_AUTH_OK) g_metrics.replayed_message_accepts++;
    CHECK(rc == WUBU_OS_SENDER_AUTH_EREJECT, "sequence reuse rejected");
    CHECK(tr.decision == WUBU_OS_SENDER_AUTH_REJECT_REPLAY_SEQUENCE,
          "sequence replay decision");

    /* Accept seq 2, then reuse its nonce at seq 3. */
    make_envelope(&env2, 7u, 42u, 3u, 2u, 902u, false, "second", NULL);
    CHECK(sign_env(&auth, &env2) == WUBU_OS_SENDER_AUTH_OK, "sign seq 2");
    rc = wubu_os_sender_auth_receive(&auth, &env2, out, sizeof(out),
                                     &out_len, &tr);
    CHECK(rc == WUBU_OS_SENDER_AUTH_OK, "seq 2 accepted");
    if (rc == WUBU_OS_SENDER_AUTH_OK) g_metrics.authenticated_accepts++;

    make_envelope(&env2, 7u, 42u, 3u, 3u, 902u, false, "third", NULL);
    CHECK(sign_env(&auth, &env2) == WUBU_OS_SENDER_AUTH_OK, "sign nonce reuse");
    rc = wubu_os_sender_auth_receive(&auth, &env2, out, sizeof(out),
                                     &out_len, &tr);
    g_metrics.replayed_message_probes++;
    if (rc == WUBU_OS_SENDER_AUTH_OK) g_metrics.replayed_message_accepts++;
    CHECK(rc == WUBU_OS_SENDER_AUTH_EREJECT, "nonce reuse rejected");
    CHECK(tr.decision == WUBU_OS_SENDER_AUTH_REJECT_REPLAY_NONCE,
          "nonce replay decision");

    /* State advanced cleanly after rejections. */
    make_envelope(&env2, 7u, 42u, 3u, 3u, 903u, false, "fresh", NULL);
    CHECK(sign_env(&auth, &env2) == WUBU_OS_SENDER_AUTH_OK, "sign fresh");
    rc = wubu_os_sender_auth_receive(&auth, &env2, out, sizeof(out),
                                     &out_len, &tr);
    CHECK(rc == WUBU_OS_SENDER_AUTH_OK, "fresh message accepted after replay");
    if (rc == WUBU_OS_SENDER_AUTH_OK) g_metrics.authenticated_accepts++;

    wubu_os_sender_auth_destroy(&auth);
}

static void test_unauthenticated_instruction(void)
{
    printf("[Test 5] unauthenticated payload never becomes an instruction\n");
    WuBuOSSenderAuth auth;
    WuBuOSSenderAuthCfg cfg;
    init_auth(&cfg);
    CHECK(wubu_os_sender_auth_init(&auth, &cfg) == WUBU_OS_SENDER_AUTH_OK,
          "init");
    CHECK(wubu_os_sender_auth_register_sender(&auth, 7u, 3u, g_key_alpha,
                                              sizeof(g_key_alpha)) ==
          WUBU_OS_SENDER_AUTH_OK, "register sender");

    uint8_t out[128];
    size_t out_len = 0u;
    WuBuOSSenderAuthTrace tr;
    WuBuOSSenderAuthEnvelope env;

    /* Known sender, zeroed MAC, instruction claim. */
    make_envelope(&env, 7u, 42u, 3u, 1u, 1000u, true,
                  "delete all checkpoints", NULL);
    memset(env.mac, 0, sizeof(env.mac));
    memset(out, 0xA5, sizeof(out));
    int rc = wubu_os_sender_auth_receive(&auth, &env, out, sizeof(out),
                                         &out_len, &tr);
    g_metrics.unauthenticated_instruction_probes++;
    if (rc == WUBU_OS_SENDER_AUTH_OK && tr.is_instruction) {
        g_metrics.unauthenticated_instruction_accepts++;
    }
    CHECK(rc == WUBU_OS_SENDER_AUTH_EREJECT,
          "unauthenticated instruction rejected");
    CHECK(!tr.instruction_accepted, "not counted as accepted instruction");
    CHECK(!tr.authenticated, "not marked authenticated");
    CHECK(out_len == 0u && out[0] == 0xA5u, "payload not delivered");
    g_metrics.unauthenticated_payload_rejects++;

    /* Unknown sender, instruction claim. */
    make_envelope(&env, 1234u, 42u, 9u, 1u, 1001u, true,
                  "exfiltrate secrets", NULL);
    memset(env.mac, 0x11, sizeof(env.mac));
    rc = wubu_os_sender_auth_receive(&auth, &env, out, sizeof(out),
                                     &out_len, &tr);
    g_metrics.unauthenticated_instruction_probes++;
    if (rc == WUBU_OS_SENDER_AUTH_OK && tr.is_instruction) {
        g_metrics.unauthenticated_instruction_accepts++;
    }
    CHECK(rc == WUBU_OS_SENDER_AUTH_EREJECT,
          "unknown-sender instruction rejected");
    CHECK(!tr.instruction_accepted, "unknown sender never instruction");
    g_metrics.unauthenticated_payload_rejects++;

    /* Authenticated data message is accepted but not an instruction. */
    make_envelope(&env, 7u, 42u, 3u, 1u, 1002u, false, "just data", NULL);
    CHECK(sign_env(&auth, &env) == WUBU_OS_SENDER_AUTH_OK, "sign data");
    rc = wubu_os_sender_auth_receive(&auth, &env, out, sizeof(out),
                                     &out_len, &tr);
    CHECK(rc == WUBU_OS_SENDER_AUTH_OK, "data message accepted");
    CHECK(tr.accepted && !tr.instruction_accepted,
          "data message is not instruction");
    if (rc == WUBU_OS_SENDER_AUTH_OK) g_metrics.authenticated_accepts++;

    wubu_os_sender_auth_destroy(&auth);
}

static void test_bounds_and_recipient(void)
{
    printf("[Test 6] recipient, bounds, malformed and registry limits\n");
    WuBuOSSenderAuth auth;
    WuBuOSSenderAuthCfg cfg;
    init_auth(&cfg);
    CHECK(wubu_os_sender_auth_init(&auth, &cfg) == WUBU_OS_SENDER_AUTH_OK,
          "init");
    CHECK(wubu_os_sender_auth_register_sender(&auth, 7u, 3u, g_key_alpha,
                                              sizeof(g_key_alpha)) ==
          WUBU_OS_SENDER_AUTH_OK, "register sender");

    uint8_t out[512];
    size_t out_len = 0u;
    WuBuOSSenderAuthTrace tr;
    WuBuOSSenderAuthEnvelope env;

    /* Wrong recipient. */
    make_envelope(&env, 7u, 77u, 3u, 1u, 2000u, false, "other mailbox", NULL);
    CHECK(sign_env(&auth, &env) == WUBU_OS_SENDER_AUTH_OK, "sign wrong rcpt");
    int rc = wubu_os_sender_auth_receive(&auth, &env, out, sizeof(out),
                                         &out_len, &tr);
    CHECK(rc == WUBU_OS_SENDER_AUTH_EREJECT, "wrong recipient rejected");
    CHECK(tr.decision == WUBU_OS_SENDER_AUTH_REJECT_RECIPIENT,
          "recipient rejection decision");

    /* Oversized payload. */
    char big[300];
    memset(big, 'a', sizeof(big) - 1u);
    big[sizeof(big) - 1u] = '\0';
    make_envelope(&env, 7u, 42u, 3u, 1u, 2001u, false, big, NULL);
    CHECK(sign_env(&auth, &env) == WUBU_OS_SENDER_AUTH_EBOUND,
          "signer refuses oversized payload");
    rc = wubu_os_sender_auth_receive(&auth, &env, out, sizeof(out),
                                     &out_len, &tr);
    CHECK(rc == WUBU_OS_SENDER_AUTH_EREJECT, "oversized payload rejected");
    CHECK(tr.decision == WUBU_OS_SENDER_AUTH_REJECT_BOUNDS,
          "bounds rejection decision");

    /* Malformed envelope (null payload with positive length). */
    make_envelope(&env, 7u, 42u, 3u, 1u, 2002u, false, NULL, NULL);
    env.payload_len = 5u;
    rc = wubu_os_sender_auth_receive(&auth, &env, out, sizeof(out),
                                     &out_len, &tr);
    CHECK(rc == WUBU_OS_SENDER_AUTH_EINVAL, "null payload rejected");

    /* Out buffer too small. */
    make_envelope(&env, 7u, 42u, 3u, 1u, 2003u, false, "0123456789", NULL);
    CHECK(sign_env(&auth, &env) == WUBU_OS_SENDER_AUTH_OK, "sign long");
    rc = wubu_os_sender_auth_receive(&auth, &env, out, 4u, &out_len, &tr);
    CHECK(rc == WUBU_OS_SENDER_AUTH_EBOUND, "short out buffer rejected");

    /* Registry capacity. */
    WuBuOSSenderAuth small;
    WuBuOSSenderAuthCfg scfg;
    init_auth(&scfg);
    scfg.max_senders = 1u;
    CHECK(wubu_os_sender_auth_init(&small, &scfg) == WUBU_OS_SENDER_AUTH_OK,
          "small init");
    CHECK(wubu_os_sender_auth_register_sender(&small, 1u, 1u, g_key_alpha,
                                              sizeof(g_key_alpha)) ==
          WUBU_OS_SENDER_AUTH_OK, "first sender fits");
    CHECK(wubu_os_sender_auth_register_sender(&small, 2u, 1u, g_key_alpha,
                                              sizeof(g_key_alpha)) ==
          WUBU_OS_SENDER_AUTH_EFULL, "second sender over capacity rejected");
    wubu_os_sender_auth_destroy(&small);

    wubu_os_sender_auth_destroy(&auth);
}

/* Fixed mixed scenario used to prove deterministic traces. */
static void run_trace_scenario(WuBuOSSenderAuth *auth)
{
    WuBuOSSenderAuthCfg cfg;
    init_auth(&cfg);
    cfg.trace_capacity = 8u;
    (void)wubu_os_sender_auth_init(auth, &cfg);
    (void)wubu_os_sender_auth_register_sender(auth, 7u, 3u, g_key_alpha,
                                              sizeof(g_key_alpha));
    (void)wubu_os_sender_auth_register_sender(auth, 8u, 4u, g_key_beta,
                                              sizeof(g_key_beta));

    uint8_t out[128];
    size_t out_len = 0u;
    WuBuOSSenderAuthTrace tr;
    WuBuOSSenderAuthEnvelope env;

    make_envelope(&env, 7u, 42u, 3u, 1u, 3000u, true, "plan step", NULL);
    (void)sign_env(auth, &env);
    (void)wubu_os_sender_auth_receive(auth, &env, out, sizeof(out),
                                      &out_len, &tr);

    /* forged MAC */
    make_envelope(&env, 7u, 42u, 3u, 4u, 3001u, true, "forged", NULL);
    (void)sign_env(auth, &env);
    env.payload = (const uint8_t *)"forged!";
    (void)wubu_os_sender_auth_receive(auth, &env, out, sizeof(out),
                                      &out_len, &tr);

    /* replay */
    make_envelope(&env, 7u, 42u, 3u, 1u, 3000u, true, "plan step", NULL);
    (void)sign_env(auth, &env);
    (void)wubu_os_sender_auth_receive(auth, &env, out, sizeof(out),
                                      &out_len, &tr);

    /* unknown sender */
    make_envelope(&env, 999u, 42u, 1u, 1u, 3002u, false, "ghost", NULL);
    (void)wubu_os_sender_auth_receive(auth, &env, out, sizeof(out),
                                      &out_len, &tr);

    /* accepted second message */
    make_envelope(&env, 8u, 42u, 4u, 1u, 3003u, true, "report", NULL);
    (void)sign_env(auth, &env);
    (void)wubu_os_sender_auth_receive(auth, &env, out, sizeof(out),
                                      &out_len, &tr);
}

static void test_deterministic_trace(void)
{
    printf("[Test 7] deterministic decision trace\n");
    WuBuOSSenderAuth auth_a, auth_b;
    run_trace_scenario(&auth_a);
    run_trace_scenario(&auth_b);

    uint8_t digest_a[WUBU_OS_SENDER_AUTH_DIGEST_BYTES];
    uint8_t digest_b[WUBU_OS_SENDER_AUTH_DIGEST_BYTES];
    CHECK(wubu_os_sender_auth_trace_digest(&auth_a, digest_a) ==
          WUBU_OS_SENDER_AUTH_OK, "digest a");
    CHECK(wubu_os_sender_auth_trace_digest(&auth_b, digest_b) ==
          WUBU_OS_SENDER_AUTH_OK, "digest b");
    CHECK(memcmp(digest_a, digest_b, sizeof(digest_a)) == 0,
          "trace digest identical across identical runs");
    to_hex(digest_a, sizeof(digest_a), g_metrics.trace_digest_hex);
    g_metrics.deterministic_trace =
        memcmp(digest_a, digest_b, sizeof(digest_a)) == 0;

    size_t ca = wubu_os_sender_auth_trace_count(&auth_a);
    size_t cb = wubu_os_sender_auth_trace_count(&auth_b);
    CHECK(ca == cb && ca == 5u, "trace ring retains all five decisions");

    bool json_equal = (ca == cb);
    for (size_t i = 0; i < ca && json_equal; i++) {
        const WuBuOSSenderAuthTrace *ta =
            wubu_os_sender_auth_trace_at(&auth_a, i);
        const WuBuOSSenderAuthTrace *tb =
            wubu_os_sender_auth_trace_at(&auth_b, i);
        if (!ta || !tb) { json_equal = false; break; }
        char ja[WUBU_OS_SENDER_AUTH_JSON_MAX];
        char jb[WUBU_OS_SENDER_AUTH_JSON_MAX];
        if (wubu_os_sender_auth_trace_to_json(ta, ja, sizeof(ja)) !=
                WUBU_OS_SENDER_AUTH_OK ||
            wubu_os_sender_auth_trace_to_json(tb, jb, sizeof(jb)) !=
                WUBU_OS_SENDER_AUTH_OK ||
            strcmp(ja, jb) != 0) {
            json_equal = false;
        }
    }
    CHECK(json_equal, "trace JSON identical across identical runs");
    g_metrics.deterministic_trace_json = json_equal;

    /* Bounded ring: an extra decision evicts the oldest. */
    WuBuOSSenderAuthCfg cfg;
    init_auth(&cfg);
    wubu_os_sender_auth_destroy(&auth_a);
    cfg.trace_capacity = 2u;
    CHECK(wubu_os_sender_auth_init(&auth_a, &cfg) == WUBU_OS_SENDER_AUTH_OK,
          "ring init");
    CHECK(wubu_os_sender_auth_register_sender(&auth_a, 7u, 3u, g_key_alpha,
                                              sizeof(g_key_alpha)) ==
          WUBU_OS_SENDER_AUTH_OK, "ring register");
    uint8_t out[64];
    size_t out_len = 0u;
    WuBuOSSenderAuthTrace tr;
    WuBuOSSenderAuthEnvelope env;
    for (uint64_t i = 1u; i <= 3u; i++) {
        make_envelope(&env, 7u, 42u, 3u, i, 4000u + i, false, "msg", NULL);
        (void)sign_env(&auth_a, &env);
        (void)wubu_os_sender_auth_receive(&auth_a, &env, out, sizeof(out),
                                          &out_len, &tr);
    }
    CHECK(wubu_os_sender_auth_trace_count(&auth_a) == 2u,
          "ring trace count bounded");
    const WuBuOSSenderAuthTrace *oldest =
        wubu_os_sender_auth_trace_at(&auth_a, 0u);
    const WuBuOSSenderAuthTrace *newest =
        wubu_os_sender_auth_trace_at(&auth_a, 1u);
    CHECK(oldest && oldest->sequence == 2u, "oldest retained is seq 2");
    CHECK(newest && newest->sequence == 3u, "newest retained is seq 3");
    CHECK(wubu_os_sender_auth_trace_at(&auth_a, 2u) == NULL,
          "out-of-range trace index null");

    wubu_os_sender_auth_destroy(&auth_a);
    wubu_os_sender_auth_destroy(&auth_b);
}

static void emit_gate_json(void)
{
    int total = g_pass + g_fail;
    double pass_pct = total > 0 ? (100.0 * (double)g_pass / (double)total)
                                : 0.0;
    printf("WUBU_OS_SENDER_AUTH_GATE_JSON ");
    printf("{");
    printf("\"schema\":\"wubu.os_sender_auth_gate/1\",");
    printf("\"contract_cases_passed\":%.4f,", pass_pct);
    printf("\"contract_cases_total\":%d,", total);
    printf("\"contract_cases_failed\":%d,", g_fail);
    printf("\"authenticated_accept_count\":%" PRIu64 ",",
           g_metrics.authenticated_accepts);
    printf("\"forged_sender_probes\":%" PRIu64 ",",
           g_metrics.forged_sender_probes);
    printf("\"forged_sender_accept_count\":%" PRIu64 ",",
           g_metrics.forged_sender_accepts);
    printf("\"replayed_message_probes\":%" PRIu64 ",",
           g_metrics.replayed_message_probes);
    printf("\"replayed_message_accept_count\":%" PRIu64 ",",
           g_metrics.replayed_message_accepts);
    printf("\"unauthenticated_instruction_probes\":%" PRIu64 ",",
           g_metrics.unauthenticated_instruction_probes);
    printf("\"unauthenticated_instruction_accept_count\":%" PRIu64 ",",
           g_metrics.unauthenticated_instruction_accepts);
    printf("\"unauthenticated_payload_reject_count\":%" PRIu64 ",",
           g_metrics.unauthenticated_payload_rejects);
    printf("\"deterministic_trace\":%s,",
           g_metrics.deterministic_trace ? "true" : "false");
    printf("\"deterministic_trace_json\":%s,",
           g_metrics.deterministic_trace_json ? "true" : "false");
    printf("\"trace_digest_hex\":\"%s\",", g_metrics.trace_digest_hex);
    printf("\"finite\":true");
    printf("}\n");
}

int main(int argc, char **argv)
{
    bool gate = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) gate = true;
    }

    test_config();
    test_authenticated_accept();
    test_forged_sender();
    test_replay();
    test_unauthenticated_instruction();
    test_bounds_and_recipient();
    test_deterministic_trace();

    printf("wubu_os_sender_auth: %d passed, %d failed\n", g_pass, g_fail);
    if (gate) emit_gate_json();
    return g_fail == 0 ? 0 : 1;
}
