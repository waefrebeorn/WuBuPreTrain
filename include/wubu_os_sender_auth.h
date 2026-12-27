/*
 * wubu_os_sender_auth.h -- Sender authentication for WuBuOS inter-agent
 *                          messages.
 *
 * Parallel tool calls and sub-agents exchange messages over the WuBuOS
 * substrate.  This module authenticates the sender of every message before
 * any payload is accepted, and records a deterministic decision trace that a
 * later wizard-training pass can consume.  It deliberately does not
 * re-implement capability delegation, a permission monitor, or config
 * integrity: those remain separate lanes.
 *
 * Authentication is HMAC-SHA256 over a canonical envelope (sender id,
 * recipient id, key id, per-sender monotonic sequence, nonce, payload length
 * and payload bytes).  Replay protection uses the per-sender monotonic
 * sequence plus a bounded nonce ledger; it does not trust any wall clock (per
 * the AaOS observation that an agent has no trusted clock).
 *
 * Every bound, window and identifier is supplied through WuBuOSSenderAuthCfg;
 * nothing is compiled into the module.  Any key material is registered by the
 * caller and is never baked into the source.
 */
#ifndef WUBU_OS_SENDER_AUTH_H
#define WUBU_OS_SENDER_AUTH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_SENDER_AUTH_MAC_BYTES    32u
#define WUBU_OS_SENDER_AUTH_DIGEST_BYTES 32u
#define WUBU_OS_SENDER_AUTH_KEY_MAX      64u
#define WUBU_OS_SENDER_AUTH_JSON_MAX     1024u

/* Module status codes (negative). */
#define WUBU_OS_SENDER_AUTH_OK      0
#define WUBU_OS_SENDER_AUTH_EINVAL  (-1)
#define WUBU_OS_SENDER_AUTH_EBOUND  (-2)
#define WUBU_OS_SENDER_AUTH_EREJECT (-3)
#define WUBU_OS_SENDER_AUTH_EFULL   (-4)

/* Deterministic decision outcomes.  Every rejection is fail-closed: the
 * payload is never accepted and never promoted to an instruction. */
typedef enum {
    WUBU_OS_SENDER_AUTH_ACCEPT = 0,
    WUBU_OS_SENDER_AUTH_REJECT_MALFORMED = 1,
    WUBU_OS_SENDER_AUTH_REJECT_BOUNDS = 2,
    WUBU_OS_SENDER_AUTH_REJECT_UNKNOWN_SENDER = 3,
    WUBU_OS_SENDER_AUTH_REJECT_KEY_MISMATCH = 4,
    WUBU_OS_SENDER_AUTH_REJECT_RECIPIENT = 5,
    WUBU_OS_SENDER_AUTH_REJECT_BAD_MAC = 6,
    WUBU_OS_SENDER_AUTH_REJECT_REPLAY_SEQUENCE = 7,
    WUBU_OS_SENDER_AUTH_REJECT_REPLAY_NONCE = 8
} WuBuOSSenderAuthDecision;

typedef struct {
    uint32_t max_senders;             /* sender registry capacity          */
    uint32_t trace_capacity;          /* retained decision traces (ring)   */
    uint32_t nonce_window;            /* accepted nonces remembered/sender */
    uint32_t max_payload_bytes;       /* per-message payload bound         */
    uint32_t local_recipient_id;      /* this runtime's recipient id       */
    bool     require_recipient_match; /* reject messages addressed elsewhere */
    bool     require_monotonic_sequence; /* enforce increasing per-sender seq */
} WuBuOSSenderAuthCfg;

typedef struct {
    uint32_t sender_id;
    uint32_t recipient_id;
    uint32_t key_id;
    uint64_t sequence;                /* per-sender monotonic sequence     */
    uint64_t nonce;                   /* replay-ledger nonce               */
    bool     is_instruction;          /* payload claims to be an instruction */
    const uint8_t *payload;
    size_t   payload_len;
    uint8_t  mac[WUBU_OS_SENDER_AUTH_MAC_BYTES];
} WuBuOSSenderAuthEnvelope;

/* Deterministic decision record (wizard-training trace). */
typedef struct {
    uint64_t index;
    uint32_t decision;                /* WuBuOSSenderAuthDecision          */
    uint32_t sender_id;
    uint32_t recipient_id;
    uint32_t key_id;
    uint64_t sequence;
    uint64_t nonce;
    uint64_t payload_len;
    uint64_t prior_last_sequence;
    uint8_t  payload_sha256[WUBU_OS_SENDER_AUTH_DIGEST_BYTES];
    uint8_t  expected_mac[WUBU_OS_SENDER_AUTH_MAC_BYTES];
    uint8_t  presented_mac[WUBU_OS_SENDER_AUTH_MAC_BYTES];
    bool     is_instruction;
    bool     accepted;
    bool     authenticated;           /* MAC verified against a known key  */
    bool     instruction_accepted;    /* accepted AND is_instruction       */
} WuBuOSSenderAuthTrace;

typedef struct {
    uint32_t sender_id;
    uint32_t key_id;
    uint8_t  key[WUBU_OS_SENDER_AUTH_KEY_MAX];
    size_t   key_len;
    bool     active;
    uint64_t last_sequence;
    uint64_t accepted;
    uint64_t rejected;
    uint64_t *nonce_ring;
    size_t   nonce_capacity;
    size_t   nonce_cursor;
    size_t   nonce_count;
} WuBuOSSenderAuthSender;

typedef struct {
    WuBuOSSenderAuthCfg cfg;
    WuBuOSSenderAuthSender *senders;
    size_t sender_count;
    uint64_t decisions;
    uint64_t accepted;
    uint64_t rejected;
    uint64_t forged_sender_rejected;
    uint64_t replayed_rejected;
    uint64_t unauthenticated_rejected;
    uint64_t unauthenticated_instruction_rejected;
    uint64_t instructions_accepted;
    WuBuOSSenderAuthTrace *trace;
    size_t trace_count;
    size_t trace_next;
    uint8_t trace_digest[WUBU_OS_SENDER_AUTH_DIGEST_BYTES];
    bool trace_digest_active;
    bool ready;
} WuBuOSSenderAuth;

void wubu_os_sender_auth_default_config(WuBuOSSenderAuthCfg *cfg);
int  wubu_os_sender_auth_validate_config(const WuBuOSSenderAuthCfg *cfg);
int  wubu_os_sender_auth_init(WuBuOSSenderAuth *auth,
                              const WuBuOSSenderAuthCfg *cfg);
void wubu_os_sender_auth_destroy(WuBuOSSenderAuth *auth);

/* Register a sender key.  A sender id may be registered once. */
int  wubu_os_sender_auth_register_sender(WuBuOSSenderAuth *auth,
                                         uint32_t sender_id, uint32_t key_id,
                                         const void *key, size_t key_len);

/* Sender-side helper: compute the envelope MAC with the registered key. */
int  wubu_os_sender_auth_sign(WuBuOSSenderAuth *auth,
                              WuBuOSSenderAuthEnvelope *env);

/* Receive path.  Authenticates the sender and validates replay state before
 * the payload is accepted.  On any rejection the payload is not copied into
 * out_payload and out_payload_len is set to zero. */
int  wubu_os_sender_auth_receive(WuBuOSSenderAuth *auth,
                                 const WuBuOSSenderAuthEnvelope *env,
                                 uint8_t *out_payload, size_t out_capacity,
                                 size_t *out_payload_len,
                                 WuBuOSSenderAuthTrace *out_trace);

size_t wubu_os_sender_auth_trace_count(const WuBuOSSenderAuth *auth);
const WuBuOSSenderAuthTrace *wubu_os_sender_auth_trace_at(
    const WuBuOSSenderAuth *auth, size_t chronological_index);
int  wubu_os_sender_auth_trace_digest(const WuBuOSSenderAuth *auth,
                                      uint8_t out[WUBU_OS_SENDER_AUTH_DIGEST_BYTES]);
int  wubu_os_sender_auth_trace_to_json(const WuBuOSSenderAuthTrace *trace,
                                       char *buf, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_SENDER_AUTH_H */
