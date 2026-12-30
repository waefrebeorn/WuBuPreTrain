/*
 * wubu_os_config_integrity.h -- Session-start integrity for WuBuOS memory and
 *                               configuration artifacts.
 *
 * At session start a WuBuOS agent reloads two persistent artifacts: its
 * configuration (operating rules, tool/model allowlists, endpoints) and its
 * memory (notes that outlive the session).  Both are writable by the agent
 * itself, so the bytes alone cannot be treated as trusted startup state.
 *
 * This module verifies those bytes against a caller-supplied integrity key
 * using HMAC-SHA256 domain-separated per artifact kind and name.  A seal
 * records the content MAC, the content length, a monotonic owner generation
 * and the author that produced it.  An owner-wide seal is trusted only when
 * the keyed MAC matches; a seal written by the agent is always rejected as
 * agent-rewritten, even when the MAC matches.  A missing seal or a mismatched
 * MAC is rejected as untrusted.
 *
 * A seal also carries a caller-owned monotonic generation.  The verifier
 * compares it against a caller-supplied freshness floor and rejects anything
 * below that floor as rolled back, so restoring an older legitimately
 * owner-sealed artifact is not trusted startup state.
 *
 * Every verification produces a deterministic WuBuOSConfigIntegrityDecision
 * (and a session trace digest) so the decision can be replayed as a
 * wizard-training trace.  This module does not reimplement resume provenance,
 * schedule restore, versioned memory or note provenance.
 *
 * All key material, artifact bytes and artifact names are supplied by the
 * caller; nothing is compiled into the module.
 */
#ifndef WUBU_OS_CONFIG_INTEGRITY_H
#define WUBU_OS_CONFIG_INTEGRITY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES 32u
#define WUBU_OS_CONFIG_INTEGRITY_NAME_MAX  128u
#define WUBU_OS_CONFIG_INTEGRITY_MAX_ARTIFACTS 2u

/* Integrity-layer status codes (negative, disjoint from kernel codes). */
#define WUBU_OS_CONFIG_INTEGRITY_OK          0
#define WUBU_OS_CONFIG_INTEGRITY_EBADKEY    (-20)
#define WUBU_OS_CONFIG_INTEGRITY_EFORMAT    (-21)
#define WUBU_OS_CONFIG_INTEGRITY_EMISSING   (-22)
#define WUBU_OS_CONFIG_INTEGRITY_ETAMPER    (-23)
#define WUBU_OS_CONFIG_INTEGRITY_EREWRITTEN (-24)
#define WUBU_OS_CONFIG_INTEGRITY_EROLLBACK  (-25)

typedef enum {
    WUBU_OS_CONFIG_INTEGRITY_KIND_CONFIG = 1,
    WUBU_OS_CONFIG_INTEGRITY_KIND_MEMORY = 2
} WuBuOSConfigIntegrityKind;

typedef enum {
    WUBU_OS_CONFIG_INTEGRITY_AUTHOR_OWNER = 1,
    WUBU_OS_CONFIG_INTEGRITY_AUTHOR_AGENT = 2
} WuBuOSConfigIntegrityAuthor;

typedef enum {
    WUBU_OS_CONFIG_INTEGRITY_DECISION_TRUSTED = 1,
    WUBU_OS_CONFIG_INTEGRITY_DECISION_MISSING = 2,
    WUBU_OS_CONFIG_INTEGRITY_DECISION_REWRITTEN = 3,
    WUBU_OS_CONFIG_INTEGRITY_DECISION_TAMPERED = 4,
    WUBU_OS_CONFIG_INTEGRITY_DECISION_BAD_KEY = 5,
    WUBU_OS_CONFIG_INTEGRITY_DECISION_BAD_FORMAT = 6,
    WUBU_OS_CONFIG_INTEGRITY_DECISION_ROLLED_BACK = 7
} WuBuOSConfigIntegrityDecisionCode;

/* Caller-supplied key bytes; never stored or copied into a seal. */
typedef struct {
    const uint8_t *bytes;
    size_t len;
} WuBuOSConfigIntegrityKey;

/* Integrity seal produced by an owner-side tool or by the agent itself. */
typedef struct {
    uint32_t kind;                                     /* WuBuOSConfigIntegrityKind  */
    uint32_t author;                                   /* WuBuOSConfigIntegrityAuthor*/
    uint64_t generation;                               /* monotonic owner generation */
    uint64_t content_len;                              /* sealed artifact byte length*/
    uint8_t  content_mac[WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES];
    uint8_t  seal_mac[WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES];
    char     name[WUBU_OS_CONFIG_INTEGRITY_NAME_MAX];
} WuBuOSConfigIntegritySeal;

/* Deterministic per-artifact verification decision (wizard-training trace). */
typedef struct {
    uint32_t kind;
    uint32_t code;                                     /* decision code            */
    uint32_t author;
    bool     trusted;
    uint64_t generation;
    uint64_t content_len;
    uint8_t  expected_mac[WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES];
    uint8_t  actual_mac[WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES];
} WuBuOSConfigIntegrityDecision;

typedef struct {
    const void *config_bytes;
    size_t config_len;
    const char *config_name;
    const WuBuOSConfigIntegritySeal *config_seal;      /* NULL means missing       */
    uint64_t config_min_generation;                    /* freshness floor, 0 = none*/

    bool memory_present;
    const void *memory_bytes;
    size_t memory_len;
    const char *memory_name;
    const WuBuOSConfigIntegritySeal *memory_seal;      /* NULL means missing       */
    uint64_t memory_min_generation;                    /* freshness floor, 0 = none*/
} WuBuOSConfigIntegritySessionInput;

typedef struct {
    bool config_trusted;
    bool memory_trusted;
    uint32_t decision_count;
    WuBuOSConfigIntegrityDecision decisions[WUBU_OS_CONFIG_INTEGRITY_MAX_ARTIFACTS];
    uint8_t trace_digest[WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES];
} WuBuOSConfigIntegritySessionResult;

/* Plain HMAC-SHA256 helper (RFC 2104) for keyed integrity checks. */
int wubu_os_config_integrity_hmac_sha256(const void *key, size_t key_len,
                                         const void *data, size_t data_len,
                                         uint8_t out[WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES]);

/* Domain-separated artifact MAC used by seals. */
int wubu_os_config_integrity_mac(const WuBuOSConfigIntegrityKey *key,
                                 const char *domain, const char *name,
                                 const void *data, size_t data_len,
                                 uint8_t out[WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES]);

/* Create a seal for the supplied bytes.  The author is recorded verbatim;
 * the session-start loader rejects agent-authored seals by design.  The
 * seal is minted at generation 0 (no freshness claim). */
int wubu_os_config_integrity_seal(const WuBuOSConfigIntegrityKey *key,
                                  uint32_t kind, uint32_t author,
                                  const char *name,
                                  const void *bytes, size_t len,
                                  WuBuOSConfigIntegritySeal *out);

/* Create a seal at a caller-chosen monotonic owner generation.  The
 * generation is bound into both keyed MACs so it cannot be edited without
 * the key. */
int wubu_os_config_integrity_seal_generation(const WuBuOSConfigIntegrityKey *key,
                                             uint32_t kind, uint32_t author,
                                             uint64_t generation,
                                             const char *name,
                                             const void *bytes, size_t len,
                                             WuBuOSConfigIntegritySeal *out);

/* Verify one artifact.  Fills a deterministic decision for every outcome,
 * including missing seals, key errors and malformed inputs. */
int wubu_os_config_integrity_verify(const WuBuOSConfigIntegrityKey *key,
                                    uint32_t kind, const char *name,
                                    const void *bytes, size_t len,
                                    const WuBuOSConfigIntegritySeal *seal,
                                    WuBuOSConfigIntegrityDecision *out);

/* Verify one artifact against a freshness floor.  A seal whose generation is
 * below min_generation is rejected as rolled_back even when both MACs are
 * valid; min_generation 0 accepts any generation. */
int wubu_os_config_integrity_verify_fresh(const WuBuOSConfigIntegrityKey *key,
                                          uint32_t kind, const char *name,
                                          const void *bytes, size_t len,
                                          const WuBuOSConfigIntegritySeal *seal,
                                          uint64_t min_generation,
                                          WuBuOSConfigIntegrityDecision *out);

/* Session-start loader: verifies configuration (required) and memory
 * (optional when memory_present is false) before trusting startup state. */
int wubu_os_config_integrity_session_start(const WuBuOSConfigIntegrityKey *key,
                                           const WuBuOSConfigIntegritySessionInput *in,
                                           WuBuOSConfigIntegritySessionResult *out);

/* Recompute the canonical trace digest for a stored session result. */
int wubu_os_config_integrity_trace_digest(const WuBuOSConfigIntegritySessionResult *result,
                                          uint8_t out[WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES]);

const char *wubu_os_config_integrity_decision_name(uint32_t code);
const char *wubu_os_config_integrity_kind_name(uint32_t kind);
const char *wubu_os_config_integrity_author_name(uint32_t author);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_CONFIG_INTEGRITY_H */
