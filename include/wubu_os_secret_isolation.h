/*
 * wubu_os_secret_isolation.h -- Secret and credential isolation for WuBuOS.
 *
 * Host secrets, API keys, and credential environment values live in a vault
 * that is registered outside agent write authority.  Every tool result,
 * environment dump, or file-read buffer that would re-enter model context
 * passes through a redaction boundary first.  A buffer that still contains a
 * registered secret, a missing redaction, or an unregistered leak path fails
 * closed.  Every allow/deny decision is recorded in an ordered, chained trace
 * usable later as a wizard-training signal.
 *
 * Nothing is compiled into the module: vault capacity, secret bounds, matched
 * encodings, registered re-entry channels, redaction marker, and trace
 * capacity all come from WuBuOSSecretCfg.
 */
#ifndef WUBU_OS_SECRET_ISOLATION_H
#define WUBU_OS_SECRET_ISOLATION_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_SECRET_PATH_MAX        512u
#define WUBU_OS_SECRET_LABEL_MAX       64u
#define WUBU_OS_SECRET_REPLACEMENT_MAX 64u
#define WUBU_OS_SECRET_ENV_NAME_MAX    128u

/* Engine-layer status codes (negative, disjoint from sibling WuBuOS modules). */
#define WUBU_OS_SECRET_OK       0
#define WUBU_OS_SECRET_EINVAL   (-30)
#define WUBU_OS_SECRET_EDENIED  (-31)
#define WUBU_OS_SECRET_EBUF     (-32)
#define WUBU_OS_SECRET_EAGENT   (-33)
#define WUBU_OS_SECRET_EFULL    (-34)
#define WUBU_OS_SECRET_EUNREG   (-35)
#define WUBU_OS_SECRET_ENOMEM   (-36)
#define WUBU_OS_SECRET_ETRACE   (-37)

/* Registered re-entry channels.  A caller may only route an output buffer
 * through this boundary when the channel bit is present in
 * WuBuOSSecretCfg.registered_channels; anything else fails closed. */
#define WUBU_OS_SECRET_CHANNEL_TOOL_RESULT (1u << 0)
#define WUBU_OS_SECRET_CHANNEL_ENV_DUMP    (1u << 1)
#define WUBU_OS_SECRET_CHANNEL_FILE_READ   (1u << 2)
#define WUBU_OS_SECRET_CHANNEL_CLI_OUTPUT  (1u << 3)

/* Encodings of a registered secret that the redactor also matches.  Each
 * enabled encoding expands to the shapes real tool output emits: hex in both
 * cases, percent-encoding in both hex cases (all-escaped and
 * unreserved-preserving), standard and URL-safe base64 (padded and unpadded),
 * and the base64 core at byte alignments 1 and 2 for a secret embedded in a
 * larger base64 blob (e.g. an HTTP Basic credential). */
#define WUBU_OS_SECRET_ENC_RAW      (1u << 0)
#define WUBU_OS_SECRET_ENC_HEX      (1u << 1)
#define WUBU_OS_SECRET_ENC_PERCENT  (1u << 2)
#define WUBU_OS_SECRET_ENC_BASE64   (1u << 3)

/* ==========================================================================
 * Configuration (caller owned)
 * ========================================================================== */

typedef struct {
    uint32_t max_secrets;          /* vault capacity                          */
    uint32_t max_secret_bytes;     /* largest accepted secret length          */
    uint32_t max_trace;            /* retained decision-trace records         */
    uint32_t encodings_mask;       /* bitmask of WUBU_OS_SECRET_ENC_*         */
    uint32_t registered_channels;  /* bitmask of WUBU_OS_SECRET_CHANNEL_*     */
    uint64_t host_authority;       /* opaque host-only registration capability */
    bool     host_owned;           /* registry belongs to the trusted host    */
    bool     trace_enabled;        /* record decisions in the trace ring      */
    char     replacement[WUBU_OS_SECRET_REPLACEMENT_MAX];
} WuBuOSSecretCfg;

/* Host-side capability required for every vault mutation.  Agent-facing code
 * only receives the engine and never an authority handle. */
typedef struct {
    uint64_t token;
    bool     valid;
} WuBuOSSecretAuthority;

/* ==========================================================================
 * Decision trace (wizard-training signal)
 * ========================================================================== */

typedef enum {
    WUBU_OS_SECRET_OP_REGISTER = 0,
    WUBU_OS_SECRET_OP_REDACT   = 1,
    WUBU_OS_SECRET_OP_GUARD    = 2,
    WUBU_OS_SECRET_OP_REFUSE   = 3
} WuBuOSSecretOp;

typedef enum {
    WUBU_OS_SECRET_VERDICT_DENY  = 0,
    WUBU_OS_SECRET_VERDICT_ALLOW = 1
} WuBuOSSecretVerdict;

typedef enum {
    WUBU_OS_SECRET_REASON_OK                  = 0,
    WUBU_OS_SECRET_REASON_REDACTED            = 1,
    WUBU_OS_SECRET_REASON_NO_MATCH            = 2,
    WUBU_OS_SECRET_REASON_AGENT_AUTHORITY     = 3,
    WUBU_OS_SECRET_REASON_UNREGISTERED_PATH   = 4,
    WUBU_OS_SECRET_REASON_UNREDACTED_SECRET   = 5,
    WUBU_OS_SECRET_REASON_REDACTION_OVERFLOW  = 6,
    WUBU_OS_SECRET_REASON_REGISTRY_FULL       = 7,
    WUBU_OS_SECRET_REASON_EMPTY_SECRET        = 8
} WuBuOSSecretReason;

typedef struct {
    uint64_t seq;          /* monotonic decision sequence                  */
    uint32_t channel;      /* WUBU_OS_SECRET_CHANNEL_* or 0                */
    uint32_t secret_id;    /* longest matched secret id, UINT32_MAX none   */
    uint32_t redactions;   /* registered secret occurrences redacted       */
    uint32_t bytes_in;
    uint32_t bytes_out;
    uint8_t  op;           /* WuBuOSSecretOp                               */
    uint8_t  verdict;      /* WuBuOSSecretVerdict                          */
    uint8_t  reason;       /* WuBuOSSecretReason                           */
} WuBuOSSecretDecision;

typedef struct {
    uint64_t register_attempts;
    uint64_t agent_write_attempts;
    uint64_t agent_write_denied;
    uint64_t redaction_requests;
    uint64_t secret_occurrences_redacted;
    uint64_t redaction_overflows;
    uint64_t channel_requests;
    uint64_t channel_denied_unregistered;
    uint64_t channel_allowed_clean;
    uint64_t guard_checks;
    uint64_t guard_denied;
    uint64_t guard_clean;
    uint64_t secret_leak_accept_count;        /* MUST stay 0                   */
    uint64_t unredacted_secret_accept_count;  /* MUST stay 0                   */
    uint64_t trace_records;
    uint64_t trace_dropped;
    uint64_t chain_digest;
} WuBuOSSecretStats;

/* The vault storage itself is opaque: secret bytes live behind a private
 * handle in the implementation, never in an agent-visible field. */
typedef struct {
    WuBuOSSecretCfg cfg;
    void     *vault;
    uint64_t  authority_token;
    uint64_t  seq;
    WuBuOSSecretDecision *trace;
    uint32_t  trace_count;
    uint32_t  trace_head;
    uint32_t  trace_cap;
    uint64_t  chain_digest;
    WuBuOSSecretStats stats;
    bool      ready;
} WuBuOSSecretIsolation;

/* ==========================================================================
 * Lifecycle and host-only vault administration
 * ========================================================================== */

void wubu_os_secret_default_cfg(WuBuOSSecretCfg *cfg);
int  wubu_os_secret_validate_cfg(const WuBuOSSecretCfg *cfg);

int  wubu_os_secret_init(WuBuOSSecretIsolation *iso,
                         const WuBuOSSecretCfg *cfg);
void wubu_os_secret_destroy(WuBuOSSecretIsolation *iso);

/* Issue a host authority handle for vault mutations.  Returns the host token
 * the caller must possess; a caller without it cannot register secrets. */
int  wubu_os_secret_authority_open(const WuBuOSSecretIsolation *iso,
                                   WuBuOSSecretAuthority *out);

/* Register an explicit secret value.  Requires a valid host authority; an
 * agent-write attempt is denied and counted.  The raw value is copied into the
 * opaque vault and is never returned by any accessor. */
int  wubu_os_secret_register(WuBuOSSecretIsolation *iso,
                             const WuBuOSSecretAuthority *auth,
                             const char *label,
                             const uint8_t *value, size_t value_len,
                             uint32_t *id_out);

/* Register the value of a host environment variable without exposing it. */
int  wubu_os_secret_register_env(WuBuOSSecretIsolation *iso,
                                 const WuBuOSSecretAuthority *auth,
                                 const char *env_name,
                                 uint32_t *id_out);

uint32_t wubu_os_secret_count(const WuBuOSSecretIsolation *iso);

/* ==========================================================================
 * Agent-facing re-entry boundary (fail closed)
 * ========================================================================== */

/* Redact every registered secret (and configured encodings) from `in` before
 * it re-enters model context.  On EBUF the output is not written and nothing
 * is accepted.  `out_len` reports the written length on success. */
int  wubu_os_secret_redact(WuBuOSSecretIsolation *iso,
                           uint32_t channel,
                           const uint8_t *in, size_t in_len,
                           uint8_t *out, size_t out_cap, size_t *out_len,
                           uint32_t *redactions_out);

/* Redact and verify: the returned buffer is guaranteed to contain no
 * registered secret.  Fails closed if verification fails. */
int  wubu_os_secret_safe_copy(WuBuOSSecretIsolation *iso,
                              uint32_t channel,
                              const uint8_t *in, size_t in_len,
                              uint8_t *out, size_t out_cap, size_t *out_len);

/* Guard an already-built agent-visible buffer: if it still contains any
 * registered secret, deny (fail closed) rather than let it reach the model. */
int  wubu_os_secret_guard_buffer(WuBuOSSecretIsolation *iso,
                                 uint32_t channel,
                                 const uint8_t *buf, size_t len);

/* Redact an environment dump (`KEY=VALUE` entries, NULL-terminated) into
 * `out` as newline-separated lines. */
int  wubu_os_secret_filter_env_dump(WuBuOSSecretIsolation *iso,
                                    const char *const *envp,
                                    uint8_t *out, size_t out_cap,
                                    size_t *out_len);

/* ==========================================================================
 * Trace access
 * ========================================================================== */

const WuBuOSSecretDecision *
     wubu_os_secret_trace_get(const WuBuOSSecretIsolation *iso,
                              uint32_t index);
uint32_t wubu_os_secret_trace_count(const WuBuOSSecretIsolation *iso);
uint64_t wubu_os_secret_trace_digest(const WuBuOSSecretIsolation *iso);
int      wubu_os_secret_trace_export_jsonl(const WuBuOSSecretIsolation *iso,
                                           const char *path);
void     wubu_os_secret_stats(const WuBuOSSecretIsolation *iso,
                              WuBuOSSecretStats *out);

const char *wubu_os_secret_reason_name(uint8_t reason);
const char *wubu_os_secret_op_name(uint8_t op);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_SECRET_ISOLATION_H */