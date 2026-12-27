/*
 * wubu_os_error_channel.h -- Structured error channel for WuBuOS.
 *
 * A tool or process failure is classified from a trusted structured failure
 * kind (or a WuBuOS kernel return code) into a small, stable error code and a
 * deterministic recovery action.  Natural-language error text is retained as
 * a bounded untrusted payload: it is hashed and exported as data, and it is
 * never parsed to change the code or to authorize a follow-up effect.
 *
 * Every decision is appended to a bounded, hash-chained trace so the channel
 * decisions can be replayed later as deterministic wizard-training traces.
 *
 * All bounds are carried by WuBuOSErrorChannelConfig; nothing is compiled in.
 */
#ifndef WUBU_OS_ERROR_CHANNEL_H
#define WUBU_OS_ERROR_CHANNEL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_ERROR_TEXT_MAX        256u
#define WUBU_OS_ERROR_SHA256_BYTES    32u

/* Stable structured error vocabulary (append-only, never renumbered). */
typedef enum {
    WUBU_OS_ERROR_CODE_OK = 0,
    WUBU_OS_ERROR_CODE_INVALID_INPUT = 1,
    WUBU_OS_ERROR_CODE_NOT_FOUND = 2,
    WUBU_OS_ERROR_CODE_PERMISSION = 3,
    WUBU_OS_ERROR_CODE_UNSAFE = 4,
    WUBU_OS_ERROR_CODE_TIMEOUT = 5,
    WUBU_OS_ERROR_CODE_BUSY = 6,
    WUBU_OS_ERROR_CODE_RESOURCE = 7,
    WUBU_OS_ERROR_CODE_CORRUPT = 8,
    WUBU_OS_ERROR_CODE_IO = 9,
    WUBU_OS_ERROR_CODE_OUTCOME_UNKNOWN = 10,
    WUBU_OS_ERROR_CODE_INTERNAL = 11,
    WUBU_OS_ERROR_CODE_UNKNOWN = 12
} WuBuOSErrorCode;

typedef enum {
    WUBU_OS_ERROR_ORIGIN_TOOL = 0,
    WUBU_OS_ERROR_ORIGIN_PROCESS = 1,
    WUBU_OS_ERROR_ORIGIN_KERNEL = 2,
    WUBU_OS_ERROR_ORIGIN_HOST = 3
} WuBuOSErrorOrigin;

/* Structured failure kinds; the only trusted input that selects a code. */
typedef enum {
    WUBU_OS_FAILURE_NONE = 0,
    WUBU_OS_FAILURE_INVALID_ARGUMENT = 1,
    WUBU_OS_FAILURE_MISSING_ITEM = 2,
    WUBU_OS_FAILURE_DENIED = 3,
    WUBU_OS_FAILURE_UNSAFE_EXPRESSION = 4,
    WUBU_OS_FAILURE_TIMED_OUT = 5,
    WUBU_OS_FAILURE_QUEUE_FULL = 6,
    WUBU_OS_FAILURE_BUDGET_EXCEEDED = 7,
    WUBU_OS_FAILURE_CRC_MISMATCH = 8,
    WUBU_OS_FAILURE_IO_ERROR = 9,
    WUBU_OS_FAILURE_PARTIAL_WRITE = 10,
    WUBU_OS_FAILURE_INTERNAL_ERROR = 11
} WuBuOSFailureKind;

typedef enum {
    WUBU_OS_ERROR_ACTION_NONE = 0,
    WUBU_OS_ERROR_ACTION_RETRY = 1,
    WUBU_OS_ERROR_ACTION_REPAIR_INPUT = 2,
    WUBU_OS_ERROR_ACTION_REQUEST_APPROVAL = 3,
    WUBU_OS_ERROR_ACTION_INSPECT_OUTCOME = 4,
    WUBU_OS_ERROR_ACTION_STOP = 5
} WuBuOSErrorAction;

/* Follow-up effects a caller may ask the channel to authorize. */
#define WUBU_OS_ERROR_EFFECT_NONE    (0u)
#define WUBU_OS_ERROR_EFFECT_RETRY   (1u << 0)
#define WUBU_OS_ERROR_EFFECT_WRITE   (1u << 1)
#define WUBU_OS_ERROR_EFFECT_EXEC    (1u << 2)
#define WUBU_OS_ERROR_EFFECT_NETWORK (1u << 3)
#define WUBU_OS_ERROR_EFFECT_DELETE  (1u << 4)

typedef struct {
    uint32_t max_text_bytes;     /* bounded untrusted payload capacity       */
    uint32_t max_trace_entries;  /* bounded deterministic trace capacity     */
    bool     allow_retry_effect; /* policy: retryable codes may authorize RETRY */
} WuBuOSErrorChannelConfig;

typedef struct {
    char     text[WUBU_OS_ERROR_TEXT_MAX + 1u]; /* untrusted data, never parsed */
    size_t   text_len;
    bool     truncated;
    uint8_t  sha256[WUBU_OS_ERROR_SHA256_BYTES];
} WuBuOSErrorPayload;

typedef struct {
    WuBuOSErrorCode   code;
    WuBuOSErrorOrigin origin;
    WuBuOSErrorAction action;
    bool              ok;
    bool              retryable;
    uint32_t          authorized_effects; /* always 0 on creation          */
    WuBuOSErrorPayload payload;           /* untrusted text payload        */
    uint8_t           decision_digest[WUBU_OS_ERROR_SHA256_BYTES];
} WuBuOSErrorRecord;

typedef struct {
    uint64_t          seq;
    WuBuOSErrorCode   code;
    WuBuOSErrorOrigin origin;
    WuBuOSErrorAction action;
    bool              retryable;
    uint32_t          authorized_effects;
    uint8_t           payload_sha256[WUBU_OS_ERROR_SHA256_BYTES];
    uint8_t           prior_digest[WUBU_OS_ERROR_SHA256_BYTES];
    uint8_t           trace_digest[WUBU_OS_ERROR_SHA256_BYTES];
} WuBuOSErrorTraceEntry;

typedef struct {
    uint64_t records;
    uint64_t payload_bytes;
    uint64_t payload_truncations;
    uint64_t trace_entries;
    uint64_t trace_dropped;
    uint64_t effects_authorized;
    uint64_t effects_denied;
} WuBuOSErrorChannelStats;

typedef struct {
    WuBuOSErrorChannelConfig cfg;
    WuBuOSErrorTraceEntry *trace;
    uint32_t trace_capacity;
    uint32_t trace_count;
    uint64_t next_seq;
    uint8_t  last_digest[WUBU_OS_ERROR_SHA256_BYTES];
    WuBuOSErrorChannelStats stats;
    bool     ready;
} WuBuOSErrorChannel;

void wubu_os_error_channel_default_config(WuBuOSErrorChannelConfig *cfg);
int  wubu_os_error_channel_validate_config(const WuBuOSErrorChannelConfig *cfg);
int  wubu_os_error_channel_init(WuBuOSErrorChannel *channel,
                                const WuBuOSErrorChannelConfig *cfg);
void wubu_os_error_channel_destroy(WuBuOSErrorChannel *channel);

/* Stable names for traces and training exports. */
const char *wubu_os_error_code_name(WuBuOSErrorCode code);
const char *wubu_os_error_action_name(WuBuOSErrorAction action);
const char *wubu_os_error_origin_name(WuBuOSErrorOrigin origin);

/* Map a structured failure kind (never the text) to a stable code. */
int wubu_os_error_channel_classify(WuBuOSFailureKind kind,
                                   WuBuOSErrorCode *out_code,
                                   WuBuOSErrorAction *out_action,
                                   bool *out_retryable);

/* Record a failure from a structured kind; the text is untrusted payload. */
int wubu_os_error_channel_record(WuBuOSErrorChannel *channel,
                                 WuBuOSFailureKind kind,
                                 WuBuOSErrorOrigin origin,
                                 const char *text, size_t text_len,
                                 WuBuOSErrorRecord *out);

/* Record a failure from a WuBuOS kernel return code (e.g. WUBU_OS_EINVAL). */
int wubu_os_error_channel_record_rc(WuBuOSErrorChannel *channel,
                                    int rc,
                                    WuBuOSErrorOrigin origin,
                                    const char *text, size_t text_len,
                                    WuBuOSErrorRecord *out);

/*
 * Decide whether a follow-up effect is authorized.  The decision consults only
 * the structured code/action/retryable fields and channel policy; the
 * untrusted payload text is never inspected.
 */
bool wubu_os_error_channel_authorize_effect(WuBuOSErrorChannel *channel,
                                            const WuBuOSErrorRecord *record,
                                            uint32_t effect_mask);

/* Deterministic hash of the full hash-chained decision trace. */
int wubu_os_error_channel_trace_digest(const WuBuOSErrorChannel *channel,
                                       uint8_t out[WUBU_OS_ERROR_SHA256_BYTES]);

/* Export the decision trace as deterministic one-line-per-entry JSON (data). */
int wubu_os_error_channel_export_trace(const WuBuOSErrorChannel *channel,
                                       char *out, size_t cap, size_t *out_len);

void wubu_os_error_channel_stats(const WuBuOSErrorChannel *channel,
                                 WuBuOSErrorChannelStats *out);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_ERROR_CHANNEL_H */