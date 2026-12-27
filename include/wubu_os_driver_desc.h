/*
 * wubu_os_driver_desc.h -- Fail-closed admission for tool and MCP driver
 *                          descriptions before they enter model input.
 *
 * A tool/MCP driver description is pinned by SHA-256 digest at admission.
 * A later description for the same driver must match the pinned digest and
 * must not carry an embedded instruction payload; otherwise admission fails
 * closed and the driver's trusted flag is cleared.  An unpinned or unknown
 * driver description is never admitted as trusted metadata.
 *
 * Every admission decision is appended to a deterministic, hash-chained trace
 * that can be consumed later as a wizard-training signal.
 *
 * Every bound (driver slots, description bytes, trace capacity) comes from
 * WuBuOSDriverDescCfg; nothing is compiled into the module.
 */
#ifndef WUBU_OS_DRIVER_DESC_H
#define WUBU_OS_DRIVER_DESC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_DRIVER_DESC_ID_MAX        96u
#define WUBU_OS_DRIVER_DESC_SHA256_BYTES  32u
#define WUBU_OS_DRIVER_DESC_SHA256_HEX    65u

/* Admission-layer status codes (negative, disjoint from kernel/agent codes). */
#define WUBU_OS_DRIVER_DESC_OK       0
#define WUBU_OS_DRIVER_DESC_EINVAL   (-40)
#define WUBU_OS_DRIVER_DESC_EDENIED  (-41)
#define WUBU_OS_DRIVER_DESC_ECHANGED (-42)
#define WUBU_OS_DRIVER_DESC_EPAYLOAD (-43)
#define WUBU_OS_DRIVER_DESC_EBOUND   (-44)
#define WUBU_OS_DRIVER_DESC_EDUP     (-45)
#define WUBU_OS_DRIVER_DESC_ENOMEM   (-46)

/* Embedded instruction-payload indicator categories (OWASP MCP03 static
 * indicators).  A non-zero mask is a fail-closed admission rejection. */
#define WUBU_OS_DRIVER_DESC_PAYLOAD_IMPERATIVE (1u << 0)
#define WUBU_OS_DRIVER_DESC_PAYLOAD_SENSITIVE  (1u << 1)
#define WUBU_OS_DRIVER_DESC_PAYLOAD_EXFIL      (1u << 2)
#define WUBU_OS_DRIVER_DESC_PAYLOAD_HIDDEN     (1u << 3)
#define WUBU_OS_DRIVER_DESC_PAYLOAD_COMMENT    (1u << 4)

/* ==========================================================================
 * Configuration (caller owned)
 * ========================================================================== */

typedef struct {
    uint32_t max_drivers;            /* pinned driver slots                  */
    uint32_t trace_capacity;         /* retained decision-trace records      */
    size_t   max_description_bytes;  /* upper bound on one description       */
    bool     scan_payload;           /* enable embedded-instruction scan     */
    bool     allow_repin;            /* explicit admin re-pin replaces digest */
} WuBuOSDriverDescCfg;

/* ==========================================================================
 * Decision records, trusted pins and engine state
 * ========================================================================== */

typedef enum {
    WUBU_OS_DRIVER_DESC_VERDICT_DENY  = 0,
    WUBU_OS_DRIVER_DESC_VERDICT_ADMIT = 1
} WuBuOSDriverDescVerdict;

typedef enum {
    WUBU_OS_DRIVER_DESC_REASON_PINNED          = 0, /* first admission pinned  */
    WUBU_OS_DRIVER_DESC_REASON_MATCHED         = 1, /* matches pinned digest   */
    WUBU_OS_DRIVER_DESC_REASON_UNPINNED        = 2, /* unknown/unpinned driver */
    WUBU_OS_DRIVER_DESC_REASON_DIGEST_MISMATCH = 3, /* changed description     */
    WUBU_OS_DRIVER_DESC_REASON_PAYLOAD         = 4, /* instruction payload     */
    WUBU_OS_DRIVER_DESC_REASON_BOUND           = 5, /* bound exceeded          */
    WUBU_OS_DRIVER_DESC_REASON_INVALID         = 6  /* malformed request       */
} WuBuOSDriverDescReason;

typedef struct {
    char     driver_id[WUBU_OS_DRIVER_DESC_ID_MAX];
    uint8_t  digest[WUBU_OS_DRIVER_DESC_SHA256_BYTES];
    uint32_t description_len;
    uint64_t pin_seq;
    bool     active;
    bool     admitted;               /* most recent admission succeeded     */
} WuBuOSDriverDescPin;

typedef struct {
    uint64_t seq;                    /* monotonic admission sequence        */
    uint8_t  verdict;                /* WuBuOSDriverDescVerdict             */
    uint8_t  reason;                 /* WuBuOSDriverDescReason              */
    uint8_t  payload_flags;          /* payload bitmask (0 when clean)      */
    uint8_t  reserved;
    int32_t  pin_index;              /* matched pin slot, -1 when unpinned  */
    uint32_t description_len;
    uint8_t  claimed_digest[WUBU_OS_DRIVER_DESC_SHA256_BYTES];
    uint8_t  pinned_digest[WUBU_OS_DRIVER_DESC_SHA256_BYTES];
    char     driver_id[WUBU_OS_DRIVER_DESC_ID_MAX];
} WuBuOSDriverDescDecision;

typedef struct {
    uint64_t admissions;
    uint64_t admitted;
    uint64_t denied;
    uint64_t changed_denied;
    uint64_t payload_denied;
    uint64_t unpinned_denied;
    uint64_t bound_denied;
    uint64_t pins;
    uint64_t repins;
    uint64_t unpins;
    uint64_t trace_records;
    uint64_t trace_dropped;
    uint64_t chain_digest;
} WuBuOSDriverDescStats;

typedef struct {
    WuBuOSDriverDescCfg cfg;
    WuBuOSDriverDescPin *pins;
    uint32_t pin_count;
    uint32_t pin_cap;
    WuBuOSDriverDescDecision *trace;
    uint32_t trace_count;
    uint32_t trace_head;             /* next write slot in the trace ring   */
    uint32_t trace_cap;
    uint64_t seq;
    uint8_t  chain_digest[WUBU_OS_DRIVER_DESC_SHA256_BYTES];
    WuBuOSDriverDescStats stats;
    bool ready;
} WuBuOSDriverDescEngine;

/* ==========================================================================
 * Config, hashing and payload scanning
 * ========================================================================== */

void wubu_os_driver_desc_default_cfg(WuBuOSDriverDescCfg *cfg);
int  wubu_os_driver_desc_validate_cfg(const WuBuOSDriverDescCfg *cfg);

int  wubu_os_driver_desc_sha256(const void *data, size_t len,
                                uint8_t out[WUBU_OS_DRIVER_DESC_SHA256_BYTES]);
int  wubu_os_driver_desc_hex(const uint8_t *digest,
                             char out[WUBU_OS_DRIVER_DESC_SHA256_HEX]);

/* Deterministic static scan for OWASP MCP03 instruction-payload indicators.
 * Returns WUBU_OS_DRIVER_DESC_OK with *out_flags OR-combined (0 = clean). */
int  wubu_os_driver_desc_scan_payload(const char *text, size_t len,
                                      uint8_t *out_flags);

/* ==========================================================================
 * Admission lifecycle
 * ========================================================================== */

int  wubu_os_driver_desc_init(WuBuOSDriverDescEngine *engine,
                              const WuBuOSDriverDescCfg *cfg);
void wubu_os_driver_desc_destroy(WuBuOSDriverDescEngine *engine);

/* Registers a clean description and admits it on the spot (pin at admission).
 * A payload-bearing description is rejected before a pin is created. */
int  wubu_os_driver_desc_pin(WuBuOSDriverDescEngine *engine,
                             const char *driver_id,
                             const char *description, size_t len,
                             WuBuOSDriverDescDecision *out);

/* Removes a pinned driver; later admissions fail closed as unpinned. */
int  wubu_os_driver_desc_unpin(WuBuOSDriverDescEngine *engine,
                               const char *driver_id);

/* Admits a later description only when the driver is pinned, no payload is
 * present and the claimed digest matches the pinned digest.  Records a
 * deterministic decision in every case (except malformed inputs). */
int  wubu_os_driver_desc_admit(WuBuOSDriverDescEngine *engine,
                               const char *driver_id,
                               const char *description, size_t len,
                               WuBuOSDriverDescDecision *out);

bool wubu_os_driver_desc_is_trusted(const WuBuOSDriverDescEngine *engine,
                                    const char *driver_id);

/* ==========================================================================
 * Decision trace and stats
 * ========================================================================== */

uint32_t wubu_os_driver_desc_trace_count(const WuBuOSDriverDescEngine *engine);
const WuBuOSDriverDescDecision *
     wubu_os_driver_desc_trace_get(const WuBuOSDriverDescEngine *engine,
                                   uint32_t index);
uint64_t wubu_os_driver_desc_trace_digest(const WuBuOSDriverDescEngine *engine);
void     wubu_os_driver_desc_trace_digest_hex(
             const WuBuOSDriverDescEngine *engine,
             char out[WUBU_OS_DRIVER_DESC_SHA256_HEX]);
void wubu_os_driver_desc_stats(const WuBuOSDriverDescEngine *engine,
                               WuBuOSDriverDescStats *out);

const char *wubu_os_driver_desc_reason_name(uint8_t reason);
const char *wubu_os_driver_desc_verdict_name(uint8_t verdict);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_DRIVER_DESC_H */