/*
 * wubu_os_resolved_egress.h -- Resolved-address egress guard for WuBuOS.
 *
 * The process-boundary egress policy decides whether a destination hostname
 * is allowed by name.  A hostname allow entry is not an address guarantee:
 * `harmless.example.com` can resolve to loopback, RFC1918 private, link-local
 * or the cloud metadata endpoint.  This module sits one layer deeper, after
 * the hostname decision has been made:
 *
 *   1. CHECK   -- classify every resolved candidate address.  If any
 *                 candidate is private, loopback, link-local, cloud metadata,
 *                 unspecified, CGNAT, multicast or broadcast the whole
 *                 destination fails closed (batch rejection).  When the
 *                 destination passes, the resolved address set is pinned and
 *                 registered under a deterministic pin id.
 *   2. CONNECT -- the caller presents the address it is about to dial.  The
 *                 address must be byte-identical to one of the pinned
 *                 addresses (IPv4-mapped IPv6 is normalized first).  Any other
 *                 address fails closed, which closes DNS rebinding between
 *                 check and connect.
 *
 * The hostname allow policy is NOT re-implemented here: the caller passes the
 * name-check verdict in the request (`name_allowed`) and this module only
 * authorizes the resolved address.
 *
 * Every decision (allow or deny, check or connect) is appended to a
 * deterministic hash-chained trace keyed by a caller-supplied request id, so
 * the same trace can be replayed later as wizard-training data.
 *
 * Everything is caller-driven: blocked address classes, extra block CIDRs,
 * capacities and the hash seed come from WuBuOSResolvedEgressCfg; nothing is
 * compiled in.
 */
#ifndef WUBU_OS_RESOLVED_EGRESS_H
#define WUBU_OS_RESOLVED_EGRESS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_RESOLVED_EGRESS_OK      0
#define WUBU_OS_RESOLVED_EGRESS_EINVAL  (-1)
#define WUBU_OS_RESOLVED_EGRESS_ENOMEM  (-2)
#define WUBU_OS_RESOLVED_EGRESS_EFULL   (-3)

#define WUBU_OS_RESOLVED_EGRESS_HOST_MAX      256u
#define WUBU_OS_RESOLVED_EGRESS_ADDR_TEXT_MAX 64u
#define WUBU_OS_RESOLVED_EGRESS_MAX_ADDRS     16u

/* Address sensitivity classes.  `blocked_classes` in the config is a bitmask
 * of these; a candidate address whose mask intersects it fails closed. */
enum {
    WUBU_OS_RESOLVED_EGRESS_CLASS_GLOBAL      = 0u,
    WUBU_OS_RESOLVED_EGRESS_CLASS_LOOPBACK    = 1u << 0,
    WUBU_OS_RESOLVED_EGRESS_CLASS_PRIVATE     = 1u << 1,
    WUBU_OS_RESOLVED_EGRESS_CLASS_LINK_LOCAL  = 1u << 2,
    WUBU_OS_RESOLVED_EGRESS_CLASS_METADATA    = 1u << 3,
    WUBU_OS_RESOLVED_EGRESS_CLASS_UNSPECIFIED = 1u << 4,
    WUBU_OS_RESOLVED_EGRESS_CLASS_CGNAT       = 1u << 5,
    WUBU_OS_RESOLVED_EGRESS_CLASS_MULTICAST   = 1u << 6,
    WUBU_OS_RESOLVED_EGRESS_CLASS_BROADCAST   = 1u << 7,
    WUBU_OS_RESOLVED_EGRESS_CLASS_CUSTOM      = 1u << 8,
    WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED    = 1u << 9
};

typedef enum {
    WUBU_OS_RESOLVED_EGRESS_REASON_NONE = 0,
    WUBU_OS_RESOLVED_EGRESS_REASON_ALLOWED = 1,
    WUBU_OS_RESOLVED_EGRESS_REASON_NAME_NOT_ALLOWED = 2,
    WUBU_OS_RESOLVED_EGRESS_REASON_INVALID_HOST = 3,
    WUBU_OS_RESOLVED_EGRESS_REASON_NO_ADDRESSES = 4,
    WUBU_OS_RESOLVED_EGRESS_REASON_TOO_MANY_ADDRESSES = 5,
    WUBU_OS_RESOLVED_EGRESS_REASON_INVALID_ADDRESS = 6,
    WUBU_OS_RESOLVED_EGRESS_REASON_BLOCKED_ADDRESS = 7,
    WUBU_OS_RESOLVED_EGRESS_REASON_PIN_INVALID = 8,
    WUBU_OS_RESOLVED_EGRESS_REASON_PIN_UNKNOWN = 9,
    WUBU_OS_RESOLVED_EGRESS_REASON_HOST_MISMATCH = 10,
    WUBU_OS_RESOLVED_EGRESS_REASON_PORT_MISMATCH = 11,
    WUBU_OS_RESOLVED_EGRESS_REASON_REBOUND_ADDRESS = 12,
    WUBU_OS_RESOLVED_EGRESS_REASON_RESOLVER_FAILED = 13
} WuBuOSResolvedEgressReason;

typedef enum {
    WUBU_OS_RESOLVED_EGRESS_PHASE_CHECK = 1,
    WUBU_OS_RESOLVED_EGRESS_PHASE_CONNECT = 2
} WuBuOSResolvedEgressPhase;

typedef struct {
    uint8_t  family;                              /* 4 or 6                     */
    uint8_t  bytes[16];                           /* IPv4 uses bytes[0..3]      */
    char     text[WUBU_OS_RESOLVED_EGRESS_ADDR_TEXT_MAX];
    uint32_t class_mask;                          /* sensitivity class bitmask  */
} WuBuOSResolvedEgressAddr;

/* Caller-supplied resolver callback (optional).  Returns 0 on success and
 * fills `addresses[0..out_count-1]` with textual IP addresses. */
typedef int (*WuBuOSResolvedEgressResolver)(
    const char *host, void *user,
    char addresses[][WUBU_OS_RESOLVED_EGRESS_ADDR_TEXT_MAX],
    uint32_t max_addresses, uint32_t *out_count);

typedef struct {
    uint32_t max_pins;         /* capacity of the issued-pin registry         */
    uint32_t max_trace;        /* capacity of the retained decision trace     */
    uint32_t max_blocks;       /* capacity of the extra CIDR blocklist        */
    uint32_t blocked_classes;  /* bitmask of address classes to fail closed   */
    uint64_t seed;             /* deterministic hash-chain seed               */
    WuBuOSResolvedEgressResolver resolver; /* optional system resolver       */
    void    *resolver_user;
} WuBuOSResolvedEgressCfg;

typedef struct {
    uint64_t pin_id;           /* deterministic digest of the pinned contents */
    uint64_t request_id;       /* check-time trace request id                 */
    uint64_t chain_hash;       /* trace chain head at check time              */
    char     host[WUBU_OS_RESOLVED_EGRESS_HOST_MAX];
    uint16_t port;             /* 0 = unspecified                             */
    uint32_t address_count;
    uint32_t class_mask;       /* union of the pinned address class masks     */
    WuBuOSResolvedEgressAddr addresses[WUBU_OS_RESOLVED_EGRESS_MAX_ADDRS];
    bool     valid;
} WuBuOSResolvedEgressPin;

typedef struct {
    const char *host;          /* host name (or IP literal) allowed by name   */
    uint16_t    port;          /* destination port (0 = unspecified)          */
    uint64_t    request_id;    /* caller trace id (wizard-training key)       */
    bool        name_allowed;  /* hostname egress policy verdict              */
    const char *const *addresses; /* resolved candidates at check time        */
    uint32_t    address_count;
} WuBuOSResolvedEgressRequest;

typedef struct {
    uint64_t    request_id;
    const char *host;          /* optional; NULL skips the host comparison    */
    const char *address;       /* numeric address actually being dialed       */
    uint16_t    port;          /* 0 = unspecified                             */
} WuBuOSResolvedEgressConnect;

typedef struct {
    bool     allowed;
    uint32_t reason;           /* WuBuOSResolvedEgressReason                  */
    uint32_t phase;            /* WuBuOSResolvedEgressPhase                   */
    uint64_t seq;
    uint64_t host_digest;
    uint64_t address_digest;
    uint64_t chain_hash;
    uint32_t class_mask;
} WuBuOSResolvedEgressDecision;

typedef struct {
    uint64_t seq;
    uint64_t request_id;
    uint64_t host_digest;
    uint64_t address_digest;
    uint64_t chain_hash;
    uint32_t phase;
    uint32_t reason;
    uint32_t port;
    uint32_t class_mask;
    uint32_t address_count;
    bool     allowed;
} WuBuOSResolvedEgressTraceEntry;

typedef struct {
    uint8_t  family;
    uint8_t  bytes[16];
    uint8_t  prefix_len;
} WuBuOSResolvedEgressBlock;

typedef struct {
    WuBuOSResolvedEgressResolver resolver;
    void    *resolver_user;
    uint32_t max_pins;
    uint32_t blocked_classes;
    uint64_t seed;
    uint64_t chain;
    uint64_t total_decisions;
    WuBuOSResolvedEgressBlock *blocks;
    uint32_t block_count;
    uint32_t block_cap;
    WuBuOSResolvedEgressPin *pins;
    uint32_t pins_cap;
    uint32_t pins_count;
    uint32_t pins_next;
    WuBuOSResolvedEgressTraceEntry *trace;
    uint32_t trace_cap;
    uint32_t trace_stored;
    uint32_t trace_next;
} WuBuOSResolvedEgress;

void wubu_os_resolved_egress_default_config(WuBuOSResolvedEgressCfg *cfg);
int  wubu_os_resolved_egress_validate_config(const WuBuOSResolvedEgressCfg *cfg);
int  wubu_os_resolved_egress_init(WuBuOSResolvedEgress *re,
                                  const WuBuOSResolvedEgressCfg *cfg);
void wubu_os_resolved_egress_destroy(WuBuOSResolvedEgress *re);

/* Parse one textual IPv4/IPv6 address and classify it.  IPv4-mapped and
 * IPv4-compatible/NAT64 IPv6 addresses are normalized to their IPv4 form. */
int  wubu_os_resolved_egress_parse_address(const char *text,
                                           WuBuOSResolvedEgressAddr *out);

/* Caller-supplied extra blocklist entries (CIDR notation).  These are always
 * denied regardless of `blocked_classes`. */
int  wubu_os_resolved_egress_add_block_cidr(WuBuOSResolvedEgress *re,
                                            const char *cidr);

/* Check-time guard: classify every resolved candidate, fail closed on any
 * blocked address, and pin the accepted address set. */
int  wubu_os_resolved_egress_check(WuBuOSResolvedEgress *re,
                                   const WuBuOSResolvedEgressRequest *request,
                                   WuBuOSResolvedEgressDecision *decision,
                                   WuBuOSResolvedEgressPin *pin_out);

/* Connect-time guard: the dialed address must equal a pinned address. */
int  wubu_os_resolved_egress_connect(WuBuOSResolvedEgress *re,
                                     const WuBuOSResolvedEgressPin *pin,
                                     const WuBuOSResolvedEgressConnect *connect,
                                     WuBuOSResolvedEgressDecision *decision);

/* Optional POSIX getaddrinfo() resolver matching the callback signature. */
int  wubu_os_resolved_egress_system_resolve(
    const char *host, void *user,
    char addresses[][WUBU_OS_RESOLVED_EGRESS_ADDR_TEXT_MAX],
    uint32_t max_addresses, uint32_t *out_count);

uint32_t wubu_os_resolved_egress_trace_len(const WuBuOSResolvedEgress *re);
int  wubu_os_resolved_egress_trace_get(const WuBuOSResolvedEgress *re,
                                       uint32_t index,
                                       WuBuOSResolvedEgressTraceEntry *out);
uint64_t wubu_os_resolved_egress_trace_digest(const WuBuOSResolvedEgress *re);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_RESOLVED_EGRESS_H */