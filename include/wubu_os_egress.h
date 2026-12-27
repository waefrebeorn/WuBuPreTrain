/*
 * wubu_os_egress.h -- Process-boundary egress policy for WuBuOS.
 *
 * A WuBuOS task reaches the network through native fetch tools, shell
 * commands and child processes.  All three channels submit their destination
 * to the single wubu_os_egress_check() entry point, which decides against a
 * caller-supplied allow set only.  Anything outside that allow set fails
 * closed, including internal/private hosts reached through a shell command or
 * a child process.
 *
 * Every decision (allow or deny) is appended to a deterministic hash-chained
 * decision trace keyed by a caller-supplied request id, so the same trace can
 * be consumed later as structured wizard-training traces.
 *
 * All capacities, allow entries and seeds come from the caller
 * (WuBuOSEgressCfg + wubu_os_egress_add_allow); nothing is compiled in.
 */
#ifndef WUBU_OS_EGRESS_H
#define WUBU_OS_EGRESS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_EGRESS_OK      0
#define WUBU_OS_EGRESS_EINVAL  (-1)
#define WUBU_OS_EGRESS_ENOMEM  (-2)
#define WUBU_OS_EGRESS_EFULL   (-3)
#define WUBU_OS_EGRESS_EHOST   (-4)
#define WUBU_OS_EGRESS_HOST_MAX 256u

typedef enum {
    WUBU_OS_EGRESS_CHANNEL_FETCH = 1,  /* native fetch tool                    */
    WUBU_OS_EGRESS_CHANNEL_SHELL = 2,  /* shell command reaching the network   */
    WUBU_OS_EGRESS_CHANNEL_CHILD = 3   /* child process reaching the network   */
} WuBuOSEgressChannel;

typedef enum {
    WUBU_OS_EGRESS_REASON_NONE = 0,
    WUBU_OS_EGRESS_REASON_ALLOWED = 1,
    WUBU_OS_EGRESS_REASON_NOT_ALLOWED = 2,
    WUBU_OS_EGRESS_REASON_INVALID_HOST = 3,
    WUBU_OS_EGRESS_REASON_INVALID_CHANNEL = 4,
    WUBU_OS_EGRESS_REASON_EMPTY_POLICY = 5,
    WUBU_OS_EGRESS_REASON_NO_DESTINATION = 6
} WuBuOSEgressReason;

typedef struct {
    uint32_t max_allowed;   /* capacity of the caller-supplied allow set     */
    uint32_t max_trace;     /* capacity of the retained decision trace       */
    uint64_t seed;          /* deterministic hash-chain seed                 */
} WuBuOSEgressCfg;

typedef struct {
    char    *host;          /* normalized allow host pattern (owned)         */
    uint16_t port;          /* 0 = any port                                  */
} WuBuOSEgressAllowEntry;

typedef struct {
    uint64_t seq;           /* monotonic decision sequence                   */
    uint64_t request_id;    /* caller trace id (wizard-training key)         */
    uint64_t host_digest;   /* deterministic digest of the normalized host   */
    uint64_t chain_hash;    /* hash-chain head after this entry              */
    uint32_t channel;       /* WuBuOSEgressChannel                           */
    uint32_t port;
    uint32_t reason;        /* WuBuOSEgressReason                            */
    bool     allowed;
} WuBuOSEgressTraceEntry;

typedef struct {
    WuBuOSEgressAllowEntry *allowed;
    uint32_t allowed_count;
    uint32_t allowed_cap;
    uint64_t seed;
    uint64_t chain;
    uint64_t total_decisions;
    uint32_t trace_cap;
    uint32_t trace_stored;
    uint32_t trace_next;
    WuBuOSEgressTraceEntry *trace;
} WuBuOSEgress;

typedef struct {
    uint32_t channel;       /* WuBuOSEgressChannel                           */
    uint64_t request_id;    /* caller trace id (wizard-training key)         */
    const char *host;       /* destination host name or IP literal           */
    uint16_t port;          /* destination port (0 = unspecified)            */
} WuBuOSEgressRequest;

typedef struct {
    bool     allowed;       /* true only when the allow set permits it       */
    uint32_t reason;        /* WuBuOSEgressReason                            */
    uint64_t seq;           /* decision sequence                             */
    uint64_t host_digest;   /* deterministic digest of the normalized host   */
    uint64_t chain_hash;    /* trace hash-chain head after this decision     */
} WuBuOSEgressDecision;

void wubu_os_egress_default_config(WuBuOSEgressCfg *cfg);

int  wubu_os_egress_init(WuBuOSEgress *egress, const WuBuOSEgressCfg *cfg);
void wubu_os_egress_destroy(WuBuOSEgress *egress);

/* Add one caller-supplied allow destination.  port 0 matches any port.
 * A pattern beginning with "*." matches strict subdomains only. */
int  wubu_os_egress_add_allow(WuBuOSEgress *egress, const char *host, uint16_t port);

/* The one check used by native fetch, shell and child channels. */
int  wubu_os_egress_check(WuBuOSEgress *egress, const WuBuOSEgressRequest *request,
                          WuBuOSEgressDecision *decision);

/* Extract every destination from a shell command string and run each through
 * wubu_os_egress_check().  A command with no resolvable destination fails
 * closed (WUBU_OS_EGRESS_REASON_NO_DESTINATION).  Any denied destination makes
 * the aggregate decision denied. */
int  wubu_os_egress_check_command(WuBuOSEgress *egress, uint32_t channel,
                                  uint64_t request_id, const char *command,
                                  WuBuOSEgressDecision *decision);

/* Extract one destination (host + optional port) from a command string.
 * Returns WUBU_OS_EGRESS_OK and fills out_host/out_port on success. */
int  wubu_os_egress_extract_host(const char *command, char *out_host,
                                 size_t out_host_cap, uint16_t *out_port);

uint32_t wubu_os_egress_trace_len(const WuBuOSEgress *egress);
int  wubu_os_egress_trace_get(const WuBuOSEgress *egress, uint32_t index,
                              WuBuOSEgressTraceEntry *out);
uint64_t wubu_os_egress_trace_digest(const WuBuOSEgress *egress);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_EGRESS_H */