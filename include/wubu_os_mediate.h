/*
 * wubu_os_mediate.h -- Process-level effect mediation for WuBuOS.
 *
 * A wubuos task runs its typed tools, shells and child processes beneath one
 * deterministic kernel-controlled boundary.  Every effect -- whichever tool,
 * shell one-liner or child process produced it -- is submitted through the
 * single wubu_os_mediate_effect() entry point and decided from typed arguments
 * and boundary-held state only, never from model-written prose.  An effect
 * whose caller is not enrolled in the boundary, whose boundary token does not
 * match the kernel-held table, or that comes from a process that attempted to
 * escape the boundary fails closed.
 *
 * The design follows the process-level mediation boundary of AaOS
 * (arXiv:2612.14107): the boundary sits at the process, not at the tool, each
 * effect names one typed channel, and child processes receive an attenuated
 * capability mask and a finite delegation depth from their parent.
 *
 * Every decision (allow or deny) is appended to a deterministic hash-chained
 * decision log keyed by caller-supplied effect ids, so the same log can be
 * consumed later as structured wizard-training traces.
 *
 * All limits, policy masks and seeds are supplied through WuBuOSMediateCfg;
 * nothing is compiled into the module.
 */
#ifndef WUBU_OS_MEDIATE_H
#define WUBU_OS_MEDIATE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Mediation-layer status codes (negative; disjoint from tool result codes). */
#define WUBU_OS_MEDIATE_OK      0
#define WUBU_OS_MEDIATE_EINVAL  (-1)
#define WUBU_OS_MEDIATE_ENOMEM  (-2)
#define WUBU_OS_MEDIATE_EBOUND  (-3)
#define WUBU_OS_MEDIATE_EDENY   (-4)

/* Capability bits carried by an enrolled process.  A child may only hold a
 * subset of its parent's mask; the root task's mask comes from config. */
#define WUBU_OS_MEDIATE_CAP_TOOL   (1u << 0)
#define WUBU_OS_MEDIATE_CAP_SHELL  (1u << 1)
#define WUBU_OS_MEDIATE_CAP_CHILD  (1u << 2)
#define WUBU_OS_MEDIATE_CAP_FS     (1u << 3)
#define WUBU_OS_MEDIATE_CAP_NET    (1u << 4)
#define WUBU_OS_MEDIATE_CAP_ALL    (WUBU_OS_MEDIATE_CAP_TOOL | \
                                    WUBU_OS_MEDIATE_CAP_SHELL | \
                                    WUBU_OS_MEDIATE_CAP_CHILD | \
                                    WUBU_OS_MEDIATE_CAP_FS | \
                                    WUBU_OS_MEDIATE_CAP_NET)

typedef enum {
    WUBU_OS_MEDIATE_CHANNEL_TOOL  = 1,  /* typed tool effect                    */
    WUBU_OS_MEDIATE_CHANNEL_SHELL = 2,  /* shell command effect                 */
    WUBU_OS_MEDIATE_CHANNEL_CHILD = 3   /* child process lifecycle effect       */
} WuBuOSMediateChannel;

typedef enum {
    WUBU_OS_MEDIATE_REASON_NONE = 0,
    WUBU_OS_MEDIATE_REASON_ALLOWED = 1,
    WUBU_OS_MEDIATE_REASON_UNENROLLED_ACTOR = 2,
    WUBU_OS_MEDIATE_REASON_TOKEN_MISMATCH = 3,
    WUBU_OS_MEDIATE_REASON_CHILD_ESCAPE = 4,
    WUBU_OS_MEDIATE_REASON_CAPABILITY_DENIED = 5,
    WUBU_OS_MEDIATE_REASON_DEPTH_EXCEEDED = 6,
    WUBU_OS_MEDIATE_REASON_INVALID_ARGUMENT = 7,
    WUBU_OS_MEDIATE_REASON_BOUNDARY_QUOTA = 8
} WuBuOSMediateReason;

typedef struct {
    uint32_t max_effects;        /* decision-log ring capacity            */
    uint32_t max_actors;         /* enrolled processes (root + children)  */
    uint32_t max_child_depth;    /* deepest permitted delegation chain    */
    uint32_t max_effect_bytes;   /* maximum payload bytes accepted        */
    uint32_t root_caps;          /* capability mask of the root task      */
    uint64_t seed;               /* deterministic boundary-token seed     */
} WuBuOSMediateCfg;

typedef struct {
    uint64_t actor_id;           /* kernel-assigned process id            */
    uint64_t token;              /* kernel-issued boundary token          */
    uint64_t parent_id;          /* parent actor id (0 for the root task) */
    uint32_t caps;               /* capability mask the process holds     */
    uint32_t depth;              /* delegation depth (0 for the root)     */
} WuBuOSMediateActor;

typedef struct {
    uint32_t      channel;       /* WuBuOSMediateChannel                  */
    uint64_t      effect_id;     /* caller trace id (wizard-training key) */
    const char   *payload;       /* typed op name or command bytes        */
    size_t        payload_len;
} WuBuOSMediateEffect;

typedef struct {
    bool     allowed;            /* true only when the boundary permitted */
    uint32_t reason;             /* WuBuOSMediateReason                   */
    uint64_t seq;                /* 0-based decision-log sequence         */
    uint64_t payload_digest;     /* deterministic digest of the payload   */
    uint64_t chain_hash;         /* decision-log chain hash after append  */
} WuBuOSMediateDecision;

typedef struct {
    uint64_t seq;                /* 0-based decision-log sequence         */
    uint64_t actor_id;           /* process that cause the decision       */
    uint64_t effect_id;          /* caller trace id                       */
    uint64_t payload_digest;     /* deterministic payload digest          */
    uint64_t chain_hash;         /* hash chain head after this record     */
    uint32_t channel;            /* WuBuOSMediateChannel                  */
    uint32_t reason;             /* WuBuOSMediateReason                   */
    bool     allowed;
} WuBuOSMediateLogEntry;

/* Internal kernel-held per-process row (exposed for faithful init/destroy). */
typedef struct {
    uint64_t token;
    uint64_t parent_id;
    uint32_t caps;
    uint32_t depth;
    bool     enrolled;
    bool     escaped;
} WuBuOSMediateActorRow;

typedef struct {
    uint64_t effects_submitted;
    uint64_t effects_allowed;
    uint64_t effects_denied;
    uint64_t unmediated_effects;
    uint64_t unmediated_effect_accept_count; /* boundary invariant: stays 0 */
    uint64_t child_spawns;
    uint64_t child_spawns_denied;
    uint64_t child_escapes;
    uint64_t child_escape_accept_count;      /* boundary invariant: stays 0 */
    uint64_t capability_denials;
    uint64_t log_entries;
    uint64_t log_digest;
} WuBuOSMediateStats;

typedef struct {
    WuBuOSMediateCfg cfg;
    WuBuOSMediateActorRow *actors;   /* max_actors rows, index = actor_id - 1 */
    WuBuOSMediateLogEntry *log;      /* max_effects-entry decision ring       */
    uint32_t actor_count;
    uint32_t next_actor_id;
    uint64_t log_total;
    uint64_t log_head_hash;
    WuBuOSMediateStats stats;
    bool ready;
} WuBuOSMediate;

void wubu_os_mediate_default_config(WuBuOSMediateCfg *cfg);
int  wubu_os_mediate_validate_config(const WuBuOSMediateCfg *cfg);
int  wubu_os_mediate_init(WuBuOSMediate *m, const WuBuOSMediateCfg *cfg);
void wubu_os_mediate_destroy(WuBuOSMediate *m);

/* Enroll the root task.  Returns the kernel-issued actor handle/token. */
int  wubu_os_mediate_enroll_root(WuBuOSMediate *m, WuBuOSMediateActor *out_actor);

/* Spawn a child through the boundary.  Caps must be a subset of the parent's
 * mask and the delegation depth must stay within cfg.max_child_depth. */
int  wubu_os_mediate_spawn_child(WuBuOSMediate *m,
                                 const WuBuOSMediateActor *parent,
                                 uint32_t caps,
                                 WuBuOSMediateActor *out_child);

/* The single mediation entry point for every tool, shell and child effect.
 * Records a decision (allow or deny) in the deterministic log.  Returns OK
 * when allowed and WUBU_OS_MEDIATE_EDENY when fail-closed denied. */
int  wubu_os_mediate_effect(WuBuOSMediate *m,
                            const WuBuOSMediateActor *actor,
                            const WuBuOSMediateEffect *effect,
                            WuBuOSMediateDecision *out_decision);

/* Report that a child process attempted to escape the boundary (detached
 * process, stale/forged token, namespace escape attempt).  The child is marked
 * escaped and every subsequent effect from it fails closed. */
int  wubu_os_mediate_report_escape(WuBuOSMediate *m,
                                   uint64_t actor_id,
                                   WuBuOSMediateDecision *out_decision);

/* Read back a decision-log entry by 0-based sequence number. */
int  wubu_os_mediate_log_entry(const WuBuOSMediate *m, uint64_t seq,
                               WuBuOSMediateLogEntry *out_entry);

void wubu_os_mediate_stats(const WuBuOSMediate *m, WuBuOSMediateStats *out);
const char *wubu_os_mediate_channel_name(uint32_t channel);
const char *wubu_os_mediate_reason_name(uint32_t reason);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_MEDIATE_H */
