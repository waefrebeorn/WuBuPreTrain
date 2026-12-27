/*
 * wubu_os_skill_admit.h -- Signed skill / extension admission for WuBuOS.
 *
 * A skill or extension package is admitted only when its content bytes match
 * a detached signature produced by a signer in a caller-supplied trust root.
 * Unsigned, tampered, or unknown-signer packages are denied.  Every admission
 * decision is appended to a bounded deterministic trace so the decision can
 * be replayed later as a wizard-training example.
 *
 * The signature primitive is HMAC-SHA-256 keyed by a per-signer secret from
 * the trust root (an authenticated MAC, not a public-key signature).  Trust
 * root contents, trace capacity and trace enablement all come from
 * WuBuOSSkillAdmissionConfig; nothing policy-like is compiled in.
 *
 * This module does not parse manifests, fetch content, track note provenance,
 * monitor permissions, or mediate processes -- those are separate lanes.
 */
#ifndef WUBU_OS_SKILL_ADMIT_H
#define WUBU_OS_SKILL_ADMIT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_SKILL_ADMIT_OK      0
#define WUBU_OS_SKILL_ADMIT_EINVAL  (-1)
#define WUBU_OS_SKILL_ADMIT_ENOMEM  (-2)
#define WUBU_OS_SKILL_ADMIT_EBUF    (-3)
#define WUBU_OS_SKILL_ADMIT_ENOTRDY (-4)

/* Structural constants of the signature primitive (HMAC-SHA-256). */
#define WUBU_OS_SKILL_KEY_BYTES     32u
#define WUBU_OS_SKILL_SIG_BYTES     32u
#define WUBU_OS_SKILL_SIGNER_ID_MAX 64u /* includes the terminating NUL */

typedef enum {
    WUBU_OS_SKILL_ADMIT_ALLOW          = 0, /* signature verified        */
    WUBU_OS_SKILL_ADMIT_DENY_UNSIGNED  = 1, /* no signature supplied     */
    WUBU_OS_SKILL_ADMIT_DENY_TAMPERED  = 2, /* signature does not match  */
    WUBU_OS_SKILL_ADMIT_DENY_UNKNOWN   = 3, /* signer not trusted/revoked*/
    WUBU_OS_SKILL_ADMIT_DENY_MALFORMED = 4  /* signature length mismatch */
} WuBuOSSkillAdmitReason;

typedef enum {
    WUBU_OS_SKILL_TRACE_DECISION = 1 /* one admission decision */
} WuBuOSSkillTraceKind;

/* One trusted signer in the caller-supplied trust root. */
typedef struct {
    char    id[WUBU_OS_SKILL_SIGNER_ID_MAX]; /* stable signer label       */
    uint8_t key[WUBU_OS_SKILL_KEY_BYTES];    /* per-signer HMAC secret    */
    bool    revoked;                         /* fail closed if true       */
} WuBuOSSkillSigner;

typedef struct {
    const WuBuOSSkillSigner *trusted_signers;    /* copied at init        */
    uint32_t                 trusted_signer_count;
    uint32_t                 max_trace_entries;   /* bounded trace ring    */
    bool                     trace_enabled;       /* record decisions      */
} WuBuOSSkillAdmissionConfig;

/* A candidate package: content bytes plus the detached signature claim. */
typedef struct {
    const char    *package_id;     /* optional label hashed into op_id      */
    const uint8_t *bytes;          /* package content bytes                 */
    size_t         bytes_len;      /* length of content bytes               */
    const char    *signer_id;      /* claimed signer (from package manifest)*/
    const uint8_t *signature;      /* detached signature (NULL if unsigned) */
    size_t         signature_len;  /* 0 for an unsigned package             */
} WuBuOSSkillPackage;

typedef struct {
    uint64_t seq;           /* 1-based monotonic decision sequence         */
    uint32_t kind;          /* WuBuOSSkillTraceKind                        */
    uint32_t allow;         /* 1 = admitted, 0 = denied                    */
    uint32_t reason;        /* WuBuOSSkillAdmitReason                      */
    uint32_t signer_index;  /* trust-root index, UINT32_MAX when none      */
    uint64_t package_hash;  /* stable hash of the package bytes            */
    uint64_t signer_hash;   /* stable hash of the claimed signer id        */
    uint64_t op_id;         /* stable hash of the optional package id      */
} WuBuOSSkillTraceEntry;

typedef struct {
    bool     allow;                  /* admission decision                 */
    uint32_t reason;                 /* WuBuOSSkillAdmitReason             */
    char     signer_id[WUBU_OS_SKILL_SIGNER_ID_MAX]; /* matched signer     */
    uint64_t package_hash;           /* stable hash of package bytes       */
    uint64_t signer_hash;            /* stable hash of the claimed signer  */
    uint64_t op_id;                  /* stable hash of optional package id */
    uint64_t trace_seq;              /* trace entry sequence (0 if off)    */
} WuBuOSSkillDecision;

typedef struct {
    uint64_t checks;
    uint64_t admitted;
    uint64_t rejected_unsigned;
    uint64_t rejected_tampered;
    uint64_t rejected_unknown_signer;
    uint64_t rejected_malformed;
    uint64_t trace_entries;  /* live entries in the bounded ring */
    uint64_t trace_total;    /* total trace events produced      */
    uint64_t trace_dropped;  /* events evicted from the ring     */
    uint64_t trace_digest;   /* deterministic digest over the ring */
} WuBuOSSkillAdmitStats;

typedef struct {
    WuBuOSSkillAdmissionConfig cfg;
    WuBuOSSkillSigner        *signers;
    uint32_t                  signer_count;
    WuBuOSSkillTraceEntry    *trace;
    uint32_t                  trace_capacity;
    uint64_t                  trace_head;
    uint64_t                  trace_count;
    uint64_t                  seq;
    uint64_t                  trace_digest;
    WuBuOSSkillAdmitStats     stats;
    bool                      ready;
} WuBuOSSkillAdmission;

void wubu_os_skill_admit_default_config(WuBuOSSkillAdmissionConfig *cfg);
int  wubu_os_skill_admit_validate_config(
         const WuBuOSSkillAdmissionConfig *cfg);
int  wubu_os_skill_admit_init(WuBuOSSkillAdmission *adm,
                              const WuBuOSSkillAdmissionConfig *cfg);
void wubu_os_skill_admit_destroy(WuBuOSSkillAdmission *adm);

/* Produce a detached signature over package bytes with a signer secret. */
int  wubu_os_skill_admit_sign(
         const uint8_t key[WUBU_OS_SKILL_KEY_BYTES],
         const uint8_t *package_bytes, size_t package_len,
         uint8_t out_sig[WUBU_OS_SKILL_SIG_BYTES]);

/* Decide admission for one package against the configured trust root. */
int  wubu_os_skill_admit_check(WuBuOSSkillAdmission *adm,
                               const WuBuOSSkillPackage *pkg,
                               WuBuOSSkillDecision *out);

/* Bounded deterministic decision trace (wizard-training input). */
size_t   wubu_os_skill_admit_trace_count(const WuBuOSSkillAdmission *adm);
int      wubu_os_skill_admit_trace_at(const WuBuOSSkillAdmission *adm,
                                      size_t index,
                                      WuBuOSSkillTraceEntry *out);
uint64_t wubu_os_skill_admit_trace_digest(const WuBuOSSkillAdmission *adm);
void     wubu_os_skill_admit_stats(const WuBuOSSkillAdmission *adm,
                                   WuBuOSSkillAdmitStats *out);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_SKILL_ADMIT_H */