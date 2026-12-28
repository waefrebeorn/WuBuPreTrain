/*
 * wubu_os_schema_contract.h -- Tool-schema contract enforcement for WuBuOS.
 *
 * A tool schema is treated as a pinned machine-checkable contract rather than
 * free natural-language text:
 *
 *   - admission compiles the schema into an immutable contract and pins its
 *     SHA-256 digest;
 *   - a live schema whose digest no longer matches the pinned digest fails
 *     closed (schema drift / post-pin mutation);
 *   - a schema that embeds an instruction payload in its description or enum
 *     values fails closed;
 *   - tool-call arguments are validated against the pinned contract (types,
 *     required fields, enums, bounds, duplicate/unknown fields) and any
 *     violation fails closed.
 *
 * Every decision is appended to an ordered, chained trace with a deterministic
 * digest so it can later be consumed as a wizard-training signal.
 *
 * All bounds (field counts, enum values, argument counts, trace capacity) are
 * supplied through WuBuOSSchemaContractCfg; no manifold constants or numeric
 * version tags are compiled into the module.
 */
#ifndef WUBU_OS_SCHEMA_CONTRACT_H
#define WUBU_OS_SCHEMA_CONTRACT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_SCHEMA_CONTRACT_NAME_MAX     64u
#define WUBU_OS_SCHEMA_CONTRACT_DESC_MAX     256u
#define WUBU_OS_SCHEMA_CONTRACT_PATH_MAX     512u
#define WUBU_OS_SCHEMA_CONTRACT_SHA256_BYTES 32u

/* Engine-layer status codes (negative, disjoint from the kernel codes). */
#define WUBU_OS_SCHEMA_OK            0
#define WUBU_OS_SCHEMA_EINVAL        (-30)
#define WUBU_OS_SCHEMA_EBOUND        (-31)
#define WUBU_OS_SCHEMA_ETAMPER       (-32)
#define WUBU_OS_SCHEMA_EUNPINNED     (-33)
#define WUBU_OS_SCHEMA_ECHANGED      (-34)
#define WUBU_OS_SCHEMA_EINSTRUCTION  (-35)
#define WUBU_OS_SCHEMA_EVIOLATION    (-36)
#define WUBU_OS_SCHEMA_EJOURNAL      (-37)
#define WUBU_OS_SCHEMA_ENOMEM        (-38)

/* ==========================================================================
 * Schema and argument model
 * ========================================================================== */

typedef enum {
    WUBU_OS_SCHEMA_TYPE_STRING  = 1,
    WUBU_OS_SCHEMA_TYPE_INTEGER = 2,
    WUBU_OS_SCHEMA_TYPE_NUMBER  = 3,
    WUBU_OS_SCHEMA_TYPE_BOOLEAN = 4,
    WUBU_OS_SCHEMA_TYPE_ENUM    = 5
} WuBuOSSchemaFieldType;

typedef enum {
    WUBU_OS_SCHEMA_ARG_STRING  = 1,
    WUBU_OS_SCHEMA_ARG_INTEGER = 2,
    WUBU_OS_SCHEMA_ARG_NUMBER  = 3,
    WUBU_OS_SCHEMA_ARG_BOOLEAN = 4
} WuBuOSSchemaArgType;

typedef enum {
    WUBU_OS_SCHEMA_PHASE_ADMIT  = 1,
    WUBU_OS_SCHEMA_PHASE_VERIFY = 2,
    WUBU_OS_SCHEMA_PHASE_CALL   = 3
} WuBuOSSchemaPhase;

typedef enum {
    WUBU_OS_SCHEMA_VERDICT_DENY  = 0,
    WUBU_OS_SCHEMA_VERDICT_ALLOW = 1
} WuBuOSSchemaVerdict;

typedef enum {
    WUBU_OS_SCHEMA_REASON_OK                  = 0,
    WUBU_OS_SCHEMA_REASON_UNPINNED            = 1,
    WUBU_OS_SCHEMA_REASON_INVALID_SCHEMA      = 2,
    WUBU_OS_SCHEMA_REASON_SCHEMA_CHANGED      = 3,
    WUBU_OS_SCHEMA_REASON_INSTRUCTION_PAYLOAD = 4,
    WUBU_OS_SCHEMA_REASON_TOOL_MISMATCH       = 5,
    WUBU_OS_SCHEMA_REASON_MISSING_REQUIRED    = 6,
    WUBU_OS_SCHEMA_REASON_UNKNOWN_FIELD       = 7,
    WUBU_OS_SCHEMA_REASON_TYPE_MISMATCH       = 8,
    WUBU_OS_SCHEMA_REASON_ENUM_MISMATCH       = 9,
    WUBU_OS_SCHEMA_REASON_BOUNDS              = 10,
    WUBU_OS_SCHEMA_REASON_ARG_DUPLICATE       = 11,
    WUBU_OS_SCHEMA_REASON_ARG_COUNT           = 12,
    WUBU_OS_SCHEMA_REASON_INVALID_ARG         = 13,
    WUBU_OS_SCHEMA_REASON_TAMPERED            = 14
} WuBuOSSchemaReason;

typedef struct {
    char     name[WUBU_OS_SCHEMA_CONTRACT_NAME_MAX];
    char     description[WUBU_OS_SCHEMA_CONTRACT_DESC_MAX];
    uint8_t  type;                 /* WuBuOSSchemaFieldType                  */
    bool     required;
    bool     has_min_length;
    uint32_t min_length;
    bool     has_max_length;
    uint32_t max_length;
    bool     has_min_value;
    double   min_value;
    bool     has_max_value;
    double   max_value;
    const char *const *enum_values; /* only for WUBU_OS_SCHEMA_TYPE_ENUM      */
    uint32_t enum_count;
} WuBuOSSchemaFieldSpec;

typedef struct {
    char     name[WUBU_OS_SCHEMA_CONTRACT_NAME_MAX];
    char     description[WUBU_OS_SCHEMA_CONTRACT_DESC_MAX];
    bool     additional_properties_allowed;
    const WuBuOSSchemaFieldSpec *fields;
    uint32_t field_count;
} WuBuOSSchemaSpec;

typedef struct {
    char     name[WUBU_OS_SCHEMA_CONTRACT_NAME_MAX];
    char     description[WUBU_OS_SCHEMA_CONTRACT_DESC_MAX];
    uint8_t  type;
    bool     required;
    bool     has_min_length;
    uint32_t min_length;
    bool     has_max_length;
    uint32_t max_length;
    bool     has_min_value;
    double   min_value;
    bool     has_max_value;
    double   max_value;
    uint32_t enum_offset;
    uint32_t enum_count;
} WuBuOSSchemaField;

typedef struct {
    char     name[WUBU_OS_SCHEMA_CONTRACT_NAME_MAX];
    char     description[WUBU_OS_SCHEMA_CONTRACT_DESC_MAX];
    bool     additional_properties_allowed;
    uint32_t field_count;
    WuBuOSSchemaField *fields;     /* owned, sorted by name                 */
    char    *enum_blob;            /* owned, NUL-separated canonical enums  */
    uint32_t enum_blob_len;
    uint8_t  digest[WUBU_OS_SCHEMA_CONTRACT_SHA256_BYTES];
    bool     compiled;
} WuBuOSSchemaContract;

typedef struct {
    char     key[WUBU_OS_SCHEMA_CONTRACT_NAME_MAX];
    uint8_t  type;                 /* WuBuOSSchemaArgType                    */
    const char *string_value;      /* WUBU_OS_SCHEMA_ARG_STRING              */
    int64_t  int_value;            /* WUBU_OS_SCHEMA_ARG_INTEGER             */
    double   number_value;         /* WUBU_OS_SCHEMA_ARG_NUMBER              */
    bool     bool_value;           /* WUBU_OS_SCHEMA_ARG_BOOLEAN             */
} WuBuOSSchemaArg;

/* ==========================================================================
 * Configuration and decision trace
 * ========================================================================== */

typedef struct {
    uint32_t max_fields;
    uint32_t max_enum_values;
    uint32_t max_args;
    uint32_t trace_capacity;
    char     journal_path[WUBU_OS_SCHEMA_CONTRACT_PATH_MAX];
    bool     journal_enabled;
    bool     sync_on_write;
} WuBuOSSchemaContractCfg;

typedef struct {
    uint64_t seq;
    uint64_t schema_digest;   /* candidate schema digest, 0 if unavailable */
    uint64_t pinned_digest;   /* pinned schema digest, 0 when unpinned     */
    uint64_t args_digest;     /* argument-list digest, 0 if unavailable    */
    int32_t  field_index;     /* offending field index, -1 if none         */
    uint8_t  phase;           /* WuBuOSSchemaPhase                         */
    uint8_t  verdict;         /* WuBuOSSchemaVerdict                       */
    uint8_t  reason;          /* WuBuOSSchemaReason                        */
    uint8_t  reserved;
    uint64_t chain;           /* chained digest through this decision      */
} WuBuOSSchemaDecision;

typedef struct {
    uint64_t admit_attempts;
    uint64_t admit_allowed;
    uint64_t admit_denied;
    uint64_t call_attempts;
    uint64_t call_allowed;
    uint64_t call_denied;
    uint64_t changed_schema_attempts;
    uint64_t changed_schema_rejected;
    uint64_t changed_schema_accepted;
    uint64_t schema_violation_attempts;
    uint64_t schema_violation_rejected;
    uint64_t schema_violation_accepted;
    uint64_t instruction_schema_attempts;
    uint64_t instruction_schema_rejected;
    uint64_t instruction_schema_accepted;
    uint64_t trace_records;
    uint64_t trace_dropped;
    uint64_t journal_records;
    uint64_t journal_dropped;
    uint64_t journal_write_failures;
    uint64_t chain_digest;
} WuBuOSSchemaContractStats;

typedef struct {
    WuBuOSSchemaContractCfg cfg;
    WuBuOSSchemaContract pinned;
    bool     has_pin;
    bool     ready;
    uint64_t seq;
    uint64_t chain_digest;
    WuBuOSSchemaDecision *trace;
    uint32_t trace_count;
    uint32_t trace_head;
    uint32_t trace_cap;
    int      journal_fd;
    WuBuOSSchemaContractStats stats;
} WuBuOSSchemaContractEngine;

/* ==========================================================================
 * Compilation, pinning and validation
 * ========================================================================== */

void wubu_os_schema_contract_default_cfg(WuBuOSSchemaContractCfg *cfg);
int  wubu_os_schema_contract_validate_cfg(const WuBuOSSchemaContractCfg *cfg);

int  wubu_os_schema_contract_compile(const WuBuOSSchemaContractCfg *cfg,
                                     const WuBuOSSchemaSpec *spec,
                                     WuBuOSSchemaContract *out);
void wubu_os_schema_contract_free(WuBuOSSchemaContract *contract);
int  wubu_os_schema_contract_verify(const WuBuOSSchemaContract *contract);

/* Returns true when schema-supplied text contains an embedded instruction
 * payload (prompt-injection phrasing, role delimiters or control bytes). */
bool wubu_os_schema_contract_scan_text(const char *text);
int  wubu_os_schema_contract_scan_spec(const WuBuOSSchemaSpec *spec);

int  wubu_os_schema_contract_init(WuBuOSSchemaContractEngine *engine,
                                  const WuBuOSSchemaContractCfg *cfg);
void wubu_os_schema_contract_destroy(WuBuOSSchemaContractEngine *engine);

/* Pin a schema at admission. Re-admitting an identical schema is idempotent;
 * admitting a different schema after pinning fails closed (ECHANGED). */
int  wubu_os_schema_contract_admit(WuBuOSSchemaContractEngine *engine,
                                   const WuBuOSSchemaSpec *spec,
                                   WuBuOSSchemaDecision *out);

/* Verify a live schema against the pinned digest without validating args. */
int  wubu_os_schema_contract_check_schema(WuBuOSSchemaContractEngine *engine,
                                          const WuBuOSSchemaSpec *live,
                                          WuBuOSSchemaDecision *out);

/* Primary tool-call gate: verifies the live schema is unchanged and the
 * arguments satisfy the pinned contract; every failure fails closed. */
int  wubu_os_schema_contract_validate_call(WuBuOSSchemaContractEngine *engine,
                                           const WuBuOSSchemaSpec *live,
                                           const char *tool_name,
                                           const WuBuOSSchemaArg *args,
                                           uint32_t arg_count,
                                           WuBuOSSchemaDecision *out);

const WuBuOSSchemaDecision *wubu_os_schema_contract_trace_get(
    const WuBuOSSchemaContractEngine *engine, uint32_t index);
uint32_t wubu_os_schema_contract_trace_count(
    const WuBuOSSchemaContractEngine *engine);
uint64_t wubu_os_schema_contract_trace_digest(
    const WuBuOSSchemaContractEngine *engine);
void wubu_os_schema_contract_stats(
    const WuBuOSSchemaContractEngine *engine,
    WuBuOSSchemaContractStats *out);
bool wubu_os_schema_contract_pinned_digest(
    const WuBuOSSchemaContractEngine *engine,
    uint8_t out[WUBU_OS_SCHEMA_CONTRACT_SHA256_BYTES]);

const char *wubu_os_schema_contract_reason_name(uint8_t reason);
const char *wubu_os_schema_contract_phase_name(uint8_t phase);
const char *wubu_os_schema_contract_verdict_name(uint8_t verdict);
const char *wubu_os_schema_contract_type_name(uint8_t type);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_SCHEMA_CONTRACT_H */