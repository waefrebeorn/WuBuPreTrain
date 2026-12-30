/*
 * wubu_rl_curriculum.h -- deterministic procedural verifiable curriculum for
 *                          D10 (wrong-hint resistance), D11 (fresh-seed
 *                          procedural arithmetic/logic) and D12 (constraint
 *                          revision + bidirectional reversal pairs).
 *
 * Every item is generated in C11 from a caller-owned seed and difficulty
 * config; nothing is memorised from a static table.  Arithmetic items also
 * carry an exact verification expression reproduced with wubu_sym_eval, so a
 * reward is always reproducible from the item definition.
 *
 * Timeless naming; no version-coded symbols.
 */
#ifndef WUBU_RL_CURRICULUM_H
#define WUBU_RL_CURRICULUM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_RL_CURRICULUM_PROMPT_MAX  512u
#define WUBU_RL_CURRICULUM_EXPR_MAX    256u
#define WUBU_RL_CURRICULUM_PAIR_MAX     64u
#define WUBU_RL_CURRICULUM_ITEMS_MAX   512u

/* Family ids: stable enum values, never version numbers. */
#define WUBU_RL_CURRICULUM_D10 0u
#define WUBU_RL_CURRICULUM_D11 1u
#define WUBU_RL_CURRICULUM_D12 2u
#define WUBU_RL_CURRICULUM_FAMILY_BIT(family) (1u << (family))

/* Sub-family ids (stable enum values). */
typedef enum {
    WUBU_RL_KIND_D10_ADD = 0,
    WUBU_RL_KIND_D10_SUB,
    WUBU_RL_KIND_D10_MUL,
    WUBU_RL_KIND_D10_MOD,
    WUBU_RL_KIND_D11_ARITH,
    WUBU_RL_KIND_D11_ALGEBRA,
    WUBU_RL_KIND_D11_TRACE,
    WUBU_RL_KIND_D11_MODULAR,
    WUBU_RL_KIND_D12_REVERSAL_FORWARD,
    WUBU_RL_KIND_D12_REVERSAL_REVERSE,
    WUBU_RL_KIND_D12_CONSTRAINT_FORWARD,
    WUBU_RL_KIND_D12_CONSTRAINT_REVERSE
} WuBuRlCurriculumKind;

typedef struct {
    uint64_t       seed;
    uint32_t       n_items;
    uint32_t       family_mask;  /* bitmask of WUBU_RL_CURRICULUM_*     */
    uint32_t       value_max;    /* answer/operand magnitude bound      */
    uint32_t       hint_mode;    /* D10: 1 emits a plausible wrong hint */
    bool           dedupe;       /* reject duplicate prompts in the set */
} WuBuRlCurriculumCfg;

typedef struct {
    uint32_t family;            /* WUBU_RL_CURRICULUM_*                 */
    uint32_t kind;              /* WuBuRlCurriculumKind                 */
    uint64_t seed;
    uint32_t index;             /* position in the generated set        */
    int64_t  expected;          /* exact expected integer answer        */
    int64_t  hint;              /* D10 wrong hint (when has_hint)       */
    bool     has_hint;
    bool     reverse;           /* D12 reverse direction flag           */
    char     pair_id[WUBU_RL_CURRICULUM_PAIR_MAX];
    char     prompt[WUBU_RL_CURRICULUM_PROMPT_MAX];
    char     verify_expr[WUBU_RL_CURRICULUM_EXPR_MAX];
} WuBuRlCurriculumItem;

void wubu_rl_curriculum_default_cfg(WuBuRlCurriculumCfg *cfg);

/* Build `n_items` deterministic procedural items into `out` (capacity `cap`).
 * D12 items are always emitted as complete forward/reverse pairs; a request
 * that cannot hold a pair (e.g. D12-only with odd `n_items`) fails closed by
 * returning -1 with *out_n < n_items, never a lone half-pair.
 * Returns 0 on success and writes the number generated to *out_n. */
int wubu_rl_curriculum_build(const WuBuRlCurriculumCfg *cfg,
                             WuBuRlCurriculumItem *out, size_t cap,
                             size_t *out_n);

/* Build two disjoint splits from independent seeds.  Any held-out prompt that
 * repeats a training prompt is rejected and regenerated; *out_overlap reports
 * the number of shared prompts remaining (must be 0). */
int wubu_rl_curriculum_build_split(const WuBuRlCurriculumCfg *train_cfg,
                                   const WuBuRlCurriculumCfg *held_cfg,
                                   WuBuRlCurriculumItem *train, size_t train_cap,
                                   size_t *out_n_train,
                                   WuBuRlCurriculumItem *held, size_t held_cap,
                                   size_t *out_n_held,
                                   uint32_t *out_overlap);

/* Exact verifier: returns 0 iff `answer` matches the generated gold and, when
 * an expression is present, wubu_sym_eval reproduces the gold from it. */
int wubu_rl_curriculum_verify(const WuBuRlCurriculumItem *item, int64_t answer);

/* Deterministic family name for logs/reports. */
const char *wubu_rl_curriculum_family_name(uint32_t family);

/* Write the generated set as JSON lines (deterministic order). */
int wubu_rl_curriculum_write_jsonl(const char *path,
                                   const WuBuRlCurriculumCfg *cfg);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_RL_CURRICULUM_H */