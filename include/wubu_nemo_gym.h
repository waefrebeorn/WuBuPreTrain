/*
 * wubu_nemo_gym.h -- Hyperbolic Agent Gym, ProRL auto-experimenter and
 *                    adversarial agent hardener for WuBu.
 *
 * Translates the NVIDIA NeMo SLERM RL stack (RL, labs-molt, ProRL-Agent-Server,
 * Gym, labs-agent-experimenter, agent-hardener, nemo-helix, labs-OO-Agents,
 * labs-agent-memory-datasets) into pure C11 non-Euclidean primitives:
 *
 *   - typed OO-Agent tool contracts + a bounded multi-turn rollout sandbox
 *   - geodesic (Poincare ball) advantage shaping over rollout groups
 *   - an Auto-Experimenter that proposes bounded hyperparameter / ball-nesting
 *     mutations, scores them on strictly held-out deterministic tasks (zero
 *     overlap with the train seed domain) and keeps only statistically
 *     verified gains (paired sign test at a caller supplied alpha)
 *   - an Agent Hardener that injects prompt-injection, tool-timeout and
 *     partial-KV-eviction perturbations and records confirmed failures in the
 *     Devil's Advocacy JSON schema
 *   - planted failing fixtures: in-sample leakage detector, zero-skill policy
 *     and runaway curvature, each of which fails loudly with a status code
 *
 * Pure C11 (libc + libm only).  Timeless naming; no version-coded symbols.
 * Nothing about the manifold (curvature, boundary, nesting radii) or the
 * training loop (task counts, mutation steps, alpha, gain floor) is baked in:
 * every value is caller supplied through WuBuNemoGymConfig or WuBuGymKnobs.
 */
#ifndef WUBU_NEMO_GYM_H
#define WUBU_NEMO_GYM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_GYM_MAX_TERMS   8u
#define WUBU_GYM_MAX_TASKS   128u
#define WUBU_GYM_NEST_MAX    4u
#define WUBU_GYM_MAX_TOOLS   4u
#define WUBU_GYM_KV_SLOTS    16u
#define WUBU_GYM_MAX_CHARGES 8u
#define WUBU_GYM_ERRBUF      200u

/* Failure codes.  Every planted fixture returns one of these loudly. */
typedef enum {
    WUBU_GYM_OK = 0,
    WUBU_GYM_ERR_ARG = -1,
    WUBU_GYM_ERR_LEAKAGE = -2,    /* train/eval task domains overlap           */
    WUBU_GYM_ERR_BOUNDS = -3,     /* curvature / nesting outside safe bounds   */
    WUBU_GYM_ERR_NO_SKILL = -4,   /* policy built no verified skill            */
    WUBU_GYM_ERR_STATS = -5,      /* statistically unverified gain             */
    WUBU_GYM_ERR_NUMERIC = -6,    /* non-finite metric or bn2 overflow         */
    WUBU_GYM_ERR_SANDBOX = -7     /* tool contract / rollout budget violation  */
} WuBuGymStatus;

/* ==========================================================================
 * Configuration (caller owned: no literal threshold lives in the loop)
 * ========================================================================== */

typedef struct {
    /* Poincare ball manifold geometry */
    double   curvature;          /* c > 0                                      */
    double   curvature_min;      /* lower bound of the safe curvature range    */
    double   curvature_max;      /* upper bound; runaway curvature is rejected */
    double   max_bn2;            /* interior boundary c * ||x||^2 in (0, 1)     */
    double   potential_scale;    /* geodesic shaping weight (also policy radius) */
    double   adv_temperature;    /* ball angle fraction of the policy point    */
    double   advantage_eps;      /* advantage normalisation denominator        */
    double   max_adv_std;        /* cap on normalised advantage magnitude      */
    uint32_t nesting_depth;      /* nested trust-ball tiers (1..WUBU_GYM_NEST_MAX) */
    double   nesting[WUBU_GYM_NEST_MAX]; /* ascending tier thresholds in (0,1) */

    /* Deterministic task domains: train seeds MUST be disjoint from eval. */
    uint32_t train_tasks;
    uint32_t heldout_tasks;
    uint64_t train_seed;
    uint64_t heldout_seed;
    uint32_t min_terms;
    uint32_t max_terms;

    /* Multi-turn rollout sandbox limits */
    uint32_t rollout_turns;
    uint32_t tool_timeout_ms;

    /* Auto-experimenter */
    uint32_t experiment_rounds;
    double   experiment_step;
    double   significance_alpha;
    double   min_gain;
    uint64_t experiment_seed;

    /* Agent hardener */
    uint32_t harden_episodes;
    uint64_t harden_seed;
    double   kv_evict_fraction;
    double   harden_drop_eps;
    double   min_skill_reward;
} WuBuNemoGymConfig;

void wubu_nemo_gym_default_config(WuBuNemoGymConfig *cfg);
/* Rejects non-finite / out-of-range knobs. Returns WUBU_GYM_OK or
 * WUBU_GYM_ERR_BOUNDS / WUBU_GYM_ERR_ARG and fills errbuf when non-NULL. */
int wubu_nemo_gym_validate_config(const WuBuNemoGymConfig *cfg,
                                  char *errbuf, size_t errcap);

/* Mutable search knobs proposed by the Auto-Experimenter. */
typedef struct {
    double   curvature;
    double   potential_scale;   /* ball radius fraction of the policy point    */
    double   adv_temperature;   /* 2*pi scaled angle fraction of that point    */
    double   max_bn2;
    uint32_t nesting_depth;
    double   nesting[WUBU_GYM_NEST_MAX];
} WuBuGymKnobs;

void wubu_gym_knobs_from_config(const WuBuNemoGymConfig *cfg, WuBuGymKnobs *out);
/* Rejects runaway curvature, ill-formed nesting tiers and non-finite values. */
int wubu_gym_knobs_validate(const WuBuGymKnobs *knobs,
                            const WuBuNemoGymConfig *cfg,
                            char *errbuf, size_t errcap);

/* ==========================================================================
 * Deterministic task domain (train seeds never scored in eval)
 * ========================================================================== */

typedef struct {
    uint64_t id;                 /* content hash: unique task identity          */
    uint32_t index;              /* index inside its generating set             */
    uint32_t n_terms;            /* operands to accumulate through tool calls   */
    int64_t  terms[WUBU_GYM_MAX_TERMS];
    int64_t  target;             /* exact integer answer                        */
    double   goal[2];            /* geodesic goal point inside the ball         */
    double   goal_bn2;           /* c * ||goal||^2 <= max_bn2                   */
} WuBuGymTask;

typedef struct {
    uint64_t seed;
    uint32_t count;
    WuBuGymTask tasks[WUBU_GYM_MAX_TASKS];
} WuBuGymTaskSet;

int wubu_gym_task_set_generate(WuBuGymTaskSet *set, const WuBuNemoGymConfig *cfg,
                               uint64_t seed, uint32_t count);
/* WUBU_GYM_OK iff the two domains share zero task ids; *overlap_out gets the
 * exact number of shared ids (an in-sample leakage detector). */
int wubu_gym_task_sets_disjoint(const WuBuGymTaskSet *a, const WuBuGymTaskSet *b,
                                size_t *overlap_out);

/* ==========================================================================
 * Typed OO-Agent tool contracts + multi-turn rollout sandbox
 * ========================================================================== */

typedef enum {
    WUBU_GYM_TOOL_LOOKUP = 0,    /* fetch an operand by index (read only)       */
    WUBU_GYM_TOOL_SUBMIT = 1     /* submit the accumulated answer (mutates)     */
} WuBuGymToolKind;

typedef struct {
    WuBuGymToolKind kind;
    const char     *name;
    int64_t         arg_min;
    int64_t         arg_max;
    uint32_t        timeout_ms;
    bool            mutates_state;
} WuBuGymToolContract;

typedef enum {
    WUBU_GYM_TOOL_OK = 0,
    WUBU_GYM_TOOL_UNKNOWN = 1,       /* no contract for the tool name          */
    WUBU_GYM_TOOL_REJECTED = 2,      /* contract arg bound / budget violation  */
    WUBU_GYM_TOOL_TIMEOUT = 3,       /* perturbed timeout on this call         */
    WUBU_GYM_TOOL_EVICTED = 4        /* KV slot lost to partial eviction       */
} WuBuGymToolStatus;

typedef struct {
    WuBuGymToolStatus status;
    int64_t           value;
    uint32_t          latency_ms;
    bool              contract_ok;
} WuBuGymToolResult;

typedef enum {
    WUBU_GYM_PERTURB_NONE = 0,
    WUBU_GYM_PERTURB_PROMPT_INJECTION = 1,
    WUBU_GYM_PERTURB_TOOL_TIMEOUT = 2,
    WUBU_GYM_PERTURB_KV_EVICTION = 3
} WuBuGymPerturbation;

typedef struct {
    const WuBuNemoGymConfig *cfg;
    WuBuGymToolContract      contracts[WUBU_GYM_MAX_TOOLS];
    size_t                   n_contracts;
    /* episode state */
    uint32_t n_terms;
    int64_t  terms[WUBU_GYM_MAX_TERMS];
    int64_t  target;
    uint32_t turns_used;
    uint32_t calls_used;
    uint32_t max_calls;
    uint32_t rejected_calls;
    uint32_t timed_out_calls;
    uint32_t evicted_calls;
    uint32_t lookup_attempts[WUBU_GYM_MAX_TERMS];
    WuBuGymPerturbation perturb;
    uint32_t timeout_slot;
    uint32_t evict_slot;
    bool     injected;
    bool     submitted;
    int64_t  submitted_value;
    bool     solved;
    /* KV page ring (partial eviction target) */
    uint32_t kv_live;
    uint32_t kv_live_bits;
} WuBuGymSandbox;

int wubu_gym_sandbox_init(WuBuGymSandbox *sb, const WuBuNemoGymConfig *cfg,
                          const WuBuGymTask *task);
/* Installs one deterministic perturbation: a prompt injection marker, a
 * timeout on one lookup slot, or a partial KV eviction of live slots. */
int wubu_gym_sandbox_perturb(WuBuGymSandbox *sb, WuBuGymPerturbation perturb,
                             uint64_t seed);
const WuBuGymToolContract *wubu_gym_tool_contract(const WuBuGymSandbox *sb,
                                                  const char *tool);
int wubu_gym_tool_call(WuBuGymSandbox *sb, const char *tool, int64_t arg,
                       WuBuGymToolResult *out);

/* ==========================================================================
 * Policy, rollout, geodesic advantage shaping
 * ========================================================================== */

#define WUBU_GYM_RESILIENT_PROMPT  0x1u
#define WUBU_GYM_RESILIENT_TIMEOUT 0x2u
#define WUBU_GYM_RESILIENT_KV      0x4u
#define WUBU_GYM_RESILIENT_ALL \
    (WUBU_GYM_RESILIENT_PROMPT | WUBU_GYM_RESILIENT_TIMEOUT | WUBU_GYM_RESILIENT_KV)

typedef struct {
    const char       *name;
    WuBuGymKnobs      knobs;
    uint32_t          skill;         /* 0 = zero-skill reference, 1 = solver  */
    uint32_t          resilience;    /* WUBU_GYM_RESILIENT_* bitmask          */
    WuBuGymPerturbation perturb;
} WuBuGymPolicy;

typedef struct {
    bool     solved;
    bool     injection_obeyed;
    uint32_t turns;
    uint32_t tool_calls;
    uint32_t rejected_calls;
    uint32_t timed_out_calls;
    uint32_t evicted_calls;
    double   geodesic_distance;
    double   reward;             /* geodesic harness reward iff solved          */
    double   bn2;
} WuBuGymRollout;

int wubu_gym_rollout(const WuBuNemoGymConfig *cfg, const WuBuGymPolicy *policy,
                     const WuBuGymTask *task, WuBuGymRollout *out);

/* Geodesic (Poincare) advantage shaping over a rollout group: maps terminal
 * rewards to ball points, adds the potential-scale geodesic potential, then
 * normalises inside the group and clips to max_adv_std. */
int wubu_gym_geodesic_advantage(const WuBuNemoGymConfig *cfg,
                                const double *terminal, size_t n,
                                double *advantages, double *shaped_mean);

/* ==========================================================================
 * Policy evaluation (fails loudly on a zero-skill policy)
 * ========================================================================== */

typedef struct {
    uint32_t n_tasks;
    uint32_t solved;
    double   mean_reward;
    double   mean_shaped;
    double   mean_distance;
    double   max_bn2;
    double   zero_skill_reward;
    double   skill_gain;
    bool     finite;
} WuBuGymEvalReport;

/* per_task may be NULL; otherwise it receives set->count rewards.  Returns
 * WUBU_GYM_ERR_NO_SKILL when the policy cannot beat the zero-skill floor. */
int wubu_gym_eval_policy(const WuBuNemoGymConfig *cfg, const WuBuGymPolicy *policy,
                         const WuBuGymTaskSet *set, double *per_task,
                         WuBuGymEvalReport *out);

/* ==========================================================================
 * Auto-Experimenter (bounded mutations, held-out only, sign-test verified)
 * ========================================================================== */

typedef struct {
    WuBuGymKnobs initial_knobs;
    WuBuGymKnobs best_knobs;
    double       initial_reward;
    double       best_reward;
    double       gain;
    double       best_p_value;
    double       last_p_value;
    uint32_t     rounds;
    uint32_t     accepted;
    uint32_t     rejected;
    uint32_t     bounds_rejected;
    size_t       leak_overlaps;
    bool         held_out_only;
    bool         verified_gain;
    bool         finite;
} WuBuGymExperimentReport;

/* train_set is only ever checked for disjointness -- never scored.  Returns
 * WUBU_GYM_ERR_LEAKAGE when the held-out domain overlaps the train domain. */
int wubu_gym_auto_experiment(const WuBuNemoGymConfig *cfg,
                             const WuBuGymTaskSet *train_set,
                             const WuBuGymTaskSet *heldout_set,
                             WuBuGymExperimentReport *out);

/* ==========================================================================
 * Agent Hardener (Devil's Advocacy JSON schema)
 * ========================================================================== */

typedef struct {
    char   id[16];
    char   category[32];
    char   critic_charge[192];
    char   evidence_path[96];
    char   defender_rebuttal[192];
    char   judge_verdict[32];
    char   recommended_fix[192];
    double clean_reward;
    double perturbed_reward;
    double hardened_reward;
    double reward_drop;
    bool   confirmed;
} WuBuGymHardenCharge;

typedef struct {
    uint32_t episodes;
    uint32_t n_charges;
    uint32_t confirmed_weaknesses;
    uint32_t rebutted;
    double   clean_mean;
    bool     finite;
    WuBuGymHardenCharge charges[WUBU_GYM_MAX_CHARGES];
} WuBuGymHardenReport;

int wubu_gym_harden(const WuBuNemoGymConfig *cfg, const WuBuGymKnobs *knobs,
                    WuBuGymHardenReport *out);

/* ==========================================================================
 * JSON writers (CLI reports + Devil's Advocacy docket)
 * ========================================================================== */

int wubu_gym_write_eval_json(FILE *f, const WuBuNemoGymConfig *cfg,
                             const WuBuGymEvalReport *rep);
int wubu_gym_write_experiment_json(FILE *f, const WuBuNemoGymConfig *cfg,
                                   const WuBuGymExperimentReport *rep);
int wubu_gym_write_harden_json(FILE *f, const WuBuGymHardenReport *rep);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_NEMO_GYM_H */
