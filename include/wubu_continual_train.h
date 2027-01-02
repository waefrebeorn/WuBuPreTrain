/*
 * wubu_continual_train.h -- Interaction-time continual training for ~ WuBu ~.
 *
 * One interaction is admitted only when it is textually valid, carries no
 * tainted/external instruction or credential prefix, and has an explicitly
 * verified reward.  The update runs on a full shadow copy with KL-anchor
 * regularisation, Riemannian interior-ball checks and finite-value checks.
 * The shadow replaces the live model only when the target interaction improves,
 * the held-out canary BPC does not regress, and the optional disjoint locality
 * canary BPC does not regress.  Any failure returns the live model bit-for-bit
 * unchanged.  Dynamic grow/shrink requests from wubu_physics_scale use the
 * same shadow-verify-or-rollback contract.
 *
 * Every bound, rate, threshold and probe length is supplied by the
 * caller-owned WuBuContinualCfg; nothing is compiled into the module.
 */
#ifndef WUBU_CONTINUAL_TRAIN_H
#define WUBU_CONTINUAL_TRAIN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "wubu_model.h"
#include "wubu_physics_scale.h"
#include "wubu_hebb_mem.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_CONTINUAL_TRAIN_OK         0
#define WUBU_CONTINUAL_TRAIN_ERR_ARG   (-1)
#define WUBU_CONTINUAL_TRAIN_ERR_NOMEM (-2)
#define WUBU_CONTINUAL_TRAIN_ERR_EVAL  (-3)
#define WUBU_CONTINUAL_TRAIN_ERR_LEDGER (-4)

#define WUBU_CONTINUAL_TRAIN_REASON_MAX 192u

/* Update rule for one admitted interaction.
 *   SFT   : cross-entropy on the demonstration (the pre-existing behaviour).
 *   SDFT  : on-policy self-distillation.  Student (prompt only) samples a
 *           trajectory; the same weights conditioned on (prompt + demo) act
 *           as teacher; per-token loss is reverse KL(student || teacher).
 *   ISDFT : information-proximal SDFT.  Per token the target is the closed
 *           form exponential tilt Q* propto P^(1-lambda) T^(lambda) whose
 *           tilt lambda satisfies E_Q[log(T/P)] = rho * KL(T || P); the
 *           student minimises KL(Q* || P) plus the frozen-base KL anchor.
 * The enabled default (owner order 2026-12-31, ALL DESIGNS ON) is ISDFT with
 * the ICL-strength probe live: it resolves to SFT with the KL anchor whenever
 * the measured held-out teacher/student gap stays below the configured
 * threshold. */
typedef enum {
    WUBU_CONTINUAL_UPDATE_SFT   = 0,
    WUBU_CONTINUAL_UPDATE_SDFT  = 1,
    WUBU_CONTINUAL_UPDATE_ISDFT = 2
} WuBuContinualUpdateMode;

/* The interaction supplied by the runtime.  A trusted caller sets
 * reward_verified only after an exact verifier / user confirmation has
 * succeeded; the module never trusts an unverified scalar. */
typedef struct {
    const char *payload;
    size_t      payload_len;
    const char *response;
    size_t      response_len;
    bool        externally_sourced;
    bool        tainted;
    bool        reward_verified;
    double      reward;
    uint64_t    interaction_id;
} WuBuContinualInteraction;

typedef struct {
    /* Admission / fail-closed safety gate. */
    size_t min_payload_bytes;
    size_t max_payload_bytes;
    size_t max_response_bytes;
    bool   allow_empty_response;
    const char *const *secret_prefixes;
    size_t n_secret_prefixes;
    const char *const *taint_markers;
    size_t n_taint_markers;
    double reward_min;
    double reward_max;

    /* Transactional shadow update. */
    uint32_t adapt_steps;
    double   lr;
    double   adam_beta1;
    double   adam_beta2;
    double   adam_eps;
    double   kl_anchor;
    double   kl_temperature;
    double   grad_clip;
    double   max_param_delta;
    double   max_kl;
    double   min_target_gain;
    double   max_canary_regression;
    double   max_locality_regression;
    double   max_bn2_ceiling;
    size_t   max_seq_tokens;

    /* Dynamic physics scaling. */
    bool              scale_enabled;
    WuBuScaleConfig   scale_cfg;
    double            max_scale_target_regression;
    size_t            scale_telemetry_bytes;
    size_t            scale_grad_bytes;

    /* Optional bounded Hebbian fast-weight side memory.  Only committed
     * verified-win interactions write to it; readout is caller-driven. */
    bool         hebb_enabled;
    WuBuHebbCfg  hebb_cfg;
    const char  *hebb_path;
    double       hebb_readout_gain; /* logit bias scale for the live readout */

    /* Self-distillation update.  `update_mode` selects SFT / SDFT / iSDFT.
     * When `icl_probe_enabled` is set, SDFT/iSDFT run only if the measured
     * held-out in-context-learning gap (teacher-with-demo NLL minus student
     * NLL) clears `icl_gap_threshold`; otherwise the update falls back to SFT
     * with the KL anchor.  Everything is caller-configurable. */
    int      update_mode;
    double   sdft_temperature;
    size_t   sdft_max_tokens;
    uint64_t sdft_seed;
    double   icl_gap_threshold;
    bool     icl_probe_enabled;
    double   isdft_rho;
    size_t   isdft_bisect_steps;
} WuBuContinualCfg;

typedef struct {
    bool     admitted;
    bool     committed;
    bool     rolled_back;
    bool     rejected_untrusted;
    bool     rejected_secret;
    bool     rejected_malformed;
    bool     rejected_reward;
    bool     scale_attempted;
    bool     scale_grow;
    bool     scale_shrink;
    bool     scale_committed;
    bool     scale_rolled_back;
    bool     scale_locality_ok;
    double   target_bpc_before;
    double   target_bpc_after;
    double   canary_bpc_before;
    double   canary_bpc_after;
    double   locality_bpc_before;
    double   locality_bpc_after;
    bool     locality_evaluated;
    bool     locality_ok;
    double   kl_anchor;
    double   max_bn2_before;
    double   max_bn2_after;
    double   scale_target_bpc_before;
    double   scale_target_bpc_after;
    double   scale_canary_bpc_before;
    double   scale_canary_bpc_after;
    double   scale_locality_bpc_before;
    double   scale_locality_bpc_after;
    double   scale_max_bn2_after;
    size_t   params_before;
    size_t   params_after;
    uint64_t state_hash_before;
    uint64_t state_hash_after;
    uint64_t weight_drift;
    /* Self-distillation telemetry.  `update_mode_used` is the rule actually
     * applied after the ICL probe fallback (0=sft, 1=sdft, 2=isdft). */
    int      update_mode_used;
    bool     icl_probe_evaluated;
    bool     icl_probe_passed;
    double   icl_gap;
    double   icl_student_nll;
    double   icl_teacher_nll;
    double   sdft_reverse_kl;
    size_t   sdft_sampled_tokens;
    char     reason[WUBU_CONTINUAL_TRAIN_REASON_MAX];
    char     scale_reason[WUBU_CONTINUAL_TRAIN_REASON_MAX];
} WuBuContinualResult;

typedef struct {
    WuBuPhysicsTracker   scale_tracker;
    WuBuScaleBaseline    scale_baseline;
    WuBuPhysicsTelemetry scale_live_telemetry;
    WuBuScaleConfig      scale_effective_cfg;
    uint64_t             scale_observations;
    bool                 scale_live_telemetry_valid;
    bool                 scale_config_valid;
    uint64_t admitted;
    uint64_t rejected;
    uint64_t committed;
    uint64_t rolled_back;
    uint64_t scale_grows;
    uint64_t scale_shrinks;
    uint64_t scale_rollbacks;
    uint64_t rejected_untrusted;
    uint64_t rejected_secret;
    uint64_t rejected_malformed;
    uint64_t rejected_reward;
    /* SHA-256 hash-chained provenance over every interaction result.  Created
     * lazily; the path, when set, receives append-only JSONL rows. */
    WuBuChainLedger *chain;
    char             chain_path[512];
    /* Bounded Hebbian fast-weight associative memory updated on commits. */
    WuBuHebbMem     *hebb;
} WuBuContinualSession;

void wubu_continual_train_default_cfg(WuBuContinualCfg *cfg);
int  wubu_continual_train_validate_cfg(const WuBuContinualCfg *cfg);
void wubu_continual_session_init(WuBuContinualSession *session);
/* Attach an append-only JSONL provenance path.  An existing valid chain in
 * the file is loaded first so the chain continues across processes. */
int  wubu_continual_session_set_ledger(WuBuContinualSession *session,
                                       const char *path);
/* Append any unflushed chain rows to the configured ledger path. */
int  wubu_continual_session_flush_ledger(WuBuContinualSession *session);
/* Free the ledger (does not flush; call flush first if persistence matters). */
void wubu_continual_session_free(WuBuContinualSession *session);
/* Readout of the session's bounded Hebbian fast-weight side memory. */
int  wubu_continual_session_hebb_bias(const WuBuContinualSession *session,
                                      const uint8_t *ctx, size_t ctx_len,
                                      double gain, float *logits, uint32_t vocab);
/* Ensure the session's fast-weight memory is loaded from cfg->hebb_path when
 * present (or created fresh when absent).  A corrupt/incompatible sidecar is
 * fatal and returns non-zero; it is never silently replaced by zero weights. */
int  wubu_continual_session_bind_hebb(WuBuContinualSession *session,
                                      const WuBuContinualCfg *cfg,
                                      uint32_t vocab);

/* Admission gate.  Returns 1 when the interaction may touch a shadow update,
 * 0 when it must be rejected; reason and category flags describe the result. */
int wubu_continual_admit(const WuBuContinualCfg *cfg,
                         const WuBuContinualInteraction *interaction,
                         char *reason, size_t reason_cap,
                         bool *out_untrusted, bool *out_secret,
                         bool *out_malformed, bool *out_reward);

/* ICL-strength probe.  Splits `demo` after its midpoint: the student context
 * is `prompt` alone and the teacher context is `prompt + demo_prefix`, and
 * both are scored on the held-out demo tail.  `*out_gap` is
 * student_nll - teacher_nll in nats per token (positive = in-context
 * learning clears the gap).  SDFT/iSDFT are only enabled when the gap is
 * above the caller's threshold; otherwise the update falls back to SFT. */
int wubu_continual_icl_probe(const WuBuModel *m,
                             const WuBuContinualCfg *cfg,
                             const uint8_t *prompt, size_t prompt_len,
                             const uint8_t *demo, size_t demo_len,
                             double *out_gap,
                             double *out_student_nll,
                             double *out_teacher_nll);

/* Per-token information-proximal target for iSDFT.  `out_target_logits` is
 * [n_pos x vocab]; positions with mask==0 receive the student logits (so
 * KL(Q* || P) is exactly zero there).  The closed-form exponential tilt
 * lambda is solved by bisection on E_Q[log(T/P)] = rho * KL(T || P).
 * Returns the mean tilt lambda on success. */
int wubu_continual_isdft_target(const float *student_logits,
                                const float *teacher_logits,
                                const uint8_t *position_mask,
                                size_t n_pos, size_t vocab,
                                double rho, size_t bisect_steps,
                                float *out_target_logits,
                                double *out_mean_lambda);

/* Process one interaction.  `canary` is the taught-vocabulary held-out
 * corpus.  `locality` is an optional second, genuinely disjoint corpus used
 * to score preservation of unrelated behavior; NULL disables the locality
 * gate and preserves the single-canary contract.  On failure or a non-win,
 * live `m` is left bit-for-bit unchanged and `out->rolled_back` is true. */
int wubu_continual_interact(WuBuModel *m,
                            const WuBuContinualCfg *cfg,
                            const WuBuContinualInteraction *interaction,
                            const uint8_t *canary, size_t canary_len,
                            const uint8_t *locality, size_t locality_len,
                            WuBuContinualSession *session,
                            WuBuContinualResult *out);

/* Run one physics-scale grow/shrink decision with the same
 * admission + shadow-verify-or-rollback contract.  This is the
 * primitive wubu_continual_interact() calls after a committed update. */
int wubu_continual_scale(WuBuModel *m,
                         const WuBuContinualCfg *cfg,
                         const WuBuContinualInteraction *interaction,
                         const uint8_t *canary, size_t canary_len,
                         const uint8_t *locality, size_t locality_len,
                         WuBuContinualSession *session,
                         WuBuContinualResult *out);

/* Built-in locality corpus, disjoint from the built-in taught vocabulary.
 * Returns a pointer to static storage and writes the byte length to
 * `out_len` when non-NULL. */
const uint8_t *wubu_continual_default_locality_canary(size_t *out_len);

/* Deterministic hash over live weights, optimizer state and step counter. */
uint64_t wubu_continual_state_hash(const WuBuModel *m);

/* Atomic JSON report writer (temporary file + rename). */
int wubu_continual_write_report(const char *path,
                                const WuBuContinualSession *session,
                                const WuBuContinualResult *last);

/* Write-barrier policy for the REPL `--live` mode.  Bare `--live` is
 * read-only; the legacy ungated wubu_adapt_online() path is reachable only
 * through an explicit opt-in, and never together with the continual gate.
 * This is the single choke point the CLI and its regression tests consult. */
typedef enum {
    WUBU_LIVE_ADAPT_READ_ONLY = 0,
    WUBU_LIVE_ADAPT_CONTINUAL_GATED = 1,
    WUBU_LIVE_ADAPT_UNGATED_OPT_IN = 2
} WuBuLiveAdaptMode;

typedef struct {
    bool live_mode;
    bool continual_train;
    bool allow_ungated_live_adapt;
} WuBuLiveAdaptPolicyRequest;

typedef struct {
    bool              valid;
    WuBuLiveAdaptMode mode;
    const char       *error;
} WuBuLiveAdaptPolicyDecision;

WuBuLiveAdaptPolicyDecision
wubu_live_adapt_policy_decide(const WuBuLiveAdaptPolicyRequest *request);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_CONTINUAL_TRAIN_H */
