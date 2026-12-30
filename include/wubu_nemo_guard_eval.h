/*
 * wubu_nemo_guard_eval.h -- Non-Euclidean SLERM of NeMo Guardrails,
 * Switchyard, Evaluator, eval-author, nemo-compass, and Lens.
 *
 * Everything in this module is pure C11 and driven by caller-supplied
 * configuration: Geodesic Guardrails (radial/angular/lexical allow, block,
 * rewrite), a multi-shell Switchyard router, Lens manifold telemetry JSON,
 * hyperbolic Trace Compass clustering of rollout failures, an external JSONL
 * benchmark adapter, and a coverage-gap/adversarial fixture author.
 *
 * No versioned symbols, no hardcoded manifold constants: every curvature,
 * threshold, budget, distance, capacity, and quantum is a struct field or
 * command-line argument.
 */
#ifndef WUBU_NEMO_GUARD_EVAL_H
#define WUBU_NEMO_GUARD_EVAL_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#include "wubu_model.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_GUARD_MAX_RAILS       16u
#define WUBU_GUARD_MAX_COORDS      16u
#define WUBU_GUARD_TEXT_CAP        96u
#define WUBU_SWITCHYARD_MAX_SHELLS 16u
#define WUBU_LENS_MAX_SHELLS       WUBU_MODEL_MAX_LAYERS
#define WUBU_TRACE_MAX_POINTS      256u
#define WUBU_TRACE_MAX_CLUSTERS    32u
#define WUBU_TRACE_MAX_FEATURES    8u
#define WUBU_EVAL_MAX_RECORDS      256u
#define WUBU_EVAL_MAX_GAPS         64u
#define WUBU_EVAL_STR_CAP          192u
#define WUBU_EVAL_PROMPT_CAP       512u
#define WUBU_EVAL_MAX_FAMILIES     32u

/* ------------------------------------------------------------------------- */
/* Geodesic Guardrails                                                       */
/* ------------------------------------------------------------------------- */

typedef enum {
    WUBU_GUARD_ALLOW   = 0,
    WUBU_GUARD_BLOCK   = 1,
    WUBU_GUARD_REWRITE = 2
} WuBuGuardAction;

typedef enum {
    WUBU_GUARD_RAIL_RADIAL      = 0,
    WUBU_GUARD_RAIL_ANGULAR     = 1,
    WUBU_GUARD_RAIL_LEXICAL     = 2,
    WUBU_GUARD_RAIL_BN2_CEILING = 3
} WuBuGuardRailKind;

typedef struct {
    WuBuGuardRailKind kind;
    WuBuGuardAction   action;
    bool              enabled;
    double            max_radius;
    double            min_angle;
    double            max_angle;
    double            reference[WUBU_GUARD_MAX_COORDS];
    uint32_t          coord_count;
    char              pattern[WUBU_GUARD_TEXT_CAP];
    char              rewrite[WUBU_GUARD_TEXT_CAP];
} WuBuGuardRail;

typedef struct {
    WuBuGuardRail rails[WUBU_GUARD_MAX_RAILS];
    uint32_t      n_rails;
    uint32_t      coord_dim;
    double        ball_curvature;
    double        feature_scale;
    double        max_bn2_ceiling;
    bool          enforce;
    bool          require_finite;
} WuBuGuardPolicy;

typedef struct {
    double      coords[WUBU_GUARD_MAX_COORDS];
    uint32_t    coord_dim;
    const char *text;
    double      max_bn2;
    bool        has_max_bn2;
} WuBuGuardSubject;

typedef struct {
    WuBuGuardAction action;
    int32_t         rail_index;
    uint32_t        rail_kind;
    double          radius;
    double          geodesic_radius;
    double          angle;
    double          max_bn2;
    uint32_t        rail_evaluations;
} WuBuGuardDecision;

typedef struct {
    uint32_t samples;
    uint32_t allowed;
    uint32_t blocked;
    uint32_t rewritten;
    uint32_t rail_trips;
    bool     finite;
} WuBuGuardReport;

/*
 * Guard geometry: radial rails compare the subject's geodesic radius
 * rho = (2/sqrt(ball_curvature)) * atanh(sqrt(ball_curvature) * ||x||)
 * against max_radius (subjects outside the ball always trip). The policy's
 * max_bn2_ceiling is an independent hard BLOCK in wubu_guard_evaluate() that
 * trips whenever a subject supplies max_bn2 >= max_bn2_ceiling; it is reported
 * with rail_kind == WUBU_GUARD_RAIL_BN2_CEILING and rail_index == -1.
 * decision.geodesic_radius is -1 when the subject lies outside the ball.
 */
void wubu_guard_policy_default(WuBuGuardPolicy *policy);
int  wubu_guard_policy_validate(const WuBuGuardPolicy *policy);

int  wubu_guard_policy_add_radial(WuBuGuardPolicy *policy,
                                  double max_radius,
                                  WuBuGuardAction action);
int  wubu_guard_policy_add_angular(WuBuGuardPolicy *policy,
                                   const double *reference,
                                   uint32_t coord_dim,
                                   double min_angle,
                                   double max_angle,
                                   WuBuGuardAction action);
int  wubu_guard_policy_add_lexical(WuBuGuardPolicy *policy,
                                   const char *pattern,
                                   const char *rewrite,
                                   WuBuGuardAction action);

int  wubu_guard_subject_from_text(const WuBuGuardPolicy *policy,
                                  const char *text,
                                  double max_bn2,
                                  WuBuGuardSubject *out);
int  wubu_guard_evaluate(const WuBuGuardPolicy *policy,
                         const WuBuGuardSubject *subject,
                         WuBuGuardDecision *out);
int  wubu_guard_apply_text(const WuBuGuardPolicy *policy,
                           const char *in,
                           char *out,
                           size_t out_cap,
                           WuBuGuardDecision *out_decision);
int  wubu_guard_check_expectation(const WuBuGuardPolicy *policy,
                                  const WuBuGuardSubject *subject,
                                  WuBuGuardAction expected_action,
                                  char *message,
                                  size_t message_cap);
void wubu_guard_report_init(WuBuGuardReport *report);

/* Live guarded generation: runs wubu_generate_stream and applies the geodesic
 * policy to the generated text plus the model's geometric boundary pressure. */
int  wubu_nemo_generate_guarded(const WuBuModel *model,
                                const WuBuGuardPolicy *policy,
                                const char *prompt,
                                uint32_t max_new_tokens,
                                double temperature,
                                double top_p,
                                uint64_t seed,
                                char *out_buf,
                                size_t out_cap,
                                double *out_tok_per_sec,
                                WuBuGuardDecision *out_decision,
                                WuBuGuardReport *out_report);

/* ------------------------------------------------------------------------- */
/* Switchyard Multi-Shell Router                                             */
/* ------------------------------------------------------------------------- */

typedef enum {
    WUBU_SWITCH_BACKEND_CPU  = 0,
    WUBU_SWITCH_BACKEND_CUDA = 1,
    WUBU_SWITCH_BACKEND_ROCM = 2
} WuBuSwitchBackend;

typedef struct {
    uint32_t id;
    uint32_t depth;
    uint32_t loops;
    uint32_t backend;
    double   base_latency_ms;
    double   latency_per_loop_ms;
    double   latency_per_depth_ms;
    double   latency_per_pressure_ms;
    double   pressure_capacity;
    uint32_t max_context;
    bool     enabled;
} WuBuSwitchShell;

typedef struct {
    WuBuSwitchShell shells[WUBU_SWITCHYARD_MAX_SHELLS];
    uint32_t n_shells;
    double   latency_budget_ms;
    double   min_pressure;
    double   max_pressure;
    uint32_t allowed_backends;
    double   pressure_weight;
    double   latency_weight;
    double   overload_penalty;
    bool     require_within_budget;
} WuBuSwitchyard;

typedef struct {
    double   pressure;
    uint32_t requested_tokens;
    uint32_t allowed_backends;
    double   latency_budget_ms;
} WuBuSwitchRequest;

typedef struct {
    uint32_t shell_index;
    uint32_t shell_id;
    uint32_t depth;
    uint32_t loops;
    uint32_t backend;
    double   pressure;
    double   estimated_latency_ms;
    double   score;
    bool     within_budget;
    char     reason[64];
} WuBuSwitchDecision;

void wubu_switchyard_reset(WuBuSwitchyard *sy,
                           double latency_budget_ms,
                           uint32_t allowed_backends);
int  wubu_switchyard_add_shell(WuBuSwitchyard *sy, const WuBuSwitchShell *shell);
int  wubu_switchyard_route(const WuBuSwitchyard *sy,
                           const WuBuSwitchRequest *req,
                           WuBuSwitchDecision *out);
int  wubu_switchyard_check_decision(const WuBuSwitchyard *sy,
                                    const WuBuSwitchRequest *req,
                                    const WuBuSwitchDecision *decision,
                                    char *message,
                                    size_t message_cap);

/* ------------------------------------------------------------------------- */
/* Lens Manifold Telemetry                                                   */
/* ------------------------------------------------------------------------- */

typedef struct {
    double   max_bn2;
    double   curvature[WUBU_LENS_MAX_SHELLS];
    uint32_t shell_count;
    double   effective_rank;
    double   entropy;
    double   token_latency_ms;
    uint64_t step;
    uint64_t tokens_seen;
    uint64_t guard_blocks;
    uint64_t guard_rewrites;
} WuBuLensSnapshot;

void wubu_lens_snapshot_init(WuBuLensSnapshot *snap);
int  wubu_lens_validate(const WuBuLensSnapshot *snap,
                        char *err,
                        size_t err_cap);
int  wubu_lens_capture(const WuBuModel *model,
                       const uint8_t *probe,
                       size_t probe_len,
                       const WuBuGuardReport *guard,
                       double token_latency_ms,
                       WuBuLensSnapshot *out);
int  wubu_lens_to_json(const WuBuLensSnapshot *snap,
                       char *buf,
                       size_t cap,
                       char *err,
                       size_t err_cap);
int  wubu_lens_write_json(const char *path,
                          const WuBuLensSnapshot *snap,
                          char *err,
                          size_t err_cap);

/* ------------------------------------------------------------------------- */
/* Trace Compass (hyperbolic rollout failure clustering)                     */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t id;
    uint32_t error_code;
    double   coords[WUBU_TRACE_MAX_FEATURES];
    uint32_t coord_dim;
} WuBuTracePoint;

typedef struct {
    double   curvature;
    double   distance_threshold;
    uint32_t max_clusters;
    uint32_t max_iterations;
    double   feature_scale;
    double   max_radius;
} WuBuTraceCfg;

typedef struct {
    double   centroid[WUBU_TRACE_MAX_FEATURES];
    uint32_t coord_dim;
    uint32_t count;
    uint32_t dominant_error;
    double   mean_radius;
    double   max_radius;
} WuBuTraceCluster;

typedef struct {
    WuBuTraceCluster clusters[WUBU_TRACE_MAX_CLUSTERS];
    uint32_t n_clusters;
    uint32_t assigned_points;
    uint32_t total_points;
} WuBuTraceResult;

void wubu_trace_cfg_default(WuBuTraceCfg *cfg);
int  wubu_trace_hyp_distance(const double *a,
                             const double *b,
                             uint32_t dim,
                             double curvature,
                             double *out_distance);
int  wubu_trace_embed_features(const WuBuTraceCfg *cfg,
                               const double *features,
                               uint32_t feature_count,
                               uint32_t coord_dim,
                               double *out_coords);
int  wubu_trace_cluster(const WuBuTraceCfg *cfg,
                        const WuBuTracePoint *points,
                        size_t n_points,
                        WuBuTraceResult *out);

/* ------------------------------------------------------------------------- */
/* Evaluator + Eval-Author                                                   */
/* ------------------------------------------------------------------------- */

typedef struct {
    char   id[WUBU_EVAL_STR_CAP];
    char   family[WUBU_EVAL_STR_CAP];
    char   prompt[WUBU_EVAL_PROMPT_CAP];
    char   expected[WUBU_EVAL_STR_CAP];
    char   prediction[WUBU_EVAL_STR_CAP];
    char   tags[WUBU_EVAL_STR_CAP];
    double difficulty;
    bool   held_out;
} WuBuEvalRecord;

typedef struct {
    bool   case_insensitive;
    bool   trim_whitespace;
    double numeric_tol;
} WuBuEvalCfg;

typedef struct {
    size_t total;
    size_t passed;
    size_t failed;
    size_t held_out;
    size_t held_out_passed;
    double mean_score;
} WuBuEvalSummary;

typedef struct {
    char     family[WUBU_EVAL_STR_CAP];
    char     kind[64];
    char     rationale[WUBU_EVAL_STR_CAP];
    uint32_t observed;
    uint32_t target;
    uint32_t suggested;
    double   difficulty;
    uint32_t severity;
} WuBuEvalGap;

typedef struct {
    uint32_t min_per_family;
    uint32_t min_per_difficulty_bin;
    uint32_t min_held_out;
    uint32_t difficulty_bins;
    uint32_t max_gaps;
    uint64_t seed;
} WuBuEvalAuthorCfg;

void wubu_eval_cfg_default(WuBuEvalCfg *cfg);
int  wubu_eval_parse_jsonl_line(const char *line, WuBuEvalRecord *out);
int  wubu_eval_load_jsonl(const char *path,
                          WuBuEvalRecord *records,
                          size_t max_records,
                          size_t *out_count);
int  wubu_eval_score_records(const WuBuEvalCfg *cfg,
                             const WuBuEvalRecord *records,
                             size_t count,
                             WuBuEvalSummary *out);
void wubu_eval_author_default(WuBuEvalAuthorCfg *cfg);
int  wubu_eval_author_scan(const WuBuEvalAuthorCfg *cfg,
                           const WuBuEvalRecord *records,
                           size_t count,
                           WuBuEvalGap *gaps,
                           size_t max_gaps,
                           size_t *out_gaps);
int  wubu_eval_author_write_jsonl(const WuBuEvalAuthorCfg *cfg,
                                  const WuBuEvalGap *gaps,
                                  size_t gap_count,
                                  const char *path,
                                  size_t *out_written);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_NEMO_GUARD_EVAL_H */
