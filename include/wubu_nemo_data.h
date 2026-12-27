/*
 * wubu_nemo_data.h -- Hyperbolic data curation, synthetic generation, privacy
 * and user simulation on the Poincare ball B_c^d.
 *
 * SLERM port of the NVIDIA-NeMo data stack:
 *   - Curator            streaming hyperbolic semantic dedup + quality filter
 *   - DataDesigner       pluggable generator/validator callbacks
 *   - SDG-PGMs           hyperbolic tree factor graph synthetic generator
 *   - Safe-Synthesizer   tangent-space DP noise with bounded Riemannian
 *                        sensitivity
 *   - Anonymizer         context-aware PII detection + structure-preserving
 *                        redaction (emails, phones, keys, tokens, SSNs)
 *   - UserSim            population-grounded personas as distinct ball regions
 *
 * Every curvature, radius, threshold, weight and privacy budget lives in a
 * caller-supplied WuBuNemoConfig (or CLI flag); nothing here hardcodes a
 * manifold constant or hyperparameter.
 */
#ifndef WUBU_NEMO_DATA_H
#define WUBU_NEMO_DATA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

typedef struct {
    uint32_t dim;                  /* embedding dimension d of B_c^d           */
    double   curvature;            /* Poincare curvature c (> 0)              */
    double   max_bn2;              /* interior bound: c * ||x||^2 <= max_bn2  */
    double   eps;                  /* numerical stability floor (> 0)         */
    double   embed_fill;           /* radius fraction of the interior bound   */
    uint32_t feature_ngram;        /* char n-gram width for text embeddings   */
    double   dedup_threshold;      /* Poincare distance duplicate threshold   */
    double   quality_min;          /* minimum quality score to keep a row     */
    double   quality_len_chars;    /* length saturation scale for quality     */
    double   quality_w_length;     /* quality weight: length                  */
    double   quality_w_diversity;  /* quality weight: lexical diversity       */
    double   quality_w_alpha;      /* quality weight: alphanumeric ratio      */
    double   quality_w_repeat;     /* quality penalty: token repetition       */
    uint32_t phone_min_digits;     /* minimum digits to call a phone number   */
    uint32_t token_min_len;        /* minimum length of a high-entropy token  */
    uint32_t key_min_len;          /* minimum length for prefixed keys        */
    uint32_t max_clusters;         /* hard cluster cap (0 = unbounded)        */
    double   min_diversity;        /* minimum synthetic diversity ratio       */
    double   dp_epsilon;           /* differential privacy budget (> 0)       */
    double   dp_sensitivity;       /* Riemannian sensitivity bound (> 0)      */
    double   usersim_region_radius;/* persona region radius in tangent space  */
    double   usersim_min_separation;/* minimum pairwise persona separation    */
    uint64_t seed;                 /* deterministic PRNG seed                 */
} WuBuNemoConfig;

void wubu_nemo_config_init(WuBuNemoConfig *cfg);
int  wubu_nemo_config_valid(const WuBuNemoConfig *cfg);

/* ---------------- Poincare ball B_c^d geometry ---------------- */
double wubu_nemo_bn2(const double *x, uint32_t dim, double curvature);
int    wubu_nemo_clamp(double *x, uint32_t dim, double curvature,
                       double max_bn2, double eps);
double wubu_nemo_poincare_dist(const double *a, const double *b, uint32_t dim,
                               double curvature, double eps);
int    wubu_nemo_exp0(const double *tangent, double *out, uint32_t dim,
                      double curvature);
int    wubu_nemo_log0(const double *x, double *out, uint32_t dim,
                      double curvature);

/* ---------------- Text features / quality ---------------- */
int    wubu_nemo_embed_text(const char *text, size_t len,
                            const WuBuNemoConfig *cfg, double *out);
double wubu_nemo_quality_score(const char *text, size_t len,
                               const WuBuNemoConfig *cfg);

/* ---------------- Streaming hyperbolic curator ---------------- */
typedef struct WuBuNemoCurator WuBuNemoCurator;

typedef enum {
    WUBU_NEMO_DECISION_ACCEPT = 0,
    WUBU_NEMO_DECISION_DUPLICATE,
    WUBU_NEMO_DECISION_LOW_QUALITY
} WuBuNemoDecisionKind;

typedef struct {
    WuBuNemoDecisionKind kind;
    bool                 accepted;
    double               quality;
    double               distance;
    size_t               cluster_id;
} WuBuNemoDecision;

typedef struct {
    size_t seen;
    size_t accepted;
    size_t duplicates;
    size_t low_quality;
    size_t clusters;
    double duplicate_rate;
    double mean_pairwise_distance;
} WuBuNemoCurationStats;

int  wubu_nemo_curator_init(WuBuNemoCurator **out, const WuBuNemoConfig *cfg);
int  wubu_nemo_curator_push(WuBuNemoCurator *cur, const char *text, size_t len,
                            WuBuNemoDecision *decision);
int  wubu_nemo_curator_finish(WuBuNemoCurator *cur, WuBuNemoCurationStats *stats);
void wubu_nemo_curator_free(WuBuNemoCurator *cur);

/* ---------------- Context-aware PII anonymizer ---------------- */
typedef struct {
    size_t emails;
    size_t phones;
    size_t keys;
    size_t tokens;
    size_t ssns;
    size_t leaks;
} WuBuNemoPiiStats;

void wubu_nemo_pii_scan(const char *text, size_t len,
                        const WuBuNemoConfig *cfg, WuBuNemoPiiStats *stats);
int  wubu_nemo_anonymize(const char *in, size_t in_len,
                         char *out, size_t out_cap,
                         const WuBuNemoConfig *cfg, WuBuNemoPiiStats *stats);

/* ---------------- DataDesigner + hyperbolic PGM SDG ---------------- */
typedef int  (*WuBuNemoDesignerGenFn)(void *ctx, const WuBuNemoConfig *cfg,
                                      size_t index, char *out, size_t cap);
typedef bool (*WuBuNemoDesignerValidateFn)(void *ctx, const WuBuNemoConfig *cfg,
                                           const char *row, size_t len);

typedef struct {
    const char                 *name;
    WuBuNemoDesignerGenFn       generate;
    WuBuNemoDesignerValidateFn  validate;
    void                       *ctx;
} WuBuNemoDesignerPlugin;

typedef struct {
    WuBuNemoConfig          cfg;
    WuBuNemoDesignerPlugin *plugins;
    size_t                  n_plugins;
    uint32_t                pgm_depth;
    uint32_t                pgm_branching;
    size_t                  pgm_nodes;
    double                 *pgm_anchor;    /* [pgm_nodes * dim] */
    double                 *pgm_weight;    /* [pgm_nodes]       */
    uint32_t               *pgm_depth_of;  /* [pgm_nodes]       */
    uint64_t               *pgm_visits;    /* [pgm_nodes]       */
    uint64_t                rng_state;
    uint64_t                rows_generated;
    uint64_t                rows_rejected;
} WuBuNemoDesigner;

int  wubu_nemo_designer_init(WuBuNemoDesigner *d,
                             const WuBuNemoConfig *cfg,
                             uint32_t pgm_depth, uint32_t pgm_branching);
int  wubu_nemo_designer_add_plugin(WuBuNemoDesigner *d,
                                   const WuBuNemoDesignerPlugin *plugin);
void wubu_nemo_designer_free(WuBuNemoDesigner *d);
int  wubu_nemo_designer_step(WuBuNemoDesigner *d, char *out, size_t cap,
                             size_t *plugin_index);
int  wubu_nemo_pgm_sample(WuBuNemoDesigner *d, char *out, size_t cap,
                          size_t *node_index);

typedef struct {
    size_t rows;
    size_t distinct;
    double diversity;
    double mean_distance;
} WuBuNemoDiversity;

int wubu_nemo_sdg_diversity(const char *const *rows, const size_t *lens,
                            size_t n_rows, const WuBuNemoConfig *cfg,
                            WuBuNemoDiversity *out);

/* ---------------- Differentially private safe synthesizer ---------------- */
typedef struct {
    size_t generated;
    size_t clipped;
    double epsilon_spent;
    double sensitivity_bound;
    double max_geodesic_shift;
    double mean_geodesic_shift;
} WuBuNemoDpStats;

int wubu_nemo_dp_synthesize(const double *seeds, size_t n_seeds,
                            const WuBuNemoConfig *cfg,
                            double *out, size_t n_out,
                            WuBuNemoDpStats *stats);

/* ---------------- Population-grounded UserSim personas ---------------- */
typedef struct {
    char   label[48];
    double weight;
    double *anchor;      /* [dim] */
} WuBuNemoUserPersona;

typedef struct {
    WuBuNemoConfig       cfg;
    WuBuNemoUserPersona *personas;
    size_t               n_personas;
    uint64_t             rng_state;
} WuBuNemoUserSim;

int  wubu_nemo_usersim_init(WuBuNemoUserSim *sim, const WuBuNemoConfig *cfg,
                            size_t n_personas, const double *weights);
void wubu_nemo_usersim_free(WuBuNemoUserSim *sim);
int  wubu_nemo_usersim_sample(WuBuNemoUserSim *sim, char *out, size_t cap,
                              size_t *persona_index, double *out_embedding);
int  wubu_nemo_usersim_stats(const WuBuNemoUserSim *sim,
                             double *min_separation, double *weight_l1);

/* ---------------- Streaming filter hook (wubu_fast --nemo-curate) ---------- */
typedef struct {
    size_t lines_in;
    size_t lines_out;
    size_t duplicates;
    size_t low_quality;
    WuBuNemoPiiStats pii;
} WuBuNemoStreamStats;

int wubu_nemo_stream_filter(FILE *in, FILE *out,
                            const WuBuNemoConfig *cfg,
                            WuBuNemoStreamStats *stats);

#endif /* WUBU_NEMO_DATA_H */