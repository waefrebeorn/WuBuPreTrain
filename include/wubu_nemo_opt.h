/*
 * wubu_nemo_opt.h -- NVIDIA-NeMo SLERM blueprint, Lane 1 (Gate AM).
 *
 * Pure C11 non-Euclidean reimplementation of NeMo `Emerging-Optimizers`,
 * `Automodel`, `Nemotron`, `Run` and `FW-CI-templates` on nested Poincare
 * balls B_{c_i}^{d_i}:
 *
 *   - Riemannian Muon: conformal tangent projection, Nesterov momentum with
 *     exact parallel transport along geodesics, configurable-iteration
 *     Newton-Schulz polar orthogonalization in the origin tangent space,
 *     WuBuHoloGrad (g = q*2pi + r) winding decomposition, wubu_hclip_tangent,
 *     and exact exp_x retraction with a provable interior closure gate.
 *   - Automodel: deterministic atomic shell-sharding of named tensors and
 *     Run manifest emission (sorted-key JSON, atomic rename).
 *   - Warm-start optimizer state serialization in the `.wubu` named-tensor
 *     format (named double tensors + metadata + FNV-1a checksums).
 *   - A compute-matched training driver used by `wubu_fast --nemo-opt`.
 *
 * Every curvature, radius, momentum, clipping bound, Newton-Schulz
 * coefficient, iteration count and learning rate is a caller-supplied
 * configuration field.  Nothing here hardcodes a manifold constant.
 */
#ifndef WUBU_NEMO_OPT_H
#define WUBU_NEMO_OPT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "wubu_model.h"
#include "wubu_riemann_opt.h"

/* ------------------------------------------------------------------------ */
/* Riemannian Muon / Newton-Schulz configuration + state                    */
/* ------------------------------------------------------------------------ */

typedef struct {
    double beta1;                /* Nesterov momentum coefficient         */
    double eps;                  /* numerical epsilon                     */
    double max_tangent_norm;     /* Riemannian tangent-space clip bound   */
    double ball_margin;          /* interior margin for projection        */
    double ball_closure_max;     /* hard max_bn2 closure (must be < 1)    */
    double spectral_scale;       /* update scale after orthogonalization  */
    int    ns_steps;             /* Newton-Schulz iterations (config)     */
    double ns_a;                 /* Newton-Schulz quintic coefficients    */
    double ns_b;
    double ns_c;
    double ns_eps;               /* Newton-Schulz Frobenius floor (guard)  */
    int    use_holo;             /* apply WuBuHoloGrad winding split      */
    double holo_winding_keep;    /* winding retention in [0, 1] (1=exact) */
    double weight_decay;         /* decoupled geodesic weight decay       */
    int    spectral_norm_iters;  /* power-iteration count for step scale  */
} WuBuNemoMuonCfg;

typedef struct {
    double  ortho_residual;      /* ||U^T U - I||_F after NS              */
    double  tangent_norm_in;     /* ||g_riem||_x before orthogonalization */
    double  tangent_norm_out;    /* ||update||_x before retraction        */
    double  max_bn2;             /* c ||x_new||^2 after retraction        */
    int64_t holo_winding;        /* integer winding mass observed         */
} WuBuNemoStepDiag;

typedef struct {
    size_t           rows;
    size_t           cols;
    size_t           n;
    WuBuNemoMuonCfg  cfg;
    double          *mom;        /* Nesterov momentum in T_x B_c^n        */
    double          *prev;       /* previous x for geodesic transport     */
    double           c_prev;
    uint64_t         steps;
    int              has_prev;
    double           last_ortho_residual;
    double           last_max_bn2;
    double           last_tangent_norm;
} WuBuNemoMuon;

void wubu_nemo_muon_cfg_default(WuBuNemoMuonCfg *cfg);
int  wubu_nemo_muon_init(WuBuNemoMuon *st, const WuBuNemoMuonCfg *cfg,
                         size_t rows, size_t cols);
void wubu_nemo_muon_destroy(WuBuNemoMuon *st);
int  wubu_nemo_muon_step(WuBuNemoMuon *st, double c, double *X,
                         const double *euc_grad, double lr,
                         WuBuNemoStepDiag *diag);
int  wubu_nemo_validate_interior(double c, const double *x, size_t d,
                                 double closure_max);

int    wubu_nemo_newton_schulz(double *G, size_t rows, size_t cols,
                               int steps, double a, double b, double c,
                               double eps);
double wubu_nemo_ortho_residual(const double *U, size_t rows, size_t cols);
double wubu_nemo_spectral_norm(const double *G, size_t rows, size_t cols,
                               int iters);

/* ------------------------------------------------------------------------ */
/* Automodel atomic shell sharding + Run manifest                           */
/* ------------------------------------------------------------------------ */

typedef struct {
    size_t   n_shards;           /* number of atomic shards / shells       */
    size_t   n_shells;           /* nested ball shells                     */
    uint64_t seed;
    double   c_min;              /* innermost shell curvature              */
    double   c_ratio;            /* geometric curvature ladder ratio       */
    double   c_max;              /* curvature ceiling                      */
} WuBuNemoAutoModelCfg;

typedef struct {
    char     name[96];
    uint32_t rows;
    uint32_t cols;
    uint32_t shard;              /* shard id in [0, n_shards)              */
    uint32_t shell;              /* shell id in [0, n_shells)              */
    double   curvature;          /* curvature of the assigned shell        */
    uint64_t n_elems;
    uint64_t checksum;           /* FNV-1a over the tensor name            */
} WuBuNemoShard;

typedef struct {
    WuBuNemoAutoModelCfg cfg;
    WuBuNemoShard       *shards;
    size_t               count;
    size_t               cap;
} WuBuNemoAutoModel;

void wubu_nemo_automodel_cfg_default(WuBuNemoAutoModelCfg *cfg);
int  wubu_nemo_automodel_init(WuBuNemoAutoModel *am,
                              const WuBuNemoAutoModelCfg *cfg);
void wubu_nemo_automodel_free(WuBuNemoAutoModel *am);
int  wubu_nemo_automodel_assign(WuBuNemoAutoModel *am, const char *name,
                                uint32_t rows, uint32_t cols);
int  wubu_nemo_automodel_manifest_json(const WuBuNemoAutoModel *am,
                                       char *buf, size_t cap);
int  wubu_nemo_automodel_write_manifest(const WuBuNemoAutoModel *am,
                                        const char *path);

typedef struct {
    uint64_t seed;
    uint64_t step;
    uint64_t total_steps;
    uint64_t tokens_seen;
    uint64_t model_fingerprint;
    uint64_t corpus_fingerprint;
    double   lr_max;
    double   lr_min;
    double   curvature;
    uint32_t batch_size;
    uint32_t n_shards;
    char     optimizer[32];
    char     scaler[24];
} WuBuNemoRunManifest;

uint64_t wubu_nemo_fnv1a64(const void *data, size_t len);
void     wubu_nemo_run_manifest_clear(WuBuNemoRunManifest *rm);
int      wubu_nemo_run_manifest_json(const WuBuNemoRunManifest *rm,
                                     char *buf, size_t cap);
int      wubu_nemo_run_manifest_write(const WuBuNemoRunManifest *rm,
                                      const char *path);

/* ------------------------------------------------------------------------ */
/* `.wubu` named-tensor optimizer state (warm-start compatible)             */
/* ------------------------------------------------------------------------ */

typedef struct {
    char     name[64];
    uint32_t rank;
    uint64_t shape[2];
    uint64_t n_elems;
    double  *data;
} WuBuNemoNamedTensor;

typedef struct {
    uint64_t seed;
    uint64_t step;
    double   beta1;
    double   lr;
    double   ball_closure_max;
    double   spectral_scale;
    double   curvature;
    uint32_t n_tensors;
    uint32_t reserved;
} WuBuNemoOptMeta;

int  wubu_nemo_state_save(const char *path, const WuBuNemoOptMeta *meta,
                          const WuBuNemoNamedTensor *tensors, size_t n_tensors);
int  wubu_nemo_state_load(const char *path, WuBuNemoOptMeta *meta,
                          WuBuNemoNamedTensor *tensors, size_t n_tensors);
void wubu_nemo_named_tensor_free(WuBuNemoNamedTensor *t);

int  wubu_nemo_muon_state_save(const char *path, const WuBuNemoMuon *st,
                               uint64_t seed, double lr);
int  wubu_nemo_muon_state_load(const char *path, WuBuNemoMuon *st,
                               const WuBuNemoMuonCfg *cfg,
                               uint64_t *seed_out, double *lr_out);

/* ------------------------------------------------------------------------ */
/* Compute-matched model training driver (used by wubu_fast --nemo-opt)     */
/* ------------------------------------------------------------------------ */

typedef enum {
    WUBU_NEMO_MODE_RIEMANN_MUON = 0,
    WUBU_NEMO_MODE_ADAM         = 1
} WuBuNemoTrainMode;

typedef struct {
    int      steps;
    int      batch_size;
    int      eval_batches;
    uint64_t seed;
    double   lr_max;
    double   lr_min;
    double   weight_decay;
    double   grad_clip;
    double   adam_beta1;
    double   adam_beta2;
    double   adam_eps;
    double   curvature;
    int      mode;
    WuBuNemoMuonCfg muon;
} WuBuNemoTrainCfg;

typedef struct {
    double   init_loss;
    double   final_loss;
    double   init_bpc;
    double   final_bpc;
    double   max_bn2;
    double   elapsed_sec;
    uint64_t steps;
    uint64_t tokens;
    int      skipped_steps;
} WuBuNemoTrainStats;

void wubu_nemo_train_cfg_default(WuBuNemoTrainCfg *cfg);
double wubu_nemo_derive_curvature(const WuBuModel *m, double target_bn2);
int  wubu_nemo_train_model(WuBuModel *m,
                           const uint8_t *train, size_t train_len,
                           const uint8_t *val, size_t val_len,
                           const WuBuNemoTrainCfg *cfg,
                           WuBuNemoTrainStats *out);

#endif /* WUBU_NEMO_OPT_H */
