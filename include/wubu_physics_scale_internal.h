/*
 * wubu_physics_scale_internal.h -- Shared internal types and helpers for
 * the split wubu_physics_scale_*.c leaves. Not a public header.
 */
#ifndef WUBU_PHYSICS_SCALE_INTERNAL_H
#define WUBU_PHYSICS_SCALE_INTERNAL_H

#include "wubu_model.h"
#include "wubu_physics_scale.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int      mode;          /* 0 = same, 1 = widen, 2 = fold */
    uint32_t new_F;
    const uint32_t *keep;   /* [new_F] source neuron indices (fold) */
    const uint32_t *rem;    /* [n_removed] removed source indices (fold) */
    const double   *coef;   /* [n_removed * new_F] ridge fold coefficients */
    uint32_t n_removed;
    const float    *fill_gate; /* [(new_F - old_F) * D] GradMax rows (widen) */
    const float    *fill_up;
} ScaleFfnPlan;

typedef struct { double imp; uint32_t idx; } ScaleImpEntry;

typedef struct {
    float *x;
    size_t rows;
    size_t cap;
    float *x_exp[8];
    size_t rows_exp[8];
} ScaleCalib;

double scale_urand(uint64_t *s);
size_t scale_min_size(size_t a, size_t b);
double scale_clamp_d(double x, double lo, double hi);
size_t scale_delta_rank(const WuBuConfig *cfg);
double scale_curv_floor(const WuBuConfig *cfg, uint32_t layer);
double scale_alpha_from_c(const WuBuConfig *cfg, double c, uint32_t layer);
double scale_c_from_alpha(const WuBuConfig *cfg, double alpha, uint32_t layer);
void   scale_copy_block(float *dst, size_t doff, const float *src, size_t soff, size_t n);
size_t scale_patch_block_len(const WuBuModel *m);
void   scale_copy_meta(WuBuModel *dst, const WuBuModel *src);
int    scale_alloc_opt(WuBuModel *dst, const WuBuModel *src);

void scale_copy_global_blocks(float *dst, const WuBuModel *dm,
                              const float *src, const WuBuModel *sm);
void scale_copy_layer(float *dst, const WuBuModel *dm,
                      const float *src, const WuBuModel *sm,
                      size_t l_dst, size_t l_src, const ScaleFfnPlan *plan);
void scale_copy_model_arrays(float *dst, const WuBuModel *dm,
                             const float *src, const WuBuModel *sm,
                             const uint32_t *layer_map, size_t n_dst_layers,
                             const ScaleFfnPlan *plan);

double *scale_embedding_cov(const WuBuModel *m);
int     scale_top_eigenvector(const double *cov, size_t D, double *v);
void    scale_gradmax_rows(float *out, size_t n_rows, size_t D,
                           const double *dir, double entry_rms, uint64_t seed);

int    scale_cmp_imp_desc(const void *a, const void *b);
void   scale_layer_importance(const WuBuModel *m, size_t l,
                              const double *fisher_diag, ScaleImpEntry *entries);
void   scale_free_calib(ScaleCalib *cal, size_t n_layers);
ScaleCalib *scale_collect_calib(const WuBuModel *m, const uint8_t *data,
                                size_t data_len, size_t max_tokens, size_t max_rows);
int    scale_ls_fit_down(const WuBuModel *m, size_t l, const ScaleCalib *cal,
                         const uint32_t *keep, uint32_t F1, double ridge,
                         float *W_out, double *out_retention,
                         double *out_before, double *out_after);
int    scale_ls_fit_down_experts(const WuBuModel *m, size_t l, const ScaleCalib *cal,
                                 const uint32_t *keep, uint32_t F1, uint32_t E,
                                 double ridge, float *W_out, double *out_retention,
                                 double *out_before, double *out_after);
int    scale_distill_fold_experts(const WuBuModel *m, size_t l, const ScaleCalib *cal,
                                  const uint32_t *keep, uint32_t F1, uint32_t E,
                                  float *W_gate_out, float *W_up_out, float *W_down_out,
                                  double *out_retention, double *out_before,
                                  double *out_after);

double scale_internal_probe_delta(const WuBuModel *before, const WuBuModel *after);
double scale_layer_residual_energy(const WuBuModel *m, size_t l);

#endif /* WUBU_PHYSICS_SCALE_INTERNAL_H */
