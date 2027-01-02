/*
 * wubu_st_nest.h -- dual-nested spatio-temporal WuBu nest (WuBu-S + WuBu-T).
 *
 * Implements the dual-nested construct from
 * "WuBu Spatio-Temporal Nesting.md": a projective per-frame spatial stack
 * (WuBu-S) producing s_t and a temporal stack (WuBu-T) over {s_t} producing
 * ctx_t, both built from the WuBu Nesting level transition
 *   tangent rotation R_i (SO(n_i)) -> non-rotational map T~_i -> relative
 * vectors to learnable boundary sub-manifolds -> learnable level descriptor and
 * spread -> intra-level tangent flow.
 *
 * The stack is a side module of the multimodal (omni) encoder/decoder path: a
 * frame latent sequence goes in, per-frame spatial latents s_t, temporal
 * context ctx_t and a next-frame latent prediction come out.
 *
 * `euclidean = 1` selects the matched-parameter Euclidean temporal control:
 * same parameter count, same structure, every hyperbolic operation replaced by
 * its Euclidean counterpart (identity exp/log maps, Euclidean distance and
 * difference). Parameter counts are identical by construction.
 */
#ifndef WUBU_ST_NEST_H
#define WUBU_ST_NEST_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_ST_MAX_LEVELS 8u
#define WUBU_ST_MAX_BOUNDS 8u

typedef struct {
    uint32_t d_in;      /* per-frame input latent dim (video pixels or audio tokens) */
    uint32_t d_frame;   /* decoded next-frame latent dim */
    uint32_t d_s;       /* spatial feature s_t dim */
    uint32_t n_levels_s;/* WuBu-S levels (>=1) */
    uint32_t n_levels_t;/* WuBu-T levels (>=1) */
    uint32_t dims_s[WUBU_ST_MAX_LEVELS]; /* projective cascade, e.g. 4,3,2,1 */
    uint32_t dims_t[WUBU_ST_MAX_LEVELS];
    uint32_t n_bound_s; /* boundary sub-manifolds per WuBu-S level */
    uint32_t n_bound_t;
    float    curvature_init;
    float    spread_init;
    uint64_t seed;
    int      euclidean; /* 0 = hyperbolic dual nest, 1 = matched-parameter control */
    int      rotate;    /* 1 = learned SO(n) tangent rotation per transition */
} WuBuSTNestCfg;

typedef struct {
    WuBuSTNestCfg cfg;
    size_t n_params;
    float *params;
    size_t off_s_in;    /* [dims_s[0] x d_in]  */
    size_t off_s_out;   /* [d_s x dims_s[last]] */
    size_t off_s_out_b; /* [d_s] */
    size_t off_t_in;    /* [dims_t[0] x d_s] */
    size_t off_t_out;   /* [d_frame x dims_t[last]] */
    size_t off_t_out_b; /* [d_frame] */
    size_t s_lvl_off[WUBU_ST_MAX_LEVELS];
    size_t s_lvl_len[WUBU_ST_MAX_LEVELS];
    size_t t_lvl_off[WUBU_ST_MAX_LEVELS];
    size_t t_lvl_len[WUBU_ST_MAX_LEVELS];
} WuBuSTNest;

typedef struct {
    uint32_t d_in;
    uint32_t d_frame;
    uint32_t d_s;
    uint32_t n_levels_s;
    uint32_t n_levels_t;
    uint32_t dims_s;
    uint32_t dims_t;
    uint32_t n_bound_s;
    uint32_t n_bound_t;
} WuBuSTNestEfficiency;

void   wubu_st_nest_cfg_default(WuBuSTNestCfg *cfg, uint32_t d_in, uint32_t d_frame);
int    wubu_st_nest_cfg_valid(const WuBuSTNestCfg *cfg);
size_t wubu_st_nest_param_count(const WuBuSTNestCfg *cfg);
int    wubu_st_nest_init(WuBuSTNest *st, const WuBuSTNestCfg *cfg);
void   wubu_st_nest_free(WuBuSTNest *st);
/* Matched-parameter Euclidean control of an existing configuration. */
void   wubu_st_nest_euclidean_control(const WuBuSTNestCfg *cfg, WuBuSTNestCfg *out);

/* Forward over a frame sequence [T x d_in].
 * s_out [T x d_s], ctx_out [T x d_s], pred_out [T x d_frame] are optional;
 * pred_out[t] is the prediction of frame latent t+1 (last row is unused). */
int wubu_st_nest_forward(const WuBuSTNest *st, const float *frames, uint32_t T,
                         float *s_out, float *ctx_out, float *pred_out);
/* Exact analytic backward. grad_params [n_params] is accumulated into and
 * grad_frames [T x d_in] (optional) is overwritten with dL/d frames. */
int wubu_st_nest_backward(const WuBuSTNest *st, const float *frames, uint32_t T,
                          const float *d_pred, const float *d_ctx,
                          const float *d_s, float *grad_params,
                          float *grad_frames);

/* Header + config + float32 parameters. Returns bytes written, 0 on failure. */
size_t wubu_st_nest_serialize(const WuBuSTNest *st, uint8_t *buf, size_t cap);
int    wubu_st_nest_deserialize(WuBuSTNest *st, const uint8_t *buf, size_t len);

/* G6 named metrics on a held-out slice.
 * per-frame latent BPC for audio tokens (Gaussian NLL in bits per latent byte,
 * residual variance taken from the same held-out residuals) and top-1
 * next-frame latent recognition over the frame bank. Both are lower/higher
 * oriented respectively: bpc lower is better, top1 higher is better. */
double wubu_st_nest_latent_bpc(const float *pred, const float *target, size_t n);
double wubu_st_nest_next_frame_mse(const float *pred, const float *frames,
                                   uint32_t T, uint32_t d_frame);
double wubu_st_nest_next_frame_top1(const float *pred, const float *frames,
                                    uint32_t T, uint32_t d_frame);
void   wubu_st_nest_efficiency(const WuBuSTNest *st, WuBuSTNestEfficiency *out);

/* CUDA path (compiled into the GPU kernel archive; declared always).
 * `params` points at one WuBu-S/WuBu-T level block (see the layout in
 * src/wubu_st_nest.c); `bnd_off` is the element offset of the boundary
 * sub-manifold block inside it. The kernels run the level transition up to the
 * intra-level tangent flow (rotation and inter-level map stay host side). */
int wubu_cuda_st_nest_level_fwd_f32(int rows, int dim, int n_bound,
                                    int euclid, int bnd_off,
                                    const float *params, size_t params_len,
                                    const float *u, float *out);
int wubu_cuda_st_nest_level_bwd_f32(int rows, int dim, int n_bound,
                                    int euclid, int bnd_off,
                                    const float *params, size_t params_len,
                                    const float *u, const float *dout,
                                    float *du, float *dparams);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_ST_NEST_H */
