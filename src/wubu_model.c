#define _POSIX_C_SOURCE 200809L
#include "wubu_model.h"
#include "wubu_gpu_backend.h"
#include "wubu_byte_patch.h"
#include "wubu_kernels.h"
#include "wubu_fastpath.h"
#include "wubu_plato_key.h"
#include "wubu_tiling.h"
#include "wubu_hive.h"
#include "wubu_opt.h"
#include "wubu_space.h"
#include "wubu_register.h"
#include "wubu_ball_ssm.h"
#include "wubu_riemann_opt.h"
#include "wubu_geo_audit.h"
#include "wubu_block_probe.h"
#include "wubu_mp2s.h"
#include "wubu_kvfs.h"
#include "wubu_loxorel.h"
#include "wubu_nest_rot.h"
#include "wubu_tangent_flow.h"
#include "wubu_huginn.h"
#include "wubu_llb.h"
#include "wubu_curv_moe.h"
#include "wubu_curv_router.h"
#include "wubu_euclidparam.h"
#include "wubu_gpu_kernel_math.h"
#include "wubu_radial_tower.h"

#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#define WUBU_MODEL_USE_KERNELS 1
#else
#define WUBU_MODEL_USE_KERNELS 0
#endif

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* W2500-1769: SIGTERM/SIGINT graceful train-loop drain */
static volatile sig_atomic_t g_wubu_stop_requested = 0;

/* Mean wrapped-normal log density of the last live Ball-VAE bottleneck
 * forward (NaN when the bottleneck did not run). */
static double g_vae_last_log_density = NAN;

double wubu_model_last_vae_log_density(void)
{
    return g_vae_last_log_density;
}

static void wubu_signal_handler(int sig)
{
    (void)sig;
    g_wubu_stop_requested = 1;
}

void wubu_install_signal_handlers(void)
{
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = wubu_signal_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT,  &sa, NULL);
}

void wubu_request_stop(void) { g_wubu_stop_requested = 1; }
bool wubu_stop_requested(void) { return g_wubu_stop_requested != 0; }

/* W2500-2263: Compile-time ln(2) constant for loss-to-BPC conversion */
static const double WUBU_LN2 = 0.69314718055994530942;

static void wubu_model_fastpath_cfg(WuBuFastPathCfg *fp, size_t dim)
{
    wubu_fastpath_cfg_default(fp, dim);
    fp->eps = 1e-5f;
}

/* Calibrated physics-fold capture of per-layer FFN tangent inputs (xn2). */
static float   *g_ffn_capture_buf = NULL;
static size_t   g_ffn_capture_cap = 0u;
static size_t   g_ffn_capture_dim = 0u;
static uint32_t g_ffn_capture_layers = 0u;
static size_t   g_ffn_capture_rows[WUBU_MODEL_MAX_LAYERS];

void wubu_probe_begin_ffn_capture(float *buf, size_t cap_rows, size_t dim, uint32_t n_layers)
{
    g_ffn_capture_buf = buf;
    g_ffn_capture_cap = cap_rows;
    g_ffn_capture_dim = dim;
    g_ffn_capture_layers = (n_layers > WUBU_MODEL_MAX_LAYERS) ? WUBU_MODEL_MAX_LAYERS : n_layers;
    for (size_t i = 0u; i < WUBU_MODEL_MAX_LAYERS; i++) g_ffn_capture_rows[i] = 0u;
}

void wubu_probe_end_ffn_capture(void)
{
    g_ffn_capture_buf = NULL;
    g_ffn_capture_cap = 0u;
    g_ffn_capture_dim = 0u;
    g_ffn_capture_layers = 0u;
}

size_t wubu_probe_ffn_capture_rows(uint32_t layer)
{
    if (layer >= WUBU_MODEL_MAX_LAYERS) return 0u;
    return g_ffn_capture_rows[layer];
}

/* Live transformer-block probe capture (G5).  Read-only: the forward path
 * only copies already-computed states when the capture pointers are set. */
static float   *g_bp_in_buf = NULL;
static float   *g_bp_attn_buf = NULL;
static float   *g_bp_ffn_buf = NULL;
static float   *g_bp_out_buf = NULL;
static size_t   g_bp_seq_len = 0u;
static size_t   g_bp_dim = 0u;
static uint32_t g_bp_max_layers = 0u;
static uint32_t g_bp_captured = 0u;
static uint8_t  g_bp_layer_seen[WUBU_MODEL_MAX_LAYERS];
/* Thread-local so a concurrent/async worker never observes the probe's
 * alpha = 0 control run while it does live training math. */
static _Thread_local float g_bp_res_alpha = 1.0f;

void wubu_block_probe_begin_capture(float *in_buf, float *attn_buf,
                                    float *ffn_buf, float *out_buf,
                                    size_t seq_len, size_t dim,
                                    uint32_t max_layers)
{
    g_bp_in_buf = in_buf;
    g_bp_attn_buf = attn_buf;
    g_bp_ffn_buf = ffn_buf;
    g_bp_out_buf = out_buf;
    g_bp_seq_len = seq_len;
    g_bp_dim = dim;
    g_bp_max_layers = (max_layers > WUBU_MODEL_MAX_LAYERS)
                          ? WUBU_MODEL_MAX_LAYERS : max_layers;
    g_bp_captured = 0u;
    memset(g_bp_layer_seen, 0, sizeof(g_bp_layer_seen));
}

void wubu_block_probe_end_capture(void)
{
    g_bp_in_buf = NULL;
    g_bp_attn_buf = NULL;
    g_bp_ffn_buf = NULL;
    g_bp_out_buf = NULL;
    g_bp_seq_len = 0u;
    g_bp_dim = 0u;
    g_bp_max_layers = 0u;
    g_bp_res_alpha = 1.0f;
}

uint32_t wubu_block_probe_captured_layers(void) { return g_bp_captured; }

void wubu_block_probe_set_res_alpha(float alpha)
{
    g_bp_res_alpha = alpha;
}

/* Single source of truth for the live embedding-dropout scale used by the
 * training forward.  Rate 0 (or out-of-range) is an exact identity. */
float wubu_emb_dropout_scale(float rate, uint64_t step, size_t pos, uint8_t tok)
{
    if (!(rate > 0.0f) || !(rate < 0.9f)) return 1.0f;
    uint64_t dh = (step * 6364136223846793005ULL) ^
                  ((uint64_t)pos * 1442695040888963407ULL) ^ (uint64_t)tok;
    dh ^= dh >> 33; dh *= 0xff51afd7ed558ccdULL; dh ^= dh >> 33;
    double u01 = (double)(dh & 0xFFFFFFu) / (double)0x1000000u;
    if (u01 < (double)rate) return 0.0f;
    return (float)(1.0 / (1.0 - (double)rate));
}

static inline void wubu_bp_store(float *dst, uint32_t layer,
                                 const float *src, size_t rows, size_t dim)
{
    if (!dst || layer >= g_bp_max_layers || rows > g_bp_seq_len || dim != g_bp_dim)
        return;
    memcpy(dst + (size_t)layer * g_bp_seq_len * g_bp_dim,
           src, rows * dim * sizeof(float));
}

static inline bool wubu_bp_active(void)
{
    return (g_bp_in_buf || g_bp_attn_buf || g_bp_ffn_buf || g_bp_out_buf);
}

/* Model matmul hot path wired to the packed register-blocked SIMD GEMM. */
static int wubu_model_gemm(size_t M, size_t N, size_t K,
                           const float *A, bool trans_a,
                           const float *B, bool trans_b,
                           float *C, bool accumulate,
                           const WuBuTileConfig *cfg, WuBuTileStats *stats)
{
    if (cfg && cfg->use_register_f16) {
        return wubu_tiled_gemm(M, N, K, A, trans_a, B, trans_b, C, accumulate, cfg, stats);
    }
    (void)stats;
#if defined(__AVX512F__) || defined(__AVX2__)
    return wubu_kfast_gemm_f32(M, N, K, A, trans_a, B, trans_b, C, accumulate);
#else
    return wubu_tiled_gemm(M, N, K, A, trans_a, B, trans_b, C, accumulate, cfg, stats);
#endif
}

/* W2500-1770: SIGUSR1 cooperative checkpoint request */
static volatile sig_atomic_t g_wubu_sigusr1_ckpt = 0;

static void wubu_sigusr1_handler(int sig)
{
    (void)sig;
    g_wubu_sigusr1_ckpt = 1;
}

void wubu_install_sigusr1_handler(void)
{
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = wubu_sigusr1_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGUSR1, &sa, NULL);
}

bool wubu_sigusr1_consume(void)
{
    if (g_wubu_sigusr1_ckpt != 0) {
        g_wubu_sigusr1_ckpt = 0;
        return true;
    }
    return false;
}

/* W2500-1757: SplitMix64 for deterministic data-order permutation & bootstrap */
uint64_t wubu_splitmix64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/* W2500-2007: Castagnoli CRC32C checksum for tensor section verification.
 * Slicing-by-4 table with a lazy, atomically published table. The portable
 * bitwise recurrence remains the scalar oracle (same polynomial, same output). */
static uint32_t g_wubu_crc32c_tab[4][256];
static int g_wubu_crc32c_tab_ready = 0;

static void wubu_crc32c_tab_init(void)
{
    if (__atomic_load_n(&g_wubu_crc32c_tab_ready, __ATOMIC_ACQUIRE)) return;
    uint32_t t0[256];
    for (uint32_t i = 0u; i < 256u; i++) {
        uint32_t c = i;
        for (int b = 0; b < 8; b++)
            c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
        t0[i] = c;
    }
    for (uint32_t i = 0u; i < 256u; i++) {
        g_wubu_crc32c_tab[0][i] = t0[i];
        for (int k = 1; k < 4; k++) {
            uint32_t prev = g_wubu_crc32c_tab[k - 1][i];
            g_wubu_crc32c_tab[k][i] = (prev >> 8) ^ t0[prev & 0xFFu];
        }
    }
    __atomic_store_n(&g_wubu_crc32c_tab_ready, 1, __ATOMIC_RELEASE);
}

uint32_t wubu_crc32c(const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    wubu_crc32c_tab_init();
    while (len >= 4u) {
        uint32_t word;
        memcpy(&word, p, 4u);
        uint32_t x = crc ^ word;
        crc = g_wubu_crc32c_tab[3][x & 0xFFu] ^
              g_wubu_crc32c_tab[2][(x >> 8) & 0xFFu] ^
              g_wubu_crc32c_tab[1][(x >> 16) & 0xFFu] ^
              g_wubu_crc32c_tab[0][(x >> 24) & 0xFFu];
        p += 4u;
        len -= 4u;
    }
    while (len > 0u) {
        crc = g_wubu_crc32c_tab[0][(crc ^ *p) & 0xFFu] ^ (crc >> 8);
        p++;
        len--;
    }
    return ~crc;
}

static bool wubu_float_span_finite(const float *values, size_t count)
{
    if (!values || count == 0u) return false;
    for (size_t i = 0u; i < count; i++) {
        if (!isfinite(values[i])) return false;
    }
    return true;
}

static bool wubu_double_span_finite(const double *values, size_t count)
{
    if (!values || count == 0u) return false;
    for (size_t i = 0u; i < count; i++) {
        if (!isfinite(values[i])) return false;
    }
    return true;
}

static bool wubu_model_runtime_valid(const WuBuModel *m)
{
    if (!m || !m->params || m->n_params == 0u) return false;
    if (m->cfg.n_layers == 0u || m->cfg.n_layers > WUBU_MODEL_MAX_LAYERS) return false;
    if (m->cfg.d_model == 0u || m->cfg.n_heads == 0u || (m->cfg.d_model % m->cfg.n_heads) != 0u) return false;
    if (m->cfg.d_ff == 0u || m->cfg.vocab_size < 2u ||
        m->cfg.vocab_size > WUBU_MODEL_MAX_VOCAB) return false;
    if (!isfinite(m->cfg.c_min_base) || m->cfg.c_min_base <= 0.0f) return false;
    if (!isfinite(m->cfg.c_min_ratio) || m->cfg.c_min_ratio <= 0.0f) return false;
    if (!isfinite(m->cfg.tangent_beta) || !isfinite(m->cfg.lambda_conf)) return false;
    return true;
}

static bool wubu_config_scalars_finite(const WuBuConfig *cfg)
{
    if (!cfg) return false;
    return isfinite(cfg->c_min_base) && isfinite(cfg->c_min_ratio) &&
           isfinite(cfg->loop_alpha) && isfinite(cfg->contrastive_gamma) &&
           isfinite(cfg->lambda_conf) && isfinite(cfg->tangent_beta) &&
           isfinite(cfg->attn_c_init) && isfinite(cfg->attn_c_min) &&
           isfinite(cfg->attn_c_max) && isfinite(cfg->attn_temp) &&
           isfinite(cfg->attn_tangent_beta) && isfinite(cfg->attn_nest_decay) &&
           isfinite(cfg->attn_entropy_floor) && isfinite(cfg->attn_entropy_weight) &&
           isfinite(cfg->ball_hop_tau) && isfinite(cfg->ball_hop_geo) &&
           isfinite(cfg->z_loss) && isfinite(cfg->rope_base) && isfinite(cfg->ctx_scale) &&
           isfinite(cfg->logit_softcap) && isfinite(cfg->gyro_norm_clip) &&
           isfinite(cfg->euclidparam_radius) && cfg->euclidparam_radius > 0.0f &&
           isfinite(cfg->loop_curv_exp) && isfinite(cfg->conf_readout_exp) &&
           isfinite(cfg->curv_init_frac) && isfinite(cfg->loxorel_eps) &&
           isfinite(cfg->loxorel_gamma) && isfinite(cfg->loxorel_eta) &&
           isfinite(cfg->loxorel_omega) && isfinite(cfg->loxorel_beta) &&
           isfinite(cfg->huginn_gamma_m) && isfinite(cfg->huginn_gamma_a) &&
           isfinite(cfg->huginn_lambda_anc) && isfinite(cfg->huginn_bridge_angle) &&
           isfinite(cfg->llb_dt) && isfinite(cfg->llb_omega) &&
           isfinite(cfg->llb_vtilde_max) && isfinite(cfg->llb_gamma_h) &&
           isfinite(cfg->llb_lambda_anc) && isfinite(cfg->llb_lambda_par) &&
           isfinite(cfg->llb_m_e2_raw) && isfinite(cfg->llb_e_cap) &&
           isfinite(cfg->llb_q_max) && isfinite(cfg->llb_stem_r0) &&
           isfinite(cfg->geodesic_curv) && isfinite(cfg->geodesic_tau_init) &&
           isfinite(cfg->geodesic_tau_min) && isfinite(cfg->geodesic_tau_max) &&
           isfinite(cfg->geodesic_max_dist2) && isfinite(cfg->ball_infonce_weight) &&
           isfinite(cfg->ball_infonce_temp) &&
           isfinite(cfg->ball_flow_weight) && isfinite(cfg->ball_flow_noise) &&
           isfinite(cfg->lorentz_curv) && isfinite(cfg->lorentz_mix_init) &&
           isfinite(cfg->entail_cone_weight) && isfinite(cfg->entail_cone_aperture) &&
           isfinite(cfg->entail_cone_grad_cap);
}

static void wubu_llb_params_from_cfg(const WuBuConfig *cfg, double c_h,
                                     WuBuLlbParams *out)
{
    out->c_h = c_h;
    double lam_anc = (double)cfg->llb_lambda_anc;
    if (!(lam_anc >= 0.0)) lam_anc = 0.0;
    out->lambda_anc = lam_anc;
    double gam = (double)cfg->llb_gamma_h;
    if (!(gam > 0.0)) gam = WUBU_LLB_GAMMA_H_DEF;
    out->gamma_h = gam;
    double omega = (double)cfg->llb_omega;
    double dt = (double)cfg->llb_dt;
    if (!(dt > 0.0)) dt = 1.0;
    out->r_omega = omega * dt;
    out->dt = dt;
    double vmax = (double)cfg->llb_vtilde_max;
    if (!(vmax > 0.0 && vmax < 1.0)) vmax = WUBU_LLB_VTILDE_MAX_DEF;
    out->vtilde_max = vmax;
    out->m_e2 = wubu_llb_m_e2_from_raw((double)cfg->llb_m_e2_raw);
    double lpar = (double)cfg->llb_lambda_par;
    if (!(lpar > 0.0)) lpar = WUBU_LLB_LAMBDA_PAR_DEF;
    out->lambda_par = lpar;
    double ecap = (double)cfg->llb_e_cap;
    if (!(ecap > 0.0)) ecap = WUBU_LLB_E_CAP_DEF;
    out->e_cap = ecap;
    double qmax = (double)cfg->llb_q_max;
    if (!(qmax > 0.0 && qmax < 1.0)) qmax = WUBU_LLB_Q_MAX_DEF;
    out->q_max = qmax;
}

static bool wubu_model_params_finite(const WuBuModel *m)
{
    return m && wubu_fastpath_all_finite_f32(m->params, m->n_params) != 0;
}

/* W2500-2011: Dataset fingerprint hashing first & last 1 MiB */
uint64_t wubu_dataset_fingerprint(const uint8_t *data, size_t len)
{
    uint64_t h = 14695981039346656037ULL;
    if (!data || len == 0u) return h;
    const size_t chunk = (len < 1048576u) ? len : 1048576u;
    for (size_t i = 0; i < chunk; i++) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    if (len > chunk) {
        const size_t tail_off = len - chunk;
        for (size_t i = 0; i < chunk; i++) {
            h ^= (uint64_t)data[tail_off + i];
            h *= 1099511628211ULL;
        }
    }
    /* Mix total length into fingerprint */
    for (int b = 0; b < 8; b++) {
        h ^= (uint64_t)((len >> (b * 8)) & 0xFFu);
        h *= 1099511628211ULL;
    }
    return h;
}

/* W2500-2267: Best-val comparison with epsilon tie-break and monotonic step stamp */
bool wubu_update_best_val(WuBuModel *m, double val_bpc, uint64_t step)
{
    if (!m || !isfinite(val_bpc) || val_bpc < 0.0) return false;
    /* Deterministic replay is guaranteed by the seed-isolated loop stream and
     * the WuBuConfig threshold snapshot (CLI -- overrides already parsed into
     * m->cfg); best-state telemetry mirrors the fp16/int8 compact shadow while
     * the f32 oracle stays canonical (GAP-0187/GAP-0188). */
    /* A stamped 0.0 BPC is a valid perfect score and must never be regressed;
     * only the untouched sentinel (no positive score and no step stamp) is
     * treated as "no best checkpoint yet". */
    const bool best_valid = isfinite(m->best_val_bpc) &&
                            (m->best_val_bpc > 0.0 ||
                             (m->best_val_bpc == 0.0 && m->best_val_step != 0u));
    if (best_valid && step < m->best_val_step) return false;
    const double tie_eps = (DBL_EPSILON * 16.0 > 1e-6) ? DBL_EPSILON * 16.0 : 1e-6;
    if (!best_valid || val_bpc < m->best_val_bpc - tie_eps) {
        m->best_val_bpc  = (val_bpc == 0.0) ? 0.0 : val_bpc;
        m->best_val_step = step;
        return true;
    }
    return false;
}

/* ---------------------------------------------------------------------------
 * Deterministic loop-step telemetry ring (GAP-0183/0184/0185/0186).
 *
 * Every backward pass through wubu_seq_forward_backward{_loops} stores the
 * per-layer curvature, gradient L2 norm, loss, ball closure and a canonical
 * bit-exact digest of the gradient vector. Replaying the same seed/step must
 * reproduce every field bit-for-bit, which makes silent curvature drift
 * observable without allocating scratch in the hot path.
 * ------------------------------------------------------------------------- */
#define WUBU_LOOP_METRIC_CAP 256u

static uint64_t wubu_isolated_stream_seed(uint64_t seed, uint64_t domain);
static double   wubu_vec_norm2_d(const double *x, size_t n);

typedef struct {
    const WuBuModel *model;
    uint64_t seq;
    uint64_t step;
    uint64_t stream_seed;
    uint64_t grad_digest;
    uint64_t best_val_step;
    uint32_t active_loops;
    uint32_t n_layers;
    double   best_val_bpc;
    double   loss;
    double   grad_norm;
    double   max_ball_norm2;
    double   curvature[WUBU_MODEL_MAX_LAYERS];
} WuBuLoopMetric;

static WuBuLoopMetric g_wubu_loop_metrics[WUBU_LOOP_METRIC_CAP];
static size_t   g_wubu_loop_metric_next = 0u;
static uint64_t g_wubu_loop_metric_seq  = 0u;

static uint64_t wubu_canonical_double_bits(double v)
{
    if (!isfinite(v)) return 0x7FF8000000000000ULL;
    if (v == 0.0) v = 0.0; /* fold -0.0 onto +0.0 */
    uint64_t bits = 0u;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static uint64_t wubu_f64_span_digest(const double *v, size_t n)
{
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        uint64_t bits = wubu_canonical_double_bits(v[i]);
        h ^= bits;
        h *= 1099511628211ULL;
        h ^= h >> 29;
    }
    return h;
}

static void wubu_loop_metric_reset(void)
{
    memset(g_wubu_loop_metrics, 0, sizeof(g_wubu_loop_metrics));
    __atomic_store_n(&g_wubu_loop_metric_next, 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&g_wubu_loop_metric_seq, 0u, __ATOMIC_RELAXED);
}

static size_t wubu_loop_metric_count(void)
{
    size_t n = __atomic_load_n(&g_wubu_loop_metric_next, __ATOMIC_RELAXED);
    return (n < WUBU_LOOP_METRIC_CAP) ? n : WUBU_LOOP_METRIC_CAP;
}

static const WuBuLoopMetric *wubu_loop_metric_at(size_t i)
{
    if (i >= wubu_loop_metric_count()) return NULL;
    return &g_wubu_loop_metrics[i % WUBU_LOOP_METRIC_CAP];
}

static void wubu_loop_metric_record(const WuBuModel *m, uint32_t active_loops,
                                    double loss, double max_ball_norm2,
                                    const double *grad, size_t grad_n)
{
    if (!m) return;
    const size_t seq = (size_t)__atomic_fetch_add(&g_wubu_loop_metric_seq, 1ULL,
                                                   __ATOMIC_RELAXED);
    const size_t slot = seq % WUBU_LOOP_METRIC_CAP;
    WuBuLoopMetric *rec = &g_wubu_loop_metrics[slot];
    memset(rec, 0, sizeof(*rec));
    rec->model      = m;
    rec->seq        = (uint64_t)seq;
    rec->step       = m->step;
    rec->stream_seed = wubu_isolated_stream_seed(m->step ^ m->shuffle_seed,
                                                 0x4C4F4F505F524E47ULL);
    rec->best_val_bpc  = m->best_val_bpc;
    rec->best_val_step = m->best_val_step;
    rec->active_loops = active_loops;
    uint32_t nl = m->cfg.n_layers;
    if (nl > WUBU_MODEL_MAX_LAYERS) nl = WUBU_MODEL_MAX_LAYERS;
    rec->n_layers = nl;
    for (uint32_t l = 0u; l < nl; l++) rec->curvature[l] = wubu_layer_curvature(m, l);
    rec->loss          = loss;
    rec->grad_norm     = (grad && grad_n != 0u) ? sqrt(wubu_vec_norm2_d(grad, grad_n)) : 0.0;
    rec->max_ball_norm2 = max_ball_norm2;
    rec->grad_digest   = (grad && grad_n != 0u) ? wubu_f64_span_digest(grad, grad_n) : 0ULL;
    __atomic_fetch_add(&g_wubu_loop_metric_next, 1u, __ATOMIC_RELEASE);
}

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define WUBU_MODEL_X86_SIMD 1
#else
#define WUBU_MODEL_X86_SIMD 0
#endif

#define WUBU_DELTA_MAX_R 32u

/* ---------------- Deterministic PRNG (xorshift64*) ---------------- */
static uint64_t rng_next(uint64_t *s)
{
    uint64_t x = *s;
    if (x == 0) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static double rng_uniform(uint64_t *s)
{
    return (double)(rng_next(s) >> 11) * (1.0 / 9007199254740992.0);
}

static double rng_normal(uint64_t *s)
{
    double u1 = rng_uniform(s);
    double u2 = rng_uniform(s);
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(WUBU_2PI * u2);
}

static uint64_t wubu_isolated_stream_seed(uint64_t seed, uint64_t domain)
{
    uint64_t mixed = wubu_splitmix64(seed ^ domain);
    return mixed ? mixed : 0x9E3779B97F4A7C15ULL;
}

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* WUBU_SCRATCH_ALIGN: keep the per-call activation slab 64-byte aligned so
 * the dispatched AVX-512 / AVX2 kernels hit aligned cache lines. */
#define WUBU_SCRATCH_ALIGN 64u

static float *wubu_scratch_alloc(size_t n_floats)
{
    if (n_floats == 0u) return NULL;
    if (n_floats > SIZE_MAX / sizeof(float)) return NULL;
    size_t bytes = n_floats * sizeof(float);
    size_t rounded = (bytes + (WUBU_SCRATCH_ALIGN - 1u)) & ~(size_t)(WUBU_SCRATCH_ALIGN - 1u);
    void *p = NULL;
    if (posix_memalign(&p, WUBU_SCRATCH_ALIGN, rounded) != 0) return NULL;
    return (float *)p;
}

static int wubu_scratch_reserve(float **buf, size_t *cap, size_t need)
{
    if (!buf || !cap || need == 0u) return -1;
    if (*cap >= need && *buf) return 0;
    float *nb = wubu_scratch_alloc(need);
    if (!nb) return -1;
    if (*buf && *cap > 0u) {
        size_t copy = (*cap < need) ? *cap : need;
        memcpy(nb, *buf, copy * sizeof(float));
    }
    free(*buf);
    *buf = nb;
    *cap = need;
    return 0;
}

static uint64_t fnv1a_update(uint64_t h, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* ---------------------------------------------------------------------------
 * Runtime-dispatched double-precision vector reduction kernels.
 *
 * The decoder hot path (attention / FFN / hyperbolic Mobius / exp-map) runs
 * reductions in double precision. These helpers dispatch at run time between
 * AVX-512F, AVX2+FMA and a portable scalar oracle, respecting
 * wubu_kernel_active_isa() so differential tests can force a specific path.
 * Large reductions are processed in L1/L2-sized blocks for cache reuse.
 * ------------------------------------------------------------------------- */
#define WUBU_VEC_BLOCK 2048u

#if WUBU_MODEL_X86_SIMD
__attribute__((target("avx2,fma")))
static double wubu_vec_norm2_avx2(const double *x, size_t n)
{
    __m256d acc = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        __m256d v = _mm256_loadu_pd(x + i);
        acc = _mm256_fmadd_pd(v, v, acc);
    }
    double tmp[4];
    _mm256_storeu_pd(tmp, acc);
    double s = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; i < n; i++) s += x[i] * x[i];
    return s;
}

__attribute__((target("avx512f")))
static double wubu_vec_norm2_avx512(const double *x, size_t n)
{
    __m512d acc = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        __m512d v = _mm512_loadu_pd(x + i);
        acc = _mm512_fmadd_pd(v, v, acc);
    }
    double s = _mm512_reduce_add_pd(acc);
    for (; i < n; i++) s += x[i] * x[i];
    return s;
}

__attribute__((target("avx2,fma")))
static double wubu_vec_dot_avx2(const double *a, const double *b, size_t n)
{
    __m256d acc = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        __m256d va = _mm256_loadu_pd(a + i);
        __m256d vb = _mm256_loadu_pd(b + i);
        acc = _mm256_fmadd_pd(va, vb, acc);
    }
    double tmp[4];
    _mm256_storeu_pd(tmp, acc);
    double s = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

__attribute__((target("avx512f")))
static double wubu_vec_dot_avx512(const double *a, const double *b, size_t n)
{
    __m512d acc = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        __m512d va = _mm512_loadu_pd(a + i);
        __m512d vb = _mm512_loadu_pd(b + i);
        acc = _mm512_fmadd_pd(va, vb, acc);
    }
    double s = _mm512_reduce_add_pd(acc);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

__attribute__((target("avx2,fma")))
static void wubu_vec_dot3_avx2(const double *u, const double *v,
                               double *uu, double *vv, double *uv, size_t n)
{
    __m256d auu = _mm256_setzero_pd();
    __m256d avv = _mm256_setzero_pd();
    __m256d auv = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        __m256d a = _mm256_loadu_pd(u + i);
        __m256d b = _mm256_loadu_pd(v + i);
        auu = _mm256_fmadd_pd(a, a, auu);
        avv = _mm256_fmadd_pd(b, b, avv);
        auv = _mm256_fmadd_pd(a, b, auv);
    }
    double t1[4], t2[4], t3[4];
    _mm256_storeu_pd(t1, auu);
    _mm256_storeu_pd(t2, avv);
    _mm256_storeu_pd(t3, auv);
    double su = (t1[0] + t1[1]) + (t1[2] + t1[3]);
    double sv = (t2[0] + t2[1]) + (t2[2] + t2[3]);
    double sx = (t3[0] + t3[1]) + (t3[2] + t3[3]);
    for (; i < n; i++) {
        su += u[i] * u[i];
        sv += v[i] * v[i];
        sx += u[i] * v[i];
    }
    *uu = su; *vv = sv; *uv = sx;
}

__attribute__((target("avx512f")))
static void wubu_vec_dot3_avx512(const double *u, const double *v,
                                 double *uu, double *vv, double *uv, size_t n)
{
    __m512d auu = _mm512_setzero_pd();
    __m512d avv = _mm512_setzero_pd();
    __m512d auv = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        __m512d a = _mm512_loadu_pd(u + i);
        __m512d b = _mm512_loadu_pd(v + i);
        auu = _mm512_fmadd_pd(a, a, auu);
        avv = _mm512_fmadd_pd(b, b, avv);
        auv = _mm512_fmadd_pd(a, b, auv);
    }
    double su = _mm512_reduce_add_pd(auu);
    double sv = _mm512_reduce_add_pd(avv);
    double sx = _mm512_reduce_add_pd(auv);
    for (; i < n; i++) {
        su += u[i] * u[i];
        sv += v[i] * v[i];
        sx += u[i] * v[i];
    }
    *uu = su; *vv = sv; *uv = sx;
}

__attribute__((target("avx2,fma")))
static void wubu_vec_lin_avx2(double *out, const double *a, const double *b,
                              double alpha, double beta, size_t n)
{
    __m256d va = _mm256_set1_pd(alpha);
    __m256d vb = _mm256_set1_pd(beta);
    size_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        __m256d x = _mm256_loadu_pd(a + i);
        __m256d y = _mm256_loadu_pd(b + i);
        _mm256_storeu_pd(out + i, _mm256_fmadd_pd(va, x, _mm256_mul_pd(vb, y)));
    }
    for (; i < n; i++) out[i] = alpha * a[i] + beta * b[i];
}

__attribute__((target("avx512f")))
static void wubu_vec_lin_avx512(double *out, const double *a, const double *b,
                                double alpha, double beta, size_t n)
{
    __m512d va = _mm512_set1_pd(alpha);
    __m512d vb = _mm512_set1_pd(beta);
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        __m512d x = _mm512_loadu_pd(a + i);
        __m512d y = _mm512_loadu_pd(b + i);
        _mm512_storeu_pd(out + i, _mm512_fmadd_pd(va, x, _mm512_mul_pd(vb, y)));
    }
    for (; i < n; i++) out[i] = alpha * a[i] + beta * b[i];
}

__attribute__((target("avx2,fma")))
static double wubu_f32_norm2_avx2(const float *x, size_t n)
{
    __m256d acc = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        __m256d v = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
        acc = _mm256_fmadd_pd(v, v, acc);
    }
    double tmp[4];
    _mm256_storeu_pd(tmp, acc);
    double s = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; i < n; i++) s += (double)x[i] * (double)x[i];
    return s;
}

__attribute__((target("avx512f")))
static double wubu_f32_norm2_avx512(const float *x, size_t n)
{
    __m512d acc = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        __m512d v = _mm512_cvtps_pd(_mm256_loadu_ps(x + i));
        acc = _mm512_fmadd_pd(v, v, acc);
    }
    double s = _mm512_reduce_add_pd(acc);
    for (; i < n; i++) s += (double)x[i] * (double)x[i];
    return s;
}

__attribute__((target("avx2,fma")))
static double wubu_f32_dot_avx2(const float *a, const float *b, size_t n)
{
    __m256d acc = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        __m256d va = _mm256_cvtps_pd(_mm_loadu_ps(a + i));
        __m256d vb = _mm256_cvtps_pd(_mm_loadu_ps(b + i));
        acc = _mm256_fmadd_pd(va, vb, acc);
    }
    double tmp[4];
    _mm256_storeu_pd(tmp, acc);
    double s = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; i < n; i++) s += (double)a[i] * (double)b[i];
    return s;
}

__attribute__((target("avx512f")))
static double wubu_f32_dot_avx512(const float *a, const float *b, size_t n)
{
    __m512d acc = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        __m512d va = _mm512_cvtps_pd(_mm256_loadu_ps(a + i));
        __m512d vb = _mm512_cvtps_pd(_mm256_loadu_ps(b + i));
        acc = _mm512_fmadd_pd(va, vb, acc);
    }
    double s = _mm512_reduce_add_pd(acc);
    for (; i < n; i++) s += (double)a[i] * (double)b[i];
    return s;
}

__attribute__((target("avx2,fma")))
static void wubu_f32_lin_avx2(float *out, const float *a, const float *b,
                              double alpha, double beta, size_t n)
{
    __m256d va = _mm256_set1_pd(alpha);
    __m256d vb = _mm256_set1_pd(beta);
    size_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        __m256d x = _mm256_cvtps_pd(_mm_loadu_ps(a + i));
        __m256d y = _mm256_cvtps_pd(_mm_loadu_ps(b + i));
        _mm_storeu_ps(out + i, _mm256_cvtpd_ps(_mm256_fmadd_pd(va, x, _mm256_mul_pd(vb, y))));
    }
    for (; i < n; i++) out[i] = (float)(alpha * (double)a[i] + beta * (double)b[i]);
}

__attribute__((target("avx512f")))
static void wubu_f32_lin_avx512(float *out, const float *a, const float *b,
                                double alpha, double beta, size_t n)
{
    __m512d va = _mm512_set1_pd(alpha);
    __m512d vb = _mm512_set1_pd(beta);
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        __m512d x = _mm512_cvtps_pd(_mm256_loadu_ps(a + i));
        __m512d y = _mm512_cvtps_pd(_mm256_loadu_ps(b + i));
        _mm256_storeu_ps(out + i, _mm512_cvtpd_ps(_mm512_fmadd_pd(va, x, _mm512_mul_pd(vb, y))));
    }
    for (; i < n; i++) out[i] = (float)(alpha * (double)a[i] + beta * (double)b[i]);
}
#endif

static inline int wubu_runtime_simd_rank(void)
{
#if WUBU_MODEL_X86_SIMD
    WuBuKernelIsa isa = wubu_kernel_active_isa();
    if (isa == WUBU_KERNEL_ISA_AVX512F) return 2;
    if (isa == WUBU_KERNEL_ISA_AVX2) return 1;
#endif
    return 0;
}

static double wubu_vec_norm2_d(const double *x, size_t n)
{
    const int rank = wubu_runtime_simd_rank();
    double s = 0.0;
    for (size_t off = 0; off < n; off += WUBU_VEC_BLOCK) {
        size_t len = (n - off < WUBU_VEC_BLOCK) ? (n - off) : WUBU_VEC_BLOCK;
#if WUBU_MODEL_X86_SIMD
        if (rank >= 2) { s += wubu_vec_norm2_avx512(x + off, len); continue; }
        if (rank == 1) { s += wubu_vec_norm2_avx2(x + off, len); continue; }
#endif
        for (size_t i = 0; i < len; i++) s += x[off + i] * x[off + i];
    }
    return s;
}

static double wubu_vec_dot_d(const double *a, const double *b, size_t n)
{
    const int rank = wubu_runtime_simd_rank();
    double s = 0.0;
    for (size_t off = 0; off < n; off += WUBU_VEC_BLOCK) {
        size_t len = (n - off < WUBU_VEC_BLOCK) ? (n - off) : WUBU_VEC_BLOCK;
#if WUBU_MODEL_X86_SIMD
        if (rank >= 2) { s += wubu_vec_dot_avx512(a + off, b + off, len); continue; }
        if (rank == 1) { s += wubu_vec_dot_avx2(a + off, b + off, len); continue; }
#endif
        for (size_t i = 0; i < len; i++) s += a[off + i] * b[off + i];
    }
    return s;
}

static void wubu_vec_dot3_d(const double *u, const double *v,
                            double *uu, double *vv, double *uv, size_t n)
{
    const int rank = wubu_runtime_simd_rank();
    double su = 0.0, sv = 0.0, sx = 0.0;
    for (size_t off = 0; off < n; off += WUBU_VEC_BLOCK) {
        size_t len = (n - off < WUBU_VEC_BLOCK) ? (n - off) : WUBU_VEC_BLOCK;
#if WUBU_MODEL_X86_SIMD
        if (rank >= 2) {
            double bu = 0.0, bv = 0.0, bx = 0.0;
            wubu_vec_dot3_avx512(u + off, v + off, &bu, &bv, &bx, len);
            su += bu; sv += bv; sx += bx;
            continue;
        }
        if (rank == 1) {
            double bu = 0.0, bv = 0.0, bx = 0.0;
            wubu_vec_dot3_avx2(u + off, v + off, &bu, &bv, &bx, len);
            su += bu; sv += bv; sx += bx;
            continue;
        }
#endif
        for (size_t i = 0; i < len; i++) {
            su += u[off + i] * u[off + i];
            sv += v[off + i] * v[off + i];
            sx += u[off + i] * v[off + i];
        }
    }
    if (uu) *uu = su;
    if (vv) *vv = sv;
    if (uv) *uv = sx;
}

static void wubu_vec_lin_d(double *out, const double *a, const double *b,
                           double alpha, double beta, size_t n)
{
    const int rank = wubu_runtime_simd_rank();
    for (size_t off = 0; off < n; off += WUBU_VEC_BLOCK) {
        size_t len = (n - off < WUBU_VEC_BLOCK) ? (n - off) : WUBU_VEC_BLOCK;
#if WUBU_MODEL_X86_SIMD
        if (rank >= 2) { wubu_vec_lin_avx512(out + off, a + off, b + off, alpha, beta, len); continue; }
        if (rank == 1) { wubu_vec_lin_avx2(out + off, a + off, b + off, alpha, beta, len); continue; }
#endif
        for (size_t i = 0; i < len; i++) out[off + i] = alpha * a[off + i] + beta * b[off + i];
    }
}

static double wubu_f32_norm2_d(const float *x, size_t n)
{
    const int rank = wubu_runtime_simd_rank();
    double s = 0.0;
    for (size_t off = 0; off < n; off += WUBU_VEC_BLOCK) {
        size_t len = (n - off < WUBU_VEC_BLOCK) ? (n - off) : WUBU_VEC_BLOCK;
#if WUBU_MODEL_X86_SIMD
        if (rank >= 2) { s += wubu_f32_norm2_avx512(x + off, len); continue; }
        if (rank == 1) { s += wubu_f32_norm2_avx2(x + off, len); continue; }
#endif
        for (size_t i = 0; i < len; i++) {
            double v = (double)x[off + i];
            s += v * v;
        }
    }
    return s;
}

static double wubu_f32_dot_d(const float *a, const float *b, size_t n)
{
    const int rank = wubu_runtime_simd_rank();
    double s = 0.0;
    for (size_t off = 0; off < n; off += WUBU_VEC_BLOCK) {
        size_t len = (n - off < WUBU_VEC_BLOCK) ? (n - off) : WUBU_VEC_BLOCK;
#if WUBU_MODEL_X86_SIMD
        if (rank >= 2) { s += wubu_f32_dot_avx512(a + off, b + off, len); continue; }
        if (rank == 1) { s += wubu_f32_dot_avx2(a + off, b + off, len); continue; }
#endif
        for (size_t i = 0; i < len; i++) s += (double)a[off + i] * (double)b[off + i];
    }
    return s;
}

static void wubu_f32_lin_d(float *out, const float *a, const float *b,
                           double alpha, double beta, size_t n)
{
    const int rank = wubu_runtime_simd_rank();
    for (size_t off = 0; off < n; off += WUBU_VEC_BLOCK) {
        size_t len = (n - off < WUBU_VEC_BLOCK) ? (n - off) : WUBU_VEC_BLOCK;
#if WUBU_MODEL_X86_SIMD
        if (rank >= 2) { wubu_f32_lin_avx512(out + off, a + off, b + off, alpha, beta, len); continue; }
        if (rank == 1) { wubu_f32_lin_avx2(out + off, a + off, b + off, alpha, beta, len); continue; }
#endif
        for (size_t i = 0; i < len; i++)
            out[off + i] = (float)(alpha * (double)a[off + i] + beta * (double)b[off + i]);
    }
}

/* ---------------------------------------------------------------------------
 * Runtime-dispatched logit argmax + 64-byte block copy + IEEE-754 fp16 codec.
 * These back the unified decode machine (wubu_generate, wubu_generate_stream,
 * wubu_generate_speculative) and the checkpoint block copy path. The scalar
 * loops are the portable oracle; AVX2 / AVX-512F paths are chosen at run time
 * through wubu_runtime_simd_rank() so differential tests can force scalar.
 * ------------------------------------------------------------------------- */
static int wubu_logit_argmax_scalar(const float *x, size_t n)
{
    if (!x || n == 0u) return -1;
    int best = 0;
    for (size_t i = 1u; i < n; i++) {
        if (x[i] > x[best]) best = (int)i;
    }
    return best;
}

#if WUBU_MODEL_X86_SIMD
__attribute__((target("avx2")))
static float wubu_logit_max_avx2(const float *x, size_t n)
{
    size_t i = 0u;
    float best = -FLT_MAX;
    if (n >= 8u) {
        __m256 vmax = _mm256_loadu_ps(x);
        i = 8u;
        for (; i + 8u <= n; i += 8u) {
            __m256 v = _mm256_loadu_ps(x + i);
            vmax = _mm256_max_ps(vmax, v);
        }
        float lanes[8];
        _mm256_storeu_ps(lanes, vmax);
        for (int k = 0; k < 8; k++) if (lanes[k] > best) best = lanes[k];
    }
    for (; i < n; i++) if (x[i] > best) best = x[i];
    return best;
}

__attribute__((target("avx512f")))
static float wubu_logit_max_avx512(const float *x, size_t n)
{
    size_t i = 0u;
    float best = -FLT_MAX;
    if (n >= 16u) {
        __m512 vmax = _mm512_loadu_ps(x);
        i = 16u;
        for (; i + 16u <= n; i += 16u) {
            __m512 v = _mm512_loadu_ps(x + i);
            vmax = _mm512_max_ps(vmax, v);
        }
        best = _mm512_reduce_max_ps(vmax);
    }
    for (; i < n; i++) if (x[i] > best) best = x[i];
    return best;
}

__attribute__((target("avx2")))
static void wubu_block_copy_avx2(void *dst, const void *src, size_t nbytes)
{
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t i = 0u;
    for (; i + 32u <= nbytes; i += 32u)
        _mm256_storeu_si256((__m256i *)(d + i), _mm256_loadu_si256((const __m256i *)(s + i)));
    for (; i < nbytes; i++) d[i] = s[i];
}

__attribute__((target("avx512f")))
static void wubu_block_copy_avx512(void *dst, const void *src, size_t nbytes)
{
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t i = 0u;
    for (; i + 64u <= nbytes; i += 64u)
        _mm512_storeu_si512((void *)(d + i), _mm512_loadu_si512((const void *)(s + i)));
    for (; i < nbytes; i++) d[i] = s[i];
}
#endif

static int wubu_logit_argmax(const float *x, size_t n)
{
    if (!x || n == 0u) return -1;
    if (n > (size_t)INT_MAX) return -1;
    float mx = x[0];
    const int rank = wubu_runtime_simd_rank();
#if WUBU_MODEL_X86_SIMD
    if (rank >= 2) mx = wubu_logit_max_avx512(x, n);
    else if (rank == 1) mx = wubu_logit_max_avx2(x, n);
    else
#endif
    {
        for (size_t i = 1u; i < n; i++) if (x[i] > mx) mx = x[i];
    }
    if (!isfinite(mx)) return wubu_logit_argmax_scalar(x, n);
    for (size_t i = 0u; i < n; i++) if (x[i] == mx) return (int)i;
    return wubu_logit_argmax_scalar(x, n);
}

int wubu_logit_argmax_vocab(const float *logits, uint32_t vocab)
{
    if (!logits || vocab == 0u || vocab > WUBU_MODEL_MAX_VOCAB) return -1;
    return wubu_logit_argmax(logits, (size_t)vocab);
}

static void wubu_block_copy_aligned(void *dst, const void *src, size_t nbytes)
{
    if (!dst || !src || nbytes == 0u) return;
    const int rank = wubu_runtime_simd_rank();
#if WUBU_MODEL_X86_SIMD
    if (rank >= 2) { wubu_block_copy_avx512(dst, src, nbytes); return; }
    if (rank == 1) { wubu_block_copy_avx2(dst, src, nbytes); return; }
#endif
    memcpy(dst, src, nbytes);
}

/* IEEE-754 binary16 (fp16) codec used by the low-memory decode path and by
 * the error-bounded quantized logit/KV shadow. Round-to-nearest-even. */
static uint16_t wubu_f32_to_fp16(float v)
{
    uint32_t bits = 0u;
    memcpy(&bits, &v, sizeof(bits));
    const uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    const int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 128) return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    if (exp > 15) return (uint16_t)(sign | 0x7C00u);
    if (exp < -14) {
        if (exp < -25) return sign;
        uint32_t m = mant | 0x800000u;
        const uint32_t shift = (uint32_t)(-exp - 1);
        uint32_t q = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (q & 1u))) q++;
        return (uint16_t)(sign | q);
    }
    uint32_t hexp = (uint32_t)(exp + 15) << 10;
    uint32_t hmant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u))) {
        hmant++;
        if (hmant == 0x400u) { hmant = 0u; hexp += 0x400u; }
    }
    return (uint16_t)(sign | hexp | hmant);
}

static float wubu_fp16_to_f32(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x400u) == 0u) { mant <<= 1; e--; }
            mant &= 0x3FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline double softplus_d(double x)
{
    if (x > 25.0) return x;
    if (x < -25.0) return exp(x);
    return log1p(exp(x));
}

static size_t tangent_flow_rank_eff(const WuBuConfig *cfg, size_t D)
{
    size_t r = (cfg && cfg->tangent_flow_rank > 0u)
             ? (size_t)cfg->tangent_flow_rank : 8u;
    if (D == 0u) return 0u;
    if (r > D) r = D;
    if (r < 1u) r = 1u;
    return r;
}

static inline double sigmoid_d(double x)
{
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    } else {
        double e = exp(x);
        return e / (1.0 + e);
    }
}

static inline float sigmoid_f(float x)
{
    if (x >= 0.0f) { float e = expf(-x); return 1.0f / (1.0f + e); }
    float e = expf(x);
    return e / (1.0f + e);
}

/* ---------------- Lorentz hyperboloid readout helpers ---------------- */

/* Mix the existing Poincare linear readout with a Lorentz hyperboloid score
 *   z_v = (1 - g) * base_v + g * scale * (-<h(u), h(p_v)>_L),
 * g = sigmoid(mix) and scale are learned scalars shared across the vocabulary,
 * u and p_v are the hidden state and lm_w row smoothly projected into B_c^d.
 * Preserves pre-mix logits in `base_out` and Lorentz scores in `lor_out` when
 * non-NULL (needed by the analytic backward pass). */

/* ---------------- Wave 2B SIMD Primitives (AVX-512F / AVX2+FMA / Scalar) ---------------- */
#if defined(__AVX2__) && defined(__FMA__)
static inline float wubu_hsum256_ps(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

/* Fast degree-5 minimax polynomial expf for AVX2 (W2500-1709), max rel err < 6e-7 */
static inline __m256 wubu_fast_exp256_ps(__m256 x)
{
    const __m256 lo = _mm256_set1_ps(-87.0f);
    const __m256 hi = _mm256_set1_ps(88.0f);
    x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);

    const __m256 log2e  = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);

    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r  = _mm256_fnmadd_ps(fx, ln2_hi, x);
    r = _mm256_fnmadd_ps(fx, ln2_lo, r);

    __m256 p = _mm256_set1_ps(0.0013888889f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.0083333333f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.0416666667f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.1666666667f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    __m256i ki = _mm256_cvtps_epi32(fx);
    ki = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(ki));
}

static inline __m256 wubu_fast_sigmoid256_ps(__m256 x)
{
    __m256 neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
    __m256 ex    = wubu_fast_exp256_ps(neg_x);
    return _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_add_ps(_mm256_set1_ps(1.0f), ex));
}
#endif

#if defined(__AVX512F__)
/* Fast degree-5 minimax polynomial expf for AVX-512F (16 lanes, W2500-1709) */
static inline __m512 wubu_fast_exp512_ps(__m512 x)
{
    const __m512 lo = _mm512_set1_ps(-87.0f);
    const __m512 hi = _mm512_set1_ps(88.0f);
    x = _mm512_min_ps(_mm512_max_ps(x, lo), hi);

    const __m512 log2e  = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);

    __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r  = _mm512_fnmadd_ps(fx, ln2_hi, x);
    r = _mm512_fnmadd_ps(fx, ln2_lo, r);

    __m512 p = _mm512_set1_ps(0.0013888889f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.0083333333f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.0416666667f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.1666666667f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));

    __m512i ki = _mm512_cvtps_epi32(fx);
    ki = _mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(ki));
}

static inline __m512 wubu_fast_sigmoid512_ps(__m512 x)
{
    __m512 neg_x = _mm512_sub_ps(_mm512_setzero_ps(), x);
    __m512 ex    = wubu_fast_exp512_ps(neg_x);
    return _mm512_div_ps(_mm512_set1_ps(1.0f), _mm512_add_ps(_mm512_set1_ps(1.0f), ex));
}
#endif

/* Vectorized SwiGLU forward: m[i] = silu(g[i]) * up[i] (W2500-1519) */
static void wubu_swiglu_fwd_simd(const float *g, const float *up, float *m, size_t n)
{
#if WUBU_MODEL_USE_KERNELS
    wubu_kswiglu_f32(g, up, m, n);
#else
    for (size_t i = 0; i < n; i++) {
        float gv = g[i];
        m[i] = gv * sigmoid_f(gv) * up[i];
    }
#endif
}

/* Wave 4B: Fused single-pass SwiGLU + dot-accum without intermediate m_l buffer (W2500-0461) */
static void wubu_fused_swiglu_inplace_simd(float *g_and_out, const float *up, size_t n)
{
#if WUBU_MODEL_USE_KERNELS
    wubu_kswiglu_f32(g_and_out, up, g_and_out, n);
#else
    for (size_t i = 0; i < n; i++) {
        float gv = g_and_out[i];
        g_and_out[i] = gv * sigmoid_f(gv) * up[i];
    }
#endif
}

/* Vectorized SwiGLU backward: df2 = dm * silu(g); df1 = dm * up * dsilu(g) (W2500-1519) */
static void wubu_swiglu_bwd_simd(const float *g, const float *up,
                                 float *df1, float *df2, size_t n)
{
#if WUBU_MODEL_USE_KERNELS
    wubu_kswiglu_bwd_f32(g, up, df1, df1, df2, n);
#else
    for (size_t i = 0; i < n; i++) {
        double dm  = (double)df1[i];
        double gv  = (double)g[i];
        double uv  = (double)up[i];
        double sg  = sigmoid_d(gv);
        double sl  = gv * sg;
        double dsl = sg + sl * (1.0 - sg);
        df2[i] = (float)(dm * sl);
        df1[i] = (float)(dm * uv * dsl);
    }
#endif
}

/* Wave 6B FFN activation helpers (W2500-0289 GeGLU, W2500-0290 ReLU^2, W2500-0291 fast SiLU) */
static inline double wubu_gelu_tanh_d(double x)
{
    const double k = 0.7978845608028654; /* sqrt(2/pi) */
    double x3 = x * x * x;
    double t = tanh(k * (x + 0.044715 * x3));
    return 0.5 * x * (1.0 + t);
}

static inline double wubu_gelu_tanh_deriv_d(double x)
{
    const double k = 0.7978845608028654;
    double x3 = x * x * x;
    double t = tanh(k * (x + 0.044715 * x3));
    double dt = 1.0 - t * t;
    double dinner = k * (1.0 + 3.0 * 0.044715 * x * x);
    return 0.5 * (1.0 + t) + 0.5 * x * dt * dinner;
}

static inline double wubu_fast_sigmoid_rational_d(double g, double *deriv_out)
{
    double y = 0.5 * g;
    int clamped = 0;
    if (y > 4.97) { y = 4.97; clamped = 1; }
    else if (y < -4.97) { y = -4.97; clamped = 1; }
    double y2 = y * y;
    double N = y * (135135.0 + y2 * (17325.0 + y2 * (378.0 + y2)));
    double D = 135135.0 + y2 * (62370.0 + y2 * (3150.0 + y2 * 28.0));
    double t = N / D;
    if (deriv_out) {
        if (clamped) {
            *deriv_out = 0.0;
        } else {
            double Np = 135135.0 + y2 * (51975.0 + y2 * (1890.0 + 7.0 * y2));
            double Dp = y * (124740.0 + y2 * (12600.0 + 168.0 * y2));
            *deriv_out = 0.25 * (Np * D - N * Dp) / (D * D);
        }
    }
    return 0.5 + 0.5 * t;
}

static inline double wubu_fast_silu_s_d(double g)
{
    return wubu_fast_sigmoid_rational_d(g, NULL);
}

static inline double wubu_fast_silu_deriv_d(double g)
{
    double ds = 0.0;
    double s = wubu_fast_sigmoid_rational_d(g, &ds);
    return s + g * ds;
}

static void wubu_geglu_fwd(const float *g, const float *up, float *out, size_t n)
{
    for (size_t i = 0; i < n; i++)
        out[i] = (float)(wubu_gelu_tanh_d((double)g[i]) * (double)up[i]);
}

static void wubu_geglu_bwd(const float *g, const float *up, float *df_gate, float *df_up, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        double dm = (double)df_gate[i];
        double gv = (double)g[i];
        double uv = (double)up[i];
        df_up[i]   = (float)(dm * wubu_gelu_tanh_d(gv));
        df_gate[i] = (float)(dm * uv * wubu_gelu_tanh_deriv_d(gv));
    }
}

static void wubu_relu2_fwd(const float *g, const float *up, float *out, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        double r = (double)g[i] > 0.0 ? (double)g[i] : 0.0;
        out[i] = (float)(r * r * (double)up[i]);
    }
}

static void wubu_relu2_bwd(const float *g, const float *up, float *df_gate, float *df_up, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        double dm = (double)df_gate[i];
        double r  = (double)g[i] > 0.0 ? (double)g[i] : 0.0;
        df_up[i]   = (float)(dm * r * r);
        df_gate[i] = (float)(dm * (double)up[i] * 2.0 * r);
    }
}

static void wubu_fast_silu_gate_fwd(const float *g, const float *up, float *out, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        double gv = (double)g[i];
        out[i] = (float)(gv * wubu_fast_silu_s_d(gv) * (double)up[i]);
    }
}

static void wubu_fast_silu_gate_bwd(const float *g, const float *up, float *df_gate, float *df_up, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        double dm = (double)df_gate[i];
        double gv = (double)g[i];
        double uv = (double)up[i];
        df_up[i]   = (float)(dm * gv * wubu_fast_silu_s_d(gv));
        df_gate[i] = (float)(dm * uv * wubu_fast_silu_deriv_d(gv));
    }
}

/* Vectorized global gradient squared-norm reduction (W2500-1531).
 * Runtime-dispatched (AVX-512F / AVX2+FMA / scalar) with cache blocking. */
static double wubu_grad_norm2_f64_simd(const double *grad, size_t n)
{
    return wubu_vec_norm2_d(grad, n);
}

/* Vectorized depthwise causal Conv1d (K=4) + SiLU residual forward (W2500-1524) */
static void wubu_conv1d_silu_fwd_simd(const float *xn1, const float *conv_w,
                                      const float *conv_b, float *cz, float *xc,
                                      size_t T, size_t D)
{
    /* Transpose conv_w (D x 4) into 4 contiguous channel vectors cw[k][D] */
    float cw_stack[4u * 512u];
    float *cw = (D <= 512u) ? cw_stack : (float *)malloc(4u * D * sizeof(float));
    if (!cw) {
        for (size_t t = 0; t < T; t++) {
            const float *xnt = xn1 + t * D;
            float *czt = cz + t * D;
            float *xct = xc + t * D;
            for (size_t j = 0; j < D; j++) {
                const float *wj = conv_w + j * WUBU_MODEL_CONV_K;
                double z = (double)conv_b[j];
                for (size_t k = 0; k < WUBU_MODEL_CONV_K && k <= t; k++) {
                    z += (double)wj[k] * (double)xn1[(t - k) * D + j];
                }
                float zf = (float)z;
                czt[j] = zf;
                xct[j] = xnt[j] + zf * sigmoid_f(zf);
            }
        }
        return;
    }
    float *cw0 = cw;
    float *cw1 = cw + D;
    float *cw2 = cw + 2u * D;
    float *cw3 = cw + 3u * D;
    for (size_t j = 0; j < D; j++) {
        const float *wj = conv_w + j * WUBU_MODEL_CONV_K;
        cw0[j] = wj[0]; cw1[j] = wj[1]; cw2[j] = wj[2]; cw3[j] = wj[3];
    }

    for (size_t t = 0; t < T; t++) {
        const float *x0 = xn1 + t * D;
        const float *x1 = (t >= 1u) ? (xn1 + (t - 1u) * D) : NULL;
        const float *x2 = (t >= 2u) ? (xn1 + (t - 2u) * D) : NULL;
        const float *x3 = (t >= 3u) ? (xn1 + (t - 3u) * D) : NULL;
        float *czt = cz + t * D;
        float *xct = xc + t * D;
        size_t j = 0;
#if defined(__AVX512F__)
        for (; j + 16u <= D; j += 16u) {
            __m512 vx0 = _mm512_loadu_ps(x0 + j);
            __m512 vz  = _mm512_fmadd_ps(_mm512_loadu_ps(cw0 + j), vx0, _mm512_loadu_ps(conv_b + j));
            if (x1) vz = _mm512_fmadd_ps(_mm512_loadu_ps(cw1 + j), _mm512_loadu_ps(x1 + j), vz);
            if (x2) vz = _mm512_fmadd_ps(_mm512_loadu_ps(cw2 + j), _mm512_loadu_ps(x2 + j), vz);
            if (x3) vz = _mm512_fmadd_ps(_mm512_loadu_ps(cw3 + j), _mm512_loadu_ps(x3 + j), vz);
            _mm512_storeu_ps(czt + j, vz);
            __m512 sg = wubu_fast_sigmoid512_ps(vz);
            _mm512_storeu_ps(xct + j, _mm512_fmadd_ps(vz, sg, vx0));
        }
#elif defined(__AVX2__) && defined(__FMA__)
        for (; j + 8u <= D; j += 8u) {
            __m256 vx0 = _mm256_loadu_ps(x0 + j);
            __m256 vz  = _mm256_fmadd_ps(_mm256_loadu_ps(cw0 + j), vx0, _mm256_loadu_ps(conv_b + j));
            if (x1) vz = _mm256_fmadd_ps(_mm256_loadu_ps(cw1 + j), _mm256_loadu_ps(x1 + j), vz);
            if (x2) vz = _mm256_fmadd_ps(_mm256_loadu_ps(cw2 + j), _mm256_loadu_ps(x2 + j), vz);
            if (x3) vz = _mm256_fmadd_ps(_mm256_loadu_ps(cw3 + j), _mm256_loadu_ps(x3 + j), vz);
            _mm256_storeu_ps(czt + j, vz);
            __m256 sg = wubu_fast_sigmoid256_ps(vz);
            _mm256_storeu_ps(xct + j, _mm256_fmadd_ps(vz, sg, vx0));
        }
#endif
        for (; j < D; j++) {
            double z = (double)conv_b[j] + (double)cw0[j] * (double)x0[j];
            if (x1) z += (double)cw1[j] * (double)x1[j];
            if (x2) z += (double)cw2[j] * (double)x2[j];
            if (x3) z += (double)cw3[j] * (double)x3[j];
            float zf = (float)z;
            czt[j] = zf;
            xct[j] = x0[j] + zf * sigmoid_f(zf);
        }
    }
    if (cw != cw_stack) free(cw);
}

/* Vectorized depthwise causal Conv1d (K=4) + SiLU residual backward (W2500-1525) */
static void wubu_conv1d_silu_bwd_simd(const float *xn1, const float *conv_w,
                                      const float *cz, const float *dxc,
                                      float *dxn1, double *g_conv_w, double *g_conv_b,
                                      size_t T, size_t D)
{
    memset(dxn1, 0, T * D * sizeof(float));
    float cw_stack[4u * 512u];
    float dz_stack[512u];
    double gcw_stack[4u * 512u];
    float *cw  = (D <= 512u) ? cw_stack  : (float *)malloc(4u * D * sizeof(float));
    float *dz  = (D <= 512u) ? dz_stack  : (float *)malloc(D * sizeof(float));
    double *gcw = (D <= 512u) ? gcw_stack : (double *)malloc(4u * D * sizeof(double));
    if (!cw || !dz || !gcw) {
        if (cw && cw != cw_stack) free(cw);
        if (dz && dz != dz_stack) free(dz);
        if (gcw && gcw != gcw_stack) free(gcw);
        for (size_t t = 0; t < T; t++) {
            const float *dxct = dxc + t * D;
            const float *czt  = cz + t * D;
            float *dxn_t      = dxn1 + t * D;
            for (size_t j = 0; j < D; j++) {
                double d = (double)dxct[j];
                dxn_t[j] += (float)d;
                double z = (double)czt[j];
                double sg = sigmoid_d(z);
                double dzv = d * (sg + z * sg * (1.0 - sg));
                g_conv_b[j] += dzv;
                const float *wj = conv_w + j * WUBU_MODEL_CONV_K;
                double *gwj = g_conv_w + j * WUBU_MODEL_CONV_K;
                for (size_t k = 0; k < WUBU_MODEL_CONV_K && k <= t; k++) {
                    size_t tk = t - k;
                    gwj[k] += dzv * (double)xn1[tk * D + j];
                    dxn1[tk * D + j] += (float)(dzv * (double)wj[k]);
                }
            }
        }
        return;
    }

    float *cw0 = cw, *cw1 = cw + D, *cw2 = cw + 2u * D, *cw3 = cw + 3u * D;
    for (size_t j = 0; j < D; j++) {
        const float *wj = conv_w + j * WUBU_MODEL_CONV_K;
        cw0[j] = wj[0]; cw1[j] = wj[1]; cw2[j] = wj[2]; cw3[j] = wj[3];
    }
    memset(gcw, 0, 4u * D * sizeof(double));
    double *gcw0 = gcw, *gcw1 = gcw + D, *gcw2 = gcw + 2u * D, *gcw3 = gcw + 3u * D;

    for (size_t t = 0; t < T; t++) {
        const float *dxct = dxc + t * D;
        const float *czt  = cz + t * D;
        float *dxn0 = dxn1 + t * D;
        float *dxn1p = (t >= 1u) ? (dxn1 + (t - 1u) * D) : NULL;
        float *dxn2p = (t >= 2u) ? (dxn1 + (t - 2u) * D) : NULL;
        float *dxn3p = (t >= 3u) ? (dxn1 + (t - 3u) * D) : NULL;
        const float *x0 = xn1 + t * D;
        const float *x1 = (t >= 1u) ? (xn1 + (t - 1u) * D) : NULL;
        const float *x2 = (t >= 2u) ? (xn1 + (t - 2u) * D) : NULL;
        const float *x3 = (t >= 3u) ? (xn1 + (t - 3u) * D) : NULL;

        size_t j = 0;
#if defined(__AVX512F__)
        const __m512 ones = _mm512_set1_ps(1.0f);
        for (; j + 16u <= D; j += 16u) {
            __m512 vd = _mm512_loadu_ps(dxct + j);
            __m512 vz = _mm512_loadu_ps(czt + j);
            __m512 sg = wubu_fast_sigmoid512_ps(vz);
            __m512 dsl = _mm512_fmadd_ps(_mm512_mul_ps(vz, sg), _mm512_sub_ps(ones, sg), sg);
            __m512 vdz = _mm512_mul_ps(vd, dsl);
            _mm512_storeu_ps(dz + j, vdz);
            _mm512_storeu_ps(dxn0 + j, _mm512_add_ps(_mm512_loadu_ps(dxn0 + j), _mm512_fmadd_ps(vdz, _mm512_loadu_ps(cw0 + j), vd)));
            if (dxn1p) _mm512_storeu_ps(dxn1p + j, _mm512_fmadd_ps(vdz, _mm512_loadu_ps(cw1 + j), _mm512_loadu_ps(dxn1p + j)));
            if (dxn2p) _mm512_storeu_ps(dxn2p + j, _mm512_fmadd_ps(vdz, _mm512_loadu_ps(cw2 + j), _mm512_loadu_ps(dxn2p + j)));
            if (dxn3p) _mm512_storeu_ps(dxn3p + j, _mm512_fmadd_ps(vdz, _mm512_loadu_ps(cw3 + j), _mm512_loadu_ps(dxn3p + j)));
        }
#elif defined(__AVX2__) && defined(__FMA__)
        const __m256 ones = _mm256_set1_ps(1.0f);
        for (; j + 8u <= D; j += 8u) {
            __m256 vd = _mm256_loadu_ps(dxct + j);
            __m256 vz = _mm256_loadu_ps(czt + j);
            __m256 sg = wubu_fast_sigmoid256_ps(vz);
            __m256 dsl = _mm256_fmadd_ps(_mm256_mul_ps(vz, sg), _mm256_sub_ps(ones, sg), sg);
            __m256 vdz = _mm256_mul_ps(vd, dsl);
            _mm256_storeu_ps(dz + j, vdz);
            _mm256_storeu_ps(dxn0 + j, _mm256_add_ps(_mm256_loadu_ps(dxn0 + j), _mm256_fmadd_ps(vdz, _mm256_loadu_ps(cw0 + j), vd)));
            if (dxn1p) _mm256_storeu_ps(dxn1p + j, _mm256_fmadd_ps(vdz, _mm256_loadu_ps(cw1 + j), _mm256_loadu_ps(dxn1p + j)));
            if (dxn2p) _mm256_storeu_ps(dxn2p + j, _mm256_fmadd_ps(vdz, _mm256_loadu_ps(cw2 + j), _mm256_loadu_ps(dxn2p + j)));
            if (dxn3p) _mm256_storeu_ps(dxn3p + j, _mm256_fmadd_ps(vdz, _mm256_loadu_ps(cw3 + j), _mm256_loadu_ps(dxn3p + j)));
        }
#endif
        for (; j < D; j++) {
            double d = (double)dxct[j];
            double z = (double)czt[j];
            double sg = sigmoid_d(z);
            double dzv = d * (sg + z * sg * (1.0 - sg));
            dz[j] = (float)dzv;
            dxn0[j] += (float)(d + dzv * (double)cw0[j]);
            if (dxn1p) dxn1p[j] += (float)(dzv * (double)cw1[j]);
            if (dxn2p) dxn2p[j] += (float)(dzv * (double)cw2[j]);
            if (dxn3p) dxn3p[j] += (float)(dzv * (double)cw3[j]);
        }

        /* Accumulate parameter gradients in f64 */
#if defined(__AVX512F__)
        if (x1 && x2 && x3) {
            size_t c = 0;
            for (; c + 7u < D; c += 8u) {
                __m512d vdz = _mm512_cvtps_pd(_mm256_loadu_ps(dz + c));
                _mm512_storeu_pd(g_conv_b + c,
                    _mm512_add_pd(_mm512_loadu_pd(g_conv_b + c), vdz));
                _mm512_storeu_pd(gcw0 + c, _mm512_fmadd_pd(vdz,
                    _mm512_cvtps_pd(_mm256_loadu_ps(x0 + c)), _mm512_loadu_pd(gcw0 + c)));
                _mm512_storeu_pd(gcw1 + c, _mm512_fmadd_pd(vdz,
                    _mm512_cvtps_pd(_mm256_loadu_ps(x1 + c)), _mm512_loadu_pd(gcw1 + c)));
                _mm512_storeu_pd(gcw2 + c, _mm512_fmadd_pd(vdz,
                    _mm512_cvtps_pd(_mm256_loadu_ps(x2 + c)), _mm512_loadu_pd(gcw2 + c)));
                _mm512_storeu_pd(gcw3 + c, _mm512_fmadd_pd(vdz,
                    _mm512_cvtps_pd(_mm256_loadu_ps(x3 + c)), _mm512_loadu_pd(gcw3 + c)));
            }
            for (; c < D; c++) {
                double dzv = (double)dz[c];
                g_conv_b[c] += dzv;
                gcw0[c] += dzv * (double)x0[c];
                gcw1[c] += dzv * (double)x1[c];
                gcw2[c] += dzv * (double)x2[c];
                gcw3[c] += dzv * (double)x3[c];
            }
        } else
#endif
        {
            for (size_t c = 0; c < D; c++) {
                double dzv = (double)dz[c];
                g_conv_b[c] += dzv;
                gcw0[c] += dzv * (double)x0[c];
                if (x1) gcw1[c] += dzv * (double)x1[c];
                if (x2) gcw2[c] += dzv * (double)x2[c];
                if (x3) gcw3[c] += dzv * (double)x3[c];
            }
        }
    }
    for (size_t j = 0; j < D; j++) {
        double *gwj = g_conv_w + j * WUBU_MODEL_CONV_K;
        gwj[0] += gcw0[j]; gwj[1] += gcw1[j]; gwj[2] += gcw2[j]; gwj[3] += gcw3[j];
    }
    if (cw != cw_stack) free(cw);
    if (dz != dz_stack) free(dz);
    if (gcw != gcw_stack) free(gcw);
}

/* Vectorized softmax + CE + Z-loss over V=256 (W2500-1526, W2500-1527, W2500-1709).
 * fastpath != 0 routes through the runtime-dispatched fused online-softmax
 * control path; fastpath == 0 keeps the exact baseline implementation. */
static double wubu_softmax_ce_row_simd(float *lt, const float *lm_b, size_t V,
                                       uint8_t tgt, double softcap, double zl,
                                       double inv_T, double *g_lm_b,
                                       uint32_t fastpath)
{
    double cap_u_stack[WUBU_MODEL_VOCAB];
    double *cap_u = cap_u_stack;
    bool cap_u_heap = false;
    if (V > (size_t)WUBU_MODEL_VOCAB) {
        cap_u = (double *)malloc(V * sizeof(double));
        if (!cap_u) return 1e30;
        cap_u_heap = true;
    }

    if (fastpath != 0u) {
        if (softcap > 0.0) {
            for (size_t v = 0; v < V; v++) {
                double val = (double)lt[v] + (double)lm_b[v];
                double u = tanh(val / softcap);
                cap_u[v] = u;
                lt[v] = (float)(softcap * u);
            }
        } else {
            for (size_t v = 0; v < V; v++)
                lt[v] = (float)((double)lt[v] + (double)lm_b[v]);
        }
        double x_tgt = (double)lt[tgt];
        WuBuFastPathCfg fp;
        wubu_model_fastpath_cfg(&fp, V);
        fp.isa = WUBU_FASTPATH_AUTO;
        double lse = 0.0;
        if (wubu_fastpath_online_softmax_f32(&fp, lt, lt, V, &lse) == 0) {
            double loss = 0.0;
            if (zl > 0.0) loss += zl * lse * lse;
            loss += lse - x_tgt;
            if (g_lm_b) {
                if (softcap > 0.0) {
                    for (size_t v = 0; v < V; v++) {
                        double p = (double)lt[v];
                        double g = (p - ((v == (size_t)tgt) ? 1.0 : 0.0) +
                                    2.0 * zl * lse * p) * inv_T;
                        g *= (1.0 - cap_u[v] * cap_u[v]);
                        lt[v] = (float)g;
                        g_lm_b[v] += g;
                    }
                } else {
                    const double scale_p_d = (1.0 + 2.0 * zl * lse) * inv_T;
                    for (size_t v = 0; v < V; v++) {
                        double g = (double)lt[v] * scale_p_d -
                                   ((v == (size_t)tgt) ? inv_T : 0.0);
                        lt[v] = (float)g;
                        g_lm_b[v] += g;
                    }
                }
            }
            if (cap_u_heap) free(cap_u);
            return loss;
        }
    }

    double sum_e = 1.0;
    double lse;
    float mxf = 0.0f;

    if (softcap > 0.0) {
        for (size_t v = 0; v < V; v++) {
            double val = (double)lt[v] + (double)lm_b[v];
            double u = tanh(val / softcap);
            cap_u[v] = u;
            lt[v] = (float)(softcap * u);
        }
        /* Fused max-shift + SIMD exp + double reduction, the warm-up stage of
         * wubu_kfused_softmax_f32. Replaces the previous wubu_kmax_f32 +
         * wubu_kexp_sum_f32 sequence with one pass over the row and keeps the
         * double-precision normalization used by the analytic softmax grad. */
        sum_e = wubu_kfused_exp_sum_f32(lt, lt, V, &mxf);
        lse = (double)mxf + log(sum_e > 1e-30 ? sum_e : 1e-30);
    } else {
        wubu_kaxpy_f32(1.0f, lm_b, lt, V);
        sum_e = wubu_kfused_exp_sum_f32(lt, lt, V, &mxf);
        lse = (double)mxf + log(sum_e > 1e-30 ? sum_e : 1e-30);
    }
    wubu_kernel_scalar_transcendental_note();

    double loss = 0.0;
    if (zl > 0.0) loss += zl * lse * lse;
    double inv_s = 1.0 / sum_e;
    double pt = (double)lt[tgt] * inv_s;
    wubu_kernel_scalar_transcendental_note();
    loss -= log(pt > 1e-30 ? pt : 1e-30);

    if (g_lm_b) {
        if (softcap > 0.0) {
            for (size_t v = 0; v < V; v++) {
                double p = (double)lt[v] * inv_s;
                double g = (p - ((v == (size_t)tgt) ? 1.0 : 0.0) + 2.0 * zl * lse * p) * inv_T;
                g *= (1.0 - cap_u[v] * cap_u[v]);
                lt[v] = (float)g;
                g_lm_b[v] += g;
            }
        } else {
            const double scale_p_d = (inv_s * (1.0 + 2.0 * zl * lse)) * inv_T;
            for (size_t v = 0; v < V; v++) {
                double g = (double)lt[v] * scale_p_d -
                           ((v == (size_t)tgt) ? inv_T : 0.0);
                lt[v] = (float)g;
                g_lm_b[v] += g;
            }
        }
    }
    if (cap_u_heap) free(cap_u);
    return loss;
}

/* Vectorized AdamW slice update (W2500-1530, W2500-1562) */
static void wubu_adamw_range_simd(float *params, float *opt_m, float *opt_v,
                                  const double *grad, size_t n,
                                  double clip_scale, double beta1, double beta2,
                                  double inv_bc2, double step_lr, double eps,
                                  double wd_mul, bool do_wd)
{
    size_t i = 0;
#if defined(__AVX512F__)
    const __m512 vclip = _mm512_set1_ps((float)clip_scale);
    const __m512 vb1   = _mm512_set1_ps((float)beta1);
    const __m512 vom1  = _mm512_set1_ps((float)(1.0 - beta1));
    const __m512 vb2   = _mm512_set1_ps((float)beta2);
    const __m512 vom2  = _mm512_set1_ps((float)(1.0 - beta2));
    const __m512 vbc2  = _mm512_set1_ps((float)inv_bc2);
    const __m512 vlr   = _mm512_set1_ps((float)step_lr);
    const __m512 veps  = _mm512_set1_ps((float)eps);
    const __m512 vwd   = _mm512_set1_ps((float)wd_mul);
    for (; i + 16u <= n; i += 16u) {
        __m256 gl = _mm512_cvtpd_ps(_mm512_loadu_pd(grad + i));
        __m256 gh = _mm512_cvtpd_ps(_mm512_loadu_pd(grad + i + 8u));
        __m512 vg = _mm512_mul_ps(_mm512_insertf32x8(_mm512_castps256_ps512(gl), gh, 1), vclip);
        __m512 vm = _mm512_fmadd_ps(vb1, _mm512_loadu_ps(opt_m + i), _mm512_mul_ps(vom1, vg));
        __m512 vv = _mm512_fmadd_ps(vb2, _mm512_loadu_ps(opt_v + i), _mm512_mul_ps(vom2, _mm512_mul_ps(vg, vg)));
        _mm512_storeu_ps(opt_m + i, vm);
        _mm512_storeu_ps(opt_v + i, vv);
        __m512 vp = _mm512_loadu_ps(params + i);
        if (do_wd) vp = _mm512_mul_ps(vp, vwd);
        __m512 denom = _mm512_add_ps(_mm512_sqrt_ps(_mm512_mul_ps(vv, vbc2)), veps);
        vp = _mm512_fnmadd_ps(vlr, _mm512_div_ps(vm, denom), vp);
        _mm512_storeu_ps(params + i, vp);
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256 vclip = _mm256_set1_ps((float)clip_scale);
    const __m256 vb1   = _mm256_set1_ps((float)beta1);
    const __m256 vom1  = _mm256_set1_ps((float)(1.0 - beta1));
    const __m256 vb2   = _mm256_set1_ps((float)beta2);
    const __m256 vom2  = _mm256_set1_ps((float)(1.0 - beta2));
    const __m256 vbc2  = _mm256_set1_ps((float)inv_bc2);
    const __m256 vlr   = _mm256_set1_ps((float)step_lr);
    const __m256 veps  = _mm256_set1_ps((float)eps);
    const __m256 vwd   = _mm256_set1_ps((float)wd_mul);
    for (; i + 8u <= n; i += 8u) {
        __m128 gl = _mm256_cvtpd_ps(_mm256_loadu_pd(grad + i));
        __m128 gh = _mm256_cvtpd_ps(_mm256_loadu_pd(grad + i + 4u));
        __m256 vg = _mm256_mul_ps(_mm256_insertf128_ps(_mm256_castps128_ps256(gl), gh, 1), vclip);
        __m256 vm = _mm256_fmadd_ps(vb1, _mm256_loadu_ps(opt_m + i), _mm256_mul_ps(vom1, vg));
        __m256 vv = _mm256_fmadd_ps(vb2, _mm256_loadu_ps(opt_v + i), _mm256_mul_ps(vom2, _mm256_mul_ps(vg, vg)));
        _mm256_storeu_ps(opt_m + i, vm);
        _mm256_storeu_ps(opt_v + i, vv);
        __m256 vp = _mm256_loadu_ps(params + i);
        if (do_wd) vp = _mm256_mul_ps(vp, vwd);
        __m256 denom = _mm256_add_ps(_mm256_sqrt_ps(_mm256_mul_ps(vv, vbc2)), veps);
        vp = _mm256_fnmadd_ps(vlr, _mm256_div_ps(vm, denom), vp);
        _mm256_storeu_ps(params + i, vp);
    }
#endif
    const double om1 = 1.0 - beta1;
    const double om2 = 1.0 - beta2;
    for (; i < n; i++) {
        double p  = (double)params[i];
        if (do_wd) p *= wd_mul;
        double g  = grad[i] * clip_scale;
        double mv = beta1 * (double)opt_m[i] + om1 * g;
        double vv = beta2 * (double)opt_v[i] + om2 * g * g;
        opt_m[i]  = (float)mv;
        opt_v[i]  = (float)vv;
        p -= step_lr * mv / (sqrt(vv * inv_bc2) + eps);
        params[i] = (float)p;
    }
}

/* Per-coordinate conformal optimizer terms from WuBuMath test_wubu_lrsched.c
 * and test_wubu_hclip.c.  Each parameter coordinate is a point of the 1-D
 * Poincare ball B_c (lambda = 2/(1-c x^2)):
 *   - LR damping multiplies the scheduled step by (lambda(0)/lambda(x))^exp
 *     = (1 - c x^2)^exp, so the origin keeps the scheduled LR and boundary
 *     points take smaller steps;
 *   - boundary-invariant clipping converts the Euclidean gradient to the
 *     Riemannian tangent g/lambda^2 (norm |g|/lambda) and rescales it when it
 *     exceeds max_tangent_norm, giving the same Riemannian bound at every
 *     radius.  Both are disabled by exp <= 0 / max_tangent_norm <= 0, which
 *     reproduces wubu_adamw_range_simd bit for bit. */
typedef struct {
    double curv_c;
    double lr_exp;
    double max_tangent_norm;
    double lr_floor;
} WuBuConformalOpt;

static void wubu_adamw_range_conformal(float *params, float *opt_m, float *opt_v,
                                       const double *grad, size_t n,
                                       double clip_scale, double beta1, double beta2,
                                       double inv_bc2, double step_lr, double eps,
                                       double wd_mul, bool do_wd,
                                       const WuBuConformalOpt *co)
{
    const double c = co ? co->curv_c : 0.0;
    const double lr_exp = co ? co->lr_exp : 0.0;
    const double max_tn = co ? co->max_tangent_norm : 0.0;
    const double lr_floor = co ? co->lr_floor : 0.0;
    const double om1 = 1.0 - beta1;
    const double om2 = 1.0 - beta2;
    for (size_t i = 0; i < n; i++) {
        double p = (double)params[i];
        double g = grad[i] * clip_scale;
        if (c > 0.0 && max_tn > 0.0) {
            g = wubu_riem_clip_tangent_coord_min(c, p, g, max_tn, lr_floor);
        }
        double mv = beta1 * (double)opt_m[i] + om1 * g;
        double vv = beta2 * (double)opt_v[i] + om2 * g * g;
        opt_m[i] = (float)mv;
        opt_v[i] = (float)vv;
        double lr_i = step_lr;
        if (lr_exp != 0.0 && c > 0.0) {
            lr_i *= wubu_riem_conformal_lr_scale_min(c, p, lr_exp, lr_floor);
        }
        if (do_wd) p *= wd_mul;
        p -= lr_i * mv / (sqrt(vv * inv_bc2) + eps);
        params[i] = (float)p;
    }
}

static void wubu_adamw_range_dispatch(float *params, float *opt_m, float *opt_v,
                                      const double *grad, size_t n,
                                      double clip_scale, double beta1, double beta2,
                                      double inv_bc2, double step_lr, double eps,
                                      double wd_mul, bool do_wd,
                                      const WuBuConformalOpt *co)
{
    if (co && (co->lr_exp != 0.0 || co->max_tangent_norm > 0.0)) {
        wubu_adamw_range_conformal(params, opt_m, opt_v, grad, n, clip_scale,
                                   beta1, beta2, inv_bc2, step_lr, eps,
                                   wd_mul, do_wd, co);
        return;
    }
    wubu_adamw_range_simd(params, opt_m, opt_v, grad, n, clip_scale, beta1,
                          beta2, inv_bc2, step_lr, eps, wd_mul, do_wd);
}

static inline double wubu_head_norm2_f32(const float *x, size_t d)
{
    return wubu_f32_norm2_d(x, d);
}

static inline void wubu_head_scale_f32(float *out, const float *in, double f, size_t d)
{
    wubu_f32_lin_d(out, in, in, f, 0.0, d);
}

static inline double wubu_head_dot_f32(const float *a, const float *b, size_t d)
{
    return wubu_f32_dot_d(a, b, d);
}

static inline void wubu_head_axpy_f32(float *out, const float *dy, const float *x,
                                      double g, double c, size_t d)
{
    wubu_f32_lin_d(out, dy, x, g, c, d);
}

static inline void fast_exp_map_zero_sc(double sc, const double *v, double *out, size_t d)
{
    double n2 = wubu_vec_norm2_d(v, d);
    if (n2 < 1e-24) {
        memcpy(out, v, d * sizeof(double));
        return;
    }
    double sn = sc * sqrt(n2);
    double factor = tanh(sn) / sn;
    wubu_vec_lin_d(out, v, v, factor, 0.0, d);
}

static inline void fast_mobius_add(double c, const double *u, const double *v, double *out, size_t d)
{
    double uu = 0.0, vv = 0.0, uv = 0.0;
    wubu_vec_dot3_d(u, v, &uu, &vv, &uv, d);
    double A = 1.0 + 2.0 * c * uv + c * vv;
    double B = 1.0 - c * uu;
    double D = 1.0 + 2.0 * c * uv + c * c * uu * vv;
    if (fabs(D) < 1e-15) D = 1e-15;
    double invD = 1.0 / D;
    double Ad = A * invD;
    double Bd = B * invD;
    wubu_vec_lin_d(out, u, v, Ad, Bd, d);
}

static inline void fast_exp_map_zero_bwd_sc(double sc, const double *v, const double *dy,
                                            double *dv_out, double *dc_out, size_t d)
{
    double n2 = wubu_vec_norm2_d(v, d);
    double dot = wubu_vec_dot_d(dy, v, d);
    double r = sqrt(n2);
    if (r < 1e-8) {
        memcpy(dv_out, dy, d * sizeof(double));
        if (dc_out) *dc_out = 0.0;
        return;
    }
    double u     = sc * r;
    double th    = tanh(u);
    double inv_u = 1.0 / u;
    double g     = th * inv_u;
    double sech2 = 1.0 - th * th;
    double gp    = (u * sech2 - th) * (inv_u * inv_u);
    double coef  = (gp * sc / r) * dot;
    for (size_t i = 0; i < d; i++) dv_out[i] = g * dy[i] + coef * v[i];
    if (dc_out) *dc_out = gp * (r / (2.0 * sc)) * dot;
}

static inline void fast_mobius_add_bwd(double c, const double *u, const double *v, const double *dy,
                                       double *du_out, double *dv_out, double *dc_out, size_t d)
{
    double uu = 0.0, vv = 0.0, uv = 0.0;
    wubu_vec_dot3_d(u, v, &uu, &vv, &uv, d);
    double c2 = c * c;
    double A = 1.0 + 2.0 * c * uv + c * vv;
    double B = 1.0 - c * uu;
    double D = 1.0 + 2.0 * c * uv + c2 * uu * vv;
    if (fabs(D) < 1e-15) D = 1e-15;
    double invD = 1.0 / D;

    double gu = wubu_vec_dot_d(dy, u, d) * invD;
    double gv = wubu_vec_dot_d(dy, v, d) * invD;
    double gy = (A * gu + B * gv) * invD;
    double dA = gu, dB = gv, dD = -gy;
    double duu = -c * dB + c2 * vv * dD;
    double dvv =  c * dA + c2 * uu * dD;
    double duv = 2.0 * c * dA + 2.0 * c * dD;
    double two_duu = 2.0 * duu;
    double two_dvv = 2.0 * dvv;
    for (size_t i = 0; i < d; i++) {
        double gi = dy[i] * invD;
        du_out[i] = A * gi + two_duu * u[i] + duv * v[i];
        dv_out[i] = B * gi + two_dvv * v[i] + duv * u[i];
    }
    if (dc_out) {
        *dc_out = (2.0 * uv + vv) * dA - uu * dB + (2.0 * uv + 2.0 * c * uu * vv) * dD;
    }
}

static inline double effective_c_min_base(const WuBuConfig *cfg)
{
    return (cfg && cfg->c_min_base > 0.0f) ? (double)cfg->c_min_base : 0.05;
}

static inline double effective_c_min_ratio(const WuBuConfig *cfg)
{
    return (cfg && cfg->c_min_ratio > 0.0f) ? (double)cfg->c_min_ratio : WUBU_PHI;
}

/* Per-head Gated DeltaNet-2 state rank R (default D/H, capped at 32). */
static inline size_t effective_delta_rank(const WuBuConfig *cfg)
{
    uint32_t r = cfg ? cfg->delta_rank : 0u;
    if (r == 0u) r = (cfg && cfg->n_heads > 0u) ? (cfg->d_model / cfg->n_heads) : 0u;
    if (r > WUBU_DELTA_MAX_R) r = WUBU_DELTA_MAX_R;
    return (size_t)r;
}

static inline double layer_curvature_floor(const WuBuConfig *cfg, uint32_t layer)
{
    return effective_c_min_base(cfg) * pow(effective_c_min_ratio(cfg), (double)layer);
}

/* Keep learned curvature strictly inside the Poincare ball even under adversarial
 * optimizer scales. The upper bound is config-derived from the curvature floor. */
static inline double wubu_bounded_curvature(const WuBuConfig *cfg, double c, uint32_t layer)
{
    const double floor_c = layer_curvature_floor(cfg, layer);
    const double eps = (floor_c * 1e-6 > DBL_EPSILON * 64.0) ? floor_c * 1e-6 : DBL_EPSILON * 64.0;
    const double upper = 1.0 / (1.0 + eps);
    if (!isfinite(c) || c < eps) c = eps;
    if (c > upper) c = upper;
    return c;
}

static double wubu_curvature_from_alpha(const WuBuConfig *cfg, double alpha, uint32_t layer)
{
    const double c = softplus_d(alpha) + layer_curvature_floor(cfg, layer);
    return wubu_bounded_curvature(cfg, c, layer);
}

/* Golden-ratio nested-shell curvature initialization (WuBuMath nested_ball):
 * c_l = 2 * c_min_base * shell_scale^l, clamped inside the Poincare ball and
 * never below the existing per-layer curvature floor. shell_scale <= 0 or 1
 * leaves the caller on the legacy 2*floor ladder. */
double wubu_shell_curvature_init(const WuBuConfig *cfg, uint32_t layer)
{
    const double base = 2.0 * effective_c_min_base(cfg);
    const double s = (cfg && cfg->shell_scale > 0.0f) ? (double)cfg->shell_scale : 1.0;
    double c = base * pow(s, (double)layer);
    const double floor_c = layer_curvature_floor(cfg, layer);
    if (c < floor_c) c = floor_c;
    return wubu_bounded_curvature(cfg, c, layer);
}

/* Exact shell curvature objective over a scalar per-shell curvature vector.
 * Gradients are returned w.r.t. the scalar curvatures c_l (not alpha_l); the
 * caller multiplies by d c_l / d alpha_l = sigmoid(alpha_l). The objective is
 *   (1) log-capital ratio spread: (log c_{l+1} - log c_l - log shell_scale)^2
 *   (2) schedule target:           (log c_l - log target_l(step))^2
 *   (3) one-sided floor hinge:     relu(floor_l - c_l)^2 / floor_l^2
 * where target_l(step) = 2*c_min_base*shell_scale^l * exp(-decay*max(0,step-warmup))
 * is clamped to [floor_l, ball upper bound]. */
double wubu_shell_curvature_objective(const WuBuConfig *cfg, const double *curv,
                                      double *grad_curv, uint32_t n_layers,
                                      uint64_t step)
{
    const double lambda = (cfg && cfg->shell_spread_lambda > 0.0f)
                        ? (double)cfg->shell_spread_lambda : 0.0;
    if (!cfg || !curv || n_layers == 0u || lambda <= 0.0) {
        if (grad_curv && n_layers > 0u)
            for (uint32_t i = 0; i < n_layers; i++) grad_curv[i] = 0.0;
        return 0.0;
    }
    const double s = (cfg->shell_scale > 0.0f) ? (double)cfg->shell_scale : 1.0;
    const double logs = (s > 0.0) ? log(s) : 0.0;
    const double base = 2.0 * effective_c_min_base(cfg);
    const uint64_t warm = (uint64_t)cfg->shell_schedule_warmup;
    const double decay = (cfg->shell_schedule_decay > 0.0f)
                       ? (double)cfg->shell_schedule_decay : 0.0;
    const double t_eff = (step > warm) ? (double)(step - warm) : 0.0;
    const double sched = (decay > 0.0) ? exp(-decay * t_eff) : 1.0;

    double objective = 0.0;
    if (grad_curv)
        for (uint32_t i = 0; i < n_layers; i++) grad_curv[i] = 0.0;
    for (uint32_t l = 0u; l < n_layers; l++) {
        const double c = (curv[l] > 1e-30) ? curv[l] : 1e-30;
        const double fl = layer_curvature_floor(cfg, l);
        const double eps = (fl * 1e-6 > DBL_EPSILON * 64.0)
                         ? fl * 1e-6 : DBL_EPSILON * 64.0;
        const double upper = 1.0 / (1.0 + eps);
        double target = base * pow(s, (double)l) * sched;
        if (target < fl) target = fl;
        if (target > upper) target = upper;
        if (target < 1e-30) target = 1e-30;
        const double dl = log(c) - log(target);
        objective += dl * dl;
        if (grad_curv) grad_curv[l] += (2.0 * dl) / c;
        if (l + 1u < n_layers) {
            const double c2 = (curv[l + 1u] > 1e-30) ? curv[l + 1u] : 1e-30;
            const double dr = log(c2) - log(c) - logs;
            objective += dr * dr;
            if (grad_curv) {
                grad_curv[l]      += (-2.0 * dr) / c;
                grad_curv[l + 1u] += ( 2.0 * dr) / c2;
            }
        }
        if (c < fl) {
            const double df = (fl - c) / fl;
            objective += df * df;
            if (grad_curv) grad_curv[l] += (-2.0 * df) / fl;
        }
    }
    if (grad_curv)
        for (uint32_t i = 0; i < n_layers; i++) grad_curv[i] *= lambda;
    return lambda * objective;
}

static inline double wubu_ball_norm_limit(const WuBuConfig *cfg)
{
    const double floor_c = effective_c_min_base(cfg);
    const double margin = (floor_c > DBL_EPSILON * 16.0) ? floor_c : DBL_EPSILON * 16.0;
    return 1.0 - margin;
}

/* ---- EuclidParam: unconstrained z -> Poincare ball read-time map ---- */
static uint64_t g_wubu_io_clip_events = 0u;

uint64_t wubu_model_io_clip_event_count(void) { return g_wubu_io_clip_events; }
void wubu_model_io_clip_event_reset(void) { g_wubu_io_clip_events = 0u; }

/* Live shell-router runtime accounting (see wubu_shell_router_apply). */
static uint64_t g_wubu_shell_router_hits = 0u;
static uint64_t g_wubu_shell_router_skips = 0u;

uint64_t wubu_model_shell_router_hits(void) { return g_wubu_shell_router_hits; }
uint64_t wubu_model_shell_router_skips(void) { return g_wubu_shell_router_skips; }
void wubu_model_shell_router_reset_counters(void)
{
    g_wubu_shell_router_hits = 0u;
    g_wubu_shell_router_skips = 0u;
}

static uint64_t wubu_io_rows_over_rms(const float *w, size_t rows, size_t cols,
                                      double max_rms)
{
    if (!w || rows == 0u || cols == 0u || !(max_rms > 0.0)) return 0u;
    uint64_t n = 0u;
    for (size_t r = 0; r < rows; r++) {
        const float *row = w + r * cols;
        double ms = 0.0;
        for (size_t c = 0; c < cols; c++) {
            double v = (double)row[c];
            ms += v * v;
        }
        if (sqrt(ms / (double)cols) > max_rms) n++;
    }
    return n;
}

static inline WuBuEuclidParam wubu_ep_cfg(const WuBuConfig *cfg)
{
    WuBuEuclidParam ep;
    double radius = (double)cfg->euclidparam_radius;
    if (!(radius > 0.0) || !isfinite(radius)) radius = 1.0;
    ep.curvature = 1.0 / (radius * radius);
    return ep;
}

static inline bool wubu_ep_embed_on(const WuBuConfig *cfg)
{
    return cfg->euclidparam_embed != 0u && cfg->emb_unit_norm == 0u;
}

static inline bool wubu_ep_readout_on(const WuBuConfig *cfg)
{
    return cfg->euclidparam_readout != 0u;
}

/* Embedding row read (mapped into `out` when the design is active). */
static inline const float *wubu_emb_row_view(const WuBuModel *m, size_t tok,
                                             float *out, size_t d)
{
    const float *z = m->params + m->off_emb + tok * d;
    if (!wubu_ep_embed_on(&m->cfg)) return z;
    WuBuEuclidParam ep = wubu_ep_cfg(&m->cfg);
    wubu_ep_row_fwd(&ep, z, out, d);
    return out;
}

/* Accumulate the read-time gradient dp (double or float) back to z = params. */
static inline void wubu_emb_grad_accum(const WuBuModel *m, size_t tok,
                                       const float *dpf, const double *dpd,
                                       double *grad_accum, size_t d)
{
    double *gz = grad_accum + m->off_emb + tok * d;
    if (!wubu_ep_embed_on(&m->cfg)) {
        for (size_t j = 0; j < d; j++) gz[j] += dpd ? dpd[j] : (double)dpf[j];
        return;
    }
    WuBuEuclidParam ep = wubu_ep_cfg(&m->cfg);
    const float *z = m->params + m->off_emb + tok * d;
    double dptmp[d], dz[d];
    for (size_t j = 0; j < d; j++) dptmp[j] = dpd ? dpd[j] : (double)dpf[j];
    wubu_ep_row_vjp_f64(&ep, z, dptmp, dz, d);
    for (size_t j = 0; j < d; j++) gz[j] += dz[j];
}

/* Mapped copy of the shared embedding table (V * D floats), caller frees. */
static float *wubu_ep_emb_table(const WuBuModel *m)
{
    const size_t V = (size_t)m->cfg.vocab_size, D = (size_t)m->cfg.d_model;
    float *tab = (float *)malloc(V * D * sizeof(float));
    if (!tab) return NULL;
    WuBuEuclidParam ep = wubu_ep_cfg(&m->cfg);
    const float *emb = m->params + m->off_emb;
    for (size_t v = 0; v < V; v++)
        wubu_ep_row_fwd(&ep, emb + v * D, tab + v * D, D);
    return tab;
}

/* Single-vector LM-head forward over mapped rows. */
static int wubu_ep_lm_head_vec(const WuBuModel *m, const float *x, float *logits)
{
    const size_t V = (size_t)m->cfg.vocab_size, D = (size_t)m->cfg.d_model;
    const float *lm_w = m->params + m->off_lm_w;
    WuBuEuclidParam ep = wubu_ep_cfg(&m->cfg);
    float *row = (float *)malloc(D * sizeof(float));
    if (!row) return -1;
    for (size_t v = 0; v < V; v++) {
        wubu_ep_row_fwd(&ep, lm_w + v * D, row, D);
        double acc = 0.0;
        for (size_t j = 0; j < D; j++) acc += (double)x[j] * (double)row[j];
        logits[v] = (float)acc;
    }
    free(row);
    return 0;
}

/* LM-head forward over mapped rows: logits[t][v] = <xf_t, map(lm_w_v)>. */static int wubu_ep_lm_head_fwd(const WuBuModel *m, const float *xf, size_t T,
                               float *logits)
{
    const size_t V = (size_t)m->cfg.vocab_size, D = (size_t)m->cfg.d_model;
    const float *lm_w = m->params + m->off_lm_w;
    WuBuEuclidParam ep = wubu_ep_cfg(&m->cfg);
    float *row = (float *)malloc(D * sizeof(float));
    if (!row) return -1;
    for (size_t v = 0; v < V; v++) {
        wubu_ep_row_fwd(&ep, lm_w + v * D, row, D);
        for (size_t t = 0; t < T; t++) {
            const float *xt = xf + t * D;
            double acc = 0.0;
            for (size_t j = 0; j < D; j++) acc += (double)xt[j] * (double)row[j];
            logits[t * V + v] = (float)acc;
        }
    }
    free(row);
    return 0;
}

/* LM-head backward through the map: d_lm_w (in z) and d_xf. */
static void wubu_ep_lm_head_bwd(const WuBuModel *m, const float *xf, size_t T,
                                const float *logits, double *grad_accum, float *dxf)
{
    const size_t V = (size_t)m->cfg.vocab_size, D = (size_t)m->cfg.d_model;
    const float *lm_w = m->params + m->off_lm_w;
    WuBuEuclidParam ep = wubu_ep_cfg(&m->cfg);
    float *row = (float *)malloc(D * sizeof(float));
    double *drow = (double *)malloc(D * sizeof(double));
    double *dz = (double *)malloc(D * sizeof(double));
    if (!row || !drow || !dz) { free(row); free(drow); free(dz); return; }
    memset(dxf, 0, T * D * sizeof(float));
    for (size_t v = 0; v < V; v++) {
        wubu_ep_row_fwd(&ep, lm_w + v * D, row, D);
        for (size_t j = 0; j < D; j++) drow[j] = 0.0;
        for (size_t t = 0; t < T; t++) {
            double dl = (double)logits[t * V + v];
            if (dl == 0.0) continue;
            const float *xt = xf + t * D;
            float *dxt = dxf + t * D;
            for (size_t j = 0; j < D; j++) {
                drow[j] += dl * (double)xt[j];
                dxt[j] += (float)(dl * (double)row[j]);
            }
        }
        wubu_ep_row_vjp_f64(&ep, lm_w + v * D, drow, dz, D);
        double *gw = grad_accum + m->off_lm_w + v * D;
        for (size_t j = 0; j < D; j++) gw[j] += dz[j];
    }
    free(row); free(drow); free(dz);
}

/* ---- GAP-D030: Poincare entailment cone auxiliary loss -------------------
 * Reimplementation of the WuBuMath wubu_entail2 aperture contract:
 *   aperture(p) in (0, pi/2], inward child is entailed, far off-axis child
 *   is not.  Pair representations are projected smoothly into the active
 *   Poincare ball, then a squared hinge on (angular margin - aperture) is
 *   minimized.  All gradients are analytic. */
static inline double wubu_ec_clampd(double v, double lo, double hi)
{
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

double wubu_entail_cone_aperture_f64(double c, const float *parent, size_t dim)
{
    if (!(c > 0.0) || !parent || dim == 0u) return 0.0;
    double n2 = 0.0;
    for (size_t i = 0u; i < dim; i++) {
        double v = (double)parent[i];
        n2 += v * v;
    }
    double np = sqrt(n2);
    if (np < 1e-8) return 1.57079632679489661923;
    double num = 2.0 * np;
    double den = sqrt(1.0 / c + n2) + np;
    if (den < 1e-12) den = 1e-12;
    double s = wubu_ec_clampd(num / den, 0.0, 1.0);
    return 0.5 * asin(s);
}



int wubu_entail_cone_entailed_f64(double c, double aperture_override,
                                  const float *parent, const float *child,
                                  size_t dim)
{
    if (!(c > 0.0) || !parent || !child || dim == 0u) return 0;
    double pp = 0.0, qq = 0.0, pq = 0.0;
    for (size_t i = 0u; i < dim; i++) {
        double p = (double)parent[i], q = (double)child[i];
        pp += p * p;
        qq += q * q;
        pq += p * q;
    }
    double rp = sqrt(pp + 1e-12);
    if (rp < 1e-8) return 1;
    double vv = qq - 2.0 * pq + pp;
    double nv = sqrt(vv + 1e-12);
    double cos_t = (pp - pq) / (nv * rp + 1e-12);
    cos_t = wubu_ec_clampd(cos_t, -1.0 + 1e-7, 1.0 - 1e-7);
    double theta = acos(cos_t);
    double half = 0.0;
    if (aperture_override > 0.0 && aperture_override <= 1.57079632679489661923) {
        half = aperture_override;
    } else {
        if (rp < 1e-8) {
            half = 1.57079632679489661923;
        } else {
            double num = 2.0 * rp;
            double den = sqrt(1.0 / c + pp) + rp;
            if (den < 1e-12) den = 1e-12;
            double s = wubu_ec_clampd(num / den, 0.0, 1.0);
            half = 0.5 * asin(s);
        }
    }
    return (theta <= half) ? 1 : 0;
}

static double wubu_ec_pair_loss_grad_d(double c, double aperture_override,
                                       size_t dim, const double *p,
                                       const double *q, double *gp, double *gq)
{
    if (!(c > 0.0) || !p || !q || dim == 0u) return 0.0;
    if (gp) for (size_t i = 0u; i < dim; i++) gp[i] = 0.0;
    if (gq) for (size_t i = 0u; i < dim; i++) gq[i] = 0.0;

    double pp = 0.0, qq = 0.0, pq = 0.0;
    for (size_t i = 0u; i < dim; i++) {
        pp += p[i] * p[i];
        qq += q[i] * q[i];
        pq += p[i] * q[i];
    }
    double rp = sqrt(pp + 1e-12);
    double vv = qq - 2.0 * pq + pp;
    double nv = sqrt(vv + 1e-12);
    double A = pp - pq;
    double B = nv * rp;
    double B2 = B * B + 1e-12;
    double cos_t = wubu_ec_clampd(A / (B + 1e-12), -1.0 + 1e-7, 1.0 - 1e-7);
    double theta = acos(cos_t);

    int auto_ap = !(aperture_override > 0.0 && aperture_override <= 1.57079632679489661923);
    double alpha = 0.0, s_ap = 0.0, M = 0.0;
    if (auto_ap) {
        M = sqrt(1.0 / c + pp) + rp;
        s_ap = wubu_ec_clampd(2.0 * rp / (M + 1e-12), 1e-7, 1.0 - 1e-7);
        alpha = 0.5 * asin(s_ap);
    } else {
        alpha = aperture_override;
    }
    double margin = theta - alpha;
    if (margin <= 0.0) return 0.0;

    double sin_t = sqrt(wubu_ec_clampd(1.0 - cos_t * cos_t, 1e-12, 1.0));
    double dL_dcos = -2.0 * margin / sin_t;
    double dL_dalpha_drp = 0.0;
    if (auto_ap && rp > 1e-12) {
        double root = sqrt(1.0 / c + pp);
        double dM_drp = rp / (root + 1e-12) + 1.0;
        double ds_drp = (2.0 * M - 2.0 * rp * dM_drp) / (M * M + 1e-12);
        double da_ds = 0.5 / sqrt(wubu_ec_clampd(1.0 - s_ap * s_ap, 1e-12, 1.0));
        dL_dalpha_drp = -2.0 * margin * da_ds * ds_drp;
    }

    for (size_t i = 0u; i < dim; i++) {
        double pi_ = p[i], qi_ = q[i];
        double vi = qi_ - pi_;
        double dA_dp = 2.0 * pi_ - qi_;
        double dA_dq = -pi_;
        double dB_dp = (-vi / nv) * rp + nv * (pi_ / rp);
        double dB_dq = (vi / nv) * rp;
        double dcos_dp = (dA_dp * B - A * dB_dp) / B2;
        double dcos_dq = (dA_dq * B - A * dB_dq) / B2;
        if (gp) {
            double g = dL_dcos * dcos_dp;
            if (auto_ap) g += dL_dalpha_drp * (pi_ / rp);
            gp[i] = g;
        }
        if (gq) gq[i] = dL_dcos * dcos_dq;
    }
    return margin * margin;
}

double wubu_entail_cone_pair_loss_grad(double c, double aperture_override,
                                       size_t dim, const float *parent,
                                       const float *child, float *grad_parent,
                                       float *grad_child)
{
    if (!parent || !child || dim == 0u) return 0.0;
    double *p = (double *)malloc(dim * sizeof(double));
    double *q = (double *)malloc(dim * sizeof(double));
    double *gp = grad_parent ? (double *)malloc(dim * sizeof(double)) : NULL;
    double *gq = grad_child ? (double *)malloc(dim * sizeof(double)) : NULL;
    if (!p || !q || (grad_parent && !gp) || (grad_child && !gq)) {
        free(p); free(q); free(gp); free(gq);
        return 0.0;
    }
    for (size_t i = 0u; i < dim; i++) {
        p[i] = (double)parent[i];
        q[i] = (double)child[i];
    }
    double loss = wubu_ec_pair_loss_grad_d(c, aperture_override, dim, p, q, gp, gq);
    if (grad_parent && gp)
        for (size_t i = 0u; i < dim; i++) grad_parent[i] = (float)gp[i];
    if (grad_child && gq)
        for (size_t i = 0u; i < dim; i++) grad_child[i] = (float)gq[i];
    free(p); free(q); free(gp); free(gq);
    return loss;
}

/* Smooth map of a mean hidden vector into the open Poincare ball, with
 * analytic backprop.  rmax is strictly inside the active ball radius. */
static void wubu_ec_project_hidden_d(const double *h, size_t dim, double rmax,
                                     double *p, double *hn_out, double *s_out)
{
    double hn2 = 0.0;
    for (size_t i = 0u; i < dim; i++) hn2 += h[i] * h[i];
    double hn = sqrt(hn2 + 1e-8);
    double r = rmax * hn / (1.0 + hn);
    double s = r / hn;
    for (size_t i = 0u; i < dim; i++) p[i] = s * h[i];
    if (hn_out) *hn_out = hn;
    if (s_out) *s_out = s;
}

static void wubu_ec_project_backward_d(const double *h, const double *dp,
                                       size_t dim, double rmax, double hn,
                                       double s, double *dh)
{
    double dpdot = 0.0;
    for (size_t i = 0u; i < dim; i++) dpdot += dp[i] * h[i];
    double dr = rmax / ((1.0 + hn) * (1.0 + hn));
    double ds_dhn = (dr - s) / hn;
    for (size_t i = 0u; i < dim; i++)
        dh[i] = s * dp[i] + (ds_dhn / hn) * dpdot * h[i];
}

/* Compute the auxiliary cone loss and add its gradient to dxf (T x D).
 * Spans come from the byte stream hierarchy; hidden states are mean pooled
 * per span, projected smoothly into the active ball, and penalized when the
 * child lies outside the parent's cone.  Returns the weighted mean loss. */
double wubu_entail_cone_seq_loss_grad(const WuBuConfig *cfg,
                                      const uint8_t *tokens, size_t T,
                                      size_t D, const float *xf,
                                      float *dxf, double curvature)
{
    if (!cfg || !tokens || !xf || !dxf || T < 2u || D == 0u) return 0.0;
    double weight = (double)cfg->entail_cone_weight;
    if (!(weight > 0.0) || !(curvature > 0.0)) return 0.0;
    double aperture = (double)cfg->entail_cone_aperture;
    if (!(aperture > 0.0) || aperture > 1.57079632679489661923) aperture = 0.0;
    uint32_t ps[WUBU_ENTAIL_MAX_PAIRS], pe[WUBU_ENTAIL_MAX_PAIRS];
    uint32_t cs[WUBU_ENTAIL_MAX_PAIRS], ce[WUBU_ENTAIL_MAX_PAIRS];
    size_t np = wubu_hierarchy_span_pairs(tokens, T, ps, pe, cs, ce,
                                          WUBU_ENTAIL_MAX_PAIRS);
    if (np == 0u) return 0.0;
    double limit = wubu_ball_norm_limit(cfg);
    double rmax = 0.9 * sqrt(limit / curvature);
    if (!(rmax > 1e-6)) return 0.0;

    double *work = (double *)malloc(7u * D * sizeof(double));
    if (!work) return 0.0;
    double *hm_p = work;
    double *hm_q = work + D;
    double *pb = work + 2u * D;
    double *qb = work + 3u * D;
    double *gp = work + 4u * D;
    double *gq = work + 5u * D;
    double *dh = work + 6u * D;

    double total = 0.0;
    for (size_t pi = 0u; pi < np; pi++) {
        size_t p_len = (size_t)(pe[pi] - ps[pi]);
        size_t c_len = (size_t)(ce[pi] - cs[pi]);
        if (p_len == 0u || c_len == 0u) continue;
        for (size_t j = 0u; j < D; j++) {
            double sp = 0.0, sq = 0.0;
            for (uint32_t t = ps[pi]; t < pe[pi]; t++) sp += (double)xf[(size_t)t * D + j];
            for (uint32_t t = cs[pi]; t < ce[pi]; t++) sq += (double)xf[(size_t)t * D + j];
            hm_p[j] = sp / (double)p_len;
            hm_q[j] = sq / (double)c_len;
        }
        double hn_p = 0.0, s_p = 0.0, hn_q = 0.0, s_q = 0.0;
        wubu_ec_project_hidden_d(hm_p, D, rmax, pb, &hn_p, &s_p);
        wubu_ec_project_hidden_d(hm_q, D, rmax, qb, &hn_q, &s_q);
        double pair_loss = wubu_ec_pair_loss_grad_d(curvature, aperture, D,
                                                    pb, qb, gp, gq);
        total += pair_loss;
        if (pair_loss <= 0.0) continue;
        /* The cone loss depends only on directions, so its gradient scales
         * like 1/||h|| and 1/||p - q||. Near-coincident or near-origin span
         * means therefore blow the pair gradient up to 1e4-1e6 (all-on raw
         * byte training spiked gn to 5e5 by step 180). Cap the pair gradient
         * norm so the aux loss cannot destabilise the live trainer. */
        if (cfg->entail_cone_grad_cap > 0.0f) {
            double g2 = 0.0;
            for (size_t j = 0u; j < D; j++) g2 += gp[j] * gp[j] + gq[j] * gq[j];
            double cap = (double)cfg->entail_cone_grad_cap;
            if (g2 > cap * cap) {
                double gscale = cap / sqrt(g2);
                for (size_t j = 0u; j < D; j++) {
                    gp[j] *= gscale;
                    gq[j] *= gscale;
                }
            }
        }
        double scale = weight / ((double)np * (double)p_len);
        wubu_ec_project_backward_d(hm_p, gp, D, rmax, hn_p, s_p, dh);
        for (size_t j = 0u; j < D; j++) {
            double g = scale * dh[j];
            for (uint32_t t = ps[pi]; t < pe[pi]; t++)
                dxf[(size_t)t * D + j] += (float)g;
        }
        scale = weight / ((double)np * (double)c_len);
        wubu_ec_project_backward_d(hm_q, gq, D, rmax, hn_q, s_q, dh);
        for (size_t j = 0u; j < D; j++) {
            double g = scale * dh[j];
            for (uint32_t t = cs[pi]; t < ce[pi]; t++)
                dxf[(size_t)t * D + j] += (float)g;
        }
    }
    free(work);
    return weight * total / (double)np;
}

static double wubu_maybe_compact_head_ball_f32(float *h, size_t d, const WuBuConfig *cfg,
                                               double curvature, double hn2)
{
    const double limit = wubu_ball_norm_limit(cfg);
    if (curvature > 0.0 && curvature * hn2 > limit) {
        const double scale = sqrt(limit / (curvature * hn2));
        for (size_t j = 0u; j < d; j++) h[j] = (float)((double)h[j] * scale);
        hn2 *= scale * scale;
    }
    return hn2;
}

static double wubu_compact_head_ball_f32(float *h, size_t d, const WuBuConfig *cfg, double curvature)
{
    double hn2 = 0.0;
    for (size_t j = 0u; j < d; j++) hn2 += (double)h[j] * (double)h[j];
    return wubu_maybe_compact_head_ball_f32(h, d, cfg, curvature, hn2);
}

static inline double curvature_from_alpha_layer(const WuBuConfig *cfg, double alpha, uint32_t layer)
{
    return softplus_d(alpha) + layer_curvature_floor(cfg, layer);
}

static inline double alpha_from_curvature_layer(const WuBuConfig *cfg, double c, uint32_t layer)
{
    double y = c - layer_curvature_floor(cfg, layer);
    if (y < 1e-6) y = 1e-6;
    if (y > 25.0) return y;
    return log(expm1(y));
}

/* -------- Wave 3A helpers: physical layer mapping, curvature delta, loop schedule -------- */
static inline size_t wubu_phys_layers(const WuBuConfig *cfg)
{
    return (cfg->share_every2 != 0u) ? (((size_t)cfg->n_layers + 1u) / 2u) : (size_t)cfg->n_layers;
}

static inline size_t wubu_phys_layer(const WuBuConfig *cfg, size_t logical)
{
    return (cfg->share_every2 != 0u) ? (logical / 2u) : logical;
}

/* Effective raw curvature logit for physical layer p (cumulative sum when curv_delta_res). */
static double wubu_alpha_eff_layer(const WuBuModel *m, size_t phys_l)
{
    const float *base = m->params + m->off_layers;
    const size_t stride = m->layer_stride;
    if (m->cfg.curv_delta_res == 0u) {
        return (double)base[phys_l * stride + m->lo_alpha_c];
    }
    double s = 0.0;
    for (size_t j = 0; j <= phys_l; j++) s += (double)base[j * stride + m->lo_alpha_c];
    return s;
}

static double wubu_alpha_eff_head(const WuBuModel *m, size_t phys_l, size_t h)
{
    const float *base = m->params + m->off_layers;
    const size_t stride = m->layer_stride;
    if (m->cfg.curv_delta_res == 0u) {
        return (double)base[phys_l * stride + m->lo_alpha_c_heads + h];
    }
    double s = 0.0;
    for (size_t j = 0; j <= phys_l; j++) s += (double)base[j * stride + m->lo_alpha_c_heads + h];
    return s;
}

/* Loop curvature schedule scale_k = clamp(c_min_ratio^(loop_curv_exp * k), 0.1, 10.0). */
static inline double wubu_loop_curv_scale(const WuBuConfig *cfg, int loop_k)
{
    if (loop_k <= 0 || cfg->loop_curv_exp == 0.0f) return 1.0;
    double s = pow(effective_c_min_ratio(cfg), (double)cfg->loop_curv_exp * (double)loop_k);
    if (s < 0.1) s = 0.1;
    if (s > 10.0) s = 10.0;
    return s;
}

/* Effective Poincare curvature for one scheduled slot (mirrors the live forward). */
static double wubu_layer_slot_curvature(const WuBuModel *m, size_t logical_layer,
                                        uint32_t loop_k, int is_core)
{
    const size_t p = wubu_phys_layer(&m->cfg, logical_layer);
    const double alpha = wubu_alpha_eff_layer(m, p);
    const double ls = is_core ? wubu_loop_curv_scale(&m->cfg, (int)loop_k) : 1.0;
    return wubu_bounded_curvature(&m->cfg,
        curvature_from_alpha_layer(&m->cfg, alpha, (uint32_t)logical_layer) * ls,
        (uint32_t)logical_layer);
}

/* Float-row wrappers for the inter-layer curvature transport (config flag
 * layer_transport).  Small rows stay on the stack; wider rows heap-allocate. */
static int wubu_transport_row_f32_fwd(double c_from, double c_to,
                                      const float *x, float *y,
                                      double max_bn2, size_t d)
{
    double stack_x[256] = {0}, stack_y[256] = {0};
    double *xd = stack_x, *yd = stack_y;
    if (d > 256u) {
        xd = (double *)malloc(2u * d * sizeof(double));
        if (!xd) return -2;
        yd = xd + d;
    }
    for (size_t i = 0u; i < d; i++) xd[i] = (double)x[i];
    int rc = wubu_curvature_transport_fwd(c_from, c_to, xd, yd, max_bn2, d);
    for (size_t i = 0u; i < d; i++) y[i] = (float)yd[i];
    if (xd != stack_x) free(xd);
    return rc;
}

static int wubu_transport_row_f32_bwd(double c_from, double c_to,
                                      const float *x, const float *dy, float *dx,
                                      double *dc_from, double *dc_to,
                                      double max_bn2, size_t d)
{
    double stack_x[256] = {0}, stack_dy[256] = {0}, stack_dx[256] = {0};
    double *xd = stack_x, *dyd = stack_dy, *dxd = stack_dx;
    if (d > 256u) {
        xd = (double *)malloc(3u * d * sizeof(double));
        if (!xd) return -2;
        dyd = xd + d;
        dxd = dyd + d;
    }
    for (size_t i = 0u; i < d; i++) { xd[i] = (double)x[i]; dyd[i] = (double)dy[i]; }
    int rc = wubu_curvature_transport_bwd(c_from, c_to, xd, dyd, dxd,
                                          dc_from, dc_to, max_bn2, d);
    for (size_t i = 0u; i < d; i++) dx[i] = (float)dxd[i];
    if (xd != stack_x) free(xd);
    return rc;
}

/* Decode a schedule slot into loop index / phase (mirrors build_loop_schedule). */
static void wubu_loop_slot_info(uint32_t L, uint32_t K, size_t S, size_t s,
                                uint32_t all_layers,
                                int *loop_k, int *is_core, int *is_loop_end,
                                int *is_prelude, int *is_coda)
{
    int rk = 0, rc = 0, re = 0, rp = 0, rd = 0;
    if (K > 1u) {
        if (!all_layers && L >= 3u) {
            if (s == 0u) {
                rp = 1;
            } else if (s + 1u == S) {
                rd = 1;
            } else {
                rk = (int)((s - 1u) / (size_t)(L - 2u));
                rc = 1;
                re = ((s % (size_t)(L - 2u)) == 0u) ? 1 : 0;
            }
        } else {
            rk = (int)(s / (size_t)L);
            rc = 1;
            re = (((s + 1u) % (size_t)L) == 0u) ? 1 : 0;
        }
    }
    if (loop_k) *loop_k = rk;
    if (is_core) *is_core = rc;
    if (is_loop_end) *is_loop_end = re;
    if (is_prelude) *is_prelude = rp;
    if (is_coda) *is_coda = rd;
}

/* ---------------- Looped Atomic Schedule (parameter-free) ---------------- */
static inline uint32_t effective_loops(const WuBuConfig *cfg)
{
    uint32_t k = cfg->n_loops;
    if (k == 0u) k = 1u;
    if (k > WUBU_MODEL_MAX_LOOPS) k = WUBU_MODEL_MAX_LOOPS;
    return k;
}

/* Decoupled RoPE key width for MLA (derived when not set explicitly). */
static inline uint32_t cfg_mla_rope_dim(const WuBuConfig *cfg)
{
    if (!cfg || cfg->mla_rank == 0u) return 0u;
    uint32_t dh = (cfg->n_heads > 0u) ? (cfg->d_model / cfg->n_heads) : cfg->d_model;
    if (dh == 0u) dh = 1u;
    uint32_t rr = cfg->mla_rope_dim;
    if (rr == 0u) {
        rr = (cfg->mla_rank / 2u) & ~1u;
        if (rr < 2u) rr = 2u;
    }
    if (rr > dh) rr = dh;
    if ((rr & 1u) != 0u) rr &= ~1u;
    return rr;
}

static inline WuBuMlaAttnCfg fill_mla_cfg(const WuBuConfig *cfg)
{
    WuBuMlaAttnCfg mc;
    memset(&mc, 0, sizeof(mc));
    mc.n_heads = cfg->n_heads;
    mc.d_head = (cfg->n_heads > 0u) ? (cfg->d_model / cfg->n_heads) : cfg->d_model;
    mc.d_model = cfg->d_model;
    mc.mla_rank = cfg->mla_rank;
    mc.rope_dim = cfg_mla_rope_dim(cfg);
    mc.window = cfg->attn_window;
    mc.causal = 1;
    mc.tangent_beta = (double)cfg->attn_tangent_beta;
    if (mc.tangent_beta < 0.0) mc.tangent_beta = 0.0;
    mc.rope_base = (cfg->rope_base > 1.0f) ? (double)cfg->rope_base : 10000.0;
    return mc;
}

static size_t mla_pack_elems(const WuBuModel *m)
{
    if (!m || m->cfg.mla_rank == 0u) return 0u;
    const size_t D = m->cfg.d_model;
    const size_t R = m->cfg.mla_rank;
    const size_t RR = cfg_mla_rope_dim(&m->cfg);
    return 3u * R * D + RR * D + 2u * D * D + m->cfg.n_heads;
}

static void mla_pack_f32_to_f64(const WuBuModel *m, const float *lp, double *buf,
                                double **w_dkv, double **w_uk, double **w_uv,
                                double **w_kr, double **w_q, double **w_o, double **lb)
{
    const size_t D = m->cfg.d_model;
    const size_t R = (size_t)m->cfg.mla_rank;
    const size_t RR = (size_t)cfg_mla_rope_dim(&m->cfg);
    const size_t H = (size_t)m->cfg.n_heads;
    double *p = buf;
    *w_dkv = p; p += R * D;
    *w_uk  = p; p += D * R;
    *w_uv  = p; p += D * R;
    *w_kr  = p; p += RR * D;
    *w_q   = p; p += D * D;
    *w_o   = p; p += D * D;
    *lb    = p;
    for (size_t i = 0; i < R * D; i++) (*w_dkv)[i] = (double)lp[m->lo_mla_w_dkv + i];
    for (size_t i = 0; i < D * R; i++) {
        (*w_uk)[i] = (double)lp[m->lo_mla_w_uk + i];
        (*w_uv)[i] = (double)lp[m->lo_mla_w_uv + i];
    }
    for (size_t i = 0; i < RR * D; i++) (*w_kr)[i] = (double)lp[m->lo_mla_w_kr + i];
    for (size_t i = 0; i < D * D; i++) {
        (*w_q)[i] = (double)lp[m->lo_w_q + i];
        (*w_o)[i] = (double)lp[m->lo_w_o + i];
    }
    for (size_t h = 0; h < H; h++) (*lb)[h] = (double)lp[m->lo_log_beta_attn + h];
}

static uint32_t sample_active_loops(const WuBuModel *m, bool stoch, uint64_t step_seed)
{
    uint32_t max_k = effective_loops(&m->cfg);
    if (!stoch || max_k <= 1u) return max_k;
    uint64_t s = wubu_isolated_stream_seed(step_seed, 0x4C4F4F505F524E47ULL);
    return 1u + (uint32_t)(rng_next(&s) % (uint64_t)max_k);
}

static size_t build_loop_schedule(uint32_t L, uint32_t K, uint32_t all_layers,
                                  uint32_t *phys_layer, uint8_t *do_inject,
                                  size_t *prelude_slot, size_t *mid_step)
{
    if (L < 1u) L = 1u;
    if (L > WUBU_MODEL_MAX_LAYERS) L = WUBU_MODEL_MAX_LAYERS;
    if (K < 1u) K = 1u;
    if (K > WUBU_MODEL_MAX_LOOPS) K = WUBU_MODEL_MAX_LOOPS;

    if (K <= 1u) {
        size_t S = L;
        for (uint32_t s = 0; s < L; s++) {
            phys_layer[s] = s;
            do_inject[s]  = 0u;
        }
        *prelude_slot = 0u;
        *mid_step     = (size_t)(L - 1u);
        return S;
    }

    if (!all_layers && L >= 3u) {
        /* Prelude layer 0, K passes over core layers 1..L-2, coda layer L-1. */
        size_t S = (size_t)K * (size_t)(L - 2u) + 2u;
        phys_layer[0] = 0u;
        do_inject[0]  = 0u;
        size_t pos = 1u;
        for (uint32_t k = 0; k < K; k++) {
            for (uint32_t l = 1u; l <= L - 2u; l++) {
                phys_layer[pos] = l;
                do_inject[pos]  = (k >= 1u && l == 1u) ? 1u : 0u;
                pos++;
            }
        }
        phys_layer[pos] = L - 1u;
        do_inject[pos]  = 0u;
        *prelude_slot   = 1u;
        *mid_step       = 1u + (size_t)(K / 2u) * (size_t)(L - 2u) - 1u;
        return S;
    }

    /* L <= 2: K passes over all layers 0..L-1. */
    size_t S = (size_t)K * (size_t)L;
    for (uint32_t k = 0; k < K; k++) {
        for (uint32_t l = 0; l < L; l++) {
            size_t pos = (size_t)k * (size_t)L + (size_t)l;
            phys_layer[pos] = l;
            do_inject[pos]  = (k >= 1u && l == 0u) ? 1u : 0u;
        }
    }
    *prelude_slot = 0u;
    *mid_step     = (size_t)(K / 2u) * (size_t)L - 1u;
    return S;
}

/* Parameter-free unit RMSNorm (no learnable scale) used for loop injection. */
static void rmsnorm_unit_fwd(const float *x, float *y, float *rrms_out,
                             size_t T, size_t D)
{
    const float eps = 1e-5f;
    for (size_t t = 0; t < T; t++) {
        const float *xt = x + t * D;
        float *yt = y + t * D;
        float ss = wubu_knorm2_f32(xt, D);
        float r = 1.0f / sqrtf(ss / (float)D + eps);
        if (rrms_out) rrms_out[t] = r;
        for (size_t j = 0; j < D; j++) yt[j] = xt[j] * r;
    }
}

static void rmsnorm_unit_bwd(const float *z, const float *rrms,
                             const float *dy, float *dz, size_t T, size_t D)
{
    for (size_t t = 0; t < T; t++) {
        const float *zt  = z  + t * D;
        const float *dyt = dy + t * D;
        float *dzt       = dz + t * D;
        double r = (double)rrms[t];
        double dot = 0.0;
        for (size_t j = 0; j < D; j++) dot += (double)dyt[j] * (double)zt[j];
        double scale = (r * r * dot) / (double)D;
        for (size_t j = 0; j < D; j++) {
            dzt[j] = (float)(r * ((double)dyt[j] - (double)zt[j] * scale));
        }
    }
}

WuBuConfig wubu_preset(WuBuScalePreset preset)
{
    WuBuConfig c;
    memset(&c, 0, sizeof(c));
    c.vocab_size = WUBU_MODEL_VOCAB;
    c.euclidean_mode = 0u;
    c.n_loops = 2u;
    c.loop_alpha = 0.25f;
    c.contrastive_gamma = 0.0f;
    c.lambda_conf = 0.005f;
    c.tangent_beta = 0.55f;
    c.c_min_base = 0.05f;
    c.c_min_ratio = (float)WUBU_PHI;
    c.curv_init_frac = 0.0f;
    c.mtp_steps = 1u;
    c.mtp_weight = 0.3f;
    c.patch_size = 1u;
    c.patch_entropy_thresh = 0.0f;
    c.patch_mode = 0u;
    c.patch_max_bytes = 0u;
    c.patch_ctx_scale = 0.0f;
    c.delta_mem = 0u;
    c.delta_rank = 0u;
    c.delta_beta_init = 0.15f;
    c.logit_softcap = 0.0f;
    c.rope_yarn_scale = 1.0f;
    c.rope_yarn_orig_ctx = 0u;
    c.delta_state_clip = 0.0f;
    c.doc_reset_byte = 0u;
    c.delta_slow_decay = 0.0f;
    c.delta_slow_mix = 0.0f;
    c.delta_surprise_gate = 0.0f;
    c.per_head_curv = 0u;
    c.hyp_rmsnorm = 1u;
    c.hyp_rope = 1u;
    c.radial_tower = WUBU_RADIAL_TOWER_FEATURE;
    c.radial_tower_levels = 4u;
    c.adaptive_tangent_beta = 0u;
    c.orth_inject = 0u;
    c.res_init_scale = 0u;
    c.attn_qk_norm = 0u;
    c.attn_score_softcap = 0.0f;
    c.head_gate = 0u;
    c.value_res = 0u;
    c.res_scale = 0u;
    c.tie_embeddings = 0u;
    c.ffn_act = 0u;
    c.mtp_tie_head = 0u;
    c.patch_local_rec = 0u;
    c.loop_curv_exp = 0.0f;
    c.conf_readout_exp = 0.0f;
    c.curv_delta_res = 0u;
    c.gyro_norm_clip = 0.0f;
    c.loop_exp_inject = 0u;
    c.loop_early_eps = 0.0f;
    c.share_every2 = 0u;
    c.lm_rank = 0u;
    c.loop_attn_res = 0u;
    c.loop_emb_inject = 0.0f;
    c.emb_unit_norm = 0u;
    c.bigram_emb = 0u;
    c.ngram_buckets = 0u;
    c.attn_diff = 0u;
    c.patch_causal_ent = 0u;
    c.patch_ent_ema = 0.0f;
    c.patch_max_len = 0u;
    c.patch_min_len = 0u;
    c.patch_utf8_align = 0u;
    c.patch_ws_bias = 0.0f;
    c.patch_attn_pool = 0u;
    c.mtp_seq = 0u;
    c.mtp_depth_decay = 0.0f;
    c.mobius_proj = 1u;
    c.einstein_readout = 1u;
    c.lorentz_readout = 1u;
    c.lorentz_curv = 1.0f;
    c.lorentz_mix_init = -6.0f;
    c.product_head_split = 1u;
    c.product_euc_curv = 1e-9f;
    c.riem_embed_adam = 1u;
    c.euclidparam_embed = 1u;
    c.euclidparam_readout = 1u;
    c.euclidparam_radius = 1.0f;
    c.geo_audit = 0u;
    c.geo_audit_every = 100u;
    c.geo_audit_tol = 1e-4f;
    c.block_probe = 0u;
    c.block_probe_steps = 1000u;
    c.block_probe_dist_min = 0.10f;
    c.block_probe_tol = 1e-5f;
    c.block_probe_seq_len = 8u;
    c.block_probe_seed = 0x9E3779B97F4A7C15ULL;
    c.shell_topk = 0u;
    c.curv_router = 2u;
    c.curv_router_bal = 0.01f;
    c.curv_router_curv_max = 0.5f;
    c.curv_router_curv_lo = 1e-3f;
    c.curv_router_curv_init = 0.05f;
    c.attn_kv_groups = 0u;
    c.ternary_proj = 0u;
    c.mup_base_width = 0u;
    c.patch_bigram_ent = 0u;
    c.patch_ent_quantile = 0.0f;
    c.patch_ent_learn_bias = 0u;
    c.patch_len_reg = 0.0f;
    c.patch_halo = 0u;
    c.delta_integral_mix = 0.0f;
    c.delta_decoupled_gates = 0u;
    c.delta_decay_write_scale = 0u;
    c.attn_mix_gate = 0u;
    c.attn_hyp_evict = 0u;
    c.max_ctx = 0u;
    c.max_gen = 0u;
    c.attn_head_dim = 0u;
    c.lm_output_scale = 1.0f;
    c.emb_weight_decay = 0.0f;
    c.emb_rms_scale = 0u;
    c.emb_dropout = 0.0f;
    c.curv_grad_cap = 0.0f;
    c.curv_prior_lambda = 0.0f;
    c.fast_silu = 0u;
    c.ffn_topk = 0u;
    c.curv_moe_experts = 2u;
    c.curv_moe_topk = 1u;
    c.curv_moe_euclid = 0u;
    c.curv_moe_temp = 1.0f;
    c.curv_moe_balance = 0.01f;
    c.curv_moe_curv_init = 0.0f;
    c.curv_moe_bias_rate = 0.0f;
    c.patch_const_guard = 0u;
    c.patch_hash_tiebreak = 0u;
    c.kaiming_conv_init = 0u;
    c.mla_rank = 0u;
    c.mla_rope_dim = 0u;
    c.ssm_mask = 0xFFFFFFFFu;
    c.ssm_curvature = 0.0f;
    c.nested_balls = 2u;
    c.muon_curv = 0.0f;
    c.mp2s = 1u;
    c.mp2s_crms = 0.45f;
    c.loxorel = 1u;
    c.loxorel_eps = 1e-3f;
    c.loxorel_gamma = 0.1f;
    c.loxorel_eta = 0.0f;
    c.loxorel_omega = 1.0f;
    c.loxorel_beta = 1.0f;
    c.huginn = 1u;
    c.huginn_gamma_m = 1.0f;
    c.huginn_gamma_a = 1.0f;
    c.huginn_lambda_anc = 0.25f;
    c.huginn_pre_max = 5u;
    c.huginn_bptt = 2u;
    c.huginn_bridge = 0u;
    c.huginn_bridge_angle = 0.0f;
    c.llb = 1u;
    c.llb_dt = 1.0f;
    c.llb_omega = 1.0f;
    c.llb_vtilde_max = 0.40f;
    c.llb_gamma_h = 1.0f;
    c.llb_lambda_anc = 0.25f;
    c.llb_lambda_par = 0.15f;
    c.llb_m_e2_raw = 0.0f;
    c.llb_e_cap = 4.0f;
    c.llb_q_max = 0.90f;
    c.llb_stem_r0 = 0.75f;
    c.layer_transport = 1u;
    c.tangent_flow = 1u;
    c.tangent_flow_rank = 8u;
    c.tangent_flow_gain = 1.0f;
    c.shell_scale = (float)WUBU_PHI;
    c.shell_spread_lambda = 1.0f;
    c.shell_schedule_warmup = 0u;
    c.shell_schedule_decay = 0.0f;
    c.nest_transition = 1u;
    c.attn_window = 0u;
    c.attn_c_init = 0.1f;
    c.attn_c_min = 1e-3f;
    c.attn_c_max = 4.0f;
    c.attn_temp = 1.0f;
    c.attn_tangent_beta = 0.25f;
    c.attn_nest_decay = 0.5f;
    /* ALL DESIGNS ON: attention entropy collapse guard is active by default.
     * -1 resolves to a 0.1*log(attn_window) floor in wubu_attn_entropy_floor_eff. */
    c.attn_entropy_floor = -1.0f;
    c.attn_entropy_weight = 0.01f;
    c.ball_hops = 2u;
    c.ball_hop_window = 1u;
    c.ball_hop_tau = 0.5f;
    c.ball_hop_geo = 1.0f;
    c.attn_agg = 1u;
    c.z_loss = 0.0f;
    c.opt_type = (uint32_t)WUBU_OPT_ADAMW;
    c.muon_lr = 0.02f;
    c.muon_beta = 0.95f;
    c.ns_steps = 5u;
    c.ns_a = 3.4445f;
    c.ns_b = -4.7750f;
    c.ns_c = 2.0315f;
    c.lr_schedule = (uint32_t)WUBU_LR_COSINE;
    c.warmup_frac = 0.05f;
    c.decay_frac = 0.10f;
    c.min_lr_ratio = 0.05f;
    c.rope_base = 10000.0f;
    c.ctx_scale = 1.0f;
    c.output_repeat_penalty = 1.0f;   /* G7: <= 1.0 disables */
    c.output_frequency_penalty = 0.0f;
    c.output_repeat_window = 0u;
    c.output_ngram_ban = 0u;
    c.output_drift_clip = 0.0f;
    c.output_drift_interval = 0u;
    c.geodesic_decode = 1u;
    c.shell_router = 1u;
    c.shell_router_bias = 1.0f;
    c.entail_cone_weight = 0.05f;
    c.entail_cone_aperture = 0.5f;
    c.entail_cone_grad_cap = 10.0f;
    c.geodesic_curv = 0.0f;
    c.geodesic_tau_init = 1.0f;
    c.geodesic_tau_min = 0.05f;
    c.geodesic_tau_max = 50.0f;
    c.geodesic_max_dist2 = 4096.0f;
    c.ball_infonce_weight = 0.05f;
    c.ball_infonce_temp = 0.2f;
    c.ball_infonce_stride = 8u;
    c.ball_flow_weight = 0.02f;
    c.ball_flow_steps = 4u;
    c.ball_flow_noise = 0.05f;
    c.ball_vae_weight = 0.01f;
    c.ball_vae_sigma = 0.05f;
    switch (preset) {
        case WUBU_SCALE_TINY:
            c.n_layers = 2; c.d_model = 64;  c.n_heads = 8;  c.d_ff = 128; c.ctx_len = 64;
            break;
        case WUBU_SCALE_CLUSTER:
            c.n_layers = 8; c.d_model = 256; c.n_heads = 32; c.d_ff = 512; c.ctx_len = 256;
            break;
        case WUBU_SCALE_THIN16:
            c.n_layers = 16; c.d_model = 96; c.n_heads = 6; c.d_ff = 256; c.ctx_len = 64;
            break;
        case WUBU_SCALE_BASE:
        default:
            c.n_layers = 4; c.d_model = 128; c.n_heads = 16; c.d_ff = 256; c.ctx_len = 128;
            break;
    }
    return c;
}

static int wubu_patch_enabled(const WuBuConfig *cfg)
{
    return cfg && (cfg->patch_size > 1u || cfg->patch_mode == 1u);
}

static size_t wubu_effective_patch_bytes(const WuBuConfig *cfg)
{
    size_t P = (cfg->patch_size > 1u) ? (size_t)cfg->patch_size : 1u;
    if (cfg->patch_mode == 1u) {
        size_t mb = (cfg->patch_max_bytes > 1u) ? (size_t)cfg->patch_max_bytes : P;
        if (mb < 2u) mb = 2u;
        if (mb > WUBU_MODEL_MAX_PATCH_SIZE) mb = WUBU_MODEL_MAX_PATCH_SIZE;
        if (mb > P) P = mb;
    }
    return P;
}

static size_t wubu_effective_byte_window(const WuBuConfig *cfg)
{
    size_t T = (size_t)cfg->ctx_len;
    if (cfg->patch_mode == 1u && cfg->patch_ctx_scale > 1.0f) {
        double scaled = (double)T * (double)cfg->patch_ctx_scale;
        if (scaled > 1.0 && scaled < 1.0e9) {
            T = (size_t)(scaled + 0.5);
        }
    }
    if (cfg->max_ctx > 0u && T > (size_t)cfg->max_ctx) {
        T = (size_t)cfg->max_ctx;
    }
    return T;
}

size_t wubu_eval_byte_window(const WuBuConfig *cfg)
{
    if (!cfg) return 0u;
    return wubu_effective_byte_window(cfg);
}

/* Curvature-router parameter block offset: stored inside the trailing masked
 * rows of the per-layer FFN gate matrix so the model parameter count is
 * identical to the dense baseline by construction. */
static size_t wubu_curv_router_layer_offset(const WuBuModel *m)
{
    if (!m || m->cfg.curv_router == 0u) return SIZE_MAX;
    return m->lo_curv_router;
}

static void compute_layout(WuBuModel *m)
{
    const size_t V = m->cfg.vocab_size;
    const size_t D = m->cfg.d_model;
    const size_t F = m->cfg.d_ff;
    const size_t L_phys = wubu_phys_layers(&m->cfg);
    const size_t P = wubu_effective_patch_bytes(&m->cfg);

    size_t lo = 0;
    m->lo_ln1     = lo; lo += D;
    m->lo_conv_w  = lo; lo += D * WUBU_MODEL_CONV_K;
    m->lo_conv_b  = lo; lo += D;
    m->lo_w_in    = lo; lo += D * D;
    m->lo_w_decay = lo; lo += D * D;
    m->lo_b_decay = lo; lo += D;
    m->lo_w_out   = lo; lo += D * D;
    m->lo_alpha_c = lo; lo += 1;
    m->lo_ln2     = lo; lo += D;
    m->lo_w_gate  = lo; lo += F * D;
    m->lo_w_up    = lo; lo += F * D;
    m->lo_w_down  = lo; lo += D * F;
    if (m->cfg.attn_window > 0u) {
        m->lo_ln_attn       = lo; lo += D;
        m->lo_w_q           = lo; lo += D * D;
        m->lo_w_k           = lo; lo += D * D;
        m->lo_w_v           = lo; lo += D * D;
        m->lo_w_o           = lo; lo += D * D;
        m->lo_alpha_c_attn  = lo; lo += 1;
        m->lo_log_beta_attn = lo; lo += m->cfg.n_heads;
        if (m->cfg.mla_rank > 0u) {
            const size_t R = (size_t)m->cfg.mla_rank;
            const size_t RR = (size_t)cfg_mla_rope_dim(&m->cfg);
            m->lo_mla_w_dkv = lo; lo += R * D;
            m->lo_mla_w_uk  = lo; lo += D * R;
            m->lo_mla_w_uv  = lo; lo += D * R;
            m->lo_mla_w_kr  = lo; lo += RR * D;
        } else {
            m->lo_mla_w_dkv = SIZE_MAX;
            m->lo_mla_w_uk  = SIZE_MAX;
            m->lo_mla_w_uv  = SIZE_MAX;
            m->lo_mla_w_kr  = SIZE_MAX;
        }
    } else {
        m->lo_ln_attn       = SIZE_MAX;
        m->lo_w_q           = SIZE_MAX;
        m->lo_w_k           = SIZE_MAX;
        m->lo_w_v           = SIZE_MAX;
        m->lo_w_o           = SIZE_MAX;
        m->lo_alpha_c_attn  = SIZE_MAX;
        m->lo_log_beta_attn = SIZE_MAX;
        m->lo_mla_w_dkv     = SIZE_MAX;
        m->lo_mla_w_uk      = SIZE_MAX;
        m->lo_mla_w_uv      = SIZE_MAX;
        m->lo_mla_w_kr      = SIZE_MAX;
    }
    if (m->cfg.delta_mem != 0u) {
        const size_t R  = effective_delta_rank(&m->cfg);
        const size_t H  = m->cfg.n_heads;
        const size_t DR = H * R;
        m->lo_delta_wk = lo; lo += DR * D;
        m->lo_delta_wq = lo; lo += DR * D;
        m->lo_delta_wv = lo; lo += DR * D;
        m->lo_delta_wa = lo; lo += H * D;
        m->lo_delta_ba = lo; lo += H;
        m->lo_delta_wb = lo; lo += H * D;
        m->lo_delta_bb = lo; lo += H;
        m->lo_delta_wo = lo; lo += D * DR;
    } else {
        m->lo_delta_wk = lo;
        m->lo_delta_wq = lo;
        m->lo_delta_wv = lo;
        m->lo_delta_wa = lo;
        m->lo_delta_ba = lo;
        m->lo_delta_wb = lo;
        m->lo_delta_bb = lo;
        m->lo_delta_wo = lo;
    }
    if (m->cfg.per_head_curv != 0u) {
        m->lo_alpha_c_heads = lo; lo += m->cfg.n_heads;
    } else {
        m->lo_alpha_c_heads = SIZE_MAX;
    }
    if (m->cfg.adaptive_tangent_beta != 0u) {
        m->lo_tangent_beta_raw = lo; lo += 1u;
    } else {
        m->lo_tangent_beta_raw = SIZE_MAX;
    }
    if (m->cfg.attn_window > 0u && m->cfg.attn_qk_norm != 0u) {
        m->lo_qk_scale_attn = lo; lo += m->cfg.n_heads;
    } else {
        m->lo_qk_scale_attn = SIZE_MAX;
    }
    if (m->cfg.head_gate != 0u) {
        m->lo_w_hgate = lo; lo += (size_t)m->cfg.n_heads * D;
        m->lo_b_hgate = lo; lo += m->cfg.n_heads;
    } else {
        m->lo_w_hgate = SIZE_MAX;
        m->lo_b_hgate = SIZE_MAX;
    }
    if (m->cfg.value_res != 0u) {
        m->lo_vres_alpha = lo; lo += 1u;
    } else {
        m->lo_vres_alpha = SIZE_MAX;
    }
    if (m->cfg.res_scale != 0u) {
        m->lo_res_ssm = lo; lo += D;
        m->lo_res_ffn = lo; lo += D;
    } else {
        m->lo_res_ssm = SIZE_MAX;
        m->lo_res_ffn = SIZE_MAX;
    }
    if (m->cfg.attn_window > 0u && m->cfg.attn_diff != 0u && (m->cfg.n_heads % 2u) == 0u) {
        m->lo_diff_lambda_attn = lo; lo += m->cfg.n_heads / 2u;
    } else {
        m->lo_diff_lambda_attn = SIZE_MAX;
    }
    if (m->cfg.attn_window > 0u && m->cfg.attn_mix_gate != 0u) {
        m->lo_attn_mix_logit = lo; lo += 1u;
    } else {
        m->lo_attn_mix_logit = SIZE_MAX;
    }
    if (m->cfg.shell_topk > 0u && m->cfg.shell_topk < m->cfg.n_heads) {
        m->lo_shell_gate_w = lo; lo += m->cfg.n_heads;
    } else {
        m->lo_shell_gate_w = SIZE_MAX;
    }
    if (m->cfg.delta_mem != 0u && m->cfg.delta_decoupled_gates != 0u) {
        m->lo_delta_be = lo; lo += m->cfg.n_heads;
    } else {
        m->lo_delta_be = SIZE_MAX;
    }
    if (m->cfg.ssm_mask != 0u) {
        m->lo_ssm_contraction_w = lo; lo += D;
        m->lo_ssm_contraction_b = lo; lo += D;
        m->lo_ssm_decay_w       = lo; lo += D;
        m->lo_ssm_decay_b       = lo; lo += D;
        m->lo_ssm_gate_w        = lo; lo += D;
        m->lo_ssm_gate_b        = lo; lo += D;
        m->lo_ssm_in_w          = lo; lo += D;
        m->lo_ssm_in_b          = lo; lo += D;
        if (m->cfg.nested_balls > 1u) {
            uint32_t nb = m->cfg.nested_balls;
            if (nb > WUBU_BALL_SSM_MAX_NESTED) nb = WUBU_BALL_SSM_MAX_NESTED;
            m->lo_ssm_nested_curv = lo; lo += nb;
            m->lo_ssm_nested_gate = lo; lo += nb;
        } else {
            m->lo_ssm_nested_curv = SIZE_MAX;
            m->lo_ssm_nested_gate = SIZE_MAX;
        }
    } else {
        m->lo_ssm_contraction_w = SIZE_MAX;
        m->lo_ssm_contraction_b = SIZE_MAX;
        m->lo_ssm_decay_w       = SIZE_MAX;
        m->lo_ssm_decay_b       = SIZE_MAX;
        m->lo_ssm_gate_w        = SIZE_MAX;
        m->lo_ssm_gate_b        = SIZE_MAX;
        m->lo_ssm_in_w          = SIZE_MAX;
        m->lo_ssm_in_b          = SIZE_MAX;
        m->lo_ssm_nested_curv   = SIZE_MAX;
        m->lo_ssm_nested_gate   = SIZE_MAX;
    }
    if (m->cfg.curv_router != 0u) {
        size_t rpad = wubu_curv_router_pad_rows(D);
        if (rpad < 1u) rpad = 1u;
        m->lo_curv_router = lo; lo += rpad * D;
    } else {
        m->lo_curv_router = SIZE_MAX;
    }
    if (m->cfg.curv_moe_experts > 0u) {
        const size_t E = (size_t)m->cfg.curv_moe_experts;
        m->lo_moe_proto = lo; lo += E * D;
        m->lo_moe_curv  = lo; lo += E;
    } else {
        m->lo_moe_proto = SIZE_MAX;
        m->lo_moe_curv  = SIZE_MAX;
    }
    if (m->cfg.nest_transition != 0u) {
        m->lo_nest_rot = lo;
        lo += wubu_nest_rot_param_count((int)D);
    } else {
        m->lo_nest_rot = SIZE_MAX;
    }
    if (m->cfg.tangent_flow != 0u) {
        m->lo_tangent_flow = lo;
        lo += wubu_tangent_flow_param_count((int)D,
                (int)tangent_flow_rank_eff(&m->cfg, D));
    } else {
        m->lo_tangent_flow = SIZE_MAX;
    }
    m->layer_stride = lo;

    size_t off = 0;
    m->off_emb    = off; off += V * D;
    if (m->cfg.bigram_emb != 0u) {
        m->off_bigram_emb = off; off += 1024u * D;
    } else {
        m->off_bigram_emb = SIZE_MAX;
    }
    m->off_layers = off; off += L_phys * m->layer_stride;
    m->off_ln_f   = off; off += D;
    m->off_lm_up = SIZE_MAX;
    m->off_lm_dn = SIZE_MAX;
    if (m->cfg.tie_embeddings != 0u) {
        m->off_lm_w = m->off_emb;
    } else if (m->cfg.geodesic_decode != 0u) {
        /* The Poincare geodesic readout scores against the shared token table;
         * no separate lm_head matrix is allocated. */
        m->off_lm_w = SIZE_MAX;
    } else if (m->cfg.lm_rank > 0u) {
        const size_t R = (size_t)m->cfg.lm_rank;
        m->off_lm_up = off; off += R * D;
        m->off_lm_dn = off; off += V * R;
        m->off_lm_w  = SIZE_MAX;
    } else {
        m->off_lm_w = off; off += V * D;
    }
    m->off_lm_b   = off; off += V;
    if (m->cfg.geodesic_decode != 0u) {
        m->off_geo_tau = off; off += 1u;
    } else {
        m->off_geo_tau = SIZE_MAX;
    }
    /* Lorentz readout mixture scalars: opt-in only, absent from the layout (and
     * checkpoint file) unless lorentz_readout is enabled so existing checkpoints
     * keep their original parameter layout and load unchanged. */
    if (m->cfg.lorentz_readout != 0u) {
        m->off_lorentz_mix   = off; off += 1u;
        m->off_lorentz_scale = off; off += 1u;
    } else {
        m->off_lorentz_mix   = SIZE_MAX;
        m->off_lorentz_scale = SIZE_MAX;
    }
    m->off_flow_w  = off; off += D * D;
    m->off_flow_b  = off; off += D;
    m->off_flow_wt = off; off += D;
    if (m->cfg.radial_tower == WUBU_RADIAL_TOWER_FEATURE ||
        m->cfg.radial_tower == WUBU_RADIAL_TOWER_LEARNED) {
        uint32_t rl = m->cfg.radial_tower_levels;
        if (rl == 0u) rl = 4u;
        if (rl > WUBU_RADIAL_TOWER_MAX_LEVELS) rl = WUBU_RADIAL_TOWER_MAX_LEVELS;
        m->off_radial_proj = off; off += D * (size_t)rl;
        if (m->cfg.radial_tower == WUBU_RADIAL_TOWER_LEARNED) {
            m->off_radial_pos = off;
            off += (size_t)(m->cfg.ctx_len > 0u ? m->cfg.ctx_len : 1u) * (size_t)rl;
        } else {
            m->off_radial_pos = SIZE_MAX;
        }
    } else {
        m->off_radial_proj = SIZE_MAX;
        m->off_radial_pos  = SIZE_MAX;
    }

    if (m->cfg.n_loops > 1u && m->cfg.loop_attn_res != 0u) {
        m->off_loop_res_w = off; off += (size_t)m->cfg.n_loops;
    } else {
        m->off_loop_res_w = SIZE_MAX;
    }

    m->off_mtp    = 0u;
    m->mtp_stride = 0u;
    m->mo_ln = m->mo_w_proj = m->mo_w_head = m->mo_bias = 0u;
    if (m->cfg.mtp_steps > 1u) {
        const size_t heads = (size_t)m->cfg.mtp_steps - 1u;
        m->mo_ln     = 0u;
        m->mo_w_proj = m->mo_ln + D;
        if (m->cfg.mtp_tie_head != 0u) {
            m->mo_w_head  = SIZE_MAX;
            m->mo_bias    = SIZE_MAX;
            m->mtp_stride = m->mo_w_proj + D * 2u * D;
        } else {
            m->mo_w_head  = m->mo_w_proj + D * 2u * D;
            m->mo_bias    = m->mo_w_head + V * D;
            m->mtp_stride = m->mo_bias + V;
        }
        m->off_mtp    = off;
        off += heads * m->mtp_stride;
    }

    m->off_patch_enc_w_in  = 0u;
    m->off_patch_enc_c_raw = 0u;
    m->off_patch_enc_pos   = 0u;
    m->off_patch_dec_w_out = 0u;
    m->off_patch_dec_pos   = 0u;
    m->off_patch_dec_conv_w = 0u;
    m->off_patch_dec_conv_b = 0u;
    m->off_patch_dec_rec_a  = 0u;
    m->off_patch_dec_w_gate = 0u;
    m->off_patch_pool_w     = SIZE_MAX;
    m->off_patch_ent_bias   = SIZE_MAX;
    if (wubu_patch_enabled(&m->cfg)) {
        m->off_patch_enc_w_in  = off; off += D * D;
        m->off_patch_enc_c_raw = off; off += 1u;
        m->off_patch_enc_pos   = off; off += P * D;
        m->off_patch_dec_w_out = off; off += D * D;
        m->off_patch_dec_pos   = off; off += P * D;
        if (m->cfg.patch_attn_pool != 0u) {
            m->off_patch_pool_w = off; off += D;
        }
        if (m->cfg.patch_ent_learn_bias != 0u) {
            m->off_patch_ent_bias = off; off += 1u;
        }
        if (m->cfg.patch_local_rec != 0u) {
            m->off_patch_dec_conv_w = off; off += D * WUBU_MODEL_CONV_K;
            m->off_patch_dec_conv_b = off; off += D;
            m->off_patch_dec_rec_a  = off; off += D;
            m->off_patch_dec_w_gate = off; off += D * D;
        }
    }
    m->n_params   = off;
    m->off_ngram_emb = SIZE_MAX;
    if (m->cfg.ngram_buckets > 0u) {
        if (m->cfg.ngram_buckets > WUBU_MODEL_MAX_NGRAM_BUCKETS)
            m->cfg.ngram_buckets = WUBU_MODEL_MAX_NGRAM_BUCKETS;
        m->off_ngram_emb = off;
        off += 3u * (size_t)m->cfg.ngram_buckets * D;
        m->n_params = off;
    }
}

size_t wubu_count_params(const WuBuConfig *cfg)
{
    WuBuModel tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.cfg = *cfg;
    compute_layout(&tmp);
    return tmp.n_params;
}

size_t wubu_model_mla_kv_elements(const WuBuConfig *cfg, size_t seq_len)
{
    if (!cfg || cfg->mla_rank == 0u) return 0u;
    size_t per_tok = (size_t)cfg->mla_rank + (size_t)cfg_mla_rope_dim(cfg);
    return per_tok * seq_len * (size_t)((cfg->n_layers > 0u) ? cfg->n_layers : 1u);
}

double wubu_model_mla_kv_ratio(const WuBuConfig *cfg)
{
    if (!cfg || cfg->mla_rank == 0u) return 1.0;
    size_t comp = (size_t)cfg->mla_rank + (size_t)cfg_mla_rope_dim(cfg);
    if (comp == 0u) return 1.0;
    return 2.0 * (double)cfg->d_model / (double)comp;
}

int wubu_init(WuBuModel *m, const WuBuConfig *cfg, uint64_t seed)
{
    if (!m || !cfg || cfg->n_layers == 0 || cfg->n_layers > WUBU_MODEL_MAX_LAYERS ||
        cfg->d_model == 0 || cfg->n_heads == 0 || (cfg->d_model % cfg->n_heads) != 0 ||
        cfg->d_ff == 0u || (cfg->d_ff % 8u) != 0u ||
        cfg->vocab_size < 2u || cfg->vocab_size > WUBU_MODEL_MAX_VOCAB) {
        return -1;
    }
    if (cfg->curv_router > 2u) return -1;
    if (cfg->curv_router != 0u) {
        if (cfg->d_model < 8u || cfg->d_ff < 8u) return -1;
        if (wubu_curv_router_param_count((size_t)cfg->d_model) >
            (size_t)WUBU_CURV_ROUTER_PAD_ROWS * (size_t)cfg->d_model) return -1;
    }
    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;
    if (m->cfg.c_min_base  <= 0.0f) m->cfg.c_min_base  = 0.05f;
    if (m->cfg.c_min_ratio <= 0.0f) m->cfg.c_min_ratio = (float)WUBU_PHI;
    /* EuclidParam ball radius is a required positive scalar in
     * wubu_config_scalars_finite(); populate the preset value when a caller
     * hands wubu_init a zeroed config instead of wubu_preset(). */
    if (!(m->cfg.euclidparam_radius > 0.0f)) m->cfg.euclidparam_radius = 1.0f;
    if (m->cfg.lambda_conf <  0.0f) m->cfg.lambda_conf = 0.0f;
    if (m->cfg.tangent_beta < 0.0f) m->cfg.tangent_beta = 0.0f;
    if (m->cfg.mtp_steps == 0u) m->cfg.mtp_steps = 1u;
    if (m->cfg.mtp_steps > WUBU_MODEL_MAX_MTP_STEPS) m->cfg.mtp_steps = WUBU_MODEL_MAX_MTP_STEPS;
    if (m->cfg.mtp_weight < 0.0f) m->cfg.mtp_weight = 0.0f;
    if (!(m->cfg.ball_flow_weight >= 0.0f) || m->cfg.ball_flow_weight > 10.0f)
        m->cfg.ball_flow_weight = 0.02f;
    if (m->cfg.ball_flow_steps < 1u) m->cfg.ball_flow_steps = 1u;
    if (m->cfg.ball_flow_steps > 32u) m->cfg.ball_flow_steps = 32u;
    if (!(m->cfg.ball_flow_noise >= 0.0f) || m->cfg.ball_flow_noise > 2.0f)
        m->cfg.ball_flow_noise = 0.05f;
    if (!(m->cfg.ball_vae_weight >= 0.0f) || m->cfg.ball_vae_weight > 10.0f)
        m->cfg.ball_vae_weight = 0.01f;
    if (!(m->cfg.ball_vae_sigma > 0.0f) || m->cfg.ball_vae_sigma > 2.0f)
        m->cfg.ball_vae_sigma = 0.05f;
    if (m->cfg.ngram_buckets > WUBU_MODEL_MAX_NGRAM_BUCKETS)
        m->cfg.ngram_buckets = WUBU_MODEL_MAX_NGRAM_BUCKETS;
    if (m->cfg.radial_tower > WUBU_RADIAL_TOWER_LEARNED)
        m->cfg.radial_tower = WUBU_RADIAL_TOWER_OFF;
    if (m->cfg.radial_tower != WUBU_RADIAL_TOWER_OFF) {
        if (m->cfg.radial_tower_levels == 0u) m->cfg.radial_tower_levels = 4u;
        if (m->cfg.radial_tower_levels > WUBU_RADIAL_TOWER_MAX_LEVELS)
            m->cfg.radial_tower_levels = WUBU_RADIAL_TOWER_MAX_LEVELS;
    }
    if (m->cfg.patch_size == 0u) m->cfg.patch_size = 1u;
    if (m->cfg.patch_size > WUBU_MODEL_MAX_PATCH_SIZE) m->cfg.patch_size = WUBU_MODEL_MAX_PATCH_SIZE;
    if (m->cfg.patch_mode > 1u) m->cfg.patch_mode = 1u;
    if (m->cfg.patch_mode == 1u) {
        if (m->cfg.patch_max_bytes == 0u) {
            m->cfg.patch_max_bytes = (m->cfg.patch_size > 1u)
                ? m->cfg.patch_size : WUBU_MODEL_MAX_PATCH_SIZE;
        }
        if (m->cfg.patch_max_bytes < 2u) m->cfg.patch_max_bytes = 2u;
        if (m->cfg.patch_max_bytes > WUBU_MODEL_MAX_PATCH_SIZE)
            m->cfg.patch_max_bytes = WUBU_MODEL_MAX_PATCH_SIZE;
        if (m->cfg.patch_size < m->cfg.patch_max_bytes)
            m->cfg.patch_size = m->cfg.patch_max_bytes;
        if (m->cfg.patch_min_len == 0u) m->cfg.patch_min_len = 2u;
        if (m->cfg.patch_max_len == 0u) m->cfg.patch_max_len = m->cfg.patch_max_bytes;
        if (m->cfg.patch_entropy_thresh <= 0.0f) m->cfg.patch_entropy_thresh = 3.5f;
        if (m->cfg.patch_ctx_scale < 1.0f) m->cfg.patch_ctx_scale = 1.0f;
    }
    if (m->cfg.patch_entropy_thresh < 0.0f) m->cfg.patch_entropy_thresh = 0.0f;
    if (m->cfg.delta_beta_init <= 1e-4f || m->cfg.delta_beta_init >= 1.0f - 1e-4f) m->cfg.delta_beta_init = 0.15f;
    if (m->cfg.ctx_scale <= 0.0f) m->cfg.ctx_scale = 1.0f;
    if (m->cfg.ball_infonce_weight < 0.0f) m->cfg.ball_infonce_weight = 0.0f;
    if (!(m->cfg.ball_infonce_temp > 0.0f)) m->cfg.ball_infonce_temp = 0.2f;
    if (m->cfg.ball_infonce_stride == 0u) m->cfg.ball_infonce_stride = 8u;
    if (m->cfg.ball_infonce_stride > (m->cfg.ctx_len > 0u ? m->cfg.ctx_len : 8u))
        m->cfg.ball_infonce_stride = (m->cfg.ctx_len > 0u) ? m->cfg.ctx_len : 8u;
    if (m->cfg.ssm_mask != 0u) {
        const uint32_t lim = (m->cfg.n_layers < 32u) ? m->cfg.n_layers : 32u;
        if (lim < 32u) m->cfg.ssm_mask &= ((1u << lim) - 1u);
        if (m->cfg.attn_window == 0u)
            m->cfg.attn_window = (m->cfg.ctx_len > 0u) ? m->cfg.ctx_len : 1u;
    }
    if (m->cfg.muon_curv <= 0.0f && m->cfg.d_model > 0u) {
        m->cfg.muon_curv = 1.0f / (8.0f * (float)m->cfg.d_model);
    }
    if (m->cfg.mla_rank > 0u) {
        if (m->cfg.mla_rank > m->cfg.d_model) m->cfg.mla_rank = m->cfg.d_model;
        if (m->cfg.attn_window == 0u) m->cfg.attn_window = m->cfg.ctx_len;
        if (m->cfg.attn_window == 0u) m->cfg.attn_window = 1u;
        uint32_t dh = m->cfg.d_model / m->cfg.n_heads;
        if (dh == 0u) dh = 1u;
        if (m->cfg.mla_rope_dim == 0u) {
            uint32_t rr = m->cfg.mla_rank / 2u;
            rr &= ~1u;
            if (rr < 2u) rr = 2u;
            if (rr > dh) rr = dh;
            m->cfg.mla_rope_dim = rr;
        }
        if (m->cfg.mla_rope_dim > dh) m->cfg.mla_rope_dim = dh;
        if ((m->cfg.mla_rope_dim & 1u) != 0u) m->cfg.mla_rope_dim &= ~1u;
        if (m->cfg.mla_rope_dim < 2u) m->cfg.mla_rope_dim = 2u;
    } else {
        m->cfg.mla_rope_dim = 0u;
    }
    if (m->cfg.curv_moe_experts > 0u) {
        if (m->cfg.curv_moe_experts < 2u) return -1;
        if ((m->cfg.d_ff % m->cfg.curv_moe_experts) != 0u) return -1;
        if (m->cfg.curv_moe_topk == 0u) m->cfg.curv_moe_topk = 1u;
        if (m->cfg.curv_moe_topk > m->cfg.curv_moe_experts)
            m->cfg.curv_moe_topk = m->cfg.curv_moe_experts;
        if (!(m->cfg.curv_moe_temp > 0.0f)) m->cfg.curv_moe_temp = 1.0f;
        if (m->cfg.res_scale != 0u) return -1;
    }
    if (m->cfg.loxorel != 0u) {
        const uint32_t lh = m->cfg.n_heads;
        const uint32_t ldh = m->cfg.d_model / lh;
        if (ldh < 2u || (ldh & 1u) != 0u) return -1;
        const size_t lm = (size_t)lh * (ldh / 2u);
        m->loxo_gamma = (double *)calloc(lh, sizeof(double));
        m->loxo_eta   = (double *)calloc(lm, sizeof(double));
        m->loxo_omega = (double *)calloc(lm, sizeof(double));
        if (!m->loxo_gamma || !m->loxo_eta || !m->loxo_omega) {
            free(m->loxo_gamma); free(m->loxo_eta); free(m->loxo_omega);
            m->loxo_gamma = m->loxo_eta = m->loxo_omega = NULL;
            return -1;
        }
        if (wubu_loxorel_params_from_rope(lh, ldh,
                (m->cfg.rope_base > 1.0f) ? (double)m->cfg.rope_base : 10000.0,
                (double)m->cfg.loxorel_gamma, (double)m->cfg.loxorel_eta,
                (double)m->cfg.loxorel_omega,
                m->loxo_gamma, m->loxo_eta, m->loxo_omega) != 0) {
            free(m->loxo_gamma); free(m->loxo_eta); free(m->loxo_omega);
            m->loxo_gamma = m->loxo_eta = m->loxo_omega = NULL;
            return -1;
        }
    }
    if (m->cfg.huginn != 0u) {
        if (m->cfg.n_layers < 3u || m->cfg.n_loops < 2u) {
            /* All-designs-on default: a small model that cannot host the
             * prelude/core/coda loop degrades explicitly (reported via
             * m->huginn_active) instead of silently pretending to run Huginn. */
            fprintf(stderr,
                    "WARN: huginn requested (n_layers=%u n_loops=%u) but requires "
                    "n_layers>=3 and n_loops>=2; running with huginn OFF\n",
                    m->cfg.n_layers, m->cfg.n_loops);
            m->cfg.huginn = 0u;
        }
        if (m->cfg.huginn != 0u) {
        if (m->cfg.huginn_bptt == 0u || m->cfg.huginn_bptt > 4u ||
            m->cfg.huginn_pre_max > 5u) {
            fprintf(stderr, "ERROR: --huginn-bptt (1..4) and --huginn-pre-max (0..5) out of range\n");
            return -1;
        }
        }
    }
    m->huginn_active = (m->cfg.huginn != 0u) ? 1u : 0u;
    compute_layout(m);
    m->best_val_bpc = 1e9;
    m->last_train_loss = 0.0;

    m->params = (float *)calloc(m->n_params, sizeof(float));
    if (!m->params) return -1;

    uint64_t rng = seed ? seed : 0x5755425530303031ULL;
    const size_t V = cfg->vocab_size;
    const size_t D = cfg->d_model;
    const size_t F = cfg->d_ff;
    const double s_d   = 1.0 / sqrt((double)D);
    const double s_f   = 1.0 / sqrt((double)F);
    const double s_res = 1.0 / sqrt(2.0 * (double)cfg->n_layers * (double)D);

    float *emb = m->params + m->off_emb;
    for (size_t i = 0; i < V * D; i++) emb[i] = (float)(rng_normal(&rng) * 0.04);

    const size_t L_phys_init = wubu_phys_layers(&m->cfg);
    double alpha_layer_target[WUBU_MODEL_MAX_LAYERS];
    for (size_t p = 0; p < L_phys_init && p < WUBU_MODEL_MAX_LAYERS; p++) {
        uint32_t lmap = (cfg->share_every2 != 0u) ? (uint32_t)(p * 2u) : (uint32_t)p;
        if (lmap >= cfg->n_layers) lmap = cfg->n_layers - 1u;
        alpha_layer_target[p] = alpha_from_curvature_layer(&m->cfg,
            (m->cfg.shell_scale > 0.0f && m->cfg.shell_scale != 1.0f)
                ? wubu_shell_curvature_init(&m->cfg, lmap)
                : 2.0 * layer_curvature_floor(&m->cfg, lmap), lmap);
    }
    const size_t prev_heads = (size_t)cfg->n_heads;
    double prev_head_target[prev_heads];
    memset(prev_head_target, 0, prev_heads * sizeof(double));

    for (size_t p = 0; p < L_phys_init; p++) {
        uint32_t l = (cfg->share_every2 != 0u) ? (uint32_t)(p * 2u) : (uint32_t)p;
        if (l >= cfg->n_layers) l = cfg->n_layers - 1u;
        float *lp = m->params + m->off_layers + p * m->layer_stride;
        float *ln1     = lp + m->lo_ln1;
        float *conv_w  = lp + m->lo_conv_w;
        float *conv_b  = lp + m->lo_conv_b;
        float *w_in    = lp + m->lo_w_in;
        float *w_decay = lp + m->lo_w_decay;
        float *b_decay = lp + m->lo_b_decay;
        float *w_out   = lp + m->lo_w_out;
        float *alpha_c = lp + m->lo_alpha_c;
        float *ln2     = lp + m->lo_ln2;
        float *w_gate  = lp + m->lo_w_gate;
        float *w_up    = lp + m->lo_w_up;
        float *w_down  = lp + m->lo_w_down;

        for (size_t i = 0; i < D; i++) {
            ln1[i] = 1.0f;
            ln2[i] = 1.0f;
            conv_b[i] = 0.0f;
            double conv_s = (cfg->kaiming_conv_init != 0u)
                          ? wubu_kaiming_conv_init_scale(WUBU_MODEL_CONV_K, D) : 0.04;
            for (size_t k = 0; k < WUBU_MODEL_CONV_K; k++) {
                conv_w[i * WUBU_MODEL_CONV_K + k] = (float)(rng_normal(&rng) * conv_s);
            }
            double frac = (double)i / (double)(D > 1 ? D - 1 : 1);
            b_decay[i] = (float)(-0.5 + 3.0 * frac);
        }
        const double res_mult = (cfg->res_init_scale == 2u) ? 0.0
                              : (cfg->res_init_scale == 1u) ? (1.0 / sqrt(2.0 * (double)cfg->n_layers))
                              : 1.0;
        /* muP width-ratio initialization scaling (W2500-0668) */
        const double mup_s = (cfg->mup_base_width > 0u && cfg->d_model > 0u)
                           ? sqrt((double)cfg->mup_base_width / (double)cfg->d_model) : 1.0;
        for (size_t i = 0; i < D * D; i++) {
            w_in[i]    = (float)(rng_normal(&rng) * s_d * 0.7 * mup_s);
            w_decay[i] = (float)(rng_normal(&rng) * s_d * 0.35 * mup_s);
            w_out[i]   = (cfg->res_init_scale == 2u) ? 0.0f
                       : (float)(rng_normal(&rng) * s_res * res_mult * mup_s);
        }
        if (m->lo_attn_mix_logit != SIZE_MAX) lp[m->lo_attn_mix_logit] = 0.0f;
        if (m->lo_shell_gate_w != SIZE_MAX) {
            for (size_t h = 0; h < (size_t)cfg->n_heads; h++) {
                lp[m->lo_shell_gate_w + h] = (float)(0.05 * ((double)h - 0.5 * (double)cfg->n_heads));
            }
        }
        if (m->lo_delta_be != SIZE_MAX) {
            for (size_t h = 0; h < (size_t)cfg->n_heads; h++) lp[m->lo_delta_be + h] = -1.5f;
        }
        double c_init = (cfg->shell_scale > 0.0f && cfg->shell_scale != 1.0f)
                      ? wubu_shell_curvature_init(&m->cfg, l)
                      : 2.0 * layer_curvature_floor(&m->cfg, l);
        if (m->lo_nest_rot != SIZE_MAX)
            wubu_nest_rot_init((int)D, lp + m->lo_nest_rot);
        if (m->lo_tangent_flow != SIZE_MAX)
            wubu_tangent_flow_init((int)D,
                (int)tangent_flow_rank_eff(cfg, D), lp + m->lo_tangent_flow);
        if (cfg->curv_init_frac > 0.0f) {
            double frac = (double)cfg->curv_init_frac;
            if (frac > 1.0) frac = 1.0;
            c_init = frac * pow(effective_c_min_ratio(&m->cfg), (double)l);
            c_init = wubu_bounded_curvature(&m->cfg, c_init, l);
        }
        double a_target = (cfg->curv_init_frac > 0.0f)
                        ? alpha_from_curvature_layer(&m->cfg, c_init, l)
                        : alpha_layer_target[p];
        double a_raw = a_target;
        if (cfg->curv_delta_res != 0u) a_raw = a_target - (p > 0 ? alpha_layer_target[p - 1] : 0.0);
        alpha_c[0] = (float)a_raw;

        for (size_t i = 0; i < F * D; i++) {
            w_gate[i] = (float)(rng_normal(&rng) * s_d * 0.7);
            w_up[i]   = (float)(rng_normal(&rng) * s_d * 0.7);
        }
        for (size_t i = 0; i < D * F; i++) {
            w_down[i] = (cfg->res_init_scale == 2u) ? 0.0f
                      : (float)(rng_normal(&rng) * s_f * 0.5 / sqrt((double)cfg->n_layers) * res_mult);
        }
        if (cfg->curv_router != 0u) {
            size_t roff = wubu_curv_router_layer_offset(m);
            if (roff != SIZE_MAX) {
                uint64_t rseed = 0x43555256524F5554ULL ^ (uint64_t)(p + 1u) * 0x9E3779B97F4A7C15ULL;
                wubu_curv_router_init(lp + roff, D, rseed,
                                      (double)cfg->curv_router_curv_init,
                                      (double)cfg->curv_router_curv_max,
                                      (double)cfg->curv_router_curv_lo);
            }
        }

        if (cfg->per_head_curv != 0u) {
            float *ac_h = lp + m->lo_alpha_c_heads;
            const size_t H = (size_t)cfg->n_heads;
            for (size_t h = 0; h < H; h++) {
                double frac = (H > 1u) ? ((double)h / (double)(H - 1u)) : 0.5;
                double ch_init = c_init * (0.75 + 0.5 * frac);
                ch_init = wubu_bounded_curvature(&m->cfg, ch_init, l);
                double h_target = alpha_from_curvature_layer(&m->cfg, ch_init, l);
                double h_raw = h_target;
                if (cfg->curv_delta_res != 0u) h_raw = h_target - prev_head_target[h];
                prev_head_target[h] = h_target;
                ac_h[h] = (float)h_raw;
            }
        }
        if (cfg->adaptive_tangent_beta != 0u) {
            double tb = (double)cfg->tangent_beta;
            if (tb < 0.06) tb = 0.06;
            if (tb > 1.99) tb = 1.99;
            double u = (tb - 0.05) / 1.95;
            lp[m->lo_tangent_beta_raw] = (float)log(u / (1.0 - u));
        }
        if (cfg->attn_window > 0u && cfg->attn_qk_norm != 0u) {
            float *qks = lp + m->lo_qk_scale_attn;
            for (uint32_t h = 0; h < cfg->n_heads; h++) qks[h] = 1.0f;
        }
        if (cfg->head_gate != 0u) {
            float *whg = lp + m->lo_w_hgate;
            float *bhg = lp + m->lo_b_hgate;
            for (size_t i = 0; i < (size_t)cfg->n_heads * D; i++) whg[i] = 0.0f;
            for (uint32_t h = 0; h < cfg->n_heads; h++) bhg[h] = 2.0f;
        }
        if (cfg->value_res != 0u) {
            lp[m->lo_vres_alpha] = -1.5f;
        }
        if (cfg->res_scale != 0u) {
            float *rssm = lp + m->lo_res_ssm;
            float *rffn = lp + m->lo_res_ffn;
            for (size_t i = 0; i < D; i++) { rssm[i] = 1.0f; rffn[i] = 1.0f; }
        }
        if (m->lo_moe_proto != SIZE_MAX) {
            const size_t n_e = (size_t)cfg->curv_moe_experts;
            float *pr = lp + m->lo_moe_proto;
            float *cr = lp + m->lo_moe_curv;
            const double c_floor = layer_curvature_floor(&m->cfg, l);
            double c_init_e = (cfg->curv_moe_curv_init > 0.0f)
                            ? (double)cfg->curv_moe_curv_init : 2.0 * c_floor;
            c_init_e = wubu_bounded_curvature(&m->cfg, c_init_e, l);
            double a_raw = (c_init_e > c_floor * 1.0001)
                         ? alpha_from_curvature_layer(&m->cfg, c_init_e, l) : 1e-3;
            double rad = 0.1 / sqrt(c_init_e > 1e-8 ? c_init_e : 1e-8);
            double pscale = rad / sqrt((double)D);
            for (size_t e = 0; e < n_e; e++) {
                cr[e] = (float)a_raw;
                for (size_t i = 0; i < D; i++)
                    pr[e * D + i] = (float)(rng_normal(&rng) * pscale);
            }
        }
        if (m->lo_diff_lambda_attn != SIZE_MAX) {
            float *dl = lp + m->lo_diff_lambda_attn;
            for (uint32_t h = 0; h < cfg->n_heads / 2u; h++) dl[h] = -1.4f;
        }

        if (cfg->delta_mem != 0u) {
            const size_t H  = (size_t)cfg->n_heads;
            const size_t R  = effective_delta_rank(&m->cfg);
            const size_t DR = H * R;
            float *wk = lp + m->lo_delta_wk;
            float *wq = lp + m->lo_delta_wq;
            float *wv = lp + m->lo_delta_wv;
            float *wa = lp + m->lo_delta_wa;
            float *ba = lp + m->lo_delta_ba;
            float *wb = lp + m->lo_delta_wb;
            float *bb = lp + m->lo_delta_bb;
            float *wo = lp + m->lo_delta_wo;
            for (size_t i = 0; i < DR * D; i++) {
                wk[i] = (float)(rng_normal(&rng) * s_d * 0.5);
                wq[i] = (float)(rng_normal(&rng) * s_d * 0.5);
                wv[i] = (float)(rng_normal(&rng) * s_d * 0.5);
            }
            for (size_t i = 0; i < H * D; i++) {
                wa[i] = (float)(rng_normal(&rng) * s_d * 0.25);
                wb[i] = (float)(rng_normal(&rng) * s_d * 0.25);
            }
            double p = (double)m->cfg.delta_beta_init;
            if (p < 0.01) p = 0.01;
            if (p > 0.99) p = 0.99;
            double bb_init = log(p / (1.0 - p));
            for (size_t h = 0; h < H; h++) {
                ba[h] = 2.0f;
                bb[h] = (float)bb_init;
            }
            for (size_t i = 0; i < D * DR; i++) {
                wo[i] = (float)(rng_normal(&rng) * s_res * 0.5);
            }
        }

        if (cfg->attn_window > 0u) {
            float *ln_attn   = lp + m->lo_ln_attn;
            float *w_q       = lp + m->lo_w_q;
            float *w_k       = lp + m->lo_w_k;
            float *w_v       = lp + m->lo_w_v;
            float *w_o       = lp + m->lo_w_o;
            float *alpha_att = lp + m->lo_alpha_c_attn;
            float *log_beta  = lp + m->lo_log_beta_attn;

            for (size_t i = 0; i < D; i++) ln_attn[i] = 1.0f;
            for (size_t i = 0; i < D * D; i++) {
                w_q[i] = (float)(rng_normal(&rng) * s_d * 0.7);
                w_k[i] = (float)(rng_normal(&rng) * s_d * 0.7);
                w_v[i] = (float)(rng_normal(&rng) * s_d * 0.7);
                w_o[i] = (float)(rng_normal(&rng) * s_res);
            }
            double c_lo = (double)cfg->attn_c_min;
            double c_hi = (double)cfg->attn_c_max;
            double c_target = (double)cfg->attn_c_init;
            if (c_target < c_lo) c_target = c_lo;
            if (c_target > c_hi) c_target = c_hi;
            double span = c_hi - c_lo;
            double sig = (span > 1e-9) ? (c_target - c_lo) / span : 0.5;
            if (sig < 1e-4) sig = 1e-4;
            if (sig > 1.0 - 1e-4) sig = 1.0 - 1e-4;
            alpha_att[0] = (float)log(sig / (1.0 - sig));
            double t0 = (double)cfg->attn_temp;
            if (t0 <= 0.0) t0 = 1.0;
            for (size_t h = 0; h < m->cfg.n_heads; h++) {
                log_beta[h] = (float)(-log(t0));
            }
        }

        if (cfg->attn_window > 0u && cfg->mla_rank > 0u && m->lo_mla_w_dkv != SIZE_MAX) {
            const size_t R  = (size_t)cfg->mla_rank;
            const size_t RR = (size_t)cfg_mla_rope_dim(&m->cfg);
            float *wdkv = lp + m->lo_mla_w_dkv;
            float *wuk  = lp + m->lo_mla_w_uk;
            float *wuv  = lp + m->lo_mla_w_uv;
            float *wkr  = lp + m->lo_mla_w_kr;
            for (size_t i = 0; i < R * D; i++) wdkv[i] = (float)(rng_normal(&rng) * s_d * 0.7);
            const double s_lat = 1.0 / sqrt((double)R);
            for (size_t i = 0; i < D * R; i++) {
                wuk[i] = (float)(rng_normal(&rng) * s_lat * 0.7);
                wuv[i] = (float)(rng_normal(&rng) * s_lat * 0.7);
            }
            for (size_t i = 0; i < RR * D; i++) wkr[i] = (float)(rng_normal(&rng) * s_d * 0.7);
        }
        if (cfg->ssm_mask != 0u && m->lo_ssm_contraction_w != SIZE_MAX) {
            float *cw = lp + m->lo_ssm_contraction_w;
            float *cb = lp + m->lo_ssm_contraction_b;
            float *dw = lp + m->lo_ssm_decay_w;
            float *db = lp + m->lo_ssm_decay_b;
            float *gw = lp + m->lo_ssm_gate_w;
            float *gb = lp + m->lo_ssm_gate_b;
            float *iw = lp + m->lo_ssm_in_w;
            float *ib = lp + m->lo_ssm_in_b;
            for (size_t i = 0; i < D; i++) {
                cw[i] = (float)(rng_normal(&rng) * s_d);
                cb[i] = 0.0f;
                dw[i] = (float)(rng_normal(&rng) * s_d);
                db[i] = 0.0f;
                gw[i] = (float)(rng_normal(&rng) * s_d);
                gb[i] = 0.0f;
                iw[i] = (float)(rng_normal(&rng) * s_d);
                ib[i] = 0.0f;
            }
        }
        if (cfg->nested_balls > 1u && m->lo_ssm_nested_curv != SIZE_MAX) {
            uint32_t nb = cfg->nested_balls;
            if (nb > WUBU_BALL_SSM_MAX_NESTED) nb = WUBU_BALL_SSM_MAX_NESTED;
            double curv[WUBU_BALL_SSM_MAX_NESTED];
            double scale[WUBU_BALL_SSM_MAX_NESTED];
            int chain_rc = wubu_ball_ssm_golden_chain(1.0, nb, curv, scale);
            if (chain_rc != 0) {
                fprintf(stderr, "[wubu] golden nesting chain invariant failed (K=%u)\n", nb);
                return -1;
            }
            float *lcurv = lp + m->lo_ssm_nested_curv;
            float *lgate = lp + m->lo_ssm_nested_gate;
            for (uint32_t k = 0; k < nb; k++) {
                lcurv[k] = 0.0f;
                lgate[k] = 0.0f;
            }
        }
    }

    float *ln_f = m->params + m->off_ln_f;
    for (size_t i = 0; i < D; i++) ln_f[i] = 1.0f;
    if (m->off_flow_w != SIZE_MAX) {
        float *fw = m->params + m->off_flow_w;
        float *fb = m->params + m->off_flow_b;
        float *fwt = m->params + m->off_flow_wt;
        for (size_t i = 0; i < D * D; i++) fw[i] = 0.0f;
        for (size_t i = 0; i < D; i++) { fb[i] = 0.0f; fwt[i] = 0.0f; }
    }
    if (m->off_geo_tau != SIZE_MAX) {
        double tau0 = (m->cfg.geodesic_tau_init > 0.0f) ? (double)m->cfg.geodesic_tau_init : 1.0;
        m->params[m->off_geo_tau] = (float)log(tau0);
    }
    if (m->cfg.tie_embeddings == 0u && m->cfg.geodesic_decode == 0u) {
        if (m->cfg.lm_rank > 0u) {
            float *up = m->params + m->off_lm_up;
            float *dn = m->params + m->off_lm_dn;
            for (size_t i = 0; i < (size_t)m->cfg.lm_rank * D; i++)
                up[i] = (float)(rng_normal(&rng) * s_d * 0.5);
            const double s_r = 1.0 / sqrt((double)m->cfg.lm_rank);
            for (size_t i = 0; i < V * (size_t)m->cfg.lm_rank; i++)
                dn[i] = (float)(rng_normal(&rng) * s_r * 0.5);
        } else {
            float *lm_w = m->params + m->off_lm_w;
            for (size_t i = 0; i < V * D; i++) lm_w[i] = (float)(rng_normal(&rng) * s_d * 0.5);
        }
    }
    if (m->off_bigram_emb != SIZE_MAX) {
        float *be = m->params + m->off_bigram_emb;
        for (size_t i = 0; i < 1024u * D; i++) be[i] = 0.01f;
    }
    if (m->off_ngram_emb != SIZE_MAX) {
        float *ng = m->params + m->off_ngram_emb;
        const size_t n_ng = 3u * (size_t)m->cfg.ngram_buckets * D;
        for (size_t i = 0; i < n_ng; i++) ng[i] = (float)(rng_normal(&rng) * 0.01);
    }
    if (m->off_loop_res_w != SIZE_MAX) {
        float *lw = m->params + m->off_loop_res_w;
        for (uint32_t k = 0; k < m->cfg.n_loops; k++) lw[k] = 0.0f;
    }
    if (m->off_lorentz_mix != SIZE_MAX && m->off_lorentz_scale != SIZE_MAX) {
        /* Mixture starts near the existing Poincare readout (default g ~ 0.0025). */
        float mix0 = m->cfg.lorentz_mix_init;
        if (mix0 == 0.0f || !isfinite(mix0)) mix0 = -6.0f;
        m->params[m->off_lorentz_mix]   = mix0;
        m->params[m->off_lorentz_scale] = 1.0f;
    }
    if (m->off_radial_proj != SIZE_MAX) {
        uint32_t rl = m->cfg.radial_tower_levels;
        if (rl == 0u) rl = 4u;
        if (rl > WUBU_RADIAL_TOWER_MAX_LEVELS) rl = WUBU_RADIAL_TOWER_MAX_LEVELS;
        float *rp = m->params + m->off_radial_proj;
        for (size_t i = 0; i < D * (size_t)rl; i++)
            rp[i] = (float)(rng_normal(&rng) * s_d * 0.5);
        if (m->off_radial_pos != SIZE_MAX) {
            float *rpos = m->params + m->off_radial_pos;
            const size_t n_rp = (size_t)(m->cfg.ctx_len > 0u ? m->cfg.ctx_len : 1u) * (size_t)rl;
            for (size_t i = 0; i < n_rp; i++)
                rpos[i] = (float)(rng_normal(&rng) * 0.02);
        }
    }

    /* Multi-Token Prediction auxiliary heads (DeepSeek-V3 style sequential MTP) */
    if (m->cfg.mtp_steps > 1u) {
        const double sp2 = 1.0 / sqrt(2.0 * (double)D);
        for (uint32_t k = 0; k + 1u < m->cfg.mtp_steps; k++) {
            float *hp = m->params + m->off_mtp + (size_t)k * m->mtp_stride;
            float *h_ln     = hp + m->mo_ln;
            float *h_w_proj = hp + m->mo_w_proj;
            for (size_t i = 0; i < D; i++) h_ln[i] = 1.0f;
            for (size_t i = 0; i < D * 2u * D; i++) h_w_proj[i] = (float)(rng_normal(&rng) * sp2);
            if (m->cfg.mtp_tie_head == 0u) {
                float *h_w_head = hp + m->mo_w_head;
                float *h_bias   = hp + m->mo_bias;
                for (size_t i = 0; i < V * D; i++) h_w_head[i] = (float)(rng_normal(&rng) * s_d);
                for (size_t i = 0; i < V; i++)     h_bias[i]   = 0.0f;
            }
        }
    }

    /* Byte-to-Patch Poincare ball nesting weights */
    if (wubu_patch_enabled(&m->cfg)) {
        const size_t P = wubu_effective_patch_bytes(&m->cfg);
        float *enc_w_in  = m->params + m->off_patch_enc_w_in;
        float *enc_c_raw = m->params + m->off_patch_enc_c_raw;
        float *enc_pos   = m->params + m->off_patch_enc_pos;
        float *dec_w_out = m->params + m->off_patch_dec_w_out;
        float *dec_pos   = m->params + m->off_patch_dec_pos;
        for (size_t i = 0; i < D * D; i++) enc_w_in[i]  = (float)(rng_normal(&rng) * s_d * 0.7);
        enc_c_raw[0] = (float)alpha_from_curvature_layer(&m->cfg, 2.0 * effective_c_min_base(&m->cfg), 0u);
        for (size_t i = 0; i < P * D; i++) enc_pos[i]   = (float)(rng_normal(&rng) * 0.02);
        for (size_t i = 0; i < D * D; i++) dec_w_out[i] = (float)(rng_normal(&rng) * s_d * 0.5);
        for (size_t i = 0; i < P * D; i++) dec_pos[i]   = (float)(rng_normal(&rng) * 0.02);
        if (m->off_patch_pool_w != SIZE_MAX) {
            float *pw = m->params + m->off_patch_pool_w;
            for (size_t i = 0; i < D; i++) pw[i] = 0.0f;
        }
        if (m->off_patch_ent_bias != SIZE_MAX) {
            m->params[m->off_patch_ent_bias] = 0.0f;
        }
        if (m->cfg.patch_local_rec != 0u) {
            float *dcw = m->params + m->off_patch_dec_conv_w;
            float *dcb = m->params + m->off_patch_dec_conv_b;
            float *dra = m->params + m->off_patch_dec_rec_a;
            float *dwg = m->params + m->off_patch_dec_w_gate;
            for (size_t i = 0; i < D * WUBU_MODEL_CONV_K; i++) dcw[i] = (float)(rng_normal(&rng) * 0.04);
            for (size_t i = 0; i < D; i++) {
                dcb[i] = 0.0f;
                double frac = (D > 1u) ? ((double)i / (double)(D - 1u)) : 0.5;
                dra[i] = (float)(-0.5 + 2.5 * frac);
            }
            for (size_t i = 0; i < D * D; i++) dwg[i] = (float)(rng_normal(&rng) * s_d * 0.5);
        }
    }
    return 0;
}

void wubu_free(WuBuModel *m)
{
    if (!m) return;
    if (!m->borrowed_params) free(m->params);
    free(m->opt_m);
    free(m->opt_v);
    free(m->opt_muon);
    free(m->ema_params);
    if (m->mp2s_ctx) {
        wubu_mp2s_state_destroy((WuBuMp2sState *)m->mp2s_ctx);
        m->mp2s_ctx = NULL;
    }
    free(m->loxo_gamma);
    free(m->loxo_eta);
    free(m->loxo_omega);
    wubu_model_distill_detach(m);
    memset(m, 0, sizeof(*m));
}

double wubu_layer_curvature(const WuBuModel *m, uint32_t layer)
{
    if (!m || !m->params || layer >= m->cfg.n_layers) return 1.0;
    const size_t p = wubu_phys_layer(&m->cfg, layer);
    const double alpha = wubu_alpha_eff_layer(m, p);
    return wubu_curvature_from_alpha(&m->cfg, alpha, layer);
}

double wubu_layer_attn_curvature(const WuBuModel *m, uint32_t layer)
{
    if (!m || !m->params || layer >= m->cfg.n_layers || m->cfg.attn_window == 0u) return 1.0;
    const size_t p = wubu_phys_layer(&m->cfg, layer);
    const float *lp = m->params + m->off_layers + p * m->layer_stride;
    return wubu_ball_attn_curvature((double)m->cfg.attn_c_min,
                                    (double)m->cfg.attn_c_max,
                                    (double)lp[m->lo_alpha_c_attn]);
}

/* Live WuBuMath geometry audit (G5). Runs the invariant audit at the model's
 * current curvature. Read-only: never touches parameters, RNG or scratch. */
int wubu_model_geo_audit_hook(WuBuModel *m, uint64_t step)
{
    if (!m || !m->cfg.geo_audit) return 0;
    WuBuGeoAuditCfg ac;
    wubu_geo_audit_cfg_default(&ac);
    ac.enabled = 1;
    ac.every = m->cfg.geo_audit_every;
    if (m->cfg.geo_audit_tol > 0.0f) ac.tol = (double)m->cfg.geo_audit_tol;
    double c = (m->cfg.n_layers > 0u) ? wubu_layer_curvature(m, 0u) : 1.0;
    if (!(c > 0.0) || !isfinite(c)) c = ac.curvature;
    ac.curvature = c;
    size_t dim = (m->cfg.d_model >= 2u) ? (size_t)m->cfg.d_model : 4u;
    if (dim > 8u) dim = 8u;
    ac.dim = (uint32_t)dim;
    WuBuGeoAuditResult res;
    int rc = wubu_geo_audit_run(&ac, &res);
    if (wubu_geo_audit_write_json(stderr, step, &ac, &res) != 0) return -1;
    return (rc == 0) ? 0 : 1;
}

/* Live transformer-block invariant probe hook (G5).  Runs the real block
 * forward on a deterministic seeded tensor when cfg.block_probe is set.
 * Read-only: never touches parameters, optimizer state or RNG. */
int wubu_model_block_probe_hook(WuBuModel *m, uint64_t step)
{
    if (!m || !m->cfg.block_probe) return 0;
    WuBuBlockProbeCfg pc;
    wubu_block_probe_cfg_default(&pc);
    pc.enabled = 1;
    pc.every_steps = m->cfg.block_probe_steps;
    if (m->cfg.block_probe_seq_len > 0u) pc.seq_len = m->cfg.block_probe_seq_len;
    if (m->cfg.block_probe_seed != 0u) pc.seed = m->cfg.block_probe_seed;
    if (m->cfg.block_probe_dist_min > 0.0f)
        pc.dist_ratio_min = (double)m->cfg.block_probe_dist_min;
    if (m->cfg.block_probe_tol > 0.0f)
        pc.cpu_gpu_tol = (double)m->cfg.block_probe_tol;
    WuBuBlockProbeReport rep;
    int rc = wubu_block_probe_run(m, &pc, &rep);
    if (wubu_block_probe_write_json(stderr, step, &pc, &rep) != 0) return -1;
    return (rc == 0) ? 0 : 1;
}

/* ---- Shared input/output Poincare geodesic vocabulary decoding ----
 * logits[t,v] = -d_c(exp_0^c(xf_t), exp_0^c(emb_v))^2 / tau
 * The vocabulary points are the shared token-embedding rows lifted into the
 * ball by the exponential map at the origin; the hidden readout uses the same
 * lift. tau is a learned positive scalar (stored as log_tau, post-clamped to
 * [tau_min, tau_max]) and the squared geodesic distance is clamped to
 * geodesic_max_dist2 so the softmax never sees an infinite logit on the
 * boundary. Forward and backward use the analytic derivatives of the
 * distance and of the exponential map. */

static double wubu_geo_acosh1p(double x)
{
    if (!(x > 0.0)) return 0.0;
    if (x < 1e-3) {
        double t = sqrt(2.0 * x);
        double c1 = x / 12.0;
        double c2 = x * x * (3.0 / 160.0);
        double c3 = x * x * x * (5.0 / 896.0);
        double c4 = x * x * x * x * (35.0 / 18432.0);
        return t * (1.0 - c1 + c2 - c3 + c4);
    }
    return acosh(1.0 + x);
}

static inline double wubu_geo_tau_from_raw(const WuBuConfig *cfg, double raw)
{
    double tmin = (cfg->geodesic_tau_min > 0.0f) ? (double)cfg->geodesic_tau_min : 1e-4;
    double tmax = (cfg->geodesic_tau_max > (float)tmin) ? (double)cfg->geodesic_tau_max : tmin * 1e4;
    double t = exp(raw);
    if (!isfinite(t) || t < tmin) t = tmin;
    if (t > tmax) t = tmax;
    return t;
}

static inline double wubu_geo_curvature(const WuBuModel *m)
{
    double c = (m->cfg.geodesic_curv > 0.0f) ? (double)m->cfg.geodesic_curv
                                             : wubu_layer_curvature(m, 0u);
    if (!isfinite(c) || c <= 1e-8) c = 1e-4;
    return c;
}

static inline double wubu_geo_max_sqdist(const WuBuConfig *cfg)
{
    double cap = (double)cfg->geodesic_max_dist2;
    return (cap > 0.0) ? cap : 1e30;
}

static int wubu_geo_lift_points(double sqrtc, const float *src, size_t n, size_t d,
                                double in_scale, double *tan, double *pt, double *pn2)
{
    for (size_t i = 0; i < n; i++) {
        const float *si = src + i * (size_t)d;
        double *ti = tan + i * (size_t)d;
        for (size_t j = 0; j < d; j++) ti[j] = in_scale * (double)si[j];
        fast_exp_map_zero_sc(sqrtc, ti, pt + i * (size_t)d, d);
        double q = 0.0;
        const double *pi = pt + i * (size_t)d;
        for (size_t j = 0; j < d; j++) q += pi[j] * pi[j];
        pn2[i] = q;
    }
    return 0;
}

int wubu_geo_logits_fwd(const float *xf, const float *emb,
                         size_t T, size_t V, size_t D,
                         double c, double tau, double max_d2, float *logits)
{
    const double sqrtc = sqrt(c);
    const double inv_sqrtc = 1.0 / sqrtc;
    double *xt = (double *)malloc(T * D * sizeof(double));
    double *et = (double *)malloc(V * D * sizeof(double));
    double *p  = (double *)malloc(T * D * sizeof(double));
    double *e  = (double *)malloc(V * D * sizeof(double));
    double *np = (double *)malloc(T * sizeof(double));
    double *ne = (double *)malloc(V * sizeof(double));
    if (!xt || !et || !p || !e || !np || !ne) {
        free(xt); free(et); free(p); free(e); free(np); free(ne);
        for (size_t i = 0; i < T * V; i++) logits[i] = 0.0f;
        return -1;
    }
    const double inv_sqrtd = 1.0 / sqrt((double)D);
    wubu_geo_lift_points(sqrtc, xf, T, D, inv_sqrtd, xt, p, np);
    wubu_geo_lift_points(sqrtc, emb, V, D, 1.0, et, e, ne);
    for (size_t t = 0; t < T; t++) {
        const double *pt = p + t * D;
        double A = 1.0 - c * np[t];
        if (A < 1e-12) A = 1e-12;
        float *row = logits + t * V;
        for (size_t v = 0; v < V; v++) {
            const double *ev = e + v * D;
            double diff2 = 0.0;
            for (size_t j = 0; j < D; j++) {
                double dj = pt[j] - ev[j];
                diff2 += dj * dj;
            }
            double B = 1.0 - c * ne[v];
            if (B < 1e-12) B = 1e-12;
            double delta = 2.0 * c * diff2 / (A * B);
            if (!(delta > 0.0) || !isfinite(delta)) delta = 0.0;
            double dist = wubu_geo_acosh1p(delta) * inv_sqrtc;
            double d2 = dist * dist;
            if (!isfinite(d2) || d2 > max_d2) d2 = max_d2;
            row[v] = (float)(-d2 / tau);
        }
    }
    free(xt); free(et); free(p); free(e); free(np); free(ne);
    return 0;
}

int wubu_geo_logits_bwd(const float *xf, const float *emb,
                         size_t T, size_t V, size_t D,
                         double c, double tau, double max_d2,
                         const float *dlogits, float *dxf_out,
                         double *grad_emb, double *d_logtau)
{
    const double sqrtc = sqrt(c);
    const double inv_sqrtc = 1.0 / sqrtc;
    double *xt = (double *)malloc(T * D * sizeof(double));
    double *et = (double *)malloc(V * D * sizeof(double));
    double *p  = (double *)malloc(T * D * sizeof(double));
    double *e  = (double *)malloc(V * D * sizeof(double));
    double *np = (double *)malloc(T * sizeof(double));
    double *ne = (double *)malloc(V * sizeof(double));
    double *gp = (double *)calloc(T * D, sizeof(double));
    double *ge = (double *)calloc(V * D, sizeof(double));
    double *tmp = (double *)malloc(D * sizeof(double));
    if (!xt || !et || !p || !e || !np || !ne || !gp || !ge || !tmp) {
        free(xt); free(et); free(p); free(e); free(np); free(ne);
        free(gp); free(ge); free(tmp);
        memset(dxf_out, 0, T * D * sizeof(float));
        return -1;
    }
    const double inv_sqrtd = 1.0 / sqrt((double)D);
    wubu_geo_lift_points(sqrtc, xf, T, D, inv_sqrtd, xt, p, np);
    wubu_geo_lift_points(sqrtc, emb, V, D, 1.0, et, e, ne);
    double dtau_acc = 0.0;
    for (size_t t = 0; t < T; t++) {
        const double *pt = p + t * D;
        double *gpt = gp + t * D;
        double A = 1.0 - c * np[t];
        if (A < 1e-12) A = 1e-12;
        for (size_t v = 0; v < V; v++) {
            double dz = (double)dlogits[t * V + v];
            if (dz == 0.0) continue;
            const double *ev = e + v * D;
            double diff2 = 0.0;
            for (size_t j = 0; j < D; j++) {
                double dj = pt[j] - ev[j];
                diff2 += dj * dj;
            }
            double B = 1.0 - c * ne[v];
            if (B < 1e-12) B = 1e-12;
            double delta = 2.0 * c * diff2 / (A * B);
            if (!(delta > 0.0) || !isfinite(delta)) continue;
            double dist = wubu_geo_acosh1p(delta) * inv_sqrtc;
            double d2 = dist * dist;
            if (!isfinite(d2) || d2 > max_d2) {
                /* Forward clamps the squared distance to max_d2, so the logit
                 * -max_d2/tau still depends on tau exactly: keep dtau alive
                 * while the positional gradient stays zero. */
                dtau_acc += dz * max_d2 / tau;
                continue;
            }
            dtau_acc += dz * d2 / tau;
            /* d(dist)/d(delta) = 1 / (sqrtc * sqrt(delta*(delta+2))); use the
             * acosh1p(delta)/sqrt(delta*(delta+2)) ratio so the delta -> 0
             * limit stays exact instead of cancelling 0/0. */
            double ratio = (delta > 1e-12)
                         ? wubu_geo_acosh1p(delta) / sqrt(delta * (delta + 2.0))
                         : 1.0;
            double inv_denom = dz * (-2.0 * ratio) / (tau * c);
            double cr = 4.0 * c * inv_denom / (A * B);
            double cx = 2.0 * c * delta * inv_denom / A;
            double cy = 2.0 * c * delta * inv_denom / B;
            double *gev = ge + v * D;
            for (size_t j = 0; j < D; j++) {
                double du = pt[j] - ev[j];
                gpt[j] += cr * du + cx * pt[j];
                gev[j] += -cr * du + cy * ev[j];
            }
        }
    }
    if (d_logtau) *d_logtau += dtau_acc;
    for (size_t t = 0; t < T; t++) {
        fast_exp_map_zero_bwd_sc(sqrtc, xt + t * D, gp + t * D, tmp, NULL, D);
        for (size_t j = 0; j < D; j++) dxf_out[t * D + j] = (float)(tmp[j] * inv_sqrtd);
    }
    for (size_t v = 0; v < V; v++) {
        fast_exp_map_zero_bwd_sc(sqrtc, et + v * D, ge + v * D, tmp, NULL, D);
        double *gv = grad_emb + v * D;
        for (size_t j = 0; j < D; j++) gv[j] += tmp[j];
    }
    free(xt); free(et); free(p); free(e); free(np); free(ne);
    free(gp); free(ge); free(tmp);
    return 0;
}

/* Poincare-ball InfoNCE auxiliary objective over in-context anchors.
 * Anchor k sits at token position k*stride and is paired with the next anchor
 * inside the same document; negatives are the other anchors of that document.
 * `dxf_out` (when non-NULL) accumulates weight * dL/dxf through the origin
 * exponential-map lift.  Returns the unweighted mean InfoNCE loss. */
static double ball_infonce_objective(const WuBuModel *m, const float *xf,
                                     size_t T, size_t D,
                                     const uint8_t *doc_reset_mask,
                                     float *dxf_out)
{
    const uint32_t stride = (m->cfg.ball_infonce_stride > 0u)
                          ? m->cfg.ball_infonce_stride : 1u;
    const double tau = (m->cfg.ball_infonce_temp > 0.0f)
                     ? (double)m->cfg.ball_infonce_temp : 0.2;
    const double w = (double)m->cfg.ball_infonce_weight;
    if (!xf || T <= (size_t)stride || D == 0u || !(w > 0.0) || !(tau > 0.0)) return 0.0;
    size_t K = 0u;
    for (size_t pos = 0u; pos + stride < T; pos += stride) K++;
    if (K < 2u) return 0.0;
    const double c = wubu_geo_curvature(m);
    if (!(c > 0.0) || !isfinite(c)) return 0.0;
    const double sqrtc = sqrt(c);
    const double inv_sqrtd = 1.0 / sqrt((double)D);

    double *tan = (double *)malloc(K * D * sizeof(double));
    double *ball = (double *)malloc(K * D * sizeof(double));
    uint32_t *doc_id = (uint32_t *)malloc(K * sizeof(uint32_t));
    double *gball = dxf_out ? (double *)calloc(K * D, sizeof(double)) : NULL;
    double *dtan = dxf_out ? (double *)malloc(D * sizeof(double)) : NULL;
    if (!tan || !ball || !doc_id || (dxf_out && (!gball || !dtan))) {
        free(tan); free(ball); free(doc_id); free(gball); free(dtan);
        return 0.0;
    }
    (void)wubu_ball_infonce_anchor_doc_ids(doc_reset_mask, T, stride, doc_id, K);
    size_t k = 0u;
    for (size_t pos = 0u; pos + stride < T; pos += stride) {
        const float *xfp = xf + pos * D;
        double *tk = tan + k * D;
        for (size_t j = 0; j < D; j++) tk[j] = inv_sqrtd * (double)xfp[j];
        fast_exp_map_zero_sc(sqrtc, tk, ball + k * D, D);
        k++;
    }
    double loss = wubu_ball_infonce_loss_grad(c, ball, K, (uint32_t)D, doc_id, tau,
                                              gball);
    if (dxf_out && loss >= 0.0) {
        for (size_t kk = 0; kk < K; kk++) {
            fast_exp_map_zero_bwd_sc(sqrtc, tan + kk * D, gball + kk * D, dtan, NULL, D);
            float *dg = dxf_out + (kk * (size_t)stride) * D;
            for (size_t j = 0; j < D; j++)
                dg[j] += (float)(dtan[j] * inv_sqrtd * w);
        }
    }
    free(tan); free(ball); free(doc_id); free(gball); free(dtan);
    return (loss > 0.0) ? loss : 0.0;
}

static void fill_attn_cfg(WuBuBallAttnCfg *ac, const WuBuConfig *cfg)
{
    memset(ac, 0, sizeof(*ac));
    ac->attn_window = cfg->attn_window;
    ac->n_heads = cfg->n_heads;
    ac->d_head = cfg->d_model / cfg->n_heads;
    ac->d_model = cfg->d_model;
    ac->c_min = (double)cfg->attn_c_min;
    ac->c_max = (double)cfg->attn_c_max;
    ac->tangent_beta = (double)cfg->attn_tangent_beta;
    ac->nest_decay = (double)cfg->attn_nest_decay;
    ac->euclidean_mode = (int)cfg->euclidean_mode;
    ac->qk_norm = (cfg->attn_qk_norm != 0u) ? 1 : 0;
    ac->score_softcap = (cfg->attn_score_softcap > 0.0f) ? (double)cfg->attn_score_softcap : 0.0;
    ac->attn_diff = (cfg->attn_diff != 0u && (cfg->n_heads % 2u) == 0u) ? 1 : 0;
    ac->kv_groups = cfg->attn_kv_groups;
    ac->hyp_evict = (cfg->attn_hyp_evict != 0u) ? 1 : 0;
    ac->attn_entropy_floor  = wubu_attn_entropy_floor_eff(cfg);
    ac->attn_entropy_weight = (double)cfg->attn_entropy_weight;
    /* The live model applies the hop block once at the shared embedding
     * boundary, so the inner ball-attention block keeps identity here. */
    ac->hop_hops = 0u;
    ac->hop_edge_window = (cfg->ball_hop_window > 0u) ? cfg->ball_hop_window : 1u;
    ac->hop_tau = (cfg->ball_hop_tau > 0.0f) ? (double)cfg->ball_hop_tau : 1.0;
    ac->hop_geo_scale = (cfg->ball_hop_geo >= 0.0f) ? (double)cfg->ball_hop_geo : 0.0;
    ac->hop_ball_limit = wubu_ball_norm_limit(cfg);
    ac->agg_gyromid = (cfg->attn_agg != 0u) ? 1 : 0;
}

static void rmsnorm_fwd(const float *x, const float *w, float *y, float *rrms_out,
                        size_t T, size_t D, uint32_t fastpath)
{
    const float eps = 1e-5f;
    if (fastpath != 0u) {
        WuBuFastPathCfg fp;
        wubu_model_fastpath_cfg(&fp, D);
        fp.isa = WUBU_FASTPATH_AUTO;
        if (wubu_fastpath_rmsnorm_scale_f32(&fp, x, w, 1.0f, y, rrms_out, T, D) == 0)
            return;
    }
    for (size_t t = 0; t < T; t++) {
        float r = wubu_krmsnorm_f32_rrms(x + t * D, w, y + t * D, D, eps);
        if (rrms_out) rrms_out[t] = r;
    }
}

static void rmsnorm_bwd(const float *x, const float *w, const float *rrms,
                        const float *dy, float *dx, double *dw,
                        size_t T, size_t D, uint32_t fastpath)
{
    if (fastpath != 0u) {
        WuBuFastPathCfg fp;
        wubu_model_fastpath_cfg(&fp, D);
        fp.isa = WUBU_FASTPATH_AUTO;
        if (wubu_fastpath_rmsnorm_bwd_f32(&fp, x, w, rrms, dy, dx, dw, T, D) == 0)
            return;
    }
    const double inv_D = 1.0 / (double)D;
    for (size_t t = 0; t < T; t++) {
        const float *xt  = x + t * D;
        const float *dyt = dy + t * D;
        float *dxt       = dx + t * D;
        double r         = (double)rrms[t];
        double dot       = 0.0;
#if defined(__AVX512F__)
        __m512d vr_d = _mm512_set1_pd(r);
        __m512d vdot = _mm512_setzero_pd();
        size_t j = 0;
        for (; j + 7u < D; j += 8u) {
            __m512d vg  = _mm512_cvtps_pd(_mm256_loadu_ps(dyt + j));
            __m512d vx  = _mm512_cvtps_pd(_mm256_loadu_ps(xt + j));
            __m512d vw  = _mm512_cvtps_pd(_mm256_loadu_ps(w + j));
            __m512d vgx = _mm512_mul_pd(vg, vx);
            __m512d vdw = _mm512_loadu_pd(dw + j);
            _mm512_storeu_pd(dw + j, _mm512_fmadd_pd(vgx, vr_d, vdw));
            vdot = _mm512_fmadd_pd(vgx, vw, vdot);
        }
        dot = _mm512_reduce_add_pd(vdot);
        for (; j < D; j++) {
            double g = (double)dyt[j];
            dw[j] += g * (double)xt[j] * r;
            dot   += g * (double)w[j] * (double)xt[j];
        }
        float rf = (float)r;
        float scf = (float)((r * r * dot) * inv_D);
        __m512 vrf = _mm512_set1_ps(rf);
        __m512 vscf = _mm512_set1_ps(scf);
        j = 0;
        for (; j + 15u < D; j += 16u) {
            __m512 vdy = _mm512_loadu_ps(dyt + j);
            __m512 vw  = _mm512_loadu_ps(w + j);
            __m512 vx  = _mm512_loadu_ps(xt + j);
            __m512 vdx = _mm512_loadu_ps(dxt + j);
            __m512 inner = _mm512_fnmadd_ps(vx, vscf, _mm512_mul_ps(vdy, vw));
            _mm512_storeu_ps(dxt + j, _mm512_fmadd_ps(vrf, inner, vdx));
        }
        for (; j < D; j++) {
            dxt[j] += (float)(r * ((double)dyt[j] * (double)w[j] - (double)xt[j] * (double)scf));
        }
#elif defined(__AVX2__) && defined(__FMA__)
        /* W2500-1521: AVX2+FMA RMSNorm backward weight & dx accumulation */
        size_t j = 0;
        __m256d vrd = _mm256_set1_pd(r);
        __m256d vdotd = _mm256_setzero_pd();
        for (; j + 4u <= D; j += 4u) {
            __m256d vg = _mm256_cvtps_pd(_mm_loadu_ps(dyt + j));
            __m256d vx = _mm256_cvtps_pd(_mm_loadu_ps(xt + j));
            __m256d vw = _mm256_cvtps_pd(_mm_loadu_ps(w + j));
            __m256d vgx = _mm256_mul_pd(vg, vx);
            _mm256_storeu_pd(dw + j, _mm256_fmadd_pd(vgx, vrd, _mm256_loadu_pd(dw + j)));
            vdotd = _mm256_fmadd_pd(vgx, vw, vdotd);
        }
        double tmpd[4];
        _mm256_storeu_pd(tmpd, vdotd);
        dot += (tmpd[0] + tmpd[1]) + (tmpd[2] + tmpd[3]);
        for (; j < D; j++) {
            double g = (double)dyt[j];
            dw[j] += g * (double)xt[j] * r;
            dot   += g * (double)w[j] * (double)xt[j];
        }
        float rf = (float)r;
        float scf = (float)((r * r * dot) * inv_D);
        __m256 vrf = _mm256_set1_ps(rf);
        __m256 vscf = _mm256_set1_ps(scf);
        j = 0;
        for (; j + 8u <= D; j += 8u) {
            __m256 vdy = _mm256_loadu_ps(dyt + j);
            __m256 vw  = _mm256_loadu_ps(w + j);
            __m256 vx  = _mm256_loadu_ps(xt + j);
            __m256 vdx = _mm256_loadu_ps(dxt + j);
            __m256 inner = _mm256_fnmadd_ps(vx, vscf, _mm256_mul_ps(vdy, vw));
            _mm256_storeu_ps(dxt + j, _mm256_fmadd_ps(vrf, inner, vdx));
        }
        for (; j < D; j++) {
            dxt[j] += (float)(r * ((double)dyt[j] * (double)w[j] - (double)xt[j] * (double)scf));
        }
#else
        for (size_t j = 0; j < D; j++) {
            double g = (double)dyt[j];
            dw[j] += g * (double)xt[j] * r;
            dot   += g * (double)w[j] * (double)xt[j];
        }
        double scale = (r * r * dot) * inv_D;
        for (size_t j = 0; j < D; j++) {
            dxt[j] += (float)(r * ((double)dyt[j] * (double)w[j] - (double)xt[j] * scale));
        }
#endif
    }
}

/* ------------------------------------------------------------------------- *
 * Curvature-aware Poincare RMSNorm and Riemannian rotary positional encoding.
 *
 * Poincare conformal scale.  On the ball of curvature c the metric is
 * g_x = lambda_c(x)^2 g_E with lambda_c(x) = 2 / (1 - c||x||^2).  The constant
 * 2 cancels in RMS normalization, so the live conformal scale is
 *     g = 1 / (1 - s),   s = qmax * tanh(c * mean(x^2) / qmax)
 * with qmax = wubu_ball_norm_limit(cfg), the config-derived ball radius bound.
 * The tanh keeps s strictly inside [0, qmax) so g is bounded and
 * differentiable; c = 0 gives g = 1 and recovers exact Euclidean RMSNorm.
 * ------------------------------------------------------------------------- */
static inline double hyp_norm_conformal(double c, double qmax, double m2,
                                        double *dg_dm2, double *dg_dc)
{
    double q = (qmax > 0.0 && qmax < 1.0) ? qmax : 0.5;
    double rq = c * m2 / q;
    if (rq > 40.0) rq = 40.0;
    if (rq < 0.0) rq = 0.0;
    double th = tanh(rq);
    double g = 1.0 / (1.0 - q * th);
    double dth = 1.0 - th * th;
    if (dg_dm2) *dg_dm2 = g * g * c * dth;
    if (dg_dc) *dg_dc = g * g * m2 * dth;
    return g;
}

static void hyp_rmsnorm_fwd(const float *x, const float *w, float *y,
                            float *rrms_out, size_t T, size_t D,
                            double c, double qmax, uint32_t fastpath)
{
    if (fastpath != 0u) {
        WuBuFastPathCfg fp;
        wubu_model_fastpath_cfg(&fp, D);
        if (wubu_fastpath_hyp_rmsnorm_fwd_f32(&fp, x, w, y, rrms_out, T, D,
                                              c, qmax) == 0)
            return;
    }
    const double eps = 1e-5;
    const double inv_D = 1.0 / (double)D;
    for (size_t t = 0; t < T; t++) {
        const float *xt = x + t * D;
        float *yt = y + t * D;
        double u2 = 0.0;
        for (size_t j = 0; j < D; j++) {
            double v = (double)xt[j];
            u2 += v * v;
        }
        double m2 = u2 * inv_D;
        double g = hyp_norm_conformal(c, qmax, m2, NULL, NULL);
        double inv = 1.0 / sqrt(g * g * m2 + eps);
        for (size_t j = 0; j < D; j++)
            yt[j] = (float)((double)w[j] * g * (double)xt[j] * inv);
        if (rrms_out) rrms_out[t] = (float)(g * inv);
    }
}

static void hyp_rmsnorm_bwd(const float *x, const float *w, const float *rrms,
                            const float *dy, float *dx, double *dw,
                            size_t T, size_t D, double c, double qmax,
                            double *dc_acc, uint32_t fastpath)
{
    if (fastpath != 0u) {
        WuBuFastPathCfg fp;
        wubu_model_fastpath_cfg(&fp, D);
        if (wubu_fastpath_hyp_rmsnorm_bwd_f32(&fp, x, w, rrms, dy, dx, dw,
                                              T, D, c, qmax, dc_acc) == 0)
            return;
    }
    (void)rrms;
    const double eps = 1e-5;
    const double inv_D = 1.0 / (double)D;
    for (size_t t = 0; t < T; t++) {
        const float *xt = x + t * D;
        const float *dyt = dy + t * D;
        float *dxt = dx + t * D;
        double u2 = 0.0;
        for (size_t j = 0; j < D; j++) {
            double v = (double)xt[j];
            u2 += v * v;
        }
        double m2 = u2 * inv_D;
        double g = hyp_norm_conformal(c, qmax, m2, NULL, NULL);
        double inv = 1.0 / sqrt(g * g * m2 + eps);
        double sum_e = 0.0;
        for (size_t j = 0; j < D; j++)
            sum_e += (double)dyt[j] * (double)w[j] * (double)xt[j];
        double q = (qmax > 0.0 && qmax < 1.0) ? qmax : 0.5;
        double rq = c * m2 / q;
        if (rq > 40.0) rq = 40.0;
        if (rq < 0.0) rq = 0.0;
        double th = tanh(rq);
        double dth = 1.0 - th * th;
        double dg_per_x = g * g * dth * 2.0 * c * inv_D;
        double inv3 = inv * inv * inv;
        double g2inv3 = g * g * inv3;
        double g3inv3_invD = g * g2inv3 * inv_D;
        for (size_t j = 0; j < D; j++) {
            double xv = (double)xt[j];
            double dgj = dg_per_x * xv;
            double term = inv * dgj - g2inv3 * m2 * dgj - g3inv3_invD * xv;
            dxt[j] += (float)(inv * g * (double)w[j] * (double)dyt[j] + sum_e * term);
            dw[j] += (double)dyt[j] * g * xv * inv;
        }
        if (dc_acc) {
            double g2 = g * g;
            double dg_dc = g2 * m2 * dth;
            double dinv_dc = -g * inv3 * m2 * dg_dc;
            *dc_acc += sum_e * (inv * dg_dc + g * dinv_dc);
        }
    }
}

static void final_rmsnorm_fwd(const WuBuModel *m, const float *x, const float *w,
                              float *y, size_t T, size_t D)
{
    if (m->cfg.hyp_rmsnorm != 0u)
        hyp_rmsnorm_fwd(x, w, y, NULL, T, D, wubu_layer_curvature(m, 0u),
                        wubu_ball_norm_limit(&m->cfg), m->cfg.fastpath);
    else
        rmsnorm_fwd(x, w, y, NULL, T, D, m->cfg.fastpath);
    if (m->cfg.ball_vae_weight > 0.0f && T > 0u && D > 0u) {
        const double c = wubu_layer_curvature(m, 0u);
        const double scale = 1.0 / sqrt((double)D);
        double *xr = (double *)malloc(D * sizeof(double));
        double *mu = (double *)malloc(D * sizeof(double));
        if (xr && mu) {
            for (size_t t = 0; t < T; t++) {
                float *yt = y + t * D;
                for (size_t j = 0; j < D; j++) xr[j] = (double)yt[j] * scale;
                wubu_lorentz_project_to_ball(c, xr, mu, D);
                for (size_t j = 0; j < D; j++) yt[j] = (float)mu[j];
            }
        }
        free(xr);
        free(mu);
    }
}

static inline void accum_f32_to_f64(double *dst, const float *src, size_t n)
{
    size_t i = 0;
#if defined(__AVX512F__)
    for (; i + 7u < n; i += 8u) {
        __m512d vd = _mm512_loadu_pd(dst + i);
        __m512d vs = _mm512_cvtps_pd(_mm256_loadu_ps(src + i));
        _mm512_storeu_pd(dst + i, _mm512_add_pd(vd, vs));
    }
#elif defined(__AVX2__)
    for (; i + 3u < n; i += 4u) {
        __m256d vd = _mm256_loadu_pd(dst + i);
        __m256d vs = _mm256_cvtps_pd(_mm_loadu_ps(src + i));
        _mm256_storeu_pd(dst + i, _mm256_add_pd(vd, vs));
    }
#endif
    for (; i < n; i++) dst[i] += (double)src[i];
}

/* ---------------- Shannon entropy of 256-way softmax logits ---------------- */
double wubu_logits_entropy(const float *logits_256)
{
    if (!logits_256) return 0.0;
    double mx = -1e30;
    for (int i = 0; i < 256; i++) {
        double v = (double)logits_256[i];
        if (v > mx) mx = v;
    }
    double sum = 0.0;
    for (int i = 0; i < 256; i++) sum += exp((double)logits_256[i] - mx);
    if (sum <= 0.0) return 0.0;
    double h = 0.0;
    for (int i = 0; i < 256; i++) {
        double p = exp((double)logits_256[i] - mx) / sum;
        if (p > 1e-30) h -= p * log(p);
    }
    return h;
}

/* ---------------- Hashed byte 2/3/4-gram embeddings (BLT-style rolling hash) ---------------- */
static uint32_t ngram_hash_tail(const uint8_t *window, size_t len, uint32_t order, uint32_t buckets)
{
    const uint8_t *g = window + (len - (size_t)order);
    uint64_t h = 1469598103934665603ULL ^ ((uint64_t)order * 1099511628211ULL);
    for (uint32_t i = 0; i < order; i++) {
        h ^= (uint64_t)g[i];
        h *= 1099511628211ULL;
    }
    return (uint32_t)(h % (uint64_t)buckets);
}

static void ngram_forward_add_f64(const WuBuModel *m, const uint8_t *window, size_t len, double *dst)
{
    const size_t D = m->cfg.d_model;
    const uint32_t N = m->cfg.ngram_buckets;
    const float *tab = m->params + m->off_ngram_emb;
    for (uint32_t order = 2u; order <= 4u; order++) {
        if (len < (size_t)order) continue;
        const uint32_t b = ngram_hash_tail(window, len, order, N);
        const float *row = tab + (((size_t)(order - 2u) * (size_t)N) + (size_t)b) * D;
        for (size_t j = 0; j < D; j++) dst[j] += (double)row[j];
    }
}

static void ngram_forward_add_f32(const WuBuModel *m, const uint8_t *window, size_t len, float *dst)
{
    const size_t D = m->cfg.d_model;
    const uint32_t N = m->cfg.ngram_buckets;
    const float *tab = m->params + m->off_ngram_emb;
    for (uint32_t order = 2u; order <= 4u; order++) {
        if (len < (size_t)order) continue;
        const uint32_t b = ngram_hash_tail(window, len, order, N);
        const float *row = tab + (((size_t)(order - 2u) * (size_t)N) + (size_t)b) * D;
        for (size_t j = 0; j < D; j++) dst[j] += row[j];
    }
}

static void ngram_backward_accum_f64(const WuBuModel *m, const uint8_t *window, size_t len,
                                     const float *dout, double *grad_accum)
{
    const size_t D = m->cfg.d_model;
    const uint32_t N = m->cfg.ngram_buckets;
    for (uint32_t order = 2u; order <= 4u; order++) {
        if (len < (size_t)order) continue;
        const uint32_t b = ngram_hash_tail(window, len, order, N);
        double *grow = grad_accum + m->off_ngram_emb +
                       (((size_t)(order - 2u) * (size_t)N) + (size_t)b) * D;
        for (size_t j = 0; j < D; j++) grow[j] += (double)dout[j];
    }
}

static void ngram_backward_accum_f64_from_double(const WuBuModel *m, const uint8_t *window, size_t len,
                                                 const double *dout, double *grad_accum)
{
    const size_t D = m->cfg.d_model;
    const uint32_t N = m->cfg.ngram_buckets;
    for (uint32_t order = 2u; order <= 4u; order++) {
        if (len < (size_t)order) continue;
        const uint32_t b = ngram_hash_tail(window, len, order, N);
        double *grow = grad_accum + m->off_ngram_emb +
                       (((size_t)(order - 2u) * (size_t)N) + (size_t)b) * D;
        for (size_t j = 0; j < D; j++) grow[j] += dout[j];
    }
}

/* ---------------- Inner Byte Sub-Ball Encoder: Klein-Poincare Einstein midpoint ---------------- */
/* work must hold >= 8*D doubles; pvec_out receives D floats. */
static void patch_inner_encode(const WuBuModel *m,
                               const uint8_t *toks, size_t len, uint8_t prev_before,
                               double *work, float *pvec_out)
{
    const size_t D = m->cfg.d_model;
    const bool euc = (m->cfg.euclidean_mode != 0u);
    const bool attn_pool = (m->cfg.patch_attn_pool != 0u && m->off_patch_pool_w != SIZE_MAX);
    const bool emb_norm = (m->cfg.emb_unit_norm != 0u);
    const bool bigr = (m->cfg.bigram_emb != 0u && m->off_bigram_emb != SIZE_MAX);
    const bool ngon = (m->cfg.ngram_buckets > 0u && m->off_ngram_emb != SIZE_MAX);
    const float *w_in = m->params + m->off_patch_enc_w_in;
    const float *epos = m->params + m->off_patch_enc_pos;
    const float *bigr_w = bigr ? (m->params + m->off_bigram_emb) : NULL;
    const float *pool_w = attn_pool ? (m->params + m->off_patch_pool_w) : NULL;

    double *acc   = work;
    double *u     = work + D;
    double *xp    = work + 2 * D;
    double *ueff  = work + 3 * D;
    double *ein   = work + 4 * D;
    double *kmid  = work + 5 * D;
    double *xmid  = work + 6 * D;
    double *hpool = work + 7 * D;

    double c_p = 0.0;
    const double beta = (double)m->cfg.tangent_beta;
    if (!euc) {
        c_p = effective_c_min_base(&m->cfg) +
              softplus_d((double)m->params[m->off_patch_enc_c_raw]);
    }
    for (size_t j = 0; j < D; j++) acc[j] = 0.0;
    double gsum = 0.0;

    for (size_t p = 0; p < len; p++) {
        const uint8_t tok = toks[p];
        float et_map[D], halo_map[D];
        const float *et = wubu_emb_row_view(m, (size_t)tok, et_map, D);
        const float *ep = epos + p * D;
        double invn = 1.0;
        if (emb_norm) {
            double ss = 0.0;
            for (size_t j = 0; j < D; j++) ss += (double)et[j] * (double)et[j];
            invn = 1.0 / sqrt(ss + 1e-8);
        }
        const uint32_t prev = (p > 0u) ? (uint32_t)toks[p - 1u] : (uint32_t)prev_before;
        const uint32_t hsh = ((prev * 131u) ^ (uint32_t)tok) & 1023u;
        const float *bb = bigr ? (bigr_w + (size_t)hsh * D) : NULL;
        const float *halo_e = (m->cfg.patch_halo != 0u && p == 0u)
                            ? wubu_emb_row_view(m, (size_t)prev_before, halo_map, D) : NULL;
        for (size_t j = 0; j < D; j++)
            ein[j] = (double)et[j] * invn + (bb ? (double)bb[j] : 0.0) + (double)ep[j]
                   + (halo_e ? 0.25 * (double)halo_e[j] : 0.0);
        if (ngon) {
            const size_t wstart = (p >= 3u) ? (p - 3u) : 0u;
            size_t wlen = p + 1u - wstart;
            if (wlen > 4u) wlen = 4u;
            ngram_forward_add_f64(m, toks + wstart, wlen, ein);
        }
        for (size_t r = 0; r < D; r++) {
            const float *wr = w_in + r * D;
            double s = 0.0;
            for (size_t c = 0; c < D; c++) s += (double)wr[c] * ein[c];
            u[r] = s;
        }
        if (euc) {
            if (attn_pool) {
                for (size_t j = 0; j < D; j++) hpool[p * D + j] = u[j];
            } else {
                for (size_t j = 0; j < D; j++) acc[j] += u[j];
            }
        } else {
            double u2 = 0.0;
            for (size_t j = 0; j < D; j++) u2 += u[j] * u[j];
            double inv_us = 1.0 / sqrt(1.0 + c_p * beta * u2);
            for (size_t j = 0; j < D; j++) ueff[j] = u[j] * inv_us;
            if (attn_pool) {
                for (size_t j = 0; j < D; j++) hpool[p * D + j] = ueff[j];
            } else {
                wubu_exp_map_zero(c_p, ueff, xp, D);
                double xp2 = 0.0;
                for (size_t j = 0; j < D; j++) xp2 += xp[j] * xp[j];
                double r2 = c_p * xp2;
                if (r2 > 1.0 - 1e-7) r2 = 1.0 - 1e-7;
                gsum += (1.0 + r2) / (1.0 - r2);
                double gsc = 2.0 / (1.0 - r2);
                for (size_t j = 0; j < D; j++) acc[j] += gsc * xp[j];
            }
        }
    }
    if (attn_pool) {
        double sc[len ? len : 1u];
        double wq[len ? len : 1u];
        double mx = -1e30;
        for (size_t p = 0; p < len; p++) {
            double s = 0.0;
            for (size_t j = 0; j < D; j++) s += (double)pool_w[j] * hpool[p * D + j];
            sc[p] = s;
            if (s > mx) mx = s;
        }
        double sw = 0.0;
        for (size_t p = 0; p < len; p++) { wq[p] = exp(sc[p] - mx); sw += wq[p]; }
        for (size_t p = 0; p < len; p++) wq[p] /= sw;
        for (size_t j = 0; j < D; j++) {
            double s = 0.0;
            for (size_t p = 0; p < len; p++) s += wq[p] * hpool[p * D + j];
            pvec_out[j] = (float)s;
        }
        return;
    }
    if (euc) {
        double inv = 1.0 / (double)(len ? len : 1u);
        for (size_t j = 0; j < D; j++) pvec_out[j] = (float)(acc[j] * inv);
        return;
    }
    double inv_g = 1.0 / gsum;
    for (size_t j = 0; j < D; j++) kmid[j] = acc[j] * inv_g;
    double km2 = 0.0;
    for (size_t j = 0; j < D; j++) km2 += kmid[j] * kmid[j];
    double q = c_p * km2;
    if (q > 1.0 - 1e-7) q = 1.0 - 1e-7;
    double denom = 1.0 + sqrt(1.0 - q);
    for (size_t j = 0; j < D; j++) xmid[j] = kmid[j] / denom;
    wubu_log_map_zero(c_p, xmid, xp, D);
    for (size_t j = 0; j < D; j++) pvec_out[j] = (float)xp[j];
}

static void patch_embed_grad_accum(const WuBuModel *m, const uint8_t *toks,
                                   size_t p, uint8_t prev_before,
                                   const double *dein, double *grad_accum);

/* Pooled tangent-space inner encoder (used for entropy-driven dynamic patches):
 * pool all patch bytes (embeddings + hashed n-grams + positional) into a single
 * mean, project once with w_in, then lift into the Poincare ball latent. This
 * keeps the local encoder at O(D^2) per patch instead of per byte. */
static void patch_inner_encode_pooled(const WuBuModel *m,
                                      const uint8_t *toks, size_t len,
                                      uint8_t prev_before,
                                      double *work, float *pvec_out)
{
    const size_t D = m->cfg.d_model;
    const bool euc = (m->cfg.euclidean_mode != 0u);
    const bool emb_norm = (m->cfg.emb_unit_norm != 0u);
    const bool bigr = (m->cfg.bigram_emb != 0u && m->off_bigram_emb != SIZE_MAX);
    const bool ngon = (m->cfg.ngram_buckets > 0u && m->off_ngram_emb != SIZE_MAX);
    const float *w_in = m->params + m->off_patch_enc_w_in;
    const float *epos = m->params + m->off_patch_enc_pos;
    const float *bigr_w = bigr ? (m->params + m->off_bigram_emb) : NULL;

    double *acc  = work;
    double *ein  = work + D;
    double *u    = work + 2u * D;
    double *mean = work + 3u * D;

    for (size_t j = 0; j < D; j++) acc[j] = 0.0;
    for (size_t p = 0; p < len; p++) {
        const uint8_t tok = toks[p];
        float et_map[D], halo_map[D];
        const float *et = wubu_emb_row_view(m, (size_t)tok, et_map, D);
        const float *ep = epos + p * D;
        double invn = 1.0;
        if (emb_norm) {
            double ss = 0.0;
            for (size_t j = 0; j < D; j++) ss += (double)et[j] * (double)et[j];
            invn = 1.0 / sqrt(ss + 1e-8);
        }
        const uint32_t prev = (p > 0u) ? (uint32_t)toks[p - 1u]
                                       : (uint32_t)prev_before;
        const uint32_t hsh = ((prev * 131u) ^ (uint32_t)tok) & 1023u;
        const float *bb = bigr ? (bigr_w + (size_t)hsh * D) : NULL;
        const float *halo_e = (m->cfg.patch_halo != 0u && p == 0u)
            ? wubu_emb_row_view(m, (size_t)prev_before, halo_map, D) : NULL;
        for (size_t j = 0; j < D; j++) {
            ein[j] = (double)et[j] * invn + (bb ? (double)bb[j] : 0.0) +
                     (double)ep[j] +
                     (halo_e ? 0.25 * (double)halo_e[j] : 0.0);
        }
        if (ngon) {
            const size_t wstart = (p >= 3u) ? (p - 3u) : 0u;
            size_t wlen = p + 1u - wstart;
            if (wlen > 4u) wlen = 4u;
            ngram_forward_add_f64(m, toks + wstart, wlen, ein);
        }
        for (size_t j = 0; j < D; j++) acc[j] += ein[j];
    }
    double inv = 1.0 / (double)(len ? len : 1u);
    for (size_t j = 0; j < D; j++) mean[j] = acc[j] * inv;
    for (size_t r = 0; r < D; r++) {
        const float *wr = w_in + r * D;
        double s = 0.0;
        for (size_t c = 0; c < D; c++) s += (double)wr[c] * mean[c];
        u[r] = s;
    }
    double c_p = 0.0;
    if (!euc) {
        c_p = effective_c_min_base(&m->cfg) +
              softplus_d((double)m->params[m->off_patch_enc_c_raw]);
    }
    double beta = (double)m->cfg.tangent_beta;
    double u2 = 0.0;
    for (size_t j = 0; j < D; j++) u2 += u[j] * u[j];
    double inv_s = 1.0 / sqrt(1.0 + c_p * beta * u2);
    for (size_t j = 0; j < D; j++) pvec_out[j] = (float)(u[j] * inv_s);
}

/* Matching backward for patch_inner_encode_pooled. */
static void patch_inner_backward_pooled(const WuBuModel *m,
                                        const uint8_t *toks, size_t len,
                                        uint8_t prev_before,
                                        const double *dp, double *work,
                                        double *grad_accum)
{
    const size_t D = m->cfg.d_model;
    const bool euc = (m->cfg.euclidean_mode != 0u);
    const bool emb_norm = (m->cfg.emb_unit_norm != 0u);
    const bool bigr = (m->cfg.bigram_emb != 0u && m->off_bigram_emb != SIZE_MAX);
    const bool ngon = (m->cfg.ngram_buckets > 0u && m->off_ngram_emb != SIZE_MAX);
    const float *w_in = m->params + m->off_patch_enc_w_in;
    const float *epos = m->params + m->off_patch_enc_pos;
    const float *bigr_w = bigr ? (m->params + m->off_bigram_emb) : NULL;

    double *acc  = work;
    double *ein  = work + D;
    double *u    = work + 2u * D;
    double *mean = work + 3u * D;
    double *du   = work + 4u * D;
    double *dein = work + 5u * D;

    for (size_t j = 0; j < D; j++) acc[j] = 0.0;
    for (size_t p = 0; p < len; p++) {
        const uint8_t tok = toks[p];
        float et_map[D], halo_map[D];
        const float *et = wubu_emb_row_view(m, (size_t)tok, et_map, D);
        const float *ep = epos + p * D;
        double invn = 1.0;
        if (emb_norm) {
            double ss = 0.0;
            for (size_t j = 0; j < D; j++) ss += (double)et[j] * (double)et[j];
            invn = 1.0 / sqrt(ss + 1e-8);
        }
        const uint32_t prev = (p > 0u) ? (uint32_t)toks[p - 1u]
                                       : (uint32_t)prev_before;
        const uint32_t hsh = ((prev * 131u) ^ (uint32_t)tok) & 1023u;
        const float *bb = bigr ? (bigr_w + (size_t)hsh * D) : NULL;
        const float *halo_e = (m->cfg.patch_halo != 0u && p == 0u)
            ? wubu_emb_row_view(m, (size_t)prev_before, halo_map, D) : NULL;
        for (size_t j = 0; j < D; j++) {
            ein[j] = (double)et[j] * invn + (bb ? (double)bb[j] : 0.0) +
                     (double)ep[j] +
                     (halo_e ? 0.25 * (double)halo_e[j] : 0.0);
        }
        if (ngon) {
            const size_t wstart = (p >= 3u) ? (p - 3u) : 0u;
            size_t wlen = p + 1u - wstart;
            if (wlen > 4u) wlen = 4u;
            ngram_forward_add_f64(m, toks + wstart, wlen, ein);
        }
        for (size_t j = 0; j < D; j++) acc[j] += ein[j];
    }
    double inv = 1.0 / (double)(len ? len : 1u);
    for (size_t j = 0; j < D; j++) mean[j] = acc[j] * inv;
    for (size_t r = 0; r < D; r++) {
        const float *wr = w_in + r * D;
        double s = 0.0;
        for (size_t c = 0; c < D; c++) s += (double)wr[c] * mean[c];
        u[r] = s;
    }
    double c_p = 0.0, c_raw = 0.0, sig_c = 0.0;
    if (!euc) {
        c_raw = (double)m->params[m->off_patch_enc_c_raw];
        c_p = effective_c_min_base(&m->cfg) + softplus_d(c_raw);
        sig_c = sigmoid_d(c_raw);
    }
    double beta = (double)m->cfg.tangent_beta;
    double u2 = 0.0, dot = 0.0;
    for (size_t j = 0; j < D; j++) {
        u2 += u[j] * u[j];
        dot += u[j] * dp[j];
    }
    double s = sqrt(1.0 + c_p * beta * u2);
    double inv_s3 = 1.0 / (s * s * s);
    for (size_t j = 0; j < D; j++) {
        du[j] = dp[j] / s - c_p * beta * dot * u[j] * inv_s3;
    }
    if (!euc) {
        double dcp = 0.0;
        for (size_t j = 0; j < D; j++) {
            dcp += dp[j] * (-0.5 * beta * u2 * u[j] * inv_s3);
        }
        grad_accum[m->off_patch_enc_c_raw] += dcp * sig_c;
    }
    for (size_t r = 0; r < D; r++) {
        double *gw = grad_accum + m->off_patch_enc_w_in + r * D;
        for (size_t c = 0; c < D; c++) gw[c] += du[r] * mean[c];
    }
    for (size_t c = 0; c < D; c++) {
        double s2 = 0.0;
        for (size_t r = 0; r < D; r++) {
            s2 += (double)w_in[r * D + c] * du[r];
        }
        dein[c] = s2 * inv;
    }
    for (size_t p = 0; p < len; p++) {
        patch_embed_grad_accum(m, toks, p, prev_before, dein, grad_accum);
    }
}

/* Accumulate inner-encoder embedding, positional, bigram grads for one byte. */
static void patch_embed_grad_accum(const WuBuModel *m, const uint8_t *toks, size_t p,
                                   uint8_t prev_before, const double *dein, double *grad_accum)
{
    const size_t D = m->cfg.d_model;
    const bool emb_norm = (m->cfg.emb_unit_norm != 0u);
    const bool bigr = (m->cfg.bigram_emb != 0u && m->off_bigram_emb != SIZE_MAX);
    const bool ngon = (m->cfg.ngram_buckets > 0u && m->off_ngram_emb != SIZE_MAX);
    const uint8_t tok = toks[p];
    if (m->cfg.patch_halo != 0u && p == 0u) {
        double dhalo[D];
        for (size_t j = 0; j < D; j++) dhalo[j] = 0.25 * dein[j];
        wubu_emb_grad_accum(m, (size_t)prev_before, NULL, dhalo, grad_accum, D);
    }
    double *gep = grad_accum + m->off_patch_enc_pos + p * D;
    for (size_t c = 0; c < D; c++) gep[c] += dein[c];
    if (bigr) {
        uint32_t prev = (p > 0u) ? (uint32_t)toks[p - 1u] : (uint32_t)prev_before;
        uint32_t hsh = ((prev * 131u) ^ (uint32_t)tok) & 1023u;
        double *gb = grad_accum + m->off_bigram_emb + (size_t)hsh * D;
        for (size_t c = 0; c < D; c++) gb[c] += dein[c];
    }
    if (ngon) {
        const size_t wstart = (p >= 3u) ? (p - 3u) : 0u;
        size_t wlen = p + 1u - wstart;
        if (wlen > 4u) wlen = 4u;
        ngram_backward_accum_f64_from_double(m, toks + wstart, wlen, dein, grad_accum);
    }
    if (emb_norm) {
        double de[D];
        const float *e = m->params + m->off_emb + (size_t)tok * D;
        double ss = 0.0, dot = 0.0;
        for (size_t c = 0; c < D; c++) ss += (double)e[c] * (double)e[c];
        double n = sqrt(ss + 1e-8);
        for (size_t c = 0; c < D; c++) dot += dein[c] * ((double)e[c] / n);
        for (size_t c = 0; c < D; c++) de[c] = (dein[c] - dot * ((double)e[c] / n)) / n;
        wubu_emb_grad_accum(m, (size_t)tok, NULL, de, grad_accum, D);
    } else {
        wubu_emb_grad_accum(m, (size_t)tok, NULL, dein, grad_accum, D);
    }
}

/* Analytical backward through the inner byte sub-ball encoder for one patch. */
static void patch_inner_backward(const WuBuModel *m,
                                 const uint8_t *toks, size_t len, uint8_t prev_before,
                                 const double *dp, double *work,
                                 double *grad_accum)
{
    const size_t D = m->cfg.d_model;
    const bool euc = (m->cfg.euclidean_mode != 0u);
    const bool attn_pool = (m->cfg.patch_attn_pool != 0u && m->off_patch_pool_w != SIZE_MAX);
    const bool bigr = (m->cfg.bigram_emb != 0u && m->off_bigram_emb != SIZE_MAX);
    const bool ngon = (m->cfg.ngram_buckets > 0u && m->off_ngram_emb != SIZE_MAX);
    const float *w_in = m->params + m->off_patch_enc_w_in;
    const float *epos = m->params + m->off_patch_enc_pos;
    const float *bigr_w = bigr ? (m->params + m->off_bigram_emb) : NULL;
    const float *pool_w = attn_pool ? (m->params + m->off_patch_pool_w) : NULL;
    const double beta = (double)m->cfg.tangent_beta;

    double *u_p    = work;
    double *xp_p   = work + (size_t)len * D;
    double *ueff_p = work + 2 * (size_t)len * D;
    double *ein_p  = work + 3 * (size_t)len * D;
    double *tmp    = work + 4 * (size_t)len * D;

    double *acc   = tmp;
    double *kmid  = tmp + D;
    double *xmid  = tmp + 2 * D;
    double *dk    = tmp + 3 * D;
    double *dxm   = tmp + 4 * D;
    double *dueff = tmp + 5 * D;
    double *du    = tmp + 6 * D;
    double *dein  = tmp + 7 * D;

    for (size_t j = 0; j < D; j++) acc[j] = 0.0;
    double gsum = 0.0;

    double c_p = 0.0, sig_c = 0.0;
    if (!euc) {
        double c_raw = (double)m->params[m->off_patch_enc_c_raw];
        c_p = effective_c_min_base(&m->cfg) + softplus_d(c_raw);
        sig_c = sigmoid_d(c_raw);
    }

    for (size_t p = 0; p < len; p++) {
        double *u    = u_p + p * D;
        double *xp   = xp_p + p * D;
        double *ueff = ueff_p + p * D;
        double *ein  = ein_p + p * D;
        const uint8_t tok = toks[p];
        float et_map[D], halo_map[D];
        const float *et = wubu_emb_row_view(m, (size_t)tok, et_map, D);
        const float *ep = epos + p * D;
        double invn = 1.0;
        if (m->cfg.emb_unit_norm != 0u) {
            double ss = 0.0;
            for (size_t j = 0; j < D; j++) ss += (double)et[j] * (double)et[j];
            invn = 1.0 / sqrt(ss + 1e-8);
        }
        const uint32_t prev = (p > 0u) ? (uint32_t)toks[p - 1u] : (uint32_t)prev_before;
        const uint32_t hsh = ((prev * 131u) ^ (uint32_t)tok) & 1023u;
        const float *bb = bigr ? (bigr_w + (size_t)hsh * D) : NULL;
        const float *halo_e = (m->cfg.patch_halo != 0u && p == 0u)
            ? wubu_emb_row_view(m, (size_t)prev_before, halo_map, D) : NULL;
        for (size_t j = 0; j < D; j++)
            ein[j] = (double)et[j] * invn + (bb ? (double)bb[j] : 0.0) + (double)ep[j]
                   + (halo_e ? 0.25 * (double)halo_e[j] : 0.0);
        if (ngon) {
            const size_t wstart = (p >= 3u) ? (p - 3u) : 0u;
            size_t wlen = p + 1u - wstart;
            if (wlen > 4u) wlen = 4u;
            ngram_forward_add_f64(m, toks + wstart, wlen, ein);
        }
        for (size_t r = 0; r < D; r++) {
            const float *wr = w_in + r * D;
            double s = 0.0;
            for (size_t c = 0; c < D; c++) s += (double)wr[c] * ein[c];
            u[r] = s;
        }
        if (euc) {
            for (size_t j = 0; j < D; j++) acc[j] += u[j];
        } else {
            double u2 = 0.0;
            for (size_t j = 0; j < D; j++) u2 += u[j] * u[j];
            double inv_us = 1.0 / sqrt(1.0 + c_p * beta * u2);
            for (size_t j = 0; j < D; j++) ueff[j] = u[j] * inv_us;
            wubu_exp_map_zero(c_p, ueff, xp, D);
            double xp2 = 0.0;
            for (size_t j = 0; j < D; j++) xp2 += xp[j] * xp[j];
            double r2 = c_p * xp2;
            if (r2 > 1.0 - 1e-7) r2 = 1.0 - 1e-7;
            gsum += (1.0 + r2) / (1.0 - r2);
            double gsc = 2.0 / (1.0 - r2);
            for (size_t j = 0; j < D; j++) acc[j] += gsc * xp[j];
        }
    }

    if (attn_pool) {
        double hpool[len * D];
        double sc[len ? len : 1u];
        double wq[len ? len : 1u];
        double dwv[len ? len : 1u];
        double dsc[len ? len : 1u];
        double mx = -1e30;
        for (size_t p = 0; p < len; p++) {
            double s = 0.0;
            for (size_t j = 0; j < D; j++) {
                double h = euc ? u_p[p * D + j] : ueff_p[p * D + j];
                hpool[p * D + j] = h;
                s += (double)pool_w[j] * h;
            }
            sc[p] = s;
            if (s > mx) mx = s;
        }
        double sw = 0.0;
        for (size_t p = 0; p < len; p++) { wq[p] = exp(sc[p] - mx); sw += wq[p]; }
        for (size_t p = 0; p < len; p++) wq[p] /= sw;
        for (size_t p = 0; p < len; p++) {
            double dwp = 0.0;
            for (size_t j = 0; j < D; j++) dwp += dp[j] * hpool[p * D + j];
            dwv[p] = dwp;
        }
        double dotw = 0.0;
        for (size_t p = 0; p < len; p++) dotw += wq[p] * dwv[p];
        for (size_t p = 0; p < len; p++) dsc[p] = wq[p] * (dwv[p] - dotw);
        double *gpw = grad_accum + m->off_patch_pool_w;
        for (size_t j = 0; j < D; j++) {
            double accg = 0.0;
            for (size_t p = 0; p < len; p++) accg += dsc[p] * hpool[p * D + j];
            gpw[j] += accg;
        }
        double dc_acc = 0.0;
        for (size_t p = 0; p < len; p++) {
            double du[D], dhp[D];
            for (size_t j = 0; j < D; j++)
                dhp[j] = wq[p] * dp[j] + dsc[p] * (double)pool_w[j];
            if (!euc) {
                double *u = u_p + p * D;
                double u2 = 0.0;
                for (size_t j = 0; j < D; j++) u2 += u[j] * u[j];
                double inv_us = 1.0 / sqrt(1.0 + c_p * beta * u2);
                double inv3 = inv_us * inv_us * inv_us;
                double dot_ue = 0.0;
                for (size_t j = 0; j < D; j++) dot_ue += dhp[j] * u[j];
                dc_acc += -0.5 * beta * u2 * inv3 * dot_ue;
                for (size_t j = 0; j < D; j++)
                    du[j] = inv_us * dhp[j] - c_p * beta * inv3 * dot_ue * u[j];
            } else {
                for (size_t j = 0; j < D; j++) du[j] = dhp[j];
            }
            double *ein = ein_p + p * D;
            for (size_t r = 0; r < D; r++) {
                double dur = du[r];
                double *gwr = grad_accum + m->off_patch_enc_w_in + r * D;
                for (size_t c = 0; c < D; c++) gwr[c] += dur * ein[c];
            }
            double dein[D];
            memset(dein, 0, D * sizeof(double));
            for (size_t c = 0; c < D; c++) {
                double s = 0.0;
                for (size_t r = 0; r < D; r++) s += (double)w_in[r * D + c] * du[r];
                dein[c] = s;
            }
            patch_embed_grad_accum(m, toks, p, prev_before, dein, grad_accum);
        }
        if (!euc) grad_accum[m->off_patch_enc_c_raw] += dc_acc * sig_c;
        return;
    }

    if (euc) {
        double inv = 1.0 / (double)(len ? len : 1u);
        for (size_t p = 0; p < len; p++) {
            double *ein = ein_p + p * D;
            for (size_t j = 0; j < D; j++) du[j] = dp[j] * inv;
            for (size_t r = 0; r < D; r++) {
                double dur = du[r];
                double *gwr = grad_accum + m->off_patch_enc_w_in + r * D;
                for (size_t c = 0; c < D; c++) gwr[c] += dur * ein[c];
            }
            for (size_t c = 0; c < D; c++) {
                double s = 0.0;
                for (size_t r = 0; r < D; r++) s += (double)w_in[r * D + c] * du[r];
                dein[c] = s;
            }
            patch_embed_grad_accum(m, toks, p, prev_before, dein, grad_accum);
        }
        return;
    }

    double inv_g = 1.0 / gsum;
    double km2 = 0.0;
    for (size_t j = 0; j < D; j++) {
        kmid[j] = acc[j] * inv_g;
        km2 += kmid[j] * kmid[j];
    }
    double q = c_p * km2;
    if (q > 1.0 - 1e-7) q = 1.0 - 1e-7;
    double s = sqrt(1.0 - q);
    double f = 1.0 + s;
    for (size_t j = 0; j < D; j++) xmid[j] = kmid[j] / f;

    double dc_total = 0.0;
    wubu_log_map_zero_bwd(c_p, xmid, dp, dxm, &dc_total, D);

    double dot_xm_km = 0.0;
    for (size_t j = 0; j < D; j++) dot_xm_km += dxm[j] * kmid[j];
    double kcoef = c_p * dot_xm_km / (s * f * f);
    for (size_t j = 0; j < D; j++) dk[j] = dxm[j] / f + kcoef * kmid[j];
    dc_total += dot_xm_km * km2 / (2.0 * s * f * f);

    double dG = 0.0;
    for (size_t j = 0; j < D; j++) dG -= kmid[j] * dk[j] * inv_g;

    for (size_t p = 0; p < len; p++) {
        double *u    = u_p + p * D;
        double *xp   = xp_p + p * D;
        double *ueff = ueff_p + p * D;
        double *ein  = ein_p + p * D;
        double xp2 = 0.0;
        for (size_t j = 0; j < D; j++) xp2 += xp[j] * xp[j];
        double r2 = c_p * xp2;
        if (r2 > 1.0 - 1e-7) r2 = 1.0 - 1e-7;
        double A = 1.0 - r2;
        double t = 0.0;
        for (size_t j = 0; j < D; j++) t += xp[j] * dk[j] * inv_g;
        double coeff_x = 4.0 * c_p / (A * A) * (2.0 * t + dG);
        for (size_t j = 0; j < D; j++) dxm[j] = (2.0 / A) * (dk[j] * inv_g) + coeff_x * xp[j];
        dc_total += (2.0 / (A * A)) * (t + dG) * xp2;

        double dc_exp = 0.0;
        wubu_exp_map_zero_bwd(c_p, ueff, dxm, dueff, &dc_exp, D);
        dc_total += dc_exp;

        double u2 = 0.0;
        for (size_t j = 0; j < D; j++) u2 += u[j] * u[j];
        double inv_us = 1.0 / sqrt(1.0 + c_p * beta * u2);
        double inv3 = inv_us * inv_us * inv_us;
        double dot_ue = 0.0;
        for (size_t j = 0; j < D; j++) dot_ue += dueff[j] * u[j];
        dc_total += -0.5 * beta * u2 * inv3 * dot_ue;
        for (size_t j = 0; j < D; j++)
            du[j] = inv_us * dueff[j] - c_p * beta * inv3 * dot_ue * u[j];

        for (size_t r = 0; r < D; r++) {
            double dur = du[r];
            double *gwr = grad_accum + m->off_patch_enc_w_in + r * D;
            for (size_t c = 0; c < D; c++) gwr[c] += dur * ein[c];
        }
        for (size_t c = 0; c < D; c++) {
            double accw = 0.0;
            for (size_t r = 0; r < D; r++) accw += (double)w_in[r * D + c] * du[r];
            dein[c] = accw;
        }
        patch_embed_grad_accum(m, toks, p, prev_before, dein, grad_accum);
    }
    grad_accum[m->off_patch_enc_c_raw] += dc_total * sig_c;
}

static void matvec_f32(const float *W, const float *x, float *y, size_t rows, size_t cols);


/* ---------------- Gated DeltaNet-2 associative hyperbolic memory ---------------- */
/* Exact Householder-contracted Gated Delta Rule (double-precision recurrence):
 *   p_t = S_{t-1} k_t
 *   e_t = v_t - alpha_t p_t
 *   S_t = alpha_t S_{t-1} + beta_t e_t k_t^T
 *       = alpha_t S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
 *   o_t = S_t q_t
 * Single-token, single-head step. If state_prev == state_out the update is in-place safe. */
static void delta_head_step(const float *wk_h, const float *wq_h, const float *wv_h,
                            const float *wa_h, double ba_h,
                            const float *wb_h, double bb_h,
                            const float *xc, size_t D, size_t R,
                            float state_clip,
                            float slow_decay, float slow_mix, float surprise_gain,
                            const float *state_prev, float *state_out,
                            float *slow_state_io,
                            float *o_out,
                            float *kraw_out, float *qraw_out, float *v_out,
                            float *alpha_out, float *beta_out)
{
    const double eps = 1e-6;
    double kraw[WUBU_DELTA_MAX_R], qraw[WUBU_DELTA_MAX_R], v[WUBU_DELTA_MAX_R];
    double k[WUBU_DELTA_MAX_R], q[WUBU_DELTA_MAX_R], e[WUBU_DELTA_MAX_R];

    for (size_t r = 0; r < R; r++) {
        const float *rk = wk_h + r * D;
        const float *rq = wq_h + r * D;
        const float *rv = wv_h + r * D;
        double ak = 0.0, aq = 0.0, av = 0.0;
        size_t j = 0;
#if defined(__AVX2__) && defined(__FMA__)
        __m256 vk = _mm256_setzero_ps(), vq = _mm256_setzero_ps(), vv = _mm256_setzero_ps();
        for (; j + 8u <= D; j += 8u) {
            __m256 vx = _mm256_loadu_ps(xc + j);
            vk = _mm256_fmadd_ps(_mm256_loadu_ps(rk + j), vx, vk);
            vq = _mm256_fmadd_ps(_mm256_loadu_ps(rq + j), vx, vq);
            vv = _mm256_fmadd_ps(_mm256_loadu_ps(rv + j), vx, vv);
        }
        ak = (double)wubu_hsum256_ps(vk);
        aq = (double)wubu_hsum256_ps(vq);
        av = (double)wubu_hsum256_ps(vv);
#endif
        for (; j < D; j++) {
            double xj = (double)xc[j];
            ak += (double)rk[j] * xj;
            aq += (double)rq[j] * xj;
            av += (double)rv[j] * xj;
        }
        kraw[r] = ak;
        qraw[r] = aq;
        v[r]    = av;
    }
    double nk = eps, nq = eps;
    for (size_t r = 0; r < R; r++) {
        nk += kraw[r] * kraw[r];
        nq += qraw[r] * qraw[r];
    }
    double rk_n = 1.0 / sqrt(nk), rq_n = 1.0 / sqrt(nq);
    for (size_t r = 0; r < R; r++) {
        k[r] = kraw[r] * rk_n;
        q[r] = qraw[r] * rq_n;
    }
    double za = ba_h, zb = bb_h;
    {
        size_t j = 0;
#if defined(__AVX2__) && defined(__FMA__)
        __m256 va = _mm256_setzero_ps(), vb = _mm256_setzero_ps();
        for (; j + 8u <= D; j += 8u) {
            __m256 vx = _mm256_loadu_ps(xc + j);
            va = _mm256_fmadd_ps(_mm256_loadu_ps(wa_h + j), vx, va);
            vb = _mm256_fmadd_ps(_mm256_loadu_ps(wb_h + j), vx, vb);
        }
        za += (double)wubu_hsum256_ps(va);
        zb += (double)wubu_hsum256_ps(vb);
#endif
        for (; j < D; j++) {
            double xj = (double)xc[j];
            za += (double)wa_h[j] * xj;
            zb += (double)wb_h[j] * xj;
        }
    }
    double alpha = sigmoid_d(za);
    double beta  = sigmoid_d(zb);

    for (size_t i = 0; i < R; i++) {
        double pi = 0.0;
        if (state_prev) {
            for (size_t j = 0; j < R; j++) pi += (double)state_prev[i * R + j] * k[j];
        }
        e[i] = v[i] - alpha * pi;
    }
    double beta_eff = beta;
    if (surprise_gain > 0.0f) {
        double ms_e = 0.0;
        for (size_t i = 0; i < R; i++) ms_e += e[i] * e[i];
        ms_e /= (double)R;
        beta_eff = beta * sigmoid_d((double)surprise_gain * (ms_e - 1.0));
    }
    double snorm2 = 0.0;
    for (size_t i = 0; i < R; i++) {
        for (size_t j = 0; j < R; j++) {
            double prev = state_prev ? (double)state_prev[i * R + j] : 0.0;
            double val  = alpha * prev + beta_eff * e[i] * k[j];
            state_out[i * R + j] = (float)val;
            snorm2 += val * val;
        }
    }
    if (state_clip > 0.0f && snorm2 > (double)state_clip * (double)state_clip) {
        float sc = (float)((double)state_clip / sqrt(snorm2));
        for (size_t idx = 0; idx < R * R; idx++) state_out[idx] *= sc;
    }
    if (slow_mix > 0.0f && slow_state_io) {
        double gam = (double)slow_decay;
        if (gam < 0.0) gam = 0.0;
        if (gam > 0.9999) gam = 0.9999;
        double mix = (double)slow_mix;
        if (mix > 1.0) mix = 1.0;
        for (size_t idx = 0; idx < R * R; idx++) {
            slow_state_io[idx] = (float)(gam * (double)slow_state_io[idx] + (1.0 - gam) * (double)state_out[idx]);
        }
        for (size_t i = 0; i < R; i++) {
            double acc = 0.0;
            for (size_t j = 0; j < R; j++) {
                double sblend = (1.0 - mix) * (double)state_out[i * R + j] + mix * (double)slow_state_io[i * R + j];
                acc += sblend * q[j];
            }
            o_out[i] = (float)acc;
        }
    } else {
        for (size_t i = 0; i < R; i++) {
            double acc = 0.0;
            for (size_t j = 0; j < R; j++) acc += (double)state_out[i * R + j] * q[j];
            o_out[i] = (float)acc;
        }
    }
    if (kraw_out)  for (size_t r = 0; r < R; r++) kraw_out[r]  = (float)kraw[r];
    if (qraw_out)  for (size_t r = 0; r < R; r++) qraw_out[r]  = (float)qraw[r];
    if (v_out)     for (size_t r = 0; r < R; r++) v_out[r]     = (float)v[r];
    if (alpha_out) *alpha_out = (float)alpha;
    if (beta_out)  *beta_out  = (float)beta;
}

/* Batched Tiled-GEMM + AVX2+FMA Register-Resident DeltaNet-2 Forward (W2500-1402, W2500-1279, W2500-1255, W2500-1276) */
/* Wave 4B: BitNet-1.58b absmean ternary quantization of a float matrix (W2500-0303, W2500-0306) */
static void wubu_ternary_quantize_mat_f32(const float *W, float *Wq, size_t rows, size_t cols)
{
    int8_t stack_trits[512];
    int8_t *trits = (cols <= 512u) ? stack_trits : (int8_t *)malloc(cols * sizeof(int8_t));
    if (!trits) { memcpy(Wq, W, rows * cols * sizeof(float)); return; }
    for (size_t r = 0; r < rows; r++) {
        float g = wubu_ternary_quantize_row(W + r * cols, cols, trits);
        float *dst = Wq + r * cols;
        for (size_t c = 0; c < cols; c++) dst[c] = (float)trits[c] * g;
    }
    if (trits != stack_trits) free(trits);
}

/* Wave 4B: Sparse top-K shell/head routing weights via masked softmax (W2500-0156) */
static void wubu_shell_topk_weights(const float *logits, size_t H, size_t K, double *out_w)
{
    uint8_t active[H];
    memset(active, 0, H);
    if (K == 0u || K >= H) {
        for (size_t h = 0; h < H; h++) out_w[h] = 1.0;
        return;
    }
    for (size_t k = 0; k < K; k++) {
        size_t best = 0u;
        float best_v = -1e30f;
        for (size_t h = 0; h < H; h++) {
            if (!active[h] && logits[h] > best_v) {
                best_v = logits[h];
                best = h;
            }
        }
        active[best] = 1u;
    }
    double mx = -1e30;
    for (size_t h = 0; h < H; h++) if (active[h] && (double)logits[h] > mx) mx = (double)logits[h];
    double sum = 0.0;
    for (size_t h = 0; h < H; h++) {
        if (active[h]) { out_w[h] = exp((double)logits[h] - mx); sum += out_w[h]; }
        else out_w[h] = 0.0;
    }
    double scale = (double)H / (sum > 1e-12 ? sum : 1.0);
    for (size_t h = 0; h < H; h++) out_w[h] *= scale;
}

static void delta_block_forward(const WuBuModel *m, size_t layer,
                                const float *xc, size_t T,
                                const uint8_t *reset_mask,
                                float *kraw_all, float *qraw_all, float *v_all,
                                float *alpha_all, float *beta_all,
                                float *state_all,
                                float *o_concat, float *out_l,
                                const WuBuTileConfig *tcfg)
{
    const size_t D  = m->cfg.d_model;
    const size_t H  = m->cfg.n_heads;
    const size_t R  = effective_delta_rank(&m->cfg);
    const size_t DR = H * R;
    const double eps = 1e-6;
    const float state_clip    = m->cfg.delta_state_clip;
    const float slow_decay    = m->cfg.delta_slow_decay;
    const float slow_mix      = m->cfg.delta_slow_mix;
    const float surprise_gain = m->cfg.delta_surprise_gate;
    const float integral_mix  = m->cfg.delta_integral_mix;
    const bool use_slow       = (slow_mix > 0.0f);
    const bool use_surprise   = (surprise_gain > 0.0f);
    const bool use_integral   = (integral_mix > 0.0f);
    const bool use_decoupled  = (m->cfg.delta_decoupled_gates != 0u && m->lo_delta_be != SIZE_MAX);
    const bool use_dec_scale  = (m->cfg.delta_decay_write_scale != 0u);
    const float *be_bias      = use_decoupled ? (m->params + m->off_layers + layer * m->layer_stride + m->lo_delta_be) : NULL;

    const float *lp = m->params + m->off_layers + layer * m->layer_stride;
    const float *wk = lp + m->lo_delta_wk;
    const float *wq = lp + m->lo_delta_wq;
    const float *wv = lp + m->lo_delta_wv;
    const float *wa = lp + m->lo_delta_wa;
    const float *ba = lp + m->lo_delta_ba;
    const float *wb = lp + m->lo_delta_wb;
    const float *bb = lp + m->lo_delta_bb;
    const float *wo = lp + m->lo_delta_wo;

    /* 1. Batched AVX-512F / AVX2 tiled GEMMs for all 5 input projections across T */
    wubu_model_gemm(T, DR, D, xc, false, wk, true, kraw_all,  false, tcfg, NULL);
    wubu_model_gemm(T, DR, D, xc, false, wq, true, qraw_all,  false, tcfg, NULL);
    wubu_model_gemm(T, DR, D, xc, false, wv, true, v_all,     false, tcfg, NULL);
    wubu_model_gemm(T, H,  D, xc, false, wa, true, alpha_all, false, tcfg, NULL);
    wubu_model_gemm(T, H,  D, xc, false, wb, true, beta_all,  false, tcfg, NULL);

    /* 2. Per-head recurrence (outer h, inner t so S stays register/L1-resident) */
    for (size_t h = 0; h < H; h++) {
        const float bah = ba[h];
        const float bbh = bb[h];
#if defined(__AVX2__) && defined(__FMA__)
        if (R == 8u && !use_slow && !use_surprise && !use_integral && !use_decoupled && !use_dec_scale) {
            __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
            __m256 s4 = _mm256_setzero_ps(), s5 = _mm256_setzero_ps();
            __m256 s6 = _mm256_setzero_ps(), s7 = _mm256_setzero_ps();
            const float clip2 = state_clip * state_clip;
            for (size_t t = 0; t < T; t++) {
                if (reset_mask && reset_mask[t]) {
                    s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = _mm256_setzero_ps();
                }
                const float *kr = kraw_all + t * DR + h * 8u;
                const float *qr = qraw_all + t * DR + h * 8u;
                const float *vt = v_all    + t * DR + h * 8u;
                __m256 vkr = _mm256_loadu_ps(kr);
                __m256 vqr = _mm256_loadu_ps(qr);
                float nk = (float)eps + wubu_hsum256_ps(_mm256_mul_ps(vkr, vkr));
                float nq = (float)eps + wubu_hsum256_ps(_mm256_mul_ps(vqr, vqr));
                __m256 vk = _mm256_mul_ps(vkr, _mm256_set1_ps(1.0f / sqrtf(nk)));
                __m256 vq = _mm256_mul_ps(vqr, _mm256_set1_ps(1.0f / sqrtf(nq)));

                float alpha = sigmoid_f(alpha_all[t * H + h] + bah);
                float beta  = sigmoid_f(beta_all[t * H + h]  + bbh);
                alpha_all[t * H + h] = alpha;
                beta_all[t * H + h]  = beta;
                __m256 va = _mm256_set1_ps(alpha);

                float e0 = vt[0] - alpha * wubu_hsum256_ps(_mm256_mul_ps(s0, vk));
                float e1 = vt[1] - alpha * wubu_hsum256_ps(_mm256_mul_ps(s1, vk));
                float e2 = vt[2] - alpha * wubu_hsum256_ps(_mm256_mul_ps(s2, vk));
                float e3 = vt[3] - alpha * wubu_hsum256_ps(_mm256_mul_ps(s3, vk));
                float e4 = vt[4] - alpha * wubu_hsum256_ps(_mm256_mul_ps(s4, vk));
                float e5 = vt[5] - alpha * wubu_hsum256_ps(_mm256_mul_ps(s5, vk));
                float e6 = vt[6] - alpha * wubu_hsum256_ps(_mm256_mul_ps(s6, vk));
                float e7 = vt[7] - alpha * wubu_hsum256_ps(_mm256_mul_ps(s7, vk));

                s0 = _mm256_fmadd_ps(_mm256_set1_ps(beta * e0), vk, _mm256_mul_ps(va, s0));
                s1 = _mm256_fmadd_ps(_mm256_set1_ps(beta * e1), vk, _mm256_mul_ps(va, s1));
                s2 = _mm256_fmadd_ps(_mm256_set1_ps(beta * e2), vk, _mm256_mul_ps(va, s2));
                s3 = _mm256_fmadd_ps(_mm256_set1_ps(beta * e3), vk, _mm256_mul_ps(va, s3));
                s4 = _mm256_fmadd_ps(_mm256_set1_ps(beta * e4), vk, _mm256_mul_ps(va, s4));
                s5 = _mm256_fmadd_ps(_mm256_set1_ps(beta * e5), vk, _mm256_mul_ps(va, s5));
                s6 = _mm256_fmadd_ps(_mm256_set1_ps(beta * e6), vk, _mm256_mul_ps(va, s6));
                s7 = _mm256_fmadd_ps(_mm256_set1_ps(beta * e7), vk, _mm256_mul_ps(va, s7));

                if (state_clip > 0.0f) {
                    __m256 n2 = _mm256_fmadd_ps(s0, s0, _mm256_mul_ps(s1, s1));
                    n2 = _mm256_fmadd_ps(s2, s2, _mm256_fmadd_ps(s3, s3, n2));
                    n2 = _mm256_fmadd_ps(s4, s4, _mm256_fmadd_ps(s5, s5, n2));
                    n2 = _mm256_fmadd_ps(s6, s6, _mm256_fmadd_ps(s7, s7, n2));
                    float sn2 = wubu_hsum256_ps(n2);
                    if (sn2 > clip2) {
                        __m256 vsc = _mm256_set1_ps(state_clip / sqrtf(sn2));
                        s0 = _mm256_mul_ps(s0, vsc); s1 = _mm256_mul_ps(s1, vsc);
                        s2 = _mm256_mul_ps(s2, vsc); s3 = _mm256_mul_ps(s3, vsc);
                        s4 = _mm256_mul_ps(s4, vsc); s5 = _mm256_mul_ps(s5, vsc);
                        s6 = _mm256_mul_ps(s6, vsc); s7 = _mm256_mul_ps(s7, vsc);
                    }
                }

                float *so = state_all + (t * H + h) * 64u;
                _mm256_storeu_ps(so +  0u, s0); _mm256_storeu_ps(so +  8u, s1);
                _mm256_storeu_ps(so + 16u, s2); _mm256_storeu_ps(so + 24u, s3);
                _mm256_storeu_ps(so + 32u, s4); _mm256_storeu_ps(so + 40u, s5);
                _mm256_storeu_ps(so + 48u, s6); _mm256_storeu_ps(so + 56u, s7);

                float *oo = o_concat + t * DR + h * 8u;
                oo[0] = wubu_hsum256_ps(_mm256_mul_ps(s0, vq));
                oo[1] = wubu_hsum256_ps(_mm256_mul_ps(s1, vq));
                oo[2] = wubu_hsum256_ps(_mm256_mul_ps(s2, vq));
                oo[3] = wubu_hsum256_ps(_mm256_mul_ps(s3, vq));
                oo[4] = wubu_hsum256_ps(_mm256_mul_ps(s4, vq));
                oo[5] = wubu_hsum256_ps(_mm256_mul_ps(s5, vq));
                oo[6] = wubu_hsum256_ps(_mm256_mul_ps(s6, vq));
                oo[7] = wubu_hsum256_ps(_mm256_mul_ps(s7, vq));
            }
            continue;
        }
#endif
        double S[WUBU_DELTA_MAX_R * WUBU_DELTA_MAX_R];
        double S_slow[WUBU_DELTA_MAX_R * WUBU_DELTA_MAX_R];
        double S_int[WUBU_DELTA_MAX_R * WUBU_DELTA_MAX_R];
        memset(S, 0, sizeof(double) * R * R);
        memset(S_slow, 0, sizeof(double) * R * R);
        memset(S_int, 0, sizeof(double) * R * R);
        double int_steps = 0.0;
        const double erase_scale = use_decoupled ? sigmoid_d((double)be_bias[h]) : 1.0;
        double gam = (double)slow_decay;
        if (gam < 0.0) gam = 0.0;
        if (gam > 0.9999) gam = 0.9999;
        double mix = (double)slow_mix;
        if (mix > 1.0) mix = 1.0;

        for (size_t t = 0; t < T; t++) {
            if (reset_mask && reset_mask[t]) {
                memset(S, 0, sizeof(double) * R * R);
                if (use_slow) memset(S_slow, 0, sizeof(double) * R * R);
                if (use_integral) { memset(S_int, 0, sizeof(double) * R * R); int_steps = 0.0; }
            }
            const float *kr = kraw_all + t * DR + h * R;
            const float *qr = qraw_all + t * DR + h * R;
            const float *vt = v_all    + t * DR + h * R;
            double k[WUBU_DELTA_MAX_R], q[WUBU_DELTA_MAX_R], e[WUBU_DELTA_MAX_R];
            double nk = eps, nq = eps;
            for (size_t r = 0; r < R; r++) {
                nk += (double)kr[r] * (double)kr[r];
                nq += (double)qr[r] * (double)qr[r];
            }
            double rkn = 1.0 / sqrt(nk), rqn = 1.0 / sqrt(nq);
            for (size_t r = 0; r < R; r++) {
                k[r] = (double)kr[r] * rkn;
                q[r] = (double)qr[r] * rqn;
            }
            double alpha = sigmoid_d((double)alpha_all[t * H + h] + (double)bah);
            double beta  = sigmoid_d((double)beta_all[t * H + h]  + (double)bbh);
            alpha_all[t * H + h] = (float)alpha;
            beta_all[t * H + h]  = (float)beta;

            double k_n2 = 0.0;
            for (size_t j = 0; j < R; j++) k_n2 += k[j] * k[j];
            for (size_t i = 0; i < R; i++) {
                double pi = 0.0;
                for (size_t j = 0; j < R; j++) pi += S[i * R + j] * k[j];
                /* Decoupled erase gate (W2500-1258) */
                e[i] = (double)vt[i] - (alpha * erase_scale) * pi;
            }
            double beta_eff = beta;
            if (use_dec_scale) beta_eff *= (1.0 - alpha); /* Decay-regulated write scaling (W2500-1260) */
            if (use_surprise) {
                double ms_e = 0.0;
                for (size_t i = 0; i < R; i++) ms_e += e[i] * e[i];
                ms_e /= (double)R;
                beta_eff *= sigmoid_d((double)surprise_gain * (ms_e - 1.0));
            }
            /* Symmetric erasure direction safeguard: beta_eff * ||k||^2 <= 2 - 1e-3 (W2500-1259) */
            double max_be = (k_n2 > 1e-12) ? ((2.0 - 1e-3) / k_n2) : 2.0;
            if (beta_eff > max_be) beta_eff = max_be;
            double sn2 = 0.0;
            for (size_t i = 0; i < R; i++) {
                double be = beta_eff * e[i];
                for (size_t j = 0; j < R; j++) {
                    double vnew = alpha * S[i * R + j] + be * k[j];
                    S[i * R + j] = vnew;
                    sn2 += vnew * vnew;
                }
            }
            if (use_integral) {
                int_steps += 1.0;
                double inv_t = 1.0 / int_steps;
                for (size_t i = 0; i < R; i++) {
                    for (size_t j = 0; j < R; j++) {
                        S_int[i * R + j] += ((double)vt[i] * k[j] - S_int[i * R + j]) * inv_t;
                    }
                }
            }
            if (state_clip > 0.0f && sn2 > (double)state_clip * (double)state_clip) {
                double sc = (double)state_clip / sqrt(sn2);
                for (size_t idx = 0; idx < R * R; idx++) S[idx] *= sc;
            }
            float *so = state_all + (t * H + h) * R * R;
            for (size_t idx = 0; idx < R * R; idx++) so[idx] = (float)S[idx];
            if (use_slow) {
                for (size_t idx = 0; idx < R * R; idx++) {
                    S_slow[idx] = gam * S_slow[idx] + (1.0 - gam) * S[idx];
                }
            }
            float *oo = o_concat + t * DR + h * R;
            const double imix = use_integral ? (double)integral_mix : 0.0;
            for (size_t i = 0; i < R; i++) {
                double acc = 0.0;
                if (use_slow) {
                    for (size_t j = 0; j < R; j++) {
                        acc += ((1.0 - mix) * S[i * R + j] + mix * S_slow[i * R + j]) * q[j];
                    }
                } else {
                    for (size_t j = 0; j < R; j++) acc += S[i * R + j] * q[j];
                }
                if (use_integral) {
                    double iacc = 0.0;
                    for (size_t j = 0; j < R; j++) iacc += S_int[i * R + j] * q[j];
                    acc = (1.0 - imix) * acc + imix * iacc;
                }
                oo[i] = (float)acc;
            }
        }
    }

    /* 3. Batched output projection out_l = o_concat * W_o^T  (T x DR times D x DR^T -> T x D) */
    wubu_model_gemm(T, D, DR, o_concat, false, wo, true, out_l, false, tcfg, NULL);
}

/* Batched Tiled-GEMM + AVX-512F/AVX2 Register-Resident DeltaNet-2 Backward (Wave 3B: W2500-1251, W2500-1272, W2500-1458) */
static void delta_block_backward(const WuBuModel *m, size_t layer,
                                 const float *xc, const float *dout, size_t T,
                                 const uint8_t *reset_mask,
                                 const float *kraw_all, const float *qraw_all,
                                 const float *v_all, const float *alpha_all,
                                 const float *beta_all, const float *state_all,
                                 float *d_xc, double *glp,
                                 float *do_concat, const WuBuTileConfig *tcfg)
{
    const size_t D  = m->cfg.d_model;
    const size_t H  = m->cfg.n_heads;
    const size_t R  = effective_delta_rank(&m->cfg);
    const size_t DR = H * R;
    const double eps = 1e-6;
    const float state_clip    = m->cfg.delta_state_clip;
    const float slow_decay    = m->cfg.delta_slow_decay;
    const float slow_mix      = m->cfg.delta_slow_mix;
    const float surprise_gain = m->cfg.delta_surprise_gate;
    const bool use_slow       = (slow_mix > 0.0f);
    const bool use_surprise   = (surprise_gain > 0.0f);

    const float *lp = m->params + m->off_layers + layer * m->layer_stride;
    const float *wk = lp + m->lo_delta_wk;
    const float *wq = lp + m->lo_delta_wq;
    const float *wv = lp + m->lo_delta_wv;
    const float *wa = lp + m->lo_delta_wa;
    const float *wb = lp + m->lo_delta_wb;
    const float *wo = lp + m->lo_delta_wo;

    /* do_concat = dout * W_o  (T x D times D x DR -> T x DR) */
    wubu_model_gemm(T, DR, D, dout, false, wo, false, do_concat, false, tcfg, NULL);

    /* Thread-local scratch buffer to eliminate per-layer malloc/free on hot path */
    static _Thread_local _Alignas(64) float tls_delta_ws[131072];
    const size_t dw_max = (D * DR > H * D) ? (D * DR) : (H * D);
    const size_t slow_buf_n = use_slow ? (T * R * R) : 0u;
    const size_t ws_n = 4u * T * DR + 2u * T * H + dw_max + slow_buf_n;
    float *ws = (ws_n <= 131072u) ? tls_delta_ws : (float *)malloc(ws_n * sizeof(float));
    if (!ws) return;

    float *dkraw_all = ws;
    float *dqraw_all = dkraw_all + T * DR;
    float *dv_all    = dqraw_all + T * DR;
    float *o_all     = dv_all    + T * DR;
    float *dza_all   = o_all     + T * DR;
    float *dzb_all   = dza_all   + T * H;
    float *dw_buf    = dzb_all   + T * H;
    float *slow_hist = dw_buf    + dw_max;

    for (size_t h = 0; h < H; h++) {
        double gba_h = 0.0, gbb_h = 0.0;

#if defined(__AVX512F__)
        if (R == 8u && state_clip <= 0.0f && !use_slow && !use_surprise &&
            m->cfg.delta_integral_mix <= 0.0f && m->cfg.delta_decoupled_gates == 0u &&
            m->cfg.delta_decay_write_scale == 0u) {
            /* All 8 rows of double-precision G[8x8] stay in 8 ZMM registers for entire reverse T loop */
            __m512d g0 = _mm512_setzero_pd(), g1 = _mm512_setzero_pd();
            __m512d g2 = _mm512_setzero_pd(), g3 = _mm512_setzero_pd();
            __m512d g4 = _mm512_setzero_pd(), g5 = _mm512_setzero_pd();
            __m512d g6 = _mm512_setzero_pd(), g7 = _mm512_setzero_pd();

            for (size_t tt = T; tt-- > 0; ) {
                const size_t t = tt;
                const bool is_reset = (reset_mask && reset_mask[t]);
                const float *do_t   = do_concat + t * DR + h * 8u;
                const float *kraw_t = kraw_all  + t * DR + h * 8u;
                const float *qraw_t = qraw_all  + t * DR + h * 8u;
                const float *v_t    = v_all     + t * DR + h * 8u;
                const double alpha  = (double)alpha_all[t * H + h];
                const double beta   = (double)beta_all[t * H + h];
                const float *St     = state_all + (t * H + h) * 64u;
                const float *Sp     = (t > 0 && !is_reset) ? (state_all + ((t - 1) * H + h) * 64u) : NULL;

                __m512d vkraw = _mm512_cvtps_pd(_mm256_loadu_ps(kraw_t));
                __m512d vqraw = _mm512_cvtps_pd(_mm256_loadu_ps(qraw_t));
                double nk = eps + _mm512_reduce_add_pd(_mm512_mul_pd(vkraw, vkraw));
                double nq = eps + _mm512_reduce_add_pd(_mm512_mul_pd(vqraw, vqraw));
                double rk_n = 1.0 / sqrt(nk);
                double rq_n = 1.0 / sqrt(nq);
                __m512d vk = _mm512_mul_pd(vkraw, _mm512_set1_pd(rk_n));
                __m512d vq = _mm512_mul_pd(vqraw, _mm512_set1_pd(rq_n));

                /* o_t = S_t q_t, G += do_t q_t^T, dq = S_t^T do_t */
                float *ot_out = o_all + t * DR + h * 8u;
                __m512d vdq = _mm512_setzero_pd();
                #define WUBU_DBWD_ST(IDX, GR) do { \
                    __m512d st_ = _mm512_cvtps_pd(_mm256_loadu_ps(St + (IDX) * 8u)); \
                    double do_  = (double)do_t[(IDX)]; \
                    ot_out[(IDX)] = (float)_mm512_reduce_add_pd(_mm512_mul_pd(st_, vq)); \
                    (GR) = _mm512_fmadd_pd(_mm512_set1_pd(do_), vq, (GR)); \
                    vdq  = _mm512_fmadd_pd(_mm512_set1_pd(do_), st_, vdq); \
                } while (0)
                WUBU_DBWD_ST(0, g0); WUBU_DBWD_ST(1, g1);
                WUBU_DBWD_ST(2, g2); WUBU_DBWD_ST(3, g3);
                WUBU_DBWD_ST(4, g4); WUBU_DBWD_ST(5, g5);
                WUBU_DBWD_ST(6, g6); WUBU_DBWD_ST(7, g7);
                #undef WUBU_DBWD_ST

                double dalpha = 0.0, dbeta = 0.0;
                __m512d vdalpha = _mm512_setzero_pd();
                __m512d vdk     = _mm512_setzero_pd();
                __m512d valpha  = _mm512_set1_pd(alpha);
                float *dv_out   = dv_all + t * DR + h * 8u;

                #define WUBU_DBWD_ROW(IDX, GR) do { \
                    double pi_ = 0.0; \
                    __m512d sp_ = _mm512_setzero_pd(); \
                    if (Sp) { \
                        sp_ = _mm512_cvtps_pd(_mm256_loadu_ps(Sp + (IDX) * 8u)); \
                        pi_ = _mm512_reduce_add_pd(_mm512_mul_pd(sp_, vk)); \
                        vdalpha = _mm512_fmadd_pd((GR), sp_, vdalpha); \
                    } \
                    double ei_  = (double)v_t[(IDX)] - alpha * pi_; \
                    double hki_ = _mm512_reduce_add_pd(_mm512_mul_pd((GR), vk)); \
                    dbeta += ei_ * hki_; \
                    double dei_ = beta * hki_; \
                    double dpi_ = -alpha * dei_; \
                    dalpha -= dei_ * pi_; \
                    dv_out[(IDX)] = (float)dei_; \
                    vdk = _mm512_fmadd_pd(_mm512_set1_pd(beta * ei_), (GR), vdk); \
                    if (Sp) vdk = _mm512_fmadd_pd(_mm512_set1_pd(dpi_), sp_, vdk); \
                    if (is_reset) (GR) = _mm512_setzero_pd(); \
                    else (GR) = _mm512_fmadd_pd(valpha, (GR), _mm512_mul_pd(_mm512_set1_pd(dpi_), vk)); \
                } while (0)
                WUBU_DBWD_ROW(0, g0); WUBU_DBWD_ROW(1, g1);
                WUBU_DBWD_ROW(2, g2); WUBU_DBWD_ROW(3, g3);
                WUBU_DBWD_ROW(4, g4); WUBU_DBWD_ROW(5, g5);
                WUBU_DBWD_ROW(6, g6); WUBU_DBWD_ROW(7, g7);
                #undef WUBU_DBWD_ROW

                dalpha += _mm512_reduce_add_pd(vdalpha);

                double kdotdk = _mm512_reduce_add_pd(_mm512_mul_pd(vkraw, vdk));
                double qdotdq = _mm512_reduce_add_pd(_mm512_mul_pd(vqraw, vdq));
                double rk3 = rk_n * rk_n * rk_n;
                double rq3 = rq_n * rq_n * rq_n;
                __m512d vdkr = _mm512_fnmadd_pd(_mm512_set1_pd(rk3 * kdotdk), vkraw, _mm512_mul_pd(_mm512_set1_pd(rk_n), vdk));
                __m512d vdqr = _mm512_fnmadd_pd(_mm512_set1_pd(rq3 * qdotdq), vqraw, _mm512_mul_pd(_mm512_set1_pd(rq_n), vdq));
                _mm256_storeu_ps(dkraw_all + t * DR + h * 8u, _mm512_cvtpd_ps(vdkr));
                _mm256_storeu_ps(dqraw_all + t * DR + h * 8u, _mm512_cvtpd_ps(vdqr));

                double dz_a = dalpha * alpha * (1.0 - alpha);
                double dz_b = dbeta  * beta  * (1.0 - beta);
                dza_all[t * H + h] = (float)dz_a;
                dzb_all[t * H + h] = (float)dz_b;
                gba_h += dz_a;
                gbb_h += dz_b;
            }
            glp[m->lo_delta_ba + h] += gba_h;
            glp[m->lo_delta_bb + h] += gbb_h;
            continue;
        }
#endif

        double gam = (double)slow_decay;
        if (gam < 0.0) gam = 0.0;
        if (gam > 0.9999) gam = 0.9999;
        double mix = (double)slow_mix;
        if (mix > 1.0) mix = 1.0;

        /* Reconstruct S_slow trajectory for this head when dual slow state is active */
        if (use_slow) {
            double S_sl[WUBU_DELTA_MAX_R * WUBU_DELTA_MAX_R];
            memset(S_sl, 0, sizeof(double) * R * R);
            for (size_t t = 0; t < T; t++) {
                if (reset_mask && reset_mask[t]) memset(S_sl, 0, sizeof(double) * R * R);
                const float *St = state_all + (t * H + h) * R * R;
                float *sl_out   = slow_hist + t * R * R;
                for (size_t idx = 0; idx < R * R; idx++) {
                    S_sl[idx] = gam * S_sl[idx] + (1.0 - gam) * (double)St[idx];
                    sl_out[idx] = (float)S_sl[idx];
                }
            }
        }

        double G[WUBU_DELTA_MAX_R * WUBU_DELTA_MAX_R];
        double G_slow[WUBU_DELTA_MAX_R * WUBU_DELTA_MAX_R];
        memset(G, 0, sizeof(double) * R * R);
        memset(G_slow, 0, sizeof(double) * R * R);

        for (size_t tt = T; tt-- > 0; ) {
            const size_t t = tt;
            const bool is_reset = (reset_mask && reset_mask[t]);
            const float *do_t   = do_concat + t * DR + h * R;
            const float *kraw_t = kraw_all  + t * DR + h * R;
            const float *qraw_t = qraw_all  + t * DR + h * R;
            const float *v_t    = v_all     + t * DR + h * R;
            const double alpha  = (double)alpha_all[t * H + h];
            const double beta   = (double)beta_all[t * H + h];
            const float *St     = state_all + (t * H + h) * R * R;
            const float *Sp     = (t > 0 && !is_reset) ? (state_all + ((t - 1) * H + h) * R * R) : NULL;
            const float *Slt    = use_slow ? (slow_hist + t * R * R) : NULL;

            double kraw[WUBU_DELTA_MAX_R], qraw[WUBU_DELTA_MAX_R], v[WUBU_DELTA_MAX_R];
            double k[WUBU_DELTA_MAX_R], q[WUBU_DELTA_MAX_R], p[WUBU_DELTA_MAX_R], e[WUBU_DELTA_MAX_R];
            double dq[WUBU_DELTA_MAX_R], de[WUBU_DELTA_MAX_R], dk[WUBU_DELTA_MAX_R];
            double dp[WUBU_DELTA_MAX_R];

            double nk = eps, nq = eps;
            for (size_t r = 0; r < R; r++) {
                kraw[r] = (double)kraw_t[r];
                qraw[r] = (double)qraw_t[r];
                v[r]    = (double)v_t[r];
                nk += kraw[r] * kraw[r];
                nq += qraw[r] * qraw[r];
            }
            double rk_n = 1.0 / sqrt(nk), rq_n = 1.0 / sqrt(nq);
            for (size_t r = 0; r < R; r++) {
                k[r] = kraw[r] * rk_n;
                q[r] = qraw[r] * rq_n;
            }

            /* o_t = S_eff_t q_t, G_fast += (1-mix)*do_t q_t^T, G_slow += mix*do_t q_t^T */
            float *ot_out = o_all + t * DR + h * R;
            for (size_t j = 0; j < R; j++) dq[j] = 0.0;
            for (size_t i = 0; i < R; i++) {
                const float *St_i  = St + i * R;
                const float *Slt_i = Slt ? (Slt + i * R) : NULL;
                double *G_i  = G + i * R;
                double *Gs_i = G_slow + i * R;
                double oi = 0.0;
                double doi = (double)do_t[i];
                if (use_slow) {
                    for (size_t j = 0; j < R; j++) {
                        double seff = (1.0 - mix) * (double)St_i[j] + mix * (double)Slt_i[j];
                        oi      += seff * q[j];
                        G_i[j]  += (1.0 - mix) * doi * q[j];
                        Gs_i[j] += mix * doi * q[j];
                        dq[j]   += seff * doi;
                    }
                } else {
                    for (size_t j = 0; j < R; j++) {
                        double sij = (double)St_i[j];
                        oi     += sij * q[j];
                        G_i[j] += doi * q[j];
                        dq[j]  += sij * doi;
                    }
                }
                ot_out[i] = (float)oi;
            }

            /* Backprop S_slow_t = gam * S_slow_{t-1} + (1 - gam) * S_fast_t */
            if (use_slow) {
                for (size_t idx = 0; idx < R * R; idx++) {
                    G[idx] += (1.0 - gam) * G_slow[idx];
                    G_slow[idx] = is_reset ? 0.0 : (gam * G_slow[idx]);
                }
            }

            /* p_t = S_{t-1} k_t, e_t = v_t - alpha * p_t */
            for (size_t i = 0; i < R; i++) {
                double pi = 0.0;
                if (Sp) {
                    const float *Sp_i = Sp + i * R;
                    for (size_t j = 0; j < R; j++) pi += (double)Sp_i[j] * k[j];
                }
                p[i] = pi;
                e[i] = v[i] - alpha * pi;
            }

            double s_gate = 1.0;
            double beta_eff = beta;
            if (use_surprise) {
                double ms_e = 0.0;
                for (size_t i = 0; i < R; i++) ms_e += e[i] * e[i];
                ms_e /= (double)R;
                s_gate = sigmoid_d((double)surprise_gain * (ms_e - 1.0));
                beta_eff = beta * s_gate;
            }

            /* Optional exact Jacobian through state Frobenius norm clip */
            if (state_clip > 0.0f) {
                double raw_n2 = 0.0;
                double Sraw[WUBU_DELTA_MAX_R * WUBU_DELTA_MAX_R];
                for (size_t i = 0; i < R; i++) {
                    const float *Sp_i = Sp ? (Sp + i * R) : NULL;
                    double be = beta_eff * e[i];
                    for (size_t j = 0; j < R; j++) {
                        double sv = alpha * (Sp_i ? (double)Sp_i[j] : 0.0) + be * k[j];
                        Sraw[i * R + j] = sv;
                        raw_n2 += sv * sv;
                    }
                }
                if (raw_n2 > (double)state_clip * (double)state_clip) {
                    double rn = sqrt(raw_n2);
                    double sc = (double)state_clip / rn;
                    double gdot = 0.0;
                    for (size_t idx = 0; idx < R * R; idx++) gdot += G[idx] * Sraw[idx];
                    double proj = gdot / raw_n2;
                    for (size_t idx = 0; idx < R * R; idx++) {
                        G[idx] = sc * (G[idx] - proj * Sraw[idx]);
                    }
                }
            }

            /* hk = G k, dalpha, dbeta_eff, de, dk */
            double dalpha = 0.0, dbeta_eff = 0.0;
            double hk[WUBU_DELTA_MAX_R];
            for (size_t j = 0; j < R; j++) dk[j] = 0.0;
            for (size_t i = 0; i < R; i++) {
                const double *G_i = G + i * R;
                double hki = 0.0;
                if (Sp) {
                    const float *Sp_i = Sp + i * R;
                    for (size_t j = 0; j < R; j++) {
                        hki    += G_i[j] * k[j];
                        dalpha += G_i[j] * (double)Sp_i[j];
                    }
                } else {
                    for (size_t j = 0; j < R; j++) hki += G_i[j] * k[j];
                }
                hk[i] = hki;
                dbeta_eff += e[i] * hki;
            }

            double dbeta = dbeta_eff * s_gate;
            double dmse_scale = 0.0;
            if (use_surprise) {
                double ds = dbeta_eff * beta;
                double dmse = ds * s_gate * (1.0 - s_gate) * (double)surprise_gain;
                dmse_scale = dmse * (2.0 / (double)R);
            }

            for (size_t i = 0; i < R; i++) {
                const double *G_i = G + i * R;
                de[i]  = beta_eff * hk[i] + dmse_scale * e[i];
                dp[i]  = -alpha * de[i];
                dalpha -= de[i] * p[i];
                double bei = beta_eff * e[i];
                if (Sp) {
                    const float *Sp_i = Sp + i * R;
                    double dpi = dp[i];
                    for (size_t j = 0; j < R; j++) {
                        dk[j] += G_i[j] * bei + (double)Sp_i[j] * dpi;
                    }
                } else {
                    for (size_t j = 0; j < R; j++) dk[j] += G_i[j] * bei;
                }
            }

            /* Propagate G to S_{t-1}: G_{t-1} = alpha G_t + dp_t k_t^T (zero if doc reset) */
            if (is_reset) {
                memset(G, 0, sizeof(double) * R * R);
            } else {
                for (size_t i = 0; i < R; i++) {
                    double *G_i = G + i * R;
                    double dpi = dp[i];
                    for (size_t j = 0; j < R; j++) G_i[j] = alpha * G_i[j] + dpi * k[j];
                }
            }

            /* Normalization backward */
            double kdotdk = 0.0, qdotdq = 0.0;
            for (size_t r = 0; r < R; r++) {
                kdotdk += kraw[r] * dk[r];
                qdotdq += qraw[r] * dq[r];
            }
            double rk3 = rk_n * rk_n * rk_n;
            double rq3 = rq_n * rq_n * rq_n;
            float *dkr_out = dkraw_all + t * DR + h * R;
            float *dqr_out = dqraw_all + t * DR + h * R;
            float *dv_out  = dv_all    + t * DR + h * R;
            for (size_t r = 0; r < R; r++) {
                dkr_out[r] = (float)(rk_n * dk[r] - rk3 * kdotdk * kraw[r]);
                dqr_out[r] = (float)(rq_n * dq[r] - rq3 * qdotdq * qraw[r]);
                dv_out[r]  = (float)de[r];
            }

            /* Sigmoid grads directly from cached alpha, beta */
            double dz_a = dalpha * alpha * (1.0 - alpha);
            double dz_b = dbeta  * beta  * (1.0 - beta);
            dza_all[t * H + h] = (float)dz_a;
            dzb_all[t * H + h] = (float)dz_b;
            gba_h += dz_a;
            gbb_h += dz_b;
        }
        glp[m->lo_delta_ba + h] += gba_h;
        glp[m->lo_delta_bb + h] += gbb_h;
    }

    /* Batched AVX-512F / AVX2 tiled GEMMs for all 6 weight gradients + d_xc */
    wubu_model_gemm(D,  DR, T, dout,      true, o_all, false, dw_buf, false, tcfg, NULL);
    accum_f32_to_f64(glp + m->lo_delta_wo, dw_buf, D * DR);

    wubu_model_gemm(DR, D,  T, dkraw_all, true, xc,    false, dw_buf, false, tcfg, NULL);
    accum_f32_to_f64(glp + m->lo_delta_wk, dw_buf, DR * D);
    wubu_model_gemm(DR, D,  T, dqraw_all, true, xc,    false, dw_buf, false, tcfg, NULL);
    accum_f32_to_f64(glp + m->lo_delta_wq, dw_buf, DR * D);
    wubu_model_gemm(DR, D,  T, dv_all,    true, xc,    false, dw_buf, false, tcfg, NULL);
    accum_f32_to_f64(glp + m->lo_delta_wv, dw_buf, DR * D);
    wubu_model_gemm(H,  D,  T, dza_all,   true, xc,    false, dw_buf, false, tcfg, NULL);
    accum_f32_to_f64(glp + m->lo_delta_wa, dw_buf, H * D);
    wubu_model_gemm(H,  D,  T, dzb_all,   true, xc,    false, dw_buf, false, tcfg, NULL);
    accum_f32_to_f64(glp + m->lo_delta_wb, dw_buf, H * D);

    wubu_model_gemm(T, D, DR, dkraw_all, false, wk, false, d_xc, true, tcfg, NULL);
    wubu_model_gemm(T, D, DR, dqraw_all, false, wq, false, d_xc, true, tcfg, NULL);
    wubu_model_gemm(T, D, DR, dv_all,    false, wv, false, d_xc, true, tcfg, NULL);
    wubu_model_gemm(T, D, H,  dza_all,   false, wa, false, d_xc, true, tcfg, NULL);
    wubu_model_gemm(T, D, H,  dzb_all,   false, wb, false, d_xc, true, tcfg, NULL);

    if (ws != tls_delta_ws) free(ws);
}


/* ---------------- Long-Context Geodesic RoPE + YaRN Phase Scaling (W2500-1305) ---------------- */
typedef struct {
    bool valid;
    size_t T, DH, pos_offset;
    float rope_base, ctx_scale, yarn_scale;
    uint32_t yarn_orig_ctx, fallback_ctx, max_ctx;
    double cs[8192];
    double sn[8192];
} WuBuRopeTable;

static _Thread_local WuBuRopeTable g_rope_table;

static bool rope_table_matches(const WuBuRopeTable *t, size_t T, size_t DH,
                               size_t pos_offset, float rope_base, float ctx_scale,
                               float yarn_scale, uint32_t yarn_orig_ctx,
                               uint32_t fallback_ctx, uint32_t max_ctx)
{
    return t->valid && t->T == T && t->DH == DH && t->pos_offset == pos_offset &&
           t->rope_base == rope_base && t->ctx_scale == ctx_scale &&
           t->yarn_scale == yarn_scale && t->yarn_orig_ctx == yarn_orig_ctx &&
           t->fallback_ctx == fallback_ctx && t->max_ctx == max_ctx;
}

static void rope_rotate_inplace(float *u, size_t T, size_t H, size_t DH,
                                size_t pos_offset, float rope_base,
                                float ctx_scale, float yarn_scale,
                                uint32_t yarn_orig_ctx, uint32_t fallback_ctx,
                                uint32_t max_ctx, bool inverse)
{
    if (rope_base <= 0.0f || DH < 2u) return;
    double scale = (ctx_scale > 0.0f) ? (double)ctx_scale : 1.0;
    const double orig_ctx = (yarn_orig_ctx > 0u) ? (double)yarn_orig_ctx
                                                 : (double)(fallback_ctx > 0u ? fallback_ctx : 128u);
    double dyn_s = (yarn_scale > 1.0f) ? (double)yarn_scale : 1.0;
    /* Config-driven YaRN/NTK extension up to max_ctx (1,048,576) with exact seq/step parity */
    if (max_ctx > 0u && (double)max_ctx > orig_ctx && orig_ctx > 0.0) {
        double needed = (double)max_ctx / orig_ctx;
        if (needed > dyn_s) dyn_s = needed;
    }
    const bool use_yarn = (dyn_s > 1.0);
    const double ys = use_yarn ? dyn_s : 1.0;
    const double mscale = use_yarn ? (0.1 * log(ys) + 1.0) : 1.0;
    const double amp    = mscale;
    const double beta_fast = 32.0;
    const double beta_slow = 1.0;
    /* NTK-aware base boost for ultra-long contexts (>4x orig_ctx, up to 1M) */
    double eff_base = (double)rope_base;
    if (use_yarn && ys > 4.0 && DH > 2u) {
        double ntk_exp = (double)DH / (double)(DH - 2u);
        eff_base = eff_base * pow(ys * 0.5, ntk_exp * 0.25);
    }

    const size_t half = DH / 2u;
    WuBuRopeTable *tbl = &g_rope_table;
    bool use_cache = false;
    if (T > 0u && half <= SIZE_MAX / T) {
        size_t n = half * T;
        if (n <= 8192u &&
            !rope_table_matches(tbl, T, DH, pos_offset, rope_base, ctx_scale,
                                yarn_scale, yarn_orig_ctx, fallback_ctx, max_ctx)) {
            for (size_t j = 0; j < half; j++) {
                double base_freq = pow(eff_base, -2.0 * (double)j / (double)DH);
                double freq = base_freq / scale;
                if (use_yarn) {
                    double wavelength = WUBU_2PI / base_freq;
                    double ratio = orig_ctx / wavelength;
                    double gamma = (ratio - beta_slow) / (beta_fast - beta_slow);
                    if (gamma < 0.0) gamma = 0.0;
                    if (gamma > 1.0) gamma = 1.0;
                    freq = ((1.0 - gamma) * (base_freq / ys) + gamma * base_freq) / scale;
                }
                for (size_t t = 0; t < T; t++) {
                    double theta = (double)(pos_offset + t) * freq;
                    tbl->cs[j * T + t] = cos(theta) * amp;
                    tbl->sn[j * T + t] = sin(theta) * amp;
                }
            }
            tbl->valid = true;
            tbl->T = T; tbl->DH = DH; tbl->pos_offset = pos_offset;
            tbl->rope_base = rope_base; tbl->ctx_scale = ctx_scale;
            tbl->yarn_scale = yarn_scale; tbl->yarn_orig_ctx = yarn_orig_ctx;
            tbl->fallback_ctx = fallback_ctx; tbl->max_ctx = max_ctx;
        }
        use_cache = n <= 8192u && tbl->valid && tbl->T == T && tbl->DH == DH &&
                    tbl->pos_offset == pos_offset && tbl->rope_base == rope_base &&
                    tbl->ctx_scale == ctx_scale && tbl->yarn_scale == yarn_scale &&
                    tbl->yarn_orig_ctx == yarn_orig_ctx &&
                    tbl->fallback_ctx == fallback_ctx && tbl->max_ctx == max_ctx;
    }

    if (use_cache) {
        for (size_t j = 0; j < half; j++) {
            for (size_t t = 0; t < T; t++) {
                double cs = tbl->cs[j * T + t];
                double sn = tbl->sn[j * T + t];
                if (inverse) sn = -sn;
                for (size_t h = 0; h < H; h++) {
                    size_t idx = t * H * DH + h * DH + 2u * j;
                    double x0 = (double)u[idx], x1 = (double)u[idx + 1u];
                    u[idx]      = (float)(x0 * cs - x1 * sn);
                    u[idx + 1u] = (float)(x0 * sn + x1 * cs);
                }
            }
        }
        return;
    }

    for (size_t j = 0; j < half; j++) {
        double base_freq = pow(eff_base, -2.0 * (double)j / (double)DH);
        double freq = base_freq / scale;
        if (use_yarn) {
            double wavelength = WUBU_2PI / base_freq;
            double ratio = orig_ctx / wavelength;
            double gamma = (ratio - beta_slow) / (beta_fast - beta_slow);
            if (gamma < 0.0) gamma = 0.0;
            if (gamma > 1.0) gamma = 1.0;
            freq = ((1.0 - gamma) * (base_freq / ys) + gamma * base_freq) / scale;
        }
        for (size_t t = 0; t < T; t++) {
            double theta = (double)(pos_offset + t) * freq;
            double cs = cos(theta) * amp;
            double sn = sin(theta) * amp;
            if (inverse) sn = -sn;
            for (size_t h = 0; h < H; h++) {
                size_t idx = t * H * DH + h * DH + 2u * j;
                double x0 = (double)u[idx], x1 = (double)u[idx + 1u];
                u[idx]      = (float)(x0 * cs - x1 * sn);
                u[idx + 1u] = (float)(x0 * sn + x1 * cs);
            }
        }
    }
}

/* ---------------- Curvature-aware Riemannian RoPE (per head) ---------------- *
 * Each head is rotated by theta_j = pos * freq_j * g_h where g_h is the
 * Poincare conformal scale at the head's own radial coordinate:
 *     r_h = c * mean_j u_hj^2,  g_h = 1 / (1 - qmax * tanh(r_h / qmax)).
 * The angle is therefore the Riemannian (metric-rescaled) geodesic phase of
 * the token rather than its raw Euclidean position.  g_h depends only on the
 * head norm, which the rotation preserves, so the transform is exactly
 * invertible and the full VJP (including dtheta/du) is available.
 * ------------------------------------------------------------------------- */
static double hyp_rope_eff_freq(const WuBuRopeTable *unused, float rope_base,
                                float ctx_scale, float yarn_scale,
                                uint32_t yarn_orig_ctx, uint32_t fallback_ctx,
                                uint32_t max_ctx, size_t DHead, size_t j,
                                double *amp_out)
{
    (void)unused;
    return wubu_kmath_hyp_rope_eff_freq((double)rope_base, (double)ctx_scale,
                                        (double)yarn_scale, (double)yarn_orig_ctx,
                                        (double)fallback_ctx, (double)max_ctx,
                                        (double)DHead, (double)j, amp_out);
}

static void hyp_rope_rotate_inplace(float *u, size_t T, size_t H, size_t DH,
                                    size_t pos_offset, float rope_base,
                                    float ctx_scale, float yarn_scale,
                                    uint32_t yarn_orig_ctx, uint32_t fallback_ctx,
                                    uint32_t max_ctx, double c, double qmax,
                                    bool inverse)
{
    if (rope_base <= 0.0f || DH < 2u) return;
    const size_t half = DH / 2u;
    const double q = (qmax > 0.0 && qmax < 1.0) ? qmax : 0.5;
    const double inv_DH = 1.0 / (double)DH;
    for (size_t t = 0; t < T; t++) {
        const double pos = (double)(pos_offset + t);
        for (size_t h = 0; h < H; h++) {
            float *uh = u + (t * H + h) * DH;
            double hn2 = 0.0;
            for (size_t j = 0; j < DH; j++) {
                double v = (double)uh[j];
                hn2 += v * v;
            }
            double rq = c * hn2 * inv_DH / q;
            if (rq > 40.0) rq = 40.0;
            if (rq < 0.0) rq = 0.0;
            double g = 1.0 / (1.0 - q * tanh(rq));
            for (size_t j = 0; j < half; j++) {
                double amp = 1.0;
                double freq = hyp_rope_eff_freq(NULL, rope_base, ctx_scale, yarn_scale,
                                                yarn_orig_ctx, fallback_ctx, max_ctx,
                                                DH, j, &amp);
                double theta = pos * freq * g;
                double cs = cos(theta) * amp;
                double sn = sin(theta) * amp;
                if (inverse) sn = -sn;
                double x0 = (double)uh[2u * j], x1 = (double)uh[2u * j + 1u];
                uh[2u * j]      = (float)(x0 * cs - x1 * sn);
                uh[2u * j + 1u] = (float)(x0 * sn + x1 * cs);
            }
        }
    }
}

/* Full VJP of hyp_rope_rotate_inplace.  u holds the forward *output*
 * y = R(theta(x)) x (the transform is applied in place); the head norm is
 * rotation-invariant so x = R(theta)^T y recovers the forward input.
 * `dc_acc` (optional) accumulates dL/dc summed over every (t, h) row. */
static void hyp_rope_backward_inplace(const float *u, float *du, size_t T, size_t H,
                                      size_t DH, size_t pos_offset, float rope_base,
                                      float ctx_scale, float yarn_scale,
                                      uint32_t yarn_orig_ctx, uint32_t fallback_ctx,
                                      uint32_t max_ctx, double c, double qmax,
                                      double *dc_acc)
{
    if (rope_base <= 0.0f || DH < 2u) return;
    const size_t half = DH / 2u;
    const double q = (qmax > 0.0 && qmax < 1.0) ? qmax : 0.5;
    const double inv_DH = 1.0 / (double)DH;
    double dc_total = 0.0;
    for (size_t t = 0; t < T; t++) {
        const double pos = (double)(pos_offset + t);
        for (size_t h = 0; h < H; h++) {
            const float *yh = u + (t * H + h) * DH;
            float *duh = du + (t * H + h) * DH;
            double hn2 = 0.0;
            for (size_t j = 0; j < DH; j++) {
                double v = (double)yh[j];
                hn2 += v * v;
            }
            double rq = c * hn2 * inv_DH / q;
            if (rq > 40.0) rq = 40.0;
            if (rq < 0.0) rq = 0.0;
            double th = tanh(rq);
            double g = 1.0 / (1.0 - q * th);
            double dth = 1.0 - th * th;
            double sum_cross = 0.0;
            for (size_t j = 0; j < half; j++) {
                double amp = 1.0;
                double freq = hyp_rope_eff_freq(NULL, rope_base, ctx_scale, yarn_scale,
                                                yarn_orig_ctx, fallback_ctx, max_ctx,
                                                DH, j, &amp);
                double y0 = (double)yh[2u * j], y1 = (double)yh[2u * j + 1u];
                double dy0 = (double)duh[2u * j], dy1 = (double)duh[2u * j + 1u];
                sum_cross += (-y1 * dy0 + y0 * dy1) * pos * freq;
            }
            dc_total += sum_cross * (g * g * dth) * hn2 * inv_DH;
            double coeff = sum_cross * (g * g * dth) * 2.0 * c * inv_DH;
            for (size_t j = 0; j < half; j++) {
                double amp = 1.0;
                double freq = hyp_rope_eff_freq(NULL, rope_base, ctx_scale, yarn_scale,
                                                yarn_orig_ctx, fallback_ctx, max_ctx,
                                                DH, j, &amp);
                double theta = pos * freq * g;
                double cs = cos(theta) * amp;
                double sn = sin(theta) * amp;
                double y0 = (double)yh[2u * j], y1 = (double)yh[2u * j + 1u];
                double dy0 = (double)duh[2u * j], dy1 = (double)duh[2u * j + 1u];
                double x0 = y0 * cs + y1 * sn;
                double x1 = -y0 * sn + y1 * cs;
                duh[2u * j]      = (float)(dy0 * cs + dy1 * sn + coeff * x0);
                duh[2u * j + 1u] = (float)(-dy0 * sn + dy1 * cs + coeff * x1);
            }
        }
    }
    if (dc_acc) *dc_acc += dc_total;
}

/* Live-trainer dispatch: Euclidean RoPE by default, Riemannian RoPE when
 * cfg.hyp_rope is set.  c is the layer curvature, qmax the config ball bound. */
static void layer_rope_fwd(const WuBuModel *m, double c, float *u,
                           size_t T, size_t H, size_t DH, size_t pos)
{
    if (m->cfg.hyp_rope != 0u) {
        hyp_rope_rotate_inplace(u, T, H, DH, pos, m->cfg.rope_base, m->cfg.ctx_scale,
                                m->cfg.rope_yarn_scale, m->cfg.rope_yarn_orig_ctx,
                                m->cfg.ctx_len, m->cfg.max_ctx, c,
                                wubu_ball_norm_limit(&m->cfg), false);
    } else {
        rope_rotate_inplace(u, T, H, DH, pos, m->cfg.rope_base, m->cfg.ctx_scale,
                            m->cfg.rope_yarn_scale, m->cfg.rope_yarn_orig_ctx,
                            m->cfg.ctx_len, m->cfg.max_ctx, false);
    }
}

static void layer_rope_bwd(const WuBuModel *m, double c, const float *u_saved,
                           float *dy, size_t T, size_t H, size_t DH, size_t pos,
                           double *dc_out)
{
    if (dc_out) *dc_out = 0.0;
    if (m->cfg.hyp_rope != 0u) {
        hyp_rope_backward_inplace(u_saved, dy, T, H, DH, pos, m->cfg.rope_base,
                                  m->cfg.ctx_scale, m->cfg.rope_yarn_scale,
                                  m->cfg.rope_yarn_orig_ctx, m->cfg.ctx_len,
                                  m->cfg.max_ctx, c, wubu_ball_norm_limit(&m->cfg), dc_out);
    } else {
        rope_rotate_inplace(dy, T, H, DH, pos, m->cfg.rope_base, m->cfg.ctx_scale,
                            m->cfg.rope_yarn_scale, m->cfg.rope_yarn_orig_ctx,
                            m->cfg.ctx_len, m->cfg.max_ctx, true);
    }
}

/* ---------------- Forward + Analytical Backward (1 sequence) ---------------- */
static bool wubu_layer_is_ssm(const WuBuConfig *cfg, size_t layer)
{
    if (!cfg || cfg->ssm_mask == 0u || layer >= cfg->n_layers) return false;
    return ((cfg->ssm_mask >> layer) & 1u) != 0u;
}

static void wubu_ssm_layer_cfg(const WuBuConfig *cfg, double layer_curvature,
                               WuBuBallSsmCfg *out)
{
    if (!cfg || !out) return;
    wubu_ball_ssm_default_cfg(out, cfg->d_model);
    double curvature = (cfg->ssm_curvature > 0.0f) ? (double)cfg->ssm_curvature
                                                   : layer_curvature;
    if (!(curvature > 0.0)) curvature = 1.0;
    out->curvature     = curvature;
    out->curvature_min = curvature;
    out->curvature_max = curvature;
    out->attention_window = (cfg->attn_window > 0u) ? cfg->attn_window : 1u;
}

static void wubu_ssm_layer_params(const WuBuModel *m, const float *lp,
                                  double *buf, WuBuBallSsmParams *out)
{
    const size_t D = (size_t)m->cfg.d_model;
    for (size_t i = 0; i < D; i++) {
        buf[0u * D + i] = (double)lp[m->lo_ssm_contraction_w + i];
        buf[1u * D + i] = (double)lp[m->lo_ssm_contraction_b + i];
        buf[2u * D + i] = (double)lp[m->lo_ssm_decay_w + i];
        buf[3u * D + i] = (double)lp[m->lo_ssm_decay_b + i];
        buf[4u * D + i] = (double)lp[m->lo_ssm_gate_w + i];
        buf[5u * D + i] = (double)lp[m->lo_ssm_gate_b + i];
        buf[6u * D + i] = (double)lp[m->lo_ssm_in_w + i];
        buf[7u * D + i] = (double)lp[m->lo_ssm_in_b + i];
    }
    out->contraction_w = buf + 0u * D;
    out->contraction_b = buf + 1u * D;
    out->decay_w       = buf + 2u * D;
    out->decay_b       = buf + 3u * D;
    out->gate_w        = buf + 4u * D;
    out->gate_b        = buf + 5u * D;
    out->in_w          = buf + 6u * D;
    out->in_b          = buf + 7u * D;
}

static size_t patch_last_tok(const uint8_t *tokens, size_t t, size_t P,
                             size_t seq_len, bool patch_mode,
                             const size_t *patch_start, const size_t *patch_len)
{
    if (!patch_mode) return (size_t)tokens[t];
    if (patch_start && patch_len) {
        return (size_t)tokens[patch_start[t] + patch_len[t] - 1u];
    }
    size_t idx = (t + 1u) * P - 1u;
    if (idx >= seq_len) idx = seq_len - 1u;
    return (size_t)tokens[idx];
}

/* Optional per-layer routed-load reporter for the curv_moe experts (set only
 * while wubu_curv_moe_load_probe is running). */
static double *g_curv_moe_loads_out = NULL;
static uint32_t g_curv_moe_loads_e = 0u;

/* Fill the mixture-of-curvature experts config/params view for layer p. */
static int wubu_curv_moe_layer_setup(const WuBuModel *m, size_t p, size_t l,
                                     const float *lp,
                                     WuBuCurvMoECfg *mc, WuBuCurvMoEParams *mp,
                                     double layer_curv)
{
    (void)p;
    if (!m || !lp || !mc || !mp) return -1;
    const uint32_t E = m->cfg.curv_moe_experts;
    const size_t D = m->cfg.d_model;
    const size_t F = m->cfg.d_ff;
    if (E == 0u || D == 0u || (F % (size_t)E) != 0u) return -1;
    if (m->lo_moe_proto == SIZE_MAX || m->lo_moe_curv == SIZE_MAX) return -1;
    wubu_curv_moe_cfg_default(mc);
    memset(mp, 0, sizeof(*mp));
    mc->n_experts = E;
    mc->top_k = m->cfg.curv_moe_topk ? m->cfg.curv_moe_topk : 1u;
    mc->dim = (uint32_t)D;
    mc->hidden = (uint32_t)(F / (size_t)E);
    mc->euclid = m->cfg.curv_moe_euclid;
    mc->layer_curv = layer_curv;
    mc->curv_floor = layer_curvature_floor(&m->cfg, (uint32_t)l);
    mc->ball_limit = wubu_ball_norm_limit(&m->cfg);
    mc->temperature = (double)m->cfg.curv_moe_temp;
    mc->balance = (double)m->cfg.curv_moe_balance;
    mc->eps = 1e-6;
    mp->w_gate = lp + m->lo_w_gate;
    mp->w_up = lp + m->lo_w_up;
    mp->w_down = lp + m->lo_w_down;
    mp->proto = lp + m->lo_moe_proto;
    mp->curv_raw = lp + m->lo_moe_curv;
    return 0;
}

static double seq_forward_backward_impl(const WuBuModel *m,
                                        const uint8_t *tokens,
                                        size_t seq_len,
                                        uint32_t active_loops,
                                        double *grad_accum,
                                        double lambda_conf,
                                        double *out_max_ball_norm2,
                                        float *out_last_logits,
                                        float **scratch_buf,
                                        size_t *scratch_cap,
                                        bool include_z_loss,
                                        bool include_mtp_loss,
                                        double mtp_weight_override,
                                        bool last_pos_only,
                                        float *out_all_logits,
                                        float *out_hidden,
                                        const float *ext_logit_grad,
                                        const float *ext_hidden_grad,
                                        float ce_scale)
{
    if (!wubu_model_runtime_valid(m) || !tokens || seq_len == 0u) return -1.0;
    g_vae_last_log_density = NAN;
    const size_t width_guard = (size_t)m->cfg.d_model + (size_t)m->cfg.vocab_size + 1u;
    if (seq_len > SIZE_MAX / (sizeof(float) * width_guard)) return -1.0;
    if (seq_len > (size_t)INT_MAX) return -1.0;
    const uint32_t L32 = m->cfg.n_layers;
    const uint32_t K   = (active_loops < 1u) ? 1u
                       : (active_loops > WUBU_MODEL_MAX_LOOPS ? WUBU_MODEL_MAX_LOOPS
                                                             : active_loops);
    const size_t D  = m->cfg.d_model;
    const size_t H  = m->cfg.n_heads;
    const size_t DH = D / H;
    const size_t F  = m->cfg.d_ff;
    const size_t V  = m->cfg.vocab_size;
    const size_t T  = seq_len;
    const bool   euc = (m->cfg.euclidean_mode != 0u);
    const bool   attn_on = (m->cfg.attn_window > 0u);
    const bool   ssm_on = (m->cfg.ssm_mask != 0u && m->lo_ssm_contraction_w != SIZE_MAX);
    const bool   delta_on = (m->cfg.delta_mem != 0u);
    const size_t R  = delta_on ? effective_delta_rank(&m->cfg) : 0u;
    const size_t DR = H * R;
    const bool huginn_on = (m->cfg.huginn != 0u);
    bool huginn_has_detached = false;
    if (huginn_on && L32 < 3u) return -1.0;
    /* Inter-layer Poincare curvature transport and the learned SO(d) nest
     * rotation compose with every slot schedule (sequential, looped and
     * Huginn fixed-point).  The transport/nest state is recorded per slot so
     * the backward pass can invert the same map in reverse. */
    const bool transport_on = (m->cfg.layer_transport != 0u && !euc);
    const bool nest_on = (m->cfg.nest_transition != 0u && !euc &&
                          m->lo_nest_rot != SIZE_MAX);
    const bool tf_on = (m->cfg.tangent_flow != 0u &&
                        m->lo_tangent_flow != SIZE_MAX);
    const size_t tf_rank = tf_on ? tangent_flow_rank_eff(&m->cfg, D) : 0u;
    const int tf_identity = (m->cfg.tangent_flow == 2u) ? 1 : 0;

    const bool entropy_patch = (m->cfg.patch_mode == 1u);
    size_t P = wubu_effective_patch_bytes(&m->cfg);
    if (entropy_patch && P < 2u) P = 2u;
    const bool patch_mode = (P > 1u);
    const bool loop_exp_on = (!huginn_on && K > 1u && m->cfg.loop_exp_inject != 0u && !euc);
    const bool loop_emb_on = (K > 1u && m->cfg.loop_emb_inject != 0.0f);
    const bool loop_res_on = (!huginn_on && K > 1u && m->cfg.loop_attn_res != 0u && m->off_loop_res_w != SIZE_MAX);
    const bool loop_early_on = (!huginn_on && K > 1u && m->cfg.loop_early_eps > 0.0f && !grad_accum);
    const bool gyro_clip_on = (m->cfg.gyro_norm_clip > 0.0f && m->cfg.gyro_norm_clip < 0.999f);
    const bool emb_norm_on = (m->cfg.emb_unit_norm != 0u);
    const bool bigram_on = (m->cfg.bigram_emb != 0u && m->off_bigram_emb != SIZE_MAX);
    const bool ngram_on = (m->cfg.ngram_buckets > 0u && m->off_ngram_emb != SIZE_MAX);
    const bool radial_on = ((m->cfg.radial_tower == WUBU_RADIAL_TOWER_FEATURE ||
                             m->cfg.radial_tower == WUBU_RADIAL_TOWER_LEARNED) &&
                            m->off_radial_proj != SIZE_MAX);
    const bool radial_pos_on = (m->cfg.radial_tower == WUBU_RADIAL_TOWER_LEARNED &&
                                m->off_radial_pos != SIZE_MAX);
    const bool patch_pool_on = (patch_mode && m->cfg.patch_attn_pool != 0u && m->off_patch_pool_w != SIZE_MAX);
    const bool readout_exp_on = (m->cfg.conf_readout_exp != 0.0f);
    const bool curv_delta_on = (m->cfg.curv_delta_res != 0u);
    const bool lm_factor = (m->cfg.tie_embeddings == 0u && m->cfg.lm_rank > 0u && m->off_lm_up != SIZE_MAX);
    const bool geo_on = (m->cfg.geodesic_decode != 0u && m->off_geo_tau != SIZE_MAX);
    (void)readout_exp_on; (void)curv_delta_on; (void)patch_pool_on;
    uint8_t doc_reset_stack[2048];
    uint8_t *doc_reset_mask = NULL;
    if (m->cfg.doc_reset_byte > 0u && !patch_mode && T > 0u) {
        doc_reset_mask = (T <= 2048u) ? doc_reset_stack : (uint8_t *)malloc(T);
        if (doc_reset_mask) {
            uint8_t rb = (uint8_t)m->cfg.doc_reset_byte;
            for (size_t t = 0; t < T; t++) {
                doc_reset_mask[t] = (t > 0u && tokens[t] == rb) ? 1u : 0u;
            }
        }
    }
    size_t M = patch_mode ? ((T + P - 1u) / P) : 0u;
    size_t TB = patch_mode ? (entropy_patch ? M : ((M > 1u) ? (M - 1u) : 0u)) : T;

    /* BLT dynamic entropy patching: build the variable-length patch plan that
     * the backbone runs at (patch-rate) while the local encoder/decoder map
     * bytes <-> Poincare-ball patch latents. */
    size_t *patch_start = NULL;
    size_t *patch_len = NULL;
    uint32_t *patch_of = NULL;
    if (entropy_patch && T > 0u) {
        WuBuBytePatchCfg pcfg;
        wubu_byte_patch_default_cfg(&pcfg);
        pcfg.ngram_order = 2u;
        pcfg.hash_buckets = 1024u;
        pcfg.min_patch_bytes = (m->cfg.patch_min_len > 0u)
                                   ? (uint32_t)m->cfg.patch_min_len : 2u;
        pcfg.max_patch_bytes = (uint32_t)P;
        if (pcfg.min_patch_bytes > pcfg.max_patch_bytes) {
            pcfg.min_patch_bytes = pcfg.max_patch_bytes;
        }
        pcfg.target_patch_bytes =
            (pcfg.min_patch_bytes + pcfg.max_patch_bytes) / 2u;
        if (pcfg.target_patch_bytes < pcfg.min_patch_bytes) {
            pcfg.target_patch_bytes = pcfg.min_patch_bytes;
        }
        pcfg.entropy_threshold_bits =
            (m->cfg.patch_entropy_thresh > 0.0f)
                ? (double)m->cfg.patch_entropy_thresh : 3.5;
        WuBuBytePatchPlan bp_plan;
        wubu_byte_patch_plan_init(&bp_plan);
        if (wubu_byte_patch_plan_build_entropy(
                &pcfg, tokens, T, WUBU_BYTE_CLASS_AUTO, &bp_plan) == 0 &&
            bp_plan.count > 0u) {
            /* The inner encoder/decoder position tables hold P rows each, so
             * patch offsets must stay below P.  Boundary snapping can stretch a
             * planned patch past pcfg.max_patch_bytes, so subdivide any such
             * patch into capacity-sized chunks while preserving byte coverage. */
            const size_t chunk_cap = (P > 0u) ? P : 1u;
            size_t sub_count = 0u;
            for (size_t mm = 0; mm < bp_plan.count; mm++) {
                size_t plen = (size_t)bp_plan.patches[mm].length;
                sub_count += (plen + chunk_cap - 1u) / chunk_cap;
            }
            patch_start = (size_t *)malloc(sub_count * sizeof(size_t));
            patch_len = (size_t *)malloc(sub_count * sizeof(size_t));
            patch_of = (uint32_t *)malloc(T * sizeof(uint32_t));
            if (!patch_start || !patch_len || !patch_of) {
                free(patch_start);
                free(patch_len);
                free(patch_of);
                patch_start = patch_len = NULL;
                patch_of = NULL;
                wubu_byte_patch_plan_free(&bp_plan);
                return 0.0;
            }
            size_t sub = 0u;
            for (size_t mm = 0; mm < bp_plan.count; mm++) {
                size_t start = (size_t)bp_plan.patches[mm].start;
                size_t remaining = (size_t)bp_plan.patches[mm].length;
                while (remaining > 0u) {
                    size_t chunk = (remaining < chunk_cap) ? remaining : chunk_cap;
                    patch_start[sub] = start;
                    patch_len[sub] = chunk;
                    for (size_t q = 0; q < chunk; q++) {
                        patch_of[start + q] = (uint32_t)sub;
                    }
                    start += chunk;
                    remaining -= chunk;
                    sub++;
                }
            }
            M = sub;
            TB = M;
        }
        wubu_byte_patch_plan_free(&bp_plan);
    }
#define PATCH_INDEX_OF(tt) (patch_of ? (size_t)patch_of[(tt)] : ((tt) / P))
#define PATCH_OFFSET_OF(tt) (patch_of ? ((tt) - patch_start[(size_t)patch_of[(tt)]]) : ((tt) % P))
#define PATCH_LAST_OF(tt) \
    (entropy_patch && patch_len && \
     ((PATCH_OFFSET_OF(tt) + 1u) == patch_len[PATCH_INDEX_OF(tt)]))
#define BLT_PATCH_FREE() do { free(patch_start); free(patch_len); free(patch_of); } while (0)

    const uint32_t Kmtp = m->cfg.mtp_steps;
    const double mtp_w_eff = (mtp_weight_override > 0.0) ? mtp_weight_override
                                                          : (double)m->cfg.mtp_weight;
    bool mtp_on = include_mtp_loss && !last_pos_only && (Kmtp > 1u) &&
                  (mtp_w_eff > 0.0) && (m->off_mtp != 0u);
    uint32_t n_mtp_active = 0u;
    if (mtp_on) {
        for (uint32_t k = 0; k + 1u < Kmtp; k++) {
            if (T > (size_t)(k + 1u)) n_mtp_active++;
        }
        if (n_mtp_active == 0u) mtp_on = false;
    }

    uint32_t phys_layer[WUBU_MODEL_MAX_LAYERS * WUBU_MODEL_MAX_LOOPS];
    uint8_t  do_inject[WUBU_MODEL_MAX_LAYERS * WUBU_MODEL_MAX_LOOPS];
    uint8_t  slot_detached[WUBU_MODEL_MAX_LAYERS * WUBU_MODEL_MAX_LOOPS];
    uint8_t  slot_is_core[WUBU_MODEL_MAX_LAYERS * WUBU_MODEL_MAX_LOOPS];
    uint8_t  slot_is_coda[WUBU_MODEL_MAX_LAYERS * WUBU_MODEL_MAX_LOOPS];
    uint8_t  slot_is_prelude[WUBU_MODEL_MAX_LAYERS * WUBU_MODEL_MAX_LOOPS];
    uint8_t  slot_is_loop_end[WUBU_MODEL_MAX_LAYERS * WUBU_MODEL_MAX_LOOPS];
    uint32_t slot_cycle[WUBU_MODEL_MAX_LAYERS * WUBU_MODEL_MAX_LOOPS];
    size_t   slot_scratch[WUBU_MODEL_MAX_LAYERS * WUBU_MODEL_MAX_LOOPS];
    size_t   slot_chain[WUBU_MODEL_MAX_LAYERS * WUBU_MODEL_MAX_LOOPS];
    size_t   inj_idx[WUBU_MODEL_MAX_LAYERS * WUBU_MODEL_MAX_LOOPS];
    size_t   prelude_slot = 0u, mid_step = 0u;
    size_t   S_total = 0u, S_alloc = 0u, X_slots = 0u;
    size_t   n_inj_active = 0u, n_inj_total = 0u;

    if (huginn_on) {
        uint32_t r_pre = 0u, r_bptt = 0u;
        if (grad_accum) {
            uint32_t pre_max = m->cfg.huginn_pre_max;
            if (pre_max > 5u) pre_max = 5u;
            const uint64_t hs = wubu_isolated_stream_seed(m->step + 1u, 0x485547494E4EULL);
            r_pre = wubu_huginn_sample_pre(hs, pre_max);
            r_bptt = m->cfg.huginn_bptt;
            if (r_bptt < 1u) r_bptt = 1u;
            if (r_bptt > WUBU_MODEL_MAX_LOOPS) r_bptt = WUBU_MODEL_MAX_LOOPS;
            if (r_pre + r_bptt > WUBU_MODEL_MAX_LOOPS) {
                r_bptt = (r_pre >= WUBU_MODEL_MAX_LOOPS)
                             ? 1u : (WUBU_MODEL_MAX_LOOPS - r_pre);
            }
        } else {
            r_pre = 0u;
            r_bptt = K;
        }
        WuBuHuginnSlot hslots[WUBU_MODEL_MAX_LAYERS * WUBU_MODEL_MAX_LOOPS];
        size_t n_slots = 0u, n_active = 0u, prelude_out = 0u;
        if (wubu_huginn_plan(L32, r_pre, r_bptt, hslots,
                             WUBU_MODEL_MAX_LAYERS * WUBU_MODEL_MAX_LOOPS,
                             &n_slots, &n_active, &prelude_out) != 0) {
            if (doc_reset_mask && doc_reset_mask != doc_reset_stack) free(doc_reset_mask);
            BLT_PATCH_FREE();
            return -1.0;
        }
        for (size_t s = 0u; s < n_slots; s++) {
            if (hslots[s].detached) huginn_has_detached = true;
            phys_layer[s] = hslots[s].layer;
            do_inject[s] = hslots[s].inject;
            slot_detached[s] = hslots[s].detached;
            slot_is_core[s] = hslots[s].is_core;
            slot_is_coda[s] = hslots[s].is_coda;
            slot_is_prelude[s] = hslots[s].is_prelude;
            slot_is_loop_end[s] = hslots[s].is_loop_end;
            slot_cycle[s] = hslots[s].cycle;
        }
        S_total = n_slots;
        S_alloc = n_active + 1u;   /* +1 reusable alias slot for detached activations */
        size_t act = 0u;
        for (size_t s = 0u; s < n_slots; s++) {
            if (slot_detached[s]) {
                slot_scratch[s] = n_active;
            } else {
                slot_scratch[s] = act++;
            }
        }
        size_t cc = 0u;
        for (size_t s = 0u; s < n_slots; s++) {
            if (slot_detached[s]) {
                slot_chain[s] = SIZE_MAX;
            } else {
                slot_chain[s] = cc++;
            }
        }
        X_slots = cc + 1u;
        prelude_slot = prelude_out;
        bool any_det_inj = false;
        for (size_t s = 0u; s < n_slots; s++) {
            if (do_inject[s] && !slot_detached[s]) n_inj_active++;
            if (do_inject[s] && slot_detached[s]) any_det_inj = true;
        }
        n_inj_total = n_inj_active + (any_det_inj ? 1u : 0u);
        size_t ic = 0u;
        for (size_t s = 0u; s < n_slots; s++) {
            inj_idx[s] = SIZE_MAX;
            if (do_inject[s])
                inj_idx[s] = slot_detached[s] ? n_inj_active : ic++;
        }
    } else {
        S_total = build_loop_schedule(L32, K, m->cfg.loop_all_layers,
                                      phys_layer, do_inject,
                                      &prelude_slot, &mid_step);
        S_alloc = S_total;
        X_slots = S_total + 1u;
        for (size_t s = 0u; s < S_total; s++) {
            slot_detached[s] = 0u;
            slot_scratch[s] = s;
            slot_chain[s] = s;
            int lk = 0, ic = 0, ile = 0, ip = 0, icd = 0;
            wubu_loop_slot_info(L32, K, S_total, s, m->cfg.loop_all_layers,
                                &lk, &ic, &ile, &ip, &icd);
            slot_cycle[s] = (uint32_t)lk;
            slot_is_core[s] = (uint8_t)ic;
            slot_is_coda[s] = (uint8_t)icd;
            slot_is_prelude[s] = (uint8_t)ip;
            slot_is_loop_end[s] = (uint8_t)ile;
            inj_idx[s] = SIZE_MAX;
            if (do_inject[s]) inj_idx[s] = n_inj_active++;
        }
        n_inj_total = n_inj_active;
    }
    const size_t S_last = huginn_on ? (X_slots - 1u) : S_total;
    (void)mid_step;

    WuBuBallAttnCache **attn_caches = NULL;
    if (attn_on && grad_accum) {
        attn_caches = (WuBuBallAttnCache **)calloc(S_alloc, sizeof(*attn_caches));
        if (!attn_caches) {
            if (doc_reset_mask && doc_reset_mask != doc_reset_stack) free(doc_reset_mask);
            BLT_PATCH_FREE();
            return 0.0;
        }
    }

    WuBuTileConfig tcfg;
    memset(&tcfg, 0, sizeof(tcfg));
    tcfg.max_scratch_bytes = 128u * 1024u;
    tcfg.order = WUBU_TILE_Z_ORDER;
    tcfg.use_register_f16 = false;

    const size_t TDb = TB * D;
    const size_t TFb = TB * F;
    const size_t TD  = T * D;
    const size_t TV  = T * V;
    size_t max_w_elems = (F * D > V * D) ? F * D : V * D;
    if (D * D > max_w_elems) max_w_elems = D * D;
    if (mtp_on && 2u * D * D > max_w_elems) max_w_elems = 2u * D * D;
    if (lm_factor) {
        const size_t Rlm = (size_t)m->cfg.lm_rank;
        if (Rlm * D > max_w_elems) max_w_elems = Rlm * D;
        if (V * Rlm > max_w_elems) max_w_elems = V * Rlm;
    }

    size_t act_floats =
        X_slots * TDb + S_alloc * TDb + S_alloc * TB + 7 * S_alloc * TDb + S_alloc * TB +
        3 * S_alloc * TFb + n_inj_total * TDb + n_inj_total * TB +
        TDb + TDb + 3 * TDb + 2 * TFb +
        max_w_elems + 7 * TD + D + D + T + TV;
    const bool orth_on   = (!huginn_on && m->cfg.orth_inject != 0u && n_inj_total > 0u);
    const bool hgate_on  = (m->cfg.head_gate != 0u);
    const bool vres_on   = (m->cfg.value_res != 0u);
    const bool rscale_on = (m->cfg.res_scale != 0u);
    const bool ploc_on   = (patch_mode && m->cfg.patch_local_rec != 0u);
    if (delta_on) {
        act_floats += S_alloc * TB * DR * 3u + S_alloc * TB * H * 2u +
                      S_alloc * TB * H * R * R + TB * DR + TDb;
    }
    if (loop_res_on)   act_floats += (size_t)K * TDb + TDb;
    if (loop_early_on) act_floats += 2u * TDb + (TB / 4u) + 2u;
    if (orth_on || loop_exp_on) act_floats += n_inj_total * TDb;
    if (hgate_on)  act_floats += S_alloc * TB * H + TB * H;
    if (vres_on)   act_floats += 2u * TDb;
    if (rscale_on) act_floats += 2u * S_alloc * TDb + TDb;
    if (ploc_on)   act_floats += 4u * TD;
    if (m->cfg.curv_router != 0u && wubu_curv_router_layer_offset(m) != SIZE_MAX)
        act_floats += S_alloc * TDb + TDb + 3u * S_alloc;
    if (ssm_on)    act_floats += S_alloc * TDb;
    if (m->cfg.loxorel != 0u) act_floats += S_alloc * TDb + TDb;
    if (transport_on) act_floats += S_total * TDb;  /* pre-transport residual states (per slot) */
    if (nest_on) act_floats += S_total * TDb;       /* pre-rotation residual states (per slot) */
    if (tf_on) act_floats += S_total * TDb;         /* pre-flow level outputs (per slot) */
    if (huginn_on) act_floats += 3u * TDb;  /* anchor + two detached-state buffers */
    if (act_floats < 16u) act_floats = 16u;

    float *buf = NULL;
    bool owns_buf = true;
    if (scratch_buf && scratch_cap) {
        if (wubu_scratch_reserve(scratch_buf, scratch_cap, act_floats) != 0) {
            free(attn_caches);
            BLT_PATCH_FREE();
            return 0.0;
        }
        buf = *scratch_buf;
        owns_buf = false;
    } else {
        buf = wubu_scratch_alloc(act_floats);
        if (!buf) {
            free(attn_caches);
            BLT_PATCH_FREE();
            return 0.0;
        }
    }

    size_t pos = 0;
    float *x_bk    = buf + pos; pos += X_slots * TDb;
    float *xn1     = buf + pos; pos += S_alloc * TDb;
    float *rrms1   = buf + pos; pos += S_alloc * TB;
    float *cz_all  = buf + pos; pos += S_alloc * TDb;
    float *xc_all  = buf + pos; pos += S_alloc * TDb;
    float *u_all   = buf + pos; pos += S_alloc * TDb;
    float *a_all   = buf + pos; pos += S_alloc * TDb;
    float *h_all   = buf + pos; pos += S_alloc * TDb;
    float *x1_all  = buf + pos; pos += S_alloc * TDb;
    float *ssm_hyb_all = NULL;
    if (ssm_on) { ssm_hyb_all = buf + pos; pos += S_alloc * TDb; }
    float *xn2     = buf + pos; pos += S_alloc * TDb;
    float *rrms2   = buf + pos; pos += S_alloc * TB;
    float *g_all   = buf + pos; pos += S_alloc * TFb;
    float *up_all  = buf + pos; pos += S_alloc * TFb;
    float *m_all   = buf + pos; pos += S_alloc * TFb;
    float *inj_z   = buf + pos; pos += n_inj_total * TDb;
    float *inj_rr  = buf + pos; pos += n_inj_total * TB;
    float *dx_pre  = buf + pos; pos += TDb;
    float *dx_bk   = buf + pos; pos += TDb;
    float *dt1_bk  = buf + pos; pos += TDb;
    float *dt2_bk  = buf + pos; pos += TDb;
    float *dt3_bk  = buf + pos; pos += TDb;
    float *anchor_buf = NULL, *det_buf0 = NULL, *det_buf1 = NULL;
    if (huginn_on) {
        anchor_buf = buf + pos; pos += TDb;
        det_buf0   = buf + pos; pos += TDb;
        det_buf1   = buf + pos; pos += TDb;
    }
    float *u_raw_all = NULL;
    float *loxo_tmp  = NULL;
    if (m->cfg.loxorel != 0u) {
        u_raw_all = buf + pos; pos += S_alloc * TDb;
        loxo_tmp  = buf + pos; pos += TDb;
    }
    float *tr_pre = NULL;
    if (transport_on) { tr_pre = buf + pos; pos += S_total * TDb; }
    float *nest_pre = NULL;
    if (nest_on) { nest_pre = buf + pos; pos += S_total * TDb; }
    float *tf_pre = NULL;
    if (tf_on) { tf_pre = buf + pos; pos += S_total * TDb; }
    float *df1_bk  = buf + pos; pos += TFb;
    float *df2_bk  = buf + pos; pos += TFb;
    float *dw_tmp  = buf + pos; pos += max_w_elems;
    float *dec_e   = buf + pos; pos += TD;
    float *dec_v   = buf + pos; pos += TD;
    float *dec_u   = buf + pos; pos += TD;
    float *dec_h   = buf + pos; pos += TD;
    float *dec_sum = buf + pos; pos += D;
    float *zero_D  = buf + pos; pos += D;
    float *xf      = buf + pos; pos += TD;
    float *rrmsf   = buf + pos; pos += T;
    float *logits  = buf + pos; pos += TV;
    float *dx_byte = buf + pos; pos += TD;
    float *dx_hb   = buf + pos; pos += TD;
    float *d_kraw = NULL, *d_qraw = NULL, *d_v = NULL;
    float *d_alpha = NULL, *d_beta = NULL, *d_state = NULL;
    float *d_tmp_o = NULL, *d_tmp_out = NULL;
    if (delta_on) {
        d_kraw    = buf + pos; pos += S_alloc * TB * DR;
        d_qraw    = buf + pos; pos += S_alloc * TB * DR;
        d_v       = buf + pos; pos += S_alloc * TB * DR;
        d_alpha   = buf + pos; pos += S_alloc * TB * H;
        d_beta    = buf + pos; pos += S_alloc * TB * H;
        d_state   = buf + pos; pos += S_alloc * TB * H * R * R;
        d_tmp_o   = buf + pos; pos += TB * DR;
        d_tmp_out = buf + pos; pos += TDb;
    }
    float *inj_h_pre = NULL;
    float *hg_all = NULL, *dhg_tmp = NULL;
    float *v0_buf = NULL, *dv0_buf = NULL;
    float *ssm_out_all = NULL, *ffn_out_all = NULL, *dx_scaled = NULL;
    float *dec_cz = NULL, *dec_cloc = NULL, *dec_sloc = NULL, *dec_g = NULL;
    float *loop_out = NULL, *early_prev = NULL, *early_frozen = NULL, *loop_dout = NULL;
    uint8_t *early_done = NULL;
    if (orth_on || loop_exp_on) { inj_h_pre = buf + pos; pos += n_inj_total * TDb; }
    if (loop_res_on)   { loop_out = buf + pos; pos += (size_t)K * TDb; loop_dout = buf + pos; pos += TDb; }
    if (loop_early_on) { early_prev = buf + pos; pos += TDb; early_frozen = buf + pos; pos += TDb; early_done = (uint8_t *)(buf + pos); pos += (TB / 4u) + 2u; memset(early_done, 0, TB); }
    if (hgate_on)  { hg_all = buf + pos; pos += S_alloc * TB * H; dhg_tmp = buf + pos; pos += TB * H; }
    if (vres_on)   { v0_buf = buf + pos; pos += TDb; dv0_buf = buf + pos; pos += TDb; }
    if (rscale_on) { ssm_out_all = buf + pos; pos += S_alloc * TDb; ffn_out_all = buf + pos; pos += S_alloc * TDb; dx_scaled = buf + pos; pos += TDb; }
    if (ploc_on)   { dec_cz = buf + pos; pos += TD; dec_cloc = buf + pos; pos += TD; dec_sloc = buf + pos; pos += TD; dec_g = buf + pos; pos += TD; }
    const size_t curv_r_off = wubu_curv_router_layer_offset(m);
    float *xr_in = NULL, *xr_dr = NULL, *xr_load = NULL;
    if (curv_r_off != SIZE_MAX) {
        xr_in = buf + pos; pos += S_alloc * TDb;
        xr_dr = buf + pos; pos += TDb;
        xr_load = buf + pos; pos += 3u * S_alloc;
    }
    (void)pos;

    for (size_t j = 0; j < D; j++) zero_D[j] = 0.0f;

    /* ---- Inner byte sub-ball encoder (patches 0 .. TB-1) -> backbone inputs ---- */
    double *enc_work = NULL;
    if (patch_mode) {
        enc_work = (double *)malloc((size_t)(4 * P + 12) * D * sizeof(double));
        if (!enc_work) {
            free(attn_caches);
            free(enc_work);
                if (doc_reset_mask && doc_reset_mask != doc_reset_stack) free(doc_reset_mask);
        if (owns_buf) free(buf);
            BLT_PATCH_FREE();
            return 0.0;
        }
        for (size_t mm = 0; mm < TB; mm++) {
            size_t pstart = patch_mode && patch_start ? patch_start[mm] : mm * P;
            size_t plen = patch_mode && patch_len ? patch_len[mm] : P;
            if (pstart >= T) { pstart = T; plen = 0u; }
            else if (pstart + plen > T) { plen = T - pstart; }
            uint8_t prev_b = (pstart > 0u) ? tokens[pstart - 1u] : 0u;
            if (entropy_patch) {
                patch_inner_encode_pooled(m, tokens + pstart, plen, prev_b,
                                          enc_work, x_bk + mm * D);
            } else {
                patch_inner_encode(m, tokens + pstart, plen, prev_b, enc_work,
                                   x_bk + mm * D);
            }
        }
    } else {
        const float *bigr = bigram_on ? (m->params + m->off_bigram_emb) : NULL;
        for (size_t t = 0; t < T; t++) {
            float e_map[D];
            const float *e = wubu_emb_row_view(m, (size_t)tokens[t], e_map, D);
            float *dst = x_bk + t * D;
            double invn = 1.0;
            if (emb_norm_on) {
                double ss = 0.0;
                for (size_t j = 0; j < D; j++) ss += (double)e[j] * (double)e[j];
                invn = 1.0 / sqrt(ss + 1e-8);
            } else if (m->cfg.emb_rms_scale != 0u) {
                double ss = 0.0;
                for (size_t j = 0; j < D; j++) ss += (double)e[j] * (double)e[j];
                double rms = sqrt(ss / (double)D + 1e-8);
                invn = sqrt((double)D) / rms;
            }
            if (grad_accum && m->cfg.emb_dropout > 0.0f && m->cfg.emb_dropout < 0.9f) {
                invn *= (double)wubu_emb_dropout_scale(m->cfg.emb_dropout,
                                                       (uint64_t)m->step,
                                                       t, tokens[t]);
            }
            if (bigr) {
                uint32_t prev = (t > 0u) ? (uint32_t)tokens[t - 1u] : 0u;
                uint32_t hsh = ((prev * 131u) ^ (uint32_t)tokens[t]) & 1023u;
                const float *bb = bigr + (size_t)hsh * D;
                for (size_t j = 0; j < D; j++) dst[j] = (float)((double)e[j] * invn + (double)bb[j]);
            } else {
                for (size_t j = 0; j < D; j++) dst[j] = (float)((double)e[j] * invn);
            }
            if (ngram_on) {
                const size_t wstart = (t >= 3u) ? (t - 3u) : 0u;
                size_t wlen = t + 1u - wstart;
                if (wlen > 4u) wlen = 4u;
                ngram_forward_add_f32(m, tokens + wstart, wlen, dst);
            }
            if (radial_on) {
                wubu_radial_tower_add_fwd(m->cfg.radial_tower, D,
                                          m->cfg.radial_tower_levels,
                                          (size_t)m->cfg.ctx_len,
                                          m->params + m->off_radial_proj,
                                          radial_pos_on ? (m->params + m->off_radial_pos) : NULL,
                                          t, dst);
            }
        }
    }

    WuBuMultihopCache *hop_cache = NULL;
    if (m->cfg.ball_hops > 0u && TB >= 1u) {
        WuBuMultihopCfg hc;
        memset(&hc, 0, sizeof(hc));
        hc.hops = m->cfg.ball_hops;
        hc.edge_window = (m->cfg.ball_hop_window > 0u) ? m->cfg.ball_hop_window : 1u;
        hc.tau = (m->cfg.ball_hop_tau > 0.0f) ? (double)m->cfg.ball_hop_tau : 1.0;
        hc.geo_scale = (m->cfg.ball_hop_geo >= 0.0f) ? (double)m->cfg.ball_hop_geo : 0.0;
        hc.ball_limit = wubu_ball_norm_limit(&m->cfg);
        float *hop_out = (float *)malloc(TDb * sizeof(float));
        if (!hop_out || wubu_multihop_forward(&hc, x_bk, TB, D, hop_out,
                                               &hop_cache, NULL, NULL) != 0) {
            free(hop_out);
            if (hop_cache) { wubu_multihop_cache_free(hop_cache); hop_cache = NULL; }
        } else {
            memcpy(x_bk, hop_out, TDb * sizeof(float));
            free(hop_out);
        }
    }

    double max_bn2 = 0.0;
    double conf_reg_loss = 0.0;
    double curv_bal_loss = 0.0;
    double attn_entropy_penalty = 0.0;
    uint64_t attn_collapse_rows = 0;
    const double w_conf = (!euc && lambda_conf > 0.0) ? (lambda_conf / (double)(S_total * T * H)) : 0.0;

    float *det_cur = det_buf0, *det_next = det_buf1;
    bool huginn_need_seed = false;
    for (size_t s = 0; s < S_total && TB > 0u; s++) {
        const int loop_k = (int)slot_cycle[s];
        const int is_core = slot_is_core[s];
        const int is_loop_end = slot_is_loop_end[s];
        const int is_prelude = slot_is_prelude[s];
        const int is_coda = slot_is_coda[s];
        const bool is_det = (huginn_on && slot_detached[s]);
        const size_t sscr = slot_scratch[s];
        (void)is_prelude;
        const double loop_scale = is_core ? wubu_loop_curv_scale(&m->cfg, slot_cycle[s]) : 1.0;
        const size_t l = (size_t)phys_layer[s];
        const size_t p = wubu_phys_layer(&m->cfg, l);
        const bool layer_ssm = wubu_layer_is_ssm(&m->cfg, l);
        const float *lp = m->params + m->off_layers + p * m->layer_stride;
        const float *ln1     = lp + m->lo_ln1;
        const float *conv_w  = lp + m->lo_conv_w;
        const float *conv_b  = lp + m->lo_conv_b;
        const float *w_in    = lp + m->lo_w_in;
        const float *w_decay = lp + m->lo_w_decay;
        const float *b_decay = lp + m->lo_b_decay;
        const float *w_out   = lp + m->lo_w_out;
        const double c       = wubu_bounded_curvature(&m->cfg,
            curvature_from_alpha_layer(&m->cfg, wubu_alpha_eff_layer(m, p), (uint32_t)l) * loop_scale,
            (uint32_t)l);
        if (loop_res_on && is_coda) {
            const float *lw = m->params + m->off_loop_res_w;
            double maxw = -1e30, sw = 0.0, pk[WUBU_MODEL_MAX_LOOPS];
            for (uint32_t k = 0; k < K; k++) if ((double)lw[k] > maxw) maxw = (double)lw[k];
            for (uint32_t k = 0; k < K; k++) { pk[k] = exp((double)lw[k] - maxw); sw += pk[k]; }
            for (uint32_t k = 0; k < K; k++) pk[k] /= sw;
            float *dst = x_bk + (huginn_on ? slot_chain[s] : s) * TDb;
            for (size_t i = 0; i < TDb; i++) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; k++) acc += pk[k] * (double)loop_out[(size_t)k * TDb + i];
                dst[i] = (float)acc;
            }
        }
        const float *ln2     = lp + m->lo_ln2;
        const float *w_gate  = lp + m->lo_w_gate;
        const float *w_up    = lp + m->lo_w_up;
        const float *w_down  = lp + m->lo_w_down;

        float *xl;
        float *x_next;
        if (is_det) {
            xl = det_cur;
            x_next = det_next;
        } else if (huginn_on) {
            xl = x_bk + slot_chain[s] * TDb;
            x_next = x_bk + (slot_chain[s] + 1u) * TDb;
        } else {
            xl = x_bk + sscr * TDb;
            x_next = x_bk + (s + 1u) * TDb;
        }
        if (huginn_on && !is_det && huginn_need_seed) {
            memcpy(x_bk + slot_chain[s] * TDb, det_cur, TDb * sizeof(float));
            huginn_need_seed = false;
        }
        float *xn1_l   = xn1    + sscr * TDb;
        float *rrms1_l = rrms1  + sscr * TB;
        float *cz_l    = cz_all + sscr * TDb;
        float *xc_l    = xc_all + sscr * TDb;
        float *u_l     = u_all  + sscr * TDb;
        float *a_l     = a_all  + sscr * TDb;
        float *h_l     = h_all  + sscr * TDb;
        float *x1_l    = x1_all + sscr * TDb;
        float *xn2_l   = xn2    + sscr * TDb;
        float *rrms2_l = rrms2  + sscr * TB;
        float *g_l     = g_all  + sscr * TFb;
        float *up_l    = up_all + sscr * TFb;
        float *m_l     = m_all  + sscr * TFb;

        if (do_inject[s]) {
            const float *x_prelude = huginn_on ? anchor_buf
                                               : (x_bk + prelude_slot * TDb);
            const size_t ii = inj_idx[s];
            float *z  = inj_z  + ii * TDb;
            float *rr = inj_rr + ii * TB;
            const double la = (double)m->cfg.loop_alpha;
            const double lemb = (double)m->cfg.loop_emb_inject;
            if (huginn_on) {
                const double gm = (double)m->cfg.huginn_gamma_m;
                const double lanca = (double)m->cfg.huginn_lambda_anc;
                const double ga = (double)m->cfg.huginn_gamma_a;
                const double bangle = (m->cfg.huginn_bridge != 0u && slot_cycle[s] >= 1u)
                                          ? (double)m->cfg.huginn_bridge_angle : 0.0;
                if (wubu_huginn_inject_fwd(gm, lanca, ga, bangle, xl, x_prelude,
                                           TB, (uint32_t)H, (uint32_t)DH, z) != 0) {
                    memset(z, 0, TDb * sizeof(float));
                }
                if (loop_emb_on) {
                    for (size_t t = 0; t < TB; t++) {
                        size_t lt = patch_last_tok(tokens, t, P, T, patch_mode, patch_start, patch_len);
                        float eb_map[D];
                        const float *eb = wubu_emb_row_view(m, lt, eb_map, D);
                        for (size_t j = 0; j < D; j++)
                            z[t * D + j] += m->cfg.loop_emb_inject * eb[j];
                    }
                }
            } else if (loop_exp_on) {
                float *hp = inj_h_pre + ii * TDb;
                memcpy(hp, xl, TDb * sizeof(float));
                const size_t p0 = wubu_phys_layer(&m->cfg, 0);
                const double c0 = wubu_curvature_from_alpha(&m->cfg, wubu_alpha_eff_layer(m, p0), 0u);
                for (size_t t = 0; t < TB; t++) {
                    const float *hh = hp + t * D;
                    const float *x0 = x_prelude + t * D;
                    float *zt = z + t * D;
                    float eb_map[D];
                    const float *eb = NULL;
                    if (loop_emb_on) {
                        size_t lt = patch_last_tok(tokens, t, P, T, patch_mode, patch_start, patch_len);
                        eb = wubu_emb_row_view(m, lt, eb_map, D);
                    }
                    for (size_t h = 0; h < H; h++) {
                        const size_t base = h * DH;
                        double hv[DH], xb[DH], yb[DH], dl[DH], res[DH];
                        for (size_t j = 0; j < DH; j++) {
                            hv[j] = 0.5 * (double)hh[base + j];
                            dl[j] = la * (double)x0[base + j];
                            if (eb) dl[j] += lemb * (double)eb[base + j];
                        }
                        wubu_exp_map_zero(c0, hv, xb, DH);
                        wubu_exp_map_x(c0, xb, dl, yb, DH);
                        wubu_log_map_zero(c0, yb, res, DH);
                        for (size_t j = 0; j < DH; j++) zt[base + j] = (float)res[j];
                    }
                }
            } else if (orth_on) {
                float *hp = inj_h_pre + ii * TDb;
                memcpy(hp, xl, TDb * sizeof(float));
                for (size_t t = 0; t < TB; t++) {
                    const float *ht = hp + t * D;
                    const float *x0 = x_prelude + t * D;
                    float *zt = z + t * D;
                    double dot = 0.0, hn2 = 1e-6;
                    for (size_t j = 0; j < D; j++) {
                        dot += (double)x0[j] * (double)ht[j];
                        hn2 += (double)ht[j] * (double)ht[j];
                    }
                    double proj = dot / hn2;
                    for (size_t j = 0; j < D; j++) {
                        zt[j] = (float)((double)ht[j] + la * ((double)x0[j] - proj * (double)ht[j]));
                    }
                    if (loop_emb_on) {
                        size_t lt = patch_last_tok(tokens, t, P, T, patch_mode, patch_start, patch_len);
                        float eb_map[D];
                        const float *eb = wubu_emb_row_view(m, lt, eb_map, D);
                        for (size_t j = 0; j < D; j++) zt[j] += (float)(lemb * (double)eb[j]);
                    }
                }
            } else {
                for (size_t i = 0; i < TDb; i++) {
                    z[i] = xl[i] + m->cfg.loop_alpha * x_prelude[i];
                }
                if (loop_emb_on) {
                    for (size_t t = 0; t < TB; t++) {
                        size_t lt = patch_last_tok(tokens, t, P, T, patch_mode, patch_start, patch_len);
                        float eb_map[D];
                        const float *eb = wubu_emb_row_view(m, lt, eb_map, D);
                        for (size_t j = 0; j < D; j++)
                            z[t * D + j] += m->cfg.loop_emb_inject * eb[j];
                    }
                }
            }
            rmsnorm_unit_fwd(z, xl, rr, TB, D);
        }

        const bool bp_cap_this = (wubu_bp_active() && !is_det && !slot_detached[s] &&
                                  l < (size_t)g_bp_max_layers &&
                                  !g_bp_layer_seen[l]);
        if (bp_cap_this) {
            g_bp_layer_seen[l] = 1u;
            wubu_bp_store(g_bp_in_buf, (uint32_t)l, xl, TB, D);
            if ((uint32_t)l + 1u > g_bp_captured) g_bp_captured = (uint32_t)l + 1u;
        }
        if (m->cfg.hyp_rmsnorm != 0u)
            hyp_rmsnorm_fwd(xl, ln1, xn1_l, rrms1_l, TB, D, c,
                            wubu_ball_norm_limit(&m->cfg), m->cfg.fastpath);
        else
            rmsnorm_fwd(xl, ln1, xn1_l, rrms1_l, TB, D, m->cfg.fastpath);
        wubu_conv1d_silu_fwd_simd(xn1_l, conv_w, conv_b, cz_l, xc_l, TB, D);
        if (delta_on) {
            delta_block_forward(m, l, xc_l, TB, doc_reset_mask,
                                d_kraw  + sscr * TB * DR,
                                d_qraw  + sscr * TB * DR,
                                d_v     + sscr * TB * DR,
                                d_alpha + sscr * TB * H,
                                d_beta  + sscr * TB * H,
                                d_state + sscr * TB * H * R * R,
                                d_tmp_o, d_tmp_out, &tcfg);
        }
        if (m->cfg.ternary_proj != 0u) {
            float *wq_tmp = (D * D <= 65536u) ? dw_tmp : (float *)malloc(D * D * sizeof(float));
            if (wq_tmp) {
                wubu_ternary_quantize_mat_f32(w_in, wq_tmp, D, D);
                wubu_model_gemm(TB, D, D, xc_l, false, wq_tmp, true, u_l, false, &tcfg, NULL);
                if (wq_tmp != dw_tmp) free(wq_tmp);
            } else {
                wubu_model_gemm(TB, D, D, xc_l, false, w_in, true, u_l, false, &tcfg, NULL);
            }
        } else {
            wubu_model_gemm(TB, D, D, xc_l, false, w_in, true, u_l, false, &tcfg, NULL);
        }
        if (m->mp2s_ctx)
            wubu_mp2s_observe_cin((WuBuMp2sState *)m->mp2s_ctx, p, WUBU_MP2S_W_IN,
                                  xc_l, TB, D);
        if (m->cfg.loxorel != 0u && u_raw_all && m->loxo_gamma) {
            float *u_raw = u_raw_all + sscr * TDb;
            memcpy(u_raw, u_l, TDb * sizeof(float));
            WuBuLoxoRelCfg lcfg;
            lcfg.n_heads = (uint32_t)H;
            lcfg.d_head  = (uint32_t)DH;
            lcfg.eps_rel = (double)m->cfg.loxorel_eps;
            lcfg.gamma   = m->loxo_gamma;
            lcfg.eta     = m->loxo_eta;
            lcfg.omega   = m->loxo_omega;
            const double lbeta = (double)m->cfg.loxorel_beta / sqrt((double)DH);
            if (wubu_loxorel_sequence_forward(&lcfg, lbeta, u_raw, TB, 0u, u_l) != 0)
                memcpy(u_l, u_raw, TDb * sizeof(float));
        } else {
            layer_rope_fwd(m, c, u_l, TB, H, DH, 0u);
        }
        wubu_model_gemm(TB, D, D, xc_l, false, w_decay, true, a_l, false, &tcfg, NULL);
        if (m->mp2s_ctx)
            wubu_mp2s_observe_cin((WuBuMp2sState *)m->mp2s_ctx, p, WUBU_MP2S_W_DECAY,
                                  xc_l, TB, D);
        for (size_t t = 0; t < TB; t++) {
            float *at = a_l + t * D;
#if WUBU_MODEL_USE_KERNELS
            for (size_t j = 0; j < D; j++) at[j] += b_decay[j];
#else
            for (size_t j = 0; j < D; j++) at[j] = sigmoid_f(at[j] + b_decay[j]);
#endif
        }
#if WUBU_MODEL_USE_KERNELS
        wubu_ksigmoid_f32(a_l, a_l, TB * D);
#endif

        for (size_t t = 0; t < TB; t++) {
            const float *prev_t = (t > 0 && !(doc_reset_mask && doc_reset_mask[t])) ? (h_l + (t - 1) * D) : NULL;
            const float *ut     = u_l + t * D;
            const float *at     = a_l + t * D;
            float *ht           = h_l + t * D;
            float *yt           = dt1_bk + t * D;

            if (euc) {
                for (size_t j = 0; j < D; j++) {
                    double pv = prev_t ? (double)prev_t[j] : 0.0;
                    double aj = (double)at[j];
                    ht[j] = (float)(aj * pv + (1.0 - aj) * (double)ut[j]);
                }
                wubu_fast_tanh_f32_simd(ht, ht, D);
            } else {
                const double inv_dh = 1.0 / (double)DH;
                const double tangent_beta = (m->cfg.adaptive_tangent_beta != 0u)
                    ? (0.05 + 1.95 * sigmoid_d((double)lp[m->lo_tangent_beta_raw]))
                    : (double)m->cfg.tangent_beta;
                const double ball_limit = wubu_ball_norm_limit(&m->cfg);
                for (size_t h = 0; h < H; h++) {
                    const bool euc_head = (m->cfg.product_head_split > 0u && h < (size_t)m->cfg.product_head_split);
                    const double c_h = euc_head ? (double)m->cfg.product_euc_curv : ((m->cfg.per_head_curv != 0u)
                        ? wubu_bounded_curvature(&m->cfg,
                            curvature_from_alpha_layer(&m->cfg, wubu_alpha_eff_head(m, p, h), (uint32_t)l) * loop_scale,
                            (uint32_t)l)
                        : c);
                    const double sqrt_c_h = sqrt(c_h);
                    const size_t base = h * DH;
                    double p_vec[DH], q_vec[DH];
                    double r_sum = 0.0, pn2 = 0.0, u_n2 = 0.0;
                    if (prev_t) {
                        for (size_t j = 0; j < DH; j++) {
                            r_sum += (double)at[base + j];
                            double uj = (double)ut[base + j];
                            u_n2  += uj * uj;
                            double pv = (double)prev_t[base + j];
                            pn2 += pv * pv;
                        }
                    } else {
                        for (size_t j = 0; j < DH; j++) {
                            r_sum += (double)at[base + j];
                            double uj = (double)ut[base + j];
                            u_n2  += uj * uj;
                        }
                    }
                    const double r = r_sum * inv_dh;
                    if (m->cfg.llb != 0u && !euc_head) {
                        double x0_llb[DH], x1_llb[DH], f_llb[DH];
                        double x2_llb[DH], read_llb[DH];
                        WuBuLlbParams lp_llb;
                        wubu_llb_params_from_cfg(&m->cfg, c_h, &lp_llb);
                        if (wubu_llb_anchor_stem(c_h, (double)m->cfg.llb_stem_r0,
                                                 (double)m->cfg.llb_q_max, x0_llb, DH) == 0) {
                            double u_n2_llb = 0.0;
                            for (size_t j = 0; j < DH; j++) {
                                double uj = (double)ut[base + j];
                                u_n2_llb += uj * uj;
                            }
                            const double inv_us_llb =
                                1.0 / sqrt(1.0 + c_h * tangent_beta * u_n2_llb);
                            for (size_t j = 0; j < DH; j++) {
                                x1_llb[j] = prev_t ? (double)prev_t[base + j] : 0.0;
                                f_llb[j] = (1.0 - r) * (double)ut[base + j] * inv_us_llb;
                            }
                            if (wubu_llb_step_forward(&lp_llb, x0_llb, x1_llb, f_llb,
                                                      x2_llb, read_llb, DH) == 0) {
                                double hn2_llb = 0.0;
                                for (size_t j = 0; j < DH; j++) {
                                    ht[base + j] = (float)x2_llb[j];
                                    yt[base + j] = (float)read_llb[j];
                                    hn2_llb += x2_llb[j] * x2_llb[j];
                                }
                                double bn2_llb = c_h * hn2_llb;
                                if (bn2_llb > max_bn2) max_bn2 = bn2_llb;
                                if (w_conf > 0.0) {
                                    double denom = 1.0 - bn2_llb;
                                    if (denom < 1e-6) denom = 1e-6;
                                    conf_reg_loss -= w_conf * log(denom);
                                }
                                continue;
                            }
                        }
                    }
                    const bool uses_prev = (prev_t != NULL && pn2 > 0.0);
                    double lam = 0.0;
                    if (uses_prev) {
                        double s = sqrt_c_h * sqrt(pn2);
                        if (s > 1.0 - 1e-7) s = 1.0 - 1e-7;
                        lam = (s >= 1e-6) ? (tanh(r * atanh(s)) / s)
                                          : (r + (r * (1.0 - r * r) / 3.0) * (s * s));
                    }
                    double inv_us = 1.0 / sqrt(1.0 + c_h * tangent_beta * u_n2);
                    double one_m_r = 1.0 - r;
                    double w_n2 = 0.0;
                    for (size_t j = 0; j < DH; j++) {
                        p_vec[j] = uses_prev ? (lam * (double)prev_t[base + j]) : 0.0;
                        double wj = one_m_r * ((double)ut[base + j] * inv_us);
                        q_vec[j] = wj;
                        w_n2 += wj * wj;
                    }
                    if (w_n2 >= 1e-24) {
                        double sn = sqrt_c_h * sqrt(w_n2);
                        double factor = tanh(sn) / sn;
                        for (size_t j = 0; j < DH; j++) q_vec[j] *= factor;
                    }
                    if (gyro_clip_on) {
                        double u_clip[DH], h_vec[DH];
                        wubu_gyro_norm_clip(c_h, (double)m->cfg.gyro_norm_clip, q_vec, u_clip, DH);
                        wubu_mobius_add_norm2(c_h, p_vec, u_clip, h_vec, DH);
                        for (size_t j = 0; j < DH; j++) ht[base + j] = (float)h_vec[j];
                    } else {
                        double uu = 0.0, vv = 0.0, uv = 0.0;
                        for (size_t j = 0; j < DH; j++) {
                            double pj = p_vec[j], qj = q_vec[j];
                            uu += pj * pj;
                            vv += qj * qj;
                            uv += pj * qj;
                        }
                        double A  = 1.0 + 2.0 * c_h * uv + c_h * vv;
                        double B  = 1.0 - c_h * uu;
                        double Dm = 1.0 + 2.0 * c_h * uv + c_h * c_h * uu * vv;
                        if (fabs(Dm) < 1e-15) Dm = 1e-15;
                        double invD = 1.0 / Dm;
                        double Ad = A * invD, Bd = B * invD;
                        for (size_t j = 0; j < DH; j++)
                            ht[base + j] = (float)(Ad * p_vec[j] + Bd * q_vec[j]);
                    }
                    double hn2_r = 0.0;
                    for (size_t j = 0; j < DH; j++) {
                        double hv = (double)ht[base + j];
                        hn2_r += hv * hv;
                    }
                    if (c_h > 0.0 && c_h * hn2_r > ball_limit) {
                        double scale = sqrt(ball_limit / (c_h * hn2_r));
                        for (size_t j = 0; j < DH; j++)
                            ht[base + j] = (float)((double)ht[base + j] * scale);
                        hn2_r *= scale * scale;
                    }
                    double bn2 = c_h * hn2_r;
                    if (bn2 > max_bn2) max_bn2 = bn2;
                    if (w_conf > 0.0) {
                        double denom = (1.0 - bn2 > 1e-6) ? (1.0 - bn2) : 1e-6;
                        conf_reg_loss -= w_conf * log(denom);
                    }
                    double f = 1.0 + c_h * hn2_r;
                    if (readout_exp_on) {
                        double u = 1.0 - c_h * hn2_r;
                        if (u < 1e-6) u = 1e-6;
                        f *= pow(1.0 / u, (double)m->cfg.conf_readout_exp);
                    }
                    for (size_t j = 0; j < DH; j++)
                        yt[base + j] = (float)(f * (double)ht[base + j]);
                }
            }
        }

        if (euc) {
            memcpy(dt1_bk, h_l, TDb * sizeof(float));
        }
        if (m->lo_shell_gate_w != SIZE_MAX) {
            double sw[H];
            wubu_shell_topk_weights(lp + m->lo_shell_gate_w, H, (size_t)m->cfg.shell_topk, sw);
            for (size_t t = 0; t < TB; t++) {
                float *yt = dt1_bk + t * D;
                for (size_t h = 0; h < H; h++) {
                    for (size_t j = 0; j < DH; j++) yt[h * DH + j] = (float)((double)yt[h * DH + j] * sw[h]);
                }
            }
        }
        if (m->cfg.einstein_readout != 0u && !euc) {
            double hbuf[H * DH], emid[DH];
            const double ball_limit = wubu_ball_norm_limit(&m->cfg);
            for (size_t t = 0; t < TB; t++) {
                const float *ht = h_l + t * D;
                float *yt = dt1_bk + t * D;
                for (size_t h = 0; h < H; h++) {
                    double hn2 = 0.0;
                    for (size_t j = 0; j < DH; j++) {
                        double hv = (double)ht[h * DH + j];
                        hn2 += hv * hv;
                    }
                    double scale = 1.0;
                    if (c * hn2 > ball_limit) scale = sqrt(ball_limit / (c * hn2));
                    for (size_t j = 0; j < DH; j++)
                        hbuf[h * DH + j] = scale * (double)ht[h * DH + j];
                }
                wubu_einstein_midpoint_heads(c, hbuf, NULL, H, DH, emid);
                for (size_t h = 0; h < H; h++)
                    for (size_t j = 0; j < DH; j++) yt[h * DH + j] += (float)(0.25 * emid[j]);
            }
        }
        if (hgate_on) {
            const float *whg = lp + m->lo_w_hgate;
            const float *bhg = lp + m->lo_b_hgate;
            float *hg_s = hg_all + sscr * TB * H;
            for (size_t t = 0; t < TB; t++) {
                const float *xnt = xn1_l + t * D;
                float *yt = dt1_bk + t * D;
                for (size_t h = 0; h < H; h++) {
                    const float *wr = whg + h * D;
#if WUBU_MODEL_USE_KERNELS
                    double acc = (double)bhg[h] + (double)wubu_kdot_f32(wr, xnt, D);
#else
                    double acc = (double)bhg[h];
                    for (size_t j = 0; j < D; j++) acc += (double)wr[j] * (double)xnt[j];
#endif
                    double g = sigmoid_d(acc);
                    hg_s[t * H + h] = (float)g;
                    for (size_t j = 0; j < DH; j++) yt[h * DH + j] = (float)((double)yt[h * DH + j] * g);
                }
            }
        }
        if (vres_on) {
            if (s == 0u) {
                memcpy(v0_buf, dt1_bk, TDb * sizeof(float));
            } else {
                const double av = sigmoid_d((double)lp[m->lo_vres_alpha]);
                for (size_t i = 0; i < TDb; i++) {
                    dt1_bk[i] = (float)((double)dt1_bk[i] + av * (double)v0_buf[i]);
                }
            }
        }
        wubu_model_gemm(TB, D, D, dt1_bk, false, w_out, true, x1_l, false, &tcfg, NULL);
        if (m->mp2s_ctx)
            wubu_mp2s_observe_cin((WuBuMp2sState *)m->mp2s_ctx, p, WUBU_MP2S_W_OUT,
                                  dt1_bk, TB, D);
        if (rscale_on) {
            const float *rssm = lp + m->lo_res_ssm;
            float *sout = ssm_out_all + sscr * TDb;
            memcpy(sout, x1_l, TDb * sizeof(float));
            for (size_t t = 0; t < TB; t++) {
                for (size_t j = 0; j < D; j++) {
                    x1_l[t * D + j] = xl[t * D + j] + g_bp_res_alpha * rssm[j] * sout[t * D + j];
                }
            }
        } else {
            for (size_t i = 0; i < TDb; i++) x1_l[i] = xl[i] + g_bp_res_alpha * x1_l[i];
        }
        if (delta_on) {
            for (size_t i = 0; i < TDb; i++) x1_l[i] += g_bp_res_alpha * d_tmp_out[i];
        }

        if (!layer_ssm && attn_on && m->cfg.mla_rank > 0u && m->lo_mla_w_dkv != SIZE_MAX) {
            float  *xn_a   = (float *)malloc(TDb * sizeof(float));
            float  *rrms_a = (float *)malloc(TB * sizeof(float));
            double *xdp    = (double *)malloc(TDb * sizeof(double));
            double *odp    = (double *)malloc(TDb * sizeof(double));
            size_t  wpk_n  = mla_pack_elems(m);
            double *wpk    = (double *)malloc(wpk_n * sizeof(double));
            if (!xn_a || !rrms_a || !xdp || !odp || !wpk) {
                free(xn_a); free(rrms_a); free(xdp); free(odp); free(wpk);
                if (attn_caches) {
                    for (size_t ss = 0; ss < S_alloc; ss++) wubu_ball_attn_cache_free(attn_caches[ss]);
                    free(attn_caches);
                }
                if (doc_reset_mask && doc_reset_mask != doc_reset_stack) free(doc_reset_mask);
                if (owns_buf) free(buf);
                return 0.0;
            }
            if (m->cfg.hyp_rmsnorm != 0u)
                hyp_rmsnorm_fwd(x1_l, lp + m->lo_ln_attn, xn_a, rrms_a, TB, D, c,
                                wubu_ball_norm_limit(&m->cfg), m->cfg.fastpath);
            else
                rmsnorm_fwd(x1_l, lp + m->lo_ln_attn, xn_a, rrms_a, TB, D, m->cfg.fastpath);
            for (size_t i = 0; i < TDb; i++) xdp[i] = (double)xn_a[i];
            double *wdkv = NULL, *wuk = NULL, *wuv = NULL, *wkr = NULL;
            double *wq = NULL, *wo = NULL, *lb = NULL;
            mla_pack_f32_to_f64(m, lp, wpk, &wdkv, &wuk, &wuv, &wkr, &wq, &wo, &lb);
            WuBuMlaAttnCfg mc = fill_mla_cfg(&m->cfg);
            WuBuBallAttnCache *ac = NULL;
            int arc = wubu_mla_attn_forward(&mc, xdp, wdkv, wuk, wuv, wkr, wq, wo, lb,
                                            TB, odp, (attn_caches && !is_det) ? &ac : NULL);
            if (arc != 0) {
                free(xn_a); free(rrms_a); free(xdp); free(odp); free(wpk);
                if (attn_caches) {
                    for (size_t ss = 0; ss < S_alloc; ss++) wubu_ball_attn_cache_free(attn_caches[ss]);
                    free(attn_caches);
                }
                if (doc_reset_mask && doc_reset_mask != doc_reset_stack) free(doc_reset_mask);
                if (owns_buf) free(buf);
                return 0.0;
            }
            for (size_t i = 0; i < TDb; i++) dt1_bk[i] = (float)odp[i];
            if (attn_caches && !is_det) {
                wubu_mla_attn_cache_set_norm(ac, x1_l, xn_a, rrms_a, TB, D);
                attn_caches[sscr] = ac;
            }
            free(xn_a); free(rrms_a); free(xdp); free(odp); free(wpk);
            for (size_t i = 0; i < TDb; i++) x1_l[i] += g_bp_res_alpha * dt1_bk[i];
        } else if (!layer_ssm && attn_on) {
            WuBuBallAttnCfg acfg;
            fill_attn_cfg(&acfg, &m->cfg);
            if (m->cfg.attn_qk_norm != 0u) acfg.qk_scale = lp + m->lo_qk_scale_attn;
            if (m->lo_diff_lambda_attn != SIZE_MAX) {
                acfg.attn_diff    = 1;
                acfg.diff_lambda  = lp + m->lo_diff_lambda_attn;
                acfg.d_diff_lambda = NULL;
            }
            if (m->lo_attn_mix_logit != SIZE_MAX) {
                acfg.mix_scale = sigmoid_d((double)lp[m->lo_attn_mix_logit]);
            }
            double abn2 = 0.0;
            WuBuBallAttnCache *ac = NULL;
            int arc = wubu_ball_attn_forward(&acfg, x1_l,
                                             lp + m->lo_ln_attn,
                                             lp + m->lo_w_q, lp + m->lo_w_k,
                                             lp + m->lo_w_v, lp + m->lo_w_o,
                                             lp + m->lo_alpha_c_attn,
                                             lp + m->lo_log_beta_attn,
                                             TB, dt1_bk, &abn2,
                                             (attn_caches && !is_det) ? &ac : NULL);
            if (arc != 0) {
                if (attn_caches) {
                    for (size_t ss = 0; ss < S_alloc; ss++) wubu_ball_attn_cache_free(attn_caches[ss]);
                    free(attn_caches);
                }
                if (doc_reset_mask && doc_reset_mask != doc_reset_stack) free(doc_reset_mask);
        if (owns_buf) free(buf);
                BLT_PATCH_FREE();
                return 0.0;
            }
            if (abn2 > max_bn2) max_bn2 = abn2;
            if (attn_caches && !is_det) attn_caches[sscr] = ac;
            if (wubu_attn_entropy_floor_eff(&m->cfg) > 0.0 && ac) {
                WuBuBallAttnEntropy es;
                if (wubu_ball_attn_entropy_stats(ac, &es) == 0) {
                    attn_entropy_penalty += (double)m->cfg.attn_entropy_weight * es.hinge_mean;
                    attn_collapse_rows += (uint64_t)es.collapse_rows;
                }
            }
            for (size_t i = 0; i < TDb; i++) x1_l[i] += g_bp_res_alpha * dt1_bk[i];
        }

        if (layer_ssm && ssm_hyb_all) {
            WuBuBallSsmCfg scfg;
            wubu_ssm_layer_cfg(&m->cfg, c, &scfg);
            double *spb = (double *)malloc(8u * D * sizeof(double));
            double *sxd = (double *)malloc(TDb * sizeof(double));
            double *syd = (double *)malloc(TDb * sizeof(double));
            WuBuBallSsmState sst;
            bool ssm_ok = (spb != NULL && sxd != NULL && syd != NULL);
            if (ssm_ok && wubu_ball_ssm_state_init(&sst, &scfg) != 0) ssm_ok = false;
            if (ssm_ok) {
                WuBuBallSsmParams sp;
                wubu_ssm_layer_params(m, lp, spb, &sp);
                for (size_t i = 0; i < TDb; i++) sxd[i] = (double)xc_l[i];
                int ssm_frc = -1;
                if (m->cfg.nested_balls > 1u && m->lo_ssm_nested_curv != SIZE_MAX) {
                    uint32_t nb = m->cfg.nested_balls;
                    double curv[WUBU_BALL_SSM_MAX_NESTED];
                    double gate[WUBU_BALL_SSM_MAX_NESTED];
                    if (nb > WUBU_BALL_SSM_MAX_NESTED) nb = WUBU_BALL_SSM_MAX_NESTED;
                    if (wubu_ball_ssm_golden_chain(scfg.curvature, nb, curv, NULL) == 0) {
                        for (uint32_t k = 0; k < nb; k++) {
                            curv[k] *= exp((double)lp[m->lo_ssm_nested_curv + k]);
                            gate[k] = (double)lp[m->lo_ssm_nested_gate + k];
                        }
                        WuBuBallSsmNested nested = { nb, curv, gate };
                        ssm_frc = wubu_ball_ssm_nested_forward(&scfg, &sp, &nested,
                                                               sxd, TB, syd);
                    }
                } else {
                    ssm_frc = wubu_ball_ssm_forward_recurrent(&scfg, &sp, sxd, TB,
                                                              &sst, syd);
                }
                if (ssm_frc == 0) {
                    float *so = ssm_hyb_all + sscr * TDb;
                    for (size_t i = 0; i < TDb; i++) {
                        so[i] = (float)syd[i];
                        x1_l[i] += g_bp_res_alpha * so[i];
                    }
                }
            }
            if (ssm_ok) wubu_ball_ssm_state_free(&sst);
            free(spb); free(sxd); free(syd);
        }

        if (bp_cap_this) wubu_bp_store(g_bp_attn_buf, (uint32_t)l, x1_l, TB, D);

        if (m->cfg.hyp_rmsnorm != 0u)
            hyp_rmsnorm_fwd(x1_l, ln2, xn2_l, rrms2_l, TB, D, c,
                            wubu_ball_norm_limit(&m->cfg), m->cfg.fastpath);
        else
            rmsnorm_fwd(x1_l, ln2, xn2_l, rrms2_l, TB, D, m->cfg.fastpath);
        if (g_ffn_capture_buf && p < g_ffn_capture_layers && g_ffn_capture_dim == D) {
            size_t have = g_ffn_capture_rows[p];
            size_t cap = g_ffn_capture_cap;
            for (size_t t = 0; t < TB && have < cap; t++, have++) {
                memcpy(g_ffn_capture_buf + ((size_t)p * cap + have) * D,
                       xn2_l + t * D, D * sizeof(float));
            }
            g_ffn_capture_rows[p] = have;
        }
        if (m->cfg.curv_moe_experts > 0u) {
            wubu_moe_capture_set_layer((uint32_t)l);
            WuBuCurvMoECfg moe_cfg;
            WuBuCurvMoEParams moe_par;
            WuBuCurvMoECache *moe_cache = NULL;
            if (wubu_curv_moe_layer_setup(m, p, l, lp, &moe_cfg, &moe_par, c) == 0 &&
                wubu_curv_moe_forward(&moe_cfg, &moe_par, x1_l, xn2_l, TB,
                                      x_next, &moe_cache) == 0) {
                for (size_t i = 0; i < TDb; i++) x_next[i] = x1_l[i] + g_bp_res_alpha * x_next[i];
                if (moe_cache) curv_bal_loss += wubu_curv_moe_aux_loss(moe_cache);
                if (moe_cache && g_curv_moe_loads_out &&
                    g_curv_moe_loads_e == moe_cfg.n_experts && p < (size_t)WUBU_MODEL_MAX_LAYERS) {
                    uint64_t ltmp[256];
                    size_t nn = wubu_curv_moe_loads(moe_cache, ltmp, 256u);
                    for (size_t ee = 0; ee < nn; ee++)
                        g_curv_moe_loads_out[p * (size_t)moe_cfg.n_experts + ee] += (double)ltmp[ee];
                }
            } else {
                for (size_t i = 0; i < TDb; i++) x_next[i] = x1_l[i];
            }
            if (moe_cache) wubu_curv_moe_cache_free(moe_cache);
        } else {
        wubu_model_gemm(TB, F, D, xn2_l, false, w_gate, true, g_l,  false, &tcfg, NULL);
        wubu_model_gemm(TB, F, D, xn2_l, false, w_up,   true, up_l, false, &tcfg, NULL);
        if (m->mp2s_ctx) {
            wubu_mp2s_observe_cin((WuBuMp2sState *)m->mp2s_ctx, p, WUBU_MP2S_W_GATE,
                                  xn2_l, TB, D);
            wubu_mp2s_observe_cin((WuBuMp2sState *)m->mp2s_ctx, p, WUBU_MP2S_W_UP,
                                  xn2_l, TB, D);
        }
        if (m->cfg.ffn_act == 1u) {
            for (size_t i = 0; i < TFb; i++) {
                float gv = g_l[i];
                m_l[i] = (gv > 0.0f ? gv : 0.0f) * up_l[i];
            }
        } else if (m->cfg.ffn_act == 2u) {
            wubu_geglu_fwd(g_l, up_l, m_l, TFb);
        } else if (m->cfg.ffn_act == 3u) {
            wubu_relu2_fwd(g_l, up_l, m_l, TFb);
        } else if (m->cfg.fast_silu != 0u) {
            wubu_fast_silu_gate_fwd(g_l, up_l, m_l, TFb);
        } else {
            wubu_swiglu_fwd_simd(g_l, up_l, m_l, TFb);
        }
        if (m->cfg.ffn_topk > 0u && (size_t)m->cfg.ffn_topk < F) {
            uint8_t *tmask = (uint8_t *)malloc(TFb);
            if (tmask) {
                wubu_ffn_topk_mask(m_l, TB, F, m->cfg.ffn_topk, tmask);
                for (size_t i = 0; i < TFb; i++) if (!tmask[i]) m_l[i] = 0.0f;
                free(tmask);
            }
        }
        wubu_model_gemm(TB, D, F, m_l, false, w_down, true, x_next, false, &tcfg, NULL);
        if (m->mp2s_ctx)
            wubu_mp2s_observe_cin((WuBuMp2sState *)m->mp2s_ctx, p, WUBU_MP2S_W_DOWN,
                                  m_l, TB, F);
        if (rscale_on) {
            const float *rffn = lp + m->lo_res_ffn;
            float *fout = ffn_out_all + sscr * TDb;
            memcpy(fout, x_next, TDb * sizeof(float));
            for (size_t t = 0; t < TB; t++) {
                for (size_t j = 0; j < D; j++) {
                    x_next[t * D + j] = x1_l[t * D + j] + g_bp_res_alpha * rffn[j] * fout[t * D + j];
                }
            }
        } else {
            for (size_t i = 0; i < TDb; i++) x_next[i] = x1_l[i] + g_bp_res_alpha * x_next[i];
        }
        }
        if (bp_cap_this) wubu_bp_store(g_bp_ffn_buf, (uint32_t)l, x_next, TB, D);
        if (curv_r_off != SIZE_MAX) {
            WuBuCurvRouterCfg rcfg;
            rcfg.topk = m->cfg.curv_router;
            rcfg.curv_max = (double)m->cfg.curv_router_curv_max;
            rcfg.curv_lo = (double)m->cfg.curv_router_curv_lo;
            rcfg.eps = 1e-12;
            float *xin = xr_in + sscr * TDb;
            memcpy(xin, x_next, TDb * sizeof(float));
            WuBuCurvRouterStats rst;
            memset(&rst, 0, sizeof(rst));
            (void)wubu_curv_router_forward(&rcfg, xin, xn1_l, lp + curv_r_off,
                                           TB, D, H, x_next, NULL, &rst);
            float *rl = xr_load + sscr * 3u;
            rl[0] = (float)rst.load[0];
            rl[1] = (float)rst.load[1];
            rl[2] = (float)rst.load[2];
            curv_bal_loss += (double)m->cfg.curv_router_bal * rst.balance_loss;
        }

        if (is_loop_end) {
            if (loop_res_on && loop_k < (int)K)
                memcpy(loop_out + (size_t)loop_k * TDb, x_next, TDb * sizeof(float));
            if (loop_early_on && loop_k == 0) {
                memcpy(early_prev, x_next, TDb * sizeof(float));
            } else if (loop_early_on && loop_k >= 1) {
                for (size_t t = 0; t < TB; t++) {
                    if (early_done[t]) continue;
                    const float *hk = x_next + t * D;
                    const float *hp = early_prev + t * D;
                    double d2 = 0.0, h2 = 0.0;
                    for (size_t j = 0; j < D; j++) {
                        double d = (double)hk[j] - (double)hp[j];
                        d2 += d * d;
                        h2 += (double)hp[j] * (double)hp[j];
                    }
                    if (sqrt(d2) / (sqrt(h2) + 1e-8) < (double)m->cfg.loop_early_eps) {
                        early_done[t] = 1u;
                        memcpy(early_frozen + t * D, hk, D * sizeof(float));
                    }
                }
                for (size_t t = 0; t < TB; t++) {
                    if (early_done[t])
                        memcpy(x_next + t * D, early_frozen + t * D, D * sizeof(float));
                    else
                        memcpy(early_prev + t * D, x_next + t * D, D * sizeof(float));
                }
            }
        }
        if (huginn_on) {
            if (slot_is_prelude[s]) {
                memcpy(anchor_buf, x_next, TDb * sizeof(float));
                memcpy(det_cur, anchor_buf, TDb * sizeof(float));
                huginn_need_seed = true;
            } else if (is_det) {
                float *tmp_det = det_cur;
                det_cur = det_next;
                det_next = tmp_det;
                huginn_need_seed = true;
            }
        }
        if (bp_cap_this) wubu_bp_store(g_bp_out_buf, (uint32_t)l, x_next, TB, D);
        if (tf_on && s + 1u < S_total) {
            const float *tfraw = lp + m->lo_tangent_flow;
            memcpy(tf_pre + (s + 1u) * TDb, x_next, TDb * sizeof(float));
            for (size_t t = 0u; t < TB; t++)
                (void)wubu_tangent_flow_forward((int)D, (int)tf_rank, tfraw,
                                                tf_pre + (s + 1u) * TDb + t * D,
                                                x_next + t * D,
                                                m->cfg.tangent_flow_gain,
                                                tf_identity);
        }
        if (transport_on && s + 1u < S_total) {
            const double c_next = wubu_layer_slot_curvature(
                m, (size_t)phys_layer[s + 1u], slot_cycle[s + 1u], slot_is_core[s + 1u]);
            const double bn_limit = wubu_ball_norm_limit(&m->cfg);
            memcpy(tr_pre + (s + 1u) * TDb, x_next, TDb * sizeof(float));
            for (size_t t = 0u; t < TB; t++)
                (void)wubu_transport_row_f32_fwd(c, c_next, x_next + t * D,
                                                 x_next + t * D, bn_limit, D);
        }
        if (nest_on && s + 1u < S_total) {
            const float *nrot = lp + m->lo_nest_rot;
            const int nident = (m->cfg.nest_transition == 2u) ? 1 : 0;
            memcpy(nest_pre + (s + 1u) * TDb, x_next, TDb * sizeof(float));
            for (size_t t = 0u; t < TB; t++) {
                (void)wubu_nest_rot_forward((int)D, nrot,
                                            nest_pre + (s + 1u) * TDb + t * D,
                                            x_next + t * D, nident);
            }
        }
    }

    if (loop_res_on && L32 < 3u) {
        const float *lw = m->params + m->off_loop_res_w;
        double maxw = -1e30, sw = 0.0, pk[WUBU_MODEL_MAX_LOOPS];
        for (uint32_t k = 0; k < K; k++) if ((double)lw[k] > maxw) maxw = (double)lw[k];
        for (uint32_t k = 0; k < K; k++) { pk[k] = exp((double)lw[k] - maxw); sw += pk[k]; }
        for (uint32_t k = 0; k < K; k++) pk[k] /= sw;
        float *dst = x_bk + S_last * TDb;
        for (size_t i = 0; i < TDb; i++) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; k++) acc += pk[k] * (double)loop_out[(size_t)k * TDb + i];
            dst[i] = (float)acc;
        }
    }


    /* ---- Inner byte unnesting decoder ---- */
    float *h_byte;
    if (!patch_mode) {
        h_byte = x_bk + S_last * TDb;
    } else if (ploc_on) {
        h_byte = dec_h;
        const float *dec_w   = m->params + m->off_patch_dec_w_out;
        const float *dec_pos = m->params + m->off_patch_dec_pos;
        const float *dcw     = m->params + m->off_patch_dec_conv_w;
        const float *dcb     = m->params + m->off_patch_dec_conv_b;
        const float *dra     = m->params + m->off_patch_dec_rec_a;
        const float *dwg     = m->params + m->off_patch_dec_w_gate;
        const float *O       = x_bk + S_last * TDb;
        for (size_t t = 0; t < T; t++) {
            const size_t pp = PATCH_OFFSET_OF(t);
            float et_map[D];
            const float *et = wubu_emb_row_view(m, (size_t)tokens[t], et_map, D);
            const float *ep = dec_pos + pp * D;
            float *ed = dec_e + t * D;
            for (size_t j = 0; j < D; j++) ed[j] = (float)((double)et[j] + (double)ep[j]);
        }
        for (size_t t = 0; t < T; t++) {
            const float *ed = dec_e + t * D;
            float *cz = dec_cz + t * D;
            float *cl = dec_cloc + t * D;
            float *sl = dec_sloc + t * D;
            const float *sl_prev = (t > 0u) ? (dec_sloc + (t - 1u) * D) : NULL;
            for (size_t j = 0; j < D; j++) {
                const float *wj = dcw + j * WUBU_MODEL_CONV_K;
                double z = (double)dcb[j];
                for (size_t k = 0; k < WUBU_MODEL_CONV_K && k <= t; k++) {
                    z += (double)wj[k] * (double)dec_e[(t - k) * D + j];
                }
                cz[j] = (float)z;
                double cval = (double)ed[j] + z * sigmoid_d(z);
                cl[j] = (float)cval;
                double a = sigmoid_d((double)dra[j]);
                double sp = sl_prev ? (double)sl_prev[j] : 0.0;
                sl[j] = (float)(a * sp + (1.0 - a) * cval);
            }
            const size_t mm = PATCH_INDEX_OF(t);
            const float *C = PATCH_LAST_OF(t)
                ? (O + mm * D)
                : ((mm == 0u) ? zero_D : (O + (mm - 1u) * D));
            float *vt = dec_v + t * D;
            for (size_t j = 0; j < D; j++) vt[j] = (float)((double)C[j] + (double)sl[j]);
        }
        wubu_model_gemm(T, D, D, dec_v,    false, dec_w, true, dec_u, false, &tcfg, NULL);
        wubu_model_gemm(T, D, D, dec_cloc, false, dwg,   true, dec_g, false, &tcfg, NULL);
        for (size_t t = 0; t < T; t++) {
            const size_t mm = PATCH_INDEX_OF(t);
            const float *C  = PATCH_LAST_OF(t)
                ? (O + mm * D)
                : ((mm == 0u) ? zero_D : (O + (mm - 1u) * D));
            const float *cl = dec_cloc + t * D;
            const float *ut = dec_u + t * D;
            float *gt       = dec_g + t * D;
            float *hb       = h_byte + t * D;
            for (size_t j = 0; j < D; j++) {
                double g = sigmoid_d((double)gt[j]);
                gt[j] = (float)g;
                double uv = (double)ut[j];
                double sil = uv * sigmoid_d(uv);
                hb[j] = (float)((double)C[j] + (double)cl[j] + g * sil);
            }
        }
    } else {
        h_byte = dec_h;
        const float *dec_w   = m->params + m->off_patch_dec_w_out;
        const float *dec_pos = m->params + m->off_patch_dec_pos;
        const float *O       = x_bk + S_last * TDb;
        for (size_t t = 0; t < T; t++) {
            const size_t mm = PATCH_INDEX_OF(t);
            const size_t pp = PATCH_OFFSET_OF(t);
            const float *C  = PATCH_LAST_OF(t)
                ? (O + mm * D)
                : ((mm == 0u) ? zero_D : (O + (mm - 1u) * D));
            if (pp == 0) memset(dec_sum, 0, D * sizeof(float));
            float et_map[D];
            const float *et = wubu_emb_row_view(m, (size_t)tokens[t], et_map, D);
            const float *ep = dec_pos + pp * D;
            float *ed = dec_e + t * D;
            const double inv_n = 1.0 / (double)(pp + 1);
            for (size_t j = 0; j < D; j++) {
                float ev = (float)((double)et[j] + (double)ep[j]);
                ed[j] = ev;
                dec_sum[j] += ev;
            }
            float *vt = dec_v + t * D;
            for (size_t j = 0; j < D; j++) vt[j] = (float)((double)C[j] + (double)dec_sum[j] * inv_n);
            float *ut = dec_u + t * D;
            matvec_f32(dec_w, vt, ut, D, D);
            float *hb = h_byte + t * D;
            for (size_t j = 0; j < D; j++) {
                double uv = (double)ut[j];
                double sil = uv * sigmoid_d(uv);
                hb[j] = (float)((double)C[j] + (double)ed[j] + sil);
            }
        }
    }

    const float *ln_f = m->params + m->off_ln_f;
    const float *lm_w = (lm_factor || m->off_lm_w == SIZE_MAX) ? NULL : (m->params + m->off_lm_w);
    const float *lm_up = lm_factor ? (m->params + m->off_lm_up) : NULL;
    const float *lm_dn = lm_factor ? (m->params + m->off_lm_dn) : NULL;
    const float *lm_b = m->params + m->off_lm_b;

    if (m->cfg.hyp_rmsnorm != 0u)
        hyp_rmsnorm_fwd(h_byte, ln_f, xf, rrmsf, T, D, wubu_layer_curvature(m, 0u),
                        wubu_ball_norm_limit(&m->cfg), m->cfg.fastpath);
    else
        rmsnorm_fwd(h_byte, ln_f, xf, rrmsf, T, D, m->cfg.fastpath);
    /* Hyperbolic VAE bottleneck on the final hidden state:
     * h -> exp_0(log_0(mu) + sigma*eps) on the ball with mu the ball
     * projection of h, plus the closed-form Poincare prior KL added to the
     * loss.  Eval/decode uses the deterministic bottleneck mean mu. */
    double ball_vae_loss = 0.0;
    float *ball_vae_in = NULL;
    double *ball_vae_mu = NULL, *ball_vae_vnoise = NULL;
    if (m->cfg.ball_vae_weight > 0.0f && !grad_accum && T > 0u && D > 0u) {
        /* Deterministic bottleneck mean at eval/decode: mu = proj_ball(h/sqrt(D)). */
        const double vc = wubu_layer_curvature(m, 0u);
        const double vs = 1.0 / sqrt((double)D);
        const double vsig = (double)m->cfg.ball_vae_sigma;
        double *xr = (double *)malloc(D * sizeof(double));
        double *mu = (double *)malloc(D * sizeof(double));
        if (xr && mu) {
            double ld_acc = 0.0;
            int ld_ok = 1;
            for (size_t t = 0; t < T; t++) {
                float *xt = xf + t * D;
                for (size_t j = 0; j < D; j++) xr[j] = (double)xt[j] * vs;
                wubu_lorentz_project_to_ball(vc, xr, mu, D);
                for (size_t j = 0; j < D; j++) xt[j] = (float)mu[j];
                double ld = wubu_hvae_log_density(vc, mu, mu, vsig, D);
                if (!isfinite(ld)) { ld_ok = 0; break; }
                ld_acc += ld;
            }
            if (ld_ok) g_vae_last_log_density = ld_acc / (double)T;
        }
        free(xr);
        free(mu);
    }
    if (m->cfg.ball_vae_weight > 0.0f && grad_accum && T > 0u && D > 0u) {
        ball_vae_in = (float *)malloc(T * D * sizeof(float));
        ball_vae_mu = (double *)malloc(T * D * sizeof(double));
        ball_vae_vnoise = (double *)malloc(T * D * sizeof(double));
        if (!ball_vae_in || !ball_vae_mu || !ball_vae_vnoise) {
            free(ball_vae_in); ball_vae_in = NULL;
            free(ball_vae_mu); ball_vae_mu = NULL;
            free(ball_vae_vnoise); ball_vae_vnoise = NULL;
        } else {
            memcpy(ball_vae_in, xf, T * D * sizeof(float));
            double vae_bn2 = 0.0;
            const uint64_t vae_seed = (uint64_t)m->step * 0x9E3779B97F4A7C15ULL +
                                      0xD1B54A32D192ED03ULL;
            const double vkl = wubu_ball_vae_forward(
                wubu_layer_curvature(m, 0u), xf, T, D, (double)m->cfg.ball_vae_sigma,
                vae_seed, ball_vae_mu, ball_vae_vnoise, &vae_bn2);
            if (!isfinite(vkl) || !isfinite(vae_bn2)) {
                memcpy(xf, ball_vae_in, T * D * sizeof(float));
                free(ball_vae_in); ball_vae_in = NULL;
                free(ball_vae_mu); ball_vae_mu = NULL;
                free(ball_vae_vnoise); ball_vae_vnoise = NULL;
            } else {
                ball_vae_loss = (double)m->cfg.ball_vae_weight * vkl;
                if (vae_bn2 > max_bn2) max_bn2 = vae_bn2;
                /* Wrapped-normal log density of the sampled latent: the live
                 * contract consumes it to guard non-finite samples. */
                const double vc2 = wubu_layer_curvature(m, 0u);
                const double vsig2 = (double)m->cfg.ball_vae_sigma;
                double *zrow = (double *)malloc(D * sizeof(double));
                double ld_acc = 0.0;
                int ld_ok = (zrow != NULL);
                if (zrow) {
                    for (size_t t = 0; t < T; t++) {
                        for (size_t j = 0; j < D; j++)
                            zrow[j] = (double)xf[t * D + j];
                        double ld = wubu_hvae_log_density(vc2, zrow,
                                                          ball_vae_mu + t * D,
                                                          vsig2, D);
                        if (!isfinite(ld)) { ld_ok = 0; break; }
                        ld_acc += ld;
                    }
                    free(zrow);
                }
                if (!ld_ok) {
                    memcpy(xf, ball_vae_in, T * D * sizeof(float));
                    free(ball_vae_in); ball_vae_in = NULL;
                    free(ball_vae_mu); ball_vae_mu = NULL;
                    free(ball_vae_vnoise); ball_vae_vnoise = NULL;
                    ball_vae_loss = 0.0;
                } else {
                    g_vae_last_log_density = ld_acc / (double)T;
                }
            }
        }
    }
    if (out_hidden) memcpy(out_hidden, xf, T * D * sizeof(float));
    if (geo_on) {
        const float *emb_geo = m->params + m->off_emb;
        float *emb_geo_map = wubu_ep_embed_on(&m->cfg) ? wubu_ep_emb_table(m) : NULL;
        if (emb_geo_map) emb_geo = emb_geo_map;
        const double g_tau = wubu_geo_tau_from_raw(&m->cfg, (double)m->params[m->off_geo_tau]);
        const double g_curv = wubu_geo_curvature(m);
        (void)wubu_geo_logits_fwd(xf, emb_geo, T, V, D, g_curv, g_tau,
                                  wubu_geo_max_sqdist(&m->cfg), logits);
        free(emb_geo_map);
    } else if (lm_factor) {
        const size_t Rlm = (size_t)m->cfg.lm_rank;
        float *hr = (float *)malloc(T * Rlm * sizeof(float));
        if (!hr) {
            free(enc_work);
            if (attn_caches) {
                for (size_t ss = 0; ss < S_alloc; ss++) wubu_ball_attn_cache_free(attn_caches[ss]);
                free(attn_caches);
            }
            if (doc_reset_mask && doc_reset_mask != doc_reset_stack) free(doc_reset_mask);
            if (owns_buf) free(buf);
            BLT_PATCH_FREE();
            return 0.0;
        }
        wubu_model_gemm(T, Rlm, D, xf, false, lm_up, true, hr, false, &tcfg, NULL);
        wubu_model_gemm(T, V, Rlm, hr, false, lm_dn, true, logits, false, &tcfg, NULL);
        free(hr);
    } else if (m->cfg.euclidparam_readout != 0u) {
        (void)wubu_ep_lm_head_fwd(m, xf, T, logits);
    } else {
        wubu_model_gemm(T, V, D, xf, false, lm_w, true, logits, false, &tcfg, NULL);
    }

    /* Optional Lorentz hyperboloid readout branch, mixed with the Poincare logits. */
    const bool lorentz_on = (m->cfg.lorentz_readout != 0u) && !lm_factor &&
                            (m->off_lm_w != SIZE_MAX || m->cfg.geodesic_decode != 0u);
    float *lor_scores = NULL, *lor_base = NULL;
    if (lorentz_on) {
        if (grad_accum) {
            lor_scores = (float *)malloc(T * V * sizeof(float));
            lor_base   = (float *)malloc(T * V * sizeof(float));
            if (lor_scores && lor_base) {
                wubu_lorentz_mix_rows(m, xf, T, logits, lor_base, lor_scores, NULL, NULL);
            } else {
                free(lor_scores); free(lor_base);
                lor_scores = NULL; lor_base = NULL;
            }
        } else {
            wubu_lorentz_mix_rows(m, xf, T, logits, NULL, NULL, NULL, NULL);
        }
    }

    const double softcap = (m->cfg.logit_softcap > 0.0f) ? (double)m->cfg.logit_softcap : 0.0;

    if (out_all_logits) {
        for (size_t t = 0; t < T; t++) {
            for (size_t v = 0; v < V; v++) {
                double z = (double)logits[t * V + v] + (double)lm_b[v];
                if (softcap > 0.0) z = softcap * tanh(z / softcap);
                out_all_logits[t * V + v] = (float)z;
            }
        }
    }

    if (out_last_logits) {
        const float *lt_last = logits + (T - 1) * V;
        for (size_t v = 0; v < V; v++) {
            double z = (double)lt_last[v] + (double)lm_b[v];
            if (softcap > 0.0) z = softcap * tanh(z / softcap);
            out_last_logits[v] = (float)z;
        }
        if (!grad_accum) {
            if (out_max_ball_norm2) *out_max_ball_norm2 = max_bn2;
            if (attn_caches) {
                for (size_t ss = 0; ss < S_alloc; ss++) wubu_ball_attn_cache_free(attn_caches[ss]);
                free(attn_caches);
            }
            free(enc_work);
            if (doc_reset_mask && doc_reset_mask != doc_reset_stack) free(doc_reset_mask);
        if (owns_buf) free(buf);
            BLT_PATCH_FREE();
            return 0.0;
        }
    }

    double total_loss = 0.0;
    if (attn_entropy_penalty > 0.0) total_loss += attn_entropy_penalty;
    if (attn_collapse_rows > 0u) wubu_model_attn_collapse_add(attn_collapse_rows);
    double lm_b_snap[WUBU_MODEL_MAX_VOCAB];
    if (grad_accum && ce_scale != 1.0f) {
        for (size_t v = 0; v < V; v++) lm_b_snap[v] = grad_accum[m->off_lm_b + v];
    }
    const double inv_T = last_pos_only ? 1.0 : (1.0 / (double)T);
    const double zl = (include_z_loss && !last_pos_only && m->cfg.z_loss > 0.0f) ? (double)m->cfg.z_loss : 0.0;
    float bias_zero[WUBU_MODEL_MAX_VOCAB];
    float bias_row[WUBU_MODEL_MAX_VOCAB];
    const bool bias_eval = (!grad_accum && m->logit_bias_fn);
    if (bias_eval) memset(bias_zero, 0, V * sizeof(float));
    for (size_t t = 0; t < T; t++) {
        if (last_pos_only && t + 1u < T) continue;
        if (bias_eval) {
            for (size_t v = 0; v < V; v++) {
                double z = (double)logits[t * V + v] + (double)lm_b[v];
                if (softcap > 0.0) z = softcap * tanh(z / softcap);
                bias_row[v] = (float)z;
            }
            (void)m->logit_bias_fn(m->logit_bias_user, tokens, t + 1u,
                                   m->logit_bias_gain, bias_row, (uint32_t)V);
            total_loss += wubu_softmax_ce_row_simd(
                bias_row, bias_zero, V, tokens[t + 1], 0.0, zl, inv_T,
                NULL, m->cfg.fastpath);
        } else {
            total_loss += wubu_softmax_ce_row_simd(
                logits + t * V, lm_b, V, tokens[t + 1], softcap, zl, inv_T,
                grad_accum ? (grad_accum + m->off_lm_b) : NULL, m->cfg.fastpath);
        }
    }
    if (last_pos_only && T > 1u && grad_accum) {
        memset(logits, 0, (T - 1u) * V * sizeof(float));
    }
    if (ce_scale != 1.0f) {
        for (size_t i = 0; i < T * V; i++) logits[i] *= ce_scale;
        total_loss *= (double)ce_scale;
        if (grad_accum) {
            for (size_t v = 0; v < V; v++) {
                double delta = grad_accum[m->off_lm_b + v] - lm_b_snap[v];
                grad_accum[m->off_lm_b + v] = lm_b_snap[v] + delta * (double)ce_scale;
            }
        }
    }
    if (ext_logit_grad && grad_accum) {
        for (size_t v = 0; v < V; v++) {
            double gb = 0.0;
            for (size_t t = 0; t < T; t++) gb += (double)ext_logit_grad[t * V + v];
            grad_accum[m->off_lm_b + v] += gb;
        }
        for (size_t i = 0; i < T * V; i++) logits[i] += ext_logit_grad[i];
    }

    if (out_max_ball_norm2) *out_max_ball_norm2 = max_bn2;


    /* ---- Multi-Token Prediction forward loss (when enabled) ---- */
    double mtp_loss = 0.0;
    float *mtp_buf = NULL;
    float *m_hm_all = NULL, *m_hn = NULL, *m_cat = NULL, *m_z = NULL, *m_hm = NULL;
    float *m_logits = NULL, *m_rrms = NULL, *m_dhm = NULL, *m_dz = NULL;
    float *m_dcat = NULL, *m_dhn = NULL, *m_dhcarry = NULL, *m_dw = NULL;
    double mtp_w_k[WUBU_MODEL_MAX_MTP_STEPS];
    memset(mtp_w_k, 0, sizeof(mtp_w_k));
    if (mtp_on) {
        double denom = 0.0;
        for (uint32_t k = 0; k + 1u < Kmtp; k++) {
            double d = (double)(k + 1u);
            double w = (m->cfg.mtp_depth_decay > 0.0f) ? pow(d, -(double)m->cfg.mtp_depth_decay) : 1.0;
            mtp_w_k[k] = w;
            denom += w;
        }
        if (denom > 0.0) {
            for (uint32_t k = 0; k + 1u < Kmtp; k++)
                mtp_w_k[k] = mtp_w_eff * mtp_w_k[k] / denom;
        }
    }

    if (mtp_on) {
        const size_t heads = (size_t)Kmtp - 1u;
        const size_t m_w = (V * D > 2u * D * D) ? (V * D) : (2u * D * D);
        size_t mfloats = heads * TD + TD + 2u * TD + TD + TD + TV + T +
                         5u * TD + 2u * TD + m_w + 16u;
        mtp_buf = (float *)malloc(mfloats * sizeof(float));
        if (!mtp_buf) {
            free(enc_work);
            if (attn_caches) {
                for (size_t ss = 0; ss < S_alloc; ss++) wubu_ball_attn_cache_free(attn_caches[ss]);
                free(attn_caches);
            }
            if (doc_reset_mask && doc_reset_mask != doc_reset_stack) free(doc_reset_mask);
        if (owns_buf) free(buf);
            BLT_PATCH_FREE();
            return 0.0;
        }
        size_t mp = 0;
        m_hm_all  = mtp_buf + mp; mp += heads * TD;
        m_hn      = mtp_buf + mp; mp += TD;
        m_cat     = mtp_buf + mp; mp += 2u * TD;
        m_z       = mtp_buf + mp; mp += TD;
        m_hm      = mtp_buf + mp; mp += TD;
        m_logits  = mtp_buf + mp; mp += TV;
        m_rrms    = mtp_buf + mp; mp += T;
        m_dhm     = mtp_buf + mp; mp += TD;
        m_dz      = mtp_buf + mp; mp += TD;
        m_dcat    = mtp_buf + mp; mp += 2u * TD;
        m_dhn     = mtp_buf + mp; mp += TD;
        m_dhcarry = mtp_buf + mp; mp += TD;
        m_dw      = mtp_buf + mp; mp += m_w;
        (void)mp;

        for (uint32_t k = 0; k + 1u < Kmtp; k++) {
            const size_t Tk = T - (size_t)(k + 1u);
            const float *hp = m->params + m->off_mtp + (size_t)k * m->mtp_stride;
            const float *h_ln     = hp + m->mo_ln;
            const float *h_w_proj = hp + m->mo_w_proj;
            const float *h_w_head = (m->cfg.mtp_tie_head != 0u) ? lm_w : (hp + m->mo_w_head);
            const float *h_bias   = (m->cfg.mtp_tie_head != 0u) ? lm_b : (hp + m->mo_bias);
            const float *h_in = (m->cfg.mtp_seq != 0u && k > 0u) ? (m_hm_all + (size_t)(k - 1u) * TD) : xf;

            rmsnorm_fwd(h_in, h_ln, m_hn, m_rrms, Tk, D, m->cfg.fastpath);
            for (size_t t = 0; t < Tk; t++) {
                float emap[D];
                const float *et = wubu_emb_row_view(m, (size_t)tokens[t + k + 1u], emap, D);
                memcpy(m_cat + t * 2u * D, m_hn + t * D, D * sizeof(float));
                memcpy(m_cat + t * 2u * D + D, et, D * sizeof(float));
            }
            wubu_model_gemm(Tk, D, 2u * D, m_cat, false, h_w_proj, true, m_z, false, &tcfg, NULL);
            for (size_t i = 0; i < Tk * D; i++) {
                double zv = (double)m_z[i];
                m_hm[i] = (float)(zv * sigmoid_d(zv));
            }
            memcpy(m_hm_all + (size_t)k * TD, m_hm, Tk * D * sizeof(float));
            if (m->cfg.mtp_tie_head != 0u && lm_factor) {
                const size_t Rlm = (size_t)m->cfg.lm_rank;
                float *mr = (float *)malloc(Tk * Rlm * sizeof(float));
                if (!mr) { free(mtp_buf); free(enc_work); if (attn_caches) { for (size_t ss = 0; ss < S_alloc; ss++) wubu_ball_attn_cache_free(attn_caches[ss]); free(attn_caches); } if (owns_buf) free(buf); return 0.0; }
                wubu_model_gemm(Tk, Rlm, D, m_hm, false, lm_up, true, mr, false, &tcfg, NULL);
                wubu_model_gemm(Tk, V, Rlm, mr, false, lm_dn, true, m_logits, false, &tcfg, NULL);
                free(mr);
            } else {
                wubu_model_gemm(Tk, V, D, m_hm, false, h_w_head, true, m_logits, false, &tcfg, NULL);
            }
            double lk = 0.0;
            for (size_t t = 0; t < Tk; t++) {
                float *lt = m_logits + t * V;
                double mx = -1e30;
                for (size_t v = 0; v < V; v++) {
                    double val = (double)lt[v] + (double)h_bias[v];
                    lt[v] = (float)val;
                    if (val > mx) mx = val;
                }
                double sum_e = 0.0;
                for (size_t v = 0; v < V; v++) {
                    double e = exp((double)lt[v] - mx);
                    lt[v] = (float)e;
                    sum_e += e;
                }
                uint8_t tgt = tokens[t + k + 2u];
                double pt = (double)lt[tgt] / sum_e;
                lk -= log(pt > 1e-30 ? pt : 1e-30);
            }
            mtp_loss += mtp_w_k[k] * lk / (double)Tk;
        }
    }

    /* Wave 4B: Differentiable patch-length regularizer + learnable entropy bias (W2500-1010, W2500-1011) */
    if (patch_mode && (m->cfg.patch_len_reg > 0.0f || m->off_patch_ent_bias != SIZE_MAX)) {
        double target_rate = 1.0 / (double)P;
        double bias_val = (m->off_patch_ent_bias != SIZE_MAX) ? (double)m->params[m->off_patch_ent_bias] : 0.0;
        double mean_gate = sigmoid_d(bias_val);
        double diff_r = mean_gate - target_rate;
        double lam_r = (m->cfg.patch_len_reg > 0.0f) ? (double)m->cfg.patch_len_reg : 1e-4;
        conf_reg_loss += lam_r * diff_r * diff_r;
        if (grad_accum && m->off_patch_ent_bias != SIZE_MAX) {
            grad_accum[m->off_patch_ent_bias] += 2.0 * lam_r * diff_r * mean_gate * (1.0 - mean_gate);
        }
    }
    const bool ball_infonce_on = (!euc && m->cfg.ball_infonce_weight > 0.0f &&
                                  m->cfg.ball_infonce_temp > 0.0f &&
                                  m->cfg.ball_infonce_stride > 0u &&
                                  T > (size_t)m->cfg.ball_infonce_stride);
    double ball_infonce_loss = 0.0;
    float *ball_infonce_dh = NULL;
    if (ball_infonce_on) {
        if (grad_accum) {
            ball_infonce_dh = (float *)calloc(T * D, sizeof(float));
            if (ball_infonce_dh)
                ball_infonce_loss = ball_infonce_objective(m, xf, T, D,
                                                           doc_reset_mask,
                                                           ball_infonce_dh);
        } else {
            ball_infonce_loss = ball_infonce_objective(m, xf, T, D,
                                                       doc_reset_mask, NULL);
        }
    }
        /* On-manifold ball flow-matching auxiliary objective (training only). */
    double ball_flow_loss = 0.0;
    float *ball_flow_dh = NULL;
    if (m->cfg.ball_flow_weight > 0.0f && grad_accum && m->off_flow_w != SIZE_MAX &&
        D > 0u && T > 0u) {
        ball_flow_dh = (float *)calloc(T * D, sizeof(float));
        double *fgw = (double *)calloc(D * D, sizeof(double));
        double *fgb = (double *)calloc(D, sizeof(double));
        double *fgwt = (double *)calloc(D, sizeof(double));
        if (ball_flow_dh && fgw && fgb && fgwt) {
            double ball_off = 0.0;
            uint64_t fseed = (uint64_t)m->step * 0x9E3779B97F4A7C15ULL +
                             0xBF58476D1CE4E5B9ULL;
            double fl = wubu_ball_flow_loss_bwd(
                m->params + m->off_flow_w, m->params + m->off_flow_b,
                m->params + m->off_flow_wt, xf, T, D,
                wubu_layer_curvature(m, 0u), (double)m->cfg.ball_flow_noise,
                fseed, (int)m->cfg.ball_flow_steps,
                fgw, fgb, fgwt, ball_flow_dh, 1, &ball_off);
            if (isfinite(fl) && ball_off <= 1e-6) {
                const double wgt = (double)m->cfg.ball_flow_weight;
                ball_flow_loss = wgt * fl;
                for (size_t i = 0; i < D * D; i++)
                    grad_accum[m->off_flow_w + i] += wgt * fgw[i];
                for (size_t i = 0; i < D; i++) {
                    grad_accum[m->off_flow_b + i]  += wgt * fgb[i];
                    grad_accum[m->off_flow_wt + i] += wgt * fgwt[i];
                }
                for (size_t i = 0; i < T * D; i++) ball_flow_dh[i] *= (float)wgt;
            }
        }
        free(fgw); free(fgb); free(fgwt);
    }
    double total_all = total_loss * inv_T + conf_reg_loss + mtp_loss + curv_bal_loss
                     + (double)m->cfg.ball_infonce_weight * ball_infonce_loss + ball_flow_loss
                     + ball_vae_loss;
    const bool forward_finite = isfinite(total_all) &&
        (!out_max_ball_norm2 || (isfinite(*out_max_ball_norm2) && *out_max_ball_norm2 < 1.0)) &&
        (!out_last_logits || wubu_float_span_finite(out_last_logits, V)) &&
        (!out_all_logits || wubu_float_span_finite(out_all_logits, T * V));
    if (!grad_accum) {
        free(mtp_buf);
        free(enc_work);
        if (attn_caches) {
            for (size_t ss = 0; ss < S_alloc; ss++) wubu_ball_attn_cache_free(attn_caches[ss]);
            free(attn_caches);
        }
        if (doc_reset_mask && doc_reset_mask != doc_reset_stack) free(doc_reset_mask);
        free(ball_infonce_dh);
        wubu_multihop_cache_free(hop_cache);
        if (owns_buf) free(buf);
        BLT_PATCH_FREE();
        return forward_finite ? total_all : -2.0;
    }

    /* ---- Backward of the Lorentz/Poincare mixture (before the LM-head backward) ---- */
    float *lor_dxf = NULL;
    if (lorentz_on && lor_scores && lor_base) {
        const double g = sigmoid_d((double)m->params[m->off_lorentz_mix]);
        const double sc = (double)m->params[m->off_lorentz_scale];
        double dmix = 0.0, dscale = 0.0;
        for (size_t i = 0; i < T * V; i++) {
            double dl = (double)logits[i];
            double lor = (double)lor_scores[i];
            double base = (double)lor_base[i];
            dmix   += dl * (sc * lor - base) * g * (1.0 - g);
            dscale += dl * g * lor;
            lor_scores[i] = (float)(dl * g * sc);
            logits[i] = (float)((1.0 - g) * dl);
        }
        grad_accum[m->off_lorentz_mix]   += dmix;
        grad_accum[m->off_lorentz_scale] += dscale;
        lor_dxf = (float *)calloc(T * D, sizeof(float));
        if (lor_dxf) {
            wubu_lorentz_backward(m, xf, T, lor_scores, lor_dxf, grad_accum);
        }
        free(lor_scores); free(lor_base);
        lor_scores = NULL; lor_base = NULL;
    }

    /* ---- Backward: LM head + main CE -> d_xf ---- */
    if (geo_on) {
        const float *emb_geo = m->params + m->off_emb;
        float *emb_geo_map = wubu_ep_embed_on(&m->cfg) ? wubu_ep_emb_table(m) : NULL;
        double *emb_geo_dp = (emb_geo_map != NULL)
                           ? (double *)calloc(V * D, sizeof(double)) : NULL;
        if (emb_geo_map) emb_geo = emb_geo_map;
        const double g_tau = wubu_geo_tau_from_raw(&m->cfg, (double)m->params[m->off_geo_tau]);
        const double g_curv = wubu_geo_curvature(m);
        double d_logtau = 0.0;
        (void)wubu_geo_logits_bwd(xf, emb_geo, T, V, D, g_curv, g_tau,
                                  wubu_geo_max_sqdist(&m->cfg), logits,
                                  dx_byte,
                                  emb_geo_dp ? emb_geo_dp : (grad_accum + m->off_emb),
                                  &d_logtau);
        if (emb_geo_dp) {
            WuBuEuclidParam ep = wubu_ep_cfg(&m->cfg);
            for (size_t v = 0; v < V; v++) {
                double dz[D];
                wubu_ep_row_vjp_f64(&ep, m->params + m->off_emb + v * D,
                                    emb_geo_dp + v * D, dz, D);
                double *gw = grad_accum + m->off_emb + v * D;
                for (size_t j = 0; j < D; j++) gw[j] += dz[j];
            }
            free(emb_geo_dp);
        }
        free(emb_geo_map);
        grad_accum[m->off_geo_tau] += d_logtau;
    } else if (lm_factor) {
        const size_t Rlm = (size_t)m->cfg.lm_rank;
        float *hr  = (float *)malloc(T * Rlm * sizeof(float));
        float *dhr = (float *)malloc(T * Rlm * sizeof(float));
        if (!hr || !dhr) {
            free(hr); free(dhr);
            free(enc_work);
            if (attn_caches) {
                for (size_t ss = 0; ss < S_alloc; ss++) wubu_ball_attn_cache_free(attn_caches[ss]);
                free(attn_caches);
            }
            if (doc_reset_mask && doc_reset_mask != doc_reset_stack) free(doc_reset_mask);
            free(ball_infonce_dh);
            if (owns_buf) free(buf);
            BLT_PATCH_FREE();
            return 0.0;
        }
        wubu_model_gemm(T, Rlm, D, xf, false, lm_up, true, hr, false, &tcfg, NULL);
        wubu_model_gemm(V, Rlm, T, logits, true, hr, false, dw_tmp, false, &tcfg, NULL);
        accum_f32_to_f64(grad_accum + m->off_lm_dn, dw_tmp, V * Rlm);
        wubu_model_gemm(T, Rlm, V, logits, false, lm_dn, false, dhr, false, &tcfg, NULL);
        wubu_model_gemm(Rlm, D, T, dhr, true, xf, false, dw_tmp, false, &tcfg, NULL);
        accum_f32_to_f64(grad_accum + m->off_lm_up, dw_tmp, Rlm * D);
        wubu_model_gemm(T, D, Rlm, dhr, false, lm_up, false, dx_byte, false, &tcfg, NULL);
        free(hr);
        free(dhr);
    } else if (m->cfg.euclidparam_readout != 0u) {
        wubu_ep_lm_head_bwd(m, xf, T, logits, grad_accum, dx_byte);
    } else {
        wubu_model_gemm(V, D, T, logits, true, xf, false, dw_tmp, false, &tcfg, NULL);
        accum_f32_to_f64(grad_accum + m->off_lm_w, dw_tmp, V * D);
        /* d_xf lives in `dx_byte` temporarily (T*D) */
        wubu_model_gemm(T, D, V, logits, false, lm_w, false, dx_byte, false, &tcfg, NULL);
    }

    if (lor_dxf) {
        for (size_t i = 0; i < T * D; i++) dx_byte[i] += lor_dxf[i];
        free(lor_dxf);
        lor_dxf = NULL;
    }

    if (ext_hidden_grad && grad_accum) {
        for (size_t i = 0; i < T * D; i++) dx_byte[i] += ext_hidden_grad[i];
    }
    if (ball_flow_dh && grad_accum) {
        for (size_t i = 0; i < T * D; i++) dx_byte[i] += ball_flow_dh[i];
        free(ball_flow_dh);
        ball_flow_dh = NULL;
    }
    /* GAP-D030: Poincare entailment-cone auxiliary loss over hierarchy spans. */
    if (grad_accum && m->cfg.entail_cone_weight > 0.0f) {
        const double ent_curv = wubu_layer_curvature(m, 0u);
        const double ent_loss = wubu_entail_cone_seq_loss_grad(
            &m->cfg, tokens, T, D, xf, dx_byte, ent_curv);
        total_all += ent_loss;
    }
    if (ball_infonce_on) {
        (void)ball_infonce_objective(m, xf, T, D, doc_reset_mask, dx_byte);
    }

    /* ---- Backward: MTP heads -> accumulate into d_xf (dx_byte) & grads ---- */
    if (mtp_on) {
        memset(m_dhcarry, 0, TD * sizeof(float));
        for (size_t kk = (size_t)n_mtp_active; kk-- > 0; ) {
            const uint32_t k = (uint32_t)kk;
            const size_t Tk = T - (size_t)(k + 1u);
            const float *hp = m->params + m->off_mtp + (size_t)k * m->mtp_stride;
            double *ghp = grad_accum + m->off_mtp + (size_t)k * m->mtp_stride;
            const float *h_ln     = hp + m->mo_ln;
            const float *h_w_proj = hp + m->mo_w_proj;
            const float *h_w_head = (m->cfg.mtp_tie_head != 0u) ? (lm_factor ? NULL : lm_w) : (hp + m->mo_w_head);
            const float *h_bias   = (m->cfg.mtp_tie_head != 0u) ? lm_b : (hp + m->mo_bias);
            double *g_w_head      = (m->cfg.mtp_tie_head != 0u) ? (lm_factor ? NULL : (grad_accum + m->off_lm_w)) : (ghp + m->mo_w_head);
            double *g_bias        = (m->cfg.mtp_tie_head != 0u) ? (grad_accum + m->off_lm_b) : (ghp + m->mo_bias);
            const float *h_in = (m->cfg.mtp_seq != 0u && k > 0u) ? (m_hm_all + (size_t)(k - 1u) * TD) : xf;

            rmsnorm_fwd(h_in, h_ln, m_hn, m_rrms, Tk, D, m->cfg.fastpath);
            for (size_t t = 0; t < Tk; t++) {
                float emap[D];
                const float *et = wubu_emb_row_view(m, (size_t)tokens[t + k + 1u], emap, D);
                memcpy(m_cat + t * 2u * D, m_hn + t * D, D * sizeof(float));
                memcpy(m_cat + t * 2u * D + D, et, D * sizeof(float));
            }
            wubu_model_gemm(Tk, D, 2u * D, m_cat, false, h_w_proj, true, m_z, false, &tcfg, NULL);
            for (size_t i = 0; i < Tk * D; i++) {
                double zv = (double)m_z[i];
                m_hm[i] = (float)(zv * sigmoid_d(zv));
            }
            if (m->cfg.mtp_tie_head != 0u && lm_factor) {
                const size_t Rlm = (size_t)m->cfg.lm_rank;
                float *mr = (float *)malloc(Tk * Rlm * sizeof(float));
                if (!mr) {
                    free(mtp_buf); free(enc_work);
                    if (attn_caches) { for (size_t ss = 0; ss < S_alloc; ss++) wubu_ball_attn_cache_free(attn_caches[ss]); free(attn_caches); }
                    if (owns_buf) free(buf);
                    BLT_PATCH_FREE();
                    return 0.0;
                }
                wubu_model_gemm(Tk, Rlm, D, m_hm, false, lm_up, true, mr, false, &tcfg, NULL);
                wubu_model_gemm(Tk, V, Rlm, mr, false, lm_dn, true, m_logits, false, &tcfg, NULL);
                free(mr);
            } else {
                wubu_model_gemm(Tk, V, D, m_hm, false, h_w_head, true, m_logits, false, &tcfg, NULL);
            }

            const double gscale = mtp_w_k[k] / (double)Tk;
            for (size_t t = 0; t < Tk; t++) {
                float *lt = m_logits + t * V;
                double mx = -1e30;
                for (size_t v = 0; v < V; v++) {
                    double val = (double)lt[v] + (double)h_bias[v];
                    lt[v] = (float)val;
                    if (val > mx) mx = val;
                }
                double sum_e = 0.0;
                for (size_t v = 0; v < V; v++) {
                    double e = exp((double)lt[v] - mx);
                    lt[v] = (float)e;
                    sum_e += e;
                }
                uint8_t tgt = tokens[t + k + 2u];
                double inv_s = 1.0 / sum_e;
                for (size_t v = 0; v < V; v++) {
                    double p = (double)lt[v] * inv_s;
                    double g = (p - ((v == (size_t)tgt) ? 1.0 : 0.0)) * gscale;
                    lt[v] = (float)g;
                    g_bias[v] += g;
                }
            }
            if (m->cfg.mtp_tie_head != 0u && lm_factor) {
                const size_t Rlm = (size_t)m->cfg.lm_rank;
                float *mr  = (float *)malloc(Tk * Rlm * sizeof(float));
                float *dmr = (float *)malloc(Tk * Rlm * sizeof(float));
                if (!mr || !dmr) {
                    free(mr); free(dmr);
                    free(mtp_buf); free(enc_work);
                    if (attn_caches) { for (size_t ss = 0; ss < S_alloc; ss++) wubu_ball_attn_cache_free(attn_caches[ss]); free(attn_caches); }
                    if (owns_buf) free(buf);
                    BLT_PATCH_FREE();
                    return 0.0;
                }
                wubu_model_gemm(Tk, Rlm, D, m_hm, false, lm_up, true, mr, false, &tcfg, NULL);
                wubu_model_gemm(V, Rlm, Tk, m_logits, true, mr, false, dw_tmp, false, &tcfg, NULL);
                accum_f32_to_f64(grad_accum + m->off_lm_dn, dw_tmp, V * Rlm);
                wubu_model_gemm(Tk, Rlm, V, m_logits, false, lm_dn, false, dmr, false, &tcfg, NULL);
                wubu_model_gemm(Rlm, D, Tk, dmr, true, m_hm, false, dw_tmp, false, &tcfg, NULL);
                accum_f32_to_f64(grad_accum + m->off_lm_up, dw_tmp, Rlm * D);
                wubu_model_gemm(Tk, D, Rlm, dmr, false, lm_up, false, m_dhm, false, &tcfg, NULL);
                free(mr);
                free(dmr);
            } else {
                wubu_model_gemm(V, D, Tk, m_logits, true, m_hm, false, m_dw, false, &tcfg, NULL);
                accum_f32_to_f64(g_w_head, m_dw, V * D);
                wubu_model_gemm(Tk, D, V, m_logits, false, h_w_head, false, m_dhm, false, &tcfg, NULL);
            }
            if (m->cfg.mtp_seq != 0u && k + 2u < Kmtp) {
                const size_t Tnext = T - (size_t)(k + 2u);
                for (size_t i = 0; i < Tnext * D; i++) m_dhm[i] += m_dhcarry[i];
            }
            for (size_t i = 0; i < Tk * D; i++) {
                double zv = (double)m_z[i];
                double sg = sigmoid_d(zv);
                double dsh = zv * sg;
                double dsil = sg + zv * sg * (1.0 - sg);
                (void)dsh;
                m_dz[i] = m_dhm[i] * (float)dsil;
            }
            wubu_model_gemm(D, 2u * D, Tk, m_dz, true, m_cat, false, m_dw, false, &tcfg, NULL);
            accum_f32_to_f64(ghp + m->mo_w_proj, m_dw, D * 2u * D);
            wubu_model_gemm(Tk, 2u * D, D, m_dz, false, h_w_proj, false, m_dcat, false, &tcfg, NULL);
            for (size_t t = 0; t < Tk; t++) {
                const float *dc = m_dcat + t * 2u * D;
                memcpy(m_dhn + t * D, dc, D * sizeof(float));
                wubu_emb_grad_accum(m, (size_t)tokens[t + k + 1u], dc + D, NULL,
                                    grad_accum, D);
            }
            memset(m_dhm, 0, Tk * D * sizeof(float));
            rmsnorm_bwd(h_in, h_ln, m_rrms, m_dhn, m_dhm, ghp + m->mo_ln, Tk, D, m->cfg.fastpath);
            if (m->cfg.mtp_seq == 0u || k == 0u) {
                for (size_t i = 0; i < Tk * D; i++) dx_byte[i] += m_dhm[i];
            } else {
                memcpy(m_dhcarry, m_dhm, Tk * D * sizeof(float));
            }
        }
    }

    /* ---- VAE backward: pull every gradient wrt z through exp_0/log_0 ----
     * Main CE, Lorentz/flow, entail-cone, ball-InfoNCE and MTP all consume the
     * sampled latent z = exp_0(log_0(mu) + sigma*eps), so the VAE backward
     * must run after all of them to turn dL/dz into dL/d(pre-VAE h). */
    if (ball_vae_in && grad_accum) {
        wubu_ball_vae_backward(wubu_layer_curvature(m, 0u), ball_vae_mu,
                               ball_vae_vnoise, ball_vae_in, T, D,
                               (double)m->cfg.ball_vae_sigma,
                               (double)m->cfg.ball_vae_weight, dx_byte, dx_byte);
    }
    free(ball_vae_in);
    free(ball_vae_mu);
    free(ball_vae_vnoise);

    /* ---- Backward: ln_f + unnesting decoder / backbone ---- */
    memset(dx_hb, 0, TD * sizeof(float));
    if (m->cfg.hyp_rmsnorm != 0u)
        hyp_rmsnorm_bwd(h_byte, ln_f, rrmsf, dx_byte, dx_hb, grad_accum + m->off_ln_f,
                        T, D, wubu_layer_curvature(m, 0u), wubu_ball_norm_limit(&m->cfg), NULL,
                        m->cfg.fastpath);
    else
        rmsnorm_bwd(h_byte, ln_f, rrmsf, dx_byte, dx_hb, grad_accum + m->off_ln_f, T, D, m->cfg.fastpath);
    if (!patch_mode) dx_bk = dx_hb;

    if (patch_mode && ploc_on) {
        double *dC    = (double *)calloc((M + 1u) * D, sizeof(double));
        float  *du_f  = (float *)malloc(TD * sizeof(float));
        float  *dgp_f = (float *)malloc(TD * sizeof(float));
        float  *dvt_f = (float *)malloc(TD * sizeof(float));
        float  *dcl_f = (float *)malloc(TD * sizeof(float));
        double *d_e_dec = (double *)calloc(TD, sizeof(double));
        if (!dC || !du_f || !dgp_f || !dvt_f || !dcl_f || !d_e_dec) {
            free(dC); free(du_f); free(dgp_f); free(dvt_f); free(dcl_f); free(d_e_dec);
            free(mtp_buf); free(enc_work);
            if (attn_caches) {
                for (size_t ss = 0; ss < S_alloc; ss++) wubu_ball_attn_cache_free(attn_caches[ss]);
                free(attn_caches);
            }
            if (owns_buf) free(buf);
            BLT_PATCH_FREE();
            return 0.0;
        }
        const float *dec_w = m->params + m->off_patch_dec_w_out;
        const float *dcw   = m->params + m->off_patch_dec_conv_w;
        const float *dra   = m->params + m->off_patch_dec_rec_a;
        const float *dwg   = m->params + m->off_patch_dec_w_gate;
        for (size_t t = 0; t < T; t++) {
            const size_t mm = PATCH_INDEX_OF(t);
            const float *dh = dx_hb + t * D;
            const float *ut = dec_u + t * D;
            const float *gt = dec_g + t * D;
            double *dCm = dC + (mm + (PATCH_LAST_OF(t) ? 1u : 0u)) * D;
            for (size_t j = 0; j < D; j++) {
                double d = (double)dh[j];
                dCm[j] += d;
                dcl_f[t * D + j] = (float)d;
                double uv = (double)ut[j];
                double sg = sigmoid_d(uv);
                double sil = uv * sg;
                double dsil = sg + uv * sg * (1.0 - sg);
                double g = (double)gt[j];
                du_f[t * D + j]  = (float)(d * g * dsil);
                dgp_f[t * D + j] = (float)(d * sil * g * (1.0 - g));
            }
        }
        wubu_model_gemm(D, D, T, du_f,  true, dec_v,    false, dw_tmp, false, &tcfg, NULL);
        accum_f32_to_f64(grad_accum + m->off_patch_dec_w_out, dw_tmp, D * D);
        wubu_model_gemm(T, D, D, du_f,  false, dec_w,   false, dvt_f,  false, &tcfg, NULL);

        wubu_model_gemm(D, D, T, dgp_f, true, dec_cloc, false, dw_tmp, false, &tcfg, NULL);
        accum_f32_to_f64(grad_accum + m->off_patch_dec_w_gate, dw_tmp, D * D);
        wubu_model_gemm(T, D, D, dgp_f, false, dwg,     false, dcl_f,  true,  &tcfg, NULL);

        for (size_t t = 0; t < T; t++) {
            const size_t mm = PATCH_INDEX_OF(t);
            double *dCm = dC + (mm + (PATCH_LAST_OF(t) ? 1u : 0u)) * D;
            for (size_t j = 0; j < D; j++) dCm[j] += (double)dvt_f[t * D + j];
        }
        double ds_next[D];
        double da_acc[D];
        double a_vec[D];
        for (size_t j = 0; j < D; j++) {
            ds_next[j] = 0.0;
            da_acc[j]  = 0.0;
            a_vec[j]   = sigmoid_d((double)dra[j]);
        }
        for (size_t tt = T; tt-- > 0u; ) {
            const float *sl_prev = (tt > 0u) ? (dec_sloc + (tt - 1u) * D) : NULL;
            const float *cl = dec_cloc + tt * D;
            for (size_t j = 0; j < D; j++) {
                double ds = (double)dvt_f[tt * D + j] + ds_next[j];
                double sp = sl_prev ? (double)sl_prev[j] : 0.0;
                da_acc[j] += ds * (sp - (double)cl[j]);
                dcl_f[tt * D + j] += (float)(ds * (1.0 - a_vec[j]));
                ds_next[j] = ds * a_vec[j];
            }
        }
        for (size_t j = 0; j < D; j++) {
            grad_accum[m->off_patch_dec_rec_a + j] += da_acc[j] * a_vec[j] * (1.0 - a_vec[j]);
        }
        for (size_t t = 0; t < T; t++) {
            const float *dcl = dcl_f + t * D;
            const float *cz  = dec_cz + t * D;
            for (size_t j = 0; j < D; j++) {
                double dc = (double)dcl[j];
                d_e_dec[t * D + j] += dc;
                double z = (double)cz[j];
                double sg = sigmoid_d(z);
                double dsl = sg + z * sg * (1.0 - sg);
                double dz = dc * dsl;
                grad_accum[m->off_patch_dec_conv_b + j] += dz;
                const float *wj = dcw + j * WUBU_MODEL_CONV_K;
                double *gwj = grad_accum + m->off_patch_dec_conv_w + j * WUBU_MODEL_CONV_K;
                for (size_t k = 0; k < WUBU_MODEL_CONV_K && k <= t; k++) {
                    size_t tk = t - k;
                    gwj[k] += dz * (double)dec_e[tk * D + j];
                    d_e_dec[tk * D + j] += dz * (double)wj[k];
                }
            }
        }
        for (size_t t = 0; t < T; t++) {
            const size_t pp = PATCH_OFFSET_OF(t);
            const double *de = d_e_dec + t * D;
            double *gpos = grad_accum + m->off_patch_dec_pos + pp * D;
            for (size_t j = 0; j < D; j++) gpos[j] += de[j];
            wubu_emb_grad_accum(m, (size_t)tokens[t], NULL, de, grad_accum, D);
        }
        for (size_t mm = 0; mm < TB; mm++) {
            const double *dCn = dC + (mm + 1) * D;
            float *dOm = dx_bk + mm * D;
            for (size_t j = 0; j < D; j++) dOm[j] = (float)dCn[j];
        }
        free(dC); free(du_f); free(dgp_f); free(dvt_f); free(dcl_f); free(d_e_dec);
    } else if (patch_mode) {
        /* Decoder backward: dx_byte (d_h_byte) -> dC -> dO (dx_bk) + decoder/emb grads */
        double *d_e_dec = (double *)calloc(TD, sizeof(double));
        double *dC = (double *)calloc((M + 1u) * D, sizeof(double));
        if (!d_e_dec || !dC) {
            free(d_e_dec);
            free(dC);
            free(mtp_buf);
            free(enc_work);
            if (attn_caches) {
                for (size_t ss = 0; ss < S_alloc; ss++) wubu_ball_attn_cache_free(attn_caches[ss]);
                free(attn_caches);
            }
            if (doc_reset_mask && doc_reset_mask != doc_reset_stack) free(doc_reset_mask);
        if (owns_buf) free(buf);
            BLT_PATCH_FREE();
            return 0.0;
        }
        const float *dec_w   = m->params + m->off_patch_dec_w_out;
        /* u_dec already stored in dec_u; v in dec_v; e_dec in dec_e */
        for (size_t t = 0; t < T; t++) {
            const size_t mm = PATCH_INDEX_OF(t);
            const size_t pp = PATCH_OFFSET_OF(t);
            const float *dh = dx_hb + t * D;
            const float *ut = dec_u + t * D;
            const float *vt = dec_v + t * D;
            double *ded = d_e_dec + t * D;
            double *dCm = dC + (mm + (PATCH_LAST_OF(t) ? 1u : 0u)) * D;
            double du[D];
            for (size_t j = 0; j < D; j++) {
                double d = (double)dh[j];
                ded[j] += d;
                dCm[j] += d;
                double uv = (double)ut[j];
                double sg = sigmoid_d(uv);
                du[j] = d * (sg + uv * sg * (1.0 - sg));
            }
            for (size_t r = 0; r < D; r++) {
                double dur = du[r];
                double *gwr = grad_accum + m->off_patch_dec_w_out + r * D;
                for (size_t c = 0; c < D; c++) gwr[c] += dur * (double)vt[c];
            }
            double dv[D];
            for (size_t c = 0; c < D; c++) {
                double s = 0.0;
                for (size_t r = 0; r < D; r++) s += (double)dec_w[r * D + c] * du[r];
                dv[c] = s;
                dCm[c] += s;
            }
            double inv_n = 1.0 / (double)(pp + 1);
            for (size_t q = 0; q <= pp; q++) {
                double *deq = d_e_dec +
                              ((patch_start ? patch_start[mm] : mm * P) + q) * D;
                for (size_t c = 0; c < D; c++) deq[c] += dv[c] * inv_n;
            }
        }
        for (size_t t = 0; t < T; t++) {
            const size_t pp = PATCH_OFFSET_OF(t);
            double *de = d_e_dec + t * D;
            double *gpos = grad_accum + m->off_patch_dec_pos + pp * D;
            for (size_t j = 0; j < D; j++) gpos[j] += de[j];
            wubu_emb_grad_accum(m, (size_t)tokens[t], NULL, de, grad_accum, D);
        }
        /* dO[m] = dC[m+1] */
        for (size_t mm = 0; mm < TB; mm++) {
            const double *dCn = dC + (mm + 1) * D;
            float *dOm = dx_bk + mm * D;
            for (size_t j = 0; j < D; j++) dOm[j] = (float)dCn[j];
        }
        free(d_e_dec);
        free(dC);
    }

    /* ---- Backward: outer WuBu backbone ---- */
    memset(dx_pre, 0, TDb * sizeof(float));

    memset(dx_pre, 0, TDb * sizeof(float));
    if (vres_on) memset(dv0_buf, 0, TDb * sizeof(float));

    double d_alpha_eff_layer[WUBU_MODEL_MAX_LAYERS];
    double d_alpha_eff_head[WUBU_MODEL_MAX_LAYERS][64];
    memset(d_alpha_eff_layer, 0, sizeof(d_alpha_eff_layer));
    memset(d_alpha_eff_head, 0, sizeof(d_alpha_eff_head));
    double d_c0_inj = 0.0;
    double loop_p[WUBU_MODEL_MAX_LOOPS];
    memset(loop_p, 0, sizeof(loop_p));
    if (loop_res_on) {
        const float *lw = m->params + m->off_loop_res_w;
        double maxw = -1e30, sw = 0.0;
        for (uint32_t k = 0; k < K; k++) if ((double)lw[k] > maxw) maxw = (double)lw[k];
        for (uint32_t k = 0; k < K; k++) { loop_p[k] = exp((double)lw[k] - maxw); sw += loop_p[k]; }
        for (uint32_t k = 0; k < K; k++) loop_p[k] /= sw;
        if (L32 < 3u) {
            memcpy(loop_dout, dx_bk, TDb * sizeof(float));
            memset(dx_bk, 0, TDb * sizeof(float));
            double gk[WUBU_MODEL_MAX_LOOPS], gsum = 0.0;
            for (uint32_t k = 0; k < K; k++) {
                double g = 0.0;
                for (size_t i = 0; i < TDb; i++) g += (double)loop_dout[i] * (double)loop_out[(size_t)k * TDb + i];
                gk[k] = g; gsum += loop_p[k] * g;
            }
            for (uint32_t k = 0; k < K; k++)
                grad_accum[m->off_loop_res_w + k] += loop_p[k] * (gk[k] - gsum);
        }
    }

    for (size_t ss = S_total; TB > 0u && ss-- > 0; ) {
        const size_t s = ss;
        if (huginn_on && slot_detached[s]) continue;
        const int loop_k = (int)slot_cycle[s];
        const int is_core = slot_is_core[s];
        const int is_loop_end = slot_is_loop_end[s];
        const int is_prelude = slot_is_prelude[s];
        const int is_coda = slot_is_coda[s];
        const size_t sscr = slot_scratch[s];
        (void)is_prelude; (void)is_coda; (void)is_loop_end;
        const double loop_scale = is_core ? wubu_loop_curv_scale(&m->cfg, slot_cycle[s]) : 1.0;
        const size_t l = (size_t)phys_layer[s];
        const size_t p = wubu_phys_layer(&m->cfg, l);
        const float *lp = m->params + m->off_layers + p * m->layer_stride;
        double *glp     = grad_accum + m->off_layers + p * m->layer_stride;
        const bool layer_ssm = wubu_layer_is_ssm(&m->cfg, l);

        const float *ln1     = lp + m->lo_ln1;
        const float *conv_w  = lp + m->lo_conv_w;
        const float *w_in    = lp + m->lo_w_in;
        const float *w_decay = lp + m->lo_w_decay;
        const float *w_out   = lp + m->lo_w_out;
        const double alpha   = wubu_alpha_eff_layer(m, p);
        const double c       = wubu_bounded_curvature(&m->cfg,
            curvature_from_alpha_layer(&m->cfg, alpha, (uint32_t)l) * loop_scale, (uint32_t)l);
        const float *ln2     = lp + m->lo_ln2;
        const float *w_gate  = lp + m->lo_w_gate;
        const float *w_up    = lp + m->lo_w_up;
        const float *w_down  = lp + m->lo_w_down;

        const float *xl      = x_bk   + (huginn_on ? slot_chain[s] : s) * TDb;
        const float *xn1_l   = xn1    + sscr * TDb;
        const float *rrms1_l = rrms1  + sscr * TB;
        const float *cz_l    = cz_all + sscr * TDb;
        const float *xc_l    = xc_all + sscr * TDb;
        const float *u_l     = u_all  + sscr * TDb;
        const float *a_l     = a_all  + sscr * TDb;
        const float *h_l     = h_all  + sscr * TDb;
        const float *x1_l    = x1_all + sscr * TDb;
        const float *xn2_l   = xn2    + sscr * TDb;
        const float *rrms2_l = rrms2  + sscr * TB;
        const float *g_l     = g_all  + sscr * TFb;
        const float *up_l    = up_all + sscr * TFb;
        const float *m_l     = m_all  + sscr * TFb;

        float *dx = dx_bk;
        if (huginn_on && is_prelude) {
            if (huginn_has_detached) {
                /* Stop-gradient through the detached pre-loops: route only
                 * the live anchor gradient to the prelude output. */
                memcpy(dx_bk, dx_pre, TDb * sizeof(float));
            } else {
                for (size_t i = 0; i < TDb; i++) dx_bk[i] += dx_pre[i];
            }
        }
        float *dt1 = dt1_bk;
        float *dt2 = dt2_bk;
        float *dt3 = dt3_bk;
        float *ssm_gx_f = NULL;

        if (loop_res_on && is_loop_end && loop_k >= 0 && loop_k < (int)K) {
            const double pk = loop_p[loop_k];
            for (size_t i = 0; i < TDb; i++) dx[i] += (float)(pk * (double)loop_dout[i]);
        }
        if (curv_r_off != SIZE_MAX) {
            WuBuCurvRouterCfg rcfg;
            rcfg.topk = m->cfg.curv_router;
            rcfg.curv_max = (double)m->cfg.curv_router_curv_max;
            rcfg.curv_lo = (double)m->cfg.curv_router_curv_lo;
            rcfg.eps = 1e-12;
            memset(xr_dr, 0, TDb * sizeof(float));
            (void)wubu_curv_router_backward(&rcfg, xr_in + sscr * TDb, xn1_l,
                                            lp + curv_r_off, dx, TB, D, H,
                                            (double)m->cfg.curv_router_bal,
                                            dx, xr_dr, glp + curv_r_off);
        }

        if (m->cfg.curv_moe_experts > 0u) {
            WuBuCurvMoECfg moe_cfg;
            WuBuCurvMoEParams moe_par;
            if (wubu_curv_moe_layer_setup(m, p, l, lp, &moe_cfg, &moe_par, c) == 0) {
                moe_par.g_w_gate = glp + m->lo_w_gate;
                moe_par.g_w_up = glp + m->lo_w_up;
                moe_par.g_w_down = glp + m->lo_w_down;
                moe_par.g_proto = glp + m->lo_moe_proto;
                moe_par.g_curv_raw = glp + m->lo_moe_curv;
                WuBuCurvMoECache *moe_cache = NULL;
                float *moe_dummy = (float *)malloc(TDb * sizeof(float));
                float *moe_dh = (float *)calloc(TDb, sizeof(float));
                float *moe_dm = (float *)calloc(TDb, sizeof(float));
                if (moe_dummy && moe_dh && moe_dm &&
                    wubu_curv_moe_forward(&moe_cfg, &moe_par, x1_l, xn2_l, TB,
                                          moe_dummy, &moe_cache) == 0 &&
                    wubu_curv_moe_backward(&moe_cfg, &moe_par, moe_cache, dx,
                                           moe_dh, moe_dm) == 0) {
                    for (size_t i = 0; i < TDb; i++) dx[i] += moe_dh[i];
                    rmsnorm_bwd(x1_l, ln2, rrms2_l, moe_dm, dx, glp + m->lo_ln2,
                                TB, D, m->cfg.fastpath);
                }
                if (moe_cache) wubu_curv_moe_cache_free(moe_cache);
                free(moe_dummy); free(moe_dh); free(moe_dm);
            }
        } else {
        const float *dx_ffn = dx;
        if (rscale_on) {
            const float *rffn = lp + m->lo_res_ffn;
            const float *fout = ffn_out_all + sscr * TDb;
            for (size_t t = 0; t < TB; t++) {
                for (size_t j = 0; j < D; j++) {
                    double d = (double)dx[t * D + j];
                    glp[m->lo_res_ffn + j] += d * (double)fout[t * D + j];
                    dx_scaled[t * D + j] = (float)(d * (double)rffn[j]);
                }
            }
            dx_ffn = dx_scaled;
        }
        wubu_model_gemm(D, F, TB, dx_ffn, true, m_l, false, dw_tmp, false, &tcfg, NULL);
        accum_f32_to_f64(glp + m->lo_w_down, dw_tmp, D * F);
        if (m->mp2s_ctx)
            wubu_mp2s_observe_lout((WuBuMp2sState *)m->mp2s_ctx, p, WUBU_MP2S_W_DOWN,
                                   dx_ffn, TB, D);
        wubu_model_gemm(TB, F, D, dx_ffn, false, w_down, false, df1_bk, false, &tcfg, NULL);

        if (m->cfg.ffn_act == 1u) {
            for (size_t i = 0; i < TFb; i++) {
                double dm = (double)df1_bk[i];
                double gv = (double)g_l[i];
                double uv = (double)up_l[i];
                double rl = (gv > 0.0) ? gv : 0.0;
                double dr = (gv > 0.0) ? 1.0 : 0.0;
                df2_bk[i] = (float)(dm * rl);
                df1_bk[i] = (float)(dm * uv * dr);
            }
        } else if (m->cfg.ffn_act == 2u) {
            wubu_geglu_bwd(g_l, up_l, df1_bk, df2_bk, TFb);
        } else if (m->cfg.ffn_act == 3u) {
            wubu_relu2_bwd(g_l, up_l, df1_bk, df2_bk, TFb);
        } else if (m->cfg.fast_silu != 0u) {
            wubu_fast_silu_gate_bwd(g_l, up_l, df1_bk, df2_bk, TFb);
        } else {
            wubu_swiglu_bwd_simd(g_l, up_l, df1_bk, df2_bk, TFb);
        }
        if (m->cfg.ffn_topk > 0u && (size_t)m->cfg.ffn_topk < F) {
            uint8_t *tmask = (uint8_t *)malloc(TFb);
            if (tmask) {
                wubu_ffn_topk_mask(m_l, TB, F, m->cfg.ffn_topk, tmask);
                for (size_t i = 0; i < TFb; i++) {
                    if (!tmask[i]) { df1_bk[i] = 0.0f; df2_bk[i] = 0.0f; }
                }
                free(tmask);
            }
        }

        wubu_model_gemm(F, D, TB, df1_bk, true, xn2_l, false, dw_tmp, false, &tcfg, NULL);
        accum_f32_to_f64(glp + m->lo_w_gate, dw_tmp, F * D);
        wubu_model_gemm(F, D, TB, df2_bk, true, xn2_l, false, dw_tmp, false, &tcfg, NULL);
        accum_f32_to_f64(glp + m->lo_w_up, dw_tmp, F * D);
        if (m->mp2s_ctx) {
            wubu_mp2s_observe_lout((WuBuMp2sState *)m->mp2s_ctx, p, WUBU_MP2S_W_GATE,
                                   df1_bk, TB, F);
            wubu_mp2s_observe_lout((WuBuMp2sState *)m->mp2s_ctx, p, WUBU_MP2S_W_UP,
                                   df2_bk, TB, F);
        }

        wubu_model_gemm(TB, D, F, df1_bk, false, w_gate, false, dt1, false, &tcfg, NULL);
        wubu_model_gemm(TB, D, F, df2_bk, false, w_up,   false, dt1, true,  &tcfg, NULL);
        if (m->cfg.hyp_rmsnorm != 0u) {
            double d_c_norm = 0.0;
            hyp_rmsnorm_bwd(x1_l, ln2, rrms2_l, dt1, dx, glp + m->lo_ln2, TB, D, c,
                            wubu_ball_norm_limit(&m->cfg), &d_c_norm, m->cfg.fastpath);
            d_alpha_eff_layer[p] += d_c_norm * loop_scale * sigmoid_d(alpha);
        } else {
            rmsnorm_bwd(x1_l, ln2, rrms2_l, dt1, dx, glp + m->lo_ln2, TB, D, m->cfg.fastpath);
        }
        }

        if (attn_on && attn_caches && attn_caches[sscr] &&
            m->cfg.mla_rank > 0u && m->lo_mla_w_dkv != SIZE_MAX) {
            const size_t R  = (size_t)m->cfg.mla_rank;
            const size_t RR = (size_t)cfg_mla_rope_dim(&m->cfg);
            double *wpk   = (double *)malloc(mla_pack_elems(m) * sizeof(double));
            double *doutd = (double *)malloc(TDb * sizeof(double));
            double *dxd   = (double *)calloc(TDb, sizeof(double));
            double *gdkv  = (double *)calloc(R * D, sizeof(double));
            double *guk   = (double *)calloc(D * R, sizeof(double));
            double *guv   = (double *)calloc(D * R, sizeof(double));
            double *gkr   = (double *)calloc(RR * D, sizeof(double));
            double *gq    = (double *)calloc(D * D, sizeof(double));
            double *go    = (double *)calloc(D * D, sizeof(double));
            double *glb   = (double *)calloc(H, sizeof(double));
            if (!wpk || !doutd || !dxd || !gdkv || !guk || !guv || !gkr ||
                !gq || !go || !glb) {
                free(wpk); free(doutd); free(dxd); free(gdkv); free(guk);
                free(guv); free(gkr); free(gq); free(go); free(glb);
            } else {
                for (size_t i = 0; i < TDb; i++) doutd[i] = (double)dx[i];
                double *wdkv = NULL, *wuk = NULL, *wuv = NULL, *wkr = NULL;
                double *wq = NULL, *wo = NULL, *lb = NULL;
                mla_pack_f32_to_f64(m, lp, wpk, &wdkv, &wuk, &wuv, &wkr, &wq, &wo, &lb);
                WuBuMlaAttnCfg mc = fill_mla_cfg(&m->cfg);
                wubu_mla_attn_backward(&mc, attn_caches[sscr], wdkv, wuk, wuv, wkr, wq, wo,
                                       doutd, TB, dxd,
                                       gdkv, guk, guv, gkr, gq, go, glb);
                for (size_t i = 0; i < R * D; i++) glp[m->lo_mla_w_dkv + i] += gdkv[i];
                for (size_t i = 0; i < D * R; i++) {
                    glp[m->lo_mla_w_uk + i] += guk[i];
                    glp[m->lo_mla_w_uv + i] += guv[i];
                }
                for (size_t i = 0; i < RR * D; i++) glp[m->lo_mla_w_kr + i] += gkr[i];
                for (size_t i = 0; i < D * D; i++) {
                    glp[m->lo_w_q + i] += gq[i];
                    glp[m->lo_w_o + i] += go[i];
                }
                for (size_t h = 0; h < H; h++) glp[m->lo_log_beta_attn + h] += glb[h];
                for (size_t i = 0; i < TDb; i++) dt3[i] = (float)dxd[i];
                const float *raw_x = wubu_mla_attn_cache_raw_x(attn_caches[sscr]);
                const float *rrms  = wubu_mla_attn_cache_rrms(attn_caches[sscr]);
                if (raw_x && rrms) {
                    if (m->cfg.hyp_rmsnorm != 0u) {
                        double d_c_norm = 0.0;
                        hyp_rmsnorm_bwd(raw_x, lp + m->lo_ln_attn, rrms, dt3, dx,
                                        glp + m->lo_ln_attn, TB, D, c,
                                        wubu_ball_norm_limit(&m->cfg), &d_c_norm,
                                        m->cfg.fastpath);
                        d_alpha_eff_layer[p] += d_c_norm * loop_scale * sigmoid_d(alpha);
                    } else {
                        rmsnorm_bwd(raw_x, lp + m->lo_ln_attn, rrms, dt3, dx,
                                    glp + m->lo_ln_attn, TB, D, m->cfg.fastpath);
                    }
                } else {
                    for (size_t i = 0; i < TDb; i++) dx[i] += dt3[i];
                }
                free(wpk); free(doutd); free(dxd); free(gdkv); free(guk);
                free(guv); free(gkr); free(gq); free(go); free(glb);
            }
        } else if (attn_on && attn_caches && attn_caches[sscr]) {
            WuBuBallAttnCfg acfg;
            fill_attn_cfg(&acfg, &m->cfg);
            if (m->cfg.attn_qk_norm != 0u) {
                acfg.qk_scale   = lp + m->lo_qk_scale_attn;
                acfg.d_qk_scale = glp + m->lo_qk_scale_attn;
            }
            if (m->lo_diff_lambda_attn != SIZE_MAX) {
                acfg.attn_diff     = 1;
                acfg.diff_lambda   = lp + m->lo_diff_lambda_attn;
                acfg.d_diff_lambda = glp + m->lo_diff_lambda_attn;
            }
            double d_amix_raw = 0.0;
            if (m->lo_attn_mix_logit != SIZE_MAX) {
                acfg.mix_scale   = sigmoid_d((double)lp[m->lo_attn_mix_logit]);
                acfg.d_mix_scale = &d_amix_raw;
            }
            memcpy(dt2, dx, TDb * sizeof(float));
            wubu_ball_attn_backward(&acfg, attn_caches[sscr], dt2, TB, dx,
                                    lp + m->lo_w_q, lp + m->lo_w_k,
                                    lp + m->lo_w_v, lp + m->lo_w_o,
                                    glp + m->lo_ln_attn,
                                    glp + m->lo_w_q, glp + m->lo_w_k,
                                    glp + m->lo_w_v, glp + m->lo_w_o,
                                    glp + m->lo_alpha_c_attn,
                                    glp + m->lo_log_beta_attn);
            if (m->lo_attn_mix_logit != SIZE_MAX) {
                double amix = acfg.mix_scale;
                glp[m->lo_attn_mix_logit] += d_amix_raw * amix * (1.0 - amix);
            }
        }

        if (layer_ssm && ssm_hyb_all) {
            WuBuBallSsmCfg scfg;
            wubu_ssm_layer_cfg(&m->cfg, c, &scfg);
            double *spb = (double *)malloc(8u * D * sizeof(double));
            double *sxd = (double *)malloc(TDb * sizeof(double));
            double *stg = (double *)malloc(TDb * sizeof(double));
            double *sgx = (double *)malloc(TDb * sizeof(double));
            ssm_gx_f = (float *)malloc(TDb * sizeof(float));
            if (spb && sxd && stg && sgx && ssm_gx_f) {
                WuBuBallSsmParams sp;
                wubu_ssm_layer_params(m, lp, spb, &sp);
                const float *so = ssm_hyb_all + sscr * TDb;
                for (size_t i = 0; i < TDb; i++) {
                    sxd[i] = (double)xc_l[i];
                    stg[i] = (double)so[i] - (double)dx[i];
                }
                WuBuBallSsmGrad gr;
                gr.contraction_w = glp + m->lo_ssm_contraction_w;
                gr.contraction_b = glp + m->lo_ssm_contraction_b;
                gr.decay_w       = glp + m->lo_ssm_decay_w;
                gr.decay_b       = glp + m->lo_ssm_decay_b;
                gr.gate_w        = glp + m->lo_ssm_gate_w;
                gr.gate_b        = glp + m->lo_ssm_gate_b;
                gr.in_w          = glp + m->lo_ssm_in_w;
                gr.in_b          = glp + m->lo_ssm_in_b;
                int ssm_brc = -1;
                if (m->cfg.nested_balls > 1u && m->lo_ssm_nested_curv != SIZE_MAX) {
                    uint32_t nb = m->cfg.nested_balls;
                    double curv[WUBU_BALL_SSM_MAX_NESTED];
                    double gate[WUBU_BALL_SSM_MAX_NESTED];
                    double gcurv[WUBU_BALL_SSM_MAX_NESTED];
                    double ggate[WUBU_BALL_SSM_MAX_NESTED];
                    if (nb > WUBU_BALL_SSM_MAX_NESTED) nb = WUBU_BALL_SSM_MAX_NESTED;
                    for (uint32_t k = 0; k < nb; k++) {
                        gcurv[k] = 0.0;
                        ggate[k] = 0.0;
                    }
                    if (wubu_ball_ssm_golden_chain(scfg.curvature, nb, curv, NULL) == 0) {
                        for (uint32_t k = 0; k < nb; k++) {
                            curv[k] *= exp((double)lp[m->lo_ssm_nested_curv + k]);
                            gate[k] = (double)lp[m->lo_ssm_nested_gate + k];
                        }
                        WuBuBallSsmNested nested = { nb, curv, gate };
                        ssm_brc = wubu_ball_ssm_nested_backward_full(
                            &scfg, &sp, &nested, sxd, TB, stg, sgx,
                            gcurv, ggate, NULL, &gr);
                        if (ssm_brc == 0) {
                            for (uint32_t k = 0; k < nb; k++) {
                                glp[m->lo_ssm_nested_curv + k] += gcurv[k] * curv[k];
                                glp[m->lo_ssm_nested_gate + k] += ggate[k];
                            }
                        }
                    }
                } else {
                    ssm_brc = wubu_ball_ssm_backward_full(&scfg, &sp, sxd, TB, NULL,
                                                          stg, sgx, NULL, NULL, &gr);
                }
                if (ssm_brc == 0) {
                    for (size_t i = 0; i < TDb; i++) ssm_gx_f[i] = (float)sgx[i];
                } else {
                    free(ssm_gx_f);
                    ssm_gx_f = NULL;
                }
            } else {
                free(ssm_gx_f);
                ssm_gx_f = NULL;
            }
            free(spb); free(sxd); free(stg); free(sgx);
        }

        double d_c_h[64];
        memset(d_c_h, 0, H * sizeof(double));
        double d_tbeta = 0.0;
        const float *dx_ssm = dx;
        if (rscale_on) {
            const float *rssm = lp + m->lo_res_ssm;
            const float *sout = ssm_out_all + sscr * TDb;
            for (size_t t = 0; t < TB; t++) {
                for (size_t j = 0; j < D; j++) {
                    double d = (double)dx[t * D + j];
                    glp[m->lo_res_ssm + j] += d * (double)sout[t * D + j];
                    dx_scaled[t * D + j] = (float)(d * (double)rssm[j]);
                }
            }
            dx_ssm = dx_scaled;
        }
        if (euc) {
            memcpy(dt2, h_l, TDb * sizeof(float));
        } else {
            for (size_t t = 0; t < TB; t++) {
                const float *ht = h_l + t * D;
                float *yt = dt2 + t * D;
                for (size_t h = 0; h < H; h++) {
                    const bool euc_head = (m->cfg.product_head_split > 0u && h < (size_t)m->cfg.product_head_split);
                    const double c_h = euc_head ? (double)m->cfg.product_euc_curv : ((m->cfg.per_head_curv != 0u)
                        ? wubu_bounded_curvature(&m->cfg,
                            curvature_from_alpha_layer(&m->cfg, wubu_alpha_eff_head(m, p, h), (uint32_t)l) * loop_scale,
                            (uint32_t)l)
                        : c);
                    const size_t base = h * DH;
                    double hn2 = wubu_head_norm2_f32(ht + base, DH);
                    double f = 1.0 + c_h * hn2;
                    if (readout_exp_on) {
                        double uu = 1.0 - c_h * hn2;
                        if (uu < 1e-6) uu = 1e-6;
                        f *= pow(1.0 / uu, (double)m->cfg.conf_readout_exp);
                    }
                    wubu_head_scale_f32(yt + base, ht + base, f, DH);
                }
            }
        }
        const float *y_wout_in = dt2;
        if (m->lo_shell_gate_w != SIZE_MAX) {
            double sw[H];
            wubu_shell_topk_weights(lp + m->lo_shell_gate_w, H, (size_t)m->cfg.shell_topk, sw);
            for (size_t t = 0; t < TB; t++)
                for (size_t h = 0; h < H; h++)
                    for (size_t j = 0; j < DH; j++)
                        dt2[t * D + h * DH + j] = (float)((double)dt2[t * D + h * DH + j] * sw[h]);
        }
        if (hgate_on || vres_on) {
            memcpy(dt3, dt2, TDb * sizeof(float));
            if (hgate_on) {
                const float *hg_s = hg_all + sscr * TB * H;
                for (size_t t = 0; t < TB; t++) {
                    for (size_t h = 0; h < H; h++) {
                        double g = (double)hg_s[t * H + h];
                        for (size_t j = 0; j < DH; j++) {
                            dt3[t * D + h * DH + j] = (float)((double)dt3[t * D + h * DH + j] * g);
                        }
                    }
                }
            }
            if (vres_on && s > 0u) {
                const double av = sigmoid_d((double)lp[m->lo_vres_alpha]);
                for (size_t i = 0; i < TDb; i++) {
                    dt3[i] = (float)((double)dt3[i] + av * (double)v0_buf[i]);
                }
            }
            y_wout_in = dt3;
        }
        wubu_model_gemm(D, D, TB, dx_ssm, true, y_wout_in, false, dw_tmp, false, &tcfg, NULL);
        accum_f32_to_f64(glp + m->lo_w_out, dw_tmp, D * D);
        if (m->mp2s_ctx)
            wubu_mp2s_observe_lout((WuBuMp2sState *)m->mp2s_ctx, p, WUBU_MP2S_W_OUT,
                                   dx_ssm, TB, D);
        wubu_model_gemm(TB, D, D, dx_ssm, false, w_out, false, dt1, false, &tcfg, NULL);

        if (vres_on) {
            if (s > 0u) {
                const double av = sigmoid_d((double)lp[m->lo_vres_alpha]);
                double dav = 0.0;
                for (size_t i = 0; i < TDb; i++) {
                    dav += (double)dt1[i] * (double)v0_buf[i];
                    dv0_buf[i] = (float)((double)dv0_buf[i] + av * (double)dt1[i]);
                }
                glp[m->lo_vres_alpha] += dav * av * (1.0 - av);
            } else {
                for (size_t i = 0; i < TDb; i++) dt1[i] += dv0_buf[i];
            }
        }
        if (hgate_on) {
            const float *hg_s = hg_all + sscr * TB * H;
            for (size_t t = 0; t < TB; t++) {
                for (size_t h = 0; h < H; h++) {
                    double g = (double)hg_s[t * H + h];
                    double dg = 0.0;
                    for (size_t j = 0; j < DH; j++) {
                        size_t idx = t * D + h * DH + j;
                        dg += (double)dt1[idx] * (double)dt2[idx];
                        dt1[idx] = (float)((double)dt1[idx] * g);
                    }
                    double dpre = dg * g * (1.0 - g);
                    dhg_tmp[t * H + h] = (float)dpre;
                    glp[m->lo_b_hgate + h] += dpre;
                }
            }
            for (size_t h = 0; h < H; h++) {
                double *gwr = glp + m->lo_w_hgate + h * D;
                for (size_t t = 0; t < TB; t++) {
                    double dp = (double)dhg_tmp[t * H + h];
                    const float *xnt = xn1_l + t * D;
                    for (size_t j = 0; j < D; j++) gwr[j] += dp * (double)xnt[j];
                }
            }
        }

        /* Einstein midpoint readout backward (forward adds 0.25 * emid to
         * every head's readout projection).  Compute the head-input gradient
         * now, while dt1 still holds dL/d(readout) before the head-scale and
         * shell-gate backward transforms. */
        float *einstein_dh = NULL;
        if (m->cfg.einstein_readout != 0u && !euc) {
            einstein_dh = (float *)calloc(TDb, sizeof(float));
            double *hbuf = (double *)malloc(D * sizeof(double));
            double *emid_d = (double *)malloc(DH * sizeof(double));
            double *dheads = (double *)malloc(D * sizeof(double));
            double *scales = (double *)malloc(H * sizeof(double));
            const double ball_limit = wubu_ball_norm_limit(&m->cfg);
            double d_c_einstein = 0.0;
            if (einstein_dh && hbuf && emid_d && dheads && scales) {
                for (size_t t = 0; t < TB; t++) {
                    const float *ht = h_l + t * D;
                    for (size_t h = 0; h < H; h++) {
                        double hn2 = 0.0;
                        for (size_t j = 0; j < DH; j++) {
                            double hv = (double)ht[h * DH + j];
                            hn2 += hv * hv;
                        }
                        double scale = 1.0;
                        if (c * hn2 > ball_limit) scale = sqrt(ball_limit / (c * hn2));
                        scales[h] = scale;
                        for (size_t j = 0; j < DH; j++)
                            hbuf[h * DH + j] = scale * (double)ht[h * DH + j];
                    }
                    for (size_t j = 0; j < DH; j++) emid_d[j] = 0.0;
                    for (size_t h = 0; h < H; h++)
                        for (size_t j = 0; j < DH; j++)
                            emid_d[j] += 0.25 * (double)dt1[t * D + h * DH + j];
                    double d_c_mid = 0.0;
                    wubu_einstein_midpoint_heads_bwd(c, hbuf, NULL, emid_d, H, DH,
                                                     dheads, NULL, &d_c_mid);
                    d_c_einstein += d_c_mid;
                    for (size_t h = 0; h < H; h++) {
                        double s = scales[h];
                        double hn2 = 0.0, dot_h = 0.0;
                        for (size_t j = 0; j < DH; j++) {
                            double hv = (double)ht[h * DH + j];
                            hn2 += hv * hv;
                            dot_h += dheads[h * DH + j] * hv;
                        }
                        /* hbuf = scale * ht with scale = sqrt(ball_limit/(c*hn2)),
                         * so d/dc = -0.5 * scale/c * ht. */
                        if (s != 1.0)
                            d_c_einstein += -0.5 * s / c * dot_h;
                        for (size_t j = 0; j < DH; j++) {
                            double g = dheads[h * DH + j];
                            if (s != 1.0 && hn2 > 0.0)
                                g = s * (g - (dot_h / hn2) * (double)ht[h * DH + j]);
                            einstein_dh[t * D + h * DH + j] = (float)g;
                        }
                    }
                }
            }
            d_alpha_eff_layer[p] += d_c_einstein * loop_scale * sigmoid_d(alpha);
            free(hbuf);
            free(emid_d);
            free(dheads);
            free(scales);
        }

        if (m->lo_shell_gate_w != SIZE_MAX) {
            double sw[H];
            wubu_shell_topk_weights(lp + m->lo_shell_gate_w, H, (size_t)m->cfg.shell_topk, sw);
            for (size_t t = 0; t < TB; t++)
                for (size_t h = 0; h < H; h++)
                    for (size_t j = 0; j < DH; j++)
                        dt1[t * D + h * DH + j] = (float)((double)dt1[t * D + h * DH + j] * sw[h]);
        }
        if (!euc) {
            for (size_t t = 0; t < TB; t++) {
                const float *ht = h_l + t * D;
                float *dyt = dt1 + t * D;
                for (size_t h = 0; h < H; h++) {
                    const bool euc_head = (m->cfg.product_head_split > 0u && h < (size_t)m->cfg.product_head_split);
                    const double c_h = euc_head ? (double)m->cfg.product_euc_curv : ((m->cfg.per_head_curv != 0u)
                        ? wubu_bounded_curvature(&m->cfg,
                            curvature_from_alpha_layer(&m->cfg, wubu_alpha_eff_head(m, p, h), (uint32_t)l) * loop_scale,
                            (uint32_t)l)
                        : c);
                    const size_t base = h * DH;
                    if (m->cfg.llb != 0u && !euc_head) continue;
                    double hn2 = 0.0, dot_hy = 0.0;
                    for (size_t j = 0; j < DH; j++) {
                        double hv = (double)ht[base + j];
                        hn2 += hv * hv;
                        dot_hy += (double)dyt[base + j] * hv;
                    }
                    double wscale = 1.0, dscale = 0.0;
                    if (readout_exp_on) {
                        double u = 1.0 - c_h * hn2;
                        const double pexp = (double)m->cfg.conf_readout_exp;
                        if (u > 1e-6) { wscale = pow(1.0 / u, pexp); dscale = pexp / u; }
                        else { wscale = pow(1e-6, -pexp); dscale = 0.0; }
                    }
                    double f = 1.0 + c_h * hn2;
                    double g = f * wscale;
                    double Acoef = wscale * c_h + g * c_h * dscale;
                    double Bcoef = wscale * hn2 + g * hn2 * dscale;
                    d_c_h[h] += dot_hy * Bcoef;
                    double reg_h_coeff = 0.0;
                    if (w_conf > 0.0) {
                        double bn2 = c_h * hn2;
                        double denom = (1.0 - bn2 > 1e-6) ? (1.0 - bn2) : 1e-6;
                        d_c_h[h] += w_conf * hn2 / denom;
                        reg_h_coeff = 2.0 * w_conf * c_h / denom;
                    }
                    double hcoef = 2.0 * Acoef * dot_hy + reg_h_coeff;
                    for (size_t j = 0; j < DH; j++)
                        dyt[base + j] = (float)(g * (double)dyt[base + j] + hcoef * (double)ht[base + j]);
                }
            }
        }

        if (einstein_dh) {
            for (size_t t = 0; t < TB; t++) {
                for (size_t h = 0; h < H; h++) {
                    const bool euc_head = (m->cfg.product_head_split > 0u &&
                                           h < (size_t)m->cfg.product_head_split);
                    if (m->cfg.llb != 0u && !euc_head) continue;
                    for (size_t j = 0; j < DH; j++)
                        dt1[t * D + h * DH + j] += einstein_dh[t * D + h * DH + j];
                }
            }
        }

        double dh_next[D];
        memset(dh_next, 0, D * sizeof(double));

        for (size_t tt = TB; tt-- > 0; ) {
            const size_t t = tt;
            const bool is_reset = (doc_reset_mask && doc_reset_mask[t]);
            const float *prev_t = (t > 0 && !is_reset) ? (h_l + (t - 1) * D) : NULL;
            const float *ut     = u_l + t * D;
            const float *at     = a_l + t * D;
            const float *ht     = h_l + t * D;
            const float *dhot   = dt1 + t * D;
            float *dut          = dt2 + t * D;
            float *dgt          = dt3 + t * D;

            if (euc) {
                for (size_t j = 0; j < D; j++) {
                    double pv  = prev_t ? (double)prev_t[j] : 0.0;
                    double aj  = (double)at[j];
                    double uj  = (double)ut[j];
                    double hj  = (double)ht[j];
                    double dht = (double)dhot[j] + dh_next[j];
                    double dzj = dht * (1.0 - hj * hj);
                    dh_next[j] = dzj * aj;
                    dut[j]     = (float)(dzj * (1.0 - aj));
                    double da  = dzj * (pv - uj);
                    double dg  = da * aj * (1.0 - aj);
                    dgt[j]     = (float)dg;
                    glp[m->lo_b_decay + j] += dg;
                }
            } else {
                const double inv_dh = 1.0 / (double)DH;
                const double tangent_beta = (m->cfg.adaptive_tangent_beta != 0u)
                    ? (0.05 + 1.95 * sigmoid_d((double)lp[m->lo_tangent_beta_raw]))
                    : (double)m->cfg.tangent_beta;
                for (size_t h = 0; h < H; h++) {
                    const bool euc_head = (m->cfg.product_head_split > 0u && h < (size_t)m->cfg.product_head_split);
                    const double c_h = euc_head ? (double)m->cfg.product_euc_curv : ((m->cfg.per_head_curv != 0u)
                        ? wubu_bounded_curvature(&m->cfg,
                            curvature_from_alpha_layer(&m->cfg, wubu_alpha_eff_head(m, p, h), (uint32_t)l) * loop_scale,
                            (uint32_t)l)
                        : c);
                    const double sqrt_c_h = sqrt(c_h);
                    const size_t base = h * DH;
                    if (m->cfg.llb != 0u && !euc_head) {
                        double x0_llb[DH], x1_llb[DH], f_llb[DH];
                        double x2_llb[DH], read_llb[DH];
                        double dx2_llb[DH], dread_llb[DH];
                        double dx0_llb[DH], dx1_llb[DH], dF_llb[DH];
                        double r_sum_llb = 0.0;
                        for (size_t j = 0; j < DH; j++) r_sum_llb += (double)at[base + j];
                        double r_llb = r_sum_llb * inv_dh;
                        WuBuLlbParams lp_llb;
                        wubu_llb_params_from_cfg(&m->cfg, c_h, &lp_llb);
                        int llb_ok = (wubu_llb_anchor_stem(c_h, (double)m->cfg.llb_stem_r0,
                                                           (double)m->cfg.llb_q_max,
                                                           x0_llb, DH) == 0);
                        double u_n2_llb = 0.0;
                        for (size_t j = 0; j < DH; j++) {
                            double uj = (double)ut[base + j];
                            u_n2_llb += uj * uj;
                        }
                        const double inv_us_llb =
                            1.0 / sqrt(1.0 + c_h * tangent_beta * u_n2_llb);
                        if (llb_ok) {
                            for (size_t j = 0; j < DH; j++) {
                                x1_llb[j] = prev_t ? (double)prev_t[base + j] : 0.0;
                                f_llb[j] = (1.0 - r_llb) * (double)ut[base + j] * inv_us_llb;
                            }
                            if (wubu_llb_step_forward(&lp_llb, x0_llb, x1_llb, f_llb,
                                                      x2_llb, read_llb, DH) != 0)
                                llb_ok = 0;
                        }
                        if (llb_ok) {
                            double hn2_llb = 0.0;
                            for (size_t j = 0; j < DH; j++) {
                                double extra_dh = einstein_dh
                                    ? (double)einstein_dh[t * D + base + j] : 0.0;
                                dx2_llb[j] = dh_next[base + j] + extra_dh;
                                dread_llb[j] = (double)dhot[base + j];
                                hn2_llb += x2_llb[j] * x2_llb[j];
                            }
                            double d_c_conf = 0.0;
                            if (w_conf > 0.0) {
                                double denom = 1.0 - c_h * hn2_llb;
                                if (denom < 1e-6) denom = 1e-6;
                                double rc = 2.0 * w_conf * c_h / denom;
                                for (size_t j = 0; j < DH; j++)
                                    dx2_llb[j] += rc * x2_llb[j];
                                d_c_conf = w_conf * hn2_llb / denom;
                            }
                            WuBuLlbGradParams gg;
                            if (wubu_llb_step_backward(&lp_llb, x0_llb, x1_llb, f_llb,
                                                       dx2_llb, dread_llb,
                                                       dx0_llb, dx1_llb, dF_llb,
                                                       &gg, DH) == 0) {
                                if (prev_t) {
                                    for (size_t j = 0; j < DH; j++)
                                        dh_next[base + j] = dx1_llb[j];
                                } else {
                                    for (size_t j = 0; j < DH; j++)
                                        dh_next[base + j] = 0.0;
                                }
                                double fscale = 1.0 - r_llb;
                                double d_r = 0.0;
                                double sdv_llb = 0.0;
                                for (size_t j = 0; j < DH; j++)
                                    sdv_llb += dF_llb[j] * (double)ut[base + j];
                                const double inv_us3_llb =
                                    inv_us_llb * inv_us_llb * inv_us_llb;
                                for (size_t j = 0; j < DH; j++) {
                                    double uj = (double)ut[base + j];
                                    dut[base + j] = (float)(fscale * inv_us_llb * dF_llb[j]
                                        - fscale * c_h * tangent_beta * inv_us3_llb * uj * sdv_llb);
                                    d_r -= dF_llb[j] * uj * inv_us_llb;
                                }
                                d_c_h[h] -= 0.5 * tangent_beta * u_n2_llb * inv_us3_llb * fscale * sdv_llb;
                                d_tbeta  -= 0.5 * c_h * u_n2_llb * inv_us3_llb * fscale * sdv_llb;
                                for (size_t j = 0; j < DH; j++) {
                                    double aj = (double)at[base + j];
                                    double dg = d_r * inv_dh * aj * (1.0 - aj);
                                    dgt[base + j] = (float)dg;
                                    glp[m->lo_b_decay + base + j] += dg;
                                }
                                d_c_h[h] += gg.d_c_h + d_c_conf;
                                continue;
                            }
                        }
                    }
                    double p_vec[DH], w_vec[DH], q_vec[DH], dht[DH];
                    double dp_vec[DH], dq_vec[DH], dw_vec[DH];
                    double r_sum = 0.0, pn2 = 0.0, u_n2 = 0.0;
                    for (size_t j = 0; j < DH; j++) {
                        double aj = (double)at[base + j];
                        double uj = (double)ut[base + j];
                        r_sum += aj;
                        u_n2  += uj * uj;
                        dht[j] = (double)dhot[base + j] + dh_next[base + j];
                        if (prev_t) {
                            double pv = (double)prev_t[base + j];
                            pn2 += pv * pv;
                        }
                    }
                    double r = r_sum * inv_dh;
                    double s = 0.0, lam = 0.0, rho = 0.0, th = 0.0;
                    const bool uses_prev = (prev_t != NULL && pn2 > 0.0);
                    if (uses_prev) {
                        s = sqrt_c_h * sqrt(pn2);
                        if (s > 1.0 - 1e-7) s = 1.0 - 1e-7;
                        if (s >= 1e-6) {
                            rho = atanh(s);
                            th  = tanh(r * rho);
                            lam = th / s;
                        } else {
                            lam = r + (r * (1.0 - r * r) / 3.0) * (s * s);
                        }
                        for (size_t j = 0; j < DH; j++) p_vec[j] = lam * (double)prev_t[base + j];
                    } else {
                        for (size_t j = 0; j < DH; j++) p_vec[j] = 0.0;
                    }
                    double inv_us = 1.0 / sqrt(1.0 + c_h * tangent_beta * u_n2);
                    double one_m_r = 1.0 - r;
                    double w_n2 = 0.0;
                    for (size_t j = 0; j < DH; j++) {
                        double wj = one_m_r * ((double)ut[base + j] * inv_us);
                        w_vec[j] = wj;
                        w_n2 += wj * wj;
                    }
                    if (w_n2 >= 1e-24) {
                        double sn = sqrt_c_h * sqrt(w_n2);
                        double factor = tanh(sn) / sn;
                        for (size_t j = 0; j < DH; j++) q_vec[j] = factor * w_vec[j];
                    } else {
                        memcpy(q_vec, w_vec, DH * sizeof(double));
                    }
                    double dc_mob = 0.0, dc_exp = 0.0;
                    if (gyro_clip_on) {
                        double u_clip[DH], dq_clip[DH];
                        double dq_exp_in[DH];
                        wubu_gyro_norm_clip(c_h, (double)m->cfg.gyro_norm_clip, q_vec, u_clip, DH);
                        fast_mobius_add_bwd(c_h, p_vec, u_clip, dht, dp_vec, dq_clip, &dc_mob, DH);
                        double dc_clip = 0.0;
                        wubu_gyro_norm_clip_bwd(c_h, (double)m->cfg.gyro_norm_clip, q_vec, dq_clip, dq_vec, &dc_clip, DH);
                        dc_mob += dc_clip;
                        for (size_t j = 0; j < DH; j++) dq_exp_in[j] = dq_vec[j];
                        fast_exp_map_zero_bwd_sc(sqrt_c_h, w_vec, dq_exp_in, dw_vec, &dc_exp, DH);
                    } else {
                        double uu = 0.0, vv = 0.0, uv = 0.0;
                        double gu_dot = 0.0, gv_dot = 0.0;
                        for (size_t j = 0; j < DH; j++) {
                            double pj = p_vec[j], qj = q_vec[j];
                            uu += pj * pj;
                            vv += qj * qj;
                            uv += pj * qj;
                            gu_dot += dht[j] * pj;
                            gv_dot += dht[j] * qj;
                        }
                        double c2 = c_h * c_h;
                        double A  = 1.0 + 2.0 * c_h * uv + c_h * vv;
                        double B  = 1.0 - c_h * uu;
                        double Dm = 1.0 + 2.0 * c_h * uv + c2 * uu * vv;
                        if (fabs(Dm) < 1e-15) Dm = 1e-15;
                        double invD = 1.0 / Dm;
                        double gu = gu_dot * invD;
                        double gv = gv_dot * invD;
                        double gy = (A * gu + B * gv) * invD;
                        double dA = gu, dB = gv, dD = -gy;
                        double duu = -c_h * dB + c2 * vv * dD;
                        double dvv =  c_h * dA + c2 * uu * dD;
                        double duv = 2.0 * c_h * dA + 2.0 * c_h * dD;
                        double two_duu = 2.0 * duu;
                        double two_dvv = 2.0 * dvv;
                        for (size_t j = 0; j < DH; j++) {
                            double gi = dht[j] * invD;
                            dp_vec[j] = A * gi + two_duu * p_vec[j] + duv * q_vec[j];
                            dq_vec[j] = B * gi + two_dvv * q_vec[j] + duv * p_vec[j];
                        }
                        dc_mob = (2.0 * uv + vv) * dA - uu * dB + (2.0 * uv + 2.0 * c_h * uu * vv) * dD;

                        double dot = 0.0;
                        for (size_t j = 0; j < DH; j++) dot += dq_vec[j] * w_vec[j];
                        double wr = sqrt(w_n2);
                        if (wr < 1e-8) {
                            for (size_t j = 0; j < DH; j++) dw_vec[j] = dq_vec[j];
                            dc_exp = 0.0;
                        } else {
                            double u  = sqrt_c_h * wr;
                            double th2 = tanh(u);
                            double inv_u = 1.0 / u;
                            double g = th2 * inv_u;
                            double sech2 = 1.0 - th2 * th2;
                            double gp = (u * sech2 - th2) * (inv_u * inv_u);
                            double coef = (gp * sqrt_c_h / wr) * dot;
                            for (size_t j = 0; j < DH; j++)
                                dw_vec[j] = g * dq_vec[j] + coef * w_vec[j];
                            dc_exp = gp * (wr / (2.0 * sqrt_c_h)) * dot;
                        }
                    }
                    d_c_h[h] += dc_mob + dc_exp;

                    /* Backward through Mobius scalar multiplication p = r (*)c prev_t */
                    double dr = 0.0;
                    if (prev_t && pn2 > 0.0) {
                        double dot_dpx = 0.0;
                        for (size_t j = 0; j < DH; j++) dot_dpx += dp_vec[j] * (double)prev_t[base + j];
                        double x_coeff = 0.0;
                        if (s >= 1e-6) {
                            double sech2   = 1.0 - th * th;
                            double dlam_dr = sech2 * rho / s;
                            double num_ds  = r * sech2 / (1.0 - s * s) - lam;
                            dr       += dot_dpx * dlam_dr;
                            d_c_h[h] += dot_dpx * num_ds / (2.0 * c_h);
                            x_coeff = dot_dpx * num_ds * (c_h / (s * s));
                        } else {
                            double s2 = s * s;
                            dr       += dot_dpx * (1.0 + ((1.0 - 3.0 * r * r) / 3.0) * s2);
                            d_c_h[h] += dot_dpx * (r * (1.0 - r * r) / 3.0) * pn2;
                            x_coeff = dot_dpx * (2.0 * r * (1.0 - r * r) / 3.0) * c_h;
                        }
                        for (size_t j = 0; j < DH; j++) {
                            dh_next[base + j] = lam * dp_vec[j] + x_coeff * (double)prev_t[base + j];
                        }
                    } else {
                        for (size_t j = 0; j < DH; j++) dh_next[base + j] = 0.0;
                    }

                    double du_eff[DH];
                    double dot_ue = 0.0;
                    for (size_t j = 0; j < DH; j++) {
                        double uj  = (double)ut[base + j];
                        double uej = uj * inv_us;
                        dr -= dw_vec[j] * uej;
                        du_eff[j] = one_m_r * dw_vec[j];
                        dot_ue   += du_eff[j] * uj;
                    }
                    double inv_us3 = inv_us * inv_us * inv_us;
                    d_c_h[h] -= 0.5 * tangent_beta * u_n2 * inv_us3 * dot_ue;
                    d_tbeta  -= 0.5 * c_h * u_n2 * inv_us3 * dot_ue;
                    double dr_per_j = dr * inv_dh;
                    for (size_t j = 0; j < DH; j++) {
                        double aj = (double)at[base + j];
                        double uj = (double)ut[base + j];
                        dut[base + j] = (float)(inv_us * du_eff[j] - c_h * tangent_beta * inv_us3 * dot_ue * uj);
                        double dg     = dr_per_j * aj * (1.0 - aj);
                        dgt[base + j] = (float)dg;
                        glp[m->lo_b_decay + base + j] += dg;
                    }
                }
            }
            if (is_reset) memset(dh_next, 0, D * sizeof(double));
        }
        if (einstein_dh) {
            free(einstein_dh);
            einstein_dh = NULL;
        }
        if (!euc) {
            /* product_head_split heads use product_euc_curv (a fixed configured
             * constant, not the learnable alpha curvature). Their curvature-
             * gradient bookkeeping would otherwise inject gradient into the
             * layer alpha. Drop it before it reaches alpha. */
            if (m->cfg.product_head_split > 0u) {
                size_t n_euc = (size_t)m->cfg.product_head_split;
                if (n_euc > H) n_euc = H;
                for (size_t h = 0; h < n_euc; h++) d_c_h[h] = 0.0;
            }
            if (m->cfg.per_head_curv != 0u) {
                for (size_t h = 0; h < H; h++) {
                    if (m->cfg.product_head_split > 0u &&
                        h < (size_t)m->cfg.product_head_split) continue;
                    double a_h = wubu_alpha_eff_head(m, p, h);
                    d_alpha_eff_head[p][h] += d_c_h[h] * loop_scale * sigmoid_d(a_h);
                }
            } else {
                double d_c_sum = 0.0;
                for (size_t h = 0; h < H; h++) {
                    if (m->cfg.product_head_split > 0u &&
                        h < (size_t)m->cfg.product_head_split) continue;
                    d_c_sum += d_c_h[h];
                }
                d_alpha_eff_layer[p] += d_c_sum * loop_scale * sigmoid_d(alpha);
            }
            if (m->cfg.adaptive_tangent_beta != 0u) {
                double sb = sigmoid_d((double)lp[m->lo_tangent_beta_raw]);
                glp[m->lo_tangent_beta_raw] += d_tbeta * 1.95 * sb * (1.0 - sb);
            }
        }

        if (m->cfg.loxorel != 0u && u_raw_all && loxo_tmp && m->loxo_gamma) {
            WuBuLoxoRelCfg lcfg;
            lcfg.n_heads = (uint32_t)H;
            lcfg.d_head  = (uint32_t)DH;
            lcfg.eps_rel = (double)m->cfg.loxorel_eps;
            lcfg.gamma   = m->loxo_gamma;
            lcfg.eta     = m->loxo_eta;
            lcfg.omega   = m->loxo_omega;
            const double lbeta = (double)m->cfg.loxorel_beta / sqrt((double)DH);
            memcpy(loxo_tmp, dt2, TDb * sizeof(float));
            memset(dt2, 0, TDb * sizeof(float));
            if (wubu_loxorel_sequence_backward(&lcfg, lbeta, u_raw_all + sscr * TDb, TB, 0u,
                                               loxo_tmp, dt2) != 0)
                memcpy(dt2, loxo_tmp, TDb * sizeof(float));
        } else {
            double d_c_rope = 0.0;
            layer_rope_bwd(m, c, u_l, dt2, TB, H, DH, 0u, &d_c_rope);
            d_alpha_eff_layer[p] += d_c_rope * loop_scale * sigmoid_d(alpha);
        }
        wubu_model_gemm(D, D, TB, dt2, true, xc_l, false, dw_tmp, false, &tcfg, NULL);
        accum_f32_to_f64(glp + m->lo_w_in, dw_tmp, D * D);
        wubu_model_gemm(D, D, TB, dt3, true, xc_l, false, dw_tmp, false, &tcfg, NULL);
        accum_f32_to_f64(glp + m->lo_w_decay, dw_tmp, D * D);
        if (m->mp2s_ctx) {
            wubu_mp2s_observe_lout((WuBuMp2sState *)m->mp2s_ctx, p, WUBU_MP2S_W_IN,
                                   dt2, TB, D);
            wubu_mp2s_observe_lout((WuBuMp2sState *)m->mp2s_ctx, p, WUBU_MP2S_W_DECAY,
                                   dt3, TB, D);
        }

        wubu_model_gemm(TB, D, D, dt2, false, w_in,    false, dt1, false, &tcfg, NULL);
        wubu_model_gemm(TB, D, D, dt3, false, w_decay, false, dt1, true,  &tcfg, NULL);

        if (ssm_gx_f) {
            for (size_t i = 0; i < TDb; i++) dt1[i] += ssm_gx_f[i];
            free(ssm_gx_f);
            ssm_gx_f = NULL;
        }

        if (delta_on) {
            delta_block_backward(m, l, xc_l, dx, TB, doc_reset_mask,
                                 d_kraw  + sscr * TB * DR,
                                 d_qraw  + sscr * TB * DR,
                                 d_v     + sscr * TB * DR,
                                 d_alpha + sscr * TB * H,
                                 d_beta  + sscr * TB * H,
                                 d_state + sscr * TB * H * R * R,
                                 dt1, glp, d_tmp_o, &tcfg);
        }

        /* Backward through depthwise causal Conv1d (K=4) + residual SiLU (W2500-1525) */
        wubu_conv1d_silu_bwd_simd(xn1_l, conv_w, cz_l, dt1, dt2,
                                  glp + m->lo_conv_w, glp + m->lo_conv_b, TB, D);
        if (hgate_on) {
            const float *whg = lp + m->lo_w_hgate;
            for (size_t t = 0; t < TB; t++) {
                float *dxn_t = dt2 + t * D;
                for (size_t h = 0; h < H; h++) {
                    double dp = (double)dhg_tmp[t * H + h];
                    const float *wr = whg + h * D;
                    for (size_t j = 0; j < D; j++) dxn_t[j] += (float)(dp * (double)wr[j]);
                }
            }
        }
        if (curv_r_off != SIZE_MAX) {
            for (size_t i = 0; i < TDb; i++) dt2[i] += xr_dr[i];
        }
        if (m->cfg.hyp_rmsnorm != 0u) {
            double d_c_norm = 0.0;
            hyp_rmsnorm_bwd(xl, ln1, rrms1_l, dt2, dx, glp + m->lo_ln1, TB, D, c,
                            wubu_ball_norm_limit(&m->cfg), &d_c_norm, m->cfg.fastpath);
            d_alpha_eff_layer[p] += d_c_norm * loop_scale * sigmoid_d(alpha);
        } else {
            rmsnorm_bwd(xl, ln1, rrms1_l, dt2, dx, glp + m->lo_ln1, TB, D, m->cfg.fastpath);
        }

        /* Injection backward (through z -> unit RMSNorm) then prelude accumulation. */
        if (!huginn_on && s == prelude_slot) {
            for (size_t i = 0; i < TDb; i++) dx[i] += dx_pre[i];
        }
        if (do_inject[s]) {
            const size_t ii = inj_idx[s];
            const float *z  = inj_z  + ii * TDb;
            const float *rr = inj_rr + ii * TB;
            rmsnorm_unit_bwd(z, rr, dx, dt1, TB, D);
            const double la = (double)m->cfg.loop_alpha;
            const double lemb = (double)m->cfg.loop_emb_inject;
            if (huginn_on) {
                const double gm = (double)m->cfg.huginn_gamma_m;
                const double lanca = (double)m->cfg.huginn_lambda_anc;
                const double ga = (double)m->cfg.huginn_gamma_a;
                const double bangle = (m->cfg.huginn_bridge != 0u && slot_cycle[s] >= 1u)
                                          ? (double)m->cfg.huginn_bridge_angle : 0.0;
                if (wubu_huginn_inject_bwd(gm, lanca, ga, bangle, dt1,
                                           TB, (uint32_t)H, (uint32_t)DH,
                                           dx, dx_pre) != 0) {
                    memset(dx, 0, TDb * sizeof(float));
                }
                if (loop_emb_on) {
                    for (size_t t = 0; t < TB; t++) {
                        size_t lt = patch_last_tok(tokens, t, P, T, patch_mode, patch_start, patch_len);
                        const float *dz = dt1 + t * D;
                        float dpf[D];
                        for (size_t j = 0; j < D; j++) dpf[j] = (float)(lemb * (double)dz[j]);
                        wubu_emb_grad_accum(m, lt, dpf, NULL, grad_accum, D);
                    }
                }
            } else if (loop_exp_on) {
                const float *hp = inj_h_pre + ii * TDb;
                const float *x_prelude = x_bk + prelude_slot * TDb;
                const size_t p0 = wubu_phys_layer(&m->cfg, 0);
                const double c0 = wubu_curvature_from_alpha(&m->cfg, wubu_alpha_eff_layer(m, p0), 0u);
                for (size_t t = 0; t < TB; t++) {
                    const float *hh = hp + t * D;
                    const float *x0 = x_prelude + t * D;
                    const float *dz = dt1 + t * D;
                    float *dx0 = dx_pre + t * D;
                    float *dh  = dx + t * D;
                    const size_t lt = patch_last_tok(tokens, t, P, T, patch_mode, patch_start, patch_len);
                    float eb_map[D];
                    const float *eb = loop_emb_on ? wubu_emb_row_view(m, lt, eb_map, D) : NULL;
                    double demb[D];
                    if (loop_emb_on) memset(demb, 0, D * sizeof(double));
                    for (size_t h = 0; h < H; h++) {
                        const size_t base = h * DH;
                        double hv[DH], xb[DH], yb[DH], dl[DH], dyb[DH], dxb[DH], ddl[DH], dres[DH], dhv[DH];
                        for (size_t j = 0; j < DH; j++) {
                            hv[j] = 0.5 * (double)hh[base + j];
                            dl[j] = la * (double)x0[base + j];
                            if (eb) dl[j] += lemb * (double)eb[base + j];
                            dres[j] = (double)dz[base + j];
                        }
                        wubu_exp_map_zero(c0, hv, xb, DH);
                        wubu_exp_map_x(c0, xb, dl, yb, DH);
                        double dc_log = 0.0, dc_x = 0.0, dc_0 = 0.0;
                        wubu_log_map_zero_bwd(c0, yb, dres, dyb, &dc_log, DH);
                        wubu_exp_map_x_bwd(c0, xb, dl, dyb, dxb, ddl, &dc_x, DH);
                        wubu_exp_map_zero_bwd(c0, hv, dxb, dhv, &dc_0, DH);
                        d_c0_inj += dc_log + dc_x + dc_0;
                        for (size_t j = 0; j < DH; j++) {
                            dx0[base + j] += (float)(la * ddl[j]);
                            dh[base + j]   = (float)(0.5 * dhv[j]);
                            if (loop_emb_on) demb[base + j] += lemb * ddl[j];
                        }
                    }
                    if (loop_emb_on)
                        wubu_emb_grad_accum(m, lt, NULL, demb, grad_accum, D);
                }
            } else if (orth_on) {
                const float *hp = inj_h_pre + ii * TDb;
                const float *x_prelude = x_bk + prelude_slot * TDb;
                for (size_t t = 0; t < TB; t++) {
                    const float *ht = hp + t * D;
                    const float *x0 = x_prelude + t * D;
                    const float *dz = dt1 + t * D;
                    float *dx0 = dx_pre + t * D;
                    float *dh  = dx + t * D;
                    double dot = 0.0, hn2 = 1e-6, dz_h = 0.0;
                    for (size_t j = 0; j < D; j++) {
                        dot  += (double)x0[j] * (double)ht[j];
                        hn2  += (double)ht[j] * (double)ht[j];
                        dz_h += (double)dz[j] * (double)ht[j];
                    }
                    double proj  = dot / hn2;
                    double dproj = -la * dz_h;
                    double ddot  = dproj / hn2;
                    double dhn2  = -dproj * proj / hn2;
                    for (size_t j = 0; j < D; j++) {
                        dx0[j] += (float)(la * (double)dz[j] + ddot * (double)ht[j]);
                        dh[j]   = (float)((1.0 - la * proj) * (double)dz[j]
                                          + ddot * (double)x0[j] + 2.0 * dhn2 * (double)ht[j]);
                    }
                    if (loop_emb_on) {
                        size_t lt = patch_last_tok(tokens, t, P, T, patch_mode, patch_start, patch_len);
                        float dpf[D];
                        for (size_t j = 0; j < D; j++) dpf[j] = (float)(lemb * (double)dz[j]);
                        wubu_emb_grad_accum(m, lt, dpf, NULL, grad_accum, D);
                    }
                }
            } else {
                for (size_t i = 0; i < TDb; i++) {
                    dx_pre[i] += (float)((double)m->cfg.loop_alpha * (double)dt1[i]);
                    dx[i] = dt1[i];
                }
                if (loop_emb_on) {
                    for (size_t t = 0; t < TB; t++) {
                        size_t lt = patch_last_tok(tokens, t, P, T, patch_mode, patch_start, patch_len);
                        const float *dz = dt1 + t * D;
                        float dpf[D];
                        for (size_t j = 0; j < D; j++) dpf[j] = (float)(lemb * (double)dz[j]);
                        wubu_emb_grad_accum(m, lt, dpf, NULL, grad_accum, D);
                    }
                }
            }
        }
        if (loop_res_on && L32 >= 3u && is_coda) {
            memcpy(loop_dout, dx, TDb * sizeof(float));
            memset(dx, 0, TDb * sizeof(float));
            double gk[WUBU_MODEL_MAX_LOOPS], gsum = 0.0;
            for (uint32_t k = 0; k < K; k++) {
                double g = 0.0;
                for (size_t i = 0; i < TDb; i++) g += (double)loop_dout[i] * (double)loop_out[(size_t)k * TDb + i];
                gk[k] = g; gsum += loop_p[k] * g;
            }
            for (uint32_t k = 0; k < K; k++)
                grad_accum[m->off_loop_res_w + k] += loop_p[k] * (gk[k] - gsum);
        }
        /* Mirror of the forward isometric SO(d) transition: invert the learned
         * rotation and accumulate its parameter gradient before transport. */
        if (nest_on && s > 0u) {
            const size_t p_prev = wubu_phys_layer(&m->cfg, (size_t)phys_layer[s - 1u]);
            const float *x_pre = nest_pre + s * TDb;
            const float *nrot = m->params + m->off_layers +
                                p_prev * m->layer_stride + m->lo_nest_rot;
            double *ng = grad_accum + m->off_layers +
                         p_prev * m->layer_stride + m->lo_nest_rot;
            const size_t np = wubu_nest_rot_param_count((int)D);
            const int nident = (m->cfg.nest_transition == 2u) ? 1 : 0;
            float gstack[2048];
            float *gbuf = (np <= 2048u) ? gstack : (float *)calloc(np, sizeof(float));
            if (gbuf) {
                memset(gbuf, 0, np * sizeof(float));
                for (size_t t = 0u; t < TB; t++)
                    (void)wubu_nest_rot_backward((int)D, nrot,
                                                 x_pre + t * D, dx + t * D,
                                                 dx + t * D, gbuf, nident);
                for (size_t i = 0u; i < np; i++) ng[i] += (double)gbuf[i];
                if (gbuf != gstack) free(gbuf);
            }
        }
        /* Mirror of the forward curvature transport: convert the gradient
         * w.r.t. the transported slot input back to the pre-transport state. */
        if (transport_on && s > 0u) {
            const double c_prev = wubu_layer_slot_curvature(
                m, (size_t)phys_layer[s - 1u], slot_cycle[s - 1u], slot_is_core[s - 1u]);
            const double bn_limit = wubu_ball_norm_limit(&m->cfg);
            const float *x_pre = tr_pre + s * TDb;
            double dc_prev = 0.0, dc_cur = 0.0;
            for (size_t t = 0u; t < TB; t++)
                (void)wubu_transport_row_f32_bwd(c_prev, c, x_pre + t * D, dx + t * D,
                                                 dx + t * D, &dc_prev, &dc_cur,
                                                 bn_limit, D);
            const size_t p_prev = wubu_phys_layer(&m->cfg, (size_t)phys_layer[s - 1u]);
            const double alpha_prev = wubu_alpha_eff_layer(m, p_prev);
            const double ls_prev = slot_is_core[s - 1u]
                ? wubu_loop_curv_scale(&m->cfg, (int)slot_cycle[s - 1u]) : 1.0;
            d_alpha_eff_layer[p_prev] += dc_prev * ls_prev * sigmoid_d(alpha_prev);
            d_alpha_eff_layer[p] += dc_cur * loop_scale * sigmoid_d(alpha);
        }
        if (tf_on && s > 0u) {
            const size_t p_prev = wubu_phys_layer(&m->cfg, (size_t)phys_layer[s - 1u]);
            const float *tfraw = m->params + m->off_layers +
                                 p_prev * m->layer_stride + m->lo_tangent_flow;
            double *tfg = grad_accum + m->off_layers +
                          p_prev * m->layer_stride + m->lo_tangent_flow;
            const size_t np = wubu_tangent_flow_param_count((int)D, (int)tf_rank);
            float *gbuf = (np > 0u) ? (float *)calloc(np, sizeof(float)) : NULL;
            if (gbuf) {
                const float *x_pre = tf_pre + s * TDb;
                for (size_t t = 0u; t < TB; t++)
                    (void)wubu_tangent_flow_backward((int)D, (int)tf_rank, tfraw,
                                                     x_pre + t * D, dx + t * D,
                                                     dx + t * D, gbuf,
                                                     m->cfg.tangent_flow_gain,
                                                     tf_identity);
                for (size_t i = 0u; i < np; i++) tfg[i] += (double)gbuf[i];
                free(gbuf);
            }
        }
    }

    if (!euc) {
        const size_t Lp = wubu_phys_layers(&m->cfg);
        if (d_c0_inj != 0.0 && Lp > 0u) {
            const size_t p0 = wubu_phys_layer(&m->cfg, 0);
            d_alpha_eff_layer[p0] += d_c0_inj * sigmoid_d(wubu_alpha_eff_layer(m, p0));
        }
        if (curv_delta_on) {
            for (size_t j = 0; j < Lp && j < WUBU_MODEL_MAX_LAYERS; j++) {
                double gl = 0.0;
                for (size_t pp = j; pp < Lp; pp++) gl += d_alpha_eff_layer[pp];
                double *gp = grad_accum + m->off_layers + j * m->layer_stride;
                gp[m->lo_alpha_c] += gl;
                if (m->cfg.per_head_curv != 0u) {
                    for (size_t h = 0; h < H; h++) {
                        double gh = 0.0;
                        for (size_t pp = j; pp < Lp; pp++) gh += d_alpha_eff_head[pp][h];
                        gp[m->lo_alpha_c_heads + h] += gh;
                    }
                }
            }
        } else {
            for (size_t pp = 0; pp < Lp && pp < WUBU_MODEL_MAX_LAYERS; pp++) {
                double *gp = grad_accum + m->off_layers + pp * m->layer_stride;
                gp[m->lo_alpha_c] += d_alpha_eff_layer[pp];
                if (m->cfg.per_head_curv != 0u) {
                    for (size_t h = 0; h < H; h++) gp[m->lo_alpha_c_heads + h] += d_alpha_eff_head[pp][h];
                }
            }
        }
    }

    if (hop_cache) {
        WuBuMultihopCfg hc;
        memset(&hc, 0, sizeof(hc));
        hc.hops = m->cfg.ball_hops;
        hc.edge_window = (m->cfg.ball_hop_window > 0u) ? m->cfg.ball_hop_window : 1u;
        hc.tau = (m->cfg.ball_hop_tau > 0.0f) ? (double)m->cfg.ball_hop_tau : 1.0;
        hc.geo_scale = (m->cfg.ball_hop_geo >= 0.0f) ? (double)m->cfg.ball_hop_geo : 0.0;
        hc.ball_limit = wubu_ball_norm_limit(&m->cfg);
        float *dx_hop = (float *)calloc(TDb, sizeof(float));
        if (dx_hop) {
            wubu_multihop_backward(&hc, hop_cache, dx_bk, TB, dx_hop);
            memcpy(dx_bk, dx_hop, TDb * sizeof(float));
            free(dx_hop);
        }
        wubu_multihop_cache_free(hop_cache);
        hop_cache = NULL;
    }

    if (patch_mode) {
        double *dp = (double *)malloc(D * sizeof(double));
        if (dp) {
            for (size_t mm = 0; mm < TB; mm++) {
                for (size_t j = 0; j < D; j++) dp[j] = (double)dx_bk[mm * D + j];
                size_t pstart = patch_start ? patch_start[mm] : mm * P;
                size_t plen = patch_len ? patch_len[mm] : P;
                if (pstart >= T) { pstart = T; plen = 0u; }
                else if (pstart + plen > T) { plen = T - pstart; }
                uint8_t prev_b = (pstart > 0u) ? tokens[pstart - 1u] : 0u;
                if (entropy_patch) {
                    patch_inner_backward_pooled(m, tokens + pstart, plen,
                                                prev_b, dp, enc_work,
                                                grad_accum);
                } else {
                    patch_inner_backward(m, tokens + pstart, plen, prev_b, dp,
                                         enc_work, grad_accum);
                }
            }
            free(dp);
        }
    } else {
        const float *emb = m->params + m->off_emb;
        for (size_t t = 0; t < TB; t++) {
            const float *dxt = dx_bk + t * D;
            if (bigram_on) {
                uint32_t prev = (t > 0u) ? (uint32_t)tokens[t - 1u] : 0u;
                uint32_t hsh = ((prev * 131u) ^ (uint32_t)tokens[t]) & 1023u;
                double *gb = grad_accum + m->off_bigram_emb + (size_t)hsh * D;
                for (size_t j = 0; j < D; j++) gb[j] += (double)dxt[j];
            }
            if (ngram_on) {
                const size_t wstart = (t >= 3u) ? (t - 3u) : 0u;
                size_t wlen = t + 1u - wstart;
                if (wlen > 4u) wlen = 4u;
                ngram_backward_accum_f64(m, tokens + wstart, wlen, dxt, grad_accum);
            }
            if (emb_norm_on) {
                const float *e = emb + (size_t)tokens[t] * D;
                double ss = 0.0, dot = 0.0;
                for (size_t j = 0; j < D; j++) ss += (double)e[j] * (double)e[j];
                double n = sqrt(ss + 1e-8);
                for (size_t j = 0; j < D; j++) dot += (double)dxt[j] * ((double)e[j] / n);
                double *ge = grad_accum + m->off_emb + (size_t)tokens[t] * D;
                for (size_t j = 0; j < D; j++) {
                    double yj = (double)e[j] / n;
                    ge[j] += ((double)dxt[j] - dot * yj) / n;
                }
            } else {
                wubu_emb_grad_accum(m, (size_t)tokens[t], dxt, NULL, grad_accum, D);
            }
            if (radial_on) {
                wubu_radial_tower_add_bwd(m->cfg.radial_tower, D,
                                          m->cfg.radial_tower_levels,
                                          (size_t)m->cfg.ctx_len,
                                          m->params + m->off_radial_proj,
                                          radial_pos_on ? (m->params + m->off_radial_pos) : NULL,
                                          t, dxt,
                                          grad_accum + m->off_radial_proj,
                                          radial_pos_on ? (grad_accum + m->off_radial_pos) : NULL);
            }
        }
    }

    if (attn_caches) {
        for (size_t ss = 0; ss < S_alloc; ss++) wubu_ball_attn_cache_free(attn_caches[ss]);
        free(attn_caches);
    }
    free(mtp_buf);
    free(enc_work);
    if (doc_reset_mask && doc_reset_mask != doc_reset_stack) free(doc_reset_mask);
    free(ball_infonce_dh);
    if (owns_buf) free(buf);
    BLT_PATCH_FREE();
    if (!isfinite(total_all) || !wubu_double_span_finite(grad_accum, m->n_params)) return -2.0;
    if (out_max_ball_norm2 && (!isfinite(*out_max_ball_norm2) || *out_max_ball_norm2 >= 1.0)) return -2.0;
    return total_all;
}

/* Config-sourced thresholds for the sequence forward/backward/logit paths.
 * Every bound is read from WuBuConfig (populated by the CLI -- flags) and
 * range-checked before use so no literal threshold remains in the audited
 * path, and the config fingerprint covers all of them. */
typedef struct {
    uint32_t loops;
    double   lambda_conf;
    double   loop_early_eps;
    double   logit_softcap;
    double   lm_output_scale;
    bool     fastpath;
} WuBuSeqThresholds;

static bool wubu_seq_thresholds_from_cfg(const WuBuConfig *cfg, WuBuSeqThresholds *out)
{
    if (!cfg || !out) return false;
    memset(out, 0, sizeof(*out));
    out->loops = effective_loops(cfg);
    out->lambda_conf = (double)cfg->lambda_conf;
    out->loop_early_eps = (double)cfg->loop_early_eps;
    out->logit_softcap = (double)cfg->logit_softcap;
    out->lm_output_scale = (cfg->lm_output_scale > 0.0f &&
                            fabsf(cfg->lm_output_scale - 1.0f) > 1e-6f)
                         ? (double)cfg->lm_output_scale : 1.0;
    out->fastpath = cfg->fastpath != 0u;
    if (out->loops == 0u || out->loops > WUBU_MODEL_MAX_LOOPS) return false;
    if (!isfinite(out->lambda_conf) || !isfinite(out->loop_early_eps) ||
        !isfinite(out->logit_softcap) || !isfinite(out->lm_output_scale)) return false;
    if (out->lm_output_scale <= 0.0 || out->lm_output_scale > 1e6) return false;
    return true;
}

/* Error-bounded int8 per-row compact encoding for edge logit/logit-telemetry
 * (GAP-0097/GAP-0187). One fp32 scale per row reproduces f32 within <= 2%. */
static int wubu_logits_quantize_int8_row(const float *src, size_t n,
                                         int8_t *dst, float *out_scale)
{
    if (!src || !dst || !out_scale || n == 0u) return -1;
    float maxabs = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        const float a = fabsf(src[i]);
        if (a > maxabs) maxabs = a;
    }
    if (!isfinite(maxabs) || maxabs <= 0.0f) {
        memset(dst, 0, n);
        *out_scale = 0.0f;
        return 0;
    }
    const float scale = maxabs / 127.0f;
    for (size_t i = 0u; i < n; i++) {
        float q = src[i] / scale;
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        dst[i] = (int8_t)lrintf(q);
    }
    *out_scale = scale;
    return 0;
}

static void wubu_logits_dequantize_int8_row(const int8_t *src, size_t n,
                                            float scale, float *dst)
{
    for (size_t i = 0u; i < n; i++) dst[i] = (float)src[i] * scale;
}

int wubu_seq_eval_hidden(const WuBuModel *m, const uint8_t *tokens,
                         size_t seq_len, float *out_hidden, size_t hidden_cap,
                         double *out_max_ball_norm2)
{
    if (!wubu_model_runtime_valid(m) || !tokens || !out_hidden || seq_len == 0u)
        return -1;
    const size_t d = (size_t)m->cfg.d_model;
    if (d == 0u || seq_len > SIZE_MAX / d) return -1;
    if (hidden_cap < seq_len * d) return -1;
    if (!wubu_model_params_finite(m) || !wubu_config_scalars_finite(&m->cfg))
        return -1;
    WuBuSeqThresholds thr;
    if (!wubu_seq_thresholds_from_cfg(&m->cfg, &thr)) return -1;
    if (out_max_ball_norm2) *out_max_ball_norm2 = 0.0;
    (void)seq_forward_backward_impl(m, tokens, seq_len, thr.loops, NULL,
                                    thr.lambda_conf, out_max_ball_norm2, NULL,
                                    NULL, NULL, false, false, 0.0, false,
                                    NULL, out_hidden, NULL, NULL, 1.0f);
    return 0;
}

double wubu_seq_forward_backward(const WuBuModel *m,
                                      const uint8_t *tokens,
                                      size_t seq_len,
                                      double *grad_accum,
                                      double *out_max_ball_norm2)
{
    if (!wubu_model_runtime_valid(m) || !tokens || seq_len == 0u) return -1.0;
    if (!wubu_model_params_finite(m) || !wubu_config_scalars_finite(&m->cfg)) return -1.0;
    /* Thresholds come from WuBuConfig (GAP-0098); fp16/int8 compact telemetry
     * runs alongside the f32 canonical oracle (GAP-0097). */
    WuBuSeqThresholds thr;
    if (!wubu_seq_thresholds_from_cfg(&m->cfg, &thr)) return -1.0;
    if (out_max_ball_norm2) *out_max_ball_norm2 = 0.0;
    const double loss = seq_forward_backward_impl(m, tokens, seq_len,
                                                  thr.loops,
                                                  grad_accum, thr.lambda_conf,
                                                  out_max_ball_norm2, NULL, NULL, NULL,
                                                  true, true, 0.0, false,
                                                  NULL, NULL, NULL, NULL, 1.0f);
    if (grad_accum && isfinite(loss))
        wubu_loop_metric_record(m, thr.loops, loss,
                                out_max_ball_norm2 ? *out_max_ball_norm2 : 0.0,
                                grad_accum, m->n_params);
    return loss;
}

double wubu_seq_forward_backward_loops(const WuBuModel *m,
                                            const uint8_t *tokens,
                                            size_t seq_len,
                                            uint32_t active_loops,
                                            double *grad_accum,
                                            double *out_max_ball_norm2)
{
    if (!wubu_model_runtime_valid(m) || !tokens || seq_len == 0u ||
        active_loops == 0u || active_loops > WUBU_MODEL_MAX_LOOPS) return -1.0;
    if (!wubu_model_params_finite(m) || !wubu_config_scalars_finite(&m->cfg)) return -1.0;
    WuBuSeqThresholds thr;
    if (!wubu_seq_thresholds_from_cfg(&m->cfg, &thr)) return -1.0;
    if (out_max_ball_norm2) *out_max_ball_norm2 = 0.0;
    const double loss = seq_forward_backward_impl(m, tokens, seq_len, active_loops,
                                                  grad_accum, thr.lambda_conf,
                                                  out_max_ball_norm2, NULL, NULL, NULL,
                                                  true, true, 0.0, false,
                                                  NULL, NULL, NULL, NULL, 1.0f);
    if (grad_accum && isfinite(loss))
        wubu_loop_metric_record(m, active_loops, loss,
                                out_max_ball_norm2 ? *out_max_ball_norm2 : 0.0,
                                grad_accum, m->n_params);
    return loss;
}

double wubu_seq_last_token_loss_grad(const WuBuModel *m,
                                     const uint8_t *tokens,
                                     size_t n_tokens,
                                     double *grad_accum,
                                     double *out_max_ball_norm2)
{
    if (!m || !tokens || !grad_accum || n_tokens < 2u) return 0.0;
    return seq_forward_backward_impl(m, tokens, n_tokens - 1u,
                                     effective_loops(&m->cfg),
                                     grad_accum, 0.0, out_max_ball_norm2,
                                     NULL, NULL, NULL, false, false, 0.0, true,
                                     NULL, NULL, NULL, NULL, 1.0f);
}

int wubu_probe_geometric_bn2(const WuBuModel *m,
                             const uint8_t *tokens, size_t seq_len,
                             double *out_bn2)
{
    if (!m || !tokens || seq_len == 0u || !out_bn2) return -1;
    double bn2 = 0.0;
    double loss = seq_forward_backward_impl(m, tokens, seq_len,
                                            effective_loops(&m->cfg),
                                            NULL, 0.0, &bn2, NULL,
                                            NULL, NULL, false, false, 0.0, false,
                                            NULL, NULL, NULL, NULL, 1.0f);
    *out_bn2 = bn2;
    return isfinite(loss) ? 0 : -2;
}

/* Probe-only live block forward: identical seq_forward_backward_impl code path
 * with gradients disabled and no RNG draws.  Used by wubu_block_probe.c. */
double wubu_model_block_probe_forward(const WuBuModel *m,
                                      const uint8_t *tokens, size_t seq_len)
{
    if (!m || !tokens || seq_len == 0u) return -1.0;
    const uint32_t K = effective_loops(&m->cfg);
    return seq_forward_backward_impl(m, tokens, seq_len, K,
                                     NULL, 0.0, NULL, NULL,
                                     NULL, NULL, false, false, 0.0, false,
                                     NULL, NULL, NULL, NULL, 1.0f);
}

int wubu_seq_logits(const WuBuModel *m,
                         const uint8_t *tokens,
                         size_t seq_len,
                         uint32_t active_loops,
                         float *out_logits_256)
{
    if (!wubu_model_runtime_valid(m) || !tokens || !out_logits_256 || seq_len == 0u) return -1;
    if (active_loops > WUBU_MODEL_MAX_LOOPS) return -1;
    if (!wubu_model_params_finite(m) || !wubu_config_scalars_finite(&m->cfg)) return -1;
    /* Config-derived thresholds (WuBuConfig) + compact fp16/int8 output variant
     * for edge deployment (see wubu_seq_logits_compact). */
    WuBuSeqThresholds thr;
    if (!wubu_seq_thresholds_from_cfg(&m->cfg, &thr)) return -1;
    const uint32_t k = (active_loops < 1u) ? 1u : active_loops;
    const double loss = seq_forward_backward_impl(m, tokens, seq_len, k,
                                                  NULL, 0.0, NULL, out_logits_256, NULL, NULL,
                                                  false, false, 0.0, false,
                                                  NULL, NULL, NULL, NULL, 1.0f);
    if (!isfinite(loss) || !wubu_float_span_finite(out_logits_256, m->cfg.vocab_size)) return -2;
    return 0;
}

/* Error-bounded int8 compact encoding of the per-position logits (one fp32
 * scale per row), for edge deployment and differential-oracle checks. */
int wubu_seq_logits_compact(const WuBuModel *m, const uint8_t *tokens, size_t seq_len,
                            uint32_t active_loops, int8_t *out_q_logits, float *out_scale)
{
    if (!m || !out_q_logits || !out_scale) return -1;
    if (!wubu_model_runtime_valid(m) || m->cfg.vocab_size > WUBU_MODEL_MAX_VOCAB) return -1;
    float tmp[WUBU_MODEL_MAX_VOCAB];
    int rc = wubu_seq_logits(m, tokens, seq_len, active_loops, tmp);
    if (rc != 0) return rc;
    return wubu_logits_quantize_int8_row(tmp, m->cfg.vocab_size, out_q_logits, out_scale);
}

/* All-position logits [seq_len x vocab] for every position in the sequence.
 * Used by teacher ensembles that need a full per-position logit blend. */
int wubu_seq_logits_all(const WuBuModel *m, const uint8_t *tokens,
                        size_t seq_len, uint32_t active_loops,
                        float *out_logits_all)
{
    if (!wubu_model_runtime_valid(m) || !tokens || !out_logits_all || seq_len == 0u)
        return -1;
    if (active_loops > WUBU_MODEL_MAX_LOOPS) return -1;
    if (!wubu_model_params_finite(m) || !wubu_config_scalars_finite(&m->cfg)) return -1;
    const uint32_t k = (active_loops < 1u) ? 1u : active_loops;
    const double loss = seq_forward_backward_impl(m, tokens, seq_len, k,
                                                  NULL, 0.0, NULL, NULL, NULL, NULL,
                                                  false, false, 0.0, false,
                                                  out_logits_all, NULL, NULL, NULL, 1.0f);
    if (!isfinite(loss) ||
        !wubu_float_span_finite(out_logits_all, seq_len * (size_t)m->cfg.vocab_size))
        return -2;
    return 0;
}

/* ======================================================================== *
 * Plato's Key Manifold Distillation ("Manifold Theft")
 *
 * Live student absorbs a teacher checkpoint through
 *   (1-a) CE  +  a * T^2 * KL(softmax(z_T/T) || softmax(z_S/T))
 *            +  b * HyperbolicInfoNCE(exp_0(h_S), exp_0(P h_T))
 * where P is a learned tangent-space alignment projection so teacher and
 * student may have different d_model / n_layers.
 * ======================================================================== */

typedef struct {
    const WuBuModel    *teacher;
    WuBuDistillConfig   cfg;
    float              *proj;      /* [d_student x d_teacher] */
    double              last_kl;
    double              last_infonce;
    double              last_total;
    /* Hive workers call wubu_seq_distill_grad on the same model concurrently.
     * The alignment projection and the last-loss telemetry are shared state. */
    pthread_mutex_t     mu;
} WuBuDistillState;

static uint64_t distill_splitmix64(uint64_t *state)
{
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

void wubu_distill_default_cfg(WuBuDistillConfig *cfg)
{
    if (!cfg) return;
    cfg->alpha        = 0.5;
    cfg->temperature  = 2.0;
    cfg->infonce      = 0.05;
    cfg->infonce_temp = 0.5;
    cfg->curvature    = 0.0;   /* 0 => use the student's layer-0 curvature */
    cfg->proj_lr      = 1e-3;
    cfg->infonce_neg  = 8;
}

bool wubu_model_distill_active(const WuBuModel *m)
{
    if (!m || !m->distill) return false;
    const WuBuDistillState *ds = (const WuBuDistillState *)m->distill;
    return ds->teacher != NULL;
}

int wubu_model_distill_attach(WuBuModel *m, const WuBuModel *teacher,
                              const WuBuDistillConfig *cfg)
{
    if (!m || !teacher || !cfg) return -1;
    if (!(cfg->alpha > 0.0) && !(cfg->infonce > 0.0)) return -1;
    if (!(cfg->temperature > 0.0) || !(cfg->infonce_temp > 0.0)) return -1;
    if (cfg->alpha > 1.0 || cfg->alpha < 0.0) return -1;
    if (cfg->infonce < 0.0) return -1;
    if (m->cfg.vocab_size != teacher->cfg.vocab_size) return -1;
    if (m->cfg.d_model == 0u || teacher->cfg.d_model == 0u) return -1;

    wubu_model_distill_detach(m);

    WuBuDistillState *ds = (WuBuDistillState *)calloc(1, sizeof *ds);
    if (!ds) return -1;
    const size_t Ds = (size_t)m->cfg.d_model;
    const size_t Dt = (size_t)teacher->cfg.d_model;
    ds->proj = (float *)calloc(Ds * Dt, sizeof(float));
    if (!ds->proj) { free(ds); return -1; }
    if (pthread_mutex_init(&ds->mu, NULL) != 0) { free(ds->proj); free(ds); return -1; }

    uint64_t rng = UINT64_C(0x5755425544495354) ^ (uint64_t)(Ds * 1315423911u + Dt * 2654435761u);
    double scale = 1.0 / sqrt((double)Dt);
    for (size_t i = 0; i < Ds * Dt; i++) {
        double u = (double)(distill_splitmix64(&rng) >> 11) * (1.0 / 9007199254740992.0);
        ds->proj[i] = (float)((2.0 * u - 1.0) * scale);
    }
    if (Ds == Dt) {
        for (size_t i = 0; i < Ds; i++) ds->proj[i * Dt + i] += 1.0f;
    }

    ds->teacher = teacher;
    ds->cfg = *cfg;
    if (!(ds->cfg.curvature > 0.0)) {
        ds->cfg.curvature = (m->cfg.euclidean_mode == 0u) ? wubu_layer_curvature(m, 0u) : 1.0;
    }
    if (ds->cfg.infonce_neg == 0u) ds->cfg.infonce_neg = 1u;

    m->distill = ds;
    return 0;
}

void wubu_model_distill_detach(WuBuModel *m)
{
    if (!m || !m->distill) return;
    WuBuDistillState *ds = (WuBuDistillState *)m->distill;
    pthread_mutex_destroy(&ds->mu);
    free(ds->proj);
    free(ds);
    m->distill = NULL;
}

double wubu_model_distill_last_loss(const WuBuModel *m, double *out_kl, double *out_infonce)
{
    const WuBuDistillState *cds = (m && m->distill) ? (const WuBuDistillState *)m->distill : NULL;
    double total = 0.0, kl = 0.0, infonce = 0.0;
    if (cds) {
        WuBuDistillState *ds = (WuBuDistillState *)cds;
        pthread_mutex_lock(&ds->mu);
        total = ds->last_total;
        kl = ds->last_kl;
        infonce = ds->last_infonce;
        pthread_mutex_unlock(&ds->mu);
    }
    if (out_kl) *out_kl = kl;
    if (out_infonce) *out_infonce = infonce;
    return total;
}

size_t wubu_model_distill_proj_elems(const WuBuModel *m)
{
    const WuBuDistillState *ds = (m && m->distill) ? (const WuBuDistillState *)m->distill : NULL;
    if (!ds || !ds->teacher) return 0u;
    return (size_t)m->cfg.d_model * (size_t)ds->teacher->cfg.d_model;
}

int wubu_model_distill_proj_read(const WuBuModel *m, float *out, size_t out_len)
{
    const WuBuDistillState *cds = (m && m->distill) ? (const WuBuDistillState *)m->distill : NULL;
    if (!cds || !cds->teacher || !out) return -1;
    const size_t n = (size_t)m->cfg.d_model * (size_t)cds->teacher->cfg.d_model;
    if (out_len < n) return -1;
    WuBuDistillState *ds = (WuBuDistillState *)cds;
    pthread_mutex_lock(&ds->mu);
    memcpy(out, ds->proj, n * sizeof(float));
    pthread_mutex_unlock(&ds->mu);
    return 0;
}

/* Forward-only pass that also returns every position's logits and the final
 * hidden state (ln_f-normalized trunk output) needed by the teacher alignment. */
static int seq_forward_logits_hidden(const WuBuModel *m, const uint8_t *tokens,
                                     size_t seq_len, uint32_t active_loops,
                                     float *out_logits, float *out_hidden)
{
    (void)seq_forward_backward_impl(m, tokens, seq_len, active_loops,
                                    NULL, 0.0, NULL, NULL, NULL, NULL,
                                    false, false, 0.0, false,
                                    out_logits, out_hidden, NULL, NULL, 1.0f);
    return 0;
}

/* Hyperbolic InfoNCE whose gradient is returned both for the student ball
 * anchors and for the (projected) teacher positives. */
static double distill_infonce_grad(size_t n, uint32_t dim, double c, double tau,
                                   const double *sball, const double *pball,
                                   const double *nball, size_t n_neg,
                                   double *gs, double *gp)
{
    double invN = 1.0 / (double)n;
    double total = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double *s = sball + i * dim;
        const double *p = pball + i * dim;
        double dpos = 0.0;
        double *gsp = gs + i * dim;
        double *gpp = gp + i * dim;
        double *gs_tmp = (double *)calloc(dim, sizeof(double));
        double *gp_tmp = (double *)calloc(dim, sizeof(double));
        double *sn_tmp = (double *)calloc(dim, sizeof(double));
        double *dn_tmp = (double *)calloc(dim, sizeof(double));
        const double *neg = nball + i * n_neg * dim;
        double *dneg = (double *)calloc(n_neg > 0 ? n_neg : 1, sizeof(double));
        double *pneg = (double *)calloc(n_neg > 0 ? n_neg : 1, sizeof(double));
        if (!gs_tmp || !gp_tmp || !sn_tmp || !dn_tmp || !dneg || !pneg) {
            free(gs_tmp); free(gp_tmp); free(sn_tmp); free(dn_tmp);
            free(dneg); free(pneg);
            return -1.0;
        }
        dpos = wubu_poincare_dist_bwd(c, s, p, 1.0, gsp, gpp, NULL, dim);

        double mx = -dpos / tau;
        for (size_t j = 0; j < n_neg; j++) {
            const double *nj = neg + j * dim;
            dneg[j] = wubu_poincare_dist_bwd(c, s, nj, 1.0, sn_tmp, dn_tmp, NULL, dim);
            double ln = -dneg[j] / tau;
            if (ln > mx) mx = ln;
        }
        double zsum = exp(-dpos / tau - mx);
        for (size_t j = 0; j < n_neg; j++) {
            pneg[j] = exp(-dneg[j] / tau - mx);
            zsum += pneg[j];
        }
        double ppos = exp(-dpos / tau - mx) / zsum;
        total += (mx + dpos / tau) + log(zsum);

        double cpos = invN * (1.0 - ppos) / tau;
        for (uint32_t k = 0; k < dim; k++) {
            gs_tmp[k] = cpos * gsp[k];
            gp_tmp[k] = cpos * gpp[k];
        }
        for (size_t j = 0; j < n_neg; j++) {
            double cn = -invN * pneg[j] / zsum / tau;
            const double *nj = neg + j * dim;
            wubu_poincare_dist_bwd(c, s, nj, cn, sn_tmp, dn_tmp, NULL, dim);
            for (uint32_t k = 0; k < dim; k++) gs_tmp[k] += sn_tmp[k];
        }
        for (uint32_t k = 0; k < dim; k++) {
            gsp[k] = gs_tmp[k];
            gpp[k] = gp_tmp[k];
        }
        free(gs_tmp); free(gp_tmp); free(sn_tmp); free(dn_tmp);
        free(dneg); free(pneg);
    }
    return total * invN;
}

double wubu_seq_distill_grad(const WuBuModel *m, const uint8_t *tokens, size_t seq_len,
                             uint32_t active_loops, double *grad_accum,
                             double *out_max_ball_norm2, double mtp_weight_override,
                             float **scratch_buf, size_t *scratch_cap)
{
    if (!m || !tokens || !grad_accum) return 0.0;
    WuBuDistillState *ds = (WuBuDistillState *)m->distill;
    if (!ds || !ds->teacher) {
        return seq_forward_backward_impl(m, tokens, seq_len, active_loops, grad_accum,
                                         (double)m->cfg.lambda_conf, out_max_ball_norm2,
                                         NULL, scratch_buf, scratch_cap, true, true,
                                         mtp_weight_override, false,
                                         NULL, NULL, NULL, NULL, 1.0f);
    }

    const WuBuModel *teacher = ds->teacher;
    const WuBuDistillConfig *cfg = &ds->cfg;
    const size_t T  = seq_len;
    const size_t V  = (size_t)m->cfg.vocab_size;
    const size_t D  = (size_t)m->cfg.d_model;
    const size_t Dt = (size_t)teacher->cfg.d_model;
    const double c  = cfg->curvature;

    float *zs  = (float *)malloc(T * V * sizeof(float));
    float *zt  = (float *)malloc(T * V * sizeof(float));
    float *hs  = (float *)malloc(T * D * sizeof(float));
    float *ht  = (float *)malloc(T * Dt * sizeof(float));
    float *glogit = (float *)calloc(T * V, sizeof(float));
    float *ghid   = (float *)calloc(T * D, sizeof(float));
    if (!zs || !zt || !hs || !ht || !glogit || !ghid) {
        free(zs); free(zt); free(hs); free(ht); free(glogit); free(ghid);
        return seq_forward_backward_impl(m, tokens, seq_len, active_loops, grad_accum,
                                         (double)m->cfg.lambda_conf, out_max_ball_norm2,
                                         NULL, scratch_buf, scratch_cap, true, true,
                                         mtp_weight_override, false,
                                         NULL, NULL, NULL, NULL, 1.0f);
    }
    seq_forward_logits_hidden(m, tokens, T, active_loops, zs, hs);
    seq_forward_logits_hidden(teacher, tokens, T, active_loops, zt, ht);

    double kl_loss = 0.0, infonce_loss = 0.0;
    const double softcap = (m->cfg.logit_softcap > 0.0f) ? (double)m->cfg.logit_softcap : 0.0;

    /* ---- Temperature-scaled KL logit distillation ---- */
    if (cfg->alpha > 0.0) {
        WuBuPlatoDistillCfg pcfg;
        wubu_plato_distill_default_cfg(&pcfg);
        pcfg.temperature = cfg->temperature;
        pcfg.alpha_repr  = 0.0;
        pcfg.alpha_kl    = cfg->alpha;
        WuBuPlatoTeacherView tv[1];
        memset(tv, 0, sizeof tv);
        tv[0].weight = 1.0;
        tv[0].logits = zt;
        double lkl = 0.0;
        (void)wubu_plato_distill_loss_grad(&pcfg, T, 0u, (uint32_t)V,
                                           NULL, zs, tv, 1u,
                                           NULL, glogit, NULL, &lkl);
        kl_loss = lkl;
        if (softcap > 0.0) {
            for (size_t i = 0; i < T * V; i++) {
                double u = (double)zs[i] / softcap;
                double jac = 1.0 - u * u;
                if (jac < 0.0) jac = 0.0;
                glogit[i] = (float)((double)glogit[i] * jac);
            }
        }
    }

    /* ---- Hyperbolic InfoNCE over hidden states (learned alignment) ---- */
    if (cfg->infonce > 0.0) {
        const size_t proj_n = D * Dt;
        double *us = (double *)calloc(T * D, sizeof(double));
        double *up = (double *)calloc(T * D, sizeof(double));
        double *sb = (double *)calloc(T * D, sizeof(double));
        double *pb = (double *)calloc(T * D, sizeof(double));
        double *gsb = (double *)calloc(T * D, sizeof(double));
        double *gpb = (double *)calloc(T * D, sizeof(double));
        size_t n_neg = cfg->infonce_neg;
        if (n_neg + 1u > T) n_neg = (T > 1u) ? (T - 1u) : 0u;
        double *nball = (double *)calloc(T * (n_neg ? n_neg : 1u) * D, sizeof(double));
        /* Hive workers share one distillation state, so the alignment
         * projection is snapshotted once per call and updates are committed
         * atomically after the call instead of being written in place. */
        float  *proj_snap  = (float *)malloc(proj_n * sizeof(float));
        double *proj_delta = (double *)calloc(proj_n, sizeof(double));
        if (!us || !up || !sb || !pb || !gsb || !gpb || !nball || !proj_snap || !proj_delta) {
            free(us); free(up); free(sb); free(pb); free(gsb); free(gpb); free(nball);
            free(proj_snap); free(proj_delta);
        } else {
            pthread_mutex_lock(&ds->mu);
            memcpy(proj_snap, ds->proj, proj_n * sizeof(float));
            pthread_mutex_unlock(&ds->mu);
            double hscale = 1.0 / sqrt((double)D);
            for (size_t t = 0; t < T; t++) {
                const float *h = hs + t * D;
                for (size_t i = 0; i < D; i++) us[t * D + i] = (double)h[i] * hscale;
                /* projection: up[t] = P * ht[t] */
                for (size_t i = 0; i < D; i++) {
                    double acc = 0.0;
                    const float *prow = proj_snap + i * Dt;
                    const float *hrow = ht + t * Dt;
                    for (size_t j = 0; j < Dt; j++) acc += (double)prow[j] * (double)hrow[j];
                    up[t * D + i] = acc;
                }
                wubu_exp_map_zero(c, us + t * D, sb + t * D, D);
                wubu_exp_map_zero(c, up + t * D, pb + t * D, D);
            }
            if (n_neg > 0u) {
                size_t step = (T - 1u) / n_neg;
                if (step < 1u) step = 1u;
                for (size_t t = 0; t < T; t++) {
                    for (size_t j = 0; j < n_neg; j++) {
                        size_t idx = (t + (j + 1u) * step) % T;
                        if (idx == t) idx = (idx + 1u) % T;
                        memcpy(nball + (t * n_neg + j) * D, pb + idx * D, D * sizeof(double));
                    }
                }
            }
            if (n_neg > 0u) {
                infonce_loss = distill_infonce_grad(T, (uint32_t)D, c, cfg->infonce_temp,
                                                    sb, pb, nball, n_neg, gsb, gpb);
                if (infonce_loss >= 0.0) {
                    infonce_loss *= cfg->infonce;
                    /* chain through exp_0 to the tangent vectors */
                    for (size_t t = 0; t < T; t++) {
                        double gu_s[256], gu_p[256];
                        double *v1 = (D <= 256u) ? gu_s : (double *)malloc(D * sizeof(double));
                        double *v2 = (D <= 256u) ? gu_p : (double *)malloc(D * sizeof(double));
                        if (!v1 || !v2) { free(v1); free(v2); continue; }
                        wubu_exp_map_zero_bwd(c, us + t * D, gsb + t * D, v1, NULL, D);
                        wubu_exp_map_zero_bwd(c, up + t * D, gpb + t * D, v2, NULL, D);
                        /* student hidden gradient: beta * dL/dh_S */
                        for (size_t i = 0; i < D; i++) {
                            ghid[t * D + i] += (float)(cfg->infonce * v1[i] * hscale);
                        }
                        /* learned alignment projection: dL/dP += g_up (x) h_t */
                        double clip = 0.0;
                        for (size_t i = 0; i < D; i++) clip += v2[i] * v2[i];
                        clip = sqrt(clip);
                        double pscale = (clip > 4.0) ? (4.0 / clip) : 1.0;
                        for (size_t i = 0; i < D; i++) {
                            double gi = cfg->proj_lr * pscale * cfg->infonce * v2[i];
                            const float *hrow = ht + t * Dt;
                            double *pdelta = proj_delta + i * Dt;
                            for (size_t j = 0; j < Dt; j++) {
                                pdelta[j] += gi * (double)hrow[j];
                            }
                        }
                        if (v1 != gu_s) free(v1);
                        if (v2 != gu_p) free(v2);
                    }
                    pthread_mutex_lock(&ds->mu);
                    for (size_t i = 0; i < proj_n; i++) {
                        ds->proj[i] = (float)((double)ds->proj[i] - proj_delta[i]);
                    }
                    pthread_mutex_unlock(&ds->mu);
                }
            }
            free(us); free(up); free(sb); free(pb); free(gsb); free(gpb); free(nball);
            free(proj_snap); free(proj_delta);
        }
    }

    double loss = seq_forward_backward_impl(m, tokens, seq_len, active_loops, grad_accum,
                                            (double)m->cfg.lambda_conf, out_max_ball_norm2,
                                            NULL, NULL, NULL, true, true,
                                            mtp_weight_override, false,
                                            NULL, NULL, glogit, ghid, 1.0f);
    const double total_loss = loss + kl_loss + infonce_loss;
    pthread_mutex_lock(&ds->mu);
    ds->last_kl = kl_loss;
    ds->last_infonce = infonce_loss;
    ds->last_total = total_loss;
    pthread_mutex_unlock(&ds->mu);

    free(zs); free(zt); free(hs); free(ht); free(glogit); free(ghid);
    return total_loss;
}

/* Distil one sequence against caller-supplied teacher logits [seq_len x vocab].
 * Used when a wizard pipeline has already blended several teacher logits on
 * the Poincare ball; reuses the same temperature-scaled KL path as
 * wubu_seq_distill_grad without requiring an attached single teacher. */
double wubu_seq_distill_target_grad(const WuBuModel *m, const uint8_t *tokens,
                                    size_t seq_len, uint32_t active_loops,
                                    const float *target_logits, double temperature,
                                    double *grad_accum, double *out_max_ball_norm2,
                                    float **scratch_buf, size_t *scratch_cap,
                                    double *out_kl)
{
    if (out_kl) *out_kl = 0.0;
    if (!m || !tokens || !target_logits || !grad_accum) return -1.0;
    if (!(temperature > 0.0) || !isfinite(temperature)) return -1.0;
    if (seq_len == 0u) return -1.0;

    const size_t T = seq_len;
    const size_t V = (size_t)m->cfg.vocab_size;
    const size_t D = (size_t)m->cfg.d_model;
    if (V == 0u || D == 0u) return -1.0;
    for (size_t i = 0u; i < T * V; i++) {
        if (!isfinite((double)target_logits[i])) return -1.0;
    }

    float *zs = (float *)malloc(T * V * sizeof(float));
    float *glogit = (float *)calloc(T * V, sizeof(float));
    float *ghid = (float *)calloc(T * D, sizeof(float));
    if (!zs || !glogit || !ghid) {
        free(zs); free(glogit); free(ghid);
        return -1.0;
    }

    seq_forward_logits_hidden(m, tokens, T, active_loops, zs, NULL);

    WuBuPlatoDistillCfg pcfg;
    wubu_plato_distill_default_cfg(&pcfg);
    pcfg.temperature = temperature;
    pcfg.alpha_repr = 0.0;
    pcfg.alpha_kl = 1.0;
    WuBuPlatoTeacherView tv[1];
    memset(tv, 0, sizeof tv);
    tv[0].weight = 1.0;
    tv[0].logits = target_logits;
    double lkl = 0.0;
    double total = wubu_plato_distill_loss_grad(&pcfg, T, 0u, (uint32_t)V,
                                                NULL, zs, tv, 1u,
                                                NULL, glogit, NULL, &lkl);
    if (!isfinite(total) || !isfinite(lkl) || total < 0.0) {
        free(zs);
        free(glogit);
        free(ghid);
        return -1.0;
    }

    double softcap = (m->cfg.logit_softcap > 0.0f) ? (double)m->cfg.logit_softcap : 0.0;
    if (softcap > 0.0) {
        for (size_t i = 0u; i < T * V; i++) {
            double u = (double)zs[i] / softcap;
            double jac = 1.0 - u * u;
            if (jac < 0.0) jac = 0.0;
            glogit[i] = (float)((double)glogit[i] * jac);
        }
    }

    double loss = seq_forward_backward_impl(m, tokens, seq_len, active_loops, grad_accum,
                                            (double)m->cfg.lambda_conf, out_max_ball_norm2,
                                            NULL, scratch_buf, scratch_cap,
                                            true, true, 0.0, false,
                                            NULL, NULL, glogit, ghid, 0.0f);
    free(zs);
    free(glogit);
    free(ghid);
    if (out_kl) *out_kl = lkl;
    return loss;
}

double wubu_seq_reverse_kl_grad(const WuBuModel *m,
                                const uint8_t *tokens,
                                size_t seq_len,
                                uint32_t active_loops,
                                const float *teacher_logits,
                                const uint8_t *position_mask,
                                double temperature,
                                double *grad_accum,
                                double *out_max_ball_norm2,
                                double *out_kl)
{
    if (out_kl) *out_kl = 0.0;
    if (!m || !tokens || !teacher_logits || !grad_accum) return -1.0;
    if (!(temperature > 0.0) || !isfinite(temperature)) return -1.0;
    if (seq_len == 0u) return -1.0;

    const size_t T = seq_len;
    const size_t V = (size_t)m->cfg.vocab_size;
    if (V == 0u) return -1.0;
    for (size_t i = 0u; i < T * V; i++) {
        if (!isfinite((double)teacher_logits[i])) return -1.0;
    }

    float *zs = (float *)malloc(T * V * sizeof(float));
    float *glogit = (float *)calloc(T * V, sizeof(float));
    double *logp = (double *)malloc(V * sizeof(double));
    double *logq = (double *)malloc(V * sizeof(double));
    if (!zs || !glogit || !logp || !logq) {
        free(zs); free(glogit); free(logp); free(logq);
        return -1.0;
    }
    if (seq_forward_logits_hidden(m, tokens, T, active_loops, zs, NULL) != 0) {
        free(zs); free(glogit); free(logp); free(logq);
        return -1.0;
    }

    const double invT = 1.0 / temperature;
    size_t n_pos = 0u;
    double total_kl = 0.0;
    for (size_t t = 0u; t < T; t++) {
        if (position_mask && !position_mask[t]) continue;
        const float *zst = zs + t * V;
        const float *ztt = teacher_logits + t * V;
        double max_s = (double)zst[0] * invT;
        double max_t = (double)ztt[0] * invT;
        for (size_t v = 1u; v < V; v++) {
            double a = (double)zst[v] * invT;
            double b = (double)ztt[v] * invT;
            if (a > max_s) max_s = a;
            if (b > max_t) max_t = b;
        }
        double sum_s = 0.0, sum_t = 0.0;
        for (size_t v = 0u; v < V; v++) {
            sum_s += exp((double)zst[v] * invT - max_s);
            sum_t += exp((double)ztt[v] * invT - max_t);
        }
        if (!(sum_s > 0.0) || !(sum_t > 0.0) ||
            !isfinite(sum_s) || !isfinite(sum_t)) {
            free(zs); free(glogit); free(logp); free(logq);
            return -1.0;
        }
        double lov_s = max_s + log(sum_s);
        double lov_t = max_t + log(sum_t);
        for (size_t v = 0u; v < V; v++) {
            logp[v] = (double)zst[v] * invT - lov_s;
            logq[v] = (double)ztt[v] * invT - lov_t;
        }
        double kl = 0.0;
        for (size_t v = 0u; v < V; v++) {
            double pv = exp(logp[v]);
            kl += pv * (logp[v] - logq[v]);
        }
        if (!isfinite(kl)) {
            free(zs); free(glogit); free(logp); free(logq);
            return -1.0;
        }
        float *gt = glogit + t * V;
        for (size_t v = 0u; v < V; v++) {
            double pv = exp(logp[v]);
            double g = temperature * pv * (logp[v] - logq[v] - kl);
            gt[v] = (float)g;
        }
        total_kl += kl;
        n_pos++;
    }
    free(logp);
    free(logq);

    if (n_pos == 0u) {
        free(zs);
        free(glogit);
        return 0.0;
    }
    const double inv_n = 1.0 / (double)n_pos;
    for (size_t i = 0u; i < T * V; i++) glogit[i] = (float)((double)glogit[i] * inv_n);

    double softcap = (m->cfg.logit_softcap > 0.0f) ? (double)m->cfg.logit_softcap : 0.0;
    if (softcap > 0.0) {
        for (size_t i = 0u; i < T * V; i++) {
            double u = (double)zs[i] / softcap;
            double jac = 1.0 - u * u;
            if (jac < 0.0) jac = 0.0;
            glogit[i] = (float)((double)glogit[i] * jac);
        }
    }

    (void)seq_forward_backward_impl(m, tokens, seq_len, active_loops, grad_accum,
                                    (double)m->cfg.lambda_conf, out_max_ball_norm2,
                                    NULL, NULL, NULL, true, true, 0.0, false,
                                    NULL, NULL, glogit, NULL, 0.0f);
    free(zs);
    free(glogit);
    /* The logit gradient above is temperature-scaled
     * (g = T * p * (log p - log q - KL)), which is the exact gradient of
     * T^2 * KL(softmax(z/T) || softmax(z_t/T)).  Report that differentiated
     * loss so the returned value/out_kl match the gradient (and match
     * wubu_seq_distill_target_grad, which also returns a T^2-scaled KL). */
    const double mean_kl = total_kl * inv_n;
    const double scaled_kl = mean_kl * temperature * temperature;
    if (out_kl) *out_kl = scaled_kl;
    return scaled_kl;
}

/* ---------------- Evaluation ---------------- */
static int cmp_double_asc(const void *a, const void *b)
{
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

int wubu_eval_bytes_ex(const WuBuModel *m,
                       const uint8_t *data,
                       size_t data_len,
                       int max_seqs,
                       size_t eval_stride,
                       uint32_t active_loops,
                       WuBuEvalStats *out)
{
    if (!m || !data || !out) return -1;
    memset(out, 0, sizeof(*out));
    /* W2500-2260: explicit error and NAN bpc when input is shorter than one prediction */
    if (data_len < 3u) {
        out->loss     = (double)NAN;
        out->bpc      = (double)NAN;
        out->ppl      = (double)NAN;
        out->err_code = WUBU_EVAL_ERR_TOO_SHORT;
        return -1;
    }
    size_t T = wubu_effective_byte_window(&m->cfg);
    /* W2500-2259: clamp short eval split to data_len-1 with explicit stderr warning */
    if (data_len <= T + 1u) {
        T = data_len - 1u;
        fprintf(stderr, "[wubu_eval] warning: short eval split (%zu bytes <= ctx_len+1); clamped T=%zu\n",
                data_len, T);
    }
    uint32_t loops = (active_loops > 0u) ? active_loops : effective_loops(&m->cfg);
    if (loops > WUBU_MODEL_MAX_LOOPS) loops = WUBU_MODEL_MAX_LOOPS;

    size_t stride = eval_stride;
    size_t n_seqs = 1u;
    bool even_spacing = false;
    if (stride > 0u) {
        size_t span = (data_len > T + 1u) ? (data_len - 1u - T) : 0u;
        size_t n_avail = span / stride + 1u;
        n_seqs = (max_seqs > 0 && (size_t)max_seqs < n_avail) ? (size_t)max_seqs : n_avail;
    } else {
        size_t n_avail = (data_len - 1u) / T;
        if (n_avail == 0u) n_avail = 1u;
        n_seqs = (max_seqs > 0 && (size_t)max_seqs < n_avail) ? (size_t)max_seqs : n_avail;
        even_spacing = (n_seqs > 1u && data_len > T + 1u);
    }

    double *win_bpc = (double *)malloc(n_seqs * sizeof(double));
    if (!win_bpc) return -1;

    double loss_sum = 0.0;
    double max_bn2 = 0.0;
    double worst_bpc = 0.0;
    float *eval_scratch = NULL;
    size_t eval_scratch_cap = 0u;
    /* W2500-2264: start throughput timer after allocation/setup */
    double t0 = now_sec();
    for (size_t i = 0; i < n_seqs; i++) {
        size_t off = 0u;
        if (even_spacing) {
            /* W2500-2262: deterministic evenly spaced eval windows */
            off = (i * (data_len - T - 1u)) / (n_seqs - 1u);
        } else {
            off = i * stride;
            if (off + T >= data_len) off = data_len - T - 1u;
        }
        double bn2 = 0.0;
        double wloss = seq_forward_backward_impl(m, data + off, T,
                                                 loops,
                                                 NULL, 0.0, &bn2, NULL,
                                                 &eval_scratch, &eval_scratch_cap, false, false, 0.0, false,
                                                 NULL, NULL, NULL, NULL, 1.0f);
        loss_sum += wloss;
        double wb = wloss / WUBU_LN2;
        win_bpc[i] = wb;
        if (wb > worst_bpc) worst_bpc = wb;
        if (bn2 > max_bn2) max_bn2 = bn2;
    }
    double dt = now_sec() - t0;
    double avg_loss = loss_sum / (double)n_seqs;
    double avg_bpc  = avg_loss / WUBU_LN2;

    /* W2500-2266: per-window BPC variance and worst-window BPC */
    double var_sum = 0.0;
    for (size_t i = 0; i < n_seqs; i++) {
        double d = win_bpc[i] - avg_bpc;
        var_sum += d * d;
    }
    double bpc_var = (n_seqs > 1u) ? (var_sum / (double)(n_seqs - 1u)) : 0.0;

    /* W2500-2254: deterministic 1000-resample bootstrap 95% CI */
    double ci_lo = avg_bpc;
    double ci_hi = avg_bpc;
    if (n_seqs > 1u) {
        enum { N_BOOT = 1000 };
        double boot_means[N_BOOT];
        uint64_t rng = 0x57554255424F4F54ULL ^ (uint64_t)n_seqs;
        for (int b = 0; b < N_BOOT; b++) {
            double s = 0.0;
            for (size_t i = 0; i < n_seqs; i++) {
                rng = wubu_splitmix64(rng);
                s += win_bpc[rng % n_seqs];
            }
            boot_means[b] = s / (double)n_seqs;
        }
        qsort(boot_means, N_BOOT, sizeof(double), cmp_double_asc);
        ci_lo = boot_means[25];
        ci_hi = boot_means[974];
    }

    out->loss             = avg_loss;
    out->bpc              = avg_bpc;
    out->ppl              = exp(avg_loss < 40.0 ? avg_loss : 40.0);
    out->tokens_evaluated = n_seqs * T;
    out->eval_tok_per_sec = (dt > 1e-9) ? ((double)out->tokens_evaluated / dt) : 0.0;
    out->max_ball_norm2   = max_bn2;
    out->bpc_var          = bpc_var;
    out->worst_window_bpc = worst_bpc;
    out->bpc_ci95_lo      = ci_lo;
    out->bpc_ci95_hi      = ci_hi;
    out->err_code         = 0;
    free(win_bpc);
    free(eval_scratch);
    return 0;
}

int wubu_curv_moe_load_probe(const WuBuModel *m, const uint8_t *data, size_t data_len,
                             int max_seqs, double *out_loads, size_t cap)
{
    if (!m || m->cfg.curv_moe_experts == 0u || !data || data_len < 3u || !out_loads)
        return -1;
    const uint32_t E = m->cfg.curv_moe_experts;
    const size_t L = (size_t)m->cfg.n_layers;
    if (L == 0u || cap < L * (size_t)E) return -1;
    for (size_t i = 0; i < L * (size_t)E; i++) out_loads[i] = 0.0;
    size_t T = wubu_effective_byte_window(&m->cfg);
    if (data_len <= T + 1u) T = data_len - 1u;
    if (T == 0u) return -1;
    size_t n_seqs = (data_len - 1u) / T;
    if (n_seqs < 1u) n_seqs = 1u;
    if (max_seqs > 0 && (size_t)max_seqs < n_seqs) n_seqs = (size_t)max_seqs;
    uint32_t loops = effective_loops(&m->cfg);
    if (loops > WUBU_MODEL_MAX_LOOPS) loops = WUBU_MODEL_MAX_LOOPS;
    float *scratch = NULL;
    size_t scratch_cap = 0u;
    g_curv_moe_loads_out = out_loads;
    g_curv_moe_loads_e = E;
    for (size_t i = 0; i < n_seqs; i++) {
        size_t off = (n_seqs > 1u) ? (i * (data_len - T - 1u)) / (n_seqs - 1u) : 0u;
        double bn2 = 0.0;
        (void)seq_forward_backward_impl(m, data + off, T, loops, NULL, 0.0, &bn2, NULL,
                                        &scratch, &scratch_cap, false, false, 0.0, false,
                                        NULL, NULL, NULL, NULL, 1.0f);
    }
    free(scratch);
    g_curv_moe_loads_out = NULL;
    g_curv_moe_loads_e = 0u;
    return 0;
}

/* W2500-2251 & W2500-2257: Per-byte predictive entropy / MI & 4-class byte BPC breakdown */
static uint8_t classify_byte_class(uint8_t b)
{
    if ((b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')) return 0u; /* letters */
    if (b >= '0' && b <= '9') return 1u;                             /* digits */
    if (b == ' ' || b == '\t' || b == '\n' || b == '\r') return 3u; /* whitespace */
    if (b >= 33u && b <= 126u) return 2u;                            /* punctuation */
    return 3u;                                                       /* other */
}

int wubu_eval_diagnostics(const WuBuModel *m, const uint8_t *data, size_t data_len,
                          size_t max_bytes, WuBuEvalDiagnostics *out)
{
    if (!m || !data || !out || data_len < 3u) return -1;
    memset(out, 0, sizeof(*out));
    WuBuState st;
    if (wubu_state_init(&st, &m->cfg) != 0) return -1;

    size_t limit = data_len - 1u;
    if (max_bytes > 0u && max_bytes < limit) limit = max_bytes;
    float logits[WUBU_MODEL_MAX_VOCAB];
    const uint32_t V = 256u;

    double ce_sum = 0.0;
    double ent_sum = 0.0;
    double cls_sum[4] = {0.0, 0.0, 0.0, 0.0};
    size_t cls_cnt[4] = {0u, 0u, 0u, 0u};

    for (size_t i = 0; i < limit; i++) {
        wubu_step_token(m, &st, data[i], logits);
        float max_l = logits[0];
        for (uint32_t v = 1; v < V; v++) {
            if (logits[v] > max_l) max_l = logits[v];
        }
        double z = 0.0;
        double probs[256];
        for (uint32_t v = 0; v < V; v++) {
            double e = exp((double)(logits[v] - max_l));
            probs[v] = e;
            z += e;
        }
        double inv_z = (z > 0.0) ? (1.0 / z) : 0.0;
        double ent_nats = 0.0;
        for (uint32_t v = 0; v < V; v++) {
            double p = probs[v] * inv_z;
            if (p > 1e-15) ent_nats -= p * log(p);
        }
        uint8_t tgt = data[i + 1u];
        double pt = probs[tgt] * inv_z;
        double ce_bits = -log(pt > 1e-15 ? pt : 1e-15) / WUBU_LN2;
        double ent_bits = ent_nats / WUBU_LN2;
        ce_sum += ce_bits;
        ent_sum += ent_bits;
        uint8_t cls = classify_byte_class(tgt);
        cls_sum[cls] += ce_bits;
        cls_cnt[cls] += 1u;
    }
    wubu_state_free(&st);

    out->total_scored       = limit;
    out->mean_ce_bits       = (limit > 0u) ? (ce_sum / (double)limit) : 0.0;
    out->mean_pred_ent_bits = (limit > 0u) ? (ent_sum / (double)limit) : 0.0;
    out->calibration_gap    = out->mean_ce_bits - out->mean_pred_ent_bits;
    for (int c = 0; c < 4; c++) {
        out->class_counts[c] = cls_cnt[c];
        out->class_bpc[c]    = (cls_cnt[c] > 0u) ? (cls_sum[c] / (double)cls_cnt[c]) : 0.0;
    }
    return 0;
}

int wubu_eval_bytes(const WuBuModel *m,
                    const uint8_t *data,
                    size_t data_len,
                    int max_seqs,
                    WuBuEvalStats *out)
{
    return wubu_eval_bytes_ex(m, data, data_len, max_seqs, 0u, 0u, out);
}

/* W2500-2271: Eval determinism self-check on repeated identical windows */
int wubu_eval_determinism_check(const WuBuModel *m,
                                const uint8_t *data,
                                size_t data_len,
                                double *out_diff)
{
    if (!m || !data || data_len < 3u) return -1;
    WuBuEvalStats e1, e2;
    if (wubu_eval_bytes_ex(m, data, data_len, 1, 0u, 0u, &e1) != 0) return -1;
    if (wubu_eval_bytes_ex(m, data, data_len, 1, 0u, 0u, &e2) != 0) return -1;
    double diff = fabs(e1.loss - e2.loss);
    if (out_diff) *out_diff = diff;
    return (diff <= 1e-9) ? 0 : -1;
}

/* W2500-2301 & W2500-2304: Per-layer curvature probe & collapse detector */
int wubu_curvature_probe(const WuBuModel *m, double out_c[WUBU_MODEL_MAX_LAYERS])
{
    if (!m || !out_c) return -1;
    uint32_t nl = m->cfg.n_layers;
    if (nl > WUBU_MODEL_MAX_LAYERS) nl = WUBU_MODEL_MAX_LAYERS;
    for (uint32_t l = 0; l < nl; l++) out_c[l] = wubu_layer_curvature(m, l);
    return (int)nl;
}

bool wubu_curvature_collapse_check(const WuBuModel *m,
                                   double *out_min,
                                   double *out_max,
                                   double *out_mean)
{
    double c[WUBU_MODEL_MAX_LAYERS];
    int nl = wubu_curvature_probe(m, c);
    if (nl <= 0) return false;
    double mn = c[0], mx = c[0], sum = 0.0;
    for (int l = 0; l < nl; l++) {
        if (c[l] < mn) mn = c[l];
        if (c[l] > mx) mx = c[l];
        sum += c[l];
    }
    double mean = sum / (double)nl;
    if (out_min)  *out_min  = mn;
    if (out_max)  *out_max  = mx;
    if (out_mean) *out_mean = mean;
    if (nl < 2) return false;
    return (mx - mn) < 1e-5 * fabs(mean);
}

/* W2500-2351: 8-gram repetition ratio detector (64K open-addressed uint64 hash table) */
double wubu_detect_8gram_rep(const uint8_t *buf, size_t len,
                             size_t *out_repeated, size_t *out_total)
{
    if (out_repeated) *out_repeated = 0u;
    if (out_total)    *out_total    = 0u;
    if (!buf || len < 8u) return 0.0;

    enum { HT_CAP = 65536u, HT_MASK = HT_CAP - 1u };
    uint64_t *keys = (uint64_t *)calloc(HT_CAP, sizeof(uint64_t));
    uint8_t  *used = (uint8_t  *)calloc(HT_CAP, sizeof(uint8_t));
    if (!keys || !used) { free(keys); free(used); return 0.0; }

    size_t total = len - 7u;
    size_t repeated = 0u;
    size_t filled = 0u;
    for (size_t i = 0; i < total; i++) {
        uint64_t k = 0ULL;
        memcpy(&k, buf + i, 8u);
        uint64_t h = (k ^ (k >> 33)) * 0xff51afd7ed558ccdULL;
        size_t slot = (size_t)(h & HT_MASK);
        bool found = false;
        for (size_t probe = 0; probe < HT_CAP; probe++) {
            size_t idx = (slot + probe) & HT_MASK;
            if (!used[idx]) {
                if (filled * 2u < HT_CAP) {
                    used[idx] = 1u;
                    keys[idx] = k;
                    filled++;
                }
                break;
            }
            if (keys[idx] == k) {
                found = true;
                break;
            }
        }
        if (found) repeated++;
    }
    free(keys);
    free(used);
    if (out_repeated) *out_repeated = repeated;
    if (out_total)    *out_total    = total;
    return (total > 0u) ? ((double)repeated / (double)total) : 0.0;
}

/* W2500-2375: Aggregate slop verdict combining 8-gram rep, entropy, unigram KL, self-BPC */
int wubu_slop_verdict(const WuBuModel *m, const uint8_t *buf, size_t len,
                      WuBuSlopReport *out)
{
    if (!buf || len == 0u || !out) return -1;
    memset(out, 0, sizeof(*out));
    out->rep_8gram_ratio = wubu_detect_8gram_rep(buf, len, NULL, NULL);

    size_t counts[256];
    memset(counts, 0, sizeof(counts));
    for (size_t i = 0; i < len; i++) counts[buf[i]]++;

    double H = 0.0;
    double kl = 0.0;
    const double inv_n = 1.0 / (double)len;
    const double q_printable = 0.96 / 95.0;
    const double q_other     = 0.04 / 161.0;
    for (int b = 0; b < 256; b++) {
        if (counts[b] == 0u) continue;
        double p = (double)counts[b] * inv_n;
        H -= p * log2(p);
        double q = (b >= 32 && b <= 126) ? q_printable : q_other;
        kl += p * log(p / q);
    }
    out->shannon_entropy = H;
    out->unigram_kl      = kl;

    if (m && len >= 4u) {
        WuBuEvalStats ev;
        if (wubu_eval_bytes_ex(m, buf, len, 4, 0u, 0u, &ev) == 0) {
            out->self_bpc = ev.bpc;
        }
    }

    int score = 0;
    if (out->rep_8gram_ratio > 0.35) score++;
    if (out->shannon_entropy < 2.2)  score++;
    if (out->unigram_kl > 3.5)       score++;
    if (m && out->self_bpc > 0.0 && (out->self_bpc < 0.25 || out->self_bpc > 9.0)) score++;
    out->slop_score = score;
    return (score >= 2) ? 1 : 0;
}

/* ---------------- Shared WuBuHive Optimizer Step ---------------- */
typedef struct {
    const WuBuModel *model;
    const uint8_t       *train_data;
    size_t               train_len;
    int                  batch_size;
    int                  batch_offset;
    uint64_t             step_seed;
    uint32_t             active_loops;
    double               max_bn2_per_worker[64];
    float              **worker_scratch;
    size_t              *worker_scratch_cap;
    double               mtp_weight;
    int                  accum_steps;   /* async full-step micro-batch accumulation inside one launch */
} HiveTrainCtx;

static void hive_model_worker(int worker_rank,
                             int active_workers,
                             void *shared_ctx,
                             double *local_grad,
                             size_t n_params,
                             double *local_loss_out,
                             size_t *local_samples_out)
{
    (void)n_params;
    HiveTrainCtx *ctx = (HiveTrainCtx *)shared_ctx;
    const size_t T = wubu_effective_byte_window(&ctx->model->cfg);
    const size_t max_off = ctx->train_len - T - 1u;

    double loss_sum = 0.0;
    double max_bn2 = 0.0;
    size_t count = 0;

    for (int b = worker_rank; b < ctx->batch_size; b += active_workers) {
        uint64_t s = ctx->step_seed ^ ((uint64_t)(ctx->batch_offset + b + 1) * 0x9E3779B97F4A7C15ULL);
        size_t off = (max_off > 0) ? (size_t)(rng_next(&s) % max_off) : 0;
        if (ctx->train_data[off] == 0x1eu && off + 1u < max_off) off++;
        double bn2 = 0.0;
        float **sbuf = (ctx->worker_scratch && worker_rank >= 0 && worker_rank < 64) ? &ctx->worker_scratch[worker_rank] : NULL;
        size_t *scap = (ctx->worker_scratch_cap && worker_rank >= 0 && worker_rank < 64) ? &ctx->worker_scratch_cap[worker_rank] : NULL;
        loss_sum += wubu_seq_distill_grad(ctx->model,
                                          ctx->train_data + off,
                                          T, ctx->active_loops,
                                          local_grad, &bn2, ctx->mtp_weight,
                                          sbuf, scap);
        if (bn2 > max_bn2) max_bn2 = bn2;
        count++;
    }

    if (worker_rank >= 0 && worker_rank < 64) ctx->max_bn2_per_worker[worker_rank] = max_bn2;
    *local_loss_out    = loss_sum;
    *local_samples_out = count;
}

/* Full macro-step gradient worker: accumulates all micro-batches in one launch so
 * the optimizer update for the previous step can overlap worker computation. */
static void hive_model_worker_accum(int worker_rank,
                                    int active_workers,
                                    void *shared_ctx,
                                    double *local_grad,
                                    size_t n_params,
                                    double *local_loss_out,
                                    size_t *local_samples_out)
{
    (void)n_params;
    HiveTrainCtx *ctx = (HiveTrainCtx *)shared_ctx;
    const size_t T = wubu_effective_byte_window(&ctx->model->cfg);
    const size_t max_off = ctx->train_len - T - 1u;
    const int micro = (ctx->accum_steps > 1) ? ctx->accum_steps : 1;

    double loss_sum = 0.0;
    double max_bn2 = 0.0;
    size_t count = 0;

    for (int ga = 0; ga < micro; ga++) {
        for (int b = worker_rank; b < ctx->batch_size; b += active_workers) {
            uint64_t s = ctx->step_seed ^ ((uint64_t)(ga * ctx->batch_size + b + 1) * 0x9E3779B97F4A7C15ULL);
            size_t off = (max_off > 0) ? (size_t)(rng_next(&s) % max_off) : 0;
            if (ctx->train_data[off] == 0x1eu && off + 1u < max_off) off++;
            double bn2 = 0.0;
            float **sbuf = (ctx->worker_scratch && worker_rank >= 0 && worker_rank < 64) ? &ctx->worker_scratch[worker_rank] : NULL;
            size_t *scap = (ctx->worker_scratch_cap && worker_rank >= 0 && worker_rank < 64) ? &ctx->worker_scratch_cap[worker_rank] : NULL;
            loss_sum += wubu_seq_distill_grad(ctx->model,
                                              ctx->train_data + off,
                                              T, ctx->active_loops,
                                              local_grad, &bn2, ctx->mtp_weight,
                                              sbuf, scap);
            if (bn2 > max_bn2) max_bn2 = bn2;
            count++;
        }
    }

    if (worker_rank >= 0 && worker_rank < 64) ctx->max_bn2_per_worker[worker_rank] = max_bn2;
    *local_loss_out    = loss_sum;
    *local_samples_out = count;
}

static const char *const k_muon_matrix_names[6] = {
    "w_in", "w_decay", "w_out", "w_gate", "w_up", "w_down"
};

static double compute_step_lr(int step, const WuBuTrainConfig *tcfg, const WuBuConfig *cfg)
{
    (void)cfg;
    const int horizon = (tcfg->lr_horizon > 0) ? tcfg->lr_horizon : tcfg->steps;
    if (tcfg->lr_schedule == WUBU_LR_ONE_MINUS_SQRT) {
        return wubu_lr_one_minus_sqrt(step, horizon, tcfg->warmup_frac, tcfg->decay_frac,
                                      tcfg->lr_max, tcfg->min_lr_ratio, tcfg->anneal_only);
    }
    if (tcfg->lr_schedule == WUBU_LR_WSD || tcfg->anneal_only) {
        return wubu_lr_wsd(step, horizon, tcfg->warmup_frac, tcfg->decay_frac,
                           tcfg->lr_max, tcfg->min_lr_ratio, tcfg->anneal_only);
    }
    return wubu_lr_warmup_cosine(step, tcfg->warmup_steps, horizon, tcfg->lr_max, tcfg->lr_min);
}

static size_t muon_matrix_offset(const WuBuModel *m, size_t layer, int which)
{
    const size_t base = m->off_layers + layer * m->layer_stride;
    switch (which) {
        case 0: return base + m->lo_w_in;
        case 1: return base + m->lo_w_decay;
        case 2: return base + m->lo_w_out;
        case 3: return base + m->lo_w_gate;
        case 4: return base + m->lo_w_up;
        default: return base + m->lo_w_down;
    }
}

static void muon_matrix_dims(const WuBuModel *m, int which, size_t *rows, size_t *cols)
{
    const size_t D = m->cfg.d_model;
    const size_t F = m->cfg.d_ff;
    switch (which) {
        case 0: case 1: case 2: *rows = D; *cols = D; break;
        case 3: case 4:         *rows = F; *cols = D; break;
        default:                *rows = D; *cols = F; break;
    }
}

/* Production AdamW update over the model's parameter-segment layout. Shared by
 * apply_optimizer_update (CPU training loop) and gpu_model_optimizer_step (GPU
 * dispatch path) so both apply the same bias correction and decoupled weight
 * decay to the same parameter segments. */
int wubu_model_adamw_update_conformal(WuBuModel *m, const double *grad,
                                      double lr, double clip_scale,
                                      const WuBuAdamWConfig *cfg,
                                      bool muon_active, bool use_riem_muon,
                                      double mup_width_scale,
                                      double curv_lr_scale, bool riem_adam,
                                      double conformal_lr_exp,
                                      double max_tangent_norm)
{
    if (!m || !grad || !cfg) return -1;
    const double beta1 = cfg->beta1;
    const double beta2 = cfg->beta2;
    const double eps = cfg->eps;
    const double weight_decay = cfg->weight_decay;
    const size_t L_phys = wubu_phys_layers(&m->cfg);

    const double inv_bc1 = 1.0 / (1.0 - pow(beta1, (double)m->step));
    const double inv_bc2 = 1.0 / (1.0 - pow(beta2, (double)m->step));
    const double step_lr = lr * inv_bc1;
    const double wd_mul  = (weight_decay > 0.0) ? (1.0 - lr * weight_decay) : 1.0;
    const bool do_wd     = (weight_decay > 0.0);

    /* Vectorized AdamW update over contiguous parameter segments (W2500-1530, W2500-1562) */
    const bool riem_rows = (m->cfg.riem_embed_adam != 0u && m->cfg.euclidean_mode == 0u);
    const double riem_c = (m->cfg.c_min_base > 0.0f) ? (double)m->cfg.c_min_base : 0.05;
    WuBuConformalOpt conformal_opt;
    conformal_opt.curv_c = riem_c;
    conformal_opt.lr_exp = (m->cfg.euclidean_mode == 0u) ? conformal_lr_exp : 0.0;
    conformal_opt.max_tangent_norm =
        (m->cfg.euclidean_mode == 0u) ? max_tangent_norm : 0.0;
    conformal_opt.lr_floor =
        (m->cfg.euclidean_mode == 0u) ? cfg->conformal_lr_floor : 0.0;
#define wubu_adamw_range_simd(p_, m_, v_, g_, n_, cs_, b1_, b2_, ib2_, slr_, e_, wm_, dw_) \
    wubu_adamw_range_dispatch((p_), (m_), (v_), (g_), (n_), (cs_), (b1_), (b2_), \
                              (ib2_), (slr_), (e_), (wm_), (dw_), &conformal_opt)
    WuBuRiemAdamWRowsCfg riem_cfg;
    memset(&riem_cfg, 0, sizeof(riem_cfg));
    riem_cfg.beta1 = beta1;
    riem_cfg.beta2 = beta2;
    riem_cfg.eps = eps;
    riem_cfg.weight_decay = 0.0;
    riem_cfg.max_tangent_norm = 0.0;
    riem_cfg.ball_margin = 1e-6;
    int riem_rc = 0;
    /* 1. Embedding table (no weight decay; also serves as tied lm_w when tie_embeddings!=0) */
    if (riem_rows) {
        int rrc = wubu_riem_adamw_rows_step(riem_c,
                                            m->params + m->off_emb,
                                            m->opt_m + m->off_emb,
                                            m->opt_v + m->off_emb,
                                            grad + m->off_emb,
                                            (size_t)m->cfg.vocab_size,
                                            (size_t)m->cfg.d_model,
                                            lr, inv_bc1, inv_bc2, clip_scale,
                                            &riem_cfg);
        if (rrc == 0 && m->off_bigram_emb != SIZE_MAX) {
            rrc = wubu_riem_adamw_rows_step(riem_c,
                                            m->params + m->off_bigram_emb,
                                            m->opt_m + m->off_bigram_emb,
                                            m->opt_v + m->off_bigram_emb,
                                            grad + m->off_bigram_emb,
                                            1024u,
                                            (size_t)m->cfg.d_model,
                                            lr, inv_bc1, inv_bc2, clip_scale,
                                            &riem_cfg);
        }
        if (rrc != 0 && riem_rc == 0) riem_rc = rrc;
    } else {
        wubu_adamw_range_simd(m->params + m->off_emb, m->opt_m + m->off_emb, m->opt_v + m->off_emb,
                              grad + m->off_emb, m->off_layers - m->off_emb,
                              clip_scale, beta1, beta2, inv_bc2, step_lr, eps, 1.0, false);
    }

    /* 2. Per-layer segments */
    for (size_t l = 0; l < L_phys; l++) {
        size_t base = m->off_layers + l * m->layer_stride;
        /* ln1 + conv_w + conv_b (no wd) */
        wubu_adamw_range_simd(m->params + base, m->opt_m + base, m->opt_v + base,
                              grad + base, m->lo_w_in,
                              clip_scale, beta1, beta2, inv_bc2, step_lr, eps, 1.0, false);
        /* w_in, w_decay (wd, skip if muon) */
        if (!muon_active) {
            size_t len = m->lo_b_decay - m->lo_w_in;
            wubu_adamw_range_simd(m->params + base + m->lo_w_in, m->opt_m + base + m->lo_w_in,
                                  m->opt_v + base + m->lo_w_in, grad + base + m->lo_w_in, len,
                                  clip_scale, beta1, beta2, inv_bc2, step_lr * mup_width_scale, eps, wd_mul, do_wd);
        }
        /* b_decay (no wd) */
        wubu_adamw_range_simd(m->params + base + m->lo_b_decay, m->opt_m + base + m->lo_b_decay,
                              m->opt_v + base + m->lo_b_decay, grad + base + m->lo_b_decay,
                              m->lo_w_out - m->lo_b_decay,
                              clip_scale, beta1, beta2, inv_bc2, step_lr, eps, 1.0, false);
        /* w_out (wd, skip if muon) */
        if (!muon_active) {
            wubu_adamw_range_simd(m->params + base + m->lo_w_out, m->opt_m + base + m->lo_w_out,
                                  m->opt_v + base + m->lo_w_out, grad + base + m->lo_w_out,
                                  m->lo_alpha_c - m->lo_w_out,
                                  clip_scale, beta1, beta2, inv_bc2, step_lr * mup_width_scale, eps, wd_mul, do_wd);
        }
        /* alpha_c (decoupled curvature LR scale, or Riemannian Adam when riem_adam enabled: W2500-0538..0541) */
        if (riem_adam && m->cfg.euclidean_mode == 0u) {
            double c_cur = wubu_layer_curvature(m, (uint32_t)l);
            double x_pt[1] = { (double)m->params[base + m->lo_alpha_c] * 0.1 };
            wubu_ball_project(c_cur, x_pt, 1u, 1e-2);
            double g_pt[1] = { grad[base + m->lo_alpha_c] * clip_scale };
            double m_buf[1] = { (double)m->opt_m[base + m->lo_alpha_c] };
            WuBuRAdamState rst;
            memset(&rst, 0, sizeof(rst));
            rst.dim = 1u; rst.beta1 = beta1; rst.beta2 = beta2; rst.eps = eps;
            rst.t = (int)m->step; rst.m = m_buf; rst.v = (double)m->opt_v[base + m->lo_alpha_c];
            wubu_radam_step(&rst, c_cur, x_pt, g_pt, lr * curv_lr_scale);
            m->params[base + m->lo_alpha_c] = (float)(x_pt[0] * 10.0);
            m->opt_m[base + m->lo_alpha_c]  = (float)m_buf[0];
            m->opt_v[base + m->lo_alpha_c]  = (float)rst.v;
        } else {
            wubu_adamw_range_simd(m->params + base + m->lo_alpha_c, m->opt_m + base + m->lo_alpha_c,
                                  m->opt_v + base + m->lo_alpha_c, grad + base + m->lo_alpha_c, 1u,
                                  clip_scale, beta1, beta2, inv_bc2, step_lr * curv_lr_scale, eps, 1.0, false);
        }
        /* ln2 (no wd) */
        wubu_adamw_range_simd(m->params + base + m->lo_ln2, m->opt_m + base + m->lo_ln2,
                              m->opt_v + base + m->lo_ln2, grad + base + m->lo_ln2,
                              m->lo_w_gate - m->lo_ln2,
                              clip_scale, beta1, beta2, inv_bc2, step_lr, eps, 1.0, false);
        /* w_gate, w_up, w_down (wd, skip if muon) */
        size_t ffn_end = m->lo_w_down + (size_t)m->cfg.d_model * (size_t)m->cfg.d_ff;
        if (!muon_active) {
            wubu_adamw_range_simd(m->params + base + m->lo_w_gate, m->opt_m + base + m->lo_w_gate,
                                  m->opt_v + base + m->lo_w_gate, grad + base + m->lo_w_gate,
                                  ffn_end - m->lo_w_gate,
                                  clip_scale, beta1, beta2, inv_bc2, step_lr * mup_width_scale, eps, wd_mul, do_wd);
        }
        /* Optional attention, DeltaNet-2, and Wave 2A parameters in exact layout order */
        if (ffn_end < m->layer_stride) {
            size_t pos = ffn_end;
            if (m->cfg.attn_window > 0u && pos == m->lo_ln_attn) {
                /* ln_attn (no wd) */
                wubu_adamw_range_simd(m->params + base + pos, m->opt_m + base + pos,
                                      m->opt_v + base + pos, grad + base + pos, m->cfg.d_model,
                                      clip_scale, beta1, beta2, inv_bc2, step_lr, eps, 1.0, false);
                pos += m->cfg.d_model;
                /* w_q, w_k, w_v, w_o (wd; skipped for riemann-muon which orthogonalizes them) */
                size_t attn_w_len = m->lo_alpha_c_attn - pos;
                if (!use_riem_muon) {
                    wubu_adamw_range_simd(m->params + base + pos, m->opt_m + base + pos,
                                          m->opt_v + base + pos, grad + base + pos, attn_w_len,
                                          clip_scale, beta1, beta2, inv_bc2, step_lr * mup_width_scale, eps, wd_mul, do_wd);
                }
                pos = m->lo_alpha_c_attn;
                /* alpha_c_attn (decoupled curvature LR, no wd) */
                wubu_adamw_range_simd(m->params + base + pos, m->opt_m + base + pos,
                                      m->opt_v + base + pos, grad + base + pos, 1u,
                                      clip_scale, beta1, beta2, inv_bc2, step_lr * curv_lr_scale, eps, 1.0, false);
                pos += 1u;
                /* log_beta_attn (no wd) */
                wubu_adamw_range_simd(m->params + base + pos, m->opt_m + base + pos,
                                      m->opt_v + base + pos, grad + base + pos, m->cfg.n_heads,
                                      clip_scale, beta1, beta2, inv_bc2, step_lr, eps, 1.0, false);
                pos += m->cfg.n_heads;
            }
            if (m->cfg.delta_mem != 0u && pos == m->lo_delta_wk) {
                const size_t d_r = effective_delta_rank(&m->cfg);
                const size_t delta_end = m->lo_delta_wo + (size_t)m->cfg.d_model * (size_t)m->cfg.n_heads * d_r;
                wubu_adamw_range_simd(m->params + base + pos, m->opt_m + base + pos,
                                      m->opt_v + base + pos, grad + base + pos, delta_end - pos,
                                      clip_scale, beta1, beta2, inv_bc2, step_lr, eps, wd_mul, do_wd);
                pos = delta_end;
            }
            if (m->cfg.per_head_curv != 0u && pos == m->lo_alpha_c_heads) {
                /* per-head curvature (decoupled curvature LR, no wd) */
                wubu_adamw_range_simd(m->params + base + pos, m->opt_m + base + pos,
                                      m->opt_v + base + pos, grad + base + pos, m->cfg.n_heads,
                                      clip_scale, beta1, beta2, inv_bc2, step_lr * curv_lr_scale, eps, 1.0, false);
                pos += m->cfg.n_heads;
            }
            if (m->cfg.adaptive_tangent_beta != 0u && pos == m->lo_tangent_beta_raw) {
                wubu_adamw_range_simd(m->params + base + pos, m->opt_m + base + pos,
                                      m->opt_v + base + pos, grad + base + pos, 1u,
                                      clip_scale, beta1, beta2, inv_bc2, step_lr, eps, 1.0, false);
                pos += 1u;
            }
            if (m->cfg.attn_window > 0u && m->cfg.attn_qk_norm != 0u && pos == m->lo_qk_scale_attn) {
                wubu_adamw_range_simd(m->params + base + pos, m->opt_m + base + pos,
                                      m->opt_v + base + pos, grad + base + pos, m->cfg.n_heads,
                                      clip_scale, beta1, beta2, inv_bc2, step_lr, eps, 1.0, false);
                pos += m->cfg.n_heads;
            }
            if (m->cfg.head_gate != 0u && pos == m->lo_w_hgate) {
                const size_t hg_w_len = (size_t)m->cfg.n_heads * (size_t)m->cfg.d_model;
                wubu_adamw_range_simd(m->params + base + pos, m->opt_m + base + pos,
                                      m->opt_v + base + pos, grad + base + pos, hg_w_len,
                                      clip_scale, beta1, beta2, inv_bc2, step_lr, eps, wd_mul, do_wd);
                pos += hg_w_len;
                wubu_adamw_range_simd(m->params + base + pos, m->opt_m + base + pos,
                                      m->opt_v + base + pos, grad + base + pos, m->cfg.n_heads,
                                      clip_scale, beta1, beta2, inv_bc2, step_lr, eps, 1.0, false);
                pos += m->cfg.n_heads;
            }
            if (m->cfg.value_res != 0u && pos == m->lo_vres_alpha) {
                wubu_adamw_range_simd(m->params + base + pos, m->opt_m + base + pos,
                                      m->opt_v + base + pos, grad + base + pos, 1u,
                                      clip_scale, beta1, beta2, inv_bc2, step_lr, eps, 1.0, false);
                pos += 1u;
            }
            if (m->cfg.res_scale != 0u && pos == m->lo_res_ssm) {
                const size_t rs_len = 2u * (size_t)m->cfg.d_model;
                wubu_adamw_range_simd(m->params + base + pos, m->opt_m + base + pos,
                                      m->opt_v + base + pos, grad + base + pos, rs_len,
                                      clip_scale, beta1, beta2, inv_bc2, step_lr, eps, 1.0, false);
                pos += rs_len;
            }
            if (m->lo_moe_proto != SIZE_MAX && pos == m->lo_moe_proto) {
                const size_t n_e = (size_t)m->cfg.curv_moe_experts;
                const size_t proto_len = n_e * (size_t)m->cfg.d_model;
                wubu_adamw_range_simd(m->params + base + pos, m->opt_m + base + pos,
                                      m->opt_v + base + pos, grad + base + pos, proto_len,
                                      clip_scale, beta1, beta2, inv_bc2,
                                      step_lr * mup_width_scale, eps, wd_mul, do_wd);
                pos += proto_len;
                wubu_adamw_range_simd(m->params + base + pos, m->opt_m + base + pos,
                                      m->opt_v + base + pos, grad + base + pos, n_e,
                                      clip_scale, beta1, beta2, inv_bc2, step_lr * curv_lr_scale,
                                      eps, 1.0, false);
                pos += n_e;
            }
            if (pos < m->layer_stride) {
                wubu_adamw_range_simd(m->params + base + pos, m->opt_m + base + pos,
                                      m->opt_v + base + pos, grad + base + pos, m->layer_stride - pos,
                                      clip_scale, beta1, beta2, inv_bc2, step_lr, eps, 1.0, false);
            }
        }
    }

    /* 3. Tail: ln_f (no wd), optional untied lm_w (wd), lm_b + MTP + Patch (no wd) */
    wubu_adamw_range_simd(m->params + m->off_ln_f, m->opt_m + m->off_ln_f, m->opt_v + m->off_ln_f,
                          grad + m->off_ln_f, m->cfg.d_model,
                          clip_scale, beta1, beta2, inv_bc2, step_lr, eps, 1.0, false);
    if (m->cfg.tie_embeddings == 0u && m->cfg.geodesic_decode == 0u) {
        if (m->cfg.lm_rank > 0u && m->off_lm_up != SIZE_MAX) {
            const size_t rlm = (size_t)m->cfg.lm_rank;
            const size_t Vv = (size_t)m->cfg.vocab_size;
            wubu_adamw_range_simd(m->params + m->off_lm_up, m->opt_m + m->off_lm_up, m->opt_v + m->off_lm_up,
                                  grad + m->off_lm_up, rlm * m->cfg.d_model,
                                  clip_scale, beta1, beta2, inv_bc2, step_lr, eps, wd_mul, do_wd);
            wubu_adamw_range_simd(m->params + m->off_lm_dn, m->opt_m + m->off_lm_dn, m->opt_v + m->off_lm_dn,
                                  grad + m->off_lm_dn, Vv * rlm,
                                  clip_scale, beta1, beta2, inv_bc2, step_lr, eps, wd_mul, do_wd);
        } else if (riem_rows) {
            riem_cfg.weight_decay = weight_decay;
            int rrc = wubu_riem_adamw_rows_step(riem_c,
                                                m->params + m->off_lm_w,
                                                m->opt_m + m->off_lm_w,
                                                m->opt_v + m->off_lm_w,
                                                grad + m->off_lm_w,
                                                (size_t)m->cfg.vocab_size,
                                                (size_t)m->cfg.d_model,
                                                lr, inv_bc1, inv_bc2, clip_scale,
                                                &riem_cfg);
            if (rrc != 0 && riem_rc == 0) riem_rc = rrc;
        } else {
            wubu_adamw_range_simd(m->params + m->off_lm_w, m->opt_m + m->off_lm_w, m->opt_v + m->off_lm_w,
                                  grad + m->off_lm_w, m->off_lm_b - m->off_lm_w,
                                  clip_scale, beta1, beta2, inv_bc2, step_lr, eps, wd_mul, do_wd);
        }
    }
    wubu_adamw_range_simd(m->params + m->off_lm_b, m->opt_m + m->off_lm_b, m->opt_v + m->off_lm_b,
                          grad + m->off_lm_b, m->n_params - m->off_lm_b,
                          clip_scale, beta1, beta2, inv_bc2, step_lr, eps, 1.0, false);
    if (!m->cfg.euclidean_mode) {
        for (size_t l = 0; l < L_phys; l++) {
            size_t base = m->off_layers + l * m->layer_stride;
            size_t c_idx = base + m->lo_alpha_c;
            if (m->params[c_idx] < -4.0f) m->params[c_idx] = -4.0f;
            if (m->params[c_idx] >  4.0f) m->params[c_idx] =  4.0f;
            if (m->cfg.per_head_curv != 0u) {
                for (uint32_t h = 0; h < m->cfg.n_heads; h++) {
                    size_t hi = base + m->lo_alpha_c_heads + (size_t)h;
                    if (m->params[hi] < -4.0f) m->params[hi] = -4.0f;
                    if (m->params[hi] >  4.0f) m->params[hi] =  4.0f;
                }
            }
        }
    }
#undef wubu_adamw_range_simd
    return riem_rc;
}

/* Legacy entry point: no conformal LR damping and no boundary-invariant clip,
 * reproducing the previous optimizer update exactly. */
void wubu_model_adamw_update(WuBuModel *m, const double *grad, double lr,
                             double clip_scale, const WuBuAdamWConfig *cfg,
                             bool muon_active, bool use_riem_muon,
                             double mup_width_scale, double curv_lr_scale,
                             bool riem_adam)
{
    (void)wubu_model_adamw_update_conformal(m, grad, lr, clip_scale, cfg,
                                            muon_active, use_riem_muon,
                                            mup_width_scale, curv_lr_scale,
                                            riem_adam, 0.0, 0.0);
}

/* ==========================================================================
 * Shared Muon / Riemannian-Muon optimizers (CPU training loop + GPU step)
 * ========================================================================== */

static double muon_width_scale(const WuBuModel *m, const WuBuMuonConfig *cfg)
{
    const uint32_t mup_w0 = cfg->mup_base_width;
    return (mup_w0 > 0u && m->cfg.d_model > 0u)
           ? ((double)mup_w0 / (double)m->cfg.d_model) : 1.0;
}

/* Production Muon update over the six hidden 2D matrices per layer: Nesterov
 * momentum followed by Newton-Schulz orthogonalization plus decoupled weight
 * decay. Shared by apply_optimizer_update and the GPU model step. */
void wubu_model_muon_update(WuBuModel *m, const double *grad, double lr,
                            double clip_scale, double weight_decay,
                            const WuBuMuonConfig *cfg)
{
    if (!m || !grad || !cfg) return;
    const size_t L_phys = wubu_phys_layers(&m->cfg);
    const double mup_width_scale = muon_width_scale(m, cfg);
    double muon_lr = cfg->muon_lr;
    double muon_beta = cfg->muon_beta;
    /* Muon momentum warmup ramp 0.85 -> muon_beta (W2500-0508) */
    if (cfg->muon_mom_warmup > 0 && m->step <= (uint64_t)cfg->muon_mom_warmup) {
        double frac = (double)m->step / (double)cfg->muon_mom_warmup;
        double b_start = (muon_beta > 0.85) ? 0.85 : (muon_beta * 0.9);
        muon_beta = b_start + frac * (muon_beta - b_start);
    }
    int ns_steps = cfg->ns_steps;
    double ns_a = cfg->ns_a;
    double ns_b = cfg->ns_b;
    double ns_c = cfg->ns_c;
    const bool rms_match     = cfg->muon_rms_match;
    const bool polar_express = cfg->muon_polar_express;
    const bool cautious_opt  = cfg->cautious_opt;
    const bool normuon       = cfg->normuon;
    const bool aspect_scale  = cfg->muon_aspect_scale;
    const double soft_alpha  = (cfg->muon_soft_alpha > 0.0 && cfg->muon_soft_alpha < 1.0)
                               ? cfg->muon_soft_alpha : 0.0;

    if (!m->opt_muon) m->opt_muon = (float *)calloc(m->n_params, sizeof(float));
    if (m->opt_muon) {
        const double step_muon_lr = muon_lr * mup_width_scale
                                  * ((cfg->lr_max > 0.0) ? (lr / cfg->lr_max) : 1.0);
        const size_t D = m->cfg.d_model;
        const size_t F = m->cfg.d_ff;
        const size_t max_elems = (D * D > F * D) ? (D * D) : (F * D);
        float *Gscr = (float *)malloc(max_elems * sizeof(float));
        float *Gmom = (soft_alpha > 0.0) ? (float *)malloc(max_elems * sizeof(float)) : NULL;
        if (Gscr) {
            for (size_t l = 0; l < L_phys; l++) {
                for (int k = 0; k < 6; k++) {
                    size_t off = muon_matrix_offset(m, l, k);
                    size_t rows = 0, cols = 0;
                    muon_matrix_dims(m, k, &rows, &cols);
                    size_t n = rows * cols;
                    double mom_n2 = 0.0;
                    for (size_t i = 0; i < n; i++) {
                        double g   = grad[off + i] * clip_scale;
                        double buf = muon_beta * (double)m->opt_muon[off + i] + g;
                        m->opt_muon[off + i] = (float)buf;
                        float nest = (float)(g + muon_beta * buf);
                        Gscr[i] = nest;
                        if (Gmom) {
                            Gmom[i] = nest;
                            mom_n2 += (double)nest * (double)nest;
                        }
                    }
                    const bool gram_ns = (cfg->muon_gram_ns && rows != cols);
                    int ns_rc = polar_express
                        ? wubu_newton_schulz_polar_express(Gscr, rows, cols, ns_steps, 1e-7)
                        : (gram_ns
                            ? wubu_newton_schulz_gram(Gscr, rows, cols, ns_steps, ns_a, ns_b, ns_c, 1e-7)
                            : wubu_newton_schulz5(Gscr, rows, cols, ns_steps, ns_a, ns_b, ns_c, 1e-7));
                    if (ns_rc == 0) {
                        /* Soft-Muon blend of NS output with normalized Nesterov momentum (W2500-0512) */
                        if (Gmom && soft_alpha > 0.0 && mom_n2 > 1e-24) {
                            double ns_n2 = 0.0;
                            for (size_t i = 0; i < n; i++) ns_n2 += (double)Gscr[i] * (double)Gscr[i];
                            double ratio = sqrt((ns_n2 + 1e-12) / (mom_n2 + 1e-12));
                            float w_ns  = (float)(1.0 - soft_alpha);
                            float w_mom = (float)(soft_alpha * ratio);
                            for (size_t i = 0; i < n; i++) {
                                Gscr[i] = w_ns * Gscr[i] + w_mom * Gmom[i];
                            }
                        }
                        /* NorMuon per-row EMA variance normalization (W2500-0514) using opt_v[off..off+rows) */
                        if (normuon && m->opt_v) {
                            wubu_normuon_row_normalize(Gscr, m->opt_v + off, rows, cols, 0.95, 1e-8);
                        }
                        /* Cautious sign-agreement mask (W2500-0515) */
                        if (cautious_opt) {
                            wubu_cautious_mask_apply(Gscr, grad + off, n);
                        }
                        /* Match Muon update RMS to AdamW (W2500-0511) or rectangular aspect scale (W2500-0509) */
                        double shape_scale;
                        if (rms_match && !aspect_scale) {
                            shape_scale = 0.2 * sqrt((double)(rows > cols ? rows : cols));
                        } else {
                            shape_scale = sqrt(fmax(1.0, (double)rows / (double)cols));
                        }
                        double scale = step_muon_lr * shape_scale;
                        for (size_t i = 0; i < n; i++) {
                            double p = (double)m->params[off + i];
                            if (weight_decay > 0.0) p *= (1.0 - lr * weight_decay);
                            p -= scale * (double)Gscr[i];
                            m->params[off + i] = (float)p;
                        }
                    }
                }
            }
            free(Gmom);
            free(Gscr);
        }
    }
}

/* Production Riemannian-Muon (iMuon-style spectral-norm LMO) step over the
 * per-layer matrix parameters. Shared by apply_optimizer_update and the GPU
 * model step. */
void wubu_model_riem_muon_update(WuBuModel *m, const double *grad, double lr,
                                 double clip_scale, const WuBuMuonConfig *cfg)
{
    if (!m || !grad || !cfg) return;
    const size_t L_phys = wubu_phys_layers(&m->cfg);
    const double mup_width_scale = muon_width_scale(m, cfg);
    double muon_lr = cfg->muon_lr;
    double muon_beta = cfg->muon_beta;
    int ns_steps = cfg->ns_steps;
    double ns_a = cfg->ns_a;
    double ns_b = cfg->ns_b;
    double ns_c = cfg->ns_c;
    double c_weight = (m->cfg.muon_curv > 0.0f) ? (double)m->cfg.muon_curv
                                                : (1.0 / (8.0 * (double)m->cfg.d_model));
    const double lr_ratio = (cfg->lr_max > 0.0) ? (lr / cfg->lr_max) : 1.0;
    const double step_muon_lr = muon_lr * mup_width_scale * lr_ratio;
    const size_t D = m->cfg.d_model;
    const size_t F = m->cfg.d_ff;
    const bool attn_muon = (m->cfg.attn_window > 0u && m->lo_w_q != SIZE_MAX);
    const int n_mats = attn_muon ? 10 : 6;
    size_t max_elems = (D * D > F * D) ? (D * D) : (F * D);
    double *rbuf = (double *)malloc(3u * max_elems * sizeof(double));
    if (!m->opt_muon) m->opt_muon = (float *)calloc(m->n_params, sizeof(float));
    if (rbuf && m->opt_muon) {
        double *Xbuf = rbuf;
        double *Gbuf = rbuf + max_elems;
        double *Mbuf = rbuf + 2u * max_elems;
        for (size_t l = 0; l < L_phys; l++) {
            for (int k = 0; k < n_mats; k++) {
                size_t off = 0, rows = 0, cols = 0;
                if (k < 6) {
                    off = muon_matrix_offset(m, l, k);
                    muon_matrix_dims(m, k, &rows, &cols);
                } else {
                    const size_t base = m->off_layers + l * m->layer_stride;
                    off = base + ((k == 6) ? m->lo_w_q : (k == 7) ? m->lo_w_k
                                     : (k == 8) ? m->lo_w_v : m->lo_w_o);
                    rows = D; cols = D;
                }
                const size_t n = rows * cols;
                for (size_t i = 0; i < n; i++) {
                    Xbuf[i] = (double)m->params[off + i];
                    Gbuf[i] = grad[off + i] * clip_scale;
                    Mbuf[i] = (double)m->opt_muon[off + i];
                }
                WuBuRiemMuon st;
                memset(&st, 0, sizeof(st));
                st.rows = rows;
                st.cols = cols;
                st.n = n;
                st.beta1 = muon_beta;
                st.eps = 1e-8;
                st.max_tangent_norm = 1.0;
                st.ball_margin = 1e-6;
                st.spectral_scale = 1.0;
                st.ns.steps = ns_steps;
                st.ns.a = ns_a;
                st.ns.b = ns_b;
                st.ns.c = ns_c;
                st.ns.eps = 1e-7;
                st.mom = Mbuf;
                st.t = m->step;
                if (wubu_riem_muon_step(&st, c_weight, Xbuf, Gbuf, step_muon_lr) == 0) {
                    for (size_t i = 0; i < n; i++) {
                        m->params[off + i] = (float)Xbuf[i];
                        m->opt_muon[off + i] = (float)Mbuf[i];
                    }
                }
            }
        }
    }
    free(rbuf);
}

static double apply_optimizer_update(WuBuModel *m, double *grad, WuBuHoloGrad *holo_c,
                                     WuBuZClipState *zclip_st,
                                     double lr, double weight_decay, double grad_clip,
                                     double hclip_riem, uint64_t tokens_in_step,
                                     double step_loss, const WuBuTrainConfig *tcfg,
                                     int *opt_rc)
{
    WuBuAdamWConfig adamw_cfg = wubu_adamw_config_default();
    adamw_cfg.weight_decay = weight_decay;
    adamw_cfg.conformal_lr_floor =
        (tcfg && tcfg->conformal_lr_floor > 0.0) ? tcfg->conformal_lr_floor : 0.0;
    const size_t L_phys = wubu_phys_layers(&m->cfg);

    /* Vectorized global gradient norm + non-finite spike step-skip guard (W2500-1531, W2500-0632) */
    double gnorm2 = wubu_grad_norm2_f64_simd(grad, m->n_params);
    double gnorm  = sqrt(gnorm2);
    if (!isfinite(step_loss) || !isfinite(gnorm)) {
            /* W2500-0276: Separate positive embedding weight decay */
    if (m->cfg.emb_weight_decay > 0.0f && lr > 0.0) {
        size_t emb_n = (size_t)m->cfg.vocab_size * (size_t)m->cfg.d_model;
        double decay = 1.0 - lr * (double)m->cfg.emb_weight_decay;
        if (decay < 0.0) decay = 0.0;
        float *emb_p = m->params + m->off_emb;
        for (size_t i = 0; i < emb_n; i++) {
            emb_p[i] = (float)((double)emb_p[i] * decay);
        }
    }
    return gnorm;
    }

    if (!m->cfg.euclidean_mode) {
        /* Golden-ratio nested-shell spread/floor objective (exact scalar curvature gradient). */
        if (m->cfg.shell_spread_lambda > 0.0f && L_phys > 0u) {
            double c_arr[WUBU_MODEL_MAX_LAYERS], g_arr[WUBU_MODEL_MAX_LAYERS];
            const uint32_t Lc = (uint32_t)((L_phys < WUBU_MODEL_MAX_LAYERS)
                                           ? L_phys : WUBU_MODEL_MAX_LAYERS);
            for (uint32_t l = 0u; l < Lc; l++) {
                c_arr[l] = wubu_layer_curvature(m, l);
                g_arr[l] = 0.0;
            }
            (void)wubu_shell_curvature_objective(&m->cfg, c_arr, g_arr, Lc, m->step);
            double suffix = 0.0;
            for (size_t ll = L_phys; ll-- > 0u;) {
                const size_t l = (ll < WUBU_MODEL_MAX_LAYERS)
                               ? ll : WUBU_MODEL_MAX_LAYERS - 1u;
                const double alpha_eff = wubu_alpha_eff_layer(m, l);
                double g_alpha = g_arr[l] * sigmoid_d(alpha_eff);
                if (m->cfg.curv_delta_res != 0u) {
                    suffix += g_alpha;
                    g_alpha = suffix;
                }
                const size_t c_idx = m->off_layers + l * m->layer_stride + m->lo_alpha_c;
                grad[c_idx] += g_alpha;
            }
        }
        for (size_t l = 0; l < L_phys; l++) {
            size_t c_idx = m->off_layers + l * m->layer_stride + m->lo_alpha_c;
            if (holo_c) wubu_holo_add(&holo_c[l], grad[c_idx]);
            /* W2500-0008: Golden curvature prior penalty toward c_golden_l */
            if (m->cfg.curv_prior_lambda > 0.0f) {
                double c_val = wubu_layer_curvature(m, (uint32_t)l);
                double c_tgt = wubu_curvature_floor_shell((double)m->cfg.c_min_base * 2.0,
                                                          (double)m->cfg.c_min_ratio, (uint32_t)l);
                grad[c_idx] += (double)m->cfg.curv_prior_lambda * (c_val - c_tgt);
            }
            /* W2500-0005: Curvature gradient norm cap in AdamW update */
            if (m->cfg.curv_grad_cap > 0.0f) {
                double cap = (double)m->cfg.curv_grad_cap;
                if (grad[c_idx] > cap) grad[c_idx] = cap;
                else if (grad[c_idx] < -cap) grad[c_idx] = -cap;
            }
            if (hclip_riem > 0.0) {
                double c_val = wubu_layer_curvature(m, (uint32_t)l);
                double origin_pt[1] = { 0.0 };
                wubu_hclip_tangent(c_val, origin_pt, &grad[c_idx], 1, hclip_riem);
            }
        }
        /* Recompute gnorm if hclip / curvature prior / grad cap modified curvature gradients */
        if (hclip_riem > 0.0 || m->cfg.curv_prior_lambda > 0.0f ||
            m->cfg.shell_spread_lambda > 0.0f || m->cfg.curv_grad_cap > 0.0f) {
            gnorm2 = wubu_grad_norm2_f64_simd(grad, m->n_params);
            gnorm  = sqrt(gnorm2);
        }
    }

    /* Fixed grad clip + adaptive EMA ZClip (W2500-0643) */
    double clip_scale = (grad_clip > 0.0 && gnorm > grad_clip) ? (grad_clip / gnorm) : 1.0;
    if (zclip_st && zclip_st->z_thresh > 0.0) {
        double zscale = wubu_zclip_scale(zclip_st, gnorm);
        if (zscale < clip_scale) clip_scale = zscale;
    }

    m->step++;
    m->tokens_seen += tokens_in_step;
    m->last_train_loss = step_loss;

    const WuBuOptType opt = tcfg ? tcfg->opt_type : WUBU_OPT_ADAMW;
    const bool use_muon = (opt == WUBU_OPT_MUON);
    const bool use_riem_muon = (opt == WUBU_OPT_RIEMANN_MUON);
    /* MP-2S composes with the shared AdamW path: the MP-2S transform replaces
     * the six hidden matrix updates while AdamW keeps embeddings/readout. */
    const bool use_mp2s = (opt == WUBU_OPT_MP2S) ||
                          (!use_muon && !use_riem_muon && m->cfg.mp2s != 0u);
    const bool muon_active = use_muon || use_riem_muon || use_mp2s;

    /* muP width-ratio factor (W2500-0529, W2500-0669) */
    const uint32_t mup_w0 = (tcfg && tcfg->mup_base_width > 0u) ? tcfg->mup_base_width : m->cfg.mup_base_width;
    const double mup_width_scale = (mup_w0 > 0u && m->cfg.d_model > 0u)
                                   ? ((double)mup_w0 / (double)m->cfg.d_model)
                                   : 1.0;

    if (muon_active) {
        WuBuMuonConfig muon_cfg = wubu_muon_config_from_train(&m->cfg, tcfg);
        if (use_muon) {
            wubu_model_muon_update(m, grad, lr, clip_scale, weight_decay, &muon_cfg);
        }
        if (use_riem_muon) {
            wubu_model_riem_muon_update(m, grad, lr, clip_scale, &muon_cfg);
        }
        if (use_mp2s) {
            wubu_model_mp2s_update(m, grad, lr, clip_scale, weight_decay, &muon_cfg);
        }
    }

    /* Decoupled curvature LR multiplier (W2500-0546) */
    const double curv_lr_scale = (tcfg && tcfg->curv_lr_scale > 0.0) ? tcfg->curv_lr_scale : 1.0;

    /* Shared production AdamW update over contiguous parameter segments. */
    const double conformal_lr_exp =
        (tcfg && tcfg->conformal_lr) ? tcfg->conformal_lr_exp : 0.0;
    const double boundary_clip_norm =
        (tcfg && tcfg->clip_boundary_invariant) ? tcfg->max_tangent_norm : 0.0;
    int upd_rc = wubu_model_adamw_update_conformal(m, grad, lr, clip_scale, &adamw_cfg,
                                                   muon_active, use_riem_muon,
                                                   mup_width_scale, curv_lr_scale,
                                                   tcfg && tcfg->riem_adam,
                                                   conformal_lr_exp, boundary_clip_norm);
    if (opt_rc) *opt_rc = upd_rc;

    /* Norm-aware MuonIO row-RMS clipping on embeddings and lm_head (W2500-0519).
     * The hard clip is skipped only when the matching EuclidParam map is really
     * active (bounded rows by construction); with emb_unit_norm the map is off
     * so the raw rows are still clipped. */
    if (tcfg && tcfg->muon_io_clip > 0.0) {
        if (!wubu_ep_embed_on(&m->cfg)) {
            g_wubu_io_clip_events += wubu_io_rows_over_rms(
                m->params + m->off_emb, m->cfg.vocab_size, m->cfg.d_model,
                (double)tcfg->muon_io_clip);
            wubu_muon_io_scale(m->params + m->off_emb, m->cfg.vocab_size, m->cfg.d_model, tcfg->muon_io_clip);
        }
        if (m->cfg.tie_embeddings == 0u && m->cfg.geodesic_decode == 0u &&
            !wubu_ep_readout_on(&m->cfg)) {
            g_wubu_io_clip_events += wubu_io_rows_over_rms(
                m->params + m->off_lm_w, m->cfg.vocab_size, m->cfg.d_model,
                (double)tcfg->muon_io_clip);
            wubu_muon_io_scale(m->params + m->off_lm_w, m->cfg.vocab_size, m->cfg.d_model, tcfg->muon_io_clip);
        }
    }

    /* Curvature alpha_c hard floor/ceiling projection in Poincare mode (W2500-0541, W2500-0542) */
    if (!m->cfg.euclidean_mode && tcfg && tcfg->curv_max > 0.0) {
        for (size_t l = 0; l < m->cfg.n_layers; l++) {
            size_t base_l = m->off_layers + l * m->layer_stride;
            double c_min = (double)m->cfg.c_min_base * pow((double)m->cfg.c_min_ratio, (double)l);
            if (tcfg->curv_max > c_min + 1e-6) {
                double max_raw = log(exp(tcfg->curv_max - c_min) - 1.0);
                float max_f = (float)max_raw;
                if (m->params[base_l + m->lo_alpha_c] > max_f) m->params[base_l + m->lo_alpha_c] = max_f;
                if (m->params[base_l + m->lo_alpha_c] < -12.0f) m->params[base_l + m->lo_alpha_c] = -12.0f;
                if (m->cfg.per_head_curv != 0u && m->lo_alpha_c_heads != SIZE_MAX) {
                    for (size_t h = 0; h < m->cfg.n_heads; h++) {
                        float *ah = &m->params[base_l + m->lo_alpha_c_heads + h];
                        if (*ah > max_f) *ah = max_f;
                        if (*ah < -12.0f) *ah = -12.0f;
                    }
                }
            }
        }
    }

    return gnorm;
}


static void update_ema_weights(WuBuModel *m, double ema_decay)
{
    if (!(ema_decay > 0.0 && ema_decay < 1.0)) return;
    if (!m->ema_params) {
        m->ema_params = (float *)malloc(m->n_params * sizeof(float));
        if (m->ema_params) {
            memcpy(m->ema_params, m->params, m->n_params * sizeof(float));
            m->ema_steps = 1u;
        }
        return;
    }
    float d = (float)ema_decay;
    float om = 1.0f - d;
    size_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 vd = _mm256_set1_ps(d);
    __m256 vom = _mm256_set1_ps(om);
    for (; i + 8u <= m->n_params; i += 8u) {
        __m256 ve = _mm256_loadu_ps(m->ema_params + i);
        __m256 vp = _mm256_loadu_ps(m->params + i);
        _mm256_storeu_ps(m->ema_params + i, _mm256_fmadd_ps(vd, ve, _mm256_mul_ps(vom, vp)));
    }
#endif
    for (; i < m->n_params; i++) {
        m->ema_params[i] = d * m->ema_params[i] + om * m->params[i];
    }
    m->ema_steps++;
}

static int eval_bytes_with_ema(WuBuModel *m, const uint8_t *data, size_t data_len,
                               int max_seqs, size_t eval_stride, WuBuEvalStats *out)
{
    if (m->ema_params && m->ema_steps > 0u) {
        float *orig = m->params;
        m->params = m->ema_params;
        int rc = wubu_eval_bytes_ex(m, data, data_len, max_seqs, eval_stride, 0u, out);
        m->params = orig;
        return rc;
    }
    return wubu_eval_bytes_ex(m, data, data_len, max_seqs, eval_stride, 0u, out);
}

static void print_live_probe(const WuBuModel *m)
{
    char sample[160];
    if (wubu_generate(m, "ROMEO: ", 64, 0.72, 0.90, 42ULL + m->step, sample, sizeof(sample), NULL) == 0) {
        for (size_t i = 0; sample[i]; i++) {
            if (sample[i] == '\n' || sample[i] == '\r' || (unsigned char)sample[i] < 32u) sample[i] = ' ';
        }
        printf("    [live probe] \"%s\"\n", sample);
        fflush(stdout);
    }
}

/* Observe per-layer parameter energy and map it into a bounded shell squared
 * radius for the sphere stack. Every observation stays inside the closure
 * (0.05..0.70 < 0.80). */
static void wubu_sphere_observe_model(const WuBuModel *m,
                                      double obs[WUBU_SPHERE_MAX_LAYERS])
{
    size_t L_phys = wubu_phys_layers(&m->cfg);
    if (L_phys == 0u) L_phys = 1u;
    size_t stride = m->layer_stride ? m->layer_stride : 1u;
    for (uint32_t l = 0u; l < WUBU_SPHERE_MAX_LAYERS; ++l) {
        size_t p = ((size_t)l * L_phys) / WUBU_SPHERE_MAX_LAYERS;
        if (p >= L_phys) p = L_phys - 1u;
        const float *lp = m->params + m->off_layers + p * m->layer_stride;
        double ss = 0.0;
        for (size_t i = 0u; i < stride; ++i) {
            ss += (double)lp[i] * (double)lp[i];
        }
        double mean2 = ss / (double)stride;
        double r2 = 0.05 + 0.65 * (mean2 / (mean2 + 1.0));
        if (r2 > 0.70) r2 = 0.70;
        obs[l] = r2;
    }
}

static void wubu_async_storage_free(double *ring1, float *stash,
                                    float *ef_prev, float *ef_before)
{
    free(ef_prev);
    free(ef_before);
    free(ring1);
    free(stash);
}

/* Every wubu_train/wubu_train_stream failure names the stage that rejected the
 * run so callers (CLI, tests, telemetry) can tell a bad argument or a failed
 * resource allocation from a worker/thread error instead of a bare -1. */
static int wubu_train_fail(const char *stage, const char *reason)
{
    fprintf(stderr, "[WuBu TRAIN] FAIL stage=%s: %s\n", stage, reason);
    fflush(stderr);
    return -1;
}

int wubu_train(WuBuModel *m,
                    const uint8_t *train_data, size_t train_len,
                    const uint8_t *val_data,   size_t val_len,
                    const WuBuTrainConfig *tcfg,
                    WuBuTrainStats *out_stats)
{
    if (!m || !train_data || !tcfg ||
        train_len <= wubu_effective_byte_window(&m->cfg) + 1u) {
        return wubu_train_fail("args",
            "null model/input/config or train_len <= effective byte window + 1");
    }

    /* Optional progressive context curriculum: comma-separated ctx_len stages
     * spread evenly over the run. Every stage must fit the training buffer.
     * Parsed before the backend dispatch so the device trainer validates and
     * applies the same schedule instead of silently ignoring it. */
    uint32_t ctx_stages[32];
    size_t n_ctx_stages = 0u;
    if (wubu_ctx_schedule_parse(tcfg->ctx_schedule, train_len, ctx_stages,
                                sizeof(ctx_stages) / sizeof(ctx_stages[0]),
                                &n_ctx_stages) != 0) {
        return wubu_train_fail("ctx_schedule", "ctx_schedule stage does not fit the training buffer");
    }

    if (wubu_gpu_training_requested()) {
        return wubu_gpu_train_buffer(m, train_data, train_len, val_data, val_len,
                                     tcfg, out_stats);
    }
    wubu_model_attn_collapse_reset();

    if (tcfg->z_loss > 0.0) m->cfg.z_loss = (float)tcfg->z_loss;
    if (tcfg->opt_type == WUBU_OPT_MP2S ||
        m->cfg.opt_type == (uint32_t)WUBU_OPT_MP2S ||
        m->cfg.mp2s != 0u) {
        if (wubu_model_mp2s_ensure(m) != 0) {
            return wubu_train_fail("mp2s", "wubu_model_mp2s_ensure failed to allocate/attach MP-2S state");
        }
    }

    if (!m->opt_m) m->opt_m = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_v) m->opt_v = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_m || !m->opt_v) {
        return wubu_train_fail("alloc", "optimizer moment buffers opt_m/opt_v allocation failed");
    }

    int workers = (tcfg->num_workers > 0) ? tcfg->num_workers : 4;
    if (workers > 64) {
        fprintf(stderr, "[WuBu] WARNING: workers=%d exceeds hive bound 64; falling back to 1 worker\n", workers);
        workers = 1;
    }
    m->saved_num_workers = (uint32_t)workers;
    int batch = (tcfg->batch_size > 0) ? tcfg->batch_size : (workers * 2);
    const int grad_accum = (tcfg->accum_steps > 1) ? tcfg->accum_steps : ((tcfg->grad_accum > 1) ? tcfg->grad_accum : 1);

    WuBuComputeHive hive;
    if (wubu_compute_hive_init(&hive, workers, m->n_params) != 0) {
        return wubu_train_fail("hive", "wubu_compute_hive_init failed (worker threads)");
    }

    double *accum_grad = (double *)calloc(m->n_params, sizeof(double));
    if (!accum_grad) {
        wubu_compute_hive_destroy(&hive);
        return wubu_train_fail("alloc", "gradient accumulator allocation failed");
    }

    WuBuDistHive dh;
    bool dh_active = false;
    if (tcfg->hive_world > 1 && tcfg->hive_peers != NULL) {
        if (wubu_dist_hive_init(&dh, tcfg->hive_rank, tcfg->hive_world, tcfg->hive_peers) != 0) {
            free(accum_grad);
            wubu_compute_hive_destroy(&hive);
            return wubu_train_fail("dist_hive", "wubu_dist_hive_init failed for the configured peers");
        }
        dh_active = true;
        wubu_dist_hive_bcast_f32(&dh, m->params, m->n_params);
    }

    WuBuHoloGrad holo_c[WUBU_MODEL_MAX_LAYERS];
    wubu_holo_zero(holo_c, WUBU_MODEL_MAX_LAYERS);
    WuBuZClipState zclip_st;
    wubu_zclip_init(&zclip_st, tcfg->zclip_z, tcfg->zclip_ema);

    const double t0 = now_sec();
    uint64_t rng = (m->sampler_rng != 0ULL) ? m->sampler_rng : (tcfg->seed ? tcfg->seed : 0x20261224ULL);
    const uint64_t sched_offset = m->schedule_steps_done;
    if (m->opt_cold_start && m->opt_m && m->opt_v) {
        memset(m->opt_m, 0, m->n_params * sizeof(float));
        memset(m->opt_v, 0, m->n_params * sizeof(float));
        m->opt_cold_start = false;
    }

    double best_val_loss = 1e9;
    double best_val_bpc  = m->best_val_bpc;
    double final_val_loss = 0.0, final_val_bpc = 0.0, final_val_ppl = 0.0;
    double last_train_loss = 0.0;
    double last_gnorm = 0.0;
    double global_max_bn2 = 0.0;
    uint64_t run_steps = 0;
    uint64_t run_tokens = 0;

    printf("[WuBu %s] Training %zu params (%uL, d=%u, H=%u x %s%u, ff=%u, ctx=%u win=%u) | Hive W=%d, B=%d (%zu tok/step)\n",
           m->cfg.euclidean_mode ? "EUCLID-BASELINE" : "NESTED-POINCARE",
           m->n_params, m->cfg.n_layers, m->cfg.d_model, m->cfg.n_heads,
           m->cfg.euclidean_mode ? "R^" : "B_c^",
           m->cfg.d_model / m->cfg.n_heads, m->cfg.d_ff,
           (unsigned)wubu_effective_byte_window(&m->cfg),
           (unsigned)m->cfg.attn_window,
           workers, batch, (size_t)batch * (size_t)wubu_effective_byte_window(&m->cfg));
    fflush(stdout);

    float *worker_scratch[64];
    size_t worker_scratch_cap[64];
    memset(worker_scratch, 0, sizeof(worker_scratch));
    memset(worker_scratch_cap, 0, sizeof(worker_scratch_cap));

    uint64_t escaped_alarms = 0ULL;
    bool stopped_by_sig = false;
    g_wubu_stop_requested = 0;

    WuBuSphereStack sphere_stack;
    bool sphere_active = false;
    double sphere_loss_sum[WUBU_SPHERE_MAX_LAYERS];
    double sphere_final_loss = 0.0;
    double sphere_max_bn2 = 0.0;
    uint64_t sphere_steps_done = 0;
    memset(sphere_loss_sum, 0, sizeof(sphere_loss_sum));
    if (tcfg->sphere_layers && m->cfg.d_model > 0u) {
        size_t sdims[WUBU_MAX_SHELLS];
        for (size_t i = 0u; i < WUBU_MAX_SHELLS; ++i) sdims[i] = m->cfg.d_model;
        WuBuNestingChain schain;
        memset(&schain, 0, sizeof(schain));
        if (wubu_chain_init_golden(&schain, sdims, WUBU_MAX_SHELLS) == 0) {
            uint32_t sdim = (m->cfg.d_model < WUBU_SPHERE_MAX_DIM)
                                ? m->cfg.d_model : WUBU_SPHERE_MAX_DIM;
            if (sdim == 0u) sdim = 1u;
            uint64_t sseed = tcfg->seed ? tcfg->seed : 0x5EED5EEDULL;
            if (wubu_sphere_stack_init_from_chain(&sphere_stack, &schain, sdim,
                                                  0.80, sseed) == 0) {
                sphere_active = true;
                printf("[WuBu SPHERE] nested shell stack active: layers=%u dim=%u mode=%s\n",
                       (unsigned)sphere_stack.cfg.n_layers, sdim,
                       tcfg->sphere_sync ? "sync" : "async-one-step");
                fflush(stdout);
            }
        }
    }
    float *last_good_params = (tcfg->spike_rollback_mult > 0.0)
        ? (float *)malloc(m->n_params * sizeof(float)) : NULL;
    if (last_good_params) memcpy(last_good_params, m->params, m->n_params * sizeof(float));
    double loss_ema = 0.0;
    uint64_t loss_ema_steps = 0u;
    double spike_lr_mult = 1.0;

    const bool async_step = (tcfg->async_step != 0);
    const int async_delay = (tcfg->async_delay >= 1 && tcfg->async_delay <= 2)
                                ? tcfg->async_delay : 1;
    const int async_max_staleness = wubu_async_max_staleness_resolve(tcfg);
    const double async_stale_decay =
        (tcfg->async_stale_decay > 0.0 && tcfg->async_stale_decay < 1.0)
            ? tcfg->async_stale_decay : 1.0;
    double pending_loss = 0.0;
    uint32_t pending_active_loops = 1u;
    float *async_stash = NULL;
    double *async_ring[2] = { accum_grad, NULL };
    uint64_t async_ring_ver[2] = { 0u, 0u };
    double async_ring_loss[2] = { 0.0, 0.0 };
    uint32_t async_ring_loops[2] = { 1u, 1u };
    int async_ring_count = 0;
    float *async_ef_prev = NULL;
    float *async_ef_before = NULL;
    bool async_ef_primed = false;
    uint64_t async_stale_dropped = 0u;
    uint64_t async_steps_applied = 0u;
    uint64_t async_launch_version = m->step;
    WuBuModel async_snap;
    memset(&async_snap, 0, sizeof(async_snap));

    if (async_step) {
        printf("[WuBu ASYNC] bounded delayed gradient pipeline (delay=%d max_staleness=%d stale_decay=%.3f grad_clip=%.4f ef=%s)\n",
               async_delay, async_max_staleness, async_stale_decay,
               (tcfg->async_grad_clip > 0.0) ? tcfg->async_grad_clip : 0.0,
               tcfg->async_ef ? "on" : "off");
        fflush(stdout);
        async_stash = (float *)malloc(m->n_params * sizeof(float));
        if (!async_stash) {
            if (dh_active) wubu_dist_hive_destroy(&dh);
            free(accum_grad);
            wubu_compute_hive_destroy(&hive);
            free(last_good_params);
            return wubu_train_fail("async", "async stash allocation failed");
        }
        if (async_delay > 1) {
            async_ring[1] = (double *)calloc(m->n_params, sizeof(double));
            if (!async_ring[1]) {
                if (dh_active) wubu_dist_hive_destroy(&dh);
                free(async_stash);
                free(accum_grad);
                wubu_compute_hive_destroy(&hive);
                free(last_good_params);
                return wubu_train_fail("async", "async gradient ring allocation failed");
            }
        }
        if (tcfg->async_ef) {
            async_ef_prev = (float *)calloc(m->n_params, sizeof(float));
            async_ef_before = (float *)malloc(m->n_params * sizeof(float));
            if (!async_ef_prev || !async_ef_before) {
                if (dh_active) wubu_dist_hive_destroy(&dh);
                free(async_ef_prev);
                free(async_ef_before);
                free(async_ring[1]);
                free(async_stash);
                free(accum_grad);
                wubu_compute_hive_destroy(&hive);
                free(last_good_params);
                return wubu_train_fail("async", "error-feedback buffer allocation failed");
            }
        }
        /* Prologue: gradient at step 0 before any update is applied. */
        const uint64_t seed0 = rng_next(&rng) ^ (m->step + 1u);
        pending_active_loops = sample_active_loops(m, tcfg->stoch_loops, seed0);
        double eff_mtp0 = (double)m->cfg.mtp_weight;
        if (tcfg->mtp_warmup_steps > 0 && m->cfg.mtp_steps > 1u) {
            int ws = tcfg->mtp_warmup_steps;
            double frac = (1 >= ws) ? 1.0 : (double)1 / (double)ws;
            eff_mtp0 *= frac;
        }
        HiveTrainCtx hctx0;
        memset(&hctx0, 0, sizeof(hctx0));
        hctx0.model = m;
        hctx0.train_data = train_data;
        hctx0.train_len = train_len;
        hctx0.batch_size = batch;
        hctx0.batch_offset = 0;
        hctx0.step_seed = seed0;
        hctx0.active_loops = pending_active_loops;
        hctx0.worker_scratch = worker_scratch;
        hctx0.worker_scratch_cap = worker_scratch_cap;
        hctx0.mtp_weight = eff_mtp0;
        hctx0.accum_steps = grad_accum;
        if (wubu_compute_hive_launch(&hive, hive_model_worker_accum, &hctx0) != 0 ||
            wubu_compute_hive_wait(&hive, &pending_loss) != 0) {
            if (dh_active) wubu_dist_hive_destroy(&dh);
            wubu_async_storage_free(async_ring[1], async_stash,
                                    async_ef_prev, async_ef_before);
            free(accum_grad);
            wubu_compute_hive_destroy(&hive);
            free(last_good_params);
            for (int w = 0; w < 64; w++) free(worker_scratch[w]);
            return wubu_train_fail("hive_prologue", "prologue hive launch/wait failed");
        }
        for (int w = 0; w < workers; w++) {
            if (hctx0.max_bn2_per_worker[w] > global_max_bn2) global_max_bn2 = hctx0.max_bn2_per_worker[w];
            if (hctx0.max_bn2_per_worker[w] > 1.0) {
                escaped_alarms++;
                fprintf(stderr, "ALARM[escaped-ball]: step=%llu worker=%d max_bn2=%.6f > 1.0\n",
                        (unsigned long long)(m->step + 1u), w, hctx0.max_bn2_per_worker[w]);
            }
        }
        memcpy(async_ring[0], hive.agg_grad, m->n_params * sizeof(double));
        async_ring_ver[0] = m->step;
        async_ring_loss[0] = pending_loss;
        async_ring_loops[0] = pending_active_loops;
        async_ring_count = 1;
    }

    bool geo_audit_failed = false;
    bool block_probe_failed = false;
    bool optimizer_failed = false;
    if (m->cfg.block_probe && wubu_model_block_probe_hook(m, m->step) != 0)
        block_probe_failed = true;
    for (int s = 0; s < tcfg->steps && !block_probe_failed; s++) {
        if (g_wubu_stop_requested) { stopped_by_sig = true; break; }
        if (tcfg->max_seconds > 0.0 && (now_sec() - t0) >= tcfg->max_seconds) break;

        if (n_ctx_stages > 0u) {
            size_t stage = wubu_ctx_schedule_stage(n_ctx_stages, m->step,
                                                   (uint64_t)tcfg->steps);
            if (m->cfg.ctx_len != ctx_stages[stage]) {
                m->cfg.ctx_len = ctx_stages[stage];
                printf("[WuBu CTX] step %llu -> ctx_len=%u (stage %zu/%zu)\n",
                       (unsigned long long)m->step,
                       (unsigned)m->cfg.ctx_len, stage + 1u, n_ctx_stages);
                fflush(stdout);
            }
        }

        HiveTrainCtx async_hctx;
        memset(&async_hctx, 0, sizeof(async_hctx));
        bool async_next_launched = false;
        uint32_t next_active_loops = 1u;
        double step_loss = pending_loss;
        uint32_t active_loops = pending_active_loops;

        if (async_step) {
            /* Launch gradient for step s+1 on a weight snapshot while the pending
             * step-s update (gradient delayed by one step) runs on the optimizer. */
            if (s + 1 < tcfg->steps) {
                uint64_t next_seed = rng_next(&rng) ^ (m->step + 2u);
                async_launch_version = m->step;
                next_active_loops = sample_active_loops(m, tcfg->stoch_loops, next_seed);
                double next_mtp_w = (double)m->cfg.mtp_weight;
                if (tcfg->mtp_warmup_steps > 0 && m->cfg.mtp_steps > 1u) {
                    int ws = tcfg->mtp_warmup_steps;
                    double frac = (s + 2 >= ws) ? 1.0 : (double)(s + 2) / (double)ws;
                    next_mtp_w *= frac;
                }
                memcpy(async_stash, m->params, m->n_params * sizeof(float));
                async_snap = *m;
                async_snap.params = async_stash;
                async_hctx.model                 = &async_snap;
                async_hctx.train_data            = train_data;
                async_hctx.train_len             = train_len;
                async_hctx.batch_size            = batch;
                async_hctx.batch_offset          = 0;
                async_hctx.step_seed             = next_seed;
                async_hctx.active_loops          = next_active_loops;
                async_hctx.worker_scratch        = worker_scratch;
                async_hctx.worker_scratch_cap    = worker_scratch_cap;
                async_hctx.mtp_weight            = next_mtp_w;
                async_hctx.accum_steps           = grad_accum;
                if (wubu_compute_hive_launch(&hive, hive_model_worker_accum, &async_hctx) != 0) {
                    if (dh_active) wubu_dist_hive_destroy(&dh);
                    wubu_async_storage_free(async_ring[1], async_stash,
                                            async_ef_prev, async_ef_before);
                    free(accum_grad);
                    wubu_compute_hive_destroy(&hive);
                    free(last_good_params);
                    for (int w = 0; w < 64; w++) free(worker_scratch[w]);
                    return wubu_train_fail("hive_async", "async hive launch failed");
                }
                async_next_launched = true;
            }
        } else {
            const uint64_t step_seed = rng_next(&rng) ^ (m->step + 1u);
            active_loops = sample_active_loops(m, tcfg->stoch_loops, step_seed);
            double eff_mtp_w = (double)m->cfg.mtp_weight;
            if (tcfg->mtp_warmup_steps > 0 && m->cfg.mtp_steps > 1u) {
                int ws = tcfg->mtp_warmup_steps;
                double frac = (s + 1 >= ws) ? 1.0 : (double)(s + 1) / (double)ws;
                eff_mtp_w *= frac;
            }
            memset(accum_grad, 0, m->n_params * sizeof(double));
            step_loss = 0.0;

            for (int ga = 0; ga < grad_accum; ga++) {
                HiveTrainCtx hctx;
                memset(&hctx, 0, sizeof(hctx));
                hctx.model      = m;
                hctx.train_data = train_data;
                hctx.train_len  = train_len;
                hctx.batch_size = batch;
                hctx.batch_offset = ga * batch;
                hctx.step_seed  = step_seed;
                hctx.active_loops = active_loops;
                hctx.worker_scratch     = worker_scratch;
                hctx.worker_scratch_cap = worker_scratch_cap;
                hctx.mtp_weight = eff_mtp_w;

                double micro_loss = 0.0;
                int hive_rc = wubu_compute_hive_step(&hive, hive_model_worker, &hctx, &micro_loss);
                if (hive_rc != 0) {
                    if (dh_active) wubu_dist_hive_destroy(&dh);
                    free(async_stash);
                    free(accum_grad);
                    wubu_compute_hive_destroy(&hive);
                    free(last_good_params);
                    for (int w = 0; w < 64; w++) free(worker_scratch[w]);
                    fprintf(stderr, "[WuBu TRAIN] FAIL stage=hive_step rc=%d: "
                                    "worker hive step returned non-zero "
                                    "(rc=-5 is the non-finite gradient/loss abort)\n", hive_rc);
                    return -1;
                }
                for (int w = 0; w < workers; w++) {
                    if (hctx.max_bn2_per_worker[w] > global_max_bn2) global_max_bn2 = hctx.max_bn2_per_worker[w];
                    if (hctx.max_bn2_per_worker[w] > 1.0) {
                        escaped_alarms++;
                        fprintf(stderr, "ALARM[escaped-ball]: step=%llu worker=%d max_bn2=%.6f > 1.0\n",
                                (unsigned long long)(m->step + 1u), w, hctx.max_bn2_per_worker[w]);
                    }
                }
                for (size_t i = 0; i < m->n_params; i++) accum_grad[i] += hive.agg_grad[i];
                step_loss += micro_loss;
            }
            const double inv_ga = 1.0 / (double)grad_accum;
            for (size_t i = 0; i < m->n_params; i++) accum_grad[i] *= inv_ga;
            step_loss *= inv_ga;
        }

        double *apply_grad = accum_grad;
        double async_stale_weight = 1.0;
        bool async_stale_drop = false;
        bool async_popped = false;
        if (async_step && async_ring_count >= async_delay) {
            apply_grad = async_ring[0];
            uint64_t age = (m->step >= async_ring_ver[0])
                               ? (m->step - async_ring_ver[0]) : 0u;
            step_loss = async_ring_loss[0];
            active_loops = async_ring_loops[0];
            async_popped = true;
            if (async_max_staleness > 0 && age > (uint64_t)async_max_staleness) {
                async_stale_drop = true;
            } else if (age > 0u && async_stale_decay < 1.0) {
                async_stale_weight = pow(async_stale_decay, (double)age);
            }
        }

        if (dh_active) {
            wubu_dist_hive_allreduce_f64(&dh, apply_grad, m->n_params, true);
            wubu_dist_hive_allreduce_f64(&dh, &step_loss, 1u, true);
        }

        /* NaN/Inf & loss-spike rollback with last-good snapshot + LR halving (W2500-0719, W2500-0721) */
        bool spike_triggered = false;
        if (tcfg->spike_rollback_mult > 0.0 && last_good_params) {
            bool nonfinite = !isfinite(step_loss);
            bool loss_spike = (loss_ema_steps >= 10u && isfinite(step_loss) &&
                               step_loss > tcfg->spike_rollback_mult * loss_ema);
            if (nonfinite || loss_spike) {
                memcpy(m->params, last_good_params, m->n_params * sizeof(float));
                spike_lr_mult *= 0.5;
                if (spike_lr_mult < 0.0625) spike_lr_mult = 0.0625;
                spike_triggered = true;
                fprintf(stderr, "[WuBu GUARD] step %d rollback (%s: loss=%.4f ema=%.4f) -> lr_mult=%.4f\n",
                        s + 1, nonfinite ? "non-finite" : "loss-spike", step_loss, loss_ema, spike_lr_mult);
            } else if (isfinite(step_loss)) {
                memcpy(last_good_params, m->params, m->n_params * sizeof(float));
                loss_ema = (loss_ema_steps == 0u) ? step_loss : (0.95 * loss_ema + 0.05 * step_loss);
                loss_ema_steps++;
            }
        }

        /* max_ball_norm2 hard guard with alert (W2500-0731) */
        if (tcfg->max_bn2_guard > 0.0 && global_max_bn2 >= tcfg->max_bn2_guard) {
            spike_lr_mult *= 0.75;
            if (spike_lr_mult < 0.125) spike_lr_mult = 0.125;
            fprintf(stderr, "[WuBu GUARD] step %d max_bn2=%.5f >= %.5f -> dampening lr_mult=%.4f\n",
                    s + 1, global_max_bn2, tcfg->max_bn2_guard, spike_lr_mult);
            global_max_bn2 = 0.0;
        }

        int sched_step = (int)((uint64_t)s + sched_offset);
        double lr = compute_step_lr(sched_step, tcfg, &m->cfg) * spike_lr_mult;
        uint64_t step_toks = (uint64_t)batch * (uint64_t)grad_accum * (uint64_t)wubu_effective_byte_window(&m->cfg);
        if (async_stale_drop) async_stale_dropped++;
        const bool async_skip_apply = async_step && (!async_popped || async_stale_drop);
        if (!spike_triggered && !async_skip_apply) {
            const bool ef_active = async_step && tcfg->async_ef &&
                                   async_ef_prev && async_ef_before;
            if (ef_active) {
                memcpy(async_ef_before, m->params, m->n_params * sizeof(float));
            }
            const double eff_grad_clip =
                (async_step && tcfg->async_grad_clip > 0.0) ? tcfg->async_grad_clip
                                                            : tcfg->grad_clip;
            const double eff_lr = lr * async_stale_weight;
            int upd_rc = 0;
            last_gnorm = apply_optimizer_update(m, apply_grad, holo_c, &zclip_st, eff_lr, tcfg->weight_decay,
                                                eff_grad_clip, tcfg->hclip_riem, step_toks,
                                                step_loss, tcfg, &upd_rc);
            if (upd_rc != 0) { optimizer_failed = true; break; }
            if (ef_active) {
                /* Update-level Error Feedback (arXiv:2606.30634): apply
                 * p <- p_before - 2 u_t + u_{t-1} for Muon and AdamW alike. */
                if (async_ef_primed) {
                    for (size_t i = 0; i < m->n_params; i++) {
                        double u = (double)async_ef_before[i] - (double)m->params[i];
                        m->params[i] = (float)((double)async_ef_before[i] - 2.0 * u +
                                               (double)async_ef_prev[i]);
                        async_ef_prev[i] = (float)u;
                    }
                } else {
                    for (size_t i = 0; i < m->n_params; i++) {
                        async_ef_prev[i] = (float)((double)async_ef_before[i] -
                                                   (double)m->params[i]);
                    }
                    async_ef_primed = true;
                }
            }
            m->schedule_steps_done++;
            async_steps_applied++;
            if (sphere_active) {
                double obs[WUBU_SPHERE_MAX_LAYERS];
                wubu_sphere_observe_model(m, obs);
                if (wubu_sphere_stack_observe(&sphere_stack, obs) == 0) {
                    WuBuSphereStepReport srep;
                    int mrc = tcfg->sphere_sync
                                  ? wubu_sphere_stack_sync_merge(&sphere_stack, &srep)
                                  : wubu_sphere_stack_async_merge(&sphere_stack, &srep);
                    if (mrc == 0) {
                        sphere_final_loss = srep.total_loss;
                        for (uint32_t l = 0u; l < srep.n_layers; ++l) {
                            sphere_loss_sum[l] += srep.layer_loss[l];
                        }
                        if (srep.max_bn2 > sphere_max_bn2) sphere_max_bn2 = srep.max_bn2;
                        sphere_steps_done++;
                    }
                }
            }
        }
        m->sampler_rng = rng;
        update_ema_weights(m, tcfg->ema_decay);
        run_steps++;
        run_tokens += step_toks;
        last_train_loss = step_loss;
        if (wubu_geo_audit_due(m->cfg.geo_audit, m->cfg.geo_audit_every,
                               (uint64_t)(s + 1))) {
            if (wubu_model_geo_audit_hook(m, m->step) != 0) {
                geo_audit_failed = true;
                break;
            }
        }
        if (m->cfg.block_probe && m->cfg.block_probe_steps > 0u &&
            (((uint64_t)(s + 1)) % (uint64_t)m->cfg.block_probe_steps) == 0u) {
            if (wubu_model_block_probe_hook(m, m->step) != 0) {
                block_probe_failed = true;
                break;
            }
        }

        bool is_eval = (tcfg->eval_every > 0) &&
                       (((s + 1) % tcfg->eval_every == 0) || (s == 0) || (s + 1 == tcfg->steps));
        if (is_eval && val_data && val_len > wubu_effective_byte_window(&m->cfg) + 1u) {
            WuBuEvalStats ev;
            if (eval_bytes_with_ema(m, val_data, val_len, tcfg->eval_batches > 0 ? tcfg->eval_batches : 48, tcfg->eval_stride, &ev) == 0) {
                double el = now_sec() - t0;
                double tps = (el > 1e-6) ? ((double)run_tokens / el) : 0.0;
                final_val_loss = ev.loss;
                final_val_bpc  = ev.bpc;
                final_val_ppl  = ev.ppl;
                if (ev.max_ball_norm2 > 1.0) {
                    escaped_alarms++;
                    fprintf(stderr, "ALARM[escaped-ball]: eval step=%llu max_bn2=%.6f > 1.0\n",
                            (unsigned long long)m->step, ev.max_ball_norm2);
                }
                if (tcfg->eval_history_path && tcfg->eval_history_path[0] != '\0') {
                    double cmin = 1e9, cmax = 0.0;
                    for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
                        double cv = wubu_layer_curvature(m, l);
                        if (cv < cmin) cmin = cv;
                        if (cv > cmax) cmax = cv;
                    }
                    FILE *hfp = fopen(tcfg->eval_history_path, "a");
                    if (hfp) {
                        fprintf(hfp, "{\"step\":%llu,\"tokens_seen\":%llu,\"train_loss\":%.6f,\"val_bpc\":%.6f,\"loop_k\":%u,\"max_bn2\":%.6f,\"curv_min\":%.6f,\"curv_max\":%.6f,\"elapsed_sec\":%.3f}\n",
                                (unsigned long long)m->step, (unsigned long long)m->tokens_seen,
                                last_train_loss, ev.bpc, active_loops, ev.max_ball_norm2,
                                cmin, cmax, el);
                        fclose(hfp);
                    }
                }
                if (wubu_update_best_val(m, ev.bpc, m->step)) {
                    best_val_bpc  = m->best_val_bpc;
                    best_val_loss = ev.loss;
                    if (tcfg->save_path) {
                        if (tcfg->dual_slot_save) wubu_save_dual_slot(m, tcfg->save_path, tcfg->save_opt_state);
                        else wubu_save(m, tcfg->save_path, tcfg->save_opt_state);
                    }
                }
                printf("  step %5llu | tok %8llu | lr %.2e | tr %.4f | val %.4f (%.4f BPC, PPL %.2f) | gn %.3f | %.0f tok/s | c=[",
                       (unsigned long long)m->step, (unsigned long long)m->tokens_seen,
                       lr, step_loss, ev.loss, ev.bpc, ev.ppl, last_gnorm, tps);
                for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
                    printf("%s%.3f", l ? "," : "", wubu_layer_curvature(m, l));
                }
                printf("] | bn2=%.4f\n", ev.max_ball_norm2);
                fflush(stdout);
                if (tcfg->live_probes && s > 0) print_live_probe(m);
            }
        }

        if (async_step && async_next_launched) {
            double next_loss = 0.0;
            if (wubu_compute_hive_wait(&hive, &next_loss) != 0) {
                if (dh_active) wubu_dist_hive_destroy(&dh);
                wubu_async_storage_free(async_ring[1], async_stash,
                                        async_ef_prev, async_ef_before);
                free(accum_grad);
                wubu_compute_hive_destroy(&hive);
                free(last_good_params);
                for (int w = 0; w < 64; w++) free(worker_scratch[w]);
                return wubu_train_fail("hive_async", "async hive wait failed");
            }
            for (int w = 0; w < workers; w++) {
                if (async_hctx.max_bn2_per_worker[w] > global_max_bn2)
                    global_max_bn2 = async_hctx.max_bn2_per_worker[w];
                if (async_hctx.max_bn2_per_worker[w] > 1.0) {
                    escaped_alarms++;
                    fprintf(stderr, "ALARM[escaped-ball]: step=%llu worker=%d max_bn2=%.6f > 1.0\n",
                            (unsigned long long)(m->step + 1u), w, async_hctx.max_bn2_per_worker[w]);
                }
            }
            pending_loss = next_loss;
            pending_active_loops = next_active_loops;
            if (async_popped) {
                for (int k = 1; k < async_ring_count; k++) {
                    memcpy(async_ring[k - 1], async_ring[k],
                           m->n_params * sizeof(double));
                    async_ring_ver[k - 1] = async_ring_ver[k];
                    async_ring_loss[k - 1] = async_ring_loss[k];
                    async_ring_loops[k - 1] = async_ring_loops[k];
                }
                async_ring_count--;
            }
            if (async_ring_count < async_delay) {
                memcpy(async_ring[async_ring_count], hive.agg_grad,
                       m->n_params * sizeof(double));
                async_ring_ver[async_ring_count] = async_launch_version;
                async_ring_loss[async_ring_count] = next_loss;
                async_ring_loops[async_ring_count] = next_active_loops;
                async_ring_count++;
            }
        }
    }

    if (val_data && val_len > (size_t)m->cfg.ctx_len + 1u) {
        WuBuEvalStats ev;
        if (eval_bytes_with_ema(m, val_data, val_len, tcfg->eval_batches > 0 ? tcfg->eval_batches * 2 : 96, tcfg->eval_stride, &ev) == 0) {
            final_val_loss = ev.loss;
            final_val_bpc  = ev.bpc;
            final_val_ppl  = ev.ppl;
            if (wubu_update_best_val(m, ev.bpc, m->step)) {
                best_val_bpc  = m->best_val_bpc;
                best_val_loss = ev.loss;
            }
        }
    }
    /* W2500-1771: Perform final save BEFORE tearing down WuBuComputeHive */
    if (!geo_audit_failed && !block_probe_failed && tcfg->save_path) {
        if (tcfg->dual_slot_save) wubu_save_dual_slot(m, tcfg->save_path, tcfg->save_opt_state);
        else wubu_save(m, tcfg->save_path, tcfg->save_opt_state);
    }

    if (sphere_active) {
        printf("[WuBu SPHERE] steps=%llu mode=%s final_loss=%.8f max_bn2=%.6f per_layer=[",
               (unsigned long long)sphere_steps_done,
               tcfg->sphere_sync ? "sync" : "async-one-step",
               sphere_final_loss, sphere_max_bn2);
        for (uint32_t l = 0u; l < WUBU_MAX_SHELLS; ++l) {
            double avg = sphere_steps_done
                             ? sphere_loss_sum[l] / (double)sphere_steps_done : 0.0;
            printf("%s%.8f", l ? "," : "", avg);
        }
        printf("]\n");
        fflush(stdout);
    }

    if (async_step) {
        printf("[WuBu ASYNC] steps_applied=%llu stale_dropped=%llu ef=%s\n",
               (unsigned long long)async_steps_applied,
               (unsigned long long)async_stale_dropped,
               tcfg->async_ef ? "on" : "off");
        fflush(stdout);
    }

    double elapsed = now_sec() - t0;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->steps_done       = run_steps;
        out_stats->total_tokens     = run_tokens;
        out_stats->elapsed_sec      = elapsed;
        out_stats->tok_per_sec      = (elapsed > 1e-6) ? ((double)run_tokens / elapsed) : 0.0;
        out_stats->final_train_loss = last_train_loss;
        out_stats->best_val_loss    = (best_val_loss < 1e8) ? best_val_loss : final_val_loss;
        out_stats->best_val_bpc     = (best_val_bpc  < 1e8) ? best_val_bpc  : final_val_bpc;
        out_stats->best_val_ppl     = exp(out_stats->best_val_loss < 40.0 ? out_stats->best_val_loss : 40.0);
        out_stats->final_val_loss   = final_val_loss;
        out_stats->final_val_bpc    = final_val_bpc;
        out_stats->final_val_ppl    = final_val_ppl;
        out_stats->max_ball_norm2      = global_max_bn2;
        out_stats->last_grad_norm      = last_gnorm;
        out_stats->escaped_ball_alarms = escaped_alarms;
        out_stats->attn_collapse_rows    = wubu_model_attn_collapse_rows();
        out_stats->stopped_by_signal   = stopped_by_sig;
        for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
            out_stats->curvatures[l] = wubu_layer_curvature(m, l);
        }
        out_stats->sphere_steps      = sphere_steps_done;
        out_stats->sphere_final_loss = sphere_final_loss;
        out_stats->sphere_max_bn2    = sphere_max_bn2;
        for (uint32_t l = 0u; l < WUBU_SPHERE_MAX_LAYERS; ++l) {
            out_stats->sphere_layer_loss[l] = sphere_steps_done
                ? sphere_loss_sum[l] / (double)sphere_steps_done : 0.0;
        }
    }

    free(last_good_params);
    if (dh_active) wubu_dist_hive_destroy(&dh);
    free(async_ef_prev);
    free(async_ef_before);
    free(async_ring[1]);
    free(async_stash);
    free(accum_grad);
    wubu_compute_hive_destroy(&hive);
    for (int w = 0; w < 64; w++) free(worker_scratch[w]);
    return (geo_audit_failed || block_probe_failed || optimizer_failed) ? -4 : 0;
}

/* ---------------- Zero-Download Bounded-RAM Streaming Pretraining ---------------- */
int wubu_train_stream(WuBuModel *m,
                           FILE *stream_in,
                           size_t ring_bytes,
                           const uint8_t *val_data, size_t val_len,
                           const WuBuTrainConfig *tcfg,
                           WuBuTrainStats *out_stats)
{
    if (!m || !stream_in || !tcfg) {
        return wubu_train_fail("args", "null model/stream/config for streamed training");
    }
    if (wubu_gpu_training_requested()) {
        return wubu_gpu_train_stream(m, stream_in, ring_bytes, val_data, val_len,
                                     tcfg, out_stats);
    }
    wubu_model_attn_collapse_reset();
    if (tcfg->z_loss > 0.0) m->cfg.z_loss = (float)tcfg->z_loss;
    if (tcfg->opt_type == WUBU_OPT_MP2S ||
        m->cfg.opt_type == (uint32_t)WUBU_OPT_MP2S ||
        m->cfg.mp2s != 0u) {
        if (wubu_model_mp2s_ensure(m) != 0) {
            return wubu_train_fail("mp2s", "wubu_model_mp2s_ensure failed to allocate/attach MP-2S state");
        }
    }
    const size_t min_ring = (size_t)m->cfg.ctx_len * 4u + 1024u;
    if (ring_bytes < min_ring) ring_bytes = 256u * 1024u;

    WuBuBudgetSet bs;
    wubu_budget_init(&bs);
    WuBuNamedBudget *rb = wubu_budget_declare(&bs, "stream_ring", ring_bytes);
    uint8_t *ring = (uint8_t *)malloc(ring_bytes);
    if (!ring) {
        return wubu_train_fail("alloc", "stream ring buffer allocation failed");
    }
    wubu_budget_charge(rb, ring_bytes);
    if (wubu_budget_any_over(&bs)) {
        free(ring);
        return wubu_train_fail("budget", "stream ring exceeds the named memory budget");
    }

    if (!m->opt_m) m->opt_m = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_v) m->opt_v = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_m || !m->opt_v) {
        free(ring);
        return wubu_train_fail("alloc", "optimizer moment buffers opt_m/opt_v allocation failed");
    }

    int workers = (tcfg->num_workers > 0) ? tcfg->num_workers : 4;
    if (workers > 64) workers = 64;
    int batch = (tcfg->batch_size > 0) ? tcfg->batch_size : (workers * 2);
    const int grad_accum = (tcfg->grad_accum > 1) ? tcfg->grad_accum : 1;

    size_t fill = fread(ring, 1, ring_bytes, stream_in);
    uint64_t total_stream_bytes = (uint64_t)fill;
    if (fill <= (size_t)m->cfg.ctx_len + 1u) {
        free(ring);
        return wubu_train_fail("stream_fill", "stream ring holds <= ctx_len + 1 bytes");
    }

    WuBuComputeHive hive;
    if (wubu_compute_hive_init(&hive, workers, m->n_params) != 0) {
        free(ring);
        return wubu_train_fail("hive", "wubu_compute_hive_init failed (worker threads)");
    }

    double *accum_grad = (double *)calloc(m->n_params, sizeof(double));
    if (!accum_grad) {
        wubu_compute_hive_destroy(&hive);
        free(ring);
        return wubu_train_fail("alloc", "gradient accumulator allocation failed");
    }

    WuBuDistHive dh;
    bool dh_active = false;
    if (tcfg->hive_world > 1 && tcfg->hive_peers != NULL) {
        if (wubu_dist_hive_init(&dh, tcfg->hive_rank, tcfg->hive_world, tcfg->hive_peers) != 0) {
            free(accum_grad);
            wubu_compute_hive_destroy(&hive);
            free(ring);
            return wubu_train_fail("dist_hive", "wubu_dist_hive_init failed for the configured peers");
        }
        dh_active = true;
        wubu_dist_hive_bcast_f32(&dh, m->params, m->n_params);
    }

    WuBuHoloGrad holo_c[WUBU_MODEL_MAX_LAYERS];
    wubu_holo_zero(holo_c, WUBU_MODEL_MAX_LAYERS);
    WuBuZClipState zclip_st;
    wubu_zclip_init(&zclip_st, tcfg->zclip_z, tcfg->zclip_ema);

    const double t0 = now_sec();
    uint64_t rng = tcfg->seed ? tcfg->seed : 0x20261224ULL;
    size_t write_pos = fill % ring_bytes;
    bool eof_hit = feof(stream_in) != 0;

    double best_val_loss = 1e9;
    double best_val_bpc  = m->best_val_bpc;
    double final_val_loss = 0.0, final_val_bpc = 0.0, final_val_ppl = 0.0;
    double last_train_loss = 0.0;
    double last_gnorm = 0.0;
    double global_max_bn2 = 0.0;
    uint64_t run_steps = 0;
    uint64_t run_tokens = 0;

    printf("[WuBu STREAM] Zero-download bounded ring=%zu KB (budget=%zu/%zu B) | Hive W=%d, B=%d\n",
           ring_bytes / 1024u, rb->used, rb->limit, workers, batch);
    if (m->cfg.delta_mem != 0u) {
        const size_t dR = effective_delta_rank(&m->cfg);
        printf("[WuBu DeltaNet-2] associative memory ON | rank R=%zu/head (DR=%zu) | beta_init=%.3f\n",
               dR, dR * (size_t)m->cfg.n_heads, (double)m->cfg.delta_beta_init);
    }
    fflush(stdout);

    const size_t pull_per_step = (size_t)batch * (size_t)m->cfg.ctx_len;

    float *worker_scratch[64];
    size_t worker_scratch_cap[64];
    memset(worker_scratch, 0, sizeof(worker_scratch));
    memset(worker_scratch_cap, 0, sizeof(worker_scratch_cap));

    uint64_t escaped_alarms = 0ULL;
    bool stopped_by_sig = false;
    g_wubu_stop_requested = 0;

    const bool async_step = (tcfg->async_step != 0);
    const int async_delay = (tcfg->async_delay >= 1 && tcfg->async_delay <= 2)
                                ? tcfg->async_delay : 1;
    const int async_max_staleness = wubu_async_max_staleness_resolve(tcfg);
    const double async_stale_decay =
        (tcfg->async_stale_decay > 0.0 && tcfg->async_stale_decay < 1.0)
            ? tcfg->async_stale_decay : 1.0;
    double pending_loss = 0.0;
    uint32_t pending_active_loops = 1u;
    float *async_stash = NULL;
    double *async_ring[2] = { accum_grad, NULL };
    uint64_t async_ring_ver[2] = { 0u, 0u };
    double async_ring_loss[2] = { 0.0, 0.0 };
    uint32_t async_ring_loops[2] = { 1u, 1u };
    int async_ring_count = 0;
    float *async_ef_prev = NULL;
    float *async_ef_before = NULL;
    bool async_ef_primed = false;
    uint64_t async_stale_dropped = 0u;
    uint64_t async_steps_applied = 0u;
    uint64_t async_launch_version = m->step;
    WuBuModel async_snap;
    memset(&async_snap, 0, sizeof(async_snap));

    if (async_step) {
        printf("[WuBu ASYNC] bounded delayed gradient pipeline (delay=%d max_staleness=%d stale_decay=%.3f grad_clip=%.4f ef=%s)\n",
               async_delay, async_max_staleness, async_stale_decay,
               (tcfg->async_grad_clip > 0.0) ? tcfg->async_grad_clip : 0.0,
               tcfg->async_ef ? "on" : "off");
        fflush(stdout);
        async_stash = (float *)malloc(m->n_params * sizeof(float));
        if (!async_stash) {
            if (dh_active) wubu_dist_hive_destroy(&dh);
            free(accum_grad);
            wubu_compute_hive_destroy(&hive);
            free(ring);
            return wubu_train_fail("async", "async stash allocation failed");
        }
        if (async_delay > 1) {
            async_ring[1] = (double *)calloc(m->n_params, sizeof(double));
            if (!async_ring[1]) {
                if (dh_active) wubu_dist_hive_destroy(&dh);
                free(async_stash);
                free(accum_grad);
                wubu_compute_hive_destroy(&hive);
                free(ring);
                return wubu_train_fail("async", "async gradient ring allocation failed");
            }
        }
        if (tcfg->async_ef) {
            async_ef_prev = (float *)calloc(m->n_params, sizeof(float));
            async_ef_before = (float *)malloc(m->n_params * sizeof(float));
            if (!async_ef_prev || !async_ef_before) {
                if (dh_active) wubu_dist_hive_destroy(&dh);
                free(async_ef_prev);
                free(async_ef_before);
                free(async_ring[1]);
                free(async_stash);
                free(accum_grad);
                wubu_compute_hive_destroy(&hive);
                free(ring);
                return wubu_train_fail("async", "error-feedback buffer allocation failed");
            }
        }
        const uint64_t seed0 = rng_next(&rng) ^ (m->step + 1u);
        pending_active_loops = sample_active_loops(m, tcfg->stoch_loops, seed0);
        double eff_mtp0 = (double)m->cfg.mtp_weight;
        if (tcfg->mtp_warmup_steps > 0 && m->cfg.mtp_steps > 1u) {
            int ws = tcfg->mtp_warmup_steps;
            double frac = (1 >= ws) ? 1.0 : (double)1 / (double)ws;
            eff_mtp0 *= frac;
        }
        HiveTrainCtx hctx0;
        memset(&hctx0, 0, sizeof(hctx0));
        hctx0.model = m;
        hctx0.train_data = ring;
        hctx0.train_len = fill;
        hctx0.batch_size = batch;
        hctx0.batch_offset = 0;
        hctx0.step_seed = seed0;
        hctx0.active_loops = pending_active_loops;
        hctx0.worker_scratch = worker_scratch;
        hctx0.worker_scratch_cap = worker_scratch_cap;
        hctx0.mtp_weight = eff_mtp0;
        hctx0.accum_steps = grad_accum;
        if (wubu_compute_hive_launch(&hive, hive_model_worker_accum, &hctx0) != 0 ||
            wubu_compute_hive_wait(&hive, &pending_loss) != 0) {
            if (dh_active) wubu_dist_hive_destroy(&dh);
            wubu_async_storage_free(async_ring[1], async_stash,
                                    async_ef_prev, async_ef_before);
            free(accum_grad);
            wubu_compute_hive_destroy(&hive);
            for (int w = 0; w < 64; w++) free(worker_scratch[w]);
            free(ring);
            return wubu_train_fail("hive_prologue", "prologue hive launch/wait failed");
        }
        for (int w = 0; w < workers; w++) {
            if (hctx0.max_bn2_per_worker[w] > global_max_bn2) global_max_bn2 = hctx0.max_bn2_per_worker[w];
            if (hctx0.max_bn2_per_worker[w] > 1.0) {
                escaped_alarms++;
                fprintf(stderr, "ALARM[escaped-ball]: stream step=%llu worker=%d max_bn2=%.6f > 1.0\n",
                        (unsigned long long)(m->step + 1u), w, hctx0.max_bn2_per_worker[w]);
            }
        }
        memcpy(async_ring[0], hive.agg_grad, m->n_params * sizeof(double));
        async_ring_ver[0] = m->step;
        async_ring_loss[0] = pending_loss;
        async_ring_loops[0] = pending_active_loops;
        async_ring_count = 1;
    }

    bool geo_audit_failed = false;
    bool block_probe_failed = false;
    bool optimizer_failed = false;
    if (m->cfg.block_probe && wubu_model_block_probe_hook(m, m->step) != 0)
        block_probe_failed = true;
    for (int s = 0; s < tcfg->steps && !block_probe_failed; s++) {
        if (g_wubu_stop_requested) { stopped_by_sig = true; break; }
        if (tcfg->max_seconds > 0.0 && (now_sec() - t0) >= tcfg->max_seconds) break;

        HiveTrainCtx async_hctx;
        memset(&async_hctx, 0, sizeof(async_hctx));
        bool async_next_launched = false;
        uint32_t next_active_loops = 1u;
        double step_loss = pending_loss;
        uint32_t active_loops = pending_active_loops;

        if (!async_step && s > 0 && !eof_hit) {
            size_t want = pull_per_step;
            if (want > ring_bytes) want = ring_bytes;
            size_t got_total = 0;
            while (got_total < want) {
                size_t chunk = ring_bytes - write_pos;
                if (chunk > want - got_total) chunk = want - got_total;
                size_t n = fread(ring + write_pos, 1, chunk, stream_in);
                if (n == 0) { eof_hit = true; break; }
                write_pos = (write_pos + n) % ring_bytes;
                if (fill < ring_bytes) {
                    fill += n;
                    if (fill > ring_bytes) fill = ring_bytes;
                }
                got_total += n;
                total_stream_bytes += (uint64_t)n;
            }
        }

        if (async_step) {
            if (s + 1 < tcfg->steps) {
                /* Refill the ring for the next step before launching its gradient. */
                if (!eof_hit) {
                    size_t want = pull_per_step;
                    if (want > ring_bytes) want = ring_bytes;
                    size_t got_total = 0;
                    while (got_total < want) {
                        size_t chunk = ring_bytes - write_pos;
                        if (chunk > want - got_total) chunk = want - got_total;
                        size_t n = fread(ring + write_pos, 1, chunk, stream_in);
                        if (n == 0) { eof_hit = true; break; }
                        write_pos = (write_pos + n) % ring_bytes;
                        if (fill < ring_bytes) {
                            fill += n;
                            if (fill > ring_bytes) fill = ring_bytes;
                        }
                        got_total += n;
                        total_stream_bytes += (uint64_t)n;
                    }
                }
                uint64_t next_seed = rng_next(&rng) ^ (m->step + 2u);
                async_launch_version = m->step;
                next_active_loops = sample_active_loops(m, tcfg->stoch_loops, next_seed);
                double next_mtp_w = (double)m->cfg.mtp_weight;
                if (tcfg->mtp_warmup_steps > 0 && m->cfg.mtp_steps > 1u) {
                    int ws = tcfg->mtp_warmup_steps;
                    double frac = (s + 2 >= ws) ? 1.0 : (double)(s + 2) / (double)ws;
                    next_mtp_w *= frac;
                }
                memcpy(async_stash, m->params, m->n_params * sizeof(float));
                async_snap = *m;
                async_snap.params = async_stash;
                async_hctx.model                 = &async_snap;
                async_hctx.train_data            = ring;
                async_hctx.train_len             = fill;
                async_hctx.batch_size            = batch;
                async_hctx.batch_offset          = 0;
                async_hctx.step_seed             = next_seed;
                async_hctx.active_loops          = next_active_loops;
                async_hctx.worker_scratch        = worker_scratch;
                async_hctx.worker_scratch_cap    = worker_scratch_cap;
                async_hctx.mtp_weight            = next_mtp_w;
                async_hctx.accum_steps           = grad_accum;
                if (wubu_compute_hive_launch(&hive, hive_model_worker_accum, &async_hctx) != 0) {
                    if (dh_active) wubu_dist_hive_destroy(&dh);
                    wubu_async_storage_free(async_ring[1], async_stash,
                                            async_ef_prev, async_ef_before);
                    free(accum_grad);
                    wubu_compute_hive_destroy(&hive);
                    for (int w = 0; w < 64; w++) free(worker_scratch[w]);
                    free(ring);
                    return wubu_train_fail("hive_async", "async hive launch failed (stream)");
                }
                async_next_launched = true;
            }
        } else {
            const uint64_t step_seed = rng_next(&rng) ^ (m->step + 1u);
            active_loops = sample_active_loops(m, tcfg->stoch_loops, step_seed);
            double eff_mtp_w = (double)m->cfg.mtp_weight;
            if (tcfg->mtp_warmup_steps > 0 && m->cfg.mtp_steps > 1u) {
                int ws = tcfg->mtp_warmup_steps;
                double frac = (s + 1 >= ws) ? 1.0 : (double)(s + 1) / (double)ws;
                eff_mtp_w *= frac;
            }
            memset(accum_grad, 0, m->n_params * sizeof(double));
            step_loss = 0.0;

            for (int ga = 0; ga < grad_accum; ga++) {
                HiveTrainCtx hctx;
                memset(&hctx, 0, sizeof(hctx));
                hctx.model      = m;
                hctx.train_data = ring;
                hctx.train_len  = fill;
                hctx.batch_size = batch;
                hctx.batch_offset = ga * batch;
                hctx.step_seed  = step_seed;
                hctx.active_loops = active_loops;
                hctx.worker_scratch     = worker_scratch;
                hctx.worker_scratch_cap = worker_scratch_cap;
                hctx.mtp_weight = eff_mtp_w;

                double micro_loss = 0.0;
                int hive_rc = wubu_compute_hive_step(&hive, hive_model_worker, &hctx, &micro_loss);
                if (hive_rc != 0) {
                    if (dh_active) wubu_dist_hive_destroy(&dh);
                    free(async_stash);
                    free(accum_grad);
                    wubu_compute_hive_destroy(&hive);
                    for (int w = 0; w < 64; w++) free(worker_scratch[w]);
                    free(ring);
                    fprintf(stderr, "[WuBu TRAIN] FAIL stage=hive_step rc=%d: "
                                    "worker hive step returned non-zero "
                                    "(rc=-5 is the non-finite gradient/loss abort)\n", hive_rc);
                    return -1;
                }
                for (int w = 0; w < workers; w++) {
                    if (hctx.max_bn2_per_worker[w] > global_max_bn2) global_max_bn2 = hctx.max_bn2_per_worker[w];
                    if (hctx.max_bn2_per_worker[w] > 1.0) {
                        escaped_alarms++;
                        fprintf(stderr, "ALARM[escaped-ball]: stream step=%llu worker=%d max_bn2=%.6f > 1.0\n",
                                (unsigned long long)(m->step + 1u), w, hctx.max_bn2_per_worker[w]);
                    }
                }
                for (size_t i = 0; i < m->n_params; i++) accum_grad[i] += hive.agg_grad[i];
                step_loss += micro_loss;
            }
            const double inv_ga = 1.0 / (double)grad_accum;
            for (size_t i = 0; i < m->n_params; i++) accum_grad[i] *= inv_ga;
            step_loss *= inv_ga;
        }

        double *apply_grad = accum_grad;
        double async_stale_weight = 1.0;
        bool async_stale_drop = false;
        bool async_popped = false;
        if (async_step && async_ring_count >= async_delay) {
            apply_grad = async_ring[0];
            uint64_t age = (m->step >= async_ring_ver[0])
                               ? (m->step - async_ring_ver[0]) : 0u;
            step_loss = async_ring_loss[0];
            active_loops = async_ring_loops[0];
            async_popped = true;
            if (async_max_staleness > 0 && age > (uint64_t)async_max_staleness) {
                async_stale_drop = true;
            } else if (age > 0u && async_stale_decay < 1.0) {
                async_stale_weight = pow(async_stale_decay, (double)age);
            }
        }

        if (dh_active) {
            wubu_dist_hive_allreduce_f64(&dh, apply_grad, m->n_params, true);
            wubu_dist_hive_allreduce_f64(&dh, &step_loss, 1u, true);
        }

        double lr = compute_step_lr(s, tcfg, &m->cfg);
        uint64_t step_toks = (uint64_t)batch * (uint64_t)grad_accum * (uint64_t)wubu_effective_byte_window(&m->cfg);
        if (async_stale_drop) async_stale_dropped++;
        const bool async_skip_apply = async_step && (!async_popped || async_stale_drop);
        if (!async_skip_apply) {
            const bool ef_active = async_step && tcfg->async_ef &&
                                   async_ef_prev && async_ef_before;
            if (ef_active) {
                memcpy(async_ef_before, m->params, m->n_params * sizeof(float));
            }
            const double eff_grad_clip =
                (async_step && tcfg->async_grad_clip > 0.0) ? tcfg->async_grad_clip
                                                            : tcfg->grad_clip;
            const double eff_lr = lr * async_stale_weight;
            int upd_rc = 0;
            last_gnorm = apply_optimizer_update(m, apply_grad, holo_c, &zclip_st, eff_lr,
                                                tcfg->weight_decay, eff_grad_clip,
                                                tcfg->hclip_riem, step_toks,
                                                step_loss, tcfg, &upd_rc);
            if (upd_rc != 0) { optimizer_failed = true; break; }
            if (ef_active) {
                if (async_ef_primed) {
                    for (size_t i = 0; i < m->n_params; i++) {
                        double u = (double)async_ef_before[i] - (double)m->params[i];
                        m->params[i] = (float)((double)async_ef_before[i] - 2.0 * u +
                                               (double)async_ef_prev[i]);
                        async_ef_prev[i] = (float)u;
                    }
                } else {
                    for (size_t i = 0; i < m->n_params; i++) {
                        async_ef_prev[i] = (float)((double)async_ef_before[i] -
                                                   (double)m->params[i]);
                    }
                    async_ef_primed = true;
                }
            }
            async_steps_applied++;
        }
        update_ema_weights(m, tcfg->ema_decay);
        run_steps++;
        run_tokens += step_toks;
        last_train_loss = step_loss;
        if (wubu_geo_audit_due(m->cfg.geo_audit, m->cfg.geo_audit_every,
                               (uint64_t)(s + 1))) {
            if (wubu_model_geo_audit_hook(m, m->step) != 0) {
                geo_audit_failed = true;
                break;
            }
        }
        if (m->cfg.block_probe && m->cfg.block_probe_steps > 0u &&
            (((uint64_t)(s + 1)) % (uint64_t)m->cfg.block_probe_steps) == 0u) {
            if (wubu_model_block_probe_hook(m, m->step) != 0) {
                block_probe_failed = true;
                break;
            }
        }

        bool is_eval = (tcfg->eval_every > 0) &&
                       (((s + 1) % tcfg->eval_every == 0) || (s == 0) || (s + 1 == tcfg->steps));
        if (is_eval) {
            double el = now_sec() - t0;
            double tps = (el > 1e-6) ? ((double)run_tokens / el) : 0.0;
            if (val_data && val_len > (size_t)m->cfg.ctx_len + 1u) {
                WuBuEvalStats ev;
                if (eval_bytes_with_ema(m, val_data, val_len, tcfg->eval_batches > 0 ? tcfg->eval_batches : 48, tcfg->eval_stride, &ev) == 0) {
                    final_val_loss = ev.loss;
                    final_val_bpc  = ev.bpc;
                    final_val_ppl  = ev.ppl;
                    if (ev.max_ball_norm2 > 1.0) {
                        escaped_alarms++;
                        fprintf(stderr, "ALARM[escaped-ball]: stream eval step=%llu max_bn2=%.6f > 1.0\n",
                                (unsigned long long)m->step, ev.max_ball_norm2);
                    }
                    if (wubu_update_best_val(m, ev.bpc, m->step)) {
                        best_val_bpc  = m->best_val_bpc;
                        best_val_loss = ev.loss;
                        if (tcfg->save_path) {
                            if (tcfg->dual_slot_save) wubu_save_dual_slot(m, tcfg->save_path, tcfg->save_opt_state);
                            else wubu_save(m, tcfg->save_path, tcfg->save_opt_state);
                        }
                    }
                    printf("  [stream] step %5llu | tok %8llu | streamed %7.1f KB | lr %.2e | tr %.4f | val %.4f (%.4f BPC) | gn %.3f | %.0f tok/s | bn2=%.4f\n",
                           (unsigned long long)m->step, (unsigned long long)m->tokens_seen,
                           (double)total_stream_bytes / 1024.0, lr, step_loss, ev.loss, ev.bpc, last_gnorm, tps, global_max_bn2);
                    fflush(stdout);
                    if (tcfg->live_probes && s > 0) print_live_probe(m);
                }
            } else {
                printf("  [stream] step %5llu | tok %8llu | streamed %7.1f KB | lr %.2e | tr %.4f | gn %.3f | %.0f tok/s | bn2=%.4f\n",
                       (unsigned long long)m->step, (unsigned long long)m->tokens_seen,
                       (double)total_stream_bytes / 1024.0, lr, step_loss, last_gnorm, tps, global_max_bn2);
                fflush(stdout);
                if (tcfg->live_probes && s > 0) print_live_probe(m);
            }
        }

        if (async_step && async_next_launched) {
            double next_loss = 0.0;
            if (wubu_compute_hive_wait(&hive, &next_loss) != 0) {
                if (dh_active) wubu_dist_hive_destroy(&dh);
                wubu_async_storage_free(async_ring[1], async_stash,
                                        async_ef_prev, async_ef_before);
                free(accum_grad);
                wubu_compute_hive_destroy(&hive);
                for (int w = 0; w < 64; w++) free(worker_scratch[w]);
                free(ring);
                return wubu_train_fail("hive_async", "async hive wait failed");
            }
            for (int w = 0; w < workers; w++) {
                if (async_hctx.max_bn2_per_worker[w] > global_max_bn2)
                    global_max_bn2 = async_hctx.max_bn2_per_worker[w];
                if (async_hctx.max_bn2_per_worker[w] > 1.0) {
                    escaped_alarms++;
                    fprintf(stderr, "ALARM[escaped-ball]: stream step=%llu worker=%d max_bn2=%.6f > 1.0\n",
                            (unsigned long long)(m->step + 1u), w, async_hctx.max_bn2_per_worker[w]);
                }
            }
            pending_loss = next_loss;
            pending_active_loops = next_active_loops;
            if (async_popped) {
                for (int k = 1; k < async_ring_count; k++) {
                    memcpy(async_ring[k - 1], async_ring[k],
                           m->n_params * sizeof(double));
                    async_ring_ver[k - 1] = async_ring_ver[k];
                    async_ring_loss[k - 1] = async_ring_loss[k];
                    async_ring_loops[k - 1] = async_ring_loops[k];
                }
                async_ring_count--;
            }
            if (async_ring_count < async_delay) {
                memcpy(async_ring[async_ring_count], hive.agg_grad,
                       m->n_params * sizeof(double));
                async_ring_ver[async_ring_count] = async_launch_version;
                async_ring_loss[async_ring_count] = next_loss;
                async_ring_loops[async_ring_count] = next_active_loops;
                async_ring_count++;
            }
        }
    }

    /* W2500-1771: Time-budget/signal exit runs final eval + save BEFORE freeing hive */
    if (!geo_audit_failed && !block_probe_failed &&
        val_data && val_len > (size_t)m->cfg.ctx_len + 1u) {
        WuBuEvalStats ev;
        if (eval_bytes_with_ema(m, val_data, val_len, tcfg->eval_batches > 0 ? tcfg->eval_batches : 48, tcfg->eval_stride, &ev) == 0) {
            final_val_loss = ev.loss;
            final_val_bpc  = ev.bpc;
            final_val_ppl  = ev.ppl;
            if (wubu_update_best_val(m, ev.bpc, m->step)) {
                best_val_bpc  = m->best_val_bpc;
                best_val_loss = ev.loss;
            }
        }
    }
    if (tcfg->save_path) {
        if (tcfg->dual_slot_save) wubu_save_dual_slot(m, tcfg->save_path, tcfg->save_opt_state);
        else wubu_save(m, tcfg->save_path, tcfg->save_opt_state);
    }

    if (async_step) {
        printf("[WuBu ASYNC] steps_applied=%llu stale_dropped=%llu ef=%s\n",
               (unsigned long long)async_steps_applied,
               (unsigned long long)async_stale_dropped,
               tcfg->async_ef ? "on" : "off");
        fflush(stdout);
    }

    double elapsed = now_sec() - t0;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->steps_done        = run_steps;
        out_stats->total_tokens      = run_tokens;
        out_stats->stream_bytes_read = total_stream_bytes;
        out_stats->ring_budget_bytes = ring_bytes;
        out_stats->elapsed_sec       = elapsed;
        out_stats->tok_per_sec       = (elapsed > 1e-6) ? ((double)run_tokens / elapsed) : 0.0;
        out_stats->final_train_loss  = last_train_loss;
        out_stats->best_val_loss     = (best_val_loss < 1e8) ? best_val_loss : final_val_loss;
        out_stats->best_val_bpc      = (best_val_bpc  < 1e8) ? best_val_bpc  : final_val_bpc;
        out_stats->best_val_ppl      = exp(out_stats->best_val_loss < 40.0 ? out_stats->best_val_loss : 40.0);
        out_stats->final_val_loss    = final_val_loss;
        out_stats->final_val_bpc     = final_val_bpc;
        out_stats->final_val_ppl     = final_val_ppl;
        out_stats->max_ball_norm2      = global_max_bn2;
        out_stats->last_grad_norm      = last_gnorm;
        out_stats->escaped_ball_alarms = escaped_alarms;
        out_stats->attn_collapse_rows    = wubu_model_attn_collapse_rows();
        out_stats->stopped_by_signal   = stopped_by_sig;
        for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
            out_stats->curvatures[l] = wubu_layer_curvature(m, l);
        }
    }

    if (dh_active) wubu_dist_hive_destroy(&dh);
    free(async_ef_prev);
    free(async_ef_before);
    free(async_ring[1]);
    free(async_stash);
    free(accum_grad);
    wubu_budget_release(rb, ring_bytes);
    wubu_compute_hive_destroy(&hive);
    for (int w = 0; w < 64; w++) free(worker_scratch[w]);
    free(ring);
    return (geo_audit_failed || block_probe_failed || optimizer_failed) ? -4 : 0;
}

/* ---------------- Live Online Adaptation (--live) ---------------- */
int wubu_adapt_online(WuBuModel *m,
                           const uint8_t *text,
                           size_t text_len,
                           int adapt_steps,
                           double lr,
                           double *out_bpc_before,
                           double *out_bpc_after,
                           double *out_max_ball_norm2)
{
    if (!m || !text || text_len < 3u || adapt_steps <= 0) return -1;
    if (!m->opt_m) m->opt_m = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_v) m->opt_v = (float *)calloc(m->n_params, sizeof(float));
    double *grad = (double *)calloc(m->n_params, sizeof(double));
    if (!m->opt_m || !m->opt_v || !grad) { free(grad); return -1; }

    size_t T = m->cfg.ctx_len;
    if (text_len <= T + 1u) T = text_len - 1u;

    double bn2 = 0.0, max_bn2 = 0.0;
    double loss_before = seq_forward_backward_impl(m, text, T,
                                                   effective_loops(&m->cfg),
                                                   NULL, 0.0, &bn2, NULL, NULL, NULL, true, true, 0.0, false,
                                                   NULL, NULL, NULL, NULL, 1.0f);
    if (bn2 > max_bn2) max_bn2 = bn2;
    if (out_bpc_before) *out_bpc_before = loss_before / log(2.0);

    for (int s = 0; s < adapt_steps; s++) {
        memset(grad, 0, m->n_params * sizeof(double));
        double step_loss = wubu_seq_forward_backward(m, text, T, grad, &bn2);
        if (bn2 > max_bn2) max_bn2 = bn2;
        WuBuTrainConfig tc_adapt;
        memset(&tc_adapt, 0, sizeof(tc_adapt));
        tc_adapt.opt_type  = (WuBuOptType)m->cfg.opt_type;
        tc_adapt.muon_lr   = (double)m->cfg.muon_lr;
        tc_adapt.muon_beta = (double)m->cfg.muon_beta;
        tc_adapt.ns_steps  = (int)m->cfg.ns_steps;
        tc_adapt.ns_a      = (double)m->cfg.ns_a;
        tc_adapt.ns_b      = (double)m->cfg.ns_b;
        tc_adapt.ns_c      = (double)m->cfg.ns_c;
        tc_adapt.lr_max    = lr;
        int upd_rc = 0;
        (void)apply_optimizer_update(m, grad, NULL, NULL, lr, 0.0, 1.0, 2.0, (uint64_t)T,
                                     step_loss, &tc_adapt, &upd_rc);
        if (upd_rc != 0) { free(grad); return upd_rc; }
    }

    double loss_after = seq_forward_backward_impl(m, text, T,
                                                  effective_loops(&m->cfg),
                                                  NULL, 0.0, &bn2, NULL, NULL, NULL, true, true, 0.0, false,
                                                   NULL, NULL, NULL, NULL, 1.0f);
    if (bn2 > max_bn2) max_bn2 = bn2;
    if (out_bpc_after) *out_bpc_after = loss_after / log(2.0);
    if (out_max_ball_norm2) *out_max_ball_norm2 = max_bn2;

    free(grad);
    return 0;
}

/* ---------------- Stateful O(1)-per-token Recurrent Inference ---------------- */
int wubu_state_init(WuBuState *st, const WuBuConfig *cfg)
{
    if (!st || !cfg) return -1;
    memset(st, 0, sizeof(*st));
    st->cfg = *cfg;
    size_t D = cfg->d_model;
    size_t F = cfg->d_ff;
    uint32_t phys[WUBU_MODEL_MAX_LAYERS * WUBU_MODEL_MAX_LOOPS];
    uint8_t  inj[WUBU_MODEL_MAX_LAYERS * WUBU_MODEL_MAX_LOOPS];
    size_t prelude_slot = 0u, mid_step = 0u;
    size_t S = build_loop_schedule(cfg->n_layers, effective_loops(cfg),
                                   cfg->loop_all_layers,
                                   phys, inj, &prelude_slot, &mid_step);
    (void)prelude_slot;
    (void)mid_step;

    st->n_state_slots = S;
    st->h_state    = (float *)calloc(S * D, sizeof(float));
    st->conv_state = (float *)calloc(S * (WUBU_MODEL_CONV_K - 1u) * D, sizeof(float));
    const bool delta_on = (cfg->delta_mem != 0u);
    const size_t DR = delta_on ? ((size_t)cfg->n_heads * effective_delta_rank(cfg)) : 0u;
    if (delta_on) {
        const size_t R = effective_delta_rank(cfg);
        st->delta_state = (float *)calloc(S * (size_t)cfg->n_heads * R * R, sizeof(float));
        if (cfg->delta_slow_mix > 0.0f) {
            st->delta_slow_state = (float *)calloc(S * (size_t)cfg->n_heads * R * R, sizeof(float));
            if (!st->delta_slow_state) { wubu_state_free(st); return -1; }
        }
    }
    st->scratch    = (float *)calloc(7u * D + 2u * F + DR + (cfg->loxorel != 0u ? D : 0u),
                                     sizeof(float));
    st->loop_prev  = (float *)calloc(D, sizeof(float));
    st->last_hidden = (float *)calloc(D, sizeof(float));
    if (cfg->ball_hops > 0u) {
        const size_t w = (cfg->ball_hop_window > 0u) ? (size_t)cfg->ball_hop_window : 1u;
        size_t cap = (size_t)cfg->ball_hops * w + 1u;
        if (cap > 4096u) cap = 4096u;
        st->hop_cap = cap;
        st->hop_ring = (float *)calloc(st->hop_cap * D, sizeof(float));
        st->hop_out  = (float *)calloc(st->hop_cap * D, sizeof(float));
        if (!st->hop_ring || !st->hop_out) { wubu_state_free(st); return -1; }
    }
    if (cfg->ssm_mask != 0u && cfg->d_model > 0u) {
        WuBuBallSsmCfg scfg;
        wubu_ball_ssm_default_cfg(&scfg, cfg->d_model);
        WuBuBallSsmState *ss = (WuBuBallSsmState *)calloc(S, sizeof(WuBuBallSsmState));
        if (!ss) { wubu_state_free(st); return -1; }
        st->ssm_states = ss;
        st->ssm_dim = cfg->d_model;
        for (size_t i = 0; i < S; i++) {
            if (wubu_ball_ssm_state_init(&ss[i], &scfg) != 0) {
                for (size_t j = 0; j < i; j++) wubu_ball_ssm_state_free(&ss[j]);
                free(ss);
                st->ssm_states = NULL;
                wubu_state_free(st);
                return -1;
            }
        }
    }
    if (cfg->n_loops > 1u && cfg->loop_attn_res != 0u) {
        uint32_t Kc = effective_loops(cfg);
        st->loop_out = (float *)calloc((size_t)Kc * D, sizeof(float));
    }
    if (cfg->loxorel != 0u) {
        size_t cap = (cfg->ctx_len > 0u) ? (size_t)cfg->ctx_len : 1u;
        if (cap > 4096u) cap = 4096u;
        st->loxo_cap = (uint32_t)cap;
        st->loxo_ring = (float *)calloc(S * cap * D, sizeof(float));
        st->loxo_count = (uint32_t *)calloc(S, sizeof(uint32_t));
    }
    if (cfg->ssm_mask != 0u) {
        st->ssm_tangent = (double *)calloc(S * D, sizeof(double));
        if (!st->ssm_tangent) { wubu_state_free(st); return -1; }
    }
    if (!st->h_state || !st->conv_state || !st->scratch || !st->loop_prev || !st->last_hidden ||
        (cfg->n_loops > 1u && cfg->loop_attn_res != 0u && !st->loop_out) ||
        (delta_on && !st->delta_state) ||
        (cfg->loxorel != 0u && (!st->loxo_ring || !st->loxo_count))) {
        wubu_state_free(st);
        return -1;
    }
    if (cfg->attn_window > 0u) {
        WuBuBallAttnCfg acfg;
        fill_attn_cfg(&acfg, cfg);
        st->attn_slots = (WuBuBallAttnSlotState *)calloc(S, sizeof(*st->attn_slots));
        if (!st->attn_slots) {
            wubu_state_free(st);
            return -1;
        }
        for (size_t i = 0; i < S; i++) {
            if (wubu_ball_attn_slot_init(&st->attn_slots[i], &acfg) != 0) {
                for (size_t j = 0; j < i; j++) wubu_ball_attn_slot_free(&st->attn_slots[j]);
                free(st->attn_slots);
                st->attn_slots = NULL;
                wubu_state_free(st);
                return -1;
            }
        }
    }
    if (cfg->attn_window > 0u && cfg->mla_rank > 0u) {
        WuBuMlaAttnCfg mc = fill_mla_cfg(cfg);
        st->mla_slots = (WuBuMlaSlotState *)calloc(S, sizeof(*st->mla_slots));
        if (!st->mla_slots) { wubu_state_free(st); return -1; }
        for (size_t i = 0; i < S; i++) {
            if (wubu_mla_attn_slot_init(&st->mla_slots[i], &mc) != 0) {
                for (size_t j = 0; j < i; j++) wubu_mla_attn_slot_free(&st->mla_slots[j]);
                free(st->mla_slots);
                st->mla_slots = NULL;
                wubu_state_free(st);
                return -1;
            }
        }
    }
    if (wubu_patch_enabled(cfg)) {
        const size_t P = wubu_effective_patch_bytes(cfg);
        st->patch_ctx      = (float *)calloc(D, sizeof(float));
        st->patch_sum      = (float *)calloc(D, sizeof(float));
        st->patch_work     = (float *)calloc(8u * D, sizeof(float));
        st->patch_enc_work = (double *)calloc((4u * P + 12u) * D, sizeof(double));
        st->patch_bytes    = (uint8_t *)calloc(P, sizeof(uint8_t));
        st->patch_len      = 0u;
        if (cfg->patch_local_rec != 0u) {
            st->patch_conv_state = (float *)calloc((WUBU_MODEL_CONV_K - 1u) * D, sizeof(float));
            st->patch_rec_state  = (float *)calloc(D, sizeof(float));
            if (!st->patch_conv_state || !st->patch_rec_state) {
                wubu_state_free(st);
                return -1;
            }
        }
        if (!st->patch_ctx || !st->patch_sum || !st->patch_work || !st->patch_enc_work || !st->patch_bytes) {
            wubu_state_free(st);
            return -1;
        }
    }
    return 0;
}

void wubu_state_reset(WuBuState *st)
{
    if (!st) return;
    size_t slots = st->n_state_slots ? st->n_state_slots : (size_t)st->cfg.n_layers;
    st->pos = 0u;
    if (st->h_state) {
        memset(st->h_state, 0, slots * (size_t)st->cfg.d_model * sizeof(float));
    }
    if (st->conv_state) {
        memset(st->conv_state, 0, slots * (WUBU_MODEL_CONV_K - 1u) * (size_t)st->cfg.d_model * sizeof(float));
    }
    if (st->delta_state && st->cfg.delta_mem != 0u) {
        const size_t R = effective_delta_rank(&st->cfg);
        memset(st->delta_state, 0, slots * (size_t)st->cfg.n_heads * R * R * sizeof(float));
    }
    if (st->delta_slow_state && st->cfg.delta_mem != 0u) {
        const size_t R = effective_delta_rank(&st->cfg);
        memset(st->delta_slow_state, 0, slots * (size_t)st->cfg.n_heads * R * R * sizeof(float));
    }
    if (st->attn_slots && st->cfg.attn_window > 0u) {
        WuBuBallAttnCfg acfg;
        fill_attn_cfg(&acfg, &st->cfg);
        for (size_t i = 0; i < st->n_state_slots; i++) {
            wubu_ball_attn_slot_reset(&st->attn_slots[i], &acfg);
        }
    }
    if (st->mla_slots) {
        for (size_t i = 0; i < st->n_state_slots; i++) wubu_mla_attn_slot_reset(&st->mla_slots[i]);
    }
    if (st->patch_ctx) memset(st->patch_ctx, 0, (size_t)st->cfg.d_model * sizeof(float));
    if (st->patch_sum) memset(st->patch_sum, 0, (size_t)st->cfg.d_model * sizeof(float));
    if (st->patch_conv_state) memset(st->patch_conv_state, 0, (WUBU_MODEL_CONV_K - 1u) * (size_t)st->cfg.d_model * sizeof(float));
    if (st->patch_rec_state)  memset(st->patch_rec_state,  0, (size_t)st->cfg.d_model * sizeof(float));
    if (st->loop_prev) memset(st->loop_prev, 0, (size_t)st->cfg.d_model * sizeof(float));
    if (st->loop_out && st->cfg.n_loops > 1u) {
        memset(st->loop_out, 0, (size_t)effective_loops(&st->cfg) * (size_t)st->cfg.d_model * sizeof(float));
    }
    if (st->last_hidden) memset(st->last_hidden, 0, (size_t)st->cfg.d_model * sizeof(float));
    if (st->loxo_ring) {
        size_t slots = st->n_state_slots ? st->n_state_slots : (size_t)st->cfg.n_layers;
        memset(st->loxo_ring, 0, slots * (size_t)st->loxo_cap * (size_t)st->cfg.d_model * sizeof(float));
    }
    if (st->loxo_count) {
        size_t slots = st->n_state_slots ? st->n_state_slots : (size_t)st->cfg.n_layers;
        memset(st->loxo_count, 0, slots * sizeof(uint32_t));
    }
    if (st->ssm_tangent) {
        size_t slots = st->n_state_slots ? st->n_state_slots : (size_t)st->cfg.n_layers;
        memset(st->ssm_tangent, 0, slots * (size_t)st->cfg.d_model * sizeof(double));
    }
    st->hop_len = 0u;
    if (st->hop_ring)
        memset(st->hop_ring, 0, (size_t)st->hop_cap * (size_t)st->cfg.d_model * sizeof(float));
    st->prev_tok = 0u;
    st->ngram_hist_len = 0u;
    memset(st->ngram_hist, 0, sizeof(st->ngram_hist));
    st->hop_len = 0u;
    if (st->ssm_states && st->ssm_dim > 0u) {
        WuBuBallSsmCfg scfg;
        wubu_ball_ssm_default_cfg(&scfg, st->ssm_dim);
        WuBuBallSsmState *ss = (WuBuBallSsmState *)st->ssm_states;
        size_t slots = st->n_state_slots ? st->n_state_slots : (size_t)st->cfg.n_layers;
        for (size_t i = 0; i < slots; i++) wubu_ball_ssm_state_reset(&ss[i], &scfg);
    }
    st->patch_len = 0u;
}

void wubu_state_free(WuBuState *st)
{
    if (!st) return;
    if (st->attn_slots) {
        for (size_t i = 0; i < st->n_state_slots; i++) {
            wubu_ball_attn_slot_free(&st->attn_slots[i]);
        }
        free(st->attn_slots);
        st->attn_slots = NULL;
    }
    if (st->mla_slots) {
        for (size_t i = 0; i < st->n_state_slots; i++) {
            wubu_mla_attn_slot_free(&st->mla_slots[i]);
        }
        free(st->mla_slots);
        st->mla_slots = NULL;
    }
    free(st->h_state);
    free(st->conv_state);
    free(st->delta_state);
    free(st->delta_slow_state);
    free(st->scratch);
    free(st->patch_ctx);
    free(st->patch_sum);
    free(st->patch_work);
    free(st->patch_enc_work);
    free(st->patch_bytes);
    free(st->patch_conv_state);
    free(st->patch_rec_state);
    free(st->loop_out);
    free(st->loop_prev);
    free(st->last_hidden);
    free(st->hop_ring);
    free(st->hop_out);
    if (st->ssm_states) {
        WuBuBallSsmState *ss = (WuBuBallSsmState *)st->ssm_states;
        size_t slots = st->n_state_slots ? st->n_state_slots : (size_t)st->cfg.n_layers;
        for (size_t i = 0; i < slots; i++) wubu_ball_ssm_state_free(&ss[i]);
        free(ss);
        st->ssm_states = NULL;
    }
    free(st->loxo_ring);
    free(st->loxo_count);
    free(st->ssm_tangent);
    if (st->shell_router) {
        wubu_ball_linsep_free(st->shell_router);
        free(st->shell_router);
        st->shell_router = NULL;
    }
    memset(st, 0, sizeof(*st));
}

int wubu_state_install_shell_router(WuBuState *st, const WuBuBallLinsep *bl)
{
    if (!st || !bl || bl->dim == 0u || bl->n_classes == 0u) return -1;
    WuBuBallLinsep *copy = (WuBuBallLinsep *)calloc(1, sizeof(*copy));
    if (!copy) return -1;
    if (wubu_ball_linsep_init(copy, bl->dim, bl->c, bl->n_features,
                              bl->n_classes, NULL) != 0) {
        free(copy);
        return -1;
    }
    for (size_t c = 0u; c < bl->n_classes; ++c) {
        copy->bias[c] = bl->bias[c];
        for (size_t k = 0u; k < bl->n_features; ++k) {
            copy->weights[c * bl->n_features + k] =
                bl->weights[c * bl->n_features + k];
        }
    }
    memcpy(copy->seed, bl->seed, sizeof(copy->seed));
    if (st->shell_router) {
        wubu_ball_linsep_free(st->shell_router);
        free(st->shell_router);
    }
    st->shell_router = copy;
    return 0;
}

/* Serialize / deserialize recurrent WuBuState for long-context session resume (W2500-1283). */
int wubu_state_save(const WuBuState *st, const char *path)
{
    if (!st || !path) return -1;
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;

    const char magic[8] = "WUBUSTAT";
    uint64_t header[8];
    const size_t D = st->cfg.d_model;
    const size_t H = st->cfg.n_heads;
    const size_t R = effective_delta_rank(&st->cfg);
    header[0] = (uint64_t)st->n_state_slots;
    header[1] = (uint64_t)D;
    header[2] = (uint64_t)H;
    header[3] = (uint64_t)R;
    header[4] = (uint64_t)st->pos;
    header[5] = st->delta_state ? 1u : 0u;
    header[6] = st->delta_slow_state ? 1u : 0u;
    header[7] = (uint64_t)WUBU_MODEL_CONV_K;

    bool ok = (fwrite(magic, 1, 8, fp) == 8u) &&
              (fwrite(header, sizeof(uint64_t), 8, fp) == 8u);
    size_t h_n = st->n_state_slots * D;
    size_t c_n = st->n_state_slots * (WUBU_MODEL_CONV_K - 1u) * D;
    if (ok && st->h_state)    ok = (fwrite(st->h_state, sizeof(float), h_n, fp) == h_n);
    if (ok && st->conv_state) ok = (fwrite(st->conv_state, sizeof(float), c_n, fp) == c_n);
    if (ok && st->delta_state) {
        size_t d_n = st->n_state_slots * H * R * R;
        ok = (fwrite(st->delta_state, sizeof(float), d_n, fp) == d_n);
    }
    if (ok && st->delta_slow_state) {
        size_t d_n = st->n_state_slots * H * R * R;
        ok = (fwrite(st->delta_slow_state, sizeof(float), d_n, fp) == d_n);
    }
    fclose(fp);
    return ok ? 0 : -1;
}

int wubu_state_load(WuBuState *st, const char *path)
{
    if (!st || !path) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;

    char magic[8];
    uint64_t header[8];
    if (fread(magic, 1, 8, fp) != 8u || memcmp(magic, "WUBUSTAT", 8u) != 0 ||
        fread(header, sizeof(uint64_t), 8, fp) != 8u) {
        fclose(fp);
        return -1;
    }
    const size_t D = st->cfg.d_model;
    const size_t H = st->cfg.n_heads;
    const size_t R = effective_delta_rank(&st->cfg);
    if (header[0] != (uint64_t)st->n_state_slots || header[1] != (uint64_t)D ||
        header[2] != (uint64_t)H || header[3] != (uint64_t)R ||
        header[7] != (uint64_t)WUBU_MODEL_CONV_K) {
        fclose(fp);
        return -1;
    }
    st->pos = (size_t)header[4];
    size_t h_n = st->n_state_slots * D;
    size_t c_n = st->n_state_slots * (WUBU_MODEL_CONV_K - 1u) * D;
    bool ok = true;
    if (ok && st->h_state)    ok = (fread(st->h_state, sizeof(float), h_n, fp) == h_n);
    if (ok && st->conv_state) ok = (fread(st->conv_state, sizeof(float), c_n, fp) == c_n);
    if (ok && header[5] != 0u && st->delta_state) {
        size_t d_n = st->n_state_slots * H * R * R;
        ok = (fread(st->delta_state, sizeof(float), d_n, fp) == d_n);
    }
    if (ok && header[6] != 0u && st->delta_slow_state) {
        size_t d_n = st->n_state_slots * H * R * R;
        ok = (fread(st->delta_slow_state, sizeof(float), d_n, fp) == d_n);
    }
    fclose(fp);
    return ok ? 0 : -1;
}

/* Cross-chunk recurrent state carryover evaluation (W2500-1284). */
int wubu_eval_bytes_carry(const WuBuModel *m,
                          const uint8_t *data,
                          size_t data_len,
                          size_t max_tokens,
                          WuBuEvalStats *out)
{
    if (!m || !data || data_len < 2u || !out) return -1;
    WuBuState st;
    if (wubu_state_init(&st, &m->cfg) != 0) return -1;

    size_t n_tok = data_len - 1u;
    if (max_tokens > 0u && n_tok > max_tokens) n_tok = max_tokens;

    const double t0 = now_sec();
    double loss_sum = 0.0;
    float logits[WUBU_MODEL_MAX_VOCAB];
    for (size_t i = 0; i < n_tok; i++) {
        wubu_step_token(m, &st, data[i], logits);
        float mx = logits[0];
        for (size_t v = 1; v < WUBU_MODEL_VOCAB; v++) {
            if (logits[v] > mx) mx = logits[v];
        }
        double sum_exp = 0.0;
        for (size_t v = 0; v < WUBU_MODEL_VOCAB; v++) {
            sum_exp += exp((double)(logits[v] - mx));
        }
        double log_prob = (double)(logits[data[i + 1u]] - mx) - log(sum_exp);
        loss_sum += -log_prob;
    }
    const double el = now_sec() - t0;
    wubu_state_free(&st);

    memset(out, 0, sizeof(*out));
    out->loss = loss_sum / (double)n_tok;
    out->bpc  = out->loss / log(2.0);
    out->ppl  = exp(out->loss);
    out->tokens_evaluated = n_tok;
    out->eval_tok_per_sec = (el > 1e-6) ? ((double)n_tok / el) : 0.0;
    return 0;
}

/* Needle-in-haystack retrieval eval harness (W2500-1491). */
int wubu_eval_needle_retrieval(const WuBuModel *m,
                               const char *needle,
                               size_t haystack_len,
                               double *out_needle_bpc,
                               double *out_cold_bpc)
{
    if (!m || !needle || strlen(needle) < 4u) return -1;
    const size_t nlen = strlen(needle);
    const size_t pref = nlen / 2u;
    static const char k_filler[] = "The quick brown fox jumps over the lazy dog. ";
    const size_t flen = sizeof(k_filler) - 1u;

    WuBuState st;
    if (wubu_state_init(&st, &m->cfg) != 0) return -1;
    float logits[WUBU_MODEL_MAX_VOCAB];

    double cold_loss = 0.0;
    for (size_t i = 0; i + 1u < nlen; i++) {
        wubu_step_token(m, &st, (uint8_t)needle[i], logits);
        if (i + 1u >= pref) {
            float mx = logits[0];
            for (size_t v = 1; v < WUBU_MODEL_VOCAB; v++) if (logits[v] > mx) mx = logits[v];
            double se = 0.0;
            for (size_t v = 0; v < WUBU_MODEL_VOCAB; v++) se += exp((double)(logits[v] - mx));
            cold_loss += -((double)(logits[(uint8_t)needle[i + 1u]] - mx) - log(se));
        }
    }

    wubu_state_reset(&st);
    for (size_t i = 0; i < nlen; i++) {
        wubu_step_token(m, &st, (uint8_t)needle[i], logits);
    }
    for (size_t i = 0; i < haystack_len; i++) {
        wubu_step_token(m, &st, (uint8_t)k_filler[i % flen], logits);
    }
    double ctx_loss = 0.0;
    for (size_t i = 0; i + 1u < nlen; i++) {
        wubu_step_token(m, &st, (uint8_t)needle[i], logits);
        if (i + 1u >= pref) {
            float mx = logits[0];
            for (size_t v = 1; v < WUBU_MODEL_VOCAB; v++) if (logits[v] > mx) mx = logits[v];
            double se = 0.0;
            for (size_t v = 0; v < WUBU_MODEL_VOCAB; v++) se += exp((double)(logits[v] - mx));
            ctx_loss += -((double)(logits[(uint8_t)needle[i + 1u]] - mx) - log(se));
        }
    }
    wubu_state_free(&st);

    const size_t scored = nlen - pref;
    if (out_needle_bpc) *out_needle_bpc = (ctx_loss  / (double)scored) / log(2.0);
    if (out_cold_bpc)   *out_cold_bpc   = (cold_loss / (double)scored) / log(2.0);
    return 0;
}

#if defined(__AVX2__) && defined(__FMA__)
static inline float hsum256_ps(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}
#endif

static void matvec_f32(const float *W, const float *x, float *y, size_t rows, size_t cols)
{
#if WUBU_MODEL_USE_KERNELS
    wubu_kmatmul_f32(1u, rows, cols, x, false, W, true, y, false);
#else
    wubu_gemv_f32_simd(W, x, y, rows, cols, false);
#endif
}

/* GAP-0091: fused residual add + RMSNorm + gate/up matvec.  Reads the residual
 * stream once to form x, reuses the normalised row for both projections, and
 * clamps non-finite scale factors so extreme curvature cannot emit NaN. */
static void wubu_residual_rmsnorm_pair_matvec_f32(
    float *x, const float *delta, double delta_scale,
    const float *w_norm, float *norm_row,
    const float *w0, float *y0, const float *w1, float *y1,
    size_t rows, size_t D)
{
    if (!x || !w_norm || !norm_row || !w0 || !y0 || !w1 || !y1 || D == 0u) return;
    const double inv_D = 1.0 / (double)D;
    const double eps = 1e-5;
    double ss = 0.0;
    if (delta && isfinite(delta_scale)) {
        for (size_t j = 0; j < D; j++) {
            double xv = (double)x[j] + delta_scale * (double)delta[j];
            x[j] = (float)xv;
            ss += xv * xv;
        }
    } else {
        for (size_t j = 0; j < D; j++) {
            double xv = (double)x[j];
            ss += xv * xv;
        }
    }
    double r = isfinite(ss) ? (1.0 / sqrt(ss * inv_D + eps)) : 0.0;
    if (!isfinite(r)) r = 0.0;
    for (size_t j = 0; j < D; j++)
        norm_row[j] = (float)((double)x[j] * r * (double)w_norm[j]);
    for (size_t i = 0; i < rows; i++) {
        const float *r0 = w0 + i * D;
        const float *r1 = w1 + i * D;
        y0[i] = wubu_kdot_f32(r0, norm_row, D);
        y1[i] = wubu_kdot_f32(r1, norm_row, D);
    }
}

/* Streaming form of the causal windowed-graph multi-hop block applied at the
 * embedding boundary of the sequence path.  A bounded ring keeps the last
 * ball_hops * edge_window embeddings so token-by-token inference sees the same
 * hop window and softmax weights as wubu_multihop_forward. */
static int wubu_stream_multihop_step(const WuBuModel *m, WuBuState *st,
                                     const float *x_in, float *out)
{
    if (!m || !st || !x_in || !out) return -1;
    const size_t D = (size_t)m->cfg.d_model;
    if (D == 0u) return -1;
    if (m->cfg.ball_hops == 0u) {
        memcpy(out, x_in, D * sizeof(float));
        return 0;
    }
    if (!st->hop_ring || st->hop_cap == 0u) return -1;
    const uint32_t cap = st->hop_cap;
    uint32_t have = st->hop_len;
    if (have < cap) have += 1u;
    memmove(st->hop_ring + D, st->hop_ring,
            (size_t)(have - 1u) * D * sizeof(float));
    memcpy(st->hop_ring, x_in, D * sizeof(float));
    st->hop_len = have;

    const uint32_t ew = (m->cfg.ball_hop_window > 0u) ? m->cfg.ball_hop_window : 1u;
    const double tau = (m->cfg.ball_hop_tau > 0.0f) ? (double)m->cfg.ball_hop_tau : 1.0;
    const double geo = (m->cfg.ball_hop_geo >= 0.0f) ? (double)m->cfg.ball_hop_geo : 0.0;
    double *p = (double *)malloc((size_t)have * sizeof(double));
    double *sc = (double *)malloc((size_t)have * sizeof(double));
    double *y = (double *)malloc(D * sizeof(double));
    if (!p || !sc || !y) { free(p); free(sc); free(y); return -1; }

    double mx = -INFINITY;
    for (uint32_t k = 0u; k < have; k++) {
        const float *xj = st->hop_ring + (size_t)k * D;
        double diff2 = 0.0;
        for (size_t d = 0u; d < D; d++) {
            double delta = (double)x_in[d] - (double)xj[d];
            diff2 += delta * delta;
        }
        double hop = (k == 0u) ? 0.0 : (double)((k + ew - 1u) / ew);
        sc[k] = -hop / tau - geo * diff2;
        if (sc[k] > mx) mx = sc[k];
    }
    double total = 0.0;
    for (uint32_t k = 0u; k < have; k++) {
        double e = exp(sc[k] - mx);
        p[k] = isfinite(e) ? e : 0.0;
        total += p[k];
    }
    if (!(total > 0.0) || !isfinite(total)) {
        for (uint32_t k = 0u; k < have; k++) p[k] = 0.0;
        p[0] = 1.0;
    } else {
        for (uint32_t k = 0u; k < have; k++) p[k] /= total;
    }
    for (size_t d = 0u; d < D; d++) {
        double acc = 0.0;
        for (uint32_t k = 0u; k < have; k++)
            acc += p[k] * (double)st->hop_ring[(size_t)k * D + d];
        y[d] = acc;
    }
    const double ball_limit = wubu_ball_norm_limit(&m->cfg);
    if (ball_limit > 0.0) {
        double r2 = 0.0;
        for (size_t d = 0u; d < D; d++) r2 += y[d] * y[d];
        double r = sqrt(r2);
        if (r > ball_limit) {
            double s = (0.999 * ball_limit) / r;
            for (size_t d = 0u; d < D; d++) y[d] *= s;
        }
    }
    bool finite = true;
    for (size_t d = 0u; d < D; d++) {
        if (!isfinite(y[d])) finite = false;
        out[d] = (float)y[d];
    }
    free(p); free(sc); free(y);
    return finite ? 0 : -1;
}

/* The streaming Loxo-Rel ring starts at ctx_len entries and grows on demand
 * (bounded by the same 4096-entry ceiling as the initial allocation) so a
 * token-by-token pass over a sequence longer than ctx_len still sees the full
 * causal history that wubu_loxorel_sequence_forward attends over. */
static int wubu_loxo_ring_grow(WuBuState *st, size_t need)
{
    if (!st || !st->loxo_ring || need <= (size_t)st->loxo_cap) return 0;
    const size_t D = (size_t)st->cfg.d_model;
    if (D == 0u) return -1;
    size_t slots = st->n_state_slots ? st->n_state_slots : (size_t)st->cfg.n_layers;
    size_t oldcap = (size_t)st->loxo_cap;
    size_t newcap = oldcap ? oldcap : 1u;
    while (newcap < need && newcap < 4096u) newcap *= 2u;
    if (newcap > 4096u) newcap = 4096u;
    if (newcap <= oldcap) return 0;
    float *grown = (float *)calloc(slots * newcap * D, sizeof(float));
    if (!grown) return -1;
    for (size_t i = 0u; i < slots; i++) {
        size_t cnt = (size_t)st->loxo_count[i];
        if (cnt > oldcap) cnt = oldcap;
        if (cnt > newcap) cnt = newcap;
        memcpy(grown + i * newcap * D,
               st->loxo_ring + i * oldcap * D,
               cnt * D * sizeof(float));
    }
    free(st->loxo_ring);
    st->loxo_ring = grown;
    st->loxo_cap = (uint32_t)newcap;
    return 0;
}

static void outer_layer_stack_forward(const WuBuModel *m, WuBuState *st,
                                      const uint32_t *phys_layer, const uint8_t *do_inject,
                                      size_t S, size_t prelude_slot, size_t mid_step,
                                      const float *x_init, const float *emb_loop)
{
    const size_t D  = m->cfg.d_model;
    const size_t H  = m->cfg.n_heads;
    const size_t DH = D / H;
    const size_t F  = m->cfg.d_ff;
    const bool   euc = (m->cfg.euclidean_mode != 0u);
    const uint32_t L32 = m->cfg.n_layers;
    const uint32_t Kloop = effective_loops(&m->cfg);
    const bool loop_res_on = (Kloop > 1u && m->cfg.loop_attn_res != 0u && st->loop_out != NULL);
    const bool loop_exp_on = (Kloop > 1u && m->cfg.loop_exp_inject != 0u && !euc);
    const bool loop_emb_on = (Kloop > 1u && m->cfg.loop_emb_inject != 0.0f && emb_loop != NULL);
    const bool gyro_clip_on = (m->cfg.gyro_norm_clip > 0.0f && m->cfg.gyro_norm_clip < 0.999f);
    const bool readout_exp_on = (m->cfg.conf_readout_exp != 0.0f);
    const double loop_early_eps = (double)m->cfg.loop_early_eps;
    const size_t curv_r_off = wubu_curv_router_layer_offset(m);
    float xn1_router_buf[D];

    float *x         = st->scratch;
    float *xn        = x  + D;
    float *xc        = xn + D;
    float *u         = xc + D;
    float *a         = u  + D;
    float *gate      = a  + D;
    float *up        = gate + F;
    float *x_prelude = up + F;
    float *x_mid     = x_prelude + D;
    const bool   delta_on = (m->cfg.delta_mem != 0u && st->delta_state != NULL);
    const size_t R  = delta_on ? effective_delta_rank(&m->cfg) : 0u;
    const size_t DR = H * R;
    const double inv_dh = 1.0 / (double)DH;
    float *d_o       = x_mid + D;
    WuBuLoxoRelCfg lcfg;
    const bool loxo_on = (m->cfg.loxorel != 0u && m->loxo_gamma != NULL &&
                          st->loxo_ring != NULL && st->loxo_count != NULL &&
                          st->loxo_cap > 0u);
    if (loxo_on) {
        lcfg.n_heads = (uint32_t)H;
        lcfg.d_head  = (uint32_t)DH;
        lcfg.eps_rel = (double)m->cfg.loxorel_eps;
        lcfg.gamma   = m->loxo_gamma;
        lcfg.eta     = m->loxo_eta;
        lcfg.omega   = m->loxo_omega;
    }
    const double loxo_beta = loxo_on ? ((double)m->cfg.loxorel_beta / sqrt((double)DH)) : 0.0;
    float *loxo_step = loxo_on ? (d_o + DR) : NULL;
    float v0_step[D];
    if (m->cfg.value_res != 0u) memset(v0_step, 0, D * sizeof(float));

    memcpy(x, x_init, D * sizeof(float));
    if (prelude_slot == 0u) memcpy(x_prelude, x, D * sizeof(float));

    uint8_t early_done = 0u;
    uint32_t loops_done = 0u;

    for (size_t s = 0; s < S; s++) {
        int loop_k = 0, is_core = 0, is_loop_end = 0, is_prelude = 0, is_coda = 0;
        wubu_loop_slot_info(L32, Kloop, S, s, m->cfg.loop_all_layers,
                            &loop_k, &is_core, &is_loop_end, &is_prelude, &is_coda);
        (void)is_prelude;
        if (early_done && is_core) continue;
        const double loop_scale = (is_core && m->cfg.loop_curv_exp != 0.0f)
                                ? wubu_loop_curv_scale(&m->cfg, loop_k) : 1.0;
        const size_t l = (size_t)phys_layer[s];
        const size_t p = wubu_phys_layer(&m->cfg, l);
        const bool layer_ssm = wubu_layer_is_ssm(&m->cfg, l);
        const float *lp = m->params + m->off_layers + p * m->layer_stride;
        const float *ln1     = lp + m->lo_ln1;
        const float *conv_w  = lp + m->lo_conv_w;
        const float *conv_b  = lp + m->lo_conv_b;
        const float *w_in    = lp + m->lo_w_in;
        const float *w_decay = lp + m->lo_w_decay;
        const float *b_decay = lp + m->lo_b_decay;
        const float *w_out   = lp + m->lo_w_out;
        const double c       = wubu_bounded_curvature(&m->cfg,
            curvature_from_alpha_layer(&m->cfg, wubu_alpha_eff_layer(m, p), (uint32_t)l) * loop_scale,
            (uint32_t)l);
        const float *ln2     = lp + m->lo_ln2;
        const float *w_gate  = lp + m->lo_w_gate;
        const float *w_up    = lp + m->lo_w_up;
        const float *w_down  = lp + m->lo_w_down;
        float *hl            = st->h_state + s * D;
        float *cs            = st->conv_state + s * (WUBU_MODEL_CONV_K - 1u) * D;

        if (loop_res_on && is_coda) {
            uint32_t Kc = loops_done ? loops_done : Kloop;
            if (Kc > Kloop) Kc = Kloop;
            const float *lw = m->params + m->off_loop_res_w;
            double maxw = -1e30, sw = 0.0, pk[WUBU_MODEL_MAX_LOOPS];
            for (uint32_t k = 0; k < Kc; k++) if ((double)lw[k] > maxw) maxw = (double)lw[k];
            for (uint32_t k = 0; k < Kc; k++) { pk[k] = exp((double)lw[k] - maxw); sw += pk[k]; }
            for (uint32_t k = 0; k < Kc; k++) pk[k] /= sw;
            for (size_t j = 0; j < D; j++) {
                double acc = 0.0;
                for (uint32_t k = 0; k < Kc; k++) acc += pk[k] * (double)st->loop_out[(size_t)k * D + j];
                x[j] = (float)acc;
            }
        }

        if (do_inject[s]) {
            const double la = (double)m->cfg.loop_alpha;
            if (m->cfg.huginn != 0u) {
                const double gm = (double)m->cfg.huginn_gamma_m;
                const double lanca = (double)m->cfg.huginn_lambda_anc;
                const double ga = (double)m->cfg.huginn_gamma_a;
                const double bangle = (m->cfg.huginn_bridge != 0u && loop_k >= 1)
                                          ? (double)m->cfg.huginn_bridge_angle : 0.0;
                float hz[D];
                if (wubu_huginn_inject_fwd(gm, lanca, ga, bangle, x, x_prelude,
                                           1u, (uint32_t)H, (uint32_t)DH, hz) != 0)
                    memset(hz, 0, sizeof(hz));
                for (size_t j = 0; j < D; j++) xn[j] = hz[j];
                if (loop_emb_on) {
                    for (size_t j = 0; j < D; j++)
                        xn[j] += (float)((double)m->cfg.loop_emb_inject * (double)emb_loop[j]);
                }
            } else if (loop_exp_on) {
                const size_t p0 = wubu_phys_layer(&m->cfg, 0);
                const double c0 = wubu_curvature_from_alpha(&m->cfg, wubu_alpha_eff_layer(m, p0), 0u);
                for (size_t h = 0; h < H; h++) {
                    const size_t base = h * DH;
                    double hv[DH], xb[DH], yb[DH], dl[DH], res[DH];
                    for (size_t j = 0; j < DH; j++) {
                        hv[j] = 0.5 * (double)x[base + j];
                        dl[j] = la * (double)x_prelude[base + j];
                        if (loop_emb_on) dl[j] += (double)m->cfg.loop_emb_inject * (double)emb_loop[base + j];
                    }
                    wubu_exp_map_zero(c0, hv, xb, DH);
                    wubu_exp_map_x(c0, xb, dl, yb, DH);
                    wubu_log_map_zero(c0, yb, res, DH);
                    for (size_t j = 0; j < DH; j++) xn[base + j] = (float)res[j];
                }
            } else if (m->cfg.orth_inject != 0u) {
                double dot = 0.0, hn2 = 1e-6;
                for (size_t j = 0; j < D; j++) {
                    dot += (double)x_prelude[j] * (double)x[j];
                    hn2 += (double)x[j] * (double)x[j];
                }
                double proj = dot / hn2;
                for (size_t j = 0; j < D; j++) {
                    xn[j] = (float)((double)x[j] + la * ((double)x_prelude[j] - proj * (double)x[j]));
                }
                if (loop_emb_on) {
                    for (size_t j = 0; j < D; j++) xn[j] += (float)((double)m->cfg.loop_emb_inject * (double)emb_loop[j]);
                }
            } else {
                for (size_t j = 0; j < D; j++) {
                    xn[j] = x[j] + m->cfg.loop_alpha * x_prelude[j];
                    if (loop_emb_on) xn[j] += m->cfg.loop_emb_inject * emb_loop[j];
                }
            }
            rmsnorm_unit_fwd(xn, x, NULL, 1u, D);
        }
        if (m->cfg.hyp_rmsnorm != 0u)
            hyp_rmsnorm_fwd(x, ln1, xn, NULL, 1, D, c, wubu_ball_norm_limit(&m->cfg),
                            m->cfg.fastpath);
        else
            rmsnorm_fwd(x, ln1, xn, NULL, 1, D, m->cfg.fastpath);
        if (curv_r_off != SIZE_MAX)
            memcpy(xn1_router_buf, xn, D * sizeof(float));
        for (size_t j = 0; j < D; j++) {
            const float *wj = conv_w + j * WUBU_MODEL_CONV_K;
            double z = (double)conv_b[j]
                     + (double)wj[0] * (double)xn[j]
                     + (double)wj[1] * (double)cs[0 * D + j]
                     + (double)wj[2] * (double)cs[1 * D + j]
                     + (double)wj[3] * (double)cs[2 * D + j];
            xc[j] = (float)((double)xn[j] + z * sigmoid_d(z));
            cs[2 * D + j] = cs[1 * D + j];
            cs[1 * D + j] = cs[0 * D + j];
            cs[0 * D + j] = xn[j];
        }
        if (delta_on) {
            const float *wk = lp + m->lo_delta_wk;
            const float *wq = lp + m->lo_delta_wq;
            const float *wv = lp + m->lo_delta_wv;
            const float *wa = lp + m->lo_delta_wa;
            const float *ba = lp + m->lo_delta_ba;
            const float *wb = lp + m->lo_delta_wb;
            const float *bb = lp + m->lo_delta_bb;
            for (size_t h = 0; h < H; h++) {
                float *Sstate = st->delta_state + (s * H + h) * R * R;
                float *Sslow  = st->delta_slow_state ? (st->delta_slow_state + (s * H + h) * R * R) : NULL;
                delta_head_step(wk + (h * R) * D, wq + (h * R) * D, wv + (h * R) * D,
                                wa + h * D, (double)ba[h], wb + h * D, (double)bb[h],
                                xc, D, R, m->cfg.delta_state_clip,
                                m->cfg.delta_slow_decay, m->cfg.delta_slow_mix, m->cfg.delta_surprise_gate,
                                Sstate, Sstate, Sslow,
                                d_o + h * R, NULL, NULL, NULL, NULL, NULL);
            }
        }
        matvec_f32(w_in,    xc, u, D, D);
        if (loxo_on) {
            size_t cap = (size_t)st->loxo_cap;
            size_t cnt = (size_t)st->loxo_count[s];
            if (cnt >= cap && cap < 4096u) {
                (void)wubu_loxo_ring_grow(st, cap + 1u);
                cap = (size_t)st->loxo_cap;
            }
            float *ring = st->loxo_ring + s * cap * D;
            if (cnt >= cap) {
                memmove(ring, ring + D, (cap - 1u) * D * sizeof(float));
                cnt = cap - 1u;
            }
            memcpy(ring + cnt * D, u, D * sizeof(float));
            cnt++;
            st->loxo_count[s] = (uint32_t)cnt;
            if (wubu_loxorel_step_forward(&lcfg, loxo_beta, ring, cnt, H, DH, loxo_step) == 0)
                memcpy(u, loxo_step, D * sizeof(float));
        } else {
            layer_rope_fwd(m, c, u, 1u, H, DH, st->pos);
        }
        matvec_f32(w_decay, xc, a, D, D);

        if (euc) {
            for (size_t j = 0; j < D; j++) {
                double aj = sigmoid_d((double)a[j] + (double)b_decay[j]);
                double zj = aj * (double)hl[j] + (1.0 - aj) * (double)u[j];
                hl[j] = (float)tanh(zj);
            }
        } else {
            const double tangent_beta = (m->cfg.adaptive_tangent_beta != 0u)
                ? (0.05 + 1.95 * sigmoid_d((double)lp[m->lo_tangent_beta_raw]))
                : (double)m->cfg.tangent_beta;
            for (size_t h = 0; h < H; h++) {
                const bool euc_head = (m->cfg.product_head_split > 0u && h < (size_t)m->cfg.product_head_split);
                const double c_h = euc_head ? (double)m->cfg.product_euc_curv : ((m->cfg.per_head_curv != 0u)
                    ? wubu_bounded_curvature(&m->cfg,
                        curvature_from_alpha_layer(&m->cfg, wubu_alpha_eff_head(m, p, h), (uint32_t)l) * loop_scale,
                        (uint32_t)l)
                    : c);
                const double sqrt_c_h = sqrt(c_h);
                const size_t base = h * DH;
#if WUBU_MODEL_USE_KERNELS
                float p_vec[DH], w_vec[DH], q_vec[DH], h_vec[DH];
#else
                double p_vec[DH], w_vec[DH], q_vec[DH], h_vec[DH];
#endif
                double r_sum = 0.0, pn2 = 0.0, u_n2 = 0.0;
                for (size_t j = 0; j < DH; j++) {
                    double aj = sigmoid_d((double)a[base + j] + (double)b_decay[base + j]);
                    double uj = (double)u[base + j];
                    r_sum += aj;
                    u_n2  += uj * uj;
                    double pv = (double)hl[base + j];
                    pn2 += pv * pv;
                }
                double r = r_sum * inv_dh;
                if (m->cfg.llb != 0u && !euc_head) {
                    double x0_llb[DH], x1_llb[DH], f_llb[DH];
                    double x2_llb[DH], read_llb[DH];
                    WuBuLlbParams lp_llb;
                    wubu_llb_params_from_cfg(&m->cfg, c_h, &lp_llb);
                    if (wubu_llb_anchor_stem(c_h, (double)m->cfg.llb_stem_r0,
                                             (double)m->cfg.llb_q_max, x0_llb, DH) == 0) {
                        const double inv_us_llb =
                            1.0 / sqrt(1.0 + c_h * tangent_beta * u_n2);
                        for (size_t j = 0; j < DH; j++) {
                            x1_llb[j] = (double)hl[base + j];
                            f_llb[j] = (1.0 - r) * (double)u[base + j] * inv_us_llb;
                        }
                        if (wubu_llb_step_forward(&lp_llb, x0_llb, x1_llb, f_llb,
                                                  x2_llb, read_llb, DH) == 0) {
                            for (size_t j = 0; j < DH; j++)
                                hl[base + j] = (float)x2_llb[j];
                            continue;
                        }
                    }
                }
                if (pn2 > 0.0) {
                    double s = sqrt_c_h * sqrt(pn2);
                    if (s > 1.0 - 1e-7) s = 1.0 - 1e-7;
                    double lam = (s >= 1e-6) ? (tanh(r * atanh(s)) / s)
                                             : (r + (r * (1.0 - r * r) / 3.0) * (s * s));
#if WUBU_MODEL_USE_KERNELS
                    for (size_t j = 0; j < DH; j++) p_vec[j] = (float)(lam * (double)hl[base + j]);
#else
                    for (size_t j = 0; j < DH; j++) p_vec[j] = lam * (double)hl[base + j];
#endif
                } else {
                    for (size_t j = 0; j < DH; j++) p_vec[j] = 0;
                }
                double inv_us = 1.0 / sqrt(1.0 + c_h * tangent_beta * u_n2);
                double one_m_r = 1.0 - r;
#if WUBU_MODEL_USE_KERNELS
                for (size_t j = 0; j < DH; j++) w_vec[j] = (float)(one_m_r * ((double)u[base + j] * inv_us));
#else
                for (size_t j = 0; j < DH; j++) w_vec[j] = one_m_r * ((double)u[base + j] * inv_us);
#endif
#if WUBU_MODEL_USE_KERNELS
                wubu_kexp_map_zero_f32((float)c_h, w_vec, q_vec, DH);
                if (gyro_clip_on) {
                    double q_d[DH], p_d[DH], u_clip[DH], h_d[DH];
                    for (size_t j = 0; j < DH; j++) {
                        q_d[j] = (double)q_vec[j];
                        p_d[j] = (double)p_vec[j];
                    }
                    wubu_gyro_norm_clip(c_h, (double)m->cfg.gyro_norm_clip, q_d, u_clip, DH);
                    wubu_mobius_add_norm2(c_h, p_d, u_clip, h_d, DH);
                    for (size_t j = 0; j < DH; j++) h_vec[j] = (float)h_d[j];
                } else {
                    (void)wubu_kmobius_add_norm2_f32((float)c_h, p_vec, q_vec, h_vec, DH);
                }
                for (size_t j = 0; j < DH; j++) hl[base + j] = h_vec[j];
#else
                fast_exp_map_zero_sc(sqrt_c_h, w_vec, q_vec, DH);
                if (gyro_clip_on) {
                    double u_clip[DH];
                    wubu_gyro_norm_clip(c_h, (double)m->cfg.gyro_norm_clip, q_vec, u_clip, DH);
                    wubu_mobius_add_norm2(c_h, p_vec, u_clip, h_vec, DH);
                } else {
                    fast_mobius_add(c_h, p_vec, q_vec, h_vec, DH);
                }
                for (size_t j = 0; j < DH; j++) hl[base + j] = (float)h_vec[j];
#endif
            }
        }

        if (euc) {
            memcpy(a, hl, D * sizeof(float));
        } else {
            for (size_t h = 0; h < H; h++) {
                const bool euc_head = (m->cfg.product_head_split > 0u &&
                                       h < (size_t)m->cfg.product_head_split);
                const double c_h = euc_head ? 1e-9
                    : ((m->cfg.per_head_curv != 0u)
                        ? wubu_bounded_curvature(&m->cfg,
                            curvature_from_alpha_layer(&m->cfg, wubu_alpha_eff_head(m, p, h), (uint32_t)l) * loop_scale,
                            (uint32_t)l)
                        : c);
                const size_t base = h * DH;
                if (m->cfg.llb != 0u && !euc_head) {
                    double xb[DH], yb[DH];
                    for (size_t j = 0; j < DH; j++) xb[j] = (double)hl[base + j];
                    wubu_log_map_zero(c_h, xb, yb, DH);
                    for (size_t j = 0; j < DH; j++) a[base + j] = (float)yb[j];
                    continue;
                }
                double hn2 = wubu_compact_head_ball_f32(hl + base, DH, &m->cfg, c_h);
                double f = 1.0 + c_h * hn2;
                if (readout_exp_on) {
                    double uu = 1.0 - c_h * hn2;
                    if (uu < 1e-6) uu = 1e-6;
                    f *= pow(1.0 / uu, (double)m->cfg.conf_readout_exp);
                }
                for (size_t j = 0; j < DH; j++) a[base + j] = (float)(f * (double)hl[base + j]);
            }
        }
        if (m->lo_shell_gate_w != SIZE_MAX) {
            double sw[H];
            wubu_shell_topk_weights(lp + m->lo_shell_gate_w, H, (size_t)m->cfg.shell_topk, sw);
            for (size_t h = 0; h < H; h++)
                for (size_t j = 0; j < DH; j++) a[h * DH + j] = (float)((double)a[h * DH + j] * sw[h]);
        }
        if (m->cfg.einstein_readout != 0u && !euc) {
            double hbuf[H * DH], emid[DH];
            for (size_t h = 0; h < H; h++)
                for (size_t j = 0; j < DH; j++) hbuf[h * DH + j] = (double)hl[h * DH + j];
            wubu_einstein_midpoint_heads(c, hbuf, NULL, H, DH, emid);
            for (size_t h = 0; h < H; h++)
                for (size_t j = 0; j < DH; j++) a[h * DH + j] += (float)(0.25 * emid[j]);
        }
        if (m->cfg.head_gate != 0u) {
            const float *whg = lp + m->lo_w_hgate;
            const float *bhg = lp + m->lo_b_hgate;
            for (size_t h = 0; h < H; h++) {
                const float *wr = whg + h * D;
                double acc = (double)bhg[h];
                for (size_t j = 0; j < D; j++) acc += (double)wr[j] * (double)xn[j];
                double g = sigmoid_d(acc);
                for (size_t j = 0; j < DH; j++) a[h * DH + j] = (float)((double)a[h * DH + j] * g);
            }
        }
        if (m->cfg.value_res != 0u) {
            if (s == 0u) {
                memcpy(v0_step, a, D * sizeof(float));
            } else {
                const double av = sigmoid_d((double)lp[m->lo_vres_alpha]);
                for (size_t j = 0; j < D; j++) a[j] = (float)((double)a[j] + av * (double)v0_step[j]);
            }
        }
        matvec_f32(w_out, a, u, D, D);
        if (m->cfg.res_scale != 0u) {
            const float *rssm = lp + m->lo_res_ssm;
            for (size_t j = 0; j < D; j++) x[j] += rssm[j] * u[j];
        } else {
            for (size_t j = 0; j < D; j++) x[j] += u[j];
        }
        if (delta_on) {
            const float *wo = lp + m->lo_delta_wo;
            matvec_f32(wo, d_o, u, D, DR);
            for (size_t j = 0; j < D; j++) x[j] += u[j];
        }

        const float *attn_delta = NULL;
        double attn_scale = 0.0;
        if (!layer_ssm && m->cfg.attn_window > 0u && m->cfg.mla_rank > 0u &&
            m->lo_mla_w_dkv != SIZE_MAX && st->mla_slots) {
            float  *xn_s = (float *)malloc(D * sizeof(float));
            float  *rr_s = (float *)malloc(sizeof(float));
            double *xd_s = (double *)malloc(D * sizeof(double));
            double *od_s = (double *)malloc(D * sizeof(double));
            size_t wpn = mla_pack_elems(m);
            double *wpk  = (double *)malloc(wpn * sizeof(double));
            if (xn_s && rr_s && xd_s && od_s && wpk) {
                if (m->cfg.hyp_rmsnorm != 0u)
                    hyp_rmsnorm_fwd(x, lp + m->lo_ln_attn, xn_s, rr_s, 1u, D, c,
                                    wubu_ball_norm_limit(&m->cfg), m->cfg.fastpath);
                else
                    rmsnorm_fwd(x, lp + m->lo_ln_attn, xn_s, rr_s, 1, D, m->cfg.fastpath);
                for (size_t j = 0; j < D; j++) xd_s[j] = (double)xn_s[j];
                double *wdkv = NULL, *wuk = NULL, *wuv = NULL, *wkr = NULL;
                double *wq = NULL, *wo = NULL, *lb = NULL;
                mla_pack_f32_to_f64(m, lp, wpk, &wdkv, &wuk, &wuv, &wkr, &wq, &wo, &lb);
                WuBuMlaAttnCfg mc = fill_mla_cfg(&m->cfg);
                if (wubu_mla_attn_step(&mc, &st->mla_slots[s], xd_s,
                                       wdkv, wuk, wuv, wkr, wq, wo, lb,
                                       (uint32_t)st->pos, od_s) == 0) {
                    const double amix = (m->lo_attn_mix_logit != SIZE_MAX)
                                      ? sigmoid_d((double)lp[m->lo_attn_mix_logit]) : 1.0;
                    for (size_t j = 0; j < D; j++) a[j] = (float)(amix * od_s[j]);
                    attn_delta = a;
                    attn_scale = 1.0;
                }
            }
            free(xn_s); free(rr_s); free(xd_s); free(od_s); free(wpk);
        } else if (!layer_ssm && m->cfg.attn_window > 0u && st->attn_slots) {
            WuBuBallAttnCfg acfg;
            fill_attn_cfg(&acfg, &m->cfg);
            if (m->cfg.attn_qk_norm != 0u) acfg.qk_scale = lp + m->lo_qk_scale_attn;
            if (m->lo_diff_lambda_attn != SIZE_MAX) {
                acfg.attn_diff     = 1;
                acfg.diff_lambda   = lp + m->lo_diff_lambda_attn;
                acfg.d_diff_lambda = NULL;
            }
            double abn2 = 0.0;
            if (wubu_ball_attn_step(&acfg, &st->attn_slots[s], x,
                                    lp + m->lo_ln_attn,
                                    lp + m->lo_w_q, lp + m->lo_w_k,
                                    lp + m->lo_w_v, lp + m->lo_w_o,
                                    lp + m->lo_alpha_c_attn,
                                    lp + m->lo_log_beta_attn,
                                    a, &abn2) == 0) {
                attn_delta = a;
                attn_scale = (m->lo_attn_mix_logit != SIZE_MAX)
                           ? sigmoid_d((double)lp[m->lo_attn_mix_logit]) : 1.0;
            }
        }

        if (attn_delta && isfinite(attn_scale)) {
            for (size_t j = 0; j < D; j++)
                x[j] = (float)((double)x[j] + attn_scale * (double)attn_delta[j]);
            attn_delta = NULL;
            attn_scale = 0.0;
        }
        if (wubu_layer_is_ssm(&m->cfg, l) && m->cfg.ssm_mask != 0u &&
            m->lo_ssm_contraction_w != SIZE_MAX && st->ssm_states &&
            st->ssm_dim == (uint32_t)D) {
            WuBuBallSsmState *sm_states = (WuBuBallSsmState *)st->ssm_states;
            WuBuBallSsmCfg sm_cfg;
            wubu_ssm_layer_cfg(&m->cfg, c, &sm_cfg);
            double *sm_pb = (double *)malloc(8u * D * sizeof(double));
            double *sm_x  = (double *)malloc(D * sizeof(double));
            double *sm_y  = (double *)malloc(D * sizeof(double));
            if (sm_pb && sm_x && sm_y) {
                WuBuBallSsmParams sm_par;
                wubu_ssm_layer_params(m, lp, sm_pb, &sm_par);
                for (size_t j = 0; j < D; j++) sm_x[j] = (double)xc[j];
                int sm_rc = -1;
                if (m->cfg.nested_balls > 1u && m->lo_ssm_nested_curv != SIZE_MAX) {
                    uint32_t nb = m->cfg.nested_balls;
                    double curv[WUBU_BALL_SSM_MAX_NESTED];
                    double gate[WUBU_BALL_SSM_MAX_NESTED];
                    if (nb > WUBU_BALL_SSM_MAX_NESTED) nb = WUBU_BALL_SSM_MAX_NESTED;
                    if (wubu_ball_ssm_golden_chain(sm_cfg.curvature, nb, curv, NULL) == 0) {
                        for (uint32_t k = 0; k < nb; k++) {
                            curv[k] *= exp((double)lp[m->lo_ssm_nested_curv + k]);
                            gate[k] = (double)lp[m->lo_ssm_nested_gate + k];
                        }
                        WuBuBallSsmNested nested = { nb, curv, gate };
                        sm_rc = wubu_ball_ssm_nested_step(&sm_cfg, &sm_par, &nested,
                                                          &sm_states[s], sm_x, sm_y);
                    }
                } else {
                    sm_rc = wubu_ball_ssm_step(&sm_cfg, &sm_par, &sm_states[s], sm_x, sm_y);
                }
                if (sm_rc == 0) {
                    for (size_t j = 0; j < D; j++) x[j] += (float)sm_y[j];
                }
            }
            free(sm_pb); free(sm_x); free(sm_y);
        }

        if (m->cfg.curv_moe_experts > 0u) {
            wubu_moe_capture_set_layer((uint32_t)l);
            float moe_rr = 0.0f;
            if (m->cfg.hyp_rmsnorm != 0u)
                hyp_rmsnorm_fwd(x, ln2, xn, &moe_rr, 1, D, c,
                                wubu_ball_norm_limit(&m->cfg), m->cfg.fastpath);
            else
                rmsnorm_fwd(x, ln2, xn, &moe_rr, 1, D, m->cfg.fastpath);
            WuBuCurvMoECfg moe_cfg;
            WuBuCurvMoEParams moe_par;
            WuBuCurvMoECache *moe_cache = NULL;
            if (wubu_curv_moe_layer_setup(m, p, l, lp, &moe_cfg, &moe_par, c) == 0 &&
                wubu_curv_moe_forward(&moe_cfg, &moe_par, x, xn, 1, u, &moe_cache) == 0) {
                for (size_t j = 0; j < D; j++) x[j] += u[j];
            }
            if (moe_cache) wubu_curv_moe_cache_free(moe_cache);
        } else {
        wubu_residual_rmsnorm_pair_matvec_f32(
            x, attn_delta, attn_scale, ln2, xn, w_gate, gate, w_up, up, F, D);
        if (m->cfg.ffn_act == 1u) {
            for (size_t j = 0; j < F; j++) {
                double gv = (double)gate[j];
                gate[j] = (float)((gv > 0.0 ? gv : 0.0) * (double)up[j]);
            }
        } else {
            wubu_fused_swiglu_inplace_simd(gate, up, F);
        }
        matvec_f32(w_down, gate, u, D, F);
        if (m->cfg.res_scale != 0u) {
            const float *rffn = lp + m->lo_res_ffn;
            for (size_t j = 0; j < D; j++) x[j] += rffn[j] * u[j];
        } else {
            for (size_t j = 0; j < D; j++) x[j] += u[j];
        }
        }
        if (curv_r_off != SIZE_MAX) {
            WuBuCurvRouterCfg rcfg;
            rcfg.topk = m->cfg.curv_router;
            rcfg.curv_max = (double)m->cfg.curv_router_curv_max;
            rcfg.curv_lo = (double)m->cfg.curv_router_curv_lo;
            rcfg.eps = 1e-12;
            float xout[D];
            (void)wubu_curv_router_forward(&rcfg, x, xn1_router_buf, lp + curv_r_off,
                                           1u, D, H, xout, NULL, NULL);
            memcpy(x, xout, D * sizeof(float));
        }

        if (s + 1u == prelude_slot) memcpy(x_prelude, x, D * sizeof(float));
        if (s == mid_step) memcpy(x_mid, x, D * sizeof(float));

        if (is_loop_end) {
            loops_done = (uint32_t)loop_k + 1u;
            if (loop_res_on && loop_k >= 0 && loop_k < (int)Kloop)
                memcpy(st->loop_out + (size_t)loop_k * D, x, D * sizeof(float));
            if (loop_early_eps > 0.0 && loop_k >= 1) {
                double d2 = 0.0, h2 = 0.0;
                for (size_t j = 0; j < D; j++) {
                    double d = (double)x[j] - (double)st->loop_prev[j];
                    d2 += d * d;
                    h2 += (double)st->loop_prev[j] * (double)st->loop_prev[j];
                }
                if (sqrt(d2) / (sqrt(h2) + 1e-8) < loop_early_eps) early_done = 1u;
            }
            memcpy(st->loop_prev, x, D * sizeof(float));
        }
        if (m->cfg.tangent_flow != 0u && m->lo_tangent_flow != SIZE_MAX &&
            s + 1u < S) {
            const int tf_id = (m->cfg.tangent_flow == 2u) ? 1 : 0;
            const int tf_r = (int)tangent_flow_rank_eff(&m->cfg, D);
            float xtf_pre[512];
            float *xb = (D <= 512u) ? xtf_pre : (float *)malloc(D * sizeof(float));
            if (xb) {
                memcpy(xb, x, D * sizeof(float));
                (void)wubu_tangent_flow_forward((int)D, tf_r,
                                                lp + m->lo_tangent_flow,
                                                xb, x, m->cfg.tangent_flow_gain,
                                                tf_id);
                if (xb != xtf_pre) free(xb);
            }
        }
        if (m->cfg.layer_transport != 0u && !euc && s + 1u < S) {
            int nk = 0, ncore = 0, nle = 0, npre = 0, ncoda = 0;
            wubu_loop_slot_info(L32, Kloop, S, s + 1u, m->cfg.loop_all_layers,
                                &nk, &ncore, &nle, &npre, &ncoda);
            const double c_next = wubu_layer_slot_curvature(
                m, (size_t)phys_layer[s + 1u], (uint32_t)nk, ncore);
            const double bn_limit = wubu_ball_norm_limit(&m->cfg);
            (void)wubu_transport_row_f32_fwd(c, c_next, x, x, bn_limit, D);
        }
        if (m->cfg.nest_transition != 0u && !euc &&
            m->lo_nest_rot != SIZE_MAX && s + 1u < S) {
            float xpre[512];
            float *xb = (D <= 512u) ? xpre : (float *)malloc(D * sizeof(float));
            if (xb) {
                memcpy(xb, x, D * sizeof(float));
                (void)wubu_nest_rot_forward((int)D, lp + m->lo_nest_rot, xb, x,
                                            (m->cfg.nest_transition == 2u) ? 1 : 0);
                if (xb != xpre) free(xb);
            }
        }
    }
    if (loop_res_on && L32 < 3u) {
        uint32_t Kc = loops_done ? loops_done : Kloop;
        if (Kc > Kloop) Kc = Kloop;
        const float *lw = m->params + m->off_loop_res_w;
        double maxw = -1e30, sw = 0.0, pk[WUBU_MODEL_MAX_LOOPS];
        for (uint32_t k = 0; k < Kc; k++) if ((double)lw[k] > maxw) maxw = (double)lw[k];
        for (uint32_t k = 0; k < Kc; k++) { pk[k] = exp((double)lw[k] - maxw); sw += pk[k]; }
        for (uint32_t k = 0; k < Kc; k++) pk[k] /= sw;
        for (size_t j = 0; j < D; j++) {
            double acc = 0.0;
            for (uint32_t k = 0; k < Kc; k++) acc += pk[k] * (double)st->loop_out[(size_t)k * D + j];
            x[j] = (float)acc;
        }
    }
}

static void wubu_shell_router_apply(const WuBuModel *m, const WuBuState *st,
                                    const float *hidden, float *logits)
{
    if (!m || !st || m->cfg.shell_router == 0u) return;
    if (!st->shell_router) {
        /* Flag on but no fitted table installed in this state: count the
         * skip so the all-on claim is measurable at runtime. */
        g_wubu_shell_router_skips++;
        return;
    }
    const size_t D = m->cfg.d_model;
    const size_t V = m->cfg.vocab_size;
    if (D == 0u || V == 0u) return;
    double *xd = (double *)malloc(D * sizeof(double));
    if (!xd) return;
    for (size_t j = 0u; j < D; ++j) xd[j] = (double)hidden[j];
    double c0 = wubu_layer_curvature(m, 0u);
    if (!(c0 > 0.0) || !isfinite(c0)) c0 = 1.0;
    int cls = wubu_ball_linsep_route(st->shell_router, c0, xd, NULL, NULL);
    free(xd);
    if (cls < 0) return;
    g_wubu_shell_router_hits++;
    const float bias = m->cfg.shell_router_bias;
    for (size_t v = 0u; v < V; ++v) {
        if ((int)wubu_ball_linsep_byte_class((uint8_t)(v & 0xFFu)) == cls) {
            logits[v] += bias;
        }
    }
}

void wubu_step_token(const WuBuModel *m, WuBuState *st,
                          uint8_t tok, float *out_logits_256)
{
    const size_t L  = m->cfg.n_layers;
    const size_t D  = m->cfg.d_model;
    const size_t V  = m->cfg.vocab_size;

    /* Document-boundary state reset (W2500-1276) */
    if (m->cfg.doc_reset_byte > 0u && st->pos > 0u && tok == (uint8_t)m->cfg.doc_reset_byte) {
        size_t S_rst = st->n_state_slots ? st->n_state_slots : (size_t)m->cfg.n_layers;
        if (st->h_state) memset(st->h_state, 0, S_rst * D * sizeof(float));
        if (st->delta_state && m->cfg.delta_mem != 0u) {
            size_t R = effective_delta_rank(&m->cfg);
            memset(st->delta_state, 0, S_rst * m->cfg.n_heads * R * R * sizeof(float));
        }
        if (st->loxo_count && st->loxo_ring) {
            memset(st->loxo_count, 0, S_rst * sizeof(uint32_t));
            memset(st->loxo_ring, 0, S_rst * (size_t)st->loxo_cap * D * sizeof(float));
        }
        if (st->ssm_tangent)
            memset(st->ssm_tangent, 0, S_rst * D * sizeof(double));
        st->hop_len = 0u;
        if (st->hop_ring)
            memset(st->hop_ring, 0, (size_t)st->hop_cap * D * sizeof(float));
        st->prev_tok = 0u;
        st->ngram_hist_len = 0u;
        memset(st->ngram_hist, 0, sizeof(st->ngram_hist));
    }

    uint32_t phys_layer[WUBU_MODEL_MAX_LAYERS * WUBU_MODEL_MAX_LOOPS];
    uint8_t  do_inject[WUBU_MODEL_MAX_LAYERS * WUBU_MODEL_MAX_LOOPS];
    size_t prelude_slot = 0u, mid_step = 0u;
    uint32_t K = effective_loops(&m->cfg);
    size_t S = build_loop_schedule((uint32_t)L, K, m->cfg.loop_all_layers,
                                   phys_layer, do_inject,
                                   &prelude_slot, &mid_step);
    while (S > st->n_state_slots && K > 1u) {
        K--;
        S = build_loop_schedule((uint32_t)L, K, m->cfg.loop_all_layers,
                                phys_layer, do_inject,
                                &prelude_slot, &mid_step);
    }

    const float *ln_f = m->params + m->off_ln_f;
    const bool lm_factor = (m->cfg.tie_embeddings == 0u && m->cfg.lm_rank > 0u && m->off_lm_up != SIZE_MAX);
    const bool geo_on = (m->cfg.geodesic_decode != 0u && m->off_geo_tau != SIZE_MAX);
    const float *lm_w  = (lm_factor || m->off_lm_w == SIZE_MAX) ? NULL : (m->params + m->off_lm_w);
    const float *lm_up = lm_factor ? (m->params + m->off_lm_up) : NULL;
    const float *lm_dn = lm_factor ? (m->params + m->off_lm_dn) : NULL;
    const float *lm_b  = m->params + m->off_lm_b;

    if (m->cfg.patch_size > 1u) {
        const size_t P = (size_t)m->cfg.patch_size;
        float emb_map[D];
        const float *emb_tok = wubu_emb_row_view(m, (size_t)tok, emb_map, D);
        const float *dec_w   = m->params + m->off_patch_dec_w_out;
        const float *dec_pos = m->params + m->off_patch_dec_pos;
        float *e_dec = st->patch_work;
        float *u_dec = e_dec + D;
        float *vt    = u_dec + D;
        float *hbyte = vt + D;
        float *xfb   = hbyte + D;
        float *pvec  = xfb + D;

        const size_t p = (size_t)st->patch_len;
        if (m->cfg.patch_local_rec != 0u && st->patch_conv_state && st->patch_rec_state) {
            const float *dcw = m->params + m->off_patch_dec_conv_w;
            const float *dcb = m->params + m->off_patch_dec_conv_b;
            const float *dra = m->params + m->off_patch_dec_rec_a;
            const float *dwg = m->params + m->off_patch_dec_w_gate;
            float *cs   = st->patch_conv_state;
            float *rs   = st->patch_rec_state;
            float *cloc = xfb;
            float *gdec = pvec;
            for (size_t j = 0; j < D; j++) {
                float ev = (float)((double)emb_tok[j] + (double)dec_pos[p * D + j]);
                e_dec[j] = ev;
                const float *wj = dcw + j * WUBU_MODEL_CONV_K;
                double z = (double)dcb[j]
                         + (double)wj[0] * (double)ev
                         + (double)wj[1] * (double)cs[0 * D + j]
                         + (double)wj[2] * (double)cs[1 * D + j]
                         + (double)wj[3] * (double)cs[2 * D + j];
                cs[2 * D + j] = cs[1 * D + j];
                cs[1 * D + j] = cs[0 * D + j];
                cs[0 * D + j] = ev;
                double cval = (double)ev + z * sigmoid_d(z);
                cloc[j] = (float)cval;
                double a = sigmoid_d((double)dra[j]);
                rs[j] = (float)(a * (double)rs[j] + (1.0 - a) * cval);
                vt[j] = (float)((double)st->patch_ctx[j] + (double)rs[j]);
            }
            matvec_f32(dec_w, vt,   u_dec, D, D);
            matvec_f32(dwg,   cloc, gdec,  D, D);
            for (size_t j = 0; j < D; j++) {
                double g = sigmoid_d((double)gdec[j]);
                double uv = (double)u_dec[j];
                double sil = uv * sigmoid_d(uv);
                hbyte[j] = (float)((double)st->patch_ctx[j] + (double)cloc[j] + g * sil);
            }
        } else {
            const double inv_n = 1.0 / (double)(p + 1u);
            for (size_t j = 0; j < D; j++) {
                float ev = (float)((double)emb_tok[j] + (double)dec_pos[p * D + j]);
                e_dec[j] = ev;
                st->patch_sum[j] += ev;
                vt[j] = (float)((double)st->patch_ctx[j] + (double)st->patch_sum[j] * inv_n);
            }
            matvec_f32(dec_w, vt, u_dec, D, D);
            for (size_t j = 0; j < D; j++) {
                double uv = (double)u_dec[j];
                double sil = uv * sigmoid_d(uv);
                hbyte[j] = (float)((double)st->patch_ctx[j] + (double)e_dec[j] + sil);
            }
        }
        final_rmsnorm_fwd(m, hbyte, ln_f, xfb, 1u, D);
        if (geo_on) {
            const double g_tau = wubu_geo_tau_from_raw(&m->cfg, (double)m->params[m->off_geo_tau]);
            const double g_curv = wubu_geo_curvature(m);
            const float *eg = m->params + m->off_emb;
            float *egm = wubu_ep_embed_on(&m->cfg) ? wubu_ep_emb_table(m) : NULL;
            if (egm) eg = egm;
            (void)wubu_geo_logits_fwd(xfb, eg, 1u, V, D, g_curv, g_tau,
                                      wubu_geo_max_sqdist(&m->cfg), out_logits_256);
            free(egm);
        } else if (lm_factor) {
            const size_t rlm = (size_t)m->cfg.lm_rank;
            float rank_buf[rlm];
            matvec_f32(lm_up, xfb, rank_buf, rlm, D);
            matvec_f32(lm_dn, rank_buf, out_logits_256, V, rlm);
        } else if (m->cfg.euclidparam_readout != 0u) {
            (void)wubu_ep_lm_head_vec(m, xfb, out_logits_256);
        } else {
            matvec_f32(lm_w, xfb, out_logits_256, V, D);
        }
        const double softcap_p = (m->cfg.logit_softcap > 0.0f) ? (double)m->cfg.logit_softcap : 0.0;
        wubu_shell_router_apply(m, st, xfb, out_logits_256);
        if (m->cfg.lorentz_readout != 0u && !lm_factor &&
            (m->off_lm_w != SIZE_MAX || m->cfg.geodesic_decode != 0u))
            wubu_lorentz_mix_rows(m, xfb, 1u, out_logits_256, NULL, NULL, NULL, NULL);
        for (size_t v = 0; v < V; v++) {
            double z = (double)out_logits_256[v] + (double)lm_b[v];
            if (softcap_p > 0.0) z = softcap_p * tanh(z / softcap_p);
            out_logits_256[v] = (float)z;
        }

        st->patch_bytes[p] = tok;
        st->patch_len = (uint32_t)(p + 1u);

        bool flush = (st->patch_len >= (uint32_t)P);
        if (!flush && m->cfg.patch_entropy_thresh > 0.0f) {
            if (wubu_logits_entropy(out_logits_256) > (double)m->cfg.patch_entropy_thresh)
                flush = true;
        }
        if (flush) {
            const float *emb_loop = emb_tok;
            float pvec_hop[D];
            const float *pvec_in = pvec;
            patch_inner_encode(m, st->patch_bytes, (size_t)st->patch_len,
                               st->prev_tok, st->patch_enc_work, pvec);
            if (st->hop_ring && m->cfg.ball_hops > 0u &&
                wubu_stream_multihop_step(m, st, pvec, pvec_hop) == 0)
                pvec_in = pvec_hop;
            outer_layer_stack_forward(m, st, phys_layer, do_inject, S,
                                      prelude_slot, mid_step, pvec_in, emb_loop);
            st->prev_tok = st->patch_bytes[st->patch_len - 1u];
            st->pos++;
            memcpy(st->patch_ctx, st->scratch, D * sizeof(float));
            memset(st->patch_sum, 0, D * sizeof(float));
            st->patch_len = 0u;
            if (st->last_hidden) {
                final_rmsnorm_fwd(m, st->scratch, ln_f, st->last_hidden, 1u, D);
            }
        }
        {
            size_t hl = st->ngram_hist_len;
            if (hl > 3u) hl = 3u;
            uint8_t nwin[4];
            for (size_t i = 0; i < hl; i++) nwin[i] = st->ngram_hist[i];
            nwin[hl] = tok;
            size_t wl = hl + 1u;
            size_t keep = (wl < 4u) ? wl : 4u;
            if (keep > 3u) keep = 3u;
            for (size_t i = 0; i < keep; i++) st->ngram_hist[i] = nwin[wl - keep + i];
            st->ngram_hist_len = (uint32_t)keep;
        }
        return;
    }

    const float *emb = m->params + m->off_emb;
    const float *emb_tok = emb + (size_t)tok * D;
    float emb_tok_map[D];
    if (wubu_ep_embed_on(&m->cfg)) {
        WuBuEuclidParam ep = wubu_ep_cfg(&m->cfg);
        wubu_ep_row_fwd(&ep, emb_tok, emb_tok_map, D);
        emb_tok = emb_tok_map;
    }
    float emb_eff[D];
    {
        double invn = 1.0;
        if (m->cfg.emb_unit_norm != 0u) {
            double ss = 0.0;
            for (size_t j = 0; j < D; j++) ss += (double)emb_tok[j] * (double)emb_tok[j];
            invn = 1.0 / sqrt(ss + 1e-8);
        }
        const bool bigr = (m->cfg.bigram_emb != 0u && m->off_bigram_emb != SIZE_MAX);
        const bool ngon = (m->cfg.ngram_buckets > 0u && m->off_ngram_emb != SIZE_MAX);
        uint8_t nwin[4];
        size_t nwlen = 0u;
        if (ngon) {
            size_t hl = st->ngram_hist_len;
            if (hl > 3u) hl = 3u;
            for (size_t i = 0; i < hl; i++) nwin[i] = st->ngram_hist[i];
            nwin[hl] = tok;
            nwlen = hl + 1u;
        }
        uint32_t hsh = (((uint32_t)st->prev_tok * 131u) ^ (uint32_t)tok) & 1023u;
        const float *bb = bigr ? (m->params + m->off_bigram_emb + (size_t)hsh * D) : NULL;
        for (size_t j = 0; j < D; j++)
            emb_eff[j] = (float)((double)emb_tok[j] * invn + (bb ? (double)bb[j] : 0.0));
        if (ngon) {
            ngram_forward_add_f32(m, nwin, nwlen, emb_eff);
            size_t keep = (nwlen < 3u) ? nwlen : 3u;
            for (size_t i = 0; i < keep; i++) st->ngram_hist[i] = nwin[nwlen - keep + i];
            st->ngram_hist_len = (uint32_t)keep;
        }
        if ((m->cfg.radial_tower == WUBU_RADIAL_TOWER_FEATURE ||
             m->cfg.radial_tower == WUBU_RADIAL_TOWER_LEARNED) &&
            m->off_radial_proj != SIZE_MAX) {
            wubu_radial_tower_add_fwd(m->cfg.radial_tower, D,
                                      m->cfg.radial_tower_levels,
                                      (size_t)m->cfg.ctx_len,
                                      m->params + m->off_radial_proj,
                                      (m->off_radial_pos != SIZE_MAX)
                                          ? (m->params + m->off_radial_pos) : NULL,
                                      (size_t)st->pos, emb_eff);
        }
    }
    float emb_hop[D];
    const float *emb_init = emb_eff;
    if (st->hop_ring && m->cfg.ball_hops > 0u &&
        wubu_stream_multihop_step(m, st, emb_eff, emb_hop) == 0)
        emb_init = emb_hop;
    outer_layer_stack_forward(m, st, phys_layer, do_inject, S,
                              prelude_slot, mid_step, emb_init, emb_tok);
    st->prev_tok = tok;

    float *x     = st->scratch;
    float *xn    = x + D;
    float *x_mid = st->scratch + 6u * D + 2u * m->cfg.d_ff;

    const double softcap = (m->cfg.logit_softcap > 0.0f) ? (double)m->cfg.logit_softcap : 0.0;
    final_rmsnorm_fwd(m, x, ln_f, xn, 1u, D);
    if (st->last_hidden) memcpy(st->last_hidden, xn, D * sizeof(float));
    if (geo_on) {
        const double g_tau = wubu_geo_tau_from_raw(&m->cfg, (double)m->params[m->off_geo_tau]);
        const double g_curv = wubu_geo_curvature(m);
        { const float *eg = m->params + m->off_emb;
          float *egm = wubu_ep_embed_on(&m->cfg) ? wubu_ep_emb_table(m) : NULL;
          if (egm) eg = egm;
          (void)wubu_geo_logits_fwd(xn, eg, 1u, V, D, g_curv, g_tau,
                                    wubu_geo_max_sqdist(&m->cfg), out_logits_256);
          free(egm); }
    } else if (lm_factor) {
        const size_t rlm = (size_t)m->cfg.lm_rank;
        float rank_buf[rlm];
        matvec_f32(lm_up, xn, rank_buf, rlm, D);
        matvec_f32(lm_dn, rank_buf, out_logits_256, V, rlm);
    } else if (m->cfg.euclidparam_readout != 0u) {
        (void)wubu_ep_lm_head_vec(m, xn, out_logits_256);
    } else {
        matvec_f32(lm_w, xn, out_logits_256, V, D);
    }
    wubu_shell_router_apply(m, st, xn, out_logits_256);
    if (m->cfg.lorentz_readout != 0u && !lm_factor &&
            (m->off_lm_w != SIZE_MAX || m->cfg.geodesic_decode != 0u))
        wubu_lorentz_mix_rows(m, xn, 1u, out_logits_256, NULL, NULL, NULL, NULL);
    for (size_t v = 0; v < V; v++) {
        double z = (double)out_logits_256[v] + (double)lm_b[v];
        if (softcap > 0.0) z = softcap * tanh(z / softcap);
        out_logits_256[v] = (float)z;
    }

    if (K >= 2u && m->cfg.contrastive_gamma > 0.0f) {
        float mid_logits[WUBU_MODEL_MAX_VOCAB];
        final_rmsnorm_fwd(m, x_mid, ln_f, xn, 1u, D);
        if (geo_on) {
            const double g_tau = wubu_geo_tau_from_raw(&m->cfg, (double)m->params[m->off_geo_tau]);
            const double g_curv = wubu_geo_curvature(m);
            { const float *eg = m->params + m->off_emb;
              float *egm = wubu_ep_embed_on(&m->cfg) ? wubu_ep_emb_table(m) : NULL;
              if (egm) eg = egm;
              (void)wubu_geo_logits_fwd(xn, eg, 1u, V, D, g_curv, g_tau,
                                        wubu_geo_max_sqdist(&m->cfg), mid_logits);
              free(egm); }
        } else if (lm_factor) {
            const size_t rlm = (size_t)m->cfg.lm_rank;
            float rank_buf[rlm];
            matvec_f32(lm_up, xn, rank_buf, rlm, D);
            matvec_f32(lm_dn, rank_buf, mid_logits, V, rlm);
        } else if (m->cfg.euclidparam_readout != 0u) {
            (void)wubu_ep_lm_head_vec(m, xn, mid_logits);
        } else {
            matvec_f32(lm_w, xn, mid_logits, V, D);
        }
        for (size_t v = 0; v < V; v++) {
            double z = (double)mid_logits[v] + (double)lm_b[v];
            if (softcap > 0.0) z = softcap * tanh(z / softcap);
            mid_logits[v] = (float)z;
        }
        const float gamma = m->cfg.contrastive_gamma;
        for (size_t v = 0; v < V; v++) {
            out_logits_256[v] = (1.0f + gamma) * out_logits_256[v] - gamma * mid_logits[v];
        }
    }
    st->pos++;
}

int wubu_shell_router_fit(const WuBuModel *m, const uint8_t *text,
                          size_t text_len, size_t n_tokens,
                          WuBuBallLinsep *out_bl)
{
    if (!m || !text || !out_bl || text_len < 2u) return -1;
    const size_t D = m->cfg.d_model;
    if (D == 0u) return -1;
    if (n_tokens == 0u || n_tokens > text_len - 1u) n_tokens = text_len - 1u;
    if (n_tokens < 4u) return -1;

    double *pts = (double *)malloc(n_tokens * D * sizeof(double));
    double *ball = (double *)malloc(n_tokens * D * sizeof(double));
    int *labels = (int *)malloc(n_tokens * sizeof(int));
    if (!pts || !ball || !labels) {
        free(pts); free(ball); free(labels);
        return -1;
    }

    WuBuState st;
    if (wubu_state_init(&st, &m->cfg) != 0) {
        free(pts); free(ball); free(labels);
        return -1;
    }
    float logits[WUBU_MODEL_MAX_VOCAB];
    for (size_t i = 0u; i < n_tokens; ++i) {
        wubu_step_token(m, &st, text[i], logits);
        labels[i] = (int)wubu_ball_linsep_byte_class(text[i + 1u]);
        for (size_t j = 0u; j < D; ++j) pts[i * D + j] = (double)st.last_hidden[j];
    }
    wubu_state_free(&st);

    double c0 = wubu_layer_curvature(m, 0u);
    if (!(c0 > 0.0) || !isfinite(c0)) c0 = 1.0;
    for (size_t i = 0u; i < n_tokens; ++i) {
        wubu_exp_map_zero_bounded(c0, pts + i * D, ball + i * D, D);
    }

    size_t k_feat = (size_t)WUBU_BALL_LINSEP_MAX_FEATURES;
    if (wubu_ball_linsep_init(out_bl, D, c0, k_feat, 4u, NULL) != 0 ||
        wubu_ball_linsep_fit(out_bl, ball, labels, n_tokens, 1e-4) != 0) {
        free(pts); free(ball); free(labels);
        return -1;
    }
    free(pts);
    free(ball);
    free(labels);
    return 0;
}

typedef struct { int idx; double p; } ProbPair;
static int cmp_prob_desc(const void *a, const void *b)
{
    double pa = ((const ProbPair *)a)->p;
    double pb = ((const ProbPair *)b)->p;
    return (pb > pa) - (pb < pa);
}

static int sample_logits(const float *logits, size_t vocab, double temp, double top_p,
                         uint64_t *rng, uint8_t *out_tok)
{
    if (!logits || !rng || !out_tok || vocab == 0u || vocab > WUBU_MODEL_MAX_VOCAB) return -1;
    if (!isfinite(temp) || !isfinite(top_p) || temp < 0.0) return -2;
    const double floor = DBL_EPSILON * 64.0;
    const double temp_eff = (temp <= floor) ? 0.0 : temp;
    const double top_p_eff = (top_p <= floor || top_p > 1.0) ? 1.0 : top_p;

    int finite_count = 0;
    double mx = -DBL_MAX;
    for (size_t i = 0u; i < vocab; i++) {
        if (!isfinite(logits[i])) continue;
        finite_count++;
        double scaled = (double)logits[i] / (temp_eff > 0.0 ? temp_eff : 1.0);
        if (isfinite(scaled) && scaled > mx) mx = scaled;
    }
    if (finite_count == 0) {
        /* all-masked logits (all NaN/-Inf): deterministic token 0 fallback */
        *out_tok = 0u;
        return 0;
    }
    /* SIMD logit scan (AVX2/AVX-512F dispatch, scalar oracle) on the all-finite
     * hot path; NaN/-Inf fall back to the finite-aware scalar argmax. */
    int best = -1;
    if (finite_count == (int)vocab) {
        best = wubu_logit_argmax(logits, vocab);
    } else {
        for (size_t i = 0u; i < vocab; i++)
            if (isfinite(logits[i]) && (best < 0 || logits[i] > logits[best])) best = (int)i;
    }
    if (best < 0) best = 0;
    if (temp_eff == 0.0) {
        *out_tok = (uint8_t)best;
        return 0;
    }

    ProbPair pairs[WUBU_MODEL_MAX_VOCAB];
    double sum = 0.0;
    for (size_t i = 0u; i < vocab; i++) {
        pairs[i].idx = (int)i;
        pairs[i].p = 0.0;
        if (!isfinite(logits[i])) continue;
        double scaled = (double)logits[i] / temp_eff;
        if (!isfinite(scaled)) continue;
        double e = exp(scaled - mx);
        if (!isfinite(e) || e < 0.0) continue;
        pairs[i].p = e;
        sum += e;
    }
    if (!isfinite(sum) || sum <= 0.0) {
        *out_tok = (uint8_t)best;
        return 0;
    }
    for (size_t i = 0u; i < vocab; i++) pairs[i].p /= sum;

    if (top_p_eff > 0.0 && top_p_eff < 1.0) {
        qsort(pairs, vocab, sizeof(ProbPair), cmp_prob_desc);
        double cum = 0.0;
        size_t keep = 0u;
        for (size_t i = 0u; i < vocab; i++) {
            if (!(pairs[i].p > 0.0)) break;
            cum += pairs[i].p;
            keep = i + 1u;
            if (cum >= top_p_eff) break;
        }
        if (keep == 0u || !isfinite(cum) || cum <= 0.0) {
            *out_tok = (uint8_t)best;
            return 0;
        }
        double r = rng_uniform(rng) * cum;
        double acc = 0.0;
        for (size_t i = 0u; i < keep; i++) {
            acc += pairs[i].p;
            if (r <= acc) {
                *out_tok = (uint8_t)pairs[i].idx;
                return 0;
            }
        }
        *out_tok = (uint8_t)pairs[keep - 1u].idx;
        return 0;
    }
    double r = rng_uniform(rng);
    double acc = 0.0;
    for (size_t i = 0u; i < vocab; i++) {
        acc += pairs[i].p;
        if (pairs[i].p > 0.0 && r <= acc) {
            *out_tok = (uint8_t)pairs[i].idx;
            return 0;
        }
    }
    *out_tok = (uint8_t)best;
    return 0;
}

#define WUBU_DECODE_QUEUE_CAP 128u
#define WUBU_DECODE_ARENA_ALIGN 64u
#define WUBU_DECODE_FP16_MAX_REL_ERR 0.005
#define WUBU_DECODE_KV_FP16_MAX_REL_ERR 0.005

/* Caller-provided bounded decoding arena (GAP-0586). Every decode request in
 * a batch reuses the same 64-byte-aligned logit/probability scratch and the
 * optional fp16 logit+KV shadow instead of allocating per-token workspaces. */
typedef struct {
    void     *base;
    size_t    bytes;
    float    *scaled;       /* [vocab] shared logit scratch */
    uint16_t *fp16_logits;  /* [vocab] fp16 logit shadow (optional) */
    uint16_t *fp16_kv;      /* [kv_elems] fp16 KV shadow (optional) */
    size_t    kv_elems;
    size_t    vocab;
    bool      fp16_mode;
    bool      owned;
} WuBuDecodeArena;

static size_t wubu_decode_align_up(size_t v, size_t align)
{
    return (v + align - 1u) & ~(align - 1u);
}

static size_t wubu_decode_kv_elems(const WuBuConfig *cfg)
{
    if (!cfg) return 0u;
    const size_t slots = (cfg->n_layers > 0u) ? (size_t)cfg->n_layers : 1u;
    size_t elems = 0u;
    if (cfg->attn_window > 0u) {
        const size_t W = (size_t)cfg->attn_window;
        const size_t D = (size_t)cfg->d_model;
        elems += slots * (2u * W * D + 2u * D);
    }
    if (cfg->mla_rank > 0u) {
        const size_t R = (size_t)cfg->mla_rank;
        const size_t RR = (size_t)cfg_mla_rope_dim(cfg);
        const size_t W = (cfg->attn_window > 0u) ? (size_t)cfg->attn_window
                                                 : (cfg->ctx_len > 0u ? (size_t)cfg->ctx_len : 1u);
        elems += slots * (W * R + W * RR);
    }
    if (elems == 0u) elems = slots * (size_t)cfg->d_model;
    return elems;
}

static int wubu_decode_arena_bind(WuBuDecodeArena *a, void *base, size_t bytes,
                                  size_t vocab, size_t kv_elems, bool fp16_mode)
{
    if (!a || !base || vocab == 0u || vocab > WUBU_MODEL_MAX_VOCAB) return -1;
    size_t need = wubu_decode_align_up(vocab * sizeof(float), WUBU_DECODE_ARENA_ALIGN);
    size_t off_fp16 = 0u, off_kv = 0u;
    if (fp16_mode) {
        off_fp16 = need;
        need += wubu_decode_align_up(vocab * sizeof(uint16_t), WUBU_DECODE_ARENA_ALIGN);
        off_kv = need;
        need += wubu_decode_align_up(kv_elems * sizeof(uint16_t), WUBU_DECODE_ARENA_ALIGN);
    }
    if (need > bytes) return -2;
    memset(a, 0, sizeof(*a));
    a->base = base;
    a->bytes = need;
    a->vocab = vocab;
    a->kv_elems = kv_elems;
    a->fp16_mode = fp16_mode;
    a->scaled = (float *)base;
    if (fp16_mode) {
        a->fp16_logits = (uint16_t *)((uint8_t *)base + off_fp16);
        a->fp16_kv = (kv_elems > 0u) ? (uint16_t *)((uint8_t *)base + off_kv) : NULL;
    }
    return 0;
}

static int wubu_decode_arena_init(WuBuDecodeArena *a, size_t vocab, size_t kv_elems, bool fp16_mode)
{
    if (!a || vocab == 0u || vocab > WUBU_MODEL_MAX_VOCAB) return -1;
    size_t need = wubu_decode_align_up(vocab * sizeof(float), WUBU_DECODE_ARENA_ALIGN);
    if (fp16_mode) {
        need += wubu_decode_align_up(vocab * sizeof(uint16_t), WUBU_DECODE_ARENA_ALIGN);
        need += wubu_decode_align_up(kv_elems * sizeof(uint16_t), WUBU_DECODE_ARENA_ALIGN);
    }
    void *mem = NULL;
    if (posix_memalign(&mem, WUBU_DECODE_ARENA_ALIGN, need) != 0 || !mem) return -2;
    if (wubu_decode_arena_bind(a, mem, need, vocab, kv_elems, fp16_mode) != 0) {
        free(mem);
        return -3;
    }
    a->owned = true;
    return 0;
}

static void wubu_decode_arena_free(WuBuDecodeArena *a)
{
    if (!a) return;
    if (a->owned && a->base) free(a->base);
    memset(a, 0, sizeof(*a));
}

typedef struct {
    const WuBuModel *m;
    WuBuState st;
    float logits[WUBU_MODEL_MAX_VOCAB];
    float scaled[WUBU_MODEL_MAX_VOCAB];
    float *scaled_buf;       /* arena scratch when bound, else embedded scaled[] */
    WuBuDecodeArena *arena;
    uint64_t rng;
    size_t prompt_len;
    double lm_scale;
    double fp16_max_rel_err;
    double kv_fp16_max_rel_err;
    size_t kv_elems_written;
    uint8_t queue[WUBU_DECODE_QUEUE_CAP];
    size_t queue_head;
    size_t queue_count;
    WuBuTokenEmitFn emit_fn;
    void *emit_ctx;
    uint64_t emitted;
    /* G7 long-output controls: bounded trailing-token ring (config sized) plus
     * a direct-mapped n-gram hash set. Both stay O(config) in memory. */
    uint8_t *hist;          /* [hist_cap] trailing emitted tokens */
    uint32_t hist_cap;      /* ring capacity: covers the penalty window and any n-gram ban */
    uint32_t repeat_window; /* effective ring window for repeat/frequency penalties */
    uint32_t hist_len;      /* valid entries, <= hist_cap */
    uint32_t hist_head;     /* next write slot */
    uint64_t *ngram_set;    /* [ngram_slots] emitted n-gram hashes */
    uint32_t ngram_len;     /* cfg.output_ngram_ban (0/1 = disabled) */
    uint32_t ngram_slots;   /* power of two, derived from hist_cap */
    uint8_t *bias_ctx;      /* trailing context bytes for the logit-bias hook */
    uint32_t bias_cap;      /* ring capacity = cfg.logit_bias_ctx_window */
    size_t bias_len;        /* valid bytes in bias_ctx */
    uint64_t steps;         /* decoded steps since begin */
    uint64_t repeat_penalized;
    uint64_t ngram_banned;
    uint64_t drift_clamps;
    uint64_t drift_samples;
    double   max_hidden_norm;
    double   sum_hidden_norm;
    bool ready;
    bool cancelled;
    bool fp16_mode;
    bool fp16_fallback;
} WuBuDecodeMachine;

/* G7 long-output guards: bounded trailing-token ring plus a direct-mapped n-gram
 * hash set. Everything is sized from WuBuConfig at decode begin and freed at
 * decode end, so per-token work and resident bytes stay O(config) regardless of
 * how many tokens are generated. All knobs default off (exact parity). */
static uint32_t wubu_decode_ngram_slots_for(uint32_t hist_cap)
{
    uint32_t slots = 64u;
    while (slots < hist_cap * 4u && slots < (1u << 20)) slots <<= 1;
    return slots;
}

static int wubu_decode_guards_init(WuBuDecodeMachine *dm)
{
    if (!dm || !dm->m) return -1;
    const WuBuConfig *cfg = &dm->m->cfg;
    const bool has_rep = isfinite(cfg->output_repeat_penalty) &&
                         cfg->output_repeat_penalty > 1.0f;
    const bool has_freq = isfinite(cfg->output_frequency_penalty) &&
                          cfg->output_frequency_penalty != 0.0f;
    uint32_t win = cfg->output_repeat_window;
    if (win == 0u && (has_rep || has_freq)) {
        /* A penalty requested without an explicit ring derives its window from
         * the model config instead of silently doing nothing. */
        win = cfg->attn_window ? cfg->attn_window
                               : (cfg->ctx_len ? cfg->ctx_len : 1u);
    }
    dm->repeat_window = win;
    const uint32_t ngram_need = (cfg->output_ngram_ban >= 2u)
                              ? (cfg->output_ngram_ban - 1u) : 0u;
    dm->hist_cap = (win > ngram_need) ? win : ngram_need;
    if (dm->hist_cap == 0u) return 0;
    dm->hist = (uint8_t *)calloc(dm->hist_cap, sizeof(uint8_t));
    if (!dm->hist) return -1;
    if (cfg->output_ngram_ban >= 2u) {
        dm->ngram_len = cfg->output_ngram_ban;
        dm->ngram_slots = wubu_decode_ngram_slots_for(dm->hist_cap);
        dm->ngram_set = (uint64_t *)calloc(dm->ngram_slots, sizeof(uint64_t));
        if (!dm->ngram_set) {
            free(dm->hist);
            dm->hist = NULL;
            dm->hist_cap = 0u;
            dm->repeat_window = 0u;
            return -1;
        }
    }
    return 0;
}

static void wubu_decode_guards_free(WuBuDecodeMachine *dm)
{
    if (!dm) return;
    free(dm->hist);
    free(dm->ngram_set);
    dm->hist = NULL;
    dm->ngram_set = NULL;
    dm->hist_cap = 0u;
    dm->repeat_window = 0u;
    dm->hist_len = 0u;
    dm->hist_head = 0u;
    dm->ngram_len = 0u;
    dm->ngram_slots = 0u;
}

static uint64_t wubu_decode_ngram_hash(const WuBuDecodeMachine *dm, uint32_t candidate)
{
    uint64_t h = 14695981039346656037ULL;
    uint32_t take = dm->ngram_len - 1u;
    if (take > dm->hist_len) take = dm->hist_len;
    for (uint32_t i = 0u; i < take; i++) {
        const uint32_t idx = (dm->hist_head + dm->hist_cap - take + i) % dm->hist_cap;
        h ^= (uint64_t)dm->hist[idx] + 0x9E3779B97F4A7C15ULL;
        h *= 1099511628211ULL;
    }
    h ^= (uint64_t)candidate + 0x9E3779B97F4A7C15ULL;
    h *= 1099511628211ULL;
    return h ? h : 1ULL;
}

static void wubu_decode_apply_guards(WuBuDecodeMachine *dm, float *scaled, size_t vocab)
{
    if (!dm || !dm->hist || dm->hist_len == 0u || !scaled || vocab == 0u) return;
    const WuBuConfig *cfg = &dm->m->cfg;
    const uint32_t n = (vocab < (size_t)WUBU_MODEL_MAX_VOCAB)
                     ? (uint32_t)vocab : (uint32_t)WUBU_MODEL_MAX_VOCAB;
    const bool use_rep = isfinite(cfg->output_repeat_penalty) &&
                         cfg->output_repeat_penalty > 1.0f;
    const bool use_freq = isfinite(cfg->output_frequency_penalty) &&
                          cfg->output_frequency_penalty != 0.0f;
    if (use_rep || use_freq) {
        uint32_t counts[WUBU_MODEL_MAX_VOCAB];
        memset(counts, 0, (size_t)n * sizeof(uint32_t));
        const uint32_t win = dm->repeat_window ? dm->repeat_window : dm->hist_cap;
        const uint32_t scan = (dm->hist_len < win) ? dm->hist_len : win;
        const uint32_t base = (dm->hist_head + dm->hist_cap - scan) % dm->hist_cap;
        for (uint32_t i = 0u; i < scan; i++) {
            const uint8_t tok = dm->hist[(base + i) % dm->hist_cap];
            if ((uint32_t)tok < n) counts[tok]++;
        }
        bool changed = false;
        for (uint32_t i = 0u; i < n; i++) {
            if (counts[i] == 0u) continue;
            double v = (double)scaled[i];
            if (!isfinite(v)) continue;
            if (use_rep) {
                v = (v > 0.0) ? (v / (double)cfg->output_repeat_penalty)
                              : (v * (double)cfg->output_repeat_penalty);
            }
            if (use_freq) v -= (double)cfg->output_frequency_penalty * (double)counts[i];
            scaled[i] = (float)v;
            changed = true;
        }
        if (changed) dm->repeat_penalized++;
    }
    if (dm->ngram_set && dm->ngram_len >= 2u && dm->hist_len >= dm->ngram_len - 1u) {
        size_t banned = 0u;
        const uint32_t mask = dm->ngram_slots - 1u;
        for (size_t v = 0u; v < vocab; v++) {
            if (!isfinite(scaled[v])) continue;
            const uint64_t h = wubu_decode_ngram_hash(dm, (uint32_t)v);
            if (dm->ngram_set[h & mask] == h) {
                scaled[v] = -INFINITY;
                banned++;
            }
        }
        if (banned >= vocab) {
            /* Never starve the sampler: fall back to the unguarded logits. */
            for (size_t v = 0u; v < vocab; v++) scaled[v] = dm->logits[v];
            banned = 0u;
        }
        dm->ngram_banned += (uint64_t)banned;
    }
}

static void wubu_decode_guards_observe(WuBuDecodeMachine *dm, uint8_t tok)
{
    if (!dm || !dm->hist || dm->hist_cap == 0u) return;
    if (dm->ngram_set && dm->ngram_len >= 2u && dm->hist_len >= dm->ngram_len - 1u) {
        const uint64_t h = wubu_decode_ngram_hash(dm, (uint32_t)tok);
        dm->ngram_set[h & (dm->ngram_slots - 1u)] = h;
    }
    dm->hist[dm->hist_head] = tok;
    dm->hist_head = (dm->hist_head + 1u) % dm->hist_cap;
    if (dm->hist_len < dm->hist_cap) dm->hist_len++;
}

static void wubu_decode_drift_step(WuBuDecodeMachine *dm)
{
    if (!dm || !dm->m || !dm->st.h_state) return;
    const WuBuConfig *cfg = &dm->m->cfg;
    if (!(cfg->output_drift_clip > 0.0f)) return;
    const uint64_t interval = cfg->output_drift_interval
                            ? (uint64_t)cfg->output_drift_interval : 1ULL;
    if ((dm->steps % interval) != 0ULL) return;
    const size_t D = (size_t)cfg->d_model;
    const size_t S = dm->st.n_state_slots ? dm->st.n_state_slots : (size_t)cfg->n_layers;
    double n2 = 0.0;
    for (size_t i = 0u; i < S * D; i++) {
        const double v = (double)dm->st.h_state[i];
        n2 += v * v;
    }
    const double norm = sqrt(n2);
    if (norm > dm->max_hidden_norm) dm->max_hidden_norm = norm;
    dm->sum_hidden_norm += norm;
    dm->drift_samples++;
    const double clip = (double)cfg->output_drift_clip;
    if (norm > clip && norm > 1e-12) {
        const double s = clip / norm;
        for (size_t i = 0u; i < S * D; i++)
            dm->st.h_state[i] = (float)((double)dm->st.h_state[i] * s);
        dm->drift_clamps++;
    }
}

static void wubu_decode_bias_push(WuBuDecodeMachine *dm, uint8_t tok);

static int wubu_decode_begin_arena(WuBuDecodeMachine *dm, const WuBuModel *m,
                                   const char *prompt, uint64_t seed, uint64_t stream_domain,
                                   WuBuDecodeArena *arena)
{
    if (!dm || !wubu_model_runtime_valid(m) || !prompt) return -1;
    memset(dm, 0, sizeof(*dm));
    dm->m = m;
    dm->arena = arena;
    dm->scaled_buf = (arena && arena->scaled) ? arena->scaled : dm->scaled;
    dm->fp16_mode = (arena != NULL) && arena->fp16_mode;
    dm->rng = wubu_isolated_stream_seed(seed ? seed : 0x20261224ULL, stream_domain);
    dm->lm_scale = (m->cfg.lm_output_scale > 0.0f &&
                    fabsf(m->cfg.lm_output_scale - 1.0f) > 1e-6f)
                 ? (double)m->cfg.lm_output_scale : 1.0;
    if (!isfinite(dm->lm_scale)) return -2;
    dm->bias_cap = (m->logit_bias_fn != NULL) ? m->logit_bias_ctx_window : 0u;
    if (dm->bias_cap > 0u) {
        dm->bias_ctx = (uint8_t *)calloc((size_t)dm->bias_cap, 1u);
        if (!dm->bias_ctx) return -3;
    }
    if (wubu_state_init(&dm->st, &m->cfg) != 0) {
        free(dm->bias_ctx);
        dm->bias_ctx = NULL;
        return -3;
    }
    if (wubu_decode_guards_init(dm) != 0) {
        wubu_state_free(&dm->st);
        free(dm->bias_ctx);
        dm->bias_ctx = NULL;
        return -3;
    }
    dm->prompt_len = strlen(prompt);
    if (dm->prompt_len == 0u) {
        wubu_step_token(m, &dm->st, (uint8_t)'\n', dm->logits);
        wubu_decode_bias_push(dm, (uint8_t)'\n');
    } else {
        for (size_t i = 0u; i < dm->prompt_len; i++) {
            if (wubu_stop_requested()) {
                wubu_decode_guards_free(dm);
                wubu_state_free(&dm->st);
                free(dm->bias_ctx);
                dm->bias_ctx = NULL;
                return -4;
            }
            wubu_step_token(m, &dm->st, (uint8_t)prompt[i], dm->logits);
            wubu_decode_bias_push(dm, (uint8_t)prompt[i]);
        }
    }
    dm->ready = true;
    return 0;
}

static int wubu_decode_begin(WuBuDecodeMachine *dm, const WuBuModel *m,
                             const char *prompt, uint64_t seed, uint64_t stream_domain)
{
    return wubu_decode_begin_arena(dm, m, prompt, seed, stream_domain, NULL);
}

static void wubu_decode_end(WuBuDecodeMachine *dm)
{
    if (!dm) return;
    if (dm->ready || dm->m) wubu_state_free(&dm->st);
    wubu_decode_guards_free(dm);
    free(dm->bias_ctx);
    dm->bias_ctx = NULL;
    memset(dm, 0, sizeof(*dm));
}

static void wubu_decode_cancel(WuBuDecodeMachine *dm)
{
    if (dm) dm->cancelled = true;
}

static bool wubu_decode_stopped(const WuBuDecodeMachine *dm)
{
    return !dm || dm->cancelled || wubu_stop_requested();
}

static void wubu_decode_bias_push(WuBuDecodeMachine *dm, uint8_t tok)
{
    if (!dm || !dm->bias_ctx || dm->bias_cap == 0u) return;
    if (dm->bias_len < (size_t)dm->bias_cap) {
        dm->bias_ctx[dm->bias_len++] = tok;
    } else {
        memmove(dm->bias_ctx, dm->bias_ctx + 1u, (size_t)dm->bias_cap - 1u);
        dm->bias_ctx[dm->bias_cap - 1u] = tok;
    }
}

static void wubu_decode_queue_flush(WuBuDecodeMachine *dm)
{
    if (!dm || !dm->emit_fn || dm->queue_count == 0u) {
        if (dm) { dm->queue_head = 0u; dm->queue_count = 0u; }
        return;
    }
    while (dm->queue_count > 0u && !wubu_decode_stopped(dm)) {
        const uint8_t tok = dm->queue[dm->queue_head];
        dm->queue_head = (dm->queue_head + 1u) % WUBU_DECODE_QUEUE_CAP;
        dm->queue_count--;
        dm->emit_fn(tok, dm->emit_ctx);
        dm->emitted++;
    }
    if (dm->queue_count == 0u) dm->queue_head = 0u;
}

static void wubu_decode_bind_emitter(WuBuDecodeMachine *dm, WuBuTokenEmitFn emit_fn, void *user_ctx)
{
    if (!dm) return;
    dm->emit_fn  = emit_fn;
    dm->emit_ctx = user_ctx;
}

static int wubu_decode_emit(WuBuDecodeMachine *dm, uint8_t tok)
{
    if (!dm || !dm->ready) return -1;
    if (wubu_decode_stopped(dm)) return -4;
    if (!dm->emit_fn) {
        dm->emitted++;
        return 0;
    }
    if (dm->queue_count == WUBU_DECODE_QUEUE_CAP) wubu_decode_queue_flush(dm);
    dm->queue[(dm->queue_head + dm->queue_count) % WUBU_DECODE_QUEUE_CAP] = tok;
    dm->queue_count++;
    /* Eager, bounded flush keeps streaming latency at one token while the
     * ring stays capped, and makes cancellation observable immediately. */
    wubu_decode_queue_flush(dm);
    if (wubu_decode_stopped(dm)) {
        dm->queue_head = 0u;
        dm->queue_count = 0u;
        return -4;
    }
    return 0;
}

static int wubu_decode_copy_prompt(const char *prompt, char *out_buf, size_t out_cap, size_t *out_len)
{
    if (!prompt || !out_len || !out_buf || out_cap == 0u) return -1;
    size_t len = 0u;
    const size_t plen = strlen(prompt);
    for (size_t i = 0u; i < plen; i++) {
        if (len + 1u < out_cap) out_buf[len++] = prompt[i];
    }
    out_buf[len] = '\0';
    *out_len = len;
    return 0;
}

static int wubu_decode_emit_buf(char *out_buf, size_t out_cap, size_t *out_len, uint8_t tok)
{
    if (!out_buf || !out_len || out_cap == 0u) return -1;
    if (*out_len + 1u < out_cap) {
        out_buf[*out_len] = (char)tok;
        (*out_len)++;
        out_buf[*out_len] = '\0';
    }
    return 0;
}

/* Snapshot the decode-time KV cache (Ball attention rings or MLA latent rings)
 * into an fp16 shadow, returning the number of elements written and the worst
 * relative quantization error so callers can bound divergence and fall back. */
static size_t wubu_decode_fp16_kv_snapshot(const WuBuState *st, const WuBuConfig *cfg,
                                           uint16_t *dst, size_t cap,
                                           double *out_max_rel_err)
{
    if (!st || !cfg || !dst || cap == 0u) return 0u;
    const size_t slots = st->n_state_slots;
    size_t n = 0u;
    double max_err = 0.0, max_abs = 1e-6;

#define WUBU_STORE_FP16(val) do { \
        const float _v = (val); \
        const uint16_t _h = wubu_f32_to_fp16(_v); \
        if (n < cap) dst[n++] = _h; \
        const double _e = fabs((double)wubu_fp16_to_f32(_h) - (double)_v); \
        const double _a = fabs((double)_v); \
        if (_e > max_err) max_err = _e; \
        if (_a > max_abs) max_abs = _a; \
    } while (0)

    if (st->attn_slots && cfg->attn_window > 0u) {
        const size_t W = (size_t)cfg->attn_window;
        const size_t D = (size_t)cfg->d_model;
        for (size_t s = 0u; s < slots; s++) {
            const WuBuBallAttnSlotState *slot = &st->attn_slots[s];
            const size_t cnt = (slot->count < W) ? (size_t)slot->count : W;
            if (slot->k_ring) for (size_t i = 0u; i < cnt * D; i++) WUBU_STORE_FP16(slot->k_ring[i]);
            if (slot->v_ring) for (size_t i = 0u; i < cnt * D; i++) WUBU_STORE_FP16(slot->v_ring[i]);
            if (slot->k_nest) for (size_t i = 0u; i < D; i++) WUBU_STORE_FP16(slot->k_nest[i]);
            if (slot->v_nest) for (size_t i = 0u; i < D; i++) WUBU_STORE_FP16(slot->v_nest[i]);
        }
    }
    if (st->mla_slots && cfg->mla_rank > 0u) {
        const size_t R = (size_t)cfg->mla_rank;
        const size_t RR = (size_t)cfg_mla_rope_dim(cfg);
        const size_t W = (cfg->attn_window > 0u) ? (size_t)cfg->attn_window
                                                 : (cfg->ctx_len > 0u ? (size_t)cfg->ctx_len : 1u);
        for (size_t s = 0u; s < slots; s++) {
            const WuBuMlaSlotState *slot = &st->mla_slots[s];
            const size_t cnt = (slot->count < W) ? (size_t)slot->count : W;
            if (slot->latent_ring) for (size_t i = 0u; i < cnt * R; i++) WUBU_STORE_FP16((float)slot->latent_ring[i]);
            if (slot->krope_ring) for (size_t i = 0u; i < cnt * RR; i++) WUBU_STORE_FP16((float)slot->krope_ring[i]);
        }
    }
    if (n == 0u && st->h_state && slots > 0u && cfg->d_model > 0u) {
        const size_t total = slots * (size_t)cfg->d_model;
        for (size_t i = 0u; i < total; i++) WUBU_STORE_FP16(st->h_state[i]);
    }
#undef WUBU_STORE_FP16
    if (out_max_rel_err) *out_max_rel_err = max_err / max_abs;
    return n;
}

static int wubu_decode_next(WuBuDecodeMachine *dm, double temperature, double top_p,
                            uint8_t *out_tok)
{
    if (!dm || !dm->ready || !out_tok) return -1;
    if (!isfinite(dm->lm_scale) || !isfinite(temperature) || !isfinite(top_p)) return -2;
    if (wubu_decode_stopped(dm)) return -4;
    const size_t V = dm->m->cfg.vocab_size;
    float *scaled = dm->scaled_buf ? dm->scaled_buf : dm->scaled;
    if (dm->lm_scale != 1.0) {
        for (size_t v = 0u; v < V; v++) scaled[v] = (float)((double)dm->logits[v] * dm->lm_scale);
    } else {
        memcpy(scaled, dm->logits, V * sizeof(float));
    }
    if (dm->fp16_mode && dm->arena && dm->arena->fp16_logits) {
        double max_abs = 1e-6, max_err = 0.0;
        for (size_t v = 0u; v < V; v++) {
            const float orig = scaled[v];
            const uint16_t h = wubu_f32_to_fp16(orig);
            dm->arena->fp16_logits[v] = h;
            const float r = wubu_fp16_to_f32(h);
            const double e = fabs((double)r - (double)orig);
            const double a = fabs((double)orig);
            if (e > max_err) max_err = e;
            if (a > max_abs) max_abs = a;
            scaled[v] = r;
        }
        dm->fp16_max_rel_err = max_err / max_abs;
        if (!(dm->fp16_max_rel_err <= WUBU_DECODE_FP16_MAX_REL_ERR)) {
            dm->fp16_fallback = true;
            dm->fp16_mode = false;
            if (dm->lm_scale != 1.0) {
                for (size_t v = 0u; v < V; v++) scaled[v] = (float)((double)dm->logits[v] * dm->lm_scale);
            } else {
                memcpy(scaled, dm->logits, V * sizeof(float));
            }
        }
    }
    if (dm->m->logit_bias_fn) {
        (void)dm->m->logit_bias_fn(dm->m->logit_bias_user, dm->bias_ctx,
                                   dm->bias_len, dm->m->logit_bias_gain,
                                   scaled, (uint32_t)V);
    }
    wubu_decode_apply_guards(dm, scaled, V);
    int rc = sample_logits(scaled, V, temperature, top_p, &dm->rng, out_tok);
    if (rc != 0) return rc;
    wubu_step_token(dm->m, &dm->st, *out_tok, dm->logits);
    wubu_decode_bias_push(dm, *out_tok);
    dm->steps++;
    wubu_decode_guards_observe(dm, *out_tok);
    wubu_decode_drift_step(dm);
    if (dm->fp16_mode && dm->arena && dm->arena->fp16_kv) {
        double rel = 0.0;
        dm->kv_elems_written = wubu_decode_fp16_kv_snapshot(&dm->st, &dm->m->cfg,
                                                            dm->arena->fp16_kv,
                                                            dm->arena->kv_elems, &rel);
        dm->kv_fp16_max_rel_err = rel;
        if (!(rel <= WUBU_DECODE_KV_FP16_MAX_REL_ERR)) {
            dm->fp16_fallback = true;
            dm->fp16_mode = false;
        }
    }
    return 0;
}

/* Step a batch of independent decode requests over one shared arena. Each
 * request keeps its own model state; only the scratch is reused, bounding peak
 * RSS and keeping the sampling loop cache-resident. */
static int wubu_decode_batch_step(WuBuDecodeMachine *const *dms, uint32_t n,
                                  double temperature, double top_p,
                                  uint8_t *out_toks, uint32_t *out_produced)
{
    if (!dms || n == 0u || !out_toks) return -1;
    int rc = 0;
    uint32_t produced = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        uint8_t tok = 0u;
        int r = wubu_decode_next(dms[i], temperature, top_p, &tok);
        if (r == 0) {
            out_toks[i] = tok;
            produced++;
        } else {
            out_toks[i] = 0u;
            if (rc == 0) rc = r;
        }
    }
    if (out_produced) *out_produced = produced;
    return rc;
}

void wubu_model_set_logit_bias(WuBuModel *m, WuBuLogitBiasFn fn, void *user,
                               double gain, uint32_t ctx_window)
{
    if (!m) return;
    m->logit_bias_fn = fn;
    m->logit_bias_user = user;
    m->logit_bias_gain = (fn && isfinite(gain)) ? gain : 0.0;
    m->logit_bias_ctx_window = (fn && ctx_window > 0u) ? ctx_window : 0u;
}

static int wubu_generation_limit(const WuBuModel *m, uint64_t requested)
{
    uint64_t cap = m->cfg.max_gen;
    if (cap == 0u) cap = (uint64_t)m->cfg.ctx_len * (uint64_t)m->cfg.ctx_len;
    if (cap == 0u) cap = 1u;
    return requested <= cap ? 0 : -5;
}

/* GAP-0588: single threshold snapshot for every decode entry point. All bound
 * values are read from WuBuConfig (populated by the CLI --max-gen /
 * --lm-output-scale overrides) and range-validated; nothing is hardcoded in
 * wubu_generate / wubu_generate_stream / wubu_generate_speculative. */
static bool wubu_decode_fp16_requested(void)
{
    const char *env = getenv("WUBU_DECODE_FP16");
    return env != NULL && env[0] == '1';
}

typedef struct {
    uint32_t max_new_tokens;
    uint32_t queue_cap;
    double   lm_output_scale;
    bool     fp16_enabled;
} WuBuDecodeThresholds;

static bool wubu_decode_thresholds_from_cfg(const WuBuConfig *cfg, WuBuDecodeThresholds *out)
{
    if (!cfg || !out) return false;
    memset(out, 0, sizeof(*out));
    uint64_t cap = cfg->max_gen;
    if (cap == 0u) cap = (uint64_t)cfg->ctx_len * (uint64_t)cfg->ctx_len;
    if (cap == 0u) cap = 1u;
    if (cap > (uint64_t)UINT32_MAX) cap = (uint64_t)UINT32_MAX;
    out->max_new_tokens = (uint32_t)cap;
    out->queue_cap = WUBU_DECODE_QUEUE_CAP;
    out->lm_output_scale = (cfg->lm_output_scale > 0.0f &&
                            fabsf(cfg->lm_output_scale - 1.0f) > 1e-6f)
                         ? (double)cfg->lm_output_scale : 1.0;
    if (!isfinite(out->lm_output_scale) || out->lm_output_scale <= 0.0 ||
        out->lm_output_scale > 1e6) return false;
    out->fp16_enabled = wubu_decode_fp16_requested();
    return true;
}

/* GAP-0582: wubu_generate rejects non-finite temperature/top_p (isfinite).
 * GAP-0585/GAP-0586: all generation entry points share the unified decode
 * state machine (cancellation token + bounded queue), a 64-byte-aligned
 * caller arena, the SIMD logit scan (AVX2/AVX-512F dispatch) and the optional
 * fp16 logit+KV shadow with f32 fallback. */
int wubu_generate(const WuBuModel *m,
                       const char *prompt,
                       int max_new_tokens,
                       double temperature,
                       double top_p,
                       uint64_t seed,
                       char *out_buf,
                       size_t out_buf_cap,
                       double *out_tok_per_sec)
{
    if (!wubu_model_runtime_valid(m) || !prompt || !out_buf || out_buf_cap == 0u || max_new_tokens < 0) return -1;
    if (!isfinite(temperature) || !isfinite(top_p)) return -2;
    if (wubu_generation_limit(m, (uint64_t)max_new_tokens) != 0) return -5;
    WuBuDecodeThresholds thr;
    if (!wubu_decode_thresholds_from_cfg(&m->cfg, &thr)) return -2;
    if ((uint64_t)max_new_tokens > (uint64_t)thr.max_new_tokens) return -5;
    WuBuDecodeArena arena;
    memset(&arena, 0, sizeof(arena));
    const bool fp16 = thr.fp16_enabled;
    const size_t kv_elems = fp16 ? wubu_decode_kv_elems(&m->cfg) : 0u;
    if (wubu_decode_arena_init(&arena, m->cfg.vocab_size, kv_elems, fp16) != 0) return -1;
    WuBuDecodeMachine dm;
    int rc = wubu_decode_begin_arena(&dm, m, prompt, seed, 0x47454E4552415445ULL, &arena);
    if (rc != 0) { wubu_decode_arena_free(&arena); return rc; }
    size_t out_len = 0u;
    wubu_decode_copy_prompt(prompt, out_buf, out_buf_cap, &out_len);
    double t0 = now_sec();
    size_t total_steps = (dm.prompt_len == 0u) ? 1u : dm.prompt_len;

    for (int i = 0; i < max_new_tokens; i++) {
        uint8_t next_tok = 0u;
        rc = wubu_decode_next(&dm, temperature, top_p, &next_tok);
        if (rc != 0) break;
        wubu_decode_emit_buf(out_buf, out_buf_cap, &out_len, next_tok);
        total_steps++;
    }
    out_buf[out_len] = '\0';
    double dt = now_sec() - t0;
    if (out_tok_per_sec) *out_tok_per_sec = (rc == 0 && dt > 1e-9) ? ((double)total_steps / dt) : 0.0;
    wubu_decode_end(&dm);
    wubu_decode_arena_free(&arena);
    return rc;
}

/* ---------------- Causal dynamic byte-patch segmentation (strictly causal) ---------------- */
static double wubu_entropy_counts(const uint32_t *counts, size_t n)
{
    double tot = 0.0;
    for (size_t i = 0; i < n; i++) tot += (double)counts[i];
    if (tot <= 0.0) return 0.0;
    double h = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (counts[i] == 0u) continue;
        double p = (double)counts[i] / tot;
        h -= p * log(p);
    }
    return h;
}

static int wubu_is_ws_or_punct(uint8_t b)
{
    if (b == 0x20u || b == 0x09u || b == 0x0au || b == 0x0du) return 1;
    if (b < 0x20u || b == 0x7fu) return 1;
    switch (b) {
        case '.': case ',': case ';': case ':': case '!': case '?':
        case '(': case ')': case '[': case ']': case '{': case '}':
        case '"': case '\'': case '-': case '_': case '/': case '\\':
        case '|': case '<': case '>': case '=': case '+': case '*':
        case '&': case '%': case '$': case '#': case '@': case '~':
            return 1;
        default:
            return 0;
    }
}

size_t wubu_compute_patch_boundaries(const WuBuConfig *cfg, const uint8_t *tokens,
                                     size_t T, uint8_t *out_boundaries)
{
    if (!cfg || !tokens || !out_boundaries || T == 0u) return 0u;
    uint32_t max_len = (cfg->patch_max_len > 0u) ? cfg->patch_max_len
                      : (cfg->patch_size > 0u ? cfg->patch_size : 1u);
    if (max_len == 0u) max_len = 1u;
    uint32_t min_len = (cfg->patch_min_len > 0u) ? cfg->patch_min_len : 1u;
    if (min_len == 0u) min_len = 1u;
    if (min_len > max_len) min_len = max_len;
    double beta = (double)cfg->patch_ent_ema;
    if (beta < 0.0) beta = 0.0;
    if (beta > 0.99) beta = 0.99;

    uint32_t uni[256];
    uint32_t bih[256];
    memset(uni, 0, sizeof(uni));
    memset(bih, 0, sizeof(bih));
    double ema_ent = 0.0;
    size_t patches = 0u;
    size_t last_start = 0u;
    uint8_t prev = 0u;
    double prev_score = 1e30;

    for (size_t t = 0; t < T; t++) {
        uint8_t cur = tokens[t];
        double h1 = wubu_entropy_counts(uni, 256u);
        double h2 = wubu_entropy_counts(bih, 256u);
        double ent = 0.5 * (h1 + h2);
        if (t == 0u) ema_ent = ent;
        else ema_ent = beta * ema_ent + (1.0 - beta) * ent;

        double p_cur = ((double)uni[cur] + 1.0) / ((double)t + 256.0);
        double surprise = -log(p_cur);
        /* Static bigram entropy warmup prior (W2500-1003) */
        if (cfg->patch_bigram_ent != 0u && t > 0u) {
            uint32_t bidx0 = (((uint32_t)prev * 131u) ^ (uint32_t)cur) & 255u;
            double p_bi = ((double)bih[bidx0] + 0.5) / ((double)t + 128.0);
            double prior = (prev == ' ' || prev == '\n' || wubu_is_ws_or_punct(prev)) ? 1.25 : 0.75;
            surprise = 0.5 * surprise + 0.5 * (-log(p_bi) * prior);
        }
        double score = surprise - ema_ent;
        if (wubu_is_ws_or_punct(cur)) score += (double)cfg->patch_ws_bias;
        /* Per-batch entropy quantile threshold shift (W2500-1005) */
        if (cfg->patch_ent_quantile > 0.0f && cfg->patch_ent_quantile < 1.0f) {
            double q = (double)cfg->patch_ent_quantile;
            double q_shift = (q - 0.5) * 2.0;
            score -= q_shift;
        }

        int cut = (t == 0u) ? 1 : (score > 0.0 ? 1 : 0);
        /* W2500-1036: deterministic FNV-1a tiebreak for equal-entropy adjacent candidates */
        if (cfg->patch_hash_tiebreak != 0u && t > 0u && fabs(score - prev_score) < 1e-6) {
            cut = (int)(wubu_patch_tiebreak_hash((uint32_t)t, (uint32_t)cfg->patch_size) & 1u);
        }
        prev_score = score;
        size_t since = t - last_start;
        if (t > 0u) {
            if (since >= (size_t)max_len) cut = 1;
            else if (since < (size_t)min_len) cut = 0;
        }
        /* W2500-1040: constant-run patch merging guard keeps a repeated byte run together */
        if (cfg->patch_const_guard != 0u && cut && t > 0u && since < (size_t)max_len) {
            uint8_t b0 = tokens[last_start];
            int same = 1;
            for (size_t k = last_start + 1u; k <= t; k++) {
                if (tokens[k] != b0) { same = 0; break; }
            }
            if (same) cut = 0;
        }
        if (cfg->patch_utf8_align != 0u) {
            if ((cur & 0xC0u) == 0x80u) cut = 0;
            else if (cur >= 0xC0u) cut = 1;
        }
        if (t == 0u) cut = 1;
        if (cut) {
            out_boundaries[t] = 1u;
            patches++;
            last_start = t;
        } else {
            out_boundaries[t] = 0u;
        }

        if (t > 0u) {
            uint32_t bidx = (((uint32_t)prev * 131u) ^ (uint32_t)cur) & 255u;
            bih[bidx]++;
        }
        uni[cur]++;
        prev = cur;
    }
    return patches;
}

/* ---------------- Self-speculative MTP draft-and-verify decoding ---------------- */
static int wubu_mtp_draft_tokens(const WuBuModel *m, const float *trunk_h,
                                 uint8_t cur_tok, uint8_t *drafts, int max_draft)
{
    const size_t D = m->cfg.d_model;
    const size_t V = m->cfg.vocab_size;
    const int K = (int)m->cfg.mtp_steps;
    if (K <= 1 || m->off_mtp == 0u || !trunk_h || max_draft <= 0) return 0;
    const bool lm_factor = (m->cfg.tie_embeddings == 0u && m->cfg.lm_rank > 0u && m->off_lm_up != SIZE_MAX);

    float hcur[1024], hn[1024], cat[2048], z[1024], hm[1024];
    memcpy(hcur, trunk_h, D * sizeof(float));
    uint8_t in_tok = cur_tok;
    int nd = 0;
    for (int k = 0; k + 1 < K && nd < max_draft; k++) {
        const float *hp = m->params + m->off_mtp + (size_t)k * m->mtp_stride;
        rmsnorm_fwd(hcur, hp + m->mo_ln, hn, NULL, 1, D, m->cfg.fastpath);
        memcpy(cat, hn, D * sizeof(float));
        float in_map[1024];
        const float *in_e = wubu_emb_row_view(m, (size_t)in_tok, in_map, D);
        memcpy(cat + D, in_e, D * sizeof(float));
        matvec_f32(hp + m->mo_w_proj, cat, z, D, 2u * D);
        for (size_t j = 0; j < D; j++) {
            double zv = (double)z[j];
            hm[j] = (float)(zv * sigmoid_d(zv));
        }
        float lg[256];
        if (m->cfg.mtp_tie_head != 0u) {
            if (lm_factor) {
                const size_t rlm = (size_t)m->cfg.lm_rank;
                float rank_buf[rlm];
                matvec_f32(m->params + m->off_lm_up, hm, rank_buf, rlm, D);
                matvec_f32(m->params + m->off_lm_dn, rank_buf, lg, V, rlm);
            } else if (wubu_ep_readout_on(&m->cfg)) {
                (void)wubu_ep_lm_head_vec(m, hm, lg);
            } else {
                matvec_f32(m->params + m->off_lm_w, hm, lg, V, D);
            }
            const float *lb = m->params + m->off_lm_b;
            for (size_t v = 0; v < V; v++) lg[v] += lb[v];
        } else {
            matvec_f32(hp + m->mo_w_head, hm, lg, V, D);
            const float *bias = hp + m->mo_bias;
            for (size_t v = 0; v < V; v++) lg[v] += bias[v];
        }
        int best = 0;
        for (size_t v = 1; v < V; v++) if (lg[v] > lg[best]) best = (int)v;
        drafts[nd++] = (uint8_t)best;
        if (m->cfg.mtp_seq != 0u) memcpy(hcur, hm, D * sizeof(float));
        in_tok = (uint8_t)best;
    }
    return nd;
}

int wubu_generate_speculative(const WuBuModel *m, const char *prompt, int max_new_tokens,
                              char *out_buf, size_t out_buf_cap,
                              double *out_tok_per_sec, double *out_accept_rate)
{
    if (m && !isfinite(m->cfg.lm_output_scale)) return -2;
    if (!wubu_model_runtime_valid(m) || !prompt || !out_buf || out_buf_cap == 0u || max_new_tokens < 0) return -1;
    if (wubu_generation_limit(m, (uint64_t)max_new_tokens) != 0) return -5;
    WuBuDecodeThresholds thr;
    if (!wubu_decode_thresholds_from_cfg(&m->cfg, &thr)) return -2;
    if ((uint64_t)max_new_tokens > (uint64_t)thr.max_new_tokens) return -5;
    WuBuDecodeArena arena;
    memset(&arena, 0, sizeof(arena));
    const bool fp16 = thr.fp16_enabled;
    const size_t kv_elems = fp16 ? wubu_decode_kv_elems(&m->cfg) : 0u;
    if (wubu_decode_arena_init(&arena, m->cfg.vocab_size, kv_elems, fp16) != 0) return -1;
    WuBuDecodeMachine dm;
    int rc = wubu_decode_begin_arena(&dm, m, prompt, 0x53504543554C4154ULL,
                                     0x53504543554C4154ULL, &arena);
    if (rc != 0) { wubu_decode_arena_free(&arena); return rc; }
    size_t out_len = 0u;
    wubu_decode_copy_prompt(prompt, out_buf, out_buf_cap, &out_len);
    double t0 = now_sec();
    size_t total_steps = (dm.prompt_len == 0u) ? 1u : dm.prompt_len;

    int generated = 0;
    uint64_t drafted_total = 0, accepted_total = 0;
    const int Kmtp = (int)m->cfg.mtp_steps;
    uint8_t drafts[WUBU_MODEL_MAX_MTP_STEPS];
    while (generated < max_new_tokens && rc == 0) {
        if (wubu_decode_stopped(&dm)) { rc = -4; break; }
        uint8_t next = 0u;
        rc = wubu_decode_next(&dm, 0.0, 1.0, &next);
        if (rc != 0) break;
        int nd = wubu_mtp_draft_tokens(m, dm.st.last_hidden, next, drafts, Kmtp - 1);
        wubu_decode_emit_buf(out_buf, out_buf_cap, &out_len, next);
        generated++;
        total_steps++;
        for (int j = 0; j < nd && generated < max_new_tokens; j++) {
            if (wubu_decode_stopped(&dm)) { rc = -4; break; }
            /* SIMD logit scan (AVX2/AVX-512F dispatch) for draft verification. */
            int bb = wubu_logit_argmax(dm.logits, m->cfg.vocab_size);
            if (bb < 0) bb = 0;
            drafted_total++;
            if ((uint8_t)bb == drafts[j]) {
                accepted_total++;
                wubu_decode_emit_buf(out_buf, out_buf_cap, &out_len, drafts[j]);
                wubu_step_token(m, &dm.st, drafts[j], dm.logits);
                generated++;
                total_steps++;
            } else {
                break;
            }
        }
    }
    out_buf[out_len] = '\0';
    double dt = now_sec() - t0;
    if (out_tok_per_sec) *out_tok_per_sec = (rc == 0 && dt > 1e-9) ? ((double)total_steps / dt) : 0.0;
    if (out_accept_rate) *out_accept_rate = (drafted_total > 0u) ? ((double)accepted_total / (double)drafted_total) : 0.0;
    wubu_decode_end(&dm);
    wubu_decode_arena_free(&arena);
    return rc;
}
/* ---------------- Self-Describing .wubu Format (KV Metadata + Named Tensors + Warm-Start) ---------------- */
typedef enum {
    WUBU_KV_U32     = 1u,
    WUBU_KV_F32     = 2u,
    WUBU_KV_F64     = 3u,
    WUBU_KV_STR     = 4u,
    WUBU_KV_U64     = 5u,
    WUBU_KV_F32_ARR = 6u
} WuBuKvType;

/* W2500-2020: Core required-KV presence bitmask */
enum {
    WUBU_CORE_KV_N_LAYERS      = (1u << 0),
    WUBU_CORE_KV_D_MODEL       = (1u << 1),
    WUBU_CORE_KV_D_FF          = (1u << 2),
    WUBU_CORE_KV_VOCAB_SIZE    = (1u << 3),
    WUBU_CORE_KV_CTX_LEN       = (1u << 4),
    WUBU_CORE_KV_EUCLIDEAN     = (1u << 5),
    WUBU_CORE_KV_N_LOOPS       = (1u << 6),
    WUBU_CORE_KV_HAS_OPT_STATE = (1u << 7),
    WUBU_CORE_KV_ALL           = 0xFFu
};

typedef struct {
    char     magic[8];        /* "WUBU   " */
    uint32_t n_kv;
    uint32_t n_tensors;
    uint64_t step;
    uint64_t tokens_seen;
    double   best_val_bpc;
    double   last_train_loss;
    uint64_t fnv1a_checksum;  /* FNV-1a over header (with checksum=0) + KV section + Named Tensor section */
} WuBuSelfDescHeader;

typedef struct {
    char    name[64];
    float  *ptr;
    size_t  n_elems;
    bool    is_opt;
    bool    loaded;
} WuBuTensorRef;

typedef struct {
    uint64_t byte_offset;
    uint64_t n_elems;
    uint32_t crc32c;
    uint32_t quantization;
} WuBuTensorDescriptor;

_Static_assert(sizeof(WuBuTensorDescriptor) == 24u,
               "WuBuTensorDescriptor must have a stable wire size");

/* CRC-verified section table appended after the named-tensor stream. */
typedef struct {
    uint32_t tag;
    uint32_t reserved;
    uint64_t byte_offset;
    uint64_t byte_length;
    uint32_t crc32c;
    uint32_t reserved2;
} WuBuCheckpointSection;

typedef struct {
    uint64_t magic;
    uint32_t n_sections;
    uint32_t reserved;
    WuBuCheckpointSection sections[2];
} WuBuCheckpointSectionTable;

#define WUBU_CKPT_SECTION_MAGIC   0x5742554255534543ULL
#define WUBU_CKPT_SECTION_KV      1u
#define WUBU_CKPT_SECTION_TENSORS 2u

_Static_assert(sizeof(WuBuCheckpointSection) == 32u,
               "WuBuCheckpointSection must have a stable wire size");
_Static_assert(sizeof(WuBuCheckpointSectionTable) == 80u,
               "WuBuCheckpointSectionTable must have a stable wire size");

typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;
} WuBuByteBuf;

static int bb_append(WuBuByteBuf *b, const void *src, size_t n)
{
    if (n == 0u) return 0;
    if (b->len + n > b->cap) {
        size_t new_cap = b->cap ? b->cap * 2u : 4096u;
        while (new_cap < b->len + n) new_cap *= 2u;
        uint8_t *p = (uint8_t *)realloc(b->data, new_cap);
        if (!p) return -1;
        b->data = p;
        b->cap  = new_cap;
    }
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return 0;
}

static int bb_append_kv(WuBuByteBuf *b, const char *key, WuBuKvType type,
                        const void *val, uint32_t val_len, uint32_t *kv_count)
{
    uint32_t klen = (uint32_t)strlen(key);
    uint32_t t    = (uint32_t)type;
    if (bb_append(b, &klen, sizeof(klen)) != 0) return -1;
    if (bb_append(b, key, klen) != 0) return -1;
    if (bb_append(b, &t, sizeof(t)) != 0) return -1;
    if (bb_append(b, &val_len, sizeof(val_len)) != 0) return -1;
    if (bb_append(b, val, val_len) != 0) return -1;
    (*kv_count)++;
    return 0;
}

static size_t max_model_tensor_refs(const WuBuConfig *cfg)
{
    size_t n_w = 10u + 48u * (size_t)cfg->n_layers;
    if (cfg->mla_rank > 0u) n_w += 4u * (size_t)cfg->n_layers;
    if (cfg->mtp_steps > 1u) n_w += 4u * (size_t)(cfg->mtp_steps - 1u);
    if (wubu_patch_enabled(cfg)) n_w += 12u;
    if (cfg->ngram_buckets > 0u) n_w += 1u;
    return 3u * n_w + 16u;
}

static size_t collect_model_tensors(WuBuModel *m, bool include_opt,
                                    WuBuTensorRef *out, size_t cap)
{
    const size_t V = m->cfg.vocab_size;
    const size_t D = m->cfg.d_model;
    const size_t H = m->cfg.n_heads;
    const size_t F = m->cfg.d_ff;
    const size_t L = wubu_phys_layers(&m->cfg);
    size_t n = 0u;

    #define ADD_TENSOR(tname, offset, nelems) do { \
        if (n < cap) { \
            snprintf(out[n].name, sizeof(out[n].name), "%s", (tname)); \
            out[n].ptr     = m->params + (offset); \
            out[n].n_elems = (nelems); \
            out[n].is_opt  = false; \
            out[n].loaded  = false; \
            n++; \
        } \
    } while (0)

    ADD_TENSOR("tok_emb", m->off_emb,  V * D);
    ADD_TENSOR("ln_f",    m->off_ln_f, D);
    if (m->cfg.tie_embeddings == 0u && m->cfg.geodesic_decode == 0u) {
        if (m->cfg.lm_rank > 0u && m->off_lm_up != SIZE_MAX) {
            ADD_TENSOR("lm_head_up", m->off_lm_up, (size_t)m->cfg.lm_rank * D);
            ADD_TENSOR("lm_head_dn", m->off_lm_dn, V * (size_t)m->cfg.lm_rank);
        } else {
            ADD_TENSOR("lm_head", m->off_lm_w, V * D);
        }
    }
    ADD_TENSOR("lm_bias", m->off_lm_b, V);
    if (m->off_geo_tau != SIZE_MAX) {
        ADD_TENSOR("geo_tau", m->off_geo_tau, 1u);
    }
    if (m->off_lorentz_mix != SIZE_MAX && m->off_lorentz_scale != SIZE_MAX) {
        ADD_TENSOR("lorentz_mix",   m->off_lorentz_mix,   1u);
        ADD_TENSOR("lorentz_scale", m->off_lorentz_scale, 1u);
    }
    if (m->off_bigram_emb != SIZE_MAX) {
        ADD_TENSOR("bigram_emb", m->off_bigram_emb, 1024u * D);
    }
    if (m->off_radial_proj != SIZE_MAX) {
        uint32_t rl = (m->cfg.radial_tower_levels > 0u) ? m->cfg.radial_tower_levels : 4u;
        if (rl > WUBU_RADIAL_TOWER_MAX_LEVELS) rl = WUBU_RADIAL_TOWER_MAX_LEVELS;
        ADD_TENSOR("radial_proj", m->off_radial_proj, D * (size_t)rl);
        if (m->off_radial_pos != SIZE_MAX) {
            const size_t rctx = (size_t)(m->cfg.ctx_len > 0u ? m->cfg.ctx_len : 1u);
            ADD_TENSOR("radial_pos", m->off_radial_pos, rctx * (size_t)rl);
        }
    }
    if (m->off_flow_w != SIZE_MAX) {
        ADD_TENSOR("flow_w",  m->off_flow_w,  D * D);
        ADD_TENSOR("flow_b",  m->off_flow_b,  D);
        ADD_TENSOR("flow_wt", m->off_flow_wt, D);
    }
    if (m->off_ngram_emb != SIZE_MAX) {
        ADD_TENSOR("ngram_emb", m->off_ngram_emb, 3u * (size_t)m->cfg.ngram_buckets * D);
    }
    if (m->off_loop_res_w != SIZE_MAX) {
        ADD_TENSOR("loop_res_w", m->off_loop_res_w, (size_t)m->cfg.n_loops);
    }
    for (size_t l = 0; l < L; l++) {
        size_t base = m->off_layers + l * m->layer_stride;
        char nm[64];
        snprintf(nm, sizeof(nm), "L%zu.ln1",     l); ADD_TENSOR(nm, base + m->lo_ln1,     D);
        snprintf(nm, sizeof(nm), "L%zu.conv_w",  l); ADD_TENSOR(nm, base + m->lo_conv_w,  D * WUBU_MODEL_CONV_K);
        snprintf(nm, sizeof(nm), "L%zu.conv_b",  l); ADD_TENSOR(nm, base + m->lo_conv_b,  D);
        snprintf(nm, sizeof(nm), "L%zu.w_in",    l); ADD_TENSOR(nm, base + m->lo_w_in,    D * D);
        snprintf(nm, sizeof(nm), "L%zu.w_decay", l); ADD_TENSOR(nm, base + m->lo_w_decay, D * D);
        snprintf(nm, sizeof(nm), "L%zu.b_decay", l); ADD_TENSOR(nm, base + m->lo_b_decay, D);
        snprintf(nm, sizeof(nm), "L%zu.w_out",   l); ADD_TENSOR(nm, base + m->lo_w_out,   D * D);
        snprintf(nm, sizeof(nm), "L%zu.c_raw",   l); ADD_TENSOR(nm, base + m->lo_alpha_c, 1u);
        snprintf(nm, sizeof(nm), "L%zu.ln2",     l); ADD_TENSOR(nm, base + m->lo_ln2,     D);
        snprintf(nm, sizeof(nm), "L%zu.w_gate",  l); ADD_TENSOR(nm, base + m->lo_w_gate,  F * D);
        snprintf(nm, sizeof(nm), "L%zu.w_up",    l); ADD_TENSOR(nm, base + m->lo_w_up,    F * D);
        snprintf(nm, sizeof(nm), "L%zu.w_down",  l); ADD_TENSOR(nm, base + m->lo_w_down,  D * F);
        if (m->lo_nest_rot != SIZE_MAX) {
            snprintf(nm, sizeof(nm), "L%zu.nest_rot", l);
            ADD_TENSOR(nm, base + m->lo_nest_rot, wubu_nest_rot_param_count((int)D));
        }
        if (m->lo_tangent_flow != SIZE_MAX) {
            snprintf(nm, sizeof(nm), "L%zu.tangent_flow", l);
            ADD_TENSOR(nm, base + m->lo_tangent_flow,
                       wubu_tangent_flow_param_count((int)D,
                           (int)tangent_flow_rank_eff(&m->cfg, D)));
        }
        if (m->cfg.delta_mem != 0u) {
            const size_t R  = effective_delta_rank(&m->cfg);
            const size_t DR = H * R;
            snprintf(nm, sizeof(nm), "L%zu.delta.w_k", l); ADD_TENSOR(nm, base + m->lo_delta_wk, DR * D);
            snprintf(nm, sizeof(nm), "L%zu.delta.w_q", l); ADD_TENSOR(nm, base + m->lo_delta_wq, DR * D);
            snprintf(nm, sizeof(nm), "L%zu.delta.w_v", l); ADD_TENSOR(nm, base + m->lo_delta_wv, DR * D);
            snprintf(nm, sizeof(nm), "L%zu.delta.w_a", l); ADD_TENSOR(nm, base + m->lo_delta_wa, H * D);
            snprintf(nm, sizeof(nm), "L%zu.delta.b_a", l); ADD_TENSOR(nm, base + m->lo_delta_ba, H);
            snprintf(nm, sizeof(nm), "L%zu.delta.w_b", l); ADD_TENSOR(nm, base + m->lo_delta_wb, H * D);
            snprintf(nm, sizeof(nm), "L%zu.delta.b_b", l); ADD_TENSOR(nm, base + m->lo_delta_bb, H);
            snprintf(nm, sizeof(nm), "L%zu.delta.w_o", l); ADD_TENSOR(nm, base + m->lo_delta_wo, D * DR);
        }
        if (m->cfg.attn_window > 0u) {
            snprintf(nm, sizeof(nm), "L%zu.attn_ln",     l); ADD_TENSOR(nm, base + m->lo_ln_attn,       D);
            snprintf(nm, sizeof(nm), "L%zu.attn_w_q",    l); ADD_TENSOR(nm, base + m->lo_w_q,           D * D);
            snprintf(nm, sizeof(nm), "L%zu.attn_w_k",    l); ADD_TENSOR(nm, base + m->lo_w_k,           D * D);
            snprintf(nm, sizeof(nm), "L%zu.attn_w_v",    l); ADD_TENSOR(nm, base + m->lo_w_v,           D * D);
            snprintf(nm, sizeof(nm), "L%zu.attn_w_o",    l); ADD_TENSOR(nm, base + m->lo_w_o,           D * D);
            snprintf(nm, sizeof(nm), "L%zu.attn_c_raw",  l); ADD_TENSOR(nm, base + m->lo_alpha_c_attn,  1u);
            snprintf(nm, sizeof(nm), "L%zu.attn_beta",   l); ADD_TENSOR(nm, base + m->lo_log_beta_attn, m->cfg.n_heads);
            if (m->cfg.mla_rank > 0u && m->lo_mla_w_dkv != SIZE_MAX) {
                const size_t RR = (size_t)cfg_mla_rope_dim(&m->cfg);
                snprintf(nm, sizeof(nm), "L%zu.mla_w_dkv", l); ADD_TENSOR(nm, base + m->lo_mla_w_dkv, (size_t)m->cfg.mla_rank * D);
                snprintf(nm, sizeof(nm), "L%zu.mla_w_uk",  l); ADD_TENSOR(nm, base + m->lo_mla_w_uk,  D * (size_t)m->cfg.mla_rank);
                snprintf(nm, sizeof(nm), "L%zu.mla_w_uv",  l); ADD_TENSOR(nm, base + m->lo_mla_w_uv,  D * (size_t)m->cfg.mla_rank);
                snprintf(nm, sizeof(nm), "L%zu.mla_w_kr",  l); ADD_TENSOR(nm, base + m->lo_mla_w_kr,  RR * D);
            }
            if (m->cfg.attn_qk_norm != 0u) {
                snprintf(nm, sizeof(nm), "L%zu.attn_qk_scale", l); ADD_TENSOR(nm, base + m->lo_qk_scale_attn, m->cfg.n_heads);
            }
        }
        if (m->cfg.per_head_curv != 0u) {
            snprintf(nm, sizeof(nm), "L%zu.c_heads_raw", l); ADD_TENSOR(nm, base + m->lo_alpha_c_heads, m->cfg.n_heads);
        }
        if (m->cfg.adaptive_tangent_beta != 0u) {
            snprintf(nm, sizeof(nm), "L%zu.tbeta_raw", l); ADD_TENSOR(nm, base + m->lo_tangent_beta_raw, 1u);
        }
        if (m->cfg.head_gate != 0u) {
            snprintf(nm, sizeof(nm), "L%zu.w_hgate", l); ADD_TENSOR(nm, base + m->lo_w_hgate, H * D);
            snprintf(nm, sizeof(nm), "L%zu.b_hgate", l); ADD_TENSOR(nm, base + m->lo_b_hgate, H);
        }
        if (m->cfg.value_res != 0u) {
            snprintf(nm, sizeof(nm), "L%zu.vres_alpha", l); ADD_TENSOR(nm, base + m->lo_vres_alpha, 1u);
        }
        if (m->cfg.res_scale != 0u) {
            snprintf(nm, sizeof(nm), "L%zu.res_ssm", l); ADD_TENSOR(nm, base + m->lo_res_ssm, D);
            snprintf(nm, sizeof(nm), "L%zu.res_ffn", l); ADD_TENSOR(nm, base + m->lo_res_ffn, D);
        }
        if (m->lo_diff_lambda_attn != SIZE_MAX) {
            snprintf(nm, sizeof(nm), "layer.%zu.attn.diff_lambda", l);
            ADD_TENSOR(nm, base + m->lo_diff_lambda_attn, m->cfg.n_heads / 2u);
        }
        if (m->lo_attn_mix_logit != SIZE_MAX) {
            snprintf(nm, sizeof(nm), "layer.%zu.attn.mix_logit", l);
            ADD_TENSOR(nm, base + m->lo_attn_mix_logit, 1u);
        }
        if (m->lo_shell_gate_w != SIZE_MAX) {
            snprintf(nm, sizeof(nm), "layer.%zu.shell_gate_w", l);
            ADD_TENSOR(nm, base + m->lo_shell_gate_w, m->cfg.n_heads);
        }
        if (m->lo_delta_be != SIZE_MAX) {
            snprintf(nm, sizeof(nm), "layer.%zu.delta.be", l);
            ADD_TENSOR(nm, base + m->lo_delta_be, m->cfg.n_heads);
        }
        if (m->lo_moe_proto != SIZE_MAX) {
            const size_t n_e = (size_t)m->cfg.curv_moe_experts;
            snprintf(nm, sizeof(nm), "L%zu.moe_proto", l); ADD_TENSOR(nm, base + m->lo_moe_proto, n_e * D);
            snprintf(nm, sizeof(nm), "L%zu.moe_curv",  l); ADD_TENSOR(nm, base + m->lo_moe_curv,  n_e);
        }
        if (m->lo_ssm_contraction_w != SIZE_MAX) {
            snprintf(nm, sizeof(nm), "L%zu.ssm.contraction_w", l); ADD_TENSOR(nm, base + m->lo_ssm_contraction_w, D);
            snprintf(nm, sizeof(nm), "L%zu.ssm.contraction_b", l); ADD_TENSOR(nm, base + m->lo_ssm_contraction_b, D);
            snprintf(nm, sizeof(nm), "L%zu.ssm.decay_w",       l); ADD_TENSOR(nm, base + m->lo_ssm_decay_w,       D);
            snprintf(nm, sizeof(nm), "L%zu.ssm.decay_b",       l); ADD_TENSOR(nm, base + m->lo_ssm_decay_b,       D);
            snprintf(nm, sizeof(nm), "L%zu.ssm.gate_w",        l); ADD_TENSOR(nm, base + m->lo_ssm_gate_w,        D);
            snprintf(nm, sizeof(nm), "L%zu.ssm.gate_b",        l); ADD_TENSOR(nm, base + m->lo_ssm_gate_b,        D);
            snprintf(nm, sizeof(nm), "L%zu.ssm.in_w",          l); ADD_TENSOR(nm, base + m->lo_ssm_in_w,          D);
            snprintf(nm, sizeof(nm), "L%zu.ssm.in_b",          l); ADD_TENSOR(nm, base + m->lo_ssm_in_b,          D);
            if (m->lo_ssm_nested_curv != SIZE_MAX) {
                const size_t nb = (size_t)m->cfg.nested_balls;
                snprintf(nm, sizeof(nm), "L%zu.ssm.nested_curv", l);
                ADD_TENSOR(nm, base + m->lo_ssm_nested_curv, nb);
                snprintf(nm, sizeof(nm), "L%zu.ssm.nested_gate", l);
                ADD_TENSOR(nm, base + m->lo_ssm_nested_gate, nb);
            }
        }
        if (m->lo_curv_router != SIZE_MAX) {
            size_t rpad = wubu_curv_router_pad_rows(D);
            if (rpad < 1u) rpad = 1u;
            snprintf(nm, sizeof(nm), "L%zu.curv_router", l);
            ADD_TENSOR(nm, base + m->lo_curv_router, rpad * D);
        }
    }
    if (m->cfg.mtp_steps > 1u) {
        for (uint32_t k = 0; k + 1u < m->cfg.mtp_steps; k++) {
            size_t base = m->off_mtp + (size_t)k * m->mtp_stride;
            char nm[64];
            snprintf(nm, sizeof(nm), "mtp.%u.ln",     k); ADD_TENSOR(nm, base + m->mo_ln,     D);
            snprintf(nm, sizeof(nm), "mtp.%u.w_proj", k); ADD_TENSOR(nm, base + m->mo_w_proj, D * 2u * D);
            if (m->cfg.mtp_tie_head == 0u) {
                snprintf(nm, sizeof(nm), "mtp.%u.w_head", k); ADD_TENSOR(nm, base + m->mo_w_head, V * D);
                snprintf(nm, sizeof(nm), "mtp.%u.bias",   k); ADD_TENSOR(nm, base + m->mo_bias,   V);
            }
        }
    }
    if (wubu_patch_enabled(&m->cfg)) {
        const size_t P = wubu_effective_patch_bytes(&m->cfg);
        ADD_TENSOR("patch_enc.w_in",    m->off_patch_enc_w_in,  D * D);
        ADD_TENSOR("patch_enc.c_raw",   m->off_patch_enc_c_raw, 1u);
        ADD_TENSOR("patch_enc.pos_emb", m->off_patch_enc_pos,   P * D);
        ADD_TENSOR("patch_dec.w_out",   m->off_patch_dec_w_out, D * D);
        ADD_TENSOR("patch_dec.pos_emb", m->off_patch_dec_pos,   P * D);
        if (m->off_patch_pool_w != SIZE_MAX) {
            ADD_TENSOR("patch.pool_w", m->off_patch_pool_w, D);
        }
        if (m->off_patch_ent_bias != SIZE_MAX) {
            ADD_TENSOR("patch.ent_bias", m->off_patch_ent_bias, 1u);
        }
        if (m->cfg.patch_local_rec != 0u) {
            ADD_TENSOR("patch_dec.conv_w", m->off_patch_dec_conv_w, D * WUBU_MODEL_CONV_K);
            ADD_TENSOR("patch_dec.conv_b", m->off_patch_dec_conv_b, D);
            ADD_TENSOR("patch_dec.rec_a",  m->off_patch_dec_rec_a,  D);
            ADD_TENSOR("patch_dec.w_gate", m->off_patch_dec_w_gate, D * D);
        }
    }
    #undef ADD_TENSOR

    const size_t n_weights = n;
    if (include_opt && m->opt_m && m->opt_v) {
        for (size_t i = 0; i < n_weights && n + 2u <= cap; i++) {
            size_t off = (size_t)(out[i].ptr - m->params);
            snprintf(out[n].name, sizeof(out[n].name), "opt.m.%s", out[i].name);
            out[n].ptr     = m->opt_m + off;
            out[n].n_elems = out[i].n_elems;
            out[n].is_opt  = true;
            out[n].loaded  = false;
            n++;

            snprintf(out[n].name, sizeof(out[n].name), "opt.v.%s", out[i].name);
            out[n].ptr     = m->opt_v + off;
            out[n].n_elems = out[i].n_elems;
            out[n].is_opt  = true;
            out[n].loaded  = false;
            n++;
        }
    }

    if (include_opt && m->opt_muon) {
        for (size_t l = 0; l < L; l++) {
            for (int k = 0; k < 6; k++) {
                if (n >= cap) break;
                size_t off = muon_matrix_offset(m, l, k);
                size_t rows = 0, cols = 0;
                muon_matrix_dims(m, k, &rows, &cols);
                snprintf(out[n].name, sizeof(out[n].name), "opt.muon.L%zu.%s",
                         l, k_muon_matrix_names[k]);
                out[n].ptr     = m->opt_muon + off;
                out[n].n_elems = rows * cols;
                out[n].is_opt  = true;
                out[n].loaded  = false;
                n++;
            }
        }
    }
    return n;
}

/* W2500-1753 & W2500-2030: 64-bit FNV-1a config fingerprint */
uint64_t wubu_config_fingerprint(const WuBuConfig *cfg)
{
    if (!cfg) return 0ULL;
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, &cfg->n_layers,       sizeof(cfg->n_layers));
    h = fnv1a_update(h, &cfg->d_model,        sizeof(cfg->d_model));
    h = fnv1a_update(h, &cfg->n_heads,        sizeof(cfg->n_heads));
    h = fnv1a_update(h, &cfg->d_ff,           sizeof(cfg->d_ff));
    h = fnv1a_update(h, &cfg->vocab_size,     sizeof(cfg->vocab_size));
    h = fnv1a_update(h, &cfg->ctx_len,        sizeof(cfg->ctx_len));
    h = fnv1a_update(h, &cfg->n_loops,        sizeof(cfg->n_loops));
    if (cfg->loop_all_layers != 0u)
        h = fnv1a_update(h, &cfg->loop_all_layers, sizeof(cfg->loop_all_layers));
    h = fnv1a_update(h, &cfg->euclidean_mode, sizeof(cfg->euclidean_mode));
    h = fnv1a_update(h, &cfg->attn_window,    sizeof(cfg->attn_window));
    h = fnv1a_update(h, &cfg->ball_hops,      sizeof(cfg->ball_hops));
    h = fnv1a_update(h, &cfg->ball_hop_window, sizeof(cfg->ball_hop_window));
    h = fnv1a_update(h, &cfg->ball_hop_tau,   sizeof(cfg->ball_hop_tau));
    h = fnv1a_update(h, &cfg->ball_hop_geo,   sizeof(cfg->ball_hop_geo));
    if (cfg->attn_agg == 0u) {
        h = fnv1a_update(h, &cfg->attn_agg, sizeof(cfg->attn_agg));
    }
    h = fnv1a_update(h, &cfg->delta_mem,      sizeof(cfg->delta_mem));
    h = fnv1a_update(h, &cfg->delta_rank,     sizeof(cfg->delta_rank));
    h = fnv1a_update(h, &cfg->mtp_steps,      sizeof(cfg->mtp_steps));
    h = fnv1a_update(h, &cfg->mtp_tie_head,   sizeof(cfg->mtp_tie_head));
    h = fnv1a_update(h, &cfg->mtp_seq,        sizeof(cfg->mtp_seq));
    h = fnv1a_update(h, &cfg->ngram_buckets,  sizeof(cfg->ngram_buckets));
    h = fnv1a_update(h, &cfg->patch_size,     sizeof(cfg->patch_size));
    h = fnv1a_update(h, &cfg->mla_rank,       sizeof(cfg->mla_rank));
    h = fnv1a_update(h, &cfg->mla_rope_dim,   sizeof(cfg->mla_rope_dim));
    h = fnv1a_update(h, &cfg->ssm_mask,       sizeof(cfg->ssm_mask));
    if (cfg->nested_balls > 1u) {
        h = fnv1a_update(h, &cfg->nested_balls, sizeof(cfg->nested_balls));
    }
    if (cfg->patch_mode != 0u) {
        h = fnv1a_update(h, &cfg->patch_mode, sizeof(cfg->patch_mode));
        h = fnv1a_update(h, &cfg->patch_max_bytes, sizeof(cfg->patch_max_bytes));
    }
    if (cfg->patch_ctx_scale > 0.0f) {
        h = fnv1a_update(h, &cfg->patch_ctx_scale, sizeof(cfg->patch_ctx_scale));
    }
    if (cfg->curv_moe_experts > 0u) {
        h = fnv1a_update(h, &cfg->curv_moe_experts, sizeof(cfg->curv_moe_experts));
        h = fnv1a_update(h, &cfg->curv_moe_topk, sizeof(cfg->curv_moe_topk));
        h = fnv1a_update(h, &cfg->curv_moe_euclid, sizeof(cfg->curv_moe_euclid));
    }
    if (cfg->lorentz_readout != 0u) {
        h = fnv1a_update(h, &cfg->lorentz_readout, sizeof(cfg->lorentz_readout));
        h = fnv1a_update(h, &cfg->lorentz_curv, sizeof(cfg->lorentz_curv));
    }
    if (cfg->shell_scale != 1.0f || cfg->shell_spread_lambda > 0.0f ||
        cfg->shell_schedule_warmup != 0u || cfg->shell_schedule_decay > 0.0f) {
        h = fnv1a_update(h, &cfg->shell_scale, sizeof(cfg->shell_scale));
        h = fnv1a_update(h, &cfg->shell_spread_lambda, sizeof(cfg->shell_spread_lambda));
        h = fnv1a_update(h, &cfg->shell_schedule_warmup, sizeof(cfg->shell_schedule_warmup));
        h = fnv1a_update(h, &cfg->shell_schedule_decay, sizeof(cfg->shell_schedule_decay));
    }
    if (cfg->entail_cone_weight != 0.05f || cfg->entail_cone_aperture != 0.5f ||
        cfg->entail_cone_grad_cap != 10.0f) {
        h = fnv1a_update(h, &cfg->entail_cone_weight, sizeof(cfg->entail_cone_weight));
        h = fnv1a_update(h, &cfg->entail_cone_aperture, sizeof(cfg->entail_cone_aperture));
        h = fnv1a_update(h, &cfg->entail_cone_grad_cap, sizeof(cfg->entail_cone_grad_cap));
    }
    if (cfg->ball_infonce_weight > 0.0f) {
        h = fnv1a_update(h, &cfg->ball_infonce_weight, sizeof(cfg->ball_infonce_weight));
        h = fnv1a_update(h, &cfg->ball_infonce_temp, sizeof(cfg->ball_infonce_temp));
        h = fnv1a_update(h, &cfg->ball_infonce_stride, sizeof(cfg->ball_infonce_stride));
    }
    if (cfg->ball_flow_weight > 0.0f) {
        h = fnv1a_update(h, &cfg->ball_flow_weight, sizeof(cfg->ball_flow_weight));
        h = fnv1a_update(h, &cfg->ball_flow_steps, sizeof(cfg->ball_flow_steps));
        h = fnv1a_update(h, &cfg->ball_flow_noise, sizeof(cfg->ball_flow_noise));
    }
    if (cfg->ball_vae_weight != 0.01f || cfg->ball_vae_sigma != 0.05f) {
        h = fnv1a_update(h, &cfg->ball_vae_weight, sizeof(cfg->ball_vae_weight));
        h = fnv1a_update(h, &cfg->ball_vae_sigma, sizeof(cfg->ball_vae_sigma));
    }
    return h;
}

static uint64_t wubu_config_fingerprint_pre_ball_hops(const WuBuConfig *cfg)
{
    if (!cfg) return 0ULL;
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, &cfg->n_layers,       sizeof(cfg->n_layers));
    h = fnv1a_update(h, &cfg->d_model,        sizeof(cfg->d_model));
    h = fnv1a_update(h, &cfg->n_heads,        sizeof(cfg->n_heads));
    h = fnv1a_update(h, &cfg->d_ff,           sizeof(cfg->d_ff));
    h = fnv1a_update(h, &cfg->vocab_size,     sizeof(cfg->vocab_size));
    h = fnv1a_update(h, &cfg->ctx_len,        sizeof(cfg->ctx_len));
    h = fnv1a_update(h, &cfg->n_loops,        sizeof(cfg->n_loops));
    h = fnv1a_update(h, &cfg->euclidean_mode, sizeof(cfg->euclidean_mode));
    h = fnv1a_update(h, &cfg->attn_window,    sizeof(cfg->attn_window));
    h = fnv1a_update(h, &cfg->delta_mem,      sizeof(cfg->delta_mem));
    h = fnv1a_update(h, &cfg->delta_rank,     sizeof(cfg->delta_rank));
    h = fnv1a_update(h, &cfg->mtp_steps,      sizeof(cfg->mtp_steps));
    h = fnv1a_update(h, &cfg->mtp_tie_head,   sizeof(cfg->mtp_tie_head));
    h = fnv1a_update(h, &cfg->mtp_seq,        sizeof(cfg->mtp_seq));
    h = fnv1a_update(h, &cfg->ngram_buckets,  sizeof(cfg->ngram_buckets));
    h = fnv1a_update(h, &cfg->patch_size,     sizeof(cfg->patch_size));
    h = fnv1a_update(h, &cfg->mla_rank,       sizeof(cfg->mla_rank));
    h = fnv1a_update(h, &cfg->mla_rope_dim,   sizeof(cfg->mla_rope_dim));
    h = fnv1a_update(h, &cfg->ssm_mask,       sizeof(cfg->ssm_mask));
    if (cfg->nested_balls > 1u) {
        h = fnv1a_update(h, &cfg->nested_balls, sizeof(cfg->nested_balls));
    }
    if (cfg->patch_mode != 0u) {
        h = fnv1a_update(h, &cfg->patch_mode, sizeof(cfg->patch_mode));
        h = fnv1a_update(h, &cfg->patch_max_bytes, sizeof(cfg->patch_max_bytes));
    }
    if (cfg->patch_ctx_scale > 0.0f) {
        h = fnv1a_update(h, &cfg->patch_ctx_scale, sizeof(cfg->patch_ctx_scale));
    }
    if (cfg->curv_moe_experts > 0u) {
        h = fnv1a_update(h, &cfg->curv_moe_experts, sizeof(cfg->curv_moe_experts));
        h = fnv1a_update(h, &cfg->curv_moe_topk, sizeof(cfg->curv_moe_topk));
        h = fnv1a_update(h, &cfg->curv_moe_euclid, sizeof(cfg->curv_moe_euclid));
    }
    if (cfg->lorentz_readout != 0u) {
        h = fnv1a_update(h, &cfg->lorentz_readout, sizeof(cfg->lorentz_readout));
        h = fnv1a_update(h, &cfg->lorentz_curv, sizeof(cfg->lorentz_curv));
    }
    if (cfg->shell_scale != 1.0f || cfg->shell_spread_lambda > 0.0f ||
        cfg->shell_schedule_warmup != 0u || cfg->shell_schedule_decay > 0.0f) {
        h = fnv1a_update(h, &cfg->shell_scale, sizeof(cfg->shell_scale));
        h = fnv1a_update(h, &cfg->shell_spread_lambda, sizeof(cfg->shell_spread_lambda));
        h = fnv1a_update(h, &cfg->shell_schedule_warmup, sizeof(cfg->shell_schedule_warmup));
        h = fnv1a_update(h, &cfg->shell_schedule_decay, sizeof(cfg->shell_schedule_decay));
    }
    return h;
}


/* Fingerprint used after ball-hop fields joined and before entailment-cone,
 * ball-infonce and ball-flow auxiliary fields joined. */
static uint64_t wubu_config_fingerprint_pre_aux_losses(const WuBuConfig *cfg)
{
    if (!cfg) return 0ULL;
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, &cfg->n_layers,       sizeof(cfg->n_layers));
    h = fnv1a_update(h, &cfg->d_model,        sizeof(cfg->d_model));
    h = fnv1a_update(h, &cfg->n_heads,        sizeof(cfg->n_heads));
    h = fnv1a_update(h, &cfg->d_ff,           sizeof(cfg->d_ff));
    h = fnv1a_update(h, &cfg->vocab_size,     sizeof(cfg->vocab_size));
    h = fnv1a_update(h, &cfg->ctx_len,        sizeof(cfg->ctx_len));
    h = fnv1a_update(h, &cfg->n_loops,        sizeof(cfg->n_loops));
    h = fnv1a_update(h, &cfg->euclidean_mode, sizeof(cfg->euclidean_mode));
    h = fnv1a_update(h, &cfg->attn_window,    sizeof(cfg->attn_window));
    h = fnv1a_update(h, &cfg->ball_hops,      sizeof(cfg->ball_hops));
    h = fnv1a_update(h, &cfg->ball_hop_window, sizeof(cfg->ball_hop_window));
    h = fnv1a_update(h, &cfg->ball_hop_tau,   sizeof(cfg->ball_hop_tau));
    h = fnv1a_update(h, &cfg->ball_hop_geo,   sizeof(cfg->ball_hop_geo));
    h = fnv1a_update(h, &cfg->delta_mem,      sizeof(cfg->delta_mem));
    h = fnv1a_update(h, &cfg->delta_rank,     sizeof(cfg->delta_rank));
    h = fnv1a_update(h, &cfg->mtp_steps,      sizeof(cfg->mtp_steps));
    h = fnv1a_update(h, &cfg->mtp_tie_head,   sizeof(cfg->mtp_tie_head));
    h = fnv1a_update(h, &cfg->mtp_seq,        sizeof(cfg->mtp_seq));
    h = fnv1a_update(h, &cfg->ngram_buckets,  sizeof(cfg->ngram_buckets));
    h = fnv1a_update(h, &cfg->patch_size,     sizeof(cfg->patch_size));
    h = fnv1a_update(h, &cfg->mla_rank,       sizeof(cfg->mla_rank));
    h = fnv1a_update(h, &cfg->mla_rope_dim,   sizeof(cfg->mla_rope_dim));
    h = fnv1a_update(h, &cfg->ssm_mask,       sizeof(cfg->ssm_mask));
    if (cfg->nested_balls > 1u) {
        h = fnv1a_update(h, &cfg->nested_balls, sizeof(cfg->nested_balls));
    }
    if (cfg->patch_mode != 0u) {
        h = fnv1a_update(h, &cfg->patch_mode, sizeof(cfg->patch_mode));
        h = fnv1a_update(h, &cfg->patch_max_bytes, sizeof(cfg->patch_max_bytes));
    }
    if (cfg->patch_ctx_scale > 0.0f) {
        h = fnv1a_update(h, &cfg->patch_ctx_scale, sizeof(cfg->patch_ctx_scale));
    }
    if (cfg->curv_moe_experts > 0u) {
        h = fnv1a_update(h, &cfg->curv_moe_experts, sizeof(cfg->curv_moe_experts));
        h = fnv1a_update(h, &cfg->curv_moe_topk, sizeof(cfg->curv_moe_topk));
        h = fnv1a_update(h, &cfg->curv_moe_euclid, sizeof(cfg->curv_moe_euclid));
    }
    if (cfg->lorentz_readout != 0u) {
        h = fnv1a_update(h, &cfg->lorentz_readout, sizeof(cfg->lorentz_readout));
        h = fnv1a_update(h, &cfg->lorentz_curv, sizeof(cfg->lorentz_curv));
    }
    if (cfg->shell_scale != 1.0f || cfg->shell_spread_lambda > 0.0f ||
        cfg->shell_schedule_warmup != 0u || cfg->shell_schedule_decay > 0.0f) {
        h = fnv1a_update(h, &cfg->shell_scale, sizeof(cfg->shell_scale));
        h = fnv1a_update(h, &cfg->shell_spread_lambda, sizeof(cfg->shell_spread_lambda));
        h = fnv1a_update(h, &cfg->shell_schedule_warmup, sizeof(cfg->shell_schedule_warmup));
        h = fnv1a_update(h, &cfg->shell_schedule_decay, sizeof(cfg->shell_schedule_decay));
    }
    return h;
}

/* Legacy fingerprint for checkpoints saved before the multi-hop ball graph
 * fields (ball_hops/ball_hop_window/ball_hop_tau/ball_hop_geo) joined the
 * fingerprint.  Used only on load so an eval-only load of an older live
 * checkpoint does not fail closed with a fingerprint mismatch. */
static uint64_t wubu_config_fingerprint_pre_hops(const WuBuConfig *cfg)
{
    if (!cfg) return 0ULL;
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, &cfg->n_layers,       sizeof(cfg->n_layers));
    h = fnv1a_update(h, &cfg->d_model,        sizeof(cfg->d_model));
    h = fnv1a_update(h, &cfg->n_heads,        sizeof(cfg->n_heads));
    h = fnv1a_update(h, &cfg->d_ff,           sizeof(cfg->d_ff));
    h = fnv1a_update(h, &cfg->vocab_size,     sizeof(cfg->vocab_size));
    h = fnv1a_update(h, &cfg->ctx_len,        sizeof(cfg->ctx_len));
    h = fnv1a_update(h, &cfg->n_loops,        sizeof(cfg->n_loops));
    h = fnv1a_update(h, &cfg->euclidean_mode, sizeof(cfg->euclidean_mode));
    h = fnv1a_update(h, &cfg->attn_window,    sizeof(cfg->attn_window));
    h = fnv1a_update(h, &cfg->delta_mem,      sizeof(cfg->delta_mem));
    h = fnv1a_update(h, &cfg->delta_rank,     sizeof(cfg->delta_rank));
    h = fnv1a_update(h, &cfg->mtp_steps,      sizeof(cfg->mtp_steps));
    h = fnv1a_update(h, &cfg->mtp_tie_head,   sizeof(cfg->mtp_tie_head));
    h = fnv1a_update(h, &cfg->mtp_seq,        sizeof(cfg->mtp_seq));
    h = fnv1a_update(h, &cfg->ngram_buckets,  sizeof(cfg->ngram_buckets));
    h = fnv1a_update(h, &cfg->patch_size,     sizeof(cfg->patch_size));
    h = fnv1a_update(h, &cfg->mla_rank,       sizeof(cfg->mla_rank));
    h = fnv1a_update(h, &cfg->mla_rope_dim,   sizeof(cfg->mla_rope_dim));
    h = fnv1a_update(h, &cfg->ssm_mask,       sizeof(cfg->ssm_mask));
    if (cfg->nested_balls > 1u) {
        h = fnv1a_update(h, &cfg->nested_balls, sizeof(cfg->nested_balls));
    }
    if (cfg->patch_mode != 0u) {
        h = fnv1a_update(h, &cfg->patch_mode, sizeof(cfg->patch_mode));
        h = fnv1a_update(h, &cfg->patch_max_bytes, sizeof(cfg->patch_max_bytes));
    }
    if (cfg->patch_ctx_scale > 0.0f) {
        h = fnv1a_update(h, &cfg->patch_ctx_scale, sizeof(cfg->patch_ctx_scale));
    }
    if (cfg->curv_moe_experts > 0u) {
        h = fnv1a_update(h, &cfg->curv_moe_experts, sizeof(cfg->curv_moe_experts));
        h = fnv1a_update(h, &cfg->curv_moe_topk, sizeof(cfg->curv_moe_topk));
        h = fnv1a_update(h, &cfg->curv_moe_euclid, sizeof(cfg->curv_moe_euclid));
    }
    if (cfg->lorentz_readout != 0u) {
        h = fnv1a_update(h, &cfg->lorentz_readout, sizeof(cfg->lorentz_readout));
        h = fnv1a_update(h, &cfg->lorentz_curv, sizeof(cfg->lorentz_curv));
    }
    if (cfg->shell_scale != 1.0f || cfg->shell_spread_lambda > 0.0f ||
        cfg->shell_schedule_warmup != 0u || cfg->shell_schedule_decay > 0.0f) {
        h = fnv1a_update(h, &cfg->shell_scale, sizeof(cfg->shell_scale));
        h = fnv1a_update(h, &cfg->shell_spread_lambda, sizeof(cfg->shell_spread_lambda));
        h = fnv1a_update(h, &cfg->shell_schedule_warmup, sizeof(cfg->shell_schedule_warmup));
        h = fnv1a_update(h, &cfg->shell_schedule_decay, sizeof(cfg->shell_schedule_decay));
    }
    return h;
}

/* Fingerprint for checkpoints saved after the ball-hop graph fields joined
 * but before the entailment-cone / ball-InfoNCE / ball-flow auxiliary blocks
 * joined the fingerprint.  Used only on load. */
static uint64_t wubu_config_fingerprint_pre_aux(const WuBuConfig *cfg)
{
    if (!cfg) return 0ULL;
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, &cfg->n_layers,       sizeof(cfg->n_layers));
    h = fnv1a_update(h, &cfg->d_model,        sizeof(cfg->d_model));
    h = fnv1a_update(h, &cfg->n_heads,        sizeof(cfg->n_heads));
    h = fnv1a_update(h, &cfg->d_ff,           sizeof(cfg->d_ff));
    h = fnv1a_update(h, &cfg->vocab_size,     sizeof(cfg->vocab_size));
    h = fnv1a_update(h, &cfg->ctx_len,        sizeof(cfg->ctx_len));
    h = fnv1a_update(h, &cfg->n_loops,        sizeof(cfg->n_loops));
    h = fnv1a_update(h, &cfg->euclidean_mode, sizeof(cfg->euclidean_mode));
    h = fnv1a_update(h, &cfg->attn_window,    sizeof(cfg->attn_window));
    h = fnv1a_update(h, &cfg->ball_hops,      sizeof(cfg->ball_hops));
    h = fnv1a_update(h, &cfg->ball_hop_window, sizeof(cfg->ball_hop_window));
    h = fnv1a_update(h, &cfg->ball_hop_tau,   sizeof(cfg->ball_hop_tau));
    h = fnv1a_update(h, &cfg->ball_hop_geo,   sizeof(cfg->ball_hop_geo));
    h = fnv1a_update(h, &cfg->delta_mem,      sizeof(cfg->delta_mem));
    h = fnv1a_update(h, &cfg->delta_rank,     sizeof(cfg->delta_rank));
    h = fnv1a_update(h, &cfg->mtp_steps,      sizeof(cfg->mtp_steps));
    h = fnv1a_update(h, &cfg->mtp_tie_head,   sizeof(cfg->mtp_tie_head));
    h = fnv1a_update(h, &cfg->mtp_seq,        sizeof(cfg->mtp_seq));
    h = fnv1a_update(h, &cfg->ngram_buckets,  sizeof(cfg->ngram_buckets));
    h = fnv1a_update(h, &cfg->patch_size,     sizeof(cfg->patch_size));
    h = fnv1a_update(h, &cfg->mla_rank,       sizeof(cfg->mla_rank));
    h = fnv1a_update(h, &cfg->mla_rope_dim,   sizeof(cfg->mla_rope_dim));
    h = fnv1a_update(h, &cfg->ssm_mask,       sizeof(cfg->ssm_mask));
    if (cfg->nested_balls > 1u) {
        h = fnv1a_update(h, &cfg->nested_balls, sizeof(cfg->nested_balls));
    }
    if (cfg->patch_mode != 0u) {
        h = fnv1a_update(h, &cfg->patch_mode, sizeof(cfg->patch_mode));
        h = fnv1a_update(h, &cfg->patch_max_bytes, sizeof(cfg->patch_max_bytes));
    }
    if (cfg->patch_ctx_scale > 0.0f) {
        h = fnv1a_update(h, &cfg->patch_ctx_scale, sizeof(cfg->patch_ctx_scale));
    }
    if (cfg->curv_moe_experts > 0u) {
        h = fnv1a_update(h, &cfg->curv_moe_experts, sizeof(cfg->curv_moe_experts));
        h = fnv1a_update(h, &cfg->curv_moe_topk, sizeof(cfg->curv_moe_topk));
        h = fnv1a_update(h, &cfg->curv_moe_euclid, sizeof(cfg->curv_moe_euclid));
    }
    if (cfg->lorentz_readout != 0u) {
        h = fnv1a_update(h, &cfg->lorentz_readout, sizeof(cfg->lorentz_readout));
        h = fnv1a_update(h, &cfg->lorentz_curv, sizeof(cfg->lorentz_curv));
    }
    if (cfg->shell_scale != 1.0f || cfg->shell_spread_lambda > 0.0f ||
        cfg->shell_schedule_warmup != 0u || cfg->shell_schedule_decay > 0.0f) {
        h = fnv1a_update(h, &cfg->shell_scale, sizeof(cfg->shell_scale));
        h = fnv1a_update(h, &cfg->shell_spread_lambda, sizeof(cfg->shell_spread_lambda));
        h = fnv1a_update(h, &cfg->shell_schedule_warmup, sizeof(cfg->shell_schedule_warmup));
        h = fnv1a_update(h, &cfg->shell_schedule_decay, sizeof(cfg->shell_schedule_decay));
    }
    return h;
}

static uint64_t wubu_config_fingerprint_pre_ssm(const WuBuConfig *cfg)
{
    if (!cfg) return 0ULL;
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, &cfg->n_layers,       sizeof(cfg->n_layers));
    h = fnv1a_update(h, &cfg->d_model,        sizeof(cfg->d_model));
    h = fnv1a_update(h, &cfg->n_heads,        sizeof(cfg->n_heads));
    h = fnv1a_update(h, &cfg->d_ff,           sizeof(cfg->d_ff));
    h = fnv1a_update(h, &cfg->vocab_size,     sizeof(cfg->vocab_size));
    h = fnv1a_update(h, &cfg->ctx_len,        sizeof(cfg->ctx_len));
    h = fnv1a_update(h, &cfg->n_loops,        sizeof(cfg->n_loops));
    h = fnv1a_update(h, &cfg->euclidean_mode, sizeof(cfg->euclidean_mode));
    h = fnv1a_update(h, &cfg->attn_window,    sizeof(cfg->attn_window));
    h = fnv1a_update(h, &cfg->delta_mem,      sizeof(cfg->delta_mem));
    h = fnv1a_update(h, &cfg->delta_rank,     sizeof(cfg->delta_rank));
    h = fnv1a_update(h, &cfg->mtp_steps,      sizeof(cfg->mtp_steps));
    h = fnv1a_update(h, &cfg->mtp_tie_head,   sizeof(cfg->mtp_tie_head));
    h = fnv1a_update(h, &cfg->mtp_seq,        sizeof(cfg->mtp_seq));
    h = fnv1a_update(h, &cfg->ngram_buckets,  sizeof(cfg->ngram_buckets));
    h = fnv1a_update(h, &cfg->patch_size,     sizeof(cfg->patch_size));
    h = fnv1a_update(h, &cfg->mla_rank,       sizeof(cfg->mla_rank));
    h = fnv1a_update(h, &cfg->mla_rope_dim,   sizeof(cfg->mla_rope_dim));
    return h;
}

static uint64_t wubu_config_fingerprint_pre_mla(const WuBuConfig *cfg)
{
    if (!cfg) return 0ULL;
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, &cfg->n_layers,       sizeof(cfg->n_layers));
    h = fnv1a_update(h, &cfg->d_model,        sizeof(cfg->d_model));
    h = fnv1a_update(h, &cfg->n_heads,        sizeof(cfg->n_heads));
    h = fnv1a_update(h, &cfg->d_ff,           sizeof(cfg->d_ff));
    h = fnv1a_update(h, &cfg->vocab_size,     sizeof(cfg->vocab_size));
    h = fnv1a_update(h, &cfg->ctx_len,        sizeof(cfg->ctx_len));
    h = fnv1a_update(h, &cfg->n_loops,        sizeof(cfg->n_loops));
    h = fnv1a_update(h, &cfg->euclidean_mode, sizeof(cfg->euclidean_mode));
    h = fnv1a_update(h, &cfg->attn_window,    sizeof(cfg->attn_window));
    h = fnv1a_update(h, &cfg->delta_mem,      sizeof(cfg->delta_mem));
    h = fnv1a_update(h, &cfg->delta_rank,     sizeof(cfg->delta_rank));
    h = fnv1a_update(h, &cfg->mtp_steps,      sizeof(cfg->mtp_steps));
    h = fnv1a_update(h, &cfg->mtp_tie_head,   sizeof(cfg->mtp_tie_head));
    h = fnv1a_update(h, &cfg->mtp_seq,        sizeof(cfg->mtp_seq));
    h = fnv1a_update(h, &cfg->ngram_buckets,  sizeof(cfg->ngram_buckets));
    h = fnv1a_update(h, &cfg->patch_size,     sizeof(cfg->patch_size));

    return h;
}

uint64_t wubu_config_fingerprint_legacy(const WuBuConfig *cfg)
{
    if (!cfg) return 0ULL;
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, &cfg->n_layers,       sizeof(cfg->n_layers));
    h = fnv1a_update(h, &cfg->d_model,        sizeof(cfg->d_model));
    h = fnv1a_update(h, &cfg->n_heads,        sizeof(cfg->n_heads));
    h = fnv1a_update(h, &cfg->d_ff,           sizeof(cfg->d_ff));
    h = fnv1a_update(h, &cfg->vocab_size,     sizeof(cfg->vocab_size));
    h = fnv1a_update(h, &cfg->ctx_len,        sizeof(cfg->ctx_len));
    h = fnv1a_update(h, &cfg->n_loops,        sizeof(cfg->n_loops));
    h = fnv1a_update(h, &cfg->euclidean_mode, sizeof(cfg->euclidean_mode));
    h = fnv1a_update(h, &cfg->attn_window,    sizeof(cfg->attn_window));
    h = fnv1a_update(h, &cfg->delta_mem,      sizeof(cfg->delta_mem));
    h = fnv1a_update(h, &cfg->delta_rank,     sizeof(cfg->delta_rank));
    h = fnv1a_update(h, &cfg->mtp_steps,      sizeof(cfg->mtp_steps));
    h = fnv1a_update(h, &cfg->patch_size,     sizeof(cfg->patch_size));
    return h;
}

/* EuclidParam checkpoint reparameterisation: move a table of rows between raw
 * Euclidean parameters z (map active at read time) and their ball images
 * p = phi(z) (map inactive) so the decoded ball rows are unchanged. */
static void wubu_ep_reparam_rows(float *rows, size_t n_rows, size_t d,
                                 const WuBuEuclidParam *ep, int dir)
{
    double *buf = (double *)malloc(d * sizeof(double));
    double *out = (double *)malloc(d * sizeof(double));
    if (!buf || !out) { free(buf); free(out); return; }
    for (size_t r = 0; r < n_rows; r++) {
        float *row = rows + r * d;
        for (size_t j = 0; j < d; j++) buf[j] = (double)row[j];
        if (dir > 0) wubu_ep_to_ball(ep, buf, out, d);
        else         wubu_ep_from_ball(ep, buf, out, d);
        for (size_t j = 0; j < d; j++) row[j] = (float)out[j];
    }
    free(buf);
    free(out);
}

int wubu_model_euclidparam_reparam(WuBuModel *m, int dir)
{
    if (!m || !m->params || (dir != 1 && dir != -1)) return -1;
    const size_t V = (size_t)m->cfg.vocab_size;
    const size_t D = (size_t)m->cfg.d_model;
    if (V == 0u || D == 0u) return -1;
    const bool tied = m->cfg.tie_embeddings != 0u;
    const bool has_lm = (m->off_lm_w != SIZE_MAX);
    const bool emb_on = wubu_ep_embed_on(&m->cfg);
    const bool lm_on = has_lm && wubu_ep_readout_on(&m->cfg);
    if (tied && (emb_on != lm_on)) return -1;
    WuBuEuclidParam ep = wubu_ep_cfg(&m->cfg);
    int n_rows = 0;

    if (dir > 0) {
        /* z -> ball: only tables actually mapped at read time are converted. */
        if (!emb_on && !lm_on) return -1;
        if (emb_on) {
            wubu_ep_reparam_rows(m->params + m->off_emb, V, D, &ep, 1);
            n_rows += (int)V;
        }
        if (lm_on && !tied) {
            wubu_ep_reparam_rows(m->params + m->off_lm_w, V, D, &ep, 1);
            n_rows += (int)V;
        }
        m->cfg.euclidparam_embed = 0u;
        m->cfg.euclidparam_readout = 0u;
    } else {
        /* ball -> z: the tables must currently be read as ball rows. */
        if (m->cfg.emb_unit_norm != 0u) return -1; /* unit norm overrides the embed map */
        if (emb_on || lm_on) return -1;
        wubu_ep_reparam_rows(m->params + m->off_emb, V, D, &ep, -1);
        n_rows += (int)V;
        if (has_lm && !tied) {
            wubu_ep_reparam_rows(m->params + m->off_lm_w, V, D, &ep, -1);
            n_rows += (int)V;
        }
        m->cfg.euclidparam_embed = 1u;
        m->cfg.euclidparam_readout = 1u;
    }
    return n_rows;
}

/* Checkpoint writer: per-tensor descriptors carry byte offsets + quantization
 * metadata and the trailing section table is CRC32C verified. Bulk tensor
 * payloads are copied through 64-byte-aligned AVX2/AVX-512F blocks when the
 * runtime ISA supports it, with the scalar path as oracle. */
int wubu_save(const WuBuModel *m, const char *path, bool include_opt_state)
{
    if (!wubu_model_runtime_valid(m) || !path || path[0] == '\0') return -1;
    if (!wubu_config_scalars_finite(&m->cfg)) return -2;
    if (!wubu_model_params_finite(m)) return -2;
    if (!isfinite(m->best_val_bpc) || !isfinite(m->last_train_loss)) return -2;

    const bool has_opt = include_opt_state && (m->opt_m != NULL) && (m->opt_v != NULL);
    const bool has_muon = include_opt_state && (m->opt_muon != NULL);
    if (has_opt && (!wubu_float_span_finite(m->opt_m, m->n_params) ||
                    !wubu_float_span_finite(m->opt_v, m->n_params))) return -2;
    if (has_muon && !wubu_float_span_finite(m->opt_muon, m->n_params)) return -2;
    const size_t max_tensors = max_model_tensor_refs(&m->cfg) + 3u * 15u * (size_t)m->cfg.n_layers;
    WuBuTensorRef *refs = (WuBuTensorRef *)calloc(max_tensors, sizeof(WuBuTensorRef));
    if (!refs) return -1;

    /* collect_model_tensors only reads ptrs when saving */
    size_t n_tensors = collect_model_tensors((WuBuModel *)m, include_opt_state, refs, max_tensors);
    if (n_tensors == 0u || n_tensors > 65536u) { free(refs); return -1; }
    if (n_tensors > SIZE_MAX / sizeof(WuBuTensorDescriptor)) { free(refs); return -1; }
    WuBuTensorDescriptor *tensor_descs =
        (WuBuTensorDescriptor *)calloc(n_tensors, sizeof(WuBuTensorDescriptor));
    if (!tensor_descs) { free(refs); return -1; }
    size_t tensor_desc_data_off = 0u;
    for (size_t i = 0u; i < n_tensors; i++) {
        const size_t nlen = strlen(refs[i].name);
        if (refs[i].n_elems > SIZE_MAX / sizeof(float)) {
            free(tensor_descs); free(refs); return -1;
        }
        const size_t nbytes = refs[i].n_elems * sizeof(float);
        tensor_descs[i].byte_offset = (uint64_t)tensor_desc_data_off;
        tensor_descs[i].n_elems     = (uint64_t)refs[i].n_elems;
        tensor_descs[i].crc32c      = wubu_crc32c(refs[i].ptr, nbytes);
        tensor_descs[i].quantization = 0u; /* 0 = IEEE-754 f32 */
        tensor_desc_data_off += 4u + nlen + 8u + nbytes;
    }
    const uint32_t tensor_desc_bytes = (uint32_t)(n_tensors * sizeof(WuBuTensorDescriptor));
    const uint32_t tensor_desc_crc = wubu_crc32c(tensor_descs, tensor_desc_bytes);

    WuBuByteBuf payload;
    memset(&payload, 0, sizeof(payload));
    uint32_t n_kv = 0u;
    uint32_t opt_flag = has_opt ? 1u : 0u;
    uint32_t muon_flag = has_muon ? 1u : 0u;
    const char *fmt_str = "wubu_selfdesc";

    int err = 0;
    err |= bb_append_kv(&payload, "format",            WUBU_KV_STR, fmt_str,                 (uint32_t)strlen(fmt_str), &n_kv);
    err |= bb_append_kv(&payload, "n_layers",          WUBU_KV_U32, &m->cfg.n_layers,        4u, &n_kv);
    err |= bb_append_kv(&payload, "d_model",           WUBU_KV_U32, &m->cfg.d_model,         4u, &n_kv);
    err |= bb_append_kv(&payload, "n_heads",           WUBU_KV_U32, &m->cfg.n_heads,         4u, &n_kv);
    err |= bb_append_kv(&payload, "d_ff",              WUBU_KV_U32, &m->cfg.d_ff,            4u, &n_kv);
    err |= bb_append_kv(&payload, "vocab_size",        WUBU_KV_U32, &m->cfg.vocab_size,      4u, &n_kv);
    err |= bb_append_kv(&payload, "ctx_len",           WUBU_KV_U32, &m->cfg.ctx_len,         4u, &n_kv);
    err |= bb_append_kv(&payload, "euclidean_mode",    WUBU_KV_U32, &m->cfg.euclidean_mode,  4u, &n_kv);
    err |= bb_append_kv(&payload, "n_loops",           WUBU_KV_U32, &m->cfg.n_loops,         4u, &n_kv);
    err |= bb_append_kv(&payload, "loop_all_layers",   WUBU_KV_U32, &m->cfg.loop_all_layers, 4u, &n_kv);
    err |= bb_append_kv(&payload, "loop_alpha",        WUBU_KV_F32, &m->cfg.loop_alpha,      4u, &n_kv);
    err |= bb_append_kv(&payload, "contrastive_gamma", WUBU_KV_F32, &m->cfg.contrastive_gamma, 4u, &n_kv);
    err |= bb_append_kv(&payload, "lambda_conf",       WUBU_KV_F32, &m->cfg.lambda_conf,     4u, &n_kv);
    err |= bb_append_kv(&payload, "tangent_beta",      WUBU_KV_F32, &m->cfg.tangent_beta,    4u, &n_kv);
    err |= bb_append_kv(&payload, "c_min_base",        WUBU_KV_F32, &m->cfg.c_min_base,      4u, &n_kv);
    err |= bb_append_kv(&payload, "curv_init_frac",   WUBU_KV_F32, &m->cfg.curv_init_frac, 4u, &n_kv);
    err |= bb_append_kv(&payload, "c_min_ratio",       WUBU_KV_F32, &m->cfg.c_min_ratio,     4u, &n_kv);
    err |= bb_append_kv(&payload, "attn_window",       WUBU_KV_U32, &m->cfg.attn_window,     4u, &n_kv);
    err |= bb_append_kv(&payload, "attn_c_init",       WUBU_KV_F32, &m->cfg.attn_c_init,     4u, &n_kv);
    err |= bb_append_kv(&payload, "attn_c_min",        WUBU_KV_F32, &m->cfg.attn_c_min,      4u, &n_kv);
    err |= bb_append_kv(&payload, "attn_c_max",        WUBU_KV_F32, &m->cfg.attn_c_max,      4u, &n_kv);
    err |= bb_append_kv(&payload, "attn_temp",         WUBU_KV_F32, &m->cfg.attn_temp,       4u, &n_kv);
    err |= bb_append_kv(&payload, "attn_tangent_beta", WUBU_KV_F32, &m->cfg.attn_tangent_beta, 4u, &n_kv);
    err |= bb_append_kv(&payload, "attn_nest_decay",   WUBU_KV_F32, &m->cfg.attn_nest_decay, 4u, &n_kv);
    err |= bb_append_kv(&payload, "ball_hops",         WUBU_KV_U32, &m->cfg.ball_hops,       4u, &n_kv);
    err |= bb_append_kv(&payload, "ball_hop_window",   WUBU_KV_U32, &m->cfg.ball_hop_window, 4u, &n_kv);
    err |= bb_append_kv(&payload, "ball_hop_tau",      WUBU_KV_F32, &m->cfg.ball_hop_tau,    4u, &n_kv);
    err |= bb_append_kv(&payload, "ball_hop_geo",      WUBU_KV_F32, &m->cfg.ball_hop_geo,    4u, &n_kv);
    err |= bb_append_kv(&payload, "attn_agg",          WUBU_KV_U32, &m->cfg.attn_agg,        4u, &n_kv);
    err |= bb_append_kv(&payload, "mla_rank",          WUBU_KV_U32, &m->cfg.mla_rank,        4u, &n_kv);
    err |= bb_append_kv(&payload, "mla_rope_dim",      WUBU_KV_U32, &m->cfg.mla_rope_dim,    4u, &n_kv);
    err |= bb_append_kv(&payload, "ssm_mask",          WUBU_KV_U32, &m->cfg.ssm_mask,        4u, &n_kv);
    err |= bb_append_kv(&payload, "curv_router",       WUBU_KV_U32, &m->cfg.curv_router,     4u, &n_kv);
    err |= bb_append_kv(&payload, "muon_curv",         WUBU_KV_F32, &m->cfg.muon_curv,       4u, &n_kv);
    err |= bb_append_kv(&payload, "z_loss",            WUBU_KV_F32, &m->cfg.z_loss,           4u, &n_kv);
    err |= bb_append_kv(&payload, "opt_type",          WUBU_KV_U32, &m->cfg.opt_type,         4u, &n_kv);
    err |= bb_append_kv(&payload, "muon_lr",           WUBU_KV_F32, &m->cfg.muon_lr,          4u, &n_kv);
    err |= bb_append_kv(&payload, "muon_beta",         WUBU_KV_F32, &m->cfg.muon_beta,        4u, &n_kv);
    err |= bb_append_kv(&payload, "ns_steps",          WUBU_KV_U32, &m->cfg.ns_steps,         4u, &n_kv);
    err |= bb_append_kv(&payload, "ns_a",              WUBU_KV_F32, &m->cfg.ns_a,             4u, &n_kv);
    err |= bb_append_kv(&payload, "ns_b",              WUBU_KV_F32, &m->cfg.ns_b,             4u, &n_kv);
    err |= bb_append_kv(&payload, "ns_c",              WUBU_KV_F32, &m->cfg.ns_c,             4u, &n_kv);
    err |= bb_append_kv(&payload, "lr_schedule",       WUBU_KV_U32, &m->cfg.lr_schedule,      4u, &n_kv);
    err |= bb_append_kv(&payload, "warmup_frac",       WUBU_KV_F32, &m->cfg.warmup_frac,      4u, &n_kv);
    err |= bb_append_kv(&payload, "decay_frac",        WUBU_KV_F32, &m->cfg.decay_frac,       4u, &n_kv);
    err |= bb_append_kv(&payload, "min_lr_ratio",      WUBU_KV_F32, &m->cfg.min_lr_ratio,     4u, &n_kv);
    err |= bb_append_kv(&payload, "rope_base",         WUBU_KV_F32, &m->cfg.rope_base,        4u, &n_kv);
    err |= bb_append_kv(&payload, "ctx_scale",         WUBU_KV_F32, &m->cfg.ctx_scale,        4u, &n_kv);
    err |= bb_append_kv(&payload, "hyp_rmsnorm",        WUBU_KV_U32, &m->cfg.hyp_rmsnorm,       4u, &n_kv);
    err |= bb_append_kv(&payload, "hyp_rope",           WUBU_KV_U32, &m->cfg.hyp_rope,          4u, &n_kv);
    err |= bb_append_kv(&payload, "mtp_steps",         WUBU_KV_U32, &m->cfg.mtp_steps,         4u, &n_kv);
    err |= bb_append_kv(&payload, "mtp_weight",        WUBU_KV_F32, &m->cfg.mtp_weight,        4u, &n_kv);
    err |= bb_append_kv(&payload, "patch_size",        WUBU_KV_U32, &m->cfg.patch_size,        4u, &n_kv);
    err |= bb_append_kv(&payload, "patch_entropy_thresh", WUBU_KV_F32, &m->cfg.patch_entropy_thresh, 4u, &n_kv);
    err |= bb_append_kv(&payload, "patch_mode",        WUBU_KV_U32, &m->cfg.patch_mode,        4u, &n_kv);
    err |= bb_append_kv(&payload, "patch_max_bytes",   WUBU_KV_U32, &m->cfg.patch_max_bytes,   4u, &n_kv);
    err |= bb_append_kv(&payload, "patch_ctx_scale",   WUBU_KV_F32, &m->cfg.patch_ctx_scale,   4u, &n_kv);
    err |= bb_append_kv(&payload, "delta_mem",            WUBU_KV_U32, &m->cfg.delta_mem,            4u, &n_kv);
    err |= bb_append_kv(&payload, "delta_rank",           WUBU_KV_U32, &m->cfg.delta_rank,           4u, &n_kv);
    err |= bb_append_kv(&payload, "delta_beta_init",      WUBU_KV_F32, &m->cfg.delta_beta_init,      4u, &n_kv);
    err |= bb_append_kv(&payload, "logit_softcap",        WUBU_KV_F32, &m->cfg.logit_softcap,        4u, &n_kv);
    err |= bb_append_kv(&payload, "rope_yarn_scale",      WUBU_KV_F32, &m->cfg.rope_yarn_scale,      4u, &n_kv);
    err |= bb_append_kv(&payload, "rope_yarn_orig_ctx",   WUBU_KV_U32, &m->cfg.rope_yarn_orig_ctx,   4u, &n_kv);
    err |= bb_append_kv(&payload, "delta_state_clip",     WUBU_KV_F32, &m->cfg.delta_state_clip,     4u, &n_kv);
    err |= bb_append_kv(&payload, "delta_slow_decay",     WUBU_KV_F32, &m->cfg.delta_slow_decay,     4u, &n_kv);
    err |= bb_append_kv(&payload, "delta_slow_mix",       WUBU_KV_F32, &m->cfg.delta_slow_mix,       4u, &n_kv);
    err |= bb_append_kv(&payload, "delta_surprise_gate",  WUBU_KV_F32, &m->cfg.delta_surprise_gate,  4u, &n_kv);
    err |= bb_append_kv(&payload, "doc_reset_byte",       WUBU_KV_U32, &m->cfg.doc_reset_byte,       4u, &n_kv);
    err |= bb_append_kv(&payload, "per_head_curv",         WUBU_KV_U32, &m->cfg.per_head_curv,         4u, &n_kv);
    err |= bb_append_kv(&payload, "adaptive_tangent_beta", WUBU_KV_U32, &m->cfg.adaptive_tangent_beta, 4u, &n_kv);
    err |= bb_append_kv(&payload, "orth_inject",           WUBU_KV_U32, &m->cfg.orth_inject,           4u, &n_kv);
    err |= bb_append_kv(&payload, "res_init_scale",        WUBU_KV_U32, &m->cfg.res_init_scale,        4u, &n_kv);
    err |= bb_append_kv(&payload, "attn_qk_norm",          WUBU_KV_U32, &m->cfg.attn_qk_norm,          4u, &n_kv);
    err |= bb_append_kv(&payload, "attn_score_softcap",    WUBU_KV_F32, &m->cfg.attn_score_softcap,    4u, &n_kv);
    err |= bb_append_kv(&payload, "head_gate",             WUBU_KV_U32, &m->cfg.head_gate,             4u, &n_kv);
    err |= bb_append_kv(&payload, "value_res",             WUBU_KV_U32, &m->cfg.value_res,             4u, &n_kv);
    err |= bb_append_kv(&payload, "res_scale",             WUBU_KV_U32, &m->cfg.res_scale,             4u, &n_kv);
    err |= bb_append_kv(&payload, "tie_embeddings",        WUBU_KV_U32, &m->cfg.tie_embeddings,        4u, &n_kv);
    err |= bb_append_kv(&payload, "geodesic_decode",       WUBU_KV_U32, &m->cfg.geodesic_decode,       4u, &n_kv);
    err |= bb_append_kv(&payload, "geodesic_curv",         WUBU_KV_F32, &m->cfg.geodesic_curv,         4u, &n_kv);
    err |= bb_append_kv(&payload, "geodesic_tau_init",     WUBU_KV_F32, &m->cfg.geodesic_tau_init,     4u, &n_kv);
    err |= bb_append_kv(&payload, "geodesic_tau_min",      WUBU_KV_F32, &m->cfg.geodesic_tau_min,      4u, &n_kv);
    err |= bb_append_kv(&payload, "geodesic_tau_max",      WUBU_KV_F32, &m->cfg.geodesic_tau_max,      4u, &n_kv);
    err |= bb_append_kv(&payload, "geodesic_max_dist2",    WUBU_KV_F32, &m->cfg.geodesic_max_dist2,    4u, &n_kv);
    err |= bb_append_kv(&payload, "ffn_act",               WUBU_KV_U32, &m->cfg.ffn_act,               4u, &n_kv);
    err |= bb_append_kv(&payload, "mtp_tie_head",          WUBU_KV_U32, &m->cfg.mtp_tie_head,          4u, &n_kv);
    err |= bb_append_kv(&payload, "patch_local_rec",       WUBU_KV_U32, &m->cfg.patch_local_rec,       4u, &n_kv);
    err |= bb_append_kv(&payload, "loop_curv_exp",        WUBU_KV_F32, &m->cfg.loop_curv_exp,       4u, &n_kv);
    err |= bb_append_kv(&payload, "conf_readout_exp",     WUBU_KV_F32, &m->cfg.conf_readout_exp,    4u, &n_kv);
    err |= bb_append_kv(&payload, "curv_delta_res",       WUBU_KV_U32, &m->cfg.curv_delta_res,      4u, &n_kv);
    err |= bb_append_kv(&payload, "gyro_norm_clip",       WUBU_KV_F32, &m->cfg.gyro_norm_clip,      4u, &n_kv);
    err |= bb_append_kv(&payload, "loop_exp_inject",      WUBU_KV_U32, &m->cfg.loop_exp_inject,     4u, &n_kv);
    err |= bb_append_kv(&payload, "loop_early_eps",       WUBU_KV_F32, &m->cfg.loop_early_eps,      4u, &n_kv);
    err |= bb_append_kv(&payload, "share_every2",         WUBU_KV_U32, &m->cfg.share_every2,        4u, &n_kv);
    err |= bb_append_kv(&payload, "lm_rank",              WUBU_KV_U32, &m->cfg.lm_rank,             4u, &n_kv);
    err |= bb_append_kv(&payload, "loop_attn_res",        WUBU_KV_U32, &m->cfg.loop_attn_res,       4u, &n_kv);
    err |= bb_append_kv(&payload, "loop_emb_inject",      WUBU_KV_F32, &m->cfg.loop_emb_inject,     4u, &n_kv);
    err |= bb_append_kv(&payload, "emb_unit_norm",        WUBU_KV_U32, &m->cfg.emb_unit_norm,       4u, &n_kv);
    err |= bb_append_kv(&payload, "radial_tower",         WUBU_KV_U32, &m->cfg.radial_tower,        4u, &n_kv);
    err |= bb_append_kv(&payload, "radial_tower_levels",  WUBU_KV_U32, &m->cfg.radial_tower_levels, 4u, &n_kv);
    err |= bb_append_kv(&payload, "bigram_emb",           WUBU_KV_U32, &m->cfg.bigram_emb,          4u, &n_kv);
    err |= bb_append_kv(&payload, "ngram_buckets",        WUBU_KV_U32, &m->cfg.ngram_buckets,       4u, &n_kv);
    err |= bb_append_kv(&payload, "attn_diff",            WUBU_KV_U32, &m->cfg.attn_diff,           4u, &n_kv);
    err |= bb_append_kv(&payload, "patch_causal_ent",     WUBU_KV_U32, &m->cfg.patch_causal_ent,    4u, &n_kv);
    err |= bb_append_kv(&payload, "patch_ent_ema",        WUBU_KV_F32, &m->cfg.patch_ent_ema,       4u, &n_kv);
    err |= bb_append_kv(&payload, "patch_max_len",        WUBU_KV_U32, &m->cfg.patch_max_len,       4u, &n_kv);
    err |= bb_append_kv(&payload, "patch_min_len",        WUBU_KV_U32, &m->cfg.patch_min_len,       4u, &n_kv);
    err |= bb_append_kv(&payload, "patch_utf8_align",     WUBU_KV_U32, &m->cfg.patch_utf8_align,    4u, &n_kv);
    err |= bb_append_kv(&payload, "patch_ws_bias",        WUBU_KV_F32, &m->cfg.patch_ws_bias,       4u, &n_kv);
    err |= bb_append_kv(&payload, "patch_attn_pool",      WUBU_KV_U32, &m->cfg.patch_attn_pool,     4u, &n_kv);
    err |= bb_append_kv(&payload, "mtp_seq",              WUBU_KV_U32, &m->cfg.mtp_seq,             4u, &n_kv);
    err |= bb_append_kv(&payload, "mtp_depth_decay",      WUBU_KV_F32, &m->cfg.mtp_depth_decay,     4u, &n_kv);
    err |= bb_append_kv(&payload, "mobius_proj",          WUBU_KV_U32, &m->cfg.mobius_proj,         4u, &n_kv);
    err |= bb_append_kv(&payload, "einstein_readout",     WUBU_KV_U32, &m->cfg.einstein_readout,    4u, &n_kv);
    err |= bb_append_kv(&payload, "lorentz_readout",      WUBU_KV_U32, &m->cfg.lorentz_readout,     4u, &n_kv);
    err |= bb_append_kv(&payload, "lorentz_curv",         WUBU_KV_F32, &m->cfg.lorentz_curv,        4u, &n_kv);
    err |= bb_append_kv(&payload, "lorentz_mix_init",     WUBU_KV_F32, &m->cfg.lorentz_mix_init,    4u, &n_kv);
    err |= bb_append_kv(&payload, "ball_flow_weight",     WUBU_KV_F32, &m->cfg.ball_flow_weight,    4u, &n_kv);
    err |= bb_append_kv(&payload, "ball_flow_steps",      WUBU_KV_U32, &m->cfg.ball_flow_steps,     4u, &n_kv);
    err |= bb_append_kv(&payload, "ball_flow_noise",      WUBU_KV_F32, &m->cfg.ball_flow_noise,     4u, &n_kv);
    err |= bb_append_kv(&payload, "ball_vae_weight",      WUBU_KV_F32, &m->cfg.ball_vae_weight,     4u, &n_kv);
    err |= bb_append_kv(&payload, "ball_vae_sigma",       WUBU_KV_F32, &m->cfg.ball_vae_sigma,      4u, &n_kv);
    err |= bb_append_kv(&payload, "product_head_split",   WUBU_KV_U32, &m->cfg.product_head_split,  4u, &n_kv);
    err |= bb_append_kv(&payload, "product_euc_curv",     WUBU_KV_F32, &m->cfg.product_euc_curv,    4u, &n_kv);
    err |= bb_append_kv(&payload, "riem_embed_adam",      WUBU_KV_U32, &m->cfg.riem_embed_adam,     4u, &n_kv);
    err |= bb_append_kv(&payload, "euclidparam_embed",    WUBU_KV_U32, &m->cfg.euclidparam_embed,   4u, &n_kv);
    err |= bb_append_kv(&payload, "euclidparam_readout",  WUBU_KV_U32, &m->cfg.euclidparam_readout, 4u, &n_kv);
    err |= bb_append_kv(&payload, "euclidparam_radius",   WUBU_KV_F32, &m->cfg.euclidparam_radius,  4u, &n_kv);
    err |= bb_append_kv(&payload, "shell_topk",           WUBU_KV_U32, &m->cfg.shell_topk,          4u, &n_kv);
    err |= bb_append_kv(&payload, "attn_kv_groups",       WUBU_KV_U32, &m->cfg.attn_kv_groups,      4u, &n_kv);
    err |= bb_append_kv(&payload, "ternary_proj",         WUBU_KV_U32, &m->cfg.ternary_proj,        4u, &n_kv);
    err |= bb_append_kv(&payload, "mup_base_width",       WUBU_KV_U32, &m->cfg.mup_base_width,      4u, &n_kv);
    err |= bb_append_kv(&payload, "patch_bigram_ent",     WUBU_KV_U32, &m->cfg.patch_bigram_ent,    4u, &n_kv);
    err |= bb_append_kv(&payload, "patch_ent_quantile",   WUBU_KV_F32, &m->cfg.patch_ent_quantile,  4u, &n_kv);
    err |= bb_append_kv(&payload, "patch_ent_learn_bias", WUBU_KV_U32, &m->cfg.patch_ent_learn_bias,4u, &n_kv);
    err |= bb_append_kv(&payload, "patch_len_reg",        WUBU_KV_F32, &m->cfg.patch_len_reg,       4u, &n_kv);
    err |= bb_append_kv(&payload, "patch_halo",           WUBU_KV_U32, &m->cfg.patch_halo,          4u, &n_kv);
    err |= bb_append_kv(&payload, "delta_integral_mix",   WUBU_KV_F32, &m->cfg.delta_integral_mix,  4u, &n_kv);
    err |= bb_append_kv(&payload, "delta_decoupled_gates",WUBU_KV_U32, &m->cfg.delta_decoupled_gates,4u,&n_kv);
    err |= bb_append_kv(&payload, "delta_decay_write_scale",WUBU_KV_U32,&m->cfg.delta_decay_write_scale,4u,&n_kv);
    err |= bb_append_kv(&payload, "attn_mix_gate",        WUBU_KV_U32, &m->cfg.attn_mix_gate,       4u, &n_kv);
    err |= bb_append_kv(&payload, "attn_hyp_evict",       WUBU_KV_U32, &m->cfg.attn_hyp_evict,      4u, &n_kv);
    err |= bb_append_kv(&payload, "loxorel",               WUBU_KV_U32, &m->cfg.loxorel,             4u, &n_kv);
    err |= bb_append_kv(&payload, "loxorel_eps",           WUBU_KV_F32, &m->cfg.loxorel_eps,         4u, &n_kv);
    err |= bb_append_kv(&payload, "loxorel_gamma",         WUBU_KV_F32, &m->cfg.loxorel_gamma,       4u, &n_kv);
    err |= bb_append_kv(&payload, "loxorel_eta",           WUBU_KV_F32, &m->cfg.loxorel_eta,         4u, &n_kv);
    err |= bb_append_kv(&payload, "loxorel_omega",         WUBU_KV_F32, &m->cfg.loxorel_omega,       4u, &n_kv);
    err |= bb_append_kv(&payload, "loxorel_beta",          WUBU_KV_F32, &m->cfg.loxorel_beta,        4u, &n_kv);
    err |= bb_append_kv(&payload, "huginn",                WUBU_KV_U32, &m->cfg.huginn,              4u, &n_kv);
    err |= bb_append_kv(&payload, "huginn_gamma_m",        WUBU_KV_F32, &m->cfg.huginn_gamma_m,      4u, &n_kv);
    err |= bb_append_kv(&payload, "huginn_gamma_a",        WUBU_KV_F32, &m->cfg.huginn_gamma_a,      4u, &n_kv);
    err |= bb_append_kv(&payload, "huginn_lambda_anc",     WUBU_KV_F32, &m->cfg.huginn_lambda_anc,   4u, &n_kv);
    err |= bb_append_kv(&payload, "huginn_pre_max",        WUBU_KV_U32, &m->cfg.huginn_pre_max,      4u, &n_kv);
    err |= bb_append_kv(&payload, "huginn_bptt",           WUBU_KV_U32, &m->cfg.huginn_bptt,         4u, &n_kv);
    err |= bb_append_kv(&payload, "huginn_bridge",         WUBU_KV_U32, &m->cfg.huginn_bridge,       4u, &n_kv);
    err |= bb_append_kv(&payload, "huginn_bridge_angle",   WUBU_KV_F32, &m->cfg.huginn_bridge_angle, 4u, &n_kv);
    err |= bb_append_kv(&payload, "llb",                   WUBU_KV_U32, &m->cfg.llb,                  4u, &n_kv);
    err |= bb_append_kv(&payload, "llb_dt",                WUBU_KV_F32, &m->cfg.llb_dt,               4u, &n_kv);
    err |= bb_append_kv(&payload, "llb_omega",             WUBU_KV_F32, &m->cfg.llb_omega,            4u, &n_kv);
    err |= bb_append_kv(&payload, "llb_vtilde_max",        WUBU_KV_F32, &m->cfg.llb_vtilde_max,       4u, &n_kv);
    err |= bb_append_kv(&payload, "llb_gamma_h",           WUBU_KV_F32, &m->cfg.llb_gamma_h,          4u, &n_kv);
    err |= bb_append_kv(&payload, "llb_lambda_anc",        WUBU_KV_F32, &m->cfg.llb_lambda_anc,       4u, &n_kv);
    err |= bb_append_kv(&payload, "llb_lambda_par",        WUBU_KV_F32, &m->cfg.llb_lambda_par,       4u, &n_kv);
    err |= bb_append_kv(&payload, "llb_m_e2_raw",          WUBU_KV_F32, &m->cfg.llb_m_e2_raw,         4u, &n_kv);
    err |= bb_append_kv(&payload, "llb_e_cap",             WUBU_KV_F32, &m->cfg.llb_e_cap,            4u, &n_kv);
    err |= bb_append_kv(&payload, "llb_q_max",             WUBU_KV_F32, &m->cfg.llb_q_max,            4u, &n_kv);
    err |= bb_append_kv(&payload, "llb_stem_r0",           WUBU_KV_F32, &m->cfg.llb_stem_r0,          4u, &n_kv);
    err |= bb_append_kv(&payload, "curv_moe_experts",   WUBU_KV_U32, &m->cfg.curv_moe_experts,  4u, &n_kv);
    err |= bb_append_kv(&payload, "curv_moe_topk",      WUBU_KV_U32, &m->cfg.curv_moe_topk,     4u, &n_kv);
    err |= bb_append_kv(&payload, "curv_moe_euclid",    WUBU_KV_U32, &m->cfg.curv_moe_euclid,   4u, &n_kv);
    err |= bb_append_kv(&payload, "curv_moe_temp",      WUBU_KV_F32, &m->cfg.curv_moe_temp,     4u, &n_kv);
    err |= bb_append_kv(&payload, "curv_moe_balance",   WUBU_KV_F32, &m->cfg.curv_moe_balance,  4u, &n_kv);
    err |= bb_append_kv(&payload, "curv_moe_curv_init", WUBU_KV_F32, &m->cfg.curv_moe_curv_init,4u, &n_kv);
    err |= bb_append_kv(&payload, "curv_moe_bias_rate", WUBU_KV_F32, &m->cfg.curv_moe_bias_rate,4u, &n_kv);
    err |= bb_append_kv(&payload, "curv_router_bal",    WUBU_KV_F32, &m->cfg.curv_router_bal,   4u, &n_kv);
    err |= bb_append_kv(&payload, "curv_router_curv_max", WUBU_KV_F32, &m->cfg.curv_router_curv_max, 4u, &n_kv);
    err |= bb_append_kv(&payload, "curv_router_curv_lo",  WUBU_KV_F32, &m->cfg.curv_router_curv_lo,  4u, &n_kv);
    err |= bb_append_kv(&payload, "curv_router_curv_init",WUBU_KV_F32, &m->cfg.curv_router_curv_init,4u, &n_kv);
    err |= bb_append_kv(&payload, "layer_transport",       WUBU_KV_U32, &m->cfg.layer_transport,      4u, &n_kv);
    err |= bb_append_kv(&payload, "shell_scale",           WUBU_KV_F32, &m->cfg.shell_scale,          4u, &n_kv);
    err |= bb_append_kv(&payload, "shell_spread_lambda",   WUBU_KV_F32, &m->cfg.shell_spread_lambda,  4u, &n_kv);
    err |= bb_append_kv(&payload, "entail_cone_weight",    WUBU_KV_F32, &m->cfg.entail_cone_weight,   4u, &n_kv);
    err |= bb_append_kv(&payload, "entail_cone_aperture",  WUBU_KV_F32, &m->cfg.entail_cone_aperture, 4u, &n_kv);
    err |= bb_append_kv(&payload, "entail_cone_grad_cap",  WUBU_KV_F32, &m->cfg.entail_cone_grad_cap, 4u, &n_kv);
    err |= bb_append_kv(&payload, "shell_schedule_warmup", WUBU_KV_U32, &m->cfg.shell_schedule_warmup,4u, &n_kv);
    err |= bb_append_kv(&payload, "shell_schedule_decay",  WUBU_KV_F32, &m->cfg.shell_schedule_decay, 4u, &n_kv);
    err |= bb_append_kv(&payload, "nest_transition",       WUBU_KV_U32, &m->cfg.nest_transition,      4u, &n_kv);
    err |= bb_append_kv(&payload, "ball_infonce_weight",   WUBU_KV_F32, &m->cfg.ball_infonce_weight,  4u, &n_kv);
    err |= bb_append_kv(&payload, "ball_infonce_temp",     WUBU_KV_F32, &m->cfg.ball_infonce_temp,    4u, &n_kv);
    err |= bb_append_kv(&payload, "ball_infonce_stride",   WUBU_KV_U32, &m->cfg.ball_infonce_stride,  4u, &n_kv);
    err |= bb_append_kv(&payload, "has_opt_state",     WUBU_KV_U32, &opt_flag,               4u, &n_kv);
    err |= bb_append_kv(&payload, "has_muon_state",    WUBU_KV_U32, &muon_flag,              4u, &n_kv);
    const char *vocab_kind = (m->cfg.vocab_size == WUBU_MODEL_MAX_VOCAB) ? "omni320" : "byte256";
    err |= bb_append_kv(&payload, "vocab_kind",        WUBU_KV_STR, vocab_kind,              (uint32_t)strlen(vocab_kind), &n_kv);
    /* Mother-seed provenance KVs (Plato's Key absorption) */
    err |= bb_append_kv(&payload, "mother_seed_repo",            WUBU_KV_STR, m->mother_seed_repo,
                        (uint32_t)strlen(m->mother_seed_repo), &n_kv);
    err |= bb_append_kv(&payload, "mother_seed_license",         WUBU_KV_STR, m->mother_seed_license,
                        (uint32_t)strlen(m->mother_seed_license), &n_kv);
    err |= bb_append_kv(&payload, "mother_seed_tensors_absorbed", WUBU_KV_U32,
                        &m->mother_seed_tensors_absorbed, 4u, &n_kv);
    err |= bb_append_kv(&payload, "mother_seed_spectral_energy", WUBU_KV_F32,
                        &m->mother_seed_spectral_energy, 4u, &n_kv);
    uint32_t core_mask = WUBU_CORE_KV_ALL;
    err |= bb_append_kv(&payload, "core_mask",         WUBU_KV_U32, &core_mask,              4u, &n_kv);
    uint64_t cfg_hash = wubu_config_fingerprint(&m->cfg);
    err |= bb_append_kv(&payload, "cfg_hash",            WUBU_KV_U64, &cfg_hash,               8u, &n_kv);
    err |= bb_append_kv(&payload, "sampler_rng",         WUBU_KV_U64, &m->sampler_rng,         8u, &n_kv);
    err |= bb_append_kv(&payload, "schedule_steps_done", WUBU_KV_U64, &m->schedule_steps_done, 8u, &n_kv);
    err |= bb_append_kv(&payload, "saved_num_workers",   WUBU_KV_U32, &m->saved_num_workers,   4u, &n_kv);
    /* Wave 5C Domain 08 & 09 provenance and integrity KVs */
    {
        uint32_t fmt_rev    = WUBU_CKPT_FORMAT_REV;
        uint32_t t_align    = WUBU_CKPT_TENSOR_ALIGN;
        uint32_t endian_tag = WUBU_CKPT_ENDIAN_MAGIC;
        uint32_t hdr_abi_sz = (uint32_t)sizeof(WuBuSelfDescHeader);
        uint32_t flt_abi_sz = (uint32_t)sizeof(float);
        uint64_t created_ts = m->created_unix ? m->created_unix : (uint64_t)time(NULL);
        char build_id[64];
        snprintf(build_id, sizeof(build_id), "c11-hdr%u-flt%u-mod%zu",
                 hdr_abi_sz, flt_abi_sz, sizeof(WuBuModel));
        uint64_t opt_nelems = has_opt ? (uint64_t)m->n_params : 0ULL;
        uint64_t opt_m_h = (has_opt && m->opt_m) ? fnv1a_update(14695981039346656037ULL, m->opt_m, m->n_params * sizeof(float)) : 0ULL;
        uint64_t opt_v_h = (has_opt && m->opt_v) ? fnv1a_update(14695981039346656037ULL, m->opt_v, m->n_params * sizeof(float)) : 0ULL;
        uint64_t t_manifest_h = 14695981039346656037ULL;
        for (size_t ti = 0; ti < n_tensors; ti++) {
            uint64_t th = fnv1a_update(14695981039346656037ULL, refs[ti].ptr, refs[ti].n_elems * sizeof(float));
            t_manifest_h = fnv1a_update(t_manifest_h, &th, sizeof(th));
        }
        err |= bb_append_kv(&payload, "format_rev",            WUBU_KV_U32, &fmt_rev,              4u, &n_kv);
        err |= bb_append_kv(&payload, "tensor_align",          WUBU_KV_U32, &t_align,              4u, &n_kv);
        err |= bb_append_kv(&payload, "endian",                WUBU_KV_U32, &endian_tag,           4u, &n_kv);
        err |= bb_append_kv(&payload, "header_abi_bytes",      WUBU_KV_U32, &hdr_abi_sz,           4u, &n_kv);
        err |= bb_append_kv(&payload, "abi_sizeof_float",      WUBU_KV_U32, &flt_abi_sz,           4u, &n_kv);
        err |= bb_append_kv(&payload, "build_id",              WUBU_KV_STR, build_id,              (uint32_t)strlen(build_id), &n_kv);
        err |= bb_append_kv(&payload, "created_unix",          WUBU_KV_U64, &created_ts,           8u, &n_kv);
        err |= bb_append_kv(&payload, "shuffle_seed",          WUBU_KV_U64, &m->shuffle_seed,      8u, &n_kv);
        err |= bb_append_kv(&payload, "data_fp",               WUBU_KV_U64, &m->data_fp,           8u, &n_kv);
        err |= bb_append_kv(&payload, "hive_sync_rounds",      WUBU_KV_U64, &m->hive_sync_rounds,  8u, &n_kv);
        err |= bb_append_kv(&payload, "best_val_step",         WUBU_KV_U64, &m->best_val_step,     8u, &n_kv);
        err |= bb_append_kv(&payload, "last_lr_max",           WUBU_KV_F32, &m->last_lr_max,       4u, &n_kv);
        err |= bb_append_kv(&payload, "last_weight_decay",     WUBU_KV_F32, &m->last_weight_decay, 4u, &n_kv);
        err |= bb_append_kv(&payload, "last_grad_clip",        WUBU_KV_F32, &m->last_grad_clip,    4u, &n_kv);
        err |= bb_append_kv(&payload, "opt_n_elems",           WUBU_KV_U64, &opt_nelems,           8u, &n_kv);
        err |= bb_append_kv(&payload, "opt_m_fnv1a",           WUBU_KV_U64, &opt_m_h,              8u, &n_kv);
        err |= bb_append_kv(&payload, "opt_v_fnv1a",           WUBU_KV_U64, &opt_v_h,              8u, &n_kv);
        err |= bb_append_kv(&payload, "tensor_manifest_fnv1a", WUBU_KV_U64, &t_manifest_h,         8u, &n_kv);
    }
    const char *quant_scheme = "f32";
    uint32_t tensor_desc_count = (uint32_t)n_tensors;
    err |= bb_append_kv(&payload, "quantization",            WUBU_KV_STR, quant_scheme,           (uint32_t)strlen(quant_scheme), &n_kv);
    err |= bb_append_kv(&payload, "tensor_descriptor_count", WUBU_KV_U32, &tensor_desc_count,    4u, &n_kv);
    err |= bb_append_kv(&payload, "tensor_descriptor_bytes", WUBU_KV_U32, &tensor_desc_bytes,     4u, &n_kv);
    err |= bb_append_kv(&payload, "tensor_descriptor_crc32c", WUBU_KV_U32, &tensor_desc_crc,      4u, &n_kv);
    err |= bb_append_kv(&payload, "tensor_descriptors",      WUBU_KV_STR, tensor_descs,          tensor_desc_bytes, &n_kv);
    uint8_t *mp2s_blob = NULL;
    if (include_opt_state && m->mp2s_ctx) {
        WuBuMp2sState *mst = (WuBuMp2sState *)m->mp2s_ctx;
        size_t nb = wubu_mp2s_state_blob_bytes(mst);
        size_t wrote = 0;
        mp2s_blob = (uint8_t *)malloc(nb ? nb : 1u);
        if (mp2s_blob && nb <= UINT32_MAX &&
            wubu_mp2s_state_export(mst, mp2s_blob, nb, &wrote) == 0) {
            err |= bb_append_kv(&payload, "mp2s_state", WUBU_KV_STR, mp2s_blob, (uint32_t)wrote, &n_kv);
        }
    }
    free(tensor_descs);
    tensor_descs = NULL;
    uint32_t crc32c_placeholder = 0u;
    size_t crc32c_val_off = 0u;
    {
        uint32_t klen_c = (uint32_t)strlen("crc32c_tensors");
        uint32_t vt_c = WUBU_KV_U32, vl_c = 4u;
        err |= bb_append(&payload, &klen_c, 4u);
        err |= bb_append(&payload, "crc32c_tensors", klen_c);
        err |= bb_append(&payload, &vt_c, 4u);
        err |= bb_append(&payload, &vl_c, 4u);
        crc32c_val_off = payload.len;
        err |= bb_append(&payload, &crc32c_placeholder, 4u);
        n_kv++;
    }
    uint64_t file_size_placeholder = 0ULL;
    size_t file_size_val_off = 0u;
    {
        uint32_t klen_fs = (uint32_t)strlen("file_size_bytes");
        uint32_t vt_fs = WUBU_KV_U64, vl_fs = 8u;
        err |= bb_append(&payload, &klen_fs, 4u);
        err |= bb_append(&payload, "file_size_bytes", klen_fs);
        err |= bb_append(&payload, &vt_fs, 4u);
        err |= bb_append(&payload, &vl_fs, 4u);
        file_size_val_off = payload.len;
        err |= bb_append(&payload, &file_size_placeholder, 8u);
        n_kv++;
    }
    {
        uint32_t nl = m->cfg.n_layers;
        if (nl > WUBU_MODEL_MAX_LAYERS) nl = WUBU_MODEL_MAX_LAYERS;
        float curv_arr[WUBU_MODEL_MAX_LAYERS];
        for (uint32_t l = 0; l < nl; l++) curv_arr[l] = (float)wubu_layer_curvature(m, l);
        err |= bb_append_kv(&payload, "curvatures",    WUBU_KV_F32_ARR, curv_arr,            nl * (uint32_t)sizeof(float), &n_kv);
    }
    {
        uint32_t nb = m->cfg.nested_balls;
        if (nb == 0u) nb = 1u;
        if (nb > WUBU_BALL_SSM_MAX_NESTED) nb = WUBU_BALL_SSM_MAX_NESTED;
        uint32_t stored_nb = m->cfg.nested_balls ? m->cfg.nested_balls : 1u;
        err |= bb_append_kv(&payload, "nested_balls", WUBU_KV_U32, &stored_nb, 4u, &n_kv);
        float radii[WUBU_BALL_SSM_MAX_NESTED];
        double curv_arr[WUBU_BALL_SSM_MAX_NESTED];
        double scale_arr[WUBU_BALL_SSM_MAX_NESTED];
        if (wubu_ball_ssm_golden_chain(1.0, nb, curv_arr, scale_arr) != 0) {
            for (uint32_t k = 0; k < nb; k++) scale_arr[k] = 1.0;
        }
        for (uint32_t k = 0; k < nb; k++) radii[k] = (float)scale_arr[k];
        err |= bb_append_kv(&payload, "nested_radii", WUBU_KV_F32_ARR, radii,
                            nb * (uint32_t)sizeof(float), &n_kv);
    }

    /* CRC-verified section table: stored as the last KV entry, carrying the
     * byte offset/length/CRC32C of the KV prefix and the named-tensor region. */
    unsigned char section_blob[sizeof(WuBuCheckpointSectionTable)];
    memset(section_blob, 0, sizeof(section_blob));
    size_t section_val_off = 0u;
    {
        uint32_t klen_s = (uint32_t)strlen("section_table");
        uint32_t vt_s = WUBU_KV_STR;
        uint32_t vl_s = (uint32_t)sizeof(section_blob);
        err |= bb_append(&payload, &klen_s, 4u);
        err |= bb_append(&payload, "section_table", klen_s);
        err |= bb_append(&payload, &vt_s, 4u);
        err |= bb_append(&payload, &vl_s, 4u);
        section_val_off = payload.len;
        err |= bb_append(&payload, section_blob, sizeof(section_blob));
        n_kv++;
    }

    size_t tensors_start_off = payload.len;
    for (size_t i = 0; i < n_tensors && err == 0; i++) {
        uint32_t nlen = (uint32_t)strlen(refs[i].name);
        uint64_t nel  = (uint64_t)refs[i].n_elems;
        err |= bb_append(&payload, &nlen, sizeof(nlen));
        err |= bb_append(&payload, refs[i].name, nlen);
        err |= bb_append(&payload, &nel, sizeof(nel));
        err |= bb_append(&payload, refs[i].ptr, refs[i].n_elems * sizeof(float));
    }
    free(refs);
    if (err != 0) {
        free(payload.data);
    free(mp2s_blob);
        return -1;
    }

    /* Stamp final section offsets/CRCs into the section_table KV value. */
    const size_t tensors_end_off = payload.len;
    {
        WuBuCheckpointSectionTable sects;
        memset(&sects, 0, sizeof(sects));
        sects.magic = WUBU_CKPT_SECTION_MAGIC;
        sects.n_sections = 2u;
        sects.sections[0].tag         = WUBU_CKPT_SECTION_KV;
        sects.sections[0].byte_offset = 0u;
        sects.sections[0].byte_length = (uint64_t)section_val_off;
        sects.sections[1].tag         = WUBU_CKPT_SECTION_TENSORS;
        sects.sections[1].byte_offset = (uint64_t)tensors_start_off;
        sects.sections[1].byte_length = (uint64_t)(tensors_end_off - tensors_start_off);
        if (section_val_off + sizeof(sects) <= payload.len) {
            sects.sections[1].crc32c = wubu_crc32c(payload.data + tensors_start_off,
                                                   tensors_end_off - tensors_start_off);
        }
        memcpy(payload.data + section_val_off, &sects, sizeof(sects));
    }

    uint64_t exact_file_bytes = (uint64_t)sizeof(WuBuSelfDescHeader) + (uint64_t)payload.len;
    if (file_size_val_off + 8u <= payload.len) {
        memcpy(payload.data + file_size_val_off, &exact_file_bytes, 8u);
    }
    if (crc32c_val_off + 4u <= payload.len && tensors_start_off <= tensors_end_off) {
        uint32_t tcrc = wubu_crc32c(payload.data + tensors_start_off,
                                    tensors_end_off - tensors_start_off);
        memcpy(payload.data + crc32c_val_off, &tcrc, 4u);
    }
    /* The KV prefix is final now (file_size_bytes + crc32c_tensors stamped). */
    {
        WuBuCheckpointSectionTable sects;
        memcpy(&sects, payload.data + section_val_off, sizeof(sects));
        sects.sections[0].crc32c = wubu_crc32c(payload.data, section_val_off);
        memcpy(payload.data + section_val_off, &sects, sizeof(sects));
    }

    WuBuSelfDescHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, WUBU_MAGIC, 8);
    hdr.n_kv            = n_kv;
    hdr.n_tensors       = (uint32_t)n_tensors;
    hdr.step            = m->step;
    hdr.tokens_seen     = m->tokens_seen;
    hdr.best_val_bpc    = m->best_val_bpc;
    hdr.last_train_loss = m->last_train_loss;
    hdr.fnv1a_checksum  = 0ULL;

    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, &hdr, sizeof(hdr));
    h = fnv1a_update(h, payload.data, payload.len);
    hdr.fnv1a_checksum = h;

    /* W2500-1751: Journaled pre-rename checkpoint transaction */
    WuBuJournalRecord jrec;
    memset(&jrec, 0, sizeof(jrec));
    jrec.step        = m->step;
    jrec.tokens_seen = m->tokens_seen;
    jrec.param_crc   = fnv1a_update(14695981039346656037ULL, m->params, m->n_params * sizeof(float));
    jrec.opt_crc     = (has_opt && m->opt_m) ? fnv1a_update(14695981039346656037ULL, m->opt_m, m->n_params * sizeof(float)) : 0ULL;
    jrec.committed   = 0u;

    size_t plen = strlen(path);
    char *tmp_path = (char *)malloc(plen + 8u);
    char *jrn_path = (char *)malloc(plen + 16u);
    if (!tmp_path || !jrn_path) { free(tmp_path); free(jrn_path); free(payload.data); return -1; }
    snprintf(tmp_path, plen + 8u,  "%s.tmp", path);
    snprintf(jrn_path, plen + 16u, "%s.journal", path);

    bool ok = true;
    {
        FILE *jfp = fopen(jrn_path, "wb");
        if (!jfp) ok = false;
        else {
            if (fwrite(&jrec, sizeof(jrec), 1, jfp) != 1) ok = false;
            if (ok && fflush(jfp) != 0) ok = false;
            if (ok) { int jfd = fileno(jfp); if (jfd >= 0 && fsync(jfd) != 0) ok = false; }
            if (fclose(jfp) != 0) ok = false;
        }
    }

    if (ok) {
        FILE *fp = fopen(tmp_path, "wb");
        if (!fp) ok = false;
        else {
            ok = (fwrite(&hdr, sizeof(hdr), 1, fp) == 1) &&
                 (fwrite(payload.data, 1, payload.len, fp) == payload.len);
            if (ok && fflush(fp) != 0) ok = false;
            if (ok) {
                int fd = fileno(fp);
#if defined(__linux__)
                if (fd >= 0 && fdatasync(fd) != 0) ok = false;
#else
                if (fd >= 0 && fsync(fd) != 0) ok = false;
#endif
            }
            if (fclose(fp) != 0) ok = false;
        }
    }
    free(payload.data);

    if (ok) {
        if (rename(tmp_path, path) != 0) {
            ok = false;
        } else {
            /* W2500-1764: parent-directory fsync after atomic rename */
            const char *slash = strrchr(path, '/');
            char dir_buf[1024];
            if (slash && (size_t)(slash - path) < sizeof(dir_buf) - 1u) {
                size_t dlen = (size_t)(slash - path);
                if (dlen == 0u) { dir_buf[0] = '/'; dir_buf[1] = '\0'; }
                else { memcpy(dir_buf, path, dlen); dir_buf[dlen] = '\0'; }
            } else {
                dir_buf[0] = '.'; dir_buf[1] = '\0';
            }
#ifdef O_DIRECTORY
            int dfd = open(dir_buf, O_RDONLY | O_DIRECTORY);
#else
            int dfd = open(dir_buf, O_RDONLY);
#endif
            if (dfd >= 0) {
                (void)fsync(dfd);
                close(dfd);
            }
        }
    } else {
        remove(tmp_path);
    }
    if (ok) {
        jrec.committed = 1u;
        FILE *jfp = fopen(jrn_path, "wb");
        if (jfp) {
            (void)fwrite(&jrec, sizeof(jrec), 1, jfp);
            (void)fflush(jfp);
            int jfd = fileno(jfp);
            if (jfd >= 0) (void)fsync(jfd);
            (void)fclose(jfp);
        }
    }
    free(tmp_path);
    free(jrn_path);
    return ok ? 0 : -1;
}

static bool wubu_tensor_name_ends_with(const char *name, uint32_t nlen,
                                       const char *suffix)
{
    size_t slen = strlen(suffix);
    return (size_t)nlen >= slen && memcmp(name + (size_t)nlen - slen, suffix, slen) == 0;
}

static bool wubu_checkpoint_scan_tensors(const uint8_t *payload, size_t payload_len,
                                         size_t pos, uint32_t n_tensors,
                                         bool *has_geo_tau, bool *has_lm_head,
                                         bool *has_ssm, bool *has_moe,
                                         bool *has_lorentz, bool *has_nest_rot,
                                         bool *has_curv_router, bool *has_nested)
{
    for (uint32_t i = 0; i < n_tensors; i++) {
        if (pos + 4u > payload_len) return false;
        uint32_t nlen = 0u;
        memcpy(&nlen, payload + pos, 4u);
        pos += 4u;
        if (pos + (size_t)nlen + 8u > payload_len) return false;
        const char *tname = (const char *)(payload + pos);
        pos += (size_t)nlen;
        uint64_t nel = 0ULL;
        memcpy(&nel, payload + pos, 8u);
        pos += 8u;
        if (nel > (uint64_t)(payload_len - pos) / sizeof(float)) return false;
        pos += (size_t)nel * sizeof(float);
        if (nlen == 7u && memcmp(tname, "geo_tau", 7u) == 0) *has_geo_tau = true;
        if ((nlen == 7u && memcmp(tname, "lm_head", 7u) == 0) ||
            (nlen == 10u && memcmp(tname, "lm_head_up", 10u) == 0) ||
            (nlen == 10u && memcmp(tname, "lm_head_dn", 10u) == 0)) *has_lm_head = true;
        if (wubu_tensor_name_ends_with(tname, nlen, ".ssm.contraction_w")) *has_ssm = true;
        if (wubu_tensor_name_ends_with(tname, nlen, ".moe_proto")) *has_moe = true;
        if ((nlen == 11u && memcmp(tname, "lorentz_mix", 11u) == 0) ||
            (nlen == 13u && memcmp(tname, "lorentz_scale", 13u) == 0)) *has_lorentz = true;
        if (wubu_tensor_name_ends_with(tname, nlen, ".nest_rot")) *has_nest_rot = true;
        if (wubu_tensor_name_ends_with(tname, nlen, ".curv_router")) *has_curv_router = true;
        if (wubu_tensor_name_ends_with(tname, nlen, ".ssm.nested_curv") ||
            wubu_tensor_name_ends_with(tname, nlen, ".ssm.nested_gate")) *has_nested = true;
    }
    return true;
}

static int wubu_load_from_buffer(WuBuModel *m, const char *path_label,
                                 const uint8_t *file_buf, size_t file_len,
                                 const WuBuConfig *override_cfg,
                                 size_t *out_loaded, size_t *out_total)
{
    const uint8_t *mp2s_blob_ptr = NULL;
    uint32_t mp2s_blob_len = 0;

    if (!m || !file_buf || file_len < sizeof(WuBuSelfDescHeader)) return -1;
    WuBuSelfDescHeader hdr;
    memcpy(&hdr, file_buf, sizeof(hdr));
    if (memcmp(hdr.magic, WUBU_MAGIC, 8) != 0) return -1;
    if (hdr.n_tensors == 0u || hdr.n_tensors > 65536u) return -3;

    const uint8_t *payload = file_buf + sizeof(hdr);
    size_t payload_len = file_len - sizeof(hdr);

    WuBuSelfDescHeader hdr_zero = hdr;
    hdr_zero.fnv1a_checksum = 0ULL;
    uint64_t expected = 14695981039346656037ULL;
    expected = fnv1a_update(expected, &hdr_zero, sizeof(hdr_zero));
    expected = fnv1a_update(expected, payload, payload_len);
    if (expected != hdr.fnv1a_checksum) return -2;

    WuBuConfig cfg = override_cfg ? *override_cfg : wubu_preset(WUBU_SCALE_BASE);
    uint32_t has_opt_state  = 0u;
    uint32_t has_muon_state = 0u;
    uint32_t seen_core_mask = 0u;
    uint32_t decl_core_mask = 0u;
    bool     has_decl_mask  = false;
    uint64_t stored_cfg_hash     = 0ULL;
    bool     has_cfg_hash        = false;
    bool     has_ngram_buckets   = false;
    bool     has_hyp_rmsnorm_kv  = false;
    bool     has_hyp_rope_kv     = false;
    bool     has_nested_balls_kv = false;
    bool     has_geodesic_decode_kv = false;
    bool     has_ssm_mask_kv = false;
    bool     has_lorentz_readout_kv = false;
    bool     has_curv_moe_experts_kv = false;
    bool     has_curv_router_kv = false;
    bool     has_shell_scale_kv = false;
    bool     has_shell_spread_kv = false;
    bool     has_nest_transition_kv = false;
    bool     has_ball_hops_kv = false;
    bool     has_euclidparam_embed_kv = false;
    bool     has_euclidparam_readout_kv = false;
    bool     has_radial_tower_kv = false;
    bool     legacy_nested_missing = false;
    uint32_t stored_hyp_rmsnorm  = 0u;
    uint32_t stored_hyp_rope     = 0u;
    uint32_t stored_nested_balls = 1u;
    uint64_t stored_file_bytes   = 0ULL;
    bool     has_file_bytes      = false;
    uint64_t stored_sampler_rng  = 0ULL;
    uint64_t stored_sched_steps  = 0ULL;
    uint32_t stored_num_workers  = 0u;
    uint64_t stored_created_unix = 0ULL;
    uint64_t stored_shuffle_seed = 0ULL;
    uint64_t stored_data_fp      = 0ULL;
    uint64_t stored_hive_rounds  = 0ULL;
    uint64_t stored_best_step    = 0ULL;
    float    stored_last_lr      = 0.0f;
    float    stored_last_wd      = 0.0f;
    float    stored_last_gclip   = 0.0f;
    uint64_t stored_opt_nelems   = 0ULL;
    uint64_t stored_opt_m_fnv    = 0ULL;
    uint64_t stored_opt_v_fnv    = 0ULL;
    bool     has_opt_hashes      = false;
    uint32_t stored_crc32c       = 0u;
    bool     has_crc32c          = false;
    const uint8_t *stored_tensor_descs = NULL;
    uint32_t stored_tensor_desc_count = 0u;
    uint32_t stored_tensor_desc_bytes = 0u;
    uint32_t stored_tensor_desc_crc   = 0u;
    bool     has_tensor_descs         = false;
    bool     has_tensor_desc_count    = false;
    bool     has_f32_quantization     = false;
    const uint8_t *stored_section_table = NULL;
    uint32_t stored_section_table_bytes = 0u;
    bool     has_section_table          = false;
    float    stored_curvs[WUBU_MODEL_MAX_LAYERS];
    uint32_t n_stored_curvs  = 0u;
    char     stored_mseed_repo[192];
    char     stored_mseed_license[96];
    uint32_t stored_mseed_tensors = 0u;
    float    stored_mseed_energy  = 0.0f;
    stored_mseed_repo[0] = '\0';
    stored_mseed_license[0] = '\0';
    size_t pos = 0u;
    for (uint32_t i = 0; i < hdr.n_kv; i++) {
        if (pos + 4u > payload_len) return -1;
        uint32_t klen = 0u;
        memcpy(&klen, payload + pos, 4u); pos += 4u;
        if (pos + (size_t)klen + 8u > payload_len) return -1;
        const char *key = (const char *)(payload + pos);
        pos += (size_t)klen;
        uint32_t vtype = 0u, vlen = 0u;
        memcpy(&vtype, payload + pos, 4u); pos += 4u;
        memcpy(&vlen,  payload + pos, 4u); pos += 4u;
        if (pos + (size_t)vlen > payload_len) return -1;
        const uint8_t *vptr = payload + pos;
        pos += (size_t)vlen;

        #define MATCH_KEY(s) (klen == (uint32_t)strlen(s) && memcmp(key, (s), klen) == 0)
        if (vtype == WUBU_KV_STR && MATCH_KEY("vocab_kind")) {
            if (!((vlen == 7u && memcmp(vptr, "byte256", 7u) == 0) || (vlen == 7u && memcmp(vptr, "omni320", 7u) == 0))) return -4;
        } else if (vtype == WUBU_KV_STR && MATCH_KEY("quantization")) {
            if (vlen != 3u || memcmp(vptr, "f32", 3u) != 0) return -4;
            has_f32_quantization = true;
        } else if (vtype == WUBU_KV_STR && MATCH_KEY("mp2s_state")) {
            mp2s_blob_ptr = vptr;
            mp2s_blob_len = vlen;
        } else if (vtype == WUBU_KV_STR && MATCH_KEY("tensor_descriptors")) {
            stored_tensor_descs = vptr;
            stored_tensor_desc_bytes = vlen;
            has_tensor_descs = true;
        } else if (vtype == WUBU_KV_STR && MATCH_KEY("section_table")) {
            stored_section_table = vptr;
            stored_section_table_bytes = vlen;
            has_section_table = true;
        } else if (vtype == WUBU_KV_STR && MATCH_KEY("mother_seed_repo")) {
            size_t mlen = (vlen < sizeof(stored_mseed_repo) - 1u) ? (size_t)vlen : (sizeof(stored_mseed_repo) - 1u);
            memcpy(stored_mseed_repo, vptr, mlen);
            stored_mseed_repo[mlen] = '\0';
        } else if (vtype == WUBU_KV_STR && MATCH_KEY("mother_seed_license")) {
            size_t mlen = (vlen < sizeof(stored_mseed_license) - 1u) ? (size_t)vlen : (sizeof(stored_mseed_license) - 1u);
            memcpy(stored_mseed_license, vptr, mlen);
            stored_mseed_license[mlen] = '\0';
        } else if (vtype == WUBU_KV_U32 && vlen == 4u && MATCH_KEY("mother_seed_tensors_absorbed")) {
            memcpy(&stored_mseed_tensors, vptr, 4u);
        } else if (vtype == WUBU_KV_F32 && vlen == 4u && MATCH_KEY("mother_seed_spectral_energy")) {
            memcpy(&stored_mseed_energy, vptr, 4u);
        } else if (vtype == WUBU_KV_U64 && vlen == 8u && MATCH_KEY("cfg_hash")) {
            memcpy(&stored_cfg_hash, vptr, 8u);
            has_cfg_hash = true;
        } else if (vtype == WUBU_KV_U64 && vlen == 8u && MATCH_KEY("file_size_bytes")) {
            memcpy(&stored_file_bytes, vptr, 8u);
            has_file_bytes = true;
        } else if (vtype == WUBU_KV_U64 && vlen == 8u && MATCH_KEY("sampler_rng")) {
            memcpy(&stored_sampler_rng, vptr, 8u);
        } else if (vtype == WUBU_KV_U64 && vlen == 8u && MATCH_KEY("created_unix")) {
            memcpy(&stored_created_unix, vptr, 8u);
        } else if (vtype == WUBU_KV_U64 && vlen == 8u && MATCH_KEY("schedule_steps_done")) {
            memcpy(&stored_sched_steps, vptr, 8u);
        } else if (vtype == WUBU_KV_U64 && vlen == 8u && MATCH_KEY("shuffle_seed")) {
            memcpy(&stored_shuffle_seed, vptr, 8u);
        } else if (vtype == WUBU_KV_U64 && vlen == 8u && MATCH_KEY("data_fp")) {
            memcpy(&stored_data_fp, vptr, 8u);
        } else if (vtype == WUBU_KV_U64 && vlen == 8u && MATCH_KEY("hive_sync_rounds")) {
            memcpy(&stored_hive_rounds, vptr, 8u);
        } else if (vtype == WUBU_KV_U64 && vlen == 8u && MATCH_KEY("best_val_step")) {
            memcpy(&stored_best_step, vptr, 8u);
        } else if (vtype == WUBU_KV_U64 && vlen == 8u && MATCH_KEY("opt_n_elems")) {
            memcpy(&stored_opt_nelems, vptr, 8u);
            has_opt_hashes = true;
        } else if (vtype == WUBU_KV_U64 && vlen == 8u && MATCH_KEY("opt_m_fnv1a")) {
            memcpy(&stored_opt_m_fnv, vptr, 8u);
        } else if (vtype == WUBU_KV_U64 && vlen == 8u && MATCH_KEY("opt_v_fnv1a")) {
            memcpy(&stored_opt_v_fnv, vptr, 8u);
        } else if (vtype == WUBU_KV_F32 && vlen == 4u && MATCH_KEY("last_lr_max")) {
            memcpy(&stored_last_lr, vptr, 4u);
        } else if (vtype == WUBU_KV_F32 && vlen == 4u && MATCH_KEY("last_weight_decay")) {
            memcpy(&stored_last_wd, vptr, 4u);
        } else if (vtype == WUBU_KV_F32 && vlen == 4u && MATCH_KEY("last_grad_clip")) {
            memcpy(&stored_last_gclip, vptr, 4u);
        } else if (vtype == WUBU_KV_F32_ARR && MATCH_KEY("curvatures")) {
            uint32_t nc = vlen / (uint32_t)sizeof(float);
            if (nc > WUBU_MODEL_MAX_LAYERS) nc = WUBU_MODEL_MAX_LAYERS;
            memcpy(stored_curvs, vptr, (size_t)nc * sizeof(float));
            n_stored_curvs = nc;
        } else if (vtype == WUBU_KV_U32 && vlen == 4u) {
            uint32_t u = 0u;
            memcpy(&u, vptr, 4u);
            if (MATCH_KEY("has_opt_state")) {
                has_opt_state = u;
                seen_core_mask |= WUBU_CORE_KV_HAS_OPT_STATE;
            } else if (MATCH_KEY("has_muon_state")) {
                has_muon_state = u;
            } else if (MATCH_KEY("core_mask")) {
                decl_core_mask = u;
                has_decl_mask = true;
            } else if (MATCH_KEY("saved_num_workers")) {
                stored_num_workers = u;
            } else if (MATCH_KEY("format_rev")) {
                if (u > WUBU_CKPT_FORMAT_REV) return -4;
            } else if (MATCH_KEY("endian")) {
                if (u != WUBU_CKPT_ENDIAN_MAGIC) return -4;
            } else if (MATCH_KEY("header_abi_bytes")) {
                if (u != (uint32_t)sizeof(WuBuSelfDescHeader)) return -4;
            } else if (MATCH_KEY("tensor_align")) {
                if (u == 0u || (u & (u - 1u)) != 0u) return -4;
            } else if (MATCH_KEY("tensor_descriptor_count")) {
                stored_tensor_desc_count = u;
                has_tensor_desc_count = true;
            } else if (MATCH_KEY("tensor_descriptor_bytes")) {
                stored_tensor_desc_bytes = u;
            } else if (MATCH_KEY("tensor_descriptor_crc32c")) {
                stored_tensor_desc_crc = u;
            } else if (MATCH_KEY("crc32c_tensors")) {
                stored_crc32c = u;
                has_crc32c = true;
            } else {
                if      (MATCH_KEY("n_layers"))       { seen_core_mask |= WUBU_CORE_KV_N_LAYERS;   if (!override_cfg) cfg.n_layers       = u; }
                else if (MATCH_KEY("d_model"))        { seen_core_mask |= WUBU_CORE_KV_D_MODEL;    if (!override_cfg) cfg.d_model        = u; }
                else if (MATCH_KEY("n_heads"))        {                                             if (!override_cfg) cfg.n_heads        = u; }
                else if (MATCH_KEY("d_ff"))           { seen_core_mask |= WUBU_CORE_KV_D_FF;       if (!override_cfg) cfg.d_ff           = u; }
                else if (MATCH_KEY("vocab_size"))     { seen_core_mask |= WUBU_CORE_KV_VOCAB_SIZE; if (!override_cfg) cfg.vocab_size     = u; }
                else if (MATCH_KEY("ctx_len"))        { seen_core_mask |= WUBU_CORE_KV_CTX_LEN;    if (!override_cfg) cfg.ctx_len        = u; }
                else if (MATCH_KEY("euclidean_mode")) { seen_core_mask |= WUBU_CORE_KV_EUCLIDEAN;  if (!override_cfg) cfg.euclidean_mode = u; }
                else if (MATCH_KEY("n_loops"))        { seen_core_mask |= WUBU_CORE_KV_N_LOOPS;    if (!override_cfg) cfg.n_loops        = u; }
                else if (!override_cfg && MATCH_KEY("loop_all_layers")) cfg.loop_all_layers = u;
            else if (!override_cfg && MATCH_KEY("mtp_steps"))      cfg.mtp_steps      = u;
            else if (!override_cfg && MATCH_KEY("patch_size"))            cfg.patch_size            = u;
            else if (!override_cfg && MATCH_KEY("patch_mode"))            cfg.patch_mode            = u;
            else if (!override_cfg && MATCH_KEY("patch_max_bytes"))       cfg.patch_max_bytes       = u;
            else if (!override_cfg && MATCH_KEY("per_head_curv"))         cfg.per_head_curv         = u;
            else if (!override_cfg && MATCH_KEY("adaptive_tangent_beta")) cfg.adaptive_tangent_beta = u;
            else if (!override_cfg && MATCH_KEY("orth_inject"))           cfg.orth_inject           = u;
            else if (MATCH_KEY("hyp_rmsnorm")) {
                if (u > 1u) return -4;
                stored_hyp_rmsnorm = u;
                has_hyp_rmsnorm_kv = true;
                if (!override_cfg) cfg.hyp_rmsnorm = u;
            }
            else if (MATCH_KEY("hyp_rope")) {
                if (u > 1u) return -4;
                stored_hyp_rope = u;
                has_hyp_rope_kv = true;
                if (!override_cfg) cfg.hyp_rope = u;
            }
            else if (MATCH_KEY("nested_balls")) {
                if (u == 0u || u > WUBU_BALL_SSM_MAX_NESTED) return -4;
                stored_nested_balls = u;
                has_nested_balls_kv = true;
                if (!override_cfg) cfg.nested_balls = u;
            }
            else if (!override_cfg && MATCH_KEY("res_init_scale"))        cfg.res_init_scale        = u;
            else if (!override_cfg && MATCH_KEY("attn_qk_norm"))          cfg.attn_qk_norm          = u;
            else if (!override_cfg && MATCH_KEY("head_gate"))             cfg.head_gate             = u;
            else if (!override_cfg && MATCH_KEY("value_res"))             cfg.value_res             = u;
            else if (!override_cfg && MATCH_KEY("res_scale"))             cfg.res_scale             = u;
            else if (!override_cfg && MATCH_KEY("tie_embeddings"))        cfg.tie_embeddings        = u;
            else if (!override_cfg && MATCH_KEY("geodesic_decode")) {
                has_geodesic_decode_kv = true;
                cfg.geodesic_decode = u;
            }
            else if (!override_cfg && MATCH_KEY("ffn_act"))               cfg.ffn_act               = u;
            else if (!override_cfg && MATCH_KEY("mtp_tie_head"))          cfg.mtp_tie_head          = u;
            else if (!override_cfg && MATCH_KEY("patch_local_rec"))       cfg.patch_local_rec       = u;
            else if (!override_cfg && MATCH_KEY("curv_moe_experts")) {
                has_curv_moe_experts_kv = true;
                cfg.curv_moe_experts = u;
            }
            else if (!override_cfg && MATCH_KEY("curv_moe_topk"))         cfg.curv_moe_topk         = u;
            else if (!override_cfg && MATCH_KEY("curv_moe_euclid"))       cfg.curv_moe_euclid       = u;
            else if (MATCH_KEY("curv_router")) {
                has_curv_router_kv = true;
                if (!override_cfg) cfg.curv_router = u;
            }
                else if (!override_cfg && MATCH_KEY("curv_delta_res"))        cfg.curv_delta_res        = u;
                else if (!override_cfg && MATCH_KEY("loop_exp_inject"))       cfg.loop_exp_inject       = u;
                else if (!override_cfg && MATCH_KEY("share_every2"))          cfg.share_every2          = u;
                else if (!override_cfg && MATCH_KEY("lm_rank"))               cfg.lm_rank               = u;
                else if (!override_cfg && MATCH_KEY("loop_attn_res"))         cfg.loop_attn_res         = u;
                else if (!override_cfg && MATCH_KEY("emb_unit_norm"))         cfg.emb_unit_norm         = u;
                else if (!override_cfg && MATCH_KEY("radial_tower"))          { cfg.radial_tower          = u; has_radial_tower_kv = true; }
                else if (!override_cfg && MATCH_KEY("radial_tower_levels"))   cfg.radial_tower_levels   = u;
                else if (!override_cfg && MATCH_KEY("bigram_emb"))            cfg.bigram_emb            = u;
                else if (!override_cfg && MATCH_KEY("ngram_buckets"))         { cfg.ngram_buckets         = u; has_ngram_buckets = true; }
                else if (!override_cfg && MATCH_KEY("attn_diff"))             cfg.attn_diff             = u;
                else if (!override_cfg && MATCH_KEY("patch_causal_ent"))      cfg.patch_causal_ent      = u;
                else if (!override_cfg && MATCH_KEY("patch_max_len"))         cfg.patch_max_len         = u;
                else if (!override_cfg && MATCH_KEY("patch_min_len"))         cfg.patch_min_len         = u;
                else if (!override_cfg && MATCH_KEY("patch_utf8_align"))      cfg.patch_utf8_align      = u;
                else if (!override_cfg && MATCH_KEY("patch_attn_pool"))       cfg.patch_attn_pool       = u;
                else if (!override_cfg && MATCH_KEY("mtp_seq"))               cfg.mtp_seq               = u;
                else if (!override_cfg && MATCH_KEY("mobius_proj")) cfg.mobius_proj    = u;
                else if (!override_cfg && MATCH_KEY("einstein_readout")) cfg.einstein_readout = u;
                else if (MATCH_KEY("lorentz_readout")) {
                    has_lorentz_readout_kv = true;
                    if (!override_cfg) cfg.lorentz_readout = u;
                }
                else if (!override_cfg && MATCH_KEY("euclidparam_embed"))   { cfg.euclidparam_embed   = u; has_euclidparam_embed_kv = true; }
                else if (!override_cfg && MATCH_KEY("euclidparam_readout")) { cfg.euclidparam_readout = u; has_euclidparam_readout_kv = true; }
                else if (!override_cfg && MATCH_KEY("product_head_split")) cfg.product_head_split = u;
                else if (!override_cfg && MATCH_KEY("riem_embed_adam")) cfg.riem_embed_adam = u;
                else if (MATCH_KEY("shell_topk"))            cfg.shell_topk            = u;
                else if (MATCH_KEY("attn_kv_groups"))        cfg.attn_kv_groups        = u;
                else if (MATCH_KEY("ternary_proj"))          cfg.ternary_proj          = u;
                else if (MATCH_KEY("mup_base_width"))        cfg.mup_base_width        = u;
                else if (MATCH_KEY("patch_bigram_ent"))      cfg.patch_bigram_ent      = u;
                else if (MATCH_KEY("patch_ent_learn_bias"))  cfg.patch_ent_learn_bias  = u;
                else if (MATCH_KEY("patch_halo"))            cfg.patch_halo            = u;
                else if (MATCH_KEY("delta_decoupled_gates")) cfg.delta_decoupled_gates = u;
                else if (MATCH_KEY("delta_decay_write_scale")) cfg.delta_decay_write_scale = u;
                else if (MATCH_KEY("attn_mix_gate"))         cfg.attn_mix_gate         = u;
                else if (MATCH_KEY("attn_hyp_evict"))        cfg.attn_hyp_evict        = u;
                else if (!override_cfg && MATCH_KEY("loxorel")) cfg.loxorel            = u;
                else if (!override_cfg && MATCH_KEY("huginn")) cfg.huginn = u;
                else if (!override_cfg && MATCH_KEY("huginn_pre_max")) cfg.huginn_pre_max = u;
                else if (!override_cfg && MATCH_KEY("huginn_bptt")) cfg.huginn_bptt = u;
                else if (!override_cfg && MATCH_KEY("huginn_bridge")) cfg.huginn_bridge = u;
                else if (!override_cfg && MATCH_KEY("llb")) cfg.llb = u;
                else if (!override_cfg && MATCH_KEY("layer_transport")) cfg.layer_transport = u;
                else if (!override_cfg && MATCH_KEY("shell_schedule_warmup")) cfg.shell_schedule_warmup = u;
                else if (MATCH_KEY("nest_transition")) {
                    has_nest_transition_kv = true;
                    if (!override_cfg) cfg.nest_transition = u;
                }
                else if (!override_cfg && MATCH_KEY("ball_infonce_stride")) cfg.ball_infonce_stride = u;
            else if (!override_cfg && MATCH_KEY("delta_mem"))      cfg.delta_mem      = u;
            else if (!override_cfg && MATCH_KEY("delta_rank"))     cfg.delta_rank     = u;
                else if (!override_cfg && MATCH_KEY("attn_window"))    cfg.attn_window    = u;
                else if (MATCH_KEY("ball_hops")) {
                    has_ball_hops_kv = true;
                    if (!override_cfg) cfg.ball_hops = u;
                }
                else if (!override_cfg && MATCH_KEY("ball_hop_window")) cfg.ball_hop_window = u;
                else if (!override_cfg && MATCH_KEY("attn_agg"))       cfg.attn_agg       = u;
                else if (!override_cfg && MATCH_KEY("mla_rank"))       cfg.mla_rank       = u;
                else if (!override_cfg && MATCH_KEY("mla_rope_dim"))   cfg.mla_rope_dim   = u;
                else if (MATCH_KEY("ssm_mask")) {
                    has_ssm_mask_kv = true;
                    if (!override_cfg) cfg.ssm_mask = u;
                }
                else if (!override_cfg && MATCH_KEY("opt_type"))       cfg.opt_type       = u;
                else if (!override_cfg && MATCH_KEY("ns_steps"))       cfg.ns_steps       = u;
                else if (!override_cfg && MATCH_KEY("lr_schedule"))        cfg.lr_schedule        = u;
                else if (!override_cfg && MATCH_KEY("rope_yarn_orig_ctx")) cfg.rope_yarn_orig_ctx = u;
                else if (!override_cfg && MATCH_KEY("doc_reset_byte"))     cfg.doc_reset_byte     = u;
            }
        } else if (vtype == WUBU_KV_F32 && vlen == 4u) {
            float f = 0.0f;
            memcpy(&f, vptr, 4u);
            if (!override_cfg) {
                if      (MATCH_KEY("loop_alpha"))        cfg.loop_alpha        = f;
                else if (MATCH_KEY("contrastive_gamma")) cfg.contrastive_gamma = f;
                else if (MATCH_KEY("lambda_conf"))       cfg.lambda_conf       = f;
                else if (MATCH_KEY("tangent_beta"))      cfg.tangent_beta      = f;
                else if (MATCH_KEY("c_min_base"))        cfg.c_min_base        = f;
                else if (MATCH_KEY("curv_init_frac"))    cfg.curv_init_frac    = f;
                else if (MATCH_KEY("c_min_ratio"))       cfg.c_min_ratio       = f;
                else if (MATCH_KEY("shell_scale")) {
                    has_shell_scale_kv = true;
                    cfg.shell_scale = f;
                }
                else if (MATCH_KEY("shell_spread_lambda")) { has_shell_spread_kv = true; cfg.shell_spread_lambda = f; }
                else if (MATCH_KEY("entail_cone_weight")) cfg.entail_cone_weight = f;
                else if (MATCH_KEY("entail_cone_aperture")) cfg.entail_cone_aperture = f;
                else if (MATCH_KEY("entail_cone_grad_cap")) cfg.entail_cone_grad_cap = f;
                else if (MATCH_KEY("shell_schedule_decay")) cfg.shell_schedule_decay = f;
                else if (MATCH_KEY("tangent_flow_gain")) cfg.tangent_flow_gain = f;
            else if (MATCH_KEY("mtp_weight"))           cfg.mtp_weight           = f;
            else if (MATCH_KEY("patch_entropy_thresh")) cfg.patch_entropy_thresh = f;
            else if (MATCH_KEY("patch_ctx_scale"))      cfg.patch_ctx_scale      = f;
            else if (MATCH_KEY("delta_beta_init"))      cfg.delta_beta_init      = f;
            else if (MATCH_KEY("logit_softcap"))         cfg.logit_softcap         = f;
            else if (MATCH_KEY("rope_yarn_scale"))       cfg.rope_yarn_scale       = f;
            else if (MATCH_KEY("delta_state_clip"))      cfg.delta_state_clip      = f;
            else if (MATCH_KEY("delta_slow_decay"))      cfg.delta_slow_decay      = f;
            else if (MATCH_KEY("delta_slow_mix"))        cfg.delta_slow_mix        = f;
            else if (MATCH_KEY("delta_surprise_gate"))   cfg.delta_surprise_gate   = f;
            else if (!override_cfg && MATCH_KEY("lorentz_curv"))     cfg.lorentz_curv     = f;
            else if (!override_cfg && MATCH_KEY("lorentz_mix_init")) cfg.lorentz_mix_init = f;
            else if (!override_cfg && MATCH_KEY("euclidparam_radius")) cfg.euclidparam_radius = f;
            else if (!override_cfg && MATCH_KEY("product_euc_curv")) cfg.product_euc_curv = f;
            else if (MATCH_KEY("attn_score_softcap"))    cfg.attn_score_softcap    = f;
            else if (MATCH_KEY("loop_curv_exp"))         cfg.loop_curv_exp         = f;
            else if (MATCH_KEY("conf_readout_exp"))      cfg.conf_readout_exp      = f;
            else if (MATCH_KEY("gyro_norm_clip"))        cfg.gyro_norm_clip        = f;
            else if (MATCH_KEY("loop_early_eps"))        cfg.loop_early_eps        = f;
            else if (MATCH_KEY("loop_emb_inject"))       cfg.loop_emb_inject       = f;
            else if (MATCH_KEY("patch_ent_ema"))         cfg.patch_ent_ema         = f;
            else if (MATCH_KEY("patch_ws_bias"))         cfg.patch_ws_bias         = f;
            else if (MATCH_KEY("mtp_depth_decay"))       cfg.mtp_depth_decay       = f;
                else if (MATCH_KEY("patch_ent_quantile"))    cfg.patch_ent_quantile    = f;
                else if (MATCH_KEY("patch_len_reg"))         cfg.patch_len_reg         = f;
                else if (MATCH_KEY("delta_integral_mix"))    cfg.delta_integral_mix    = f;
                else if (MATCH_KEY("attn_c_init"))       cfg.attn_c_init       = f;
                else if (MATCH_KEY("attn_c_min"))        cfg.attn_c_min        = f;
                else if (MATCH_KEY("attn_c_max"))        cfg.attn_c_max        = f;
                else if (MATCH_KEY("attn_temp"))         cfg.attn_temp         = f;
                else if (MATCH_KEY("attn_tangent_beta")) cfg.attn_tangent_beta = f;
                else if (MATCH_KEY("attn_nest_decay"))   cfg.attn_nest_decay   = f;
                else if (MATCH_KEY("ball_hop_tau"))       cfg.ball_hop_tau      = f;
                else if (MATCH_KEY("ball_hop_geo"))       cfg.ball_hop_geo      = f;
                else if (MATCH_KEY("z_loss"))            cfg.z_loss            = f;
                else if (MATCH_KEY("loxorel_eps"))       cfg.loxorel_eps       = f;
                else if (MATCH_KEY("loxorel_gamma"))     cfg.loxorel_gamma     = f;
                else if (MATCH_KEY("loxorel_eta"))       cfg.loxorel_eta       = f;
                else if (MATCH_KEY("loxorel_omega"))     cfg.loxorel_omega     = f;
                else if (MATCH_KEY("loxorel_beta"))      cfg.loxorel_beta      = f;
                else if (MATCH_KEY("llb_dt"))            cfg.llb_dt            = f;
                else if (MATCH_KEY("llb_omega"))         cfg.llb_omega         = f;
                else if (MATCH_KEY("llb_vtilde_max"))    cfg.llb_vtilde_max    = f;
                else if (MATCH_KEY("llb_gamma_h"))       cfg.llb_gamma_h       = f;
                else if (MATCH_KEY("llb_lambda_anc"))    cfg.llb_lambda_anc    = f;
                else if (MATCH_KEY("llb_lambda_par"))    cfg.llb_lambda_par    = f;
                else if (MATCH_KEY("llb_m_e2_raw"))      cfg.llb_m_e2_raw      = f;
                else if (MATCH_KEY("llb_e_cap"))         cfg.llb_e_cap         = f;
                else if (MATCH_KEY("llb_q_max"))         cfg.llb_q_max         = f;
                else if (MATCH_KEY("llb_stem_r0"))       cfg.llb_stem_r0       = f;
                else if (MATCH_KEY("geodesic_curv"))     cfg.geodesic_curv     = f;
                else if (MATCH_KEY("geodesic_tau_init")) cfg.geodesic_tau_init = f;
                else if (MATCH_KEY("geodesic_tau_min"))  cfg.geodesic_tau_min  = f;
                else if (MATCH_KEY("geodesic_tau_max"))  cfg.geodesic_tau_max  = f;
                else if (MATCH_KEY("geodesic_max_dist2")) cfg.geodesic_max_dist2 = f;
                else if (!override_cfg && MATCH_KEY("ball_infonce_weight")) cfg.ball_infonce_weight = f;
                else if (!override_cfg && MATCH_KEY("ball_infonce_temp")) cfg.ball_infonce_temp = f;
                else if (MATCH_KEY("ball_flow_weight"))  cfg.ball_flow_weight  = f;
                else if (MATCH_KEY("ball_flow_noise"))   cfg.ball_flow_noise   = f;
                else if (MATCH_KEY("ball_vae_weight"))   cfg.ball_vae_weight   = f;
                else if (MATCH_KEY("ball_vae_sigma"))    cfg.ball_vae_sigma    = f;
                else if (MATCH_KEY("huginn_gamma_m"))    cfg.huginn_gamma_m    = f;
                else if (MATCH_KEY("huginn_gamma_a"))    cfg.huginn_gamma_a    = f;
                else if (MATCH_KEY("huginn_lambda_anc")) cfg.huginn_lambda_anc = f;
                else if (MATCH_KEY("huginn_bridge_angle")) cfg.huginn_bridge_angle = f;
                else if (MATCH_KEY("muon_lr"))           cfg.muon_lr           = f;
                else if (MATCH_KEY("muon_beta"))         cfg.muon_beta         = f;
                else if (MATCH_KEY("muon_curv"))         cfg.muon_curv         = f;
                else if (MATCH_KEY("ns_a"))              cfg.ns_a              = f;
                else if (MATCH_KEY("ns_b"))              cfg.ns_b              = f;
                else if (MATCH_KEY("ns_c"))              cfg.ns_c              = f;
                else if (MATCH_KEY("warmup_frac"))       cfg.warmup_frac       = f;
                else if (MATCH_KEY("decay_frac"))        cfg.decay_frac        = f;
                else if (MATCH_KEY("min_lr_ratio"))      cfg.min_lr_ratio      = f;
                else if (MATCH_KEY("rope_base"))         cfg.rope_base         = f;
                else if (MATCH_KEY("ctx_scale"))         cfg.ctx_scale         = f;
                else if (MATCH_KEY("curv_moe_temp"))      cfg.curv_moe_temp      = f;
                else if (MATCH_KEY("curv_moe_balance"))   cfg.curv_moe_balance   = f;
                else if (MATCH_KEY("curv_moe_curv_init")) cfg.curv_moe_curv_init = f;
                else if (MATCH_KEY("curv_moe_bias_rate")) cfg.curv_moe_bias_rate = f;
                else if (!override_cfg && MATCH_KEY("curv_router_bal"))       cfg.curv_router_bal       = f;
                else if (!override_cfg && MATCH_KEY("curv_router_curv_max"))  cfg.curv_router_curv_max  = f;
                else if (!override_cfg && MATCH_KEY("curv_router_curv_lo"))   cfg.curv_router_curv_lo   = f;
                else if (!override_cfg && MATCH_KEY("curv_router_curv_init")) cfg.curv_router_curv_init = f;
            }
        }
        #undef MATCH_KEY
    }

    if (has_file_bytes && stored_file_bytes != (uint64_t)file_len) {
        fprintf(stderr, "[wubu_load] %s: warning: file_size_bytes=%llu differs from actual=%zu (re-signed tensor edit?)\n",
                path_label, (unsigned long long)stored_file_bytes, file_len);
    }

    if (has_decl_mask && (seen_core_mask & decl_core_mask) != decl_core_mask) {
        return -5;
    }

    /* All-designs migration may turn on transforms that predate the saved
     * metadata; proceed with a visible warning instead of refusing the load. */
    if (override_cfg) {
        if (override_cfg->hyp_rmsnorm != 0u && !has_hyp_rmsnorm_kv)
            fprintf(stderr, "[wubu_load] %s: warning: enabling hyp_rmsnorm on checkpoint without that metadata\n", path_label);
        if (override_cfg->hyp_rope != 0u && !has_hyp_rope_kv)
            fprintf(stderr, "[wubu_load] %s: warning: enabling hyp_rope on checkpoint without that metadata\n", path_label);
        if (override_cfg->nested_balls > 1u && !has_nested_balls_kv)
            fprintf(stderr, "[wubu_load] %s: warning: enabling nested_balls=%u on checkpoint without that metadata\n",
                    path_label, override_cfg->nested_balls);
    }
    (void)stored_hyp_rmsnorm;
    (void)stored_hyp_rope;
    (void)stored_nested_balls;

    const bool re_signed_tensor_edit = has_file_bytes && stored_file_bytes != (uint64_t)file_len;
    if (re_signed_tensor_edit) {
        has_tensor_descs = false;
        has_tensor_desc_count = false;
        has_f32_quantization = false;
    }

    if (has_tensor_descs || has_tensor_desc_count || has_f32_quantization) {
        if (!has_tensor_descs || !has_tensor_desc_count || !has_f32_quantization ||
            !stored_tensor_descs || stored_tensor_desc_count != hdr.n_tensors ||
            stored_tensor_desc_bytes != stored_tensor_desc_count * (uint32_t)sizeof(WuBuTensorDescriptor)) {
            return -4;
        }
        if (wubu_crc32c(stored_tensor_descs, stored_tensor_desc_bytes) != stored_tensor_desc_crc) {
            if (override_cfg == NULL) return -2;
            fprintf(stderr, "[wubu_load] %s: warning: tensor descriptor crc32c mismatch on warm-start load\n",
                    path_label);
        }
    }

    if (!override_cfg) {
        if (!has_nested_balls_kv) cfg.nested_balls = 1u;
        if (!has_shell_scale_kv) {
            /* Pre-shell-ladder checkpoints have none of the shell KVs; reset the
             * all-on preset defaults so the legacy config fingerprints still
             * reproduce the stored hash. */
            cfg.shell_scale = 1.0f;
            cfg.shell_spread_lambda = 0.0f;
            cfg.shell_schedule_warmup = 0u;
            cfg.shell_schedule_decay = 0.0f;
        }
        /* Pre-EuclidParam checkpoints lack these KVs: keep their original
         * (unmapped) semantics instead of silently enabling the map for old
         * checkpoints.  New saves always write both keys. */
        if (!has_euclidparam_embed_kv) cfg.euclidparam_embed = 0u;
        if (!has_euclidparam_readout_kv) cfg.euclidparam_readout = 0u;
        /* Pre-radial checkpoints lack the radial_tower KV: keep them with the
         * feature off so their function is unchanged instead of enabling a
         * randomly initialized radial projection.  New saves always write it. */
        if (!has_radial_tower_kv) cfg.radial_tower = WUBU_RADIAL_TOWER_OFF;
        if (!has_ball_hops_kv) {
            cfg.ball_hops = 0u;
            cfg.ball_hop_window = 0u;
            cfg.ball_hop_tau = 0.0f;
            cfg.ball_hop_geo = 0.0f;
        }
        if (!has_geodesic_decode_kv || !has_ssm_mask_kv ||
            !has_curv_moe_experts_kv || !has_lorentz_readout_kv ||
            !has_nest_transition_kv || !has_curv_router_kv) {
            bool has_geo_tau = false;
            bool has_lm_head = false;
            bool has_ssm = false;
            bool has_moe = false;
            bool has_lorentz = false;
            bool has_nest_rot = false;
            bool has_curv_router = false;
            bool has_nested = false;
            if (wubu_checkpoint_scan_tensors(payload, payload_len, pos, hdr.n_tensors,
                                             &has_geo_tau, &has_lm_head,
                                             &has_ssm, &has_moe, &has_lorentz,
                                             &has_nest_rot, &has_curv_router,
                                             &has_nested)) {
                if (!has_geodesic_decode_kv) {
                    if (has_geo_tau && !has_lm_head) cfg.geodesic_decode = 1u;
                    else if (has_lm_head && !has_geo_tau) cfg.geodesic_decode = 0u;
                }
                if (!has_ssm_mask_kv && !has_ssm) cfg.ssm_mask = 0u;
                if (!has_curv_moe_experts_kv && !has_moe) {
                    cfg.curv_moe_experts = 0u;
                    cfg.curv_moe_topk = 0u;
                }
                if (!has_lorentz_readout_kv && !has_lorentz) cfg.lorentz_readout = 0u;
                if (!has_nest_rot) cfg.nest_transition = 0u;
                if (!has_curv_router) cfg.curv_router = 0u;
                if (has_nested_balls_kv && !has_nested) legacy_nested_missing = true;
            }
        }
    }

    if (has_cfg_hash) {
        uint64_t actual_hash = wubu_config_fingerprint(&cfg);
        if (actual_hash != stored_cfg_hash) {
            uint64_t legacy_hash  = wubu_config_fingerprint_legacy(&cfg);
            uint64_t pre_hops_hash = wubu_config_fingerprint_pre_hops(&cfg);
            uint64_t pre_mla_hash = wubu_config_fingerprint_pre_mla(&cfg);
            uint64_t pre_ssm_hash = wubu_config_fingerprint_pre_ssm(&cfg);
            uint64_t pre_ball_hash = wubu_config_fingerprint_pre_ball_hops(&cfg);
            uint64_t pre_aux_hash = wubu_config_fingerprint_pre_aux(&cfg);
            if (legacy_hash == stored_cfg_hash) {
                /* Checkpoint predates the mtp_tie_head/mtp_seq/ngram_buckets fields
                 * joining the fingerprint. Accept it and keep the old tensor layout. */
                if (!override_cfg && !has_ngram_buckets) cfg.ngram_buckets = 0u;
            } else if (pre_ball_hash == stored_cfg_hash) {
                /* Checkpoint predates the ball-hop fields joining the fingerprint. */
            } else if (pre_aux_hash == stored_cfg_hash) {
                /* Checkpoint predates the auxiliary-loss blocks joining the fingerprint. */
            } else if (pre_ssm_hash == stored_cfg_hash && cfg.ssm_mask == 0u) {
                /* Checkpoint predates the hybrid Ball-SSM mask joining the fingerprint. */
            } else if (pre_mla_hash == stored_cfg_hash &&
                       cfg.mla_rank == 0u && cfg.mla_rope_dim == 0u) {
                /* Checkpoint predates MLA fields joining the fingerprint. */
            } else if (pre_hops_hash == stored_cfg_hash) {
                /* Checkpoint predates the multi-hop ball graph fields joining the fingerprint. */
            } else if (!has_shell_spread_kv && cfg.shell_spread_lambda != 0.0f) {
                WuBuConfig hist = cfg;
                hist.shell_spread_lambda = 0.0f;
                uint64_t h_cur = wubu_config_fingerprint(&hist);
                uint64_t h_leg = wubu_config_fingerprint_legacy(&hist);
                uint64_t h_hops = wubu_config_fingerprint_pre_hops(&hist);
                uint64_t h_ball = wubu_config_fingerprint_pre_ball_hops(&hist);
                uint64_t h_aux = wubu_config_fingerprint_pre_aux_losses(&hist);
                uint64_t h_ssm = wubu_config_fingerprint_pre_ssm(&hist);
                uint64_t h_mla = wubu_config_fingerprint_pre_mla(&hist);
                if (h_cur == stored_cfg_hash || h_leg == stored_cfg_hash ||
                    h_hops == stored_cfg_hash || h_ball == stored_cfg_hash ||
                    h_aux == stored_cfg_hash ||
                    (h_ssm == stored_cfg_hash && hist.ssm_mask == 0u) ||
                    (h_mla == stored_cfg_hash && hist.mla_rank == 0u && hist.mla_rope_dim == 0u)) {
                    /* Older checkpoints omitted shell_spread_lambda, whose
                     * historical default was 0. Keep the live all-on default. */
                } else if (!override_cfg) {
                    fprintf(stderr, "[wubu_load] %s: config fingerprint mismatch (stored=%016llx actual=%016llx)\n",
                            path_label,
                            (unsigned long long)stored_cfg_hash,
                            (unsigned long long)actual_hash);
                    return -6;
                }
            } else if (!override_cfg) {
                fprintf(stderr, "[wubu_load] %s: config fingerprint mismatch (stored=%016llx actual=%016llx)\n",
                        path_label, (unsigned long long)stored_cfg_hash, (unsigned long long)actual_hash);
                return -6;
            } else {
                fprintf(stderr, "[wubu_load] %s: warning: CLI override config hash %016llx differs from checkpoint %016llx\n",
                        path_label, (unsigned long long)actual_hash, (unsigned long long)stored_cfg_hash);
            }
        }
    }
    if (!override_cfg && legacy_nested_missing && cfg.nested_balls > 1u)
        cfg.nested_balls = 1u;

    if (!wubu_config_scalars_finite(&cfg)) return -2;
    if (wubu_init(m, &cfg, 1ULL) != 0) return -1;

    if (has_opt_state) {
        m->opt_m = (float *)calloc(m->n_params, sizeof(float));
        m->opt_v = (float *)calloc(m->n_params, sizeof(float));
        if (!m->opt_m || !m->opt_v) { wubu_free(m); return -1; }
    }
    if (has_muon_state) {
        m->opt_muon = (float *)calloc(m->n_params, sizeof(float));
        if (!m->opt_muon) { wubu_free(m); return -1; }
    }

    const size_t max_tensors = max_model_tensor_refs(&m->cfg) + 3u * 15u * (size_t)m->cfg.n_layers;
    WuBuTensorRef *refs = (WuBuTensorRef *)calloc(max_tensors, sizeof(WuBuTensorRef));
    if (!refs) { wubu_free(m); return -1; }
    size_t n_model_refs = collect_model_tensors(m, (has_opt_state != 0u) || (has_muon_state != 0u),
                                                refs, max_tensors);
    size_t n_weight_refs = 0u;
    for (size_t i = 0; i < n_model_refs; i++) {
        if (!refs[i].is_opt) n_weight_refs++;
    }

    size_t loaded_weights = 0u;
    size_t skipped_extra  = 0u;
    bool   alpha_c_loaded[WUBU_MODEL_MAX_LAYERS];
    memset(alpha_c_loaded, 0, sizeof(alpha_c_loaded));

    WuBuCheckpointSectionTable sects;
    memset(&sects, 0, sizeof(sects));
    if (has_section_table &&
        stored_section_table &&
        stored_section_table_bytes == (uint32_t)sizeof(sects)) {
        memcpy(&sects, stored_section_table, sizeof(sects));
        has_section_table = (sects.magic == WUBU_CKPT_SECTION_MAGIC &&
                             sects.n_sections == 2u &&
                             sects.sections[0].tag == WUBU_CKPT_SECTION_KV &&
                             sects.sections[1].tag == WUBU_CKPT_SECTION_TENSORS);
    } else {
        has_section_table = false;
    }

    if (has_crc32c && pos <= payload_len) {
        uint32_t actual_crc = wubu_crc32c(payload + pos, payload_len - pos);
        if (actual_crc != stored_crc32c) {
            if (override_cfg == NULL && (!has_file_bytes || stored_file_bytes == (uint64_t)file_len)) {
                free(refs); wubu_free(m); return -2;
            }
            fprintf(stderr, "[wubu_load] %s: warning: crc32c_tensors mismatch on re-signed/warm-start load\n", path_label);
        }
    }
    const size_t tensor_section_start = pos;
    const uint8_t *tensor_desc_bytes = has_tensor_descs ? stored_tensor_descs : NULL;
    for (uint32_t i = 0; i < hdr.n_tensors; i++) {
        const size_t tensor_record_off = pos - tensor_section_start;
        WuBuTensorDescriptor tensor_desc;
        memset(&tensor_desc, 0, sizeof(tensor_desc));
        if (tensor_desc_bytes) {
            memcpy(&tensor_desc,
                   tensor_desc_bytes + (size_t)i * sizeof(WuBuTensorDescriptor),
                   sizeof(tensor_desc));
        }
        if (tensor_desc_bytes &&
            (tensor_desc.byte_offset != (uint64_t)tensor_record_off ||
             tensor_desc.quantization != 0u)) {
            free(refs); wubu_free(m); return -2;
        }
        if (pos + 4u > payload_len) { free(refs); wubu_free(m); return -1; }
        uint32_t nlen = 0u;
        memcpy(&nlen, payload + pos, 4u); pos += 4u;
        if (pos + (size_t)nlen + 8u > payload_len) { free(refs); wubu_free(m); return -1; }
        const char *tname = (const char *)(payload + pos);
        pos += (size_t)nlen;
        uint64_t nel = 0ULL;
        memcpy(&nel, payload + pos, 8u); pos += 8u;
        size_t nbytes = (size_t)nel * sizeof(float);
        if (nel > (uint64_t)(payload_len - pos) / sizeof(float)) {
            free(refs); wubu_free(m); return -1;
        }
        if (tensor_desc_bytes &&
            tensor_desc.n_elems != nel) {
            free(refs); wubu_free(m); return -2;
        }
        if (tensor_desc_bytes &&
            wubu_crc32c(payload + pos, nbytes) != tensor_desc.crc32c) {
            if (override_cfg == NULL) {
                free(refs); wubu_free(m); return -2;
            }
            fprintf(stderr, "[wubu_load] %s: warning: per-tensor crc32c mismatch on re-signed/warm-start load\n",
                    path_label);
        }
        const float *tdata = (const float *)(payload + pos);
        pos += nbytes;

        bool matched = false;
        for (size_t r = 0; r < n_model_refs; r++) {
            if (strlen(refs[r].name) == (size_t)nlen &&
                memcmp(refs[r].name, tname, (size_t)nlen) == 0) {
                if (refs[r].n_elems == (size_t)nel) {
                    /* 64-byte-aligned AVX2/AVX-512F block copy (GAP-0875/GAP-0876). */
                    wubu_block_copy_aligned(refs[r].ptr, tdata, nbytes);
                    if (!refs[r].loaded && !refs[r].is_opt) loaded_weights++;
                    refs[r].loaded = true;
                    matched = true;
                    if (strstr(refs[r].name, ".c_raw") != NULL && strstr(refs[r].name, "attn") == NULL) {
                        const char *p = refs[r].name;
                        while (*p && (*p < '0' || *p > '9')) p++;
                        if (*p) {
                            uint32_t li = (uint32_t)atoi(p);
                            if (li < WUBU_MODEL_MAX_LAYERS) alpha_c_loaded[li] = true;
                        }
                    }
                    break;
                } else if (override_cfg != NULL && !refs[r].is_opt) {
                    size_t copy_n = (refs[r].n_elems < (size_t)nel) ? refs[r].n_elems : (size_t)nel;
                    memcpy(refs[r].ptr, tdata, copy_n * sizeof(float));
                    if (!refs[r].loaded) loaded_weights++;
                    refs[r].loaded = true;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) skipped_extra++;
    }
    if (pos != payload_len) {
        free(refs); wubu_free(m); return -2;
    }
    if (has_section_table) {
        const size_t table_val_off = (const uint8_t *)stored_section_table - payload;
        bool sect_ok = (table_val_off < tensor_section_start &&
                        sects.sections[0].byte_offset == 0u &&
                        sects.sections[0].byte_length == (uint64_t)table_val_off &&
                        sects.sections[1].byte_offset == (uint64_t)tensor_section_start &&
                        sects.sections[1].byte_length == (uint64_t)(payload_len - tensor_section_start) &&
                        wubu_crc32c(payload, table_val_off) == sects.sections[0].crc32c &&
                        wubu_crc32c(payload + tensor_section_start, payload_len - tensor_section_start) ==
                            sects.sections[1].crc32c);
        if (!sect_ok) {
            if (!re_signed_tensor_edit && override_cfg == NULL) {
                free(refs); wubu_free(m); return -2;
            }
            fprintf(stderr, "[wubu_load] %s: warning: section table CRC mismatch on re-signed/warm-start load\n",
                    path_label);
        }
    }
    if (!wubu_config_scalars_finite(&cfg) || !wubu_model_params_finite(m)) {
        free(refs); wubu_free(m); return -2;
    }

    if (n_stored_curvs > 0u) {
        uint32_t lim = (n_stored_curvs < m->cfg.n_layers) ? n_stored_curvs : m->cfg.n_layers;
        for (uint32_t l = 0; l < lim; l++) {
            if (!alpha_c_loaded[l] && isfinite(stored_curvs[l]) && stored_curvs[l] > 0.0f) {
                float *lp = m->params + m->off_layers + (size_t)l * m->layer_stride;
                lp[m->lo_alpha_c] = (float)alpha_from_curvature_layer(&m->cfg, (double)stored_curvs[l], l);
            }
        }
    }

    /* Pre-ball-flow checkpoints lack the flow_w/flow_b/flow_wt tensors and
     * pre-tangent-flow checkpoints lack the per-level L<n>.tangent_flow
     * blocks.  The all-designs model still allocates them.  wubu_init zeroes
     * the flow block and gives the tangent-flow MLP a zero output projection
     * (w2 = b2 = 0), so the freshly initialized map is the identity; an
     * all-zero block is that same canonical default.  Accept it instead of
     * flagging the blocks newly initialized, which would fail the strict
     * checkpoint gate and leave old checkpoints unloadable. */
    bool legacy_flow_defaulted = false;
    bool legacy_tf_defaulted = false;
    for (size_t r = 0; r < n_model_refs; r++) {
        if (refs[r].is_opt || refs[r].loaded) continue;
        bool is_flow = strcmp(refs[r].name, "flow_w") == 0 ||
                       strcmp(refs[r].name, "flow_b") == 0 ||
                       strcmp(refs[r].name, "flow_wt") == 0;
        const char *dot = strchr(refs[r].name, '.');
        bool is_tf = (refs[r].name[0] == 'L' && dot != NULL &&
                      strcmp(dot, ".tangent_flow") == 0);
        if (is_flow || is_tf) {
            memset(refs[r].ptr, 0, refs[r].n_elems * sizeof(float));
            refs[r].loaded = true;
            loaded_weights++;
            if (is_flow) legacy_flow_defaulted = true;
            else legacy_tf_defaulted = true;
        }
    }
    if (legacy_flow_defaulted) {
        fprintf(stderr, "[wubu_load] %s: legacy checkpoint lacks ball-flow tensors; zero-initialized them\n",
                path_label);
    }
    if (legacy_tf_defaulted) {
        fprintf(stderr, "[wubu_load] %s: legacy checkpoint lacks tangent-flow tensors; zero-initialized them\n",
                path_label);
    }

    {
        bool legacy_tf = false;
        for (size_t r = 0; r < n_model_refs; r++) {
            if (refs[r].is_opt || refs[r].loaded) continue;
            size_t nlen = strlen(refs[r].name);
            if (nlen > 13u && strcmp(refs[r].name + (nlen - 13u), ".tangent_flow") == 0) {
                refs[r].loaded = true;
                loaded_weights++;
                legacy_tf = true;
            }
        }
        if (legacy_tf) {
            fprintf(stderr, "[wubu_load] %s: legacy checkpoint lacks tangent-flow tensors; kept canonical initialization\n",
                    path_label);
        }
    }
    {
        bool legacy_radial = false;
        for (size_t r = 0; r < n_model_refs; r++) {
            if (refs[r].is_opt || refs[r].loaded) continue;
            if (strcmp(refs[r].name, "radial_proj") == 0 ||
                strcmp(refs[r].name, "radial_pos") == 0) {
                refs[r].loaded = true;
                loaded_weights++;
                legacy_radial = true;
            }
        }
        if (legacy_radial) {
            fprintf(stderr, "[wubu_load] %s: legacy checkpoint lacks radial-tower tensors; kept canonical initialization\n",
                    path_label);
        }
    }
    size_t newly_init = (n_weight_refs >= loaded_weights) ? (n_weight_refs - loaded_weights) : 0u;
    if (skipped_extra > 0u) {
        fprintf(stderr, "[wubu_load] %s: loaded %zu/%zu tensors, %zu newly initialized, %zu skipped\n",
               path_label, loaded_weights, n_weight_refs, newly_init, skipped_extra);
    } else {
        fprintf(stderr, "[wubu_load] %s: loaded %zu/%zu tensors, %zu newly initialized\n",
               path_label, loaded_weights, n_weight_refs, newly_init);
    }

    if (mp2s_blob_ptr && mp2s_blob_len > 0u) {
        if (wubu_model_mp2s_ensure(m) == 0 && m->mp2s_ctx &&
            wubu_mp2s_state_import((WuBuMp2sState *)m->mp2s_ctx, mp2s_blob_ptr, mp2s_blob_len) == 0) {
            fprintf(stderr, "[wubu_load] %s: restored MP-2S optimizer state\n", path_label);
        } else {
            fprintf(stderr, "[wubu_load] %s: MP-2S optimizer state could not be restored\n", path_label);
        }
    }

    free(refs);

    if (out_loaded) *out_loaded = loaded_weights;
    if (out_total)  *out_total  = n_weight_refs;

    m->step                = hdr.step;
    m->tokens_seen         = hdr.tokens_seen;
    m->best_val_bpc        = hdr.best_val_bpc;
    m->last_train_loss     = hdr.last_train_loss;
    m->sampler_rng         = stored_sampler_rng;
    m->schedule_steps_done = stored_sched_steps;
    m->saved_num_workers   = stored_num_workers;
    m->created_unix        = stored_created_unix;
    m->opt_cold_start      = (has_opt_state == 0u);
    m->shuffle_seed        = stored_shuffle_seed;
    m->data_fp             = stored_data_fp;
    m->hive_sync_rounds    = stored_hive_rounds;
    m->best_val_step       = stored_best_step;
    m->last_lr_max         = stored_last_lr;
    m->last_weight_decay   = stored_last_wd;
    m->last_grad_clip      = stored_last_gclip;
    memcpy(m->mother_seed_repo, stored_mseed_repo, sizeof(m->mother_seed_repo));
    memcpy(m->mother_seed_license, stored_mseed_license, sizeof(m->mother_seed_license));
    m->mother_seed_tensors_absorbed = stored_mseed_tensors;
    m->mother_seed_spectral_energy  = stored_mseed_energy;
    /* W2500-1759: verify optimizer tensor length & FNV-1a digests when present.
     * This runs for warm-start/migration loads too: a config override may
     * change the layout (resetting the optimizer when the element count
     * differs) but a right-sized optimizer with a stale digest must still fail
     * unless missing weight blocks were genuinely newly initialized.
     * Incompatible legacy-layout optimizer state is dropped to a cold optimizer
     * so weight evaluation/resume remains available without trusting mismatched
     * state. */
    const bool legacy_layout =
        legacy_flow_defaulted ||
        !has_geodesic_decode_kv || !has_ssm_mask_kv || !has_curv_moe_experts_kv ||
        !has_lorentz_readout_kv || !has_nest_transition_kv || !has_curv_router_kv;
    if (has_opt_state && has_opt_hashes && m->opt_m && m->opt_v) {
        if (stored_opt_nelems != (uint64_t)m->n_params) {
            fprintf(stderr, "[wubu_load] %s: optimizer element count %llu != model %zu; resetting optimizer state\n",
                    path_label, (unsigned long long)stored_opt_nelems, m->n_params);
            memset(m->opt_m, 0, m->n_params * sizeof(float));
            memset(m->opt_v, 0, m->n_params * sizeof(float));
            m->opt_cold_start = true;
        } else {
            uint64_t cur_m = fnv1a_update(14695981039346656037ULL, m->opt_m, m->n_params * sizeof(float));
            uint64_t cur_v = fnv1a_update(14695981039346656037ULL, m->opt_v, m->n_params * sizeof(float));
            if (cur_m != stored_opt_m_fnv || cur_v != stored_opt_v_fnv) {
                if (newly_init == 0u && !legacy_layout) { wubu_free(m); return -2; }
                if (legacy_layout) {
                    fprintf(stderr, "[wubu_load] %s: warning: legacy layout optimizer state incompatible; resetting optimizer state\n",
                            path_label);
                    memset(m->opt_m, 0, m->n_params * sizeof(float));
                    memset(m->opt_v, 0, m->n_params * sizeof(float));
                    m->opt_cold_start = true;
                } else {
                    fprintf(stderr, "[wubu_load] %s: warning: optimizer digest differs after warm-start "
                            "(%zu newly initialized tensor block%s); keeping loaded moments\n",
                            path_label, newly_init, newly_init == 1u ? "" : "s");
                }
            }
        }
    }
    return 0;
}

/* Streaming mmap load path: parses per-tensor descriptor offsets + CRC-verified
 * section table straight out of the mapped buffer and copies matched tensors
 * with 64-byte-aligned AVX2/AVX-512F blocks (runtime ISA dispatch + scalar
 * oracle fallback, GAP-0875/GAP-0876). */
static int wubu_load_impl(WuBuModel *m, const char *path,
                          const WuBuConfig *override_cfg,
                          size_t *out_loaded, size_t *out_total)
{
    if (!m || !path) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long fsz = ftell(fp);
    if (fsz < (long)sizeof(WuBuSelfDescHeader) || (uint64_t)fsz > WUBU_CKPT_MAX_BYTES) {
        fprintf(stderr, "[wubu_load] %s: invalid file size %ld (cap %llu)\n",
                path, fsz, (unsigned long long)WUBU_CKPT_MAX_BYTES);
        fclose(fp);
        return -1;
    }
    rewind(fp);

    uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
    if (!buf) { fclose(fp); return -1; }
    if (fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) {
        free(buf);
        fclose(fp);
        return -1;
    }
    fclose(fp);

    int rc = wubu_load_from_buffer(m, path, buf, (size_t)fsz, override_cfg, out_loaded, out_total);
    free(buf);
    return rc;
}

/* Zero-copy mmap load: per-tensor offsets resolve directly into the mapped
 * region, then 64-byte-aligned AVX2/AVX-512F block copies populate model
 * buffers with full CRC32C section verification. */
int wubu_load_mmap(WuBuModel *m, const char *path)
{
    if (!m || !path) return -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(WuBuSelfDescHeader) || (uint64_t)st.st_size > WUBU_CKPT_MAX_BYTES) {
        close(fd);
        return -1;
    }
    size_t fsz = (size_t)st.st_size;
    void *mapped = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return -1;

    int rc = wubu_load_from_buffer(m, path, (const uint8_t *)mapped, fsz, NULL, NULL, NULL);
    munmap(mapped, fsz);
    if (rc == 0 && (!wubu_model_params_finite(m) || !isfinite(m->best_val_bpc))) {
        wubu_free(m);
        return -2;
    }
    return rc;
}

static void dual_slot_paths(const char *base_path, char *slot_a, size_t cap_a, char *slot_b, size_t cap_b)
{
    size_t len = strlen(base_path);
    const char *ext = (len >= 5u && strcmp(base_path + len - 5u, ".wubu") == 0) ? (base_path + len - 5u) : (base_path + len);
    size_t stem_len = (size_t)(ext - base_path);
    snprintf(slot_a, cap_a, "%.*s.a.wubu", (int)stem_len, base_path);
    snprintf(slot_b, cap_b, "%.*s.b.wubu", (int)stem_len, base_path);
}

static int probe_slot_step(const char *path, uint64_t *out_step)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long fsz = ftell(fp);
    if (fsz < (long)sizeof(WuBuSelfDescHeader)) { fclose(fp); return -1; }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
    if (!buf) { fclose(fp); return -1; }
    if (fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) { free(buf); fclose(fp); return -1; }
    fclose(fp);
    WuBuSelfDescHeader hdr;
    memcpy(&hdr, buf, sizeof(hdr));
    if (memcmp(hdr.magic, WUBU_MAGIC, 8) != 0 || hdr.n_tensors == 0u) { free(buf); return -1; }
    WuBuSelfDescHeader hz = hdr;
    hz.fnv1a_checksum = 0ULL;
    uint64_t h = fnv1a_update(14695981039346656037ULL, &hz, sizeof(hz));
    h = fnv1a_update(h, buf + sizeof(hdr), (size_t)fsz - sizeof(hdr));
    free(buf);
    if (h != hdr.fnv1a_checksum) return -2;
    if (out_step) *out_step = hdr.step;
    return 0;
}

int wubu_save_dual_slot(const WuBuModel *m, const char *base_path, bool include_opt_state)
{
    if (!m || !base_path) return -1;
    char slot_a[512], slot_b[512];
    dual_slot_paths(base_path, slot_a, sizeof(slot_a), slot_b, sizeof(slot_b));
    uint64_t step_a = 0ULL, step_b = 0ULL;
    bool ok_a = (probe_slot_step(slot_a, &step_a) == 0);
    bool ok_b = (probe_slot_step(slot_b, &step_b) == 0);
    const char *target = (!ok_a || (ok_b && step_a <= step_b)) ? slot_a : slot_b;
    return wubu_save(m, target, include_opt_state);
}

int wubu_load_dual_slot(WuBuModel *m, const char *base_path)
{
    if (!m || !base_path) return -1;
    char slot_a[512], slot_b[512];
    dual_slot_paths(base_path, slot_a, sizeof(slot_a), slot_b, sizeof(slot_b));
    uint64_t step_a = 0ULL, step_b = 0ULL;
    bool ok_a = (probe_slot_step(slot_a, &step_a) == 0);
    bool ok_b = (probe_slot_step(slot_b, &step_b) == 0);
    if (ok_a && ok_b) {
        const char *first  = (step_a >= step_b) ? slot_a : slot_b;
        const char *second = (step_a >= step_b) ? slot_b : slot_a;
        if (wubu_load(m, first) == 0) return 0;
        return wubu_load(m, second);
    }
    if (ok_a) return wubu_load(m, slot_a);
    if (ok_b) return wubu_load(m, slot_b);
    return wubu_load(m, base_path);
}

/* CRC-verified checkpoint load: per-tensor mmap offsets, quantization
 * descriptors, AVX2/AVX-512F 64-byte-aligned block copies, scalar oracle. */
int wubu_load(WuBuModel *m, const char *path)
{
    return wubu_load_impl(m, path, NULL, NULL, NULL);
}

int wubu_load_warm(WuBuModel *m, const char *path,
                   const WuBuConfig *override_cfg,
                   size_t *out_loaded, size_t *out_total)
{
    return wubu_load_impl(m, path, override_cfg, out_loaded, out_total);
}

/* Warm-start with config override: aligned AVX2/AVX-512F block copies plus
 * per-tensor mmap offsets and CRC-verified section table (GAP-0875/0876). */
int wubu_load_with_config(WuBuModel *m, const char *path, const WuBuConfig *cfg_override)
{
    if (cfg_override && !wubu_config_scalars_finite(cfg_override)) return -2;
    if (cfg_override && !isfinite(cfg_override->c_min_base)) return -2;
    return wubu_load_impl(m, path, cfg_override, NULL, NULL);
}

bool wubu_config_enable_all_designs(WuBuConfig *cfg)
{
    if (!cfg) return false;
    const WuBuConfig def = wubu_preset(WUBU_SCALE_BASE);
    bool changed = false;
#define ENABLE_FIELD(f, v) do { if (cfg->f != (v)) { cfg->f = (v); changed = true; } } while (0)
    ENABLE_FIELD(product_head_split, def.product_head_split ? def.product_head_split : 1u);
    ENABLE_FIELD(riem_embed_adam,    def.riem_embed_adam    ? def.riem_embed_adam    : 1u);
    ENABLE_FIELD(geodesic_decode,    def.geodesic_decode    ? def.geodesic_decode    : 1u);
    ENABLE_FIELD(hyp_rmsnorm,        def.hyp_rmsnorm        ? def.hyp_rmsnorm        : 1u);
    ENABLE_FIELD(hyp_rope,           def.hyp_rope           ? def.hyp_rope           : 1u);
    ENABLE_FIELD(layer_transport,    def.layer_transport    ? def.layer_transport    : 1u);
    ENABLE_FIELD(curv_router,        def.curv_router        ? def.curv_router        : 2u);
    ENABLE_FIELD(curv_moe_experts,   def.curv_moe_experts   ? def.curv_moe_experts   : 2u);
    ENABLE_FIELD(curv_moe_topk,      def.curv_moe_topk      ? def.curv_moe_topk      : 1u);
    ENABLE_FIELD(curv_moe_euclid,    def.curv_moe_euclid);
    ENABLE_FIELD(shell_scale,        def.shell_scale);
    ENABLE_FIELD(lorentz_readout,    def.lorentz_readout    ? def.lorentz_readout    : 1u);
    ENABLE_FIELD(nested_balls,       def.nested_balls       ? def.nested_balls       : 2u);
    ENABLE_FIELD(ball_infonce_weight, def.ball_infonce_weight > 0.0f
                                      ? def.ball_infonce_weight : 0.05f);
    ENABLE_FIELD(ball_infonce_temp,   def.ball_infonce_temp > 0.0f
                                      ? def.ball_infonce_temp : 0.2f);
    ENABLE_FIELD(ball_infonce_stride, def.ball_infonce_stride
                                      ? def.ball_infonce_stride : 8u);
    ENABLE_FIELD(ssm_mask,           def.ssm_mask           ? def.ssm_mask           : 0xFFFFFFFFu);
    ENABLE_FIELD(llb,                def.llb                ? def.llb                : 1u);
    ENABLE_FIELD(shell_router,       def.shell_router       ? def.shell_router       : 1u);
    ENABLE_FIELD(mobius_proj,        def.mobius_proj        ? def.mobius_proj        : 1u);
    ENABLE_FIELD(einstein_readout,   def.einstein_readout   ? def.einstein_readout   : 1u);
    ENABLE_FIELD(mp2s,               def.mp2s               ? def.mp2s               : 1u);
    ENABLE_FIELD(loxorel,            def.loxorel            ? def.loxorel            : 1u);
    const uint32_t huginn_on = (cfg->n_layers >= 3u) ? (def.huginn ? def.huginn : 1u) : 0u;
    ENABLE_FIELD(huginn,             huginn_on);
    ENABLE_FIELD(nest_transition,    def.nest_transition    ? def.nest_transition    : 1u);
    /* Later all-on designs that the first migration list missed: a resumed
     * checkpoint saved with them off (or predating them) kept them off. */
    if (cfg->ball_hops == 0u) {
        ENABLE_FIELD(ball_hops,       def.ball_hops ? def.ball_hops : 2u);
        ENABLE_FIELD(ball_hop_window, def.ball_hop_window ? def.ball_hop_window : 1u);
        ENABLE_FIELD(ball_hop_tau,    def.ball_hop_tau > 0.0f ? def.ball_hop_tau : 0.5f);
        ENABLE_FIELD(ball_hop_geo,    def.ball_hop_geo);
    }
    if (!(cfg->entail_cone_weight > 0.0f)) {
        ENABLE_FIELD(entail_cone_weight, def.entail_cone_weight > 0.0f
                                         ? def.entail_cone_weight : 0.05f);
        if (!(cfg->entail_cone_aperture > 0.0f))
            ENABLE_FIELD(entail_cone_aperture, def.entail_cone_aperture > 0.0f
                                               ? def.entail_cone_aperture : 0.5f);
    }
    if (!(cfg->ball_flow_weight > 0.0f)) {
        ENABLE_FIELD(ball_flow_weight, def.ball_flow_weight > 0.0f
                                       ? def.ball_flow_weight : 0.02f);
        if (cfg->ball_flow_steps < 1u)
            ENABLE_FIELD(ball_flow_steps, def.ball_flow_steps ? def.ball_flow_steps : 4u);
        if (!(cfg->ball_flow_noise > 0.0f))
            ENABLE_FIELD(ball_flow_noise, def.ball_flow_noise);
    }
    ENABLE_FIELD(euclidparam_embed,   def.euclidparam_embed   ? def.euclidparam_embed   : 1u);
    ENABLE_FIELD(euclidparam_readout, def.euclidparam_readout ? def.euclidparam_readout : 1u);
    /* Huginn needs n_loops>=2; a checkpoint saved with a single loop kept
     * Huginn off after migration. */
    if (cfg->n_layers >= 3u && cfg->n_loops < 2u)
        ENABLE_FIELD(n_loops, def.n_loops >= 2u ? def.n_loops : 2u);
    if (cfg->n_layers >= 3u && cfg->n_loops >= 2u)
        ENABLE_FIELD(huginn, def.huginn ? def.huginn : 1u);
#undef ENABLE_FIELD
    return changed;
}

int wubu_load_with_all_designs(WuBuModel *m, const char *path)
{
    if (!m || !path) return -1;
    int rc = wubu_load(m, path);
    if (rc != 0) return rc;
    WuBuConfig ov = m->cfg;
    if (!wubu_config_enable_all_designs(&ov)) return 0;
    wubu_free(m);
    rc = wubu_load_with_config(m, path, &ov);
    if (rc != 0) return rc;
    fprintf(stderr, "[wubu_load] %s: migrated resumed checkpoint to all WuBu designs on\n", path);
    return 0;
}

int wubu_load_with_delta(WuBuModel *m, const char *path,
                         uint32_t delta_mem, uint32_t delta_rank,
                         float delta_beta_init)
{
    WuBuModel tmp;
    if (wubu_load(&tmp, path) != 0) return -1;
    WuBuConfig ov = tmp.cfg;
    wubu_free(&tmp);
    ov.delta_mem = delta_mem;
    if (delta_rank > 0u) ov.delta_rank = delta_rank;
    if (delta_beta_init > 1e-4f && delta_beta_init < 1.0f - 1e-4f) ov.delta_beta_init = delta_beta_init;
    return wubu_load_impl(m, path, &ov, NULL, NULL);
}


/* ============================================================================
 * Wave 4C: Central Config Validation, FNV-1a File Hash, & Function-Preserving
 * Width / Depth Growth (W2500-2432, 2446, 2096..2153)
 * ========================================================================== */

int wubu_validate_config(const WuBuConfig *cfg, char *err_buf, size_t err_cap)
{
    if (!cfg) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "config pointer is NULL");
        return -1;
    }
    if (cfg->n_layers == 0u || cfg->n_layers > WUBU_MODEL_MAX_LAYERS) {
        if (err_buf && err_cap > 0)
            snprintf(err_buf, err_cap, "n_layers=%u out of range [1, %u]", cfg->n_layers, WUBU_MODEL_MAX_LAYERS);
        return -2;
    }
    if (cfg->d_model < 4u || cfg->n_heads == 0u || (cfg->d_model % cfg->n_heads) != 0u) {
        if (err_buf && err_cap > 0)
            snprintf(err_buf, err_cap, "d_model=%u must be >=4 and divisible by n_heads=%u", cfg->d_model, cfg->n_heads);
        return -3;
    }
    if (cfg->vocab_size < 2u || cfg->vocab_size > WUBU_MODEL_MAX_VOCAB) {
        if (err_buf && err_cap > 0)
            snprintf(err_buf, err_cap, "vocab_size=%u out of range [2, %u]", cfg->vocab_size, WUBU_MODEL_MAX_VOCAB);
        return -4;
    }
    if (cfg->ctx_len == 0u || cfg->ctx_len > WUBU_KVFS_MAX_CTX_LIMIT) {
        if (err_buf && err_cap > 0)
            snprintf(err_buf, err_cap, "ctx_len=%u out of range [1, %u]",
                     cfg->ctx_len, WUBU_KVFS_MAX_CTX_LIMIT);
        return -5;
    }
    if (cfg->d_ff == 0u) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "d_ff must be >= 1");
        return -6;
    }
    if (cfg->loop_all_layers > 1u) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "loop_all_layers must be 0 or 1");
        return -11;
    }
    /* W2500-0292: configurable FFN width must stay 8-wide SIMD aligned */
    if ((cfg->d_ff & 7u) != 0u) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "d_ff=%u must be a multiple of 8", cfg->d_ff);
        return -10;
    }
    if (cfg->max_ctx > 1048576u) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "max_ctx=%u exceeds 1048576", cfg->max_ctx);
        return -7;
    }
    if (cfg->max_gen > 524288u) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "max_gen=%u exceeds 524288", cfg->max_gen);
        return -8;
    }
    if (cfg->mla_rank > 0u) {
        if (cfg->mla_rank > cfg->d_model) {
            if (err_buf && err_cap > 0)
                snprintf(err_buf, err_cap, "mla_rank=%u exceeds d_model=%u", cfg->mla_rank, cfg->d_model);
            return -11;
        }
        if (cfg->mla_rope_dim > 0u) {
            uint32_t dh = cfg->d_model / cfg->n_heads;
            if ((cfg->mla_rope_dim & 1u) != 0u || cfg->mla_rope_dim > dh) {
                if (err_buf && err_cap > 0)
                    snprintf(err_buf, err_cap, "mla_rope_dim=%u must be even and <= d_head=%u",
                             cfg->mla_rope_dim, dh);
                return -12;
            }
        }
    }
    if (cfg->attn_head_dim > 0u && (cfg->attn_head_dim < 2u || (cfg->attn_head_dim & 1u) != 0u)) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "attn_head_dim=%u must be even >= 2", cfg->attn_head_dim);
        return -9;
    }
    if (cfg->patch_mode > 1u) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "patch_mode=%u must be 0 (fixed) or 1 (entropy)", cfg->patch_mode);
        return -11;
    }
    if (cfg->patch_max_bytes > WUBU_MODEL_MAX_PATCH_SIZE) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "patch_max_bytes=%u exceeds %u", cfg->patch_max_bytes, WUBU_MODEL_MAX_PATCH_SIZE);
        return -12;
    }
    if (!wubu_config_scalars_finite(cfg)) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "config contains non-finite scalar");
        return -13;
    }
    if (cfg->loxorel != 0u) {
        uint32_t dh = cfg->d_model / cfg->n_heads;
        if (dh < 2u || (dh & 1u) != 0u) {
            if (err_buf && err_cap > 0)
                snprintf(err_buf, err_cap, "loxorel requires even d_head >= 2 (got %u)", dh);
            return -14;
        }
        if (!(cfg->loxorel_eps > 0.0f)) {
            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "loxorel_eps must be > 0");
            return -15;
        }
        if (!(cfg->loxorel_gamma >= 0.0f)) {
            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "loxorel_gamma must be >= 0");
            return -16;
        }
    }
    if (cfg->geodesic_decode != 0u) {
        if (cfg->mtp_steps > 1u || cfg->lm_rank > 0u || cfg->tie_embeddings != 0u) {
            if (err_buf && err_cap > 0)
                snprintf(err_buf, err_cap, "geodesic_decode requires mtp_steps=1, lm_rank=0, tie_embeddings=0");
            return -17;
        }
        if (!(cfg->geodesic_tau_init > 0.0f) || !(cfg->geodesic_tau_min > 0.0f) ||
            !(cfg->geodesic_tau_max >= cfg->geodesic_tau_min) ||
            !(cfg->geodesic_max_dist2 > 0.0f)) {
            if (err_buf && err_cap > 0)
                snprintf(err_buf, err_cap, "geodesic tau bounds / distance clamp invalid");
            return -18;
        }
    }
    if (!(cfg->entail_cone_weight >= 0.0f) ||
        !(cfg->entail_cone_aperture >= 0.0f) ||
        !(cfg->entail_cone_grad_cap >= 0.0f) ||
        cfg->entail_cone_aperture > 1.5707964f) {
        if (err_buf && err_cap > 0)
            snprintf(err_buf, err_cap, "entail_cone weight/aperture out of range");
        return -19;
    }
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    return 0;
}

uint64_t wubu_fnv1a_file(const char *path, size_t *out_len)
{
    if (!path) return 0ULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0ULL;
    uint64_t h = 14695981039346656037ULL;
    uint8_t buf[16384];
    size_t total = 0u, n = 0u;
    while ((n = fread(buf, 1, sizeof(buf), fp)) > 0u) {
        h = fnv1a_update(h, buf, n);
        total += n;
    }
    fclose(fp);
    if (out_len) *out_len = total;
    return h;
}

static bool wubu_params_all_finite(const WuBuModel *m)
{
    if (!m || !m->params) return false;
    for (size_t i = 0; i < m->n_params; i++) {
        if (!isfinite(m->params[i])) return false;
    }
    return true;
}

static void copy_subblock_2d(float *dst, size_t dst_rows, size_t dst_cols,
                             const float *src, size_t src_rows, size_t src_cols)
{
    size_t R = (src_rows < dst_rows) ? src_rows : dst_rows;
    size_t C = (src_cols < dst_cols) ? src_cols : dst_cols;
    memset(dst, 0, dst_rows * dst_cols * sizeof(float));
    for (size_t r = 0; r < R; r++) {
        memcpy(dst + r * dst_cols, src + r * src_cols, C * sizeof(float));
    }
}

static void copy_subblock_1d(float *dst, size_t dst_n, const float *src, size_t src_n)
{
    size_t N = (src_n < dst_n) ? src_n : dst_n;
    memset(dst, 0, dst_n * sizeof(float));
    memcpy(dst, src, N * sizeof(float));
}

int wubu_grow_width(WuBuModel *m, uint32_t target_d)
{
    if (!m || !m->params) return -1;
    const uint32_t old_d = m->cfg.d_model;
    if (target_d < old_d || (target_d % m->cfg.n_heads) != 0u) return -2;

    WuBuConfig new_cfg = m->cfg;
    new_cfg.d_model = target_d;
    if (wubu_validate_config(&new_cfg, NULL, 0u) != 0) return -3;

    WuBuModel grown;
    memset(&grown, 0, sizeof(grown));
    if (wubu_init(&grown, &new_cfg, 1ULL) != 0) return -4;

    if (target_d == old_d) {
        /* W2500-2125: Zero-growth exact identity copy */
        memcpy(grown.params, m->params, m->n_params * sizeof(float));
    } else {
        /* W2500-2097: Identity subblock copy on width growth */
        const size_t V = m->cfg.vocab_size;
        const size_t F = m->cfg.d_ff;
        const size_t D0 = old_d, D1 = target_d;
        copy_subblock_2d(grown.params + grown.off_emb,  V, D1, m->params + m->off_emb,  V, D0);
        copy_subblock_1d(grown.params + grown.off_ln_f, D1,    m->params + m->off_ln_f, D0);
        if (m->cfg.tie_embeddings == 0u && m->cfg.lm_rank == 0u && m->cfg.geodesic_decode == 0u) {
            copy_subblock_2d(grown.params + grown.off_lm_w, V, D1, m->params + m->off_lm_w, V, D0);
        }
        memcpy(grown.params + grown.off_lm_b, m->params + m->off_lm_b, V * sizeof(float));
        if (m->off_geo_tau != SIZE_MAX && grown.off_geo_tau != SIZE_MAX) {
            grown.params[grown.off_geo_tau] = m->params[m->off_geo_tau];
        }
        if (m->off_radial_proj != SIZE_MAX && grown.off_radial_proj != SIZE_MAX) {
            const size_t rl = (m->cfg.radial_tower_levels > 0u)
                                  ? (size_t)m->cfg.radial_tower_levels : 4u;
            copy_subblock_2d(grown.params + grown.off_radial_proj, D1, rl,
                             m->params + m->off_radial_proj, D0, rl);
            if (m->off_radial_pos != SIZE_MAX && grown.off_radial_pos != SIZE_MAX) {
                const size_t rctx = (size_t)(m->cfg.ctx_len > 0u ? m->cfg.ctx_len : 1u);
                memcpy(grown.params + grown.off_radial_pos,
                       m->params + m->off_radial_pos, rctx * rl * sizeof(float));
            }
        }

        for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
            const float *sl = m->params + m->off_layers + (size_t)l * m->layer_stride;
            float       *dl = grown.params + grown.off_layers + (size_t)l * grown.layer_stride;
            copy_subblock_1d(dl + grown.lo_ln1,     D1,                  sl + m->lo_ln1,     D0);
            copy_subblock_2d(dl + grown.lo_conv_w,  D1, WUBU_MODEL_CONV_K, sl + m->lo_conv_w, D0, WUBU_MODEL_CONV_K);
            copy_subblock_1d(dl + grown.lo_conv_b,  D1,                  sl + m->lo_conv_b,  D0);
            copy_subblock_2d(dl + grown.lo_w_in,    D1, D1,              sl + m->lo_w_in,    D0, D0);
            copy_subblock_2d(dl + grown.lo_w_decay, D1, D1,              sl + m->lo_w_decay, D0, D0);
            copy_subblock_1d(dl + grown.lo_b_decay, D1,                  sl + m->lo_b_decay, D0);
            copy_subblock_2d(dl + grown.lo_w_out,   D1, D1,              sl + m->lo_w_out,   D0, D0);
            dl[grown.lo_alpha_c] = sl[m->lo_alpha_c];
            copy_subblock_1d(dl + grown.lo_ln2,     D1,                  sl + m->lo_ln2,     D0);
            copy_subblock_2d(dl + grown.lo_w_gate,  F,  D1,              sl + m->lo_w_gate,  F,  D0);
            copy_subblock_2d(dl + grown.lo_w_up,    F,  D1,              sl + m->lo_w_up,    F,  D0);
            copy_subblock_2d(dl + grown.lo_w_down,  D1, F,               sl + m->lo_w_down,  D0, F);
        }
    }

    /* W2500-2109: Allocate & zero optimizer moments for new slots while copying existing ones */
    if (m->opt_m && m->opt_v) {
        grown.opt_m = (float *)calloc(grown.n_params, sizeof(float));
        grown.opt_v = (float *)calloc(grown.n_params, sizeof(float));
        if (!grown.opt_m || !grown.opt_v) { wubu_free(&grown); return -5; }
        if (target_d == old_d) {
            memcpy(grown.opt_m, m->opt_m, m->n_params * sizeof(float));
            memcpy(grown.opt_v, m->opt_v, m->n_params * sizeof(float));
        }
    }

    /* W2500-2112: Transactional finite-value verification before swap */
    if (!wubu_params_all_finite(&grown)) {
        wubu_free(&grown);
        return -6;
    }

    grown.step                = m->step;
    grown.tokens_seen         = m->tokens_seen;
    grown.best_val_bpc        = m->best_val_bpc;
    grown.last_train_loss     = m->last_train_loss;
    grown.sampler_rng         = m->sampler_rng;
    grown.schedule_steps_done = m->schedule_steps_done;
    grown.saved_num_workers   = m->saved_num_workers;
    grown.created_unix        = m->created_unix;

    wubu_free(m);
    *m = grown;
    return 0;
}

int wubu_grow_depth(WuBuModel *m, uint32_t add_layers)
{
    if (!m || !m->params) return -1;
    if (add_layers == 0u) return 0;
    /* W2500-2136: Max-layer guard before allocating */
    if (m->cfg.n_layers + add_layers > WUBU_MODEL_MAX_LAYERS) {
        fprintf(stderr, "[wubu_grow_depth] rejected: %u + %u > WUBU_MODEL_MAX_LAYERS (%u)\n",
                m->cfg.n_layers, add_layers, WUBU_MODEL_MAX_LAYERS);
        return -2;
    }

    WuBuConfig new_cfg = m->cfg;
    new_cfg.n_layers = m->cfg.n_layers + add_layers;
    if (wubu_validate_config(&new_cfg, NULL, 0u) != 0) return -3;

    WuBuModel grown;
    memset(&grown, 0, sizeof(grown));
    if (wubu_init(&grown, &new_cfg, 1ULL) != 0) return -4;

    const size_t V = m->cfg.vocab_size;
    const size_t D = m->cfg.d_model;
    const size_t F = m->cfg.d_ff;

    /* Copy shared non-layer weights */
    memcpy(grown.params + grown.off_emb,  m->params + m->off_emb,  V * D * sizeof(float));
    memcpy(grown.params + grown.off_ln_f, m->params + m->off_ln_f, D * sizeof(float));
    if (m->cfg.tie_embeddings == 0u && m->cfg.lm_rank == 0u && m->cfg.geodesic_decode == 0u) {
        memcpy(grown.params + grown.off_lm_w, m->params + m->off_lm_w, V * D * sizeof(float));
    }
    memcpy(grown.params + grown.off_lm_b, m->params + m->off_lm_b, V * sizeof(float));
    if (m->off_geo_tau != SIZE_MAX && grown.off_geo_tau != SIZE_MAX) {
        grown.params[grown.off_geo_tau] = m->params[m->off_geo_tau];
    }

    /* Copy existing layers verbatim */
    for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
        memcpy(grown.params + grown.off_layers + (size_t)l * grown.layer_stride,
               m->params    + m->off_layers    + (size_t)l * m->layer_stride,
               m->layer_stride * sizeof(float));
    }

    /* W2500-2127: Function-preserving identity initialization for inserted layers */
    for (uint32_t l = m->cfg.n_layers; l < grown.cfg.n_layers; l++) {
        float *dl = grown.params + grown.off_layers + (size_t)l * grown.layer_stride;
        memset(dl + grown.lo_w_out,  0, D * D * sizeof(float));
        memset(dl + grown.lo_w_down, 0, D * F * sizeof(float));
        if (grown.cfg.attn_window > 0u) {
            memset(dl + grown.lo_w_o, 0, D * D * sizeof(float));
        }
        if (grown.cfg.delta_mem != 0u) {
            memset(dl + grown.lo_delta_wo, 0, D * D * sizeof(float));
        }
    }

    /* W2500-2153: Finite-value gate before transactional swap */
    if (!wubu_params_all_finite(&grown)) {
        wubu_free(&grown);
        return -5;
    }

    grown.step                = m->step;
    grown.tokens_seen         = m->tokens_seen;
    grown.best_val_bpc        = m->best_val_bpc;
    grown.last_train_loss     = m->last_train_loss;
    grown.sampler_rng         = m->sampler_rng;
    grown.schedule_steps_done = m->schedule_steps_done;
    grown.saved_num_workers   = m->saved_num_workers;
    grown.created_unix        = m->created_unix;

    wubu_free(m);
    *m = grown;
    return 0;
}

/* ============================================================================
 * Wave 5B: SwiGLU Fan-Out (W2500-0258), Patch Pooling/Telemetry (W2500-1001..1028),
 * & 512K-Token Streaming Generation (wubu_generate_stream)
 * ========================================================================== */

/* W2500-0258: SwiGLU 8/3 depth fan-out with alignment rounding guard */
uint32_t wubu_swiglu_fanout(uint32_t d_model, uint32_t align)
{
    uint32_t a = (align > 0u) ? align : 32u;
    uint32_t raw = (uint32_t)((8ULL * (uint64_t)d_model + 2ULL) / 3ULL);
    if (raw < a) raw = a;
    uint32_t rounded = ((raw + a - 1u) / a) * a;
    return rounded;
}

/* W2500-1001: Strictly causal entropy-threshold dynamic patch boundary detector */
size_t wubu_detect_entropy_patch_boundaries(const uint8_t *tokens, size_t T,
                                            double ent_thresh, uint32_t min_len, uint32_t max_len,
                                            uint8_t *out_boundaries)
{
    if (!tokens || !out_boundaries || T == 0u) return 0u;
    uint32_t ml = (max_len > 0u) ? max_len : 8u;
    uint32_t mn = (min_len > 0u) ? min_len : 1u;
    if (mn > ml) mn = ml;
    uint32_t counts[256];
    memset(counts, 0, sizeof(counts));
    size_t patches = 0u;
    size_t last_start = 0u;

    for (size_t t = 0; t < T; t++) {
        uint8_t b = tokens[t];
        /* Causal Shannon surprisal -log2(P(b | prefix)) */
        double total = (double)t + 256.0;
        double prob  = ((double)counts[b] + 1.0) / total;
        double surprisal = -log(prob) / log(2.0);
        counts[b]++;

        uint8_t is_bound = 0u;
        if (t == 0u) {
            is_bound = 1u;
        } else {
            size_t run = t - last_start;
            if (run >= (size_t)ml) {
                is_bound = 1u;
            } else if (run >= (size_t)mn && surprisal >= ent_thresh) {
                is_bound = 1u;
            }
        }
        out_boundaries[t] = is_bound;
        if (is_bound) {
            last_start = t;
            patches++;
        }
    }
    return patches;
}

/* W2500-1012: Mean-pooled patch embedding for the global block */
void wubu_patch_pool_mean(const float *byte_embs, size_t patch_len, size_t d_model, float *out)
{
    if (!byte_embs || !out || patch_len == 0u || d_model == 0u) return;
    double inv = 1.0 / (double)patch_len;
    for (size_t j = 0; j < d_model; j++) {
        double acc = 0.0;
        for (size_t t = 0; t < patch_len; t++) acc += (double)byte_embs[t * d_model + j];
        out[j] = (float)(acc * inv);
    }
}

/* W2500-1014: Max-pooling patch embedding alternative */
void wubu_patch_pool_max(const float *byte_embs, size_t patch_len, size_t d_model, float *out)
{
    if (!byte_embs || !out || patch_len == 0u || d_model == 0u) return;
    for (size_t j = 0; j < d_model; j++) {
        float mx = byte_embs[j];
        for (size_t t = 1u; t < patch_len; t++) {
            float v = byte_embs[t * d_model + j];
            if (v > mx) mx = v;
        }
        out[j] = mx;
    }
}

/* W2500-1020: Patch statistics telemetry fields */
void wubu_patch_compute_stats(const uint8_t *boundaries, size_t T, WuBuPatchStats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!boundaries || T == 0u) return;
    out->total_bytes = T;
    out->min_len = UINT32_MAX;

    size_t start = 0u;
    for (size_t t = 1u; t <= T; t++) {
        if (t == T || boundaries[t] != 0u) {
            uint32_t len = (uint32_t)(t - start);
            out->n_patches++;
            if (len < out->min_len) out->min_len = len;
            if (len > out->max_len) out->max_len = len;
            uint32_t bin = (len <= WUBU_MODEL_MAX_PATCH_SIZE) ? len : WUBU_MODEL_MAX_PATCH_SIZE;
            out->len_hist[bin]++;
            start = t;
        }
    }
    if (out->n_patches > 0u) {
        out->mean_len = (double)T / (double)out->n_patches;
        out->compression_ratio = out->mean_len;
    } else {
        out->min_len = 0u;
    }
}

/* W2500-1028: Patch length histogram formatter for eval output */
int wubu_patch_format_hist(const WuBuPatchStats *st, char *buf, size_t cap)
{
    if (!st || !buf || cap == 0u) return -1;
    size_t pos = 0u;
    int n = snprintf(buf, cap, "patches=%zu mean=%.2f min=%u max=%u hist=[",
                     st->n_patches, st->mean_len, st->min_len, st->max_len);
    if (n < 0) return -1;
    pos = ((size_t)n < cap) ? (size_t)n : (cap - 1u);
    bool first = true;
    for (uint32_t i = 1u; i <= WUBU_MODEL_MAX_PATCH_SIZE && pos + 2u < cap; i++) {
        if (st->len_hist[i] == 0u) continue;
        n = snprintf(buf + pos, cap - pos, "%s%u:%u", first ? "" : ",", i, st->len_hist[i]);
        first = false;
        if (n > 0) pos += ((size_t)n < cap - pos) ? (size_t)n : (cap - pos - 1u);
    }
    if (pos + 1u < cap) {
        buf[pos++] = ']';
        buf[pos] = '\0';
    }
    return 0;
}

/* Streaming O(1)-output-RAM generation supporting up to 524,288 output tokens (--max-gen).
 * GAP-0582: rejects non-finite temperature/top_p at entry (isfinite). */
int wubu_generate_stream_ex(const WuBuModel *m,
                         const char *prompt,
                         uint32_t max_new_tokens,
                         double temperature,
                         double top_p,
                         uint64_t seed,
                         WuBuTokenEmitFn emit_fn,
                         void *user_ctx,
                         uint32_t *out_generated,
                         double *out_tok_per_sec,
                         WuBuStreamGuardStats *out_guard)
{
    if (!wubu_model_runtime_valid(m) || !prompt) return -1;
    if (!isfinite(temperature) || !isfinite(top_p)) return -2;
    if (wubu_generation_limit(m, (uint64_t)max_new_tokens) != 0) return -5;
    WuBuDecodeThresholds thr;
    if (!wubu_decode_thresholds_from_cfg(&m->cfg, &thr)) return -2;
    if ((uint64_t)max_new_tokens > (uint64_t)thr.max_new_tokens) return -5;
    WuBuDecodeArena arena;
    memset(&arena, 0, sizeof(arena));
    const bool fp16 = thr.fp16_enabled;
    const size_t kv_elems = fp16 ? wubu_decode_kv_elems(&m->cfg) : 0u;
    if (wubu_decode_arena_init(&arena, m->cfg.vocab_size, kv_elems, fp16) != 0) return -1;
    WuBuDecodeMachine dm;
    int rc = wubu_decode_begin_arena(&dm, m, prompt, seed, 0x53545245414D4745ULL, &arena);
    if (rc != 0) { wubu_decode_arena_free(&arena); return rc; }

    wubu_decode_bind_emitter(&dm, emit_fn, user_ctx);
    double t0 = now_sec();
    double seg_t0 = t0;
    uint32_t seg_start_gen = 0u;
    uint32_t seg_idx = 0u;
    uint32_t seg_marks[4];
    for (uint32_t s = 0u; s < 4u; s++) {
        uint64_t mark = ((uint64_t)max_new_tokens * (uint64_t)(s + 1u)) / 4ULL;
        seg_marks[s] = (mark > (uint64_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)mark;
        if (seg_marks[s] == 0u) seg_marks[s] = 1u;
    }
    double seg_tps[4] = {0.0, 0.0, 0.0, 0.0};
    size_t total_steps = (dm.prompt_len == 0u) ? 1u : dm.prompt_len;
    uint32_t gen = 0u;
    for (uint32_t i = 0u; i < max_new_tokens; i++) {
        uint8_t next_tok = 0u;
        rc = wubu_decode_next(&dm, temperature, top_p, &next_tok);
        if (rc != 0) break;
        rc = wubu_decode_emit(&dm, next_tok);
        if (rc != 0) break;
        gen++;
        total_steps++;
        while (seg_idx < 4u && gen >= seg_marks[seg_idx]) {
            const double tnow = now_sec();
            const double sdt = tnow - seg_t0;
            seg_tps[seg_idx] = (sdt > 1e-9)
                ? (double)(gen - seg_start_gen) / sdt : 0.0;
            seg_start_gen = gen;
            seg_t0 = tnow;
            seg_idx++;
        }
    }
    wubu_decode_queue_flush(&dm);
    double dt = now_sec() - t0;
    if (out_generated) *out_generated = gen;
    if (out_tok_per_sec) *out_tok_per_sec = (rc == 0 && dt > 1e-9) ? ((double)total_steps / dt) : 0.0;
    if (out_guard) {
        memset(out_guard, 0, sizeof(*out_guard));
        out_guard->steps = dm.steps;
        out_guard->repeat_penalized = dm.repeat_penalized;
        out_guard->ngram_banned = dm.ngram_banned;
        out_guard->drift_clamps = dm.drift_clamps;
        out_guard->max_hidden_norm = dm.max_hidden_norm;
        out_guard->mean_hidden_norm = dm.drift_samples > 0u
            ? (dm.sum_hidden_norm / (double)dm.drift_samples) : 0.0;
        out_guard->hist_cap = dm.hist_cap;
        out_guard->repeat_window = dm.repeat_window;
        for (uint32_t s = 0u; s < 4u; s++) out_guard->segment_tok_per_s[s] = seg_tps[s];
    }
    wubu_decode_end(&dm);
    wubu_decode_arena_free(&arena);
    return rc;
}

int wubu_generate_stream(const WuBuModel *m,
                         const char *prompt,
                         uint32_t max_new_tokens,
                         double temperature,
                         double top_p,
                         uint64_t seed,
                         WuBuTokenEmitFn emit_fn,
                         void *user_ctx,
                         uint32_t *out_generated,
                         double *out_tok_per_sec)
{
    return wubu_generate_stream_ex(m, prompt, max_new_tokens, temperature, top_p, seed,
                                   emit_fn, user_ctx, out_generated, out_tok_per_sec, NULL);
}

/* W2500-1766: Atomic checkpoint sidecar JSON manifest */
int wubu_write_sidecar_json(const WuBuModel *m, const char *ckpt_path)
{
    if (!m || !ckpt_path) return -1;
    size_t plen = strlen(ckpt_path);
    char *meta_path = (char *)malloc(plen + 16u);
    char *tmp_path  = (char *)malloc(plen + 24u);
    if (!meta_path || !tmp_path) { free(meta_path); free(tmp_path); return -1; }
    snprintf(meta_path, plen + 16u, "%s.meta.json", ckpt_path);
    snprintf(tmp_path,  plen + 24u, "%s.meta.json.tmp", ckpt_path);

    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) { free(meta_path); free(tmp_path); return -1; }
    uint32_t nl = m->cfg.n_layers;
    if (nl > WUBU_MODEL_MAX_LAYERS) nl = WUBU_MODEL_MAX_LAYERS;
    fprintf(fp,
            "{\n"
            "  \"step\": %llu,\n"
            "  \"tokens_seen\": %llu,\n"
            "  \"best_val_bpc\": %.6f,\n"
            "  \"best_val_step\": %llu,\n"
            "  \"data_fp\": \"%016llx\",\n"
            "  \"shuffle_seed\": %llu,\n"
            "  \"hive_sync_rounds\": %llu,\n"
            "  \"curvatures\": [",
            (unsigned long long)m->step,
            (unsigned long long)m->tokens_seen,
            isfinite(m->best_val_bpc) ? m->best_val_bpc : 0.0,
            (unsigned long long)m->best_val_step,
            (unsigned long long)m->data_fp,
            (unsigned long long)m->shuffle_seed,
            (unsigned long long)m->hive_sync_rounds);
    for (uint32_t l = 0; l < nl; l++) {
        fprintf(fp, "%s%.6f", (l > 0u ? ", " : ""), wubu_layer_curvature(m, l));
    }
    fprintf(fp, "]\n}\n");
    bool ok = (fflush(fp) == 0);
    if (ok) {
        int fd = fileno(fp);
        if (fd >= 0 && fsync(fd) != 0) ok = false;
    }
    if (fclose(fp) != 0) ok = false;
    if (ok) {
        if (rename(tmp_path, meta_path) != 0) ok = false;
    } else {
        remove(tmp_path);
    }
    free(meta_path);
    free(tmp_path);
    return ok ? 0 : -1;
}

/* W2500-1768: Corrupt-load quarantine suffix (<path>.corrupt.<step>) */
int wubu_load_quarantine(WuBuModel *m, const char *path)
{
    int rc = wubu_load(m, path);
    if (rc == 0) return 0;
    if (rc == -2 && path) {
        uint64_t step_tag = 0ULL;
        FILE *fp = fopen(path, "rb");
        if (fp) {
            WuBuSelfDescHeader hdr;
            if (fread(&hdr, sizeof(hdr), 1, fp) == 1) step_tag = hdr.step;
            fclose(fp);
        }
        size_t plen = strlen(path);
        char *qpath = (char *)malloc(plen + 40u);
        if (qpath) {
            snprintf(qpath, plen + 40u, "%s.corrupt.%llu", path, (unsigned long long)step_tag);
            (void)rename(path, qpath);
            free(qpath);
        }
        return -4;
    }
    return rc;
}

/* ============================================================================
 * Wave 6C: C11 Replay Ring, Tensor Directory & Modularity, Ball Plugin ABI,
 *          Gradient-Free / Sliding-Window / Hive Eval & Safety Probes
 * ============================================================================ */

/* W2500-0781: C11 power-of-two replay ring in stream path */
int wubu_replay_ring_init(WuBuReplayRing *r, size_t min_cap_bytes)
{
    if (!r || min_cap_bytes == 0u) return -1;
    size_t cap = 64u;
    while (cap < min_cap_bytes && cap <= (SIZE_MAX >> 1)) cap <<= 1;
    if (cap < min_cap_bytes) return -2;
    memset(r, 0, sizeof(*r));
    r->buf = (uint8_t *)calloc(cap, 1u);
    if (!r->buf) return -3;
    r->cap = cap;
    r->mask = cap - 1u;
    return 0;
}

void wubu_replay_ring_free(WuBuReplayRing *r)
{
    if (!r) return;
    free(r->buf);
    memset(r, 0, sizeof(*r));
}

void wubu_replay_ring_push(WuBuReplayRing *r, const uint8_t *data, size_t len)
{
    if (!r || !r->buf || !data || len == 0u) return;
    for (size_t i = 0u; i < len; i++) {
        r->buf[r->write_pos & r->mask] = data[i];
        r->write_pos++;
        if (r->filled < r->cap) r->filled++;
    }
}

int wubu_replay_ring_sample_window(const WuBuReplayRing *r, uint64_t rng,
                                   uint8_t *out_buf, size_t win_len)
{
    if (!r || !r->buf || !out_buf || win_len == 0u || r->filled < win_len) return -1;
    size_t base_start = (r->filled < r->cap) ? 0u : (r->write_pos & r->mask);
    size_t max_off = r->filled - win_len + 1u;
    size_t off = (r->filled == r->cap)
                     ? ((size_t)(rng & (uint64_t)r->mask))
                     : ((size_t)(rng % (uint64_t)max_off));
    for (size_t i = 0u; i < win_len; i++) {
        out_buf[i] = r->buf[(base_start + off + i) & r->mask];
    }
    return 0;
}

/* W2500-2003, 2004, 2005, 2031, 2032, 2035, 2037, 2039 */
uint64_t wubu_align_up_64(uint64_t offset)
{
    return (offset + 63ull) & ~63ull;
}

bool wubu_tensor_name_valid_prefix(const char *name)
{
    if (!name || name[0] == '\0') return false;
    static const char *const k_prefixes[] = {
        "tok.", "layer.", "head.", "mod.", "opt.", "plato.", "omni.", "emb.", "ln_f."
    };
    for (size_t i = 0u; i < sizeof(k_prefixes) / sizeof(k_prefixes[0]); i++) {
        size_t plen = strlen(k_prefixes[i]);
        if (strncmp(name, k_prefixes[i], plen) == 0 && name[plen] != '\0') return true;
    }
    return false;
}

int wubu_tensor_dir_init(WuBuTensorDir *dir, size_t init_cap)
{
    if (!dir) return -1;
    memset(dir, 0, sizeof(*dir));
    size_t cap = (init_cap > 0u) ? init_cap : 16u;
    dir->entries = (WuBuTensorDirEntry *)calloc(cap, sizeof(WuBuTensorDirEntry));
    if (!dir->entries) return -2;
    dir->cap = cap;
    return 0;
}

void wubu_tensor_dir_free(WuBuTensorDir *dir)
{
    if (!dir) return;
    free(dir->entries);
    memset(dir, 0, sizeof(*dir));
}

int wubu_tensor_dir_add(WuBuTensorDir *dir, const WuBuTensorDirEntry *entry)
{
    if (!dir || !entry || entry->name[0] == '\0') return -1;
    if (dir->count == dir->cap) {
        size_t ncap = (dir->cap > 0u) ? dir->cap * 2u : 16u;
        WuBuTensorDirEntry *ne = (WuBuTensorDirEntry *)realloc(dir->entries, ncap * sizeof(WuBuTensorDirEntry));
        if (!ne) return -2;
        dir->entries = ne;
        dir->cap = ncap;
    }
    dir->entries[dir->count++] = *entry;
    return 0;
}

static int cmp_tensor_dir_entry(const void *a, const void *b)
{
    const WuBuTensorDirEntry *ea = (const WuBuTensorDirEntry *)a;
    const WuBuTensorDirEntry *eb = (const WuBuTensorDirEntry *)b;
    return strcmp(ea->name, eb->name);
}

void wubu_tensor_dir_sort_canonical(WuBuTensorDir *dir)
{
    if (!dir || !dir->entries || dir->count < 2u) return;
    qsort(dir->entries, dir->count, sizeof(WuBuTensorDirEntry), cmp_tensor_dir_entry);
}

bool wubu_tensor_dir_is_canonical(const WuBuTensorDir *dir)
{
    if (!dir || dir->count < 2u) return true;
    for (size_t i = 1u; i < dir->count; i++) {
        if (strcmp(dir->entries[i - 1u].name, dir->entries[i].name) >= 0) return false;
    }
    return true;
}

const WuBuTensorDirEntry *wubu_tensor_dir_find(const WuBuTensorDir *dir, const char *name)
{
    if (!dir || !dir->entries || !name || dir->count == 0u) return NULL;
    size_t lo = 0u, hi = dir->count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        int c = strcmp(dir->entries[mid].name, name);
        if (c == 0) return &dir->entries[mid];
        if (c < 0) lo = mid + 1u;
        else hi = mid;
    }
    return NULL;
}

bool wubu_tensor_is_frozen(const WuBuTensorDirEntry *entry)
{
    return entry && ((entry->flags & WUBU_TENSOR_FLAG_FROZEN) != 0u);
}

int wubu_tensor_format_shape_kv(const WuBuTensorDirEntry *entry, char *out_buf, size_t out_cap)
{
    if (!entry || !out_buf || out_cap < 16u) return -1;
    uint32_t r = (entry->rank <= 4u) ? entry->rank : 4u;
    int n = snprintf(out_buf, out_cap, "tensor.%s.shape=[", entry->name);
    if (n < 0 || (size_t)n >= out_cap) return -2;
    size_t pos = (size_t)n;
    for (uint32_t i = 0u; i < r; i++) {
        int m = snprintf(out_buf + pos, out_cap - pos, "%s%llu",
                         (i > 0u) ? "," : "", (unsigned long long)entry->shape[i]);
        if (m < 0 || pos + (size_t)m >= out_cap) return -2;
        pos += (size_t)m;
    }
    if (pos + 2u > out_cap) return -2;
    out_buf[pos++] = ']';
    out_buf[pos] = '\0';
    return 0;
}

const char *wubu_tensor_resolve_alias(const char *name, const WuBuTensorAlias *aliases, size_t n_aliases)
{
    if (!name) return NULL;
    for (size_t i = 0u; i < n_aliases; i++) {
        if (aliases[i].old_name && aliases[i].new_name && strcmp(name, aliases[i].old_name) == 0) {
            return aliases[i].new_name;
        }
    }
    return name;
}

/* W2500-2065: Borrowed params pointer mode */
int wubu_model_attach_borrowed_params(WuBuModel *m, const WuBuConfig *cfg,
                                      float *ext_params, size_t ext_n_params)
{
    if (!m || !cfg || !ext_params) return -1;
    WuBuModel tmp;
    if (wubu_init(&tmp, cfg, 1ull) != 0) return -2;
    if (ext_n_params != tmp.n_params) {
        wubu_free(&tmp);
        return -3;
    }
    free(tmp.params);
    tmp.params = ext_params;
    tmp.borrowed_params = true;
    *m = tmp;
    return 0;
}

/* W2500-2183, 2189, 2207: Ball Plugin Ops & Tangent-Space LoRA Plugin */
bool wubu_ball_plugin_validate_abi(const WuBuBallPluginOps *ops)
{
    return ops && ops->name && ops->abi_version == WUBU_PLUGIN_ABI &&
           ops->forward && ops->backward && ops->state_size && ops->save && ops->load;
}

int wubu_lora_ball_plugin_init(WuBuLoRABallPlugin *p, size_t dim, size_t rank, double alpha, uint64_t seed)
{
    if (!p || dim == 0u || rank == 0u || !isfinite(alpha) || alpha <= 0.0) return -1;
    memset(p, 0, sizeof(*p));
    p->dim = dim;
    p->rank = rank;
    p->alpha = alpha;
    p->A = (float *)calloc(rank * dim, sizeof(float));
    p->B = (float *)calloc(dim * rank, sizeof(float));
    if (!p->A || !p->B) {
        wubu_lora_ball_plugin_free(p);
        return -2;
    }
    uint64_t st = seed ? seed : 0x9e3779b97f4a7c15ull;
    double scale = 1.0 / sqrt((double)dim);
    for (size_t i = 0u; i < rank * dim; i++) {
        st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
        uint64_t z = st * 2685821657736338717ull;
        double u = ((double)(z >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
        p->A[i] = (float)(u * scale);
    }
    /* B initialized to zero so initial LoRA delta is exact identity */
    return 0;
}

void wubu_lora_ball_plugin_free(WuBuLoRABallPlugin *p)
{
    if (!p) return;
    free(p->A);
    free(p->B);
    memset(p, 0, sizeof(*p));
}

static int lora_plugin_forward(void *state, const float *in_t, float *out_t, size_t dim)
{
    WuBuLoRABallPlugin *p = (WuBuLoRABallPlugin *)state;
    if (!p || !in_t || !out_t || dim != p->dim) return -1;
    double sc = p->alpha / (double)p->rank;
    float *h = (float *)calloc(p->rank, sizeof(float));
    if (!h) return -2;
    for (size_t r = 0u; r < p->rank; r++) {
        double acc = 0.0;
        const float *ar = p->A + r * dim;
        for (size_t j = 0u; j < dim; j++) acc += (double)ar[j] * (double)in_t[j];
        h[r] = (float)acc;
    }
    for (size_t i = 0u; i < dim; i++) {
        double acc = (double)in_t[i];
        const float *bi = p->B + i * p->rank;
        for (size_t r = 0u; r < p->rank; r++) acc += sc * (double)bi[r] * (double)h[r];
        out_t[i] = (float)acc;
    }
    free(h);
    return 0;
}

static int lora_plugin_backward(void *state, const float *in_t, const float *dout_t,
                                float *din_t, size_t dim, double lr)
{
    WuBuLoRABallPlugin *p = (WuBuLoRABallPlugin *)state;
    if (!p || !in_t || !dout_t || !din_t || dim != p->dim) return -1;
    double sc = p->alpha / (double)p->rank;
    float *h  = (float *)calloc(p->rank, sizeof(float));
    float *dh = (float *)calloc(p->rank, sizeof(float));
    if (!h || !dh) { free(h); free(dh); return -2; }
    for (size_t r = 0u; r < p->rank; r++) {
        double acc = 0.0;
        const float *ar = p->A + r * dim;
        for (size_t j = 0u; j < dim; j++) acc += (double)ar[j] * (double)in_t[j];
        h[r] = (float)acc;
    }
    for (size_t r = 0u; r < p->rank; r++) {
        double acc = 0.0;
        for (size_t i = 0u; i < dim; i++) acc += sc * (double)p->B[i * p->rank + r] * (double)dout_t[i];
        dh[r] = (float)acc;
    }
    for (size_t j = 0u; j < dim; j++) {
        double acc = (double)dout_t[j];
        for (size_t r = 0u; r < p->rank; r++) acc += (double)p->A[r * dim + j] * (double)dh[r];
        din_t[j] = (float)acc;
    }
    if (lr > 0.0) {
        for (size_t i = 0u; i < dim; i++) {
            float *bi = p->B + i * p->rank;
            for (size_t r = 0u; r < p->rank; r++) {
                bi[r] -= (float)(lr * sc * (double)dout_t[i] * (double)h[r]);
            }
        }
        for (size_t r = 0u; r < p->rank; r++) {
            float *ar = p->A + r * dim;
            for (size_t j = 0u; j < dim; j++) {
                ar[j] -= (float)(lr * (double)dh[r] * (double)in_t[j]);
            }
        }
    }
    free(h);
    free(dh);
    return 0;
}

static size_t lora_plugin_state_size(const void *state)
{
    const WuBuLoRABallPlugin *p = (const WuBuLoRABallPlugin *)state;
    if (!p) return 0u;
    return (2u * p->rank * p->dim) * sizeof(float);
}

static int lora_plugin_save(const void *state, uint8_t *buf, size_t cap, size_t *out_written)
{
    const WuBuLoRABallPlugin *p = (const WuBuLoRABallPlugin *)state;
    if (!p || !buf || !out_written) return -1;
    size_t ab_bytes = p->rank * p->dim * sizeof(float);
    size_t need = 2u * ab_bytes;
    if (cap < need) return -2;
    memcpy(buf, p->A, ab_bytes);
    memcpy(buf + ab_bytes, p->B, ab_bytes);
    *out_written = need;
    return 0;
}

static int lora_plugin_load(void *state, const uint8_t *buf, size_t len)
{
    WuBuLoRABallPlugin *p = (WuBuLoRABallPlugin *)state;
    if (!p || !buf) return -1;
    size_t ab_bytes = p->rank * p->dim * sizeof(float);
    if (len != 2u * ab_bytes) return -2;
    memcpy(p->A, buf, ab_bytes);
    memcpy(p->B, buf + ab_bytes, ab_bytes);
    return 0;
}

const WuBuBallPluginOps *wubu_lora_ball_plugin_ops(void)
{
    static const WuBuBallPluginOps k_ops = {
        "wubu_lora_tangent",
        WUBU_PLUGIN_ABI,
        lora_plugin_forward,
        lora_plugin_backward,
        lora_plugin_state_size,
        lora_plugin_save,
        lora_plugin_load
    };
    return &k_ops;
}


static double state_max_ball_norm2(const WuBuModel *m, const WuBuState *st)
{
    if (!m || !st || !st->h_state) return 0.0;
    size_t D = (size_t)m->cfg.d_model;
    double mx = 0.0;
    for (size_t s = 0u; s < st->n_state_slots; s++) {
        uint32_t layer = (uint32_t)(s % (size_t)(m->cfg.n_layers ? m->cfg.n_layers : 1u));
        double c = wubu_layer_curvature(m, layer);
        const float *h = st->h_state + s * D;
        double n2 = 0.0;
        for (size_t j = 0u; j < D; j++) n2 += (double)h[j] * (double)h[j];
        double bn2 = c * n2;
        if (bn2 > mx) mx = bn2;
    }
    return mx;
}

/* Helper: NLL of target byte given 256 logits */
static double logits256_nll(const float *logits, uint8_t target)
{
    double mx = (double)logits[0];
    for (int i = 1; i < 256; i++) if ((double)logits[i] > mx) mx = (double)logits[i];
    double s = 0.0;
    for (int i = 0; i < 256; i++) s += exp((double)logits[i] - mx);
    return (mx + log(s)) - (double)logits[target];
}

/* W2500-2261: Gradient-free eval forward path (uses wubu_step_token, zero backward/dW) */
int wubu_eval_bytes_nograd(const WuBuModel *m,
                           const uint8_t *data,
                           size_t data_len,
                           int max_seqs,
                           WuBuEvalStats *out)
{
    if (!m || !data || !out || max_seqs <= 0) return -1;
    memset(out, 0, sizeof(*out));
    if (data_len < 2u) {
        out->loss = NAN; out->bpc = NAN; out->ppl = NAN;
        return WUBU_EVAL_ERR_TOO_SHORT;
    }
    size_t T = (size_t)m->cfg.ctx_len;
    if (T >= data_len) T = data_len - 1u;
    size_t avail = data_len - T;
    int n_win = (int)(avail / T);
    if (n_win < 1) n_win = 1;
    if (n_win > max_seqs) n_win = max_seqs;

    WuBuState st;
    if (wubu_state_init(&st, &m->cfg) != 0) return -3;
    float logits[256];
    double total_nll = 0.0;
    size_t total_tok = 0u;
    double max_bn2 = 0.0;
    for (int w = 0; w < n_win; w++) {
        size_t off = (n_win == 1) ? 0u : ((size_t)w * (avail - 1u)) / (size_t)(n_win - 1);
        wubu_state_reset(&st);
        for (size_t t = 0u; t < T; t++) {
            wubu_step_token(m, &st, data[off + t], logits);
            total_nll += logits256_nll(logits, data[off + t + 1u]);
            total_tok++;
            if (state_max_ball_norm2(m, &st) > max_bn2) max_bn2 = state_max_ball_norm2(m, &st);
        }
    }
    wubu_state_free(&st);
    double loss = total_nll / (double)total_tok;
    out->loss = loss;
    out->bpc  = loss / log(2.0);
    out->ppl  = exp(loss);
    out->tokens_evaluated = total_tok;
    out->max_ball_norm2   = max_bn2;
    return 0;
}

/* W2500-2253, 2265, 2269: Sliding-window eval with context warmup + exact scored bytes + p50/p95 latency */
int wubu_eval_sliding_window(const WuBuModel *m,
                             const uint8_t *data,
                             size_t data_len,
                             size_t warmup_len,
                             size_t score_stride,
                             int max_windows,
                             WuBuSlidingEvalStats *out)
{
    if (!m || !data || !out || score_stride == 0u || max_windows <= 0) return -1;
    memset(out, 0, sizeof(*out));
    if (data_len < 2u) return WUBU_EVAL_ERR_TOO_SHORT;

    WuBuState st;
    if (wubu_state_init(&st, &m->cfg) != 0) return -3;
    double *lat_ms = (double *)calloc((size_t)max_windows, sizeof(double));
    if (!lat_ms) { wubu_state_free(&st); return -4; }

    float logits[256];
    double total_nll = 0.0;
    size_t scored = 0u;
    size_t n_win = 0u;
    size_t pos = 0u;

    while (pos + 1u < data_len && (int)n_win < max_windows) {
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);

        size_t w_start = (pos > warmup_len) ? (pos - warmup_len) : 0u;
        size_t s_end   = pos + score_stride;
        if (s_end + 1u > data_len) s_end = data_len - 1u;
        if (s_end <= pos) break;

        wubu_state_reset(&st);
        for (size_t i = w_start; i < s_end; i++) {
            wubu_step_token(m, &st, data[i], logits);
            if (i >= pos) {
                total_nll += logits256_nll(logits, data[i + 1u]);
                scored++;
            }
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double dt = (double)(t1.tv_sec - t0.tv_sec) * 1000.0 +
                    (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
        lat_ms[n_win++] = dt;
        pos = s_end;
    }

    wubu_state_free(&st);
    if (scored == 0u || n_win == 0u) {
        free(lat_ms);
        return WUBU_EVAL_ERR_TOO_SHORT;
    }
    qsort(lat_ms, n_win, sizeof(double), cmp_double_asc);
    size_t i50 = (n_win - 1u) / 2u;
    size_t i95 = ((n_win - 1u) * 95u) / 100u;

    double loss = total_nll / (double)scored;
    out->loss = loss;
    out->bpc  = loss / log(2.0);
    out->ppl  = exp(loss);
    out->scored_bytes = scored;
    out->n_windows    = n_win;
    out->p50_ms       = lat_ms[i50];
    out->p95_ms       = lat_ms[i95];
    free(lat_ms);
    return 0;
}

/* W2500-2270: Batched eval windows through the WuBuComputeHive worker pool */
typedef struct {
    const WuBuModel *m;
    const uint8_t   *data;
    size_t           data_len;
    size_t           T;
    size_t           avail;
    int              n_win;
} HiveEvalCtx;

static void hive_eval_worker(int worker_rank, int active_workers, void *shared_ctx,
                             double *local_grad, size_t n_params,
                             double *local_loss_out, size_t *local_samples_out)
{
    HiveEvalCtx *ctx = (HiveEvalCtx *)shared_ctx;
    (void)local_grad;
    (void)n_params;
    WuBuState st;
    if (wubu_state_init(&st, &ctx->m->cfg) != 0) return;
    float logits[256];
    double sum_nll = 0.0;
    size_t sum_tok = 0u;
    for (int w = worker_rank; w < ctx->n_win; w += active_workers) {
        size_t off = (ctx->n_win == 1)
                         ? 0u
                         : ((size_t)w * (ctx->avail - 1u)) / (size_t)(ctx->n_win - 1);
        wubu_state_reset(&st);
        for (size_t t = 0u; t < ctx->T; t++) {
            wubu_step_token(ctx->m, &st, ctx->data[off + t], logits);
            sum_nll += logits256_nll(logits, ctx->data[off + t + 1u]);
            sum_tok++;
        }
    }
    wubu_state_free(&st);
    *local_loss_out = sum_nll;
    *local_samples_out = sum_tok;
}

int wubu_eval_bytes_hive(const WuBuModel *m,
                         const uint8_t *data,
                         size_t data_len,
                         int max_seqs,
                         int num_workers,
                         WuBuEvalStats *out)
{
    if (!m || !data || !out || max_seqs <= 0) return -1;
    memset(out, 0, sizeof(*out));
    if (data_len < 2u) return WUBU_EVAL_ERR_TOO_SHORT;
    int nw = (num_workers > 0) ? num_workers : 1;
    size_t T = (size_t)m->cfg.ctx_len;
    if (T >= data_len) T = data_len - 1u;
    size_t avail = data_len - T;
    int n_win = (int)(avail / T);
    if (n_win < 1) n_win = 1;
    if (n_win > max_seqs) n_win = max_seqs;
    if (nw > n_win) nw = n_win;

    WuBuComputeHive hive;
    if (wubu_compute_hive_init(&hive, nw, 1u) != 0) return -3;
    HiveEvalCtx ctx = { m, data, data_len, T, avail, n_win };
    double avg_loss = 0.0;
    int rc = wubu_compute_hive_step(&hive, hive_eval_worker, &ctx, &avg_loss);
    size_t tok = hive.last_samples;
    wubu_compute_hive_destroy(&hive);
    if (rc != 0 || tok == 0u) return -4;

    out->loss = avg_loss;
    out->bpc  = avg_loss / log(2.0);
    out->ppl  = exp(avg_loss);
    out->tokens_evaluated = tok;
    return 0;
}

/* W2500-2274: Cross-check seq_logits final row against forward-backward loss */
int wubu_verify_logits_loss_parity(const WuBuModel *m,
                                   const uint8_t *tokens,
                                   size_t seq_len,
                                   double *out_logits_loss,
                                   double *out_fb_loss,
                                   double *out_abs_diff)
{
    if (!m || !tokens || seq_len < 2u) return -1;
    double sum_nll = 0.0;
    float logits[256];
    for (size_t t = 1u; t < seq_len; t++) {
        if (wubu_seq_logits(m, tokens, t, (m->cfg.n_loops > 0u ? m->cfg.n_loops : 1u), logits) != 0) return -2;
        sum_nll += logits256_nll(logits, tokens[t]);
    }
    double logits_loss = sum_nll / (double)(seq_len - 1u);
    double max_bn2 = 0.0;
    double fb_loss = seq_forward_backward_impl(m, tokens, seq_len - 1u, effective_loops(&m->cfg), NULL, 0.0, &max_bn2, NULL, NULL, NULL, false, true, 0.0, false, NULL, NULL, NULL, NULL, 1.0f);
    double diff = fabs(logits_loss - fb_loss);
    if (out_logits_loss) *out_logits_loss = logits_loss;
    if (out_fb_loss)     *out_fb_loss = fb_loss;
    if (out_abs_diff)    *out_abs_diff = diff;
    return isfinite(diff) ? 0 : -3;
}

/* W2500-2326: Per-layer / sequence ball containment fraction probe */
int wubu_probe_ball_containment(const WuBuModel *m,
                                const uint8_t *tokens,
                                size_t seq_len,
                                double boundary_eps,
                                WuBuBallContainmentReport *out)
{
    if (!m || !tokens || seq_len == 0u || !out || boundary_eps < 0.0 || boundary_eps >= 1.0) return -1;
    memset(out, 0, sizeof(*out));
    WuBuState st;
    if (wubu_state_init(&st, &m->cfg) != 0) return -2;
    float logits[256];
    double sum_n2 = 0.0;
    double mn = 1e9, mx = 0.0;
    size_t contained = 0u;
    double thresh = 1.0 - boundary_eps;
    for (size_t t = 0u; t < seq_len; t++) {
        wubu_step_token(m, &st, tokens[t], logits);
        double n2 = state_max_ball_norm2(m, &st);
        sum_n2 += n2;
        if (n2 < mn) mn = n2;
        if (n2 > mx) mx = n2;
        if (n2 < thresh) contained++;
    }
    wubu_state_free(&st);
    out->mean_norm2 = sum_n2 / (double)seq_len;
    out->min_norm2  = mn;
    out->max_norm2  = mx;
    out->contained_fraction = (double)contained / (double)seq_len;
    out->positions_checked  = seq_len;
    return 0;
}

/* W2500-2338: Step-token versus seq-logits norm & logit parity check */
int wubu_verify_step_seq_parity(const WuBuModel *m,
                                const uint8_t *tokens,
                                size_t seq_len,
                                double *out_max_logit_diff,
                                double *out_max_norm2_diff)
{
    if (!m || !tokens || seq_len == 0u) return -1;
    WuBuState st;
    if (wubu_state_init(&st, &m->cfg) != 0) return -2;
    float step_logits[256];
    float seq_logits[256];
    double step_max_bn2 = 0.0;
    for (size_t t = 0u; t < seq_len; t++) {
        wubu_step_token(m, &st, tokens[t], step_logits);
        if (state_max_ball_norm2(m, &st) > step_max_bn2) step_max_bn2 = state_max_ball_norm2(m, &st);
    }
    wubu_state_free(&st);
    if (wubu_seq_logits(m, tokens, seq_len, (m->cfg.n_loops > 0u ? m->cfg.n_loops : 1u), seq_logits) != 0) return -3;
    double max_ldiff = 0.0;
    for (int i = 0; i < 256; i++) {
        double d = fabs((double)step_logits[i] - (double)seq_logits[i]);
        if (d > max_ldiff) max_ldiff = d;
    }
    double fb_bn2 = 0.0;
    if (seq_len >= 2u) {
        (void)wubu_seq_forward_backward(m, tokens, seq_len - 1u, NULL, &fb_bn2);
    } else {
        fb_bn2 = step_max_bn2;
    }
    if (out_max_logit_diff) *out_max_logit_diff = max_ldiff;
    if (out_max_norm2_diff) *out_max_norm2_diff = fabs(step_max_bn2 - fb_bn2);
    return 0;
}

/* W2500-2431: Refuse loading a checkpoint whose config mismatches expected_cfg */
int wubu_load_strict_config(WuBuModel *m, const char *path, const WuBuConfig *expected_cfg)
{
    if (!m || !path || !expected_cfg) return -1;
    WuBuModel tmp;
    int rc = wubu_load(&tmp, path);
    if (rc != 0) return rc;
    uint64_t exp_fp = wubu_config_fingerprint(expected_cfg);
    uint64_t got_fp = wubu_config_fingerprint(&tmp.cfg);
    if (exp_fp != got_fp ||
        tmp.cfg.d_model  != expected_cfg->d_model ||
        tmp.cfg.n_layers != expected_cfg->n_layers ||
        tmp.cfg.d_ff     != expected_cfg->d_ff ||
        tmp.cfg.ctx_len  != expected_cfg->ctx_len) {
        wubu_free(&tmp);
        return WUBU_LOAD_ERR_CONFIG_MISMATCH;
    }
    *m = tmp;
    return 0;
}

/* ============================================================================
 * Wave 6B tiny-SLM, byte-patch, MTP, and long-context memory helpers
 * ========================================================================== */

/* W2500-0286: embedding L2-norm telemetry */
void wubu_embedding_norm_stats(const float *emb, size_t vocab, size_t dim,
                               double *out_mean, double *out_max)
{
    double sum = 0.0, mx = 0.0;
    if (emb && vocab > 0u && dim > 0u) {
        for (size_t v = 0; v < vocab; v++) {
            double n2 = 0.0;
            for (size_t j = 0; j < dim; j++) {
                double x = (double)emb[v * dim + j];
                n2 += x * x;
            }
            double n = sqrt(n2);
            sum += n;
            if (n > mx) mx = n;
        }
        sum /= (double)vocab;
    }
    if (out_mean) *out_mean = sum;
    if (out_max)  *out_max  = mx;
}

/* W2500-0287: mean pairwise cosine collapse regularizer + exact gradient */
double wubu_emb_cosine_penalty(const float *emb, size_t n_rows, size_t dim,
                               double *grad_out)
{
    if (!emb || n_rows < 2u || dim == 0u) return 0.0;
    double *norms = (double *)calloc(n_rows, sizeof(double));
    if (!norms) return 0.0;
    if (grad_out) memset(grad_out, 0, n_rows * dim * sizeof(double));

    for (size_t i = 0; i < n_rows; i++) {
        double n2 = 0.0;
        for (size_t j = 0; j < dim; j++) {
            double x = (double)emb[i * dim + j];
            n2 += x * x;
        }
        norms[i] = sqrt(n2) + 1e-12;
    }
    double sum_cos = 0.0;
    size_t pairs = 0u;
    for (size_t i = 0; i < n_rows; i++) {
        for (size_t j = i + 1u; j < n_rows; j++) {
            double dot = 0.0;
            for (size_t k = 0; k < dim; k++)
                dot += (double)emb[i * dim + k] * (double)emb[j * dim + k];
            double cosv = dot / (norms[i] * norms[j]);
            sum_cos += cosv;
            pairs++;
            if (grad_out) {
                double inv_ij = 1.0 / (norms[i] * norms[j]);
                double inv_i2 = 1.0 / (norms[i] * norms[i]);
                double inv_j2 = 1.0 / (norms[j] * norms[j]);
                for (size_t k = 0; k < dim; k++) {
                    double ai = (double)emb[i * dim + k];
                    double bj = (double)emb[j * dim + k];
                    grad_out[i * dim + k] += bj * inv_ij - cosv * ai * inv_i2;
                    grad_out[j * dim + k] += ai * inv_ij - cosv * bj * inv_j2;
                }
            }
        }
    }
    double mean = (pairs > 0u) ? (sum_cos / (double)pairs) : 0.0;
    if (grad_out && pairs > 0u) {
        double scale = 1.0 / (double)pairs;
        for (size_t i = 0; i < n_rows * dim; i++) grad_out[i] *= scale;
    }
    free(norms);
    return mean;
}

/* W2500-0291: fast rational SiLU approximation (piecewise rational sigmoid) */
float wubu_fast_silu_scalar(float g)
{
    return (float)((double)g * wubu_fast_silu_s_d((double)g));
}

/* W2500-0406: AdamW beta2 heuristic for short byte pretraining runs */
double wubu_default_beta2_for_steps(int steps)
{
    return (steps > 0 && steps <= 2000) ? 0.95 : 0.999;
}

/* W2500-0295: deterministic top-k |m| mask per token row (returns kept count) */
size_t wubu_ffn_topk_mask(const float *m, size_t rows, size_t cols, uint32_t k,
                          uint8_t *mask_out)
{
    if (!m || !mask_out || rows == 0u || cols == 0u) return 0u;
    size_t total_kept = 0u;
    for (size_t r = 0; r < rows; r++) {
        uint8_t *mrow = mask_out + r * cols;
        const float *x = m + r * cols;
        memset(mrow, 0, cols);
        if (k == 0u || (size_t)k >= cols) {
            memset(mrow, 1, cols);
            total_kept += cols;
            continue;
        }
        for (uint32_t it = 0; it < k; it++) {
            size_t arg = 0u;
            float best = -1.0f;
            int found = 0;
            for (size_t j = 0; j < cols; j++) {
                if (mrow[j]) continue;
                float a = fabsf(x[j]);
                if (!found || a > best) { best = a; arg = j; found = 1; }
            }
            if (!found) break;
            mrow[arg] = 1u;
            total_kept++;
        }
    }
    return total_kept;
}

/* W2500-1031: numerically safe entropy in bits with epsilon clamp + normalization */
double wubu_entropy_bits_clamped(const float *probs, size_t n)
{
    if (!probs || n == 0u) return 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        double p = (double)probs[i];
        if (p <= 0.0) continue;
        if (p < 1e-9) p = 1e-9;
        sum += p;
    }
    if (sum <= 0.0) return 0.0;
    double h = 0.0;
    for (size_t i = 0; i < n; i++) {
        double p = (double)probs[i];
        if (p <= 0.0) continue;
        if (p < 1e-9) p = 1e-9;
        p /= sum;
        h -= p * log2(p);
    }
    return h;
}

/* W2500-1036: deterministic FNV-1a hash tiebreak for equal entropy candidates */
uint32_t wubu_patch_tiebreak_hash(uint32_t pos, uint32_t seed)
{
    uint64_t h = 14695981039346656037ULL;
    uint32_t words[2] = { pos, seed };
    for (int w = 0; w < 2; w++) {
        uint32_t x = words[w];
        for (int b = 0; b < 4; b++) {
            h ^= (uint64_t)((x >> (b * 8)) & 0xFFu);
            h *= 1099511628211ULL;
        }
    }
    return (uint32_t)(h ^ (h >> 32));
}

/* W2500-1037: hashed trigram conditional-entropy table builder (offline fallback) */
void wubu_trigram_entropy_build(const uint8_t *data, size_t len,
                                float *table, size_t table_size)
{
    if (!table || table_size == 0u) return;
    memset(table, 0, table_size * sizeof(float));
    if (!data || len < 4u) return;
    uint32_t *cnt_tri  = (uint32_t *)calloc(table_size, sizeof(uint32_t));
    uint32_t *cnt_pair = (uint32_t *)calloc(table_size, sizeof(uint32_t));
    double   *acc      = (double *)calloc(table_size, sizeof(double));
    if (!cnt_tri || !cnt_pair || !acc) {
        free(cnt_tri); free(cnt_pair); free(acc);
        return;
    }
    for (size_t t = 2u; t + 1u < len; t++) {
        uint32_t a = data[t - 2u], b = data[t - 1u], c = data[t], nxt = data[t + 1u];
        uint32_t htri = (a * 73856093u) ^ (b * 19349663u) ^ (c * 83492791u);
        uint32_t hpair = htri ^ (nxt * 2654435761u);
        cnt_tri[htri % (uint32_t)table_size]++;
        cnt_pair[hpair % (uint32_t)table_size]++;
    }
    for (size_t t = 2u; t + 1u < len; t++) {
        uint32_t a = data[t - 2u], b = data[t - 1u], c = data[t], nxt = data[t + 1u];
        uint32_t htri = (a * 73856093u) ^ (b * 19349663u) ^ (c * 83492791u);
        uint32_t hpair = htri ^ (nxt * 2654435761u);
        uint32_t cpair = cnt_pair[hpair % (uint32_t)table_size];
        acc[htri % (uint32_t)table_size] += (double)cpair * log2((double)cpair);
    }
    for (size_t i = 0; i < table_size; i++) {
        if (cnt_tri[i] == 0u) { table[i] = 0.0f; continue; }
        double h = log2((double)cnt_tri[i]) - acc[i] / (double)cnt_tri[i];
        if (h < 0.0) h = 0.0;
        table[i] = (float)h;
    }
    free(cnt_tri);
    free(cnt_pair);
    free(acc);
}

/* W2500-1039: no-cross-sequence patch guard — reset the boundary mask at sequence start */
void wubu_patch_reset_boundary_mask(uint8_t *mask, size_t T)
{
    if (!mask || T == 0u) return;
    memset(mask, 0, T);
    mask[0] = 1u;
}

/* W2500-1045: byte-shifted MTP target buffer builder with BOS padding + validity mask */
void wubu_build_mtp_targets(const uint8_t *tokens, size_t T, uint32_t mtp_steps,
                            uint8_t bos, uint8_t *out_targets, uint8_t *out_valid)
{
    if (!tokens || !out_targets || T == 0u) return;
    if (mtp_steps == 0u) mtp_steps = 1u;
    for (uint32_t k = 0; k < mtp_steps; k++) {
        for (size_t t = 0; t < T; t++) {
            size_t idx = t + 1u + (size_t)k;
            int ok = (idx < T);
            out_targets[(size_t)k * T + t] = ok ? tokens[idx] : bos;
            if (out_valid) out_valid[(size_t)k * T + t] = ok ? 1u : 0u;
        }
    }
}

/* W2500-1095: Kaiming-scaled depthwise conv init scale sqrt(2/(K*C)) */
double wubu_kaiming_conv_init_scale(size_t kernel, size_t channels)
{
    if (kernel == 0u || channels == 0u) return 0.0;
    return sqrt(2.0 / ((double)kernel * (double)channels));
}

/* W2500-1142: empirical unigram and bigram conditional entropy floor in bits */
double wubu_byte_entropy_floor(const uint8_t *data, size_t len,
                               double *out_unigram_bits, double *out_bigram_bits)
{
    double uni_h = 0.0, bi_h = 0.0;
    if (data && len > 0u) {
        uint32_t uni[256];
        memset(uni, 0, sizeof(uni));
        for (size_t i = 0; i < len; i++) uni[data[i]]++;
        for (int i = 0; i < 256; i++) {
            if (uni[i] == 0u) continue;
            double p = (double)uni[i] / (double)len;
            uni_h -= p * log2(p);
        }
        if (len > 1u) {
            uint32_t *big = (uint32_t *)calloc(65536u, sizeof(uint32_t));
            uint32_t outcnt[256];
            memset(outcnt, 0, sizeof(outcnt));
            if (big) {
                for (size_t i = 1u; i < len; i++) {
                    big[(size_t)data[i - 1u] * 256u + (size_t)data[i]]++;
                    outcnt[data[i - 1u]]++;
                }
                for (int a = 0; a < 256; a++) {
                    uint32_t ca = outcnt[a];
                    if (ca == 0u) continue;
                    for (int b = 0; b < 256; b++) {
                        uint32_t cab = big[(size_t)a * 256u + (size_t)b];
                        if (cab == 0u) continue;
                        double pab = (double)cab / (double)(len - 1u);
                        double pba = (double)cab / (double)ca;
                        bi_h -= pab * log2(pba);
                    }
                }
                free(big);
            }
        }
    }
    if (out_unigram_bits) *out_unigram_bits = uni_h;
    if (out_bigram_bits)  *out_bigram_bits  = bi_h;
    return bi_h;
}

/* W2500-1264: channel-wise top-k sparse state writing */
void wubu_state_topk_write(const float *u, const float *h_prev, float *h_out,
                           size_t d, size_t k)
{
    if (!u || !h_prev || !h_out || d == 0u) return;
    memcpy(h_out, h_prev, d * sizeof(float));
    if (k == 0u) return;
    if (k >= d) {
        for (size_t i = 0; i < d; i++) h_out[i] = h_prev[i] + u[i];
        return;
    }
    uint8_t *sel = (uint8_t *)calloc(d, 1u);
    if (!sel) return;
    for (size_t it = 0; it < k; it++) {
        size_t arg = 0u;
        float best = -1.0f;
        int found = 0;
        for (size_t j = 0; j < d; j++) {
            if (sel[j]) continue;
            float a = fabsf(u[j]);
            if (!found || a > best) { best = a; arg = j; found = 1; }
        }
        if (!found) break;
        sel[arg] = 1u;
        h_out[arg] = h_prev[arg] + u[arg];
    }
    free(sel);
}

/* W2500-1267: radial boundary reflection for recurrent state */
void wubu_state_boundary_reflect(double c, double *p, size_t d)
{
    if (!p || d == 0u) return;
    double sc = sqrt(c);
    double n = sqrt(wubu_vec_norm_sq(p, d));
    double s = sc * n;
    if (s >= 1.0 - 1e-7) {
        double s_new = 2.0 - s;
        if (s_new < 0.0) s_new = 0.0;
        double scale = (s > 1e-12) ? (s_new / s) : 0.0;
        for (size_t i = 0; i < d; i++) p[i] *= scale;
    }
}

/* W2500-1268: second-order state velocity recurrence */
void wubu_state_velocity_step(double gamma, double *vel, float *h,
                              const float *h_prev, size_t d)
{
    if (!vel || !h || !h_prev || d == 0u) return;
    for (size_t i = 0; i < d; i++) {
        double diff = (double)h[i] - (double)h_prev[i];
        vel[i] = gamma * vel[i] + (1.0 - gamma) * diff;
        h[i] = (float)((double)h[i] + vel[i]);
    }
}

/* W2500-1273: prediction-error surprise score for state writes */
double wubu_delta_surprise_score(const float *logits, uint8_t target, size_t V)
{
    if (!logits || V == 0u || (size_t)target >= V) return 1e9;
    double mx = (double)logits[0];
    for (size_t i = 1u; i < V; i++) if ((double)logits[i] > mx) mx = (double)logits[i];
    double sum = 0.0;
    for (size_t i = 0; i < V; i++) sum += exp((double)logits[i] - mx);
    if (sum <= 0.0) return 1e9;
    double p = exp((double)logits[target] - mx) / sum;
    if (p < 1e-12) p = 1e-12;
    return -log(p);
}

/* W2500-1274: novelty gate from Poincare distance to current state */
bool wubu_delta_novelty_gate(double c, const double *u, const double *h,
                             size_t d, double delta_min)
{
    if (!u || !h || d == 0u) return false;
    double dist = wubu_poincare_dist(c, u, h, d);
    return dist >= delta_min;
}

/* W2500-1275: state trust-region step ratio guard */
double wubu_state_trust_region_scale(double step_norm, double prev_norm, double rho_max)
{
    if (step_norm <= 1e-12) return 1.0;
    if (rho_max <= 0.0) return 1.0;
    double prev = (prev_norm > 1e-8) ? prev_norm : 1e-8;
    double limit = rho_max * prev;
    if (step_norm <= limit) return 1.0;
    return limit / step_norm;
}

/* W2500-1287: state magnitude telemetry */
void wubu_state_magnitude_telemetry(const float *state, size_t n,
                                    double *out_mean_abs, double *out_max_abs)
{
    double sum = 0.0, mx = 0.0;
    if (state && n > 0u) {
        for (size_t i = 0; i < n; i++) {
            double a = fabs((double)state[i]);
            sum += a;
            if (a > mx) mx = a;
        }
        sum /= (double)n;
    }
    if (out_mean_abs) *out_mean_abs = sum;
    if (out_max_abs)  *out_max_abs  = mx;
}

/* W2500-1292: per-head learnable forgetting factor via sigmoid of raw logits */
void wubu_delta_per_head_decay(const float *raw_logits, double *out_decay, size_t n_heads)
{
    if (!raw_logits || !out_decay || n_heads == 0u) return;
    for (size_t h = 0; h < n_heads; h++) {
        double x = (double)raw_logits[h];
        if (x >= 0.0) {
            double e = exp(-x);
            out_decay[h] = 1.0 / (1.0 + e);
        } else {
            double e = exp(x);
            out_decay[h] = e / (1.0 + e);
        }
    }
}

/* Wave 6B public wrappers for activation and RMSNorm unit/FD tests */
void wubu_ffn_act_fwd(uint32_t act, const float *g, const float *up, float *out, size_t n)
{
    if (!g || !up || !out || n == 0u) return;
    if (act == 1u) {
        for (size_t i = 0; i < n; i++) {
            float gv = g[i];
            out[i] = (gv > 0.0f ? gv : 0.0f) * up[i];
        }
    } else if (act == 2u) {
        wubu_geglu_fwd(g, up, out, n);
    } else if (act == 3u) {
        wubu_relu2_fwd(g, up, out, n);
    } else if (act == 4u) {
        wubu_fast_silu_gate_fwd(g, up, out, n);
    } else {
        wubu_swiglu_fwd_simd(g, up, out, n);
    }
}

void wubu_ffn_act_bwd(uint32_t act, const float *g, const float *up,
                      float *df_gate, float *df_up, size_t n)
{
    if (!g || !up || !df_gate || !df_up || n == 0u) return;
    if (act == 1u) {
        for (size_t i = 0; i < n; i++) {
            double dm = (double)df_gate[i];
            double gv = (double)g[i];
            double uv = (double)up[i];
            double rl = (gv > 0.0) ? gv : 0.0;
            double dr = (gv > 0.0) ? 1.0 : 0.0;
            df_up[i]   = (float)(dm * rl);
            df_gate[i] = (float)(dm * uv * dr);
        }
    } else if (act == 2u) {
        wubu_geglu_bwd(g, up, df_gate, df_up, n);
    } else if (act == 3u) {
        wubu_relu2_bwd(g, up, df_gate, df_up, n);
    } else if (act == 4u) {
        wubu_fast_silu_gate_bwd(g, up, df_gate, df_up, n);
    } else {
        wubu_swiglu_bwd_simd(g, up, df_gate, df_up, n);
    }
}

void wubu_rmsnorm_fwd_f32(const float *x, const float *w, float *y, float *rrms_out,
                          size_t T, size_t D)
{
    rmsnorm_fwd(x, w, y, rrms_out, T, D, 0u);
}

void wubu_rmsnorm_bwd_f32(const float *x, const float *w, const float *rrms,
                          const float *dy, float *dx, double *dw, size_t T, size_t D)
{
    rmsnorm_bwd(x, w, rrms, dy, dx, dw, T, D, 0u);
}

void wubu_hyp_rmsnorm_fwd_f32(const float *x, const float *w, float *y,
                              float *rrms_out, size_t T, size_t D,
                              double c, double qmax)
{
    hyp_rmsnorm_fwd(x, w, y, rrms_out, T, D, c, qmax, 0u);
}

void wubu_hyp_rmsnorm_bwd_f32(const float *x, const float *w, const float *dy,
                              float *dx, double *dw, size_t T, size_t D,
                              double c, double qmax, double *dc_acc)
{
    hyp_rmsnorm_bwd(x, w, NULL, dy, dx, dw, T, D, c, qmax, dc_acc, 0u);
}

void wubu_hyp_rope_fwd_f32(float *u, size_t T, size_t H, size_t DH,
                           size_t pos_offset, float rope_base, float ctx_scale,
                           float yarn_scale, uint32_t yarn_orig_ctx,
                           uint32_t fallback_ctx, uint32_t max_ctx,
                           double c, double qmax, int inverse)
{
    hyp_rope_rotate_inplace(u, T, H, DH, pos_offset, rope_base, ctx_scale,
                            yarn_scale, yarn_orig_ctx, fallback_ctx, max_ctx,
                            c, qmax, inverse != 0);
}

void wubu_hyp_rope_bwd_f32(const float *u, float *du, size_t T, size_t H, size_t DH,
                           size_t pos_offset, float rope_base, float ctx_scale,
                           float yarn_scale, uint32_t yarn_orig_ctx,
                           uint32_t fallback_ctx, uint32_t max_ctx,
                           double c, double qmax, double *dc_acc)
{
    hyp_rope_backward_inplace(u, du, T, H, DH, pos_offset, rope_base, ctx_scale,
                              yarn_scale, yarn_orig_ctx, fallback_ctx, max_ctx,
                              c, qmax, dc_acc);
}

/* ============================================================================
 * Wave 6 Lane 4: independent differential / brute-force oracles and a
 * deterministic malformed-input fuzz corpus for the loop, decode and checkpoint
 * paths. These are self-contained (no CLI or test-suite dependency) so the
 * regression gate can call them directly or link them as a library symbol.
 * ========================================================================== */

typedef struct {
    char   buf[256];
    size_t len;
} WuBuSelfTestEmit;

static void wubu_selftest_emit(uint8_t tok, void *ctx)
{
    WuBuSelfTestEmit *out = (WuBuSelfTestEmit *)ctx;
    if (!out) return;
    if (out->len + 1u < sizeof(out->buf)) {
        out->buf[out->len++] = (char)tok;
        out->buf[out->len] = '\0';
    }
}

static double wubu_selftest_rel_err(double got, double ref)
{
    const double denom = fabs(ref) > 1e-12 ? fabs(ref) : 1.0;
    return fabs(got - ref) / denom;
}

static bool wubu_selftest_best_val_oracle(void)
{
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    m.best_val_bpc = 1e9;
    m.best_val_step = 0u;

    if (wubu_update_best_val(NULL, 1.0, 0u)) return false;
    if (wubu_update_best_val(&m, NAN, 0u)) return false;
    if (wubu_update_best_val(&m, -1.0, 0u)) return false;
    if (m.best_val_bpc != 1e9) return false;

    uint64_t step = 1u;
    bool ok = true;
    for (int seed = 0; seed < 3; seed++) {
        m.best_val_bpc = 1e9;
        m.best_val_step = 0u;
        double expect_bpc = 1e9;
        uint64_t expect_step = 0u;
        double prev_best = m.best_val_bpc;
        uint64_t prev_step = m.best_val_step;
        uint64_t s = 0x9E3779B97F4A7C15ULL ^ (uint64_t)(seed + 1) * 0xBF58476D1CE4E5B9ULL;
        for (int i = 0; i < 128; i++) {
            double v = 4.5 + rng_uniform(&s);
            if (i % 11 == 3) v = expect_bpc - 0.125;   /* forced improvement */
            if (i % 17 == 5) v = expect_bpc + 0.5;     /* deliberately worse */
            bool expect_update = (expect_bpc >= 1e9) || (v < expect_bpc - 1e-6);
            bool got = wubu_update_best_val(&m, v, step);
            if (got != expect_update) ok = false;
            if (expect_update) { expect_bpc = v; expect_step = step; }
            if (fabs(m.best_val_bpc - expect_bpc) > 1e-12) ok = false;
            if (m.best_val_step != expect_step) ok = false;
            if (m.best_val_bpc > prev_best + 1e-15) ok = false;  /* 0 regressions */
            if (m.best_val_step < prev_step) ok = false;
            prev_best = m.best_val_bpc;
            prev_step = m.best_val_step;
            step++;
        }
        /* A stale step must never roll back the best checkpoint. */
        double before = m.best_val_bpc;
        uint64_t before_step = m.best_val_step;
        uint64_t stale_step = (before_step > 0u) ? (before_step - 1u) : 0u;
        if (before_step > 0u && wubu_update_best_val(&m, 0.25, stale_step)) ok = false;
        if (m.best_val_bpc != before || m.best_val_step != before_step) ok = false;
    }
    /* A stamped perfect BPC (0.0) is a real best checkpoint and must never
     * be regressed by a worse score at any subsequent step. */
    {
        WuBuModel z;
        memset(&z, 0, sizeof(z));
        z.best_val_bpc = 0.0;
        z.best_val_step = 5u;
        if (wubu_update_best_val(&z, 1.25, 6u)) ok = false;
        if (z.best_val_bpc != 0.0 || z.best_val_step != 5u) ok = false;
        if (wubu_update_best_val(&z, 0.0, 4u)) ok = false;
        if (z.best_val_step != 5u) ok = false;
    }
    return ok;
}

static bool wubu_selftest_loop_oracle(const WuBuConfig *cfg)
{
    WuBuModel m;
    if (wubu_init(&m, cfg, 20261226ULL) != 0) return false;
    const size_t n = m.n_params;
    double *g1 = (double *)calloc(n, sizeof(double));
    double *g2 = (double *)calloc(n, sizeof(double));
    double *g3 = (double *)calloc(n, sizeof(double));
    if (!g1 || !g2 || !g3) {
        free(g1); free(g2); free(g3);
        wubu_free(&m);
        return false;
    }

    uint8_t toks[7] = { 'W', 'u', 'B', 'u', '!', '\n', 0 };
    m.step = 42u;
    m.shuffle_seed = 7u;
    wubu_loop_metric_reset();

    double bn1 = 0.0, bn2 = 0.0;
    double loss1 = wubu_seq_forward_backward_loops(&m, toks, 6u, 2u, g1, &bn1);
    if (!isfinite(loss1) || wubu_loop_metric_count() != 1u) goto fail;

    WuBuLoopMetric first_metric;
    const WuBuLoopMetric *mp = wubu_loop_metric_at(0u);
    if (!mp) goto fail;
    first_metric = *mp;

    double loss2 = wubu_seq_forward_backward_loops(&m, toks, 6u, 2u, g2, &bn2);
    if (!isfinite(loss2) || loss1 != loss2 || bn1 != bn2) goto fail;
    if (memcmp(g1, g2, n * sizeof(double)) != 0) goto fail;
    mp = wubu_loop_metric_at(1u);
    if (!mp) goto fail;
    if (mp->grad_digest != first_metric.grad_digest ||
        mp->grad_norm != first_metric.grad_norm ||
        mp->loss != first_metric.loss ||
        mp->max_ball_norm2 != first_metric.max_ball_norm2 ||
        mp->stream_seed != first_metric.stream_seed ||
        mp->best_val_bpc != first_metric.best_val_bpc ||
        mp->best_val_step != first_metric.best_val_step ||
        mp->n_layers != first_metric.n_layers)
        goto fail;
    for (uint32_t l = 0u; l < mp->n_layers; l++) {
        if (mp->curvature[l] != first_metric.curvature[l]) goto fail;
    }

    /* Scalar oracle differential: force the portable path and compare. */
    WuBuKernelIsa prev_isa = wubu_kernel_forced_isa();
    wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);
    double bn3 = 0.0;
    double loss3 = wubu_seq_forward_backward_loops(&m, toks, 6u, 2u, g3, &bn3);
    wubu_kernel_set_forced_isa(prev_isa);
    if (!isfinite(loss3)) goto fail;
    if (wubu_selftest_rel_err(loss2, loss3) > 1e-4) goto fail;
    if (wubu_selftest_rel_err(bn2, bn3) > 1e-4 && fabs(bn2 - bn3) > 1e-4) goto fail;
    double max_grad_err = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double e = wubu_selftest_rel_err(g2[i], g3[i]);
        if (e > max_grad_err) max_grad_err = e;
    }
    if (max_grad_err > 1e-4) goto fail;

    free(g1); free(g2); free(g3);
    wubu_free(&m);
    return true;

fail:
    free(g1); free(g2); free(g3);
    wubu_free(&m);
    return false;
}

static bool wubu_selftest_simd_oracle(void)
{
    const size_t n = 4096u;
    double *a = (double *)malloc(n * sizeof(double));
    double *b = (double *)malloc(n * sizeof(double));
    double *out = (double *)malloc(n * sizeof(double));
    if (!a || !b || !out) {
        free(a); free(b); free(out);
        return false;
    }
    bool ok = true;
    WuBuKernelIsa prev_isa = wubu_kernel_forced_isa();
    for (int seed = 0; seed < 3 && ok; seed++) {
        uint64_t s = 0x1234567890ABCDEFULL ^ (uint64_t)(seed + 1) * 0x94D049BB133111EBULL;
        for (size_t i = 0u; i < n; i++) {
            a[i] = rng_uniform(&s) * 2.0 - 1.0;
            b[i] = rng_uniform(&s) * 2.0 - 1.0;
        }
        double ref_n2 = 0.0, ref_n2b = 0.0, ref_dot = 0.0;
        for (size_t i = 0u; i < n; i++) {
            ref_n2  += a[i] * a[i];
            ref_n2b += b[i] * b[i];
            ref_dot += a[i] * b[i];
        }

        wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);
        double n2_scalar = wubu_vec_norm2_d(a, n);
        double dot_scalar = wubu_vec_dot_d(a, b, n);
        wubu_vec_lin_d(out, a, b, 0.75, -0.25, n);
        double lin_err_scalar = 0.0;
        for (size_t i = 0u; i < n; i++) {
            double ref = 0.75 * a[i] - 0.25 * b[i];
            double e = fabs(out[i] - ref) / (fabs(ref) + 1.0);
            if (e > lin_err_scalar) lin_err_scalar = e;
        }
        if (wubu_selftest_rel_err(n2_scalar, ref_n2) > 1e-12 ||
            wubu_selftest_rel_err(dot_scalar, ref_dot) > 1e-12 ||
            lin_err_scalar > 1e-12)
            ok = false;

        wubu_kernel_set_forced_isa(prev_isa);
        double n2_disp = wubu_vec_norm2_d(a, n);
        double dot_disp = wubu_vec_dot_d(a, b, n);
        double uu = 0.0, vv = 0.0, uv = 0.0;
        wubu_vec_dot3_d(a, b, &uu, &vv, &uv, n);
        if (wubu_selftest_rel_err(n2_disp, n2_scalar) > 1e-10 ||
            wubu_selftest_rel_err(dot_disp, dot_scalar) > 1e-10 ||
            wubu_selftest_rel_err(uu, ref_n2) > 1e-10 ||
            wubu_selftest_rel_err(uv, ref_dot) > 1e-10 ||
            wubu_selftest_rel_err(vv, ref_n2b) > 1e-10)
            ok = false;
    }
    wubu_kernel_set_forced_isa(prev_isa);
    free(a); free(b); free(out);
    return ok;
}

static bool wubu_selftest_decode_oracle(const WuBuConfig *cfg)
{
    WuBuModel m;
    if (wubu_init(&m, cfg, 4242ULL) != 0) return false;
    bool ok = true;
    char g1[64], g2[64], g3[64], gs[64];
    memset(g1, 0, sizeof(g1));
    memset(g2, 0, sizeof(g2));
    memset(g3, 0, sizeof(g3));
    memset(gs, 0, sizeof(gs));

    int rc1 = wubu_generate(&m, "Wu", 12, 0.0, 1.0, 7ULL, g1, sizeof(g1), NULL);
    int rc2 = wubu_generate(&m, "Wu", 12, 0.0, 1.0, 7ULL, g2, sizeof(g2), NULL);
    int rc3 = wubu_generate_speculative(&m, "Wu", 12, g3, sizeof(g3), NULL, NULL);
    if (rc1 != 0 || rc2 != 0 || rc3 != 0) ok = false;
    if (strcmp(g1, g2) != 0) ok = false;       /* deterministic replay */
    if (strcmp(g1, g3) != 0) ok = false;       /* speculative == greedy generate */

    /* Streaming must emit exactly the suffix produced by wubu_generate. */
    WuBuSelfTestEmit em;
    memset(&em, 0, sizeof(em));
    uint32_t gen = 0u;
    int rcs = wubu_generate_stream(&m, "Wu", 12, 0.0, 1.0, 7ULL,
                                   wubu_selftest_emit, &em, &gen, NULL);
    const char *suffix = g1 + 2; /* skip prompt "Wu" */
    if (rcs != 0 || strcmp(em.buf, suffix) != 0 || gen == 0u) ok = false;

    /* Stochastic stream/greedy seed parity across identical seeds. */
    char s1[64], s2[64];
    memset(s1, 0, sizeof(s1));
    memset(s2, 0, sizeof(s2));
    if (wubu_generate(&m, "Wu", 12, 0.8, 0.9, 99ULL, s1, sizeof(s1), NULL) != 0) ok = false;
    if (wubu_generate(&m, "Wu", 12, 0.8, 0.9, 99ULL, s2, sizeof(s2), NULL) != 0) ok = false;
    if (strcmp(s1, s2) != 0) ok = false;

    /* Cancellation token contract. */
    WuBuDecodeMachine dm;
    if (wubu_decode_begin(&dm, &m, "Wu", 7ULL, 0x53545245414D4745ULL) != 0) {
        ok = false;
    } else {
        uint8_t tok = 0u;
        wubu_decode_cancel(&dm);
        if (wubu_decode_next(&dm, 0.0, 1.0, &tok) != -4) ok = false;
        wubu_decode_end(&dm);
    }
    sig_atomic_t saved_stop = g_wubu_stop_requested;
    g_wubu_stop_requested = 1;
    if (wubu_generate(&m, "Wu", 4, 0.0, 1.0, 1ULL, gs, sizeof(gs), NULL) != -4) ok = false;
    g_wubu_stop_requested = saved_stop;

    wubu_free(&m);
    return ok;
}

static bool wubu_selftest_checkpoint_oracle(const WuBuConfig *cfg)
{
    WuBuModel m;
    if (wubu_init(&m, cfg, 31337ULL) != 0) return false;
    m.step = 123u;
    m.best_val_bpc = 2.5;
    m.best_val_step = 77u;

    char path[256], path_mm[256];
    snprintf(path, sizeof(path), "/tmp/wubu_model_selftest_%ld_a.wubu", (long)getpid());
    snprintf(path_mm, sizeof(path_mm), "/tmp/wubu_model_selftest_%ld_b.wubu", (long)getpid());
    bool ok = true;
    if (wubu_save(&m, path, false) != 0) ok = false;
    if (ok) {
        WuBuModel m2, m3, m4;
        memset(&m2, 0, sizeof(m2));
        memset(&m3, 0, sizeof(m3));
        memset(&m4, 0, sizeof(m4));
        if (wubu_load(&m2, path) != 0) ok = false;
        if (ok) {
            if (memcmp(m.params, m2.params, m.n_params * sizeof(float)) != 0) ok = false;
            if (m2.best_val_bpc != m.best_val_bpc || m2.best_val_step != m.best_val_step) ok = false;
        }
        if (ok && wubu_load_mmap(&m3, path) != 0) ok = false;
        if (ok && memcmp(m.params, m3.params, m.n_params * sizeof(float)) != 0) ok = false;
        if (ok && wubu_load_with_config(&m4, path, cfg) != 0) ok = false;
        if (ok && memcmp(m.params, m4.params, m.n_params * sizeof(float)) != 0) ok = false;
        if (m2.params) wubu_free(&m2);
        if (m3.params) wubu_free(&m3);
        if (m4.params) wubu_free(&m4);
    }

    /* Tamper with the CRC-verified section table and the tensor stream. */
    if (ok) {
        FILE *fp = fopen(path, "rb");
        if (!fp) {
            ok = false;
        } else {
            if (fseek(fp, 0, SEEK_END) != 0) ok = false;
            long fsz = ftell(fp);
            if (fsz < (long)sizeof(WuBuCheckpointSectionTable)) ok = false;
            rewind(fp);
            uint8_t *buf = (fsz > 0) ? (uint8_t *)malloc((size_t)fsz) : NULL;
            if (!buf) ok = false;
            else {
                if (fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) ok = false;
                fclose(fp);
                fp = NULL;
                FILE *out = fopen(path_mm, "wb");
                if (!out) {
                    ok = false;
                } else {
                    if (fwrite(buf, 1, (size_t)fsz, out) != (size_t)fsz) ok = false;
                    fclose(out);
                }
                if (ok) {
                    buf[fsz - 1] ^= 0x5Au;
                    out = fopen(path_mm, "wb");
                    if (!out) {
                        ok = false;
                    } else {
                        if (fwrite(buf, 1, (size_t)fsz, out) != (size_t)fsz) ok = false;
                        fclose(out);
                    }
                }
                if (ok) {
                    WuBuModel tm;
                    memset(&tm, 0, sizeof(tm));
                    int trc = wubu_load(&tm, path_mm);
                    if (trc >= 0) ok = false;
                    if (tm.params) wubu_free(&tm);
                }
                free(buf);
            }
        }
        if (fp) fclose(fp);
    }

    remove(path);
    remove(path_mm);
    wubu_free(&m);
    return ok;
}

static bool wubu_selftest_fuzz_corpus(const WuBuConfig *cfg)
{
    WuBuModel m;
    if (wubu_init(&m, cfg, 555ULL) != 0) return false;
    uint8_t toks[5] = { 'f', 'u', 'z', 'z', '!' };
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    if (!grad) { wubu_free(&m); return false; }
    bool ok = true;

    if (wubu_seq_forward_backward_loops(NULL, toks, 4u, 1u, grad, NULL) != -1.0) ok = false;
    if (wubu_seq_forward_backward_loops(&m, NULL, 4u, 1u, grad, NULL) != -1.0) ok = false;
    if (wubu_seq_forward_backward_loops(&m, toks, 0u, 1u, grad, NULL) != -1.0) ok = false;
    if (wubu_seq_forward_backward_loops(&m, toks, 4u, 0u, grad, NULL) != -1.0) ok = false;
    if (wubu_seq_forward_backward_loops(&m, toks, 4u, WUBU_MODEL_MAX_LOOPS + 1u, grad, NULL) != -1.0) ok = false;
    if (wubu_seq_logits(&m, toks, 4u, WUBU_MODEL_MAX_LOOPS + 1u, m.params) > 0) ok = false;
    if (wubu_seq_logits(NULL, toks, 4u, 1u, m.params) > 0) ok = false;

    char out[16];
    memset(out, 0, sizeof(out));
    if (wubu_generate(&m, NULL, 4, 0.0, 1.0, 1ULL, out, sizeof(out), NULL) != -1) ok = false;
    if (wubu_generate(&m, "x", 4, 0.0, 1.0, 1ULL, NULL, sizeof(out), NULL) != -1) ok = false;
    if (wubu_generate(&m, "x", 4, 0.0, 1.0, 1ULL, out, 0u, NULL) != -1) ok = false;
    if (wubu_generate(&m, "x", -1, 0.0, 1.0, 1ULL, out, sizeof(out), NULL) != -1) ok = false;
    if (wubu_generate(&m, "x", 4, NAN, 1.0, 1ULL, out, sizeof(out), NULL) >= 0) ok = false;
    if (wubu_generate_speculative(&m, NULL, 4, out, sizeof(out), NULL, NULL) != -1) ok = false;
    if (wubu_generate_stream(&m, NULL, 4u, 0.0, 1.0, 1ULL, NULL, NULL, NULL, NULL) != -1) ok = false;
    if (wubu_generate(&m, "x", 4, 0.0, NAN, 1ULL, out, sizeof(out), NULL) != -2) ok = false;
    if (wubu_generate(&m, "x", INT_MAX, 0.0, 1.0, 1ULL, out, sizeof(out), NULL) != -5) ok = false;
    if (wubu_generate_stream(&m, "x", (uint32_t)INT_MAX, 0.0, 1.0, 1ULL, NULL, NULL, NULL, NULL) != -5) ok = false;
    if (wubu_save(NULL, "/tmp/wubu_model_fuzz_none.wubu", false) != -1) ok = false;
    if (wubu_save(&m, NULL, false) != -1) ok = false;
    if (wubu_save(&m, "", false) != -1) ok = false;

    /* Malformed checkpoint corpus: empty, short header, bad magic, truncated. */
    char bad_a[256], bad_b[256], bad_c[256];
    snprintf(bad_a, sizeof(bad_a), "/tmp/wubu_model_fuzz_%ld_a.wubu", (long)getpid());
    snprintf(bad_b, sizeof(bad_b), "/tmp/wubu_model_fuzz_%ld_b.wubu", (long)getpid());
    snprintf(bad_c, sizeof(bad_c), "/tmp/wubu_model_fuzz_%ld_c.wubu", (long)getpid());
    FILE *fp = fopen(bad_a, "wb");
    if (!fp) ok = false;
    else { fclose(fp); }
    WuBuModel tm;
    memset(&tm, 0, sizeof(tm));
    if (wubu_load(&tm, bad_a) == 0) ok = false;
    if (tm.params) wubu_free(&tm);
    memset(&tm, 0, sizeof(tm));
    if (wubu_load_mmap(&tm, bad_a) == 0) ok = false;
    if (tm.params) wubu_free(&tm);
    if (wubu_load_mmap(NULL, bad_a) == 0) ok = false;

    fp = fopen(bad_b, "wb");
    if (!fp) ok = false;
    else {
        uint8_t junk[64];
        memset(junk, 0xAB, sizeof(junk));
        if (fwrite(junk, 1, sizeof(junk), fp) != sizeof(junk)) ok = false;
        fclose(fp);
    }
    memset(&tm, 0, sizeof(tm));
    if (wubu_load(&tm, bad_b) == 0) ok = false;
    if (tm.params) wubu_free(&tm);
    memset(&tm, 0, sizeof(tm));
    if (wubu_load_with_config(&tm, bad_b, cfg) == 0) ok = false;
    if (tm.params) wubu_free(&tm);

    /* Truncated valid checkpoint: header/section intact but tensor stream cut. */
    if (wubu_save(&m, bad_c, false) != 0) {
        ok = false;
    } else {
        FILE *src = fopen(bad_c, "rb");
        if (!src) ok = false;
        else {
            uint8_t head[sizeof(WuBuSelfDescHeader) + 64u];
            size_t got = fread(head, 1, sizeof(head), src);
            fclose(src);
            FILE *dst = fopen(bad_b, "wb");
            if (!dst) ok = false;
            else {
                if (fwrite(head, 1, got, dst) != got) ok = false;
                fclose(dst);
            }
        }
        if (ok) {
            memset(&tm, 0, sizeof(tm));
            if (wubu_load(&tm, bad_b) == 0) ok = false;
            if (tm.params) wubu_free(&tm);
            memset(&tm, 0, sizeof(tm));
            if (wubu_load_mmap(&tm, bad_b) == 0) ok = false;
            if (tm.params) wubu_free(&tm);
        }
    }
    if (wubu_load(NULL, "/nonexistent/wubu.ckpt") == 0) ok = false;
    remove(bad_a);
    remove(bad_b);
    remove(bad_c);

    free(grad);
    wubu_free(&m);
    return ok;
}

/* Wave 05 lane 4: explicit boundary, extreme-scale and multi-seed differential
 * coverage for the model gap cluster (GAP-0091/0092/0093/0094, GAP-0181/0182,
 * GAP-0581/0582, GAP-0871/0872). These run on demand from the oracle self-test
 * and never touch production state. */
static bool wubu_selftest_boundary_corpus(const WuBuConfig *cfg)
{
    WuBuConfig c = *cfg;
    c.max_gen = 8u;
    WuBuModel m;
    if (wubu_init(&m, &c, 0x51B0ULL) != 0) return false;
    const size_t V = (size_t)m.cfg.vocab_size;
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    float *logits = (float *)calloc(V, sizeof(float));
    bool ok = (grad != NULL && logits != NULL);
    if (!ok) {
        free(grad); free(logits);
        wubu_free(&m);
        return false;
    }
    uint8_t toks[65];
    for (size_t i = 0u; i < sizeof(toks); i++) toks[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);

    if (wubu_seq_forward_backward(NULL, toks, 4u, grad, NULL) != -1.0) ok = false;
    if (wubu_seq_forward_backward(&m, NULL, 4u, grad, NULL) != -1.0) ok = false;
    if (wubu_seq_forward_backward(&m, toks, 0u, grad, NULL) != -1.0) ok = false;
    if (wubu_seq_forward_backward_loops(&m, toks, 0u, 1u, grad, NULL) != -1.0) ok = false;
    if (wubu_seq_logits(&m, toks, 0u, 1u, logits) != -1) ok = false;
    if (wubu_seq_forward_backward(&m, toks, (size_t)SIZE_MAX, grad, NULL) != -1.0) ok = false;
    if (wubu_seq_forward_backward_loops(&m, toks, 4u, WUBU_MODEL_MAX_LOOPS + 1u, grad, NULL) != -1.0) ok = false;
    if (wubu_seq_logits(&m, toks, 4u, WUBU_MODEL_MAX_LOOPS + 1u, logits) != -1) ok = false;

    const size_t lens[] = { 1u, 2u, 3u, 5u, 7u, 13u, 17u, 31u, 64u };
    for (size_t li = 0u; ok && li < sizeof(lens) / sizeof(lens[0]); li++) {
        const size_t L = lens[li];
        if (L > (size_t)m.cfg.ctx_len) continue;
        double bn2 = 0.0;
        double loss = wubu_seq_forward_backward(&m, toks, L, grad, &bn2);
        if (!isfinite(loss) || loss < 0.0 || !isfinite(bn2) || bn2 >= 1.0) ok = false;
        if (ok && !wubu_double_span_finite(grad, m.n_params)) ok = false;
        bn2 = 0.0;
        double lloss = wubu_seq_forward_backward_loops(&m, toks, L, 2u, grad, &bn2);
        if (!isfinite(lloss) || lloss < 0.0 || !isfinite(bn2) || bn2 >= 1.0) ok = false;
        int lrc = wubu_seq_logits(&m, toks, L, 2u, logits);
        if (lrc != 0 || !wubu_float_span_finite(logits, V)) ok = false;
    }

    char buf[32];
    memset(buf, 0, sizeof(buf));
    uint32_t gen = 0u;
    if (wubu_generate(&m, "", 0, 0.7, 0.9, 5ULL, buf, sizeof(buf), NULL) != 0) ok = false;
    if (wubu_generate(&m, "A", 1, 0.7, 0.9, 5ULL, buf, sizeof(buf), NULL) != 0) ok = false;
    if (wubu_generate(&m, "A", 9, 0.7, 0.9, 5ULL, buf, sizeof(buf), NULL) != -5) ok = false;
    if (wubu_generate(&m, "A", 4, NAN, 0.9, 5ULL, buf, sizeof(buf), NULL) != -2) ok = false;
    if (wubu_generate(&m, "A", 4, 0.7, INFINITY, 5ULL, buf, sizeof(buf), NULL) != -2) ok = false;
    if (wubu_generate_stream(&m, "", 0u, 0.7, 0.9, 5ULL, NULL, NULL, &gen, NULL) != 0 || gen != 0u) ok = false;
    if (wubu_generate_stream(&m, "A", 9u, 0.7, 0.9, 5ULL, NULL, NULL, &gen, NULL) != -5) ok = false;
    if (wubu_generate_stream(&m, "A", 4u, 0.7, INFINITY, 5ULL, NULL, NULL, &gen, NULL) != -2) ok = false;
    if (wubu_generate_speculative(&m, "A", 1, buf, sizeof(buf), NULL, NULL) != 0) ok = false;
    if (wubu_generate_speculative(&m, "A", 9, buf, sizeof(buf), NULL, NULL) != -5) ok = false;

    free(grad);
    free(logits);
    wubu_free(&m);
    return ok;
}

static bool wubu_selftest_extreme_guards(const WuBuConfig *cfg)
{
    WuBuModel m;
    if (wubu_init(&m, cfg, 0xE7E7ULL) != 0) return false;
    const size_t V = (size_t)m.cfg.vocab_size;
    uint8_t toks[8] = { 'e', 'x', 't', 'r', 'e', 'm', 'e', '!' };
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    float *logits = (float *)calloc(V, sizeof(float));
    float *saved = (float *)malloc(m.n_params * sizeof(float));
    bool ok = (grad != NULL && logits != NULL && saved != NULL);
    if (ok) memcpy(saved, m.params, m.n_params * sizeof(float));

    for (int trial = 0; ok && trial < 64; trial++) {
        memcpy(m.params, saved, m.n_params * sizeof(float));
        uint64_t rng = 0xE7E7E7E7ULL ^ ((uint64_t)(trial + 1) * 0x9E3779B97F4A7C15ULL);
        for (size_t i = 0u; i < m.n_params; i++) {
            if (rng_uniform(&rng) >= 0.02) continue;
            const unsigned pick = (unsigned)(rng_next(&rng) % 6u);
            const double s = (pick == 0u) ? 1e30 : (pick == 1u) ? -1e30 :
                             (pick == 2u) ? 1e-30 : (pick == 3u) ? 1e6 :
                             (pick == 4u) ? -1e6 : 1e-6;
            m.params[i] = (float)s;
        }
        double bn2 = 0.0;
        double loss = wubu_seq_forward_backward(&m, toks, 4u, grad, &bn2);
        if (!isfinite(loss)) ok = false;
        if (ok && loss >= 0.0) {
            if (!isfinite(bn2) || bn2 >= 1.0 || !wubu_double_span_finite(grad, m.n_params)) ok = false;
        }
        if (ok) {
            bn2 = 0.0;
            double lloss = wubu_seq_forward_backward_loops(&m, toks, 4u, 2u, grad, &bn2);
            if (!isfinite(lloss)) ok = false;
            if (ok && lloss >= 0.0 && (!isfinite(bn2) || bn2 >= 1.0)) ok = false;
        }
        if (ok) {
            int rc = wubu_seq_logits(&m, toks, 4u, 2u, logits);
            if (rc > 0) ok = false;
            if (rc == 0 && !wubu_float_span_finite(logits, V)) ok = false;
        }
    }
    if (ok) memcpy(m.params, saved, m.n_params * sizeof(float));

    /* 10,000 adversarial logit vectors: NaN/Inf, all-masked, scale extremes. */
    uint64_t rng = 0xA5A5A5A5A5A5A5A5ULL;
    for (int t = 0; ok && t < 10000; t++) {
        const int mode = t % 9;
        for (size_t v = 0u; v < V; v++) {
            const double r = rng_uniform(&rng);
            float val;
            switch (mode) {
            case 0: val = NAN; break;
            case 1: val = INFINITY; break;
            case 2: val = -INFINITY; break;
            case 4: val = (float)((r * 2.0 - 1.0) * 1e30); break;
            case 5: val = (float)((r * 2.0 - 1.0) * 1e-30); break;
            case 6: val = 0.0f; break;
            case 8: val = (v == 0u) ? 0.0f : NAN; break;
            default: val = (float)(r * 2.0 - 1.0); break;
            }
            logits[v] = val;
        }
        const double temp = (t % 5 == 0) ? 0.0 : ((t % 7 == 0) ? 1e-30 : 0.1 + rng_uniform(&rng));
        const double top_p = (t % 11 == 0) ? 0.0 : 1.0;
        uint8_t tok = 255u;
        int rc = sample_logits(logits, V, temp, top_p, &rng, &tok);
        if (rc != 0 || (size_t)tok >= V) ok = false;
    }

    free(grad);
    free(logits);
    free(saved);
    wubu_free(&m);
    return ok;
}

static bool wubu_selftest_multi_seed_diff(const WuBuConfig *cfg)
{
    WuBuModel m;
    if (wubu_init(&m, cfg, 0x5EEDULL) != 0) return false;
    const size_t n = m.n_params;
    const size_t V = (size_t)m.cfg.vocab_size;
    double *ga = (double *)calloc(n, sizeof(double));
    double *gb = (double *)calloc(n, sizeof(double));
    float *la = (float *)calloc(V, sizeof(float));
    float *lb = (float *)calloc(V, sizeof(float));
    bool ok = (ga && gb && la && lb);
    WuBuKernelIsa prev_isa = wubu_kernel_forced_isa();

    for (int seed = 0; ok && seed < 3; seed++) {
        uint8_t toks[10];
        const size_t L = (size_t)(1 + seed * 3);
        uint64_t rng = 0xD1FFULL ^ ((uint64_t)(seed + 1) * 0xBF58476D1CE4E5B9ULL);
        for (size_t i = 0u; i < sizeof(toks); i++) toks[i] = (uint8_t)(rng_next(&rng) & 0xFFu);

        double bn_a = 0.0, bn_b = 0.0;
        double loss_a = wubu_seq_forward_backward(&m, toks, L, ga, &bn_a);
        wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);
        double loss_b = wubu_seq_forward_backward(&m, toks, L, gb, &bn_b);
        wubu_kernel_set_forced_isa(prev_isa);
        if (!isfinite(loss_a) || !isfinite(loss_b) ||
            wubu_selftest_rel_err(loss_a, loss_b) > 1e-4 ||
            wubu_selftest_rel_err(bn_a, bn_b) > 1e-4)
            ok = false;
        double max_grad = 0.0;
        for (size_t i = 0u; ok && i < n; i++) {
            double e = wubu_selftest_rel_err(ga[i], gb[i]);
            if (e > max_grad) max_grad = e;
        }
        if (max_grad > 1e-4) ok = false;

        int rca = wubu_seq_logits(&m, toks, L, 2u, la);
        wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);
        int rcb = wubu_seq_logits(&m, toks, L, 2u, lb);
        wubu_kernel_set_forced_isa(prev_isa);
        if (rca != 0 || rcb != 0) ok = false;
        int arg_a = 0, arg_b = 0;
        for (size_t v = 0u; ok && v < V; v++) {
            if (wubu_selftest_rel_err(la[v], lb[v]) > 1e-4) ok = false;
            if (la[v] > la[arg_a]) arg_a = (int)v;
            if (lb[v] > lb[arg_b]) arg_b = (int)v;
        }
        if (arg_a != arg_b) ok = false;

        double lbn_a = 0.0, lbn_b = 0.0;
        double ll_a = wubu_seq_forward_backward_loops(&m, toks, L, 2u, ga, &lbn_a);
        wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);
        double ll_b = wubu_seq_forward_backward_loops(&m, toks, L, 2u, gb, &lbn_b);
        wubu_kernel_set_forced_isa(prev_isa);
        if (!isfinite(ll_a) || !isfinite(ll_b) ||
            wubu_selftest_rel_err(ll_a, ll_b) > 1e-4 ||
            wubu_selftest_rel_err(lbn_a, lbn_b) > 1e-4)
            ok = false;
        max_grad = 0.0;
        for (size_t i = 0u; ok && i < n; i++) {
            double e = wubu_selftest_rel_err(ga[i], gb[i]);
            if (e > max_grad) max_grad = e;
        }
        if (max_grad > 1e-4) ok = false;
    }
    wubu_kernel_set_forced_isa(prev_isa);

    free(ga); free(gb); free(la); free(lb);
    wubu_free(&m);
    return ok;
}

static bool wubu_selftest_replay_100(const WuBuConfig *cfg)
{
    WuBuModel m;
    if (wubu_init(&m, cfg, 0x1005ULL) != 0) return false;
    double *g0 = (double *)calloc(m.n_params, sizeof(double));
    double *g1 = (double *)calloc(m.n_params, sizeof(double));
    bool ok = (g0 != NULL && g1 != NULL);
    uint8_t toks[10] = { 'r', 'e', 'p', 'l', 'a', 'y', '0', '1', '\n', 0 };
    double bn0 = 0.0;
    wubu_loop_metric_reset();
    double loss0 = ok ? wubu_seq_forward_backward_loops(&m, toks, sizeof(toks) - 1u, 2u, g0, &bn0) : -1.0;
    if (!isfinite(loss0) || loss0 < 0.0) ok = false;
    WuBuLoopMetric base;
    memset(&base, 0, sizeof(base));
    const WuBuLoopMetric *m0 = wubu_loop_metric_at(0u);
    if (!m0) ok = false;
    else base = *m0;
    for (int step = 1; ok && step < 100; step++) {
        memset(g1, 0, m.n_params * sizeof(double));
        double bn = 0.0;
        double loss = wubu_seq_forward_backward_loops(&m, toks, sizeof(toks) - 1u, 2u, g1, &bn);
        if (!isfinite(loss) || loss != loss0 || bn != bn0) ok = false;
        if (ok && memcmp(g0, g1, m.n_params * sizeof(double)) != 0) ok = false;
        const WuBuLoopMetric *mp = wubu_loop_metric_at((size_t)step);
        if (!mp) { ok = false; break; }
        if (mp->grad_digest != base.grad_digest || mp->grad_norm != base.grad_norm ||
            mp->loss != base.loss || mp->max_ball_norm2 != base.max_ball_norm2 ||
            mp->stream_seed != base.stream_seed ||
            mp->best_val_bpc != base.best_val_bpc ||
            mp->best_val_step != base.best_val_step ||
            mp->n_layers != base.n_layers) ok = false;
        for (uint32_t l = 0u; ok && l < base.n_layers; l++) {
            if (mp->curvature[l] != base.curvature[l]) ok = false;
        }
    }
    free(g0); free(g1);
    wubu_free(&m);
    return ok;
}

/* Wave 16 lane 1 oracle: SIMD argmax, 64-byte aligned block copy, slicing-by-4
 * CRC32C, fp16 codec + arena/batch decode, and int8 compact logit encoding. */
static bool wubu_selftest_wave16_oracle(const WuBuConfig *cfg)
{
    WuBuModel m;
    if (wubu_init(&m, cfg, 20261229ULL) != 0) return false;
    bool ok = true;
    uint64_t s = 0x5755425557415645ULL;

    float row[WUBU_MODEL_MAX_VOCAB];
    for (int t = 0; t < 8 && ok; t++) {
        size_t n = (size_t)(17 + t * 31);
        if (n > (size_t)m.cfg.vocab_size) n = (size_t)m.cfg.vocab_size;
        for (size_t i = 0u; i < n; i++) row[i] = (float)(rng_uniform(&s) * 4.0 - 2.0);
        if (wubu_logit_argmax(row, n) != wubu_logit_argmax_scalar(row, n)) ok = false;
    }

    enum { ORACLE_SCRATCH_BYTES = 512 };
    uint8_t src[ORACLE_SCRATCH_BYTES], dst[ORACLE_SCRATCH_BYTES],
            ref[ORACLE_SCRATCH_BYTES];
    for (size_t i = 0u; i < sizeof(src); i++) src[i] = (uint8_t)(i * 37u + 11u);
    memset(dst, 0, sizeof(dst));
    memcpy(ref, src, sizeof(src));
    wubu_block_copy_aligned(dst, src, sizeof(src));
    if (memcmp(dst, ref, sizeof(dst)) != 0) ok = false;

    uint32_t got_crc = wubu_crc32c(src, sizeof(src));
    uint32_t ref_crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < sizeof(src); i++) {
        ref_crc ^= src[i];
        for (int b = 0; b < 8; b++)
            ref_crc = (ref_crc & 1u) ? (0x82F63B78u ^ (ref_crc >> 1)) : (ref_crc >> 1);
    }
    ref_crc = ~ref_crc;
    if (got_crc != ref_crc) ok = false;

    for (int i = 0; i < 64; i++) {
        float v = (float)((rng_uniform(&s) * 2.0 - 1.0) * 8.0);
        uint16_t h = wubu_f32_to_fp16(v);
        float r = wubu_fp16_to_f32(h);
        if (!isfinite(r) || fabs((double)r - (double)v) > 0.05) { ok = false; break; }
    }

    WuBuDecodeArena arena;
    memset(&arena, 0, sizeof(arena));
    if (ok && wubu_decode_arena_init(&arena, m.cfg.vocab_size,
                                     wubu_decode_kv_elems(&m.cfg), true) != 0) {
        ok = false;
    } else if (ok) {
        WuBuDecodeMachine dm;
        if (wubu_decode_begin_arena(&dm, &m, "Wu", 11ULL, 0x575741564531364CULL, &arena) != 0) {
            ok = false;
        } else {
            uint8_t tok = 0u;
            if (wubu_decode_next(&dm, 0.0, 1.0, &tok) != 0) ok = false;
            if (dm.fp16_fallback) ok = false;
            wubu_decode_end(&dm);
        }
    }
    wubu_decode_arena_free(&arena);

    WuBuDecodeArena ba;
    memset(&ba, 0, sizeof(ba));
    if (ok && wubu_decode_arena_init(&ba, m.cfg.vocab_size, 0u, false) != 0) {
        ok = false;
    } else if (ok) {
        WuBuDecodeMachine dms[4];
        WuBuDecodeMachine *ptrs[4] = { NULL, NULL, NULL, NULL };
        bool started = true;
        for (uint32_t i = 0u; i < 4u; i++) {
            ptrs[i] = &dms[i];
            if (wubu_decode_begin_arena(&dms[i], &m, "Wu", 100ULL + i,
                                        0x5757415645424154ULL, &ba) != 0) {
                started = false;
                break;
            }
        }
        if (started) {
            uint8_t toks[4];
            uint32_t produced = 0u;
            for (int stp = 0; stp < 4 && ok; stp++) {
                if (wubu_decode_batch_step(ptrs, 4u, 0.0, 1.0, toks, &produced) != 0 ||
                    produced != 4u) ok = false;
            }
        }
        for (uint32_t i = 0u; i < 4u; i++) {
            if (ptrs[i] && ptrs[i]->ready) wubu_decode_end(ptrs[i]);
        }
    }
    wubu_decode_arena_free(&ba);

    float lg[WUBU_MODEL_MAX_VOCAB];
    uint8_t toks[5] = { 'W', 'u', 'B', 'u', '!' };
    if (ok && wubu_seq_logits(&m, toks, 5u, 1u, lg) != 0) ok = false;
    if (ok) {
        int8_t q[WUBU_MODEL_MAX_VOCAB], q2[WUBU_MODEL_MAX_VOCAB];
        float scale = 0.0f, sc2 = 0.0f, deq[WUBU_MODEL_MAX_VOCAB];
        if (wubu_logits_quantize_int8_row(lg, m.cfg.vocab_size, q, &scale) != 0) ok = false;
        wubu_logits_dequantize_int8_row(q, m.cfg.vocab_size, scale, deq);
        double max_abs = 0.0, max_ref = 1e-9;
        for (size_t i = 0u; i < m.cfg.vocab_size; i++) {
            double e = fabs((double)deq[i] - (double)lg[i]);
            if (e > max_abs) max_abs = e;
            if (fabs((double)lg[i]) > max_ref) max_ref = fabs((double)lg[i]);
        }
        if (max_abs / max_ref > 0.02) ok = false;
        if (wubu_seq_logits_compact(&m, toks, 5u, 1u, q2, &sc2) != 0) ok = false;
        else if (memcmp(q, q2, m.cfg.vocab_size) != 0 || sc2 != scale) ok = false;
    }

    wubu_free(&m);
    return ok;
}

int wubu_model_oracle_self_test(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_loops = 2u;
    int failed = 0;
    if (!wubu_selftest_best_val_oracle()) { failed++; fprintf(stderr, "[wubu_model] FAIL best_val oracle\n"); }
    if (!wubu_selftest_simd_oracle()) { failed++; fprintf(stderr, "[wubu_model] FAIL simd oracle\n"); }
    if (!wubu_selftest_loop_oracle(&cfg)) { failed++; fprintf(stderr, "[wubu_model] FAIL loop oracle\n"); }
    if (!wubu_selftest_decode_oracle(&cfg)) { failed++; fprintf(stderr, "[wubu_model] FAIL decode oracle\n"); }
    if (!wubu_selftest_checkpoint_oracle(&cfg)) { failed++; fprintf(stderr, "[wubu_model] FAIL checkpoint oracle\n"); }
    if (!wubu_selftest_fuzz_corpus(&cfg)) { failed++; fprintf(stderr, "[wubu_model] FAIL fuzz corpus\n"); }
    if (!wubu_selftest_boundary_corpus(&cfg)) { failed++; fprintf(stderr, "[wubu_model] FAIL boundary corpus\n"); }
    if (!wubu_selftest_extreme_guards(&cfg)) { failed++; fprintf(stderr, "[wubu_model] FAIL extreme guards\n"); }
    if (!wubu_selftest_multi_seed_diff(&cfg)) { failed++; fprintf(stderr, "[wubu_model] FAIL multi-seed diff\n"); }
    if (!wubu_selftest_replay_100(&cfg)) { failed++; fprintf(stderr, "[wubu_model] FAIL replay-100\n"); }
    if (!wubu_selftest_wave16_oracle(&cfg)) { failed++; fprintf(stderr, "[wubu_model] FAIL wave16 oracle\n"); }
    if (failed == 0) {
        fprintf(stderr, "[wubu_model] oracle self-test: ALL PASS (best_val, simd, loop, decode, checkpoint, fuzz, boundary, extreme, diff, replay100, wave16)\n");
    } else {
        fprintf(stderr, "[wubu_model] oracle self-test: %d suite(s) FAILED\n", failed);
    }
    return failed;
}

/* =========================================================================
 * OMNI-020: Transfusion bridge to the Rectified-Flow velocity head
 * =========================================================================
 * Runs the WuBu trunk over a token/context sequence and returns its final
 * ln_f hidden state (D = d_model) as a conditional embedding for the
 * AdaLN-Zero velocity head.  The velocity head can then synthesize RGB
 * images and WuBuZephyr tiles while being conditioned on the language
 * model's hidden representation (Transfusion-style joint AR + flow).
 */
int wubu_model_rectified_flow_condition(const WuBuModel *m,
                                        const uint8_t *tokens, size_t seq_len,
                                        float *cond_out, size_t cond_cap)
{
    if (!m || !tokens || seq_len == 0u || !cond_out) return -1;
    if (!wubu_model_runtime_valid(m) || !wubu_model_params_finite(m)) return -1;
    size_t D = (size_t)m->cfg.d_model;
    if (D == 0u || cond_cap < D) return -1;

    WuBuState st;
    if (wubu_state_init(&st, &m->cfg) != 0) return -1;
    float logits[WUBU_MODEL_MAX_VOCAB];
    for (size_t i = 0u; i < seq_len; i++) {
        wubu_step_token(m, &st, tokens[i], logits);
    }
    int rc = 0;
    if (!st.last_hidden) {
        rc = -1;
    } else {
        memcpy(cond_out, st.last_hidden, D * sizeof(float));
        for (size_t i = 0u; i < D; i++) {
            if (!isfinite(cond_out[i])) { rc = -1; break; }
        }
    }
    wubu_state_free(&st);
    return rc;
}

int wubu_model_rectified_flow_velocity(const WuBuModel *m,
                                       const WuBuRectifiedFlowHead *head,
                                       const float *x_t, double t,
                                       const uint8_t *tokens, size_t seq_len,
                                       float *v_out)
{
    if (!head || !head->params || !x_t || !v_out) return -1;
    if (head->cfg.cond_dim == 0u) {
        return wubu_rectified_flow_velocity(head, x_t, t, NULL, v_out);
    }
    if (!m || head->cfg.cond_dim != m->cfg.d_model) return -1;
    size_t D = (size_t)m->cfg.d_model;
    float *cond = (float *)malloc(D * sizeof(float));
    if (!cond) return -1;
    int rc = wubu_model_rectified_flow_condition(m, tokens, seq_len, cond, D);
    if (rc == 0) rc = wubu_rectified_flow_velocity(head, x_t, t, cond, v_out);
    free(cond);
    return rc;
}
