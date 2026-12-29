/*
 * wubu_bitball.h -- Self-contained sub-2-bit / ternary hyperbolic ball
 * quantization (BitBall) primitives for WuBu.
 *
 * The module is tensor/config driven: matrix shape, absmean group size,
 * ternary threshold, weight clip, encoding, LUT block width, QAT learning
 * rates, curvature, ball interior bound, protection thresholds, and
 * activation quantization are all supplied by WuBuBitBallCfg or caller-owned
 * tensors. No global hyperparameters and no mutable state.
 */
#ifndef WUBU_BITBALL_H
#define WUBU_BITBALL_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
    WUBU_BITBALL_PACK_TWO_BIT = 0,
    WUBU_BITBALL_PACK_BASE3 = 1
} WuBuBitBallEncoding;

typedef enum {
    WUBU_BITBALL_PRECISION_FP32 = 0,
    WUBU_BITBALL_PRECISION_TERNARY_TWO_BIT = 1,
    WUBU_BITBALL_PRECISION_TERNARY_BASE3 = 2
} WuBuBitBallPrecision;

typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t group_size;          /* absmean group width along columns */
    WuBuBitBallEncoding encoding; /* two-bit or base-3 packed trits */
    uint32_t lut_trits;           /* trits per LUT block, 1..5 */
    uint32_t act_bits;            /* activation bits: 4 or 8 */
    uint32_t act_shell_size;      /* per-shell activation absmax group */
    uint32_t warmup_steps;        /* steps before STE/QAT activates */
    double threshold_ratio;       /* absmean threshold multiplier */
    double weight_clip;           /* shadow weight clip bound */
    double scale_min;             /* scale collapse floor */
    double scale_max;             /* scale upper cap */
    double shadow_lr;             /* STE shadow-weight learning rate */
    double scale_lr_mult;         /* scale learning-rate multiplier */
    double curvature;             /* Poincare curvature of the shadow ball */
    double max_norm_ratio;        /* interior radius ratio in (0, 1) */
    double rie_eps;               /* numerical floor */
    double protect_curvature;     /* layers at/above stay FP32 */
    double protect_sensitivity;   /* layers at/above stay FP32 */
    double weight_decay;          /* pull shadow weights to nearest trit */
} WuBuBitBallCfg;

typedef struct {
    WuBuBitBallCfg cfg;
    uint32_t rows;
    uint32_t cols;
    uint32_t group_size;
    uint32_t groups;
    WuBuBitBallEncoding encoding;
    uint32_t packed_row_bytes;
    uint8_t *packed;              /* [packed_row_bytes * rows], byte-column
                                   * major: packed[byte_col * rows + row] */
    double *scales;               /* [rows * groups] */
    double *shadow;               /* [rows * cols] */
} WuBuBitBallMatrix;

typedef struct {
    uint32_t count;
    uint32_t shell_size;
    uint32_t shells;
    uint32_t bits;
    double *scales;               /* [shells] */
    int8_t *codes;                /* [count], signed integer codes */
} WuBuBitBallActSet;

typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t batch;
    uint32_t repeats;
    size_t fp32_bytes;
    size_t packed_bytes;
    size_t scale_bytes;
    size_t two_bit_bytes;
    size_t base3_bytes;
    double bits_per_weight;
    double two_bit_bits_per_weight;
    double base3_bits_per_weight;
    double compression_ratio;
    double two_bit_compression_ratio;
    double base3_compression_ratio;
    double fp32_seconds;
    double lut_seconds;
    double speedup;
    double parity_max_abs;
    double shadow_max_abs;
    size_t vectors;
    double vectors_per_second;
    double checksum;
} WuBuBitBallBenchReport;

void wubu_bitball_default_cfg(WuBuBitBallCfg *cfg, uint32_t rows, uint32_t cols);
int  wubu_bitball_cfg_validate(const WuBuBitBallCfg *cfg);

size_t wubu_bitball_packed_bytes(WuBuBitBallEncoding encoding, size_t count);
double wubu_bitball_absmean(const double *values, size_t count);
int wubu_bitball_ternarize(const double *values, size_t count,
                           double threshold_ratio, double clip_bound,
                           int8_t *trits, double *scale_out);

int wubu_bitball_pack_two_bit(const int8_t *trits, size_t count,
                              uint8_t *out, size_t out_capacity,
                              size_t *bytes_written);
int wubu_bitball_unpack_two_bit(const uint8_t *packed, size_t count,
                                int8_t *trits);
int wubu_bitball_pack_base3(const int8_t *trits, size_t count,
                            uint8_t *out, size_t out_capacity,
                            size_t *bytes_written);
int wubu_bitball_unpack_base3(const uint8_t *packed, size_t count,
                              int8_t *trits);
int wubu_bitball_verify_roundtrip(const int8_t *trits, size_t count,
                                  WuBuBitBallEncoding encoding,
                                  size_t *mismatches);

int wubu_bitball_matrix_init(WuBuBitBallMatrix *matrix,
                             const WuBuBitBallCfg *cfg);
void wubu_bitball_matrix_free(WuBuBitBallMatrix *matrix);
int wubu_bitball_matrix_quantize(WuBuBitBallMatrix *matrix,
                                 const double *weights);
int wubu_bitball_matrix_dequantize(const WuBuBitBallMatrix *matrix,
                                   double *out);
int wubu_bitball_matrix_verify(const WuBuBitBallMatrix *matrix,
                               size_t *mismatches);
double wubu_bitball_matrix_relative_error(const WuBuBitBallMatrix *matrix,
                                          const double *weights);
double wubu_bitball_matrix_snr_db(const WuBuBitBallMatrix *matrix,
                                  const double *weights);
double wubu_bitball_matrix_zero_ratio(const WuBuBitBallMatrix *matrix);
int wubu_bitball_matrix_scale_stats(const WuBuBitBallMatrix *matrix,
                                    double *min_out, double *max_out,
                                    double *mean_out);
double wubu_bitball_zero_density(const double *values, size_t count);
WuBuBitBallEncoding wubu_bitball_select_encoding(const double *values,
                                                 size_t count,
                                                 double zero_density_threshold);
int wubu_bitball_matrix_group_error_budget(const WuBuBitBallMatrix *matrix,
                                           const double *weights,
                                           double budget,
                                           size_t *violations,
                                           double *max_relative_error);
int wubu_bitball_matrix_calibrate(WuBuBitBallMatrix *matrix,
                                  const double *calibration,
                                  uint32_t calib_rows);

int wubu_bitball_gemv_dense(const double *weights, uint32_t rows,
                            uint32_t cols, const double *x, double *y);
int wubu_bitball_gemv_lut(const WuBuBitBallMatrix *matrix,
                          const double *x, double *y);
int wubu_bitball_gemm_lut(const WuBuBitBallMatrix *matrix,
                          const double *x_batch, uint32_t batch,
                          double *y_batch);
int wubu_bitball_gemv_lut_act(const WuBuBitBallMatrix *matrix,
                              const double *x, uint32_t act_bits,
                              uint32_t act_shell_size, double *y);

int wubu_bitball_ste_grad(const WuBuBitBallMatrix *matrix,
                          const double *x, const double *grad_y,
                          double *grad_shadow, double *grad_scales);
int wubu_bitball_ste_enabled(const WuBuBitBallCfg *cfg, uint64_t step);
int wubu_bitball_qat_step(WuBuBitBallMatrix *matrix,
                          const double *x, const double *grad_y,
                          uint64_t step);
int wubu_bitball_riemannian_retract(double *weights, size_t count,
                                    const double *gradient, double lr,
                                    double curvature, double max_norm_ratio,
                                    double eps);
double wubu_bitball_conformal_factor(double curvature, double norm_sq);

WuBuBitBallPrecision wubu_bitball_layer_precision(const WuBuBitBallCfg *cfg,
                                                  double curvature,
                                                  double sensitivity);
int wubu_bitball_precision_plan(const WuBuBitBallCfg *cfg,
                                const double *curvatures,
                                const double *sensitivities,
                                uint32_t layers,
                                WuBuBitBallPrecision *plan);

int  wubu_bitball_act_init(WuBuBitBallActSet *set, uint32_t count,
                           uint32_t shell_size, uint32_t bits);
void wubu_bitball_act_free(WuBuBitBallActSet *set);
int  wubu_bitball_act_quantize(WuBuBitBallActSet *set,
                               const double *values);
int  wubu_bitball_act_dequantize(const WuBuBitBallActSet *set,
                                 double *values);
size_t wubu_bitball_act_packed_bytes(uint32_t count, uint32_t bits);
int wubu_bitball_act_pack_codes(const int8_t *codes, uint32_t count,
                                uint32_t bits, uint8_t *packed,
                                size_t capacity, size_t *bytes_written);
int wubu_bitball_act_unpack_codes(const uint8_t *packed, uint32_t count,
                                  uint32_t bits, int8_t *codes);

int wubu_bitball_benchmark(const WuBuBitBallMatrix *matrix,
                           const double *x_batch, uint32_t batch,
                           uint32_t repeats, WuBuBitBallBenchReport *report);

#endif /* WUBU_BITBALL_H */