/*
 * wubu_register.h -- Level 0: WuBuRegister (Register-Level Nesting).
 *
 * Aligned with waefrebeorn/wubu-register-stacking:
 *   - Pure integer bit work for IEEE-754 binary16 <-> binary32 (no FP in path)
 *   - Three separable axes:
 *       1. Precision (correctness): bit-exact f16, symmetric int8, asymmetric uint8 group quant
 *       2. Packing   (time):        4x f16 or 8x int8 lanes per uint64_t register
 *       3. Stacking  (memory):      exact byte budget & slot alignment contract
 *   - Packed weight tensor storage (WuBuPackedMatrix) used directly in pretraining hot path.
 */
#ifndef WUBU_REGISTER_H
#define WUBU_REGISTER_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "wubu_plato_key.h"
#include "wubu_f16_bits.h"

/* The integer f16 ladder (careful + branchless fast encoder, f64/f128 ladder,
 * byte-order helpers and 8-lane widen/pack) is owned by wubu_f16_bits.h. */

/* Runtime toggle for the branchless f16 conversion ladder on the register hot
 * path (live CLI flag --f16-register).  Thread-local so concurrent models never
 * race; set once at wubu_init() from WuBuConfig.f16_register (default on per
 * all-designs-on).  The slow careful path remains for control runs and is
 * bit-identical. */
void wubu_register_set_f16_fast(bool on);
bool wubu_register_f16_fast(void);

/* 8-lane runtime-dispatched f16 widen/pack (F16C when CPU supports it). */
void wubu_f16_widen8_dispatch(const uint16_t in[8], float out[8]);
void wubu_f16_pack8_dispatch(const float in[8], uint16_t out[8]);

/* 4-lane f16 in uint64_t */
uint64_t wubu_reg_pack4_f16(const float in[4]);
void     wubu_reg_unpack4_f16(uint64_t reg, float out[4]);
size_t   wubu_reg_pack_array_f16(const float *src, size_t n, uint64_t *dst_regs);
void     wubu_reg_unpack_array_f16(const uint64_t *src_regs, size_t n, float *dst);
float    wubu_reg_dot_f16(const uint64_t *a_regs, const uint64_t *b_regs, size_t n);

/* 8-lane symmetric int8 in uint64_t (Q8_0-style group scale) */
uint64_t wubu_reg_pack8_i8(const float in[8], float *out_scale);
void     wubu_reg_unpack8_i8(uint64_t reg, float scale, float out[8]);
float    wubu_reg_dot8_i8(uint64_t a_reg, float a_scale, uint64_t b_reg, float b_scale);

/* 8-lane asymmetric uint8 in uint64_t (scale + zero-point offset) */
uint64_t wubu_reg_pack8_u8_asym(const float in[8], float *out_scale, float *out_min);
void     wubu_reg_unpack8_u8_asym(uint64_t reg, float scale, float min_val, float out[8]);

/* Stacked packed matrix for hot-path weight storage */
typedef struct {
    size_t    rows;
    size_t    cols;
    size_t    regs_per_row;
    uint64_t *regs;          /* rows * regs_per_row uint64_t (4x f16 each) */
    size_t    f32_bytes;
    size_t    packed_bytes;
} WuBuPackedMatrixF16;

int  wubu_packed_f16_init(WuBuPackedMatrixF16 *pm, const float *src, size_t rows, size_t cols);
void wubu_packed_f16_destroy(WuBuPackedMatrixF16 *pm);
void wubu_packed_f16_matvec(const WuBuPackedMatrixF16 *pm, const float *x, float *y);

/* Quantized int8 matrix-vector product (W2500-1663, W2500-1664):
 * y[r] = (sum_k W[r*cols+k] * x[k]) * w_scales[r] * x_scale.
 * Uses AVX-512 VNNI vpdpbusd / AVX2 maddubs+madd with exact sign-offset correction. */
void wubu_int8_matvec_simd(const int8_t *W, const float *w_scales,
                           const int8_t *x, float x_scale,
                           float *y, size_t rows, size_t cols);

typedef struct {
    size_t n_elems;
    size_t f32_bytes;
    size_t reg4x16_bytes;
    size_t reg8x8_sym_bytes;
    size_t reg8x8_asym_bytes;
    bool   divides_16cell_reg; /* matches f16_quant_slots.c TILING contract */
} WuBuRegisterStacking;

WuBuRegisterStacking wubu_register_stacking_cost(size_t n_elems);

typedef struct {
    float scale;
} WuBuRegisterCtx;

WuBuNestLevel wubu_register_nest_level(WuBuRegisterCtx *ctx);

/* Wave 4B Quantized SIMD Kernels (W2500-0303, W2500-0312, W2500-1666, W2500-1670) */

/* BitNet-1.58b absmean ternary quantization: returns scale gamma = mean(|w|),
 * writes ternary trits {-1, 0, +1} into out_trits (W2500-0303). */
float wubu_ternary_quantize_row(const float *w, size_t cols, int8_t *out_trits);

/* Pack ternary trits {-1, 0, +1} 4-per-byte (00=0, 01=+1, 11=-1) (W2500-0312). */
void  wubu_ternary_pack_2bit(const int8_t *trits, size_t cols, uint8_t *out_packed);

/* AVX2 4-way unpack ternary matvec: y[r] = scales[r] * sum_k trit(r,k) * x[k] (W2500-0312). */
void  wubu_ternary_matvec_avx2(const uint8_t *packed_W, const float *row_scales,
                               const float *x, float *y, size_t rows, size_t cols);

/* Asymmetric uint8 activation x symmetric int8 weight matvec with exact zero-point correction:
 * y[r] = w_scales[r] * x_scale * sum_k W[r,k] * (x_u8[k] - x_zp) (W2500-1666). */
void  wubu_u8_i8_matvec_simd(const int8_t *W, const float *w_scales,
                             const uint8_t *x_u8, float x_scale, int32_t x_zp,
                             float *y, size_t rows, size_t cols);

/* Block-32 signed 4-bit Q4_0 block (16 packed nibble bytes + 1 float scale) (W2500-1670). */
typedef struct {
    float   scale;
    uint8_t qs[16]; /* low nibble = even idx [-8..7]+8, high nibble = odd idx [-8..7]+8 */
} WuBuQ4_0Block;

void  wubu_q4_0_quantize_row(const float *w, size_t cols, WuBuQ4_0Block *out_blocks);
void  wubu_q4_0_matvec_simd(const WuBuQ4_0Block *W_blocks, const float *x,
                            float *y, size_t rows, size_t cols);

#endif /* WUBU_REGISTER_H */
