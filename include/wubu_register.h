/*
 * wubu_register.h -- Level 0: WuBuRegister (Register-Level Nesting).
 *
 * Aligned with waefrebeorn/wubu-register-stacking:
 *   - Pure integer bit work for IEEE-754 binary16 <-> binary32 (no float ops in conversion)
 *   - Three separable axes:
 *       1. Precision (correctness contract): bit-exact f16<->f32 & symmetric int8
 *       2. Packing   (time contract):        4x f16 lanes or 8x int8 lanes per uint64_t
 *       3. Stacking  (memory contract):      explicit byte cost per stacked group
 *   - Zero heap allocation in inner kernels.
 */
#ifndef WUBU_REGISTER_H
#define WUBU_REGISTER_H

#include <stddef.h>
#include <stdint.h>
#include "wubu_plato_key.h"

/* Pure-integer IEEE-754 binary16 <-> binary32 bit conversions (no FP in path). */
uint32_t wubu_f32_bits_from_f16(uint16_t h);
uint16_t wubu_f16_from_f32_bits(uint32_t f);

float    wubu_f16_to_f32(uint16_t h);
uint16_t wubu_f32_to_f16(float x);

/* 4-lane f16 packed inside a single 64-bit register (64 bits = 4 x 16 bits). */
uint64_t wubu_reg_pack4_f16(const float in[4]);
void     wubu_reg_unpack4_f16(uint64_t reg, float out[4]);

/* Pack/unpack arbitrary float array into 4-lane uint64_t registers (ceil(n/4) regs). */
size_t   wubu_reg_pack_array_f16(const float *src, size_t n, uint64_t *dst_regs);
void     wubu_reg_unpack_array_f16(const uint64_t *src_regs, size_t n, float *dst);

/* Zero-heap register-packed dot product over 4-lane f16 uint64_t streams. */
float    wubu_reg_dot_f16(const uint64_t *a_regs, const uint64_t *b_regs, size_t n);

/* 8-lane symmetric int8 packed inside a single 64-bit register (64 bits = 8 x 8 bits). */
uint64_t wubu_reg_pack8_i8(const float in[8], float *out_scale);
void     wubu_reg_unpack8_i8(uint64_t reg, float scale, float out[8]);
float    wubu_reg_dot8_i8(uint64_t a_reg, float a_scale, uint64_t b_reg, float b_scale);

/* Stacking memory contract: exact bytes for n elements in f32, 4x16, and 8x8 formats. */
typedef struct {
    size_t n_elems;
    size_t f32_bytes;
    size_t reg4x16_bytes;
    size_t reg8x8_bytes;   /* includes 1 float scale per 8-lane group */
} WuBuRegisterStacking;

WuBuRegisterStacking wubu_register_stacking_cost(size_t n_elems);

/* Plato's Key Level-0 context: packs 4 floats into 1 uint64_t register, applies
 * a lane-wise scale in register space, and unpacks back to 4 floats. */
typedef struct {
    float scale;
} WuBuRegisterCtx;

WuBuNestLevel wubu_register_nest_level(WuBuRegisterCtx *ctx);

#endif /* WUBU_REGISTER_H */
