#include "wubu_register.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

uint32_t wubu_f32_bits_from_f16(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h >> 15) << 31;
    const uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t mant = (uint32_t)h & 0x3FFu;

    if (exp == 0) {
        if (mant == 0) return sign;
        int shift = __builtin_clz(mant) - 21;
        uint32_t f32_exp  = (uint32_t)(113 - shift);
        uint32_t f32_mant = ((mant << shift) & 0x3FFu) << 13;
        return sign | (f32_exp << 23) | f32_mant;
    }
    if (exp == 31) {
        return sign | 0x7F800000u | (mant << 13);
    }
    return sign | ((exp + 112u) << 23) | (mant << 13);
}

uint16_t wubu_f16_from_f32_bits(uint32_t f)
{
    const uint32_t sign = (f >> 16) & 0x8000u;
    const uint32_t exp  = (f >> 23) & 0xFFu;
    const uint32_t mant = f & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0) return (uint16_t)(sign | 0x7C00u);
        uint32_t payload = mant >> 13;
        if (payload == 0) payload = 1u;
        return (uint16_t)(sign | 0x7C00u | payload);
    }

    int32_t unbiased = (int32_t)exp - 127;
    if (unbiased > 15) return (uint16_t)(sign | 0x7C00u);
    if (unbiased < -25) return (uint16_t)sign;
    if (unbiased < -14) {
        uint32_t sig = mant | 0x800000u;
        uint32_t shift = (uint32_t)(-14 - unbiased) + 13u;
        uint32_t half_ulp = 1u << (shift - 1u);
        uint32_t rem_mask = (1u << shift) - 1u;
        uint32_t rem = sig & rem_mask;
        uint32_t res = sig >> shift;
        if (rem > half_ulp || (rem == half_ulp && (res & 1u))) res++;
        return (uint16_t)(sign | res);
    }

    uint32_t h_exp  = (uint32_t)(unbiased + 15);
    uint32_t h_mant = mant >> 13;
    uint32_t rem    = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        h_mant++;
        if (h_mant == 0x400u) {
            h_mant = 0;
            h_exp++;
            if (h_exp >= 31u) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | (h_exp << 10) | h_mant);
}

float wubu_f16_to_f32(uint16_t h)
{
    uint32_t bits = wubu_f32_bits_from_f16(h);
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t wubu_f32_to_f16(float x)
{
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return wubu_f16_from_f32_bits(bits);
}

uint64_t wubu_reg_pack4_f16(const float in[4])
{
    uint64_t r = 0;
    for (int i = 0; i < 4; i++) {
        r |= ((uint64_t)wubu_f32_to_f16(in[i]) << (i * 16));
    }
    return r;
}

void wubu_reg_unpack4_f16(uint64_t reg, float out[4])
{
    for (int i = 0; i < 4; i++) {
        out[i] = wubu_f16_to_f32((uint16_t)((reg >> (i * 16)) & 0xFFFFu));
    }
}

size_t wubu_reg_pack_array_f16(const float *src, size_t n, uint64_t *dst_regs)
{
    size_t n_regs = (n + 3u) / 4u;
    for (size_t r = 0; r < n_regs; r++) {
        float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        size_t base = r * 4u;
        for (size_t k = 0; k < 4u && (base + k) < n; k++) tmp[k] = src[base + k];
        dst_regs[r] = wubu_reg_pack4_f16(tmp);
    }
    return n_regs;
}

void wubu_reg_unpack_array_f16(const uint64_t *src_regs, size_t n, float *dst)
{
    size_t n_regs = (n + 3u) / 4u;
    for (size_t r = 0; r < n_regs; r++) {
        float tmp[4];
        wubu_reg_unpack4_f16(src_regs[r], tmp);
        size_t base = r * 4u;
        for (size_t k = 0; k < 4u && (base + k) < n; k++) dst[base + k] = tmp[k];
    }
}

float wubu_reg_dot_f16(const uint64_t *a_regs, const uint64_t *b_regs, size_t n)
{
    size_t n_regs = (n + 3u) / 4u;
    float acc = 0.0f;
    for (size_t r = 0; r < n_regs; r++) {
        uint64_t ra = a_regs[r];
        uint64_t rb = b_regs[r];
        size_t base = r * 4u;
        size_t lanes = (n - base < 4u) ? (n - base) : 4u;
        for (size_t k = 0; k < lanes; k++) {
            uint16_t ha = (uint16_t)((ra >> (k * 16u)) & 0xFFFFu);
            uint16_t hb = (uint16_t)((rb >> (k * 16u)) & 0xFFFFu);
            acc += wubu_f16_to_f32(ha) * wubu_f16_to_f32(hb);
        }
    }
    return acc;
}

uint64_t wubu_reg_pack8_i8(const float in[8], float *out_scale)
{
    float amax = 0.0f;
    for (int i = 0; i < 8; i++) {
        float a = fabsf(in[i]);
        if (a > amax) amax = a;
    }
    float scale = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    if (out_scale) *out_scale = scale;
    float inv = 1.0f / scale;

    uint64_t reg = 0;
    for (int i = 0; i < 8; i++) {
        float qf = roundf(in[i] * inv);
        if (qf > 127.0f) qf = 127.0f;
        if (qf < -127.0f) qf = -127.0f;
        int8_t qi = (int8_t)qf;
        reg |= ((uint64_t)(uint8_t)qi << (i * 8));
    }
    return reg;
}

void wubu_reg_unpack8_i8(uint64_t reg, float scale, float out[8])
{
    for (int i = 0; i < 8; i++) {
        int8_t qi = (int8_t)(uint8_t)((reg >> (i * 8)) & 0xFFu);
        out[i] = (float)qi * scale;
    }
}

float wubu_reg_dot8_i8(uint64_t a_reg, float a_scale, uint64_t b_reg, float b_scale)
{
    int32_t idot = 0;
    for (int i = 0; i < 8; i++) {
        int8_t qa = (int8_t)(uint8_t)((a_reg >> (i * 8)) & 0xFFu);
        int8_t qb = (int8_t)(uint8_t)((b_reg >> (i * 8)) & 0xFFu);
        idot += (int32_t)qa * (int32_t)qb;
    }
    return (float)idot * (a_scale * b_scale);
}

uint64_t wubu_reg_pack8_u8_asym(const float in[8], float *out_scale, float *out_min)
{
    float mn = in[0], mx = in[0];
    for (int i = 1; i < 8; i++) {
        if (in[i] < mn) mn = in[i];
        if (in[i] > mx) mx = in[i];
    }
    float span = mx - mn;
    float scale = (span > 1e-12f) ? (span / 255.0f) : 1.0f;
    if (out_scale) *out_scale = scale;
    if (out_min)   *out_min   = mn;
    float inv = 1.0f / scale;

    uint64_t reg = 0;
    for (int i = 0; i < 8; i++) {
        float qf = roundf((in[i] - mn) * inv);
        if (qf < 0.0f) qf = 0.0f;
        if (qf > 255.0f) qf = 255.0f;
        uint8_t qu = (uint8_t)qf;
        reg |= ((uint64_t)qu << (i * 8));
    }
    return reg;
}

void wubu_reg_unpack8_u8_asym(uint64_t reg, float scale, float min_val, float out[8])
{
    for (int i = 0; i < 8; i++) {
        uint8_t qu = (uint8_t)((reg >> (i * 8)) & 0xFFu);
        out[i] = min_val + (float)qu * scale;
    }
}

int wubu_packed_f16_init(WuBuPackedMatrixF16 *pm, const float *src, size_t rows, size_t cols)
{
    if (!pm || !src || rows == 0 || cols == 0) return -1;
    pm->rows         = rows;
    pm->cols         = cols;
    pm->regs_per_row = (cols + 3u) / 4u;
    pm->f32_bytes    = rows * cols * sizeof(float);
    pm->packed_bytes = rows * pm->regs_per_row * sizeof(uint64_t);
    pm->regs         = (uint64_t *)malloc(pm->packed_bytes);
    if (!pm->regs) return -2;
    for (size_t r = 0; r < rows; r++) {
        wubu_reg_pack_array_f16(&src[r * cols], cols, &pm->regs[r * pm->regs_per_row]);
    }
    return 0;
}

void wubu_packed_f16_destroy(WuBuPackedMatrixF16 *pm)
{
    if (!pm) return;
    free(pm->regs);
    memset(pm, 0, sizeof(*pm));
}

void wubu_packed_f16_matvec(const WuBuPackedMatrixF16 *pm, const float *x, float *y)
{
    if (!pm || !pm->regs || !x || !y) return;
    uint64_t stack_x[128];
    uint64_t *x_regs = (pm->regs_per_row <= 128u)
        ? stack_x
        : (uint64_t *)malloc(pm->regs_per_row * sizeof(uint64_t));
    if (!x_regs) return;
    wubu_reg_pack_array_f16(x, pm->cols, x_regs);
    for (size_t r = 0; r < pm->rows; r++) {
        y[r] = wubu_reg_dot_f16(&pm->regs[r * pm->regs_per_row], x_regs, pm->cols);
    }
    if (x_regs != stack_x) free(x_regs);
}

WuBuRegisterStacking wubu_register_stacking_cost(size_t n_elems)
{
    WuBuRegisterStacking s;
    s.n_elems            = n_elems;
    s.f32_bytes          = n_elems * sizeof(float);
    s.reg4x16_bytes      = ((n_elems + 3u) / 4u) * sizeof(uint64_t);
    size_t groups8       = (n_elems + 7u) / 8u;
    s.reg8x8_sym_bytes   = groups8 * (sizeof(uint64_t) + sizeof(float));
    s.reg8x8_asym_bytes  = groups8 * (sizeof(uint64_t) + 2u * sizeof(float));
    s.divides_16cell_reg = (n_elems % 16u == 0u);
    return s;
}

static int reg_pack_fn(void *ctx, const void *outer_in, void *inner_buf, size_t inner_cap)
{
    (void)ctx;
    if (!outer_in || !inner_buf || inner_cap < sizeof(uint64_t)) return -1;
    uint64_t packed = wubu_reg_pack4_f16((const float *)outer_in);
    memcpy(inner_buf, &packed, sizeof(uint64_t));
    return 0;
}

static int reg_step_fn(void *ctx, void *inner_buf)
{
    WuBuRegisterCtx *rctx = (WuBuRegisterCtx *)ctx;
    if (!rctx || !inner_buf) return -1;
    uint64_t reg;
    memcpy(&reg, inner_buf, sizeof(uint64_t));
    float lanes[4];
    wubu_reg_unpack4_f16(reg, lanes);
    for (int i = 0; i < 4; i++) lanes[i] *= rctx->scale;
    reg = wubu_reg_pack4_f16(lanes);
    memcpy(inner_buf, &reg, sizeof(uint64_t));
    return 0;
}

static int reg_unpack_fn(void *ctx, const void *inner_buf, void *outer_out)
{
    (void)ctx;
    if (!inner_buf || !outer_out) return -1;
    uint64_t reg;
    memcpy(&reg, inner_buf, sizeof(uint64_t));
    wubu_reg_unpack4_f16(reg, (float *)outer_out);
    return 0;
}

WuBuNestLevel wubu_register_nest_level(WuBuRegisterCtx *ctx)
{
    WuBuNestLevel lvl;
    memset(&lvl, 0, sizeof(lvl));
    lvl.name   = "WuBuRegister (4x f16 / 8x int8 in uint64_t)";
    lvl.scale  = WUBU_SCALE_REGISTER;
    lvl.inv    = wubu_invariant_make(0, sizeof(uint64_t), sizeof(uint64_t), 4, 1);
    lvl.ctx    = ctx;
    lvl.pack   = reg_pack_fn;
    lvl.step   = reg_step_fn;
    lvl.unpack = reg_unpack_fn;
    return lvl;
}
