/*
 * test_register.c -- Strict numeric regression suite for Level 0 WuBuRegister:
 * IEEE-754 f16 conversion, 4x16 / 8x8 register packing, and the packed f16,
 * int8, u8xi8, ternary 2-bit and Q4_0 block matvec kernels over edge shapes.
 */
#include "wubu_register.h"
#include "wubu_plato_key.h"

#include <math.h>
#include <float.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(condition, fmt, ...) do { \
    if (condition) { \
        g_pass++; \
    } else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", \
                __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

#define CHECK_CLOSE(actual, expected, tolerance, label) do { \
    double check_actual = (double)(actual); \
    double check_expected = (double)(expected); \
    double check_error = fabs(check_actual - check_expected); \
    CHECK(check_error <= (double)(tolerance), \
          "%s actual=%.9g expected=%.9g err=%.3e tol=%.3e", \
          (label), check_actual, check_expected, check_error, \
          (double)(tolerance)); \
} while (0)

static uint64_t rng_next(uint64_t *state)
{
    uint64_t value = *state;
    value ^= value >> 12;
    value ^= value << 25;
    value ^= value >> 27;
    *state = value;
    return value * 2685821657736338717ULL;
}

static float rng_signed(uint64_t *state)
{
    uint64_t bits = rng_next(state) >> 11;
    double unit = (double)bits * (1.0 / 9007199254740992.0);
    return (float)(unit * 2.0 - 1.0);
}

/* Independent IEEE-754 binary16 -> binary32 reference (ldexp based). */
static double ref_f16_to_f64(uint16_t h)
{
    int sign = (int)((h >> 15) & 1u);
    int exp  = (int)((h >> 10) & 0x1Fu);
    int mant = (int)(h & 0x3FFu);
    double v;
    if (exp == 0) v = ldexp((double)mant, -24);
    else if (exp == 31) v = (mant != 0) ? NAN : INFINITY;
    else v = ldexp((double)(mant + 1024), exp - 25);
    return sign ? -v : v;
}

/* ---------------- 1. f16 bit-exact conversion ---------------- */
static void test_f16_conversion(void)
{
    printf("[1] f16 conversion: 65,536 bit patterns + round-to-nearest-even ties\n");
    for (uint32_t h = 0; h < 65536u; h++) {
        uint16_t h16 = (uint16_t)h;
        float converted = wubu_f16_to_f32(h16);
        double ref = ref_f16_to_f64(h16);
        uint32_t expected = wubu_f32_bits_from_f16(h16);
        uint32_t got;
        memcpy(&got, &converted, sizeof(got));
        if (isnan(ref)) {
            CHECK(isnan(converted), "f16 0x%04X NaN", h);
        } else {
            CHECK(got == expected, "f16 0x%04X bits got=0x%08X ref=0x%08X", h, got, expected);
            CHECK((double)converted == ref, "f16 0x%04X value %.9g vs %.9g", h, (double)converted, ref);
        }
        uint16_t rt = wubu_f16_from_f32_bits(wubu_f32_bits_from_f16(h16));
        if (((h >> 10) & 31u) == 31u && (h & 0x3FFu) != 0u) {
            CHECK(((rt >> 10) & 31u) == 31u && (rt & 0x3FFu) != 0u, "f16 NaN preserves 0x%04X", h);
        } else {
            CHECK(rt == h16, "f16 roundtrip 0x%04X -> 0x%04X", h, rt);
        }
    }

    /* Known special values */
    CHECK(wubu_f16_to_f32(0x3C00u) == 1.0f, "f16 1.0");
    CHECK(wubu_f16_to_f32(0x4000u) == 2.0f, "f16 2.0");
    CHECK(wubu_f16_to_f32(0xBC00u) == -1.0f, "f16 -1.0");
    CHECK(wubu_f16_to_f32(0x7BFFu) == 65504.0f, "f16 max finite");
    CHECK(wubu_f16_to_f32(0x0001u) == (float)ldexp(1.0, -24), "f16 min subnormal");
    CHECK(isinf(wubu_f16_to_f32(0x7C00u)) && wubu_f16_to_f32(0x7C00u) > 0.0f, "f16 +inf");
    CHECK(isnan(wubu_f16_to_f32(0x7E00u)), "f16 NaN");
    uint32_t neg_zero;
    float nz = wubu_f16_to_f32(0x8000u);
    memcpy(&neg_zero, &nz, sizeof(neg_zero));
    CHECK(neg_zero == 0x80000000u, "f16 -0.0 sign preserved");

    /* Ties-to-even in f32->f16 */
    CHECK(wubu_f32_to_f16(1.0f + ldexpf(1.0f, -11)) == 0x3C00u, "f16 tie to even (down)");
    CHECK(wubu_f32_to_f16(1.0f + ldexpf(1.0f, -11) + ldexpf(1.0f, -10)) == 0x3C02u,
          "f16 tie to even (up)");
    CHECK(wubu_f32_to_f16(65520.0f) == 0x7C00u, "f16 overflow -> inf");
    CHECK(wubu_f32_to_f16(0.0f) == 0x0000u, "f32 +0 -> f16");
}

/* ---------------- 2. Register pack/unpack ---------------- */
static void test_register_packs(void)
{
    printf("[2] Register pack/unpack: 4x f16, 8x int8, 8x u8 asymmetric\n");
    uint64_t state = 0x9E3779B97F4A7C15ULL;

    for (int iter = 0; iter < 512; iter++) {
        float in4[4];
        for (int i = 0; i < 4; i++) in4[i] = rng_signed(&state) * 8.0f;
        uint64_t reg = wubu_reg_pack4_f16(in4);
        float out4[4];
        wubu_reg_unpack4_f16(reg, out4);
        for (int i = 0; i < 4; i++) {
            float expect = wubu_f16_to_f32(wubu_f32_to_f16(in4[i]));
            CHECK(out4[i] == expect, "pack4 f16 lane %d %.9g vs %.9g", i, (double)out4[i], (double)expect);
        }

        float in8[8];
        for (int i = 0; i < 8; i++) in8[i] = rng_signed(&state) * 5.0f;
        float scale = 0.0f, out8[8];
        uint64_t sreg = wubu_reg_pack8_i8(in8, &scale);
        wubu_reg_unpack8_i8(sreg, scale, out8);
        float amax = 0.0f;
        for (int i = 0; i < 8; i++) if (fabsf(in8[i]) > amax) amax = fabsf(in8[i]);
        float expect_scale = amax / 127.0f;
        CHECK(scale > 0.0f, "i8 scale positive");
        CHECK_CLOSE(scale, expect_scale, 1e-6 * (1.0 + expect_scale), "i8 scale == amax/127");
        for (int i = 0; i < 8; i++) {
            CHECK(fabsf(in8[i] - out8[i]) <= 0.5f * scale + 1e-6f,
                  "i8 quant error lane %d err=%g bound=%g",
                  i, (double)fabsf(in8[i] - out8[i]), (double)(0.5f * scale));
        }

        /* dot8 exact integer semantics */
        float in8b[8], scale_b = 0.0f, out8b[8];
        for (int i = 0; i < 8; i++) in8b[i] = rng_signed(&state) * 5.0f;
        uint64_t sreg_b = wubu_reg_pack8_i8(in8b, &scale_b);
        wubu_reg_unpack8_i8(sreg_b, scale_b, out8b);
        int64_t idot = 0;
        for (int i = 0; i < 8; i++) {
            int8_t qa = (int8_t)(uint8_t)((sreg >> (8 * i)) & 0xFFu);
            int8_t qb = (int8_t)(uint8_t)((sreg_b >> (8 * i)) & 0xFFu);
            idot += (int64_t)qa * (int64_t)qb;
        }
        double expected_dot = (double)idot * scale * scale_b;
        float got_dot = wubu_reg_dot8_i8(sreg, scale, sreg_b, scale_b);
        CHECK_CLOSE(got_dot, expected_dot, 1e-5 * (1.0 + fabs(expected_dot)), "dot8 i8");

        /* asymmetric u8 */
        float asym_in[8];
        for (int i = 0; i < 8; i++) asym_in[i] = (rng_signed(&state) + 1.5f) * 3.0f;
        float asc = 0.0f, amn = 0.0f, asym_out[8];
        uint64_t areg = wubu_reg_pack8_u8_asym(asym_in, &asc, &amn);
        wubu_reg_unpack8_u8_asym(areg, asc, amn, asym_out);
        float mn = asym_in[0], mx = asym_in[0];
        for (int i = 1; i < 8; i++) {
            if (asym_in[i] < mn) mn = asym_in[i];
            if (asym_in[i] > mx) mx = asym_in[i];
        }
        CHECK_CLOSE(amn, mn, 1e-6, "u8 asym min");
        CHECK_CLOSE(asc, (mx - mn) / 255.0f, 1e-5 * (1.0 + fabs((double)((mx - mn) / 255.0f))), "u8 asym scale");
        for (int i = 0; i < 8; i++) {
            CHECK(fabsf(asym_in[i] - asym_out[i]) <= 0.5f * asc + 1e-5f,
                  "u8 asym quant error lane %d err=%g bound=%g",
                  i, (double)fabsf(asym_in[i] - asym_out[i]), (double)(0.5f * asc));
        }
    }

    /* Array pack/unpack over all tail lengths. */
    for (size_t n = 1; n <= 37; n++) {
        float src[37], dst[37];
        uint64_t regs[10];
        for (size_t i = 0; i < n; i++) src[i] = rng_signed(&state) * 4.0f;
        size_t nregs = wubu_reg_pack_array_f16(src, n, regs);
        CHECK(nregs == (n + 3u) / 4u, "pack_array n=%zu nregs=%zu", n, nregs);
        wubu_reg_unpack_array_f16(regs, n, dst);
        for (size_t i = 0; i < n; i++) {
            float expect = wubu_f16_to_f32(wubu_f32_to_f16(src[i]));
            CHECK(dst[i] == expect, "pack_array n=%zu i=%zu", n, i);
        }
        double ref_dot = 0.0;
        for (size_t i = 0; i < n; i++) {
            ref_dot += (double)dst[i] * (double)dst[i];
        }
        CHECK_CLOSE(wubu_reg_dot_f16(regs, regs, n), ref_dot,
                    1e-5 * (1.0 + fabs(ref_dot)), "dot_f16 self");
    }
}

/* ---------------- 3. Matvec differential oracles ---------------- */
static const size_t k_edge_cols[] = {
    1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257, 1023, 1024, 1025
};

static void test_matvec_oracles(void)
{
    printf("[3] Matvec differential oracles over %zu edge widths\n",
           sizeof(k_edge_cols) / sizeof(k_edge_cols[0]));
    uint64_t state = 0xD1B54A32D192ED03ULL;

    for (size_t ci = 0; ci < sizeof(k_edge_cols) / sizeof(k_edge_cols[0]); ci++) {
        size_t cols = k_edge_cols[ci];
        size_t rows = 5;

        float *W = (float *)malloc(rows * cols * sizeof(float));
        float *x = (float *)malloc(cols * sizeof(float));
        float *y = (float *)malloc(rows * sizeof(float));
        int8_t *Wi = (int8_t *)malloc(rows * cols);
        int8_t *xi = (int8_t *)malloc(cols);
        uint8_t *xu = (uint8_t *)malloc(cols);
        float *ws = (float *)malloc(rows * sizeof(float));
        int8_t *trits = (int8_t *)malloc(cols);
        float *tscales = (float *)malloc(rows * sizeof(float));
        size_t trow_bytes = cols / 4u + ((cols % 4u) != 0u ? 1u : 0u);
        uint8_t *tpack = (uint8_t *)malloc(rows * trow_bytes);
        size_t qblocks = cols / 32u + ((cols % 32u) != 0u ? 1u : 0u);
        WuBuQ4_0Block *q4 = (WuBuQ4_0Block *)malloc(rows * qblocks * sizeof(WuBuQ4_0Block));
        if (!W || !x || !y || !Wi || !xi || !xu || !ws || !trits ||
            !tscales || !tpack || !q4) {
            CHECK(0, "allocation failed at cols=%zu", cols);
            free(W); free(x); free(y); free(Wi); free(xi); free(xu);
            free(ws); free(trits); free(tscales); free(tpack); free(q4);
            continue;
        }

        for (size_t i = 0; i < rows * cols; i++) {
            W[i] = rng_signed(&state) * 2.0f;
            Wi[i] = (int8_t)((int)(rng_next(&state) % 256u) - 128);
        }
        for (size_t i = 0; i < cols; i++) {
            x[i] = rng_signed(&state);
            xi[i] = (int8_t)((int)(rng_next(&state) % 256u) - 128);
            xu[i] = (uint8_t)(rng_next(&state) % 256u);
        }
        for (size_t r = 0; r < rows; r++) ws[r] = 0.001f * (float)(r + 1u) + 0.0031f;

        /* --- packed f16 --- */
        WuBuPackedMatrixF16 pm;
        int init_rc = wubu_packed_f16_init(&pm, W, rows, cols);
        CHECK(init_rc == 0, "packed init cols=%zu rc=%d", cols, init_rc);
        if (init_rc == 0) {
            wubu_packed_f16_matvec(&pm, x, y);
            for (size_t r = 0; r < rows; r++) {
                double ref = 0.0;
                for (size_t c = 0; c < cols; c++) {
                    double wq = (double)wubu_f16_to_f32(wubu_f32_to_f16(W[r * cols + c]));
                    ref += wq * (double)x[c];
                }
                CHECK_CLOSE(y[r], ref, 1e-4 * (1.0 + fabs(ref)), "packed_f16 matvec");
            }
            wubu_packed_f16_destroy(&pm);
        }

        /* --- int8 x int8 --- */
        wubu_int8_matvec_simd(Wi, ws, xi, 0.011f, y, rows, cols);
        for (size_t r = 0; r < rows; r++) {
            int64_t idot = 0;
            for (size_t c = 0; c < cols; c++) {
                idot += (int64_t)Wi[r * cols + c] * (int64_t)xi[c];
            }
            double ref = (double)idot * (double)ws[r] * 0.011;
            CHECK_CLOSE(y[r], ref, 1e-4 * (1.0 + fabs(ref)), "int8 matvec");
        }

        /* --- u8 x i8 with zero-point correction --- */
        const int32_t zp = 113;
        wubu_u8_i8_matvec_simd(Wi, ws, xu, 0.009f, zp, y, rows, cols);
        for (size_t r = 0; r < rows; r++) {
            int64_t idot = 0;
            for (size_t c = 0; c < cols; c++) {
                idot += (int64_t)((int)xu[c] - zp) * (int64_t)Wi[r * cols + c];
            }
            double ref = (double)idot * (double)ws[r] * 0.009;
            CHECK_CLOSE(y[r], ref, 1e-4 * (1.0 + fabs(ref)), "u8_i8 matvec");
        }

        /* --- ternary 2-bit --- */
        for (size_t r = 0; r < rows; r++) {
            tscales[r] = wubu_ternary_quantize_row(W + r * cols, cols, trits);
            wubu_ternary_pack_2bit(trits, cols, tpack + r * trow_bytes);
        }
        wubu_ternary_matvec_avx2(tpack, tscales, x, y, rows, cols);
        for (size_t r = 0; r < rows; r++) {
            double acc = 0.0;
            for (size_t c = 0; c < cols; c++) {
                uint8_t code = (uint8_t)((tpack[r * trow_bytes + (c >> 2)] >>
                                          (2u * (c & 3u))) & 3u);
                if (code == 1u) acc += (double)x[c];
                else if (code == 3u) acc -= (double)x[c];
            }
            double ref = acc * (double)tscales[r];
            CHECK_CLOSE(y[r], ref, 1e-4 * (1.0 + fabs(ref)), "ternary matvec");
        }

        /* --- Q4_0 block-32 --- */
        for (size_t r = 0; r < rows; r++) {
            wubu_q4_0_quantize_row(W + r * cols, cols,
                                   q4 + r * qblocks);
        }
        /* quantizer error bound: |w - dequant| <= scale/2 for every weight */
        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < cols; c++) {
                size_t b = c / 32u;
                size_t i = c % 32u;
                const WuBuQ4_0Block *blk = &q4[r * qblocks + b];
                uint8_t byte = blk->qs[i >> 1];
                int qi = (i & 1u) ? (int)(byte >> 4) - 8 : (int)(byte & 0x0Fu) - 8;
                double deq = (double)qi * (double)blk->scale;
                CHECK(fabs((double)W[r * cols + c] - deq) <= 0.5 * (double)blk->scale + 1e-6,
                      "q4_0 quant error cols=%zu r=%zu c=%zu", cols, r, c);
            }
        }
        wubu_q4_0_matvec_simd(q4, x, y, rows, cols);
        for (size_t r = 0; r < rows; r++) {
            double ref = 0.0;
            for (size_t b = 0; b < qblocks; b++) {
                const WuBuQ4_0Block *blk = &q4[r * qblocks + b];
                size_t base = b * 32u;
                size_t len = (base + 32u <= cols) ? 32u : (cols - base);
                double blk_acc = 0.0;
                for (size_t i = 0; i < len; i++) {
                    uint8_t byte = blk->qs[i >> 1];
                    int qi = (i & 1u) ? (int)(byte >> 4) - 8 : (int)(byte & 0x0Fu) - 8;
                    blk_acc += (double)qi * (double)x[base + i];
                }
                ref += blk_acc * (double)blk->scale;
            }
            CHECK_CLOSE(y[r], ref, 1e-4 * (1.0 + fabs(ref)), "q4_0 matvec");
        }

        free(W); free(x); free(y); free(Wi); free(xi); free(xu);
        free(ws); free(trits); free(tscales); free(tpack); free(q4);
    }
}

/* ---------------- 4. Quantization fixtures and non-finite guards ---------------- */
static void test_guards_and_fixtures(void)
{
    printf("[4] Quantizer fixtures, non-finite guards and stacking contract\n");

    /* Ternary encoding fixture: 00=0, 01=+1, 11=-1 (2 bits / 4 per byte). */
    int8_t trits[8] = { 1, 0, -1, 0,  -1, -1, 1, 0 };
    uint8_t packed[2] = { 0, 0 };
    wubu_ternary_pack_2bit(trits, 8, packed);
    CHECK(packed[0] == 0x31u, "ternary pack fixture byte0=0x%02X", (unsigned)packed[0]);
    CHECK(packed[1] == 0x1Fu, "ternary pack fixture byte1=0x%02X", (unsigned)packed[1]);

    /* Ternary absmean scale: gamma = mean(|w|). */
    float wq[8] = { 1.0f, -2.0f, 0.0f, 0.5f, -0.5f, 2.0f, 1.0f, -1.0f };
    int8_t tq[8];
    float gamma = wubu_ternary_quantize_row(wq, 8, tq);
    CHECK_CLOSE(gamma, 1.0f, 1e-6, "ternary absmean gamma");
    CHECK(tq[0] == 1 && tq[1] == -1 && tq[2] == 0 && tq[3] == 0 &&
          tq[4] == 0 && tq[5] == 1 && tq[6] == 1 && tq[7] == -1,
          "ternary trit pattern");

    /* Non-finite inputs must zero the output, never propagate NaN. */
    float y[4] = { 42.0f, 42.0f, 42.0f, 42.0f };
    float bad_x[4] = { 1.0f, NAN, 2.0f, 3.0f };
    float scales_bad[1] = { NAN };

    float W4[4 * 4];
    for (int i = 0; i < 16; i++) W4[i] = 0.25f * (float)(i - 8);
    WuBuPackedMatrixF16 pm;
    CHECK(wubu_packed_f16_init(&pm, W4, 4, 4) == 0, "guard packed init");
    wubu_packed_f16_matvec(&pm, bad_x, y);
    CHECK(y[0] == 0.0f && y[1] == 0.0f && y[2] == 0.0f && y[3] == 0.0f,
          "packed f16 NaN x zeroes y");
    wubu_packed_f16_destroy(&pm);

    float W4_nan[16];
    memcpy(W4_nan, W4, sizeof(W4_nan));
    W4_nan[5] = INFINITY;
    CHECK(wubu_packed_f16_init(&pm, W4_nan, 4, 4) != 0, "packed init rejects non-finite");

    int8_t Wi4[16];
    for (int i = 0; i < 16; i++) Wi4[i] = (int8_t)(i - 8);
    int8_t xi4[4] = { 1, 2, 3, 4 };
    uint8_t xu4[4] = { 1, 2, 3, 4 };
    float y4[4] = { 7.0f, 7.0f, 7.0f, 7.0f };
    float ws4[4] = { 1.0f, 1.0f, 1.0f, 1.0f };

    wubu_int8_matvec_simd(Wi4, scales_bad, xi4, 1.0f, y4, 4, 4);
    CHECK(y4[0] == 0.0f && y4[1] == 0.0f && y4[2] == 0.0f && y4[3] == 0.0f,
          "int8 NaN scale zeroes y");

    y4[0] = y4[1] = y4[2] = y4[3] = 7.0f;
    wubu_u8_i8_matvec_simd(Wi4, ws4, xu4, NAN, 0, y4, 4, 4);
    CHECK(y4[0] == 0.0f && y4[1] == 0.0f && y4[2] == 0.0f && y4[3] == 0.0f,
          "u8_i8 NaN x_scale zeroes y");

    y4[0] = y4[1] = y4[2] = y4[3] = 7.0f;
    uint8_t tpack4[2] = { 0x55u, 0x55u };
    wubu_ternary_matvec_avx2(tpack4, ws4, bad_x, y4, 4, 4);
    CHECK(y4[0] == 0.0f && y4[1] == 0.0f && y4[2] == 0.0f && y4[3] == 0.0f,
          "ternary NaN x zeroes y");

    y4[0] = y4[1] = y4[2] = y4[3] = 7.0f;
    WuBuQ4_0Block q4b[1];
    wubu_q4_0_quantize_row(W4, 4, q4b);
    wubu_q4_0_matvec_simd(q4b, bad_x, y4, 4, 4);
    CHECK(y4[0] == 0.0f && y4[1] == 0.0f && y4[2] == 0.0f && y4[3] == 0.0f,
          "q4_0 NaN x zeroes y");

    /* Zero and NULL safety */
    wubu_int8_matvec_simd(Wi4, ws4, xi4, 1.0f, y4, 0, 4);
    CHECK(wubu_packed_f16_init(&pm, W4, 0, 4) != 0, "packed init rejects rows=0");
    CHECK(wubu_packed_f16_init(&pm, W4, 4, 0) != 0, "packed init rejects cols=0");
    CHECK(wubu_packed_f16_init(NULL, W4, 4, 4) != 0, "packed init rejects NULL pm");
    wubu_packed_f16_destroy(NULL);

    /* Stacking contract */
    WuBuRegisterStacking s256 = wubu_register_stacking_cost(256);
    CHECK(s256.f32_bytes == 1024u, "stack f32 bytes");
    CHECK(s256.reg4x16_bytes == 512u, "stack 4x16 bytes");
    CHECK(s256.reg8x8_sym_bytes == 32u * 12u, "stack 8x8 sym bytes");
    CHECK(s256.reg8x8_asym_bytes == 32u * 16u, "stack 8x8 asym bytes");
    CHECK(s256.divides_16cell_reg, "stack 16cell divisible");
    WuBuRegisterStacking s15 = wubu_register_stacking_cost(15);
    CHECK(s15.reg4x16_bytes == 32u, "stack n=15 regs");
    CHECK(s15.reg8x8_sym_bytes == 2u * 12u, "stack n=15 groups");
    CHECK(!s15.divides_16cell_reg, "stack n=15 not divisible");
}

/* ---------------- 5. Nest-level round trip ---------------- */
static void test_nest_level(void)
{
    printf("[5] WuBuRegister nest level: pack -> scale step -> unpack\n");
    WuBuRegisterCtx ctx;
    ctx.scale = 2.0f;
    WuBuNestLevel lvl = wubu_register_nest_level(&ctx);
    CHECK(strcmp(lvl.name, "WuBuRegister (4x f16 / 8x int8 in uint64_t)") == 0,
          "nest level name");
    CHECK(lvl.scale == WUBU_SCALE_REGISTER, "nest level scale kind");
    CHECK(wubu_invariant_check(&lvl.inv, 1e-9), "nest level invariant holds");

    float in[4] = { 1.5f, -2.25f, 0.5f, 3.0f };
    float out[4] = { 0, 0, 0, 0 };
    uint64_t inner = 0;
    int rc = wubu_nest_execute(&lvl, in, &inner, sizeof(inner), out);
    CHECK(rc == 0, "nest execute rc=%d", rc);
    for (int i = 0; i < 4; i++) {
        float expect = wubu_f16_to_f32(wubu_f32_to_f16(in[i] * ctx.scale));
        CHECK(out[i] == expect, "nest roundtrip lane %d %.9g vs %.9g",
              i, (double)out[i], (double)expect);
    }
    CHECK(lvl.calls == 1u, "nest call counter");
}

/* ---------------- 6. Fast f16 ladder and 8-lane helpers ---------------- */
static uint32_t f32_bits_from_float(float f)
{
    uint32_t b;
    memcpy(&b, &f, sizeof(b));
    return b;
}

static int is_f16_snan(uint16_t h)
{
    return (((h >> 10) & 0x1Fu) == 31u) && ((h & 0x3FFu) != 0u) &&
           ((h & 0x0200u) == 0u);
}

static void test_f16_fast_ladder(void)
{
    printf("[6] f16 fast ladder: exact branchless encoder, 8-lane widen/pack, "
           "f64/f128 ladder, byte order\n");

    /* 6a. All 65536 f16 patterns: widen (dispatch vs scalar), careful
     * round-trip, f64/f128 exactness, byte order. */
    uint64_t widen_mismatch = 0, roundtrip_mismatch = 0;
    uint64_t f64_mismatch = 0, f64_rt_mismatch = 0;
    uint64_t f128_rt_mismatch = 0, f128_value_mismatch = 0;
    uint64_t byte_mismatch = 0;
    for (uint32_t h = 0; h < 65536u; h++) {
        uint16_t h16 = (uint16_t)h;
        uint16_t in8[8];
        for (int i = 0; i < 8; i++) in8[i] = (uint16_t)(h16 + (uint16_t)i);
        float ws[8], wd[8];
        wubu_f16_widen8_scalar(in8, ws);
        wubu_f16_widen8_dispatch(in8, wd);
        for (int i = 0; i < 8; i++) {
            uint32_t bs = f32_bits_from_float(ws[i]);
            uint32_t bd = f32_bits_from_float(wd[i]);
            if (is_f16_snan(in8[i])) {
                /* F16C quiets sNaN; both must still be NaN with the sign kept. */
                if (!(isnan(ws[i]) && isnan(wd[i])) ||
                    ((bs ^ bd) & 0x80000000u) != 0u) widen_mismatch++;
            } else if (bs != bd) {
                widen_mismatch++;
            }
        }

        uint16_t rt = wubu_f16_from_f32_bits(wubu_f32_bits_from_f16(h16));
        if (rt != h16) roundtrip_mismatch++;
        uint16_t rt_fast = wubu_f16_bits_from_f32_fast(wubu_f32_bits_from_f16(h16));
        if (rt_fast != h16) roundtrip_mismatch++;

        uint64_t d_bits = wubu_f64_bits_from_f16(h16);
        double d = wubu_f16_to_f64(h16);
        float w = wubu_f16_to_f32(h16);
        if (isfinite(w)) {
            if (d != (double)w) f64_mismatch++;
        } else if (isinf(w)) {
            if (!(isinf(d) && (d > 0.0) == (w > 0.0f))) f64_mismatch++;
        } else if (!isnan(d)) {
            f64_mismatch++;
        }
        if (wubu_f16_bits_from_f64(d_bits) != h16) f64_rt_mismatch++;

#if defined(__SIZEOF_INT128__)
        wubu_u128 q_bits = wubu_f128_bits_from_f16(h16);
        if (wubu_f16_bits_from_f128(q_bits) != h16) f128_rt_mismatch++;
        if (isfinite(w)) {
            __float128 q = wubu_f16_to_f128(h16);
            if (q != (__float128)w) f128_value_mismatch++;
        }
#endif

        uint8_t bytes_le[2], bytes_be[2];
        uint16_t le = h16, be = h16;
        wubu_f16_to_bytes(h16, bytes_le, 0);
        wubu_f16_to_bytes(h16, bytes_be, 1);
        if (wubu_f16_from_bytes(bytes_le, 0) != le) byte_mismatch++;
        if (wubu_f16_from_bytes(bytes_be, 1) != be) byte_mismatch++;
        if (bytes_le[0] != (uint8_t)(h16 & 0xFFu) ||
            bytes_be[0] != (uint8_t)(h16 >> 8)) byte_mismatch++;
    }
    CHECK(widen_mismatch == 0, "widen8 dispatch vs scalar mismatches=%llu",
          (unsigned long long)widen_mismatch);
    CHECK(roundtrip_mismatch == 0, "f16 careful+fast roundtrip mismatches=%llu",
          (unsigned long long)roundtrip_mismatch);
    CHECK(f64_mismatch == 0, "f16->f64 value mismatches=%llu",
          (unsigned long long)f64_mismatch);
    CHECK(f64_rt_mismatch == 0, "f64->f16 roundtrip mismatches=%llu",
          (unsigned long long)f64_rt_mismatch);
#if defined(__SIZEOF_INT128__)
    CHECK(f128_rt_mismatch == 0, "f128->f16 roundtrip mismatches=%llu",
          (unsigned long long)f128_rt_mismatch);
    CHECK(f128_value_mismatch == 0, "f16->f128 value mismatches=%llu",
          (unsigned long long)f128_value_mismatch);
#endif
    CHECK(byte_mismatch == 0, "f16 byte-order mismatches=%llu",
          (unsigned long long)byte_mismatch);

    /* 6b. Explicit edge patterns: ties, signed zero, subnormals, overflow,
     * QNaN and SNaN. */
    CHECK(wubu_f16_bits_from_f32_fast(0x80000000u) == 0x8000u, "fast -0 sign");
    CHECK(wubu_f16_bits_from_f32_fast(0x3F801000u) == 0x3C00u, "fast tie-to-even down");
    CHECK(wubu_f16_bits_from_f32_fast(0x3F803000u) == 0x3C02u, "fast tie-to-even up");
    CHECK(wubu_f16_bits_from_f32_fast(0x477FE000u) == 0x7BFFu, "fast max finite");
    CHECK(wubu_f16_bits_from_f32_fast(0x477FF000u) == 0x7C00u, "fast overflow -> inf");
    CHECK(wubu_f16_bits_from_f32_fast(0x38800000u) == 0x0400u, "fast min normal");
    CHECK(wubu_f16_bits_from_f32_fast(0x33800000u) == 0x0001u, "fast min subnormal");
    CHECK(wubu_f16_bits_from_f32_fast(0x7F800001u) == 0x7C01u, "fast SNaN payload");
    CHECK(wubu_f16_bits_from_f32_fast(0x7FC02000u) == 0x7E01u, "fast QNaN payload");
    CHECK(wubu_f16_bits_from_f32_fast(0x7F800000u) == 0x7C00u, "fast +inf");

    /* 6c. 8-lane pack: dispatch (F16C when present) vs scalar on widened
     * patterns and on random finite floats. */
    uint64_t pack_mismatch = 0;
    uint64_t hw_mismatch = 0;
    for (uint32_t base = 0; base < 65536u; base += 8u) {
        uint16_t hs[8];
        for (int i = 0; i < 8; i++) hs[i] = (uint16_t)(base + (uint32_t)i);
        float fs[8], ws[8];
        wubu_f16_widen8_scalar(hs, fs);
        uint16_t hp_disp[8], hp_scalar[8];
        wubu_f16_pack8_dispatch(fs, hp_disp);
        wubu_f16_pack8_scalar(fs, hp_scalar);
        for (int i = 0; i < 8; i++) {
            if (is_f16_snan(hs[i])) {
                if (is_f16_snan(hp_disp[i]) || !isnan(wubu_f16_to_f32(hp_disp[i])))
                    pack_mismatch++;
            } else if (hp_disp[i] != hp_scalar[i]) {
                pack_mismatch++;
            }
        }
        wubu_f16_widen8_dispatch(hs, ws);
        (void)ws;
        /* Public header wrappers must be runtime-guarded: exercise them too. */
        float hw[8];
        wubu_f16_widen8(hs, hw);
        for (int i = 0; i < 8; i++) {
            int sr = is_f16_snan(hs[i]);
            if (!sr) {
                uint32_t a = f32_bits_from_float(hw[i]);
                uint32_t b = f32_bits_from_float(fs[i]);
                if (a != b) hw_mismatch++;
            }
        }
    }
    CHECK(pack_mismatch == 0, "pack8 dispatch vs scalar mismatches=%llu",
          (unsigned long long)pack_mismatch);

    /* 6c2. Public array helpers (runtime-guarded wrappers) over a tail length. */
    {
        uint16_t hin[37];
        float hf[37];
        uint16_t hout[37];
        for (size_t i = 0; i < 37; i++) hin[i] = (uint16_t)(0x3B00u + i * 7u);
        wubu_f16_widen_array(hin, hf, 37u);
        wubu_f16_pack_array(hf, hout, 37u);
        for (size_t i = 0; i < 37; i++) {
            if (wubu_f16_to_f32(hin[i]) != hf[i]) hw_mismatch++;
            if (wubu_f32_to_f16(hf[i]) != hout[i]) hw_mismatch++;
        }
    }
    CHECK(hw_mismatch == 0, "header 8-lane wrappers vs scalar mismatches=%llu",
          (unsigned long long)hw_mismatch);

    /* 6d. 8M random f32: branchless encoder must equal the careful encoder
     * bit-for-bit (includes random NaNs, subnormals and overflow). */
    uint64_t state = 0x243F6A8885A308D3ULL;
    uint64_t fast_mismatch = 0;
    const size_t n_random = 8000000u;
    for (size_t i = 0; i < n_random; i++) {
        uint32_t f = (uint32_t)(rng_next(&state) >> 32);
        if (wubu_f16_bits_from_f32_fast(f) != wubu_f16_from_f32_bits(f))
            fast_mismatch++;
    }
    CHECK(fast_mismatch == 0, "8M random f32 fast vs careful mismatches=%llu",
          (unsigned long long)fast_mismatch);

    /* 6e. Fast register pack path is bit-identical to the careful path for
     * 8M random f32 inputs (sanitized inside pack4). */
    wubu_register_set_f16_fast(false);
    uint64_t pack4_mismatch = 0;
    uint64_t pack_rand_state = 0xB7E151628AED2A6BULL;
    for (size_t i = 0; i < n_random / 4u; i++) {
        float v[4];
        for (int k = 0; k < 4; k++) {
            uint32_t b = (uint32_t)(rng_next(&pack_rand_state) >> 32);
            float f;
            memcpy(&f, &b, sizeof(f));
            v[k] = f;
        }
        uint64_t slow = wubu_reg_pack4_f16(v);
        wubu_register_set_f16_fast(true);
        uint64_t fast = wubu_reg_pack4_f16(v);
        wubu_register_set_f16_fast(false);
        if (slow != fast) pack4_mismatch++;
    }
    wubu_register_set_f16_fast(true);
    CHECK(pack4_mismatch == 0, "pack4 fast vs careful mismatches=%llu",
          (unsigned long long)pack4_mismatch);

    /* 6f. Fast dot path is bit-identical to the careful double-accumulated
     * path over 8M widened lanes. */
    uint64_t dot_mismatch = 0;
    uint64_t dot_state = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < n_random / 8u; i++) {
        uint64_t ra[2], rb[2];
        for (int r = 0; r < 2; r++) {
            float a4[4], b4[4];
            for (int k = 0; k < 4; k++) {
                a4[k] = (float)((double)(int32_t)(rng_next(&dot_state) >> 32) /
                                2147483648.0) * 100.0f;
                b4[k] = (float)((double)(int32_t)(rng_next(&dot_state) >> 32) /
                                2147483648.0) * 100.0f;
            }
            wubu_register_set_f16_fast(false);
            ra[r] = wubu_reg_pack4_f16(a4);
            rb[r] = wubu_reg_pack4_f16(b4);
        }
        wubu_register_set_f16_fast(false);
        float slow = wubu_reg_dot_f16(ra, rb, 8u);
        wubu_register_set_f16_fast(true);
        float fast = wubu_reg_dot_f16(ra, rb, 8u);
        wubu_register_set_f16_fast(false);
        if (slow != fast) dot_mismatch++;
    }
    wubu_register_set_f16_fast(true);
    CHECK(dot_mismatch == 0, "dot_f16 fast vs careful mismatches=%llu",
          (unsigned long long)dot_mismatch);

    /* 6f2. Every one of the 65,536 f16 patterns goes through the dot path
     * itself (including NaN, Inf, signed zero, subnormals and overflow) at
     * full-register (n=8) and tail (n=6) lengths. */
    uint64_t dot_pat_mismatch = 0;
    const uint16_t one_patterns[4] = { 0x3C00u, 0xBC00u, 0x3800u, 0x4000u };
    for (uint32_t h = 0; h < 65536u; h++) {
        uint64_t reg_a = 0, reg_b = 0;
        for (int k = 0; k < 4; k++) {
            reg_a |= (uint64_t)(uint16_t)h << (k * 16);
            reg_b |= (uint64_t)one_patterns[k] << (k * 16);
        }
        uint64_t regs_a[2] = { reg_a, reg_a };
        uint64_t regs_b[2] = { reg_b, reg_b };
        for (size_t n = 6u; n <= 8u; n += 2u) {
            wubu_register_set_f16_fast(false);
            float slow_p = wubu_reg_dot_f16(regs_a, regs_b, n);
            wubu_register_set_f16_fast(true);
            float fast_p = wubu_reg_dot_f16(regs_a, regs_b, n);
            wubu_register_set_f16_fast(false);
            if (slow_p != fast_p) dot_pat_mismatch++;
        }
    }
    wubu_register_set_f16_fast(true);
    CHECK(dot_pat_mismatch == 0, "dot_f16 all-65536-pattern mismatches=%llu",
          (unsigned long long)dot_pat_mismatch);

    /* 6f3. Random full-range f16 register pairs, mixing finite, NaN, Inf and
     * subnormals in one dot, over random lengths. */
    uint64_t dot_rand_mismatch = 0;
    uint64_t dot_rand_state = 0xD6E8FEB86659FD93ULL;
    for (int it = 0; it < 4096; it++) {
        uint64_t regs_a[3], regs_b[3];
        for (int r = 0; r < 3; r++) {
            uint64_t ra = 0, rb = 0;
            for (int k = 0; k < 4; k++) {
                ra |= (uint64_t)(uint16_t)(rng_next(&dot_rand_state) & 0xFFFFu) << (k * 16);
                rb |= (uint64_t)(uint16_t)(rng_next(&dot_rand_state) & 0xFFFFu) << (k * 16);
            }
            regs_a[r] = ra;
            regs_b[r] = rb;
        }
        size_t n = 1u + (size_t)(rng_next(&dot_rand_state) % 12u);
        wubu_register_set_f16_fast(false);
        float slow_r = wubu_reg_dot_f16(regs_a, regs_b, n);
        wubu_register_set_f16_fast(true);
        float fast_r = wubu_reg_dot_f16(regs_a, regs_b, n);
        wubu_register_set_f16_fast(false);
        if (slow_r != fast_r) dot_rand_mismatch++;
    }
    wubu_register_set_f16_fast(true);
    CHECK(dot_rand_mismatch == 0, "dot_f16 random full-range mismatches=%llu",
          (unsigned long long)dot_rand_mismatch);

    /* 6g. Optional exhaustive all-2^32 verification (test mode). */
    const char *exh = getenv("WUBU_F16_EXHAUSTIVE");
    if (exh && !(exh[0] == '0' && exh[1] == '\0')) {
        printf("       exhaustive all 2^32 f32 patterns...\n");
        uint64_t exh_mismatch = 0;
        for (uint64_t u = 0; u <= 0xFFFFFFFFull; u++) {
            uint32_t f = (uint32_t)u;
            if (wubu_f16_bits_from_f32_fast(f) != wubu_f16_from_f32_bits(f))
                exh_mismatch++;
        }
        CHECK(exh_mismatch == 0, "exhaustive 2^32 fast vs careful mismatches=%llu",
              (unsigned long long)exh_mismatch);
    }
}

/* ---------------- 7. f16 fast toggle is thread-local ---------------- */
static void *toggle_worker(void *arg)
{
    (void)arg;
    wubu_register_set_f16_fast(true);
    return NULL;
}

static void test_f16_toggle_thread_local(void)
{
    printf("[7] f16 fast toggle is thread-local (no cross-thread race)\n");
    pthread_t th;
    wubu_register_set_f16_fast(false);
    int crc = pthread_create(&th, NULL, toggle_worker, NULL);
    CHECK(crc == 0, "toggle worker pthread_create rc=%d", crc);
    if (crc == 0) pthread_join(th, NULL);
    CHECK(wubu_register_f16_fast() == false,
          "other thread's toggle change leaked into this thread");
    wubu_register_set_f16_fast(true);
}

int main(void)
{
    test_f16_conversion();
    test_register_packs();
    test_matvec_oracles();
    test_guards_and_fixtures();
    test_nest_level();
    test_f16_fast_ladder();
    test_f16_toggle_thread_local();

    printf("\ntest_register: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
