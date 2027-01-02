/*
 * wubu_cabac.c -- CABAC binary arithmetic coder with context modelling.
 *
 * Ported into the live tree from WuBuMath/src/math/wubu_cabac.c (G6 lane:
 * hyperbolic residual VQ codec). The probability state machine is geometric:
 * state s models an LPS ratio r = 0.918^s in Q16 fixed point (state 0 is a
 * coin flip, state 63 is near-deterministic). All coder state is carried in
 * the encoder/decoder structs so multiple streams can be coded concurrently.
 */
#include "wubu_cabac.h"
#include <string.h>

static const uint8_t cabac_trans_lps[64] = {
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12,
    13, 13, 15, 15, 16, 17, 18, 18, 19, 20, 22, 24, 24, 25, 27, 28,
    29, 31, 32, 34, 35, 37, 38, 40, 42, 43, 45, 46, 48, 49, 51, 52,
    53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 62, 63, 63, 63, 63, 63
};

static const uint8_t cabac_trans_mps[64] = {
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
    50, 50, 51, 51, 52, 52, 53, 53, 54, 54, 55, 55, 56, 56, 57, 57
};

static const uint32_t cabac_rq16[64] = {
    0x8000u, 0x7581u, 0x6BDEu, 0x6306u, 0x5AE7u, 0x5373u, 0x4C9Bu, 0x4653u,
    0x408Eu, 0x3B43u, 0x3667u, 0x31F1u, 0x2DD9u, 0x2A16u, 0x26A3u, 0x2378u,
    0x208Fu, 0x1DE4u, 0x1B70u, 0x1930u, 0x171Fu, 0x153Au, 0x137Cu, 0x11E3u,
    0x106Cu, 0x0F13u, 0x0DD6u, 0x0CB4u, 0x0BA9u, 0x0AB4u, 0x09D4u, 0x0905u,
    0x0848u, 0x079Au, 0x06FAu, 0x0668u, 0x05E1u, 0x0566u, 0x04F5u, 0x048Cu,
    0x042Du, 0x03D5u, 0x0385u, 0x033Bu, 0x02F7u, 0x02B9u, 0x0280u, 0x024Bu,
    0x021Bu, 0x01EFu, 0x01C6u, 0x01A1u, 0x017Fu, 0x015Fu, 0x0142u, 0x0128u,
    0x0110u, 0x00F9u, 0x00E5u, 0x00D2u, 0x00C1u, 0x00B1u, 0x00A2u, 0x0095u
};

#define WUBU_CABAC_RC_TOP (1u << 24)

static void cabac_enc_put(WuBuCabacEnc *c, uint8_t b)
{
    if (c->pos < c->cap) c->buf[c->pos] = b;
    c->pos++;
}

static void cabac_enc_shift_low(WuBuCabacEnc *c)
{
    if ((uint32_t)c->low < (uint32_t)0xFF000000u ||
        (int)(c->low >> 32) != 0) {
        uint8_t carry = (uint8_t)(c->low >> 32);
        uint8_t temp = c->cache;
        do {
            cabac_enc_put(c, (uint8_t)(temp + carry));
            temp = 0xFF;
        } while (--c->carry_count != 0);
        c->cache = (uint8_t)((uint32_t)c->low >> 24);
    }
    c->carry_count++;
    c->low = (uint32_t)c->low << 8;
}

void wubu_cabac_enc_init(WuBuCabacEnc *e, uint8_t *buf, size_t cap)
{
    if (!e) return;
    memset(e, 0, sizeof(*e));
    e->buf = buf;
    e->cap = cap;
    e->range = 0xFFFFFFFFu;
    e->carry_count = 1u;
}

void wubu_cabac_enc_bin(WuBuCabacEnc *e, WuBuCabacContext *ctx, int bin_val)
{
    if (!e || !ctx) return;
    uint32_t rlps = (uint32_t)(((uint64_t)e->range * cabac_rq16[ctx->state & 63u]) >> 16);
    uint32_t rmps = e->range - rlps;
    if (bin_val != ctx->mps) {
        e->low += rmps;
        e->range = rlps ? rlps : 1u;
        if (ctx->state == 0u) ctx->mps = (uint8_t)(!ctx->mps);
        ctx->state = cabac_trans_lps[ctx->state & 63u];
    } else {
        e->range = rmps ? rmps : 1u;
        ctx->state = cabac_trans_mps[ctx->state & 63u];
    }
    while (e->range < WUBU_CABAC_RC_TOP) {
        cabac_enc_shift_low(e);
        e->range <<= 8;
    }
}

void wubu_cabac_enc_bypass(WuBuCabacEnc *e, int bin_val)
{
    if (!e) return;
    uint32_t half = e->range >> 1;
    if (bin_val) e->low += half;
    e->range = half ? half : 1u;
    while (e->range < WUBU_CABAC_RC_TOP) {
        cabac_enc_shift_low(e);
        e->range <<= 8;
    }
}

long wubu_cabac_enc_finish(WuBuCabacEnc *e)
{
    if (!e) return -1;
    for (int i = 0; i < 5; i++) cabac_enc_shift_low(e);
    return (long)e->pos;
}

void wubu_cabac_ctx_init(WuBuCabacContext *ctx, int n_contexts, int init_state)
{
    if (!ctx) return;
    for (int i = 0; i < n_contexts; i++) {
        ctx[i].state = (uint8_t)(init_state % 64);
        ctx[i].mps = 0u;
    }
}

static uint8_t cabac_dec_in(WuBuCabacDec *d)
{
    uint8_t b = 0u;
    if (d->pos < d->cap) b = d->buf[d->pos];
    d->pos++;
    return b;
}

void wubu_cabac_dec_init(WuBuCabacDec *d, const uint8_t *buf, size_t bytes)
{
    if (!d) return;
    memset(d, 0, sizeof(*d));
    d->buf = buf;
    d->cap = bytes;
    d->range = 0xFFFFFFFFu;
    /* The encoder's initial cache flushes as 0x00 before the first payload
     * byte, so skip one byte and then prime the code register with 4 bytes. */
    (void)cabac_dec_in(d);
    for (int i = 0; i < 4; i++)
        d->code = (d->code << 8) | (uint32_t)cabac_dec_in(d);
}

static void cabac_dec_normalize(WuBuCabacDec *d)
{
    while (d->range < WUBU_CABAC_RC_TOP) {
        d->code = (d->code << 8) | (uint32_t)cabac_dec_in(d);
        d->range <<= 8;
    }
}

int wubu_cabac_dec_bin(WuBuCabacDec *d, WuBuCabacContext *ctx)
{
    if (!d || !ctx) return 0;
    uint32_t rlps = (uint32_t)(((uint64_t)d->range * cabac_rq16[ctx->state & 63u]) >> 16);
    uint32_t rmps = d->range - rlps;
    int bin;
    if (d->code < rmps) {
        bin = ctx->mps;
        d->range = rmps ? rmps : 1u;
        ctx->state = cabac_trans_mps[ctx->state & 63u];
    } else {
        bin = !ctx->mps;
        d->code -= rmps;
        d->range = rlps ? rlps : 1u;
        if (ctx->state == 0u) ctx->mps = (uint8_t)(!ctx->mps);
        ctx->state = cabac_trans_lps[ctx->state & 63u];
    }
    cabac_dec_normalize(d);
    return bin;
}

int wubu_cabac_dec_bypass(WuBuCabacDec *d)
{
    if (!d) return 0;
    uint32_t half = d->range >> 1;
    int bin;
    if (d->code >= half) {
        bin = 1;
        d->code -= half;
    } else {
        bin = 0;
    }
    d->range = half ? half : 1u;
    cabac_dec_normalize(d);
    return bin;
}

long wubu_cabac_dec_finish(WuBuCabacDec *d)
{
    return d ? (long)d->pos : -1;
}
