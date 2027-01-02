/* wubu_cabac.h -- CABAC binary arithmetic coder with context modelling.
 *
 * Ported from WuBuMath/src/math/wubu_cabac.c into the live tree (G6 lake
 * "hyperbolic residual VQ codec"). State lives inside the encoder/decoder so
 * the coder is reentrant. The probability state machine is geometric:
 * state s models an LPS ratio r = 0.918^s in Q16 fixed point.
 */
#ifndef WUBU_CABAC_H
#define WUBU_CABAC_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint8_t state; /* 0..63 probability state index */
    uint8_t mps;   /* most probable symbol          */
} WuBuCabacContext;

typedef struct {
    uint64_t low;
    uint32_t range;
    uint8_t  cache;
    uint64_t carry_count;
    uint8_t *buf;
    size_t   cap;
    size_t   pos;
} WuBuCabacEnc;

typedef struct {
    uint32_t code;
    uint32_t range;
    const uint8_t *buf;
    size_t   cap;
    size_t   pos;
} WuBuCabacDec;

void wubu_cabac_enc_init(WuBuCabacEnc *e, uint8_t *buf, size_t cap);
void wubu_cabac_enc_bin(WuBuCabacEnc *e, WuBuCabacContext *ctx, int bin_val);
void wubu_cabac_enc_bypass(WuBuCabacEnc *e, int bin_val);
long wubu_cabac_enc_finish(WuBuCabacEnc *e);

void wubu_cabac_ctx_init(WuBuCabacContext *ctx, int n_contexts, int init_state);

void wubu_cabac_dec_init(WuBuCabacDec *d, const uint8_t *buf, size_t bytes);
int  wubu_cabac_dec_bin(WuBuCabacDec *d, WuBuCabacContext *ctx);
int  wubu_cabac_dec_bypass(WuBuCabacDec *d);
long wubu_cabac_dec_finish(WuBuCabacDec *d);

#ifdef __cplusplus
}
#endif
#endif
