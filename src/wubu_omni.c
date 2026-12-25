/*
 * wubu_omni.c — Omni ~ WuBu ~ Multimodal + WuBuZephyr Pure-C11 Foundation
 *
 * Pure C11 (libc + libm only). Zero external dependencies, zero version coding,
 * zero hardcoded manifold constants.
 */
#include "wubu_omni.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef WUBU_OMNI_PI
#define WUBU_OMNI_PI 3.14159265358979323846
#endif

/* Deterministic splitmix64 PRNG for parameter initialization */
static uint64_t omni_splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float omni_rand_uniform(uint64_t *state, float lo, float hi)
{
    uint64_t r = omni_splitmix64(state);
    double u = (double)(r >> 11) * (1.0 / 9007199254740992.0);
    return lo + (hi - lo) * (float)u;
}

static float omni_clampf(float x, float lo, float hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

static double omni_clampd(double x, double lo, double hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 1. Reserved Omni Control Tokens (OMNI-001)
 * ═══════════════════════════════════════════════════════════════════════════ */

const char *wubu_omni_ctrl_token_name(uint32_t tok_id)
{
    switch (tok_id) {
        case WUBU_TOK_MOD_TEXT:          return "<|mod:text|>";
        case WUBU_TOK_MOD_IMG:           return "<|mod:img|>";
        case WUBU_TOK_MOD_ZEPHYR:        return "<|mod:zephyr|>";
        case WUBU_TOK_MOD_RAW_AUDIO:     return "<|mod:raw_audio|>";
        case WUBU_TOK_MOD_VIDEO:         return "<|mod:video|>";
        case WUBU_TOK_MOD_ACTION:        return "<|mod:action|>";
        case WUBU_TOK_END_MOD:           return "<|end_mod|>";
        case WUBU_TOK_ZEPHYR_TILE_START: return "<|zephyr_tile_start|>";
        case WUBU_TOK_ZEPHYR_TILE_END:   return "<|zephyr_tile_end|>";
        case WUBU_TOK_FRAME_TICK:        return "<|frame_tick|>";
        case WUBU_TOK_SPEAKER_TURN:      return "<|speaker_turn|>";
        case WUBU_TOK_STREAM_SYNC:       return "<|stream_sync|>";
        case WUBU_TOK_EOT:               return "<|eot|>";
        case WUBU_TOK_BOS:               return "<|bos|>";
        case WUBU_TOK_PAD:               return "<|pad|>";
        default:
            if (tok_id >= WUBU_OMNI_CTRL_BASE && tok_id < WUBU_OMNI_VOCAB_SIZE)
                return "<|omni_reserved|>";
            return "<|byte|>";
    }
}

bool wubu_omni_is_ctrl_token(uint32_t tok_id)
{
    return tok_id >= WUBU_OMNI_CTRL_BASE && tok_id < WUBU_OMNI_VOCAB_SIZE;
}

const char *wubu_omni_modality_name(WuBuModalityId mod)
{
    switch (mod) {
        case WUBU_MOD_TEXT:         return "text";
        case WUBU_MOD_IMAGE:        return "image";
        case WUBU_MOD_ZEPHYR_AUDIO: return "zephyr_audio";
        case WUBU_MOD_RAW_AUDIO:    return "raw_audio";
        case WUBU_MOD_VIDEO:        return "video";
        case WUBU_MOD_ACTION:       return "action";
        default:                    return "unknown";
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 2. Unified Typed Token-Stream Envelope & NaViT Packing (OMNI-002, OMNI-007)
 * ═══════════════════════════════════════════════════════════════════════════ */

int wubu_omni_stream_init(WuBuOmniStream *s, size_t init_cap, size_t arena_cap)
{
    if (!s) return -1;
    memset(s, 0, sizeof(*s));
    if (init_cap > 0) {
        s->tokens = (WuBuOmniToken *)calloc(init_cap, sizeof(WuBuOmniToken));
        if (!s->tokens) return -1;
        s->cap = init_cap;
    }
    if (arena_cap > 0) {
        s->arena = (float *)calloc(arena_cap, sizeof(float));
        if (!s->arena) {
            free(s->tokens);
            memset(s, 0, sizeof(*s));
            return -1;
        }
        s->arena_cap = arena_cap;
    }
    return 0;
}

void wubu_omni_stream_reset(WuBuOmniStream *s)
{
    if (!s) return;
    s->len = 0;
    s->arena_len = 0;
}

void wubu_omni_stream_free(WuBuOmniStream *s)
{
    if (!s) return;
    free(s->tokens);
    free(s->arena);
    memset(s, 0, sizeof(*s));
}

static int omni_stream_ensure_tok(WuBuOmniStream *s, size_t need)
{
    if (s->len + need <= s->cap) return 0;
    size_t ncap = s->cap ? s->cap * 2u : 64u;
    while (ncap < s->len + need) ncap *= 2u;
    WuBuOmniToken *nt = (WuBuOmniToken *)realloc(s->tokens, ncap * sizeof(WuBuOmniToken));
    if (!nt) return -1;
    s->tokens = nt;
    s->cap = ncap;
    return 0;
}

static int omni_stream_ensure_arena(WuBuOmniStream *s, size_t need)
{
    if (s->arena_len + need <= s->arena_cap) return 0;
    size_t ncap = s->arena_cap ? s->arena_cap * 2u : 1024u;
    while (ncap < s->arena_len + need) ncap *= 2u;
    float *na = (float *)malloc(ncap * sizeof(float));
    if (!na) return -1;
    if (s->arena && s->arena_len > 0u) {
        memcpy(na, s->arena, s->arena_len * sizeof(float));
        for (size_t i = 0; i < s->len; i++) {
            if (s->tokens[i].continuous != NULL) {
                ptrdiff_t off = s->tokens[i].continuous - s->arena;
                if (off >= 0 && (size_t)off < s->arena_len)
                    s->tokens[i].continuous = na + off;
            }
        }
    }
    free(s->arena);
    s->arena = na;
    s->arena_cap = ncap;
    return 0;
}

int wubu_omni_stream_push_discrete(WuBuOmniStream *s, WuBuModalityId mod,
                                    uint32_t span_id, uint32_t item_id,
                                    uint32_t discrete_id, WuBuOmniCoord coord)
{
    if (!s || (unsigned)mod >= WUBU_MOD_COUNT) return -1;
    if (omni_stream_ensure_tok(s, 1u) != 0) return -1;
    WuBuOmniToken *tk = &s->tokens[s->len++];
    tk->modality = mod;
    tk->span_id = span_id;
    tk->item_id = item_id;
    tk->discrete_id = discrete_id;
    tk->continuous = NULL;
    tk->continuous_dim = 0u;
    tk->coord = coord;
    return 0;
}

int wubu_omni_stream_push_continuous(WuBuOmniStream *s, WuBuModalityId mod,
                                      uint32_t span_id, uint32_t item_id,
                                      const float *vec, uint32_t dim,
                                      WuBuOmniCoord coord)
{
    if (!s || !vec || dim == 0u || (unsigned)mod >= WUBU_MOD_COUNT) return -1;
    if (omni_stream_ensure_tok(s, 1u) != 0) return -1;
    if (omni_stream_ensure_arena(s, (size_t)dim) != 0) return -1;
    float *dst = s->arena + s->arena_len;
    memcpy(dst, vec, (size_t)dim * sizeof(float));
    s->arena_len += (size_t)dim;
    WuBuOmniToken *tk = &s->tokens[s->len++];
    tk->modality = mod;
    tk->span_id = span_id;
    tk->item_id = item_id;
    tk->discrete_id = 0u;
    tk->continuous = dst;
    tk->continuous_dim = dim;
    tk->coord = coord;
    return 0;
}

int wubu_omni_pack_streams(const WuBuOmniStream *inputs, size_t n_inputs,
                           size_t max_tokens, WuBuOmniStream *packed_out)
{
    if (!inputs || !packed_out || max_tokens == 0u) return -1;
    wubu_omni_stream_reset(packed_out);
    int packed_items = 0;
    uint32_t next_span_base = 0u;
    for (size_t i = 0; i < n_inputs; i++) {
        const WuBuOmniStream *in = &inputs[i];
        if (packed_out->len + in->len > max_tokens) continue;
        uint32_t max_span_seen = 0u;
        for (size_t j = 0; j < in->len; j++) {
            const WuBuOmniToken *tk = &in->tokens[j];
            if (tk->span_id > max_span_seen) max_span_seen = tk->span_id;
            uint32_t mapped_span = next_span_base + tk->span_id;
            int rc;
            if (tk->continuous && tk->continuous_dim > 0u) {
                rc = wubu_omni_stream_push_continuous(
                    packed_out, tk->modality, mapped_span, (uint32_t)packed_items,
                    tk->continuous, tk->continuous_dim, tk->coord);
            } else {
                rc = wubu_omni_stream_push_discrete(
                    packed_out, tk->modality, mapped_span, (uint32_t)packed_items,
                    tk->discrete_id, tk->coord);
            }
            if (rc != 0) return -1;
        }
        next_span_base += max_span_seen + 1u;
        packed_items++;
    }
    return packed_items;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 3. Span-Aware Attention Mask Builder (OMNI-022, OMNI-034, OMNI-007)
 * ═══════════════════════════════════════════════════════════════════════════ */

int wubu_omni_build_attn_mask(const WuBuOmniToken *tokens, size_t T,
                              uint8_t *mask_out)
{
    if (!tokens || !mask_out || T == 0u) return -1;
    for (size_t q = 0; q < T; q++) {
        const WuBuOmniToken *tq = &tokens[q];
        uint8_t *row = mask_out + q * T;
        for (size_t k = 0; k < T; k++) {
            const WuBuOmniToken *tk = &tokens[k];
            /* OMNI-007: strict cross-item NaViT isolation */
            if (tq->item_id != tk->item_id) {
                row[k] = 0u;
                continue;
            }
            /* Same span: modality-specific intra-span mask */
            if (tq->span_id == tk->span_id && tq->modality == tk->modality) {
                if (tq->modality == WUBU_MOD_IMAGE) {
                    /* OMNI-022: bidirectional intra-image attention */
                    row[k] = 1u;
                } else if (tq->modality == WUBU_MOD_ZEPHYR_AUDIO) {
                    /* OMNI-034: time-column causal, frequency-bidirectional */
                    row[k] = (tk->coord.x <= tq->coord.x) ? 1u : 0u;
                } else if (tq->modality == WUBU_MOD_VIDEO) {
                    /* Frame-causal, intra-frame spatial bidirectional */
                    row[k] = (tk->coord.t <= tq->coord.t) ? 1u : 0u;
                } else {
                    row[k] = (k <= q) ? 1u : 0u;
                }
            } else {
                /* Cross-span within same item: causal */
                row[k] = (k <= q) ? 1u : 0u;
            }
        }
    }
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 4. 2D Axial MRoPE & 3D Time-Aligned Geodesic TMRoPE (OMNI-016, OMNI-046)
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_omni_tmrope_default_cfg(WuBuOmniTMRoPECfg *cfg)
{
    if (!cfg) return;
    cfg->theta_base = 10000.0;
    cfg->scale_t = 1.0;
    cfg->scale_y = 1.0;
    cfg->scale_x = 1.0;
    cfg->pairs_t = 0u; /* auto-split head_dim / 2 across (t, y, x) */
    cfg->pairs_y = 0u;
    cfg->pairs_x = 0u;
}

static void tmrope_resolve_pairs(const WuBuOmniTMRoPECfg *cfg, uint32_t head_dim,
                                 uint32_t *pt, uint32_t *py, uint32_t *px)
{
    uint32_t total_pairs = head_dim / 2u;
    if (cfg->pairs_t + cfg->pairs_y + cfg->pairs_x > 0u) {
        *pt = cfg->pairs_t;
        *py = cfg->pairs_y;
        *px = cfg->pairs_x;
        if (*pt + *py + *px > total_pairs) {
            uint32_t excess = (*pt + *py + *px) - total_pairs;
            if (*px >= excess) { *px -= excess; excess = 0; }
            else { excess -= *px; *px = 0; }
            if (*py >= excess) { *py -= excess; excess = 0; }
            else { excess -= *py; *py = 0; }
            if (*pt >= excess) { *pt -= excess; } else { *pt = 0; }
        }
        return;
    }
    /* Auto split: roughly 1/3 each, remainder to x (time/STFT axis) */
    uint32_t base = total_pairs / 3u;
    uint32_t rem  = total_pairs - 3u * base;
    *pt = base;
    *py = base + (rem >= 2u ? 1u : 0u);
    *px = base + (rem >= 1u ? 1u : 0u);
}

static void tmrope_rotate_pairs(const float *in, float *out,
                                uint32_t pair_start, uint32_t n_pairs,
                                double pos, double theta_base, double sign)
{
    if (n_pairs == 0u) return;
    double denom_scale = (n_pairs > 1u) ? (double)n_pairs : 1.0;
    for (uint32_t p = 0; p < n_pairs; p++) {
        double freq = pow(theta_base, -(double)p / denom_scale);
        double ang  = sign * pos * freq;
        double c    = cos(ang);
        double s    = sin(ang);
        uint32_t i0 = 2u * (pair_start + p);
        uint32_t i1 = i0 + 1u;
        double a = (double)in[i0];
        double b = (double)in[i1];
        out[i0] = (float)(a * c - b * s);
        out[i1] = (float)(a * s + b * c);
    }
}

void wubu_omni_tmrope_apply(const WuBuOmniTMRoPECfg *cfg,
                            const WuBuOmniCoord *coord,
                            uint32_t head_dim,
                            const float *in, float *out)
{
    if (!cfg || !coord || !in || !out || head_dim == 0u) return;
    if (in != out) memcpy(out, in, (size_t)head_dim * sizeof(float));
    uint32_t pt = 0u, py = 0u, px = 0u;
    tmrope_resolve_pairs(cfg, head_dim, &pt, &py, &px);
    double tb = cfg->theta_base > 1.0 ? cfg->theta_base : 10000.0;
    tmrope_rotate_pairs(in, out, 0u,      pt, (double)coord->t * cfg->scale_t, tb, 1.0);
    tmrope_rotate_pairs(in, out, pt,      py, (double)coord->y * cfg->scale_y, tb, 1.0);
    tmrope_rotate_pairs(in, out, pt + py, px, (double)coord->x * cfg->scale_x, tb, 1.0);
}

void wubu_omni_tmrope_backward(const WuBuOmniTMRoPECfg *cfg,
                               const WuBuOmniCoord *coord,
                               uint32_t head_dim,
                               const float *d_out, float *d_in)
{
    if (!cfg || !coord || !d_out || !d_in || head_dim == 0u) return;
    if (d_out != d_in) memcpy(d_in, d_out, (size_t)head_dim * sizeof(float));
    uint32_t pt = 0u, py = 0u, px = 0u;
    tmrope_resolve_pairs(cfg, head_dim, &pt, &py, &px);
    double tb = cfg->theta_base > 1.0 ? cfg->theta_base : 10000.0;
    /* Transpose of orthogonal rotation R(theta) is R(-theta) */
    tmrope_rotate_pairs(d_out, d_in, 0u,      pt, (double)coord->t * cfg->scale_t, tb, -1.0);
    tmrope_rotate_pairs(d_out, d_in, pt,      py, (double)coord->y * cfg->scale_y, tb, -1.0);
    tmrope_rotate_pairs(d_out, d_in, pt + py, px, (double)coord->x * cfg->scale_x, tb, -1.0);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 5. 16px-Aligned NaViT/AnyRes Patchifier + Shared Vision+Zephyr Stem + Router
 *    (OMNI-017, OMNI-018, OMNI-006)
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_omni_patch_default_cfg(WuBuOmniPatchCfg *cfg)
{
    if (!cfg) return;
    cfg->patch_size     = 16u;
    cfg->align_multiple = 16u;
    cfg->max_patches    = 4096u;
    cfg->unshuffle_r    = 2u;
}

void wubu_omni_align_dims(uint32_t H, uint32_t W, uint32_t align_multiple,
                          uint32_t *out_H, uint32_t *out_W)
{
    uint32_t a = align_multiple > 0u ? align_multiple : 16u;
    uint32_t ah = ((H + a / 2u) / a) * a;
    uint32_t aw = ((W + a / 2u) / a) * a;
    if (ah < a) ah = a;
    if (aw < a) aw = a;
    if (out_H) *out_H = ah;
    if (out_W) *out_W = aw;
}

int wubu_omni_patchify_rgb(const WuBuOmniPatchCfg *cfg,
                           const uint8_t *rgb, uint32_t H, uint32_t W,
                           WuBuModalityId mod, uint32_t span_id,
                           uint32_t item_id, int32_t time_index,
                           WuBuOmniStream *stream_out)
{
    if (!cfg || !rgb || !stream_out || H == 0u || W == 0u) return -1;
    uint32_t ps = cfg->patch_size > 0u ? cfg->patch_size : 16u;
    uint32_t ah = 0u, aw = 0u;
    wubu_omni_align_dims(H, W, cfg->align_multiple ? cfg->align_multiple : ps, &ah, &aw);
    uint32_t ny = ah / ps;
    uint32_t nx = aw / ps;
    if (ny == 0u) ny = 1u;
    if (nx == 0u) nx = 1u;
    uint32_t pdim = 3u * ps * ps;
    float *pbuf = (float *)malloc((size_t)pdim * sizeof(float));
    if (!pbuf) return -1;

    int emitted = 0;
    for (uint32_t py = 0; py < ny; py++) {
        for (uint32_t px = 0; px < nx; px++) {
            if (cfg->max_patches > 0u && (uint32_t)emitted >= cfg->max_patches)
                break;
            size_t idx = 0u;
            for (uint32_t dy = 0; dy < ps; dy++) {
                /* Nearest-aligned coordinate mapping into source (H, W) */
                uint32_t sy = (uint32_t)(((uint64_t)(py * ps + dy) * H) / ah);
                if (sy >= H) sy = H - 1u;
                for (uint32_t dx = 0; dx < ps; dx++) {
                    uint32_t sx = (uint32_t)(((uint64_t)(px * ps + dx) * W) / aw);
                    if (sx >= W) sx = W - 1u;
                    const uint8_t *p = rgb + ((size_t)sy * W + sx) * 3u;
                    pbuf[idx++] = (float)p[0] * (1.0f / 255.0f);
                    pbuf[idx++] = (float)p[1] * (1.0f / 255.0f);
                    pbuf[idx++] = (float)p[2] * (1.0f / 255.0f);
                }
            }
            WuBuOmniCoord coord = { time_index, (int32_t)py, (int32_t)px };
            if (wubu_omni_stream_push_continuous(stream_out, mod, span_id, item_id,
                                                 pbuf, pdim, coord) != 0) {
                free(pbuf);
                return -1;
            }
            emitted++;
        }
        if (cfg->max_patches > 0u && (uint32_t)emitted >= cfg->max_patches)
            break;
    }
    free(pbuf);
    return emitted;
}

int wubu_vision_zephyr_stem_init(WuBuVisionZephyrStem *stem,
                                 uint32_t patch_size, uint32_t unshuffle_r,
                                 uint32_t d_model, uint64_t seed)
{
    if (!stem || patch_size == 0u || unshuffle_r == 0u || d_model == 0u) return -1;
    if ((patch_size % unshuffle_r) != 0u) return -1;
    memset(stem, 0, sizeof(*stem));
    stem->patch_size  = patch_size;
    stem->unshuffle_r = unshuffle_r;
    stem->stem_in_dim = 3u * unshuffle_r * unshuffle_r;
    stem->d_model     = d_model;
    stem->w_proj = (float *)calloc((size_t)d_model * stem->stem_in_dim, sizeof(float));
    stem->b_proj = (float *)calloc((size_t)d_model, sizeof(float));
    if (!stem->w_proj || !stem->b_proj) {
        wubu_vision_zephyr_stem_free(stem);
        return -1;
    }
    uint64_t st = seed ? seed : 0x577542754F6D6E69ULL;
    float scale = 1.0f / sqrtf((float)stem->stem_in_dim);
    for (size_t i = 0; i < (size_t)d_model * stem->stem_in_dim; i++)
        stem->w_proj[i] = omni_rand_uniform(&st, -scale, scale);
    return 0;
}

void wubu_vision_zephyr_stem_free(WuBuVisionZephyrStem *stem)
{
    if (!stem) return;
    free(stem->w_proj);
    free(stem->b_proj);
    memset(stem, 0, sizeof(*stem));
}

/* Compute 2x2 (r x r) pixel-unshuffle pooled feature u[3*r*r] from patch[ps*ps*3] */
static void vision_zephyr_unshuffle_pool(const WuBuVisionZephyrStem *stem,
                                         const float *patch, float *u)
{
    const uint32_t ps = stem->patch_size;
    const uint32_t r  = stem->unshuffle_r;
    const uint32_t ny = ps / r;
    const uint32_t nx = ps / r;
    const float inv_n = 1.0f / (float)(ny * nx);
    memset(u, 0, (size_t)stem->stem_in_dim * sizeof(float));
    for (uint32_t cy = 0; cy < ny; cy++) {
        for (uint32_t cx = 0; cx < nx; cx++) {
            for (uint32_t sy = 0; sy < r; sy++) {
                uint32_t y = cy * r + sy;
                for (uint32_t sx = 0; sx < r; sx++) {
                    uint32_t x = cx * r + sx;
                    const float *px = patch + ((size_t)y * ps + x) * 3u;
                    size_t ubase = ((size_t)sy * r + sx) * 3u;
                    u[ubase + 0u] += px[0];
                    u[ubase + 1u] += px[1];
                    u[ubase + 2u] += px[2];
                }
            }
        }
    }
    for (uint32_t k = 0; k < stem->stem_in_dim; k++) u[k] *= inv_n;
}

void wubu_vision_zephyr_stem_forward(const WuBuVisionZephyrStem *stem,
                                     const float *patch, float *out)
{
    if (!stem || !patch || !out) return;
    float *u = (float *)malloc((size_t)stem->stem_in_dim * sizeof(float));
    if (!u) return;
    vision_zephyr_unshuffle_pool(stem, patch, u);
    for (uint32_t d = 0; d < stem->d_model; d++) {
        const float *wrow = stem->w_proj + (size_t)d * stem->stem_in_dim;
        double acc = (double)stem->b_proj[d];
        for (uint32_t k = 0; k < stem->stem_in_dim; k++)
            acc += (double)wrow[k] * (double)u[k];
        out[d] = (float)acc;
    }
    free(u);
}

void wubu_vision_zephyr_stem_backward(const WuBuVisionZephyrStem *stem,
                                      const float *patch, const float *d_out,
                                      float *d_patch,
                                      double *d_w_proj, double *d_b_proj)
{
    if (!stem || !patch || !d_out) return;
    float *u   = (float *)malloc((size_t)stem->stem_in_dim * sizeof(float));
    double *du = (double *)calloc((size_t)stem->stem_in_dim, sizeof(double));
    if (!u || !du) { free(u); free(du); return; }
    vision_zephyr_unshuffle_pool(stem, patch, u);

    for (uint32_t d = 0; d < stem->d_model; d++) {
        double g = (double)d_out[d];
        if (d_b_proj) d_b_proj[d] += g;
        const float *wrow = stem->w_proj + (size_t)d * stem->stem_in_dim;
        double *dwrow = d_w_proj ? (d_w_proj + (size_t)d * stem->stem_in_dim) : NULL;
        for (uint32_t k = 0; k < stem->stem_in_dim; k++) {
            if (dwrow) dwrow[k] += g * (double)u[k];
            du[k] += g * (double)wrow[k];
        }
    }

    if (d_patch) {
        const uint32_t ps = stem->patch_size;
        const uint32_t r  = stem->unshuffle_r;
        const uint32_t ny = ps / r;
        const uint32_t nx = ps / r;
        const double inv_n = 1.0 / (double)(ny * nx);
        for (uint32_t cy = 0; cy < ny; cy++) {
            for (uint32_t cx = 0; cx < nx; cx++) {
                for (uint32_t sy = 0; sy < r; sy++) {
                    uint32_t y = cy * r + sy;
                    for (uint32_t sx = 0; sx < r; sx++) {
                        uint32_t x = cx * r + sx;
                        float *dp = d_patch + ((size_t)y * ps + x) * 3u;
                        size_t ubase = ((size_t)sy * r + sx) * 3u;
                        dp[0] = (float)(du[ubase + 0u] * inv_n);
                        dp[1] = (float)(du[ubase + 1u] * inv_n);
                        dp[2] = (float)(du[ubase + 2u] * inv_n);
                    }
                }
            }
        }
    }
    free(u);
    free(du);
}

int wubu_modality_router_init(WuBuModalityRouter *r,
                              uint32_t vocab_size, uint32_t d_model,
                              uint32_t patch_size, uint32_t unshuffle_r,
                              uint32_t action_dim, uint32_t raw_audio_dim,
                              uint64_t seed)
{
    if (!r || vocab_size == 0u || d_model == 0u) return -1;
    memset(r, 0, sizeof(*r));
    r->vocab_size    = vocab_size;
    r->d_model       = d_model;
    r->action_dim    = action_dim > 0u ? action_dim : 8u;
    r->raw_audio_dim = raw_audio_dim > 0u ? raw_audio_dim : 32u;

    if (wubu_vision_zephyr_stem_init(&r->vis_zephyr_stem, patch_size, unshuffle_r,
                                     d_model, seed + 17ULL) != 0)
        return -1;

    r->text_emb     = (float *)calloc((size_t)vocab_size * d_model, sizeof(float));
    r->action_w     = (float *)calloc((size_t)d_model * r->action_dim, sizeof(float));
    r->action_b     = (float *)calloc((size_t)d_model, sizeof(float));
    r->raw_audio_w  = (float *)calloc((size_t)d_model * r->raw_audio_dim, sizeof(float));
    r->raw_audio_b  = (float *)calloc((size_t)d_model, sizeof(float));
    r->mod_type_emb = (float *)calloc((size_t)WUBU_MOD_COUNT * d_model, sizeof(float));
    if (!r->text_emb || !r->action_w || !r->action_b ||
        !r->raw_audio_w || !r->raw_audio_b || !r->mod_type_emb) {
        wubu_modality_router_free(r);
        return -1;
    }

    uint64_t st = seed ? seed : 0x5742524F55544552ULL;
    float s_txt = 1.0f / sqrtf((float)d_model);
    for (size_t i = 0; i < (size_t)vocab_size * d_model; i++)
        r->text_emb[i] = omni_rand_uniform(&st, -s_txt, s_txt);
    float s_act = 1.0f / sqrtf((float)r->action_dim);
    for (size_t i = 0; i < (size_t)d_model * r->action_dim; i++)
        r->action_w[i] = omni_rand_uniform(&st, -s_act, s_act);
    float s_aud = 1.0f / sqrtf((float)r->raw_audio_dim);
    for (size_t i = 0; i < (size_t)d_model * r->raw_audio_dim; i++)
        r->raw_audio_w[i] = omni_rand_uniform(&st, -s_aud, s_aud);
    for (size_t i = 0; i < (size_t)WUBU_MOD_COUNT * d_model; i++)
        r->mod_type_emb[i] = omni_rand_uniform(&st, -0.05f, 0.05f);
    return 0;
}

void wubu_modality_router_free(WuBuModalityRouter *r)
{
    if (!r) return;
    wubu_vision_zephyr_stem_free(&r->vis_zephyr_stem);
    free(r->text_emb);
    free(r->action_w);
    free(r->action_b);
    free(r->raw_audio_w);
    free(r->raw_audio_b);
    free(r->mod_type_emb);
    memset(r, 0, sizeof(*r));
}

int wubu_modality_router_forward(const WuBuModalityRouter *r,
                                 const WuBuOmniToken *tokens, size_t T,
                                 float *out)
{
    if (!r || !tokens || !out || T == 0u) return -1;
    const uint32_t D = r->d_model;
    const uint32_t expected_patch = 3u * r->vis_zephyr_stem.patch_size *
                                         r->vis_zephyr_stem.patch_size;
    for (size_t t = 0; t < T; t++) {
        const WuBuOmniToken *tk = &tokens[t];
        float *dst = out + t * (size_t)D;
        if ((unsigned)tk->modality >= WUBU_MOD_COUNT) return -1;

        if ((tk->modality == WUBU_MOD_IMAGE ||
             tk->modality == WUBU_MOD_ZEPHYR_AUDIO ||
             tk->modality == WUBU_MOD_VIDEO) &&
            tk->continuous != NULL && tk->continuous_dim == expected_patch) {
            /* Shared Vision + WuBuZephyr stem (OMNI-006 / OMNI-018) */
            wubu_vision_zephyr_stem_forward(&r->vis_zephyr_stem, tk->continuous, dst);
        } else if (tk->modality == WUBU_MOD_ACTION &&
                   tk->continuous != NULL && tk->continuous_dim > 0u) {
            uint32_t kmax = tk->continuous_dim < r->action_dim ? tk->continuous_dim : r->action_dim;
            for (uint32_t d = 0; d < D; d++) {
                double acc = (double)r->action_b[d];
                const float *wr = r->action_w + (size_t)d * r->action_dim;
                for (uint32_t k = 0; k < kmax; k++)
                    acc += (double)wr[k] * (double)tk->continuous[k];
                dst[d] = (float)acc;
            }
        } else if (tk->modality == WUBU_MOD_RAW_AUDIO &&
                   tk->continuous != NULL && tk->continuous_dim > 0u) {
            uint32_t kmax = tk->continuous_dim < r->raw_audio_dim ? tk->continuous_dim : r->raw_audio_dim;
            for (uint32_t d = 0; d < D; d++) {
                double acc = (double)r->raw_audio_b[d];
                const float *wr = r->raw_audio_w + (size_t)d * r->raw_audio_dim;
                for (uint32_t k = 0; k < kmax; k++)
                    acc += (double)wr[k] * (double)tk->continuous[k];
                dst[d] = (float)acc;
            }
        } else {
            /* Discrete token lookup (TEXT or Omni control tokens 256..319) */
            uint32_t vid = tk->discrete_id < r->vocab_size ? tk->discrete_id : 0u;
            memcpy(dst, r->text_emb + (size_t)vid * D, (size_t)D * sizeof(float));
        }

        /* Add learned modality-type embedding */
        const float *memb = r->mod_type_emb + (size_t)tk->modality * D;
        for (uint32_t d = 0; d < D; d++) dst[d] += memb[d];
    }
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 6. Native Pure-C11 WuBuZephyr Audio<->Image Codec Bridge
 *    (OMNI-031, OMNI-032, OMNI-033, OMNI-035)
 * ═══════════════════════════════════════════════════════════════════════════ */

static const uint32_t k_zephyr_sr_table[16] = {
    8000u, 11025u, 12000u, 16000u, 22050u, 24000u, 32000u, 44100u,
    48000u, 88200u, 96000u, 176400u, 192000u, 0u, 0u, 0u
};

static int zephyr_sr_to_idx(uint32_t sr)
{
    for (int i = 0; i < 16 && k_zephyr_sr_table[i] != 0u; i++) {
        if (k_zephyr_sr_table[i] == sr) return i;
    }
    return -1;
}

static uint32_t zephyr_idx_to_sr(int idx)
{
    if (idx >= 0 && idx < 16 && k_zephyr_sr_table[idx] != 0u)
        return k_zephyr_sr_table[idx];
    return (uint32_t)(idx > 0 ? idx * 1000 : 48000);
}

/* 9 mel-warped harmonic basins matching WuBuZephyr */
static const float k_zephyr_basin_xover[WUBU_ZEPHYR_N_BASINS] = {
    100.0f, 300.0f, 1000.0f, 2500.0f, 5000.0f, 8000.0f, 12000.0f, 16000.0f, 0.0f
};

void wubu_zephyr_default_cfg(WuBuZephyrCfg *cfg)
{
    if (!cfg) return;
    cfg->sample_rate   = 16000u;
    cfg->duration_secs = 1.0f;
    cfg->res           = 256u;
    cfg->n_fft         = 256u;
    cfg->header_h      = WUBU_ZEPHYR_HEADER_H;
    cfg->peak_bar_w    = 8u;
    cfg->chroma_h      = 0u;
    cfg->gl_iters      = 0u;
    cfg->db_span       = WUBU_ZEPHYR_DB_SPAN;
}

void wubu_zephyr_microtile_cfg(WuBuZephyrCfg *cfg, uint32_t sample_rate,
                               uint32_t duration_ms, uint32_t res)
{
    if (!cfg) return;
    if (duration_ms < 160u) duration_ms = 160u;
    if (duration_ms > 500u) duration_ms = 500u;
    uint32_t sr = sample_rate ? sample_rate : 16000u;
    uint32_t aligned_res = ((res ? res : 128u) / 16u) * 16u;
    if (aligned_res < 64u) aligned_res = 64u;
    cfg->sample_rate   = sr;
    cfg->duration_secs = (float)duration_ms * 0.001f;
    cfg->res           = aligned_res;
    cfg->n_fft         = 256u;
    cfg->header_h      = WUBU_ZEPHYR_HEADER_H;
    cfg->peak_bar_w    = aligned_res >= 256u ? 8u : 4u;
    cfg->chroma_h      = 0u;
    cfg->gl_iters      = 0u;
    cfg->db_span       = WUBU_ZEPHYR_DB_SPAN;
}

/* Pure-C11 radix-2 Cooley-Tukey FFT */
void wubu_zephyr_fft(float *re, float *im, uint32_t n, int inverse)
{
    if (!re || !im || n < 2u || (n & (n - 1u)) != 0u) return;
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1u;
        for (; j & bit; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    double sign = inverse ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        double ang = sign * 2.0 * WUBU_OMNI_PI / (double)len;
        double wlen_r = cos(ang);
        double wlen_i = sin(ang);
        uint32_t half = len >> 1u;
        for (uint32_t i = 0u; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (uint32_t j = 0u; j < half; j++) {
                uint32_t u = i + j;
                uint32_t v = u + half;
                double vr = (double)re[v] * wr - (double)im[v] * wi;
                double vi = (double)re[v] * wi + (double)im[v] * wr;
                double ur = (double)re[u];
                double ui = (double)im[u];
                re[u] = (float)(ur + vr);
                im[u] = (float)(ui + vi);
                re[v] = (float)(ur - vr);
                im[v] = (float)(ui - vi);
                double nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
    if (inverse) {
        float inv_n = 1.0f / (float)n;
        for (uint32_t i = 0u; i < n; i++) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

static void zephyr_hann(float *w, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++)
        w[i] = 0.5f * (1.0f - cosf((float)(2.0 * WUBU_OMNI_PI * (double)i / (double)n)));
}

/* Compute mel-warped row span [y0, y1) and bin span [b0, b1) for basin k */
static void zephyr_basin_span(const WuBuZephyrCfg *cfg, uint32_t zone_h,
                              uint32_t bins, uint32_t k,
                              uint32_t *y0, uint32_t *y1,
                              uint32_t *b0, uint32_t *b1)
{
    float sr = (float)cfg->sample_rate;
    float mel_max = 2595.0f * log10f(1.0f + 0.5f * sr / 700.0f);
    uint32_t bin_lo = 0u;
    uint32_t prev_y = 0u;
    for (uint32_t j = 0u; j <= k; j++) {
        uint32_t bin_hi;
        if (j == WUBU_ZEPHYR_N_BASINS - 1u || k_zephyr_basin_xover[j] <= 0.0f) {
            bin_hi = bins;
        } else {
            bin_hi = (uint32_t)floorf(k_zephyr_basin_xover[j] * (float)cfg->n_fft / sr + 0.5f);
            if (bin_hi > bins) bin_hi = bins;
            if (bin_hi < bin_lo) bin_hi = bin_lo;
        }
        uint32_t yy0 = prev_y;
        uint32_t yy1;
        if (j == WUBU_ZEPHYR_N_BASINS - 1u) {
            yy1 = zone_h;
        } else {
            float fhi = (float)bin_hi * sr / (float)cfg->n_fft;
            yy1 = (uint32_t)floorf((2595.0f * log10f(1.0f + fhi / 700.0f)) / mel_max * (float)zone_h + 0.5f);
            if (yy1 < yy0 + 2u) yy1 = yy0 + 2u;
            uint32_t remain = (WUBU_ZEPHYR_N_BASINS - 1u - j) * 2u;
            if (yy1 + remain > zone_h && zone_h > remain) yy1 = zone_h - remain;
            if (yy1 > zone_h) yy1 = zone_h;
        }
        if (j == k) {
            *y0 = yy0;
            *y1 = yy1;
            *b0 = bin_lo;
            *b1 = bin_hi;
        }
        bin_lo = bin_hi;
        prev_y = yy1;
    }
}

/* Complex bilinear sampling from src[H_s x W_s] at fractional (fy, fx) */
static void zephyr_sample_complex(const float *re_s, const float *im_s,
                                  uint32_t H_s, uint32_t W_s,
                                  float fy, float fx,
                                  float *out_r, float *out_i)
{
    if (H_s == 0u || W_s == 0u) { *out_r = 0.0f; *out_i = 0.0f; return; }
    fy = omni_clampf(fy, 0.0f, (float)(H_s - 1u));
    fx = omni_clampf(fx, 0.0f, (float)(W_s - 1u));
    uint32_t y0 = (uint32_t)floorf(fy);
    uint32_t x0 = (uint32_t)floorf(fx);
    uint32_t y1 = y0 + 1u < H_s ? y0 + 1u : H_s - 1u;
    uint32_t x1 = x0 + 1u < W_s ? x0 + 1u : W_s - 1u;
    float wy = fy - (float)y0;
    float wx = fx - (float)x0;
    float w00 = (1.0f - wy) * (1.0f - wx);
    float w01 = (1.0f - wy) * wx;
    float w10 = wy * (1.0f - wx);
    float w11 = wy * wx;
    size_t i00 = (size_t)y0 * W_s + x0;
    size_t i01 = (size_t)y0 * W_s + x1;
    size_t i10 = (size_t)y1 * W_s + x0;
    size_t i11 = (size_t)y1 * W_s + x1;
    *out_r = w00 * re_s[i00] + w01 * re_s[i01] + w10 * re_s[i10] + w11 * re_s[i11];
    *out_i = w00 * im_s[i00] + w01 * im_s[i01] + w10 * im_s[i10] + w11 * im_s[i11];
}

static uint32_t zephyr_hdr_block_w(uint32_t res)
{
    if (res >= 512u) return 16u;
    if (res >= 256u) return 8u;
    return 4u;
}

static void zephyr_write_header_and_peak(const WuBuZephyrCfg *cfg, float peak_amp,
                                         uint8_t *rgb)
{
    const uint32_t res = cfg->res;
    const uint32_t hdr_h = cfg->header_h < res ? cfg->header_h : 0u;
    const uint32_t pb_w  = cfg->peak_bar_w < res ? cfg->peak_bar_w : 0u;

    /* Right peak-amplitude sidebar */
    uint8_t pv = (uint8_t)(omni_clampf(peak_amp, 0.0f, 1.0f) * 255.0f + 0.5f);
    for (uint32_t y = hdr_h; y < res; y++) {
        for (uint32_t x = res - pb_w; x < res; x++) {
            uint8_t *px = rgb + ((size_t)y * res + x) * 3u;
            px[0] = pv; px[1] = pv; px[2] = pv;
        }
    }

    /* Top self-describing 'Z','S' header strip */
    if (hdr_h == 0u) return;
    int sri = zephyr_sr_to_idx(cfg->sample_rate);
    uint32_t dur_ms = (uint32_t)floorf(cfg->duration_secs * 1000.0f + 0.5f);
    uint32_t pk16   = (uint32_t)floorf(omni_clampf(peak_amp, 0.0f, 1.0f) * 65535.0f + 0.5f);
    uint8_t vals[12];
    vals[0]  = (uint8_t)'Z';
    vals[1]  = (uint8_t)'S';
    vals[2]  = (uint8_t)((res / 16u) & 0xFFu);
    vals[3]  = (uint8_t)(((res / 16u) >> 8u) & 0xFFu);
    vals[4]  = (uint8_t)(sri >= 0 ? sri : (int)(cfg->sample_rate / 1000u));
    vals[5]  = (uint8_t)((cfg->n_fft / 256u) & 0xFFu);
    vals[6]  = (uint8_t)(dur_ms & 0xFFu);
    vals[7]  = (uint8_t)((dur_ms >> 8u) & 0xFFu);
    vals[8]  = (uint8_t)WUBU_ZEPHYR_N_BASINS;
    vals[9]  = (uint8_t)(cfg->gl_iters & 0x0Fu);
    vals[10] = (uint8_t)(pk16 & 0xFFu);
    vals[11] = (uint8_t)((pk16 >> 8u) & 0xFFu);

    uint32_t bw = zephyr_hdr_block_w(res);
    /* Clear header strip background */
    for (uint32_t y = 0u; y < hdr_h; y++)
        memset(rgb + (size_t)y * res * 3u, 0, (size_t)res * 3u);
    for (uint32_t blk = 0u; blk < 12u; blk++) {
        uint32_t x0 = blk * bw;
        if (x0 + bw > res) break;
        for (uint32_t y = 0u; y < hdr_h; y++) {
            for (uint32_t x = x0; x < x0 + bw; x++) {
                uint8_t *px = rgb + ((size_t)y * res + x) * 3u;
                px[0] = vals[blk];
                px[1] = vals[blk];
                px[2] = vals[blk];
            }
        }
    }
}

int wubu_zephyr_read_header(const uint8_t *rgb, uint32_t res,
                            uint32_t header_h, uint32_t peak_bar_w,
                            WuBuZephyrHeader *hdr_out)
{
    if (!rgb || !hdr_out || res < 64u) return -1;
    memset(hdr_out, 0, sizeof(*hdr_out));
    uint32_t bw = zephyr_hdr_block_w(res);
    uint32_t hh = header_h < res ? header_h : WUBU_ZEPHYR_HEADER_H;
    if (hh == 0u || 12u * bw > res) return -1;

    uint8_t vals[12];
    for (uint32_t blk = 0u; blk < 12u; blk++) {
        uint64_t sum = 0u, cnt = 0u;
        uint32_t x0 = blk * bw;
        for (uint32_t y = 0u; y < hh; y++) {
            for (uint32_t x = x0; x < x0 + bw; x++) {
                const uint8_t *px = rgb + ((size_t)y * res + x) * 3u;
                sum += px[0];
                cnt++;
            }
        }
        vals[blk] = (uint8_t)((sum + cnt / 2u) / cnt);
    }

    if (vals[0] != (uint8_t)'Z' || vals[1] != (uint8_t)'S') {
        hdr_out->valid = false;
        return -1;
    }
    hdr_out->res         = ((uint32_t)vals[2] | ((uint32_t)vals[3] << 8u)) * 16u;
    hdr_out->sample_rate = zephyr_idx_to_sr((int)vals[4]);
    hdr_out->n_fft       = (uint32_t)vals[5] * 256u;
    hdr_out->duration_ms = (uint32_t)vals[6] | ((uint32_t)vals[7] << 8u);
    hdr_out->n_basins    = (uint32_t)vals[8];
    hdr_out->flags       = (uint32_t)vals[9];
    uint32_t pk16        = (uint32_t)vals[10] | ((uint32_t)vals[11] << 8u);
    if (pk16 > 0u) {
        hdr_out->peak_amp = (float)pk16 / 65535.0f;
    } else if (peak_bar_w > 0u && peak_bar_w < res) {
        uint64_t sum = 0u, cnt = 0u;
        for (uint32_t y = hh; y < res; y++) {
            for (uint32_t x = res - peak_bar_w; x < res; x++) {
                sum += rgb[((size_t)y * res + x) * 3u];
                cnt++;
            }
        }
        hdr_out->peak_amp = cnt ? ((float)sum / ((float)cnt * 255.0f)) : 1.0f;
    } else {
        hdr_out->peak_amp = 1.0f;
    }
    hdr_out->valid = true;
    return 0;
}

int wubu_zephyr_encode_rgb(const WuBuZephyrCfg *cfg,
                           const float *samples, size_t n_samples,
                           uint8_t *rgb_out)
{
    if (!cfg || !samples || !rgb_out) return -1;
    if (cfg->res < 64u || (cfg->res % 16u) != 0u) return -1;
    if (cfg->n_fft < 256u || (cfg->n_fft & (cfg->n_fft - 1u)) != 0u) return -1;
    if (cfg->header_h + cfg->chroma_h + 18u > cfg->res) return -1;
    if (cfg->peak_bar_w >= cfg->res) return -1;

    const uint32_t res    = cfg->res;
    const uint32_t n_fft  = cfg->n_fft;
    const uint32_t bins   = n_fft / 2u + 1u;
    const uint32_t zone_y0 = cfg->header_h;
    const uint32_t zone_h  = res - cfg->header_h - cfg->chroma_h;
    const uint32_t spec_w  = res - cfg->peak_bar_w;
    const float    db_span = cfg->db_span > 1.0f ? cfg->db_span : WUBU_ZEPHYR_DB_SPAN;

    size_t target_len = (size_t)floorf((float)cfg->sample_rate * cfg->duration_secs + 0.5f);
    if (target_len < n_fft) target_len = n_fft;
    /* Exact 1-frame-per-column time alignment when COLA hop <= n_fft/2 */
    uint32_t hop = (uint32_t)((target_len + spec_w - 1u) / spec_w);
    if (hop < 1u) hop = 1u;
    if (hop > n_fft / 2u) hop = n_fft / 4u;
    uint32_t frames = (uint32_t)((target_len + hop - 1u) / hop);
    if (frames < 1u) frames = 1u;

    float *pcm = (float *)calloc(target_len, sizeof(float));
    float *win = (float *)malloc((size_t)n_fft * sizeof(float));
    float *re  = (float *)malloc((size_t)n_fft * sizeof(float));
    float *im  = (float *)malloc((size_t)n_fft * sizeof(float));
    float *stft_re = (float *)calloc((size_t)bins * frames, sizeof(float));
    float *stft_im = (float *)calloc((size_t)bins * frames, sizeof(float));
    if (!pcm || !win || !re || !im || !stft_re || !stft_im) {
        free(pcm); free(win); free(re); free(im); free(stft_re); free(stft_im);
        return -1;
    }

    size_t copy_n = n_samples < target_len ? n_samples : target_len;
    memcpy(pcm, samples, copy_n * sizeof(float));

    float peak = 0.0f;
    for (size_t i = 0; i < target_len; i++) {
        float a = fabsf(pcm[i]);
        if (a > peak) peak = a;
    }
    if (peak < 1e-9f) peak = 1.0f;
    float inv_peak = 1.0f / peak;
    for (size_t i = 0; i < target_len; i++) pcm[i] *= inv_peak;

    zephyr_hann(win, n_fft);
    uint32_t half_fft = n_fft / 2u;
    int pad = (int)half_fft;
    float norm_stft = 1.0f / (0.5f * (float)n_fft);
    for (uint32_t f = 0u; f < frames; f++) {
        for (uint32_t i = 0u; i < n_fft; i++) {
            long idx = (long)f * (long)hop - (long)pad + (long)i;
            float s = (idx >= 0 && (size_t)idx < target_len) ? pcm[idx] : 0.0f;
            /* Zero-phase fftshift so adjacent frequency bins stay in-phase */
            uint32_t dst_i = (i + half_fft) & (n_fft - 1u);
            re[dst_i] = s * win[i];
            im[dst_i] = 0.0f;
        }
        wubu_zephyr_fft(re, im, n_fft, 0);
        for (uint32_t b = 0u; b < bins; b++) {
            size_t o = (size_t)b * frames + f;
            stft_re[o] = re[b] * norm_stft;
            stft_im[o] = im[b] * norm_stft;
        }
    }

    memset(rgb_out, 0, (size_t)res * res * 3u);

    /* Pack 9 mel-warped basins into [zone_y0 .. zone_y0 + zone_h) x [0 .. spec_w) */
    for (uint32_t k = 0u; k < WUBU_ZEPHYR_N_BASINS; k++) {
        uint32_t y0 = 0u, y1 = 0u, b0 = 0u, b1 = 0u;
        zephyr_basin_span(cfg, zone_h, bins, k, &y0, &y1, &b0, &b1);
        if (y1 <= y0 || b1 <= b0) continue;
        uint32_t bh = b1 - b0;
        uint32_t rh = y1 - y0;
        const float *bre = stft_re + (size_t)b0 * frames;
        const float *bim = stft_im + (size_t)b0 * frames;
        for (uint32_t ry = 0u; ry < rh; ry++) {
            float fy = (rh >= bh)
                           ? (float)((ry * bh) / rh)
                           : ((rh > 1u && bh > 1u)
                                  ? ((float)ry * (float)(bh - 1u) / (float)(rh - 1u))
                                  : 0.0f);
            uint32_t gy = zone_y0 + y0 + ry;
            uint32_t x_limit = (frames <= spec_w) ? frames : spec_w;
            for (uint32_t x = 0u; x < x_limit; x++) {
                float fx = (frames <= spec_w)
                               ? (float)x
                               : ((spec_w > 1u && frames > 1u)
                                      ? ((float)x * (float)(frames - 1u) / (float)(spec_w - 1u))
                                      : 0.0f);
                float cr = 0.0f, ci = 0.0f;
                zephyr_sample_complex(bre, bim, bh, frames, fy, fx, &cr, &ci);
                float mag = hypotf(cr, ci);
                float db  = 20.0f * log10f(mag + 1e-7f);
                float rn  = omni_clampf((db + db_span) / db_span, 0.0f, 1.0f);
                float sp  = (mag > 1e-9f) ? (ci / mag) : 0.0f;
                float cp  = (mag > 1e-9f) ? (cr / mag) : 1.0f;
                uint8_t *px = rgb_out + ((size_t)gy * res + x) * 3u;
                px[0] = (uint8_t)(rn * 255.0f + 0.5f);
                px[1] = (uint8_t)(omni_clampf(0.5f * (sp + 1.0f), 0.0f, 1.0f) * 255.0f + 0.5f);
                px[2] = (uint8_t)(omni_clampf(0.5f * (cp + 1.0f), 0.0f, 1.0f) * 255.0f + 0.5f);
            }
        }
    }

    zephyr_write_header_and_peak(cfg, peak, rgb_out);

    free(pcm); free(win); free(re); free(im); free(stft_re); free(stft_im);
    return 0;
}

int wubu_zephyr_decode_rgb(const WuBuZephyrCfg *cfg,
                           const uint8_t *rgb,
                           float *samples_out, size_t n_out,
                           size_t *out_written)
{
    if (!cfg || !rgb || !samples_out || n_out == 0u) return -1;
    WuBuZephyrCfg p = *cfg;
    WuBuZephyrHeader hdr;
    float peak = 1.0f;
    if (wubu_zephyr_read_header(rgb, p.res, p.header_h, p.peak_bar_w, &hdr) == 0 && hdr.valid) {
        if (hdr.sample_rate > 0u) p.sample_rate = hdr.sample_rate;
        if (hdr.n_fft >= 256u && (hdr.n_fft & (hdr.n_fft - 1u)) == 0u) p.n_fft = hdr.n_fft;
        if (hdr.duration_ms > 0u) p.duration_secs = (float)hdr.duration_ms * 0.001f;
        peak = hdr.peak_amp > 0.0f ? hdr.peak_amp : 1.0f;
    }

    const uint32_t res    = p.res;
    const uint32_t n_fft  = p.n_fft;
    const uint32_t bins   = n_fft / 2u + 1u;
    const uint32_t zone_y0 = p.header_h;
    const uint32_t zone_h  = res - p.header_h - p.chroma_h;
    const uint32_t spec_w  = res - p.peak_bar_w;
    const float    db_span = p.db_span > 1.0f ? p.db_span : WUBU_ZEPHYR_DB_SPAN;

    size_t target_len = (size_t)floorf((float)p.sample_rate * p.duration_secs + 0.5f);
    if (target_len < n_fft) target_len = n_fft;
    uint32_t hop = (uint32_t)((target_len + spec_w - 1u) / spec_w);
    if (hop < 1u) hop = 1u;
    if (hop > n_fft / 2u) hop = n_fft / 4u;
    uint32_t frames = (uint32_t)((target_len + hop - 1u) / hop);
    if (frames < 1u) frames = 1u;

    float *tile_re = (float *)calloc((size_t)zone_h * spec_w, sizeof(float));
    float *tile_im = (float *)calloc((size_t)zone_h * spec_w, sizeof(float));
    float *stft_re = (float *)calloc((size_t)bins * frames, sizeof(float));
    float *stft_im = (float *)calloc((size_t)bins * frames, sizeof(float));
    float *win     = (float *)malloc((size_t)n_fft * sizeof(float));
    float *re      = (float *)malloc((size_t)n_fft * sizeof(float));
    float *im      = (float *)malloc((size_t)n_fft * sizeof(float));
    float *pcm     = (float *)calloc(target_len, sizeof(float));
    float *env     = (float *)calloc(target_len, sizeof(float));
    if (!tile_re || !tile_im || !stft_re || !stft_im || !win || !re || !im || !pcm || !env) {
        free(tile_re); free(tile_im); free(stft_re); free(stft_im);
        free(win); free(re); free(im); free(pcm); free(env);
        return -1;
    }

    float scale_stft = 0.5f * (float)n_fft;
    for (uint32_t y = 0u; y < zone_h; y++) {
        for (uint32_t x = 0u; x < spec_w; x++) {
            const uint8_t *px = rgb + ((size_t)(zone_y0 + y) * res + x) * 3u;
            float rn = (float)px[0] * (1.0f / 255.0f);
            float db = rn * db_span - db_span;
            float mag = (px[0] == 0u) ? 0.0f : (powf(10.0f, db / 20.0f) * scale_stft);
            float sp = (float)px[1] * (2.0f / 255.0f) - 1.0f;
            float cp = (float)px[2] * (2.0f / 255.0f) - 1.0f;
            float pn = hypotf(sp, cp);
            if (pn > 1e-6f) { sp /= pn; cp /= pn; } else { sp = 0.0f; cp = 1.0f; }
            size_t o = (size_t)y * spec_w + x;
            tile_re[o] = mag * cp;
            tile_im[o] = mag * sp;
        }
    }

    for (uint32_t k = 0u; k < WUBU_ZEPHYR_N_BASINS; k++) {
        uint32_t y0 = 0u, y1 = 0u, b0 = 0u, b1 = 0u;
        zephyr_basin_span(&p, zone_h, bins, k, &y0, &y1, &b0, &b1);
        if (y1 <= y0 || b1 <= b0) continue;
        uint32_t bh = b1 - b0;
        uint32_t rh = y1 - y0;
        const float *tre = tile_re + (size_t)y0 * spec_w;
        const float *tim = tile_im + (size_t)y0 * spec_w;
        for (uint32_t rb = 0u; rb < bh; rb++) {
            float fy = (rh >= bh)
                           ? (float)((rb * rh + rh / 2u) / bh < rh ? (rb * rh + rh / 2u) / bh : rh - 1u)
                           : ((bh > 1u && rh > 1u)
                                  ? ((float)rb * (float)(rh - 1u) / (float)(bh - 1u))
                                  : 0.0f);
            uint32_t gb = b0 + rb;
            for (uint32_t f = 0u; f < frames; f++) {
                float fx = (frames <= spec_w)
                               ? (float)f
                               : ((frames > 1u && spec_w > 1u)
                                      ? ((float)f * (float)(spec_w - 1u) / (float)(frames - 1u))
                                      : 0.0f);
                float cr = 0.0f, ci = 0.0f;
                zephyr_sample_complex(tre, tim, rh, spec_w, fy, fx, &cr, &ci);
                size_t o = (size_t)gb * frames + f;
                stft_re[o] = cr;
                stft_im[o] = ci;
            }
        }
    }

    zephyr_hann(win, n_fft);
    uint32_t half_fft = n_fft / 2u;
    int pad = (int)half_fft;

    /* ISTFT overlap-add (plus optional Griffin-Lim phase consistency polish) */
    uint32_t n_passes = 1u + p.gl_iters;
    for (uint32_t pass = 0u; pass < n_passes; pass++) {
        memset(pcm, 0, target_len * sizeof(float));
        memset(env, 0, target_len * sizeof(float));
        for (uint32_t f = 0u; f < frames; f++) {
            for (uint32_t b = 0u; b < bins; b++) {
                size_t o = (size_t)b * frames + f;
                re[b] = stft_re[o];
                im[b] = stft_im[o];
            }
            for (uint32_t b = 1u; b < n_fft / 2u; b++) {
                re[n_fft - b] = re[b];
                im[n_fft - b] = -im[b];
            }
            wubu_zephyr_fft(re, im, n_fft, 1);
            for (uint32_t i = 0u; i < n_fft; i++) {
                long idx = (long)f * (long)hop - (long)pad + (long)i;
                if (idx < 0 || (size_t)idx >= target_len) continue;
                uint32_t src_i = (i + half_fft) & (n_fft - 1u);
                pcm[idx] += re[src_i] * win[i];
                env[idx] += win[i] * win[i];
            }
        }
        for (size_t i = 0u; i < target_len; i++) {
            if (env[i] > 1e-10f) pcm[i] /= env[i];
        }
        if (pass + 1u < n_passes) {
            for (uint32_t f = 0u; f < frames; f++) {
                for (uint32_t i = 0u; i < n_fft; i++) {
                    long idx = (long)f * (long)hop - (long)pad + (long)i;
                    float s = (idx >= 0 && (size_t)idx < target_len) ? pcm[idx] : 0.0f;
                    uint32_t dst_i = (i + half_fft) & (n_fft - 1u);
                    re[dst_i] = s * win[i];
                    im[dst_i] = 0.0f;
                }
                wubu_zephyr_fft(re, im, n_fft, 0);
                for (uint32_t b = 0u; b < bins; b++) {
                    size_t o = (size_t)b * frames + f;
                    float target_mag = hypotf(stft_re[o], stft_im[o]);
                    float cur_mag = hypotf(re[b], im[b]);
                    if (cur_mag > 1e-9f) {
                        stft_re[o] = target_mag * (re[b] / cur_mag);
                        stft_im[o] = target_mag * (im[b] / cur_mag);
                    }
                }
            }
        }
    }

    size_t write_n = n_out < target_len ? n_out : target_len;
    for (size_t i = 0u; i < write_n; i++) samples_out[i] = pcm[i] * peak;
    if (out_written) *out_written = write_n;

    free(tile_re); free(tile_im); free(stft_re); free(stft_im);
    free(win); free(re); free(im); free(pcm); free(env);
    return 0;
}

double wubu_zephyr_snr_db(const float *ref, const float *rec, size_t n)
{
    if (!ref || !rec || n == 0u) return -100.0;
    double sig = 0.0, err = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double r = (double)ref[i];
        double d = r - (double)rec[i];
        sig += r * r;
        err += d * d;
    }
    if (sig <= 1e-18) return 0.0;
    if (err <= 1e-18) return 120.0;
    return 10.0 * log10(sig / err);
}

/* OMNI-032: Circular unit-circle (sin phi, cos phi) phase-consistent loss + grad */
void wubu_zephyr_phase_loss_default_cfg(WuBuZephyrPhaseLossCfg *cfg)
{
    if (!cfg) return;
    cfg->w_mag     = 1.0;
    cfg->w_phase   = 1.0;
    cfg->w_unit    = 0.25;
    cfg->mag_floor = 0.05;
    cfg->eps       = 1e-6;
}

double wubu_zephyr_phase_loss_grad(const WuBuZephyrPhaseLossCfg *cfg,
                                   const float *pred_rgb, const float *tgt_rgb,
                                   const uint8_t *pixel_mask, size_t n_pixels,
                                   float *d_pred_rgb)
{
    if (!cfg || !pred_rgb || !tgt_rgb || n_pixels == 0u) return 0.0;
    if (d_pred_rgb) memset(d_pred_rgb, 0, n_pixels * 3u * sizeof(float));

    size_t n_active = 0u;
    for (size_t i = 0u; i < n_pixels; i++) {
        if (!pixel_mask || pixel_mask[i] != 0u) n_active++;
    }
    if (n_active == 0u) return 0.0;
    double inv_n = 1.0 / (double)n_active;
    double total_loss = 0.0;

    for (size_t i = 0u; i < n_pixels; i++) {
        if (pixel_mask && pixel_mask[i] == 0u) continue;
        double rp = (double)pred_rgb[3u * i + 0u];
        double gp = 2.0 * (double)pred_rgb[3u * i + 1u] - 1.0;
        double bp = 2.0 * (double)pred_rgb[3u * i + 2u] - 1.0;

        double rt = (double)tgt_rgb[3u * i + 0u];
        double gt = 2.0 * (double)tgt_rgb[3u * i + 1u] - 1.0;
        double bt = 2.0 * (double)tgt_rgb[3u * i + 2u] - 1.0;

        double dr   = rp - rt;
        double np2  = gp * gp + bp * bp + cfg->eps;
        double nt2  = gt * gt + bt * bt + cfg->eps;
        double np   = sqrt(np2);
        double nt   = sqrt(nt2);
        double dot  = gp * gt + bp * bt;
        double cosp = dot / (np * nt);
        double pw   = cfg->w_phase * (cfg->mag_floor + rt);
        double uerr = (gp * gp + bp * bp) - 1.0;

        double li = cfg->w_mag * dr * dr
                  + pw * (1.0 - cosp)
                  + cfg->w_unit * uerr * uerr;
        total_loss += li;

        if (d_pred_rgb) {
            double denom3 = np2 * np * nt;
            double dcosp_dgp = (gt * np2 - dot * gp) / denom3;
            double dcosp_dbp = (bt * np2 - dot * bp) / denom3;

            double dli_drp = 2.0 * cfg->w_mag * dr;
            double dli_dgp = -pw * dcosp_dgp + 4.0 * cfg->w_unit * uerr * gp;
            double dli_dbp = -pw * dcosp_dbp + 4.0 * cfg->w_unit * uerr * bp;

            d_pred_rgb[3u * i + 0u] = (float)(dli_drp * inv_n);
            d_pred_rgb[3u * i + 1u] = (float)(2.0 * dli_dgp * inv_n);
            d_pred_rgb[3u * i + 2u] = (float)(2.0 * dli_dbp * inv_n);
        }
    }
    return total_loss * inv_n;
}

/* OMNI-033: Header-strip & peak-bar protection mask + deterministic re-stamp */
int wubu_zephyr_build_protection_mask(const WuBuZephyrCfg *cfg, uint8_t *mask_out)
{
    if (!cfg || !mask_out || cfg->res == 0u) return -1;
    const uint32_t res = cfg->res;
    const uint32_t hdr_h = cfg->header_h < res ? cfg->header_h : res;
    const uint32_t pb_w  = cfg->peak_bar_w < res ? cfg->peak_bar_w : res;
    const uint32_t spec_w = res - pb_w;
    for (uint32_t y = 0u; y < res; y++) {
        for (uint32_t x = 0u; x < res; x++) {
            bool protected_px = (y < hdr_h) || (x >= spec_w);
            mask_out[(size_t)y * res + x] = protected_px ? 0u : 1u;
        }
    }
    return 0;
}

int wubu_zephyr_enforce_header_peak(const WuBuZephyrCfg *cfg, float peak_amp,
                                    uint8_t *rgb_inout)
{
    if (!cfg || !rgb_inout || cfg->res < 64u) return -1;
    zephyr_write_header_and_peak(cfg, peak_amp, rgb_inout);
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 7. WuBuOmniManifoldTree & Active Operating-Point Guard (OMNI-061, OMNI-064)
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_omni_manifold_default_cfg(WuBuOmniManifoldCfg *cfg)
{
    if (!cfg) return;
    cfg->c_parent = 1.0;
    /* Distinct default curvatures per modality (all runtime-configurable) */
    cfg->c_mod[WUBU_MOD_TEXT]         = 1.0;
    cfg->c_mod[WUBU_MOD_IMAGE]        = 0.61803398875; /* golden-ratio shell */
    cfg->c_mod[WUBU_MOD_ZEPHYR_AUDIO] = 0.61803398875; /* shared visual ball */
    cfg->c_mod[WUBU_MOD_RAW_AUDIO]    = 0.38196601125;
    cfg->c_mod[WUBU_MOD_VIDEO]        = 0.5;
    cfg->c_mod[WUBU_MOD_ACTION]       = 1.61803398875;
    cfg->c_level[WUBU_OMNI_LEVEL_PIXEL]    = 1.61803398875;
    cfg->c_level[WUBU_OMNI_LEVEL_CANVAS]   = 1.0;
    cfg->c_level[WUBU_OMNI_LEVEL_TEMPORAL] = 0.61803398875;
    cfg->c_level[WUBU_OMNI_LEVEL_ROOT]     = 0.38196601125;
    cfg->c_min                = 1e-4;
    cfg->c_max                = 16.0;
    cfg->op_warn_thresh       = 0.85;
    cfg->op_crit_thresh       = 0.95;
    cfg->op_pullback_strength = 0.5;
}

void wubu_omni_manifold_lift_to_parent(const WuBuOmniManifoldCfg *cfg,
                                       WuBuModalityId mod, uint32_t dim,
                                       const float *v_tangent,
                                       float *x_sub_out,
                                       float *x_parent_out)
{
    if (!cfg || !v_tangent || dim == 0u || (unsigned)mod >= WUBU_MOD_COUNT) return;
    double c_m = omni_clampd(cfg->c_mod[mod], cfg->c_min, cfg->c_max);
    double c_p = omni_clampd(cfg->c_parent,   cfg->c_min, cfg->c_max);
    double sc_m = sqrt(c_m);
    double sc_p = sqrt(c_p);
    double ratio = sc_m / sc_p;

    double nv2 = 0.0;
    for (uint32_t i = 0u; i < dim; i++) {
        double vi = (double)v_tangent[i];
        nv2 += vi * vi;
    }
    double nv = sqrt(nv2);
    double u  = sc_m * nv;
    double f  = (u > 1e-7) ? (tanh(u) / u) : (1.0 - (u * u) / 3.0);

    for (uint32_t i = 0u; i < dim; i++) {
        double xs = f * (double)v_tangent[i];
        if (x_sub_out)    x_sub_out[i]    = (float)xs;
        if (x_parent_out) x_parent_out[i] = (float)(ratio * xs);
    }
}

void wubu_omni_manifold_lift_backward(const WuBuOmniManifoldCfg *cfg,
                                      WuBuModalityId mod, uint32_t dim,
                                      const float *v_tangent,
                                      const float *d_x_parent,
                                      float *d_v_tangent)
{
    if (!cfg || !v_tangent || !d_x_parent || !d_v_tangent || dim == 0u ||
        (unsigned)mod >= WUBU_MOD_COUNT) return;
    double c_m = omni_clampd(cfg->c_mod[mod], cfg->c_min, cfg->c_max);
    double c_p = omni_clampd(cfg->c_parent,   cfg->c_min, cfg->c_max);
    double sc_m = sqrt(c_m);
    double sc_p = sqrt(c_p);
    double ratio = sc_m / sc_p;

    double nv2 = 0.0, vdotg = 0.0;
    for (uint32_t i = 0u; i < dim; i++) {
        double vi = (double)v_tangent[i];
        double gi = (double)d_x_parent[i];
        nv2   += vi * vi;
        vdotg += vi * gi;
    }
    double nv = sqrt(nv2);
    double u  = sc_m * nv;
    double f, df_du_over_u;
    if (u > 1e-5) {
        double th = tanh(u);
        double sech2 = 1.0 - th * th;
        f = th / u;
        /* (df/du) / u = (sech^2(u)*u - tanh(u)) / u^3 */
        df_du_over_u = (sech2 * u - th) / (u * u * u);
    } else {
        double u2 = u * u;
        f = 1.0 - u2 / 3.0 + 2.0 * u2 * u2 / 15.0;
        df_du_over_u = -2.0 / 3.0 + 8.0 * u2 / 15.0;
    }
    /* Note: (df/du) * sc_m / nv = (df/du / u) * sc_m^2 = df_du_over_u * c_m */
    double coeff_v = ratio * df_du_over_u * c_m * vdotg;
    double coeff_g = ratio * f;
    for (uint32_t i = 0u; i < dim; i++) {
        d_v_tangent[i] = (float)(coeff_g * (double)d_x_parent[i] +
                                 coeff_v * (double)v_tangent[i]);
    }
}

void wubu_omni_manifold_parent_to_sub(const WuBuOmniManifoldCfg *cfg,
                                      WuBuModalityId mod, uint32_t dim,
                                      const float *x_parent,
                                      float *x_sub_out)
{
    if (!cfg || !x_parent || !x_sub_out || dim == 0u ||
        (unsigned)mod >= WUBU_MOD_COUNT) return;
    double c_m = omni_clampd(cfg->c_mod[mod], cfg->c_min, cfg->c_max);
    double c_p = omni_clampd(cfg->c_parent,   cfg->c_min, cfg->c_max);
    double inv_ratio = sqrt(c_p / c_m);
    for (uint32_t i = 0u; i < dim; i++)
        x_sub_out[i] = (float)(inv_ratio * (double)x_parent[i]);
}

void wubu_omni_operating_point_reset(WuBuOmniOperatingPoint *op)
{
    if (!op) return;
    memset(op, 0, sizeof(*op));
}

void wubu_omni_operating_point_probe(const WuBuOmniManifoldCfg *cfg,
                                     WuBuModalityId mod, uint32_t dim,
                                     float *x_sub_inout,
                                     const float *x_parent,
                                     bool apply_pullback,
                                     WuBuOmniOperatingPoint *op)
{
    if (!cfg || !x_sub_inout || !op || dim == 0u || (unsigned)mod >= WUBU_MOD_COUNT) return;
    double c_m = omni_clampd(cfg->c_mod[mod], cfg->c_min, cfg->c_max);
    double c_p = omni_clampd(cfg->c_parent,   cfg->c_min, cfg->c_max);
    double sc_m = sqrt(c_m);
    double sc_p = sqrt(c_p);

    double r2 = 0.0;
    for (uint32_t i = 0u; i < dim; i++) {
        double v = (double)x_sub_inout[i];
        r2 += v * v;
    }
    double rho_sub = sqrt(r2);
    double op_sub  = sc_m * rho_sub;

    if (op_sub >= cfg->op_warn_thresh) op->n_warn++;
    if (op_sub >= cfg->op_crit_thresh) {
        op->n_crit++;
        if (apply_pullback && op_sub > 1e-12) {
            double excess = op_sub - cfg->op_crit_thresh;
            double target_op = cfg->op_crit_thresh + excess * (1.0 - omni_clampd(cfg->op_pullback_strength, 0.0, 0.99));
            double scale = target_op / op_sub;
            for (uint32_t i = 0u; i < dim; i++)
                x_sub_inout[i] = (float)((double)x_sub_inout[i] * scale);
            op_sub = target_op;
        }
    }

    if (op_sub > op->op_max[mod]) op->op_max[mod] = op_sub;
    uint32_t prev_n = op->count[mod];
    op->op_mean[mod] = (op->op_mean[mod] * (double)prev_n + op_sub) / (double)(prev_n + 1u);
    op->count[mod] = prev_n + 1u;

    if (x_parent) {
        double pr2 = 0.0;
        for (uint32_t i = 0u; i < dim; i++) {
            double v = (double)x_parent[i];
            pr2 += v * v;
        }
        double op_p = sc_p * sqrt(pr2);
        if (op_p > op->op_parent_max) op->op_parent_max = op_p;
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 8. Per-Modality Loss Weighting & EMA GradNorm Controller (OMNI-076, OMNI-077)
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_omni_loss_balancer_init(WuBuOmniLossBalancer *lb)
{
    if (!lb) return;
    memset(lb, 0, sizeof(*lb));
    lb->ema_decay      = 0.95;
    lb->gradnorm_alpha = 1.0;
    lb->weight_lr      = 0.05;
    lb->w_min          = 0.1;
    lb->w_max          = 10.0;
    lb->eps            = 1e-6;
    for (int m = 0; m < WUBU_MOD_COUNT; m++) {
        lb->weights[m]       = 1.0;
        lb->ema_entropy[m]   = 1.0;
        lb->ema_grad_norm[m] = 1.0;
        lb->init_loss[m]     = 1.0;
        lb->init_loss_set[m] = false;
    }
}

double wubu_omni_loss_balance(WuBuOmniLossBalancer *lb,
                              const double mod_loss_sum[WUBU_MOD_COUNT],
                              const size_t mod_tok_count[WUBU_MOD_COUNT],
                              const double mod_entropy[WUBU_MOD_COUNT],
                              double eff_mult_out[WUBU_MOD_COUNT])
{
    if (!lb || !mod_loss_sum || !mod_tok_count) return 0.0;
    double total = 0.0;
    int active = 0;
    for (int m = 0; m < WUBU_MOD_COUNT; m++) {
        if (eff_mult_out) eff_mult_out[m] = 0.0;
        if (mod_tok_count[m] == 0u) continue;
        active++;
        double mean_l = mod_loss_sum[m] / (double)mod_tok_count[m];
        if (mod_entropy && mod_entropy[m] > 0.0) {
            lb->ema_entropy[m] = lb->ema_decay * lb->ema_entropy[m] +
                                 (1.0 - lb->ema_decay) * mod_entropy[m];
        }
        double ent_norm = lb->ema_entropy[m] > lb->eps ? lb->ema_entropy[m] : 1.0;
        double mult = lb->weights[m] / ent_norm;
        if (eff_mult_out) eff_mult_out[m] = mult / (double)mod_tok_count[m];
        total += mult * mean_l;
    }
    if (active > 0) total /= (double)active;
    return total;
}

void wubu_omni_gradnorm_step(WuBuOmniLossBalancer *lb,
                             const double mod_grad_norm[WUBU_MOD_COUNT],
                             const double mod_mean_loss[WUBU_MOD_COUNT],
                             const size_t mod_tok_count[WUBU_MOD_COUNT])
{
    if (!lb || !mod_grad_norm || !mod_mean_loss || !mod_tok_count) return;
    int active = 0;
    double mean_g = 0.0;
    double rel_loss[WUBU_MOD_COUNT];
    double mean_rel_loss = 0.0;

    for (int m = 0; m < WUBU_MOD_COUNT; m++) {
        rel_loss[m] = 1.0;
        if (mod_tok_count[m] == 0u) continue;
        active++;
        if (!lb->init_loss_set[m] && mod_mean_loss[m] > lb->eps) {
            lb->init_loss[m] = mod_mean_loss[m];
            lb->init_loss_set[m] = true;
        }
        double g = mod_grad_norm[m] > lb->eps ? mod_grad_norm[m] : lb->eps;
        lb->ema_grad_norm[m] = lb->ema_decay * lb->ema_grad_norm[m] +
                               (1.0 - lb->ema_decay) * g;
        mean_g += lb->ema_grad_norm[m];
        double r = mod_mean_loss[m] / (lb->init_loss[m] > lb->eps ? lb->init_loss[m] : 1.0);
        rel_loss[m] = r;
        mean_rel_loss += r;
    }
    if (active <= 1) return;
    mean_g /= (double)active;
    mean_rel_loss /= (double)active;
    if (mean_rel_loss < lb->eps) mean_rel_loss = 1.0;

    double w_sum = 0.0;
    for (int m = 0; m < WUBU_MOD_COUNT; m++) {
        if (mod_tok_count[m] == 0u) continue;
        double inv_rate = rel_loss[m] / mean_rel_loss;
        double target_g = mean_g * pow(inv_rate > lb->eps ? inv_rate : lb->eps,
                                       lb->gradnorm_alpha);
        double cur_g = lb->ema_grad_norm[m];
        /* Move weight upward if cur_g < target_g, downward if cur_g > target_g */
        double err = (target_g - cur_g) / (mean_g + lb->eps);
        lb->weights[m] = omni_clampd(lb->weights[m] * exp(lb->weight_lr * err),
                                     lb->w_min, lb->w_max);
        w_sum += lb->weights[m];
    }
    /* Renormalize active modality weights so their mean is 1.0 */
    if (w_sum > lb->eps) {
        double scale = (double)active / w_sum;
        for (int m = 0; m < WUBU_MOD_COUNT; m++) {
            if (mod_tok_count[m] == 0u) continue;
            lb->weights[m] = omni_clampd(lb->weights[m] * scale, lb->w_min, lb->w_max);
        }
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 9. Text-as-RGB Pixel Triplet Codec & Conditional RGB Channel Head
 *    Credit: @summerAI_O (https://github.com/Summer110622/Pixel;
 *            permanent mirror: https://github.com/waefrebeorn/pixel-ref)
 * ═══════════════════════════════════════════════════════════════════════════ */

int wubu_omni_bytes_to_rgb(const uint8_t *bytes, size_t byte_length,
                           WuBuOmniPixelText *out)
{
    if (!out || (byte_length > 0u && !bytes)) return -1;
    memset(out, 0, sizeof(*out));
    out->byte_length = byte_length;
    if (byte_length == 0u) return 0;

    size_t n_px = (byte_length + 2u) / 3u;
    out->rgb     = (float *)calloc(n_px * 3u, sizeof(float));
    out->targets = (int32_t *)malloc(n_px * 3u * sizeof(int32_t));
    if (!out->rgb || !out->targets) {
        wubu_omni_pixel_text_free(out);
        return -1;
    }
    out->n_pixels = n_px;
    for (size_t i = 0u; i < n_px * 3u; i++) {
        if (i < byte_length) {
            uint8_t b = bytes[i];
            out->rgb[i]     = (float)b * (1.0f / 255.0f);
            out->targets[i] = (int32_t)b;
        } else {
            out->rgb[i]     = 0.0f;
            out->targets[i] = WUBU_OMNI_IGNORE_TARGET;
        }
    }
    return 0;
}

void wubu_omni_pixel_text_free(WuBuOmniPixelText *pt)
{
    if (!pt) return;
    free(pt->rgb);
    free(pt->targets);
    memset(pt, 0, sizeof(*pt));
}

int wubu_omni_rgb_to_bytes(const float *rgb, size_t n_pixels,
                           size_t byte_length, uint8_t *bytes_out,
                           size_t out_cap)
{
    if (byte_length == 0u) return 0;
    if (!rgb || !bytes_out || out_cap < byte_length || n_pixels * 3u < byte_length)
        return -1;
    for (size_t i = 0u; i < byte_length; i++) {
        float v = omni_clampf(rgb[i], 0.0f, 1.0f);
        int iv = (int)floorf(v * 255.0f + 0.5f);
        if (iv < 0) iv = 0;
        if (iv > 255) iv = 255;
        bytes_out[i] = (uint8_t)iv;
    }
    return (int)byte_length;
}

int wubu_omni_rgb_head_init(WuBuOmniRGBHead *head, uint32_t d_model, uint64_t seed)
{
    if (!head || d_model == 0u) return -1;
    memset(head, 0, sizeof(*head));
    head->d_model = d_model;
    const size_t V = 256u;
    head->w_r  = (float *)calloc(V * d_model, sizeof(float));
    head->b_r  = (float *)calloc(V, sizeof(float));
    head->w_g  = (float *)calloc(V * d_model, sizeof(float));
    head->e_gr = (float *)calloc(V * V, sizeof(float));
    head->b_g  = (float *)calloc(V, sizeof(float));
    head->w_b  = (float *)calloc(V * d_model, sizeof(float));
    head->e_br = (float *)calloc(V * V, sizeof(float));
    head->e_bg = (float *)calloc(V * V, sizeof(float));
    head->b_b  = (float *)calloc(V, sizeof(float));
    if (!head->w_r || !head->b_r || !head->w_g || !head->e_gr || !head->b_g ||
        !head->w_b || !head->e_br || !head->e_bg || !head->b_b) {
        wubu_omni_rgb_head_free(head);
        return -1;
    }
    uint64_t st = seed ? seed : 0x504958454C524742ULL;
    float sc = 1.0f / sqrtf((float)d_model);
    for (size_t i = 0u; i < V * d_model; i++) {
        head->w_r[i] = omni_rand_uniform(&st, -sc, sc);
        head->w_g[i] = omni_rand_uniform(&st, -sc, sc);
        head->w_b[i] = omni_rand_uniform(&st, -sc, sc);
    }
    for (size_t i = 0u; i < V * V; i++) {
        head->e_gr[i] = omni_rand_uniform(&st, -0.05f, 0.05f);
        head->e_br[i] = omni_rand_uniform(&st, -0.05f, 0.05f);
        head->e_bg[i] = omni_rand_uniform(&st, -0.05f, 0.05f);
    }
    return 0;
}

void wubu_omni_rgb_head_free(WuBuOmniRGBHead *head)
{
    if (!head) return;
    free(head->w_r);  free(head->b_r);
    free(head->w_g);  free(head->e_gr); free(head->b_g);
    free(head->w_b);  free(head->e_br); free(head->e_bg); free(head->b_b);
    memset(head, 0, sizeof(*head));
}

static double rgb_channel_logprob_and_grad(const float *W, const float *b,
                                           const float *cond1, const float *cond2,
                                           uint32_t D, const float *h,
                                           int32_t tgt, double grad_scale,
                                           double *d_h_acc)
{
    if (tgt < 0 || tgt >= 256) return 0.0;
    double logits[256];
    double mx = -1e30;
    for (size_t v = 0u; v < 256u; v++) {
        double z = (double)b[v];
        if (cond1) z += (double)cond1[v];
        if (cond2) z += (double)cond2[v];
        const float *wr = W + v * (size_t)D;
        for (uint32_t d = 0u; d < D; d++) z += (double)wr[d] * (double)h[d];
        logits[v] = z;
        if (z > mx) mx = z;
    }
    double sum_exp = 0.0;
    double probs[256];
    for (size_t v = 0u; v < 256u; v++) {
        probs[v] = exp(logits[v] - mx);
        sum_exp += probs[v];
    }
    double lp = logits[tgt] - mx - log(sum_exp);
    if (d_h_acc) {
        double inv_s = 1.0 / sum_exp;
        for (size_t v = 0u; v < 256u; v++) {
            double dp = (probs[v] * inv_s - ((int32_t)v == tgt ? 1.0 : 0.0)) * grad_scale;
            const float *wr = W + v * (size_t)D;
            for (uint32_t d = 0u; d < D; d++) d_h_acc[d] += dp * (double)wr[d];
        }
    }
    return lp;
}

double wubu_omni_rgb_head_logprob(const WuBuOmniRGBHead *head, const float *h,
                                  int32_t tgt_r, int32_t tgt_g, int32_t tgt_b,
                                  double *out_lp_r, double *out_lp_g,
                                  double *out_lp_b)
{
    if (!head || !h) return 0.0;
    const uint32_t D = head->d_model;
    double lpr = 0.0, lpg = 0.0, lpb = 0.0;
    if (tgt_r >= 0 && tgt_r < 256)
        lpr = rgb_channel_logprob_and_grad(head->w_r, head->b_r, NULL, NULL,
                                           D, h, tgt_r, 0.0, NULL);
    if (tgt_g >= 0 && tgt_g < 256 && tgt_r >= 0 && tgt_r < 256)
        lpg = rgb_channel_logprob_and_grad(head->w_g, head->b_g,
                                           head->e_gr + (size_t)tgt_r * 256u, NULL,
                                           D, h, tgt_g, 0.0, NULL);
    if (tgt_b >= 0 && tgt_b < 256 && tgt_r >= 0 && tgt_r < 256 && tgt_g >= 0 && tgt_g < 256)
        lpb = rgb_channel_logprob_and_grad(head->w_b, head->b_b,
                                           head->e_br + (size_t)tgt_r * 256u,
                                           head->e_bg + (size_t)tgt_g * 256u,
                                           D, h, tgt_b, 0.0, NULL);
    if (out_lp_r) *out_lp_r = lpr;
    if (out_lp_g) *out_lp_g = lpg;
    if (out_lp_b) *out_lp_b = lpb;
    return lpr + lpg + lpb;
}

double wubu_omni_rgb_head_loss_grad(const WuBuOmniRGBHead *head,
                                    const float *h_seq,
                                    const int32_t *targets,
                                    size_t n_pixels,
                                    float *d_h_seq)
{
    if (!head || !h_seq || !targets || n_pixels == 0u) return 0.0;
    const uint32_t D = head->d_model;
    if (d_h_seq) memset(d_h_seq, 0, n_pixels * (size_t)D * sizeof(float));

    size_t active_channels = 0u;
    for (size_t i = 0u; i < n_pixels; i++) {
        int32_t r = targets[3u * i + 0u];
        int32_t g = targets[3u * i + 1u];
        int32_t b = targets[3u * i + 2u];
        if (r >= 0 && r < 256) {
            active_channels++;
            if (g >= 0 && g < 256) {
                active_channels++;
                if (b >= 0 && b < 256) active_channels++;
            }
        }
    }
    if (active_channels == 0u) return 0.0;
    double inv_c = 1.0 / (double)active_channels;
    double *dh_buf = d_h_seq ? (double *)calloc((size_t)D, sizeof(double)) : NULL;
    double total_nll = 0.0;

    for (size_t i = 0u; i < n_pixels; i++) {
        const float *h = h_seq + i * (size_t)D;
        int32_t r = targets[3u * i + 0u];
        int32_t g = targets[3u * i + 1u];
        int32_t b = targets[3u * i + 2u];
        if (dh_buf) memset(dh_buf, 0, (size_t)D * sizeof(double));

        if (r >= 0 && r < 256) {
            total_nll -= rgb_channel_logprob_and_grad(
                head->w_r, head->b_r, NULL, NULL, D, h, r, inv_c, dh_buf);
            if (g >= 0 && g < 256) {
                total_nll -= rgb_channel_logprob_and_grad(
                    head->w_g, head->b_g, head->e_gr + (size_t)r * 256u, NULL,
                    D, h, g, inv_c, dh_buf);
                if (b >= 0 && b < 256) {
                    total_nll -= rgb_channel_logprob_and_grad(
                        head->w_b, head->b_b,
                        head->e_br + (size_t)r * 256u,
                        head->e_bg + (size_t)g * 256u,
                        D, h, b, inv_c, dh_buf);
                }
            }
        }
        if (d_h_seq && dh_buf) {
            float *dst = d_h_seq + i * (size_t)D;
            for (uint32_t d = 0u; d < D; d++) dst[d] = (float)dh_buf[d];
        }
    }
    free(dh_buf);
    return total_nll * inv_c;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 10. Unified RGB-on-Poincare Canvas (VBI + HBI + Visible)
 *     Credit: WuBuMath/include/wubu_canvas.h + @summerAI_O Pixel + WuBuZephyr
 * ═══════════════════════════════════════════════════════════════════════════ */

WuBuOmniCanvasRegion wubu_omni_canvas_region(const WuBuOmniCanvasLayout *lay,
                                             uint32_t y, uint32_t x)
{
    if (!lay) return WUBU_CANVAS_REGION_VISIBLE;
    if (y < lay->vbi_h) return WUBU_CANVAS_REGION_VBI;
    if (lay->hbi_w > 0u && lay->width > lay->hbi_w && x >= lay->width - lay->hbi_w)
        return WUBU_CANVAS_REGION_HBI;
    return WUBU_CANVAS_REGION_VISIBLE;
}

int wubu_omni_rgb_to_poincare(const WuBuVisionZephyrStem *stem,
                              const WuBuOmniManifoldCfg *mcfg,
                              WuBuModalityId mod,
                              const float *rgb_in, size_t n_items,
                              uint32_t item_floats,
                              float *x_sub_out,
                              float *x_parent_out,
                              WuBuOmniOperatingPoint *op_out)
{
    if (!stem || !mcfg || !rgb_in || !x_parent_out || n_items == 0u ||
        (unsigned)mod >= WUBU_MOD_COUNT) return -1;
    const uint32_t D = stem->d_model;
    const uint32_t patch_floats = 3u * stem->patch_size * stem->patch_size;
    if (item_floats != 3u && item_floats != patch_floats) return -1;

    float *tang = (float *)malloc((size_t)D * sizeof(float));
    float *xsub = (float *)malloc((size_t)D * sizeof(float));
    float *tile_patch = (item_floats == 3u)
                            ? (float *)malloc((size_t)patch_floats * sizeof(float))
                            : NULL;
    if (!tang || !xsub || (item_floats == 3u && !tile_patch)) {
        free(tang); free(xsub); free(tile_patch);
        return -1;
    }

    for (size_t i = 0u; i < n_items; i++) {
        const float *src = rgb_in + i * (size_t)item_floats;
        if (item_floats == 3u) {
            /* Broadcast single RGB pixel (e.g. Text-as-RGB Pixel triplet) across
             * the shared Vision+Zephyr stem so every modality shares ONE encoder. */
            for (uint32_t p = 0u; p < stem->patch_size * stem->patch_size; p++) {
                tile_patch[3u * p + 0u] = src[0];
                tile_patch[3u * p + 1u] = src[1];
                tile_patch[3u * p + 2u] = src[2];
            }
            wubu_vision_zephyr_stem_forward(stem, tile_patch, tang);
        } else {
            wubu_vision_zephyr_stem_forward(stem, src, tang);
        }
        float *xp = x_parent_out + i * (size_t)D;
        wubu_omni_manifold_lift_to_parent(mcfg, mod, D, tang, xsub, xp);
        if (op_out) {
            wubu_omni_operating_point_probe(mcfg, mod, D, xsub, xp, false, op_out);
        }
        if (x_sub_out) {
            memcpy(x_sub_out + i * (size_t)D, xsub, (size_t)D * sizeof(float));
        }
    }

    free(tang);
    free(xsub);
    free(tile_patch);
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 11. Time-is-a-WuBu-Ball Layer: Movie-In / Movie-Out
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_omni_level_transport(const WuBuOmniManifoldCfg *cfg,
                               WuBuOmniLevel from_level,
                               WuBuOmniLevel to_level,
                               uint32_t dim,
                               const float *x_in,
                               float *x_out)
{
    if (!cfg || !x_in || !x_out || dim == 0u ||
        (unsigned)from_level >= WUBU_OMNI_LEVEL_COUNT ||
        (unsigned)to_level >= WUBU_OMNI_LEVEL_COUNT) return;
    double c_from = omni_clampd(cfg->c_level[from_level], cfg->c_min, cfg->c_max);
    double c_to   = omni_clampd(cfg->c_level[to_level],   cfg->c_min, cfg->c_max);
    double ratio  = sqrt(c_from / c_to);
    for (uint32_t i = 0u; i < dim; i++)
        x_out[i] = (float)(ratio * (double)x_in[i]);
}

static void omni_exp0(double c, uint32_t dim, const float *v, float *x_out)
{
    double sc = sqrt(c);
    double nv2 = 0.0;
    for (uint32_t i = 0u; i < dim; i++) nv2 += (double)v[i] * (double)v[i];
    double u = sc * sqrt(nv2);
    double f = (u > 1e-7) ? (tanh(u) / u) : (1.0 - (u * u) / 3.0);
    for (uint32_t i = 0u; i < dim; i++) x_out[i] = (float)(f * (double)v[i]);
}

static void omni_log0(double c, uint32_t dim, const float *x, float *v_out)
{
    double sc = sqrt(c);
    double nx2 = 0.0;
    for (uint32_t i = 0u; i < dim; i++) nx2 += (double)x[i] * (double)x[i];
    double u = sc * sqrt(nx2);
    if (u >= 0.999999) u = 0.999999;
    double f = (u > 1e-7) ? (atanh(u) / u) : (1.0 + (u * u) / 3.0);
    for (uint32_t i = 0u; i < dim; i++) v_out[i] = (float)(f * (double)x[i]);
}

int wubu_omni_movie_init(WuBuOmniMovieState *st,
                         const WuBuOmniManifoldCfg *mcfg,
                         const WuBuOmniCanvasLayout *canvas,
                         uint32_t d_model, double temporal_decay,
                         uint64_t seed)
{
    if (!st || !canvas || canvas->width == 0u || canvas->height == 0u || d_model == 0u)
        return -1;
    memset(st, 0, sizeof(*st));
    if (mcfg) st->mcfg = *mcfg;
    else wubu_omni_manifold_default_cfg(&st->mcfg);
    wubu_omni_tmrope_default_cfg(&st->tmrope);
    st->canvas         = *canvas;
    st->d_model        = d_model;
    st->frame_floats   = canvas->width * canvas->height * 3u;
    st->temporal_decay = omni_clampd(temporal_decay, 0.0, 0.99);

    st->temporal_ball = (float *)calloc((size_t)d_model, sizeof(float));
    st->enc_w         = (float *)calloc((size_t)d_model * st->frame_floats, sizeof(float));
    st->dec_w         = (float *)calloc((size_t)st->frame_floats * d_model, sizeof(float));
    st->dec_b         = (float *)calloc((size_t)st->frame_floats, sizeof(float));
    if (!st->temporal_ball || !st->enc_w || !st->dec_w || !st->dec_b) {
        wubu_omni_movie_free(st);
        return -1;
    }

    /* Initialize orthonormal-like / near-isometric paired enc_w & dec_w so
     * movie-in -> movie-out has clean signal propagation from step 0. */
    uint64_t rng = seed ? seed : 0x4D4F56494542414CULL;
    float sc = 1.0f / sqrtf((float)st->frame_floats);
    for (uint32_t d = 0u; d < d_model; d++) {
        for (uint32_t f = 0u; f < st->frame_floats; f++) {
            float w = omni_rand_uniform(&rng, -sc, sc);
            st->enc_w[(size_t)d * st->frame_floats + f] = w;
            st->dec_w[(size_t)f * d_model + d] = w * ((float)st->frame_floats / (float)d_model);
        }
    }
    return 0;
}

void wubu_omni_movie_reset(WuBuOmniMovieState *st)
{
    if (!st) return;
    st->frame_count = 0u;
    if (st->temporal_ball)
        memset(st->temporal_ball, 0, (size_t)st->d_model * sizeof(float));
}

void wubu_omni_movie_free(WuBuOmniMovieState *st)
{
    if (!st) return;
    free(st->temporal_ball);
    free(st->enc_w);
    free(st->dec_w);
    free(st->dec_b);
    memset(st, 0, sizeof(*st));
}

int wubu_omni_movie_push_frame(WuBuOmniMovieState *st,
                               const float *rgb_canvas,
                               uint32_t H, uint32_t W,
                               int32_t frame_idx,
                               float *x_temporal_out,
                               float *x_root_out,
                               double *max_bn2_out)
{
    if (!st || !rgb_canvas || H != st->canvas.height || W != st->canvas.width)
        return -1;
    const uint32_t D = st->d_model;
    const uint32_t F = st->frame_floats;
    const double c_pix  = omni_clampd(st->mcfg.c_level[WUBU_OMNI_LEVEL_PIXEL],    st->mcfg.c_min, st->mcfg.c_max);
    const double c_temp = omni_clampd(st->mcfg.c_level[WUBU_OMNI_LEVEL_TEMPORAL], st->mcfg.c_min, st->mcfg.c_max);
    const double c_root = omni_clampd(st->mcfg.c_level[WUBU_OMNI_LEVEL_ROOT],     st->mcfg.c_min, st->mcfg.c_max);

    float *v_pix   = (float *)malloc((size_t)D * sizeof(float));
    float *x_pix   = (float *)malloc((size_t)D * sizeof(float));
    float *x_can   = (float *)malloc((size_t)D * sizeof(float));
    float *v_can   = (float *)malloc((size_t)D * sizeof(float));
    float *v_rot   = (float *)malloc((size_t)D * sizeof(float));
    float *v_prev  = (float *)malloc((size_t)D * sizeof(float));
    float *v_comb  = (float *)malloc((size_t)D * sizeof(float));
    float *x_root  = (float *)malloc((size_t)D * sizeof(float));
    if (!v_pix || !x_pix || !x_can || !v_can || !v_rot || !v_prev || !v_comb || !x_root) {
        free(v_pix); free(x_pix); free(x_can); free(v_can);
        free(v_rot); free(v_prev); free(v_comb); free(x_root);
        return -1;
    }

    /* 1. Project RGB canvas (VBI + HBI + Visible) into PIXEL tangent space */
    for (uint32_t d = 0u; d < D; d++) {
        const float *wr = st->enc_w + (size_t)d * F;
        double acc = 0.0;
        for (uint32_t f = 0u; f < F; f++) acc += (double)wr[f] * (double)rgb_canvas[f];
        v_pix[d] = (float)acc;
    }

    /* 2. Lift into PIXEL Poincare ball -> transport to CANVAS ball */
    omni_exp0(c_pix, D, v_pix, x_pix);
    wubu_omni_level_transport(&st->mcfg, WUBU_OMNI_LEVEL_PIXEL, WUBU_OMNI_LEVEL_CANVAS,
                              D, x_pix, x_can);

    /* 3. Geodesic TMRoPE along time axis in tangent space before TEMPORAL ball */
    double c_can = omni_clampd(st->mcfg.c_level[WUBU_OMNI_LEVEL_CANVAS], st->mcfg.c_min, st->mcfg.c_max);
    omni_log0(c_can, D, x_can, v_can);
    WuBuOmniCoord coord = { frame_idx, 0, 0 };
    wubu_omni_tmrope_apply(&st->tmrope, &coord, D, v_can, v_rot);

    /* 4. Causal recurrence inside TEMPORAL Poincare ball (frame t depends ONLY on <= t) */
    omni_log0(c_temp, D, st->temporal_ball, v_prev);
    double dec = (st->frame_count == 0u) ? 0.0 : st->temporal_decay;
    double scale_c = sqrt(c_can / c_temp);
    for (uint32_t d = 0u; d < D; d++)
        v_comb[d] = (float)(dec * (double)v_prev[d] + (1.0 - dec) * scale_c * (double)v_rot[d]);
    omni_exp0(c_temp, D, v_comb, st->temporal_ball);
    st->frame_count++;

    /* 5. Transport TEMPORAL -> OMNI ROOT ball */
    wubu_omni_level_transport(&st->mcfg, WUBU_OMNI_LEVEL_TEMPORAL, WUBU_OMNI_LEVEL_ROOT,
                              D, st->temporal_ball, x_root);

    if (x_temporal_out) memcpy(x_temporal_out, st->temporal_ball, (size_t)D * sizeof(float));
    if (x_root_out)     memcpy(x_root_out, x_root, (size_t)D * sizeof(float));

    if (max_bn2_out) {
        double bn2_pix = 0.0, bn2_temp = 0.0, bn2_root = 0.0;
        for (uint32_t d = 0u; d < D; d++) {
            bn2_pix  += (double)x_pix[d] * (double)x_pix[d];
            bn2_temp += (double)st->temporal_ball[d] * (double)st->temporal_ball[d];
            bn2_root += (double)x_root[d] * (double)x_root[d];
        }
        double m = c_pix * bn2_pix;
        if (c_temp * bn2_temp > m) m = c_temp * bn2_temp;
        if (c_root * bn2_root > m) m = c_root * bn2_root;
        *max_bn2_out = m;
    }

    free(v_pix); free(x_pix); free(x_can); free(v_can);
    free(v_rot); free(v_prev); free(v_comb); free(x_root);
    return 0;
}

int wubu_omni_movie_decode_frame(const WuBuOmniMovieState *st,
                                 const float *x_temporal,
                                 int32_t frame_idx,
                                 float *rgb_out,
                                 uint32_t H, uint32_t W)
{
    if (!st || !x_temporal || !rgb_out || H != st->canvas.height || W != st->canvas.width)
        return -1;
    const uint32_t D = st->d_model;
    const uint32_t F = st->frame_floats;
    const double c_can = omni_clampd(st->mcfg.c_level[WUBU_OMNI_LEVEL_CANVAS], st->mcfg.c_min, st->mcfg.c_max);

    float *x_can   = (float *)malloc((size_t)D * sizeof(float));
    float *v_rot   = (float *)malloc((size_t)D * sizeof(float));
    float *v_unrot = (float *)malloc((size_t)D * sizeof(float));
    if (!x_can || !v_rot || !v_unrot) {
        free(x_can); free(v_rot); free(v_unrot);
        return -1;
    }

    /* Inverse transport TEMPORAL -> CANVAS, log_0, inverse TMRoPE */
    wubu_omni_level_transport(&st->mcfg, WUBU_OMNI_LEVEL_TEMPORAL, WUBU_OMNI_LEVEL_CANVAS,
                              D, x_temporal, x_can);
    omni_log0(c_can, D, x_can, v_rot);
    WuBuOmniCoord coord = { frame_idx, 0, 0 };
    wubu_omni_tmrope_backward(&st->tmrope, &coord, D, v_rot, v_unrot);

    for (uint32_t f = 0u; f < F; f++) {
        const float *wr = st->dec_w + (size_t)f * D;
        double acc = (double)st->dec_b[f];
        for (uint32_t d = 0u; d < D; d++) acc += (double)wr[d] * (double)v_unrot[d];
        rgb_out[f] = omni_clampf((float)acc, 0.0f, 1.0f);
    }

    free(x_can); free(v_rot); free(v_unrot);
    return 0;
}
