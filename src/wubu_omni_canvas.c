/*
 * wubu_omni_canvas.c — Unified canvas/codec contract implementation.
 */
#include "wubu_omni_canvas.h"

#include "wubu_flex_infer.h"
#include "wubu_omni.h"
#include "wubu_omni_systems.h"
#include "wubu_omni_unify.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define WUBU_CANVAS_SNAPSHOT_HEADER_U32 5u
#define WUBU_CANVAS_VIDEO_EDGE 32u
#define WUBU_CANVAS_LOSSLESS_DB 100.0

static uint64_t fnv1a_u64(uint64_t h, const void *data, size_t n)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0u; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void put_u32_le(uint8_t *dst, uint32_t v)
{
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static int square_dims(size_t n_pixels, uint32_t *w_out, uint32_t *h_out)
{
    if (n_pixels == 0u || n_pixels > 0xFFFFFFFFULL)
        return -1;
    uint32_t guess = (uint32_t)sqrt((double)n_pixels);
    if (guess == 0u)
        guess = 1u;
    while (guess > 1u && (n_pixels % (size_t)guess) != 0u)
        guess--;
    *w_out = guess;
    *h_out = (uint32_t)(n_pixels / (size_t)guess);
    return 0;
}

static int image_roundtrip(const uint8_t *in, size_t n, uint8_t *out,
                           double *metric)
{
    if (n == 0u || (n % 3u) != 0u)
        return -1;
    uint32_t w = 0u, h = 0u;
    if (square_dims(n / 3u, &w, &h) != 0)
        return -1;
    WuBuVisualCodecCfg cfg;
    wubu_sys_visual_codec_default_cfg(&cfg);
    size_t cap = wubu_sys_visual_encoded_size(w, h, 1u, &cfg);
    if (cap == 0u)
        return -1;
    uint8_t *packed = (uint8_t *)malloc(cap);
    if (!packed)
        return -1;
    size_t packed_len = 0u;
    int rc_e = wubu_sys_visual_encode_rgb(in, w, h, &cfg, packed, cap,
                                          &packed_len);
    int rc_d = (rc_e == WUBU_SYS_OK)
                   ? wubu_sys_visual_decode_rgb(packed, packed_len, w, h,
                                                &cfg, out)
                   : -1;
    free(packed);
    if (rc_e != WUBU_SYS_OK || rc_d != WUBU_SYS_OK)
        return -1;
    *metric = wubu_sys_psnr(in, out, n, 255.0);
    return 0;
}

static int audio_roundtrip(const uint8_t *in, size_t n, uint8_t *out,
                           double *metric)
{
    if (n == 0u || (n % sizeof(float)) != 0u)
        return -1;
    WuBuOmniUnifyCfg ucfg;
    wubu_omni_unify_default_cfg(&ucfg);
    WuBuZephyrCfg z = ucfg.zephyr;
    size_t n_samples = n / sizeof(float);
    size_t tile_bytes = (size_t)z.res * (size_t)z.res * 3u;
    if (tile_bytes == 0u)
        return -1;
    uint8_t *tile = (uint8_t *)malloc(tile_bytes);
    if (!tile)
        return -1;
    const float *ref = (const float *)in;
    float *rec = (float *)out;
    int rc_e = wubu_omni_audio_rgb_encode(&z, ref, n_samples, tile);
    size_t wrote = 0u;
    int rc_d = (rc_e == 0)
                   ? wubu_omni_audio_rgb_decode(&z, tile, rec, n_samples,
                                                &wrote)
                   : -1;
    free(tile);
    if (rc_e != 0 || rc_d != 0 || wrote != n_samples)
        return -1;
    *metric = wubu_zephyr_snr_db(ref, rec, n_samples);
    return 0;
}

static int video_roundtrip(const uint8_t *in, size_t n, uint8_t *out,
                           double *metric)
{
    const uint32_t w = WUBU_CANVAS_VIDEO_EDGE;
    const uint32_t h = WUBU_CANVAS_VIDEO_EDGE;
    const size_t frame_bytes = (size_t)w * (size_t)h * 3u;
    if (n == 0u || (n % frame_bytes) != 0u)
        return -1;
    uint32_t n_frames = (uint32_t)(n / frame_bytes);
    WuBuVisualCodecCfg cfg;
    wubu_sys_visual_codec_default_cfg(&cfg);
    size_t cap = wubu_sys_visual_encoded_size(w, h, n_frames, &cfg);
    if (cap == 0u)
        return -1;
    uint8_t *packed = (uint8_t *)malloc(cap);
    if (!packed)
        return -1;
    size_t packed_len = 0u;
    int rc_e = wubu_sys_video_encode_rgb(in, n_frames, w, h, &cfg, packed,
                                         cap, &packed_len);
    int rc_d = (rc_e == WUBU_SYS_OK)
                   ? wubu_sys_video_decode_rgb(packed, packed_len, w, h, &cfg,
                                               out, n)
                   : -1;
    if (rc_e != WUBU_SYS_OK || rc_d != WUBU_SYS_OK) {
        free(packed);
        return -1;
    }
    double psnr_sum = 0.0;
    for (uint32_t f = 0u; f < n_frames; f++) {
        size_t off = (size_t)f * frame_bytes;
        psnr_sum += wubu_sys_psnr(in + off, out + off, frame_bytes, 255.0);
    }
    free(packed);
    *metric = psnr_sum / (double)n_frames;
    return 0;
}

static int text_roundtrip(const uint8_t *in, size_t n, uint8_t *out,
                          size_t out_cap, double *metric)
{
    WuBuOmniPixelText pt;
    memset(&pt, 0, sizeof(pt));
    if (wubu_omni_bytes_to_rgb(in, n, &pt) != 0)
        return -1;
    int written = wubu_omni_rgb_to_bytes(pt.rgb, pt.n_pixels, n, out,
                                         out_cap);
    int exact = (written == (int)n && memcmp(out, in, n) == 0);
    wubu_omni_pixel_text_free(&pt);
    if (written != (int)n)
        return -1;
    *metric = exact ? WUBU_CANVAS_LOSSLESS_DB
                    : wubu_sys_psnr(in, out, n, 255.0);
    return 0;
}

int wubu_omni_canvas_codec_roundtrip(int mod, const void *in, size_t n,
                                     void *out, size_t out_cap,
                                     double *metric_out)
{
    if (!in || !out || !metric_out || n == 0u || out_cap < n)
        return -1;
    const uint8_t *src = (const uint8_t *)in;
    uint8_t *dst = (uint8_t *)out;
    double metric = 0.0;
    int rc = -1;
    switch ((WuBuModalityId)mod) {
    case WUBU_MOD_TEXT:
        rc = text_roundtrip(src, n, dst, out_cap, &metric);
        break;
    case WUBU_MOD_IMAGE:
        rc = image_roundtrip(src, n, dst, &metric);
        break;
    case WUBU_MOD_ZEPHYR_AUDIO:
    case WUBU_MOD_RAW_AUDIO:
        rc = audio_roundtrip(src, n, dst, &metric);
        break;
    case WUBU_MOD_VIDEO:
        rc = video_roundtrip(src, n, dst, &metric);
        break;
    default:
        rc = -1;
        break;
    }
    if (rc != 0)
        return -1;
    *metric_out = metric;
    return 0;
}

int wubu_omni_canvas_replay_snapshot(const void *canvas, void *out,
                                     size_t out_cap, uint64_t *hash_out)
{
    if (!canvas || !hash_out)
        return -1;
    const WuBuCanvas2D *c = (const WuBuCanvas2D *)canvas;
    if (!c->cells || c->width == 0u || c->height == 0u)
        return -1;
    size_t n_cells = (size_t)c->width * (size_t)c->height;
    size_t header_bytes = (size_t)WUBU_CANVAS_SNAPSHOT_HEADER_U32 * 4u;
    size_t total = header_bytes + n_cells * sizeof(uint32_t);
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf)
        return -1;
    uint32_t header[WUBU_CANVAS_SNAPSHOT_HEADER_U32];
    header[0] = c->width;
    header[1] = c->height;
    header[2] = c->vocab;
    header[3] = c->cursor_x;
    header[4] = c->cursor_y;
    for (uint32_t i = 0u; i < WUBU_CANVAS_SNAPSHOT_HEADER_U32; i++)
        put_u32_le(buf + (size_t)i * 4u, header[i]);
    for (size_t i = 0u; i < n_cells; i++)
        put_u32_le(buf + header_bytes + i * 4u, c->cells[i]);
    uint64_t h = 1469598103934665603ULL;
    h = fnv1a_u64(h, buf, total);
    h ^= wubu_flex_canvas_hash(c);
    *hash_out = h;
    int written = 0;
    if (out) {
        if (out_cap < total) {
            free(buf);
            return -1;
        }
        memcpy(out, buf, total);
        written = (int)total;
    }
    free(buf);
    return written;
}

int wubu_omni_canvas_cross_modal_retrieve(const float *query,
                                          const float *candidates,
                                          size_t n, uint32_t dim,
                                          uint32_t topk,
                                          uint32_t *idx_out,
                                          double *score_out)
{
    if (!query || !candidates || !idx_out || !score_out || dim == 0u)
        return -1;
    if (n == 0u || topk == 0u)
        return 0;
    uint32_t k = (topk < n) ? topk : (uint32_t)n;
    double qnorm = 0.0;
    for (uint32_t d = 0u; d < dim; d++)
        qnorm += (double)query[d] * (double)query[d];
    qnorm = sqrt(qnorm);
    for (uint32_t r = 0u; r < k; r++) {
        double best_score = -2.0;
        size_t best_i = 0u;
        int found = 0;
        for (size_t i = 0u; i < n; i++) {
            int used = 0;
            for (uint32_t j = 0u; j < r; j++)
                if (idx_out[j] == (uint32_t)i) { used = 1; break; }
            if (used)
                continue;
            const float *cand = candidates + i * (size_t)dim;
            double dot = 0.0, cnorm = 0.0;
            for (uint32_t d = 0u; d < dim; d++) {
                double v = (double)cand[d];
                dot += (double)query[d] * v;
                cnorm += v * v;
            }
            cnorm = sqrt(cnorm);
            double denom = qnorm * cnorm;
            double score = (denom > 1e-12) ? dot / denom : 0.0;
            if (!found || score > best_score) {
                best_score = score;
                best_i = i;
                found = 1;
            }
        }
        if (!found)
            break;
        idx_out[r] = (uint32_t)best_i;
        score_out[r] = best_score;
    }
    return (int)k;
}

int wubu_omni_canvas_loss_parity(const void *stream, double *delta_out)
{
    if (!stream || !delta_out)
        return -1;
    const WuBuOmniCanvasLossStream *s =
        (const WuBuOmniCanvasLossStream *)stream;
    if (!s->per_token_loss || !s->per_token_mod || s->n_tokens == 0u)
        return -1;
    double mod_sum[WUBU_MOD_COUNT];
    size_t mod_tok[WUBU_MOD_COUNT];
    memset(mod_sum, 0, sizeof(mod_sum));
    memset(mod_tok, 0, sizeof(mod_tok));
    double uniform_sum = 0.0;
    for (size_t i = 0u; i < s->n_tokens; i++) {
        uint8_t m = s->per_token_mod[i];
        if (m >= (uint8_t)WUBU_MOD_COUNT)
            return -1;
        double l = s->per_token_loss[i];
        if (!isfinite(l))
            return -1;
        mod_sum[m] += l;
        mod_tok[m]++;
        uniform_sum += l;
    }
    double mod_loss[WUBU_MOD_COUNT];
    double mod_ent[WUBU_MOD_COUNT];
    for (uint32_t m = 0u; m < (uint32_t)WUBU_MOD_COUNT; m++) {
        mod_loss[m] = mod_sum[m];
        mod_ent[m] = 0.5;
    }
    WuBuOmniLossBalancer lb;
    wubu_omni_loss_balancer_init(&lb);
    double mult[WUBU_MOD_COUNT];
    double weighted = wubu_omni_loss_balance(&lb, mod_loss, mod_tok,
                                             mod_ent, mult);
    double mean_loss = uniform_sum / (double)s->n_tokens;
    double scale = fabs(mean_loss);
    if (scale < 1e-9)
        scale = 1e-9;
    *delta_out = fabs(weighted - mean_loss) / scale;
    return 0;
}

int wubu_omni_canvas_token_budget(int mod, const void *item, size_t n,
                                  uint32_t *tokens_out)
{
    if (!tokens_out)
        return -1;
    if (mod < 0 || mod >= (int)WUBU_MOD_COUNT)
        return -1;
    if (n > 0u && !item)
        return -1;
    size_t pixels = (n + 2u) / 3u;
    if (pixels > 0xFFFFFFFFULL)
        return -1;
    *tokens_out = (uint32_t)pixels;
    return 0;
}
