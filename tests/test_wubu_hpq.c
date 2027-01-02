/*
 * test_wubu_hpq.c -- G6 hyperbolic residual VQ latent codec gate.
 *
 * Covers the ported staged geodesic residual VQ (wubu_hpq) + CABAC stream
 * (wubu_cabac), the live Omni tile/audio HPQ latent path and the bits/vector,
 * distortion and PSNR yardsticks against the fp32-latent and mean-RGB
 * quant_levels controls.
 *
 * Synthetic frames use the gen_train_ppm procedural generator (static colour,
 * linear motion, rotation, zoom, multi-object). Audio is a deterministic
 * multi-tone chirp WAV fixture (no held-out audio corpus is tracked in-tree).
 */
#include "wubu_hpq.h"
#include "wubu_omni.h"
#include "wubu_model.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static unsigned rng_step(unsigned *s)
{
    *s = (*s) * 1664525u + 1013904223u;
    return *s;
}

static float rng_unit(unsigned *s)
{
    return (float)((rng_step(s) >> 8) & 0xFFFFFFu) / 16777216.0f;
}

static double clamp01_test(double v)
{
    if (v < 0.0) return 0.0;
    if (v > 1.0) return 1.0;
    return v;
}

/* Deterministic procedural frame generator matching WuBuMath/tools/gen_train_ppm.c */
static void gen_frame_latents_rgb(uint8_t *rgb_out, int W, int H, int frame_num,
                                  int total_frames, int category, int seed)
{
    const double two_pi = 6.283185307179586;
    double t = (double)frame_num / (double)total_frames;
    double phase = t * two_pi;
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            double u = (double)x / (double)(W - 1);
            double v = (double)y / (double)(H - 1);
            double r = 0.5, g = 0.5, b = 0.5;
            switch (category) {
            case 0:
                r = 0.5 + 0.4 * sin(phase + u * 3.0 + seed);
                g = 0.5 + 0.4 * sin(phase * 1.3 + v * 2.0 + seed * 1.1);
                b = 0.5 + 0.4 * cos(phase * 0.7 + (u + v) * 2.5 + seed * 0.9);
                break;
            case 1: {
                double offset = fmod(t * 2.0 + seed * 0.1, 1.0);
                double cx = u - offset, cy = v - 0.5;
                double dist = sqrt(cx * cx + cy * cy);
                r = fmax(0.0, 1.0 - dist * 2.0);
                g = fmax(0.0, 1.0 - dist * 2.5) * 0.5;
                b = fmax(0.0, 1.0 - dist * 1.5) * 0.8;
                break;
            }
            case 2: {
                double cx = u - 0.5, cy = v - 0.5;
                double angle = atan2(cy, cx) + phase * (1.0 + seed * 0.2);
                double dist = sqrt(cx * cx + cy * cy);
                double ring = fmod(angle * 3.0 + dist * 10.0, 1.0);
                r = ring * (1.0 - dist);
                g = ring * dist;
                b = (1.0 - ring) * (1.0 - dist * 0.5);
                break;
            }
            case 3: {
                double zoom = 1.0 + 0.5 * sin(phase * 2.0 + seed);
                double cx = (u - 0.5) * zoom + 0.5;
                double cy = (v - 0.5) * zoom + 0.5;
                double dist = sqrt((cx - 0.5) * (cx - 0.5) + (cy - 0.5) * (cy - 0.5));
                r = fmax(0.0, 1.0 - dist * 3.0);
                g = fmax(0.0, 1.0 - dist * 2.0) * 0.7;
                b = fmax(0.0, 1.0 - dist * 4.0) * 0.3;
                break;
            }
            default: {
                r = g = b = 0.05;
                for (int obj = 0; obj < 3; obj++) {
                    double ox = 0.5 + 0.3 * sin(phase * (1.0 + obj * 0.3) + obj * 2.094 + seed);
                    double oy = 0.5 + 0.3 * cos(phase * (0.7 + obj * 0.2) + obj * 2.094 + seed);
                    double dist = sqrt((u - ox) * (u - ox) + (v - oy) * (v - oy));
                    double intensity = fmax(0.0, 1.0 - dist * 8.0);
                    if (obj == 0) r += intensity;
                    if (obj == 1) g += intensity;
                    if (obj == 2) b += intensity;
                }
                break;
            }
            }
            if (r < 0.0) r = 0.0;
            if (r > 1.0) r = 1.0;
            if (g < 0.0) g = 0.0;
            if (g > 1.0) g = 1.0;
            if (b < 0.0) b = 0.0;
            if (b > 1.0) b = 1.0;
            size_t off = ((size_t)y * (size_t)W + (size_t)x) * 3u;
            rgb_out[off + 0u] = (uint8_t)lround(r * 255.0);
            rgb_out[off + 1u] = (uint8_t)lround(g * 255.0);
            rgb_out[off + 2u] = (uint8_t)lround(b * 255.0);
        }
    }
}

static uint8_t *build_wav_fixture(uint32_t sample_rate, size_t n_samples,
                                  size_t *out_len)
{
    size_t data_bytes = n_samples * 2u;
    size_t total = 44u + data_bytes;
    uint8_t *wav = (uint8_t *)calloc(total, 1u);
    if (!wav) return NULL;
    memcpy(wav, "RIFF", 4u);
    wav[4] = (uint8_t)((36u + data_bytes) & 0xFFu);
    wav[5] = (uint8_t)(((36u + data_bytes) >> 8) & 0xFFu);
    wav[6] = (uint8_t)(((36u + data_bytes) >> 16) & 0xFFu);
    wav[7] = (uint8_t)(((36u + data_bytes) >> 24) & 0xFFu);
    memcpy(wav + 8u, "WAVE", 4u);
    memcpy(wav + 12u, "fmt ", 4u);
    wav[16] = 16u;
    wav[20] = 1u;  /* PCM */
    wav[22] = 1u;  /* mono */
    wav[24] = (uint8_t)(sample_rate & 0xFFu);
    wav[25] = (uint8_t)((sample_rate >> 8) & 0xFFu);
    wav[26] = (uint8_t)((sample_rate >> 16) & 0xFFu);
    wav[27] = (uint8_t)((sample_rate >> 24) & 0xFFu);
    uint32_t byte_rate = sample_rate * 2u;
    wav[28] = (uint8_t)(byte_rate & 0xFFu);
    wav[29] = (uint8_t)((byte_rate >> 8) & 0xFFu);
    wav[30] = (uint8_t)((byte_rate >> 16) & 0xFFu);
    wav[31] = (uint8_t)((byte_rate >> 24) & 0xFFu);
    wav[32] = 2u;
    wav[34] = 16u;
    memcpy(wav + 36u, "data", 4u);
    wav[40] = (uint8_t)(data_bytes & 0xFFu);
    wav[41] = (uint8_t)((data_bytes >> 8) & 0xFFu);
    wav[42] = (uint8_t)((data_bytes >> 16) & 0xFFu);
    wav[43] = (uint8_t)((data_bytes >> 24) & 0xFFu);

    const double two_pi = 6.283185307179586;
    double duration = (double)n_samples / (double)sample_rate;
    for (size_t i = 0u; i < n_samples; i++) {
        double t = (double)i / (double)sample_rate;
        double chirp = two_pi * (220.0 * t + 0.5 * (1760.0 - 220.0) * t * t / duration);
        double value = 0.36 * sin(two_pi * 440.0 * t) + 0.28 * sin(two_pi * 660.0 * t + 0.3)
                     + 0.22 * sin(two_pi * 1320.0 * t + 0.7) + 0.14 * sin(chirp);
        if (value < -1.0) value = -1.0;
        if (value > 1.0) value = 1.0;
        int16_t sample = (int16_t)lround(value * 32767.0);
        wav[44u + i * 2u] = (uint8_t)((uint16_t)sample & 0xFFu);
        wav[44u + i * 2u + 1u] = (uint8_t)(((uint16_t)sample >> 8) & 0xFFu);
    }
    if (out_len) *out_len = total;
    return wav;
}

static void test_hpq_core(void)
{
    enum { N = 128, D = 3 };
    float pts[N * D];
    unsigned s = 20260102u;
    for (int i = 0; i < N * D; i++) pts[i] = rng_unit(&s);

    WuBuHPQ q;
    CHECK(wubu_hpq_build(pts, N, D, 2, 8, 1.0f, 0.999f, 6, 42u, &q) == 0,
          "HPQ build (L=2 K=8) succeeds");
    CHECK(q.L == 2 && q.K == 8 && q.D == D, "HPQ shape");
    CHECK(wubu_hpq_bits_per_vector(&q) == 6, "HPQ nominal bits/vector = L*log2(K)");

    int codes[2 * N];
    int codes_ok = 1;
    for (int i = 0; i < N; i++) {
        if (wubu_hpq_encode(&q, pts + (size_t)i * D, codes + (size_t)i * 2) != 0)
            codes_ok = 0;
        for (int l = 0; l < 2; l++) {
            if (codes[i * 2 + l] < 0 || codes[i * 2 + l] >= 8) codes_ok = 0;
        }
    }
    CHECK(codes_ok, "HPQ codes in [0,K)");

    double geo = 0.0;
    double mse = wubu_hpq_distortion(&q, pts, N, codes, &geo);
    CHECK(mse > 0.0 && isfinite(mse), "HPQ distortion finite (mse=%.6f)", mse);
    CHECK(geo > 0.0 && isfinite(geo), "HPQ geodesic distortion finite (%.6f)", geo);
    CHECK(wubu_hpq_geodesic(pts, pts, D, 1.0f) < 1e-6,
          "geodesic distance of identical points is ~0");

    /* ball projection keeps points inside the cap */
    float v[3] = { 3.0f, 4.0f, 0.0f };
    wubu_hpq_project(v, 3, 0.999f);
    CHECK(sqrtf(v[0] * v[0] + v[1] * v[1]) <= 0.999f + 1e-5f,
          "ball projection enforces the cap");

    /* more stages => lower distortion (monotone refinement) */
    double mse_by_stage[4];
    for (int L = 1; L <= 3; L++) {
        WuBuHPQ ql;
        CHECK(wubu_hpq_build(pts, N, D, L, 8, 1.0f, 0.999f, 6, 42u, &ql) == 0,
              "HPQ build L=%d", L);
        mse_by_stage[L] = wubu_hpq_distortion(&ql, pts, N, NULL, NULL);
        wubu_hpq_free(&ql);
    }
    CHECK(mse_by_stage[2] < mse_by_stage[1] &&
          mse_by_stage[3] < mse_by_stage[2],
          "HPQ distortion decreases with stages (%.6f > %.6f > %.6f)",
          mse_by_stage[1], mse_by_stage[2], mse_by_stage[3]);

    /* CABAC stream round-trip */
    size_t bound = wubu_hpq_stream_bound(&q, N);
    uint8_t *stream = (uint8_t *)malloc(bound);
    CHECK(stream != NULL, "stream buffer allocation");
    size_t nbytes = 0u;
    CHECK(wubu_hpq_stream_encode(&q, pts, N, stream, bound, &nbytes) == 0,
          "HPQ CABAC stream encode");
    CHECK(nbytes > 0u && nbytes <= bound, "HPQ stream size (%zu)", nbytes);

    WuBuHPQ qd;
    float rec[N * D];
    int n_out = 0;
    CHECK(wubu_hpq_stream_decode(stream, nbytes, &qd, rec, N, &n_out) == 0,
          "HPQ CABAC stream decode");
    CHECK(n_out == N, "HPQ stream vector count round-trips (%d)", n_out);

    double mse_rt = 0.0;
    for (int i = 0; i < N * D; i++) {
        double df = (double)pts[i] - (double)rec[i];
        mse_rt += df * df;
    }
    mse_rt /= (double)(N * D);
    CHECK(fabs(mse_rt - mse) < 1e-9,
          "stream round-trip reproduces the encode distortion (%.9f vs %.9f)", mse_rt, mse);

    double measured_bits = 8.0 * (double)nbytes / (double)N;
    double fp32_bits = 32.0 * (double)D;
    printf("[metric] hpq_core bits_per_vector=%.3f fp32_bits_per_vector=%.1f "
           "mse=%.6f geodesic=%.4f\n", measured_bits, fp32_bits, mse, geo);
    CHECK(measured_bits * 2.0 <= fp32_bits,
          "HPQ stream >=2x lower latent bytes than fp32 (%.2f vs %.1f bits/vector)",
          measured_bits, fp32_bits);

    wubu_hpq_free(&q);
    wubu_hpq_free(&qd);
    free(stream);
}

static double tile_psnr(const uint8_t *a, const uint8_t *b, size_t n)
{
    double sse = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = ((double)a[i] - (double)b[i]) / 255.0;
        sse += d * d;
    }
    double mse = sse / (double)n;
    return (mse <= 1e-18) ? 120.0 : 10.0 * log10(1.0 / mse);
}

static void test_omni_tile_roundtrip(void)
{
    enum { W = 64, H = 64 };
    uint8_t frame[W * H * 3];
    gen_frame_latents_rgb(frame, W, H, 3, 8, 4, 2);

    WuBuOmniBridgeCfg cfg;
    wubu_omni_bridge_default_cfg(&cfg, WUBU_OMNI_VOCAB_SIZE);
    CHECK(cfg.hpq_stages > 0u && cfg.hpq_codewords > 0u,
          "HPQ latent path is ON by default");
    cfg.max_tokens = 4096u;

    uint32_t tokens[256];
    WuBuOmniBridgeReport rep;
    int n = wubu_omni_tile_to_tokens(&cfg, frame, W, H, WUBU_MOD_IMAGE, 0u, 0u,
                                    WUBU_OMNI_VOCAB_SIZE, tokens, 256u, &rep);
    CHECK(n == 16, "HPQ tile emit yields 16 patch tokens (got %d)", n);
    CHECK(rep.hpq_stages == cfg.hpq_stages && rep.hpq_codewords == cfg.hpq_codewords,
          "report carries HPQ stages/codewords");
    CHECK(rep.hpq_distortion >= 0.0 && isfinite(rep.hpq_distortion),
          "report carries latent distortion (%.6f)", rep.hpq_distortion);
    CHECK(rep.hpq_bits_per_vector > 0.0 && isfinite(rep.hpq_bits_per_vector),
          "report carries bits/vector (%.2f)", rep.hpq_bits_per_vector);
    CHECK(rep.hpq_heldout,
          "tile HPQ distortion is measured on a held-out split");
    CHECK(rep.hpq_eval_vectors > 0u && rep.hpq_eval_vectors < (uint32_t)n,
          "tile HPQ reports only the held-out vectors (%u of %d)",
          rep.hpq_eval_vectors, n);
    int tok_ok = 1;
    for (int i = 0; i < n; i++) if (tokens[i] >= WUBU_OMNI_VOCAB_SIZE) tok_ok = 0;
    CHECK(tok_ok, "HPQ tokens inside the vocabulary");

    /* legacy mean-RGB quant_levels control for distortion comparison */
    WuBuOmniBridgeCfg lcfg = cfg;
    lcfg.hpq_stages = 0u;
    lcfg.hpq_codewords = 0u;
    uint32_t ltokens[256];
    WuBuOmniBridgeReport lrep;
    int ln = wubu_omni_tile_to_tokens(&lcfg, frame, W, H, WUBU_MOD_IMAGE, 0u, 0u,
                                      WUBU_OMNI_VOCAB_SIZE, ltokens, 256u, &lrep);
    CHECK(ln == n, "legacy control emits the same token count (%d)", ln);
    /* Like-for-like control: legacy mean-RGB quant_levels error evaluated on
     * the SAME held-out patch indices the HPQ distortion uses (i % 4 == 3). */
    uint32_t levels = lcfg.quant_levels;
    if (levels < 2u) levels = 2u;
    while (levels > 2u &&
           (uint64_t)levels * (uint64_t)levels * (uint64_t)levels >
               (uint64_t)WUBU_OMNI_VOCAB_SIZE)
        levels--;
    double legacy_mse = 0.0;
    int legacy_n = 0;
    const int ps = (int)rep.patch_size;
    for (int i = 0; i < 16; i++) {
        if ((i & 3) != 3) continue;
        int py = i / 4, px = i % 4;
        double s[3] = { 0.0, 0.0, 0.0 };
        for (int dy = 0; dy < ps; dy++)
            for (int dx = 0; dx < ps; dx++) {
                size_t o = (((size_t)(py * ps + dy)) * W +
                            (size_t)(px * ps + dx)) * 3u;
                s[0] += (double)frame[o + 0u];
                s[1] += (double)frame[o + 1u];
                s[2] += (double)frame[o + 2u];
            }
        for (int c = 0; c < 3; c++) {
            double mean = s[c] / ((double)ps * (double)ps * 255.0);
            double qv = (double)lround(clamp01_test(mean) *
                                       (double)(levels - 1u)) /
                        (double)(levels - 1u);
            double df = mean - qv;
            legacy_mse += df * df;
            legacy_n++;
        }
    }
    legacy_mse = legacy_n ? legacy_mse / (double)legacy_n : 0.0;
    double legacy_psnr = (legacy_mse <= 1e-18)
        ? 120.0 : 10.0 * log10(1.0 / legacy_mse);
    printf("[metric] omni_tile hpq_heldout_mse=%.6f legacy_heldout_mse=%.6f "
           "hpq_psnr=%.3f legacy_psnr=%.3f hpq_bits_per_vector=%.2f "
           "fp32_bits_per_vector=96.0 eval_vectors=%u\n",
           rep.hpq_distortion, legacy_mse, rep.quant_psnr_db, legacy_psnr,
           rep.hpq_bits_per_vector, rep.hpq_eval_vectors);
    CHECK(rep.hpq_distortion <= legacy_mse,
          "held-out HPQ distortion no worse than mean-RGB quant_levels "
          "(%.6f <= %.6f)", rep.hpq_distortion, legacy_mse);

    /* CABAC stream encode -> decode -> RGB tile round-trip */
    uint32_t itokens[256];
    size_t sc = 65536u;
    uint8_t *stream = (uint8_t *)calloc(sc, 1u);
    WuBuOmniBridgeReport erep;
    size_t sbytes = 0u;
    int en = wubu_omni_tile_hpq_encode(&cfg, frame, W, H, WUBU_OMNI_VOCAB_SIZE,
                                       itokens, 256u, stream, sc, &sbytes, &erep);
    CHECK(en == n, "tile HPQ encode emits the same tokens (%d)", en);
    CHECK(sbytes > 0u && sbytes < sc, "tile HPQ CABAC stream written (%zu bytes)", sbytes);

    uint8_t *decoded = (uint8_t *)calloc((size_t)W * H * 3u, 1u);
    int dn = wubu_omni_tile_hpq_decode(stream, sbytes, W, H, rep.patch_size,
                                       rep.patch_size, decoded);
    CHECK(dn == n, "tile HPQ decode returns %d vectors", dn);
    double psnr = tile_psnr(frame, decoded, (size_t)W * H * 3u);
    printf("[metric] omni_tile_roundtrip psnr_db=%.3f (legacy %.3f) tokens=%d "
           "bits_per_vector=%.2f\n", psnr, lrep.quant_psnr_db, n,
           rep.hpq_bits_per_vector);
    CHECK(psnr > 15.0, "tile HPQ round-trip PSNR is sane (%.2f dB)", psnr);

    /* A clipped stream_cap must propagate the CABAC failure instead of
     * reporting nominal L*log2(K) bits. */
    uint8_t tiny[64];
    uint32_t ttok[256];
    WuBuOmniBridgeReport trap;
    size_t tbytes = 0u;
    int trc = wubu_omni_tile_hpq_encode(&cfg, frame, W, H, WUBU_OMNI_VOCAB_SIZE,
                                        ttok, 256u, tiny, sizeof(tiny),
                                        &tbytes, &trap);
    CHECK(trc < 0,
          "HPQ tile encode propagates CABAC stream_cap failure (rc=%d)", trc);

    free(decoded);
    free(stream);
}

/* Untrusted-stream header bounds: the tile decoder must reject a non-3D
 * header before writing into its 3 * max_vecs buffer, and the parser must
 * reject L/K/D beyond its caps and overflowing L*K*D. */
static void test_hpq_stream_bounds(void)
{
    enum { N = 8 };
    float pts3[N * 3];
    unsigned s = 4242u;
    for (int i = 0; i < N * 3; i++) pts3[i] = rng_unit(&s);

    /* D=4 stream rejected by the 3-channel tile decoder. */
    float pts4[N * 4];
    for (int i = 0; i < N * 4; i++) pts4[i] = rng_unit(&s);
    WuBuHPQ q4;
    CHECK(wubu_hpq_build(pts4, N, 4, 2, 4, 0.1f, 0.999f, 2, 5u, &q4) == 0,
          "D=4 crafted codebook builds");
    size_t b4 = wubu_hpq_stream_bound(&q4, N);
    uint8_t *s4 = (uint8_t *)malloc(b4);
    size_t nb4 = 0u;
    CHECK(s4 && wubu_hpq_stream_encode(&q4, pts4, N, s4, b4, &nb4) == 0,
          "D=4 crafted stream encodes (%zu bytes)", nb4);
    if (s4) {
        uint8_t rgb[64 * 64 * 3];
        memset(rgb, 0, sizeof(rgb));
        int rc = wubu_omni_tile_hpq_decode(s4, nb4, 64u, 64u, 16u, 16u, rgb);
        CHECK(rc < 0,
              "tile HPQ decode rejects D!=3 stream before writing (rc=%d)", rc);
        free(s4);
    }
    wubu_hpq_free(&q4);

    /* L beyond the parser cap is rejected even with a well-formed payload. */
    WuBuHPQ qbig;
    CHECK(wubu_hpq_build(pts3, N, 3, WUBU_HPQ_MAX_STAGES + 1, 2, 0.1f, 0.999f,
                         1, 5u, &qbig) == 0,
          "L>cap codebook builds");
    size_t bb = wubu_hpq_stream_bound(&qbig, N);
    uint8_t *sb = (uint8_t *)malloc(bb);
    size_t nbb = 0u;
    CHECK(sb && wubu_hpq_stream_encode(&qbig, pts3, N, sb, bb, &nbb) == 0,
          "L>cap stream encodes (%zu bytes)", nbb);
    if (sb) {
        WuBuHPQ qd;
        float rec[N * 3];
        int nout = 0;
        CHECK(wubu_hpq_stream_decode(sb, nbb, &qd, rec, N, &nout) < 0,
              "stream decode rejects L beyond WUBU_HPQ_MAX_STAGES");
        free(sb);
    }
    wubu_hpq_free(&qbig);

    /* Overflowing L*K*D in a crafted header is rejected, not wrapped. */
    uint8_t bad[WUBU_HPQ_STREAM_HEADER];
    memset(bad, 0, sizeof(bad));
    bad[0] = 'W'; bad[1] = 'H'; bad[2] = 'P'; bad[3] = 'Q';
    int32_t huge = 0x7fffffff;
    int32_t one = 1;
    float f1 = 0.1f, f2 = 0.999f;
    memcpy(bad + 4u, &huge, 4u);
    memcpy(bad + 8u, &huge, 4u);
    memcpy(bad + 12u, &huge, 4u);
    memcpy(bad + 16u, &f1, 4u);
    memcpy(bad + 20u, &f2, 4u);
    memcpy(bad + 24u, &one, 4u);
    WuBuHPQ qbad;
    float recbad[12];
    int nb = 0;
    CHECK(wubu_hpq_stream_decode(bad, sizeof(bad), &qbad, recbad, 4u, &nb) < 0,
          "stream decode rejects overflowing L*K*D header");
}

static void test_omni_audio_roundtrip(void)
{
    WuBuOmniBridgeCfg cfg;
    wubu_omni_bridge_default_cfg(&cfg, WUBU_OMNI_VOCAB_SIZE);
    WuBuZephyrCfg zc;
    wubu_zephyr_default_cfg(&zc);

    size_t n_samples = (size_t)zc.sample_rate;
    size_t wav_len = 0u;
    uint8_t *wav = build_wav_fixture(zc.sample_rate, n_samples, &wav_len);
    CHECK(wav != NULL, "WAV fixture allocation");
    if (!wav) return;

    uint32_t tokens[4096];
    WuBuOmniBridgeReport rep;
    int n_tok = wubu_omni_wav_to_tokens(&cfg, &zc, wav, wav_len,
                                        WUBU_OMNI_VOCAB_SIZE, tokens, 4096u, &rep);
    CHECK(n_tok > 0, "WAV -> WuBuZephyr -> HPQ tokens succeeds (%d)", n_tok);
    CHECK(rep.snr_ok, "WuBuZephyr round-trip SNR clears the gate (%.2f dB)",
          rep.zephyr_snr_db);
    CHECK(rep.hpq_stages == cfg.hpq_stages && rep.hpq_bits_per_vector > 0.0,
          "audio report carries HPQ stages and bits/vector");

    /* Zephyr RGB tile round-trip through the HPQ CABAC stream */
    float *pcm = (float *)calloc(n_samples, sizeof(float));
    uint32_t sr = 0u;
    uint16_t ch = 0u;
    size_t got = 0u;
    CHECK(pcm != NULL, "pcm buffer");
    CHECK(pcm && wubu_omni_wav_parse_pcm16(wav, wav_len, &sr, &ch, pcm,
                                           n_samples, &got) == 0 && got > 0u,
          "WAV PCM parse (%zu samples)", got);
    size_t tile_bytes = (size_t)zc.res * (size_t)zc.res * 3u;
    uint8_t *tile = (uint8_t *)calloc(tile_bytes + 1u, 1u);
    size_t n_tiles = 0u;
    CHECK(tile && wubu_omni_pcm_to_zephyr_tiles(&zc, pcm, got, tile, 1u,
                                                &n_tiles) == 0 && n_tiles == 1u,
          "PCM -> Zephyr tile (%zu)", n_tiles);

    if (tile && n_tiles == 1u) {
        uint32_t ttok[4096];
        uint8_t *stream = (uint8_t *)calloc(65536u, 1u);
        WuBuOmniBridgeReport trep;
        size_t sbytes = 0u;
        int en = wubu_omni_tile_hpq_encode(&cfg, tile, zc.res, zc.res,
                                           WUBU_OMNI_VOCAB_SIZE, ttok, 4096u,
                                           stream, 65536u, &sbytes, &trep);
        CHECK(en > 0, "audio tile HPQ encode (%d vectors)", en);
        uint8_t *dec = (uint8_t *)calloc(tile_bytes, 1u);
        int dn = wubu_omni_tile_hpq_decode(stream, sbytes, zc.res, zc.res,
                                           trep.patch_size, trep.patch_size, dec);
        CHECK(dn == en, "audio tile HPQ decode (%d)", dn);
        double psnr = tile_psnr(tile, dec, tile_bytes);
        printf("[metric] omni_audio hpq_psnr_db=%.3f zephyr_snr_db=%.2f "
               "bits_per_vector=%.2f vectors=%d\n",
               psnr, rep.zephyr_snr_db, trep.hpq_bits_per_vector, en);
        CHECK(psnr > 15.0, "audio tile HPQ round-trip PSNR sane (%.2f dB)", psnr);
        free(dec);
        free(stream);
    }
    free(tile);
    free(pcm);
    free(wav);
}

/* Corpus-level codec: one codebook shared across held-out frames, compared
 * with the fp32 latent control and mean-RGB quant_levels control. */
static void test_corpus_codec(void)
{
    enum { NFRAMES = 32, W = 64, H = 64 };
    enum { NPATCH = 4 * 4 };
    float *lat = (float *)calloc((size_t)NFRAMES * NPATCH * 3u, sizeof(float));
    uint8_t frame[W * H * 3];
    for (int f = 0; f < NFRAMES; f++) {
        int cat = f % 5;
        gen_frame_latents_rgb(frame, W, H, f, NFRAMES, cat, f % 3);
        for (int py = 0; py < 4; py++) {
            for (int px = 0; px < 4; px++) {
                double s[3] = { 0, 0, 0 };
                for (int dy = 0; dy < 16; dy++)
                    for (int dx = 0; dx < 16; dx++) {
                        size_t o = (((size_t)(py * 16 + dy)) * W + (px * 16 + dx)) * 3u;
                        s[0] += frame[o + 0u];
                        s[1] += frame[o + 1u];
                        s[2] += frame[o + 2u];
                    }
                size_t idx = ((size_t)f * NPATCH + (size_t)(py * 4 + px)) * 3u;
                for (int c = 0; c < 3; c++)
                    lat[idx + (size_t)c] = (float)(s[c] / (256.0 * 255.0));
            }
        }
    }

    int n_train = NFRAMES / 2 * NPATCH;
    int n_test = NFRAMES / 2 * NPATCH;
    const float *train = lat;
    const float *test = lat + (size_t)n_train * 3u;

    WuBuHPQ q;
    CHECK(wubu_hpq_build(train, n_train, 3, 4, 16, 0.1f, 0.999f, 6, 7u, &q) == 0,
          "shared corpus codebook build");
    size_t bound = wubu_hpq_stream_bound(&q, n_test);
    uint8_t *stream = (uint8_t *)malloc(bound);
    size_t nbytes = 0u;
    CHECK(stream && wubu_hpq_stream_encode(&q, test, n_test, stream, bound,
                                           &nbytes) == 0,
          "held-out corpus stream encode");
    if (!stream) { wubu_hpq_free(&q); free(lat); return; }
    WuBuHPQ qd;
    float *rec = (float *)calloc((size_t)n_test * 3u, sizeof(float));
    int nout = 0;
    CHECK(wubu_hpq_stream_decode(stream, nbytes, &qd, rec, (size_t)n_test,
                                 &nout) == 0 && nout == n_test,
          "held-out corpus stream decode");

    double mse = 0.0;
    for (int i = 0; i < n_test * 3; i++) {
        double df = (double)test[i] - (double)rec[i];
        mse += df * df;
    }
    mse /= (double)(n_test * 3);

    /* legacy quant_levels control (6 levels per channel) distortion */
    double lmse = 0.0;
    for (int i = 0; i < n_test * 3; i++) {
        double v = (double)test[i];
        double qv = floor(v * 5.0 + 0.5) / 5.0;
        double df = v - qv;
        lmse += df * df;
    }
    lmse /= (double)(n_test * 3);

    /* G6 recognition: 5-way nearest-centroid classifier over the procedural
     * motion categories. Centroids are fitted on the fp32 training split;
     * both the fp32 latent control and the HPQ reconstruction are scored on
     * the held-out split (chance = 0.2). */
    double cent[5][3];
    double cent_n[5] = { 0.0, 0.0, 0.0, 0.0, 0.0 };
    memset(cent, 0, sizeof(cent));
    for (int f = 0; f < NFRAMES / 2; f++) {
        int cat = f % 5;
        for (int p = 0; p < NPATCH; p++) {
            size_t base = ((size_t)f * NPATCH + (size_t)p) * 3u;
            for (int d = 0; d < 3; d++)
                cent[cat][d] += (double)train[base + (size_t)d];
            cent_n[cat] += 1.0;
        }
    }
    for (int c = 0; c < 5; c++)
        for (int d = 0; d < 3; d++) cent[c][d] /= cent_n[c];

    int fp_hit = 0, hpq_hit = 0;
    for (int i = 0; i < n_test; i++) {
        int frame = NFRAMES / 2 + i / NPATCH;
        int cat = frame % 5;
        int bf = 0, bh = 0;
        double df = 1e300, dh = 1e300;
        for (int c = 0; c < 5; c++) {
            double sf = 0.0, sh = 0.0;
            for (int d = 0; d < 3; d++) {
                double af = (double)test[(size_t)i * 3u + (size_t)d] - cent[c][d];
                double ah = (double)rec[(size_t)i * 3u + (size_t)d] - cent[c][d];
                sf += af * af;
                sh += ah * ah;
            }
            if (sf < df) { df = sf; bf = c; }
            if (sh < dh) { dh = sh; bh = c; }
        }
        if (bf == cat) fp_hit++;
        if (bh == cat) hpq_hit++;
    }
    double fp_acc = (double)fp_hit / (double)n_test;
    double hpq_acc = (double)hpq_hit / (double)n_test;

    double bits = 8.0 * (double)nbytes / (double)n_test;
    printf("[metric] corpus_codec bits_per_vector=%.3f fp32_bits=96.0 "
           "quant_levels6_bits=%.2f mse=%.6f legacy_mse=%.6f "
           "fp32_recognition_acc=%.4f hpq_recognition_acc=%.4f (chance=0.20) "
           "n_test=%d\n",
           bits, 3.0 * log2(6.0), mse, lmse, fp_acc, hpq_acc, n_test);

    CHECK(bits * 2.0 <= 96.0,
          "corpus HPQ >=2x lower latent bytes than fp32 (%.2f bits)", bits);
    CHECK(mse <= lmse,
          "corpus HPQ distortion no worse than quant_levels control (%.6f <= %.6f)",
          mse, lmse);
    CHECK(fp_acc >= 0.6,
          "fp32 latent control recognizes categories above chance (%.4f)",
          fp_acc);
    CHECK(hpq_acc >= fp_acc - 0.05,
          "HPQ recognition within 5 pp of the fp32 control (%.4f vs %.4f)",
          hpq_acc, fp_acc);

    wubu_hpq_free(&q);
    wubu_hpq_free(&qd);
    free(rec);
    free(stream);
    free(lat);
}

int main(void)
{
    printf("=== WuBu HPQ (hyperbolic residual VQ + CABAC) Gate ===\n");
    test_hpq_core();
    test_hpq_stream_bounds();
    test_omni_tile_roundtrip();
    test_omni_audio_roundtrip();
    test_corpus_codec();
    printf("HPQ GATE: %s (pass=%d fail=%d)\n",
           g_fail == 0 ? "PASS" : "FAIL", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
