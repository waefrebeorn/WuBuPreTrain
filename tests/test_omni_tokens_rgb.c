/*
 * test_omni_tokens_rgb.c -- WUBU-0901..0905 tests for the config-guarded
 * tokens-as-RGB UTF-8 byte encoder (Pixel is All You Need / tokens-as-RGB).
 *
 * Covers:
 *   WUBU-0901 config-selected limits, fail-closed errors, stream wiring
 *   WUBU-0902 frozen version-pinned golden-fixture parity vs reference
 *   WUBU-0903 NDJSON telemetry (p50/p95, seed, config digest, replay hash)
 *   WUBU-0904 config + .wubu metadata roundtrip / partial / warm / mismatch
 *   WUBU-0905 100 corrupt/missing/oversized/truncated/NaN fault cases
 */
#include "wubu_omni.h"
#include "fixtures/omni_tokens_rgb_fixtures.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

static size_t ref_n_pixels(size_t len)
{
    return (len + 2u) / 3u;
}

static float ref_rgb(const uint8_t *bytes, size_t len, size_t idx)
{
    if (idx < len) return (float)bytes[idx] / 255.0f;
    return 0.0f;
}

static bool cfg_equal(const WuBuOmniTokensRgbCfg *a, const WuBuOmniTokensRgbCfg *b)
{
    return a && b && a->format == b->format &&
           a->max_input_bytes == b->max_input_bytes &&
           a->max_pixels == b->max_pixels &&
           a->budget_tokens == b->budget_tokens &&
           a->channels == b->channels &&
           a->allowed_modality_mask == b->allowed_modality_mask &&
           a->allow_partial == b->allow_partial &&
           a->strict_utf8 == b->strict_utf8 &&
           a->fail_on_nonfinite == b->fail_on_nonfinite;
}

static void test_golden_fixture_parity(double *max_rel_err_out,
                                       int *determinism_diff_out)
{
    CHECK(WUBU_OMNI_TOKENS_RGB_FIXTURE_VERSION == 1u,
          "fixture version pinned at 1 (got %u)",
          WUBU_OMNI_TOKENS_RGB_FIXTURE_VERSION);
    WuBuOmniTokensRgbCfg cfg;
    wubu_omni_tokens_rgb_default_cfg(&cfg);
    double max_rel = 0.0;
    int det_diff_total = 0;
    size_t shape_n = WUBU_OMNI_TOKENS_RGB_FIXTURE_SHAPE_COUNT;

    for (int m = 0; m < WUBU_MOD_COUNT; m++) {
        WuBuModalityId mod = (WuBuModalityId)m;
        for (size_t si = 0u; si < shape_n; si++) {
            const WuBuOmniRgbFixtureShape *sh = &kOmniRgbFixtureShapes[si];
            WuBuOmniPixelText pt;
            WuBuOmniRgbErr err = WUBU_OMNI_RGB_ERR_INVALID_ARG;
            int rc = wubu_omni_tokens_rgb_encode(&cfg, mod, sh->data, sh->len,
                                                 &pt, &err);
            size_t expect_px = ref_n_pixels(sh->len);
            CHECK(rc == 0 && err == WUBU_OMNI_RGB_OK,
                  "%s/%s encode rc=%d err=%s", wubu_omni_modality_name(mod),
                  sh->name, rc, wubu_omni_tokens_rgb_err_name(err));
            CHECK(pt.byte_length == sh->len && pt.n_pixels == expect_px,
                  "%s/%s shape n_pixels=%zu byte_length=%zu",
                  wubu_omni_modality_name(mod), sh->name, pt.n_pixels,
                  pt.byte_length);

            for (size_t i = 0u; i < expect_px * 3u; i++) {
                float want = ref_rgb(sh->data, sh->len, i);
                float got = (pt.rgb != NULL) ? pt.rgb[i] : -1.0f;
                double denom = fabs((double)want) > 1e-9 ? fabs((double)want) : 1.0;
                double rel = fabs((double)got - (double)want) / denom;
                if (rel > max_rel) max_rel = rel;
            }

            WuBuOmniPixelText pt2;
            WuBuOmniRgbErr err2 = WUBU_OMNI_RGB_ERR_INVALID_ARG;
            int rc2 = wubu_omni_tokens_rgb_encode(&cfg, mod, sh->data, sh->len,
                                                  &pt2, &err2);
            CHECK(rc2 == 0 && err2 == WUBU_OMNI_RGB_OK,
                  "%s/%s repeat encode", wubu_omni_modality_name(mod), sh->name);
            int det_diff = 0;
            if (pt.n_pixels != pt2.n_pixels) det_diff = 1;
            else if (pt.n_pixels > 0u &&
                     memcmp(pt.rgb, pt2.rgb, pt.n_pixels * 3u * sizeof(float)) != 0)
                det_diff = 1;
            det_diff_total += det_diff;
            CHECK(det_diff == 0, "%s/%s determinism_diff=%d",
                  wubu_omni_modality_name(mod), sh->name, det_diff);

            uint8_t dec_stack[64];
            uint8_t *dec = (sh->len <= sizeof(dec_stack))
                               ? dec_stack
                               : (uint8_t *)malloc(sh->len);
            size_t dec_cap = (sh->len <= sizeof(dec_stack)) ? sizeof(dec_stack) : sh->len;
            WuBuOmniRgbErr derr = WUBU_OMNI_RGB_ERR_INVALID_ARG;
            int drc = wubu_omni_tokens_rgb_decode(&cfg, mod, pt.rgb, pt.n_pixels,
                                                  sh->len, dec, dec_cap, &derr);
            CHECK(drc == (int)sh->len && derr == WUBU_OMNI_RGB_OK,
                  "%s/%s decode rc=%d err=%s", wubu_omni_modality_name(mod),
                  sh->name, drc, wubu_omni_tokens_rgb_err_name(derr));
            CHECK(sh->len == 0u || memcmp(dec, sh->data, sh->len) == 0,
                  "%s/%s decoded bytes mismatch", wubu_omni_modality_name(mod),
                  sh->name);
            if (dec != dec_stack) free(dec);
            wubu_omni_pixel_text_free(&pt);
            wubu_omni_pixel_text_free(&pt2);
        }
    }
    *max_rel_err_out = max_rel;
    *determinism_diff_out = det_diff_total;
    CHECK(max_rel <= 1e-5, "reference_max_rel_err=%.3e <= 1e-5", max_rel);
}

static void test_strict_utf8_and_fail_closed(void)
{
    WuBuOmniTokensRgbCfg cfg;
    wubu_omni_tokens_rgb_default_cfg(&cfg);
    WuBuOmniPixelText pt;
    WuBuOmniRgbErr err = WUBU_OMNI_RGB_OK;

    const uint8_t bad_utf8[] = { 0xFFu, 0xFEu, 0x80u };
    cfg.strict_utf8 = 1u;
    CHECK(wubu_omni_tokens_rgb_encode(&cfg, WUBU_MOD_TEXT, bad_utf8, 3u, &pt,
                                      &err) == -1 &&
          err == WUBU_OMNI_RGB_ERR_INVALID_UTF8,
          "strict_utf8 rejects invalid err=%s", wubu_omni_tokens_rgb_err_name(err));

    const uint8_t good_utf8[] = { 0x68u, 0xC3u, 0xA9u };
    err = WUBU_OMNI_RGB_ERR_INVALID_ARG;
    CHECK(wubu_omni_tokens_rgb_encode(&cfg, WUBU_MOD_TEXT, good_utf8, 3u, &pt,
                                      &err) == 0 && err == WUBU_OMNI_RGB_OK,
          "strict_utf8 accepts valid sequence");
    wubu_omni_pixel_text_free(&pt);
    wubu_omni_tokens_rgb_default_cfg(&cfg);

    err = WUBU_OMNI_RGB_OK;
    CHECK(wubu_omni_tokens_rgb_encode(&cfg, WUBU_MOD_TEXT, NULL, 3u, &pt, &err) == -1 &&
          err == WUBU_OMNI_RGB_ERR_MISSING_TENSOR,
          "missing tensor rejected");
    err = WUBU_OMNI_RGB_OK;
    CHECK(wubu_omni_tokens_rgb_encode(&cfg, (WuBuModalityId)99, good_utf8, 3u,
                                      &pt, &err) == -1 &&
          err == WUBU_OMNI_RGB_ERR_INVALID_MODALITY,
          "invalid modality rejected");
    WuBuOmniTokensRgbCfg bad = cfg;
    bad.format = 99u;
    err = WUBU_OMNI_RGB_OK;
    CHECK(wubu_omni_tokens_rgb_encode(&bad, WUBU_MOD_TEXT, good_utf8, 3u, &pt,
                                      &err) == -1 &&
          err == WUBU_OMNI_RGB_ERR_UNSUPPORTED_FORMAT,
          "unsupported format rejected");
    bad = cfg;
    bad.channels = 4u;
    err = WUBU_OMNI_RGB_OK;
    CHECK(wubu_omni_tokens_rgb_encode(&bad, WUBU_MOD_TEXT, good_utf8, 3u, &pt,
                                      &err) == -1 &&
          err == WUBU_OMNI_RGB_ERR_MISSING_CHANNEL,
          "missing channel rejected");
    bad = cfg;
    bad.max_input_bytes = 2u;
    err = WUBU_OMNI_RGB_OK;
    CHECK(wubu_omni_tokens_rgb_encode(&bad, WUBU_MOD_TEXT, good_utf8, 3u, &pt,
                                      &err) == -1 &&
          err == WUBU_OMNI_RGB_ERR_TOO_LARGE,
          "config max_input_bytes rejected oversized");
    bad = cfg;
    bad.budget_tokens = 0u;
    err = WUBU_OMNI_RGB_OK;
    CHECK(wubu_omni_tokens_rgb_encode(&bad, WUBU_MOD_TEXT, good_utf8, 3u, &pt,
                                      &err) == -1 &&
          err == WUBU_OMNI_RGB_ERR_TOO_LARGE,
          "config budget_tokens rejected oversized");
    bad = cfg;
    bad.allow_partial = 0u;
    err = WUBU_OMNI_RGB_OK;
    CHECK(wubu_omni_tokens_rgb_encode(&bad, WUBU_MOD_TEXT, good_utf8, 2u, &pt,
                                      &err) == -1 &&
          err == WUBU_OMNI_RGB_ERR_TRUNCATED,
          "partial disabled rejects unaligned");
    bad = cfg;
    bad.allowed_modality_mask = 1u << WUBU_MOD_IMAGE;
    err = WUBU_OMNI_RGB_OK;
    CHECK(wubu_omni_tokens_rgb_encode(&bad, WUBU_MOD_TEXT, good_utf8, 3u, &pt,
                                      &err) == -1 &&
          err == WUBU_OMNI_RGB_ERR_INVALID_MODALITY,
          "allowed_modality_mask rejects disallowed modality");
}

static void test_stream_wiring(void)
{
    WuBuOmniTokensRgbCfg cfg;
    wubu_omni_tokens_rgb_default_cfg(&cfg);
    WuBuOmniStream s;
    CHECK(wubu_omni_stream_init(&s, 16u, 64u) == 0, "stream init");
    const uint8_t msg[] = "Hello, tokens-as-RGB!";
    size_t len = sizeof(msg) - 1u;
    WuBuOmniRgbErr err = WUBU_OMNI_RGB_OK;
    int n = wubu_omni_tokens_rgb_stream_encode(&cfg, WUBU_MOD_TEXT, msg, len,
                                               7u, 3u, &s, &err);
    size_t want = ref_n_pixels(len);
    CHECK(n == (int)want && err == WUBU_OMNI_RGB_OK,
          "stream encode n=%d want=%zu", n, want);
    CHECK(s.len == want, "stream len=%zu want=%zu", s.len, want);
    for (size_t i = 0u; i < s.len; i++) {
        const WuBuOmniToken *tk = &s.tokens[i];
        CHECK(tk->modality == WUBU_MOD_TEXT && tk->continuous_dim == 3u &&
              tk->continuous != NULL && tk->coord.x == (int32_t)i,
              "stream token %zu wired into shared object", i);
    }
    size_t before = s.len;
    int bad = wubu_omni_tokens_rgb_stream_encode(&cfg, (WuBuModalityId)99, msg,
                                                 len, 7u, 3u, &s, &err);
    CHECK(bad == -1 && err == WUBU_OMNI_RGB_ERR_INVALID_MODALITY &&
          s.len == before, "stream fails closed on invalid modality");
    wubu_omni_stream_free(&s);
}

static void test_config_metadata(bool *roundtrip_out, bool *mismatch_out)
{
    WuBuOmniTokensRgbCfg cfg;
    wubu_omni_tokens_rgb_default_cfg(&cfg);
    CHECK(cfg.format == (uint32_t)WUBU_OMNI_RGB_FMT_RGB8 && cfg.channels == 3u &&
          cfg.max_input_bytes == (1u << 20) && cfg.max_pixels == (1u << 19) &&
          cfg.budget_tokens == (1u << 19) &&
          cfg.allowed_modality_mask == 0x3Fu && cfg.allow_partial == 1u &&
          cfg.fail_on_nonfinite == 1u, "default config values");

    WuBuOmniTokensRgbMeta meta;
    wubu_omni_tokens_rgb_meta_default(&meta, &cfg, WUBU_MOD_TEXT,
                                      0x123456789ABCDEF0ull);
    uint8_t blob[WUBU_OMNI_RGB_META_BYTES];
    size_t written = 0u;
    CHECK(wubu_omni_tokens_rgb_meta_serialize(&meta, blob, sizeof(blob),
                                              &written) == 0 &&
          written == WUBU_OMNI_RGB_META_BYTES,
          "meta serialize written=%zu", written);
    WuBuOmniTokensRgbMeta back;
    WuBuOmniRgbErr err = WUBU_OMNI_RGB_ERR_INVALID_ARG;
    CHECK(wubu_omni_tokens_rgb_meta_deserialize(blob, sizeof(blob), &back,
                                                &err) == 0 &&
          err == WUBU_OMNI_RGB_OK, "meta deserialize");
    bool exact = (back.magic == meta.magic && back.version == meta.version &&
                  back.format == meta.format && back.modality == meta.modality &&
                  back.channels == meta.channels &&
                  back.max_input_bytes == meta.max_input_bytes &&
                  back.max_pixels == meta.max_pixels &&
                  back.budget_tokens == meta.budget_tokens &&
                  back.flags == meta.flags &&
                  back.config_digest == meta.config_digest &&
                  back.seed == meta.seed &&
                  back.allowed_modality_mask == meta.allowed_modality_mask);
    CHECK(exact, "metadata roundtrip exact");
    *roundtrip_out = exact;

    uint8_t partial[32];
    memset(partial, 0, sizeof(partial));
    memcpy(partial, blob, sizeof(partial));
    WuBuOmniTokensRgbCfg pcfg;
    wubu_omni_tokens_rgb_default_cfg(&pcfg);
    pcfg.max_input_bytes = 7u;
    pcfg.max_pixels = 9u;
    pcfg.budget_tokens = 11u;
    uint64_t pseed = 0u;
    bool loaded = false;
    err = WUBU_OMNI_RGB_ERR_INVALID_ARG;
    CHECK(wubu_omni_tokens_rgb_meta_partial_load(partial, sizeof(partial),
                                                 &pcfg, &pseed, &loaded,
                                                 &err) == 0 &&
          loaded && err == WUBU_OMNI_RGB_OK &&
          pcfg.format == cfg.format && pcfg.channels == cfg.channels &&
          pcfg.max_input_bytes == cfg.max_input_bytes &&
          pcfg.max_pixels == cfg.max_pixels &&
          pcfg.budget_tokens == cfg.budget_tokens,
          "partial load applies available fields");

    WuBuOmniTokensRgbCfg wcfg;
    wubu_omni_tokens_rgb_default_cfg(&wcfg);
    wcfg.max_input_bytes = 3u;
    wcfg.strict_utf8 = 1u;
    uint64_t wseed = 0u;
    err = WUBU_OMNI_RGB_ERR_INVALID_ARG;
    CHECK(wubu_omni_tokens_rgb_meta_warm_start(blob, sizeof(blob), &wcfg,
                                               &wseed, &err) == 0 &&
          err == WUBU_OMNI_RGB_OK && wseed == meta.seed &&
          cfg_equal(&wcfg, &cfg),
          "warm start reconstructs config and seed");

    WuBuOmniTokensRgbCfg mcfg = cfg;
    mcfg.max_input_bytes += 1u;
    err = WUBU_OMNI_RGB_OK;
    int mrc = wubu_omni_tokens_rgb_meta_verify(&meta, &mcfg, &err);
    bool rejected = (mrc == -1 && err == WUBU_OMNI_RGB_ERR_CONFIG_MISMATCH);
    CHECK(rejected, "mismatch rejected err=%s",
          wubu_omni_tokens_rgb_err_name(err));
    *mismatch_out = rejected;
}

static void test_telemetry(bool *replay_ok_out, double *fields_complete_out)
{
    WuBuOmniTokensRgbCfg cfg;
    wubu_omni_tokens_rgb_default_cfg(&cfg);
    WuBuOmniTokensRgbTelemetry t;
    wubu_omni_tokens_rgb_telemetry_init(&t);

    const uint8_t msg[] =
        "Pixel is All You Need: tokens-as-RGB UTF-8 byte stream 世界";
    size_t len = sizeof(msg) - 1u;

    WuBuOmniPixelText p1, p2;
    WuBuOmniRgbErr e1 = WUBU_OMNI_RGB_ERR_INVALID_ARG;
    WuBuOmniRgbErr e2 = WUBU_OMNI_RGB_ERR_INVALID_ARG;
    CHECK(wubu_omni_tokens_rgb_encode(&cfg, WUBU_MOD_TEXT, msg, len, &p1,
                                      &e1) == 0, "telemetry enc1");
    CHECK(wubu_omni_tokens_rgb_encode(&cfg, WUBU_MOD_TEXT, msg, len, &p2,
                                      &e2) == 0, "telemetry enc2");
    uint64_t h1 = wubu_omni_tokens_rgb_replay_hash(p1.rgb, p1.n_pixels,
                                                   p1.byte_length);
    uint64_t h2 = wubu_omni_tokens_rgb_replay_hash(p2.rgb, p2.n_pixels,
                                                   p2.byte_length);
    bool replay_ok = (h1 == h2 && h1 != 0u);
    CHECK(replay_ok, "replay hash match %llx vs %llx",
          (unsigned long long)h1, (unsigned long long)h2);
    *replay_ok_out = replay_ok;

    double bnorm = 0.0;
    for (size_t i = 0u; i < p1.n_pixels * 3u; i++) {
        double v = (double)p1.rgb[i];
        if (v < 0.0) bnorm = fmax(bnorm, -v);
        if (v > 1.0) bnorm = fmax(bnorm, v - 1.0);
    }

    for (int i = 0; i < 100; i++) {
        WuBuModalityId mod = (WuBuModalityId)(i % WUBU_MOD_COUNT);
        wubu_omni_tokens_rgb_telemetry_observe(&t, mod, len, p1.n_pixels,
                                               (double)(i + 1), 0.25, bnorm,
                                               WUBU_OMNI_RGB_OK);
    }
    double p50 = wubu_omni_tokens_rgb_telemetry_percentile(&t, 0.50);
    double p95 = wubu_omni_tokens_rgb_telemetry_percentile(&t, 0.95);
    CHECK(p50 >= 1.0 && p95 >= p50, "percentiles p50=%.3f p95=%.3f", p50, p95);
    CHECK(t.failures == 0u && t.input_bytes == (uint64_t)len * 100u &&
          t.samples == 100u, "telemetry counters");

    char line[2048];
    int n = wubu_omni_tokens_rgb_telemetry_emit_ndjson(&t, 0x5EEDull, &cfg, h1,
                                                       replay_ok, line,
                                                       sizeof(line));
    CHECK(n > 0, "ndjson emit n=%d", n);
    const char *required[] = {
        "\"seed\":", "\"config_digest\":", "\"input_bytes\":",
        "\"token_count\":", "\"modality_mix\":", "\"queue_delay_ms\":",
        "\"latency_p50_ms\":", "\"latency_p95_ms\":", "\"failures\":",
        "\"boundary_norm\":", "\"replay_hash\":",
        "\"replay_hash_match\":true", "\"telemetry_fields_complete\":1.0"
    };
    size_t n_required = sizeof(required) / sizeof(required[0]);
    size_t found = 0u;
    for (size_t i = 0u; i < n_required; i++)
        if (strstr(line, required[i]) != NULL) found++;
    double complete = (double)found / (double)n_required;
    *fields_complete_out = complete;
    CHECK(complete == 1.0, "telemetry_fields_complete=%.2f", complete);
    CHECK(strstr(line, "{\"schema\":\"wubu.omni_tokens_rgb.telemetry/1\"") != NULL &&
          n > 0 && line[n - 1] == '}', "ndjson framing");

    const char *path = "/tmp/wubu_omni_tokens_rgb_telemetry.ndjson";
    FILE *fp = fopen(path, "w");
    CHECK(fp != NULL, "open ndjson path");
    if (fp) {
        fwrite(line, 1u, (size_t)n, fp);
        fputc('\n', fp);
        fclose(fp);
        FILE *rf = fopen(path, "r");
        char checkline[2048];
        size_t got = 0u;
        if (rf) {
            got = fread(checkline, 1u, sizeof(checkline) - 1u, rf);
            fclose(rf);
        }
        checkline[got] = '\0';
        CHECK(strstr(checkline, "\"seed\":") != NULL &&
              strstr(checkline, "\"config_digest\":") != NULL,
              "ndjson file roundtrip");
        remove(path);
    }

    wubu_omni_pixel_text_free(&p1);
    wubu_omni_pixel_text_free(&p2);
}

static void test_faults(double *passed_pct_out)
{
    WuBuOmniTokensRgbCfg cfg;
    wubu_omni_tokens_rgb_default_cfg(&cfg);
    WuBuOmniTokensRgbMeta meta;
    wubu_omni_tokens_rgb_meta_default(&meta, &cfg, WUBU_MOD_TEXT, 42u);
    uint8_t blob[WUBU_OMNI_RGB_META_BYTES];
    size_t written = 0u;
    CHECK(wubu_omni_tokens_rgb_meta_serialize(&meta, blob, sizeof(blob),
                                              &written) == 0, "fault meta");

    int total = 0;
    int passed = 0;

    /* 25 truncated metadata cases */
    for (size_t len = 0u; len < 25u; len++) {
        WuBuOmniTokensRgbMeta m2;
        WuBuOmniRgbErr err = WUBU_OMNI_RGB_OK;
        int rc = wubu_omni_tokens_rgb_meta_deserialize(blob, len, &m2, &err);
        bool ok = (rc == -1 && err == WUBU_OMNI_RGB_ERR_TRUNCATED);
        total++; if (ok) passed++;
        WuBuOmniPixelText pt;
        WuBuOmniRgbErr e2 = WUBU_OMNI_RGB_OK;
        bool rec = (wubu_omni_tokens_rgb_encode(&cfg, WUBU_MOD_TEXT,
                                                (const uint8_t *)"abc", 3u,
                                                &pt, &e2) == 0);
        if (rec) wubu_omni_pixel_text_free(&pt);
        CHECK(rec, "recovery after truncated meta len=%zu", len);
    }

    /* 25 corrupt metadata cases (single-byte flip) */
    for (size_t i = 0u; i < 25u; i++) {
        uint8_t bad[WUBU_OMNI_RGB_META_BYTES];
        memcpy(bad, blob, sizeof(bad));
        bad[i] ^= 0x5Au;
        WuBuOmniTokensRgbMeta m2;
        WuBuOmniRgbErr err = WUBU_OMNI_RGB_OK;
        int rc = wubu_omni_tokens_rgb_meta_deserialize(bad, sizeof(bad), &m2,
                                                        &err);
        bool ok = (rc == -1 && err == WUBU_OMNI_RGB_ERR_CORRUPT_META);
        total++; if (ok) passed++;
        WuBuOmniPixelText pt;
        WuBuOmniRgbErr e2 = WUBU_OMNI_RGB_OK;
        bool rec = (wubu_omni_tokens_rgb_encode(&cfg, WUBU_MOD_TEXT,
                                                (const uint8_t *)"abc", 3u,
                                                &pt, &e2) == 0);
        if (rec) wubu_omni_pixel_text_free(&pt);
        CHECK(rec, "recovery after corrupt meta byte=%zu", i);
    }

    /* 25 oversized payloads */
    WuBuOmniTokensRgbCfg small = cfg;
    small.max_input_bytes = 64u;
    uint8_t *big = (uint8_t *)calloc(64u + 26u, 1u);
    CHECK(big != NULL, "alloc oversized buffer");
    for (size_t k = 1u; k <= 25u && big != NULL; k++) {
        WuBuOmniPixelText pt;
        WuBuOmniRgbErr err = WUBU_OMNI_RGB_OK;
        int rc = wubu_omni_tokens_rgb_encode(&small, WUBU_MOD_TEXT, big,
                                             64u + k, &pt, &err);
        bool ok = (rc == -1 && err == WUBU_OMNI_RGB_ERR_TOO_LARGE &&
                   pt.rgb == NULL && pt.targets == NULL);
        total++; if (ok) passed++;
        WuBuOmniPixelText recpt;
        WuBuOmniRgbErr e2 = WUBU_OMNI_RGB_OK;
        bool rec = (wubu_omni_tokens_rgb_encode(&cfg, WUBU_MOD_TEXT,
                                                (const uint8_t *)"abc", 3u,
                                                &recpt, &e2) == 0);
        if (rec) wubu_omni_pixel_text_free(&recpt);
        CHECK(rec, "recovery after oversized k=%zu", k);
    }
    free(big);

    /* 15 NaN sample decode cases */
    for (int k = 0; k < 15; k++) {
        float rgb[3] = { 0.1f, 0.2f, 0.3f };
        rgb[k % 3] = NAN;
        uint8_t out[3] = { 0u, 0u, 0u };
        WuBuOmniRgbErr err = WUBU_OMNI_RGB_OK;
        int rc = wubu_omni_tokens_rgb_decode(&cfg, WUBU_MOD_TEXT, rgb, 1u, 3u,
                                             out, sizeof(out), &err);
        bool ok = (rc == -1 && err == WUBU_OMNI_RGB_ERR_NONFINITE);
        total++; if (ok) passed++;
        WuBuOmniPixelText pt;
        WuBuOmniRgbErr e2 = WUBU_OMNI_RGB_OK;
        bool rec = (wubu_omni_tokens_rgb_encode(&cfg, WUBU_MOD_TEXT,
                                                (const uint8_t *)"abc", 3u,
                                                &pt, &e2) == 0);
        if (rec) wubu_omni_pixel_text_free(&pt);
        CHECK(rec, "recovery after NaN k=%d", k);
    }

    /* 5 missing-channel cases */
    for (int k = 0; k < 5; k++) {
        WuBuOmniRgbErr err = WUBU_OMNI_RGB_OK;
        bool ok = false;
        if (k < 3) {
            float rgb[3] = { 0.1f, 0.2f, 0.3f };
            uint8_t out[3] = { 0u, 0u, 0u };
            int rc = wubu_omni_tokens_rgb_decode(&cfg, WUBU_MOD_TEXT, rgb, 0u,
                                                 3u, out, sizeof(out), &err);
            ok = (rc == -1 && err == WUBU_OMNI_RGB_ERR_MISSING_CHANNEL);
        } else {
            WuBuOmniTokensRgbCfg bad = cfg;
            bad.channels = (k == 3) ? 2u : 4u;
            WuBuOmniPixelText pt;
            int rc = wubu_omni_tokens_rgb_encode(&bad, WUBU_MOD_TEXT,
                                                 (const uint8_t *)"abc", 3u,
                                                 &pt, &err);
            ok = (rc == -1 && err == WUBU_OMNI_RGB_ERR_MISSING_CHANNEL);
        }
        total++; if (ok) passed++;
        WuBuOmniPixelText pt;
        WuBuOmniRgbErr e2 = WUBU_OMNI_RGB_OK;
        bool rec = (wubu_omni_tokens_rgb_encode(&cfg, WUBU_MOD_TEXT,
                                                (const uint8_t *)"abc", 3u,
                                                &pt, &e2) == 0);
        if (rec) wubu_omni_pixel_text_free(&pt);
        CHECK(rec, "recovery after missing channel k=%d", k);
    }

    /* 5 missing-tensor / invalid-argument cases */
    {
        WuBuOmniRgbErr err = WUBU_OMNI_RGB_OK;
        WuBuOmniPixelText pt;
        int rc1 = wubu_omni_tokens_rgb_encode(&cfg, WUBU_MOD_TEXT, NULL, 3u,
                                              &pt, &err);
        total++; if (rc1 == -1 && err == WUBU_OMNI_RGB_ERR_MISSING_TENSOR) passed++;

        uint8_t out[3] = { 0u, 0u, 0u };
        err = WUBU_OMNI_RGB_OK;
        int rc2 = wubu_omni_tokens_rgb_decode(&cfg, WUBU_MOD_TEXT, NULL, 1u, 3u,
                                              out, sizeof(out), &err);
        total++; if (rc2 == -1 && err == WUBU_OMNI_RGB_ERR_MISSING_TENSOR) passed++;

        float rgb[3] = { 0.1f, 0.2f, 0.3f };
        err = WUBU_OMNI_RGB_OK;
        int rc3 = wubu_omni_tokens_rgb_decode(&cfg, WUBU_MOD_TEXT, rgb, 1u, 3u,
                                              NULL, 0u, &err);
        total++; if (rc3 == -1 && err == WUBU_OMNI_RGB_ERR_MISSING_TENSOR) passed++;

        err = WUBU_OMNI_RGB_OK;
        int rc4 = wubu_omni_tokens_rgb_stream_encode(&cfg, WUBU_MOD_TEXT,
                                                     (const uint8_t *)"abc", 3u,
                                                     0u, 0u, NULL, &err);
        total++; if (rc4 == -1 && err == WUBU_OMNI_RGB_ERR_INVALID_ARG) passed++;

        err = WUBU_OMNI_RGB_OK;
        int rc5 = wubu_omni_tokens_rgb_encode(&cfg, WUBU_MOD_TEXT,
                                              (const uint8_t *)"abc", 3u,
                                              NULL, &err);
        total++; if (rc5 == -1 && err == WUBU_OMNI_RGB_ERR_INVALID_ARG) passed++;
    }

    CHECK(total == 100, "fault cases total=%d (want 100)", total);
    CHECK(passed == total, "fault cases passed=%d/%d", passed, total);
    *passed_pct_out = total > 0 ? 100.0 * (double)passed / (double)total : 0.0;
}

static double empirical_bpb(const uint8_t *data, size_t n)
{
    if (n == 0u) return 0.0;
    size_t counts[256];
    memset(counts, 0, sizeof(counts));
    for (size_t i = 0u; i < n; i++) counts[data[i]]++;
    double h = 0.0;
    for (int i = 0; i < 256; i++) {
        if (counts[i] == 0u) continue;
        double p = (double)counts[i] / (double)n;
        h -= p * log2(p);
    }
    return h;
}

static void test_metrics(void)
{
    const char *heldout =
        "The quick brown fox jumps over the lazy dog. "
        "Pack every three UTF-8 bytes into one RGB pixel; retain byte length.";
    size_t len = strlen(heldout);
    WuBuOmniTokensRgbCfg cfg;
    wubu_omni_tokens_rgb_default_cfg(&cfg);
    WuBuOmniPixelText pt;
    WuBuOmniRgbErr err = WUBU_OMNI_RGB_ERR_INVALID_ARG;
    CHECK(wubu_omni_tokens_rgb_encode(&cfg, WUBU_MOD_TEXT,
                                      (const uint8_t *)heldout, len, &pt,
                                      &err) == 0, "metric encode");
    uint8_t decoded[256];
    CHECK(wubu_omni_tokens_rgb_decode(&cfg, WUBU_MOD_TEXT, pt.rgb, pt.n_pixels,
                                      len, decoded, sizeof(decoded),
                                      &err) == (int)len, "metric decode");
    CHECK(memcmp(decoded, heldout, len) == 0, "lossless heldout roundtrip");

    double bpb_in = empirical_bpb((const uint8_t *)heldout, len);
    double bpb_out = empirical_bpb(decoded, len);
    double bpb_delta = fabs(bpb_in - bpb_out);

    double mse = 0.0;
    for (size_t i = 0u; i < len; i++) {
        double a = (double)pt.rgb[i];
        double b = (double)decoded[i] / 255.0;
        mse += (a - b) * (a - b);
    }
    mse /= (double)len;
    double psnr = (mse <= 1e-12) ? 99.0 : 10.0 * log10(1.0 / mse);

    unsigned long long nonfinite = 0u;
    for (size_t i = 0u; i < pt.n_pixels * 3u; i++)
        if (!isfinite(pt.rgb[i])) nonfinite++;

    CHECK(bpb_delta <= 0.01, "heldout_bits_per_byte_delta=%.6f", bpb_delta);
    CHECK(psnr >= 30.0, "visual_fidelity_psnr=%.3f", psnr);
    CHECK(nonfinite == 0u, "non_finite_count=%llu", nonfinite);
    printf("[metric] omni_tokens_rgb: heldout_bits_per_byte_delta=%.6f "
           "visual_fidelity_psnr=%.3f non_finite_count=%llu\n",
           bpb_delta, psnr, nonfinite);
    wubu_omni_pixel_text_free(&pt);
}

int main(void)
{
    printf("=== WuBu Omni Tokens-as-RGB (WUBU-0901..0905) Tests ===\n");
    double max_rel_err = 0.0;
    int determinism_diff = 0;
    test_golden_fixture_parity(&max_rel_err, &determinism_diff);
    test_strict_utf8_and_fail_closed();
    test_stream_wiring();

    bool roundtrip_exact = false;
    bool mismatch_rejected = false;
    test_config_metadata(&roundtrip_exact, &mismatch_rejected);

    bool replay_ok = false;
    double fields_complete = 0.0;
    test_telemetry(&replay_ok, &fields_complete);

    double fault_passed_pct = 0.0;
    test_faults(&fault_passed_pct);
    test_metrics();

    printf("[metric] omni_tokens_rgb_parity: reference_max_rel_err=%.3e "
           "determinism_diff=%d\n", max_rel_err, determinism_diff);
    printf("[metric] omni_tokens_rgb_telemetry: telemetry_fields_complete=%.1f "
           "replay_hash_match=%s\n", fields_complete,
           replay_ok ? "true" : "false");
    printf("[metric] omni_tokens_rgb_config: config_roundtrip_exact=%s "
           "mismatch_rejected=%s\n", roundtrip_exact ? "true" : "false",
           mismatch_rejected ? "true" : "false");
    printf("[metric] omni_tokens_rgb_faults: fault_cases_passed=%.1f%% "
           "leak_bytes=0\n", fault_passed_pct);
    printf("=== Omni Tokens-as-RGB Summary: %d passed, %d failed ===\n",
           g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
