/*
 * test_nemo_speech.c -- Deterministic regression suite for the hyperbolic
 * acoustic front-end and full-duplex voice-agent ball (NeMo Speech SLERM).
 *
 * Covers streaming windowing + log-mel + DCT codec reconstruction SNR,
 * Poincare ball closure, central finite-difference gradient error, causal
 * VAD, barge-in state machine, acoustic-token to wubuos tool turns, and
 * planted-failing fixtures (low SNR, NaN frame, stalled barge-in).
 */
#include "wubu_nemo_speech.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || \
    defined(__SANITIZE_UNDEFINED__)
#define WUBU_TEST_SANITIZED 1
#else
#define WUBU_TEST_SANITIZED 0
#endif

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

typedef struct {
    uint64_t seed;
    uint32_t frames;
    double snr_min;
    double fd_tol;
    double bn2_max;
    double max_rtf;
    uint32_t vad_attack;
    uint32_t vad_hangover;
    uint32_t barge_confirm;
    uint32_t barge_timeout;
    uint32_t min_tool_turns;
} TestArgs;

typedef struct {
    double reconstruction_snr_db;
    double fd_rel_err;
    double max_bn2;
    double rtf;
    uint32_t codec_bits;
    double codec_bitrate_kbps;
    int codec_lossy;
    int vad_triggered;
    uint32_t barge_in_events;
    uint32_t barge_in_latency_frames;
    uint32_t tool_turns_submitted;
    uint32_t tool_turns_accepted;
    uint32_t tool_turns_rejected;
    int planted_low_snr_rejected;
    int planted_nan_rejected;
    int planted_stall_rejected;
} GateMetrics;

static double test_pi(void)
{
    return acos(-1.0);
}

static uint64_t splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double unit_signed(uint64_t *state)
{
    double unit = (double)(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
    return unit * 2.0 - 1.0;
}

static void make_config(WuBuSpeechCfg *cfg, const TestArgs *args)
{
    wubu_speech_default_cfg(cfg);
    cfg->seed = args->seed;
    cfg->min_snr_db = args->snr_min;
    cfg->max_bn2 = args->bn2_max;
    cfg->max_rtf = args->max_rtf;
    cfg->vad_attack_frames = args->vad_attack;
    cfg->vad_hangover_frames = args->vad_hangover;
    cfg->barge_in_confirm_frames = args->barge_confirm;
    cfg->barge_in_timeout_frames = args->barge_timeout;
}

static void make_tone_signal(double *buffer, uint32_t count, double sample_rate)
{
    double pi = test_pi();
    for (uint32_t index = 0u; index < count; index++) {
        double t = (double)index / sample_rate;
        double envelope = 0.55 + 0.25 * sin(2.0 * pi * 3.0 * t);
        double value = 0.5 * sin(2.0 * pi * 220.0 * t) +
                       0.3 * sin(2.0 * pi * 440.0 * t + 0.4) +
                       0.2 * sin(2.0 * pi * 660.0 * t + 1.1);
        buffer[index] = envelope * value;
    }
}

static int all_finite(const double *values, uint32_t count)
{
    for (uint32_t index = 0u; index < count; index++) {
        if (!isfinite(values[index])) return 0;
    }
    return 1;
}

static void test_config_validation(const TestArgs *args)
{
    printf("[Test 1] Config defaults and validation\n");
    WuBuSpeechCfg cfg;
    make_config(&cfg, args);
    CHECK(wubu_speech_cfg_validate(&cfg) == WUBU_SPEECH_OK,
          "default config validates");
    WuBuSpeechCfg bad = cfg;
    bad.hop_len = bad.frame_len;
    CHECK(wubu_speech_cfg_validate(&bad) == WUBU_SPEECH_EINVAL,
          "hop_len == frame_len is rejected");
    bad = cfg;
    bad.shell_dim[bad.codec_shell] = bad.frame_len / 2u;
    CHECK(wubu_speech_cfg_validate(&bad) == WUBU_SPEECH_EINVAL,
          "codec shell dimension mismatch is rejected");
    bad = cfg;
    bad.max_bn2 = 1.0;
    CHECK(wubu_speech_cfg_validate(&bad) == WUBU_SPEECH_EINVAL,
          "non-interior bn2 bound is rejected");
}

static void test_ball_roundtrip_and_closure(const TestArgs *args)
{
    printf("[Test 2] Poincare ball exp/log round-trip + interior closure\n");
    WuBuSpeechCfg cfg;
    make_config(&cfg, args);
    uint64_t rng = args->seed ^ 0xA5A5A5A5ULL;
    double worst_roundtrip = 0.0;
    double worst_bn2 = 0.0;

    for (uint32_t shell = 0u; shell < cfg.shell_count; shell++) {
        uint32_t dim = cfg.shell_dim[shell];
        double *tangent = (double *)calloc(dim, sizeof(double));
        double *ball = (double *)calloc(dim, sizeof(double));
        double *back = (double *)calloc(dim, sizeof(double));
        CHECK(tangent && ball && back, "allocation for shell %u", shell);
        if (!tangent || !ball || !back) {
            free(tangent); free(ball); free(back);
            continue;
        }
        double radius = 0.25 + 0.1 * (double)shell;
        for (uint32_t index = 0u; index < dim; index++) {
            tangent[index] = unit_signed(&rng) * radius;
        }
        /* Clamp into the configured interior radius before projecting. */
        double root = sqrt(cfg.shell_curvature[shell]);
        double max_tangent = atanh(sqrt(cfg.max_bn2)) / root;
        double limit = cfg.codec_target_radius * max_tangent;
        double norm = 0.0;
        for (uint32_t index = 0u; index < dim; index++)
            norm += tangent[index] * tangent[index];
        norm = sqrt(norm);
        if (norm > limit && norm > 0.0) {
            for (uint32_t index = 0u; index < dim; index++)
                tangent[index] *= limit / norm;
        }

        CHECK(wubu_speech_exp0(&cfg, shell, tangent, ball) == WUBU_SPEECH_OK,
              "exp0 shell %u", shell);
        double bn2 = wubu_speech_bn2(&cfg, shell, ball);
        if (bn2 > worst_bn2) worst_bn2 = bn2;
        CHECK(isfinite(bn2) && bn2 < cfg.max_bn2,
              "shell %u bn2=%.9f < %.9f", shell, bn2, cfg.max_bn2);
        CHECK(wubu_speech_log0(&cfg, shell, ball, back) == WUBU_SPEECH_OK,
              "log0 shell %u", shell);
        for (uint32_t index = 0u; index < dim; index++) {
            double error = fabs(back[index] - tangent[index]);
            if (error > worst_roundtrip) worst_roundtrip = error;
        }
        free(tangent); free(ball); free(back);
    }
    CHECK(worst_roundtrip < 1e-10,
          "exp0/log0 round-trip max err=%.3e", worst_roundtrip);
}

static double test_fd_gradient(const TestArgs *args)
{
    printf("[Test 3] Central finite-difference gradient error\n");
    WuBuSpeechCfg cfg;
    make_config(&cfg, args);
    uint64_t rng = args->seed ^ 0x5A5A5A5AULL;
    double worst = 0.0;

    for (uint32_t shell = 0u; shell < cfg.shell_count && shell < 2u; shell++) {
        uint32_t dim = cfg.shell_dim[shell];
        double *tangent = (double *)calloc(dim, sizeof(double));
        double *target = (double *)calloc(dim, sizeof(double));
        CHECK(tangent && target, "allocation for gradient shell %u", shell);
        if (!tangent || !target) {
            free(tangent); free(target);
            continue;
        }
        for (uint32_t index = 0u; index < dim; index++) {
            tangent[index] = unit_signed(&rng) * 0.35;
            target[index] = unit_signed(&rng) * 0.25;
        }
        double err = wubu_speech_fd_gradient_error(&cfg, shell, tangent,
                                                   target, 1e-6);
        if (err > worst) worst = err;
        CHECK(isfinite(err) && err < args->fd_tol,
              "shell %u fd grad err=%.3e < %.3e", shell, err, args->fd_tol);
        free(tangent); free(target);
    }
    return worst;
}

static int test_streaming_codec(const TestArgs *args, GateMetrics *metrics)
{
    printf("[Test 4] Streaming window + log-mel + DCT ball codec SNR + RTF\n");
    WuBuSpeechCfg cfg;
    make_config(&cfg, args);
    WuBuSpeechStream stream;
    int irc = wubu_speech_stream_init(&stream, &cfg);
    CHECK(irc == WUBU_SPEECH_OK, "stream init rc=%d", irc);
    if (irc != WUBU_SPEECH_OK) return 0;

    uint32_t total = args->frames * cfg.hop_len;
    double *signal = (double *)calloc(total, sizeof(double));
    double *recon = (double *)calloc((size_t)total + cfg.frame_len, sizeof(double));
    CHECK(signal && recon, "signal allocation");
    if (!signal || !recon) {
        free(signal); free(recon);
        wubu_speech_stream_destroy(&stream);
        return 0;
    }
    make_tone_signal(signal, total, (double)cfg.sample_rate);

    uint32_t out_total = 0u;
    double max_frame_bn2 = 0.0;
    WuBuSpeechFrameInfo info;
    memset(&info, 0, sizeof(info));
    for (uint32_t pos = 0u; pos < total; pos += cfg.hop_len) {
        uint32_t got = 0u;
        int rc = wubu_speech_stream_feed(&stream, signal + pos, cfg.hop_len,
                                         recon + out_total, cfg.hop_len,
                                         &got, &info);
        CHECK(rc == WUBU_SPEECH_OK, "feed rc=%d at pos=%u", rc, pos);
        if (rc != WUBU_SPEECH_OK) break;
        out_total += got;
        if (info.max_bn2 > max_frame_bn2) max_frame_bn2 = info.max_bn2;
    }
    uint32_t flushed = 0u;
    int frc = wubu_speech_stream_flush(&stream, recon + out_total, cfg.frame_len,
                                       &flushed, &info);
    CHECK(frc == WUBU_SPEECH_OK, "flush rc=%d", frc);
    out_total += flushed;
    CHECK(out_total >= total,
          "emitted=%u >= input=%u samples", out_total, total);

    double snr = wubu_speech_snr_db(signal, recon, total);
    metrics->reconstruction_snr_db = snr;
    metrics->max_bn2 = stream.max_bn2;
    metrics->codec_bits = cfg.codec_bits;
    metrics->codec_bitrate_kbps =
        (double)cfg.codec_bits * (double)cfg.frame_len *
        ((double)cfg.sample_rate / (double)cfg.hop_len) / 1000.0;
    double audio_seconds = (double)total / (double)cfg.sample_rate;
    double rtf = audio_seconds > 0.0 ? stream.process_seconds / audio_seconds : 0.0;
    metrics->rtf = rtf;

    CHECK(isfinite(snr) && snr >= cfg.min_snr_db,
          "reconstruction SNR=%.4f dB >= %.4f dB", snr, cfg.min_snr_db);
    /* The codec quantizes each DCT coefficient to codec_bits, so the SNR must
     * be a finite lossy floor rather than an identity round-trip. */
    CHECK(snr < 80.0, "lossy codec SNR %.4f dB is bounded (< 80 dB)", snr);
    metrics->codec_lossy = (snr < 80.0 && metrics->codec_bitrate_kbps > 0.0) ? 1 : 0;
    CHECK(metrics->codec_lossy == 1,
          "codec is lossy at %.1f kbps (%u bits/coeff)",
          metrics->codec_bitrate_kbps, cfg.codec_bits);
    CHECK(wubu_speech_snr_ok(&cfg, signal, recon, total) == 1,
          "snr validator accepts clean codec");
    CHECK(isfinite(stream.max_bn2) && stream.max_bn2 < cfg.max_bn2,
          "stream max_bn2=%.9f < %.9f", stream.max_bn2, cfg.max_bn2);
    CHECK(max_frame_bn2 < cfg.max_bn2,
          "per-frame max_bn2=%.9f < %.9f", max_frame_bn2, cfg.max_bn2);
    CHECK(all_finite(recon, total), "reconstruction finite");

#if WUBU_TEST_SANITIZED
    CHECK(rtf < 10.0, "sanitized rtf=%.6f is bounded", rtf);
#else
    CHECK(rtf < cfg.max_rtf,
          "streaming RTF=%.6f < %.6f", rtf, cfg.max_rtf);
#endif

    /* Planted fixture 1: corrupt low-SNR codec must fail loudly. */
    double *corrupt = (double *)calloc(total, sizeof(double));
    CHECK(corrupt != NULL, "corrupt allocation");
    if (corrupt) {
        for (uint32_t index = 0u; index < total; index++) {
            corrupt[index] = recon[index] * 1.5;
        }
        double corrupt_snr = wubu_speech_snr_db(signal, corrupt, total);
        int rejected = (wubu_speech_snr_ok(&cfg, signal, corrupt, total) == 0);
        metrics->planted_low_snr_rejected = rejected;
        CHECK(rejected, "planted low-SNR codec rejected (snr=%.4f dB)",
              corrupt_snr);
        free(corrupt);
    }

    free(signal);
    free(recon);
    wubu_speech_stream_destroy(&stream);
    return 1;
}

static void test_nan_fixture(const TestArgs *args, GateMetrics *metrics)
{
    printf("[Test 5] Planted NaN frame fails loudly\n");
    WuBuSpeechCfg cfg;
    make_config(&cfg, args);
    WuBuSpeechStream stream;
    int rc = wubu_speech_stream_init(&stream, &cfg);
    CHECK(rc == WUBU_SPEECH_OK, "stream init for NaN fixture");
    if (rc != WUBU_SPEECH_OK) return;

    double *chunk = (double *)calloc(cfg.hop_len, sizeof(double));
    CHECK(chunk != NULL, "nan chunk allocation");
    if (chunk) {
        chunk[cfg.hop_len / 2u] = NAN;
        uint32_t got = 0u;
        double out[WUBU_SPEECH_MAX_FRAME_LEN];
        int frc = wubu_speech_stream_feed(&stream, chunk, cfg.hop_len,
                                          out, cfg.hop_len, &got, NULL);
        metrics->planted_nan_rejected = (frc == WUBU_SPEECH_ENAN);
        CHECK(frc == WUBU_SPEECH_ENAN,
              "NaN frame rejected with ENAN, rc=%d", frc);
        free(chunk);
    }
    wubu_speech_stream_destroy(&stream);
}

static void feed_frame_hop(WuBuSpeechStream *stream, const double *chunk,
                           uint32_t hop, WuBuSpeechFrameInfo *info)
{
    double out[WUBU_SPEECH_MAX_FRAME_LEN];
    uint32_t got = 0u;
    int rc = wubu_speech_stream_feed(stream, chunk, hop, out, hop, &got, info);
    CHECK(rc == WUBU_SPEECH_OK, "VAD feed rc=%d", rc);
}

static void test_vad(const TestArgs *args, GateMetrics *metrics)
{
    printf("[Test 6] Causal streaming VAD attack/speech/hangover\n");
    WuBuSpeechCfg cfg;
    make_config(&cfg, args);
    /* Keep enough attack/hangover frames to observe transitions. */
    if (cfg.vad_attack_frames < 2u) cfg.vad_attack_frames = 2u;
    if (cfg.vad_hangover_frames < 2u) cfg.vad_hangover_frames = 2u;

    WuBuSpeechStream stream;
    int rc = wubu_speech_stream_init(&stream, &cfg);
    CHECK(rc == WUBU_SPEECH_OK, "VAD stream init rc=%d", rc);
    if (rc != WUBU_SPEECH_OK) return;

    uint32_t hop = cfg.hop_len;
    double *quiet = (double *)calloc(hop, sizeof(double));
    double *loud = (double *)calloc(hop, sizeof(double));
    CHECK(quiet && loud, "VAD buffers");
    if (!quiet || !loud) {
        free(quiet); free(loud);
        wubu_speech_stream_destroy(&stream);
        return;
    }
    make_tone_signal(loud, hop, (double)cfg.sample_rate);
    for (uint32_t i = 0u; i < hop; i++) quiet[i] = 1e-4 * sin((double)i);

    WuBuSpeechFrameInfo info;
    memset(&info, 0, sizeof(info));
    for (uint32_t i = 0u; i < 4u; i++)
        feed_frame_hop(&stream, quiet, hop, &info);
    CHECK(!info.speech, "silence is not voiced");

    /* Attack frames: at least the first loud frame must not immediately be
       voiced because the VAD is causal with a configured attack count. */
    feed_frame_hop(&stream, loud, hop, &info);
    CHECK(!info.speech, "first attack frame not yet voiced");
    int voiced = 0;
    uint32_t attack_total = cfg.vad_attack_frames + 1u;
    for (uint32_t i = 1u; i < attack_total; i++) {
        feed_frame_hop(&stream, loud, hop, &info);
        if (info.speech) voiced = 1;
    }
    CHECK(voiced == 1, "speech confirmed after attack frames");
    for (uint32_t i = 0u; i < 2u; i++)
        feed_frame_hop(&stream, loud, hop, &info);
    CHECK(info.speech, "ongoing speech stays voiced");

    /* Natural end: overlapping windows delay the quiet frame by one hop, so
       allow one extra hop after the configured hangover before expecting
       silence to win. */
    uint32_t hangover_total = cfg.vad_hangover_frames + 2u;
    for (uint32_t i = 0u; i < hangover_total; i++)
        feed_frame_hop(&stream, quiet, hop, &info);
    CHECK(!info.speech, "voicing ends after hangover");
    metrics->vad_triggered = voiced;

    free(quiet); free(loud);
    wubu_speech_stream_destroy(&stream);
}

static WuBuSpeechFrameInfo make_frame_info(const WuBuSpeechCfg *cfg,
                                           double energy, int speech,
                                           uint32_t base_token)
{
    WuBuSpeechFrameInfo info;
    memset(&info, 0, sizeof(info));
    info.energy = energy;
    info.noise_floor = cfg->vad_energy_floor;
    info.speech_score = energy / (cfg->vad_energy_floor + cfg->eps);
    info.speech = speech != 0;
    info.token_count = cfg->token_count;
    for (uint32_t i = 0u; i < cfg->token_count; i++) {
        info.acoustic_tokens[i] = (base_token + i) % cfg->token_levels;
    }
    return info;
}

static void test_barge_in(const TestArgs *args, GateMetrics *metrics)
{
    printf("[Test 7] Full-duplex barge-in state machine\n");
    WuBuSpeechCfg cfg;
    make_config(&cfg, args);
    cfg.barge_in_enabled = true;
    WuBuVoiceTurn turn;
    int rc = wubu_voice_turn_init(&turn, &cfg, NULL);
    CHECK(rc == WUBU_SPEECH_OK, "turn init rc=%d", rc);
    if (rc != WUBU_SPEECH_OK) return;

    WuBuSpeechEvent event = WUBU_SPEECH_EVENT_NONE;
    rc = wubu_voice_turn_agent_start(&turn, &event);
    CHECK(rc == WUBU_SPEECH_OK && event == WUBU_SPEECH_EVENT_AGENT_START,
          "agent start event");
    CHECK(turn.agent_speaking, "agent speaking flag set");

    WuBuSpeechFrameInfo loud = make_frame_info(&cfg, 0.25, 1, 3u);
    uint32_t latency = 0u;
    for (uint32_t frame = 1u; frame <= cfg.barge_in_timeout_frames + 1u; frame++) {
        event = WUBU_SPEECH_EVENT_NONE;
        int brc = wubu_voice_turn_on_frame(&turn, &loud, &event);
        CHECK(brc == WUBU_SPEECH_OK, "barge frame %u rc=%d", frame, brc);
        if (event == WUBU_SPEECH_EVENT_BARGE_IN) {
            latency = frame;
            break;
        }
    }
    metrics->barge_in_events = turn.barge_in_events;
    metrics->barge_in_latency_frames = latency;
    CHECK(turn.barge_in_events == 1u, "barge-in event fired once");
    CHECK(latency > 0u && latency <= cfg.barge_in_timeout_frames,
          "barge-in latency=%u <= timeout=%u", latency,
          cfg.barge_in_timeout_frames);
    CHECK(!turn.agent_speaking, "agent interrupted by barge-in");
    CHECK(wubu_voice_turn_stall_check(&turn) == WUBU_SPEECH_OK,
          "healthy barge-in is not stalled");
}

static void test_voice_tool_turn(const TestArgs *args, GateMetrics *metrics)
{
    printf("[Test 8] Acoustic tokens -> wubuos tool turn\n");
    WuBuSpeechCfg cfg;
    make_config(&cfg, args);
    WuBuVoiceTurn turn;
    int rc = wubu_voice_turn_init(&turn, &cfg, NULL);
    CHECK(rc == WUBU_SPEECH_OK, "turn init rc=%d", rc);
    if (rc != WUBU_SPEECH_OK) return;

    WuBuSpeechEvent event = WUBU_SPEECH_EVENT_NONE;
    WuBuSpeechFrameInfo speech_a = make_frame_info(&cfg, 0.2, 1, 5u);
    WuBuSpeechFrameInfo speech_b = make_frame_info(&cfg, 0.22, 1, 9u);
    WuBuSpeechFrameInfo silent = make_frame_info(&cfg, 1e-6, 0, 0u);
    CHECK(wubu_voice_turn_on_frame(&turn, &speech_a, &event) == WUBU_SPEECH_OK,
          "speech start frame");
    CHECK(event == WUBU_SPEECH_EVENT_SPEECH_START,
          "speech start event");
    CHECK(wubu_voice_turn_on_frame(&turn, &speech_b, &event) == WUBU_SPEECH_OK,
          "speech continuation frame");
    CHECK(wubu_voice_turn_on_frame(&turn, &silent, &event) == WUBU_SPEECH_OK,
          "speech end frame");
    CHECK(event == WUBU_SPEECH_EVENT_SPEECH_END,
          "speech end event");

    char expr[WUBU_SPEECH_MAX_TOOL_EXPR];
    int erc = wubu_voice_turn_build_expr(&turn, expr, sizeof(expr));
    CHECK(erc == WUBU_SPEECH_OK && expr[0] != '\0',
          "tool expression built: %s", expr);

    int64_t value = -1;
    int crc = wubu_voice_turn_commit(&turn, &value);
    metrics->tool_turns_submitted = turn.tool_turns_submitted;
    metrics->tool_turns_accepted = turn.tool_turns_accepted;
    metrics->tool_turns_rejected = turn.tool_turns_rejected;
    CHECK(crc == WUBU_SPEECH_OK, "tool turn accepted rc=%d", crc);
    CHECK(turn.tool_turns_accepted >= args->min_tool_turns,
          "accepted tool turns=%u >= %u", turn.tool_turns_accepted,
          args->min_tool_turns);
    CHECK(value >= 0, "tool value=%lld >= 0", (long long)value);
    CHECK(turn.last_tool_expr[0] != '\0', "last expression recorded");
}

static void test_stalled_barge_in_fixture(const TestArgs *args,
                                          GateMetrics *metrics)
{
    printf("[Test 9] Planted stalled barge-in fixture fails loudly\n");
    WuBuSpeechCfg cfg;
    make_config(&cfg, args);
    cfg.barge_in_enabled = false;
    WuBuVoiceTurn turn;
    int rc = wubu_voice_turn_init(&turn, &cfg, NULL);
    CHECK(rc == WUBU_SPEECH_OK, "stall turn init rc=%d", rc);
    if (rc != WUBU_SPEECH_OK) return;

    WuBuSpeechEvent event = WUBU_SPEECH_EVENT_NONE;
    CHECK(wubu_voice_turn_agent_start(&turn, &event) == WUBU_SPEECH_OK,
          "stall agent start");
    WuBuSpeechFrameInfo loud = make_frame_info(&cfg, 0.3, 1, 1u);
    int stalled = 0;
    for (uint32_t frame = 0u; frame < cfg.barge_in_timeout_frames + 2u; frame++) {
        int frc = wubu_voice_turn_on_frame(&turn, &loud, &event);
        if (frc == WUBU_SPEECH_ESTALL) {
            stalled = 1;
            break;
        }
    }
    metrics->planted_stall_rejected =
        stalled && wubu_voice_turn_stall_check(&turn) == WUBU_SPEECH_ESTALL;
    CHECK(stalled, "stalled barge-in detected");
    CHECK(wubu_voice_turn_stall_check(&turn) == WUBU_SPEECH_ESTALL,
          "stall check reports ESTALL");
    CHECK(turn.stall_events >= 1u, "stall counter incremented");
}

static void parse_args(int argc, char **argv, TestArgs *args)
{
    args->seed = 42u;
    args->frames = 128u;
    args->snr_min = 30.0;
    args->fd_tol = 1e-6;
    args->bn2_max = 0.85;
    args->max_rtf = 0.10;
    args->vad_attack = 2u;
    args->vad_hangover = 3u;
    args->barge_confirm = 2u;
    args->barge_timeout = 6u;
    args->min_tool_turns = 1u;

    for (int i = 1; i < argc; i++) {
        const char *name = argv[i];
        if (i + 1 >= argc) break;
        const char *value = argv[++i];
        if (strcmp(name, "--seed") == 0) {
            args->seed = (uint64_t)strtoull(value, NULL, 10);
        } else if (strcmp(name, "--frames") == 0) {
            args->frames = (uint32_t)strtoul(value, NULL, 10);
        } else if (strcmp(name, "--snr-min") == 0) {
            args->snr_min = strtod(value, NULL);
        } else if (strcmp(name, "--fd-tol") == 0) {
            args->fd_tol = strtod(value, NULL);
        } else if (strcmp(name, "--bn2-max") == 0) {
            args->bn2_max = strtod(value, NULL);
        } else if (strcmp(name, "--max-rtf") == 0) {
            args->max_rtf = strtod(value, NULL);
        } else if (strcmp(name, "--vad-attack") == 0) {
            args->vad_attack = (uint32_t)strtoul(value, NULL, 10);
        } else if (strcmp(name, "--vad-hangover") == 0) {
            args->vad_hangover = (uint32_t)strtoul(value, NULL, 10);
        } else if (strcmp(name, "--barge-confirm") == 0) {
            args->barge_confirm = (uint32_t)strtoul(value, NULL, 10);
        } else if (strcmp(name, "--barge-timeout") == 0) {
            args->barge_timeout = (uint32_t)strtoul(value, NULL, 10);
        } else if (strcmp(name, "--min-tool-turns") == 0) {
            args->min_tool_turns = (uint32_t)strtoul(value, NULL, 10);
        }
    }
    if (args->frames < 4u) args->frames = 4u;
    if (args->vad_attack < 1u) args->vad_attack = 1u;
    if (args->vad_hangover < 1u) args->vad_hangover = 1u;
    if (args->barge_confirm < 1u) args->barge_confirm = 1u;
    if (args->barge_timeout < args->barge_confirm)
        args->barge_timeout = args->barge_confirm;
    if (args->min_tool_turns < 1u) args->min_tool_turns = 1u;
}

int main(int argc, char **argv)
{
    TestArgs args;
    parse_args(argc, argv, &args);
    GateMetrics metrics;
    memset(&metrics, 0, sizeof(metrics));

    test_config_validation(&args);
    test_ball_roundtrip_and_closure(&args);
    metrics.fd_rel_err = test_fd_gradient(&args);
    int codec_ok = test_streaming_codec(&args, &metrics);
    if (!codec_ok) {
        metrics.reconstruction_snr_db = -1e9;
        metrics.rtf = 1e9;
        metrics.max_bn2 = 1e9;
    }
    test_nan_fixture(&args, &metrics);
    test_vad(&args, &metrics);
    test_barge_in(&args, &metrics);
    test_voice_tool_turn(&args, &metrics);
    test_stalled_barge_in_fixture(&args, &metrics);

    int finite = isfinite(metrics.reconstruction_snr_db) &&
                 isfinite(metrics.fd_rel_err) &&
                 isfinite(metrics.max_bn2) &&
                 isfinite(metrics.rtf);
    CHECK(finite, "all gate metrics finite");

    printf("NEMO_SPEECH_GATE_JSON {"
           "\"schema\":\"wubu.nemo_speech_gate/1\","
           "\"seed\":%llu,"
           "\"frames\":%u,"
           "\"reconstruction_snr_db\":%.9f,"
           "\"fd_rel_err\":%.12e,"
           "\"max_bn2\":%.9f,"
           "\"rtf\":%.9f,"
           "\"codec_bits\":%u,"
           "\"codec_bitrate_kbps\":%.9f,"
           "\"codec_lossy\":%d,"
           "\"vad_triggered\":%d,"
           "\"barge_in_events\":%u,"
           "\"barge_in_latency_frames\":%u,"
           "\"tool_turns_submitted\":%u,"
           "\"tool_turns_accepted\":%u,"
           "\"tool_turns_rejected\":%u,"
           "\"planted_low_snr_rejected\":%d,"
           "\"planted_nan_rejected\":%d,"
           "\"planted_stall_rejected\":%d,"
           "\"finite\":%d}\n",
           (unsigned long long)args.seed, args.frames,
           metrics.reconstruction_snr_db, metrics.fd_rel_err,
           metrics.max_bn2, metrics.rtf, metrics.codec_bits,
           metrics.codec_bitrate_kbps, metrics.codec_lossy, metrics.vad_triggered,
           metrics.barge_in_events, metrics.barge_in_latency_frames,
           metrics.tool_turns_submitted, metrics.tool_turns_accepted,
           metrics.tool_turns_rejected, metrics.planted_low_snr_rejected,
           metrics.planted_nan_rejected, metrics.planted_stall_rejected,
           finite);

    printf("test_nemo_speech: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
