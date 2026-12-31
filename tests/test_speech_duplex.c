/*
 * test_speech_duplex.c -- Deterministic regression suite for the speech
 * duplex timeline, streaming feature accumulator, learned emotion/prosody
 * directions in the shared Poincare ball, and the end-to-end session.
 *
 * When WUBU_RAVDESS_DIR (or /tmp/ravdess) has the public RAVDESS speech WAVs,
 * an actor-disjoint train/test pass measures real-data emotion accuracy,
 * macro-F1 and UAR. It is skipped (not failed) when the archive is absent.
 */
#include "wubu_speech_duplex.h"

#include <dirent.h>
#include <math.h>
#include <stdint.h>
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

static double pi_value(void)
{
    return acos(-1.0);
}

static void fill_tone(double *buffer, uint32_t count, double amplitude,
                      double frequency)
{
    double pi = pi_value();
    for (uint32_t index = 0u; index < count; index++) {
        double t = (double)index / 16000.0;
        buffer[index] = amplitude *
                        (sin(2.0 * pi * frequency * t) +
                         0.4 * sin(2.0 * pi * (frequency * 2.0) * t));
    }
}

static void make_entries(WuBuSpeechDuplexCfg *cfg)
{
    wubu_speech_duplex_default_cfg(cfg);
}

static void test_config(void)
{
    printf("[Test 1] Config defaults and validation\n");
    WuBuSpeechDuplexCfg cfg;
    make_entries(&cfg);
    CHECK(wubu_speech_duplex_cfg_validate(&cfg) == WUBU_SPEECH_DUPLEX_OK,
          "default duplex config validates");
    WuBuSpeechDuplexCfg bad = cfg;
    bad.classes = 0u;
    CHECK(wubu_speech_duplex_cfg_validate(&bad) ==
          WUBU_SPEECH_DUPLEX_EINVAL, "zero classes rejected");
    bad = cfg;
    bad.feature_dim = bad.histogram_bins + 2u;
    CHECK(wubu_speech_duplex_cfg_validate(&bad) ==
          WUBU_SPEECH_DUPLEX_EINVAL, "feature_dim below summary rejected");
    bad = cfg;
    bad.hop_ms = 0.0;
    CHECK(wubu_speech_duplex_cfg_validate(&bad) ==
          WUBU_SPEECH_DUPLEX_EINVAL, "zero hop rejected");
    bad = cfg;
    bad.pause_ms = -1.0;
    CHECK(wubu_speech_duplex_cfg_validate(&bad) ==
          WUBU_SPEECH_DUPLEX_EINVAL, "negative pause rejected");
}

static void test_timeline(void)
{
    printf("[Test 2] Two-channel streaming timeline and barge-in\n");
    WuBuSpeechDuplexCfg cfg;
    make_entries(&cfg);
    cfg.capacity = 4u;
    WuBuSpeechTimeline timeline;
    CHECK(wubu_speech_timeline_init(&timeline, &cfg) ==
          WUBU_SPEECH_DUPLEX_OK, "timeline init");
    CHECK(wubu_speech_timeline_capacity(&timeline) == 4u,
          "timeline capacity");

    WuBuSpeechTimelineEntry entry;
    memset(&entry, 0, sizeof(entry));
    entry.timestamp_ms = 0.0;
    entry.duration_ms = 20.0;
    entry.channel = WUBU_SPEECH_CHANNEL_SPEAK;
    entry.speech = true;
    entry.energy = 0.5;
    entry.token_count = 4u;
    for (uint32_t t = 0u; t < 4u; t++) entry.tokens[t] = t;
    WuBuSpeechTimelineEntry stored;
    CHECK(wubu_speech_timeline_record(&timeline, &entry, &stored) ==
          WUBU_SPEECH_DUPLEX_OK, "speak record");
    CHECK(stored.seq == 0u, "seq starts at zero");

    entry.timestamp_ms = 10.0;
    entry.channel = WUBU_SPEECH_CHANNEL_LISTEN;
    entry.turn_class = WUBU_SPEECH_TURN_INTERRUPTION;
    CHECK(wubu_speech_timeline_record(&timeline, &entry, &stored) ==
          WUBU_SPEECH_DUPLEX_OK, "overlapping listen record");
    CHECK(stored.barge_in, "listen speech over speak marks barge-in");
    CHECK(stored.hop_index == 0u, "hop index is floor(ms/hop)");

    CHECK(wubu_speech_timeline_count(&timeline) == 2u, "count two");
    CHECK(wubu_speech_timeline_channel_count(
              &timeline, WUBU_SPEECH_CHANNEL_LISTEN) == 1u,
          "listen count");
    CHECK(wubu_speech_timeline_class_count(
              &timeline, WUBU_SPEECH_TURN_INTERRUPTION) == 1u,
          "interruption class count");
    CHECK(wubu_speech_timeline_overlap_ms(&timeline) > 9.0,
          "overlap duration tracked");
    CHECK(wubu_speech_timeline_overlap_events(&timeline) == 1u,
          "overlap event counted");
    CHECK(wubu_speech_timeline_barge_in_events(&timeline) == 1u,
          "barge-in event counted");

    entry.timestamp_ms = 30.0;
    CHECK(wubu_speech_timeline_record(&timeline, &entry, &stored) ==
          WUBU_SPEECH_DUPLEX_OK, "third record");
    entry.timestamp_ms = 50.0;
    CHECK(wubu_speech_timeline_record(&timeline, &entry, &stored) ==
          WUBU_SPEECH_DUPLEX_OK, "fourth record");
    entry.timestamp_ms = 70.0;
    CHECK(wubu_speech_timeline_record(&timeline, &entry, &stored) ==
          WUBU_SPEECH_DUPLEX_OK, "ring wrap record");
    CHECK(wubu_speech_timeline_count(&timeline) == 4u,
          "ring keeps capacity");
    CHECK(timeline.dropped_events == 1u, "ring tracks dropped entry");
    WuBuSpeechTimelineEntry oldest;
    CHECK(wubu_speech_timeline_get(&timeline, 0u, &oldest) ==
          WUBU_SPEECH_DUPLEX_OK, "ring get oldest");
    CHECK(oldest.timestamp_ms == 10.0, "oldest entry is the second record");

    entry.timestamp_ms = 20.0;
    CHECK(wubu_speech_timeline_record(&timeline, &entry, &stored) ==
          WUBU_SPEECH_DUPLEX_EORDER, "non-monotonic timestamp rejected");
    entry.timestamp_ms = 90.0;
    entry.token_count = WUBU_SPEECH_DUPLEX_MAX_TOKENS + 1u;
    CHECK(wubu_speech_timeline_record(&timeline, &entry, &stored) ==
          WUBU_SPEECH_DUPLEX_EINVAL, "oversized token count rejected");

    CHECK(wubu_speech_timeline_reset(&timeline) == WUBU_SPEECH_DUPLEX_OK,
          "timeline reset");
    CHECK(wubu_speech_timeline_count(&timeline) == 0u, "reset clears count");
    wubu_speech_timeline_destroy(&timeline);
}

static void test_feature_accumulator(void)
{
    printf("[Test 3] Streaming acoustic feature accumulator\n");
    WuBuSpeechDuplexCfg cfg;
    make_entries(&cfg);
    cfg.histogram_bins = 16u;
    cfg.feature_dim = 19u;
    WuBuSpeechFeatureAcc acc;
    CHECK(wubu_speech_feature_acc_init(&acc, &cfg) ==
          WUBU_SPEECH_DUPLEX_OK, "feature accumulator init");
    WuBuSpeechFrameInfo info;
    memset(&info, 0, sizeof(info));
    info.energy = 0.4;
    info.speech = true;
    info.token_count = 4u;
    info.acoustic_tokens[0] = 1u;
    info.acoustic_tokens[1] = 2u;
    info.acoustic_tokens[2] = 2u;
    info.acoustic_tokens[3] = 3u;
    double features[19];
    CHECK(wubu_speech_feature_acc_push(&acc, &info, features) ==
          WUBU_SPEECH_DUPLEX_OK, "feature push");
    double histogram[16];
    CHECK(wubu_speech_feature_acc_histogram(&acc, histogram, 16u) ==
          WUBU_SPEECH_DUPLEX_OK, "histogram export");
    double sum = 0.0;
    for (uint32_t i = 0u; i < 16u; i++) sum += histogram[i];
    CHECK(fabs(sum - 1.0) < 1e-12, "histogram is normalized");
    CHECK(fabs(features[16] - 0.4) < 1e-12, "energy summary copied");
    CHECK(features[17] == 1.0, "speech indicator copied");
    CHECK(fabs(features[18]) < 1e-12, "first delta is zero");

    info.energy = 0.9;
    CHECK(wubu_speech_feature_acc_push(&acc, &info, features) ==
          WUBU_SPEECH_DUPLEX_OK, "second feature push");
    CHECK(fabs(features[18] - 0.5) < 1e-12, "energy delta computed");
    CHECK(acc.frames == 2u && acc.speech_frames == 2u,
          "frame counters advance");

    WuBuSpeechFrameInfo bad = info;
    bad.energy = NAN;
    CHECK(wubu_speech_feature_acc_push(&acc, &bad, features) ==
          WUBU_SPEECH_DUPLEX_ENAN, "NaN energy rejected");
    wubu_speech_feature_acc_destroy(&acc);
}

static void test_emotion_directions(void)
{
    printf("[Test 4] Learned emotion/prosody directions\n");
    WuBuSpeechDuplexCfg cfg;
    make_entries(&cfg);
    cfg.classes = 4u;
    cfg.feature_dim = 16u;
    cfg.histogram_bins = 8u;
    cfg.epochs = 120u;
    cfg.learning_rate = 0.15;
    WuBuSpeechEmotionModel model;
    CHECK(wubu_speech_emotion_init(&model, &cfg) == WUBU_SPEECH_DUPLEX_OK,
          "emotion model init");

    enum { TRAIN_N = 80, TEST_N = 40 };
    double train_features[TRAIN_N * 16];
    uint32_t train_labels[TRAIN_N];
    double test_features[TEST_N * 16];
    uint32_t test_labels[TEST_N];
    uint64_t state = 12345u;
    for (uint32_t i = 0u; i < TRAIN_N; i++) {
        uint32_t label = i % 4u;
        for (uint32_t d = 0u; d < 16u; d++) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            double noise = ((double)((state >> 33) & 1023u) / 1023.0 - 0.5) * 0.2;
            double signal = (d / 4u == label) ? 1.0 : 0.0;
            train_features[i * 16u + d] = signal + noise;
        }
        train_labels[i] = label;
    }
    for (uint32_t i = 0u; i < TEST_N; i++) {
        uint32_t label = i % 4u;
        for (uint32_t d = 0u; d < 16u; d++) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            double noise = ((double)((state >> 33) & 1023u) / 1023.0 - 0.5) * 0.2;
            double signal = (d / 4u == label) ? 1.0 : 0.0;
            test_features[i * 16u + d] = signal + noise;
        }
        test_labels[i] = label;
    }
    CHECK(wubu_speech_emotion_train(&model, train_features, train_labels,
                                    TRAIN_N) == WUBU_SPEECH_DUPLEX_OK,
          "emotion train");
    WuBuSpeechEmotionMetrics metrics;
    CHECK(wubu_speech_emotion_evaluate(&model, test_features, test_labels,
                                       TEST_N, &metrics) ==
          WUBU_SPEECH_DUPLEX_OK, "emotion evaluate");
    printf("  planted 4-class: acc=%.3f macro_f1=%.3f uar=%.3f\n",
           metrics.accuracy, metrics.macro_f1, metrics.uar);
    CHECK(metrics.accuracy >= 0.95, "planted accuracy beats chance");
    CHECK(metrics.macro_f1 >= 0.90, "planted macro F1 high");

    double identity[16];
    for (uint32_t d = 0u; d < 16u; d++) identity[d] = d == 0u ? 1.0 : 0.0;
    CHECK(wubu_speech_emotion_orthonormalize(&model, identity) ==
          WUBU_SPEECH_DUPLEX_OK, "orthonormalize directions");
    double dots = 0.0;
    for (uint32_t a = 0u; a < 4u; a++) {
        const double *left = wubu_speech_emotion_direction(&model, a);
        CHECK(left != NULL, "direction exists");
        double norm = 0.0;
        for (uint32_t d = 0u; d < 16u; d++) norm += left[d] * left[d];
        CHECK(fabs(sqrt(norm) - 1.0) < 1e-9, "direction unit norm");
        double id_dot = 0.0;
        for (uint32_t d = 0u; d < 16u; d++) id_dot += left[d] * identity[d];
        CHECK(fabs(id_dot) < 1e-9, "direction orthogonal to identity");
        for (uint32_t b = a + 1u; b < 4u; b++) {
            const double *right = wubu_speech_emotion_direction(&model, b);
            double dot = 0.0;
            for (uint32_t d = 0u; d < 16u; d++) dot += left[d] * right[d];
            dots += fabs(dot);
        }
    }
    CHECK(dots < 1e-9, "directions pairwise orthogonal");

    WuBuSpeechCfg speech;
    wubu_speech_default_cfg(&speech);
    double ball[WUBU_SPEECH_MAX_FRAME_LEN];
    CHECK(wubu_speech_emotion_condition(&model, &speech, 1u, ball) ==
          WUBU_SPEECH_DUPLEX_OK, "emotion condition into codec ball");
    double bn2 = wubu_speech_bn2(&speech, speech.codec_shell, ball);
    CHECK(isfinite(bn2) && bn2 > 0.0 && bn2 < speech.max_bn2,
          "conditioned ball is interior");
    printf("  conditioned bn2=%.6f (limit %.2f)\n", bn2, speech.max_bn2);

    CHECK(wubu_speech_emotion_condition(&model, &speech, 99u, ball) ==
          WUBU_SPEECH_DUPLEX_EBOUND, "invalid class rejected");
    wubu_speech_emotion_destroy(&model);
}

static void test_session(void)
{
    printf("[Test 5] End-to-end duplex session timeline\n");
    WuBuSpeechCfg speech;
    wubu_speech_default_cfg(&speech);
    speech.vad_attack_frames = 2u;
    speech.vad_hangover_frames = 2u;
    WuBuSpeechDuplexCfg duplex;
    make_entries(&duplex);
    duplex.hop_ms = (double)speech.hop_len * 1000.0 /
                    (double)speech.sample_rate;
    WuBuSpeechDuplexSession session;
    CHECK(wubu_speech_duplex_session_init(&session, &duplex, &speech) ==
          WUBU_SPEECH_DUPLEX_OK, "session init");
    uint32_t hop = speech.hop_len;
    double listen[WUBU_SPEECH_MAX_FRAME_LEN];
    double speak[WUBU_SPEECH_MAX_FRAME_LEN];
    fill_tone(listen, hop, 0.6, 220.0);
    fill_tone(speak, hop, 0.5, 330.0);
    WuBuSpeechTimelineEntry listen_entry;
    WuBuSpeechTimelineEntry speak_entry;
    uint32_t barge_in_seen = 0u;
    for (uint32_t i = 0u; i < 12u; i++) {
        const double *speak_ptr = (i >= 4u && i < 8u) ? speak : NULL;
        int rc = wubu_speech_duplex_session_push_hop(
            &session, listen, speak_ptr, hop, WUBU_SPEECH_TURN_NONE,
            &listen_entry, &speak_entry);
        CHECK(rc == WUBU_SPEECH_DUPLEX_OK, "push hop %u", i);
        if (listen_entry.barge_in) barge_in_seen++;
    }
    uint32_t expected = 12u + 4u;
    CHECK(wubu_speech_timeline_count(&session.timeline) == expected,
          "every hop recorded both channels while speaking");
    CHECK(wubu_speech_timeline_barge_in_events(&session.timeline) > 0u,
          "session records barge-in");
    CHECK(barge_in_seen > 0u, "listen entries flag barge-in");
    CHECK(wubu_speech_timeline_overlap_ms(&session.timeline) > 0.0,
          "session overlap duration positive");
    CHECK(session.listen_frames == 12u && session.speak_frames == 4u,
          "session channel frame counters");
    CHECK(session.mel_frames == 12u, "session accumulates mel frames");

    WuBuSpeechTimelineEntry first_speak;
    CHECK(wubu_speech_timeline_get(&session.timeline, 4u, &first_speak) ==
          WUBU_SPEECH_DUPLEX_OK, "first speak timeline entry");
    CHECK(first_speak.channel == WUBU_SPEECH_CHANNEL_SPEAK,
          "speak entry is recorded for the speaking hop");
    uint32_t listeners = 0u;
    for (uint32_t i = 0u; i < wubu_speech_timeline_count(&session.timeline);
         i++) {
        WuBuSpeechTimelineEntry item;
        wubu_speech_timeline_get(&session.timeline, i, &item);
        if (item.channel == WUBU_SPEECH_CHANNEL_LISTEN) listeners++;
    }
    CHECK(listeners == 12u, "all listen hops present");

    /* Pause produces a hesitation label, and overlap produces interruption. */
    CHECK(wubu_speech_timeline_class_count(
              &session.timeline, WUBU_SPEECH_TURN_INTERRUPTION) > 0u,
          "overlap is classified as interruption");
    CHECK(wubu_speech_timeline_class_count(
              &session.timeline, WUBU_SPEECH_TURN_ADDED_INPUT) > 0u,
          "continued speech is classified as added input");

    if (session.listen_frames > 0u) {
        printf("  codec per-hop CPU=%.6f ms\n",
               session.stream_in.process_seconds * 1000.0 /
                   (double)session.listen_frames);
    }
    CHECK(wubu_speech_duplex_session_reset(&session) ==
          WUBU_SPEECH_DUPLEX_OK, "session reset");
    CHECK(wubu_speech_timeline_count(&session.timeline) == 0u,
          "reset clears timeline");
    wubu_speech_duplex_session_destroy(&session);
}

/* ------------------------------------------------------------------------- */
/* Optional public RAVDESS measurement                                       */
/* ------------------------------------------------------------------------- */

static int read_wav_pcm16(const char *path, double **samples_out,
                          uint32_t *count_out, uint32_t *rate_out)
{
    FILE *file = fopen(path, "rb");
    if (!file) return -1;
    unsigned char riff[12];
    if (fread(riff, 1u, 12u, file) != 12u ||
        memcmp(riff, "RIFF", 4u) != 0 ||
        memcmp(riff + 8u, "WAVE", 4u) != 0) {
        fclose(file);
        return -1;
    }
    uint16_t channels = 0u;
    uint32_t rate = 0u;
    uint16_t bits = 0u;
    int have_fmt = 0;
    int have_data = 0;
    double *samples = NULL;
    uint32_t frames_total = 0u;
    for (;;) {
        unsigned char chunk[8];
        if (fread(chunk, 1u, 8u, file) != 8u) break;
        uint32_t size = (uint32_t)chunk[4] |
                        ((uint32_t)chunk[5] << 8) |
                        ((uint32_t)chunk[6] << 16) |
                        ((uint32_t)chunk[7] << 24);
        if (memcmp(chunk, "fmt ", 4u) == 0 && size >= 16u) {
            unsigned char fmt[16];
            if (fread(fmt, 1u, 16u, file) != 16u) break;
            channels = (uint16_t)(fmt[2] | (fmt[3] << 8));
            rate = (uint32_t)fmt[4] | ((uint32_t)fmt[5] << 8) |
                   ((uint32_t)fmt[6] << 16) | ((uint32_t)fmt[7] << 24);
            bits = (uint16_t)(fmt[14] | (fmt[15] << 8));
            have_fmt = 1;
            if (size > 16u) fseek(file, (long)(size - 16u + (size & 1u)), SEEK_CUR);
        } else if (memcmp(chunk, "data", 4u) == 0) {
            if (!have_fmt || bits != 16u || channels == 0u || rate == 0u)
                break;
            frames_total = size / (2u * (uint32_t)channels);
            if (frames_total == 0u) break;
            samples = (double *)calloc(frames_total, sizeof(double));
            if (!samples) break;
            int16_t *frame =
                (int16_t *)calloc((size_t)channels, sizeof(int16_t));
            if (!frame) {
                free(samples);
                samples = NULL;
                break;
            }
            for (uint32_t index = 0u; index < frames_total; index++) {
                if (fread(frame, sizeof(int16_t), channels, file) != channels)
                    break;
                double sum = 0.0;
                for (uint16_t c = 0u; c < channels; c++) {
                    sum += (double)frame[c];
                }
                samples[index] = sum / (double)channels / 32768.0;
            }
            free(frame);
            have_data = 1;
            break;
        } else {
            fseek(file, (long)(size + (size & 1u)), SEEK_CUR);
        }
    }
    fclose(file);
    if (!have_data || !samples) {
        free(samples);
        return -1;
    }
    *samples_out = samples;
    *count_out = frames_total;
    *rate_out = rate;
    return 0;
}

static int extract_ravdess_feature(const char *path, double *feature,
                                   uint32_t feature_dim)
{
    double *samples = NULL;
    uint32_t count = 0u;
    uint32_t rate = 0u;
    if (read_wav_pcm16(path, &samples, &count, &rate) != 0) return -1;
    WuBuSpeechCfg speech;
    wubu_speech_default_cfg(&speech);
    speech.sample_rate = rate;
    speech.frame_len = 1024u;
    speech.hop_len = 512u;
    speech.mel_bins = feature_dim / 2u;
    speech.mel_fmax = (double)rate * 0.5 * 0.95;
    speech.shell_dim[0] = speech.frame_len;
    speech.shell_dim[1] = speech.frame_len / 2u;
    speech.shell_dim[2] = speech.frame_len / 4u;
    WuBuSpeechStream stream;
    if (wubu_speech_stream_init(&stream, &speech) != WUBU_SPEECH_OK) {
        free(samples);
        return -1;
    }
    uint32_t mel_bins = speech.mel_bins;
    double *sum = (double *)calloc(mel_bins, sizeof(double));
    double *sumsq = (double *)calloc(mel_bins, sizeof(double));
    if (!sum || !sumsq) {
        free(sum);
        free(sumsq);
        wubu_speech_stream_destroy(&stream);
        free(samples);
        return -1;
    }
    uint64_t frames = 0u;
    uint64_t speech_frames = 0u;
    for (uint32_t offset = 0u; offset + speech.hop_len <= count;
         offset += speech.hop_len) {
        WuBuSpeechFrameInfo info;
        if (wubu_speech_stream_feed(&stream, samples + offset,
                                    speech.hop_len, NULL, 0u, NULL,
                                    &info) != WUBU_SPEECH_OK) {
            continue;
        }
        if (!info.speech) continue;
        for (uint32_t bin = 0u; bin < mel_bins; bin++) {
            double value = stream.log_mel[bin];
            sum[bin] += value;
            sumsq[bin] += value * value;
        }
        frames++;
        speech_frames++;
    }
    if (frames == 0u) {
        /* Very quiet clip: fall back to all processed frames. */
        wubu_speech_stream_reset(&stream);
        for (uint32_t offset = 0u; offset + speech.hop_len <= count;
             offset += speech.hop_len) {
            WuBuSpeechFrameInfo info;
            if (wubu_speech_stream_feed(&stream, samples + offset,
                                        speech.hop_len, NULL, 0u, NULL,
                                        &info) != WUBU_SPEECH_OK) {
                continue;
            }
            for (uint32_t bin = 0u; bin < mel_bins; bin++) {
                double value = stream.log_mel[bin];
                sum[bin] += value;
                sumsq[bin] += value * value;
            }
            frames++;
        }
    }
    if (frames == 0u) {
        free(sum);
        free(sumsq);
        wubu_speech_stream_destroy(&stream);
        free(samples);
        return -1;
    }
    double inv = 1.0 / (double)frames;
    for (uint32_t bin = 0u; bin < mel_bins; bin++) {
        double mean = sum[bin] * inv;
        double variance = sumsq[bin] * inv - mean * mean;
        if (variance < 0.0) variance = 0.0;
        feature[bin] = mean * 0.1;
        feature[mel_bins + bin] = sqrt(variance) * 0.1;
    }
    (void)speech_frames;
    free(sum);
    free(sumsq);
    wubu_speech_stream_destroy(&stream);
    free(samples);
    return 0;
}

static void test_ravdess_optional(void)
{
    const char *dir = getenv("WUBU_RAVDESS_DIR");
    if (!dir) dir = "/tmp/ravdess";
    DIR *root = opendir(dir);
    if (!root) {
        printf("[Test 6] RAVDESS not present at %s; skipping real-data pass\n",
               dir);
        return;
    }
    printf("[Test 6] Public RAVDESS actor-disjoint emotion measurement\n");
    enum { MAX_SAMPLES = 4096, FEATURE_DIM = 80 };
    double *features = (double *)calloc(
        (size_t)MAX_SAMPLES * FEATURE_DIM, sizeof(double));
    uint32_t *labels = (uint32_t *)calloc(MAX_SAMPLES, sizeof(uint32_t));
    uint8_t *is_train = (uint8_t *)calloc(MAX_SAMPLES, sizeof(uint8_t));
    if (!features || !labels || !is_train) {
        free(features);
        free(labels);
        free(is_train);
        closedir(root);
        return;
    }
    uint32_t total = 0u;
    struct dirent *actor_ent;
    while ((actor_ent = readdir(root)) != NULL) {
        if (strncmp(actor_ent->d_name, "Actor_", 6) != 0) continue;
        char actor_path[512];
        snprintf(actor_path, sizeof(actor_path), "%s/%s", dir,
                 actor_ent->d_name);
        DIR *actor_dir = opendir(actor_path);
        if (!actor_dir) continue;
        struct dirent *wav_ent;
        while ((wav_ent = readdir(actor_dir)) != NULL && total < MAX_SAMPLES) {
            size_t len = strlen(wav_ent->d_name);
            if (len < 4u || strcmp(wav_ent->d_name + len - 4u, ".wav") != 0)
                continue;
            int emotion = 0;
            int actor = 0;
            if (sscanf(wav_ent->d_name, "03-%*d-%d-%*d-%*d-%*d-%d",
                       &emotion, &actor) != 2) continue;
            if (emotion < 1 || emotion > 8 || actor < 1 || actor > 24)
                continue;
            char path[1024];
            snprintf(path, sizeof(path), "%s/%s", actor_path,
                     wav_ent->d_name);
            if (extract_ravdess_feature(path,
                                        features + (size_t)total * FEATURE_DIM,
                                        FEATURE_DIM) != 0) continue;
            labels[total] = (uint32_t)(emotion - 1);
            is_train[total] = actor <= 4 ? 1u : 0u;
            total++;
        }
        closedir(actor_dir);
    }
    closedir(root);

    uint32_t train_count = 0u;
    uint32_t test_count = 0u;
    for (uint32_t i = 0u; i < total; i++) {
        if (is_train[i]) train_count++; else test_count++;
    }
    if (train_count < 8u || test_count < 8u) {
        printf("  insufficient RAVDESS files (%u train, %u test); skipping\n",
               train_count, test_count);
        free(features);
        free(labels);
        free(is_train);
        return;
    }
    double *train_x = (double *)calloc(
        (size_t)train_count * FEATURE_DIM, sizeof(double));
    uint32_t *train_y = (uint32_t *)calloc(train_count, sizeof(uint32_t));
    double *test_x = (double *)calloc(
        (size_t)test_count * FEATURE_DIM, sizeof(double));
    uint32_t *test_y = (uint32_t *)calloc(test_count, sizeof(uint32_t));
    if (!train_x || !train_y || !test_x || !test_y) {
        free(train_x);
        free(train_y);
        free(test_x);
        free(test_y);
        free(features);
        free(labels);
        free(is_train);
        return;
    }
    uint32_t ti = 0u;
    uint32_t vi = 0u;
    for (uint32_t i = 0u; i < total; i++) {
        if (is_train[i]) {
            memcpy(train_x + (size_t)ti * FEATURE_DIM,
                   features + (size_t)i * FEATURE_DIM,
                   FEATURE_DIM * sizeof(double));
            train_y[ti++] = labels[i];
        } else {
            memcpy(test_x + (size_t)vi * FEATURE_DIM,
                   features + (size_t)i * FEATURE_DIM,
                   FEATURE_DIM * sizeof(double));
            test_y[vi++] = labels[i];
        }
    }

    /* Z-score each feature dimension from training statistics only. */
    double *mean = (double *)calloc(FEATURE_DIM, sizeof(double));
    double *std = (double *)calloc(FEATURE_DIM, sizeof(double));
    if (mean && std) {
        for (uint32_t i = 0u; i < train_count; i++) {
            for (uint32_t d = 0u; d < FEATURE_DIM; d++) {
                mean[d] += train_x[(size_t)i * FEATURE_DIM + d];
            }
        }
        for (uint32_t d = 0u; d < FEATURE_DIM; d++) {
            mean[d] /= (double)train_count;
        }
        for (uint32_t i = 0u; i < train_count; i++) {
            for (uint32_t d = 0u; d < FEATURE_DIM; d++) {
                double delta = train_x[(size_t)i * FEATURE_DIM + d] -
                               mean[d];
                std[d] += delta * delta;
            }
        }
        for (uint32_t d = 0u; d < FEATURE_DIM; d++) {
            std[d] = sqrt(std[d] / (double)train_count);
            if (std[d] < 1e-8) std[d] = 1.0;
        }
        for (uint32_t i = 0u; i < train_count; i++) {
            for (uint32_t d = 0u; d < FEATURE_DIM; d++) {
                train_x[(size_t)i * FEATURE_DIM + d] =
                    (train_x[(size_t)i * FEATURE_DIM + d] - mean[d]) /
                    std[d];
            }
        }
        for (uint32_t i = 0u; i < test_count; i++) {
            for (uint32_t d = 0u; d < FEATURE_DIM; d++) {
                test_x[(size_t)i * FEATURE_DIM + d] =
                    (test_x[(size_t)i * FEATURE_DIM + d] - mean[d]) /
                    std[d];
            }
        }
    }
    free(mean);
    free(std);

    WuBuSpeechDuplexCfg cfg;
    wubu_speech_duplex_default_cfg(&cfg);
    cfg.classes = 8u;
    cfg.feature_dim = FEATURE_DIM;
    cfg.histogram_bins = 8u;
    cfg.epochs = 400u;
    cfg.learning_rate = 0.05;
    cfg.l2 = 1e-4;
    cfg.init_scale = 0.01;
    WuBuSpeechEmotionModel model;
    if (wubu_speech_emotion_init(&model, &cfg) != WUBU_SPEECH_DUPLEX_OK) {
        free(train_x);
        free(train_y);
        free(test_x);
        free(test_y);
        free(features);
        free(labels);
        free(is_train);
        return;
    }
    CHECK(wubu_speech_emotion_train(&model, train_x, train_y,
                                    train_count) == WUBU_SPEECH_DUPLEX_OK,
          "RAVDESS emotion train");
    WuBuSpeechEmotionMetrics train_metrics;
    CHECK(wubu_speech_emotion_evaluate(&model, train_x, train_y,
                                       train_count, &train_metrics) ==
          WUBU_SPEECH_DUPLEX_OK, "RAVDESS train evaluation");
    WuBuSpeechEmotionMetrics metrics;
    CHECK(wubu_speech_emotion_evaluate(&model, test_x, test_y, test_count,
                                       &metrics) == WUBU_SPEECH_DUPLEX_OK,
          "RAVDESS emotion evaluate");
    uint32_t counts[8] = {0};
    for (uint32_t i = 0u; i < test_count; i++) counts[test_y[i]]++;
    uint32_t majority = 0u;
    for (uint32_t c = 0u; c < 8u; c++) {
        if (counts[c] > majority) majority = counts[c];
    }
    printf("  RAVDESS actor-disjoint train=%u test=%u train_acc=%.4f "
           "acc=%.4f macro_f1=%.4f uar=%.4f chance=0.125 majority=%.4f\n",
           train_count, test_count, train_metrics.accuracy,
           metrics.accuracy, metrics.macro_f1,
           metrics.uar, (double)majority / (double)test_count);

    double identity[FEATURE_DIM];
    memset(identity, 0, sizeof(identity));
    for (uint32_t i = 0u; i < train_count; i++) {
        for (uint32_t d = 0u; d < FEATURE_DIM; d++) {
            identity[d] += train_x[(size_t)i * FEATURE_DIM + d];
        }
    }
    double identity_norm = 0.0;
    for (uint32_t d = 0u; d < FEATURE_DIM; d++) {
        identity_norm += identity[d] * identity[d];
    }
    if (identity_norm > 0.0) {
        CHECK(wubu_speech_emotion_orthonormalize(&model, identity) ==
              WUBU_SPEECH_DUPLEX_OK, "RAVDESS direction orthonormalize");
        WuBuSpeechCfg speech;
        wubu_speech_default_cfg(&speech);
        double ball[WUBU_SPEECH_MAX_FRAME_LEN];
        CHECK(wubu_speech_emotion_condition(&model, &speech, 0u, ball) ==
              WUBU_SPEECH_DUPLEX_OK, "RAVDESS voice conditioning");
        double bn2 = wubu_speech_bn2(&speech, speech.codec_shell, ball);
        CHECK(isfinite(bn2) && bn2 > 0.0 && bn2 < speech.max_bn2,
              "RAVDESS conditioning stays interior");
    }
    CHECK(metrics.accuracy > 0.125, "RAVDESS accuracy above chance");
    CHECK(metrics.accuracy <= 1.0 && metrics.uar >= 0.0 &&
          metrics.uar <= 1.0, "RAVDESS metrics bounded");

    wubu_speech_emotion_destroy(&model);
    free(train_x);
    free(train_y);
    free(test_x);
    free(test_y);
    free(features);
    free(labels);
    free(is_train);
}

int main(void)
{
    test_config();
    test_timeline();
    test_feature_accumulator();
    test_emotion_directions();
    test_session();
    test_ravdess_optional();
    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
