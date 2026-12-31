/*
 * wubu_speech_duplex.c -- Minimal G6 speech-duplex slice on top of the
 * hyperbolic acoustic front-end in wubu_nemo_speech.c.
 *
 * It provides a two-channel streaming timeline (listen/speak), a streaming
 * acoustic feature accumulator, a learned linear softmax emotion/prosody head
 * with orthonormal tangent directions in the shared Poincare ball, and a
 * session that turns PCM hops into interleaved timeline entries, causal
 * turn-taking labels and emotion predictions.
 */
#include "wubu_speech_duplex.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------- */
/* Helpers                                                                   */
/* ------------------------------------------------------------------------- */

static uint64_t duplex_splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double duplex_unit_signed(uint64_t *state)
{
    double unit = (double)(duplex_splitmix64(state) >> 11) *
                  (1.0 / 9007199254740992.0);
    return unit * 2.0 - 1.0;
}

static int duplex_all_finite(const double *values, size_t count)
{
    for (size_t index = 0u; index < count; index++) {
        if (!isfinite(values[index])) return 0;
    }
    return 1;
}

static double duplex_dot(const double *left, const double *right,
                         uint32_t dim)
{
    double sum = 0.0;
    for (uint32_t index = 0u; index < dim; index++) {
        sum += left[index] * right[index];
    }
    return sum;
}

static double duplex_norm(const double *values, uint32_t dim)
{
    return sqrt(duplex_dot(values, values, dim));
}

/* ------------------------------------------------------------------------- */
/* Configuration                                                             */
/* ------------------------------------------------------------------------- */

void wubu_speech_duplex_default_cfg(WuBuSpeechDuplexCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->capacity = 256u;
    cfg->hop_ms = 20.0;
    cfg->turn_classes = WUBU_SPEECH_DUPLEX_TURN_CLASSES;
    cfg->classes = 8u;
    cfg->feature_dim = 67u;
    cfg->histogram_bins = 64u;
    cfg->learning_rate = 0.05;
    cfg->l2 = 1e-4;
    cfg->epochs = 40u;
    cfg->seed = 42u;
    cfg->init_scale = 0.01;
    cfg->condition_scale = 0.35;
    cfg->eps = 1e-12;
    cfg->max_tokens = WUBU_SPEECH_DUPLEX_MAX_TOKENS;
    cfg->turn_energy_threshold = 2.5;
    cfg->pause_ms = 250.0;
    cfg->backchannel_max_ms = 300.0;
}

int wubu_speech_duplex_cfg_validate(const WuBuSpeechDuplexCfg *cfg)
{
    if (!cfg) return WUBU_SPEECH_DUPLEX_EINVAL;
    if (cfg->capacity == 0u) return WUBU_SPEECH_DUPLEX_EINVAL;
    if (!(cfg->hop_ms > 0.0) || !isfinite(cfg->hop_ms))
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (cfg->turn_classes != WUBU_SPEECH_DUPLEX_TURN_CLASSES)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (cfg->classes < 2u ||
        cfg->classes > WUBU_SPEECH_DUPLEX_MAX_CLASSES)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (cfg->feature_dim == 0u ||
        cfg->feature_dim > WUBU_SPEECH_DUPLEX_MAX_FEATURE_DIM)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (cfg->histogram_bins == 0u ||
        cfg->histogram_bins > WUBU_SPEECH_DUPLEX_MAX_HISTOGRAM_BINS)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (cfg->feature_dim <
        cfg->histogram_bins + WUBU_SPEECH_DUPLEX_FEATURE_SUMMARY)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (!(cfg->learning_rate > 0.0) || !isfinite(cfg->learning_rate))
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (!(cfg->l2 >= 0.0) || !isfinite(cfg->l2))
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (cfg->epochs == 0u) return WUBU_SPEECH_DUPLEX_EINVAL;
    if (!(cfg->init_scale > 0.0) || !isfinite(cfg->init_scale))
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (!(cfg->condition_scale > 0.0) || !isfinite(cfg->condition_scale))
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (!(cfg->eps > 0.0) || !(cfg->eps < 1.0) || !isfinite(cfg->eps))
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (cfg->max_tokens == 0u ||
        cfg->max_tokens > WUBU_SPEECH_DUPLEX_MAX_TOKENS)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (!(cfg->turn_energy_threshold > 0.0) ||
        !isfinite(cfg->turn_energy_threshold))
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (!(cfg->pause_ms >= 0.0) || !isfinite(cfg->pause_ms))
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (!(cfg->backchannel_max_ms > 0.0) ||
        !isfinite(cfg->backchannel_max_ms))
        return WUBU_SPEECH_DUPLEX_EINVAL;
    return WUBU_SPEECH_DUPLEX_OK;
}

/* ------------------------------------------------------------------------- */
/* Two-channel streaming timeline                                            */
/* ------------------------------------------------------------------------- */

int wubu_speech_timeline_init(WuBuSpeechTimeline *timeline,
                              const WuBuSpeechDuplexCfg *cfg)
{
    if (!timeline || !cfg) return WUBU_SPEECH_DUPLEX_EINVAL;
    int valid = wubu_speech_duplex_cfg_validate(cfg);
    if (valid != WUBU_SPEECH_DUPLEX_OK) return valid;
    memset(timeline, 0, sizeof(*timeline));
    timeline->ring = (WuBuSpeechTimelineEntry *)calloc(
        (size_t)cfg->capacity, sizeof(WuBuSpeechTimelineEntry));
    if (!timeline->ring) return WUBU_SPEECH_DUPLEX_ENOMEM;
    timeline->cfg = *cfg;
    return WUBU_SPEECH_DUPLEX_OK;
}

void wubu_speech_timeline_destroy(WuBuSpeechTimeline *timeline)
{
    if (!timeline) return;
    free(timeline->ring);
    memset(timeline, 0, sizeof(*timeline));
}

int wubu_speech_timeline_reset(WuBuSpeechTimeline *timeline)
{
    if (!timeline || !timeline->ring) return WUBU_SPEECH_DUPLEX_EINVAL;
    memset(timeline->ring, 0,
           (size_t)timeline->cfg.capacity *
               sizeof(WuBuSpeechTimelineEntry));
    timeline->head = 0u;
    timeline->count = 0u;
    timeline->next_seq = 0u;
    timeline->last_seq = 0u;
    timeline->last_timestamp_ms = 0.0;
    timeline->has_last = false;
    memset(timeline->channel_start_ms, 0,
           sizeof(timeline->channel_start_ms));
    memset(timeline->channel_end_ms, 0, sizeof(timeline->channel_end_ms));
    memset(timeline->channel_active, 0, sizeof(timeline->channel_active));
    memset(timeline->channel_overlap, 0, sizeof(timeline->channel_overlap));
    timeline->overlap_ms = 0.0;
    timeline->overlap_events = 0u;
    timeline->barge_in_events = 0u;
    timeline->dropped_events = 0u;
    return WUBU_SPEECH_DUPLEX_OK;
}

int wubu_speech_timeline_record(WuBuSpeechTimeline *timeline,
                                const WuBuSpeechTimelineEntry *entry,
                                WuBuSpeechTimelineEntry *stored_out)
{
    if (!timeline || !timeline->ring || !entry)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    const WuBuSpeechDuplexCfg *cfg = &timeline->cfg;
    if (!isfinite(entry->timestamp_ms) || !isfinite(entry->duration_ms) ||
        entry->timestamp_ms < 0.0 || entry->duration_ms < 0.0)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (entry->channel > (uint8_t)WUBU_SPEECH_CHANNEL_SPEAK)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (entry->turn_class > (uint8_t)WUBU_SPEECH_TURN_INTERRUPTION)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (entry->token_count > cfg->max_tokens ||
        entry->token_count > WUBU_SPEECH_DUPLEX_MAX_TOKENS)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (timeline->has_last &&
        entry->timestamp_ms + 1e-9 < timeline->last_timestamp_ms)
        return WUBU_SPEECH_DUPLEX_EORDER;
    if (!isfinite(entry->energy)) return WUBU_SPEECH_DUPLEX_ENAN;

    WuBuSpeechTimelineEntry stored = *entry;
    stored.seq = timeline->next_seq++;
    stored.hop_index =
        (uint64_t)floor(entry->timestamp_ms / cfg->hop_ms);
    for (uint32_t index = entry->token_count;
         index < WUBU_SPEECH_DUPLEX_MAX_TOKENS; index++) {
        stored.tokens[index] = 0u;
    }

    double start = entry->timestamp_ms;
    double end = start + entry->duration_ms;
    uint32_t channel = (uint32_t)entry->channel;
    uint32_t other = 1u - channel;
    if (timeline->channel_active[other]) {
        double overlap_start = start;
        if (timeline->channel_start_ms[other] > overlap_start)
            overlap_start = timeline->channel_start_ms[other];
        double overlap_end = end;
        if (timeline->channel_end_ms[other] < overlap_end)
            overlap_end = timeline->channel_end_ms[other];
        double overlap = overlap_end - overlap_start;
        if (overlap > 0.0) {
            timeline->overlap_ms += overlap;
            if (!timeline->channel_overlap[channel]) {
                timeline->overlap_events++;
                timeline->channel_overlap[channel] = true;
            }
            if (channel == (uint32_t)WUBU_SPEECH_CHANNEL_LISTEN &&
                stored.speech) {
                stored.barge_in = true;
            }
        } else {
            timeline->channel_overlap[channel] = false;
        }
    } else {
        timeline->channel_overlap[channel] = false;
    }
    if (stored.barge_in) timeline->barge_in_events++;

    timeline->channel_start_ms[channel] = start;
    timeline->channel_end_ms[channel] = end;
    timeline->channel_active[channel] = (entry->duration_ms > 0.0);
    timeline->last_timestamp_ms = start;
    timeline->last_seq = stored.seq;
    timeline->has_last = true;

    uint32_t slot;
    if (timeline->count < cfg->capacity) {
        slot = (timeline->head + timeline->count) % cfg->capacity;
        timeline->count++;
    } else {
        slot = timeline->head;
        timeline->head = (timeline->head + 1u) % cfg->capacity;
        timeline->dropped_events++;
    }
    timeline->ring[slot] = stored;
    if (stored_out) *stored_out = stored;
    return WUBU_SPEECH_DUPLEX_OK;
}

uint32_t wubu_speech_timeline_count(const WuBuSpeechTimeline *timeline)
{
    return timeline ? timeline->count : 0u;
}

uint32_t wubu_speech_timeline_capacity(const WuBuSpeechTimeline *timeline)
{
    return timeline ? timeline->cfg.capacity : 0u;
}

int wubu_speech_timeline_get(const WuBuSpeechTimeline *timeline,
                             uint32_t index,
                             WuBuSpeechTimelineEntry *out)
{
    if (!timeline || !timeline->ring || !out) return WUBU_SPEECH_DUPLEX_EINVAL;
    if (index >= timeline->count) return WUBU_SPEECH_DUPLEX_EBOUND;
    uint32_t slot = (timeline->head + index) % timeline->cfg.capacity;
    *out = timeline->ring[slot];
    return WUBU_SPEECH_DUPLEX_OK;
}

int wubu_speech_timeline_latest(const WuBuSpeechTimeline *timeline,
                                WuBuSpeechTimelineEntry *out)
{
    if (!timeline || !timeline->ring || !out) return WUBU_SPEECH_DUPLEX_EINVAL;
    if (timeline->count == 0u) return WUBU_SPEECH_DUPLEX_EBOUND;
    uint32_t slot =
        (timeline->head + timeline->count - 1u) % timeline->cfg.capacity;
    *out = timeline->ring[slot];
    return WUBU_SPEECH_DUPLEX_OK;
}

uint32_t wubu_speech_timeline_channel_count(const WuBuSpeechTimeline *timeline,
                                            WuBuSpeechChannel channel)
{
    if (!timeline || !timeline->ring) return 0u;
    uint32_t count = 0u;
    for (uint32_t index = 0u; index < timeline->count; index++) {
        uint32_t slot = (timeline->head + index) % timeline->cfg.capacity;
        if (timeline->ring[slot].channel == (uint8_t)channel) count++;
    }
    return count;
}

uint32_t wubu_speech_timeline_class_count(const WuBuSpeechTimeline *timeline,
                                          WuBuSpeechTurnClass turn_class)
{
    if (!timeline || !timeline->ring) return 0u;
    uint32_t count = 0u;
    for (uint32_t index = 0u; index < timeline->count; index++) {
        uint32_t slot = (timeline->head + index) % timeline->cfg.capacity;
        if (timeline->ring[slot].turn_class == (uint8_t)turn_class) count++;
    }
    return count;
}

double wubu_speech_timeline_overlap_ms(const WuBuSpeechTimeline *timeline)
{
    return timeline ? timeline->overlap_ms : 0.0;
}

uint32_t wubu_speech_timeline_overlap_events(const WuBuSpeechTimeline *timeline)
{
    return timeline ? timeline->overlap_events : 0u;
}

uint32_t wubu_speech_timeline_barge_in_events(const WuBuSpeechTimeline *timeline)
{
    return timeline ? timeline->barge_in_events : 0u;
}

/* ------------------------------------------------------------------------- */
/* Streaming feature accumulator                                             */
/* ------------------------------------------------------------------------- */

int wubu_speech_feature_acc_init(WuBuSpeechFeatureAcc *acc,
                                 const WuBuSpeechDuplexCfg *cfg)
{
    if (!acc || !cfg) return WUBU_SPEECH_DUPLEX_EINVAL;
    int valid = wubu_speech_duplex_cfg_validate(cfg);
    if (valid != WUBU_SPEECH_DUPLEX_OK) return valid;
    memset(acc, 0, sizeof(*acc));
    acc->counts = (double *)calloc((size_t)cfg->histogram_bins,
                                   sizeof(double));
    if (!acc->counts) return WUBU_SPEECH_DUPLEX_ENOMEM;
    acc->cfg = *cfg;
    return WUBU_SPEECH_DUPLEX_OK;
}

void wubu_speech_feature_acc_destroy(WuBuSpeechFeatureAcc *acc)
{
    if (!acc) return;
    free(acc->counts);
    memset(acc, 0, sizeof(*acc));
}

int wubu_speech_feature_acc_reset(WuBuSpeechFeatureAcc *acc)
{
    if (!acc || !acc->counts) return WUBU_SPEECH_DUPLEX_EINVAL;
    memset(acc->counts, 0,
           (size_t)acc->cfg.histogram_bins * sizeof(double));
    acc->token_total = 0u;
    acc->frames = 0u;
    acc->speech_frames = 0u;
    acc->last_energy = 0.0;
    acc->last_delta = 0.0;
    acc->last_speech = false;
    acc->has_last = false;
    return WUBU_SPEECH_DUPLEX_OK;
}

int wubu_speech_feature_acc_push(WuBuSpeechFeatureAcc *acc,
                                 const WuBuSpeechFrameInfo *info,
                                 double *features_out)
{
    if (!acc || !acc->counts || !info)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (!isfinite(info->energy)) return WUBU_SPEECH_DUPLEX_ENAN;
    if (info->token_count > WUBU_SPEECH_MAX_ACOUSTIC_TOKENS)
        return WUBU_SPEECH_DUPLEX_EINVAL;

    for (uint32_t index = 0u; index < info->token_count; index++) {
        uint32_t bin = info->acoustic_tokens[index] %
                       acc->cfg.histogram_bins;
        acc->counts[bin] += 1.0;
        acc->token_total++;
    }
    acc->frames++;
    if (info->speech) acc->speech_frames++;

    double delta = acc->has_last ? info->energy - acc->last_energy : 0.0;
    if (features_out) {
        memset(features_out, 0,
               (size_t)acc->cfg.feature_dim * sizeof(double));
        double denom = acc->token_total > 0u ?
                       (double)acc->token_total : 1.0;
        for (uint32_t bin = 0u; bin < acc->cfg.histogram_bins; bin++) {
            features_out[bin] = acc->counts[bin] / denom;
        }
        uint32_t base = acc->cfg.histogram_bins;
        features_out[base] = info->energy;
        features_out[base + 1u] = info->speech ? 1.0 : 0.0;
        features_out[base + 2u] = delta;
    }
    acc->last_energy = info->energy;
    acc->last_delta = delta;
    acc->last_speech = info->speech;
    acc->has_last = true;
    return WUBU_SPEECH_DUPLEX_OK;
}

int wubu_speech_feature_acc_histogram(const WuBuSpeechFeatureAcc *acc,
                                      double *out, uint32_t cap)
{
    if (!acc || !acc->counts || !out)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    uint32_t bins = acc->cfg.histogram_bins;
    if (cap < bins) return WUBU_SPEECH_DUPLEX_EBOUND;
    double denom = acc->token_total > 0u ?
                   (double)acc->token_total : 1.0;
    for (uint32_t bin = 0u; bin < bins; bin++) {
        out[bin] = acc->counts[bin] / denom;
    }
    return WUBU_SPEECH_DUPLEX_OK;
}

/* ------------------------------------------------------------------------- */
/* Learned emotion / prosody direction model                                 */
/* ------------------------------------------------------------------------- */

int wubu_speech_emotion_init(WuBuSpeechEmotionModel *model,
                             const WuBuSpeechDuplexCfg *cfg)
{
    if (!model || !cfg) return WUBU_SPEECH_DUPLEX_EINVAL;
    int valid = wubu_speech_duplex_cfg_validate(cfg);
    if (valid != WUBU_SPEECH_DUPLEX_OK) return valid;
    memset(model, 0, sizeof(*model));
    model->cfg = *cfg;
    model->classes = cfg->classes;
    model->feature_dim = cfg->feature_dim;
    size_t weight_count = (size_t)cfg->classes * (size_t)cfg->feature_dim;
    model->weights = (double *)calloc(weight_count, sizeof(double));
    model->directions = (double *)calloc(weight_count, sizeof(double));
    model->bias = (double *)calloc((size_t)cfg->classes, sizeof(double));
    model->identity = (double *)calloc((size_t)cfg->feature_dim,
                                       sizeof(double));
    if (!model->weights || !model->directions || !model->bias ||
        !model->identity) {
        free(model->weights);
        free(model->directions);
        free(model->bias);
        free(model->identity);
        memset(model, 0, sizeof(*model));
        return WUBU_SPEECH_DUPLEX_ENOMEM;
    }
    uint64_t state = cfg->seed ^ 0xA5A5A5A5A5A5A5A5ULL;
    for (size_t index = 0u; index < weight_count; index++) {
        double value = duplex_unit_signed(&state) * cfg->init_scale;
        model->weights[index] = value;
        model->directions[index] = value;
    }
    return WUBU_SPEECH_DUPLEX_OK;
}

void wubu_speech_emotion_destroy(WuBuSpeechEmotionModel *model)
{
    if (!model) return;
    free(model->weights);
    free(model->directions);
    free(model->bias);
    free(model->identity);
    memset(model, 0, sizeof(*model));
}

static int emotion_softmax(const WuBuSpeechEmotionModel *model,
                           const double *features,
                           double *probs)
{
    uint32_t classes = model->classes;
    uint32_t dim = model->feature_dim;
    double max_logit = -INFINITY;
    for (uint32_t c = 0u; c < classes; c++) {
        const double *row = model->weights + (size_t)c * dim;
        double logit = model->bias[c] + duplex_dot(row, features, dim);
        probs[c] = logit;
        if (logit > max_logit) max_logit = logit;
    }
    double sum = 0.0;
    for (uint32_t c = 0u; c < classes; c++) {
        double value = exp(probs[c] - max_logit);
        probs[c] = value;
        sum += value;
    }
    if (!(sum > 0.0) || !isfinite(sum)) return WUBU_SPEECH_DUPLEX_ENAN;
    for (uint32_t c = 0u; c < classes; c++) probs[c] /= sum;
    return WUBU_SPEECH_DUPLEX_OK;
}

int wubu_speech_emotion_train(WuBuSpeechEmotionModel *model,
                              const double *features,
                              const uint32_t *labels,
                              uint32_t samples)
{
    if (!model || !model->weights || !features || !labels || samples == 0u)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    uint32_t classes = model->classes;
    uint32_t dim = model->feature_dim;
    double *probs = (double *)calloc((size_t)classes, sizeof(double));
    if (!probs) return WUBU_SPEECH_DUPLEX_ENOMEM;

    for (uint32_t index = 0u; index < samples; index++) {
        if (!duplex_all_finite(features + (size_t)index * dim, dim)) {
            free(probs);
            return WUBU_SPEECH_DUPLEX_ENAN;
        }
        if (labels[index] >= classes) {
            free(probs);
            return WUBU_SPEECH_DUPLEX_EINVAL;
        }
    }

    for (uint32_t epoch = 0u; epoch < model->cfg.epochs; epoch++) {
        for (uint32_t index = 0u; index < samples; index++) {
            const double *x = features + (size_t)index * dim;
            uint32_t label = labels[index];
            int rc = emotion_softmax(model, x, probs);
            if (rc != WUBU_SPEECH_DUPLEX_OK) {
                free(probs);
                return rc;
            }
            for (uint32_t c = 0u; c < classes; c++) {
                double grad = probs[c] - (c == label ? 1.0 : 0.0);
                double *row = model->weights + (size_t)c * dim;
                for (uint32_t d = 0u; d < dim; d++) {
                    row[d] -= model->cfg.learning_rate *
                              (grad * x[d] + model->cfg.l2 * row[d]);
                }
                model->bias[c] -= model->cfg.learning_rate * grad;
            }
            model->steps++;
        }
    }
    free(probs);
    return WUBU_SPEECH_DUPLEX_OK;
}

int wubu_speech_emotion_orthonormalize(WuBuSpeechEmotionModel *model,
                                       const double *identity)
{
    if (!model || !model->weights || !model->directions)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    uint32_t classes = model->classes;
    uint32_t dim = model->feature_dim;
    model->has_identity = false;
    if (identity) {
        if (!duplex_all_finite(identity, dim))
            return WUBU_SPEECH_DUPLEX_ENAN;
        double norm = duplex_norm(identity, dim);
        if (norm > model->cfg.eps) {
            for (uint32_t d = 0u; d < dim; d++) {
                model->identity[d] = identity[d] / norm;
            }
            model->has_identity = true;
        }
    }
    if (!model->has_identity) {
        memset(model->identity, 0, (size_t)dim * sizeof(double));
    }

    for (uint32_t c = 0u; c < classes; c++) {
        double *row = model->directions + (size_t)c * dim;
        memcpy(row, model->weights + (size_t)c * dim,
               (size_t)dim * sizeof(double));
        for (uint32_t pass = 0u; pass < 2u; pass++) {
            for (uint32_t j = 0u; j < c; j++) {
                const double *prev =
                    model->directions + (size_t)j * dim;
                double proj = duplex_dot(prev, row, dim);
                for (uint32_t d = 0u; d < dim; d++) {
                    row[d] -= proj * prev[d];
                }
            }
            if (model->has_identity) {
                double proj = duplex_dot(model->identity, row, dim);
                for (uint32_t d = 0u; d < dim; d++) {
                    row[d] -= proj * model->identity[d];
                }
            }
        }
        double norm = duplex_norm(row, dim);
        if (norm <= model->cfg.eps) {
            memset(row, 0, (size_t)dim * sizeof(double));
            uint32_t basis = c % dim;
            row[basis] = 1.0;
            for (uint32_t j = 0u; j < c; j++) {
                const double *prev =
                    model->directions + (size_t)j * dim;
                double proj = duplex_dot(prev, row, dim);
                for (uint32_t d = 0u; d < dim; d++) {
                    row[d] -= proj * prev[d];
                }
            }
            if (model->has_identity) {
                double proj = duplex_dot(model->identity, row, dim);
                for (uint32_t d = 0u; d < dim; d++) {
                    row[d] -= proj * model->identity[d];
                }
            }
            norm = duplex_norm(row, dim);
        }
        if (norm > model->cfg.eps) {
            for (uint32_t d = 0u; d < dim; d++) row[d] /= norm;
        }
    }
    model->orthonormalized = true;
    return WUBU_SPEECH_DUPLEX_OK;
}

int wubu_speech_emotion_predict(const WuBuSpeechEmotionModel *model,
                                const double *features,
                                uint32_t *class_out,
                                double *probs_out)
{
    if (!model || !model->weights || !features)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    uint32_t classes = model->classes;
    uint32_t dim = model->feature_dim;
    if (!duplex_all_finite(features, dim))
        return WUBU_SPEECH_DUPLEX_ENAN;
    double *probs = (double *)calloc((size_t)classes, sizeof(double));
    if (!probs) return WUBU_SPEECH_DUPLEX_ENOMEM;
    int rc = emotion_softmax(model, features, probs);
    if (rc == WUBU_SPEECH_DUPLEX_OK) {
        uint32_t best = 0u;
        for (uint32_t c = 1u; c < classes; c++) {
            if (probs[c] > probs[best]) best = c;
        }
        if (class_out) *class_out = best;
        if (probs_out) {
            memcpy(probs_out, probs,
                   (size_t)classes * sizeof(double));
        }
    }
    free(probs);
    return rc;
}

int wubu_speech_emotion_evaluate(const WuBuSpeechEmotionModel *model,
                                 const double *features,
                                 const uint32_t *labels,
                                 uint32_t samples,
                                 WuBuSpeechEmotionMetrics *metrics_out)
{
    if (!model || !features || !labels || samples == 0u || !metrics_out)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    uint32_t classes = model->classes;
    uint32_t dim = model->feature_dim;
    uint32_t confusion[WUBU_SPEECH_DUPLEX_MAX_CLASSES *
                       WUBU_SPEECH_DUPLEX_MAX_CLASSES];
    memset(confusion, 0, sizeof(confusion));
    uint32_t correct = 0u;
    for (uint32_t index = 0u; index < samples; index++) {
        if (labels[index] >= classes) return WUBU_SPEECH_DUPLEX_EINVAL;
        uint32_t predicted = 0u;
        int rc = wubu_speech_emotion_predict(
            model, features + (size_t)index * dim, &predicted, NULL);
        if (rc != WUBU_SPEECH_DUPLEX_OK) return rc;
        confusion[labels[index] * classes + predicted]++;
        if (predicted == labels[index]) correct++;
    }
    double macro_f1 = 0.0;
    double uar = 0.0;
    uint32_t present = 0u;
    for (uint32_t c = 0u; c < classes; c++) {
        uint32_t tp = confusion[c * classes + c];
        uint32_t support = 0u;
        uint32_t predicted = 0u;
        for (uint32_t row = 0u; row < classes; row++) {
            support += confusion[c * classes + row];
            predicted += confusion[row * classes + c];
        }
        if (support == 0u) continue;
        present++;
        double recall = (double)tp / (double)support;
        double precision = predicted > 0u ?
                           (double)tp / (double)predicted : 0.0;
        double f1 = (precision + recall) > 0.0 ?
                    2.0 * precision * recall / (precision + recall) : 0.0;
        macro_f1 += f1;
        uar += recall;
    }
    if (present > 0u) {
        macro_f1 /= (double)present;
        uar /= (double)present;
    }
    metrics_out->accuracy = (double)correct / (double)samples;
    metrics_out->macro_f1 = macro_f1;
    metrics_out->uar = uar;
    metrics_out->samples = samples;
    return WUBU_SPEECH_DUPLEX_OK;
}

int wubu_speech_emotion_condition(const WuBuSpeechEmotionModel *model,
                                  const WuBuSpeechCfg *speech_cfg,
                                  uint32_t class_id,
                                  double *ball_out)
{
    if (!model || !speech_cfg || !ball_out || !model->directions)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (class_id >= model->classes) return WUBU_SPEECH_DUPLEX_EBOUND;
    uint32_t shell = speech_cfg->codec_shell;
    if (shell >= speech_cfg->shell_count)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    uint32_t dim = speech_cfg->shell_dim[shell];
    if (dim == 0u || dim > WUBU_SPEECH_MAX_FRAME_LEN)
        return WUBU_SPEECH_DUPLEX_EINVAL;

    double *tangent = (double *)calloc((size_t)dim, sizeof(double));
    if (!tangent) return WUBU_SPEECH_DUPLEX_ENOMEM;
    uint32_t copy = model->feature_dim < dim ?
                    model->feature_dim : dim;
    const double *dir =
        model->directions + (size_t)class_id * model->feature_dim;
    for (uint32_t d = 0u; d < copy; d++) {
        tangent[d] = model->cfg.condition_scale * dir[d];
    }
    int rc = wubu_speech_exp0(speech_cfg, shell, tangent, ball_out);
    free(tangent);
    if (rc != WUBU_SPEECH_OK) return WUBU_SPEECH_DUPLEX_EINVAL;
    return WUBU_SPEECH_DUPLEX_OK;
}

const double *wubu_speech_emotion_direction(const WuBuSpeechEmotionModel *model,
                                            uint32_t class_id)
{
    if (!model || !model->directions || class_id >= model->classes)
        return NULL;
    return model->directions + (size_t)class_id * model->feature_dim;
}

const double *wubu_speech_emotion_weights(const WuBuSpeechEmotionModel *model,
                                          uint32_t class_id)
{
    if (!model || !model->weights || class_id >= model->classes)
        return NULL;
    return model->weights + (size_t)class_id * model->feature_dim;
}

/* ------------------------------------------------------------------------- */
/* End-to-end duplex session                                                 */
/* ------------------------------------------------------------------------- */

int wubu_speech_duplex_session_init(WuBuSpeechDuplexSession *session,
                                    const WuBuSpeechDuplexCfg *duplex,
                                    const WuBuSpeechCfg *speech)
{
    if (!session || !duplex || !speech)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    memset(session, 0, sizeof(*session));
    int rc = wubu_speech_timeline_init(&session->timeline, duplex);
    if (rc != WUBU_SPEECH_DUPLEX_OK) return rc;
    session->duplex = *duplex;
    session->speech = *speech;
    rc = wubu_speech_feature_acc_init(&session->features, duplex);
    if (rc != WUBU_SPEECH_DUPLEX_OK) {
        wubu_speech_timeline_destroy(&session->timeline);
        return rc;
    }
    rc = wubu_speech_emotion_init(&session->emotion, duplex);
    if (rc != WUBU_SPEECH_DUPLEX_OK) {
        wubu_speech_feature_acc_destroy(&session->features);
        wubu_speech_timeline_destroy(&session->timeline);
        return rc;
    }
    int src = wubu_speech_stream_init(&session->stream_in, speech);
    if (src != WUBU_SPEECH_OK) {
        wubu_speech_emotion_destroy(&session->emotion);
        wubu_speech_feature_acc_destroy(&session->features);
        wubu_speech_timeline_destroy(&session->timeline);
        return WUBU_SPEECH_DUPLEX_EINVAL;
    }
    session->stream_in_ready = true;
    int src_out = wubu_speech_stream_init(&session->stream_out, speech);
    if (src_out != WUBU_SPEECH_OK) {
        wubu_speech_stream_destroy(&session->stream_in);
        session->stream_in_ready = false;
        wubu_speech_emotion_destroy(&session->emotion);
        wubu_speech_feature_acc_destroy(&session->features);
        wubu_speech_timeline_destroy(&session->timeline);
        return WUBU_SPEECH_DUPLEX_EINVAL;
    }
    session->stream_out_ready = true;
    session->mel_mean = (double *)calloc((size_t)speech->mel_bins,
                                         sizeof(double));
    if (!session->mel_mean) {
        wubu_speech_stream_destroy(&session->stream_out);
        wubu_speech_stream_destroy(&session->stream_in);
        wubu_speech_emotion_destroy(&session->emotion);
        wubu_speech_feature_acc_destroy(&session->features);
        wubu_speech_timeline_destroy(&session->timeline);
        return WUBU_SPEECH_DUPLEX_ENOMEM;
    }
    return WUBU_SPEECH_DUPLEX_OK;
}

void wubu_speech_duplex_session_destroy(WuBuSpeechDuplexSession *session)
{
    if (!session) return;
    free(session->mel_mean);
    if (session->stream_in_ready) {
        wubu_speech_stream_destroy(&session->stream_in);
    }
    if (session->stream_out_ready) {
        wubu_speech_stream_destroy(&session->stream_out);
    }
    wubu_speech_emotion_destroy(&session->emotion);
    wubu_speech_feature_acc_destroy(&session->features);
    wubu_speech_timeline_destroy(&session->timeline);
    memset(session, 0, sizeof(*session));
}

int wubu_speech_duplex_session_reset(WuBuSpeechDuplexSession *session)
{
    if (!session || !session->stream_in_ready || !session->stream_out_ready)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    int rc = wubu_speech_timeline_reset(&session->timeline);
    if (rc != WUBU_SPEECH_DUPLEX_OK) return rc;
    rc = wubu_speech_feature_acc_reset(&session->features);
    if (rc != WUBU_SPEECH_DUPLEX_OK) return rc;
    rc = wubu_speech_stream_reset(&session->stream_in);
    if (rc != WUBU_SPEECH_OK) return WUBU_SPEECH_DUPLEX_EINVAL;
    rc = wubu_speech_stream_reset(&session->stream_out);
    if (rc != WUBU_SPEECH_OK) return WUBU_SPEECH_DUPLEX_EINVAL;
    if (session->mel_mean) {
        memset(session->mel_mean, 0,
               (size_t)session->speech.mel_bins * sizeof(double));
    }
    session->mel_frames = 0u;
    session->timeline_ms = 0.0;
    session->listen_frames = 0u;
    session->speak_frames = 0u;
    session->last_turn_class = 0u;
    session->last_emotion_class = 0u;
    session->last_emotion_prob = 0.0;
    session->prev_listen_class = 0u;
    session->prev_listen_energy = 0.0;
    session->prev_listen_end_ms = 0.0;
    session->prev_listen_speech = false;
    session->has_prev_listen = false;
    return WUBU_SPEECH_DUPLEX_OK;
}

static uint32_t duplex_classify_turn(const WuBuSpeechDuplexSession *session,
                                     const WuBuSpeechFrameInfo *info,
                                     bool overlap_speak)
{
    const WuBuSpeechDuplexCfg *cfg = &session->duplex;
    if (!info->speech) {
        if (session->has_prev_listen && session->prev_listen_speech &&
            session->timeline_ms - session->prev_listen_end_ms <=
                cfg->pause_ms) {
            return (uint32_t)WUBU_SPEECH_TURN_HESITATION;
        }
        return (uint32_t)WUBU_SPEECH_TURN_NONE;
    }
    if (overlap_speak) return (uint32_t)WUBU_SPEECH_TURN_INTERRUPTION;
    if (session->has_prev_listen) {
        double gap = session->timeline_ms - session->prev_listen_end_ms;
        if (session->prev_listen_speech) {
            if (info->energy <
                    session->prev_listen_energy * 0.75 &&
                cfg->hop_ms <= cfg->backchannel_max_ms &&
                info->speech_score < cfg->turn_energy_threshold) {
                return (uint32_t)WUBU_SPEECH_TURN_BACKCHANNEL;
            }
            return (uint32_t)WUBU_SPEECH_TURN_ADDED_INPUT;
        }
        if (gap >= 0.0 && gap <= cfg->pause_ms) {
            return (uint32_t)WUBU_SPEECH_TURN_ADDED_INPUT;
        }
    }
    return (uint32_t)WUBU_SPEECH_TURN_NONE;
}

static int duplex_make_entry(const WuBuSpeechDuplexSession *session,
                             const WuBuSpeechFrameInfo *info,
                             WuBuSpeechChannel channel,
                             WuBuSpeechTurnClass turn_class,
                             WuBuSpeechTimelineEntry *entry)
{
    memset(entry, 0, sizeof(*entry));
    entry->timestamp_ms = session->timeline_ms;
    entry->duration_ms = session->duplex.hop_ms;
    entry->channel = (uint8_t)channel;
    entry->turn_class = (uint8_t)turn_class;
    entry->speech = info->speech;
    entry->energy = info->energy;
    uint32_t count = info->token_count;
    if (count > session->duplex.max_tokens)
        count = session->duplex.max_tokens;
    if (count > WUBU_SPEECH_DUPLEX_MAX_TOKENS)
        count = WUBU_SPEECH_DUPLEX_MAX_TOKENS;
    entry->token_count = count;
    for (uint32_t index = 0u; index < count; index++) {
        entry->tokens[index] = info->acoustic_tokens[index];
    }
    return WUBU_SPEECH_DUPLEX_OK;
}

static bool duplex_speak_overlap(const WuBuSpeechDuplexSession *session)
{
    WuBuSpeechTimelineEntry latest;
    if (wubu_speech_timeline_latest(&session->timeline, &latest) !=
        WUBU_SPEECH_DUPLEX_OK)
        return false;
    if (latest.channel != (uint8_t)WUBU_SPEECH_CHANNEL_SPEAK) return false;
    return latest.timestamp_ms + latest.duration_ms > session->timeline_ms;
}

int wubu_speech_duplex_session_push_hop(WuBuSpeechDuplexSession *session,
                                        const double *listen_samples,
                                        const double *speak_samples,
                                        uint32_t hop_samples,
                                        WuBuSpeechTurnClass listen_turn,
                                        WuBuSpeechTimelineEntry *listen_entry,
                                        WuBuSpeechTimelineEntry *speak_entry)
{
    if (!session || !session->stream_in_ready ||
        !session->stream_out_ready || !listen_samples)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (hop_samples != session->speech.hop_len)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (!duplex_all_finite(listen_samples, hop_samples))
        return WUBU_SPEECH_DUPLEX_ENAN;
    if (speak_samples && !duplex_all_finite(speak_samples, hop_samples))
        return WUBU_SPEECH_DUPLEX_ENAN;

    WuBuSpeechTimelineEntry speak_local;
    memset(&speak_local, 0, sizeof(speak_local));
    if (speak_samples) {
        WuBuSpeechFrameInfo speak_info;
        memset(&speak_info, 0, sizeof(speak_info));
        int rc = wubu_speech_stream_feed(&session->stream_out,
                                         speak_samples, hop_samples,
                                         NULL, 0u, NULL, &speak_info);
        if (rc != WUBU_SPEECH_OK) return WUBU_SPEECH_DUPLEX_ENOMEM;
        duplex_make_entry(session, &speak_info,
                          WUBU_SPEECH_CHANNEL_SPEAK,
                          WUBU_SPEECH_TURN_NONE, &speak_local);
        rc = wubu_speech_timeline_record(&session->timeline, &speak_local,
                                         &speak_local);
        if (rc != WUBU_SPEECH_DUPLEX_OK) return rc;
        session->speak_frames++;
        if (speak_entry) *speak_entry = speak_local;
    }

    WuBuSpeechFrameInfo info;
    memset(&info, 0, sizeof(info));
    int rc = wubu_speech_stream_feed(&session->stream_in, listen_samples,
                                     hop_samples, NULL, 0u, NULL, &info);
    if (rc != WUBU_SPEECH_OK) return WUBU_SPEECH_DUPLEX_ENOMEM;
    session->listen_frames++;

    for (uint32_t bin = 0u; bin < session->speech.mel_bins; bin++) {
        session->mel_mean[bin] += session->stream_in.log_mel[bin];
    }
    session->mel_frames++;

    WuBuSpeechTurnClass turn = listen_turn;
    if (turn == WUBU_SPEECH_TURN_NONE) {
        turn = (WuBuSpeechTurnClass)duplex_classify_turn(
            session, &info, duplex_speak_overlap(session));
    }
    WuBuSpeechTimelineEntry listen_local;
    duplex_make_entry(session, &info, WUBU_SPEECH_CHANNEL_LISTEN, turn,
                      &listen_local);
    rc = wubu_speech_timeline_record(&session->timeline, &listen_local,
                                     &listen_local);
    if (rc != WUBU_SPEECH_DUPLEX_OK) return rc;
    if (listen_entry) *listen_entry = listen_local;
    session->last_turn_class = (uint32_t)listen_local.turn_class;

    session->prev_listen_class = (uint32_t)listen_local.turn_class;
    session->prev_listen_energy = info.energy;
    session->prev_listen_end_ms =
        session->timeline_ms + session->duplex.hop_ms;
    session->prev_listen_speech = info.speech;
    session->has_prev_listen = true;

    wubu_speech_feature_acc_push(&session->features, &info, NULL);

    if (session->emotion.steps > 0u) {
        uint32_t predicted = 0u;
        double prob = 0.0;
        double *features = (double *)calloc(
            (size_t)session->duplex.feature_dim, sizeof(double));
        if (features) {
            if (wubu_speech_duplex_session_features(session, features,
                                                    session->duplex.feature_dim) ==
                    WUBU_SPEECH_DUPLEX_OK &&
                wubu_speech_emotion_predict(&session->emotion, features,
                                            &predicted, NULL) ==
                    WUBU_SPEECH_DUPLEX_OK) {
                session->last_emotion_class = predicted;
                double *probs = (double *)calloc(
                    (size_t)session->emotion.classes, sizeof(double));
                if (probs) {
                    if (wubu_speech_emotion_predict(
                            &session->emotion, features, &predicted,
                            probs) == WUBU_SPEECH_DUPLEX_OK &&
                        predicted < session->emotion.classes) {
                        prob = probs[predicted];
                    }
                    free(probs);
                }
                session->last_emotion_prob = prob;
            }
            free(features);
        }
    }

    session->timeline_ms += session->duplex.hop_ms;
    return WUBU_SPEECH_DUPLEX_OK;
}

int wubu_speech_duplex_session_features(
    const WuBuSpeechDuplexSession *session, double *out, uint32_t cap)
{
    if (!session || !out) return WUBU_SPEECH_DUPLEX_EINVAL;
    uint32_t dim = session->duplex.feature_dim;
    if (cap < dim) return WUBU_SPEECH_DUPLEX_EBOUND;
    memset(out, 0, (size_t)dim * sizeof(double));
    uint32_t bins = session->duplex.histogram_bins;
    if (bins + WUBU_SPEECH_DUPLEX_FEATURE_SUMMARY > dim)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    if (session->features.frames == 0u) return WUBU_SPEECH_DUPLEX_OK;
    double denom = session->features.token_total > 0u ?
                   (double)session->features.token_total : 1.0;
    for (uint32_t bin = 0u; bin < bins; bin++) {
        out[bin] = session->features.counts[bin] / denom;
    }
    out[bins] = session->features.last_energy;
    out[bins + 1u] = session->features.last_speech ? 1.0 : 0.0;
    out[bins + 2u] = session->features.last_delta;
    return WUBU_SPEECH_DUPLEX_OK;
}

int wubu_speech_duplex_session_predict_emotion(
    WuBuSpeechDuplexSession *session, uint32_t *class_out,
    double *probs_out)
{
    if (!session) return WUBU_SPEECH_DUPLEX_EINVAL;
    double *features = (double *)calloc(
        (size_t)session->duplex.feature_dim, sizeof(double));
    if (!features) return WUBU_SPEECH_DUPLEX_ENOMEM;
    int rc = wubu_speech_duplex_session_features(
        session, features, session->duplex.feature_dim);
    if (rc == WUBU_SPEECH_DUPLEX_OK) {
        rc = wubu_speech_emotion_predict(&session->emotion, features,
                                         class_out, probs_out);
        if (rc == WUBU_SPEECH_DUPLEX_OK && class_out) {
            session->last_emotion_class = *class_out;
        }
    }
    free(features);
    return rc;
}

int wubu_speech_duplex_session_train_emotion(
    WuBuSpeechDuplexSession *session, const double *features,
    const uint32_t *labels, uint32_t samples)
{
    if (!session || !features || !labels || samples == 0u)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    return wubu_speech_emotion_train(&session->emotion, features, labels,
                                     samples);
}

int wubu_speech_duplex_session_condition_voice(
    const WuBuSpeechDuplexSession *session, uint32_t class_id,
    double *ball_out, uint32_t cap)
{
    if (!session || !ball_out) return WUBU_SPEECH_DUPLEX_EINVAL;
    uint32_t shell = session->speech.codec_shell;
    if (shell >= session->speech.shell_count)
        return WUBU_SPEECH_DUPLEX_EINVAL;
    uint32_t dim = session->speech.shell_dim[shell];
    if (cap < dim) return WUBU_SPEECH_DUPLEX_EBOUND;
    return wubu_speech_emotion_condition(&session->emotion,
                                          &session->speech,
                                          class_id, ball_out);
}
