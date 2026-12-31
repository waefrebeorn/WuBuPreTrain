/*
 * wubu_speech_duplex.h -- Minimal G6 speech-duplex slice layered on the
 * hyperbolic acoustic front-end in wubu_nemo_speech.h.
 *
 * The slice provides:
 *   - a configurable two-channel (listen/speak) streaming timeline that
 *     interleaves acoustic tokens, timestamps and the four semantic turn
 *     classes (hesitation, backchannel, added_input, interruption), tracks
 *     channel overlap and barge-in events, and exposes ring-buffer accessors;
 *   - a streaming feature accumulator over WuBuSpeechFrameInfo that emits a
 *     normalized token histogram plus energy/speech/delta features;
 *   - a learned emotion/prosody softmax classifier trained with SGD, whose
 *     class directions are orthonormalized in the shared Poincare tangent
 *     space, optionally orthogonalized against an identity vector, and mapped
 *     through exp_0 on the same codec shell for generation conditioning.
 *
 * Every tunable (capacity, hop, class counts, feature dimensions, learning
 * rate, L2, epochs, seed) lives in WuBuSpeechDuplexCfg.
 */
#ifndef WUBU_SPEECH_DUPLEX_H
#define WUBU_SPEECH_DUPLEX_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "wubu_nemo_speech.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Structural capacities (bounds, never tuning hyperparameters). */
#define WUBU_SPEECH_DUPLEX_MAX_CLASSES       16u
#define WUBU_SPEECH_DUPLEX_MAX_FEATURE_DIM   1024u
#define WUBU_SPEECH_DUPLEX_MAX_HISTOGRAM_BINS 256u
#define WUBU_SPEECH_DUPLEX_MAX_TOKENS        8u
#define WUBU_SPEECH_DUPLEX_TURN_CLASSES      4u
#define WUBU_SPEECH_DUPLEX_FEATURE_SUMMARY   3u

/* Negative status codes disjoint from WuBuSpeech. */
#define WUBU_SPEECH_DUPLEX_OK       0
#define WUBU_SPEECH_DUPLEX_EINVAL   (-1)
#define WUBU_SPEECH_DUPLEX_ENOMEM   (-2)
#define WUBU_SPEECH_DUPLEX_ENAN     (-3)
#define WUBU_SPEECH_DUPLEX_EORDER   (-4)
#define WUBU_SPEECH_DUPLEX_EBOUND   (-5)

typedef struct {
    uint32_t capacity;         /* timeline ring entries                        */
    double   hop_ms;           /* hop size in milliseconds                     */
    uint32_t turn_classes;     /* semantic turn classes (must be 4)            */
    uint32_t classes;          /* emotion/prosody softmax classes              */
    uint32_t feature_dim;      /* emotion feature vector dimension             */
    uint32_t histogram_bins;   /* token histogram bins in the feature prefix   */
    double   learning_rate;    /* SGD step size                                */
    double   l2;               /* weight decay applied by SGD                  */
    uint32_t epochs;           /* SGD passes over the training set             */
    uint64_t seed;             /* deterministic init/train seed                */
    double   init_scale;       /* weight init uniform magnitude                */
    double   condition_scale;  /* tangent norm used for exp_0 conditioning     */
    double   eps;              /* numerical guard (> 0, < 1)                   */
    uint32_t max_tokens;       /* max acoustic tokens per timeline entry       */
    double   turn_energy_threshold; /* speech score threshold for turn classes */
    double   pause_ms;         /* pause window for hesitation/added input      */
    double   backchannel_max_ms; /* max duration of a quiet backchannel frame  */
} WuBuSpeechDuplexCfg;

typedef enum {
    WUBU_SPEECH_CHANNEL_LISTEN = 0,
    WUBU_SPEECH_CHANNEL_SPEAK  = 1
} WuBuSpeechChannel;

typedef enum {
    WUBU_SPEECH_TURN_NONE         = 0,
    WUBU_SPEECH_TURN_HESITATION   = 1,
    WUBU_SPEECH_TURN_BACKCHANNEL  = 2,
    WUBU_SPEECH_TURN_ADDED_INPUT  = 3,
    WUBU_SPEECH_TURN_INTERRUPTION = 4
} WuBuSpeechTurnClass;

/* ------------------------------------------------------------------------- */
/* Two-channel streaming timeline                                            */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint64_t   seq;            /* assigned by the timeline                     */
    uint64_t   hop_index;      /* floor(timestamp_ms / hop_ms)                 */
    double     timestamp_ms;   /* entry start time in milliseconds             */
    double     duration_ms;    /* entry duration in milliseconds               */
    uint8_t    channel;        /* WuBuSpeechChannel                            */
    uint8_t    turn_class;     /* WuBuSpeechTurnClass                          */
    bool       barge_in;       /* listen interruption during active speak      */
    bool       speech;         /* speech activity flag                         */
    double     energy;         /* frame energy                                 */
    uint32_t   token_count;
    uint32_t   tokens[WUBU_SPEECH_DUPLEX_MAX_TOKENS];
} WuBuSpeechTimelineEntry;

typedef struct {
    WuBuSpeechDuplexCfg cfg;
    WuBuSpeechTimelineEntry *ring;
    uint32_t head;
    uint32_t count;
    uint64_t next_seq;
    uint64_t last_seq;
    double   last_timestamp_ms;
    bool     has_last;
    double   channel_start_ms[2];
    double   channel_end_ms[2];
    bool     channel_active[2];
    bool     channel_overlap[2];
    double   overlap_ms;
    uint32_t overlap_events;
    uint32_t barge_in_events;
    uint64_t dropped_events;
} WuBuSpeechTimeline;

void wubu_speech_duplex_default_cfg(WuBuSpeechDuplexCfg *cfg);
int  wubu_speech_duplex_cfg_validate(const WuBuSpeechDuplexCfg *cfg);

int  wubu_speech_timeline_init(WuBuSpeechTimeline *timeline,
                               const WuBuSpeechDuplexCfg *cfg);
void wubu_speech_timeline_destroy(WuBuSpeechTimeline *timeline);
int  wubu_speech_timeline_reset(WuBuSpeechTimeline *timeline);
int  wubu_speech_timeline_record(WuBuSpeechTimeline *timeline,
                                 const WuBuSpeechTimelineEntry *entry,
                                 WuBuSpeechTimelineEntry *stored_out);
uint32_t wubu_speech_timeline_count(const WuBuSpeechTimeline *timeline);
uint32_t wubu_speech_timeline_capacity(const WuBuSpeechTimeline *timeline);
int  wubu_speech_timeline_get(const WuBuSpeechTimeline *timeline,
                              uint32_t index,
                              WuBuSpeechTimelineEntry *out);
int  wubu_speech_timeline_latest(const WuBuSpeechTimeline *timeline,
                                 WuBuSpeechTimelineEntry *out);
uint32_t wubu_speech_timeline_channel_count(const WuBuSpeechTimeline *timeline,
                                            WuBuSpeechChannel channel);
uint32_t wubu_speech_timeline_class_count(const WuBuSpeechTimeline *timeline,
                                          WuBuSpeechTurnClass turn_class);
double   wubu_speech_timeline_overlap_ms(const WuBuSpeechTimeline *timeline);
uint32_t wubu_speech_timeline_overlap_events(const WuBuSpeechTimeline *timeline);
uint32_t wubu_speech_timeline_barge_in_events(const WuBuSpeechTimeline *timeline);

/* ------------------------------------------------------------------------- */
/* Streaming feature accumulator                                             */
/* ------------------------------------------------------------------------- */

/*
 * Feature vector layout (length cfg.feature_dim, validated to be at least
 * histogram_bins + WUBU_SPEECH_DUPLEX_FEATURE_SUMMARY):
 *   [0, histogram_bins)          normalized acoustic-token histogram
 *   [histogram_bins]             current frame energy
 *   [histogram_bins + 1]         speech indicator (0 or 1)
 *   [histogram_bins + 2]         energy delta versus the previous frame
 *   [histogram_bins + 3, dim)    zero padding
 */
typedef struct {
    WuBuSpeechDuplexCfg cfg;
    double   *counts;          /* histogram_bins raw token counts              */
    uint64_t token_total;
    uint64_t frames;
    uint64_t speech_frames;
    double   last_energy;
    double   last_delta;
    bool     last_speech;
    bool     has_last;
} WuBuSpeechFeatureAcc;

int  wubu_speech_feature_acc_init(WuBuSpeechFeatureAcc *acc,
                                  const WuBuSpeechDuplexCfg *cfg);
void wubu_speech_feature_acc_destroy(WuBuSpeechFeatureAcc *acc);
int  wubu_speech_feature_acc_reset(WuBuSpeechFeatureAcc *acc);
int  wubu_speech_feature_acc_push(WuBuSpeechFeatureAcc *acc,
                                  const WuBuSpeechFrameInfo *info,
                                  double *features_out);
int  wubu_speech_feature_acc_histogram(const WuBuSpeechFeatureAcc *acc,
                                       double *out, uint32_t cap);

/* ------------------------------------------------------------------------- */
/* Learned emotion/prosody direction model                                   */
/* ------------------------------------------------------------------------- */

typedef struct {
    double   accuracy;
    double   macro_f1;
    double   uar;
    uint32_t samples;
} WuBuSpeechEmotionMetrics;

typedef struct {
    WuBuSpeechDuplexCfg cfg;
    double   *weights;         /* [classes * feature_dim]                      */
    double   *bias;            /* [classes]                                    */
    double   *directions;      /* [classes * feature_dim], orthonormalized     */
    double   *identity;        /* [feature_dim], unit identity vector or zero  */
    uint32_t classes;
    uint32_t feature_dim;
    uint64_t steps;
    bool     orthonormalized;
    bool     has_identity;
} WuBuSpeechEmotionModel;

int  wubu_speech_emotion_init(WuBuSpeechEmotionModel *model,
                              const WuBuSpeechDuplexCfg *cfg);
void wubu_speech_emotion_destroy(WuBuSpeechEmotionModel *model);
int  wubu_speech_emotion_train(WuBuSpeechEmotionModel *model,
                               const double *features,
                               const uint32_t *labels,
                               uint32_t samples);
int  wubu_speech_emotion_orthonormalize(WuBuSpeechEmotionModel *model,
                                        const double *identity);
int  wubu_speech_emotion_predict(const WuBuSpeechEmotionModel *model,
                                 const double *features,
                                 uint32_t *class_out,
                                 double *probs_out);
int  wubu_speech_emotion_evaluate(const WuBuSpeechEmotionModel *model,
                                  const double *features,
                                  const uint32_t *labels,
                                  uint32_t samples,
                                  WuBuSpeechEmotionMetrics *metrics_out);
int  wubu_speech_emotion_condition(const WuBuSpeechEmotionModel *model,
                                   const WuBuSpeechCfg *speech_cfg,
                                   uint32_t class_id,
                                   double *ball_out);
const double *wubu_speech_emotion_direction(const WuBuSpeechEmotionModel *model,
                                            uint32_t class_id);
const double *wubu_speech_emotion_weights(const WuBuSpeechEmotionModel *model,
                                          uint32_t class_id);

/* ------------------------------------------------------------------------- */
/* End-to-end duplex session: PCM -> acoustic tokens -> timeline + emotion    */
/* ------------------------------------------------------------------------- */

typedef struct {
    WuBuSpeechDuplexCfg duplex;
    WuBuSpeechCfg speech;
    WuBuSpeechTimeline timeline;
    WuBuSpeechFeatureAcc features;
    WuBuSpeechEmotionModel emotion;
    WuBuSpeechStream stream_in;
    WuBuSpeechStream stream_out;
    bool     stream_in_ready;
    bool     stream_out_ready;
    double  *mel_mean;
    uint64_t mel_frames;
    double   timeline_ms;
    uint64_t listen_frames;
    uint64_t speak_frames;
    uint32_t last_turn_class;
    uint32_t last_emotion_class;
    double   last_emotion_prob;
    uint32_t prev_listen_class;
    double   prev_listen_energy;
    double   prev_listen_end_ms;
    bool     prev_listen_speech;
    bool     has_prev_listen;
} WuBuSpeechDuplexSession;

int  wubu_speech_duplex_session_init(WuBuSpeechDuplexSession *session,
                                     const WuBuSpeechDuplexCfg *duplex,
                                     const WuBuSpeechCfg *speech);
void wubu_speech_duplex_session_destroy(WuBuSpeechDuplexSession *session);
int  wubu_speech_duplex_session_reset(WuBuSpeechDuplexSession *session);
int  wubu_speech_duplex_session_push_hop(WuBuSpeechDuplexSession *session,
                                         const double *listen_samples,
                                         const double *speak_samples,
                                         uint32_t hop_samples,
                                         WuBuSpeechTurnClass listen_turn,
                                         WuBuSpeechTimelineEntry *listen_entry,
                                         WuBuSpeechTimelineEntry *speak_entry);
int  wubu_speech_duplex_session_features(
    const WuBuSpeechDuplexSession *session, double *out, uint32_t cap);
int  wubu_speech_duplex_session_predict_emotion(
    WuBuSpeechDuplexSession *session, uint32_t *class_out,
    double *probs_out);
int  wubu_speech_duplex_session_train_emotion(
    WuBuSpeechDuplexSession *session, const double *features,
    const uint32_t *labels, uint32_t samples);
int  wubu_speech_duplex_session_condition_voice(
    const WuBuSpeechDuplexSession *session, uint32_t class_id,
    double *ball_out, uint32_t cap);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_SPEECH_DUPLEX_H */
