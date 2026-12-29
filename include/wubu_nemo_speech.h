/*
 * wubu_nemo_speech.h -- Hyperbolic acoustic front-end and full-duplex
 * voice-agent ball for WuBu (pure C11 SLERM of NVIDIA NeMo Speech and
 * labs-Voice-Agent).
 *
 * The module implements:
 *   - streaming sqrt-Hann frame windowing with configurable overlap,
 *   - a log-mel front-end and an orthonormal spectral (DCT-II) codec that is
 *     projected/unprojected through Poincare ball shells B_{c_i}^{d_i},
 *   - causal streaming VAD and a barge-in state machine, and
 *   - a full-duplex turn controller that turns acoustic tokens into safe
 *     wubuos tool turns through the trapped symbolic evaluator.
 *
 * Every geometry, codec, VAD, barge-in, tokenisation and turn-controller knob
 * is supplied through WuBuSpeechCfg; no global state or versioned identifiers
 * are introduced.
 */
#ifndef WUBU_NEMO_SPEECH_H
#define WUBU_NEMO_SPEECH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "wubu_os.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Structural capacities (buffer bounds, never tuning hyperparameters). */
#define WUBU_SPEECH_MAX_SHELLS           8u
#define WUBU_SPEECH_MAX_MEL_BINS         128u
#define WUBU_SPEECH_MAX_ACOUSTIC_TOKENS  64u
#define WUBU_SPEECH_MAX_TOOL_EXPR        512u
#define WUBU_SPEECH_MAX_FRAME_LEN        2048u

/* Negative status codes disjoint from WuBuOS. */
#define WUBU_SPEECH_OK        0
#define WUBU_SPEECH_EINVAL    (-1)
#define WUBU_SPEECH_ENOMEM    (-2)
#define WUBU_SPEECH_ENAN      (-3)
#define WUBU_SPEECH_EBOUND    (-4)
#define WUBU_SPEECH_ESTALL    (-5)
#define WUBU_SPEECH_ELOWSNR   (-6)

typedef struct {
    uint32_t sample_rate;
    uint32_t frame_len;
    uint32_t hop_len;
    uint32_t mel_bins;
    double   mel_fmin;
    double   mel_fmax;
    double   mel_scale;
    double   mel_warp;
    double   log_floor;

    uint32_t shell_count;
    uint32_t codec_shell;
    uint32_t codec_bits;
    double   shell_curvature[WUBU_SPEECH_MAX_SHELLS];
    uint32_t shell_dim[WUBU_SPEECH_MAX_SHELLS];
    double   max_bn2;
    double   codec_target_radius;
    double   eps;

    double   min_snr_db;

    double   vad_energy_floor;
    double   vad_threshold;
    double   vad_adapt_rate;
    uint32_t vad_attack_frames;
    uint32_t vad_hangover_frames;

    double   barge_in_threshold;
    uint32_t barge_in_confirm_frames;
    uint32_t barge_in_timeout_frames;
    bool     barge_in_enabled;

    uint32_t token_levels;
    uint32_t token_count;
    double   token_low_energy;
    double   token_high_energy;

    uint32_t max_turns;
    uint32_t tool_max_depth;
    size_t   tool_max_expr_len;
    bool     auto_commit;

    double   max_rtf;
    uint64_t seed;
} WuBuSpeechCfg;

typedef struct {
    uint64_t index;
    double   energy;
    double   noise_floor;
    double   speech_score;
    bool     speech;
    double   frame_gain;
    double   max_bn2;
    uint32_t acoustic_tokens[WUBU_SPEECH_MAX_ACOUSTIC_TOKENS];
    uint32_t token_count;
} WuBuSpeechFrameInfo;

typedef struct {
    WuBuSpeechCfg cfg;

    uint32_t fft_len;
    double  *window_analysis;
    double  *window_synthesis;
    double  *window_hann;
    double  *alpha;
    double  *dct_cos;
    double  *dct_sin;
    double  *mel_filter;
    double  *input;
    uint32_t input_fill;
    uint32_t discard_remaining;
    double  *ola;
    double  *frame_scratch;
    double  *dct_scratch;
    double  *dct_work;
    double  *fft_re;
    double  *fft_im;
    double  *power;
    double  *log_mel;
    double  *tangent;
    double  *ball;
    double  *shell_tangent;
    double  *shell_ball;

    double   noise_floor;
    uint32_t vad_state;
    uint32_t vad_counter;
    uint64_t frames;
    uint64_t samples_in;
    uint64_t samples_out;
    double   max_bn2;
    double   process_seconds;
    bool     ready;
} WuBuSpeechStream;

typedef enum {
    WUBU_VOICE_STATE_IDLE = 0,
    WUBU_VOICE_STATE_LISTENING = 1,
    WUBU_VOICE_STATE_USER_SPEAKING = 2,
    WUBU_VOICE_STATE_AGENT_SPEAKING = 3,
    WUBU_VOICE_STATE_INTERRUPTED = 4
} WuBuVoiceState;

typedef enum {
    WUBU_SPEECH_EVENT_NONE = 0,
    WUBU_SPEECH_EVENT_SPEECH_START = 1,
    WUBU_SPEECH_EVENT_SPEECH_END = 2,
    WUBU_SPEECH_EVENT_AGENT_START = 3,
    WUBU_SPEECH_EVENT_AGENT_END = 4,
    WUBU_SPEECH_EVENT_BARGE_IN = 5,
    WUBU_SPEECH_EVENT_TOOL_TURN = 6
} WuBuSpeechEvent;

typedef struct {
    WuBuSpeechCfg speech;
    WuBuOSConfig  os;
    WuBuVoiceState state;
    bool     agent_speaking;
    bool     user_speaking;
    bool     barge_in_pending;
    bool     stalled;
    uint32_t barge_in_frames;
    uint32_t barge_in_events;
    uint32_t stall_events;
    uint32_t turn_index;
    uint32_t tool_turns_submitted;
    uint32_t tool_turns_accepted;
    uint32_t tool_turns_rejected;
    uint32_t token_count;
    uint32_t tokens[WUBU_SPEECH_MAX_ACOUSTIC_TOKENS];
    int64_t  last_tool_value;
    char     last_tool_expr[WUBU_SPEECH_MAX_TOOL_EXPR];
} WuBuVoiceTurn;

void wubu_speech_default_cfg(WuBuSpeechCfg *cfg);
int  wubu_speech_cfg_validate(const WuBuSpeechCfg *cfg);

/* Poincare ball shell operations. */
int    wubu_speech_exp0(const WuBuSpeechCfg *cfg, uint32_t shell,
                        const double *tangent, double *ball);
int    wubu_speech_log0(const WuBuSpeechCfg *cfg, uint32_t shell,
                        const double *ball, double *tangent);
double wubu_speech_bn2(const WuBuSpeechCfg *cfg, uint32_t shell,
                       const double *ball);
double wubu_speech_geodesic_distance(const WuBuSpeechCfg *cfg, uint32_t shell,
                                     const double *left, const double *right);

/* Smooth codec objective + analytic gradient for finite-difference checks. */
double wubu_speech_ball_objective(const WuBuSpeechCfg *cfg, uint32_t shell,
                                  const double *tangent, const double *target);
int    wubu_speech_ball_objective_grad(const WuBuSpeechCfg *cfg, uint32_t shell,
                                       const double *tangent,
                                       const double *target, double *grad);
double wubu_speech_fd_gradient_error(const WuBuSpeechCfg *cfg, uint32_t shell,
                                     const double *tangent,
                                     const double *target, double fd_eps);

/* Orthonormal frame DCT-II / DCT-III (FFT-backed O(N log N)), exposed for
 * numerical parity and complexity regression tests. */
int wubu_speech_dct_forward(WuBuSpeechStream *stream,
                            const double *input, double *output);
int wubu_speech_dct_inverse(WuBuSpeechStream *stream,
                            const double *input, double *output);

/* Streaming front-end / codec. */
int  wubu_speech_stream_init(WuBuSpeechStream *stream,
                             const WuBuSpeechCfg *cfg);
void wubu_speech_stream_destroy(WuBuSpeechStream *stream);
int  wubu_speech_stream_reset(WuBuSpeechStream *stream);
int  wubu_speech_stream_feed(WuBuSpeechStream *stream,
                             const double *samples, uint32_t count,
                             double *reconstructed, uint32_t out_cap,
                             uint32_t *out_count,
                             WuBuSpeechFrameInfo *last_info);
int  wubu_speech_stream_flush(WuBuSpeechStream *stream,
                              double *reconstructed, uint32_t out_cap,
                              uint32_t *out_count,
                              WuBuSpeechFrameInfo *last_info);

/* Reconstruction quality and planted-failure validation. */
double wubu_speech_snr_db(const double *reference,
                          const double *reconstruction, uint32_t count);
int    wubu_speech_snr_ok(const WuBuSpeechCfg *cfg, const double *reference,
                          const double *reconstruction, uint32_t count);

/* Full-duplex voice-agent turn controller. */
int  wubu_voice_turn_init(WuBuVoiceTurn *turn, const WuBuSpeechCfg *speech,
                          const WuBuOSConfig *os_cfg);
int  wubu_voice_turn_agent_start(WuBuVoiceTurn *turn,
                                 WuBuSpeechEvent *event_out);
int  wubu_voice_turn_agent_stop(WuBuVoiceTurn *turn,
                                WuBuSpeechEvent *event_out);
int  wubu_voice_turn_on_frame(WuBuVoiceTurn *turn,
                              const WuBuSpeechFrameInfo *info,
                              WuBuSpeechEvent *event_out);
int  wubu_voice_turn_build_expr(const WuBuVoiceTurn *turn,
                                char *expr, size_t cap);
int  wubu_voice_turn_commit(WuBuVoiceTurn *turn, int64_t *value_out);
int  wubu_voice_turn_stall_check(const WuBuVoiceTurn *turn);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_NEMO_SPEECH_H */
