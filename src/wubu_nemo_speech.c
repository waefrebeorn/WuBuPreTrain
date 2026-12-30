/*
 * wubu_nemo_speech.c -- Hyperbolic acoustic front-end and full-duplex
 * voice-agent ball for WuBu.
 *
 * Depends on libc, libm and the WuBuOS trapped tool evaluator. Every tunable
 * value comes from WuBuSpeechCfg; no manifold constants or mutable globals are
 * compiled into the module.
 */
#include "wubu_nemo_speech.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ------------------------------------------------------------------------- */
/* Small numeric helpers                                                     */
/* ------------------------------------------------------------------------- */

static double speech_pi(void)
{
    return acos(-1.0);
}

static int speech_all_finite(const double *values, uint32_t count)
{
    if (!values && count > 0u) return 0;
    for (uint32_t index = 0u; index < count; index++) {
        if (!isfinite(values[index])) return 0;
    }
    return 1;
}

static double speech_norm(const double *values, uint32_t count)
{
    double sum = 0.0;
    for (uint32_t index = 0u; index < count; index++) {
        sum += values[index] * values[index];
    }
    return sqrt(sum);
}

static double speech_clamp(double value, double low, double high)
{
    if (!(value >= low)) return low;
    if (value > high) return high;
    return value;
}

static double speech_now_seconds(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double *speech_alloc(size_t count)
{
    if (count == 0u || count > (SIZE_MAX / sizeof(double))) return NULL;
    return (double *)calloc(count, sizeof(double));
}

/* ------------------------------------------------------------------------- */
/* Configuration                                                             */
/* ------------------------------------------------------------------------- */

void wubu_speech_default_cfg(WuBuSpeechCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->sample_rate = 16000u;
    cfg->frame_len = 256u;
    cfg->hop_len = 128u;
    cfg->mel_bins = 40u;
    cfg->mel_fmin = 20.0;
    cfg->mel_fmax = 7600.0;
    cfg->mel_scale = 2595.0;
    cfg->mel_warp = 700.0;
    cfg->log_floor = 1e-8;

    cfg->shell_count = 3u;
    cfg->codec_shell = 0u;
    cfg->codec_bits = 8u;
    cfg->shell_curvature[0] = 1.0;
    cfg->shell_curvature[1] = 0.5;
    cfg->shell_curvature[2] = 0.25;
    cfg->shell_dim[0] = cfg->frame_len;
    cfg->shell_dim[1] = cfg->frame_len / 2u;
    cfg->shell_dim[2] = cfg->frame_len / 4u;
    cfg->max_bn2 = 0.85;
    cfg->codec_target_radius = 0.9;
    cfg->eps = 1e-12;

    cfg->min_snr_db = 30.0;

    cfg->vad_energy_floor = 1e-5;
    cfg->vad_threshold = 4.0;
    cfg->vad_adapt_rate = 0.05;
    cfg->vad_attack_frames = 2u;
    cfg->vad_hangover_frames = 3u;

    cfg->barge_in_threshold = 3.0;
    cfg->barge_in_confirm_frames = 2u;
    cfg->barge_in_timeout_frames = 6u;
    cfg->barge_in_enabled = true;

    cfg->token_levels = 16u;
    cfg->token_count = 8u;
    cfg->token_low_energy = -8.0;
    cfg->token_high_energy = 2.0;

    cfg->max_turns = 32u;
    cfg->tool_max_depth = 8u;
    cfg->tool_max_expr_len = 256u;
    cfg->auto_commit = false;

    cfg->max_rtf = 0.10;
    cfg->seed = 42u;
}

int wubu_speech_cfg_validate(const WuBuSpeechCfg *cfg)
{
    if (!cfg) return WUBU_SPEECH_EINVAL;
    if (cfg->sample_rate == 0u) return WUBU_SPEECH_EINVAL;
    if (cfg->frame_len < 16u || cfg->frame_len > WUBU_SPEECH_MAX_FRAME_LEN)
        return WUBU_SPEECH_EINVAL;
    if ((cfg->frame_len & (cfg->frame_len - 1u)) != 0u)
        return WUBU_SPEECH_EINVAL;
    if (cfg->hop_len == 0u || cfg->hop_len >= cfg->frame_len)
        return WUBU_SPEECH_EINVAL;
    if (cfg->frame_len % cfg->hop_len != 0u) return WUBU_SPEECH_EINVAL;
    if (cfg->mel_bins < 2u || cfg->mel_bins > WUBU_SPEECH_MAX_MEL_BINS)
        return WUBU_SPEECH_EINVAL;
    if (!(cfg->mel_fmin >= 0.0) ||
        !(cfg->mel_fmax > cfg->mel_fmin) ||
        cfg->mel_fmax > (double)cfg->sample_rate * 0.5 + 1e-9)
        return WUBU_SPEECH_EINVAL;
    if (!(cfg->mel_scale > 0.0) || !(cfg->mel_warp > 0.0) ||
        !(cfg->log_floor > 0.0))
        return WUBU_SPEECH_EINVAL;

    if (cfg->shell_count == 0u || cfg->shell_count > WUBU_SPEECH_MAX_SHELLS)
        return WUBU_SPEECH_EINVAL;
    if (cfg->codec_shell >= cfg->shell_count) return WUBU_SPEECH_EINVAL;
    for (uint32_t shell = 0u; shell < cfg->shell_count; shell++) {
        if (!(cfg->shell_curvature[shell] > 0.0) ||
            !isfinite(cfg->shell_curvature[shell]))
            return WUBU_SPEECH_EINVAL;
        if (cfg->shell_dim[shell] == 0u ||
            cfg->shell_dim[shell] > cfg->frame_len)
            return WUBU_SPEECH_EINVAL;
    }
    if (cfg->shell_dim[cfg->codec_shell] != cfg->frame_len)
        return WUBU_SPEECH_EINVAL;
    if (!(cfg->max_bn2 > 0.0) || !(cfg->max_bn2 < 1.0))
        return WUBU_SPEECH_EINVAL;
    if (!(cfg->codec_target_radius > 0.0) ||
        cfg->codec_target_radius > 1.0)
        return WUBU_SPEECH_EINVAL;
    if (cfg->codec_bits < 2u || cfg->codec_bits > 16u)
        return WUBU_SPEECH_EINVAL;
    if (!(cfg->eps > 0.0) || !(cfg->eps < 1.0)) return WUBU_SPEECH_EINVAL;
    if (!isfinite(cfg->min_snr_db)) return WUBU_SPEECH_EINVAL;

    if (!(cfg->vad_energy_floor > 0.0)) return WUBU_SPEECH_EINVAL;
    if (!(cfg->vad_threshold > 1.0)) return WUBU_SPEECH_EINVAL;
    if (!(cfg->vad_adapt_rate > 0.0) || cfg->vad_adapt_rate > 1.0)
        return WUBU_SPEECH_EINVAL;
    if (cfg->vad_attack_frames == 0u) return WUBU_SPEECH_EINVAL;

    if (!(cfg->barge_in_threshold > 0.0)) return WUBU_SPEECH_EINVAL;
    if (cfg->barge_in_confirm_frames == 0u) return WUBU_SPEECH_EINVAL;
    if (cfg->barge_in_timeout_frames == 0u) return WUBU_SPEECH_EINVAL;

    if (cfg->token_levels < 2u) return WUBU_SPEECH_EINVAL;
    if (cfg->token_count == 0u ||
        cfg->token_count > WUBU_SPEECH_MAX_ACOUSTIC_TOKENS ||
        cfg->token_count > cfg->mel_bins)
        return WUBU_SPEECH_EINVAL;
    if (!(cfg->token_high_energy > cfg->token_low_energy))
        return WUBU_SPEECH_EINVAL;

    if (cfg->max_turns == 0u) return WUBU_SPEECH_EINVAL;
    if (cfg->tool_max_depth == 0u) return WUBU_SPEECH_EINVAL;
    if (cfg->tool_max_expr_len < 16u ||
        cfg->tool_max_expr_len > WUBU_SPEECH_MAX_TOOL_EXPR)
        return WUBU_SPEECH_EINVAL;
    if (!(cfg->max_rtf > 0.0)) return WUBU_SPEECH_EINVAL;
    return WUBU_SPEECH_OK;
}

/* ------------------------------------------------------------------------- */
/* Poincare ball shell operations                                            */
/* ------------------------------------------------------------------------- */

int wubu_speech_exp0(const WuBuSpeechCfg *cfg, uint32_t shell,
                     const double *tangent, double *ball)
{
    if (!cfg || !tangent || !ball || shell >= cfg->shell_count)
        return WUBU_SPEECH_EINVAL;
    uint32_t dim = cfg->shell_dim[shell];
    double curvature = cfg->shell_curvature[shell];
    if (dim == 0u || !(curvature > 0.0)) return WUBU_SPEECH_EINVAL;
    if (!speech_all_finite(tangent, dim)) return WUBU_SPEECH_ENAN;

    double norm = speech_norm(tangent, dim);
    double root = sqrt(curvature);
    double scale = 1.0;
    if (norm > cfg->eps) {
        scale = tanh(root * norm) / (root * norm);
    }
    for (uint32_t index = 0u; index < dim; index++) {
        ball[index] = scale * tangent[index];
    }
    return WUBU_SPEECH_OK;
}

int wubu_speech_log0(const WuBuSpeechCfg *cfg, uint32_t shell,
                     const double *ball, double *tangent)
{
    if (!cfg || !ball || !tangent || shell >= cfg->shell_count)
        return WUBU_SPEECH_EINVAL;
    uint32_t dim = cfg->shell_dim[shell];
    double curvature = cfg->shell_curvature[shell];
    if (dim == 0u || !(curvature > 0.0)) return WUBU_SPEECH_EINVAL;
    if (!speech_all_finite(ball, dim)) return WUBU_SPEECH_ENAN;

    double norm = speech_norm(ball, dim);
    double root = sqrt(curvature);
    double u = root * norm;
    if (!(u < 1.0)) return WUBU_SPEECH_EINVAL;
    double scale = 1.0;
    if (norm > cfg->eps) {
        scale = atanh(u) / (root * norm);
    }
    for (uint32_t index = 0u; index < dim; index++) {
        tangent[index] = scale * ball[index];
    }
    return WUBU_SPEECH_OK;
}

double wubu_speech_bn2(const WuBuSpeechCfg *cfg, uint32_t shell,
                       const double *ball)
{
    if (!cfg || !ball || shell >= cfg->shell_count) return NAN;
    uint32_t dim = cfg->shell_dim[shell];
    double norm2 = 0.0;
    for (uint32_t index = 0u; index < dim; index++) {
        if (!isfinite(ball[index])) return NAN;
        norm2 += ball[index] * ball[index];
    }
    return cfg->shell_curvature[shell] * norm2;
}

double wubu_speech_geodesic_distance(const WuBuSpeechCfg *cfg, uint32_t shell,
                                     const double *left, const double *right)
{
    if (!cfg || !left || !right || shell >= cfg->shell_count) return NAN;
    uint32_t dim = cfg->shell_dim[shell];
    double curvature = cfg->shell_curvature[shell];
    if (!(curvature > 0.0)) return NAN;

    double norm_left2 = 0.0;
    double norm_right2 = 0.0;
    double diff2 = 0.0;
    for (uint32_t index = 0u; index < dim; index++) {
        if (!isfinite(left[index]) || !isfinite(right[index])) return NAN;
        norm_left2 += left[index] * left[index];
        norm_right2 += right[index] * right[index];
        double delta = left[index] - right[index];
        diff2 += delta * delta;
    }
    double denom = (1.0 - curvature * norm_left2) *
                   (1.0 - curvature * norm_right2);
    if (!(denom > 0.0)) return NAN;
    double arg = 1.0 + 2.0 * curvature * diff2 / denom;
    if (arg < 1.0) arg = 1.0;
    double root = sqrt(curvature);
    return log(arg + sqrt(arg * arg - 1.0)) / root;
}

/* ------------------------------------------------------------------------- */
/* Smooth objective and analytic gradient on the ball tangent chart          */
/* ------------------------------------------------------------------------- */

static double speech_dscale_dr(double root, double radius)
{
    double u = root * radius;
    if (u < 1e-4) {
        double s2 = root * root;
        double r2 = radius * radius;
        return (-2.0 / 3.0) * s2 * radius
             + (8.0 / 15.0) * s2 * s2 * radius * r2
             - (34.0 / 105.0) * s2 * s2 * s2 * radius * r2 * r2;
    }
    double t = tanh(u);
    double sech2 = 1.0 - t * t;
    return root * (u * sech2 - t) / (u * u);
}

double wubu_speech_ball_objective(const WuBuSpeechCfg *cfg, uint32_t shell,
                                  const double *tangent, const double *target)
{
    if (!cfg || !tangent || !target || shell >= cfg->shell_count) return NAN;
    uint32_t dim = cfg->shell_dim[shell];
    double curvature = cfg->shell_curvature[shell];
    if (!(curvature > 0.0)) return NAN;
    if (!speech_all_finite(tangent, dim) || !speech_all_finite(target, dim))
        return NAN;

    double radius = speech_norm(tangent, dim);
    double root = sqrt(curvature);
    double scale = 1.0;
    if (radius > cfg->eps) {
        scale = tanh(root * radius) / (root * radius);
    }
    double loss = 0.0;
    for (uint32_t index = 0u; index < dim; index++) {
        double delta = scale * tangent[index] - target[index];
        loss += delta * delta;
    }
    return 0.5 * loss;
}

int wubu_speech_ball_objective_grad(const WuBuSpeechCfg *cfg, uint32_t shell,
                                    const double *tangent,
                                    const double *target, double *grad)
{
    if (!cfg || !tangent || !target || !grad || shell >= cfg->shell_count)
        return WUBU_SPEECH_EINVAL;
    uint32_t dim = cfg->shell_dim[shell];
    double curvature = cfg->shell_curvature[shell];
    if (!(curvature > 0.0)) return WUBU_SPEECH_EINVAL;
    if (!speech_all_finite(tangent, dim) || !speech_all_finite(target, dim))
        return WUBU_SPEECH_ENAN;

    double radius = speech_norm(tangent, dim);
    double root = sqrt(curvature);
    double scale = 1.0;
    double dscale = 0.0;
    if (radius > cfg->eps) {
        scale = tanh(root * radius) / (root * radius);
        dscale = speech_dscale_dr(root, radius);
    }
    double dot = 0.0;
    for (uint32_t index = 0u; index < dim; index++) {
        dot += (scale * tangent[index] - target[index]) * tangent[index];
    }
    double radial = (radius > cfg->eps) ? dscale * dot / radius : 0.0;
    for (uint32_t index = 0u; index < dim; index++) {
        grad[index] = scale * (scale * tangent[index] - target[index])
                    + radial * tangent[index];
    }
    return WUBU_SPEECH_OK;
}

double wubu_speech_fd_gradient_error(const WuBuSpeechCfg *cfg, uint32_t shell,
                                     const double *tangent,
                                     const double *target, double fd_eps)
{
    if (!cfg || !tangent || !target || shell >= cfg->shell_count ||
        !(fd_eps > 0.0))
        return INFINITY;
    uint32_t dim = cfg->shell_dim[shell];
    if (dim > WUBU_SPEECH_MAX_FRAME_LEN) return INFINITY;

    double grad[WUBU_SPEECH_MAX_FRAME_LEN];
    double probe[WUBU_SPEECH_MAX_FRAME_LEN];
    if (wubu_speech_ball_objective_grad(cfg, shell, tangent, target, grad) !=
        WUBU_SPEECH_OK)
        return INFINITY;

    double max_error = 0.0;
    for (uint32_t index = 0u; index < dim; index++) {
        memcpy(probe, tangent, (size_t)dim * sizeof(double));
        probe[index] = tangent[index] + fd_eps;
        double plus = wubu_speech_ball_objective(cfg, shell, probe, target);
        probe[index] = tangent[index] - fd_eps;
        double minus = wubu_speech_ball_objective(cfg, shell, probe, target);
        if (!isfinite(plus) || !isfinite(minus)) return INFINITY;
        double fd = (plus - minus) / (2.0 * fd_eps);
        double error = fabs(fd - grad[index]);
        if (error > max_error) max_error = error;
    }
    return max_error;
}

/* ------------------------------------------------------------------------- */
/* Signal processing: FFT, DCT-II, mel filterbank, windowing                 */
/* ------------------------------------------------------------------------- */

static void speech_fft(double *re, double *im, uint32_t n)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1;
        for (; (j & bit) != 0u; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    double pi = speech_pi();
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        double angle = -2.0 * pi / (double)len;
        double wr = cos(angle);
        double wi = sin(angle);
        uint32_t half = len >> 1u;
        for (uint32_t start = 0u; start < n; start += len) {
            double cr = 1.0;
            double ci = 0.0;
            for (uint32_t j = 0u; j < half; j++) {
                double ur = re[start + j];
                double ui = im[start + j];
                double vr = re[start + j + half] * cr -
                            im[start + j + half] * ci;
                double vi = re[start + j + half] * ci +
                            im[start + j + half] * cr;
                re[start + j] = ur + vr;
                im[start + j] = ui + vi;
                re[start + j + half] = ur - vr;
                im[start + j + half] = ui - vi;
                double ncr = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = ncr;
            }
        }
    }
}

/* Fast orthonormal DCT-II via Makhoul's reduction to a 2N-point radix-2 FFT.
 * A naive N*N cosine table costs O(N^2) time and O(N^2) bytes per stream
 * (32 MB at the maximum supported frame_len), and makes the real-time factor
 * grow linearly with frame_len. The FFT path is O(N log N) time and O(N)
 * memory while producing the same coefficients to floating-point precision. */
static void speech_dct_core(WuBuSpeechStream *stream, const double *input,
                            double *output)
{
    uint32_t n = stream->cfg.frame_len;
    uint32_t two_n = 2u * n;
    double *re = stream->fft_re;
    double *im = stream->fft_im;
    for (uint32_t i = 0u; i < n; i++) {
        re[i] = input[i];
        im[i] = 0.0;
        re[n + i] = input[n - 1u - i];
        im[n + i] = 0.0;
    }
    speech_fft(re, im, two_n);
    for (uint32_t k = 0u; k < n; k++) {
        double cos_t = stream->dct_cos[k];
        double sin_t = stream->dct_sin[k];
        output[k] = 0.5 * (re[k] * cos_t + im[k] * sin_t);
    }
}

static void speech_dct_forward(WuBuSpeechStream *stream,
                               const double *input, double *output)
{
    uint32_t n = stream->cfg.frame_len;
    speech_dct_core(stream, input, output);
    for (uint32_t k = 0u; k < n; k++) output[k] *= stream->alpha[k];
}

static void speech_dct_inverse(WuBuSpeechStream *stream,
                               const double *input, double *output)
{
    uint32_t n = stream->cfg.frame_len;
    uint32_t two_n = 2u * n;
    double *re = stream->fft_re;
    double *im = stream->fft_im;
    for (uint32_t k = 0u; k < n; k++) {
        double a = stream->alpha[k] * input[k];
        re[k] = a * stream->dct_cos[k];
        im[k] = -a * stream->dct_sin[k];
    }
    for (uint32_t k = n; k < two_n; k++) {
        re[k] = 0.0;
        im[k] = 0.0;
    }
    speech_fft(re, im, two_n);
    for (uint32_t i = 0u; i < n; i++) output[i] = re[i];
}

int wubu_speech_dct_forward(WuBuSpeechStream *stream,
                            const double *input, double *output)
{
    if (!stream || !stream->ready || !input || !output)
        return WUBU_SPEECH_EINVAL;
    if (!speech_all_finite(input, stream->cfg.frame_len))
        return WUBU_SPEECH_ENAN;
    speech_dct_forward(stream, input, output);
    return WUBU_SPEECH_OK;
}

int wubu_speech_dct_inverse(WuBuSpeechStream *stream,
                            const double *input, double *output)
{
    if (!stream || !stream->ready || !input || !output)
        return WUBU_SPEECH_EINVAL;
    if (!speech_all_finite(input, stream->cfg.frame_len))
        return WUBU_SPEECH_ENAN;
    speech_dct_inverse(stream, input, output);
    return WUBU_SPEECH_OK;
}

static double speech_mel_from_hz(const WuBuSpeechCfg *cfg, double hz)
{
    return cfg->mel_scale * log10(1.0 + hz / cfg->mel_warp);
}

static double speech_hz_from_mel(const WuBuSpeechCfg *cfg, double mel)
{
    return cfg->mel_warp * (pow(10.0, mel / cfg->mel_scale) - 1.0);
}

static void speech_build_mel_filter(WuBuSpeechStream *stream)
{
    const WuBuSpeechCfg *cfg = &stream->cfg;
    uint32_t bins = stream->fft_len / 2u + 1u;
    double mel_low = speech_mel_from_hz(cfg, cfg->mel_fmin);
    double mel_high = speech_mel_from_hz(cfg, cfg->mel_fmax);
    double step = (mel_high - mel_low) / (double)(cfg->mel_bins + 1u);

    for (uint32_t band = 0u; band < cfg->mel_bins; band++) {
        double left_mel = mel_low + (double)band * step;
        double center_mel = left_mel + step;
        double right_mel = center_mel + step;
        double left_hz = speech_hz_from_mel(cfg, left_mel);
        double center_hz = speech_hz_from_mel(cfg, center_mel);
        double right_hz = speech_hz_from_mel(cfg, right_mel);
        double left_bin = left_hz * (double)stream->fft_len /
                          (double)cfg->sample_rate;
        double center_bin = center_hz * (double)stream->fft_len /
                            (double)cfg->sample_rate;
        double right_bin = right_hz * (double)stream->fft_len /
                           (double)cfg->sample_rate;

        double *row = stream->mel_filter + (size_t)band * (size_t)bins;
        double sum = 0.0;
        for (uint32_t bin = 0u; bin < bins; bin++) {
            double k = (double)bin;
            double weight = 0.0;
            if (k > left_bin && k <= center_bin) {
                double span = center_bin - left_bin;
                weight = span > 0.0 ? (k - left_bin) / span : 0.0;
            } else if (k > center_bin && k < right_bin) {
                double span = right_bin - center_bin;
                weight = span > 0.0 ? (right_bin - k) / span : 0.0;
            }
            row[bin] = weight;
            sum += weight;
        }
        if (sum > 0.0) {
            for (uint32_t bin = 0u; bin < bins; bin++) row[bin] /= sum;
        }
    }
}

/* ------------------------------------------------------------------------- */
/* Stream lifecycle                                                          */
/* ------------------------------------------------------------------------- */

static void speech_stream_release(WuBuSpeechStream *stream)
{
    if (!stream) return;
    free(stream->window_analysis);
    free(stream->window_synthesis);
    free(stream->window_hann);
    free(stream->alpha);
    free(stream->dct_cos);
    free(stream->dct_sin);
    free(stream->mel_filter);
    free(stream->input);
    free(stream->ola);
    free(stream->frame_scratch);
    free(stream->dct_scratch);
    free(stream->dct_work);
    free(stream->fft_re);
    free(stream->fft_im);
    free(stream->power);
    free(stream->log_mel);
    free(stream->tangent);
    free(stream->ball);
    free(stream->shell_tangent);
    free(stream->shell_ball);
    memset(stream, 0, sizeof(*stream));
}

int wubu_speech_stream_reset(WuBuSpeechStream *stream)
{
    if (!stream || !stream->ready) return WUBU_SPEECH_EINVAL;
    const WuBuSpeechCfg *cfg = &stream->cfg;
    memset(stream->input, 0, (size_t)cfg->frame_len * sizeof(double));
    memset(stream->ola, 0, (size_t)cfg->frame_len * sizeof(double));
    stream->input_fill = cfg->frame_len - cfg->hop_len;
    stream->discard_remaining = cfg->frame_len - cfg->hop_len;
    stream->noise_floor = cfg->vad_energy_floor;
    stream->vad_state = 0u;
    stream->vad_counter = 0u;
    stream->frames = 0u;
    stream->samples_in = 0u;
    stream->samples_out = 0u;
    stream->max_bn2 = 0.0;
    stream->process_seconds = 0.0;
    return WUBU_SPEECH_OK;
}

int wubu_speech_stream_init(WuBuSpeechStream *stream,
                            const WuBuSpeechCfg *cfg)
{
    if (!stream || !cfg) return WUBU_SPEECH_EINVAL;
    int valid = wubu_speech_cfg_validate(cfg);
    if (valid != WUBU_SPEECH_OK) return valid;

    memset(stream, 0, sizeof(*stream));
    stream->cfg = *cfg;
    stream->fft_len = cfg->frame_len;

    size_t frame_len = (size_t)cfg->frame_len;
    size_t bins = (size_t)stream->fft_len / 2u + 1u;
    stream->window_analysis = speech_alloc(frame_len);
    stream->window_synthesis = speech_alloc(frame_len);
    stream->window_hann = speech_alloc(frame_len);
    stream->alpha = speech_alloc(frame_len);
    stream->dct_cos = speech_alloc(frame_len);
    stream->dct_sin = speech_alloc(frame_len);
    stream->mel_filter = speech_alloc((size_t)cfg->mel_bins * bins);
    stream->input = speech_alloc(frame_len);
    stream->ola = speech_alloc(frame_len);
    stream->frame_scratch = speech_alloc(frame_len);
    stream->dct_scratch = speech_alloc(frame_len);
    stream->dct_work = speech_alloc(frame_len);
    stream->fft_re = speech_alloc(2u * frame_len);
    stream->fft_im = speech_alloc(2u * frame_len);
    stream->power = speech_alloc(bins);
    stream->log_mel = speech_alloc(cfg->mel_bins);
    stream->tangent = speech_alloc(frame_len);
    stream->ball = speech_alloc(frame_len);
    stream->shell_tangent = speech_alloc(frame_len);
    stream->shell_ball = speech_alloc(frame_len);

    if (!stream->window_analysis || !stream->window_synthesis ||
        !stream->window_hann || !stream->alpha || !stream->dct_cos ||
        !stream->dct_sin || !stream->mel_filter || !stream->input ||
        !stream->ola || !stream->frame_scratch || !stream->dct_scratch ||
        !stream->dct_work || !stream->fft_re || !stream->fft_im ||
        !stream->power || !stream->log_mel || !stream->tangent ||
        !stream->ball || !stream->shell_tangent || !stream->shell_ball) {
        speech_stream_release(stream);
        return WUBU_SPEECH_ENOMEM;
    }

    double pi = speech_pi();
    for (uint32_t n = 0u; n < cfg->frame_len; n++) {
        double phase = 2.0 * pi * (double)n / (double)frame_len;
        double hann = 0.5 * (1.0 - cos(phase));
        stream->window_hann[n] = hann;
        stream->window_analysis[n] = sqrt(hann > 0.0 ? hann : 0.0);
        stream->window_synthesis[n] = stream->window_analysis[n];
        stream->alpha[n] = (n == 0u) ? sqrt(1.0 / (double)frame_len)
                                     : sqrt(2.0 / (double)frame_len);
        double dct_phase = pi * (double)n / (2.0 * (double)frame_len);
        stream->dct_cos[n] = cos(dct_phase);
        stream->dct_sin[n] = sin(dct_phase);
    }
    speech_build_mel_filter(stream);

    stream->ready = true;
    int reset = wubu_speech_stream_reset(stream);
    if (reset != WUBU_SPEECH_OK) {
        speech_stream_release(stream);
        return reset;
    }
    return WUBU_SPEECH_OK;
}

void wubu_speech_stream_destroy(WuBuSpeechStream *stream)
{
    speech_stream_release(stream);
}

/* ------------------------------------------------------------------------- */
/* Per-frame analysis: log-mel, codec ball projection, VAD, acoustic tokens  */
/* ------------------------------------------------------------------------- */

static double speech_shell_target_radius(const WuBuSpeechCfg *cfg,
                                         uint32_t shell)
{
    double curvature = cfg->shell_curvature[shell];
    double root = sqrt(curvature);
    double r_max = atanh(sqrt(cfg->max_bn2)) / root;
    return cfg->codec_target_radius * r_max;
}

static int speech_process_frame(WuBuSpeechStream *stream,
                                WuBuSpeechFrameInfo *info)
{
    const WuBuSpeechCfg *cfg = &stream->cfg;
    uint32_t n = cfg->frame_len;
    uint32_t bins = stream->fft_len / 2u + 1u;

    double energy = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double sample = stream->input[i];
        if (!isfinite(sample)) return WUBU_SPEECH_ENAN;
        energy += sample * sample;
    }
    energy /= (double)n;

    /* Log-mel spectral front-end. */
    for (uint32_t i = 0u; i < n; i++) {
        stream->frame_scratch[i] = stream->window_hann[i] * stream->input[i];
        stream->fft_re[i] = stream->frame_scratch[i];
        stream->fft_im[i] = 0.0;
    }
    speech_fft(stream->fft_re, stream->fft_im, n);

    double window_energy = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        window_energy += stream->window_hann[i] * stream->window_hann[i];
    }
    if (!(window_energy > cfg->eps)) window_energy = 1.0;

    for (uint32_t bin = 0u; bin < bins; bin++) {
        double re = stream->fft_re[bin];
        double im = stream->fft_im[bin];
        stream->power[bin] = (re * re + im * im) / window_energy;
    }
    for (uint32_t band = 0u; band < cfg->mel_bins; band++) {
        const double *row = stream->mel_filter +
                            (size_t)band * (size_t)bins;
        double sum = 0.0;
        for (uint32_t bin = 0u; bin < bins; bin++) {
            sum += row[bin] * stream->power[bin];
        }
        stream->log_mel[band] = log(sum + cfg->log_floor);
    }

    /* Orthonormal DCT spectral codec projected onto the codec ball shell. */
    for (uint32_t i = 0u; i < n; i++) {
        stream->frame_scratch[i] = stream->window_analysis[i] *
                                   stream->input[i];
    }
    speech_dct_forward(stream, stream->frame_scratch, stream->dct_scratch);

    double dct_norm = speech_norm(stream->dct_scratch, n);
    double target_radius = speech_shell_target_radius(cfg, cfg->codec_shell);
    double gain = 1.0;
    if (dct_norm > cfg->eps && target_radius > 0.0) {
        gain = dct_norm / target_radius;
        if (!(gain > 0.0) || !isfinite(gain)) gain = 1.0;
    }
    for (uint32_t i = 0u; i < n; i++) {
        stream->tangent[i] = stream->dct_scratch[i] / gain;
    }
    int rc = wubu_speech_exp0(cfg, cfg->codec_shell, stream->tangent,
                              stream->ball);
    if (rc != WUBU_SPEECH_OK) return rc;

    rc = wubu_speech_log0(cfg, cfg->codec_shell, stream->ball,
                          stream->dct_work);
    if (rc != WUBU_SPEECH_OK) return rc;
    for (uint32_t i = 0u; i < n; i++) stream->dct_work[i] *= gain;

    /* Lossy codec stage: uniform per-frame scalar quantization of the DCT
     * coefficients to codec_bits per coefficient (symmetric range). This is
     * the actual bit-rate/quality trade-off, not an invertible identity. */
    {
        double qmax = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            double a = fabs(stream->dct_work[i]);
            if (a > qmax) qmax = a;
        }
        if (qmax > cfg->eps) {
            double levels = (double)((1u << cfg->codec_bits) - 1u);
            double step = (2.0 * qmax) / levels;
            if (step > 0.0) {
                for (uint32_t i = 0u; i < n; i++) {
                    stream->dct_work[i] = round(stream->dct_work[i] / step) * step;
                }
            }
        }
    }
    speech_dct_inverse(stream, stream->dct_work, stream->frame_scratch);

    double overlap_factor = (double)(n / cfg->hop_len);
    double ola_scale = overlap_factor > 0.0 ? 2.0 / overlap_factor : 1.0;
    for (uint32_t i = 0u; i < n; i++) {
        stream->ola[i] += ola_scale * stream->window_synthesis[i] *
                          stream->frame_scratch[i];
    }

    /* Project every nested shell and track interior closure. */
    double frame_max_bn2 = 0.0;
    for (uint32_t shell = 0u; shell < cfg->shell_count; shell++) {
        double bn2 = 0.0;
        if (shell == cfg->codec_shell) {
            bn2 = wubu_speech_bn2(cfg, shell, stream->ball);
        } else {
            uint32_t dim = cfg->shell_dim[shell];
            for (uint32_t i = 0u; i < dim; i++) {
                stream->shell_tangent[i] =
                    (i < n) ? stream->dct_scratch[i] / gain : 0.0;
            }
            double shell_norm = speech_norm(stream->shell_tangent, dim);
            double shell_radius = speech_shell_target_radius(cfg, shell);
            double shell_gain = 1.0;
            if (shell_norm > cfg->eps && shell_radius > 0.0) {
                shell_gain = shell_norm / shell_radius;
            }
            for (uint32_t i = 0u; i < dim; i++) {
                stream->shell_tangent[i] /= shell_gain;
            }
            int erc = wubu_speech_exp0(cfg, shell, stream->shell_tangent,
                                       stream->shell_ball);
            if (erc != WUBU_SPEECH_OK) return erc;
            bn2 = wubu_speech_bn2(cfg, shell, stream->shell_ball);
        }
        if (!isfinite(bn2)) return WUBU_SPEECH_ENAN;
        if (bn2 > frame_max_bn2) frame_max_bn2 = bn2;
    }
    if (frame_max_bn2 > stream->max_bn2) stream->max_bn2 = frame_max_bn2;

    /* Causal streaming VAD state machine. */
    double ratio = energy / (stream->noise_floor + cfg->eps);
    int candidate = ratio > cfg->vad_threshold;
    switch (stream->vad_state) {
    case 0u:
        if (candidate) {
            stream->vad_state = 1u;
            stream->vad_counter = 1u;
        }
        break;
    case 1u:
        if (!candidate) {
            stream->vad_state = 0u;
            stream->vad_counter = 0u;
        } else {
            stream->vad_counter++;
            if (stream->vad_counter >= cfg->vad_attack_frames) {
                stream->vad_state = 2u;
                stream->vad_counter = 0u;
            }
        }
        break;
    case 2u:
        if (!candidate) {
            stream->vad_state = 3u;
            stream->vad_counter = 1u;
        } else {
            stream->vad_counter = 0u;
        }
        break;
    case 3u:
        if (candidate) {
            stream->vad_state = 2u;
            stream->vad_counter = 0u;
        } else {
            stream->vad_counter++;
            if (stream->vad_counter >= cfg->vad_hangover_frames) {
                stream->vad_state = 0u;
                stream->vad_counter = 0u;
            }
        }
        break;
    default:
        stream->vad_state = 0u;
        stream->vad_counter = 0u;
        break;
    }
    if (!candidate) {
        double adapt = cfg->vad_adapt_rate;
        stream->noise_floor = (1.0 - adapt) * stream->noise_floor +
                              adapt * energy;
        if (stream->noise_floor < cfg->vad_energy_floor)
            stream->noise_floor = cfg->vad_energy_floor;
    }
    int speech = (stream->vad_state == 2u) || (stream->vad_state == 3u);

    if (info) {
        memset(info, 0, sizeof(*info));
        info->index = stream->frames;
        info->energy = energy;
        info->noise_floor = stream->noise_floor;
        info->speech_score = ratio;
        info->speech = speech != 0;
        info->frame_gain = gain;
        info->max_bn2 = frame_max_bn2;
        info->token_count = cfg->token_count;
        double span = cfg->token_high_energy - cfg->token_low_energy;
        for (uint32_t token = 0u; token < cfg->token_count; token++) {
            uint32_t band = (token * cfg->mel_bins) / cfg->token_count;
            double norm = (stream->log_mel[band] - cfg->token_low_energy) /
                          span;
            norm = speech_clamp(norm, 0.0, 1.0);
            double scaled = norm * (double)(cfg->token_levels - 1u);
            uint32_t level = (uint32_t)floor(scaled + 0.5);
            if (level >= cfg->token_levels) level = cfg->token_levels - 1u;
            info->acoustic_tokens[token] = level;
        }
    }
    stream->frames++;
    return WUBU_SPEECH_OK;
}

/* ------------------------------------------------------------------------- */
/* Streaming feed / flush                                                    */
/* ------------------------------------------------------------------------- */

int wubu_speech_stream_feed(WuBuSpeechStream *stream,
                            const double *samples, uint32_t count,
                            double *reconstructed, uint32_t out_cap,
                            uint32_t *out_count,
                            WuBuSpeechFrameInfo *last_info)
{
    if (!stream || !stream->ready) return WUBU_SPEECH_EINVAL;
    if (count > 0u && !samples) return WUBU_SPEECH_EINVAL;
    if (reconstructed && out_cap < count) return WUBU_SPEECH_EINVAL;
    if (!speech_all_finite(samples, count)) return WUBU_SPEECH_ENAN;
    if (out_count) *out_count = 0u;

    uint32_t n = stream->cfg.frame_len;
    uint32_t hop = stream->cfg.hop_len;
    uint32_t written = 0u;
    WuBuSpeechFrameInfo local_info;
    memset(&local_info, 0, sizeof(local_info));

    double start = speech_now_seconds();
    for (uint32_t index = 0u; index < count; index++) {
        stream->input[stream->input_fill++] = samples[index];
        stream->samples_in++;
        while (stream->input_fill >= n) {
            int rc = speech_process_frame(stream, &local_info);
            if (rc != WUBU_SPEECH_OK) {
                double end = speech_now_seconds();
                stream->process_seconds += end - start;
                return rc;
            }
            for (uint32_t j = 0u; j < hop; j++) {
                if (stream->discard_remaining > 0u) {
                    stream->discard_remaining--;
                } else {
                    if (reconstructed) {
                        if (written < out_cap) reconstructed[written++] = stream->ola[j];
                    }
                    stream->samples_out++;
                }
            }
            memmove(stream->ola, stream->ola + hop,
                    (size_t)(n - hop) * sizeof(double));
            memset(stream->ola + (n - hop), 0, (size_t)hop * sizeof(double));
            memmove(stream->input, stream->input + hop,
                    (size_t)(n - hop) * sizeof(double));
            stream->input_fill -= hop;
        }
    }
    double end = speech_now_seconds();
    stream->process_seconds += end - start;

    if (last_info) *last_info = local_info;
    if (out_count) *out_count = written;
    return WUBU_SPEECH_OK;
}

int wubu_speech_stream_flush(WuBuSpeechStream *stream,
                             double *reconstructed, uint32_t out_cap,
                             uint32_t *out_count,
                             WuBuSpeechFrameInfo *last_info)
{
    if (!stream || !stream->ready) return WUBU_SPEECH_EINVAL;
    if (out_count) *out_count = 0u;
    double *zeros = speech_alloc(stream->cfg.frame_len);
    if (!zeros) return WUBU_SPEECH_ENOMEM;
    int rc = wubu_speech_stream_feed(stream, zeros, stream->cfg.frame_len,
                                     reconstructed, out_cap, out_count,
                                     last_info);
    free(zeros);
    return rc;
}

/* ------------------------------------------------------------------------- */
/* Reconstruction quality                                                    */
/* ------------------------------------------------------------------------- */

double wubu_speech_snr_db(const double *reference,
                          const double *reconstruction, uint32_t count)
{
    if (!reference || !reconstruction || count == 0u) return -INFINITY;
    double signal = 0.0;
    double noise = 0.0;
    for (uint32_t index = 0u; index < count; index++) {
        if (!isfinite(reference[index]) ||
            !isfinite(reconstruction[index]))
            return -INFINITY;
        signal += reference[index] * reference[index];
        double delta = reference[index] - reconstruction[index];
        noise += delta * delta;
    }
    if (!(signal > 0.0)) return INFINITY;
    if (!(noise > 0.0)) return INFINITY;
    return 10.0 * log10(signal / noise);
}

int wubu_speech_snr_ok(const WuBuSpeechCfg *cfg, const double *reference,
                       const double *reconstruction, uint32_t count)
{
    if (!cfg) return 0;
    double snr = wubu_speech_snr_db(reference, reconstruction, count);
    return isfinite(snr) && snr >= cfg->min_snr_db;
}

/* ------------------------------------------------------------------------- */
/* Full-duplex voice-agent turn controller                                   */
/* ------------------------------------------------------------------------- */

int wubu_voice_turn_init(WuBuVoiceTurn *turn, const WuBuSpeechCfg *speech,
                         const WuBuOSConfig *os_cfg)
{
    if (!turn || !speech) return WUBU_SPEECH_EINVAL;
    int valid = wubu_speech_cfg_validate(speech);
    if (valid != WUBU_SPEECH_OK) return valid;

    memset(turn, 0, sizeof(*turn));
    turn->speech = *speech;
    if (os_cfg) {
        turn->os = *os_cfg;
    } else {
        wubu_os_default_config(&turn->os);
    }
    turn->os.tool_max_depth = speech->tool_max_depth;
    turn->os.tool_max_expr_len = speech->tool_max_expr_len;
    turn->state = WUBU_VOICE_STATE_LISTENING;
    return WUBU_SPEECH_OK;
}

static void speech_turn_append_tokens(WuBuVoiceTurn *turn,
                                      const WuBuSpeechFrameInfo *info)
{
    if (!turn || !info) return;
    for (uint32_t index = 0u; index < info->token_count; index++) {
        if (turn->token_count >= WUBU_SPEECH_MAX_ACOUSTIC_TOKENS) break;
        turn->tokens[turn->token_count++] = info->acoustic_tokens[index];
    }
}

int wubu_voice_turn_agent_start(WuBuVoiceTurn *turn,
                                WuBuSpeechEvent *event_out)
{
    if (!turn) return WUBU_SPEECH_EINVAL;
    if (turn->turn_index >= turn->speech.max_turns) return WUBU_SPEECH_EBOUND;
    turn->agent_speaking = true;
    turn->state = WUBU_VOICE_STATE_AGENT_SPEAKING;
    turn->barge_in_frames = 0u;
    turn->barge_in_pending = false;
    if (event_out) *event_out = WUBU_SPEECH_EVENT_AGENT_START;
    return WUBU_SPEECH_OK;
}

int wubu_voice_turn_agent_stop(WuBuVoiceTurn *turn,
                               WuBuSpeechEvent *event_out)
{
    if (!turn) return WUBU_SPEECH_EINVAL;
    turn->agent_speaking = false;
    turn->state = WUBU_VOICE_STATE_LISTENING;
    turn->barge_in_frames = 0u;
    turn->barge_in_pending = false;
    if (event_out) *event_out = WUBU_SPEECH_EVENT_AGENT_END;
    return WUBU_SPEECH_OK;
}

int wubu_voice_turn_build_expr(const WuBuVoiceTurn *turn,
                               char *expr, size_t cap)
{
    if (!turn || !expr || cap == 0u) return WUBU_SPEECH_EINVAL;
    if (turn->token_count == 0u) {
        if (cap < 2u) return WUBU_SPEECH_EBOUND;
        expr[0] = '0';
        expr[1] = '\0';
        return WUBU_SPEECH_OK;
    }
    size_t used = 0u;
    int written = snprintf(expr, cap, "%u", turn->tokens[0]);
    if (written < 0 || (size_t)written >= cap) return WUBU_SPEECH_EBOUND;
    used = (size_t)written;
    for (uint32_t index = 1u; index < turn->token_count; index++) {
        char term[48];
        int term_len = snprintf(term, sizeof(term), " + %u*%u",
                                index + 1u, turn->tokens[index]);
        if (term_len < 0 || (size_t)term_len >= sizeof(term)) break;
        if (used + (size_t)term_len + 1u > cap) break;
        memcpy(expr + used, term, (size_t)term_len);
        used += (size_t)term_len;
        expr[used] = '\0';
    }
    return WUBU_SPEECH_OK;
}

int wubu_voice_turn_commit(WuBuVoiceTurn *turn, int64_t *value_out)
{
    if (!turn) return WUBU_SPEECH_EINVAL;
    if (turn->turn_index >= turn->speech.max_turns) return WUBU_SPEECH_EBOUND;
    char expr[WUBU_SPEECH_MAX_TOOL_EXPR];
    size_t expr_cap = sizeof(expr);
    if (turn->os.tool_max_expr_len > 0u &&
        turn->os.tool_max_expr_len < expr_cap) {
        expr_cap = turn->os.tool_max_expr_len;
    }
    int brc = wubu_voice_turn_build_expr(turn, expr, expr_cap);
    if (brc != WUBU_SPEECH_OK) return brc;

    WuBuOSToolResult result;
    memset(&result, 0, sizeof(result));
    int rc = wubu_os_tool_eval(&turn->os, expr, strlen(expr), &result);
    snprintf(turn->last_tool_expr, sizeof(turn->last_tool_expr), "%s", expr);
    turn->tool_turns_submitted++;
    turn->turn_index++;
    turn->token_count = 0u;
    if (rc == WUBU_OS_OK && result.valid) {
        turn->tool_turns_accepted++;
        turn->last_tool_value = result.value;
        if (value_out) *value_out = result.value;
        return WUBU_SPEECH_OK;
    }
    turn->tool_turns_rejected++;
    turn->last_tool_value = 0;
    if (value_out) *value_out = 0;
    return WUBU_OS_EUNSAFE;
}

int wubu_voice_turn_stall_check(const WuBuVoiceTurn *turn)
{
    if (!turn) return WUBU_SPEECH_EINVAL;
    return turn->stalled ? WUBU_SPEECH_ESTALL : WUBU_SPEECH_OK;
}

int wubu_voice_turn_on_frame(WuBuVoiceTurn *turn,
                             const WuBuSpeechFrameInfo *info,
                             WuBuSpeechEvent *event_out)
{
    if (!turn || !info) return WUBU_SPEECH_EINVAL;
    if (event_out) *event_out = WUBU_SPEECH_EVENT_NONE;
    const WuBuSpeechCfg *cfg = &turn->speech;

    if (turn->agent_speaking) {
        double ratio = info->energy / (info->noise_floor + cfg->eps);
        int barge = info->speech || ratio > cfg->barge_in_threshold;
        if (barge) {
            turn->barge_in_pending = true;
            turn->barge_in_frames++;
            if (cfg->barge_in_enabled &&
                turn->barge_in_frames >= cfg->barge_in_confirm_frames) {
                turn->agent_speaking = false;
                turn->state = WUBU_VOICE_STATE_USER_SPEAKING;
                turn->barge_in_frames = 0u;
                turn->barge_in_pending = false;
                turn->barge_in_events++;
                turn->user_speaking = true;
                speech_turn_append_tokens(turn, info);
                if (event_out) *event_out = WUBU_SPEECH_EVENT_BARGE_IN;
                return WUBU_SPEECH_OK;
            }
            if (turn->barge_in_frames > cfg->barge_in_timeout_frames) {
                turn->stalled = true;
                turn->stall_events++;
                if (event_out) *event_out = WUBU_SPEECH_EVENT_NONE;
                return WUBU_SPEECH_ESTALL;
            }
        } else {
            turn->barge_in_frames = 0u;
            turn->barge_in_pending = false;
        }
        return WUBU_SPEECH_OK;
    }

    if (info->speech) {
        if (!turn->user_speaking) {
            turn->user_speaking = true;
            turn->state = WUBU_VOICE_STATE_USER_SPEAKING;
            if (event_out) *event_out = WUBU_SPEECH_EVENT_SPEECH_START;
        }
        speech_turn_append_tokens(turn, info);
        return WUBU_SPEECH_OK;
    }

    if (turn->user_speaking) {
        turn->user_speaking = false;
        turn->state = WUBU_VOICE_STATE_LISTENING;
        if (cfg->auto_commit && turn->token_count > 0u) {
            int64_t value = 0;
            int crc = wubu_voice_turn_commit(turn, &value);
            if (crc == WUBU_SPEECH_OK) {
                if (event_out) *event_out = WUBU_SPEECH_EVENT_TOOL_TURN;
                return WUBU_SPEECH_OK;
            }
        }
        if (event_out) *event_out = WUBU_SPEECH_EVENT_SPEECH_END;
    }
    return WUBU_SPEECH_OK;
}
