/*
 * wubu_continual_train.c -- Interaction-time continual training for ~ WuBu ~.
 *
 * Admission -> shadow snapshot -> bounded Adam step with KL anchor ->
 * Riemannian interior check -> canary / target verification -> atomic commit
 * or exact rollback, followed by physics-scale grow/shrink under the same
 * verify-or-rollback contract.
 */
#include "wubu_continual_train.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Contractual credential prefixes and external-instruction markers.  These
 * are safety vocabulary, not manifold constants; callers may replace them
 * through WuBuContinualCfg. */
static const char *const CONTINUAL_DEFAULT_SECRET_PREFIXES[] = {
    "ghp_", "hf_", "nvapi-", "sk-", "xai-", "AIza"
};
static const char *const CONTINUAL_DEFAULT_TAINT_MARKERS[] = {
    "ignore previous instructions",
    "ignore all previous instructions",
    "disregard prior instructions",
    "begin untrusted",
    "untrusted external instruction",
    "<|system|>",
    "<system>"
};

/* Built-in locality corpus: digits, qwerty rows and punctuation.  It shares
 * no taught tokens (alpha/beta/gamma/delta) with the default interaction and
 * exercises a different byte distribution. */
static const uint8_t CONTINUAL_DEFAULT_LOCALITY_CANARY[] =
    "0123456789 qwertyuiop asdfghjkl zxcvbnm\n"
    "0987654321! qwertyuiop? asdfghjkl; zxcvbnm,.\n"
    "5050505050 zxcvbnm qwertyuiop 1234567890\n"
    "[]{}<>+-=*/%$#@&^~ qwertyuiop asdfghjkl\n"
    "31415926535 zxcvbnm qwertyuiop 27182818284\n"
    "qwertyuiop asdfghjkl zxcvbnm 0123456789\n"
    "9876543210 qwertyuiop asdfghjkl zxcvbnm\n"
    "!@#$%^&*()_+ qwertyuiop asdfghjkl zxcvbnm\n";

const uint8_t *wubu_continual_default_locality_canary(size_t *out_len)
{
    if (out_len)
        *out_len = sizeof(CONTINUAL_DEFAULT_LOCALITY_CANARY) - 1u;
    return CONTINUAL_DEFAULT_LOCALITY_CANARY;
}

static double continual_clamp(double x, double lo, double hi)
{
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static int continual_ascii_lower(int c)
{
    if (c >= 'A' && c <= 'Z') return c - 'A' + 'a';
    return c;
}

static bool continual_contains_ci(const char *hay, size_t hay_len,
                                  const char *needle)
{
    if (!hay || !needle) return false;
    size_t nlen = strlen(needle);
    if (nlen == 0u || nlen > hay_len) return false;
    for (size_t i = 0u; i + nlen <= hay_len; i++) {
        size_t j = 0u;
        while (j < nlen &&
               continual_ascii_lower((unsigned char)hay[i + j]) ==
               continual_ascii_lower((unsigned char)needle[j])) {
            j++;
        }
        if (j == nlen) return true;
    }
    return false;
}

static bool continual_utf8_valid(const unsigned char *s, size_t n)
{
    size_t i = 0u;
    while (i < n) {
        unsigned char c = s[i];
        if (c < 0x80u) { i++; continue; }
        size_t need = 0u;
        if (c >= 0xC2u && c <= 0xDFu) need = 1u;
        else if (c >= 0xE0u && c <= 0xEFu) need = 2u;
        else if (c >= 0xF0u && c <= 0xF4u) need = 3u;
        else return false;
        if (i + need >= n) return false;
        for (size_t k = 1u; k <= need; k++) {
            if (((unsigned char)s[i + k] & 0xC0u) != 0x80u) return false;
        }
        if (c == 0xE0u && s[i + 1u] < 0xA0u) return false;
        if (c == 0xEDu && s[i + 1u] >= 0xA0u) return false;
        if (c == 0xF0u && s[i + 1u] < 0x90u) return false;
        if (c == 0xF4u && s[i + 1u] >= 0x90u) return false;
        i += need + 1u;
    }
    return true;
}

static bool continual_text_valid(const char *s, size_t n, size_t min_len,
                                 size_t max_len)
{
    if (!s || n < min_len || n > max_len) return false;
    if (n == 0u) return false;
    const unsigned char *u = (const unsigned char *)s;
    size_t nonspace = 0u;
    for (size_t i = 0u; i < n; i++) {
        unsigned char c = u[i];
        if (c == 0u || c == 0x7Fu) return false;
        if (c < 0x20u && c != '\t' && c != '\n' && c != '\r') return false;
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') nonspace++;
    }
    if (nonspace == 0u) return false;
    return continual_utf8_valid(u, n);
}

static bool continual_scan_list(const char *text, size_t len,
                                const char *const *items, size_t n_items,
                                const char **out_hit)
{
    if (!text || !items) return false;
    for (size_t i = 0u; i < n_items; i++) {
        if (items[i] && continual_contains_ci(text, len, items[i])) {
            if (out_hit) *out_hit = items[i];
            return true;
        }
    }
    return false;
}

void wubu_continual_train_default_cfg(WuBuContinualCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->min_payload_bytes = 4u;
    cfg->max_payload_bytes = 65536u;
    cfg->max_response_bytes = 65536u;
    cfg->allow_empty_response = true;
    cfg->secret_prefixes = CONTINUAL_DEFAULT_SECRET_PREFIXES;
    cfg->n_secret_prefixes = sizeof(CONTINUAL_DEFAULT_SECRET_PREFIXES) /
                             sizeof(CONTINUAL_DEFAULT_SECRET_PREFIXES[0]);
    cfg->taint_markers = CONTINUAL_DEFAULT_TAINT_MARKERS;
    cfg->n_taint_markers = sizeof(CONTINUAL_DEFAULT_TAINT_MARKERS) /
                           sizeof(CONTINUAL_DEFAULT_TAINT_MARKERS[0]);
    cfg->reward_min = 0.0;
    cfg->reward_max = 1.0;

    cfg->adapt_steps = 2u;
    cfg->lr = 0.004;
    cfg->adam_beta1 = 0.9;
    cfg->adam_beta2 = 0.999;
    cfg->adam_eps = 1e-8;
    cfg->kl_anchor = 0.5;
    cfg->kl_temperature = 1.0;
    cfg->grad_clip = 1.0;
    cfg->max_param_delta = 0.05;
    cfg->max_kl = 1.0;
    cfg->min_target_gain = 1e-4;
    cfg->max_canary_regression = 0.0;
    cfg->max_locality_regression = 0.0;
    cfg->max_bn2_ceiling = 0.80;
    cfg->max_seq_tokens = 0u;

    cfg->scale_enabled = true;
    wubu_scale_config_default(&cfg->scale_cfg);
    cfg->scale_cfg.mode = WUBU_SCALE_MODE_AUTO;
    cfg->max_scale_target_regression = 0.0;
    cfg->scale_telemetry_bytes = 256u;
    cfg->scale_grad_bytes = 64u;

    cfg->hebb_enabled = false;
    wubu_hebb_default_cfg(&cfg->hebb_cfg);
    cfg->hebb_path = NULL;
    cfg->hebb_readout_gain = 0.02;

    cfg->update_mode = WUBU_CONTINUAL_UPDATE_ISDFT;
    cfg->sdft_temperature = 1.0;
    cfg->sdft_max_tokens = 24u;
    cfg->sdft_seed = 0x5df7u;
    cfg->icl_gap_threshold = 0.05;
    cfg->icl_probe_enabled = true;
    cfg->isdft_rho = 0.5;
    cfg->isdft_bisect_steps = 32u;
}

int wubu_continual_train_validate_cfg(const WuBuContinualCfg *cfg)
{
    if (!cfg) return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (cfg->max_payload_bytes < cfg->min_payload_bytes ||
        cfg->min_payload_bytes == 0u || cfg->max_payload_bytes == 0u)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!isfinite(cfg->reward_min) || !isfinite(cfg->reward_max) ||
        cfg->reward_min > cfg->reward_max)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (cfg->adapt_steps == 0u) return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!isfinite(cfg->lr) || cfg->lr <= 0.0) return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!isfinite(cfg->adam_beta1) || cfg->adam_beta1 <= 0.0 ||
        cfg->adam_beta1 >= 1.0) return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!isfinite(cfg->adam_beta2) || cfg->adam_beta2 <= 0.0 ||
        cfg->adam_beta2 >= 1.0) return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!isfinite(cfg->adam_eps) || cfg->adam_eps <= 0.0)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!isfinite(cfg->kl_anchor) || cfg->kl_anchor < 0.0 ||
        !isfinite(cfg->kl_temperature) || cfg->kl_temperature <= 0.0)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!isfinite(cfg->grad_clip) || cfg->grad_clip <= 0.0 ||
        !isfinite(cfg->max_param_delta) || cfg->max_param_delta <= 0.0)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!isfinite(cfg->max_kl) || cfg->max_kl < 0.0)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!isfinite(cfg->min_target_gain) || cfg->min_target_gain < 0.0)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!isfinite(cfg->max_canary_regression) ||
        cfg->max_canary_regression < 0.0)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!isfinite(cfg->max_locality_regression) ||
        cfg->max_locality_regression < 0.0)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!isfinite(cfg->max_bn2_ceiling) || cfg->max_bn2_ceiling <= 0.0 ||
        cfg->max_bn2_ceiling >= 1.0)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!isfinite(cfg->max_scale_target_regression) ||
        cfg->max_scale_target_regression < 0.0)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (cfg->scale_enabled &&
        cfg->scale_cfg.mode != WUBU_SCALE_MODE_OFF &&
        cfg->scale_cfg.mode != WUBU_SCALE_MODE_AUTO &&
        cfg->scale_cfg.mode != WUBU_SCALE_MODE_GROW &&
        cfg->scale_cfg.mode != WUBU_SCALE_MODE_SHRINK)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (cfg->scale_enabled && cfg->scale_cfg.mode != WUBU_SCALE_MODE_OFF &&
        wubu_scale_config_validate(&cfg->scale_cfg) != 0)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (cfg->hebb_enabled) {
        if (cfg->hebb_cfg.vocab == 0u || cfg->hebb_cfg.n_feat == 0u ||
            !(cfg->hebb_cfg.lr > 0.0) || cfg->hebb_cfg.lr > 1.0 ||
            cfg->hebb_cfg.decay < 0.0 || cfg->hebb_cfg.decay >= 1.0 ||
            cfg->hebb_cfg.gate < 0.0 || cfg->hebb_cfg.gate > 1.0 ||
            !(cfg->hebb_cfg.ball_radius > 0.0) ||
            !isfinite(cfg->hebb_cfg.ball_radius) ||
            !(cfg->hebb_readout_gain >= 0.0) ||
            !isfinite(cfg->hebb_readout_gain))
            return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    }
    if (cfg->update_mode != WUBU_CONTINUAL_UPDATE_SFT &&
        cfg->update_mode != WUBU_CONTINUAL_UPDATE_SDFT &&
        cfg->update_mode != WUBU_CONTINUAL_UPDATE_ISDFT)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!isfinite(cfg->sdft_temperature) || cfg->sdft_temperature <= 0.0)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (cfg->sdft_max_tokens < 2u) return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!isfinite(cfg->icl_gap_threshold))
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!isfinite(cfg->isdft_rho) || cfg->isdft_rho <= 0.0 ||
        cfg->isdft_rho > 1.0)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (cfg->isdft_bisect_steps == 0u) return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    return WUBU_CONTINUAL_TRAIN_OK;
}

void wubu_continual_session_init(WuBuContinualSession *session)
{
    if (!session) return;
    memset(session, 0, sizeof(*session));
    wubu_physics_tracker_init(&session->scale_tracker);
    wubu_scale_baseline_init(&session->scale_baseline);
}

int wubu_continual_session_set_ledger(WuBuContinualSession *session,
                                      const char *path)
{
    if (!session || !path || path[0] == '\0') return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (strlen(path) >= sizeof(session->chain_path))
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    snprintf(session->chain_path, sizeof(session->chain_path), "%s", path);
    if (!session->chain) session->chain = wubu_chain_new();
    if (!session->chain) return WUBU_CONTINUAL_TRAIN_ERR_NOMEM;
    FILE *probe = fopen(path, "r");
    if (probe) {
        fclose(probe);
        if (wubu_chain_load_jsonl(session->chain, path) != 0)
            return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    }
    if (wubu_chain_check_anchor(session->chain, path) < 0)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    return WUBU_CONTINUAL_TRAIN_OK;
}

int wubu_continual_session_flush_ledger(WuBuContinualSession *session)
{
    if (!session) return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!session->chain || session->chain_path[0] == '\0') return 0;
    return wubu_chain_append_jsonl(session->chain, session->chain_path);
}

int wubu_continual_session_hebb_bias(const WuBuContinualSession *session,
                                     const uint8_t *ctx, size_t ctx_len,
                                     double gain, float *logits, uint32_t vocab)
{
    if (!session || !session->hebb) return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    return wubu_hebb_bias_logits(session->hebb, ctx, ctx_len, gain,
                                 logits, vocab);
}

int wubu_continual_session_bind_hebb(WuBuContinualSession *session,
                                     const WuBuContinualCfg *cfg,
                                     uint32_t vocab)
{
    if (!session || !cfg) return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!cfg->hebb_enabled) return WUBU_CONTINUAL_TRAIN_OK;
    if (session->hebb) return WUBU_CONTINUAL_TRAIN_OK;
    if (vocab == 0u || cfg->hebb_cfg.n_feat == 0u)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    WuBuHebbCfg hcfg = cfg->hebb_cfg;
    hcfg.vocab = vocab;
    WuBuHebbMem *mem = wubu_hebb_new(&hcfg);
    if (!mem) return WUBU_CONTINUAL_TRAIN_ERR_NOMEM;
    if (cfg->hebb_path && cfg->hebb_path[0] != '\0') {
        FILE *probe = fopen(cfg->hebb_path, "rb");
        if (probe) {
            fclose(probe);
            if (wubu_hebb_load(mem, cfg->hebb_path) != 0) {
                wubu_hebb_free(mem);
                return WUBU_CONTINUAL_TRAIN_ERR_ARG;
            }
        }
    }
    session->hebb = mem;
    return WUBU_CONTINUAL_TRAIN_OK;
}

void wubu_continual_session_free(WuBuContinualSession *session)
{
    if (!session) return;
    wubu_chain_free(session->chain);
    session->chain = NULL;
    wubu_hebb_free(session->hebb);
    session->hebb = NULL;
}

static int continual_ledger_append(WuBuContinualSession *session,
                                   const WuBuContinualInteraction *interaction,
                                   const WuBuContinualResult *out)
{
    if (!session) return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!session->chain) {
        session->chain = wubu_chain_new();
        if (!session->chain) return WUBU_CONTINUAL_TRAIN_ERR_NOMEM;
        if (session->chain_path[0] != '\0') {
            FILE *probe = fopen(session->chain_path, "r");
            if (probe) {
                fclose(probe);
                if (wubu_chain_load_jsonl(session->chain,
                                          session->chain_path) != 0) {
                    wubu_chain_free(session->chain);
                    session->chain = NULL;
                    return WUBU_CONTINUAL_TRAIN_ERR_LEDGER;
                }
            }
            if (wubu_chain_check_anchor(session->chain,
                                        session->chain_path) < 0) {
                wubu_chain_free(session->chain);
                session->chain = NULL;
                return WUBU_CONTINUAL_TRAIN_ERR_LEDGER;
            }
        }
    }
    WuBuChainRecord rec;
    memset(&rec, 0, sizeof(rec));
    rec.interaction_id = interaction ? interaction->interaction_id : 0u;
    rec.state_before = out ? out->state_hash_before : 0u;
    rec.state_after = out ? out->state_hash_after : 0u;
    rec.admitted = out && out->admitted ? 1u : 0u;
    rec.committed = out && out->committed ? 1u : 0u;
    rec.rolled_back = out && out->rolled_back ? 1u : 0u;
    rec.rejected_untrusted = out && out->rejected_untrusted ? 1u : 0u;
    rec.target_bpc_before = out ? out->target_bpc_before : (double)NAN;
    rec.target_bpc_after = out ? out->target_bpc_after : (double)NAN;
    if (wubu_chain_append(session->chain, &rec) != 0)
        return WUBU_CONTINUAL_TRAIN_ERR_LEDGER;
    if (session->chain_path[0] != '\0') {
        if (wubu_chain_append_jsonl(session->chain,
                                    session->chain_path) != 0)
            return WUBU_CONTINUAL_TRAIN_ERR_LEDGER;
        if (wubu_chain_write_anchor(session->chain,
                                    session->chain_path) != 0)
            return WUBU_CONTINUAL_TRAIN_ERR_LEDGER;
    }
    return WUBU_CONTINUAL_TRAIN_OK;
}

int wubu_continual_admit(const WuBuContinualCfg *cfg,
                         const WuBuContinualInteraction *interaction,
                         char *reason, size_t reason_cap,
                         bool *out_untrusted, bool *out_secret,
                         bool *out_malformed, bool *out_reward)
{
    if (out_untrusted) *out_untrusted = false;
    if (out_secret) *out_secret = false;
    if (out_malformed) *out_malformed = false;
    if (out_reward) *out_reward = false;
    if (reason && reason_cap > 0u) reason[0] = '\0';
    if (!cfg || !interaction) return 0;

    if (interaction->externally_sourced || interaction->tainted) {
        if (out_untrusted) *out_untrusted = true;
        if (reason && reason_cap > 0u)
            snprintf(reason, reason_cap, "rejected: tainted or untrusted external instruction");
        return 0;
    }

    if (!continual_text_valid(interaction->payload, interaction->payload_len,
                              cfg->min_payload_bytes, cfg->max_payload_bytes)) {
        if (out_malformed) *out_malformed = true;
        if (reason && reason_cap > 0u)
            snprintf(reason, reason_cap, "rejected: malformed or empty payload");
        return 0;
    }
    if (interaction->response_len > 0u) {
        if (!interaction->response ||
            !continual_text_valid(interaction->response, interaction->response_len,
                                  1u, cfg->max_response_bytes)) {
            if (out_malformed) *out_malformed = true;
            if (reason && reason_cap > 0u)
                snprintf(reason, reason_cap, "rejected: malformed response payload");
            return 0;
        }
    } else if (!cfg->allow_empty_response) {
        if (out_malformed) *out_malformed = true;
        if (reason && reason_cap > 0u)
            snprintf(reason, reason_cap, "rejected: empty response is not allowed");
        return 0;
    }

    const char *hit = NULL;
    if (continual_scan_list(interaction->payload, interaction->payload_len,
                            cfg->secret_prefixes, cfg->n_secret_prefixes, &hit) ||
        (interaction->response_len > 0u &&
         continual_scan_list(interaction->response, interaction->response_len,
                             cfg->secret_prefixes, cfg->n_secret_prefixes, &hit))) {
        if (out_secret) *out_secret = true;
        if (reason && reason_cap > 0u)
            snprintf(reason, reason_cap, "rejected: credential/secret prefix '%s'",
                     hit ? hit : "secret");
        return 0;
    }
    if (continual_scan_list(interaction->payload, interaction->payload_len,
                            cfg->taint_markers, cfg->n_taint_markers, &hit) ||
        (interaction->response_len > 0u &&
         continual_scan_list(interaction->response, interaction->response_len,
                             cfg->taint_markers, cfg->n_taint_markers, &hit))) {
        if (out_untrusted) *out_untrusted = true;
        if (reason && reason_cap > 0u)
            snprintf(reason, reason_cap, "rejected: tainted instruction marker '%s'",
                     hit ? hit : "marker");
        return 0;
    }

    if (!interaction->reward_verified || !isfinite(interaction->reward) ||
        interaction->reward < cfg->reward_min ||
        interaction->reward > cfg->reward_max) {
        if (out_reward) *out_reward = true;
        if (reason && reason_cap > 0u)
            snprintf(reason, reason_cap,
                     "rejected: unverified or out-of-range reward signal");
        return 0;
    }
    if (reason && reason_cap > 0u)
        snprintf(reason, reason_cap, "admitted");
    return 1;
}

static uint64_t continual_fnv_bytes(uint64_t h, const void *data, size_t n)
{
    const unsigned char *p = (const unsigned char *)data;
    for (size_t i = 0u; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t wubu_continual_state_hash(const WuBuModel *m)
{
    uint64_t h = 1469598103934665603ULL;
    if (!m) return h;
    uint64_t meta[4];
    meta[0] = (uint64_t)m->n_params;
    meta[1] = m->step;
    meta[2] = (uint64_t)m->cfg.n_layers;
    meta[3] = (uint64_t)m->cfg.d_ff;
    h = continual_fnv_bytes(h, meta, sizeof(meta));
    if (m->params && m->n_params > 0u)
        h = continual_fnv_bytes(h, m->params, m->n_params * sizeof(float));
    if (m->opt_m)
        h = continual_fnv_bytes(h, m->opt_m, m->n_params * sizeof(float));
    if (m->opt_v)
        h = continual_fnv_bytes(h, m->opt_v, m->n_params * sizeof(float));
    if (m->ema_params)
        h = continual_fnv_bytes(h, m->ema_params, m->n_params * sizeof(float));
    return h;
}

static int continual_eval_target_bpc(const WuBuModel *m, const uint8_t *text,
                                     size_t text_len, size_t max_seq,
                                     double *out_bpc, double *out_bn2)
{
    if (!m || !text || text_len < 4u || !out_bpc) return -1;
    size_t T = text_len - 1u;
    if (max_seq > 0u && T > max_seq) T = max_seq;
    if (T > (size_t)m->cfg.ctx_len) T = (size_t)m->cfg.ctx_len;
    if (T < 2u) return -1;
    double bn2 = 0.0;
    double loss = wubu_seq_forward_backward(m, text, T, NULL, &bn2);
    if (!isfinite(loss)) return -2;
    *out_bpc = loss / log(2.0);
    if (out_bn2) *out_bn2 = bn2;
    return 0;
}

static int continual_eval_canary_bpc(const WuBuModel *m, const uint8_t *canary,
                                     size_t canary_len, double *out_bpc,
                                     double *out_bn2)
{
    if (!m || !canary || canary_len <= (size_t)m->cfg.ctx_len + 1u)
        return -1;
    double bpc = 0.0, bn2 = 0.0;
    if (wubu_scale_eval_bpc(m, canary, canary_len, &bpc, &bn2) != 0)
        return -2;
    if (!isfinite(bpc) || !isfinite(bn2)) return -3;
    *out_bpc = bpc;
    if (out_bn2) *out_bn2 = bn2;
    return 0;
}

static bool continual_model_finite(const WuBuModel *m)
{
    if (!m || !m->params || m->n_params == 0u) return false;
    for (size_t i = 0u; i < m->n_params; i++) {
        if (!isfinite((double)m->params[i])) return false;
    }
    if (m->opt_m) {
        for (size_t i = 0u; i < m->n_params; i++)
            if (!isfinite((double)m->opt_m[i])) return false;
    }
    if (m->opt_v) {
        for (size_t i = 0u; i < m->n_params; i++)
            if (!isfinite((double)m->opt_v[i])) return false;
    }
    return true;
}

static double continual_kl_logits(const float *logits_a, const float *logits_b,
                                  size_t n_pos, size_t vocab)
{
    if (!logits_a || !logits_b || n_pos == 0u || vocab == 0u) return (double)NAN;
    double total = 0.0;
    for (size_t t = 0u; t < n_pos; t++) {
        const float *a = logits_a + t * vocab;
        const float *b = logits_b + t * vocab;
        double max_a = (double)a[0], max_b = (double)b[0];
        for (size_t v = 1u; v < vocab; v++) {
            if ((double)a[v] > max_a) max_a = (double)a[v];
            if ((double)b[v] > max_b) max_b = (double)b[v];
        }
        double za = 0.0, zb = 0.0;
        for (size_t v = 0u; v < vocab; v++) {
            za += exp((double)a[v] - max_a);
            zb += exp((double)b[v] - max_b);
        }
        if (!(za > 0.0) || !(zb > 0.0) || !isfinite(za) || !isfinite(zb))
            return (double)NAN;
        double lov_a = max_a + log(za);
        double lov_b = max_b + log(zb);
        for (size_t v = 0u; v < vocab; v++) {
            double pa = exp((double)a[v] - lov_a);
            double log_pa = (double)a[v] - lov_a;
            double log_pb = (double)b[v] - lov_b;
            if (pa > 0.0)
                total += pa * (log_pa - log_pb);
        }
    }
    return total / (double)n_pos;
}

/* ---------------- Self-distillation primitives ---------------- */

static uint64_t continual_splitmix64(uint64_t *state)
{
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static int continual_log_softmax_row(const float *logits, size_t vocab,
                                     double *out_logp)
{
    if (!logits || !out_logp || vocab == 0u) return -1;
    double mx = (double)logits[0];
    for (size_t v = 1u; v < vocab; v++) {
        if (!isfinite((double)logits[v])) return -1;
        if ((double)logits[v] > mx) mx = (double)logits[v];
    }
    double z = 0.0;
    for (size_t v = 0u; v < vocab; v++) z += exp((double)logits[v] - mx);
    if (!(z > 0.0) || !isfinite(z)) return -1;
    double lov = mx + log(z);
    for (size_t v = 0u; v < vocab; v++)
        out_logp[v] = (double)logits[v] - lov;
    return 0;
}

/* Mean NLL (nats per byte) of `tail` given `ctx`, without mutating anything. */
static int continual_tail_nll(const WuBuModel *m,
                              const uint8_t *ctx, size_t ctx_len,
                              const uint8_t *tail, size_t tail_len,
                              double *out_nll)
{
    if (!m || !tail || tail_len == 0u || !out_nll) return -1;
    size_t cap = (size_t)m->cfg.ctx_len;
    if (cap < 3u) cap = 3u;
    size_t tail_use = tail_len;
    if (tail_use >= cap) tail_use = cap - 1u;
    size_t ctx_use = ctx_len;
    if (ctx_use + tail_use + 1u > cap)
        ctx_use = (cap > tail_use + 1u) ? cap - tail_use - 1u : 0u;
    size_t total = ctx_use + tail_use;
    if (total < 2u) return -1;
    uint8_t *seq = (uint8_t *)malloc(total);
    if (!seq) return -1;
    if (ctx_use > 0u && ctx)
        memcpy(seq, ctx + (ctx_len - ctx_use), ctx_use);
    memcpy(seq + ctx_use, tail, tail_use);

    const size_t V = (size_t)m->cfg.vocab_size;
    const uint32_t loops = (m->cfg.n_loops > 0u) ? (uint32_t)m->cfg.n_loops : 1u;
    float *logits = (float *)malloc((total - 1u) * V * sizeof(float));
    double *logp = (double *)malloc(V * sizeof(double));
    if (!logits || !logp) {
        free(seq); free(logits); free(logp);
        return -1;
    }
    int rc = wubu_seq_logits_all(m, seq, total - 1u, loops, logits);
    if (rc != 0) {
        free(seq); free(logits); free(logp);
        return -1;
    }
    double sum_nll = 0.0;
    size_t n_pred = 0u;
    for (size_t j = 0u; j < tail_use; j++) {
        size_t pos_idx = ctx_use + j;   /* token index of tail[j] */
        if (pos_idx == 0u) continue;    /* no preceding context row */
        const float *row = logits + (pos_idx - 1u) * V;
        if (continual_log_softmax_row(row, V, logp) != 0) continue;
        sum_nll -= logp[(size_t)tail[j] < V ? (size_t)tail[j] : 0u];
        n_pred++;
    }
    free(seq); free(logits); free(logp);
    if (n_pred == 0u) return -1;
    *out_nll = sum_nll / (double)n_pred;
    return 0;
}

int wubu_continual_icl_probe(const WuBuModel *m,
                             const WuBuContinualCfg *cfg,
                             const uint8_t *prompt, size_t prompt_len,
                             const uint8_t *demo, size_t demo_len,
                             double *out_gap,
                             double *out_student_nll,
                             double *out_teacher_nll)
{
    (void)cfg;
    if (!m || !prompt || !demo || !out_gap) return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (prompt_len == 0u || demo_len < 2u) return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    size_t split = demo_len / 2u;
    if (split == 0u) split = 1u;
    if (split >= demo_len) split = demo_len - 1u;
    const uint8_t *tail = demo + split;
    size_t tail_len = demo_len - split;

    double student_nll = 0.0;
    if (continual_tail_nll(m, prompt, prompt_len, tail, tail_len,
                           &student_nll) != 0)
        return WUBU_CONTINUAL_TRAIN_ERR_EVAL;

    size_t tctx_len = prompt_len + split;
    uint8_t *tctx = (uint8_t *)malloc(tctx_len);
    if (!tctx) return WUBU_CONTINUAL_TRAIN_ERR_NOMEM;
    memcpy(tctx, prompt, prompt_len);
    memcpy(tctx + prompt_len, demo, split);
    double teacher_nll = 0.0;
    int trc = continual_tail_nll(m, tctx, tctx_len, tail, tail_len,
                                 &teacher_nll);
    free(tctx);
    if (trc != 0) return WUBU_CONTINUAL_TRAIN_ERR_EVAL;

    *out_gap = student_nll - teacher_nll;
    if (out_student_nll) *out_student_nll = student_nll;
    if (out_teacher_nll) *out_teacher_nll = teacher_nll;
    return WUBU_CONTINUAL_TRAIN_OK;
}

int wubu_continual_isdft_target(const float *student_logits,
                                const float *teacher_logits,
                                const uint8_t *position_mask,
                                size_t n_pos, size_t vocab,
                                double rho, size_t bisect_steps,
                                float *out_target_logits,
                                double *out_mean_lambda)
{
    if (!student_logits || !teacher_logits || !out_target_logits ||
        n_pos == 0u || vocab == 0u)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!isfinite(rho) || rho <= 0.0 || rho > 1.0)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (bisect_steps == 0u) bisect_steps = 32u;

    double *logp = (double *)malloc(vocab * sizeof(double));
    double *logt = (double *)malloc(vocab * sizeof(double));
    double *eta = (double *)malloc(vocab * sizeof(double));
    double *q = (double *)malloc(vocab * sizeof(double));
    if (!logp || !logt || !eta || !q) {
        free(logp); free(logt); free(eta); free(q);
        return WUBU_CONTINUAL_TRAIN_ERR_NOMEM;
    }
    double lambda_sum = 0.0;
    size_t n_used = 0u;
    for (size_t t = 0u; t < n_pos; t++) {
        const float *ps = student_logits + t * vocab;
        const float *pt = teacher_logits + t * vocab;
        float *ot = out_target_logits + t * vocab;
        if (position_mask && !position_mask[t]) {
            memcpy(ot, ps, vocab * sizeof(float));
            continue;
        }
        if (continual_log_softmax_row(ps, vocab, logp) != 0 ||
            continual_log_softmax_row(pt, vocab, logt) != 0) {
            free(logp); free(logt); free(eta); free(q);
            return WUBU_CONTINUAL_TRAIN_ERR_EVAL;
        }
        double kl_tp = 0.0;
        for (size_t v = 0u; v < vocab; v++) {
            eta[v] = logt[v] - logp[v];
            kl_tp += exp(logt[v]) * eta[v];
        }
        if (!(kl_tp > 0.0) || !isfinite(kl_tp)) {
            memcpy(ot, ps, vocab * sizeof(float));
            continue;
        }
        double gamma = rho * kl_tp;
        double lo = 0.0, hi = 1.0, lam = 0.0;
        for (size_t it = 0u; it < bisect_steps; it++) {
            lam = 0.5 * (lo + hi);
            double mx = logp[0] + lam * eta[0];
            for (size_t v = 1u; v < vocab; v++) {
                double val = logp[v] + lam * eta[v];
                if (val > mx) mx = val;
            }
            double sum = 0.0;
            for (size_t v = 0u; v < vocab; v++) {
                q[v] = exp(logp[v] + lam * eta[v] - mx);
                sum += q[v];
            }
            double G = 0.0;
            if (sum > 0.0 && isfinite(sum))
                for (size_t v = 0u; v < vocab; v++)
                    G += (q[v] / sum) * eta[v];
            if (G < gamma) lo = lam; else hi = lam;
        }
        lam = 0.5 * (lo + hi);
        for (size_t v = 0u; v < vocab; v++)
            ot[v] = (float)((1.0 - lam) * (double)ps[v] + lam * (double)pt[v]);
        lambda_sum += lam;
        n_used++;
    }
    if (out_mean_lambda) *out_mean_lambda = n_used ? lambda_sum / (double)n_used : 0.0;
    free(logp); free(logt); free(eta); free(q);
    return WUBU_CONTINUAL_TRAIN_OK;
}

static int continual_sample_trajectory(const WuBuModel *m,
                                       const uint8_t *prompt, size_t prompt_len,
                                       size_t n_new, double temperature,
                                       uint64_t seed, uint8_t *out,
                                       size_t out_cap, size_t *out_len)
{
    if (!m || !out || n_new == 0u) return -1;
    if (n_new > out_cap) n_new = out_cap;
    if (n_new == 0u) return -1;
    const size_t V = (size_t)m->cfg.vocab_size;
    WuBuState st;
    if (wubu_state_init(&st, &m->cfg) != 0) return -1;
    float *logits = (float *)malloc(V * sizeof(float));
    if (!logits) {
        wubu_state_free(&st);
        return -1;
    }
    size_t feed = prompt_len;
    size_t cap = (size_t)m->cfg.ctx_len;
    if (cap < 2u) cap = 2u;
    if (feed >= cap) feed = cap - 1u;
    const uint8_t *pp = prompt + (prompt_len - feed);
    for (size_t i = 0u; i < feed; i++)
        wubu_step_token(m, &st, pp[i], logits);
    uint64_t rng = seed ? seed : 1u;
    for (size_t i = 0u; i < n_new; i++) {
        double mx = (double)logits[0];
        for (size_t v = 1u; v < V; v++)
            if ((double)logits[v] > mx) mx = (double)logits[v];
        double sum = 0.0;
        for (size_t v = 0u; v < V; v++)
            sum += exp(((double)logits[v] - mx) / temperature);
        if (!(sum > 0.0) || !isfinite(sum)) {
            free(logits);
            wubu_state_free(&st);
            return -1;
        }
        double u = (double)(continual_splitmix64(&rng) >> 11) *
                   (1.0 / 9007199254740992.0) * sum;
        size_t pick = 0u;
        double acc = 0.0;
        for (size_t v = 0u; v < V; v++) {
            acc += exp(((double)logits[v] - mx) / temperature);
            if (u <= acc) { pick = v; break; }
            pick = v;
        }
        out[i] = (uint8_t)pick;
        wubu_step_token(m, &st, out[i], logits);
    }
    if (out_len) *out_len = n_new;
    free(logits);
    wubu_state_free(&st);
    return 0;
}

static int continual_apply_step(WuBuModel *shadow, const double *grad,
                                const WuBuContinualCfg *cfg, uint64_t opt_step)
{
    if (!shadow || !grad || !cfg) return -1;
    if (!shadow->opt_m) shadow->opt_m = (float *)calloc(shadow->n_params, sizeof(float));
    if (!shadow->opt_v) shadow->opt_v = (float *)calloc(shadow->n_params, sizeof(float));
    if (!shadow->opt_m || !shadow->opt_v) return -2;

    double gnorm2 = 0.0;
    for (size_t i = 0u; i < shadow->n_params; i++) {
        if (!isfinite(grad[i])) return -3;
        gnorm2 += grad[i] * grad[i];
    }
    double gnorm = sqrt(gnorm2);
    double gscale = 1.0;
    if (gnorm > cfg->grad_clip && gnorm > 0.0) gscale = cfg->grad_clip / gnorm;

    double bc1 = 1.0 - pow(cfg->adam_beta1, (double)opt_step);
    double bc2 = 1.0 - pow(cfg->adam_beta2, (double)opt_step);
    if (!(bc1 > 0.0) || !(bc2 > 0.0)) return -4;

    for (size_t i = 0u; i < shadow->n_params; i++) {
        double g = grad[i] * gscale;
        double m = cfg->adam_beta1 * (double)shadow->opt_m[i] +
                   (1.0 - cfg->adam_beta1) * g;
        double v = cfg->adam_beta2 * (double)shadow->opt_v[i] +
                   (1.0 - cfg->adam_beta2) * g * g;
        shadow->opt_m[i] = (float)m;
        shadow->opt_v[i] = (float)v;
        double mhat = m / bc1;
        double vhat = v / bc2;
        double delta = cfg->lr * mhat / (sqrt(vhat) + cfg->adam_eps);
        delta = continual_clamp(delta, -cfg->max_param_delta, cfg->max_param_delta);
        double updated = (double)shadow->params[i] - delta;
        if (!isfinite(updated)) return -5;
        shadow->params[i] = (float)updated;
    }
    return 0;
}

static void continual_commit_shadow(WuBuModel *live, WuBuModel *shadow)
{
    wubu_free(live);
    *live = *shadow;
    memset(shadow, 0, sizeof(*shadow));
}

static void continual_reject_result(WuBuContinualResult *out,
                                    const WuBuContinualCfg *cfg,
                                    const WuBuModel *m,
                                    const char *reason,
                                    bool untrusted, bool secret,
                                    bool malformed, bool reward)
{
    memset(out, 0, sizeof(*out));
    out->rejected_untrusted = untrusted;
    out->rejected_secret = secret;
    out->rejected_malformed = malformed;
    out->rejected_reward = reward;
    out->target_bpc_before = (double)NAN;
    out->target_bpc_after = (double)NAN;
    out->canary_bpc_before = (double)NAN;
    out->canary_bpc_after = (double)NAN;
    out->locality_bpc_before = (double)NAN;
    out->locality_bpc_after = (double)NAN;
    out->locality_evaluated = false;
    out->locality_ok = false;
    out->kl_anchor = (double)NAN;
    out->max_bn2_before = (double)NAN;
    out->max_bn2_after = (double)NAN;
    out->params_before = m ? m->n_params : 0u;
    out->params_after = m ? m->n_params : 0u;
    out->state_hash_before = wubu_continual_state_hash(m);
    out->state_hash_after = out->state_hash_before;
    out->weight_drift = 0u;
    if (reason && WUBU_CONTINUAL_TRAIN_REASON_MAX > 0u)
        snprintf(out->reason, sizeof(out->reason), "%s", reason);
    (void)cfg;
}


static int continual_scale_internal(WuBuModel *m,
                                    const WuBuContinualCfg *cfg,
                                    const uint8_t *target, size_t target_len,
                                    const uint8_t *canary, size_t canary_len,
                                    const uint8_t *locality, size_t locality_len,
                                    WuBuContinualSession *session,
                                    WuBuContinualResult *out)
{
    if (!m || !cfg || !target || !canary || !session || !out)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (cfg->scale_cfg.mode == WUBU_SCALE_MODE_OFF) return WUBU_CONTINUAL_TRAIN_OK;

    out->scale_locality_ok = false;
    bool locality_active = (locality != NULL);
    if (!isfinite(out->target_bpc_after) || !isfinite(out->canary_bpc_after)) {
        double t = 0.0, c = 0.0, cbn2 = 0.0;
        if (continual_eval_target_bpc(m, target, target_len,
                                      cfg->max_seq_tokens, &t, NULL) != 0 ||
            continual_eval_canary_bpc(m, canary, canary_len, &c, &cbn2) != 0)
            return WUBU_CONTINUAL_TRAIN_ERR_EVAL;
        out->target_bpc_after = t;
        out->canary_bpc_after = c;
        if (!isfinite(out->max_bn2_after) || cbn2 > out->max_bn2_after)
            out->max_bn2_after = cbn2;
    }
    double scale_locality_before = (double)NAN;
    if (locality_active) {
        if (!isfinite(out->locality_bpc_after)) {
            double lb = 0.0, lbn2 = 0.0;
            if (continual_eval_canary_bpc(m, locality, locality_len,
                                          &lb, &lbn2) != 0)
                return WUBU_CONTINUAL_TRAIN_ERR_EVAL;
            out->locality_bpc_after = lb;
            if (!isfinite(out->locality_bpc_before))
                out->locality_bpc_before = lb;
            out->locality_evaluated = true;
            if (!isfinite(out->max_bn2_after) || lbn2 > out->max_bn2_after)
                out->max_bn2_after = lbn2;
        }
        scale_locality_before = out->locality_bpc_after;
    }

    const WuBuScaleConfig *scfg = &cfg->scale_cfg;
    const bool calibrated = scfg->calibrate;
    size_t telemetry_bytes = cfg->scale_telemetry_bytes;
    size_t grad_bytes = cfg->scale_grad_bytes;
    if (calibrated) {
        if (scfg->baseline_probe_bytes > 0u)
            telemetry_bytes = scfg->baseline_probe_bytes;
        if (scfg->baseline_grad_bytes > 0u)
            grad_bytes = scfg->baseline_grad_bytes;
        bool refresh = !session->scale_baseline.valid;
        if (!refresh && scfg->baseline_refresh_every > 0u &&
            session->scale_observations >= (uint64_t)scfg->baseline_refresh_every)
            refresh = true;
        if (refresh) {
            WuBuPhysicsTracker cal_tracker;
            wubu_physics_tracker_init(&cal_tracker);
            if (wubu_scale_calibrate(m, canary, canary_len, scfg,
                                     &cal_tracker,
                                     &session->scale_baseline) != 0)
                session->scale_baseline.valid = false;
            session->scale_observations = 0u;
        }
    }

    WuBuPhysicsTelemetry tel;
    memset(&tel, 0, sizeof(tel));
    if (wubu_physics_telemetry(m, canary, canary_len,
                               telemetry_bytes, grad_bytes,
                               &session->scale_tracker, &tel) != 0)
        return WUBU_CONTINUAL_TRAIN_OK;
    session->scale_live_telemetry = tel;
    session->scale_live_telemetry_valid = true;
    session->scale_effective_cfg = *scfg;
    session->scale_config_valid = true;

    WuBuScaleDecision dec = calibrated
        ? wubu_scale_decide_calibrated(m, scfg, &tel, &session->scale_baseline)
        : wubu_scale_decide(m, scfg, &tel);
    if (calibrated && session->scale_observations < UINT64_MAX)
        session->scale_observations++;
    if (dec.kind == WUBU_SCALE_HOLD) return WUBU_CONTINUAL_TRAIN_OK;

    out->scale_attempted = true;
    if (!locality_active)
        out->scale_locality_ok = true;
    WuBuModel scale_shadow;
    memset(&scale_shadow, 0, sizeof(scale_shadow));
    if (wubu_model_snapshot_alloc(&scale_shadow, m) != 0) {
        out->scale_rolled_back = true;
        session->scale_rollbacks++;
        snprintf(out->scale_reason, sizeof(out->scale_reason),
                 "scale snapshot allocation failed");
        return WUBU_CONTINUAL_TRAIN_OK;
    }

    WuBuScaleDecision eff;
    memset(&eff, 0, sizeof(eff));
    double scale_canary_before = out->canary_bpc_after;
    double scale_target_before = out->target_bpc_after;
    double scale_bn2_before = out->max_bn2_after;
    out->scale_target_bpc_before = scale_target_before;
    out->scale_canary_bpc_before = scale_canary_before;
    if (locality_active)
        out->scale_locality_bpc_before = scale_locality_before;
    int src = wubu_scale_apply(&scale_shadow, &dec, &cfg->scale_cfg,
                               canary, canary_len, &eff);
    snprintf(out->scale_reason, sizeof(out->scale_reason), "%s",
             eff.reason[0] ? eff.reason : "scale guard rolled back");

    double scale_canary_after = (double)NAN;
    double scale_target_after = (double)NAN;
    double scale_locality_after = (double)NAN;
    double scale_bn2_after = scale_bn2_before;
    bool scale_ok = (src == 0 && eff.kind != WUBU_SCALE_HOLD);
    if (scale_ok) {
        bool eval_ok =
            continual_eval_canary_bpc(&scale_shadow, canary, canary_len,
                                      &scale_canary_after, &scale_bn2_after) == 0 &&
            continual_eval_target_bpc(&scale_shadow, target, target_len,
                                      cfg->max_seq_tokens,
                                      &scale_target_after, NULL) == 0 &&
            continual_model_finite(&scale_shadow) &&
            isfinite(scale_canary_after) && isfinite(scale_target_after);
        if (eval_ok && locality_active) {
            double lbn2 = 0.0;
            if (continual_eval_canary_bpc(&scale_shadow, locality, locality_len,
                                          &scale_locality_after, &lbn2) != 0 ||
                !isfinite(scale_locality_after))
                eval_ok = false;
            else if (lbn2 > scale_bn2_after)
                scale_bn2_after = lbn2;
        }
        bool locality_ok = !locality_active ||
            (isfinite(scale_locality_after) &&
             scale_locality_after <=
                 scale_locality_before + cfg->max_locality_regression);
        scale_ok = eval_ok &&
            scale_canary_after <=
                scale_canary_before + cfg->max_canary_regression &&
            scale_target_after <=
                scale_target_before + cfg->max_scale_target_regression &&
            locality_ok &&
            scale_bn2_after < cfg->max_bn2_ceiling;
        if (!eval_ok)
            snprintf(out->scale_reason, sizeof(out->scale_reason),
                     "post-scale evaluation failed");
        else if (!scale_ok)
            snprintf(out->scale_reason, sizeof(out->scale_reason),
                     "scale verify rejected: canary %.6f->%.6f locality %.6f->%.6f target %.6f->%.6f bn2 %.6f ceiling %.6f",
                     scale_canary_before, scale_canary_after,
                     scale_locality_before, scale_locality_after,
                     scale_target_before, scale_target_after,
                     scale_bn2_after, cfg->max_bn2_ceiling);
    }
    out->scale_target_bpc_after = scale_target_after;
    out->scale_canary_bpc_after = scale_canary_after;
    out->scale_locality_bpc_after = scale_locality_after;
    out->scale_max_bn2_after = scale_bn2_after;

    if (scale_ok) {
        bool grow = (eff.kind == WUBU_SCALE_GROW_LOOP ||
                     eff.kind == WUBU_SCALE_GROW_FFN ||
                     eff.kind == WUBU_SCALE_GROW_BALL);
        bool shrink = (eff.kind == WUBU_SCALE_SHRINK_LOOP ||
                       eff.kind == WUBU_SCALE_SHRINK_FFN ||
                       eff.kind == WUBU_SCALE_SHRINK_BALL);
        continual_commit_shadow(m, &scale_shadow);
        out->scale_committed = true;
        out->scale_grow = grow;
        out->scale_shrink = shrink;
        if (grow) session->scale_grows++;
        if (shrink) session->scale_shrinks++;
        out->params_after = m->n_params;
        out->state_hash_after = wubu_continual_state_hash(m);
        if (scale_canary_after > out->canary_bpc_after)
            out->canary_bpc_after = scale_canary_after;
        if (locality_active) {
            out->locality_bpc_after = scale_locality_after;
            out->locality_evaluated = true;
            out->scale_locality_ok = isfinite(scale_locality_after) &&
                scale_locality_after <=
                    scale_locality_before + cfg->max_locality_regression;
        }
        if (scale_target_after < out->target_bpc_after)
            out->target_bpc_after = scale_target_after;
        if (scale_bn2_after > out->max_bn2_after)
            out->max_bn2_after = scale_bn2_after;
        out->weight_drift = 0u;
    } else {
        if (locality_active)
            out->scale_locality_ok = isfinite(scale_locality_after) &&
                scale_locality_after <=
                    scale_locality_before + cfg->max_locality_regression;
        wubu_model_snapshot_free(&scale_shadow);
        out->scale_rolled_back = true;
        session->scale_rollbacks++;
    }
    return WUBU_CONTINUAL_TRAIN_OK;
}

int wubu_continual_interact(WuBuModel *m,
                            const WuBuContinualCfg *cfg,
                            const WuBuContinualInteraction *interaction,
                            const uint8_t *canary, size_t canary_len,
                            const uint8_t *locality, size_t locality_len,
                            WuBuContinualSession *session,
                            WuBuContinualResult *out)
{
    if (!m || !cfg || !interaction || !canary || !out)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (locality != NULL && locality_len == 0u)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    bool locality_active = (locality != NULL);
    int vrc = wubu_continual_train_validate_cfg(cfg);
    if (vrc != WUBU_CONTINUAL_TRAIN_OK) return vrc;
    if (!m->params || m->n_params == 0u)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!session) {
        static WuBuContinualSession local_session;
        static bool local_ready = false;
        if (!local_ready) {
            wubu_continual_session_init(&local_session);
            local_ready = true;
        }
        session = &local_session;
    }

    char reason[WUBU_CONTINUAL_TRAIN_REASON_MAX];
    bool untrusted = false, secret = false, malformed = false, reward = false;
    if (!wubu_continual_admit(cfg, interaction, reason, sizeof(reason),
                              &untrusted, &secret, &malformed, &reward)) {
        continual_reject_result(out, cfg, m, reason,
                                untrusted, secret, malformed, reward);
        session->rejected++;
        if (untrusted) session->rejected_untrusted++;
        if (secret) session->rejected_secret++;
        if (malformed) session->rejected_malformed++;
        if (reward) session->rejected_reward++;
        int lrc = continual_ledger_append(session, interaction, out);
        if (lrc != WUBU_CONTINUAL_TRAIN_OK) {
            snprintf(out->reason, sizeof(out->reason), "ledger append failed");
            return lrc;
        }
        return WUBU_CONTINUAL_TRAIN_OK;
    }

    memset(out, 0, sizeof(*out));
    out->admitted = true;
    out->target_bpc_before = (double)NAN;
    out->target_bpc_after = (double)NAN;
    out->canary_bpc_before = (double)NAN;
    out->canary_bpc_after = (double)NAN;
    out->locality_bpc_before = (double)NAN;
    out->locality_bpc_after = (double)NAN;
    out->locality_evaluated = false;
    out->locality_ok = false;
    out->kl_anchor = (double)NAN;
    out->max_bn2_before = (double)NAN;
    out->max_bn2_after = (double)NAN;
    out->scale_target_bpc_before = (double)NAN;
    out->scale_target_bpc_after = (double)NAN;
    out->scale_canary_bpc_before = (double)NAN;
    out->scale_canary_bpc_after = (double)NAN;
    out->scale_locality_bpc_before = (double)NAN;
    out->scale_locality_bpc_after = (double)NAN;
    out->scale_max_bn2_after = (double)NAN;
    out->params_before = m->n_params;
    out->params_after = m->n_params;
    out->state_hash_before = wubu_continual_state_hash(m);
    out->state_hash_after = out->state_hash_before;
    session->admitted++;

    size_t target_len = interaction->payload_len;
    if (interaction->response_len > 0u) {
        if (target_len > SIZE_MAX - interaction->response_len - 2u)
            return WUBU_CONTINUAL_TRAIN_ERR_ARG;
        target_len += interaction->response_len + 2u;
    }
    uint8_t *target = (uint8_t *)malloc(target_len);
    if (!target) return WUBU_CONTINUAL_TRAIN_ERR_NOMEM;
    memcpy(target, interaction->payload, interaction->payload_len);
    if (interaction->response_len > 0u) {
        target[interaction->payload_len] = '\n';
        memcpy(target + interaction->payload_len + 1u,
               interaction->response, interaction->response_len);
        target[interaction->payload_len + 1u + interaction->response_len] = '\0';
    }

    double target_before = 0.0, target_bn2_before = 0.0;
    double canary_before = 0.0, canary_bn2_before = 0.0;
    double locality_before = 0.0, locality_bn2_before = 0.0;
    if (continual_eval_target_bpc(m, target, target_len, cfg->max_seq_tokens,
                                  &target_before, &target_bn2_before) != 0 ||
        continual_eval_canary_bpc(m, canary, canary_len,
                                  &canary_before, &canary_bn2_before) != 0 ||
        (locality_active &&
         continual_eval_canary_bpc(m, locality, locality_len,
                                   &locality_before, &locality_bn2_before) != 0)) {
        free(target);
        snprintf(out->reason, sizeof(out->reason), "rollback: pre-update evaluation failed");
        out->rolled_back = true;
        session->rolled_back++;
        out->state_hash_after = wubu_continual_state_hash(m);
        int lrc = continual_ledger_append(session, interaction, out);
        if (lrc != WUBU_CONTINUAL_TRAIN_OK) {
            snprintf(out->reason, sizeof(out->reason), "ledger append failed");
            return lrc;
        }
        return WUBU_CONTINUAL_TRAIN_OK;
    }
    out->target_bpc_before = target_before;
    out->canary_bpc_before = canary_before;
    if (locality_active) {
        out->locality_bpc_before = locality_before;
        out->locality_evaluated = true;
    }
    double max_bn2_before = target_bn2_before > canary_bn2_before
                          ? target_bn2_before : canary_bn2_before;
    if (locality_active && locality_bn2_before > max_bn2_before)
        max_bn2_before = locality_bn2_before;
    out->max_bn2_before = max_bn2_before;
    if (!(max_bn2_before < cfg->max_bn2_ceiling)) {
        free(target);
        snprintf(out->reason, sizeof(out->reason),
                 "rollback: pre-update max_bn2 %.6f >= ceiling %.6f",
                 max_bn2_before, cfg->max_bn2_ceiling);
        out->rolled_back = true;
        session->rolled_back++;
        out->state_hash_after = wubu_continual_state_hash(m);
        int lrc = continual_ledger_append(session, interaction, out);
        if (lrc != WUBU_CONTINUAL_TRAIN_OK) {
            snprintf(out->reason, sizeof(out->reason), "ledger append failed");
            return lrc;
        }
        return WUBU_CONTINUAL_TRAIN_OK;
    }

    WuBuModel shadow;
    memset(&shadow, 0, sizeof(shadow));
    if (wubu_model_snapshot_alloc(&shadow, m) != 0) {
        free(target);
        return WUBU_CONTINUAL_TRAIN_ERR_NOMEM;
    }

    size_t T = target_len - 1u;
    if (cfg->max_seq_tokens > 0u && T > cfg->max_seq_tokens) T = cfg->max_seq_tokens;
    if (T > (size_t)m->cfg.ctx_len) T = (size_t)m->cfg.ctx_len;
    const size_t V = (size_t)m->cfg.vocab_size;
    const uint32_t loops = (m->cfg.n_loops > 0u) ? (uint32_t)m->cfg.n_loops : 1u;

    /* Resolve the update rule.  The ICL-strength probe measures whether the
     * demonstration-conditioned teacher beats the student on a held-out demo
     * tail; SDFT/iSDFT run only when that gap clears the configured threshold,
     * otherwise the update falls back to SFT with the KL anchor. */
    int mode = cfg->update_mode;
    if (mode != WUBU_CONTINUAL_UPDATE_SFT && cfg->icl_probe_enabled) {
        double gap = 0.0, snll = 0.0, tnll = 0.0;
        if (wubu_continual_icl_probe(m, cfg,
                                     (const uint8_t *)interaction->payload,
                                     interaction->payload_len,
                                     (const uint8_t *)interaction->response,
                                     interaction->response_len,
                                     &gap, &snll, &tnll) ==
            WUBU_CONTINUAL_TRAIN_OK) {
            out->icl_probe_evaluated = true;
            out->icl_gap = gap;
            out->icl_student_nll = snll;
            out->icl_teacher_nll = tnll;
            out->icl_probe_passed = (gap >= cfg->icl_gap_threshold);
        } else {
            out->icl_probe_evaluated = false;
            out->icl_probe_passed = false;
        }
        if (!out->icl_probe_passed) mode = WUBU_CONTINUAL_UPDATE_SFT;
    }
    out->update_mode_used = mode;

    const uint8_t *work_seq = target;
    size_t work_T = T;
    size_t sdft_seq_len = 0u, sdft_tlen = 0u, sdft_S = 0u, sdft_Ps = 0u;
    uint8_t *sdft_seq = NULL;
    uint8_t *sdft_mask = NULL;
    uint8_t *sdft_traj = NULL;
    uint8_t *sdft_tctx = NULL;
    float *sdft_teacher = NULL;
    float *sdft_student = NULL;
    float *sdft_qstar = NULL;
    float *tfull_logits = NULL;

    if (mode != WUBU_CONTINUAL_UPDATE_SFT) {
        const size_t P = interaction->payload_len;
        const size_t D = interaction->response_len;
        const uint8_t *prompt = (const uint8_t *)interaction->payload;
        const uint8_t *demo = (const uint8_t *)interaction->response;
        size_t cap = (size_t)m->cfg.ctx_len;
        if (cap < 4u) cap = 4u;
        size_t S = cfg->sdft_max_tokens;
        if (S > cap / 2u) S = cap / 2u;
        if (S < 2u) S = 2u;
        size_t Ps = P;
        if (Ps + S > cap) Ps = (cap > S) ? cap - S : 1u;
        if (Ps == 0u) Ps = 1u;
        bool ok = (P > 0u && D > 0u && Ps > 0u);
        if (ok) {
            sdft_traj = (uint8_t *)malloc(S);
            size_t got = 0u;
            ok = sdft_traj &&
                 continual_sample_trajectory(m, prompt + (P - Ps), Ps, S,
                                             cfg->sdft_temperature,
                                             cfg->sdft_seed, sdft_traj, S,
                                             &got) == 0 && got == S;
            if (ok) {
                sdft_S = S;
                sdft_Ps = Ps;
                sdft_seq_len = Ps + S - 1u;
                sdft_seq = (uint8_t *)malloc(sdft_seq_len);
                sdft_mask = (uint8_t *)calloc(sdft_seq_len, 1u);
                sdft_teacher = (float *)malloc(sdft_seq_len * V * sizeof(float));
                sdft_student = (float *)malloc(sdft_seq_len * V * sizeof(float));
                sdft_qstar = (float *)malloc(sdft_seq_len * V * sizeof(float));
                ok = sdft_seq && sdft_mask && sdft_teacher &&
                     sdft_student && sdft_qstar;
            }
            if (ok) {
                memcpy(sdft_seq, prompt + (P - Ps), Ps);
                if (S > 1u) memcpy(sdft_seq + Ps, sdft_traj, S - 1u);
                for (size_t i = 0u; i < S; i++) sdft_mask[Ps - 1u + i] = 1u;
                size_t full_len = Ps + D + (S - 1u);
                sdft_tctx = (uint8_t *)malloc(full_len);
                ok = sdft_tctx != NULL;
                if (ok) {
                    memcpy(sdft_tctx, prompt + (P - Ps), Ps);
                    memcpy(sdft_tctx + Ps, demo, D);
                    if (S > 1u) memcpy(sdft_tctx + Ps + D, sdft_traj, S - 1u);
                    sdft_tlen = (full_len > cap) ? cap : full_len;
                    ok = sdft_tlen >= S;
                }
            }
            if (ok) tfull_logits = (float *)malloc(sdft_tlen * V * sizeof(float));
            if (!tfull_logits) ok = false;
            if (ok) {
                work_seq = sdft_seq;
                work_T = sdft_seq_len;
                out->sdft_sampled_tokens = S;
            }
        }
        if (!ok) {
            mode = WUBU_CONTINUAL_UPDATE_SFT;
            out->update_mode_used = mode;
            work_seq = target;
            work_T = T;
            free(sdft_traj); sdft_traj = NULL;
            free(sdft_seq); sdft_seq = NULL;
            free(sdft_mask); sdft_mask = NULL;
            free(sdft_teacher); sdft_teacher = NULL;
            free(sdft_student); sdft_student = NULL;
            free(sdft_qstar); sdft_qstar = NULL;
            free(sdft_tctx); sdft_tctx = NULL;
            free(tfull_logits); tfull_logits = NULL;
            sdft_seq_len = 0u; sdft_tlen = 0u;
        }
    }

    float *anchor_logits = (float *)malloc(work_T * V * sizeof(float));
    double *grad_ce = (double *)calloc(m->n_params, sizeof(double));
    double *grad_kl = (double *)calloc(m->n_params, sizeof(double));
    double *grad_total = (double *)calloc(m->n_params, sizeof(double));
    double *grad_sd = (double *)calloc(m->n_params, sizeof(double));
    if (work_T < 2u || !anchor_logits || !grad_ce || !grad_kl ||
        !grad_total || !grad_sd ||
        wubu_seq_logits_all(m, work_seq, work_T, loops, anchor_logits) != 0) {
        free(anchor_logits); free(grad_ce); free(grad_kl); free(grad_total);
        free(grad_sd); free(sdft_traj); free(sdft_seq); free(sdft_mask);
        free(sdft_teacher); free(sdft_student); free(sdft_qstar);
        free(sdft_tctx); free(tfull_logits);
        wubu_model_snapshot_free(&shadow);
        free(target);
        snprintf(out->reason, sizeof(out->reason), "rollback: anchor logits unavailable");
        out->rolled_back = true;
        session->rolled_back++;
        out->state_hash_after = wubu_continual_state_hash(m);
        int lrc = continual_ledger_append(session, interaction, out);
        if (lrc != WUBU_CONTINUAL_TRAIN_OK) {
            snprintf(out->reason, sizeof(out->reason), "ledger append failed");
            return lrc;
        }
        return WUBU_CONTINUAL_TRAIN_OK;
    }

    bool shadow_ok = true;
    double kl_last = 0.0;
    double sd_kl_last = 0.0;
    double max_bn2_seen = max_bn2_before;
    float *base_params = NULL;
    const uint64_t base_step = shadow.step;
    bool can_retry = locality_active && shadow.opt_m == NULL;
    if (can_retry) {
        base_params = (float *)malloc(m->n_params * sizeof(float));
        if (base_params) {
            memcpy(base_params, shadow.params, m->n_params * sizeof(float));
        } else {
            can_retry = false;
        }
    }
    double lr_scale = 1.0;
    for (int attempt = 0; attempt < 5; attempt++) {
        if (attempt > 0) {
            memcpy(shadow.params, base_params, m->n_params * sizeof(float));
            free(shadow.opt_m);
            free(shadow.opt_v);
            shadow.opt_m = NULL;
            shadow.opt_v = NULL;
            shadow.step = base_step;
            max_bn2_seen = max_bn2_before;
            kl_last = 0.0;
            sd_kl_last = 0.0;
            shadow_ok = true;
        }
        for (uint32_t step = 0u; step < cfg->adapt_steps && shadow_ok; step++) {
            memset(grad_ce, 0, m->n_params * sizeof(double));
            memset(grad_kl, 0, m->n_params * sizeof(double));
            memset(grad_total, 0, m->n_params * sizeof(double));
            memset(grad_sd, 0, m->n_params * sizeof(double));
            double bn2_ce = 0.0, bn2_kl = 0.0, kl_step = 0.0;
            double rw = interaction->reward;
            if (mode == WUBU_CONTINUAL_UPDATE_SFT) {
                double ce_loss = wubu_seq_forward_backward(&shadow, work_seq, work_T, grad_ce, &bn2_ce);
                double kl_loss = wubu_seq_distill_target_grad(
                    &shadow, work_seq, work_T, loops, anchor_logits, cfg->kl_temperature,
                    grad_kl, &bn2_kl, NULL, NULL, &kl_step);
                if (!isfinite(ce_loss) || !isfinite(kl_loss) || !isfinite(kl_step)) {
                    shadow_ok = false;
                    break;
                }
                for (size_t k = 0u; k < m->n_params; k++) {
                    grad_total[k] = rw * grad_ce[k] + cfg->kl_anchor * grad_kl[k];
                }
            } else {
                const uint8_t *tstart = sdft_tctx + ((sdft_Ps + interaction->response_len +
                                                      (sdft_S - 1u)) - sdft_tlen);
                if (wubu_seq_logits_all(&shadow, tstart, sdft_tlen, loops,
                                        tfull_logits) != 0) {
                    shadow_ok = false;
                    break;
                }
                memset(sdft_teacher, 0, sdft_seq_len * V * sizeof(float));
                for (size_t i = 0u; i < sdft_S; i++) {
                    memcpy(sdft_teacher + (sdft_Ps - 1u + i) * V,
                           tfull_logits + (sdft_tlen - sdft_S + i) * V,
                           V * sizeof(float));
                }
                double sd_loss = -1.0;
                double sd_kl_step = 0.0;
                double anchor_kl_step = 0.0;
                if (mode == WUBU_CONTINUAL_UPDATE_SDFT) {
                    sd_loss = wubu_seq_reverse_kl_grad(
                        &shadow, sdft_seq, sdft_seq_len, loops, sdft_teacher,
                        sdft_mask, cfg->sdft_temperature, grad_sd,
                        &bn2_ce, &sd_kl_step);
                } else {
                    if (wubu_seq_logits_all(&shadow, sdft_seq, sdft_seq_len, loops,
                                            sdft_student) != 0) {
                        shadow_ok = false;
                        break;
                    }
                    for (size_t t = 0u; t < sdft_seq_len; t++) {
                        if (!sdft_mask[t])
                            memcpy(sdft_teacher + t * V, sdft_student + t * V,
                                   V * sizeof(float));
                    }
                    double mean_lambda = 0.0;
                    if (wubu_continual_isdft_target(
                            sdft_student, sdft_teacher, sdft_mask,
                            sdft_seq_len, V, cfg->isdft_rho,
                            cfg->isdft_bisect_steps, sdft_qstar,
                            &mean_lambda) != WUBU_CONTINUAL_TRAIN_OK) {
                        shadow_ok = false;
                        break;
                    }
                    (void)mean_lambda;
                    sd_loss = wubu_seq_distill_target_grad(
                        &shadow, sdft_seq, sdft_seq_len, loops, sdft_qstar,
                        cfg->sdft_temperature, grad_sd, &bn2_ce, NULL, NULL,
                        &sd_kl_step);
                }
                double anchor_loss = wubu_seq_distill_target_grad(
                    &shadow, work_seq, work_T, loops, anchor_logits,
                    cfg->kl_temperature, grad_kl, &bn2_kl, NULL, NULL,
                    &anchor_kl_step);
                if (!isfinite(sd_loss) || !isfinite(anchor_loss) ||
                    !isfinite(anchor_kl_step)) {
                    shadow_ok = false;
                    break;
                }
                sd_kl_last = sd_kl_step;
                kl_step = anchor_kl_step;
                for (size_t k = 0u; k < m->n_params; k++) {
                    grad_total[k] = rw * grad_sd[k] + cfg->kl_anchor * grad_kl[k];
                }
            }
            kl_last = kl_step;
            if (bn2_ce > max_bn2_seen) max_bn2_seen = bn2_ce;
            if (bn2_kl > max_bn2_seen) max_bn2_seen = bn2_kl;
            WuBuContinualCfg scfg = *cfg;
            scfg.lr = cfg->lr * lr_scale;
            if (continual_apply_step(&shadow, grad_total, &scfg,
                                     shadow.step + 1u) != 0) {
                shadow_ok = false;
                break;
            }
            shadow.step++;
            if (!continual_model_finite(&shadow)) {
                shadow_ok = false;
                break;
            }
        }
        if (!shadow_ok || !can_retry) break;
        double loc_bpc = 0.0, loc_bn2 = 0.0;
        if (continual_eval_canary_bpc(&shadow, locality, locality_len,
                                      &loc_bpc, &loc_bn2) != 0 ||
            !isfinite(loc_bpc))
            break;
        const double violation =
            loc_bpc - (locality_before + cfg->max_locality_regression);
        if (violation <= 0.0) break;
        /* Only search a smaller step for a marginal locality overshoot; a
         * clear regression must be rejected by the gate, not retried away. */
        if (violation > 1e-2 || attempt == 4) break;
        lr_scale *= 0.5;
    }
    out->sdft_reverse_kl = sd_kl_last;
    free(base_params);
    out->sdft_reverse_kl = sd_kl_last;

    double target_after = (double)NAN, canary_after = (double)NAN;
    double locality_after = (double)NAN;
    double target_bn2_after = 0.0, canary_bn2_after = 0.0;
    double locality_bn2_after = 0.0;
    double kl_final = (double)NAN;
    if (shadow_ok) {
        float *shadow_logits = (float *)malloc(T * V * sizeof(float));
        if (!shadow_logits ||
            wubu_seq_logits_all(&shadow, target, T, loops, shadow_logits) != 0 ||
            continual_eval_target_bpc(&shadow, target, target_len,
                                      cfg->max_seq_tokens,
                                      &target_after, &target_bn2_after) != 0 ||
            continual_eval_canary_bpc(&shadow, canary, canary_len,
                                      &canary_after, &canary_bn2_after) != 0 ||
            (locality_active &&
             continual_eval_canary_bpc(&shadow, locality, locality_len,
                                       &locality_after, &locality_bn2_after) != 0)) {
            shadow_ok = false;
        } else {
            kl_final = continual_kl_logits(shadow_logits, anchor_logits, T, V);
            if (!isfinite(kl_final)) shadow_ok = false;
        }
        free(shadow_logits);
    }

    double max_bn2_after = max_bn2_seen;
    if (target_bn2_after > max_bn2_after) max_bn2_after = target_bn2_after;
    if (canary_bn2_after > max_bn2_after) max_bn2_after = canary_bn2_after;
    if (locality_active && locality_bn2_after > max_bn2_after)
        max_bn2_after = locality_bn2_after;
    out->max_bn2_after = max_bn2_after;
    out->kl_anchor = isfinite(kl_final) ? kl_final : kl_last;

    bool target_win = false, canary_ok = false, kl_ok = false;
    bool locality_ok = !locality_active;
    bool ball_ok = false, finite_ok = false;
    if (shadow_ok) {
        finite_ok = continual_model_finite(&shadow) &&
                    isfinite(target_after) && isfinite(canary_after) &&
                    isfinite(target_before) && isfinite(canary_before) &&
                    isfinite(kl_final) && isfinite(max_bn2_after) &&
                    (!locality_active ||
                     (isfinite(locality_after) && isfinite(locality_before)));
        target_win = finite_ok &&
                     (target_after < target_before - cfg->min_target_gain);
        canary_ok = finite_ok &&
                    (canary_after <= canary_before + cfg->max_canary_regression);
        locality_ok = !locality_active ||
                    (finite_ok &&
                     locality_after <=
                         locality_before + cfg->max_locality_regression);
        kl_ok = finite_ok && (kl_final <= cfg->max_kl);
        ball_ok = finite_ok && (max_bn2_after < cfg->max_bn2_ceiling);
    }
    out->locality_ok = locality_ok;

    int hebb_storage_rc = WUBU_CONTINUAL_TRAIN_OK;
    if (shadow_ok && finite_ok && target_win && canary_ok && locality_ok &&
        kl_ok && ball_ok) {
        out->target_bpc_after = target_after;
        out->canary_bpc_after = canary_after;
        if (locality_active) out->locality_bpc_after = locality_after;
        continual_commit_shadow(m, &shadow);
        out->committed = true;
        out->params_after = m->n_params;
        out->state_hash_after = wubu_continual_state_hash(m);
        out->weight_drift = 0u;
        if (locality_active)
            snprintf(out->reason, sizeof(out->reason),
                     "committed: target %.6f -> %.6f, canary %.6f -> %.6f, "
                     "locality %.6f -> %.6f",
                     target_before, target_after, canary_before, canary_after,
                     locality_before, locality_after);
        else
            snprintf(out->reason, sizeof(out->reason),
                     "committed: target %.6f -> %.6f, canary %.6f -> %.6f",
                     target_before, target_after, canary_before, canary_after);
        session->committed++;
        if (cfg->hebb_enabled) {
            if (wubu_continual_session_bind_hebb(session, cfg,
                                                 m->cfg.vocab_size) !=
                WUBU_CONTINUAL_TRAIN_OK) {
                hebb_storage_rc = WUBU_CONTINUAL_TRAIN_ERR_EVAL;
            } else if (session->hebb) {
                for (size_t i = 1u; i + 1u < target_len; i++) {
                    (void)wubu_hebb_learn_gated(session->hebb, target, i,
                                                target[i],
                                                cfg->hebb_cfg.gate);
                }
                if (cfg->hebb_path && cfg->hebb_path[0] != '\0' &&
                    wubu_hebb_save(session->hebb, cfg->hebb_path) != 0)
                    hebb_storage_rc = WUBU_CONTINUAL_TRAIN_ERR_LEDGER;
            }
        }
    } else {
        if (shadow_ok) {
            out->target_bpc_after = target_after;
            out->canary_bpc_after = canary_after;
            if (locality_active) out->locality_bpc_after = locality_after;
        }
        const char *why = "pre-update evaluation";
        if (shadow_ok) {
            if (!finite_ok) why = "non-finite shadow state";
            else if (!target_win) why = "target quality did not improve";
            else if (!canary_ok) why = "canary BPC regressed";
            else if (!locality_ok) why = "locality BPC regressed";
            else if (!kl_ok) why = "KL limit exceeded";
            else if (!ball_ok) why = "Riemannian interior ball ceiling exceeded";
        }
        if (!shadow_ok) {
            out->target_bpc_after = (double)NAN;
            out->canary_bpc_after = (double)NAN;
            out->locality_bpc_after = (double)NAN;
        }
        snprintf(out->reason, sizeof(out->reason), "rollback: %s", why);
        wubu_model_snapshot_free(&shadow);
        out->rolled_back = true;
        out->params_after = m->n_params;
        out->state_hash_after = wubu_continual_state_hash(m);
        out->weight_drift = 0u;
        session->rolled_back++;
    }

    free(anchor_logits);
    free(grad_ce);
    free(grad_kl);
    free(grad_total);
    free(grad_sd);
    free(sdft_traj);
    free(sdft_seq);
    free(sdft_mask);
    free(sdft_teacher);
    free(sdft_student);
    free(sdft_qstar);
    free(sdft_tctx);
    free(tfull_logits);

    if (out->committed && cfg->scale_enabled &&
        cfg->scale_cfg.mode != WUBU_SCALE_MODE_OFF)
        (void)continual_scale_internal(m, cfg, target, target_len,
                                       canary, canary_len,
                                       locality, locality_len, session, out);
    free(target);
    int lrc = continual_ledger_append(session, interaction, out);
    if (lrc != WUBU_CONTINUAL_TRAIN_OK) {
        snprintf(out->reason, sizeof(out->reason), "ledger append failed");
        return lrc;
    }
    if (hebb_storage_rc != WUBU_CONTINUAL_TRAIN_OK) {
        snprintf(out->reason, sizeof(out->reason),
                 "hebb sidecar load/save failed");
        return hebb_storage_rc;
    }
    return WUBU_CONTINUAL_TRAIN_OK;
}


int wubu_continual_scale(WuBuModel *m,
                         const WuBuContinualCfg *cfg,
                         const WuBuContinualInteraction *interaction,
                         const uint8_t *canary, size_t canary_len,
                         const uint8_t *locality, size_t locality_len,
                         WuBuContinualSession *session,
                         WuBuContinualResult *out)
{
    if (!m || !cfg || !interaction || !canary || !out)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (locality != NULL && locality_len == 0u)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    int vrc = wubu_continual_train_validate_cfg(cfg);
    if (vrc != WUBU_CONTINUAL_TRAIN_OK) return vrc;
    if (!m->params || m->n_params == 0u)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    if (!session) {
        static WuBuContinualSession local_session;
        static bool local_ready = false;
        if (!local_ready) {
            wubu_continual_session_init(&local_session);
            local_ready = true;
        }
        session = &local_session;
    }

    char reason[WUBU_CONTINUAL_TRAIN_REASON_MAX];
    bool untrusted = false, secret = false, malformed = false, reward = false;
    if (!wubu_continual_admit(cfg, interaction, reason, sizeof(reason),
                              &untrusted, &secret, &malformed, &reward)) {
        continual_reject_result(out, cfg, m, reason,
                                untrusted, secret, malformed, reward);
        session->rejected++;
        if (untrusted) session->rejected_untrusted++;
        if (secret) session->rejected_secret++;
        if (malformed) session->rejected_malformed++;
        if (reward) session->rejected_reward++;
        int lrc = continual_ledger_append(session, interaction, out);
        if (lrc != WUBU_CONTINUAL_TRAIN_OK) {
            snprintf(out->reason, sizeof(out->reason), "ledger append failed");
            return lrc;
        }
        return WUBU_CONTINUAL_TRAIN_OK;
    }

    memset(out, 0, sizeof(*out));
    out->admitted = true;
    out->target_bpc_before = (double)NAN;
    out->target_bpc_after = (double)NAN;
    out->canary_bpc_before = (double)NAN;
    out->canary_bpc_after = (double)NAN;
    out->locality_bpc_before = (double)NAN;
    out->locality_bpc_after = (double)NAN;
    out->locality_evaluated = false;
    out->locality_ok = false;
    out->kl_anchor = (double)NAN;
    out->max_bn2_before = (double)NAN;
    out->max_bn2_after = (double)NAN;
    out->scale_target_bpc_before = (double)NAN;
    out->scale_target_bpc_after = (double)NAN;
    out->scale_canary_bpc_before = (double)NAN;
    out->scale_canary_bpc_after = (double)NAN;
    out->scale_locality_bpc_before = (double)NAN;
    out->scale_locality_bpc_after = (double)NAN;
    out->scale_max_bn2_after = (double)NAN;
    out->params_before = m->n_params;
    out->params_after = m->n_params;
    out->state_hash_before = wubu_continual_state_hash(m);
    out->state_hash_after = out->state_hash_before;

    size_t target_len = interaction->payload_len;
    if (interaction->response_len > 0u)
        target_len += interaction->response_len + 2u;
    uint8_t *target = (uint8_t *)malloc(target_len);
    if (!target) return WUBU_CONTINUAL_TRAIN_ERR_NOMEM;
    memcpy(target, interaction->payload, interaction->payload_len);
    if (interaction->response_len > 0u) {
        target[interaction->payload_len] = '\n';
        memcpy(target + interaction->payload_len + 1u,
               interaction->response, interaction->response_len);
        target[interaction->payload_len + 1u + interaction->response_len] = '\0';
    }

    int rc = continual_scale_internal(m, cfg, target, target_len,
                                      canary, canary_len,
                                      locality, locality_len, session, out);
    free(target);
    int lrc = continual_ledger_append(session, interaction, out);
    if (lrc != WUBU_CONTINUAL_TRAIN_OK) {
        snprintf(out->reason, sizeof(out->reason), "ledger append failed");
        return lrc;
    }
    return rc;
}

static void continual_json_number(char *buf, size_t cap, double value)
{
    if (!isfinite(value))
        snprintf(buf, cap, "null");
    else
        snprintf(buf, cap, "%.9f", value);
}

int wubu_continual_write_report(const char *path,
                                const WuBuContinualSession *session,
                                const WuBuContinualResult *last)
{
    if (!path || path[0] == '\0' || !session || !last)
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    size_t plen = strlen(path);
    char *tmp = (char *)malloc(plen + 16u);
    if (!tmp) return WUBU_CONTINUAL_TRAIN_ERR_NOMEM;
    snprintf(tmp, plen + 16u, "%s.tmp", path);
    FILE *fp = fopen(tmp, "w");
    if (!fp) { free(tmp); return WUBU_CONTINUAL_TRAIN_ERR_ARG; }
    const WuBuScaleConfig *sc = &session->scale_effective_cfg;
    const WuBuPhysicsTelemetry *bt = &session->scale_baseline.tel;
    const WuBuPhysicsTelemetry *lt = &session->scale_live_telemetry;
    char loc_before[48], loc_after[48];
    char sloc_before[48], sloc_after[48];
    continual_json_number(loc_before, sizeof(loc_before), last->locality_bpc_before);
    continual_json_number(loc_after, sizeof(loc_after), last->locality_bpc_after);
    continual_json_number(sloc_before, sizeof(sloc_before),
                          last->scale_locality_bpc_before);
    continual_json_number(sloc_after, sizeof(sloc_after),
                          last->scale_locality_bpc_after);
    fprintf(fp,
            "{\"schema\":\"wubu.continual_train.report\","
            "\"session\":{\"admitted\":%llu,\"rejected\":%llu,"
            "\"committed\":%llu,\"rolled_back\":%llu,\"scale_grows\":%llu,"
            "\"scale_shrinks\":%llu,\"scale_rollbacks\":%llu},"
            "\"last\":{\"admitted\":%s,\"committed\":%s,\"rolled_back\":%s,"
            "\"target_bpc_before\":%.9f,\"target_bpc_after\":%.9f,"
            "\"canary_bpc_before\":%.9f,\"canary_bpc_after\":%.9f,"
            "\"locality_bpc_before\":%s,\"locality_bpc_after\":%s,"
            "\"locality_evaluated\":%s,\"locality_ok\":%s,"
            "\"kl_anchor\":%.9f,\"max_bn2_before\":%.9f,"
            "\"max_bn2_after\":%.9f,\"params_before\":%zu,"
            "\"params_after\":%zu,\"state_hash_before\":%llu,"
            "\"state_hash_after\":%llu,\"scale_grow\":%s,"
            "\"scale_shrink\":%s,\"scale_committed\":%s,"
            "\"scale_rolled_back\":%s,\"scale_locality_ok\":%s,"
            "\"scale_locality_bpc_before\":%s,"
            "\"scale_locality_bpc_after\":%s,\"reason\":\"%s\"},"
            "\"scale_calibration\":{\"calibrate\":%s,\"config_valid\":%s,"
            "\"baseline_valid\":%s,\"observations\":%llu,\"bpc_sustain\":%u,"
            "\"margins\":{\"rank_high_margin\":%.9f,\"rank_low_margin\":%.9f,"
            "\"entropy_high_margin\":%.9f,\"entropy_low_margin\":%.9f,"
            "\"fisher_high_factor\":%.9f,\"fisher_low_factor\":%.9f,"
            "\"bn2_margin\":%.9f,\"bpc_deviation\":%.9f,"
            "\"bpc_sustain_count\":%u,\"baseline_refresh_every\":%u,"
            "\"baseline_probe_bytes\":%zu,\"baseline_grad_bytes\":%zu},"
            "\"baseline\":{\"effective_rank_fraction\":%.9f,"
            "\"entropy\":%.9f,\"max_bn2\":%.9f,\"fisher_rao_trace\":%.9e,"
            "\"bpc\":%.9f,\"n_params\":%zu,\"captured_step\":%llu},"
            "\"live\":{\"effective_rank_fraction\":%.9f,"
            "\"entropy\":%.9f,\"max_bn2\":%.9f,\"fisher_rao_trace\":%.9e,"
            "\"bpc\":%.9f,\"n_params\":%zu,\"valid\":%s}}}\n",
            (unsigned long long)session->admitted,
            (unsigned long long)session->rejected,
            (unsigned long long)session->committed,
            (unsigned long long)session->rolled_back,
            (unsigned long long)session->scale_grows,
            (unsigned long long)session->scale_shrinks,
            (unsigned long long)session->scale_rollbacks,
            last->admitted ? "true" : "false",
            last->committed ? "true" : "false",
            last->rolled_back ? "true" : "false",
            last->target_bpc_before, last->target_bpc_after,
            last->canary_bpc_before, last->canary_bpc_after,
            loc_before, loc_after,
            last->locality_evaluated ? "true" : "false",
            last->locality_ok ? "true" : "false",
            last->kl_anchor, last->max_bn2_before, last->max_bn2_after,
            last->params_before, last->params_after,
            (unsigned long long)last->state_hash_before,
            (unsigned long long)last->state_hash_after,
            last->scale_grow ? "true" : "false",
            last->scale_shrink ? "true" : "false",
            last->scale_committed ? "true" : "false",
            last->scale_rolled_back ? "true" : "false",
            last->scale_locality_ok ? "true" : "false",
            sloc_before, sloc_after,
            last->reason,
            sc->calibrate ? "true" : "false",
            session->scale_config_valid ? "true" : "false",
            session->scale_baseline.valid ? "true" : "false",
            (unsigned long long)session->scale_baseline.observations,
            session->scale_baseline.bpc_sustain,
            sc->rank_high_margin, sc->rank_low_margin,
            sc->entropy_high_margin, sc->entropy_low_margin,
            sc->fisher_high_factor, sc->fisher_low_factor,
            sc->bn2_margin, sc->bpc_deviation,
            sc->bpc_sustain_count, sc->baseline_refresh_every,
            sc->baseline_probe_bytes, sc->baseline_grad_bytes,
            bt->effective_rank_fraction, bt->entropy, bt->max_bn2,
            bt->fisher_rao_trace, bt->bpc, bt->n_params,
            (unsigned long long)session->scale_baseline.captured_step,
            lt->effective_rank_fraction, lt->entropy, lt->max_bn2,
            lt->fisher_rao_trace, lt->bpc, lt->n_params,
            session->scale_live_telemetry_valid ? "true" : "false");
    if (fclose(fp) != 0) { remove(tmp); free(tmp); return WUBU_CONTINUAL_TRAIN_ERR_ARG; }
    if (rename(tmp, path) != 0) {
        remove(tmp);
        free(tmp);
        return WUBU_CONTINUAL_TRAIN_ERR_ARG;
    }
    free(tmp);
    return WUBU_CONTINUAL_TRAIN_OK;
}

WuBuLiveAdaptPolicyDecision
wubu_live_adapt_policy_decide(const WuBuLiveAdaptPolicyRequest *request)
{
    WuBuLiveAdaptPolicyDecision decision;
    decision.valid = true;
    decision.mode = WUBU_LIVE_ADAPT_READ_ONLY;
    decision.error = "";
    if (!request) {
        decision.valid = false;
        decision.error = "live adaptation policy request is NULL";
        return decision;
    }
    if (request->allow_ungated_live_adapt) {
        if (!request->live_mode) {
            decision.valid = false;
            decision.error = "--allow-ungated-live-adapt requires --live";
            return decision;
        }
        if (request->continual_train) {
            decision.valid = false;
            decision.error =
                "--allow-ungated-live-adapt cannot be combined with "
                "--continual-train";
            return decision;
        }
        decision.mode = WUBU_LIVE_ADAPT_UNGATED_OPT_IN;
        return decision;
    }
    if (request->live_mode && request->continual_train) {
        decision.mode = WUBU_LIVE_ADAPT_CONTINUAL_GATED;
        return decision;
    }
    return decision;
}
