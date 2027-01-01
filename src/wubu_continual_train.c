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
    float *anchor_logits = (float *)malloc(T * V * sizeof(float));
    double *grad_ce = (double *)calloc(m->n_params, sizeof(double));
    double *grad_kl = (double *)calloc(m->n_params, sizeof(double));
    double *grad_total = (double *)calloc(m->n_params, sizeof(double));
    if (T < 2u || !anchor_logits || !grad_ce || !grad_kl || !grad_total ||
        wubu_seq_logits_all(m, target, T, loops, anchor_logits) != 0) {
        free(anchor_logits); free(grad_ce); free(grad_kl); free(grad_total);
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
            shadow_ok = true;
        }
        for (uint32_t step = 0u; step < cfg->adapt_steps && shadow_ok; step++) {
            memset(grad_ce, 0, m->n_params * sizeof(double));
            memset(grad_kl, 0, m->n_params * sizeof(double));
            memset(grad_total, 0, m->n_params * sizeof(double));
            double bn2_ce = 0.0, bn2_kl = 0.0, kl_step = 0.0;
            double ce_loss = wubu_seq_forward_backward(&shadow, target, T, grad_ce, &bn2_ce);
            double kl_loss = wubu_seq_distill_target_grad(
                &shadow, target, T, loops, anchor_logits, cfg->kl_temperature,
                grad_kl, &bn2_kl, NULL, NULL, &kl_step);
            if (!isfinite(ce_loss) || !isfinite(kl_loss) || !isfinite(kl_step)) {
                shadow_ok = false;
                break;
            }
            kl_last = kl_step;
            if (bn2_ce > max_bn2_seen) max_bn2_seen = bn2_ce;
            if (bn2_kl > max_bn2_seen) max_bn2_seen = bn2_kl;
            double rw = interaction->reward;
            for (size_t k = 0u; k < m->n_params; k++) {
                grad_total[k] = rw * grad_ce[k] + cfg->kl_anchor * grad_kl[k];
            }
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
    free(base_params);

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
