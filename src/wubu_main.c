#include "wubu_model.h"
#include "wubu_omni.h"
#include "wubu_plato_key.h"
#include "wubu_kvfs.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint8_t *read_entire_file(const char *path, size_t *out_len)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); return NULL; }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    buf[sz] = 0;
    fclose(fp);
    *out_len = (size_t)sz;
    return buf;
}

typedef struct {
    bool           has_z_loss;
    double         z_loss;
    bool           has_opt_type;
    WuBuOptType    opt_type;
    bool           has_muon_lr;
    double         muon_lr;
    bool           has_muon_mom;
    double         muon_mom;
    bool           has_muon_ns_steps;
    int            muon_ns_steps;
    bool           has_schedule;
    WuBuLrSchedule schedule;
    bool           has_wsd_decay_frac;
    double         wsd_decay_frac;
    bool           has_rope_base;
    double         rope_base;
    bool           has_rope_scale;
    double         rope_scale;
} WuBuCliTrainOverrides;

static void apply_pretrain_overrides(WuBuConfig *cfg, const WuBuCliTrainOverrides *o)
{
    if (o->has_z_loss)           cfg->z_loss         = (float)o->z_loss;
    if (o->has_opt_type)         cfg->opt_type       = (uint32_t)o->opt_type;
    if (o->has_muon_lr)          cfg->muon_lr        = (float)o->muon_lr;
    if (o->has_muon_mom)         cfg->muon_beta      = (float)o->muon_mom;
    if (o->has_muon_ns_steps)    cfg->ns_steps       = (uint32_t)o->muon_ns_steps;
    if (o->has_schedule)         cfg->lr_schedule    = (uint32_t)o->schedule;
    if (o->has_wsd_decay_frac)   cfg->decay_frac     = (float)o->wsd_decay_frac;
    if (o->has_rope_base)        cfg->rope_base      = (float)o->rope_base;
    if (o->has_rope_scale)       cfg->ctx_scale      = (float)o->rope_scale;
}

static bool build_dist_peers(char *buf, size_t cap, const char *host, int port, int world)
{
    if (!host || !buf || cap == 0u) return false;
    size_t off = 0u;
    for (int i = 0; i < world; i++) {
        int n = snprintf(buf + off, cap - off, "%s%s:%d", i ? "," : "", host, port);
        if (n < 0 || (size_t)n >= cap - off) return false;
        off += (size_t)n;
    }
    return true;
}

typedef struct {
    int      has_window, has_c_init, has_c_min, has_c_max;
    int      has_temp, has_tbeta, has_nest_decay;
    uint32_t window;
    float    c_init, c_min, c_max, temp, tbeta, nest_decay;
} WuBuAttnOverrides;

static int any_attn_override(const WuBuAttnOverrides *o)
{
    return o->has_window || o->has_c_init || o->has_c_min || o->has_c_max ||
           o->has_temp || o->has_tbeta || o->has_nest_decay;
}

static void apply_attn_overrides(WuBuConfig *cfg, const WuBuAttnOverrides *o)
{
    if (o->has_window)     cfg->attn_window       = o->window;
    if (o->has_c_init)     cfg->attn_c_init       = o->c_init;
    if (o->has_c_min)      cfg->attn_c_min        = o->c_min;
    if (o->has_c_max)      cfg->attn_c_max        = o->c_max;
    if (o->has_temp)       cfg->attn_temp         = o->temp;
    if (o->has_tbeta)      cfg->attn_tangent_beta = o->tbeta;
    if (o->has_nest_decay) cfg->attn_nest_decay   = o->nest_decay;
}

typedef struct {
    int has_loop_curv_exp;    float    loop_curv_exp;
    int has_conf_readout_exp; float    conf_readout_exp;
    int has_curv_delta_res;
    int has_gyro_norm_clip;   float    gyro_norm_clip;
    int has_loop_exp_inject;
    int has_loop_early_eps;   float    loop_early_eps;
    int has_share_every2;
    int has_lm_rank;          uint32_t lm_rank;
    int has_loop_attn_res;
    int has_loop_emb_inject;  float    loop_emb_inject;
    int has_emb_unit_norm;
    int has_bigram_emb;
    int has_attn_diff;
    int has_patch_causal_ent;
    int has_patch_ent_ema;    float    patch_ent_ema;
    int has_patch_max_len;    uint32_t patch_max_len;
    int has_patch_min_len;    uint32_t patch_min_len;
    int has_patch_utf8_align;
    int has_patch_ws_bias;    float    patch_ws_bias;
    int has_patch_attn_pool;
    int has_mtp_seq;
    int has_mtp_depth_decay;  float    mtp_depth_decay;
} WuBuWave3Overrides;

static bool any_wave3_override(const WuBuWave3Overrides *o)
{
    return o->has_loop_curv_exp || o->has_conf_readout_exp || o->has_curv_delta_res ||
           o->has_gyro_norm_clip || o->has_loop_exp_inject || o->has_loop_early_eps ||
           o->has_share_every2 || o->has_lm_rank || o->has_loop_attn_res ||
           o->has_loop_emb_inject || o->has_emb_unit_norm || o->has_bigram_emb ||
           o->has_attn_diff || o->has_patch_causal_ent || o->has_patch_ent_ema ||
           o->has_patch_max_len || o->has_patch_min_len || o->has_patch_utf8_align ||
           o->has_patch_ws_bias || o->has_patch_attn_pool || o->has_mtp_seq ||
           o->has_mtp_depth_decay;
}

static void apply_wave3_overrides(WuBuConfig *cfg, const WuBuWave3Overrides *o)
{
    if (o->has_loop_curv_exp)    cfg->loop_curv_exp    = o->loop_curv_exp;
    if (o->has_conf_readout_exp) cfg->conf_readout_exp = o->conf_readout_exp;
    if (o->has_curv_delta_res)   cfg->curv_delta_res   = 1u;
    if (o->has_gyro_norm_clip)   cfg->gyro_norm_clip   = o->gyro_norm_clip;
    if (o->has_loop_exp_inject)  cfg->loop_exp_inject  = 1u;
    if (o->has_loop_early_eps)   cfg->loop_early_eps   = o->loop_early_eps;
    if (o->has_share_every2)     cfg->share_every2     = 1u;
    if (o->has_lm_rank)          cfg->lm_rank          = o->lm_rank;
    if (o->has_loop_attn_res)    cfg->loop_attn_res    = 1u;
    if (o->has_loop_emb_inject)  cfg->loop_emb_inject  = o->loop_emb_inject;
    if (o->has_emb_unit_norm)    cfg->emb_unit_norm    = 1u;
    if (o->has_bigram_emb)       cfg->bigram_emb       = 1u;
    if (o->has_attn_diff)        cfg->attn_diff        = 1u;
    if (o->has_patch_causal_ent) cfg->patch_causal_ent = 1u;
    if (o->has_patch_ent_ema)    cfg->patch_ent_ema    = o->patch_ent_ema;
    if (o->has_patch_max_len)    cfg->patch_max_len    = o->patch_max_len;
    if (o->has_patch_min_len)    cfg->patch_min_len    = o->patch_min_len;
    if (o->has_patch_utf8_align) cfg->patch_utf8_align = 1u;
    if (o->has_patch_ws_bias)    cfg->patch_ws_bias    = o->patch_ws_bias;
    if (o->has_patch_attn_pool)  cfg->patch_attn_pool  = 1u;
    if (o->has_mtp_seq)          cfg->mtp_seq          = 1u;
    if (o->has_mtp_depth_decay)  cfg->mtp_depth_decay  = o->mtp_depth_decay;
}

static int load_model_with_attn(WuBuModel *m, const char *path, const WuBuAttnOverrides *ao)
{
    if (!any_attn_override(ao)) return wubu_load(m, path);
    WuBuModel base;
    if (wubu_load(&base, path) != 0) return -1;
    WuBuConfig oc = base.cfg;
    apply_attn_overrides(&oc, ao);
    wubu_free(&base);
    size_t loaded = 0, total = 0;
    int rc = wubu_load_warm(m, path, &oc, &loaded, &total);
    if (rc == 0) {
        printf("[WuBu] Warm-started %s: %zu/%zu tensors loaded (new atomic ball cleanly init)\n",
               path, loaded, total);
    }
    return rc;
}


/* ── Fast exact byte-level log-probability evaluator (--eval-logprobs) ── */

static int read_dynamic_line(FILE *fp, char **buf, size_t *cap, size_t *out_len)
{
    if (*cap == 0u) {
        *cap = 4096u;
        *buf = (char *)malloc(*cap);
        if (!*buf) return -1;
    }
    size_t len = 0u;
    int ch;
    while ((ch = fgetc(fp)) != EOF) {
        if (len + 2u >= *cap) {
            size_t ncap = (*cap) * 2u;
            char *nb = (char *)realloc(*buf, ncap);
            if (!nb) return -1;
            *buf = nb;
            *cap = ncap;
        }
        if (ch == '\n') break;
        (*buf)[len++] = (char)ch;
    }
    if (ch == EOF && len == 0u) return 0;
    if (len > 0u && (*buf)[len - 1u] == '\r') len--;
    (*buf)[len] = '\0';
    *out_len = len;
    return 1;
}

static int hex_val(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static int append_byte(uint8_t **out, size_t *len, size_t *cap, uint8_t b)
{
    if (*len + 2u >= *cap) {
        size_t ncap = (*cap == 0u) ? 256u : (*cap * 2u);
        uint8_t *nb = (uint8_t *)realloc(*out, ncap);
        if (!nb) return -1;
        *out = nb;
        *cap = ncap;
    }
    (*out)[(*len)++] = b;
    return 0;
}

static int append_utf8(uint8_t **out, size_t *len, size_t *cap, uint32_t cp)
{
    if (cp <= 0x7Fu) {
        return append_byte(out, len, cap, (uint8_t)cp);
    } else if (cp <= 0x7FFu) {
        if (append_byte(out, len, cap, (uint8_t)(0xC0u | (cp >> 6))) != 0) return -1;
        return append_byte(out, len, cap, (uint8_t)(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        if (append_byte(out, len, cap, (uint8_t)(0xE0u | (cp >> 12))) != 0) return -1;
        if (append_byte(out, len, cap, (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu))) != 0) return -1;
        return append_byte(out, len, cap, (uint8_t)(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        if (append_byte(out, len, cap, (uint8_t)(0xF0u | (cp >> 18))) != 0) return -1;
        if (append_byte(out, len, cap, (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu))) != 0) return -1;
        if (append_byte(out, len, cap, (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu))) != 0) return -1;
        return append_byte(out, len, cap, (uint8_t)(0x80u | (cp & 0x3Fu)));
    }
    return 0;
}

/* Extract a JSON string field value by exact key name from a flat JSON object line. */
static int extract_json_string_field(const char *line, const char *key,
                                     uint8_t **out_buf, size_t *out_len)
{
    *out_buf = NULL;
    *out_len = 0u;
    size_t klen = strlen(key);
    const char *p = line;
    while (*p) {
        /* Find next quoted string */
        while (*p && *p != '"') p++;
        if (*p != '"') break;
        p++;
        const char *kstart = p;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) p += 2;
            else p++;
        }
        if (*p != '"') break;
        size_t found_len = (size_t)(p - kstart);
        p++; /* skip closing quote */
        const char *after_key = p;
        while (*after_key == ' ' || *after_key == '\t') after_key++;
        if (*after_key == ':' && found_len == klen && memcmp(kstart, key, klen) == 0) {
            after_key++;
            while (*after_key == ' ' || *after_key == '\t') after_key++;
            if (*after_key != '"') return -1;
            after_key++;
            size_t cap = 0u, len = 0u;
            uint8_t *buf = NULL;
            while (*after_key && *after_key != '"') {
                if (*after_key == '\\' && after_key[1]) {
                    after_key++;
                    char esc = *after_key++;
                    switch (esc) {
                        case '"':  if (append_byte(&buf, &len, &cap, '"')  != 0) { free(buf); return -1; } break;
                        case '\\': if (append_byte(&buf, &len, &cap, '\\') != 0) { free(buf); return -1; } break;
                        case '/':  if (append_byte(&buf, &len, &cap, '/')  != 0) { free(buf); return -1; } break;
                        case 'b':  if (append_byte(&buf, &len, &cap, '\b') != 0) { free(buf); return -1; } break;
                        case 'f':  if (append_byte(&buf, &len, &cap, '\f') != 0) { free(buf); return -1; } break;
                        case 'n':  if (append_byte(&buf, &len, &cap, '\n') != 0) { free(buf); return -1; } break;
                        case 'r':  if (append_byte(&buf, &len, &cap, '\r') != 0) { free(buf); return -1; } break;
                        case 't':  if (append_byte(&buf, &len, &cap, '\t') != 0) { free(buf); return -1; } break;
                        case 'u': {
                            int h0 = after_key[0] ? hex_val(after_key[0]) : -1;
                            int h1 = (h0 >= 0 && after_key[1]) ? hex_val(after_key[1]) : -1;
                            int h2 = (h1 >= 0 && after_key[2]) ? hex_val(after_key[2]) : -1;
                            int h3 = (h2 >= 0 && after_key[3]) ? hex_val(after_key[3]) : -1;
                            if (h3 < 0) { free(buf); return -1; }
                            uint32_t cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                            after_key += 4;
                            /* Handle UTF-16 surrogate pair if present */
                            if (cp >= 0xD800u && cp <= 0xDBFFu && after_key[0] == '\\' && after_key[1] == 'u') {
                                int l0 = after_key[2] ? hex_val(after_key[2]) : -1;
                                int l1 = (l0 >= 0 && after_key[3]) ? hex_val(after_key[3]) : -1;
                                int l2 = (l1 >= 0 && after_key[4]) ? hex_val(after_key[4]) : -1;
                                int l3 = (l2 >= 0 && after_key[5]) ? hex_val(after_key[5]) : -1;
                                if (l3 >= 0) {
                                    uint32_t lo = (uint32_t)((l0 << 12) | (l1 << 8) | (l2 << 4) | l3);
                                    if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                        after_key += 6;
                                    }
                                }
                            }
                            if (append_utf8(&buf, &len, &cap, cp) != 0) { free(buf); return -1; }
                            break;
                        }
                        default:
                            if (append_byte(&buf, &len, &cap, (uint8_t)esc) != 0) { free(buf); return -1; }
                            break;
                    }
                } else {
                    if (append_byte(&buf, &len, &cap, (uint8_t)(*after_key++)) != 0) { free(buf); return -1; }
                }
            }
            if (!buf) {
                buf = (uint8_t *)calloc(1u, 1u);
                if (!buf) return -1;
            } else {
                buf[len] = 0u;
            }
            *out_buf = buf;
            *out_len = len;
            return 0;
        }
    }
    return -1;
}

static double log_softmax_byte(const float *logits, uint8_t target)
{
    double max_l = (double)logits[0];
    for (size_t v = 1u; v < WUBU_MODEL_VOCAB; v++) {
        if ((double)logits[v] > max_l) max_l = (double)logits[v];
    }
    double sum_exp = 0.0;
    for (size_t v = 0u; v < WUBU_MODEL_VOCAB; v++) {
        sum_exp += exp((double)logits[v] - max_l);
    }
    return (double)logits[target] - max_l - log(sum_exp);
}

static int run_eval_logprobs_stdin(const WuBuModel *m)
{
    WuBuState st;
    if (wubu_state_init(&st, &m->cfg) != 0) return -1;

    char *line = NULL;
    size_t cap = 0u, llen = 0u;
    float logits[WUBU_MODEL_MAX_VOCAB];
    int rc = 0;

    while (1) {
        int r = read_dynamic_line(stdin, &line, &cap, &llen);
        if (r < 0) { rc = -1; break; }
        if (r == 0) break;
        if (llen == 0u) continue;

        uint8_t *prompt_buf = NULL, *cont_buf = NULL;
        size_t prompt_len = 0u, cont_len = 0u;

        const char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '{') {
            if (extract_json_string_field(p, "prompt", &prompt_buf, &prompt_len) != 0 ||
                extract_json_string_field(p, "continuation", &cont_buf, &cont_len) != 0) {
                free(prompt_buf);
                free(cont_buf);
                fprintf(stderr, "ERROR: --eval-logprobs failed to parse JSONL line\n");
                rc = -1;
                break;
            }
        } else {
            const char *tab = strchr(line, '\t');
            if (!tab) {
                fprintf(stderr, "ERROR: --eval-logprobs expected JSONL or prompt\\tcontinuation\n");
                rc = -1;
                break;
            }
            prompt_len = (size_t)(tab - line);
            cont_len = llen - prompt_len - 1u;
            prompt_buf = (uint8_t *)malloc(prompt_len + 1u);
            cont_buf   = (uint8_t *)malloc(cont_len + 1u);
            if (!prompt_buf || !cont_buf) {
                free(prompt_buf); free(cont_buf);
                rc = -1; break;
            }
            if (prompt_len > 0u) memcpy(prompt_buf, line, prompt_len);
            if (cont_len > 0u) memcpy(cont_buf, tab + 1, cont_len);
            prompt_buf[prompt_len] = 0u;
            cont_buf[cont_len] = 0u;
        }

        wubu_state_reset(&st);
        if (prompt_len == 0u) {
            wubu_step_token(m, &st, (uint8_t)'\n', logits);
        } else {
            for (size_t i = 0u; i < prompt_len; i++) {
                wubu_step_token(m, &st, prompt_buf[i], logits);
            }
        }

        double sum_logp = 0.0;
        for (size_t j = 0u; j < cont_len; j++) {
            sum_logp += log_softmax_byte(logits, cont_buf[j]);
            if (j + 1u < cont_len) {
                wubu_step_token(m, &st, cont_buf[j], logits);
            }
        }
        double mean_logp = (cont_len > 0u) ? (sum_logp / (double)cont_len) : 0.0;
        printf("{\"sum_logp\": %.8f, \"mean_logp\": %.8f, \"n_bytes\": %zu}\n",
               sum_logp, mean_logp, cont_len);

        free(prompt_buf);
        free(cont_buf);
    }

    fflush(stdout);
    free(line);
    wubu_state_free(&st);
    return rc;
}


static void print_usage(const char *prog)
{
    printf("WuBu -- Live-Use, Live-Testing C11 Nested Hyperbolic Base Model\n");
    printf("Usage:\n");
    printf("  Train:  %s --train <train.txt> [--val <val.txt>] [--scale tiny|base|cluster|thin16] [--euclid]\n"
           "             [--steps N] [--max-seconds S] [--batch B] [--workers W] [--lr LR]\n"
           "             [--loops K] [--loop-alpha A] [--stoch-loops] [--contrastive-loop gamma]\n"
           "             [--lambda-conf F] [--tangent-beta F] [--c-min-base F] [--c-min-ratio F]\n"
"             [--mtp-steps K] [--mtp-depth K] [--mtp-weight F] [--ngram-buckets N] [--patch-size P] [--patch-entropy-thresh F]\n"
"             [--delta-mem] [--delta-rank R] [--delta-beta-init F]\n"
"             [--logit-softcap F] [--ema-decay F]\n"
"             [--per-head-curv] [--adaptive-tangent-beta] [--orth-inject]\n"
"             [--res-init-scale] [--zero-init-res] [--attn-qk-norm] [--attn-score-softcap F]\n"
"             [--head-gate] [--value-res] [--res-scale] [--tie-embeddings]\n"
"             [--ffn-act swiglu|reglu|geglu|relu2] [--ff N] [--fast-silu] [--ffn-topk K] [--mtp-tie-head] [--patch-local-rec]\n"
           "             [--attn-window W] [--attn-c-init C] [--attn-c-min C] [--attn-c-max C]\n"
           "             [--attn-temp T] [--attn-tangent-beta B] [--attn-nest-decay R]\n"
           "             [--z-loss F] [--opt adamw|muon] [--muon-lr F] [--muon-mom F]\n"
           "             [--muon-ns-steps N] [--muon-mom-warmup N] [--muon-rms-match] [--mup-base-width D]\n"
           "             [--zclip-z Z] [--zclip-ema A] [--curv-lr-scale F]\n"
           "             [--grad-accum N] [--schedule cosine|wsd|1sqrt] [--wsd-decay-frac F]\n"
           "             [--rope-base F] [--rope-scale F] [--rope-yarn-scale S] [--rope-yarn-orig-ctx N]\n"
           "             [--delta-state-clip F] [--doc-reset-byte B]\n"
           "             [--loop-curv-exp F] [--conf-readout-exp F] [--curv-delta-res] [--gyro-norm-clip F]\n"
           "             [--loop-exp-inject] [--loop-early-eps F] [--share-every2] [--lm-rank R]\n"
           "             [--loop-attn-res] [--loop-emb-inject F] [--emb-unit-norm] [--bigram-emb] [--attn-diff]\n"
           "             [--patch-causal-ent] [--patch-ent-ema F] [--patch-max-len N] [--patch-min-len N]\n"
           "             [--patch-utf8-align] [--patch-ws-bias F] [--patch-attn-pool]\n"
           "             [--mtp-seq] [--mtp-depth-decay F] [--mtp-warmup N]\n"
           "             [--dist-rank R] [--dist-world W] [--dist-master HOST] [--dist-port P]\n"
           "             [--eval-stride N] [--dual-slot] [--mmap-load]\n"
           "             [--resume <in.wubu>] [--save <out.wubu>] [--save-opt] [--live-probes]\n", prog);
    printf("  Stream: python3 scripts/stream_parquet.py | %s --stream-stdin [--ring-kb 256]\n"
           "             [--val <val.txt>] [--steps N] [--max-seconds S] [--resume <in.wubu>] [--save <out.wubu>]\n"
           "             [--loops K] [--stoch-loops] [--contrastive-loop gamma]\n", prog);
    printf("  Eval:   %s --eval <ckpt.wubu> [--val <val.txt>] [--val-domains name:path,...] [--loops K]\n"
           "             [--eval-stride N] [--sweep-loops] [--slop-gate] [--scorecard-json <out.json>] [--mmap-load]\n", prog);
    printf("  LogP:   %s --eval-logprobs <ckpt.wubu> [--stdin-jsonl] [--loops K]\n", prog);
    printf("  Infer:  %s --load <ckpt.wubu> --prompt \"...\" [--tokens N] [--temp T] [--top-p P] [--seed S] [--spec-mtp]\n"
           "             [--loops K] [--contrastive-loop gamma]\n", prog);
    printf("  Live:   %s --load <ckpt.wubu> --live [--adapt-steps 3] [--adapt-lr 1e-3] [--save <out.wubu>]\n"
           "             [--loops K] [--contrastive-loop gamma]\n", prog);
}

static void write_scorecard_json(const char *path, const WuBuModel *m,
                                 double overall_bpc, double overall_ppl,
                                 double infer_tps)
{
    if (!path || !m) return;
    double weight_mb = (double)(m->n_params * sizeof(float)) / (1024.0 * 1024.0);
    double state_kb  = (double)(m->cfg.n_layers * m->cfg.d_model * sizeof(float)) / 1024.0;
    FILE *fp = fopen(path, "w");
    if (!fp) return;
    fprintf(fp,
            "{\"model\":\"WuBu\",\"params\":%zu,\"weight_mb\":%.4f,"
            "\"bpc\":%.6f,\"ppl\":%.4f,\"tok_per_sec\":%.2f,\"state_kb\":%.2f,"
            "\"step\":%llu,\"tokens_seen\":%llu}\n",
            m->n_params, weight_mb, overall_bpc, overall_ppl, infer_tps, state_kb,
            (unsigned long long)m->step, (unsigned long long)m->tokens_seen);
    fclose(fp);
}

static void print_2026_scorecard(const WuBuModel *m, double overall_bpc, double overall_ppl,
                                 double infer_tps)
{
    double weight_mb = (double)(m->n_params * sizeof(float)) / (1024.0 * 1024.0);
    double state_kb  = (double)(m->cfg.n_layers * m->cfg.d_model * sizeof(float)) / 1024.0;
    printf("\n=== WuBu 2026 Intelligence Standard Scorecard (Beat Qwen-Smallest -> Beat E4B) ===\n");
    printf("Model / Target             | Params     | Footprint  | Val BPC / PPL       | 2026 Intelligence Target\n");
    printf("---------------------------+------------+------------+---------------------+-----------------------------------------------\n");
    printf("WuBu (THIS CKPT)     | %7.2f M  | %5.2f MB   | %.4f BPC / %6.2f | %.0f tok/s CPU (%.1f KB O(1) state)\n",
           (double)m->n_params / 1e6, weight_mb, overall_bpc, overall_ppl, infer_tps, state_kb);
    printf("Qwen2.5-0.5B (Base/Inst)   |  494.00 M  | ~350 MB Q4 | BPE 151k baseline   | MMLU-redux 45.1 / ARC-C 35.6 / GSM8K 49.6 / HE 35.4\n");
    printf("Qwen3-0.6B   (2025/26)     |  600.00 M  | ~420 MB Q4 | First milestone     | Beat Qwen-smallest via WuBu\n");
    printf("Gemma 3n E4B (On-Device)   | 4000.00 M* | ~3000 MB   | E4B milestone #1    | MMLU 64.9 / HellaSwag 78.6 / HE 75.0 / ARC-C 61.6\n");
    printf("Gemma 4  E4B (2026 Edge)   | 4000.00 M* | ~3200 MB   | E4B milestone #2    | MMLU 73.9 / MMLU-Pro 69.4 / HE 62.1 / AIME26 42.5\n");
    printf("* Effective active parameters (8B raw). Live Qwen/Gemma4 CPU reference engine: waefrebeorn/wubuwizard.\n");
}

int main(int argc, char **argv)
{
    const char *train_path   = NULL;
    const char *val_path     = NULL;
    const char *val_domains  = NULL;
    const char *resume_path  = NULL;
    const char *save_path    = "checkpoints/wubu.wubu";
    const char *load_path    = NULL;
    const char *eval_path    = NULL;
    const char *eval_lp_path = NULL;
    bool        stdin_jsonl  = false;
    const char *prompt       = NULL;
    bool        stream_stdin = false;
    bool        interactive  = false;
    bool        live_mode    = false;
    bool        live_probes  = false;
    bool        save_opt     = false;
    bool        euclid_mode  = false;
    bool        stoch_loops  = false;
    WuBuScalePreset scale    = WUBU_SCALE_BASE;

    int    loops              = 0;
    bool   has_loop_alpha     = false;
    double loop_alpha         = 0.25;
    bool   has_contrastive    = false;
    double contrastive_gamma  = 0.0;
    bool   has_lambda_conf    = false;
    double lambda_conf        = 0.005;
    bool   has_tangent_beta   = false;
    double tangent_beta       = 0.55;
    bool   has_c_min_base     = false;
    double c_min_base         = 0.05;
    bool   has_c_min_ratio    = false;
    double c_min_ratio        = 1.6180339887498948482;
    bool   has_mtp_steps      = false;
    int    mtp_steps          = 1;
    bool   has_mtp_depth      = false;
    int    mtp_depth          = 0;
    bool   has_ngram_buckets  = false;
    uint32_t ngram_buckets    = 0u;
    bool   has_mtp_weight     = false;
    double mtp_weight         = 0.3;
    bool   has_patch_size     = false;
    int    patch_size         = 1;
    bool   has_patch_entropy  = false;
    double patch_entropy_thresh = 0.0;
    bool   delta_mem          = false;
    bool   has_delta_rank     = false;
    int    delta_rank         = 0;
    bool   has_delta_beta     = false;
    double delta_beta_init    = 0.15;
    bool   has_logit_softcap  = false;
    double logit_softcap      = 0.0;
    bool   per_head_curv = false;
    bool   adaptive_tangent_beta = false;
    bool   orth_inject = false;
    int    res_init_scale = 0;
    bool   has_res_init_scale = false;
    bool   attn_qk_norm = false;
    double attn_score_softcap = 0.0;
    bool   has_attn_score_softcap = false;
    bool   head_gate = false;
    bool   value_res = false;
    bool   res_scale = false;
    bool   tie_embeddings = false;
    int    ffn_act = 0;
    bool   has_ffn_act = false;
    bool   has_ff = false;
    int    ff_width = 0;
    bool   fast_silu = false;
    bool   has_ffn_topk = false;
    int    ffn_topk = 0;
    bool   mtp_tie_head = false;
    bool   patch_local_rec = false;
    double ema_decay          = 0.0;
    bool   has_yarn_scale     = false;
    double rope_yarn_scale    = 1.0;
    bool   has_yarn_orig_ctx  = false;
    uint32_t rope_yarn_orig_ctx = 0u;
    bool   has_delta_state_clip = false;
    double delta_state_clip   = 0.0;
    bool   has_delta_slow_decay = false;
    double delta_slow_decay   = 0.0;
    bool   has_delta_slow_mix = false;
    double delta_slow_mix     = 0.0;
    bool   has_delta_surprise_gate = false;
    double delta_surprise_gate = 0.0;
    bool   muon_polar_express = false;
    bool   cautious_opt       = false;
    bool   normuon            = false;
    bool   riem_adam          = false;
    bool   muon_gram_ns       = false;
    uint32_t w4_mobius_proj = 0u, w4_einstein_readout = 0u, w4_product_head_split = 0u;
    uint32_t w4_shell_topk = 0u, w4_attn_kv_groups = 0u, w4_ternary_proj = 0u;
    uint32_t w4_patch_bigram_ent = 0u, w4_patch_ent_learn_bias = 0u;
    uint32_t w4_patch_halo = 0u, w4_delta_decoupled_gates = 0u, w4_delta_decay_write_scale = 0u;
    uint32_t w4_attn_mix_gate = 0u, w4_attn_hyp_evict = 0u;
    float  w4_patch_ent_quantile = 0.0f, w4_patch_len_reg = 0.0f, w4_delta_integral_mix = 0.0f;
    bool   has_w4_patch_ent_q = false, has_w4_patch_len_reg = false, has_w4_delta_int = false;
    double muon_soft_alpha    = 0.0;
    bool   muon_aspect_scale  = false;
    double muon_io_clip       = 0.0;
    double curv_max           = 0.0;
    double spike_rollback_mult = 0.0;
    double max_bn2_guard      = 0.0;
    bool   eval_carry         = false;
    int    eval_needle        = 0;
    bool   has_doc_reset_byte = false;
    uint32_t doc_reset_byte   = 0u;
    double zclip_z            = 0.0;
    double zclip_ema          = 0.97;
    int    muon_mom_warmup    = 0;
    bool   muon_rms_match     = false;
    uint32_t mup_base_width   = 0u;
    double curv_lr_scale      = 1.0;
    size_t eval_stride        = 0u;
    bool   dual_slot          = false;
    bool   mmap_load          = false;
    bool   sweep_loops        = false;
    bool   slop_gate          = false;
    const char *scorecard_json_path = NULL;
    WuBuWave3Overrides w3;
    memset(&w3, 0, sizeof(w3));
    bool   spec_mtp         = false;
    bool   omni_vocab       = false;
    bool   zephyr_selftest  = false;
    bool   plato_key_selftest = false;
    int    mtp_warmup_steps = 0;
    /* Wave 5B: KVFS + 1M context + 512K max-gen + Domain 01/02/05 CLI flags */
    const char *kvfs_dir = NULL;
    uint32_t kvfs_page_tokens = 256u;
    uint32_t kvfs_ram_pages   = 16u;
    uint32_t kvfs_quant_mode  = WUBU_KVFS_QUANT_INT8;
    uint32_t max_ctx_cli      = 0u;
    uint32_t max_gen_cli      = 0u;
    size_t   eval_needle_len  = 0u;
    uint32_t w5_attn_head_dim = 0u;
    uint32_t w5_emb_rms_scale = 0u;
    float    w5_emb_dropout   = 0.0f;
    float    w5_emb_wd        = 0.0f;
    float    w5_lm_out_scale  = 1.0f;
    float    w5_curv_grad_cap = 0.0f;
    float    w5_curv_prior    = 0.0f;

    int    has_attn_window     = 0;
    int    has_attn_c_init     = 0;
    int    has_attn_c_min      = 0;
    int    has_attn_c_max      = 0;
    int    has_attn_temp       = 0;
    int    has_attn_tbeta      = 0;
    int    has_attn_nest_decay = 0;
    uint32_t attn_window_cli     = 0u;
    double   attn_c_init_cli     = 0.0;
    double   attn_c_min_cli      = 0.0;
    double   attn_c_max_cli      = 0.0;
    double   attn_temp_cli       = 0.0;
    double   attn_tbeta_cli      = 0.0;
    double   attn_nest_decay_cli = 0.0;

    WuBuCliTrainOverrides pretrain_ov;
    memset(&pretrain_ov, 0, sizeof(pretrain_ov));
    int        grad_accum      = 1;
    int         accum_steps = 0;
    const char *eval_history_path = NULL;
    int        dist_rank       = 0;
    int        dist_world      = 1;
    int        dist_port       = 29500;
    const char *dist_master    = "127.0.0.1";

    int    steps       = 600;
    double max_seconds = 0.0;
    int    batch_size  = 8;
    int    workers     = 4;
    double lr          = 3e-3;
    size_t ring_kb     = 256u;
    int    adapt_steps = 3;
    double adapt_lr    = 1e-3;
    int    gen_tokens  = 180;
    double temp        = 0.75;
    double top_p       = 0.90;
    uint64_t seed      = 42ULL;

    for (int i = 1; i < argc; i++) {
        if      (strcmp(argv[i], "--train") == 0 && i + 1 < argc)        train_path   = argv[++i];
        else if (strcmp(argv[i], "--stream-stdin") == 0)                 stream_stdin = true;
        else if (strcmp(argv[i], "--ring-kb") == 0 && i + 1 < argc) {
            long rk = atol(argv[++i]);
            if (rk < 1 || rk > 1048576L) {
                fprintf(stderr, "ERROR: --ring-kb %ld out of accepted range [1, 1048576]\n", rk);
                return 2;
            }
            ring_kb = (size_t)rk;
        }
        else if (strcmp(argv[i], "--val") == 0 && i + 1 < argc)          val_path     = argv[++i];
        else if (strcmp(argv[i], "--val-domains") == 0 && i + 1 < argc)  val_domains  = argv[++i];
        else if (strcmp(argv[i], "--resume") == 0 && i + 1 < argc)       resume_path  = argv[++i];
        else if (strcmp(argv[i], "--save") == 0 && i + 1 < argc)         save_path    = argv[++i];
        else if (strcmp(argv[i], "--load") == 0 && i + 1 < argc)         load_path    = argv[++i];
        else if (strcmp(argv[i], "--eval") == 0 && i + 1 < argc)         eval_path    = argv[++i];
        else if (strcmp(argv[i], "--eval-logprobs") == 0 && i + 1 < argc) eval_lp_path = argv[++i];
        else if (strcmp(argv[i], "--stdin-jsonl") == 0)                  stdin_jsonl  = true;
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc)       prompt       = argv[++i];
        else if (strcmp(argv[i], "--interactive") == 0)                  interactive  = true;
        else if (strcmp(argv[i], "--live") == 0)                         live_mode    = true;
        else if (strcmp(argv[i], "--live-probes") == 0)                  live_probes  = true;
        else if (strcmp(argv[i], "--save-opt") == 0)                     save_opt     = true;
        else if (strcmp(argv[i], "--euclid") == 0)                       euclid_mode  = true;
        else if (strcmp(argv[i], "--stoch-loops") == 0)                  stoch_loops  = true;
        else if (strcmp(argv[i], "--loop-alpha") == 0 && i + 1 < argc) {
            loop_alpha = atof(argv[++i]);
            has_loop_alpha = true;
        }
        else if (strcmp(argv[i], "--loops") == 0 && i + 1 < argc) {
            loops = atoi(argv[++i]);
            if (loops < 1) loops = 1;
            if (loops > (int)WUBU_MODEL_MAX_LOOPS) loops = (int)WUBU_MODEL_MAX_LOOPS;
        }
        else if (strcmp(argv[i], "--contrastive-loop") == 0 && i + 1 < argc) {
            contrastive_gamma = atof(argv[++i]);
            if (contrastive_gamma < 0.0) contrastive_gamma = 0.0;
            has_contrastive = true;
        }
        else if (strcmp(argv[i], "--lambda-conf") == 0 && i + 1 < argc) {
            lambda_conf = atof(argv[++i]);
            if (lambda_conf < 0.0) lambda_conf = 0.0;
            has_lambda_conf = true;
        }
        else if (strcmp(argv[i], "--tangent-beta") == 0 && i + 1 < argc) {
            tangent_beta = atof(argv[++i]);
            if (tangent_beta < 0.0) tangent_beta = 0.0;
            has_tangent_beta = true;
        }
        else if (strcmp(argv[i], "--c-min-base") == 0 && i + 1 < argc) {
            c_min_base = atof(argv[++i]);
            has_c_min_base = true;
        }
        else if (strcmp(argv[i], "--c-min-ratio") == 0 && i + 1 < argc) {
            c_min_ratio = atof(argv[++i]);
            has_c_min_ratio = true;
        }
        else if (strcmp(argv[i], "--mtp-steps") == 0 && i + 1 < argc) {
            mtp_steps = atoi(argv[++i]);
            if (mtp_steps < 1) mtp_steps = 1;
            if (mtp_steps > (int)WUBU_MODEL_MAX_MTP_STEPS) mtp_steps = (int)WUBU_MODEL_MAX_MTP_STEPS;
            has_mtp_steps = true;
        }
        else if (strcmp(argv[i], "--mtp-depth") == 0 && i + 1 < argc) {
            mtp_depth = atoi(argv[++i]);
            if (mtp_depth < 0) mtp_depth = 0;
            if (mtp_depth > 4) mtp_depth = 4;
            has_mtp_depth = true;
            if (mtp_depth > 0) spec_mtp = true;
        }
        else if (strcmp(argv[i], "--ngram-buckets") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            if (v < 0) v = 0;
            if ((unsigned long)v > WUBU_MODEL_MAX_NGRAM_BUCKETS) v = (long)WUBU_MODEL_MAX_NGRAM_BUCKETS;
            ngram_buckets = (uint32_t)v;
            has_ngram_buckets = true;
        }
        else if (strcmp(argv[i], "--mtp-weight") == 0 && i + 1 < argc) {
            mtp_weight = atof(argv[++i]);
            if (mtp_weight < 0.0) mtp_weight = 0.0;
            has_mtp_weight = true;
        }
        else if (strcmp(argv[i], "--patch-size") == 0 && i + 1 < argc) {
            patch_size = atoi(argv[++i]);
            if (patch_size < 1) patch_size = 1;
            if (patch_size > (int)WUBU_MODEL_MAX_PATCH_SIZE) patch_size = (int)WUBU_MODEL_MAX_PATCH_SIZE;
            has_patch_size = true;
        }
        else if (strcmp(argv[i], "--patch-entropy-thresh") == 0 && i + 1 < argc) {
            patch_entropy_thresh = atof(argv[++i]);
            if (patch_entropy_thresh < 0.0) patch_entropy_thresh = 0.0;
            has_patch_entropy = true;
        }
        else if (strcmp(argv[i], "--delta-mem") == 0)                    delta_mem    = true;
        else if (strcmp(argv[i], "--omni-vocab") == 0)                   omni_vocab   = true;
        else if (strcmp(argv[i], "--zephyr-selftest") == 0)              zephyr_selftest = true;
        else if (strcmp(argv[i], "--plato-key-selftest") == 0)           plato_key_selftest = true;
        else if (strcmp(argv[i], "--delta-rank") == 0 && i + 1 < argc) {
            delta_rank = atoi(argv[++i]);
            if (delta_rank < 0) delta_rank = 0;
            if (delta_rank > 32) delta_rank = 32;
            has_delta_rank = true;
        }
        else if (strcmp(argv[i], "--delta-beta-init") == 0 && i + 1 < argc) {
            delta_beta_init = atof(argv[++i]);
            has_delta_beta = true;
        }
        else if (strcmp(argv[i], "--logit-softcap") == 0 && i + 1 < argc) {
            logit_softcap = atof(argv[++i]);
            if (logit_softcap < 0.0) logit_softcap = 0.0;
            has_logit_softcap = true;
        }
        else if (strcmp(argv[i], "--ema-decay") == 0 && i + 1 < argc) {
            ema_decay = atof(argv[++i]);
            if (ema_decay < 0.0) ema_decay = 0.0;
            if (ema_decay >= 1.0) ema_decay = 0.9999;
        }
        else if (strcmp(argv[i], "--per-head-curv") == 0)         per_head_curv = true;
        else if (strcmp(argv[i], "--adaptive-tangent-beta") == 0) adaptive_tangent_beta = true;
        else if (strcmp(argv[i], "--orth-inject") == 0)           orth_inject = true;
        else if (strcmp(argv[i], "--res-init-scale") == 0)        { res_init_scale = 1; has_res_init_scale = true; }
        else if (strcmp(argv[i], "--zero-init-res") == 0)         { res_init_scale = 2; has_res_init_scale = true; }
        else if (strcmp(argv[i], "--attn-qk-norm") == 0)          attn_qk_norm = true;
        else if (strcmp(argv[i], "--attn-score-softcap") == 0 && i + 1 < argc) {
            attn_score_softcap = atof(argv[++i]);
            if (attn_score_softcap < 0.0) attn_score_softcap = 0.0;
            has_attn_score_softcap = true;
        }
        else if (strcmp(argv[i], "--head-gate") == 0)             head_gate = true;
        else if (strcmp(argv[i], "--value-res") == 0)             value_res = true;
        else if (strcmp(argv[i], "--res-scale") == 0)             res_scale = true;
        else if (strcmp(argv[i], "--tie-embeddings") == 0)        tie_embeddings = true;
        else if (strcmp(argv[i], "--ffn-act") == 0 && i + 1 < argc) {
            const char *fa = argv[++i];
            ffn_act = (strcmp(fa, "reglu") == 0) ? 1
                    : (strcmp(fa, "geglu") == 0) ? 2
                    : (strcmp(fa, "relu2") == 0) ? 3 : 0;
            has_ffn_act = true;
        }
        else if (strcmp(argv[i], "--ff") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            if (v < 8 || (v & 7L) != 0L) {
                fprintf(stderr, "ERROR: --ff must be a positive multiple of 8 (got %ld)\n", v);
                return 1;
            }
            ff_width = (int)v;
            has_ff = true;
        }
        else if (strcmp(argv[i], "--fast-silu") == 0) {
            fast_silu = true;
        }
        else if (strcmp(argv[i], "--ffn-topk") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            if (v < 0) v = 0;
            ffn_topk = (int)v;
            has_ffn_topk = true;
        }
        else if (strcmp(argv[i], "--mtp-tie-head") == 0)          mtp_tie_head = true;
        else if (strcmp(argv[i], "--patch-local-rec") == 0)       patch_local_rec = true;
        else if (strcmp(argv[i], "--attn-window") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            attn_window_cli = (v > 0) ? (uint32_t)v : 0u;
            has_attn_window = 1;
        }
        else if (strcmp(argv[i], "--attn-c-init") == 0 && i + 1 < argc) {
            attn_c_init_cli = atof(argv[++i]);
            has_attn_c_init = 1;
        }
        else if (strcmp(argv[i], "--attn-c-min") == 0 && i + 1 < argc) {
            attn_c_min_cli = atof(argv[++i]);
            has_attn_c_min = 1;
        }
        else if (strcmp(argv[i], "--attn-c-max") == 0 && i + 1 < argc) {
            attn_c_max_cli = atof(argv[++i]);
            has_attn_c_max = 1;
        }
        else if (strcmp(argv[i], "--attn-temp") == 0 && i + 1 < argc) {
            attn_temp_cli = atof(argv[++i]);
            has_attn_temp = 1;
        }
        else if (strcmp(argv[i], "--attn-tangent-beta") == 0 && i + 1 < argc) {
            attn_tbeta_cli = atof(argv[++i]);
            has_attn_tbeta = 1;
        }
        else if (strcmp(argv[i], "--attn-nest-decay") == 0 && i + 1 < argc) {
            attn_nest_decay_cli = atof(argv[++i]);
            has_attn_nest_decay = 1;
        }
        else if (strcmp(argv[i], "--z-loss") == 0 && i + 1 < argc) {
            pretrain_ov.z_loss = atof(argv[++i]);
            if (pretrain_ov.z_loss < 0.0) pretrain_ov.z_loss = 0.0;
            pretrain_ov.has_z_loss = true;
        }
        else if (strcmp(argv[i], "--opt") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            pretrain_ov.opt_type = (strcmp(v, "muon") == 0) ? WUBU_OPT_MUON : WUBU_OPT_ADAMW;
            pretrain_ov.has_opt_type = true;
        }
        else if (strcmp(argv[i], "--muon-lr") == 0 && i + 1 < argc) {
            pretrain_ov.muon_lr = atof(argv[++i]);
            pretrain_ov.has_muon_lr = true;
        }
        else if (strcmp(argv[i], "--muon-mom") == 0 && i + 1 < argc) {
            pretrain_ov.muon_mom = atof(argv[++i]);
            pretrain_ov.has_muon_mom = true;
        }
        else if (strcmp(argv[i], "--muon-ns-steps") == 0 && i + 1 < argc) {
            pretrain_ov.muon_ns_steps = atoi(argv[++i]);
            if (pretrain_ov.muon_ns_steps < 1) pretrain_ov.muon_ns_steps = 1;
            pretrain_ov.has_muon_ns_steps = true;
        }
        else if (strcmp(argv[i], "--schedule") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(v, "1sqrt") == 0 || strcmp(v, "1-sqrt") == 0) pretrain_ov.schedule = WUBU_LR_ONE_MINUS_SQRT;
            else if (strcmp(v, "wsd") == 0) pretrain_ov.schedule = WUBU_LR_WSD;
            else pretrain_ov.schedule = WUBU_LR_COSINE;
            pretrain_ov.has_schedule = true;
        }
        else if (strcmp(argv[i], "--zclip-z") == 0 && i + 1 < argc) {
            zclip_z = atof(argv[++i]);
            if (zclip_z < 0.0) zclip_z = 0.0;
        }
        else if (strcmp(argv[i], "--zclip-ema") == 0 && i + 1 < argc) {
            zclip_ema = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--muon-mom-warmup") == 0 && i + 1 < argc) {
            muon_mom_warmup = atoi(argv[++i]);
            if (muon_mom_warmup < 0) muon_mom_warmup = 0;
        }
        else if (strcmp(argv[i], "--muon-rms-match") == 0) {
            muon_rms_match = true;
        }
        else if (strcmp(argv[i], "--mup-base-width") == 0 && i + 1 < argc) {
            int bw = atoi(argv[++i]);
            mup_base_width = (bw > 0) ? (uint32_t)bw : 0u;
        }
        else if (strcmp(argv[i], "--curv-lr-scale") == 0 && i + 1 < argc) {
            curv_lr_scale = atof(argv[++i]);
            if (curv_lr_scale <= 0.0) curv_lr_scale = 1.0;
        } else if (strcmp(argv[i], "--eval-stride") == 0 && i + 1 < argc) {
            long es = atol(argv[++i]);
            if (es > 0) eval_stride = (size_t)es;
        } else if (strcmp(argv[i], "--dual-slot") == 0) {
            dual_slot = true;
        } else if (strcmp(argv[i], "--mmap-load") == 0) {
            mmap_load = true;
        } else if (strcmp(argv[i], "--sweep-loops") == 0) {
            sweep_loops = true;
        } else if (strcmp(argv[i], "--slop-gate") == 0) {
            slop_gate = true;
        } else if (strcmp(argv[i], "--scorecard-json") == 0 && i + 1 < argc) {
            scorecard_json_path = argv[++i];
        }
        else if (strcmp(argv[i], "--loop-curv-exp") == 0 && i + 1 < argc) {
            w3.loop_curv_exp = (float)atof(argv[++i]); w3.has_loop_curv_exp = 1;
        }
        else if (strcmp(argv[i], "--conf-readout-exp") == 0 && i + 1 < argc) {
            w3.conf_readout_exp = (float)atof(argv[++i]); w3.has_conf_readout_exp = 1;
        }
        else if (strcmp(argv[i], "--curv-delta-res") == 0)        w3.has_curv_delta_res = 1;
        else if (strcmp(argv[i], "--gyro-norm-clip") == 0 && i + 1 < argc) {
            w3.gyro_norm_clip = (float)atof(argv[++i]); w3.has_gyro_norm_clip = 1;
        }
        else if (strcmp(argv[i], "--loop-exp-inject") == 0)       w3.has_loop_exp_inject = 1;
        else if (strcmp(argv[i], "--loop-early-eps") == 0 && i + 1 < argc) {
            w3.loop_early_eps = (float)atof(argv[++i]); w3.has_loop_early_eps = 1;
        }
        else if (strcmp(argv[i], "--share-every2") == 0)          w3.has_share_every2 = 1;
        else if (strcmp(argv[i], "--lm-rank") == 0 && i + 1 < argc) {
            int r = atoi(argv[++i]); w3.lm_rank = (r > 0) ? (uint32_t)r : 0u; w3.has_lm_rank = 1;
        }
        else if (strcmp(argv[i], "--loop-attn-res") == 0)         w3.has_loop_attn_res = 1;
        else if (strcmp(argv[i], "--loop-emb-inject") == 0 && i + 1 < argc) {
            w3.loop_emb_inject = (float)atof(argv[++i]); w3.has_loop_emb_inject = 1;
        }
        else if (strcmp(argv[i], "--emb-unit-norm") == 0)         w3.has_emb_unit_norm = 1;
        else if (strcmp(argv[i], "--bigram-emb") == 0)            w3.has_bigram_emb = 1;
        else if (strcmp(argv[i], "--attn-diff") == 0)             w3.has_attn_diff = 1;
        else if (strcmp(argv[i], "--patch-causal-ent") == 0)      w3.has_patch_causal_ent = 1;
        else if (strcmp(argv[i], "--patch-ent-ema") == 0 && i + 1 < argc) {
            w3.patch_ent_ema = (float)atof(argv[++i]); w3.has_patch_ent_ema = 1;
        }
        else if (strcmp(argv[i], "--patch-max-len") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]); w3.patch_max_len = (v > 0) ? (uint32_t)v : 0u; w3.has_patch_max_len = 1;
        }
        else if (strcmp(argv[i], "--patch-min-len") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]); w3.patch_min_len = (v > 0) ? (uint32_t)v : 0u; w3.has_patch_min_len = 1;
        }
        else if (strcmp(argv[i], "--patch-utf8-align") == 0)      w3.has_patch_utf8_align = 1;
        else if (strcmp(argv[i], "--patch-ws-bias") == 0 && i + 1 < argc) {
            w3.patch_ws_bias = (float)atof(argv[++i]); w3.has_patch_ws_bias = 1;
        }
        else if (strcmp(argv[i], "--patch-attn-pool") == 0)       w3.has_patch_attn_pool = 1;
        else if (strcmp(argv[i], "--mtp-seq") == 0)               w3.has_mtp_seq = 1;
        else if (strcmp(argv[i], "--mtp-depth-decay") == 0 && i + 1 < argc) {
            w3.mtp_depth_decay = (float)atof(argv[++i]); w3.has_mtp_depth_decay = 1;
        }
        else if (strcmp(argv[i], "--mtp-warmup") == 0 && i + 1 < argc) {
            mtp_warmup_steps = atoi(argv[++i]);
            if (mtp_warmup_steps < 0) mtp_warmup_steps = 0;
        }
        else if (strcmp(argv[i], "--spec-mtp") == 0)              spec_mtp = true;
        else if (strcmp(argv[i], "--rope-yarn-scale") == 0 && i + 1 < argc) {
            rope_yarn_scale = atof(argv[++i]);
            has_yarn_scale = true;
        }
        else if (strcmp(argv[i], "--rope-yarn-orig-ctx") == 0 && i + 1 < argc) {
            int oc = atoi(argv[++i]);
            rope_yarn_orig_ctx = (oc > 0) ? (uint32_t)oc : 0u;
            has_yarn_orig_ctx = true;
        }
        else if (strcmp(argv[i], "--delta-state-clip") == 0 && i + 1 < argc) {
            delta_state_clip = atof(argv[++i]);
            if (delta_state_clip < 0.0) delta_state_clip = 0.0;
            has_delta_state_clip = true;
        }
        else if (strcmp(argv[i], "--delta-slow-decay") == 0 && i + 1 < argc) {
            delta_slow_decay = atof(argv[++i]);
            has_delta_slow_decay = true;
        }
        else if (strcmp(argv[i], "--delta-slow-mix") == 0 && i + 1 < argc) {
            delta_slow_mix = atof(argv[++i]);
            has_delta_slow_mix = true;
        }
        else if (strcmp(argv[i], "--delta-surprise-gate") == 0 && i + 1 < argc) {
            delta_surprise_gate = atof(argv[++i]);
            has_delta_surprise_gate = true;
        }
        else if (strcmp(argv[i], "--muon-polar-express") == 0) {
            muon_polar_express = true;
        }
        else if (strcmp(argv[i], "--cautious-opt") == 0) {
            cautious_opt = true;
        }
        else if (strcmp(argv[i], "--normuon") == 0) {
            normuon = true;
        }
        else if (strcmp(argv[i], "--riem-adam") == 0)               riem_adam = true;
        else if (strcmp(argv[i], "--muon-gram-ns") == 0)            muon_gram_ns = true;
        else if (strcmp(argv[i], "--mobius-proj") == 0)             w4_mobius_proj = 1u;
        else if (strcmp(argv[i], "--einstein-readout") == 0)        w4_einstein_readout = 1u;
        else if (strcmp(argv[i], "--product-head-split") == 0 && i + 1 < argc) w4_product_head_split = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--shell-topk") == 0 && i + 1 < argc)         w4_shell_topk = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--attn-kv-groups") == 0 && i + 1 < argc)     w4_attn_kv_groups = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--ternary-proj") == 0)            w4_ternary_proj = 1u;
        else if (strcmp(argv[i], "--patch-bigram-ent") == 0)        w4_patch_bigram_ent = 1u;
        else if (strcmp(argv[i], "--patch-ent-quantile") == 0 && i + 1 < argc) { w4_patch_ent_quantile = (float)atof(argv[++i]); has_w4_patch_ent_q = true; }
        else if (strcmp(argv[i], "--patch-ent-learn-bias") == 0)    w4_patch_ent_learn_bias = 1u;
        else if (strcmp(argv[i], "--patch-len-reg") == 0 && i + 1 < argc)      { w4_patch_len_reg = (float)atof(argv[++i]); has_w4_patch_len_reg = true; }
        else if (strcmp(argv[i], "--patch-halo") == 0)              w4_patch_halo = 1u;
        else if (strcmp(argv[i], "--delta-integral-mix") == 0 && i + 1 < argc) { w4_delta_integral_mix = (float)atof(argv[++i]); has_w4_delta_int = true; }
        else if (strcmp(argv[i], "--delta-decoupled-gates") == 0)   w4_delta_decoupled_gates = 1u;
        else if (strcmp(argv[i], "--delta-decay-write-scale") == 0) w4_delta_decay_write_scale = 1u;
        else if (strcmp(argv[i], "--attn-mix-gate") == 0)           w4_attn_mix_gate = 1u;
        else if (strcmp(argv[i], "--attn-hyp-evict") == 0)          w4_attn_hyp_evict = 1u;
        else if (strcmp(argv[i], "--muon-soft-alpha") == 0 && i + 1 < argc) {
            muon_soft_alpha = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--muon-aspect-scale") == 0) {
            muon_aspect_scale = true;
        }
        else if (strcmp(argv[i], "--muon-io-clip") == 0 && i + 1 < argc) {
            muon_io_clip = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--curv-max") == 0 && i + 1 < argc) {
            curv_max = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--spike-rollback-mult") == 0 && i + 1 < argc) {
            spike_rollback_mult = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--max-bn2-guard") == 0 && i + 1 < argc) {
            max_bn2_guard = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--eval-carry") == 0) {
            eval_carry = true;
        }
        else if (strcmp(argv[i], "--eval-needle") == 0 && i + 1 < argc) {
            eval_needle = atoi(argv[++i]);
        }
        else if (strcmp(argv[i], "--eval-needle-len") == 0 && i + 1 < argc) {
            long long v = atoll(argv[++i]);
            if (v > 0) eval_needle_len = (size_t)v;
        }
        else if (strcmp(argv[i], "--kvfs-dir") == 0 && i + 1 < argc) {
            kvfs_dir = argv[++i];
        }
        else if (strcmp(argv[i], "--kvfs-page-tokens") == 0 && i + 1 < argc) {
            int pt = atoi(argv[++i]);
            if (pt > 0) kvfs_page_tokens = (uint32_t)pt;
        }
        else if (strcmp(argv[i], "--kvfs-ram-pages") == 0 && i + 1 < argc) {
            int rp = atoi(argv[++i]);
            if (rp > 0) kvfs_ram_pages = (uint32_t)rp;
        }
        else if (strcmp(argv[i], "--kvfs-quant") == 0 && i + 1 < argc) {
            const char *qm = argv[++i];
            if (strcmp(qm, "f32") == 0) kvfs_quant_mode = WUBU_KVFS_QUANT_F32;
            else if (strcmp(qm, "fp16") == 0) kvfs_quant_mode = WUBU_KVFS_QUANT_FP16;
            else kvfs_quant_mode = WUBU_KVFS_QUANT_INT8;
        }
        else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) {
            long long mc = atoll(argv[++i]);
            if (mc > 0) max_ctx_cli = (mc > (long long)WUBU_KVFS_MAX_CTX_LIMIT) ? WUBU_KVFS_MAX_CTX_LIMIT : (uint32_t)mc;
        }
        else if (strcmp(argv[i], "--max-gen") == 0 && i + 1 < argc) {
            long long mg = atoll(argv[++i]);
            if (mg > 0) {
                max_gen_cli = (mg > (long long)WUBU_KVFS_MAX_GEN_LIMIT) ? WUBU_KVFS_MAX_GEN_LIMIT : (uint32_t)mg;
                gen_tokens = (int)max_gen_cli;
            }
        }
        else if (strcmp(argv[i], "--attn-head-dim") == 0 && i + 1 < argc) {
            int hd = atoi(argv[++i]);
            if (hd >= 2) w5_attn_head_dim = (uint32_t)hd;
        }
        else if (strcmp(argv[i], "--emb-rms-scale") == 0) {
            w5_emb_rms_scale = 1u;
        }
        else if (strcmp(argv[i], "--emb-dropout") == 0 && i + 1 < argc) {
            w5_emb_dropout = (float)atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--emb-wd") == 0 && i + 1 < argc) {
            w5_emb_wd = (float)atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--lm-output-scale") == 0 && i + 1 < argc) {
            w5_lm_out_scale = (float)atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--curv-grad-cap") == 0 && i + 1 < argc) {
            w5_curv_grad_cap = (float)atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--curv-prior-lambda") == 0 && i + 1 < argc) {
            w5_curv_prior = (float)atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--doc-reset-byte") == 0 && i + 1 < argc) {
            int rb = atoi(argv[++i]);
            doc_reset_byte = (rb > 0 && rb < 256) ? (uint32_t)rb : 0u;
            has_doc_reset_byte = true;
        }
        else if (strcmp(argv[i], "--wsd-decay-frac") == 0 && i + 1 < argc) {
            pretrain_ov.wsd_decay_frac = atof(argv[++i]);
            pretrain_ov.has_wsd_decay_frac = true;
        }
        else if (strcmp(argv[i], "--rope-base") == 0 && i + 1 < argc) {
            pretrain_ov.rope_base = atof(argv[++i]);
            pretrain_ov.has_rope_base = true;
        }
        else if (strcmp(argv[i], "--rope-scale") == 0 && i + 1 < argc) {
            pretrain_ov.rope_scale = atof(argv[++i]);
            if (pretrain_ov.rope_scale <= 0.0) pretrain_ov.rope_scale = 1.0;
            pretrain_ov.has_rope_scale = true;
        }
        else if (strcmp(argv[i], "--grad-accum") == 0 && i + 1 < argc) {
            grad_accum = atoi(argv[++i]);
            if (grad_accum < 1) grad_accum = 1;
        }
        else if (strcmp(argv[i], "--accum-steps") == 0 && i + 1 < argc) {
            accum_steps = atoi(argv[++i]);
            if (accum_steps < 1) accum_steps = 1;
        }
        else if (strcmp(argv[i], "--eval-history") == 0 && i + 1 < argc) {
            eval_history_path = argv[++i];
        }
        else if (strcmp(argv[i], "--dist-rank") == 0 && i + 1 < argc)  dist_rank  = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dist-world") == 0 && i + 1 < argc) dist_world = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dist-master") == 0 && i + 1 < argc) dist_master = argv[++i];
        else if (strcmp(argv[i], "--dist-port") == 0 && i + 1 < argc)  dist_port  = atoi(argv[++i]);
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc)        steps        = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-seconds") == 0 && i + 1 < argc)  max_seconds  = atof(argv[++i]);
        else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc)        batch_size   = atoi(argv[++i]);
        else if (strcmp(argv[i], "--workers") == 0 && i + 1 < argc)      workers      = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc)           lr           = atof(argv[++i]);
        else if (strcmp(argv[i], "--adapt-steps") == 0 && i + 1 < argc)  adapt_steps  = atoi(argv[++i]);
        else if (strcmp(argv[i], "--adapt-lr") == 0 && i + 1 < argc)     adapt_lr     = atof(argv[++i]);
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc)       gen_tokens   = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc)         temp         = atof(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc)        top_p        = atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc)         seed         = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--scale") == 0 && i + 1 < argc) {
            const char *sc = argv[++i];
            if      (strcmp(sc, "tiny") == 0)    scale = WUBU_SCALE_TINY;
            else if (strcmp(sc, "cluster") == 0) scale = WUBU_SCALE_CLUSTER;
            else if (strcmp(sc, "thin16") == 0)  scale = WUBU_SCALE_THIN16;
            else                                 scale = WUBU_SCALE_BASE;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        }
    }

    /* Global CLI bounds: reject values that would UB (e.g. negative token
     * counts cast to size_t) or silently disable sampling/training. */
    if (gen_tokens < 1 || gen_tokens > 10000000) {
        fprintf(stderr, "ERROR: --tokens %d out of accepted range [1, 10000000]\n", gen_tokens);
        return 2;
    }
    if (!isfinite(temp) || temp < 0.0) {
        fprintf(stderr, "ERROR: --temp must be finite and >= 0\n");
        return 2;
    }
    if (!isfinite(top_p) || top_p <= 0.0 || top_p > 1.0) {
        fprintf(stderr, "ERROR: --top-p %.6g out of accepted range (0, 1]\n", top_p);
        return 2;
    }
    if (!isfinite(lr) || lr <= 0.0) {
        fprintf(stderr, "ERROR: --lr must be finite and > 0\n");
        return 2;
    }
    if (!isfinite(max_seconds) || max_seconds < 0.0) {
        fprintf(stderr, "ERROR: --max-seconds must be finite and >= 0\n");
        return 2;
    }
    if (adapt_steps < 1 || adapt_steps > 1000000) {
        fprintf(stderr, "ERROR: --adapt-steps %d out of accepted range [1, 1000000]\n", adapt_steps);
        return 2;
    }
    if (!isfinite(adapt_lr) || adapt_lr < 0.0) {
        fprintf(stderr, "ERROR: --adapt-lr must be finite and >= 0\n");
        return 2;
    }
    if (dist_world < 1 || dist_world > 1024) {
        fprintf(stderr, "ERROR: --dist-world %d out of accepted range [1, 1024]\n", dist_world);
        return 2;
    }
    if (dist_rank < 0 || dist_rank >= dist_world) {
        fprintf(stderr, "ERROR: --dist-rank %d out of accepted range [0, %d)\n", dist_rank, dist_world);
        return 2;
    }
    if (dist_port < 1 || dist_port > 65535) {
        fprintf(stderr, "ERROR: --dist-port %d out of accepted range [1, 65535]\n", dist_port);
        return 2;
    }

    WuBuAttnOverrides ao;
    memset(&ao, 0, sizeof(ao));
    ao.has_window     = has_attn_window;
    ao.has_c_init     = has_attn_c_init;
    ao.has_c_min      = has_attn_c_min;
    ao.has_c_max      = has_attn_c_max;
    ao.has_temp       = has_attn_temp;
    ao.has_tbeta      = has_attn_tbeta;
    ao.has_nest_decay = has_attn_nest_decay;
    ao.window         = attn_window_cli;
    ao.c_init         = (float)attn_c_init_cli;
    ao.c_min          = (float)attn_c_min_cli;
    ao.c_max          = (float)attn_c_max_cli;
    ao.temp           = (float)attn_temp_cli;
    ao.tbeta          = (float)attn_tbeta_cli;
    ao.nest_decay     = (float)attn_nest_decay_cli;

    if (train_path || stream_stdin) {
        /* W2500-2433: Validate CLI bounds for steps, batch, and workers */
        if (steps < 1) {
            fprintf(stderr, "ERROR: --steps %d out of accepted range [1, +inf)\n", steps);
            return 2;
        }
        if (batch_size < 1 || batch_size > 1024) {
            fprintf(stderr, "ERROR: --batch %d out of accepted range [1, 1024]\n", batch_size);
            return 2;
        }
        if (workers < 1 || workers > 64) {
            fprintf(stderr, "ERROR: --workers %d out of accepted range [1, 64]\n", workers);
            return 2;
        }
        /* W2500-2446: Warn when train and val files are byte-identical */
        if (train_path && val_path) {
            size_t tlen_chk = 0u, vlen_chk = 0u;
            uint64_t th = wubu_fnv1a_file(train_path, &tlen_chk);
            uint64_t vh = wubu_fnv1a_file(val_path, &vlen_chk);
            if (tlen_chk > 0u && tlen_chk == vlen_chk && th == vh) {
                fprintf(stderr, "WARNING[data-leak]: train (%s) and val (%s) are byte-identical (FNV-1a=%016llx, %zu bytes)!\n",
                        train_path, val_path, (unsigned long long)th, tlen_chk);
            }
        }
        size_t val_len = 0;
        uint8_t *val_buf = val_path ? read_entire_file(val_path, &val_len) : NULL;

        WuBuModel m;
        if (resume_path) {
            if (load_model_with_attn(&m, resume_path, &ao) != 0) {
                fprintf(stderr, "ERROR: failed to resume from %s\n", resume_path);
                free(val_buf);
                return 1;
            }
            if (loops > 0) m.cfg.n_loops = (uint32_t)loops;
            if (has_loop_alpha) m.cfg.loop_alpha = (float)loop_alpha;
            if (has_contrastive) m.cfg.contrastive_gamma = (float)contrastive_gamma;
            if (has_lambda_conf) m.cfg.lambda_conf = (float)lambda_conf;
            if (has_tangent_beta) m.cfg.tangent_beta = (float)tangent_beta;
            if (has_c_min_base) m.cfg.c_min_base = (float)c_min_base;
            if (has_c_min_ratio) m.cfg.c_min_ratio = (float)c_min_ratio;
            if (has_logit_softcap) m.cfg.logit_softcap = (float)logit_softcap;
            if (has_yarn_scale) m.cfg.rope_yarn_scale = (float)rope_yarn_scale;
            if (has_yarn_orig_ctx) m.cfg.rope_yarn_orig_ctx = rope_yarn_orig_ctx;
            if (has_delta_state_clip) m.cfg.delta_state_clip = (float)delta_state_clip;
            if (has_doc_reset_byte) m.cfg.doc_reset_byte = doc_reset_byte;
            if (has_mtp_steps || has_mtp_depth || has_ngram_buckets || has_mtp_weight || has_patch_size || has_patch_entropy || delta_mem || has_delta_rank || has_delta_beta ||
                per_head_curv || adaptive_tangent_beta || orth_inject || has_res_init_scale || attn_qk_norm || has_attn_score_softcap ||
                head_gate || value_res || res_scale || tie_embeddings || has_ffn_act || mtp_tie_head || patch_local_rec ||
                has_ff || fast_silu || has_ffn_topk || any_wave3_override(&w3)) {
                WuBuConfig ov = m.cfg;
                if (has_mtp_steps) ov.mtp_steps = (uint32_t)mtp_steps;
                if (has_mtp_depth) {
                    if (mtp_depth <= 0) ov.mtp_steps = 1u;
                    else { ov.mtp_steps = (uint32_t)mtp_depth + 1u; ov.mtp_tie_head = 1u; ov.mtp_seq = 1u; }
                }
                if (has_ngram_buckets) ov.ngram_buckets = ngram_buckets;
                if (has_mtp_weight) ov.mtp_weight = (float)mtp_weight;
                if (has_patch_size) ov.patch_size = (uint32_t)patch_size;
                if (has_patch_entropy) ov.patch_entropy_thresh = (float)patch_entropy_thresh;
                if (delta_mem || has_delta_rank || has_delta_beta) ov.delta_mem = 1u;
                if (has_delta_rank) ov.delta_rank = (uint32_t)delta_rank;
                if (has_delta_beta) ov.delta_beta_init = (float)delta_beta_init;
                if (per_head_curv) ov.per_head_curv = 1u;
                if (adaptive_tangent_beta) ov.adaptive_tangent_beta = 1u;
                if (orth_inject) ov.orth_inject = 1u;
                if (has_res_init_scale) ov.res_init_scale = (uint32_t)res_init_scale;
                if (attn_qk_norm) ov.attn_qk_norm = 1u;
                if (has_attn_score_softcap) ov.attn_score_softcap = (float)attn_score_softcap;
                if (head_gate) ov.head_gate = 1u;
                if (value_res) ov.value_res = 1u;
                if (res_scale) ov.res_scale = 1u;
                if (tie_embeddings) ov.tie_embeddings = 1u;
                if (has_ffn_act) ov.ffn_act = (uint32_t)ffn_act;
                if (has_ff) ov.d_ff = (uint32_t)ff_width;
                if (fast_silu) ov.fast_silu = 1u;
                if (has_ffn_topk) ov.ffn_topk = (uint32_t)ffn_topk;
                if (mtp_tie_head) ov.mtp_tie_head = 1u;
                if (patch_local_rec) ov.patch_local_rec = 1u;
                apply_wave3_overrides(&ov, &w3);
                wubu_free(&m);
                if (wubu_load_with_config(&m, resume_path, &ov) != 0) {
                    fprintf(stderr, "ERROR: failed to warm-start resume from %s\n", resume_path);
                    free(val_buf);
                    return 1;
                }
            }
            apply_pretrain_overrides(&m.cfg, &pretrain_ov);
            if (mup_base_width) m.cfg.mup_base_width = mup_base_width;
            printf("[WuBu] Resumed %s at step=%llu tokens=%llu best_bpc=%.4f\n",
                   resume_path, (unsigned long long)m.step, (unsigned long long)m.tokens_seen, m.best_val_bpc);
        } else {
            WuBuConfig cfg = wubu_preset(scale);
            cfg.euclidean_mode = euclid_mode ? 1u : 0u;
        if (omni_vocab) cfg.vocab_size = WUBU_OMNI_VOCAB_SIZE;
            if (loops > 0) cfg.n_loops = (uint32_t)loops;
            if (has_loop_alpha) cfg.loop_alpha = (float)loop_alpha;
            if (has_contrastive) cfg.contrastive_gamma = (float)contrastive_gamma;
            if (has_lambda_conf) cfg.lambda_conf = (float)lambda_conf;
            if (has_tangent_beta) cfg.tangent_beta = (float)tangent_beta;
            if (has_c_min_base) cfg.c_min_base = (float)c_min_base;
            if (has_c_min_ratio) cfg.c_min_ratio = (float)c_min_ratio;
            if (has_mtp_steps) cfg.mtp_steps = (uint32_t)mtp_steps;
            if (has_mtp_depth) {
                if (mtp_depth <= 0) cfg.mtp_steps = 1u;
                else { cfg.mtp_steps = (uint32_t)mtp_depth + 1u; cfg.mtp_tie_head = 1u; cfg.mtp_seq = 1u; }
            }
            if (has_ngram_buckets) cfg.ngram_buckets = ngram_buckets;
            if (has_mtp_weight) cfg.mtp_weight = (float)mtp_weight;
            if (has_patch_size) cfg.patch_size = (uint32_t)patch_size;
            if (has_patch_entropy) cfg.patch_entropy_thresh = (float)patch_entropy_thresh;
            if (delta_mem || has_delta_rank || has_delta_beta) cfg.delta_mem = 1u;
            if (has_delta_rank) cfg.delta_rank = (uint32_t)delta_rank;
            if (has_delta_beta) cfg.delta_beta_init = (float)delta_beta_init;
            if (has_logit_softcap) cfg.logit_softcap = (float)logit_softcap;
            if (has_yarn_scale) cfg.rope_yarn_scale = (float)rope_yarn_scale;
            if (has_yarn_orig_ctx) cfg.rope_yarn_orig_ctx = rope_yarn_orig_ctx;
            if (has_delta_state_clip) cfg.delta_state_clip = (float)delta_state_clip;
            if (has_delta_slow_decay) cfg.delta_slow_decay = (float)delta_slow_decay;
            if (has_delta_slow_mix)   cfg.delta_slow_mix   = (float)delta_slow_mix;
            if (has_delta_surprise_gate) cfg.delta_surprise_gate = (float)delta_surprise_gate;
            if (w4_mobius_proj)          cfg.mobius_proj          = 1u;
            if (w4_einstein_readout)     cfg.einstein_readout     = 1u;
            if (w4_product_head_split)   cfg.product_head_split   = w4_product_head_split;
            if (w4_shell_topk)           cfg.shell_topk           = w4_shell_topk;
            if (w4_attn_kv_groups)       cfg.attn_kv_groups       = w4_attn_kv_groups;
            if (w4_ternary_proj)         cfg.ternary_proj         = 1u;
            if (mup_base_width)          cfg.mup_base_width       = mup_base_width;
            if (w4_patch_bigram_ent)     cfg.patch_bigram_ent     = 1u;
            if (has_w4_patch_ent_q)      cfg.patch_ent_quantile   = w4_patch_ent_quantile;
            if (w4_patch_ent_learn_bias) cfg.patch_ent_learn_bias = 1u;
            if (has_w4_patch_len_reg)    cfg.patch_len_reg        = w4_patch_len_reg;
            if (w4_patch_halo)           cfg.patch_halo           = 1u;
            if (has_w4_delta_int)        cfg.delta_integral_mix   = w4_delta_integral_mix;
            if (w4_delta_decoupled_gates) cfg.delta_decoupled_gates = 1u;
            if (w4_delta_decay_write_scale) cfg.delta_decay_write_scale = 1u;
            if (w4_attn_mix_gate)        cfg.attn_mix_gate        = 1u;
            if (w4_attn_hyp_evict)       cfg.attn_hyp_evict       = 1u;
            if (max_ctx_cli > 0u)        cfg.max_ctx              = max_ctx_cli;
            if (max_gen_cli > 0u)        cfg.max_gen              = max_gen_cli;
            if (w5_attn_head_dim > 0u)   cfg.attn_head_dim        = w5_attn_head_dim;
            if (w5_emb_rms_scale)        cfg.emb_rms_scale        = 1u;
            if (w5_emb_dropout > 0.0f)   cfg.emb_dropout          = w5_emb_dropout;
            if (w5_emb_wd > 0.0f)        cfg.emb_weight_decay     = w5_emb_wd;
            if (w5_lm_out_scale > 0.0f && fabsf(w5_lm_out_scale - 1.0f) > 1e-6f) cfg.lm_output_scale = w5_lm_out_scale;
            if (w5_curv_grad_cap > 0.0f) cfg.curv_grad_cap        = w5_curv_grad_cap;
            if (w5_curv_prior > 0.0f)    cfg.curv_prior_lambda    = w5_curv_prior;
            if (has_patch_entropy)       cfg.patch_entropy_thresh = (float)patch_entropy_thresh;
            if (has_doc_reset_byte) cfg.doc_reset_byte = doc_reset_byte;
            if (per_head_curv) cfg.per_head_curv = 1u;
            if (adaptive_tangent_beta) cfg.adaptive_tangent_beta = 1u;
            if (orth_inject) cfg.orth_inject = 1u;
            if (has_res_init_scale) cfg.res_init_scale = (uint32_t)res_init_scale;
            if (attn_qk_norm) cfg.attn_qk_norm = 1u;
            if (has_attn_score_softcap) cfg.attn_score_softcap = (float)attn_score_softcap;
            if (head_gate) cfg.head_gate = 1u;
            if (value_res) cfg.value_res = 1u;
            if (res_scale) cfg.res_scale = 1u;
            if (tie_embeddings) cfg.tie_embeddings = 1u;
            if (has_ffn_act) cfg.ffn_act = (uint32_t)ffn_act;
            if (has_ff) cfg.d_ff = (uint32_t)ff_width;
            if (fast_silu) cfg.fast_silu = 1u;
            if (has_ffn_topk) cfg.ffn_topk = (uint32_t)ffn_topk;
            if (mtp_tie_head) cfg.mtp_tie_head = 1u;
            if (patch_local_rec) cfg.patch_local_rec = 1u;
            apply_wave3_overrides(&cfg, &w3);
            apply_pretrain_overrides(&cfg, &pretrain_ov);
            apply_attn_overrides(&cfg, &ao);
            if (wubu_init(&m, &cfg, seed) != 0) {
                fprintf(stderr, "ERROR: model init failed\n");
                free(val_buf);
                return 1;
            }
        }

        WuBuTrainConfig tc;
        memset(&tc, 0, sizeof(tc));
        tc.steps          = steps;
        tc.max_seconds    = max_seconds;
        tc.batch_size     = batch_size;
        tc.num_workers    = workers;
        tc.lr_max         = lr;
        tc.lr_min         = lr * 0.08;
        tc.warmup_steps   = (steps >= 40) ? (steps / 12) : 2;
        tc.weight_decay   = 0.01;
        tc.grad_clip      = 1.0;
        tc.hclip_riem     = 2.0;
        tc.eval_every     = (steps >= 100) ? (steps / 10) : 10;
        if (tc.eval_every < 5) tc.eval_every = 5;
        tc.eval_batches   = 48;
        tc.seed           = seed;
        tc.save_opt_state = save_opt;
        tc.live_probes    = live_probes;
        tc.stoch_loops    = stoch_loops;
        tc.ema_decay       = ema_decay;
        tc.zclip_z         = zclip_z;
        tc.zclip_ema       = zclip_ema;
        tc.muon_mom_warmup = muon_mom_warmup;
        tc.muon_rms_match  = muon_rms_match;
        tc.mup_base_width  = mup_base_width;
        tc.curv_lr_scale   = curv_lr_scale;
        tc.eval_stride     = eval_stride;
        tc.dual_slot_save  = dual_slot;
        wubu_install_signal_handlers();
        tc.muon_polar_express  = muon_polar_express;
        tc.cautious_opt        = cautious_opt;
        tc.normuon             = normuon;
        tc.riem_adam           = riem_adam;
        tc.muon_gram_ns        = muon_gram_ns;
        tc.muon_soft_alpha     = muon_soft_alpha;
        tc.muon_aspect_scale   = muon_aspect_scale;
        tc.muon_io_clip        = muon_io_clip;
        tc.curv_max            = curv_max;
        tc.spike_rollback_mult = spike_rollback_mult;
        tc.max_bn2_guard       = max_bn2_guard;
        tc.mtp_warmup_steps = mtp_warmup_steps;
        tc.save_path      = save_path;
        tc.grad_accum     = grad_accum;
        tc.accum_steps    = accum_steps;
        tc.eval_history_path = eval_history_path;
        {
            char cfg_err[256];
            if (wubu_validate_config(&m.cfg, cfg_err, sizeof(cfg_err)) != 0) {
                fprintf(stderr, "ERROR: invalid model config: %s\n", cfg_err);
                wubu_free(&m);
                free(val_buf);
                return 2;
            }
        }
        tc.lr_schedule    = (WuBuLrSchedule)m.cfg.lr_schedule;
        tc.warmup_frac    = (double)m.cfg.warmup_frac;
        tc.decay_frac     = (double)m.cfg.decay_frac;
        tc.min_lr_ratio   = (double)m.cfg.min_lr_ratio;
        tc.anneal_only    = false;
        tc.z_loss         = (double)m.cfg.z_loss;
        tc.opt_type       = (WuBuOptType)m.cfg.opt_type;
        tc.muon_lr        = (double)m.cfg.muon_lr;
        tc.muon_beta      = (double)m.cfg.muon_beta;
        tc.ns_steps       = (int)m.cfg.ns_steps;
        tc.ns_a           = (double)m.cfg.ns_a;
        tc.ns_b           = (double)m.cfg.ns_b;
        tc.ns_c           = (double)m.cfg.ns_c;
        char dist_peers[2048];
        dist_peers[0] = '\0';
        if (dist_world > 1) {
            if (!build_dist_peers(dist_peers, sizeof(dist_peers), dist_master, dist_port, dist_world)) {
                fprintf(stderr, "ERROR: invalid --dist-* peer configuration\n");
                wubu_free(&m);
                free(val_buf);
                return 1;
            }
        }
        tc.hive_rank      = dist_rank;
        tc.hive_world     = dist_world;
        tc.hive_peers     = (dist_world > 1) ? dist_peers : NULL;

        WuBuTrainStats st;
        int rc = 0;
        if (stream_stdin) {
            rc = wubu_train_stream(&m, stdin, ring_kb * 1024u, val_buf, val_len, &tc, &st);
        } else {
            size_t train_len = 0;
            uint8_t *train_buf = read_entire_file(train_path, &train_len);
            if (!train_buf) {
                fprintf(stderr, "ERROR: cannot read %s\n", train_path);
                wubu_free(&m);
                free(val_buf);
                return 1;
            }
            rc = wubu_train(&m, train_buf, train_len, val_buf, val_len, &tc, &st);
            free(train_buf);
        }

        if (rc == 0) {
            printf("\n[WuBu] Done! steps=%llu tokens=%llu time=%.2fs (%.1f tok/s)\n",
                   (unsigned long long)st.steps_done, (unsigned long long)st.total_tokens,
                   st.elapsed_sec, st.tok_per_sec);
            if (stream_stdin) {
                printf("  streamed_bytes=%llu (%.1f KB) | ring_budget=%zu KB | disk_downloaded=0 B\n",
                       (unsigned long long)st.stream_bytes_read,
                       (double)st.stream_bytes_read / 1024.0,
                       st.ring_budget_bytes / 1024u);
            }
            printf("  final_train=%.4f | best_val=%.4f (%.4f BPC, PPL %.2f) | final_val=%.4f (%.4f BPC, PPL %.2f)\n",
                   st.final_train_loss, st.best_val_loss, st.best_val_bpc, st.best_val_ppl,
                   st.final_val_loss, st.final_val_bpc, st.final_val_ppl);
            printf("  saved checkpoint (atomic): %s\n", save_path);
        }
        wubu_free(&m);
        free(val_buf);
        return rc;
    }

    if (plato_key_selftest) {
        return wubu_plato_key_selftest();
    }

    if (eval_needle_len > 0u && !train_path && !eval_path && !load_path) {
        WuBuConfig ncfg = wubu_preset(scale);
        if (max_ctx_cli > 0u) ncfg.max_ctx = max_ctx_cli;
        WuBuModel nm;
        if (wubu_init(&nm, &ncfg, seed) != 0) {
            fprintf(stderr, "ERROR: failed to initialize model for --eval-needle-len\n");
            return 1;
        }
        WuBuKVFSNeedleReport rep;
        const char *kdir = kvfs_dir ? kvfs_dir : "/tmp/wubu_kvfs_needle";
        if (wubu_kvfs_eval_needle(&nm, kdir, "WuBu-Key: 948271-Hyperbolic",
                                  eval_needle_len, kvfs_page_tokens, kvfs_ram_pages,
                                  kvfs_quant_mode, &rep) != 0) {
            fprintf(stderr, "ERROR: wubu_kvfs_eval_needle failed\n");
            wubu_free(&nm);
            return 1;
        }
        printf("[WuBu KVFS-NEEDLE] haystack=%zu needle_pos=%zu page=%u top1=%u hit_topk=%d crc_ok=%d "
               "needle_bpc=%.4f cold_bpc=%.4f delta=%.4f | ram=%zu B pages=%llu evict=%llu | %.1f tok/s (%.3fs)\n",
               rep.haystack_len, rep.needle_pos, rep.needle_page_idx, rep.retrieved_top1_page,
               rep.needle_page_hit_topk ? 1 : 0, rep.crc_all_valid ? 1 : 0,
               rep.needle_bpc, rep.cold_bpc, rep.bpc_delta,
               rep.peak_ram_bytes, (unsigned long long)rep.pages_written,
               (unsigned long long)rep.evictions, rep.tok_per_sec, rep.elapsed_sec);
        wubu_free(&nm);
        return (rep.needle_page_hit_topk && rep.crc_all_valid) ? 0 : 1;
    }

    if (zephyr_selftest) {
        WuBuZephyrCfg zc;
        wubu_zephyr_default_cfg(&zc);
        size_t n_samp = (size_t)((float)zc.sample_rate * zc.duration_secs + 0.5f);
        float *ref = (float *)calloc(n_samp, sizeof(float));
        float *rec = (float *)calloc(n_samp, sizeof(float));
        uint8_t *tile = (uint8_t *)calloc((size_t)zc.res * zc.res * 3u, 1u);
        if (!ref || !rec || !tile) { free(ref); free(rec); free(tile); return 1; }
        for (size_t i = 0; i < n_samp; i++) {
            double t = (double)i / (double)zc.sample_rate;
            ref[i] = (float)(0.45 * sin(2.0 * 3.141592653589793 * 440.0 * t) +
                             0.25 * sin(2.0 * 3.141592653589793 * 880.0 * t) +
                             0.15 * sin(2.0 * 3.141592653589793 * 1760.0 * t));
        }
        size_t nw = 0u;
        WuBuZephyrHeader hdr;
        int rc_e = wubu_zephyr_encode_rgb(&zc, ref, n_samp, tile);
        int rc_h = wubu_zephyr_read_header(tile, zc.res, zc.header_h, zc.peak_bar_w, &hdr);
        int rc_d = wubu_zephyr_decode_rgb(&zc, tile, rec, n_samp, &nw);
        double snr = wubu_zephyr_snr_db(ref, rec, nw);
        printf("[WuBuZephyr] res=%u sr=%u n_fft=%u hdr_valid=%d peak=%.4f snr_db=%.2f\n",
               zc.res, hdr.sample_rate, hdr.n_fft, (int)hdr.valid, hdr.peak_amp, snr);
        free(ref); free(rec); free(tile);
        return (rc_e == 0 && rc_h == 0 && rc_d == 0 && hdr.valid && snr > 15.0) ? 0 : 1;
    }

    if (eval_lp_path) {
        WuBuModel m;
        if (wubu_load(&m, eval_lp_path) != 0) {
            fprintf(stderr, "ERROR: cannot load checkpoint %s\n", eval_lp_path);
            return 1;
        }
        if (loops > 0) m.cfg.n_loops = (uint32_t)loops;
        if (has_loop_alpha) m.cfg.loop_alpha = (float)loop_alpha;
        if (has_contrastive) m.cfg.contrastive_gamma = (float)contrastive_gamma;
        (void)stdin_jsonl;
        int rc = run_eval_logprobs_stdin(&m);
        wubu_free(&m);
        return rc;
    }

    if (eval_path) {
        WuBuModel m;
        if ((mmap_load ? wubu_load_mmap(&m, eval_path) : (dual_slot ? wubu_load_dual_slot(&m, eval_path) : load_model_with_attn(&m, eval_path, &ao))) != 0) {
            fprintf(stderr, "ERROR: cannot load checkpoint %s\n", eval_path);
            return 1;
        }
        if (has_mtp_steps || has_mtp_depth || has_ngram_buckets || has_mtp_weight || has_patch_size || has_patch_entropy || any_wave3_override(&w3)) {
            WuBuConfig ov = m.cfg;
            if (has_mtp_steps) ov.mtp_steps = (uint32_t)mtp_steps;
            if (has_mtp_depth) {
                if (mtp_depth <= 0) ov.mtp_steps = 1u;
                else { ov.mtp_steps = (uint32_t)mtp_depth + 1u; ov.mtp_tie_head = 1u; ov.mtp_seq = 1u; }
            }
            if (has_ngram_buckets) ov.ngram_buckets = ngram_buckets;
            if (has_mtp_weight) ov.mtp_weight = (float)mtp_weight;
            if (has_patch_size) ov.patch_size = (uint32_t)patch_size;
            if (has_patch_entropy) ov.patch_entropy_thresh = (float)patch_entropy_thresh;
            apply_wave3_overrides(&ov, &w3);
            wubu_free(&m);
            if (wubu_load_with_config(&m, eval_path, &ov) != 0) {
                fprintf(stderr, "ERROR: cannot warm-start load checkpoint %s\n", eval_path);
                return 1;
            }
        }
        if (loops > 0) m.cfg.n_loops = (uint32_t)loops;
        if (has_loop_alpha) m.cfg.loop_alpha = (float)loop_alpha;
        if (has_contrastive) m.cfg.contrastive_gamma = (float)contrastive_gamma;
        if (has_lambda_conf) m.cfg.lambda_conf = (float)lambda_conf;
        if (has_tangent_beta) m.cfg.tangent_beta = (float)tangent_beta;
        if (has_c_min_base) m.cfg.c_min_base = (float)c_min_base;
        if (has_c_min_ratio) m.cfg.c_min_ratio = (float)c_min_ratio;
        apply_pretrain_overrides(&m.cfg, &pretrain_ov);
        printf("[WuBu Eval] %s | mode=%s | params=%zu (%uL, d=%u, H=%u, ff=%u, ctx=%u) | step=%llu tokens=%llu\n",
               eval_path, m.cfg.euclidean_mode ? "EUCLID" : "POINCARE",
               m.n_params, m.cfg.n_layers, m.cfg.d_model, m.cfg.n_heads,
               m.cfg.d_ff, m.cfg.ctx_len, (unsigned long long)m.step, (unsigned long long)m.tokens_seen);
        printf("  Learned curvatures c_l: [");
        for (uint32_t l = 0; l < m.cfg.n_layers; l++) {
            printf("%s%.4f", l ? ", " : "", wubu_layer_curvature(&m, l));
        }
        printf("]\n");
        if (m.cfg.delta_mem != 0u) {
            uint32_t dR = m.cfg.delta_rank;
            if (dR == 0u) dR = m.cfg.d_model / m.cfg.n_heads;
            if (dR > 32u) dR = 32u;
            printf("  DeltaNet-2 associative memory: rank R=%u/head (DR=%u) | beta_init=%.3f\n",
                   dR, dR * m.cfg.n_heads, (double)m.cfg.delta_beta_init);
        }

        double overall_bpc = m.best_val_bpc, overall_ppl = 0.0;
        if (val_path) {
            size_t vlen = 0;
            uint8_t *vbuf = read_entire_file(val_path, &vlen);
            if (vbuf) {
                WuBuEvalStats ev;
                if (wubu_eval_bytes_ex(&m, vbuf, vlen, 256, eval_stride, 0u, &ev) == 0) {
                    overall_bpc = ev.bpc;
                    overall_ppl = ev.ppl;
                    printf("  OVERALL val (%zu tok): loss=%.4f  BPC=%.4f  PPL=%.2f  max_bn2=%.5f\n",
                           ev.tokens_evaluated, ev.loss, ev.bpc, ev.ppl, ev.max_ball_norm2);
                }
                if (sweep_loops) {
                    printf("  Loop-depth sweep (K=1..%u):\n", WUBU_MODEL_MAX_LOOPS);
                    for (uint32_t k = 1u; k <= WUBU_MODEL_MAX_LOOPS; k++) {
                        WuBuEvalStats sev;
                        if (wubu_eval_bytes_ex(&m, vbuf, vlen, 32, eval_stride, k, &sev) == 0) {
                            printf("    K=%u | BPC=%.4f | PPL=%.2f | %.0f tok/s\n",
                                   k, sev.bpc, sev.ppl, sev.eval_tok_per_sec);
                        }
                    }
                }
                free(vbuf);
            }
        }
        if (val_domains) {
            char *copy = (char *)malloc(strlen(val_domains) + 1u);
            if (copy) {
                strcpy(copy, val_domains);
                char *tok = strtok(copy, ",");
                while (tok) {
                    char *colon = strchr(tok, ':');
                    if (colon) {
                        *colon = '\0';
                        const char *dname = tok;
                        const char *dpath = colon + 1;
                        size_t dlen = 0;
                        uint8_t *dbuf = read_entire_file(dpath, &dlen);
                        if (dbuf) {
                            WuBuEvalStats dev;
                            if (wubu_eval_bytes(&m, dbuf, dlen, 128, &dev) == 0) {
                                printf("  domain %-16s (%zu tok): loss=%.4f  BPC=%.4f  PPL=%.2f\n",
                                       dname, dev.tokens_evaluated, dev.loss, dev.bpc, dev.ppl);
                            }
                            free(dbuf);
                        }
                    }
                    tok = strtok(NULL, ",");
                }
                free(copy);
            }
        }

        {
            double cmin = 0.0, cmax = 0.0, cmean = 0.0;
            bool collapsed = wubu_curvature_collapse_check(&m, &cmin, &cmax, &cmean);
            printf("  Curvature probe: min=%.4f max=%.4f mean=%.4f collapse=%s\n",
                   cmin, cmax, cmean, collapsed ? "YES" : "no");
        }
        char bench_out[512];
        double infer_tps = 0.0;
        wubu_generate(&m, "ROMEO:\n", 256, 0.75, 0.90, 42ULL, bench_out, sizeof(bench_out), &infer_tps);
        print_2026_scorecard(&m, overall_bpc, overall_ppl, infer_tps);
        if (scorecard_json_path) {
            write_scorecard_json(scorecard_json_path, &m, overall_bpc, overall_ppl, infer_tps);
        }
        if (slop_gate) {
            WuBuSlopReport sr;
            int slop_rc = wubu_slop_verdict(&m, (const uint8_t *)bench_out, strlen(bench_out), &sr);
            printf("  Slop verdict: score=%d/4 (8gram_rep=%.3f H=%.3f KL=%.3f self_bpc=%.3f) => %s\n",
                   sr.slop_score, sr.rep_8gram_ratio, sr.shannon_entropy, sr.unigram_kl, sr.self_bpc,
                   slop_rc ? "FAIL" : "PASS");
            if (slop_rc != 0) {
                wubu_free(&m);
                return 2;
            }
        }
        wubu_free(&m);
        return 0;
    }

    if (load_path) {
        WuBuModel m;
        if (load_model_with_attn(&m, load_path, &ao) != 0) {
            fprintf(stderr, "ERROR: cannot load checkpoint %s\n", load_path);
            return 1;
        }
        if (has_mtp_steps || has_mtp_depth || has_ngram_buckets || has_mtp_weight || has_patch_size || has_patch_entropy || any_wave3_override(&w3)) {
            WuBuConfig ov = m.cfg;
            if (has_mtp_steps) ov.mtp_steps = (uint32_t)mtp_steps;
            if (has_mtp_depth) {
                if (mtp_depth <= 0) ov.mtp_steps = 1u;
                else { ov.mtp_steps = (uint32_t)mtp_depth + 1u; ov.mtp_tie_head = 1u; ov.mtp_seq = 1u; }
            }
            if (has_ngram_buckets) ov.ngram_buckets = ngram_buckets;
            if (has_mtp_weight) ov.mtp_weight = (float)mtp_weight;
            if (has_patch_size) ov.patch_size = (uint32_t)patch_size;
            if (has_patch_entropy) ov.patch_entropy_thresh = (float)patch_entropy_thresh;
            apply_wave3_overrides(&ov, &w3);
            wubu_free(&m);
            if (wubu_load_with_config(&m, load_path, &ov) != 0) {
                fprintf(stderr, "ERROR: cannot warm-start load checkpoint %s\n", load_path);
                return 1;
            }
        }
        if (loops > 0) m.cfg.n_loops = (uint32_t)loops;
        if (has_loop_alpha) m.cfg.loop_alpha = (float)loop_alpha;
        if (has_contrastive) m.cfg.contrastive_gamma = (float)contrastive_gamma;
        if (has_lambda_conf) m.cfg.lambda_conf = (float)lambda_conf;
        if (has_tangent_beta) m.cfg.tangent_beta = (float)tangent_beta;
        if (has_c_min_base) m.cfg.c_min_base = (float)c_min_base;
        if (has_c_min_ratio) m.cfg.c_min_ratio = (float)c_min_ratio;
        apply_pretrain_overrides(&m.cfg, &pretrain_ov);
        if (live_mode || interactive) {
            printf("WuBu %s REPL (type text + Enter; commands: /save, Ctrl+D to quit)\n",
                   live_mode ? "LIVE-USE + LIVE-ADAPT" : "Interactive");
            char line[1024];
            char out[4096];
            bool adapted_any = false;
            while (printf("\n> "), fflush(stdout), fgets(line, sizeof(line), stdin)) {
                size_t l = strlen(line);
                if (l > 0 && line[l - 1] == '\n') line[--l] = '\0';
                if (l == 0) continue;
                if (strcmp(line, "/save") == 0) {
                    const char *dst = (strcmp(save_path, "checkpoints/wubu.wubu") == 0 && load_path) ? load_path : save_path;
                    if (wubu_save(&m, dst, save_opt) == 0) printf("[saved atomically to %s]\n", dst);
                    continue;
                }
                double tps = 0.0;
                if (spec_mtp) {
                    double acc = 0.0;
                    wubu_generate_speculative(&m, line, gen_tokens, out, sizeof(out), &tps, &acc);
                    printf("%s\n[%.1f tok/s | accept=%.1f%%]", out, tps, 100.0 * acc);
                } else {
                    wubu_generate(&m, line, gen_tokens, temp, top_p, seed++, out, sizeof(out), &tps);
                    printf("%s\n[%.1f tok/s]", out, tps);
                }
                if (live_mode && l >= 4u) {
                    double bpc0 = 0.0, bpc1 = 0.0, bn2 = 0.0;
                    if (wubu_adapt_online(&m, (const uint8_t *)line, l, adapt_steps, adapt_lr, &bpc0, &bpc1, &bn2) == 0) {
                        printf(" [live-adapt %d steps: BPC %.4f -> %.4f | bn2=%.4f | step=%llu]",
                               adapt_steps, bpc0, bpc1, bn2, (unsigned long long)m.step);
                        adapted_any = true;
                    }
                }
                printf("\n");
            }
            if (live_mode && adapted_any && save_path) {
                wubu_save(&m, save_path, save_opt);
                printf("\n[WuBu --live] Saved adapted checkpoint atomically to %s (step=%llu)\n",
                       save_path, (unsigned long long)m.step);
            }
        } else {
            const char *p = prompt ? prompt : "ROMEO:\n";
            char *out = (char *)malloc((size_t)gen_tokens + strlen(p) + 64u);
            if (!out) { wubu_free(&m); return 1; }
            double tps = 0.0;
            if (spec_mtp) {
                double acc = 0.0;
                wubu_generate_speculative(&m, p, gen_tokens, out, (size_t)gen_tokens + strlen(p) + 64u, &tps, &acc);
                printf("%s\n", out);
                fprintf(stderr, "[WuBu speculative MTP: %.1f tok/s | accept=%.1f%%]\n", tps, 100.0 * acc);
            } else {
                wubu_generate(&m, p, gen_tokens, temp, top_p, seed, out, (size_t)gen_tokens + strlen(p) + 64u, &tps);
                printf("%s\n", out);
                fprintf(stderr, "[WuBu inference: %.1f tok/s]\n", tps);
            }
            free(out);
        }
        if (eval_carry && val_path) {
        size_t ev_len = 0;
        uint8_t *ev_data = read_entire_file(val_path, &ev_len);
        if (ev_data && ev_len > 2u) {
            WuBuEvalStats cev;
            if (wubu_eval_bytes_carry(&m, ev_data, ev_len, 2048u, &cev) == 0) {
                printf("[WuBu CARRY-EVAL] tokens=%zu loss=%.4f (%.4f BPC, PPL %.2f) | %.1f tok/s\n",
                       cev.tokens_evaluated, cev.loss, cev.bpc, cev.ppl, cev.eval_tok_per_sec);
            }
        }
        free(ev_data);
    }
    if (eval_needle > 0) {
        double nbpc = 0.0, cbpc = 0.0;
        if (wubu_eval_needle_retrieval(&m, "WuBu-Key: 948271-Hyperbolic", (size_t)eval_needle, &nbpc, &cbpc) == 0) {
            printf("[WuBu NEEDLE-EVAL] haystack=%d needle_bpc=%.4f cold_bpc=%.4f delta=%.4f\n",
                   eval_needle, nbpc, cbpc, nbpc - cbpc);
        }
    }
    wubu_free(&m);
        return 0;
    }

    print_usage(argv[0]);
    return 0;
}
