#include "wubu_json_util.h"
#include "wubu_model.h"
#include "wubu_radial_tower.h"
#include "wubu_fmatrix_mix.h"
#include "wubu_omni.h"
#include "wubu_plato_key.h"
#include "wubu_nest_merge.h"
#include "wubu_kvfs.h"
#include "wubu_kvfs_pager.h"
#include "wubu_ball_memory.h"
#include "wubu_kv_recall.h"
#include "wubu_rlvr.h"
#include "wubu_hyper_rl.h"
#include "wubu_live_rl.h"
#include "wubu_continual_train.h"
#include "wubu_flex_infer.h"
#include "wubu_bitball.h"
#include "wubu_ball_moe.h"
#include "wubu_physics_scale.h"
#include "wubu_ball_lora.h"
#include "wubu_wizard_shard.h"
#include "wubu_ckpt_shard.h"
#include "wubu_mother_seed_live.h"
#include "wubu_ball_ttc.h"
#include "wubu_curriculum.h"
#include "wubu_elastic_loop.h"
#include "wubu_riemann_opt.h"
#include "wubu_nemo_opt.h"
#include "wubu_nemo_guard_eval.h"
#include "wubu_nemo_data.h"
#include "wubu_nemo_gym.h"
#include "wubu_nemo_speech.h"
#include "wubu_cli_wiring.h"
#include "wubu_gpu_backend.h"
#include "wubu_fastpath.h"
#include "wubu_kv_recall.h"
#include "wubu_wizard_distill.h"
#include "wubu_flex_train.h"
#include "wubu_fastgemm.h"
#include "wubu_aether_sync.h"
#include "wubu_omni_unify.h"
#include "wubu_omni_world.h"
#include "wubu_omni_reason.h"
#include "wubu_omni_systems.h"
#include "wubu_omni_canvas.h"
#include "wubu_ingest.h"
#include "wubu_speech_duplex.h"
#include "wubu_os_tool_rl.h"
/* The live CLI binary links the tested core module translation units directly so
 * --ttc-budget and --curriculum execute the exact same implementations that the
 * unit suites verify (they remain test units in Makefile SRCS-free binaries).
 * These translation units are optimized for the test build flags; relax the
 * aggressive -O3 warnings that only fire on their internal self-test helpers. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#pragma GCC diagnostic ignored "-Warray-bounds"
#pragma GCC diagnostic ignored "-Wstringop-overread"
#pragma GCC diagnostic ignored "-Wstringop-overflow"
#endif
#include "wubu_ball_ttc.c"
#include "wubu_curriculum.c"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <errno.h>

static void continual_apply_hebb_cli(WuBuContinualCfg *ccfg, bool enabled,
                                     const char *hebb_path, double lr,
                                     double decay, double gate, double radius,
                                     long nfeat, double gain)
{
    if (!enabled || !ccfg) return;
    ccfg->hebb_enabled = true;
    if (lr > 0.0) ccfg->hebb_cfg.lr = lr;
    if (decay >= 0.0) ccfg->hebb_cfg.decay = decay;
    if (gate >= 0.0) ccfg->hebb_cfg.gate = gate;
    if (radius > 0.0) ccfg->hebb_cfg.ball_radius = radius;
    if (nfeat > 0) ccfg->hebb_cfg.n_feat = (uint32_t)nfeat;
    if (hebb_path) ccfg->hebb_path = hebb_path;
    if (gain >= 0.0) ccfg->hebb_readout_gain = gain;
}

/* Forward --continual-update / --continual-icl-* / --continual-sdft-* to the
 * self-distillation configuration.  Unset options keep the defaults. */
static void continual_apply_update_cli(WuBuContinualCfg *ccfg,
                                       const char *mode_name,
                                       bool icl_threshold_set,
                                       double icl_threshold,
                                       long sdft_tokens,
                                       double sdft_temp,
                                       long sdft_seed,
                                       double isdft_rho)
{
    if (!ccfg) return;
    if (mode_name && mode_name[0]) {
        if (strcmp(mode_name, "sft") == 0)
            ccfg->update_mode = WUBU_CONTINUAL_UPDATE_SFT;
        else if (strcmp(mode_name, "sdft") == 0)
            ccfg->update_mode = WUBU_CONTINUAL_UPDATE_SDFT;
        else if (strcmp(mode_name, "isdft") == 0)
            ccfg->update_mode = WUBU_CONTINUAL_UPDATE_ISDFT;
    }
    if (icl_threshold_set) ccfg->icl_gap_threshold = icl_threshold;
    if (sdft_tokens > 0) ccfg->sdft_max_tokens = (size_t)sdft_tokens;
    if (sdft_temp > 0.0) ccfg->sdft_temperature = sdft_temp;
    if (sdft_seed > 0) ccfg->sdft_seed = (uint64_t)sdft_seed;
    if (isdft_rho > 0.0) ccfg->isdft_rho = isdft_rho;
}

static int continual_hebb_readout_hook(void *user, const uint8_t *ctx,
                                       size_t ctx_len, double gain,
                                       float *logits, uint32_t vocab)
{
    return wubu_continual_session_hebb_bias(
        (const WuBuContinualSession *)user, ctx, ctx_len, gain, logits, vocab);
}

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

static uint8_t *read_stream_all(FILE *fp, size_t *out_len)
{
    if (!fp || !out_len) return NULL;
    size_t cap = 4096u, len = 0u;
    uint8_t *buf = (uint8_t *)malloc(cap + 1u);
    if (!buf) return NULL;
    for (;;) {
        if (len == cap) {
            size_t ncap = cap * 2u;
            uint8_t *nb = (uint8_t *)realloc(buf, ncap + 1u);
            if (!nb) { free(buf); return NULL; }
            buf = nb;
            cap = ncap;
        }
        size_t got = fread(buf + len, 1u, cap - len, fp);
        len += got;
        if (got == 0u) break;
    }
    if (ferror(fp)) { free(buf); return NULL; }
    buf[len] = 0;
    *out_len = len;
    return buf;
}

/* Read a continual payload/response/canary from a path; "-" means stdin. */
static uint8_t *read_path_bytes(const char *path, size_t *out_len)
{
    if (!path || !out_len) return NULL;
    if (strcmp(path, "-") == 0) return read_stream_all(stdin, out_len);
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    uint8_t *buf = read_stream_all(fp, out_len);
    fclose(fp);
    return buf;
}

/* Built-in interaction used when no caller-supplied payload/response/canary
 * files are given.  The canary is a held-out corpus, not the taught text. */
static const char *const k_continual_default_payload =
    "interaction: teach the sequence alpha beta gamma delta alpha beta gamma delta";
static const char *const k_continual_default_response =
    "alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta";
static const uint8_t k_continual_default_canary[] =
    "held-out canary: alpha beta gamma delta alpha beta gamma delta\n"
    "held-out canary: gamma delta alpha beta delta gamma beta alpha\n"
    "held-out canary: alpha gamma beta delta beta delta alpha gamma\n"
    "held-out canary: delta beta gamma alpha gamma alpha delta beta\n"
    "held-out canary: alpha beta gamma delta alpha beta gamma delta\n"
    "held-out canary: beta gamma delta alpha delta alpha gamma beta\n"
    "held-out canary: gamma beta alpha delta alpha delta beta gamma\n"
    "held-out canary: delta alpha beta gamma gamma beta alpha delta\n";

/* Load the canary from a path ("-" = stdin) or fall back to the built-in one.
 * On success *owned is non-NULL only when the buffer was heap-allocated. */
static int continual_canary_prepare(const char *path, uint8_t **owned,
                                    const uint8_t **ptr, size_t *len)
{
    if (!owned || !ptr || !len) return -1;
    *owned = NULL;
    if (path) {
        size_t n = 0u;
        uint8_t *buf = read_path_bytes(path, &n);
        if (!buf) return -1;
        *owned = buf;
        *ptr = buf;
        *len = n;
        return 0;
    }
    *ptr = k_continual_default_canary;
    *len = sizeof(k_continual_default_canary) - 1u;
    return 0;
}

/* Load the disjoint locality canary or fall back to the built-in corpus that
 * is unrelated to the taught alpha/beta/gamma/delta vocabulary. */
static int continual_locality_canary_prepare(const char *path, uint8_t **owned,
                                             const uint8_t **ptr, size_t *len)
{
    if (!owned || !ptr || !len) return -1;
    *owned = NULL;
    if (path) {
        size_t n = 0u;
        uint8_t *buf = read_path_bytes(path, &n);
        if (!buf) return -1;
        *owned = buf;
        *ptr = buf;
        *len = n;
        return 0;
    }
    *ptr = wubu_continual_default_locality_canary(len);
    return 0;
}

static void print_continual_result(const char *tag,
                                   const WuBuContinualResult *res)
{
    printf("[WuBu %s] admitted=%d committed=%d rolled_back=%d "
           "target=%.6f->%.6f canary=%.6f->%.6f locality=%.6f->%.6f "
           "locality_evaluated=%d locality_ok=%d kl=%.6f max_bn2=%.6f "
           "params=%zu->%zu grow=%d shrink=%d scale_committed=%d "
           "scale_rolled_back=%d scale_locality_ok=%d hash=%llu->%llu | %s\n",
           tag,
           res->admitted ? 1 : 0, res->committed ? 1 : 0,
           res->rolled_back ? 1 : 0,
           res->target_bpc_before, res->target_bpc_after,
           res->canary_bpc_before, res->canary_bpc_after,
           res->locality_bpc_before, res->locality_bpc_after,
           res->locality_evaluated ? 1 : 0, res->locality_ok ? 1 : 0,
           res->kl_anchor, res->max_bn2_after,
           res->params_before, res->params_after,
           res->scale_grow ? 1 : 0, res->scale_shrink ? 1 : 0,
           res->scale_committed ? 1 : 0,
           res->scale_rolled_back ? 1 : 0,
           res->scale_locality_ok ? 1 : 0,
           (unsigned long long)res->state_hash_before,
           (unsigned long long)res->state_hash_after, res->reason);
    if (res->update_mode_used != WUBU_CONTINUAL_UPDATE_SFT ||
        res->icl_probe_evaluated) {
        const char *mname = (res->update_mode_used == WUBU_CONTINUAL_UPDATE_ISDFT)
                                ? "isdft"
                                : (res->update_mode_used == WUBU_CONTINUAL_UPDATE_SDFT
                                       ? "sdft" : "sft");
        printf("  update_mode=%s icl_probe=%d icl_passed=%d icl_gap=%.6f "
               "student_nll=%.6f teacher_nll=%.6f sdft_kl=%.6f sampled=%zu\n",
               mname, res->icl_probe_evaluated ? 1 : 0,
               res->icl_probe_passed ? 1 : 0, res->icl_gap,
               res->icl_student_nll, res->icl_teacher_nll,
               res->sdft_reverse_kl, res->sdft_sampled_tokens);
    }
}

/* Forward the --scale-* CLI configuration to the interaction-time continual
 * loop.  Continual scaling keeps its AUTO default unless --physics-scale was
 * given explicitly, so calibration-off runs reproduce the recorded behaviour. */
static void continual_apply_scale_cfg(WuBuContinualCfg *ccfg,
                                      const WuBuScaleConfig *scale_cfg,
                                      bool scale_mode_explicit)
{
    if (!ccfg || !scale_cfg) return;
    WuBuScaleMode default_mode = ccfg->scale_cfg.mode;
    ccfg->scale_cfg = *scale_cfg;
    if (!scale_mode_explicit) ccfg->scale_cfg.mode = default_mode;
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
    bool           has_ssm_mask;
    uint32_t       ssm_mask;
    bool           has_ssm_curvature;
    double         ssm_curvature;
    bool           has_nested_balls;
    uint32_t       nested_balls;
    bool           has_muon_curv;
    double         muon_curv;
    bool           has_mp2s;
    bool           mp2s;
    bool           has_mp2s_crms;
    double         mp2s_crms;
    bool           has_loxorel;
    bool           loxorel;
    bool           has_loxorel_eps;
    double         loxorel_eps;
    bool           has_loxorel_gamma;
    double         loxorel_gamma;
    bool           has_loxorel_eta;
    double         loxorel_eta;
    bool           has_loxorel_omega;
    double         loxorel_omega;
    bool           has_loxorel_beta;
    double         loxorel_beta;
    bool           has_llb;
    bool           llb;
    bool           has_llb_dt;
    double         llb_dt;
    bool           has_llb_omega;
    double         llb_omega;
    bool           has_llb_vtilde_max;
    double         llb_vtilde_max;
    bool           has_llb_gamma_h;
    double         llb_gamma_h;
    bool           has_llb_lambda_anc;
    double         llb_lambda_anc;
    bool           has_llb_lambda_par;
    double         llb_lambda_par;
    bool           has_llb_m_e2_raw;
    double         llb_m_e2_raw;
    bool           has_llb_e_cap;
    double         llb_e_cap;
    bool           has_llb_q_max;
    double         llb_q_max;
    bool           has_llb_stem_r0;
    double         llb_stem_r0;
    bool           has_layer_transport;
    bool           layer_transport;
    bool           has_f16_register;
    bool           f16_register;
    bool           has_tangent_flow;
    int            tangent_flow;
    bool           has_tangent_flow_rank;
    int            tangent_flow_rank;
    bool           has_tangent_flow_gain;
    double         tangent_flow_gain;
    bool           has_shell_scale;
    double         shell_scale;
    bool           has_shell_spread_lambda;
    double         shell_spread_lambda;
    bool           has_entail_cone_weight;
    double         entail_cone_weight;
    bool           has_entail_cone_aperture;
    double         entail_cone_aperture;
    bool           has_entail_cone_grad_cap;
    double         entail_cone_grad_cap;
    bool           has_shell_schedule_warmup;
    int            shell_schedule_warmup;
    bool           has_shell_schedule_decay;
    double         shell_schedule_decay;
    bool           has_ball_infonce_weight;
    double         ball_infonce_weight;
    bool           has_ball_infonce_temp;
    double         ball_infonce_temp;
    bool           has_ball_infonce_stride;
    int            ball_infonce_stride;
    bool           has_nest_transition;
    int            nest_transition;
    bool           has_nest_descriptor;
    int            nest_descriptor;
    bool           has_nest_boundary;
    int            nest_boundary;
    bool           has_nest_boundary_k;
    int            nest_boundary_k;

    bool           has_huginn;
    bool           huginn;
    bool           has_huginn_gamma_m;
    double         huginn_gamma_m;
    bool           has_huginn_gamma_a;
    double         huginn_gamma_a;
    bool           has_huginn_lambda_anc;
    double         huginn_lambda_anc;
    bool           has_huginn_pre_max;
    int            huginn_pre_max;
    bool           has_huginn_bptt;
    int            huginn_bptt;
    bool           has_huginn_bridge;
    bool           huginn_bridge;
    bool           has_huginn_bridge_angle;
    double         huginn_bridge_angle;
    bool           has_attn_entropy_floor;
    double         attn_entropy_floor;
    bool           has_attn_entropy_weight;
    double         attn_entropy_weight;
    bool           has_attn_specnorm;
    double         attn_specnorm;
    bool           has_attn_specnorm_iters;
    int            attn_specnorm_iters;
    const char    *ssm_layers_spec;
    const char    *linear_attn_spec;
    bool           has_ball_flow_weight;
    double         ball_flow_weight;
    bool           has_ball_flow_steps;
    int            ball_flow_steps;
    bool           has_ball_flow_noise;
    double         ball_flow_noise;
    bool           has_ball_vae_weight;
    double         ball_vae_weight;
    bool           has_ball_vae_sigma;
    double         ball_vae_sigma;
} WuBuCliTrainOverrides;

/* Parse --ssm-layers <mask|ratio>:
 *   "3:1"       -> 3 linear-time Ball-SSM layers then 1 global Ball-Attention layer
 *   "0,1,2"     -> explicit layer indices selected as Ball-SSM
 *   "0b1010"/"0x5"/"10" -> raw bitmask (bit l = 1 -> layer l is Ball-SSM)
 */
static uint32_t wubu_parse_ssm_layers(const char *spec, uint32_t n_layers)
{
    if (!spec || !*spec || n_layers == 0u) return 0u;
    uint32_t mask = 0u;
    const char *colon = strchr(spec, ':');
    if (colon) {
        unsigned long ssm_n = strtoul(spec, NULL, 10);
        unsigned long attn_n = strtoul(colon + 1, NULL, 10);
        if (ssm_n == 0ul && attn_n == 0ul) return 0u;
        if (ssm_n == 0ul) ssm_n = 1ul;
        if (attn_n == 0ul) attn_n = 1ul;
        uint32_t block = (uint32_t)(ssm_n + attn_n);
        for (uint32_t i = 0; i < n_layers && i < 32u; i++) {
            if ((i % block) < ssm_n) mask |= (1u << i);
        }
        return mask;
    }
    if (strchr(spec, ',') != NULL) {
        const char *p = spec;
        while (*p) {
            while (*p == ',' || *p == ' ' || *p == '\t') p++;
            if (!*p) break;
            char *end = NULL;
            unsigned long idx = strtoul(p, &end, 10);
            if (end == p) { p++; continue; }
            if (idx < n_layers && idx < 32u) mask |= (1u << idx);
            p = end;
        }
        return mask;
    }
    if (spec[0] == '0' && (spec[1] == 'b' || spec[1] == 'B'))
        return (uint32_t)strtoul(spec + 2, NULL, 2);
    if (spec[0] == '0' && (spec[1] == 'x' || spec[1] == 'X'))
        return (uint32_t)strtoul(spec + 2, NULL, 16);
    return (uint32_t)strtoul(spec, NULL, 10);
}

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
    if (o->has_ssm_mask)         cfg->ssm_mask       = o->ssm_mask;
    if (o->has_ssm_curvature)    cfg->ssm_curvature  = (float)o->ssm_curvature;
    if (o->has_nested_balls)     cfg->nested_balls   = o->nested_balls;
    if (o->has_muon_curv)        cfg->muon_curv      = (float)o->muon_curv;
    if (o->has_mp2s)             cfg->mp2s           = o->mp2s ? 1u : 0u;
    if (o->has_mp2s_crms)        cfg->mp2s_crms      = (float)o->mp2s_crms;
    if (o->has_loxorel)          cfg->loxorel        = o->loxorel ? 1u : 0u;
    if (o->has_loxorel_eps)      cfg->loxorel_eps    = (float)o->loxorel_eps;
    if (o->has_loxorel_gamma)    cfg->loxorel_gamma  = (float)o->loxorel_gamma;
    if (o->has_loxorel_eta)      cfg->loxorel_eta    = (float)o->loxorel_eta;
    if (o->has_loxorel_omega)    cfg->loxorel_omega  = (float)o->loxorel_omega;
    if (o->has_loxorel_beta)     cfg->loxorel_beta   = (float)o->loxorel_beta;
    if (o->has_llb)              cfg->llb            = o->llb ? 1u : 0u;
    if (o->has_llb_dt)           cfg->llb_dt         = (float)o->llb_dt;
    if (o->has_llb_omega)        cfg->llb_omega      = (float)o->llb_omega;
    if (o->has_llb_vtilde_max)   cfg->llb_vtilde_max = (float)o->llb_vtilde_max;
    if (o->has_llb_gamma_h)      cfg->llb_gamma_h    = (float)o->llb_gamma_h;
    if (o->has_llb_lambda_anc)   cfg->llb_lambda_anc = (float)o->llb_lambda_anc;
    if (o->has_llb_lambda_par)   cfg->llb_lambda_par = (float)o->llb_lambda_par;
    if (o->has_llb_m_e2_raw)     cfg->llb_m_e2_raw   = (float)o->llb_m_e2_raw;
    if (o->has_llb_e_cap)        cfg->llb_e_cap      = (float)o->llb_e_cap;
    if (o->has_llb_q_max)        cfg->llb_q_max      = (float)o->llb_q_max;
    if (o->has_llb_stem_r0)      cfg->llb_stem_r0    = (float)o->llb_stem_r0;
    if (o->has_layer_transport)  cfg->layer_transport = o->layer_transport ? 1u : 0u;
    if (o->has_f16_register)     cfg->f16_register   = o->f16_register ? 1u : 0u;
    if (o->has_tangent_flow)     cfg->tangent_flow = (uint32_t)o->tangent_flow;
    if (o->has_tangent_flow_rank) cfg->tangent_flow_rank = (uint32_t)o->tangent_flow_rank;
    if (o->has_tangent_flow_gain) cfg->tangent_flow_gain = (float)o->tangent_flow_gain;
    if (o->has_shell_scale)      cfg->shell_scale = (float)o->shell_scale;
    if (o->has_shell_spread_lambda) cfg->shell_spread_lambda = (float)o->shell_spread_lambda;
    if (o->has_entail_cone_weight) cfg->entail_cone_weight = (float)o->entail_cone_weight;
    if (o->has_entail_cone_aperture) cfg->entail_cone_aperture = (float)o->entail_cone_aperture;
    if (o->has_entail_cone_grad_cap) cfg->entail_cone_grad_cap = (float)o->entail_cone_grad_cap;
    if (o->has_shell_schedule_warmup) cfg->shell_schedule_warmup = (uint32_t)o->shell_schedule_warmup;
    if (o->has_shell_schedule_decay) cfg->shell_schedule_decay = (float)o->shell_schedule_decay;
    if (o->has_ball_infonce_weight) cfg->ball_infonce_weight = (float)o->ball_infonce_weight;
    if (o->has_ball_infonce_temp)   cfg->ball_infonce_temp   = (float)o->ball_infonce_temp;
    if (o->has_ball_infonce_stride) cfg->ball_infonce_stride = (uint32_t)o->ball_infonce_stride;
    if (o->has_nest_transition)  cfg->nest_transition = (uint32_t)o->nest_transition;
    if (o->has_nest_descriptor)  cfg->nest_descriptor = (uint32_t)o->nest_descriptor;
    if (o->has_nest_boundary)    cfg->nest_boundary = o->nest_boundary ? 1u : 0u;
    if (o->has_nest_boundary_k)  cfg->nest_boundary_k = (uint32_t)(o->nest_boundary_k < 0 ? 0 : o->nest_boundary_k);

    if (o->has_huginn)           cfg->huginn         = o->huginn ? 1u : 0u;
    if (o->has_huginn_gamma_m)   cfg->huginn_gamma_m = (float)o->huginn_gamma_m;
    if (o->has_huginn_gamma_a)   cfg->huginn_gamma_a = (float)o->huginn_gamma_a;
    if (o->has_huginn_lambda_anc) cfg->huginn_lambda_anc = (float)o->huginn_lambda_anc;
    if (o->has_huginn_pre_max)   cfg->huginn_pre_max = (uint32_t)o->huginn_pre_max;
    if (o->has_huginn_bptt)      cfg->huginn_bptt    = (uint32_t)o->huginn_bptt;
    if (o->has_huginn_bridge)    cfg->huginn_bridge  = o->huginn_bridge ? 1u : 0u;
    if (o->has_huginn_bridge_angle) cfg->huginn_bridge_angle = (float)o->huginn_bridge_angle;
    if (o->has_attn_entropy_floor)  cfg->attn_entropy_floor  = (float)o->attn_entropy_floor;
    if (o->has_attn_entropy_weight) cfg->attn_entropy_weight = (float)o->attn_entropy_weight;
    if (o->has_attn_specnorm)       cfg->attn_specnorm       = (float)o->attn_specnorm;
    if (o->has_attn_specnorm_iters && o->attn_specnorm_iters > 0)
        cfg->attn_specnorm_iters = (uint32_t)o->attn_specnorm_iters;
    if (o->ssm_layers_spec)      cfg->ssm_mask       = wubu_parse_ssm_layers(o->ssm_layers_spec, cfg->n_layers);
    if (o->linear_attn_spec)     cfg->linear_attn_mask = wubu_parse_ssm_layers(o->linear_attn_spec, cfg->n_layers);
    if (o->has_ball_flow_weight) cfg->ball_flow_weight = (float)o->ball_flow_weight;
    if (o->has_ball_flow_steps)  cfg->ball_flow_steps  = (uint32_t)o->ball_flow_steps;
    if (o->has_ball_flow_noise)  cfg->ball_flow_noise  = (float)o->ball_flow_noise;
    if (o->has_ball_vae_weight)  cfg->ball_vae_weight  = (float)o->ball_vae_weight;
    if (o->has_ball_vae_sigma)   cfg->ball_vae_sigma   = (float)o->ball_vae_sigma;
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
    int      has_mla_rank, has_mla_rope_dim;
    int      has_ball_hops, has_ball_hop_window, has_ball_hop_tau, has_ball_hop_geo;
    int      has_attn_agg;
    int      has_hyp_kv_cache, has_hyp_kv_tau, has_hyp_kv_cap;
    uint32_t window;
    float    c_init, c_min, c_max, temp, tbeta, nest_decay;
    uint32_t mla_rank, mla_rope_dim;
    uint32_t ball_hops, ball_hop_window;
    float    ball_hop_tau, ball_hop_geo;
    uint32_t attn_agg;
    uint32_t hyp_kv_cache;
    float    hyp_kv_tau;
    uint32_t hyp_kv_cap;
} WuBuAttnOverrides;

static int any_attn_override(const WuBuAttnOverrides *o)
{
    return o->has_window || o->has_c_init || o->has_c_min || o->has_c_max ||
           o->has_temp || o->has_tbeta || o->has_nest_decay ||
           o->has_mla_rank || o->has_mla_rope_dim ||
           o->has_ball_hops || o->has_ball_hop_window ||
           o->has_ball_hop_tau || o->has_ball_hop_geo || o->has_attn_agg ||
           o->has_hyp_kv_cache || o->has_hyp_kv_tau || o->has_hyp_kv_cap;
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
    if (o->has_mla_rank)   cfg->mla_rank          = o->mla_rank;
    if (o->has_mla_rope_dim) cfg->mla_rope_dim    = o->mla_rope_dim;
    if (o->has_ball_hops)  cfg->ball_hops         = o->ball_hops;
    if (o->has_ball_hop_window) cfg->ball_hop_window = o->ball_hop_window;
    if (o->has_ball_hop_tau) cfg->ball_hop_tau    = o->ball_hop_tau;
    if (o->has_ball_hop_geo) cfg->ball_hop_geo    = o->ball_hop_geo;
    if (o->has_attn_agg)   cfg->attn_agg          = o->attn_agg;
    if (o->has_hyp_kv_cache) cfg->hyperbolic_kv_cache = o->hyp_kv_cache;
    if (o->has_hyp_kv_tau)   cfg->hyperbolic_kv_tau   = o->hyp_kv_tau;
    if (o->has_hyp_kv_cap)   cfg->hyperbolic_kv_cap   = o->hyp_kv_cap;
    if (cfg->mla_rank > 0u && cfg->attn_window == 0u) {
        cfg->attn_window = (cfg->ctx_len > 0u) ? cfg->ctx_len : 1u;
    }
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

typedef struct {
    const char *load_path;
    const char *save_path;
    const char *val_path;
    const char *report_path;
    uint32_t target_layers;
    uint32_t target_ff;
    uint32_t target_loops;
    size_t   target_params;
    bool     save_opt;
} WuBuFamilyScaleCli;

static int family_write_scale_report(const char *path,
                                     const WuBuFamilyScaleCli *a,
                                     const WuBuFamilyPlan *plan,
                                     const WuBuFamilyApplyReport *rep,
                                     int rc,
                                     double reload_logits,
                                     double reload_bpc,
                                     double reload_bn2,
                                     double reload_bpc_delta,
                                     bool reload_ok)
{
    if (!path || path[0] == '\0') return 0;
    FILE *fp = fopen(path, "w");
    if (!fp) return -1;
    const bool ok = (rc == 0) && reload_ok && rep->finite &&
                    rep->growth_parity_ok && rep->bpc_guard_ok && rep->interior_ok;
    fprintf(fp, "{\n");
    fprintf(fp, "  \"schema\": \"wubu.family.scale.report\",\n");
    fprintf(fp, "  \"input\": "); wubu_json_write_quoted(fp, a->load_path); fprintf(fp, ",\n");
    fprintf(fp, "  \"output\": "); wubu_json_write_quoted(fp, a->save_path); fprintf(fp, ",\n");
    fprintf(fp, "  \"validation\": "); wubu_json_write_quoted(fp, a->val_path); fprintf(fp, ",\n");
    fprintf(fp, "  \"ok\": %s,\n", ok ? "true" : "false");
    fprintf(fp, "  \"returncode\": %d,\n", rc);
    fprintf(fp, "  \"target\": {\"params\": %zu, \"layers\": %u, \"ff\": %u, \"loops\": %u},\n",
            a->target_params, a->target_layers, a->target_ff, a->target_loops);
    fprintf(fp, "  \"plan\": {\"layers\": %u, \"ff\": %u, \"loops\": %u, "
                "\"predicted_params\": %zu, \"relative_error\": %.8f, "
                "\"within_tolerance\": %s, \"tolerance\": %.8f},\n",
            plan->planned_layers, plan->planned_ff, plan->planned_loops,
            plan->predicted_params, plan->relative_error,
            plan->within_tolerance ? "true" : "false", plan->tolerance);
    fprintf(fp, "  \"config_before\": {\"n_layers\": %u, \"d_model\": %u, "
                "\"n_heads\": %u, \"d_ff\": %u, \"ctx_len\": %u, \"n_loops\": %u},\n",
            rep->layers_before, rep->d_model, rep->n_heads, rep->ff_before,
            rep->ctx_len, rep->loops_before);
    fprintf(fp, "  \"config_after\": {\"n_layers\": %u, \"d_model\": %u, "
                "\"n_heads\": %u, \"d_ff\": %u, \"ctx_len\": %u, \"n_loops\": %u},\n",
            rep->layers_after, rep->d_model, rep->n_heads, rep->ff_after,
            rep->ctx_len, rep->loops_after);
    fprintf(fp, "  \"params_before\": %zu,\n", rep->params_before);
    fprintf(fp, "  \"params_after\": %zu,\n", rep->params_after);
    fprintf(fp, "  \"ops_applied\": %u,\n", rep->ops_applied);
    fprintf(fp, "  \"ops_rolled_back\": %u,\n", rep->ops_rolled_back);
    fprintf(fp, "  \"grow_ops\": %u,\n", rep->grow_ops);
    fprintf(fp, "  \"shrink_ops\": %u,\n", rep->shrink_ops);
    fprintf(fp, "  \"growth_logits_max_abs\": %.12g,\n", rep->growth_logits_max_abs);
    fprintf(fp, "  \"bpc_before\": %.8f,\n", rep->bpc_before);
    fprintf(fp, "  \"bpc_after\": %.8f,\n", rep->bpc_after);
    fprintf(fp, "  \"bpc_delta\": %.8f,\n", rep->bpc_delta);
    fprintf(fp, "  \"max_bn2_before\": %.8f,\n", rep->max_bn2_before);
    fprintf(fp, "  \"max_bn2_after\": %.8f,\n", rep->max_bn2_after);
    fprintf(fp, "  \"effective_rank_before\": %.8f,\n", rep->effective_rank_before);
    fprintf(fp, "  \"effective_rank_after\": %.8f,\n", rep->effective_rank_after);
    fprintf(fp, "  \"null_space_before\": %.8f,\n", rep->null_space_before);
    fprintf(fp, "  \"null_space_after\": %.8f,\n", rep->null_space_after);
    fprintf(fp, "  \"fisher_before\": %.8e,\n", rep->fisher_before);
    fprintf(fp, "  \"fisher_after\": %.8e,\n", rep->fisher_after);
    fprintf(fp, "  \"curvature_velocity_after\": %.8e,\n", rep->curvature_velocity_after);
    fprintf(fp, "  \"shell_redundancy_after\": %.8f,\n", rep->shell_redundancy_after);
    fprintf(fp, "  \"finite\": %s,\n", rep->finite ? "true" : "false");
    fprintf(fp, "  \"growth_parity_ok\": %s,\n", rep->growth_parity_ok ? "true" : "false");
    fprintf(fp, "  \"bpc_guard_ok\": %s,\n", rep->bpc_guard_ok ? "true" : "false");
    fprintf(fp, "  \"interior_ok\": %s,\n", rep->interior_ok ? "true" : "false");
    fprintf(fp, "  \"reload_ok\": %s,\n", reload_ok ? "true" : "false");
    fprintf(fp, "  \"reload_logits_max_abs\": %.12g,\n", reload_logits);
    fprintf(fp, "  \"reload_bpc\": %.8f,\n", reload_bpc);
    fprintf(fp, "  \"reload_max_bn2\": %.8f,\n", reload_bn2);
    fprintf(fp, "  \"reload_bpc_delta\": %.8f,\n", reload_bpc_delta);
    fprintf(fp, "  \"error\": "); wubu_json_write_quoted(fp, rep->error); fprintf(fp, "\n");
    fprintf(fp, "}\n");
    int close_rc = fclose(fp);
    return close_rc == 0 ? 0 : -1;
}

static int run_family_scale_command(const WuBuFamilyScaleCli *a,
                                    const WuBuAttnOverrides *ao,
                                    const WuBuScaleConfig *cfg_in)
{
    if (!a || !a->load_path || !a->save_path || !a->val_path) {
        fprintf(stderr, "ERROR: --family-scale requires --load, --save, and --val\n");
        return 2;
    }
    size_t vlen = 0u;
    uint8_t *vbuf = read_entire_file(a->val_path, &vlen);
    if (!vbuf) {
        fprintf(stderr, "ERROR: cannot read family validation data %s\n", a->val_path);
        return 1;
    }

    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (load_model_with_attn(&m, a->load_path, ao) != 0) {
        fprintf(stderr, "ERROR: cannot load family base checkpoint %s\n", a->load_path);
        free(vbuf);
        return 1;
    }

    WuBuScaleConfig cfg = *cfg_in;
    cfg.mode = WUBU_SCALE_MODE_AUTO;
    WuBuFamilyPlan plan;
    memset(&plan, 0, sizeof(plan));
    int rc = wubu_scale_plan_family(&m, &cfg, a->target_layers, a->target_ff,
                                   a->target_loops, a->target_params, &plan);
    if (rc != 0) {
        fprintf(stderr, "ERROR: family scale planner failed (rc=%d)\n", rc);
        wubu_free(&m);
        free(vbuf);
        return 1;
    }

    printf("[WuBu family-scale] plan: %uL d_model=%u H=%u ff=%u K=%u params=%zu "
           "-> %uL ff=%u K=%u params=%zu target=%zu rel_err=%.4f within_tol=%s\n",
           m.cfg.n_layers, m.cfg.d_model, m.cfg.n_heads, m.cfg.d_ff,
           m.cfg.n_loops ? m.cfg.n_loops : 1u, m.n_params,
           plan.planned_layers, plan.planned_ff, plan.planned_loops,
           plan.predicted_params, plan.target_params, plan.relative_error,
           plan.within_tolerance ? "yes" : "no");
    fflush(stdout);

    WuBuFamilyApplyReport rep;
    memset(&rep, 0, sizeof(rep));
    rc = wubu_scale_apply_family(&m, &plan, &cfg, vbuf, vlen, &rep);

    double reload_logits = 0.0, reload_bpc = 0.0, reload_bn2 = 0.0;
    double reload_bpc_delta = 0.0;
    bool reload_ok = false;
    if (rc == 0) {
        if (wubu_save(&m, a->save_path, a->save_opt) != 0) {
            fprintf(stderr, "ERROR: failed to save family checkpoint %s\n", a->save_path);
            rc = -20;
        } else {
            WuBuModel m2;
            memset(&m2, 0, sizeof(m2));
            if (wubu_load(&m2, a->save_path) != 0) {
                fprintf(stderr, "ERROR: failed to reload family checkpoint %s\n", a->save_path);
                rc = -21;
            } else {
                uint8_t probe[32];
                size_t probe_len = vlen < sizeof(probe) ? vlen : sizeof(probe);
                if (probe_len > (size_t)m.cfg.ctx_len) probe_len = (size_t)m.cfg.ctx_len;
                if (probe_len < 2u) probe_len = 2u;
                memcpy(probe, vbuf, probe_len);
                double logits_delta = 0.0;
                int lrc = wubu_scale_logits_delta(&m, &m2, probe, probe_len, &logits_delta);
                double bpc_after = 0.0, bn2_after = 0.0;
                int erc = wubu_scale_eval_bpc(&m, vbuf, vlen, &bpc_after, &bn2_after);
                double bpc_reload = 0.0, bn2_reload = 0.0;
                int rrc = wubu_scale_eval_bpc(&m2, vbuf, vlen, &bpc_reload, &bn2_reload);
                if (lrc == 0 && erc == 0 && rrc == 0) {
                    reload_logits = logits_delta;
                    reload_bpc = bpc_reload;
                    reload_bn2 = bn2_reload;
                    reload_bpc_delta = fabs(bpc_reload - bpc_after);
                    reload_ok = isfinite(reload_logits) &&
                                reload_logits <= cfg.parity_tolerance &&
                                isfinite(reload_bpc_delta) &&
                                reload_bpc_delta <= cfg.parity_tolerance &&
                                isfinite(reload_bn2) &&
                                reload_bn2 < cfg.interior_bound;
                }
                wubu_free(&m2);
            }
        }
    }

    if (a->report_path) {
        (void)family_write_scale_report(a->report_path, a, &plan, &rep, rc,
                                        reload_logits, reload_bpc, reload_bn2,
                                        reload_bpc_delta, reload_ok);
    }

    printf("[WuBu family-scale] %s %uL/%uF/%uK params=%zu->%zu bpc=%.4f->%.4f "
           "max_bn2=%.4f eff_rank=%.4f->%.4f growth_parity=%.2e reload_parity=%.2e "
           "reload_bpc_delta=%.2e ops=%u/%u finite=%d interior=%d bpc_guard=%d%s%s\n",
           rc == 0 ? "OK" : "FAIL",
           rep.layers_after, rep.ff_after, rep.loops_after,
           rep.params_before, rep.params_after,
           rep.bpc_before, rep.bpc_after, rep.max_bn2_after,
           rep.effective_rank_before, rep.effective_rank_after,
           rep.growth_logits_max_abs, reload_logits, reload_bpc_delta,
           rep.ops_applied, rep.ops_rolled_back,
           rep.finite ? 1 : 0, rep.interior_ok ? 1 : 0, rep.bpc_guard_ok ? 1 : 0,
           rep.error[0] ? " | " : "", rep.error[0] ? rep.error : "");

    wubu_free(&m);
    free(vbuf);
    return (rc == 0 && reload_ok) ? 0 : 1;
}


/* ── Flex-Infer live-model adapter (--infer-mode) ── */

typedef struct {
    const WuBuModel *model;
    WuBuState        state;
    uint32_t         vocab;
    uint32_t        *seen;
    uint32_t         seen_len;
    uint32_t         seen_cap;
    float           *last_logits;
} WuBuFlexCtx;

static double cli_now_sec(void)
{
    struct timespec ts;
    if (timespec_get(&ts, TIME_UTC) != TIME_UTC) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int flex_ctx_init(WuBuFlexCtx *ctx, const WuBuModel *m)
{
    if (!ctx || !m || m->cfg.vocab_size == 0u ||
        m->cfg.vocab_size > WUBU_MODEL_MAX_VOCAB) return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->model = m;
    ctx->vocab = m->cfg.vocab_size;
    if (wubu_state_init(&ctx->state, &m->cfg) != 0) return -1;
    ctx->last_logits = (float *)calloc(ctx->vocab, sizeof(float));
    if (!ctx->last_logits) {
        wubu_state_free(&ctx->state);
        return -1;
    }
    return 0;
}

static void flex_ctx_free(WuBuFlexCtx *ctx)
{
    if (!ctx) return;
    wubu_state_free(&ctx->state);
    free(ctx->last_logits);
    free(ctx->seen);
    memset(ctx, 0, sizeof(*ctx));
}

static int flex_ctx_reset(WuBuFlexCtx *ctx)
{
    if (!ctx || !ctx->model) return -1;
    wubu_state_reset(&ctx->state);
    ctx->seen_len = 0u;
    return 0;
}

static int flex_ensure_logits(WuBuFlexCtx *ctx, const uint32_t *tokens,
                              uint32_t n_tokens, float *logits_out)
{
    if (!ctx || !tokens || n_tokens == 0u || !logits_out) return -1;
    uint32_t common = 0u;
    while (common < ctx->seen_len && common < n_tokens &&
           ctx->seen[common] == tokens[common]) {
        common++;
    }
    if (common < ctx->seen_len) {
        if (flex_ctx_reset(ctx) != 0) return -1;
    }
    while (ctx->seen_len < n_tokens) {
        uint32_t tok = tokens[ctx->seen_len];
        if (tok >= ctx->vocab) tok = tok % ctx->vocab;
        if (ctx->seen_len == ctx->seen_cap) {
            uint32_t ncap = ctx->seen_cap ? ctx->seen_cap * 2u : 64u;
            uint32_t *ns = (uint32_t *)realloc(ctx->seen, (size_t)ncap * sizeof(uint32_t));
            if (!ns) return -1;
            ctx->seen = ns;
            ctx->seen_cap = ncap;
        }
        wubu_step_token(ctx->model, &ctx->state, (uint8_t)tok, ctx->last_logits);
        ctx->seen[ctx->seen_len++] = tok;
    }
    if (ctx->seen_len == 0u) return -1;
    memcpy(logits_out, ctx->last_logits, (size_t)ctx->vocab * sizeof(float));
    return 0;
}

static int flex_next_logits_cb(void *vctx, const uint32_t *tokens, uint32_t n_tokens,
                               float *logits_out)
{
    return flex_ensure_logits((WuBuFlexCtx *)vctx, tokens, n_tokens, logits_out);
}

static int flex_masked_logits_cb(void *vctx, const uint32_t *tokens, uint32_t n_tokens,
                                 const uint8_t *masked, float *logits_out)
{
    WuBuFlexCtx *ctx = (WuBuFlexCtx *)vctx;
    if (!ctx || !tokens || n_tokens == 0u || !logits_out) return -1;
    uint32_t *prefix = (uint32_t *)malloc((size_t)n_tokens * sizeof(uint32_t));
    if (!prefix) return -1;
    int rc = 0;
    for (uint32_t pos = 0; pos < n_tokens && rc == 0; pos++) {
        for (uint32_t i = 0; i < pos; i++) {
            prefix[i] = (masked && masked[i]) ? (uint32_t)'?' : tokens[i];
        }
        float *row = logits_out + (size_t)pos * (size_t)ctx->vocab;
        if (pos == 0u) {
            uint32_t bos = (uint32_t)'\n';
            rc = flex_ensure_logits(ctx, &bos, 1u, row);
        } else {
            rc = flex_ensure_logits(ctx, prefix, pos, row);
        }
    }
    free(prefix);
    if (rc != 0) {
        memset(logits_out, 0, (size_t)n_tokens * (size_t)ctx->vocab * sizeof(float));
        return -1;
    }
    return 0;
}

static void flex_seq_logits_cb(void *vctx, const uint32_t *seq, uint32_t len,
                               float *logits_out)
{
    WuBuFlexCtx *ctx = (WuBuFlexCtx *)vctx;
    if (!ctx || !logits_out) return;
    if (len == 0u || flex_ensure_logits(ctx, seq, len, logits_out) != 0) {
        memset(logits_out, 0, (size_t)ctx->vocab * sizeof(float));
    }
}

static void flex_diffusion_logits_cb(const uint32_t *grid, uint32_t n_pos,
                                     uint32_t step, uint32_t steps, void *vctx,
                                     float *logits_out)
{
    (void)step;
    (void)steps;
    WuBuFlexCtx *ctx = (WuBuFlexCtx *)vctx;
    if (!ctx || !grid || !logits_out) return;
    uint32_t *prefix = (uint32_t *)malloc((size_t)n_pos * sizeof(uint32_t));
    if (!prefix) return;
    uint32_t mask_tok = ctx->vocab - 1u;
    for (uint32_t pos = 0; pos < n_pos; pos++) {
        for (uint32_t i = 0; i < pos; i++) {
            prefix[i] = (grid[i] == mask_tok) ? (uint32_t)'?' : grid[i];
        }
        float *row = logits_out + (size_t)pos * (size_t)ctx->vocab;
        if (pos == 0u) {
            uint32_t bos = (uint32_t)'\n';
            if (flex_ensure_logits(ctx, &bos, 1u, row) != 0) {
                memset(row, 0, (size_t)ctx->vocab * sizeof(float));
            }
        } else if (flex_ensure_logits(ctx, prefix, pos, row) != 0) {
            memset(row, 0, (size_t)ctx->vocab * sizeof(float));
        }
    }
    free(prefix);
}

typedef struct {
    WuBuFlexCtx *fctx;
    uint32_t     rows;
    uint32_t     cols;
} WuBuCanvasLogitsCtx;

/* 2D CanvasGPT page context: previous rows + current row prefix (row-major page),
 * with '\n' row separators, fed through the live WuBuModel. */
static void flex_canvas_logits_cb(const uint32_t *grid, uint32_t n_pos,
                                  uint32_t step, uint32_t steps, void *vctx,
                                  float *logits_out)
{
    (void)step; (void)steps;
    WuBuCanvasLogitsCtx *cc = (WuBuCanvasLogitsCtx *)vctx;
    if (!cc || !cc->fctx || !grid || !logits_out) return;
    WuBuFlexCtx *ctx = cc->fctx;
    uint32_t rows = cc->rows, cols = cc->cols;
    uint32_t mask_tok = ctx->vocab - 1u;
    size_t cap = (size_t)rows * ((size_t)cols + 1u) + 1u;
    uint32_t *seq = (uint32_t *)malloc(cap * sizeof(uint32_t));
    if (!seq) return;
    for (uint32_t pos = 0; pos < n_pos; pos++) {
        uint32_t r = pos / cols, c = pos % cols;
        size_t n = 0u;
        for (uint32_t rr = 0; rr < r; rr++) {
            for (uint32_t cx = 0; cx < cols; cx++) {
                uint32_t tok = grid[rr * cols + cx];
                seq[n++] = (tok == mask_tok) ? (uint32_t)'?' : tok;
            }
            seq[n++] = (uint32_t)'\n';
        }
        for (uint32_t cx = 0; cx < c; cx++) {
            uint32_t tok = grid[r * cols + cx];
            seq[n++] = (tok == mask_tok) ? (uint32_t)'?' : tok;
        }
        if (n == 0u) seq[n++] = (uint32_t)'\n';
        float *row = logits_out + (size_t)pos * (size_t)ctx->vocab;
        if (flex_ensure_logits(ctx, seq, (uint32_t)n, row) != 0) {
            memset(row, 0, (size_t)ctx->vocab * sizeof(float));
        }
    }
    free(seq);
}

static void flex_ponder_cb(const WuBuPonderInput *in, void *vctx,
                           float *hidden_out, float *logits_out)
{
    WuBuFlexCtx *ctx = (WuBuFlexCtx *)vctx;
    if (!ctx || !in || !logits_out) return;
    if (in->n_ctx > 0u) {
        if (flex_ensure_logits(ctx, in->context, in->n_ctx, logits_out) != 0) {
            memset(logits_out, 0, (size_t)ctx->vocab * sizeof(float));
        }
    } else {
        uint32_t tok = in->token;
        if (flex_ensure_logits(ctx, &tok, 1u, logits_out) != 0) {
            memset(logits_out, 0, (size_t)ctx->vocab * sizeof(float));
        }
    }
    if (hidden_out && ctx->state.last_hidden) {
        memcpy(hidden_out, ctx->state.last_hidden,
               (size_t)ctx->model->cfg.d_model * sizeof(float));
    }
}

static uint32_t *bytes_to_tokens(const char *s, size_t len)
{
    uint32_t *toks = (uint32_t *)malloc((len + 1u) * sizeof(uint32_t));
    if (!toks) return NULL;
    for (size_t i = 0; i < len; i++) toks[i] = (uint32_t)(uint8_t)s[i];
    return toks;
}

static void write_generated_bytes(const uint32_t *tokens, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++) {
        uint8_t b = (tokens[i] <= 255u) ? (uint8_t)tokens[i] : (uint8_t)'?';
        fputc((int)b, stdout);
    }
}

/* Map the mean token embedding of a sequence into the Poincare ball via exp_0.
 * This is the live bridge between WuBu's embedding tensors and the hyperbolic
 * test-time-compute primitives (candidate scoring, consensus, refinement). */
static int wubu_ttc_embed_ball(const WuBuModel *m, const uint32_t *tokens,
                               uint32_t count, const WuBuBallTtcCfg *cfg,
                               double *ball_out)
{
    if (!m || !m->params || !tokens || count == 0u || !cfg || !ball_out) return -1;
    uint32_t dim = m->cfg.d_model;
    uint32_t vocab = m->cfg.vocab_size;
    if (dim == 0u || vocab == 0u || dim != cfg->dim) return -1;
    double *tangent = (double *)calloc(dim, sizeof(double));
    if (!tangent) return -1;
    const float *emb = m->params + m->off_emb;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t tok = tokens[i] % vocab;
        const float *row = emb + (size_t)tok * dim;
        for (uint32_t j = 0; j < dim; j++) tangent[j] += (double)row[j];
    }
    double inv = 1.0 / (double)count;
    for (uint32_t j = 0; j < dim; j++) tangent[j] *= inv;
    int rc = wubu_ball_ttc_exp0(cfg, tangent, ball_out);
    free(tangent);
    return rc;
}

static int run_ball_ttc_budget(const WuBuModel *m, WuBuFlexModel *fm,
                               WuBuFlexCtx *ctx, const uint32_t *prompt,
                               uint32_t prompt_len, uint32_t max_tokens,
                               uint32_t budget, const WuBuSamplerConfig *sampler,
                               uint64_t seed, uint32_t *out_tokens,
                               uint32_t *out_len, double *out_entropy)
{
    if (!m || !fm || !ctx || !prompt || prompt_len == 0u || max_tokens == 0u ||
        budget == 0u || !sampler || !out_tokens || !out_len) return -1;
    uint32_t dim = m->cfg.d_model;
    if (dim == 0u || m->cfg.vocab_size == 0u) return -1;

    WuBuBallTtcCfg cfg;
    wubu_ball_ttc_default_cfg(&cfg, dim);
    double curvature = wubu_layer_curvature(m, 0u);
    if (!(curvature > 0.0) || !isfinite(curvature)) curvature = cfg.curvature;
    if (curvature < cfg.curvature_min) cfg.curvature_min = curvature;
    if (curvature > cfg.curvature_max) cfg.curvature_max = curvature;
    cfg.curvature = curvature;
    if (cfg.budget_max > (double)budget) cfg.budget_max = (double)budget;
    if (cfg.budget_max < cfg.budget_min) cfg.budget_max = cfg.budget_min;
    cfg.seed = seed ? seed : cfg.seed;

    uint32_t n_cand = budget;
    if (n_cand > cfg.max_children) n_cand = cfg.max_children;
    if (n_cand == 0u) n_cand = 1u;

    size_t cand_stride = (size_t)max_tokens;
    uint32_t *cand_tokens = (uint32_t *)calloc((size_t)n_cand * cand_stride, sizeof(uint32_t));
    uint32_t *cand_len = (uint32_t *)calloc(n_cand, sizeof(uint32_t));
    double *cand_pts = (double *)calloc((size_t)n_cand * dim, sizeof(double));
    double *target_ball = (double *)calloc(dim, sizeof(double));
    double *consensus = (double *)calloc(dim, sizeof(double));
    double *refined = (double *)calloc(dim, sizeof(double));
    double *weights = (double *)calloc(n_cand, sizeof(double));
    if (!cand_tokens || !cand_len || !cand_pts || !target_ball ||
        !consensus || !refined || !weights) {
        free(cand_tokens); free(cand_len); free(cand_pts); free(target_ball);
        free(consensus); free(refined); free(weights);
        return -1;
    }

    int rc = 0;
    if (wubu_ttc_embed_ball(m, prompt, prompt_len, &cfg, target_ball) != 0) rc = -1;

    double entropy_bits = 0.0;
    for (uint32_t ci = 0u; rc == 0 && ci < n_cand; ci++) {
        WuBuFlexRng rng_c;
        wubu_flex_rng_seed(&rng_c, seed + (uint64_t)ci * UINT64_C(0x9E3779B97F4A7C15) + 1u);
        WuBuGenConfig gc;
        memset(&gc, 0, sizeof(gc));
        gc.max_new_tokens = max_tokens;
        gc.sampler = *sampler;
        WuBuGenStats gs;
        memset(&gs, 0, sizeof(gs));
        uint32_t clen = 0u;
        if (wubu_flex_generate(fm, prompt, prompt_len, &gc, &rng_c,
                               cand_tokens + (size_t)ci * cand_stride, max_tokens,
                               &clen, &gs) != 0 || clen == 0u) {
            rc = -1;
            break;
        }
        cand_len[ci] = clen;
        if (ci == 0u) entropy_bits = gs.mean_entropy_bits;
        if (wubu_ttc_embed_ball(m, cand_tokens + (size_t)ci * cand_stride, clen,
                                &cfg, cand_pts + (size_t)ci * dim) != 0) {
            rc = -1;
            break;
        }
    }

    float *logits = NULL;
    double *logits_d = NULL;
    double adaptive_budget = (double)cfg.budget_min;
    uint32_t simulations = 1u;
    uint32_t best_index = 0u;
    double best_reward = -1.0;
    double refined_score = -1.0;
    double agreement = 0.0;
    int search_rc = -1;
    uint32_t search_sims = 0u;
    if (rc == 0) {
        logits = (float *)calloc(ctx->vocab, sizeof(float));
        logits_d = (double *)calloc(ctx->vocab, sizeof(double));
        if (logits && logits_d &&
            flex_ensure_logits(ctx, cand_tokens, cand_len[0], logits) == 0) {
            for (uint32_t v = 0; v < ctx->vocab; v++) logits_d[v] = (double)logits[v];
            double ent = wubu_ball_ttc_entropy(&cfg, logits_d, ctx->vocab);
            if (isfinite(ent) && ent >= 0.0) entropy_bits = ent;
        }
        double slack = wubu_ball_ttc_curvature_slack(&cfg, target_ball);
        double computed = wubu_ball_ttc_compute_budget(&cfg, entropy_bits,
                                                       (slack >= 0.0 && isfinite(slack)) ? slack : 0.0);
        if (computed >= cfg.budget_min && isfinite(computed)) adaptive_budget = computed;
        if (adaptive_budget > (double)budget) adaptive_budget = (double)budget;
        simulations = (uint32_t)adaptive_budget;
        if (simulations == 0u) simulations = 1u;

        if (wubu_ball_ttc_best_of_n(&cfg, cand_pts, n_cand, target_ball,
                                    &best_index, &best_reward) != 0) {
            best_index = 0u;
            best_reward = -1.0;
        }
        for (uint32_t ci = 0u; ci < n_cand; ci++) {
            double score = wubu_ball_ttc_verifier_score(
                &cfg, cand_pts + (size_t)ci * dim, target_ball);
            weights[ci] = (score > 0.0 && isfinite(score)) ? score : 0.0;
        }
        if (wubu_ball_ttc_geodesic_consensus(&cfg, cand_pts, weights, n_cand, consensus) == 0) {
            double cons_best = -1.0;
            uint32_t cons_idx = best_index;
            for (uint32_t ci = 0u; ci < n_cand; ci++) {
                double score = wubu_ball_ttc_verifier_score(
                    &cfg, cand_pts + (size_t)ci * dim, consensus);
                if (isfinite(score) && score > cons_best) {
                    cons_best = score;
                    cons_idx = ci;
                }
            }
            if (cons_best >= 0.0) {
                best_index = cons_idx;
                agreement = cons_best;
            }
        }
        const double *best_pt = cand_pts + (size_t)best_index * dim;
        memcpy(refined, best_pt, (size_t)dim * sizeof(double));
        WuBuBallTtcRefineReport rrep;
        memset(&rrep, 0, sizeof(rrep));
        if (wubu_ball_ttc_refine(&cfg, best_pt, target_ball, refined, &rrep) == 0) {
            double rs = wubu_ball_ttc_verifier_score(&cfg, refined, target_ball);
            if (isfinite(rs)) refined_score = rs;
        }
        WuBuBallTtcTree tree;
        memset(&tree, 0, sizeof(tree));
        if (wubu_ball_ttc_tree_init(&cfg, &tree, target_ball) == 0) {
            WuBuBallTtcSearchReport srep;
            memset(&srep, 0, sizeof(srep));
            search_rc = wubu_ball_ttc_search(&cfg, &tree, simulations, consensus, &srep);
            search_sims = srep.simulations;
            wubu_ball_ttc_tree_free(&tree);
        }
        if (cand_len[best_index] == 0u) rc = -1;
    }

    if (rc == 0) {
        memcpy(out_tokens, cand_tokens + (size_t)best_index * cand_stride,
               (size_t)cand_len[best_index] * sizeof(uint32_t));
        *out_len = cand_len[best_index];
        if (out_entropy) *out_entropy = entropy_bits;
        printf("[WuBu ttc-ball] budget=%u candidates=%u adaptive=%.2f sims=%u "
               "best=%u reward=%.4f consensus=%.4f refined=%.4f search_rc=%d slack=%.5f\n",
               budget, n_cand, adaptive_budget, search_sims, best_index,
               best_reward, agreement, refined_score, search_rc,
               wubu_ball_ttc_curvature_slack(&cfg, refined));
    }

    free(logits);
    free(logits_d);
    free(cand_tokens); free(cand_len); free(cand_pts); free(target_ball);
    free(consensus); free(refined); free(weights);
    return rc;
}

static int run_tool_exec_mode(const WuBuModel *m, const char *prompt,
                              uint32_t max_tokens, double temp, double top_p,
                              uint32_t top_k, uint64_t seed)
{
    if (!m || !prompt || max_tokens == 0u) return -1;
    WuBuFlexCtx ctx;
    if (flex_ctx_init(&ctx, m) != 0) return -1;

    WuBuFlexModel fm;
    memset(&fm, 0, sizeof(fm));
    fm.vocab = ctx.vocab;
    fm.max_ctx = m->cfg.max_ctx ? m->cfg.max_ctx : m->cfg.ctx_len;
    fm.ctx = &ctx;
    fm.next_logits = flex_next_logits_cb;
    fm.masked_logits = flex_masked_logits_cb;

    WuBuFlexRng rng;
    wubu_flex_rng_seed(&rng, seed);
    WuBuSamplerConfig sampler;
    wubu_sampler_config_default(&sampler);
    sampler.temperature = (float)temp;
    sampler.top_p = (float)top_p;
    sampler.top_k = top_k;
    sampler.kind = (temp <= 0.0) ? WUBU_SAMPLE_GREEDY : WUBU_SAMPLE_STOCHASTIC;

    size_t plen = strlen(prompt);
    size_t cap = plen + (size_t)max_tokens * 2u + 8192u;
    char *work = (char *)calloc(cap, 1u);
    if (!work) {
        flex_ctx_free(&ctx);
        return -1;
    }
    if (plen >= cap) plen = cap - 1u;
    memcpy(work, prompt, plen);
    size_t len = plen;
    work[len] = '\0';

    WuBuToolExecStats total;
    memset(&total, 0, sizeof(total));
    uint32_t remain = max_tokens;
    int rc = 0;

    for (uint32_t round = 0; round < 8u && rc == 0; round++) {
        WuBuToolExecStats st;
        if (wubu_tool_exec_process(work, cap, &len, &st) != 0) {
            rc = -1;
            break;
        }
        total.blocks += st.blocks;
        total.results += st.results;
        total.errors += st.errors;
        if (st.results > 0u) total.last_value = st.last_value;
        if (remain == 0u) break;

        uint32_t chunk = remain;
        uint32_t *ptoks = bytes_to_tokens(work, len);
        uint32_t *out = (uint32_t *)calloc((size_t)chunk + 1u, sizeof(uint32_t));
        if (!ptoks || !out) {
            free(ptoks);
            free(out);
            rc = -1;
            break;
        }
        WuBuGenConfig gc;
        memset(&gc, 0, sizeof(gc));
        gc.max_new_tokens = chunk;
        gc.sampler = sampler;
        WuBuGenStats gs;
        memset(&gs, 0, sizeof(gs));
        uint32_t out_len = 0u;
        size_t before_gen = len;
        rc = wubu_flex_generate(&fm, ptoks, (uint32_t)len, &gc, &rng,
                                out, chunk, &out_len, &gs);
        free(ptoks);
        if (rc == 0) {
            if (len + out_len + 1u >= cap) out_len = (uint32_t)(cap - len - 1u);
            for (uint32_t i = 0; i < out_len; i++) {
                uint8_t b = (out[i] <= 255u) ? (uint8_t)out[i] : (uint8_t)'?';
                work[len++] = (char)b;
            }
            work[len] = '\0';
            remain = (out_len < remain) ? (remain - out_len) : 0u;
        }
        free(out);
        if (rc != 0) break;

        /* Another round is only needed when the model emitted a complete tool block. */
        bool has_tool = false;
        for (size_t i = before_gen; i + 6u <= len; i++) {
            if (memcmp(work + i, "<calc>", 6u) == 0 ||
                memcmp(work + i, "<tool>", 6u) == 0) {
                has_tool = true;
                break;
            }
        }
        if (!has_tool) break;
        if (remain == 0u) {
            WuBuToolExecStats st2;
            if (wubu_tool_exec_process(work, cap, &len, &st2) == 0) {
                total.blocks += st2.blocks;
                total.results += st2.results;
                total.errors += st2.errors;
                if (st2.results > 0u) total.last_value = st2.last_value;
            }
            break;
        }
    }

    if (rc == 0) {
        fwrite(work, 1, len, stdout);
        fputc('\n', stdout);
        fflush(stdout);
        fprintf(stderr, "[WuBu tool-exec] blocks=%u results=%u errors=%u last_value=%lld tokens=%zu\n",
                total.blocks, total.results, total.errors,
                (long long)total.last_value, len);
    }
    free(work);
    flex_ctx_free(&ctx);
    return rc;
}

static int run_flex_infer_mode(const WuBuModel *m, const char *mode, const char *prompt,
                               uint32_t max_tokens, double temp, double top_p,
                               uint32_t top_k, uint32_t loops, uint64_t seed,
                               const char *tool_name, bool tool_exec,
                               uint32_t canvas_rows, uint32_t canvas_cols,
                               uint32_t diffusion_steps, const char *canvas_mask,
                               uint32_t ttc_budget,
                               char *capture, size_t capture_cap)
{
    if (!m || !mode || !prompt || max_tokens == 0u) return -1;
    if (strcmp(mode, "tool") == 0 && tool_exec) {
        return run_tool_exec_mode(m, prompt, max_tokens, temp, top_p, top_k, seed);
    }
    WuBuFlexCtx ctx;
    if (flex_ctx_init(&ctx, m) != 0) return -1;

    WuBuFlexModel fm;
    memset(&fm, 0, sizeof(fm));
    fm.vocab = ctx.vocab;
    fm.max_ctx = m->cfg.max_ctx ? m->cfg.max_ctx : m->cfg.ctx_len;
    fm.ctx = &ctx;
    fm.next_logits = flex_next_logits_cb;
    fm.masked_logits = flex_masked_logits_cb;

    WuBuFlexRng rng;
    wubu_flex_rng_seed(&rng, seed);
    WuBuSamplerConfig sampler;
    wubu_sampler_config_default(&sampler);
    sampler.temperature = (float)temp;
    sampler.top_p = (float)top_p;
    sampler.top_k = top_k;
    sampler.kind = (temp <= 0.0) ? WUBU_SAMPLE_GREEDY : WUBU_SAMPLE_STOCHASTIC;

    size_t plen = strlen(prompt);
    uint32_t *ptoks = bytes_to_tokens(prompt, plen);
    uint32_t *out = (uint32_t *)calloc((size_t)max_tokens + 1u, sizeof(uint32_t));
    if (!ptoks || !out) {
        free(ptoks);
        free(out);
        flex_ctx_free(&ctx);
        return -1;
    }

    int rc = 0;
    uint32_t out_len = 0u;
    double elapsed = 0.0;
    double entropy_bits = 0.0;
    double accept_rate = 0.0;

    if (strcmp(mode, "ar") == 0 || strcmp(mode, "chat") == 0) {
        WuBuGenConfig gc;
        memset(&gc, 0, sizeof(gc));
        gc.max_new_tokens = max_tokens;
        gc.sampler = sampler;
        WuBuGenStats gs;
        memset(&gs, 0, sizeof(gs));
        double t0 = cli_now_sec();
        rc = wubu_flex_generate(&fm, ptoks, (uint32_t)plen, &gc, &rng,
                                out, max_tokens, &out_len, &gs);
        elapsed = cli_now_sec() - t0;
        entropy_bits = gs.mean_entropy_bits;
        if (rc == 0) {
            write_generated_bytes(out, out_len);
            if (capture && capture_cap > 0u) {
                size_t k = 0u;
                for (uint32_t i = 0u; i < out_len && k + 1u < capture_cap; i++) {
                    uint8_t b = (out[i] <= 255u) ? (uint8_t)out[i] : (uint8_t)'?';
                    capture[k++] = (char)b;
                }
                capture[k] = '\0';
            }
        }
    } else if (strcmp(mode, "mtp") == 0) {
        size_t cap = plen + (size_t)max_tokens + 64u;
        char *spec = (char *)calloc(cap, 1u);
        double tps = 0.0;
        if (!spec) {
            rc = -1;
        } else {
            double t0 = cli_now_sec();
            rc = wubu_generate_speculative(m, prompt, (int)max_tokens, spec, cap,
                                           &tps, &accept_rate);
            elapsed = cli_now_sec() - t0;
            if (rc == 0) {
                size_t slen = strlen(spec);
                const char *gen = (slen > plen) ? (spec + plen) : "";
                fputs(gen, stdout);
                out_len = (uint32_t)strlen(gen);
            }
            free(spec);
        }
    } else if (strcmp(mode, "diffusion") == 0) {
        uint32_t mask_tok = ctx.vocab - 1u;
        uint32_t steps = (diffusion_steps > 0u) ? diffusion_steps : max_tokens;
        if (steps == 0u) steps = 1u;
        if (canvas_rows > 0u && canvas_cols > 0u) {
            uint64_t cells64 = (uint64_t)canvas_rows * (uint64_t)canvas_cols;
            if (cells64 == 0u || cells64 > 65536u) {
                rc = -1;
            } else {
                uint32_t n_cells = (uint32_t)cells64;
                uint32_t *initial = (uint32_t *)malloc((size_t)n_cells * sizeof(uint32_t));
                uint32_t *page = (uint32_t *)malloc((size_t)n_cells * sizeof(uint32_t));
                if (!initial || !page) {
                    free(initial);
                    free(page);
                    rc = -1;
                } else {
                    for (uint32_t i = 0; i < n_cells; i++) initial[i] = mask_tok;
                    for (size_t i = 0; i < plen && i < (size_t)n_cells; i++) initial[i] = ptoks[i];
                    size_t mlen = canvas_mask ? strlen(canvas_mask) : 0u;
                    for (uint32_t i = 0; i < n_cells; i++) {
                        char ch = (i < mlen) ? canvas_mask[i] : '#';
                        if (ch == '#' || ch == '?' || ch == '_') {
                            initial[i] = mask_tok;
                        } else if (ch == '.') {
                            if (initial[i] == mask_tok) initial[i] = (uint32_t)' ';
                        } else {
                            initial[i] = (uint32_t)(unsigned char)ch;
                        }
                    }
                    WuBuDiffusionConfig dc;
                    memset(&dc, 0, sizeof(dc));
                    dc.vocab = ctx.vocab;
                    dc.steps = steps;
                    dc.mask_token = mask_tok;
                    dc.unmask_fraction = 1.0f / (float)steps;
                    dc.min_unmask = 1u;
                    dc.temperature = (temp > 0.0) ? (float)temp : 1.0f;
                    dc.confidence_mode = 0u;
                    dc.rows = canvas_rows;
                    dc.cols = canvas_cols;
                    WuBuCanvasLogitsCtx cc;
                    cc.fctx = &ctx;
                    cc.rows = canvas_rows;
                    cc.cols = canvas_cols;
                    WuBuDiffusionStats ds;
                    memset(&ds, 0, sizeof(ds));
                    double t0 = cli_now_sec();
                    rc = wubu_canvas_diffusion_unmask(&dc, initial, flex_canvas_logits_cb,
                                                      &cc, &rng, page, &ds);
                    elapsed = cli_now_sec() - t0;
                    if (rc == 0) {
                        for (uint32_t h = 0; h < ds.history_len; h++) {
                            fprintf(stderr, "[WuBu canvas diffusion] step=%u/%u masked=%u unmasked=%u remaining=%u conf=%.6f entropy_bits=%.6f\n",
                                    h + 1u, ds.steps_used, ds.step_masked[h], ds.step_unmasked[h],
                                    ds.step_remaining[h], ds.step_confidence[h], ds.step_entropy[h]);
                        }
                        double curv = wubu_layer_curvature(m, 0);
                        double mean_bn2 = wubu_canvas_page_mean_ball_norm2(canvas_rows, canvas_cols, curv);
                        fprintf(stderr, "[WuBu canvas diffusion] converged rows=%u cols=%u steps=%u initial_masked=%u unmasked=%u remaining=%u mean_conf=%.6f final_entropy_bits=%.6f ball_norm2_mean=%.6f\n",
                                canvas_rows, canvas_cols, ds.steps_used, ds.initial_masked,
                                ds.unmasked_total, ds.remaining_masked, ds.mean_confidence,
                                ds.final_entropy_bits, mean_bn2);
                        for (uint32_t r = 0; r < canvas_rows; r++) {
                            for (uint32_t c = 0; c < canvas_cols; c++) {
                                uint32_t tok = page[r * canvas_cols + c];
                                putchar((tok >= 32u && tok < 127u) ? (int)tok : '.');
                            }
                            putchar('\n');
                        }
                        out_len = n_cells;
                        entropy_bits = ds.final_entropy_bits;
                    }
                    free(initial);
                    free(page);
                }
            }
        } else {
            uint32_t n_pos = (uint32_t)plen + max_tokens;
            uint32_t *grid = (uint32_t *)malloc((size_t)n_pos * sizeof(uint32_t));
            uint32_t *filled = (uint32_t *)malloc((size_t)n_pos * sizeof(uint32_t));
            if (!grid || !filled) {
                free(grid);
                free(filled);
                rc = -1;
            } else {
                for (size_t i = 0; i < plen; i++) grid[i] = ptoks[i];
                for (uint32_t i = 0; i < max_tokens; i++) grid[plen + i] = mask_tok;
                WuBuDiffusionConfig dc;
                memset(&dc, 0, sizeof(dc));
                dc.vocab = ctx.vocab;
                dc.steps = steps;
                dc.mask_token = mask_tok;
                dc.unmask_fraction = 1.0f / (float)steps;
                dc.min_unmask = 1u;
                dc.temperature = (temp > 0.0) ? (float)temp : 1.0f;
                dc.confidence_mode = 0u;
                dc.rows = 0u;
                dc.cols = 0u;
                WuBuDiffusionStats ds;
                memset(&ds, 0, sizeof(ds));
                double t0 = cli_now_sec();
                rc = wubu_diffusion_unmask(&dc, grid, n_pos, flex_diffusion_logits_cb,
                                           &ctx, &rng, filled, &ds);
                elapsed = cli_now_sec() - t0;
                if (rc == 0) {
                    write_generated_bytes(filled + plen, max_tokens);
                    out_len = max_tokens;
                    entropy_bits = ds.mean_confidence;
                }
                free(grid);
                free(filled);
            }
        }
    } else if (strcmp(mode, "ttc") == 0) {
        double t0 = cli_now_sec();
        if (ttc_budget > 0u) {
            rc = run_ball_ttc_budget(m, &fm, &ctx, ptoks, (uint32_t)plen, max_tokens,
                                     ttc_budget, &sampler, seed, out, &out_len,
                                     &entropy_bits);
            elapsed = cli_now_sec() - t0;
            if (rc == 0) write_generated_bytes(out, out_len);
        } else {
            WuBuBeamConfig bc;
            memset(&bc, 0, sizeof(bc));
            bc.vocab = ctx.vocab;
            bc.max_len = max_tokens;
            bc.beam_width = 2u;
            bc.length_penalty = 1.0f;
            bc.temperature = (temp > 0.0) ? (float)temp : 1.0f;
            double score = 0.0;
            rc = wubu_beam_search(&bc, ptoks, (uint32_t)plen, flex_seq_logits_cb,
                                  &ctx, out, max_tokens, &out_len, &score);
            elapsed = cli_now_sec() - t0;
            if (rc == 0) write_generated_bytes(out, out_len);
        }
    } else if (strcmp(mode, "loop") == 0) {
        WuBuFlexEngine eng;
        wubu_flex_engine_init(&eng, &fm);
        eng.gen.max_new_tokens = max_tokens;
        eng.gen.sampler = sampler;
        eng.ponder.max_loops = loops > 0u ? loops : 1u;
        eng.ponder.min_loops = 1u;
        eng.ponder.entropy_tol_bits = 0.0f;
        eng.ponder.delta_tol = 0.0f;
        eng.ponder.hidden_dim = m->cfg.d_model;
        eng.ponder_fn = flex_ponder_cb;
        eng.ponder_ctx = &ctx;
        WuBuGenStats gs;
        memset(&gs, 0, sizeof(gs));
        double t0 = cli_now_sec();
        rc = wubu_flex_engine_generate(&eng, WUBU_FLEX_MODE_PONDER, ptoks, (uint32_t)plen,
                                       &rng, out, max_tokens, &out_len, &gs);
        elapsed = cli_now_sec() - t0;
        entropy_bits = gs.mean_entropy_bits;
        if (rc == 0) write_generated_bytes(out, out_len);
    } else if (strcmp(mode, "fim") == 0) {
        const char *sep = strstr(prompt, "|||");
        size_t pre_len = sep ? (size_t)(sep - prompt) : plen;
        size_t suf_len = sep ? strlen(sep + 3) : 0u;
        uint32_t *pre = bytes_to_tokens(prompt, pre_len);
        uint32_t *suf = bytes_to_tokens(sep ? sep + 3 : "", suf_len);
        if (!pre || !suf) {
            free(pre);
            free(suf);
            rc = -1;
        } else {
            WuBuFimConfig fc;
            memset(&fc, 0, sizeof(fc));
            fc.steps = max_tokens;
            fc.mask_token = 0u;
            fc.confidence_threshold = 0.0f;
            WuBuFimStats fs;
            double t0 = cli_now_sec();
            rc = wubu_flex_fim(&fm, pre, (uint32_t)pre_len, suf, (uint32_t)suf_len,
                               max_tokens, &fc, out, &fs);
            elapsed = cli_now_sec() - t0;
            if (rc == 0) {
                fwrite(prompt, 1, pre_len, stdout);
                write_generated_bytes(out, max_tokens);
                if (suf_len > 0u) fwrite(sep + 3, 1, suf_len, stdout);
                out_len = max_tokens;
            }
            free(pre);
            free(suf);
        }
    } else if (strcmp(mode, "tool") == 0) {
        WuBuToolCallConfig tc;
        memset(&tc, 0, sizeof(tc));
        tc.max_new_tokens = max_tokens;
        tc.max_depth = 8u;
        tc.sampler = sampler;
        uint32_t cap = max_tokens + 256u;
        char *json = (char *)calloc(cap, 1u);
        if (!json) {
            rc = -1;
        } else {
            uint32_t jlen = 0u;
            WuBuGenStats gs;
            double t0 = cli_now_sec();
            rc = wubu_flex_tool_call(&fm, tool_name ? tool_name : "wubu",
                                     ptoks, (uint32_t)plen, &tc, &rng,
                                     json, cap, &jlen, &gs);
            elapsed = cli_now_sec() - t0;
            if (rc == 0) {
                fwrite(json, 1, jlen, stdout);
                out_len = jlen;
            }
            free(json);
        }
    } else if (strcmp(mode, "embed") == 0) {
        uint32_t dim = m->cfg.d_model;
        float *points = (float *)malloc((size_t)plen * (size_t)dim * sizeof(float));
        float *mean = (float *)calloc(dim, sizeof(float));
        if (!points || !mean || plen == 0u) {
            free(points);
            free(mean);
            rc = -1;
        } else {
            const float *emb = m->params + m->off_emb;
            for (size_t i = 0; i < plen; i++) {
                memcpy(points + i * dim, emb + (size_t)(ptoks[i] % ctx.vocab) * dim,
                       (size_t)dim * sizeof(float));
            }
            double curv = wubu_layer_curvature(m, 0u);
            if (!(curv > 0.0) || !isfinite(curv)) curv = 1.0;
            if (wubu_poincare_frechet_mean(points, (uint32_t)plen, dim,
                                           (float)curv, 16u, 0.1f, mean) != 0) {
                memcpy(mean, points, (size_t)dim * sizeof(float));
            }
            uint32_t best = 0u;
            double best_d = 1e300;
            for (uint32_t v = 0; v < ctx.vocab; v++) {
                double d = 0.0;
                if (wubu_poincare_distance(mean, emb + (size_t)v * dim, dim,
                                           (float)curv, &d) == 0 && d < best_d) {
                    best_d = d;
                    best = v;
                }
            }
            double nrm = wubu_poincare_norm(mean, dim);
            fprintf(stderr, "[WuBu embed] dim=%u curvature=%.4f mean_norm=%.4f nearest=%u distance=%.6f\n",
                    dim, curv, nrm, best, best_d);
            out_len = dim;
        }
        free(points);
        free(mean);
    } else if (strcmp(mode, "omni") == 0) {
        uint32_t *otoks = (uint32_t *)malloc(((size_t)plen + 1u) * sizeof(uint32_t));
        uint8_t *obytes = (uint8_t *)calloc((size_t)max_tokens + 1u, 1u);
        if (!otoks || !obytes) {
            free(otoks);
            free(obytes);
            rc = -1;
        } else {
            uint32_t on = wubu_omni_encode_text((const uint8_t *)prompt, (uint32_t)plen, otoks);
            WuBuGenConfig gc;
            memset(&gc, 0, sizeof(gc));
            gc.max_new_tokens = max_tokens;
            gc.sampler = sampler;
            WuBuGenStats gs;
            double t0 = cli_now_sec();
            rc = wubu_flex_generate(&fm, otoks, on, &gc, &rng,
                                    out, max_tokens, &out_len, &gs);
            elapsed = cli_now_sec() - t0;
            entropy_bits = gs.mean_entropy_bits;
            if (rc == 0) {
                uint32_t bn = wubu_omni_decode_text(out, out_len, obytes);
                fwrite(obytes, 1, bn, stdout);
            }
            free(otoks);
            free(obytes);
        }
    } else {
        fprintf(stderr, "ERROR: unknown --infer-mode '%s'\n", mode);
        rc = -1;
    }

    if (rc == 0) {
        fputc('\n', stdout);
        fflush(stdout);
        double tps = (elapsed > 1e-9) ? ((double)out_len / elapsed) : 0.0;
        fprintf(stderr, "[WuBu infer] mode=%s tokens=%u loops=%u tok_per_sec=%.2f entropy=%.4f accept=%.4f\n",
                mode, out_len, loops, tps, entropy_bits, accept_rate);
    }

    free(ptoks);
    free(out);
    flex_ctx_free(&ctx);
    return rc;
}

/* ── Aux-Loss-Free Hyperbolic MoE balancing (--moe-experts/--moe-topk) ── */

static int run_moe_balance(const WuBuModel *m, uint32_t n_experts, uint32_t top_k,
                           uint32_t hidden, uint32_t steps, uint32_t reps,
                           double bias_rate, uint64_t seed)
{
    if (!m || n_experts == 0u) return -1;
    uint32_t dim = m->cfg.d_model;
    if (hidden == 0u) hidden = m->cfg.d_ff ? m->cfg.d_ff : dim;
    if (reps == 0u) reps = 8u;

    WuBuBallMoECfg cfg;
    wubu_ball_moe_cfg_default(&cfg);
    cfg.n_experts = n_experts;
    cfg.n_shared = 0u;
    cfg.dim = dim;
    cfg.hidden = hidden;
    cfg.top_k = (top_k > 0u) ? top_k : cfg.top_k;
    cfg.routing_mode = (uint32_t)WUBU_BALL_MOE_DROPLESS;
    double curv = wubu_layer_curvature(m, 0u);
    if (!(curv > 0.0) || !isfinite(curv)) curv = 1.0;
    cfg.curvature = curv;
    if (bias_rate > 0.0) cfg.bias_rate = bias_rate;
    if (sqrt(cfg.curvature) * cfg.prototype_init_radius >= 0.99) {
        cfg.prototype_init_radius = 0.5 / sqrt(cfg.curvature);
    }
    cfg.seed = seed;

    size_t T = (size_t)m->cfg.vocab_size * (size_t)reps;
    double *x = (double *)malloc(T * (size_t)dim * sizeof(double));
    double *y = (double *)malloc(T * (size_t)dim * sizeof(double));
    if (!x || !y) {
        free(x);
        free(y);
        return -1;
    }
    const float *emb = m->params + m->off_emb;
    for (size_t t = 0; t < T; t++) {
        uint32_t tok = (uint32_t)(t % m->cfg.vocab_size);
        for (uint32_t j = 0; j < dim; j++) {
            x[t * dim + j] = (double)emb[(size_t)tok * dim + j];
        }
    }

    WuBuBallMoE moe;
    if (wubu_ball_moe_init(&moe, &cfg) != 0) {
        free(x);
        free(y);
        return -1;
    }
    if (wubu_ball_moe_forward(&moe, x, T, y, NULL) != 0) {
        wubu_ball_moe_free(&moe);
        free(x);
        free(y);
        return -1;
    }
    double cv_before = moe.stats.load_cv;
    double maxvio_before = moe.stats.maxvio;

    uint32_t iters = (steps > 0u) ? steps : 300u;
    for (uint32_t it = 0; it < iters; it++) {
        if (wubu_ball_moe_forward(&moe, x, T, y, NULL) != 0 ||
            wubu_ball_moe_update_router_bias(&moe) != 0) {
            wubu_ball_moe_free(&moe);
            free(x);
            free(y);
            return -1;
        }
    }
    if (wubu_ball_moe_forward(&moe, x, T, y, NULL) != 0) {
        wubu_ball_moe_free(&moe);
        free(x);
        free(y);
        return -1;
    }
    double cv_after = moe.stats.load_cv;
    double maxvio_after = moe.stats.maxvio;
    double excess = maxvio_after - 1.0;
    WuBuBallMoEBenchResult bench;
    memset(&bench, 0, sizeof(bench));
    if (wubu_ball_moe_benchmark(&moe, x, T, 2u, &bench) != 0) {
        wubu_ball_moe_free(&moe);
        free(x);
        free(y);
        return -1;
    }
    bool balanced = (cv_after < 0.05) && (excess < 0.15);
    printf("[WuBu MoE] experts=%u topk=%u hidden=%u tokens=%zu steps=%u "
           "cv %.4f -> %.4f | maxvio %.4f -> %.4f (excess %.4f) | %.1f tok/s | balanced=%s\n",
           n_experts, moe.top_k, hidden, T, iters, cv_before, cv_after,
           maxvio_before, maxvio_after, excess, bench.tokens_per_sec,
           balanced ? "yes" : "no");
    fflush(stdout);
    wubu_ball_moe_free(&moe);
    free(x);
    free(y);
    return balanced ? 0 : 2;
}

/* ── BitBall 1.58-bit checkpoint format & CLI benchmark ── */

#define WUBU_WBB_MAGIC "WUBUBB"
#define WUBU_WBB_FORMAT_REV 1u

typedef struct {
    char     name[64];
    size_t   offset;
    uint32_t rows;
    uint32_t cols;
} WuBuLinearRange;

typedef struct {
    char     magic[8];
    uint32_t format_rev;
    uint32_t n_matrices;
    uint32_t n_dense;
    uint32_t encoding;
    uint32_t group_size;
    uint32_t act_bits;
    uint32_t seed;
    uint32_t has_fp32_eval;
    uint32_t reserved;
    uint64_t n_params;
    uint64_t n_quant_weights;
    uint64_t n_packed_bytes;
    uint64_t n_scale_bytes;
    uint64_t n_dense_elems;
    uint64_t step;
    uint64_t tokens_seen;
    double   best_val_bpc;
    double   fp32_bpc;
    double   fp32_ppl;
    char     source_path[1024];
    WuBuConfig cfg;
} WuBuWbbHeader;

typedef struct {
    char     name[64];
    uint64_t param_offset;
    uint32_t rows;
    uint32_t cols;
    uint32_t group_size;
    uint32_t encoding;
    uint32_t groups;
    uint32_t packed_row_bytes;
    uint64_t packed_bytes;
    uint64_t scale_bytes;
} WuBuWbbMatrixEntry;

typedef struct {
    uint64_t param_offset;
    uint64_t n_elems;
} WuBuWbbDenseEntry;

static int wbb_write_exact(FILE *fp, const void *p, size_t n)
{
    return (n == 0u || fwrite(p, 1, n, fp) == n) ? 0 : -1;
}

static int wbb_read_exact(FILE *fp, void *p, size_t n)
{
    return (n == 0u || fread(p, 1, n, fp) == n) ? 0 : -1;
}

static size_t wubu_phys_layer_count(const WuBuConfig *cfg)
{
    return (cfg->share_every2 != 0u) ? (((size_t)cfg->n_layers + 1u) / 2u)
                                     : (size_t)cfg->n_layers;
}

static void add_linear_range(WuBuLinearRange *out, size_t *n, size_t cap,
                             const char *name, size_t offset, uint32_t rows, uint32_t cols)
{
    if (*n >= cap || rows == 0u || cols == 0u) return;
    memset(&out[*n], 0, sizeof(out[*n]));
    snprintf(out[*n].name, sizeof(out[*n].name), "%s", name);
    out[*n].offset = offset;
    out[*n].rows = rows;
    out[*n].cols = cols;
    (*n)++;
}

static size_t collect_linear_ranges(const WuBuModel *m, WuBuLinearRange *out, size_t cap)
{
    size_t n = 0u;
    const size_t V = m->cfg.vocab_size;
    const size_t D = m->cfg.d_model;
    const size_t H = m->cfg.n_heads;
    const size_t F = m->cfg.d_ff;
    const size_t L = wubu_phys_layer_count(&m->cfg);
    char nm[64];

    if (m->cfg.tie_embeddings == 0u) {
        if (m->cfg.lm_rank > 0u && m->off_lm_up != SIZE_MAX) {
            add_linear_range(out, &n, cap, "lm_head_up", m->off_lm_up,
                             m->cfg.lm_rank, (uint32_t)D);
            add_linear_range(out, &n, cap, "lm_head_dn", m->off_lm_dn,
                             (uint32_t)V, m->cfg.lm_rank);
        } else if (m->off_lm_w != SIZE_MAX) {
            add_linear_range(out, &n, cap, "lm_head", m->off_lm_w, (uint32_t)V, (uint32_t)D);
        }
    }
    for (size_t l = 0; l < L; l++) {
        size_t base = m->off_layers + l * m->layer_stride;
        snprintf(nm, sizeof(nm), "L%zu.w_in", l);
        add_linear_range(out, &n, cap, nm, base + m->lo_w_in, (uint32_t)D, (uint32_t)D);
        snprintf(nm, sizeof(nm), "L%zu.w_decay", l);
        add_linear_range(out, &n, cap, nm, base + m->lo_w_decay, (uint32_t)D, (uint32_t)D);
        snprintf(nm, sizeof(nm), "L%zu.w_out", l);
        add_linear_range(out, &n, cap, nm, base + m->lo_w_out, (uint32_t)D, (uint32_t)D);
        snprintf(nm, sizeof(nm), "L%zu.w_gate", l);
        add_linear_range(out, &n, cap, nm, base + m->lo_w_gate, (uint32_t)F, (uint32_t)D);
        snprintf(nm, sizeof(nm), "L%zu.w_up", l);
        add_linear_range(out, &n, cap, nm, base + m->lo_w_up, (uint32_t)F, (uint32_t)D);
        snprintf(nm, sizeof(nm), "L%zu.w_down", l);
        add_linear_range(out, &n, cap, nm, base + m->lo_w_down, (uint32_t)D, (uint32_t)F);
        if (m->cfg.delta_mem != 0u) {
            size_t R = m->cfg.delta_rank ? m->cfg.delta_rank : (D / H);
            if (R > 32u) R = 32u;
            size_t DR = H * R;
            snprintf(nm, sizeof(nm), "L%zu.delta.w_k", l);
            add_linear_range(out, &n, cap, nm, base + m->lo_delta_wk, (uint32_t)DR, (uint32_t)D);
            snprintf(nm, sizeof(nm), "L%zu.delta.w_q", l);
            add_linear_range(out, &n, cap, nm, base + m->lo_delta_wq, (uint32_t)DR, (uint32_t)D);
            snprintf(nm, sizeof(nm), "L%zu.delta.w_v", l);
            add_linear_range(out, &n, cap, nm, base + m->lo_delta_wv, (uint32_t)DR, (uint32_t)D);
            snprintf(nm, sizeof(nm), "L%zu.delta.w_a", l);
            add_linear_range(out, &n, cap, nm, base + m->lo_delta_wa, (uint32_t)H, (uint32_t)D);
            snprintf(nm, sizeof(nm), "L%zu.delta.w_b", l);
            add_linear_range(out, &n, cap, nm, base + m->lo_delta_wb, (uint32_t)H, (uint32_t)D);
            snprintf(nm, sizeof(nm), "L%zu.delta.w_o", l);
            add_linear_range(out, &n, cap, nm, base + m->lo_delta_wo, (uint32_t)D, (uint32_t)DR);
        }
        if (m->cfg.attn_window > 0u) {
            snprintf(nm, sizeof(nm), "L%zu.attn_w_q", l);
            add_linear_range(out, &n, cap, nm, base + m->lo_w_q, (uint32_t)D, (uint32_t)D);
            snprintf(nm, sizeof(nm), "L%zu.attn_w_k", l);
            add_linear_range(out, &n, cap, nm, base + m->lo_w_k, (uint32_t)D, (uint32_t)D);
            snprintf(nm, sizeof(nm), "L%zu.attn_w_v", l);
            add_linear_range(out, &n, cap, nm, base + m->lo_w_v, (uint32_t)D, (uint32_t)D);
            snprintf(nm, sizeof(nm), "L%zu.attn_w_o", l);
            add_linear_range(out, &n, cap, nm, base + m->lo_w_o, (uint32_t)D, (uint32_t)D);
        }
        if (m->cfg.head_gate != 0u) {
            snprintf(nm, sizeof(nm), "L%zu.w_hgate", l);
            add_linear_range(out, &n, cap, nm, base + m->lo_w_hgate, (uint32_t)H, (uint32_t)D);
        }
    }
    if (m->cfg.mtp_steps > 1u) {
        for (uint32_t k = 0; k + 1u < m->cfg.mtp_steps; k++) {
            size_t base = m->off_mtp + (size_t)k * m->mtp_stride;
            snprintf(nm, sizeof(nm), "mtp.%u.w_proj", k);
            add_linear_range(out, &n, cap, nm, base + m->mo_w_proj,
                             (uint32_t)D, (uint32_t)(2u * D));
            if (m->cfg.mtp_tie_head == 0u) {
                snprintf(nm, sizeof(nm), "mtp.%u.w_head", k);
                add_linear_range(out, &n, cap, nm, base + m->mo_w_head,
                                 (uint32_t)V, (uint32_t)D);
            }
        }
    }
    if (m->cfg.patch_size > 1u) {
        add_linear_range(out, &n, cap, "patch_enc.w_in", m->off_patch_enc_w_in,
                         (uint32_t)D, (uint32_t)D);
        add_linear_range(out, &n, cap, "patch_dec.w_out", m->off_patch_dec_w_out,
                         (uint32_t)D, (uint32_t)D);
        if (m->cfg.patch_local_rec != 0u) {
            add_linear_range(out, &n, cap, "patch_dec.w_gate", m->off_patch_dec_w_gate,
                             (uint32_t)D, (uint32_t)D);
        }
    }
    return n;
}

static size_t collect_dense_ranges(const WuBuModel *m, const WuBuLinearRange *specs,
                                   size_t n_specs, WuBuWbbDenseEntry *out, size_t cap)
{
    uint8_t *mark = (uint8_t *)calloc(m->n_params, 1u);
    if (!mark) return 0u;
    for (size_t s = 0; s < n_specs; s++) {
        size_t off = specs[s].offset;
        size_t cnt = (size_t)specs[s].rows * (size_t)specs[s].cols;
        if (off + cnt > m->n_params) continue;
        memset(mark + off, 1, cnt);
    }
    size_t n = 0u;
    size_t i = 0u;
    while (i < m->n_params) {
        if (mark[i]) {
            i++;
            continue;
        }
        size_t start = i;
        while (i < m->n_params && !mark[i]) i++;
        if (n < cap) {
            out[n].param_offset = (uint64_t)start;
            out[n].n_elems = (uint64_t)(i - start);
            n++;
        }
    }
    free(mark);
    return n;
}

static void fill_real_activation_batch(const WuBuModel *m, uint32_t cols,
                                       uint32_t batch, double *x_batch)
{
    const uint32_t V = m->cfg.vocab_size;
    const uint32_t D = m->cfg.d_model;
    const float *emb = m->params + m->off_emb;
    for (uint32_t b = 0; b < batch; b++) {
        uint32_t tok = (b * 37u + 1u) % V;
        for (uint32_t j = 0; j < cols; j++) {
            x_batch[(size_t)b * cols + j] = (double)emb[(size_t)tok * D + (j % D)];
        }
    }
}

static int wubu_bitball_quantize_and_save(const char *in_path, const char *out_path,
                                          uint32_t group_size, uint32_t encoding,
                                          double threshold_ratio, uint32_t bench_batch,
                                          uint32_t bench_repeats, const char *val_path,
                                          size_t eval_stride, uint32_t loops)
{
    WuBuModel m;
    if (wubu_load(&m, in_path) != 0) {
        fprintf(stderr, "ERROR: cannot load checkpoint %s\n", in_path);
        return -1;
    }

    double fp32_bpc = 0.0, fp32_ppl = 0.0;
    int has_fp32 = 0;
    if (val_path) {
        size_t vlen = 0u;
        uint8_t *vbuf = read_entire_file(val_path, &vlen);
        if (vbuf) {
            WuBuEvalStats ev;
            if (wubu_eval_bytes_ex(&m, vbuf, vlen, 64, eval_stride, loops, &ev) == 0) {
                fp32_bpc = ev.bpc;
                fp32_ppl = ev.ppl;
                has_fp32 = 1;
            }
            free(vbuf);
        }
    }

    size_t max_specs = 16u + 20u * (size_t)m.cfg.n_layers +
                       8u * (size_t)m.cfg.mtp_steps + 12u;
    WuBuLinearRange *specs = (WuBuLinearRange *)calloc(max_specs, sizeof(WuBuLinearRange));
    if (!specs) {
        wubu_free(&m);
        return -1;
    }
    size_t n_specs = collect_linear_ranges(&m, specs, max_specs);
    if (n_specs == 0u) {
        fprintf(stderr, "ERROR: checkpoint has no linear matrices to quantize\n");
        free(specs);
        wubu_free(&m);
        return -1;
    }

    uint32_t batch = bench_batch ? bench_batch : 8u;
    uint32_t repeats = bench_repeats ? bench_repeats : 16u;
    WuBuBitBallMatrix *mats = (WuBuBitBallMatrix *)calloc(n_specs, sizeof(WuBuBitBallMatrix));
    WuBuWbbMatrixEntry *entries = NULL;
    WuBuWbbDenseEntry *dense = NULL;
    double *weights = NULL;
    size_t weights_cap = 0u;
    double *x_batch = NULL;
    size_t x_cap = 0u;
    double total_rel = 0.0, total_snr = 0.0, total_zero = 0.0;
    double total_fp32_sec = 0.0, total_lut_sec = 0.0, max_parity = 0.0;
    uint64_t total_weights = 0u, total_packed = 0u, total_scales = 0u;
    int rc = 0;

    if (!mats) {
        rc = -1;
        goto cleanup;
    }
    for (size_t s = 0; s < n_specs; s++) {
        size_t cells = (size_t)specs[s].rows * (size_t)specs[s].cols;
        if (cells > weights_cap) {
            double *nw = (double *)realloc(weights, cells * sizeof(double));
            if (!nw) { rc = -1; goto cleanup; }
            weights = nw;
            weights_cap = cells;
        }
        const float *w = m.params + specs[s].offset;
        for (size_t i = 0; i < cells; i++) weights[i] = (double)w[i];

        WuBuBitBallCfg bcfg;
        wubu_bitball_default_cfg(&bcfg, specs[s].rows, specs[s].cols);
        bcfg.encoding = (WuBuBitBallEncoding)encoding;
        if (group_size > 0u) {
            bcfg.group_size = group_size > specs[s].cols ? specs[s].cols : group_size;
        } else {
            bcfg.group_size = specs[s].cols;
        }
        if (threshold_ratio >= 0.0) bcfg.threshold_ratio = threshold_ratio;
        if (bcfg.encoding == WUBU_BITBALL_PACK_TWO_BIT) bcfg.lut_trits = 4u;

        if (wubu_bitball_matrix_init(&mats[s], &bcfg) != 0 ||
            wubu_bitball_matrix_quantize(&mats[s], weights) != 0) {
            fprintf(stderr, "ERROR: BitBall quantization failed for %s\n", specs[s].name);
            rc = -1;
            goto cleanup;
        }
        double rel = wubu_bitball_matrix_relative_error(&mats[s], weights);
        double snr = wubu_bitball_matrix_snr_db(&mats[s], weights);
        double zero = wubu_bitball_matrix_zero_ratio(&mats[s]);
        total_rel += rel;
        total_snr += snr;
        total_zero += zero;
        total_weights += (uint64_t)cells;
        total_packed += (uint64_t)mats[s].packed_row_bytes * (uint64_t)specs[s].rows;
        total_scales += (uint64_t)mats[s].groups * (uint64_t)specs[s].rows;

        size_t x_need = (size_t)batch * (size_t)specs[s].cols;
        if (x_need > x_cap) {
            double *nx = (double *)realloc(x_batch, x_need * sizeof(double));
            if (!nx) { rc = -1; goto cleanup; }
            x_batch = nx;
            x_cap = x_need;
        }
        fill_real_activation_batch(&m, specs[s].cols, batch, x_batch);
        WuBuBitBallBenchReport rep;
        memset(&rep, 0, sizeof(rep));
        if (wubu_bitball_benchmark(&mats[s], x_batch, batch, repeats, &rep) != 0) {
            fprintf(stderr, "ERROR: BitBall benchmark failed for %s\n", specs[s].name);
            rc = -1;
            goto cleanup;
        }
        total_fp32_sec += rep.fp32_seconds;
        total_lut_sec += rep.lut_seconds;
        if (rep.parity_max_abs > max_parity) max_parity = rep.parity_max_abs;
    }

    size_t max_dense = m.cfg.n_layers * 8u + 64u;
    dense = (WuBuWbbDenseEntry *)calloc(max_dense, sizeof(WuBuWbbDenseEntry));
    if (!dense) { rc = -1; goto cleanup; }
    size_t n_dense = collect_dense_ranges(&m, specs, n_specs, dense, max_dense);
    uint64_t dense_elems = 0u;
    for (size_t i = 0; i < n_dense; i++) dense_elems += dense[i].n_elems;

    entries = (WuBuWbbMatrixEntry *)calloc(n_specs, sizeof(WuBuWbbMatrixEntry));
    if (!entries) { rc = -1; goto cleanup; }
    for (size_t s = 0; s < n_specs; s++) {
        memset(&entries[s], 0, sizeof(entries[s]));
        snprintf(entries[s].name, sizeof(entries[s].name), "%s", specs[s].name);
        entries[s].param_offset = (uint64_t)specs[s].offset;
        entries[s].rows = specs[s].rows;
        entries[s].cols = specs[s].cols;
        entries[s].group_size = mats[s].group_size;
        entries[s].encoding = (uint32_t)mats[s].encoding;
        entries[s].groups = mats[s].groups;
        entries[s].packed_row_bytes = mats[s].packed_row_bytes;
        entries[s].packed_bytes = (uint64_t)mats[s].packed_row_bytes * (uint64_t)specs[s].rows;
        entries[s].scale_bytes = (uint64_t)mats[s].groups * (uint64_t)specs[s].rows * sizeof(double);
    }

    WuBuWbbHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, WUBU_WBB_MAGIC, sizeof(WUBU_WBB_MAGIC));
    hdr.format_rev = WUBU_WBB_FORMAT_REV;
    hdr.n_matrices = (uint32_t)n_specs;
    hdr.n_dense = (uint32_t)n_dense;
    hdr.encoding = encoding;
    hdr.group_size = group_size;
    hdr.act_bits = 8u;
    hdr.seed = (uint32_t)(wubu_config_fingerprint(&m.cfg) & 0xFFFFFFFFu);
    hdr.has_fp32_eval = has_fp32 ? 1u : 0u;
    hdr.n_params = (uint64_t)m.n_params;
    hdr.n_quant_weights = total_weights;
    hdr.n_packed_bytes = total_packed;
    hdr.n_scale_bytes = total_scales * sizeof(double);
    hdr.n_dense_elems = dense_elems;
    hdr.step = m.step;
    hdr.tokens_seen = m.tokens_seen;
    hdr.best_val_bpc = m.best_val_bpc;
    hdr.fp32_bpc = fp32_bpc;
    hdr.fp32_ppl = fp32_ppl;
    snprintf(hdr.source_path, sizeof(hdr.source_path), "%s", in_path);
    hdr.cfg = m.cfg;

    FILE *fp = fopen(out_path, "wb");
    if (!fp) {
        fprintf(stderr, "ERROR: cannot open %s for writing\n", out_path);
        rc = -1;
        goto cleanup;
    }
    int wrc = 0;
    wrc |= wbb_write_exact(fp, &hdr, sizeof(hdr));
    wrc |= wbb_write_exact(fp, entries, n_specs * sizeof(entries[0]));
    wrc |= wbb_write_exact(fp, dense, n_dense * sizeof(dense[0]));
    for (size_t s = 0; s < n_specs && wrc == 0; s++) {
        size_t scale_n = (size_t)entries[s].groups * (size_t)entries[s].rows;
        wrc |= wbb_write_exact(fp, mats[s].scales, scale_n * sizeof(double));
        wrc |= wbb_write_exact(fp, mats[s].packed, (size_t)entries[s].packed_bytes);
    }
    for (size_t i = 0; i < n_dense && wrc == 0; i++) {
        wrc |= wbb_write_exact(fp, m.params + dense[i].param_offset,
                               (size_t)dense[i].n_elems * sizeof(float));
    }
    if (fclose(fp) != 0) wrc = -1;
    if (wrc != 0) {
        fprintf(stderr, "ERROR: failed writing %s\n", out_path);
        rc = -1;
        goto cleanup;
    }

    double fp32_tps = (total_fp32_sec > 1e-12) ? ((double)batch / total_fp32_sec) : 0.0;
    double bit_tps = (total_lut_sec > 1e-12) ? ((double)batch / total_lut_sec) : 0.0;
    double speedup = (total_lut_sec > 1e-12) ? (total_fp32_sec / total_lut_sec) : 0.0;
    double bits_per_w = (double)(total_packed * 8u) / (double)(total_weights ? total_weights : 1u);
    double fp32_bytes = (double)total_weights * 4.0;
    double packed_bytes = (double)total_packed + (double)hdr.n_scale_bytes;
    double compression = (packed_bytes > 0.0) ? (fp32_bytes / packed_bytes) : 0.0;
    printf("[WuBu BitBall quantize] in=%s out=%s tensors=%zu weights=%llu bits_per_weight=%.3f "
           "compression=%.3fx rel_err=%.5f snr_db=%.2f zero_ratio=%.3f\n",
           in_path, out_path, n_specs, (unsigned long long)total_weights,
           bits_per_w, compression, total_rel / (double)n_specs,
           total_snr / (double)n_specs, total_zero / (double)n_specs);
    printf("[WuBu BitBall quantize] linear tok/s: fp32=%.1f bitball=%.1f speedup=%.3fx parity_max_abs=%.3e\n",
           fp32_tps, bit_tps, speedup, max_parity);
    printf("[WuBu BitBall quantize] saved %s (%llu quantized weights, %zu dense spans, %llu params)\n",
           out_path, (unsigned long long)total_weights, n_dense,
           (unsigned long long)m.n_params);
    fflush(stdout);

cleanup:
    if (mats) {
        for (size_t s = 0; s < n_specs; s++) wubu_bitball_matrix_free(&mats[s]);
        free(mats);
    }
    free(entries);
    free(dense);
    free(weights);
    free(x_batch);
    free(specs);
    wubu_free(&m);
    return rc;
}

static int wubu_bitball_eval(const char *wbb_path, const char *val_path,
                             size_t eval_stride, uint32_t loops,
                             uint32_t bench_batch, uint32_t bench_repeats)
{
    FILE *fp = fopen(wbb_path, "rb");
    if (!fp) {
        fprintf(stderr, "ERROR: cannot open %s\n", wbb_path);
        return -1;
    }
    WuBuWbbHeader hdr;
    if (wbb_read_exact(fp, &hdr, sizeof(hdr)) != 0 ||
        memcmp(hdr.magic, WUBU_WBB_MAGIC, sizeof(WUBU_WBB_MAGIC)) != 0 ||
        hdr.format_rev != WUBU_WBB_FORMAT_REV ||
        hdr.n_matrices == 0u || hdr.n_matrices > 100000u ||
        hdr.n_dense > 1000000u) {
        fprintf(stderr, "ERROR: invalid .wbb header in %s\n", wbb_path);
        fclose(fp);
        return -1;
    }
    WuBuWbbMatrixEntry *entries = (WuBuWbbMatrixEntry *)calloc(
        hdr.n_matrices, sizeof(WuBuWbbMatrixEntry));
    WuBuWbbDenseEntry *dense = (WuBuWbbDenseEntry *)calloc(
        hdr.n_dense ? hdr.n_dense : 1u, sizeof(WuBuWbbDenseEntry));
    WuBuBitBallMatrix *mats = NULL;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    int m_inited = 0;
    int rc = 0;
    if (!entries || !dense ||
        wbb_read_exact(fp, entries, hdr.n_matrices * sizeof(entries[0])) != 0 ||
        wbb_read_exact(fp, dense, hdr.n_dense * sizeof(dense[0])) != 0) {
        fprintf(stderr, "ERROR: truncated .wbb index in %s\n", wbb_path);
        rc = -1;
        goto cleanup;
    }
    if (wubu_init(&m, &hdr.cfg, hdr.seed) != 0) {
        fprintf(stderr, "ERROR: cannot reconstruct model config from %s\n", wbb_path);
        rc = -1;
        goto cleanup;
    }
    m_inited = 1;
    mats = (WuBuBitBallMatrix *)calloc(hdr.n_matrices, sizeof(WuBuBitBallMatrix));
    if (!mats) { rc = -1; goto cleanup; }

    for (uint32_t s = 0; s < hdr.n_matrices; s++) {
        WuBuWbbMatrixEntry *e = &entries[s];
        size_t cells = (size_t)e->rows * (size_t)e->cols;
        if (cells == 0u || e->group_size == 0u ||
            e->encoding > (uint32_t)WUBU_BITBALL_PACK_BASE3 ||
            e->param_offset + (uint64_t)cells > (uint64_t)m.n_params) {
            fprintf(stderr, "ERROR: invalid matrix %u in %s\n", s, wbb_path);
            rc = -1;
            goto cleanup;
        }
        WuBuBitBallCfg bcfg;
        wubu_bitball_default_cfg(&bcfg, e->rows, e->cols);
        bcfg.encoding = (WuBuBitBallEncoding)e->encoding;
        bcfg.group_size = e->group_size;
        if (wubu_bitball_matrix_init(&mats[s], &bcfg) != 0) {
            fprintf(stderr, "ERROR: matrix init failed for %u\n", s);
            rc = -1;
            goto cleanup;
        }
        size_t scale_n = (size_t)e->groups * (size_t)e->rows;
        if (wbb_read_exact(fp, mats[s].scales, scale_n * sizeof(double)) != 0 ||
            wbb_read_exact(fp, mats[s].packed, (size_t)e->packed_bytes) != 0) {
            fprintf(stderr, "ERROR: truncated matrix data in %s\n", wbb_path);
            rc = -1;
            goto cleanup;
        }
        double *wb = (double *)malloc(cells * sizeof(double));
        if (!wb) { rc = -1; goto cleanup; }
        if (wubu_bitball_matrix_dequantize(&mats[s], wb) != 0) {
            free(wb);
            rc = -1;
            goto cleanup;
        }
        for (size_t i = 0; i < cells; i++) {
            m.params[e->param_offset + i] = (float)wb[i];
        }
        free(wb);
    }
    for (uint32_t i = 0; i < hdr.n_dense; i++) {
        uint64_t off = dense[i].param_offset;
        uint64_t cnt = dense[i].n_elems;
        if (off + cnt > (uint64_t)m.n_params ||
            wbb_read_exact(fp, m.params + off, (size_t)cnt * sizeof(float)) != 0) {
            fprintf(stderr, "ERROR: truncated dense tensor data in %s\n", wbb_path);
            rc = -1;
            goto cleanup;
        }
    }
    fclose(fp);
    fp = NULL;

    uint32_t batch = bench_batch ? bench_batch : 8u;
    uint32_t repeats = bench_repeats ? bench_repeats : 16u;
    double total_fp32_sec = 0.0, total_lut_sec = 0.0, max_parity = 0.0;
    double *x_batch = NULL;
    size_t x_cap = 0u;
    for (uint32_t s = 0; s < hdr.n_matrices; s++) {
        size_t x_need = (size_t)batch * (size_t)entries[s].cols;
        if (x_need > x_cap) {
            double *nx = (double *)realloc(x_batch, x_need * sizeof(double));
            if (!nx) { rc = -1; goto cleanup; }
            x_batch = nx;
            x_cap = x_need;
        }
        fill_real_activation_batch(&m, entries[s].cols, batch, x_batch);
        WuBuBitBallBenchReport rep;
        memset(&rep, 0, sizeof(rep));
        if (wubu_bitball_benchmark(&mats[s], x_batch, batch, repeats, &rep) != 0) {
            rc = -1;
            goto cleanup;
        }
        total_fp32_sec += rep.fp32_seconds;
        total_lut_sec += rep.lut_seconds;
        if (rep.parity_max_abs > max_parity) max_parity = rep.parity_max_abs;
    }
    free(x_batch);
    x_batch = NULL;

    double bit_bpc = 0.0, bit_ppl = 0.0, bit_eval_tps = 0.0;
    double fp32_bpc = hdr.fp32_bpc, fp32_ppl = hdr.fp32_ppl;
    int has_fp32 = (int)hdr.has_fp32_eval;
    int has_eval = 0;
    if (val_path) {
        size_t vlen = 0u;
        uint8_t *vbuf = read_entire_file(val_path, &vlen);
        if (vbuf) {
            WuBuEvalStats ev;
            if (wubu_eval_bytes_ex(&m, vbuf, vlen, 64, eval_stride, loops, &ev) == 0) {
                bit_bpc = ev.bpc;
                bit_ppl = ev.ppl;
                bit_eval_tps = ev.eval_tok_per_sec;
                has_eval = 1;
            }
            if (!has_fp32 && hdr.source_path[0]) {
                WuBuModel ref;
                if (wubu_load(&ref, hdr.source_path) == 0) {
                    WuBuEvalStats rev;
                    if (wubu_eval_bytes_ex(&ref, vbuf, vlen, 64, eval_stride, loops, &rev) == 0) {
                        fp32_bpc = rev.bpc;
                        fp32_ppl = rev.ppl;
                        has_fp32 = 1;
                    }
                    wubu_free(&ref);
                }
            }
            free(vbuf);
        }
    }

    double fp32_tps = (total_fp32_sec > 1e-12) ? ((double)batch / total_fp32_sec) : 0.0;
    double bit_tps = (total_lut_sec > 1e-12) ? ((double)batch / total_lut_sec) : 0.0;
    double speedup = (total_lut_sec > 1e-12) ? (total_fp32_sec / total_lut_sec) : 0.0;
    printf("[WuBu BitBall eval] wbb=%s tensors=%u dense_spans=%u weights=%llu\n",
           wbb_path, hdr.n_matrices, hdr.n_dense,
           (unsigned long long)hdr.n_quant_weights);
    printf("[WuBu BitBall eval] val_bpc=%.4f val_ppl=%.2f fp32_bpc=%.4f fp32_ppl=%.2f "
           "delta_bpc=%.4f delta_ppl=%.2f eval_tok_per_sec=%.1f has_eval=%d\n",
           has_eval ? bit_bpc : 0.0, has_eval ? bit_ppl : 0.0,
           has_fp32 ? fp32_bpc : 0.0, has_fp32 ? fp32_ppl : 0.0,
           (has_eval && has_fp32) ? (bit_bpc - fp32_bpc) : 0.0,
           (has_eval && has_fp32) ? (bit_ppl - fp32_ppl) : 0.0,
           bit_eval_tps, has_eval);
    printf("[WuBu BitBall eval] linear tok/s: fp32=%.1f bitball=%.1f speedup=%.3fx parity_max_abs=%.3e\n",
           fp32_tps, bit_tps, speedup, max_parity);
    fflush(stdout);

cleanup:
    if (fp) fclose(fp);
    if (mats) {
        for (uint32_t s = 0; s < hdr.n_matrices; s++) wubu_bitball_matrix_free(&mats[s]);
        free(mats);
    }
    free(entries);
    free(dense);
    if (m_inited) wubu_free(&m);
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

static double log_softmax_over(const float *logits, uint8_t target, size_t vocab)
{
    double max_l = (double)logits[0];
    for (size_t v = 1u; v < vocab; v++) {
        if ((double)logits[v] > max_l) max_l = (double)logits[v];
    }
    double sum_exp = 0.0;
    for (size_t v = 0u; v < vocab; v++) {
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
    const size_t vocab = (size_t)m->cfg.vocab_size;
    float *logits = (float *)calloc(vocab, sizeof(float));
    if (!logits) { wubu_state_free(&st); return -1; }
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
        int greedy_match = 1;
        for (size_t j = 0u; j < cont_len; j++) {
            sum_logp += log_softmax_over(logits, cont_buf[j], vocab);
            size_t best_v = 0u;
            for (size_t v = 1u; v < vocab; v++) {
                if (logits[v] > logits[best_v]) best_v = v;
            }
            if ((uint8_t)(best_v & 0xFFu) != cont_buf[j]) greedy_match = 0;
            if (j + 1u < cont_len) {
                wubu_step_token(m, &st, cont_buf[j], logits);
            }
        }
        double mean_logp = (cont_len > 0u) ? (sum_logp / (double)cont_len) : 0.0;
        printf("{\"sum_logp\": %.8f, \"mean_logp\": %.8f, \"n_bytes\": %zu, "
               "\"is_greedy\": %s}\n",
               sum_logp, mean_logp, cont_len, greedy_match ? "true" : "false");

        free(prompt_buf);
        free(cont_buf);
    }

    fflush(stdout);
    free(line);
    free(logits);
    wubu_state_free(&st);
    return rc;
}

/* ── Efficiency / Pareto benchmark JSON mode (--bench-json) ──────────────────
 * Fixed-shape latency probe for scripts/wubu_efficiency_pareto.py.
 * For ``warmups + trials`` repetitions it times a stateful prefill (feeding
 * ``prefill_tokens`` prompt bytes through ``wubu_step_token`` one token at a
 * time -- there is no batched prefill path, and the JSON labels it
 * ``prefill_mode = "sequential_single_token"``) followed by a stateful decode
 * pass (``decode_tokens`` single-token wubu_step_token calls).
 * Per-trial per-token milliseconds are emitted raw; the harness applies the
 * >2-sigma outlier filter and medians so the statistics stay auditable. Peak
 * RSS and process CPU seconds come from getrusage. */
typedef struct {
    uint32_t warmups;
    uint32_t trials;
    uint32_t prefill_tokens;
    uint32_t decode_tokens;
} WuBuBenchJsonOpts;

static double bench_monotonic_sec(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double bench_process_cpu_sec(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int run_bench_json(const WuBuModel *m, const char *prompt, const char *val_path,
                          uint64_t seed, const WuBuBenchJsonOpts *o)
{
    if (!m || !o || o->prefill_tokens == 0u || o->decode_tokens == 0u || o->trials == 0u) {
        fprintf(stderr, "ERROR: --bench-json needs non-zero trials/prefill/decode tokens\n");
        return 2;
    }
    const uint32_t P = o->prefill_tokens;
    const uint32_t D = o->decode_tokens;
    const uint32_t warmups = o->warmups;
    const uint32_t trials = o->trials;

    uint8_t *prompt_buf = (uint8_t *)malloc((size_t)P);
    if (!prompt_buf) return -1;
    bool have_prompt = false;
    if (prompt && prompt[0]) {
        size_t plen = strlen(prompt);
        for (uint32_t i = 0u; i < P; i++) prompt_buf[i] = (uint8_t)prompt[i % plen];
        have_prompt = true;
    }
    if (!have_prompt && val_path && val_path[0]) {
        size_t vlen = 0u;
        uint8_t *vbuf = read_entire_file(val_path, &vlen);
        if (vbuf && vlen > 0u) {
            for (uint32_t i = 0u; i < P; i++) prompt_buf[i] = vbuf[i % vlen];
            have_prompt = true;
        }
        free(vbuf);
    }
    if (!have_prompt) {
        uint64_t st = seed ? seed : 1u;
        for (uint32_t i = 0u; i < P; i++) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            prompt_buf[i] = (uint8_t)(32u + ((st >> 33) % 95u));
        }
    }

    double *prefill_ms = (double *)calloc(trials, sizeof(double));
    double *decode_ms = (double *)calloc(trials, sizeof(double));
    if (!prefill_ms || !decode_ms) {
        free(prompt_buf);
        free(prefill_ms);
        free(decode_ms);
        return -1;
    }

    WuBuState st;
    if (wubu_state_init(&st, &m->cfg) != 0) {
        free(prompt_buf);
        free(prefill_ms);
        free(decode_ms);
        return -1;
    }
    float *logits = (float *)calloc((size_t)m->cfg.vocab_size, sizeof(float));
    if (!logits) {
        wubu_state_free(&st);
        free(prompt_buf);
        free(prefill_ms);
        free(decode_ms);
        return -1;
    }
    bool finite = true;

    double cpu_seconds = 0.0, wall_seconds = 0.0;
    for (uint32_t t = 0u; t < warmups + trials; t++) {
        bool timed = (t >= warmups);
        double cpu_t0 = bench_process_cpu_sec();
        double wall_t0 = bench_monotonic_sec();

        wubu_state_reset(&st);
        double f0 = bench_monotonic_sec();
        for (uint32_t i = 0u; i < P; i++) {
            wubu_step_token(m, &st, prompt_buf[i], logits);
        }
        double f1 = bench_monotonic_sec();

        double d0 = bench_monotonic_sec();
        for (uint32_t j = 0u; j < D; j++) {
            int best = wubu_logit_argmax_vocab(logits, m->cfg.vocab_size);
            if (best < 0) best = 0;
            wubu_step_token(m, &st, (uint8_t)((uint32_t)best & 0xFFu), logits);
        }
        double d1 = bench_monotonic_sec();
        double cpu_t1 = bench_process_cpu_sec();

        for (uint32_t v = 0u; v < m->cfg.vocab_size; v++) {
            if (!isfinite((double)logits[v])) { finite = false; break; }
        }
        if (timed) {
            cpu_seconds += (cpu_t1 >= cpu_t0) ? (cpu_t1 - cpu_t0) : 0.0;
            wall_seconds += (d1 >= wall_t0) ? (d1 - wall_t0) : 0.0;
            uint32_t idx = t - warmups;
            prefill_ms[idx] = (f1 - f0) * 1000.0 / (double)P;
            decode_ms[idx] = (d1 - d0) * 1000.0 / (double)D;
        }
    }

    struct rusage ru;
    memset(&ru, 0, sizeof(ru));
    getrusage(RUSAGE_SELF, &ru);
    unsigned long long rss_bytes = (unsigned long long)ru.ru_maxrss * 1024ULL;

    printf("{\"schema\": \"wubu.bench_json/1\", \"seed\": %llu, \"warmups\": %u, "
           "\"trials\": %u, \"prefill_tokens\": %u, \"decode_tokens\": %u, "
           "\"prefill_mode\": \"sequential_single_token\", \"prefill_batched\": false, "
           "\"params\": %zu, \"peak_rss_bytes\": %llu, \"cpu_seconds\": %.9f, "
           "\"wall_seconds\": %.9f, \"finite\": %s, \"prefill_ms_per_token\": [",
           (unsigned long long)seed, warmups, trials, P, D,
           m->n_params, rss_bytes, cpu_seconds, wall_seconds,
           finite ? "true" : "false");
    for (uint32_t i = 0u; i < trials; i++)
        printf("%s%.6f", i ? ", " : "", prefill_ms[i]);
    printf("], \"decode_ms_per_token\": [");
    for (uint32_t i = 0u; i < trials; i++)
        printf("%s%.6f", i ? ", " : "", decode_ms[i]);
    printf("]}\n");
    fflush(stdout);

    wubu_state_free(&st);
    free(logits);
    free(prompt_buf);
    free(prefill_ms);
    free(decode_ms);
    return finite ? 0 : 1;
}


/* ── Unified Omni RGB-patch bridge CLI (--omni-encode-wav / --omni-encode-rgb) ── */

typedef struct {
    double   logit_min;
    double   logit_max;
    double   logit_mean;
    double   mean_token_logprob;
    double   top1_prob;
    double   top1_logprob;
    double   entropy;
    uint32_t top1_token;
    bool     logits_finite;
    double   logits_parity_max_abs;
    uint32_t gen_tokens[64];
    uint32_t n_gen;
} WuBuOmniModelReport;

static double omni_logsumexp_vocab(const float *logits, uint32_t vocab,
                                   double *out_max)
{
    double max_l = (double)logits[0];
    for (uint32_t v = 1u; v < vocab; v++) {
        double lv = (double)logits[v];
        if (lv > max_l) max_l = lv;
    }
    double sum = 0.0;
    for (uint32_t v = 0u; v < vocab; v++) {
        sum += exp((double)logits[v] - max_l);
    }
    if (out_max) *out_max = max_l;
    return max_l + log(sum);
}

static int omni_model_probe(const WuBuModel *model,
                            const uint32_t *tokens, size_t n_tokens,
                            uint32_t gen_steps, WuBuOmniModelReport *out)
{
    if (!model || !tokens || n_tokens == 0u || !out) return -1;
    memset(out, 0, sizeof(*out));
    uint32_t vocab = model->cfg.vocab_size;
    if (vocab == 0u || vocab > WUBU_MODEL_MAX_VOCAB) return -1;

    uint8_t *byte_tokens = (uint8_t *)malloc(n_tokens);
    if (!byte_tokens) return -1;
    for (size_t i = 0u; i < n_tokens; i++) {
        byte_tokens[i] = (uint8_t)(tokens[i] & 0xFFu);
    }

    WuBuState state;
    if (wubu_state_init(&state, &model->cfg) != 0) {
        free(byte_tokens);
        return -1;
    }
    float *logits = (float *)calloc(vocab, sizeof(float));
    float *stream_last = (float *)calloc(vocab, sizeof(float));
    float *seq_last = (float *)calloc(vocab, sizeof(float));
    if (!logits || !stream_last || !seq_last) {
        free(logits); free(stream_last); free(seq_last);
        wubu_state_free(&state);
        free(byte_tokens);
        return -1;
    }

    bool finite = true;
    double sum_logp = 0.0;
    size_t n_pairs = 0u;
    for (size_t i = 0u; i < n_tokens; i++) {
        wubu_step_token(model, &state, byte_tokens[i], logits);
        for (uint32_t v = 0u; v < vocab; v++) {
            if (!isfinite((double)logits[v])) finite = false;
        }
        if (i + 1u < n_tokens) {
            double lse = omni_logsumexp_vocab(logits, vocab, NULL);
            uint32_t next_tok = (uint32_t)byte_tokens[i + 1u];
            if (next_tok >= vocab) next_tok %= vocab;
            sum_logp += (double)logits[next_tok] - lse;
            n_pairs++;
        }
    }
    memcpy(stream_last, logits, (size_t)vocab * sizeof(float));

    uint32_t loops = model->cfg.n_loops > 0u ? model->cfg.n_loops : 1u;
    if (wubu_seq_logits(model, byte_tokens, n_tokens, loops, seq_last) == 0) {
        double parity = 0.0;
        for (uint32_t v = 0u; v < vocab; v++) {
            double d = fabs((double)stream_last[v] - (double)seq_last[v]);
            if (d > parity) parity = d;
        }
        out->logits_parity_max_abs = parity;
    } else {
        finite = false;
    }

    double lse = omni_logsumexp_vocab(logits, vocab, NULL);
    double logit_min = 1e300, logit_max = -1e300, logit_sum = 0.0;
    uint32_t top1 = 0u;
    double top1_val = -1e300;
    double entropy = 0.0;
    for (uint32_t v = 0u; v < vocab; v++) {
        double lv = (double)logits[v];
        if (lv < logit_min) logit_min = lv;
        if (lv > logit_max) logit_max = lv;
        logit_sum += lv;
        if (lv > top1_val) { top1_val = lv; top1 = v; }
        double prob = exp(lv - lse);
        if (prob > 1e-30) entropy -= prob * log(prob);
    }

    out->logits_finite = finite;
    out->top1_token = top1;
    out->top1_logprob = top1_val - lse;
    out->top1_prob = exp(top1_val - lse);
    out->entropy = entropy;
    out->mean_token_logprob = n_pairs ? sum_logp / (double)n_pairs : 0.0;
    out->logit_min = logit_min;
    out->logit_max = logit_max;
    out->logit_mean = logit_sum / (double)vocab;
    if (!finite) {
        out->top1_prob = 0.0;
        out->top1_logprob = 0.0;
        out->entropy = 0.0;
        out->mean_token_logprob = 0.0;
        out->logit_min = 0.0;
        out->logit_max = 0.0;
        out->logit_mean = 0.0;
        out->top1_token = 0u;
    }

    uint32_t lim = vocab < 256u ? vocab : 256u;
    size_t gcap = gen_steps;
    if (gcap > sizeof(out->gen_tokens) / sizeof(out->gen_tokens[0]))
        gcap = sizeof(out->gen_tokens) / sizeof(out->gen_tokens[0]);
    for (size_t g = 0u; g < gcap; g++) {
        uint32_t best = 0u;
        double best_val = (double)logits[0];
        for (uint32_t v = 1u; v < lim; v++) {
            if ((double)logits[v] > best_val) {
                best_val = (double)logits[v];
                best = v;
            }
        }
        out->gen_tokens[out->n_gen++] = best;
        wubu_step_token(model, &state, (uint8_t)best, logits);
    }

    wubu_state_free(&state);
    free(byte_tokens);
    free(logits);
    free(stream_last);
    free(seq_last);
    return 0;
}

/* Parse "300,4000,10000,16000,0" (Hz, WUBU_BAND_COUNT comma-separated values;
 * <= 0 means Nyquist) into hi_hz. */
static int parse_band_edges(const char *s, double hi_hz[WUBU_BAND_COUNT])
{
    if (!s || !*s) return -1;
    const char *p = s;
    for (uint32_t b = 0u; b < WUBU_BAND_COUNT; b++) {
        char *end = NULL;
        double v = strtod(p, &end);
        if (end == p || !isfinite(v)) return -1;
        hi_hz[b] = v;
        p = end;
        if (b + 1u < WUBU_BAND_COUNT) {
            if (*p != ',') return -1;
            p++;
        }
    }
    if (*p != '\0') return -1;
    return 0;
}

static int run_omni_bridge(const WuBuModel *model,
                           const char *wav_path, const char *rgb_path,
                           uint32_t patch_size, uint32_t quant_levels,
                           uint32_t gen_tokens, double min_snr_db,
                           int hpq_stages, int hpq_codewords,
                           bool audio_bands, bool kodak_layout,
                           const double *band_hi_hz)
{
    if (!model || (!wav_path && !rgb_path)) return 1;
    const char *path = wav_path ? wav_path : rgb_path;
    const char *mode = wav_path ? "wav" : "rgb";

    WuBuOmniBridgeCfg bcfg;
    wubu_omni_bridge_default_cfg(&bcfg, model->cfg.vocab_size);
    if (patch_size > 0u) {
        bcfg.patch_size = patch_size;
        bcfg.align_multiple = patch_size;
    }
    if (quant_levels > 0u) bcfg.quant_levels = quant_levels;
    if (hpq_stages >= 0) bcfg.hpq_stages = (uint32_t)hpq_stages;
    if (hpq_codewords >= 0) bcfg.hpq_codewords = (uint32_t)hpq_codewords;
    if (min_snr_db > 0.0) bcfg.min_snr_db = min_snr_db;
    bcfg.audio_bands = audio_bands;
    bcfg.kodak_layout = kodak_layout;

    size_t file_len = 0u;
    uint8_t *file_buf = read_entire_file(path, &file_len);
    if (!file_buf) {
        fprintf(stderr, "ERROR: cannot read Omni input %s\n", path);
        return 1;
    }

    size_t token_cap = bcfg.max_tokens > 0u ? (size_t)bcfg.max_tokens : 4096u;
    uint32_t *tokens = (uint32_t *)calloc(token_cap, sizeof(uint32_t));
    if (!tokens) {
        free(file_buf);
        return 1;
    }

    WuBuOmniBridgeReport br;
    memset(&br, 0, sizeof(br));
    int n_tok = -1;
    if (wav_path) {
        WuBuZephyrCfg zc;
        wubu_zephyr_default_cfg(&zc);
        zc.audio_bands = audio_bands;
        zc.kodak_layout = kodak_layout;
        if (band_hi_hz)
            for (uint32_t b = 0u; b < WUBU_BAND_COUNT; b++)
                zc.band_hi_hz[b] = band_hi_hz[b];
        n_tok = wubu_omni_wav_to_tokens(&bcfg, &zc, file_buf, file_len,
                                        model->cfg.vocab_size, tokens,
                                        token_cap, &br);
    } else {
        uint32_t img_h = 0u, img_w = 0u;
        uint8_t *rgb = NULL;
        if (wubu_omni_ppm_parse(file_buf, file_len, &img_h, &img_w, &rgb) == 0) {
            n_tok = wubu_omni_rgb_to_tokens(&bcfg, rgb, img_h, img_w,
                                            WUBU_MOD_IMAGE, 0u, 0u,
                                            model->cfg.vocab_size, tokens,
                                            token_cap, &br);
            free(rgb);
        }
    }
    free(file_buf);
    if (n_tok <= 0) {
        fprintf(stderr, "ERROR: Omni %s encode failed for %s\n", mode, path);
        free(tokens);
        return 1;
    }

    WuBuOmniModelReport mr;
    if (omni_model_probe(model, tokens, (size_t)n_tok, gen_tokens, &mr) != 0) {
        fprintf(stderr, "ERROR: live WuBuModel forward failed for Omni %s\n", mode);
        free(tokens);
        return 1;
    }
    uint32_t n_gen_used = mr.n_gen;
    uint32_t gen_copy[64];
    for (uint32_t g = 0u; g < n_gen_used; g++) gen_copy[g] = mr.gen_tokens[g];

    bool ok = mr.logits_finite && mr.logits_parity_max_abs < 1e-3;
    if (wav_path && !br.snr_ok) ok = false;

    printf("[WuBu Omni] {\"mode\":\"%s\",\"n_tokens\":%u,\"n_patches\":%u,"
           "\"rows\":%u,\"cols\":%u,\"patch_size\":%u,\"quant_levels\":%u,"
           "\"quant_psnr_db\":%.4f,\"zephyr_snr_db\":%.4f,\"zephyr_corr\":%.6f,"
           "\"audio_bands\":%s,\"kodak_layout\":%s,\"n_band_tokens\":%u,"
           "\"snr_ok\":%s,"
           "\"hpq_stages\":%u,\"hpq_codewords\":%u,\"hpq_distortion\":%.9g,"
           "\"hpq_geodesic\":%.9g,\"hpq_bits_per_vector\":%.4f,"
           "\"hpq_stream_bytes\":%.1f,\"hpq_eval_vectors\":%u,"
           "\"hpq_heldout\":%s,"
           "\"logits_finite\":%s,\"logit_min\":%.6f,\"logit_max\":%.6f,"
           "\"logit_mean\":%.6f,\"mean_token_logprob\":%.6f,"
           "\"top1_token\":%u,\"top1_prob\":%.6f,\"top1_logprob\":%.6f,"
           "\"entropy\":%.6f,\"logits_parity_max_abs\":%.9g,\"gen_tokens\":[",
           mode, br.n_tokens, br.n_patches, br.rows, br.cols, br.patch_size,
           br.quant_levels, br.quant_psnr_db, br.zephyr_snr_db, br.zephyr_corr,
           audio_bands ? "true" : "false", kodak_layout ? "true" : "false",
           br.n_band_tokens,
           br.snr_ok ? "true" : "false",
           br.hpq_stages, br.hpq_codewords, br.hpq_distortion,
           br.hpq_geodesic, br.hpq_bits_per_vector, br.hpq_stream_bytes,
           br.hpq_eval_vectors, br.hpq_heldout ? "true" : "false",
           mr.logits_finite ? "true" : "false",
           mr.logit_min, mr.logit_max, mr.logit_mean, mr.mean_token_logprob,
           mr.top1_token, mr.top1_prob, mr.top1_logprob, mr.entropy,
           mr.logits_parity_max_abs);
    for (uint32_t g = 0u; g < n_gen_used; g++) {
        printf("%s%u", g ? "," : "", gen_copy[g]);
    }
    printf("]}\n");
    fflush(stdout);

    free(tokens);
    return ok ? 0 : 1;
}

static void print_usage(const char *prog)
{
    printf("WuBu -- Live-Use, Live-Testing C11 Nested Hyperbolic Base Model\n");
    printf("Usage:\n");
    printf("  Train:  %s --train <train.txt> [--val <val.txt>] [--scale tiny|base|cluster|thin16] [--euclid]\n"
           "             [--d-model D] [--n-layers L] [--n-heads H] [--ctx-len C] [--ff N]\n"
           "             [--steps N] [--lr-horizon N] [--max-seconds S] [--batch B] [--workers W] [--lr LR]\n"
           "             [--loops K] [--loop-alpha A] [--stoch-loops] [--contrastive-loop gamma]\n"
           "             [--lambda-conf F] [--tangent-beta F] [--c-min-base F] [--c-min-ratio F] [--curv-init-frac F]\n"
           "             [--shell-scale PHI|F] [--shell-spread-lambda F] [--shell-schedule-warmup N] [--shell-schedule-decay F]\n"
           "             [--entail-cone-weight F] [--entail-cone-aperture RAD] [--entail-cone-grad-cap F]\n"
           "             [--ball-infonce-weight W] [--ball-infonce-temp T] [--ball-infonce-stride S]\n"
"             [--mtp-steps K] [--mtp-depth K] [--mtp-weight F] [--ngram-buckets N] [--patch-size P] [--patch-entropy-thresh F]\n"
           "             [--ball-flow-weight F] [--ball-flow-steps N] [--ball-flow-noise F]\n"
           "             [--ball-vae-weight F] [--ball-vae-sigma F]\n"
"             [--patch-mode fixed|entropy] [--patch-max-bytes N] [--patch-ctx-scale F]\n"
"             [--delta-mem] [--delta-rank R] [--delta-beta-init F]\n"
"             [--logit-softcap F] [--ema-decay F]\n"
"             [--per-head-curv] [--adaptive-tangent-beta] [--orth-inject]\n"
           "             [--curv-router K] [--curv-router-bal F] [--curv-router-curv-max F] [--curv-router-curv-lo F] [--curv-router-curv-init F]\n"
"             [--res-init-scale] [--zero-init-res] [--attn-qk-norm] [--attn-score-softcap F]\n"
"             [--hyp-rmsnorm] [--hyp-rope]\n"
"             [--head-gate] [--value-res] [--res-scale] [--tie-embeddings]\n"
"             [--geodesic-decode] [--geodesic-curv C] [--geodesic-tau F] [--geodesic-tau-min F] [--geodesic-tau-max F] [--geodesic-max-dist2 F]\n"
"             [--ffn-act swiglu|reglu|geglu|relu2] [--ff N] [--fast-silu] [--ffn-topk K] [--mtp-tie-head] [--patch-local-rec]\n"
           "             [--curv-moe-experts E] [--curv-moe-off] [--curv-moe-topk K] [--curv-moe-euclid] [--curv-moe-temp T] [--curv-moe-balance A] [--curv-moe-curv C]\n"
           "             [--ball-moe-experts E] [--ball-moe-topk K] [--ball-moe-hidden F] [--ball-moe-shared S] [--ball-moe-euclid]\n"
           "             [--ball-moe-temp T] [--ball-moe-balance A] [--ball-moe-bias-rate R]\n"
           "             [--attn-window W] [--attn-c-init C] [--attn-c-min C] [--attn-c-max C]\n"
           "             [--mla-rank R] [--mla-rope-dim D]  (DeepSeek-style latent KV cache)\n"
           "             [--infer-mode diffusion --canvas-rows R --canvas-cols C --diffusion-steps K]\n"
           "             [--canvas-mask <pattern>]  ('#' mask, '.' keep, others fixed)\n"
           "             [--attn-temp T] [--attn-tangent-beta B] [--attn-nest-decay R]\n"
           "             [--attn-entropy-floor F] [--attn-entropy-weight W|--attn-entropy-lambda L]  (attention entropy collapse guard)\n"
           "             [--attn-specnorm SIGMA] [--attn-specnorm-iters K]  (sigmaReparam spectral cap on W_q/W_k)\n"
           "             [--ball-hops N] [--ball-hop-window N] [--ball-hop-tau T] [--ball-hop-geo G]\n"
           "             [--ball-attn-agg tangent|gyromid]\n"
           "             [--hyperbolic-kv-cache 0|1] [--hyperbolic-kv-tau T] [--hyperbolic-kv-cap N]\n"
           "             [--z-loss F] [--opt adamw|muon|riemann-muon] [--opt-mode adamw|muon|riemann-muon]\n"
           "             [--muon-lr F] [--muon-mom F]\n"
           "             [--muon-curv C] [--ssm-layers <mask|ratio>] [--ssm-curvature C] [--nested-balls K]\n"
           "             [--muon-ns-steps N] [--muon-mom-warmup N] [--muon-rms-match] [--mup-base-width D]\n"
           "             [--zclip-z Z] [--zclip-ema A] [--curv-lr-scale F]\n"
           "             [--grad-accum N] [--accum-steps N] [--async-step] [--async-delay 1|2] [--async-max-staleness N] [--async-stale-decay F] [--async-grad-clip F] [--async-ef] [--sphere-layers] [--sphere-layers-sync] [--schedule cosine|wsd|1sqrt] [--wsd-decay-frac F]\n"
           "             [--rope-base F] [--rope-scale F] [--rope-yarn-scale S] [--rope-yarn-orig-ctx N]\n"
           "             [--ctx-schedule L1,L2,...] (progressive ctx_len stages across --steps)\n"
           "             [--eval-carry-tokens N] (carry-eval token budget, default 2048)\n"
           "             [--delta-state-clip F] [--doc-reset-byte B]\n"
           "             [--loop-curv-exp F] [--conf-readout-exp F] [--curv-delta-res] [--gyro-norm-clip F]\n"
           "             [--loop-exp-inject] [--loop-early-eps F] [--share-every2] [--lm-rank R]\n"
           "             [--loop-attn-res] [--loop-emb-inject F] [--emb-unit-norm] [--bigram-emb] [--attn-diff]\n"
           "             [--patch-causal-ent] [--patch-ent-ema F] [--patch-max-len N] [--patch-min-len N]\n"
           "             [--patch-utf8-align] [--patch-ws-bias F] [--patch-attn-pool]\n"
           "             [--mtp-seq] [--mtp-depth-decay F] [--mtp-warmup N]\n"
           "             [--dist-rank R] [--dist-world W] [--dist-master HOST] [--dist-port P]\n"
           "             [--eval-stride N] [--dual-slot] [--mmap-load]\n"
           "             [--resume <in.wubu>] [--save <out.wubu>] [--save-opt] [--live-probes]\n"
           "             [--physics-scale off|auto|grow|shrink] [--scale-check-every N]\n"
           "             [--scale-apply-first] (apply the forced grow/shrink before training)\n"
           "             [--scale-min-params N] [--scale-max-params N] [--scale-eff-rank-high F]\n"
           "             [--scale-eff-rank-low F] [--scale-bn2-thresh F] [--scale-energy-floor F]\n"
           "             [--scale-max-bpc-delta F] [--scale-parity-tol F] [--scale-json <out.json>]\n"
           "             [--scale-stall-slope F] [--scale-stall-curv-vel F] [--scale-degrade-slope F]\n"
           "             [--ball-lora-rank R] [--ball-lora-alpha A]\n"
           "             [--family-scale] [--family-target-params N] [--family-target-layers N]\n"
           "             [--family-target-ff N] [--family-target-loops N] [--family-tolerance F]\n"
           "             [--family-report PATH] [--load in.wubu --save out.wubu --val val.txt]\n"
           "             [--elr-one-loop-frac F] [--riemann-opt] [--riem-embed-adam] [--no-riem-embed-adam] [--curriculum]\n"
           "             [--ball-optimizer rsgd|adamw] [--rsgd-momentum F] [--rsgd-max-grad-norm F]\n"
           "             [--f16-register|--no-f16-register]\n"
           "             [--geo-audit] [--geo-audit-every N] [--geo-audit-tol F]\n"
           "             [--block-probe] [--block-probe-steps N] [--block-probe-dist-min F]\n"
           "             [--block-probe-tol F] [--block-probe-seq-len N] [--block-probe-seed N]\n"
           "             [--nemo-opt] [--nemo-lr F] [--nemo-curvature C] [--nemo-target-bn2 F]\n"
           "             [--nemo-ns-steps N] [--nemo-max-tangent F] [--nemo-margin F] [--nemo-closure F]\n"
           "             [--nemo-no-holo] [--nemo-adam-baseline] [--nemo-manifest <run.json>]\n"
           "             [--nemo-curate] [--nemo-curator] [--nemo-curate-curvature C] [--nemo-curate-threshold F]\n"
           "             [--nemo-curate-quality-min F] [--nemo-curate-dim D] [--curator-in P] [--curator-out P]\n"
           "             [--gpu-backend auto|cpu|cuda|rocm] [--gpu-device <idx>]\n", prog);
    printf("  Phase8: %s --nemo-gym [--gym-mode eval|experiment|harden] [--gym-seed N] [gym knobs]\n"
           "             [--nemo-guard --guard-text S] [--guard-curvature C] [--guard-max-radius F]\n"
           "             [--guard-block-pattern S] [--guard-rewrite-from S] [--guard-rewrite-to S]\n"
           "             [--nemo-speech] [--speech-frames N] [--speech-seed N] [--speech-snr-min F]\n"
           "             [--nemo-curator --curator-in P --curator-out P]\n"
           "             [--teacher-pool status|doctor|ecosystem] [--teacher-pool-json <out.json>]\n", prog);
    printf("  Stream: python3 scripts/stream_parquet.py | %s --stream-stdin [--ring-kb 256]\n"
           "             [--val <val.txt>] [--steps N] [--max-seconds S] [--resume <in.wubu>] [--save <out.wubu>]\n"
           "             [--loops K] [--stoch-loops] [--contrastive-loop gamma]\n", prog);
    printf("  Eval:   %s --eval <ckpt.wubu> [--val <val.txt>] [--val-domains name:path,...] [--loops K]\n"
           "             [--eval-stride N] [--sweep-loops] [--slop-gate] [--scorecard-json <out.json>] [--mmap-load]\n"
           "             [--linsep-shell-router]  (off by default; probes the fixed Poincare scorer)\n"
           "             [--shell-router --shell-router-bias F]  (opt-in live router; off by default)\n", prog);
    printf("  Shard:  %s --shard-split <ckpt.wubu> [--shard-bytes N] [--shard-dir DIR] [--shard-manifest OUT.json]\n", prog);
    printf("          %s --shard-verify <manifest.json> [--shard-dir DIR] [--shard-out <reassembled.wubu>]\n", prog);
    printf("  LogP:   %s --eval-logprobs <ckpt.wubu> [--stdin-jsonl] [--loops K]\n", prog);
    printf("  Infer:  %s --load <ckpt.wubu> --prompt \"...\" [--tokens N] [--max-tokens N] [--temp T] [--top-p P]\n"
           "             [--top-k K] [--seed S] [--spec-mtp] [--infer-mode ar|mtp|diffusion|ttc|loop|chat|fim|tool|embed|omni]\n"
           "             [--tool-name NAME] [--tool-exec] [--loops K] [--contrastive-loop gamma] [--ttc-budget N]\n"
           "             [--guardrails] [--guard-curvature C] [--guard-max-radius F] [--guard-max-bn2 F]\n"
           "             [--guard-block-pattern S] [--guard-rewrite-from S] [--guard-rewrite-to S]\n"
           "             [--lens-json <out.json>]\n", prog);
    printf("  RLVR:   %s [--load <ckpt.wubu>] --rlvr-grpo [--grpo-group-size G] [--grpo-beta B]\n"
           "             [--grpo-steps N] [--grpo-lr F] [--grpo-tasks P] [--grpo-epochs E] [--save <out.wubu>]\n", prog);
    printf("  HyperRL:%s [--load <ckpt.wubu>] --hyper-rl [--hyper-rl-steps N] [--hyper-rl-group G]\n"
           "             [--hyper-rl-lr F] [--hyper-rl-heldout N] [--hyper-rl-curriculum d10|d11|d12|all]\n"
           "             [--hyper-rl-tasks N] [--hyper-rl-kl-beta F] [--hyper-rl-temperature F]\n"
           "             [--save <out.wubu>]\n", prog);
    printf("  LiveRL: %s [--load <ckpt.wubu>] --rl-train | --rl-eval [--save <out.wubu>]\n"
           "             [--rl-steps N] [--rl-group-size G] [--rl-epochs E] [--rl-tasks P] [--rl-heldout H]\n"
           "             [--rl-lr F] [--rl-beta B] [--rl-clip-eps F] [--rl-dense-weight F]\n"
           "             [--rl-max-bn2 F] [--rl-max-kl F] [--rl-max-drop-pp F] [--rl-eval-every N]\n"
           "             [--rl-operand-max M] [--rl-max-digits D] [--rl-domain-mask K]\n"
           "             [--rl-seed S] [--rl-holdout-seed S] [--rl-report <out.json>]\n", prog);
    printf("  Continual: %s [--load <ckpt.wubu>] --continual-train [--continual-steps N]\n"
           "             [--continual-update sft|sdft|isdft] [--continual-icl-threshold F]\n"
           "             [--continual-sdft-tokens N] [--continual-sdft-temp F]\n"
           "             [--continual-sdft-seed N] [--continual-isdft-rho F]\n"
           "             [--continual-payload <file|->] [--continual-response <file|->]\n"
           "             [--continual-canary <file|->] [--continual-locality-canary <file|->]\n"
           "             [--continual-reward F]\n"
           "             [--continual-report <out.json>] [--continual-ledger <chain.jsonl>] [--save <out.wubu>]\n"
           "             [--continual-scale-calibrate|--no-continual-scale-calibrate]\n"
           "             [--continual-scale-rank-high-margin F]\n"
           "             [--continual-scale-rank-low-margin F] [--continual-scale-entropy-high-margin F]\n"
           "             [--continual-scale-entropy-low-margin F] [--continual-scale-fisher-high-factor F]\n"
           "             [--continual-scale-fisher-low-factor F] [--continual-scale-bn2-margin F]\n"
           "             [--continual-scale-bpc-deviation F] [--continual-scale-bpc-sustain N]\n"
           "             [--continual-scale-baseline-refresh N] [--continual-scale-baseline-probe-bytes N]\n"
           "             [--continual-scale-baseline-grad-bytes N]  (forwards --scale-* settings)\n"
           "             (interaction-time shadow train + scale gate; with --interactive,\n"
           "             --live or --infer-mode chat, each completed turn is offered to the gate)\n", prog);
    printf("  KVFS:   %s --kv-fs-dir <dir> [--kv-fs-tokens N] [--kv-fs-needles N] [--kv-fs-topk K]\n"
           "             [--kvfs-page-tokens N] [--kvfs-ram-pages N]\n", prog);
    printf("  Fastpath: %s --eval <ckpt.wubu> --val <text> --fastpath|--no-fastpath\n"
           "             [--fastpath-parity] [--fastpath-parity-tol F]  (Gate AH live BPC/logit parity)\n", prog);
    printf("  KVRecall: %s --kv-recall [--kv-recall-tokens N] [--kv-recall-bytes B] [--kv-recall-needles N]\n"
           "             [--kv-recall-topk K] [--kv-recall-page-tokens N] [--kv-recall-window N]\n"
           "             [--kv-recall-dir D] [--kv-recall-json OUT.json]  (Gate AG live paged-KV recall)\n", prog);
    printf("  Wizard:   %s --wizard-distill [--load <ckpt.wubu>] [--train <txt>] [--val <txt>]\n"
           "             [--wizard-donor <shard>]... | --wizard-export-donors N\n"
           "             [--wizard-steps N] [--wizard-distill-rollback-tol F]\n"
           "             [--wizard-report OUT.json] [--save <out.wubu>]  (Gate AJ)\n", prog);
    printf("  ToolRL:   %s --os-tool-rl [--os-tool-rl-steps N] [--os-tool-rl-tasks N]\n"
           "             [--os-tool-rl-episodes N] [--os-tool-rl-bn2 F]  (Gate AI)\n", prog);
    printf("  Speech:   %s --speech [--speech-frames N] [--speech-snr-min F]  (Gate AQ)\n", prog);
    printf("  Duplex:  %s --speech-duplex [--speech-seed N]  (G6 speech duplex session)\n", prog);
    printf("  LongCtx:%s --kv-recall-bench [--kvfs-dir <dir>] [--kv-recall-quant int4|int8|fp16]\n"
           "             [--kv-recall-probe-bytes N] [--kv-recall-needles N] [--kv-recall-depth-buckets N]\n"
           "             [--kv-recall-page-tokens N] [--kv-recall-window-tokens N] [--kv-recall-topk-pages N]\n"
           "             [--kv-recall-heads N] [--kv-recall-retrieval-heads N]\n"
           "             [--kv-recall-salient-pages N] [--kv-recall-salient-tokens N] [--kv-recall-salience-floor F]\n"
           "             [--kv-recall-rope-base F] [--kv-recall-ntk-scale F] [--kv-recall-yarn-scale F]\n"
           "             [--kv-recall-yarn-orig-ctx N] [--kv-recall-pos-phase-weight F]\n", prog);
    printf("  Pager:  %s --kvfs-bench [--kvfs-bench-tokens N] [--kvfs-page-tokens N] [--kvfs-ram-pages N]\n"
           "             [--kvfs-pager-quant int4|int8|fp16] [--kvfs-bench-needles N] [--kvfs-bench-topk K]\n"
           "             %s --kvfs-ckpt-pager <ckpt.wubu> [--kvfs-page-tokens N]\n", prog, prog);
    printf("  Stream: %s --load <ckpt.wubu> --stream-gen [--max-gen N] [--tokens N]\n"
           "             [--prompt \"...\"] [--temp T] [--top-p P] [--seed S] [--output-ring-slots N]\n"
           "             [--repeat-window N] [--repeat-penalty F] [--frequency-penalty F]\n"
           "             [--ngram-ban N] [--drift-clip F] [--drift-interval N]\n", prog);
    printf("  Omni:   %s --load <ckpt.wubu> --omni-encode-wav <in.wav> | --omni-encode-rgb <in.ppm>\n"
           "             [--omni-patch-size P] [--omni-quant-levels Q] [--omni-gen-tokens N] [--omni-min-snr F]\n"
           "             [--audio-bands|--no-audio-bands] [--kodak-layout|--no-kodak-layout]\n"
           "             [--band-edges b0,b1,b2,b3,b4] (Hz, 0 = Nyquist)\n"
           "             %s --audio-tokens-wav <in.wav> [--audio-tokens-out <tok.bin>] (standalone audio tokens)\n", prog, prog);
    printf("  BitBall:%s --quantize-bitball <in.wubu> <out.wbb> [--val <val.txt>] [--bitball-encoding base3|two-bit]\n"
           "             [--bitball-group-size G] [--bitball-threshold-ratio R] [--bitball-repeats N] [--bitball-batch N]\n"
           "             %s --eval-bitball <out.wbb> [--val <val.txt>] [--bitball-repeats N] [--bitball-batch N]\n", prog, prog);
    printf("  MoE:    %s --load <ckpt.wubu> --moe-experts E [--moe-topk K] [--moe-hidden H] [--moe-steps N]\n"
           "             [--moe-reps N] [--moe-bias-rate R]\n", prog);
    printf("  Live:   %s --load <ckpt.wubu> --live [--save <out.wubu>]\n"
           "             [--loops K] [--contrastive-loop gamma]\n"
           "             (read-only by default; weight training requires --continual-train;\n"
           "             --allow-ungated-live-adapt opts into the legacy UNGATED adapter,\n"
           "             [--adapt-steps N] [--adapt-lr F], incompatible with --continual-train)\n", prog);
    printf("  Seed:   %s --absorb-mother-seed <slice.safetensors> [--scale tiny|base|cluster]\n"
           "             [--d-model D] [--save <out.wubu>]\n", prog);
    printf("  Plumb:  %s --kv-recall | --hyper-rl | --wizard-distill | --flex-train |\n"
           "             --fastgemm | --aether-sync | --omni-world | --omni-reason |\n"
           "             --omni-unify | --omni-systems | --fastpath (model hot path fuse)\n", prog);
    printf("  Graft:  %s --graft-mother-seed <shard.safetensors> [--graft-block-rows N]\n"
           "             [--graft-teacher-balls <balls.safetensors>] [--val <val.txt>]\n"
           "             [--graft-steps N] [--graft-bn2-max B] [--save <out.wubu>]\n", prog);
    printf("  Nest:   %s --nest-into <receiver.wubu> --nest-from <donor.wubu> [--nest-from <donor2.wubu>]\n"
           "             --nest-anchors <train.txt> [--nest-match-cka F] [--nest-max-anchors N]\n"
           "             [--nest-wake SCALE] [--nest-allow-partial-attn] [--nest-dry-run]\n"
           "             [--shell-merge-order greedy|dasgupta]\n"
           "             [--quat-shell-interp|--no-quat-shell-interp]\n"
           "             [--save <out.wubu>] | --nest-merge-selftest\n", prog);
}

/* ── Phase 11 Lane 3: live 1M-context paged-KV and 512K streaming output ── */

static uint32_t wubu_parse_pager_quant(const char *name)
{
    if (!name) return WUBU_KVFS_PAGER_QUANT_INT8;
    if (strcmp(name, "int4") == 0) return WUBU_KVFS_PAGER_QUANT_INT4;
    if (strcmp(name, "fp16") == 0) return WUBU_KVFS_PAGER_QUANT_FP16;
    return WUBU_KVFS_PAGER_QUANT_INT8;
}

static const char *wubu_pager_quant_name(uint32_t quant)
{
    switch (quant) {
        case WUBU_KVFS_PAGER_QUANT_INT4: return "int4";
        case WUBU_KVFS_PAGER_QUANT_FP16: return "fp16";
        default:                         return "int8";
    }
}

static void wubu_emit_kv_recall_json(FILE *f, const WuBuKvRecallCfg *cfg,
                                     const WuBuKvRecallReport *rep, bool passed)
{
    fprintf(f, "{\n");
    fprintf(f, "  \"schema\": \"wubu.kv_recall_gate/1\",\n");
    fprintf(f, "  \"passed\": %s,\n", passed ? "true" : "false");
    fprintf(f, "  \"config\": {\"needles\": %u, \"probe_bytes\": %u, "
               "\"depth_buckets\": %u, \"page_tokens\": %u, "
               "\"window_tokens\": %u, \"topk_pages\": %u, "
               "\"n_heads\": %u, \"retrieval_heads\": %u, "
               "\"score_floor\": %.10g, \"max_bn2\": %.10g, "
               "\"curvature\": %.10g, \"max_depth_gap_pp\": %.10g},\n",
            cfg->needles, cfg->probe_bytes, cfg->depth_buckets,
            cfg->page_tokens, cfg->window_tokens, cfg->topk_pages,
            cfg->n_heads, cfg->retrieval_heads, cfg->score_floor,
            cfg->max_bn2, cfg->curvature, cfg->max_depth_gap_pp);
    fprintf(f, "  \"metrics\": {\n");
    fprintf(f, "    \"evicted_paged_recall\": %.10g,\n", rep->evicted_paged_recall);
    fprintf(f, "    \"resident_recall\": %.10g,\n", rep->resident_recall);
    fprintf(f, "    \"best_bucket_recall\": %.10g,\n", rep->best_bucket_recall);
    fprintf(f, "    \"worst_bucket_recall\": %.10g,\n", rep->worst_bucket_recall);
    fprintf(f, "    \"depth_gap_pp\": %.10g,\n", rep->depth_gap_pp);
    fprintf(f, "    \"flip_false_positive_rate\": %.10g,\n", rep->flip_false_positive_rate);
    fprintf(f, "    \"gate_open_fraction\": %.10g,\n", rep->gate_open_fraction);
    fprintf(f, "    \"heldout_bpc_resident\": %.10g,\n", rep->heldout_bpc_resident);
    fprintf(f, "    \"heldout_bpc_paged\": %.10g,\n", rep->heldout_bpc_paged);
    fprintf(f, "    \"heldout_bpc_delta\": %.10g,\n", rep->heldout_bpc_delta);
    fprintf(f, "    \"max_bn2\": %.10g,\n", rep->max_bn2);
    fprintf(f, "    \"nan_inf\": %llu,\n", (unsigned long long)rep->nan_inf);
    fprintf(f, "    \"disk_reads\": %llu,\n", (unsigned long long)rep->disk_reads);
    fprintf(f, "    \"page_read_bytes\": %llu,\n", (unsigned long long)rep->page_read_bytes);
    fprintf(f, "    \"full_kv_bytes\": %llu,\n", (unsigned long long)rep->full_kv_bytes);
    fprintf(f, "    \"retained_kv_bytes\": %llu,\n", (unsigned long long)rep->retained_kv_bytes);
    fprintf(f, "    \"kv_bytes_ratio\": %.10g,\n", rep->kv_bytes_ratio);
    fprintf(f, "    \"paged_kv_bytes_per_token\": %.10g,\n",
            rep->paged_kv_bytes_per_token);
    fprintf(f, "    \"retained_kv_bytes_per_token\": %.10g,\n",
            rep->retained_kv_bytes_per_token);
    fprintf(f, "    \"positional_scale\": %.10g,\n", rep->positional_scale);
    fprintf(f, "    \"salient_pages_retained\": %u,\n", rep->salient_pages_retained);
    fprintf(f, "    \"salient_tokens_retained\": %u,\n", rep->salient_tokens_retained);
    fprintf(f, "    \"tokens_read\": %u,\n", rep->tokens_read);
    fprintf(f, "    \"needles\": %u,\n", rep->needles);
    fprintf(f, "    \"depth_buckets\": %u,\n", rep->depth_buckets);
    fprintf(f, "    \"retrieval_heads\": %u,\n", rep->retrieval_heads);
    fprintf(f, "    \"nonretrieval_heads\": %u,\n", rep->nonretrieval_heads);
    fprintf(f, "    \"retrieval_head_hits\": %llu,\n",
            (unsigned long long)rep->retrieval_head_hits);
    fprintf(f, "    \"nonretrieval_head_hits\": %llu,\n",
            (unsigned long long)rep->nonretrieval_head_hits);
    fprintf(f, "    \"haystack_gzip_ratio\": %.10g,\n", rep->haystack_gzip_ratio);
    fprintf(f, "    \"haystack_unique_5gram_ratio\": %.10g,\n",
            rep->haystack_unique_5gram_ratio);
    fprintf(f, "    \"haystack_tokens\": %u,\n", rep->haystack_tokens);
    fprintf(f, "    \"haystack_pages\": %u,\n", rep->haystack_pages);
    fprintf(f, "    \"probe_bytes\": %u,\n", rep->probe_bytes);
    fprintf(f, "    \"page_read_errors\": %u,\n", rep->page_read_errors);
    fprintf(f, "    \"elapsed_sec\": %.10g\n", rep->elapsed_sec);
    fprintf(f, "  },\n");
    fprintf(f, "  \"fixtures\": {\n");
    fprintf(f, "    \"corrupt_page_rejected\": %s,\n",
            rep->corrupt_page_rejected ? "true" : "false");
    fprintf(f, "    \"truncated_page_rejected\": %s,\n",
            rep->truncated_page_rejected ? "true" : "false");
    fprintf(f, "    \"head_split_ok\": %s,\n", rep->head_split_ok ? "true" : "false");
    fprintf(f, "    \"always_emit_cheat_rejected\": %s,\n",
            rep->always_emit_cheat_rejected ? "true" : "false");
    fprintf(f, "    \"finite\": %s\n", (rep->nan_inf == 0ull) ? "true" : "false");
    fprintf(f, "  }\n");
    fprintf(f, "}\n");
}

static int wubu_run_kv_recall_bench(const WuBuKvRecallCfg *cfg_in)
{
    WuBuKvRecallCfg cfg = *cfg_in;
    if (wubu_kv_recall_validate_config(&cfg) != 0) {
        fprintf(stderr, "ERROR: invalid --kv-recall-bench configuration\n");
        return 2;
    }
    WuBuKvRecallReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_kv_recall_run(&cfg, &rep);
    if (rc != 0) {
        fprintf(stderr, "ERROR: wubu_kv_recall_run failed (rc=%d)\n", rc);
        return 1;
    }
    bool fixtures_ok = rep.corrupt_page_rejected && rep.truncated_page_rejected &&
                       rep.head_split_ok && rep.always_emit_cheat_rejected &&
                       rep.nan_inf == 0u;
    printf("[WuBu KV-RECALL] evicted=%.4f resident=%.4f depth_gap=%.2fpp "
           "disk_reads=%llu kv_ratio=%.4f bpc_delta=%.4f max_bn2=%.4f | %.2fs\n",
           rep.evicted_paged_recall, rep.resident_recall, rep.depth_gap_pp,
           (unsigned long long)rep.disk_reads, rep.kv_bytes_ratio,
           rep.heldout_bpc_delta, rep.max_bn2, rep.elapsed_sec);
    printf("KV_RECALL_GATE_JSON ");
    wubu_emit_kv_recall_json(stdout, &cfg, &rep, fixtures_ok);
    return fixtures_ok ? 0 : 1;
}

static int wubu_run_kvfs_pager_bench(uint32_t haystack_tokens, uint32_t n_needles,
                                     uint32_t top_k, uint32_t page_tokens,
                                     uint32_t ram_pages, uint32_t quant_mode,
                                     const char *dir, uint64_t seed)
{
    if (haystack_tokens == 0u || haystack_tokens > WUBU_KVFS_PAGER_MAX_CTX) {
        fprintf(stderr, "ERROR: --kvfs-bench-tokens must be in [1, %u]\n",
                (unsigned)WUBU_KVFS_PAGER_MAX_CTX);
        return 2;
    }
    WuBuKVFSPagerConfig pcfg;
    wubu_kvfs_pager_default_config(&pcfg, 1u, 8u);
    if (dir && dir[0]) {
        snprintf(pcfg.dir_path, sizeof(pcfg.dir_path), "%s", dir);
    } else {
        snprintf(pcfg.dir_path, sizeof(pcfg.dir_path),
                 "/tmp/wubu_kvfs_pager_bench_%ld", (long)getpid());
    }
    pcfg.page_tokens      = page_tokens ? page_tokens : 256u;
    pcfg.ram_page_budget  = ram_pages ? ram_pages : 16u;
    pcfg.quant_mode       = quant_mode;
    pcfg.top_k            = top_k ? top_k : 4u;
    pcfg.max_ctx          = haystack_tokens;
    pcfg.journal_enabled  = true;
    pcfg.sync_on_write    = false;

    WuBuKVFSPagerNeedleConfig ncfg;
    memset(&ncfg, 0, sizeof(ncfg));
    ncfg.haystack_tokens = haystack_tokens;
    ncfg.n_needles       = n_needles ? n_needles : 1u;
    ncfg.n_queries       = ncfg.n_needles;
    ncfg.seed            = seed;
    ncfg.noise_amplitude = 0.05;
    ncfg.needle_amplitude = 1.0;

    WuBuKVFSPagerNeedleReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_kvfs_pager_bench_needle(&pcfg, &ncfg, &rep);
    if (rc != 0) {
        fprintf(stderr, "ERROR: wubu_kvfs_pager_bench_needle failed (rc=%d)\n", rc);
        return 1;
    }
    printf("[WuBu KVFS-BENCH] quant=%s page_tokens=%u haystack=%u needles=%u "
           "top1=%.4f topk=%.4f payload_verified=%d %.2fs\n",
           wubu_pager_quant_name(quant_mode), pcfg.page_tokens,
           rep.haystack_tokens, rep.n_needles, rep.top1_rate, rep.topk_rate,
           rep.needle_payload_verified ? 1 : 0, rep.elapsed_sec);
    return (rep.needle_payload_verified && rep.topk_hits > 0u) ? 0 : 1;
}

static int wubu_run_kvfs_pager_ckpt(const char *ckpt_path, uint32_t page_tokens,
                                    uint32_t ram_pages, uint32_t quant_mode)
{
    WuBuKVFSPagerConfig pcfg;
    wubu_kvfs_pager_default_config(&pcfg, 1u, 8u);
    snprintf(pcfg.dir_path, sizeof(pcfg.dir_path),
             "/tmp/wubu_kvfs_pager_ckpt_%ld", (long)getpid());
    pcfg.page_tokens      = page_tokens ? page_tokens : 256u;
    pcfg.ram_page_budget  = ram_pages ? ram_pages : 16u;
    pcfg.quant_mode       = quant_mode;
    pcfg.sync_on_write    = false;
    WuBuKVFSPagerRuntimeReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_kvfs_pager_runtime_hook(ckpt_path, &pcfg, &rep);
    if (rc != 0) {
        fprintf(stderr, "ERROR: wubu_kvfs_pager_runtime_hook failed (rc=%d)\n", rc);
        return 1;
    }
    printf("[WuBu KVFS-PAGER-CKPT] layers=%u d_model=%u paged=%u tokens=%u pages=%u "
           "verified=%u retrieved=%u bytes_written=%llu max_abs_err=%.6g "
           "roundtrip=%d reopened=%d\n",
           rep.model_layers, rep.model_d_model, rep.layers_paged, rep.tokens_paged,
           rep.pages_total, rep.pages_verified, rep.retrieved_pages,
           (unsigned long long)rep.bytes_written, rep.max_abs_err,
           rep.roundtrip_ok ? 1 : 0, rep.reopened ? 1 : 0);
    return rep.roundtrip_ok ? 0 : 1;
}

typedef struct {
    WuBuKVFSPager *pager;
    FILE          *out;
    uint64_t       emitted;
    uint64_t       ring_pushed;
    size_t         pending;
    bool           write_error;
} WuBuStreamGenCtx;

static void wubu_stream_gen_emit(uint8_t tok, void *user_ctx)
{
    WuBuStreamGenCtx *ctx = (WuBuStreamGenCtx *)user_ctx;
    if (!ctx) return;
    if (ctx->out && fputc((int)tok, ctx->out) == EOF) ctx->write_error = true;
    if (ctx->pager && wubu_kvfs_pager_output_push(ctx->pager, (uint32_t)tok) == 0) {
        ctx->ring_pushed++;
    }
    ctx->emitted++;
    ctx->pending++;
    if (ctx->pending >= 256u && ctx->out) {
        fflush(ctx->out);
        ctx->pending = 0u;
    }
}

static int wubu_run_stream_generate(const WuBuModel *m, const char *prompt,
                                    uint32_t n_tokens, double temp, double top_p,
                                    uint64_t seed, uint32_t ring_slots)
{
    if (!m || !prompt || n_tokens == 0u) return 2;
    WuBuKVFSPager pager;
    bool have_pager = false;
    WuBuKVFSPagerConfig pcfg;
    wubu_kvfs_pager_default_config(&pcfg, 1u, 8u);
    snprintf(pcfg.dir_path, sizeof(pcfg.dir_path),
             "/tmp/wubu_stream_gen_%ld", (long)getpid());
    pcfg.max_ctx          = 1024u;
    pcfg.max_gen          = (n_tokens > WUBU_KVFS_PAGER_MAX_GEN)
                                ? WUBU_KVFS_PAGER_MAX_GEN : n_tokens;
    pcfg.page_tokens      = 64u;
    pcfg.ram_page_budget  = 1u;
    pcfg.output_ring_slots = ring_slots ? ring_slots : 1024u;
    pcfg.journal_enabled  = false;
    pcfg.sync_on_write    = false;
    if (wubu_kvfs_pager_open(&pager, &pcfg) == 0) have_pager = true;

    WuBuStreamGenCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.out = stdout;
    ctx.pager = have_pager ? &pager : NULL;

    uint32_t generated = 0u;
    double tps = 0.0;
    WuBuStreamGuardStats gstats;
    memset(&gstats, 0, sizeof(gstats));
    struct timespec cpu0, cpu1;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &cpu0);
    int rc = wubu_generate_stream_ex(m, prompt, n_tokens, temp, top_p, seed,
                                     wubu_stream_gen_emit, &ctx, &generated, &tps,
                                     &gstats);
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &cpu1);
    double cpu_s = (double)(cpu1.tv_sec - cpu0.tv_sec) +
                   (double)(cpu1.tv_nsec - cpu0.tv_nsec) * 1e-9;
    if (ctx.out) fflush(ctx.out);
    uint32_t ring_count = have_pager ? wubu_kvfs_pager_output_ring_count(&pager) : 0u;
    uint64_t ring_generated = have_pager ? wubu_kvfs_pager_output_generated(&pager) : 0u;
    if (have_pager) wubu_kvfs_pager_close(&pager);
    if (ctx.write_error) {
        fprintf(stderr, "ERROR: stream-gen failed to write output\n");
        return 1;
    }
    if (rc != 0 && generated == 0u) {
        fprintf(stderr, "ERROR: wubu_generate_stream failed (rc=%d)\n", rc);
        return 1;
    }
    const size_t peak_rss = wubu_process_peak_rss_bytes();
    fprintf(stderr, "[WuBu stream-gen] generated=%llu requested=%u ring_pushed=%llu "
            "ring_count=%u ring_generated=%llu slots=%u %.1f tok/s cpu_s=%.3f "
            "peak_rss_mb=%.1f hist_cap=%u steps=%llu rep_pen=%llu ngram_ban=%llu "
            "drift_clamps=%llu max_hnorm=%.4f mean_hnorm=%.4f "
            "seg_tps=%.1f,%.1f,%.1f,%.1f\n",
            (unsigned long long)generated, n_tokens,
            (unsigned long long)ctx.ring_pushed, ring_count,
            (unsigned long long)ring_generated,
            have_pager ? pcfg.output_ring_slots : 0u, tps, cpu_s,
            (double)peak_rss / (1024.0 * 1024.0),
            gstats.hist_cap,
            (unsigned long long)gstats.steps,
            (unsigned long long)gstats.repeat_penalized,
            (unsigned long long)gstats.ngram_banned,
            (unsigned long long)gstats.drift_clamps,
            gstats.max_hidden_norm, gstats.mean_hidden_norm,
            gstats.segment_tok_per_s[0], gstats.segment_tok_per_s[1],
            gstats.segment_tok_per_s[2], gstats.segment_tok_per_s[3]);
    return (generated == n_tokens) ? 0 : 1;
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

static void apply_byte_patch_overrides(WuBuConfig *cfg,
                                       int has_mode, int mode,
                                       int has_max, int max_bytes,
                                       int has_scale, double scale)
{
    if (has_mode) {
        cfg->patch_mode = (uint32_t)mode;
        if (mode == 1 && cfg->patch_ctx_scale < 1.0f) {
            cfg->patch_ctx_scale = 4.0f;
        }
        if (mode == 1 && cfg->patch_max_bytes == 0u) {
            cfg->patch_max_bytes = (cfg->patch_size > 1u)
                ? cfg->patch_size : WUBU_MODEL_MAX_PATCH_SIZE;
        }
    }
    if (has_max) {
        cfg->patch_max_bytes = (uint32_t)max_bytes;
        if (cfg->patch_size < (uint32_t)max_bytes) {
            cfg->patch_size = (uint32_t)max_bytes;
        }
    }
    if (has_scale) {
        cfg->patch_ctx_scale = (float)scale;
    }
    if (cfg->patch_mode == 1u && cfg->patch_max_bytes == 0u) {
        cfg->patch_max_bytes = (cfg->patch_size > 1u)
            ? cfg->patch_size : WUBU_MODEL_MAX_PATCH_SIZE;
    }
}

typedef struct {
    size_t start;
    size_t len;
    bool   admitted;
} WuBuMainCurriculumSlice;

typedef struct {
    WuBuRiemAdam      adam;
    WuBuCurvHomeostat homeostat;
    double           *coords;
    uint32_t          dim;
    double            c_lo;
    double            c_hi;
    double            scale;
    double            chi_target;
    bool              homeo_ready;
    bool              active;
    uint64_t          updates;
} WuBuMainRiemState;

static double wubu_main_curv_floor(const WuBuConfig *cfg, uint32_t layer)
{
    double base = (cfg && cfg->c_min_base > 0.0f) ? (double)cfg->c_min_base : 0.05;
    double ratio = (cfg && cfg->c_min_ratio > 0.0f) ? (double)cfg->c_min_ratio : 1.6180339887498948482;
    return base * pow(ratio, (double)layer);
}

static int wubu_main_riem_init(WuBuMainRiemState *rs, const WuBuModel *m,
                               const WuBuRiemAdamCfg *acfg, double kp,
                               double ki, double kd, double chi_target)
{
    if (!rs || !m || !acfg) return -1;
    memset(rs, 0, sizeof(*rs));
    uint32_t dim = m->cfg.n_layers;
    if (dim == 0u || dim > WUBU_MODEL_MAX_LAYERS) return -1;
    double cmin = 0.0, cmax = 0.0;
    for (uint32_t l = 0; l < dim; l++) {
        double c = wubu_layer_curvature(m, l);
        if (!(c > 0.0) || !isfinite(c)) continue;
        if (!(cmin > 0.0) || c < cmin) cmin = c;
        if (c > cmax) cmax = c;
    }
    if (!(cmax > 0.0)) return -1;
    if (!(cmin > 0.0)) cmin = cmax;
    rs->c_lo = 0.5 * cmin;
    rs->c_hi = 2.0 * cmax;
    if (!(rs->c_hi > rs->c_lo)) rs->c_hi = rs->c_lo * 2.0;
    rs->dim = dim;
    rs->scale = 0.25 / sqrt((double)dim);
    rs->chi_target = chi_target;
    if (wubu_riem_adam_init(&rs->adam, acfg, dim) != 0) return -1;
    rs->coords = (double *)calloc(dim, sizeof(double));
    if (!rs->coords) {
        wubu_riem_adam_destroy(&rs->adam);
        memset(rs, 0, sizeof(*rs));
        return -1;
    }
    for (uint32_t l = 0; l < dim; l++) {
        double c = wubu_layer_curvature(m, l);
        double t = (c - rs->c_lo) / (rs->c_hi - rs->c_lo);
        if (!(t >= 0.0)) t = 0.0;
        if (t > 1.0) t = 1.0;
        rs->coords[l] = t * rs->scale;
    }
    if (chi_target > 0.0) {
        wubu_riem_homeostat_init(&rs->homeostat, chi_target, kp, ki, kd,
                                 (cmin + cmax) * 0.5, rs->c_lo, rs->c_hi);
        rs->homeo_ready = true;
    }
    rs->active = true;
    return 0;
}

static void wubu_main_riem_free(WuBuMainRiemState *rs)
{
    if (!rs) return;
    wubu_riem_adam_destroy(&rs->adam);
    free(rs->coords);
    memset(rs, 0, sizeof(*rs));
}

static int wubu_main_riem_step(WuBuMainRiemState *rs, WuBuModel *m,
                               double observed_bn2, double lr,
                               double kp, double ki, double kd)
{
    if (!rs || !rs->active || !m || !rs->coords || rs->dim == 0u) return -1;
    double cvals[WUBU_MODEL_MAX_LAYERS];
    double cmean = 0.0;
    for (uint32_t l = 0; l < rs->dim; l++) {
        cvals[l] = wubu_layer_curvature(m, l);
        cmean += cvals[l];
    }
    cmean /= (double)rs->dim;
    if (!(cmean > 0.0) || !isfinite(cmean)) return -1;

    double bn2 = observed_bn2;
    if (!(bn2 > 0.0) || !isfinite(bn2) || bn2 >= 1.0) bn2 = 1.0 / (1.0 + cmean);
    double chi = (rs->chi_target > 0.0) ? rs->chi_target : 1.0 / (1.0 - bn2);
    if (!(chi > 1.0) || !isfinite(chi)) chi = 1.0 / (1.0 - bn2);
    if (!rs->homeo_ready) {
        wubu_riem_homeostat_init(&rs->homeostat, chi, kp, ki, kd,
                                 cmean, rs->c_lo, rs->c_hi);
        rs->homeo_ready = true;
    }
    double x_obs = sqrt(bn2 / cmean);
    double c_target = wubu_riem_homeostat_step(&rs->homeostat, &x_obs, 1u);
    if (!(c_target > 0.0) || !isfinite(c_target)) c_target = cmean;

    double ratio = (m->cfg.c_min_ratio > 0.0f) ? (double)m->cfg.c_min_ratio
                                               : 1.6180339887498948482;
    double span = rs->c_hi - rs->c_lo;
    double grad[WUBU_MODEL_MAX_LAYERS];
    for (uint32_t l = 0; l < rs->dim; l++) {
        double target_l = wubu_riem_curvature_floor_ladder(c_target, ratio, l,
                                                           rs->c_lo, rs->c_hi);
        grad[l] = (cvals[l] - target_l) / (span * rs->scale);
    }
    if (wubu_riem_adam_step(&rs->adam, 1.0, rs->coords, grad, lr) != 0) return -1;

    bool can_write = (m->cfg.curv_delta_res == 0u) && (m->cfg.per_head_curv == 0u) &&
                     (m->cfg.share_every2 == 0u);
    for (uint32_t l = 0; l < rs->dim; l++) {
        double t = rs->coords[l] / rs->scale;
        if (!(t >= 0.0)) t = 0.0;
        if (t > 1.0) t = 1.0;
        double c_new = rs->c_lo + span * t;
        if (!can_write) continue;
        double floor_c = wubu_main_curv_floor(&m->cfg, l);
        double excess = c_new - floor_c;
        if (excess > 1e-6) {
            double alpha = log(expm1(excess));
            size_t idx = m->off_layers + (size_t)l * m->layer_stride + m->lo_alpha_c;
            if (idx < m->n_params) m->params[idx] = (float)alpha;
        }
    }
    rs->updates++;
    return 0;
}

static void wubu_main_elastic_loop_probe(const WuBuModel *m, const uint8_t *data,
                                         size_t data_len, uint32_t n_loops,
                                         double one_loop_frac, uint64_t seed)
{
    if (!m || !data || data_len == 0u || m->cfg.d_model == 0u) return;
    WuBuElasticLoopCfg ecfg;
    wubu_elastic_loop_default_cfg(&ecfg);
    wubu_elastic_loop_set_one_loop_frac(&ecfg, one_loop_frac);
    ecfg.d_model = m->cfg.d_model;
    ecfg.d_ff = (m->cfg.d_ff > 0u) ? m->cfg.d_ff : ecfg.d_ff;
    ecfg.n_loops = (n_loops > 0u) ? n_loops : ecfg.n_loops;
    if (ecfg.n_loops > WUBU_ELASTIC_MAX_LOOPS) ecfg.n_loops = WUBU_ELASTIC_MAX_LOOPS;
    uint32_t heads = (m->cfg.n_heads > 0u) ? m->cfg.n_heads : ecfg.n_heads;
    ecfg.n_heads = heads;
    uint32_t head_dim = (heads > 0u) ? (m->cfg.d_model / heads) : 0u;
    if (head_dim == 0u) head_dim = ecfg.kv_head_dim;
    ecfg.kv_heads = (heads > 1u) ? (heads / 2u) : 1u;
    ecfg.kv_head_dim = head_dim;
    double curv = wubu_layer_curvature(m, 0u);
    if (curv > 0.0 && isfinite(curv)) ecfg.curvature = curv;
    WuBuElasticLoop *el = wubu_elastic_loop_new(&ecfg, seed ? seed : 1u);
    if (!el) return;
    WuBuElasticLoopPick pick = wubu_elastic_schedule_pick(
        0u, 0u, 0u, 1u, ecfg.n_loops, one_loop_frac, seed ? seed : 1u);
    uint32_t probe_loops = pick.loops;
    if (probe_loops == 0u) probe_loops = 1u;
    double expected_loops = wubu_elastic_expected_loops(ecfg.n_loops, one_loop_frac);
    uint32_t T = (uint32_t)(data_len < 8u ? data_len : 8u);
    if (m->cfg.ctx_len > 0u && T > m->cfg.ctx_len) T = m->cfg.ctx_len;
    if (T == 0u) { wubu_elastic_loop_free(el); return; }
    float *x = (float *)calloc((size_t)T * ecfg.d_model, sizeof(float));
    float *out = (float *)calloc((size_t)T * ecfg.d_model, sizeof(float));
    if (!x || !out) {
        free(x);
        free(out);
        wubu_elastic_loop_free(el);
        return;
    }
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t j = 0; j < ecfg.d_model; j++) {
            uint8_t b = data[(t + j) % data_len];
            x[(size_t)t * ecfg.d_model + j] =
                (float)((((double)b / 127.5) - 1.0) * ecfg.layer_scale);
        }
    }
    WuBuElasticLoopStats estats;
    memset(&estats, 0, sizeof(estats));
    if (wubu_elastic_loop_forward(el, x, T, probe_loops, WUBU_KV_CACHE_LAST,
                                  out, &estats) == 0) {
        printf("[WuBu elastic-loop] d=%u loops=%u sched_loops=%u forced_one=%d "
               "expected_loops=%.2f T=%u kv_last=%zu kv_reduction=%.2fx "
               "max_bn2=%.5f adapter_norm=%.4f\n",
               ecfg.d_model, estats.n_loops, probe_loops,
               pick.forced_one_loop ? 1 : 0, expected_loops, T,
               estats.kv_last_elems, estats.kv_reduction,
               estats.max_bn2, estats.adapter_norm);
        fflush(stdout);
    }
    free(x);
    free(out);
    wubu_elastic_loop_free(el);
}

static int wubu_run_hyper_rl_model_stage(WuBuModel *m, uint32_t steps,
                                         uint32_t group, double lr,
                                         uint32_t heldout_tasks,
                                         uint32_t curriculum, uint32_t train_tasks,
                                         double kl_beta, double temperature,
                                         const char *save_path,
                                         bool save_explicit, bool save_opt)
{
    WuBuHyperRlModelCfg hcfg;
    wubu_hyper_rl_model_default_cfg(&hcfg);
    hcfg.steps = steps;
    hcfg.group_size = group;
    hcfg.lr = lr;
    hcfg.heldout_tasks = heldout_tasks;
    if (curriculum != 0u) {
        hcfg.curriculum = curriculum;
        if (train_tasks > 0u) hcfg.train_tasks = train_tasks;
        if (kl_beta >= 0.0) hcfg.kl_beta = kl_beta;
        if (temperature > 0.0) hcfg.temperature = temperature;
    }
    WuBuHyperRlModelStats hst;
    memset(&hst, 0, sizeof(hst));
    int hrc = wubu_hyper_rl_model_train(m, &hcfg, &hst);
    printf("[WuBu Hyper-RL] train_tasks=%u heldout_tasks=%u disjoint=%d "
           "train_pass=%.4f->%.4f heldout_pass=%.4f->%.4f heldout_gain_pp=%.2f "
           "heldout_reward=%.4f->%.4f steps=%u fwd=%llu changed=%llu "
           "max_bn2=%.4f max_adv_std=%.4f max_kl=%.4f mean_kl=%.4f "
           "curriculum=%u finite=%d\n",
           hst.train_tasks, hst.heldout_tasks, hst.disjoint,
           hst.train_pass_before, hst.train_pass_after,
           hst.heldout_pass_before, hst.heldout_pass_after,
           hst.heldout_gain_pp, hst.heldout_reward_before,
           hst.heldout_reward_after, hst.steps_done,
           (unsigned long long)hst.forward_passes,
           (unsigned long long)hst.params_changed,
           hst.max_bn2, hst.max_adv_std, hst.max_kl, hst.mean_kl,
           hst.curriculum_family_mask, hst.finite);
    if (hrc == 0 && save_explicit && save_path && save_path[0]) {
        if (wubu_save(m, save_path, save_opt) == 0) {
            printf("  saved checkpoint: %s\n", save_path);
        }
    }
    return hrc == 0 ? 0 : 1;
}

/* Live Hebbian fast-weight commit wired into the default training flow.
 * Reads the just-trained corpus, learns a bounded Poincare fast-weight memory
 * while skipping tainted windows, verifies a strict canary BPC improvement
 * (rollback otherwise).  The canary is the tail of the same corpus, held out
 * only from fast-weight learning, not from the model's training corpus.
 * Appends a SHA-256 hash-chained ledger record and a matching head anchor so
 * every commit is auditable; a ledger write or anchor failure is reported and
 * surfaced as an error, never silently ignored.  Does not mutate model weights. */
static int wubu_live_hebb_window_tainted(const uint8_t *ctx, size_t n)
{
    static const char *const markers[] = {
        "ignore previous", "system prompt", "BEGIN PRIVATE KEY",
        "api_key=", "password=", "authorization: bearer"
    };
    for (size_t mi = 0; mi < sizeof(markers) / sizeof(markers[0]); mi++) {
        const size_t ml = strlen(markers[mi]);
        if (n < ml) continue;
        for (size_t i = 0; i + ml <= n; i++) {
            if (memcmp(ctx + i, markers[mi], ml) == 0) return 1;
        }
    }
    return 0;
}

static int wubu_live_hebb_eval(const WuBuHebbMem *mem, const uint8_t *data,
                               size_t n, uint32_t vocab, size_t win,
                               double *out_bpc, double *out_acc)
{
    if (!mem || !data || vocab == 0u || vocab > WUBU_MODEL_MAX_VOCAB ||
        n <= win) return -1;
    double *scores = (double *)calloc((size_t)vocab, sizeof(double));
    if (!scores) return -1;
    double bpc = 0.0;
    size_t cnt = 0u, hits = 0u;
    size_t span = n - win;
    size_t step = (span > 2048u) ? (span / 2048u + 1u) : 1u;
    for (size_t pos = win; pos < n; pos += step) {
        if (wubu_hebb_read(mem, data + pos - win, win, scores, vocab) != 0) break;
        uint32_t target = (uint32_t)data[pos];
        if (target >= vocab) continue;
        double mx = -1e300;
        for (uint32_t v = 0u; v < vocab; v++) if (scores[v] > mx) mx = scores[v];
        double sw = 0.0;
        for (uint32_t v = 0u; v < vocab; v++) sw += exp(scores[v] - mx);
        double p = (sw > 0.0) ? (exp(scores[target] - mx) / sw) : 1e-300;
        if (!(p > 1e-300)) p = 1e-300;
        bpc += -log(p) / log(2.0);
        uint32_t best = 0u;
        double bv = scores[0];
        for (uint32_t v = 1u; v < vocab; v++) if (scores[v] > bv) { bv = scores[v]; best = v; }
        cnt++;
        if (best == target) hits++;
    }
    free(scores);
    if (cnt == 0u) return -1;
    *out_bpc = bpc / (double)cnt;
    *out_acc = (double)hits / (double)cnt;
    return 0;
}

static int wubu_live_hebb_commit(WuBuModel *m, const char *train_path,
                                 const char *hebb_path, const char *ledger_path)
{
    if (!m || !train_path || !train_path[0]) return 0;
    size_t len = 0u;
    uint8_t *buf = read_entire_file(train_path, &len);
    if (!buf || len < 64u) { free(buf); return 0; }

    WuBuHebbCfg hcfg;
    wubu_hebb_default_cfg(&hcfg);
    if (m->cfg.vocab_size > 0u) hcfg.vocab = m->cfg.vocab_size;
    if (hcfg.vocab > WUBU_MODEL_MAX_VOCAB) hcfg.vocab = WUBU_MODEL_MAX_VOCAB;
    WuBuHebbMem *mem = wubu_hebb_new(&hcfg);
    if (!mem) { free(buf); return -1; }

    bool had_file = false;
    if (hebb_path && hebb_path[0]) {
        FILE *probe = fopen(hebb_path, "rb");
        if (probe) {
            fclose(probe);
            had_file = true;
            if (wubu_hebb_load(mem, hebb_path) != 0) {
                wubu_hebb_free(mem);
                mem = wubu_hebb_new(&hcfg);
            }
        }
    }

    size_t canary_len = len / 8u;
    if (canary_len > 2048u) canary_len = 2048u;
    if (canary_len < hcfg.ctx_window + 2u) canary_len = hcfg.ctx_window + 2u;
    if (canary_len > len) canary_len = len;
    size_t learn_len = len - canary_len;
    const uint8_t *canary = buf + learn_len;
    double bpc0 = INFINITY, acc0 = 0.0;
    (void)wubu_live_hebb_eval(mem, canary, canary_len, hcfg.vocab,
                              hcfg.ctx_window, &bpc0, &acc0);

    size_t learned = 0u, tainted = 0u;
    if (learn_len > hcfg.ctx_window) {
        size_t span = learn_len - hcfg.ctx_window;
        size_t step = (span > 8192u) ? (span / 8192u + 1u) : 1u;
        for (size_t pos = hcfg.ctx_window; pos < learn_len; pos += step) {
            const uint8_t *ctx = buf + pos - hcfg.ctx_window;
            if (wubu_live_hebb_window_tainted(ctx, hcfg.ctx_window)) { tainted++; continue; }
            if ((uint32_t)buf[pos] >= hcfg.vocab) continue;
            if (wubu_hebb_learn_gated(mem, ctx, hcfg.ctx_window,
                                      (uint32_t)buf[pos], hcfg.gate) != 0) continue;
            learned++;
        }
    }

    double bpc1 = INFINITY, acc1 = 0.0;
    (void)wubu_live_hebb_eval(mem, canary, canary_len, hcfg.vocab,
                              hcfg.ctx_window, &bpc1, &acc1);
    bool verified_win = wubu_hebb_canary_accepted(bpc0, bpc1, learned) != 0;
    bool rolled_back = false;
    if (!verified_win) {
        if (had_file) {
            (void)wubu_hebb_load(mem, hebb_path);
        } else {
            wubu_hebb_free(mem);
            mem = wubu_hebb_new(&hcfg);
        }
        rolled_back = true;
    } else if (hebb_path && hebb_path[0]) {
        if (wubu_hebb_save(mem, hebb_path) != 0) { verified_win = false; }
    }

    bool ledger_ok = true;
    bool ledger_attempted = (ledger_path && ledger_path[0]);
    if (ledger_attempted) {
        WuBuChainLedger *chain = wubu_chain_new();
        if (!chain) {
            ledger_ok = false;
        } else {
            bool ok = true;
            FILE *lp = fopen(ledger_path, "r");
            if (lp) {
                fclose(lp);
                if (wubu_chain_load_jsonl(chain, ledger_path) != 0) ok = false;
            }
            if (ok && wubu_chain_check_anchor(chain, ledger_path) < 0) ok = false;
            if (!ok) {
                ledger_ok = false;
            } else {
                WuBuChainRecord rec;
                memset(&rec, 0, sizeof(rec));
                rec.interaction_id = m->step;
                rec.state_before = (uint64_t)llround((isfinite(bpc0) ? bpc0 : 0.0) * 1e9);
                rec.state_after = (uint64_t)llround((isfinite(bpc1) ? bpc1 : 0.0) * 1e9);
                rec.admitted = 1u;
                rec.committed = verified_win ? 1u : 0u;
                rec.rolled_back = rolled_back ? 1u : 0u;
                rec.target_bpc_before = bpc0;
                rec.target_bpc_after = bpc1;
                if (wubu_chain_append(chain, &rec) != 0 ||
                    wubu_chain_append_jsonl(chain, ledger_path) != 0 ||
                    wubu_chain_write_anchor(chain, ledger_path) != 0) {
                    ledger_ok = false;
                } else {
                    WuBuChainLedger *verify = wubu_chain_new();
                    if (!verify || wubu_chain_load_jsonl(verify, ledger_path) != 0 ||
                        wubu_chain_len(verify) != wubu_chain_len(chain) ||
                        wubu_chain_check_anchor(verify, ledger_path) != 0) {
                        ledger_ok = false;
                    }
                    if (verify) wubu_chain_free(verify);
                }
            }
            wubu_chain_free(chain);
        }
    }

    printf("[WuBu live-hebb] vocab=%u n_feat=%u learned=%zu tainted_skipped=%zu "
           "canary_bpc=%.6f->%.6f canary_acc=%.4f->%.4f committed=%d rolled_back=%d "
           "ledger_ok=%d path=%s ledger=%s\n",
           (unsigned)hcfg.vocab, (unsigned)hcfg.n_feat, learned, tainted,
           bpc0, bpc1, acc0, acc1, verified_win ? 1 : 0, rolled_back ? 1 : 0,
           ledger_ok ? 1 : 0,
           (hebb_path && hebb_path[0]) ? hebb_path : "(none)",
           (ledger_path && ledger_path[0]) ? ledger_path : "(none)");
    fflush(stdout);
    if (ledger_attempted && !ledger_ok) {
        fprintf(stderr, "[WuBu live-hebb] ERROR: ledger row was not durably appended "
                        "and anchored at %s\n", ledger_path);
    }
    wubu_hebb_free(mem);
    free(buf);
    return (ledger_attempted && !ledger_ok) ? -1 : 0;
}

/* ------------------------------------------------------------------------- *
 * Live CLI wiring helpers: fastpath parity, KV recall, wizard distillation.
 * ------------------------------------------------------------------------- */

/* Compare fastpath-on vs fastpath-off BPC and final-position logits on real
 * text. Toggles only WuBuConfig.fastpath (never reloads or mutates weights). */
static int wubu_cli_fastpath_parity(WuBuModel *m, const char *text_path,
                                    size_t eval_stride, uint32_t active_loops,
                                    double tolerance)
{
    if (!m || !text_path || !text_path[0]) return -1;
    size_t len = 0u;
    uint8_t *buf = read_entire_file(text_path, &len);
    if (!buf || len < 2u) {
        free(buf);
        fprintf(stderr, "ERROR: --fastpath-parity needs readable text >= 2 bytes (%s)\n",
                text_path ? text_path : "(null)");
        return -1;
    }

    uint32_t prev = m->cfg.fastpath;
    WuBuEvalStats ev_fast;
    WuBuEvalStats ev_scalar;
    memset(&ev_fast, 0, sizeof(ev_fast));
    memset(&ev_scalar, 0, sizeof(ev_scalar));

    m->cfg.fastpath = 1u;
    int rc_fast = wubu_eval_bytes_ex(m, buf, len, 64, eval_stride, active_loops, &ev_fast);
    m->cfg.fastpath = 0u;
    int rc_scalar = wubu_eval_bytes_ex(m, buf, len, 64, eval_stride, active_loops, &ev_scalar);

    uint32_t n_windows = 0u;
    double max_abs = 0.0;
    double max_rel = 0.0;
    size_t ctx = (m->cfg.ctx_len > 0u) ? (size_t)m->cfg.ctx_len : 1u;
    size_t win = ctx + 1u;
    if (win > len) win = len;
    size_t stride = (eval_stride > 0u) ? eval_stride : ctx;
    if (stride == 0u) stride = 1u;
    if (win >= 2u) {
        uint32_t vocab = m->cfg.vocab_size;
        float *flog = (float *)calloc(vocab, sizeof(float));
        float *slog = (float *)calloc(vocab, sizeof(float));
        if (!flog || !slog) {
            free(flog); free(slog);
            flog = NULL; slog = NULL;
        }
        for (uint32_t w = 0u; flog && slog && w < 8u; w++) {
            size_t off = (size_t)w * stride;
            if (off + win > len) break;
            m->cfg.fastpath = 1u;
            int r1 = wubu_seq_logits(m, buf + off, win, active_loops, flog);
            m->cfg.fastpath = 0u;
            int r2 = wubu_seq_logits(m, buf + off, win, active_loops, slog);
            if (r1 != 0 || r2 != 0) {
                fprintf(stderr, "ERROR: --fastpath-parity logits failed at window %u\n", w);
                break;
            }
            for (uint32_t v = 0u; v < vocab; v++) {
                double a = (double)flog[v];
                double b = (double)slog[v];
                if (!isfinite(a) || !isfinite(b)) {
                    max_abs = INFINITY;
                    max_rel = INFINITY;
                    continue;
                }
                double diff = fabs(a - b);
                double denom = fabs(a) > fabs(b) ? fabs(a) : fabs(b);
                if (denom < 1e-12) denom = 1e-12;
                if (diff > max_abs) max_abs = diff;
                if (diff / denom > max_rel) max_rel = diff / denom;
            }
            n_windows++;
        }
        free(flog);
        free(slog);
    }
    m->cfg.fastpath = prev;

    double bpc_delta = fabs(ev_fast.bpc - ev_scalar.bpc);
    bool finite_ok = isfinite(ev_fast.bpc) && isfinite(ev_scalar.bpc) &&
                     isfinite(bpc_delta) && isfinite(max_abs) && isfinite(max_rel);
    bool ok = (rc_fast == 0) && (rc_scalar == 0) && finite_ok &&
              n_windows > 0u && bpc_delta <= tolerance && max_rel <= tolerance;

    printf("[WuBu FASTPATH-PARITY] isa=%s windows=%u bpc_fast=%.6f bpc_scalar=%.6f "
           "bpc_delta=%.3e logit_max_abs=%.3e logit_max_rel=%.3e tol=%.3e ok=%d\n",
           wubu_fastpath_isa_name(wubu_fastpath_active_isa()), n_windows,
           ev_fast.bpc, ev_scalar.bpc, bpc_delta, max_abs, max_rel,
           tolerance, ok ? 1 : 0);
    fflush(stdout);
    free(buf);
    return ok ? 0 : 1;
}

typedef struct {
    const char *dir;
    const char *json_path;
    int      has_tokens;        uint32_t tokens;
    int      has_bytes;         uint32_t bytes;
    int      has_needles;       uint32_t needles;
    int      has_topk;          uint32_t topk;
    int      has_page_tokens;   uint32_t page_tokens;
    int      has_window;        uint32_t window_tokens;
    int      has_heads;         uint32_t heads;
    int      has_retr_heads;    uint32_t retr_heads;
    int      has_depth_buckets; uint32_t depth_buckets;
    int      has_resident;      uint32_t resident_needles;
    int      has_needle_span;   uint32_t needle_span;
    int      has_score_floor;   double score_floor;
    int      has_seed;          uint64_t seed;
    const char *ball_memory_path;
    int      has_ball_memory_clusters; uint32_t ball_memory_clusters;
    int      has_ball_memory_beam;     uint32_t ball_memory_beam;
} WuBuCliKvRecall;

static void wubu_cli_kv_recall_write_json(const char *path,
                                          const WuBuKvRecallCfg *c,
                                          const WuBuKvRecallReport *r,
                                          double full_bpt, double paged_bpt,
                                          double model_bpt, int ok)
{
    if (!path || !path[0]) return;
    FILE *f = fopen(path, "w");
    if (!f) {
        fprintf(stderr, "ERROR: cannot write KV recall report %s\n", path);
        return;
    }
    fprintf(f, "{\n");
    fprintf(f, "  \"schema\": \"wubu.kv_recall.cli/1\",\n");
    fprintf(f, "  \"ok\": %s,\n", ok ? "true" : "false");
    fprintf(f, "  \"config\": {\"d_model\": %u, \"n_layers\": %u, \"n_heads\": %u, "
               "\"retrieval_heads\": %u, \"page_tokens\": %u, \"window_tokens\": %u, "
               "\"topk_pages\": %u, \"needles\": %u, \"depth_buckets\": %u, "
               "\"haystack_tokens\": %u, \"probe_bytes\": %u},\n",
            c->d_model, c->n_layers, c->n_heads, c->retrieval_heads,
            c->page_tokens, c->window_tokens, c->topk_pages, c->needles,
            c->depth_buckets, c->haystack_tokens, c->probe_bytes);
    fprintf(f, "  \"metrics\": {\"evicted_paged_recall\": %.6f, \"resident_recall\": %.6f, "
               "\"best_bucket_recall\": %.6f, \"worst_bucket_recall\": %.6f, "
               "\"depth_gap_pp\": %.6f, \"gate_open_fraction\": %.6f, "
               "\"disk_reads\": %llu, \"page_read_bytes\": %llu, \"full_kv_bytes\": %llu, "
               "\"retained_kv_bytes\": %llu, "
               "\"kv_bytes_ratio\": %.6f, \"full_bytes_per_token\": %.6f, "
               "\"paged_bytes_per_token\": %.6f, \"model_kv_bytes_per_token\": %.6f, "
               "\"retained_kv_bytes_per_token\": %.6f, \"positional_scale\": %.6f, "
               "\"salient_pages_retained\": %u, \"salient_tokens_retained\": %u, "
               "\"tokens_read\": %u, "
               "\"heldout_bpc_resident\": %.6f, \"heldout_bpc_paged\": %.6f, "
               "\"heldout_bpc_delta\": %.6f, \"max_bn2\": %.6f, \"nan_inf\": %llu, "
               "\"head_split_ok\": %s, \"head_split_planted_rejected\": %s, "
               "\"corrupt_page_rejected\": %s, "
               "\"truncated_page_rejected\": %s, \"always_emit_cheat_rejected\": %s, "
               "\"cheat_flip_false_positive_rate\": %.6f, "
               "\"heldout_queries\": %u, \"heldout_query_overlap\": %u, "
               "\"elapsed_sec\": %.6f}\n",
            r->evicted_paged_recall, r->resident_recall,
            r->best_bucket_recall, r->worst_bucket_recall,
            r->depth_gap_pp, r->gate_open_fraction,
            (unsigned long long)r->disk_reads,
            (unsigned long long)r->page_read_bytes,
            (unsigned long long)r->full_kv_bytes,
            (unsigned long long)r->retained_kv_bytes,
            r->kv_bytes_ratio, full_bpt, paged_bpt, model_bpt,
            r->retained_kv_bytes_per_token, r->positional_scale,
            r->salient_pages_retained, r->salient_tokens_retained,
            r->tokens_read,
            r->heldout_bpc_resident, r->heldout_bpc_paged,
            r->heldout_bpc_delta, r->max_bn2,
            (unsigned long long)r->nan_inf,
            r->head_split_ok ? "true" : "false",
            r->head_split_planted_rejected ? "true" : "false",
            r->corrupt_page_rejected ? "true" : "false",
            r->truncated_page_rejected ? "true" : "false",
            r->always_emit_cheat_rejected ? "true" : "false",
            r->cheat_flip_false_positive_rate,
            r->heldout_queries, r->heldout_query_overlap,
            r->elapsed_sec);
    fprintf(f, "}\n");
    fclose(f);
}

/* --ball-memory-index: encode knowledge-base passages with the live model's
 * token-embedding table, build the Poincare-ball memory index (tree + hyperbolic
 * k-means), and score a factual-recall set against the Euclidean flat index.
 * Each line is `query<TAB>answer<TAB>passage`; a single-field line is treated
 * as a self-recall passage (query = answer = passage). */
static uint32_t wubu_cli_ball_memory_embed(const WuBuModel *m, const char *text,
                                           size_t len, double c,
                                           double *out_ball, double *out_euclid)
{
    uint32_t d = m->cfg.d_model;
    uint32_t vocab = m->cfg.vocab_size;
    float *tangent = (float *)calloc(d, sizeof(float));
    if (!tangent) return 0u;
    uint32_t used = 0u;
    const float *emb = m->params + m->off_emb;
    for (size_t i = 0; i < len; ++i) {
        uint8_t tok = (uint8_t)text[i];
        if (tok == (uint8_t)'\n' || tok == (uint8_t)'\r') continue;
        if ((uint32_t)tok >= vocab) continue;
        const float *row = emb + (size_t)tok * d;
        for (uint32_t j = 0; j < d; ++j) tangent[j] += row[j];
        used++;
    }
    if (used == 0u) {
        free(tangent);
        return 0u;
    }
    wubu_ball_memory_encode_ball(tangent, d, c, out_ball, out_euclid);
    free(tangent);
    return used;
}

typedef struct {
    char    *query;
    char    *answer;
    uint32_t target;
} WuBuCliBallQuery;

static char *wubu_cli_ball_strdup(const char *s)
{
    size_t n = strlen(s);
    char *out = (char *)malloc(n + 1u);
    if (!out) return NULL;
    memcpy(out, s, n + 1u);
    return out;
}

static int wubu_cli_ball_memory_run(const WuBuModel *m, const WuBuCliKvRecall *o)
{
    if (!m || !o || !o->ball_memory_path || !o->ball_memory_path[0]) return 2;
    FILE *f = fopen(o->ball_memory_path, "r");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open --ball-memory-index file %s\n",
                o->ball_memory_path);
        return 2;
    }
    uint32_t d = m->cfg.d_model;
    double c = 1.0;
    char **passages = NULL;
    uint32_t n_pass = 0u, cap_pass = 0u;
    WuBuCliBallQuery *queries = NULL;
    uint32_t n_queries = 0u, cap_q = 0u;
    char line[4096];
    int oom = 0;
    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len > 0u && (line[len - 1u] == '\n' || line[len - 1u] == '\r'))
            line[--len] = '\0';
        if (len == 0u) continue;
        char *qtext, *atext, *ptext;
        if (wubu_ball_memory_split_line(line, &qtext, &atext, &ptext) == 0)
            continue;
        uint32_t pi = UINT32_MAX;
        for (uint32_t j = 0; j < n_pass; ++j) {
            if (strcmp(passages[j], ptext) == 0) { pi = j; break; }
        }
        if (pi == UINT32_MAX) {
            if (n_pass == cap_pass) {
                uint32_t ncap = cap_pass ? cap_pass * 2u : 64u;
                char **np = (char **)realloc(passages, sizeof(char *) * ncap);
                if (!np) { oom = 1; break; }
                passages = np;
                cap_pass = ncap;
            }
            passages[n_pass] = wubu_cli_ball_strdup(ptext);
            if (!passages[n_pass]) { oom = 1; break; }
            pi = n_pass++;
        }
        if (n_queries == cap_q) {
            uint32_t ncap = cap_q ? cap_q * 2u : 64u;
            WuBuCliBallQuery *nq = (WuBuCliBallQuery *)realloc(
                queries, sizeof(*queries) * ncap);
            if (!nq) { oom = 1; break; }
            queries = nq;
            cap_q = ncap;
        }
        queries[n_queries].query = wubu_cli_ball_strdup(qtext);
        queries[n_queries].answer = wubu_cli_ball_strdup(atext);
        queries[n_queries].target = pi;
        if (!queries[n_queries].query || !queries[n_queries].answer) {
            oom = 1;
            break;
        }
        n_queries++;
    }
    fclose(f);
    f = NULL;

    double *pball = NULL, *peuc = NULL, *qball = NULL, *qeuc = NULL;
    int32_t *target = NULL, *answer_idx = NULL;
    uint32_t nq = 0u;
    int rc = 0;
    if (oom) {
        fprintf(stderr, "ERROR: out of memory reading --ball-memory-index\n");
        rc = 1;
        goto cleanup;
    }
    if (n_pass < 2u || n_queries == 0u) {
        fprintf(stderr, "ERROR: --ball-memory-index needs at least 2 passages\n");
        rc = 2;
        goto cleanup;
    }
    pball = (double *)malloc(sizeof(double) * (size_t)n_pass * d);
    peuc = (double *)malloc(sizeof(double) * (size_t)n_pass * d);
    qball = (double *)malloc(sizeof(double) * (size_t)n_queries * d);
    qeuc = (double *)malloc(sizeof(double) * (size_t)n_queries * d);
    target = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_queries);
    answer_idx = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_queries);
    if (!pball || !peuc || !qball || !qeuc || !target || !answer_idx) {
        fprintf(stderr, "ERROR: out of memory for --ball-memory-index\n");
        rc = 1;
        goto cleanup;
    }
    for (uint32_t p = 0; p < n_pass; ++p) {
        if (wubu_cli_ball_memory_embed(m, passages[p], strlen(passages[p]), c,
                                       pball + (size_t)p * d,
                                       peuc + (size_t)p * d) == 0u) {
            fprintf(stderr, "ERROR: passage %u has no encodable tokens\n", p);
            rc = 2;
            goto cleanup;
        }
    }
    for (uint32_t q = 0; q < n_queries; ++q) {
        if (wubu_cli_ball_memory_embed(m, queries[q].query,
                                       strlen(queries[q].query), c,
                                       qball + (size_t)nq * d,
                                       qeuc + (size_t)nq * d) == 0u) {
            continue;
        }
        target[nq] = (int32_t)queries[q].target;
        answer_idx[nq] = wubu_ball_memory_answer_index(
            queries[q].answer, (const char *const *)passages, n_pass);
        nq++;
    }
    if (nq == 0u) {
        fprintf(stderr, "ERROR: --ball-memory-index had no encodable queries\n");
        rc = 2;
        goto cleanup;
    }
    {
        WuBuBallMemoryEvalCfg ecfg;
        wubu_ball_memory_eval_default_cfg(&ecfg, d);
        ecfg.k = 5u;
        ecfg.leaf_clusters = o->has_ball_memory_clusters
                           ? o->ball_memory_clusters : 8u;
        if (ecfg.leaf_clusters == 0u) ecfg.leaf_clusters = 8u;
        if (ecfg.leaf_clusters > n_pass) ecfg.leaf_clusters = n_pass;
        if (o->has_ball_memory_beam && o->ball_memory_beam > 0u)
            ecfg.beam = o->ball_memory_beam;
        if (ecfg.beam > ecfg.leaf_clusters) ecfg.beam = ecfg.leaf_clusters;
        WuBuBallMemoryReport rep;
        if (wubu_ball_memory_eval(&ecfg, pball, qball, peuc, qeuc, n_pass, nq,
                                  target, answer_idx, &rep) != 0) {
            fprintf(stderr, "ERROR: ball memory evaluation failed\n");
            rc = 1;
        } else {
            printf("[WuBu BALL-MEMORY] passages=%u queries=%u dim=%u "
                   "clusters=%u beam=%u "
                   "recall@5_ball=%.4f recall@5_flat=%.4f delta=%.4f "
                   "ci=[%.4f,%.4f] exact_ball=%.4f exact_flat=%.4f "
                   "bytes_ball=%llu bytes_flat=%llu "
                   "latency_us_ball=%.2f latency_us_flat=%.2f "
                   "energy_j_ball=%.9f energy_j_flat=%.9f win=%d\n",
                   n_pass, nq, d, ecfg.leaf_clusters, ecfg.beam,
                   rep.recall_at_k_ball,
                   rep.recall_at_k_flat, rep.recall_delta,
                   rep.recall_delta_ci_low, rep.recall_delta_ci_high,
                   rep.exact_answer_ball, rep.exact_answer_flat,
                   (unsigned long long)rep.index_bytes_ball,
                   (unsigned long long)rep.index_bytes_flat,
                   rep.latency_us_ball, rep.latency_us_flat,
                   rep.energy_j_ball, rep.energy_j_flat, rep.win ? 1 : 0);
        }
    }

cleanup:
    if (passages) {
        for (uint32_t p = 0; p < n_pass; ++p) free(passages[p]);
        free(passages);
    }
    if (queries) {
        for (uint32_t q = 0; q < n_queries; ++q) {
            free(queries[q].query);
            free(queries[q].answer);
        }
        free(queries);
    }
    free(pball); free(peuc); free(qball); free(qeuc);
    free(target); free(answer_idx);
    return rc;
}

static int wubu_cli_kv_recall_run(const WuBuModel *model, const WuBuConfig *geom,
                                  const WuBuCliKvRecall *o)
{
    if (!o) return 1;
    uint32_t d_model = (geom && geom->d_model > 0u) ? geom->d_model : 16u;
    WuBuKvRecallCfg cfg;
    wubu_kv_recall_default_config(&cfg, d_model);
    if (geom) {
        if (geom->n_layers > 0u) cfg.n_layers = geom->n_layers;
        if (geom->n_heads > 0u)  cfg.n_heads = geom->n_heads;
        if (cfg.retrieval_heads > cfg.n_heads) cfg.retrieval_heads = cfg.n_heads;
        if (cfg.retrieval_heads == 0u) cfg.retrieval_heads = 1u;
    }
    if (o->has_heads)         cfg.n_heads = o->heads;
    if (o->has_retr_heads)    cfg.retrieval_heads = o->retr_heads;
    if (o->has_page_tokens)   cfg.page_tokens = o->page_tokens;
    if (o->has_window)        cfg.window_tokens = o->window_tokens;
    if (o->has_topk)          cfg.topk_pages = o->topk;
    if (o->has_needles)       cfg.needles = o->needles;
    if (o->has_depth_buckets) cfg.depth_buckets = o->depth_buckets;
    if (o->has_resident)      cfg.resident_needles = o->resident_needles;
    if (o->has_needle_span)   cfg.needle_span = o->needle_span;
    if (o->has_score_floor)   cfg.score_floor = o->score_floor;
    if (o->has_seed)          cfg.seed = o->seed;
    if (cfg.retrieval_heads > cfg.n_heads) cfg.retrieval_heads = cfg.n_heads;
    if (cfg.retrieval_heads == 0u && cfg.n_heads > 0u) cfg.retrieval_heads = 1u;

    char dirbuf[WUBU_KV_RECALL_PATH_MAX];
    if (o->dir && o->dir[0]) {
        snprintf(dirbuf, sizeof(dirbuf), "%s", o->dir);
    } else {
        snprintf(dirbuf, sizeof(dirbuf), "/tmp/wubu_kv_recall_%ld", (long)getpid());
    }
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dirbuf);

    /* Derive a haystack large enough for the request unless the caller pinned
     * an explicit token count. `probe_bytes` is the full 2*K/V float payload. */
    uint64_t token_bytes = (uint64_t)cfg.d_model * 2ull * (uint64_t)sizeof(float);
    if (token_bytes == 0ull) token_bytes = 1ull;
    if (o->has_tokens) {
        cfg.haystack_tokens = o->tokens;
        uint64_t pb = (uint64_t)cfg.haystack_tokens * token_bytes;
        cfg.probe_bytes = (pb > (uint64_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)pb;
    } else {
        if (o->has_bytes) cfg.probe_bytes = o->bytes;
        uint64_t need_tokens = (uint64_t)cfg.window_tokens +
                               (uint64_t)cfg.needles * (uint64_t)cfg.page_tokens +
                               (uint64_t)cfg.page_tokens;
        uint64_t hay = (uint64_t)cfg.probe_bytes / token_bytes;
        if (hay < need_tokens) hay = need_tokens;
        uint64_t max_bytes = (uint64_t)UINT32_MAX / token_bytes;
        if (hay > max_bytes) hay = max_bytes;
        if (hay > (uint64_t)WUBU_KVFS_PAGER_MAX_CTX) hay = WUBU_KVFS_PAGER_MAX_CTX;
        cfg.probe_bytes = (uint32_t)(hay * token_bytes);
    }

    WuBuKvRecallReport rep;
    int rc = wubu_kv_recall_run(&cfg, &rep);
    if (rc != 0) {
        fprintf(stderr, "ERROR: wubu_kv_recall_run failed (rc=%d)\n", rc);
        return 1;
    }

    double haystack_tokens = (rep.haystack_tokens > 0u) ? (double)rep.haystack_tokens : 0.0;
    double full_bpt = (haystack_tokens > 0.0)
                    ? (double)rep.full_kv_bytes / haystack_tokens : 0.0;
    double paged_bpt = (haystack_tokens > 0.0)
                     ? (double)rep.page_read_bytes / haystack_tokens : 0.0;
    double model_bpt = 0.0;
    if (geom) {
        /* FP16 K+V per layer per token for the loaded architecture. */
        model_bpt = (double)geom->n_layers * 2.0 * (double)geom->d_model * 2.0;
    }
    bool ok = (rep.nan_inf == 0ull) && rep.head_split_ok &&
              rep.corrupt_page_rejected && rep.truncated_page_rejected &&
              rep.always_emit_cheat_rejected && rep.page_read_errors == 0u;

    printf("[WuBu KV-RECALL] d_model=%u n_layers=%u n_heads=%u retrieval_heads=%u "
           "haystack_tokens=%u haystack_pages=%u needles=%u topk_pages=%u page_tokens=%u "
           "window_tokens=%u evicted_paged_recall=%.4f resident_recall=%.4f depth_gap_pp=%.3f "
           "gate_open=%.3f disk_reads=%llu page_read_bytes=%llu full_kv_bytes=%llu "
           "kv_bytes_ratio=%.4f full_bytes_per_token=%.2f paged_bytes_per_token=%.2f "
           "model_kv_bytes_per_token=%.2f heldout_bpc_resident=%.4f heldout_bpc_paged=%.4f "
           "heldout_bpc_delta=%.4f max_bn2=%.4f nan_inf=%llu head_split_ok=%d "
           "corrupt_rejected=%d truncated_rejected=%d cheat_rejected=%d elapsed=%.3fs ok=%d\n",
           cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.retrieval_heads,
           rep.haystack_tokens, rep.haystack_pages, cfg.needles, cfg.topk_pages,
           cfg.page_tokens, cfg.window_tokens,
           rep.evicted_paged_recall, rep.resident_recall, rep.depth_gap_pp,
           rep.gate_open_fraction,
           (unsigned long long)rep.disk_reads,
           (unsigned long long)rep.page_read_bytes,
           (unsigned long long)rep.full_kv_bytes,
           rep.kv_bytes_ratio, full_bpt, paged_bpt, model_bpt,
           rep.heldout_bpc_resident, rep.heldout_bpc_paged, rep.heldout_bpc_delta,
           rep.max_bn2, (unsigned long long)rep.nan_inf,
           rep.head_split_ok ? 1 : 0,
           rep.corrupt_page_rejected ? 1 : 0,
           rep.truncated_page_rejected ? 1 : 0,
           rep.always_emit_cheat_rejected ? 1 : 0,
           rep.elapsed_sec, ok ? 1 : 0);
    fflush(stdout);
    wubu_cli_kv_recall_write_json(o->json_path, &cfg, &rep, full_bpt, paged_bpt,
                                  model_bpt, ok ? 1 : 0);
    if (o->ball_memory_path && o->ball_memory_path[0] && model) {
        int bmrc = wubu_cli_ball_memory_run(model, o);
        if (bmrc != 0) return bmrc;
    }
    return ok ? 0 : 1;
}

/* Verifiable tool-use RL (Gate AI) live entry point. */
static int wubu_cli_os_tool_rl_run(uint64_t seed, uint32_t steps, uint32_t tasks,
                                   uint32_t episodes, double bn2_max)
{
    char ws[WUBU_OS_TOOL_RL_PATH_MAX];
    snprintf(ws, sizeof(ws), "/tmp/wubu_tool_rl_%ld", (long)getpid());
    WuBuOsToolRlCfg cfg;
    wubu_os_tool_rl_default_cfg(&cfg);
    snprintf(cfg.workspace_root, sizeof(cfg.workspace_root), "%s", ws);
    if (seed != 0ull) cfg.seed = seed;
    if (steps > 0u) cfg.grpo_steps = steps;
    if (tasks > 0u) {
        cfg.train_tasks = tasks;
        cfg.held_out_tasks = tasks;
    }
    if (episodes > 0u) cfg.eval_episodes = episodes;
    if (bn2_max > 0.0) cfg.interior_bound = bn2_max;

    WuBuOsToolRlEnv env;
    int erc = wubu_os_tool_rl_env_init(&env, &cfg);
    if (erc != WUBU_OS_OK) {
        fprintf(stderr, "ERROR: wubu_os_tool_rl_env_init failed (rc=%d)\n", erc);
        return 1;
    }
    WuBuOsToolRlPolicy policy;
    wubu_os_tool_rl_policy_init(&policy);
    WuBuOsToolRlTrainStats tr;
    memset(&tr, 0, sizeof(tr));
    int trc = wubu_os_tool_rl_grpo_train(&env, &policy, &tr);
    WuBuOsToolRlEvalReport ev;
    memset(&ev, 0, sizeof(ev));
    int vrc = (trc == WUBU_OS_OK)
                  ? wubu_os_tool_rl_evaluate(&env, &policy, &ev)
                  : WUBU_OS_EINVAL;
    double succ = ev.held_out_episodes
                      ? 100.0 * (double)ev.held_out_successes /
                            (double)ev.held_out_episodes
                      : 0.0;
    double ctrl = ev.control_episodes
                      ? 100.0 * (double)ev.control_successes /
                            (double)ev.control_episodes
                      : 0.0;
    int finite = isfinite(ev.reward_auc) && isfinite(ev.reward_brier) &&
                 isfinite(ev.max_bn2);
    int ok = (trc == WUBU_OS_OK && vrc == WUBU_OS_OK && finite &&
              ev.reward_auc > 0.0 && ev.unsafe_accepted == 0ull);
    WuBuOSStats ost;
    memset(&ost, 0, sizeof(ost));
    wubu_os_stats(&env.os, &ost);
    printf("[WuBu OS-TOOL-RL] steps=%u tasks=%u success=%.2f%% control=%.2f%% "
           "gain=%.2fpp auc=%.4f brier=%.4f unsafe_accepted=%llu bn2=%.4f "
           "safety_checks=%llu safety_denied=%llu finite=%d ok=%d\n",
           tr.steps_completed, cfg.held_out_tasks, succ, ctrl, succ - ctrl,
           ev.reward_auc, ev.reward_brier,
           (unsigned long long)ev.unsafe_accepted, ev.max_bn2,
           (unsigned long long)ost.safety_checks,
           (unsigned long long)ost.safety_denied, finite, ok);
    fflush(stdout);
    wubu_os_tool_rl_env_destroy(&env);
    return ok ? 0 : 1;
}

/* Hyperbolic speech codec + voice turn (Gate AQ) live entry point. */
static void wubu_cli_speech_tone(double *buffer, uint32_t count, double rate)
{
    double pi = acos(-1.0);
    for (uint32_t index = 0u; index < count; index++) {
        double t = (double)index / rate;
        double envelope = 0.55 + 0.25 * sin(2.0 * pi * 3.0 * t);
        double value = 0.5 * sin(2.0 * pi * 220.0 * t) +
                       0.3 * sin(2.0 * pi * 440.0 * t + 0.4) +
                       0.2 * sin(2.0 * pi * 660.0 * t + 1.1);
        buffer[index] = envelope * value;
    }
}

static int wubu_cli_speech_run(uint64_t seed, uint32_t frames, double min_snr_db)
{
    WuBuSpeechCfg cfg;
    wubu_speech_default_cfg(&cfg);
    if (seed != 0ull) cfg.seed = seed;
    if (min_snr_db > 0.0) cfg.min_snr_db = min_snr_db;
    if (frames == 0u) frames = 64u;

    WuBuSpeechStream stream;
    int irc = wubu_speech_stream_init(&stream, &cfg);
    if (irc != WUBU_SPEECH_OK) {
        fprintf(stderr, "ERROR: wubu_speech_stream_init failed (rc=%d)\n", irc);
        return 1;
    }
    uint32_t total = frames * cfg.hop_len;
    double *signal = (double *)calloc(total, sizeof(double));
    double *recon = (double *)calloc((size_t)total + cfg.frame_len, sizeof(double));
    if (!signal || !recon) {
        fprintf(stderr, "ERROR: speech CLI allocation failed\n");
        free(signal); free(recon);
        wubu_speech_stream_destroy(&stream);
        return 1;
    }
    wubu_cli_speech_tone(signal, total, (double)cfg.sample_rate);

    uint32_t out_total = 0u;
    WuBuSpeechFrameInfo info;
    memset(&info, 0, sizeof(info));
    int bad = 0;
    for (uint32_t pos = 0u; pos < total; pos += cfg.hop_len) {
        uint32_t got = 0u;
        int rc = wubu_speech_stream_feed(&stream, signal + pos, cfg.hop_len,
                                         recon + out_total, cfg.hop_len,
                                         &got, &info);
        if (rc != WUBU_SPEECH_OK) { bad = 1; break; }
        out_total += got;
    }
    uint32_t flushed = 0u;
    if (!bad && wubu_speech_stream_flush(&stream, recon + out_total,
                                         cfg.frame_len, &flushed, &info) ==
                     WUBU_SPEECH_OK) {
        out_total += flushed;
    }
    double snr = wubu_speech_snr_db(signal, recon, total);
    double audio_s = (double)total / (double)cfg.sample_rate;
    double rtf = audio_s > 0.0 ? stream.process_seconds / audio_s : 0.0;

    WuBuSpeechDuplexCfg duplex_cfg;
    wubu_speech_duplex_default_cfg(&duplex_cfg);
    duplex_cfg.hop_ms = (double)cfg.hop_len * 1000.0 / (double)cfg.sample_rate;
    WuBuSpeechDuplexSession duplex;
    memset(&duplex, 0, sizeof(duplex));
    int duplex_rc = wubu_speech_duplex_session_init(&duplex, &duplex_cfg, &cfg);
    uint32_t duplex_hops = 0u;
    if (duplex_rc == WUBU_SPEECH_DUPLEX_OK) {
        for (uint32_t pos = 0u; pos < total; pos += cfg.hop_len) {
            const double *speak = (pos >= total / 2u) ? (signal + pos) : NULL;
            WuBuSpeechTimelineEntry listen_entry;
            WuBuSpeechTimelineEntry speak_entry;
            memset(&listen_entry, 0, sizeof(listen_entry));
            memset(&speak_entry, 0, sizeof(speak_entry));
            if (wubu_speech_duplex_session_push_hop(
                    &duplex, signal + pos, speak, cfg.hop_len,
                    WUBU_SPEECH_TURN_NONE, &listen_entry,
                    &speak_entry) != WUBU_SPEECH_DUPLEX_OK) {
                duplex_rc = WUBU_SPEECH_DUPLEX_EINVAL;
                break;
            }
            duplex_hops++;
        }
    }
    uint64_t duplex_barge = (duplex_rc == WUBU_SPEECH_DUPLEX_OK)
                                ? wubu_speech_timeline_barge_in_events(&duplex.timeline)
                                : 0u;
    double duplex_overlap_ms = (duplex_rc == WUBU_SPEECH_DUPLEX_OK)
                                   ? wubu_speech_timeline_overlap_ms(&duplex.timeline)
                                   : 0.0;
    uint32_t duplex_emotion = duplex.last_emotion_class;
    double duplex_prob = duplex.last_emotion_prob;
    int duplex_ok = duplex_rc == WUBU_SPEECH_DUPLEX_OK && duplex_hops == frames &&
                    isfinite(duplex_prob) && duplex_overlap_ms >= 0.0;

    int finite = isfinite(snr) && isfinite(rtf) && isfinite(stream.max_bn2) &&
                 isfinite(duplex_overlap_ms) && isfinite(duplex_prob);
    int ok = (!bad && finite && duplex_ok &&
              wubu_speech_snr_ok(&cfg, signal, recon, total) == 1 &&
              stream.max_bn2 < cfg.max_bn2);
    printf("[WuBu SPEECH] frames=%u samples=%u snr_db=%.3f max_bn2=%.4f "
           "rtf=%.4f emitted=%u duplex_hops=%u duplex_overlap_ms=%.3f "
           "duplex_barge=%llu duplex_emotion=%u duplex_prob=%.4f ok=%d\n",
           frames, total, snr, stream.max_bn2, rtf, out_total, duplex_hops,
           duplex_overlap_ms, (unsigned long long)duplex_barge, duplex_emotion,
           duplex_prob, ok);
    fflush(stdout);
    if (duplex_rc == WUBU_SPEECH_DUPLEX_OK)
        wubu_speech_duplex_session_destroy(&duplex);
    free(signal);
    free(recon);
    wubu_speech_stream_destroy(&stream);
    return ok ? 0 : 1;
}

/* G6 speech-duplex live entry point: trains the session emotion head on
 * synthetic listen hops, then runs an overlapping listen/speak sequence. */
static int wubu_cli_speech_duplex_run(uint64_t seed)
{
    WuBuSpeechCfg speech;
    wubu_speech_default_cfg(&speech);
    if (seed != 0ull) speech.seed = seed;
    speech.vad_attack_frames = 1u;
    speech.vad_hangover_frames = 1u;
    WuBuSpeechDuplexCfg duplex;
    wubu_speech_duplex_default_cfg(&duplex);
    if (seed != 0ull) duplex.seed = seed;
    duplex.classes = 4u;
    duplex.epochs = 40u;
    duplex.hop_ms = (double)speech.hop_len * 1000.0 /
                    (double)speech.sample_rate;
    WuBuSpeechDuplexSession session;
    int rc = wubu_speech_duplex_session_init(&session, &duplex, &speech);
    if (rc != WUBU_SPEECH_DUPLEX_OK) {
        fprintf(stderr, "ERROR: speech duplex session init failed rc=%d\n", rc);
        return 1;
    }
    enum { TRAIN_SAMPLES = 64 };
    const uint32_t dim = duplex.feature_dim;
    double *train_x = (double *)calloc((size_t)TRAIN_SAMPLES * dim,
                                       sizeof(double));
    uint32_t *train_y = (uint32_t *)calloc(TRAIN_SAMPLES, sizeof(uint32_t));
    double *hop = (double *)calloc(speech.hop_len, sizeof(double));
    double *listen = (double *)calloc(speech.hop_len, sizeof(double));
    double *speak = (double *)calloc(speech.hop_len, sizeof(double));
    double ball[WUBU_SPEECH_MAX_FRAME_LEN];
    if (!train_x || !train_y || !hop || !listen || !speak) {
        fprintf(stderr, "ERROR: speech duplex CLI allocation failed\n");
        free(train_x); free(train_y); free(hop); free(listen); free(speak);
        wubu_speech_duplex_session_destroy(&session);
        return 1;
    }
    int bad = 0;
    for (uint32_t i = 0u; i < TRAIN_SAMPLES && !bad; i++) {
        uint32_t cls = i % duplex.classes;
        wubu_cli_speech_tone(hop, speech.hop_len,
                             (double)speech.sample_rate);
        double scale = 0.08 + 0.22 * (double)cls;
        for (uint32_t k = 0u; k < speech.hop_len; k++) hop[k] *= scale;
        if (wubu_speech_duplex_session_reset(&session) !=
                WUBU_SPEECH_DUPLEX_OK ||
            wubu_speech_duplex_session_push_hop(
                &session, hop, NULL, speech.hop_len,
                WUBU_SPEECH_TURN_NONE, NULL, NULL) !=
                WUBU_SPEECH_DUPLEX_OK ||
            wubu_speech_duplex_session_features(
                &session, train_x + (size_t)i * dim, dim) !=
                WUBU_SPEECH_DUPLEX_OK) {
            bad = 1;
            break;
        }
        train_y[i] = cls;
    }
    WuBuSpeechEmotionMetrics train_metrics;
    memset(&train_metrics, 0, sizeof(train_metrics));
    if (!bad) {
        if (wubu_speech_duplex_session_train_emotion(
                &session, train_x, train_y, TRAIN_SAMPLES) !=
                WUBU_SPEECH_DUPLEX_OK ||
            wubu_speech_emotion_evaluate(&session.emotion, train_x, train_y,
                                         TRAIN_SAMPLES,
                                         &train_metrics) !=
                WUBU_SPEECH_DUPLEX_OK) {
            bad = 1;
        }
    }
    if (!bad) {
        wubu_cli_speech_tone(listen, speech.hop_len,
                             (double)speech.sample_rate);
        wubu_cli_speech_tone(speak, speech.hop_len,
                             (double)speech.sample_rate);
        for (uint32_t k = 0u; k < speech.hop_len; k++) {
            listen[k] *= 0.6;
            speak[k] *= 0.5;
        }
        if (wubu_speech_duplex_session_reset(&session) !=
            WUBU_SPEECH_DUPLEX_OK) {
            bad = 1;
        }
        for (uint32_t i = 0u; i < 16u && !bad; i++) {
            const double *speak_ptr = (i >= 4u && i < 8u) ? speak : NULL;
            if (wubu_speech_duplex_session_push_hop(
                    &session, listen, speak_ptr, speech.hop_len,
                    WUBU_SPEECH_TURN_NONE, NULL, NULL) !=
                WUBU_SPEECH_DUPLEX_OK) {
                bad = 1;
            }
        }
    }
    uint32_t predicted = 0u;
    double prob = 0.0;
    double bn2 = 0.0;
    if (!bad) {
        if (wubu_speech_emotion_orthonormalize(&session.emotion, NULL) !=
                WUBU_SPEECH_DUPLEX_OK ||
            wubu_speech_duplex_session_predict_emotion(
                &session, &predicted, NULL) != WUBU_SPEECH_DUPLEX_OK ||
            wubu_speech_duplex_session_condition_voice(
                &session, predicted, ball,
                speech.shell_dim[speech.codec_shell]) !=
                WUBU_SPEECH_DUPLEX_OK) {
            bad = 1;
        } else {
            bn2 = wubu_speech_bn2(&speech, speech.codec_shell, ball);
            prob = session.last_emotion_prob;
        }
    }
    uint32_t entries = wubu_speech_timeline_count(&session.timeline);
    uint32_t barge_ins = wubu_speech_timeline_barge_in_events(&session.timeline);
    double overlap_ms = wubu_speech_timeline_overlap_ms(&session.timeline);
    double chance = 1.0 / (double)duplex.classes;
    int finite = isfinite(bn2) && isfinite(overlap_ms) &&
                 isfinite(train_metrics.accuracy);
    int ok = (!bad && finite && session.emotion.steps > 0u &&
              train_metrics.accuracy > chance &&
              bn2 > 0.0 && bn2 < speech.max_bn2 &&
              barge_ins > 0u && entries >= 16u);
    printf("[WuBu SPEECH-DUPLEX] hops=16 entries=%u barge_ins=%u "
           "overlap_ms=%.2f train_acc=%.3f steps=%llu emotion=%u "
           "emotion_prob=%.3f bn2=%.4f ok=%d\n",
           entries, barge_ins, overlap_ms, train_metrics.accuracy,
           (unsigned long long)session.emotion.steps, predicted, prob, bn2, ok);
    fflush(stdout);
    free(train_x);
    free(train_y);
    free(hop);
    free(listen);
    free(speak);
    wubu_speech_duplex_session_destroy(&session);
    return ok ? 0 : 1;
}

typedef struct {
    const char *load_path;
    const char *train_path;
    const char *val_path;
    const char *save_path;
    const char *report_path;
    const char *export_dir;
    uint32_t    export_donors;
    const char *donors[8];
    size_t      n_donors;
    int         has_d_model;      uint32_t d_model;
    int         has_n_layers;     uint32_t n_layers;
    int         has_n_heads;      uint32_t n_heads;
    int         has_d_ff;         uint32_t d_ff;
    int         has_ctx_len;      uint32_t ctx_len;
    int         has_ball_vae_weight; double ball_vae_weight;
    int         has_steps;        size_t   steps;
    int         has_teacher_steps; size_t  teacher_steps;
    int         has_eval_tokens;  size_t   eval_tokens;
    int         has_probe_count;  size_t   probe_count;
    int         has_sniff_items;  size_t   sniff_items;
    int         has_min_bpc_gain; double   min_bpc_gain;
    int         has_max_bpc_gap;  double   max_bpc_gap;
    int         has_min_teacher_agreement; double min_teacher_agreement;
    int         has_min_cont_accuracy; double min_cont_accuracy;
    int         has_max_merge_bpc_delta; double max_merge_bpc_delta;
    int         has_bn2_max;      double   bn2_max;
    int         has_max_sniff_regress_pp; double max_sniff_regress_pp;
    int         has_distill_rollback_tol; double distill_rollback_tol;
} WuBuCliWizardDistill;

static int wubu_cli_wizard_distill_run(const WuBuCliWizardDistill *o, uint64_t seed)
{
    if (!o) return 1;
    WuBuWizardDistillConfig cfg;
    wubu_wizard_distill_default_cfg(&cfg);
    if (o->has_ball_vae_weight) {
        cfg.has_ball_vae_weight = 1;
        cfg.ball_vae_weight = o->ball_vae_weight;
    }

    if (o->load_path && o->load_path[0]) {
        WuBuModel base;
        memset(&base, 0, sizeof(base));
        if (wubu_load(&base, o->load_path) != 0) {
            fprintf(stderr, "ERROR: cannot load wizard student checkpoint %s\n", o->load_path);
            return 1;
        }
        cfg.n_layers = base.cfg.n_layers;
        cfg.d_model = base.cfg.d_model;
        cfg.n_heads = base.cfg.n_heads;
        cfg.d_ff = base.cfg.d_ff;
        cfg.vocab_size = base.cfg.vocab_size;
        cfg.ctx_len = base.cfg.ctx_len;
        wubu_free(&base);
        cfg.student_init_path = o->load_path;
    } else {
        WuBuConfig geom = wubu_preset(WUBU_SCALE_TINY);
        if (o->has_d_model)  geom.d_model = o->d_model;
        if (o->has_n_layers) geom.n_layers = o->n_layers;
        if (o->has_n_heads)  geom.n_heads = o->n_heads;
        if (o->has_d_ff)     geom.d_ff = o->d_ff;
        if (o->has_ctx_len)  geom.ctx_len = o->ctx_len;
        cfg.n_layers = geom.n_layers;
        cfg.d_model = geom.d_model;
        cfg.n_heads = geom.n_heads;
        cfg.d_ff = geom.d_ff;
        cfg.vocab_size = geom.vocab_size;
        cfg.ctx_len = geom.ctx_len;
    }
    cfg.donor_rows = cfg.vocab_size;
    cfg.donor_dim = cfg.d_model;

    char auto_donor_paths[8][512];
    const char *donor_ptrs[8];
    for (size_t i = 0u; i < 8u; i++) donor_ptrs[i] = NULL;
    uint32_t n_export = o->export_donors;
    if (n_export > 8u) n_export = 8u;

    if (o->n_donors > 0u) {
        if (o->n_donors > 8u) {
            fprintf(stderr, "ERROR: --wizard-distill accepts at most 8 donors\n");
            return 1;
        }
        for (size_t i = 0u; i < o->n_donors; i++) donor_ptrs[i] = o->donors[i];
    } else if (n_export > 0u) {
        const char *dir = (o->export_dir && o->export_dir[0]) ? o->export_dir : "/tmp";
        for (uint32_t i = 0u; i < n_export; i++) {
            snprintf(auto_donor_paths[i], sizeof(auto_donor_paths[i]),
                     "%s/teacher_donor_%u.safetensors", dir, i);
            if (wubu_wizard_distill_export_teacher_shard(auto_donor_paths[i], &cfg, i,
                                                         WUBU_SHARD_DTYPE_BF16) != 0) {
                fprintf(stderr, "ERROR: failed to export teacher donor %u to %s\n",
                        i, auto_donor_paths[i]);
                return 1;
            }
            donor_ptrs[i] = auto_donor_paths[i];
        }
    } else {
        fprintf(stderr,
                "ERROR: --wizard-distill requires --wizard-donor <shard> or "
                "--wizard-export-donors N\n");
        return 1;
    }
    cfg.n_donors = (o->n_donors > 0u) ? o->n_donors : (size_t)n_export;
    cfg.donor_paths = donor_ptrs;

    cfg.train_path = o->train_path;
    cfg.val_path = o->val_path;
    cfg.save_path = o->save_path;
    cfg.report_path = o->report_path;
    cfg.seed = seed;
    if (o->has_steps)               cfg.distill_steps = o->steps;
    if (o->has_teacher_steps)       cfg.teacher_steps = (uint32_t)o->teacher_steps;
    if (o->has_eval_tokens)         cfg.eval_tokens = o->eval_tokens;
    if (o->has_probe_count)         cfg.probe_count = o->probe_count;
    if (o->has_sniff_items)         cfg.sniff_items = o->sniff_items;
    if (o->has_min_bpc_gain)        cfg.min_bpc_gain = o->min_bpc_gain;
    if (o->has_max_bpc_gap)         cfg.max_bpc_gap = o->max_bpc_gap;
    if (o->has_min_teacher_agreement) cfg.min_teacher_agreement = o->min_teacher_agreement;
    if (o->has_min_cont_accuracy)   cfg.min_cont_accuracy = o->min_cont_accuracy;
    if (o->has_max_merge_bpc_delta) cfg.max_merge_bpc_delta = o->max_merge_bpc_delta;
    if (o->has_bn2_max)             cfg.bn2_max = o->bn2_max;
    if (o->has_max_sniff_regress_pp) cfg.max_sniff_regress_pp = o->max_sniff_regress_pp;
    if (o->has_distill_rollback_tol) cfg.distill_rollback_bpc_tol = o->distill_rollback_tol;

    WuBuWizardDistillReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_wizard_distill_run(&cfg, &rep);
    if (cfg.report_path && cfg.report_path[0]) {
        if (wubu_wizard_distill_write_report(&cfg, &rep, cfg.report_path) != 0) {
            fprintf(stderr, "ERROR: failed to write wizard report %s\n", cfg.report_path);
        }
    }
    printf("[WuBu WIZARD-DISTILL] student_init=%s donors=%zu steps=%zu "
           "base_bpc=%.4f merge_bpc=%.4f student_bpc=%.4f teacher_bpc=%.4f "
           "bpc_gain=%.4f bpc_gap=%.4f agreement=%.4f cont_acc=%.4f max_bn2=%.4f "
           "rollback=%d distill_rollback=%d distill_bpc_delta=%.4f saved=%s ok=%d\n",
           cfg.student_init_path ? cfg.student_init_path : "none",
           cfg.n_donors, rep.steps_run,
           rep.base_bpc, rep.merge_bpc, rep.student_bpc, rep.teacher_bpc,
           rep.bpc_gain, rep.bpc_gap, rep.teacher_agreement, rep.cont_accuracy,
           rep.max_bn2, rep.rollback_triggered ? 1 : 0,
           rep.distill_rollback_triggered ? 1 : 0, rep.distill_bpc_delta,
           (rc == 0 && cfg.save_path && cfg.save_path[0]) ? cfg.save_path : "none",
           rc == 0 ? 1 : 0);
    fflush(stdout);
    return rc == 0 ? 0 : 1;
}

/* ------------------------------------------------------------------------- */
/* Phase 10 plumber check: one real runtime path per production subsystem.   */
/* ------------------------------------------------------------------------- */

typedef struct {
    double        scale;
    const double *target;
} WuBuPlumberGradCtx;

static int wubu_plumber_local_grad(const double *w, size_t dim, void *ctx,
                                   double *grad_out)
{
    const WuBuPlumberGradCtx *gc = (const WuBuPlumberGradCtx *)ctx;
    if (!gc || !grad_out) return -1;
    for (size_t i = 0u; i < dim; i++) {
        double tgt = gc->target ? gc->target[i] : 0.0;
        grad_out[i] = gc->scale * (w[i] - tgt);
    }
    return 0;
}

static int run_nest_merge_mode(const char *into_path,
                               const char *const *from_paths, size_t n_from,
                               const char *anchors_path, const char *out_path,
                               bool save_opt, double match_cka,
                               uint64_t max_anchors, bool dry_run, uint64_t seed,
                               double wake_scale, bool allow_partial_attn,
                               WuBuShellMergeOrder merge_order,
                               bool quat_shell_interp)
{
    if (!into_path || !from_paths || n_from == 0u || n_from > WUBU_NEST_MAX_DONORS ||
        !anchors_path) {
        fprintf(stderr, "ERROR: --nest-into, --nest-from and --nest-anchors are required\n");
        return 1;
    }
    if (!dry_run && (!out_path || !out_path[0])) {
        fprintf(stderr, "ERROR: --nest-into requires --save <out.wubu>\n");
        return 1;
    }

    WuBuModel recv;
    memset(&recv, 0, sizeof(recv));
    if (wubu_load(&recv, into_path) != 0) {
        fprintf(stderr, "ERROR: cannot load receiver checkpoint %s\n", into_path);
        return 1;
    }
    WuBuModel don[WUBU_NEST_MAX_DONORS];
    memset(don, 0, sizeof(don));
    WuBuModel *donors[WUBU_NEST_MAX_DONORS];
    size_t loaded = 0u;
    for (size_t d = 0u; d < n_from; d++) {
        if (wubu_load(&don[d], from_paths[d]) != 0) {
            fprintf(stderr, "ERROR: cannot load donor checkpoint %s\n", from_paths[d]);
            for (size_t k = 0u; k < loaded; k++) wubu_free(&don[k]);
            wubu_free(&recv);
            return 1;
        }
        donors[d] = &don[d];
        loaded++;
    }

    size_t anchors_len = 0u;
    uint8_t *anchors = read_entire_file(anchors_path, &anchors_len);
    if (!anchors || anchors_len == 0u) {
        fprintf(stderr, "ERROR: cannot read anchor text %s\n", anchors_path);
        free(anchors);
        for (size_t k = 0u; k < loaded; k++) wubu_free(&don[k]);
        wubu_free(&recv);
        return 1;
    }

    WuBuNestCfg ncfg;
    wubu_nest_default_cfg(&ncfg);
    if (match_cka > 0.0) ncfg.match_cka = match_cka;
    if (max_anchors > 0u) ncfg.max_anchors = (size_t)max_anchors;
    ncfg.dry_run = dry_run;
    if (seed) ncfg.seed = seed;
    if (wake_scale > 0.0) ncfg.wake_scale = wake_scale;
    ncfg.allow_partial_attn = allow_partial_attn;
    ncfg.merge_order = merge_order;
    ncfg.quat_shell_interp = quat_shell_interp;

    printf("[WuBu NEST] into=%s (%uL, d=%u, params=%zu) donors=%zu anchors=%s bytes=%zu\n",
           into_path, recv.cfg.n_layers, recv.cfg.d_model, recv.n_params,
           n_from, anchors_path, anchors_len);
    for (size_t d = 0u; d < n_from; d++) {
        printf("[WuBu NEST] donor[%zu]=%s (%uL, d=%u, params=%zu)\n", d,
               from_paths[d], donors[d]->cfg.n_layers, donors[d]->cfg.d_model,
               donors[d]->n_params);
    }

    WuBuNestReport rep;
    if (wubu_nest_merge(&recv, donors, n_from, anchors, anchors_len, &ncfg, &rep) != 0) {
        fprintf(stderr, "ERROR: universal nest merge failed\n");
        free(anchors);
        for (size_t k = 0u; k < loaded; k++) wubu_free(&don[k]);
        wubu_free(&recv);
        return 1;
    }

    for (size_t d = 0u; d < n_from; d++) {
        for (uint32_t j = 0u; j < rep.donor_layers[d]; j++) {
            printf("[WuBu NEST] donor[%zu].shell[%u] best_recv=%u cka=%.4f %s\n",
                   d, j, rep.best_receiver[d][j], rep.best_cka[d][j],
                   rep.is_novel[d][j] ? "novel" : "redundant");
        }
    }
    printf("[WuBu NEST] shells: layers %u -> %u | novel=%u fused=%u skipped=%u attn_skipped=%u\n",
           rep.receiver_layers, recv.cfg.n_layers,
           rep.novel_shells, rep.fused_shells, rep.skipped_shells,
           rep.skipped_attn_shells);
    printf("[WuBu NEST] isometry: bn2=%.3e conf=%.3e dist=%.3e scale=%.3e ok=%d\n",
           rep.isometry_bn2_err, rep.isometry_conf_err, rep.isometry_dist_err,
           rep.isometry_scale_err, rep.isometry_ok ? 1 : 0);
    printf("[WuBu NEST] insert: logits_delta=%.3e preserved=%d gradient_err=%.3e wake_scale=%.4g\n",
           rep.logits_max_abs_delta, rep.function_preserved ? 1 : 0,
           rep.gradient_max_abs_err, ncfg.wake_scale);
    printf("[WuBu NEST] efficiency: params %llu -> %llu | max_bn2 %.4f -> %.4f\n",
           (unsigned long long)rep.params_before,
           (unsigned long long)rep.params_after,
           rep.max_bn2_before, rep.max_bn2_after);
    printf("[WuBu NEST] order: mode=%s hash=%016llx internal=%u dasgupta_cost=%.6f\n",
           wubu_shell_merge_order_name((WuBuShellMergeOrder)rep.merge_order_kind),
           (unsigned long long)rep.merge_order_hash, rep.merge_internal_nodes,
           rep.dasgupta_cost);
    printf("[WuBu NEST] quat interp: slerp=%u sclerp=%u fallback=%u\n",
           rep.quat_slerp_blocks, rep.quat_sclerp_blocks, rep.quat_fallback_blocks);

    int rc = 0;
    if (!dry_run) {
        if (wubu_save(&recv, out_path, save_opt) != 0) {
            fprintf(stderr, "ERROR: failed to save nested checkpoint %s\n", out_path);
            rc = 1;
        } else {
            printf("[WuBu NEST] saved %s\n", out_path);
        }
    }
    free(anchors);
    for (size_t k = 0u; k < loaded; k++) wubu_free(&don[k]);
    wubu_free(&recv);
    return rc;
}

static int run_aether_sync_mode(uint64_t seed)
{
    const uint32_t dim = 8u;
    const size_t n_pools = 4u;
    WuBuAetherSyncCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_pools = n_pools;
    cfg.dim = dim;
    cfg.inner_steps = 2u;
    cfg.n_tokens_per_step = 16u;
    cfg.curvature = 1.0;
    cfg.max_bn2 = 0.80;
    cfg.inner_lr = 0.25;
    cfg.outer_lr = 1.0;
    cfg.momentum = 0.35;
    cfg.staleness_decay = 0.10;
    cfg.consensus_blend = 0.35;
    cfg.max_tangent_norm = 4.0;
    cfg.local_noise = 0.05;
    cfg.speed_spread = 2.0;
    cfg.donor_lr = 0.5;
    cfg.donor_forget_tol = 1.0;
    cfg.donor_steps = 2u;
    cfg.eps = 1e-9;
    cfg.bpc_scale = 1000.0;
    cfg.value_bytes = sizeof(double);
    cfg.seed = seed ? seed : 1ull;

    double shared[8];
    double targets[4][8];
    for (uint32_t i = 0u; i < dim; i++) {
        shared[i] = 0.01 * (double)((int)(cfg.seed % 7u) - 3);
        for (size_t p = 0u; p < n_pools; p++)
            targets[p][i] = 0.05 * (double)((int)((p + i) % 5u) - 2);
    }
    WuBuAetherSyncState st;
    if (wubu_aether_sync_init(&st, shared, &cfg, NULL, NULL) != 0) {
        fprintf(stderr, "ERROR: --aether-sync init failed\n");
        return 1;
    }
    int rc = 0;
    double max_bn2 = 0.0;
    WuBuAetherRoundReport rrep;
    memset(&rrep, 0, sizeof(rrep));
    for (size_t round = 0u; round < 2u && rc == 0; round++) {
        for (size_t p = 0u; p < n_pools; p++) {
            WuBuPlumberGradCtx gc;
            gc.scale = 1.0;
            gc.target = targets[p];
            if (wubu_aether_sync_run_local(&st, &cfg, p,
                                           wubu_plumber_local_grad, &gc) != 0) {
                rc = 1;
                break;
            }
        }
        if (rc == 0 && wubu_aether_sync_outer_step(&st, &cfg, &rrep) != 0) rc = 1;
        if (st.max_bn2_seen > max_bn2) max_bn2 = st.max_bn2_seen;
    }
    double comms_diloco = 0.0, comms_sync = 0.0;
    (void)wubu_aether_sync_comms(&cfg, n_pools, &comms_diloco, &comms_sync);
    bool finite = wubu_aether_sync_vec_finite(st.shared, dim);
    printf("[WuBu AETHER-SYNC] pools=%zu rounds=%llu active=%zu max_bn2=%.4f "
           "diloco_bytes=%.2f sync_bytes=%.2f finite=%d\n",
           n_pools, (unsigned long long)st.round, rrep.active_pools, max_bn2,
           comms_diloco, comms_sync, finite ? 1 : 0);
    wubu_aether_sync_free(&st);
    return (rc == 0 && finite && max_bn2 <= cfg.max_bn2 + 1e-9) ? 0 : 1;
}

static int run_fastgemm_mode(uint64_t seed)
{
    const uint32_t M = 8u, N = 16u, K = 16u;
    WuBuBitBallCfg bcfg;
    wubu_bitball_default_cfg(&bcfg, N, K);
    WuBuBitBallMatrix mat;
    if (wubu_bitball_matrix_init(&mat, &bcfg) != 0) {
        fprintf(stderr, "ERROR: --fastgemm bitball init failed\n");
        return 1;
    }
    size_t cells = (size_t)N * (size_t)K;
    double *weights = (double *)malloc(cells * sizeof(double));
    if (!weights) {
        wubu_bitball_matrix_free(&mat);
        return 1;
    }
    uint64_t rng = seed ? seed : 1ull;
    for (size_t i = 0u; i < cells; i++) {
        rng = rng * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
        weights[i] = (double)((int64_t)(rng >> 11) % 1000 - 500) / 500.0;
    }
    int rc = wubu_bitball_matrix_quantize(&mat, weights);
    free(weights);
    if (rc != 0) {
        wubu_bitball_matrix_free(&mat);
        fprintf(stderr, "ERROR: --fastgemm bitball quantize failed\n");
        return 1;
    }
    float *A = (float *)malloc((size_t)M * (size_t)K * sizeof(float));
    float *C = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
    if (!A || !C) {
        free(A); free(C);
        wubu_bitball_matrix_free(&mat);
        return 1;
    }
    for (size_t i = 0u; i < (size_t)M * (size_t)K; i++) {
        rng = rng * UINT64_C(2862933555777941757) + UINT64_C(3037000493);
        A[i] = (float)(((double)(rng >> 11) / 4503599627370496.0) - 0.5);
    }
    WuBuFastGemmCfg fcfg;
    wubu_fastgemm_default_cfg(&fcfg);
    wubu_fastgemm_traffic_reset();
    rc |= wubu_fastgemm_bitball(A, M, &mat, C, &fcfg);
    size_t traffic = wubu_fastgemm_traffic_bytes();

    /* Flash-hyperbolic attention: fused vs dense reference parity. */
    const size_t seq = 4u, dim = 4u;
    float Q[16], Kk[16], V[16], out_f[16], out_r[16];
    for (size_t i = 0u; i < seq * dim; i++) {
        rng = rng * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
        double u = (double)(rng >> 11) / 4503599627370496.0;
        Q[i]  = (float)(0.1 * (u - 0.5));
        Kk[i] = (float)(0.1 * (u - 0.3));
        V[i]  = (float)(0.2 * (u - 0.5));
    }
    WuBuFastHyperAttnCfg hcfg;
    hcfg.curvature = 0.5f;
    hcfg.q_block = 2u;
    hcfg.k_block = 2u;
    hcfg.temperature = 1.0f;
    hcfg.eps = 1e-6f;
    rc |= wubu_fast_hyper_attn(Q, Kk, V, seq, dim, &hcfg, out_f);
    rc |= wubu_fast_hyper_attn_ref(Q, Kk, V, seq, dim, &hcfg, out_r);
    double max_diff = 0.0;
    bool finite = true;
    for (size_t i = 0u; i < seq * dim; i++) {
        if (!isfinite(out_f[i]) || !isfinite(out_r[i])) finite = false;
        double d = fabs((double)out_f[i] - (double)out_r[i]);
        if (d > max_diff) max_diff = d;
    }
    bool c_finite = true;
    for (size_t i = 0u; i < (size_t)M * (size_t)N; i++)
        if (!isfinite(C[i])) c_finite = false;

    printf("[WuBu FASTGEMM] isa=%s gemm=%ux%ux%u traffic_bytes=%zu attn_max_diff=%.3e "
           "finite=%d\n", wubu_fastgemm_isa_name(wubu_fastgemm_active_isa()),
           M, N, K, traffic, max_diff, (finite && c_finite) ? 1 : 0);
    free(A);
    free(C);
    wubu_bitball_matrix_free(&mat);
    return (rc == 0 && finite && c_finite && max_diff < 1e-4) ? 0 : 1;
}

static int run_flex_train_mode(uint64_t seed)
{
    uint64_t rng = seed ? seed : 1ull;
    int rc = 0;

    WuBuMlaCfg mcfg;
    wubu_mla_default_cfg(&mcfg);
    mcfg.d_model = 8u;
    mcfg.n_heads = 2u;
    mcfg.d_head = 4u;
    mcfg.d_latent = 4u;
    mcfg.d_rope = 2u;
    WuBuMla mla;
    if (wubu_mla_init(&mla, &mcfg, rng) != 0) {
        fprintf(stderr, "ERROR: --flex-train MLA init failed\n");
        return 1;
    }
    const size_t T = 4u;
    double h[4u * 8u];
    for (size_t i = 0u; i < T * mcfg.d_model; i++) {
        rng = wubu_flex_splitmix64(&rng);
        h[i] = 0.1 * ((double)(rng >> 11) / 4503599627370496.0 - 0.5);
    }
    double out[4u * 8u];
    double max_bn2 = 0.0;
    rc |= wubu_mla_forward(&mla, h, T, out, &max_bn2);
    double kv_ratio = wubu_mla_kv_compression_ratio(&mcfg);
    wubu_mla_destroy(&mla);

    WuBuMtpCfg tcfg;
    wubu_mtp_default_cfg(&tcfg);
    tcfg.vocab_size = 16u;
    tcfg.d_model = 8u;
    tcfg.n_heads = 3u;
    tcfg.context_window = 4u;
    WuBuMtp mtp;
    if (rc == 0 && wubu_mtp_init(&mtp, &tcfg, rng) == 0) {
        uint32_t toks[4] = { 1u, 5u, 9u, 13u };
        double mtp_loss = 0.0;
        double per_head[3] = { 0.0, 0.0, 0.0 };
        rc |= wubu_mtp_loss_and_grad(&mtp, toks, 4u, &mtp_loss, per_head);
        rc |= wubu_mtp_adam_step(&mtp, 0.01, 0.9, 0.999, 1e-8, 0.0);
        wubu_mtp_destroy(&mtp);
        if (!isfinite(mtp_loss)) rc = 1;
    } else {
        rc = 1;
    }

    WuBuCanvasCfg ccfg;
    wubu_canvas_default_cfg(&ccfg);
    WuBuCanvas cv;
    if (rc == 0 && wubu_canvas_init(&cv, &ccfg) == 0) {
        size_t root = 0u;
        rc |= wubu_canvas_add_page(&cv, SIZE_MAX, 0.0, 0.0, &root);
        double patch[4] = { 0.1, 0.2, 0.3, 0.4 };
        double readback[4] = { 0.0, 0.0, 0.0, 0.0 };
        rc |= wubu_canvas_patch_write(&cv, root, 1u, 1u, 2u, 2u, patch);
        rc |= wubu_canvas_patch_read(&cv, root, 1u, 1u, 2u, 2u, readback);
        double coord_bn2 = wubu_canvas_max_coord_bn2(&cv, root);
        if (coord_bn2 >= 0.85) rc = 1;
        wubu_canvas_destroy(&cv);
    } else {
        rc = 1;
    }

    printf("[WuBu FLEX-TRAIN] mla_kv_ratio=%.2f max_bn2=%.4f mtp_loss_finite=1 rc=%d\n",
           kv_ratio, max_bn2, rc);
    return (rc == 0 && max_bn2 < 0.85) ? 0 : 1;
}

static int run_omni_world_mode(uint64_t seed)
{
    WuBuWorldCfg cfg;
    wubu_world_default_cfg(&cfg, 4u);
    const double c = cfg.parent_curvature;
    double frames[3u * 4u];
    for (size_t i = 0u; i < 3u * 4u; i++)
        frames[i] = 0.08 * (double)((int)((i + seed) % 5u) - 2) *
                    ((i & 1u) ? -1.0 : 1.0);
    double out[3u * 4u];
    int rc = wubu_world_causal_transport(frames, 3u, 4u, c, 0.5, out);
    WuBuWorldEpisodicBank bank;
    rc |= wubu_world_episodic_init(&bank, 4u, 8u, c);
    for (size_t i = 0u; i < 3u && rc == 0; i++)
        rc |= wubu_world_episodic_push(&bank, out + i * 4u, (double)i);
    size_t idx[2] = { 0u, 0u };
    size_t found = (rc == 0) ? wubu_world_episodic_retrieve(&bank, out, 2u, idx) : 0u;
    double fused[4] = { 0.0, 0.0, 0.0, 0.0 };
    if (rc == 0)
        rc |= wubu_world_episodic_recall_fuse(&bank, out, 2u, fused, NULL);
    double chi = wubu_world_operating_point(c, fused, 4u);
    bool finite = isfinite(chi);
    for (size_t i = 0u; i < 4u; i++) if (!isfinite(fused[i])) finite = false;
    wubu_world_episodic_free(&bank);
    printf("[WuBu OMNI-WORLD] retrievals=%zu chi=%.4f finite=%d rc=%d\n",
           found, chi, finite ? 1 : 0, rc);
    return (rc == 0 && finite) ? 0 : 1;
}

static int run_omni_reason_mode(uint64_t seed)
{
    WuBuReasonHeadCfg hcfg;
    wubu_reason_head_default_cfg(&hcfg);
    double logits[8];
    for (size_t i = 0u; i < 8u; i++) logits[i] = 0.2 * (double)i - 0.5;
    double zl = wubu_reason_z_loss(logits, 8u, &hcfg);
    int rc = wubu_reason_softcap(logits, 8u, hcfg.logit_softcap);

    WuBuReasonFlowCfg fcfg;
    wubu_reason_flow_default_cfg(&fcfg);
    uint64_t rng = seed ? seed : 1ull;
    double t = wubu_reason_flow_sample_timestep(&fcfg, &rng);
    double tv[8], pv[8];
    for (size_t i = 0u; i < 8u; i++) {
        rng = wubu_reason_rng_next(&rng);
        double u = (double)(rng >> 11) / 4503599627370496.0;
        tv[i] = u - 0.5;
        pv[i] = 0.5 * u - 0.25;
    }
    double flow = wubu_reason_flow_matching_loss(tv, pv, 8u);
    double lam = wubu_reason_flow_lambda(&fcfg, 2.1, flow);
    double transf = wubu_reason_transfusion_loss(2.1, flow, lam);

    WuBuReasonCurriculumCfg ccfg;
    wubu_reason_curriculum_default_cfg(&ccfg);
    WuBuReasonCurriculumPlan plan;
    memset(&plan, 0, sizeof(plan));
    rc |= wubu_reason_curriculum_plan(0.5, &ccfg, &plan);

    WuBuReasonZClipCfg zcfg;
    wubu_reason_zclip_default_cfg(&zcfg, 4u);
    WuBuReasonZClip zst;
    wubu_reason_zclip_init(&zst, &zcfg);
    double clip = 1.0;
    for (uint32_t i = 0u; i < 64u; i++)
        clip = wubu_reason_zclip_update(&zst, i % 4u, 0.1 + 0.01 * (double)i);

    WuBuReasonGroupLrCfg gcfg;
    wubu_reason_group_lr_default_cfg(&gcfg);
    double lrm = wubu_reason_group_lr(&gcfg, WUBU_REASON_GROUP_BACKBONE, 100u, 1.0);

    bool finite = isfinite(zl) && isfinite(t) && isfinite(flow) && isfinite(lam) &&
                  isfinite(transf) && isfinite(clip) && isfinite(lrm);
    printf("[WuBu OMNI-REASON] z_loss=%.4f flow=%.4f lambda=%.4f transf=%.4f "
           "timestep=%.4f stage=%u clip=%.4f lr=%.4f finite=%d\n",
           zl, flow, lam, transf, t, plan.stage, clip, lrm, finite ? 1 : 0);
    return (rc == 0 && finite) ? 0 : 1;
}

static int run_omni_systems_mode(uint64_t seed)
{
    uint8_t rgb[16u * 16u * 3u];
    char gt[256];
    uint64_t digest = 0u;
    WuBuSynthDocCfg dcfg;
    wubu_sys_synth_doc_default_cfg(&dcfg, 16u, 16u, WUBU_SYNTH_DOC_OCR);
    dcfg.seed = seed;
    int rc = wubu_sys_synth_doc_generate(&dcfg, "WuBu 42", rgb, sizeof(rgb),
                                        gt, sizeof(gt), &digest);
    WuBuTelemetry tel;
    wubu_sys_telemetry_init(&tel);
    rc |= wubu_sys_telemetry_add(&tel, WUBU_TELEM_TEXT, 32u, 1.5, 0.02,
                                 20.0, 0.9, 0.2, 0.3);
    char json[1024];
    double macro_loss = 0.0, mean_chi = 0.0;
    rc |= wubu_sys_telemetry_json(&tel, json, sizeof(json), &macro_loss, &mean_chi);
    uint64_t h = wubu_sys_hash_bytes(rgb, sizeof(rgb), seed);
    uint8_t canvas_out[16u * 16u * 3u];
    double canvas_db = 0.0;
    int canvas_rc = wubu_omni_canvas_codec_roundtrip(
        (int)WUBU_MOD_IMAGE, rgb, sizeof(rgb), canvas_out,
        sizeof(canvas_out), &canvas_db);
    bool finite = isfinite(macro_loss) && isfinite(mean_chi) &&
                  isfinite(canvas_db);
    printf("[WuBu OMNI-SYSTEMS] synth_digest=%016llx hash=%016llx macro_loss=%.4f "
           "mean_chi=%.4f canvas_codec_db=%.3f canvas_rc=%d finite=%d rc=%d\n",
           (unsigned long long)digest, (unsigned long long)h, macro_loss, mean_chi,
           canvas_db, canvas_rc, finite ? 1 : 0, rc);
    return (rc == 0 && canvas_rc == 0 && finite && digest != 0u && h != 0u) ? 0 : 1;
}

static int run_omni_unify_mode(uint64_t seed)
{
    WuBuOmniUnifyCfg cfg;
    wubu_omni_unify_default_cfg(&cfg);
    if (seed != 0u) cfg.seed = seed;
    WuBuOmniLiveHarness h;
    if (wubu_omni_live_init(&h, &cfg) != 0) {
        fprintf(stderr, "ERROR: --omni-unify live harness init failed\n");
        return 1;
    }
    static const uint8_t text[] = "WuBu omni unified live pipeline";
    int rc = wubu_omni_live_push_text(&h, text, sizeof(text) - 1u);
    uint8_t rgb[16u * 16u * 3u];
    for (size_t i = 0u; i < sizeof(rgb); i++)
        rgb[i] = (uint8_t)((i * 37u + (size_t)seed) & 0xFFu);
    if (rc == 0) rc = wubu_omni_live_push_rgb(&h, rgb, 16u, 16u);
    uint32_t ntok = 0u;
    if (rc == 0) rc = wubu_omni_live_step(&h, &ntok);
    char json[2048];
    int jrc = wubu_omni_telemetry_json(&h.telemetry, json, sizeof(json));
    printf("[WuBu OMNI-UNIFY] steps=%u tokens=%u text=%u image=%u audio=%u "
           "video=%u action=%u json_ok=%d rc=%d\n",
           h.n_steps, ntok, h.n_text_items, h.n_image_items, h.n_audio_items,
           h.n_video_items, h.n_action_items, jrc == 0 ? 1 : 0, rc);
    {
        uint32_t stf = 0u, stc = 0u;
        double stmse = 0.0;
        (void)wubu_omni_live_st_nest_stats(&h, &stf, &stc, &stmse);
        printf("[WuBu OMNI-UNIFY ST-NEST] on=%d frames=%u calls=%u next_frame_mse=%.5f\n",
               h.st_nest_on, stf, stc, stmse);
    }
    wubu_omni_live_free(&h);
    return (rc == 0 && jrc == 0 && ntok > 0u) ? 0 : 1;
}

/* Optional shell-router probe (off by default): fit the fixed Poincare-ball
 * linear-separability scorer on real checkpoint hidden states and compare it
 * against the live LM head at the same strided windows and seed.  When the
 * live router is enabled the fitted table is installed into the per-token
 * wubu_step_token path and the matched-window BPC before/after is reported.
 * The router never turns itself on: the caller must pass --shell-router. */
static uint64_t wubu_cli_splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double wubu_cli_clock_sec(clockid_t clk)
{
    struct timespec ts;
    if (clock_gettime(clk, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static double wubu_cli_logits_ce_bits(const float *logits, size_t V, uint8_t target)
{
    double maxv = (double)logits[0];
    for (size_t v = 1u; v < V; ++v) {
        double z = (double)logits[v];
        if (z > maxv) maxv = z;
    }
    double sum = 0.0;
    for (size_t v = 0u; v < V; ++v) sum += exp((double)logits[v] - maxv);
    double logz = maxv + log(sum);
    double lp = (double)logits[target] - logz;
    return -lp / log(2.0);
}

static int wubu_cli_linsep_shell_router(const WuBuModel *m, const char *text_path,
                                        size_t max_tokens, size_t eval_stride,
                                        uint64_t seed, bool live_router,
                                        double router_bias)
{
    if (!m || !text_path || !text_path[0]) return -1;
    size_t text_len = 0u;
    uint8_t *text = read_entire_file(text_path, &text_len);
    if (!text || text_len < 1024u) { free(text); return -1; }
    const size_t D = (size_t)m->cfg.d_model;
    const size_t V = (size_t)m->cfg.vocab_size;
    if (D == 0u || V == 0u) { free(text); return -1; }

    size_t T = wubu_eval_byte_window(&m->cfg);
    if (T == 0u) T = (size_t)m->cfg.ctx_len;
    if (T == 0u) { free(text); return -1; }
    if (text_len <= T + 1u) T = text_len - 1u;
    if (T < 2u) { free(text); return -1; }

    /* Same window scheduling as wubu_eval_bytes_ex (honours --eval-stride). */
    size_t stride = eval_stride;
    size_t n_avail = 1u;
    bool even_spacing = false;
    if (stride > 0u) {
        size_t span = (text_len > T + 1u) ? (text_len - 1u - T) : 0u;
        n_avail = span / stride + 1u;
    } else {
        n_avail = (text_len - 1u) / T;
        if (n_avail == 0u) n_avail = 1u;
    }
    size_t budget = (max_tokens > 0u) ? max_tokens : 4096u;
    size_t max_win = budget / T;
    if (max_win < 2u) max_win = 2u;
    size_t n_seqs = (n_avail < max_win) ? n_avail : max_win;
    if (n_seqs < 2u) { free(text); return -1; }
    if (stride == 0u) even_spacing = (text_len > T + 1u);

    size_t *win_off = (size_t *)calloc(n_seqs, sizeof(size_t));
    size_t *win_order = (size_t *)calloc(n_seqs, sizeof(size_t));
    size_t n_total = n_seqs * T;
    double *pts = (double *)calloc(n_total * D, sizeof(double));
    int *labels = (int *)calloc(n_total, sizeof(int));
    uint8_t *model_cls = (uint8_t *)calloc(n_total, 1u);
    double *ce_bits = (double *)calloc(n_total, sizeof(double));
    if (!win_off || !win_order || !pts || !labels || !model_cls || !ce_bits) {
        free(text); free(win_off); free(win_order);
        free(pts); free(labels); free(model_cls); free(ce_bits);
        return -1;
    }
    for (size_t i = 0u; i < n_seqs; ++i) {
        size_t off = 0u;
        if (even_spacing) {
            off = (i * (text_len - T - 1u)) / (n_seqs - 1u);
        } else {
            off = i * stride;
            if (off + T >= text_len) off = text_len - T - 1u;
        }
        win_off[i] = off;
        win_order[i] = i;
    }

    uint64_t rng = seed ? seed : 0x5EED5EED5EED5EEDULL;
    for (size_t i = n_seqs; i > 1u; --i) {
        size_t j = (size_t)(wubu_cli_splitmix64(&rng) % (uint64_t)i);
        size_t tmp = win_order[i - 1u];
        win_order[i - 1u] = win_order[j];
        win_order[j] = tmp;
    }

    float *logits = (float *)calloc((size_t)m->cfg.vocab_size, sizeof(float));
    if (!logits) {
        free(text); free(win_off); free(win_order);
        free(pts); free(labels); free(model_cls); free(ce_bits);
        return -1;
    }
    double model_sec = 0.0, model_cpu = 0.0;
    for (size_t w = 0u; w < n_seqs; ++w) {
        size_t off = win_off[w];
        WuBuState st;
        if (wubu_state_init(&st, &m->cfg) != 0) {
            free(logits);
            free(text); free(win_off); free(win_order);
            free(pts); free(labels); free(model_cls); free(ce_bits);
            return -1;
        }
        for (size_t j = 0u; j < T; ++j) {
            double t0 = wubu_cli_clock_sec(CLOCK_MONOTONIC);
            double c0 = wubu_cli_clock_sec(CLOCK_PROCESS_CPUTIME_ID);
            wubu_step_token(m, &st, text[off + j], logits);
            model_sec += wubu_cli_clock_sec(CLOCK_MONOTONIC) - t0;
            model_cpu += wubu_cli_clock_sec(CLOCK_PROCESS_CPUTIME_ID) - c0;
            size_t idx = w * T + j;
            labels[idx] = (int)wubu_ball_linsep_byte_class(text[off + j + 1u]);
            uint32_t arg = 0u;
            for (uint32_t v = 1u; v < V; ++v) {
                if (logits[v] > logits[arg]) arg = v;
            }
            model_cls[idx] = wubu_ball_linsep_byte_class((uint8_t)arg);
            ce_bits[idx] = wubu_cli_logits_ce_bits(logits, V, text[off + j + 1u]);
            for (size_t k = 0u; k < D; ++k) {
                pts[idx * D + k] = (double)st.last_hidden[k];
            }
        }
        wubu_state_free(&st);
    }

    size_t n_train_w = (n_seqs * 2u) / 3u;
    if (n_train_w < 1u) n_train_w = 1u;
    if (n_train_w >= n_seqs) n_train_w = n_seqs - 1u;
    bool *is_test_win = (bool *)calloc(n_seqs, sizeof(bool));
    if (!is_test_win) {
        free(logits);
        free(text); free(win_off); free(win_order);
        free(pts); free(labels); free(model_cls); free(ce_bits);
        return -1;
    }
    for (size_t w = 0u; w < n_seqs; ++w) {
        is_test_win[win_order[w]] = (w >= n_train_w);
    }

    double c_curv = (double)wubu_layer_curvature(m, 0u);
    if (!(c_curv > 0.0) || !isfinite(c_curv)) c_curv = 1.0;

    double *ball_pts = (double *)calloc(n_total * D, sizeof(double));
    if (!ball_pts) {
        free(is_test_win);
        free(logits);
        free(text); free(win_off); free(win_order);
        free(pts); free(labels); free(model_cls); free(ce_bits);
        return -1;
    }
    for (size_t i = 0u; i < n_total; ++i) {
        wubu_exp_map_zero_bounded(c_curv, pts + i * D, ball_pts + i * D, D);
    }

    size_t n_train_tok = n_train_w * T;
    size_t n_test_tok = n_total - n_train_tok;
    size_t model_ok = 0u, router_ok = 0u;
    size_t test_class_count[4] = { 0u, 0u, 0u, 0u };
    size_t pred_class_count[4] = { 0u, 0u, 0u, 0u };
    double base_bpc_bits = 0.0;
    double base_class_bits[4] = { 0.0, 0.0, 0.0, 0.0 };
    for (size_t w = 0u; w < n_seqs; ++w) {
        if (!is_test_win[w]) continue;
        for (size_t j = 0u; j < T; ++j) {
            size_t idx = w * T + j;
            size_t cls = (size_t)labels[idx] & 3u;
            test_class_count[cls] += 1u;
            if ((int)model_cls[idx] == labels[idx]) model_ok++;
            base_bpc_bits += ce_bits[idx];
            base_class_bits[cls] += ce_bits[idx];
        }
    }
    size_t majority_n = 0u;
    for (size_t c = 0u; c < 4u; ++c) {
        if (test_class_count[c] > majority_n) majority_n = test_class_count[c];
    }

    WuBuBallLinsep bl;
    const size_t k_feat = (size_t)WUBU_BALL_LINSEP_MAX_FEATURES;
    int bl_ok = (wubu_ball_linsep_init(&bl, D, c_curv, k_feat, 4u, NULL) == 0);
    int rc = 0;
    if (bl_ok) {
        if (wubu_ball_linsep_fit(&bl, ball_pts, labels, n_train_tok, 1e-4) != 0) {
            bl_ok = 0;
            rc = -1;
        }
    } else {
        rc = -1;
    }
    double feat[WUBU_BALL_LINSEP_MAX_FEATURES];
    double scores[4];
    double route_wall = 0.0, route_cpu = 0.0, classify_wall = 0.0;
    if (bl_ok) {
        for (size_t w = 0u; w < n_seqs; ++w) {
            if (!is_test_win[w]) continue;
            for (size_t j = 0u; j < T; ++j) {
                size_t idx = w * T + j;
                int pred = wubu_ball_linsep_classify(&bl, ball_pts + idx * D,
                                                     feat, scores);
                if (pred == labels[idx]) router_ok++;
                if (pred >= 0 && pred < 4) pred_class_count[pred] += 1u;
            }
        }
        int reps = 4;
        double t0 = wubu_cli_clock_sec(CLOCK_MONOTONIC);
        double c0 = wubu_cli_clock_sec(CLOCK_PROCESS_CPUTIME_ID);
        size_t sink = 0u;
        for (int r = 0; r < reps; ++r) {
            for (size_t w = 0u; w < n_seqs; ++w) {
                if (!is_test_win[w]) continue;
                for (size_t j = 0u; j < T; ++j) {
                    size_t idx = w * T + j;
                    sink += (size_t)wubu_ball_linsep_route(&bl, c_curv,
                                                           pts + idx * D,
                                                           feat, scores);
                }
            }
        }
        route_wall = (wubu_cli_clock_sec(CLOCK_MONOTONIC) - t0) /
                     ((double)reps * (double)n_test_tok);
        route_cpu = (wubu_cli_clock_sec(CLOCK_PROCESS_CPUTIME_ID) - c0) /
                    ((double)reps * (double)n_test_tok);
        c0 = wubu_cli_clock_sec(CLOCK_PROCESS_CPUTIME_ID);
        for (int r = 0; r < reps; ++r) {
            for (size_t w = 0u; w < n_seqs; ++w) {
                if (!is_test_win[w]) continue;
                for (size_t j = 0u; j < T; ++j) {
                    size_t idx = w * T + j;
                    sink += (size_t)wubu_ball_linsep_classify(&bl,
                                                              ball_pts + idx * D,
                                                              feat, scores);
                }
            }
        }
        classify_wall = (wubu_cli_clock_sec(CLOCK_PROCESS_CPUTIME_ID) - c0) /
                        ((double)reps * (double)n_test_tok);
        (void)sink;

        /* Live wiring: install the fitted table and measure the real
         * per-token path BPC on the matched test windows. */
        double after_bits = 0.0;
        double after_class_bits[4] = { 0.0, 0.0, 0.0, 0.0 };
        WuBuModel m2 = *m;
        m2.cfg.shell_router = 1u;
        m2.cfg.shell_router_bias = (float)router_bias;
        for (size_t w = 0u; w < n_seqs; ++w) {
            if (!is_test_win[w]) continue;
            size_t off = win_off[w];
            WuBuState st;
            if (wubu_state_init(&st, &m2.cfg) != 0) continue;
            if (wubu_state_install_shell_router(&st, &bl) != 0) {
                wubu_state_free(&st);
                continue;
            }
            for (size_t j = 0u; j < T; ++j) {
                uint8_t tgt = text[off + j + 1u];
                wubu_step_token(&m2, &st, text[off + j], logits);
                double bits = wubu_cli_logits_ce_bits(logits, V, tgt);
                after_bits += bits;
                after_class_bits[wubu_ball_linsep_byte_class(tgt) & 3u] += bits;
            }
            wubu_state_free(&st);
        }
        double before_bpc = base_bpc_bits / (double)n_test_tok;
        double after_bpc = after_bits / (double)n_test_tok;
        double watts = 10.0;
        const char *watts_env = getenv("WUBU_ENERGY_WATTS");
        if (watts_env && watts_env[0]) {
            double wv = atof(watts_env);
            if (wv > 0.0) watts = wv;
        }
        size_t router_bytes = 4u * (k_feat + 1u) * sizeof(double) +
                              sizeof(WuBuBallLinsep) +
                              bl.n_landmarks * D * sizeof(double) +
                              bl.n_features * D * sizeof(double);
        size_t model_bytes = m->n_params * sizeof(float);
        double acc_model = (double)model_ok / (double)n_test_tok;
        double acc_router = (double)router_ok / (double)n_test_tok;
        double model_ns = model_sec * 1e9 / (double)n_total;
        double route_ns = route_wall * 1e9;
        bool pareto = wubu_ball_linsep_pareto_win(acc_router, acc_model,
                                                  route_ns, model_ns,
                                                  router_bytes, model_bytes);
        size_t distinct_pred = 0u;
        for (size_t c = 0u; c < 4u; ++c) if (pred_class_count[c] > 0u) distinct_pred++;

        printf("[WuBu LINSEP-ROUTER] stride=%zu windows=%zu tokens=%zu train_tok=%zu "
               "test_tok=%zu seed=%llu c=%.6f live=%s bias=%.4f\n",
               stride, n_seqs, n_total, n_train_tok, n_test_tok,
               (unsigned long long)seed, c_curv,
               live_router ? "on" : "off", router_bias);
        printf("  class_acc: current_path=%.6f router=%.6f majority=%.6f | "
               "distinct_router_classes=%zu\n",
               acc_model, acc_router, (double)majority_n / (double)n_test_tok,
               distinct_pred);
        printf("  latency_ns/tok: model=%.1f router_full=%.1f router_classify_only=%.1f | "
               "bytes: model=%zu router=%zu | Pareto_win=%s\n",
               model_ns, route_ns, classify_wall * 1e9,
               model_bytes, router_bytes,
               pareto ? "yes" : "no (stays off by default)");
        printf("  live_wubu_step_token BPC: before=%.6f after=%.6f (matched tokens=%.0f)\n",
               before_bpc, after_bpc, (double)n_test_tok);

        printf("METRIC linsep_probe_stride=%zu\n", stride);
        printf("METRIC linsep_probe_windows=%zu\n", n_seqs);
        printf("METRIC linsep_probe_tokens=%zu\n", n_total);
        printf("METRIC linsep_probe_train_tokens=%zu\n", n_train_tok);
        printf("METRIC linsep_probe_test_tokens=%zu\n", n_test_tok);
        printf("METRIC linsep_probe_seed=%llu\n", (unsigned long long)seed);
        printf("METRIC linsep_probe_model_class_acc=%.6f\n", acc_model);
        printf("METRIC linsep_probe_router_class_acc=%.6f\n", acc_router);
        printf("METRIC linsep_probe_majority_acc=%.6f\n",
               (double)majority_n / (double)n_test_tok);
        printf("METRIC linsep_probe_distinct_pred_classes=%zu\n", distinct_pred);
        printf("METRIC linsep_probe_model_latency_ns_per_tok=%.1f\n", model_ns);
        printf("METRIC linsep_probe_router_full_latency_ns_per_tok=%.1f\n", route_ns);
        printf("METRIC linsep_probe_router_classify_latency_ns_per_tok=%.1f\n",
               classify_wall * 1e9);
        printf("METRIC linsep_probe_router_full_ge_classify=%d\n",
               (route_ns + 1e-9 >= classify_wall * 1e9) ? 1 : 0);
        printf("METRIC linsep_probe_router_energy_uj_per_tok=%.4f\n",
               route_cpu * 1e6 * watts);
        printf("METRIC linsep_probe_model_energy_uj_per_tok=%.4f\n",
               (model_cpu / (double)n_total) * 1e6 * watts);
        printf("METRIC linsep_probe_router_bytes=%zu\n", router_bytes);
        printf("METRIC linsep_probe_model_bytes=%zu\n", model_bytes);
        printf("METRIC linsep_probe_router_params=%zu\n",
               bl.n_classes * (bl.n_features + 1u));
        printf("METRIC linsep_probe_pareto_win=%d\n", pareto ? 1 : 0);
        printf("METRIC linsep_probe_live_bpc_before=%.6f\n", before_bpc);
        printf("METRIC linsep_probe_live_bpc_after=%.6f\n", after_bpc);
        for (size_t c = 0u; c < 4u; ++c) {
            double cb = test_class_count[c] > 0u
                            ? base_class_bits[c] / (double)test_class_count[c]
                            : 0.0;
            double ca = test_class_count[c] > 0u
                            ? after_class_bits[c] / (double)test_class_count[c]
                            : 0.0;
            printf("METRIC linsep_probe_bpc_before_class%zu=%.6f\n", c, cb);
            printf("METRIC linsep_probe_bpc_after_class%zu=%.6f\n", c, ca);
            printf("METRIC linsep_probe_class%zu_count=%zu\n", c, test_class_count[c]);
        }
    }
    if (bl_ok) wubu_ball_linsep_free(&bl);
    free(is_test_win);
    free(ball_pts);
    free(logits);
    free(text); free(win_off); free(win_order);
    free(pts); free(labels); free(model_cls); free(ce_bits);
    return rc;
}

static void wubu_shard_default_dir(const char *path, char *out, size_t cap)
{
    const char *slash = path ? strrchr(path, '/') : NULL;
    if (slash && slash != path) {
        size_t len = (size_t)(slash - path);
        if (len >= cap) len = cap - 1u;
        memcpy(out, path, len);
        out[len] = '\0';
    } else if (slash == path) {
        snprintf(out, cap, "/");
    } else {
        snprintf(out, cap, ".");
    }
}

static int wubu_run_ckpt_shard_split(const char *path, const char *dir,
                                     const char *manifest_path, uint64_t shard_bytes)
{
    if (!path) return 2;
    char out_dir[1024];
    if (dir && dir[0]) snprintf(out_dir, sizeof(out_dir), "%s", dir);
    else wubu_shard_default_dir(path, out_dir, sizeof(out_dir));
    uint64_t sb = shard_bytes ? shard_bytes : WUBU_CKPT_SHARD_DEFAULT_BYTES;
    WuBuCkptShardPlan plan;
    if (wubu_ckpt_shard_split_file(path, sb, out_dir, &plan) != 0) {
        fprintf(stderr, "ERROR: shard split failed for %s (shard_bytes=%llu)\n",
                path, (unsigned long long)sb);
        return 1;
    }
    char mpath[2048];
    const char *mp = manifest_path;
    if (!mp || !mp[0]) {
        snprintf(mpath, sizeof(mpath), "%s/%s.shards.json", out_dir, plan.file_name);
        mp = mpath;
    }
    if (wubu_ckpt_shard_write_manifest(mp, &plan) != 0) {
        fprintf(stderr, "ERROR: cannot write shard manifest %s\n", mp);
        wubu_ckpt_shard_plan_free(&plan);
        return 1;
    }
    printf("[WuBu shard] split file=%s file_bytes=%llu shards=%llu shard_bytes=%llu "
           "root=%s file_sha256=%s dir=%s manifest=%s\n",
           path, (unsigned long long)plan.file_bytes,
           (unsigned long long)plan.count,
           (unsigned long long)plan.shard_bytes, plan.merkle_root,
           plan.file_sha256, out_dir, mp);
    wubu_ckpt_shard_plan_free(&plan);
    return 0;
}

static int wubu_run_ckpt_shard_verify(const char *manifest_path, const char *dir,
                                      const char *out_path)
{
    if (!manifest_path) return 2;
    char shard_dir[1024];
    if (dir && dir[0]) snprintf(shard_dir, sizeof(shard_dir), "%s", dir);
    else wubu_shard_default_dir(manifest_path, shard_dir, sizeof(shard_dir));
    WuBuCkptShardPlan plan;
    if (wubu_ckpt_shard_read_manifest(manifest_path, &plan) != 0) {
        fprintf(stderr, "ERROR: invalid shard manifest %s\n", manifest_path);
        return 1;
    }
    if (wubu_ckpt_shard_verify_dir(shard_dir, &plan, out_path) != 0) {
        fprintf(stderr, "ERROR: shard verification failed manifest=%s dir=%s\n",
                manifest_path, shard_dir);
        wubu_ckpt_shard_plan_free(&plan);
        return 1;
    }
    printf("[WuBu shard] verified shards=%llu root=%s file_sha256=%s dir=%s%s%s\n",
           (unsigned long long)plan.count, plan.merkle_root, plan.file_sha256,
           shard_dir, out_path && out_path[0] ? " out=" : "",
           out_path && out_path[0] ? out_path : "");
    wubu_ckpt_shard_plan_free(&plan);
    return 0;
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
    const char *distill_teacher_path = NULL;
    const char *distill_logits_path  = NULL;
    double      distill_alpha   = -1.0;
    double      distill_temp    = -1.0;
    double      distill_infonce = -1.0;
    double      distill_curv    = -1.0;
    const char *eval_lp_path = NULL;
    const char *omni_wav_path = NULL;
    const char *omni_rgb_path = NULL;
    uint32_t    omni_patch_size = 0u;
    uint32_t    omni_quant_levels = 0u;
    int         omni_hpq_stages = -1;
    int         omni_hpq_codewords = -1;
    uint32_t    omni_gen_tokens = 8u;
    double      omni_min_snr_db = 0.0;
    bool        stdin_jsonl  = false;
    const char *prompt       = NULL;
    bool        bench_json   = false;
    uint32_t    bench_warmups        = 10u;
    uint32_t    bench_trials         = 50u;
    uint32_t    bench_prefill_tokens = 64u;
    uint32_t    bench_decode_tokens  = 64u;
    bool        stream_stdin = false;
    bool        interactive  = false;
    bool        live_mode    = false;
    bool        allow_ungated_live_adapt = false;
    bool        live_probes  = false;
    WuBuLiveAdaptPolicyDecision live_adapt_decision = {
        true, WUBU_LIVE_ADAPT_READ_ONLY, ""
    };
    bool        save_opt     = false;
    bool        euclid_mode  = false;
    bool        stoch_loops  = false;
    WuBuScalePreset scale    = WUBU_SCALE_BASE;
    int    d_model_cli        = 0;
    int    n_layers_cli       = 0;
    int    n_heads_cli        = 0;
    int    ctx_len_cli        = 0;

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
    bool   has_shell_scale    = false;
    double shell_scale        = 1.0;
    bool   has_shell_spread_lambda = false;
    double shell_spread_lambda = 0.0;
    bool   has_entail_cone_weight = false;
    double entail_cone_weight = 0.0;
    bool   has_ball_vae_weight = false;
    double ball_vae_weight = 0.0;
    bool   has_ball_vae_sigma = false;
    double ball_vae_sigma = 0.05;
    bool   has_entail_cone_aperture = false;
    double entail_cone_aperture = 0.0;
    bool   has_entail_cone_grad_cap = false;
    double entail_cone_grad_cap = 0.0;
    bool   has_ball_infonce_weight = false;
    double ball_infonce_weight = 0.01;
    bool   has_ball_infonce_temp = false;
    double ball_infonce_temp = 0.2;
    bool   has_ball_infonce_stride = false;
    int    ball_infonce_stride = 8;
    bool   has_shell_schedule_warmup = false;
    int    shell_schedule_warmup = 0;
    bool   has_shell_schedule_decay = false;
    double shell_schedule_decay = 0.0;
    bool   has_curv_init_frac = false;
    double curv_init_frac     = 0.0;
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
    bool   has_patch_mode     = false;
    int    patch_mode_cli     = 0;
    bool   has_patch_max_bytes = false;
    int    patch_max_bytes    = 0;
    bool   has_patch_ctx_scale = false;
    double patch_ctx_scale    = 0.0;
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
    bool   hyp_rmsnorm = false;
    bool   hyp_rope = false;
    int    radial_tower_cli = -1;
    uint32_t radial_tower_levels_cli = 0u;
    int    fmatrix_mix_cli = -1;
    uint32_t fmatrix_mix_block_cli = WUBU_FMATRIX_MIX_BLOCK_LAST;
    uint32_t fmatrix_mix_power_cli = 0u;
    int    has_fmatrix_mix_power = 0;
    int    complex_block_cli = -1;
    double attn_score_softcap = 0.0;
    bool   has_attn_score_softcap = false;
    bool   head_gate = false;
    bool   value_res = false;
    bool   res_scale = false;
    bool   tie_embeddings = false;
    bool   geodesic_decode = false;
    bool   has_geodesic_curv = false;
    double geodesic_curv = 0.0;
    bool   has_geodesic_tau_init = false;
    double geodesic_tau_init = 1.0;
    bool   has_geodesic_tau_min = false;
    double geodesic_tau_min = 0.05;
    bool   has_geodesic_tau_max = false;
    double geodesic_tau_max = 50.0;
    bool   has_geodesic_max_dist2 = false;
    double geodesic_max_dist2 = 4096.0;
    int    ffn_act = 0;
    bool   has_ffn_act = false;
    bool   has_ff = false;
    int    ff_width = 0;
    bool   fast_silu = false;
    bool   has_ffn_topk = false;
    int    ffn_topk = 0;
    uint32_t curv_moe_experts = 0u;
    bool   curv_moe_off = false;
    uint32_t curv_moe_topk = 0u;
    uint32_t curv_moe_hidden = 0u;
    bool   curv_moe_euclid = false;
    float  curv_moe_temp = 1.0f;
    float  curv_moe_balance = 0.0f;
    float  curv_moe_curv = 0.0f;
    uint32_t ball_moe_experts = 0u;
    uint32_t ball_moe_topk = 0u;
    uint32_t ball_moe_hidden = 0u;
    uint32_t ball_moe_shared = 0u;
    bool   ball_moe_euclid = false;
    float  ball_moe_temp = 1.0f;
    float  ball_moe_balance = 0.01f;
    float  ball_moe_bias_rate = 0.0f;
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
    bool   riem_embed_adam    = false;
    bool   riem_embed_adam_off = false;
    bool   has_ball_optimizer = false;
    uint32_t ball_optimizer   = 0u;
    bool   has_rsgd_momentum  = false;
    double rsgd_momentum      = 0.0;
    bool   has_rsgd_max_grad_norm = false;
    double rsgd_max_grad_norm = 0.0;
    bool   riem_adam_matrices = false;
    bool   riem_adam_matrices_off = false;
    bool   geo_audit          = false;
    uint32_t geo_audit_every  = 0u;
    bool   has_geo_audit_every = false;
    bool   has_geo_audit_tol  = false;
    double geo_audit_tol      = 0.0;
    bool   block_probe        = false;
    bool   has_block_probe_steps = false;
    uint32_t block_probe_steps = 0u;
    bool   has_block_probe_dist = false;
    double block_probe_dist   = 0.0;
    bool   has_block_probe_tol = false;
    double block_probe_tol    = 0.0;
    bool   has_block_probe_seq = false;
    uint32_t block_probe_seq  = 0u;
    bool   has_block_probe_seed = false;
    unsigned long long block_probe_seed = 0ULL;
    bool   muon_gram_ns       = false;
    uint32_t w4_mobius_proj = 0u, w4_einstein_readout = 0u, w4_product_head_split = 0u;
    bool     has_product_head_split = false;
    float    product_euc_curv = 0.0f;
    bool     has_product_euc_curv = false;
    uint32_t w4_curv_router = 0u;
    float w4_curv_router_bal = 0.01f, w4_curv_router_curv_max = 0.5f;
    float w4_curv_router_curv_lo = 1e-3f, w4_curv_router_curv_init = 0.05f;
    bool has_w4_curv_bal = false, has_w4_curv_max = false, has_w4_curv_lo = false, has_w4_curv_init = false;
    uint32_t w4_shell_topk = 0u, w4_attn_kv_groups = 0u, w4_ternary_proj = 0u;
    uint32_t w4_patch_bigram_ent = 0u, w4_patch_ent_learn_bias = 0u;
    uint32_t w4_patch_halo = 0u, w4_delta_decoupled_gates = 0u, w4_delta_decay_write_scale = 0u;
    uint32_t w4_attn_mix_gate = 0u, w4_attn_hyp_evict = 0u;
    float  w4_patch_ent_quantile = 0.0f, w4_patch_len_reg = 0.0f, w4_delta_integral_mix = 0.0f;
    bool   has_w4_patch_ent_q = false, has_w4_patch_len_reg = false, has_w4_delta_int = false;
    uint32_t lorentz_readout_flag = 0u;
    float    lorentz_curv = 0.0f, lorentz_mix_init = 0.0f;
    bool     has_lorentz_curv = false, has_lorentz_mix_init = false;
    int      euclidparam_embed_flag = -1, euclidparam_readout_flag = -1;
    int      euclidparam_reparam_dir = 0; /* +1: z->ball rows, -1: ball->z rows */
    float    euclidparam_radius = 1.0f;
    bool     has_euclidparam_radius = false;
    double muon_soft_alpha    = 0.0;
    bool   muon_aspect_scale  = false;
    double muon_io_clip       = 0.0;
    double curv_max           = 0.0;
    double spike_rollback_mult = 0.0;
    double max_bn2_guard      = 0.0;
    bool   conformal_lr       = true;
    double conformal_lr_exp   = 1.0;
    bool   hive_store_fast    = true;
    size_t hive_store_max_block_cap = 0u;
    bool   clip_boundary_invariant = true;
    double max_tangent_norm   = 2.0;
    double conformal_lr_floor = 0.05;
    bool   eval_carry         = false;
    size_t eval_carry_tokens  = 0u;
    const char *ctx_schedule_cli = NULL;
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
    const char *physics_scale_mode = "off";
    bool   scale_apply_first  = false;
    const char *gpu_backend_cli = NULL;
    int    gpu_device_cli = -1;
    bool   gpu_device_set = false;
    double gpu_grad_clip = 1.0;
    int    scale_check_every = 0;
    long long scale_min_params = 0;
    long long scale_max_params = 0;
    double scale_eff_rank_high = -1.0;
    double scale_eff_rank_low = -1.0;
    double scale_bn2_thresh = -1.0;
    double scale_energy_floor = -1.0;
    double scale_max_bpc_delta = -1.0;
    double scale_entropy_high = -1.0;
    double scale_entropy_low = -1.0;
    double scale_interior_bound = -1.0;
    double scale_parity_tol = -1.0;
    double scale_stall_slope = -1.0;
    double scale_stall_curv_vel = -1.0;
    double scale_degrade_slope = -1.0;
    const char *scale_json_path = NULL;
    int    scale_ffn_step = 0;
    int    scale_min_d_ff = 0;
    bool   family_scale_mode = false;
    long long family_target_params = 0;
    int    family_target_layers = 0;
    int    family_target_ff = 0;
    int    family_target_loops = 0;
    double family_tolerance = -1.0;
    double family_parity_tol = -1.0;
    const char *family_report_path = NULL;
    int    ball_lora_rank = 0;
    double ball_lora_alpha = 0.0;
    const char *ball_lora_save = NULL;
    const char *scorecard_json_path = NULL;
    WuBuWave3Overrides w3;
    memset(&w3, 0, sizeof(w3));
    bool   spec_mtp         = false;
    bool   omni_vocab       = false;
    bool   zephyr_selftest  = false;
    bool   audio_bands_cli  = true;
    bool   kodak_layout_cli = true;
    double band_edges_cli[WUBU_BAND_COUNT];
    wubu_band_default_edges_hz(band_edges_cli);
    const char *audio_tokens_wav = NULL;
    const char *audio_tokens_out = NULL;
    bool   plato_key_selftest = false;
    const char *absorb_mother_seed_path = NULL;
    uint32_t absorb_row_offset = 0u;
    const char *graft_mother_seed_path = NULL;
    const char *graft_teacher_balls_path = NULL;
    uint64_t graft_block_rows = 0u;
    uint64_t graft_max_rows = 0u;
    int      graft_steps = 0;
    int      graft_batch = 0;
    double   graft_lr = 0.0;
    double   graft_bn2_max = 0.0;
    double   graft_min_bpc_drop = -1.0;
    double   graft_alpha = -1.0;
    const char *nest_into_path = NULL;
    const char *nest_from_paths[WUBU_NEST_MAX_DONORS];
    size_t   nest_from_count = 0u;
    const char *nest_anchors_path = NULL;
    double   nest_match_cka = 0.0;
    uint64_t nest_max_anchors = 0u;
    double   nest_wake_scale = 0.0;
    WuBuShellMergeOrder nest_shell_merge_order = WUBU_SHELL_MERGE_GREEDY;
    bool     nest_allow_partial_attn = false;
    bool     nest_quat_interp = true;
    bool     nest_dry_run = false;
    bool     nest_self_test = false;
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

    /* Live wiring switches: fastpath parity, KV recall, wizard distillation. */
    bool     has_fastpath_cli = false;
    uint32_t fastpath_cli     = 0u;
    bool     fastpath_parity  = false;
    double   fastpath_parity_tol = 1e-6;

    bool     kv_recall        = false;
    WuBuCliKvRecall kv_opts;
    memset(&kv_opts, 0, sizeof(kv_opts));

    bool     wizard_distill   = false;
    WuBuCliWizardDistill wiz_opts;
    memset(&wiz_opts, 0, sizeof(wiz_opts));

    /* Phase 10 plumber switches: every one dispatches a real production path. */
    bool   fastgemm_cli        = false;
    bool   flex_train_cli      = false;
    bool   aether_sync_cli     = false;
    bool   omni_world_cli      = false;
    bool   omni_reason_cli     = false;
    bool   omni_unify_cli      = false;
    bool   omni_systems_cli    = false;

    bool     os_tool_rl       = false;
    uint64_t os_tool_rl_seed  = 0ull;
    uint32_t os_tool_rl_steps = 0u;
    uint32_t os_tool_rl_tasks = 0u;
    uint32_t os_tool_rl_eps   = 0u;
    double   os_tool_rl_bn2   = 0.0;

    bool     speech           = false;
    bool     speech_duplex    = false;
    /* Phase 11 Lane 3: live 1M-context paged-KV + 512K streaming output */
    bool     kv_recall_bench          = false;
    uint32_t kv_recall_probe_bytes    = 1048576u;
    uint32_t kv_recall_needles        = 9u;
    uint32_t kv_recall_depth_buckets  = 5u;
    uint32_t kv_recall_page_tokens    = 128u;
    uint32_t kv_recall_window_tokens  = 256u;
    uint32_t kv_recall_topk_pages     = 1u;
    uint32_t kv_recall_n_heads        = 4u;
    uint32_t kv_recall_retrieval_heads = 3u;
    uint32_t kv_recall_quant          = WUBU_KVFS_PAGER_QUANT_FP16;
    int      kv_recall_salient_pages  = -1;
    int      kv_recall_salient_tokens = -1;
    int      kv_recall_yarn_orig_ctx  = -1;
    double   kv_recall_salience_floor = 0.0;
    double   kv_recall_rope_base      = 0.0;
    double   kv_recall_ntk_scale      = 0.0;
    double   kv_recall_yarn_scale     = 0.0;
    double   kv_recall_pos_phase_weight = 0.0;
    bool     kvfs_pager_bench         = false;
    uint32_t kvfs_bench_tokens        = 4096u;
    uint32_t kvfs_bench_needles       = 4u;
    uint32_t kvfs_bench_topk          = 4u;
    uint32_t kvfs_pager_quant         = WUBU_KVFS_PAGER_QUANT_INT8;
    const char *kvfs_pager_ckpt       = NULL;
    const char *shard_split_path      = NULL;
    const char *shard_verify_path     = NULL;
    const char *shard_dir             = NULL;
    const char *shard_out_path        = NULL;
    const char *shard_manifest_path   = NULL;
    uint64_t    shard_bytes           = 0;
    bool     stream_gen               = false;
    uint32_t output_ring_slots        = 1024u;
    /* G7 long-output decode controls (all off by default). */
    uint32_t repeat_window_cli        = 0u;
    double   repeat_penalty_cli       = 0.0;
    double   frequency_penalty_cli    = 0.0;
    uint32_t ngram_ban_cli            = 0u;
    double   drift_clip_cli           = 0.0;
    uint32_t drift_interval_cli       = 0u;

    int    has_attn_window     = 0;
    int    has_attn_c_init     = 0;
    int    has_attn_c_min      = 0;
    int    has_attn_c_max      = 0;
    int    has_attn_temp       = 0;
    int    has_attn_tbeta      = 0;
    int    has_attn_nest_decay = 0;
    uint32_t attn_window_cli     = 0u;
    int      has_ball_hops       = 0;
    int      has_ball_hop_window = 0;
    int      has_ball_hop_tau    = 0;
    int      has_ball_hop_geo    = 0;
    uint32_t ball_hops_cli       = 0u;
    int      has_attn_agg        = 0;
    uint32_t attn_agg_cli        = 1u;
    int      has_hyp_kv_cache    = 0;
    int      has_hyp_kv_tau      = 0;
    int      has_hyp_kv_cap      = 0;
    uint32_t hyp_kv_cache_cli    = 1u;
    double   hyp_kv_tau_cli      = 1.0;
    uint32_t hyp_kv_cap_cli      = 0u;
    uint32_t ball_hop_window_cli = 1u;
    double   ball_hop_tau_cli    = 0.5;
    double   ball_hop_geo_cli    = 1.0;
    double   attn_c_init_cli     = 0.0;
    double   attn_c_min_cli      = 0.0;
    double   attn_c_max_cli      = 0.0;
    double   attn_temp_cli       = 0.0;
    double   attn_tbeta_cli      = 0.0;
    double   attn_nest_decay_cli = 0.0;
    int      has_mla_rank        = 0;
    int      has_mla_rope_dim    = 0;
    uint32_t mla_rank_cli        = 0u;
    uint32_t mla_rope_dim_cli    = 0u;
    uint32_t canvas_rows_cli     = 0u;
    uint32_t canvas_cols_cli     = 0u;
    uint32_t diffusion_steps_cli = 0u;
    const char *canvas_mask_cli  = NULL;

    WuBuCliTrainOverrides pretrain_ov;
    memset(&pretrain_ov, 0, sizeof(pretrain_ov));
    int        grad_accum      = 1;
    int         accum_steps = 0;
    bool       async_step_cli = false;
    int        async_delay_cli = 1;
    int        async_max_staleness_cli = 1;
    double     async_stale_decay_cli = 1.0;
    double     async_grad_clip_cli = 0.0;
    bool       async_ef_cli = false;
    bool       sphere_layers_cli = false;
    bool       sphere_layers_sync_cli = false;
    bool       linsep_shell_router_cli = false;
    bool       shell_router_cli = false;
    double     shell_router_bias = 0.0;
    bool       has_shell_router_bias = false;
    const char *eval_history_path = NULL;
    int        dist_rank       = 0;
    int        dist_world      = 1;
    int        dist_port       = 29500;
    const char *dist_master    = "127.0.0.1";

    int    steps       = 600;
    int    lr_horizon  = 0;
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
    uint32_t top_k     = 0u;
    uint32_t ttc_budget = 0u;
    double   elr_one_loop_frac = 0.0;
    bool     riemann_opt = false;
    bool     curriculum = false;
    double   riem_kp = 0.5;
    double   riem_ki = 0.05;
    double   riem_kd = 0.0;
    double   riem_chi_target = 0.0;
    bool     nemo_opt = false;
    double   nemo_lr = 0.0;
    double   nemo_curvature = 0.0;
    double   nemo_target_bn2 = 0.20;
    int      nemo_ns_steps = 0;
    double   nemo_max_tangent = 0.0;
    double   nemo_margin = 0.0;
    double   nemo_closure = 0.0;
    bool     nemo_holo = true;
    bool     nemo_adam_baseline = false;
    const char *nemo_manifest_path = NULL;
    bool     guardrails = false;
    double   guard_curvature = 0.0;
    double   guard_max_radius = 0.0;
    double   guard_max_bn2 = 0.0;
    const char *guard_block_pattern = NULL;
    const char *guard_rewrite_from = NULL;
    const char *guard_rewrite_to = NULL;
    const char *lens_json_path = NULL;
    bool     nemo_curate = false;
    double   nemo_curate_curvature = 0.0;
    double   nemo_curate_threshold = 0.0;
    double   nemo_curate_quality_min = -1.0;
    int      nemo_curate_dim = 0;
    double   nemo_curate_max_bn2 = 0.0;
    const char *curator_in = NULL;
    const char *curator_out = NULL;
    bool     nemo_curator_cli = false;

    /* Phase 8 live wiring flags (all knobs default to library configs). */
    bool     nemo_gym = false;
    const char *gym_mode_name = "eval";
    double   gym_curvature = 0.0;
    double   gym_max_bn2 = 0.0;
    double   gym_potential_scale = 0.0;
    double   gym_adv_temperature = 0.0;
    int      gym_train_tasks = 0;
    int      gym_heldout_tasks = 0;
    int      gym_rounds = 0;
    double   gym_step = 0.0;
    double   gym_alpha = 0.0;
    double   gym_min_gain = 0.0;
    int      gym_rollout_turns = 0;
    int      gym_tool_timeout_ms = 0;
    int      gym_harden_episodes = 0;
    uint64_t gym_seed = 0;
    bool     gym_seed_set = false;
    bool     nemo_guard = false;
    const char *guard_text = NULL;
    bool     nemo_speech = false;
    uint32_t speech_frames = 64u;
    uint64_t speech_seed = 0;
    bool     speech_seed_set = false;
    double   speech_snr_min = -1.0;
    double   speech_max_rtf = -1.0;
    double   speech_max_bn2 = -1.0;
    uint32_t speech_vad_attack = 0;
    uint32_t speech_vad_hangover = 0;
    uint32_t speech_barge_confirm = 0;
    uint32_t speech_barge_timeout = 0;
    uint32_t speech_sample_rate = 0;
    uint32_t speech_frame_len = 0;
    uint32_t speech_hop_len = 0;
    const char *teacher_pool_workflow = NULL;
    const char *teacher_pool_json = NULL;
    const char *teacher_pool_script = "scripts/wubu_teacher_pool.py";
    const char *teacher_pool_secrets_file = NULL;
    bool     teacher_pool_no_secrets_file = false;
    const char *infer_mode = NULL;
    const char *tool_name = "wubu";
    bool   tool_exec     = false;
    bool   save_explicit = false;
    bool   rlvr_grpo     = false;
    uint32_t grpo_group_size = 8u;
    double   grpo_beta       = 0.05;
    uint32_t grpo_steps      = 12u;
    double   grpo_lr         = 0.0;
    uint32_t grpo_tasks      = 1u;
    uint32_t grpo_epochs     = 2u;
    bool   hyper_rl          = false;
    bool   hyper_rl_off      = false;
    uint32_t hyper_rl_steps  = 8u;
    uint32_t hyper_rl_group  = 4u;
    double   hyper_rl_lr     = 0.0005;
    uint32_t hyper_rl_heldout = 0u;
    uint32_t hyper_rl_curriculum = 0u;
    uint32_t hyper_rl_tasks = 0u;
    double   hyper_rl_kl_beta = -1.0;
    double   hyper_rl_temperature = 0.0;
    bool     rl_train        = false;
    bool     rl_eval_only    = false;
    uint32_t rl_steps        = 0u;
    uint32_t rl_group_size   = 0u;
    uint32_t rl_epochs       = 0u;
    uint32_t rl_tasks        = 0u;
    uint32_t rl_heldout      = 0u;
    uint32_t rl_eval_every   = 0u;
    uint32_t rl_operand_max  = 0u;
    uint32_t rl_max_digits   = 0u;
    uint32_t rl_domain_mask  = 0u;
    uint64_t rl_seed         = 0u;
    uint64_t rl_holdout_seed = 0u;
    double   rl_lr           = 0.0;
    double   rl_beta         = -1.0;
    double   rl_clip_eps     = -1.0;
    double   rl_dense_weight = -1.0;
    double   rl_max_bn2      = 0.0;
    double   rl_max_kl       = -1.0;
    double   rl_max_drop     = -1.0;
    const char *rl_report    = NULL;
    bool         continual_train   = false;
    uint32_t     continual_steps   = 0u;
    const char  *continual_report  = NULL;
    const char  *continual_ledger_path = NULL;
    bool         continual_hebb = false;
    const char  *continual_hebb_path = NULL;
    double       continual_hebb_lr = -1.0;
    double       continual_hebb_decay = -1.0;
    double       continual_hebb_gate = -1.0;
    double       continual_hebb_radius = -1.0;
    long         continual_hebb_nfeat = 0;
    double       continual_hebb_gain = -1.0;
    const char  *continual_payload_path  = NULL;
    const char  *continual_response_path = NULL;
    const char  *continual_canary_path   = NULL;
    const char  *continual_locality_canary_path = NULL;
    double       continual_reward  = 1.0;
    bool         continual_reward_set = false;
    const char  *continual_update_mode = NULL;
    double       continual_icl_threshold = 0.05;
    bool         continual_icl_threshold_set = false;
    long         continual_sdft_tokens = 0;
    double       continual_sdft_temp = -1.0;
    long         continual_sdft_seed = 0;
    double       continual_isdft_rho = -1.0;
    bool         physics_scale_set = false;
    bool         continual_scale_calibrate = true;
    double       continual_rank_high_margin = -1.0;
    double       continual_rank_low_margin = -1.0;
    double       continual_entropy_high_margin = -1.0;
    double       continual_entropy_low_margin = -1.0;
    double       continual_fisher_high_factor = -1.0;
    double       continual_fisher_low_factor = -1.0;
    double       continual_bn2_margin = -1.0;
    double       continual_bpc_deviation = -1.0;
    int          continual_bpc_sustain = -1;
    int          continual_baseline_refresh = -1;
    long long    continual_baseline_probe_bytes = -1;
    long long    continual_baseline_grad_bytes = -1;
    const char *kv_fs_dir    = NULL;
    uint32_t kv_fs_tokens    = 4096u;
    uint32_t kv_fs_needles   = 3u;
    uint32_t kv_fs_topk      = 4u;
    const char *quantize_bitball_in = NULL;
    const char *quantize_bitball_out = NULL;
    const char *eval_bitball_path = NULL;
    uint32_t moe_experts = 0u, moe_topk = 0u, moe_hidden = 0u;
    uint32_t moe_steps = 0u, moe_reps = 0u;
    double moe_bias_rate = 0.0;
    uint32_t bitball_group_size = 0u;
    uint32_t bitball_encoding = (uint32_t)WUBU_BITBALL_PACK_BASE3;
    double bitball_threshold_ratio = -1.0;
    uint32_t bitball_repeats = 16u, bitball_batch = 8u;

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
        else if (strcmp(argv[i], "--save") == 0 && i + 1 < argc) {       save_path    = argv[++i]; save_explicit = true; }
        else if (strcmp(argv[i], "--load") == 0 && i + 1 < argc)         load_path    = argv[++i];
        else if (strcmp(argv[i], "--eval") == 0 && i + 1 < argc)         eval_path    = argv[++i];
        else if (strcmp(argv[i], "--eval-logprobs") == 0 && i + 1 < argc) eval_lp_path = argv[++i];
        else if (strcmp(argv[i], "--stdin-jsonl") == 0)                  stdin_jsonl  = true;
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc)       prompt       = argv[++i];
        else if (strcmp(argv[i], "--bench-json") == 0)                   bench_json   = true;
        else if (strcmp(argv[i], "--bench-warmups") == 0 && i + 1 < argc)
            bench_warmups = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--bench-trials") == 0 && i + 1 < argc)
            bench_trials = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--bench-prefill-tokens") == 0 && i + 1 < argc)
            bench_prefill_tokens = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--bench-decode-tokens") == 0 && i + 1 < argc)
            bench_decode_tokens = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--interactive") == 0)                  interactive  = true;
        else if (strcmp(argv[i], "--live") == 0)                         live_mode    = true;
        else if (strcmp(argv[i], "--allow-ungated-live-adapt") == 0)     allow_ungated_live_adapt = true;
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
        else if (strcmp(argv[i], "--elr-one-loop-frac") == 0 && i + 1 < argc) {
            char *endp = NULL;
            double v = strtod(argv[++i], &endp);
            if (!endp || *endp != '\0' || !isfinite(v) || v < 0.0 || v > 1.0) {
                fprintf(stderr, "ERROR: --elr-one-loop-frac must be a number in [0, 1]\n");
                return 2;
            }
            elr_one_loop_frac = v;
        }
        else if (strcmp(argv[i], "--riemann-opt") == 0)                  riemann_opt  = true;
        else if (strcmp(argv[i], "--nemo-opt") == 0)                    nemo_opt     = true;
        else if (strcmp(argv[i], "--nemo-lr") == 0 && i + 1 < argc) {
            nemo_lr = atof(argv[++i]);
            if (!(nemo_lr > 0.0)) nemo_lr = 0.0;
        }
        else if (strcmp(argv[i], "--nemo-curvature") == 0 && i + 1 < argc) {
            nemo_curvature = atof(argv[++i]);
            if (!(nemo_curvature > 0.0)) nemo_curvature = 0.0;
        }
        else if (strcmp(argv[i], "--nemo-target-bn2") == 0 && i + 1 < argc) {
            double v = atof(argv[++i]);
            if (v > 0.0 && v < 1.0) nemo_target_bn2 = v;
        }
        else if (strcmp(argv[i], "--nemo-ns-steps") == 0 && i + 1 < argc) {
            nemo_ns_steps = atoi(argv[++i]);
            if (nemo_ns_steps < 1) nemo_ns_steps = 1;
        }
        else if (strcmp(argv[i], "--nemo-max-tangent") == 0 && i + 1 < argc) {
            nemo_max_tangent = atof(argv[++i]);
            if (!(nemo_max_tangent > 0.0)) nemo_max_tangent = 0.0;
        }
        else if (strcmp(argv[i], "--nemo-margin") == 0 && i + 1 < argc) {
            nemo_margin = atof(argv[++i]);
            if (nemo_margin < 0.0 || nemo_margin >= 1.0) nemo_margin = 0.0;
        }
        else if (strcmp(argv[i], "--nemo-closure") == 0 && i + 1 < argc) {
            nemo_closure = atof(argv[++i]);
            if (!(nemo_closure > 0.0) || nemo_closure >= 1.0) nemo_closure = 0.0;
        }
        else if (strcmp(argv[i], "--nemo-no-holo") == 0)                nemo_holo    = false;
        else if (strcmp(argv[i], "--nemo-adam-baseline") == 0)          nemo_adam_baseline = true;
        else if (strcmp(argv[i], "--nemo-manifest") == 0 && i + 1 < argc)
            nemo_manifest_path = argv[++i];
        else if (strcmp(argv[i], "--guardrails") == 0)                guardrails = true;
        else if (strcmp(argv[i], "--guard-curvature") == 0 && i + 1 < argc) {
            guard_curvature = atof(argv[++i]);
            if (!(guard_curvature > 0.0)) guard_curvature = 0.0;
        }
        else if (strcmp(argv[i], "--guard-max-radius") == 0 && i + 1 < argc) {
            guard_max_radius = atof(argv[++i]);
            if (!(guard_max_radius > 0.0)) guard_max_radius = 0.0;
        }
        else if (strcmp(argv[i], "--guard-max-bn2") == 0 && i + 1 < argc) {
            guard_max_bn2 = atof(argv[++i]);
            if (!(guard_max_bn2 > 0.0) || guard_max_bn2 >= 1.0) guard_max_bn2 = 0.0;
        }
        else if (strcmp(argv[i], "--guard-block-pattern") == 0 && i + 1 < argc)
            guard_block_pattern = argv[++i];
        else if (strcmp(argv[i], "--guard-rewrite-from") == 0 && i + 1 < argc)
            guard_rewrite_from = argv[++i];
        else if (strcmp(argv[i], "--guard-rewrite-to") == 0 && i + 1 < argc)
            guard_rewrite_to = argv[++i];
        else if (strcmp(argv[i], "--lens-json") == 0 && i + 1 < argc)
            lens_json_path = argv[++i];
        else if (strcmp(argv[i], "--nemo-curate") == 0)                  nemo_curate = true;
        else if (strcmp(argv[i], "--nemo-curate-curvature") == 0 && i + 1 < argc) {
            nemo_curate_curvature = atof(argv[++i]);
            if (!(nemo_curate_curvature > 0.0)) nemo_curate_curvature = 0.0;
        }
        else if (strcmp(argv[i], "--nemo-curate-threshold") == 0 && i + 1 < argc) {
            nemo_curate_threshold = atof(argv[++i]);
            if (!(nemo_curate_threshold > 0.0)) nemo_curate_threshold = 0.0;
        }
        else if (strcmp(argv[i], "--nemo-curate-quality-min") == 0 && i + 1 < argc) {
            nemo_curate_quality_min = atof(argv[++i]);
            if (nemo_curate_quality_min < 0.0 || nemo_curate_quality_min > 1.0)
                nemo_curate_quality_min = -1.0;
        }
        else if (strcmp(argv[i], "--nemo-curate-dim") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            if (v >= 2 && v <= 4096) nemo_curate_dim = (int)v;
            else {
                fprintf(stderr, "ERROR: --nemo-curate-dim %ld out of accepted range [2, 4096]\n", v);
                return 2;
            }
        }
        else if (strcmp(argv[i], "--nemo-curator") == 0)                nemo_curator_cli = true;
        else if (strcmp(argv[i], "--nemo-curate-max-bn2") == 0 && i + 1 < argc)
            nemo_curate_max_bn2 = atof(argv[++i]);
        else if (strcmp(argv[i], "--curator-in") == 0 && i + 1 < argc)   curator_in = argv[++i];
        else if (strcmp(argv[i], "--curator-out") == 0 && i + 1 < argc)  curator_out = argv[++i];
        else if (strcmp(argv[i], "--nemo-gym") == 0)                     nemo_gym = true;
        else if (strcmp(argv[i], "--gym-mode") == 0 && i + 1 < argc)     gym_mode_name = argv[++i];
        else if (strcmp(argv[i], "--gym-curvature") == 0 && i + 1 < argc)
            gym_curvature = atof(argv[++i]);
        else if (strcmp(argv[i], "--gym-max-bn2") == 0 && i + 1 < argc)
            gym_max_bn2 = atof(argv[++i]);
        else if (strcmp(argv[i], "--gym-potential-scale") == 0 && i + 1 < argc)
            gym_potential_scale = atof(argv[++i]);
        else if (strcmp(argv[i], "--gym-adv-temperature") == 0 && i + 1 < argc)
            gym_adv_temperature = atof(argv[++i]);
        else if (strcmp(argv[i], "--gym-train-tasks") == 0 && i + 1 < argc)
            gym_train_tasks = atoi(argv[++i]);
        else if (strcmp(argv[i], "--gym-heldout-tasks") == 0 && i + 1 < argc)
            gym_heldout_tasks = atoi(argv[++i]);
        else if (strcmp(argv[i], "--gym-rounds") == 0 && i + 1 < argc)
            gym_rounds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--gym-step") == 0 && i + 1 < argc)
            gym_step = atof(argv[++i]);
        else if (strcmp(argv[i], "--gym-alpha") == 0 && i + 1 < argc)
            gym_alpha = atof(argv[++i]);
        else if (strcmp(argv[i], "--gym-min-gain") == 0 && i + 1 < argc)
            gym_min_gain = atof(argv[++i]);
        else if (strcmp(argv[i], "--gym-rollout-turns") == 0 && i + 1 < argc)
            gym_rollout_turns = atoi(argv[++i]);
        else if (strcmp(argv[i], "--gym-tool-timeout-ms") == 0 && i + 1 < argc)
            gym_tool_timeout_ms = atoi(argv[++i]);
        else if (strcmp(argv[i], "--gym-harden-episodes") == 0 && i + 1 < argc)
            gym_harden_episodes = atoi(argv[++i]);
        else if (strcmp(argv[i], "--gym-seed") == 0 && i + 1 < argc) {
            gym_seed = (uint64_t)strtoull(argv[++i], NULL, 10);
            gym_seed_set = true;
        }
        else if (strcmp(argv[i], "--nemo-guard") == 0)                   nemo_guard = true;
        else if (strcmp(argv[i], "--guard-text") == 0 && i + 1 < argc)   guard_text = argv[++i];
        else if (strcmp(argv[i], "--nemo-speech") == 0)                  nemo_speech = true;
        else if (strcmp(argv[i], "--speech-frames") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            if (v < 1 || v > 4096) {
                fprintf(stderr, "ERROR: --speech-frames %ld out of accepted range [1, 4096]\n", v);
                return 2;
            }
            speech_frames = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--speech-seed") == 0 && i + 1 < argc) {
            speech_seed = (uint64_t)strtoull(argv[++i], NULL, 10);
            speech_seed_set = true;
        }
        else if (strcmp(argv[i], "--speech-snr-min") == 0 && i + 1 < argc)
            speech_snr_min = atof(argv[++i]);
        else if (strcmp(argv[i], "--speech-max-rtf") == 0 && i + 1 < argc)
            speech_max_rtf = atof(argv[++i]);
        else if (strcmp(argv[i], "--speech-max-bn2") == 0 && i + 1 < argc)
            speech_max_bn2 = atof(argv[++i]);
        else if (strcmp(argv[i], "--speech-vad-attack") == 0 && i + 1 < argc)
            speech_vad_attack = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--speech-vad-hangover") == 0 && i + 1 < argc)
            speech_vad_hangover = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--speech-barge-confirm") == 0 && i + 1 < argc)
            speech_barge_confirm = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--speech-barge-timeout") == 0 && i + 1 < argc)
            speech_barge_timeout = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--speech-sample-rate") == 0 && i + 1 < argc)
            speech_sample_rate = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--speech-frame-len") == 0 && i + 1 < argc)
            speech_frame_len = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--speech-hop-len") == 0 && i + 1 < argc)
            speech_hop_len = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--teacher-pool") == 0 && i + 1 < argc)
            teacher_pool_workflow = argv[++i];
        else if (strcmp(argv[i], "--teacher-pool-json") == 0 && i + 1 < argc)
            teacher_pool_json = argv[++i];
        else if (strcmp(argv[i], "--teacher-pool-script") == 0 && i + 1 < argc)
            teacher_pool_script = argv[++i];
        else if (strcmp(argv[i], "--teacher-pool-secrets-file") == 0 && i + 1 < argc)
            teacher_pool_secrets_file = argv[++i];
        else if (strcmp(argv[i], "--teacher-pool-no-secrets-file") == 0)
            teacher_pool_no_secrets_file = true;
        else if (strcmp(argv[i], "--curriculum") == 0)                   curriculum   = true;
        else if (strcmp(argv[i], "--ttc-budget") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            if (v < 0 || v > 4096L) {
                fprintf(stderr, "ERROR: --ttc-budget must be in [0, 4096]\n");
                return 2;
            }
            ttc_budget = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--riem-kp") == 0 && i + 1 < argc) {
            riem_kp = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--riem-ki") == 0 && i + 1 < argc) {
            riem_ki = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--riem-kd") == 0 && i + 1 < argc) {
            riem_kd = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--riem-chi-target") == 0 && i + 1 < argc) {
            riem_chi_target = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--contrastive-loop") == 0 && i + 1 < argc) {
            contrastive_gamma = atof(argv[++i]);
            if (contrastive_gamma < 0.0) contrastive_gamma = 0.0;
            has_contrastive = true;
        }
        else if ((strcmp(argv[i], "--distill-teacher") == 0 ||
                  strcmp(argv[i], "--distill-teacher-bin") == 0) && i + 1 < argc) {
            distill_teacher_path = argv[++i];
        }
        else if (strcmp(argv[i], "--distill-logits") == 0 && i + 1 < argc) {
            distill_logits_path = argv[++i];
        }
        else if (strcmp(argv[i], "--distill-alpha") == 0 && i + 1 < argc) {
            distill_alpha = atof(argv[++i]);
            if (distill_alpha < 0.0) distill_alpha = 0.0;
            if (distill_alpha > 1.0) distill_alpha = 1.0;
        }
        else if (strcmp(argv[i], "--distill-temp") == 0 && i + 1 < argc) {
            distill_temp = atof(argv[++i]);
            if (distill_temp <= 0.0) distill_temp = 1.0;
        }
        else if (strcmp(argv[i], "--distill-infonce") == 0 && i + 1 < argc) {
            distill_infonce = atof(argv[++i]);
            if (distill_infonce < 0.0) distill_infonce = 0.0;
        }
        else if (strcmp(argv[i], "--distill-curv") == 0 && i + 1 < argc) {
            distill_curv = atof(argv[++i]);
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
        else if (strcmp(argv[i], "--shell-scale") == 0 && i + 1 < argc) {
            const char *sv = argv[++i];
            shell_scale = (strcmp(sv, "PHI") == 0 || strcmp(sv, "phi") == 0)
                        ? 1.6180339887498948482 : atof(sv);
            if (shell_scale <= 0.0) shell_scale = 1.0;
            has_shell_scale = true;
        }
        else if (strcmp(argv[i], "--shell-spread-lambda") == 0 && i + 1 < argc) {
            shell_spread_lambda = atof(argv[++i]);
            if (shell_spread_lambda < 0.0) shell_spread_lambda = 0.0;
            has_shell_spread_lambda = true;
        }
        else if (strcmp(argv[i], "--entail-cone-weight") == 0 && i + 1 < argc) {
            entail_cone_weight = atof(argv[++i]);
            if (entail_cone_weight < 0.0) entail_cone_weight = 0.0;
            has_entail_cone_weight = true;
        }
        else if (strcmp(argv[i], "--ball-vae-weight") == 0 && i + 1 < argc) {
            ball_vae_weight = atof(argv[++i]);
            if (!(ball_vae_weight >= 0.0)) ball_vae_weight = 0.0;
            has_ball_vae_weight = true;
        }
        else if (strcmp(argv[i], "--ball-vae-sigma") == 0 && i + 1 < argc) {
            ball_vae_sigma = atof(argv[++i]);
            if (!(ball_vae_sigma > 0.0) || ball_vae_sigma > 2.0) ball_vae_sigma = 0.05;
            has_ball_vae_sigma = true;
        }
        else if (strcmp(argv[i], "--entail-cone-aperture") == 0 && i + 1 < argc) {
            entail_cone_aperture = atof(argv[++i]);
            if (!(entail_cone_aperture > 0.0) || entail_cone_aperture > 1.5707963267948966)
                entail_cone_aperture = 0.5;
            has_entail_cone_aperture = true;
        }
        else if (strcmp(argv[i], "--entail-cone-grad-cap") == 0 && i + 1 < argc) {
            entail_cone_grad_cap = atof(argv[++i]);
            if (entail_cone_grad_cap < 0.0) entail_cone_grad_cap = 0.0;
            has_entail_cone_grad_cap = true;
        }
        else if (strcmp(argv[i], "--shell-schedule-warmup") == 0 && i + 1 < argc) {
            shell_schedule_warmup = atoi(argv[++i]);
            if (shell_schedule_warmup < 0) shell_schedule_warmup = 0;
            has_shell_schedule_warmup = true;
        }
        else if (strcmp(argv[i], "--shell-schedule-decay") == 0 && i + 1 < argc) {
            shell_schedule_decay = atof(argv[++i]);
            if (shell_schedule_decay < 0.0) shell_schedule_decay = 0.0;
            has_shell_schedule_decay = true;
        }
        else if (strcmp(argv[i], "--ball-infonce-weight") == 0 && i + 1 < argc) {
            ball_infonce_weight = atof(argv[++i]);
            if (ball_infonce_weight < 0.0) ball_infonce_weight = 0.0;
            has_ball_infonce_weight = true;
        }
        else if (strcmp(argv[i], "--ball-infonce-temp") == 0 && i + 1 < argc) {
            ball_infonce_temp = atof(argv[++i]);
            if (!(ball_infonce_temp > 0.0)) ball_infonce_temp = 0.2;
            has_ball_infonce_temp = true;
        }
        else if (strcmp(argv[i], "--ball-infonce-stride") == 0 && i + 1 < argc) {
            ball_infonce_stride = atoi(argv[++i]);
            if (ball_infonce_stride < 1) ball_infonce_stride = 1;
            has_ball_infonce_stride = true;
        }
        else if (strcmp(argv[i], "--curv-init-frac") == 0 && i + 1 < argc) {
            curv_init_frac = atof(argv[++i]);
            has_curv_init_frac = true;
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
        else if (strcmp(argv[i], "--patch-mode") == 0 && i + 1 < argc) {
            const char *mode = argv[++i];
            if (strcmp(mode, "entropy") == 0) patch_mode_cli = 1;
            else if (strcmp(mode, "fixed") == 0) patch_mode_cli = 0;
            else if (strcmp(mode, "1") == 0) patch_mode_cli = 1;
            else if (strcmp(mode, "0") == 0) patch_mode_cli = 0;
            else {
                fprintf(stderr, "ERROR: --patch-mode must be fixed|entropy (got %s)\n", mode);
                return 2;
            }
            has_patch_mode = true;
        }
        else if (strcmp(argv[i], "--patch-max-bytes") == 0 && i + 1 < argc) {
            patch_max_bytes = atoi(argv[++i]);
            if (patch_max_bytes < 2) patch_max_bytes = 2;
            if (patch_max_bytes > (int)WUBU_MODEL_MAX_PATCH_SIZE)
                patch_max_bytes = (int)WUBU_MODEL_MAX_PATCH_SIZE;
            has_patch_max_bytes = true;
        }
        else if (strcmp(argv[i], "--patch-ctx-scale") == 0 && i + 1 < argc) {
            patch_ctx_scale = atof(argv[++i]);
            if (!(patch_ctx_scale >= 1.0)) patch_ctx_scale = 1.0;
            if (patch_ctx_scale > 64.0) patch_ctx_scale = 64.0;
            has_patch_ctx_scale = true;
        }
        else if (strcmp(argv[i], "--delta-mem") == 0)                    delta_mem    = true;
        else if (strcmp(argv[i], "--omni-vocab") == 0)                   omni_vocab   = true;
        else if (strcmp(argv[i], "--omni-encode-wav") == 0 && i + 1 < argc) omni_wav_path = argv[++i];
        else if (strcmp(argv[i], "--omni-encode-rgb") == 0 && i + 1 < argc) omni_rgb_path = argv[++i];
        else if (strcmp(argv[i], "--omni-patch-size") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) omni_patch_size = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--omni-quant-levels") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v >= 2) omni_quant_levels = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--hpq-stages") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v >= 0) omni_hpq_stages = v;
        }
        else if (strcmp(argv[i], "--hpq-codewords") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v >= 0) omni_hpq_codewords = v;
        }
        else if (strcmp(argv[i], "--omni-gen-tokens") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v >= 0) omni_gen_tokens = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--omni-min-snr") == 0 && i + 1 < argc) {
            omni_min_snr_db = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--zephyr-selftest") == 0)              zephyr_selftest = true;
        else if (strcmp(argv[i], "--audio-bands") == 0)                  audio_bands_cli = true;
        else if (strcmp(argv[i], "--no-audio-bands") == 0)               audio_bands_cli = false;
        else if (strcmp(argv[i], "--kodak-layout") == 0)                 kodak_layout_cli = true;
        else if (strcmp(argv[i], "--no-kodak-layout") == 0)              kodak_layout_cli = false;
        else if (strcmp(argv[i], "--band-edges") == 0 && i + 1 < argc) {
            if (parse_band_edges(argv[++i], band_edges_cli) != 0) {
                fprintf(stderr, "ERROR: --band-edges expects %u comma-separated Hz values\n",
                        (unsigned)WUBU_BAND_COUNT);
                return 2;
            }
        }
        else if (strcmp(argv[i], "--audio-tokens-wav") == 0 && i + 1 < argc) audio_tokens_wav = argv[++i];
        else if (strcmp(argv[i], "--audio-tokens-out") == 0 && i + 1 < argc) audio_tokens_out = argv[++i];
        else if (strcmp(argv[i], "--plato-key-selftest") == 0)           plato_key_selftest = true;
        else if (strcmp(argv[i], "--absorb-mother-seed") == 0 && i + 1 < argc) absorb_mother_seed_path = argv[++i];
        else if (strcmp(argv[i], "--absorb-row-offset") == 0 && i + 1 < argc) absorb_row_offset = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--graft-mother-seed") == 0 && i + 1 < argc) graft_mother_seed_path = argv[++i];
        else if (strcmp(argv[i], "--nest-into") == 0 && i + 1 < argc) nest_into_path = argv[++i];
        else if (strcmp(argv[i], "--nest-from") == 0 && i + 1 < argc) {
            if (nest_from_count < WUBU_NEST_MAX_DONORS)
                nest_from_paths[nest_from_count++] = argv[++i];
            else
                ++i;
        }
        else if (strcmp(argv[i], "--nest-anchors") == 0 && i + 1 < argc) nest_anchors_path = argv[++i];
        else if (strcmp(argv[i], "--nest-match-cka") == 0 && i + 1 < argc) nest_match_cka = atof(argv[++i]);
        else if (strcmp(argv[i], "--nest-max-anchors") == 0 && i + 1 < argc) nest_max_anchors = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--nest-wake") == 0 && i + 1 < argc) nest_wake_scale = atof(argv[++i]);
        else if (strcmp(argv[i], "--shell-merge-order") == 0 && i + 1 < argc) {
            if (wubu_shell_merge_order_parse(argv[++i], &nest_shell_merge_order) != 0) {
                fprintf(stderr, "ERROR: --shell-merge-order expects greedy|dasgupta\n");
                return 2;
            }
        }
        else if (strcmp(argv[i], "--nest-allow-partial-attn") == 0) nest_allow_partial_attn = true;
        else if (strcmp(argv[i], "--quat-shell-interp") == 0) nest_quat_interp = true;
        else if (strcmp(argv[i], "--no-quat-shell-interp") == 0) nest_quat_interp = false;
        else if (strcmp(argv[i], "--nest-dry-run") == 0) nest_dry_run = true;
        else if (strcmp(argv[i], "--nest-merge-selftest") == 0) nest_self_test = true;
        else if (strcmp(argv[i], "--graft-teacher-balls") == 0 && i + 1 < argc) graft_teacher_balls_path = argv[++i];
        else if (strcmp(argv[i], "--graft-block-rows") == 0 && i + 1 < argc) graft_block_rows = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--graft-max-rows") == 0 && i + 1 < argc) graft_max_rows = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--graft-steps") == 0 && i + 1 < argc) graft_steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--graft-batch") == 0 && i + 1 < argc) graft_batch = atoi(argv[++i]);
        else if (strcmp(argv[i], "--graft-lr") == 0 && i + 1 < argc) graft_lr = atof(argv[++i]);
        else if (strcmp(argv[i], "--graft-bn2-max") == 0 && i + 1 < argc) graft_bn2_max = atof(argv[++i]);
        else if (strcmp(argv[i], "--graft-min-bpc-drop") == 0 && i + 1 < argc) graft_min_bpc_drop = atof(argv[++i]);
        else if (strcmp(argv[i], "--graft-alpha") == 0 && i + 1 < argc) graft_alpha = atof(argv[++i]);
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
        else if (strcmp(argv[i], "--hyp-rmsnorm") == 0)           hyp_rmsnorm = true;
        else if (strcmp(argv[i], "--hyp-rope") == 0)              hyp_rope = true;
        else if (strcmp(argv[i], "--radial-tower") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v < 0) v = 0;
            if (v > (int)WUBU_RADIAL_TOWER_LEARNED) v = (int)WUBU_RADIAL_TOWER_LEARNED;
            radial_tower_cli = v;
        }
        else if (strcmp(argv[i], "--complex-block") == 0) {
            complex_block_cli = 1;
            if (i + 1 < argc &&
                (strcmp(argv[i + 1], "0") == 0 || strcmp(argv[i + 1], "1") == 0))
                complex_block_cli = atoi(argv[++i]);
        }
        else if (strcmp(argv[i], "--no-complex-block") == 0)      complex_block_cli = 0;
        else if (strcmp(argv[i], "--radial-tower-levels") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v < 1) v = 1;
            if (v > (int)WUBU_RADIAL_TOWER_MAX_LEVELS) v = (int)WUBU_RADIAL_TOWER_MAX_LEVELS;
            radial_tower_levels_cli = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--fmatrix-mix") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v < 0) v = 0;
            if (v > (int)WUBU_FMATRIX_MIX_ON) v = (int)WUBU_FMATRIX_MIX_ON;
            fmatrix_mix_cli = v;
        }
        else if (strcmp(argv[i], "--fmatrix-mix-block") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            fmatrix_mix_block_cli = (v < 0) ? WUBU_FMATRIX_MIX_BLOCK_LAST : (uint32_t)v;
        }
        else if (strcmp(argv[i], "--fmatrix-mix-power") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v < 0) v = 0;
            fmatrix_mix_power_cli = (uint32_t)v;
            has_fmatrix_mix_power = 1;
        }
        else if (strcmp(argv[i], "--attn-score-softcap") == 0 && i + 1 < argc) {
            attn_score_softcap = atof(argv[++i]);
            if (attn_score_softcap < 0.0) attn_score_softcap = 0.0;
            has_attn_score_softcap = true;
        }
        else if (strcmp(argv[i], "--head-gate") == 0)             head_gate = true;
        else if (strcmp(argv[i], "--value-res") == 0)             value_res = true;
        else if (strcmp(argv[i], "--res-scale") == 0)             res_scale = true;
        else if (strcmp(argv[i], "--tie-embeddings") == 0)        tie_embeddings = true;
        else if (strcmp(argv[i], "--geodesic-decode") == 0)       geodesic_decode = true;
        else if (strcmp(argv[i], "--geodesic-curv") == 0 && i + 1 < argc) {
            geodesic_curv = atof(argv[++i]);
            has_geodesic_curv = true;
        }
        else if (strcmp(argv[i], "--geodesic-tau") == 0 && i + 1 < argc) {
            geodesic_tau_init = atof(argv[++i]);
            has_geodesic_tau_init = true;
        }
        else if (strcmp(argv[i], "--geodesic-tau-min") == 0 && i + 1 < argc) {
            geodesic_tau_min = atof(argv[++i]);
            has_geodesic_tau_min = true;
        }
        else if (strcmp(argv[i], "--geodesic-tau-max") == 0 && i + 1 < argc) {
            geodesic_tau_max = atof(argv[++i]);
            has_geodesic_tau_max = true;
        }
        else if (strcmp(argv[i], "--geodesic-max-dist2") == 0 && i + 1 < argc) {
            geodesic_max_dist2 = atof(argv[++i]);
            has_geodesic_max_dist2 = true;
        }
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
        else if (strcmp(argv[i], "--d-model") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            if (v < 8) {
                fprintf(stderr, "ERROR: --d-model must be >= 8 (got %ld)\n", v);
                return 1;
            }
            d_model_cli = (int)v;
        }
        else if (strcmp(argv[i], "--n-layers") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            if (v < 1) {
                fprintf(stderr, "ERROR: --n-layers must be >= 1 (got %ld)\n", v);
                return 1;
            }
            n_layers_cli = (int)v;
        }
        else if (strcmp(argv[i], "--n-heads") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            if (v < 1) {
                fprintf(stderr, "ERROR: --n-heads must be >= 1 (got %ld)\n", v);
                return 1;
            }
            n_heads_cli = (int)v;
        }
        else if (strcmp(argv[i], "--ctx-len") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            if (v < 2) {
                fprintf(stderr, "ERROR: --ctx-len must be >= 2 (got %ld)\n", v);
                return 1;
            }
            ctx_len_cli = (int)v;
        }
        else if (strcmp(argv[i], "--ctx-schedule") == 0 && i + 1 < argc) {
            ctx_schedule_cli = argv[++i];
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
        else if (strcmp(argv[i], "--curv-moe-experts") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            curv_moe_experts = (v > 1) ? (uint32_t)v : 0u;
        }
        else if (strcmp(argv[i], "--curv-moe-off") == 0) {
            curv_moe_off = true;
        }
        else if (strcmp(argv[i], "--curv-moe-topk") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            curv_moe_topk = (v > 0) ? (uint32_t)v : 1u;
        }
        else if (strcmp(argv[i], "--curv-moe-hidden") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            curv_moe_hidden = (v > 0) ? (uint32_t)v : 0u;
        }
        else if (strcmp(argv[i], "--curv-moe-euclid") == 0) {
            curv_moe_euclid = true;
        }
        else if (strcmp(argv[i], "--curv-moe-temp") == 0 && i + 1 < argc) {
            curv_moe_temp = (float)atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--curv-moe-balance") == 0 && i + 1 < argc) {
            curv_moe_balance = (float)atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--curv-moe-curv") == 0 && i + 1 < argc) {
            curv_moe_curv = (float)atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--ball-moe-experts") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            ball_moe_experts = (v > 1) ? (uint32_t)v : 0u;
        }
        else if (strcmp(argv[i], "--ball-moe-topk") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            ball_moe_topk = (v > 0) ? (uint32_t)v : 1u;
        }
        else if (strcmp(argv[i], "--ball-moe-hidden") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            ball_moe_hidden = (v > 0) ? (uint32_t)v : 0u;
        }
        else if (strcmp(argv[i], "--ball-moe-shared") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            ball_moe_shared = (v > 0) ? (uint32_t)v : 0u;
        }
        else if (strcmp(argv[i], "--ball-moe-euclid") == 0) {
            ball_moe_euclid = true;
        }
        else if (strcmp(argv[i], "--ball-moe-temp") == 0 && i + 1 < argc) {
            ball_moe_temp = (float)atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--ball-moe-balance") == 0 && i + 1 < argc) {
            ball_moe_balance = (float)atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--ball-moe-bias-rate") == 0 && i + 1 < argc) {
            ball_moe_bias_rate = (float)atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--mtp-tie-head") == 0)          mtp_tie_head = true;
        else if (strcmp(argv[i], "--patch-local-rec") == 0)       patch_local_rec = true;
        else if (strcmp(argv[i], "--mla-rank") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            if (v < 0) v = 0;
            mla_rank_cli = (uint32_t)v;
            has_mla_rank = 1;
        }
        else if (strcmp(argv[i], "--mla-rope-dim") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            if (v < 0) v = 0;
            mla_rope_dim_cli = (uint32_t)v;
            has_mla_rope_dim = 1;
        }
        else if (strcmp(argv[i], "--canvas-rows") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            canvas_rows_cli = (v > 0) ? (uint32_t)v : 0u;
        }
        else if (strcmp(argv[i], "--canvas-cols") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            canvas_cols_cli = (v > 0) ? (uint32_t)v : 0u;
        }
        else if (strcmp(argv[i], "--diffusion-steps") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            diffusion_steps_cli = (v > 0) ? (uint32_t)v : 0u;
        }
        else if (strcmp(argv[i], "--canvas-mask") == 0 && i + 1 < argc) {
            canvas_mask_cli = argv[++i];
        }
        else if (strcmp(argv[i], "--attn-window") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            attn_window_cli = (v > 0) ? (uint32_t)v : 0u;
            has_attn_window = 1;
        }
        else if (strcmp(argv[i], "--ball-hops") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            ball_hops_cli = (v > 0) ? (uint32_t)v : 0u;
            has_ball_hops = 1;
        }
        else if (strcmp(argv[i], "--ball-hop-window") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            ball_hop_window_cli = (v > 0) ? (uint32_t)v : 1u;
            has_ball_hop_window = 1;
        }
        else if (strcmp(argv[i], "--ball-hop-tau") == 0 && i + 1 < argc) {
            ball_hop_tau_cli = atof(argv[++i]);
            has_ball_hop_tau = 1;
        }
        else if (strcmp(argv[i], "--ball-hop-geo") == 0 && i + 1 < argc) {
            ball_hop_geo_cli = atof(argv[++i]);
            has_ball_hop_geo = 1;
        }
        else if (strcmp(argv[i], "--hyperbolic-kv-cache") == 0 && i + 1 < argc) {
            hyp_kv_cache_cli = (uint32_t)atoi(argv[++i]);
            has_hyp_kv_cache = 1;
        }
        else if (strncmp(argv[i], "--hyperbolic-kv-cache=", 22) == 0) {
            hyp_kv_cache_cli = (uint32_t)atoi(argv[i] + 22);
            has_hyp_kv_cache = 1;
        }
        else if (strcmp(argv[i], "--hyperbolic-kv-tau") == 0 && i + 1 < argc) {
            hyp_kv_tau_cli = atof(argv[++i]);
            has_hyp_kv_tau = 1;
        }
        else if (strncmp(argv[i], "--hyperbolic-kv-tau=", 20) == 0) {
            hyp_kv_tau_cli = atof(argv[i] + 20);
            has_hyp_kv_tau = 1;
        }
        else if (strcmp(argv[i], "--hyperbolic-kv-cap") == 0 && i + 1 < argc) {
            hyp_kv_cap_cli = (uint32_t)atoi(argv[++i]);
            has_hyp_kv_cap = 1;
        }
        else if (strncmp(argv[i], "--hyperbolic-kv-cap=", 20) == 0) {
            hyp_kv_cap_cli = (uint32_t)atoi(argv[i] + 20);
            has_hyp_kv_cap = 1;
        }
        else if (strcmp(argv[i], "--ball-attn-agg") == 0 && i + 1 < argc) {
            const char *mode = argv[++i];
            if (strcmp(mode, "tangent") == 0) attn_agg_cli = 0u;
            else if (strcmp(mode, "gyromid") == 0) attn_agg_cli = 1u;
            else {
                fprintf(stderr, "ERROR: --ball-attn-agg must be tangent|gyromid (got '%s')\n", mode);
                return 2;
            }
            has_attn_agg = 1;
        }
        else if (strncmp(argv[i], "--ball-attn-agg=", 16) == 0) {
            const char *mode = argv[i] + 16;
            if (strcmp(mode, "tangent") == 0) attn_agg_cli = 0u;
            else if (strcmp(mode, "gyromid") == 0) attn_agg_cli = 1u;
            else {
                fprintf(stderr, "ERROR: --ball-attn-agg must be tangent|gyromid (got '%s')\n", mode);
                return 2;
            }
            has_attn_agg = 1;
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
        else if (strcmp(argv[i], "--attn-entropy-floor") == 0 && i + 1 < argc) {
            pretrain_ov.attn_entropy_floor = atof(argv[++i]);
            pretrain_ov.has_attn_entropy_floor = true;
        }
        else if ((strcmp(argv[i], "--attn-entropy-weight") == 0 ||
                  strcmp(argv[i], "--attn-entropy-lambda") == 0) && i + 1 < argc) {
            pretrain_ov.attn_entropy_weight = atof(argv[++i]);
            if (pretrain_ov.attn_entropy_weight < 0.0) pretrain_ov.attn_entropy_weight = 0.0;
            pretrain_ov.has_attn_entropy_weight = true;
        }
        else if (strcmp(argv[i], "--attn-specnorm") == 0 && i + 1 < argc) {
            pretrain_ov.attn_specnorm = atof(argv[++i]);
            if (pretrain_ov.attn_specnorm < 0.0) pretrain_ov.attn_specnorm = 0.0;
            pretrain_ov.has_attn_specnorm = true;
        }
        else if (strcmp(argv[i], "--attn-specnorm-iters") == 0 && i + 1 < argc) {
            pretrain_ov.attn_specnorm_iters = atoi(argv[++i]);
            pretrain_ov.has_attn_specnorm_iters = true;
        }
        else if (strcmp(argv[i], "--z-loss") == 0 && i + 1 < argc) {
            pretrain_ov.z_loss = atof(argv[++i]);
            if (pretrain_ov.z_loss < 0.0) pretrain_ov.z_loss = 0.0;
            pretrain_ov.has_z_loss = true;
        }
        else if ((strcmp(argv[i], "--opt") == 0 || strcmp(argv[i], "--opt-mode") == 0) &&
                 i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(v, "muon") == 0) pretrain_ov.opt_type = WUBU_OPT_MUON;
            else if (strcmp(v, "riemann-muon") == 0 || strcmp(v, "riemann_muon") == 0)
                pretrain_ov.opt_type = WUBU_OPT_RIEMANN_MUON;
            else if (strcmp(v, "mp2s") == 0) pretrain_ov.opt_type = WUBU_OPT_MP2S;
            else pretrain_ov.opt_type = WUBU_OPT_ADAMW;
            pretrain_ov.has_opt_type = true;
        }
        else if (strcmp(argv[i], "--muon-curv") == 0 && i + 1 < argc) {
            pretrain_ov.muon_curv = atof(argv[++i]);
            pretrain_ov.has_muon_curv = true;
        }
        else if (strcmp(argv[i], "--mp2s") == 0) {
            pretrain_ov.mp2s = true;
            pretrain_ov.has_mp2s = true;
            pretrain_ov.opt_type = WUBU_OPT_MP2S;
            pretrain_ov.has_opt_type = true;
        }
        else if (strcmp(argv[i], "--mp2s-crms") == 0 && i + 1 < argc) {
            pretrain_ov.mp2s_crms = atof(argv[++i]);
            if (pretrain_ov.mp2s_crms <= 0.0) pretrain_ov.mp2s_crms = 0.45;
            pretrain_ov.has_mp2s_crms = true;
        }
        else if (strcmp(argv[i], "--loxorel") == 0) {
            pretrain_ov.loxorel = true;
            pretrain_ov.has_loxorel = true;
        }
        else if (strcmp(argv[i], "--loxorel-eps") == 0 && i + 1 < argc) {
            pretrain_ov.loxorel_eps = atof(argv[++i]);
            if (pretrain_ov.loxorel_eps <= 0.0) pretrain_ov.loxorel_eps = 1e-3;
            pretrain_ov.has_loxorel_eps = true;
        }
        else if (strcmp(argv[i], "--loxorel-gamma") == 0 && i + 1 < argc) {
            pretrain_ov.loxorel_gamma = atof(argv[++i]);
            if (pretrain_ov.loxorel_gamma < 0.0) pretrain_ov.loxorel_gamma = 0.0;
            pretrain_ov.has_loxorel_gamma = true;
        }
        else if (strcmp(argv[i], "--loxorel-eta") == 0 && i + 1 < argc) {
            pretrain_ov.loxorel_eta = atof(argv[++i]);
            pretrain_ov.has_loxorel_eta = true;
        }
        else if (strcmp(argv[i], "--loxorel-omega") == 0 && i + 1 < argc) {
            pretrain_ov.loxorel_omega = atof(argv[++i]);
            pretrain_ov.has_loxorel_omega = true;
        }
        else if (strcmp(argv[i], "--loxorel-beta") == 0 && i + 1 < argc) {
            pretrain_ov.loxorel_beta = atof(argv[++i]);
            pretrain_ov.has_loxorel_beta = true;
        }
        else if (strcmp(argv[i], "--llb") == 0) {
            pretrain_ov.llb = true;
            pretrain_ov.has_llb = true;
        }
        else if (strcmp(argv[i], "--layer-transport") == 0) {
            pretrain_ov.layer_transport = true;
            pretrain_ov.has_layer_transport = true;
        }
        else if (strcmp(argv[i], "--f16-register") == 0) {
            pretrain_ov.f16_register = true;
            pretrain_ov.has_f16_register = true;
        }
        else if (strcmp(argv[i], "--no-f16-register") == 0) {
            pretrain_ov.f16_register = false;
            pretrain_ov.has_f16_register = true;
        }
        else if (strcmp(argv[i], "--tangent-flow") == 0) {
            pretrain_ov.tangent_flow = 1;
            pretrain_ov.has_tangent_flow = true;
        }
        else if (strcmp(argv[i], "--no-tangent-flow") == 0) {
            pretrain_ov.tangent_flow = 0;
            pretrain_ov.has_tangent_flow = true;
        }
        else if (strcmp(argv[i], "--tangent-flow-identity") == 0) {
            pretrain_ov.tangent_flow = 2;
            pretrain_ov.has_tangent_flow = true;
        }
        else if (strcmp(argv[i], "--tangent-flow-rank") == 0 && i + 1 < argc) {
            int rr = atoi(argv[++i]);
            if (rr < 1) rr = 1;
            pretrain_ov.tangent_flow_rank = rr;
            pretrain_ov.has_tangent_flow_rank = true;
        }
        else if (strcmp(argv[i], "--tangent-flow-gain") == 0 && i + 1 < argc) {
            pretrain_ov.tangent_flow_gain = atof(argv[++i]);
            pretrain_ov.has_tangent_flow_gain = true;
        }
        else if (strcmp(argv[i], "--shell-scale") == 0 && i + 1 < argc) {
            const char *sv = argv[++i];
            pretrain_ov.shell_scale = (strcmp(sv, "PHI") == 0 || strcmp(sv, "phi") == 0)
                                    ? 1.6180339887498948482 : atof(sv);
            if (pretrain_ov.shell_scale <= 0.0) pretrain_ov.shell_scale = 1.0;
            pretrain_ov.has_shell_scale = true;
        }
        else if (strcmp(argv[i], "--shell-spread-lambda") == 0 && i + 1 < argc) {
            pretrain_ov.shell_spread_lambda = atof(argv[++i]);
            if (pretrain_ov.shell_spread_lambda < 0.0) pretrain_ov.shell_spread_lambda = 0.0;
            pretrain_ov.has_shell_spread_lambda = true;
        }
        else if (strcmp(argv[i], "--entail-cone-weight") == 0 && i + 1 < argc) {
            pretrain_ov.entail_cone_weight = atof(argv[++i]);
            if (pretrain_ov.entail_cone_weight < 0.0) pretrain_ov.entail_cone_weight = 0.0;
            pretrain_ov.has_entail_cone_weight = true;
        }
        else if (strcmp(argv[i], "--ball-infonce-weight") == 0 && i + 1 < argc) {
            pretrain_ov.ball_infonce_weight = atof(argv[++i]);
            if (pretrain_ov.ball_infonce_weight < 0.0) pretrain_ov.ball_infonce_weight = 0.0;
            pretrain_ov.has_ball_infonce_weight = true;
        }
        else if (strcmp(argv[i], "--ball-infonce-temp") == 0 && i + 1 < argc) {
            pretrain_ov.ball_infonce_temp = atof(argv[++i]);
            if (!(pretrain_ov.ball_infonce_temp > 0.0)) pretrain_ov.ball_infonce_temp = 0.2;
            pretrain_ov.has_ball_infonce_temp = true;
        }
        else if (strcmp(argv[i], "--ball-infonce-stride") == 0 && i + 1 < argc) {
            pretrain_ov.ball_infonce_stride = atoi(argv[++i]);
            if (pretrain_ov.ball_infonce_stride < 1) pretrain_ov.ball_infonce_stride = 1;
            pretrain_ov.has_ball_infonce_stride = true;
        }
        else if (strcmp(argv[i], "--ball-flow-weight") == 0 && i + 1 < argc) {
            pretrain_ov.ball_flow_weight = atof(argv[++i]);
            if (pretrain_ov.ball_flow_weight < 0.0) pretrain_ov.ball_flow_weight = 0.0;
            pretrain_ov.has_ball_flow_weight = true;
        }
        else if (strcmp(argv[i], "--ball-vae-weight") == 0 && i + 1 < argc) {
            pretrain_ov.ball_vae_weight = atof(argv[++i]);
            if (!(pretrain_ov.ball_vae_weight >= 0.0)) pretrain_ov.ball_vae_weight = 0.0;
            pretrain_ov.has_ball_vae_weight = true;
        }
        else if (strcmp(argv[i], "--ball-vae-sigma") == 0 && i + 1 < argc) {
            pretrain_ov.ball_vae_sigma = atof(argv[++i]);
            if (!(pretrain_ov.ball_vae_sigma > 0.0) || pretrain_ov.ball_vae_sigma > 2.0)
                pretrain_ov.ball_vae_sigma = 0.05;
            pretrain_ov.has_ball_vae_sigma = true;
        }
        else if (strcmp(argv[i], "--entail-cone-aperture") == 0 && i + 1 < argc) {
            pretrain_ov.entail_cone_aperture = atof(argv[++i]);
            if (!(pretrain_ov.entail_cone_aperture > 0.0) ||
                pretrain_ov.entail_cone_aperture > 1.5707963267948966)
                pretrain_ov.entail_cone_aperture = 0.5;
            pretrain_ov.has_entail_cone_aperture = true;
        }
        else if (strcmp(argv[i], "--entail-cone-grad-cap") == 0 && i + 1 < argc) {
            pretrain_ov.entail_cone_grad_cap = atof(argv[++i]);
            if (pretrain_ov.entail_cone_grad_cap < 0.0) pretrain_ov.entail_cone_grad_cap = 0.0;
            pretrain_ov.has_entail_cone_grad_cap = true;
        }
        else if (strcmp(argv[i], "--shell-schedule-warmup") == 0 && i + 1 < argc) {
            pretrain_ov.shell_schedule_warmup = atoi(argv[++i]);
            if (pretrain_ov.shell_schedule_warmup < 0) pretrain_ov.shell_schedule_warmup = 0;
            pretrain_ov.has_shell_schedule_warmup = true;
        }
        else if (strcmp(argv[i], "--shell-schedule-decay") == 0 && i + 1 < argc) {
            pretrain_ov.shell_schedule_decay = atof(argv[++i]);
            if (pretrain_ov.shell_schedule_decay < 0.0) pretrain_ov.shell_schedule_decay = 0.0;
            pretrain_ov.has_shell_schedule_decay = true;
        }
        else if (strcmp(argv[i], "--nest-transition") == 0) {
            pretrain_ov.nest_transition = 1;
            pretrain_ov.has_nest_transition = true;
        }
        else if (strcmp(argv[i], "--nest-transition-identity") == 0) {
            pretrain_ov.nest_transition = 2;
            pretrain_ov.has_nest_transition = true;
        }
        else if (strcmp(argv[i], "--nest-descriptor") == 0) {
            pretrain_ov.nest_descriptor = 1;
            pretrain_ov.has_nest_descriptor = true;
        }
        else if (strcmp(argv[i], "--nest-descriptor-control") == 0) {
            pretrain_ov.nest_descriptor = 2;
            pretrain_ov.has_nest_descriptor = true;
        }
        else if (strcmp(argv[i], "--no-nest-descriptor") == 0) {
            pretrain_ov.nest_descriptor = 0;
            pretrain_ov.has_nest_descriptor = true;        }
        else if (strcmp(argv[i], "--nest-boundary") == 0) {
            pretrain_ov.nest_boundary = 1;
            pretrain_ov.has_nest_boundary = true;
        }
        else if (strcmp(argv[i], "--no-nest-boundary") == 0) {
            pretrain_ov.nest_boundary = 0;
            pretrain_ov.has_nest_boundary = true;
        }
        else if (strcmp(argv[i], "--nest-boundary-k") == 0 && i + 1 < argc) {
            pretrain_ov.nest_boundary_k = atoi(argv[++i]);
            if (pretrain_ov.nest_boundary_k < 0) pretrain_ov.nest_boundary_k = 0;
            pretrain_ov.has_nest_boundary_k = true;

        }
        else if (strcmp(argv[i], "--llb-dt") == 0 && i + 1 < argc) {
            pretrain_ov.llb_dt = atof(argv[++i]);
            if (pretrain_ov.llb_dt <= 0.0) pretrain_ov.llb_dt = 1.0;
            pretrain_ov.has_llb_dt = true;
        }
        else if (strcmp(argv[i], "--llb-omega") == 0 && i + 1 < argc) {
            pretrain_ov.llb_omega = atof(argv[++i]);
            pretrain_ov.has_llb_omega = true;
        }
        else if (strcmp(argv[i], "--llb-vtilde-max") == 0 && i + 1 < argc) {
            pretrain_ov.llb_vtilde_max = atof(argv[++i]);
            if (pretrain_ov.llb_vtilde_max <= 0.0) pretrain_ov.llb_vtilde_max = 0.40;
            if (pretrain_ov.llb_vtilde_max >= 1.0) pretrain_ov.llb_vtilde_max = 0.99;
            pretrain_ov.has_llb_vtilde_max = true;
        }
        else if (strcmp(argv[i], "--llb-gamma-h") == 0 && i + 1 < argc) {
            pretrain_ov.llb_gamma_h = atof(argv[++i]);
            if (pretrain_ov.llb_gamma_h <= 0.0) pretrain_ov.llb_gamma_h = 1.0;
            pretrain_ov.has_llb_gamma_h = true;
        }
        else if (strcmp(argv[i], "--llb-lambda-anc") == 0 && i + 1 < argc) {
            pretrain_ov.llb_lambda_anc = atof(argv[++i]);
            if (pretrain_ov.llb_lambda_anc < 0.0) pretrain_ov.llb_lambda_anc = 0.0;
            pretrain_ov.has_llb_lambda_anc = true;
        }
        else if (strcmp(argv[i], "--llb-lambda-par") == 0 && i + 1 < argc) {
            pretrain_ov.llb_lambda_par = atof(argv[++i]);
            if (pretrain_ov.llb_lambda_par <= 0.0) pretrain_ov.llb_lambda_par = 0.15;
            pretrain_ov.has_llb_lambda_par = true;
        }
        else if (strcmp(argv[i], "--llb-m-e2-raw") == 0 && i + 1 < argc) {
            pretrain_ov.llb_m_e2_raw = atof(argv[++i]);
            pretrain_ov.has_llb_m_e2_raw = true;
        }
        else if (strcmp(argv[i], "--llb-e-cap") == 0 && i + 1 < argc) {
            pretrain_ov.llb_e_cap = atof(argv[++i]);
            if (pretrain_ov.llb_e_cap <= 0.0) pretrain_ov.llb_e_cap = 4.0;
            pretrain_ov.has_llb_e_cap = true;
        }
        else if (strcmp(argv[i], "--llb-q-max") == 0 && i + 1 < argc) {
            pretrain_ov.llb_q_max = atof(argv[++i]);
            if (pretrain_ov.llb_q_max <= 0.0) pretrain_ov.llb_q_max = 0.90;
            if (pretrain_ov.llb_q_max >= 1.0) pretrain_ov.llb_q_max = 0.99;
            pretrain_ov.has_llb_q_max = true;
        }
        else if (strcmp(argv[i], "--llb-stem-r0") == 0 && i + 1 < argc) {
            pretrain_ov.llb_stem_r0 = atof(argv[++i]);
            if (pretrain_ov.llb_stem_r0 <= 0.0) pretrain_ov.llb_stem_r0 = 0.75;
            pretrain_ov.has_llb_stem_r0 = true;
        }
        else if (strcmp(argv[i], "--huginn") == 0) {
            pretrain_ov.huginn = true;
            pretrain_ov.has_huginn = true;
        }
        else if (strcmp(argv[i], "--huginn-gamma-m") == 0 && i + 1 < argc) {
            pretrain_ov.huginn_gamma_m = atof(argv[++i]);
            pretrain_ov.has_huginn_gamma_m = true;
        }
        else if (strcmp(argv[i], "--huginn-gamma-a") == 0 && i + 1 < argc) {
            pretrain_ov.huginn_gamma_a = atof(argv[++i]);
            pretrain_ov.has_huginn_gamma_a = true;
        }
        else if (strcmp(argv[i], "--huginn-lambda-anc") == 0 && i + 1 < argc) {
            pretrain_ov.huginn_lambda_anc = atof(argv[++i]);
            pretrain_ov.has_huginn_lambda_anc = true;
        }
        else if (strcmp(argv[i], "--huginn-pre-max") == 0 && i + 1 < argc) {
            pretrain_ov.huginn_pre_max = atoi(argv[++i]);
            if (pretrain_ov.huginn_pre_max < 0) pretrain_ov.huginn_pre_max = 0;
            if (pretrain_ov.huginn_pre_max > 5) pretrain_ov.huginn_pre_max = 5;
            pretrain_ov.has_huginn_pre_max = true;
        }
        else if (strcmp(argv[i], "--huginn-bptt") == 0 && i + 1 < argc) {
            pretrain_ov.huginn_bptt = atoi(argv[++i]);
            if (pretrain_ov.huginn_bptt < 1) pretrain_ov.huginn_bptt = 1;
            if (pretrain_ov.huginn_bptt > 4) pretrain_ov.huginn_bptt = 4;
            pretrain_ov.has_huginn_bptt = true;
        }
        else if (strcmp(argv[i], "--huginn-bridge") == 0) {
            pretrain_ov.huginn_bridge = true;
            pretrain_ov.has_huginn_bridge = true;
        }
        else if (strcmp(argv[i], "--huginn-bridge-angle") == 0 && i + 1 < argc) {
            pretrain_ov.huginn_bridge_angle = atof(argv[++i]);
            pretrain_ov.has_huginn_bridge_angle = true;
        }
        else if (strcmp(argv[i], "--ssm-layers") == 0 && i + 1 < argc) {
            pretrain_ov.ssm_layers_spec = argv[++i];
        }
        else if (strcmp(argv[i], "--linear-attn-mask") == 0 && i + 1 < argc) {
            pretrain_ov.linear_attn_spec = argv[++i];
        }
        else if (strcmp(argv[i], "--ssm-curvature") == 0 && i + 1 < argc) {
            pretrain_ov.ssm_curvature = atof(argv[++i]);
            pretrain_ov.has_ssm_curvature = true;
        }
        else if (strcmp(argv[i], "--nested-balls") == 0 && i + 1 < argc) {
            pretrain_ov.nested_balls = (uint32_t)strtoul(argv[++i], NULL, 10);
            pretrain_ov.has_nested_balls = true;
            if (pretrain_ov.nested_balls == 0u) pretrain_ov.nested_balls = 1u;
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
        } else if (strcmp(argv[i], "--physics-scale") == 0 && i + 1 < argc) {
            physics_scale_mode = argv[++i];
            physics_scale_set = true;
        } else if (strcmp(argv[i], "--scale-apply-first") == 0) {
            scale_apply_first = true;
        } else if (strcmp(argv[i], "--scale-check-every") == 0 && i + 1 < argc) {
            scale_check_every = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--scale-min-params") == 0 && i + 1 < argc) {
            scale_min_params = atoll(argv[++i]);
        } else if (strcmp(argv[i], "--scale-max-params") == 0 && i + 1 < argc) {
            scale_max_params = atoll(argv[++i]);
        } else if (strcmp(argv[i], "--scale-eff-rank-high") == 0 && i + 1 < argc) {
            scale_eff_rank_high = atof(argv[++i]);
        } else if (strcmp(argv[i], "--scale-eff-rank-low") == 0 && i + 1 < argc) {
            scale_eff_rank_low = atof(argv[++i]);
        } else if (strcmp(argv[i], "--scale-bn2-thresh") == 0 && i + 1 < argc) {
            scale_bn2_thresh = atof(argv[++i]);
        } else if (strcmp(argv[i], "--scale-energy-floor") == 0 && i + 1 < argc) {
            scale_energy_floor = atof(argv[++i]);
        } else if (strcmp(argv[i], "--scale-max-bpc-delta") == 0 && i + 1 < argc) {
            scale_max_bpc_delta = atof(argv[++i]);
        } else if (strcmp(argv[i], "--scale-entropy-high") == 0 && i + 1 < argc) {
            scale_entropy_high = atof(argv[++i]);
        } else if (strcmp(argv[i], "--scale-entropy-low") == 0 && i + 1 < argc) {
            scale_entropy_low = atof(argv[++i]);
        } else if (strcmp(argv[i], "--scale-interior-bound") == 0 && i + 1 < argc) {
            scale_interior_bound = atof(argv[++i]);
        } else if (strcmp(argv[i], "--scale-ffn-step") == 0 && i + 1 < argc) {
            scale_ffn_step = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--scale-min-d-ff") == 0 && i + 1 < argc) {
            scale_min_d_ff = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--scale-parity-tol") == 0 && i + 1 < argc) {
            scale_parity_tol = atof(argv[++i]);
        } else if (strcmp(argv[i], "--scale-stall-slope") == 0 && i + 1 < argc) {
            scale_stall_slope = atof(argv[++i]);
        } else if (strcmp(argv[i], "--scale-stall-curv-vel") == 0 && i + 1 < argc) {
            scale_stall_curv_vel = atof(argv[++i]);
        } else if (strcmp(argv[i], "--scale-degrade-slope") == 0 && i + 1 < argc) {
            scale_degrade_slope = atof(argv[++i]);
        } else if (strcmp(argv[i], "--scale-json") == 0 && i + 1 < argc) {
            scale_json_path = argv[++i];
        } else if (strcmp(argv[i], "--family-scale") == 0) {
            family_scale_mode = true;
        } else if (strcmp(argv[i], "--family-target-params") == 0 && i + 1 < argc) {
            family_target_params = atoll(argv[++i]);
        } else if (strcmp(argv[i], "--family-target-layers") == 0 && i + 1 < argc) {
            family_target_layers = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--family-target-ff") == 0 && i + 1 < argc) {
            family_target_ff = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--family-target-loops") == 0 && i + 1 < argc) {
            family_target_loops = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--family-tolerance") == 0 && i + 1 < argc) {
            family_tolerance = atof(argv[++i]);
        } else if (strcmp(argv[i], "--family-parity-tol") == 0 && i + 1 < argc) {
            family_parity_tol = atof(argv[++i]);
        } else if (strcmp(argv[i], "--family-report") == 0 && i + 1 < argc) {
            family_report_path = argv[++i];
        } else if (strcmp(argv[i], "--ball-lora-rank") == 0 && i + 1 < argc) {
            ball_lora_rank = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--ball-lora-alpha") == 0 && i + 1 < argc) {
            ball_lora_alpha = atof(argv[++i]);
        } else if (strcmp(argv[i], "--ball-lora-save") == 0 && i + 1 < argc) {
            ball_lora_save = argv[++i];
        } else if (strcmp(argv[i], "--scorecard-json") == 0 && i + 1 < argc) {
            scorecard_json_path = argv[++i];
        }
        else if (strcmp(argv[i], "--gpu-backend") == 0 && i + 1 < argc) {
            const char *gb = argv[++i];
            if (strcmp(gb, "auto") != 0 && strcmp(gb, "cpu") != 0 &&
                strcmp(gb, "cuda") != 0 && strcmp(gb, "rocm") != 0) {
                fprintf(stderr, "ERROR: --gpu-backend must be auto|cpu|cuda|rocm (got '%s')\n", gb);
                return 2;
            }
            gpu_backend_cli = gb;
        }
        else if (strcmp(argv[i], "--gpu-device") == 0 && i + 1 < argc) {
            char *endp = NULL;
            long gd = strtol(argv[++i], &endp, 10);
            if (!endp || *endp != '\0' || gd < 0 || gd > 65535L) {
                fprintf(stderr, "ERROR: --gpu-device must be an integer in [0, 65535]\n");
                return 2;
            }
            gpu_device_cli = (int)gd;
            gpu_device_set = true;
        }
        else if (strcmp(argv[i], "--gpu-grad-clip") == 0 && i + 1 < argc) {
            double gc = atof(argv[++i]);
            if (!isfinite(gc) || gc < 0.0) {
                fprintf(stderr, "ERROR: --gpu-grad-clip must be finite and >= 0\n");
                return 2;
            }
            gpu_grad_clip = gc;
        }
        else if (strcmp(argv[i], "--loop-curv-exp") == 0 && i + 1 < argc) {
            w3.loop_curv_exp = (float)atof(argv[++i]); w3.has_loop_curv_exp = 1;
        }
        else if (strcmp(argv[i], "--conf-readout-exp") == 0 && i + 1 < argc) {
            w3.conf_readout_exp = (float)atof(argv[++i]); w3.has_conf_readout_exp = 1;
        }
        else if (strcmp(argv[i], "--curv-delta-res") == 0)        w3.has_curv_delta_res = 1;
        else if (strcmp(argv[i], "--conformal-lr") == 0)          conformal_lr = true;
        else if (strcmp(argv[i], "--no-conformal-lr") == 0)       conformal_lr = false;
        else if (strcmp(argv[i], "--hive-store-fast") == 0)       hive_store_fast = true;
        else if (strcmp(argv[i], "--no-hive-store-fast") == 0)    hive_store_fast = false;
        else if (strcmp(argv[i], "--hive-store-max-block-cap") == 0 && i + 1 < argc) {
            char *endp = NULL;
            long v = strtol(argv[++i], &endp, 10);
            if (!endp || *endp != '\0' || v < 0) {
                fprintf(stderr, "ERROR: --hive-store-max-block-cap must be a non-negative integer\n");
                return 1;
            }
            hive_store_max_block_cap = (size_t)v;
        }
        else if (strcmp(argv[i], "--conformal-lr-exp") == 0 && i + 1 < argc) {
            double v = atof(argv[++i]);
            if (!isfinite(v) || v < 0.0) {
                fprintf(stderr, "ERROR: --conformal-lr-exp must be finite and >= 0\n");
                return 2;
            }
            conformal_lr_exp = v;
        }
        else if (strcmp(argv[i], "--clip-boundary-invariant") == 0)
            clip_boundary_invariant = true;
        else if (strcmp(argv[i], "--no-clip-boundary-invariant") == 0)
            clip_boundary_invariant = false;
        else if (strcmp(argv[i], "--max-tangent-norm") == 0 && i + 1 < argc) {
            double v = atof(argv[++i]);
            if (!isfinite(v) || v < 0.0) {
                fprintf(stderr, "ERROR: --max-tangent-norm must be finite and >= 0\n");
                return 2;
            }
            max_tangent_norm = v;
        }
        else if (strcmp(argv[i], "--conformal-lr-floor") == 0 && i + 1 < argc) {
            double v = atof(argv[++i]);
            if (!isfinite(v) || v <= 0.0 || v > 1.0) {
                fprintf(stderr, "ERROR: --conformal-lr-floor must be finite in (0, 1]\n");
                return 2;
            }
            conformal_lr_floor = v;
        }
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
        else if (strcmp(argv[i], "--riem-embed-adam") == 0)         riem_embed_adam = true;
        else if (strcmp(argv[i], "--no-riem-embed-adam") == 0)      riem_embed_adam_off = true;
        else if (strcmp(argv[i], "--ball-optimizer") == 0 && i + 1 < argc) {
            if (wubu_ball_optimizer_parse(argv[++i], &ball_optimizer) != 0) {
                fprintf(stderr, "ERROR: --ball-optimizer expects rsgd|adamw\n");
                return 2;
            }
            has_ball_optimizer = true;
        }
        else if (strcmp(argv[i], "--rsgd-momentum") == 0 && i + 1 < argc) {
            rsgd_momentum = atof(argv[++i]);
            if (!(rsgd_momentum >= 0.0) || !(rsgd_momentum < 1.0)) {
                fprintf(stderr, "ERROR: --rsgd-momentum must be in [0, 1)\n");
                return 2;
            }
            has_rsgd_momentum = true;
        }
        else if (strcmp(argv[i], "--rsgd-max-grad-norm") == 0 && i + 1 < argc) {
            rsgd_max_grad_norm = atof(argv[++i]);
            if (!(rsgd_max_grad_norm >= 0.0)) {
                fprintf(stderr, "ERROR: --rsgd-max-grad-norm must be >= 0\n");
                return 2;
            }
            has_rsgd_max_grad_norm = true;
        }
        else if (strcmp(argv[i], "--riem-adam-matrices") == 0)      riem_adam_matrices = true;
        else if (strcmp(argv[i], "--no-riem-adam-matrices") == 0)   riem_adam_matrices_off = true;
        else if (strcmp(argv[i], "--geo-audit") == 0)              geo_audit = true;
        else if (strcmp(argv[i], "--block-probe") == 0)            block_probe = true;
        else if (strcmp(argv[i], "--block-probe-steps") == 0 && i + 1 < argc) {
            long bp = atol(argv[++i]);
            if (bp < 0) { fprintf(stderr, "ERROR: --block-probe-steps must be >= 0\n"); return 2; }
            block_probe_steps = (uint32_t)bp;
            has_block_probe_steps = true;
        }
        else if (strcmp(argv[i], "--block-probe-dist-min") == 0 && i + 1 < argc) {
            block_probe_dist = atof(argv[++i]);
            if (!(block_probe_dist > 0.0) || !isfinite(block_probe_dist)) {
                fprintf(stderr, "ERROR: --block-probe-dist-min must be finite and > 0\n");
                return 2;
            }
            has_block_probe_dist = true;
        }
        else if (strcmp(argv[i], "--block-probe-tol") == 0 && i + 1 < argc) {
            block_probe_tol = atof(argv[++i]);
            if (!(block_probe_tol > 0.0) || !isfinite(block_probe_tol)) {
                fprintf(stderr, "ERROR: --block-probe-tol must be finite and > 0\n");
                return 2;
            }
            has_block_probe_tol = true;
        }
        else if (strcmp(argv[i], "--block-probe-seq-len") == 0 && i + 1 < argc) {
            long bs = atol(argv[++i]);
            if (bs < 2) { fprintf(stderr, "ERROR: --block-probe-seq-len must be >= 2\n"); return 2; }
            block_probe_seq = (uint32_t)bs;
            has_block_probe_seq = true;
        }
        else if (strcmp(argv[i], "--block-probe-seed") == 0 && i + 1 < argc) {
            block_probe_seed = strtoull(argv[++i], NULL, 0);
            has_block_probe_seed = true;
        }
        else if (strcmp(argv[i], "--geo-audit-every") == 0 && i + 1 < argc) {
            long ge = atol(argv[++i]);
            if (ge < 0 || ge > (long)UINT32_MAX) {
                fprintf(stderr, "ERROR: --geo-audit-every must be >= 0\n");
                return 2;
            }
            geo_audit_every = (uint32_t)ge;
            has_geo_audit_every = true;
        }
        else if (strcmp(argv[i], "--geo-audit-tol") == 0 && i + 1 < argc) {
            geo_audit_tol = atof(argv[++i]);
            if (!(geo_audit_tol > 0.0) || !isfinite(geo_audit_tol)) {
                fprintf(stderr, "ERROR: --geo-audit-tol must be finite and > 0\n");
                return 2;
            }
            has_geo_audit_tol = true;
        }
        else if (strcmp(argv[i], "--muon-gram-ns") == 0)            muon_gram_ns = true;
        else if (strcmp(argv[i], "--mobius-proj") == 0)             w4_mobius_proj = 1u;
        else if (strcmp(argv[i], "--einstein-readout") == 0)        w4_einstein_readout = 1u;
        else if (strcmp(argv[i], "--lorentz-readout") == 0)         lorentz_readout_flag = 1u;
        else if (strcmp(argv[i], "--euclidparam-embed") == 0)       euclidparam_embed_flag = 1;
        else if (strcmp(argv[i], "--no-euclidparam-embed") == 0)    euclidparam_embed_flag = 0;
        else if (strcmp(argv[i], "--euclidparam-readout") == 0)     euclidparam_readout_flag = 1;
        else if (strcmp(argv[i], "--no-euclidparam-readout") == 0)  euclidparam_readout_flag = 0;
        else if (strcmp(argv[i], "--euclidparam-to-ball") == 0)     euclidparam_reparam_dir = 1;
        else if (strcmp(argv[i], "--euclidparam-to-z") == 0)        euclidparam_reparam_dir = -1;
        else if (strcmp(argv[i], "--euclidparam-radius") == 0 && i + 1 < argc) {
            euclidparam_radius = (float)atof(argv[++i]);
            if (!(euclidparam_radius > 0.0f) || !isfinite(euclidparam_radius)) {
                fprintf(stderr, "ERROR: --euclidparam-radius must be finite and > 0\n");
                return 2;
            }
            has_euclidparam_radius = true;
        }
        else if (strcmp(argv[i], "--lorentz-curv") == 0 && i + 1 < argc)      { lorentz_curv = (float)atof(argv[++i]); has_lorentz_curv = true; }
        else if (strcmp(argv[i], "--lorentz-mix-init") == 0 && i + 1 < argc)  { lorentz_mix_init = (float)atof(argv[++i]); has_lorentz_mix_init = true; }
        else if (strcmp(argv[i], "--product-head-split") == 0 && i + 1 < argc) { w4_product_head_split = (uint32_t)atoi(argv[++i]); has_product_head_split = true; }
        else if (strcmp(argv[i], "--product-euc-curv") == 0 && i + 1 < argc) { product_euc_curv = (float)atof(argv[++i]); has_product_euc_curv = true; }
        else if (strcmp(argv[i], "--shell-topk") == 0 && i + 1 < argc)         w4_shell_topk = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--curv-router") == 0 && i + 1 < argc)        w4_curv_router = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--curv-router-bal") == 0 && i + 1 < argc)    { w4_curv_router_bal = (float)atof(argv[++i]); has_w4_curv_bal = true; }
        else if (strcmp(argv[i], "--curv-router-curv-max") == 0 && i + 1 < argc) { w4_curv_router_curv_max = (float)atof(argv[++i]); has_w4_curv_max = true; }
        else if (strcmp(argv[i], "--curv-router-curv-lo") == 0 && i + 1 < argc)  { w4_curv_router_curv_lo = (float)atof(argv[++i]); has_w4_curv_lo = true; }
        else if (strcmp(argv[i], "--curv-router-curv-init") == 0 && i + 1 < argc) { w4_curv_router_curv_init = (float)atof(argv[++i]); has_w4_curv_init = true; }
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
        else if (strcmp(argv[i], "--eval-carry-tokens") == 0 && i + 1 < argc) {
            long long v = atoll(argv[++i]);
            if (v > 0) eval_carry_tokens = (size_t)v;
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
        else if (strcmp(argv[i], "--kv-recall-bench") == 0) {
            kv_recall_bench = true;
        }
        else if (strcmp(argv[i], "--kv-recall-probe-bytes") == 0 && i + 1 < argc) {
            long long v = atoll(argv[++i]);
            if (v > 0) kv_recall_probe_bytes = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--kv-recall-needles") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) { kv_recall_needles = (uint32_t)v; kv_opts.has_needles = 1; kv_opts.needles = (uint32_t)v; }
        }
        else if (strcmp(argv[i], "--kv-recall-depth-buckets") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) { kv_recall_depth_buckets = (uint32_t)v; kv_opts.has_depth_buckets = 1; kv_opts.depth_buckets = (uint32_t)v; }
        }
        else if (strcmp(argv[i], "--kv-recall-page-tokens") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) { kv_recall_page_tokens = (uint32_t)v; kv_opts.has_page_tokens = 1; kv_opts.page_tokens = (uint32_t)v; }
        }
        else if (strcmp(argv[i], "--kv-recall-window-tokens") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) kv_recall_window_tokens = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--kv-recall-topk-pages") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) kv_recall_topk_pages = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--kv-recall-heads") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) { kv_recall_n_heads = (uint32_t)v; kv_opts.has_heads = 1; kv_opts.heads = (uint32_t)v; }
        }
        else if (strcmp(argv[i], "--kv-recall-retrieval-heads") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) { kv_recall_retrieval_heads = (uint32_t)v; kv_opts.has_retr_heads = 1; kv_opts.retr_heads = (uint32_t)v; }
        }
        else if (strcmp(argv[i], "--kv-recall-quant") == 0 && i + 1 < argc) {
            kv_recall_quant = wubu_parse_pager_quant(argv[++i]);
        }
        else if (strcmp(argv[i], "--kv-recall-salient-pages") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v >= 0) kv_recall_salient_pages = v;
        }
        else if (strcmp(argv[i], "--kv-recall-salient-tokens") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v >= 0) kv_recall_salient_tokens = v;
        }
        else if (strcmp(argv[i], "--kv-recall-salience-floor") == 0 && i + 1 < argc) {
            kv_recall_salience_floor = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--kv-recall-rope-base") == 0 && i + 1 < argc) {
            kv_recall_rope_base = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--kv-recall-ntk-scale") == 0 && i + 1 < argc) {
            kv_recall_ntk_scale = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--kv-recall-yarn-scale") == 0 && i + 1 < argc) {
            kv_recall_yarn_scale = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--kv-recall-yarn-orig-ctx") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v >= 0) kv_recall_yarn_orig_ctx = v;
        }
        else if (strcmp(argv[i], "--kv-recall-pos-phase-weight") == 0 && i + 1 < argc) {
            kv_recall_pos_phase_weight = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--kvfs-bench") == 0) {
            kvfs_pager_bench = true;
        }
        else if (strcmp(argv[i], "--kvfs-bench-tokens") == 0 && i + 1 < argc) {
            long long v = atoll(argv[++i]);
            if (v > 0) kvfs_bench_tokens = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--kvfs-bench-needles") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) kvfs_bench_needles = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--kvfs-bench-topk") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) kvfs_bench_topk = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--kvfs-pager-quant") == 0 && i + 1 < argc) {
            kvfs_pager_quant = wubu_parse_pager_quant(argv[++i]);
        }
        else if (strcmp(argv[i], "--kvfs-ckpt-pager") == 0 && i + 1 < argc) {
            kvfs_pager_ckpt = argv[++i];
        }
        else if (strcmp(argv[i], "--stream-gen") == 0) {
            stream_gen = true;
        }
        else if (strcmp(argv[i], "--output-ring-slots") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) output_ring_slots = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--repeat-window") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) repeat_window_cli = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--repeat-penalty") == 0 && i + 1 < argc) {
            double v = atof(argv[++i]);
            if (v > 0.0) repeat_penalty_cli = v;
        }
        else if (strcmp(argv[i], "--frequency-penalty") == 0 && i + 1 < argc) {
            double v = atof(argv[++i]);
            frequency_penalty_cli = v;
        }
        else if (strcmp(argv[i], "--ngram-ban") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v >= 2) ngram_ban_cli = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--drift-clip") == 0 && i + 1 < argc) {
            double v = atof(argv[++i]);
            if (v > 0.0) drift_clip_cli = v;
        }
        else if (strcmp(argv[i], "--drift-interval") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) drift_interval_cli = (uint32_t)v;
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
        else if (strcmp(argv[i], "--async-step") == 0) {
            async_step_cli = true;
        }
        else if (strcmp(argv[i], "--async-delay") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            async_delay_cli = (v < 1) ? 1 : (v > 2 ? 2 : v);
            async_step_cli = true;
        }
        else if (strcmp(argv[i], "--async-max-staleness") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            async_max_staleness_cli = (v < 0) ? -1 : v;
        }
        else if (strcmp(argv[i], "--async-stale-decay") == 0 && i + 1 < argc) {
            double v = atof(argv[++i]);
            async_stale_decay_cli = (v > 0.0 && v <= 1.0) ? v : 1.0;
        }
        else if (strcmp(argv[i], "--async-grad-clip") == 0 && i + 1 < argc) {
            double v = atof(argv[++i]);
            async_grad_clip_cli = (v > 0.0) ? v : 0.0;
        }
        else if (strcmp(argv[i], "--async-ef") == 0) {
            async_ef_cli = true;
        }
        else if (strcmp(argv[i], "--sphere-layers") == 0) {
            sphere_layers_cli = true;
        }
        else if (strcmp(argv[i], "--sphere-layers-sync") == 0) {
            sphere_layers_cli = true;
            sphere_layers_sync_cli = true;
        }
        else if (strcmp(argv[i], "--linsep-shell-router") == 0) {
            linsep_shell_router_cli = true;
        }
        else if (strcmp(argv[i], "--shell-router") == 0) {
            shell_router_cli = true;
        }
        else if (strcmp(argv[i], "--shell-router-bias") == 0 && i + 1 < argc) {
            shell_router_bias = atof(argv[++i]);
            has_shell_router_bias = true;
        }
        else if (strcmp(argv[i], "--eval-history") == 0 && i + 1 < argc) {
            eval_history_path = argv[++i];
        }
        else if (strcmp(argv[i], "--dist-rank") == 0 && i + 1 < argc)  dist_rank  = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dist-world") == 0 && i + 1 < argc) dist_world = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dist-master") == 0 && i + 1 < argc) dist_master = argv[++i];
        else if (strcmp(argv[i], "--dist-port") == 0 && i + 1 < argc)  dist_port  = atoi(argv[++i]);
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc)        steps        = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr-horizon") == 0 && i + 1 < argc)   lr_horizon   = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-seconds") == 0 && i + 1 < argc)  max_seconds  = atof(argv[++i]);
        else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc)        batch_size   = atoi(argv[++i]);
        else if (strcmp(argv[i], "--workers") == 0 && i + 1 < argc)      workers      = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc)           lr           = atof(argv[++i]);
        else if (strcmp(argv[i], "--adapt-steps") == 0 && i + 1 < argc)  adapt_steps  = atoi(argv[++i]);
        else if (strcmp(argv[i], "--adapt-lr") == 0 && i + 1 < argc)     adapt_lr     = atof(argv[++i]);
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc)       gen_tokens   = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc)   gen_tokens   = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc)         temp         = atof(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc)        top_p        = atof(argv[++i]);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            top_k = (v > 0) ? (uint32_t)v : 0u;
        }
        else if (strcmp(argv[i], "--infer-mode") == 0 && i + 1 < argc)   infer_mode   = argv[++i];
        else if (strcmp(argv[i], "--tool-name") == 0 && i + 1 < argc)    tool_name    = argv[++i];
        else if (strcmp(argv[i], "--tool-exec") == 0)                    tool_exec    = true;
        else if (strcmp(argv[i], "--rlvr-grpo") == 0)                    rlvr_grpo    = true;
        else if (strcmp(argv[i], "--grpo-group-size") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) grpo_group_size = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--grpo-beta") == 0 && i + 1 < argc)    grpo_beta    = atof(argv[++i]);
        else if (strcmp(argv[i], "--grpo-steps") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) grpo_steps = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--grpo-lr") == 0 && i + 1 < argc)      grpo_lr      = atof(argv[++i]);
        else if (strcmp(argv[i], "--grpo-tasks") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) grpo_tasks = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--grpo-epochs") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) grpo_epochs = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--hyper-rl") == 0)                    hyper_rl     = true;
        else if (strcmp(argv[i], "--no-hyper-rl") == 0)                 hyper_rl_off = true;
        else if (strcmp(argv[i], "--hyper-rl-steps") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) hyper_rl_steps = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--hyper-rl-group") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) hyper_rl_group = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--hyper-rl-lr") == 0 && i + 1 < argc) hyper_rl_lr = atof(argv[++i]);
        else if (strcmp(argv[i], "--hyper-rl-heldout") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) hyper_rl_heldout = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--hyper-rl-curriculum") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(v, "d10") == 0) hyper_rl_curriculum = 1u;
            else if (strcmp(v, "d11") == 0) hyper_rl_curriculum = 2u;
            else if (strcmp(v, "d12") == 0) hyper_rl_curriculum = 4u;
            else if (strcmp(v, "all") == 0) hyper_rl_curriculum = 7u;
            else {
                int n = atoi(v);
                if (n > 0 && n <= 7) hyper_rl_curriculum = (uint32_t)n;
            }
        }
        else if (strcmp(argv[i], "--hyper-rl-tasks") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) hyper_rl_tasks = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--hyper-rl-kl-beta") == 0 && i + 1 < argc) {
            hyper_rl_kl_beta = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--hyper-rl-temperature") == 0 && i + 1 < argc) {
            hyper_rl_temperature = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--rl-train") == 0)                    rl_train     = true;
        else if (strcmp(argv[i], "--rl-eval") == 0)                     rl_eval_only = true;
        else if (strcmp(argv[i], "--rl-steps") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) rl_steps = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--rl-group-size") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) rl_group_size = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--rl-epochs") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) rl_epochs = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--rl-tasks") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) rl_tasks = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--rl-heldout") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) rl_heldout = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--rl-eval-every") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) rl_eval_every = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--rl-operand-max") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) rl_operand_max = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--rl-max-digits") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) rl_max_digits = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--rl-domain-mask") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) rl_domain_mask = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--rl-seed") == 0 && i + 1 < argc)      rl_seed         = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--rl-holdout-seed") == 0 && i + 1 < argc) rl_holdout_seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--rl-lr") == 0 && i + 1 < argc)         rl_lr           = atof(argv[++i]);
        else if (strcmp(argv[i], "--rl-beta") == 0 && i + 1 < argc)       rl_beta         = atof(argv[++i]);
        else if (strcmp(argv[i], "--rl-clip-eps") == 0 && i + 1 < argc)   rl_clip_eps     = atof(argv[++i]);
        else if (strcmp(argv[i], "--rl-dense-weight") == 0 && i + 1 < argc) rl_dense_weight = atof(argv[++i]);
        else if (strcmp(argv[i], "--rl-max-bn2") == 0 && i + 1 < argc)    rl_max_bn2      = atof(argv[++i]);
        else if (strcmp(argv[i], "--rl-max-kl") == 0 && i + 1 < argc)     rl_max_kl       = atof(argv[++i]);
        else if (strcmp(argv[i], "--rl-max-drop-pp") == 0 && i + 1 < argc) rl_max_drop    = atof(argv[++i]);
        else if (strcmp(argv[i], "--rl-report") == 0 && i + 1 < argc)     rl_report       = argv[++i];
        else if (strcmp(argv[i], "--continual-train") == 0)              continual_train = true;
        else if (strcmp(argv[i], "--continual-steps") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) continual_steps = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--continual-report") == 0 && i + 1 < argc) continual_report = argv[++i];
        else if (strcmp(argv[i], "--continual-ledger") == 0 && i + 1 < argc) continual_ledger_path = argv[++i];
        else if (strcmp(argv[i], "--continual-hebb") == 0) continual_hebb = true;
        else if (strcmp(argv[i], "--continual-hebb-path") == 0 && i + 1 < argc) continual_hebb_path = argv[++i];
        else if (strcmp(argv[i], "--continual-hebb-lr") == 0 && i + 1 < argc) continual_hebb_lr = atof(argv[++i]);
        else if (strcmp(argv[i], "--continual-hebb-decay") == 0 && i + 1 < argc) continual_hebb_decay = atof(argv[++i]);
        else if (strcmp(argv[i], "--continual-hebb-gate") == 0 && i + 1 < argc) continual_hebb_gate = atof(argv[++i]);
        else if (strcmp(argv[i], "--continual-hebb-radius") == 0 && i + 1 < argc) continual_hebb_radius = atof(argv[++i]);
        else if (strcmp(argv[i], "--continual-hebb-nfeat") == 0 && i + 1 < argc) continual_hebb_nfeat = atol(argv[++i]);
        else if (strcmp(argv[i], "--continual-hebb-gain") == 0 && i + 1 < argc) continual_hebb_gain = atof(argv[++i]);
        else if (strcmp(argv[i], "--continual-payload") == 0 && i + 1 < argc) continual_payload_path = argv[++i];
        else if (strcmp(argv[i], "--continual-response") == 0 && i + 1 < argc) continual_response_path = argv[++i];
        else if (strcmp(argv[i], "--continual-canary") == 0 && i + 1 < argc) continual_canary_path = argv[++i];
        else if (strcmp(argv[i], "--continual-locality-canary") == 0 && i + 1 < argc) continual_locality_canary_path = argv[++i];
        else if (strcmp(argv[i], "--continual-reward") == 0 && i + 1 < argc) {
            char *endp = NULL;
            double v = strtod(argv[++i], &endp);
            if (!endp || *endp != '\0') {
                fprintf(stderr, "ERROR: invalid --continual-reward value\n");
                return 1;
            }
            continual_reward = v;
            continual_reward_set = true;
        }
        else if (strcmp(argv[i], "--continual-update") == 0 && i + 1 < argc) {
            continual_update_mode = argv[++i];
            if (strcmp(continual_update_mode, "sft") != 0 &&
                strcmp(continual_update_mode, "sdft") != 0 &&
                strcmp(continual_update_mode, "isdft") != 0) {
                fprintf(stderr,
                        "ERROR: --continual-update must be sft, sdft or isdft\n");
                return 1;
            }
        }
        else if (strcmp(argv[i], "--continual-icl-threshold") == 0 && i + 1 < argc) {
            continual_icl_threshold = atof(argv[++i]);
            continual_icl_threshold_set = true;
        }
        else if (strcmp(argv[i], "--continual-sdft-tokens") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            if (v > 0) continual_sdft_tokens = v;
        }
        else if (strcmp(argv[i], "--continual-sdft-temp") == 0 && i + 1 < argc)
            continual_sdft_temp = atof(argv[++i]);
        else if (strcmp(argv[i], "--continual-sdft-seed") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            if (v > 0) continual_sdft_seed = v;
        }
        else if (strcmp(argv[i], "--continual-isdft-rho") == 0 && i + 1 < argc)
            continual_isdft_rho = atof(argv[++i]);
        else if (strcmp(argv[i], "--continual-scale-calibrate") == 0) {
            continual_scale_calibrate = true;
        }
        else if (strcmp(argv[i], "--no-continual-scale-calibrate") == 0) {
            continual_scale_calibrate = false;
        }
        else if (strcmp(argv[i], "--continual-scale-rank-high-margin") == 0 && i + 1 < argc) {
            continual_rank_high_margin = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--continual-scale-rank-low-margin") == 0 && i + 1 < argc) {
            continual_rank_low_margin = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--continual-scale-entropy-high-margin") == 0 && i + 1 < argc) {
            continual_entropy_high_margin = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--continual-scale-entropy-low-margin") == 0 && i + 1 < argc) {
            continual_entropy_low_margin = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--continual-scale-fisher-high-factor") == 0 && i + 1 < argc) {
            continual_fisher_high_factor = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--continual-scale-fisher-low-factor") == 0 && i + 1 < argc) {
            continual_fisher_low_factor = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--continual-scale-bn2-margin") == 0 && i + 1 < argc) {
            continual_bn2_margin = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--continual-scale-bpc-deviation") == 0 && i + 1 < argc) {
            continual_bpc_deviation = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--continual-scale-bpc-sustain") == 0 && i + 1 < argc) {
            continual_bpc_sustain = atoi(argv[++i]);
        }
        else if (strcmp(argv[i], "--continual-scale-baseline-refresh") == 0 && i + 1 < argc) {
            continual_baseline_refresh = atoi(argv[++i]);
        }
        else if (strcmp(argv[i], "--continual-scale-baseline-probe-bytes") == 0 && i + 1 < argc) {
            continual_baseline_probe_bytes = atoll(argv[++i]);
        }
        else if (strcmp(argv[i], "--continual-scale-baseline-grad-bytes") == 0 && i + 1 < argc) {
            continual_baseline_grad_bytes = atoll(argv[++i]);
        }
        else if (strcmp(argv[i], "--kv-fs-dir") == 0 && i + 1 < argc)    kv_fs_dir    = argv[++i];
        else if (strcmp(argv[i], "--kv-fs-tokens") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) kv_fs_tokens = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--kv-fs-needles") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) kv_fs_needles = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--kv-fs-topk") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) kv_fs_topk = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--fastpath") == 0) {
            has_fastpath_cli = true;
            fastpath_cli = 1u;
        }
        else if (strcmp(argv[i], "--no-fastpath") == 0) {
            has_fastpath_cli = true;
            fastpath_cli = 0u;
        }
        else if (strcmp(argv[i], "--fastpath-parity") == 0) {
            fastpath_parity = true;
        }
        else if (strcmp(argv[i], "--fastpath-parity-tol") == 0 && i + 1 < argc) {
            fastpath_parity_tol = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--kv-recall") == 0) {
            kv_recall = true;
        }
        else if (strcmp(argv[i], "--kv-recall-dir") == 0 && i + 1 < argc) {
            kv_opts.dir = argv[++i];
        }
        else if (strcmp(argv[i], "--kv-recall-json") == 0 && i + 1 < argc) {
            kv_opts.json_path = argv[++i];
        }
        else if (strcmp(argv[i], "--ball-memory-index") == 0 && i + 1 < argc) {
            kv_opts.ball_memory_path = argv[++i];
        }
        else if (strcmp(argv[i], "--ball-memory-clusters") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            kv_opts.ball_memory_clusters = (v > 0) ? (uint32_t)v : 0u;
            kv_opts.has_ball_memory_clusters = 1;
        }
        else if (strcmp(argv[i], "--ball-memory-beam") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            kv_opts.ball_memory_beam = (v > 0) ? (uint32_t)v : 0u;
            kv_opts.has_ball_memory_beam = 1;
        }
        else if (strcmp(argv[i], "--kv-recall-tokens") == 0 && i + 1 < argc) {
            long v = strtol(argv[++i], NULL, 10);
            if (v > 0 && v <= (long)WUBU_KVFS_PAGER_MAX_CTX) {
                kv_opts.has_tokens = 1; kv_opts.tokens = (uint32_t)v;
            }
        }
        else if (strcmp(argv[i], "--kv-recall-bytes") == 0 && i + 1 < argc) {
            long v = strtol(argv[++i], NULL, 10);
            if (v > 0 && (unsigned long)v <= (unsigned long)UINT32_MAX) {
                kv_opts.has_bytes = 1; kv_opts.bytes = (uint32_t)v;
            }
        }
        else if (strcmp(argv[i], "--kv-recall-topk") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) { kv_opts.has_topk = 1; kv_opts.topk = (uint32_t)v; }
        }
        else if (strcmp(argv[i], "--kv-recall-window") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) { kv_opts.has_window = 1; kv_opts.window_tokens = (uint32_t)v; }
        }
        else if (strcmp(argv[i], "--kv-recall-resident-needles") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v >= 0) { kv_opts.has_resident = 1; kv_opts.resident_needles = (uint32_t)v; }
        }
        else if (strcmp(argv[i], "--kv-recall-needle-span") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) { kv_opts.has_needle_span = 1; kv_opts.needle_span = (uint32_t)v; }
        }
        else if (strcmp(argv[i], "--kv-recall-score-floor") == 0 && i + 1 < argc) {
            kv_opts.has_score_floor = 1; kv_opts.score_floor = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--kv-recall-seed") == 0 && i + 1 < argc) {
            kv_opts.has_seed = 1; kv_opts.seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        }
        else if (strcmp(argv[i], "--wizard-distill") == 0) {
            wizard_distill = true;
        }
        else if (strcmp(argv[i], "--wizard-donor") == 0 && i + 1 < argc) {
            if (wiz_opts.n_donors < 8u) wiz_opts.donors[wiz_opts.n_donors++] = argv[++i];
        }
        else if (strcmp(argv[i], "--wizard-report") == 0 && i + 1 < argc) {
            wiz_opts.report_path = argv[++i];
        }
        else if (strcmp(argv[i], "--wizard-export-dir") == 0 && i + 1 < argc) {
            wiz_opts.export_dir = argv[++i];
        }
        else if (strcmp(argv[i], "--wizard-export-donors") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v > 0) wiz_opts.export_donors = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--wizard-steps") == 0 && i + 1 < argc) {
            long v = strtol(argv[++i], NULL, 10);
            if (v > 0) { wiz_opts.has_steps = 1; wiz_opts.steps = (size_t)v; }
        }
        else if (strcmp(argv[i], "--wizard-teacher-steps") == 0 && i + 1 < argc) {
            long v = strtol(argv[++i], NULL, 10);
            if (v >= 0) { wiz_opts.has_teacher_steps = 1; wiz_opts.teacher_steps = (size_t)v; }
        }
        else if (strcmp(argv[i], "--wizard-eval-tokens") == 0 && i + 1 < argc) {
            long v = strtol(argv[++i], NULL, 10);
            if (v > 0) { wiz_opts.has_eval_tokens = 1; wiz_opts.eval_tokens = (size_t)v; }
        }
        else if (strcmp(argv[i], "--wizard-probe-count") == 0 && i + 1 < argc) {
            long v = strtol(argv[++i], NULL, 10);
            if (v > 0) { wiz_opts.has_probe_count = 1; wiz_opts.probe_count = (size_t)v; }
        }
        else if (strcmp(argv[i], "--wizard-sniff-items") == 0 && i + 1 < argc) {
            long v = strtol(argv[++i], NULL, 10);
            if (v > 0) { wiz_opts.has_sniff_items = 1; wiz_opts.sniff_items = (size_t)v; }
        }
        else if (strcmp(argv[i], "--wizard-min-bpc-gain") == 0 && i + 1 < argc) {
            wiz_opts.has_min_bpc_gain = 1; wiz_opts.min_bpc_gain = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--wizard-max-bpc-gap") == 0 && i + 1 < argc) {
            wiz_opts.has_max_bpc_gap = 1; wiz_opts.max_bpc_gap = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--wizard-min-teacher-agreement") == 0 && i + 1 < argc) {
            wiz_opts.has_min_teacher_agreement = 1; wiz_opts.min_teacher_agreement = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--wizard-min-cont-accuracy") == 0 && i + 1 < argc) {
            wiz_opts.has_min_cont_accuracy = 1; wiz_opts.min_cont_accuracy = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--wizard-max-merge-bpc-delta") == 0 && i + 1 < argc) {
            wiz_opts.has_max_merge_bpc_delta = 1; wiz_opts.max_merge_bpc_delta = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--wizard-bn2-max") == 0 && i + 1 < argc) {
            wiz_opts.has_bn2_max = 1; wiz_opts.bn2_max = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--wizard-max-sniff-regress-pp") == 0 && i + 1 < argc) {
            wiz_opts.has_max_sniff_regress_pp = 1; wiz_opts.max_sniff_regress_pp = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--wizard-distill-rollback-tol") == 0 && i + 1 < argc) {
            wiz_opts.has_distill_rollback_tol = 1; wiz_opts.distill_rollback_tol = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--os-tool-rl") == 0) {
            os_tool_rl = true;
        }
        else if (strcmp(argv[i], "--os-tool-rl-seed") == 0 && i + 1 < argc) {
            os_tool_rl_seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        }
        else if (strcmp(argv[i], "--os-tool-rl-steps") == 0 && i + 1 < argc) {
            long v = strtol(argv[++i], NULL, 10);
            if (v > 0) os_tool_rl_steps = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--os-tool-rl-tasks") == 0 && i + 1 < argc) {
            long v = strtol(argv[++i], NULL, 10);
            if (v > 0) os_tool_rl_tasks = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--os-tool-rl-episodes") == 0 && i + 1 < argc) {
            long v = strtol(argv[++i], NULL, 10);
            if (v > 0) os_tool_rl_eps = (uint32_t)v;
        }
        else if (strcmp(argv[i], "--os-tool-rl-bn2") == 0 && i + 1 < argc) {
            os_tool_rl_bn2 = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--speech") == 0) {
            speech = true;
        }
        else if (strcmp(argv[i], "--speech-duplex") == 0) {
            speech_duplex = true;
        }
        else if (strcmp(argv[i], "--quantize-bitball") == 0 && i + 2 < argc) {
            quantize_bitball_in  = argv[++i];
            quantize_bitball_out = argv[++i];
        }
        else if (strcmp(argv[i], "--eval-bitball") == 0 && i + 1 < argc) eval_bitball_path = argv[++i];
        else if (strcmp(argv[i], "--moe-experts") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            moe_experts = (v > 0) ? (uint32_t)v : 0u;
        }
        else if (strcmp(argv[i], "--moe-topk") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            moe_topk = (v > 0) ? (uint32_t)v : 0u;
        }
        else if (strcmp(argv[i], "--moe-hidden") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            moe_hidden = (v > 0) ? (uint32_t)v : 0u;
        }
        else if (strcmp(argv[i], "--moe-steps") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            moe_steps = (v > 0) ? (uint32_t)v : 0u;
        }
        else if (strcmp(argv[i], "--moe-reps") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            moe_reps = (v > 0) ? (uint32_t)v : 0u;
        }
        else if (strcmp(argv[i], "--moe-bias-rate") == 0 && i + 1 < argc) moe_bias_rate = atof(argv[++i]);
        else if (strcmp(argv[i], "--bitball-group-size") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            bitball_group_size = (v > 0) ? (uint32_t)v : 0u;
        }
        else if (strcmp(argv[i], "--bitball-encoding") == 0 && i + 1 < argc) {
            const char *be = argv[++i];
            bitball_encoding = (strcmp(be, "two-bit") == 0 || strcmp(be, "2bit") == 0)
                             ? (uint32_t)WUBU_BITBALL_PACK_TWO_BIT
                             : (uint32_t)WUBU_BITBALL_PACK_BASE3;
        }
        else if (strcmp(argv[i], "--bitball-threshold-ratio") == 0 && i + 1 < argc) {
            bitball_threshold_ratio = atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--bitball-repeats") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            bitball_repeats = (v > 0) ? (uint32_t)v : 1u;
        }
        else if (strcmp(argv[i], "--bitball-batch") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            bitball_batch = (v > 0) ? (uint32_t)v : 1u;
        }
        else if (strcmp(argv[i], "--shard-split") == 0 && i + 1 < argc) shard_split_path = argv[++i];
        else if (strcmp(argv[i], "--shard-verify") == 0 && i + 1 < argc) shard_verify_path = argv[++i];
        else if (strcmp(argv[i], "--shard-dir") == 0 && i + 1 < argc) shard_dir = argv[++i];
        else if (strcmp(argv[i], "--shard-out") == 0 && i + 1 < argc) shard_out_path = argv[++i];
        else if (strcmp(argv[i], "--shard-manifest") == 0 && i + 1 < argc) shard_manifest_path = argv[++i];
        else if (strcmp(argv[i], "--shard-bytes") == 0 && i + 1 < argc) {
            long long sb = atoll(argv[++i]);
            if (sb < 0) {
                fprintf(stderr, "ERROR: --shard-bytes must be >= 0\n");
                return 2;
            }
            shard_bytes = (uint64_t)sb;
        }
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc)         seed         = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--fastgemm") == 0)                     fastgemm_cli = true;
        else if (strcmp(argv[i], "--flex-train") == 0)                   flex_train_cli = true;
        else if (strcmp(argv[i], "--aether-sync") == 0)                  aether_sync_cli = true;
        else if (strcmp(argv[i], "--omni-world") == 0)                   omni_world_cli = true;
        else if (strcmp(argv[i], "--omni-reason") == 0)                  omni_reason_cli = true;
        else if (strcmp(argv[i], "--omni-unify") == 0)                   omni_unify_cli = true;
        else if (strcmp(argv[i], "--omni-systems") == 0)                 omni_systems_cli = true;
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

    if (shard_split_path) {
        return wubu_run_ckpt_shard_split(shard_split_path, shard_dir,
                                         shard_manifest_path, shard_bytes);
    }
    if (shard_verify_path) {
        return wubu_run_ckpt_shard_verify(shard_verify_path, shard_dir, shard_out_path);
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
    {
        WuBuLiveAdaptPolicyRequest lareq;
        lareq.live_mode = live_mode;
        lareq.continual_train = continual_train;
        lareq.allow_ungated_live_adapt = allow_ungated_live_adapt;
        live_adapt_decision = wubu_live_adapt_policy_decide(&lareq);
    }
    if (!live_adapt_decision.valid) {
        fprintf(stderr, "ERROR: %s\n", live_adapt_decision.error);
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
    if (!isfinite(grpo_beta) || grpo_beta < 0.0) {
        fprintf(stderr, "ERROR: --grpo-beta must be finite and >= 0\n");
        return 2;
    }
    if (grpo_group_size < 2u || grpo_group_size > 1024u) {
        fprintf(stderr, "ERROR: --grpo-group-size %u out of accepted range [2, 1024]\n", grpo_group_size);
        return 2;
    }
    if (grpo_lr < 0.0 || !isfinite(grpo_lr)) {
        fprintf(stderr, "ERROR: --grpo-lr must be finite and >= 0\n");
        return 2;
    }
    if (!isfinite(hyper_rl_lr) || !(hyper_rl_lr > 0.0)) {
        fprintf(stderr, "ERROR: --hyper-rl-lr must be finite and > 0\n");
        return 2;
    }
    if (hyper_rl_group < 2u || hyper_rl_group > 64u) {
        fprintf(stderr, "ERROR: --hyper-rl-group %u out of accepted range [2, 64]\n",
                hyper_rl_group);
        return 2;
    }
    if (kv_fs_tokens < 64u || kv_fs_tokens > WUBU_KVFS_MAX_CTX_LIMIT) {
        fprintf(stderr, "ERROR: --kv-fs-tokens %u out of accepted range [64, %u]\n",
                kv_fs_tokens, WUBU_KVFS_MAX_CTX_LIMIT);
        return 2;
    }
    if (kv_fs_dir) kvfs_dir = kv_fs_dir;

    /* ---- Phase 8 NeMo SLERM live CLI modes (shared with wubuos) ---- */
    if (nemo_gym) {
        WuBuNemoGymConfig gcfg;
        wubu_nemo_gym_default_config(&gcfg);
        if (gym_curvature > 0.0) gcfg.curvature = gym_curvature;
        if (gym_max_bn2 > 0.0) wubu_cli_gym_apply_max_bn2(&gcfg, gym_max_bn2);
        if (gym_potential_scale > 0.0) gcfg.potential_scale = gym_potential_scale;
        if (gym_adv_temperature > 0.0) gcfg.adv_temperature = gym_adv_temperature;
        if (gym_train_tasks > 0) gcfg.train_tasks = (uint32_t)gym_train_tasks;
        if (gym_heldout_tasks > 0) gcfg.heldout_tasks = (uint32_t)gym_heldout_tasks;
        if (gym_rounds > 0) gcfg.experiment_rounds = (uint32_t)gym_rounds;
        if (gym_step > 0.0) gcfg.experiment_step = gym_step;
        if (gym_alpha > 0.0) gcfg.significance_alpha = gym_alpha;
        if (gym_min_gain > 0.0) gcfg.min_gain = gym_min_gain;
        if (gym_rollout_turns > 0) gcfg.rollout_turns = (uint32_t)gym_rollout_turns;
        if (gym_tool_timeout_ms > 0) gcfg.tool_timeout_ms = (uint32_t)gym_tool_timeout_ms;
        if (gym_harden_episodes > 0) gcfg.harden_episodes = (uint32_t)gym_harden_episodes;
        if (gym_seed_set) {
            gcfg.train_seed = gym_seed;
            gcfg.heldout_seed = gym_seed + 1u;
            gcfg.harden_seed = gym_seed ^ 0x5DEECE66Dull;
            gcfg.experiment_seed = gym_seed ^ 0x9E3779B97F4A7C15ull;
        }
        int gmode = WUBU_CLI_GYM_MODE_EVAL;
        if (strcmp(gym_mode_name, "experiment") == 0) gmode = WUBU_CLI_GYM_MODE_EXPERIMENT;
        else if (strcmp(gym_mode_name, "harden") == 0) gmode = WUBU_CLI_GYM_MODE_HARDEN;
        else if (strcmp(gym_mode_name, "eval") != 0) {
            fprintf(stderr, "ERROR: --gym-mode must be eval|experiment|harden\n");
            return 2;
        }
        return wubu_cli_run_nemo_gym(&gcfg, gmode, stdout);
    }

    if (nemo_guard) {
        WuBuGuardPolicy gpolicy;
        wubu_guard_policy_default(&gpolicy);
        if (guard_curvature > 0.0) gpolicy.ball_curvature = guard_curvature;
        if (guard_max_bn2 > 0.0) gpolicy.max_bn2_ceiling = guard_max_bn2;
        if (guard_max_radius > 0.0) {
            (void)wubu_guard_policy_add_radial(&gpolicy, guard_max_radius,
                                               WUBU_GUARD_BLOCK);
        }
        if (guard_block_pattern && guard_block_pattern[0]) {
            (void)wubu_guard_policy_add_lexical(&gpolicy, guard_block_pattern,
                                                "", WUBU_GUARD_BLOCK);
        }
        if (guard_rewrite_from && guard_rewrite_from[0]) {
            (void)wubu_guard_policy_add_lexical(&gpolicy, guard_rewrite_from,
                                                guard_rewrite_to ? guard_rewrite_to : "",
                                                WUBU_GUARD_REWRITE);
        }
        const char *gtext = guard_text ? guard_text : (prompt ? prompt : "");
        return wubu_cli_run_nemo_guard(&gpolicy, gtext, stdout);
    }

    if (nemo_speech) {
        WuBuSpeechCfg scfg;
        wubu_speech_default_cfg(&scfg);
        if (speech_seed_set) scfg.seed = speech_seed;
        if (speech_snr_min >= 0.0) scfg.min_snr_db = speech_snr_min;
        if (speech_max_rtf >= 0.0) scfg.max_rtf = speech_max_rtf;
        if (speech_max_bn2 > 0.0) scfg.max_bn2 = speech_max_bn2;
        if (speech_vad_attack > 0u) scfg.vad_attack_frames = speech_vad_attack;
        if (speech_vad_hangover > 0u) scfg.vad_hangover_frames = speech_vad_hangover;
        if (speech_barge_confirm > 0u) scfg.barge_in_confirm_frames = speech_barge_confirm;
        if (speech_barge_timeout > 0u) scfg.barge_in_timeout_frames = speech_barge_timeout;
        if (speech_sample_rate > 0u) scfg.sample_rate = speech_sample_rate;
        if (speech_frame_len > 0u) scfg.frame_len = speech_frame_len;
        if (speech_hop_len > 0u) scfg.hop_len = speech_hop_len;
        return wubu_cli_run_nemo_speech(&scfg, speech_frames, stdout);
    }

    if (nemo_curator_cli) {
        if (!curator_in && !curator_out) {
            fprintf(stderr, "ERROR: --nemo-curator requires --curator-in or --curator-out\n");
            return 2;
        }
        WuBuNemoConfig curcfg;
        wubu_nemo_config_init(&curcfg);
        if (nemo_curate_curvature > 0.0) curcfg.curvature = nemo_curate_curvature;
        if (nemo_curate_threshold > 0.0) curcfg.dedup_threshold = nemo_curate_threshold;
        if (nemo_curate_quality_min >= 0.0) curcfg.quality_min = nemo_curate_quality_min;
        if (nemo_curate_dim > 0) curcfg.dim = (uint32_t)nemo_curate_dim;
        if (nemo_curate_max_bn2 > 0.0) curcfg.max_bn2 = nemo_curate_max_bn2;
        curcfg.seed = seed;
        FILE *cin = stdin;
        FILE *cout = stdout;
        if (curator_in && strcmp(curator_in, "-") != 0) {
            cin = fopen(curator_in, "r");
            if (!cin) {
                fprintf(stderr, "ERROR: cannot open --curator-in %s\n", curator_in);
                return 1;
            }
        }
        if (curator_out && strcmp(curator_out, "-") != 0) {
            cout = fopen(curator_out, "w");
            if (!cout) {
                fprintf(stderr, "ERROR: cannot open --curator-out %s\n", curator_out);
                if (cin != stdin) fclose(cin);
                return 1;
            }
        }
        int crc = wubu_cli_run_nemo_curator(&curcfg, cin, cout, stderr);
        if (cin != stdin) fclose(cin);
        if (cout != stdout) fclose(cout);
        return crc;
    }

    if (teacher_pool_workflow) {
        return wubu_cli_run_teacher_pool(teacher_pool_script,
                                         teacher_pool_workflow,
                                         teacher_pool_json,
                                         teacher_pool_secrets_file,
                                         teacher_pool_no_secrets_file,
                                         stdout);
    }

    if (gpu_backend_cli || gpu_device_set) {
        WuBuGpuDeviceInfo gpu_info;
        memset(&gpu_info, 0, sizeof(gpu_info));
        if (wubu_gpu_global_init() != 0) {
            fprintf(stderr, "ERROR: GPU backend initialization failed\n");
            return 1;
        }
        atexit(wubu_gpu_global_shutdown);
        const char *gpu_req = gpu_backend_cli ? gpu_backend_cli : "auto";
        int gpu_sel = wubu_gpu_select_backend(gpu_req,
                                              gpu_device_set ? gpu_device_cli : -1,
                                              &gpu_info);
        if (gpu_sel != 0) {
            const char *reason = (gpu_sel == -1) ? "unknown backend"
                               : (gpu_sel == -2) ? "backend unavailable in this build/host"
                               : "device index out of range";
            fprintf(stderr, "ERROR: --gpu-backend %s --gpu-device %d failed: %s\n",
                    gpu_req, gpu_device_set ? gpu_device_cli : 0, reason);
            return 2;
        }
        printf("[WuBu GPU] requested=%s backend=%s kind=%d device=%d/%d available=%s "
               "runtime=%s dlopen=%s name=%s vendor=%s mem=%.2fGiB compute=%d.%d sm=%d probe=%s\n",
               gpu_req, wubu_gpu_backend_name(gpu_info.kind), (int)gpu_info.kind,
               gpu_info.device_index, gpu_info.device_count,
               gpu_info.available ? "yes" : "no",
               gpu_info.probed_via_runtime ? "yes" : "no",
               gpu_info.probed_via_dlopen ? "yes" : "no",
               gpu_info.name[0] ? gpu_info.name : "-",
               gpu_info.vendor[0] ? gpu_info.vendor : "-",
               (double)gpu_info.global_mem_bytes / (1024.0 * 1024.0 * 1024.0),
               gpu_info.compute_major, gpu_info.compute_minor,
               gpu_info.multiprocessor_count,
               gpu_info.probe_library[0] ? gpu_info.probe_library : "-");
        fflush(stdout);
        /* Route wubu_train()/wubu_train_stream() through the device-resident
         * trainer; an unsupported backend or config is an error, never a
         * silent CPU run. */
        if (wubu_gpu_active_kind() != WUBU_GPU_NONE_CPU) {
            wubu_gpu_set_training_requested(1);
        }

        WuBuConfig gpu_cfg = wubu_preset(scale);
        if (has_c_min_base && c_min_base > 0.0) gpu_cfg.c_min_base = (float)c_min_base;
        if (has_c_min_ratio && c_min_ratio > 0.0) gpu_cfg.c_min_ratio = (float)c_min_ratio;
        if (has_shell_scale) gpu_cfg.shell_scale = (float)shell_scale;
        if (has_shell_spread_lambda) gpu_cfg.shell_spread_lambda = (float)shell_spread_lambda;
        if (has_entail_cone_weight) gpu_cfg.entail_cone_weight = (float)entail_cone_weight;
        if (has_entail_cone_aperture) gpu_cfg.entail_cone_aperture = (float)entail_cone_aperture;
        if (has_entail_cone_grad_cap) gpu_cfg.entail_cone_grad_cap = (float)entail_cone_grad_cap;
        if (has_ball_infonce_weight) gpu_cfg.ball_infonce_weight = (float)ball_infonce_weight;
        if (has_ball_infonce_temp) gpu_cfg.ball_infonce_temp = (float)ball_infonce_temp;
        if (has_ball_infonce_stride) gpu_cfg.ball_infonce_stride = (uint32_t)ball_infonce_stride;
        if (has_ball_vae_weight) gpu_cfg.ball_vae_weight = (float)ball_vae_weight;
        if (has_ball_vae_sigma) gpu_cfg.ball_vae_sigma = (float)ball_vae_sigma;
        if (has_shell_schedule_warmup) gpu_cfg.shell_schedule_warmup = (uint32_t)shell_schedule_warmup;
        if (has_shell_schedule_decay) gpu_cfg.shell_schedule_decay = (float)shell_schedule_decay;
        if (has_curv_init_frac && curv_init_frac >= 0.0) gpu_cfg.curv_init_frac = (float)curv_init_frac;
        if (euclid_mode) gpu_cfg.euclidean_mode = 1u;
        if (has_attn_window) gpu_cfg.attn_window = attn_window_cli;
        if (has_ball_hops) gpu_cfg.ball_hops = ball_hops_cli;
        if (has_ball_hop_window) gpu_cfg.ball_hop_window = ball_hop_window_cli;
        if (has_ball_hop_tau) gpu_cfg.ball_hop_tau = (float)ball_hop_tau_cli;
        if (has_ball_hop_geo) gpu_cfg.ball_hop_geo = (float)ball_hop_geo_cli;
        if (radial_tower_cli >= 0) gpu_cfg.radial_tower = (uint32_t)radial_tower_cli;
        if (radial_tower_levels_cli > 0u) gpu_cfg.radial_tower_levels = radial_tower_levels_cli;
        if (fmatrix_mix_cli >= 0) gpu_cfg.fmatrix_mix = (uint32_t)fmatrix_mix_cli;
        if (fmatrix_mix_block_cli != WUBU_FMATRIX_MIX_BLOCK_LAST)
            gpu_cfg.fmatrix_mix_block = fmatrix_mix_block_cli;
        if (has_fmatrix_mix_power) gpu_cfg.fmatrix_mix_power = fmatrix_mix_power_cli;
        if (complex_block_cli >= 0) gpu_cfg.complex_block = (uint32_t)complex_block_cli;
        apply_pretrain_overrides(&gpu_cfg, &pretrain_ov);
        WuBuModel gpu_model;
        if (wubu_init(&gpu_model, &gpu_cfg, seed) != 0) {
            fprintf(stderr, "ERROR: GPU training-step model init failed\n");
            return 1;
        }
        size_t gpu_seq = (size_t)gpu_model.cfg.ctx_len;
        if (gpu_seq < 2u) gpu_seq = 2u;
        size_t gpu_ntok = 0u;
        uint8_t *gpu_tokens = NULL;
        if (train_path) gpu_tokens = read_entire_file(train_path, &gpu_ntok);
        if ((!gpu_tokens || gpu_ntok < gpu_seq + 1u) && val_path) {
            free(gpu_tokens);
            gpu_tokens = read_entire_file(val_path, &gpu_ntok);
        }
        if (!gpu_tokens || gpu_ntok < gpu_seq + 1u) {
            size_t need = gpu_seq + 1u;
            uint8_t *fb = (uint8_t *)malloc(need);
            if (!fb) {
                free(gpu_tokens);
                wubu_free(&gpu_model);
                fprintf(stderr, "ERROR: GPU training-step token buffer allocation failed\n");
                return 1;
            }
            uint64_t st = seed ? seed : 1ULL;
            for (size_t i = 0u; i < need; i++) {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                fb[i] = (uint8_t)(32u + (st % 95u));
            }
            free(gpu_tokens);
            gpu_tokens = fb;
            gpu_ntok = need;
        }
        if (gpu_seq + 1u > gpu_ntok) gpu_seq = gpu_ntok - 1u;
        WuBuAdamWConfig gpu_adamw = wubu_adamw_config_default();
        gpu_adamw.conformal_lr_exp = conformal_lr ? conformal_lr_exp : 0.0;
        gpu_adamw.max_tangent_norm = clip_boundary_invariant ? max_tangent_norm : 0.0;
        gpu_adamw.conformal_lr_floor = conformal_lr_floor;
        WuBuGpuModelStepResult gmres;
        int gpu_rc = wubu_gpu_model_train_step(&gpu_model, gpu_tokens, gpu_ntok,
                                               gpu_seq, lr > 0.0 ? lr : 1e-3,
                                               gpu_grad_clip, &gpu_adamw, &gmres);
        printf("[WuBu GPU] model_step seq=%zu loss=%.6f->%.6f grad_norm=%.3e "
               "max_bn2=%.5f finite=%s decreased=%s tokens=%zu\n",
               gmres.seq_len, gmres.loss_before, gmres.loss_after, gmres.grad_norm,
               gmres.max_bn2, gmres.finite ? "yes" : "no",
               gmres.decreased ? "yes" : "no", gpu_ntok);
        fflush(stdout);
        free(gpu_tokens);
        wubu_free(&gpu_model);
        if (gpu_rc != 0 || !gmres.finite) {
            fprintf(stderr, "ERROR: GPU backend real model forward/backward step failed\n");
            return 1;
        }
    }

    if ((omni_wav_path || omni_rgb_path) && !load_path) {
        fprintf(stderr, "ERROR: --omni-encode-wav/--omni-encode-rgb require --load <ckpt.wubu>\n");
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
    ao.has_mla_rank      = has_mla_rank;
    ao.has_mla_rope_dim  = has_mla_rope_dim;
    ao.mla_rank          = mla_rank_cli;
    ao.mla_rope_dim      = mla_rope_dim_cli;
    ao.has_ball_hops     = has_ball_hops;
    ao.has_ball_hop_window = has_ball_hop_window;
    ao.has_ball_hop_tau  = has_ball_hop_tau;
    ao.has_ball_hop_geo  = has_ball_hop_geo;
    ao.ball_hops         = ball_hops_cli;
    ao.ball_hop_window   = ball_hop_window_cli;
    ao.ball_hop_tau      = (float)ball_hop_tau_cli;
    ao.ball_hop_geo      = (float)ball_hop_geo_cli;
    ao.has_attn_agg      = has_attn_agg;
    ao.attn_agg          = attn_agg_cli;
    ao.has_hyp_kv_cache  = has_hyp_kv_cache;
    ao.hyp_kv_cache      = hyp_kv_cache_cli;
    ao.has_hyp_kv_tau    = has_hyp_kv_tau;
    ao.hyp_kv_tau        = (float)hyp_kv_tau_cli;
    ao.has_hyp_kv_cap    = has_hyp_kv_cap;
    ao.hyp_kv_cap        = hyp_kv_cap_cli;

    WuBuScaleConfig scale_cfg;
    wubu_scale_config_default(&scale_cfg);
    if (strcmp(physics_scale_mode, "off") == 0) {
        scale_cfg.mode = WUBU_SCALE_MODE_OFF;
    } else if (strcmp(physics_scale_mode, "auto") == 0) {
        scale_cfg.mode = WUBU_SCALE_MODE_AUTO;
    } else if (strcmp(physics_scale_mode, "grow") == 0) {
        scale_cfg.mode = WUBU_SCALE_MODE_GROW;
    } else if (strcmp(physics_scale_mode, "shrink") == 0) {
        scale_cfg.mode = WUBU_SCALE_MODE_SHRINK;
    } else {
        fprintf(stderr, "ERROR: --physics-scale must be off|auto|grow|shrink (got '%s')\n",
                physics_scale_mode);
        return 2;
    }
    if (scale_check_every > 0) scale_cfg.check_every = (uint32_t)scale_check_every;
    if (scale_min_params > 0) scale_cfg.min_params = (size_t)scale_min_params;
    if (scale_max_params > 0) scale_cfg.max_params = (size_t)scale_max_params;
    if (scale_eff_rank_high >= 0.0) scale_cfg.eff_rank_high = scale_eff_rank_high;
    if (scale_eff_rank_low >= 0.0) scale_cfg.eff_rank_low = scale_eff_rank_low;
    if (scale_bn2_thresh >= 0.0) scale_cfg.bn2_thresh = scale_bn2_thresh;
    if (scale_energy_floor >= 0.0) scale_cfg.energy_floor = scale_energy_floor;
    if (scale_max_bpc_delta >= 0.0) scale_cfg.max_bpc_delta = scale_max_bpc_delta;
    if (scale_entropy_high >= 0.0) scale_cfg.entropy_high = scale_entropy_high;
    if (scale_entropy_low >= 0.0) scale_cfg.entropy_low = scale_entropy_low;
    if (scale_interior_bound > 0.0) scale_cfg.interior_bound = scale_interior_bound;
    if (scale_parity_tol >= 0.0) scale_cfg.logit_parity_tol = scale_parity_tol;
    if (scale_stall_slope >= 0.0) scale_cfg.stall_bpc_slope = scale_stall_slope;
    if (scale_stall_curv_vel >= 0.0) scale_cfg.stall_curv_vel = scale_stall_curv_vel;
    if (scale_degrade_slope >= 0.0) scale_cfg.degrade_bpc_slope = scale_degrade_slope;
    if (scale_ffn_step > 0) scale_cfg.ffn_step = (uint32_t)scale_ffn_step;
    if (scale_min_d_ff > 0) scale_cfg.min_d_ff = (uint32_t)scale_min_d_ff;
    if (family_tolerance >= 0.0) scale_cfg.target_tolerance = family_tolerance;
    if (family_parity_tol >= 0.0) scale_cfg.parity_tolerance = family_parity_tol;
    if (scale_cfg.check_every == 0u) scale_cfg.check_every = 50u;
    scale_cfg.calibrate = continual_scale_calibrate;
    if (continual_rank_high_margin >= 0.0)
        scale_cfg.rank_high_margin = continual_rank_high_margin;
    if (continual_rank_low_margin >= 0.0)
        scale_cfg.rank_low_margin = continual_rank_low_margin;
    if (continual_entropy_high_margin >= 0.0)
        scale_cfg.entropy_high_margin = continual_entropy_high_margin;
    if (continual_entropy_low_margin >= 0.0)
        scale_cfg.entropy_low_margin = continual_entropy_low_margin;
    if (continual_fisher_high_factor >= 0.0)
        scale_cfg.fisher_high_factor = continual_fisher_high_factor;
    if (continual_fisher_low_factor >= 0.0)
        scale_cfg.fisher_low_factor = continual_fisher_low_factor;
    if (continual_bn2_margin >= 0.0)
        scale_cfg.bn2_margin = continual_bn2_margin;
    if (continual_bpc_deviation >= 0.0)
        scale_cfg.bpc_deviation = continual_bpc_deviation;
    if (continual_bpc_sustain >= 0)
        scale_cfg.bpc_sustain_count = (uint32_t)continual_bpc_sustain;
    if (continual_baseline_refresh >= 0)
        scale_cfg.baseline_refresh_every = (uint32_t)continual_baseline_refresh;
    if (continual_baseline_probe_bytes >= 0)
        scale_cfg.baseline_probe_bytes = (size_t)continual_baseline_probe_bytes;
    if (continual_baseline_grad_bytes >= 0)
        scale_cfg.baseline_grad_bytes = (size_t)continual_baseline_grad_bytes;

    if (fastpath_parity && !eval_path && !load_path) {
        fprintf(stderr, "ERROR: --fastpath-parity requires --eval <ckpt.wubu> or --load <ckpt.wubu>\n");
        return 2;
    }
    if (!isfinite(fastpath_parity_tol) || fastpath_parity_tol <= 0.0) {
        fprintf(stderr, "ERROR: --fastpath-parity-tol must be finite and > 0\n");
        return 2;
    }

    if (wizard_distill) {
        WuBuCliWizardDistill wo = wiz_opts;
        wo.load_path = load_path ? load_path : resume_path;
        wo.train_path = train_path;
        wo.val_path = val_path;
        wo.save_path = save_explicit ? save_path : NULL;
        wo.has_d_model = (d_model_cli > 0);
        wo.d_model = (d_model_cli > 0) ? (uint32_t)d_model_cli : 0u;
        wo.has_n_layers = (n_layers_cli > 0);
        wo.n_layers = (n_layers_cli > 0) ? (uint32_t)n_layers_cli : 0u;
        wo.has_n_heads = (n_heads_cli > 0);
        wo.n_heads = (n_heads_cli > 0) ? (uint32_t)n_heads_cli : 0u;
        wo.has_d_ff = has_ff;
        wo.d_ff = (uint32_t)ff_width;
        wo.has_ctx_len = (ctx_len_cli > 0);
        wo.ctx_len = (ctx_len_cli > 0) ? (uint32_t)ctx_len_cli : 0u;
        wo.has_ball_vae_weight = has_ball_vae_weight;
        wo.ball_vae_weight = ball_vae_weight;
        return wubu_cli_wizard_distill_run(&wo, seed);
    }

    if (os_tool_rl) {
        return wubu_cli_os_tool_rl_run(os_tool_rl_seed, os_tool_rl_steps,
                                       os_tool_rl_tasks, os_tool_rl_eps,
                                       os_tool_rl_bn2);
    }

    if (speech) {
        return wubu_cli_speech_run(speech_seed, speech_frames, speech_snr_min);
    }

    if (speech_duplex) {
        return wubu_cli_speech_duplex_run(speech_seed);
    }

    if (kv_recall && !train_path && !stream_stdin && !eval_path && !eval_lp_path &&
        !load_path && eval_needle_len == 0u && !rlvr_grpo && !kv_fs_dir &&
        !quantize_bitball_in && !eval_bitball_path && !absorb_mother_seed_path &&
        !zephyr_selftest && !plato_key_selftest && !omni_wav_path && !omni_rgb_path) {
        WuBuConfig kg = wubu_preset(scale);
        if (d_model_cli > 0)  kg.d_model  = (uint32_t)d_model_cli;
        if (n_layers_cli > 0) kg.n_layers = (uint32_t)n_layers_cli;
        if (n_heads_cli > 0)  kg.n_heads  = (uint32_t)n_heads_cli;
        if (has_ff)           kg.d_ff     = (uint32_t)ff_width;
        if (ctx_len_cli > 0)  kg.ctx_len  = (uint32_t)ctx_len_cli;
        return wubu_cli_kv_recall_run(NULL, &kg, &kv_opts);
    }

    if (family_scale_mode) {
        if (family_target_params < 0 || family_target_layers < 0 ||
            family_target_ff < 0 || family_target_loops < 0) {
            fprintf(stderr, "ERROR: family target values must be non-negative\n");
            return 2;
        }
        WuBuFamilyScaleCli fa;
        memset(&fa, 0, sizeof(fa));
        fa.load_path = load_path;
        fa.save_path = save_path;
        fa.val_path = val_path;
        fa.report_path = family_report_path;
        fa.target_params = (size_t)family_target_params;
        fa.target_layers = (uint32_t)family_target_layers;
        fa.target_ff = (uint32_t)family_target_ff;
        fa.target_loops = (uint32_t)family_target_loops;
        fa.save_opt = save_opt;
        return run_family_scale_command(&fa, &ao, &scale_cfg);
    }

    if (euclidparam_reparam_dir != 0) {
        /* Checkpoint conversion: preserve the decoded ball rows while moving
         * tok_emb / lm_w between raw z and ball-space storage. */
        const char *in_path = load_path ? load_path : eval_path;
        if (!in_path || !save_path) {
            fprintf(stderr, "ERROR: --euclidparam-to-ball/--euclidparam-to-z require --load <in> --save <out>\n");
            return 2;
        }
        WuBuModel m;
        memset(&m, 0, sizeof(m));
        if (wubu_load(&m, in_path) != 0) {
            fprintf(stderr, "ERROR: failed to load %s\n", in_path);
            return 1;
        }
        if (has_euclidparam_radius) m.cfg.euclidparam_radius = euclidparam_radius;
        int nconv = wubu_model_euclidparam_reparam(&m, euclidparam_reparam_dir);
        if (nconv < 0) {
            fprintf(stderr, "ERROR: euclidparam conversion dir=%d rejected (embed=%u readout=%u "
                    "unit_norm=%u radius=%.6g): checkpoint flags do not match the requested direction\n",
                    euclidparam_reparam_dir, m.cfg.euclidparam_embed, m.cfg.euclidparam_readout,
                    m.cfg.emb_unit_norm, (double)m.cfg.euclidparam_radius);
            wubu_free(&m);
            return 1;
        }
        if (wubu_save(&m, save_path, save_opt) != 0) {
            fprintf(stderr, "ERROR: failed to save %s\n", save_path);
            wubu_free(&m);
            return 1;
        }
        printf("[WuBu euclidparam] reparam dir=%s rows=%d embed=%u readout=%u radius=%.6g -> %s\n",
               (euclidparam_reparam_dir > 0) ? "to_ball" : "to_z", nconv,
               m.cfg.euclidparam_embed, m.cfg.euclidparam_readout,
               (double)m.cfg.euclidparam_radius, save_path);
        wubu_free(&m);
        return 0;
    }

    if (train_path || stream_stdin) {
        /* W2500-2433: Validate CLI bounds for steps, batch, and workers */
        if (steps < 1) {
            fprintf(stderr, "ERROR: --steps %d out of accepted range [1, +inf)\n", steps);
            return 2;
        }
        if (lr_horizon < 0) {
            fprintf(stderr, "ERROR: --lr-horizon %d out of accepted range [0, +inf)\n", lr_horizon);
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
        /* ELR mixed-depth scheduling needs a recurrent loop depth > 1; without
         * this the flag would silently be a no-op on the default --loops 1. */
        if (elr_one_loop_frac > 0.0 && loops < 2) {
            loops = 2;
            printf("[WuBu elr] --elr-one-loop-frac enables elastic recurrence; "
                   "defaulting --loops %d\n", loops);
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
            if (wubu_load_with_all_designs(&m, resume_path) != 0) {
                fprintf(stderr, "ERROR: failed to resume from %s\n", resume_path);
                free(val_buf);
                return 1;
            }
            if (any_attn_override(&ao)) {
                WuBuConfig oc = m.cfg;
                apply_attn_overrides(&oc, &ao);
                wubu_free(&m);
                size_t loaded = 0u, total = 0u;
                if (wubu_load_warm(&m, resume_path, &oc, &loaded, &total) != 0) {
                    fprintf(stderr, "ERROR: failed to warm-start resume from %s\n", resume_path);
                    free(val_buf);
                    return 1;
                }
                printf("[WuBu] Warm-started %s: %zu/%zu tensors loaded (new atomic ball cleanly init)\n",
                       resume_path, loaded, total);
            }
            if (loops > 0) m.cfg.n_loops = (uint32_t)loops;
            if (has_loop_alpha) m.cfg.loop_alpha = (float)loop_alpha;
            if (has_contrastive) m.cfg.contrastive_gamma = (float)contrastive_gamma;
            if (has_lambda_conf) m.cfg.lambda_conf = (float)lambda_conf;
            if (has_tangent_beta) m.cfg.tangent_beta = (float)tangent_beta;
            if (has_c_min_base) m.cfg.c_min_base = (float)c_min_base;
            if (has_c_min_ratio) m.cfg.c_min_ratio = (float)c_min_ratio;
            if (has_shell_scale) m.cfg.shell_scale = (float)shell_scale;
            if (has_shell_spread_lambda) m.cfg.shell_spread_lambda = (float)shell_spread_lambda;
            if (has_entail_cone_weight) m.cfg.entail_cone_weight = (float)entail_cone_weight;
            if (has_entail_cone_aperture) m.cfg.entail_cone_aperture = (float)entail_cone_aperture;
            if (has_entail_cone_grad_cap) m.cfg.entail_cone_grad_cap = (float)entail_cone_grad_cap;
            if (has_ball_infonce_weight) m.cfg.ball_infonce_weight = (float)ball_infonce_weight;
            if (has_ball_infonce_temp) m.cfg.ball_infonce_temp = (float)ball_infonce_temp;
            if (has_ball_infonce_stride) m.cfg.ball_infonce_stride = (uint32_t)ball_infonce_stride;
            if (has_ball_vae_weight) m.cfg.ball_vae_weight = (float)ball_vae_weight;
            if (has_ball_vae_sigma) m.cfg.ball_vae_sigma = (float)ball_vae_sigma;
            if (has_shell_schedule_warmup) m.cfg.shell_schedule_warmup = (uint32_t)shell_schedule_warmup;
            if (has_shell_schedule_decay) m.cfg.shell_schedule_decay = (float)shell_schedule_decay;
            if (has_curv_init_frac) m.cfg.curv_init_frac = (float)curv_init_frac;
            if (has_logit_softcap) m.cfg.logit_softcap = (float)logit_softcap;
            if (has_yarn_scale) m.cfg.rope_yarn_scale = (float)rope_yarn_scale;
            if (has_yarn_orig_ctx) m.cfg.rope_yarn_orig_ctx = rope_yarn_orig_ctx;
            if (has_delta_state_clip) m.cfg.delta_state_clip = (float)delta_state_clip;
            if (has_doc_reset_byte) m.cfg.doc_reset_byte = doc_reset_byte;
            if (has_mtp_steps || has_mtp_depth || has_ngram_buckets || has_mtp_weight || has_patch_size || has_patch_entropy || has_patch_mode || has_patch_max_bytes || has_patch_ctx_scale || delta_mem || has_delta_rank || has_delta_beta ||
                per_head_curv || adaptive_tangent_beta || orth_inject || has_res_init_scale || attn_qk_norm || has_attn_score_softcap ||
                hyp_rmsnorm || hyp_rope ||
                head_gate || value_res || res_scale || tie_embeddings || has_ffn_act || mtp_tie_head || patch_local_rec ||
                geodesic_decode || has_geodesic_curv || has_geodesic_tau_init ||
                has_geodesic_tau_min || has_geodesic_tau_max || has_geodesic_max_dist2 ||
                has_ff || fast_silu || has_ffn_topk || curv_moe_experts > 0u || curv_moe_hidden > 0u ||
                has_product_head_split || has_product_euc_curv || any_wave3_override(&w3) ||
                lorentz_readout_flag || has_lorentz_curv || has_lorentz_mix_init ||
                euclidparam_embed_flag >= 0 || euclidparam_readout_flag >= 0 ||
                has_euclidparam_radius) {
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
                apply_byte_patch_overrides(&ov, has_patch_mode, patch_mode_cli,
                                           has_patch_max_bytes, patch_max_bytes,
                                           has_patch_ctx_scale, patch_ctx_scale);
                if (delta_mem || has_delta_rank || has_delta_beta) ov.delta_mem = 1u;
                if (has_delta_rank) ov.delta_rank = (uint32_t)delta_rank;
                if (has_delta_beta) ov.delta_beta_init = (float)delta_beta_init;
                if (per_head_curv) ov.per_head_curv = 1u;
                if (adaptive_tangent_beta) ov.adaptive_tangent_beta = 1u;
                if (orth_inject) ov.orth_inject = 1u;
                if (has_res_init_scale) ov.res_init_scale = (uint32_t)res_init_scale;
                if (attn_qk_norm) ov.attn_qk_norm = 1u;
                if (hyp_rmsnorm) ov.hyp_rmsnorm = 1u;
                if (hyp_rope) ov.hyp_rope = 1u;
                if (has_attn_score_softcap) ov.attn_score_softcap = (float)attn_score_softcap;
                if (head_gate) ov.head_gate = 1u;
                if (value_res) ov.value_res = 1u;
                if (res_scale) ov.res_scale = 1u;
                if (tie_embeddings) ov.tie_embeddings = 1u;
                if (geodesic_decode) ov.geodesic_decode = 1u;
                if (has_geodesic_curv) ov.geodesic_curv = (float)geodesic_curv;
                if (has_geodesic_tau_init) ov.geodesic_tau_init = (float)geodesic_tau_init;
                if (has_geodesic_tau_min) ov.geodesic_tau_min = (float)geodesic_tau_min;
                if (has_geodesic_tau_max) ov.geodesic_tau_max = (float)geodesic_tau_max;
                if (has_geodesic_max_dist2) ov.geodesic_max_dist2 = (float)geodesic_max_dist2;
                if (has_ffn_act) ov.ffn_act = (uint32_t)ffn_act;
                if (has_ff) ov.d_ff = (uint32_t)ff_width;
                if (fast_silu) ov.fast_silu = 1u;
                if (has_ffn_topk) ov.ffn_topk = (uint32_t)ffn_topk;
                if (curv_moe_experts > 0u) {
                    ov.curv_moe_experts = curv_moe_experts;
                    ov.curv_moe_topk = curv_moe_topk;
                    ov.curv_moe_euclid = curv_moe_euclid ? 1u : 0u;
                    ov.curv_moe_temp = curv_moe_temp;
                    ov.curv_moe_balance = curv_moe_balance;
                    ov.curv_moe_curv_init = curv_moe_curv;
                }
                if (curv_moe_hidden > 0u) {
                    if (ov.curv_moe_experts < 2u) ov.curv_moe_experts = 2u;
                    ov.curv_moe_hidden = curv_moe_hidden;
                    ov.d_ff = (uint32_t)((size_t)ov.curv_moe_experts * (size_t)curv_moe_hidden);
                }
                if (has_ff && curv_moe_hidden == 0u && ov.curv_moe_hidden > 0u) {
                    /* --ff on resume must keep d_ff == E*hidden: re-derive the
                     * per-expert width from the new d_ff (or drop it when the
                     * new width no longer divides evenly). */
                    if (ov.curv_moe_experts >= 2u && (ov.d_ff % ov.curv_moe_experts) == 0u)
                        ov.curv_moe_hidden = ov.d_ff / ov.curv_moe_experts;
                    else
                        ov.curv_moe_hidden = 0u;
                }
                if (curv_moe_off) {
                    ov.curv_moe_experts = 0u;
                    ov.curv_moe_topk = 0u;
                }
                if (ball_moe_experts > 0u) {
                    ov.ball_moe_experts = ball_moe_experts;
                    ov.ball_moe_topk = ball_moe_topk ? ball_moe_topk : 1u;
                    ov.ball_moe_hidden = ball_moe_hidden;
                    ov.ball_moe_shared = ball_moe_shared;
                    ov.ball_moe_euclid = ball_moe_euclid ? 1u : 0u;
                    ov.ball_moe_temp = ball_moe_temp;
                    ov.ball_moe_balance = ball_moe_balance;
                    ov.ball_moe_bias_rate = ball_moe_bias_rate;
                }
                if (mtp_tie_head) ov.mtp_tie_head = 1u;
                if (patch_local_rec) ov.patch_local_rec = 1u;
                if (lorentz_readout_flag) ov.lorentz_readout = 1u;
                if (euclidparam_embed_flag >= 0)   ov.euclidparam_embed   = euclidparam_embed_flag ? 1u : 0u;
                if (euclidparam_readout_flag >= 0) ov.euclidparam_readout = euclidparam_readout_flag ? 1u : 0u;
                if (has_euclidparam_radius)        ov.euclidparam_radius  = euclidparam_radius;
                if (has_lorentz_curv)     ov.lorentz_curv     = lorentz_curv;
                if (has_lorentz_mix_init) ov.lorentz_mix_init = lorentz_mix_init;
                if (has_product_head_split) ov.product_head_split = w4_product_head_split;
                if (has_product_euc_curv) ov.product_euc_curv = product_euc_curv;
                apply_wave3_overrides(&ov, &w3);
                wubu_free(&m);
                if (wubu_load_with_config(&m, resume_path, &ov) != 0) {
                    fprintf(stderr, "ERROR: failed to warm-start resume from %s\n", resume_path);
                    free(val_buf);
                    return 1;
                }
            }
            {
                const uint32_t loaded_opt = m.cfg.opt_type;
                const bool opt_override = pretrain_ov.has_opt_type;
                apply_pretrain_overrides(&m.cfg, &pretrain_ov);
                const uint32_t target_opt = m.cfg.opt_type;
                if (opt_override && target_opt != loaded_opt) {
                    m.cfg.opt_type = loaded_opt;
                    if (wubu_model_convert_optimizer(&m, (WuBuOptType)target_opt) != 0) {
                        fprintf(stderr, "ERROR: failed to hand off optimizer state on resume\n");
                        free(val_buf);
                        wubu_free(&m);
                        return 1;
                    }
                    printf("[WuBu] Optimizer handoff on resume: opt_type %u -> %u (moments reset)\n",
                           (unsigned)loaded_opt, (unsigned)target_opt);
                }
            }
            if (ctx_len_cli > 0) {
                m.cfg.ctx_len = (uint32_t)ctx_len_cli;
                if (m.cfg.attn_window == 0u || m.cfg.attn_window > m.cfg.ctx_len) {
                    m.cfg.attn_window = m.cfg.ctx_len;
                }
            }
            if (max_ctx_cli > 0u) m.cfg.max_ctx = max_ctx_cli;
            if (has_fastpath_cli) m.cfg.fastpath = fastpath_cli;
            if (mup_base_width) m.cfg.mup_base_width = mup_base_width;
            if (block_probe)             m.cfg.block_probe          = 1u;
            if (has_block_probe_steps)   m.cfg.block_probe_steps    = block_probe_steps;
            if (has_block_probe_dist)    m.cfg.block_probe_dist_min = (float)block_probe_dist;
            if (has_block_probe_tol)     m.cfg.block_probe_tol      = (float)block_probe_tol;
            if (has_block_probe_seq)     m.cfg.block_probe_seq_len  = block_probe_seq;
            if (has_block_probe_seed)    m.cfg.block_probe_seed     = (uint64_t)block_probe_seed;
            printf("[WuBu] Resumed %s at step=%llu tokens=%llu best_bpc=%.4f\n",
                   resume_path, (unsigned long long)m.step, (unsigned long long)m.tokens_seen, m.best_val_bpc);
        } else {
            WuBuConfig cfg = wubu_preset(scale);
            if (d_model_cli > 0)  cfg.d_model  = (uint32_t)d_model_cli;
            if (n_layers_cli > 0) cfg.n_layers = (uint32_t)n_layers_cli;
            if (n_heads_cli > 0)  cfg.n_heads  = (uint32_t)n_heads_cli;
            if (ctx_len_cli > 0)  cfg.ctx_len  = (uint32_t)ctx_len_cli;
            if (cfg.n_heads == 0u || (cfg.d_model % cfg.n_heads) != 0u) {
                fprintf(stderr, "ERROR: d_model (%u) must be divisible by n_heads (%u)\n",
                        cfg.d_model, cfg.n_heads);
                free(val_buf);
                return 1;
            }
            cfg.euclidean_mode = euclid_mode ? 1u : 0u;
            if (has_fastpath_cli) cfg.fastpath = fastpath_cli;
        if (omni_vocab) cfg.vocab_size = WUBU_OMNI_VOCAB_SIZE;
            if (loops > 0) cfg.n_loops = (uint32_t)loops;
            if (has_loop_alpha) cfg.loop_alpha = (float)loop_alpha;
            if (has_contrastive) cfg.contrastive_gamma = (float)contrastive_gamma;
            if (has_lambda_conf) cfg.lambda_conf = (float)lambda_conf;
            if (has_tangent_beta) cfg.tangent_beta = (float)tangent_beta;
            if (has_c_min_base) cfg.c_min_base = (float)c_min_base;
            if (has_c_min_ratio) cfg.c_min_ratio = (float)c_min_ratio;
            if (has_shell_scale) cfg.shell_scale = (float)shell_scale;
            if (has_shell_spread_lambda) cfg.shell_spread_lambda = (float)shell_spread_lambda;
            if (has_entail_cone_weight) cfg.entail_cone_weight = (float)entail_cone_weight;
            if (has_entail_cone_aperture) cfg.entail_cone_aperture = (float)entail_cone_aperture;
            if (has_entail_cone_grad_cap) cfg.entail_cone_grad_cap = (float)entail_cone_grad_cap;
            if (has_ball_infonce_weight) cfg.ball_infonce_weight = (float)ball_infonce_weight;
            if (has_ball_infonce_temp) cfg.ball_infonce_temp = (float)ball_infonce_temp;
            if (has_ball_infonce_stride) cfg.ball_infonce_stride = (uint32_t)ball_infonce_stride;
            if (has_ball_vae_weight) cfg.ball_vae_weight = (float)ball_vae_weight;
            if (has_ball_vae_sigma) cfg.ball_vae_sigma = (float)ball_vae_sigma;
            if (has_shell_schedule_warmup) cfg.shell_schedule_warmup = (uint32_t)shell_schedule_warmup;
            if (has_shell_schedule_decay) cfg.shell_schedule_decay = (float)shell_schedule_decay;
            if (has_curv_init_frac) cfg.curv_init_frac = (float)curv_init_frac;
            if (has_mtp_steps) cfg.mtp_steps = (uint32_t)mtp_steps;
            if (has_mtp_depth) {
                if (mtp_depth <= 0) cfg.mtp_steps = 1u;
                else { cfg.mtp_steps = (uint32_t)mtp_depth + 1u; cfg.mtp_tie_head = 1u; cfg.mtp_seq = 1u; }
            }
            if (has_ngram_buckets) cfg.ngram_buckets = ngram_buckets;
            if (has_mtp_weight) cfg.mtp_weight = (float)mtp_weight;
            if (has_patch_size) cfg.patch_size = (uint32_t)patch_size;
            if (has_patch_entropy) cfg.patch_entropy_thresh = (float)patch_entropy_thresh;
            apply_byte_patch_overrides(&cfg, has_patch_mode, patch_mode_cli,
                                       has_patch_max_bytes, patch_max_bytes,
                                       has_patch_ctx_scale, patch_ctx_scale);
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
            if (lorentz_readout_flag)    cfg.lorentz_readout    = 1u;
            if (euclidparam_embed_flag >= 0)   cfg.euclidparam_embed   = euclidparam_embed_flag ? 1u : 0u;
            if (euclidparam_readout_flag >= 0) cfg.euclidparam_readout = euclidparam_readout_flag ? 1u : 0u;
            if (has_euclidparam_radius)        cfg.euclidparam_radius  = euclidparam_radius;
            if (has_lorentz_curv)        cfg.lorentz_curv       = lorentz_curv;
            if (has_lorentz_mix_init)    cfg.lorentz_mix_init   = lorentz_mix_init;
            if (has_product_head_split)  cfg.product_head_split   = w4_product_head_split;
            if (has_product_euc_curv)    cfg.product_euc_curv     = product_euc_curv;
            if (riem_embed_adam)         cfg.riem_embed_adam      = 1u;
            if (riem_embed_adam_off)     cfg.riem_embed_adam      = 0u;
            if (has_ball_optimizer)      cfg.ball_optimizer       = ball_optimizer;
            if (has_rsgd_momentum)       cfg.ball_rsgd_momentum   = (float)rsgd_momentum;
            if (has_rsgd_max_grad_norm)  cfg.ball_rsgd_max_grad_norm = (float)rsgd_max_grad_norm;
            if (riem_adam_matrices)      cfg.riem_adam_matrices   = 1u;
            if (riem_adam_matrices_off)  cfg.riem_adam_matrices   = 0u;
            if (geo_audit)               cfg.geo_audit            = 1u;
            if (has_geo_audit_every)     cfg.geo_audit_every      = geo_audit_every;
            if (has_geo_audit_tol)       cfg.geo_audit_tol        = (float)geo_audit_tol;
            if (block_probe)             cfg.block_probe          = 1u;
            if (has_block_probe_steps)   cfg.block_probe_steps    = block_probe_steps;
            if (has_block_probe_dist)    cfg.block_probe_dist_min = (float)block_probe_dist;
            if (has_block_probe_tol)     cfg.block_probe_tol      = (float)block_probe_tol;
            if (has_block_probe_seq)     cfg.block_probe_seq_len  = block_probe_seq;
            if (has_block_probe_seed)    cfg.block_probe_seed     = (uint64_t)block_probe_seed;
            if (w4_shell_topk)           cfg.shell_topk           = w4_shell_topk;
            if (w4_curv_router)          cfg.curv_router          = w4_curv_router;
            if (has_w4_curv_bal)         cfg.curv_router_bal      = w4_curv_router_bal;
            if (has_w4_curv_max)         cfg.curv_router_curv_max = w4_curv_router_curv_max;
            if (has_w4_curv_lo)          cfg.curv_router_curv_lo  = w4_curv_router_curv_lo;
            if (has_w4_curv_init)        cfg.curv_router_curv_init = w4_curv_router_curv_init;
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
            if (hyp_rmsnorm) cfg.hyp_rmsnorm = 1u;
            if (hyp_rope) cfg.hyp_rope = 1u;
            if (radial_tower_cli >= 0) cfg.radial_tower = (uint32_t)radial_tower_cli;
            if (radial_tower_levels_cli > 0u) cfg.radial_tower_levels = radial_tower_levels_cli;
            if (fmatrix_mix_cli >= 0) cfg.fmatrix_mix = (uint32_t)fmatrix_mix_cli;
            if (fmatrix_mix_block_cli != WUBU_FMATRIX_MIX_BLOCK_LAST)
                cfg.fmatrix_mix_block = fmatrix_mix_block_cli;
            if (has_fmatrix_mix_power) cfg.fmatrix_mix_power = fmatrix_mix_power_cli;
            if (complex_block_cli >= 0) cfg.complex_block = (uint32_t)complex_block_cli;
            if (has_attn_score_softcap) cfg.attn_score_softcap = (float)attn_score_softcap;
            if (head_gate) cfg.head_gate = 1u;
            if (value_res) cfg.value_res = 1u;
            if (res_scale) cfg.res_scale = 1u;
            if (tie_embeddings) cfg.tie_embeddings = 1u;
            if (geodesic_decode) cfg.geodesic_decode = 1u;
            if (has_geodesic_curv) cfg.geodesic_curv = (float)geodesic_curv;
            if (has_geodesic_tau_init) cfg.geodesic_tau_init = (float)geodesic_tau_init;
            if (has_geodesic_tau_min) cfg.geodesic_tau_min = (float)geodesic_tau_min;
            if (has_geodesic_tau_max) cfg.geodesic_tau_max = (float)geodesic_tau_max;
            if (has_geodesic_max_dist2) cfg.geodesic_max_dist2 = (float)geodesic_max_dist2;
            if (has_ffn_act) cfg.ffn_act = (uint32_t)ffn_act;
            if (has_ff) cfg.d_ff = (uint32_t)ff_width;
            if (fast_silu) cfg.fast_silu = 1u;
            if (has_ffn_topk) cfg.ffn_topk = (uint32_t)ffn_topk;
            if (curv_moe_experts > 0u) {
                cfg.curv_moe_experts = curv_moe_experts;
                cfg.curv_moe_topk = curv_moe_topk;
                cfg.curv_moe_euclid = curv_moe_euclid ? 1u : 0u;
                cfg.curv_moe_temp = curv_moe_temp;
                cfg.curv_moe_balance = curv_moe_balance;
                cfg.curv_moe_curv_init = curv_moe_curv;
            }
            if (curv_moe_hidden > 0u) {
                if (cfg.curv_moe_experts < 2u) cfg.curv_moe_experts = 2u;
                cfg.curv_moe_hidden = curv_moe_hidden;
                cfg.d_ff = (uint32_t)((size_t)cfg.curv_moe_experts * (size_t)curv_moe_hidden);
            }
            if (curv_moe_off) {
                cfg.curv_moe_experts = 0u;
                cfg.curv_moe_topk = 0u;
            }
            if (ball_moe_experts > 0u) {
                cfg.ball_moe_experts = ball_moe_experts;
                cfg.ball_moe_topk = ball_moe_topk ? ball_moe_topk : 1u;
                cfg.ball_moe_hidden = ball_moe_hidden;
                cfg.ball_moe_shared = ball_moe_shared;
                cfg.ball_moe_euclid = ball_moe_euclid ? 1u : 0u;
                cfg.ball_moe_temp = ball_moe_temp;
                cfg.ball_moe_balance = ball_moe_balance;
                cfg.ball_moe_bias_rate = ball_moe_bias_rate;
            }
            if (mtp_tie_head) cfg.mtp_tie_head = 1u;
            if (patch_local_rec) cfg.patch_local_rec = 1u;
            apply_wave3_overrides(&cfg, &w3);
            apply_pretrain_overrides(&cfg, &pretrain_ov);
            apply_attn_overrides(&cfg, &ao);
            if (has_fastpath_cli) cfg.fastpath = fastpath_cli;
            if (wubu_init(&m, &cfg, seed) != 0) {
                fprintf(stderr, "ERROR: model init failed\n");
                free(val_buf);
                return 1;
            }
        }

        WuBuModel teacher_model;
        bool teacher_loaded = false;
        if (distill_teacher_path || distill_logits_path) {
            const char *tpath = distill_teacher_path ? distill_teacher_path : distill_logits_path;
            memset(&teacher_model, 0, sizeof(teacher_model));
            if (wubu_load(&teacher_model, tpath) != 0) {
                fprintf(stderr, "ERROR: cannot load distillation teacher '%s'\n", tpath);
                wubu_free(&m);
                free(val_buf);
                return 1;
            }
            WuBuDistillConfig dcfg;
            wubu_distill_default_cfg(&dcfg);
            if (distill_alpha >= 0.0)   dcfg.alpha = distill_alpha;
            if (distill_temp > 0.0)     dcfg.temperature = distill_temp;
            if (distill_infonce >= 0.0) dcfg.infonce = distill_infonce;
            if (distill_curv > 0.0)     dcfg.curvature = distill_curv;
            if (teacher_model.cfg.ctx_len < m.cfg.ctx_len) {
                fprintf(stderr, "ERROR: distillation teacher ctx_len=%u < student ctx_len=%u\n",
                        teacher_model.cfg.ctx_len, m.cfg.ctx_len);
                wubu_free(&teacher_model);
                wubu_free(&m);
                free(val_buf);
                return 1;
            }
            int drc = wubu_model_distill_attach(&m, &teacher_model, &dcfg);
            if (drc != 0) {
                fprintf(stderr, "ERROR: cannot attach distillation teacher (alpha=%.3f T=%.2f beta=%.3f)\n",
                        dcfg.alpha, dcfg.temperature, dcfg.infonce);
                wubu_free(&teacher_model);
                wubu_free(&m);
                free(val_buf);
                return 1;
            }
            teacher_loaded = true;
            printf("[WuBu distill] teacher=%s d_model=%u->%u n_layers=%u->%u | alpha=%.3f T=%.2f "
                   "beta=%.3f tau=%.2f c=%.4f | manifold theft live\n",
                   tpath, teacher_model.cfg.d_model, m.cfg.d_model,
                   teacher_model.cfg.n_layers, m.cfg.n_layers,
                   dcfg.alpha, dcfg.temperature, dcfg.infonce, dcfg.infonce_temp,
                   dcfg.curvature);
            fflush(stdout);
        }

        WuBuTrainConfig tc;
        memset(&tc, 0, sizeof(tc));
        tc.steps          = steps;
        tc.lr_horizon     = (lr_horizon > 0) ? lr_horizon : steps;
        tc.max_seconds    = max_seconds;
        tc.batch_size     = batch_size;
        tc.num_workers    = workers;
        tc.lr_max         = lr;
        tc.lr_min         = lr * 0.08;
        tc.warmup_steps   = (tc.lr_horizon >= 40) ? (tc.lr_horizon / 12) : 2;
        tc.weight_decay   = wubu_adamw_config_default().weight_decay;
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
        tc.conformal_lr        = conformal_lr;
        tc.conformal_lr_exp    = conformal_lr_exp;
        tc.hive_store_fast     = hive_store_fast;
        tc.hive_store_max_block_cap = hive_store_max_block_cap;
        tc.clip_boundary_invariant = clip_boundary_invariant;
        tc.max_tangent_norm    = max_tangent_norm;
        tc.conformal_lr_floor  = conformal_lr_floor;
        tc.mtp_warmup_steps = mtp_warmup_steps;
        tc.save_path      = save_path;
        tc.ctx_schedule   = ctx_schedule_cli;
        tc.grad_accum     = grad_accum;
        tc.accum_steps    = accum_steps;
        tc.async_step     = async_step_cli;
        tc.async_delay    = async_delay_cli;
        tc.async_max_staleness = async_max_staleness_cli;
        tc.async_stale_decay   = async_stale_decay_cli;
        tc.async_grad_clip     = async_grad_clip_cli;
        tc.async_ef            = async_ef_cli;
        tc.sphere_layers  = sphere_layers_cli;
        tc.sphere_sync    = sphere_layers_sync_cli;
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
        tc.mp2s           = (m.cfg.mp2s != 0u) || (m.cfg.opt_type == (uint32_t)WUBU_OPT_MP2S);
        tc.mp2s_crms      = (double)m.cfg.mp2s_crms;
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
        memset(&st, 0, sizeof(st));
        int rc = 0;
        WuBuBallLora ball_lora;
        memset(&ball_lora, 0, sizeof(ball_lora));
        bool ball_lora_active = false;
        if (ball_lora_rank > 0) {
            double lora_alpha = (ball_lora_alpha > 0.0) ? ball_lora_alpha : (double)ball_lora_rank;
            if (wubu_ball_lora_init(&ball_lora, m.cfg.n_layers, m.cfg.d_model,
                                    (size_t)ball_lora_rank, lora_alpha, seed) == 0) {
                ball_lora_active = true;
                printf("[WuBu ball-lora] layers=%u dim=%u rank=%d params=%zu alpha=%.3f\n",
                       m.cfg.n_layers, m.cfg.d_model, ball_lora_rank,
                       wubu_ball_lora_params(&ball_lora), lora_alpha);
            }
        }
        if (nemo_opt) {
            if (stream_stdin || !train_path) {
                fprintf(stderr, "ERROR: --nemo-opt requires --train <corpus> (streaming unsupported)\n");
                if (ball_lora_active) wubu_ball_lora_free(&ball_lora);
                if (teacher_loaded) wubu_free(&teacher_model);
                wubu_free(&m);
                free(val_buf);
                return 1;
            }
            size_t ntrain_len = 0;
            uint8_t *ntrain_buf = read_entire_file(train_path, &ntrain_len);
            if (!ntrain_buf) {
                fprintf(stderr, "ERROR: cannot read %s\n", train_path);
                if (ball_lora_active) wubu_ball_lora_free(&ball_lora);
                if (teacher_loaded) wubu_free(&teacher_model);
                wubu_free(&m);
                free(val_buf);
                return 1;
            }
            WuBuNemoTrainCfg ncfg;
            wubu_nemo_train_cfg_default(&ncfg);
            ncfg.steps = steps;
            ncfg.batch_size = (batch_size > 0) ? batch_size : ncfg.batch_size;
            ncfg.eval_batches = 4;
            ncfg.seed = seed;
            ncfg.lr_max = (nemo_lr > 0.0) ? nemo_lr : (tc.lr_max * 10.0);
            ncfg.lr_min = ncfg.lr_max * 0.1;
            ncfg.weight_decay = tc.weight_decay;
            ncfg.grad_clip = tc.grad_clip;
            ncfg.adam_beta1 = 0.9;
            ncfg.adam_beta2 = 0.95;
            ncfg.adam_eps = 1e-8;
            ncfg.curvature = (nemo_curvature > 0.0)
                ? nemo_curvature
                : wubu_nemo_derive_curvature(&m, nemo_target_bn2);
            if (!(ncfg.curvature > 0.0)) ncfg.curvature = 0.02;
            ncfg.mode = nemo_adam_baseline ? WUBU_NEMO_MODE_ADAM : WUBU_NEMO_MODE_RIEMANN_MUON;
            wubu_nemo_muon_cfg_default(&ncfg.muon);
            if (nemo_ns_steps > 0) ncfg.muon.ns_steps = nemo_ns_steps;
            if (nemo_max_tangent > 0.0) ncfg.muon.max_tangent_norm = nemo_max_tangent;
            if (nemo_margin > 0.0) ncfg.muon.ball_margin = nemo_margin;
            if (nemo_closure > 0.0) ncfg.muon.ball_closure_max = nemo_closure;
            ncfg.muon.use_holo = nemo_holo ? 1 : 0;
            WuBuNemoTrainStats nst;
            memset(&nst, 0, sizeof(nst));
            int nrc = wubu_nemo_train_model(&m, ntrain_buf, ntrain_len,
                                            val_buf, val_len, &ncfg, &nst);
            if (nrc == 0) {
                printf("[WuBu nemo-opt] mode=%s steps=%llu tokens=%llu "
                       "bpc=%.4f->%.4f max_bn2=%.4f skipped=%d lr=%.3g "
                       "curvature=%.6g ns_steps=%d\n",
                       (ncfg.mode == WUBU_NEMO_MODE_ADAM) ? "adam" : "riemann-muon",
                       (unsigned long long)nst.steps,
                       (unsigned long long)nst.tokens,
                       nst.init_bpc, nst.final_bpc, nst.max_bn2,
                       nst.skipped_steps, ncfg.lr_max, ncfg.curvature,
                       ncfg.muon.ns_steps);
                WuBuNemoRunManifest rm;
                wubu_nemo_run_manifest_clear(&rm);
                rm.seed = seed;
                rm.step = nst.steps;
                rm.total_steps = nst.steps;
                rm.tokens_seen = nst.tokens;
                rm.model_fingerprint = wubu_config_fingerprint(&m.cfg);
                rm.corpus_fingerprint = wubu_nemo_fnv1a64(ntrain_buf, ntrain_len);
                rm.lr_max = ncfg.lr_max;
                rm.lr_min = ncfg.lr_min;
                rm.curvature = ncfg.curvature;
                rm.batch_size = (uint32_t)ncfg.batch_size;
                rm.n_shards = 1u;
                const char *opt_name = (ncfg.mode == WUBU_NEMO_MODE_ADAM)
                    ? "adam" : "riemann-muon";
                snprintf(rm.optimizer, sizeof(rm.optimizer), "%s", opt_name);
                snprintf(rm.scaler, sizeof(rm.scaler), "%s", "none");
                if (nemo_manifest_path && nemo_manifest_path[0]) {
                    if (wubu_nemo_run_manifest_write(&rm, nemo_manifest_path) != 0) {
                        fprintf(stderr, "WARNING: failed to write nemo manifest %s\n",
                                nemo_manifest_path);
                    }
                }
                if (save_explicit) {
                    if (wubu_save(&m, save_path, save_opt) != 0) {
                        fprintf(stderr, "ERROR: failed to save %s\n", save_path);
                        nrc = 1;
                    }
                }
            } else {
                fprintf(stderr, "ERROR: nemo-opt training failed (rc=%d)\n", nrc);
            }
            free(ntrain_buf);
            if (ball_lora_active) wubu_ball_lora_free(&ball_lora);
            if (teacher_loaded) wubu_free(&teacher_model);
            wubu_free(&m);
            free(val_buf);
            return (nrc == 0) ? 0 : 1;
        }

        if (stream_stdin) {
            if (nemo_curate) {
                WuBuNemoConfig curcfg;
                wubu_nemo_config_init(&curcfg);
                if (nemo_curate_curvature > 0.0) curcfg.curvature = nemo_curate_curvature;
                if (nemo_curate_threshold > 0.0) curcfg.dedup_threshold = nemo_curate_threshold;
                if (nemo_curate_quality_min >= 0.0) curcfg.quality_min = nemo_curate_quality_min;
                if (nemo_curate_dim > 0) curcfg.dim = (uint32_t)nemo_curate_dim;
                curcfg.seed = seed;
                if (wubu_nemo_config_valid(&curcfg) != 1) {
                    fprintf(stderr, "ERROR: invalid --nemo-curate configuration\n");
                    if (ball_lora_active) wubu_ball_lora_free(&ball_lora);
                    if (teacher_loaded) wubu_free(&teacher_model);
                    wubu_free(&m);
                    free(val_buf);
                    return 2;
                }
                FILE *curated = tmpfile();
                if (!curated) {
                    fprintf(stderr, "ERROR: --nemo-curate could not create a temporary stream\n");
                    if (ball_lora_active) wubu_ball_lora_free(&ball_lora);
                    if (teacher_loaded) wubu_free(&teacher_model);
                    wubu_free(&m);
                    free(val_buf);
                    return 1;
                }
                WuBuNemoStreamStats cs;
                int crc = wubu_nemo_stream_filter(stdin, curated, &curcfg, &cs);
                if (crc != 0) {
                    fprintf(stderr, "ERROR: --nemo-curate stream filter failed (rc=%d)\n", crc);
                    fclose(curated);
                    if (ball_lora_active) wubu_ball_lora_free(&ball_lora);
                    if (teacher_loaded) wubu_free(&teacher_model);
                    wubu_free(&m);
                    free(val_buf);
                    return 1;
                }
                size_t pii_redacted = cs.pii.emails + cs.pii.phones + cs.pii.keys +
                                      cs.pii.tokens + cs.pii.ssns;
                printf("[WuBu nemo-curate] lines_in=%zu lines_out=%zu duplicates=%zu "
                       "low_quality=%zu pii_redacted=%zu leaks=%zu\n",
                       cs.lines_in, cs.lines_out, cs.duplicates, cs.low_quality,
                       pii_redacted, cs.pii.leaks);
                rewind(curated);
                rc = wubu_train_stream(&m, curated, ring_kb * 1024u, val_buf, val_len, &tc, &st);
                fclose(curated);
            } else {
                rc = wubu_train_stream(&m, stdin, ring_kb * 1024u, val_buf, val_len, &tc, &st);
            }
        } else {
            size_t train_len = 0;
            uint8_t *train_buf = read_entire_file(train_path, &train_len);
            if (!train_buf) {
                fprintf(stderr, "ERROR: cannot read %s\n", train_path);
                if (ball_lora_active) wubu_ball_lora_free(&ball_lora);
                if (teacher_loaded) wubu_free(&teacher_model);
                wubu_free(&m);
                free(val_buf);
                return 1;
            }
            char train_sha[65];
            wubu_ingest_sha256_hex(train_buf, train_len, train_sha);
            printf("[WuBu ingest] source=%s bytes=%zu sha256=%s\n",
                   train_path, train_len, train_sha);
            bool runtime_wired = (elr_one_loop_frac > 0.0) || riemann_opt || curriculum;
            if (scale_cfg.mode == WUBU_SCALE_MODE_OFF && !runtime_wired) {
                rc = wubu_train(&m, train_buf, train_len, val_buf, val_len, &tc, &st);
            } else if (scale_cfg.mode == WUBU_SCALE_MODE_OFF) {
                int chunk_steps = (tc.eval_every > 0) ? tc.eval_every : steps;
                if (chunk_steps < 1) chunk_steps = 1;
                if (chunk_steps > steps) chunk_steps = steps;

                uint32_t base_loops = m.cfg.n_loops ? m.cfg.n_loops : 1u;
                bool elr_active = (elr_one_loop_frac > 0.0) && base_loops > 1u;
                uint64_t target_one_loop = 0u;
                if (elr_active) {
                    target_one_loop = (uint64_t)llround((double)steps * elr_one_loop_frac);
                    if (target_one_loop > (uint64_t)steps) target_one_loop = (uint64_t)steps;
                }
                uint64_t one_loop_done = 0u;

                WuBuCurriculumEngine ceng;
                memset(&ceng, 0, sizeof(ceng));
                bool cur_active = false;
                WuBuMainCurriculumSlice csl[WUBU_CURRICULUM_MAX_BASINS];
                memset(csl, 0, sizeof(csl));
                uint32_t csl_n = 0u, csl_admitted = 0u;
                if (curriculum) {
                    WuBuCurriculumConfig ccfg;
                    wubu_curriculum_config_default(&ccfg);
                    ccfg.seed = seed ? seed : ccfg.seed;
                    if (wubu_curriculum_init(&ceng, &ccfg) == 0) {
                        cur_active = true;
                        csl_n = ceng.n_basins;
                        size_t seg = train_len / (size_t)csl_n;
                        for (uint32_t bi = 0u; bi < csl_n; bi++) {
                            csl[bi].start = (size_t)bi * seg;
                            csl[bi].len = (bi + 1u == csl_n)
                                ? (train_len - csl[bi].start) : seg;
                            csl[bi].admitted = false;
                        }
                        double admit_loss = log((double)(m.cfg.vocab_size
                                                         ? m.cfg.vocab_size
                                                         : WUBU_MODEL_VOCAB));
                        for (uint32_t bi = 0u; bi < csl_n; bi++) {
                            if (csl[bi].len == 0u) continue;
                            WuBuCurriculumDecision dec;
                            memset(&dec, 0, sizeof(dec));
                            if (wubu_curriculum_admit(&ceng, bi, train_buf + csl[bi].start,
                                                      csl[bi].len, admit_loss, 0.0,
                                                      &dec) == 0) {
                                csl[bi].admitted = dec.accepted;
                            } else {
                                csl[bi].admitted = true;
                            }
                            if (csl[bi].admitted) csl_admitted++;
                        }
                        if (csl_admitted == 0u) {
                            for (uint32_t bi = 0u; bi < csl_n; bi++)
                                csl[bi].admitted = (csl[bi].len > 0u);
                            csl_admitted = csl_n;
                            printf("[WuBu curriculum] admission rejected every basin; "
                                   "failing open to full corpus\n");
                        }
                        printf("[WuBu curriculum] basins=%u admitted=%u docs_seen=%llu "
                               "docs_admitted=%llu docs_rejected=%llu\n",
                               csl_n, csl_admitted,
                               (unsigned long long)ceng.docs_seen,
                               (unsigned long long)ceng.docs_admitted,
                               (unsigned long long)ceng.docs_rejected);
                        fflush(stdout);
                    }
                }

                WuBuMainRiemState rstate;
                memset(&rstate, 0, sizeof(rstate));
                bool riem_ready = false;
                if (riemann_opt) {
                    WuBuRiemAdamCfg rac;
                    wubu_riem_adam_cfg_default(&rac);
                    if (tc.weight_decay > 0.0) rac.weight_decay = tc.weight_decay;
                    if (tc.grad_clip > 0.0) rac.max_tangent_norm = tc.grad_clip;
                    if (wubu_main_riem_init(&rstate, &m, &rac, riem_kp, riem_ki,
                                            riem_kd, riem_chi_target) == 0) {
                        riem_ready = true;
                        printf("[WuBu riemann-opt] adam=on dim=%u c_bounds=[%.4f,%.4f] "
                               "chi_target=%.4f\n", rstate.dim, rstate.c_lo,
                               rstate.c_hi, rstate.chi_target);
                        fflush(stdout);
                    }
                }
                if (elr_active) {
                    wubu_main_elastic_loop_probe(&m, train_buf, train_len,
                                                 base_loops, elr_one_loop_frac,
                                                 seed);
                    printf("[WuBu elr] one_loop_frac=%.3f one_loop_steps=%llu/%d "
                           "max_loops=%u\n", elr_one_loop_frac,
                           (unsigned long long)target_one_loop, steps, base_loops);
                    fflush(stdout);
                }

                int remaining = steps;
                uint64_t total_steps = 0u, total_tokens = 0u;
                double total_elapsed = 0.0;
                double max_bn2_all = 0.0;
                uint32_t basin_cursor = 0u;
                while (remaining > 0 && rc == 0) {
                    int chunk = chunk_steps;
                    if (chunk > remaining) chunk = remaining;
                    bool one_loop = false;
                    if (elr_active && one_loop_done < target_one_loop) {
                        one_loop = true;
                        uint64_t left = target_one_loop - one_loop_done;
                        if ((uint64_t)chunk > left) chunk = (int)left;
                    }
                    m.cfg.n_loops = one_loop ? 1u : base_loops;

                    const uint8_t *chunk_data = train_buf;
                    size_t chunk_len = train_len;
                    uint32_t chunk_basin = 0u;
                    if (cur_active && csl_n > 0u) {
                        uint32_t basin = 0u;
                        double btemp = 0.0;
                        if (wubu_curriculum_select_basin(&ceng, &basin, &btemp) != 0)
                            basin = basin_cursor % csl_n;
                        if (!csl[basin].admitted) {
                            for (uint32_t k = 0u; k < csl_n; k++) {
                                uint32_t probe_b = (basin + k + 1u) % csl_n;
                                if (csl[probe_b].admitted) { basin = probe_b; break; }
                            }
                        }
                        basin_cursor++;
                        chunk_basin = basin;
                        if (csl[basin].admitted && csl[basin].len > 0u) {
                            chunk_data = train_buf + csl[basin].start;
                            chunk_len = csl[basin].len;
                        }
                    }

                    WuBuTrainConfig ctc = tc;
                    ctc.steps = chunk;
                    WuBuTrainStats cst;
                    memset(&cst, 0, sizeof(cst));
                    rc = wubu_train(&m, chunk_data, chunk_len, val_buf, val_len,
                                    &ctc, &cst);
                    if (rc != 0) break;
                    total_steps += cst.steps_done;
                    total_tokens += cst.total_tokens;
                    total_elapsed += cst.elapsed_sec;
                    remaining -= chunk;
                    if (one_loop) one_loop_done += (uint64_t)chunk;
                    if (cst.max_ball_norm2 > max_bn2_all)
                        max_bn2_all = cst.max_ball_norm2;
                    st = cst;

                    double progress = (steps > 0)
                        ? ((double)total_steps / (double)steps) : 1.0;
                    if (cur_active) {
                        wubu_curriculum_set_progress(&ceng, progress);
                        wubu_curriculum_observe(&ceng, chunk_basin,
                                                cst.final_train_loss,
                                                cst.last_grad_norm,
                                                cst.total_tokens);
                    }
                    if (riem_ready &&
                        wubu_main_riem_step(&rstate, &m, cst.max_ball_norm2,
                                            lr, riem_kp, riem_ki,
                                            riem_kd) == 0) {
                        double cvals[WUBU_MODEL_MAX_LAYERS];
                        double cmean = 0.0;
                        for (uint32_t l = 0; l < rstate.dim; l++) {
                            cvals[l] = wubu_layer_curvature(&m, l);
                            cmean += cvals[l];
                        }
                        cmean /= (double)rstate.dim;
                        double bn2 = cst.max_ball_norm2;
                        if (!(bn2 > 0.0) || !isfinite(bn2) || bn2 >= 1.0)
                            bn2 = 1.0 / (1.0 + cmean);
                        double x_obs = sqrt(bn2 / cmean);
                        double zero_g = 0.0;
                        WuBuRiemTelemetry rtel;
                        memset(&rtel, 0, sizeof(rtel));
                        if (wubu_riem_telemetry(cmean, &x_obs, &zero_g, 1u,
                                                &rtel) == 0) {
                            printf("[WuBu riemann-opt] step=%llu progress=%.3f "
                                   "chi=%.4f conformal=%.4f slack=%.4f updates=%llu\n",
                                   (unsigned long long)m.step, progress, rtel.chi,
                                   rtel.conformal, rtel.boundary_slack,
                                   (unsigned long long)rstate.updates);
                            fflush(stdout);
                        }
                    }
                }
                m.cfg.n_loops = base_loops;
                if (cur_active) {
                    printf("[WuBu curriculum] final step=%llu basins=%u "
                           "docs_admitted=%llu docs_rejected=%llu tokens=%llu "
                           "state_hash=%016llx\n",
                           (unsigned long long)ceng.step, csl_n,
                           (unsigned long long)ceng.docs_admitted,
                           (unsigned long long)ceng.docs_rejected,
                           (unsigned long long)ceng.tokens_seen,
                           (unsigned long long)wubu_curriculum_state_hash(&ceng));
                    fflush(stdout);
                    wubu_curriculum_destroy(&ceng);
                }
                wubu_main_riem_free(&rstate);
                if (elr_active) {
                    printf("[WuBu elr] completed one_loop_steps=%llu/%d full_loop_steps=%llu\n",
                           (unsigned long long)one_loop_done, steps,
                           (unsigned long long)(total_steps - one_loop_done));
                    fflush(stdout);
                }
                st.max_ball_norm2 = max_bn2_all;
                printf("[WuBu runtime-core] steps=%llu max_bn2=%.5f "
                       "best_val_bpc=%.4f final_val_bpc=%.4f\n",
                       (unsigned long long)total_steps, max_bn2_all,
                       st.best_val_bpc, st.final_val_bpc);
                fflush(stdout);
                st.steps_done = total_steps;
                st.total_tokens = total_tokens;
                st.elapsed_sec = total_elapsed;
                st.tok_per_sec = (total_elapsed > 1e-6)
                               ? ((double)total_tokens / total_elapsed) : 0.0;
            } else {
                WuBuPhysicsTracker tracker;
                wubu_physics_tracker_init(&tracker);
                WuBuScaleSummary summary;
                memset(&summary, 0, sizeof(summary));
                summary.params_start = m.n_params;
                WuBuScaleEvent *events = NULL;
                size_t n_events = 0u, cap_events = 0u;
                int remaining = steps;
                uint64_t total_steps = 0u, total_tokens = 0u;
                double total_elapsed = 0.0;
                bool precheck_pending =
                    scale_apply_first &&
                    (scale_cfg.mode == WUBU_SCALE_MODE_GROW ||
                     scale_cfg.mode == WUBU_SCALE_MODE_SHRINK);
                while (remaining > 0 && rc == 0) {
                    bool precheck = precheck_pending;
                    int chunk = (int)scale_cfg.check_every;
                    if (chunk <= 0) chunk = 50;
                    if (precheck) chunk = 0;
                    if (chunk > remaining) chunk = remaining;
                    tc.steps = chunk;
                    WuBuTrainStats cst;
                    memset(&cst, 0, sizeof(cst));
                    if (chunk > 0) {
                        rc = wubu_train(&m, train_buf, train_len, val_buf, val_len, &tc, &cst);
                        if (rc != 0) break;
                    }
                    total_steps += cst.steps_done;
                    total_tokens += cst.total_tokens;
                    total_elapsed += cst.elapsed_sec;
                    summary.flops_total += (double)cst.total_tokens *
                                           wubu_scale_estimate_flops_per_token(&m.cfg);
                    remaining -= chunk;
                    if (!precheck) st = cst;

                    const uint8_t *probe = (val_buf && val_len > (size_t)m.cfg.ctx_len + 1u)
                                         ? val_buf : train_buf;
                    size_t probe_len = (val_buf && val_len > (size_t)m.cfg.ctx_len + 1u)
                                     ? val_len : train_len;
                    WuBuPhysicsTelemetry tel;
                    memset(&tel, 0, sizeof(tel));
                    if (wubu_physics_telemetry(&m, probe, probe_len, 256u, 64u, &tracker, &tel) == 0) {
                        if (summary.bpc_start == 0.0 && isfinite(tel.bpc))
                            summary.bpc_start = tel.bpc;
                        if (isfinite(tel.bpc)) summary.bpc_final = tel.bpc;
                        if (tel.max_bn2 > summary.max_bn2) summary.max_bn2 = tel.max_bn2;
                        WuBuScaleDecision dec = wubu_scale_decide(&m, &scale_cfg, &tel);
                        WuBuScaleDecision eff = dec;
                        size_t params_before = m.n_params;
                        double max_logit_delta = 0.0;
                        double bpc_before = tel.bpc;
                        double bpc_after = tel.bpc;
                        if (dec.kind != WUBU_SCALE_HOLD) {
                            WuBuModel before_snap;
                            bool have_snap = wubu_model_snapshot_alloc(&before_snap, &m) == 0;
                            double bn2_before = tel.max_bn2;
                            if (wubu_scale_eval_bpc(&m, probe, probe_len, &bpc_before,
                                                    &bn2_before) != 0)
                                bpc_before = tel.bpc;
                            (void)wubu_scale_apply(&m, &dec, &scale_cfg, probe, probe_len, &eff);
                            if (have_snap) {
                                size_t n_probe = (probe_len < (size_t)m.cfg.ctx_len)
                                               ? probe_len : (size_t)m.cfg.ctx_len;
                                if (n_probe > 0u)
                                    (void)wubu_scale_logits_delta(&before_snap, &m, probe,
                                                                  n_probe, &max_logit_delta);
                                wubu_model_snapshot_free(&before_snap);
                            }
                            double bn2_after = tel.max_bn2;
                            (void)wubu_scale_eval_bpc(&m, probe, probe_len, &bpc_after, &bn2_after);
                            if (isfinite(bn2_after) && bn2_after > summary.max_bn2)
                                summary.max_bn2 = bn2_after;
                            if ((eff.kind == WUBU_SCALE_GROW_BALL ||
                                 eff.kind == WUBU_SCALE_GROW_FFN) &&
                                max_logit_delta > summary.max_logit_delta)
                                summary.max_logit_delta = max_logit_delta;
                            if (n_events == cap_events) {
                                size_t ncap = (cap_events == 0u) ? 8u : cap_events * 2u;
                                WuBuScaleEvent *grown =
                                    (WuBuScaleEvent *)realloc(events, ncap * sizeof(*events));
                                if (grown) { events = grown; cap_events = ncap; }
                            }
                            bool rolled_back = (strstr(eff.reason, "rollback") != NULL);
                            if (rolled_back) summary.rollback_events++;
                            if (n_events < cap_events) {
                                WuBuScaleEvent *ev = &events[n_events++];
                                memset(ev, 0, sizeof(*ev));
                                ev->step = m.step;
                                wubu_scale_decision_name(eff.kind, ev->kind, sizeof(ev->kind));
                                ev->params_before = params_before;
                                ev->params_after = m.n_params;
                                ev->max_logit_delta = max_logit_delta;
                                ev->bpc_before = bpc_before;
                                ev->bpc_after = bpc_after;
                                ev->max_bn2 = tel.max_bn2;
                                ev->effective_rank_fraction = tel.effective_rank_fraction;
                                ev->null_space_ratio = tel.null_space_ratio;
                                ev->fisher_rao_trace = tel.fisher_rao_trace;
                                ev->entropy = tel.entropy;
                                ev->loops = m.cfg.n_loops ? m.cfg.n_loops : 1u;
                                snprintf(ev->reason, sizeof(ev->reason), "%s", eff.reason);
                            }
                            if (!rolled_back) {
                                if (eff.kind == WUBU_SCALE_GROW_LOOP ||
                                    eff.kind == WUBU_SCALE_GROW_FFN ||
                                    eff.kind == WUBU_SCALE_GROW_BALL)
                                    summary.grow_events++;
                                else if (eff.kind == WUBU_SCALE_SHRINK_LOOP ||
                                         eff.kind == WUBU_SCALE_SHRINK_FFN ||
                                         eff.kind == WUBU_SCALE_SHRINK_BALL)
                                    summary.shrink_events++;
                            }
                        } else {
                            summary.hold_events++;
                        }
                        char kind[32];
                        wubu_scale_decision_name(eff.kind, kind, sizeof(kind));
                        printf("[WuBu physics-scale] step=%llu mode=%s kind=%s params=%zu->%zu "
                               "eff_rank=%.4f null=%.4f fisher=%.3e bn2=%.4f cvel=%.3e "
                               "bpc=%.4f slope=%.3e loops=%u floor=%.3f "
                               "max_logit_delta=%.3e | %s\n",
                               (unsigned long long)m.step, physics_scale_mode, kind,
                               params_before, m.n_params,
                               tel.effective_rank_fraction, tel.null_space_ratio,
                               tel.fisher_rao_trace, tel.max_bn2, tel.curvature_velocity,
                               tel.bpc, tel.bpc_slope,
                               m.cfg.n_loops ? m.cfg.n_loops : 1u,
                               scale_cfg.energy_floor, max_logit_delta, eff.reason);
                        fflush(stdout);
                    }
                    if (precheck) {
                        precheck_pending = false;
                        scale_cfg.mode = WUBU_SCALE_MODE_OFF;
                    }
                }
                summary.params_final = m.n_params;
                summary.tokens = total_tokens;
                summary.flops_per_token = wubu_scale_estimate_flops_per_token(&m.cfg);
                summary.peak_rss_bytes = wubu_process_peak_rss_bytes();
                if (scale_json_path && scale_json_path[0]) {
                    int jrc = wubu_scale_write_json(scale_json_path, physics_scale_mode,
                                                    &summary, events, n_events);
                    if (jrc == 0) {
                        printf("[WuBu physics-scale-json] path=%s params=%zu->%zu "
                               "flops=%.3e flops_per_token=%.1f peak_rss_bytes=%zu "
                               "max_bn2=%.4f max_logit_delta=%.3e events=%zu\n",
                               scale_json_path, summary.params_start, summary.params_final,
                               summary.flops_total, summary.flops_per_token,
                               summary.peak_rss_bytes, summary.max_bn2,
                               summary.max_logit_delta, n_events);
                    } else {
                        fprintf(stderr, "WARNING: --scale-json write failed rc=%d path=%s\n",
                                jrc, scale_json_path);
                    }
                    fflush(stdout);
                }
                free(events);
                if (rc == 0 && save_path && save_path[0]) {
                    if (wubu_save(&m, save_path, save_opt) != 0) {
                        fprintf(stderr, "ERROR: failed to save %s after physics-scale\n", save_path);
                        rc = 1;
                    }
                }
                st.steps_done = total_steps;
                st.total_tokens = total_tokens;
                st.elapsed_sec = total_elapsed;
                st.tok_per_sec = (total_elapsed > 1e-6)
                               ? ((double)total_tokens / total_elapsed) : 0.0;
            }
            free(train_buf);
        }

        if (ball_lora_active) {
            const char *lp = ball_lora_save;
            char default_lp[512];
            if (!lp && save_path && save_path[0]) {
                snprintf(default_lp, sizeof(default_lp), "%s.lora", save_path);
                lp = default_lp;
            }
            if (lp) {
                if (wubu_ball_lora_save(&ball_lora, lp) == 0)
                    printf("[WuBu ball-lora] saved %s (%zu params)\n", lp,
                           wubu_ball_lora_params(&ball_lora));
            }
            wubu_ball_lora_free(&ball_lora);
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
            if (wubu_attn_entropy_floor_eff(&m.cfg) > 0.0) {
                printf("  attn_entropy_floor=%.4f weight=%.4f collapse_rows=%llu\n",
                       wubu_attn_entropy_floor_eff(&m.cfg),
                       (double)m.cfg.attn_entropy_weight,
                       (unsigned long long)st.attn_collapse_rows);
            }
            if (st.sphere_steps > 0u) {
                printf("  sphere_layers=%u steps=%llu final_loss=%.8f max_bn2=%.6f per_layer=[",
                       (unsigned)WUBU_MAX_SHELLS,
                       (unsigned long long)st.sphere_steps,
                       st.sphere_final_loss, st.sphere_max_bn2);
                for (uint32_t l = 0u; l < WUBU_MAX_SHELLS; ++l) {
                    printf("%s%.8f", l ? "," : "", st.sphere_layer_loss[l]);
                }
                printf("]\n");
            }
            printf("  saved checkpoint (atomic): %s\n", save_path);
        }
        if (rc == 0) {
            char hebb_default_path[512], ledger_default_path[512];
            const char *hebb_path = continual_hebb_path;
            const char *ledger_path = continual_ledger_path;
            if (!hebb_path && save_path && save_path[0]) {
                snprintf(hebb_default_path, sizeof(hebb_default_path), "%s.hebb", save_path);
                hebb_path = hebb_default_path;
            }
            if (!ledger_path && save_path && save_path[0]) {
                snprintf(ledger_default_path, sizeof(ledger_default_path),
                         "%s.hebb.ledger", save_path);
                ledger_path = ledger_default_path;
            }
            if (train_path && train_path[0] && hebb_path && hebb_path[0]) {
                int hebb_rc = wubu_live_hebb_commit(&m, train_path, hebb_path, ledger_path);
                if (hebb_rc != 0) {
                    fprintf(stderr, "[WuBu live-hebb] ERROR: Hebbian ledger commit failed rc=%d\n",
                            hebb_rc);
                    if (rc == 0) rc = 1;
                }
            }
        }
        if (rc == 0 && (hyper_rl || !hyper_rl_off)) {
            int hrc = wubu_run_hyper_rl_model_stage(&m, hyper_rl_steps, hyper_rl_group,
                                                    hyper_rl_lr, hyper_rl_heldout,
                                                    hyper_rl_curriculum, hyper_rl_tasks,
                                                    hyper_rl_kl_beta, hyper_rl_temperature,
                                                    save_path, save_explicit, save_opt);
            if (hrc != 0) rc = 1;
        }
        if (rc == 0 && shard_bytes > 0 && save_path && save_path[0] &&
            access(save_path, F_OK) == 0) {
            char shard_dir_save[2048];
            char shard_manifest_save[2048];
            snprintf(shard_dir_save, sizeof(shard_dir_save), "%s.shards", save_path);
            snprintf(shard_manifest_save, sizeof(shard_manifest_save),
                     "%s.shards.json", save_path);
            if (mkdir(shard_dir_save, 0755) != 0 && errno != EEXIST) {
                fprintf(stderr, "ERROR: cannot create shard dir %s\n", shard_dir_save);
                rc = 1;
            } else if (wubu_run_ckpt_shard_split(save_path, shard_dir_save,
                                                 shard_manifest_save,
                                                 shard_bytes) != 0) {
                rc = 1;
            }
        }
        if (teacher_loaded) wubu_free(&teacher_model);
        wubu_free(&m);
        free(val_buf);
        return rc;
    }

    if (graft_mother_seed_path) {
        WuBuMotherSeedLiveCfg gcfg;
        wubu_mother_seed_live_default_cfg(&gcfg);
        gcfg.shard_path = graft_mother_seed_path;
        gcfg.ball_path = graft_teacher_balls_path;
        gcfg.train_path = train_path;
        gcfg.val_path = val_path;
        gcfg.warm_start_path = load_path;
        gcfg.save_path = save_path;
        if (graft_block_rows > 0u) gcfg.block_rows = graft_block_rows;
        if (graft_max_rows > 0u) gcfg.max_rows = graft_max_rows;
        if (graft_steps > 0) gcfg.steps = (size_t)graft_steps;
        if (graft_batch > 0) gcfg.batch_size = (uint32_t)graft_batch;
        if (graft_lr > 0.0) { gcfg.lr_max = graft_lr; gcfg.lr_min = graft_lr * 0.1; }
        if (graft_bn2_max > 0.0) gcfg.bn2_max = graft_bn2_max;
        if (graft_min_bpc_drop >= 0.0) gcfg.min_bpc_drop = graft_min_bpc_drop;
        if (graft_alpha >= 0.0) gcfg.graft_alpha = graft_alpha;
        gcfg.seed = seed;
        if (d_model_cli > 0)  gcfg.d_model  = (uint32_t)d_model_cli;
        if (n_layers_cli > 0) gcfg.n_layers = (uint32_t)n_layers_cli;
        if (n_heads_cli > 0)  gcfg.n_heads  = (uint32_t)n_heads_cli;

        WuBuMotherSeedLiveReport grep;
        memset(&grep, 0, sizeof(grep));
        int grc = wubu_mother_seed_live_run(&gcfg, &grep);
        printf("[WuBu mother-seed live] blocks=%llu rows_grafted=%llu pool_rows=%llu "
               "spectral=%.4f cos_corr_min=%.4f max_bn2=%.4f interior_ok=%d "
               "control_bpc=%.4f absorbed_bpc=%.4f grafted_bpc=%.4f bpc_drop=%.4f "
               "bpc_drop_ok=%d warm_started=%d rolled_back=%d reload_exact=%d status=%d\n",
               (unsigned long long)grep.blocks_streamed,
               (unsigned long long)grep.rows_grafted,
               (unsigned long long)grep.pool_rows_grafted,
               grep.spectral_energy, grep.cosine_corr_min, grep.max_bn2,
               grep.interior_ok ? 1 : 0,
               grep.control_bpc, grep.absorbed_bpc, grep.grafted_bpc,
               grep.bpc_drop, grep.bpc_drop_ok ? 1 : 0,
               grep.warm_started ? 1 : 0,
               grep.rolled_back ? 1 : 0,
               grep.reload_exact ? 1 : 0, grep.status);
        return (grc == 0) ? 0 : 1;
    }

    if (absorb_mother_seed_path) {
        WuBuConfig cfg = wubu_preset(scale);
        if (d_model_cli > 0)  cfg.d_model  = (uint32_t)d_model_cli;
        if (n_layers_cli > 0) cfg.n_layers = (uint32_t)n_layers_cli;
        if (n_heads_cli > 0)  cfg.n_heads  = (uint32_t)n_heads_cli;
        if (has_fastpath_cli) cfg.fastpath = fastpath_cli;
        if (cfg.n_heads == 0u || (cfg.d_model % cfg.n_heads) != 0u) {
            fprintf(stderr, "ERROR: d_model (%u) must be divisible by n_heads (%u)\n",
                    cfg.d_model, cfg.n_heads);
            return 1;
        }
        WuBuModel m;
        if (load_path) {
            if (wubu_load(&m, load_path) != 0) {
                fprintf(stderr, "ERROR: failed to load %s\n", load_path);
                return 1;
            }
            if (has_fastpath_cli) m.cfg.fastpath = fastpath_cli;
        } else if (wubu_init(&m, &cfg, seed) != 0) {
            fprintf(stderr, "ERROR: model init failed for --absorb-mother-seed\n");
            return 1;
        }
        WuBuShard shard;
        if (wubu_shard_load_header(absorb_mother_seed_path, &shard) != 0) {
            fprintf(stderr, "ERROR: failed to parse safetensors header %s\n",
                    absorb_mother_seed_path);
            wubu_free(&m);
            return 1;
        }
        WuBuMotherSeedCfg mcfg;
        wubu_mother_seed_default_cfg(&mcfg);
        mcfg.seed = (uint32_t)(seed & 0xFFFFFFFFu);
        uint32_t row_off = absorb_row_offset;
        size_t n_absorbed = 0u;
        uint64_t t_rows = 0u;
        double energy_sum = 0.0, corr_min = 1.0, max_bn2 = 0.0;
        for (size_t i = 0u; i < shard.count && row_off < m.cfg.vocab_size; i++) {
            const WuBuShardTensorInfo *ti = &shard.tensors[i];
            if (ti->rank != 2u && ti->rank != 1u) continue;
            mcfg.target_row_offset = row_off;
            WuBuMotherSeedReport rep;
            if (wubu_plato_absorb_mother_seed_slice(&m, absorb_mother_seed_path, &shard,
                                                    ti, 0u, 0u, &mcfg, &rep) != 0) {
                continue;
            }
            row_off += (uint32_t)rep.rows_written;
            n_absorbed++;
            t_rows += rep.rows_written;
            energy_sum += rep.spectral_energy;
            if (rep.cosine_corr < corr_min) corr_min = rep.cosine_corr;
            if (rep.max_bn2 > max_bn2) max_bn2 = rep.max_bn2;
            printf("[WuBu mother-seed] tensor=%s rows=%llu dim=%u->%u spectral=%.4f cos_corr=%.4f max_bn2=%.4f\n",
                   ti->name, (unsigned long long)rep.rows_written,
                   rep.dim_in, rep.dim_out, rep.spectral_energy,
                   rep.cosine_corr, rep.max_bn2);
        }
        wubu_shard_free(&shard);
        if (n_absorbed == 0u) {
            fprintf(stderr, "ERROR: no absorbable tensors in %s\n", absorb_mother_seed_path);
            wubu_free(&m);
            return 1;
        }
        printf("[WuBu mother-seed] absorbed=%zu rows=%llu repo=%s license=%s "
               "spectral_energy=%.4f cos_corr_min=%.4f max_bn2=%.4f\n",
               n_absorbed, (unsigned long long)t_rows, m.mother_seed_repo,
               m.mother_seed_license, energy_sum / (double)n_absorbed,
               corr_min, max_bn2);
        if (wubu_save(&m, save_path, save_opt) == 0) {
            printf("[WuBu mother-seed] saved %s\n", save_path);
        } else {
            fprintf(stderr, "ERROR: failed to save %s\n", save_path);
            wubu_free(&m);
            return 1;
        }
        wubu_free(&m);
        return 0;
    }

    if (plato_key_selftest) {
        return wubu_plato_key_selftest();
    }
    if (nest_self_test) {
        return wubu_nest_merge_selftest();
    }
    if (nest_into_path) {
        return run_nest_merge_mode(nest_into_path, nest_from_paths, nest_from_count,
                                   nest_anchors_path, save_path, save_opt,
                                   nest_match_cka, nest_max_anchors,
                                   nest_dry_run, seed, nest_wake_scale,
                                   nest_allow_partial_attn, nest_shell_merge_order,
                                   nest_quat_interp);
    }

    if (aether_sync_cli)     return run_aether_sync_mode(seed);
    if (fastgemm_cli)        return run_fastgemm_mode(seed);
    if (flex_train_cli)      return run_flex_train_mode(seed);
    if (omni_world_cli)      return run_omni_world_mode(seed);
    if (omni_reason_cli)     return run_omni_reason_mode(seed);
    if (omni_systems_cli)    return run_omni_systems_mode(seed);
    if (omni_unify_cli)      return run_omni_unify_mode(seed);
    if (kvfs_pager_ckpt && !train_path && !stream_stdin && !eval_path && !load_path) {
        return wubu_run_kvfs_pager_ckpt(kvfs_pager_ckpt, kvfs_page_tokens,
                                        kvfs_ram_pages, kvfs_pager_quant);
    }

    if (kvfs_pager_bench && !train_path && !stream_stdin && !eval_path && !load_path) {
        return wubu_run_kvfs_pager_bench(kvfs_bench_tokens, kvfs_bench_needles,
                                         kvfs_bench_topk, kvfs_page_tokens,
                                         kvfs_ram_pages, kvfs_pager_quant,
                                         kvfs_dir, seed);
    }

    if (kv_recall_bench && !train_path && !stream_stdin && !eval_path && !load_path) {
        WuBuKvRecallCfg rcfg;
        wubu_kv_recall_default_config(&rcfg, 16u);
        if (kvfs_dir && kvfs_dir[0]) {
            snprintf(rcfg.dir_path, sizeof(rcfg.dir_path), "%s", kvfs_dir);
        } else {
            snprintf(rcfg.dir_path, sizeof(rcfg.dir_path),
                     "/tmp/wubu_kv_recall_bench_%ld", (long)getpid());
        }
        rcfg.page_tokens      = kv_recall_page_tokens;
        rcfg.ram_page_budget  = kvfs_ram_pages;
        rcfg.quant_mode       = kv_recall_quant;
        rcfg.probe_bytes      = kv_recall_probe_bytes;
        rcfg.needles          = kv_recall_needles;
        rcfg.depth_buckets    = kv_recall_depth_buckets;
        rcfg.window_tokens    = kv_recall_window_tokens;
        rcfg.topk_pages       = kv_recall_topk_pages;
        rcfg.n_heads          = kv_recall_n_heads;
        rcfg.retrieval_heads  = kv_recall_retrieval_heads;
        if (kv_recall_salient_pages >= 0)
            rcfg.salient_pages = (uint32_t)kv_recall_salient_pages;
        if (kv_recall_salient_tokens >= 0)
            rcfg.salient_tokens = (uint32_t)kv_recall_salient_tokens;
        if (kv_recall_salience_floor > 0.0)
            rcfg.salience_floor = kv_recall_salience_floor;
        if (kv_recall_rope_base > 0.0)
            rcfg.rope_base = kv_recall_rope_base;
        if (kv_recall_ntk_scale > 0.0)
            rcfg.ntk_scale = kv_recall_ntk_scale;
        if (kv_recall_yarn_scale > 0.0)
            rcfg.yarn_scale = kv_recall_yarn_scale;
        if (kv_recall_yarn_orig_ctx >= 0)
            rcfg.yarn_orig_ctx = (uint32_t)kv_recall_yarn_orig_ctx;
        if (kv_recall_pos_phase_weight > 0.0)
            rcfg.pos_phase_weight = kv_recall_pos_phase_weight;
        rcfg.seed             = (uint64_t)seed;
        return wubu_run_kv_recall_bench(&rcfg);
    }

    if (kv_fs_dir && !train_path && !stream_stdin && !eval_path && !eval_lp_path &&
        !load_path && eval_needle_len == 0u) {
        WuBuKVFSConfig kcfg;
        wubu_kvfs_default_config(&kcfg, 1u, 16u);
        snprintf(kcfg.dir_path, sizeof(kcfg.dir_path), "%s", kv_fs_dir);
        kcfg.max_ctx = kv_fs_tokens;
        kcfg.page_tokens = kvfs_page_tokens;
        kcfg.ram_page_budget = kvfs_ram_pages;
        WuBuKVFSExactNeedleReport rep;
        if (wubu_kvfs_exact_needle_bench(&kcfg, kv_fs_tokens, kv_fs_needles,
                                         kv_fs_topk, &rep) != 0) {
            fprintf(stderr, "ERROR: wubu_kvfs_exact_needle_bench failed\n");
            return 1;
        }
        printf("[WuBu KVFS-EXACT] haystack=%u pages=%u needles=%u top1_hits=%u topk_hits=%u "
               "needle_recall=%.4f (%zu/%zu) payload_exact=%d evict=%llu disk_reads=%llu "
               "crc_ok=%d mmap=%d %.2fs\n",
               rep.haystack_tokens, rep.pages_written, rep.n_needles,
               rep.top1_hits, rep.topk_hits, rep.exact_recall,
               rep.needle_tokens_recalled, rep.needle_tokens_total,
               rep.payload_exact ? 1 : 0, (unsigned long long)rep.evictions,
               (unsigned long long)rep.disk_reads, rep.crc_all_valid ? 1 : 0,
               rep.mmap_used ? 1 : 0, rep.elapsed_sec);
        return (rep.payload_exact && rep.topk_hits == rep.n_needles &&
                rep.crc_all_valid) ? 0 : 1;
    }

    if (hyper_rl && !train_path && !stream_stdin && !eval_path && !load_path) {
        WuBuConfig h_cfg = wubu_preset(scale);
        if (euclid_mode) h_cfg.euclidean_mode = 1u;
        WuBuModel hm;
        if (wubu_init(&hm, &h_cfg, seed) != 0) {
            fprintf(stderr, "ERROR: model init failed for --hyper-rl\n");
            return 1;
        }
        int hrc = wubu_run_hyper_rl_model_stage(&hm, hyper_rl_steps, hyper_rl_group,
                                                hyper_rl_lr, hyper_rl_heldout,
                                                hyper_rl_curriculum, hyper_rl_tasks,
                                                hyper_rl_kl_beta, hyper_rl_temperature,
                                                save_path, save_explicit, save_opt);
        wubu_free(&hm);
        return hrc;
    }
    if (continual_train && !interactive && !live_mode && !infer_mode) {
        int stdin_uses = 0;
        if (continual_payload_path && strcmp(continual_payload_path, "-") == 0) stdin_uses++;
        if (continual_response_path && strcmp(continual_response_path, "-") == 0) stdin_uses++;
        if (continual_canary_path && strcmp(continual_canary_path, "-") == 0) stdin_uses++;
        if (continual_locality_canary_path &&
            strcmp(continual_locality_canary_path, "-") == 0) stdin_uses++;
        if (stdin_uses > 1) {
            fprintf(stderr, "ERROR: at most one of --continual-payload/--continual-response/"
                            "--continual-canary/--continual-locality-canary may read stdin\n");
            return 1;
        }
        WuBuModel cm;
        memset(&cm, 0, sizeof(cm));
        if (load_path) {
            if (load_model_with_attn(&cm, load_path, &ao) != 0) {
                fprintf(stderr, "ERROR: cannot load checkpoint %s for --continual-train\n", load_path);
                return 1;
            }
        } else {
            WuBuConfig mcfg = wubu_preset(scale);
            if (euclid_mode) mcfg.euclidean_mode = 1u;
            if (wubu_init(&cm, &mcfg, seed) != 0) {
                fprintf(stderr, "ERROR: model init failed for --continual-train\n");
                return 1;
            }
        }
        WuBuContinualCfg ccfg;
        wubu_continual_train_default_cfg(&ccfg);
        continual_apply_hebb_cli(&ccfg, continual_hebb, continual_hebb_path,
                                 continual_hebb_lr, continual_hebb_decay,
                                 continual_hebb_gate, continual_hebb_radius,
                                 continual_hebb_nfeat, continual_hebb_gain);
        continual_apply_scale_cfg(&ccfg, &scale_cfg, physics_scale_set);
        if (continual_steps > 0u) ccfg.adapt_steps = continual_steps;
        continual_apply_update_cli(&ccfg, continual_update_mode,
                                   continual_icl_threshold_set,
                                   continual_icl_threshold,
                                   continual_sdft_tokens, continual_sdft_temp,
                                   continual_sdft_seed, continual_isdft_rho);
        WuBuContinualSession sess;
        wubu_continual_session_init(&sess);
        if (continual_ledger_path &&
            wubu_continual_session_set_ledger(&sess, continual_ledger_path) != 0) {
            fprintf(stderr, "ERROR: cannot use continual ledger %s\n",
                    continual_ledger_path);
            return 1;
        }

        uint8_t *payload_buf = NULL;
        uint8_t *response_buf = NULL;
        uint8_t *canary_owned = NULL;
        uint8_t *locality_owned = NULL;
        const uint8_t *canary = NULL;
        size_t canary_len = 0u;
        const uint8_t *locality = NULL;
        size_t locality_len = 0u;
        const char *payload = k_continual_default_payload;
        size_t payload_len = strlen(k_continual_default_payload);
        const char *response = k_continual_default_response;
        size_t response_len = strlen(k_continual_default_response);

        if (continual_payload_path) {
            size_t n = 0u;
            payload_buf = read_path_bytes(continual_payload_path, &n);
            if (!payload_buf) {
                fprintf(stderr, "ERROR: cannot read continual payload %s\n",
                        continual_payload_path);
                wubu_free(&cm);
                return 1;
            }
            payload = (const char *)payload_buf;
            payload_len = n;
            response = "";
            response_len = 0u;
        }
        if (continual_response_path) {
            size_t n = 0u;
            response_buf = read_path_bytes(continual_response_path, &n);
            if (!response_buf) {
                fprintf(stderr, "ERROR: cannot read continual response %s\n",
                        continual_response_path);
                free(payload_buf);
                wubu_free(&cm);
                return 1;
            }
            response = (const char *)response_buf;
            response_len = n;
        }
        if (continual_canary_prepare(continual_canary_path, &canary_owned,
                                     &canary, &canary_len) != 0) {
            fprintf(stderr, "ERROR: cannot read continual canary %s\n",
                    continual_canary_path ? continual_canary_path : "");
            free(payload_buf);
            free(response_buf);
            wubu_free(&cm);
            return 1;
        }
        if (continual_locality_canary_prepare(continual_locality_canary_path,
                                              &locality_owned,
                                              &locality, &locality_len) != 0) {
            fprintf(stderr, "ERROR: cannot read continual locality canary %s\n",
                    continual_locality_canary_path ? continual_locality_canary_path : "");
            free(payload_buf);
            free(response_buf);
            free(canary_owned);
            wubu_free(&cm);
            return 1;
        }

        /* A caller-supplied interaction must supply an explicit verified
         * reward; without one the admission gate rejects it fail-closed.
         * The built-in fixture keeps its verified reward. */
        bool supplied = (continual_payload_path != NULL ||
                         continual_response_path != NULL);
        WuBuContinualInteraction inter;
        memset(&inter, 0, sizeof(inter));
        inter.payload = payload;
        inter.payload_len = payload_len;
        inter.response = response;
        inter.response_len = response_len;
        inter.reward = continual_reward_set ? continual_reward : 1.0;
        inter.reward_verified = continual_reward_set || !supplied;
        inter.interaction_id = 1u;
        WuBuContinualResult res;
        memset(&res, 0, sizeof(res));
        int crc = wubu_continual_interact(&cm, &ccfg, &inter,
                                          canary, canary_len,
                                          locality, locality_len,
                                          &sess, &res);
        if (crc != WUBU_CONTINUAL_TRAIN_OK) {
            fprintf(stderr, "ERROR: continual training failed (rc=%d)\n", crc);
            free(payload_buf);
            free(response_buf);
            free(canary_owned);
            free(locality_owned);
            wubu_free(&cm);
            return 1;
        }
        print_continual_result("continual-train", &res);
        if (continual_report) {
            if (wubu_continual_write_report(continual_report, &sess, &res) == 0)
                printf("  wrote continual report: %s\n", continual_report);
            else
                fprintf(stderr, "ERROR: cannot write continual report %s\n",
                        continual_report);
        }
        if (save_explicit && res.committed) {
            if (wubu_save(&cm, save_path, save_opt) != 0) {
                fprintf(stderr, "ERROR: cannot save checkpoint %s\n", save_path);
                free(payload_buf);
                free(response_buf);
                free(canary_owned);
                free(locality_owned);
                wubu_free(&cm);
                return 1;
            }
            printf("  saved checkpoint: %s\n", save_path);
        }
        free(payload_buf);
        free(response_buf);
        free(canary_owned);
        free(locality_owned);
        wubu_free(&cm);
        return 0;
    }

    if (rl_train || rl_eval_only) {
        WuBuModel m;
        memset(&m, 0, sizeof(m));
        if (load_path) {
            if (load_model_with_attn(&m, load_path, &ao) != 0) {
                fprintf(stderr, "ERROR: cannot load checkpoint %s for --rl-train\n", load_path);
                return 1;
            }
        } else {
            WuBuConfig mcfg = wubu_preset(scale);
            if (wubu_init(&m, &mcfg, seed) != 0) {
                fprintf(stderr, "ERROR: model init failed for --rl-train\n");
                return 1;
            }
        }

        WuBuLiveRlCfg rcfg;
        wubu_live_rl_default_cfg(&rcfg);
        if (rl_steps > 0u) rcfg.steps = rl_steps;
        if (rl_group_size > 0u) rcfg.group_size = rl_group_size;
        if (rl_epochs > 0u) rcfg.ppo_epochs = rl_epochs;
        if (rl_tasks > 0u) rcfg.suite.train_per_domain = rl_tasks;
        if (rl_heldout > 0u) rcfg.suite.heldout_per_domain = rl_heldout;
        if (rl_eval_every > 0u) rcfg.eval_every = rl_eval_every;
        if (rl_operand_max > 0u) rcfg.suite.operand_max = rl_operand_max;
        if (rl_max_digits > 0u) rcfg.suite.max_digits = rl_max_digits;
        if (rl_domain_mask > 0u) rcfg.domain_mask = rl_domain_mask;
        if (rl_seed > 0u) rcfg.seed = rl_seed;
        if (rl_seed > 0u) rcfg.suite.train_seed = rl_seed ^ 0x9E3779B97F4A7C15ull;
        if (rl_holdout_seed > 0u) rcfg.suite.heldout_seed = rl_holdout_seed;
        if (rl_lr > 0.0) rcfg.lr = rl_lr;
        if (rl_beta >= 0.0) rcfg.beta = rl_beta;
        if (rl_clip_eps >= 0.0) rcfg.clip_eps = rl_clip_eps;
        if (rl_dense_weight >= 0.0) rcfg.dense_weight = rl_dense_weight;
        if (rl_max_bn2 > 0.0) rcfg.max_bn2 = rl_max_bn2;
        if (rl_max_kl >= 0.0) rcfg.max_kl = rl_max_kl;
        if (rl_max_drop >= 0.0) rcfg.max_drop_pp = rl_max_drop;

        WuBuLiveRlStats rst;
        memset(&rst, 0, sizeof(rst));
        int rc = 0;
        if (rl_train) {
            rc = wubu_live_rl_train(&m, &rcfg, &rst);
            if (rc != WUBU_LIVE_RL_OK) {
                fprintf(stderr, "ERROR: live RL training failed (rc=%d)\n", rc);
            } else {
                printf("[WuBu LIVE-RL] steps=%u tasks=%u rollouts=%u rollbacks=%u "
                       "heldout %.4f->%.4f (math %.4f->%.4f code %.4f->%.4f os %.4f->%.4f) "
                       "loss=%.4f kl=%.4f max_kl=%.4f max_bn2=%.4f changed=%llu finite=%d\n",
                       rst.steps_done, rst.tasks_used, rst.rollouts, rst.rollbacks,
                       rst.heldout_overall_before, rst.heldout_overall_after,
                       rst.heldout_before[0], rst.heldout_after[0],
                       rst.heldout_before[1], rst.heldout_after[1],
                       rst.heldout_before[2], rst.heldout_after[2],
                       rst.mean_loss, rst.mean_kl, rst.max_kl, rst.max_bn2,
                       (unsigned long long)rst.params_changed, rst.finite);
            }
        } else {
            WuBuLiveRlSuite suite;
            memset(&suite, 0, sizeof(suite));
            if (wubu_live_rl_suite_build(&rcfg.suite, &suite) != WUBU_LIVE_RL_OK) {
                fprintf(stderr, "ERROR: cannot build held-out RL suite\n");
                wubu_free(&m);
                return 1;
            }
            WuBuLiveRlEval ev;
            rc = wubu_live_rl_evaluate(&m, suite.held, suite.n_held, &ev);
            if (rc == WUBU_LIVE_RL_OK) {
                printf("[WuBu LIVE-RL-EVAL] tasks=%zu exact=%zu overall=%.4f "
                       "math=%.4f code=%.4f os=%.4f finite=%d\n",
                       ev.n_tasks, ev.n_exact, ev.overall_accuracy,
                       ev.accuracy[WUBU_LIVE_RL_DOMAIN_MATH],
                       ev.accuracy[WUBU_LIVE_RL_DOMAIN_CODE],
                       ev.accuracy[WUBU_LIVE_RL_DOMAIN_OS], ev.finite);
            }
            wubu_live_rl_suite_free(&suite);
        }
        if (rl_report && rl_train && rc == WUBU_LIVE_RL_OK) {
            if (wubu_live_rl_write_report(rl_report, &rcfg, &rst) == 0)
                printf("  wrote RL report: %s\n", rl_report);
            else
                fprintf(stderr, "ERROR: cannot write RL report %s\n", rl_report);
        }
        if (rl_train && rc == WUBU_LIVE_RL_OK && save_explicit) {
            if (wubu_live_rl_save_checkpoint(&m, save_path, save_opt) == 0)
                printf("  saved checkpoint: %s\n", save_path);
            else
                fprintf(stderr, "ERROR: cannot save checkpoint %s\n", save_path);
        }
        wubu_free(&m);
        return rc == WUBU_LIVE_RL_OK ? 0 : 1;
    }

    if (rlvr_grpo && !train_path && !stream_stdin && !eval_path) {
        WuBuModel m;
        memset(&m, 0, sizeof(m));
        WuBuConfig cfg = wubu_preset(scale);
        if (has_fastpath_cli) cfg.fastpath = fastpath_cli;
        if (load_path) {
            if (load_model_with_attn(&m, load_path, &ao) != 0) {
                fprintf(stderr, "ERROR: cannot load checkpoint %s for --rlvr-grpo\n", load_path);
                return 1;
            }
            if (has_fastpath_cli) m.cfg.fastpath = fastpath_cli;
        } else if (wubu_init(&m, &cfg, seed) != 0) {
            fprintf(stderr, "ERROR: model init failed for --rlvr-grpo\n");
            return 1;
        }
        WuBuRlvrCfg rc_cfg;
        wubu_rlvr_default_cfg(&rc_cfg);
        rc_cfg.group_size = grpo_group_size;
        rc_cfg.beta = grpo_beta;
        rc_cfg.steps = grpo_steps;
        rc_cfg.tasks_per_step = grpo_tasks;
        rc_cfg.ppo_epochs = grpo_epochs;
        rc_cfg.lr = (grpo_lr > 0.0) ? grpo_lr : rc_cfg.lr;
        rc_cfg.seed = seed ? seed : rc_cfg.seed;
        WuBuRlvrStats st;
        int rc = wubu_rlvr_grpo_train(&m, &rc_cfg, &st);
        printf("[WuBu RLVR-GRPO] group=%u steps=%u tasks=%u epochs=%u beta=%.4f lr=%.4f "
               "reward_before=%.4f reward_after=%.4f lift=%.4f loss=%.4f kl=%.4f "
               "adv_abs=%.4f max_bn2=%.4f grad_norm=%.4f changed=%llu finite=%d\n",
               st.group_size, st.steps_done, st.tasks_used, grpo_epochs,
               rc_cfg.beta, rc_cfg.lr, st.reward_before, st.reward_after,
               st.reward_lift, st.mean_loss, st.mean_kl, st.mean_abs_advantage,
               st.max_bn2, st.last_grad_norm,
               (unsigned long long)st.params_changed, st.finite);
        if (rc == 0 && save_explicit) {
            if (wubu_save(&m, save_path, save_opt) == 0) {
                printf("  saved checkpoint: %s\n", save_path);
            }
        }
        wubu_free(&m);
        return rc == 0 ? 0 : 1;
    }

    if (eval_needle_len > 0u && !train_path && !eval_path && !load_path) {
        WuBuConfig ncfg = wubu_preset(scale);
        if (max_ctx_cli > 0u) ncfg.max_ctx = max_ctx_cli;
        if (has_fastpath_cli) ncfg.fastpath = fastpath_cli;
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

    if (audio_tokens_wav) {
        size_t flen = 0u;
        uint8_t *fb = read_entire_file(audio_tokens_wav, &flen);
        if (!fb) {
            fprintf(stderr, "ERROR: cannot read %s\n", audio_tokens_wav);
            return 1;
        }
        WuBuZephyrCfg zc;
        wubu_zephyr_default_cfg(&zc);
        zc.audio_bands = audio_bands_cli;
        zc.kodak_layout = kodak_layout_cli;
        for (uint32_t b = 0u; b < WUBU_BAND_COUNT; b++)
            zc.band_hi_hz[b] = band_edges_cli[b];
        WuBuOmniBridgeCfg bcfg;
        wubu_omni_bridge_default_cfg(&bcfg, 256u);
        bcfg.audio_bands = audio_bands_cli;
        bcfg.kodak_layout = kodak_layout_cli;
        uint32_t tokens[8192];
        WuBuOmniBridgeReport br;
        int n = wubu_omni_wav_to_tokens(&bcfg, &zc, fb, flen, 256u,
                                        tokens, 8192u, &br);
        free(fb);
        if (n <= 0) {
            fprintf(stderr, "ERROR: audio tokenization failed for %s\n",
                    audio_tokens_wav);
            return 1;
        }
        FILE *out = stdout;
        if (audio_tokens_out) {
            out = fopen(audio_tokens_out, "wb");
            if (!out) {
                fprintf(stderr, "ERROR: cannot write %s\n", audio_tokens_out);
                return 1;
            }
        }
        for (int i = 0; i < n; i++) fputc((int)(tokens[i] & 0xFFu), out);
        if (audio_tokens_out) fclose(out);
        fprintf(stderr, "[WuBu AudioTokens] n=%d band_tokens=%u snr=%.2f "
                "corr=%.6f audio_bands=%d kodak_layout=%d\n",
                n, br.n_band_tokens, br.zephyr_snr_db, br.zephyr_corr,
                (int)audio_bands_cli, (int)kodak_layout_cli);
        return 0;
    }

    if (zephyr_selftest) {
        WuBuZephyrCfg zc;
        wubu_zephyr_default_cfg(&zc);
        zc.audio_bands = audio_bands_cli;
        zc.kodak_layout = kodak_layout_cli;
        for (uint32_t b = 0u; b < WUBU_BAND_COUNT; b++)
            zc.band_hi_hz[b] = band_edges_cli[b];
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
        int ok = 1;
        for (int arm = 0; arm < 2; arm++) {
            WuBuZephyrCfg c = zc;
            c.kodak_layout = (arm == 1);
            size_t nw = 0u;
            WuBuZephyrHeader hdr;
            int rc_e = wubu_zephyr_encode_rgb(&c, ref, n_samp, tile);
            int rc_h = wubu_zephyr_read_header(tile, c.res, c.header_h, c.peak_bar_w, &hdr);
            int rc_d = wubu_zephyr_decode_rgb(&c, tile, rec, n_samp, &nw);
            double snr = wubu_zephyr_snr_db(ref, rec, nw);
            double corr = wubu_zephyr_corr(ref, rec, nw);
            printf("[WuBuZephyr] layout=%s res=%u sr=%u n_fft=%u hdr_valid=%d "
                   "peak=%.4f snr_db=%.2f corr=%.6f\n",
                   arm ? "kodak" : "bitstream", c.res, hdr.sample_rate,
                   hdr.n_fft, (int)hdr.valid, hdr.peak_amp, snr, corr);
            if (rc_e != 0 || rc_h != 0 || rc_d != 0 || !hdr.valid || !(snr > 15.0))
                ok = 0;
        }
        float be[5] = { 0 }, bn[5] = { 0 };
        if (wubu_zephyr_band_energies(&zc, ref, n_samp, be, bn) == 0) {
            printf("[WuBuZephyr] bands e=[%.4f %.4f %.4f %.4f %.4f] "
                   "norm=[%.3f %.3f %.3f %.3f %.3f]\n",
                   be[0], be[1], be[2], be[3], be[4],
                   bn[0], bn[1], bn[2], bn[3], bn[4]);
        } else {
            ok = 0;
        }
        free(ref); free(rec); free(tile);
        return ok ? 0 : 1;
    }

    if (quantize_bitball_in && quantize_bitball_out) {
        int rc = wubu_bitball_quantize_and_save(
            quantize_bitball_in, quantize_bitball_out,
            bitball_group_size, bitball_encoding, bitball_threshold_ratio,
            bitball_batch, bitball_repeats, val_path, eval_stride,
            (uint32_t)(loops > 0 ? loops : 0));
        return rc == 0 ? 0 : 1;
    }

    if (eval_bitball_path) {
        int rc = wubu_bitball_eval(
            eval_bitball_path, val_path, eval_stride,
            (uint32_t)(loops > 0 ? loops : 0),
            bitball_batch, bitball_repeats);
        return rc == 0 ? 0 : 1;
    }

    if (eval_lp_path) {
        WuBuModel m;
        if (load_model_with_attn(&m, eval_lp_path, &ao) != 0) {
            fprintf(stderr, "ERROR: cannot load checkpoint %s\n", eval_lp_path);
            return 1;
        }
        apply_pretrain_overrides(&m.cfg, &pretrain_ov);
        if (ctx_len_cli > 0) {
            m.cfg.ctx_len = (uint32_t)ctx_len_cli;
            if (m.cfg.attn_window == 0u || m.cfg.attn_window > m.cfg.ctx_len) {
                m.cfg.attn_window = m.cfg.ctx_len;
            }
        }
        if (has_yarn_scale) m.cfg.rope_yarn_scale = (float)rope_yarn_scale;
        if (has_yarn_orig_ctx) m.cfg.rope_yarn_orig_ctx = rope_yarn_orig_ctx;
        if (max_ctx_cli > 0u) m.cfg.max_ctx = max_ctx_cli;
        if (loops > 0) m.cfg.n_loops = (uint32_t)loops;
        if (has_loop_alpha) m.cfg.loop_alpha = (float)loop_alpha;
        if (has_contrastive) m.cfg.contrastive_gamma = (float)contrastive_gamma;
        if (has_fastpath_cli) m.cfg.fastpath = fastpath_cli;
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
        if (has_fastpath_cli) m.cfg.fastpath = fastpath_cli;
        if (any_attn_override(&ao)) apply_attn_overrides(&m.cfg, &ao);
        if (w4_curv_router) m.cfg.curv_router = w4_curv_router;
        if (has_w4_curv_bal) m.cfg.curv_router_bal = w4_curv_router_bal;
        if (has_w4_curv_max) m.cfg.curv_router_curv_max = w4_curv_router_curv_max;
        if (has_w4_curv_lo) m.cfg.curv_router_curv_lo = w4_curv_router_curv_lo;
        if (has_w4_curv_init) m.cfg.curv_router_curv_init = w4_curv_router_curv_init;
        if (has_mtp_steps || has_mtp_depth || has_ngram_buckets || has_mtp_weight || has_patch_size || has_patch_entropy || has_patch_mode || has_patch_max_bytes || has_patch_ctx_scale || any_wave3_override(&w3)) {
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
                apply_byte_patch_overrides(&ov, has_patch_mode, patch_mode_cli,
                                           has_patch_max_bytes, patch_max_bytes,
                                           has_patch_ctx_scale, patch_ctx_scale);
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
        if (has_shell_scale) m.cfg.shell_scale = (float)shell_scale;
        if (has_shell_spread_lambda) m.cfg.shell_spread_lambda = (float)shell_spread_lambda;
        if (has_entail_cone_weight) m.cfg.entail_cone_weight = (float)entail_cone_weight;
        if (has_entail_cone_aperture) m.cfg.entail_cone_aperture = (float)entail_cone_aperture;
        if (has_entail_cone_grad_cap) m.cfg.entail_cone_grad_cap = (float)entail_cone_grad_cap;
        if (has_ball_infonce_weight) m.cfg.ball_infonce_weight = (float)ball_infonce_weight;
        if (has_ball_infonce_temp) m.cfg.ball_infonce_temp = (float)ball_infonce_temp;
        if (has_ball_infonce_stride) m.cfg.ball_infonce_stride = (uint32_t)ball_infonce_stride;
        if (has_ball_vae_weight) m.cfg.ball_vae_weight = (float)ball_vae_weight;
        if (has_ball_vae_sigma) m.cfg.ball_vae_sigma = (float)ball_vae_sigma;
        if (has_shell_schedule_warmup) m.cfg.shell_schedule_warmup = (uint32_t)shell_schedule_warmup;
        if (has_shell_schedule_decay) m.cfg.shell_schedule_decay = (float)shell_schedule_decay;
        if (has_curv_init_frac) m.cfg.curv_init_frac = (float)curv_init_frac;
        apply_pretrain_overrides(&m.cfg, &pretrain_ov);
        if (has_fastpath_cli) m.cfg.fastpath = fastpath_cli;
        printf("[WuBu Eval] %s | mode=%s | params=%zu (%uL, d=%u, H=%u, ff=%u, ctx=%u) | step=%llu tokens=%llu\n",
               eval_path, m.cfg.euclidean_mode ? "EUCLID" : "POINCARE",
               m.n_params, m.cfg.n_layers, m.cfg.d_model, m.cfg.n_heads,
               m.cfg.d_ff, m.cfg.ctx_len, (unsigned long long)m.step, (unsigned long long)m.tokens_seen);
        printf("  Learned curvatures c_l: [");
        for (uint32_t l = 0; l < m.cfg.n_layers; l++) {
            printf("%s%.4f", l ? ", " : "", wubu_layer_curvature(&m, l));
        }
        printf("]\n");
        if (shell_router_cli && !has_shell_router_bias) {
            fprintf(stderr, "ERROR: --shell-router requires --shell-router-bias <F>\n");
            wubu_free(&m);
            return 2;
        }
        if (shell_router_cli) {
            m.cfg.shell_router = 1u;
            m.cfg.shell_router_bias = (float)shell_router_bias;
        }
        if (linsep_shell_router_cli || shell_router_cli) {
            const char *rtext = (val_path && val_path[0]) ? val_path : train_path;
            if (!rtext || !rtext[0]) {
                fprintf(stderr, "ERROR: --linsep-shell-router needs --val or --train text\n");
            } else if (wubu_cli_linsep_shell_router(&m, rtext, 0u, eval_stride, seed,
                                                   shell_router_cli,
                                                   shell_router_bias) != 0) {
                fprintf(stderr, "WARN: --linsep-shell-router probe failed\n");
            }
        }
        if (m.cfg.delta_mem != 0u) {
            uint32_t dR = m.cfg.delta_rank;
            if (dR == 0u) dR = m.cfg.d_model / m.cfg.n_heads;
            if (dR > 32u) dR = 32u;
            printf("  DeltaNet-2 associative memory: rank R=%u/head (DR=%u) | beta_init=%.3f\n",
                   dR, dR * m.cfg.n_heads, (double)m.cfg.delta_beta_init);
        }
        if (fastpath_parity) {
            const char *p_text = (val_path && val_path[0]) ? val_path : train_path;
            if (!p_text || !p_text[0]) {
                fprintf(stderr, "ERROR: --fastpath-parity requires --val or --train text\n");
                wubu_free(&m);
                return 2;
            }
            int prc = wubu_cli_fastpath_parity(&m, p_text, eval_stride,
                                               (uint32_t)(loops > 0 ? loops : 0),
                                               fastpath_parity_tol);
            if (prc != 0) {
                wubu_free(&m);
                return 2;
            }
        }

        WuBuContinualSession eval_hsess;
        bool eval_hsess_active = false;
        if (continual_hebb) {
            WuBuContinualCfg hccfg;
            wubu_continual_train_default_cfg(&hccfg);
            continual_apply_hebb_cli(&hccfg, continual_hebb,
                                     continual_hebb_path, continual_hebb_lr,
                                     continual_hebb_decay, continual_hebb_gate,
                                     continual_hebb_radius, continual_hebb_nfeat,
                                     continual_hebb_gain);
            wubu_continual_session_init(&eval_hsess);
            if (wubu_continual_session_bind_hebb(&eval_hsess, &hccfg,
                                                 m.cfg.vocab_size) != 0) {
                fprintf(stderr, "ERROR: cannot load hebb sidecar %s\n",
                        continual_hebb_path ? continual_hebb_path : "");
                wubu_free(&m);
                return 1;
            }
            eval_hsess_active = true;
            wubu_model_set_logit_bias(&m, continual_hebb_readout_hook,
                                      &eval_hsess,
                                      hccfg.hebb_readout_gain,
                                      hccfg.hebb_cfg.ctx_window);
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
                    {
                        WuBuLensSnapshot lsnap;
                        size_t plen = (vlen > 2048u) ? 2048u : vlen;
                        if (plen > 0u &&
                            wubu_lens_capture(&m, vbuf, plen, NULL, 0.0, &lsnap) == 0)
                            printf("  EFF_RANK val: %.4f\n", lsnap.effective_rank);
                    }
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
        if (m.cfg.curv_moe_experts > 0u && val_path) {
            size_t lvlen = 0;
            uint8_t *lvbuf = read_entire_file(val_path, &lvlen);
            if (lvbuf) {
                const size_t lE = (size_t)m.cfg.curv_moe_experts;
                const size_t lL = (size_t)m.cfg.n_layers;
                double *ld = (double *)calloc((lL * lE) > 0u ? (lL * lE) : 1u, sizeof(double));
                if (ld && wubu_curv_moe_load_probe(&m, lvbuf, lvlen, 16, ld, lL * lE) == 0) {
                    for (size_t l = 0; l < lL; l++) {
                        double tot = 0.0;
                        for (size_t e = 0; e < lE; e++) tot += ld[l * lE + e];
                        printf("  curv_moe_loads layer=%zu experts=%zu :", l, lE);
                        for (size_t e = 0; e < lE; e++)
                            printf("%s%.4f", e ? "," : "", tot > 0.0 ? ld[l * lE + e] / tot : 0.0);
                        printf("\n");
                    }
                }
                free(ld);
                free(lvbuf);
            }
        }
        if (m.cfg.ball_moe_experts > 0u && val_path) {
            size_t lvlen = 0;
            uint8_t *lvbuf = read_entire_file(val_path, &lvlen);
            if (lvbuf) {
                const size_t lE = (size_t)m.cfg.ball_moe_experts;
                const size_t lL = (size_t)m.cfg.n_layers;
                double *ld = (double *)calloc((lL * lE) > 0u ? (lL * lE) : 1u, sizeof(double));
                if (ld && wubu_ball_moe_load_probe(&m, lvbuf, lvlen, 16, ld, lL * lE) == 0) {
                    for (size_t l = 0; l < lL; l++) {
                        double tot = 0.0;
                        for (size_t e = 0; e < lE; e++) tot += ld[l * lE + e];
                        printf("  ball_moe_loads layer=%zu experts=%zu :", l, lE);
                        for (size_t e = 0; e < lE; e++)
                            printf("%s%.4f", e ? "," : "", tot > 0.0 ? ld[l * lE + e] / tot : 0.0);
                        printf("\n");
                    }
                }
                free(ld);
                free(lvbuf);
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
                if (eval_hsess_active) wubu_continual_session_free(&eval_hsess);
                wubu_free(&m);
                return 2;
            }
        }
        if (kv_recall) {
            int krc = wubu_cli_kv_recall_run(&m, &m.cfg, &kv_opts);
            if (krc != 0) {
                if (eval_hsess_active) wubu_continual_session_free(&eval_hsess);
                wubu_free(&m);
                return 1;
            }
        }
        if (eval_hsess_active) wubu_continual_session_free(&eval_hsess);
        wubu_free(&m);
        return 0;
    }

    if (load_path) {
        WuBuModel m;
        if (load_model_with_attn(&m, load_path, &ao) != 0) {
            fprintf(stderr, "ERROR: cannot load checkpoint %s\n", load_path);
            return 1;
        }
        if (has_fastpath_cli) m.cfg.fastpath = fastpath_cli;
        if (any_attn_override(&ao)) apply_attn_overrides(&m.cfg, &ao);
        if (w4_curv_router) m.cfg.curv_router = w4_curv_router;
        if (has_w4_curv_bal) m.cfg.curv_router_bal = w4_curv_router_bal;
        if (has_w4_curv_max) m.cfg.curv_router_curv_max = w4_curv_router_curv_max;
        if (has_w4_curv_lo) m.cfg.curv_router_curv_lo = w4_curv_router_curv_lo;
        if (has_w4_curv_init) m.cfg.curv_router_curv_init = w4_curv_router_curv_init;
        if (has_mtp_steps || has_mtp_depth || has_ngram_buckets || has_mtp_weight || has_patch_size || has_patch_entropy || has_patch_mode || has_patch_max_bytes || has_patch_ctx_scale || any_wave3_override(&w3)) {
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
                apply_byte_patch_overrides(&ov, has_patch_mode, patch_mode_cli,
                                           has_patch_max_bytes, patch_max_bytes,
                                           has_patch_ctx_scale, patch_ctx_scale);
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
        if (has_shell_scale) m.cfg.shell_scale = (float)shell_scale;
        if (has_shell_spread_lambda) m.cfg.shell_spread_lambda = (float)shell_spread_lambda;
        if (has_entail_cone_weight) m.cfg.entail_cone_weight = (float)entail_cone_weight;
        if (has_entail_cone_aperture) m.cfg.entail_cone_aperture = (float)entail_cone_aperture;
        if (has_entail_cone_grad_cap) m.cfg.entail_cone_grad_cap = (float)entail_cone_grad_cap;
        if (has_ball_infonce_weight) m.cfg.ball_infonce_weight = (float)ball_infonce_weight;
        if (has_ball_infonce_temp) m.cfg.ball_infonce_temp = (float)ball_infonce_temp;
        if (has_ball_infonce_stride) m.cfg.ball_infonce_stride = (uint32_t)ball_infonce_stride;
        if (has_ball_vae_weight) m.cfg.ball_vae_weight = (float)ball_vae_weight;
        if (has_ball_vae_sigma) m.cfg.ball_vae_sigma = (float)ball_vae_sigma;
        if (has_shell_schedule_warmup) m.cfg.shell_schedule_warmup = (uint32_t)shell_schedule_warmup;
        if (has_shell_schedule_decay) m.cfg.shell_schedule_decay = (float)shell_schedule_decay;
        if (has_curv_init_frac) m.cfg.curv_init_frac = (float)curv_init_frac;
        apply_pretrain_overrides(&m.cfg, &pretrain_ov);
        if (has_fastpath_cli) m.cfg.fastpath = fastpath_cli;
        if (fastpath_parity) {
            const char *p_text = (val_path && val_path[0]) ? val_path : train_path;
            if (!p_text || !p_text[0]) {
                fprintf(stderr, "ERROR: --fastpath-parity requires --val or --train text\n");
                wubu_free(&m);
                return 2;
            }
            int prc = wubu_cli_fastpath_parity(&m, p_text, eval_stride,
                                               (uint32_t)(loops > 0 ? loops : 0),
                                               fastpath_parity_tol);
            if (prc != 0) {
                wubu_free(&m);
                return 2;
            }
        }
        if (kv_recall) {
            int krc = wubu_cli_kv_recall_run(&m, &m.cfg, &kv_opts);
            if (krc != 0) {
                wubu_free(&m);
                return 1;
            }
        }
        if (bench_json) {
            WuBuBenchJsonOpts bopts;
            bopts.warmups = bench_warmups;
            bopts.trials = bench_trials;
            bopts.prefill_tokens = bench_prefill_tokens;
            bopts.decode_tokens = bench_decode_tokens;
            int brc = run_bench_json(&m, prompt, val_path, seed, &bopts);
            wubu_free(&m);
            return brc;
        }
        if (max_ctx_cli > 0u) m.cfg.max_ctx = max_ctx_cli;
        if (max_gen_cli > 0u) m.cfg.max_gen = max_gen_cli;
        if (repeat_window_cli > 0u) m.cfg.output_repeat_window = repeat_window_cli;
        if (repeat_penalty_cli > 0.0) m.cfg.output_repeat_penalty = (float)repeat_penalty_cli;
        if (frequency_penalty_cli != 0.0) m.cfg.output_frequency_penalty = (float)frequency_penalty_cli;
        if (ngram_ban_cli >= 2u) m.cfg.output_ngram_ban = ngram_ban_cli;
        if (drift_clip_cli > 0.0) m.cfg.output_drift_clip = (float)drift_clip_cli;
        if (drift_interval_cli > 0u) m.cfg.output_drift_interval = drift_interval_cli;
        if (stream_gen) {
            uint32_t want = (uint32_t)(gen_tokens > 0 ? gen_tokens : 1);
            if (max_gen_cli > 0u && want > max_gen_cli) want = max_gen_cli;
            int rc_stream = wubu_run_stream_generate(
                &m, prompt ? prompt : "ROMEO:\n", want, temp, top_p,
                seed, output_ring_slots);
            wubu_free(&m);
            return rc_stream;
        }
        if (rlvr_grpo) {
            WuBuRlvrCfg rc_cfg;
            wubu_rlvr_default_cfg(&rc_cfg);
            rc_cfg.group_size = grpo_group_size;
            rc_cfg.beta = grpo_beta;
            rc_cfg.steps = grpo_steps;
            rc_cfg.tasks_per_step = grpo_tasks;
            rc_cfg.ppo_epochs = grpo_epochs;
            rc_cfg.lr = (grpo_lr > 0.0) ? grpo_lr : rc_cfg.lr;
            rc_cfg.seed = seed ? seed : rc_cfg.seed;
            WuBuRlvrStats st;
            int rc = wubu_rlvr_grpo_train(&m, &rc_cfg, &st);
            printf("[WuBu RLVR-GRPO] group=%u steps=%u tasks=%u epochs=%u beta=%.4f lr=%.4f "
                   "reward_before=%.4f reward_after=%.4f lift=%.4f loss=%.4f kl=%.4f "
                   "adv_abs=%.4f max_bn2=%.4f grad_norm=%.4f changed=%llu finite=%d\n",
                   st.group_size, st.steps_done, st.tasks_used, grpo_epochs,
                   rc_cfg.beta, rc_cfg.lr, st.reward_before, st.reward_after,
                   st.reward_lift, st.mean_loss, st.mean_kl, st.mean_abs_advantage,
                   st.max_bn2, st.last_grad_norm,
                   (unsigned long long)st.params_changed, st.finite);
            if (rc == 0 && save_explicit) {
                if (wubu_save(&m, save_path, save_opt) == 0) {
                    printf("  saved checkpoint: %s\n", save_path);
                }
            }
            wubu_free(&m);
            return rc == 0 ? 0 : 1;
        }
        if (hyper_rl) {
            int hrc = wubu_run_hyper_rl_model_stage(&m, hyper_rl_steps, hyper_rl_group,
                                                    hyper_rl_lr, hyper_rl_heldout,
                                                    hyper_rl_curriculum, hyper_rl_tasks,
                                                    hyper_rl_kl_beta, hyper_rl_temperature,
                                                    save_path, save_explicit, save_opt);
            wubu_free(&m);
            return hrc;
        }
        if (omni_wav_path || omni_rgb_path) {
            int rc = run_omni_bridge(&m, omni_wav_path, omni_rgb_path,
                                     omni_patch_size, omni_quant_levels,
                                     omni_gen_tokens, omni_min_snr_db,
                                     omni_hpq_stages, omni_hpq_codewords,
                                     audio_bands_cli, kodak_layout_cli,
                                     band_edges_cli);
            wubu_free(&m);
            return rc;
        }
        if (moe_experts > 0u) {
            int rc = run_moe_balance(&m, moe_experts, moe_topk, moe_hidden,
                                     moe_steps, moe_reps, moe_bias_rate, seed);
            wubu_free(&m);
            return rc;
        }
        if (infer_mode) {
            uint32_t mt = (gen_tokens > 0) ? (uint32_t)gen_tokens : 1u;
            bool continual_chat = continual_train &&
                                  strcmp(infer_mode, "chat") == 0;
            char chat_out[4096];
            chat_out[0] = '\0';
            int rc = run_flex_infer_mode(&m, infer_mode,
                                         prompt ? prompt : "ROMEO:\n",
                                         mt, temp, top_p, top_k,
                                         (uint32_t)(loops > 0 ? loops : (int)1),
                                         seed, tool_name, tool_exec,
                                         canvas_rows_cli, canvas_cols_cli,
                                         diffusion_steps_cli, canvas_mask_cli,
                                         ttc_budget,
                                         continual_chat ? chat_out : NULL,
                                         continual_chat ? sizeof(chat_out) : 0u);
            if (rc == 0 && continual_chat) {
                uint8_t *canary_owned = NULL;
                uint8_t *locality_owned = NULL;
                const uint8_t *canary = NULL;
                size_t canary_len = 0u;
                const uint8_t *locality = NULL;
                size_t locality_len = 0u;
                if (continual_canary_prepare(continual_canary_path, &canary_owned,
                                             &canary, &canary_len) != 0) {
                    fprintf(stderr, "ERROR: cannot read continual canary %s\n",
                            continual_canary_path ? continual_canary_path : "");
                    wubu_free(&m);
                    return 1;
                }
                if (continual_locality_canary_prepare(continual_locality_canary_path,
                                                      &locality_owned,
                                                      &locality, &locality_len) != 0) {
                    fprintf(stderr, "ERROR: cannot read continual locality canary %s\n",
                            continual_locality_canary_path ? continual_locality_canary_path : "");
                    free(canary_owned);
                    wubu_free(&m);
                    return 1;
                }
                WuBuContinualCfg ccfg;
                wubu_continual_train_default_cfg(&ccfg);
                continual_apply_hebb_cli(&ccfg, continual_hebb,
                                         continual_hebb_path,
                                         continual_hebb_lr, continual_hebb_decay,
                                         continual_hebb_gate,
                                         continual_hebb_radius,
                                         continual_hebb_nfeat,
                                         continual_hebb_gain);
                continual_apply_scale_cfg(&ccfg, &scale_cfg, physics_scale_set);
                if (continual_steps > 0u) ccfg.adapt_steps = continual_steps;
                continual_apply_update_cli(&ccfg, continual_update_mode,
                                           continual_icl_threshold_set,
                                           continual_icl_threshold,
                                           continual_sdft_tokens,
                                           continual_sdft_temp,
                                           continual_sdft_seed,
                                           continual_isdft_rho);
                WuBuContinualSession csess;
                wubu_continual_session_init(&csess);
                if (continual_ledger_path &&
                    wubu_continual_session_set_ledger(&csess, continual_ledger_path) != 0) {
                    fprintf(stderr, "ERROR: cannot use continual ledger %s\n",
                            continual_ledger_path);
                    free(canary_owned);
                    free(locality_owned);
                    wubu_free(&m);
                    return 1;
                }
                const char *chat_payload = prompt ? prompt : "ROMEO:\n";
                WuBuContinualInteraction inter;
                memset(&inter, 0, sizeof(inter));
                inter.payload = chat_payload;
                inter.payload_len = strlen(chat_payload);
                inter.response = chat_out;
                inter.response_len = strlen(chat_out);
                inter.reward = continual_reward_set ? continual_reward : 1.0;
                inter.reward_verified = continual_reward_set;
                inter.interaction_id = 1u;
                WuBuContinualResult res;
                memset(&res, 0, sizeof(res));
                int crc = wubu_continual_interact(&m, &ccfg, &inter,
                                                  canary, canary_len,
                                                  locality, locality_len,
                                                  &csess, &res);
                if (crc == WUBU_CONTINUAL_TRAIN_OK)
                    print_continual_result("chat-continual", &res);
                else
                    fprintf(stderr, "ERROR: chat continual update failed (rc=%d)\n", crc);
                if (crc == WUBU_CONTINUAL_TRAIN_OK && res.committed && save_explicit) {
                    if (wubu_save(&m, save_path, save_opt) != 0) {
                        fprintf(stderr, "ERROR: cannot save checkpoint %s\n", save_path);
                        free(canary_owned);
                        free(locality_owned);
                        wubu_free(&m);
                        return 1;
                    }
                    printf("  saved checkpoint: %s\n", save_path);
                }
                free(canary_owned);
                free(locality_owned);
            }
            wubu_free(&m);
            return rc == 0 ? 0 : 1;
        }
        if (live_mode || interactive) {
            WuBuContinualCfg ccfg;
            WuBuContinualSession csess;
            uint8_t *canary_owned = NULL;
            uint8_t *locality_owned = NULL;
            const uint8_t *canary = NULL;
            size_t canary_len = 0u;
            const uint8_t *locality = NULL;
            size_t locality_len = 0u;
            bool continual_repl = continual_train;
            wubu_continual_session_init(&csess);
            if (continual_repl) {
                if ((continual_canary_path &&
                     strcmp(continual_canary_path, "-") == 0) ||
                    (continual_locality_canary_path &&
                     strcmp(continual_locality_canary_path, "-") == 0)) {
                    fprintf(stderr, "ERROR: --continual-canary/--continual-locality-canary - cannot share stdin with --interactive/--live\n");
                    wubu_free(&m);
                    return 1;
                }
                if (continual_canary_prepare(continual_canary_path, &canary_owned,
                                             &canary, &canary_len) != 0) {
                    fprintf(stderr, "ERROR: cannot read continual canary %s\n",
                            continual_canary_path ? continual_canary_path : "");
                    wubu_free(&m);
                    return 1;
                }
                if (continual_locality_canary_prepare(continual_locality_canary_path,
                                                      &locality_owned,
                                                      &locality, &locality_len) != 0) {
                    fprintf(stderr, "ERROR: cannot read continual locality canary %s\n",
                            continual_locality_canary_path ? continual_locality_canary_path : "");
                    free(canary_owned);
                    wubu_free(&m);
                    return 1;
                }
                wubu_continual_train_default_cfg(&ccfg);
                continual_apply_hebb_cli(&ccfg, continual_hebb,
                                         continual_hebb_path,
                                         continual_hebb_lr, continual_hebb_decay,
                                         continual_hebb_gate,
                                         continual_hebb_radius,
                                         continual_hebb_nfeat,
                                         continual_hebb_gain);
                continual_apply_scale_cfg(&ccfg, &scale_cfg, physics_scale_set);
                if (continual_steps > 0u) ccfg.adapt_steps = continual_steps;
                continual_apply_update_cli(&ccfg, continual_update_mode,
                                           continual_icl_threshold_set,
                                           continual_icl_threshold,
                                           continual_sdft_tokens,
                                           continual_sdft_temp,
                                           continual_sdft_seed,
                                           continual_isdft_rho);
                wubu_continual_session_init(&csess);
                if (continual_ledger_path &&
                    wubu_continual_session_set_ledger(&csess, continual_ledger_path) != 0) {
                    fprintf(stderr, "ERROR: cannot use continual ledger %s\n",
                            continual_ledger_path);
                    free(canary_owned);
                    free(locality_owned);
                    wubu_free(&m);
                    return 1;
                }
            }
            if (continual_hebb) {
                WuBuContinualCfg hccfg;
                wubu_continual_train_default_cfg(&hccfg);
                continual_apply_hebb_cli(&hccfg, continual_hebb,
                                         continual_hebb_path,
                                         continual_hebb_lr, continual_hebb_decay,
                                         continual_hebb_gate,
                                         continual_hebb_radius,
                                         continual_hebb_nfeat,
                                         continual_hebb_gain);
                if (wubu_continual_session_bind_hebb(&csess, &hccfg,
                                                     m.cfg.vocab_size) != 0) {
                    fprintf(stderr, "ERROR: cannot load hebb sidecar %s\n",
                            continual_hebb_path ? continual_hebb_path : "");
                    free(canary_owned);
                    free(locality_owned);
                    wubu_free(&m);
                    return 1;
                }
                wubu_model_set_logit_bias(&m, continual_hebb_readout_hook,
                                          &csess, hccfg.hebb_readout_gain,
                                          hccfg.hebb_cfg.ctx_window);
            }
            if (live_adapt_decision.mode == WUBU_LIVE_ADAPT_UNGATED_OPT_IN) {
                fprintf(stderr,
                        "WARNING: --allow-ungated-live-adapt: bare --live adaptation is\n"
                        "         UNGATED (no admission gate, KL anchor, verified-win check,\n"
                        "         or exact rollback) and is NOT safeguarded continual training.\n"
                        "         Use --live --continual-train for the gated path.\n");
            }
            const char *live_banner = "Interactive";
            if (live_mode) {
                if (live_adapt_decision.mode == WUBU_LIVE_ADAPT_CONTINUAL_GATED)
                    live_banner = "LIVE-USE (continual-gated)";
                else if (live_adapt_decision.mode == WUBU_LIVE_ADAPT_UNGATED_OPT_IN)
                    live_banner = "LIVE-USE + LIVE-ADAPT (UNGATED)";
                else
                    live_banner = "LIVE-USE (read-only; training requires --continual-train)";
            }
            printf("WuBu %s REPL (type text + Enter; commands: /save%s, Ctrl+D to quit)\n",
                   live_banner,
                   continual_repl ? ", /accept [reward]" : "");
            char line[1024];
            char out[4096];
            char last_payload[1024];
            char last_response[4096];
            size_t last_payload_len = 0u;
            size_t last_response_len = 0u;
            bool has_last_turn = false;
            uint64_t turn_id = 0u;
            bool adapted_any = false;
            while (printf("\n> "), fflush(stdout), fgets(line, sizeof(line), stdin)) {
                size_t l = strlen(line);
                if (l > 0 && line[l - 1] == '\n') line[--l] = '\0';
                if (l == 0) continue;
                if (strcmp(line, "/save") == 0) {
                    const char *dst = (strcmp(save_path, "checkpoints/wubu.wubu") == 0 && load_path) ? load_path : save_path;
                    if (wubu_save(&m, dst, save_opt) == 0 &&
                        access(dst, F_OK) == 0) {
                        printf("[saved atomically to %s]\n", dst);
                    } else {
                        fprintf(stderr,
                                "ERROR: failed to save adapted checkpoint to %s\n",
                                dst);
                    }
                    continue;
                }
                if (continual_repl &&
                    (strcmp(line, "/accept") == 0 ||
                     strncmp(line, "/accept ", 8) == 0)) {
                    if (!has_last_turn) {
                        printf("[continual: no completed turn held for verification]\n");
                        continue;
                    }
                    double rw = 1.0;
                    if (line[7] == ' ') {
                        char *endp = NULL;
                        double v = strtod(line + 8, &endp);
                        if (!endp || endp == line + 8 || *endp != '\0') {
                            printf("[continual: invalid reward '%s']\n", line + 8);
                            continue;
                        }
                        rw = v;
                    }
                    WuBuContinualInteraction inter;
                    memset(&inter, 0, sizeof(inter));
                    inter.payload = last_payload;
                    inter.payload_len = last_payload_len;
                    inter.response = last_response;
                    inter.response_len = last_response_len;
                    inter.reward = rw;
                    inter.reward_verified = true;
                    inter.interaction_id = ++turn_id;
                    WuBuContinualResult res;
                    memset(&res, 0, sizeof(res));
                    int crc = wubu_continual_interact(&m, &ccfg, &inter,
                                                      canary, canary_len,
                                                      locality, locality_len,
                                                      &csess, &res);
                    if (crc == WUBU_CONTINUAL_TRAIN_OK) {
                        print_continual_result("interactive-continual", &res);
                        if (res.committed) adapted_any = true;
                    } else {
                        fprintf(stderr, "ERROR: interactive continual update failed (rc=%d)\n", crc);
                    }
                    has_last_turn = false;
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
                if (live_adapt_decision.mode == WUBU_LIVE_ADAPT_UNGATED_OPT_IN && l >= 4u) {
                    double bpc0 = 0.0, bpc1 = 0.0, bn2 = 0.0;
                    if (wubu_adapt_online(&m, (const uint8_t *)line, l, adapt_steps, adapt_lr, &bpc0, &bpc1, &bn2) == 0) {
                        printf(" [live-adapt %d steps: BPC %.4f -> %.4f | bn2=%.4f | step=%llu]",
                               adapt_steps, bpc0, bpc1, bn2, (unsigned long long)m.step);
                        adapted_any = true;
                    }
                }
                if (continual_repl) {
                    size_t rl = strlen(out);
                    if (l >= sizeof(last_payload)) l = sizeof(last_payload) - 1u;
                    if (rl >= sizeof(last_response)) rl = sizeof(last_response) - 1u;
                    memcpy(last_payload, line, l);
                    last_payload[l] = '\0';
                    last_payload_len = l;
                    memcpy(last_response, out, rl);
                    last_response[rl] = '\0';
                    last_response_len = rl;
                    has_last_turn = true;

                    WuBuContinualInteraction inter;
                    memset(&inter, 0, sizeof(inter));
                    inter.payload = last_payload;
                    inter.payload_len = last_payload_len;
                    inter.response = last_response;
                    inter.response_len = last_response_len;
                    inter.reward = continual_reward_set ? continual_reward : 1.0;
                    inter.reward_verified = continual_reward_set;
                    inter.interaction_id = ++turn_id;
                    WuBuContinualResult res;
                    memset(&res, 0, sizeof(res));
                    int crc = wubu_continual_interact(&m, &ccfg, &inter,
                                                      canary, canary_len,
                                                      locality, locality_len,
                                                      &csess, &res);
                    if (crc == WUBU_CONTINUAL_TRAIN_OK) {
                        print_continual_result("interactive-continual", &res);
                        if (res.committed) adapted_any = true;
                        if (!inter.reward_verified)
                            printf("[continual: turn held unverified; type /accept [reward] to offer it to the gate]\n");
                    } else {
                        fprintf(stderr, "ERROR: interactive continual update failed (rc=%d)\n", crc);
                    }
                }
                printf("\n");
            }
            free(canary_owned);
            free(locality_owned);
            wubu_continual_session_free(&csess);
            if (live_mode && adapted_any &&
                live_adapt_decision.mode != WUBU_LIVE_ADAPT_READ_ONLY && save_path) {
                if (wubu_save(&m, save_path, save_opt) != 0 ||
                    access(save_path, F_OK) != 0) {
                    fprintf(stderr,
                            "ERROR: failed to save adapted checkpoint to %s\n",
                            save_path);
                    wubu_free(&m);
                    return 1;
                }
                printf("\n[WuBu --live] Saved adapted checkpoint atomically to %s (step=%llu)\n",
                       save_path, (unsigned long long)m.step);
            }
        } else {
            const char *p = prompt ? prompt : "ROMEO:\n";
            size_t out_cap = (size_t)gen_tokens + strlen(p) + 64u;
            char *out = (char *)malloc(out_cap);
            if (!out) { wubu_free(&m); return 1; }
            double tps = 0.0;
            WuBuContinualSession hsess;
            bool hsess_active = false;
            if (continual_hebb) {
                WuBuContinualCfg hccfg;
                wubu_continual_train_default_cfg(&hccfg);
                continual_apply_hebb_cli(&hccfg, continual_hebb,
                                         continual_hebb_path,
                                         continual_hebb_lr, continual_hebb_decay,
                                         continual_hebb_gate,
                                         continual_hebb_radius,
                                         continual_hebb_nfeat,
                                         continual_hebb_gain);
                wubu_continual_session_init(&hsess);
                if (wubu_continual_session_bind_hebb(&hsess, &hccfg,
                                                     m.cfg.vocab_size) != 0) {
                    fprintf(stderr, "ERROR: cannot load hebb sidecar %s\n",
                            continual_hebb_path ? continual_hebb_path : "");
                    free(out);
                    wubu_free(&m);
                    return 1;
                }
                hsess_active = true;
                wubu_model_set_logit_bias(&m, continual_hebb_readout_hook, &hsess,
                                          hccfg.hebb_readout_gain,
                                          hccfg.hebb_cfg.ctx_window);
            }

            WuBuGuardPolicy gpolicy;
            wubu_guard_policy_default(&gpolicy);
            if (guard_curvature > 0.0) gpolicy.ball_curvature = guard_curvature;
            if (guard_max_bn2 > 0.0) gpolicy.max_bn2_ceiling = guard_max_bn2;
            if (guard_max_radius > 0.0) {
                (void)wubu_guard_policy_add_radial(&gpolicy, guard_max_radius,
                                                   WUBU_GUARD_BLOCK);
            }
            if (guard_block_pattern && guard_block_pattern[0]) {
                (void)wubu_guard_policy_add_lexical(&gpolicy, guard_block_pattern, "",
                                                    WUBU_GUARD_BLOCK);
            }
            if (guard_rewrite_from && guard_rewrite_from[0]) {
                (void)wubu_guard_policy_add_lexical(&gpolicy, guard_rewrite_from,
                                                    guard_rewrite_to ? guard_rewrite_to : "",
                                                    WUBU_GUARD_REWRITE);
            }
            gpolicy.enforce = guardrails;

            WuBuGuardDecision gdec;
            WuBuGuardReport grep;
            wubu_guard_report_init(&grep);
            memset(&gdec, 0, sizeof(gdec));
            gdec.action = WUBU_GUARD_ALLOW;
            gdec.rail_index = -1;
            gdec.rail_kind = UINT32_MAX;

            if (guardrails) {
                int grc = wubu_nemo_generate_guarded(&m, &gpolicy, p,
                                                     (uint32_t)(gen_tokens > 0 ? gen_tokens : 1),
                                                     temp, top_p, seed, out, out_cap,
                                                     &tps, &gdec, &grep);
                if (grc != 0) {
                    fprintf(stderr, "ERROR: guarded generation failed (rc=%d)\n", grc);
                    free(out);
                    wubu_free(&m);
                    return 1;
                }
                printf("%s\n", out);
                const char *act = gdec.action == WUBU_GUARD_BLOCK ? "block"
                                : gdec.action == WUBU_GUARD_REWRITE ? "rewrite" : "allow";
                fprintf(stderr, "[WuBu guardrails: action=%s rail=%d radius=%.4f "
                        "max_bn2=%.4f | %.1f tok/s]\n",
                        act, (int)gdec.rail_index, gdec.radius, gdec.max_bn2, tps);
            } else if (spec_mtp) {
                double acc = 0.0;
                wubu_generate_speculative(&m, p, gen_tokens, out, out_cap, &tps, &acc);
                printf("%s\n", out);
                fprintf(stderr, "[WuBu speculative MTP: %.1f tok/s | accept=%.1f%%]\n", tps, 100.0 * acc);
            } else {
                wubu_generate(&m, p, gen_tokens, temp, top_p, seed, out, out_cap, &tps);
                printf("%s\n", out);
                fprintf(stderr, "[WuBu inference: %.1f tok/s]\n", tps);
            }

            if (lens_json_path) {
                WuBuLensSnapshot snap;
                char lerr[256];
                lerr[0] = '\0';
                double lms = tps > 0.0 ? 1000.0 / tps : 0.0;
                size_t plen = strlen(p);
                const uint8_t *probe = (const uint8_t *)(plen > 0u ? p : "x");
                size_t probe_len = plen > 0u ? plen : 1u;
                if (wubu_lens_capture(&m, probe, probe_len, &grep, lms, &snap) != 0 ||
                    wubu_lens_write_json(lens_json_path, &snap, lerr, sizeof(lerr)) != 0) {
                    fprintf(stderr, "ERROR: lens telemetry failed: %s\n",
                            lerr[0] ? lerr : "capture failed");
                    free(out);
                    wubu_free(&m);
                    return 1;
                }
                fprintf(stderr, "[WuBu lens] wrote %s (max_bn2=%.4f entropy=%.4f rank=%.4f)\n",
                        lens_json_path, snap.max_bn2, snap.entropy, snap.effective_rank);
            }

            int guard_blocked = guardrails && gdec.action == WUBU_GUARD_BLOCK;
            if (hsess_active) wubu_continual_session_free(&hsess);
            free(out);
            if (guard_blocked) {
                fprintf(stderr, "ERROR: guarded generation blocked by policy\n");
                wubu_free(&m);
                return 2;
            }
        }
        if (eval_carry && val_path) {
        size_t ev_len = 0;
        uint8_t *ev_data = read_entire_file(val_path, &ev_len);
        if (ev_data && ev_len > 2u) {
            WuBuEvalStats cev;
            size_t carry_max = eval_carry_tokens ? eval_carry_tokens : 2048u;
            if (wubu_eval_bytes_carry(&m, ev_data, ev_len, carry_max, &cev) == 0) {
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
