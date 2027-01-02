/*
 * wubu_wizard_train.c -- Wizard-Native Distillation Training Loop.
 *
 * Flow:
 *   1. synthesize / load a deterministic corpus and tiny synthetic teacher
 *   2. load a teacher safetensors shard with wubu_wizard_shard
 *   3. project the shard tensor into the student's interior Poincare ball
 *      with wubu_plato_absorb_mother_seed_slice
 *   4. distil the teacher logits into the student via wubu_seq_distill_grad
 *   5. evaluate held-out BPC against a random-init control, measure the
 *      teacher/student alignment KL through wubu_absorb_distill_grad, verify
 *      safetensors round-trips, and prove the checkpoint reloads byte-exactly
 */
#include "wubu_wizard_train.h"
#include "wubu_plato_absorb.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- *
 * Small deterministic RNG (splitmix64) for corpus / batch sampling.
 * ------------------------------------------------------------------------- */

static uint64_t wizard_rng(uint64_t *state)
{
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static double wizard_rand01(uint64_t *state)
{
    return (double)(wizard_rng(state) >> 11) * (1.0 / 9007199254740992.0);
}

/* ------------------------------------------------------------------------- *
 * Config helpers
 * ------------------------------------------------------------------------- */

void wubu_wizard_train_default_cfg(WuBuWizardTrainConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));

    WuBuConfig preset = wubu_preset(WUBU_SCALE_TINY);
    cfg->n_layers    = preset.n_layers;
    cfg->d_model     = preset.d_model;
    cfg->n_heads     = preset.n_heads;
    cfg->d_ff        = preset.d_ff;
    cfg->vocab_size  = preset.vocab_size;
    cfg->ctx_len     = preset.ctx_len;
    cfg->teacher_dim = preset.d_model * 2u;

    cfg->teacher_tensor     = "model.embed_tokens.weight";
    cfg->steps              = 200u;
    cfg->batch_size         = 4u;
    cfg->teacher_steps      = 160u;
    cfg->warmup_steps       = 10u;
    cfg->seed               = 42u;

    cfg->lr_max             = 0.01;
    cfg->lr_min             = 0.001;
    cfg->weight_decay       = 0.01;
    cfg->grad_clip          = 1.0;
    cfg->adam_beta1         = 0.9;
    cfg->adam_beta2         = 0.999;
    cfg->adam_eps           = 1e-8;

    /* Geometry defaults come from the existing Plato's Key config. */
    WuBuMotherSeedCfg mcfg;
    wubu_mother_seed_default_cfg(&mcfg);
    cfg->curvature          = 0.0; /* 0 => derive from student layer 0 */
    cfg->max_norm_ratio     = 0.40;
    cfg->eps                = 1e-12;
    cfg->power_iters        = mcfg.power_iters;
    cfg->max_rows           = 0u;
    cfg->target_row_offset  = 0u;
    cfg->absorb_graft_alpha = 0.02;

    WuBuAbsorbDistillCfg dcfg;
    wubu_absorb_distill_default_cfg(&dcfg);
    cfg->temperature        = dcfg.temperature;
    cfg->alpha_kl           = 0.90;
    cfg->alpha_repr         = 0.0;

    cfg->probe_count        = 8u;

    /* Hard gates (failing these is a loud error, never a warning). */
    cfg->min_bpc_gain           = 0.05;
    cfg->min_retention_bpc_gain = 0.0;
    cfg->min_absorb_bpc_gain    = 0.0;
    cfg->max_bn2                = 0.80;
    cfg->bn2_guard_margin       = 0.08;
    cfg->max_kl                 = 0.10;
    cfg->roundtrip_max_err      = 1e-6;
}

int wubu_wizard_train_config_to_model(const WuBuWizardTrainConfig *cfg,
                                      WuBuConfig *out)
{
    if (!cfg || !out) return -1;
    WuBuConfig c = wubu_preset(WUBU_SCALE_TINY);
    if (cfg->n_layers > 0u)   c.n_layers   = cfg->n_layers;
    if (cfg->d_model > 0u)    c.d_model    = cfg->d_model;
    if (cfg->n_heads > 0u)    c.n_heads    = cfg->n_heads;
    if (cfg->d_ff > 0u)       c.d_ff       = cfg->d_ff;
    if (cfg->vocab_size > 0u) c.vocab_size = cfg->vocab_size;
    if (cfg->ctx_len > 0u)    c.ctx_len    = cfg->ctx_len;
    if (c.vocab_size > WUBU_MODEL_MAX_VOCAB) return -1;
    if (c.n_layers == 0u || c.n_layers > WUBU_MODEL_MAX_LAYERS) return -1;
    if (c.d_model == 0u || c.n_heads == 0u || c.d_model % c.n_heads != 0u) return -1;
    if (c.d_ff == 0u || c.ctx_len < 2u) return -1;

    char err[256];
    err[0] = '\0';
    if (wubu_validate_config(&c, err, sizeof(err)) != 0) return -1;
    *out = c;
    return 0;
}

/* ------------------------------------------------------------------------- *
 * SHA-256 digest helpers + canonical config fingerprint
 * ------------------------------------------------------------------------- */

typedef struct {
    uint32_t state[8];
    uint64_t total;
    uint8_t  block[64];
    size_t   used;
} WizardSha256;

static uint32_t wizard_rotr32(uint32_t x, unsigned n)
{
    return (x >> n) | (x << (32u - n));
}

static void wizard_sha256_compress(WizardSha256 *ctx, const uint8_t block[64])
{
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = wizard_rotr32(w[i - 15], 7) ^
                      wizard_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = wizard_rotr32(w[i - 2], 17) ^
                      wizard_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2];
    uint32_t d = ctx->state[3], e = ctx->state[4], f = ctx->state[5];
    uint32_t g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t s1 = wizard_rotr32(e, 6) ^ wizard_rotr32(e, 11) ^
                      wizard_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + K[i] + w[i];
        uint32_t s0 = wizard_rotr32(a, 2) ^ wizard_rotr32(a, 13) ^
                      wizard_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c;
    ctx->state[3] += d; ctx->state[4] += e; ctx->state[5] += f;
    ctx->state[6] += g; ctx->state[7] += h;
}

static void wizard_sha256_init(WizardSha256 *ctx)
{
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->total = 0u;
    ctx->used = 0u;
}

static void wizard_sha256_update(WizardSha256 *ctx, const uint8_t *data, size_t len)
{
    if (!data || len == 0u) return;
    ctx->total += (uint64_t)len;
    while (len > 0u) {
        size_t room = sizeof(ctx->block) - ctx->used;
        size_t take = (len < room) ? len : room;
        memcpy(ctx->block + ctx->used, data, take);
        ctx->used += take;
        data += take;
        len -= take;
        if (ctx->used == sizeof(ctx->block)) {
            wizard_sha256_compress(ctx, ctx->block);
            ctx->used = 0u;
        }
    }
}

static void wizard_sha256_final(WizardSha256 *ctx, uint8_t out[32])
{
    uint64_t bits = ctx->total * 8u;
    uint8_t pad[72];
    size_t pad_len = (ctx->used < 56u) ? (56u - ctx->used) : (120u - ctx->used);
    memset(pad, 0, sizeof(pad));
    pad[0] = 0x80u;
    for (int i = 0; i < 8; i++) {
        pad[pad_len + (size_t)i] = (uint8_t)(bits >> (56 - 8 * i));
    }
    wizard_sha256_update(ctx, pad, pad_len + 8u);
    for (int i = 0; i < 8; i++) {
        out[i * 4]      = (uint8_t)(ctx->state[i] >> 24);
        out[i * 4 + 1]  = (uint8_t)(ctx->state[i] >> 16);
        out[i * 4 + 2]  = (uint8_t)(ctx->state[i] >> 8);
        out[i * 4 + 3]  = (uint8_t)(ctx->state[i]);
    }
}

static void wizard_hex_from_bytes(const uint8_t *bytes, size_t n,
                                  char hex[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u])
{
    static const char digits[] = "0123456789abcdef";
    for (size_t i = 0u; i < n; i++) {
        hex[i * 2u] = digits[(bytes[i] >> 4) & 0x0fu];
        hex[i * 2u + 1u] = digits[bytes[i] & 0x0fu];
    }
    hex[n * 2u] = '\0';
}

int wubu_wizard_sha256_bytes(const uint8_t *data, size_t len,
                             char hex[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u])
{
    if (!hex) return -1;
    if (!data && len > 0u) return -1;
    WizardSha256 ctx;
    wizard_sha256_init(&ctx);
    wizard_sha256_update(&ctx, data, len);
    uint8_t digest[32];
    wizard_sha256_final(&ctx, digest);
    wizard_hex_from_bytes(digest, sizeof(digest), hex);
    return 0;
}

int wubu_wizard_sha256_file(const char *path,
                            char hex[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u])
{
    if (!path || !path[0] || !hex) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    WizardSha256 ctx;
    wizard_sha256_init(&ctx);
    uint8_t buf[65536];
    int rc = 0;
    for (;;) {
        size_t got = fread(buf, 1u, sizeof(buf), fp);
        if (got > 0u) wizard_sha256_update(&ctx, buf, got);
        if (got < sizeof(buf)) {
            if (ferror(fp)) rc = -1;
            break;
        }
    }
    fclose(fp);
    if (rc != 0) return -1;
    uint8_t digest[32];
    wizard_sha256_final(&ctx, digest);
    wizard_hex_from_bytes(digest, sizeof(digest), hex);
    return 0;
}

static void wizard_digest_zero(char hex[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u])
{
    memset(hex, '0', WUBU_WIZARD_DIGEST_HEX_CHARS);
    hex[WUBU_WIZARD_DIGEST_HEX_CHARS] = '\0';
}

static bool wizard_hex_digest_valid(const char *hex)
{
    if (!hex) return false;
    for (size_t i = 0u; i < WUBU_WIZARD_DIGEST_HEX_CHARS; i++) {
        char c = hex[i];
        bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                  (c >= 'A' && c <= 'F');
        if (!ok) return false;
    }
    return hex[WUBU_WIZARD_DIGEST_HEX_CHARS] == '\0';
}

static void wizard_hex_lower(char *hex)
{
    if (!hex) return;
    for (size_t i = 0u; hex[i]; i++) {
        if (hex[i] >= 'A' && hex[i] <= 'F') hex[i] = (char)(hex[i] - 'A' + 'a');
    }
}

static int wizard_buf_appendf(char *buf, size_t cap, size_t *off,
                              const char *fmt, ...)
{
    if (!buf || !off || *off >= cap) return -1;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf + *off, cap - *off, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= cap - *off) return -1;
    *off += (size_t)n;
    return 0;
}

/* Canonical, locale-independent serialization of every resolved numeric
 * config field plus the seed. Doubles use %.17g so the digest is stable. */
int wubu_wizard_config_sha256(const WuBuWizardTrainConfig *cfg,
                              char hex[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u])
{
    if (!cfg || !hex) return -1;
    char buf[4096];
    size_t off = 0u;
    int rc = wizard_buf_appendf(
        buf, sizeof(buf), &off,
        "wubu_wizard_train_config;"
        "n_layers=%llu;d_model=%llu;n_heads=%llu;d_ff=%llu;"
        "vocab_size=%llu;ctx_len=%llu;teacher_dim=%llu;"
        "steps=%llu;batch_size=%llu;teacher_steps=%llu;"
        "warmup_steps=%llu;seed=%llu;"
        "lr_max=%.17g;lr_min=%.17g;weight_decay=%.17g;grad_clip=%.17g;"
        "adam_beta1=%.17g;adam_beta2=%.17g;adam_eps=%.17g;"
        "curvature=%.17g;max_norm_ratio=%.17g;eps=%.17g;"
        "power_iters=%llu;max_rows=%llu;target_row_offset=%llu;"
        "absorb_graft_alpha=%.17g;"
        "temperature=%.17g;alpha_kl=%.17g;alpha_repr=%.17g;"
        "probe_count=%llu;"
        "min_bpc_gain=%.17g;min_retention_bpc_gain=%.17g;"
        "min_absorb_bpc_gain=%.17g;max_bn2=%.17g;bn2_guard_margin=%.17g;"
        "max_kl=%.17g;roundtrip_max_err=%.17g;",
        (unsigned long long)cfg->n_layers,
        (unsigned long long)cfg->d_model,
        (unsigned long long)cfg->n_heads,
        (unsigned long long)cfg->d_ff,
        (unsigned long long)cfg->vocab_size,
        (unsigned long long)cfg->ctx_len,
        (unsigned long long)cfg->teacher_dim,
        (unsigned long long)cfg->steps,
        (unsigned long long)cfg->batch_size,
        (unsigned long long)cfg->teacher_steps,
        (unsigned long long)cfg->warmup_steps,
        (unsigned long long)cfg->seed,
        cfg->lr_max, cfg->lr_min, cfg->weight_decay, cfg->grad_clip,
        cfg->adam_beta1, cfg->adam_beta2, cfg->adam_eps,
        cfg->curvature, cfg->max_norm_ratio, cfg->eps,
        (unsigned long long)cfg->power_iters,
        (unsigned long long)cfg->max_rows,
        (unsigned long long)cfg->target_row_offset,
        cfg->absorb_graft_alpha,
        cfg->temperature, cfg->alpha_kl, cfg->alpha_repr,
        (unsigned long long)cfg->probe_count,
        cfg->min_bpc_gain, cfg->min_retention_bpc_gain,
        cfg->min_absorb_bpc_gain, cfg->max_bn2, cfg->bn2_guard_margin,
        cfg->max_kl, cfg->roundtrip_max_err);
    if (rc != 0) return -1;
    return wubu_wizard_sha256_bytes((const uint8_t *)buf, off, hex);
}

/* ------------------------------------------------------------------------- *
 * Deterministic corpus + teacher shard synthesis
 * ------------------------------------------------------------------------- */

static const char *const WIZARD_WORDS[] = {
    "wubu", "ball", "curve", "tangent", "loop", "plato", "key", "distill",
    "student", "teacher", "shard", "manifold", "geodesic", "token", "batch", "seed"
};
#define WIZARD_N_WORDS (sizeof(WIZARD_WORDS) / sizeof(WIZARD_WORDS[0]))

static void wizard_fill_corpus(uint8_t *buf, size_t len, uint64_t seed)
{
    if (!buf || len == 0u) return;
    uint64_t rng = seed ? seed : UINT64_C(0x5755425557495A);
    size_t pos = 0u;
    while (pos < len) {
        size_t word = (size_t)(wizard_rng(&rng) % WIZARD_N_WORDS);
        const char *w = WIZARD_WORDS[word];
        size_t wl = strlen(w);
        for (size_t i = 0u; i < wl && pos < len; i++) buf[pos++] = (uint8_t)w[i];
        if (pos < len) {
            uint64_t sep_roll = wizard_rng(&rng) % 5u;
            buf[pos++] = (sep_roll == 0u) ? (uint8_t)'\n' : (uint8_t)' ';
        }
    }
}

static int wizard_read_file(const char *path, uint8_t **out, size_t *out_len)
{
    if (!path || !out || !out_len) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return -1; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -1; }
    size_t n = (size_t)sz;
    uint8_t *buf = (uint8_t *)malloc(n ? n : 1u);
    if (!buf) { fclose(fp); return -1; }
    if (n > 0u && fread(buf, 1u, n, fp) != n) {
        free(buf); fclose(fp); return -1;
    }
    fclose(fp);
    *out = buf;
    *out_len = n;
    return 0;
}

static double wizard_shard_value(uint64_t seed, uint64_t row, uint32_t col)
{
    uint64_t rng = seed ^ (row * UINT64_C(0x9E3779B97F4A7C15) + (uint64_t)col);
    double a = wizard_rand01(&rng) * 6.2831853071795864769;
    double b = wizard_rand01(&rng) * 6.2831853071795864769;
    return 0.55 * sin(a) + 0.45 * cos(0.37 * (double)(row + 1u) + b);
}

int wubu_wizard_train_synthesize_shard(const char *path,
                                       const WuBuWizardTrainConfig *cfg,
                                       WuBuShardDtype dtype)
{
    if (!path || !cfg) return -1;
    WuBuConfig scfg;
    if (wubu_wizard_train_config_to_model(cfg, &scfg) != 0) return -1;

    uint32_t dim = (cfg->teacher_dim > 0u) ? cfg->teacher_dim : scfg.d_model;
    if (dim == 0u || scfg.vocab_size == 0u) return -1;
    size_t numel = (size_t)scfg.vocab_size * (size_t)dim;
    float *data = (float *)malloc(numel * sizeof(float));
    if (!data) return -1;
    uint64_t seed = cfg->seed ? cfg->seed : UINT64_C(0x5755425557495A);
    for (uint32_t r = 0u; r < scfg.vocab_size; r++) {
        for (uint32_t c = 0u; c < dim; c++) {
            data[(size_t)r * dim + c] = (float)wizard_shard_value(seed, r, c);
        }
    }
    const char *name = (cfg->teacher_tensor && cfg->teacher_tensor[0])
                     ? cfg->teacher_tensor : "model.embed_tokens.weight";
    uint64_t shape[2] = { (uint64_t)scfg.vocab_size, (uint64_t)dim };
    int rc = wubu_shard_write(path, name, dtype, shape, 2u, data, numel);
    free(data);
    return rc;
}

int wubu_wizard_train_roundtrip_probe(const char *work_dir,
                                      double max_err_threshold,
                                      double *out_max_err,
                                      bool *out_exact)
{
    if (out_max_err) *out_max_err = 0.0;
    if (out_exact) *out_exact = false;
    if (!(max_err_threshold >= 0.0)) return -1;

    const char *dir = (work_dir && work_dir[0]) ? work_dir : "/tmp";
    const WuBuShardDtype dtypes[3] = {
        WUBU_SHARD_DTYPE_F32, WUBU_SHARD_DTYPE_F16, WUBU_SHARD_DTYPE_BF16
    };
    const char *labels[3] = { "f32", "f16", "bf16" };
    uint64_t shape[2] = { 4u, 8u };
    float data[32];
    for (int i = 0; i < 32; i++) {
        int v = (i % 17) - 8;
        data[i] = (float)v * 0.25f; /* exactly representable in F16 and BF16 */
    }

    double worst = 0.0;
    bool all_exact16 = true;
    bool ok = true;
    for (int di = 0; di < 3; di++) {
        char path[512];
        snprintf(path, sizeof(path), "%s/wubu_wizard_rt_%ld_%s.safetensors",
                 dir, (long)getpid(), labels[di]);
        remove(path);
        if (wubu_shard_write(path, "test.tensor", dtypes[di], shape, 2u, data, 32u) != 0) {
            ok = false;
            continue;
        }
        WuBuShard sh;
        if (wubu_shard_load_header(path, &sh) != 0) { remove(path); ok = false; continue; }
        const WuBuShardTensorInfo *ti = wubu_shard_find(&sh, "test.tensor");
        float out[32];
        size_t nread = 0u;
        int rc = ti ? wubu_shard_read_tensor_full(path, &sh, ti, out, 32u, &nread) : -1;
        if (rc != 0 || nread != 32u) {
            wubu_shard_free(&sh);
            remove(path);
            ok = false;
            continue;
        }
        double err = 0.0;
        for (size_t i = 0u; i < 32u; i++) {
            double d = fabs((double)out[i] - (double)data[i]);
            if (d > err) err = d;
        }
        if (err > worst) worst = err;
        if (dtypes[di] != WUBU_SHARD_DTYPE_F32 && err != 0.0) all_exact16 = false;
        if (dtypes[di] == WUBU_SHARD_DTYPE_F32 && err > max_err_threshold) ok = false;
        if (dtypes[di] != WUBU_SHARD_DTYPE_F32 && err != 0.0) ok = false;
        wubu_shard_free(&sh);
        remove(path);
    }

    if (out_max_err) *out_max_err = worst;
    if (out_exact) *out_exact = all_exact16;
    return ok ? 0 : -1;
}

/* ------------------------------------------------------------------------- *
 * Optimizer + training loop helpers
 * ------------------------------------------------------------------------- */

static void wizard_adamw_candidate(float *cand_p, float *cand_m, float *cand_v,
                                   const float *params, const float *m, const float *v,
                                   const double *grad, size_t n,
                                   double lr, double beta1, double beta2,
                                   double eps, double weight_decay, uint64_t step)
{
    double bc1 = 1.0 - pow(beta1, (double)step);
    double bc2 = 1.0 - pow(beta2, (double)step);
    if (!(bc1 > 0.0)) bc1 = 1.0;
    if (!(bc2 > 0.0)) bc2 = 1.0;
    for (size_t i = 0u; i < n; i++) {
        double g = grad[i];
        if (!isfinite(g)) g = 0.0;
        double mi = beta1 * (double)m[i] + (1.0 - beta1) * g;
        double vi = beta2 * (double)v[i] + (1.0 - beta2) * g * g;
        cand_m[i] = (float)mi;
        cand_v[i] = (float)vi;
        double mhat = mi / bc1;
        double vhat = vi / bc2;
        double p = (double)params[i];
        p -= lr * (mhat / (sqrt(vhat) + eps) + weight_decay * p);
        cand_p[i] = (float)p;
    }
}

static double wizard_grad_norm(const double *grad, size_t n)
{
    double s2 = 0.0;
    for (size_t i = 0u; i < n; i++) s2 += grad[i] * grad[i];
    return sqrt(s2);
}

static void wizard_grad_clip(double *grad, size_t n, double clip)
{
    if (!(clip > 0.0)) return;
    double gn = wizard_grad_norm(grad, n);
    if (gn > clip && gn > 0.0) {
        double s = clip / gn;
        for (size_t i = 0u; i < n; i++) grad[i] *= s;
    }
}

static double wizard_curvature(const WuBuModel *m, const WuBuWizardTrainConfig *cfg)
{
    if (cfg->curvature > 0.0 && isfinite(cfg->curvature)) return cfg->curvature;
    double c = wubu_layer_curvature(m, 0u);
    if (!(c > 0.0) || !isfinite(c)) c = 1.0;
    return c;
}

static double wizard_embedding_max_bn2(const WuBuModel *m, double c)
{
    const size_t V = (size_t)m->cfg.vocab_size;
    const size_t D = (size_t)m->cfg.d_model;
    const float *emb = m->params + m->off_emb;
    double worst = 0.0;
    for (size_t v = 0u; v < V; v++) {
        double n2 = 0.0;
        for (size_t j = 0u; j < D; j++) {
            double x = (double)emb[v * D + j];
            n2 += x * x;
        }
        double bn2 = c * n2;
        if (bn2 > worst) worst = bn2;
    }
    return worst;
}

static int wizard_clamp_embeddings(WuBuModel *m, double c, double ratio, double eps)
{
    const size_t V = (size_t)m->cfg.vocab_size;
    const size_t D = (size_t)m->cfg.d_model;
    float *emb = m->params + m->off_emb;
    double *row = (double *)malloc(D * sizeof(double));
    if (!row) return -1;
    for (size_t v = 0u; v < V; v++) {
        for (size_t j = 0u; j < D; j++) row[j] = (double)emb[v * D + j];
        if (wubu_absorb_clamp(row, (uint32_t)D, c, ratio, eps) != 0) {
            free(row);
            return -1;
        }
        for (size_t j = 0u; j < D; j++) emb[v * D + j] = (float)row[j];
    }
    free(row);
    return 0;
}

static int wizard_eval_bpc(const WuBuModel *m, const uint8_t *data, size_t len,
                           double *out_bpc, double *out_max_bn2)
{
    if (!m || !data || len < (size_t)m->cfg.ctx_len + 2u) return -1;
    WuBuEvalStats ev;
    memset(&ev, 0, sizeof(ev));
    if (wubu_eval_bytes(m, data, len, 64, &ev) != 0) return -1;
    if (!isfinite(ev.bpc) || ev.bpc <= 0.0) return -1;
    if (!isfinite(ev.max_ball_norm2)) return -1;
    *out_bpc = ev.bpc;
    if (out_max_bn2) *out_max_bn2 = ev.max_ball_norm2;
    return 0;
}

/* Backtracking AdamW commit: never commits a state whose probe ball norm
 * reaches cfg->max_bn2. Returns 0 accepted, 1 skipped, -1 error. */
static int wizard_commit_step(WuBuModel *m, const double *grad,
                              float *opt_m, float *opt_v,
                              float *cand_p, float *cand_m, float *cand_v,
                              const WuBuWizardTrainConfig *cfg,
                              double base_lr, uint64_t step,
                              const uint8_t *train, size_t train_len,
                              const uint8_t *val, size_t val_len,
                              double *out_bn2)
{
    size_t seq_len = m->cfg.ctx_len;
    double test_lr = base_lr;
    for (int attempt = 0; attempt < 8; attempt++) {
        wizard_adamw_candidate(cand_p, cand_m, cand_v, m->params, opt_m, opt_v,
                               grad, m->n_params, test_lr, cfg->adam_beta1,
                               cfg->adam_beta2, cfg->adam_eps, cfg->weight_decay, step);
        double c = wizard_curvature(m, cfg);
        float *orig = m->params;
        m->params = cand_p;
        int rc = wizard_clamp_embeddings(m, c, cfg->max_norm_ratio, cfg->eps);
        double probe_bn2 = 0.0;
        if (rc == 0 && val && val_len >= seq_len + 2u) {
            WuBuEvalStats ev;
            memset(&ev, 0, sizeof(ev));
            int nprobe = 64;
            if (wubu_eval_bytes(m, val, val_len, nprobe, &ev) != 0) rc = -1;
            else if (!isfinite(ev.max_ball_norm2)) rc = -1;
            else probe_bn2 = ev.max_ball_norm2;
        }
        if (rc == 0 && train && train_len >= seq_len + 2u) {
            double b = 0.0;
            if (wubu_probe_geometric_bn2(m, train, seq_len, &b) != 0 || !isfinite(b)) {
                rc = -1;
            } else if (b > probe_bn2) {
                probe_bn2 = b;
            }
        }
        m->params = orig;
        if (rc != 0) return -1;
        double guard_limit = cfg->max_bn2 - cfg->bn2_guard_margin;
        if (!(guard_limit > 0.0)) guard_limit = cfg->max_bn2;
        if (probe_bn2 < guard_limit) {
            memcpy(orig, cand_p, m->n_params * sizeof(float));
            memcpy(opt_m, cand_m, m->n_params * sizeof(float));
            memcpy(opt_v, cand_v, m->n_params * sizeof(float));
            if (out_bn2) *out_bn2 = probe_bn2;
            return 0;
        }
        test_lr *= 0.5;
    }
    if (out_bn2) *out_bn2 = 0.0;
    return 1;
}

static int wizard_train_plain(WuBuModel *m, const uint8_t *train, size_t train_len,
                              const WuBuWizardTrainConfig *cfg, size_t steps,
                              uint64_t seed, double *out_max_bn2)
{
    if (!m || !train || cfg->batch_size == 0u) return -1;
    size_t seq_len = m->cfg.ctx_len;
    if (train_len <= seq_len + 1u) return -1;

    float *opt_m = (float *)calloc(m->n_params, sizeof(float));
    float *opt_v = (float *)calloc(m->n_params, sizeof(float));
    float *cand_p = (float *)malloc(m->n_params * sizeof(float));
    float *cand_m = (float *)malloc(m->n_params * sizeof(float));
    float *cand_v = (float *)malloc(m->n_params * sizeof(float));
    double *grad = (double *)calloc(m->n_params, sizeof(double));
    if (!opt_m || !opt_v || !cand_p || !cand_m || !cand_v || !grad) {
        free(opt_m); free(opt_v); free(cand_p); free(cand_m); free(cand_v); free(grad);
        return -1;
    }
    uint64_t rng = seed ? seed : UINT64_C(0x5755425557495A);
    double worst = 0.0;
    int rc = 0;
    for (size_t s = 0u; s < steps && rc == 0; s++) {
        memset(grad, 0, m->n_params * sizeof(double));
        for (uint32_t b = 0u; b < cfg->batch_size; b++) {
            size_t max_off = train_len - seq_len - 1u;
            size_t off = (size_t)(wizard_rng(&rng) % (uint64_t)(max_off + 1u));
            double bn2 = 0.0;
            double loss = wubu_seq_forward_backward(m, train + off, seq_len, grad, &bn2);
            if (!isfinite(loss) || !isfinite(bn2)) { rc = -1; break; }
            if (bn2 > worst) worst = bn2;
            if (bn2 >= cfg->max_bn2) { rc = -1; break; }
        }
        if (rc != 0) break;
        double inv_b = 1.0 / (double)cfg->batch_size;
        for (size_t i = 0u; i < m->n_params; i++) grad[i] *= inv_b;
        wizard_grad_clip(grad, m->n_params, cfg->grad_clip);
        double lr = wubu_lr_warmup_cosine((int)s, (int)cfg->warmup_steps,
                                          (int)(steps ? steps : 1u),
                                          cfg->lr_max, cfg->lr_min);
        double step_bn2 = 0.0;
        int crc = wizard_commit_step(m, grad, opt_m, opt_v, cand_p, cand_m, cand_v,
                                     cfg, lr, (uint64_t)s + 1u, train, train_len,
                                     NULL, 0u, &step_bn2);
        if (crc < 0) { rc = -1; break; }
        if (crc == 0 && step_bn2 > worst) worst = step_bn2;
        double c = wizard_curvature(m, cfg);
        double emb_bn2 = wizard_embedding_max_bn2(m, c);
        if (emb_bn2 > worst) worst = emb_bn2;
        if (emb_bn2 >= cfg->max_bn2) { rc = -1; break; }
    }
    if (out_max_bn2) *out_max_bn2 = worst;
    free(opt_m); free(opt_v); free(cand_p); free(cand_m); free(cand_v); free(grad);
    return rc;
}

static int wizard_train_distill(WuBuModel *student, const WuBuModel *teacher,
                                const uint8_t *train, size_t train_len,
                                const uint8_t *val, size_t val_len,
                                const WuBuWizardTrainConfig *cfg,
                                double *out_max_bn2, double *out_final_loss)
{
    size_t seq_len = student->cfg.ctx_len;
    if (train_len <= seq_len + 1u) return -1;

    WuBuDistillConfig dcfg;
    wubu_distill_default_cfg(&dcfg);
    dcfg.alpha = cfg->alpha_kl;
    dcfg.temperature = cfg->temperature;
    dcfg.curvature = wizard_curvature(student, cfg);
    dcfg.infonce = 0.0;
    if (wubu_model_distill_attach(student, teacher, &dcfg) != 0) return -1;

    float *opt_m = (float *)calloc(student->n_params, sizeof(float));
    float *opt_v = (float *)calloc(student->n_params, sizeof(float));
    float *cand_p = (float *)malloc(student->n_params * sizeof(float));
    float *cand_m = (float *)malloc(student->n_params * sizeof(float));
    float *cand_v = (float *)malloc(student->n_params * sizeof(float));
    double *grad = (double *)calloc(student->n_params, sizeof(double));
    float *scratch = NULL;
    size_t scratch_cap = 0u;
    if (!opt_m || !opt_v || !cand_p || !cand_m || !cand_v || !grad) {
        free(opt_m); free(opt_v); free(cand_p); free(cand_m); free(cand_v);
        free(grad);
        wubu_model_distill_detach(student);
        return -1;
    }

    uint64_t rng = cfg->seed ? cfg->seed : UINT64_C(0x5755425557495A);
    double worst = 0.0;
    double last_loss = 0.0;
    int rc = 0;
    for (size_t s = 0u; s < cfg->steps && rc == 0; s++) {
        memset(grad, 0, student->n_params * sizeof(double));
        double step_loss = 0.0;
        for (uint32_t b = 0u; b < cfg->batch_size; b++) {
            size_t max_off = train_len - seq_len - 1u;
            size_t off = (size_t)(wizard_rng(&rng) % (uint64_t)(max_off + 1u));
            double bn2 = 0.0;
            double loss = wubu_seq_distill_grad(student, train + off, seq_len,
                                                student->cfg.n_loops ? student->cfg.n_loops : 1u,
                                                grad, &bn2, 0.0, &scratch, &scratch_cap);
            if (!isfinite(loss) || !isfinite(bn2)) { rc = -1; break; }
            if (bn2 > worst) worst = bn2;
            if (bn2 >= cfg->max_bn2) { rc = -1; break; }
            step_loss += loss;
        }
        if (rc != 0) break;
        double inv_b = 1.0 / (double)cfg->batch_size;
        for (size_t i = 0u; i < student->n_params; i++) grad[i] *= inv_b;
        wizard_grad_clip(grad, student->n_params, cfg->grad_clip);
        double lr = wubu_lr_warmup_cosine((int)s, (int)cfg->warmup_steps,
                                          (int)(cfg->steps ? cfg->steps : 1u),
                                          cfg->lr_max, cfg->lr_min);
        double step_bn2 = 0.0;
        int crc = wizard_commit_step(student, grad, opt_m, opt_v, cand_p, cand_m, cand_v,
                                     cfg, lr, (uint64_t)s + 1u, train, train_len,
                                     val, val_len, &step_bn2);
        if (crc < 0) { rc = -1; break; }
        if (crc == 0 && step_bn2 > worst) worst = step_bn2;
        double c = wizard_curvature(student, cfg);
        double emb_bn2 = wizard_embedding_max_bn2(student, c);
        if (emb_bn2 > worst) worst = emb_bn2;
        if (emb_bn2 >= cfg->max_bn2) { rc = -1; break; }
        last_loss = step_loss * inv_b;
    }

    if (out_max_bn2) *out_max_bn2 = worst;
    if (out_final_loss) *out_final_loss = last_loss;
    free(opt_m); free(opt_v); free(cand_p); free(cand_m); free(cand_v);
    free(grad); free(scratch);
    wubu_model_distill_detach(student);
    return rc;
}

static int wizard_measure_alignment_kl(const WuBuModel *student,
                                       const WuBuModel *teacher,
                                       const WuBuWizardTrainConfig *cfg,
                                       const uint8_t *val, size_t val_len,
                                       double *out_kl)
{
    if (out_kl) *out_kl = 0.0;
    if (!student || !teacher || !val) return -1;
    uint32_t V = student->cfg.vocab_size;
    if (V == 0u || V != teacher->cfg.vocab_size) return -1;
    size_t seq_len = student->cfg.ctx_len;
    if (val_len <= seq_len + 1u) return -1;

    size_t n = cfg->probe_count ? cfg->probe_count : 1u;
    size_t available = (val_len - seq_len) / 1u;
    if (available == 0u) return -1;
    if (n > available) n = available;
    if (n > 64u) n = 64u;
    size_t stride = (available > 1u) ? (available - 1u) / (n > 1u ? n - 1u : 1u) : 1u;
    if (stride == 0u) stride = 1u;

    double *zs = (double *)malloc(n * (size_t)V * sizeof(double));
    double *zt = (double *)malloc(n * (size_t)V * sizeof(double));
    float *ls = (float *)malloc((size_t)V * sizeof(float));
    float *lt = (float *)malloc((size_t)V * sizeof(float));
    if (!zs || !zt || !ls || !lt) {
        free(zs); free(zt); free(ls); free(lt);
        return -1;
    }

    int rc = 0;
    for (size_t i = 0u; i < n && rc == 0; i++) {
        size_t off = i * stride;
        if (off + seq_len >= val_len) off = val_len - seq_len - 1u;
        if (wubu_seq_logits(student, val + off, seq_len,
                            student->cfg.n_loops ? student->cfg.n_loops : 1u, ls) != 0 ||
            wubu_seq_logits(teacher, val + off, seq_len,
                            teacher->cfg.n_loops ? teacher->cfg.n_loops : 1u, lt) != 0) {
            rc = -1;
            break;
        }
        for (uint32_t j = 0u; j < V; j++) {
            if (!isfinite(ls[j]) || !isfinite(lt[j])) { rc = -1; break; }
            zs[i * V + j] = (double)ls[j];
            zt[i * V + j] = (double)lt[j];
        }
    }

    if (rc == 0) {
        WuBuAbsorbDistillCfg dcfg;
        wubu_absorb_distill_default_cfg(&dcfg);
        dcfg.curvature = wizard_curvature(student, cfg);
        dcfg.temperature = 1.0;
        dcfg.alpha_repr = cfg->alpha_repr;
        dcfg.alpha_kl = 1.0;
        dcfg.eps = cfg->eps;
        WuBuAbsorbDistillTeacher tv[1];
        memset(tv, 0, sizeof(tv));
        tv[0].logits = zt;
        double kl = 0.0;
        double loss = wubu_absorb_distill_grad(&dcfg, n, 0u, V, NULL, zs, tv, NULL, 1u,
                                               NULL, NULL, NULL, &kl);
        if (!isfinite(loss) || !isfinite(kl) || kl < 0.0) rc = -1;
        else *out_kl = kl;
    }

    free(zs); free(zt); free(ls); free(lt);
    return rc;
}

/* Absorption trust-region guard: the teacher slice must not regress the
 * loaded student.  The post-absorption student is probed on the training
 * corpus; when it scores worse than the pre-absorption student the embedding
 * table is rolled back so the distillation loop starts from the untouched
 * student.  Returns 0 when the absorption is kept, 1 when it is rejected,
 * -1 on error. */
static int wizard_absorb_guard(WuBuModel *m,
                               const float *emb_before,
                               const uint8_t *train, size_t train_len,
                               const WuBuWizardTrainConfig *cfg,
                               WuBuWizardTrainReport *report)
{
    const size_t emb_n = (size_t)m->cfg.vocab_size * (size_t)m->cfg.d_model;
    float *emb = m->params + m->off_emb;
    float *emb_after = (float *)malloc(emb_n * sizeof(float));
    if (!emb_after) return -1;
    memcpy(emb_after, emb, emb_n * sizeof(float));

    memcpy(emb, emb_before, emb_n * sizeof(float));
    double before_bpc = 0.0;
    if (wizard_eval_bpc(m, train, train_len, &before_bpc, NULL) != 0) {
        free(emb_after);
        return -1;
    }
    memcpy(emb, emb_after, emb_n * sizeof(float));
    double after_bpc = 0.0;
    if (wizard_eval_bpc(m, train, train_len, &after_bpc, NULL) != 0) {
        free(emb_after);
        return -1;
    }
    free(emb_after);
    if (after_bpc <= before_bpc) return 0;

    memcpy(emb, emb_before, emb_n * sizeof(float));
    if (report) {
        report->rows_absorbed = 0u;
        report->absorb_max_bn2 =
            wizard_embedding_max_bn2(m, wizard_curvature(m, cfg));
    }
    return 1;
}

/* ------------------------------------------------------------------------- *
 * Absorption
 * ------------------------------------------------------------------------- */

int wubu_wizard_train_absorb(WuBuModel *student,
                              const WuBuWizardTrainConfig *cfg,
                              WuBuWizardTrainReport *report)
{
    if (!student || !student->params || !cfg || !cfg->teacher_path) return -1;
    WuBuShard shard;
    memset(&shard, 0, sizeof(shard));
    if (wubu_shard_load_header(cfg->teacher_path, &shard) != 0) return -1;

    const char *tname = (cfg->teacher_tensor && cfg->teacher_tensor[0])
                      ? cfg->teacher_tensor : "model.embed_tokens.weight";
    const WuBuShardTensorInfo *ti = wubu_shard_find(&shard, tname);
    if (!ti) { wubu_shard_free(&shard); return -1; }

    WuBuMotherSeedCfg mcfg;
    wubu_mother_seed_default_cfg(&mcfg);
    mcfg.curvature = cfg->curvature;
    mcfg.max_norm_ratio = cfg->max_norm_ratio;
    mcfg.seed = (uint32_t)(cfg->seed & 0xFFFFFFFFu);
    mcfg.power_iters = cfg->power_iters;
    mcfg.target_row_offset = cfg->target_row_offset;
    mcfg.max_rows = cfg->max_rows;
    mcfg.graft_alpha = cfg->absorb_graft_alpha;

    WuBuMotherSeedReport mrep;
    memset(&mrep, 0, sizeof(mrep));
    int rc = wubu_plato_absorb_mother_seed_slice(student, cfg->teacher_path,
                                                 &shard, ti, 0u, 0u, &mcfg, &mrep);
    wubu_shard_free(&shard);
    if (rc != 0) return -1;

    if (report) {
        report->teacher_rows = mrep.rows_in;
        report->dim_in = mrep.dim_in;
        report->dim_out = mrep.dim_out;
        report->rows_absorbed = mrep.rows_written;
        report->spectral_energy = mrep.spectral_energy;
        report->cosine_corr = mrep.cosine_corr;
        report->absorb_max_bn2 = mrep.max_bn2;
        report->absorb_mean_norm = mrep.mean_norm;
        report->curvature = mrep.curvature;
    }
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Checkpoint reload verification
 * ------------------------------------------------------------------------- */

static int wizard_verify_reload(const WuBuModel *student, const char *path,
                                uint64_t *out_params, bool *out_byte_exact)
{
    if (out_params) *out_params = 0u;
    if (out_byte_exact) *out_byte_exact = false;
    if (!student || !path || !path[0]) return -1;

    WuBuModel reloaded;
    memset(&reloaded, 0, sizeof(reloaded));
    if (wubu_load(&reloaded, path) != 0) return -1;

    bool same_params = (reloaded.n_params == student->n_params) &&
                       (reloaded.n_params > 0u) &&
                       (memcmp(reloaded.params, student->params,
                               student->n_params * sizeof(float)) == 0);
    bool same_cfg = (wubu_config_fingerprint(&reloaded.cfg) ==
                     wubu_config_fingerprint(&student->cfg));

    bool byte_exact = false;
    char resave[512];
    resave[0] = '\0';
    int n = snprintf(resave, sizeof(resave), "%s.resave", path);
    if (n > 0 && (size_t)n < sizeof(resave) && same_params && same_cfg) {
        if (wubu_save(&reloaded, resave, false) == 0) {
            FILE *a = fopen(path, "rb");
            FILE *b = fopen(resave, "rb");
            if (a && b) {
                byte_exact = true;
                int ca;
                int cb;
                do {
                    ca = fgetc(a);
                    cb = fgetc(b);
                    if (ca != cb) { byte_exact = false; break; }
                } while (ca != EOF);
            }
            if (a) fclose(a);
            if (b) fclose(b);
        }
        remove(resave);
    }

    if (out_params) *out_params = (uint64_t)reloaded.n_params;
    if (out_byte_exact) *out_byte_exact = byte_exact;
    wubu_free(&reloaded);
    return (same_params && same_cfg && byte_exact) ? 0 : -1;
}

/* ------------------------------------------------------------------------- *
 * Full wizard-native run
 * ------------------------------------------------------------------------- */

int wubu_wizard_train_run(const WuBuWizardTrainConfig *cfg,
                          WuBuWizardTrainReport *report)
{
    WuBuWizardTrainReport local;
    memset(&local, 0, sizeof(local));
    local.status = -1;
    wizard_digest_zero(local.train_sha256);
    wizard_digest_zero(local.val_sha256);
    wizard_digest_zero(local.teacher_sha256);
    wizard_digest_zero(local.warm_start_sha256);
    wizard_digest_zero(local.checkpoint_sha256);
    wizard_digest_zero(local.config_sha256);
    local.trace_head[0] = '\0';
    if (!cfg) return -1;
    if (cfg->steps == 0u || cfg->batch_size == 0u || cfg->steps > 100000u) return -1;
    if (!(cfg->min_bpc_gain >= 0.0) || !(cfg->min_retention_bpc_gain >= 0.0) ||
        !isfinite(cfg->min_absorb_bpc_gain) ||
        !(cfg->max_bn2 > 0.0) || cfg->max_bn2 >= 1.0) return -1;
    if (!(cfg->max_kl >= 0.0) || !(cfg->roundtrip_max_err >= 0.0)) return -1;
    if (!isfinite(cfg->absorb_graft_alpha) ||
        cfg->absorb_graft_alpha < 0.0 || cfg->absorb_graft_alpha > 1.0) return -1;

    WuBuConfig scfg;
    if (wubu_wizard_train_config_to_model(cfg, &scfg) != 0) {
        if (report) *report = local;
        return -1;
    }

    if (cfg->trace_head && cfg->trace_head[0]) {
        if (!wizard_hex_digest_valid(cfg->trace_head)) {
            if (report) *report = local;
            return -1;
        }
        memcpy(local.trace_head, cfg->trace_head, WUBU_WIZARD_DIGEST_HEX_CHARS);
        local.trace_head[WUBU_WIZARD_DIGEST_HEX_CHARS] = '\0';
        wizard_hex_lower(local.trace_head);
    }
    if (wubu_wizard_config_sha256(cfg, local.config_sha256) != 0) {
        if (report) *report = local;
        return -1;
    }

    /* Corpus: explicit files when provided, deterministic synthesis otherwise. */
    uint8_t *train = NULL;
    uint8_t *val = NULL;
    size_t train_len = 0u;
    size_t val_len = 0u;
    if (cfg->train_path && cfg->train_path[0]) {
        if (wizard_read_file(cfg->train_path, &train, &train_len) != 0) goto cleanup;
        if (wubu_wizard_sha256_bytes(train, train_len, local.train_sha256) != 0) {
            goto cleanup;
        }
    } else {
        train_len = 8192u;
        train = (uint8_t *)malloc(train_len);
        if (!train) goto cleanup;
        wizard_fill_corpus(train, train_len, cfg->seed ^ UINT64_C(0xA1B2C3D4E5F60718));
        local.train_synthetic = true;
        wizard_digest_zero(local.train_sha256);
    }
    if (cfg->val_path && cfg->val_path[0]) {
        if (wizard_read_file(cfg->val_path, &val, &val_len) != 0) goto cleanup;
        if (wubu_wizard_sha256_bytes(val, val_len, local.val_sha256) != 0) goto cleanup;
    } else {
        val_len = 2048u;
        val = (uint8_t *)malloc(val_len);
        if (!val) goto cleanup;
        wizard_fill_corpus(val, val_len, cfg->seed ^ UINT64_C(0x0F1E2D3C4B5A6978));
        local.val_synthetic = true;
        wizard_digest_zero(local.val_sha256);
    }

    /* Teacher shard and warm-start checkpoint digests (exact file bytes). */
    if (cfg->teacher_path && cfg->teacher_path[0]) {
        if (wubu_wizard_sha256_file(cfg->teacher_path, local.teacher_sha256) != 0) {
            goto cleanup;
        }
    }
    if (cfg->warm_start_path && cfg->warm_start_path[0]) {
        if (wubu_wizard_sha256_file(cfg->warm_start_path,
                                    local.warm_start_sha256) != 0) {
            goto cleanup;
        }
    }

    /* Random-init control: identical config + seed, untouched. */
    WuBuModel control;
    memset(&control, 0, sizeof(control));
    if (wubu_init(&control, &scfg, cfg->seed) != 0) goto cleanup;
    double control_bpc = 0.0;
    if (wizard_eval_bpc(&control, val, val_len, &control_bpc, NULL) != 0) {
        wubu_free(&control);
        goto cleanup;
    }
    wubu_free(&control);
    local.control_bpc = control_bpc;

    /* Tiny deterministic synthetic teacher trained on the same corpus. */
    WuBuModel teacher;
    memset(&teacher, 0, sizeof(teacher));
    uint64_t teacher_seed = cfg->seed ^ UINT64_C(0x7E57C0DE5EED1234);
    if (wubu_init(&teacher, &scfg, teacher_seed) != 0) goto cleanup;
    double teacher_bn2 = 0.0;
    if (cfg->teacher_steps > 0u && cfg->teacher_steps < 100000u) {
        if (wizard_train_plain(&teacher, train, train_len, cfg, cfg->teacher_steps,
                               teacher_seed ^ UINT64_C(0x1F3D5B79), &teacher_bn2) != 0) {
            wubu_free(&teacher);
            goto cleanup;
        }
    }
    if (teacher_bn2 > local.max_bn2) local.max_bn2 = teacher_bn2;
    if (local.max_bn2 >= cfg->max_bn2) { wubu_free(&teacher); goto cleanup; }

    /* Student: same init as control, optionally warm-started. */
    WuBuModel student;
    memset(&student, 0, sizeof(student));
    if (cfg->warm_start_path && cfg->warm_start_path[0]) {
        if (wubu_load(&student, cfg->warm_start_path) != 0) {
            wubu_free(&teacher);
            goto cleanup;
        }
    } else if (wubu_init(&student, &scfg, cfg->seed) != 0) {
        wubu_free(&teacher);
        goto cleanup;
    }

    /* Pre-absorption baseline: evaluate the student as loaded (warm-started
     * checkpoint or fresh random init) before absorption mutates its weights. */
    double base_bpc = 0.0;
    if (wizard_eval_bpc(&student, val, val_len, &base_bpc, NULL) != 0) {
        wubu_free(&student); wubu_free(&teacher);
        goto cleanup;
    }
    local.base_bpc = base_bpc;

    /* 1. Absorb the teacher shard into the student's interior Poincare ball. */
    if (cfg->teacher_path && cfg->teacher_path[0]) {
        const size_t guard_emb_n = (size_t)student.cfg.vocab_size *
                                   (size_t)student.cfg.d_model;
        float *emb_before = (float *)malloc(guard_emb_n * sizeof(float));
        if (!emb_before) { wubu_free(&student); wubu_free(&teacher); goto cleanup; }
        memcpy(emb_before, student.params + student.off_emb,
               guard_emb_n * sizeof(float));
        char repo_before[sizeof(student.mother_seed_repo)];
        char license_before[sizeof(student.mother_seed_license)];
        uint32_t tensors_before = student.mother_seed_tensors_absorbed;
        float energy_before = student.mother_seed_spectral_energy;
        memcpy(repo_before, student.mother_seed_repo, sizeof(repo_before));
        memcpy(license_before, student.mother_seed_license, sizeof(license_before));

        if (wubu_wizard_train_absorb(&student, cfg, &local) != 0) {
            free(emb_before);
            wubu_free(&student); wubu_free(&teacher);
            goto cleanup;
        }
        int guard = wizard_absorb_guard(&student, emb_before, train, train_len,
                                        cfg, &local);
        free(emb_before);
        if (guard < 0) {
            wubu_free(&student); wubu_free(&teacher);
            goto cleanup;
        }
        if (guard == 1) {
            memcpy(student.mother_seed_repo, repo_before, sizeof(repo_before));
            memcpy(student.mother_seed_license, license_before, sizeof(license_before));
            student.mother_seed_tensors_absorbed = tensors_before;
            student.mother_seed_spectral_energy = energy_before;
        }
        if (!isfinite(local.absorb_max_bn2)) {
            wubu_free(&student); wubu_free(&teacher);
            goto cleanup;
        }
        if (local.absorb_max_bn2 > local.max_bn2) local.max_bn2 = local.absorb_max_bn2;
        if (local.absorb_max_bn2 >= cfg->max_bn2) {
            wubu_free(&student); wubu_free(&teacher);
            goto cleanup;
        }
    }

    /* Evaluate the absorbed (pre-distillation) student. */
    double absorbed_bpc = 0.0;
    if (wizard_eval_bpc(&student, val, val_len, &absorbed_bpc, NULL) != 0) {
        wubu_free(&student); wubu_free(&teacher);
        goto cleanup;
    }
    local.absorbed_bpc = absorbed_bpc;
    local.absorb_bpc_gain = local.base_bpc - local.absorbed_bpc;

    /* 2. Starting alignment KL (only meaningful with a teacher). */
    double kl0 = 0.0;
    if (wizard_measure_alignment_kl(&student, &teacher, cfg, val, val_len, &kl0) != 0) {
        wubu_free(&student); wubu_free(&teacher);
        goto cleanup;
    }
    local.initial_kl = kl0;

    /* 3. Distillation step loop. */
    double loop_bn2 = 0.0;
    double final_loss = 0.0;
    if (wizard_train_distill(&student, &teacher, train, train_len,
                             val, val_len, cfg, &loop_bn2, &final_loss) != 0) {
        wubu_free(&student); wubu_free(&teacher);
        goto cleanup;
    }
    if (loop_bn2 > local.max_bn2) local.max_bn2 = loop_bn2;
    if (local.max_bn2 >= cfg->max_bn2) {
        wubu_free(&student); wubu_free(&teacher);
        goto cleanup;
    }
    local.final_train_loss = final_loss;

    /* 4. Held-out student BPC + mean alignment KL. */
    double student_bpc = 0.0;
    if (wizard_eval_bpc(&student, val, val_len, &student_bpc, &loop_bn2) != 0) {
        wubu_free(&student); wubu_free(&teacher);
        goto cleanup;
    }
    if (loop_bn2 > local.max_bn2) local.max_bn2 = loop_bn2;
    if (local.max_bn2 >= cfg->max_bn2) {
        wubu_free(&student); wubu_free(&teacher);
        goto cleanup;
    }
    local.student_bpc = student_bpc;
    local.bpc_gain = local.control_bpc - student_bpc;
    local.retention_bpc_gain = local.absorbed_bpc - student_bpc;

    double kl_final = 0.0;
    if (wizard_measure_alignment_kl(&student, &teacher, cfg, val, val_len, &kl_final) != 0) {
        wubu_free(&student); wubu_free(&teacher);
        goto cleanup;
    }
    local.mean_kl = kl_final;
    local.steps_run = cfg->steps;

    /* 5. Save and verify byte-exact reload through the .wubu loader. */
    if (cfg->save_path && cfg->save_path[0]) {
        if (wubu_save(&student, cfg->save_path, false) != 0) {
            wubu_free(&student); wubu_free(&teacher);
            goto cleanup;
        }
        if (wizard_verify_reload(&student, cfg->save_path,
                                 &local.reloaded_params, &local.byte_exact_reload) != 0) {
            wubu_free(&student); wubu_free(&teacher);
            goto cleanup;
        }
        if (wubu_wizard_sha256_file(cfg->save_path,
                                    local.checkpoint_sha256) != 0) {
            wubu_free(&student); wubu_free(&teacher);
            goto cleanup;
        }
    } else {
        local.byte_exact_reload = true;
        local.reloaded_params = (uint64_t)student.n_params;
    }

    /* 6. Safetensors round-trip probe. */
    double rt_err = 0.0;
    bool rt_exact = false;
    if (wubu_wizard_train_roundtrip_probe(NULL, cfg->roundtrip_max_err,
                                          &rt_err, &rt_exact) != 0) {
        wubu_free(&student); wubu_free(&teacher);
        goto cleanup;
    }
    local.roundtrip_max_err = rt_err;
    local.roundtrip_exact = rt_exact;

    wubu_free(&student);
    wubu_free(&teacher);

    /* 7. Hard numeric gates (fail loudly). */
    bool all_finite = isfinite(local.control_bpc) && isfinite(local.base_bpc) &&
                      isfinite(local.student_bpc) &&
                      isfinite(local.bpc_gain) && isfinite(local.absorb_bpc_gain) &&
                      isfinite(local.retention_bpc_gain) &&
                      isfinite(local.max_bn2) &&
                      isfinite(local.mean_kl) && isfinite(local.initial_kl) &&
                      isfinite(local.absorbed_bpc) && isfinite(local.final_train_loss) &&
                      isfinite(local.roundtrip_max_err);
    if (!all_finite) goto cleanup;
    if (local.nan_inf_count != 0u) goto cleanup;
    if (local.max_bn2 >= cfg->max_bn2) goto cleanup;
    if (local.bpc_gain < cfg->min_bpc_gain) goto cleanup;
    if (local.absorb_bpc_gain < cfg->min_absorb_bpc_gain) goto cleanup;
    if (local.retention_bpc_gain < cfg->min_retention_bpc_gain) goto cleanup;
    if (local.mean_kl > cfg->max_kl) goto cleanup;
    if (local.roundtrip_max_err > cfg->roundtrip_max_err) goto cleanup;
    if (!local.roundtrip_exact) goto cleanup;
    if (!local.byte_exact_reload) goto cleanup;

    local.status = 0;
    if (report) *report = local;
    free(train);
    free(val);
    return 0;

cleanup:
    free(train);
    free(val);
    if (report) *report = local;
    return -1;
}

/* ------------------------------------------------------------------------- *
 * Training receipt: deterministic write + fail-closed offline verification
 * ------------------------------------------------------------------------- */

enum {
    WIZ_RECEIPT_SCHEMA            = 1u << 0,
    WIZ_RECEIPT_STATUS            = 1u << 1,
    WIZ_RECEIPT_SEED              = 1u << 2,
    WIZ_RECEIPT_CONTROL_BPC       = 1u << 3,
    WIZ_RECEIPT_BASE_BPC          = 1u << 4,
    WIZ_RECEIPT_ABSORB_BPC_GAIN   = 1u << 5,
    WIZ_RECEIPT_ABSORBED_BPC      = 1u << 6,
    WIZ_RECEIPT_STUDENT_BPC       = 1u << 7,
    WIZ_RECEIPT_BPC_GAIN          = 1u << 8,
    WIZ_RECEIPT_RETENTION_GAIN    = 1u << 9,
    WIZ_RECEIPT_TRAIN_SYNTHETIC   = 1u << 10,
    WIZ_RECEIPT_VAL_SYNTHETIC     = 1u << 11,
    WIZ_RECEIPT_TRAIN_SHA256      = 1u << 12,
    WIZ_RECEIPT_VAL_SHA256        = 1u << 13,
    WIZ_RECEIPT_TEACHER_SHA256    = 1u << 14,
    WIZ_RECEIPT_WARM_START_SHA256 = 1u << 15,
    WIZ_RECEIPT_CHECKPOINT_SHA256 = 1u << 16,
    WIZ_RECEIPT_CONFIG_SHA256     = 1u << 17,
    WIZ_RECEIPT_TRACE_HEAD        = 1u << 18,
    WIZ_RECEIPT_ALL               = (1u << 19) - 1u
};

typedef struct {
    char schema[32];
    long long status;
    unsigned long long seed;
    double control_bpc;
    double base_bpc;
    double absorb_bpc_gain;
    double absorbed_bpc;
    double student_bpc;
    double bpc_gain;
    double retention_bpc_gain;
    int train_synthetic;
    int val_synthetic;
    char train_sha256[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u];
    char val_sha256[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u];
    char teacher_sha256[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u];
    char warm_start_sha256[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u];
    char checkpoint_sha256[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u];
    char config_sha256[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u];
    char trace_head[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u];
    uint32_t seen;
} WizardReceipt;

int wubu_wizard_train_write_receipt(const WuBuWizardTrainConfig *cfg,
                                    const WuBuWizardTrainReport *report,
                                    const char *path)
{
    if (!cfg || !report || !path || !path[0]) return -1;
    if (report->status != 0) return -1;
    if (!isfinite(report->control_bpc) || !isfinite(report->base_bpc) ||
        !isfinite(report->absorb_bpc_gain) || !isfinite(report->absorbed_bpc) ||
        !isfinite(report->student_bpc) || !isfinite(report->bpc_gain) ||
        !isfinite(report->retention_bpc_gain)) return -1;
    if (!wizard_hex_digest_valid(report->train_sha256) ||
        !wizard_hex_digest_valid(report->val_sha256) ||
        !wizard_hex_digest_valid(report->teacher_sha256) ||
        !wizard_hex_digest_valid(report->warm_start_sha256) ||
        !wizard_hex_digest_valid(report->checkpoint_sha256) ||
        !wizard_hex_digest_valid(report->config_sha256)) return -1;

    char trace[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u];
    trace[0] = '\0';
    if (report->trace_head[0] != '\0') {
        if (!wizard_hex_digest_valid(report->trace_head)) return -1;
        memcpy(trace, report->trace_head, WUBU_WIZARD_DIGEST_HEX_CHARS);
        trace[WUBU_WIZARD_DIGEST_HEX_CHARS] = '\0';
        wizard_hex_lower(trace);
    }

    FILE *fp = fopen(path, "w");
    if (!fp) return -1;
    fprintf(fp,
        "{\"schema\":\"wubu_wizard_train\",\"status\":%d,"
        "\"seed\":%llu,\"control_bpc\":%.17g,\"base_bpc\":%.17g,"
        "\"absorb_bpc_gain\":%.17g,\"absorbed_bpc\":%.17g,"
        "\"student_bpc\":%.17g,\"bpc_gain\":%.17g,"
        "\"retention_bpc_gain\":%.17g,"
        "\"train_synthetic\":%s,\"val_synthetic\":%s,"
        "\"train_sha256\":\"%s\",\"val_sha256\":\"%s\","
        "\"teacher_sha256\":\"%s\",\"warm_start_sha256\":\"%s\","
        "\"checkpoint_sha256\":\"%s\",\"config_sha256\":\"%s\","
        "\"trace_head\":\"%s\"}\n",
        (int)report->status,
        (unsigned long long)cfg->seed,
        report->control_bpc, report->base_bpc,
        report->absorb_bpc_gain, report->absorbed_bpc,
        report->student_bpc, report->bpc_gain,
        report->retention_bpc_gain,
        report->train_synthetic ? "true" : "false",
        report->val_synthetic ? "true" : "false",
        report->train_sha256, report->val_sha256,
        report->teacher_sha256, report->warm_start_sha256,
        report->checkpoint_sha256, report->config_sha256,
        trace);
    if (fclose(fp) != 0) return -1;
    return 0;
}

static const char *wizard_json_skip_ws(const char *p)
{
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    return p;
}

static int wizard_json_parse_string(const char **pp, char *out, size_t cap)
{
    const char *p = *pp;
    if (*p != '"') return -1;
    p++;
    size_t n = 0u;
    while (*p != '\0' && *p != '"') {
        char c = *p;
        if (c == '\\' || (unsigned char)c < 0x20u) return -1;
        if (n + 1u >= cap) return -1;
        out[n++] = c;
        p++;
    }
    if (*p != '"') return -1;
    out[n] = '\0';
    *pp = p + 1;
    return 0;
}

static int wizard_json_parse_double(const char **pp, double *out)
{
    const char *p = *pp;
    errno = 0;
    char *end = NULL;
    double v = strtod(p, &end);
    if (end == p || errno != 0 || !isfinite(v)) return -1;
    if (!(*end == ',' || *end == '}' || *end == ' ' || *end == '\t' ||
          *end == '\n' || *end == '\r')) return -1;
    *out = v;
    *pp = end;
    return 0;
}

static int wizard_json_parse_i64(const char **pp, long long *out)
{
    const char *p = *pp;
    errno = 0;
    char *end = NULL;
    long long v = strtoll(p, &end, 10);
    if (end == p || errno != 0) return -1;
    if (!(*end == ',' || *end == '}' || *end == ' ' || *end == '\t' ||
          *end == '\n' || *end == '\r')) return -1;
    *out = v;
    *pp = end;
    return 0;
}

static int wizard_json_parse_bool(const char **pp, int *out)
{
    if (strncmp(*pp, "true", 4u) == 0) { *pp += 4; *out = 1; return 0; }
    if (strncmp(*pp, "false", 5u) == 0) { *pp += 5; *out = 0; return 0; }
    return -1;
}

static int wizard_receipt_parse(const char *text, WizardReceipt *out)
{
    memset(out, 0, sizeof(*out));
    const char *p = wizard_json_skip_ws(text);
    if (*p != '{') return -1;
    p++;
    for (;;) {
        p = wizard_json_skip_ws(p);
        if (*p == '}') { p++; break; }
        char key[64];
        if (wizard_json_parse_string(&p, key, sizeof(key)) != 0) return -1;
        p = wizard_json_skip_ws(p);
        if (*p != ':') return -1;
        p = wizard_json_skip_ws(p + 1);

        int rc;
        if (strcmp(key, "schema") == 0) {
            if (out->seen & WIZ_RECEIPT_SCHEMA) return -1;
            out->seen |= WIZ_RECEIPT_SCHEMA;
            rc = wizard_json_parse_string(&p, out->schema, sizeof(out->schema));
        } else if (strcmp(key, "status") == 0) {
            if (out->seen & WIZ_RECEIPT_STATUS) return -1;
            out->seen |= WIZ_RECEIPT_STATUS;
            rc = wizard_json_parse_i64(&p, &out->status);
        } else if (strcmp(key, "seed") == 0) {
            if (out->seen & WIZ_RECEIPT_SEED) return -1;
            out->seen |= WIZ_RECEIPT_SEED;
            long long s = 0;
            rc = wizard_json_parse_i64(&p, &s);
            if (rc == 0) out->seed = (unsigned long long)s;
        } else if (strcmp(key, "control_bpc") == 0) {
            if (out->seen & WIZ_RECEIPT_CONTROL_BPC) return -1;
            out->seen |= WIZ_RECEIPT_CONTROL_BPC;
            rc = wizard_json_parse_double(&p, &out->control_bpc);
        } else if (strcmp(key, "base_bpc") == 0) {
            if (out->seen & WIZ_RECEIPT_BASE_BPC) return -1;
            out->seen |= WIZ_RECEIPT_BASE_BPC;
            rc = wizard_json_parse_double(&p, &out->base_bpc);
        } else if (strcmp(key, "absorb_bpc_gain") == 0) {
            if (out->seen & WIZ_RECEIPT_ABSORB_BPC_GAIN) return -1;
            out->seen |= WIZ_RECEIPT_ABSORB_BPC_GAIN;
            rc = wizard_json_parse_double(&p, &out->absorb_bpc_gain);
        } else if (strcmp(key, "absorbed_bpc") == 0) {
            if (out->seen & WIZ_RECEIPT_ABSORBED_BPC) return -1;
            out->seen |= WIZ_RECEIPT_ABSORBED_BPC;
            rc = wizard_json_parse_double(&p, &out->absorbed_bpc);
        } else if (strcmp(key, "student_bpc") == 0) {
            if (out->seen & WIZ_RECEIPT_STUDENT_BPC) return -1;
            out->seen |= WIZ_RECEIPT_STUDENT_BPC;
            rc = wizard_json_parse_double(&p, &out->student_bpc);
        } else if (strcmp(key, "bpc_gain") == 0) {
            if (out->seen & WIZ_RECEIPT_BPC_GAIN) return -1;
            out->seen |= WIZ_RECEIPT_BPC_GAIN;
            rc = wizard_json_parse_double(&p, &out->bpc_gain);
        } else if (strcmp(key, "retention_bpc_gain") == 0) {
            if (out->seen & WIZ_RECEIPT_RETENTION_GAIN) return -1;
            out->seen |= WIZ_RECEIPT_RETENTION_GAIN;
            rc = wizard_json_parse_double(&p, &out->retention_bpc_gain);
        } else if (strcmp(key, "train_synthetic") == 0) {
            if (out->seen & WIZ_RECEIPT_TRAIN_SYNTHETIC) return -1;
            out->seen |= WIZ_RECEIPT_TRAIN_SYNTHETIC;
            rc = wizard_json_parse_bool(&p, &out->train_synthetic);
        } else if (strcmp(key, "val_synthetic") == 0) {
            if (out->seen & WIZ_RECEIPT_VAL_SYNTHETIC) return -1;
            out->seen |= WIZ_RECEIPT_VAL_SYNTHETIC;
            rc = wizard_json_parse_bool(&p, &out->val_synthetic);
        } else if (strcmp(key, "train_sha256") == 0) {
            if (out->seen & WIZ_RECEIPT_TRAIN_SHA256) return -1;
            out->seen |= WIZ_RECEIPT_TRAIN_SHA256;
            rc = wizard_json_parse_string(&p, out->train_sha256,
                                          sizeof(out->train_sha256));
        } else if (strcmp(key, "val_sha256") == 0) {
            if (out->seen & WIZ_RECEIPT_VAL_SHA256) return -1;
            out->seen |= WIZ_RECEIPT_VAL_SHA256;
            rc = wizard_json_parse_string(&p, out->val_sha256,
                                          sizeof(out->val_sha256));
        } else if (strcmp(key, "teacher_sha256") == 0) {
            if (out->seen & WIZ_RECEIPT_TEACHER_SHA256) return -1;
            out->seen |= WIZ_RECEIPT_TEACHER_SHA256;
            rc = wizard_json_parse_string(&p, out->teacher_sha256,
                                          sizeof(out->teacher_sha256));
        } else if (strcmp(key, "warm_start_sha256") == 0) {
            if (out->seen & WIZ_RECEIPT_WARM_START_SHA256) return -1;
            out->seen |= WIZ_RECEIPT_WARM_START_SHA256;
            rc = wizard_json_parse_string(&p, out->warm_start_sha256,
                                          sizeof(out->warm_start_sha256));
        } else if (strcmp(key, "checkpoint_sha256") == 0) {
            if (out->seen & WIZ_RECEIPT_CHECKPOINT_SHA256) return -1;
            out->seen |= WIZ_RECEIPT_CHECKPOINT_SHA256;
            rc = wizard_json_parse_string(&p, out->checkpoint_sha256,
                                          sizeof(out->checkpoint_sha256));
        } else if (strcmp(key, "config_sha256") == 0) {
            if (out->seen & WIZ_RECEIPT_CONFIG_SHA256) return -1;
            out->seen |= WIZ_RECEIPT_CONFIG_SHA256;
            rc = wizard_json_parse_string(&p, out->config_sha256,
                                          sizeof(out->config_sha256));
        } else if (strcmp(key, "trace_head") == 0) {
            if (out->seen & WIZ_RECEIPT_TRACE_HEAD) return -1;
            out->seen |= WIZ_RECEIPT_TRACE_HEAD;
            rc = wizard_json_parse_string(&p, out->trace_head,
                                          sizeof(out->trace_head));
        } else {
            return -1; /* unknown key: fail closed */
        }
        if (rc != 0) return -1;

        p = wizard_json_skip_ws(p);
        if (*p == ',') {
            p = wizard_json_skip_ws(p + 1);
            if (*p == '}') return -1; /* trailing comma: malformed */
            continue;
        }
        if (*p == '}') { p++; break; }
        return -1;
    }
    p = wizard_json_skip_ws(p);
    if (*p != '\0') return -1;
    if (out->seen != WIZ_RECEIPT_ALL) return -1;
    return 0;
}

static char *wizard_read_text_file(const char *path, size_t cap)
{
    uint8_t *raw = NULL;
    size_t n = 0u;
    if (wizard_read_file(path, &raw, &n) != 0) return NULL;
    if (n > cap) { free(raw); return NULL; }
    char *text = (char *)malloc(n + 1u);
    if (!text) { free(raw); return NULL; }
    if (n > 0u) memcpy(text, raw, n);
    text[n] = '\0';
    free(raw);
    if (strlen(text) != n) { free(text); return NULL; }
    return text;
}

static bool wizard_close_enough(double a, double b)
{
    if (!isfinite(a) || !isfinite(b)) return false;
    double scale = fmax(1.0, fmax(fabs(a), fabs(b)));
    return fabs(a - b) <= 1e-9 * scale;
}

static int wizard_pin_hex_equal(const char *pin, const char *digest)
{
    if (!wizard_hex_digest_valid(pin)) return -1;
    char norm[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u];
    memcpy(norm, pin, WUBU_WIZARD_DIGEST_HEX_CHARS);
    norm[WUBU_WIZARD_DIGEST_HEX_CHARS] = '\0';
    wizard_hex_lower(norm);
    return (strcmp(norm, digest) == 0) ? 0 : -1;
}

int wubu_wizard_train_verify_receipt(const char *receipt_path,
                                     const WuBuWizardTrainConfig *cfg,
                                     const char *expect_train_sha256,
                                     const char *expect_checkpoint_sha256)
{
    if (!receipt_path || !receipt_path[0] || !cfg) return -1;
    char *text = wizard_read_text_file(receipt_path, 65536u);
    if (!text) return -1;

    WizardReceipt rec;
    char hex[WUBU_WIZARD_DIGEST_HEX_CHARS + 1u];
    int rc = -1;

    if (wizard_receipt_parse(text, &rec) != 0) goto done;
    if (strcmp(rec.schema, "wubu_wizard_train") != 0) goto done;
    if (rec.status != 0) goto done;
    if (rec.seed != cfg->seed) goto done;

    bool train_synth = !(cfg->train_path && cfg->train_path[0]);
    bool val_synth = !(cfg->val_path && cfg->val_path[0]);
    if ((rec.train_synthetic != 0) != train_synth) goto done;
    if ((rec.val_synthetic != 0) != val_synth) goto done;

    if (!isfinite(rec.control_bpc) || !isfinite(rec.base_bpc) ||
        !isfinite(rec.absorb_bpc_gain) || !isfinite(rec.absorbed_bpc) ||
        !isfinite(rec.student_bpc) || !isfinite(rec.bpc_gain) ||
        !isfinite(rec.retention_bpc_gain)) goto done;
    if (!wizard_close_enough(rec.absorb_bpc_gain,
                             rec.base_bpc - rec.absorbed_bpc)) goto done;
    if (!wizard_close_enough(rec.retention_bpc_gain,
                             rec.absorbed_bpc - rec.student_bpc)) goto done;
    if (!wizard_close_enough(rec.bpc_gain,
                             rec.control_bpc - rec.student_bpc)) goto done;

    if (train_synth) wizard_digest_zero(hex);
    else if (wubu_wizard_sha256_file(cfg->train_path, hex) != 0) goto done;
    if (strcmp(hex, rec.train_sha256) != 0) goto done;

    if (val_synth) wizard_digest_zero(hex);
    else if (wubu_wizard_sha256_file(cfg->val_path, hex) != 0) goto done;
    if (strcmp(hex, rec.val_sha256) != 0) goto done;

    if (!(cfg->teacher_path && cfg->teacher_path[0])) goto done;
    if (wubu_wizard_sha256_file(cfg->teacher_path, hex) != 0) goto done;
    if (strcmp(hex, rec.teacher_sha256) != 0) goto done;

    if (cfg->warm_start_path && cfg->warm_start_path[0]) {
        if (wubu_wizard_sha256_file(cfg->warm_start_path, hex) != 0) goto done;
    } else {
        wizard_digest_zero(hex);
    }
    if (strcmp(hex, rec.warm_start_sha256) != 0) goto done;

    if (!(cfg->save_path && cfg->save_path[0])) goto done;
    if (wubu_wizard_sha256_file(cfg->save_path, hex) != 0) goto done;
    if (strcmp(hex, rec.checkpoint_sha256) != 0) goto done;

    if (wubu_wizard_config_sha256(cfg, hex) != 0) goto done;
    if (strcmp(hex, rec.config_sha256) != 0) goto done;

    if (rec.trace_head[0] != '\0' && !wizard_hex_digest_valid(rec.trace_head)) {
        goto done;
    }
    if (cfg->trace_head && cfg->trace_head[0]) {
        if (wizard_pin_hex_equal(cfg->trace_head, rec.trace_head) != 0) goto done;
    }
    if (expect_train_sha256 && expect_train_sha256[0]) {
        if (wizard_pin_hex_equal(expect_train_sha256, rec.train_sha256) != 0) {
            goto done;
        }
    }
    if (expect_checkpoint_sha256 && expect_checkpoint_sha256[0]) {
        if (wizard_pin_hex_equal(expect_checkpoint_sha256,
                                 rec.checkpoint_sha256) != 0) goto done;
    }

    rc = 0;
done:
    free(text);
    return rc;
}
