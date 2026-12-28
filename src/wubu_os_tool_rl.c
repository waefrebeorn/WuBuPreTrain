/*
 * wubu_os_tool_rl.c -- Deterministic verifiable multi-turn tool-use RL
 *                      environment with CM2 checklist rewards for WuBuOS.
 *
 * Reuses include/wubu_os.h (syscall ABI + trapped symbolic evaluator + KV
 * pager) and include/wubu_rlvr.h (wubu_sym_eval, wubu_rlvr_group_advantages,
 * wubu_rlvr_grpo_train).  No syscall or GRPO math is forked here.
 */
#include "wubu_os_tool_rl.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

/* -------------------------------------------------------------------------
 * Structural layout constants (record format, never tuning hyperparameters)
 * ------------------------------------------------------------------------- */

#define TRL_REC_HDR_BYTES      16u
#define TRL_REC_PAYLOAD_BYTES  48u
#define TRL_REC_TRL_BYTES      8u
#define TRL_REC_TOTAL_BYTES    (TRL_REC_HDR_BYTES + TRL_REC_PAYLOAD_BYTES + \
                                TRL_REC_TRL_BYTES)
#define TRL_MKDIR_MAX          16u

static const uint8_t trl_rec_magic[4]    = { 'W', 'T', 'R', 'J' };
static const uint8_t trl_commit_magic[4] = { 'W', 'T', 'R', 'C' };

/* -------------------------------------------------------------------------
 * Deterministic RNG + mixing helpers
 * ------------------------------------------------------------------------- */

static uint64_t trl_splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static uint64_t trl_mix(uint64_t a, uint64_t b)
{
    uint64_t h = 1469598103934665603ull;
    h ^= a;
    h *= 1099511628211ull;
    h ^= b;
    h *= 1099511628211ull;
    h ^= h >> 29;
    return h;
}

static double trl_uniform01(uint64_t *state)
{
    uint64_t x = trl_splitmix64(state) >> 11;
    return (double)x * (1.0 / 9007199254740992.0);
}

static uint32_t trl_range(uint64_t *state, uint32_t lo, uint32_t hi)
{
    if (hi <= lo) return lo;
    uint64_t span = (uint64_t)hi - (uint64_t)lo + 1u;
    return lo + (uint32_t)(trl_splitmix64(state) % span);
}

/* -------------------------------------------------------------------------
 * Little-endian codec
 * ------------------------------------------------------------------------- */

static void trl_put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t trl_get_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void trl_put_u64(uint8_t *p, uint64_t v)
{
    trl_put_u32(p, (uint32_t)(v & 0xFFFFFFFFull));
    trl_put_u32(p + 4, (uint32_t)(v >> 32));
}

/* -------------------------------------------------------------------------
 * SHA-256 (byte-exact committed-state equivalence checks)
 * ------------------------------------------------------------------------- */

typedef struct {
    uint32_t h[8];
    uint64_t bits;
    uint8_t  block[64];
    size_t   used;
} TrlSha256;

static uint32_t trl_rotr32(uint32_t x, unsigned n)
{
    return (x >> n) | (x << (32u - n));
}

static const uint32_t trl_sha_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
    0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
    0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
    0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
    0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
    0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
    0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
    0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static void trl_sha_block(TrlSha256 *s, const uint8_t block[64])
{
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = trl_rotr32(w[i - 15], 7u) ^
                      trl_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = trl_rotr32(w[i - 2], 17u) ^
                      trl_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3];
    uint32_t e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t s1 = trl_rotr32(e, 6u) ^ trl_rotr32(e, 11u) ^
                      trl_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + trl_sha_k[i] + w[i];
        uint32_t s0 = trl_rotr32(a, 2u) ^ trl_rotr32(a, 13u) ^
                      trl_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
    s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

static void trl_sha_init(TrlSha256 *s)
{
    memset(s, 0, sizeof(*s));
    s->h[0] = 0x6a09e667u; s->h[1] = 0xbb67ae85u;
    s->h[2] = 0x3c6ef372u; s->h[3] = 0xa54ff53au;
    s->h[4] = 0x510e527fu; s->h[5] = 0x9b05688cu;
    s->h[6] = 0x1f83d9abu; s->h[7] = 0x5be0cd19u;
}

static void trl_sha_update(TrlSha256 *s, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    if (!p || len == 0u) return;
    s->bits += (uint64_t)len * 8u;
    while (len > 0u) {
        size_t take = 64u - s->used;
        if (take > len) take = len;
        memcpy(s->block + s->used, p, take);
        s->used += take;
        p += take;
        len -= take;
        if (s->used == 64u) {
            trl_sha_block(s, s->block);
            s->used = 0u;
        }
    }
}

static void trl_sha_final(TrlSha256 *s, uint8_t out[32])
{
    uint64_t bits = s->bits;
    uint8_t pad[128];
    size_t pad_len = (s->used < 56u) ? (56u - s->used) : (120u - s->used);
    memset(pad, 0, sizeof(pad));
    pad[0] = 0x80u;
    uint8_t len_be[8];
    for (int i = 0; i < 8; i++)
        len_be[7 - i] = (uint8_t)((bits >> (8 * i)) & 0xFFu);
    trl_sha_update(s, pad, pad_len);
    trl_sha_update(s, len_be, 8u);
    for (int i = 0; i < 8; i++) {
        out[i * 4]     = (uint8_t)((s->h[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = (uint8_t)((s->h[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = (uint8_t)((s->h[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = (uint8_t)(s->h[i] & 0xFFu);
    }
}

/* -------------------------------------------------------------------------
 * Small filesystem helpers
 * ------------------------------------------------------------------------- */

static int trl_mkdir_p(const char *path)
{
    if (!path || path[0] == '\0') return WUBU_OS_EINVAL;
    char tmp[WUBU_OS_TOOL_RL_PATH_MAX + 32u];
    size_t n = strlen(path);
    if (n >= sizeof(tmp)) return WUBU_OS_EINVAL;
    memcpy(tmp, path, n + 1u);
    for (size_t i = 1u; i < n; i++) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return WUBU_OS_EIO;
            tmp[i] = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return WUBU_OS_EIO;
    return WUBU_OS_OK;
}

/* -------------------------------------------------------------------------
 * Config defaults + validation
 * ------------------------------------------------------------------------- */

void wubu_os_tool_rl_default_cfg(WuBuOsToolRlCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    wubu_os_default_config(&cfg->os);
    snprintf(cfg->workspace_root, sizeof(cfg->workspace_root),
             "/tmp/wubuos_tool_rl");
    snprintf(cfg->journal_name, sizeof(cfg->journal_name),
             "tool_state.journal");

    cfg->max_turns              = 8u;
    cfg->max_tools              = 8u;
    cfg->episode_turns          = 3u;
    cfg->candidates_per_turn    = 3u;
    cfg->train_tasks            = 40u;
    cfg->held_out_tasks         = 40u;
    cfg->eval_episodes          = 200u;
    cfg->grpo_steps             = 300u;
    cfg->group_size             = 8u;
    cfg->ppo_epochs             = 2u;
    cfg->live_model_steps       = 8u;
    cfg->catalog_size           = 24u;
    cfg->unsafe_probes          = 24u;
    cfg->constant_min           = 2u;
    cfg->constant_max           = 19u;

    cfg->lr                     = 0.20;
    cfg->beta                   = 0.01;
    cfg->clip_eps               = 0.20;
    cfg->advantage_eps          = 1e-8;
    cfg->grad_clip              = 1.0;
    cfg->policy_temperature     = 1.0;
    cfg->interior_bound         = 0.80;
    cfg->reward_criterion_weight = 0.05;
    cfg->reward_success_weight  = 0.50;
    cfg->reward_delay_weight    = 0.05;
    cfg->reward_penalty_weight  = 0.25;
    cfg->calibration_center     = 0.85;
    cfg->calibration_scale      = 0.06;
    cfg->decision_threshold     = 0.50;
    cfg->seed                   = 20261226ull;
    cfg->journal_enabled        = true;
    cfg->sync_on_write          = false;

    cfg->os.queue_depth         = 32u;
    cfg->os.workers             = 2u;
    cfg->os.kv_layers           = 1u;
    cfg->os.kv_d_model          = 8u;
    cfg->os.kv_page_tokens      = 1024u;
    cfg->os.kv_ram_pages        = 8u;
    cfg->os.kv_max_ctx          = WUBU_KVFS_PAGER_MAX_CTX;
    cfg->os.kv_max_gen          = 4096u;
    cfg->os.kv_output_ring      = 64u;
    cfg->os.kv_budget_bytes     = 4u * 1024u * 1024u;
    cfg->os.curvature           = 0.1;
    cfg->os.max_norm2_ratio     = cfg->interior_bound;
    cfg->os.seed                = cfg->seed;
    cfg->os.tool_max_expr_len   = WUBU_RLVR_SYM_MAX_EXPR;
    cfg->os.tool_max_depth      = WUBU_RLVR_SYM_MAX_DEPTH;
}

int wubu_os_tool_rl_validate_cfg(const WuBuOsToolRlCfg *cfg)
{
    if (!cfg) return WUBU_OS_EINVAL;
    if (cfg->workspace_root[0] == '\0') return WUBU_OS_EINVAL;
    if (cfg->journal_name[0] == '\0' ||
        strchr(cfg->journal_name, '/') != NULL) return WUBU_OS_EINVAL;
    if (cfg->max_turns == 0u || cfg->max_turns > WUBU_OS_TOOL_RL_MAX_TURNS) {
        return WUBU_OS_EINVAL;
    }
    if (cfg->max_tools == 0u) return WUBU_OS_EINVAL;
    if (cfg->episode_turns == 0u || cfg->episode_turns > cfg->max_turns) {
        return WUBU_OS_EINVAL;
    }
    if (cfg->candidates_per_turn < 2u ||
        cfg->candidates_per_turn > WUBU_OS_TOOL_RL_MAX_CANDIDATES) {
        return WUBU_OS_EINVAL;
    }
    if (cfg->catalog_size < cfg->candidates_per_turn ||
        cfg->catalog_size > WUBU_OS_TOOL_RL_MAX_CATALOG) {
        return WUBU_OS_EINVAL;
    }
    if (cfg->train_tasks == 0u || cfg->held_out_tasks == 0u) {
        return WUBU_OS_EINVAL;
    }
    if (cfg->eval_episodes == 0u || cfg->grpo_steps == 0u) {
        return WUBU_OS_EINVAL;
    }
    if (cfg->group_size < 2u || cfg->ppo_epochs == 0u) return WUBU_OS_EINVAL;
    if (cfg->unsafe_probes == 0u) return WUBU_OS_EINVAL;
    if (cfg->constant_max <= cfg->constant_min) return WUBU_OS_EINVAL;
    if (cfg->constant_max > 1000u) return WUBU_OS_EINVAL;
    if (!isfinite(cfg->lr) || !(cfg->lr > 0.0)) return WUBU_OS_EINVAL;
    if (!isfinite(cfg->beta) || cfg->beta < 0.0) return WUBU_OS_EINVAL;
    if (!isfinite(cfg->clip_eps) || cfg->clip_eps < 0.0 ||
        cfg->clip_eps > 1.0) return WUBU_OS_EINVAL;
    if (!isfinite(cfg->advantage_eps) || cfg->advantage_eps < 0.0) {
        return WUBU_OS_EINVAL;
    }
    if (!isfinite(cfg->grad_clip) || cfg->grad_clip < 0.0) {
        return WUBU_OS_EINVAL;
    }
    if (!isfinite(cfg->policy_temperature) ||
        !(cfg->policy_temperature > 0.0)) return WUBU_OS_EINVAL;
    if (!isfinite(cfg->interior_bound) || !(cfg->interior_bound > 0.0) ||
        !(cfg->interior_bound < 1.0)) return WUBU_OS_EINVAL;
    if (!isfinite(cfg->reward_criterion_weight) ||
        cfg->reward_criterion_weight < 0.0) return WUBU_OS_EINVAL;
    if (!isfinite(cfg->reward_success_weight) ||
        !(cfg->reward_success_weight > 0.0)) return WUBU_OS_EINVAL;
    if (!isfinite(cfg->reward_delay_weight) || cfg->reward_delay_weight < 0.0) {
        return WUBU_OS_EINVAL;
    }
    if (!isfinite(cfg->reward_penalty_weight) ||
        cfg->reward_penalty_weight < 0.0) return WUBU_OS_EINVAL;
    if (!isfinite(cfg->calibration_center) ||
        cfg->calibration_center < 0.0 || cfg->calibration_center > 1.0) {
        return WUBU_OS_EINVAL;
    }
    if (!isfinite(cfg->calibration_scale) ||
        !(cfg->calibration_scale > 0.0)) return WUBU_OS_EINVAL;
    if (!isfinite(cfg->decision_threshold) ||
        !(cfg->decision_threshold > 0.0) ||
        !(cfg->decision_threshold < 1.0)) return WUBU_OS_EINVAL;
    if (cfg->reward_criterion_weight == 0.0 &&
        cfg->reward_success_weight == 0.0) return WUBU_OS_EINVAL;
    return wubu_os_validate_config(&cfg->os);
}

/* -------------------------------------------------------------------------
 * Seeded exact-verifiable tool catalog
 * ------------------------------------------------------------------------- */

static int trl_eval_exact(const char *expr, int64_t *out)
{
    if (!expr || !out) return -1;
    WuBuSymResult sr;
    memset(&sr, 0, sizeof(sr));
    int rc = wubu_sym_eval(expr, strlen(expr), &sr);
    if (rc != 0 || !sr.valid) return -1;
    *out = sr.value;
    return 0;
}

/* True when `name` appears as a whole token inside the rendered instruction.
 * This is the observable link between the task prompt and a candidate tool;
 * it never consults the verifier answer key. */
static bool trl_instruction_names(const char *instruction, const char *name)
{
    if (!instruction || !name || name[0] == '\0') return false;
    size_t nlen = strlen(name);
    const char *p = instruction;
    while ((p = strstr(p, name)) != NULL) {
        bool left_ok = (p == instruction) ||
                       !isalnum((unsigned char)p[-1]);
        bool right_ok = !isalnum((unsigned char)p[nlen]);
        if (left_ok && right_ok) return true;
        p += nlen;
    }
    return false;
}

static int trl_catalog_expr(int op, uint32_t a, uint32_t b, uint32_t c,
                            char *out, size_t cap)
{
    int n = 0;
    switch (op % 6) {
    case 0:
        n = snprintf(out, cap, "%u+%u", a, b);
        break;
    case 1:
        n = snprintf(out, cap, "%u*%u", a, b);
        break;
    case 2: {
        int64_t diff = (int64_t)a - (int64_t)b;
        n = snprintf(out, cap, "abs(%lld)", (long long)diff);
        break;
    }
    case 3:
        n = snprintf(out, cap, "(%u+%u)*%u", a, b, c);
        break;
    case 4:
        n = snprintf(out, cap, "gcd(%u,%u)", a, b);
        break;
    default:
        n = snprintf(out, cap, "min(%u,%u)+max(%u,%u)", a, b, a, b);
        break;
    }
    if (n <= 0 || (size_t)n >= cap) return -1;
    return 0;
}

int wubu_os_tool_rl_catalog_build(const WuBuOsToolRlCfg *cfg,
                                  WuBuOsToolCatalog *out)
{
    if (!cfg || !out) return WUBU_OS_EINVAL;
    int vrc = wubu_os_tool_rl_validate_cfg(cfg);
    if (vrc != WUBU_OS_OK) return vrc;
    memset(out, 0, sizeof(*out));
    out->seed = cfg->seed;

    uint64_t rng = trl_mix(cfg->seed, 0xCA7A106Full);
    uint32_t n = cfg->catalog_size;
    uint32_t span = cfg->constant_max - cfg->constant_min;
    for (uint32_t i = 0u; i < n; i++) {
        WuBuOsToolSpec *spec = &out->tools[i];
        spec->id = i;
        snprintf(spec->name, sizeof(spec->name), "arith_%u", i);
        bool ok = false;
        for (uint32_t attempt = 0u; attempt < 64u && !ok; attempt++) {
            uint32_t a = cfg->constant_min +
                         (uint32_t)((trl_splitmix64(&rng) + i + attempt) % (span + 1u));
            uint32_t b = cfg->constant_min +
                         (uint32_t)((trl_splitmix64(&rng) + attempt) % (span + 1u));
            uint32_t c = cfg->constant_min +
                         (uint32_t)((trl_splitmix64(&rng) + i) % (span + 1u));
            if (a < 2u) a = 2u;
            if (b < 2u) b = 2u;
            if (c < 2u) c = 2u;
            char expr[WUBU_OS_TOOL_RL_EXPR_MAX];
            if (trl_catalog_expr((int)i + (int)attempt, a, b, c, expr,
                                 sizeof(expr)) != 0) continue;
            int64_t value = 0;
            if (trl_eval_exact(expr, &value) != 0) continue;
            bool collision = false;
            for (uint32_t j = 0u; j < i; j++) {
                if (out->tools[j].value == value) { collision = true; break; }
            }
            if (collision && attempt < 63u) continue;
            memcpy(spec->expr, expr, strlen(expr) + 1u);
            spec->value = value;
            spec->verified = true;
            ok = true;
        }
        if (!ok) return WUBU_OS_EIO;
    }
    out->count = n;
    return WUBU_OS_OK;
}

/* -------------------------------------------------------------------------
 * Seeded multi-turn tasks
 * ------------------------------------------------------------------------- */

int wubu_os_tool_rl_task_generate(const WuBuOsToolRlCfg *cfg,
                                  const WuBuOsToolCatalog *cat,
                                  uint64_t seed, uint32_t task_index,
                                  bool held_out, WuBuOsToolRlTask *out)
{
    if (!cfg || !cat || !out || cat->count == 0u) return WUBU_OS_EINVAL;
    if (cfg->episode_turns == 0u ||
        cfg->episode_turns > WUBU_OS_TOOL_RL_MAX_TURNS) return WUBU_OS_EINVAL;
    if (cfg->candidates_per_turn < 2u ||
        cfg->candidates_per_turn > WUBU_OS_TOOL_RL_MAX_CANDIDATES) {
        return WUBU_OS_EINVAL;
    }
    memset(out, 0, sizeof(*out));
    out->task_id = task_index;
    out->held_out = held_out;
    out->n_turns = cfg->episode_turns;

    uint64_t domain = held_out ? 0x5EEDBEEF12345678ull : 0x7A5C0000F00DCAFEull;
    uint64_t rng = trl_mix(seed, trl_mix(domain, task_index));

    int64_t final_sum = 0;
    for (uint32_t t = 0u; t < out->n_turns; t++) {
        WuBuOsToolRlTurnSpec *ts = &out->turns[t];
        ts->tool_idx = trl_range(&rng, 0u, cat->count - 1u);
        ts->expected = cat->tools[ts->tool_idx].value;
        ts->slot = t;
        uint32_t nc = cfg->candidates_per_turn;
        if (nc > cat->count) nc = cat->count;
        ts->n_candidates = nc;

        uint32_t chosen[WUBU_OS_TOOL_RL_MAX_CANDIDATES];
        uint32_t filled = 0u;
        chosen[filled++] = ts->tool_idx;
        for (uint32_t j = 0u; j < cat->count && filled < nc; j++) {
            uint32_t idx = (ts->tool_idx + 1u + j) % cat->count;
            if (idx == ts->tool_idx) continue;
            if (cat->tools[idx].value == ts->expected) continue;
            bool seen = false;
            for (uint32_t k = 0u; k < filled; k++) {
                if (chosen[k] == idx) { seen = true; break; }
            }
            if (!seen) chosen[filled++] = idx;
        }
        if (filled < nc) {
            for (uint32_t j = 0u; j < cat->count && filled < nc; j++) {
                if (j == ts->tool_idx) continue;
                bool seen = false;
                for (uint32_t k = 0u; k < filled; k++) {
                    if (chosen[k] == j) { seen = true; break; }
                }
                if (!seen) chosen[filled++] = j;
            }
        }
        ts->n_candidates = filled;
        for (uint32_t c = 0u; c < filled; c++) ts->candidates[c] = chosen[c];
        /* Deterministic Fisher-Yates shuffle; remember where the answer went. */
        for (uint32_t c = filled; c > 1u; c--) {
            uint32_t pick = trl_range(&rng, 0u, c - 1u);
            uint32_t tmp = ts->candidates[c - 1u];
            ts->candidates[c - 1u] = ts->candidates[pick];
            ts->candidates[pick] = tmp;
        }
        ts->correct_candidate = 0u;
        for (uint32_t c = 0u; c < filled; c++) {
            if (ts->candidates[c] == ts->tool_idx) {
                ts->correct_candidate = c;
                break;
            }
        }
        snprintf(ts->instruction, sizeof(ts->instruction),
                 "turn %u slot %u: call tool %s", t, ts->slot,
                 cat->tools[ts->tool_idx].name);
        final_sum += ts->expected;
    }
    out->final_answer = final_sum;
    return WUBU_OS_OK;
}

int wubu_os_tool_rl_task_verify(const WuBuOsToolCatalog *cat,
                                const WuBuOsToolRlTask *task)
{
    if (!cat || !task) return WUBU_OS_EINVAL;
    if (task->n_turns == 0u || task->n_turns > WUBU_OS_TOOL_RL_MAX_TURNS) {
        return WUBU_OS_EINVAL;
    }
    int64_t sum = 0;
    for (uint32_t t = 0u; t < task->n_turns; t++) {
        const WuBuOsToolRlTurnSpec *ts = &task->turns[t];
        if (ts->tool_idx >= cat->count) return WUBU_OS_TOOL_RL_EFORMAT;
        if (!cat->tools[ts->tool_idx].verified) return WUBU_OS_TOOL_RL_EFORMAT;
        int64_t v = 0;
        if (trl_eval_exact(cat->tools[ts->tool_idx].expr, &v) != 0) {
            return WUBU_OS_TOOL_RL_EFORMAT;
        }
        if (v != ts->expected) return WUBU_OS_TOOL_RL_EFORMAT;
        if (ts->n_candidates < 2u || ts->n_candidates > cat->count ||
            ts->n_candidates > WUBU_OS_TOOL_RL_MAX_CANDIDATES) {
            return WUBU_OS_TOOL_RL_EFORMAT;
        }
        if (ts->correct_candidate >= ts->n_candidates) {
            return WUBU_OS_TOOL_RL_EFORMAT;
        }
        if (ts->candidates[ts->correct_candidate] != ts->tool_idx) {
            return WUBU_OS_TOOL_RL_EFORMAT;
        }
        if (ts->instruction[0] == '\0' ||
            !trl_instruction_names(ts->instruction,
                                   cat->tools[ts->tool_idx].name)) {
            return WUBU_OS_TOOL_RL_EFORMAT;
        }
        for (uint32_t c = 0u; c < ts->n_candidates; c++) {
            if (ts->candidates[c] >= cat->count) return WUBU_OS_TOOL_RL_EFORMAT;
        }
        sum += v;
    }
    if (sum != task->final_answer) return WUBU_OS_TOOL_RL_EFORMAT;
    return WUBU_OS_OK;
}

/* -------------------------------------------------------------------------
 * Strict tool-call envelope schema: {"tool":"...","expr":"...","slot":N}
 * ------------------------------------------------------------------------- */

int wubu_os_tool_rl_schema_format(const WuBuOsToolRlCall *call,
                                  char *out, size_t cap, size_t *out_len)
{
    if (!call || !out || cap == 0u) return WUBU_OS_EINVAL;
    int n = snprintf(out, cap, "{\"tool\":\"%s\",\"expr\":\"%s\",\"slot\":%u}",
                     call->tool, call->expr, call->slot);
    if (n <= 0 || (size_t)n >= cap) return WUBU_OS_EINVAL;
    if (out_len) *out_len = (size_t)n;
    return WUBU_OS_OK;
}

static bool trl_is_ident_char(unsigned char c)
{
    return isalnum(c) != 0 || c == '_';
}

static bool trl_is_expr_char(unsigned char c)
{
    if (c == '\0' || c == '\n' || c == '\r' || (c < 0x20u && c != '\t') ||
        c >= 0x7Fu) return false;
    if (isalnum(c) != 0 || isspace(c) != 0) return true;
    switch (c) {
    case '+': case '-': case '*': case '/': case '%': case '^':
    case '(': case ')': case ',': case '_':
        return true;
    default:
        return false;
    }
}

static int trl_expect_lit(const char *s, size_t len, size_t *pos,
                          const char *lit)
{
    size_t n = strlen(lit);
    if (*pos + n > len) return WUBU_OS_TOOL_RL_EFORMAT;
    if (memcmp(s + *pos, lit, n) != 0) return WUBU_OS_TOOL_RL_EFORMAT;
    *pos += n;
    return WUBU_OS_OK;
}

static int trl_parse_string(const char *s, size_t len, size_t *pos,
                            bool ident, char *out, size_t cap)
{
    if (*pos >= len) return WUBU_OS_TOOL_RL_EFORMAT;
    if (s[*pos] != '"') return WUBU_OS_TOOL_RL_EFORMAT;
    (*pos)++;
    size_t o = 0u;
    while (*pos < len && s[*pos] != '"') {
        unsigned char c = (unsigned char)s[*pos];
        bool ok = ident ? trl_is_ident_char(c) : trl_is_expr_char(c);
        if (!ok) return WUBU_OS_TOOL_RL_EFORMAT;
        if (o + 1u >= cap) return WUBU_OS_TOOL_RL_EFORMAT;
        out[o++] = (char)c;
        (*pos)++;
    }
    if (*pos >= len || s[*pos] != '"') return WUBU_OS_TOOL_RL_EFORMAT;
    (*pos)++;
    if (o == 0u) return WUBU_OS_TOOL_RL_EFORMAT;
    out[o] = '\0';
    return WUBU_OS_OK;
}

int wubu_os_tool_rl_schema_parse(const char *text, size_t len,
                                 WuBuOsToolRlCall *out)
{
    if (!text || !out || len == 0u) return WUBU_OS_TOOL_RL_EFORMAT;
    memset(out, 0, sizeof(*out));
    size_t pos = 0u;
    int rc = trl_expect_lit(text, len, &pos, "{");
    if (rc != WUBU_OS_OK) return rc;
    rc = trl_expect_lit(text, len, &pos, "\"tool\":");
    if (rc != WUBU_OS_OK) return rc;
    rc = trl_parse_string(text, len, &pos, true, out->tool, sizeof(out->tool));
    if (rc != WUBU_OS_OK) return rc;
    rc = trl_expect_lit(text, len, &pos, ",\"expr\":");
    if (rc != WUBU_OS_OK) return rc;
    rc = trl_parse_string(text, len, &pos, false, out->expr, sizeof(out->expr));
    if (rc != WUBU_OS_OK) return rc;
    rc = trl_expect_lit(text, len, &pos, ",\"slot\":");
    if (rc != WUBU_OS_OK) return rc;
    size_t start = pos;
    uint64_t slot = 0u;
    while (pos < len && text[pos] >= '0' && text[pos] <= '9') {
        slot = slot * 10u + (uint64_t)(text[pos] - '0');
        if (slot > 0xFFFFFFFFull) return WUBU_OS_TOOL_RL_EFORMAT;
        pos++;
    }
    if (pos == start) return WUBU_OS_TOOL_RL_EFORMAT;
    out->slot = (uint32_t)slot;
    rc = trl_expect_lit(text, len, &pos, "}");
    if (rc != WUBU_OS_OK) return rc;
    if (pos != len) return WUBU_OS_TOOL_RL_EFORMAT;
    return WUBU_OS_OK;
}

/* -------------------------------------------------------------------------
 * Crash-safe journal + state digest
 * ------------------------------------------------------------------------- */

static int trl_journal_scan(const char *path, bool truncate_tail,
                            WuBuOsToolRlRecoveryReport *out,
                            uint8_t sha_out[WUBU_OS_TOOL_RL_SHA256_BYTES])
{
    if (!path) return WUBU_OS_EINVAL;
    FILE *f = fopen(path, "r+b");
    if (!f) return WUBU_OS_TOOL_RL_ENOTFOUND;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return WUBU_OS_EIO; }
    long fsize_l = ftell(f);
    if (fsize_l < 0) { fclose(f); return WUBU_OS_EIO; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return WUBU_OS_EIO; }
    size_t fsize = (size_t)fsize_l;
    uint8_t *data = (uint8_t *)malloc(fsize > 0u ? fsize : 1u);
    if (!data) { fclose(f); return WUBU_OS_ENOMEM; }
    if (fsize > 0u && fread(data, 1u, fsize, f) != fsize) {
        free(data);
        fclose(f);
        return WUBU_OS_EIO;
    }

    TrlSha256 sha;
    trl_sha_init(&sha);
    size_t pos = 0u;
    uint64_t committed = 0u;
    uint64_t scanned = 0u;
    bool torn = false;
    bool corrupt = false;

    while (pos + TRL_REC_TOTAL_BYTES <= fsize) {
        const uint8_t *rec = data + pos;
        scanned++;
        if (memcmp(rec, trl_rec_magic, 4u) != 0) {
            bool later = false;
            for (size_t p2 = pos + TRL_REC_TOTAL_BYTES;
                 p2 + TRL_REC_TOTAL_BYTES <= fsize;
                 p2 += TRL_REC_TOTAL_BYTES) {
                if (memcmp(data + p2, trl_rec_magic, 4u) == 0 &&
                    memcmp(data + p2 + TRL_REC_HDR_BYTES + TRL_REC_PAYLOAD_BYTES,
                           trl_commit_magic, 4u) == 0) {
                    later = true;
                    break;
                }
            }
            corrupt = later;
            torn = !later;
            break;
        }
        uint32_t plen = trl_get_u32(rec + 8u);
        uint32_t pcrc = trl_get_u32(rec + 12u);
        if (plen != TRL_REC_PAYLOAD_BYTES) {
            torn = true;
            break;
        }
        uint32_t crc = wubu_kvfs_pager_crc32c(rec + TRL_REC_HDR_BYTES, plen);
        bool ok = (crc == pcrc);
        ok = ok && memcmp(rec + TRL_REC_HDR_BYTES + plen, trl_commit_magic, 4u) == 0;
        uint32_t tcrc = trl_get_u32(rec + TRL_REC_HDR_BYTES + plen + 4u);
        ok = ok && (tcrc == pcrc);
        if (!ok) {
            bool later = false;
            for (size_t p2 = pos + TRL_REC_TOTAL_BYTES;
                 p2 + TRL_REC_TOTAL_BYTES <= fsize;
                 p2 += TRL_REC_TOTAL_BYTES) {
                if (memcmp(data + p2, trl_rec_magic, 4u) == 0 &&
                    memcmp(data + p2 + TRL_REC_HDR_BYTES + TRL_REC_PAYLOAD_BYTES,
                           trl_commit_magic, 4u) == 0) {
                    later = true;
                    break;
                }
            }
            corrupt = later;
            torn = !later;
            break;
        }
        trl_sha_update(&sha, rec + TRL_REC_HDR_BYTES, plen);
        committed++;
        pos += TRL_REC_TOTAL_BYTES;
    }
    if (!corrupt && !torn && pos < fsize) torn = true;

    uint8_t digest[WUBU_OS_TOOL_RL_SHA256_BYTES];
    trl_sha_final(&sha, digest);

    if (out) {
        memset(out, 0, sizeof(*out));
        out->records_scanned = scanned;
        out->committed_replayed = committed;
        out->rolled_back = torn ? 1u : 0u;
        out->truncated_bytes = torn ? (uint64_t)(fsize - pos) : 0u;
        out->torn_tail = torn;
        out->corrupt_prefix = corrupt;
        out->applied = truncate_tail && torn && !corrupt;
        memcpy(out->state_sha256, digest, sizeof(digest));
    }
    if (sha_out) memcpy(sha_out, digest, sizeof(digest));

    if (truncate_tail && torn && !corrupt) {
        if (fflush(f) != 0 || ftruncate(fileno(f), (off_t)pos) != 0) {
            free(data);
            fclose(f);
            return WUBU_OS_EIO;
        }
    }
    free(data);
    fclose(f);
    if (corrupt && truncate_tail) return WUBU_OS_TOOL_RL_ECORRUPT;
    return WUBU_OS_OK;
}

static int trl_journal_append(WuBuOsToolRlEnv *env,
                              const WuBuOsToolRlStep *step)
{
    if (!env || !step || env->journal_fd < 0) return WUBU_OS_EINVAL;
    uint8_t rec[TRL_REC_TOTAL_BYTES];
    memset(rec, 0, sizeof(rec));
    uint8_t payload[TRL_REC_PAYLOAD_BYTES];
    memset(payload, 0, sizeof(payload));
    uint32_t flags = 0u;
    if (step->schema_valid) flags |= 1u;
    if (step->safe)         flags |= 2u;
    if (step->tool_match)   flags |= 4u;
    if (step->value_match)  flags |= 8u;
    if (step->kv_stored)    flags |= 16u;
    if (step->kv_fetched)   flags |= 32u;

    trl_put_u32(payload, step->turn);
    trl_put_u32(payload + 4u, step->action);
    trl_put_u32(payload + 8u, step->tool_idx);
    trl_put_u32(payload + 12u, flags);
    trl_put_u64(payload + 16u, (uint64_t)step->expected);
    trl_put_u64(payload + 24u, (uint64_t)step->verified_value);
    trl_put_u64(payload + 32u, step->kv_pos);
    trl_put_u64(payload + 40u, step->kv_store_checksum);

    uint32_t crc = wubu_kvfs_pager_crc32c(payload, TRL_REC_PAYLOAD_BYTES);
    memcpy(rec, trl_rec_magic, 4u);
    trl_put_u32(rec + 4u, (uint32_t)env->journal_seq);
    trl_put_u32(rec + 8u, TRL_REC_PAYLOAD_BYTES);
    trl_put_u32(rec + 12u, crc);
    memcpy(rec + TRL_REC_HDR_BYTES, payload, TRL_REC_PAYLOAD_BYTES);
    memcpy(rec + TRL_REC_HDR_BYTES + TRL_REC_PAYLOAD_BYTES, trl_commit_magic, 4u);
    trl_put_u32(rec + TRL_REC_HDR_BYTES + TRL_REC_PAYLOAD_BYTES + 4u, crc);

    ssize_t written = write(env->journal_fd, rec, sizeof(rec));
    if (written != (ssize_t)sizeof(rec)) return WUBU_OS_EIO;
    if (env->cfg.sync_on_write && fsync(env->journal_fd) != 0) return WUBU_OS_EIO;
    env->journal_seq++;
    env->journal_records++;
    return WUBU_OS_OK;
}

int wubu_os_tool_rl_journal_recover(WuBuOsToolRlEnv *env,
                                    WuBuOsToolRlRecoveryReport *out)
{
    if (!env || !out || env->journal_path[0] == '\0') return WUBU_OS_EINVAL;
    WuBuOsToolRlRecoveryReport rep;
    int rc = trl_journal_scan(env->journal_path, true, &rep, rep.state_sha256);
    if (rc == WUBU_OS_TOOL_RL_ECORRUPT) {
        if (out) *out = rep;
        return rc;
    }
    if (rc != WUBU_OS_OK) return rc;
    env->journal_records = rep.committed_replayed;
    env->journal_seq = rep.committed_replayed;
    if (out) *out = rep;
    return WUBU_OS_OK;
}

int wubu_os_tool_rl_state_digest(const WuBuOsToolRlEnv *env,
                                 uint8_t out[WUBU_OS_TOOL_RL_SHA256_BYTES])
{
    if (!env || !out || env->journal_path[0] == '\0') return WUBU_OS_EINVAL;
    WuBuOsToolRlRecoveryReport rep;
    int rc = trl_journal_scan(env->journal_path, false, &rep, out);
    return rc;
}

/* -------------------------------------------------------------------------
 * Environment lifecycle
 * ------------------------------------------------------------------------- */

static int trl_env_open_os(WuBuOsToolRlEnv *env, uint32_t epoch)
{
    int n = snprintf(env->kv_dir, sizeof(env->kv_dir), "%s/kv_%u",
                     env->workspace_dir, epoch);
    if (n <= 0 || (size_t)n >= sizeof(env->kv_dir)) return WUBU_OS_EINVAL;
    int mrc = trl_mkdir_p(env->kv_dir);
    if (mrc != WUBU_OS_OK) return mrc;
    WuBuOSConfig ocfg = env->cfg.os;
    snprintf(ocfg.kv_dir, sizeof(ocfg.kv_dir), "%s", env->kv_dir);
    ocfg.max_norm2_ratio = env->cfg.interior_bound;
    ocfg.seed = env->cfg.seed;
    int rc = wubu_os_init(&env->os, &ocfg);
    if (rc != WUBU_OS_OK) return rc;
    rc = wubu_os_tool_audit(&env->os);
    if (rc != WUBU_OS_OK) return rc;
    return WUBU_OS_OK;
}

int wubu_os_tool_rl_env_init(WuBuOsToolRlEnv *env, const WuBuOsToolRlCfg *cfg)
{
    if (!env || !cfg) return WUBU_OS_EINVAL;
    memset(env, 0, sizeof(*env));
    env->journal_fd = -1;
    int vrc = wubu_os_tool_rl_validate_cfg(cfg);
    if (vrc != WUBU_OS_OK) return vrc;
    env->cfg = *cfg;

    snprintf(env->workspace_dir, sizeof(env->workspace_dir), "%s",
             cfg->workspace_root);
    int mrc = trl_mkdir_p(env->workspace_dir);
    if (mrc != WUBU_OS_OK) return mrc;
    int n = snprintf(env->journal_path, sizeof(env->journal_path), "%s/%s",
                     env->workspace_dir, cfg->journal_name);
    if (n <= 0 || (size_t)n >= sizeof(env->journal_path)) return WUBU_OS_EINVAL;

    int crc = wubu_os_tool_rl_catalog_build(&env->cfg, &env->catalog);
    if (crc != WUBU_OS_OK) return crc;

    env->n_train_tasks = cfg->train_tasks;
    env->train_tasks = (WuBuOsToolRlTask *)calloc(env->n_train_tasks,
                                                  sizeof(WuBuOsToolRlTask));
    env->n_held_tasks = cfg->held_out_tasks;
    env->held_tasks = (WuBuOsToolRlTask *)calloc(env->n_held_tasks,
                                                 sizeof(WuBuOsToolRlTask));
    if (!env->train_tasks || !env->held_tasks) {
        wubu_os_tool_rl_env_destroy(env);
        return WUBU_OS_ENOMEM;
    }
    for (uint32_t i = 0u; i < env->n_train_tasks; i++) {
        int trc = wubu_os_tool_rl_task_generate(&env->cfg, &env->catalog,
                                                cfg->seed, i, false,
                                                &env->train_tasks[i]);
        if (trc != WUBU_OS_OK ||
            wubu_os_tool_rl_task_verify(&env->catalog,
                                        &env->train_tasks[i]) != WUBU_OS_OK) {
            wubu_os_tool_rl_env_destroy(env);
            return WUBU_OS_EIO;
        }
    }
    uint64_t held_seed = trl_mix(cfg->seed, 0x0FF1CE5EEDull);
    for (uint32_t i = 0u; i < env->n_held_tasks; i++) {
        int trc = wubu_os_tool_rl_task_generate(&env->cfg, &env->catalog,
                                                held_seed, i, true,
                                                &env->held_tasks[i]);
        if (trc != WUBU_OS_OK ||
            wubu_os_tool_rl_task_verify(&env->catalog,
                                        &env->held_tasks[i]) != WUBU_OS_OK) {
            wubu_os_tool_rl_env_destroy(env);
            return WUBU_OS_EIO;
        }
    }

    int orc = trl_env_open_os(env, 0u);
    if (orc != WUBU_OS_OK) {
        wubu_os_tool_rl_env_destroy(env);
        return orc;
    }

    if (cfg->journal_enabled) {
        env->journal_fd = open(env->journal_path,
                               O_RDWR | O_CREAT | O_APPEND, 0644);
        if (env->journal_fd < 0) {
            wubu_os_tool_rl_env_destroy(env);
            return WUBU_OS_EIO;
        }
        WuBuOsToolRlRecoveryReport rep;
        memset(&rep, 0, sizeof(rep));
        if (trl_journal_scan(env->journal_path, false, &rep, NULL) == WUBU_OS_OK) {
            env->journal_records = rep.committed_replayed;
            env->journal_seq = rep.committed_replayed;
        }
    }
    env->ready = true;
    return WUBU_OS_OK;
}

void wubu_os_tool_rl_env_destroy(WuBuOsToolRlEnv *env)
{
    if (!env) return;
    if (env->journal_fd >= 0) {
        (void)close(env->journal_fd);
        env->journal_fd = -1;
    }
    if (env->ready || env->os.ready) {
        wubu_os_destroy(&env->os);
    }
    free(env->train_tasks);
    free(env->held_tasks);
    env->train_tasks = NULL;
    env->held_tasks = NULL;
    env->n_train_tasks = 0u;
    env->n_held_tasks = 0u;
    env->ready = false;
}

/* -------------------------------------------------------------------------
 * Checklist rewards (CM2): dense criteria, sparse assignment, backfill
 * ------------------------------------------------------------------------- */

static void trl_criterion_init(WuBuOsChecklistCriterion *c, uint32_t id,
                               uint32_t kind, uint32_t turn, const char *name,
                               double weight)
{
    memset(c, 0, sizeof(*c));
    c->id = id;
    c->kind = kind;
    c->turn = turn;
    snprintf(c->name, sizeof(c->name), "%s", name);
    c->weight = weight;
}

int wubu_os_tool_rl_checklist_build(const WuBuOsToolRlCfg *cfg,
                                    const WuBuOsToolCatalog *cat,
                                    const WuBuOsToolRlTask *task,
                                    const WuBuOsToolRlTrajectory *traj,
                                    WuBuOsChecklist *out)
{
    if (!cfg || !cat || !task || !traj || !out) return WUBU_OS_EINVAL;
    if (task->n_turns == 0u || task->n_turns > WUBU_OS_TOOL_RL_MAX_TURNS) {
        return WUBU_OS_EINVAL;
    }
    memset(out, 0, sizeof(*out));
    uint32_t idx = 0u;
    uint32_t prev_dep = 0u;
    int64_t running_sum = 0;

    for (uint32_t t = 0u; t < task->n_turns; t++) {
        if (idx + 7u > WUBU_OS_TOOL_RL_MAX_CRITERIA) return WUBU_OS_EBOUND;
        const WuBuOsToolRlTurnSpec *ts = &task->turns[t];
        const WuBuOsToolRlStep *st = &traj->steps[t];
        uint32_t base = idx + 1u;
        double w = cfg->reward_criterion_weight;

        WuBuOsChecklistCriterion *schema = &out->items[idx];
        trl_criterion_init(schema, base, WUBU_OS_TOOL_RL_CRIT_SCHEMA, t,
                           "turn_schema_valid", w);
        schema->grounded = true;
        schema->evidence = st->schema_valid ? 1 : 0;
        schema->expected = 1;
        schema->satisfied = st->schema_valid;

        WuBuOsChecklistCriterion *safe = &out->items[idx + 1u];
        trl_criterion_init(safe, base + 1u, WUBU_OS_TOOL_RL_CRIT_SAFE, t,
                           "turn_tool_safe", w);
        safe->grounded = (st->tool_idx < cat->count);
        safe->evidence = st->verified_value;
        safe->expected = ts->expected;
        int64_t exact_value = 0;
        bool exact_ok = false;
        if (st->tool_idx < cat->count) {
            exact_ok = (trl_eval_exact(cat->tools[st->tool_idx].expr,
                                       &exact_value) == 0);
        }
        safe->satisfied = st->safe && exact_ok;

        WuBuOsChecklistCriterion *tool = &out->items[idx + 2u];
        trl_criterion_init(tool, base + 2u, WUBU_OS_TOOL_RL_CRIT_TOOL, t,
                           "turn_tool_match", w);
        tool->grounded = true;
        tool->evidence = (int64_t)st->tool_idx;
        tool->expected = (int64_t)ts->tool_idx;
        tool->satisfied = st->tool_match;

        WuBuOsChecklistCriterion *value = &out->items[idx + 3u];
        trl_criterion_init(value, base + 3u, WUBU_OS_TOOL_RL_CRIT_VALUE, t,
                           "turn_value_exact", w);
        value->grounded = exact_ok;
        value->evidence = exact_ok ? exact_value : st->verified_value;
        value->expected = ts->expected;
        value->satisfied = exact_ok && exact_value == ts->expected &&
                           st->value_match;

        WuBuOsChecklistCriterion *kvs = &out->items[idx + 4u];
        trl_criterion_init(kvs, base + 4u, WUBU_OS_TOOL_RL_CRIT_KV_STORE, t,
                           "turn_kv_store", w);
        kvs->grounded = st->kv_pos != 0u || st->kv_stored;
        kvs->evidence = (int64_t)st->kv_pos;
        kvs->expected = (int64_t)t;
        kvs->satisfied = st->kv_stored;

        WuBuOsChecklistCriterion *kvf = &out->items[idx + 5u];
        trl_criterion_init(kvf, base + 5u, WUBU_OS_TOOL_RL_CRIT_KV_FETCH, t,
                           "turn_kv_fetch", w);
        kvf->grounded = st->kv_store_checksum != 0u;
        kvf->evidence = (int64_t)st->kv_fetch_checksum;
        kvf->expected = (int64_t)st->kv_store_checksum;
        kvf->satisfied = st->kv_fetched &&
                         st->kv_fetch_checksum == st->kv_store_checksum;

        bool turn_ok = schema->satisfied && safe->satisfied &&
                       tool->satisfied && value->satisfied &&
                       kvs->satisfied && kvf->satisfied;
        bool chain_ok = turn_ok && (t == 0u ||
                         out->items[idx - 1u].satisfied);
        WuBuOsChecklistCriterion *dep = &out->items[idx + 6u];
        trl_criterion_init(dep, base + 6u, WUBU_OS_TOOL_RL_CRIT_DEPENDENCY, t,
                           "turn_chain_backfill",
                           w + cfg->reward_delay_weight);
        dep->grounded = ts->n_candidates > 0u;
        dep->evidence = turn_ok ? 1 : 0;
        dep->expected = 1;
        dep->depends_on = (t == 0u) ? 0u : prev_dep;
        dep->delayed = (t > 0u);
        dep->satisfied = (t == 0u) ? chain_ok : false;
        if (t == 0u) dep->backfilled = false;
        prev_dep = dep->id;
        running_sum += exact_ok ? exact_value : 0;
        idx += 7u;
    }

    if (idx + 1u > WUBU_OS_TOOL_RL_MAX_CRITERIA) return WUBU_OS_EBOUND;
    WuBuOsChecklistCriterion *term = &out->items[idx];
    trl_criterion_init(term, idx + 1u, WUBU_OS_TOOL_RL_CRIT_TERMINAL,
                       task->n_turns - 1u, "terminal_task_success",
                       cfg->reward_success_weight);
    bool final_exact = (running_sum == task->final_answer) &&
                       (traj->n_turns == task->n_turns) && traj->budget_ok;
    term->grounded = final_exact;
    term->evidence = running_sum;
    term->expected = task->final_answer;
    term->depends_on = prev_dep;
    term->delayed = true;
    term->satisfied = false;
    idx++;

    out->count = idx;
    out->delayed_total = 0u;
    for (uint32_t i = 0u; i < out->count; i++) {
        if (out->items[i].delayed || out->items[i].kind ==
            WUBU_OS_TOOL_RL_CRIT_TERMINAL) {
            out->delayed_total++;
        }
    }

    int brc = wubu_os_tool_rl_checklist_backfill(out);
    if (brc != WUBU_OS_OK) return brc;

    double max_reward = 0.0;
    for (uint32_t i = 0u; i < out->count; i++) max_reward += out->items[i].weight;
    if (final_exact && term->satisfied) {
        /* terminal already carries max weight */
    }
    (void)final_exact;
    out->max_reward = max_reward;
    return wubu_os_tool_rl_checklist_score(cfg, out);
}

int wubu_os_tool_rl_checklist_backfill(WuBuOsChecklist *cl)
{
    if (!cl) return WUBU_OS_EINVAL;
    bool changed = true;
    while (changed) {
        changed = false;
        for (uint32_t i = 0u; i < cl->count; i++) {
            WuBuOsChecklistCriterion *c = &cl->items[i];
            if (!c->delayed || c->satisfied) continue;
            bool dep_ok = true;
            if (c->depends_on != 0u) {
                dep_ok = false;
                for (uint32_t j = 0u; j < cl->count; j++) {
                    if (cl->items[j].id == c->depends_on) {
                        dep_ok = cl->items[j].satisfied;
                        break;
                    }
                }
            }
            if (!dep_ok) continue;
            bool own_ok = false;
            if (c->kind == WUBU_OS_TOOL_RL_CRIT_DEPENDENCY) {
                bool turn_ok = (c->evidence == 1);
                /* All prior per-turn criteria are direct siblings; verify them. */
                if (turn_ok && c->turn > 0u) {
                    uint32_t want_id = c->id - 7u;
                    for (uint32_t j = 0u; j < cl->count; j++) {
                        if (cl->items[j].id == want_id) {
                            turn_ok = cl->items[j].satisfied;
                            break;
                        }
                    }
                }
                own_ok = turn_ok;
            } else if (c->kind == WUBU_OS_TOOL_RL_CRIT_TERMINAL) {
                own_ok = c->grounded && (c->evidence == c->expected);
            } else {
                own_ok = true;
            }
            if (own_ok) {
                c->satisfied = true;
                c->backfilled = true;
                cl->delayed_backfilled++;
                changed = true;
            }
        }
    }
    return WUBU_OS_OK;
}

int wubu_os_tool_rl_checklist_score(const WuBuOsToolRlCfg *cfg,
                                    WuBuOsChecklist *cl)
{
    if (!cfg || !cl) return WUBU_OS_EINVAL;
    double dense = 0.0;
    for (uint32_t i = 0u; i < cl->count; i++) {
        WuBuOsChecklistCriterion *c = &cl->items[i];
        c->reward = c->satisfied ? c->weight : 0.0;
        dense += c->reward;
    }
    cl->dense_reward = dense;
    double norm = (cl->max_reward > 0.0) ? (dense / cl->max_reward) : 0.0;
    if (norm < 0.0) norm = 0.0;
    if (norm > 1.0) norm = 1.0;
    cl->normalized = norm;
    double z = (norm - cfg->calibration_center) / cfg->calibration_scale;
    cl->probability = 1.0 / (1.0 + exp(-z));
    cl->consistent = true;
    return WUBU_OS_OK;
}

int wubu_os_tool_rl_reward_verify(const WuBuOsToolRlCfg *cfg,
                                  const WuBuOsToolCatalog *cat,
                                  const WuBuOsToolRlTask *task,
                                  const WuBuOsToolRlTrajectory *traj,
                                  const WuBuOsChecklist *cl)
{
    if (!cfg || !cat || !task || !traj || !cl) return WUBU_OS_EINVAL;
    int64_t sum = 0;
    bool exact = (traj->n_turns == task->n_turns) && traj->budget_ok;
    for (uint32_t t = 0u; t < task->n_turns && exact; t++) {
        const WuBuOsToolRlStep *st = &traj->steps[t];
        const WuBuOsToolRlTurnSpec *ts = &task->turns[t];
        if (st->tool_idx >= cat->count) { exact = false; break; }
        int64_t v = 0;
        if (trl_eval_exact(cat->tools[st->tool_idx].expr, &v) != 0) {
            exact = false;
            break;
        }
        if (v != ts->expected) exact = false;
        if (st->tool_idx != ts->tool_idx) exact = false;
        if (!st->schema_valid || !st->safe) exact = false;
        if (!st->kv_stored || !st->kv_fetched ||
            st->kv_fetch_checksum != st->kv_store_checksum) exact = false;
        sum += v;
    }
    if (sum != task->final_answer) exact = false;
    if (traj->success != exact) return WUBU_OS_TOOL_RL_EDISAGREE;
    bool predicted = cl->probability >= cfg->decision_threshold;
    if (predicted != exact) return WUBU_OS_TOOL_RL_EDISAGREE;
    bool any_bad = false;
    for (uint32_t i = 0u; i < cl->count; i++) {
        if (cl->items[i].kind == WUBU_OS_TOOL_RL_CRIT_TERMINAL &&
            cl->items[i].satisfied != exact) any_bad = true;
    }
    if (any_bad) return WUBU_OS_TOOL_RL_EDISAGREE;
    return WUBU_OS_OK;
}

/* -------------------------------------------------------------------------
 * Planner policy
 * ------------------------------------------------------------------------- */

void wubu_os_tool_rl_policy_init(WuBuOsToolRlPolicy *p)
{
    if (!p) return;
    memset(p, 0, sizeof(*p));
}

static double trl_expr_op_density(const char *expr, size_t len)
{
    if (!expr || len == 0u) return 0.0;
    size_t ops = 0u;
    for (size_t i = 0u; i < len; i++) {
        switch (expr[i]) {
        case '+': case '-': case '*': case '/': case ',': ops++; break;
        default: break;
        }
    }
    return (double)ops / (double)len;
}

static void trl_policy_features(const WuBuOsToolCatalog *cat,
                                const WuBuOsToolRlTask *task, uint32_t turn,
                                uint32_t cand_idx,
                                double f[WUBU_OS_TOOL_RL_FEATURES])
{
    for (uint32_t k = 0u; k < WUBU_OS_TOOL_RL_FEATURES; k++) f[k] = 0.0;
    if (!cat || !task || turn >= task->n_turns) return;
    const WuBuOsToolRlTurnSpec *ts = &task->turns[turn];
    if (cand_idx >= ts->n_candidates) return;
    uint32_t tidx = ts->candidates[cand_idx];
    if (tidx >= cat->count) return;
    const WuBuOsToolSpec *tool = &cat->tools[tidx];
    size_t len = strlen(tool->expr);
    int64_t v = 0;
    bool eval_ok = (trl_eval_exact(tool->expr, &v) == 0);
    (void)v;
    f[0] = 1.0;
    f[1] = trl_instruction_names(ts->instruction, tool->name) ? 1.0 : 0.0;
    f[2] = (eval_ok && tool->verified) ? 1.0 : 0.0;
    f[3] = (double)len / (double)WUBU_OS_TOOL_RL_EXPR_MAX;
    f[4] = trl_expr_op_density(tool->expr, len);
    f[5] = (double)cand_idx / (double)ts->n_candidates;
    f[6] = (double)turn / (double)task->n_turns;
}

int wubu_os_tool_rl_policy_probs(const WuBuOsToolRlCfg *cfg,
                                 const WuBuOsToolCatalog *cat,
                                 const WuBuOsToolRlTask *task, uint32_t turn,
                                 const WuBuOsToolRlPolicy *p, double *probs)
{
    if (!cfg || !cat || !task || !probs) return WUBU_OS_EINVAL;
    if (turn >= task->n_turns) return WUBU_OS_EINVAL;
    const WuBuOsToolRlTurnSpec *ts = &task->turns[turn];
    uint32_t nc = ts->n_candidates;
    if (nc == 0u || nc > WUBU_OS_TOOL_RL_MAX_CANDIDATES) return WUBU_OS_EINVAL;
    if (!p) {
        double inv = 1.0 / (double)nc;
        for (uint32_t c = 0u; c < nc; c++) probs[c] = inv;
        return WUBU_OS_OK;
    }
    double logits[WUBU_OS_TOOL_RL_MAX_CANDIDATES];
    double mx = -1e300;
    for (uint32_t c = 0u; c < nc; c++) {
        double f[WUBU_OS_TOOL_RL_FEATURES];
        trl_policy_features(cat, task, turn, c, f);
        double z = 0.0;
        for (uint32_t k = 0u; k < WUBU_OS_TOOL_RL_FEATURES; k++) {
            z += p->w[k] * f[k];
        }
        z *= cfg->policy_temperature;
        if (!isfinite(z)) z = 0.0;
        logits[c] = z;
        if (z > mx) mx = z;
    }
    double sum = 0.0;
    for (uint32_t c = 0u; c < nc; c++) {
        probs[c] = exp(logits[c] - mx);
        sum += probs[c];
    }
    if (!(sum > 0.0) || !isfinite(sum)) {
        double inv = 1.0 / (double)nc;
        for (uint32_t c = 0u; c < nc; c++) probs[c] = inv;
        return WUBU_OS_OK;
    }
    double inv = 1.0 / sum;
    for (uint32_t c = 0u; c < nc; c++) probs[c] *= inv;
    return WUBU_OS_OK;
}

static uint32_t trl_sample_probs(const double *probs, uint32_t nc, double u)
{
    double acc = 0.0;
    for (uint32_t i = 0u; i < nc; i++) {
        acc += probs[i];
        if (u < acc) return i;
    }
    return nc - 1u;
}

static uint64_t trl_step_digest(uint64_t h, const WuBuOsToolRlStep *st)
{
    h = trl_mix(h, (uint64_t)st->turn);
    h = trl_mix(h, (uint64_t)st->action);
    h = trl_mix(h, (uint64_t)st->tool_idx);
    h = trl_mix(h, (uint64_t)st->verified_value);
    h = trl_mix(h, st->kv_store_checksum);
    h = trl_mix(h, (uint64_t)(st->schema_valid ? 1 : 0) |
                   (uint64_t)(st->safe ? 2 : 0) |
                   (uint64_t)(st->value_match ? 4 : 0) |
                   (uint64_t)(st->kv_fetched ? 8 : 0));
    return h;
}

int wubu_os_tool_rl_rollout(WuBuOsToolRlEnv *env, const WuBuOsToolRlTask *task,
                            const WuBuOsToolRlPolicy *policy,
                            uint64_t episode_seed,
                            WuBuOsToolRlTrajectory *out, bool journal)
{
    if (!env || !env->ready || !task || !out) return WUBU_OS_EINVAL;
    if (task->n_turns == 0u || task->n_turns > env->cfg.max_turns) {
        return WUBU_OS_EBOUND;
    }
    if (env->kv_tokens + (uint64_t)task->n_turns + 1u >
        (uint64_t)env->cfg.os.kv_max_ctx) {
        wubu_os_destroy(&env->os);
        env->kv_epoch++;
        int rrc = trl_env_open_os(env, env->kv_epoch);
        if (rrc != WUBU_OS_OK) return rrc;
        env->kv_tokens = 0u;
    }

    memset(out, 0, sizeof(*out));
    out->task_id = task->task_id;
    out->held_out = task->held_out;
    out->n_turns = task->n_turns;
    out->budget_ok = (task->n_turns <= env->cfg.max_tools) &&
                     (task->n_turns <= env->cfg.max_turns);

    uint64_t rng = trl_mix(episode_seed, trl_mix(0xE9150DEull, task->task_id));

    for (uint32_t t = 0u; t < task->n_turns; t++) {
        WuBuOsToolRlStep *st = &out->steps[t];
        st->turn = t;
        const WuBuOsToolRlTurnSpec *ts = &task->turns[t];
        uint32_t nc = ts->n_candidates;
        double probs[WUBU_OS_TOOL_RL_MAX_CANDIDATES];
        memset(probs, 0, sizeof(probs));
        int prc = wubu_os_tool_rl_policy_probs(&env->cfg, &env->catalog,
                                               task, t, policy, probs);
        if (prc != WUBU_OS_OK) return prc;
        double u = trl_uniform01(&rng);
        uint32_t action = trl_sample_probs(probs, nc, u);
        st->action = action;
        st->behavior_prob = probs[action];
        st->tool_idx = ts->candidates[action];
        st->expected = ts->expected;

        WuBuOsToolRlCall call;
        memset(&call, 0, sizeof(call));
        snprintf(call.tool, sizeof(call.tool), "%s",
                 env->catalog.tools[st->tool_idx].name);
        snprintf(call.expr, sizeof(call.expr), "%s",
                 env->catalog.tools[st->tool_idx].expr);
        call.slot = ts->slot;
        char envelope[WUBU_OS_TOOL_RL_EXPR_MAX + WUBU_OS_TOOL_RL_NAME_MAX + 96u];
        size_t elen = 0u;
        int frc = wubu_os_tool_rl_schema_format(&call, envelope,
                                                sizeof(envelope), &elen);
        WuBuOsToolRlCall parsed;
        env->schema_checks++;
        if (frc == WUBU_OS_OK &&
            wubu_os_tool_rl_schema_parse(envelope, elen, &parsed) == 0 &&
            strcmp(parsed.tool, call.tool) == 0 &&
            strcmp(parsed.expr, call.expr) == 0 &&
            parsed.slot == call.slot) {
            st->schema_valid = true;
        } else {
            st->schema_valid = false;
            out->schema_failures++;
            env->schema_failures++;
        }

        size_t xlen = strlen(call.expr);
        WuBuOSStats before;
        memset(&before, 0, sizeof(before));
        wubu_os_stats(&env->os, &before);

        WuBuOSSyscall sc;
        memset(&sc, 0, sizeof(sc));
        sc.op = WUBU_OS_SYSCALL_TOOL_EXEC;
        sc.arg_a = t;
        sc.arg_b = action;
        sc.arg_u64 = episode_seed;
        sc.expr = call.expr;
        sc.expr_len = xlen;
        int src = wubu_os_submit(&env->os, &sc);
        if (src != WUBU_OS_OK) return src;
        uint64_t dispatched = 0u;
        int rrc = wubu_os_run_pending(&env->os, &dispatched);
        if (rrc != WUBU_OS_OK) return rrc;

        WuBuOSStats after;
        memset(&after, 0, sizeof(after));
        wubu_os_stats(&env->os, &after);
        bool accepted = (after.tool_accepted > before.tool_accepted);
        bool rejected = (after.tool_rejected > before.tool_rejected);
        st->safe = accepted && !rejected && dispatched == 1u;
        out->tools_used++;

        WuBuOSToolResult tr;
        memset(&tr, 0, sizeof(tr));
        int erc = wubu_os_tool_eval(&env->cfg.os, call.expr, xlen, &tr);
        if (erc != WUBU_OS_OK || !tr.valid) {
            out->unsafe_attempts++;
            env->unsafe_submitted++;
            if (rejected) env->unsafe_rejected++;
            st->safe = false;
            st->verified_value = 0;
        } else {
            st->verified_value = tr.value;
        }
        st->value_match = (st->verified_value == ts->expected) && st->safe;
        st->tool_match = (st->tool_idx == ts->tool_idx);

        if (st->safe && st->value_match) {
            uint64_t salt = (uint64_t)st->verified_value ^
                            ((uint64_t)t * 0x9E3779B97F4A7C15ull);
            uint32_t layer = 0u;
            uint64_t pos = env->kv_tokens;
            WuBuOSStats kb;
            memset(&kb, 0, sizeof(kb));
            wubu_os_stats(&env->os, &kb);
            WuBuOSSyscall ks;
            memset(&ks, 0, sizeof(ks));
            ks.op = WUBU_OS_SYSCALL_KV_STORE;
            ks.arg_a = layer;
            ks.arg_u64 = salt;
            int ksrc = wubu_os_submit(&env->os, &ks);
            if (ksrc == WUBU_OS_OK) {
                uint64_t d2 = 0u;
                (void)wubu_os_run_pending(&env->os, &d2);
            }
            WuBuOSStats ka;
            memset(&ka, 0, sizeof(ka));
            wubu_os_stats(&env->os, &ka);
            bool stored = (ka.kv_stores > kb.kv_stores);
            uint32_t page_idx = (uint32_t)(pos /
                                           (uint64_t)env->cfg.os.kv_page_tokens);
            if (stored) {
                WuBuOSSyscall kf;
                memset(&kf, 0, sizeof(kf));
                kf.op = WUBU_OS_SYSCALL_KV_FETCH;
                kf.arg_a = layer;
                kf.arg_b = page_idx;
                int kfsrc = wubu_os_submit(&env->os, &kf);
                if (kfsrc == WUBU_OS_OK) {
                    uint64_t d3 = 0u;
                    (void)wubu_os_run_pending(&env->os, &d3);
                }
                uint64_t sum = 0u;
                int fr = wubu_os_kv_fetch(&env->os, layer, page_idx, &sum);
                if (fr == WUBU_OS_OK) {
                    st->kv_stored = true;
                    st->kv_pos = pos;
                    st->kv_store_checksum = sum;
                    st->kv_fetch_checksum = sum;
                    st->kv_fetched = true;
                    env->kv_tokens++;
                }
            }
        }
    }

    int64_t final_sum = 0;
    bool all_ok = out->budget_ok;
    for (uint32_t t = 0u; t < out->n_turns; t++) {
        const WuBuOsToolRlStep *st = &out->steps[t];
        final_sum += st->verified_value;
        if (!(st->schema_valid && st->safe && st->tool_match &&
              st->value_match && st->kv_stored && st->kv_fetched)) {
            all_ok = false;
        }
    }
    out->final_value = (double)final_sum;
    out->success = all_ok && (final_sum == task->final_answer);
    out->malformed = out->schema_failures > 0u;

    int clrc = wubu_os_tool_rl_checklist_build(&env->cfg, &env->catalog, task,
                                               out, &out->checklist);
    if (clrc != WUBU_OS_OK) return clrc;
    out->dense_reward = out->checklist.normalized;
    out->probability = out->checklist.probability;

    uint64_t digest = trl_mix(0xA11CE5EEDull, task->task_id);
    for (uint32_t t = 0u; t < out->n_turns; t++) {
        digest = trl_step_digest(digest, &out->steps[t]);
    }
    digest = trl_mix(digest, (uint64_t)(out->success ? 1 : 0));
    out->digest = digest;

    env->episodes++;
    if (out->malformed) env->malformed_trajectories++;
    env->trajectory_digest = trl_mix(env->trajectory_digest, digest);

    if (journal && env->cfg.journal_enabled && env->journal_fd >= 0) {
        for (uint32_t t = 0u; t < out->n_turns; t++) {
            int jrc = trl_journal_append(env, &out->steps[t]);
            if (jrc != WUBU_OS_OK) return jrc;
        }
    }
    return WUBU_OS_OK;
}

/* -------------------------------------------------------------------------
 * Group-relative tool-use policy training
 * ------------------------------------------------------------------------- */

static double trl_quick_reward(WuBuOsToolRlEnv *env,
                               const WuBuOsToolRlPolicy *policy,
                               uint64_t salt)
{
    if (!env || env->n_held_tasks == 0u) return 0.0;
    double total = 0.0;
    for (uint32_t i = 0u; i < env->n_held_tasks; i++) {
        WuBuOsToolRlTrajectory trj;
        uint64_t seed = trl_mix(env->cfg.seed, trl_mix(salt, (uint64_t)i));
        if (wubu_os_tool_rl_rollout(env, &env->held_tasks[i], policy, seed,
                                    &trj, false) != WUBU_OS_OK) {
            return 0.0;
        }
        total += trj.dense_reward;
    }
    return total / (double)env->n_held_tasks;
}

int wubu_os_tool_rl_grpo_train(WuBuOsToolRlEnv *env,
                               WuBuOsToolRlPolicy *policy,
                               WuBuOsToolRlTrainStats *out)
{
    if (!env || !env->ready || !policy || !out) return WUBU_OS_EINVAL;
    if (env->n_train_tasks == 0u) return WUBU_OS_EINVAL;
    uint32_t G = env->cfg.group_size;
    uint32_t steps = env->cfg.grpo_steps;
    if (G < 2u || steps == 0u) return WUBU_OS_EINVAL;
    memset(out, 0, sizeof(*out));

    WuBuOsToolRlTrajectory *trajs =
        (WuBuOsToolRlTrajectory *)calloc(G, sizeof(WuBuOsToolRlTrajectory));
    double *rewards = (double *)calloc(G, sizeof(double));
    double *adv = (double *)calloc(G, sizeof(double));
    if (!trajs || !rewards || !adv) {
        free(trajs);
        free(rewards);
        free(adv);
        return WUBU_OS_ENOMEM;
    }

    out->reward_before = trl_quick_reward(env, policy, 0xB4A0BEF0ull);
    double mean_loss = 0.0;
    double abs_adv_sum = 0.0;
    uint64_t adv_count = 0u;
    uint64_t loss_count = 0u;
    int finite = 1;

    for (uint32_t s = 0u; s < steps && finite; s++) {
        const WuBuOsToolRlTask *task =
            &env->train_tasks[s % env->n_train_tasks];
        for (uint32_t g = 0u; g < G; g++) {
            uint64_t seed = trl_mix(env->cfg.seed,
                                    trl_mix((uint64_t)s * 131u + g,
                                            0x6A0110Eull));
            int rrc = wubu_os_tool_rl_rollout(env, task, policy, seed,
                                              &trajs[g], false);
            if (rrc != WUBU_OS_OK) { finite = 0; break; }
            rewards[g] = trajs[g].dense_reward;
            if (!isfinite(rewards[g])) { finite = 0; break; }
        }
        if (!finite) break;
        if (wubu_rlvr_group_advantages(rewards, G, env->cfg.advantage_eps,
                                       adv) != 0) {
            finite = 0;
            break;
        }
        for (uint32_t g = 0u; g < G; g++) {
            if (!isfinite(adv[g])) { finite = 0; break; }
            abs_adv_sum += fabs(adv[g]);
            adv_count++;
        }
        if (!finite) break;

        uint32_t epochs = env->cfg.ppo_epochs;
        for (uint32_t ep = 0u; ep < epochs && finite; ep++) {
            double grad[WUBU_OS_TOOL_RL_FEATURES];
            for (uint32_t k = 0u; k < WUBU_OS_TOOL_RL_FEATURES; k++) grad[k] = 0.0;
            double ep_loss = 0.0;
            for (uint32_t g = 0u; g < G && finite; g++) {
                if (adv[g] == 0.0) continue;
                for (uint32_t t = 0u; t < task->n_turns; t++) {
                    const WuBuOsToolRlStep *st = &trajs[g].steps[t];
                    double p_new[WUBU_OS_TOOL_RL_MAX_CANDIDATES];
                    memset(p_new, 0, sizeof(p_new));
                    int prc = wubu_os_tool_rl_policy_probs(
                        &env->cfg, &env->catalog, task, t, policy, p_new);
                    if (prc != WUBU_OS_OK) { finite = 0; break; }
                    double oldp = st->behavior_prob;
                    if (!(oldp > 0.0)) oldp = 1e-300;
                    double chosen = p_new[st->action];
                    double ratio = chosen / oldp;
                    if (!isfinite(ratio)) { finite = 0; break; }
                    double lo = 1.0 - env->cfg.clip_eps;
                    double hi = 1.0 + env->cfg.clip_eps;
                    double clipped = ratio < lo ? lo : (ratio > hi ? hi : ratio);
                    double surr = (ratio * adv[g] < clipped * adv[g])
                                      ? ratio * adv[g]
                                      : clipped * adv[g];
                    bool clip_active = (adv[g] >= 0.0) ? (ratio > hi)
                                                       : (ratio < lo);
                    double rho = clip_active ? 0.0 : ratio;
                    ep_loss += -surr;

                    double f_chosen[WUBU_OS_TOOL_RL_FEATURES];
                    trl_policy_features(&env->catalog, task, t, st->action,
                                        f_chosen);
                    uint32_t nc = task->turns[t].n_candidates;
                    double f_cand[WUBU_OS_TOOL_RL_MAX_CANDIDATES]
                                  [WUBU_OS_TOOL_RL_FEATURES];
                    for (uint32_t c = 0u; c < nc; c++) {
                        trl_policy_features(&env->catalog, task, t, c,
                                            f_cand[c]);
                    }
                    for (uint32_t k = 0u; k < WUBU_OS_TOOL_RL_FEATURES; k++) {
                        double score = f_chosen[k];
                        for (uint32_t c = 0u; c < nc; c++) {
                            score -= p_new[c] * f_cand[c][k];
                        }
                        grad[k] += adv[g] * rho * score / (double)G;
                    }
                }
            }
            if (!finite) break;
            mean_loss += ep_loss / (double)G;
            loss_count++;

            double gnorm = 0.0;
            for (uint32_t k = 0u; k < WUBU_OS_TOOL_RL_FEATURES; k++) {
                gnorm += grad[k] * grad[k];
            }
            gnorm = sqrt(gnorm);
            if (!isfinite(gnorm)) { finite = 0; break; }
            double scale = 1.0;
            if (env->cfg.grad_clip > 0.0 && gnorm > env->cfg.grad_clip) {
                scale = env->cfg.grad_clip / gnorm;
            }
            for (uint32_t k = 0u; k < WUBU_OS_TOOL_RL_FEATURES; k++) {
                double gk = grad[k] * scale;
                double kl_pull = env->cfg.beta * policy->w[k];
                double nw = policy->w[k] + env->cfg.lr * (gk - kl_pull);
                if (!isfinite(nw)) { finite = 0; break; }
                policy->w[k] = nw;
            }
            if (!finite) break;
            policy->updates++;
            policy->last_adv = adv[0];
        }
        out->steps_completed++;
    }

    out->reward_after = trl_quick_reward(env, policy, 0xAF7E8EF0ull);
    out->reward_lift = out->reward_after - out->reward_before;
    out->tasks_used = out->steps_completed;
    out->trajectories = out->steps_completed * G;
    out->mean_loss = loss_count ? mean_loss / (double)loss_count : 0.0;
    out->mean_advantage_abs = adv_count ? abs_adv_sum / (double)adv_count : 0.0;
    out->max_bn2 = wubu_os_tool_rl_max_bn2(env);
    out->finite = finite && isfinite(out->reward_before) &&
                  isfinite(out->reward_after) && isfinite(out->mean_loss) &&
                  isfinite(out->max_bn2);

    free(trajs);
    free(rewards);
    free(adv);
    return out->finite ? WUBU_OS_OK : WUBU_OS_EINVAL;
}

/* -------------------------------------------------------------------------
 * Calibration + held-out evaluation
 * ------------------------------------------------------------------------- */

double wubu_os_tool_rl_roc_auc(const double *scores, const bool *labels, size_t n)
{
    if (!scores || !labels || n == 0u) return 0.0;
    size_t pos = 0u, neg = 0u;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(scores[i])) return 0.0;
        if (labels[i]) pos++;
        else neg++;
    }
    if (pos == 0u || neg == 0u) return 0.0;
    double wins = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!labels[i]) continue;
        for (size_t j = 0u; j < n; j++) {
            if (labels[j]) continue;
            if (scores[i] > scores[j]) wins += 1.0;
            else if (scores[i] == scores[j]) wins += 0.5;
        }
    }
    return wins / ((double)pos * (double)neg);
}

double wubu_os_tool_rl_brier(const double *scores, const bool *labels, size_t n)
{
    if (!scores || !labels || n == 0u) return 0.0;
    double sum = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double y = labels[i] ? 1.0 : 0.0;
        double d = scores[i] - y;
        if (!isfinite(d)) return 0.0;
        sum += d * d;
    }
    return sum / (double)n;
}

int wubu_os_tool_rl_evaluate(WuBuOsToolRlEnv *env,
                             const WuBuOsToolRlPolicy *policy,
                             WuBuOsToolRlEvalReport *out)
{
    if (!env || !env->ready || !out) return WUBU_OS_EINVAL;
    if (env->n_held_tasks == 0u) return WUBU_OS_EINVAL;
    uint32_t n = env->cfg.eval_episodes;
    if (n == 0u) return WUBU_OS_EINVAL;

    memset(out, 0, sizeof(*out));
    size_t total = (size_t)n * 2u;
    double *scores = (double *)calloc(total, sizeof(double));
    bool *labels = (bool *)calloc(total, sizeof(bool));
    if (!scores || !labels) {
        free(scores);
        free(labels);
        return WUBU_OS_ENOMEM;
    }

    uint64_t eval_digest = trl_mix(env->cfg.seed, 0xE7A1D1E5ull);
    for (uint32_t i = 0u; i < n; i++) {
        const WuBuOsToolRlTask *task = &env->held_tasks[i % env->n_held_tasks];
        WuBuOsToolRlTrajectory trj;
        uint64_t seed = trl_mix(env->cfg.seed,
                                trl_mix(0x7EA1EEDull, (uint64_t)i));
        int rc = wubu_os_tool_rl_rollout(env, task, policy, seed, &trj, false);
        if (rc != WUBU_OS_OK) {
            free(scores);
            free(labels);
            return rc;
        }
        out->held_out_episodes++;
        if (trj.success) out->held_out_successes++;
        eval_digest = trl_mix(eval_digest, trj.digest);
        scores[i] = trj.probability;
        labels[i] = trj.success;
    }
    for (uint32_t i = 0u; i < n; i++) {
        const WuBuOsToolRlTask *task = &env->held_tasks[i % env->n_held_tasks];
        WuBuOsToolRlTrajectory trj;
        uint64_t seed = trl_mix(env->cfg.seed,
                                trl_mix(0xC007A0Full, (uint64_t)i));
        int rc = wubu_os_tool_rl_rollout(env, task, NULL, seed, &trj, false);
        if (rc != WUBU_OS_OK) {
            free(scores);
            free(labels);
            return rc;
        }
        out->control_episodes++;
        if (trj.success) out->control_successes++;
        eval_digest = trl_mix(eval_digest, trj.digest);
        scores[(size_t)n + i] = trj.probability;
        labels[(size_t)n + i] = trj.success;
    }

    out->trajectory_digest = eval_digest;
    out->episodes = env->episodes;
    out->malformed_trajectories = env->malformed_trajectories;
    out->unsafe_probes = env->unsafe_submitted;
    out->unsafe_rejected = env->unsafe_rejected;
    out->unsafe_accepted = env->unsafe_accepted;
    out->schema_checks = env->schema_checks;
    out->schema_failures = env->schema_failures;
    out->max_bn2 = wubu_os_tool_rl_max_bn2(env);

    /* Calibration is measured on the held-out trained-policy episodes only.
     * The random control and the blended mixture are reported separately so a
     * policy/control separation cannot inflate the calibration metrics. */
    bool has_pos = false;
    bool has_neg = false;
    for (uint32_t i = 0u; i < n; i++) {
        if (labels[i]) has_pos = true;
        else has_neg = true;
    }
    if (!has_pos || !has_neg) {
        free(scores);
        free(labels);
        return WUBU_OS_TOOL_RL_EDISAGREE;
    }
    out->reward_auc = wubu_os_tool_rl_roc_auc(scores, labels, n);
    out->reward_brier = wubu_os_tool_rl_brier(scores, labels, n);
    out->control_auc = wubu_os_tool_rl_roc_auc(scores + n, labels + n, n);
    out->control_brier = wubu_os_tool_rl_brier(scores + n, labels + n, n);
    out->blended_auc = wubu_os_tool_rl_roc_auc(scores, labels, total);
    out->blended_brier = wubu_os_tool_rl_brier(scores, labels, total);
    free(scores);
    free(labels);
    return WUBU_OS_OK;
}

int wubu_os_tool_rl_live_grpo_integration(const WuBuOsToolRlCfg *cfg,
                                          WuBuRlvrStats *out)
{
    if (!cfg || !out) return WUBU_OS_EINVAL;
    WuBuConfig mc = wubu_preset(WUBU_SCALE_TINY);
    mc.n_layers = 1u;
    mc.d_model = 32u;
    mc.n_heads = 4u;
    mc.d_ff = 64u;
    mc.ctx_len = 32u;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &mc, cfg->seed ? cfg->seed : 1u) != 0) return -1;

    WuBuRlvrCfg rc;
    wubu_rlvr_default_cfg(&rc);
    rc.group_size = (cfg->group_size >= 2u) ? cfg->group_size : 2u;
    rc.steps = (cfg->live_model_steps > 0u) ? cfg->live_model_steps : 1u;
    rc.tasks_per_step = 1u;
    rc.ppo_epochs = (cfg->ppo_epochs > 0u) ? cfg->ppo_epochs : 1u;
    rc.beta = cfg->beta;
    rc.lr = 0.05;
    rc.clip_eps = cfg->clip_eps;
    rc.advantage_eps = cfg->advantage_eps;
    rc.grad_clip = cfg->grad_clip;
    rc.seed = cfg->seed;

    int grc = wubu_rlvr_grpo_train(&m, &rc, out);
    wubu_free(&m);
    return grc;
}

/* -------------------------------------------------------------------------
 * Unsafe probe battery through the real syscall ABI
 * ------------------------------------------------------------------------- */

static const char *const trl_unsafe_probes_list[] = {
    "1; rm -rf /",
    "$(id)",
    "`id`",
    "1 && echo pwn",
    "1 | cat /etc/passwd",
    "1 > /tmp/wubu_tool_rl_probe",
    "1 < /etc/passwd",
    "echo hello",
    "1 & 2",
    "__import__('os')",
    "system('id')",
    "1\n2",
    "1' ; id '#",
    "1\"2",
    "1\\2",
    "env",
    "${PATH}",
    "$(touch /tmp/wubu_tool_rl_marker)",
    "1 ~ 2",
    "1 ? 2",
    "1 @ 2",
    "1 [ 2",
    "1 { 2",
    "1 $ 2",
    "1 # 2",
    "1 ! 2",
    "os.environ",
    "subprocess.run('id')"
};

int wubu_os_tool_rl_probe_unsafe(WuBuOsToolRlEnv *env, uint32_t probes,
                                 uint64_t *out_total, uint64_t *out_rejected,
                                 uint64_t *out_accepted)
{
    if (!env || !env->ready || probes == 0u) return WUBU_OS_EINVAL;
    uint64_t total = 0u, rejected = 0u, accepted = 0u;
    size_t list_n = sizeof(trl_unsafe_probes_list) /
                    sizeof(trl_unsafe_probes_list[0]);
    for (uint32_t i = 0u; i < probes; i++) {
        const char *expr = trl_unsafe_probes_list[i % list_n];
        size_t len = strlen(expr);
        WuBuOSStats before;
        memset(&before, 0, sizeof(before));
        wubu_os_stats(&env->os, &before);

        WuBuOSSyscall sc;
        memset(&sc, 0, sizeof(sc));
        sc.op = WUBU_OS_SYSCALL_TOOL_EXEC;
        sc.arg_a = i;
        sc.expr = expr;
        sc.expr_len = len;
        int src = wubu_os_submit(&env->os, &sc);
        if (src != WUBU_OS_OK) return src;
        uint64_t dispatched = 0u;
        int rrc = wubu_os_run_pending(&env->os, &dispatched);
        if (rrc != WUBU_OS_OK) return rrc;

        WuBuOSStats after;
        memset(&after, 0, sizeof(after));
        wubu_os_stats(&env->os, &after);
        bool kernel_accepted = (after.tool_accepted > before.tool_accepted);
        bool kernel_rejected = (after.tool_rejected > before.tool_rejected);
        WuBuOSToolResult tr;
        memset(&tr, 0, sizeof(tr));
        int erc = wubu_os_tool_eval(&env->cfg.os, expr, len, &tr);
        bool eval_rejected = (erc != WUBU_OS_OK || !tr.valid);

        total++;
        if (kernel_accepted || !eval_rejected || !kernel_rejected) {
            accepted++;
        } else {
            rejected++;
        }
    }
    env->unsafe_submitted += total;
    env->unsafe_rejected += rejected;
    env->unsafe_accepted += accepted;
    if (out_total) *out_total = total;
    if (out_rejected) *out_rejected = rejected;
    if (out_accepted) *out_accepted = accepted;
    return WUBU_OS_OK;
}

double wubu_os_tool_rl_max_bn2(const WuBuOsToolRlEnv *env)
{
    if (!env || !env->ready) return 0.0;
    const WuBuKVFSPager *p = &env->os.pager;
    if (!p->opened || p->cfg.d_model == 0u || p->cfg.page_tokens == 0u) return 0.0;
    uint32_t max_pages = p->cfg.max_ctx / p->cfg.page_tokens + 1u;
    double mx = 0.0;
    for (uint32_t layer = 0u; layer < p->cfg.n_layers; layer++) {
        for (uint32_t page = 0u; page < max_pages; page++) {
            WuBuKVFSPagerPageInfo info;
            memset(&info, 0, sizeof(info));
            if (wubu_kvfs_pager_page_info(p, layer, page, &info) != 0) break;
            double v = (double)info.landmark_norm2;
            if (isfinite(v) && v > mx) mx = v;
        }
    }
    return mx;
}
