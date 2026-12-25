/*
 * wubu_curriculum.h -- WuBu Zero-Download Streaming Curriculum & Data Quality Engine.
 *
 * Self-contained C11 implementation of the data-curriculum wave:
 *   - EXP3 multi-armed bandit with dynamic basin temperature across Parquet basins
 *   - Streaming xxHash64, Bloom filter, Count-Min sketch, MinHash LSH and
 *     open-addressing near-duplicate filtering
 *   - Difficulty-aware loss-gradient curriculum weighting with adaptive pacing
 *   - Perplexity/entropy anomaly quarantine with hysteresis and basin blocking
 *   - Deterministic resumable stream cursor + bandit/dedup state serialization
 *   - Synthetic self-play verification buffer with without-replacement sampling
 *
 * Every threshold, capacity and schedule rate lives in a config struct; nothing
 * is hardcoded into the algorithms and all names remain timeless.
 */
#ifndef WUBU_CURRICULUM_H
#define WUBU_CURRICULUM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define WUBU_CURRICULUM_MAX_BASINS 64u
#define WUBU_CURSOR_TEXT_MAX 1024u

/* ========================================================================== */
/* 1. Streaming xxHash64                                                      */
/* ========================================================================== */

typedef struct {
    uint64_t      total_len;
    uint64_t      v1, v2, v3, v4;
    uint64_t      seed;
    unsigned char mem[32];
    size_t        memsize;
} WuBuXxHash64;

void     wubu_xxh64_init(WuBuXxHash64 *st, uint64_t seed);
void     wubu_xxh64_update(WuBuXxHash64 *st, const void *data, size_t len);
uint64_t wubu_xxh64_digest(const WuBuXxHash64 *st);
uint64_t wubu_xxh64(const void *data, size_t len, uint64_t seed);

/* ========================================================================== */
/* 2. Deterministic RNG (SplitMix64)                                          */
/* ========================================================================== */

typedef struct {
    uint64_t state;
} WuBuRng;

void     wubu_rng_seed(WuBuRng *rng, uint64_t seed);
uint64_t wubu_rng_next(WuBuRng *rng);
double   wubu_rng_uniform(WuBuRng *rng);
uint32_t wubu_rng_bounded(WuBuRng *rng, uint32_t bound);
void     wubu_rng_shuffle_u32(WuBuRng *rng, uint32_t *arr, uint32_t n);

/* ========================================================================== */
/* 3. Text statistics, byte-bigram model and quality gates                    */
/* ========================================================================== */

double wubu_byte_entropy_bits(const uint8_t *data, size_t len);
double wubu_line_repeat_ratio(const uint8_t *data, size_t len,
                              uint32_t *line_hashes, uint32_t max_hashes);
size_t wubu_text_normalize_whitespace(const char *in, size_t len,
                                      char *out, size_t out_cap);

typedef struct {
    uint64_t unigram[256];
    uint64_t bigram[256][256];
    uint64_t total;
} WuBuByteBigramModel;

void   wubu_bigram_init(WuBuByteBigramModel *m);
void   wubu_bigram_train(WuBuByteBigramModel *m, const uint8_t *data, size_t len);
double wubu_bigram_cross_entropy(const WuBuByteBigramModel *m,
                                 const uint8_t *data, size_t len,
                                 double smoothing);

typedef enum {
    WUBU_QUALITY_OK = 0,
    WUBU_QUALITY_TOO_SHORT,
    WUBU_QUALITY_TOO_LONG,
    WUBU_QUALITY_LOW_DIVERSITY,
    WUBU_QUALITY_LOW_ENTROPY,
    WUBU_QUALITY_HIGH_ENTROPY,
    WUBU_QUALITY_REPETITIVE_LINES,
    WUBU_QUALITY_PERPLEXITY_LOW,
    WUBU_QUALITY_PERPLEXITY_HIGH,
    WUBU_QUALITY_TOKEN_DIVERSITY,
    WUBU_QUALITY_ARG
} WuBuQualityReason;

typedef struct {
    uint32_t min_doc_bytes;
    uint32_t max_doc_bytes;
    uint32_t min_unique_bytes;
    uint32_t min_unique_tokens;
    uint32_t min_token_len;
    uint32_t token_table_log2;
    uint32_t line_table_log2;
    double   min_entropy_bits;
    double   max_entropy_bits;
    double   max_line_repeat_ratio;
    double   min_bigram_perplexity;
    double   max_bigram_perplexity;
    double   bigram_smoothing;
    double   anneal_strictness;
    uint64_t min_bigram_train_bytes;
} WuBuQualityConfig;

typedef struct {
    bool     accepted;
    uint32_t reason;
    double   entropy_bits;
    double   bigram_perplexity;
    double   line_repeat_ratio;
    uint32_t unique_bytes;
    uint32_t unique_tokens;
} WuBuQualityReport;

void wubu_quality_config_default(WuBuQualityConfig *cfg);
void wubu_quality_evaluate(const WuBuByteBigramModel *bigram,
                           const WuBuQualityConfig *cfg,
                           bool anneal_mode,
                           const uint8_t *data, size_t len,
                           WuBuQualityReport *out);
const char *wubu_quality_reason_name(uint32_t reason);

/* ========================================================================== */
/* 4. Streaming near-duplicate filter                                         */
/* ========================================================================== */

typedef enum {
    WUBU_DEDUP_ACCEPT = 0,
    WUBU_DEDUP_REJECT_EXACT,
    WUBU_DEDUP_REJECT_BLOOM,
    WUBU_DEDUP_REJECT_MINHASH,
    WUBU_DEDUP_REJECT_COUNTMIN,
    WUBU_DEDUP_REJECT_FRACTION,
    WUBU_DEDUP_REJECT_PAGE,
    WUBU_DEDUP_REJECT_ARG
} WuBuDedupDecision;

typedef struct {
    uint64_t seed;
    uint32_t shingle_bytes;
    uint32_t minhash_rows;
    uint32_t minhash_bands;
    double   jaccard_threshold;
    uint32_t bloom_bits_log2;
    uint32_t bloom_hashes;
    uint32_t exact_window_log2;
    uint32_t lsh_buckets_log2;
    uint32_t lsh_bucket_cap;
    uint32_t open_table_log2;
    uint32_t countmin_depth;
    uint32_t countmin_width_log2;
    uint32_t chunk_bytes;
    double   max_dup_fraction;
    uint32_t countmin_max_count;
} WuBuDedupConfig;

typedef struct {
    WuBuDedupConfig cfg;

    uint64_t *exact_keys;
    uint8_t  *exact_used;
    uint32_t  exact_cap;
    uint32_t  exact_count;

    uint64_t *bloom;
    size_t    bloom_words;

    uint64_t *lsh_sigs;
    uint32_t *lsh_counts;
    uint32_t  lsh_cap;
    uint32_t  lsh_rows;
    uint32_t  lsh_bands;
    uint32_t  lsh_rows_per_band;
    uint32_t  lsh_buckets;

    uint64_t *open_keys;
    uint8_t  *open_used;
    uint32_t  open_cap;
    uint32_t  open_count;

    uint16_t *cm_sketch;
    uint32_t  cm_depth;
    uint32_t  cm_width;

    uint64_t *scratch_sig;
    uint8_t  *norm_buf;
    size_t    norm_cap;
    uint64_t *block_hashes;

    uint64_t  docs_seen;
    uint64_t  docs_accepted;
    uint64_t  docs_rejected;
    uint64_t  reject_exact;
    uint64_t  reject_bloom;
    uint64_t  reject_minhash;
    uint64_t  reject_countmin;
    uint64_t  reject_fraction;
    uint64_t  page_skips;
    uint64_t  bytes_seen;
    uint64_t  bytes_accepted;
    uint64_t  bloom_probes;
    uint64_t  bloom_hits;
} WuBuDedupFilter;

void wubu_dedup_config_default(WuBuDedupConfig *cfg);
int  wubu_dedup_init(WuBuDedupFilter *f, const WuBuDedupConfig *cfg);
void wubu_dedup_destroy(WuBuDedupFilter *f);
uint32_t wubu_dedup_check(WuBuDedupFilter *f, const uint8_t *doc, size_t len);
uint32_t wubu_dedup_check_page(WuBuDedupFilter *f, const uint8_t *page, size_t len,
                               double page_threshold);
void wubu_dedup_minhash(const WuBuDedupConfig *cfg, const uint8_t *doc, size_t len,
                        uint64_t *sig);
double wubu_dedup_jaccard(const uint64_t *sig_a, const uint64_t *sig_b,
                          uint32_t rows);
uint64_t wubu_dedup_state_hash(const WuBuDedupFilter *f);
int  wubu_dedup_save(const WuBuDedupFilter *f, const char *path);
int  wubu_dedup_load(WuBuDedupFilter *f, const char *path);
const char *wubu_dedup_decision_name(uint32_t decision);

/* ========================================================================== */
/* 5. EXP3 basin bandit + dynamic basin temperature scheduler                 */
/* ========================================================================== */

typedef enum {
    WUBU_REWARD_INVERSE = 0,
    WUBU_REWARD_IMPROVEMENT,
    WUBU_REWARD_ZSCORE
} WuBuRewardMode;

typedef struct {
    uint64_t        seed;
    double          eta;
    double          gamma_init;
    double          gamma_min;
    double          gamma_decay;
    double          temp_init;
    double          temp_min;
    double          temp_max;
    double          temp_lr;
    double          target_entropy_frac;
    double          min_prob;
    double          weight_min;
    double          weight_max;
    double          reward_clip_lo;
    double          reward_clip_hi;
    double          loss_clip_lo;
    double          loss_clip_hi;
    double          ema_alpha;
    double          ucb_scale;
    double          ramp_steps;
    double          worst_loss_gap;
    double          worst_boost;
    double          epoch_penalty;
    WuBuRewardMode  reward_mode;
    bool            frozen;
} WuBuBanditConfig;

typedef struct {
    WuBuBanditConfig cfg;
    uint32_t         n_basins;
    double          *weights;
    double          *probs;
    double          *ema_loss;
    double          *basin_temp;
    double          *prev_regret;
    uint64_t        *pulls;
    uint8_t         *blocked;
    uint64_t         t;
    uint64_t         lagrange_boosts;
    double           gamma;
    double           temperature;
    double           entropy;
    double           total_pulls;
    WuBuRng          rng;
} WuBuBasinBandit;

void wubu_bandit_config_default(WuBuBanditConfig *cfg);
int  wubu_bandit_init(WuBuBasinBandit *b, const WuBuBanditConfig *cfg,
                      uint32_t n_basins);
void wubu_bandit_destroy(WuBuBasinBandit *b);
int  wubu_bandit_refresh(WuBuBasinBandit *b);
int  wubu_bandit_select(WuBuBasinBandit *b, uint32_t *out_basin,
                        double *out_temp);
int  wubu_bandit_update(WuBuBasinBandit *b, uint32_t basin,
                        double loss, uint64_t samples);
int  wubu_bandit_mask(WuBuBasinBandit *b, uint32_t basin, bool blocked);
double wubu_bandit_entropy(const WuBuBasinBandit *b);
uint64_t wubu_bandit_state_hash(const WuBuBasinBandit *b);
int  wubu_bandit_serialize(const WuBuBasinBandit *b, char *buf, size_t cap);
int  wubu_bandit_deserialize(WuBuBasinBandit *b, const char *text);
int  wubu_bandit_save(const WuBuBasinBandit *b, const char *path);
int  wubu_bandit_load(WuBuBasinBandit *b, const char *path);

/* ========================================================================== */
/* 6. Difficulty-aware loss-gradient curriculum weighting                     */
/* ========================================================================== */

typedef struct {
    double   ema_alpha;
    double   var_eps;
    double   loss_clip_lo;
    double   loss_clip_hi;
    double   grad_clip;
    double   loss_weight;
    double   grad_weight;
    double   entropy_weight;
    double   entropy_ref_bits;
    double   easy_bias;
    double   hard_bias;
    double   anneal_bias_scale;
    double   weight_floor;
    double   weight_ceiling;
    double   band_low_z;
    double   band_high_z;
    double   plateau_eps;
    uint64_t plateau_patience;
    uint32_t n_buckets;
    double   bucket_length_mix;
} WuBuDifficultyConfig;

typedef struct {
    WuBuDifficultyConfig cfg;
    uint64_t steps;
    double   progress;
    bool     anneal_mode;
    double   mean_loss;
    double   var_loss;
    double   mean_grad;
    double   var_grad;
    double   ema_loss;
    double   best_loss;
    double   last_difficulty;
    double   last_weight;
    uint64_t plateau_steps;
    uint64_t accepted;
    uint64_t rejected_low;
    uint64_t rejected_high;
} WuBuDifficultyCurriculum;

void wubu_difficulty_config_default(WuBuDifficultyConfig *cfg);
int  wubu_difficulty_init(WuBuDifficultyCurriculum *c,
                          const WuBuDifficultyConfig *cfg);
void wubu_difficulty_destroy(WuBuDifficultyCurriculum *c);
void wubu_difficulty_set_progress(WuBuDifficultyCurriculum *c, double progress);
void wubu_difficulty_set_anneal(WuBuDifficultyCurriculum *c, bool anneal_mode);
int  wubu_difficulty_weigh(WuBuDifficultyCurriculum *c,
                           double loss, double grad_norm, double entropy_bits,
                           double *out_weight, double *out_difficulty);
bool wubu_difficulty_accept_loss(WuBuDifficultyCurriculum *c, double loss);
bool wubu_difficulty_is_plateau(const WuBuDifficultyCurriculum *c);
uint32_t wubu_difficulty_bucket(const WuBuDifficultyCurriculum *c,
                                double difficulty, double length_norm);
double wubu_difficulty_bucket_weight(const WuBuDifficultyCurriculum *c,
                                     uint32_t bucket);
void wubu_difficulty_set_bucket_order(const WuBuDifficultyCurriculum *c,
                                      uint32_t *order);

/* ========================================================================== */
/* 7. Perplexity / entropy anomaly quarantine                                 */
/* ========================================================================== */

typedef enum {
    WUBU_QUARANTINE_HEALTHY = 0,
    WUBU_QUARANTINE_HIGH_PERPLEXITY,
    WUBU_QUARANTINE_LOW_PERPLEXITY,
    WUBU_QUARANTINE_HIGH_ENTROPY,
    WUBU_QUARANTINE_LOW_ENTROPY,
    WUBU_QUARANTINE_ZSCORE,
    WUBU_QUARANTINE_NONFINITE
} WuBuQuarantineReason;

typedef struct {
    double   z_threshold;
    double   hysteresis;
    double   min_perplexity;
    double   max_perplexity;
    double   min_entropy_bits;
    double   max_entropy_bits;
    double   ema_alpha;
    double   var_eps;
    uint64_t warmup_samples;
    uint32_t capacity_log2;
    uint32_t release_after;
    double   max_loss;
} WuBuQuarantineConfig;

typedef struct {
    uint64_t id;
    uint32_t basin;
    uint64_t step;
    double   loss;
    double   perplexity;
    double   entropy_bits;
    uint32_t reason;
    uint32_t healthy_steps;
} WuBuQuarantineEntry;

typedef struct {
    WuBuQuarantineConfig cfg;
    WuBuQuarantineEntry *ring;
    uint32_t             cap;
    uint32_t             head;
    uint32_t             count;
    uint32_t             n_basins;
    uint8_t             *basin_blocked;
    uint32_t            *basin_healthy;
    WuBuRng              rng;
    double               ema_loss;
    double               ema_ppl;
    double               ema_entropy;
    double               mean_loss;
    double               var_loss;
    double               mean_ppl;
    double               var_ppl;
    double               mean_entropy;
    double               var_entropy;
    uint64_t             samples;
    uint64_t             healthy;
    uint64_t             quarantined;
    uint64_t             released;
    uint64_t             next_id;
} WuBuQuarantine;

void wubu_quarantine_config_default(WuBuQuarantineConfig *cfg);
int  wubu_quarantine_init(WuBuQuarantine *q, const WuBuQuarantineConfig *cfg,
                          uint32_t n_basins);
void wubu_quarantine_destroy(WuBuQuarantine *q);
uint32_t wubu_quarantine_check(WuBuQuarantine *q, uint32_t basin,
                               double loss, double entropy_bits, uint64_t step);
bool wubu_quarantine_is_blocked(const WuBuQuarantine *q, uint32_t basin);
void wubu_quarantine_release(WuBuQuarantine *q, uint32_t basin);
const WuBuQuarantineEntry *wubu_quarantine_last(const WuBuQuarantine *q);
const char *wubu_quarantine_reason_name(uint32_t reason);

/* ========================================================================== */
/* 8. Deterministic resumable stream cursor                                   */
/* ========================================================================== */

typedef struct {
    uint64_t step;
    uint64_t basin;
    uint64_t shard;
    uint64_t page;
    uint64_t row_offset;
    uint64_t byte_offset;
    uint64_t tokens_seen;
    uint64_t rng_state;
    uint64_t bandit_hash;
    uint64_t dedup_hash;
    uint64_t checksum;
} WuBuStreamCursor;

void wubu_cursor_init(WuBuStreamCursor *c);
uint64_t wubu_cursor_checksum(const WuBuStreamCursor *c);
int  wubu_cursor_serialize(const WuBuStreamCursor *c, char *buf, size_t cap);
int  wubu_cursor_deserialize(WuBuStreamCursor *c, const char *text);
int  wubu_cursor_save(const WuBuStreamCursor *c, const char *path);
int  wubu_cursor_load(WuBuStreamCursor *c, const char *path);

/* ========================================================================== */
/* 9. Synthetic self-play verification buffer                                 */
/* ========================================================================== */

typedef struct {
    uint32_t capacity;
    uint32_t max_bytes;
    uint32_t min_bytes;
    double   min_entropy_bits;
    double   max_entropy_bits;
    double   min_bigram_perplexity;
    double   max_bigram_perplexity;
    double   bigram_smoothing;
    double   max_ngram_overlap;
    uint32_t shingle_bytes;
    double   min_quality;
    double   self_play_share;
    uint64_t seed;
    uint32_t seen_table_log2;
} WuBuSelfPlayConfig;

typedef struct {
    WuBuSelfPlayConfig  cfg;
    uint8_t           **slots;
    uint32_t           *lens;
    double             *quality;
    double             *entropy;
    double             *perplexity;
    uint32_t            capacity;
    uint32_t            count;
    uint32_t            cursor;
    uint32_t           *order;
    uint32_t            order_pos;
    WuBuRng             rng;
    WuBuByteBigramModel *model;
    uint64_t           *seen_keys;
    uint8_t            *seen_used;
    uint32_t            seen_cap;
    uint32_t            seen_count;
    uint64_t            accepted;
    uint64_t            rejected_short;
    uint64_t            rejected_entropy;
    uint64_t            rejected_perplexity;
    uint64_t            rejected_dup;
    uint64_t            rejected_quality;
    uint64_t            rejected_overlap;
    uint64_t            compacted;
} WuBuSelfPlayBuffer;

void wubu_selfplay_config_default(WuBuSelfPlayConfig *cfg);
int  wubu_selfplay_init(WuBuSelfPlayBuffer *b, const WuBuSelfPlayConfig *cfg);
void wubu_selfplay_destroy(WuBuSelfPlayBuffer *b);
int  wubu_selfplay_add(WuBuSelfPlayBuffer *b, const uint8_t *text, size_t len,
                       double quality);
int  wubu_selfplay_sample(WuBuSelfPlayBuffer *b, uint32_t *out_index);
bool wubu_selfplay_should_use(WuBuSelfPlayBuffer *b);
uint32_t wubu_selfplay_compact(WuBuSelfPlayBuffer *b);
const uint8_t *wubu_selfplay_item(const WuBuSelfPlayBuffer *b, uint32_t idx,
                                  uint32_t *out_len);

/* ========================================================================== */
/* 10. Unified curriculum engine                                              */
/* ========================================================================== */

typedef struct {
    uint64_t                 seed;
    uint32_t                 n_basins;
    WuBuBanditConfig         bandit;
    WuBuDedupConfig          dedup;
    WuBuQualityConfig        quality;
    WuBuDifficultyConfig     difficulty;
    WuBuQuarantineConfig     quarantine;
    WuBuSelfPlayConfig       selfplay;
} WuBuCurriculumConfig;

typedef struct {
    bool     accepted;
    uint32_t basin;
    uint32_t dedup_decision;
    uint32_t quality_reason;
    uint32_t quarantine_reason;
    double   entropy_bits;
    double   perplexity;
    double   difficulty;
    double   weight;
    double   temperature;
    bool     quarantined_now;
} WuBuCurriculumDecision;

typedef struct {
    WuBuCurriculumConfig    cfg;
    uint32_t                n_basins;
    WuBuBasinBandit         bandit;
    WuBuDedupFilter         dedup;
    WuBuDifficultyCurriculum difficulty;
    WuBuQuarantine          quarantine;
    WuBuSelfPlayBuffer      selfplay;
    WuBuByteBigramModel    *doc_bigram;
    WuBuStreamCursor        cursor;
    WuBuRng                 rng;
    uint64_t                step;
    uint64_t                tokens_seen;
    uint64_t                docs_seen;
    uint64_t                docs_admitted;
    uint64_t                docs_rejected;
    uint64_t                selfplay_admitted;
    bool                    anneal_mode;
} WuBuCurriculumEngine;

void wubu_curriculum_config_default(WuBuCurriculumConfig *cfg);
int  wubu_curriculum_init(WuBuCurriculumEngine *e,
                          const WuBuCurriculumConfig *cfg);
void wubu_curriculum_destroy(WuBuCurriculumEngine *e);
int  wubu_curriculum_select_basin(WuBuCurriculumEngine *e,
                                  uint32_t *out_basin, double *out_temp);
int  wubu_curriculum_admit(WuBuCurriculumEngine *e, uint32_t basin,
                           const uint8_t *data, size_t len,
                           double loss, double grad_norm,
                           WuBuCurriculumDecision *out);
int  wubu_curriculum_observe(WuBuCurriculumEngine *e, uint32_t basin,
                             double loss, double grad_norm, uint64_t samples);
void wubu_curriculum_set_progress(WuBuCurriculumEngine *e, double progress);
void wubu_curriculum_set_anneal(WuBuCurriculumEngine *e, bool anneal_mode);
int  wubu_curriculum_save_cursor(WuBuCurriculumEngine *e, const char *path);
int  wubu_curriculum_load_cursor(WuBuCurriculumEngine *e, const char *path);
uint64_t wubu_curriculum_state_hash(const WuBuCurriculumEngine *e);

#endif /* WUBU_CURRICULUM_H */
