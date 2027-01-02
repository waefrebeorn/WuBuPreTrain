/*
 * wubu_wizard_shard.h -- Pure C11 CPU Shard Ripper + Safetensors Header/Slice
 * Reader + Plato's Key Mother-Seed Projector for WuBu.
 *
 * Reads individual tensors/slices from a local .safetensors shard (or a
 * range-fetched slice file) with bounded memory, decodes BF16/F16/F32 to F32
 * and projects teacher tensors into WuBu's interior Poincare ball via a
 * deterministic randomized-SVD spectral projection followed by the geodesic
 * exponential map exp_0.
 *
 * Every curvature / clamp / rank / seed is supplied by the caller through
 * configuration; nothing is hardcoded.
 */
#ifndef WUBU_WIZARD_SHARD_H
#define WUBU_WIZARD_SHARD_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#include "wubu_model.h"

#define WUBU_SHARD_MAX_RANK 8u
#define WUBU_SHARD_SLICE_BUF_BYTES (16ULL * 1024ULL * 1024ULL)

typedef enum {
    WUBU_SHARD_DTYPE_UNKNOWN = 0,
    WUBU_SHARD_DTYPE_BF16    = 1,
    WUBU_SHARD_DTYPE_F16     = 2,
    WUBU_SHARD_DTYPE_F32     = 3
} WuBuShardDtype;

typedef struct {
    char           name[128];
    WuBuShardDtype dtype;
    uint32_t       rank;
    uint64_t       shape[WUBU_SHARD_MAX_RANK];
    uint64_t       numel;
    uint64_t       data_offsets[2];
    uint64_t       data_begin; /* absolute byte offset in file */
    uint64_t       data_len;   /* byte span of the tensor payload */
} WuBuShardTensorInfo;

typedef struct {
    WuBuShardTensorInfo *tensors;
    size_t               count;
    uint64_t             header_len;
    uint64_t             data_base; /* 8 + header_len */
    uint64_t             file_size;
} WuBuShard;

/* Caller-supplied validation policy. Defaults live only in
 * wubu_shard_validation_default_cfg(); callers may override every field. */
typedef struct {
    uint64_t max_header_bytes;          /* 0 => no header-size cap */
    uint64_t max_values_scan;           /* 0 => scan all tensor values */
    bool     require_finite;            /* finite-scan rejects NaN / +-Inf */
    bool     reject_duplicate_names;    /* reject duplicate tensor keys */
    bool     reject_overlapping_spans;  /* reject overlapping data_offsets */
    bool     reject_out_of_bounds;      /* reject spans past file_size */
} WuBuShardValidationCfg;

typedef struct {
    uint64_t tensors_checked;
    uint64_t duplicate_names;
    uint64_t overlapping_spans;
    uint64_t out_of_bounds_spans;
    uint64_t values_scanned;
    uint64_t nan_values;
    uint64_t inf_values;
    uint64_t header_bytes;
    bool     ok;
} WuBuShardValidationReport;

void wubu_shard_validation_default_cfg(WuBuShardValidationCfg *cfg);
void wubu_shard_validation_report_init(WuBuShardValidationReport *report);

uint32_t    wubu_shard_dtype_size(WuBuShardDtype dt);
const char *wubu_shard_dtype_name(WuBuShardDtype dt);

/* Exact BF16/F16 <-> F32 conversions (round-to-nearest-even encode).  The f16
 * ladder is owned by wubu_f16_bits.h (shared with WuBuRegister). */
#include "wubu_f16_bits.h"
float    wubu_bf16_to_f32(uint16_t bits);
uint16_t wubu_f32_to_bf16(float f);

/* Parse a safetensors header (8-byte LE header_len + JSON tensor table). */
int  wubu_shard_parse_header_buf(const uint8_t *buf, size_t len, WuBuShard *out);
int  wubu_shard_load_header(const char *path, WuBuShard *out);

/* Config-driven header load. Uses the real file size, rejects headers larger
 * than cfg->max_header_bytes, and validates every tensor span against EOF. */
int  wubu_shard_load_header_cfg(const char *path,
                                const WuBuShardValidationCfg *cfg,
                                WuBuShard *out,
                                WuBuShardValidationReport *report);

/* Validate a parsed tensor manifest against a known file size. Duplicate
 * names, overlapping [begin,end) spans, and out-of-bounds spans are counted;
 * the cfg switches decide whether each class fails closed. */
int  wubu_shard_validate_manifest(const WuBuShard *shard,
                                  uint64_t file_size,
                                  const WuBuShardValidationCfg *cfg,
                                  WuBuShardValidationReport *report);

void wubu_shard_free(WuBuShard *s);
const WuBuShardTensorInfo *wubu_shard_find(const WuBuShard *s, const char *name);

/* Read an arbitrary N-D block of a tensor into a float32 row-major buffer.
 * The reader streams in <= 16 MiB chunks (bounded memory). Returns 0 and sets
 * *out_count on success. When `shard` is non-NULL, tensor spans are checked
 * against shard->file_size before any read. */
int wubu_shard_read_tensor_slice(const char *path, const WuBuShard *shard,
                                 const WuBuShardTensorInfo *tensor,
                                 const uint64_t *start, const uint64_t *count,
                                 float *out, size_t out_cap, size_t *out_count);

/* Convenience: read every element of a tensor. */
int wubu_shard_read_tensor_full(const char *path, const WuBuShard *shard,
                                const WuBuShardTensorInfo *tensor,
                                float *out, size_t out_cap, size_t *out_count);

/* Streaming finite-value scan for one tensor (tensor != NULL) or every tensor
 * in the shard (tensor == NULL). Values are decoded through the bounded slice
 * reader in WUBU_SHARD_SLICE_BUF_BYTES-bounded chunks. Counts NaN and +-Inf;
 * fails closed when cfg->require_finite is set. `report` accumulates counters
 * (initialize with wubu_shard_validation_report_init). */
int wubu_shard_validate_values(const char *path,
                               const WuBuShard *shard,
                               const WuBuShardTensorInfo *tensor,
                               const WuBuShardValidationCfg *cfg,
                               WuBuShardValidationReport *report);

/* ------------------------------------------------------------------------- *
 * Bounded-memory row-block streaming iterator
 *
 * Streams a 2-D tensor out of a safetensors shard one row block at a time.
 * Each block is read through the same bounded (<= 16 MiB) slice reader, so a
 * caller can consume a multi-gigabyte embedding table without ever holding
 * more than one block in RAM. Nothing about the block size is hardcoded:
 * block_rows == 0 derives the largest block that fits the shard buffer, and
 * explicit values are clamped to that bound.
 * ------------------------------------------------------------------------- */

typedef struct {
    char                 path[512];
    WuBuShardTensorInfo  tensor;
    uint64_t             cols;
    uint64_t             first_row;
    uint64_t             next_row;
    uint64_t             end_row;
    uint64_t             block_rows;
    uint64_t             blocks_read;
    uint64_t             block_elems;   /* element capacity of one block */
} WuBuShardStream;

/* Open a stream over `tensor` (must be 2-D). `first_row` is 0; call
 * wubu_shard_stream_rewind() to restart, or open with block_rows == 0 to pick
 * the maximum block that fits WUBU_SHARD_SLICE_BUF_BYTES. Returns 0 on ok. */
int  wubu_shard_stream_open(WuBuShardStream *st,
                            const char *path,
                            const WuBuShard *shard,
                            const WuBuShardTensorInfo *tensor,
                            uint64_t block_rows);

/* Read the next row block into `out` (row-major [rows, cols]). `out_cap` is
 * the element capacity of `out` and must be >= st->block_elems.
 * Returns 0 with out_row_offset and out_rows set, 1 at end of tensor, -1 error. */
int  wubu_shard_stream_next(WuBuShardStream *st,
                            float *out, size_t out_cap,
                            uint64_t *out_row_offset,
                            uint32_t *out_rows);

/* Restart the stream at first_row and clear the block counter. */
int  wubu_shard_stream_rewind(WuBuShardStream *st);

/* Release any internal state owned by the stream (idempotent). */
void wubu_shard_stream_close(WuBuShardStream *st);

/* Write a single-tensor safetensors file (used by tests and offline self-test). */
int wubu_shard_write(const char *path, const char *name, WuBuShardDtype dtype,
                     const uint64_t *shape, uint32_t rank,
                     const float *data, size_t numel);

/* ------------------------------------------------------------------------- *
 * Plato's Key Mother-Seed Projector
 * ------------------------------------------------------------------------- */

typedef struct {
    const char *repo;             /* provenance repo id */
    const char *license;          /* provenance license id */
    double      curvature;        /* <= 0 => derive from target model */
    double      max_norm_ratio;   /* interior bound on sqrt(c)*||x|| in (0,1) */
    uint32_t    seed;             /* deterministic randomized-SVD seed */
    uint32_t    power_iters;      /* randomized-SVD power iterations */
    uint32_t    target_row_offset;/* first target embedding row to overwrite */
    uint32_t    max_rows;         /* 0 => all rows */
    double      graft_alpha;      /* blend weight for absorbed rows in [0,1] */
} WuBuMotherSeedCfg;

typedef struct {
    uint64_t rows_in;
    uint32_t dim_in;
    uint32_t dim_out;
    uint64_t rows_written;
    double   spectral_energy; /* captured Frobenius energy fraction in [0,1] */
    double   cosine_corr;     /* Pearson correlation of pairwise cosine matrices */
    double   max_bn2;         /* max c * ||x||^2 over the absorbed ball vectors */
    double   mean_norm;       /* mean sqrt(c) * ||x|| */
    double   curvature;       /* curvature used for the geodesic exp map */
} WuBuMotherSeedReport;

void wubu_mother_seed_default_cfg(WuBuMotherSeedCfg *cfg);

/* Project a 2D row slice (or full vector for rank-1 tensors) of a teacher
 * tensor into the target model's token-embedding Poincare ball. */
int wubu_plato_absorb_mother_seed_slice(WuBuModel *model,
                                        const char *source_path,
                                        const WuBuShard *shard,
                                        const WuBuShardTensorInfo *tensor,
                                        uint64_t row_start, uint64_t row_count,
                                        const WuBuMotherSeedCfg *cfg,
                                        WuBuMotherSeedReport *report);

#endif /* WUBU_WIZARD_SHARD_H */