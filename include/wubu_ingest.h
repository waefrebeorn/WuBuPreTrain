/*
 * wubu_ingest.h -- Unified streaming ingest layer for WuBu (G6)
 *
 * One pull-based streaming interface for every data modality, with:
 *   - a typed record {modality, payload bytes, metadata, provenance SHA-256}
 *   - bounded-memory record queues with real backpressure
 *   - per-source resumable offsets and retry-friendly errors
 *   - a single safety/quality gate applied on the stream:
 *       provenance + license required, gated/non-permissive license reject,
 *       PII scrubbing (emails/phones), n-gram decontamination against val sets,
 *       MinHash near-duplicate dedup, language identification, quality score,
 *       reject counts reported per source
 *   - local C adapters for plain text, CSV/TSV, JSONL/NDJSON and HTML
 *     (compressed/media/network decoders live in thin stdlib-Python shims
 *     which emit WIBF frames consumed by this core)
 *   - WIBF frame encode/decode for the shim <-> core boundary
 *   - WBOF frame output compatible with WuBu's Omni framing protocol
 *
 * Pure C11 + libc/libm + pthreads. All limits are runtime-configurable.
 */
#ifndef WUBU_INGEST_H
#define WUBU_INGEST_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_INGEST_FRAME_MAGIC  0x46424957u /* 'W','I','B','F' little-endian */
#define WUBU_INGEST_FRAME_VER    1u
#define WUBU_INGEST_FRAME_HDR_BYTES 84u
#define WUBU_INGEST_FRAME_FLAG_PROVENANCE 0x1u

#define WUBU_INGEST_SOURCE_MAX   128u
#define WUBU_INGEST_LICENSE_MAX   64u
#define WUBU_INGEST_LANG_MAX       8u

typedef enum {
    WUBU_INGEST_MOD_TEXT   = 0,
    WUBU_INGEST_MOD_IMAGE  = 1,
    WUBU_INGEST_MOD_AUDIO  = 2,
    WUBU_INGEST_MOD_VIDEO  = 3,
    WUBU_INGEST_MOD_TENSOR = 4,
    WUBU_INGEST_MOD_ACTION = 5,
    WUBU_INGEST_MOD_COUNT  = 6
} WuBuIngestModality;

const char *wubu_ingest_modality_name(WuBuIngestModality m);
bool        wubu_ingest_modality_from_name(const char *name, WuBuIngestModality *out);

typedef struct {
    WuBuIngestModality modality;
    uint8_t           *payload;
    size_t             payload_len;
    char              *metadata;      /* JSON object, owned               */
    size_t             metadata_len;
    uint8_t            provenance[32]; /* SHA-256(payload)                 */
    bool               has_provenance;
    char               source_id[WUBU_INGEST_SOURCE_MAX];
    char               license[WUBU_INGEST_LICENSE_MAX];
    char               lang[WUBU_INGEST_LANG_MAX]; /* filled by policy     */
    double             quality;                    /* filled by policy     */
    uint64_t           offset;        /* source byte offset (resumable)   */
    uint64_t           seq;           /* per-source record index          */
    uint32_t           width;         /* image/video pixels               */
    uint32_t           height;
    uint32_t           n_frames;      /* video frame count                */
    uint32_t           sample_rate;   /* audio Hz                         */
} WuBuIngestRecord;

void wubu_ingest_record_free(WuBuIngestRecord *rec);
int  wubu_ingest_record_copy(WuBuIngestRecord *dst, const WuBuIngestRecord *src);

typedef struct {
    size_t max_record_bytes;
    size_t queue_max_records;
    size_t queue_max_bytes;
    int    max_retries;
    bool   require_provenance;
    bool   require_license;
    bool   enable_pii;
    bool   enable_decontam;
    bool   enable_dedup;
    size_t decontam_ngram;
    double min_quality;
    double dedup_jaccard;
    size_t dedup_capacity;
    char   allow_langs[64];    /* comma list; empty accepts all            */
    char   default_license[WUBU_INGEST_LICENSE_MAX];
    char   checkpoint_path[512];
} WuBuIngestConfig;

void wubu_ingest_config_init(WuBuIngestConfig *cfg);

typedef struct {
    uint64_t records_in;
    uint64_t records_out;
    uint64_t bytes_in;
    uint64_t bytes_out;
    uint64_t rejected_missing_provenance;
    uint64_t rejected_bad_provenance;
    uint64_t rejected_license;
    uint64_t rejected_empty;
    uint64_t rejected_oversize;
    uint64_t rejected_decontam;
    uint64_t rejected_dup;
    uint64_t rejected_quality;
    uint64_t rejected_lang;
    uint64_t pii_redactions;
    uint64_t retries;
    uint64_t errors;
    double   elapsed_s;
} WuBuIngestStats;

/* SHA-256 + hex helpers (provenance for every record). */
void wubu_ingest_sha256(const uint8_t *data, size_t len, uint8_t out[32]);
void wubu_ingest_sha256_hex(const uint8_t *data, size_t len, char out_hex[65]);

/* Minimal JSON string lookup for flat metadata objects. */
bool wubu_ingest_meta_get_string(const char *json, const char *key,
                                 char *out, size_t out_cap);

/* Language identification + quality score (0..1). */
const char *wubu_ingest_lang_id(const uint8_t *data, size_t len,
                                char out[WUBU_INGEST_LANG_MAX]);
double wubu_ingest_quality_score(const uint8_t *data, size_t len);

/* Bounded-memory MinHash near-duplicate detector. */
typedef struct WuBuIngestDedup WuBuIngestDedup;
WuBuIngestDedup *wubu_ingest_dedup_new(size_t capacity, double jaccard_threshold);
void             wubu_ingest_dedup_free(WuBuIngestDedup *dedup);
bool             wubu_ingest_dedup_is_dup(WuBuIngestDedup *dedup,
                                         const uint8_t *data, size_t len,
                                         double *jaccard_out);
void             wubu_ingest_dedup_reset(WuBuIngestDedup *dedup);

/* Streaming safety/quality policy. */
typedef struct WuBuIngestPolicy WuBuIngestPolicy;
WuBuIngestPolicy *wubu_ingest_policy_new(const WuBuIngestConfig *cfg);
void              wubu_ingest_policy_free(WuBuIngestPolicy *policy);
int  wubu_ingest_policy_add_decontam_text(WuBuIngestPolicy *policy,
                                          const uint8_t *text, size_t len);
int  wubu_ingest_policy_add_val_file(WuBuIngestPolicy *policy, const char *path);
/* Returns 1 when accepted (record stays owned by caller), 0 when rejected. */
int  wubu_ingest_policy_apply(WuBuIngestPolicy *policy, WuBuIngestRecord *rec,
                              WuBuIngestStats *stats);

/* Bounded record queue with blocking backpressure. */
typedef struct WuBuIngestQueue WuBuIngestQueue;
WuBuIngestQueue *wubu_ingest_queue_new(size_t max_records, size_t max_bytes);
void             wubu_ingest_queue_free(WuBuIngestQueue *q);
int  wubu_ingest_queue_push(WuBuIngestQueue *q, WuBuIngestRecord *rec);
int  wubu_ingest_queue_pop(WuBuIngestQueue *q, WuBuIngestRecord *out);
void wubu_ingest_queue_close(WuBuIngestQueue *q);
size_t wubu_ingest_queue_len(WuBuIngestQueue *q);
size_t wubu_ingest_queue_bytes(WuBuIngestQueue *q);

/* Per-source resumable offset checkpoints. */
typedef struct {
    char     source_id[WUBU_INGEST_SOURCE_MAX];
    uint64_t offset;
    uint64_t seq;
    uint64_t bytes;
    uint64_t rejects;
} WuBuIngestCheckpoint;

int wubu_ingest_checkpoint_load(const char *path, const char *source_id,
                                WuBuIngestCheckpoint *out);
int wubu_ingest_checkpoint_save(const char *path,
                                const WuBuIngestCheckpoint *cp);

/* Local C streaming adapters. */
typedef struct WuBuIngestSource WuBuIngestSource;

WuBuIngestSource *wubu_ingest_source_text_open(const char *path,
                                               const WuBuIngestConfig *cfg);
WuBuIngestSource *wubu_ingest_source_csv_open(const char *path, char delim,
                                              bool header,
                                              const WuBuIngestConfig *cfg);
WuBuIngestSource *wubu_ingest_source_jsonl_open(const char *path,
                                                const WuBuIngestConfig *cfg);
WuBuIngestSource *wubu_ingest_source_html_open(const char *path,
                                               const WuBuIngestConfig *cfg);
int  wubu_ingest_source_next(WuBuIngestSource *src, WuBuIngestRecord *out);
void wubu_ingest_source_close(WuBuIngestSource *src);
const char *wubu_ingest_source_adapter(const WuBuIngestSource *src);

/* WIBF frames: Python shim -> C core (and back, for replay/tests). */
int wubu_ingest_frame_write(FILE *out, const WuBuIngestRecord *rec);
int wubu_ingest_frame_read(FILE *in, WuBuIngestRecord *rec);

/* Stats JSON line for per-source reject reporting. */
int wubu_ingest_stats_json(const WuBuIngestStats *stats, const char *source_id,
                           char *out, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_INGEST_H */