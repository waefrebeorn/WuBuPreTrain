#include "wubu_hive.h"
#include "wubu_space.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- Part 1: WuBuHiveStore (Block + Skipfield + Freelist) ---------------- */

static size_t align_elem_size(size_t sz)
{
    size_t min_sz = sizeof(size_t);
    if (sz < min_sz) sz = min_sz;
    size_t rem = sz % sizeof(void *);
    if (rem != 0) sz += (sizeof(void *) - rem);
    return sz;
}

static WuBuHiveBlock *hive_block_new(size_t elem_size, size_t cap)
{
    WuBuHiveBlock *b = (WuBuHiveBlock *)calloc(1, sizeof(*b));
    if (!b) return NULL;
    b->elems = (unsigned char *)calloc(cap, elem_size);
    b->skip  = (uint8_t *)malloc(cap);
    if (!b->elems || !b->skip) {
        free(b->elems);
        free(b->skip);
        free(b);
        return NULL;
    }
    memset(b->skip, 1, cap); /* all slots start free/skipped */
    b->cap       = cap;
    b->bump      = 0;
    b->live      = 0;
    b->free_head = SIZE_MAX;
    b->next      = NULL;
    return b;
}

int wubu_hive_store_init(WuBuHiveStore *h, size_t elem_size, size_t block_cap)
{
    if (!h || elem_size == 0 || block_cap == 0) return -1;
    h->elem_size  = align_elem_size(elem_size);
    h->block_cap  = block_cap;
    h->total_live = 0;
    h->num_blocks = 0;
    h->head       = NULL;
    return 0;
}

void wubu_hive_store_destroy(WuBuHiveStore *h)
{
    if (!h) return;
    WuBuHiveBlock *b = h->head;
    while (b) {
        WuBuHiveBlock *nxt = b->next;
        free(b->elems);
        free(b->skip);
        free(b);
        b = nxt;
    }
    h->head       = NULL;
    h->total_live = 0;
    h->num_blocks = 0;
}

void *wubu_hive_emit(WuBuHiveStore *h)
{
    if (!h) return NULL;
    WuBuHiveBlock *b = h->head;
    while (b) {
        if (b->free_head != SIZE_MAX) {
            size_t idx = b->free_head;
            unsigned char *slot = b->elems + idx * h->elem_size;
            size_t next_free;
            memcpy(&next_free, slot, sizeof(size_t));
            b->free_head = next_free;
            b->skip[idx] = 0;
            b->live++;
            h->total_live++;
            memset(slot, 0, h->elem_size);
            return slot;
        }
        if (b->bump < b->cap) {
            size_t idx = b->bump++;
            unsigned char *slot = b->elems + idx * h->elem_size;
            b->skip[idx] = 0;
            b->live++;
            h->total_live++;
            memset(slot, 0, h->elem_size);
            return slot;
        }
        b = b->next;
    }

    WuBuHiveBlock *nb = hive_block_new(h->elem_size, h->block_cap);
    if (!nb) return NULL;
    nb->next = h->head;
    h->head  = nb;
    h->num_blocks++;

    size_t idx = nb->bump++;
    nb->skip[idx] = 0;
    nb->live++;
    h->total_live++;
    return nb->elems + idx * h->elem_size;
}

int wubu_hive_drop(WuBuHiveStore *h, void *ptr)
{
    if (!h || !ptr) return -1;
    unsigned char *p = (unsigned char *)ptr;
    WuBuHiveBlock *b = h->head;
    while (b) {
        unsigned char *lo = b->elems;
        unsigned char *hi = b->elems + b->cap * h->elem_size;
        if (p >= lo && p < hi) {
            size_t off = (size_t)(p - lo);
            if (off % h->elem_size != 0) return -2;
            size_t idx = off / h->elem_size;
            if (b->skip[idx] != 0) return -3; /* double drop */
            b->skip[idx] = 1;
            memcpy(p, &b->free_head, sizeof(size_t));
            b->free_head = idx;
            b->live--;
            h->total_live--;
            return 0;
        }
        b = b->next;
    }
    return -4;
}

static void *hive_advance(WuBuHiveIter *it)
{
    while (it->block) {
        while (it->index < it->block->bump) {
            size_t i = it->index++;
            if (it->block->skip[i] == 0) {
                return it->block->elems + i * 0; /* unused */
            }
        }
        it->block = it->block->next;
        it->index = 0;
    }
    return NULL;
}

void *wubu_hive_first(const WuBuHiveStore *h, WuBuHiveIter *it)
{
    (void)hive_advance;
    if (!h || !it) return NULL;
    it->block = h->head;
    it->index = 0;
    return wubu_hive_next(h, it);
}

void *wubu_hive_next(const WuBuHiveStore *h, WuBuHiveIter *it)
{
    if (!h || !it) return NULL;
    while (it->block) {
        while (it->index < it->block->bump) {
            size_t i = it->index++;
            if (it->block->skip[i] == 0) {
                return it->block->elems + i * h->elem_size;
            }
        }
        it->block = it->block->next;
        it->index = 0;
    }
    return NULL;
}

/* ---------------- Part 2: WuBuComputeHive (Multi-Worker Swarm) ---------------- */

typedef struct {
    int                 worker_id;
    int                 num_workers;
    wubu_hive_worker_fn fn;
    void               *shared_ctx;
    float              *local_grad;
    size_t              n_params;
    double              local_loss;
    size_t              local_samples;
} WuBuWorkerCell;

static void *hive_worker_trampoline(void *arg)
{
    WuBuWorkerCell *cell = (WuBuWorkerCell *)arg;
    memset(cell->local_grad, 0, cell->n_params * sizeof(float));
    cell->local_loss    = 0.0;
    cell->local_samples = 0;
    cell->fn(cell->worker_id, cell->num_workers, cell->shared_ctx,
             cell->local_grad, cell->n_params,
             &cell->local_loss, &cell->local_samples);
    return NULL;
}

int wubu_compute_hive_init(WuBuComputeHive *hive, int num_workers, size_t n_params)
{
    if (!hive || num_workers <= 0 || n_params == 0) return -1;
    memset(hive, 0, sizeof(*hive));
    hive->num_workers = num_workers;
    hive->n_params    = n_params;

    if (wubu_hive_store_init(&hive->cell_store, sizeof(WuBuWorkerCell), (size_t)num_workers) != 0) {
        return -2;
    }
    hive->agg_grad = (float *)calloc(n_params, sizeof(float));
    if (!hive->agg_grad) {
        wubu_hive_store_destroy(&hive->cell_store);
        return -3;
    }

    for (int w = 0; w < num_workers; w++) {
        WuBuWorkerCell *cell = (WuBuWorkerCell *)wubu_hive_emit(&hive->cell_store);
        if (!cell) {
            wubu_compute_hive_destroy(hive);
            return -4;
        }
        cell->worker_id   = w;
        cell->num_workers = num_workers;
        cell->n_params    = n_params;
        cell->local_grad  = (float *)calloc(n_params, sizeof(float));
        if (!cell->local_grad) {
            wubu_compute_hive_destroy(hive);
            return -5;
        }
    }
    return 0;
}

void wubu_compute_hive_destroy(WuBuComputeHive *hive)
{
    if (!hive) return;
    WuBuHiveIter it;
    for (WuBuWorkerCell *c = (WuBuWorkerCell *)wubu_hive_first(&hive->cell_store, &it);
         c != NULL;
         c = (WuBuWorkerCell *)wubu_hive_next(&hive->cell_store, &it)) {
        free(c->local_grad);
        c->local_grad = NULL;
    }
    wubu_hive_store_destroy(&hive->cell_store);
    free(hive->agg_grad);
    hive->agg_grad = NULL;
}

int wubu_compute_hive_step(WuBuComputeHive *hive,
                           wubu_hive_worker_fn worker_fn,
                           void *shared_ctx,
                           double *out_avg_loss)
{
    if (!hive || !worker_fn) return -1;
    int W = hive->num_workers;

    /* Collect stable cell pointers ordered by worker_id 0..W-1 for deterministic aggregation */
    WuBuWorkerCell **ordered = (WuBuWorkerCell **)calloc((size_t)W, sizeof(WuBuWorkerCell *));
    pthread_t *threads = (W > 1) ? (pthread_t *)calloc((size_t)W, sizeof(pthread_t)) : NULL;
    if (!ordered || (W > 1 && !threads)) {
        free(ordered);
        free(threads);
        return -2;
    }

    WuBuHiveIter it;
    for (WuBuWorkerCell *c = (WuBuWorkerCell *)wubu_hive_first(&hive->cell_store, &it);
         c != NULL;
         c = (WuBuWorkerCell *)wubu_hive_next(&hive->cell_store, &it)) {
        if (c->worker_id >= 0 && c->worker_id < W) {
            c->fn         = worker_fn;
            c->shared_ctx = shared_ctx;
            ordered[c->worker_id] = c;
        }
    }

    if (W == 1) {
        hive_worker_trampoline(ordered[0]);
    } else {
        for (int w = 0; w < W; w++) {
            if (pthread_create(&threads[w], NULL, hive_worker_trampoline, ordered[w]) != 0) {
                for (int k = 0; k < w; k++) pthread_join(threads[k], NULL);
                free(ordered);
                free(threads);
                return -3;
            }
        }
        for (int w = 0; w < W; w++) {
            pthread_join(threads[w], NULL);
        }
    }

    /* Deterministic ordered reduction across workers 0..W-1 */
    memset(hive->agg_grad, 0, hive->n_params * sizeof(float));
    double total_loss = 0.0;
    size_t total_samples = 0;

    for (int w = 0; w < W; w++) {
        WuBuWorkerCell *c = ordered[w];
        total_loss    += c->local_loss;
        total_samples += c->local_samples;
        for (size_t i = 0; i < hive->n_params; i++) {
            hive->agg_grad[i] += c->local_grad[i];
        }
    }

    if (total_samples > 0) {
        float inv_s = 1.0f / (float)total_samples;
        for (size_t i = 0; i < hive->n_params; i++) {
            hive->agg_grad[i] *= inv_s;
        }
        hive->last_loss = total_loss / (double)total_samples;
    } else {
        hive->last_loss = 0.0;
    }
    hive->last_samples = total_samples;
    hive->sync_rounds++;

    if (out_avg_loss) *out_avg_loss = hive->last_loss;

    free(ordered);
    free(threads);
    return 0;
}

void wubu_hive_frechet_mean(double c,
                            const double *const *points,
                            int num_points,
                            double *out_mean,
                            size_t d)
{
    if (!points || num_points <= 0 || !out_mean || d == 0) return;
    double *tan_acc = (double *)calloc(d, sizeof(double));
    double *tan_tmp = (double *)calloc(d, sizeof(double));
    if (!tan_acc || !tan_tmp) {
        free(tan_acc);
        free(tan_tmp);
        return;
    }
    for (int w = 0; w < num_points; w++) {
        wubu_log_map_zero(c, points[w], tan_tmp, d);
        for (size_t i = 0; i < d; i++) tan_acc[i] += tan_tmp[i];
    }
    double inv_w = 1.0 / (double)num_points;
    for (size_t i = 0; i < d; i++) tan_acc[i] *= inv_w;
    wubu_exp_map_zero(c, tan_acc, out_mean, d);
    wubu_ball_project(c, out_mean, d, WUBU_BALL_EPS);

    free(tan_acc);
    free(tan_tmp);
}

/* ---------------- Binary Checkpoint Save / Load ---------------- */

static uint64_t fnv1a_64(const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

typedef struct {
    char     magic[4];   /* "WUBU" */
    uint32_t version;    /* 1 */
    uint32_t space_id;
    uint32_t reserved;
    uint64_t step;
    uint64_t n_params;
    uint64_t checksum;   /* FNV-1a over params float bytes */
} WuBuCkptHeader;

int wubu_hive_checkpoint_save(const char *path,
                              uint32_t space_id,
                              uint64_t step,
                              const float *params,
                              size_t n_params)
{
    if (!path || !params || n_params == 0) return -1;
    FILE *fp = fopen(path, "wb");
    if (!fp) return -2;

    WuBuCkptHeader hdr;
    memcpy(hdr.magic, "WUBU", 4);
    hdr.version  = 1u;
    hdr.space_id = space_id;
    hdr.reserved = 0u;
    hdr.step     = step;
    hdr.n_params = (uint64_t)n_params;
    hdr.checksum = fnv1a_64(params, n_params * sizeof(float));

    size_t w1 = fwrite(&hdr, sizeof(hdr), 1, fp);
    size_t w2 = fwrite(params, sizeof(float), n_params, fp);
    fclose(fp);
    return (w1 == 1 && w2 == n_params) ? 0 : -3;
}

int wubu_hive_checkpoint_load(const char *path,
                              uint32_t *out_space_id,
                              uint64_t *out_step,
                              float *params,
                              size_t n_params)
{
    if (!path || !params || n_params == 0) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -2;

    WuBuCkptHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1) { fclose(fp); return -3; }
    if (memcmp(hdr.magic, "WUBU", 4) != 0 || hdr.version != 1u || hdr.n_params != (uint64_t)n_params) {
        fclose(fp);
        return -4;
    }
    if (fread(params, sizeof(float), n_params, fp) != n_params) {
        fclose(fp);
        return -5;
    }
    fclose(fp);

    if (fnv1a_64(params, n_params * sizeof(float)) != hdr.checksum) {
        return -6;
    }
    if (out_space_id) *out_space_id = hdr.space_id;
    if (out_step)     *out_step     = hdr.step;
    return 0;
}

/* ---------------- Plato's Key Level-3 Adapter ---------------- */

static int hive_pack_fn(void *ctx, const void *outer_in, void *inner_buf, size_t inner_cap)
{
    WuBuHiveCtx *hctx = (WuBuHiveCtx *)ctx;
    (void)outer_in;
    if (!hctx || !hctx->hive || inner_cap < sizeof(double)) return -1;
    double zero = 0.0;
    memcpy(inner_buf, &zero, sizeof(double));
    return 0;
}

static int hive_step_fn(void *ctx, void *inner_buf)
{
    WuBuHiveCtx *hctx = (WuBuHiveCtx *)ctx;
    double avg_loss = 0.0;
    int rc = wubu_compute_hive_step(hctx->hive, hctx->worker_fn, hctx->shared_ctx, &avg_loss);
    if (rc != 0) return rc;
    hctx->last_loss = avg_loss;
    memcpy(inner_buf, &avg_loss, sizeof(double));
    return 0;
}

static int hive_unpack_fn(void *ctx, const void *inner_buf, void *outer_out)
{
    (void)ctx;
    if (outer_out && inner_buf) {
        memcpy(outer_out, inner_buf, sizeof(double));
    }
    return 0;
}

WuBuNestLevel wubu_hive_nest_level(WuBuHiveCtx *ctx)
{
    size_t w = (ctx && ctx->hive) ? (size_t)ctx->hive->num_workers : 1u;
    size_t np = (ctx && ctx->hive) ? ctx->hive->n_params : 1u;
    WuBuNestLevel lvl;
    memset(&lvl, 0, sizeof(lvl));
    lvl.name   = "WuBuHive (Stable-Address Multi-Worker Compute Swarm)";
    lvl.scale  = WUBU_SCALE_HIVE;
    lvl.inv    = wubu_invariant_make(3, np * sizeof(float) * (w + 1u), np * sizeof(float) * (w + 1u), np, w);
    lvl.ctx    = ctx;
    lvl.pack   = hive_pack_fn;
    lvl.step   = hive_step_fn;
    lvl.unpack = hive_unpack_fn;
    return lvl;
}
