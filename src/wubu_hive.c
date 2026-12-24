#include "wubu_hive.h"
#include "wubu_space.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    b->gen   = (uint32_t *)calloc(cap, sizeof(uint32_t));
    if (!b->elems || !b->skip || !b->gen) { free(b->elems); free(b->skip); free(b->gen); free(b); return NULL; }
    memset(b->skip, 1, cap);
    b->cap = cap; b->bump = 0; b->live = 0; b->free_head = SIZE_MAX; b->next = NULL;
    return b;
}

int wubu_hive_store_init(WuBuHiveStore *h, size_t elem_size, size_t block_cap)
{
    if (!h || elem_size == 0 || block_cap == 0) return -1;
    h->elem_size = align_elem_size(elem_size); h->block_cap = block_cap;
    h->total_live = 0; h->num_blocks = 0; h->head = NULL;
    return 0;
}

void wubu_hive_store_destroy(WuBuHiveStore *h)
{
    if (!h) return;
    WuBuHiveBlock *b = h->head;
    while (b) {
        WuBuHiveBlock *nxt = b->next;
        free(b->elems); free(b->skip); free(b->gen); free(b);
        b = nxt;
    }
    h->head = NULL; h->total_live = 0; h->num_blocks = 0;
}

void *wubu_hive_emit(WuBuHiveStore *h)
{
    if (!h) return NULL;
    WuBuHiveBlock *b = h->head;
    while (b) {
        if (b->free_head != SIZE_MAX) {
            size_t idx = b->free_head;
            unsigned char *slot = b->elems + idx * h->elem_size;
            size_t next_free; memcpy(&next_free, slot, sizeof(size_t));
            b->free_head = next_free; b->skip[idx] = 0; b->gen[idx]++; b->live++; h->total_live++;
            memset(slot, 0, h->elem_size);
            return slot;
        }
        if (b->bump < b->cap) {
            size_t idx = b->bump++;
            unsigned char *slot = b->elems + idx * h->elem_size;
            b->skip[idx] = 0; b->gen[idx]++; b->live++; h->total_live++;
            memset(slot, 0, h->elem_size);
            return slot;
        }
        b = b->next;
    }
    WuBuHiveBlock *nb = hive_block_new(h->elem_size, h->block_cap);
    if (!nb) return NULL;
    nb->next = h->head; h->head = nb; h->num_blocks++;
    size_t idx = nb->bump++;
    nb->skip[idx] = 0; nb->gen[idx]++; nb->live++; h->total_live++;
    return nb->elems + idx * h->elem_size;
}

int wubu_hive_drop(WuBuHiveStore *h, void *ptr)
{
    if (!h || !ptr) return -1;
    unsigned char *p = (unsigned char *)ptr;
    WuBuHiveBlock *b = h->head;
    while (b) {
        unsigned char *lo = b->elems, *hi = b->elems + b->cap * h->elem_size;
        if (p >= lo && p < hi) {
            size_t off = (size_t)(p - lo);
            if (off % h->elem_size != 0) return -2;
            size_t idx = off / h->elem_size;
            if (b->skip[idx] != 0) return -3;
            b->skip[idx] = 1;
            memcpy(p, &b->free_head, sizeof(size_t));
            b->free_head = idx; b->live--; h->total_live--;
            return 0;
        }
        b = b->next;
    }
    return -4;
}

uint32_t wubu_hive_slot_gen(const WuBuHiveStore *h, const void *ptr)
{
    if (!h || !ptr) return 0;
    const unsigned char *p = (const unsigned char *)ptr;
    const WuBuHiveBlock *b = h->head;
    while (b) {
        const unsigned char *lo = b->elems, *hi = b->elems + b->cap * h->elem_size;
        if (p >= lo && p < hi) {
            size_t off = (size_t)(p - lo);
            if (off % h->elem_size != 0) return 0;
            return b->gen[off / h->elem_size];
        }
        b = b->next;
    }
    return 0;
}

void *wubu_hive_first(const WuBuHiveStore *h, WuBuHiveIter *it)
{
    if (!h || !it) return NULL;
    it->block = h->head; it->index = 0;
    return wubu_hive_next(h, it);
}

void *wubu_hive_next(const WuBuHiveStore *h, WuBuHiveIter *it)
{
    if (!h || !it) return NULL;
    while (it->block) {
        while (it->index < it->block->bump) {
            size_t i = it->index++;
            if (it->block->skip[i] == 0) return it->block->elems + i * h->elem_size;
        }
        it->block = it->block->next; it->index = 0;
    }
    return NULL;
}

/* ---------------- Persistent Elastic pthread Worker Pool inside WuBuHiveStore ---------------- */

typedef struct {
    int                 stable_id;
    int                 rank;
    int                 active_workers;
    wubu_hive_worker_fn fn;
    void               *shared_ctx;
    double             *local_grad;
    size_t              n_params;
    double              local_loss;
    size_t              local_samples;

    /* Persistent worker thread synchronization */
    pthread_t           thread;
    pthread_mutex_t     mu;
    pthread_cond_t      cv_go;
    pthread_cond_t      cv_done;
    uint64_t            req_epoch;
    uint64_t            done_epoch;
    bool                shutdown;
    bool                thread_alive;
} WuBuWorkerCell;

static void *persistent_worker_loop(void *arg)
{
    WuBuWorkerCell *c = (WuBuWorkerCell *)arg;
    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&c->mu);
        while (!c->shutdown && c->req_epoch == seen) {
            pthread_cond_wait(&c->cv_go, &c->mu);
        }
        if (c->shutdown) {
            pthread_mutex_unlock(&c->mu);
            break;
        }
        seen = c->req_epoch;
        wubu_hive_worker_fn fn = c->fn;
        void *ctx = c->shared_ctx;
        int rank = c->rank, aw = c->active_workers;
        pthread_mutex_unlock(&c->mu);

        memset(c->local_grad, 0, c->n_params * sizeof(double));
        c->local_loss = 0.0;
        c->local_samples = 0;
        fn(rank, aw, ctx, c->local_grad, c->n_params, &c->local_loss, &c->local_samples);

        pthread_mutex_lock(&c->mu);
        c->done_epoch = seen;
        pthread_cond_signal(&c->cv_done);
        pthread_mutex_unlock(&c->mu);
    }
    return NULL;
}

static void stop_worker_cell(WuBuWorkerCell *c)
{
    if (c->thread_alive) {
        pthread_mutex_lock(&c->mu);
        c->shutdown = true;
        pthread_cond_signal(&c->cv_go);
        pthread_mutex_unlock(&c->mu);
        pthread_join(c->thread, NULL);
        c->thread_alive = false;
        pthread_mutex_destroy(&c->mu);
        pthread_cond_destroy(&c->cv_go);
        pthread_cond_destroy(&c->cv_done);
    }
    free(c->local_grad);
    c->local_grad = NULL;
}

int wubu_compute_hive_add_worker(WuBuComputeHive *hive)
{
    if (!hive) return -1;
    WuBuWorkerCell *cell = (WuBuWorkerCell *)wubu_hive_emit(&hive->cell_store);
    if (!cell) return -2;
    cell->stable_id  = hive->next_worker_id++;
    cell->n_params   = hive->n_params;
    cell->local_grad = (double *)calloc(hive->n_params, sizeof(double));
    if (!cell->local_grad) { wubu_hive_drop(&hive->cell_store, cell); return -3; }

    pthread_mutex_init(&cell->mu, NULL);
    pthread_cond_init(&cell->cv_go, NULL);
    pthread_cond_init(&cell->cv_done, NULL);
    cell->req_epoch = 0; cell->done_epoch = 0; cell->shutdown = false;
    if (pthread_create(&cell->thread, NULL, persistent_worker_loop, cell) != 0) {
        pthread_mutex_destroy(&cell->mu);
        pthread_cond_destroy(&cell->cv_go);
        pthread_cond_destroy(&cell->cv_done);
        free(cell->local_grad);
        wubu_hive_drop(&hive->cell_store, cell);
        return -4;
    }
    cell->thread_alive = true;
    hive->active_workers = (int)hive->cell_store.total_live;
    return 0;
}

int wubu_compute_hive_drop_worker(WuBuComputeHive *hive)
{
    if (!hive || hive->cell_store.total_live <= 1u) return -1;
    WuBuWorkerCell *victim = NULL;
    WuBuHiveIter it;
    for (WuBuWorkerCell *c = (WuBuWorkerCell *)wubu_hive_first(&hive->cell_store, &it);
         c != NULL; c = (WuBuWorkerCell *)wubu_hive_next(&hive->cell_store, &it)) {
        if (!victim || c->stable_id > victim->stable_id) victim = c;
    }
    if (!victim) return -2;
    stop_worker_cell(victim);
    if (wubu_hive_drop(&hive->cell_store, victim) != 0) return -3;
    hive->active_workers = (int)hive->cell_store.total_live;
    return 0;
}

int wubu_compute_hive_init(WuBuComputeHive *hive, int num_workers, size_t n_params)
{
    if (!hive || num_workers <= 0 || n_params == 0) return -1;
    memset(hive, 0, sizeof(*hive));
    hive->n_params = n_params;
    size_t bcap = (num_workers < 8) ? 8u : (size_t)num_workers;
    if (wubu_hive_store_init(&hive->cell_store, sizeof(WuBuWorkerCell), bcap) != 0) return -2;
    hive->agg_grad = (double *)calloc(n_params, sizeof(double));
    if (!hive->agg_grad) { wubu_hive_store_destroy(&hive->cell_store); return -3; }
    for (int w = 0; w < num_workers; w++) {
        if (wubu_compute_hive_add_worker(hive) != 0) { wubu_compute_hive_destroy(hive); return -4; }
    }
    return 0;
}

void wubu_compute_hive_destroy(WuBuComputeHive *hive)
{
    if (!hive) return;
    WuBuHiveIter it;
    for (WuBuWorkerCell *c = (WuBuWorkerCell *)wubu_hive_first(&hive->cell_store, &it);
         c != NULL; c = (WuBuWorkerCell *)wubu_hive_next(&hive->cell_store, &it)) {
        stop_worker_cell(c);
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
    if (!hive || !worker_fn || hive->active_workers <= 0) return -1;
    int W = hive->active_workers;

    WuBuWorkerCell *stack_cells[32];
    WuBuWorkerCell **cells = (W <= 32) ? stack_cells : (WuBuWorkerCell **)calloc((size_t)W, sizeof(WuBuWorkerCell *));
    if (!cells) return -2;

    int count = 0;
    WuBuHiveIter it;
    for (WuBuWorkerCell *c = (WuBuWorkerCell *)wubu_hive_first(&hive->cell_store, &it);
         c != NULL && count < W; c = (WuBuWorkerCell *)wubu_hive_next(&hive->cell_store, &it)) {
        cells[count++] = c;
    }
    for (int i = 0; i < count; i++) {
        for (int j = i + 1; j < count; j++) {
            if (cells[j]->stable_id < cells[i]->stable_id) {
                WuBuWorkerCell *t = cells[i]; cells[i] = cells[j]; cells[j] = t;
            }
        }
    }

    if (count == 1) {
        WuBuWorkerCell *c = cells[0];
        memset(c->local_grad, 0, c->n_params * sizeof(double));
        c->local_loss = 0.0; c->local_samples = 0;
        worker_fn(0, 1, shared_ctx, c->local_grad, c->n_params, &c->local_loss, &c->local_samples);
    } else {
        /* Wake all persistent workers simultaneously (zero pthread_create overhead!) */
        for (int w = 0; w < count; w++) {
            WuBuWorkerCell *c = cells[w];
            pthread_mutex_lock(&c->mu);
            c->rank = w; c->active_workers = count;
            c->fn = worker_fn; c->shared_ctx = shared_ctx;
            c->req_epoch++;
            pthread_cond_signal(&c->cv_go);
            pthread_mutex_unlock(&c->mu);
        }
        /* Wait for completion */
        for (int w = 0; w < count; w++) {
            WuBuWorkerCell *c = cells[w];
            pthread_mutex_lock(&c->mu);
            while (c->done_epoch < c->req_epoch) pthread_cond_wait(&c->cv_done, &c->mu);
            pthread_mutex_unlock(&c->mu);
        }
    }

    memset(hive->agg_grad, 0, hive->n_params * sizeof(double));
    double total_loss = 0.0;
    size_t total_samples = 0;
    for (int w = 0; w < count; w++) {
        total_loss    += cells[w]->local_loss;
        total_samples += cells[w]->local_samples;
        for (size_t i = 0; i < hive->n_params; i++) hive->agg_grad[i] += cells[w]->local_grad[i];
    }

    if (total_samples > 0) {
        double inv_s = 1.0 / (double)total_samples;
        for (size_t i = 0; i < hive->n_params; i++) hive->agg_grad[i] *= inv_s;
        hive->last_loss = total_loss * inv_s;
    } else hive->last_loss = 0.0;

    hive->last_samples = total_samples;
    hive->sync_rounds++;
    if (out_avg_loss) *out_avg_loss = hive->last_loss;
    if (cells != stack_cells) free(cells);
    return 0;
}

void wubu_hive_einstein_sync(double c, const double *const *points, const double *weights,
                             int num_points, double *out_mean, size_t d)
{
    wubu_einstein_midpoint_poincare(c, points, weights, num_points, out_mean, d);
}

static uint64_t fnv1a_64(const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) { h ^= (uint64_t)p[i]; h *= 1099511628211ULL; }
    return h;
}

typedef struct {
    char magic[4]; uint32_t version; uint32_t space_id; uint32_t reserved;
    uint64_t step; uint64_t n_params; uint64_t checksum;
} WuBuCkptHeader;

int wubu_hive_checkpoint_save(const char *path, uint32_t space_id, uint64_t step, const double *params, size_t n_params)
{
    if (!path || !params || n_params == 0) return -1;
    FILE *fp = fopen(path, "wb");
    if (!fp) return -2;
    WuBuCkptHeader hdr = { {'W','U','B','2'}, 2u, space_id, 0u, step, (uint64_t)n_params, fnv1a_64(params, n_params * sizeof(double)) };
    size_t w1 = fwrite(&hdr, sizeof(hdr), 1, fp), w2 = fwrite(params, sizeof(double), n_params, fp);
    fclose(fp);
    return (w1 == 1 && w2 == n_params) ? 0 : -3;
}

int wubu_hive_checkpoint_load(const char *path, uint32_t *out_space_id, uint64_t *out_step, double *params, size_t n_params)
{
    if (!path || !params || n_params == 0) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -2;
    WuBuCkptHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1) { fclose(fp); return -3; }
    if (memcmp(hdr.magic, "WUB2", 4) != 0 || hdr.version != 2u || hdr.n_params != (uint64_t)n_params) { fclose(fp); return -4; }
    if (fread(params, sizeof(double), n_params, fp) != n_params) { fclose(fp); return -5; }
    fclose(fp);
    if (fnv1a_64(params, n_params * sizeof(double)) != hdr.checksum) return -6;
    if (out_space_id) *out_space_id = hdr.space_id;
    if (out_step)     *out_step     = hdr.step;
    return 0;
}

static int hive_pack_fn(void *ctx, const void *outer_in, void *inner_buf, size_t inner_cap)
{
    WuBuHiveCtx *hctx = (WuBuHiveCtx *)ctx; (void)outer_in;
    if (!hctx || !hctx->hive || inner_cap < sizeof(double)) return -1;
    double zero = 0.0; memcpy(inner_buf, &zero, sizeof(double));
    return 0;
}
static int hive_step_fn(void *ctx, void *inner_buf)
{
    WuBuHiveCtx *hctx = (WuBuHiveCtx *)ctx; double avg_loss = 0.0;
    int rc = wubu_compute_hive_step(hctx->hive, hctx->worker_fn, hctx->shared_ctx, &avg_loss);
    if (rc != 0) return rc;
    hctx->last_loss = avg_loss; memcpy(inner_buf, &avg_loss, sizeof(double));
    return 0;
}
static int hive_unpack_fn(void *ctx, const void *inner_buf, void *outer_out)
{
    (void)ctx; if (outer_out && inner_buf) memcpy(outer_out, inner_buf, sizeof(double));
    return 0;
}

WuBuNestLevel wubu_hive_nest_level(WuBuHiveCtx *ctx)
{
    size_t w = (ctx && ctx->hive) ? (size_t)ctx->hive->active_workers : 1u;
    size_t np = (ctx && ctx->hive) ? ctx->hive->n_params : 1u;
    WuBuNestLevel lvl; memset(&lvl, 0, sizeof(lvl));
    lvl.name = "WuBuHive (Persistent Elastic Multi-Worker Swarm)";
    lvl.scale = WUBU_SCALE_HIVE;
    lvl.inv = wubu_invariant_make(3, np * sizeof(double) * (w + 1u), np * sizeof(double) * (w + 1u), np, w);
    lvl.ctx = ctx; lvl.pack = hive_pack_fn; lvl.step = hive_step_fn; lvl.unpack = hive_unpack_fn;
    return lvl;
}
