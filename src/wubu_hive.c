#define _POSIX_C_SOURCE 200809L

#include "wubu_hive.h"
#include "wubu_space.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <netdb.h>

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

/* Insert a block into the elems-address-sorted index (binary insert). */
static int hive_order_insert(WuBuHiveStore *h, WuBuHiveBlock *b)
{
    if (h->order_len == h->order_cap) {
        size_t nc = h->order_cap ? h->order_cap * 2u : 8u;
        WuBuHiveBlock **no = (WuBuHiveBlock **)realloc(h->order, nc * sizeof(*no));
        if (!no) return -1;
        h->order = no; h->order_cap = nc;
    }
    uintptr_t key = (uintptr_t)b->elems;
    size_t lo = 0u, hi = h->order_len;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        if ((uintptr_t)h->order[mid]->elems < key) lo = mid + 1u;
        else hi = mid;
    }
    if (lo < h->order_len)
        memmove(&h->order[lo + 1u], &h->order[lo], (h->order_len - lo) * sizeof(*h->order));
    h->order[lo] = b;
    h->order_len++;
    return 0;
}

static WuBuHiveBlock *hive_find_block_linear(const WuBuHiveStore *h, const unsigned char *p)
{
    uintptr_t key = (uintptr_t)p;
    for (WuBuHiveBlock *b = h->head; b; b = b->next) {
        uintptr_t lo = (uintptr_t)b->elems;
        uintptr_t hi = lo + b->cap * h->elem_size;
        if (key >= lo && key < hi) return b;
    }
    return NULL;
}

static WuBuHiveBlock *hive_find_block_bsearch(const WuBuHiveStore *h, const unsigned char *p)
{
    if (h->order_len == 0u || !h->order) return NULL;
    uintptr_t key = (uintptr_t)p;
    size_t lo = 0u, hi = h->order_len;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        if ((uintptr_t)h->order[mid]->elems <= key) lo = mid + 1u;
        else hi = mid;
    }
    if (lo == 0u) return NULL;
    WuBuHiveBlock *b = h->order[lo - 1u];
    uintptr_t base = (uintptr_t)b->elems;
    if (key >= base && key < base + b->cap * h->elem_size) return b;
    return NULL;
}

static WuBuHiveBlock *hive_locate_block(const WuBuHiveStore *h, const unsigned char *p)
{
    if (h->fast) return hive_find_block_bsearch(h, p);
    return hive_find_block_linear(h, p);
}

int wubu_hive_store_init_ex(WuBuHiveStore *h, size_t elem_size, size_t block_cap,
                            size_t max_block_cap, bool fast)
{
    if (!h || elem_size == 0 || block_cap == 0) return -1;
    if (max_block_cap == 0 || max_block_cap < block_cap) max_block_cap = block_cap;
    h->elem_size = align_elem_size(elem_size);
    h->block_cap = block_cap;
    h->max_block_cap = max_block_cap;
    h->next_cap = block_cap;
    h->total_live = 0; h->num_blocks = 0; h->head = NULL;
    h->order = NULL; h->order_len = 0; h->order_cap = 0;
    h->fast = fast;
    return 0;
}

int wubu_hive_store_init(WuBuHiveStore *h, size_t elem_size, size_t block_cap)
{
    return wubu_hive_store_init_ex(h, elem_size, block_cap, block_cap, false);
}

void wubu_hive_clear_with(WuBuHiveStore *h, wubu_hive_elem_fn fn, void *ctx)
{
    if (!h) return;
    if (fn) {
        for (WuBuHiveBlock *b = h->head; b; b = b->next) {
            for (size_t i = 0; i < b->bump; i++) {
                if (b->skip[i] == 0)
                    fn(b->elems + i * h->elem_size, ctx);
            }
        }
    }
    WuBuHiveBlock *b = h->head;
    while (b) {
        WuBuHiveBlock *nxt = b->next;
        if (b->gen) memset(b->gen, 0, b->cap * sizeof(uint32_t));
        free(b->elems); free(b->skip); free(b->gen); free(b);
        b = nxt;
    }
    free(h->order);
    h->order = NULL; h->order_len = 0; h->order_cap = 0;
    h->head = NULL; h->total_live = 0; h->num_blocks = 0;
    h->next_cap = h->block_cap;
}

void wubu_hive_store_destroy(WuBuHiveStore *h)
{
    if (!h) return;
    wubu_hive_clear_with(h, NULL, NULL);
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
    size_t cap = h->next_cap ? h->next_cap : h->block_cap;
    if (h->max_block_cap && cap > h->max_block_cap) cap = h->max_block_cap;
    WuBuHiveBlock *nb = hive_block_new(h->elem_size, cap);
    if (!nb) return NULL;
    if (h->fast && hive_order_insert(h, nb) != 0) {
        free(nb->elems); free(nb->skip); free(nb->gen); free(nb);
        return NULL;
    }
    nb->next = h->head; h->head = nb; h->num_blocks++;
    /* geometric growth, capped at max_block_cap */
    if (cap < h->max_block_cap) {
        size_t nc = (cap > h->max_block_cap / 2u) ? h->max_block_cap : cap * 2u;
        h->next_cap = nc;
    } else {
        h->next_cap = cap;
    }
    size_t idx = nb->bump++;
    nb->skip[idx] = 0; nb->gen[idx]++; nb->live++; h->total_live++;
    return nb->elems + idx * h->elem_size;
}

int wubu_hive_drop(WuBuHiveStore *h, void *ptr)
{
    if (!h || !ptr) return -1;
    unsigned char *p = (unsigned char *)ptr;
    WuBuHiveBlock *b = hive_locate_block(h, p);
    if (!b) return -4;
    size_t off = (size_t)(p - (unsigned char *)b->elems);
    if (off % h->elem_size != 0) return -2;
    size_t idx = off / h->elem_size;
    if (idx >= b->cap) return -4;
    if (b->skip[idx] != 0) return -3;
    b->skip[idx] = 1;
    memcpy(p, &b->free_head, sizeof(size_t));
    b->free_head = idx; b->live--; h->total_live--;
    return 0;
}

uint32_t wubu_hive_slot_gen(const WuBuHiveStore *h, const void *ptr)
{
    if (!h || !ptr) return 0;
    const unsigned char *p = (const unsigned char *)ptr;
    const WuBuHiveBlock *b = hive_locate_block(h, p);
    if (!b) return 0;
    size_t off = (size_t)(p - (const unsigned char *)b->elems);
    if (off % h->elem_size != 0) return 0;
    size_t idx = off / h->elem_size;
    if (idx >= b->cap) return 0;
    return b->gen[idx];
}

#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
 #define WUBU_HIVE_BSWAP64(x) __builtin_bswap64(x)
#else
 #define WUBU_HIVE_BSWAP64(x) (x)
#endif

/* Broadword: high bit of each byte set iff that byte is non-zero (v bytes 0/1). */
static inline uint64_t hive_nonzero_bytes(uint64_t v)
{
    return (v | ((v & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL)) & 0x8080808080808080ULL;
}

/* Pack the 8 live flags (skip byte == 0) of a little-endian word into a byte. */
static inline unsigned hive_live_bits8(uint64_t w)
{
    uint64_t live_hi = (~hive_nonzero_bytes(w)) & 0x8080808080808080ULL;
    uint64_t m = (live_hi >> 7) & 0x0101010101010101ULL;
    return (unsigned)(((m * 0x0102040810204080ULL) >> 56) & 0xFFu);
}

static inline unsigned hive_ctz8(unsigned mask)
{
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned)__builtin_ctz(mask);
#else
    unsigned n = 0u;
    while ((mask & 1u) == 0u) { mask >>= 1; n++; }
    return n;
#endif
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
        size_t bump = it->block->bump;
        while (it->index < bump) {
            size_t i = it->index;
            size_t remain = bump - i;
            size_t take = (remain >= 8u) ? 8u : remain;
            uint64_t w = 0ull;
            memcpy(&w, it->block->skip + i, take);
            if (take < 8u) w |= (~0ULL) << (take * 8u);
            w = WUBU_HIVE_BSWAP64(w);
            unsigned live = hive_live_bits8(w);
            if (live) {
                unsigned bit = hive_ctz8(live);
                it->index = i + (size_t)bit + 1u;
                return it->block->elems + (i + (size_t)bit) * h->elem_size;
            }
            it->index = i + take;
        }
        it->block = it->block->next; it->index = 0;
    }
    return NULL;
}

int wubu_hive_validate(const WuBuHiveStore *h)
{
    if (!h) return -1;
    if (h->elem_size == 0 || h->block_cap == 0) return -2;
    if (h->elem_size % sizeof(void *) != 0) return -3;
    if (h->fast) {
        if (h->order_len != h->num_blocks) return -4;
        if (h->order_len > 0u && !h->order) return -4;
        for (size_t i = 1; i < h->order_len; i++) {
            if ((uintptr_t)h->order[i - 1]->elems >= (uintptr_t)h->order[i]->elems) return -4;
        }
        for (size_t i = 1; i < h->order_len; i++) {
            uintptr_t prev_end = (uintptr_t)h->order[i - 1]->elems +
                                 h->order[i - 1]->cap * h->elem_size;
            if (prev_end > (uintptr_t)h->order[i]->elems) return -4;
        }
    }
    size_t seen_blocks = 0u;
    size_t sum_live = 0u;
    for (const WuBuHiveBlock *b = h->head; b; b = b->next) {
        seen_blocks++;
        if (b->cap == 0 || b->bump > b->cap || b->live > b->bump) return -5;
        size_t live = 0u, free_in_bump = 0u;
        for (size_t i = 0; i < b->cap; i++) {
            uint8_t s = b->skip[i];
            if (s > 1u) return -6;
            if (i < b->bump) {
                if (s == 0u) live++;
                else free_in_bump++;
            } else if (s == 0u) {
                return -6; /* unbumped slot must be skipped */
            }
        }
        if (live != b->live) return -5;
        sum_live += b->live;
        uint8_t *fseen = NULL;
        size_t fwalk = 0u;
        size_t idx = b->free_head;
        if (idx != SIZE_MAX) {
            fseen = (uint8_t *)calloc(b->cap, 1u);
            if (!fseen) return -9;
        }
        while (idx != SIZE_MAX) {
            if (idx >= b->cap || fseen[idx] || b->skip[idx] != 1u) { free(fseen); return -7; }
            fseen[idx] = 1u;
            fwalk++;
            size_t nxt = SIZE_MAX;
            memcpy(&nxt, b->elems + idx * h->elem_size, sizeof(size_t));
            idx = nxt;
        }
        free(fseen);
        if (fwalk != free_in_bump) return -7;
        if (b->bump == b->cap && b->live < b->cap && b->free_head == SIZE_MAX) return -7;
    }
    if (seen_blocks != h->num_blocks) return -8;
    if (sum_live != h->total_live) return -8;
    return 0;
}

/* ---------------- Persistent Elastic pthread Worker Pool inside WuBuHiveStore ---------------- */

#define WUBU_HIVE_TASK_COMPUTE 0
#define WUBU_HIVE_TASK_REDUCE  1

typedef struct {
    const double *const *grads;      /* active worker grads in stable_id order */
    const size_t        *samples;    /* matching per-worker sample counts */
    int                  n_active;
    bool                 weighted;
    double               inv_total_samples;
    double              *agg;        /* output parameter vector [n_params] */
} WuBuHiveReducePlan;

static void hive_reduce_slice(const WuBuHiveReducePlan *plan, size_t begin, size_t end,
                              double *out_norm_sq, bool *out_bad)
{
    double norm_sq = 0.0;
    bool bad = false;
    for (size_t i = begin; i < end; i++) {
        double acc = 0.0;
        bool row_bad = false;
        for (int w = 0; w < plan->n_active; w++) {
            double g = plan->grads[w][i];
            if (!isfinite(g)) row_bad = true;
            if (plan->weighted) acc += g * (double)plan->samples[w];
            else acc += g;
        }
        if (row_bad) {
            bad = true;
            acc = 0.0;
        }
        double g = acc * plan->inv_total_samples;
        plan->agg[i] = g;
        norm_sq += g * g;
    }
    *out_norm_sq = norm_sq;
    *out_bad = bad;
}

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
    uint64_t            last_heartbeat_ns; /* W2500-1925: monotonic heartbeat timestamp */

    /* Second phase of a hive step: reduce a disjoint parameter slice */
    int                 task_mode;
    const WuBuHiveReducePlan *reduce_plan;
    size_t              reduce_begin;
    size_t              reduce_end;
    double              reduce_norm_sq;
    bool                reduce_bad;
} WuBuWorkerCell;

static uint64_t hive_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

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
        if (c->task_mode == WUBU_HIVE_TASK_REDUCE) {
            const WuBuHiveReducePlan *plan = c->reduce_plan;
            size_t rb = c->reduce_begin, re = c->reduce_end;
            pthread_mutex_unlock(&c->mu);

            double norm_sq = 0.0;
            bool bad = false;
            hive_reduce_slice(plan, rb, re, &norm_sq, &bad);

            pthread_mutex_lock(&c->mu);
            c->reduce_norm_sq = norm_sq;
            c->reduce_bad = bad;
        } else {
            wubu_hive_worker_fn fn = c->fn;
            void *ctx = c->shared_ctx;
            int rank = c->rank, aw = c->active_workers;
            pthread_mutex_unlock(&c->mu);

            memset(c->local_grad, 0, c->n_params * sizeof(double));
            c->local_loss = 0.0;
            c->local_samples = 0;
            fn(rank, aw, ctx, c->local_grad, c->n_params, &c->local_loss, &c->local_samples);

            pthread_mutex_lock(&c->mu);
        }

        c->last_heartbeat_ns = hive_now_ns();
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
    if (hive->cell_store.total_live >= (size_t)WUBU_HIVE_MAX_WORKERS) return -5;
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
    cell->last_heartbeat_ns = hive_now_ns();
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

static void hive_stop_cell_cb(void *elem, void *ctx)
{
    (void)ctx;
    stop_worker_cell((WuBuWorkerCell *)elem);
}

int wubu_compute_hive_init_ex(WuBuComputeHive *hive, int num_workers, size_t n_params,
                              size_t max_block_cap, bool store_fast)
{
    if (!hive || num_workers <= 0 || n_params == 0) return -1;
    if (num_workers > WUBU_HIVE_MAX_WORKERS) {
        fprintf(stderr, "[WuBuHive] WARNING: num_workers=%d exceeds bound %d; falling back to 1 worker\n",
                num_workers, WUBU_HIVE_MAX_WORKERS);
        num_workers = 1;
    }
    memset(hive, 0, sizeof(*hive));
    hive->n_params = n_params;
    size_t bcap = (num_workers < 8) ? 8u : (size_t)num_workers;
    if (max_block_cap == 0 || max_block_cap < bcap) max_block_cap = bcap;
    if (wubu_hive_store_init_ex(&hive->cell_store, sizeof(WuBuWorkerCell), bcap,
                                max_block_cap, store_fast) != 0) return -2;
    hive->agg_grad = (double *)calloc(n_params, sizeof(double));
    if (!hive->agg_grad) { wubu_hive_store_destroy(&hive->cell_store); return -3; }
    for (int w = 0; w < num_workers; w++) {
        if (wubu_compute_hive_add_worker(hive) != 0) { wubu_compute_hive_destroy(hive); return -4; }
    }
    return 0;
}

int wubu_compute_hive_init(WuBuComputeHive *hive, int num_workers, size_t n_params)
{
    return wubu_compute_hive_init_ex(hive, num_workers, n_params, 0u, true);
}

void wubu_compute_hive_destroy(WuBuComputeHive *hive)
{
    if (!hive) return;
    wubu_hive_clear_with(&hive->cell_store, hive_stop_cell_cb, NULL);
    free(hive->agg_grad);
    hive->agg_grad = NULL;
}

static double hive_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

void wubu_compute_hive_stats(const WuBuComputeHive *hive, WuBuHiveStats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!hive) return;
    out->active_workers    = hive->active_workers;
    out->sync_rounds       = hive->sync_rounds;
    out->nonfinite_aborts  = hive->nonfinite_aborts;
    out->zero_sample_skips = hive->zero_sample_skips;
    out->last_loss         = hive->last_loss;
    out->last_step_ms      = hive->last_step_ms;
    out->last_grad_norm    = hive->last_grad_norm;
}

double wubu_compute_hive_grad_norm(const WuBuComputeHive *hive)
{
    if (!hive || !hive->agg_grad || hive->n_params == 0) return 0.0;
    double s2 = 0.0;
    for (size_t i = 0; i < hive->n_params; i++) {
        double g = hive->agg_grad[i];
        s2 += g * g;
    }
    return sqrt(s2);
}

static int hive_collect_worker_cells(WuBuComputeHive *hive, WuBuWorkerCell **cells)
{
    int W = hive->active_workers;
    int count = 0;
    WuBuHiveIter it;
    for (WuBuWorkerCell *c = (WuBuWorkerCell *)wubu_hive_first(&hive->cell_store, &it);
         c != NULL && count < W; c = (WuBuWorkerCell *)wubu_hive_next(&hive->cell_store, &it)) {
        cells[count++] = c;
    }
    if (count <= 0) return -2;
    for (int i = 0; i < count; i++) {
        for (int j = i + 1; j < count; j++) {
            if (cells[j]->stable_id < cells[i]->stable_id) {
                WuBuWorkerCell *t = cells[i]; cells[i] = cells[j]; cells[j] = t;
            }
        }
    }
    return count;
}

int wubu_compute_hive_launch(WuBuComputeHive *hive,
                             wubu_hive_worker_fn worker_fn,
                             void *shared_ctx)
{
    if (!hive || !worker_fn || hive->active_workers <= 0) return -1;
    if (hive->launch_pending) return -6;
    WuBuWorkerCell *cells[WUBU_HIVE_MAX_WORKERS];
    int count = hive_collect_worker_cells(hive, cells);
    if (count <= 0) return -2;

    if (count == 1) {
        WuBuWorkerCell *c = cells[0];
        memset(c->local_grad, 0, c->n_params * sizeof(double));
        c->local_loss = 0.0; c->local_samples = 0;
        worker_fn(0, 1, shared_ctx, c->local_grad, c->n_params, &c->local_loss, &c->local_samples);
        c->last_heartbeat_ns = hive_now_ns();
    } else {
        /* Wake all persistent workers simultaneously (zero pthread_create overhead!) */
        for (int w = 0; w < count; w++) {
            WuBuWorkerCell *c = cells[w];
            pthread_mutex_lock(&c->mu);
            c->rank = w; c->active_workers = count;
            c->fn = worker_fn; c->shared_ctx = shared_ctx;
            c->task_mode = WUBU_HIVE_TASK_COMPUTE;
            c->req_epoch++;
            pthread_cond_signal(&c->cv_go);
            pthread_mutex_unlock(&c->mu);
        }
    }
    hive->launch_fn = worker_fn;
    hive->launch_ctx = shared_ctx;
    hive->launch_count = count;
    hive->launch_t0_ms = hive_now_ms();
    hive->launch_pending = true;
    return 0;
}

int wubu_compute_hive_wait(WuBuComputeHive *hive,
                           double *out_avg_loss)
{
    if (!hive || !hive->launch_pending) return -1;
    WuBuWorkerCell *cells[WUBU_HIVE_MAX_WORKERS];
    int count = hive_collect_worker_cells(hive, cells);
    if (count != hive->launch_count) {
        hive->launch_pending = false;
        return -7;
    }

    if (count > 1) {
        /* Wait for completion */
        for (int w = 0; w < count; w++) {
            WuBuWorkerCell *c = cells[w];
            pthread_mutex_lock(&c->mu);
            while (c->done_epoch < c->req_epoch) pthread_cond_wait(&c->cv_done, &c->mu);
            pthread_mutex_unlock(&c->mu);
        }
    }

    /* W2500-1810 & W2500-1808: Preflight non-finite guard + zero-sample worker skip. */
    size_t total_active = 0;
    double total_loss = 0.0;
    size_t total_samples = 0;
    const double *grad_ptrs[WUBU_HIVE_MAX_WORKERS];
    size_t sample_counts[WUBU_HIVE_MAX_WORKERS];
    WuBuWorkerCell *active_cells[WUBU_HIVE_MAX_WORKERS];
    for (int w = 0; w < count; w++) {
        if (cells[w]->local_samples == 0) {
            hive->zero_sample_skips++;
            continue;
        }
        grad_ptrs[total_active]     = cells[w]->local_grad;
        sample_counts[total_active] = cells[w]->local_samples;
        active_cells[total_active]  = cells[w];
        total_active++;
        total_loss    += cells[w]->local_loss;
        total_samples += cells[w]->local_samples;
    }

    if (total_active == 0) {
        memset(hive->agg_grad, 0, hive->n_params * sizeof(double));
        hive->last_loss = 0.0;
        hive->last_samples = 0;
        hive->last_grad_norm = 0.0;
        hive->sync_rounds++;
        hive->last_step_ms = hive_now_ms() - hive->launch_t0_ms;
        if (out_avg_loss) *out_avg_loss = 0.0;
        hive->launch_pending = false;
        return 0;
    }

    double inv_s = 1.0 / (double)total_samples;
    size_t n_params = hive->n_params;
    WuBuHiveReducePlan plan;
    plan.grads             = grad_ptrs;
    plan.samples           = sample_counts;
    plan.n_active          = (int)total_active;
    plan.weighted          = (hive->weight_mode == (int)WUBU_HIVE_WEIGHT_SAMPLE_WEIGHTED);
    plan.inv_total_samples = inv_s;
    plan.agg               = hive->agg_grad;

    bool bad = false;
    double norm_sq = 0.0;
    if (total_active == 1) {
        hive_reduce_slice(&plan, 0, n_params, &norm_sq, &bad);
    } else {
        /* Second phase: reduce disjoint parameter slices on the persistent workers
         * so the whole-group reduction runs with W-way memory parallelism while the
         * per-element worker summation order stays identical to the serial pass. */
        size_t base = n_params / total_active;
        size_t rem  = n_params % total_active;
        size_t off = 0;
        for (size_t w = 0; w < total_active; w++) {
            size_t len = base + (w < rem ? 1u : 0u);
            WuBuWorkerCell *c = active_cells[w];
            pthread_mutex_lock(&c->mu);
            c->task_mode = WUBU_HIVE_TASK_REDUCE;
            c->reduce_plan = &plan;
            c->reduce_begin = off;
            c->reduce_end = off + len;
            c->req_epoch++;
            pthread_cond_signal(&c->cv_go);
            pthread_mutex_unlock(&c->mu);
            off += len;
        }
        for (size_t w = 0; w < total_active; w++) {
            WuBuWorkerCell *c = active_cells[w];
            pthread_mutex_lock(&c->mu);
            while (c->done_epoch < c->req_epoch) pthread_cond_wait(&c->cv_done, &c->mu);
            norm_sq += c->reduce_norm_sq;
            if (c->reduce_bad) bad = true;
            pthread_mutex_unlock(&c->mu);
        }
    }

    for (int w = 0; w < count; w++) {
        if (cells[w]->local_samples != 0 && !isfinite(cells[w]->local_loss)) bad = true;
    }
    if (bad) {
        hive->nonfinite_aborts++;
        memset(hive->agg_grad, 0, n_params * sizeof(double));
        hive->last_step_ms = hive_now_ms() - hive->launch_t0_ms;
        hive->launch_pending = false;
        return -5;
    }

    hive->last_loss = total_loss * inv_s;
    hive->last_samples   = total_samples;
    hive->last_grad_norm = sqrt(norm_sq);
    hive->sync_rounds++;
    hive->last_step_ms   = hive_now_ms() - hive->launch_t0_ms;
    if (out_avg_loss) *out_avg_loss = hive->last_loss;
    hive->launch_pending = false;
    return 0;
}

int wubu_compute_hive_step(WuBuComputeHive *hive,
                           wubu_hive_worker_fn worker_fn,
                           void *shared_ctx,
                           double *out_avg_loss)
{
    int rc = wubu_compute_hive_launch(hive, worker_fn, shared_ctx);
    if (rc != 0) return rc;
    return wubu_compute_hive_wait(hive, out_avg_loss);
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
    size_t plen = strlen(path);
    char *tmp_path = (char *)malloc(plen + 8u);
    if (!tmp_path) return -2;
    snprintf(tmp_path, plen + 8u, "%s.tmp", path);
    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) { free(tmp_path); return -2; }
    WuBuCkptHeader hdr = { {'W','U','B','2'}, 2u, space_id, 0u, step, (uint64_t)n_params, fnv1a_64(params, n_params * sizeof(double)) };
    size_t w1 = fwrite(&hdr, sizeof(hdr), 1, fp), w2 = fwrite(params, sizeof(double), n_params, fp);
    bool ok = (w1 == 1 && w2 == n_params);
    if (ok && fflush(fp) != 0) ok = false;
    if (ok) {
        int fd = fileno(fp);
#if defined(__linux__)
        if (fd >= 0 && fdatasync(fd) != 0) ok = false;
#else
        if (fd >= 0 && fsync(fd) != 0) ok = false;
#endif
    }
    if (fclose(fp) != 0) ok = false;
    if (ok) {
        if (rename(tmp_path, path) != 0) ok = false;
    } else {
        remove(tmp_path);
    }
    free(tmp_path);
    return ok ? 0 : -3;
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

/* ---------------------------------------------------------------------------
 * Distributed multi-node WuBuHive (WuBu) over POSIX TCP.
 * ------------------------------------------------------------------------- */

static int hive_set_nodelay(int fd)
{
    int one = 1;
    return setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) == 0 ? 0 : -1;
}

static int hive_send_all(int fd, const void *buf, size_t len)
{
    const unsigned char *p = (const unsigned char *)buf;
    while (len > 0) {
        ssize_t n = send(fd, p, len, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}

static int hive_recv_all(int fd, void *buf, size_t len)
{
    unsigned char *p = (unsigned char *)buf;
    while (len > 0) {
        ssize_t n = recv(fd, p, len, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}

static int hive_parse_hostport(const char *s, size_t len,
                               char *host, size_t host_cap,
                               char *port, size_t port_cap)
{
    while (len > 0 && (s[0] == ' ' || s[0] == '\t')) { s++; len--; }
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t' ||
                       s[len - 1] == '\r' || s[len - 1] == '\n')) {
        len--;
    }
    if (len == 0 || host_cap == 0 || port_cap == 0) return -1;

    size_t colon = SIZE_MAX;
    for (size_t i = len; i > 0; i--) {
        if (s[i - 1] == ':') { colon = i - 1; break; }
    }
    if (colon == SIZE_MAX) return -1;

    const char *hs = s;
    size_t hlen = colon;
    const char *ps = s + colon + 1;
    size_t plen = len - colon - 1;
    if (hlen >= 2 && hs[0] == '[' && hs[hlen - 1] == ']') {
        hs++;
        hlen -= 2;
    }
    if (plen == 0 || hlen >= host_cap || plen >= port_cap) return -1;

    memcpy(host, hs, hlen);
    host[hlen] = '\0';
    memcpy(port, ps, plen);
    port[plen] = '\0';
    return 0;
}

static int hive_bind_listen(const char *host, const char *port, int backlog)
{
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;

    if (getaddrinfo(host[0] != '\0' ? host : NULL, port, &hints, &res) != 0) return -1;

    int lfd = -1;
    for (struct addrinfo *ai = res; ai != NULL; ai = ai->ai_next) {
        int fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        int one = 1;
        if (setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) != 0) {
            close(fd);
            continue;
        }
        if (bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 &&
            listen(fd, backlog > 0 ? backlog : 1) == 0) {
            lfd = fd;
            break;
        }
        close(fd);
    }
    freeaddrinfo(res);
    return lfd;
}

static int hive_connect_retry(const char *host, const char *port, int timeout_ms)
{
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    if (getaddrinfo(host, port, &hints, &res) != 0) return -1;

    struct timespec start;
    if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) {
        freeaddrinfo(res);
        return -1;
    }

    int fd = -1;
    for (;;) {
        for (struct addrinfo *ai = res; ai != NULL; ai = ai->ai_next) {
            int sfd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
            if (sfd < 0) continue;
            if (connect(sfd, ai->ai_addr, ai->ai_addrlen) == 0) {
                if (hive_set_nodelay(sfd) != 0) {
                    close(sfd);
                    freeaddrinfo(res);
                    return -1;
                }
                fd = sfd;
                break;
            }
            close(sfd);
        }
        if (fd >= 0) break;

        struct timespec now;
        if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) break;
        long elapsed_ms = (long)(now.tv_sec - start.tv_sec) * 1000L +
                          (long)(now.tv_nsec - start.tv_nsec) / 1000000L;
        if (elapsed_ms >= timeout_ms) break;

        struct timespec ts;
        ts.tv_sec = 0;
        ts.tv_nsec = 15000000L;
        while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {
        }
    }
    freeaddrinfo(res);
    return fd;
}

int wubu_dist_hive_init(WuBuDistHive *dh, int rank, int world_size, const char *peers_csv)
{
    if (!dh) return -1;
    memset(dh, 0, sizeof(*dh));
    dh->rank = rank;
    dh->world_size = world_size;
    dh->listen_fd = -1;

    if (world_size <= 1) {
        dh->rank = 0;
        dh->world_size = 1;
        return 0;
    }
    if (rank < 0 || rank >= world_size || !peers_csv) return -1;

    int count = 1;
    for (const char *c = peers_csv; *c != '\0'; c++) {
        if (*c == ',') count++;
    }
    if (count < world_size) return -1;

    const char *comma = strchr(peers_csv, ',');
    size_t entry_len = comma ? (size_t)(comma - peers_csv) : strlen(peers_csv);
    char host[256];
    char port[32];
    if (hive_parse_hostport(peers_csv, entry_len, host, sizeof(host),
                            port, sizeof(port)) != 0) {
        return -1;
    }

    if (rank == 0) {
        int lfd = hive_bind_listen(host, port, world_size);
        if (lfd < 0) return -1;
        dh->listen_fd = lfd;

        dh->peer_fds = (int *)malloc((size_t)world_size * sizeof(int));
        if (!dh->peer_fds) {
            wubu_dist_hive_destroy(dh);
            return -1;
        }
        for (int r = 0; r < world_size; r++) dh->peer_fds[r] = -1;

        int accepted = 0;
        while (accepted < world_size - 1) {
            int fd;
            do {
                fd = accept(lfd, NULL, NULL);
            } while (fd < 0 && errno == EINTR);
            if (fd < 0) {
                wubu_dist_hive_destroy(dh);
                return -1;
            }
            if (hive_set_nodelay(fd) != 0) {
                close(fd);
                wubu_dist_hive_destroy(dh);
                return -1;
            }
            int32_t peer_rank = 0;
            if (hive_recv_all(fd, &peer_rank, sizeof(peer_rank)) != 0) {
                close(fd);
                wubu_dist_hive_destroy(dh);
                return -1;
            }
            if (peer_rank <= 0 || peer_rank >= world_size ||
                dh->peer_fds[peer_rank] != -1) {
                close(fd);
                wubu_dist_hive_destroy(dh);
                return -1;
            }
            dh->peer_fds[peer_rank] = fd;
            accepted++;
        }
        close(lfd);
        dh->listen_fd = -1;
        return 0;
    }

    int fd = hive_connect_retry(host, port, 5000);
    if (fd < 0) return -1;

    dh->peer_fds = (int *)malloc(sizeof(int));
    if (!dh->peer_fds) {
        close(fd);
        return -1;
    }
    dh->peer_fds[0] = fd;

    int32_t rank32 = (int32_t)rank;
    if (hive_send_all(fd, &rank32, sizeof(rank32)) != 0) {
        wubu_dist_hive_destroy(dh);
        return -1;
    }
    return 0;
}

void wubu_dist_hive_destroy(WuBuDistHive *dh)
{
    if (!dh) return;
    if (dh->listen_fd >= 0) {
        close(dh->listen_fd);
        dh->listen_fd = -1;
    }
    if (dh->peer_fds) {
        if (dh->rank == 0) {
            for (int r = 1; r < dh->world_size; r++) {
                if (dh->peer_fds[r] >= 0) close(dh->peer_fds[r]);
            }
        } else if (dh->peer_fds[0] >= 0) {
            close(dh->peer_fds[0]);
        }
        free(dh->peer_fds);
        dh->peer_fds = NULL;
    }
    dh->sync_rounds = 0;
    dh->bytes_sent = 0;
    dh->bytes_recv = 0;
}

int wubu_dist_hive_allreduce_f64(WuBuDistHive *dh, double *buf, size_t n_elems, bool average)
{
    if (!dh || (!buf && n_elems > 0)) return -1;
    if (dh->world_size <= 1) return 0;
    if (n_elems > SIZE_MAX / sizeof(double)) return -1;
    if (n_elems == 0) {
        dh->sync_rounds++;
        return 0;
    }

    size_t nbytes = n_elems * sizeof(double);
    if (dh->rank == 0) {
        if (!dh->peer_fds) return -1;
        double *tmp = (double *)malloc(nbytes);
        if (!tmp) return -1;

        for (int r = 1; r < dh->world_size; r++) {
            int fd = dh->peer_fds[r];
            if (fd < 0) { free(tmp); return -1; }
            if (hive_recv_all(fd, tmp, nbytes) != 0) { free(tmp); return -1; }
            dh->bytes_recv += (uint64_t)nbytes;
            for (size_t i = 0; i < n_elems; i++) buf[i] += tmp[i];
        }
        if (average) {
            double inv = 1.0 / (double)dh->world_size;
            for (size_t i = 0; i < n_elems; i++) buf[i] *= inv;
        }
        for (int r = 1; r < dh->world_size; r++) {
            int fd = dh->peer_fds[r];
            if (fd < 0) { free(tmp); return -1; }
            if (hive_send_all(fd, buf, nbytes) != 0) { free(tmp); return -1; }
            dh->bytes_sent += (uint64_t)nbytes;
        }
        free(tmp);
    } else {
        if (!dh->peer_fds || dh->peer_fds[0] < 0) return -1;
        int fd = dh->peer_fds[0];
        if (hive_send_all(fd, buf, nbytes) != 0) return -1;
        dh->bytes_sent += (uint64_t)nbytes;
        if (hive_recv_all(fd, buf, nbytes) != 0) return -1;
        dh->bytes_recv += (uint64_t)nbytes;
    }
    dh->sync_rounds++;
    return 0;
}

int wubu_dist_hive_bcast_f32(WuBuDistHive *dh, float *buf, size_t n_elems)
{
    if (!dh || (!buf && n_elems > 0)) return -1;
    if (dh->world_size <= 1 || n_elems == 0) return 0;
    if (n_elems > SIZE_MAX / sizeof(float)) return -1;

    size_t nbytes = n_elems * sizeof(float);
    if (dh->rank == 0) {
        if (!dh->peer_fds) return -1;
        for (int r = 1; r < dh->world_size; r++) {
            int fd = dh->peer_fds[r];
            if (fd < 0) return -1;
            if (hive_send_all(fd, buf, nbytes) != 0) return -1;
            dh->bytes_sent += (uint64_t)nbytes;
        }
    } else {
        if (!dh->peer_fds || dh->peer_fds[0] < 0) return -1;
        int fd = dh->peer_fds[0];
        if (hive_recv_all(fd, buf, nbytes) != 0) return -1;
        dh->bytes_recv += (uint64_t)nbytes;
    }
    return 0;
}

/* ============================================================================
 * Wave 6C: Hive Reduction, DiLoCo / Local-SGD, Heartbeat & Framed Codec
 * ============================================================================ */

void wubu_compute_hive_set_weight_mode(WuBuComputeHive *hive, WuBuHiveWeightMode mode)
{
    if (!hive) return;
    hive->weight_mode = (int)mode;
}

uint64_t wubu_compute_hive_outer_version(const WuBuComputeHive *hive)
{
    return hive ? hive->outer_version : 0ull;
}

void wubu_compute_hive_bump_outer_version(WuBuComputeHive *hive)
{
    if (!hive) return;
    hive->outer_version++;
}

int wubu_compute_hive_check_heartbeats(const WuBuComputeHive *hive,
                                       uint64_t max_age_ns,
                                       int *out_stale_workers)
{
    if (!hive || !out_stale_workers) return -1;
    uint64_t now = hive_now_ns();
    int stale = 0;
    WuBuHiveIter it;
    for (WuBuWorkerCell *c = (WuBuWorkerCell *)wubu_hive_first(&hive->cell_store, &it);
         c != NULL; c = (WuBuWorkerCell *)wubu_hive_next(&hive->cell_store, &it)) {
        uint64_t hb = c->last_heartbeat_ns;
        if (hb == 0ull || (now > hb && (now - hb) > max_age_ns)) stale++;
    }
    *out_stale_workers = stale;
    return 0;
}

/* W2500-1909: Chunked parameter all-reduce primitive using cache-sized scratch */
int wubu_hive_allreduce_params_f32(const float *const *worker_params,
                                   int num_workers,
                                   size_t n_params,
                                   size_t chunk_elems,
                                   bool average,
                                   float *out_params)
{
    if (!worker_params || !out_params || num_workers <= 0 || n_params == 0u) return -1;
    for (int w = 0; w < num_workers; w++) {
        if (!worker_params[w]) return -2;
    }
    size_t csz = (chunk_elems > 0u) ? chunk_elems : 4096u;
    if (csz > n_params) csz = n_params;
    double *scratch = (double *)calloc(csz, sizeof(double));
    if (!scratch) return -3;

    double scale = average ? (1.0 / (double)num_workers) : 1.0;
    for (size_t off = 0u; off < n_params; off += csz) {
        size_t len = n_params - off;
        if (len > csz) len = csz;
        memset(scratch, 0, len * sizeof(double));
        for (int w = 0; w < num_workers; w++) {
            const float *src = worker_params[w] + off;
            for (size_t i = 0u; i < len; i++) {
                double v = (double)src[i];
                if (!isfinite(v)) { free(scratch); return -4; }
                scratch[i] += v;
            }
        }
        for (size_t i = 0u; i < len; i++) {
            out_params[off + i] = (float)(scratch[i] * scale);
        }
    }
    free(scratch);
    return 0;
}

/* W2500-1913, 1914, 1915, 1921, 1922: DiLoCo / Local-SGD */
int wubu_diloco_init(WuBuDiLoCoState *ds,
                     const float *init_params,
                     size_t n_params,
                     int sync_every_local_steps,
                     double outer_lr,
                     double outer_beta,
                     uint64_t max_staleness)
{
    if (!ds || !init_params || n_params == 0u || sync_every_local_steps <= 0 ||
        !isfinite(outer_lr) || outer_lr <= 0.0 || !isfinite(outer_beta) ||
        outer_beta < 0.0 || outer_beta >= 1.0) {
        return -1;
    }
    memset(ds, 0, sizeof(*ds));
    ds->n_params = n_params;
    ds->sync_every_local_steps = sync_every_local_steps;
    ds->outer_lr = outer_lr;
    ds->outer_beta = outer_beta;
    ds->max_staleness = max_staleness;
    ds->outer_version = 0ull;
    ds->outer_params = (float *)calloc(n_params, sizeof(float));
    ds->outer_m      = (float *)calloc(n_params, sizeof(float));
    ds->pseudo_grad  = (float *)calloc(n_params, sizeof(float));
    if (!ds->outer_params || !ds->outer_m || !ds->pseudo_grad) {
        wubu_diloco_destroy(ds);
        return -2;
    }
    memcpy(ds->outer_params, init_params, n_params * sizeof(float));
    return 0;
}

void wubu_diloco_destroy(WuBuDiLoCoState *ds)
{
    if (!ds) return;
    free(ds->outer_params);
    free(ds->outer_m);
    free(ds->pseudo_grad);
    memset(ds, 0, sizeof(*ds));
}

double wubu_diloco_staleness_weight(const WuBuDiLoCoState *ds, uint64_t worker_param_version)
{
    if (!ds) return 0.0;
    if (worker_param_version > ds->outer_version) return 0.0;
    uint64_t lag = ds->outer_version - worker_param_version;
    if (lag > ds->max_staleness) return 0.0;
    return 1.0 / (1.0 + (double)lag);
}

bool wubu_diloco_version_fence(const WuBuDiLoCoState *ds, uint64_t worker_param_version)
{
    if (!ds) return false;
    return worker_param_version == ds->outer_version;
}

int wubu_diloco_compute_pseudo_grad(WuBuDiLoCoState *ds,
                                    const float *const *worker_local_params,
                                    const uint64_t *worker_param_versions,
                                    int num_workers,
                                    int *out_accepted_workers)
{
    if (!ds || !ds->outer_params || !ds->pseudo_grad || !worker_local_params || num_workers <= 0) {
        return -1;
    }
    double *acc = (double *)calloc(ds->n_params, sizeof(double));
    if (!acc) return -2;

    double total_w = 0.0;
    int accepted = 0;
    for (int w = 0; w < num_workers; w++) {
        if (!worker_local_params[w]) { free(acc); return -3; }
        double wt = 1.0;
        if (worker_param_versions) {
            wt = wubu_diloco_staleness_weight(ds, worker_param_versions[w]);
            if (wt <= 0.0) continue;
        }
        accepted++;
        total_w += wt;
        const float *loc = worker_local_params[w];
        for (size_t i = 0u; i < ds->n_params; i++) {
            double d = (double)ds->outer_params[i] - (double)loc[i];
            if (!isfinite(d)) { free(acc); return -4; }
            acc[i] += wt * d;
        }
    }
    if (out_accepted_workers) *out_accepted_workers = accepted;
    if (accepted == 0 || total_w <= 0.0) {
        memset(ds->pseudo_grad, 0, ds->n_params * sizeof(float));
        free(acc);
        return -5;
    }
    double inv_w = 1.0 / total_w;
    for (size_t i = 0u; i < ds->n_params; i++) {
        ds->pseudo_grad[i] = (float)(acc[i] * inv_w);
    }
    free(acc);
    return 0;
}

int wubu_diloco_outer_nesterov_step(WuBuDiLoCoState *ds, float *out_broadcast_params)
{
    if (!ds || !ds->outer_params || !ds->outer_m || !ds->pseudo_grad) return -1;
    double beta = ds->outer_beta;
    double lr   = ds->outer_lr;
    for (size_t i = 0u; i < ds->n_params; i++) {
        double g = (double)ds->pseudo_grad[i];
        if (!isfinite(g)) return -2;
        double m_new = beta * (double)ds->outer_m[i] + g;
        double nesterov_g = g + beta * m_new;
        ds->outer_m[i] = (float)m_new;
        ds->outer_params[i] = (float)((double)ds->outer_params[i] - lr * nesterov_g);
    }
    ds->outer_version++;
    if (out_broadcast_params) {
        memcpy(out_broadcast_params, ds->outer_params, ds->n_params * sizeof(float));
    }
    return 0;
}

/* W2500-1930: Framed TCP hive message codec (canonical little-endian) */
static void hive_put_u32_le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static void hive_put_u64_le(uint8_t *p, uint64_t v)
{
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)((v >> (8 * i)) & 0xffu);
}

static uint32_t hive_get_u32_le(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t hive_get_u64_le(const uint8_t *p)
{
    uint64_t v = 0ull;
    for (int i = 0; i < 8; i++) v |= ((uint64_t)p[i] << (8 * i));
    return v;
}

int wubu_hive_frame_encode(uint32_t msg_type,
                           uint64_t version,
                           const void *payload,
                           uint32_t payload_len,
                           uint32_t max_frame_bytes,
                           uint8_t *out_buf,
                           size_t out_cap,
                           size_t *out_written)
{
    if (!out_buf || !out_written) return -1;
    if (payload_len > 0u && !payload) return -2;
    size_t total = (size_t)WUBU_HIVE_FRAME_HEADER_BYTES + (size_t)payload_len;
    if (max_frame_bytes > 0u && total > (size_t)max_frame_bytes) return -3;
    if (total > out_cap) return -4;
    hive_put_u32_le(out_buf + 0,  WUBU_HIVE_FRAME_MAGIC);
    hive_put_u32_le(out_buf + 4,  payload_len);
    hive_put_u32_le(out_buf + 8,  msg_type);
    hive_put_u64_le(out_buf + 12, version);
    if (payload_len > 0u) memcpy(out_buf + WUBU_HIVE_FRAME_HEADER_BYTES, payload, payload_len);
    *out_written = total;
    return 0;
}

int wubu_hive_frame_decode(const uint8_t *in_buf,
                           size_t in_len,
                           uint32_t max_frame_bytes,
                           WuBuHiveFrameHeader *out_hdr,
                           const uint8_t **out_payload)
{
    if (!in_buf || !out_hdr || in_len < WUBU_HIVE_FRAME_HEADER_BYTES) return -1;
    uint32_t magic = hive_get_u32_le(in_buf + 0);
    if (magic != WUBU_HIVE_FRAME_MAGIC) return -2;
    uint32_t plen = hive_get_u32_le(in_buf + 4);
    uint32_t mtype = hive_get_u32_le(in_buf + 8);
    uint64_t ver = hive_get_u64_le(in_buf + 12);
    size_t total = (size_t)WUBU_HIVE_FRAME_HEADER_BYTES + (size_t)plen;
    if (max_frame_bytes > 0u && total > (size_t)max_frame_bytes) return -3;
    if (in_len < total) return -4;
    out_hdr->magic = magic;
    out_hdr->payload_len = plen;
    out_hdr->msg_type = mtype;
    out_hdr->version = ver;
    if (out_payload) *out_payload = in_buf + WUBU_HIVE_FRAME_HEADER_BYTES;
    return 0;
}
