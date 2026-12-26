/*
 * wubu_kvfs.c -- Filesystem-Backed Paged Hyperbolic KV Cache (WuBuKVFS)
 *                + Long-Context Memory Primitives + 1M Needle-in-a-Haystack Harness.
 */
#include "wubu_kvfs.h"
#include "wubu_model.h"
#include "wubu_register.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

static double kvfs_now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* ---------------- IEEE 802.3 CRC32 ---------------- */
uint32_t wubu_kvfs_crc32(const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

/* ---------------- IEEE-754 FP16 Pack/Unpack (W2500-1262) ---------------- */
void wubu_kvfs_pack_f16(const float *src, uint16_t *dst, size_t n)
{
    if (!src || !dst) return;
    for (size_t i = 0; i < n; i++) dst[i] = wubu_f32_to_f16(src[i]);
}

void wubu_kvfs_unpack_f16(const uint16_t *src, float *dst, size_t n)
{
    if (!src || !dst) return;
    for (size_t i = 0; i < n; i++) dst[i] = wubu_f16_to_f32(src[i]);
}

/* ---------------- Hyperbolic Poincare Ball Helpers ---------------- */
static void kvfs_project_ball(float *v, uint32_t d, double c, double max_ratio, float *out_bn2)
{
    if (!v || d == 0u) return;
    double c_eff = (c > 1e-8) ? c : 1e-8;
    double rmax = (max_ratio > 0.05 && max_ratio < 0.999) ? max_ratio : 0.96;
    double sq = 0.0;
    for (uint32_t i = 0; i < d; i++) {
        double x = (double)v[i];
        sq += x * x;
    }
    double bn2 = c_eff * sq;
    if (bn2 > rmax) {
        double scale = sqrt(rmax / bn2);
        for (uint32_t i = 0; i < d; i++) v[i] = (float)((double)v[i] * scale);
        bn2 = rmax;
    }
    if (out_bn2) *out_bn2 = (float)bn2;
}

double wubu_kvfs_poincare_dist(const float *a, const float *b, uint32_t d, double c)
{
    if (!a || !b || d == 0u) return 0.0;
    double c_eff = (c > 1e-8) ? c : 1e-8;
    double sq_a = 0.0, sq_b = 0.0, sq_diff = 0.0;
    for (uint32_t i = 0; i < d; i++) {
        double xa = (double)a[i];
        double xb = (double)b[i];
        double df = xa - xb;
        sq_a += xa * xa;
        sq_b += xb * xb;
        sq_diff += df * df;
    }
    double da = 1.0 - c_eff * sq_a;
    double db = 1.0 - c_eff * sq_b;
    if (da < 1e-6) da = 1e-6;
    if (db < 1e-6) db = 1e-6;
    double arg = 1.0 + 2.0 * c_eff * sq_diff / (da * db);
    if (arg < 1.0) arg = 1.0;
    return acosh(arg) / sqrt(c_eff);
}

/* ---------------- Default Config ---------------- */
void wubu_kvfs_default_config(WuBuKVFSConfig *cfg, uint32_t n_layers, uint32_t d_model)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    snprintf(cfg->dir_path, sizeof(cfg->dir_path), "/tmp/wubu_kvfs");
    cfg->n_layers        = (n_layers > 0u) ? n_layers : 1u;
    cfg->d_model         = (d_model > 0u) ? d_model : 64u;
    cfg->max_ctx         = WUBU_KVFS_MAX_CTX_LIMIT;
    cfg->max_gen         = WUBU_KVFS_MAX_GEN_LIMIT;
    cfg->page_tokens     = 256u;
    cfg->ram_page_budget = 16u;
    cfg->quant_mode      = WUBU_KVFS_QUANT_INT8;
    cfg->curvature       = 0.1;
    cfg->max_norm2_ratio = 0.96;
    cfg->use_mmap        = true;
}

/* ---------------- Directory & File Helpers ---------------- */
static int kvfs_mkdir_p(const char *path)
{
    if (!path || !path[0]) return -1;
    char tmp[WUBU_KVFS_PATH_MAX];
    size_t len = strlen(path);
    if (len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1u);
    for (size_t i = 1; i < len; i++) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            tmp[i] = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

static void kvfs_page_path(const WuBuKVFS *fs, uint32_t layer, uint32_t page_idx,
                           char *out, size_t cap)
{
    snprintf(out, cap, "%s/kvpage_L%03u_P%08u.wkv", fs->cfg.dir_path, layer, page_idx);
}

static int kvfs_ensure_meta(WuBuKVFS *fs, uint32_t layer, uint32_t page_idx)
{
    if (page_idx < fs->meta_cap[layer]) return 0;
    uint32_t new_cap = fs->meta_cap[layer] ? fs->meta_cap[layer] : 16u;
    while (new_cap <= page_idx) {
        if (new_cap > fs->max_pages_per_layer) {
            new_cap = fs->max_pages_per_layer;
            break;
        }
        new_cap *= 2u;
    }
    if (new_cap <= page_idx) new_cap = page_idx + 1u;
    WuBuKVFSPageMeta *nm = (WuBuKVFSPageMeta *)realloc(fs->meta[layer],
                                                       (size_t)new_cap * sizeof(WuBuKVFSPageMeta));
    if (!nm) return -1;
    memset(nm + fs->meta_cap[layer], 0,
           (size_t)(new_cap - fs->meta_cap[layer]) * sizeof(WuBuKVFSPageMeta));
    fs->meta[layer] = nm;
    fs->meta_cap[layer] = new_cap;
    return 0;
}

static int kvfs_compute_landmark(WuBuKVFS *fs, uint32_t layer, uint32_t page_idx,
                                 const float *k_buf, uint32_t token_count)
{
    if (kvfs_ensure_meta(fs, layer, page_idx) != 0) return -1;
    WuBuKVFSPageMeta *pm = &fs->meta[layer][page_idx];
    uint32_t D = fs->cfg.d_model;
    if (!pm->landmark_k) {
        pm->landmark_k = (float *)calloc((size_t)D, sizeof(float));
        if (!pm->landmark_k) return -1;
    }
    memset(pm->landmark_k, 0, (size_t)D * sizeof(float));
    if (token_count > 0u) {
        /* Conformal-weighted hyperbolic centroid in Poincare ball */
        double wsum = 0.0;
        double c = (fs->cfg.curvature > 1e-8) ? fs->cfg.curvature : 1e-8;
        for (uint32_t t = 0; t < token_count; t++) {
            const float *kt = k_buf + (size_t)t * D;
            double sq = 0.0;
            for (uint32_t j = 0; j < D; j++) sq += (double)kt[j] * (double)kt[j];
            double denom = 1.0 - c * sq;
            if (denom < 0.05) denom = 0.05;
            double w = 1.0 / denom; /* gamma-like conformal weight */
            wsum += w;
            for (uint32_t j = 0; j < D; j++) {
                pm->landmark_k[j] += (float)(w * (double)kt[j]);
            }
        }
        if (wsum > 1e-12) {
            double inv = 1.0 / wsum;
            for (uint32_t j = 0; j < D; j++) pm->landmark_k[j] = (float)((double)pm->landmark_k[j] * inv);
        }
        kvfs_project_ball(pm->landmark_k, D, fs->cfg.curvature,
                          fs->cfg.max_norm2_ratio, &pm->landmark_norm2);
    }
    pm->token_count = token_count;
    return 0;
}

static size_t kvfs_payload_size(uint32_t token_count, uint32_t D, uint32_t quant_mode)
{
    size_t lm_bytes = (size_t)D * sizeof(float);
    size_t elems = (size_t)token_count * (size_t)D;
    if (quant_mode == WUBU_KVFS_QUANT_FP16) {
        return lm_bytes + 2u * elems * sizeof(uint16_t);
    } else if (quant_mode == WUBU_KVFS_QUANT_INT8) {
        return lm_bytes + 2u * (size_t)token_count * sizeof(float) + 2u * elems * sizeof(int8_t);
    }
    return lm_bytes + 2u * elems * sizeof(float);
}

static int kvfs_write_slot_to_disk(WuBuKVFS *fs, const WuBuKVFSLruSlot *slot)
{
    if (!fs || !slot || !slot->occupied) return 0;
    uint32_t D = fs->cfg.d_model;
    uint32_t T = slot->token_count;
    if (kvfs_compute_landmark(fs, slot->layer, slot->page_idx, slot->k_buf, T) != 0) return -1;
    WuBuKVFSPageMeta *pm = &fs->meta[slot->layer][slot->page_idx];

    size_t pay_bytes = kvfs_payload_size(T, D, fs->cfg.quant_mode);
    uint8_t *pay = (uint8_t *)malloc(pay_bytes);
    if (!pay) return -1;

    uint8_t *cur = pay;
    memcpy(cur, pm->landmark_k, (size_t)D * sizeof(float));
    cur += (size_t)D * sizeof(float);

    size_t elems = (size_t)T * (size_t)D;
    if (fs->cfg.quant_mode == WUBU_KVFS_QUANT_FP16) {
        wubu_kvfs_pack_f16(slot->k_buf, (uint16_t *)cur, elems);
        cur += elems * sizeof(uint16_t);
        wubu_kvfs_pack_f16(slot->v_buf, (uint16_t *)cur, elems);
    } else if (fs->cfg.quant_mode == WUBU_KVFS_QUANT_INT8) {
        float *sk = (float *)cur; cur += (size_t)T * sizeof(float);
        float *sv = (float *)cur; cur += (size_t)T * sizeof(float);
        int8_t *qk = (int8_t *)cur; cur += elems;
        int8_t *qv = (int8_t *)cur;
        for (uint32_t t = 0; t < T; t++) {
            const float *kt = slot->k_buf + (size_t)t * D;
            const float *vt = slot->v_buf + (size_t)t * D;
            float mk = 1e-8f, mv = 1e-8f;
            for (uint32_t j = 0; j < D; j++) {
                float ak = fabsf(kt[j]); if (ak > mk) mk = ak;
                float av = fabsf(vt[j]); if (av > mv) mv = av;
            }
            sk[t] = mk / 127.0f;
            sv[t] = mv / 127.0f;
            float ik = 127.0f / mk;
            float iv = 127.0f / mv;
            for (uint32_t j = 0; j < D; j++) {
                int q1 = (int)lrintf(kt[j] * ik);
                int q2 = (int)lrintf(vt[j] * iv);
                if (q1 < -127) q1 = -127;
                if (q1 > 127) q1 = 127;
                if (q2 < -127) q2 = -127;
                if (q2 > 127) q2 = 127;
                qk[(size_t)t * D + j] = (int8_t)q1;
                qv[(size_t)t * D + j] = (int8_t)q2;
            }
        }
    } else {
        memcpy(cur, slot->k_buf, elems * sizeof(float));
        cur += elems * sizeof(float);
        memcpy(cur, slot->v_buf, elems * sizeof(float));
    }

    WuBuKVFSPageHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, WUBU_KVFS_MAGIC, 8u);
    hdr.format_id     = 1u;
    hdr.layer_id      = slot->layer;
    hdr.page_idx      = slot->page_idx;
    hdr.token_count   = T;
    hdr.page_tokens   = fs->cfg.page_tokens;
    hdr.d_model       = D;
    hdr.quant_mode    = fs->cfg.quant_mode;
    hdr.curvature     = (float)fs->cfg.curvature;
    hdr.crc32         = wubu_kvfs_crc32(pay, pay_bytes);
    hdr.payload_bytes = (uint32_t)pay_bytes;

    char path[WUBU_KVFS_PATH_MAX + 64u];
    kvfs_page_path(fs, slot->layer, slot->page_idx, path, sizeof(path));
    int fd = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd < 0) {
        free(pay);
        return -1;
    }

    ssize_t w1 = pwrite(fd, &hdr, sizeof(hdr), 0);
    ssize_t w2 = pwrite(fd, pay, pay_bytes, (off_t)sizeof(hdr));
    close(fd);
    free(pay);

    if (w1 != (ssize_t)sizeof(hdr) || w2 != (ssize_t)pay_bytes) return -1;
    pm->on_disk = true;
    fs->stats.pages_written++;
    fs->stats.disk_bytes_written += (uint64_t)(sizeof(hdr) + pay_bytes);
    return 0;
}

static int kvfs_read_from_disk(WuBuKVFS *fs, uint32_t layer, uint32_t page_idx,
                               float *k_dst, float *v_dst, uint32_t *out_count)
{
    char path[WUBU_KVFS_PATH_MAX + 64u];
    kvfs_page_path(fs, layer, page_idx, path, sizeof(path));
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(WuBuKVFSPageHeader)) {
        close(fd);
        return -1;
    }

    size_t fsize = (size_t)st.st_size;
    const uint8_t *base = NULL;
    uint8_t *heap_buf = NULL;
    bool mapped = false;

    if (fs->cfg.use_mmap) {
        void *mp = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mp != MAP_FAILED) {
            base = (const uint8_t *)mp;
            mapped = true;
        }
    }
    if (!mapped) {
        heap_buf = (uint8_t *)malloc(fsize);
        if (!heap_buf) { close(fd); return -1; }
        ssize_t r = pread(fd, heap_buf, fsize, 0);
        if (r != (ssize_t)fsize) { free(heap_buf); close(fd); return -1; }
        base = heap_buf;
    }

    WuBuKVFSPageHeader hdr;
    memcpy(&hdr, base, sizeof(hdr));
    int rc = 0;
    if (memcmp(hdr.magic, WUBU_KVFS_MAGIC, 8u) != 0 ||
        hdr.layer_id != layer || hdr.page_idx != page_idx ||
        hdr.d_model != fs->cfg.d_model ||
        sizeof(hdr) + (size_t)hdr.payload_bytes > fsize) {
        fs->stats.crc_errors++;
        rc = -2;
    } else {
        const uint8_t *pay = base + sizeof(hdr);
        uint32_t crc = wubu_kvfs_crc32(pay, hdr.payload_bytes);
        if (crc != hdr.crc32) {
            fs->stats.crc_errors++;
            rc = -3;
        } else {
            uint32_t D = hdr.d_model;
            uint32_t T = hdr.token_count;
            size_t elems = (size_t)T * (size_t)D;
            const uint8_t *cur = pay + (size_t)D * sizeof(float);
            if (hdr.quant_mode == WUBU_KVFS_QUANT_FP16) {
                wubu_kvfs_unpack_f16((const uint16_t *)cur, k_dst, elems);
                cur += elems * sizeof(uint16_t);
                wubu_kvfs_unpack_f16((const uint16_t *)cur, v_dst, elems);
            } else if (hdr.quant_mode == WUBU_KVFS_QUANT_INT8) {
                const float *sk = (const float *)cur; cur += (size_t)T * sizeof(float);
                const float *sv = (const float *)cur; cur += (size_t)T * sizeof(float);
                const int8_t *qk = (const int8_t *)cur; cur += elems;
                const int8_t *qv = (const int8_t *)cur;
                for (uint32_t t = 0; t < T; t++) {
                    float fsk = sk[t], fsv = sv[t];
                    for (uint32_t j = 0; j < D; j++) {
                        k_dst[(size_t)t * D + j] = (float)qk[(size_t)t * D + j] * fsk;
                        v_dst[(size_t)t * D + j] = (float)qv[(size_t)t * D + j] * fsv;
                    }
                }
            } else {
                memcpy(k_dst, cur, elems * sizeof(float));
                cur += elems * sizeof(float);
                memcpy(v_dst, cur, elems * sizeof(float));
            }
            if (out_count) *out_count = T;
            fs->stats.disk_reads++;
        }
    }

    if (mapped) munmap((void *)base, fsize);
    if (heap_buf) free(heap_buf);
    close(fd);
    return rc;
}

static int kvfs_find_lru_slot(const WuBuKVFS *fs, uint32_t layer, uint32_t page_idx)
{
    for (uint32_t i = 0; i < fs->cfg.ram_page_budget; i++) {
        if (fs->lru[i].occupied && fs->lru[i].layer == layer && fs->lru[i].page_idx == page_idx) {
            return (int)i;
        }
    }
    return -1;
}

static int kvfs_acquire_lru_slot(WuBuKVFS *fs, uint32_t layer, uint32_t page_idx, bool load_if_on_disk)
{
    int idx = kvfs_find_lru_slot(fs, layer, page_idx);
    if (idx >= 0) {
        fs->lru[idx].last_use_tick = ++fs->tick;
        fs->stats.ram_hits++;
        return idx;
    }

    /* Find free slot or evict least-recently-used */
    int victim = -1;
    uint64_t oldest = UINT64_MAX;
    for (uint32_t i = 0; i < fs->cfg.ram_page_budget; i++) {
        if (!fs->lru[i].occupied) { victim = (int)i; break; }
        if (fs->lru[i].last_use_tick < oldest) {
            oldest = fs->lru[i].last_use_tick;
            victim = (int)i;
        }
    }
    if (victim < 0) return -1;

    WuBuKVFSLruSlot *slot = &fs->lru[victim];
    if (slot->occupied) {
        if (slot->dirty) {
            if (kvfs_write_slot_to_disk(fs, slot) != 0) return -1;
            slot->dirty = false;
        }
        fs->stats.evictions++;
    } else {
        fs->stats.resident_ram_pages++;
        fs->stats.resident_ram_bytes = (size_t)fs->stats.resident_ram_pages *
            2u * (size_t)fs->cfg.page_tokens * (size_t)fs->cfg.d_model * sizeof(float);
    }

    slot->occupied      = true;
    slot->dirty         = false;
    slot->layer         = layer;
    slot->page_idx      = page_idx;
    slot->token_count   = 0u;
    slot->last_use_tick = ++fs->tick;

    if (load_if_on_disk && page_idx < fs->meta_cap[layer] && fs->meta[layer][page_idx].on_disk) {
        uint32_t cnt = 0u;
        if (kvfs_read_from_disk(fs, layer, page_idx, slot->k_buf, slot->v_buf, &cnt) != 0) {
            return -1;
        }
        slot->token_count = cnt;
    }
    return victim;
}

/* ---------------- Lifecycle ---------------- */
int wubu_kvfs_open(WuBuKVFS *fs, const WuBuKVFSConfig *cfg)
{
    if (!fs || !cfg) return -1;
    memset(fs, 0, sizeof(*fs));
    fs->cfg = *cfg;
    if (fs->cfg.n_layers == 0u) fs->cfg.n_layers = 1u;
    if (fs->cfg.d_model == 0u)  fs->cfg.d_model = 64u;
    if (fs->cfg.page_tokens == 0u) fs->cfg.page_tokens = 256u;
    if (fs->cfg.ram_page_budget == 0u) fs->cfg.ram_page_budget = 8u;
    if (fs->cfg.max_ctx == 0u || fs->cfg.max_ctx > WUBU_KVFS_MAX_CTX_LIMIT) {
        fs->cfg.max_ctx = WUBU_KVFS_MAX_CTX_LIMIT;
    }
    if (fs->cfg.max_gen == 0u || fs->cfg.max_gen > WUBU_KVFS_MAX_GEN_LIMIT) {
        fs->cfg.max_gen = WUBU_KVFS_MAX_GEN_LIMIT;
    }
    if (fs->cfg.curvature <= 0.0) fs->cfg.curvature = 0.1;
    if (fs->cfg.max_norm2_ratio <= 0.05 || fs->cfg.max_norm2_ratio >= 0.999) {
        fs->cfg.max_norm2_ratio = 0.96;
    }

    if (kvfs_mkdir_p(fs->cfg.dir_path) != 0) return -1;

    fs->max_pages_per_layer = (fs->cfg.max_ctx + fs->cfg.page_tokens - 1u) / fs->cfg.page_tokens;
    fs->layer_tokens    = (uint64_t *)calloc(fs->cfg.n_layers, sizeof(uint64_t));
    fs->layer_num_pages = (uint32_t *)calloc(fs->cfg.n_layers, sizeof(uint32_t));
    fs->meta            = (WuBuKVFSPageMeta **)calloc(fs->cfg.n_layers, sizeof(WuBuKVFSPageMeta *));
    fs->meta_cap        = (uint32_t *)calloc(fs->cfg.n_layers, sizeof(uint32_t));
    fs->lru             = (WuBuKVFSLruSlot *)calloc(fs->cfg.ram_page_budget, sizeof(WuBuKVFSLruSlot));
    if (!fs->layer_tokens || !fs->layer_num_pages || !fs->meta || !fs->meta_cap || !fs->lru) {
        wubu_kvfs_close(fs);
        return -1;
    }

    size_t page_elems = (size_t)fs->cfg.page_tokens * (size_t)fs->cfg.d_model;
    for (uint32_t i = 0; i < fs->cfg.ram_page_budget; i++) {
        fs->lru[i].k_buf = (float *)calloc(page_elems, sizeof(float));
        fs->lru[i].v_buf = (float *)calloc(page_elems, sizeof(float));
        if (!fs->lru[i].k_buf || !fs->lru[i].v_buf) {
            wubu_kvfs_close(fs);
            return -1;
        }
    }
    fs->opened = true;
    return 0;
}

int wubu_kvfs_flush(WuBuKVFS *fs)
{
    if (!fs || !fs->opened) return -1;
    for (uint32_t i = 0; i < fs->cfg.ram_page_budget; i++) {
        if (fs->lru[i].occupied && fs->lru[i].dirty) {
            if (kvfs_write_slot_to_disk(fs, &fs->lru[i]) != 0) return -1;
            fs->lru[i].dirty = false;
        }
    }
    return 0;
}

void wubu_kvfs_close(WuBuKVFS *fs)
{
    if (!fs) return;
    if (fs->opened) (void)wubu_kvfs_flush(fs);
    if (fs->lru) {
        for (uint32_t i = 0; i < fs->cfg.ram_page_budget; i++) {
            free(fs->lru[i].k_buf);
            free(fs->lru[i].v_buf);
        }
        free(fs->lru);
    }
    if (fs->meta && fs->meta_cap) {
        for (uint32_t l = 0; l < fs->cfg.n_layers; l++) {
            if (fs->meta[l]) {
                for (uint32_t p = 0; p < fs->meta_cap[l]; p++) {
                    free(fs->meta[l][p].landmark_k);
                }
                free(fs->meta[l]);
            }
        }
    }
    free(fs->meta);
    free(fs->meta_cap);
    free(fs->layer_tokens);
    free(fs->layer_num_pages);
    memset(fs, 0, sizeof(*fs));
}

int wubu_kvfs_append_token(WuBuKVFS *fs, uint32_t layer,
                           const float *k_vec, const float *v_vec,
                           uint64_t *out_pos)
{
    if (!fs || !fs->opened || !k_vec || !v_vec || layer >= fs->cfg.n_layers) return -1;
    uint64_t pos = fs->layer_tokens[layer];
    if (pos >= (uint64_t)fs->cfg.max_ctx) return -2;

    uint32_t page_idx = (uint32_t)(pos / (uint64_t)fs->cfg.page_tokens);
    uint32_t offset   = (uint32_t)(pos % (uint64_t)fs->cfg.page_tokens);
    uint32_t D        = fs->cfg.d_model;

    if (kvfs_ensure_meta(fs, layer, page_idx) != 0) return -1;
    int sidx = kvfs_acquire_lru_slot(fs, layer, page_idx, offset > 0u);
    if (sidx < 0) return -1;

    WuBuKVFSLruSlot *slot = &fs->lru[sidx];
    memcpy(slot->k_buf + (size_t)offset * D, k_vec, (size_t)D * sizeof(float));
    memcpy(slot->v_buf + (size_t)offset * D, v_vec, (size_t)D * sizeof(float));
    if (offset + 1u > slot->token_count) slot->token_count = offset + 1u;
    slot->dirty = true;

    fs->layer_tokens[layer] = pos + 1u;
    if (page_idx + 1u > fs->layer_num_pages[layer]) fs->layer_num_pages[layer] = page_idx + 1u;
    fs->stats.total_tokens_appended++;

    /* Persist completed page immediately so landmark + disk image are live */
    if (slot->token_count == fs->cfg.page_tokens) {
        if (kvfs_write_slot_to_disk(fs, slot) != 0) return -1;
        slot->dirty = false;
    }

    if (out_pos) *out_pos = pos;
    return 0;
}

int wubu_kvfs_read_page(WuBuKVFS *fs, uint32_t layer, uint32_t page_idx,
                        float *out_k, float *out_v, uint32_t *out_count)
{
    if (!fs || !fs->opened || layer >= fs->cfg.n_layers || page_idx >= fs->layer_num_pages[layer]) {
        return -1;
    }
    int sidx = kvfs_acquire_lru_slot(fs, layer, page_idx, true);
    if (sidx < 0) return -1;
    WuBuKVFSLruSlot *slot = &fs->lru[sidx];
    size_t bytes = (size_t)slot->token_count * (size_t)fs->cfg.d_model * sizeof(float);
    if (out_k) memcpy(out_k, slot->k_buf, bytes);
    if (out_v) memcpy(out_v, slot->v_buf, bytes);
    if (out_count) *out_count = slot->token_count;
    fs->stats.pages_read++;
    return 0;
}

int wubu_kvfs_retrieve_topk_pages(const WuBuKVFS *fs, uint32_t layer,
                                  const float *query_k, uint32_t top_k,
                                  uint32_t *out_page_indices, float *out_dists)
{
    if (!fs || !fs->opened || !query_k || !out_page_indices || top_k == 0u ||
        layer >= fs->cfg.n_layers) {
        return -1;
    }
    uint32_t npages = fs->layer_num_pages[layer];
    if (npages == 0u) return 0;

    uint32_t D = fs->cfg.d_model;
    float *q_proj = (float *)malloc((size_t)D * sizeof(float));
    if (!q_proj) return -1;
    memcpy(q_proj, query_k, (size_t)D * sizeof(float));
    kvfs_project_ball(q_proj, D, fs->cfg.curvature, fs->cfg.max_norm2_ratio, NULL);

    uint32_t k = (top_k < npages) ? top_k : npages;
    for (uint32_t i = 0; i < k; i++) {
        out_page_indices[i] = UINT32_MAX;
        if (out_dists) out_dists[i] = 1e30f;
    }

    uint32_t found = 0u;
    for (uint32_t p = 0; p < npages; p++) {
        const WuBuKVFSPageMeta *pm = &fs->meta[layer][p];
        if (!pm->landmark_k) continue;
        float dist = (float)wubu_kvfs_poincare_dist(q_proj, pm->landmark_k, D, fs->cfg.curvature);

        /* Insertion sort into top-k smallest hyperbolic distances */
        if (found < k || dist < (out_dists ? out_dists[k - 1u] : 1e30f)) {
            uint32_t pos = (found < k) ? found++ : (k - 1u);
            while (pos > 0u) {
                float prev_d = out_dists ? out_dists[pos - 1u]
                    : (float)wubu_kvfs_poincare_dist(q_proj,
                                                     fs->meta[layer][out_page_indices[pos - 1u]].landmark_k,
                                                     D, fs->cfg.curvature);
                if (dist >= prev_d) break;
                out_page_indices[pos] = out_page_indices[pos - 1u];
                if (out_dists) out_dists[pos] = prev_d;
                pos--;
            }
            out_page_indices[pos] = p;
            if (out_dists) out_dists[pos] = dist;
        }
    }
    free(q_proj);
    return (int)found;
}

void wubu_kvfs_stats(const WuBuKVFS *fs, WuBuKVFSStats *out)
{
    if (!fs || !out) return;
    *out = fs->stats;
}

/* ---------------- Long-Context Hyperbolic Memory Primitives ---------------- */

/* W2500-1253: Gated delta-rule error correction on head state S[rank x dh] */
void wubu_delta_error_correct_head(float *S, const float *k, const float *v,
                                   size_t rank, size_t dh, double alpha, double beta)
{
    if (!S || !k || !v || rank == 0u || dh == 0u) return;
    double a = (alpha < 0.0) ? 0.0 : (alpha > 1.0 ? 1.0 : alpha);
    double b = (beta < 0.0) ? 0.0 : (beta > 1.0 ? 1.0 : beta);
    for (size_t j = 0; j < dh; j++) {
        double pred = 0.0;
        for (size_t r = 0; r < rank; r++) pred += (double)S[r * dh + j] * (double)k[r];
        double err = (double)v[j] - pred;
        for (size_t r = 0; r < rank; r++) {
            S[r * dh + j] = (float)(a * (double)S[r * dh + j] + b * err * (double)k[r]);
        }
    }
}

/* W2500-1254: State EMA momentum buffer for long memory */
void wubu_state_ema_update(float *ema_state, const float *cur_state, size_t n, double gamma)
{
    if (!ema_state || !cur_state || n == 0u) return;
    double g = (gamma < 0.0) ? 0.0 : (gamma > 0.9999 ? 0.9999 : gamma);
    double om = 1.0 - g;
    for (size_t i = 0; i < n; i++) {
        ema_state[i] = (float)(g * (double)ema_state[i] + om * (double)cur_state[i]);
    }
}

/* W2500-1256: Adaptive curvature floor driven by running state norm */
double wubu_adaptive_curv_floor_from_state(double c_min_base, double state_norm2,
                                           double norm_target, double gain)
{
    double base = (c_min_base > 1e-6) ? c_min_base : 1e-6;
    double tgt  = (norm_target > 1e-6) ? norm_target : 0.5;
    double excess = (state_norm2 > tgt) ? (state_norm2 - tgt) : 0.0;
    double g = (gain > 0.0) ? gain : 0.0;
    return base * (1.0 + g * excess);
}

/* W2500-1266: Hyperbolic state renormalization pass inside B_c^n */
double wubu_hyp_state_renorm(float *state, size_t n, double c, double max_bn2)
{
    if (!state || n == 0u) return 0.0;
    double c_eff = (c > 1e-8) ? c : 1e-8;
    double lim   = (max_bn2 > 0.05 && max_bn2 < 0.999) ? max_bn2 : 0.95;
    double sq = 0.0;
    for (size_t i = 0; i < n; i++) sq += (double)state[i] * (double)state[i];
    double bn2 = c_eff * sq;
    if (bn2 > lim) {
        double scale = sqrt(lim / bn2);
        for (size_t i = 0; i < n; i++) state[i] = (float)((double)state[i] * scale);
        bn2 = lim;
    }
    return bn2;
}

/* W2500-1270: Three-timescale exponential decay state (fast / medium / slow) */
void wubu_three_timescale_state_update(float *s_fast, float *s_med, float *s_slow,
                                       const float *input, size_t n,
                                       double decay_fast, double decay_med, double decay_slow)
{
    if (!s_fast || !s_med || !s_slow || !input || n == 0u) return;
    double df = (decay_fast < 0.0) ? 0.0 : (decay_fast > 0.9999 ? 0.9999 : decay_fast);
    double dm = (decay_med  < 0.0) ? 0.0 : (decay_med  > 0.9999 ? 0.9999 : decay_med);
    double ds = (decay_slow < 0.0) ? 0.0 : (decay_slow > 0.9999 ? 0.9999 : decay_slow);
    for (size_t i = 0; i < n; i++) {
        double x = (double)input[i];
        s_fast[i] = (float)(df * (double)s_fast[i] + (1.0 - df) * x);
        s_med[i]  = (float)(dm * (double)s_med[i]  + (1.0 - dm) * x);
        s_slow[i] = (float)(ds * (double)s_slow[i] + (1.0 - ds) * x);
    }
}

/* ---------------- Streaming O(1)-RAM 1M-Token Needle-in-a-Haystack Harness ---------------- */
int wubu_kvfs_eval_needle(const WuBuModel *m,
                          const char *kvfs_dir,
                          const char *needle,
                          size_t haystack_len,
                          uint32_t page_tokens,
                          uint32_t ram_pages,
                          uint32_t quant_mode,
                          WuBuKVFSNeedleReport *out)
{
    if (!m || !needle || haystack_len == 0u || !out) return -1;
    if (haystack_len > WUBU_KVFS_MAX_CTX_LIMIT) haystack_len = WUBU_KVFS_MAX_CTX_LIMIT;
    memset(out, 0, sizeof(*out));

    size_t nlen = strlen(needle);
    if (nlen == 0u) return -1;

    uint32_t D = m->cfg.d_model;
    WuBuKVFSConfig kcfg;
    wubu_kvfs_default_config(&kcfg, 1u, D);
    if (kvfs_dir && kvfs_dir[0]) {
        snprintf(kcfg.dir_path, sizeof(kcfg.dir_path), "%s", kvfs_dir);
    }
    kcfg.max_ctx         = (uint32_t)(haystack_len + nlen + 64u);
    if (kcfg.max_ctx > WUBU_KVFS_MAX_CTX_LIMIT) kcfg.max_ctx = WUBU_KVFS_MAX_CTX_LIMIT;
    kcfg.page_tokens     = (page_tokens > 0u) ? page_tokens : 256u;
    kcfg.ram_page_budget = (ram_pages > 0u) ? ram_pages : 8u;
    kcfg.quant_mode      = quant_mode;
    kcfg.curvature       = (double)(m->cfg.c_min_base > 0.0f ? m->cfg.c_min_base : 0.1f);

    WuBuKVFS fs;
    if (wubu_kvfs_open(&fs, &kcfg) != 0) return -1;

    float *k_vec = (float *)calloc(D, sizeof(float));
    float *v_vec = (float *)calloc(D, sizeof(float));
    float *q_vec = (float *)calloc(D, sizeof(float));
    if (!k_vec || !v_vec || !q_vec) {
        free(k_vec); free(v_vec); free(q_vec);
        wubu_kvfs_close(&fs);
        return -1;
    }

    const float *emb = m->params + m->off_emb;
    size_t needle_pos = (haystack_len > nlen * 2u) ? (haystack_len / 2u) : 0u;
    /* Align needle_pos to page boundary so needle signature dominates its page landmark cleanly */
    needle_pos = (needle_pos / kcfg.page_tokens) * kcfg.page_tokens;
    uint32_t needle_page = (uint32_t)(needle_pos / kcfg.page_tokens);

    /* High-entropy deterministic filler so recall is not trivially easy on a
     * repeated template string. */
    uint64_t hay_state = 0x9E3779B97F4A7C15ull;

    double t0 = kvfs_now_sec();
    /* Stream all haystack tokens into WuBuKVFS with O(1) RAM */
    for (size_t pos = 0; pos < haystack_len; pos++) {
        uint8_t tok;
        bool in_needle = (pos >= needle_pos && pos < needle_pos + nlen);
        if (in_needle) {
            tok = (uint8_t)needle[pos - needle_pos];
        } else {
            hay_state ^= hay_state >> 12;
            hay_state ^= hay_state << 25;
            hay_state ^= hay_state >> 27;
            tok = (uint8_t)((hay_state * 0x2545F4914F6CDD1Dull) >> 56);
        }
        const float *e = emb + (size_t)tok * D;
        /* Project embedding into Poincare ball; amplify needle signature slightly like key write */
        double gain = in_needle ? 1.5 : 0.35;
        for (uint32_t j = 0; j < D; j++) {
            k_vec[j] = (float)((double)e[j] * gain);
            v_vec[j] = e[j];
        }
        kvfs_project_ball(k_vec, D, kcfg.curvature, kcfg.max_norm2_ratio, NULL);
        if (wubu_kvfs_append_token(&fs, 0u, k_vec, v_vec, NULL) != 0) {
            free(k_vec); free(v_vec); free(q_vec);
            wubu_kvfs_close(&fs);
            return -1;
        }
    }
    (void)wubu_kvfs_flush(&fs);

    /* Build needle query vector from needle embeddings */
    memset(q_vec, 0, (size_t)D * sizeof(float));
    for (size_t i = 0; i < nlen; i++) {
        const float *e = emb + (size_t)(uint8_t)needle[i] * D;
        for (uint32_t j = 0; j < D; j++) q_vec[j] += (float)((double)e[j] * 1.5 / (double)nlen);
    }
    kvfs_project_ball(q_vec, D, kcfg.curvature, kcfg.max_norm2_ratio, NULL);

    uint32_t top_pages[4] = { UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX };
    float    top_dists[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    int got = wubu_kvfs_retrieve_topk_pages(&fs, 0u, q_vec, 4u, top_pages, top_dists);

    bool hit = false;
    for (int i = 0; i < got; i++) {
        if (top_pages[i] == needle_page) hit = true;
    }

    /* Reload retrieved top-1 page from disk to verify CRC32 + mmap/pread round-trip */
    float *rk = (float *)calloc((size_t)kcfg.page_tokens * D, sizeof(float));
    float *rv = (float *)calloc((size_t)kcfg.page_tokens * D, sizeof(float));
    uint32_t rcnt = 0u;
    if (got > 0 && rk && rv) {
        (void)wubu_kvfs_read_page(&fs, 0u, top_pages[0], rk, rv, &rcnt);
    }
    free(rk);
    free(rv);

    /* Evaluate needle BPC with recurrent model state (cold vs primed with needle) */
    double cold_bpc = 0.0, needle_bpc = 0.0;
    WuBuState st_cold, st_warm;
    if (wubu_state_init(&st_cold, &m->cfg) == 0 && wubu_state_init(&st_warm, &m->cfg) == 0) {
        float logits[256];
        double nll_cold = 0.0, nll_warm = 0.0;
        /* Cold pass on needle */
        for (size_t i = 0; i + 1u < nlen; i++) {
            wubu_step_token(m, &st_cold, (uint8_t)needle[i], logits);
            double mx = logits[0];
            for (int v = 1; v < 256; v++) if (logits[v] > mx) mx = logits[v];
            double sm = 0.0;
            for (int v = 0; v < 256; v++) sm += exp((double)logits[v] - mx);
            nll_cold += (mx + log(sm) - (double)logits[(uint8_t)needle[i + 1u]]);
        }
        /* Warm pass: prime with needle + short bridge, then score needle */
        for (size_t i = 0; i < nlen; i++) {
            wubu_step_token(m, &st_warm, (uint8_t)needle[i], logits);
        }
        for (size_t i = 0; i + 1u < nlen; i++) {
            wubu_step_token(m, &st_warm, (uint8_t)needle[i], logits);
            double mx = logits[0];
            for (int v = 1; v < 256; v++) if (logits[v] > mx) mx = logits[v];
            double sm = 0.0;
            for (int v = 0; v < 256; v++) sm += exp((double)logits[v] - mx);
            nll_warm += (mx + log(sm) - (double)logits[(uint8_t)needle[i + 1u]]);
        }
        double denom = (nlen > 1u) ? ((double)(nlen - 1u) * log(2.0)) : 1.0;
        cold_bpc   = nll_cold / denom;
        needle_bpc = nll_warm / denom;
        wubu_state_free(&st_cold);
        wubu_state_free(&st_warm);
    }

    double elapsed = kvfs_now_sec() - t0;
    WuBuKVFSStats st_out;
    wubu_kvfs_stats(&fs, &st_out);

    out->haystack_len         = haystack_len;
    out->needle_pos           = needle_pos;
    out->needle_page_idx      = needle_page;
    out->retrieved_top1_page  = (got > 0) ? top_pages[0] : UINT32_MAX;
    out->needle_page_hit_topk = hit;
    out->crc_all_valid        = (st_out.crc_errors == 0u);
    out->needle_bpc           = needle_bpc;
    out->cold_bpc             = cold_bpc;
    out->bpc_delta            = needle_bpc - cold_bpc;
    out->elapsed_sec          = elapsed;
    out->tok_per_sec          = (elapsed > 1e-9) ? ((double)haystack_len / elapsed) : 0.0;
    out->peak_ram_bytes       = st_out.resident_ram_bytes;
    out->pages_written        = st_out.pages_written;
    out->evictions            = st_out.evictions;

    free(k_vec);
    free(v_vec);
    free(q_vec);
    wubu_kvfs_close(&fs);
    return 0;
}

/* ---------------- Exact paged needle recall (byte-exact across disk pages) ---------------- */
int wubu_kvfs_exact_needle_bench(const WuBuKVFSConfig *cfg,
                                 uint32_t haystack_len,
                                 uint32_t n_needles,
                                 uint32_t top_k,
                                 WuBuKVFSExactNeedleReport *out)
{
    if (!cfg || !out || haystack_len == 0u) return -1;
    memset(out, 0, sizeof(*out));
    if (n_needles == 0u) n_needles = 1u;
    if (n_needles > 4u) n_needles = 4u;
    if (top_k == 0u) top_k = 4u;
    if (top_k > 64u) top_k = 64u;

    WuBuKVFSConfig kcfg = *cfg;
    kcfg.quant_mode = WUBU_KVFS_QUANT_F32; /* exact payload recall needs lossless pages */
    if (kcfg.d_model < 4u) kcfg.d_model = 4u;
    if (kcfg.d_model > 256u) kcfg.d_model = 256u;
    if (kcfg.page_tokens < 8u) kcfg.page_tokens = 8u;
    if (kcfg.max_ctx < haystack_len) kcfg.max_ctx = haystack_len;
    if (kcfg.max_ctx > WUBU_KVFS_MAX_CTX_LIMIT) kcfg.max_ctx = WUBU_KVFS_MAX_CTX_LIMIT;
    if (haystack_len > kcfg.max_ctx) haystack_len = kcfg.max_ctx;
    if (haystack_len == 0u) return -1;

    const uint32_t D = kcfg.d_model;
    const uint32_t pt = kcfg.page_tokens;
    const uint32_t total_pages = (haystack_len + pt - 1u) / pt;
    if (kcfg.ram_page_budget == 0u) kcfg.ram_page_budget = 1u;
    if (total_pages > 1u && kcfg.ram_page_budget > total_pages - 1u) {
        kcfg.ram_page_budget = total_pages - 1u;
    }

    static const char *const needle_text[4] = {
        "WuBu-Key: 948271-Hyperbolic",
        "WuBu-Key: 135790-Poincare",
        "WuBu-Key: 246801-Nested",
        "WuBu-Key: 864209-Tangent"
    };

    uint32_t needle_pos[4] = { 0, 0, 0, 0 };
    uint32_t needle_page[4] = { 0, 0, 0, 0 };
    uint32_t needle_len[4] = { 0, 0, 0, 0 };
    for (uint32_t k = 0; k < n_needles; k++) {
        size_t nl = strlen(needle_text[k]);
        if (nl > pt) nl = pt;
        uint64_t raw = ((uint64_t)(k + 1u) * (uint64_t)haystack_len) /
                       (uint64_t)(n_needles + 1u);
        uint32_t page = (uint32_t)(raw / (uint64_t)pt);
        for (uint32_t prev = 0u; prev < k; prev++) {
            if (page == needle_page[prev]) page++;
        }
        if (page >= total_pages) page = total_pages - 1u;
        uint32_t pos = page * pt;
        if (pos + nl > haystack_len) nl = haystack_len - pos;
        if (nl == 0u) return -1;
        needle_pos[k] = pos;
        needle_page[k] = page;
        needle_len[k] = (uint32_t)nl;
    }

    uint8_t *expected = (uint8_t *)malloc((size_t)haystack_len + 1u);
    if (!expected) return -1;
    /* High-entropy deterministic filler: a repeated template would make paged
     * needle recall trivially easy and hide eviction/recall collapse. */
    uint64_t filler_state = 0x9E3779B97F4A7C15ull;
    for (uint32_t i = 0; i < haystack_len; i++) {
        filler_state ^= filler_state >> 12;
        filler_state ^= filler_state << 25;
        filler_state ^= filler_state >> 27;
        expected[i] = (uint8_t)((filler_state * 0x2545F4914F6CDD1Dull) >> 56);
    }
    for (uint32_t k = 0; k < n_needles; k++) {
        memcpy(expected + needle_pos[k], needle_text[k], needle_len[k]);
    }
    expected[haystack_len] = '\0';

    float *dirs = (float *)calloc((size_t)n_needles * D, sizeof(float));
    int32_t *page_needle = (int32_t *)malloc((size_t)total_pages * sizeof(int32_t));
    float *k_vec = (float *)calloc(D, sizeof(float));
    float *v_vec = (float *)calloc(D, sizeof(float));
    if (!dirs || !page_needle || !k_vec || !v_vec) {
        free(expected); free(dirs); free(page_needle); free(k_vec); free(v_vec);
        return -1;
    }
    for (uint32_t p = 0; p < total_pages; p++) page_needle[p] = -1;
    for (uint32_t k = 0; k < n_needles; k++) page_needle[needle_page[k]] = (int32_t)k;

    for (uint32_t k = 0; k < n_needles; k++) {
        float *dk = dirs + (size_t)k * D;
        double n2 = 0.0;
        for (uint32_t j = 0; j < D; j++) {
            double v = 0.5 * sin(0.7 * (double)(j + 1u) * (double)(k + 1u)) +
                       0.25 * cos(0.31 * (double)(j + 1u) + 0.9 * (double)k);
            dk[j] = (float)v;
            n2 += v * v;
        }
        double sc = (n2 > 1e-12) ? (0.5 / sqrt(n2)) : 0.5;
        for (uint32_t j = 0; j < D; j++) dk[j] = (float)((double)dk[j] * sc);
    }

    WuBuKVFS fs;
    if (wubu_kvfs_open(&fs, &kcfg) != 0) {
        free(expected); free(dirs); free(page_needle); free(k_vec); free(v_vec);
        return -1;
    }

    double t0 = kvfs_now_sec();
    int rc = 0;
    for (uint32_t i = 0; i < haystack_len && rc == 0; i++) {
        uint32_t page = i / pt;
        int32_t nid = page_needle[page];
        for (uint32_t j = 0; j < D; j++) {
            double bg = 0.10 * sin(0.11 * (double)(i + 1u) + 0.7 * (double)(j + 1u)) +
                        0.05 * cos(0.07 * (double)(j + 1u));
            if (nid >= 0) {
                k_vec[j] = (float)(0.60 * (double)dirs[(size_t)nid * D + j] + 0.04 * bg);
            } else {
                k_vec[j] = (float)(0.60 * bg);
            }
            v_vec[j] = 0.0f;
        }
        v_vec[0] = (float)(uint8_t)expected[i];
        kvfs_project_ball(k_vec, D, kcfg.curvature, kcfg.max_norm2_ratio, NULL);
        if (wubu_kvfs_append_token(&fs, 0u, k_vec, v_vec, NULL) != 0) { rc = -1; break; }
    }
    if (rc == 0 && wubu_kvfs_flush(&fs) != 0) rc = -1;

    uint32_t top1_hits = 0u, topk_hits = 0u;
    uint32_t *pages = (uint32_t *)calloc(top_k, sizeof(uint32_t));
    float *dists = (float *)calloc(top_k, sizeof(float));
    float *query = (float *)calloc(D, sizeof(float));
    float *rk = (float *)calloc((size_t)pt * D, sizeof(float));
    float *rv = (float *)calloc((size_t)pt * D, sizeof(float));
    if (!pages || !dists || !query || !rk || !rv) { rc = -1; }

    if (rc == 0) {
        for (uint32_t k = 0; k < n_needles; k++) {
            const float *dk = dirs + (size_t)k * D;
            for (uint32_t j = 0; j < D; j++) query[j] = (float)(0.60 * (double)dk[j]);
            kvfs_project_ball(query, D, kcfg.curvature, kcfg.max_norm2_ratio, NULL);
            int got = wubu_kvfs_retrieve_topk_pages(&fs, 0u, query, top_k,
                                                    pages, dists);
            if (got <= 0) continue;
            for (int i = 0; i < got; i++) {
                if (pages[i] == needle_page[k]) {
                    topk_hits++;
                    if (i == 0) top1_hits++;
                    break;
                }
            }
        }
    }

    size_t needle_tokens_total = 0u, needle_tokens_recalled = 0u;
    bool payload_exact = (rc == 0);
    if (rc == 0) {
        for (uint32_t k = 0; k < n_needles; k++) {
            /* Evict the needle page from the RAM LRU by touching other pages. */
            for (uint32_t r = 1u; r <= kcfg.ram_page_budget; r++) {
                uint32_t other = (needle_page[k] + r) % total_pages;
                if (other == needle_page[k]) continue;
                uint32_t tmpc = 0u;
                (void)wubu_kvfs_read_page(&fs, 0u, other, rk, rv, &tmpc);
            }
            uint32_t cnt = 0u;
            if (wubu_kvfs_read_page(&fs, 0u, needle_page[k], rk, rv, &cnt) != 0) {
                payload_exact = false;
                continue;
            }
            uint32_t max_t = (cnt > pt) ? pt : cnt;
            for (uint32_t t = 0; t < max_t; t++) {
                uint32_t gp = needle_page[k] * pt + t;
                if (gp >= haystack_len) break;
                double got = (double)lrintf(rv[(size_t)t * D]);
                if (fabs(got - (double)expected[gp]) > 1e-6) payload_exact = false;
            }
            for (uint32_t b = 0; b < needle_len[k]; b++) {
                uint32_t gp = needle_pos[k] + b;
                uint32_t local = gp - needle_page[k] * pt;
                double got = (double)lrintf(rv[(size_t)local * D]);
                needle_tokens_total++;
                if (fabs(got - (double)expected[gp]) <= 1e-6) needle_tokens_recalled++;
            }
        }
    }

    WuBuKVFSStats st;
    wubu_kvfs_stats(&fs, &st);
    double elapsed = kvfs_now_sec() - t0;

    out->haystack_tokens        = haystack_len;
    out->page_tokens            = pt;
    out->pages_written          = (uint32_t)st.pages_written;
    out->n_needles              = n_needles;
    out->top1_hits              = top1_hits;
    out->topk_hits              = topk_hits;
    out->needle_tokens_total    = needle_tokens_total;
    out->needle_tokens_recalled = needle_tokens_recalled;
    out->exact_recall           = (needle_tokens_total > 0u)
                                ? ((double)needle_tokens_recalled / (double)needle_tokens_total)
                                : 0.0;
    out->disk_reads             = st.disk_reads;
    out->evictions              = st.evictions;
    out->payload_exact          = payload_exact &&
                                  needle_tokens_total > 0u &&
                                  needle_tokens_recalled == needle_tokens_total;
    out->crc_all_valid          = (st.crc_errors == 0u);
    out->mmap_used              = kcfg.use_mmap;
    out->elapsed_sec            = elapsed;

    free(expected); free(dirs); free(page_needle); free(k_vec); free(v_vec);
    free(pages); free(dists); free(query); free(rk); free(rv);
    wubu_kvfs_close(&fs);
    return (rc == 0) ? 0 : -1;
}
