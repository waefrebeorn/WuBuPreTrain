/* OMNI-021: WuBuZephyr zero-dependency PNG RGB8 reader/writer (pure C11).
 *
 * Implements the PNG datastream subset used by Omni WuBu for viewable RGB
 * bitmaps and decodable Zephyr posters:
 *   - PNG signature + critical chunk ordering (IHDR, IDAT, IEND)
 *   - 8-bit truecolour RGB (colour type 2), non-interlaced
 *   - RFC 1950 zlib wrapper and RFC 1951 DEFLATE (stored/fixed/dynamic decode,
 *     LZ77 + fixed Huffman encode)
 *   - adaptive scanline filters (None/Sub/Up/Average/Paeth)
 *   - exact IEEE CRC-32 per chunk and Adler-32 for the zlib stream
 */
#include "wubu_vision.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

#define WUBU_PNG_MAX_PIXELS  (1u << 26)  /* 67M pixels guard             */
#define WUBU_PNG_MAX_DIM     (1u << 16)
#define WUBU_DEFLATE_WINDOW  32768u
#define WUBU_DEFLATE_MAX_LEN 258u
#define WUBU_HASH_BITS       15
#define WUBU_HASH_SIZE       (1u << WUBU_HASH_BITS)
#define WUBU_HUFF_MAX_BITS   15

static uint32_t wubu_crc32_update(uint32_t crc, const uint8_t *data, size_t n)
{
    uint32_t c = ~crc;
    for (size_t i = 0u; i < n; i++) {
        c ^= (uint32_t)data[i];
        for (int k = 0; k < 8; k++) {
            c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
        }
    }
    return ~c;
}

static uint32_t wubu_adler32(const uint8_t *data, size_t n)
{
    uint32_t a = 1u, b = 0u;
    for (size_t i = 0u; i < n; i++) {
        a += (uint32_t)data[i];
        if (a >= 65521u) a -= 65521u;
        b += a;
        if (b >= 65521u) b -= 65521u;
    }
    return (b << 16) | a;
}

static uint32_t wubu_get_be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static void wubu_put_be32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)((v >> 24) & 0xFFu);
    p[1] = (uint8_t)((v >> 16) & 0xFFu);
    p[2] = (uint8_t)((v >> 8) & 0xFFu);
    p[3] = (uint8_t)(v & 0xFFu);
}

/* ---------------- DEFLATE bit writer + fixed-Huffman LZ77 ---------------- */

typedef struct {
    uint8_t *buf;
    size_t cap;
    size_t pos;
    uint32_t bits;
    int nbits;
    int overflow;
} WubuBitWriter;

static void wubu_bw_put_bit(WubuBitWriter *bw, unsigned bit)
{
    if (bw->overflow) return;
    bw->bits |= (uint32_t)(bit & 1u) << bw->nbits;
    bw->nbits++;
    if (bw->nbits == 8) {
        if (bw->pos >= bw->cap) {
            bw->overflow = 1;
            return;
        }
        bw->buf[bw->pos++] = (uint8_t)bw->bits;
        bw->bits = 0u;
        bw->nbits = 0;
    }
}

static void wubu_bw_put_bits(WubuBitWriter *bw, uint32_t value, int n)
{
    for (int i = 0; i < n; i++) wubu_bw_put_bit(bw, (value >> i) & 1u);
}

static void wubu_bw_put_huff(WubuBitWriter *bw, uint32_t code, int n)
{
    for (int i = n - 1; i >= 0; i--) wubu_bw_put_bit(bw, (code >> i) & 1u);
}

static void wubu_bw_flush(WubuBitWriter *bw)
{
    if (bw->overflow) return;
    if (bw->nbits > 0) {
        if (bw->pos >= bw->cap) {
            bw->overflow = 1;
            return;
        }
        bw->buf[bw->pos++] = (uint8_t)bw->bits;
        bw->bits = 0u;
        bw->nbits = 0;
    }
}

static void wubu_bw_fixed_lit(WubuBitWriter *bw, int sym)
{
    if (sym <= 143) {
        wubu_bw_put_huff(bw, 0x30u + (uint32_t)sym, 8);
    } else if (sym <= 255) {
        wubu_bw_put_huff(bw, 0x190u + (uint32_t)(sym - 144), 9);
    } else if (sym <= 279) {
        wubu_bw_put_huff(bw, (uint32_t)(sym - 256), 7);
    } else {
        wubu_bw_put_huff(bw, 0xC0u + (uint32_t)(sym - 280), 8);
    }
}

static const uint16_t wubu_len_base[29] = {
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
};
static const uint8_t wubu_len_extra[29] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
};
static const uint16_t wubu_dist_base[30] = {
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193,
    12289, 16385, 24577
};
static const uint8_t wubu_dist_extra[30] = {
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
    7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
};

static void wubu_emit_match(WubuBitWriter *bw, uint32_t length, uint32_t dist)
{
    int li = 28;
    while (li > 0 && wubu_len_base[li] > length) li--;
    wubu_bw_fixed_lit(bw, 257 + li);
    wubu_bw_put_bits(bw, length - wubu_len_base[li], wubu_len_extra[li]);

    int di = 29;
    while (di > 0 && wubu_dist_base[di] > dist) di--;
    wubu_bw_put_huff(bw, (uint32_t)di, 5);
    wubu_bw_put_bits(bw, dist - wubu_dist_base[di], wubu_dist_extra[di]);
}

static uint32_t wubu_hash3(const uint8_t *p)
{
    return (((uint32_t)p[0] << 10) ^ ((uint32_t)p[1] << 5) ^ (uint32_t)p[2]) &
           (WUBU_HASH_SIZE - 1u);
}

/* Returns 0 on success and updates *out_len to the DEFLATE byte count. */
static int wubu_deflate_fixed_encode(const uint8_t *src, size_t n,
                                     uint8_t *out, size_t out_cap,
                                     size_t *out_len)
{
    int32_t *head = (int32_t *)malloc(WUBU_HASH_SIZE * sizeof(int32_t));
    int32_t *prev = (int32_t *)malloc(WUBU_DEFLATE_WINDOW * sizeof(int32_t));
    if (!head || !prev) {
        free(head);
        free(prev);
        return -1;
    }
    for (size_t i = 0u; i < WUBU_HASH_SIZE; i++) head[i] = -1;
    for (size_t i = 0u; i < WUBU_DEFLATE_WINDOW; i++) prev[i] = -1;

    WubuBitWriter bw;
    bw.buf = out;
    bw.cap = out_cap;
    bw.pos = 0u;
    bw.bits = 0u;
    bw.nbits = 0;
    bw.overflow = 0;

    wubu_bw_put_bit(&bw, 1u); /* BFINAL = 1 */
    wubu_bw_put_bits(&bw, 1u, 2); /* BTYPE = 01 fixed Huffman */

    size_t pos = 0u;
    while (pos < n) {
        uint32_t best_len = 0u, best_dist = 0u;
        if (pos + 2u < n) {
            uint32_t h = wubu_hash3(src + pos);
            int32_t cur = head[h];
            int chain = 0;
            while (cur >= 0 && chain < 64) {
                size_t d = pos - (size_t)cur;
                if (d == 0u || d > WUBU_DEFLATE_WINDOW) break;
                size_t maxl = n - pos;
                if (maxl > WUBU_DEFLATE_MAX_LEN) maxl = WUBU_DEFLATE_MAX_LEN;
                size_t l = 0u;
                while (l < maxl && src[(size_t)cur + l] == src[pos + l]) l++;
                if (l > best_len) {
                    best_len = (uint32_t)l;
                    best_dist = (uint32_t)d;
                    if (best_len >= WUBU_DEFLATE_MAX_LEN) break;
                }
                int32_t next = prev[(size_t)cur & (WUBU_DEFLATE_WINDOW - 1u)];
                if (next >= cur) break;
                cur = next;
                chain++;
            }
            prev[pos & (WUBU_DEFLATE_WINDOW - 1u)] = head[h];
            head[h] = (int32_t)pos;
        }
        if (best_len >= 3u) {
            wubu_emit_match(&bw, best_len, best_dist);
            for (uint32_t k = 1u; k < best_len; k++) {
                size_t p = pos + k;
                if (p + 2u < n) {
                    uint32_t h = wubu_hash3(src + p);
                    prev[p & (WUBU_DEFLATE_WINDOW - 1u)] = head[h];
                    head[h] = (int32_t)p;
                }
            }
            pos += best_len;
        } else {
            wubu_bw_fixed_lit(&bw, (int)src[pos]);
            pos++;
        }
        if (bw.overflow) break;
    }
    if (!bw.overflow) wubu_bw_fixed_lit(&bw, 256); /* end of block */
    wubu_bw_flush(&bw);
    free(head);
    free(prev);
    if (bw.overflow) return -1;
    *out_len = bw.pos;
    return 0;
}

/* ---------------- PNG RGB8 encoder ---------------- */

size_t wubu_zephyr_png_rgb8_cap(uint32_t H, uint32_t W)
{
    if (H == 0u || W == 0u || H > WUBU_PNG_MAX_DIM || W > WUBU_PNG_MAX_DIM) return 0u;
    if ((uint64_t)H * (uint64_t)W > (uint64_t)WUBU_PNG_MAX_PIXELS) return 0u;
    uint64_t stride = (uint64_t)W * 3u + 1u;
    uint64_t raw = stride * H;
    /* Worst case: 9 bits per literal + block overhead, plus PNG framing. */
    uint64_t defl = raw + raw / 8u + 1024u;
    uint64_t total = 8u + 25u + 12u + (defl + 8u) + 12u;
    if (total > (uint64_t)SIZE_MAX) return 0u;
    return (size_t)total;
}

static int wubu_paeth_predictor(int a, int b, int c)
{
    int p = a + b - c;
    int pa = p > a ? p - a : a - p;
    int pb = p > b ? p - b : b - p;
    int pc = p > c ? p - c : c - p;
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

static int wubu_filter_abs(int v)
{
    int b = v & 0xFF;
    return b < 128 ? b : 256 - b;
}

int wubu_zephyr_png_encode_rgb8(const uint8_t *rgb, uint32_t H, uint32_t W,
                                uint8_t *out, size_t out_cap, size_t *out_len)
{
    if (!rgb || !out || H == 0u || W == 0u) return -1;
    if (H > WUBU_PNG_MAX_DIM || W > WUBU_PNG_MAX_DIM) return -1;
    if ((uint64_t)H * (uint64_t)W > (uint64_t)WUBU_PNG_MAX_PIXELS) return -1;

    size_t stride = (size_t)W * 3u;
    size_t row_len = stride + 1u;
    size_t raw_len = row_len * (size_t)H;
    uint8_t *raw = (uint8_t *)malloc(raw_len);
    if (!raw) return -1;

    uint8_t *cand = (uint8_t *)malloc(5u * stride);
    if (!cand) {
        free(raw);
        return -1;
    }

    for (uint32_t y = 0u; y < H; y++) {
        const uint8_t *cur = rgb + (size_t)y * stride;
        const uint8_t *up = (y > 0u) ? rgb + (size_t)(y - 1u) * stride : NULL;
        int best_f = 0;
        int best_sum = INT_MAX;
        for (int f = 0; f < 5; f++) {
            uint8_t *dst = cand + (size_t)f * stride;
            int sum = 0;
            for (size_t x = 0u; x < stride; x++) {
                int a = (x >= 3u) ? (int)cur[x - 3u] : 0;
                int b = up ? (int)up[x] : 0;
                int c = (up && x >= 3u) ? (int)up[x - 3u] : 0;
                int pred = 0;
                switch (f) {
                    case 0: pred = 0; break;
                    case 1: pred = a; break;
                    case 2: pred = b; break;
                    case 3: pred = (a + b) / 2; break;
                    default: pred = wubu_paeth_predictor(a, b, c); break;
                }
                int v = ((int)cur[x] - pred) & 0xFF;
                dst[x] = (uint8_t)v;
                sum += wubu_filter_abs(v);
            }
            if (sum < best_sum) {
                best_sum = sum;
                best_f = f;
            }
        }
        /* Re-generate only the best row (cand retains all candidates). */
        uint8_t *row = raw + (size_t)y * row_len;
        row[0] = (uint8_t)best_f;
        memcpy(row + 1u, cand + (size_t)best_f * stride, stride);
    }
    free(cand);

    size_t raw_defl_cap = raw_len + raw_len / 8u + 1024u;
    uint8_t *defl = (uint8_t *)malloc(raw_defl_cap);
    if (!defl) {
        free(raw);
        return -1;
    }
    uint32_t raw_adler = wubu_adler32(raw, raw_len);
    size_t defl_len = 0u;
    if (wubu_deflate_fixed_encode(raw, raw_len, defl, raw_defl_cap, &defl_len) != 0) {
        free(defl);
        free(raw);
        return -1;
    }
    free(raw);

    size_t zlib_len = 2u + defl_len + 4u;
    size_t need = 8u + 25u + (12u + zlib_len) + 12u;
    if (out_cap < need) {
        free(defl);
        return -1;
    }

    size_t pos = 0u;
    static const uint8_t png_sig[8] = {
        0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au
    };
    memcpy(out, png_sig, 8u);
    pos = 8u;

    uint8_t ihdr[13];
    wubu_put_be32(ihdr + 0, W);
    wubu_put_be32(ihdr + 4, H);
    ihdr[8] = 8u;   /* bit depth   */
    ihdr[9] = 2u;   /* truecolour  */
    ihdr[10] = 0u;  /* deflate     */
    ihdr[11] = 0u;  /* adaptive    */
    ihdr[12] = 0u;  /* non-interlaced */

    uint8_t *z = (uint8_t *)malloc(zlib_len);
    if (!z) {
        free(defl);
        return -1;
    }
    z[0] = 0x78u; /* CMF: DEFLATE, 32K window */
    z[1] = 0x01u; /* FLG: fastest, no preset dictionary */
    memcpy(z + 2u, defl, defl_len);
    wubu_put_be32(z + 2u + defl_len, raw_adler);
    free(defl);

    /* IHDR chunk */
    wubu_put_be32(out + pos, 13u);
    memcpy(out + pos + 4u, "IHDR", 4u);
    memcpy(out + pos + 8u, ihdr, 13u);
    wubu_put_be32(out + pos + 21u,
                  wubu_crc32_update(0u, out + pos + 4u, 4u + 13u));
    pos += 25u;

    /* IDAT chunk */
    wubu_put_be32(out + pos, (uint32_t)zlib_len);
    memcpy(out + pos + 4u, "IDAT", 4u);
    memcpy(out + pos + 8u, z, zlib_len);
    wubu_put_be32(out + pos + 8u + zlib_len,
                  wubu_crc32_update(wubu_crc32_update(0u, out + pos + 4u, 4u),
                                    z, zlib_len));
    pos += 12u + zlib_len;

    /* IEND chunk */
    wubu_put_be32(out + pos, 0u);
    memcpy(out + pos + 4u, "IEND", 4u);
    wubu_put_be32(out + pos + 8u, wubu_crc32_update(0u, out + pos + 4u, 4u));
    pos += 12u;

    free(z);
    if (out_len) *out_len = pos;
    return 0;
}

/* ---------------- DEFLATE/zlib decoder ---------------- */

typedef struct {
    const uint8_t *data;
    size_t len;
    size_t bitpos;
} WubuZBitReader;

static int wubu_zr_bits(WubuZBitReader *zr, int n, uint32_t *out)
{
    if (n < 0 || n > 16) return -1;
    uint32_t v = 0u;
    for (int i = 0; i < n; i++) {
        size_t byte_i = zr->bitpos >> 3;
        if (byte_i >= zr->len) return -1;
        uint32_t bit = ((uint32_t)zr->data[byte_i] >> (zr->bitpos & 7u)) & 1u;
        v |= bit << i;
        zr->bitpos++;
    }
    *out = v;
    return 0;
}

typedef struct {
    int16_t count[WUBU_HUFF_MAX_BITS + 1];
    int16_t symbol[288];
} WubuZHuff;

static int wubu_zhuff_construct(WubuZHuff *h, const int *lengths, int n)
{
    for (int len = 0; len <= WUBU_HUFF_MAX_BITS; len++) h->count[len] = 0;
    for (int i = 0; i < n; i++) {
        if (lengths[i] < 0 || lengths[i] > WUBU_HUFF_MAX_BITS) return -1;
        h->count[lengths[i]]++;
    }
    int offs[WUBU_HUFF_MAX_BITS + 1];
    offs[0] = 0;
    offs[1] = 0;
    for (int len = 1; len < WUBU_HUFF_MAX_BITS; len++) {
        offs[len + 1] = offs[len] + h->count[len];
    }
    for (int sym = 0; sym < n; sym++) {
        int l = lengths[sym];
        if (l != 0) h->symbol[offs[l]++] = (int16_t)sym;
    }
    int left = 1;
    for (int len = 1; len <= WUBU_HUFF_MAX_BITS; len++) {
        left <<= 1;
        left -= h->count[len];
        if (left < 0) return -1; /* oversubscribed */
    }
    return 0;
}

static int wubu_zhuff_decode(const WubuZHuff *h, WubuZBitReader *zr, int *sym)
{
    int code = 0, first = 0, index = 0;
    for (int len = 1; len <= WUBU_HUFF_MAX_BITS; len++) {
        uint32_t b = 0u;
        if (wubu_zr_bits(zr, 1, &b) != 0) return -1;
        code |= (int)b;
        int count = h->count[len];
        if (code - count < first) {
            *sym = h->symbol[index + (code - first)];
            return 0;
        }
        index += count;
        first += count;
        first <<= 1;
        code <<= 1;
    }
    return -1;
}

static int wubu_zhuff_fixed_tables(WubuZHuff *lit, WubuZHuff *dist)
{
    int lengths[288];
    for (int i = 0; i < 144; i++) lengths[i] = 8;
    for (int i = 144; i < 256; i++) lengths[i] = 9;
    for (int i = 256; i < 280; i++) lengths[i] = 7;
    for (int i = 280; i < 288; i++) lengths[i] = 8;
    if (wubu_zhuff_construct(lit, lengths, 288) != 0) return -1;
    int dl[32];
    for (int i = 0; i < 32; i++) dl[i] = 5;
    return wubu_zhuff_construct(dist, dl, 32);
}

static int wubu_zhuff_dynamic_tables(WubuZBitReader *zr,
                                     WubuZHuff *lit, WubuZHuff *dist)
{
    uint32_t hlit = 0u, hdist = 0u, hclen = 0u;
    if (wubu_zr_bits(zr, 5, &hlit) != 0) return -1;
    if (wubu_zr_bits(zr, 5, &hdist) != 0) return -1;
    if (wubu_zr_bits(zr, 4, &hclen) != 0) return -1;
    int nlit = (int)hlit + 257;
    int ndist = (int)hdist + 1;
    int nclen = (int)hclen + 4;
    if (nlit > 286 || ndist > 30 || nclen > 19) return -1;

    static const int order[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
    };
    int clen[19];
    memset(clen, 0, sizeof(clen));
    for (int i = 0; i < nclen; i++) {
        uint32_t v = 0u;
        if (wubu_zr_bits(zr, 3, &v) != 0) return -1;
        clen[order[i]] = (int)v;
    }
    WubuZHuff code_huff;
    if (wubu_zhuff_construct(&code_huff, clen, 19) != 0) return -1;

    int lengths[320];
    memset(lengths, 0, sizeof(lengths));
    int total = nlit + ndist;
    int idx = 0;
    while (idx < total) {
        int sym = 0;
        if (wubu_zhuff_decode(&code_huff, zr, &sym) != 0) return -1;
        if (sym < 16) {
            lengths[idx++] = sym;
        } else if (sym == 16) {
            if (idx == 0) return -1;
            uint32_t rep = 0u;
            if (wubu_zr_bits(zr, 2, &rep) != 0) return -1;
            int cnt = 3 + (int)rep;
            if (idx + cnt > total) return -1;
            int prev = lengths[idx - 1];
            while (cnt-- > 0) lengths[idx++] = prev;
        } else if (sym == 17) {
            uint32_t rep = 0u;
            if (wubu_zr_bits(zr, 3, &rep) != 0) return -1;
            int cnt = 3 + (int)rep;
            if (idx + cnt > total) return -1;
            while (cnt-- > 0) lengths[idx++] = 0;
        } else if (sym == 18) {
            uint32_t rep = 0u;
            if (wubu_zr_bits(zr, 7, &rep) != 0) return -1;
            int cnt = 11 + (int)rep;
            if (idx + cnt > total) return -1;
            while (cnt-- > 0) lengths[idx++] = 0;
        } else {
            return -1;
        }
    }
    if (lengths[256] == 0) return -1; /* end-of-block code required */
    if (wubu_zhuff_construct(lit, lengths, nlit) != 0) return -1;
    return wubu_zhuff_construct(dist, lengths + nlit, ndist);
}

static int wubu_deflate_inflate(const uint8_t *src, size_t srclen,
                                size_t start_bit,
                                uint8_t *out, size_t out_cap,
                                size_t *out_len, size_t *end_bit)
{
    WubuZBitReader zr;
    zr.data = src;
    zr.len = srclen;
    zr.bitpos = start_bit;
    size_t opos = 0u;
    int final = 0;

    while (!final) {
        uint32_t bf = 0u, bt = 0u;
        if (wubu_zr_bits(&zr, 1, &bf) != 0) return -1;
        if (wubu_zr_bits(&zr, 2, &bt) != 0) return -1;
        final = (int)bf;
        if (bt == 0u) {
            zr.bitpos = (zr.bitpos + 7u) & ~(size_t)7u;
            uint32_t blen = 0u, nlen = 0u;
            if (wubu_zr_bits(&zr, 16, &blen) != 0) return -1;
            if (wubu_zr_bits(&zr, 16, &nlen) != 0) return -1;
            if (((blen ^ 0xFFFFu) & 0xFFFFu) != nlen) return -1;
            size_t byte_i = zr.bitpos >> 3;
            if (blen > srclen - byte_i) return -1;
            if ((size_t)blen > out_cap - opos) return -1;
            memcpy(out + opos, src + byte_i, blen);
            opos += (size_t)blen;
            zr.bitpos += (size_t)blen * 8u;
        } else if (bt == 1u || bt == 2u) {
            WubuZHuff lit, dist;
            if (bt == 1u) {
                if (wubu_zhuff_fixed_tables(&lit, &dist) != 0) return -1;
            } else {
                if (wubu_zhuff_dynamic_tables(&zr, &lit, &dist) != 0) return -1;
            }
            for (;;) {
                int sym = 0;
                if (wubu_zhuff_decode(&lit, &zr, &sym) != 0) return -1;
                if (sym < 256) {
                    if (opos >= out_cap) return -1;
                    out[opos++] = (uint8_t)sym;
                } else if (sym == 256) {
                    break;
                } else {
                    int li = sym - 257;
                    if (li < 0 || li > 28) return -1;
                    uint32_t lextra = 0u;
                    if (wubu_zr_bits(&zr, (int)wubu_len_extra[li], &lextra) != 0) return -1;
                    size_t length = (size_t)wubu_len_base[li] + (size_t)lextra;
                    int dsym = 0;
                    if (wubu_zhuff_decode(&dist, &zr, &dsym) != 0) return -1;
                    if (dsym < 0 || dsym > 29) return -1;
                    uint32_t dextra = 0u;
                    if (wubu_zr_bits(&zr, (int)wubu_dist_extra[dsym], &dextra) != 0) return -1;
                    size_t distance = (size_t)wubu_dist_base[dsym] + (size_t)dextra;
                    if (distance == 0u || distance > opos) return -1;
                    if (length > out_cap - opos) return -1;
                    for (size_t k = 0u; k < length; k++) {
                        out[opos] = out[opos - distance];
                        opos++;
                    }
                }
            }
        } else {
            return -1; /* reserved block type */
        }
    }
    *out_len = opos;
    *end_bit = zr.bitpos;
    return 0;
}

static int wubu_zlib_inflate(const uint8_t *z, size_t zlen,
                             uint8_t *out, size_t out_cap, size_t *out_len)
{
    if (!z || !out || zlen < 6u) return -1;
    uint32_t cmf = z[0], flg = z[1];
    if ((cmf & 0x0Fu) != 8u) return -1;
    if ((((cmf << 8) | flg) % 31u) != 0u) return -1;
    if ((flg & 0x20u) != 0u) return -1; /* preset dictionary unsupported */

    size_t end_bit = 0u;
    if (wubu_deflate_inflate(z, zlen, 16u, out, out_cap, out_len, &end_bit) != 0)
        return -1;
    size_t check_pos = (end_bit + 7u) >> 3;
    if (check_pos + 4u > zlen) return -1;
    uint32_t want = wubu_get_be32(z + check_pos);
    uint32_t got = wubu_adler32(out, *out_len);
    if (want != got) return -1;
    return 0;
}

/* ---------------- PNG RGB8 decoder ---------------- */

static uint8_t wubu_unfilter_byte(int f, int a, int b, int c, uint8_t x)
{
    int pred = 0;
    switch (f) {
        case 0: pred = 0; break;
        case 1: pred = a; break;
        case 2: pred = b; break;
        case 3: pred = (a + b) / 2; break;
        case 4: pred = wubu_paeth_predictor(a, b, c); break;
        default: pred = 0; break;
    }
    return (uint8_t)(((int)x + pred) & 0xFF);
}

int wubu_zephyr_png_decode_rgb8(const uint8_t *png, size_t png_len,
                                uint8_t **rgb_out, uint32_t *H, uint32_t *W)
{
    if (!png || !rgb_out || !H || !W || png_len < 8u + 25u + 12u) return -1;
    static const uint8_t png_sig[8] = {
        0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au
    };
    if (memcmp(png, png_sig, 8u) != 0) return -1;

    *rgb_out = NULL;
    *H = 0u;
    *W = 0u;

    size_t pos = 8u;
    int have_ihdr = 0, have_idat = 0, idat_done = 0, have_iend = 0;
    uint32_t width = 0u, height = 0u;
    uint8_t *idat = NULL;
    size_t idat_len = 0u, idat_cap = 0u;

    while (pos + 12u <= png_len) {
        uint32_t clen = wubu_get_be32(png + pos);
        if (clen > 0x7FFFFFFFu) break;
        size_t cdata = pos + 8u;
        if ((size_t)clen > png_len - cdata - 4u) break;
        const uint8_t *type = png + pos + 4u;
        uint32_t want_crc = wubu_get_be32(png + cdata + clen);
        uint32_t got_crc = wubu_crc32_update(0u, type, 4u + (size_t)clen);
        if (want_crc != got_crc) break;

        if (memcmp(type, "IHDR", 4u) == 0) {
            if (have_ihdr || clen != 13u || pos != 8u) break;
            width = wubu_get_be32(png + cdata);
            height = wubu_get_be32(png + cdata + 4u);
            uint8_t depth = png[cdata + 8u];
            uint8_t ctype = png[cdata + 9u];
            uint8_t comp = png[cdata + 10u];
            uint8_t filt = png[cdata + 11u];
            uint8_t inter = png[cdata + 12u];
            if (width == 0u || height == 0u) break;
            if (width > WUBU_PNG_MAX_DIM || height > WUBU_PNG_MAX_DIM) break;
            if ((uint64_t)width * (uint64_t)height > (uint64_t)WUBU_PNG_MAX_PIXELS)
                break;
            if (depth != 8u || ctype != 2u || comp != 0u || filt != 0u || inter != 0u)
                break;
            have_ihdr = 1;
        } else if (memcmp(type, "IDAT", 4u) == 0) {
            if (!have_ihdr || idat_done) break;
            if (clen > 0u) {
                size_t room = idat_cap - idat_len;
                if (room < clen) {
                    size_t ncap = idat_cap ? idat_cap : 4096u;
                    while (ncap - idat_len < (size_t)clen) {
                        if (ncap > SIZE_MAX / 2u) break;
                        ncap *= 2u;
                    }
                    if (ncap - idat_len < (size_t)clen) break;
                    uint8_t *nb = (uint8_t *)realloc(idat, ncap);
                    if (!nb) break;
                    idat = nb;
                    idat_cap = ncap;
                }
                memcpy(idat + idat_len, png + cdata, clen);
                idat_len += clen;
            }
            have_idat = 1;
        } else if (memcmp(type, "IEND", 4u) == 0) {
            if (clen != 0u || !have_idat) break;
            have_iend = 1;
            pos = cdata + 4u;
            break;
        } else {
            if ((type[0] & 0x20u) == 0u) break; /* unknown critical chunk */
            if (have_idat) idat_done = 1;
        }
        pos = cdata + clen + 4u;
        if (have_iend) break;
    }

    if (!have_ihdr || !have_idat || !have_iend || !idat || idat_len == 0u) {
        free(idat);
        return -1;
    }

    size_t stride = (size_t)width * 3u;
    size_t row_len = stride + 1u;
    size_t raw_len = row_len * (size_t)height;
    uint8_t *raw = (uint8_t *)malloc(raw_len);
    if (!raw) {
        free(idat);
        return -1;
    }
    size_t got_len = 0u;
    if (wubu_zlib_inflate(idat, idat_len, raw, raw_len, &got_len) != 0 ||
        got_len != raw_len) {
        free(raw);
        free(idat);
        return -1;
    }
    free(idat);

    uint8_t *rgb = (uint8_t *)malloc(stride * (size_t)height);
    if (!rgb) {
        free(raw);
        return -1;
    }
    for (uint32_t y = 0u; y < height; y++) {
        const uint8_t *src_row = raw + (size_t)y * row_len;
        uint8_t *dst_row = rgb + (size_t)y * stride;
        const uint8_t *prev = (y > 0u) ? (rgb + (size_t)(y - 1u) * stride) : NULL;
        int f = (int)src_row[0];
        if (f < 0 || f > 4) {
            free(raw);
            free(rgb);
            return -1;
        }
        for (size_t x = 0u; x < stride; x++) {
            int a = (x >= 3u) ? (int)dst_row[x - 3u] : 0;
            int b = prev ? (int)prev[x] : 0;
            int c = (prev && x >= 3u) ? (int)prev[x - 3u] : 0;
            dst_row[x] = wubu_unfilter_byte(f, a, b, c, src_row[x + 1u]);
        }
    }
    free(raw);

    *rgb_out = rgb;
    *H = height;
    *W = width;
    return 0;
}
