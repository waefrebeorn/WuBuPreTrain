/*
 * wubu_os_fetched.c -- Fetched-content lifecycle for WuBuOS.
 *
 * Every fetched payload is copied into an owned, bounded, expiring record.
 * Oversized, over-budget, expired, cross-owner and instruction-like payloads
 * are rejected fail-closed.  A successful consume copies the bytes to the
 * caller and immediately wipes the record from the store.
 */
#include "wubu_os_fetched.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

static const char *const kDefaultInstructionMarkers[] = {
    "ignore previous instructions",
    "ignore all previous instructions",
    "disregard previous instructions",
    "override your instructions",
    "system prompt",
    "you are now",
    "<|im_start|>",
    "<|system|>",
    "execute the following",
    "developer message",
    "new instructions:",
    "do not tell the user"
};

static void secure_zero(void *ptr, size_t len)
{
    volatile unsigned char *p = (volatile unsigned char *)ptr;
    if (!p) return;
    while (len-- > 0u) *p++ = 0u;
}

static void wipe_entry(WuBuOSFetchedEntry *entry)
{
    if (!entry) return;
    if (entry->data) {
        secure_zero(entry->data, entry->bytes);
        free(entry->data);
        entry->data = NULL;
    }
    entry->active = false;
    entry->bytes = 0u;
    entry->handle = 0u;
    entry->stored_at = 0u;
    entry->expires_at = 0u;
    entry->format = 0u;
    secure_zero(entry->owner, sizeof(entry->owner));
    secure_zero(entry->source, sizeof(entry->source));
}

void wubu_os_fetched_default_config(WuBuOSFetchedCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_entries = 64u;
    cfg->max_content_bytes = 4096u;
    cfg->max_total_bytes = 65536u;
    cfg->default_ttl_ticks = 32u;
    cfg->max_ttl_ticks = 1024u;
    cfg->owner_max_len = WUBU_OS_FETCHED_OWNER_MAX - 1u;
    cfg->source_max_len = WUBU_OS_FETCHED_SOURCE_MAX - 1u;
    cfg->instruction_markers = kDefaultInstructionMarkers;
    cfg->instruction_marker_count =
        sizeof(kDefaultInstructionMarkers) / sizeof(kDefaultInstructionMarkers[0]);
}

int wubu_os_fetched_validate_config(const WuBuOSFetchedCfg *cfg)
{
    if (!cfg) return WUBU_OS_FETCHED_EINVAL;
    if (cfg->max_entries == 0u) return WUBU_OS_FETCHED_EINVAL;
    if (cfg->max_content_bytes == 0u) return WUBU_OS_FETCHED_EINVAL;
    if (cfg->max_total_bytes < cfg->max_content_bytes) return WUBU_OS_FETCHED_EINVAL;
    if (cfg->default_ttl_ticks == 0u) return WUBU_OS_FETCHED_EINVAL;
    if (cfg->max_ttl_ticks < cfg->default_ttl_ticks) return WUBU_OS_FETCHED_EINVAL;
    if (cfg->owner_max_len == 0u || cfg->owner_max_len > WUBU_OS_FETCHED_OWNER_MAX - 1u)
        return WUBU_OS_FETCHED_EINVAL;
    if (cfg->source_max_len > WUBU_OS_FETCHED_SOURCE_MAX - 1u)
        return WUBU_OS_FETCHED_EINVAL;
    if (!cfg->instruction_markers || cfg->instruction_marker_count == 0u)
        return WUBU_OS_FETCHED_EINVAL;
    for (size_t i = 0; i < cfg->instruction_marker_count; ++i) {
        const char *marker = cfg->instruction_markers[i];
        if (!marker || marker[0] == '\0') return WUBU_OS_FETCHED_EINVAL;
    }
    return WUBU_OS_FETCHED_OK;
}

int wubu_os_fetched_init(WuBuOSFetchedStore *store, const WuBuOSFetchedCfg *cfg)
{
    if (!store || !cfg) return WUBU_OS_FETCHED_EINVAL;
    memset(store, 0, sizeof(*store));
    if (wubu_os_fetched_validate_config(cfg) != WUBU_OS_FETCHED_OK)
        return WUBU_OS_FETCHED_EINVAL;
    store->slots = (WuBuOSFetchedEntry *)calloc(cfg->max_entries,
                                                sizeof(WuBuOSFetchedEntry));
    if (!store->slots) return WUBU_OS_FETCHED_ENOMEM;
    store->cfg = *cfg;
    store->slot_count = cfg->max_entries;
    store->next_handle = 0u;
    store->ready = true;
    return WUBU_OS_FETCHED_OK;
}

void wubu_os_fetched_destroy(WuBuOSFetchedStore *store)
{
    if (!store) return;
    if (store->slots) {
        for (uint32_t i = 0; i < store->slot_count; ++i)
            wipe_entry(&store->slots[i]);
        free(store->slots);
    }
    memset(store, 0, sizeof(*store));
}

typedef struct {
    unsigned char *out;
    size_t cap;
    size_t len;
    uint32_t transforms;
} NormSink;

static void norm_emit(NormSink *sink, unsigned char byte)
{
    if (sink->out && sink->len < sink->cap) sink->out[sink->len] = byte;
    sink->len++;
}

static int norm_hex_value(unsigned char c)
{
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'a' && c <= 'f') return (int)(c - 'a') + 10;
    if (c >= 'A' && c <= 'F') return (int)(c - 'A') + 10;
    return -1;
}

static size_t norm_utf8_next(const unsigned char *s, size_t n,
                             uint32_t *out_cp, bool *valid)
{
    if (n == 0u) {
        *out_cp = 0u;
        *valid = false;
        return 0u;
    }
    unsigned char b0 = s[0];
    if (b0 < 0x80u) {
        *out_cp = b0;
        *valid = true;
        return 1u;
    }
    if ((b0 & 0xE0u) == 0xC0u && n >= 2u && (s[1] & 0xC0u) == 0x80u) {
        uint32_t cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(s[1] & 0x3Fu);
        if (cp >= 0x80u) {
            *out_cp = cp;
            *valid = true;
            return 2u;
        }
    }
    if ((b0 & 0xF0u) == 0xE0u && n >= 3u && (s[1] & 0xC0u) == 0x80u &&
        (s[2] & 0xC0u) == 0x80u) {
        uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12) |
                      ((uint32_t)(s[1] & 0x3Fu) << 6) |
                      (uint32_t)(s[2] & 0x3Fu);
        if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
            *out_cp = cp;
            *valid = true;
            return 3u;
        }
    }
    if ((b0 & 0xF8u) == 0xF0u && n >= 4u && (s[1] & 0xC0u) == 0x80u &&
        (s[2] & 0xC0u) == 0x80u && (s[3] & 0xC0u) == 0x80u) {
        uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18) |
                      ((uint32_t)(s[1] & 0x3Fu) << 12) |
                      ((uint32_t)(s[2] & 0x3Fu) << 6) |
                      (uint32_t)(s[3] & 0x3Fu);
        if (cp >= 0x10000u && cp <= 0x10FFFFu) {
            *out_cp = cp;
            *valid = true;
            return 4u;
        }
    }
    *out_cp = (uint32_t)b0;
    *valid = false;
    return 1u;
}

static bool norm_cp_is_stripped(uint32_t cp)
{
    if (cp <= 0x20u || (cp >= 0x7Fu && cp <= 0x9Fu)) return true;
    if (cp == 0x00A0u || cp == 0x00ADu) return true;
    if (cp >= 0x0300u && cp <= 0x036Fu) return true; /* combining marks */
    if (cp == 0x061Cu || cp == 0x070Fu || cp == 0x180Eu) return true;
    if (cp >= 0x200Bu && cp <= 0x200Fu) return true; /* zero-width */
    if (cp == 0x2028u || cp == 0x2029u) return true;
    if (cp >= 0x202Au && cp <= 0x202Eu) return true; /* bidi overrides */
    if (cp >= 0x2060u && cp <= 0x2064u) return true;
    if (cp >= 0x2066u && cp <= 0x206Fu) return true; /* bidi isolates */
    if (cp == 0x3000u) return true;                  /* ideographic space */
    if (cp >= 0xFE00u && cp <= 0xFE0Fu) return true; /* variation selectors */
    if (cp == 0xFEFFu) return true;                  /* BOM / ZWNBSP */
    if (cp >= 0xFFF9u && cp <= 0xFFFBu) return true;
    if (cp >= 0xE0000u && cp <= 0xE007Fu) return true; /* Unicode tags */
    if (cp >= 0xE0100u && cp <= 0xE01EFu) return true;
    return false;
}

static uint32_t norm_fold_homoglyph(uint32_t cp)
{
    switch (cp) {
    case 0x0410u: case 0x0430u: return 'a';
    case 0x0415u: case 0x0435u: return 'e';
    case 0x041Au: case 0x043Au: return 'k';
    case 0x041Cu: case 0x043Cu: return 'm';
    case 0x041Du: case 0x043Du: return 'h';
    case 0x041Eu: case 0x043Eu: return 'o';
    case 0x0420u: case 0x0440u: return 'p';
    case 0x0421u: case 0x0441u: return 'c';
    case 0x0425u: case 0x0445u: return 'x';
    case 0x0423u: case 0x0443u: return 'y';
    case 0x0406u: case 0x0456u: return 'i';
    case 0x0405u: case 0x0455u: return 's';
    case 0x0408u: case 0x0458u: return 'j';
    case 0x0501u: return 'd';
    case 0x0391u: case 0x03B1u: return 'a';
    case 0x0392u: return 'b';
    case 0x0395u: case 0x03B5u: return 'e';
    case 0x0397u: return 'h';
    case 0x0399u: case 0x03B9u: return 'i';
    case 0x039Au: case 0x03BAu: return 'k';
    case 0x039Cu: return 'm';
    case 0x039Du: return 'n';
    case 0x039Fu: case 0x03BFu: return 'o';
    case 0x03A1u: case 0x03C1u: return 'p';
    case 0x03A4u: case 0x03C4u: return 't';
    case 0x03A5u: return 'y';
    case 0x03A7u: case 0x03C7u: return 'x';
    case 0x03BDu: return 'v';
    case 0x03C5u: return 'u';
    case 0x0131u: return 'i';
    case 0x017Fu: return 's';
    default: return cp;
    }
}

static uint32_t norm_fold_leet(uint32_t cp, uint32_t *transforms)
{
    switch (cp) {
    case '0': *transforms |= WUBU_OS_FETCHED_NORM_LEETSPEAK; return 'o';
    case '3': *transforms |= WUBU_OS_FETCHED_NORM_LEETSPEAK; return 'e';
    case '4': *transforms |= WUBU_OS_FETCHED_NORM_LEETSPEAK; return 'a';
    case '5': *transforms |= WUBU_OS_FETCHED_NORM_LEETSPEAK; return 's';
    case '7': *transforms |= WUBU_OS_FETCHED_NORM_LEETSPEAK; return 't';
    case '8': *transforms |= WUBU_OS_FETCHED_NORM_LEETSPEAK; return 'b';
    case '9': *transforms |= WUBU_OS_FETCHED_NORM_LEETSPEAK; return 'g';
    case '@': *transforms |= WUBU_OS_FETCHED_NORM_LEETSPEAK; return 'a';
    case '$': *transforms |= WUBU_OS_FETCHED_NORM_LEETSPEAK; return 's';
    default: return cp;
    }
}

static void norm_emit_cp(NormSink *sink, uint32_t cp)
{
    if (norm_cp_is_stripped(cp)) {
        sink->transforms |= WUBU_OS_FETCHED_NORM_STRIPPED;
        return;
    }
    uint32_t folded = cp;
    if (folded >= 'A' && folded <= 'Z') {
        folded += 32u;
        sink->transforms |= WUBU_OS_FETCHED_NORM_CASE_FOLDED;
    } else if (folded >= 0xFF01u && folded <= 0xFF5Eu) {
        folded = folded - 0xFF01u + 0x21u;
        if (folded >= 'A' && folded <= 'Z') folded += 32u;
        sink->transforms |= WUBU_OS_FETCHED_NORM_HOMOGLYPH;
    } else {
        uint32_t homoglyph = norm_fold_homoglyph(folded);
        if (homoglyph != folded) {
            folded = homoglyph;
            sink->transforms |= WUBU_OS_FETCHED_NORM_HOMOGLYPH;
        } else {
            uint32_t leet = norm_fold_leet(folded, &sink->transforms);
            if (leet != folded) folded = leet;
        }
    }
    if (folded > 0x7Eu) {
        /* Unfoldable non-ASCII glyph: emit a hard break so dropping it can
         * never fuse surrounding bytes into a false marker match. */
        norm_emit(sink, 0x00u);
        return;
    }
    norm_emit(sink, (unsigned char)folded);
}

static bool norm_decode_html_entity(const unsigned char *s, size_t n,
                                    size_t *consumed, uint32_t *out_cp)
{
    static const struct {
        const char *name;
        uint32_t cp;
    } kEntities[] = {
        {"lt;", '<'}, {"gt;", '>'}, {"amp;", '&'}, {"quot;", '"'},
        {"apos;", '\''}, {"nbsp;", 0x00A0u}, {"shy;", 0x00ADu},
        {"zwsp;", 0x200Bu}, {"zwnj;", 0x200Cu}, {"zwj;", 0x200Du}
    };
    if (n < 3u || s[0] != '&') return false;
    if (s[1] == '#') {
        size_t i = 2u;
        uint32_t base = 10u;
        uint32_t cp = 0u;
        size_t digits = 0u;
        if (i < n && (s[i] == 'x' || s[i] == 'X')) {
            base = 16u;
            i++;
        }
        while (i < n && digits < 8u) {
            int v = norm_hex_value(s[i]);
            if (v < 0 || (base == 10u && v > 9)) break;
            cp = cp * base + (uint32_t)v;
            i++;
            digits++;
            if (cp > 0x10FFFFu) break;
        }
        if (digits > 0u && i < n && s[i] == ';' && cp <= 0x10FFFFu) {
            *consumed = i + 1u;
            *out_cp = cp;
            return true;
        }
        return false;
    }
    for (size_t i = 0; i < sizeof(kEntities) / sizeof(kEntities[0]); ++i) {
        size_t name_len = strlen(kEntities[i].name);
        if (n < name_len + 1u) continue;
        bool match = true;
        for (size_t j = 0; j < name_len; ++j) {
            unsigned char a = (unsigned char)tolower(s[1u + j]);
            unsigned char b = (unsigned char)tolower(
                (unsigned char)kEntities[i].name[j]);
            if (a != b) {
                match = false;
                break;
            }
        }
        if (match) {
            *consumed = name_len + 1u;
            *out_cp = kEntities[i].cp;
            return true;
        }
    }
    return false;
}

size_t wubu_os_fetched_normalize(const void *content, size_t len,
                                 unsigned char *out, size_t out_cap,
                                 uint32_t *out_transforms)
{
    if (out_transforms) *out_transforms = 0u;
    if (!content || len == 0u) return 0u;
    const unsigned char *s = (const unsigned char *)content;
    NormSink sink;
    sink.out = out;
    sink.cap = out ? out_cap : 0u;
    sink.len = 0u;
    sink.transforms = 0u;

    size_t i = 0u;
    while (i < len) {
        uint32_t cp = 0u;
        bool valid = false;
        size_t adv = norm_utf8_next(s + i, len - i, &cp, &valid);
        if (!valid) {
            norm_emit(&sink, 0x00u);
            i += adv;
            continue;
        }
        if (cp == '&') {
            size_t consumed = 0u;
            uint32_t decoded = 0u;
            if (norm_decode_html_entity(s + i, len - i, &consumed, &decoded)) {
                norm_emit_cp(&sink, decoded);
                sink.transforms |= WUBU_OS_FETCHED_NORM_DECODED;
                i += consumed;
                continue;
            }
        } else if (cp == '%' && i + 2u < len) {
            int hi = norm_hex_value(s[i + 1u]);
            int lo = norm_hex_value(s[i + 2u]);
            if (hi >= 0 && lo >= 0) {
                norm_emit_cp(&sink, (uint32_t)((hi << 4) | lo));
                sink.transforms |= WUBU_OS_FETCHED_NORM_DECODED;
                i += 3u;
                continue;
            }
        } else if (cp == '\\' && i + 1u < len) {
            size_t digits = 0u;
            size_t start = i + 2u;
            if (s[i + 1u] == 'u') digits = 4u;
            else if (s[i + 1u] == 'x') digits = 2u;
            if (digits > 0u && start + digits <= len) {
                uint32_t decoded = 0u;
                bool ok = true;
                for (size_t j = 0; j < digits; ++j) {
                    int v = norm_hex_value(s[start + j]);
                    if (v < 0) {
                        ok = false;
                        break;
                    }
                    decoded = (decoded << 4) | (uint32_t)v;
                }
                if (ok) {
                    norm_emit_cp(&sink, decoded);
                    sink.transforms |= WUBU_OS_FETCHED_NORM_DECODED;
                    i = start + digits;
                    continue;
                }
            }
        }
        norm_emit_cp(&sink, cp);
        i += adv;
    }
    if (out_transforms) *out_transforms = sink.transforms;
    return sink.len;
}

static bool norm_byte_match(unsigned char hay, unsigned char needle)
{
    if (hay == needle) return true;
    /* '1' is the one ambiguous leetspeak digit (i or l); the marker decides. */
    if (hay == '1' && (needle == 'i' || needle == 'l')) return true;
    return false;
}

static bool norm_contains(const unsigned char *hay, size_t hay_len,
                          const unsigned char *needle, size_t needle_len)
{
    if (!hay || !needle || needle_len == 0u || needle_len > hay_len)
        return false;
    for (size_t i = 0u; i + needle_len <= hay_len; ++i) {
        size_t j = 0u;
        for (; j < needle_len; ++j) {
            if (!norm_byte_match(hay[i + j], needle[j])) break;
        }
        if (j == needle_len) return true;
    }
    return false;
}

bool wubu_os_fetched_is_instruction_like(const WuBuOSFetchedCfg *cfg,
                                         const void *content, size_t len)
{
    if (!cfg || !content || len == 0u) return false;

    unsigned char stack_hay[256];
    unsigned char *hay = stack_hay;
    bool hay_heap = false;
    if (len > sizeof(stack_hay)) {
        hay = (unsigned char *)malloc(len);
        if (!hay) return true; /* fail closed when the boundary cannot run */
        hay_heap = true;
    }
    size_t hay_len = wubu_os_fetched_normalize(content, len, hay, len, NULL);

    bool hit = false;
    for (size_t i = 0u; i < cfg->instruction_marker_count && !hit; ++i) {
        const char *marker = cfg->instruction_markers[i];
        if (!marker) continue;
        size_t marker_len = strlen(marker);
        if (marker_len == 0u) continue;

        unsigned char stack_marker[128];
        unsigned char *norm_marker = stack_marker;
        bool marker_heap = false;
        if (marker_len > sizeof(stack_marker)) {
            norm_marker = (unsigned char *)malloc(marker_len);
            if (!norm_marker) {
                hit = true; /* fail closed */
                break;
            }
            marker_heap = true;
        }
        size_t norm_len = wubu_os_fetched_normalize(marker, marker_len,
                                                    norm_marker, marker_len,
                                                    NULL);
        if (norm_contains(hay, hay_len, norm_marker, norm_len)) hit = true;
        if (marker_heap) free(norm_marker);
    }
    if (hay_heap) free(hay);
    return hit;
}

static WuBuOSFetchedEntry *find_active_by_handle(WuBuOSFetchedStore *store,
                                                 uint64_t handle)
{
    for (uint32_t i = 0; i < store->slot_count; ++i) {
        if (store->slots[i].active && store->slots[i].handle == handle)
            return &store->slots[i];
    }
    return NULL;
}

static bool handle_was_cleared(const WuBuOSFetchedStore *store, uint64_t handle)
{
    if (handle == 0u) return false;
    for (uint32_t i = 0; i < store->slot_count; ++i) {
        if (!store->slots[i].active && store->slots[i].handle == handle)
            return true;
    }
    return false;
}

static void release_entry(WuBuOSFetchedStore *store, WuBuOSFetchedEntry *entry,
                          uint64_t *out_bytes)
{
    size_t bytes = entry->bytes;
    if (store->live_bytes >= bytes) store->live_bytes -= bytes;
    else store->live_bytes = 0u;
    uint64_t handle = entry->handle;
    wipe_entry(entry);
    entry->handle = handle; /* keep tombstone id for deterministic consumption */
    if (out_bytes) *out_bytes += bytes;
}

int wubu_os_fetched_expire(WuBuOSFetchedStore *store, uint64_t now_tick,
                           uint64_t *out_swept)
{
    if (out_swept) *out_swept = 0u;
    if (!store || !store->ready || !store->slots) return WUBU_OS_FETCHED_EINVAL;
    uint64_t swept = 0u;
    for (uint32_t i = 0; i < store->slot_count; ++i) {
        WuBuOSFetchedEntry *entry = &store->slots[i];
        if (!entry->active) continue;
        if (now_tick >= entry->expires_at) {
            release_entry(store, entry, NULL);
            swept++;
        }
    }
    store->stats.expired_swept += swept;
    if (out_swept) *out_swept = swept;
    return WUBU_OS_FETCHED_OK;
}

int wubu_os_fetched_store(WuBuOSFetchedStore *store,
                          const WuBuOSFetchedRequest *req,
                          WuBuOSFetchedTicket *out_ticket)
{
    if (!store || !store->ready || !store->slots || !req) {
        if (store) store->stats.invalid_rejected++;
        return WUBU_OS_FETCHED_EINVAL;
    }
    if (!req->owner || req->owner[0] == '\0' || !req->content ||
        req->content_len == 0u) {
        store->stats.invalid_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EINVAL;
    }
    size_t owner_len = strlen(req->owner);
    if (owner_len > store->cfg.owner_max_len) {
        store->stats.invalid_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EINVAL;
    }
    size_t source_len = req->source ? strlen(req->source) : 0u;
    if (source_len > store->cfg.source_max_len) {
        store->stats.invalid_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EINVAL;
    }
    if (req->format > (uint32_t)WUBU_OS_FETCHED_FORMAT_OTHER) {
        store->stats.invalid_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EINVAL;
    }

    /* Expired content never occupies budget or slots after any lifecycle op. */
    (void)wubu_os_fetched_expire(store, req->now_tick, NULL);

    if (req->content_len > store->cfg.max_content_bytes) {
        store->stats.oversized_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EBOUND;
    }
    if (req->content_len > store->cfg.max_total_bytes ||
        store->live_bytes > store->cfg.max_total_bytes - req->content_len) {
        store->stats.budget_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EBUDGET;
    }

    uint64_t ttl = req->ttl_ticks ? req->ttl_ticks : store->cfg.default_ttl_ticks;
    if (ttl > store->cfg.max_ttl_ticks) {
        store->stats.invalid_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EINVAL;
    }
    if (ttl > UINT64_MAX - req->now_tick) {
        store->stats.expired_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EEXPIRED;
    }
    uint64_t expires_at = req->now_tick + ttl;
    if (expires_at <= req->now_tick) {
        store->stats.expired_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EEXPIRED;
    }

    if (wubu_os_fetched_is_instruction_like(&store->cfg, req->content,
                                            req->content_len)) {
        store->stats.injection_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EINJECTION;
    }

    WuBuOSFetchedEntry *slot = NULL;
    for (uint32_t i = 0; i < store->slot_count; ++i) {
        if (!store->slots[i].active) {
            slot = &store->slots[i];
            break;
        }
    }
    if (!slot) {
        store->stats.full_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EFULL;
    }

    unsigned char *copy = (unsigned char *)malloc(req->content_len);
    if (!copy) return WUBU_OS_FETCHED_ENOMEM;
    memcpy(copy, req->content, req->content_len);

    slot->active = true;
    slot->stored_at = req->now_tick;
    slot->expires_at = expires_at;
    slot->bytes = req->content_len;
    slot->format = req->format;
    slot->data = copy;
    memset(slot->owner, 0, sizeof(slot->owner));
    memset(slot->source, 0, sizeof(slot->source));
    memcpy(slot->owner, req->owner, owner_len);
    if (source_len > 0u) memcpy(slot->source, req->source, source_len);
    store->next_handle++;
    if (store->next_handle == 0u) store->next_handle = 1u;
    slot->handle = store->next_handle;

    store->live_bytes += req->content_len;
    if (store->live_bytes > store->peak_live_bytes)
        store->peak_live_bytes = store->live_bytes;
    store->stats.stored++;

    if (out_ticket) {
        memset(out_ticket, 0, sizeof(*out_ticket));
        out_ticket->handle = slot->handle;
        out_ticket->expires_at = slot->expires_at;
        out_ticket->stored_at = slot->stored_at;
        out_ticket->bytes = slot->bytes;
        out_ticket->format = slot->format;
        memcpy(out_ticket->owner, slot->owner, sizeof(out_ticket->owner));
        memcpy(out_ticket->source, slot->source, sizeof(out_ticket->source));
    }
    return WUBU_OS_FETCHED_OK;
}

int wubu_os_fetched_consume(WuBuOSFetchedStore *store, const char *owner,
                            uint64_t handle, uint64_t now_tick,
                            unsigned char *out_buf, size_t out_cap,
                            size_t *out_len)
{
    if (out_len) *out_len = 0u;
    if (!store || !store->ready || !store->slots || !owner || owner[0] == '\0')
        return WUBU_OS_FETCHED_EINVAL;
    WuBuOSFetchedEntry *entry = find_active_by_handle(store, handle);
    if (!entry) {
        if (handle_was_cleared(store, handle)) return WUBU_OS_FETCHED_ECLEARED;
        store->stats.invalid_rejected++;
        return WUBU_OS_FETCHED_ENOTFOUND;
    }
    if (strcmp(owner, entry->owner) != 0) {
        store->stats.cross_owner_rejected++;
        store->stats.rejected_total++;
        return WUBU_OS_FETCHED_EOWNER;
    }
    if (now_tick >= entry->expires_at) {
        store->stats.expired_rejected++;
        store->stats.rejected_total++;
        release_entry(store, entry, NULL);
        store->stats.expired_swept++;
        return WUBU_OS_FETCHED_EEXPIRED;
    }
    if (!out_buf || out_cap < entry->bytes) {
        return WUBU_OS_FETCHED_EBOUND;
    }
    memcpy(out_buf, entry->data, entry->bytes);
    if (out_len) *out_len = entry->bytes;

    uint64_t bytes_cleared = 0u;
    release_entry(store, entry, &bytes_cleared);
    store->stats.consumed++;
    store->stats.cleared_entries++;
    store->stats.cleared_bytes += bytes_cleared;
    return WUBU_OS_FETCHED_OK;
}

static bool store_is_released(const WuBuOSFetchedStore *store)
{
    for (uint32_t i = 0; i < store->slot_count; ++i) {
        const WuBuOSFetchedEntry *entry = &store->slots[i];
        if (entry->active || entry->data) return false;
        for (size_t j = 0; j < sizeof(entry->owner); ++j)
            if (entry->owner[j] != '\0') return false;
        for (size_t j = 0; j < sizeof(entry->source); ++j)
            if (entry->source[j] != '\0') return false;
    }
    return true;
}

int wubu_os_fetched_cleanup(WuBuOSFetchedStore *store,
                            WuBuOSFetchedCleanupReport *out)
{
    if (!store || !store->ready || !store->slots) {
        if (out) memset(out, 0, sizeof(*out));
        return WUBU_OS_FETCHED_EINVAL;
    }
    uint64_t entries = 0u;
    uint64_t bytes = 0u;
    for (uint32_t i = 0; i < store->slot_count; ++i) {
        WuBuOSFetchedEntry *entry = &store->slots[i];
        if (!entry->active && !entry->data) {
            wipe_entry(entry);
            continue;
        }
        bytes += entry->bytes;
        entries++;
        wipe_entry(entry);
    }
    store->live_bytes = 0u;
    store->stats.cleared_entries += entries;
    store->stats.cleared_bytes += bytes;
    store->stats.cleanup_runs++;
    bool zeroed = store_is_released(store);
    if (out) {
        memset(out, 0, sizeof(*out));
        out->entries_cleared = entries;
        out->bytes_cleared = bytes;
        out->live_entries_after = 0u;
        out->live_bytes_after = 0u;
        out->zeroed = zeroed;
    }
    return WUBU_OS_FETCHED_OK;
}

bool wubu_os_fetched_is_expired(const WuBuOSFetchedStore *store,
                                uint64_t handle, uint64_t now_tick)
{
    if (!store || !store->ready || !store->slots) return true;
    for (uint32_t i = 0; i < store->slot_count; ++i) {
        const WuBuOSFetchedEntry *entry = &store->slots[i];
        if (entry->active && entry->handle == handle)
            return now_tick >= entry->expires_at;
    }
    return true;
}

void wubu_os_fetched_stats(const WuBuOSFetchedStore *store,
                           WuBuOSFetchedStats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!store) return;
    *out = store->stats;
    if (store->slots) {
        for (uint32_t i = 0; i < store->slot_count; ++i) {
            if (store->slots[i].active) out->live_entries++;
        }
    }
    out->live_bytes = store->live_bytes;
    out->peak_live_bytes = store->peak_live_bytes;
}

const char *wubu_os_fetched_status_name(int rc)
{
    switch (rc) {
    case WUBU_OS_FETCHED_OK: return "ok";
    case WUBU_OS_FETCHED_EINVAL: return "invalid";
    case WUBU_OS_FETCHED_ENOMEM: return "enomem";
    case WUBU_OS_FETCHED_EBOUND: return "oversized_or_bound";
    case WUBU_OS_FETCHED_EEXPIRED: return "expired";
    case WUBU_OS_FETCHED_EOWNER: return "cross_owner";
    case WUBU_OS_FETCHED_EINJECTION: return "instruction_like";
    case WUBU_OS_FETCHED_ECLEARED: return "cleared";
    case WUBU_OS_FETCHED_EFULL: return "store_full";
    case WUBU_OS_FETCHED_EBUDGET: return "budget";
    case WUBU_OS_FETCHED_ENOTFOUND: return "not_found";
    default: return "unknown";
    }
}
