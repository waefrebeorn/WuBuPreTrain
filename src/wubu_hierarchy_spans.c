/* Document-structure parent/child span detection shared by the CPU model and
 * the CUDA trainer.  Kept in its own translation unit so libwubu_gpu.a can link
 * it without pulling in all of wubu_model.c. */
#include <stddef.h>
#include <stdint.h>
#include "wubu_hierarchy_spans.h"

/* Identify parent/child spans from document structure in the byte stream.
 * Recognized hierarchy cues are indentation (two spaces or one tab per
 * level), Markdown heading levels, and list bullets/numbers.  When the
 * window carries no explicit structure, consecutive prose lines form
 * paragraph-level parent/child pairs. */
size_t wubu_hierarchy_span_pairs(const uint8_t *tokens, size_t seq_len,
                                 uint32_t *parent_start, uint32_t *parent_end,
                                 uint32_t *child_start, uint32_t *child_end,
                                 size_t max_pairs)
{
    if (!tokens || seq_len < 2u || !parent_start || !parent_end ||
        !child_start || !child_end || max_pairs == 0u)
        return 0u;
    enum { EC_MAX_LINES = 128 };
    uint32_t ls[EC_MAX_LINES], le[EC_MAX_LINES], lc[EC_MAX_LINES];
    int ld[EC_MAX_LINES];
    size_t nl = 0u;
    size_t i = 0u;
    while (i < seq_len && nl < (size_t)EC_MAX_LINES) {
        size_t start = i;
        while (i < seq_len && tokens[i] != '\n') i++;
        size_t end = i;
        while (end > start && (tokens[end - 1u] == '\r' || tokens[end - 1u] == ' ' ||
                               tokens[end - 1u] == '\t')) end--;
        if (i < seq_len) i++; /* skip newline */
        size_t j = start;
        int indent = 0;
        while (j < end && (tokens[j] == ' ' || tokens[j] == '\t')) {
            indent += (tokens[j] == '\t') ? 4 : 1;
            j++;
        }
        int depth = indent / 2;
        size_t content = j;
        if (j < end && tokens[j] == '#') {
            int h = 0;
            while (j < end && tokens[j] == '#') { h++; j++; }
            depth += (h > 0 ? h - 1 : 0);
            while (j < end && (tokens[j] == ' ' || tokens[j] == '\t')) j++;
            content = j;
        } else if (j < end && (tokens[j] == '-' || tokens[j] == '*' || tokens[j] == '+') &&
                   (j + 1u >= end || tokens[j + 1u] == ' ' || tokens[j + 1u] == '\t')) {
            depth += 1;
            j++;
            while (j < end && (tokens[j] == ' ' || tokens[j] == '\t')) j++;
            content = j;
        } else if (j < end && tokens[j] >= '0' && tokens[j] <= '9') {
            size_t k = j;
            while (k < end && tokens[k] >= '0' && tokens[k] <= '9') k++;
            if (k < end && (tokens[k] == '.' || tokens[k] == ')') &&
                (k + 1u >= end || tokens[k + 1u] == ' ' || tokens[k + 1u] == '\t')) {
                depth += 1;
                k++;
                while (k < end && (tokens[k] == ' ' || tokens[k] == '\t')) k++;
                content = k;
            }
        }
        while (content < end && (tokens[content] == ' ' || tokens[content] == '\t')) content++;
        ls[nl] = (uint32_t)content;
        le[nl] = (uint32_t)end;
        lc[nl] = (uint32_t)(end - content);
        ld[nl] = depth;
        nl++;
    }
    size_t np = 0u;
    int stack[EC_MAX_LINES];
    size_t sp = 0u;
    for (size_t li = 0u; li < nl && np < max_pairs; li++) {
        while (sp > 0u && ld[stack[sp - 1u]] >= ld[li]) sp--;
        if (sp > 0u) {
            size_t par = (size_t)stack[sp - 1u];
            if (lc[par] >= 2u && lc[li] >= 2u) {
                parent_start[np] = ls[par];
                parent_end[np] = le[par];
                child_start[np] = ls[li];
                child_end[np] = le[li];
                np++;
            }
        }
        if (sp < (size_t)EC_MAX_LINES) stack[sp++] = (int)li;
    }
    if (np == 0u) {
        for (size_t li = 1u; li < nl && np < max_pairs; li++) {
            if (lc[li - 1u] >= 4u && lc[li] >= 4u &&
                le[li - 1u] + 1u == ls[li]) {
                parent_start[np] = ls[li - 1u];
                parent_end[np] = le[li - 1u];
                child_start[np] = ls[li];
                child_end[np] = le[li];
                np++;
            }
        }
    }
    return np;
}
