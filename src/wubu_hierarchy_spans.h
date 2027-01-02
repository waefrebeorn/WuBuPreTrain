/*
 * wubu_hierarchy_spans.h -- document-structure span detection entry point.
 *
 * Declares the export implemented by wubu_hierarchy_spans.c so the plumber
 * call graph can attribute it to its module. Callers keep using the public
 * declaration in wubu_model.h; the two declarations are identical.
 */
#ifndef WUBU_HIERARCHY_SPANS_H
#define WUBU_HIERARCHY_SPANS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

size_t wubu_hierarchy_span_pairs(const uint8_t *tokens, size_t seq_len,
                                 uint32_t *parent_start, uint32_t *parent_end,
                                 uint32_t *child_start, uint32_t *child_end,
                                 size_t max_pairs);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_HIERARCHY_SPANS_H */
