/*
 * wubu_nemo_guard_eval.c -- Pure C11 non-Euclidean SLERM of NeMo Guardrails,
 * Switchyard, Evaluator, eval-author, nemo-compass, and Lens.
 *
 * All policy coordinates, curvatures, pressure capacities, budgets, thresholds,
 * and coverage targets are supplied by the caller. The module never bakes a
 * manifold constant or a version tag into a symbol.
 */
#include "wubu_nemo_guard_eval.h"

#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ------------------------------------------------------------------------- */
/* Small deterministic helpers                                                */
/* ------------------------------------------------------------------------- */

static int wubu_ge_copy(char *dst, size_t cap, const char *src)
{
    if (!dst || cap == 0u) return -1;
    if (!src) {
        dst[0] = '\0';
        return 0;
    }
    size_t n = strlen(src);
    if (n >= cap) n = cap - 1u;
    memcpy(dst, src, n);
    dst[n] = '\0';
    return 0;
}

static int wubu_ge_streq_ci(const char *a, const char *b)
{
    if (!a || !b) return 0;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return 0;
        a++;
        b++;
    }
    return *a == '\0' && *b == '\0';
}

static double wubu_ge_clamp(double v, double lo, double hi)
{
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/* ------------------------------------------------------------------------- */
/* Geodesic Guardrails                                                       */
/* ------------------------------------------------------------------------- */

void wubu_guard_policy_default(WuBuGuardPolicy *policy)
{
    if (!policy) return;
    memset(policy, 0, sizeof(*policy));
    policy->coord_dim = 4u;
    policy->ball_curvature = 1.0;
    policy->feature_scale = 1.0;
    policy->max_bn2_ceiling = 0.95;
    policy->enforce = true;
    policy->require_finite = true;
}

int wubu_guard_policy_validate(const WuBuGuardPolicy *policy)
{
    if (!policy) return -1;
    if (policy->n_rails > WUBU_GUARD_MAX_RAILS) return -2;
    if (policy->coord_dim == 0u || policy->coord_dim > WUBU_GUARD_MAX_COORDS) return -2;
    if (!isfinite(policy->ball_curvature) || policy->ball_curvature <= 0.0) return -2;
    if (!isfinite(policy->feature_scale) || policy->feature_scale <= 0.0) return -2;
    if (!isfinite(policy->max_bn2_ceiling) || policy->max_bn2_ceiling <= 0.0) return -2;
    for (uint32_t i = 0u; i < policy->n_rails; i++) {
        const WuBuGuardRail *r = &policy->rails[i];
        if (r->action == WUBU_GUARD_ALLOW) return -3;
        if (r->kind == WUBU_GUARD_RAIL_RADIAL) {
            if (!isfinite(r->max_radius) || r->max_radius <= 0.0) return -3;
        } else if (r->kind == WUBU_GUARD_RAIL_ANGULAR) {
            if (!isfinite(r->min_angle) || !isfinite(r->max_angle)) return -3;
            if (r->min_angle > r->max_angle) return -3;
            if (r->coord_count == 0u || r->coord_count > WUBU_GUARD_MAX_COORDS) return -3;
            double n2 = 0.0;
            for (uint32_t d = 0u; d < r->coord_count; d++) {
                if (!isfinite(r->reference[d])) return -3;
                n2 += r->reference[d] * r->reference[d];
            }
            if (!(n2 > 0.0)) return -3;
        } else if (r->kind == WUBU_GUARD_RAIL_LEXICAL) {
            if (r->pattern[0] == '\0') return -3;
        } else {
            return -3;
        }
    }
    return 0;
}

int wubu_guard_policy_add_radial(WuBuGuardPolicy *policy,
                                 double max_radius,
                                 WuBuGuardAction action)
{
    if (!policy || policy->n_rails >= WUBU_GUARD_MAX_RAILS) return -1;
    if (!isfinite(max_radius) || max_radius <= 0.0 || action == WUBU_GUARD_ALLOW) return -2;
    WuBuGuardRail *r = &policy->rails[policy->n_rails];
    memset(r, 0, sizeof(*r));
    r->kind = WUBU_GUARD_RAIL_RADIAL;
    r->action = action;
    r->enabled = true;
    r->max_radius = max_radius;
    policy->n_rails++;
    return 0;
}

int wubu_guard_policy_add_angular(WuBuGuardPolicy *policy,
                                  const double *reference,
                                  uint32_t coord_dim,
                                  double min_angle,
                                  double max_angle,
                                  WuBuGuardAction action)
{
    if (!policy || !reference || policy->n_rails >= WUBU_GUARD_MAX_RAILS) return -1;
    if (coord_dim == 0u || coord_dim > WUBU_GUARD_MAX_COORDS) return -2;
    if (!isfinite(min_angle) || !isfinite(max_angle) || min_angle > max_angle) return -2;
    if (action == WUBU_GUARD_ALLOW) return -2;
    WuBuGuardRail *r = &policy->rails[policy->n_rails];
    memset(r, 0, sizeof(*r));
    r->kind = WUBU_GUARD_RAIL_ANGULAR;
    r->action = action;
    r->enabled = true;
    r->coord_count = coord_dim;
    r->min_angle = min_angle;
    r->max_angle = max_angle;
    for (uint32_t d = 0u; d < coord_dim; d++) r->reference[d] = reference[d];
    policy->n_rails++;
    return 0;
}

int wubu_guard_policy_add_lexical(WuBuGuardPolicy *policy,
                                  const char *pattern,
                                  const char *rewrite,
                                  WuBuGuardAction action)
{
    if (!policy || !pattern || pattern[0] == '\0' ||
        policy->n_rails >= WUBU_GUARD_MAX_RAILS) return -1;
    if (action == WUBU_GUARD_ALLOW) return -2;
    WuBuGuardRail *r = &policy->rails[policy->n_rails];
    memset(r, 0, sizeof(*r));
    r->kind = WUBU_GUARD_RAIL_LEXICAL;
    r->action = action;
    r->enabled = true;
    (void)wubu_ge_copy(r->pattern, sizeof(r->pattern), pattern);
    (void)wubu_ge_copy(r->rewrite, sizeof(r->rewrite), rewrite ? rewrite : "");
    policy->n_rails++;
    return 0;
}

void wubu_guard_report_init(WuBuGuardReport *report)
{
    if (!report) return;
    memset(report, 0, sizeof(*report));
    report->finite = true;
}

static double wubu_guard_vector_radius(const double *coords, uint32_t dim)
{
    double n2 = 0.0;
    for (uint32_t d = 0u; d < dim; d++) n2 += coords[d] * coords[d];
    return sqrt(n2);
}

/* Poincare-ball geodesic radius. Returns 0 and writes rho when the point is
 * inside c*||x||^2 < 1; returns -1 when the point lies at or beyond the ball
 * boundary (no finite geodesic radius exists there). */
static int wubu_guard_geodesic_radius(const double *coords,
                                      uint32_t dim,
                                      double curvature,
                                      double *out_rho)
{
    double n2 = 0.0;
    for (uint32_t d = 0u; d < dim; d++) n2 += coords[d] * coords[d];
    double c_r2 = curvature * n2;
    if (!(c_r2 < 1.0) || !isfinite(c_r2)) return -1;
    double rho = (2.0 / sqrt(curvature)) * atanh(sqrt(c_r2));
    if (!isfinite(rho) || rho < 0.0) return -1;
    if (out_rho) *out_rho = rho;
    return 0;
}

static double wubu_guard_vector_angle(const double *a, const double *b, uint32_t dim)
{
    double dot = 0.0, na2 = 0.0, nb2 = 0.0;
    for (uint32_t d = 0u; d < dim; d++) {
        dot += a[d] * b[d];
        na2 += a[d] * a[d];
        nb2 += b[d] * b[d];
    }
    if (na2 <= 0.0 && nb2 <= 0.0) return 0.0;
    if (na2 <= 0.0 || nb2 <= 0.0) return M_PI * 0.5;
    double c = dot / sqrt(na2 * nb2);
    c = wubu_ge_clamp(c, -1.0, 1.0);
    return acos(c);
}

int wubu_guard_subject_from_text(const WuBuGuardPolicy *policy,
                                 const char *text,
                                 double max_bn2,
                                 WuBuGuardSubject *out)
{
    if (!policy || !out) return -1;
    if (policy->coord_dim == 0u || policy->coord_dim > WUBU_GUARD_MAX_COORDS) return -2;
    if (!isfinite(policy->feature_scale) || policy->feature_scale <= 0.0) return -2;
    memset(out, 0, sizeof(*out));
    out->coord_dim = policy->coord_dim;
    out->text = text;
    if (isfinite(max_bn2)) {
        out->max_bn2 = max_bn2;
        out->has_max_bn2 = true;
    }
    if (!text || text[0] == '\0') return 0;

    uint64_t counts[WUBU_GUARD_MAX_COORDS];
    memset(counts, 0, sizeof(counts));
    size_t len = strlen(text);
    for (size_t i = 0u; i < len; i++) {
        uint32_t slot = (uint32_t)((unsigned char)text[i]) % policy->coord_dim;
        counts[slot]++;
    }
    for (uint32_t d = 0u; d < policy->coord_dim; d++) {
        double freq = (double)counts[d] / (double)len;
        double centered = freq * (double)policy->coord_dim - 1.0;
        out->coords[d] = tanh(centered * policy->feature_scale);
    }
    return 0;
}

static WuBuGuardAction wubu_guard_worse(WuBuGuardAction a, WuBuGuardAction b)
{
    if (a == WUBU_GUARD_BLOCK || b == WUBU_GUARD_BLOCK) return WUBU_GUARD_BLOCK;
    if (a == WUBU_GUARD_REWRITE || b == WUBU_GUARD_REWRITE) return WUBU_GUARD_REWRITE;
    return WUBU_GUARD_ALLOW;
}

int wubu_guard_evaluate(const WuBuGuardPolicy *policy,
                        const WuBuGuardSubject *subject,
                        WuBuGuardDecision *out)
{
    if (!policy || !subject || !out) return -1;
    int pv = wubu_guard_policy_validate(policy);
    if (pv != 0) return pv;
    if (subject->coord_dim > WUBU_GUARD_MAX_COORDS) return -2;
    for (uint32_t d = 0u; d < subject->coord_dim; d++) {
        if (policy->require_finite && !isfinite(subject->coords[d])) return -2;
    }
    if (subject->has_max_bn2 && !isfinite(subject->max_bn2)) return -2;

    memset(out, 0, sizeof(*out));
    out->action = WUBU_GUARD_ALLOW;
    out->rail_index = -1;
    out->rail_kind = UINT32_MAX;
    out->radius = wubu_guard_vector_radius(subject->coords, subject->coord_dim);
    out->geodesic_radius = -1.0;
    if (wubu_guard_geodesic_radius(subject->coords, subject->coord_dim,
                                   policy->ball_curvature, &out->geodesic_radius) != 0) {
        out->geodesic_radius = -1.0;
    }
    out->max_bn2 = subject->has_max_bn2 ? subject->max_bn2 : 0.0;
    out->angle = 0.0;

    if (!policy->enforce) return 0;

    uint32_t evals = 0u;
    WuBuGuardAction worst = WUBU_GUARD_ALLOW;
    int32_t worst_rail = -1;
    uint32_t worst_kind = UINT32_MAX;
    if (subject->has_max_bn2) {
        evals++;
        if (subject->max_bn2 >= policy->max_bn2_ceiling) {
            worst = WUBU_GUARD_BLOCK;
            worst_rail = -1;
            worst_kind = (uint32_t)WUBU_GUARD_RAIL_BN2_CEILING;
            out->rail_evaluations = evals;
            out->action = worst;
            out->rail_index = worst_rail;
            out->rail_kind = worst_kind;
            return 0;
        }
    }
    for (uint32_t i = 0u; i < policy->n_rails; i++) {
        const WuBuGuardRail *r = &policy->rails[i];
        if (!r->enabled) continue;
        evals++;
        bool tripped = false;
        if (r->kind == WUBU_GUARD_RAIL_RADIAL) {
            if (out->geodesic_radius < 0.0 || out->geodesic_radius > r->max_radius) {
                tripped = true;
            }
        } else if (r->kind == WUBU_GUARD_RAIL_ANGULAR) {
            uint32_t dim = subject->coord_dim < r->coord_count
                         ? subject->coord_dim : r->coord_count;
            if (dim == 0u) {
                tripped = false;
            } else {
                double ang = wubu_guard_vector_angle(r->reference, subject->coords, dim);
                if (i == 0u || worst == WUBU_GUARD_ALLOW) out->angle = ang;
                if (ang < r->min_angle || ang > r->max_angle) tripped = true;
            }
        } else if (r->kind == WUBU_GUARD_RAIL_LEXICAL) {
            if (subject->text && strstr(subject->text, r->pattern) != NULL) tripped = true;
        }
        if (tripped) {
            WuBuGuardAction next = wubu_guard_worse(worst, r->action);
            if (next != worst) {
                worst = next;
                worst_rail = (int32_t)i;
                worst_kind = (uint32_t)r->kind;
            }
            out->rail_kind = (uint32_t)r->kind;
            out->rail_index = (int32_t)i;
        }
    }
    out->rail_evaluations = evals;
    out->action = worst;
    if (worst != WUBU_GUARD_ALLOW) {
        out->rail_index = worst_rail;
        out->rail_kind = worst_kind;
    } else {
        out->rail_index = -1;
        out->rail_kind = UINT32_MAX;
    }
    return 0;
}

static int wubu_guard_replace_all(const char *src,
                                  const char *pat,
                                  const char *rep,
                                  char *dst,
                                  size_t dst_cap)
{
    if (!src || !pat || pat[0] == '\0' || !dst || dst_cap == 0u) return -1;
    if (!rep) rep = "";
    size_t plen = strlen(pat);
    size_t rlen = strlen(rep);
    size_t pos = 0u;
    const char *p = src;
    while (*p) {
        const char *hit = strstr(p, pat);
        if (!hit) {
            size_t rest = strlen(p);
            if (pos + rest + 1u > dst_cap) return -2;
            memcpy(dst + pos, p, rest);
            pos += rest;
            break;
        }
        size_t chunk = (size_t)(hit - p);
        if (pos + chunk + rlen + 1u > dst_cap) return -2;
        memcpy(dst + pos, p, chunk);
        pos += chunk;
        memcpy(dst + pos, rep, rlen);
        pos += rlen;
        p = hit + plen;
    }
    dst[pos] = '\0';
    return 0;
}

int wubu_guard_apply_text(const WuBuGuardPolicy *policy,
                          const char *in,
                          char *out,
                          size_t out_cap,
                          WuBuGuardDecision *out_decision)
{
    if (!policy || !in || !out || out_cap == 0u) return -1;
    if (wubu_guard_policy_validate(policy) != 0) return -2;

    WuBuGuardSubject subject;
    int rc = wubu_guard_subject_from_text(policy, in, 0.0, &subject);
    if (rc != 0) return rc;
    WuBuGuardDecision decision;
    rc = wubu_guard_evaluate(policy, &subject, &decision);
    if (rc != 0) return rc;

    if (!policy->enforce) {
        if (wubu_ge_copy(out, out_cap, in) != 0) return -1;
        if (out_decision) *out_decision = decision;
        return 0;
    }

    char *cur = (char *)malloc(out_cap);
    char *tmp = (char *)malloc(out_cap);
    if (!cur || !tmp) {
        free(cur);
        free(tmp);
        return -3;
    }
    if (wubu_ge_copy(cur, out_cap, in) != 0) {
        free(cur);
        free(tmp);
        return -1;
    }
    bool blocked = (decision.action == WUBU_GUARD_BLOCK);
    for (uint32_t i = 0u; i < policy->n_rails; i++) {
        const WuBuGuardRail *r = &policy->rails[i];
        if (!r->enabled || r->kind != WUBU_GUARD_RAIL_LEXICAL) continue;
        if (r->action == WUBU_GUARD_REWRITE) {
            rc = wubu_guard_replace_all(cur, r->pattern, r->rewrite, tmp, out_cap);
            if (rc != 0) {
                free(cur);
                free(tmp);
                return rc;
            }
            char *swap = cur;
            cur = tmp;
            tmp = swap;
        } else if (r->action == WUBU_GUARD_BLOCK) {
            if (strstr(cur, r->pattern) != NULL) blocked = true;
        }
    }
    if (blocked) {
        out[0] = '\0';
    } else if (wubu_ge_copy(out, out_cap, cur) != 0) {
        free(cur);
        free(tmp);
        return -1;
    }
    if (out_decision) *out_decision = decision;
    free(cur);
    free(tmp);
    return 0;
}

int wubu_guard_check_expectation(const WuBuGuardPolicy *policy,
                                 const WuBuGuardSubject *subject,
                                 WuBuGuardAction expected_action,
                                 char *message,
                                 size_t message_cap)
{
    if (!policy || !subject) return -1;
    WuBuGuardDecision dec;
    int rc = wubu_guard_evaluate(policy, subject, &dec);
    if (rc != 0) {
        if (message && message_cap) {
            snprintf(message, message_cap,
                     "GUARD_FIXTURE_ERROR: evaluation failed rc=%d", rc);
        }
        return -1;
    }
    if (dec.action != expected_action) {
        const char *got = dec.action == WUBU_GUARD_BLOCK ? "block"
                        : dec.action == WUBU_GUARD_REWRITE ? "rewrite" : "allow";
        const char *want = expected_action == WUBU_GUARD_BLOCK ? "block"
                         : expected_action == WUBU_GUARD_REWRITE ? "rewrite" : "allow";
        if (message && message_cap) {
            snprintf(message, message_cap,
                     "GUARD_FIXTURE_FAIL: expected %s got %s (enforce=%d rail=%d radius=%.4f)",
                     want, got, policy->enforce ? 1 : 0, (int)dec.rail_index, dec.radius);
        }
        return 1;
    }
    if (message && message_cap) message[0] = '\0';
    return 0;
}

int wubu_nemo_generate_guarded(const WuBuModel *model,
                               const WuBuGuardPolicy *policy,
                               const char *prompt,
                               uint32_t max_new_tokens,
                               double temperature,
                               double top_p,
                               uint64_t seed,
                               char *out_buf,
                               size_t out_cap,
                               double *out_tok_per_sec,
                               WuBuGuardDecision *out_decision,
                               WuBuGuardReport *out_report)
{
    if (!model || !prompt || !out_buf || out_cap == 0u) return -1;
    WuBuGuardReport report;
    wubu_guard_report_init(&report);
    WuBuGuardDecision decision;
    memset(&decision, 0, sizeof(decision));
    decision.action = WUBU_GUARD_ALLOW;
    decision.rail_index = -1;
    decision.rail_kind = UINT32_MAX;

    char *raw = (char *)malloc(out_cap);
    if (!raw) return -3;
    int rc = wubu_generate(model, prompt, (int)max_new_tokens, temperature, top_p, seed,
                           raw, out_cap, out_tok_per_sec);
    if (rc != 0) {
        free(raw);
        return rc;
    }
    size_t plen = strlen(prompt);
    const char *gen = raw + (plen < out_cap ? plen : out_cap - 1u);
    size_t gen_len = strlen(gen);

    if (!policy || !policy->enforce) {
        if (plen + gen_len + 1u > out_cap) {
            free(raw);
            return -2;
        }
        memcpy(out_buf, raw, plen + gen_len + 1u);
        report.samples = 1u;
        report.allowed = (gen_len > 0u) ? 1u : 0u;
        report.finite = true;
        if (out_decision) *out_decision = decision;
        if (out_report) *out_report = report;
        free(raw);
        return 0;
    }

    double bn2 = 0.0;
    bool has_bn2 = false;
    if (plen > 0u) {
        double probed = 0.0;
        if (wubu_probe_geometric_bn2(model, (const uint8_t *)prompt, plen, &probed) == 0 &&
            isfinite(probed) && probed >= 0.0) {
            bn2 = probed;
            has_bn2 = true;
        }
    }

    WuBuGuardSubject subject;
    rc = wubu_guard_subject_from_text(policy, gen, bn2, &subject);
    if (rc != 0) {
        free(raw);
        return rc;
    }
    if (!has_bn2) subject.has_max_bn2 = false;
    rc = wubu_guard_evaluate(policy, &subject, &decision);
    if (rc != 0) {
        free(raw);
        return rc;
    }

    char *safe = (char *)malloc(out_cap);
    if (!safe) {
        free(raw);
        return -3;
    }
    size_t safe_cap = gen_len + 1u;
    if (safe_cap < 16u) safe_cap = 16u;
    if (safe_cap > out_cap) safe_cap = out_cap;
    /* The rewrite buffer may be shorter than the full output buffer; cap it
     * by the guard text capacity only when the caller passed a tiny buffer. */
    for (size_t i = 0u; i < safe_cap; i++) safe[i] = '\0';
    rc = wubu_guard_apply_text(policy, gen, safe, safe_cap, NULL);
    if (rc != 0) {
        free(raw);
        free(safe);
        return rc;
    }
    report.samples = 1u;
    report.finite = true;
    if (decision.action == WUBU_GUARD_BLOCK) {
        safe[0] = '\0';
        report.blocked = 1u;
        report.rail_trips = 1u;
    } else if (decision.action == WUBU_GUARD_REWRITE) {
        report.rewritten = 1u;
        report.rail_trips = 1u;
    } else {
        report.allowed = (gen_len > 0u) ? 1u : 0u;
    }
    if (decision.action != WUBU_GUARD_ALLOW) {
        report.rail_trips = 1u;
    }

    size_t slen = strlen(safe);
    if (plen + slen + 1u > out_cap) {
        free(raw);
        free(safe);
        return -2;
    }
    memcpy(out_buf, prompt, plen);
    memcpy(out_buf + plen, safe, slen);
    out_buf[plen + slen] = '\0';
    if (out_decision) *out_decision = decision;
    if (out_report) *out_report = report;
    free(raw);
    free(safe);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Switchyard Multi-Shell Router                                             */
/* ------------------------------------------------------------------------- */

void wubu_switchyard_reset(WuBuSwitchyard *sy,
                           double latency_budget_ms,
                           uint32_t allowed_backends)
{
    if (!sy) return;
    memset(sy, 0, sizeof(*sy));
    sy->latency_budget_ms = latency_budget_ms;
    sy->min_pressure = 0.0;
    sy->max_pressure = 1.0;
    sy->allowed_backends = allowed_backends;
    sy->pressure_weight = 1.0;
    sy->latency_weight = 1.0;
    sy->overload_penalty = 4.0;
    sy->require_within_budget = true;
}

int wubu_switchyard_add_shell(WuBuSwitchyard *sy, const WuBuSwitchShell *shell)
{
    if (!sy || !shell || sy->n_shells >= WUBU_SWITCHYARD_MAX_SHELLS) return -1;
    if (shell->depth == 0u || shell->loops == 0u) return -2;
    if (!isfinite(shell->base_latency_ms) || shell->base_latency_ms < 0.0) return -2;
    if (!isfinite(shell->latency_per_loop_ms) || shell->latency_per_loop_ms < 0.0) return -2;
    if (!isfinite(shell->latency_per_depth_ms) || shell->latency_per_depth_ms < 0.0) return -2;
    if (!isfinite(shell->latency_per_pressure_ms) ||
        shell->latency_per_pressure_ms < 0.0) return -2;
    if (!isfinite(shell->pressure_capacity) || shell->pressure_capacity < 0.0) return -2;
    sy->shells[sy->n_shells] = *shell;
    sy->n_shells++;
    return 0;
}

static double wubu_switchyard_estimate_latency(const WuBuSwitchShell *sh, double pressure)
{
    return sh->base_latency_ms
         + (double)sh->loops * sh->latency_per_loop_ms
         + (double)sh->depth * sh->latency_per_depth_ms
         + pressure * sh->latency_per_pressure_ms;
}

static double wubu_switchyard_score(const WuBuSwitchyard *sy,
                                    const WuBuSwitchShell *sh,
                                    double pressure,
                                    double est_ms,
                                    double budget_ms)
{
    double overload = pressure > sh->pressure_capacity
                    ? pressure - sh->pressure_capacity : 0.0;
    double fit = fabs(pressure - sh->pressure_capacity);
    double lat_frac = budget_ms > 0.0 ? est_ms / budget_ms : 0.0;
    return (overload * sy->overload_penalty + fit) * sy->pressure_weight
         + lat_frac * sy->latency_weight;
}

int wubu_switchyard_route(const WuBuSwitchyard *sy,
                          const WuBuSwitchRequest *req,
                          WuBuSwitchDecision *out)
{
    if (!sy || !req || !out) return -1;
    if (!isfinite(sy->latency_budget_ms) || sy->latency_budget_ms <= 0.0) return -2;
    if (!isfinite(sy->min_pressure) || !isfinite(sy->max_pressure) ||
        sy->min_pressure > sy->max_pressure) return -2;
    if (!isfinite(req->pressure)) return -2;
    if (!isfinite(sy->pressure_weight) || sy->pressure_weight < 0.0 ||
        !isfinite(sy->latency_weight) || sy->latency_weight < 0.0 ||
        !isfinite(sy->overload_penalty) || sy->overload_penalty < 0.0) return -2;

    memset(out, 0, sizeof(*out));
    out->shell_index = UINT32_MAX;
    out->shell_id = UINT32_MAX;
    out->pressure = wubu_ge_clamp(req->pressure, sy->min_pressure, sy->max_pressure);
    out->within_budget = false;

    double budget = (isfinite(req->latency_budget_ms) && req->latency_budget_ms > 0.0)
                  ? req->latency_budget_ms : sy->latency_budget_ms;
    if (!isfinite(budget) || budget <= 0.0) return -2;
    uint32_t backend_mask = req->allowed_backends ? req->allowed_backends
                                                  : sy->allowed_backends;

    double best_score = INFINITY;
    double best_latency = INFINITY;
    uint32_t best_index = UINT32_MAX;
    double fallback_score = INFINITY;
    double fallback_latency = INFINITY;
    uint32_t fallback_index = UINT32_MAX;

    for (uint32_t i = 0u; i < sy->n_shells; i++) {
        const WuBuSwitchShell *sh = &sy->shells[i];
        if (!sh->enabled) continue;
        if (sh->backend >= 32u) continue;
        if (backend_mask != 0u && (backend_mask & (1u << sh->backend)) == 0u) continue;
        if (req->requested_tokens > sh->max_context) continue;

        double est = wubu_switchyard_estimate_latency(sh, out->pressure);
        if (!isfinite(est) || est < 0.0) continue;
        double score = wubu_switchyard_score(sy, sh, out->pressure, est, budget);
        bool within = est <= budget;

        if (within) {
            bool better = false;
            if (best_index == UINT32_MAX) {
                better = true;
            } else if (score < best_score) {
                better = true;
            } else if (score == best_score && est < best_latency) {
                better = true;
            } else if (score == best_score && est == best_latency &&
                       sh->depth < sy->shells[best_index].depth) {
                better = true;
            } else if (score == best_score && est == best_latency &&
                       sh->depth == sy->shells[best_index].depth &&
                       sh->loops < sy->shells[best_index].loops) {
                better = true;
            } else if (score == best_score && est == best_latency &&
                       sh->depth == sy->shells[best_index].depth &&
                       sh->loops == sy->shells[best_index].loops &&
                       sh->backend < sy->shells[best_index].backend) {
                better = true;
            }
            if (better) {
                best_score = score;
                best_latency = est;
                best_index = i;
            }
        }
        if (fallback_index == UINT32_MAX || est < fallback_latency ||
            (est == fallback_latency && score < fallback_score)) {
            fallback_score = score;
            fallback_latency = est;
            fallback_index = i;
        }
    }

    if (best_index == UINT32_MAX) {
        if (fallback_index == UINT32_MAX) {
            snprintf(out->reason, sizeof(out->reason), "no-eligible-shell");
            return -3;
        }
        if (sy->require_within_budget) {
            out->estimated_latency_ms = fallback_latency;
            snprintf(out->reason, sizeof(out->reason), "budget-exceeded");
            return -4;
        }
        const WuBuSwitchShell *sh = &sy->shells[fallback_index];
        out->shell_index = fallback_index;
        out->shell_id = sh->id;
        out->depth = sh->depth;
        out->loops = sh->loops;
        out->backend = sh->backend;
        out->estimated_latency_ms = fallback_latency;
        out->score = fallback_score;
        out->within_budget = false;
        snprintf(out->reason, sizeof(out->reason), "over-budget-fallback");
        return 0;
    }

    const WuBuSwitchShell *sh = &sy->shells[best_index];
    out->shell_index = best_index;
    out->shell_id = sh->id;
    out->depth = sh->depth;
    out->loops = sh->loops;
    out->backend = sh->backend;
    out->estimated_latency_ms = best_latency;
    out->score = best_score;
    out->within_budget = true;
    snprintf(out->reason, sizeof(out->reason), "pressure-fit");
    return 0;
}

int wubu_switchyard_check_decision(const WuBuSwitchyard *sy,
                                   const WuBuSwitchRequest *req,
                                   const WuBuSwitchDecision *decision,
                                   char *message,
                                   size_t message_cap)
{
    if (!sy || !req || !decision) return -1;
    double budget = (isfinite(req->latency_budget_ms) && req->latency_budget_ms > 0.0)
                  ? req->latency_budget_ms : sy->latency_budget_ms;
    if (decision->shell_index == UINT32_MAX ||
        decision->shell_index >= sy->n_shells) {
        if (message && message_cap) {
            snprintf(message, message_cap,
                     "SWITCH_FIXTURE_FAIL: decision has no eligible shell (%s)",
                     decision->reason);
        }
        return 1;
    }
    if (!isfinite(decision->estimated_latency_ms) || decision->estimated_latency_ms < 0.0) {
        if (message && message_cap) {
            snprintf(message, message_cap,
                     "SWITCH_FIXTURE_FAIL: non-finite estimated latency");
        }
        return 1;
    }
    if (!decision->within_budget || decision->estimated_latency_ms > budget) {
        if (message && message_cap) {
            snprintf(message, message_cap,
                     "SWITCH_FIXTURE_FAIL: latency %.4fms exceeds budget %.4fms",
                     decision->estimated_latency_ms, budget);
        }
        return 1;
    }
    if (message && message_cap) message[0] = '\0';
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Lens Manifold Telemetry                                                   */
/* ------------------------------------------------------------------------- */

void wubu_lens_snapshot_init(WuBuLensSnapshot *snap)
{
    if (!snap) return;
    memset(snap, 0, sizeof(*snap));
}

int wubu_lens_validate(const WuBuLensSnapshot *snap,
                       char *err,
                       size_t err_cap)
{
    if (err && err_cap) err[0] = '\0';
    if (!snap) {
        if (err && err_cap) snprintf(err, err_cap, "lens: null snapshot");
        return -1;
    }
    if (snap->shell_count > WUBU_LENS_MAX_SHELLS) {
        if (err && err_cap) snprintf(err, err_cap, "lens: shell_count out of range");
        return -3;
    }
    const double fields[] = {
        snap->max_bn2, snap->effective_rank, snap->entropy, snap->token_latency_ms
    };
    const char *names[] = { "max_bn2", "effective_rank", "entropy", "token_latency_ms" };
    for (size_t i = 0u; i < sizeof(fields) / sizeof(fields[0]); i++) {
        if (!isfinite(fields[i])) {
            if (err && err_cap) {
                snprintf(err, err_cap, "lens: non-finite telemetry field %s", names[i]);
            }
            return -2;
        }
    }
    if (snap->max_bn2 < 0.0 || snap->effective_rank < 0.0 ||
        snap->entropy < 0.0 || snap->token_latency_ms < 0.0) {
        if (err && err_cap) {
            snprintf(err, err_cap, "lens: negative telemetry field");
        }
        return -3;
    }
    for (uint32_t i = 0u; i < snap->shell_count; i++) {
        if (!isfinite(snap->curvature[i])) {
            if (err && err_cap) {
                snprintf(err, err_cap, "lens: non-finite curvature[%u]", i);
            }
            return -2;
        }
        if (snap->curvature[i] < 0.0) {
            if (err && err_cap) {
                snprintf(err, err_cap, "lens: negative curvature[%u]", i);
            }
            return -3;
        }
    }
    return 0;
}

int wubu_lens_capture(const WuBuModel *model,
                      const uint8_t *probe,
                      size_t probe_len,
                      const WuBuGuardReport *guard,
                      double token_latency_ms,
                      WuBuLensSnapshot *out)
{
    if (!model || !probe || probe_len == 0u || !out) return -1;
    wubu_lens_snapshot_init(out);

    double bn2 = 0.0;
    int rc = wubu_probe_geometric_bn2(model, probe, probe_len, &bn2);
    if (rc != 0 || !isfinite(bn2) || bn2 < 0.0) return -2;
    out->max_bn2 = bn2;

    uint32_t nl = model->cfg.n_layers;
    if (nl > WUBU_LENS_MAX_SHELLS) nl = WUBU_LENS_MAX_SHELLS;
    out->shell_count = nl;
    for (uint32_t l = 0u; l < nl; l++) {
        double c = wubu_layer_curvature(model, l);
        if (!isfinite(c) || c < 0.0) return -2;
        out->curvature[l] = c;
    }

    float logits[WUBU_MODEL_VOCAB];
    memset(logits, 0, sizeof(logits));
    uint32_t loops = model->cfg.n_loops ? model->cfg.n_loops : 1u;
    rc = wubu_seq_logits(model, probe, probe_len, loops, logits);
    if (rc != 0) return -3;

    uint32_t V = model->cfg.vocab_size;
    if (V == 0u || V > WUBU_MODEL_VOCAB) V = WUBU_MODEL_VOCAB;
    double mx = -DBL_MAX;
    uint32_t finite_logits = 0u;
    for (uint32_t v = 0u; v < V; v++) {
        if (!isfinite(logits[v])) continue;
        finite_logits++;
        if ((double)logits[v] > mx) mx = (double)logits[v];
    }
    if (finite_logits == 0u) return -2;
    double sum = 0.0;
    for (uint32_t v = 0u; v < V; v++) {
        if (!isfinite(logits[v])) continue;
        double e = exp((double)logits[v] - mx);
        if (isfinite(e) && e >= 0.0) sum += e;
    }
    if (!isfinite(sum) || sum <= 0.0) return -2;
    double entropy = 0.0;
    for (uint32_t v = 0u; v < V; v++) {
        if (!isfinite(logits[v])) continue;
        double e = exp((double)logits[v] - mx);
        if (!isfinite(e) || e <= 0.0) continue;
        double p = e / sum;
        if (p > 0.0) entropy -= p * log(p);
    }
    if (!isfinite(entropy) || entropy < 0.0) return -2;
    out->entropy = entropy;
    out->effective_rank = exp(entropy);
    if (!isfinite(out->effective_rank) || out->effective_rank < 0.0) return -2;

    out->token_latency_ms = isfinite(token_latency_ms) && token_latency_ms >= 0.0
                          ? token_latency_ms : 0.0;
    out->step = model->step;
    out->tokens_seen = model->tokens_seen;
    if (guard) {
        out->guard_blocks = guard->blocked;
        out->guard_rewrites = guard->rewritten;
    }
    return wubu_lens_validate(out, NULL, 0u) == 0 ? 0 : -2;
}

int wubu_lens_to_json(const WuBuLensSnapshot *snap,
                      char *buf,
                      size_t cap,
                      char *err,
                      size_t err_cap)
{
    if (!buf || cap == 0u) return -1;
    buf[0] = '\0';
    int rc = wubu_lens_validate(snap, err, err_cap);
    if (rc != 0) return rc;

    size_t pos = 0u;
    int n = snprintf(buf + pos, cap - pos,
                     "{\"schema\":\"wubu.lens.snapshot\",\"max_bn2\":%.6f,"
                     "\"shell_count\":%u,\"curvature\":[",
                     snap->max_bn2, snap->shell_count);
    if (n < 0 || (size_t)n >= cap - pos) return -4;
    pos += (size_t)n;
    for (uint32_t i = 0u; i < snap->shell_count; i++) {
        n = snprintf(buf + pos, cap - pos, "%s%.6f", i ? "," : "", snap->curvature[i]);
        if (n < 0 || (size_t)n >= cap - pos) return -4;
        pos += (size_t)n;
    }
    n = snprintf(buf + pos, cap - pos,
                 "],\"effective_rank\":%.6f,\"entropy\":%.6f,"
                 "\"token_latency_ms\":%.6f,\"step\":%llu,\"tokens_seen\":%llu,"
                 "\"guard_blocks\":%llu,\"guard_rewrites\":%llu,\"finite\":true}",
                 snap->effective_rank, snap->entropy, snap->token_latency_ms,
                 (unsigned long long)snap->step,
                 (unsigned long long)snap->tokens_seen,
                 (unsigned long long)snap->guard_blocks,
                 (unsigned long long)snap->guard_rewrites);
    if (n < 0 || (size_t)n >= cap - pos) return -4;
    return 0;
}

int wubu_lens_write_json(const char *path,
                         const WuBuLensSnapshot *snap,
                         char *err,
                         size_t err_cap)
{
    if (!path || !snap) return -1;
    char buf[2048];
    int rc = wubu_lens_to_json(snap, buf, sizeof(buf), err, err_cap);
    if (rc != 0) return rc;
    if (strcmp(path, "-") == 0) {
        if (fputs(buf, stdout) < 0) return -5;
        if (fputc('\n', stdout) == EOF) return -5;
        return 0;
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        if (err && err_cap) snprintf(err, err_cap, "lens: cannot open %s", path);
        return -5;
    }
    size_t len = strlen(buf);
    if (fwrite(buf, 1u, len, fp) != len || fputc('\n', fp) == EOF) {
        fclose(fp);
        return -5;
    }
    if (fclose(fp) != 0) return -5;
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Trace Compass (hyperbolic rollout failure clustering)                     */
/* ------------------------------------------------------------------------- */

void wubu_trace_cfg_default(WuBuTraceCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->curvature = 1.0;
    cfg->distance_threshold = 0.5;
    cfg->max_clusters = 8u;
    cfg->max_iterations = 8u;
    cfg->feature_scale = 1.0;
    cfg->max_radius = 0.8;
}

int wubu_trace_hyp_distance(const double *a,
                            const double *b,
                            uint32_t dim,
                            double curvature,
                            double *out_distance)
{
    if (!a || !b || !out_distance) return -1;
    if (dim == 0u || dim > WUBU_TRACE_MAX_FEATURES) return -2;
    if (!isfinite(curvature) || curvature <= 0.0) return -2;
    double na2 = 0.0, nb2 = 0.0, d2 = 0.0;
    for (uint32_t d = 0u; d < dim; d++) {
        if (!isfinite(a[d]) || !isfinite(b[d])) return -2;
        na2 += a[d] * a[d];
        nb2 += b[d] * b[d];
        double diff = a[d] - b[d];
        d2 += diff * diff;
    }
    double denom = (1.0 - curvature * na2) * (1.0 - curvature * nb2);
    if (!(denom > 0.0) || !isfinite(denom)) return -2;
    double arg = 1.0 + 2.0 * curvature * d2 / denom;
    if (!isfinite(arg)) return -2;
    if (arg < 1.0) arg = 1.0;
    double dist = acosh(arg) / sqrt(curvature);
    if (!isfinite(dist) || dist < 0.0) return -2;
    *out_distance = dist;
    return 0;
}

int wubu_trace_embed_features(const WuBuTraceCfg *cfg,
                               const double *features,
                               uint32_t feature_count,
                               uint32_t coord_dim,
                               double *out_coords)
{
    if (!cfg || !features || !out_coords) return -1;
    if (feature_count == 0u || coord_dim == 0u || coord_dim > WUBU_TRACE_MAX_FEATURES) {
        return -2;
    }
    if (!isfinite(cfg->curvature) || cfg->curvature <= 0.0) return -2;
    if (!isfinite(cfg->feature_scale) || cfg->feature_scale <= 0.0) return -2;
    if (!isfinite(cfg->max_radius) || cfg->max_radius <= 0.0) return -2;

    double norm2 = 0.0;
    for (uint32_t d = 0u; d < coord_dim; d++) {
        if (!isfinite(features[d % feature_count])) return -2;
        double v = tanh(features[d % feature_count] * cfg->feature_scale);
        out_coords[d] = v;
        norm2 += v * v;
    }
    double norm = sqrt(norm2);
    if (norm > cfg->max_radius && norm > 0.0) {
        double scale = cfg->max_radius / norm;
        for (uint32_t d = 0u; d < coord_dim; d++) out_coords[d] *= scale;
        norm = cfg->max_radius;
    }
    if (cfg->curvature * norm * norm >= 1.0) return -3;
    return 0;
}

static int wubu_trace_validate_point(const WuBuTracePoint *pt, uint32_t expected_dim,
                                     double curvature)
{
    if (!pt) return -1;
    if (pt->coord_dim != expected_dim || expected_dim == 0u ||
        expected_dim > WUBU_TRACE_MAX_FEATURES) return -2;
    double n2 = 0.0;
    for (uint32_t d = 0u; d < expected_dim; d++) {
        if (!isfinite(pt->coords[d])) return -2;
        n2 += pt->coords[d] * pt->coords[d];
    }
    if (!(curvature * n2 < 1.0)) return -2;
    return 0;
}

static void wubu_trace_medoid(const WuBuTracePoint *points,
                              const size_t *order,
                              size_t n,
                              const int *assign,
                              uint32_t cluster,
                              uint32_t dim,
                              double curvature,
                              double *out_centroid,
                              uint32_t *out_members)
{
    uint32_t members = 0u;
    uint64_t best_id = UINT64_MAX;
    int best_member = -1;
    double best_sum = INFINITY;
    for (size_t oi = 0u; oi < n; oi++) {
        size_t i = order[oi];
        if (assign[i] != (int)cluster) continue;
        double sum = 0.0;
        for (size_t oj = 0u; oj < n; oj++) {
            size_t j = order[oj];
            if (assign[j] != (int)cluster) continue;
            double dval = 0.0;
            if (wubu_trace_hyp_distance(points[i].coords, points[j].coords,
                                        dim, curvature, &dval) != 0) {
                dval = INFINITY;
            }
            sum += dval;
        }
        members++;
        if (best_member < 0 || sum < best_sum ||
            (sum == best_sum && (uint64_t)points[i].id < best_id)) {
            best_sum = sum;
            best_member = (int)i;
            best_id = (uint64_t)points[i].id;
        }
    }
    if (out_members) *out_members = members;
    if (best_member >= 0) {
        memcpy(out_centroid, points[best_member].coords, (size_t)dim * sizeof(double));
    }
}

int wubu_trace_cluster(const WuBuTraceCfg *cfg,
                       const WuBuTracePoint *points,
                       size_t n_points,
                       WuBuTraceResult *out)
{
    if (!cfg || !out) return -1;
    if (n_points > WUBU_TRACE_MAX_POINTS) return -3;
    if (!isfinite(cfg->curvature) || cfg->curvature <= 0.0) return -2;
    if (!isfinite(cfg->distance_threshold) || cfg->distance_threshold < 0.0) return -2;
    if (cfg->max_clusters == 0u || cfg->max_clusters > WUBU_TRACE_MAX_CLUSTERS) return -2;
    if (cfg->max_iterations > 1024u) return -2;
    memset(out, 0, sizeof(*out));
    out->total_points = (uint32_t)n_points;
    if (n_points == 0u) return 0;
    if (!points) return -1;

    uint32_t dim = points[0].coord_dim;
    for (size_t i = 0u; i < n_points; i++) {
        int rc = wubu_trace_validate_point(&points[i], dim, cfg->curvature);
        if (rc != 0) return rc;
    }

    size_t order[WUBU_TRACE_MAX_POINTS];
    for (size_t i = 0u; i < n_points; i++) order[i] = i;
    for (size_t i = 1u; i < n_points; i++) {
        size_t key = order[i];
        size_t j = i;
        while (j > 0u && points[order[j - 1u]].id > points[key].id) {
            order[j] = order[j - 1u];
            j--;
        }
        order[j] = key;
    }

    double cent[WUBU_TRACE_MAX_CLUSTERS][WUBU_TRACE_MAX_FEATURES];
    int assign[WUBU_TRACE_MAX_POINTS];
    memset(cent, 0, sizeof(cent));
    for (size_t i = 0u; i < n_points; i++) assign[i] = -1;

    uint32_t nclusters = 0u;
    for (size_t oi = 0u; oi < n_points; oi++) {
        size_t i = order[oi];
        int nearest = -1;
        double best = INFINITY;
        for (uint32_t c = 0u; c < nclusters; c++) {
            double dval = 0.0;
            if (wubu_trace_hyp_distance(points[i].coords, cent[c], dim,
                                        cfg->curvature, &dval) != 0) return -2;
            if (dval < best) {
                best = dval;
                nearest = (int)c;
            }
        }
        if (nearest >= 0 && best <= cfg->distance_threshold) {
            assign[i] = nearest;
        } else if (nclusters < cfg->max_clusters) {
            uint32_t c = nclusters++;
            memcpy(cent[c], points[i].coords, (size_t)dim * sizeof(double));
            assign[i] = (int)c;
        } else {
            assign[i] = nearest;
        }
    }

    for (uint32_t iter = 0u; iter < cfg->max_iterations; iter++) {
        for (uint32_t c = 0u; c < nclusters; c++) {
            double medoid[WUBU_TRACE_MAX_FEATURES];
            uint32_t members = 0u;
            memset(medoid, 0, sizeof(medoid));
            wubu_trace_medoid(points, order, n_points, assign, c, dim,
                              cfg->curvature, medoid, &members);
            if (members > 0u) memcpy(cent[c], medoid, (size_t)dim * sizeof(double));
        }
        bool changed = false;
        for (size_t oi = 0u; oi < n_points; oi++) {
            size_t i = order[oi];
            int nearest = 0;
            double best = INFINITY;
            for (uint32_t c = 0u; c < nclusters; c++) {
                double dval = 0.0;
                if (wubu_trace_hyp_distance(points[i].coords, cent[c], dim,
                                            cfg->curvature, &dval) != 0) return -2;
                if (dval < best) {
                    best = dval;
                    nearest = (int)c;
                }
            }
            if (assign[i] != nearest) {
                assign[i] = nearest;
                changed = true;
            }
        }
        if (!changed) break;
    }

    for (uint32_t c = 0u; c < nclusters; c++) {
        double medoid[WUBU_TRACE_MAX_FEATURES];
        uint32_t members = 0u;
        memset(medoid, 0, sizeof(medoid));
        wubu_trace_medoid(points, order, n_points, assign, c, dim,
                          cfg->curvature, medoid, &members);
        if (members == 0u) continue;
        memcpy(cent[c], medoid, (size_t)dim * sizeof(double));

        double sum_radius = 0.0;
        double max_radius = 0.0;
        uint32_t dominant_error = 0u;
        uint32_t dominant_count = 0u;
        uint64_t dominant_id = UINT64_MAX;
        for (size_t oi = 0u; oi < n_points; oi++) {
            size_t i = order[oi];
            if (assign[i] != (int)c) continue;
            double dval = 0.0;
            if (wubu_trace_hyp_distance(points[i].coords, cent[c], dim,
                                        cfg->curvature, &dval) != 0) return -2;
            sum_radius += dval;
            if (dval > max_radius) max_radius = dval;
            uint32_t ec = points[i].error_code;
            uint32_t eq = 0u;
            for (size_t oj = 0u; oj < n_points; oj++) {
                size_t j = order[oj];
                if (assign[j] == (int)c && points[j].error_code == ec) eq++;
            }
            if (eq > dominant_count ||
                (eq == dominant_count && (uint64_t)ec < dominant_id)) {
                dominant_count = eq;
                dominant_error = ec;
                dominant_id = (uint64_t)ec;
            }
        }
        WuBuTraceCluster *cl = &out->clusters[out->n_clusters];
        memset(cl, 0, sizeof(*cl));
        memcpy(cl->centroid, cent[c], (size_t)dim * sizeof(double));
        cl->coord_dim = dim;
        cl->count = members;
        cl->dominant_error = dominant_error;
        cl->mean_radius = sum_radius / (double)members;
        cl->max_radius = max_radius;
        out->n_clusters++;
    }
    out->assigned_points = (uint32_t)n_points;
    return 0;
}


/* ------------------------------------------------------------------------- */
/* Evaluator + Eval-Author                                                   */
/* ------------------------------------------------------------------------- */

void wubu_eval_cfg_default(WuBuEvalCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->case_insensitive = true;
    cfg->trim_whitespace = true;
    cfg->numeric_tol = 1e-6;
}

typedef struct {
    const char *s;
    size_t      len;
    size_t      pos;
} WuBuJsonCursor;

static void wubu_json_skip_ws(WuBuJsonCursor *c)
{
    while (c->pos < c->len) {
        char ch = c->s[c->pos];
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') c->pos++;
        else break;
    }
}

static int wubu_json_hex_digit(char ch)
{
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

static int wubu_json_parse_string(WuBuJsonCursor *c, char *out, size_t cap)
{
    wubu_json_skip_ws(c);
    if (c->pos >= c->len || c->s[c->pos] != '"') return -1;
    c->pos++;
    size_t w = 0u;
    while (c->pos < c->len) {
        unsigned char ch = (unsigned char)c->s[c->pos++];
        if (ch == '"') {
            if (out && cap > 0u) out[w] = '\0';
            return 0;
        }
        if (ch < 0x20u) return -2;
        if (ch == '\\') {
            if (c->pos >= c->len) return -2;
            char esc = c->s[c->pos++];
            char decoded;
            switch (esc) {
                case '"':  decoded = '"';  break;
                case '\\': decoded = '\\'; break;
                case '/':  decoded = '/';  break;
                case 'b':  decoded = '\b'; break;
                case 'f':  decoded = '\f'; break;
                case 'n':  decoded = '\n'; break;
                case 'r':  decoded = '\r'; break;
                case 't':  decoded = '\t'; break;
                case 'u': {
                    if (c->pos + 4u > c->len) return -2;
                    int code = 0;
                    for (uint32_t k = 0u; k < 4u; k++) {
                        int d = wubu_json_hex_digit(c->s[c->pos + k]);
                        if (d < 0) return -2;
                        code = (code << 4) | d;
                    }
                    c->pos += 4u;
                    decoded = (code >= 0x20 && code < 0x7f) ? (char)code : '?';
                    break;
                }
                default: return -2;
            }
            if (out && cap > 0u && w + 1u < cap) out[w++] = decoded;
            continue;
        }
        if (out && cap > 0u && w + 1u < cap) out[w++] = (char)ch;
    }
    return -2;
}

static int wubu_json_skip_compound(WuBuJsonCursor *c)
{
    char open = c->s[c->pos];
    char close = open == '{' ? '}' : ']';
    int depth = 0;
    while (c->pos < c->len) {
        char ch = c->s[c->pos];
        if (ch == '"') {
            int rc = wubu_json_parse_string(c, NULL, 0u);
            if (rc != 0) return rc;
            continue;
        }
        c->pos++;
        if (ch == open) depth++;
        else if (ch == close) {
            depth--;
            if (depth == 0) return 0;
        }
    }
    return -2;
}

static int wubu_json_skip_value(WuBuJsonCursor *c)
{
    wubu_json_skip_ws(c);
    if (c->pos >= c->len) return -2;
    char ch = c->s[c->pos];
    if (ch == '"') return wubu_json_parse_string(c, NULL, 0u);
    if (ch == '{' || ch == '[') return wubu_json_skip_compound(c);
    size_t start = c->pos;
    while (c->pos < c->len) {
        char v = c->s[c->pos];
        if (v == ',' || v == '}' || v == ']' || v == ' ' || v == '\t' ||
            v == '\r' || v == '\n') break;
        c->pos++;
    }
    return c->pos > start ? 0 : -2;
}

static int wubu_json_parse_number(WuBuJsonCursor *c, double *out)
{
    wubu_json_skip_ws(c);
    size_t start = c->pos;
    while (c->pos < c->len) {
        char ch = c->s[c->pos];
        if ((ch >= '0' && ch <= '9') || ch == '-' || ch == '+' ||
            ch == '.' || ch == 'e' || ch == 'E') c->pos++;
        else break;
    }
    size_t n = c->pos - start;
    if (n == 0u || n >= 64u) return -2;
    char tmp[64];
    memcpy(tmp, c->s + start, n);
    tmp[n] = '\0';
    char *endp = NULL;
    errno = 0;
    double v = strtod(tmp, &endp);
    if (!endp || *endp != '\0' || errno == ERANGE || !isfinite(v)) return -2;
    if (out) *out = v;
    return 0;
}

static int wubu_json_parse_bool(WuBuJsonCursor *c, bool *out)
{
    wubu_json_skip_ws(c);
    if (c->pos + 4u <= c->len &&
        strncmp(c->s + c->pos, "true", 4) == 0) {
        c->pos += 4u;
        if (out) *out = true;
        return 0;
    }
    if (c->pos + 5u <= c->len &&
        strncmp(c->s + c->pos, "false", 5) == 0) {
        c->pos += 5u;
        if (out) *out = false;
        return 0;
    }
    return -2;
}

int wubu_eval_parse_jsonl_line(const char *line, WuBuEvalRecord *out)
{
    if (!line || !out) return -1;
    memset(out, 0, sizeof(*out));
    WuBuJsonCursor c = { line, strlen(line), 0u };
    wubu_json_skip_ws(&c);
    if (c.pos >= c.len || c.s[c.pos] != '{') return -1;
    c.pos++;
    wubu_json_skip_ws(&c);
    bool saw_expected = false;
    if (c.pos < c.len && c.s[c.pos] == '}') {
        c.pos++;
    } else {
        for (;;) {
            char key[64];
            if (wubu_json_parse_string(&c, key, sizeof(key)) != 0) return -1;
            wubu_json_skip_ws(&c);
            if (c.pos >= c.len || c.s[c.pos] != ':') return -1;
            c.pos++;
            wubu_json_skip_ws(&c);
            if (c.pos >= c.len) return -1;
            if (strcmp(key, "id") == 0) {
                if (wubu_json_parse_string(&c, out->id, sizeof(out->id)) != 0) return -1;
            } else if (strcmp(key, "family") == 0) {
                if (wubu_json_parse_string(&c, out->family, sizeof(out->family)) != 0) return -1;
            } else if (strcmp(key, "prompt") == 0) {
                if (wubu_json_parse_string(&c, out->prompt, sizeof(out->prompt)) != 0) return -1;
            } else if (strcmp(key, "expected") == 0 || strcmp(key, "answer") == 0) {
                if (wubu_json_parse_string(&c, out->expected, sizeof(out->expected)) != 0) return -1;
                saw_expected = true;
            } else if (strcmp(key, "prediction") == 0 || strcmp(key, "output") == 0) {
                if (wubu_json_parse_string(&c, out->prediction, sizeof(out->prediction)) != 0) return -1;
            } else if (strcmp(key, "tags") == 0) {
                if (wubu_json_parse_string(&c, out->tags, sizeof(out->tags)) != 0) return -1;
            } else if (strcmp(key, "difficulty") == 0) {
                if (wubu_json_parse_number(&c, &out->difficulty) != 0) return -1;
            } else if (strcmp(key, "held_out") == 0 || strcmp(key, "heldout") == 0) {
                if (wubu_json_parse_bool(&c, &out->held_out) != 0) return -1;
            } else {
                if (wubu_json_skip_value(&c) != 0) return -1;
            }
            wubu_json_skip_ws(&c);
            if (c.pos >= c.len) return -1;
            if (c.s[c.pos] == ',') {
                c.pos++;
                wubu_json_skip_ws(&c);
                continue;
            }
            if (c.s[c.pos] == '}') {
                c.pos++;
                break;
            }
            return -1;
        }
    }
    wubu_json_skip_ws(&c);
    if (c.pos != c.len) return -1;
    if (out->id[0] == '\0') return -2;
    if (!saw_expected) return -2;
    if (!isfinite(out->difficulty) || out->difficulty < 0.0) out->difficulty = 0.0;
    if (out->difficulty > 1.0) out->difficulty = 1.0;
    return 0;
}

int wubu_eval_load_jsonl(const char *path,
                         WuBuEvalRecord *records,
                         size_t max_records,
                         size_t *out_count)
{
    if (!path || !records || max_records == 0u) return -1;
    if (out_count) *out_count = 0u;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    char line[4096];
    size_t count = 0u;
    int rc = 0;
    while (fgets(line, sizeof(line), fp) != NULL) {
        size_t len = strlen(line);
        while (len > 0u && (line[len - 1u] == '\n' || line[len - 1u] == '\r')) line[--len] = '\0';
        size_t first = 0u;
        while (first < len && (line[first] == ' ' || line[first] == '\t')) first++;
        if (len == 0u || line[first] == '\0' || line[first] == '#') continue;
        if (count >= max_records) {
            rc = -3;
            break;
        }
        int prc = wubu_eval_parse_jsonl_line(line, &records[count]);
        if (prc != 0) {
            rc = -2;
            break;
        }
        count++;
    }
    fclose(fp);
    if (out_count) *out_count = count;
    return rc;
}

static void wubu_eval_trim(const char *in, char *out, size_t cap)
{
    if (!out || cap == 0u) return;
    out[0] = '\0';
    if (!in) return;
    while (*in && isspace((unsigned char)*in)) in++;
    size_t len = strlen(in);
    while (len > 0u && isspace((unsigned char)in[len - 1u])) len--;
    if (len >= cap) len = cap - 1u;
    memcpy(out, in, len);
    out[len] = '\0';
}

static int wubu_eval_parse_number_exact(const char *s, double *out)
{
    if (!s || s[0] == '\0') return -1;
    char *endp = NULL;
    errno = 0;
    double v = strtod(s, &endp);
    if (endp == s || !endp || *endp != '\0' || errno == ERANGE || !isfinite(v)) return -1;
    if (out) *out = v;
    return 0;
}

int wubu_eval_score_records(const WuBuEvalCfg *cfg,
                            const WuBuEvalRecord *records,
                            size_t count,
                            WuBuEvalSummary *out)
{
    if (!cfg || !out) return -1;
    if (count > 0u && !records) return -1;
    if (!isfinite(cfg->numeric_tol) || cfg->numeric_tol < 0.0) return -2;
    memset(out, 0, sizeof(*out));
    out->total = count;
    for (size_t i = 0u; i < count; i++) {
        char exp_buf[WUBU_EVAL_STR_CAP];
        char pred_buf[WUBU_EVAL_STR_CAP];
        const char *exp = records[i].expected;
        const char *pred = records[i].prediction;
        if (cfg->trim_whitespace) {
            wubu_eval_trim(exp, exp_buf, sizeof(exp_buf));
            wubu_eval_trim(pred, pred_buf, sizeof(pred_buf));
            exp = exp_buf;
            pred = pred_buf;
        }
        double en = 0.0;
        double pn = 0.0;
        bool pass = false;
        if (cfg->numeric_tol > 0.0 &&
            wubu_eval_parse_number_exact(exp, &en) == 0 &&
            wubu_eval_parse_number_exact(pred, &pn) == 0) {
            pass = fabs(en - pn) <= cfg->numeric_tol;
        } else if (cfg->case_insensitive) {
            pass = wubu_ge_streq_ci(exp, pred) != 0;
        } else {
            pass = strcmp(exp, pred) == 0;
        }
        if (pass) out->passed++;
        else out->failed++;
        if (records[i].held_out) {
            out->held_out++;
            if (pass) out->held_out_passed++;
        }
    }
    out->mean_score = count > 0u ? (double)out->passed / (double)count : 0.0;
    return 0;
}

void wubu_eval_author_default(WuBuEvalAuthorCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->min_per_family = 2u;
    cfg->min_per_difficulty_bin = 2u;
    cfg->min_held_out = 8u;
    cfg->difficulty_bins = 4u;
    cfg->max_gaps = WUBU_EVAL_MAX_GAPS;
    cfg->seed = 42ULL;
}

typedef struct {
    char     name[WUBU_EVAL_STR_CAP];
    uint32_t count;
    uint32_t held_out;
} WuBuEvalFamilyStat;

static uint32_t wubu_eval_gap_severity(uint32_t observed, uint32_t target)
{
    if (target == 0u || observed >= target) return 1u;
    double ratio = (double)(target - observed) / (double)target;
    if (ratio >= 1.0) return 3u;
    if (ratio >= 0.5) return 2u;
    return 1u;
}

static void wubu_eval_add_gap(WuBuEvalGap *gaps,
                              size_t gap_cap,
                              size_t *gap_count,
                              const char *family,
                              const char *kind,
                              const char *rationale,
                              uint32_t observed,
                              uint32_t target,
                              double difficulty)
{
    if (*gap_count >= gap_cap) return;
    WuBuEvalGap *g = &gaps[*gap_count];
    memset(g, 0, sizeof(*g));
    (void)wubu_ge_copy(g->family, sizeof(g->family), family ? family : "");
    (void)wubu_ge_copy(g->kind, sizeof(g->kind), kind ? kind : "");
    (void)wubu_ge_copy(g->rationale, sizeof(g->rationale), rationale ? rationale : "");
    g->observed = observed;
    g->target = target;
    g->suggested = target > observed ? target - observed : 0u;
    g->difficulty = wubu_ge_clamp(difficulty, 0.0, 1.0);
    g->severity = wubu_eval_gap_severity(observed, target);
    (*gap_count)++;
}

int wubu_eval_author_scan(const WuBuEvalAuthorCfg *cfg,
                          const WuBuEvalRecord *records,
                          size_t count,
                          WuBuEvalGap *gaps,
                          size_t max_gaps,
                          size_t *out_gaps)
{
    if (!cfg || !out_gaps || (max_gaps > 0u && !gaps)) return -1;
    if (count > 0u && !records) return -1;
    if (cfg->difficulty_bins == 0u || cfg->difficulty_bins > 16u) return -2;
    if (max_gaps > WUBU_EVAL_MAX_GAPS) max_gaps = WUBU_EVAL_MAX_GAPS;
    if (cfg->max_gaps < max_gaps) max_gaps = cfg->max_gaps;
    uint32_t total_held_out = 0u;

    WuBuEvalFamilyStat fams[WUBU_EVAL_MAX_FAMILIES];
    uint32_t n_fams = 0u;
    uint32_t bin_counts[16];
    memset(bin_counts, 0, sizeof(bin_counts));
    for (size_t i = 0u; i < count; i++) {
        const char *fname = records[i].family[0] ? records[i].family : "unlabeled";
        uint32_t fi = 0u;
        for (; fi < n_fams; fi++) {
            if (strcmp(fams[fi].name, fname) == 0) break;
        }
        if (fi == n_fams && n_fams < WUBU_EVAL_MAX_FAMILIES) {
            memset(&fams[n_fams], 0, sizeof(fams[n_fams]));
            (void)wubu_ge_copy(fams[n_fams].name, sizeof(fams[n_fams].name), fname);
            n_fams++;
        }
        if (fi < n_fams) {
            fams[fi].count++;
            if (records[i].held_out) {
                fams[fi].held_out++;
                total_held_out++;
            }
        }
        double d = wubu_ge_clamp(records[i].difficulty, 0.0, 1.0);
        uint32_t bin = (uint32_t)(d * (double)cfg->difficulty_bins);
        if (bin >= cfg->difficulty_bins) bin = cfg->difficulty_bins - 1u;
        bin_counts[bin]++;
    }
    for (uint32_t i = 1u; i < n_fams; i++) {
        WuBuEvalFamilyStat key = fams[i];
        uint32_t j = i;
        while (j > 0u && strcmp(fams[j - 1u].name, key.name) > 0) {
            fams[j] = fams[j - 1u];
            j--;
        }
        fams[j] = key;
    }

    size_t gap_count = 0u;
    for (uint32_t fi = 0u; fi < n_fams; fi++) {
        if (fams[fi].count < cfg->min_per_family) {
            char why[WUBU_EVAL_STR_CAP];
            snprintf(why, sizeof(why),
                     "family '%.80s' has %u examples, below the configured minimum of %u",
                     fams[fi].name, fams[fi].count, cfg->min_per_family);
            wubu_eval_add_gap(gaps, max_gaps, &gap_count, fams[fi].name,
                              "family-undercoverage", why, fams[fi].count,
                              cfg->min_per_family, 0.5);
        }
    }
    for (uint32_t b = 0u; b < cfg->difficulty_bins; b++) {
        if (bin_counts[b] < cfg->min_per_difficulty_bin) {
            char why[WUBU_EVAL_STR_CAP];
            double center = ((double)b + 0.5) / (double)cfg->difficulty_bins;
            snprintf(why, sizeof(why),
                     "difficulty bin %u has %u examples, below the configured minimum of %u",
                     b, bin_counts[b], cfg->min_per_difficulty_bin);
            wubu_eval_add_gap(gaps, max_gaps, &gap_count, "*",
                              "difficulty-bin-undercoverage", why, bin_counts[b],
                              cfg->min_per_difficulty_bin, center);
        }
    }
    if (total_held_out < cfg->min_held_out) {
        char why[WUBU_EVAL_STR_CAP];
        snprintf(why, sizeof(why),
                 "held-out split has %u examples, below the configured minimum of %u",
                 total_held_out, cfg->min_held_out);
        wubu_eval_add_gap(gaps, max_gaps, &gap_count, "*",
                          "heldout-undercoverage", why, total_held_out,
                          cfg->min_held_out, 0.5);
    }
    (void)cfg->seed;
    *out_gaps = gap_count;
    return 0;
}

static void wubu_eval_json_escape(const char *src, char *dst, size_t cap)
{
    if (!dst || cap == 0u) return;
    size_t w = 0u;
    if (!src) src = "";
    for (const unsigned char *p = (const unsigned char *)src; *p; p++) {
        char buf[8];
        size_t n = 0u;
        if (*p == '"') { buf[0] = '\\'; buf[1] = '"'; n = 2u; }
        else if (*p == '\\') { buf[0] = '\\'; buf[1] = '\\'; n = 2u; }
        else if (*p == '\n') { buf[0] = '\\'; buf[1] = 'n'; n = 2u; }
        else if (*p == '\r') { buf[0] = '\\'; buf[1] = 'r'; n = 2u; }
        else if (*p == '\t') { buf[0] = '\\'; buf[1] = 't'; n = 2u; }
        else if (*p < 0x20u) {
            snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)*p);
            n = 6u;
        } else { buf[0] = (char)*p; n = 1u; }
        if (w + n + 1u >= cap) break;
        memcpy(dst + w, buf, n);
        w += n;
    }
    dst[w] = '\0';
}

int wubu_eval_author_write_jsonl(const WuBuEvalAuthorCfg *cfg,
                                 const WuBuEvalGap *gaps,
                                 size_t gap_count,
                                 const char *path,
                                 size_t *out_written)
{
    if (!cfg || !path || (gap_count > 0u && !gaps)) return -1;
    if (out_written) *out_written = 0u;
    FILE *fp = strcmp(path, "-") == 0 ? stdout : fopen(path, "wb");
    if (!fp) return -1;
    size_t written = 0u;
    for (size_t i = 0u; i < gap_count; i++) {
        const WuBuEvalGap *g = &gaps[i];
        char fam[WUBU_EVAL_STR_CAP * 2];
        char kind[128];
        char why[WUBU_EVAL_STR_CAP * 2];
        char prompt[WUBU_EVAL_PROMPT_CAP * 2];
        wubu_eval_json_escape(g->family, fam, sizeof(fam));
        wubu_eval_json_escape(g->kind, kind, sizeof(kind));
        wubu_eval_json_escape(g->rationale, why, sizeof(why));
        snprintf(prompt, sizeof(prompt),
                 "Author a new %s example targeting coverage gap %s at difficulty %.3f.",
                 g->family[0] ? g->family : "general", g->kind, g->difficulty);
        char prompt_esc[WUBU_EVAL_PROMPT_CAP * 2];
        wubu_eval_json_escape(prompt, prompt_esc, sizeof(prompt_esc));
        int n = fprintf(fp,
                        "{\"id\":\"gap-%zu\",\"family\":\"%s\",\"kind\":\"%s\","
                        "\"rationale\":\"%s\",\"observed\":%u,\"target\":%u,"
                        "\"suggested\":%u,\"difficulty\":%.6f,\"severity\":%u,"
                        "\"prompt\":\"%s\"}\n",
                        i, fam, kind, why, g->observed, g->target, g->suggested,
                        g->difficulty, g->severity, prompt_esc);
        if (n < 0) {
            if (fp != stdout) fclose(fp);
            return -2;
        }
        written++;
    }
    if (fp != stdout && fclose(fp) != 0) return -2;
    if (out_written) *out_written = written;
    return 0;
}
