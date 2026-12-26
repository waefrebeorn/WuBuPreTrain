/*
 * wubu_rlvr.c -- Deterministic verifiable-reward GRPO/RLVR training and safe
 *                symbolic tool-use execution for live WuBuModel parameters.
 */
#include "wubu_rlvr.h"

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* -------------------------------------------------------------------------
 * Small deterministic RNG + time helpers
 * ------------------------------------------------------------------------- */

static uint64_t rlvr_splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static double rlvr_uniform01(uint64_t *state)
{
    uint64_t x = rlvr_splitmix64(state) >> 11;
    return (double)x * (1.0 / 9007199254740992.0);
}

static int rlvr_all_finite_params(const WuBuModel *m)
{
    if (!m || !m->params) return 0;
    for (size_t i = 0; i < m->n_params; i++) {
        if (!isfinite((double)m->params[i])) return 0;
    }
    return 1;
}

/* -------------------------------------------------------------------------
 * Exact integer symbolic expression evaluator
 * ------------------------------------------------------------------------- */

typedef struct {
    const char *s;
    size_t      len;
    size_t      pos;
    uint32_t    depth;
    bool        failed;
    char        error[96];
} SymParser;

static void sym_fail(SymParser *p, const char *msg)
{
    if (!p->failed) {
        p->failed = true;
        snprintf(p->error, sizeof(p->error), "%s", msg ? msg : "parse error");
    }
}

static void sym_skip_ws(SymParser *p)
{
    while (p->pos < p->len) {
        unsigned char ch = (unsigned char)p->s[p->pos];
        if (ch != ' ' && ch != '\t' && ch != '\n' && ch != '\r') break;
        p->pos++;
    }
}

static bool sym_overflow_add(int64_t a, int64_t b, int64_t *out)
{
    return __builtin_add_overflow(a, b, out);
}

static bool sym_overflow_sub(int64_t a, int64_t b, int64_t *out)
{
    return __builtin_sub_overflow(a, b, out);
}

static bool sym_overflow_mul(int64_t a, int64_t b, int64_t *out)
{
    return __builtin_mul_overflow(a, b, out);
}

static bool sym_parse_int64(const char *s, size_t len, size_t *pos, int64_t *out)
{
    size_t i = *pos;
    bool neg = false;
    if (i < len && (s[i] == '+' || s[i] == '-')) {
        neg = (s[i] == '-');
        i++;
    }
    if (i >= len || !isdigit((unsigned char)s[i])) return false;
    uint64_t acc = 0;
    while (i < len && isdigit((unsigned char)s[i])) {
        uint64_t d = (uint64_t)(s[i] - '0');
        if (acc > (UINT64_MAX - d) / 10u) return false;
        acc = acc * 10u + d;
        i++;
    }
    if (neg) {
        if (acc > (uint64_t)INT64_MAX + 1u) return false;
        if (acc == (uint64_t)INT64_MAX + 1u) *out = INT64_MIN;
        else *out = -(int64_t)acc;
    } else {
        if (acc > (uint64_t)INT64_MAX) return false;
        *out = (int64_t)acc;
    }
    *pos = i;
    return true;
}

static bool sym_isqrt_exact(int64_t x, int64_t *out)
{
    if (x < 0) return false;
    int64_t r = (int64_t)llround(sqrt((double)x));
    while ((__int128)(r + 1) * (r + 1) <= (__int128)x) r++;
    while ((__int128)r * r > (__int128)x) r--;
    if ((__int128)r * r != (__int128)x) return false;
    *out = r;
    return true;
}

static int64_t sym_gcd(int64_t a, int64_t b)
{
    if (a < 0) a = (a == INT64_MIN) ? INT64_MIN : -a;
    if (b < 0) b = (b == INT64_MIN) ? INT64_MIN : -b;
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static int64_t sym_parse_expr(SymParser *p);
static int64_t sym_parse_unary(SymParser *p);

static int64_t sym_parse_primary(SymParser *p)
{
    sym_skip_ws(p);
    if (p->failed) return 0;
    if (p->pos >= p->len) {
        sym_fail(p, "unexpected end of expression");
        return 0;
    }

    char c = p->s[p->pos];
    if (c == '(') {
        if (++p->depth > WUBU_RLVR_SYM_MAX_DEPTH) {
            sym_fail(p, "nesting depth exceeded");
            return 0;
        }
        p->pos++;
        int64_t v = sym_parse_expr(p);
        sym_skip_ws(p);
        if (p->failed) return 0;
        if (p->pos >= p->len || p->s[p->pos] != ')') {
            sym_fail(p, "missing ')'");
            return 0;
        }
        p->pos++;
        p->depth--;
        return v;
    }

    if (isdigit((unsigned char)c)) {
        int64_t v = 0;
        if (!sym_parse_int64(p->s, p->len, &p->pos, &v)) {
            sym_fail(p, "invalid integer literal");
            return 0;
        }
        return v;
    }

    if (isalpha((unsigned char)c) || c == '_') {
        char name[24];
        size_t nlen = 0;
        while (p->pos < p->len &&
               (isalnum((unsigned char)p->s[p->pos]) || p->s[p->pos] == '_')) {
            if (nlen + 1u < sizeof(name)) name[nlen] = p->s[p->pos];
            nlen++;
            p->pos++;
        }
        name[(nlen < sizeof(name)) ? nlen : sizeof(name) - 1u] = '\0';
        sym_skip_ws(p);
        if (p->pos >= p->len || p->s[p->pos] != '(') {
            sym_fail(p, "unknown symbol");
            return 0;
        }
        p->pos++;
        int64_t args[3] = { 0, 0, 0 };
        int nargs = 0;
        sym_skip_ws(p);
        if (p->pos < p->len && p->s[p->pos] != ')') {
            for (;;) {
                if (nargs >= 3) { sym_fail(p, "too many function arguments"); return 0; }
                args[nargs++] = sym_parse_expr(p);
                if (p->failed) return 0;
                sym_skip_ws(p);
                if (p->pos < p->len && p->s[p->pos] == ',') { p->pos++; continue; }
                break;
            }
        }
        if (p->pos >= p->len || p->s[p->pos] != ')') {
            sym_fail(p, "missing ')' after function arguments");
            return 0;
        }
        p->pos++;

        if (strcmp(name, "abs") == 0 && nargs == 1) {
            if (args[0] == INT64_MIN) { sym_fail(p, "abs overflow"); return 0; }
            return args[0] < 0 ? -args[0] : args[0];
        }
        if (strcmp(name, "sqrt") == 0 && nargs == 1) {
            int64_t r = 0;
            if (!sym_isqrt_exact(args[0], &r)) { sym_fail(p, "sqrt requires non-negative perfect square"); return 0; }
            return r;
        }
        if (strcmp(name, "sign") == 0 && nargs == 1) {
            return (args[0] > 0) ? 1 : (args[0] < 0 ? -1 : 0);
        }
        if (strcmp(name, "min") == 0 && nargs == 2) return args[0] < args[1] ? args[0] : args[1];
        if (strcmp(name, "max") == 0 && nargs == 2) return args[0] > args[1] ? args[0] : args[1];
        if (strcmp(name, "gcd") == 0 && nargs == 2) {
            if (args[0] == INT64_MIN || args[1] == INT64_MIN) { sym_fail(p, "gcd overflow"); return 0; }
            return sym_gcd(args[0], args[1]);
        }
        if (strcmp(name, "pow") == 0 && nargs == 2) {
            if (args[1] < 0 || args[1] > 62) { sym_fail(p, "pow exponent out of range"); return 0; }
            int64_t res = 1;
            for (int64_t k = 0; k < args[1]; k++) {
                int64_t nxt = 0;
                if (sym_overflow_mul(res, args[0], &nxt)) { sym_fail(p, "pow overflow"); return 0; }
                res = nxt;
            }
            return res;
        }
        snprintf(p->error, sizeof(p->error), "unknown function '%s'", name);
        p->failed = true;
        return 0;
    }

    sym_fail(p, "unexpected character");
    return 0;
}

static int64_t sym_parse_power(SymParser *p)
{
    int64_t base = sym_parse_primary(p);
    if (p->failed) return 0;
    sym_skip_ws(p);
    if (p->pos < p->len && p->s[p->pos] == '^') {
        p->pos++;
        int64_t exp = sym_parse_unary(p);
        if (p->failed) return 0;
        if (exp < 0 || exp > 62) { sym_fail(p, "exponent out of range"); return 0; }
        int64_t res = 1;
        for (int64_t k = 0; k < exp; k++) {
            int64_t nxt = 0;
            if (sym_overflow_mul(res, base, &nxt)) { sym_fail(p, "power overflow"); return 0; }
            res = nxt;
        }
        return res;
    }
    return base;
}

static int64_t sym_parse_unary(SymParser *p)
{
    sym_skip_ws(p);
    if (p->pos < p->len && (p->s[p->pos] == '+' || p->s[p->pos] == '-')) {
        char sign = p->s[p->pos++];
        int64_t v = sym_parse_unary(p);
        if (p->failed) return 0;
        if (sign == '-') {
            if (v == INT64_MIN) { sym_fail(p, "negation overflow"); return 0; }
            return -v;
        }
        return v;
    }
    return sym_parse_power(p);
}

static int64_t sym_parse_term(SymParser *p)
{
    int64_t lhs = sym_parse_unary(p);
    for (;;) {
        if (p->failed) return 0;
        sym_skip_ws(p);
        if (p->pos >= p->len) break;
        char op = p->s[p->pos];
        if (op != '*' && op != '/' && op != '%') break;
        p->pos++;
        int64_t rhs = sym_parse_unary(p);
        if (p->failed) return 0;
        if (op == '*') {
            int64_t out = 0;
            if (sym_overflow_mul(lhs, rhs, &out)) { sym_fail(p, "multiplication overflow"); return 0; }
            lhs = out;
        } else {
            if (rhs == 0) { sym_fail(p, "division by zero"); return 0; }
            if (lhs == INT64_MIN && rhs == -1) { sym_fail(p, "division overflow"); return 0; }
            if (op == '%') {
                lhs = lhs % rhs;
            } else {
                if (lhs % rhs != 0) { sym_fail(p, "non-exact integer division"); return 0; }
                lhs = lhs / rhs;
            }
        }
    }
    return lhs;
}

static int64_t sym_parse_expr(SymParser *p)
{
    int64_t lhs = sym_parse_term(p);
    for (;;) {
        if (p->failed) return 0;
        sym_skip_ws(p);
        if (p->pos >= p->len) break;
        char op = p->s[p->pos];
        if (op != '+' && op != '-') break;
        p->pos++;
        int64_t rhs = sym_parse_term(p);
        if (p->failed) return 0;
        int64_t out = 0;
        if (op == '+') {
            if (sym_overflow_add(lhs, rhs, &out)) { sym_fail(p, "addition overflow"); return 0; }
        } else {
            if (sym_overflow_sub(lhs, rhs, &out)) { sym_fail(p, "subtraction overflow"); return 0; }
        }
        lhs = out;
    }
    return lhs;
}

int wubu_sym_eval(const char *expr, size_t len, WuBuSymResult *out)
{
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!expr || len == 0u) {
        snprintf(out->error, sizeof(out->error), "empty expression");
        return -1;
    }
    if (len > WUBU_RLVR_SYM_MAX_EXPR) {
        snprintf(out->error, sizeof(out->error), "expression too long");
        return -1;
    }
    SymParser p;
    memset(&p, 0, sizeof(p));
    p.s = expr;
    p.len = len;
    int64_t value = sym_parse_expr(&p);
    if (!p.failed) {
        sym_skip_ws(&p);
        if (p.pos != p.len) sym_fail(&p, "trailing characters");
    }
    if (p.failed) {
        snprintf(out->error, sizeof(out->error), "%s", p.error);
        return -1;
    }
    out->valid = true;
    out->value = value;
    return 0;
}

/* -------------------------------------------------------------------------
 * Verifiable reward scoring
 * ------------------------------------------------------------------------- */

static bool rlvr_extract_expected(const char *prompt, int64_t *out_expected)
{
    if (!prompt || !out_expected) return false;
    size_t len = strlen(prompt);
    size_t cut = len;
    for (size_t i = 0; i < len; i++) {
        if (prompt[i] == '=') { cut = i; break; }
    }
    while (cut > 0u && isspace((unsigned char)prompt[cut - 1u])) cut--;
    WuBuSymResult sr;
    if (wubu_sym_eval(prompt, cut, &sr) != 0 || !sr.valid) return false;
    *out_expected = sr.value;
    return true;
}

static bool rlvr_find_int_after(const char *s, size_t start, size_t *out_end, int64_t *out_val)
{
    size_t i = start;
    while (s[i] != '\0' && isspace((unsigned char)s[i])) i++;
    int64_t v = 0;
    if (!sym_parse_int64(s, strlen(s), &i, &v)) return false;
    if (out_end) *out_end = i;
    *out_val = v;
    return true;
}

static bool rlvr_last_integer(const char *s, int64_t *out_val)
{
    size_t len = strlen(s);
    size_t best_end = 0u;
    int64_t best_val = 0;
    bool found = false;
    for (size_t i = 0; i < len; ) {
        if (isdigit((unsigned char)s[i]) ||
            ((s[i] == '-' || s[i] == '+') && i + 1u < len && isdigit((unsigned char)s[i + 1u]))) {
            size_t j = i;
            int64_t v = 0;
            if (sym_parse_int64(s, len, &j, &v) && j > i) {
                best_val = v;
                best_end = j;
                found = true;
                i = j;
                continue;
            }
        }
        i++;
    }
    (void)best_end;
    if (found) *out_val = best_val;
    return found;
}

static bool rlvr_json_answer(const char *completion, int64_t *out_val, bool *out_valid)
{
    *out_valid = false;
    size_t len = strlen(completion);
    size_t i = 0u;
    while (i < len && isspace((unsigned char)completion[i])) i++;
    if (i >= len || completion[i] != '{') return false;
    size_t end = len;
    while (end > i && isspace((unsigned char)completion[end - 1u])) end--;
    if (end <= i + 1u || completion[end - 1u] != '}') return false;

    static const char *const keys[] = { "\"answer\"", "\"final_answer\"" };
    for (size_t k = 0; k < sizeof(keys) / sizeof(keys[0]); k++) {
        const char *hit = strstr(completion + i, keys[k]);
        if (!hit || hit >= completion + end) continue;
        size_t pos = (size_t)(hit - completion) + strlen(keys[k]);
        while (pos < end && isspace((unsigned char)completion[pos])) pos++;
        if (pos >= end || completion[pos] != ':') continue;
        pos++;
        int64_t v = 0;
        if (!rlvr_find_int_after(completion, pos, &pos, &v)) continue;
        while (pos < end && isspace((unsigned char)completion[pos])) pos++;
        if (pos == end - 1u) {
            *out_val = v;
            *out_valid = true;
            return true;
        }
    }
    return false;
}

static bool rlvr_code_return(const char *completion, int64_t *out_val, bool *out_valid)
{
    *out_valid = false;
    const char *p = completion;
    while ((p = strstr(p, "return")) != NULL) {
        bool boundary_l = (p == completion) || !isalnum((unsigned char)p[-1]);
        bool boundary_r = !isalnum((unsigned char)p[6]);
        if (boundary_l && boundary_r) {
            size_t pos = (size_t)(p - completion) + 6u;
            int64_t v = 0;
            if (rlvr_find_int_after(completion, pos, &pos, &v)) {
                while (completion[pos] != '\0' && isspace((unsigned char)completion[pos])) pos++;
                if (completion[pos] == ';') {
                    *out_val = v;
                    *out_valid = true;
                    return true;
                }
            }
        }
        p += 6;
    }
    return false;
}

int wubu_rlvr_score(const char *prompt, const char *completion, WuBuRlvrScore *out)
{
    if (!prompt || !completion || !out) return -1;
    memset(out, 0, sizeof(*out));
    int64_t expected = 0;
    if (!rlvr_extract_expected(prompt, &expected)) return -1;
    out->expected = expected;

    int64_t ans = 0;
    bool found = false;

    /* <answer>N</answer> tag takes precedence. */
    const char *a0 = strstr(completion, "<answer>");
    if (a0) {
        const char *a1 = strstr(a0 + 8, "</answer>");
        if (a1) {
            size_t pos = (size_t)(a0 + 8 - completion);
            if (rlvr_find_int_after(completion, pos, &pos, &ans)) found = true;
        }
    }

    if (!found) {
        bool jvalid = false;
        int64_t jv = 0;
        if (rlvr_json_answer(completion, &jv, &jvalid) && jvalid) {
            ans = jv;
            found = true;
            out->json_valid = true;
        }
    }

    if (!found) {
        bool cvalid = false;
        int64_t cv = 0;
        if (rlvr_code_return(completion, &cv, &cvalid) && cvalid) {
            ans = cv;
            found = true;
            out->code_valid = true;
        }
    }

    if (!found) {
        int64_t last = 0;
        if (rlvr_last_integer(completion, &last)) {
            ans = last;
            found = true;
        }
    }

    out->answer_found = found;
    out->answer = ans;
    out->correctness = (found && ans == expected) ? 1.0 : 0.0;
    out->format = (out->json_valid || out->code_valid) ? 1.0 : 0.0;
    out->total = out->correctness + 0.1 * out->format;
    return 0;
}

int wubu_rlvr_group_advantages(const double *rewards, size_t n, double eps,
                               double *out_adv)
{
    if (!rewards || !out_adv || n == 0u) return -1;
    if (!isfinite(eps) || eps < 0.0) eps = 1e-8;
    double mean = 0.0;
    for (size_t i = 0; i < n; i++) mean += rewards[i];
    mean /= (double)n;
    double var = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = rewards[i] - mean;
        var += d * d;
    }
    var /= (double)n;
    double sd = sqrt(var);
    for (size_t i = 0; i < n; i++) {
        out_adv[i] = (rewards[i] - mean) / (sd + eps);
        if (!isfinite(out_adv[i])) return -1;
    }
    return 0;
}

/* -------------------------------------------------------------------------
 * Safe tool-use execution: <calc>..</calc> / <tool>..</tool>
 * ------------------------------------------------------------------------- */

static size_t rlvr_find_sub(const char *buf, size_t len, size_t from,
                            const char *needle, size_t nlen)
{
    if (nlen == 0u || from > len || nlen > len - from) return SIZE_MAX;
    for (size_t i = from; i + nlen <= len; i++) {
        if (memcmp(buf + i, needle, nlen) == 0) return i;
    }
    return SIZE_MAX;
}

static int rlvr_buf_append(char *dst, size_t cap, size_t *o,
                           const char *src, size_t n)
{
    if (*o + n >= cap) return -1;
    memcpy(dst + *o, src, n);
    *o += n;
    return 0;
}

static int rlvr_buf_appendf(char *dst, size_t cap, size_t *o, const char *fmt, ...)
{
    char tmp[128];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= sizeof(tmp)) return -1;
    return rlvr_buf_append(dst, cap, o, tmp, (size_t)n);
}

int wubu_tool_exec_process(char *buf, size_t cap, size_t *len_io,
                           WuBuToolExecStats *stats)
{
    if (!buf || !len_io || *len_io > cap || cap == 0u) return -1;
    WuBuToolExecStats local;
    memset(&local, 0, sizeof(local));
    if (stats) memset(stats, 0, sizeof(*stats));

    char *out = (char *)malloc(cap);
    if (!out) return -1;
    size_t len = *len_io;
    size_t o = 0u;
    int rc = 0;
    size_t i = 0u;
    while (i < len) {
        const char *open_tag = NULL;
        const char *close_tag = NULL;
        size_t tag_len = 0u;
        if (i + 6u <= len && memcmp(buf + i, "<calc>", 6u) == 0) {
            open_tag = "<calc>"; close_tag = "</calc>"; tag_len = 6u;
        } else if (i + 6u <= len && memcmp(buf + i, "<tool>", 6u) == 0) {
            open_tag = "<tool>"; close_tag = "</tool>"; tag_len = 6u;
        }
        (void)open_tag;

        if (!close_tag) {
            if (rlvr_buf_append(out, cap, &o, buf + i, 1u) != 0) { rc = -1; break; }
            i++;
            continue;
        }

        size_t inner_start = i + tag_len;
        size_t close_pos = rlvr_find_sub(buf, len, inner_start, close_tag, tag_len + 1u);
        if (close_pos == SIZE_MAX) {
            if (rlvr_buf_append(out, cap, &o, buf + i, len - i) != 0) { rc = -1; }
            i = len;
            break;
        }
        size_t close_end = close_pos + tag_len + 1u;
        if (rlvr_buf_append(out, cap, &o, buf + i, close_end - i) != 0) { rc = -1; break; }

        bool already_done = (close_end + 8u <= len &&
                             memcmp(buf + close_end, "<result>", 8u) == 0);
        if (!already_done) {
            size_t e0 = inner_start;
            size_t e1 = close_pos;
            while (e0 < e1 && isspace((unsigned char)buf[e0])) e0++;
            while (e1 > e0 && isspace((unsigned char)buf[e1 - 1u])) e1--;
            const char *expr = buf + e0;
            size_t elen = e1 - e0;
            static const char *const prefixes[] = { "calc:", "eval:", "arith:", "tool:" };
            for (size_t k = 0; k < sizeof(prefixes) / sizeof(prefixes[0]); k++) {
                size_t pl = strlen(prefixes[k]);
                if (elen >= pl && strncmp(expr, prefixes[k], pl) == 0) {
                    expr += pl;
                    elen -= pl;
                    while (elen > 0u && isspace((unsigned char)expr[0])) { expr++; elen--; }
                    break;
                }
            }
            WuBuSymResult sr;
            local.blocks++;
            if (wubu_sym_eval(expr, elen, &sr) == 0 && sr.valid) {
                local.results++;
                local.last_value = sr.value;
                if (rlvr_buf_appendf(out, cap, &o, "<result>%lld</result>",
                                     (long long)sr.value) != 0) { rc = -1; break; }
            } else {
                local.errors++;
                static const char err_tag[] = "<result>error</result>";
                if (rlvr_buf_append(out, cap, &o, err_tag, sizeof(err_tag) - 1u) != 0) { rc = -1; break; }
            }
        }
        i = close_end;
    }
    if (rc == 0) {
        if (o >= cap) rc = -1;
        else {
            out[o] = '\0';
            memcpy(buf, out, o + 1u);
            *len_io = o;
        }
    }
    if (stats) *stats = local;
    free(out);
    return rc;
}

/* -------------------------------------------------------------------------
 * Deterministic arithmetic task set
 * ------------------------------------------------------------------------- */

static const char *const RLVR_TASKS[] = {
    "2+3=", "4+5=", "6+3=", "7-2=", "9-4=", "3*2=",
    "2*4=", "8/2=", "1+8=", "5+2=", "9-6=", "3+4="
};

size_t wubu_rlvr_task_count(void)
{
    return sizeof(RLVR_TASKS) / sizeof(RLVR_TASKS[0]);
}

const char *wubu_rlvr_task_prompt(size_t idx, int64_t *out_answer)
{
    size_t n = wubu_rlvr_task_count();
    if (idx >= n) return NULL;
    int64_t ans = 0;
    if (!rlvr_extract_expected(RLVR_TASKS[idx], &ans)) return NULL;
    if (out_answer) *out_answer = ans;
    return RLVR_TASKS[idx];
}

/* -------------------------------------------------------------------------
 * Live GRPO / RLVR training on WuBuModel
 * ------------------------------------------------------------------------- */

void wubu_rlvr_default_cfg(WuBuRlvrCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->group_size = 8u;
    cfg->steps = 12u;
    cfg->tasks_per_step = 1u;
    cfg->ppo_epochs = 2u;
    cfg->beta = 0.05;
    cfg->lr = 0.02;
    cfg->clip_eps = 0.2;
    cfg->advantage_eps = 1e-8;
    cfg->grad_clip = 1.0;
    cfg->seed = 0x57554255524C5652ull;
}

static void rlvr_digit_probs(const float *logits, double probs[10])
{
    double mx = (double)logits['0'];
    for (int d = 1; d < 10; d++) {
        double v = (double)logits[(unsigned char)('0' + d)];
        if (v > mx) mx = v;
    }
    double sum = 0.0;
    for (int d = 0; d < 10; d++) {
        double e = exp((double)logits[(unsigned char)('0' + d)] - mx);
        probs[d] = e;
        sum += e;
    }
    double inv = (sum > 1e-30) ? (1.0 / sum) : 1.0;
    for (int d = 0; d < 10; d++) probs[d] *= inv;
}

static int rlvr_prompt_logits(const WuBuModel *m, const char *prompt,
                              float *logits_out)
{
    size_t plen = strlen(prompt);
    if (plen == 0u || plen >= 256u) return -1;
    uint8_t toks[256];
    for (size_t i = 0; i < plen; i++) toks[i] = (uint8_t)prompt[i];
    uint32_t loops = (m->cfg.n_loops > 0u) ? m->cfg.n_loops : 1u;
    return wubu_seq_logits(m, toks, plen, loops, logits_out);
}

int wubu_rlvr_policy_reward(const WuBuModel *m, size_t task_idx,
                            double *out_prob)
{
    if (!m || !out_prob) return -1;
    int64_t expected = 0;
    const char *prompt = wubu_rlvr_task_prompt(task_idx, &expected);
    if (!prompt || expected < 0 || expected > 9) return -1;
    float logits[WUBU_MODEL_VOCAB];
    if (rlvr_prompt_logits(m, prompt, logits) != 0) return -1;
    double probs[10];
    rlvr_digit_probs(logits, probs);
    *out_prob = probs[expected];
    return 0;
}

static void rlvr_adamw_step(WuBuModel *m, const double *grad, double lr,
                            double grad_clip, double *out_gnorm)
{
    double gnorm = 0.0;
    for (size_t i = 0; i < m->n_params; i++) gnorm += grad[i] * grad[i];
    gnorm = sqrt(gnorm);
    if (out_gnorm) *out_gnorm = gnorm;
    double scale = 1.0;
    if (grad_clip > 0.0 && gnorm > grad_clip) scale = grad_clip / gnorm;

    if (!m->opt_m) m->opt_m = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_v) m->opt_v = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_m || !m->opt_v) return;

    m->step += 1u;
    const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const double bc1 = 1.0 - pow(b1, (double)m->step);
    const double bc2 = 1.0 - pow(b2, (double)m->step);
    for (size_t i = 0; i < m->n_params; i++) {
        double g = grad[i] * scale;
        double mv = b1 * (double)m->opt_m[i] + (1.0 - b1) * g;
        double vv = b2 * (double)m->opt_v[i] + (1.0 - b2) * g * g;
        m->opt_m[i] = (float)mv;
        m->opt_v[i] = (float)vv;
        double mh = mv / (bc1 > 1e-30 ? bc1 : 1.0);
        double vh = vv / (bc2 > 1e-30 ? bc2 : 1.0);
        double upd = lr * mh / (sqrt(vh) + eps);
        double np = (double)m->params[i] - upd;
        if (isfinite(np)) m->params[i] = (float)np;
    }
}

int wubu_rlvr_grpo_train(WuBuModel *m, const WuBuRlvrCfg *cfg,
                         WuBuRlvrStats *out)
{
    if (!m || !cfg || !out) return -1;
    if (cfg->group_size == 0u || cfg->steps == 0u || cfg->tasks_per_step == 0u) return -1;
    if (!isfinite(cfg->lr) || cfg->lr <= 0.0) return -1;
    if (!isfinite(cfg->beta) || cfg->beta < 0.0) return -1;
    memset(out, 0, sizeof(*out));

    const size_t P = (size_t)cfg->tasks_per_step;
    const size_t G = (size_t)cfg->group_size;
    const uint32_t epochs = (cfg->ppo_epochs > 0u) ? cfg->ppo_epochs : 1u;
    const size_t n_tasks = wubu_rlvr_task_count();

    float *ref_copy = (float *)malloc(m->n_params * sizeof(float));
    if (!ref_copy) return -1;
    memcpy(ref_copy, m->params, m->n_params * sizeof(float));

    /* Shallow reference model: read-only forward with frozen starting params. */
    WuBuModel ref = *m;
    ref.params = ref_copy;
    ref.borrowed_params = true;
    ref.opt_m = NULL;
    ref.opt_v = NULL;
    ref.opt_muon = NULL;
    ref.ema_params = NULL;

    uint64_t used_mask = 0u;
    for (uint32_t s = 0; s < cfg->steps; s++) {
        for (size_t t = 0; t < P; t++) {
            size_t idx = ((size_t)s * P + t) % n_tasks;
            if (idx < 64u) used_mask |= (1ull << idx);
        }
    }

    double reward_before = 0.0;
    size_t used_tasks = 0u;
    for (size_t idx = 0; idx < n_tasks; idx++) {
        if (idx < 64u && (used_mask & (1ull << idx))) {
            double p = 0.0;
            if (wubu_rlvr_policy_reward(m, idx, &p) == 0) reward_before += p;
            used_tasks++;
        }
    }
    if (used_tasks > 0u) reward_before /= (double)used_tasks;

    double *grad = (double *)calloc(m->n_params, sizeof(double));
    double *grad_total = (double *)calloc(m->n_params, sizeof(double));
    uint32_t *sampled = (uint32_t *)calloc(G, sizeof(uint32_t));
    double *rewards = (double *)calloc(G, sizeof(double));
    double *adv = (double *)calloc(G, sizeof(double));
    double *old_logp = (double *)calloc(G, sizeof(double));
    double *coef = (double *)calloc(10u, sizeof(double));
    if (!grad || !grad_total || !sampled || !rewards || !adv || !old_logp || !coef) {
        free(grad); free(grad_total); free(sampled); free(rewards);
        free(adv); free(old_logp); free(coef); free(ref_copy);
        return -1;
    }

    uint64_t rng = cfg->seed ? cfg->seed : 0x57554255524C5652ull;
    double sum_loss = 0.0, sum_kl = 0.0, sum_abs_adv = 0.0;
    double max_bn2 = 0.0, last_gnorm = 0.0;
    uint64_t loss_terms = 0u, adv_terms = 0u;
    int all_finite = 1;

    for (uint32_t s = 0; s < cfg->steps && all_finite; s++) {
        for (size_t t = 0; t < P && all_finite; t++) {
            size_t task_idx = ((size_t)s * P + t) % n_tasks;
            int64_t expected = 0;
            const char *prompt = wubu_rlvr_task_prompt(task_idx, &expected);
            if (!prompt || expected < 0 || expected > 9) { all_finite = 0; break; }
            size_t plen = strlen(prompt);

            float logits[WUBU_MODEL_VOCAB];
            float ref_logits[WUBU_MODEL_VOCAB];
            if (rlvr_prompt_logits(m, prompt, logits) != 0 ||
                rlvr_prompt_logits(&ref, prompt, ref_logits) != 0) {
                all_finite = 0;
                break;
            }
            double p[10], q[10];
            rlvr_digit_probs(logits, p);
            rlvr_digit_probs(ref_logits, q);

            for (size_t i = 0; i < G; i++) {
                double u = rlvr_uniform01(&rng);
                uint32_t a = 9u;
                double acc = 0.0;
                for (uint32_t d = 0; d < 10u; d++) {
                    acc += p[d];
                    if (u < acc) { a = d; break; }
                }
                sampled[i] = a;
                char completion[2] = { (char)('0' + a), '\0' };
                WuBuRlvrScore sc;
                if (wubu_rlvr_score(prompt, completion, &sc) != 0) {
                    all_finite = 0;
                    break;
                }
                rewards[i] = sc.total;
                old_logp[i] = log((p[a] > 1e-300) ? p[a] : 1e-300);
            }
            if (!all_finite) break;
            if (wubu_rlvr_group_advantages(rewards, G, cfg->advantage_eps, adv) != 0) {
                all_finite = 0;
                break;
            }

            for (uint32_t ep = 0; ep < epochs && all_finite; ep++) {
                /* Recompute current policy probabilities for PPO ratio. */
                if (rlvr_prompt_logits(m, prompt, logits) != 0) { all_finite = 0; break; }
                rlvr_digit_probs(logits, p);

                memset(coef, 0, 10u * sizeof(double));
                double kl_ep = 0.0, surr_ep = 0.0;
                for (size_t i = 0; i < G; i++) {
                    uint32_t a = sampled[i];
                    double logp_new = log((p[a] > 1e-300) ? p[a] : 1e-300);
                    double ratio = exp(logp_new - old_logp[i]);
                    if (!isfinite(ratio)) { all_finite = 0; break; }
                    double lo = 1.0 - cfg->clip_eps;
                    double hi = 1.0 + cfg->clip_eps;
                    double clipped = ratio < lo ? lo : (ratio > hi ? hi : ratio);
                    double surr = (ratio * adv[i] < clipped * adv[i])
                                ? ratio * adv[i] : clipped * adv[i];
                    bool clip_active = (adv[i] >= 0.0) ? (ratio > hi) : (ratio < lo);
                    double rho_eff = clip_active ? 0.0 : ratio;
                    double qa = (q[a] > 1e-300) ? q[a] : 1e-300;
                    double pa = (p[a] > 1e-300) ? p[a] : 1e-300;
                    double kl_ratio = qa / pa;
                    double kl_i = kl_ratio - log(kl_ratio) - 1.0;
                    if (kl_i < 0.0) kl_i = 0.0;
                    double invG = 1.0 / (double)G;
                    coef[a] += invG * (adv[i] * rho_eff - cfg->beta * (1.0 - kl_ratio));
                    surr_ep += invG * surr;
                    kl_ep += invG * kl_i;
                    sum_abs_adv += fabs(adv[i]);
                    adv_terms++;
                }
                if (!all_finite) break;
                sum_loss += -surr_ep + cfg->beta * kl_ep;
                sum_kl += kl_ep;
                loss_terms++;

                memset(grad_total, 0, m->n_params * sizeof(double));
                uint8_t action_toks[256];
                for (size_t i = 0; i < plen; i++) action_toks[i] = (uint8_t)prompt[i];

                bool any_grad = false;
                for (uint32_t a = 0; a < 10u; a++) {
                    if (fabs(coef[a]) < 1e-12) continue;
                    action_toks[plen] = (uint8_t)('0' + a);
                    memset(grad, 0, m->n_params * sizeof(double));
                    double bn2 = 0.0;
                    (void)wubu_seq_last_token_loss_grad(m, action_toks, plen + 1u,
                                                        grad, &bn2);
                    if (bn2 > max_bn2) max_bn2 = bn2;
                    for (size_t k = 0; k < m->n_params; k++) {
                        if (!isfinite(grad[k])) { all_finite = 0; break; }
                        grad_total[k] += coef[a] * grad[k];
                    }
                    if (!all_finite) break;
                    any_grad = true;
                }
                if (!all_finite) break;
                if (any_grad) {
                    rlvr_adamw_step(m, grad_total, cfg->lr, cfg->grad_clip, &last_gnorm);
                    if (!rlvr_all_finite_params(m)) { all_finite = 0; break; }
                }
            }
        }
    }

    double reward_after = 0.0;
    size_t used_after = 0u;
    for (size_t idx = 0; idx < n_tasks; idx++) {
        if (idx < 64u && (used_mask & (1ull << idx))) {
            double p = 0.0;
            if (wubu_rlvr_policy_reward(m, idx, &p) == 0) reward_after += p;
            used_after++;
        }
    }
    if (used_after > 0u) reward_after /= (double)used_after;

    uint64_t changed = 0u;
    for (size_t i = 0; i < m->n_params; i++) {
        if (fabs((double)m->params[i] - (double)ref_copy[i]) > 1e-12) changed++;
    }

    out->steps_done = cfg->steps;
    out->group_size = cfg->group_size;
    out->tasks_used = (uint32_t)used_tasks;
    out->reward_before = reward_before;
    out->reward_after = reward_after;
    out->reward_lift = reward_after - reward_before;
    out->mean_loss = loss_terms ? (sum_loss / (double)loss_terms) : 0.0;
    out->mean_kl = loss_terms ? (sum_kl / (double)loss_terms) : 0.0;
    out->mean_abs_advantage = adv_terms ? (sum_abs_adv / (double)adv_terms) : 0.0;
    out->max_bn2 = max_bn2;
    out->last_grad_norm = last_gnorm;
    out->params_changed = changed;
    out->finite = all_finite &&
                  isfinite(out->reward_before) && isfinite(out->reward_after) &&
                  isfinite(out->mean_loss) && isfinite(out->mean_kl) &&
                  isfinite(out->mean_abs_advantage) && isfinite(out->max_bn2) &&
                  isfinite(out->last_grad_norm) &&
                  rlvr_all_finite_params(m);

    free(grad);
    free(grad_total);
    free(sampled);
    free(rewards);
    free(adv);
    free(old_logp);
    free(coef);
    free(ref_copy);
    return out->finite ? 0 : -1;
}
