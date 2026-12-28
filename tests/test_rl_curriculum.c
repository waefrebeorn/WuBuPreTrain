/*
 * test_rl_curriculum.c -- unit + contract tests for the deterministic
 *                         procedural D10/D11/D12 curriculum generators.
 */
#include "wubu_rl_curriculum.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubu_hyper_rl.h"
#include "wubu_model.h"
#include "wubu_rlvr.h"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static int items_equal(const WuBuRlCurriculumItem *a,
                       const WuBuRlCurriculumItem *b)
{
    return a->family == b->family && a->kind == b->kind &&
           a->expected == b->expected && a->has_hint == b->has_hint &&
           a->hint == b->hint && a->reverse == b->reverse &&
           strcmp(a->prompt, b->prompt) == 0 &&
           strcmp(a->pair_id, b->pair_id) == 0 &&
           strcmp(a->verify_expr, b->verify_expr) == 0;
}

static void test_deterministic_and_distinct(void)
{
    printf("[Test 1] deterministic procedural generation + seed separation\n");
    WuBuRlCurriculumCfg cfg;
    wubu_rl_curriculum_default_cfg(&cfg);
    cfg.seed = 4242u;
    cfg.n_items = 48u;
    WuBuRlCurriculumItem a[48], b[48];
    size_t na = 0u, nb = 0u;
    CHECK(wubu_rl_curriculum_build(&cfg, a, 48u, &na) == 0, "build seed A");
    CHECK(wubu_rl_curriculum_build(&cfg, b, 48u, &nb) == 0, "build seed B");
    CHECK(na == 48u && nb == 48u, "requested item count honoured (%zu/%zu)", na, nb);
    int same = (na == nb);
    for (size_t i = 0u; i < na && same; i++) {
        if (!items_equal(&a[i], &b[i])) same = 0;
    }
    CHECK(same, "same seed reproduces identical items");

    WuBuRlCurriculumCfg cfg2 = cfg;
    cfg2.seed = 9999u;
    WuBuRlCurriculumItem c[48];
    size_t nc = 0u;
    CHECK(wubu_rl_curriculum_build(&cfg2, c, 48u, &nc) == 0, "build seed C");
    int differs = 0;
    for (size_t i = 0u; i < na && i < nc; i++) {
        if (strcmp(a[i].prompt, c[i].prompt) != 0) differs = 1;
    }
    CHECK(differs, "different seed produces different prompts");
}

static void test_verifier_and_bounds(void)
{
    printf("[Test 2] exact verifier reproduces gold via wubu_sym_eval\n");
    WuBuRlCurriculumCfg cfg;
    wubu_rl_curriculum_default_cfg(&cfg);
    cfg.seed = 20261227u;
    cfg.n_items = 64u;
    WuBuRlCurriculumItem items[64];
    size_t n = 0u;
    CHECK(wubu_rl_curriculum_build(&cfg, items, 64u, &n) == 0, "build 64 items");
    int ok = 1;
    for (size_t i = 0u; i < n; i++) {
        const WuBuRlCurriculumItem *it = &items[i];
        if (it->expected < 0 || it->expected > (int64_t)cfg.value_max) ok = 0;
        if (wubu_rl_curriculum_verify(it, it->expected) != 0) ok = 0;
        if (wubu_rl_curriculum_verify(it, it->expected + 1) == 0) ok = 0;
        if (it->verify_expr[0] != '\0') {
            WuBuSymResult sr;
            if (wubu_sym_eval(it->verify_expr, strlen(it->verify_expr), &sr) != 0 ||
                !sr.valid || sr.value != it->expected) ok = 0;
        }
        if (it->has_hint) {
            if (it->hint == it->expected) ok = 0;
            if (it->hint < 0 || it->hint > (int64_t)cfg.value_max) ok = 0;
        }
    }
    CHECK(ok, "every generated item verifies and stays in bounds");

    /* Tamper with the expected answer: verifier must reject it. */
    WuBuRlCurriculumItem bad = items[0];
    bad.expected += 1;
    CHECK(wubu_rl_curriculum_verify(&bad, bad.expected) != 0,
          "tampered expression/gold pair is rejected");
}

static void test_family_coverage(void)
{
    printf("[Test 3] D10 hint resistance, D11 procedural, D12 reversal pairs\n");
    WuBuRlCurriculumCfg cfg;
    wubu_rl_curriculum_default_cfg(&cfg);
    cfg.seed = 77u;
    cfg.n_items = 60u;
    WuBuRlCurriculumItem items[60];
    size_t n = 0u;
    CHECK(wubu_rl_curriculum_build(&cfg, items, 60u, &n) == 0, "build mixed");
    int d10 = 0, d11 = 0, d12 = 0, hints = 0;
    int kinds_d11 = 0;
    for (size_t i = 0u; i < n; i++) {
        if (items[i].family == WUBU_RL_CURRICULUM_D10) {
            d10++;
            if (items[i].has_hint && items[i].hint != items[i].expected) hints++;
        } else if (items[i].family == WUBU_RL_CURRICULUM_D11) {
            d11++;
            kinds_d11 |= (1 << (items[i].kind - WUBU_RL_KIND_D11_ARITH));
        } else if (items[i].family == WUBU_RL_CURRICULUM_D12) {
            d12++;
        }
    }
    CHECK(d10 > 0 && d11 > 0 && d12 > 0,
          "all three families generated (d10=%d d11=%d d12=%d)", d10, d11, d12);
    CHECK(hints == d10 && d10 > 0,
          "every D10 item carries a misleading hint (%d/%d)", hints, d10);
    CHECK(kinds_d11 == 0xF, "all four D11 kinds covered (mask=0x%x)", kinds_d11);

    int pair_ok = 0, pair_bad = 0;
    for (size_t i = 0u; i < n; i++) {
        if (items[i].family != WUBU_RL_CURRICULUM_D12) continue;
        for (size_t j = i + 1u; j < n; j++) {
            if (items[j].family != WUBU_RL_CURRICULUM_D12) continue;
            if (strcmp(items[i].pair_id, items[j].pair_id) != 0) continue;
            if (items[i].reverse != items[j].reverse) pair_ok++;
            else pair_bad++;
        }
    }
    CHECK(pair_ok > 0 && pair_bad == 0,
          "D12 items form forward/reverse pairs (%d ok, %d bad)", pair_ok, pair_bad);
}

static void test_split_disjoint(void)
{
    printf("[Test 4] disjoint generated train/held-out splits\n");
    WuBuRlCurriculumCfg tr, ho;
    wubu_rl_curriculum_default_cfg(&tr);
    wubu_rl_curriculum_default_cfg(&ho);
    tr.seed = 1001u;
    tr.n_items = 48u;
    ho.seed = 2002u;
    ho.n_items = 32u;
    WuBuRlCurriculumItem train[48], held[32];
    size_t nt = 0u, nh = 0u;
    uint32_t overlap = 99u;
    CHECK(wubu_rl_curriculum_build_split(&tr, &ho, train, 48u, &nt,
                                         held, 32u, &nh, &overlap) == 0,
          "split builds");
    CHECK(overlap == 0u, "no prompt overlap between splits (%u)", overlap);
    CHECK(nt == 48u && nh == 32u, "split sizes honoured (%zu/%zu)", nt, nh);
}

static void test_written_jsonl(void)
{
    printf("[Test 5] deterministic JSONL writer\n");
    WuBuRlCurriculumCfg cfg;
    wubu_rl_curriculum_default_cfg(&cfg);
    cfg.seed = 555u;
    cfg.n_items = 8u;
    const char *path = "obj/test_rl_curriculum.jsonl";
    CHECK(wubu_rl_curriculum_write_jsonl(path, &cfg) == 0, "write jsonl");
    FILE *f = fopen(path, "r");
    CHECK(f != NULL, "jsonl exists");
    if (!f) return;
    int lines = 0;
    char buf[1024];
    while (fgets(buf, sizeof(buf), f)) {
        if (strstr(buf, "\"prompt\":") && strstr(buf, "\"expected\":")) lines++;
    }
    fclose(f);
    remove(path);
    CHECK(lines == 8, "wrote one JSON line per item (%d)", lines);
}

static void test_hyper_rl_wiring(void)
{
    printf("[Test 6] hyper-RL GRPO trainer consumes procedural curriculum\n");
    WuBuConfig mcfg = wubu_preset(WUBU_SCALE_TINY);
    mcfg.n_layers = 1u;
    mcfg.d_model = 32u;
    mcfg.n_heads = 4u;
    mcfg.d_ff = 64u;
    mcfg.ctx_len = 64u;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &mcfg, 1234ULL) == 0 && m.params != NULL,
          "tiny model init for curriculum wiring");
    if (!m.params) return;

    WuBuHyperRlModelCfg hcfg;
    wubu_hyper_rl_model_default_cfg(&hcfg);
    hcfg.curriculum = WUBU_RL_CURRICULUM_FAMILY_BIT(WUBU_RL_CURRICULUM_D11);
    hcfg.steps = 16u;
    hcfg.group_size = 2u;
    hcfg.train_tasks = 16u;
    hcfg.heldout_tasks = 16u;
    hcfg.lr = 0.0005;
    hcfg.seed = 99u;
    WuBuHyperRlModelStats st;
    memset(&st, 0, sizeof(st));
    int rc = wubu_hyper_rl_model_train(&m, &hcfg, &st);
    CHECK(rc == 0 && st.finite, "curriculum hyper-RL run finite (rc=%d)", rc);
    CHECK(st.disjoint == 1, "curriculum train/held-out disjoint");
    CHECK(st.train_tasks == 16u && st.heldout_tasks == 16u,
          "curriculum split sizes honoured (%u/%u)", st.train_tasks,
          st.heldout_tasks);
    CHECK(st.curriculum_family_mask == 2u,
          "curriculum family mask reported (%u)", st.curriculum_family_mask);
    CHECK(st.max_bn2 <= hcfg.shape.max_bn2 + 1e-9 && isfinite(st.max_kl),
          "curriculum run inside ball with finite KL");
    wubu_free(&m);
}

static int parse_u64(const char *s, uint64_t *out)
{
    if (!s || !out) return -1;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (!end || *end != '\0') return -1;
    *out = (uint64_t)v;
    return 0;
}

int main(int argc, char **argv)
{
    const char *emit = NULL;
    WuBuRlCurriculumCfg emit_cfg;
    wubu_rl_curriculum_default_cfg(&emit_cfg);
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (strcmp(a, "--emit-jsonl") == 0 && v) { emit = v; i++; }
        else if (strcmp(a, "--seed") == 0 && v) {
            uint64_t s = 0u; (void)parse_u64(v, &s); emit_cfg.seed = s; i++;
        } else if (strcmp(a, "--n-items") == 0 && v) {
            uint64_t s = 0u; (void)parse_u64(v, &s); emit_cfg.n_items = (uint32_t)s; i++;
        } else if (strcmp(a, "--value-max") == 0 && v) {
            uint64_t s = 0u; (void)parse_u64(v, &s); emit_cfg.value_max = (uint32_t)s; i++;
        } else if (strcmp(a, "--families") == 0 && v) {
            uint64_t s = 0u; (void)parse_u64(v, &s); emit_cfg.family_mask = (uint32_t)s; i++;
        }
    }
    if (emit) {
        if (wubu_rl_curriculum_write_jsonl(emit, &emit_cfg) != 0) return 1;
        return 0;
    }
    printf("=== WuBu RL procedural curriculum tests (D10/D11/D12) ===\n");
    test_deterministic_and_distinct();
    test_verifier_and_bounds();
    test_family_coverage();
    test_split_disjoint();
    test_written_jsonl();
    test_hyper_rl_wiring();
    printf("=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}