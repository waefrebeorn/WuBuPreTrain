/*
 * test_rlvr_kvfs_tool.c -- Strict unit + integration tests for:
 *   1. exact symbolic arithmetic / JSON / code verifiers
 *   2. group-relative advantage normalisation
 *   3. safe <calc>/<tool> -> <result> tool execution loop
 *   4. filesystem-backed paused KV exact needle recall from disk pages
 *   5. live GRPO/RLVR updates on real WuBuModel parameters
 */
#include "wubu_rlvr.h"
#include "wubu_kvfs.h"
#include "wubu_model.h"

#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

static int rm_rf(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (!d) return -1;
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
            char child[1024];
            snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
            (void)rm_rf(child);
        }
        (void)closedir(d);
        return rmdir(path);
    }
    return unlink(path);
}

static int64_t eval_expr(const char *expr, int *ok)
{
    WuBuSymResult r;
    int rc = wubu_sym_eval(expr, strlen(expr), &r);
    if (ok) *ok = (rc == 0 && r.valid);
    return r.value;
}

static void test_symbolic_evaluator(void)
{
    printf("[Test 1] exact symbolic evaluator + injection rejection\n");
    int ok = 0;
    CHECK(eval_expr("2+3*4", &ok) == 14 && ok, "precedence 2+3*4 == 14");
    CHECK(eval_expr("(2+3)*4", &ok) == 20 && ok, "parentheses (2+3)*4 == 20");
    CHECK(eval_expr("-7+10/2", &ok) == -2 && ok, "unary/div -7+10/2 == -2");
    CHECK(eval_expr("2^10", &ok) == 1024 && ok, "power 2^10 == 1024");
    CHECK(eval_expr("sqrt(144)", &ok) == 12 && ok, "sqrt(144) == 12");
    CHECK(eval_expr("max(3,9)+gcd(12,18)", &ok) == 15 && ok, "max+gcd == 15");
    CHECK(eval_expr("17%5", &ok) == 2 && ok, "mod 17%%5 == 2");

    (void)eval_expr("1/0", &ok);
    CHECK(!ok, "division by zero rejected");
    (void)eval_expr("7/2", &ok);
    CHECK(!ok, "non-exact integer division rejected");
    (void)eval_expr("9223372036854775807+1", &ok);
    CHECK(!ok, "int64 overflow rejected");
    (void)eval_expr("$(touch /tmp/wubu_rlvr_pwn)", &ok);
    CHECK(!ok, "shell injection syntax rejected");
    (void)eval_expr("__import__('os')", &ok);
    CHECK(!ok, "unknown symbol/function rejected");
}

static void test_verifier_formats(void)
{
    printf("[Test 2] exact arithmetic + JSON/code format verifier\n");
    const char *prompt = "2+3*4=";
    WuBuRlvrScore sc;

    CHECK(wubu_rlvr_score(prompt, "14", &sc) == 0 && sc.correctness == 1.0 &&
          sc.total >= 1.0, "plain exact answer -> correctness 1");
    CHECK(wubu_rlvr_score(prompt, "13", &sc) == 0 && sc.correctness == 0.0,
          "wrong answer -> correctness 0");
    CHECK(wubu_rlvr_score(prompt, "{\"answer\": 14}", &sc) == 0 && sc.json_valid &&
          sc.correctness == 1.0 && sc.format == 1.0, "JSON answer format verified");
    CHECK(wubu_rlvr_score(prompt, "{\"answer\": 99}", &sc) == 0 && sc.json_valid &&
          sc.correctness == 0.0, "JSON wrong value flagged");
    CHECK(wubu_rlvr_score(prompt, "int solve(void) { return 14; }", &sc) == 0 &&
          sc.code_valid && sc.correctness == 1.0, "code return format verified");
    CHECK(wubu_rlvr_score(prompt, "<answer>14</answer>", &sc) == 0 &&
          sc.correctness == 1.0, "answer tag verified");
    CHECK(wubu_rlvr_score("2+=", "14", &sc) != 0, "malformed prompt rejected");
}

static void test_advantages(void)
{
    printf("[Test 3] group-normalised advantages: zero mean, unit std\n");
    double rewards[4] = { 0.0, 0.0, 1.0, 1.0 };
    double adv[4] = { 0.0, 0.0, 0.0, 0.0 };
    CHECK(wubu_rlvr_group_advantages(rewards, 4u, 1e-8, adv) == 0,
          "group advantage computation succeeds");
    double mean = 0.0, var = 0.0;
    for (int i = 0; i < 4; i++) mean += adv[i];
    mean /= 4.0;
    for (int i = 0; i < 4; i++) {
        double d = adv[i] - mean;
        var += d * d;
    }
    var /= 4.0;
    CHECK(fabs(mean) < 1e-6, "advantage mean == 0 (%.3e)", mean);
    CHECK(fabs(sqrt(var) - 1.0) < 1e-3, "advantage std == 1 (%.6f)", sqrt(var));
    CHECK(adv[2] > 0.9 && adv[0] < -0.9, "correct rollouts get positive advantage");
    double allsame[3] = { 1.0, 1.0, 1.0 };
    CHECK(wubu_rlvr_group_advantages(allsame, 3u, 1e-8, adv) == 0 &&
          adv[0] == 0.0 && adv[1] == 0.0, "all-equal rewards produce zero gradient");
}

static void test_tool_exec(void)
{
    printf("[Test 4] <calc>/<tool> symbolic execution + result injection\n");
    char buf[512];
    snprintf(buf, sizeof(buf), "Compute <calc>2+3*4</calc> and <tool>sqrt(144)</tool>!");
    size_t len = strlen(buf);
    WuBuToolExecStats st;
    CHECK(wubu_tool_exec_process(buf, sizeof(buf), &len, &st) == 0,
          "tool exec process succeeds");
    CHECK(strstr(buf, "<calc>2+3*4</calc><result>14</result>") != NULL,
          "calc block injected exact result 14");
    CHECK(strstr(buf, "<tool>sqrt(144)</tool><result>12</result>") != NULL,
          "tool block injected exact result 12");
    CHECK(st.blocks == 2u && st.results == 2u && st.errors == 0u,
          "block counters (blocks=%u results=%u)", st.blocks, st.results);

    char snapshot[512];
    memcpy(snapshot, buf, len + 1u);
    size_t len2 = len;
    CHECK(wubu_tool_exec_process(buf, sizeof(buf), &len2, &st) == 0 &&
          len2 == len && strcmp(snapshot, buf) == 0 && st.results == 0u,
          "tool exec is idempotent after injection");

    char bad[256];
    snprintf(bad, sizeof(bad), "<calc>$(touch /tmp/wubu_rlvr_pwn_test)</calc>");
    size_t blen = strlen(bad);
    CHECK(wubu_tool_exec_process(bad, sizeof(bad), &blen, &st) == 0 &&
          st.blocks == 1u && st.errors == 1u &&
          strstr(bad, "<result>error</result>") != NULL,
          "unsafe expression returns error result");
    CHECK(access("/tmp/wubu_rlvr_pwn_test", F_OK) != 0,
          "shell injection produced no side effect");
}

static void test_kvfs_exact_needle(void)
{
    printf("[Test 5] filesystem-backed paged KV exact needle recall from disk\n");
    char dir[512];
    snprintf(dir, sizeof(dir), "/tmp/wubu_rlvr_kvfs_test_%ld", (long)getpid());
    (void)rm_rf(dir);
    (void)mkdir(dir, 0755);

    WuBuKVFSConfig cfg;
    wubu_kvfs_default_config(&cfg, 1u, 16u);
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    cfg.page_tokens = 32u;
    cfg.ram_page_budget = 3u;
    cfg.max_ctx = 4096u;
    cfg.quant_mode = WUBU_KVFS_QUANT_F32;
    cfg.use_mmap = true;

    WuBuKVFSExactNeedleReport rep;
    int rc = wubu_kvfs_exact_needle_bench(&cfg, 4096u, 3u, 4u, &rep);
    CHECK(rc == 0, "exact needle bench ran");
    CHECK(rep.payload_exact, "needle page payload is byte-exact");
    CHECK(fabs(rep.exact_recall - 1.0) < 1e-12, "needle recall == 100%% (%.4f)",
          rep.exact_recall);
    CHECK(rep.needle_tokens_recalled == rep.needle_tokens_total &&
          rep.needle_tokens_total > 0u,
          "all needle tokens recalled (%zu/%zu)",
          rep.needle_tokens_recalled, rep.needle_tokens_total);
    CHECK(rep.topk_hits == rep.n_needles, "all %u needles retrieved in top-k (%u)",
          rep.n_needles, rep.topk_hits);
    CHECK(rep.crc_all_valid, "all paged payload CRCs valid");
    CHECK(rep.disk_reads > 0u && rep.evictions > 0u,
          "pages were evicted and reloaded from disk (evict=%llu reads=%llu)",
          (unsigned long long)rep.evictions, (unsigned long long)rep.disk_reads);
    CHECK(rep.mmap_used, "mmap-backed page reads enabled");
    (void)rm_rf(dir);
}

static void test_live_grpo(void)
{
    printf("[Test 6] live GRPO/RLVR updates on WuBuModel parameters\n");
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 1u;
    cfg.d_model = 32u;
    cfg.n_heads = 4u;
    cfg.d_ff = 64u;
    cfg.ctx_len = 32u;

    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 12345ULL) == 0, "tiny WuBuModel init for RLVR");
    if (m.params == NULL) return;

    double p_before = 0.0;
    CHECK(wubu_rlvr_policy_reward(&m, 0u, &p_before) == 0 &&
          isfinite(p_before) && p_before >= 0.0 && p_before <= 1.0,
          "policy reward prob in [0,1] (%.4f)", p_before);

    WuBuRlvrCfg rc_cfg;
    wubu_rlvr_default_cfg(&rc_cfg);
    rc_cfg.group_size = 8u;
    rc_cfg.steps = 24u;
    rc_cfg.tasks_per_step = 1u;
    rc_cfg.ppo_epochs = 2u;
    rc_cfg.beta = 0.01;
    rc_cfg.lr = 0.05;
    rc_cfg.grad_clip = 1.0;
    rc_cfg.seed = 7ULL;

    WuBuRlvrStats st;
    int rc = wubu_rlvr_grpo_train(&m, &rc_cfg, &st);
    CHECK(rc == 0, "GRPO train returns success");
    CHECK(st.finite, "all losses/grads/params finite");
    CHECK(isfinite(st.mean_loss) && isfinite(st.mean_kl) &&
          isfinite(st.last_grad_norm), "finite optimisation telemetry");
    CHECK(st.params_changed > 0u, "live model parameters updated (%llu)",
          (unsigned long long)st.params_changed);
    CHECK(st.reward_after > st.reward_before,
          "verifiable reward lifted (%.4f -> %.4f, delta=%.4f)",
          st.reward_before, st.reward_after, st.reward_lift);
    CHECK(st.max_bn2 < 0.95, "ball closure preserved during RLVR (max_bn2=%.4f)",
          st.max_bn2);

    /* Re-check reward with an independent policy forward pass. */
    double p_after = 0.0;
    CHECK(wubu_rlvr_policy_reward(&m, 0u, &p_after) == 0 && isfinite(p_after),
          "post-training policy reward finite (%.4f)", p_after);
    wubu_free(&m);
}

int main(void)
{
    printf("=== WuBu RLVR / KVFS / Tool-Exec test suite ===\n");
    test_symbolic_evaluator();
    test_verifier_formats();
    test_advantages();
    test_tool_exec();
    test_kvfs_exact_needle();
    test_live_grpo();
    printf("=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
