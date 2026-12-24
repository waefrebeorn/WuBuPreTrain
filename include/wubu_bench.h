/*
 * wubu_bench.h -- Standard v3 Benchmarks for WuBuPreTrain (CPU).
 *
 * 1. CPU GEMM Microkernel GFLOPS (AVX2+FMA 4x8 vs Portable 4x4, Z-order vs Row-Major)
 * 2. Canonical Hyperbolic Hierarchy Benchmark (Nickel & Kiela 2017 / Sala 2018):
 *      Balanced Binary Tree (depth 6, 127 nodes, 8001 pairs),
 *      WuBu Nested Poincare Ball vs Parameter-Matched Euclidean (D_avg, mAP, Spearman rho)
 * 3. Canonical TinyShakespeare (Karpathy input.txt, 1,115,394 bytes, 90/10 split):
 *      WuBu Nested Poincare Recurrent SSM vs Parameter-Matched Euclidean SSM
 *      (val loss, val BPC, val perplexity, tokens/sec, live sampled Shakespeare)
 */
#ifndef WUBU_BENCH_H
#define WUBU_BENCH_H

#include <stddef.h>
#include <stdbool.h>

typedef struct {
    const char *isa_name;
    double      gflops_256_zorder;
    double      gflops_256_row;
    double      gflops_512_zorder;
    double      gflops_512_row;
} WuBuGemmBenchResult;

typedef struct {
    size_t n_nodes;
    size_t dim;
    size_t params_each;
    double wubu_d_avg;
    double wubu_map;
    double wubu_spearman;
    double wubu_final_c;
    double wubu_ms;
    double euc_d_avg;
    double euc_map;
    double euc_spearman;
    double euc_ms;
} WuBuTreeBenchResult;

typedef struct {
    bool   used_canonical_file;
    size_t corpus_bytes;
    size_t vocab_size;
    size_t wubu_params;
    size_t euc_params;
    double wubu_train_loss;
    double wubu_val_loss;
    double wubu_val_bpc;
    double wubu_val_ppl;
    double wubu_tok_per_sec;
    double wubu_ms;
    double euc_train_loss;
    double euc_val_loss;
    double euc_val_bpc;
    double euc_val_ppl;
    double euc_tok_per_sec;
    double euc_ms;
    char   wubu_sample[128];
} WuBuShakeBenchResult;

void wubu_bench_gemm(WuBuGemmBenchResult *out);
int  wubu_bench_tree_hierarchy(size_t depth, size_t dim, int steps, WuBuTreeBenchResult *out);
int  wubu_bench_tinyshakespeare(const char *path, int num_workers, int steps, WuBuShakeBenchResult *out);
int  wubu_bench_run_all(void);

#endif /* WUBU_BENCH_H */
