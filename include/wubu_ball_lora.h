/*
 * wubu_ball_lora.h -- Global-attention ball-LoRA tangent adapter.
 *
 * Compact low-rank adaptation for the global-attention ball manifold.
 * Kept out of wubu_physics_scale.h because it is an independent training
 * adapter rather than a physics-scaling morphism.
 */
#ifndef WUBU_BALL_LORA_H
#define WUBU_BALL_LORA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    size_t   n_layers;
    size_t   dim;
    size_t   rank;
    double   alpha;
    float   *A;        /* [n_layers * rank * dim] */
    float   *B;        /* [n_layers * dim * rank] */
    uint64_t steps;
} WuBuBallLora;

int  wubu_ball_lora_init(WuBuBallLora *lora, size_t n_layers, size_t dim,
                         size_t rank, double alpha, uint64_t seed);
void wubu_ball_lora_free(WuBuBallLora *lora);
size_t wubu_ball_lora_params(const WuBuBallLora *lora);
int  wubu_ball_lora_forward(const WuBuBallLora *lora, size_t layer,
                            const float *x, float *y, size_t n_vec);
int  wubu_ball_lora_backward(const WuBuBallLora *lora, size_t layer,
                             const float *x, const float *dy,
                             float *dx, float *dA, float *dB, size_t n_vec);
int  wubu_ball_lora_step(WuBuBallLora *lora, size_t layer,
                         const float *x, const float *dy,
                         size_t n_vec, double lr);
int  wubu_ball_lora_save(const WuBuBallLora *lora, const char *path);
int  wubu_ball_lora_load(WuBuBallLora *lora, const char *path);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_BALL_LORA_H */
