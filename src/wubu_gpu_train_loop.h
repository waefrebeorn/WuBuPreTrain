/*
 * wubu_gpu_train_loop.h -- device-resident GPU training loop entry points.
 *
 * Declares the front doors implemented by wubu_gpu_train_loop.c so the plumber
 * call graph can attribute those exports to their module. The declarations are
 * re-exported through wubu_gpu_backend.h for existing callers.
 */
#ifndef WUBU_GPU_TRAIN_LOOP_H
#define WUBU_GPU_TRAIN_LOOP_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "wubu_model.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Progressive context schedule helpers shared by the CPU and device loops.
 * The parser validates that every stage is >= 2, fits the training buffer and
 * stays within WUBU_KVFS_MAX_CTX_LIMIT; it returns 0 with *out_n == 0 when the
 * schedule is unset. Stage selection uses the resumed global step so a run
 * that resumes mid-ramp continues from the current stage instead of restarting
 * at stage 0. */
int wubu_ctx_schedule_parse(const char *schedule, size_t train_len,
                            uint32_t *stages, size_t cap, size_t *out_n);
size_t wubu_ctx_schedule_stage(size_t n_stages, uint64_t global_step,
                               uint64_t total_steps);

/* Training-loop front doors that run the WuBu default graph on the GPU
 * trainer. They fail with -3 instead of silently falling back to CPU when the
 * active backend/config cannot train on device. The checkpoint written by
 * wubu_save() is byte-identical in format to the CPU trainer's. */
int wubu_gpu_train_buffer(WuBuModel *m, const uint8_t *train_data, size_t train_len,
                          const uint8_t *val_data, size_t val_len,
                          const WuBuTrainConfig *tcfg, WuBuTrainStats *out_stats);
int wubu_gpu_train_stream(WuBuModel *m, FILE *stream_in, size_t ring_bytes,
                          const uint8_t *val_data, size_t val_len,
                          const WuBuTrainConfig *tcfg, WuBuTrainStats *out_stats);

/* CLI hand-off: when a GPU backend was explicitly selected, wubu_train() and
 * wubu_train_stream() route through the device trainer instead of the CPU
 * loop. An unsupported configuration is an error, never a silent CPU run. */
void wubu_gpu_set_training_requested(int on);
int wubu_gpu_training_requested(void);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_GPU_TRAIN_LOOP_H */
