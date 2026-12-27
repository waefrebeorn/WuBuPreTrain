/*
 * wubu_cli_wiring.h -- Shared live-CLI execution paths for the Phase 8
 * NeMo SLERM modules.
 *
 * Both `wubu`/`wubu_fast` (src/wubu_main.c) and `wubuos`/`wubuos_fast`
 * (src/wubu_os_main.c) parse their own flags and then call these helpers so
 * the two binaries execute the identical module code and emit identical
 * telemetry.  Every geometry, threshold and loop bound is passed in through
 * the caller-owned library configs; nothing is baked in here.
 */
#ifndef WUBU_CLI_WIRING_H
#define WUBU_CLI_WIRING_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "wubu_nemo_data.h"
#include "wubu_nemo_gym.h"
#include "wubu_nemo_guard_eval.h"
#include "wubu_nemo_speech.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_CLI_GYM_MODE_EVAL       1
#define WUBU_CLI_GYM_MODE_EXPERIMENT 2
#define WUBU_CLI_GYM_MODE_HARDEN     3

/* Deterministic tone fixture shared by the --nemo-speech CLI smoke. */
void wubu_cli_synth_tone(double *buffer, uint32_t count, double sample_rate,
                         uint64_t seed);

/* Scale nested ball tiers proportionally when a caller overrides max_bn2. */
void wubu_cli_gym_apply_max_bn2(WuBuNemoGymConfig *cfg, double max_bn2);

/* Each runner returns 0 on success, non-zero on a gate/config/fixture failure. */
int wubu_cli_run_nemo_gym(const WuBuNemoGymConfig *cfg, int mode, FILE *out);
int wubu_cli_run_nemo_guard(const WuBuGuardPolicy *policy,
                            const char *text, FILE *out);
int wubu_cli_run_nemo_speech(const WuBuSpeechCfg *cfg, uint32_t frames,
                             FILE *out);
int wubu_cli_run_nemo_curator(const WuBuNemoConfig *cfg,
                              FILE *in, FILE *out, FILE *stats_out);

/* Bridge `--teacher-pool` to scripts/wubu_teacher_pool.py with argv-only exec
 * (no shell).  `workflow` selects the sub-command (`status`, `doctor`, ...). */
int wubu_cli_run_teacher_pool(const char *script, const char *workflow,
                              const char *json_out, const char *secrets_file,
                              bool no_secrets_file, FILE *out);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_CLI_WIRING_H */