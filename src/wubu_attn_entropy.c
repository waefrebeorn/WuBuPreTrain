#include "wubu_model.h"

#include <math.h>
#include <stdatomic.h>
#include <stdint.h>

/* Attention entropy collapse telemetry for the live CPU trainer. The counter
 * is reset by the trainer and drained into WuBuTrainStats / the summary line. */
static _Atomic uint64_t g_wubu_attn_collapse_rows = 0ULL;

void wubu_model_attn_collapse_reset(void)
{
    atomic_store(&g_wubu_attn_collapse_rows, 0ULL);
}
uint64_t wubu_model_attn_collapse_rows(void)
{
    return atomic_load(&g_wubu_attn_collapse_rows);
}
void wubu_model_attn_collapse_add(uint64_t n)
{
    atomic_fetch_add(&g_wubu_attn_collapse_rows, n);
}

/* Resolve the attention entropy floor: >0 absolute nats, <0 auto = 0.1*log(W)
 * (fraction of the maximum possible causal-window entropy), 0 disables. */
double wubu_attn_entropy_floor_eff(const WuBuConfig *cfg)
{
    if (!cfg) return 0.0;
    double f = (double)cfg->attn_entropy_floor;
    if (f < 0.0) {
        double w = (cfg->attn_window > 1u) ? (double)cfg->attn_window : 2.0;
        f = 0.10 * log(w);
    }
    return (f > 0.0) ? f : 0.0;
}
