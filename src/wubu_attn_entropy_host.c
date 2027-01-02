/* Attention entropy floor resolution, kept out of wubu_model.c so libwubu_gpu.a
 * can link it (the CUDA trainer references the same helper). */
#include "wubu_model.h"
#include <math.h>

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
