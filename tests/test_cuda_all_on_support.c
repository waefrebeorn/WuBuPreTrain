/* CPU-side gate: the CUDA trainer support predicate must accept the
 * combined all-on default preset. This does not launch a kernel. */
#include "wubu_model.h"
#include <stdio.h>
#include <string.h>

int wubu_cuda_trainer_config_supported(const WuBuConfig *cfg, const char **reason);

int main(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    const char *why = NULL;
    int ok = wubu_cuda_trainer_config_supported(&cfg, &why);
    printf("cuda all-on support: supported=%d huginn=%u loops=%u mp2s=%u loxorel=%u lorentz=%u mobius=%u geodesic=%u shell=%u moe=%u reason=%s\n",
           ok,
           (unsigned)cfg.huginn, (unsigned)cfg.n_loops, (unsigned)cfg.mp2s,
           (unsigned)cfg.loxorel, (unsigned)cfg.lorentz_readout,
           (unsigned)cfg.mobius_proj, (unsigned)cfg.geodesic_decode,
           (unsigned)cfg.shell_router, (unsigned)cfg.curv_moe_experts,
           why ? why : "-");
    if (!ok) return 1;
    if (cfg.huginn == 0u || cfg.mp2s == 0u || cfg.lorentz_readout == 0u ||
        cfg.geodesic_decode == 0u || cfg.shell_router == 0u) {
        fprintf(stderr, "cuda all-on support: tiny preset is not the all-on default\n");
        return 1;
    }
    return 0;
}
