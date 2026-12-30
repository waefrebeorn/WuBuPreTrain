#include "wubu_model.h"
#include <stdio.h>

int main(void)
{
    WuBuTrainConfig zeroed = {0};
    if (wubu_async_max_staleness_resolve(&zeroed) != 1) {
        fprintf(stderr, "zero-initialized config must default to staleness 1\n");
        return 1;
    }
    WuBuTrainConfig disabled = {0};
    disabled.async_max_staleness = -1;
    if (wubu_async_max_staleness_resolve(&disabled) != 0) {
        fprintf(stderr, "negative staleness must disable dropping\n");
        return 1;
    }
    WuBuTrainConfig explicit_budget = {0};
    explicit_budget.async_max_staleness = 3;
    if (wubu_async_max_staleness_resolve(&explicit_budget) != 3) {
        fprintf(stderr, "explicit staleness budget must be preserved\n");
        return 1;
    }
    if (wubu_async_max_staleness_resolve(NULL) != 0) {
        fprintf(stderr, "null config must resolve to disabled\n");
        return 1;
    }
    printf("PASS async_config_default\n");
    return 0;
}
