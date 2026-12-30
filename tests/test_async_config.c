#include "wubu_model.h"
#include <stdio.h>

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s\n", msg);                                      \
            return 1;                                                          \
        }                                                                      \
    } while (0)

int main(void)
{
    WuBuTrainConfig zeroed = {0};
    CHECK(wubu_async_max_staleness_resolve(&zeroed) == 1,
          "zero-initialized config must default to staleness 1");
    WuBuTrainConfig disabled = {0};
    disabled.async_max_staleness = -1;
    CHECK(wubu_async_max_staleness_resolve(&disabled) == 0,
          "negative staleness must disable dropping");
    WuBuTrainConfig explicit_budget = {0};
    explicit_budget.async_max_staleness = 3;
    CHECK(wubu_async_max_staleness_resolve(&explicit_budget) == 3,
          "explicit staleness budget must be preserved");
    CHECK(wubu_async_max_staleness_resolve(NULL) == 0,
          "null config must resolve to disabled");
    printf("PASS async_config_default\n");
    return 0;
}
