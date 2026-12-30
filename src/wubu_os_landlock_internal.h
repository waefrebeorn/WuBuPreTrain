/* Private Landlock domain state.  Public callers see only an opaque handle. */
#ifndef WUBU_OS_LANDLOCK_INTERNAL_H
#define WUBU_OS_LANDLOCK_INTERNAL_H

#include "wubu_os_landlock.h"

struct WuBuOSLandlockDomain {
    WuBuOSLandlockCfg   cfg;
    WuBuOSLandlockRoot *roots;
    uint32_t            root_count;
    uint32_t            root_cap;
    uint32_t            abi;
    uint64_t            handled_access_fs;
    bool                enforced;
};

int wubu_os_landlock_init(WuBuOSLandlockDomain *domain,
                          const WuBuOSLandlockCfg *cfg);

#endif /* WUBU_OS_LANDLOCK_INTERNAL_H */
