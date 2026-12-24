#include "hello_shim.h"

GW_API int32_t gw_hello_add(int32_t a, int32_t b) {
    return (int32_t)((uint32_t)a + (uint32_t)b);
}

GW_API int32_t gw_hello_abi_version(void) {
    return 1;
}
