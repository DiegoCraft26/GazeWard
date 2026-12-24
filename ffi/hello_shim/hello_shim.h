#ifndef GAZEWARD_HELLO_SHIM_H
#define GAZEWARD_HELLO_SHIM_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(GW_HELLO_BUILD_DLL)
#define GW_API __declspec(dllexport)
#elif defined(_WIN32) && defined(GW_HELLO_USE_DLL)
#define GW_API __declspec(dllimport)
#else
#define GW_API
#endif

/* Returns a + b to verify Blood-to-C11 FFI linking on Windows 11. */
GW_API int32_t gw_hello_add(int32_t a, int32_t b);

/* Returns the shim ABI version (1). */
GW_API int32_t gw_hello_abi_version(void);

#ifdef __cplusplus
}
#endif

#endif /* GAZEWARD_HELLO_SHIM_H */
