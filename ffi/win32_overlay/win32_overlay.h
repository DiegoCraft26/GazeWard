#ifndef GAZEWARD_WIN32_OVERLAY_H
#define GAZEWARD_WIN32_OVERLAY_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GW_OV_ABI_VERSION 1

#define GW_OV_OK 0
#define GW_OV_ERR_INVALID -1
#define GW_OV_ERR_ACCESS_LOST -2
#define GW_OV_ERR_TIMEOUT -3
#define GW_OV_ERR_INIT -4
#define GW_OV_ERR_AFFINITY -5

int32_t gw_ov_abi_version(void);
uint64_t gw_ov_create(void);
void gw_ov_destroy(uint64_t handle);

/* Returns 1 iff GetWindowDisplayAffinity succeeds and equals WDA_EXCLUDEFROMCAPTURE (0x11). */
int32_t gw_ov_verify_affinity(uint64_t handle);

/*
 * Polls the current foreground window (skipping own overlay HWND, hidden, or minimized windows).
 * Writes UTF-8 lowercase executable basename into exe_buf (not NUL-terminated) and fills
 * out_rect4 = [left, top, right, bottom]. Returns basename length > 0, or 0 if none/self.
 */
int32_t gw_ov_poll_foreground(uint64_t handle, uint8_t* exe_buf, int32_t exe_cap, int32_t* out_rect4);

/*
 * Captures the desktop rectangle [left, top, right, bottom] via DXGI Desktop Duplication,
 * downsamples to fit max_side, and writes packed RGB bytes into out_rgb.
 * Sets out_wh2 = [out_w, out_h]. Returns written RGB byte count > 0, or GW_OV_ERR_*.
 */
int32_t gw_ov_capture_rect_rgb(
    uint64_t handle,
    int32_t left,
    int32_t top,
    int32_t right,
    int32_t bottom,
    int32_t max_side,
    uint8_t* out_rgb,
    int32_t out_cap,
    int32_t* out_wh2
);

/*
 * Composites soft blurred rounded mask boxes over [left, top, right, bottom] using a
 * click-through layered window protected by WDA_EXCLUDEFROMCAPTURE.
 * boxes4 holds box_count * 4 normalized floats [x1, y1, x2, y2] in [0, 1].
 */
int32_t gw_ov_render_masks(
    uint64_t handle,
    int32_t left,
    int32_t top,
    int32_t right,
    int32_t bottom,
    const float* boxes4,
    int32_t box_count,
    int32_t blur_radius
);

void gw_ov_hide(uint64_t handle);
int32_t gw_ov_last_error_slice(uint8_t* out_buf, int32_t cap);

#ifdef __cplusplus
}
#endif

#endif /* GAZEWARD_WIN32_OVERLAY_H */
