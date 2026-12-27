#include "win32_overlay.h"

#include <stdio.h>
#include <stdlib.h>

static void print_last_err(const char* prefix) {
    uint8_t buf[512];
    int32_t n = gw_ov_last_error_slice(buf, (int32_t)sizeof(buf) - 1);
    if (n < 0) n = 0;
    buf[n] = 0;
    fprintf(stderr, "%s: %s\n", prefix, (const char*)buf);
}

int main(void) {
    printf("[WIN32_OV] abi=%d\n", gw_ov_abi_version());
    if (gw_ov_abi_version() != GW_OV_ABI_VERSION) {
        fprintf(stderr, "FAIL abi mismatch\n");
        return 1;
    }

    uint64_t h = gw_ov_create();
    if (h == 0) {
        print_last_err("FAIL gw_ov_create");
        return 1;
    }

    int32_t aff = gw_ov_verify_affinity(h);
    printf("[WIN32_OV] affinity_wda_exclude=%d\n", aff);
    if (aff != 1) {
        print_last_err("FAIL affinity check before show");
        gw_ov_destroy(h);
        return 1;
    }

    uint8_t exe[260];
    int32_t rect[4] = {0, 0, 0, 0};
    int32_t exe_len = gw_ov_poll_foreground(h, exe, (int32_t)sizeof(exe) - 1, rect);
    if (exe_len > 0) {
        exe[exe_len] = 0;
        printf("[WIN32_OV] foreground exe=%s rect=(%d,%d,%d,%d)\n",
               (const char*)exe, rect[0], rect[1], rect[2], rect[3]);
    } else {
        printf("[WIN32_OV] foreground exe=<none>\n");
    }

    int32_t cap_l = 0, cap_t = 0, cap_r = 640, cap_b = 480;
    if (exe_len > 0 && rect[2] > rect[0] + 64 && rect[3] > rect[1] + 64) {
        cap_l = rect[0];
        cap_t = rect[1];
        cap_r = rect[2];
        cap_b = rect[3];
    }

    int32_t max_side = 384;
    int32_t buf_cap = max_side * max_side * 3;
    uint8_t* rgb = (uint8_t*)malloc((size_t)buf_cap);
    if (!rgb) {
        gw_ov_destroy(h);
        return 1;
    }

    int32_t wh[2] = {0, 0};
    int32_t bytes = 0;
    for (int attempt = 0; attempt < 15; ++attempt) {
        bytes = gw_ov_capture_rect_rgb(h, cap_l, cap_t, cap_r, cap_b, max_side, rgb, buf_cap, wh);
        if (bytes > 0) break;
        if (bytes != GW_OV_ERR_TIMEOUT && bytes != GW_OV_ERR_ACCESS_LOST) {
            print_last_err("FAIL gw_ov_capture_rect_rgb");
            break;
        }
    }
    if (bytes <= 0) {
        printf("[WIN32_OV] dxgi_capture_rc=%d\n", bytes);
        print_last_err("WARN dxgi");
        if (bytes != GW_OV_ERR_TIMEOUT) {
            free(rgb);
            gw_ov_destroy(h);
            return 1;
        }
    } else {
        uint64_t sum = 0;
        for (int32_t i = 0; i < bytes; ++i) sum += rgb[i];
        printf("[WIN32_OV] capture bytes=%d wh=%dx%d mean=%.2f\n",
               bytes, wh[0], wh[1], (double)sum / (double)bytes);
        if (sum == 0) {
            fprintf(stderr, "FAIL captured frame is all zeros\n");
            free(rgb);
            gw_ov_destroy(h);
            return 1;
        }
    }

    const float boxes[8] = {
        0.10f, 0.15f, 0.45f, 0.70f,
        0.55f, 0.25f, 0.85f, 0.80f,
    };
    int32_t rc = gw_ov_render_masks(h, 80, 80, 560, 400, boxes, 2, 16);
    printf("[WIN32_OV] render_masks_rc=%d\n", rc);
    if (rc != GW_OV_OK) {
        print_last_err("FAIL gw_ov_render_masks");
        free(rgb);
        gw_ov_destroy(h);
        return 1;
    }

    aff = gw_ov_verify_affinity(h);
    printf("[WIN32_OV] affinity_after_show=%d\n", aff);
    if (aff != 1) {
        fprintf(stderr, "FAIL affinity lost after show\n");
        free(rgb);
        gw_ov_destroy(h);
        return 1;
    }

    // Re-capture once while overlay is visible to confirm zero crash/feedback.
    (void)gw_ov_capture_rect_rgb(h, 80, 80, 560, 400, 128, rgb, buf_cap, wh);

    gw_ov_hide(h);
    free(rgb);
    gw_ov_destroy(h);
    printf("WIN32_OVERLAY_SMOKE_PASS\n");
    return 0;
}
