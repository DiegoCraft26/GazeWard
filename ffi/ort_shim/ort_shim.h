#ifndef GAZEWARD_ORT_SHIM_H
#define GAZEWARD_ORT_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GW_ORT_ABI_VERSION 1

#define GW_ORT_OK         0
#define GW_ORT_ERR_ARG    (-1)
#define GW_ORT_ERR_DLL    (-2)
#define GW_ORT_ERR_INIT   (-3)
#define GW_ORT_ERR_RUN    (-4)
#define GW_ORT_ERR_OUTPUT (-5)

#define GW_ORT_EP_CPU      0
#define GW_ORT_EP_DIRECTML 1

typedef struct gw_ort_session gw_ort_session_t;

typedef struct gw_ort_detection {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
    int32_t class_id;
} gw_ort_detection_t;

int32_t gw_ort_abi_version(void);
int32_t gw_ort_last_error(char* buf, int32_t buf_cap);

int32_t gw_ort_session_create(
    const char* model_path,
    const char* dll_dir,
    int32_t ep_mode,
    int32_t device_id,
    int32_t cpu_threads,
    gw_ort_session_t** out_sess,
    int32_t* out_active_ep
);

void gw_ort_session_destroy(gw_ort_session_t* sess);

int32_t gw_ort_detect_rgb(
    gw_ort_session_t* sess,
    const uint8_t* rgb_bytes,
    size_t rgb_len,
    int32_t img_w,
    int32_t img_h,
    float score_thresh,
    int32_t max_dets,
    gw_ort_detection_t* out_dets,
    int32_t* out_count,
    double* out_infer_ms
);

int32_t gw_ort_embed_rgb(
    gw_ort_session_t* sess,
    const uint8_t* rgb_bytes,
    size_t rgb_len,
    int32_t img_w,
    int32_t img_h,
    float* out_emb,
    size_t out_emb_cap,
    double* out_infer_ms
);

// Flat Blood FFI convenience wrappers (opaque u64 handle, slice-based buffers)
uint64_t gw_ort_open(
    const char* model_path,
    const char* dll_dir,
    int32_t ep_mode,
    int32_t device_id,
    int32_t cpu_threads,
    int32_t* out_active_ep,
    size_t out_active_ep_len
);

void gw_ort_close(uint64_t handle);

// Returns detection count (>= 0) on success, or negative GW_ORT_ERR_* on failure.
// Writes 6 floats per detection into out_boxes6: [x1, y1, x2, y2, score, (float)class_id].
// Writes inference latency (ms) into out_meta[0] when out_meta_len >= 1.
int32_t gw_ort_detect_flat(
    uint64_t handle,
    const uint8_t* rgb_bytes,
    size_t rgb_len,
    int32_t img_w,
    int32_t img_h,
    float score_thresh,
    int32_t max_dets,
    float* out_boxes6,
    size_t out_boxes6_len,
    double* out_meta,
    size_t out_meta_len
);

// Returns embedding length (768) on success, or negative GW_ORT_ERR_* on failure.
int32_t gw_ort_embed_flat(
    uint64_t handle,
    const uint8_t* rgb_bytes,
    size_t rgb_len,
    int32_t img_w,
    int32_t img_h,
    float* out_emb,
    size_t out_emb_len,
    double* out_meta,
    size_t out_meta_len
);

int32_t gw_ort_last_error_slice(uint8_t* out_buf, size_t out_buf_len);

#ifdef __cplusplus
}
#endif

#endif // GAZEWARD_ORT_SHIM_H
