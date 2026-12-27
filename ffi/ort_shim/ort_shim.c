#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#define ORT_API_MANUAL_INIT
#include "onnxruntime_c_api.h"
#include "ort_shim.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char g_last_err[512] = "";

static void set_err(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(g_last_err, sizeof(g_last_err), fmt, args);
    va_end(args);
}

static void clear_err(void) {
    g_last_err[0] = '\0';
}

typedef const OrtApiBase*(ORT_API_CALL* gw_get_api_base_fn)(void);
typedef OrtStatus*(ORT_API_CALL* gw_append_dml_fn)(OrtSessionOptions*, int);

struct gw_ort_session {
    HMODULE dll;
    const OrtApi* api;
    OrtEnv* env;
    OrtSession* session;
    OrtMemoryInfo* mem_info;
    char* input_name;
    int32_t input_h;
    int32_t input_w;
    size_t output_count;
    char** output_names;
    int32_t dets_idx;
    int32_t labels_idx;
    int32_t masks_idx;
    int32_t emb_idx;
    int32_t active_ep;
    float* input_buf;
    size_t input_elems;
};

static int str_contains_ci(const char* haystack, const char* needle) {
    if (!haystack || !needle) return 0;
    size_t nlen = strlen(needle);
    if (nlen == 0) return 1;
    for (const char* p = haystack; *p != '\0'; ++p) {
        size_t i = 0;
        while (i < nlen && p[i] != '\0') {
            unsigned char ca = (unsigned char)p[i];
            unsigned char cb = (unsigned char)needle[i];
            if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca - 'A' + 'a');
            if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb - 'A' + 'a');
            if (ca != cb) break;
            ++i;
        }
        if (i == nlen) return 1;
    }
    return 0;
}

static wchar_t* utf8_to_wide(const char* src) {
    if (!src) return NULL;
    int needed = MultiByteToWideChar(CP_UTF8, 0, src, -1, NULL, 0);
    if (needed <= 0) return NULL;
    wchar_t* out = (wchar_t*)malloc((size_t)needed * sizeof(wchar_t));
    if (!out) return NULL;
    if (MultiByteToWideChar(CP_UTF8, 0, src, -1, out, needed) <= 0) {
        free(out);
        return NULL;
    }
    return out;
}

static char* dup_str(const char* src) {
    if (!src) return NULL;
    size_t n = strlen(src) + 1;
    char* out = (char*)malloc(n);
    if (out) memcpy(out, src, n);
    return out;
}

static double qpc_ms_diff(LARGE_INTEGER start, LARGE_INTEGER end, LARGE_INTEGER freq) {
    if (freq.QuadPart <= 0) return 0.0;
    return ((double)(end.QuadPart - start.QuadPart) * 1000.0) / (double)freq.QuadPart;
}

static float sigmoidf_clamped(float x) {
    if (x > 80.0f) return 1.0f;
    if (x < -80.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}

static void resize_normalize_rgb_nchw(
    const uint8_t* rgb,
    int32_t src_w,
    int32_t src_h,
    int32_t dst_w,
    int32_t dst_h,
    float* dst_nchw
) {
    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float stdv[3] = {0.229f, 0.224f, 0.225f};
    const size_t plane = (size_t)dst_w * (size_t)dst_h;
    const float scale_x = (float)src_w / (float)dst_w;
    const float scale_y = (float)src_h / (float)dst_h;

    for (int32_t y = 0; y < dst_h; ++y) {
        float sy = ((float)y + 0.5f) * scale_y - 0.5f;
        if (sy < 0.0f) sy = 0.0f;
        if (sy > (float)(src_h - 1)) sy = (float)(src_h - 1);
        int32_t y0 = (int32_t)floorf(sy);
        int32_t y1 = (y0 + 1 < src_h) ? (y0 + 1) : y0;
        float fy = sy - (float)y0;
        float wy0 = 1.0f - fy;

        for (int32_t x = 0; x < dst_w; ++x) {
            float sx = ((float)x + 0.5f) * scale_x - 0.5f;
            if (sx < 0.0f) sx = 0.0f;
            if (sx > (float)(src_w - 1)) sx = (float)(src_w - 1);
            int32_t x0 = (int32_t)floorf(sx);
            int32_t x1 = (x0 + 1 < src_w) ? (x0 + 1) : x0;
            float fx = sx - (float)x0;
            float wx0 = 1.0f - fx;

            const uint8_t* p00 = rgb + ((size_t)y0 * (size_t)src_w + (size_t)x0) * 3;
            const uint8_t* p01 = rgb + ((size_t)y0 * (size_t)src_w + (size_t)x1) * 3;
            const uint8_t* p10 = rgb + ((size_t)y1 * (size_t)src_w + (size_t)x0) * 3;
            const uint8_t* p11 = rgb + ((size_t)y1 * (size_t)src_w + (size_t)x1) * 3;
            size_t out_idx = (size_t)y * (size_t)dst_w + (size_t)x;

            for (int c = 0; c < 3; ++c) {
                float top = (float)p00[c] * wx0 + (float)p01[c] * fx;
                float bot = (float)p10[c] * wx0 + (float)p11[c] * fx;
                float val = (top * wy0 + bot * fy) * (1.0f / 255.0f);
                dst_nchw[(size_t)c * plane + out_idx] = (val - mean[c]) / stdv[c];
            }
        }
    }
}

static int cmp_det_desc(const void* a, const void* b) {
    const gw_ort_detection_t* da = (const gw_ort_detection_t*)a;
    const gw_ort_detection_t* db = (const gw_ort_detection_t*)b;
    if (db->score > da->score) return 1;
    if (db->score < da->score) return -1;
    return 0;
}

static void free_ort_status(const OrtApi* api, OrtStatus* st) {
    if (st && api) api->ReleaseStatus(st);
}

int32_t gw_ort_abi_version(void) {
    return GW_ORT_ABI_VERSION;
}

int32_t gw_ort_last_error(char* buf, int32_t buf_cap) {
    if (!buf || buf_cap <= 0) return GW_ORT_ERR_ARG;
    size_t len = strlen(g_last_err);
    size_t copy_n = (len < (size_t)(buf_cap - 1)) ? len : (size_t)(buf_cap - 1);
    if (copy_n > 0) memcpy(buf, g_last_err, copy_n);
    buf[copy_n] = '\0';
    return (int32_t)copy_n;
}

int32_t gw_ort_last_error_slice(uint8_t* out_buf, size_t out_buf_len) {
    if (!out_buf || out_buf_len == 0) return 0;
    size_t len = strlen(g_last_err);
    size_t copy_n = (len < out_buf_len) ? len : out_buf_len;
    if (copy_n > 0) memcpy(out_buf, g_last_err, copy_n);
    return (int32_t)copy_n;
}

static int32_t create_ort_session_with_opts(
    gw_ort_session_t* s,
    const wchar_t* wmodel,
    int32_t want_dml,
    int32_t device_id,
    int32_t cpu_threads
) {
    OrtSessionOptions* opts = NULL;
    OrtStatus* st = s->api->CreateSessionOptions(&opts);
    if (st || !opts) {
        set_err("CreateSessionOptions failed: %s", st ? s->api->GetErrorMessage(st) : "null");
        free_ort_status(s->api, st);
        return GW_ORT_ERR_INIT;
    }

    st = s->api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);
    if (st) {
        free_ort_status(s->api, st);
    }

    int32_t active_ep = GW_ORT_EP_CPU;
    if (want_dml) {
        FARPROC raw_sym = GetProcAddress(s->dll, "OrtSessionOptionsAppendExecutionProvider_DML");
        if (raw_sym) {
            gw_append_dml_fn append_dml = NULL;
            memcpy(&append_dml, &raw_sym, sizeof(append_dml));
            OrtStatus* st_seq = s->api->SetSessionExecutionMode(opts, ORT_SEQUENTIAL);
            free_ort_status(s->api, st_seq);
            OrtStatus* st_mem = s->api->DisableMemPattern(opts);
            free_ort_status(s->api, st_mem);
            OrtStatus* st_dml = append_dml(opts, device_id);
            if (!st_dml) {
                active_ep = GW_ORT_EP_DIRECTML;
            } else {
                set_err("DirectML EP init failed: %s", s->api->GetErrorMessage(st_dml));
                free_ort_status(s->api, st_dml);
                s->api->ReleaseSessionOptions(opts);
                return GW_ORT_ERR_INIT;
            }
        } else {
            s->api->ReleaseSessionOptions(opts);
            set_err("OrtSessionOptionsAppendExecutionProvider_DML not exported by loaded DLL");
            return GW_ORT_ERR_INIT;
        }
    } else {
        int threads = (cpu_threads > 0) ? cpu_threads : 4;
        OrtStatus* st_t = s->api->SetIntraOpNumThreads(opts, threads);
        free_ort_status(s->api, st_t);
        OrtStatus* st_i = s->api->SetInterOpNumThreads(opts, 1);
        free_ort_status(s->api, st_i);
    }

    st = s->api->CreateSession(s->env, wmodel, opts, &s->session);
    s->api->ReleaseSessionOptions(opts);
    if (st || !s->session) {
        set_err("CreateSession failed: %s", st ? s->api->GetErrorMessage(st) : "null");
        free_ort_status(s->api, st);
        return GW_ORT_ERR_INIT;
    }

    s->active_ep = active_ep;
    return GW_ORT_OK;
}

int32_t gw_ort_session_create(
    const char* model_path,
    const char* dll_dir,
    int32_t ep_mode,
    int32_t device_id,
    int32_t cpu_threads,
    gw_ort_session_t** out_sess,
    int32_t* out_active_ep
) {
    clear_err();
    if (!model_path || !dll_dir || !out_sess) {
        set_err("null argument in gw_ort_session_create");
        return GW_ORT_ERR_ARG;
    }
    *out_sess = NULL;
    if (out_active_ep) *out_active_ep = GW_ORT_EP_CPU;

    size_t dll_path_len = strlen(dll_dir) + strlen("\\onnxruntime.dll") + 2;
    char* dll_path_u8 = (char*)malloc(dll_path_len);
    if (!dll_path_u8) {
        set_err("out of memory");
        return GW_ORT_ERR_INIT;
    }
    snprintf(dll_path_u8, dll_path_len, "%s\\onnxruntime.dll", dll_dir);

    wchar_t* wdll = utf8_to_wide(dll_path_u8);
    wchar_t* wmodel = utf8_to_wide(model_path);
    free(dll_path_u8);
    if (!wdll || !wmodel) {
        free(wdll);
        free(wmodel);
        set_err("UTF-8 path conversion failed");
        return GW_ORT_ERR_ARG;
    }

    gw_ort_session_t* s = (gw_ort_session_t*)calloc(1, sizeof(gw_ort_session_t));
    if (!s) {
        free(wdll);
        free(wmodel);
        set_err("out of memory");
        return GW_ORT_ERR_INIT;
    }
    s->dets_idx = -1;
    s->labels_idx = -1;
    s->masks_idx = -1;
    s->emb_idx = -1;

    s->dll = LoadLibraryExW(wdll, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    free(wdll);
    if (!s->dll) {
        DWORD le = GetLastError();
        free(wmodel);
        free(s);
        set_err("LoadLibraryExW(onnxruntime.dll) failed (err=%lu)", (unsigned long)le);
        return GW_ORT_ERR_DLL;
    }

    FARPROC raw_base = GetProcAddress(s->dll, "OrtGetApiBase");
    if (!raw_base) {
        free(wmodel);
        gw_ort_session_destroy(s);
        set_err("GetProcAddress(OrtGetApiBase) failed");
        return GW_ORT_ERR_DLL;
    }
    gw_get_api_base_fn get_api_base = NULL;
    memcpy(&get_api_base, &raw_base, sizeof(get_api_base));
    const OrtApiBase* base = get_api_base();
    if (!base) {
        free(wmodel);
        gw_ort_session_destroy(s);
        set_err("OrtGetApiBase returned null");
        return GW_ORT_ERR_DLL;
    }

    // Try API 24 (supported by ORT 1.24.4 DirectML and 1.32.0 CPU), fall back cleanly to 21/17.
    const uint32_t api_vers[] = {24u, 21u, 17u};
    for (size_t i = 0; i < sizeof(api_vers) / sizeof(api_vers[0]); ++i) {
        s->api = base->GetApi(api_vers[i]);
        if (s->api) break;
    }
    if (!s->api) {
        free(wmodel);
        gw_ort_session_destroy(s);
        set_err("OrtApiBase->GetApi failed for versions 24/21/17");
        return GW_ORT_ERR_DLL;
    }

    OrtStatus* st = s->api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "gazeward_ort_shim", &s->env);
    if (st || !s->env) {
        set_err("CreateEnv failed: %s", st ? s->api->GetErrorMessage(st) : "null");
        free_ort_status(s->api, st);
        free(wmodel);
        gw_ort_session_destroy(s);
        return GW_ORT_ERR_INIT;
    }

    int32_t rc = GW_ORT_ERR_INIT;
    if (ep_mode == GW_ORT_EP_DIRECTML) {
        rc = create_ort_session_with_opts(s, wmodel, 1, device_id, cpu_threads);
        if (rc != GW_ORT_OK) {
            // Deterministic fallback to CPU when DirectML is unavailable on the loaded DLL/GPU.
            rc = create_ort_session_with_opts(s, wmodel, 0, 0, cpu_threads);
        }
    } else {
        rc = create_ort_session_with_opts(s, wmodel, 0, 0, cpu_threads);
    }
    free(wmodel);
    if (rc != GW_ORT_OK) {
        gw_ort_session_destroy(s);
        return rc;
    }

    st = s->api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &s->mem_info);
    if (st || !s->mem_info) {
        set_err("CreateCpuMemoryInfo failed: %s", st ? s->api->GetErrorMessage(st) : "null");
        free_ort_status(s->api, st);
        gw_ort_session_destroy(s);
        return GW_ORT_ERR_INIT;
    }

    OrtAllocator* alloc = NULL;
    st = s->api->GetAllocatorWithDefaultOptions(&alloc);
    if (st || !alloc) {
        set_err("GetAllocatorWithDefaultOptions failed");
        free_ort_status(s->api, st);
        gw_ort_session_destroy(s);
        return GW_ORT_ERR_INIT;
    }

    char* in_name_ort = NULL;
    st = s->api->SessionGetInputName(s->session, 0, alloc, &in_name_ort);
    if (st || !in_name_ort) {
        set_err("SessionGetInputName failed");
        free_ort_status(s->api, st);
        gw_ort_session_destroy(s);
        return GW_ORT_ERR_INIT;
    }
    s->input_name = dup_str(in_name_ort);
    free_ort_status(s->api, s->api->AllocatorFree(alloc, in_name_ort));

    // Read NCHW input height & width
    OrtTypeInfo* tinfo = NULL;
    st = s->api->SessionGetInputTypeInfo(s->session, 0, &tinfo);
    if (st || !tinfo) {
        set_err("SessionGetInputTypeInfo failed");
        free_ort_status(s->api, st);
        gw_ort_session_destroy(s);
        return GW_ORT_ERR_INIT;
    }
    const OrtTensorTypeAndShapeInfo* tens_info = NULL;
    st = s->api->CastTypeInfoToTensorInfo(tinfo, &tens_info);
    if (st || !tens_info) {
        s->api->ReleaseTypeInfo(tinfo);
        free_ort_status(s->api, st);
        gw_ort_session_destroy(s);
        set_err("CastTypeInfoToTensorInfo failed");
        return GW_ORT_ERR_INIT;
    }
    size_t ndims = 0;
    st = s->api->GetDimensionsCount(tens_info, &ndims);
    free_ort_status(s->api, st);
    int64_t dims[8] = {0};
    if (ndims > 0 && ndims <= 8) {
        st = s->api->GetDimensions(tens_info, dims, ndims);
        free_ort_status(s->api, st);
    }
    s->api->ReleaseTypeInfo(tinfo);
    if (ndims != 4 || dims[2] <= 0 || dims[3] <= 0) {
        gw_ort_session_destroy(s);
        set_err("Unsupported input shape (expected static NCHW)");
        return GW_ORT_ERR_INIT;
    }
    s->input_h = (int32_t)dims[2];
    s->input_w = (int32_t)dims[3];
    s->input_elems = (size_t)3 * (size_t)s->input_h * (size_t)s->input_w;
    s->input_buf = (float*)malloc(s->input_elems * sizeof(float));
    if (!s->input_buf) {
        gw_ort_session_destroy(s);
        set_err("Failed allocating input buffer");
        return GW_ORT_ERR_INIT;
    }

    st = s->api->SessionGetOutputCount(s->session, &s->output_count);
    if (st || s->output_count == 0) {
        free_ort_status(s->api, st);
        gw_ort_session_destroy(s);
        set_err("SessionGetOutputCount failed or zero outputs");
        return GW_ORT_ERR_INIT;
    }
    s->output_names = (char**)calloc(s->output_count, sizeof(char*));
    if (!s->output_names) {
        gw_ort_session_destroy(s);
        set_err("out of memory");
        return GW_ORT_ERR_INIT;
    }
    for (size_t i = 0; i < s->output_count; ++i) {
        char* oname = NULL;
        st = s->api->SessionGetOutputName(s->session, i, alloc, &oname);
        if (st || !oname) {
            free_ort_status(s->api, st);
            gw_ort_session_destroy(s);
            set_err("SessionGetOutputName(%zu) failed", i);
            return GW_ORT_ERR_INIT;
        }
        s->output_names[i] = dup_str(oname);
        if (str_contains_ci(oname, "dets")) s->dets_idx = (int32_t)i;
        else if (str_contains_ci(oname, "labels")) s->labels_idx = (int32_t)i;
        else if (str_contains_ci(oname, "masks")) s->masks_idx = (int32_t)i;
        else if (str_contains_ci(oname, "embedding")) s->emb_idx = (int32_t)i;
        free_ort_status(s->api, s->api->AllocatorFree(alloc, oname));
    }
    if (s->emb_idx < 0 && s->output_count == 1) {
        s->emb_idx = 0;
    }

    clear_err();
    *out_sess = s;
    if (out_active_ep) *out_active_ep = s->active_ep;
    return GW_ORT_OK;
}

void gw_ort_session_destroy(gw_ort_session_t* s) {
    if (!s) return;
    if (s->api) {
        if (s->session) s->api->ReleaseSession(s->session);
        if (s->mem_info) s->api->ReleaseMemoryInfo(s->mem_info);
        if (s->env) s->api->ReleaseEnv(s->env);
    }
    if (s->output_names) {
        for (size_t i = 0; i < s->output_count; ++i) {
            free(s->output_names[i]);
        }
        free(s->output_names);
    }
    free(s->input_name);
    free(s->input_buf);
    if (s->dll) FreeLibrary(s->dll);
    free(s);
}

int32_t gw_ort_detect_rgb(
    gw_ort_session_t* s,
    const uint8_t* rgb_bytes,
    size_t rgb_len,
    int32_t img_w,
    int32_t img_h,
    float score_thresh,
    int32_t max_dets,
    gw_ort_detection_t* out_dets,
    int32_t* out_count,
    double* out_infer_ms
) {
    clear_err();
    if (!s || !rgb_bytes || !out_dets || !out_count || img_w <= 0 || img_h <= 0 || max_dets <= 0) {
        set_err("invalid argument in gw_ort_detect_rgb");
        return GW_ORT_ERR_ARG;
    }
    if (rgb_len < (size_t)img_w * (size_t)img_h * 3) {
        set_err("rgb buffer too small: got %zu expected %zu", rgb_len, (size_t)img_w * (size_t)img_h * 3);
        return GW_ORT_ERR_ARG;
    }
    if (s->dets_idx < 0 || s->labels_idx < 0) {
        set_err("loaded model missing 'dets'/'labels' outputs");
        return GW_ORT_ERR_OUTPUT;
    }
    *out_count = 0;

    resize_normalize_rgb_nchw(rgb_bytes, img_w, img_h, s->input_w, s->input_h, s->input_buf);

    int64_t in_shape[4] = {1, 3, (int64_t)s->input_h, (int64_t)s->input_w};
    OrtValue* in_val = NULL;
    OrtStatus* st = s->api->CreateTensorWithDataAsOrtValue(
        s->mem_info,
        s->input_buf,
        s->input_elems * sizeof(float),
        in_shape,
        4,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        &in_val
    );
    if (st || !in_val) {
        set_err("CreateTensorWithDataAsOrtValue failed: %s", st ? s->api->GetErrorMessage(st) : "null");
        free_ort_status(s->api, st);
        return GW_ORT_ERR_RUN;
    }

    const char* in_names[1] = {s->input_name};
    const OrtValue* in_vals[1] = {in_val};
    OrtValue* out_vals[8] = {NULL};
    size_t run_outs = (s->output_count <= 8) ? s->output_count : 8;

    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);
    st = s->api->Run(s->session, NULL, in_names, in_vals, 1, (const char* const*)s->output_names, run_outs, out_vals);
    QueryPerformanceCounter(&t1);
    s->api->ReleaseValue(in_val);
    if (out_infer_ms) *out_infer_ms = qpc_ms_diff(t0, t1, freq);
    if (st) {
        set_err("OrtApi::Run failed: %s", s->api->GetErrorMessage(st));
        free_ort_status(s->api, st);
        for (size_t i = 0; i < run_outs; ++i) {
            if (out_vals[i]) s->api->ReleaseValue(out_vals[i]);
        }
        return GW_ORT_ERR_RUN;
    }

    OrtValue* dets_v = out_vals[s->dets_idx];
    OrtValue* labels_v = out_vals[s->labels_idx];
    if (!dets_v || !labels_v) {
        for (size_t i = 0; i < run_outs; ++i) {
            if (out_vals[i]) s->api->ReleaseValue(out_vals[i]);
        }
        set_err("null dets or labels output tensor");
        return GW_ORT_ERR_OUTPUT;
    }

    OrtTensorTypeAndShapeInfo* dinfo = NULL;
    OrtTensorTypeAndShapeInfo* linfo = NULL;
    st = s->api->GetTensorTypeAndShape(dets_v, &dinfo);
    free_ort_status(s->api, st);
    st = s->api->GetTensorTypeAndShape(labels_v, &linfo);
    free_ort_status(s->api, st);

    int64_t ddims[4] = {0};
    int64_t ldims[4] = {0};
    size_t dnd = 0, lnd = 0;
    if (dinfo) {
        free_ort_status(s->api, s->api->GetDimensionsCount(dinfo, &dnd));
        if (dnd <= 4) free_ort_status(s->api, s->api->GetDimensions(dinfo, ddims, dnd));
        s->api->ReleaseTensorTypeAndShapeInfo(dinfo);
    }
    if (linfo) {
        free_ort_status(s->api, s->api->GetDimensionsCount(linfo, &lnd));
        if (lnd <= 4) free_ort_status(s->api, s->api->GetDimensions(linfo, ldims, lnd));
        s->api->ReleaseTensorTypeAndShapeInfo(linfo);
    }

    float* dets_ptr = NULL;
    float* labels_ptr = NULL;
    st = s->api->GetTensorMutableData(dets_v, (void**)&dets_ptr);
    free_ort_status(s->api, st);
    st = s->api->GetTensorMutableData(labels_v, (void**)&labels_ptr);
    free_ort_status(s->api, st);

    int32_t rc = GW_ORT_OK;
    if (!dets_ptr || !labels_ptr || dnd != 3 || lnd != 3 || ddims[2] != 4) {
        set_err("unexpected dets/labels tensor layout (dnd=%zu lnd=%zu)", dnd, lnd);
        rc = GW_ORT_ERR_OUTPUT;
    } else {
        int32_t num_q = (int32_t)ddims[1];
        int32_t num_slots = (int32_t)ldims[2];
        // Drop background slot (-1) when num_slots == 4 (3 active classes: 0, 1, 2).
        int32_t active_slots = (num_slots == 4) ? 3 : num_slots;

        gw_ort_detection_t* tmp = (gw_ort_detection_t*)malloc((size_t)num_q * sizeof(gw_ort_detection_t));
        if (!tmp) {
            set_err("out of memory decoding detections");
            rc = GW_ORT_ERR_RUN;
        } else {
            int32_t found = 0;
            for (int32_t q = 0; q < num_q; ++q) {
                const float* lp = labels_ptr + (size_t)q * (size_t)num_slots;
                float best_prob = -1.0f;
                int32_t best_cls = 0;
                for (int32_t c = 0; c < active_slots; ++c) {
                    float prob = sigmoidf_clamped(lp[c]);
                    if (prob > best_prob) {
                        best_prob = prob;
                        best_cls = c;
                    }
                }
                if (best_prob < score_thresh) continue;
                const float* bp = dets_ptr + (size_t)q * 4;
                float cx = bp[0], cy = bp[1], bw = bp[2], bh = bp[3];
                float x1 = cx - bw * 0.5f;
                float y1 = cy - bh * 0.5f;
                float x2 = cx + bw * 0.5f;
                float y2 = cy + bh * 0.5f;
                if (x1 < 0.0f) x1 = 0.0f;
                if (y1 < 0.0f) y1 = 0.0f;
                if (x2 > 1.0f) x2 = 1.0f;
                if (y2 > 1.0f) y2 = 1.0f;
                if (x2 <= x1 || y2 <= y1) continue;
                tmp[found].x1 = x1;
                tmp[found].y1 = y1;
                tmp[found].x2 = x2;
                tmp[found].y2 = y2;
                tmp[found].score = best_prob;
                tmp[found].class_id = best_cls;
                ++found;
            }
            if (found > 1) qsort(tmp, (size_t)found, sizeof(gw_ort_detection_t), cmp_det_desc);
            int32_t emit_n = (found < max_dets) ? found : max_dets;
            if (emit_n > 0) memcpy(out_dets, tmp, (size_t)emit_n * sizeof(gw_ort_detection_t));
            *out_count = emit_n;
            free(tmp);
        }
    }

    for (size_t i = 0; i < run_outs; ++i) {
        if (out_vals[i]) s->api->ReleaseValue(out_vals[i]);
    }
    return rc;
}

int32_t gw_ort_embed_rgb(
    gw_ort_session_t* s,
    const uint8_t* rgb_bytes,
    size_t rgb_len,
    int32_t img_w,
    int32_t img_h,
    float* out_emb,
    size_t out_emb_cap,
    double* out_infer_ms
) {
    clear_err();
    if (!s || !rgb_bytes || !out_emb || img_w <= 0 || img_h <= 0 || out_emb_cap == 0) {
        set_err("invalid argument in gw_ort_embed_rgb");
        return GW_ORT_ERR_ARG;
    }
    if (rgb_len < (size_t)img_w * (size_t)img_h * 3) {
        set_err("rgb buffer too small for embed");
        return GW_ORT_ERR_ARG;
    }
    if (s->emb_idx < 0) {
        set_err("loaded model missing embedding output");
        return GW_ORT_ERR_OUTPUT;
    }

    resize_normalize_rgb_nchw(rgb_bytes, img_w, img_h, s->input_w, s->input_h, s->input_buf);

    int64_t in_shape[4] = {1, 3, (int64_t)s->input_h, (int64_t)s->input_w};
    OrtValue* in_val = NULL;
    OrtStatus* st = s->api->CreateTensorWithDataAsOrtValue(
        s->mem_info,
        s->input_buf,
        s->input_elems * sizeof(float),
        in_shape,
        4,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        &in_val
    );
    if (st || !in_val) {
        set_err("CreateTensorWithDataAsOrtValue failed");
        free_ort_status(s->api, st);
        return GW_ORT_ERR_RUN;
    }

    const char* in_names[1] = {s->input_name};
    const OrtValue* in_vals[1] = {in_val};
    OrtValue* out_vals[4] = {NULL};
    size_t run_outs = (s->output_count <= 4) ? s->output_count : 4;

    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);
    st = s->api->Run(s->session, NULL, in_names, in_vals, 1, (const char* const*)s->output_names, run_outs, out_vals);
    QueryPerformanceCounter(&t1);
    s->api->ReleaseValue(in_val);
    if (out_infer_ms) *out_infer_ms = qpc_ms_diff(t0, t1, freq);
    if (st || !out_vals[s->emb_idx]) {
        set_err("tracker OrtApi::Run failed: %s", st ? s->api->GetErrorMessage(st) : "null");
        free_ort_status(s->api, st);
        for (size_t i = 0; i < run_outs; ++i) {
            if (out_vals[i]) s->api->ReleaseValue(out_vals[i]);
        }
        return GW_ORT_ERR_RUN;
    }

    OrtTensorTypeAndShapeInfo* einfo = NULL;
    size_t elem_cnt = 0;
    free_ort_status(s->api, s->api->GetTensorTypeAndShape(out_vals[s->emb_idx], &einfo));
    if (einfo) {
        free_ort_status(s->api, s->api->GetTensorShapeElementCount(einfo, &elem_cnt));
        s->api->ReleaseTensorTypeAndShapeInfo(einfo);
    }
    float* eptr = NULL;
    free_ort_status(s->api, s->api->GetTensorMutableData(out_vals[s->emb_idx], (void**)&eptr));
    int32_t rc = GW_ORT_OK;
    if (!eptr || elem_cnt == 0 || elem_cnt > out_emb_cap) {
        set_err("unexpected embedding size %zu (cap=%zu)", elem_cnt, out_emb_cap);
        rc = GW_ORT_ERR_OUTPUT;
    } else {
        memcpy(out_emb, eptr, elem_cnt * sizeof(float));
        rc = (int32_t)elem_cnt;
    }

    for (size_t i = 0; i < run_outs; ++i) {
        if (out_vals[i]) s->api->ReleaseValue(out_vals[i]);
    }
    return rc;
}

uint64_t gw_ort_open(
    const char* model_path,
    const char* dll_dir,
    int32_t ep_mode,
    int32_t device_id,
    int32_t cpu_threads,
    int32_t* out_active_ep,
    size_t out_active_ep_len
) {
    gw_ort_session_t* s = NULL;
    int32_t ep = GW_ORT_EP_CPU;
    int32_t rc = gw_ort_session_create(model_path, dll_dir, ep_mode, device_id, cpu_threads, &s, &ep);
    if (out_active_ep && out_active_ep_len >= 1) out_active_ep[0] = ep;
    if (rc != GW_ORT_OK || !s) return 0u;
    return (uint64_t)(uintptr_t)s;
}

void gw_ort_close(uint64_t handle) {
    if (handle == 0u) return;
    gw_ort_session_destroy((gw_ort_session_t*)(uintptr_t)handle);
}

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
) {
    if (handle == 0u || !out_boxes6 || max_dets <= 0 || out_boxes6_len < (size_t)max_dets * 6u) {
        set_err("invalid argument in gw_ort_detect_flat");
        return GW_ORT_ERR_ARG;
    }
    gw_ort_detection_t* dets = (gw_ort_detection_t*)malloc((size_t)max_dets * sizeof(gw_ort_detection_t));
    if (!dets) return GW_ORT_ERR_RUN;
    int32_t count = 0;
    double ms = 0.0;
    int32_t rc = gw_ort_detect_rgb(
        (gw_ort_session_t*)(uintptr_t)handle,
        rgb_bytes,
        rgb_len,
        img_w,
        img_h,
        score_thresh,
        max_dets,
        dets,
        &count,
        &ms
    );
    if (out_meta && out_meta_len >= 1) out_meta[0] = ms;
    if (rc != GW_ORT_OK) {
        free(dets);
        return rc;
    }
    for (int32_t i = 0; i < count; ++i) {
        out_boxes6[(size_t)i * 6u + 0u] = dets[i].x1;
        out_boxes6[(size_t)i * 6u + 1u] = dets[i].y1;
        out_boxes6[(size_t)i * 6u + 2u] = dets[i].x2;
        out_boxes6[(size_t)i * 6u + 3u] = dets[i].y2;
        out_boxes6[(size_t)i * 6u + 4u] = dets[i].score;
        out_boxes6[(size_t)i * 6u + 5u] = (float)dets[i].class_id;
    }
    free(dets);
    return count;
}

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
) {
    if (handle == 0u) {
        set_err("null handle in gw_ort_embed_flat");
        return GW_ORT_ERR_ARG;
    }
    double ms = 0.0;
    int32_t rc = gw_ort_embed_rgb(
        (gw_ort_session_t*)(uintptr_t)handle,
        rgb_bytes,
        rgb_len,
        img_w,
        img_h,
        out_emb,
        out_emb_len,
        &ms
    );
    if (out_meta && out_meta_len >= 1) out_meta[0] = ms;
    return rc;
}
