#include "ort_shim.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static uint8_t* load_raw_rgb(const char* path, int32_t* out_w, int32_t* out_h, size_t* out_len) {
    FILE* fp = NULL;
    if (fopen_s(&fp, path, "rb") != 0 || !fp) {
        fprintf(stderr, "Failed to open %s\n", path);
        return NULL;
    }
    int32_t wh[2] = {0, 0};
    if (fread(wh, sizeof(int32_t), 2, fp) != 2 || wh[0] <= 0 || wh[1] <= 0) {
        fclose(fp);
        return NULL;
    }
    size_t n = (size_t)wh[0] * (size_t)wh[1] * 3u;
    uint8_t* buf = (uint8_t*)malloc(n);
    if (!buf || fread(buf, 1, n, fp) != n) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_w = wh[0];
    *out_h = wh[1];
    *out_len = n;
    return buf;
}

static int run_detector_check(const char* label, const char* dll_dir, int32_t ep_mode, const char* model_path,
                              const uint8_t* abaya_rgb, int32_t aw, int32_t ah, size_t alen,
                              const uint8_t* anime_rgb, int32_t nw, int32_t nh, size_t nlen) {
    gw_ort_session_t* s = NULL;
    int32_t active_ep = -1;
    int32_t rc = gw_ort_session_create(model_path, dll_dir, ep_mode, 0, 8, &s, &active_ep);
    if (rc != GW_ORT_OK || !s) {
        char ebuf[512];
        gw_ort_last_error(ebuf, sizeof(ebuf));
        fprintf(stderr, "[%s] session_create failed rc=%d err=%s\n", label, rc, ebuf);
        return 1;
    }
    gw_ort_detection_t dets[32];
    int32_t cnt = 0;
    double ms = 0.0;
    // Warmup
    (void)gw_ort_detect_rgb(s, abaya_rgb, alen, aw, ah, 0.35f, 32, dets, &cnt, &ms);

    // 1. abaya_000002 -> expect class 1 (female_modest) >= 0.70
    rc = gw_ort_detect_rgb(s, abaya_rgb, alen, aw, ah, 0.35f, 32, dets, &cnt, &ms);
    if (rc != GW_ORT_OK || cnt <= 0) {
        fprintf(stderr, "[%s] abaya detect failed rc=%d cnt=%d\n", label, rc, cnt);
        gw_ort_session_destroy(s);
        return 1;
    }
    printf("[%s] active_ep=%d abaya count=%d top=(cls=%d score=%.3f) infer=%.2fms\n",
           label, active_ep, cnt, dets[0].class_id, dets[0].score, ms);
    if (dets[0].class_id != 1 || dets[0].score < 0.70f) {
        fprintf(stderr, "[%s] FAIL abaya expected cls=1 >=0.70\n", label);
        gw_ort_session_destroy(s);
        return 1;
    }
    if (ep_mode == GW_ORT_EP_DIRECTML && (active_ep != GW_ORT_EP_DIRECTML || ms >= 150.0)) {
        fprintf(stderr, "[%s] FAIL DirectML gate (active_ep=%d infer=%.2fms)\n", label, active_ep, ms);
        gw_ort_session_destroy(s);
        return 1;
    }

    // 2. anime_female_000012 -> expect class 0 (female_non_modest) >= 0.70
    rc = gw_ort_detect_rgb(s, anime_rgb, nlen, nw, nh, 0.35f, 32, dets, &cnt, &ms);
    if (rc != GW_ORT_OK || cnt <= 0) {
        fprintf(stderr, "[%s] anime detect failed rc=%d cnt=%d\n", label, rc, cnt);
        gw_ort_session_destroy(s);
        return 1;
    }
    printf("[%s] active_ep=%d anime count=%d top=(cls=%d score=%.3f) infer=%.2fms\n",
           label, active_ep, cnt, dets[0].class_id, dets[0].score, ms);
    if (dets[0].class_id != 0 || dets[0].score < 0.70f) {
        fprintf(stderr, "[%s] FAIL anime expected cls=0 >=0.70\n", label);
        gw_ort_session_destroy(s);
        return 1;
    }

    gw_ort_session_destroy(s);
    return 0;
}

int main(void) {
    const char* det_onnx = "I:\\Development\\GazeWard\\data\\models\\warddet_seg_small_v1.onnx";
    const char* tr_onnx = "I:\\Development\\GazeWard\\data\\models\\warddet_tracker_dinov3_v1.onnx";
    const char* cpu_dir = "I:\\Development\\GazeWard\\data\\runtime\\cpu";
    const char* dml_dir = "I:\\Development\\GazeWard\\data\\runtime\\directml";

    int32_t aw = 0, ah = 0, nw = 0, nh = 0;
    size_t alen = 0, nlen = 0;
    uint8_t* abaya = load_raw_rgb("I:\\Development\\GazeWard\\data\\tmp\\smoke_abaya.rgb", &aw, &ah, &alen);
    uint8_t* anime = load_raw_rgb("I:\\Development\\GazeWard\\data\\tmp\\smoke_anime.rgb", &nw, &nh, &nlen);
    if (!abaya || !anime) return 2;

    int fail = 0;
    fail |= run_detector_check("CPU", cpu_dir, GW_ORT_EP_CPU, det_onnx, abaya, aw, ah, alen, anime, nw, nh, nlen);
    fail |= run_detector_check("DML", dml_dir, GW_ORT_EP_DIRECTML, det_onnx, abaya, aw, ah, alen, anime, nw, nh, nlen);

    // Tracker smoke on DirectML
    gw_ort_session_t* ts = NULL;
    int32_t t_ep = -1;
    int32_t rc = gw_ort_session_create(tr_onnx, dml_dir, GW_ORT_EP_DIRECTML, 0, 8, &ts, &t_ep);
    if (rc != GW_ORT_OK || !ts) {
        char ebuf[512];
        gw_ort_last_error(ebuf, sizeof(ebuf));
        fprintf(stderr, "[TRACKER] session_create failed rc=%d err=%s\n", rc, ebuf);
        fail = 1;
    } else {
        float emb[768];
        double ms = 0.0;
        (void)gw_ort_embed_rgb(ts, abaya, alen, aw, ah, emb, 768, &ms);
        rc = gw_ort_embed_rgb(ts, abaya, alen, aw, ah, emb, 768, &ms);
        double norm_sq = 0.0;
        for (int i = 0; i < 768; ++i) norm_sq += (double)emb[i] * (double)emb[i];
        double norm = sqrt(norm_sq);
        printf("[TRACKER] active_ep=%d dim=%d l2_norm=%.6f infer=%.2fms\n", t_ep, rc, norm, ms);
        if (rc != 768 || fabs(norm - 1.0) >= 1e-3 || ms >= 40.0) {
            fprintf(stderr, "[TRACKER] FAIL gate\n");
            fail = 1;
        }
        gw_ort_session_destroy(ts);
    }

    free(abaya);
    free(anime);
    printf(fail ? "ORT_SMOKE_FAIL\n" : "ORT_SMOKE_PASS\n");
    return fail;
}
