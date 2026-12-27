#define WIN32_LEAN_AND_MEAN
#define COBJMACROS
#define CINTERFACE

#include "win32_overlay.h"

#include <d2d1.h>
#include <d3d11.h>
#include <dwmapi.h>
#include <dxgi1_2.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#ifndef WDA_EXCLUDEFROMCAPTURE
#define WDA_EXCLUDEFROMCAPTURE 0x00000011u
#endif

#ifndef DWMWA_EXTENDED_FRAME_BOUNDS
#define DWMWA_EXTENDED_FRAME_BOUNDS 9
#endif

#define GW_OV_MAX_W 4096
#define GW_OV_MAX_H 2160
#define GW_OV_ERR_CAP 512

typedef struct gw_ov_state {
    HWND hwnd;
    HDC mem_dc;
    HBITMAP dib_bmp;
    HBITMAP old_bmp;
    uint32_t* dib_pixels;
    int32_t dib_w;
    int32_t dib_h;

    ID2D1Factory* d2d_factory;
    ID3D11Device* d3d_dev;
    ID3D11DeviceContext* d3d_ctx;
    IDXGIOutputDuplication* dupl;
    ID3D11Texture2D* staging;
    uint32_t staging_w;
    uint32_t staging_h;
    int32_t output_idx;
    int32_t out_left;
    int32_t out_top;
    int32_t out_right;
    int32_t out_bottom;

    uint8_t* last_crop_bgra;
    int32_t last_crop_w;
    int32_t last_crop_h;
    int32_t last_rect_l;
    int32_t last_rect_t;
    int32_t last_rect_r;
    int32_t last_rect_b;

    int32_t visible;
} gw_ov_state_t;

static char g_last_err[GW_OV_ERR_CAP];
static int32_t g_last_err_len = 0;

static void set_err(const char* msg) {
    if (!msg) {
        g_last_err[0] = '\0';
        g_last_err_len = 0;
        return;
    }
    size_t n = strlen(msg);
    if (n >= GW_OV_ERR_CAP) n = GW_OV_ERR_CAP - 1;
    memcpy(g_last_err, msg, n);
    g_last_err[n] = '\0';
    g_last_err_len = (int32_t)n;
}

static LRESULT CALLBACK ov_wndproc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_NCHITTEST) return HTTRANSPARENT;
    if (msg == WM_ERASEBKGND) return 1;
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static int ensure_window_class(HINSTANCE hinst) {
    static const wchar_t* kCls = L"GazeWardOverlayWindowClass";
    WNDCLASSEXW existing;
    memset(&existing, 0, sizeof(existing));
    existing.cbSize = sizeof(existing);
    if (GetClassInfoExW(hinst, kCls, &existing)) return 1;

    WNDCLASSEXW wc;
    memset(&wc, 0, sizeof(wc));
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = ov_wndproc;
    wc.hInstance = hinst;
    wc.lpszClassName = kCls;
    return RegisterClassExW(&wc) != 0 ? 1 : 0;
}

static void release_dib(gw_ov_state_t* st) {
    if (st->mem_dc && st->old_bmp) {
        SelectObject(st->mem_dc, st->old_bmp);
        st->old_bmp = NULL;
    }
    if (st->dib_bmp) {
        DeleteObject(st->dib_bmp);
        st->dib_bmp = NULL;
    }
    if (st->mem_dc) {
        DeleteDC(st->mem_dc);
        st->mem_dc = NULL;
    }
    st->dib_pixels = NULL;
    st->dib_w = 0;
    st->dib_h = 0;
}

static int ensure_dib(gw_ov_state_t* st, int32_t w, int32_t h) {
    if (w <= 0 || h <= 0 || w > GW_OV_MAX_W || h > GW_OV_MAX_H) {
        set_err("overlay dimensions out of bounds");
        return 0;
    }
    if (st->mem_dc && st->dib_bmp && st->dib_pixels && st->dib_w == w && st->dib_h == h) {
        return 1;
    }
    release_dib(st);

    HDC screen_dc = GetDC(NULL);
    if (!screen_dc) {
        set_err("GetDC(NULL) failed");
        return 0;
    }
    st->mem_dc = CreateCompatibleDC(screen_dc);
    ReleaseDC(NULL, screen_dc);
    if (!st->mem_dc) {
        set_err("CreateCompatibleDC failed");
        return 0;
    }

    BITMAPINFO bmi;
    memset(&bmi, 0, sizeof(bmi));
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = w;
    bmi.bmiHeader.biHeight = -h; /* top-down */
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;

    void* bits = NULL;
    st->dib_bmp = CreateDIBSection(st->mem_dc, &bmi, DIB_RGB_COLORS, &bits, NULL, 0);
    if (!st->dib_bmp || !bits) {
        set_err("CreateDIBSection failed");
        release_dib(st);
        return 0;
    }
    st->old_bmp = (HBITMAP)SelectObject(st->mem_dc, st->dib_bmp);
    st->dib_pixels = (uint32_t*)bits;
    st->dib_w = w;
    st->dib_h = h;
    return 1;
}

static void release_duplication(gw_ov_state_t* st) {
    if (st->staging) {
        ID3D11Texture2D_Release(st->staging);
        st->staging = NULL;
    }
    st->staging_w = 0;
    st->staging_h = 0;
    if (st->dupl) {
        IDXGIOutputDuplication_Release(st->dupl);
        st->dupl = NULL;
    }
    if (st->d3d_ctx) {
        ID3D11DeviceContext_Release(st->d3d_ctx);
        st->d3d_ctx = NULL;
    }
    if (st->d3d_dev) {
        ID3D11Device_Release(st->d3d_dev);
        st->d3d_dev = NULL;
    }
    st->output_idx = -1;
    st->out_left = 0;
    st->out_top = 0;
    st->out_right = 0;
    st->out_bottom = 0;
}

static int32_t init_duplication(gw_ov_state_t* st, int32_t cx, int32_t cy) {
    if (st->dupl && st->d3d_dev && st->d3d_ctx &&
        cx >= st->out_left && cx < st->out_right &&
        cy >= st->out_top && cy < st->out_bottom) {
        return GW_OV_OK;
    }
    release_duplication(st);

    D3D_FEATURE_LEVEL levels[] = {
        D3D_FEATURE_LEVEL_11_1,
        D3D_FEATURE_LEVEL_11_0,
        D3D_FEATURE_LEVEL_10_1,
        D3D_FEATURE_LEVEL_10_0,
    };
    D3D_FEATURE_LEVEL chosen = D3D_FEATURE_LEVEL_11_0;
    HRESULT hr = D3D11CreateDevice(
        NULL,
        D3D_DRIVER_TYPE_HARDWARE,
        NULL,
        D3D11_CREATE_DEVICE_BGRA_SUPPORT,
        levels,
        (UINT)(sizeof(levels) / sizeof(levels[0])),
        D3D11_SDK_VERSION,
        &st->d3d_dev,
        &chosen,
        &st->d3d_ctx
    );
    if (FAILED(hr) || !st->d3d_dev || !st->d3d_ctx) {
        set_err("D3D11CreateDevice failed");
        release_duplication(st);
        return GW_OV_ERR_INIT;
    }

    IDXGIDevice* dxgi_dev = NULL;
    IDXGIAdapter* adapter = NULL;
    IDXGIOutput* output = NULL;
    IDXGIOutput1* output1 = NULL;
    int32_t rc = GW_OV_ERR_INIT;

    hr = ID3D11Device_QueryInterface(st->d3d_dev, &IID_IDXGIDevice, (void**)&dxgi_dev);
    if (FAILED(hr) || !dxgi_dev) {
        set_err("QI IDXGIDevice failed");
        goto cleanup;
    }
    hr = IDXGIDevice_GetAdapter(dxgi_dev, &adapter);
    if (FAILED(hr) || !adapter) {
        set_err("IDXGIDevice_GetAdapter failed");
        goto cleanup;
    }
    /* Pick the DXGI output whose DesktopCoordinates contain (cx, cy); fallback to 0. */
    DXGI_OUTPUT_DESC chosen_desc;
    memset(&chosen_desc, 0, sizeof(chosen_desc));
    int32_t chosen_idx = -1;
    IDXGIOutput* fallback_out = NULL;
    DXGI_OUTPUT_DESC fallback_desc;
    memset(&fallback_desc, 0, sizeof(fallback_desc));
    for (UINT idx = 0; idx < 16; ++idx) {
        IDXGIOutput* cand = NULL;
        if (FAILED(IDXGIAdapter_EnumOutputs(adapter, idx, &cand)) || !cand) break;
        DXGI_OUTPUT_DESC odesc;
        memset(&odesc, 0, sizeof(odesc));
        if (SUCCEEDED(IDXGIOutput_GetDesc(cand, &odesc))) {
            if (!fallback_out) {
                fallback_out = cand;
                fallback_desc = odesc;
                cand = NULL;
            }
            if (cx >= odesc.DesktopCoordinates.left && cx < odesc.DesktopCoordinates.right &&
                cy >= odesc.DesktopCoordinates.top && cy < odesc.DesktopCoordinates.bottom) {
                if (fallback_out && fallback_out != cand && cand) {
                    IDXGIOutput_Release(fallback_out);
                    fallback_out = NULL;
                }
                output = cand ? cand : fallback_out;
                fallback_out = NULL;
                cand = NULL;
                chosen_desc = odesc;
                chosen_idx = (int32_t)idx;
                break;
            }
        }
        if (cand) IDXGIOutput_Release(cand);
    }
    if (!output && fallback_out) {
        output = fallback_out;
        fallback_out = NULL;
        chosen_desc = fallback_desc;
        chosen_idx = 0;
    }
    if (fallback_out) IDXGIOutput_Release(fallback_out);
    if (!output) {
        set_err("IDXGIAdapter_EnumOutputs found no outputs");
        goto cleanup;
    }
    st->output_idx = chosen_idx;
    st->out_left = chosen_desc.DesktopCoordinates.left;
    st->out_top = chosen_desc.DesktopCoordinates.top;
    st->out_right = chosen_desc.DesktopCoordinates.right;
    st->out_bottom = chosen_desc.DesktopCoordinates.bottom;
    hr = IDXGIOutput_QueryInterface(output, &IID_IDXGIOutput1, (void**)&output1);
    if (FAILED(hr) || !output1) {
        set_err("QI IDXGIOutput1 failed");
        goto cleanup;
    }
    hr = IDXGIOutput1_DuplicateOutput(output1, (IUnknown*)st->d3d_dev, &st->dupl);
    if (FAILED(hr) || !st->dupl) {
        if (hr == DXGI_ERROR_NOT_CURRENTLY_AVAILABLE || hr == E_ACCESSDENIED) {
            set_err("DXGI DuplicateOutput denied or unavailable");
            rc = GW_OV_ERR_ACCESS_LOST;
        } else {
            set_err("IDXGIOutput1_DuplicateOutput failed");
            rc = GW_OV_ERR_INIT;
        }
        goto cleanup;
    }
    rc = GW_OV_OK;

cleanup:
    if (output1) IDXGIOutput1_Release(output1);
    if (output) IDXGIOutput_Release(output);
    if (adapter) IDXGIAdapter_Release(adapter);
    if (dxgi_dev) IDXGIDevice_Release(dxgi_dev);
    if (rc != GW_OV_OK) {
        release_duplication(st);
    }
    return rc;
}

static int ensure_staging(gw_ov_state_t* st, const D3D11_TEXTURE2D_DESC* src_desc) {
    if (st->staging && st->staging_w == src_desc->Width && st->staging_h == src_desc->Height) {
        return 1;
    }
    if (st->staging) {
        ID3D11Texture2D_Release(st->staging);
        st->staging = NULL;
    }
    D3D11_TEXTURE2D_DESC desc;
    memset(&desc, 0, sizeof(desc));
    desc.Width = src_desc->Width;
    desc.Height = src_desc->Height;
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = src_desc->Format;
    desc.SampleDesc.Count = 1;
    desc.Usage = D3D11_USAGE_STAGING;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;

    HRESULT hr = ID3D11Device_CreateTexture2D(st->d3d_dev, &desc, NULL, &st->staging);
    if (FAILED(hr) || !st->staging) {
        set_err("CreateTexture2D staging failed");
        return 0;
    }
    st->staging_w = src_desc->Width;
    st->staging_h = src_desc->Height;
    return 1;
}

static void pump_messages(void) {
    MSG msg;
    int limit = 16;
    while (limit-- > 0 && PeekMessageW(&msg, NULL, 0, 0, PM_REMOVE)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
}

int32_t gw_ov_abi_version(void) {
    return GW_OV_ABI_VERSION;
}

uint64_t gw_ov_create(void) {
    set_err("");
    HINSTANCE hinst = GetModuleHandleW(NULL);
    if (!ensure_window_class(hinst)) {
        set_err("RegisterClassExW failed");
        return 0;
    }

    gw_ov_state_t* st = (gw_ov_state_t*)calloc(1, sizeof(gw_ov_state_t));
    if (!st) {
        set_err("calloc gw_ov_state_t failed");
        return 0;
    }

    HWND hwnd = CreateWindowExW(
        WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
        L"GazeWardOverlayWindowClass",
        L"GazeWardOverlay",
        WS_POPUP,
        0, 0, 1, 1,
        NULL, NULL, hinst, NULL
    );
    if (!hwnd) {
        set_err("CreateWindowExW overlay failed");
        free(st);
        return 0;
    }

    /* Invariant #2: exclude overlay from desktop capture BEFORE ever showing it. */
    if (!SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)) {
        set_err("SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE) failed");
        DestroyWindow(hwnd);
        free(st);
        return 0;
    }
    DWORD aff = 0;
    if (!GetWindowDisplayAffinity(hwnd, &aff) || aff != WDA_EXCLUDEFROMCAPTURE) {
        set_err("GetWindowDisplayAffinity did not confirm WDA_EXCLUDEFROMCAPTURE");
        DestroyWindow(hwnd);
        free(st);
        return 0;
    }
    st->hwnd = hwnd;

    /* Create D2D1 factory to confirm Direct2D runtime health (errors non-fatal to DIB blur). */
    D2D1_FACTORY_OPTIONS fopts;
    memset(&fopts, 0, sizeof(fopts));
    fopts.debugLevel = D2D1_DEBUG_LEVEL_NONE;
    ID2D1Factory* fac = NULL;
    if (SUCCEEDED(D2D1CreateFactory(
            D2D1_FACTORY_TYPE_SINGLE_THREADED,
            &IID_ID2D1Factory,
            &fopts,
            (void**)&fac))) {
        st->d2d_factory = fac;
    }

    return (uint64_t)(uintptr_t)st;
}

void gw_ov_destroy(uint64_t handle) {
    if (handle == 0) return;
    gw_ov_state_t* st = (gw_ov_state_t*)(uintptr_t)handle;
    gw_ov_hide(handle);
    release_duplication(st);
    release_dib(st);
    if (st->d2d_factory) {
        /* Release IUnknown slot 2 cleanly via standard COM layout. */
        typedef ULONG (STDMETHODCALLTYPE *release_fn)(void*);
        void** vtbl = *(void***)st->d2d_factory;
        ((release_fn)vtbl[2])(st->d2d_factory);
        st->d2d_factory = NULL;
    }
    if (st->last_crop_bgra) {
        free(st->last_crop_bgra);
        st->last_crop_bgra = NULL;
    }
    if (st->hwnd) {
        DestroyWindow(st->hwnd);
        st->hwnd = NULL;
    }
    free(st);
}

int32_t gw_ov_verify_affinity(uint64_t handle) {
    if (handle == 0) return 0;
    gw_ov_state_t* st = (gw_ov_state_t*)(uintptr_t)handle;
    if (!st->hwnd) return 0;
    DWORD aff = 0;
    if (!GetWindowDisplayAffinity(st->hwnd, &aff)) return 0;
    return aff == WDA_EXCLUDEFROMCAPTURE ? 1 : 0;
}

int32_t gw_ov_poll_foreground(uint64_t handle, uint8_t* exe_buf, int32_t exe_cap, int32_t* out_rect4) {
    if (handle == 0 || !exe_buf || exe_cap <= 0 || !out_rect4) {
        return GW_OV_ERR_INVALID;
    }
    gw_ov_state_t* st = (gw_ov_state_t*)(uintptr_t)handle;
    out_rect4[0] = 0;
    out_rect4[1] = 0;
    out_rect4[2] = 0;
    out_rect4[3] = 0;

    HWND fg = GetForegroundWindow();
    if (!fg || fg == st->hwnd || !IsWindowVisible(fg) || IsIconic(fg)) {
        return 0;
    }

    RECT r;
    memset(&r, 0, sizeof(r));
    HRESULT dhr = DwmGetWindowAttribute(fg, DWMWA_EXTENDED_FRAME_BOUNDS, &r, sizeof(r));
    if (FAILED(dhr)) {
        if (!GetWindowRect(fg, &r)) return 0;
    }
    if (r.right <= r.left || r.bottom <= r.top) return 0;

    DWORD pid = 0;
    GetWindowThreadProcessId(fg, &pid);
    if (pid == 0) return 0;
    if (pid == GetCurrentProcessId()) return 0;

    HANDLE proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!proc) return 0;

    wchar_t full_path[1024];
    DWORD plen = (DWORD)(sizeof(full_path) / sizeof(full_path[0]));
    BOOL ok = QueryFullProcessImageNameW(proc, 0, full_path, &plen);
    CloseHandle(proc);
    if (!ok || plen == 0) return 0;

    const wchar_t* base = full_path;
    for (DWORD i = 0; i < plen; ++i) {
        if (full_path[i] == L'\\' || full_path[i] == L'/') {
            base = &full_path[i + 1];
        }
    }
    char utf8[260];
    int n = WideCharToMultiByte(CP_UTF8, 0, base, -1, utf8, (int)sizeof(utf8), NULL, NULL);
    if (n <= 1) return 0;
    int32_t out_len = n - 1;
    if (out_len > exe_cap) out_len = exe_cap;
    for (int32_t i = 0; i < out_len; ++i) {
        unsigned char c = (unsigned char)utf8[i];
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + 32);
        exe_buf[i] = c;
    }

    out_rect4[0] = (int32_t)r.left;
    out_rect4[1] = (int32_t)r.top;
    out_rect4[2] = (int32_t)r.right;
    out_rect4[3] = (int32_t)r.bottom;
    return out_len;
}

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
) {
    if (handle == 0 || !out_rgb || !out_wh2 || out_cap <= 0 || max_side <= 0) {
        return GW_OV_ERR_INVALID;
    }
    if (right <= left || bottom <= top) {
        return GW_OV_ERR_INVALID;
    }
    gw_ov_state_t* st = (gw_ov_state_t*)(uintptr_t)handle;
    out_wh2[0] = 0;
    out_wh2[1] = 0;

    int32_t cx = left + (right - left) / 2;
    int32_t cy = top + (bottom - top) / 2;
    int32_t init_rc = init_duplication(st, cx, cy);
    if (init_rc != GW_OV_OK) return init_rc;

    DXGI_OUTDUPL_FRAME_INFO info;
    memset(&info, 0, sizeof(info));
    IDXGIResource* desktop_res = NULL;
    HRESULT hr = IDXGIOutputDuplication_AcquireNextFrame(st->dupl, 16, &info, &desktop_res);
    if (hr == DXGI_ERROR_WAIT_TIMEOUT) {
        return GW_OV_ERR_TIMEOUT;
    }
    if (hr == DXGI_ERROR_ACCESS_LOST || hr == DXGI_ERROR_INVALID_CALL) {
        set_err("DXGI AcquireNextFrame access lost");
        release_duplication(st);
        return GW_OV_ERR_ACCESS_LOST;
    }
    if (FAILED(hr) || !desktop_res) {
        set_err("DXGI AcquireNextFrame failed");
        return GW_OV_ERR_INIT;
    }
    if (info.LastPresentTime.QuadPart == 0 && info.AccumulatedFrames == 0) {
        IDXGIResource_Release(desktop_res);
        (void)IDXGIOutputDuplication_ReleaseFrame(st->dupl);
        return GW_OV_ERR_TIMEOUT;
    }

    ID3D11Texture2D* desktop_tex = NULL;
    int32_t result = GW_OV_ERR_INIT;
    int mapped = 0;

    hr = IDXGIResource_QueryInterface(desktop_res, &IID_ID3D11Texture2D, (void**)&desktop_tex);
    if (FAILED(hr) || !desktop_tex) {
        set_err("QI ID3D11Texture2D on desktop resource failed");
        goto done;
    }

    D3D11_TEXTURE2D_DESC tdesc;
    memset(&tdesc, 0, sizeof(tdesc));
    ID3D11Texture2D_GetDesc(desktop_tex, &tdesc);
    if (!ensure_staging(st, &tdesc)) {
        goto done;
    }

    ID3D11DeviceContext_CopyResource(st->d3d_ctx, (ID3D11Resource*)st->staging, (ID3D11Resource*)desktop_tex);

    D3D11_MAPPED_SUBRESOURCE map;
    memset(&map, 0, sizeof(map));
    hr = ID3D11DeviceContext_Map(st->d3d_ctx, (ID3D11Resource*)st->staging, 0, D3D11_MAP_READ, 0, &map);
    if (FAILED(hr) || !map.pData) {
        set_err("Map staging texture failed");
        goto done;
    }
    mapped = 1;

    int32_t cl = left - st->out_left;
    int32_t ct = top - st->out_top;
    int32_t cr = right - st->out_left;
    int32_t cb = bottom - st->out_top;
    if (cl < 0) cl = 0;
    if (ct < 0) ct = 0;
    if (cr > (int32_t)tdesc.Width) cr = (int32_t)tdesc.Width;
    if (cb > (int32_t)tdesc.Height) cb = (int32_t)tdesc.Height;
    int32_t cw = cr - cl;
    int32_t ch = cb - ct;
    if (cw <= 0 || ch <= 0) {
        set_err("capture rect outside output bounds");
        result = GW_OV_ERR_INVALID;
        goto done;
    }

    int32_t longest = cw > ch ? cw : ch;
    double scale = longest > max_side ? (double)max_side / (double)longest : 1.0;
    int32_t ow = (int32_t)llround((double)cw * scale);
    int32_t oh = (int32_t)llround((double)ch * scale);
    if (ow < 1) ow = 1;
    if (oh < 1) oh = 1;

    int64_t need_rgb = (int64_t)ow * (int64_t)oh * 3;
    if (need_rgb > out_cap) {
        set_err("out_rgb buffer too small");
        result = GW_OV_ERR_INVALID;
        goto done;
    }

    size_t need_bgra = (size_t)ow * (size_t)oh * 4u;
    uint8_t* crop_buf = (uint8_t*)realloc(st->last_crop_bgra, need_bgra);
    if (crop_buf) {
        st->last_crop_bgra = crop_buf;
        st->last_crop_w = ow;
        st->last_crop_h = oh;
        st->last_rect_l = left;
        st->last_rect_t = top;
        st->last_rect_r = right;
        st->last_rect_b = bottom;
    }

    const uint8_t* src_base = (const uint8_t*)map.pData;
    for (int32_t y = 0; y < oh; ++y) {
        int32_t sy = ct + (int32_t)(((int64_t)y * ch) / oh);
        if (sy >= cb) sy = cb - 1;
        const uint8_t* src_row = src_base + (size_t)sy * map.RowPitch;
        for (int32_t x = 0; x < ow; ++x) {
            int32_t sx = cl + (int32_t)(((int64_t)x * cw) / ow);
            if (sx >= cr) sx = cr - 1;
            const uint8_t* px = src_row + (size_t)sx * 4u;
            uint8_t b = px[0];
            uint8_t g = px[1];
            uint8_t r = px[2];
            size_t di = ((size_t)y * (size_t)ow + (size_t)x) * 3u;
            out_rgb[di + 0] = r;
            out_rgb[di + 1] = g;
            out_rgb[di + 2] = b;
            if (st->last_crop_bgra) {
                size_t bi = ((size_t)y * (size_t)ow + (size_t)x) * 4u;
                st->last_crop_bgra[bi + 0] = b;
                st->last_crop_bgra[bi + 1] = g;
                st->last_crop_bgra[bi + 2] = r;
                st->last_crop_bgra[bi + 3] = 255;
            }
        }
    }

    out_wh2[0] = ow;
    out_wh2[1] = oh;
    result = (int32_t)need_rgb;

done:
    if (mapped) {
        ID3D11DeviceContext_Unmap(st->d3d_ctx, (ID3D11Resource*)st->staging, 0);
    }
    if (desktop_tex) ID3D11Texture2D_Release(desktop_tex);
    if (desktop_res) IDXGIResource_Release(desktop_res);
    (void)IDXGIOutputDuplication_ReleaseFrame(st->dupl);
    return result;
}

static void box_blur_rgba(uint8_t* data, uint8_t* tmp, int32_t w, int32_t h, int32_t radius) {
    if (w <= 1 || h <= 1 || radius <= 0) return;
    if (radius > 24) radius = 24;
    for (int pass = 0; pass < 3; ++pass) {
        /* Horizontal pass */
        for (int32_t y = 0; y < h; ++y) {
            for (int32_t x = 0; x < w; ++x) {
                int32_t x0 = x - radius;
                int32_t x1 = x + radius;
                if (x0 < 0) x0 = 0;
                if (x1 >= w) x1 = w - 1;
                uint32_t sb = 0, sg = 0, sr = 0;
                uint32_t cnt = (uint32_t)(x1 - x0 + 1);
                for (int32_t k = x0; k <= x1; ++k) {
                    size_t si = ((size_t)y * (size_t)w + (size_t)k) * 4u;
                    sb += data[si + 0];
                    sg += data[si + 1];
                    sr += data[si + 2];
                }
                size_t di = ((size_t)y * (size_t)w + (size_t)x) * 4u;
                tmp[di + 0] = (uint8_t)(sb / cnt);
                tmp[di + 1] = (uint8_t)(sg / cnt);
                tmp[di + 2] = (uint8_t)(sr / cnt);
                tmp[di + 3] = 255;
            }
        }
        /* Vertical pass */
        for (int32_t y = 0; y < h; ++y) {
            int32_t y0 = y - radius;
            int32_t y1 = y + radius;
            if (y0 < 0) y0 = 0;
            if (y1 >= h) y1 = h - 1;
            uint32_t cnt = (uint32_t)(y1 - y0 + 1);
            for (int32_t x = 0; x < w; ++x) {
                uint32_t sb = 0, sg = 0, sr = 0;
                for (int32_t k = y0; k <= y1; ++k) {
                    size_t si = ((size_t)k * (size_t)w + (size_t)x) * 4u;
                    sb += tmp[si + 0];
                    sg += tmp[si + 1];
                    sr += tmp[si + 2];
                }
                size_t di = ((size_t)y * (size_t)w + (size_t)x) * 4u;
                data[di + 0] = (uint8_t)(sb / cnt);
                data[di + 1] = (uint8_t)(sg / cnt);
                data[di + 2] = (uint8_t)(sr / cnt);
                data[di + 3] = 255;
            }
        }
    }
}

static float rounded_rect_alpha(float x, float y, float w, float h, float r) {
    float cx = w * 0.5f;
    float cy = h * 0.5f;
    float qx = fabsf(x + 0.5f - cx) - (cx - r);
    float qy = fabsf(y + 0.5f - cy) - (cy - r);
    float dx = qx > 0.0f ? qx : 0.0f;
    float dy = qy > 0.0f ? qy : 0.0f;
    float outside = sqrtf(dx * dx + dy * dy);
    float inside = qx > qy ? qx : qy;
    if (inside > 0.0f) inside = 0.0f;
    float dist = outside + inside - r;
    float cov = 0.5f - dist;
    if (cov < 0.0f) return 0.0f;
    if (cov > 1.0f) return 1.0f;
    return cov;
}

int32_t gw_ov_render_masks(
    uint64_t handle,
    int32_t left,
    int32_t top,
    int32_t right,
    int32_t bottom,
    const float* boxes4,
    int32_t box_count,
    int32_t blur_radius
) {
    if (handle == 0) return GW_OV_ERR_INVALID;
    gw_ov_state_t* st = (gw_ov_state_t*)(uintptr_t)handle;
    if (!st->hwnd) return GW_OV_ERR_INVALID;

    /* Re-verify exclusion affinity before showing anything. */
    if (!gw_ov_verify_affinity(handle)) {
        set_err("refusing to show overlay without WDA_EXCLUDEFROMCAPTURE");
        gw_ov_hide(handle);
        return GW_OV_ERR_AFFINITY;
    }

    if (box_count <= 0 || !boxes4 || right <= left || bottom <= top) {
        gw_ov_hide(handle);
        return GW_OV_OK;
    }

    int32_t w = right - left;
    int32_t h = bottom - top;
    if (!ensure_dib(st, w, h)) return GW_OV_ERR_INIT;

    memset(st->dib_pixels, 0, (size_t)w * (size_t)h * 4u);

    /* Optionally blur a small working copy of the last captured frame for fast soft fill. */
    uint8_t* blurred = NULL;
    int32_t bw = st->last_crop_w;
    int32_t bh = st->last_crop_h;
    if (st->last_crop_bgra && bw > 1 && bh > 1) {
        size_t sz = (size_t)bw * (size_t)bh * 4u;
        blurred = (uint8_t*)malloc(sz);
        uint8_t* tmp = (uint8_t*)malloc(sz);
        if (blurred && tmp) {
            memcpy(blurred, st->last_crop_bgra, sz);
            int32_t eff_r = blur_radius > 0 ? (blur_radius / 2) : 6;
            if (eff_r < 2) eff_r = 2;
            box_blur_rgba(blurred, tmp, bw, bh, eff_r);
        }
        free(tmp);
    }

    for (int32_t bi = 0; bi < box_count; ++bi) {
        float fx1 = boxes4[bi * 4 + 0];
        float fy1 = boxes4[bi * 4 + 1];
        float fx2 = boxes4[bi * 4 + 2];
        float fy2 = boxes4[bi * 4 + 3];
        if (fx1 < 0.0f) fx1 = 0.0f;
        if (fy1 < 0.0f) fy1 = 0.0f;
        if (fx2 > 1.0f) fx2 = 1.0f;
        if (fy2 > 1.0f) fy2 = 1.0f;
        int32_t x1 = (int32_t)floorf(fx1 * (float)w);
        int32_t y1 = (int32_t)floorf(fy1 * (float)h);
        int32_t x2 = (int32_t)ceilf(fx2 * (float)w);
        int32_t y2 = (int32_t)ceilf(fy2 * (float)h);
        if (x1 < 0) x1 = 0;
        if (y1 < 0) y1 = 0;
        if (x2 > w) x2 = w;
        if (y2 > h) y2 = h;
        int32_t rw = x2 - x1;
        int32_t rh = y2 - y1;
        if (rw < 4 || rh < 4) continue;

        float corner = 10.0f;
        if (corner > (float)rw * 0.25f) corner = (float)rw * 0.25f;
        if (corner > (float)rh * 0.25f) corner = (float)rh * 0.25f;

        for (int32_t ly = 0; ly < rh; ++ly) {
            int32_t py = y1 + ly;
            int32_t src_y = (blurred && bh > 0) ? (int32_t)(((int64_t)py * bh) / h) : 0;
            if (src_y >= bh) src_y = bh - 1;
            for (int32_t lx = 0; lx < rw; ++lx) {
                int32_t px = x1 + lx;
                float cov = rounded_rect_alpha((float)lx, (float)ly, (float)rw, (float)rh, corner);
                if (cov <= 0.01f) continue;

                /* Base color from blurred desktop crop or --gw-veil fallback (18, 22, 28). */
                uint8_t cr = 18, cg = 22, cb = 28;
                if (blurred && bw > 0) {
                    int32_t src_x = (int32_t)(((int64_t)px * bw) / w);
                    if (src_x >= bw) src_x = bw - 1;
                    size_t si = ((size_t)src_y * (size_t)bw + (size_t)src_x) * 4u;
                    cb = (uint8_t)((blurred[si + 0] * 7 + 28 * 3) / 10);
                    cg = (uint8_t)((blurred[si + 1] * 7 + 22 * 3) / 10);
                    cr = (uint8_t)((blurred[si + 2] * 7 + 18 * 3) / 10);
                }

                uint8_t alpha = (uint8_t)llround((double)(cov * 238.0f));
                uint32_t pb = ((uint32_t)cb * alpha) / 255u;
                uint32_t pg = ((uint32_t)cg * alpha) / 255u;
                uint32_t pr = ((uint32_t)cr * alpha) / 255u;
                st->dib_pixels[(size_t)py * (size_t)w + (size_t)px] =
                    ((uint32_t)alpha << 24) | (pr << 16) | (pg << 8) | pb;
            }
        }
    }
    free(blurred);

    HDC screen_dc = GetDC(NULL);
    if (!screen_dc) {
        set_err("GetDC(NULL) failed in render");
        return GW_OV_ERR_INIT;
    }
    POINT pt_dst = { left, top };
    SIZE sz = { w, h };
    POINT pt_src = { 0, 0 };
    BLENDFUNCTION blend;
    blend.BlendOp = AC_SRC_OVER;
    blend.BlendFlags = 0;
    blend.SourceConstantAlpha = 255;
    blend.AlphaFormat = AC_SRC_ALPHA;

    BOOL uok = UpdateLayeredWindow(
        st->hwnd, screen_dc, &pt_dst, &sz, st->mem_dc, &pt_src, 0, &blend, ULW_ALPHA
    );
    ReleaseDC(NULL, screen_dc);
    if (!uok) {
        set_err("UpdateLayeredWindow failed");
        return GW_OV_ERR_INIT;
    }
    SetWindowPos(st->hwnd, HWND_TOPMOST, left, top, w, h, SWP_NOACTIVATE | SWP_SHOWWINDOW);
    st->visible = 1;
    pump_messages();
    return GW_OV_OK;
}

void gw_ov_hide(uint64_t handle) {
    if (handle == 0) return;
    gw_ov_state_t* st = (gw_ov_state_t*)(uintptr_t)handle;
    if (st->hwnd && st->visible) {
        ShowWindow(st->hwnd, SW_HIDE);
        st->visible = 0;
        pump_messages();
    }
}

int32_t gw_ov_last_error_slice(uint8_t* out_buf, int32_t cap) {
    if (!out_buf || cap <= 0) return 0;
    int32_t n = g_last_err_len;
    if (n > cap) n = cap;
    if (n > 0) memcpy(out_buf, g_last_err, (size_t)n);
    return n;
}
