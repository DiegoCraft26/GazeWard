# Win32 / DXGI / Direct2D Overlay Shim (`ffi/win32_overlay/`)

Thin opaque-handle C11 wrapper over DXGI Desktop Duplication, Win32 layered click-through windows, `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)`, and Direct2D Gaussian blur rendering.
Contains zero inference or policy logic.
