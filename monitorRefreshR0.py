import ctypes
import win32gui
import win32con
from ctypes import wintypes

# Define missing types
HRESULT = ctypes.c_long
ULONGLONG = ctypes.c_ulonglong

# Structures
class UNSIGNED_RATIO(ctypes.Structure):
    _fields_ = [
        ("uiNumerator", wintypes.UINT),
        ("uiDenominator", wintypes.UINT)
    ]

class DWM_TIMING_INFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("rateRefresh", UNSIGNED_RATIO),
        ("qpcRefreshPeriod", ctypes.c_longlong),
        ("qpcVBlank", ctypes.c_longlong),
        ("cRefresh", ULONGLONG),
        ("cDXRefresh", ULONGLONG),
        ("qpcCompose", ctypes.c_longlong),
        ("cFrame", ULONGLONG),
        ("cDXPresent", ULONGLONG),
    ]

# Load dwmapi
dwmapi = ctypes.WinDLL("dwmapi")
DwmGetCompositionTimingInfo = dwmapi.DwmGetCompositionTimingInfo
DwmGetCompositionTimingInfo.argtypes = [wintypes.HWND, ctypes.POINTER(DWM_TIMING_INFO)]
DwmGetCompositionTimingInfo.restype = HRESULT

# Create a dummy window using pywin32
wnd_class = "DummyWindowClass"

def wnd_proc(hwnd, msg, wparam, lparam):
    return win32gui.DefWindowProc(hwnd, msg, wparam, lparam)

wc = win32gui.WNDCLASS()
wc.lpfnWndProc = wnd_proc
wc.lpszClassName = wnd_class
class_atom = win32gui.RegisterClass(wc)

hwnd = win32gui.CreateWindow(
    wnd_class,
    "Dummy Window",
    win32con.WS_OVERLAPPEDWINDOW,
    0, 0, 100, 100,
    0, 0, 0, None
)

# Now call DwmGetCompositionTimingInfo with real HWND
timing_info = DWM_TIMING_INFO()
timing_info.cbSize = ctypes.sizeof(DWM_TIMING_INFO)

hr = DwmGetCompositionTimingInfo(hwnd, ctypes.byref(timing_info))

if hr == 0:
    numerator = timing_info.rateRefresh.uiNumerator
    denominator = timing_info.rateRefresh.uiDenominator
    refresh_rate = numerator / denominator if denominator != 0 else 0.0

    print("✅ DWM Timing Info:")
    print(f"  Refresh Rate      : {refresh_rate:.2f} Hz")
    print(f"  QPC Last VBlank   : {timing_info.qpcVBlank}")
    print(f"  QPC Compose Time  : {timing_info.qpcCompose}")
    print(f"  Frame Count       : {timing_info.cFrame}")
    print(f"  Present Count     : {timing_info.cDXPresent}")
else:
    print(f"❌ Failed again. HRESULT: {hex(hr & 0xFFFFFFFF)}")
