# winprobe.py — read-only Windows measurements for readiness.py. Nothing here takes the focus, sends
# keys or mouse moves, or changes a setting; it only LOOKS.
#
#   picture_changes(hwnd)   how many pixels of the game window changed over ~1.5 s (0 = frozen)
#   others_cores(pid, s)    CPU used by everything except one process, in cores, over s seconds
#   display_state()         {"display": 1, "lid": 1, ...}: is the screen on, is the lid open
#   window_pid(hwnd)        the process that owns a window

import ctypes
import time
from ctypes import wintypes

import numpy as np

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
kernel32 = ctypes.windll.kernel32
ole32 = ctypes.windll.ole32
user32.SetProcessDPIAware()
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
kernel32.GetSystemTimes.argtypes = [ctypes.POINTER(wintypes.FILETIME)] * 3


# ---------------------------------------------------------------------------- the picture
class _BitmapInfoHeader(ctypes.Structure):
    _fields_ = [("biSize", ctypes.c_uint32), ("biWidth", ctypes.c_int32), ("biHeight", ctypes.c_int32),
                ("biPlanes", ctypes.c_uint16), ("biBitCount", ctypes.c_uint16), ("biCompression", ctypes.c_uint32),
                ("biSizeImage", ctypes.c_uint32), ("biXPelsPerMeter", ctypes.c_int32),
                ("biYPelsPerMeter", ctypes.c_int32), ("biClrUsed", ctypes.c_uint32),
                ("biClrImportant", ctypes.c_uint32)]


def _grab(hwnd):
    """The window's current picture as an int16 array [h, w, 3] (PrintWindow: the window is not touched)."""
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    w, h = max(rect.right - rect.left, 1), max(rect.bottom - rect.top, 1)
    hdc = user32.GetWindowDC(hwnd)
    mdc = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
    try:
        gdi32.SelectObject(mdc, bmp)
        user32.PrintWindow(hwnd, mdc, 2)                       # 2 = PW_RENDERFULLCONTENT
        info = _BitmapInfoHeader(ctypes.sizeof(_BitmapInfoHeader), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
        buf = ctypes.create_string_buffer(w * h * 4)
        gdi32.GetDIBits(mdc, bmp, 0, h, buf, ctypes.byref(info), 0)
    finally:
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mdc)
        user32.ReleaseDC(hwnd, hdc)
    return np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)[:, :, :3].astype(np.int16)


def picture_changes(hwnd, frames=3, gap_s=0.7):
    """The largest number of pixels that differ between two consecutive captures of the window.
    0 means the picture is frozen; a game that is drawing changes thousands (its race clock alone)."""
    shots = []
    for i in range(frames):
        if i:
            time.sleep(gap_s)
        shots.append(_grab(hwnd))
    return max(int((np.abs(a - b).sum(axis=2) > 0).sum()) for a, b in zip(shots, shots[1:]))


def window_pid(hwnd):
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return pid.value


# ---------------------------------------------------------------------------- the CPU
def _seconds(ft):
    return ((ft.dwHighDateTime << 32) | ft.dwLowDateTime) / 1e7


def system_busy_s():
    """CPU-seconds the whole PC has worked so far (all logical processors added up)."""
    idle, kernel, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
    kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
    return _seconds(kernel) + _seconds(user) - _seconds(idle)       # kernel time includes the idle time


def process_cpu_s(pid):
    """CPU-seconds one process has used so far (0.0 if it can't be opened)."""
    handle = kernel32.OpenProcess(0x1000, False, pid)                # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return 0.0
    try:
        made, gone, kernel, user = (wintypes.FILETIME() for _ in range(4))
        ok = kernel32.GetProcessTimes(handle, ctypes.byref(made), ctypes.byref(gone),
                                      ctypes.byref(kernel), ctypes.byref(user))
        return _seconds(kernel) + _seconds(user) if ok else 0.0
    finally:
        kernel32.CloseHandle(handle)


def others_cores(pid, secs=8.0):
    """CPU used by everything except process `pid` over `secs` seconds, in cores (1.0 = one logical
    processor fully busy). Interrupts and the System process count as 'others' too."""
    busy0, mine0, t0 = system_busy_s(), process_cpu_s(pid), time.perf_counter()
    time.sleep(secs)
    busy1, mine1, t1 = system_busy_s(), process_cpu_s(pid), time.perf_counter()
    return max(((busy1 - busy0) - (mine1 - mine0)) / (t1 - t0), 0.0)


# ---------------------------------------------------------------------------- display and lid
LRESULT = ctypes.c_ssize_t
WM_POWERBROADCAST, PBT_POWERSETTINGCHANGE, HWND_MESSAGE = 0x218, 0x8013, -3


class _Guid(ctypes.Structure):
    _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD),
                ("Data4", ctypes.c_ubyte * 8)]


class _PowerSetting(ctypes.Structure):                  # the header of POWERBROADCAST_SETTING
    _fields_ = [("PowerSetting", _Guid), ("DataLength", wintypes.DWORD)]


def _guid(text):
    g = _Guid()
    ole32.CLSIDFromString(ctypes.c_wchar_p(text), ctypes.byref(g))
    return g


# name -> (what the numbers mean, the Windows setting that reports it)
POWER_SETTINGS = {
    "display": ("0 off, 1 on, 2 dimmed", "{6FE69556-704A-47A0-8F24-C28D936FDA47}"),
    "lid": ("0 closed, 1 open", "{BA3E0F4D-B817-4094-A2D1-D56379E6A0F3}"),
    "presence": ("0 user present, 2 inactive", "{3C0F4548-C03F-4C4D-B9F2-237EDE686376}"),
    "power": ("0 AC, 1 battery, 2 short-term battery", "{5D3E9A59-E9D5-4B00-A6BD-FF34FF516548}"),
}
_NAME_OF = {bytes(_guid(g)): name for name, (_, g) in POWER_SETTINGS.items()}
_seen = {}

_WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.DefWindowProcW.restype = LRESULT
user32.RegisterPowerSettingNotification.restype = wintypes.HANDLE
user32.RegisterPowerSettingNotification.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Guid), wintypes.DWORD]
user32.UnregisterPowerSettingNotification.argtypes = [wintypes.HANDLE]
user32.CreateWindowExW.restype = wintypes.HWND
user32.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND,
                                   wintypes.HANDLE, wintypes.HINSTANCE, wintypes.LPVOID]


@_WNDPROC
def _on_message(hwnd, msg, wparam, lparam):
    if msg == WM_POWERBROADCAST and wparam == PBT_POWERSETTINGCHANGE:
        setting = ctypes.cast(lparam, ctypes.POINTER(_PowerSetting)).contents
        data = ctypes.string_at(lparam + ctypes.sizeof(_PowerSetting), setting.DataLength)
        name = _NAME_OF.get(bytes(setting.PowerSetting))
        if name and data:
            _seen[name] = int.from_bytes(data[:4], "little")
        return 1
    return user32.DefWindowProcW(hwnd, msg, wparam, lparam)


class _WindowClass(ctypes.Structure):
    _fields_ = [("style", wintypes.UINT), ("lpfnWndProc", _WNDPROC), ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int), ("hInstance", wintypes.HINSTANCE), ("hIcon", wintypes.HANDLE),
                ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HANDLE),
                ("lpszMenuName", wintypes.LPCWSTR), ("lpszClassName", wintypes.LPCWSTR)]


_listener = None


def _listener_window():
    """One hidden, message-only window for the whole process (it never appears on screen)."""
    global _listener
    if _listener:
        return _listener
    instance = kernel32.GetModuleHandleW(None)
    wc = _WindowClass()
    wc.lpfnWndProc, wc.hInstance, wc.lpszClassName = _on_message, instance, "TrackBotPowerListener"
    user32.RegisterClassW.argtypes = [ctypes.POINTER(_WindowClass)]
    user32.RegisterClassW(ctypes.byref(wc))
    _listener = user32.CreateWindowExW(0, "TrackBotPowerListener", "x", 0, 0, 0, 0, 0, HWND_MESSAGE,
                                       None, instance, None)
    if not _listener:
        raise OSError("could not create the power listener window")
    return _listener


def display_state(wait_s=1.5):
    """Current display / lid / user-presence / power-source values, e.g. {"display": 0, "lid": 0,
    "presence": 2, "power": 0}. Windows sends each value right after we ask to be told about changes;
    a name is missing if Windows sent nothing for it."""
    hwnd = _listener_window()
    _seen.clear()
    handles = []
    for _, (_, guid_text) in POWER_SETTINGS.items():
        g = _guid(guid_text)
        handles.append(user32.RegisterPowerSettingNotification(hwnd, ctypes.byref(g), 0))
    msg = wintypes.MSG()
    t0 = time.time()
    while time.time() - t0 < wait_s and len(_seen) < len(POWER_SETTINGS):
        while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))
        time.sleep(0.05)
    for h in handles:
        if h:
            user32.UnregisterPowerSettingNotification(h)
    return dict(_seen)
