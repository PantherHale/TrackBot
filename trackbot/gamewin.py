# gamewin.py — find and gently move the Trackmania window. NEVER steals focus.
#
# The bot's plugin only answers while the game is drawing (not minimized). These helpers
# un-minimize it WITHOUT activating it and push it to the BACK of the window pile, so it
# never jumps on top of what you're doing and never grabs your mouse/keyboard.

import ctypes
import time

SW_SHOWNOACTIVATE = 4       # show at its last size, don't activate
SW_SHOWMINNOACTIVE = 7      # minimize, don't activate
HWND_BOTTOM = 1
HWND_NOTOPMOST = -2
SWP_NOSIZE, SWP_NOMOVE, SWP_NOACTIVATE = 0x0001, 0x0002, 0x0010


def _user32():
    return ctypes.windll.user32


def find():
    """(handle, title) of the TrackMania Forever window, or (None, None)."""
    try:
        user32 = _user32()
    except (AttributeError, OSError):      # not Windows
        return None, None
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def cb(hwnd, _):
        n = user32.GetWindowTextLengthW(hwnd)
        if n and user32.IsWindowVisible(hwnd):
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            if "TrackMania" in buf.value and "Forever" in buf.value:
                found.append((hwnd, buf.value))
        return True

    user32.EnumWindows(cb, 0)
    return found[0] if found else (None, None)


def is_minimized(hwnd):
    return bool(hwnd) and bool(_user32().IsIconic(hwnd))


def wake_quietly(hwnd):
    """Un-minimize so the plugin can talk, but keep it BEHIND your other windows."""
    if not hwnd:
        return
    u = _user32()
    u.SetWindowPos(hwnd, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE)
    if u.IsIconic(hwnd):
        u.ShowWindow(hwnd, SW_SHOWNOACTIVATE)
        time.sleep(1.0)
    u.SetWindowPos(hwnd, HWND_BOTTOM, 0, 0, 0, 0, SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE)


def show_without_focus(hwnd):
    """Visible (e.g. for filming) but still without taking the keyboard/mouse."""
    if not hwnd:
        return
    u = _user32()
    if u.IsIconic(hwnd):
        u.ShowWindow(hwnd, SW_SHOWNOACTIVATE)
        time.sleep(1.0)
    u.SetWindowPos(hwnd, 0, 0, 0, 0, 0, SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE)  # 0 = HWND_TOP


def tuck_away(hwnd):
    """Minimize without activating anything. Training keeps going once connected."""
    if hwnd and not is_minimized(hwnd):
        _user32().ShowWindow(hwnd, SW_SHOWMINNOACTIVE)


def idle_seconds():
    """Seconds since the last keyboard/mouse input on this PC."""
    class LASTINPUTINFO(ctypes.Structure):
        _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]
    try:
        info = LASTINPUTINFO(ctypes.sizeof(LASTINPUTINFO), 0)
        if not _user32().GetLastInputInfo(ctypes.byref(info)):
            return 0.0
        return ((ctypes.windll.kernel32.GetTickCount() - info.dwTime) & 0xFFFFFFFF) / 1000.0
    except (AttributeError, OSError):
        return 0.0
