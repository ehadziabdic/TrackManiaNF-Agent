"""Keep every running Trackmania training window unminimized and windowed.

Two jobs:

1. A minimized TMNF window stops producing simulation steps, so a collector can
   look connected while it contributes almost nothing. This watchdog finds each
   TmForever main window and restores it with SW_SHOWNOACTIVATE, which does not
   steal focus from whatever the user is doing.
2. TMInterface can bring a game up borderless, always-on-top and pinned at the
   top left, which looks like fullscreen, cannot be moved, and makes the desktop
   feel frozen. Every pass also forces a normal title bar and an 800x600 client
   area, so a fresh game never stays in that state.

Usage:
    python scripts/keep_windows_alive.py [interval_seconds]
"""

import ctypes
import sys
import time

import win32api
import win32con
import win32gui
import win32process

GAME_CLIENT_WIDTH = 800
GAME_CLIENT_HEIGHT = 600
GAME_LEFT = 20
GAME_TOP = 20


class _WindowRect(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


def force_windowed(hwnd, left=GAME_LEFT, top=GAME_TOP):
    """Turn a borderless, topmost or fullscreen game window into a normal one."""
    try:
        style = win32gui.GetWindowLong(hwnd, win32con.GWL_STYLE)
        ex_style = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
        _, _, client_w, client_h = win32gui.GetClientRect(hwnd)
        window_left, window_top, _, _ = win32gui.GetWindowRect(hwnd)
    except Exception:
        return False

    wanted_style = (
        style
        | win32con.WS_CAPTION
        | win32con.WS_THICKFRAME
        | win32con.WS_SYSMENU
        | win32con.WS_MINIMIZEBOX
    ) & ~win32con.WS_POPUP
    wanted_ex_style = ex_style & ~win32con.WS_EX_TOPMOST & ~win32con.WS_EX_TOOLWINDOW

    if (
        style == wanted_style
        and ex_style == wanted_ex_style
        and client_w == GAME_CLIENT_WIDTH
        and client_h == GAME_CLIENT_HEIGHT
        and window_left == left
        and window_top == top
    ):
        return False

    win32gui.SetWindowLong(hwnd, win32con.GWL_STYLE, wanted_style)
    win32gui.SetWindowLong(hwnd, win32con.GWL_EXSTYLE, wanted_ex_style)

    rect = _WindowRect(0, 0, GAME_CLIENT_WIDTH, GAME_CLIENT_HEIGHT)
    ctypes.windll.user32.AdjustWindowRectEx(ctypes.byref(rect), wanted_style, False, wanted_ex_style)
    win32gui.SetWindowPos(
        hwnd,
        win32con.HWND_NOTOPMOST,
        left,
        top,
        rect.right - rect.left,
        rect.bottom - rect.top,
        win32con.SWP_FRAMECHANGED | win32con.SWP_SHOWWINDOW,
    )
    win32gui.ShowWindow(hwnd, win32con.SW_SHOWNOACTIVATE)
    return True


def find_game_windows():
    """Return {pid: (hwnd, area)} for the largest visible TrackMania window per pid."""
    result = {}

    def callback(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return True
        title = win32gui.GetWindowText(hwnd)
        if "TrackMania" not in title:
            return True
        try:
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            left, top, right, bottom = win32gui.GetWindowRect(hwnd)
        except Exception:
            return True
        area = max(0, right - left) * max(0, bottom - top)
        if pid not in result or area > result[pid][1]:
            result[pid] = (hwnd, area)
        return True

    win32gui.EnumWindows(callback, None)
    return result


def main():
    interval = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
    print(f"Window watchdog started, interval {interval}s", flush=True)
    while True:
        try:
            windows = find_game_windows()
            screen_width = win32api.GetSystemMetrics(0)
            max_columns = max(1, (screen_width - GAME_LEFT) // 840)
            for column, (pid, (hwnd, _area)) in enumerate(sorted(windows.items())):
                left = GAME_LEFT + (column % max_columns) * 840
                if win32gui.IsIconic(hwnd):
                    win32gui.ShowWindow(hwnd, win32con.SW_SHOWNOACTIVATE)
                    print(f"Restored minimized game window pid={pid}", flush=True)
                if force_windowed(hwnd, left=left, top=GAME_TOP):
                    print(f"Forced windowed mode on game window pid={pid} at x={left}", flush=True)
        except Exception as exc:
            print(f"Watchdog error: {exc}", flush=True)
        time.sleep(interval)


if __name__ == "__main__":
    main()
