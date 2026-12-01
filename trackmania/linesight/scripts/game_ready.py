"""Check whether a launched Trackmania window is actually rendering.

A TrackMania instance that loses the multi-instance boot race shows a blank
white 800x600 window forever: the TMInterface port is already listening, so a
port check alone reports it as ready. This helper captures the window and
measures how much of it is pure white.

Usage:
    python scripts/game_ready.py <pid> [timeout_seconds] [poll_seconds]

Exit codes:
    0   window renders real content (not the blank white startup screen)
    1   still blank white after the timeout
    2   no TrackMania window found for that pid
"""

import ctypes
import sys
import time

import numpy as np
import win32con
import win32gui
import win32process
import win32ui

WHITE_THRESHOLD = 235
MAX_WHITE_FRACTION = 0.85

_print_window = ctypes.windll.user32.PrintWindow
_print_window.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
_print_window.restype = ctypes.c_int


def find_window(pid):
    windows = []

    def callback(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return True
        if "TrackMania" not in win32gui.GetWindowText(hwnd):
            return True
        try:
            _, window_pid = win32process.GetWindowThreadProcessId(hwnd)
        except Exception:
            return True
        if window_pid != pid:
            return True
        left, top, right, bottom = win32gui.GetWindowRect(hwnd)
        windows.append((hwnd, (right - left) * (bottom - top)))
        return True

    win32gui.EnumWindows(callback, None)
    if not windows:
        return None
    return max(windows, key=lambda item: item[1])[0]


def white_fraction(hwnd):
    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        return 1.0
    window_dc = win32gui.GetWindowDC(hwnd)
    try:
        source_dc = win32ui.CreateDCFromHandle(window_dc)
        memory_dc = source_dc.CreateCompatibleDC()
        bitmap = win32ui.CreateBitmap()
        bitmap.CreateCompatibleBitmap(source_dc, width, height)
        memory_dc.SelectObject(bitmap)
        _print_window(hwnd, memory_dc.GetSafeHdc(), 2)
        bits = bitmap.GetBitmapBits(True)
        image = np.frombuffer(bits, dtype=np.uint8).reshape(height, width, 4)
        white = np.all(image[:, :, :3] > WHITE_THRESHOLD, axis=2)
        memory_dc.DeleteDC()
        return float(white.mean())
    finally:
        win32gui.ReleaseDC(hwnd, window_dc)


def main():
    pid = int(sys.argv[1])
    timeout = float(sys.argv[2]) if len(sys.argv) > 2 else 120.0
    poll = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0

    start = time.perf_counter()
    last_report = 0.0
    while True:
        hwnd = find_window(pid)
        if hwnd is None:
            print(f"pid={pid} no window yet", flush=True)
        else:
            if win32gui.IsIconic(hwnd):
                win32gui.ShowWindow(hwnd, win32con.SW_SHOWNOACTIVATE)
            fraction = white_fraction(hwnd)
            elapsed = time.perf_counter() - start
            if fraction <= MAX_WHITE_FRACTION:
                print(f"pid={pid} READY white={fraction:.2f} after {elapsed:.0f}s", flush=True)
                return 0
            if elapsed - last_report >= 10:
                print(f"pid={pid} still white={fraction:.2f} after {elapsed:.0f}s", flush=True)
                last_report = elapsed
        if time.perf_counter() - start > timeout:
            print(f"pid={pid} STUCK white after {timeout:.0f}s", flush=True)
            return 1
        time.sleep(poll)


if __name__ == "__main__":
    sys.exit(main())
