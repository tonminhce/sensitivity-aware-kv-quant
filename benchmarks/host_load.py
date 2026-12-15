"""Host-load probe for Mnemosyne benchmark windows.

Measures the **system-wide** CPU busy fraction over a time window, so that a
benchmark row can be annotated with how much of the machine was already busy.
This is the control that the Milestone 4 protocol requires for any throughput
claim (EXPERIMENT_PROTOCOL.md section 5; A11).

Implementation notes:
  * On Windows the counters come from `kernel32.GetSystemTimes`, which reports
    cumulative idle / kernel / user times for the whole machine. The busy
    fraction over a window is (delta_kernel + delta_user - delta_idle) /
    (delta_kernel + delta_user).
  * On POSIX the counters come from `os.times()`, which reports the same
    cumulative quantities for the machine.
  * The value is a **control**, not a correction: it is recorded alongside the
    measurement and never used to adjust the measured throughput.
"""

from __future__ import annotations

import os
import time

IS_WINDOWS = os.name == "nt"

if IS_WINDOWS:
    import ctypes
    from ctypes import wintypes

    class _FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

        def as_int(self) -> int:
            return (self.dwHighDateTime << 32) | self.dwLowDateTime

    _GetSystemTimes = ctypes.windll.kernel32.GetSystemTimes
    _GetSystemTimes.argtypes = [
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
    ]
    _GetSystemTimes.restype = wintypes.BOOL


def _windows_times() -> tuple[int, int, int]:
    idle = _FILETIME()
    kernel = _FILETIME()
    user = _FILETIME()
    if not _GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        raise OSError("GetSystemTimes failed")
    return idle.as_int(), kernel.as_int(), user.as_int()


def _posix_times() -> tuple[int, int, int]:
    t = os.times()
    return int(t[3] * 1e7), int(t[0] * 1e7), int(t[1] * 1e7)


def _times() -> tuple[int, int, int]:
    return _windows_times() if IS_WINDOWS else _posix_times()


class HostLoadMonitor:
    """Accumulates system-wide CPU busy fractions over measured windows."""

    def __init__(self) -> None:
        self.windows: list[dict] = []
        self._prev = None

    def measure(self, label: str) -> dict:
        """Measures one window: the busy fraction between the previous call and now."""
        idle, kernel, user = _times()
        now = time.time()
        prev = self._prev
        self._prev = (idle, kernel, user, now)
        if prev is None:
            return {"label": label, "busy_fraction": None, "window_s": 0.0}
        p_idle, p_kernel, p_user, p_now = prev
        d_idle = idle - p_idle
        d_kernel = kernel - p_kernel
        d_user = user - p_user
        d_total = d_kernel + d_user
        busy = None
        if d_total > 0:
            busy = max(0.0, min(1.0, (d_total - d_idle) / d_total))
        rec = {
            "label": label,
            "busy_fraction": busy,
            "window_s": round(now - p_now, 3),
        }
        self.windows.append(rec)
        return rec

    def summary(self) -> dict:
        """Aggregates the measured windows."""
        vals = [w["busy_fraction"] for w in self.windows if w.get("busy_fraction") is not None]
        if not vals:
            return {"samples": 0}
        ordered = sorted(vals)
        n = len(ordered)
        median = ordered[n // 2] if n % 2 else 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])
        return {
            "samples": n,
            "median_busy_fraction": round(median, 4),
            "min_busy_fraction": round(ordered[0], 4),
            "max_busy_fraction": round(ordered[-1], 4),
            "mean_busy_fraction": round(sum(vals) / n, 4),
        }
