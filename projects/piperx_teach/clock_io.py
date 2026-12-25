"""One host time base. Linux monotonic/realtime; use QPC for Windows offline simulations."""

import sys, time

host_ns = time.monotonic_ns
wall_ns = time.time_ns
if sys.platform == "win32":
    # On Python 3.12/Windows older time.monotonic() can tick in 15.625 ms steps.
    import ctypes

    host_ns = time.perf_counter_ns
    _utc = ctypes.WinDLL("kernel32").GetSystemTimePreciseAsFileTime
    _utc.argtypes = [ctypes.POINTER(ctypes.c_ulonglong)]
    _utc.restype = None

    def wall_ns():
        t = ctypes.c_ulonglong()
        _utc(ctypes.byref(t))
        return 100 * (t.value - 116444736000000000)
