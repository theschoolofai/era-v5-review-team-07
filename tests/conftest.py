"""Test-only stand-in for v5.common.events, which ckpt.py imports but this review repo does not ship.

The real module lives in the lab repo (teams/07-infrastructure/common/events.py). Only Timer and emit are used by
ckpt.py; here emit records every event in EVENTS so tests can assert on them. If the real module is importable,
it is used and nothing is stubbed.
"""
import os
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EVENTS = []

try:
    import v5.common.events  # noqa: F401
except ImportError:
    class Timer:
        def __init__(self):
            self.t0 = time.perf_counter()

        def s(self):
            return round(time.perf_counter() - self.t0, 6)

    def emit(name, **kw):
        EVENTS.append((name, kw))

    common = types.ModuleType("v5.common")
    events = types.ModuleType("v5.common.events")
    events.Timer, events.emit, events.EVENTS = Timer, emit, EVENTS
    common.events = events
    sys.modules.setdefault("v5.common", common)
    sys.modules.setdefault("v5.common.events", events)
