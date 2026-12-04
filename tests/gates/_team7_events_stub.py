"""v5/common/events.py is imported by v5/ckpt/ckpt.py but is not in this repository. When it is missing, the Team 7
gates put a stand-in with the same two names (emit, Timer) in its place; the real module is used when present."""
import sys
import time
import types


def install():
    try:
        import v5.common.events  # noqa: F401
        return
    except ImportError:
        pass
    ev = types.ModuleType("v5.common.events")
    ev.events = []

    def emit(event, **fields):
        ev.events.append({"event": event, **fields})
    ev.emit = emit

    class Timer:
        def __init__(self):
            self.t0 = time.perf_counter()

        def s(self):
            return round(time.perf_counter() - self.t0, 4)
    ev.Timer = Timer
    sys.modules.setdefault("v5.common", types.ModuleType("v5.common"))
    sys.modules["v5.common.events"] = ev
