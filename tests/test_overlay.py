"""用假的 tkinter 跑疊加視窗的繪圖流程（這裡沒有 Windows / tkinter）。"""

import sys
import time
import types

from osutool.keys import parse_keys
from osutool.rt_model import Setting
from osutool.wooting import Wooting


class FakeCanvas:
    def __init__(self, *a, **kw):
        self.calls = []

    def pack(self):
        pass

    def delete(self, *_):
        self.calls.clear()

    def __getattr__(self, name):
        if name.startswith("create_"):
            def f(*args, **kw):
                assert all(isinstance(a, (int, float)) for a in args), (name, args)
                self.calls.append((name, args, kw))
            return f
        raise AttributeError(name)


class FakeTk:
    instances = []

    def __init__(self):
        self.after_q = []
        self.quitted = False
        FakeTk.instances.append(self)

    def title(self, *_): pass
    def overrideredirect(self, *_): pass
    def attributes(self, *_): pass
    def config(self, **_): pass
    def geometry(self, *_): pass
    def update_idletasks(self): pass
    def winfo_screenwidth(self): return 1920
    def winfo_screenheight(self): return 1080
    def winfo_id(self): return 1
    def lift(self): pass
    def destroy(self): pass

    def after(self, ms, fn):
        self.after_q.append(fn)

    def quit(self):
        self.quitted = True

    def mainloop(self):
        for _ in range(200):
            if self.quitted or not self.after_q:
                return
            fn = self.after_q.pop(0)
            time.sleep(0.005)
            fn()


def test_overlay_draws_and_summarizes(monkeypatch):
    fake_tk = types.ModuleType("tkinter")
    fake_tk.Tk = FakeTk
    fake_tk.Canvas = FakeCanvas
    fake_tk.TclError = RuntimeError
    monkeypatch.setitem(sys.modules, "tkinter", fake_tk)
    import osutool.overlay as ov
    monkeypatch.setattr(ov, "_click_through", lambda root: None)

    t0 = time.perf_counter()

    def depth(hid):  # Z 用 100ms 週期上下，X 一直壓著
        ph = ((time.perf_counter() - t0) / 0.1) % 1.0
        return (0.5 if ph < 0.5 else 0.1) if hid == 0x1D else 0.5

    lib = types.SimpleNamespace(wooting_analog_initialise=lambda: 1,
                                wooting_analog_uninitialise=lambda: 1,
                                wooting_analog_read_analog=depth)
    sdk = Wooting(lib=lib)
    lines = ov.run_overlay(sdk, parse_keys("Z,X"), Setting(0.8, 0.2, 0.2, False), 4.0,
                           minutes=0.01)
    assert lines[0].startswith("=== 即時測試結果")
    assert "讀取頻率" in lines[1]
    assert "Z：按下" in lines[2] and "X：按下" in lines[3]
    root = FakeTk.instances[-1]
    assert root.quitted  # minutes 到了會自動結束
