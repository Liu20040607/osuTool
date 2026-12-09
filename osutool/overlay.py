"""疊加在 osu! 畫面上的即時顯示（Windows）。

永遠置頂、滑鼠點擊會穿透（不影響遊戲操作），只讀 Wooting SDK，不碰 osu!。
osu! 需要用「無邊框」或「視窗」模式，獨佔全螢幕會把它蓋掉。

每顆鍵顯示：
- 深度條（0～4mm）與觸發點線（白）
- 按住中：要抬到哪裡才會放開（藍線）；放開中：要壓到哪裡才會再觸發（綠線）
- 抬了但沒放開（連打這一下會漏）時閃黃色，顯示「抬 0.18 / 需 0.20」
"""

from __future__ import annotations

import collections
import threading
import time

from .keys import Key
from .live import LiveKey, summarize
from .rt_model import Setting

BG = "#010101"  # 透明色
W_BAR, H_BAR, GAP = 38, 220, 26
TRACE_S = 1.5  # 深度軌跡顯示幾秒
FLASH_S = 0.35
MAX_MM = 4.0


class Reader(threading.Thread):
    """背景讀取 SDK（約 1000 Hz），跑即時 RT 模型。"""

    def __init__(self, sdk, keys: tuple[Key, Key], setting: Setting, mm: float, rate=1000.0):
        super().__init__(daemon=True)
        self.sdk, self.keys, self.mm = sdk, keys, mm
        self.lives = [LiveKey(setting), LiveKey(setting)]
        self.depth = [0.0, 0.0]
        self.last_short = [None, None]
        self.trace = [collections.deque(maxlen=int(TRACE_S * 120)) for _ in range(2)]
        self.dt = 1.0 / rate
        self.stop = threading.Event()
        self.t0 = time.perf_counter()
        self.elapsed = 0.0
        self.samples = 0

    def run(self):
        read = self.sdk.read
        nxt = time.perf_counter()
        last_trace = 0.0
        while not self.stop.is_set():
            now = time.perf_counter()
            t = now - self.t0
            for k, key in enumerate(self.keys):
                d = read(key.hid) * self.mm
                self.depth[k] = d
                _, _, ev = self.lives[k].feed(t, d)
                if ev is not None:
                    self.last_short[k] = ev
            if t - last_trace >= 1 / 120:
                last_trace = t
                for k in range(2):
                    self.trace[k].append((t, self.depth[k], self.lives[k].pressed))
            self.elapsed = t
            self.samples += 1
            nxt += self.dt
            delay = nxt - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                nxt = time.perf_counter()


def _click_through(root):
    """Windows：滑鼠點擊穿透、不出現在工作列、不搶焦點。"""
    import ctypes
    user32 = ctypes.windll.user32
    hwnd = user32.GetParent(root.winfo_id()) or root.winfo_id()
    GWL_EXSTYLE = -20
    ex = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    ex |= 0x00080000 | 0x00000020 | 0x00000080 | 0x08000000  # LAYERED|TRANSPARENT|TOOLWINDOW|NOACTIVATE
    user32.SetWindowLongW(hwnd, GWL_EXSTYLE, ex)


def run_overlay(sdk, keys: tuple[Key, Key], setting: Setting, mm: float,
                pos: tuple[int, int] | None = None, scale: float = 1.0,
                minutes: float | None = None) -> list[str]:
    import signal
    import tkinter as tk

    stop_req = threading.Event()
    old_handler = signal.signal(signal.SIGINT, lambda *_: stop_req.set())

    reader = Reader(sdk, keys, setting, mm)
    wb, hb, gap = int(W_BAR * scale), int(H_BAR * scale), int(GAP * scale)
    trace_w = int(110 * scale)
    width = 2 * (wb + trace_w) + 3 * gap
    height = hb + int(64 * scale)

    root = tk.Tk()
    root.title("osutool overlay")
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.9)
    root.config(bg=BG)
    try:
        root.attributes("-transparentcolor", BG)
    except tk.TclError:
        pass
    if pos is None:
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        pos = (sw - width - 20, (sh - height) // 2)
    root.geometry(f"{width}x{height}+{pos[0]}+{pos[1]}")
    cv = tk.Canvas(root, width=width, height=height, bg=BG, highlightthickness=0)
    cv.pack()
    font = ("Segoe UI", max(8, int(10 * scale)), "bold")
    small = ("Segoe UI", max(7, int(8 * scale)))
    root.update_idletasks()
    try:
        _click_through(root)
    except Exception:  # noqa: BLE001  非 Windows 或權限問題：仍可顯示，只是不能點穿
        pass

    top = int(24 * scale)

    def y_of(d):
        return top + hb * min(max(d, 0.0), MAX_MM) / MAX_MM

    def draw():
        cv.delete("all")
        now = reader.elapsed
        for k in range(2):
            lk = reader.lives[k]
            x0 = gap + k * (wb + trace_w + gap)
            d = reader.depth[k]
            ev = reader.last_short[k]
            flash = ev is not None and now - ev.t < FLASH_S
            frame = "#ffd400" if flash else "#606060"
            cv.create_rectangle(x0, top, x0 + wb, top + hb, outline=frame, width=2 if flash else 1,
                                fill="#202020")
            fill = "#3ad16b" if lk.pressed else "#8a8a8a"
            cv.create_rectangle(x0 + 2, top, x0 + wb - 2, y_of(d), outline="", fill=fill)
            ya = y_of(setting.actuation)
            cv.create_line(x0 - 4, ya, x0 + wb + 4, ya, fill="#ffffff", width=2)
            rl = lk.release_line
            if rl is not None:
                y = y_of(rl)
                cv.create_line(x0 - 4, y, x0 + wb + 4, y, fill="#4aa3ff", width=2)
            elif lk.armed:
                y = y_of(lk.press_line)
                cv.create_line(x0 - 4, y, x0 + wb + 4, y, fill="#3ad16b", width=2, dash=(3, 2))
            cv.create_text(x0 + wb / 2, top - int(12 * scale), text=keys[k].name, fill="#ffffff",
                           font=font)
            cv.create_text(x0 + wb / 2, top + hb + int(12 * scale), text=f"{d:4.2f}mm",
                           fill="#dddddd", font=small)
            n_short = len(lk.short_lifts)
            cv.create_text(x0 + wb / 2, top + hb + int(28 * scale),
                           text=f"漏 {n_short}" if n_short else f"{lk.presses}",
                           fill="#ffd400" if n_short else "#aaaaaa", font=small)
            # 深度軌跡
            tx0 = x0 + wb + int(6 * scale)
            pts = [(tx0 + trace_w * (1 - (now - t) / TRACE_S), y_of(dd), pr)
                   for t, dd, pr in list(reader.trace[k]) if now - t <= TRACE_S]
            if len(pts) > 1:
                cv.create_line(*[c for x, y, _ in pts for c in (x, y)], fill="#bbbbbb", width=1)
                for (x, y, pr), (_, _, prev) in zip(pts[1:], pts[:-1]):
                    if pr and not prev:
                        cv.create_oval(x - 2, y - 2, x + 2, y + 2, fill="#3ad16b", outline="")
            cv.create_line(tx0, ya, tx0 + trace_w, ya, fill="#555555", dash=(2, 3))
            if flash:
                cv.create_text(tx0 + trace_w / 2, top + hb + int(28 * scale),
                               text=f"抬 {ev.lift:.2f} / 需 {ev.need:.2f}", fill="#ffd400", font=small)

    ticks = [0]

    def tick():
        if stop_req.is_set() or (minutes and reader.elapsed >= minutes * 60):
            root.quit()
            return
        draw()
        ticks[0] += 1
        if ticks[0] % 60 == 0:  # osu! 可能搶走置頂，定期再設一次
            root.attributes("-topmost", True)
            root.lift()
        root.after(16, tick)

    reader.start()
    root.after(16, tick)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, old_handler)
        reader.stop.set()
        reader.join(timeout=1.0)
        try:
            root.destroy()
        except Exception:  # noqa: BLE001
            pass
    lines = summarize([k.name for k in keys], reader.lives, reader.elapsed)
    hz = reader.samples / max(reader.elapsed, 1e-9)
    lines.insert(1, f"  （讀取頻率約 {hz:.0f} Hz）")
    if hz < 500:
        lines.append(f"  ⚠ 讀取頻率只有約 {hz:.0f} Hz，快速連打時可能漏看幾下。")
    return lines
