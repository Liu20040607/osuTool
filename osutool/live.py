"""即時版的 RT 模型：一次餵一個深度值，行為和 rt_model.simulate 完全相同。

另外偵測「沒放開的抬起」：按住狀態下手指往上抬、但沒抬到 RT 放開的量就又壓下去。
連打時這一下會漏打；顯示抬了多少、還差多少，就知道 RT 放開要設多少。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .rt_model import Setting

MIN_LIFT_MM = 0.1  # 小於這個的抬起視為雜訊
MIN_REPUSH_MM = 0.1  # 抬起後至少再壓下這麼多才算「又壓下去」


@dataclass
class ShortLift:
    t: float
    lift: float  # 抬了多少 mm
    need: float  # 需要多少才會放開（RT 放開）


@dataclass
class LiveKey:
    setting: Setting
    top_deadzone: float = 0.1
    pressed: bool = False
    armed: bool = False
    ext: float = 0.0
    presses: int = 0
    releases: int = 0
    short_lifts: list[ShortLift] = field(default_factory=list)
    _deep: float = 0.0
    _low: float = 0.0

    def feed(self, t: float, d: float) -> tuple[bool, bool, ShortLift | None]:
        """回傳 (這一刻按下, 這一刻放開, 沒放開的抬起事件)。"""
        s = self.setting
        A, P, R = s.actuation, s.rt_press, s.rt_release
        reset = d <= self.top_deadzone if s.continuous else d < A
        released = False
        if reset:
            released = self.pressed
            self.pressed = self.armed = False
        first = (not reset) and (not self.armed) and d >= A
        rt = (not reset) and self.armed
        rel = re_press = False
        if rt and self.pressed:
            self.ext = max(self.ext, d)
            rel = d <= self.ext - R + 1e-9
        elif rt:
            self.ext = min(self.ext, d)
            re_press = d >= self.ext + P - 1e-9
        press = first or re_press
        was_pressed = self.pressed
        self.pressed = (self.pressed or press) and not rel
        self.armed = self.armed or first
        if press or rel:
            self.ext = d
        released = released or rel
        if press:
            self.presses += 1
        if released:
            self.releases += 1

        # 沒放開的抬起：按住中，往上抬 >= MIN_LIFT 但沒放開，接著又往下壓
        ev = None
        if press or not self.pressed:
            self._deep = self._low = d
        elif was_pressed:
            self._low = min(self._low, d)
            lift = self._deep - self._low
            if lift >= MIN_LIFT_MM and d - self._low >= MIN_REPUSH_MM - 1e-9:
                # 抬起量以 RT 的基準（按下後最深處）計算；CRT 關時回到觸發點以上也會放開
                need = R if s.continuous else min(R, self.ext - A)
                ev = ShortLift(t, max(self.ext - self._low, lift), need)
                self.short_lifts.append(ev)
                self._deep = self._low = d
            elif d >= self._deep:
                self._deep = self._low = d
        return press, released, ev

    @property
    def release_line(self) -> float | None:
        """按住中：深度要回到這裡以上才會放開。"""
        if not self.pressed:
            return None
        s = self.setting
        floor = self.top_deadzone if s.continuous else s.actuation
        return max(self.ext - s.rt_release, floor)

    @property
    def press_line(self) -> float:
        """放開中：深度要壓到這裡才會觸發。"""
        if self.armed and not self.pressed:
            return self.ext + self.setting.rt_press
        return self.setting.actuation


def summarize(keys_names, lives: list[LiveKey], seconds: float) -> list[str]:
    import numpy as np
    out = [f"=== 即時測試結果（{seconds / 60:.1f} 分鐘）==="]
    for name, lk in zip(keys_names, lives):
        lifts = np.array([e.lift for e in lk.short_lifts])
        line = f"  {name}：按下 {lk.presses} 次，沒放開的抬起 {len(lifts)} 次"
        if len(lifts):
            line += (f"（抬起量中位數 {np.median(lifts):.2f}mm，"
                     f"最大 {lifts.max():.2f}mm，RT 放開設定 {lk.setting.rt_release:.2f}mm）")
        out.append(line)
    allf = np.array([e.lift for lk in lives for e in lk.short_lifts])
    need = np.array([e.need for lk in lives for e in lk.short_lifts])
    total = sum(lk.presses for lk in lives)
    if total == 0:
        out.append("  ⚠ 完全沒有偵測到按下：確認 --keys 是你打的鍵，或先用 probe 檢查 SDK 有沒有讀到深度。")
        return out
    if not len(allf):
        out.append("  沒有出現「抬了但沒放開」的情況，RT 放開對你的連打來說夠小。")
        return out
    s = lives[0].setting
    strokes = total + len(allf)
    close = allf[allf >= 0.7 * need]
    out.append(f"  {len(allf) / strokes:.1%} 的下壓（約每 {max(1, round(strokes / len(allf)))} 下一次）"
               "抬了但沒放開（連打時那一下會漏）。")
    if len(close) >= 0.5 * len(allf):
        sug = max(0.05, float(np.percentile(allf, 25)))
        out.append(f"  大部分只差一點（≥ {0.7 * s.rt_release:.2f}mm）：RT 放開可以試著改小到約 {sug:.2f}mm，"
                   "改了之後留意滑條會不會比較容易斷（可用 record 的滑條測試確認）。")
    else:
        out.append("  很多次抬得比 RT 放開小很多：比較像是那一下根本沒抬起來（手指節奏或疲勞），"
                   "改參數幫助有限，練習抬高會比較有效。")
    out.append("  注意：按住滑條時的小晃動也可能被算進去（滑條不需要放開），請以連打段落的感受為主。")
    return out
