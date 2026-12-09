"""osu! standard 專用的判斷：滑條按住、RT 放開的安全範圍、要不要開 RT 不中斷。

連打（stream）只怕「漏」：手指抬不夠，RT 沒有放開，下一下就不會觸發。
滑條（slider）怕「斷」：按住時手指放鬆或晃動超過 RT 放開的量，就會被判定放開。
這兩件事對 RT 放開的要求剛好相反，所以要兩個都測，才找得到適合你的值。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .rt_model import Setting

ENTER_MM = 0.4  # 比休息時的深度再深這麼多，才算「按下去了」
EXIT_MM = 0.2  # 回到休息深度＋這個值以內，才算「放開了」（遲滯，避免在門檻附近來回）
BLIP_S = 0.04  # 短於這個的碰觸（放開後回彈、按下前擦到）不算按住的一部分
RELEASE_SPEED = 5.0  # mm/s：放開時深度下降比這個快，視為正常放開（不算晃動）


@dataclass
class HoldRegion:
    key: int
    i0: int  # 開始按下（深度超過 休息＋ENTER）
    i_settle_end: int  # 開始放開前的最後一點（之後是正常放開）
    i1: int  # 放開完成（深度回到 休息＋EXIT 以下）
    wobble: float  # 按住期間，從最深處往回彈的最大量（mm）
    slip: bool = False  # 按住中途掉回 休息＋ENTER 以下又壓下（等於放開過，任何設定都會斷）


@dataclass
class HoldStats:
    regions: list[HoldRegion]
    expected: int  # 時間表上的滑條數
    rest_level: np.ndarray  # 滑條之間手指停留的深度（每段的中位數）
    latency: float = 0.0  # 你按下的時間相對節拍器（含音訊延遲）

    @property
    def wobble(self) -> np.ndarray:
        """正常按住（不含中途滑掉）的晃動量。"""
        return np.array([r.wobble for r in self.regions if not r.slip])

    @property
    def slips(self) -> int:
        return sum(r.slip for r in self.regions)

    @property
    def usable(self) -> bool:
        return len(self.regions) >= max(3, 0.5 * self.expected) and len(self.wobble) >= 3


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """mask 為 True 的連續區段 [a, b)。"""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def find_hold(t: np.ndarray, d: np.ndarray, s: float, e: float, latency: float, beat: float,
              rest: float = 0.0, key: int = 0) -> HoldRegion | None:
    """找出時間表上第 (s, e) 個滑條的實際按住區間，量出按住期間的晃動量。"""
    enter, leave = rest + ENTER_MM, rest + EXIT_MM
    lo, hi = np.searchsorted(t, [s + latency - 0.4 * beat, e + latency + 0.4 * beat])
    runs = [(a + lo, b + lo) for a, b in _runs(d[lo:hi] >= leave)
            if t[b + lo - 1] - t[a + lo] >= BLIP_S and d[a + lo:b + lo].max() >= enter]
    if not runs:
        return None
    a, b = runs[0][0], runs[-1][1]
    i0 = a + int(np.argmax(d[a:b] >= enter))
    # 正常放開：從最後往前，深度還在快速下降的部分都算放開動作
    dt = float(np.median(np.diff(t[lo:hi]))) if hi - lo > 1 else 0.001
    w = max(1, int(round(0.01 / max(dt, 1e-4))))
    r = b - 1
    while r - w > i0 and d[r - w] - d[r] >= RELEASE_SPEED * (t[r] - t[r - w]):
        r -= 1
    e_idx = max(r, i0)
    # 按住途中掉回「按下」門檻以下又壓回去：等於放開過一次，不是晃動
    slip = bool(np.any(d[i0:e_idx + 1] < enter))
    seg = d[i0:e_idx + 1]
    wobble = float(np.max(np.maximum.accumulate(seg) - seg)) if len(seg) else 0.0
    return HoldRegion(key, i0, e_idx, b, wobble, slip)


def find_holds(t, d, t0, t1, beat, key=0, rest: float = 0.0) -> list[HoldRegion]:
    """沒有時間表時（測試用）：在 [t0, t1) 之間把每段按下都當成一個滑條。"""
    lo, hi = np.searchsorted(t, [t0, t1])
    out = []
    for a, b in _runs(d[lo:hi] >= rest + EXIT_MM):
        ta, tb = t[a + lo], t[b + lo - 1]
        if tb - ta >= 0.5 * beat:
            r = find_hold(t, d, ta + 0.4 * beat, tb - 0.4 * beat, 0.0, beat, rest, key)
            if r is not None:
                out.append(r)
    return out


def _gaps(holds_meta, key: int, beat: float):
    """兩顆鍵都不該按的時段（滑條之間的休息，前後各留一點空間）。

    不只排除這顆鍵自己的滑條：使用者可能把兩顆鍵用反。"""
    mine = sorted((s, e) for s, e, _ in holds_meta)
    start = holds_meta[0][0] - beat
    for s, e in mine:
        yield start, s - 0.15 * beat
        start = e + 0.6 * beat
    yield start, holds_meta[-1][1] + 0.5


def hold_stats(t, depth, holds_meta, beat: float) -> HoldStats | None:
    if not holds_meta:
        return None
    # 1. 每顆鍵休息時停在哪
    rest_k, rest_levels = [], []
    for k in range(2):
        vals = []
        for g0, g1 in _gaps(holds_meta, k, beat):
            a, b = np.searchsorted(t, [g0, g1])
            if b - a > 10:
                m = float(np.median(depth[a:b, k]))
                vals.append(m)
                rest_levels.append(m)
        rest_k.append(float(np.median(vals)) if vals else 0.0)
    # 2. 你按下的時間相對節拍器的延遲
    lats = []
    for s, e, k in holds_meta:
        a, b = np.searchsorted(t, [s - 0.3 * beat, s + 0.6 * beat])
        onsets = [np.flatnonzero(depth[a:b, kk] >= rest_k[kk] + ENTER_MM) for kk in (k, 1 - k)]
        hit = next((h for h in onsets if len(h)), None)  # 先看排定的鍵，沒有就看另一顆
        if hit is not None:
            lats.append(t[a + hit[0]] - s)
    lat = float(np.clip(np.median(lats), -0.15, 0.3)) if lats else 0.0
    # 3. 逐一對照時間表找出每個滑條
    regions = []
    for s, e, k in holds_meta:
        # 先找排定的鍵；如果你用了另一顆（例如第一個滑條用錯鍵，之後就一路相反），改看另一顆
        r = find_hold(t, depth[:, k], s, e, lat, beat, rest_k[k], k)
        if r is None:
            r = find_hold(t, depth[:, 1 - k], s, e, lat, beat, rest_k[1 - k], 1 - k)
        if r is not None:
            regions.append(r)
    regions.sort(key=lambda r: r.i0)
    return HoldStats(regions, len(holds_meta), np.array(rest_levels), lat)


@dataclass
class HoldResult:
    breaks: int  # 按住中被判定放開（滑條會斷）
    start_misses: int  # 按下去卻沒有觸發
    extras: int  # 休息時多觸發


def evaluate_holds(t, presses: list[np.ndarray], releases: list[np.ndarray],
                   stats: HoldStats, t0: float, t1: float) -> HoldResult:
    """presses / releases：兩顆鍵在某一組設定下模擬出的按下、放開時間。"""
    breaks = misses = extras = 0
    for k in range(2):
        pr, rl = presses[k], releases[k]
        regs = [r for r in stats.regions if r.key == k]
        used = np.zeros(len(pr), bool)
        for r in regs:
            a, e, b = t[r.i0], t[r.i_settle_end], t[r.i1 - 1]
            # 按下：從開始按到開始放開之間要有觸發
            inside = np.flatnonzero((pr >= a - 0.01) & (pr <= e))
            if not len(inside):
                misses += 1
                used |= (pr >= a - 0.01) & (pr <= b + 0.03)
                continue
            first = pr[inside[0]]
            # 觸發之後、開始放開之前，不能有放開
            if np.any((rl > first) & (rl < e - 0.002)):
                breaks += 1
            used |= (pr >= a - 0.01) & (pr <= b + 0.03)
        in_sec = (pr >= t0) & (pr < t1)
        extras += int(np.sum(in_sec & ~used))
    return HoldResult(breaks, misses, extras)


# ---------- osu! standard 評分 ----------

EXTRA_WEIGHT = 0.5  # 多按一下的代價：可能提早打到下一個音符，但通常不會斷 combo


def standard_score(stream_misses, stream_extras, hold: HoldResult | None, n_notes: float,
                   jitter_ms: float) -> float:
    """越低越好。主要看會斷 combo 的事件（漏打、滑條斷），其次是多按，抖動只當作微調。"""
    breaks = stream_misses + (hold.breaks + hold.start_misses if hold else 0)
    extras = stream_extras + (hold.extras if hold else 0)
    j = jitter_ms if jitter_ms == jitter_ms else 50.0
    return 100.0 * (breaks + EXTRA_WEIGHT * extras) / max(n_notes, 1) + 0.05 * j


@dataclass
class Bounds:
    lo: float | None  # RT 放開下限：按住晃動（95%）
    hi: float | None  # RT 放開上限：連打最小抬起量（5%）

    @property
    def fits(self) -> bool | None:
        if self.lo is None or self.hi is None:
            return None
        return self.lo < self.hi


def release_bounds(hold: HoldStats | None, stream_lifts: np.ndarray) -> Bounds:
    lo = float(np.percentile(hold.wobble, 95)) if hold and hold.usable else None
    hi = float(np.percentile(stream_lifts, 5)) if len(stream_lifts) >= 10 else None
    return Bounds(lo, hi)


def fmt_setting(s: Setting) -> str:
    return (f"觸發 {s.actuation:.2f}mm / RT 按下 {s.rt_press:.2f} / RT 放開 {s.rt_release:.2f}"
            f" / RT 不中斷 {'開' if s.continuous else '關'}")


@dataclass
class Outcome:
    """某組設定在 osu! standard 下的結果。"""
    setting: Setting
    stream_misses: int
    stream_extras: int
    hold: HoldResult | None
    jitter_ms: float
    score: float

    @property
    def breaks(self) -> int:
        return self.stream_misses + (self.hold.breaks + self.hold.start_misses if self.hold else 0)

    @property
    def extras(self) -> int:
        return self.stream_extras + (self.hold.extras if self.hold else 0)

    def summary(self) -> str:
        h = (f"滑條斷 {self.hold.breaks}、滑條沒按到 {self.hold.start_misses}、"
             if self.hold else "")
        return f"連打漏 {self.stream_misses}、{h}多按 {self.extras}"


def crt_verdict(best_on: Outcome | None, best_off: Outcome | None, n_notes: float,
                shallow_frac: float | None) -> tuple[str, list[str]]:
    """回傳（結論, 理由）。結論是「開」「不用開」「都可以」。"""
    if best_on is None or best_off is None:
        return "都可以", ["這次只模擬了其中一種，無法比較。"]
    cost = lambda o: o.breaks + EXTRA_WEIGHT * o.extras  # noqa: E731
    diff = cost(best_off) - cost(best_on)
    margin = max(2.0, 0.01 * n_notes)
    why = [f"開：{best_on.summary()}（{fmt_setting(best_on.setting)}）",
           f"關：{best_off.summary()}（{fmt_setting(best_off.setting)}）"]
    hb = lambda o: o.hold.breaks + o.hold.start_misses if o.hold else 0  # noqa: E731

    def reasons(better: Outcome, worse: Outcome, mode_on: bool) -> list[str]:
        r = []
        if worse.stream_misses > better.stream_misses:
            r.append(f"{'開啟' if mode_on else '關閉'}時連打少漏 {worse.stream_misses - better.stream_misses} 下。")
        if hb(worse) > hb(better):
            if mode_on:
                r.append(f"關閉時，按住滑條的手指只要回到觸發點（{worse.setting.actuation:.2f}mm）以上就會被放開；"
                         "開啟後只要不回彈超過 RT 放開的量就能一直按住。")
            else:
                r.append(f"關閉時滑條少斷 {hb(worse) - hb(better)} 次。")
        if worse.extras > better.extras:
            if mode_on:
                r.append("關閉時，手指經過觸發點附近的抖動會重複觸發（多按），開啟比較乾淨。")
            else:
                r.append("開啟後，手指休息或輕放在鍵上時的小晃動會被當成按下（多按），關閉比較乾淨。")
        return r

    if diff >= margin:
        why += reasons(best_on, best_off, True)
        if shallow_frac is not None and shallow_frac >= 0.05 and best_off.stream_misses > best_on.stream_misses:
            why.append(f"你有 {shallow_frac:.0%} 的連打下壓沒有壓過觸發點（{best_off.setting.actuation:.2f}mm），"
                       "關閉時手指一抬過觸發點就要重新壓過它；開啟後只看手指相對移動，淺壓也能觸發。")
        return "開", why
    if diff <= -margin:
        why += reasons(best_off, best_on, False)
        return "不用開", why
    why.append("兩者差距很小，維持你習慣的就好。如果你想把觸發點設深一點來防誤觸，開啟比較不會漏。")
    return "都可以", why
