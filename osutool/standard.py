"""osu! standard 專用的判斷：滑條按住、RT 放開的安全範圍、要不要開 RT 不中斷。

連打（stream）只怕「漏」：手指抬不夠，RT 沒有放開，下一下就不會觸發。
滑條（slider）怕「斷」：按住時手指放鬆或晃動超過 RT 放開的量，就會被判定放開。
這兩件事對 RT 放開的要求剛好相反，所以要兩個都測，才找得到適合你的值。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .rt_model import Setting

HOLD_THRESHOLD_MM = 0.4  # 深度超過這個值視為「正在按住」
RELEASE_TAIL_S = 0.05  # 按住結束時，最後這段下降視為正常放開，不算晃動
MERGE_GAP_BEATS = 0.25  # 按住中短暫掉到門檻以下（大幅晃動）仍視為同一次按住


@dataclass
class HoldRegion:
    key: int
    i0: int  # 開始按下（深度超過門檻）
    i_settle_end: int  # 開始放開前的最後一點（之後是正常放開）
    i1: int  # 放開完成（深度回到門檻以下）
    wobble: float  # 按住期間，從最深處往回彈的最大量（mm）


@dataclass
class HoldStats:
    regions: list[HoldRegion]
    expected: int  # 時間表上的滑條數
    rest_level: np.ndarray  # 滑條之間手指停留的深度（每段的中位數）

    @property
    def wobble(self) -> np.ndarray:
        return np.array([r.wobble for r in self.regions])


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """mask 為 True 的連續區段 [a, b)。"""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def find_holds(t: np.ndarray, d: np.ndarray, t0: float, t1: float, beat: float,
               key: int = 0, thr: float = HOLD_THRESHOLD_MM) -> list[HoldRegion]:
    """在 [t0, t1) 之間找出這顆鍵的每一次按住，並量出按住期間的晃動量。"""
    lo, hi = np.searchsorted(t, [t0, t1])
    runs = [(a + lo, b + lo) for a, b in _runs(d[lo:hi] >= thr)]
    merged: list[list[int]] = []
    for a, b in runs:
        if merged and t[a] - t[merged[-1][1] - 1] < MERGE_GAP_BEATS * beat:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        if t[b - 1] - t[a] < 0.5 * beat:  # 太短：不是按住（例如誤觸）
            continue
        # 正常放開：從最後往前找到開始下降的地方（最多排除 RELEASE_TAIL_S）
        j = best = b - 1
        while j > a:
            if d[j] > d[best]:
                best = j
            elif d[best] - d[j] > 0.05:
                break
            j -= 1
        tail_start = int(np.searchsorted(t, t[b - 1] - RELEASE_TAIL_S))
        e = max(best, tail_start, a)
        seg = d[a:e + 1]
        wobble = float(np.max(np.maximum.accumulate(seg) - seg)) if len(seg) else 0.0
        out.append(HoldRegion(key, a, e, b, wobble))
    return out


def hold_stats(t, depth, holds_meta, beat: float) -> HoldStats | None:
    if not holds_meta:
        return None
    t0 = holds_meta[0][0] - beat
    t1 = holds_meta[-1][1] + 0.5
    regions, rest = [], []
    for k in range(2):
        rs = find_holds(t, depth[:, k], t0, t1, beat, k)
        regions += rs
        for r0, r1 in zip(rs[:-1], rs[1:]):
            a = int(np.searchsorted(t, t[r0.i1 - 1] + 0.05))
            b = int(np.searchsorted(t, t[r1.i0] - 0.05))
            if b - a > 10:
                rest.append(float(np.median(depth[a:b, k])))
    regions.sort(key=lambda r: r.i0)
    return HoldStats(regions, len(holds_meta), np.array(rest))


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
    lo = float(np.percentile(hold.wobble, 95)) if hold and len(hold.regions) >= 3 else None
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
    if diff >= margin:
        if hb(best_off) > hb(best_on):
            why.append(f"關閉時，按住滑條的手指只要回到觸發點（{best_off.setting.actuation:.2f}mm）以上就會被放開；"
                       "你按住時壓得不夠深或會放鬆，開啟後只要不回彈超過 RT 放開的量就能一直按住。")
        if shallow_frac is not None and shallow_frac >= 0.05:
            why.append(f"你有 {shallow_frac:.0%} 的連打下壓沒有壓過關閉時建議的觸發點"
                       f"（{best_off.setting.actuation:.2f}mm），關閉時手指一抬過觸發點就要重新壓過它；"
                       "開啟後只看手指相對移動，淺壓也能觸發。")
        elif hb(best_off) <= hb(best_on):
            why.append("開啟後漏打或滑條斷的次數明顯較少。")
        return "開", why
    if diff <= -margin:
        if best_on.extras > best_off.extras:
            why.append("開啟後手指休息或輕放在鍵上時的小晃動會被當成按下（多按），關閉比較乾淨。")
        else:
            why.append("關閉時漏打或滑條斷的次數明顯較少。")
        return "不用開", why
    why.append("兩者差距很小，維持你習慣的就好。如果你想把觸發點設深一點來防誤觸，開啟比較不會漏。")
    return "都可以", why
