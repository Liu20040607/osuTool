"""分析錄製檔：模擬各種設定、評分、產生文字報告。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .recording import Recording
from .rt_model import Setting, SettingGrid, simulate, simulate_events
from .session import hold_schedule, stream_window
from .standard import (EXTRA_WEIGHT, Outcome, crt_verdict, evaluate_holds, fmt_setting, hold_stats,
                       release_bounds, standard_score)

# 每 1% 的漏打/多打，視為增加多少 ms 的間隔抖動（評分用）
ERROR_WEIGHT = 3.0


@dataclass
class Metrics:
    presses: int
    expected: float
    misses: int
    extras: int
    jitter_ms: float  # 正常間隔的標準差
    alt_breaks: int  # 連續兩下同一鍵
    per_key_misses: tuple[int, int]
    per_key_extras: tuple[int, int]
    ur: float  # 相對節拍器，10 × 標準差
    offset_ms: float  # 相對節拍器的平均偏移（含音訊延遲）

    @property
    def error_pct(self) -> float:
        return 100.0 * (self.misses + self.extras) / max(self.expected, 1)

    @property
    def score(self) -> float:
        return self.jitter_ms + ERROR_WEIGHT * self.error_pct


def evaluate(tv: np.ndarray, tb: np.ndarray, w0: float, w1: float, T: float,
             beat0: float) -> Metrics:
    keys_t = [tv[(tv >= w0) & (tv < w1)], tb[(tb >= w0) & (tb < w1)]]
    times = np.concatenate(keys_t)
    labels = np.concatenate([np.zeros(len(keys_t[0])), np.ones(len(keys_t[1]))])
    order = np.argsort(times, kind="stable")
    times, labels = times[order], labels[order]
    expected = (w1 - w0) / T

    if len(times) < 3:
        return Metrics(len(times), expected, int(expected), 0, float("nan"), 0,
                       (0, 0), (0, 0), float("nan"), float("nan"))

    iv = np.diff(times)
    extras = int(np.sum(iv < 0.5 * T))
    big = iv >= 1.5 * T
    misses = int(np.sum(np.round(iv[big] / T) - 1))
    normal = ~big & (iv >= 0.5 * T)
    jitter = float(np.std(iv[normal]) * 1000) if normal.sum() > 2 else float("nan")
    alt_breaks = int(np.sum((labels[1:] == labels[:-1]) & normal))

    pk_m, pk_e = [], []
    for kt in keys_t:
        if len(kt) < 2:
            pk_m.append(int(expected / 2))
            pk_e.append(0)
            continue
        ik = np.diff(kt)
        pk_e.append(int(np.sum(ik < T)))
        pk_m.append(int(np.sum(np.maximum(0, np.round(ik / (2 * T)) - 1))))

    # 相對節拍器的誤差（音訊延遲是常數，先扣掉中位數）
    e = np.mod(times - beat0 + T / 2, T) - T / 2
    off = float(np.median(e))
    e = np.mod(e - off + T / 2, T) - T / 2
    ur = float(np.std(e) * 1000 * 10)

    return Metrics(len(times), expected, misses, extras, jitter, alt_breaks,
                   tuple(pk_m), tuple(pk_e), ur, off * 1000)


# ---------- 原始曲線分析 ----------

def turning_points(d: np.ndarray, h: float = 0.08):
    """找出按壓曲線的最深點與最淺點（遲滯 h mm，避免雜訊）。回傳 (peaks, valleys) 索引。"""
    peaks, valleys = [], []
    going_down = True  # 深度增加中
    ext_i = 0
    for i in range(1, len(d)):
        if going_down:
            if d[i] > d[ext_i]:
                ext_i = i
            elif d[ext_i] - d[i] >= h:
                peaks.append(ext_i)
                going_down = False
                ext_i = i
        else:
            if d[i] < d[ext_i]:
                ext_i = i
            elif d[i] - d[ext_i] >= h:
                valleys.append(ext_i)
                going_down = True
                ext_i = i
    return np.array(peaks, int), np.array(valleys, int)


@dataclass
class StrokeStats:
    bottom: np.ndarray  # 每下壓到的最深 mm
    top: np.ndarray  # 每下抬到的最淺 mm
    lift: np.ndarray  # 每次抬起的量 mm（最深 → 下一個最淺）
    push: np.ndarray  # 每次下壓的量 mm（最淺 → 下一個最深）


def stroke_stats(t, d, w0, w1) -> StrokeStats:
    pk, vl = turning_points(d)
    pk = pk[(t[pk] >= w0) & (t[pk] < w1)] if len(pk) else pk
    vl = vl[(t[vl] >= w0) & (t[vl] < w1)] if len(vl) else vl
    lift, push = [], []
    for p in pk:
        nxt = vl[vl > p]
        if len(nxt):
            lift.append(d[p] - d[nxt[0]])
    for v in vl:
        nxt = pk[pk > v]
        if len(nxt):
            push.append(d[nxt[0]] - d[v])
    return StrokeStats(d[pk], d[vl], np.array(lift), np.array(push))


# ---------- 與實際按鍵狀態比對（驗證模型） ----------

@dataclass
class Validation:
    continuous: bool
    match_pct: float
    median_dt_ms: float
    real_presses: int
    sim_presses: int
    measured_actuation: float
    measured_press: float
    measured_release: float


def validate(t, depth, digital, setting: Setting, w0, w1, tol=0.015) -> Validation:
    real_all, sim_all = [], []
    meas_a, meas_p, meas_r = [], [], []
    for k in range(2):
        dk, d = digital[:, k], depth[:, k]
        rise = np.flatnonzero(~dk[:-1] & dk[1:]) + 1
        fall = np.flatnonzero(dk[:-1] & ~dk[1:]) + 1
        real = t[rise]
        sim = simulate(t, d, [setting])[0]
        inw = lambda x: x[(x >= w0) & (x < w1)]  # noqa: E731
        real_all.append(inw(real))
        sim_all.append(inw(sim))
        # 從實際狀態反推韌體的觸發點 / RT 量（只看分析區間內，避開 SDK 沒資料的部分）
        for r in rise[(t[rise] >= w0) & (t[rise] < w1)]:
            prev = fall[fall < r]
            lo = int(prev[-1]) if len(prev) else 0
            mn = d[lo:r + 1].min()
            if mn < setting.actuation * 0.6:
                meas_a.append(d[r])
            else:
                meas_p.append(d[r] - mn)
        for f in fall[(t[fall] >= w0) & (t[fall] < w1)]:
            prev = rise[rise < f]
            if not len(prev):
                continue
            seg = d[prev[-1]:f + 1]
            if d[f] >= setting.actuation:
                meas_r.append(seg.max() - d[f])

    matched, dts = 0, []
    for real, sim in zip(real_all, sim_all):
        if not len(real) or not len(sim):
            continue
        j = np.clip(np.searchsorted(sim, real), 1, len(sim) - 1)
        near = np.where(np.abs(sim[j - 1] - real) < np.abs(sim[j] - real), sim[j - 1], sim[j])
        dt = near - real
        ok = np.abs(dt) <= tol
        matched += int(ok.sum())
        dts.extend(dt[ok])
    n_real = sum(len(x) for x in real_all)
    n_sim = sum(len(x) for x in sim_all)
    med = lambda x: float(np.median(x)) if len(x) else float("nan")  # noqa: E731
    return Validation(setting.continuous, 100 * matched / max(n_real, n_sim, 1),
                      med(np.array(dts)) * 1000, n_real, n_sim,
                      med(meas_a), med(meas_p), med(meas_r))


# ---------- 主流程 ----------

@dataclass
class GridResult:
    settings: list[Setting]
    metrics: list[Metrics]
    robust: np.ndarray  # 與相鄰設定平均後的分數（越低越好）


def neighbor_mean(score: np.ndarray, shape) -> np.ndarray:
    """和相鄰設定平均。邊緣用自己的值補（不然邊緣的格子少了一邊的鄰居，會被平均得比較好看）。"""
    g = score.reshape(shape)
    acc = np.zeros_like(g)
    cnt = np.zeros_like(g)
    padded = np.pad(g, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="edge")
    _, na, np_, nr = shape
    for da in range(3):
        for dp in range(3):
            for dr in range(3):
                s = padded[:, da:da + na, dp:dp + np_, dr:dr + nr]
                ok = ~np.isnan(s)
                acc += np.where(ok, s, 0)
                cnt += ok
    return (acc / np.maximum(cnt, 1)).ravel()


# ---------- 訊號檢查（SDK 有沒有真的讀到深度） ----------

@dataclass
class SignalCheck:
    keys: list[str]
    dead: list[np.ndarray]  # 每鍵：實際有按下、但類比深度幾乎是 0 的時間
    live: int  # 類比深度正常的實際按下次數
    dead_until: float | None  # 開頭一段 SDK 沒資料時，第一個正常按下的時間
    all_dead: bool  # 有實際按鍵，但類比深度從頭到尾都沒資料
    no_digital: list[str]  # 有類比深度、但沒有記錄到實際按鍵狀態的鍵
    sdk_errors: int
    sdk_last_error: str | None

    @property
    def n_dead(self) -> int:
        return int(sum(len(d) for d in self.dead))

    def warnings(self) -> list[str]:
        w = []
        if self.all_dead:
            w.append("⚠ 鍵盤有送出按鍵，但 SDK 讀到的深度從頭到尾都是 0：SDK 沒有拿到這把鍵盤的類比資料。"
                     "請先用 probe 確認數值會動，再重新錄製。")
            return w
        if self.dead_until is not None:
            lead = sum(int(np.sum(d < self.dead_until)) for d in self.dead)
            w.append(f"⚠ 開頭 {self.dead_until:.1f} 秒 SDK 沒有回傳深度（這段有 {lead} 下實際按鍵，"
                     "深度卻是 0），分析時會跳過這段。")
        mid = self.n_dead - (sum(int(np.sum(d < self.dead_until)) for d in self.dead)
                             if self.dead_until is not None else 0)
        if mid > 0:
            w.append(f"⚠ 錄製中途有 {mid} 下實際按鍵讀不到深度（SDK 短暫斷線），"
                     "分析時只使用最長一段資料完整的部分。")
        if self.sdk_errors:
            w.append(f"⚠ 錄製中 SDK 回傳 {self.sdk_errors} 次錯誤碼"
                     f"（{self.sdk_last_error or '未知'}），連線可能不穩。")
        if self.no_digital:
            w.append(f"注意：沒有記錄到 {'/'.join(self.no_digital)} 的實際按鍵狀態"
                     "（可能是 Wootility 改過按鍵配置），會跳過模型驗證。")
        return w


def signal_check(rec: Recording, win: float = 0.015, thresh: float = 0.01) -> SignalCheck:
    """找出「實際按鍵有按下，但 SDK 深度幾乎是 0」的地方。

    每次實際按下前後 win 秒內，原始深度最大值低於 thresh（0~1），就視為 SDK 沒有資料。
    """
    t = rec.t
    dead, live_t = [], []
    dig_ok = [rec.digital is not None and bool(rec.digital[:, k].any()) for k in range(2)]
    has_dig = any(dig_ok)
    for k in range(2):
        if not dig_ok[k]:
            dead.append(np.array([]))
            continue
        dk = rec.digital[:, k]
        rise = np.flatnonzero(~dk[:-1] & dk[1:]) + 1
        if dk[0]:
            rise = np.concatenate([[0], rise])
        lo = np.searchsorted(t, t[rise] - win, side="left")
        hi = np.searchsorted(t, t[rise] + win, side="right")
        # 每段的最大值：用累積最大值不行（非單調），逐段取
        mx = np.array([rec.raw[a:max(b, a + 1), k].max() for a, b in zip(lo, hi)])
        is_dead = mx < thresh if len(mx) else np.zeros(0, bool)
        dead.append(t[rise][is_dead])
        live_t.append(t[rise][~is_dead])
    live = np.sort(np.concatenate(live_t)) if live_t else np.array([])
    n_dead = sum(len(d) for d in dead)
    all_dead = has_dig and n_dead > 0 and len(live) == 0
    dead_until = None
    if n_dead and len(live):
        first_live = float(live[0])
        if any(len(d) and d[0] < first_live for d in dead):
            dead_until = first_live
    missing = [rec.key_names[k] for k in range(2)
               if not dig_ok[k] and bool(np.any(rec.raw[:, k] > thresh))]
    return SignalCheck(rec.key_names, dead, int(len(live)), dead_until, all_dead, missing,
                       int(rec.meta.get("sdk_errors") or 0), rec.meta.get("sdk_last_error"))


def live_window(chk: SignalCheck, w0: float, w1: float, pad: float = 0.5):
    """分析區間內如果有 SDK 沒資料的按鍵，切開後取最長一段完整的區間。"""
    d = np.sort(np.concatenate(chk.dead)) if chk.n_dead else np.array([])
    d = d[(d > w0 - pad) & (d < w1 + pad)]
    if not len(d):
        return w0, w1
    starts = np.concatenate([[w0], d + pad])
    ends = np.concatenate([d - pad, [w1]])
    j = int(np.argmax(ends - starts))
    return float(starts[j]), float(ends[j])


def active_window(rec: Recording, ref_v, ref_b):
    """連打段的分析區間：第一下之後 1 秒到最後一下之前 0.3 秒（不含滑條測試）。"""
    beat0 = rec.meta.get("beat0", 0.0)
    allp = np.sort(np.concatenate([ref_v, ref_b]))
    allp = allp[allp >= beat0 - 0.5]
    sw = stream_window(rec.meta)
    if sw is not None:
        allp = allp[allp < sw[1] + 0.3]
    if len(allp) < 10:
        raise SystemExit("錄製檔裡幾乎沒有按鍵觸發，無法分析。")
    return max(beat0, allp[0]) + 1.0, allp[-1] - 0.3


def fmt_range(x, unit="mm"):
    if not len(x):
        return "—"
    p5, p50, p95 = np.percentile(x, [5, 50, 95])
    return f"中位數 {p50:.2f}{unit}（5%: {p5:.2f} / 95%: {p95:.2f}）"


def analyze(rec: Recording, current: Setting | None, crt_mode: str = "auto",
            mm_per_unit: float | None = None, grid: SettingGrid | None = None,
            top: int = 10) -> str:
    grid = grid or SettingGrid.default()
    t = rec.t
    depth = rec.depth_mm(mm_per_unit)
    T = 60 / rec.bpm / 4
    beat0 = rec.meta.get("beat0", 0.0)
    names = rec.key_names
    out: list[str] = []
    p = out.append
    validated_crt = None  # 模型驗證時判定的 CRT 狀態

    dur = t[-1] - t[0]
    changes = np.sum(np.any(np.diff(rec.raw, axis=0) != 0, axis=1))
    p("=== osu! standard × Wooting 參數分析 ===")
    p(f"按鍵 {names[0]} / {names[1]}  BPM {rec.bpm:g}（1/4 理想間隔 {T * 1000:.1f}ms）  來源: {rec.meta.get('source')}  "
      f"取樣 {len(t) / dur:.0f} Hz  數值變化 {changes / dur:.0f} 次/秒")
    if changes / dur < 400:
        p("  注意：SDK 數值更新偏慢，觸發時間精度會下降。")

    # 參考事件（決定分析區間）：優先用實際按鍵狀態
    has_dig = rec.digital is not None and all(rec.digital[:, k].any() for k in range(2))
    if has_dig:
        ref = [t[np.flatnonzero(~rec.digital[:-1, k] & rec.digital[1:, k]) + 1] for k in range(2)]
    else:
        ref = simulate(t, depth[:, 0], [current or Setting(0.8, 0.2, 0.2, False)])
        ref += simulate(t, depth[:, 1], [current or Setting(0.8, 0.2, 0.2, False)])
    w0, w1 = active_window(rec, *ref)
    chk = signal_check(rec)
    if chk.all_dead:
        raise SystemExit("\n".join(chk.warnings()))
    if chk.dead_until is not None:
        w0 = max(w0, chk.dead_until + 1.0)
    w0, w1 = live_window(chk, w0, w1)
    if w1 - w0 < 3.0:
        raise SystemExit("\n".join(chk.warnings())
                         + "\n扣掉 SDK 沒資料的部分後，可分析的時間不到 3 秒，請重新錄製。")
    for line in chk.warnings():
        p(line)
    p(f"分析區間 {w0:.1f}s ~ {w1:.1f}s（{w1 - w0:.1f} 秒，預期約 {(w1 - w0) / T:.0f} 下）\n")
    head_n = len(out)
    match_pct = None

    # 驗證模型
    if current and has_dig:
        modes = {"auto": (False, True), "off": (False,), "on": (True,)}[crt_mode]
        vals = [validate(t, depth, rec.digital, Setting(current.actuation, current.rt_press,
                                                        current.rt_release, c), w0, w1)
                for c in modes]
        best_v = max(vals, key=lambda v: v.match_pct)
        match_pct = best_v.match_pct
        others = [v.match_pct for v in vals if v is not best_v]
        # 只有明顯比較吻合（≥90%，且比另一種高 2 個百分點以上）才算判斷出 CRT 開／關
        if best_v.match_pct >= 90 and all(best_v.match_pct - o >= 2.0 for o in others):
            validated_crt = best_v.continuous
            current = Setting(current.actuation, current.rt_press, current.rt_release,
                              best_v.continuous)
        elif crt_mode == "on":
            current = Setting(current.actuation, current.rt_press, current.rt_release, True)
        p("【模型驗證】用你目前的設定模擬，和鍵盤實際送出的按鍵比對")
        for v in vals:
            p(f"  假設 CRT{'開' if v.continuous else '關'}：吻合 {v.match_pct:.1f}%  "
              f"（實際 {v.real_presses} 下 / 模擬 {v.sim_presses} 下，時間差中位數 {v.median_dt_ms:+.1f}ms）")
        if len(vals) > 1 and validated_crt is None:
            p("  這次錄製無法分辨 RT 不中斷是開或關（兩種模擬差不多吻合），請用 --crt on/off 指定。")
        p(f"  實測觸發深度 {best_v.measured_actuation:.2f}mm（設定 {current.actuation:.2f}）  "
          f"RT 按下 {best_v.measured_press:.2f}mm（設定 {current.rt_press:.2f}）  "
          f"RT 放開 {best_v.measured_release:.2f}mm（設定 {current.rt_release:.2f}）")
        if best_v.match_pct < 90:
            p("  ⚠ 吻合度低於 90%，模擬結果不太可靠。可能是 mm 換算比例不對（試 --mm-per-unit），"
              "或 Wootility 的設定和 --current 不一致。")
        elif (best_v.measured_actuation > 0.05
              and abs(best_v.measured_actuation - current.actuation) > 0.15):
            ratio = current.actuation / best_v.measured_actuation
            p(f"  ⚠ 實測觸發深度和設定差很多，mm 換算比例可能要改成約 "
              f"--mm-per-unit {rec.meta.get('mm_per_unit', 4.0) * ratio:.2f}")
        p("")
    elif current and crt_mode == "on":
        current = Setting(current.actuation, current.rt_press, current.rt_release, True)

    # 手指動作
    p("【你的手指動作】")
    stats = [stroke_stats(t, depth[:, k], w0, w1) for k in range(2)]
    for k, s in enumerate(stats):
        p(f"  {names[k]} 鍵  連打壓到最深 {fmt_range(s.bottom)}")
        p(f"        連打抬起高度 {fmt_range(s.top)}")
        p(f"        連打每次抬起量 {fmt_range(s.lift)}")
    beat = 60 / rec.bpm
    holds_meta = hold_schedule(rec.meta)
    hs = hold_stats(t, depth, holds_meta, beat)
    if hs is not None:
        p(f"  滑條測試：偵測到 {len(hs.regions)} / {hs.expected} 個按住"
          f"（你按下的時間比節拍器 {hs.latency * 1000:+.0f}ms，含音訊延遲）")
        p(f"        按住時的晃動（從最深處往回彈）{fmt_range(hs.wobble)}")
        if len(hs.rest_level):
            p(f"        滑條之間手指停在 {fmt_range(hs.rest_level)}")
        if hs.slips:
            p(f"        其中 {hs.slips} 個按住中途手指幾乎完全放開又壓下（任何設定都會斷，不算進晃動）")
    p("")

    # 全部設定模擬（連打＋滑條）
    settings = grid.settings()
    sim = [simulate_events(t, depth[:, k], settings) for k in range(2)]
    pv, pb = sim[0][0], sim[1][0]
    rv, rb = sim[0][1], sim[1][1]
    metrics = [evaluate(a, b, w0, w1, T, beat0) for a, b in zip(pv, pb)]
    use_holds = hs is not None and hs.usable
    if use_holds:
        h0, h1 = holds_meta[0][0] - beat, holds_meta[-1][1] + 0.5
        hres = [evaluate_holds(t, [a, b], [c, d], hs, h0, h1)
                for a, b, c, d in zip(pv, pb, rv, rb)]
    else:
        hres = [None] * len(settings)
    n_notes = (w1 - w0) / T + (hs.expected if use_holds else 0)
    # 連打的分數和相鄰設定平均（避免挑到剛好運氣好的組合）；
    # 滑條斷不平均：RT 放開差 0.1mm 就可能從「全部斷」變成「都不斷」，平均會把這個邊界抹掉
    stream_score = np.array([standard_score(m.misses, m.extras, None, n_notes, m.jitter_ms)
                             for m in metrics])
    hold_term = np.array([standard_score(0, 0, h, n_notes, 0.0) for h in hres])
    raw = stream_score + hold_term
    robust = neighbor_mean(stream_score, grid.shape) + hold_term
    order = np.lexsort((raw, robust))

    def outcome(i) -> Outcome:
        m = metrics[i]
        return Outcome(settings[i], m.misses, m.extras, hres[i], m.jitter_ms, robust[i])

    def row(s, o: Outcome, rank=None):
        r = f"#{rank:<4}" if rank else "     "
        return f"  {r}{s.label():<44} {o.summary()}  抖動 {o.jitter_ms:5.1f}ms"

    p(f"【最適合 osu! standard 的 {top} 組設定】（已和相鄰設定平均，避免挑到剛好運氣好的組合）")
    p("   （排序：先看會斷 combo 的漏打、滑條斷，再看多按，最後看抖動）")
    groups: list[list[int]] = []
    seen: dict[tuple, int] = {}
    for i in order:
        s, o = settings[i], outcome(i)
        key = (s.continuous, s.rt_press, s.rt_release, o.breaks, o.extras,
               round(o.jitter_ms, 1), round(robust[i], 2))
        if key in seen:
            groups[seen[key]].append(i)
            continue
        seen[key] = len(groups)
        groups.append([i])
    for r, g in enumerate(groups[:top], 1):
        acts = sorted(settings[i].actuation for i in g)
        line = row(settings[g[0]], outcome(g[0]), r)
        if len(acts) > 1:
            line = line.replace(f"觸發 {settings[g[0]].actuation:.2f}",
                                f"觸發 {acts[0]:.1f}~{acts[-1]:.1f}", 1)
        p(line)

    cur_o = None
    if current:
        cv, cr = zip(*(simulate_events(t, depth[:, k], [current]) for k in range(2)))
        cv, cr = [x[0] for x in cv], [x[0] for x in cr]
        cur_m = evaluate(cv[0], cv[1], w0, w1, T, beat0)
        cur_h = evaluate_holds(t, cv, cr, hs, h0, h1) if use_holds else None
        cur_o = Outcome(current, cur_m.misses, cur_m.extras, cur_h, cur_m.jitter_ms,
                        standard_score(cur_m.misses, cur_m.extras, cur_h, n_notes, cur_m.jitter_ms))
        rank = None
        for r, i in enumerate(order, 1):
            s = settings[i]
            if (s.continuous == current.continuous and abs(s.actuation - current.actuation) < 1e-6
                    and abs(s.rt_press - current.rt_press) < 1e-6
                    and abs(s.rt_release - current.rt_release) < 1e-6):
                rank = r
                break
        p("\n【你目前的設定】")
        p(row(current, cur_o, rank) + ("" if rank else "  （不在搜尋範圍內）"))
        p(f"        每鍵連打漏 {names[0]} {cur_m.per_key_misses[0]} / {names[1]} {cur_m.per_key_misses[1]}，"
          f"多打 {names[0]} {cur_m.per_key_extras[0]} / {names[1]} {cur_m.per_key_extras[1]}，"
          f"同鍵連打 {cur_m.alt_breaks} 次，UR {cur_m.ur:.1f}，"
          f"平均偏移 {cur_m.offset_ms:+.1f}ms（含音訊延遲）")

    # 建議的設定：同一組結果裡，挑觸發點最接近目前設定的
    ref_a = current.actuation if current else 0.8
    best_of = {}
    for c in grid.continuous:
        idx = [i for i in order if settings[i].continuous == c]
        if idx:
            best_of[c] = idx[0]
    best_group = groups[0]
    if validated_crt is not None and len(best_of) == 2:
        # 開／關結果差不多時，優先推薦已用你的鍵盤驗證過的模式
        cost = lambda i: outcome(i).breaks + 0.5 * outcome(i).extras  # noqa: E731
        if abs(cost(best_of[True]) - cost(best_of[False])) < max(2.0, 0.01 * n_notes):
            for g in groups:
                if settings[g[0]].continuous == validated_crt:
                    best_group = g
                    break
    best_i = min(best_group, key=lambda i: abs(settings[i].actuation - ref_a))
    best = settings[best_i]
    best_o = outcome(best_i)

    # 各參數影響
    p("\n【各參數影響】（固定該值時能達到的最佳分數，越低越好）")
    grid_r = robust.reshape(grid.shape)
    for name, axis, vals in (("RT 放開", 3, grid.releases), ("RT 按下", 2, grid.presses),
                             ("觸發點(不中斷關)", 1, grid.actuations)):
        g = grid_r[:1] if axis == 1 else grid_r
        other = tuple(a for a in range(4) if a != axis)
        best_per = g.min(axis=other)
        step = max(1, len(vals) // 8)
        p(f"  {name:<14}" + "  ".join(f"{v:.1f}:{b:5.1f}" for v, b in
                                     list(zip(vals, best_per))[::step]))

    p("\n【連打前段 / 中段 / 後段】")
    edges = np.linspace(w0, w1, 4)
    for name, s in (("目前", current), ("建議", best)):
        if s is None:
            continue
        ev = [simulate_events(t, depth[:, k], [s])[0][0] for k in range(2)]
        parts = [evaluate(ev[0], ev[1], edges[j], edges[j + 1], T, beat0) for j in range(3)]
        p(f"  {name}設定  " + "  |  ".join(
            f"漏 {m.misses} 多 {m.extras} 抖動 {m.jitter_ms:.1f}ms" for m in parts))
    lift_parts = []
    for j in range(3):
        ls = [stroke_stats(t, depth[:, k], edges[j], edges[j + 1]).lift for k in range(2)]
        ls = np.concatenate(ls)
        lift_parts.append(np.median(ls) if len(ls) else float("nan"))
    p("  抬起量中位數  " + "  →  ".join(f"{x:.2f}mm" for x in lift_parts))
    p("\n  說明：漏＝該打卻沒觸發；滑條斷＝按住時被判定放開；多按＝多觸發一次；"
      "抖動＝相鄰兩下間隔的標準差；UR＝相對節拍器的誤差×10（同 osu! 的 UR）。")

    # ---------- 結論（放在報告最前面） ----------
    v: list[str] = []
    q = v.append
    q("【結論：osu! standard】")
    if match_pct is not None and match_pct < 90:
        q("  ⚠ 模型驗證吻合度偏低（見下方），以下結論僅供參考。")
    q(f"  建議設定：{fmt_setting(best)}")
    if len(best_group) > 1:
        acts = sorted(settings[i].actuation for i in best_group)
        q(f"     （觸發點 {acts[0]:.1f}～{acts[-1]:.1f}mm 結果都一樣，可依手感選）")
    q(f"     模擬：{best_o.summary()}")
    if cur_o is not None:
        q(f"     你目前的設定：{cur_o.summary()}")

    all_lift = np.concatenate([s.lift for s in stats])
    bounds = release_bounds(hs, all_lift)
    q("")
    q("  RT 放開該設多少：")
    if bounds.hi is not None:
        q(f"     上限 {bounds.hi:.2f}mm：連打時你最小的 5% 抬起量。放開設得比這大，抬不夠的那下就會漏。")
    if bounds.lo is not None:
        q(f"     下限 {bounds.lo:.2f}mm：按住滑條時手指的晃動（95%）。放開設得比這小，按住時會被判定放開，滑條就斷。")
    elif hs is None:
        q("     （這次沒有滑條測試，不知道下限。只看連打會一直推薦最小的 RT 放開，"
          "但那樣按住滑條容易斷；建議用預設的 --holds 重錄一次）")
    else:
        q(f"     ⚠ 滑條測試只偵測到 {len(hs.regions)} / {hs.expected} 個正常的按住，無法估計下限，"
          "滑條也沒有算進評分。請在高音時按下並按住、低音時放開，兩個滑條之間把手指抬起來，再錄一次。")
    if use_holds and hs.slips:
        q(f"     另外有 {hs.slips} 個滑條按到一半手指幾乎完全放開又壓下：任何設定都會斷，要靠練習按穩。")
    if bounds.fits is True:
        q(f"     → 安全範圍 {bounds.lo:.2f}～{bounds.hi:.2f}mm，建議值 {best.rt_release:.2f}mm")
        h = best_o.hold
        if best.rt_release < bounds.lo and h is not None and h.breaks:
            q(f"     ⚠ 建議值低於下限：模擬中按住滑條會斷 {h.breaks} 次，"
              f"換來連打少漏；如果你比較在意滑條，改用 {bounds.lo:.2f}mm 以上。")
        elif best.rt_release > bounds.hi and best_o.stream_misses:
            q(f"     ⚠ 建議值高於上限：連打會漏 {best_o.stream_misses} 下，換來滑條比較穩。")
    elif bounds.fits is False:
        q(f"     ⚠ 沒有任何 RT 放開值能同時顧到兩邊：按住晃動 {bounds.lo:.2f}mm ≥ 連打抬起 {bounds.hi:.2f}mm。")
        q("       這是手法造成的，調參數只能二選一：")
        q(f"         偏向連打：RT 放開 ≤ {bounds.hi:.2f}mm（滑條比較容易斷）")
        q(f"         偏向滑條：RT 放開 ≥ {bounds.lo:.2f}mm（連打比較容易漏）")
        q("       建議練習：連打時每下抬高一點；按住滑條時手指壓穩、不要壓到底後又放鬆。")

    q("")
    verdict = None
    if len(best_of) == 2:
        bottoms = np.concatenate([s.bottom for s in stats])
        # 實際的問題是「維持我習慣的觸發點，要不要開」：固定觸發點比較開／關
        fix_a = None
        if current is not None:
            near = grid.actuations[np.argmin(np.abs(grid.actuations - current.actuation))]
            if abs(near - current.actuation) <= 0.051:
                fix_a = float(near)
        # 各模式用「實際次數」最好的那組來比（不用平均後的分數，避免兩邊比的是不同 RT 值的平均）
        cost = lambda i: (outcome(i).breaks + EXTRA_WEIGHT * outcome(i).extras, raw[i])  # noqa: E731
        cand = {c: sorted((i for i in range(len(settings)) if settings[i].continuous == c
                           and (fix_a is None or abs(settings[i].actuation - fix_a) < 1e-6)),
                          key=cost)
                for c in (True, False)}
        if cand[True] and cand[False]:
            off_a = settings[cand[False][0]].actuation
            shallow = float(np.mean(bottoms < off_a)) if len(bottoms) else None
            verdict, why = crt_verdict(outcome(cand[True][0]), outcome(cand[False][0]),
                                       n_notes, shallow)
            where = f"（以你目前的觸發點 {fix_a:.2f}mm 比較）" if fix_a is not None else ""
            q(f"  RT 不中斷（Continuous Rapid Trigger）：{verdict}{where}")
            for w in why:
                q(f"     {w}")
            if fix_a is not None and verdict != "都可以":
                q("     （如果觸發點也願意調，兩種模式在最佳觸發點下的差距通常會變小，見上方建議設定）")
        if validated_crt is not None and verdict in ("開", "不用開") and \
                (verdict == "開") != validated_crt:
            q(f"     ⚠ 這次錄製時你是{'開' if validated_crt else '關'}著的，"
              f"另一種模式的結果還沒用你的鍵盤驗證過：改成{'開' if verdict == '開' else '關'}後再錄一次，"
              f"加上 --crt {'on' if verdict == '開' else 'off'}，看模型驗證是否吻合。")

    if current and cur_o is not None and cur_o.stream_misses <= best_o.stream_misses + 1 \
            and (cur_o.hold.breaks if cur_o.hold else 0) <= (best_o.hold.breaks if best_o.hold else 0) \
            and cur_o.extras <= best_o.extras + 2:
        q("")
        q("  你目前的設定和建議設定差距很小：不穩主要來自手指本身，改參數幫助有限，多練習會比較有效。")
    if lift_parts[0] == lift_parts[0] and lift_parts[2] < lift_parts[0] * 0.75:
        q("  連打後段抬起量明顯變小（疲勞），RT 放開可以往範圍的下緣靠，或加強耐力練習。")
    q("")
    q("─── 以下是詳細資料 ───")
    q("")
    out[head_n:head_n] = v
    return "\n".join(out)
