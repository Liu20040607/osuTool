"""分析錄製檔：模擬各種設定、評分、產生文字報告。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .recording import Recording
from .rt_model import Setting, SettingGrid, simulate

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
    g = score.reshape(shape)
    acc = np.zeros_like(g)
    cnt = np.zeros_like(g)
    padded = np.pad(g, ((0, 0), (1, 1), (1, 1), (1, 1)), constant_values=np.nan)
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
    beat0 = rec.meta.get("beat0", 0.0)
    allp = np.sort(np.concatenate([ref_v, ref_b]))
    allp = allp[allp >= beat0 - 0.5]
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
    p(f"=== osu! stream 參數分析 ===")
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

    # 驗證模型
    if current and has_dig:
        modes = {"auto": (False, True), "off": (False,), "on": (True,)}[crt_mode]
        vals = [validate(t, depth, rec.digital, Setting(current.actuation, current.rt_press,
                                                        current.rt_release, c), w0, w1)
                for c in modes]
        best_v = max(vals, key=lambda v: v.match_pct)
        validated_crt = best_v.continuous
        current = Setting(current.actuation, current.rt_press, current.rt_release, best_v.continuous)
        p("【模型驗證】用你目前的設定模擬，和鍵盤實際送出的按鍵比對")
        for v in vals:
            p(f"  假設 CRT{'開' if v.continuous else '關'}：吻合 {v.match_pct:.1f}%  "
              f"（實際 {v.real_presses} 下 / 模擬 {v.sim_presses} 下，時間差中位數 {v.median_dt_ms:+.1f}ms）")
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
        p(f"  {names[k]} 鍵  壓到最深 {fmt_range(s.bottom)}")
        p(f"        抬起高度 {fmt_range(s.top)}")
        p(f"        每次抬起量 {fmt_range(s.lift)}")
    p("")

    # 全部設定模擬
    settings = grid.settings()
    pv = simulate(t, depth[:, 0], settings)
    pb = simulate(t, depth[:, 1], settings)
    metrics = [evaluate(a, b, w0, w1, T, beat0) for a, b in zip(pv, pb)]
    score = np.array([m.score for m in metrics])
    robust = neighbor_mean(score, grid.shape)
    robust = np.where(np.isnan(score), np.inf, robust)
    order = np.argsort(robust)

    def row(i_or_s, m: Metrics, rank=None):
        s = i_or_s
        r = f"#{rank:<4}" if rank else "     "
        return (f"  {r}{s.label():<44} 漏 {m.misses:>3}  多 {m.extras:>3}  "
                f"抖動 {m.jitter_ms:5.1f}ms  UR {m.ur:6.1f}")

    p(f"【最穩的 {top} 組設定】（已和相鄰設定平均，避免挑到剛好運氣好的組合）")
    p("   （開 CRT 時觸發點只影響第一下，結果相同的觸發點會合併成一個範圍）")
    groups: list[list[int]] = []
    seen: dict[tuple, int] = {}
    for i in order:
        s, m = settings[i], metrics[i]
        key = (s.continuous, s.rt_press, s.rt_release, m.misses, m.extras,
               round(m.jitter_ms, 1), round(robust[i], 1))
        if key in seen:
            groups[seen[key]].append(i)
            continue
        if len(groups) >= top:
            continue
        seen[key] = len(groups)
        groups.append([i])
    for r, g in enumerate(groups, 1):
        acts = sorted(settings[i].actuation for i in g)
        line = row(settings[g[0]], metrics[g[0]], r)
        if len(acts) > 1:
            line = line.replace(f"觸發 {settings[g[0]].actuation:.2f}",
                                f"觸發 {acts[0]:.1f}~{acts[-1]:.1f}", 1)
        p(line)

    cur_m = None
    if current:
        cur_m = evaluate(*(simulate(t, depth[:, k], [current])[0] for k in range(2)), w0, w1, T, beat0)
        rank = None
        for r, i in enumerate(order, 1):
            s = settings[i]
            if (s.continuous == current.continuous and abs(s.actuation - current.actuation) < 1e-6
                    and abs(s.rt_press - current.rt_press) < 1e-6
                    and abs(s.rt_release - current.rt_release) < 1e-6):
                rank = r
                break
        p("\n【你目前的設定】")
        p(row(current, cur_m, rank) + ("" if rank else "  （不在搜尋範圍內）"))
        p(f"        每鍵漏打 {names[0]} {cur_m.per_key_misses[0]} / {names[1]} {cur_m.per_key_misses[1]}，"
          f"多打 {names[0]} {cur_m.per_key_extras[0]} / {names[1]} {cur_m.per_key_extras[1]}，"
          f"同鍵連打 {cur_m.alt_breaks} 次，平均偏移 {cur_m.offset_ms:+.1f}ms（含音訊延遲）")

    # 疲勞
    # 同一組結果裡，挑觸發點最接近目前設定的
    ref_a = current.actuation if current else 0.8
    crt_best = {c: min((robust[i] for i in range(len(settings)) if settings[i].continuous == c),
                       default=float("nan")) for c in grid.continuous}
    crt_close = len(crt_best) == 2 and abs(crt_best[True] - crt_best[False]) < 2.0
    best_group = groups[0]
    if crt_close and validated_crt is not None:
        # CRT 開關差不多時，優先推薦已驗證過的模式
        for g in groups:
            if settings[g[0]].continuous == validated_crt:
                best_group = g
                break
    best_i = min(best_group, key=lambda i: abs(settings[i].actuation - ref_a))
    best = settings[best_i]

    # 各參數影響：固定某個參數值時，能達到的最佳分數
    p("\n【各參數影響】（固定該值時能達到的最佳分數，越低越好；分數＝抖動ms＋3×錯誤%）")
    grid_r = robust.reshape(grid.shape)
    for name, axis, vals in (("RT 放開", 3, grid.releases), ("RT 按下", 2, grid.presses),
                             ("觸發點(CRT關)", 1, grid.actuations)):
        g = grid_r[:1] if axis == 1 else grid_r
        other = tuple(a for a in range(4) if a != axis)
        best_per = g.min(axis=other)
        step = max(1, len(vals) // 8)
        p(f"  {name:<12}" + "  ".join(f"{v:.1f}:{b:5.1f}" for v, b in
                                     list(zip(vals, best_per))[::step]))
    for c in grid.continuous:
        sub = [i for i in order if settings[i].continuous == c][:1]
        if sub:
            m = metrics[sub[0]]
            p(f"  CRT{'開' if c else '關'}最佳：漏 {m.misses} 多 {m.extras} 抖動 {m.jitter_ms:.1f}ms"
              f"（分數 {robust[sub[0]]:.1f}）")
    p("\n【前段 / 中段 / 後段】")
    edges = np.linspace(w0, w1, 4)
    for name, s in (("目前", current), ("最佳", best)):
        if s is None:
            continue
        ev = [simulate(t, depth[:, k], [s])[0] for k in range(2)]
        parts = [evaluate(ev[0], ev[1], edges[j], edges[j + 1], T, beat0) for j in range(3)]
        p(f"  {name}設定  " + "  |  ".join(
            f"漏 {m.misses} 多 {m.extras} 抖動 {m.jitter_ms:.1f}ms" for m in parts))
    lift_parts = []
    for j in range(3):
        ls = [stroke_stats(t, depth[:, k], edges[j], edges[j + 1]).lift for k in range(2)]
        ls = np.concatenate(ls)
        lift_parts.append(np.median(ls) if len(ls) else float("nan"))
    p("  抬起量中位數  " + "  →  ".join(f"{x:.2f}mm" for x in lift_parts))

    # 建議
    p("\n【建議】")
    p(f"  建議設定：{best.label()}")
    if len(best_group) > 1:
        p("  （這組設定下觸發點高低結果都一樣，可依手感選擇）")
    all_lift = np.concatenate([s.lift for s in stats]) if stats else np.array([])
    if len(all_lift):
        p5 = np.percentile(all_lift, 5)
        p(f"  你最小的 5% 抬起量約 {p5:.2f}mm；RT 放開靈敏度要比這個小，才不會在手指沒抬夠時漏打。")
        if current and current.rt_release >= p5:
            p(f"  → 目前放開靈敏度 {current.rt_release:.2f}mm ≥ {p5:.2f}mm，部分抬不夠的音符會漏。")
    if lift_parts[0] == lift_parts[0] and lift_parts[2] < lift_parts[0] * 0.75:
        p("  後段抬起量明顯變小（疲勞），可以優先挑放開靈敏度小一點的設定，或加強耐力練習。")
    if current and cur_m is not None:
        bm = metrics[order[0]]
        if cur_m.error_pct < 1 and cur_m.jitter_ms - bm.jitter_ms < 1.0:
            p("  目前設定和最佳設定差距很小：不穩主要來自手指節奏本身，改參數幫助有限，建議多練習。")
        if crt_close:
            p("  CRT 開或關的差異很小，維持你習慣的就好。")
        elif best.continuous and not current.continuous:
            p("  建議開啟 Continuous Rapid Trigger：模擬顯示開啟後漏打/多打更少（見上方 CRT 開/關比較）。")
    if validated_crt is not None and best.continuous != validated_crt:
        p(f"  ⚠ CRT{'開' if best.continuous else '關'}的結果來自尚未用你鍵盤驗證過的模型："
          f"請在 Wootility 改成 CRT{'開' if best.continuous else '關'}後再錄一次，"
          f"並加上 --crt {'on' if best.continuous else 'off'}，模型驗證那段會確認結果。")
    p("\n  說明：漏＝該打卻沒觸發，多＝多觸發（誤觸），抖動＝相鄰兩下間隔的標準差，"
      "UR＝相對節拍器的誤差×10（同 osu! 的 UR）。")
    return "\n".join(out)
