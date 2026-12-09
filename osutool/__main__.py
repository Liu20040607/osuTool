"""命令列入口：python -m osutool <指令>"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from .keys import DEFAULT_KEYS, names, parse_keys
from .rt_model import Setting, SettingGrid

CONFIG_PATH = Path("osutool.json")
DEFAULT_CURRENT = "0.8,0.2,0.2"


def parse_setting(s) -> Setting:
    msg = "格式：觸發點,RT按下,RT放開，例如 0.8,0.2,0.2"
    parts = s.split(",") if isinstance(s, str) else s if isinstance(s, (list, tuple)) else None
    try:
        a, p, r = (float(x) for x in parts)
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError(msg)
    if min(a, p, r) <= 0:
        raise argparse.ArgumentTypeError(msg + "（數值要大於 0）")
    return Setting(a, p, r, False)


def positive_float(v) -> float:
    x = float(v)
    if not x > 0:
        raise ValueError("要大於 0")
    return x


def keys_arg(s: str) -> tuple[str, str]:
    try:
        return tuple(names(parse_keys(s)))
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))


def pos_arg(s: str) -> tuple[int, int]:
    try:
        x, y = (int(v) for v in s.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("格式：x,y，例如 20,200")
    return x, y


def crt_arg(v: str) -> str:
    if v not in ("auto", "off", "on"):
        raise ValueError("要是 auto / off / on")
    return v


def load_config(path: Path = CONFIG_PATH) -> dict | None:
    """讀設定檔。不存在回傳 {}；檔案壞掉回傳 None（並印出警告）。"""
    if not path.exists():
        return {}
    try:
        cfg = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(cfg, dict):
            raise ValueError("內容不是 JSON 物件")
    except (OSError, ValueError) as e:
        print(f"警告：讀不到設定檔 {path}（{e}），先用預設值。")
        return None
    return cfg


def resolve(args, cfg: dict):
    """命令列沒指定的參數，用設定檔（osutool.json）的值，再沒有就用預設值。"""
    def pick(attr, conv, default):
        if not hasattr(args, attr):
            return
        if getattr(args, attr) is not None:
            return
        val = cfg.get(attr)
        if val is not None:
            try:
                setattr(args, attr, conv(val))
                return
            except (ValueError, TypeError, AttributeError, argparse.ArgumentTypeError) as e:
                print(f"警告：設定檔的 {attr}={val!r} 無效（{e}），改用預設值。")
        setattr(args, attr, conv(default) if default is not None else None)

    pick("keys", lambda v: keys_arg(",".join(v) if isinstance(v, list) else v), ",".join(DEFAULT_KEYS))
    pick("current", parse_setting, DEFAULT_CURRENT)
    pick("crt", crt_arg, "auto")
    pick("mm_per_unit", positive_float, None)


def config_cmd(args, path: Path = CONFIG_PATH):
    cfg = {} if args.reset else load_config(path)
    if cfg is None:
        raise SystemExit(f"{path} 的內容有誤，沒有修改它。請手動修正，或用 config --reset 重新建立。")
    if args.keys is not None:
        cfg["keys"] = list(args.keys)
    if args.current is not None:
        s = args.current
        cfg["current"] = f"{s.actuation:g},{s.rt_press:g},{s.rt_release:g}"
    if args.crt is not None:
        cfg["crt"] = args.crt
    if args.mm_per_unit is not None:
        cfg["mm_per_unit"] = args.mm_per_unit
    changed = args.reset or any(getattr(args, a) is not None
                                for a in ("keys", "current", "crt", "mm_per_unit"))
    if changed:
        path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已儲存到 {path.resolve()}")
    eff = argparse.Namespace(keys=None, current=None, crt=None, mm_per_unit=None)
    resolve(eff, cfg)
    c = eff.current
    print("目前的設定（命令列參數會優先於這裡的值）：")
    print(f"  按鍵        {'/'.join(eff.keys)}")
    print(f"  目前設定    {c.actuation:g},{c.rt_press:g},{c.rt_release:g}（觸發點,RT按下,RT放開）")
    print(f"  CRT         {eff.crt}")
    print(f"  mm 換算     {eff.mm_per_unit or '預設 4.0'}")


def main(argv=None):
    from .wooting import SDKError
    try:
        _main(argv)
    except SDKError as e:
        raise SystemExit(f"\n{e}")
    except KeyboardInterrupt:
        raise SystemExit("\n已中止。")


def _main(argv=None):
    ap = argparse.ArgumentParser(prog="osutool", description="osu! standard × Wooting 參數分析")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_keys_arg(x):
        x.add_argument("--keys", type=keys_arg, default=None,
                       help="你打 stream 用的兩顆鍵，例如 Z,X（預設 V,B；可用 config 記住）")

    sp = sub.add_parser("probe", help="檢查 SDK 與鍵盤，顯示即時深度")
    sp.add_argument("--seconds", type=float, default=10)
    add_keys_arg(sp)
    sp.add_argument("--mm-per-unit", type=positive_float, default=None)

    def add_analyze_args(x):
        x.add_argument("--current", type=parse_setting, default=None,
                       help="目前的設定：觸發點,RT按下,RT放開（預設 0.8,0.2,0.2）")
        x.add_argument("--crt", choices=["auto", "off", "on"], default=None,
                       help="目前是否開 Continuous RT（auto＝用實際按鍵比對自動判斷）")
        x.add_argument("--mm-per-unit", type=positive_float, default=None,
                       help="SDK 數值 1.0 對應幾 mm（預設 4.0）")
        x.add_argument("--step", type=float, default=0.1, help="搜尋的參數間距 mm")
        x.add_argument("--top", type=int, default=10)
        x.add_argument("--save-report", type=Path, default=None)

    sr = sub.add_parser("record", help="播節拍器並錄製（錄完自動分析）")
    sr.add_argument("--bpm", type=float, required=True)
    sr.add_argument("--seconds", type=float, default=20)
    sr.add_argument("--rate", type=float, default=2000, help="讀取頻率 Hz")
    sr.add_argument("--no-ticks", action="store_true", help="不要 1/4 拍的小聲提示音")
    sr.add_argument("--out", type=Path, default=None)
    sr.add_argument("--no-analyze", action="store_true")
    sr.add_argument("--holds", type=int, default=12,
                    help="連打後的滑條按住測試數量（osu! standard 用，0＝不測）")
    add_keys_arg(sr)
    add_analyze_args(sr)

    sa = sub.add_parser("analyze", help="分析錄製檔")
    sa.add_argument("file", type=Path)
    add_analyze_args(sa)

    sm = sub.add_parser("mock", help="產生模擬錄製檔（測試用）")
    sm.add_argument("--bpm", type=float, default=220)
    sm.add_argument("--seconds", type=float, default=20)
    sm.add_argument("--seed", type=int, default=1)
    sm.add_argument("--out", type=Path, required=True)
    sm.add_argument("--dead-start", type=float, default=0.0,
                    help="模擬開頭幾秒 SDK 讀不到深度")
    sm.add_argument("--holds", type=int, default=12, help="滑條按住測試數量（0＝不測）")
    sm.add_argument("--hold-wobble", type=float, default=0.15, help="按住時手指放鬆的量 mm")
    sm.add_argument("--lift", type=float, default=0.9, help="連打每下抬起量 mm")
    sm.add_argument("--peak", type=float, default=1.9, help="連打每下壓到的深度 mm")
    add_keys_arg(sm)

    so = sub.add_parser("overlay", help="疊加在 osu! 畫面上，邊玩邊看即時深度與 RT 狀態")
    add_keys_arg(so)
    so.add_argument("--current", type=parse_setting, default=None,
                    help="你在 Wootility 的設定：觸發點,RT按下,RT放開")
    so.add_argument("--crt", choices=["auto", "off", "on"], default=None,
                    help="Wootility 是否開 RT 不中斷（即時模式不能自動判斷，auto 視為關）")
    so.add_argument("--mm-per-unit", type=positive_float, default=None)
    so.add_argument("--pos", type=pos_arg, default=None, help="視窗位置 x,y（預設螢幕右側；負座標請寫成 --pos=-100,200）")
    so.add_argument("--scale", type=positive_float, default=1.0, help="大小倍率")
    so.add_argument("--minutes", type=positive_float, default=None, help="幾分鐘後自動結束")

    sc = sub.add_parser("config", help="記住按鍵與目前設定，之後不用每次輸入")
    sc.add_argument("--keys", type=keys_arg, default=None, help="例如 Z,X")
    sc.add_argument("--current", type=parse_setting, default=None, help="例如 0.6,0.15,0.15")
    sc.add_argument("--crt", choices=["auto", "off", "on"], default=None)
    sc.add_argument("--mm-per-unit", type=positive_float, default=None)
    sc.add_argument("--reset", action="store_true", help="清除所有已儲存的設定")

    args = ap.parse_args(argv)
    try:  # Windows 主控台 / 重新導向時避免中文與符號編碼錯誤
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

    if args.cmd == "config":
        config_cmd(args)
        return

    resolve(args, load_config() or {})

    if args.cmd == "probe":
        from .recorder import probe
        probe(args.seconds, args.keys, args.mm_per_unit)
        return

    if args.cmd == "overlay":
        from .recorder import overlay
        if args.crt == "auto":
            print("提醒：即時模式無法自動判斷 RT 不中斷，先當作「關」；有開的話請加 --crt on"
                  "（或 config --crt on）。")
        c = args.current
        overlay(args.keys, Setting(c.actuation, c.rt_press, c.rt_release, args.crt == "on"),
                args.mm_per_unit, args.pos, args.scale, args.minutes)
        return

    if args.cmd == "mock":
        from .mock import make_mock
        make_mock(args.bpm, args.seconds, args.seed, keys=args.keys,
                  dead_start=args.dead_start, holds=args.holds, hold_wobble=args.hold_wobble,
                  lift_mu=args.lift, peak_mu=args.peak).save(args.out)
        print(f"已產生 {args.out}（按鍵 {'/'.join(args.keys)}）")
        return

    from .analysis import analyze
    from .recording import Recording

    if args.cmd == "record":
        from .recorder import record
        out = args.out or Path("recordings") / f"{datetime.now():%Y%m%d_%H%M%S}_{int(args.bpm)}bpm.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        rec = record(args.bpm, args.seconds, out, args.rate, ticks=not args.no_ticks,
                     keys=args.keys, mm_per_unit=args.mm_per_unit, holds=args.holds)
        if args.no_analyze:
            return
    else:
        rec = Recording.load(args.file)

    print("分析中（模擬約兩千組設定，約 10～20 秒）…\n")
    report = analyze(rec, args.current, args.crt, args.mm_per_unit,
                     SettingGrid.default(args.step), args.top)
    print(report)
    if args.save_report:
        args.save_report.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
