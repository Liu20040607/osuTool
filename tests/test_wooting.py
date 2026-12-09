import pytest

from osutool.keys import parse_keys
from osutool.wooting import SDKError, Wooting, wait_for_presses

NO_DEVICES = -2001.0


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, dt):
        self.t += dt


class FakeLib:
    """前 ready_after 秒回傳 NoDevices，之後回傳 values。需要 reinit 才會好時設 need_reinit。"""

    def __init__(self, clock, ready_after=1.0, need_reinit=False, init_ret=0, values=None):
        self.clock, self.ready_after, self.need_reinit = clock, ready_after, need_reinit
        self.init_ret, self.values = init_ret, values or {}
        self.inits = self.uninits = 0
        self.wooting_analog_initialise = self._init
        self.wooting_analog_uninitialise = self._uninit
        self.wooting_analog_read_analog = self._read

    def _init(self):
        self.inits += 1
        return self.init_ret

    def _uninit(self):
        self.uninits += 1
        return 1

    def _read(self, hid):
        if self.need_reinit and self.inits < 2:
            return NO_DEVICES
        if self.clock() < self.ready_after:
            return NO_DEVICES
        v = self.values.get(hid, 0.0)
        return v(self.clock()) if callable(v) else v


def test_read_counts_errors_and_returns_zero():
    c = Clock()
    sdk = Wooting(lib=FakeLib(c, ready_after=10))
    assert sdk.read(0x19) == 0.0
    assert sdk.errors == 1 and sdk.last_error == -2001


def test_warmup_waits_until_reads_are_clean():
    c = Clock()
    lib = FakeLib(c, ready_after=1.5)
    sdk = Wooting(lib=lib)
    waited = sdk.warmup([0x1D, 0x1B], clock=c, sleep=c.sleep)
    assert 1.5 + 0.3 <= waited < 2.0
    assert lib.inits == 1  # 不到 reinit_every，不需要重新初始化


def test_warmup_reinitialises_when_stuck():
    c = Clock()
    lib = FakeLib(c, ready_after=0, need_reinit=True)
    sdk = Wooting(lib=lib)
    statuses = []
    waited = sdk.warmup([0x1D], clock=c, sleep=c.sleep, reinit_every=2.0,
                        status=lambda el, what: statuses.append(what))
    assert lib.inits == 2 and lib.uninits == 1
    assert 2.0 <= waited < 3.0
    assert "NoDevices" in statuses


def test_warmup_times_out_with_hint():
    c = Clock()
    lib = FakeLib(c, ready_after=1e9)
    sdk = Wooting(lib=lib)
    with pytest.raises(SDKError, match="NoDevices"):
        sdk.warmup([0x1D], clock=c, sleep=c.sleep, timeout=5.0, reinit_every=2.0)
    assert lib.inits == 2  # 2 秒重新初始化一次，下一次要等到 6 秒（間隔加倍）


def test_fatal_init_error_raises():
    with pytest.raises(SDKError, match="NoPlugins"):
        Wooting(lib=FakeLib(Clock(), init_ret=-2005))


def press_curve(start, peak=0.6, length=0.2):
    """start 秒開始壓到 peak（0~1），length 秒後放開。"""
    def f(t):
        if start <= t < start + length:
            return peak
        return 0.0
    return f


def test_wait_for_presses_confirms_each_key():
    c = Clock()
    z, x = parse_keys("Z,X")
    lib = FakeLib(c, ready_after=0, values={z.hid: press_curve(0.5), x.hid: press_curve(1.5)})
    sdk = Wooting(lib=lib)
    out = []
    ok = wait_for_presses(sdk.read, (z, x), clock=c, sleep=c.sleep, out=out.append, timeout=10)
    assert ok
    text = "".join(out)
    assert "Z ✓" in text and "X ✓" in text
    assert 1.6 < c.t < 2.0


def test_wait_for_presses_diagnoses_dead_analog():
    c = Clock()
    z, x = parse_keys("Z,X")
    sdk = Wooting(lib=FakeLib(c, ready_after=0))  # 深度永遠是 0
    out = []
    ok = wait_for_presses(sdk.read, (z, x), key_down=lambda vk: True, clock=c,
                          sleep=c.sleep, out=out.append, timeout=3)
    assert not ok
    assert "SDK 讀到的深度一直是 0" in "".join(out)


def test_wait_for_presses_hints_wrong_key():
    c = Clock()
    z, x = parse_keys("Z,X")
    sdk = Wooting(lib=FakeLib(c, ready_after=0))
    out = []
    ok = wait_for_presses(sdk.read, (z, x), key_down=lambda vk: False, clock=c,
                          sleep=c.sleep, out=out.append, timeout=10, hint_after=8)
    assert not ok
    assert "--keys" in "".join(out)


class SlowLib(FakeLib):
    """每次初始化後要 delay 秒才有資料（模擬 SDK 接上鍵盤比較慢）。"""

    def __init__(self, clock, delay):
        super().__init__(clock, ready_after=0)
        self.delay, self.t_init = delay, clock()

    def _init(self):
        self.t_init = self.clock()
        return super()._init()

    def _read(self, hid):
        return NO_DEVICES if self.clock() - self.t_init < self.delay else 0.0


@pytest.mark.parametrize("delay", [3.5, 5.0, 7.0])
def test_warmup_survives_slow_sdk(delay):
    c = Clock()
    lib = SlowLib(c, delay)
    sdk = Wooting(lib=lib)
    waited = sdk.warmup([0x1D], clock=c, sleep=c.sleep)
    assert waited < 20
    assert lib.inits <= 3  # 間隔加倍，不會一直重啟


def test_warmup_does_not_time_out_while_confirming():
    c = Clock()
    sdk = Wooting(lib=FakeLib(c, ready_after=9.85))
    waited = sdk.warmup([0x1D], clock=c, sleep=c.sleep, timeout=10.0)
    assert 10.0 < waited < 10.3


def test_dead_hint_still_shown_after_idle_hint():
    c = Clock()
    z, x = parse_keys("Z,X")
    sdk = Wooting(lib=FakeLib(c, ready_after=0))
    out = []
    ok = wait_for_presses(sdk.read, (z, x), key_down=lambda vk: c.t > 9, clock=c,
                          sleep=c.sleep, out=out.append, timeout=20, hint_after=8)
    text = "".join(out)
    assert not ok
    assert "--keys 指定你的按鍵" in text and "SDK 讀到的深度一直是 0" in text
