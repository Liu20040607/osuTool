import pytest

from osutool.keys import DEFAULT_KEYS, SCAN_NAMES, key, parse_keys


def test_letters_and_digits():
    z, x = parse_keys("z,x")
    assert (z.name, z.hid, z.vk) == ("Z", 0x1D, 0x5A)
    assert (x.name, x.hid, x.vk) == ("X", 0x1B, 0x58)
    v, b = parse_keys(DEFAULT_KEYS)
    assert (v.hid, v.vk, b.hid, b.vk) == (0x19, 0x56, 0x05, 0x42)  # 和舊版相同
    assert key("1").hid == 0x1E and key("0").hid == 0x27 and key("0").vk == 0x30


def test_separators_and_aliases():
    assert [k.name for k in parse_keys("Z X")] == ["Z", "X"]
    assert [k.name for k in parse_keys(["comma", "."])] == ["COMMA", "PERIOD"]
    assert key("shift").name == "LSHIFT"


@pytest.mark.parametrize("bad", ["Z", "Z,X,C", "Z,Z", "Z,F13", ""])
def test_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        parse_keys(bad)


def test_scan_names_are_valid_and_unique():
    hids = [key(n).hid for n in SCAN_NAMES]
    assert len(hids) == len(set(hids))


def test_scancodes_for_layout_dependent_keys():
    assert key("Z").sc == 0x2C and key("Q").sc == 0x10 and key("A").sc == 0x1E
    assert key("1").sc == 0x02 and key("0").sc == 0x0B and key("COMMA").sc == 0x33
    assert key("SPACE").sc == 0 and key("LSHIFT").sc == 0


def test_scan_names_cover_every_key():
    for n in ("TAB", "LALT", "MINUS", "GRAVE", "RSHIFT"):
        assert n in SCAN_NAMES


def test_physical_vk_falls_back_off_windows():
    from osutool.wooting import physical_vk
    assert physical_vk(key("Z")) == 0x5A
