import json

import pytest

from osutool import __main__ as cli


def run(argv, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli.main(argv)


def test_config_roundtrip_and_mock_uses_saved_keys(tmp_path, monkeypatch, capsys):
    run(["config", "--keys", "z,x", "--current", "0.6,0.15,0.15", "--crt", "on"], tmp_path, monkeypatch)
    cfg = json.loads((tmp_path / "osutool.json").read_text(encoding="utf-8"))
    assert cfg == {"keys": ["Z", "X"], "current": "0.6,0.15,0.15", "crt": "on"}
    run(["mock", "--seconds", "4", "--out", "m.npz"], tmp_path, monkeypatch)
    assert "Z/X" in capsys.readouterr().out
    # 命令列參數優先
    run(["mock", "--seconds", "4", "--out", "m2.npz", "--keys", "q,w"], tmp_path, monkeypatch)
    assert "Q/W" in capsys.readouterr().out


def test_resolve_defaults_without_config():
    import argparse
    ns = argparse.Namespace(keys=None, current=None, crt=None, mm_per_unit=None)
    cli.resolve(ns, {})
    assert ns.keys == ("V", "B") and ns.crt == "auto" and ns.mm_per_unit is None
    assert (ns.current.actuation, ns.current.rt_press, ns.current.rt_release) == (0.8, 0.2, 0.2)


def test_resolve_ignores_invalid_config(capsys):
    import argparse
    ns = argparse.Namespace(keys=None, current=None, crt=None, mm_per_unit=None)
    cli.resolve(ns, {"keys": "Z,Z", "crt": "maybe", "current": "x"})
    assert ns.keys == ("V", "B") and ns.crt == "auto"
    assert "無效" in capsys.readouterr().out


def test_bad_keys_argument_exits(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        run(["mock", "--out", "m.npz", "--keys", "z"], tmp_path, monkeypatch)


def test_config_accepts_list_current_and_shows_effective(tmp_path, monkeypatch, capsys):
    (tmp_path / "osutool.json").write_text(
        '﻿{"keys": "z,x", "current": [0.5, 0.1, 0.1]}', encoding="utf-8")
    run(["config"], tmp_path, monkeypatch)
    out = capsys.readouterr().out
    assert "Z/X" in out and "0.5,0.1,0.1" in out


def test_broken_config_is_not_overwritten(tmp_path, monkeypatch):
    (tmp_path / "osutool.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(SystemExit):
        run(["config", "--keys", "z,x"], tmp_path, monkeypatch)
    assert (tmp_path / "osutool.json").read_text(encoding="utf-8") == "{broken"
    run(["config", "--reset", "--keys", "z,x"], tmp_path, monkeypatch)
    assert json.loads((tmp_path / "osutool.json").read_text(encoding="utf-8")) == {"keys": ["Z", "X"]}


def test_resolve_rejects_nonpositive_mm(capsys):
    import argparse
    ns = argparse.Namespace(keys=None, current=None, crt=None, mm_per_unit=None)
    cli.resolve(ns, {"mm_per_unit": 0, "current": {"a": 1}})
    assert ns.mm_per_unit is None and ns.current.actuation == 0.8
