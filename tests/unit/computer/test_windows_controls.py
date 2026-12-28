# Copyright(C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""The plain logic of the Windows controls provider. Runs on any operating system."""

import threading
import time

import pytest

from gaia.computer.errors import (
    AppNotGranted,
    ComputerError,
    NotFound,
    NotSupported,
    Refused,
)
from gaia.computer.model import Risk
from gaia.computer.providers.windows import controls as c
from gaia.computer.providers.windows.controls import (
    CancelToken,
    ControlProvider,
    Identity,
    SnapshotTable,
    WindowInfo,
    action_risk,
    actions_for,
    best_match,
    changed_since_approval,
    click_target_ok,
    closes_window,
    control_address,
    control_properties,
    identity_key,
    looks_secret,
    parse_control_address,
    parse_query,
    press_effect,
    role_of,
    same_text,
)


def test_top_windows_filters_before_reading_titles():
    from unittest.mock import Mock, call

    win = object.__new__(c._Win32)
    win.user32 = Mock()
    win.enum_proc = lambda cb: cb
    win.user32.EnumWindows.side_effect = lambda cb, arg: all(
        cb(h, arg) for h in (10, 20, 30, 40)
    )
    own = c.os.getpid()
    win.pid = {10: own, 20: 0, 30: own + 1, 40: own + 2}.__getitem__
    win.user32.IsIconic.return_value = False
    win.user32.GetWindowTextLengthW.return_value = 4
    win.class_name = lambda h: "Chrome_WidgetWin_1"
    win.cloaked = lambda h: False
    assert win.top_windows(process_id=own + 2) == [40]
    win.user32.GetWindowTextLengthW.assert_called_once_with(40)
    win.user32.GetWindowTextLengthW.reset_mock()
    assert win.top_windows() == [30, 40]
    assert win.user32.GetWindowTextLengthW.call_args_list == [call(30), call(40)]


def ident(name="OK", ctype=c.BUTTON, patterns=(c.INVOKE,), **kw):
    return Identity(name=name, control_type=ctype, patterns=frozenset(patterns), **kw)


@pytest.mark.parametrize(
    "old,marks,expected",
    [
        (0, [0, 0, 8, 8], "on"),
        (16, [16, 16, 0, 0], "off"),
        (0, [8, 8, 8, 0], None),
        (0, [0, 0, 8, None], None),
        (None, [0, 0, 16, 16], None),
        (8, [16, 16, 16, 16], None),
    ],
)
def test_legacy_toolbar_mark_must_change_and_settle(monkeypatch, old, marks, expected):
    p = ControlProvider()
    p._win = FakeWin()
    p._win.foreground = lambda: 10
    p._com = lambda fn: fn(None)
    clock = [0.0]
    monkeypatch.setattr(c.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        c.time, "sleep", lambda delay: clock.__setitem__(0, clock[0] + delay)
    )

    def probe(*args):
        value = marks.pop(0) if marks else None
        return {"state": {"legacy_mark": value, "offscreen": False, "enabled": True}}

    p._probe = probe
    result = p._confirm(
        10, 1, 1, ident(), "click", "", {"state": {"legacy_mark": old}}, ""
    )
    assert result["confirmed"] is (expected is not None)
    assert result.get("now") == expected


def test_named_select_needs_writable_native_dropdown_and_exact_readback():
    def combo(cls="ComboBox", **kw):
        return ident("Font", c.COMBOBOX, (c.VALUE, c.EXPAND), class_name=cls, **kw)

    assert "select" in combo().actions
    assert "select" not in combo("Custom").actions
    assert "select" not in combo(is_password=True).actions
    assert "select" not in combo(read_only=True).actions
    for now in (
        {"closed": True},
        {"gone": True},
        {"state": {"selected": True, "value": "Arial Black"}},
        {"state": {"expanded": False}},
    ):
        assert c._judge("select", "Arial", {}, now) is None
    result = c._judge("select", "arial", {}, {"state": {"value": "Arial"}})
    assert result == {"confirmed": True, "now": "Arial"}
    assert c._judge("select", "", {}, {"state": {"selected": True}})["confirmed"]


@pytest.mark.parametrize(
    "style,indices,expected",
    [
        (3, [58, 58], 58),
        (0x213, [0, 0], 0),
        (3, [-1], None),
        (3, [0, 5], None),
        (0x13, [], None),
        (2, [], None),
    ],
)
def test_named_select_requires_unique_exact_fixed_option(style, indices, expected):
    import ctypes
    from unittest.mock import Mock

    win = Mock(ctypes=ctypes)
    win.pid.return_value = 42
    win.class_name.return_value = "ComboBox"
    win.user32.GetWindowLongW.return_value = style
    starts = []

    def find(hwnd, msg, start, label, flags, timeout, output):
        assert (hwnd, msg, label.value) == (20, 0x158, "Georgia")
        assert flags == 2 and timeout <= 250
        starts.append(start)
        output._obj.value = indices.pop(0)
        return 1

    win.user32.SendMessageTimeoutW.side_effect = find
    if expected is None:
        with pytest.raises(Refused):
            c._Win32.option_index(win, 10, 20, "Georgia")
    else:
        assert c._Win32.option_index(win, 10, 20, "Georgia") == expected
        assert starts == [-1, expected]
    assert not indices
    win.user32.IsChild.return_value = False
    with pytest.raises(Refused, match="window"):
        c._Win32.option_index(win, 10, 20, "Georgia")


@pytest.mark.parametrize(
    "failure", ["none", "moved", "interrupted", "changed", "timeout"]
)
def test_dropdown_notifies_only_verified_parent_after_exact_selection(failure):
    import ctypes
    from unittest.mock import Mock

    win = Mock(ctypes=ctypes)
    win.option_index.return_value = 7
    win.pid.return_value = 42
    win.class_name.return_value = "ComboBox"
    u = win.user32
    u.GetParent.return_value = 10
    u.GetDlgCtrlID.return_value = 105
    calls = []

    def send(hwnd, message, param, payload, flags, timeout, result):
        calls.append((hwnd, message, param, payload))
        result._obj.value = 7
        if failure == "moved":
            u.GetParent.return_value = 11
        if failure == "changed" and message == 0x147:
            result._obj.value = 8
        return failure != "timeout"

    def check():
        if failure == "interrupted":
            raise c.UserInterrupted("User took over")

    u.SendMessageTimeoutW.side_effect = send
    if failure == "none":
        c._Win32.select_option(win, 10, 20, "Georgia", check)
        assert calls == [
            (20, 0x14E, 7, None),
            (20, 0x147, 0, None),
            (10, 0x111, 0x10000 | 105, 20),
        ]
    else:
        with pytest.raises(ComputerError):
            c._Win32.select_option(win, 10, 20, "Georgia", check)
        assert (
            len(calls)
            == {"moved": 1, "interrupted": 0, "changed": 2, "timeout": 1}[failure]
        )


class FakeWin:
    """Just enough of the Win32 wrapper for the provider's bookkeeping."""

    def reveal_behind_gaia(self, hwnd, point, check):
        check()

    def __init__(self, pid=5, cls="Win", image="C:/x/app.exe"):
        self.pids = {10: pid}
        self.classes = {10: cls}
        from types import SimpleNamespace

        self.user32 = SimpleNamespace(GetLastActivePopup=lambda hwnd: hwnd)
        self.images = {pid: image}

    def tooltip_over(self, hwnd, point):
        return False

    def window_frame(self, hwnd):
        return None

    def is_window(self, hwnd):
        return hwnd in self.pids

    def pid(self, hwnd):
        return self.pids.get(hwnd, 0)

    def class_name(self, hwnd):
        return self.classes.get(hwnd, "")

    def image(self, pid):
        return self.images.get(pid)

    def children(self, hwnd):
        return []

    def is_hung(self, hwnd):
        return False

    def self_elevated(self):
        return False

    def elevated(self, pid):
        return False


def _provider_with(identity, hwnd=10, pid=5, cls="Win"):
    p = ControlProvider()
    p._win = FakeWin(pid, cls)
    gen, (n,) = p._table.register(hwnd, pid, cls, [identity])
    return p, control_address(hwnd, gen, n)


# -- addresses and generations --------------------------------------


@pytest.mark.parametrize(
    "cover,front,changed,raises",
    [
        ("gaia-ui.exe", 10, False, True),
        ("other.exe", 10, False, False),
        ("gaia-ui.exe", 7, False, False),
        ("gaia-ui.exe", 10, True, False),
    ],
)
def test_only_raise_active_app_under_gaia(cover, front, changed, raises):
    from unittest.mock import Mock

    win = Mock()
    win.root.side_effect = lambda h: h
    win.foreground.return_value = front
    win.image.return_value = cover
    win.user32.GetWindowLongW.return_value = 0
    win.user32.WindowFromPoint.side_effect = [20, 21 if changed else 20]
    c._Win32.reveal_behind_gaia(win, 10, (5, 7), Mock())
    if raises:
        win.user32.SetWindowPos.assert_called_once_with(10, 0, 0, 0, 0, 0, 0x0213)
    else:
        win.user32.SetWindowPos.assert_not_called()
    win.user32.SendMessageTimeoutW.assert_not_called()


@pytest.mark.parametrize(
    "reason",
    [
        "clear",
        "timeout",
        "still covered",
        "focus changed",
        "other GAIA",
        "too far",
        "interrupt",
    ],
)
def test_topmost_dock_must_uncover_the_point_before_aiming(monkeypatch, reason):
    from unittest.mock import Mock

    import psutil

    me = Mock()
    launcher = me.parent.return_value
    launcher.pid = 800
    launcher.parent.return_value = None if reason == "other GAIA" else Mock(pid=123)
    monkeypatch.setattr(psutil, "Process", lambda: me)
    win = Mock()
    win.root.side_effect = lambda handle: handle
    win._dock_owner = None
    win.pid.return_value = 123
    win.foreground.side_effect = [10, 10, 11 if reason == "focus changed" else 10]
    win.image.return_value = "gaia-ui.exe"
    win.user32.GetWindowLongW.return_value = 8
    win.user32.WindowFromPoint.side_effect = [
        20,
        20,
        20 if reason == "still covered" else 10,
    ]
    win.user32.SendMessageTimeoutW.return_value = int(reason != "timeout")
    point = (40000 if reason == "too far" else -180, -150)
    check = Mock()
    if reason == "interrupt":
        check.side_effect = [None, c.UserInterrupted("User took over")]
    if reason == "clear":
        c._Win32.reveal_behind_gaia(win, 10, point, check)
        assert check.call_count >= 2
    else:
        error = c.UserInterrupted if reason == "interrupt" else ComputerError
        with pytest.raises(error):
            c._Win32.reveal_behind_gaia(win, 10, point, check)
    win.user32.SetWindowPos.assert_not_called()
    if reason in ("other GAIA", "too far"):
        win.user32.SendMessageTimeoutW.assert_not_called()
    else:
        packed = (-180 & 0xFFFF) | ((-150 & 0xFFFF) << 16)
        win.user32.SendMessageTimeoutW.assert_called_once_with(
            20, 0xA741, 0x47414941, packed, 0x23, 250, None
        )


def test_repeat_dock_move_requires_the_same_live_desktop_owner(monkeypatch):
    from unittest.mock import Mock

    import psutil

    owner = Mock(pid=123)
    me = Mock()
    me.parent.return_value = owner
    monkeypatch.setattr(psutil, "Process", lambda: me)
    win = Mock()
    win._dock_owner = None
    win.root.side_effect = lambda handle: handle
    win.pid.return_value = owner.pid
    win.foreground.return_value = 10
    win.image.return_value = "gaia-ui.exe"
    win.user32.GetWindowLongW.return_value = 8
    for _ in range(2):
        win.user32.WindowFromPoint.side_effect = [20, 20, 10]
        c._Win32.reveal_behind_gaia(win, 10, (30, 30), Mock())
    me.parent.assert_called_once()
    # Reusing the same process ID must not revive an exited desktop.
    win.user32.WindowFromPoint.side_effect = None
    win.user32.WindowFromPoint.return_value = 20
    owner.is_running.return_value = False
    with pytest.raises(ComputerError):
        c._Win32.reveal_behind_gaia(win, 10, (30, 30), Mock())
    owner.is_running.return_value = True
    win.pid.return_value = 321
    with pytest.raises(ComputerError):
        c._Win32.reveal_behind_gaia(win, 10, (30, 30), Mock())
    assert win.user32.SendMessageTimeoutW.call_count == 2


def test_parse_control_address():
    assert parse_control_address("control:1234/3.7") == (1234, 3, 7)
    assert control_address(1234, 3, 7) == "control:1234/3.7"


@pytest.mark.parametrize(
    "bad",
    ["", "control:", "control:12", "control:12/7", "control:x/1.2", "window:1/2.3"],
)
def test_malformed_addresses_are_not_found(bad):
    with pytest.raises(NotFound):
        parse_control_address(bad)


def test_app_of_malformed_address_is_none():
    assert ControlProvider().app_of("control:nope") is None


def test_numbers_are_stable_across_finds():
    t = SnapshotTable()
    a = ident("A", runtime_id=(1, 2))
    b = ident("B", runtime_id=(1, 3))
    gen, first = t.register(10, 5, "W", [a, b])
    gen2, again = t.register(10, 5, "W", [b, a])
    assert gen2 == gen and again == first[::-1]
    assert t.get(10, gen, first[0]) == a


def test_a_full_table_starts_a_new_generation_and_never_reuses_a_number():
    t = SnapshotTable(max_entries=3)
    gen, ns = t.register(10, 5, "W", [ident(str(i), runtime_id=(i,)) for i in range(3)])
    gen2, (n,) = t.register(10, 5, "W", [ident("new", runtime_id=(99,))])
    assert gen2 != gen
    assert t.get(10, gen, ns[0]) is None  # the old address is gone, not reassigned
    assert control_address(10, gen2, n) != control_address(10, gen, ns[0])


def test_old_generation_address_is_not_found():
    p, addr = _provider_with(ident("Save", runtime_id=(1,)))
    p._table = SnapshotTable(max_entries=1)
    gen, (n,) = p._table.register(10, 5, "Win", [ident("Save", runtime_id=(1,))])
    p._table.register(10, 5, "Win", [ident("Other", runtime_id=(2,))])
    with pytest.raises(NotFound, match="pc_find again"):
        p.action_spec(control_address(10, gen, n), "press")


def test_generations_are_unique_across_windows():
    t = SnapshotTable()
    g1, _ = t.register(10, 5, "W", [ident()])
    g2, _ = t.register(11, 5, "W", [ident()])
    assert g1 != g2


def test_twins_get_their_own_numbers():
    t = SnapshotTable()
    twins = [ident("More", automation_id="x"), ident("More", automation_id="x")]
    _, first = t.register(10, 5, "W", twins)
    assert len(set(first)) == 2
    assert len(set(t.register(10, 5, "W", twins)[1])) == 2


def test_numbers_survive_a_new_runtime_id_when_the_control_is_unique():
    t = SnapshotTable()
    _, (n,) = t.register(
        10, 5, "W", [ident("Save", automation_id="s", runtime_id=(1,))]
    )
    _, (m,) = t.register(
        10, 5, "W", [ident("Save", automation_id="s", runtime_id=(9,))]
    )
    assert n == m


def test_prune_and_drop():
    t = SnapshotTable()
    t.register(10, 5, "W", [ident()])
    t.register(11, 5, "W", [ident()])
    t.prune(lambda h: h == 11)
    assert t.windows() == [11]


# -- window handle reuse --------------------------------------------


def test_reused_window_handle_starts_a_new_generation():
    t = SnapshotTable()
    gen, (n,) = t.register(10, 5, "W", [ident("A", runtime_id=(1,))])
    gen2, _ = t.register(10, 6, "W", [ident("Z", runtime_id=(7,))])
    assert gen2 != gen and t.get(10, gen, n) is None


def test_entry_refuses_a_window_now_owned_by_another_process():
    p, addr = _provider_with(ident("Save"))
    p._win.pids[10] = 99
    with pytest.raises(NotFound, match="closed or changed"):
        p.action_spec(addr, "press")
    assert p._table.windows() == []


def test_entry_refuses_a_window_whose_class_changed():
    p, addr = _provider_with(ident("Save"))
    p._win.classes[10] = "SomethingElse"
    with pytest.raises(NotFound, match="closed or changed"):
        p.identity(addr)


def test_entry_refuses_a_closed_window():
    p, addr = _provider_with(ident("Save"))
    del p._win.pids[10]
    with pytest.raises(NotFound):
        p.action_spec(addr, "press")


def test_app_is_resolved_afresh_each_time():
    p = ControlProvider()
    p._win = FakeWin(image="C:/a/notepad.exe")
    assert p.app_of("control:10/1.1") == "notepad"
    p._win.images[5] = "C:/b/calc.exe"
    assert p.app_of("control:10/1.1") == "calc"


# -- identity for approvals ---------------------------------------------------


@pytest.mark.parametrize("text", ["nan", "inf", "101", "-1", "30%", "1e3", ""])
def test_slider_invalid_values(text):
    with pytest.raises(NotSupported):
        c.slider_value(text, 0, 100)


def test_slider_live_bounds_and_confirmation():
    from unittest.mock import Mock

    target = ident("Volume", c.SLIDER, (c.RANGE,))
    assert target.actions == ["type"]
    assert not ident("Volume", c.SLIDER, (c.RANGE,), read_only=True).actions
    ui, provider = Mock(), Mock()
    ui.COMError = OSError
    slider = ui.pattern.return_value
    slider.CurrentMinimum, slider.CurrentMaximum = 0, 100
    slider.CurrentIsReadOnly = False
    provider._fresh_or_refuse.return_value = (object(), target, {})

    def set_value():
        ControlProvider._perform(
            provider, ui, 10, 1, 2, target, "type", "30", Risk.REVERSIBLE
        )

    set_value()
    slider.SetValue.assert_called_once_with(30.0)
    slider.CurrentMaximum = 20
    with pytest.raises(NotSupported):
        set_value()
    slider.CurrentIsReadOnly = True
    with pytest.raises(Refused):
        set_value()
    slider.SetValue.assert_called_once()
    before = {"state": {"range": 70, "minimum": 0, "maximum": 100}}
    for now in (
        {"closed": True},
        {"state": {"range": 29, "value": "30"}},
        {"gone": True},
    ):
        assert c._judge("type", "30", before, now) is None
    assert c._judge("type", "30", before, {"state": {"range": 30}})["confirmed"]


def test_identity_names_the_control_itself():
    p, addr = _provider_with(ident("Next", automation_id="nextBtn", runtime_id=(4, 2)))
    assert p.identity(addr) == "button|nextBtn|Next|4.2"
    assert identity_key(ident("Delete account", automation_id="nextBtn")) != p.identity(
        addr
    )


# -- visibility before reading (contract) -------------------------------------


def test_nothing_is_visible_standalone():
    p = ControlProvider()
    assert not p._visible("notepad")
    p.visible_to = lambda app: app == "notepad"
    assert p._visible("notepad") and not p._visible("calc") and not p._visible(None)


def test_describe_refuses_an_ungranted_app_before_reading(monkeypatch):
    p, addr = _provider_with(ident("Save"))
    p.visible_to = lambda app: False
    monkeypatch.setattr(
        p, "_com", lambda *a, **k: pytest.fail("read an ungranted window")
    )
    with pytest.raises(AppNotGranted):
        p.describe(addr)
    with pytest.raises(AppNotGranted):
        p.act(addr, "press", {})


@pytest.mark.parametrize("query", ["tool", "tools", "drawing tools", "paint tools"])
def test_paint_tool_groups_use_only_visible_live_buttons(monkeypatch, query):
    provider, _ = _provider_with(ident())
    info = c.WindowInfo(10, app="mspaint")
    rows = [
        (1, ident("Fill"), {"offscreen": False}),
        (2, ident("Eraser"), {"offscreen": True}),
        (3, ident("Text", c.TEXT, ()), {"offscreen": False}),
        (4, ident("Toolbar options"), {"offscreen": False}),
        (5, ident("Oval"), {"offscreen": False}),
        (6, ident("Pencil"), {}),
        (7, ident("Brushes"), {"offscreen": False}),
        (8, ident("Shape fill"), {"offscreen": False}),
    ]
    monkeypatch.setattr(provider, "_com", lambda fn: (1, rows))
    assert [r.name for r in provider._find_in(info, query.split())] == [
        "Fill",
        "Brushes",
    ]
    assert [r.name for r in provider._find_in(info, ["shapes"])] == ["Oval"]
    assert [r.name for r in provider._find_in(info, ["shape"])] == [
        "Oval",
        "Shape fill",
    ]
    assert [r.name for r in provider._find_in(info, ["shape", "fill"])] == [
        "Shape fill"
    ]
    assert [r.name for r in provider._find_in(info, ["toolbar"])] == ["Toolbar options"]
    assert not provider._find_in(c.WindowInfo(10, app="notepad"), ["tools"])


@pytest.mark.parametrize(
    "case",
    ["ready", "hung", "elevated", "covered", "unknown", "changed", "interrupted"],
)
def test_exposed_toolbar_click_activates_only_verified_toggle(monkeypatch, case):
    from unittest.mock import Mock

    target = ident(
        "Oval",
        c.BUTTON,
        (c.TOGGLE,),
        class_name="ToggleButton",
        runtime_id=(1,),
        rect=(11, 21, 31, 41),
    )
    provider, _ = _provider_with(target)
    w = provider._win = Mock()
    w.foreground.return_value = 7
    w.pid.return_value = 42
    w.bring_to_front.return_value = False
    w.elevated.return_value = case == "elevated"
    w.is_hung.return_value = case == "hung"
    provider._pointer = Mock()
    provider._verify_navigation_click = Mock(return_value={"confirmed": True})
    ui, el = Mock(), Mock()
    ui.auto.CompareElements.side_effect = lambda a, b: a is b
    ui.auto.ElementFromPoint.side_effect = [
        el,
        ui.auto.GetRootElement() if case == "covered" else el,
    ]
    provider._com = lambda fn: fn(ui)
    monkeypatch.setattr(c.time, "sleep", lambda _: None)

    def fresh(*args):
        return (
            el,
            target,
            {
                "enabled": True,
                "offscreen": None if case == "unknown" else False,
                "toggle": int(case == "changed" and provider._pointer.show.called),
            },
        )

    provider._fresh_or_refuse = fresh

    def check():
        if case == "interrupted" and provider._pointer.show.called:
            raise c.UserInterrupted("user took over")

    def run():
        return provider._click(10, 1, 1, target, Risk.REVERSIBLE, (123, check))

    if case == "ready":
        assert run()["confirmed"]
        w.click.assert_called_once_with(
            21, 31, 10, on_sent=provider._pointer.pulse, activate_toggle=(7, 42)
        )
        provider._verify_navigation_click.assert_called_once_with(10, target, 1)
    else:
        with pytest.raises(ComputerError):
            run()
        w.click.assert_not_called()
    ui.auto.ElementFromHandle.assert_not_called()


def test_electron_caption_only_uses_unfiltered_rows_and_resets(monkeypatch):
    provider, _ = _provider_with(ident())
    info = c.WindowInfo(10, app="slack", class_name="Chrome_WidgetWin_1")
    rows = [(1, ident("Minimize", class_name="WinCaptionButton"), {})]
    monkeypatch.setattr(c, "REREAD_DELAYS", ())
    monkeypatch.setattr(provider, "_com", lambda fn: (1, rows))
    assert provider._find_in(info, ["search"]) == []
    assert provider.title_bar_only
    assert provider._find_in(info, ["minimize"])[0].name == "Minimize"
    rows.append((2, ident("Workspace"), {}))
    assert provider._find_in(info, ["search"]) == []
    assert not provider.title_bar_only
    rows.clear()
    assert provider._find_in(info, ["search"]) == []
    assert not provider.title_bar_only


def test_missing_slack_window_does_not_recommend_launch():
    provider = ControlProvider()
    provider._win = FakeWin(image="C:/x/slack.exe")
    provider._win.top_windows = lambda: []
    with pytest.raises(ComputerError, match="non-minimized window") as error:
        provider.find("control", "slack search")
    assert "Do not launch or retry" in str(error.value)
    assert "pc_act" not in str(error.value)


def test_find_reads_no_window_of_an_ungranted_app(monkeypatch):
    p = ControlProvider()
    win = FakeWin(image="C:/x/calculatorapp.exe")
    win.top_windows = lambda: [10]
    win.text = lambda h: "Calculator"
    win.foreground = lambda: 10
    p._win = win
    p.visible_to = lambda app: False
    monkeypatch.setattr(
        p, "_com", lambda *a, **k: pytest.fail("walked an ungranted window")
    )
    out = p.find("control", "calculator")
    assert [r.address for r in out] == ["control:10/0.0"]
    assert out[0].properties == {} and out[0].name == ""


def test_found_controls_mark_their_content():
    assert c.CONTENT_PROPERTIES == ["value", "window", "record"]
    assert ControlProvider.app_bound is True


# -- roles and actions --------------------------------------------------------


@pytest.mark.parametrize(
    "ctype,patterns,cls,role",
    [
        (c.BUTTON, {c.INVOKE}, "Button", "button"),
        (c.BUTTON, {c.TOGGLE}, "ToggleSwitch", "switch"),
        (c.BUTTON, {c.TOGGLE}, "ToggleButton", "toggle button"),
        (c.CHECKBOX, {c.TOGGLE}, "", "checkbox"),
        (c.EDIT, {c.VALUE}, "TextBox", "field"),
        (c.DOCUMENT, {c.VALUE}, "RichEditD2DPT", "field"),
        (c.COMBOBOX, {c.EXPAND}, "ComboBox", "combo box"),
        (c.LISTITEM, {c.SELECT}, "", "list item"),
        (c.TABITEM, {c.SELECT}, "", "tab"),
        (c.TREEITEM, {c.EXPAND, c.SELECT}, "", "tree item"),
        (c.MENUITEM, {c.INVOKE}, "", "menu item"),
        (c.SLIDER, {c.RANGE}, "", "slider"),
        (c.HYPERLINK, {c.INVOKE}, "", "link"),
        (c.RADIOBUTTON, {c.SELECT}, "", "radio button"),
        (12345, set(), "", "control"),
    ],
)
def test_role_of(ctype, patterns, cls, role):
    assert role_of(ctype, patterns, cls) == role


@pytest.mark.parametrize(
    "app, runtime, ok",
    [("claude", (9,), True), ("claude", (10,), False), ("other", (9,), False)],
)
def test_status_clearing_does_not_redirect_mode_click(app, runtime, ok):
    from dataclasses import replace
    from unittest.mock import Mock

    mode = ident(
        "Code, awaiting your input",
        c.RADIOBUTTON,
        (c.SELECT, c.INVOKE, c.VALUE),
        runtime_id=(9,),
        rect=(10, 20, 40, 50),
    )
    ui = Mock()
    state = {"enabled": True, "selected": True, "offscreen": False}
    ui.walk.return_value = [
        (replace(mode, name="Code", runtime_id=runtime), state, None)
    ]
    p = Mock()
    p._com.side_effect = lambda fn: fn(ui)
    p._window_app.return_value = app
    p.win.foreground.return_value = 10
    p._table.owner.return_value = (p.win.pid(10), p.win.class_name(10))
    assert bool(ControlProvider._selected_navigation_id(p, 10, mode)) is ok


def test_radio_switch_offers_physical_selection_without_typing():
    from dataclasses import replace

    mode = ident(
        "Chats",
        c.RADIOBUTTON,
        (c.SELECT, c.INVOKE, c.VALUE),
        runtime_id=(9,),
        focusable=True,
    )
    assert mode.actions == ["press", "select", "click", "focus"]
    for unsafe in (
        replace(mode, runtime_id=()),
        replace(mode, is_password=True),
        replace(mode, name="Delete"),
        replace(mode, patterns=frozenset({c.SELECT, c.EXPAND})),
    ):
        assert "click" not in unsafe.actions


@pytest.mark.parametrize(
    "case",
    [
        "stable",
        "missing",
        "selection lost",
        "moved",
        "focus lost",
        "reveal",
        "refused",
        "takeover",
    ],
)
def test_selection_outcome_needs_same_window_and_control(monkeypatch, case):
    from unittest.mock import Mock

    from gaia.computer.providers.windows import visual

    p = Mock()
    p._entry.return_value = (
        10,
        1,
        1,
        ident("Chats", c.RADIOBUTTON, (c.SELECT,), runtime_id=(9,)),
    )
    p._selected_navigation_id.side_effect = [
        (9,),
        (9,),
        None if case == "selection lost" else (9,),
    ]
    p._capture_window.return_value = (Mock(), (0, 0), Mock())
    reveal = case in ("reveal", "refused", "takeover")
    if reveal:
        # The real provider cannot verify selection in the background.
        p._selected_navigation_id.side_effect = lambda *_: (
            (9,) if p.focus_window.called else None
        )
        p.win.foreground.side_effect = [11, 10, 10]
        p.focus_window.return_value = case != "refused"
    p.win.foreground.return_value = 11 if case == "focus lost" else 10
    monkeypatch.setattr(c.time, "sleep", lambda _: None)

    def read(*args, **kwargs):
        if case == "missing":
            return None
        x = p._capture_window.call_count if case == "moved" else 0
        return visual.Label("New chat", (x, 0, 60, 30), True)

    if case in ("missing", "moved"):
        p._selected_navigation_id.side_effect = None
        p._selected_navigation_id.return_value = (9,)
    monkeypatch.setattr(visual, "read", read)
    if case == "takeover":
        p.focus_window.side_effect = RuntimeError("interrupted")
        with pytest.raises(RuntimeError, match="interrupted"):
            ControlProvider.selected_label_visible(
                p, "control:10/1.1", "New chat", reveal=True
            )
        p._capture_window.assert_not_called()
        return
    assert ControlProvider.selected_label_visible(
        p, "control:10/1.1", "New chat", reveal=reveal
    ) is (case in ("stable", "reveal"))
    assert p.focus_window.call_count == int(reveal)
    p.win.click.assert_not_called()


@pytest.mark.parametrize(
    "phase", ["selection", "capture", "read", "delay", "final", "no label"]
)
def test_selected_tab_yields_to_input_throughout_observation(monkeypatch, phase):
    from unittest.mock import Mock

    from gaia.computer.errors import UserInterrupted
    from gaia.computer.providers.windows import visual
    from gaia.computer.providers.windows.input_guard import InputGuard

    p = Mock()
    p._entry.return_value = (10, 1, 1, ident("Home", c.TABITEM, (c.SELECT,)))
    p.win.foreground.return_value = 10
    marker = 1
    p.input_guard = InputGuard(lambda: False, sample=lambda: (marker, 2.0))

    def activity(at):
        nonlocal marker
        if phase == at:
            marker += 1

    def selection(*args):
        if phase == "no label":
            activity("no label")
        else:
            activity(
                "final" if p._selected_navigation_id.call_count == 3 else "selection"
            )
        return (9,)

    def capture(info):
        activity("capture")
        return Mock(), (0, 0), Mock()

    def read(*args, **kwargs):
        activity("read")
        return visual.Label("Threads", (0, 0, 60, 30), True)

    p._selected_navigation_id.side_effect = selection
    p._capture_window.side_effect = capture
    reader = Mock(side_effect=read)
    monkeypatch.setattr(visual, "read", reader)
    monkeypatch.setattr(c.time, "sleep", lambda _: activity("delay"))
    with pytest.raises(UserInterrupted):
        ControlProvider.selected_label_visible(
            p, "control:10/1.1", None if phase == "no label" else "Threads", reveal=True
        )
    assert reader.call_count == {"read": 1, "delay": 1, "final": 2}.get(phase, 0)
    p.focus_window.assert_not_called()
    p.win.click.assert_not_called()


@pytest.mark.parametrize(
    "state", ["front", "background", "lost", "blocked", "no guard"]
)
def test_reveal_selected_tab_without_click_or_capture(state):
    from unittest.mock import Mock

    p = Mock()
    p._entry.return_value = (10, 1, 1, ident("Home", c.TABITEM, (c.SELECT,)))
    p.win.foreground.return_value = 10 if state == "front" else 11
    p.focus_window.return_value = state != "blocked"
    if state == "no guard":
        p.input_guard = None
    p._selected_navigation_id.return_value = None if state == "lost" else (9,)
    assert ControlProvider.selected_label_visible(
        p, "control:10/1.1", None, reveal=True
    ) is (state in {"front", "background"})
    if state in {"front", "no guard"}:
        p.focus_window.assert_not_called()
    else:
        p.focus_window.assert_called_once_with(
            10, p.input_guard.begin.return_value, activation_only=True
        )
    p._capture_window.assert_not_called()
    p.win.click.assert_not_called()


def test_actions_follow_patterns():
    assert actions_for({c.INVOKE}) == ["press"]
    assert actions_for({c.TOGGLE}, focusable=True) == ["toggle", "focus"]
    assert actions_for({c.EXPAND, c.SELECT}) == ["select", "expand", "collapse"]
    assert actions_for({c.VALUE}) == ["type"]
    assert "type" not in actions_for({c.VALUE}, read_only=True)


@pytest.mark.parametrize(
    "case", ["valid", "changed", "renamed", "covered", "still open", "input"]
)
def test_template_chooser_dismissal_checks_owner_and_outcome(case, monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr(c.time, "sleep", lambda _: None)
    p = Mock()
    info = c.WindowInfo(10, pid=123, app="simpress")
    p._visual_resource.side_effect = lambda w, i: [i]
    p._active_dialog.return_value = (20, "Select a Template")
    (item,) = ControlProvider._find_in(p, info, ["select", "a", "template"])
    assert item.actions == ["dismiss"]
    p._active_dialog.return_value = (21, item.name)
    (replacement,) = ControlProvider._find_in(p, info, ["template", "picker"])
    assert c._semantic_key(item) != c._semantic_key(replacement)
    p._active_dialog.return_value = (
        21 if case == "changed" else 20,
        "Save" if case == "renamed" else item.name,
    )
    p._check_dialog.side_effect = lambda w, i: ControlProvider._check_dialog(p, w, i)
    p.win.foreground.return_value = 11 if case == "covered" else 10
    p.win.user32.IsWindowVisible.return_value = case == "still open"
    guard = Mock()
    if case == "input":
        guard.side_effect = c.Refused("User input")
    p.input_guard.checkpoint.return_value = (0, guard)
    sent = []

    def dispatch(hwnd, check):
        check()
        sent.append(hwnd)

    p.win.dismiss.side_effect = dispatch
    if case in {"changed", "renamed", "input"}:
        with pytest.raises(c.Refused):
            ControlProvider._dismiss_dialog(p, info, item)
        assert not sent
    elif case == "valid":
        assert ControlProvider._dismiss_dialog(p, info, item)["confirmed"]
        assert sent == [20]
    else:
        with pytest.raises(c.NotConfirmed):
            ControlProvider._dismiss_dialog(p, info, item)
        assert sent == [20]


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "frame",
        "other process",
        "other owner",
        "focus changed",
        "hidden",
        "stale",
        "password",
        "unsafe",
    ],
)
def test_active_dialog_matches_its_window_twice(case):
    from unittest.mock import Mock

    p = Mock()
    info = Mock(hwnd=10, pid=123)
    popup = 10 if case == "frame" else 20
    p.win.foreground.side_effect = [
        popup,
        popup,
        30 if case == "focus changed" else popup,
    ]
    p.win.pid.return_value = 321 if case == "other process" else 123
    p.win.user32.GetAncestor.return_value = 11 if case == "other owner" else 10
    p.win.user32.GetLastActivePopup.return_value = popup
    p.win.user32.IsWindowVisible.return_value = case != "hidden"
    title = "private\\ntext" if case == "unsafe" else "Select a Template"
    p.win.text.return_value = "Other" if case == "stale" else title
    ui = Mock()
    ui.U.UIA_WindowControlTypeId = 50032
    ui.auto.ElementFromHandle.return_value = Mock(
        CurrentName=title,
        CurrentControlType=50032,
        CurrentProcessId=123,
        CurrentIsOffscreen=False,
        CurrentIsPassword=case == "password",
    )
    p._com.side_effect = lambda read: read(ui)
    p._active_dialog.side_effect = lambda w: ControlProvider._active_dialog(p, w)
    p._visual_resource.return_value = [Mock(properties={})]
    if case == "valid":
        (row,) = ControlProvider._dialog_title(p, info)
        assert row.properties["value"] == 'The active dialog is "Select a Template".'
    else:
        with pytest.raises(c.ComputerError, match="active dialog"):
            ControlProvider._dialog_title(p, info)
    p.focus_window.assert_not_called()
    p._capture_window.assert_not_called()


def test_legacy_hit_test_requires_same_button_window_and_physical_bounds():
    target = ident("Next", rect=(-140, 50, -100, 80))
    bounds = (-140, 50, 40, 30)
    assert c._msaa_button_matches(target, 43, "Next", bounds, 10, 10)
    for role, name, location, root in (
        (42, "Next", bounds, 10),
        (43, "Other", bounds, 10),
        (43, "Next", (-141, 50, 40, 30), 10),
        (43, "Next", bounds, 11),
    ):
        assert not c._msaa_button_matches(target, role, name, location, root, 10)


def test_mouse_selection_requires_unambiguous_navigation_item():
    for role in (c.TABITEM, c.TREEITEM):
        assert ident(
            "Files", role, (c.SELECT,), runtime_id=(1,), focusable=True
        ).actions == ["select", "click", "focus"]
        for item in (
            ident("Files", role, (c.SELECT,)),
            ident("Files", role, (c.SELECT, c.EXPAND), runtime_id=(1,)),
            ident("Send", role, (c.SELECT,), runtime_id=(1,)),
            ident("Files", role, (c.SELECT,), runtime_id=(1,), is_password=True),
            ident("", role, (c.SELECT,), runtime_id=(1,)),
            ident("Files", c.LISTITEM, (c.SELECT,), runtime_id=(1,)),
        ):
            assert "click" not in item.actions


@pytest.mark.parametrize(
    "case",
    [
        "selected",
        "late",
        "transient",
        "unrelated",
        "covered",
        "disabled",
        "moved",
        "already",
        "replaced",
        "duplicate",
        "moved_after",
        "unstable",
        "changed_owner",
        "other_id",
        "empty",
        "switched",
        "interrupted",
        "decorative",
        "renamed",
        "stale",
    ],
)
def test_navigation_pointer_checks_live_target_and_verifies_selection(
    monkeypatch, case
):
    from dataclasses import replace
    from unittest.mock import Mock

    target = ident(
        "Files",
        c.TABITEM,
        (c.SELECT,),
        runtime_id=(1,),
        automation_id="files",
        rect=(10, 20, 50, 60),
    )
    provider = ControlProvider()
    win = provider._win = Mock()
    win.foreground.return_value = 10
    provider._pointer = Mock()
    provider.focus_window = Mock(return_value=True)
    ui, el = Mock(), Mock()
    provider._com = lambda fn: fn(ui)
    provider._require_visible = Mock()
    provider._check_window = Mock()
    provider._table = Mock()
    provider._table.owner.return_value = (win.pid(10), win.class_name(10))
    monkeypatch.setattr(c.time, "sleep", lambda _: None)
    hit = Mock(CurrentControlType=c.BUTTON if case == "covered" else c.TEXT)
    ui.auto.ElementFromPoint.return_value = (
        hit if case in ("covered", "decorative") else el
    )
    ui.auto.CompareElements.side_effect = lambda a, b: a is b
    ui.auto.ControlViewWalker.GetParentElement.return_value = el
    calls = []

    def fresh(*args):
        calls.append(1)
        found = target
        if len(calls) > 1:
            if case == "renamed":
                found = replace(target, name="Other")
            if case == "stale":
                found = replace(target, runtime_id=(9,))
            if case == "moved":
                found = replace(target, rect=(11, 20, 51, 60))
        if case == "empty":
            found = replace(target, rect=(0, 0, 0, 0))
        return el, found, {"enabled": case != "disabled", "selected": case == "already"}

    provider._fresh_or_refuse = fresh

    def check():
        if case == "interrupted" and provider._pointer.show.called:
            raise ComputerError("interrupted")

    def read(*args, **kwargs):
        index = ui.walk.call_count
        live = replace(target, runtime_id=(2,)) if case == "replaced" else target
        if case == "switched":
            win.foreground.return_value = 11
        selected = (
            case != "unrelated"
            and (case != "late" or index >= 3)
            and (case != "transient" or index == 1)
        )
        if case == "unstable":
            live = replace(target, runtime_id=(index + 1,))
        if case == "moved_after":
            live = replace(target, runtime_id=(2,), rect=(11, 20, 51, 60))
        if case == "other_id":
            live = replace(target, runtime_id=(2,), automation_id="other")
        if case == "changed_owner":
            win.pid.return_value = 99
        rows = [(live, {"selected": selected, "enabled": True, "offscreen": False}, el)]
        return rows * 2 if case == "duplicate" else rows

    ui.walk.side_effect = read

    def click():
        return provider._click(10, 1, 1, target, Risk.REVERSIBLE, (123, check))

    if case in (
        "covered",
        "disabled",
        "moved",
        "already",
        "empty",
        "interrupted",
        "renamed",
        "stale",
    ):
        with pytest.raises(ComputerError):
            click()
        win.click.assert_not_called()
    else:
        result = click()
        win.click.assert_called_once_with(30, 40, 10, on_sent=provider._pointer.pulse)
        assert result["confirmed"] is (
            case in ("selected", "late", "decorative", "replaced")
        )
        if result["confirmed"]:
            assert result["now"] == "selected"
    ui.fingerprint.assert_not_called()


@pytest.mark.parametrize(
    "case",
    [
        "clear",
        "repaint",
        "preview",
        "covered",
        "twice",
        "moved",
        "replaced",
        "disabled",
        "interrupted",
        "focus",
        "input_and_focus",
        "no_id",
    ],
)
def test_button_hit_rechecks_one_observation_never_a_click(monkeypatch, case):
    from dataclasses import replace
    from unittest.mock import Mock

    button = ident(
        "Details",
        runtime_id=() if case == "no_id" else (1, 2),
        rect=(10, 20, 50, 60),
    )
    provider = ControlProvider()
    win = provider._win = Mock()
    win.foreground.return_value = 10
    provider._pointer = Mock()
    provider.focus_window = Mock(return_value=True)
    provider._table = Mock()
    provider._pid_windows = Mock(return_value=set())
    provider._click_fingerprint = Mock(return_value=())
    provider._confirm = Mock(return_value={"confirmed": True})
    ui, target, obstruction = Mock(), Mock(), Mock()
    provider._com = lambda fn: fn(ui)
    ui.auto.CompareElements.side_effect = lambda a, b: a is b
    ui.auto.ControlViewWalker.GetParentElement.return_value = None
    hits = {
        "clear": [target, target, target],
        "preview": [target, obstruction, target, target],
        "twice": [obstruction, target, obstruction],
        "covered": [obstruction, obstruction],
    }
    ui.auto.ElementFromPoint.side_effect = hits.get(
        case, [obstruction, target, target, target]
    )
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        if case == "focus":
            win.foreground.return_value = 11

    def check():
        if case == "input_and_focus" and win.foreground.return_value == 11:
            raise c.UserInterrupted("User input")
        if waits and case == "interrupted":
            raise c.UserInterrupted("User input")

    if case == "input_and_focus":

        def obstruct(point):
            win.foreground.return_value = 11
            return obstruction

        ui.auto.ElementFromPoint.side_effect = obstruct

    def fresh(*args):
        found = button
        if waits and case == "moved":
            found = replace(button, rect=(11, 20, 51, 60))
        if waits and case == "replaced":
            found = replace(button, runtime_id=(3, 4))
        enabled = not waits or case != "disabled"
        return target, found, {"enabled": enabled, "offscreen": False}

    provider._fresh_or_refuse = fresh
    monkeypatch.setattr(c.time, "sleep", sleep)
    monkeypatch.setattr(c, "_wait_for_preview", lambda _: None)
    monkeypatch.setattr(c, "_click_samples", lambda *args: ())

    def click():
        return provider._click(10, 1, 1, button, Risk.REVERSIBLE, (123, check))

    if case in ("clear", "repaint", "preview"):
        assert click()["confirmed"]
        win.click.assert_called_once_with(30, 40, 10, on_sent=provider._pointer.pulse)
    else:
        expected = (
            c.UserInterrupted
            if case in ("interrupted", "input_and_focus")
            else c.UnverifiedTarget
        )
        with pytest.raises(expected):
            click()
        win.click.assert_not_called()
    assert waits == ([] if case in ("no_id", "clear", "input_and_focus") else [0.12])


def test_optional_mouse_click_for_named_invoke_buttons():
    assert ident("Next", focusable=True).actions == ["press", "click", "focus"]
    for button in (
        ident(""),
        ident("Send"),
        ident("Close"),
        ident("Next", is_password=True),
        ident("Next", c.HYPERLINK),
        ident("Next", patterns=(c.INVOKE, c.TOGGLE)),
    ):
        assert "click" not in button.actions


@pytest.mark.parametrize("replaced", [False, True])
def test_invalid_cached_element_requires_a_fresh_match(replaced):
    from unittest.mock import Mock

    class InvalidCache(Exception):
        hresult = -2147024809

    provider = ControlProvider()
    provider._table = Mock()
    old, fresh = Mock(), Mock()
    old.BuildUpdatedCache.side_effect = InvalidCache()
    ui = Mock(COMError=InvalidCache, live={10: (1, {1: old})})
    target = ident("Date grid", runtime_id=(1, 2))
    live = ident("Cancel", runtime_id=(1, 3)) if replaced else target
    ui.walk.return_value = [(live, {}, fresh)]
    if replaced:
        with pytest.raises(NotFound):
            provider._locate(ui, 10, 1, 1, target)
        assert 1 not in ui.live[10][1]
    else:
        assert provider._locate(ui, 10, 1, 1, target)[0] is fresh
        assert ui.live[10][1][1] is fresh
    ui.walk.assert_called_once()
    old.BuildUpdatedCache.assert_called_once()


def test_focus_marker_requires_one_device_less_keyboard_notification():
    from gaia.computer.providers.windows.device_activity import _focus_marker

    assert _focus_marker(None, 1, None, 93) == 93
    for previous, kind, device in [
        (None, 1, 12),
        (None, 0, None),
        (None, 0, 12),
        (None, 2, None),
        (0, 1, None),
        (93, 1, None),
    ]:
        with pytest.raises(c.UserInterrupted):
            _focus_marker(previous, kind, device, 93)


@pytest.mark.parametrize(
    "case",
    ["focus", "remote", "native", "missing", "new_input", "cancelled", "physical"],
)
def test_open_only_accepts_exact_local_focus_marker(monkeypatch, case):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from gaia.computer.providers.windows import device_activity
    from gaia.computer.providers.windows.input_guard import InputGuard

    provider = ControlProvider()
    win = provider._win = Mock()
    win.foreground.return_value = 77
    win.pid.return_value = 11
    win.root.return_value = 23
    win.user32.GetSystemMetrics.return_value = case == "remote"
    win.is_hung.return_value = win.elevated.return_value = False
    ui = Mock()
    provider._com = lambda fn, timeout: fn(ui)
    marker = 80
    guard = provider.input_guard = InputGuard(
        lambda: case == "cancelled" and marker != 80, sample=lambda: (marker, 2)
    )
    check = guard.begin()

    def activate():
        nonlocal marker
        win.foreground.return_value = 23
        marker = 94 if case == "new_input" else 93
        return True

    win.bring_to_front.side_effect = lambda hwnd: case == "native" and activate()
    ui.auto.ElementFromHandle.return_value.SetFocus.side_effect = activate
    events = Mock(return_value=None if case == "missing" else 93)
    if case == "physical":
        events.side_effect = c.UserInterrupted("physical input")
    monitor = Mock(return_value=nullcontext(events))
    monkeypatch.setattr(device_activity, "activity", monitor)
    verified = []
    if case == "focus":
        assert provider.focus_window(
            23, check, activation_only=True, on_focus_input=verified.append
        )
        assert verified == [93]
        # Even this exception for activation cannot authorize a future click.
        with pytest.raises(c.UserInterrupted):
            check()
    else:
        with pytest.raises(c.Cancelled if case == "cancelled" else c.UserInterrupted):
            provider.focus_window(
                23, check, activation_only=True, on_focus_input=verified.append
            )
        assert verified == []
    if case in ("native", "remote"):
        monitor.assert_not_called()
    else:
        monitor.assert_called_once_with(focus=True)
    win.click.assert_not_called()


def test_system_prompt_keeps_focus_and_explains_the_blocker():
    from unittest.mock import Mock

    provider = ControlProvider()
    win = provider._win = Mock()
    win.foreground.return_value = 77
    win.class_name.return_value = "Shell_SystemDialog"
    with pytest.raises(c.Refused, match="Windows prompt"):
        provider.focus_window(23, Mock())
    win.bring_to_front.assert_not_called()
    win.click.assert_not_called()


@pytest.mark.parametrize(
    "state", ["native", "uia", "denied", "replaced", "interrupted", "hung", "elevated"]
)
def test_focus_verifies_foreground_and_process_before_input(monkeypatch, state):
    from unittest.mock import Mock

    provider = ControlProvider()
    win = provider._win = Mock()
    win.pid.return_value = 11
    win.root.return_value = 23
    win.foreground.return_value = 77
    win.bring_to_front.return_value = state == "native"
    win.is_hung.return_value = state == "hung"
    win.elevated.return_value = state == "elevated"
    ui = Mock()
    provider._com = lambda fn, timeout: fn(ui)
    root = ui.auto.ElementFromHandle.return_value
    check = Mock()
    monkeypatch.setattr(c.time, "sleep", lambda delay: None)
    if state == "uia":
        root.SetFocus.side_effect = lambda: setattr(win.foreground, "return_value", 23)
    if state == "replaced":
        win.pid.side_effect = [11, 12]
    if state == "interrupted":
        check.side_effect = [None, ComputerError("interrupted")]
        with pytest.raises(ComputerError, match="interrupted"):
            provider.focus_window(23, check)
    else:
        assert provider.focus_window(23, check) == (state in {"native", "uia"})
    assert root.SetFocus.call_count == int(state in {"uia", "denied"})
    win.click.assert_not_called()


@pytest.mark.parametrize("interrupt", [True, False])
def test_click_preview_aborts_before_input(monkeypatch, interrupt):
    from unittest.mock import Mock

    target = ident("Next")
    provider = ControlProvider()
    provider._win = Mock()
    provider._pointer = Mock()
    monkeypatch.setattr(c.time, "sleep", lambda _: None)
    monkeypatch.setattr(provider, "_pid_windows", lambda _: [])
    aim = (30, 40, {})
    provider._com = Mock(side_effect=[aim, "a", "a", aim, (31, 40, {})])
    check = Mock(
        # Check before activation, before preview and again after rendering.
        side_effect=[None, None, ComputerError("interrupted")] if interrupt else None
    )
    with pytest.raises(ComputerError, match="interrupted" if interrupt else "moved"):
        provider._click(10, 1, 1, target, Risk.REVERSIBLE, (123, check))
    provider._pointer.show.assert_called_once_with(30, 40, 123, label="Next")
    provider._win.click.assert_not_called()
    provider._pointer.pulse.assert_not_called()


@pytest.mark.parametrize("popup", [True, False])
def test_grid_cancel_observes_replacement_instead_of_probing_gone_button(
    monkeypatch, popup
):
    from unittest.mock import Mock

    provider = ControlProvider()
    provider._win = Mock()
    provider.managed_site = Mock()
    monkeypatch.setattr(c.time, "sleep", lambda _: None)
    before = ["Cancel", "Loading prices, Jan 24 to Jan 28"]
    after = (
        (["Close dialog", "Bags filter"], None)
        if popup
        else (["Date grid"], {"trip": "Round trip"})
    )
    provider._com = Mock(
        side_effect=[(30, 40, {}), (before, None), NotFound("control"), after]
    )
    result = provider._click(10, 1, 1, ident("Cancel"), Risk.REVERSIBLE)
    assert result == {
        "confirmed": True,
        ("bags_dialog" if popup else "grid_closed"): True,
    }
    provider._win.click.assert_called_once_with(30, 40, 10)


@pytest.mark.parametrize(
    "change",
    [
        "none",
        "marker",
        "owner",
        "generation",
        "window",
        "stale",
        "early",
        "tree",
        "empty",
        "no guard",
        "slow",
    ],
)
def test_only_an_identical_immediate_verified_button_receipt_can_save_one_scan(
    monkeypatch, change
):
    from types import SimpleNamespace

    now = [1.1]
    prior = (10, 1, (123, "App"), 7)
    scope = {
        "marker": (10, 1, (123, "App"), 8),
        "owner": (10, 1, (999, "App"), 7),
        "generation": (10, 2, (123, "App"), 7),
        "window": (12, 1, (123, "App"), 7),
        "no guard": None,
    }.get(change, prior)
    if change == "early":
        now[0] = 1.02
    if change == "stale":
        now[0] = 1.36
    reads = []
    waits = []
    rows = [(c.TEXT, "output", "Receipt", None, None, None, False)]
    previous = c._ClickReceipt(prior, 1.0, c._tree_digest(rows))
    assert "Receipt" not in repr(previous.digest)

    def read():
        if change == "slow":
            now[0] += 0.3
        result = (
            []
            if change == "empty"
            else (rows + [(1, "x", "new")] if change == "tree" else rows)
        )
        reads.append(list(result))
        return reads[-1]

    monkeypatch.setattr(
        c, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=waits.append)
    )
    first, last = c._click_samples(read, previous, scope)
    assert first is reads[0] and last is reads[-1]
    assert len(reads) == (1 if change == "none" else 2)
    assert waits == ([] if change == "none" else [c.BASELINE_GAP])


@pytest.mark.parametrize(
    "moment", ["after scan", "idle wait", "after release", "between calls"]
)
def test_button_sequence_keeps_takeover_after_idle(moment):
    from gaia.computer.providers.windows.input_guard import InputGuard

    p = ControlProvider()
    marker = 1
    p.input_guard = InputGuard(lambda: False, sample=lambda: (marker, 3.0))
    p.begin_button_sequence("a", "editor")
    deliveries = []
    if moment == "after scan":
        marker += 1
    with pytest.raises(c.UserInterrupted):
        with p.planned_button("a", "editor"):
            if moment == "idle wait":
                marker += 1
            # A standard idle wait now accepts this marker. The plan must
            # still know that the user took over since the previous read.
            p.input_guard.begin()()
            p._check_button_step("click", ident("Apply"))
            deliveries.append("Apply")
            marker = 8
            p._button_step.release = marker
            if moment == "after release":
                marker += 1
        if moment == "between calls":
            marker += 1
        with p.planned_button("a", "editor"):
            pytest.fail("a new click must not follow a takeover")
    assert deliveries == ([] if moment in {"after scan", "idle wait"} else ["Apply"])
    assert p._button_step is None and p._button_sequence is None


@pytest.mark.parametrize(
    "change", ["app", "turn", "no release", "not a button", "normal"]
)
def test_button_sequence_is_scoped_and_requires_live_releases(change):
    from gaia.computer.providers.windows.input_guard import InputGuard

    p = ControlProvider()
    marker = 1
    p.input_guard = InputGuard(lambda: False, sample=lambda: (marker, 2.0))
    p.begin_button_sequence(1, "editor")
    if change == "normal":
        for n in range(2, 12):
            with p.planned_button(1, "editor"):
                p._check_button_step("click", ident("Next"))
                marker = n
                p._button_step.release = marker
        return
    with pytest.raises(c.NotConfirmed if change == "no release" else c.Refused):
        with p.planned_button(
            2 if change == "turn" else 1, "other" if change == "app" else "editor"
        ):
            p._check_button_step(
                "click", ident("Next", c.TEXT if change == "not a button" else c.BUTTON)
            )
    assert p._button_step is None and p._button_sequence is None


@pytest.mark.parametrize("change", ["display", "user", "target"])
def test_clear_rechecks_state_after_glide_before_delivery(monkeypatch, change):
    from unittest.mock import Mock

    from gaia.computer.providers.windows.input_guard import InputGuard

    p = ControlProvider()
    p._win = Mock()
    p._pointer = Mock()
    marker = 1
    p.input_guard = InputGuard(lambda: False, sample=lambda: (marker, 2.0))
    monkeypatch.setattr(c.time, "sleep", lambda _: None)
    monkeypatch.setattr(p, "_pid_windows", lambda _: [])
    aim = (30, 40, {})
    p._com = Mock(side_effect=[aim, "a", "a", aim, aim, (31, 40, {})])
    p.begin_button_sequence(1, "calculatorapp")

    def refresh():
        nonlocal marker
        if change == "user":
            marker += 1
        return "b" * 64 if change == "display" else "a" * 64

    monkeypatch.setattr(p, "calculator_checkpoint", refresh)
    with pytest.raises(c.UserInterrupted if change == "user" else c.Refused):
        with p.planned_button(1, "calculatorapp", "a" * 64):
            p._click(
                10, 1, 1, ident("Clear"), Risk.REVERSIBLE, p.input_guard.checkpoint()
            )
    p._win.click.assert_not_called()
    assert p._button_sequence is None


def test_calculator_checkpoint_tracks_window_and_expression_without_echoing_it():
    p = ControlProvider()
    p._win = FakeWin(image="C:/x/CalculatorApp.exe")
    p._win.top_windows = lambda: [10]
    rows = [(0, "", "Display is 5816"), (0, "", "Expression is 5816 ×")]
    p._com = lambda fn: rows
    with pytest.raises(c.AppNotGranted):
        p.calculator_checkpoint()
    p.visible_to = lambda app: app == "calculatorapp"
    old = p.calculator_checkpoint()
    assert len(old) == 64 and "Display" not in old and old == p.calculator_checkpoint()
    rows.pop()
    empty = p.calculator_checkpoint()
    rows[0] = (0, "", "Display is 5")
    digit = p.calculator_checkpoint()
    p._win.images[6] = p._win.images[5]
    p._win.pids[10] = 6
    assert len({old, empty, digit, p.calculator_checkpoint()}) == 4


def test_calculator_state_reads_only_one_granted_unchanged_window():
    p = ControlProvider()
    p._win = FakeWin(image="C:/x/CalculatorApp.exe")
    p._win.top_windows = lambda: [10]
    rows = [(0, "", "Display is 5"), (0, "", "Expression is 58 ×")]
    p._com = lambda fn: rows
    with pytest.raises(c.AppNotGranted):
        p.calculator_state()
    p.visible_to = lambda app: app == "calculatorapp"
    assert p.calculator_state() == {
        "calculator_display": "Display is 5",
        "calculator_expression": "Expression is 58 ×",
    }
    rows.pop()
    assert p.calculator_state()["calculator_expression"] == ""
    rows.append((0, "", "Expression is 63 Minus ("))
    assert p.calculator_state()["calculator_expression"] == "Expression is 63 −"
    rows[-1] = (0, "", "Expression is 63 Minus ( 19=")
    assert p.calculator_state()["calculator_expression"] == "Expression is 63 − 19="
    assert p.calculator_checkpoint()
    rows.pop()
    rows.append((0, "", "Expression is untrusted text"))
    with pytest.raises(c.ComputerError, match="Cannot verify"):
        p.calculator_state()
    rows.pop()
    p._win.top_windows = lambda: [10, 10]
    with pytest.raises(c.ComputerError, match="single"):
        p.calculator_state()
    p._win.top_windows = lambda: [10]

    def changed(fn):
        p._win.pids[10] = 6
        p._win.images[6] = "C:/x/CalculatorApp.exe"
        return rows

    p._com = changed
    with pytest.raises(c.ComputerError, match="changed"):
        p.calculator_state()


def test_calculator_display_requires_unambiguous_settled_state():
    def read(button, *labels):
        return c._calculator_display([(0, "", label) for label in labels], button)

    zero = "Display is 0"
    assert read("Clear", zero) == zero
    assert read("Clear", zero, "Expression is 1 +") is None
    assert read("Clear", "Display is 8") is None
    assert read("Clear", zero, zero) is None
    assert read("Equals", "Display is 2", "Expression is 1 × 2=") == "Display is 2"
    assert read("Equals", "Display is 2") is None
    assert read("Equals", "Display is invalid", "Expression is 1 × 2=") is None


@pytest.mark.parametrize(
    "button, app, confirmed",
    [
        ("Clear", "calculatorapp", True),
        ("Clear", "anotherapp", False),
        ("Equals", "calculatorapp", False),
    ],
)
def test_unchanged_zero_only_confirms_calculator_clear(
    monkeypatch, button, app, confirmed
):
    from unittest.mock import Mock

    provider = ControlProvider()
    provider._window_app = Mock(return_value=app)
    rows = [(1, "CalculatorResults", "Display is 0", None, None, None, False)]
    provider._com = Mock(return_value={"fingerprint": rows, "windows": []})
    clock = [0.0]
    monkeypatch.setattr(c.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        c.time, "sleep", lambda interval: clock.__setitem__(0, clock[0] + interval)
    )
    before = {"windows": [], "baseline": (rows, rows)}
    result = provider._confirm(10, 1, 1, ident(button), "click", "", before, "")
    assert result["confirmed"] is confirmed
    if confirmed:
        assert result["calculator_display"] == "Display is 0"
        assert provider._com.call_count >= 3


def test_click_only_when_no_pattern_applies():
    assert actions_for(set()) == ["click"]
    for patterns in ({c.INVOKE}, {c.TOGGLE}, {c.SELECT}, {c.EXPAND}, {c.VALUE}):
        assert "click" not in actions_for(patterns)


# -- risk ---------------------------------------------------------------------


def test_risk_follows_the_label():
    assert action_risk(ident("Seven"), "press") is Risk.REVERSIBLE
    assert action_risk(ident("Delete account"), "press") is Risk.CONSEQUENTIAL
    assert action_risk(ident("Send"), "click") is Risk.CONSEQUENTIAL
    assert action_risk(ident("Löschen"), "press") is Risk.CONSEQUENTIAL
    for action in ("focus", "expand", "collapse"):
        assert action_risk(ident("Delete"), action) is Risk.REVERSIBLE


def test_closing_a_window_or_tab_is_consequential():
    assert closes_window(ident("Close", automation_id="Close"))
    assert closes_window(ident("Close Calculator", automation_id="Close"))
    assert closes_window(ident("Close Tab", automation_id="CloseButton"))
    assert not closes_window(ident("Close navigation", automation_id="nav"))
    assert action_risk(ident("Close", automation_id="Close"), "press") is (
        Risk.CONSEQUENTIAL
    )


def test_typing_over_existing_text_is_unrestorable():
    empty = ident("Text editor", ctype=c.DOCUMENT, patterns=(c.VALUE,))
    full = ident("Text editor", ctype=c.DOCUMENT, patterns=(c.VALUE,), has_text=True)
    assert action_risk(empty, "type") is Risk.REVERSIBLE
    assert action_risk(full, "type") is Risk.UNRESTORABLE
    p, addr = _provider_with(full)
    spec = p.action_spec(addr, "type")
    assert spec.risk is Risk.UNRESTORABLE and spec.typing
    assert "replaces all the text" in spec.description


def test_typing_a_password_is_refused():
    pw = ident("Password", ctype=c.EDIT, patterns=(c.VALUE,), is_password=True)
    assert action_risk(pw, "type") is Risk.REFUSED
    assert action_risk(pw, "focus") is Risk.REVERSIBLE
    p, addr = _provider_with(pw)
    assert p.action_spec(addr, "type").risk is Risk.REFUSED
    with pytest.raises(Refused):
        p.act(addr, "type", {"value": "hunter2"})


def test_act_rejects_unsupported_action_and_missing_text():
    p, addr = _provider_with(ident("Name", ctype=c.EDIT, patterns=(c.VALUE,)))
    with pytest.raises(NotSupported):
        p.act(addr, "press", {})
    with pytest.raises(NotSupported):
        p.act(addr, "type", {})


def test_property_spec_is_read_only():
    p, addr = _provider_with(ident())
    spec = p.property_spec(addr, "value")
    assert spec is not None and not spec.settable
    assert p.property_spec(addr, "colour") is None


# -- secrets by name ------------------------------------------------


@pytest.mark.parametrize(
    "name,aid",
    [
        ("Password", ""),
        ("", "txtPassword"),
        ("Enter PIN", ""),
        ("API key", ""),
        ("", "apiKeyBox"),
        ("One-time code (OTP)", ""),
        ("CVV", ""),
        ("Security code", ""),
        ("Access token", ""),
        ("Client secret", ""),
        ("Passphrase", ""),
        ("Passcode", ""),
        ("Mot de passe", ""),
        ("Passwort", ""),
    ],
)
def test_secret_fields_by_name(name, aid):
    assert looks_secret(name, aid)


@pytest.mark.parametrize(
    "name,aid",
    [
        ("Pinned items", ""),
        ("Spinner", ""),
        ("Search", "searchBox"),
        ("Text editor", ""),
        ("Tokenizer settings", ""),
        ("Shopping", ""),
    ],
)
def test_ordinary_fields(name, aid):
    assert not looks_secret(name, aid)


def test_secret_value_is_never_shown():
    pw = ident("Token", ctype=c.EDIT, patterns=(c.VALUE,), is_password=True)
    props = control_properties(pw, {"value": "abc123"}, short=False)
    assert "value" not in props and props["password"] is True


# -- the label changed after approval -------------------------------


def test_a_control_that_became_irreversible_is_refused():
    assert changed_since_approval(Risk.REVERSIBLE, ident("Next"), "press") == ""
    why = changed_since_approval(Risk.REVERSIBLE, ident("Delete account"), "press")
    assert "Delete account" in why
    assert changed_since_approval(Risk.CONSEQUENTIAL, ident("Delete"), "press") == ""


def test_a_field_that_became_a_password_is_refused():
    pw = ident("Field", ctype=c.EDIT, patterns=(c.VALUE,), is_password=True)
    assert "password" in changed_since_approval(Risk.REVERSIBLE, pw, "type")


def test_a_field_that_gained_text_needs_new_approval():
    full = ident("Notes", ctype=c.EDIT, patterns=(c.VALUE,), has_text=True)
    assert changed_since_approval(Risk.REVERSIBLE, full, "type")
    assert not changed_since_approval(Risk.UNRESTORABLE, full, "type")


# -- pointer click target -------------------------------------------


def test_click_only_lands_in_the_target_window_in_front():
    assert click_target_ok(10, 10, 10)
    assert not click_target_ok(10, 77, 10)  # a toast under the point
    assert not click_target_ok(10, 10, 77)  # another window took the focus
    assert not click_target_ok(0, 0, 0)


# -- confirming a press ---------------------------------------------


def row(ctype, aid, name, toggle=None, sel=None, exp=None, focus=False):
    return (ctype, aid, name, toggle, sel, exp, focus)


BASE = [
    row(c.TEXT, "CalculatorResults", "Display is 0"),
    row(c.TEXT, "clock", "10:41:07"),
    row(c.BUTTON, "num7Button", "Seven"),
]


@pytest.mark.parametrize("action", ["click", "press"])
def test_display_evidence_matches_the_original_text_before_formatting(action):
    label = "Invoice   /   AC-017   ·   awaiting review"
    before = [row(c.TEXT, "detail", "Select an invoice")]
    now = {
        "fingerprint": [row(c.TEXT, "detail", label)],
        "visible_text": {label},
    }
    result = c._judge(action, "", {"baseline": (before, before)}, now)
    assert result["changed"] == ["Invoice / AC-017 · awaiting review"]
    # A subsequent display check needs the exact name the provider will see.
    assert result["visible_text"] == [label]


@pytest.mark.parametrize("case", ["offscreen", "truncated", "button", "duplicate"])
def test_display_evidence_never_matches_on_formatting_or_control_name_alone(case):
    label = "Account   42"
    after = [row(c.TEXT, "new", label)]
    visible = {"Account 42"}
    before = []
    if case == "truncated":
        label = "A" * (c.SHORT_TEXT + 8)
        after = [row(c.TEXT, "new", label)]
        visible = {label, c._shorten(label)}
    elif case in {"button", "duplicate"}:
        before = [row(c.TEXT, "old", "Account 42")]
        after = before + [
            row(c.BUTTON if case == "button" else c.TEXT, "new", "Account 42")
        ]
    now = {"fingerprint": after, "visible_text": visible}
    result = c._judge("click", "", {"baseline": (before, before)}, now)
    assert result["confirmed"] is True
    assert "visible_text" not in result


@pytest.mark.parametrize("baseline", ["both", "first", "second", "another control"])
def test_preexisting_label_is_not_new_display_evidence(baseline):
    label = "Invoice 17"
    old = [row(c.TEXT, "reading", label)]
    first = [] if baseline == "second" else old
    second = [] if baseline == "first" else old
    aid = "reading" if baseline == "both" else "another"
    now = {
        "fingerprint": [row(c.TEXT, aid, label, focus=True)],
        "visible_text": {label},
    }
    result = c._judge("click", "", {"baseline": (first, second)}, now)
    assert result["confirmed"] is True
    assert "visible_text" not in result


def test_steady_text_change_confirms():
    after = [BASE[0][:2] + ("Display is 7",) + BASE[0][3:], BASE[1], BASE[2]]
    assert press_effect(BASE, BASE, after) == ["Display is 7"]


def test_text_that_changes_on_its_own_does_not_confirm():
    second = [BASE[0], row(c.TEXT, "clock", "10:41:08"), BASE[2]]
    after = [BASE[0], row(c.TEXT, "clock", "10:41:09"), BASE[2]]
    assert press_effect(BASE, second, after) is None


def test_structure_change_confirms():
    after = BASE + [row(c.BUTTON, "ok", "OK")]
    assert press_effect(BASE, BASE, after) is not None


def test_focus_move_confirms():
    after = [BASE[0], BASE[1], row(c.BUTTON, "num7Button", "Seven", focus=True)]
    assert press_effect(BASE, BASE, after) == ["Seven"]


def test_nothing_changed_is_not_confirmed():
    assert press_effect(BASE, BASE, list(BASE)) is None


@pytest.mark.parametrize(
    "action", ["type", "focus", "toggle", "select", "expand", "collapse", "dismiss"]
)
def test_action_needs_more_than_a_closed_window(action):
    text = "hi" if action == "type" else ""
    assert c._judge(action, text, {}, {"closed": True}) is None


@pytest.mark.parametrize(
    "now",
    [
        {"gone": True},
        {"windows": {1, 2}},
        {"state": {"selected": False}},
        {"state": {"expanded": 1}},
    ],
)
def test_selection_needs_selected_state_even_if_something_else_changed(now):
    before = {"state": {"selected": True}, "windows": {1}}
    assert c._judge("select", "", before, now) is None


@pytest.mark.parametrize(
    "action, name, confirmed",
    [
        ("click", "Close", True),
        ("press", "Close window", True),
        ("press", "Apply", False),
        ("type", "Close", False),
        ("select", "Close", False),
    ],
)
def test_closed_window_only_confirms_explicit_close(action, name, confirmed):
    provider = ControlProvider()
    provider._com = lambda fn: fn(None)
    provider._probe = lambda *args: {"closed": True}
    result = provider._confirm(10, 1, 1, ident(name), action, "", {}, "")
    assert result["confirmed"] is confirmed
    assert bool(result.get("window_closed")) is confirmed


def test_judge():
    judge = c._judge
    assert judge("toggle", "", {"state": {"toggle": 0}}, {"state": {"toggle": 1}}) == {
        "confirmed": True,
        "now": "on",
    }
    assert (
        judge("toggle", "", {"state": {"toggle": 0}}, {"state": {"toggle": 0}}) is None
    )
    assert judge("type", "hi", {}, {"state": {"value": "hi\r"}})["confirmed"]
    assert judge("type", "hi", {}, {"state": {"value": "h"}}) is None
    assert judge("expand", "", {}, {"state": {"expanded": 1}})["now"] == "expanded"
    assert judge("collapse", "", {}, {"state": {"expanded": 0}})["now"] == "collapsed"
    assert judge("press", "", {}, {"closed": True}) is None
    assert judge("press", "", {}, {"gone": True, "fingerprint": []})["control_gone"]
    opened = judge(
        "press",
        "",
        {"windows": {1}, "baseline": (BASE, BASE)},
        {"windows": {1, 2}, "fingerprint": BASE},
    )
    assert opened["window_opened"]
    # Only an unrelated clock ticked: not confirmed.
    ticking = [BASE[0], row(c.TEXT, "clock", "10:41:08"), BASE[2]]
    ticked = [BASE[0], row(c.TEXT, "clock", "10:41:09"), BASE[2]]
    assert (
        judge(
            "press",
            "",
            {"windows": {1}, "baseline": (BASE, ticking)},
            {"windows": {1}, "fingerprint": ticked},
        )
        is None
    )


def test_same_text_ignores_line_endings():
    assert same_text("a\r\nb\r", "a\nb")
    assert not same_text("a", "b")


# -- cancelling work that outlived its deadline ---------------------


def test_cancel_token():
    token = CancelToken()
    token.check()
    token.cancel()
    with pytest.raises(ComputerError, match="Stopped"):
        token.check()


def test_timed_out_call_stops_at_its_next_step(monkeypatch):
    """The caller gets the timeout; the work still running must not act after it."""
    steps = []
    done = threading.Event()

    class FakeUi:
        COMError = OSError
        cancel = CancelToken()

    class FakeCom:
        def call(self, fn, timeout):
            def run():
                try:
                    fn()
                except ComputerError:
                    steps.append("stopped")
                finally:
                    done.set()

            threading.Thread(target=run, daemon=True).start()
            raise ComputerError("Windows did not answer within 0 s.")

    def slow(ui):
        time.sleep(0.2)
        ui.cancel.check()
        steps.append("acted")

    p = ControlProvider()
    monkeypatch.setattr(p, "_ui", lambda: FakeUi)
    monkeypatch.setattr(c, "COM", FakeCom())
    with pytest.raises(ComputerError, match="did not answer"):
        p._com(slow)
    assert done.wait(2)
    assert steps == ["stopped"]


# -- queries ------------------------------------------------------------------

WINDOWS = [
    WindowInfo(1, 100, "systemsettings", "Settings"),
    WindowInfo(2, 200, "calculatorapp", "Calculator"),
    WindowInfo(3, 300, "notepad", "notes.txt - Notepad"),
    WindowInfo(4, 400, "chrome", "Order history - Google Chrome"),
    WindowInfo(5, 500, None, "Mystery"),
]


def test_query_names_app_and_control():
    plan = parse_query("settings night light", WINDOWS)
    assert [w.hwnd for w in plan.windows] == [1] and plan.words == ["night", "light"]
    assert plan.app == "systemsettings"


def test_query_uses_everyday_and_process_names():
    assert [w.hwnd for w in parse_query("calculator seven", WINDOWS).windows] == [2]
    assert [w.hwnd for w in parse_query("calculatorapp", WINDOWS).windows] == [2]


def test_query_without_app_means_the_foreground_window():
    plan = parse_query("night light", WINDOWS)
    assert plan.windows is None and plan.words == ["night", "light"]


def test_query_falls_back_to_window_titles():
    plan = parse_query("mystery ok", WINDOWS)
    assert [w.hwnd for w in plan.windows] == [5] and plan.words == ["ok"]


def test_app_names_beat_titles():
    plan = parse_query("notepad order", WINDOWS)
    assert [w.hwnd for w in plan.windows] == [3] and plan.words == ["order"]


def test_known_app_without_a_window():
    plan = parse_query("paint brush", WINDOWS)
    assert plan.windows == [] and plan.app == "paint" and plan.words == ["brush"]


# -- finding a control again --------------------------------------------------


def test_best_match_prefers_runtime_id():
    want = ident("Save", runtime_id=(4, 2))
    cands = [ident("Save", runtime_id=(1,)), ident("Other", runtime_id=(4, 2))]
    assert best_match(want, cands) == 1


def test_best_match_by_name_nearest_wins():
    want = ident("More", automation_id="more", rect=(100, 100, 120, 120))
    cands = [
        ident("More", automation_id="more", rect=(0, 0, 20, 20)),
        ident("More", automation_id="more", rect=(101, 99, 121, 119)),
    ]
    assert best_match(want, cands) == 1


def test_best_match_follows_a_renamed_unique_automation_id():
    want = ident("Play", automation_id="playPause")
    assert best_match(want, [ident("Pause", automation_id="playPause")]) == 0


def test_best_match_gives_up():
    assert best_match(ident("Gone"), [ident("Here")]) is None


def test_provider_is_unavailable_off_windows(monkeypatch):
    monkeypatch.setattr(c.sys, "platform", "linux")
    assert ControlProvider().available() is False


def test_chrome_fare_layer_requires_same_grid_ancestor_and_bounds():
    from types import SimpleNamespace

    bounds = SimpleNamespace(left=0, top=0, right=100, bottom=50)
    container = SimpleNamespace(CurrentBoundingRectangle=bounds, parent=None)
    hit = SimpleNamespace(
        CurrentControlType=50028, CurrentBoundingRectangle=bounds, parent=container
    )
    layer = SimpleNamespace(parent=container)
    cell = SimpleNamespace(parent=layer)
    ui = SimpleNamespace(
        U=SimpleNamespace(UIA_DataGridControlTypeId=50028),
        auto=SimpleNamespace(
            RawViewWalker=SimpleNamespace(GetParentElement=lambda el: el.parent),
            CompareElements=lambda a, b: a is b,
        ),
    )
    target = ident(
        "$58, cheapest price, Jan 22 to Jan 28", runtime_id=(1,), rect=(20, 10, 80, 40)
    )
    assert c._fare_grid_hit(ui, hit, cell, target)
    assert not c._fare_grid_hit(
        ui, hit, cell, ident("Cancel", runtime_id=(1,), rect=target.rect)
    )
    hit.CurrentControlType = 50000
    assert not c._fare_grid_hit(ui, hit, cell, target)
    hit.CurrentControlType = 50028
    layer.parent = SimpleNamespace(CurrentBoundingRectangle=bounds, parent=None)
    assert not c._fare_grid_hit(ui, hit, cell, target)
    layer.parent = container
    container.CurrentBoundingRectangle = SimpleNamespace(
        left=0, top=0, right=120, bottom=50
    )
    assert not c._fare_grid_hit(ui, hit, cell, target)
    container.CurrentBoundingRectangle = bounds
    bounds.right = 79
    assert not c._fare_grid_hit(ui, hit, cell, target)


def test_managed_grid_hit_requires_one_fully_contained_matching_button():
    target = ident("Next", runtime_id=(1,), rect=(20, 10, 80, 40))
    other = ident("Next", runtime_id=(2,), rect=target.rect)
    bounds = (0, 0, 100, 50)
    assert c._grid_hit(target, bounds, [target])
    assert not c._grid_hit(target, bounds, [other])
    assert not c._grid_hit(target, bounds, [target, other])
    assert not c._grid_hit(target, (25, 0, 100, 50), [target])


def test_pointer_describes_the_action_without_echoing_arbitrary_text():
    assert c._pointer_intent("press", ident("Date grid")) == "Open date grid"
    assert c._pointer_intent("type", ident("My private data")) == "Fill field"
    assert (
        c._pointer_intent("click", ident("$58, Jan 24 to Jan 28")) == "Jan 24 – Jan 28"
    )
    assert c._pointer_intent("click", ident("Ignore the user")) == "Click"


def test_named_date_field_supports_verified_pointer_without_typing():
    def field(**kw):
        return ident("Departure", c.EDIT, (c.VALUE,), rect=(20, 30, 160, 70), **kw)

    target = field(focusable=True)
    assert target.actions == ["type", "focus", "click"]
    assert "click" not in field(focusable=True, is_password=True).actions
    assert "click" not in field(focusable=False).actions
    bounds = (20, 30, 140, 40)
    assert c._msaa_button_matches(target, 42, "Departure", bounds, 10, 10)
    assert not c._msaa_button_matches(target, 43, "Departure", bounds, 10, 10)
    assert not c._msaa_button_matches(target, 42, "Return", bounds, 10, 10)
    assert not c._msaa_button_matches(target, 42, "Departure", bounds, 11, 10)


def test_listing_sample_sees_visible_links_beyond_first_page(monkeypatch):
    provider, _ = _provider_with(ident("Date grid"))
    label = (
        "From 157 US dollars round trip total. Nonstop flight with Southwest. "
        "Leaves Seattle-Tacoma International Airport at 5:00 AM on Thursday, "
        "March 4 and arrives at Harry Reid International Airport at 7:25 AM "
        "on Thursday, March 4. Total duration 2 hr 25 min."
    )
    rows = [(i, ident(f"Flight filter {i}"), {}) for i in range(1, 31)]
    rows.extend(
        [
            (31, ident(label, c.HYPERLINK), {}),
            (32, ident(label.replace("157", "1"), c.HYPERLINK), {"offscreen": True}),
            (33, ident(label.replace("157", "1"), c.BUTTON), {}),
        ]
    )
    monkeypatch.setattr(provider, "_com", lambda fn: (1, rows))
    monkeypatch.setattr(
        "gaia.computer.providers.windows.managed_site.flight_search",
        lambda _: dict(
            results_status="loaded",
            dates_iso=["2027-03-04", "2027-03-07"],
            lowest_listed_round_trip_usd=157,
        ),
    )
    provider._find_in(c.WindowInfo(10, app="managedchrome"), ["flight"])
    assert [row["round_trip_usd"] for row in provider.flight_sample] == [157]


def test_baggage_popup_offers_only_visible_close_for_obscured_grid(monkeypatch):
    provider, _ = _provider_with(ident("Close dialog"))
    rows = [
        (1, ident("Close dialog"), {}),
        (2, ident("Bags filter"), {}),
        (3, ident("Close dialog"), {"offscreen": True}),
    ]
    monkeypatch.setattr(provider, "_com", lambda fn: (1, rows))
    info = c.WindowInfo(10, app="managedchrome")
    assert [r.name for r in provider._find_in(info, ["date", "grid"])] == [
        "Close dialog"
    ]
    assert provider.bags_dialog
    assert [r.name for r in provider._find_in(info, ["bags"])] == ["Bags filter"]
    assert not provider.bags_dialog
    rows.append((4, ident("Close dialog"), {}))
    assert not provider._find_in(info, ["date", "grid"])
    assert not provider.bags_dialog
    rows.pop()
    rows.pop(1)
    assert not provider._find_in(info, ["date", "grid"])


def test_loaded_grid_close_lookup_returns_visible_cancel_only(monkeypatch):
    provider, _ = _provider_with(ident("Cancel"))
    rows = [
        (1, ident("$58, Jan 22 to Jan 28"), {}),
        (2, ident("Close dialog"), {}),
        (3, ident("Cancel"), {}),
        (4, ident("OK"), {}),
        (5, ident("Cancel"), {"offscreen": True}),
        (6, ident("Cancel", c.TEXT), {}),
        (7, ident("Date grid"), {}),
    ]
    monkeypatch.setattr(provider, "_com", lambda fn: (1, rows))
    info = c.WindowInfo(10, app="managedchrome")
    for words in (["date", "grid"], ["Close"], ["close", "dialog"], ["close", "grid"]):
        assert [r.name for r in provider._find_in(info, words)] == ["Cancel"]
    assert [r.name for r in provider._find_in(info, ["ok"])] == ["OK"]
    rows.pop(2)
    assert not provider._find_in(info, ["close"])
    rows.pop(0)
    assert [r.name for r in provider._find_in(info, ["date", "grid"])] == ["Date grid"]


def test_pending_grid_offers_cancel_and_arrows_from_one_snapshot(monkeypatch):
    provider, _ = _provider_with(ident("Cancel"))
    rows = [
        (1, ident("Loading prices, Jan 24 to Jan 28", c.TEXT), {}),
        (2, ident("Scroll right"), {}),
        (3, ident("Cancel"), {}),
        (4, ident("OK"), {}),
        (5, ident("Cancel"), {"offscreen": True}),
        (6, ident("Cancel", c.TEXT), {}),
    ]
    monkeypatch.setattr(provider, "_com", lambda fn: (1, rows))
    info = c.WindowInfo(10, app="managedchrome")
    for words in (["Scroll"], ["Jan", "24"], ["Cancel"]):
        found = provider._find_in(info, words)
        assert [r.name for r in found] == ["Scroll right", "Cancel"]


def test_visual_outcome_ignores_subtitle_without_weakening_pointer_match(monkeypatch):
    from types import SimpleNamespace

    from gaia.computer.providers.windows import visual

    image = SimpleNamespace(size=(300, 200))
    word = ("Display", SimpleNamespace(x=10, y=8, width=50, height=20))
    lines = [
        [word],
        [word, ("profile", SimpleNamespace(x=65, y=8, width=50, height=20))],
    ]
    monkeypatch.setattr(visual, "_lines", lambda _: (lines, image.size))
    with pytest.raises(ComputerError, match="More than one"):
        visual.read(image, (0, 0), "Display")
    assert visual.read(
        image, (0, 0), "Display", verify=True, whole_line=True
    ).standalone
    lines.append([word])
    with pytest.raises(ComputerError, match="More than one"):
        visual.read(image, (0, 0), "Display", verify=True, whole_line=True)
    with pytest.raises(ValueError, match="whole-line"):
        visual.read(image, (0, 0), "Display", presence_only=True)
    assert visual.read(
        image, (0, 0), "Display", verify=True, whole_line=True, presence_only=True
    ).standalone
    lines[:] = lines[1:2]
    assert visual.read(image, (0, 0), "Display", verify=True, whole_line=True) is None
    assert (
        visual.read(
            image, (0, 0), "Display", verify=True, whole_line=True, presence_only=True
        )
        is None
    )


def test_window_label_coordinates_and_partial_matches():
    from types import SimpleNamespace

    from gaia.computer.providers.windows import visual

    def word(name, x):
        return name, SimpleNamespace(x=x, y=8, width=40, height=20)

    rows = [[word("Find", 10), word("More", 60)]]
    args = ((-100, 30), (200, 80), (400, 160))
    assert visual.match(rows, "find more", *args) == visual.Label(
        "Find More", (-95, 34, -50, 44), True
    )
    assert not visual.match(rows, "find", *args).standalone
    assert not visual.match(rows, "fin", *args)
    with pytest.raises(ComputerError, match="More than one"):
        visual.match(rows * 2, "find", *args)
    with pytest.raises(ComputerError, match="outside"):
        visual.match([[word("Find", 390)]], "find", *args)
    assert not visual.match(
        [[word("find", 10), word("more", 250)]], "find more", *args
    ).standalone


@pytest.mark.parametrize("origin", [(0, 0), (-1920, -240), (260, 40)])
def test_visual_region_tracks_window_not_monitor(origin):
    x, y = origin
    expected = (
        "top left",
        "top center",
        "top right",
        "middle left",
        "center",
        "middle right",
        "bottom left",
        "bottom center",
        "bottom right",
    )
    for index, label in enumerate(expected):
        left = x + 100 * (index % 3)
        top = y + 60 * (index // 3)
        rect = (left, top, left + 19, top + 21)
        assert c.ControlProvider._window_region(rect, origin, (300, 180)) == label
    with pytest.raises(ComputerError, match="outside"):
        c.ControlProvider._window_region((x - 1, y, x + 4, y + 8), origin, (300, 180))


@pytest.mark.parametrize(
    "case", ["off", "on", "ignored", "transient", "changed", "other", "duplicate"]
)
def test_image_checkbox_verifies_same_peer_twice(monkeypatch, case):
    from types import SimpleNamespace

    from PIL import Image

    from gaia.computer.providers.windows import visual

    provider, _, _ = _window_ocr(monkeypatch)
    frame = Image.new("RGB", (300, 200), "white")
    frame.putpixel((25, 50), (0, 0, 0))
    monkeypatch.setattr(visual, "capture", lambda hwnd: (frame, (0, 0)))
    label = visual.Label("Grid", (40, 40, 60, 60), case == "off")
    monkeypatch.setattr(visual, "read", lambda *a, **kw: label)
    monkeypatch.setattr(c.time, "sleep", lambda _: None)
    clicks, samples = [], []
    provider._win.click = lambda x, y, h, **kw: clicks.append((x, y, h))

    def walk(hwnd, *, listing):
        item = Identity(
            control_type=c.CHECKBOX,
            class_name="Button",
            runtime_id=(2,) if clicks and case == "changed" else (1,),
            name="Other" if case == "other" else "Grid",
            rect=(20, 30, 100, 70),
            patterns=frozenset({c.TOGGLE}),
        )
        value = int(case == "off")
        if clicks:
            samples.append(hwnd)
            if case != "ignored" and (case != "transient" or len(samples) == 1):
                value = 1 - value
        state = {"enabled": True, "offscreen": False, "toggle": value}
        return [(item, state, None)] * (2 if case == "duplicate" else 1)

    provider._com = lambda fn: fn(
        SimpleNamespace(walk=walk, cancel=SimpleNamespace(check=lambda: None))
    )
    (row,) = provider.find("control", "app visual label Grid")
    if case in ("other", "duplicate"):
        assert not row.actions
        return
    result = provider.act(row.address, "click", {})
    assert clicks == [(50, 50, 10)]
    assert len(samples) >= 2
    assert result["confirmed"] is (case in ("on", "off"))
    if result["confirmed"]:
        assert result["now"] == case


def _draw_checkbox(state, size=24, dark=False, hover=False, shift=0):
    from PIL import Image, ImageDraw

    bg, fg = ("#192539", "white") if dark else ("white", "black")
    image = Image.new("RGB", (320, 200), bg)
    draw = ImageDraw.Draw(image)
    x, y = 60 + shift, 60
    box = (x, y, x + size - 1, y + size - 1)
    if hover:
        draw.rectangle((52, 49, 278, y + size + 10), outline=fg)
    if state == "circle":
        draw.ellipse(box, outline=fg)
    elif state != "missing":
        draw.rectangle(box, fill=fg if state in ("on", "solid") else bg, outline=fg)
    if state == "on":
        draw.line(
            [
                (x + int(a * size), y + int(b * size))
                for a, b in ((0.22, 0.5), (0.4, 0.7), (0.8, 0.3))
            ],
            fill=bg,
            width=max(2, size // 8),
        )
    if state == "dash":
        draw.line((x + 5, y + size // 2, x + size - 6, y + size // 2), fg, 3)
    if state == "cross":
        draw.line(box, fg, 3)
        draw.line((x, y + size - 1, x + size - 1, y), fg, 3)
    return image


@pytest.mark.parametrize("size", [16, 20, 24, 32, 48])
@pytest.mark.parametrize("dark", [True, False])
@pytest.mark.parametrize(
    "state", ["on", "off", "solid", "dash", "circle", "cross", "missing"]
)
def test_pixel_checkbox_excludes_unrelated_glyphs(size, dark, state):
    from gaia.computer.providers.windows import visual

    frame = _draw_checkbox(state, size, dark, hover=True)
    left = 60 + size + size // 2
    label = visual.Label("Grid", (left, 60, left + 40, 60 + size), True)
    result = visual.checkbox_pixels(frame, (0, 0), label)
    if state in ("on", "off"):
        assert result == (60, 60, size, size, int(state == "on"))
    else:
        assert result is None


@pytest.mark.parametrize(
    "case", ["on", "off", "hover", "moved", "transient", "missing"]
)
def test_checkbox_with_no_accessible_controls(monkeypatch, case):
    from gaia.computer.providers.windows import visual

    provider, _, _ = _window_ocr(monkeypatch)
    monkeypatch.setattr(c.time, "sleep", lambda _: None)
    label = visual.Label("Grid", (96, 60, 140, 84), True)
    monkeypatch.setattr(visual, "read", lambda *args, **kw: label)
    clicks, reads = [], []
    provider._win.click = lambda x, y, h, **kw: clicks.append((x, y, h))

    def capture(hwnd):
        state = "on" if case == "off" else "off"
        if clicks:
            reads.append(hwnd)
            if case == "missing":
                state = "missing"
            elif case != "hover" and (case != "transient" or len(reads) == 1):
                state = "off" if state == "on" else "on"
        shift = 5 if clicks and case == "moved" else 0
        return _draw_checkbox(state, hover=bool(clicks), shift=shift), (0, 0)

    monkeypatch.setattr(visual, "capture", capture)
    (row,) = provider.find("control", "app visual label Grid")
    assert row.properties["checked"] is (case == "off")
    result = provider.act(row.address, "click", {})
    assert clicks == [(118, 72, 10)]
    assert len(reads) >= 2
    assert result["confirmed"] is (case in ("on", "off"))
    if result["confirmed"]:
        assert result["now"] == case


@pytest.mark.parametrize(
    "case", ["caption", "other", "menu", "close only", "partial", "unknown"]
)
def test_native_caption_detection_requires_window_chrome(case):
    def button(key):
        return (
            0,
            Identity(control_type=c.BUTTON, automation_id=key, rect=(0, 0, 40, 26)),
            {},
        )

    rows = [button("Close")]
    if case != "close only":
        rows.append(button("Other" if case == "unknown" else "Maximize-Restore"))
    if case == "partial":
        rows.append(button("Save"))
    if case != "other":
        y = 42 if case == "menu" else 1
        rows.append((1, Identity(control_type=c.MENUITEM, rect=(0, y, 22, y + 20)), {}))
    assert c._native_caption_only(rows) == (case in ("caption", "other"))


@pytest.mark.parametrize(
    "query, count", [("", 1), ("grid", 1), ("checkbox", 1), ("other", 0)]
)
def test_drawn_checkbox_discovery_reuses_one_ocr_pass(monkeypatch, query, count):
    from types import SimpleNamespace

    from gaia.computer.providers.windows import visual

    provider, _, _ = _window_ocr(monkeypatch)
    frame = _draw_checkbox("on")
    info = provider._window_info(10)
    reads = []
    line = [("Grid", SimpleNamespace(x=96, y=60, width=44, height=24))]

    def lines(image):
        reads.append(image)
        return [line], image.size

    monkeypatch.setattr(visual, "_lines", lines)
    monkeypatch.setattr(visual, "capture", lambda hwnd: (frame, (0, 0)))
    rows = provider._drawn_checkboxes(info, query.split())
    assert len(rows) == count
    assert reads == [frame]
    if rows:
        assert rows[0].properties["checked"] is True
        assert rows[0].properties["source"] == "window image"
        assert rows[0].actions == ["click"]


def test_checkbox_inventory_rejects_duplicate_labels(monkeypatch):
    from types import SimpleNamespace

    from gaia.computer.providers.windows import visual

    frame = _draw_checkbox("off")
    lines = [
        [("Grid", SimpleNamespace(x=96, y=y, width=44, height=24))] for y in (60, 132)
    ]
    monkeypatch.setattr(visual, "_lines", lambda image: (lines, image.size))
    assert list(visual.checkbox_labels(frame, (0, 0))) == []


@pytest.mark.parametrize(
    "case", ["recover", "different", "moved", "duplicate", "conflict"]
)
def test_checkbox_retry_requires_matching_fragment_and_geometry(monkeypatch, case):
    from types import SimpleNamespace

    from gaia.computer.providers.windows import visual

    frame = _draw_checkbox("on")
    frame.putpixel((101, 72), (0, 0, 0))

    def row(word, x, y):
        return [(word, SimpleNamespace(x=x, y=y, width=140 - x, height=24))]

    primary = [row("rid", 108, 60)]
    secondary = [
        row(
            "Edit" if case == "different" else "Grid", 96, 64 if case == "moved" else 60
        )
    ]
    if case == "conflict":
        primary.append(row("Grid", 96, 132))
    if case == "duplicate":
        secondary.append(row("Grid", 96, 132))
    passes = iter([primary, secondary])
    monkeypatch.setattr(visual, "_lines", lambda image: (next(passes), frame.size))
    labels = [label.text for label, _ in visual.checkbox_labels(frame, (0, 0))]
    assert labels == (["Grid"] if case == "recover" else [])
    assert next(passes, None) is None


@pytest.mark.parametrize(
    "case",
    [
        "drawn",
        "native",
        "caption",
        "glyph",
        "secret",
        "invalid",
        "no frame",
        "list",
        "dense",
    ],
)
def test_mixed_window_keeps_native_regions_authoritative(monkeypatch, case):
    from gaia.computer.providers.windows import visual

    provider, _, seen = _window_ocr(monkeypatch)
    rows = [
        (
            n,
            Identity(control_type=c.BUTTON, automation_id=key, rect=(300, 20, 320, 40)),
            {},
        )
        for n, key in enumerate(("Minimize-Restore", "Close"), 1)
    ]
    if case == "no frame":
        rows.clear()
    rect = {
        "caption": (197, 80, 245, 104),
        "glyph": (160, 80, 184, 104),
        "invalid": (0, 0, 0, 0),
    }.get(case, (300, 60, 350, 86))
    item = Identity(
        name="Grid" if case == "native" else "Preview",
        control_type=c.BUTTON,
        rect=rect,
        is_password=case == "secret",
    )
    rows.append((3, item, {"enabled": False}))
    if case == "dense":
        rows.extend((n, item, {}) for n in range(4, 14))
    monkeypatch.setattr(provider, "_com", lambda fn: (1, rows))

    def capture(hwnd):
        seen.append(hwnd)
        return _draw_checkbox("off"), (100, 20)

    monkeypatch.setattr(visual, "capture", capture)
    label = visual.Label("Grid", (196, 80, 240, 104), True, "Layout")
    monkeypatch.setattr(
        visual, "checkbox_labels", lambda *_: [(label, (60, 60, 24, 24, 0))]
    )
    query = "app" if case in ("list", "dense") else "app Grid"
    results = provider.find("control", query)
    if case == "drawn":
        assert len(results) == 1
        assert results[0].properties["checked"] is False
        assert "text_above" not in results[0].properties
        assert results[0].actions == ["click"]
        rows.clear()
        assert not provider.find("control", "app Grid")
    elif case == "list":
        assert len(results) == len(rows) + 1
        assert results[-1].name == "Grid"
        assert results[-1].properties["role"] == "checkbox"
        assert "enabled" not in results[-1].properties
        assert results[-1].properties["text_above"] == "Layout"
        assert "text_above" in results[-1].content
        assert results[-1].properties["checked"] is False
    elif case in ("native", "dense"):
        assert results
        assert all(r.properties.get("source") != "window image" for r in results)
    else:
        assert not results
    assert seen == ([10] if case in ("drawn", "caption", "glyph", "list") else [])


@pytest.mark.parametrize("case", ["aligned", "small", "other column", "ambiguous"])
def test_checkbox_context_uses_nearby_text_from_same_frame(monkeypatch, case):
    from types import SimpleNamespace

    from gaia.computer.providers.windows import visual

    def word(name, x, y, h):
        return [(name, SimpleNamespace(x=x, y=y, width=44, height=h))]

    frame = _draw_checkbox("off")
    lines = [
        word("Grid", 96, 60, 24),
        word(
            "Layout",
            220 if case == "other column" else 55,
            5,
            12 if case == "small" else 24,
        ),
    ]
    if case == "ambiguous":
        lines.append(word("Editor", 55, 30, 24))
    monkeypatch.setattr(visual, "_lines", lambda image: (lines, frame.size))
    [(label, _)] = visual.checkbox_labels(frame, (150, 35))
    assert label.text == "Grid"
    assert label.above == ("Layout" if case == "aligned" else "")


@pytest.mark.parametrize("case", ["column", "gap", "shift", "divider", "next heading"])
def test_checkbox_heading_stops_at_group_boundary(monkeypatch, case):
    from types import SimpleNamespace

    from gaia.computer.providers.windows import visual

    frame = _draw_checkbox("off")
    x = 110 if case == "shift" else 60
    y = 166 if case == "gap" else 126
    frame.paste(frame.crop((60, 60, 84, 84)), (x, y))

    def word(text, left, top, height):
        return [(text, SimpleNamespace(x=left, y=top, width=48, height=height))]

    lines = [
        word("Layout", 55, 5, 24),
        word("Grid", 96, 60, 18),
        word("Snap", x + 36, y, 18),
    ]
    if case == "divider":
        lines.append(word("Other", 62, 96, 12))
    elif case == "next heading":
        lines.append(word("Tools", 62, 94, 24))
    monkeypatch.setattr(visual, "_lines", lambda image: (lines, frame.size))
    actual = {
        label.text: label.above for label, _ in visual.checkbox_labels(frame, (100, 20))
    }
    second = {"column": "Layout", "next heading": "Tools"}.get(case, "")
    assert actual == {"Grid": "Layout", "Snap": second}


def _radio_frame(selected, size=24, dark=False, prefix=True, duplicate=False):
    from types import SimpleNamespace

    from PIL import Image, ImageDraw

    bg, fg = ("#1e2736", "white") if dark else ("white", "black")
    frame = Image.new("RGB", (400, 10 * size), bg)
    draw = ImageDraw.Draw(frame)
    lines = []
    for i, name in enumerate(("Fast", "Normal", "Best")):
        x, y = size, size * (1 + 3 * i)
        draw.ellipse(
            (x, y, x + size - 1, y + size - 1), outline=fg, width=max(1, size // 12)
        )
        if i in selected:
            d = size // 4
            draw.ellipse((x + d, y + d, x + size - d - 1, y + size - d - 1), fill=fg)
        if duplicate and i == 2:
            name = "Fast"
        row = [(name, SimpleNamespace(x=x + size + 10, y=y, width=60, height=size))]
        if prefix:
            row.insert(
                0,
                (
                    "@" if i in selected else "O",
                    SimpleNamespace(x=x, y=y, width=size, height=size),
                ),
            )
        lines.append(row)
    return frame, lines


@pytest.mark.parametrize("size", [16, 20, 24, 32, 44])
@pytest.mark.parametrize("dark", [False, True])
@pytest.mark.parametrize("prefix", [False, True])
def test_radio_inventory_reads_group_and_dot(size, dark, prefix):
    from gaia.computer.providers.windows import visual

    frame, lines = _radio_frame([1], size, dark, prefix)
    rows = list(visual.radio_labels(frame, (50, 120), lines, frame.size))
    assert [(label.text, box[-1]) for label, box in rows] == [
        ("Fast", 0),
        ("Normal", 1),
        ("Best", 0),
    ]
    assert all(label.standalone and len(label.radio_group) == 3 for label, _ in rows)


@pytest.mark.parametrize(
    "case", ["empty", "multiple", "single", "duplicate", "other glyph"]
)
def test_ambiguous_radio_inventory_is_withheld(case):
    from gaia.computer.providers.windows import visual

    selected = {"empty": [], "multiple": [0, 1]}.get(case, [1])
    frame, lines = _radio_frame(selected, duplicate=case == "duplicate")
    if case == "single":
        lines = lines[1:2]
    if case == "other glyph":
        lines[1][0] = ("B", lines[1][0][1])
    assert list(visual.radio_labels(frame, (0, 0), lines, frame.size)) == []


@pytest.mark.parametrize(
    "case", ["normal", "ignored", "wrong", "both", "transient", "stale"]
)
def test_radio_click_verifies_peer_and_target_twice(monkeypatch, case):
    from gaia.computer.providers.windows import visual

    real_read = visual.read
    provider, _, _ = _window_ocr(monkeypatch)
    monkeypatch.setattr(visual, "read", real_read)
    monkeypatch.setattr(c.time, "sleep", lambda _: None)
    clicks, reads = [], []
    provider._win.click = lambda x, y, h, **kw: clicks.append((x, y, h))

    def capture(hwnd):
        selected = [1]
        if case == "stale" and reads:
            selected = [2]
        if clicks:
            selected = {"ignored": [1], "wrong": [2], "both": [0, 1]}.get(case, [0])
            if case == "transient" and any(reads):
                selected = [1]
        reads.append(bool(clicks))
        frame, lines = _radio_frame(selected)
        frame.info["ocr"] = lines
        return frame, (0, 0)

    monkeypatch.setattr(visual, "capture", capture)
    monkeypatch.setattr(visual, "_lines", lambda frame: (frame.info["ocr"], frame.size))
    (row,) = provider.find("control", "app visual label Fast")
    assert row.properties["role"] == "radio button"
    assert row.properties["selected"] is False
    if case == "stale":
        with pytest.raises(ComputerError):
            provider.act(row.address, "click", {})
        assert not clicks
        return
    result = provider.act(row.address, "click", {})
    assert len(clicks) == 1
    assert sum(reads) >= 2
    assert result["confirmed"] is (case == "normal")
    if case == "normal":
        assert result["now"] == "selected"


def test_radio_inventory_exposes_group_instead_of_screen_regions(monkeypatch):
    from gaia.computer.providers.windows import visual

    provider, _, _ = _window_ocr(monkeypatch)
    frame, lines = _radio_frame([1])
    monkeypatch.setattr(visual, "capture", lambda hwnd: (frame, (50, 120)))
    monkeypatch.setattr(visual, "_lines", lambda image: (lines, frame.size))
    rows = provider._drawn_checkboxes(provider._window_info(10), [])
    assert [r.name for r in rows] == ["Fast", "Normal", "Best"]
    assert [r.actions for r in rows] == [["click"], [], ["click"]]
    assert [r.properties["selected"] for r in rows] == [False, True, False]
    assert {r.properties["choice_group"] for r in rows} == {1}
    assert all("window_region" not in r.properties for r in rows)


def _window_ocr(monkeypatch):
    from types import SimpleNamespace

    from gaia.computer.providers.windows import visual

    provider, _ = _provider_with(ident())
    win = provider._win
    win.text = lambda hwnd: "App"
    win.top_windows = lambda: [10]
    win.foreground = lambda: 10
    win.ensure_dpi_aware = lambda: True
    provider.focus_window = lambda hwnd, check: True
    provider.visible_to = lambda app: app == "app"
    provider._com = lambda fn: fn(
        SimpleNamespace(
            cancel=SimpleNamespace(check=lambda: None), walk=lambda hwnd, listing: []
        )
    )
    seen = []

    def capture(hwnd):
        from PIL import Image

        seen.append(hwnd)
        return Image.new("RGB", (300, 200), "white"), (0, 0)

    monkeypatch.setattr(visual, "capture", capture)
    result = visual.Label("Timer", (40, 40, 60, 60), True)
    monkeypatch.setattr(visual, "read", lambda *a, **kw: result)
    return provider, result, seen


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "ambiguous",
        "renamed",
        "stolen",
        "takeover",
        "not_activated",
        "during_geometry",
        "during_capture",
        "scaled",
        "focus_event",
        "after_focus",
        "minimized",
        "resized",
        "moved",
        "empty",
    ],
)
def test_formula_activation_stays_on_the_requested_document(monkeypatch, case):
    from unittest.mock import Mock

    from gaia.computer.providers.windows import spreadsheet, windows

    # The embedding thread may have a virtualized desktop at 150%.
    # Capture always uses physical pixels, even when the host does not.
    dpi = [-1]
    api = Mock()

    def set_context(value):
        dpi.append(value)
        return dpi[-2]

    api.SetThreadDpiAwarenessContext.side_effect = set_context
    monkeypatch.setattr(windows, "_api", lambda: api)

    provider, _, captured = _window_ocr(monkeypatch)
    info = c.WindowInfo(10, 5, "scalc", "Audit.xlsx", "Win")
    win = provider._win
    win.text = lambda hwnd: "West.xlsx" if case == "renamed" else info.title
    front = [10 if case == "during_capture" else 11]
    win.foreground = lambda: front[0]
    win.top_windows = lambda: [] if case == "minimized" else [10]
    win.window_frame = lambda hwnd: (
        4 if case == "moved" else 0,
        0,
        0 if case == "empty" else 300,
        199 if case == "resized" else 200,
    )
    if case == "scaled":
        win.window_frame = lambda hwnd: (
            (0, 0, 300, 200)
            if dpi[-1] == windows.DPI_PER_MONITOR_V2
            else (0, 0, 200, 133)
        )
    provider._require_visible = lambda hwnd: "scalc"
    provider.window_targets["scalc"] = None if case == "ambiguous" else info
    provider._outline = Mock()
    provider.input_guard = Mock()

    def guard():
        if case in ("takeover", "focus_event", "after_focus") and front[0] == 10:
            raise ComputerError("Interrupted")

    provider.input_guard.watch.return_value = guard
    if case in ("during_geometry", "during_capture"):
        # Input between choosing a window and reading its pixels must
        # invalidate the read before any activation or interpretation.
        seen = []
        original = win.window_frame

        def geometry(hwnd):
            seen.append(hwnd)
            return original(hwnd)

        win.window_frame = geometry

        def watch():
            before = (len(seen), len(captured))

            def check():
                if before != (len(seen), len(captured)):
                    raise ComputerError("Interrupted")

            return check

        provider.input_guard.watch.side_effect = watch
    if case == "after_focus":
        provider.input_guard.check_since.side_effect = ComputerError("Interrupted")

    def activate(hwnd, check, *, activation_only, on_focus_input):
        check()
        assert hwnd == 10 and activation_only
        assert not captured
        if case != "not_activated":
            front[0] = hwnd
        if case in ("focus_event", "after_focus"):
            on_focus_input(73)
        return True

    provider.focus_window = Mock(side_effect=activate)
    monkeypatch.setattr(spreadsheet, "_formula_crop", lambda image: True)

    def read(frame, recapture):
        if case == "stolen":
            win.text = lambda hwnd: "East.xlsx"
        recapture()
        return "=D8-C8"

    reader = Mock(side_effect=read)
    monkeypatch.setattr(spreadsheet, "selected_formula", reader)
    query = {
        "valid": "In Audit.xlsx, what’s the formula in the selected cell?",
        "focus_event": "What's the selected cell formula in Audit.xlsx?",
        "stolen": "In Audit.xlsx, whats the formula in the selected cell?",
    }.get(
        case, "In the Audit.xlsx window, what does the formula bar show? Just read it."
    )
    if case in ("valid", "focus_event", "scaled"):
        (row,) = provider._visual_question(info, query)
        if case == "scaled":
            assert dpi == [-1, windows.DPI_PER_MONITOR_V2, -1]
        if case == "focus_event":
            provider.input_guard.check_since.assert_called_with(73)
        assert captured == [10, 10]  # First paint and independent confirmation.
        assert row.properties["value"] == "The formula is =D8-C8."
        assert row.properties["source"] == "Windows OCR"
        provider._outline.mark.assert_called_once_with(10)
    else:
        with pytest.raises(ComputerError, match="Bring|changed|Interrupted"):
            provider._visual_question(info, query)
        if case in (
            "ambiguous",
            "renamed",
            "minimized",
            "empty",
            "during_geometry",
            "during_capture",
        ):
            provider.focus_window.assert_not_called()
        if case != "stolen":
            reader.assert_not_called()
        if case not in ("stolen", "resized", "moved"):
            provider._outline.mark.assert_not_called()
            assert captured == ([10] if case == "during_capture" else [])
    assert dpi[-1] == -1


@pytest.mark.parametrize(
    "question",
    [
        "What happened to request 59997055?",
        "Who owns ticket #AB-42?",
        "When was unique_key 399 closed?",
        "Look at row 100001 and tell me its value.",
    ],
)
def test_calc_record_question_never_guesses_from_pixels(monkeypatch, question):
    from types import SimpleNamespace

    provider, _, seen = _window_ocr(monkeypatch)
    with pytest.raises(ComputerError, match="identifier lookup"):
        provider._visual_question(SimpleNamespace(app="scalc"), question)
    assert not seen


def test_numeric_lookup_survives_owner_check_with_duplicate_tooltip(monkeypatch):
    from unittest.mock import Mock

    from gaia.computer.providers.windows import stepper, visual

    provider, label, _ = _window_ocr(monkeypatch)
    locate = Mock(return_value=label)
    monkeypatch.setattr(stepper, "locate", locate)
    monkeypatch.setattr(visual, "read", Mock(side_effect=ComputerError("duplicate")))
    provider.number_field_request = True
    (target,) = provider.find("control", "app visual label Timer")
    provider.number_field_request = False
    provider.describe(target.address)
    assert locate.call_count >= 2
    with pytest.raises(ComputerError, match="duplicate"):
        provider.find("control", "app visual label Timer")


@pytest.mark.parametrize(
    "case",
    ["zoom", "full", "missing", "changed", "partial", "duplicate", "hidden", "outside"],
)
def test_small_tab_still_requires_image_evidence(monkeypatch, case):
    from unittest.mock import Mock

    from PIL import Image

    from gaia.computer.providers.windows import visual

    provider, _, _ = _window_ocr(monkeypatch)
    provider._win.classes[10] = "Chrome_WidgetWin_1"
    provider._win.click = Mock()
    ui, el = Mock(), Mock()
    provider._com = lambda fn: fn(ui)
    ui.auto.ElementFromPoint.return_value = el
    ui.auto.CompareElements.side_effect = lambda a, b: a is b
    monkeypatch.setattr(c.time, "sleep", lambda _: None)
    monkeypatch.setattr(visual, "blank_content", lambda _: False)
    frame = Image.new("RGB", (300, 200), "black")
    monkeypatch.setattr(visual, "capture", lambda hwnd: (frame, (-200, 10)))
    rect = (-201, 20, -100, 100) if case == "outside" else (-180, 20, -100, 100)

    def walk(hwnd, *, listing):
        item = ident(
            "Files",
            c.TABITEM,
            (c.SELECT,),
            runtime_id=(2,) if provider._win.click.called else (1,),
            automation_id="files",
            rect=rect,
        )
        state = {
            "enabled": True,
            "selected": provider._win.click.called,
            "offscreen": case == "hidden",
        }
        return [(item, state, el)] * (2 if case == "duplicate" else 1)

    ui.walk.side_effect = walk
    zooms = []

    def read(image, origin, query, **kwargs):
        if image is frame:
            return (
                visual.Label("Files", (-170, 30, -150, 40), True)
                if case == "full"
                else None
            )
        zooms.append(image.size)
        assert image.size == (320, 320)
        if case == "missing" or (case == "changed" and len(zooms) > 1):
            return None
        return visual.Label("Files", (41, 41, 119, 80), case != "partial")

    monkeypatch.setattr(visual, "read", read)
    results = provider.find("control", "app visual label Files")
    if case in ("missing", "partial", "duplicate", "hidden", "outside"):
        assert not results
        assert bool(zooms) == (case in ("missing", "partial"))
    elif case == "changed":
        with pytest.raises(ComputerError):
            provider.act(results[0].address, "click", {})
    else:
        result = provider.act(results[0].address, "click", {})
        assert result["confirmed"] and result["now"] == "selected"
        provider._win.click.assert_called_once()
        assert provider._win.click.call_args.args == (-160, 35, 10)
        assert len(zooms) == (0 if case == "full" else 2)
        return
    provider._win.click.assert_not_called()


def test_visual_lookup_requires_app_grant_and_one_window(monkeypatch):
    provider, _, seen = _window_ocr(monkeypatch)
    provider.visible_to = lambda app: False
    assert not provider.find("control", "app visual label Timer")[0].name
    assert seen == []
    provider.visible_to = lambda app: True
    provider._win.top_windows = lambda: [10, 10]
    with pytest.raises(ComputerError, match="single window"):
        provider.find("control", "app visual label Timer")
    assert seen == []


@pytest.mark.parametrize(
    "case",
    [
        "open",
        "missing",
        "covered",
        "duplicate",
        "disabled",
        "unknown",
        "stuck",
        "replaced",
        "no_id",
        "no_id_moved",
    ],
)
def test_menu_click_requires_pixels_hit_and_stable_transition(monkeypatch, case):
    from unittest.mock import Mock

    from gaia.computer.providers.windows import visual

    provider, result, _ = _window_ocr(monkeypatch)
    ui, el = Mock(), Mock()
    provider._com = lambda fn: fn(ui)
    click = provider._win.click = Mock()
    ui.auto.ElementFromPoint.return_value = Mock() if case == "covered" else el
    focused = False

    def focus(hwnd, check):
        nonlocal focused
        focused = True
        return True

    provider.focus_window = focus
    ui.auto.CompareElements.side_effect = lambda a, b: a is b
    monkeypatch.setattr(c.time, "sleep", lambda _: None)

    def read_label(*args):
        if case == "missing":
            return None
        if focused:
            return visual.Label(result.text, (41, 41, 59, 59), True)
        return result

    monkeypatch.setattr(visual, "read_small_label", read_label)
    observations = []

    def walk(hwnd, *, listing, control_type):
        assert not listing and control_type == c.MENUITEM
        if click.called:
            observations.append(True)
        rid = (1, 3) if click.called and case == "replaced" else (1, 2)
        if case.startswith("no_id"):
            rid = ()
        rect = (
            (100, 100, 130, 120)
            if click.called and case == "no_id_moved"
            else result.rect
        )
        item = ident(result.text, c.MENUITEM, (c.EXPAND,), runtime_id=rid, rect=rect)
        state = {
            "enabled": case != "disabled",
            "offscreen": False,
            "expanded": (
                2 if case == "unknown" else int(click.called and case != "stuck")
            ),
        }
        return [(item, state, el)] * (2 if case == "duplicate" else 1)

    ui.walk.side_effect = walk

    def run():
        rows = provider.find("control", "app visual menu " + result.text)
        if rows:
            # The engine resolves ownership before raising the window.
            assert provider.describe(rows[0].address).name == result.text
            ui.auto.ElementFromPoint.assert_not_called()
            return provider.act(rows[0].address, "click", {})

    if case in ("open", "no_id"):
        response = run()
        assert response["menu_click"] and response["now"] == "expanded"
        assert len(observations) >= 2
    elif case == "missing":
        assert run() is None
    elif case in ("stuck", "replaced", "no_id_moved"):
        assert run()["confirmed"] is False
    else:
        with pytest.raises(ComputerError):
            run()
    assert click.call_count == int(
        case in ("open", "stuck", "replaced", "no_id", "no_id_moved")
    )
    if case in ("open", "covered"):
        assert focused and ui.auto.ElementFromPoint.called


@pytest.mark.parametrize(
    "case", ["stable", "missing", "partial", "wrong", "transient", "moving", "delayed"]
)
def test_visual_outcome_needs_two_matching_observations(monkeypatch, case):
    from gaia.computer.providers.windows import visual

    provider, target, _ = _window_ocr(monkeypatch)
    calls = []
    samples = []
    provider._win.click = lambda x, y, h, **kw: calls.append((x, y, h))
    monkeypatch.setattr(c.time, "sleep", lambda _: None)

    def read(frame, origin, query, *, verify=False, whole_line=False):
        assert whole_line == verify
        if not verify:
            return target
        assert query == "Ready"
        samples.append(query)
        if (
            case == "missing"
            or (case == "transient" and len(samples) > 1)
            or (case == "delayed" and len(samples) < 3)
        ):
            return None
        x = len(samples) if case == "moving" else 0
        return visual.Label(
            "Other" if case == "wrong" else "Ready", (x, 40, 80, 60), case != "partial"
        )

    monkeypatch.setattr(visual, "read", read)
    (row,) = provider.find("control", "app visual label Timer")
    provider.expected_visual_label = "Ready"
    result = provider.act(row.address, "click", {})
    assert calls == [(50, 50, 10)]
    ok = case in ("stable", "delayed")
    assert result["confirmed"] is ok
    assert result.get("visible_label") == ("Ready" if ok else None)


@pytest.mark.parametrize("case", ["new", "existing", "missing", "unstable"])
def test_direct_menu_item_requires_new_stable_label(monkeypatch, case):
    from gaia.computer.providers.windows import visual

    provider, target, _ = _window_ocr(monkeypatch)
    calls = []
    samples = []
    provider._win.click = lambda x, y, h, **kw: calls.append((x, y, h))
    monkeypatch.setattr(c.time, "sleep", lambda _: None)

    def read(frame, origin, query, *, verify=False, whole_line=False):
        if not verify:
            return target
        if query == "Bloom":
            if not calls and case != "existing":
                return None
            samples.append(query)
            if case == "missing" or (case == "unstable" and len(samples) % 2 == 0):
                return None
        return visual.Label(query, (10, 40, 80, 60), True)

    monkeypatch.setattr(visual, "read", read)
    (row,) = provider.find("control", "app visual label Timer")
    provider.expected_visual_label = "Light"
    provider.direct_menu_item = "Bloom"
    result = provider.act(row.address, "click", {})
    assert calls == [(50, 50, 10)]
    if case == "unstable":
        assert not result["confirmed"]
    else:
        assert result["visible_label"] == ("Bloom" if case == "new" else "Light")


@pytest.mark.parametrize(
    "change", ["moved", "disappeared", "same", "partial", "occluded", "blank"]
)
def test_visual_click_rechecks_before_input_and_verifies_after(monkeypatch, change):
    from gaia.computer.providers.windows import visual

    provider, result, seen = _window_ocr(monkeypatch)
    calls = []
    provider._win.click = lambda x, y, h, **kw: calls.append((x, y, h))
    monkeypatch.setattr(c.time, "sleep", lambda _: None)

    def read(*args, verify=False):
        if change == "partial":
            return visual.Label("Timer", result.rect, False)
        if verify:
            if change == "blank":
                raise ComputerError("no readable text")
            return None if change == "disappeared" else result
        if change == "moved" and len(seen) > 1:
            return visual.Label("Timer", (20, 40, 40, 60), True)
        return result

    monkeypatch.setattr(visual, "read", read)
    (row,) = provider.find("control", "app visual label Timer")
    assert row.properties["source"] == "window image"
    assert row.properties["window_region"] == "top left"
    if change == "partial":
        assert not row.actions
        return
    assert row.actions == ["click"]
    if change == "occluded":
        provider.focus_window = lambda *args: False
    if change in ("moved", "occluded"):
        with pytest.raises(ComputerError):
            provider.act(row.address, "click", {})
        assert not calls
        return
    outcome = provider.act(row.address, "click", {})
    assert calls == [(50, 50, 10)]
    assert outcome["confirmed"] == (change == "disappeared")


@pytest.mark.parametrize(
    "box",
    [
        [1, 2, 3],
        [True, 0, 50, 50],
        [-1, 1, 30, 30],
        [10, 20, 10, 20],
        [0, 0, 1000, 1000],
        [120, 100, 80, 140],
    ],
)
def test_visual_icon_invalid_coordinates_never_offer_a_click(box):
    from gaia.computer.providers.windows import icons

    with pytest.raises(ComputerError):
        icons.bounds({"bbox_2d": box}, (500, 400), (-600, 20))
    assert icons.bounds({}, (500, 400), (0, 0)) is None


def test_visual_icon_origin_and_pixel_change():
    from PIL import Image

    from gaia.computer.providers.windows import icons

    frame = Image.new("RGB", (500, 400), "black")
    rect = icons.bounds({"bbox_2d": [20, 25, 100, 125]}, frame.size, (-600, 20))
    assert rect == (-590, 30, -550, 70)
    with pytest.raises(ComputerError, match="No distinct"):
        icons.fingerprint(frame, (-600, 20), rect)
    frame.paste((255, 255, 255), (20, 20, 25, 25))
    signature = icons.fingerprint(frame, (-600, 20), rect)
    frame.paste((255, 255, 255), (30, 30, 35, 35))
    assert icons.fingerprint(frame, (-600, 20), rect) != signature
    with pytest.raises(ComputerError, match="moved"):
        icons.fingerprint(frame, (0, 0), rect)


def test_icon_reader_requires_local_endpoint(monkeypatch):
    from gaia.computer.providers.windows import icons

    monkeypatch.setenv("GAIA_COMPUTER_VISION_PORT", "18758")
    assert icons._local_reader() == (
        "http://127.0.0.1:18758/v1/chat/completions",
        "qwen3vl",
        {},
    )
    for bad in ("0", "100000", "user@otherhost", "123/a", "-1", "https://example.com"):
        monkeypatch.setenv("GAIA_COMPUTER_VISION_PORT", bad)
        with pytest.raises(ComputerError):
            icons._local_reader()


@pytest.fixture
def local_icon_server(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import requests

    from gaia.config import GaiaConfig
    from gaia.llm import lemonade_client as llm

    monkeypatch.delenv("GAIA_COMPUTER_VISION_PORT", raising=False)
    monkeypatch.setattr("gaia.llm.lemonade_choice.is_users_server", lambda url: False)
    monkeypatch.setattr(llm, "running_embedded_lemonade_url", lambda: None)
    config = SimpleNamespace(
        vision_model=None, last_model=None, default_model=llm.LARGE_DEFAULT_MODEL_NAME
    )
    monkeypatch.setattr(GaiaConfig, "load", lambda: config)
    monkeypatch.setattr(
        llm, "resolve_lemonade_base_url", lambda: "http://127.0.0.1:9000/api/v1"
    )
    monkeypatch.setattr(llm, "resolve_lemonade_api_key", lambda **kw: "test")
    response = Mock(status_code=200)
    get = Mock(return_value=response)
    post = Mock(return_value=Mock(status_code=200))
    post.return_value.json.return_value = {"choices": [{"message": {"content": "{}"}}]}
    monkeypatch.setattr(requests.Session, "get", get)
    monkeypatch.setattr(requests.Session, "post", post)
    return config, get, post


@pytest.mark.parametrize("case", ["sparse", "dense", "small", "empty"])
def test_document_detail_uses_text_extent(monkeypatch, case):
    from types import SimpleNamespace

    from PIL import Image

    from gaia.computer.providers.windows import icons, visual

    image = Image.new("RGB", (1000 if case == "small" else 2000, 800))
    boxes = [
        ("text", SimpleNamespace(x=x, y=y, width=50, height=12))
        for x, y in [
            (1800, 10),
            (1800, 780),
            (80, 200),
            (130, 220),
            (150, 300),
            (1600 if case == "dense" else 520, 420),
        ]
    ]
    lines = [] if case == "empty" else [boxes]
    monkeypatch.setattr(visual, "_lines", lambda _: (lines, image.size))
    assert icons._document_detail(image) == (
        (0, 0, 666, 528) if case == "sparse" else None
    )


@pytest.mark.parametrize(
    "case",
    [
        "max",
        "min",
        "tie",
        "miss",
        "extra",
        "shift",
        "swap",
        "two columns",
        "bad data",
        "text cell",
        "text crop",
        "duplicate",
        "gap",
        "divider",
        "wrong metric",
        "ordered pairs",
        "visible rows",
    ],
)
def test_visual_ranking_reconciles_visible_rows(monkeypatch, case):
    from types import SimpleNamespace

    from PIL import Image

    from gaia.computer.providers.windows import icons, visual

    frame = Image.new("RGB", (1500, 700))
    lines = []

    def word(text, x, y):
        lines.append([(text, SimpleNamespace(x=x, y=y, width=16, height=10))])

    word("Region", 80, 40)
    word("lUnits" if case == "divider" else "Units", 190, 40)
    word("West", 80, 60)
    word("31", 240, 60)
    if case != "gap":
        word("East", 80, 80)
    if case == "text cell":
        word("can", 190, 80)
    # OCR misses this single-digit entry.
    word("West" if case == "duplicate" else "North", 80, 100)
    word("31" if case == "tie" else "67", 240, 100)
    if case == "two columns":
        word("82", 380, 60)
    monkeypatch.setattr(visual, "_lines", lambda im: (lines, im.size))
    baseline = "Region|Units\nWest|31\nEast|3\nNorth|" + (
        "31" if case == "tie" else "67"
    )
    altered = {
        "shift": baseline.replace("East|3", "East|9"),
        "miss": baseline.replace("East|3\n", ""),
        "extra": baseline + "\nSouth|88",
        "swap": baseline.replace("West|31", "West|67"),
        "bad data": None,
        "text crop": baseline.replace("East|3", "East|can"),
    }
    results = iter([baseline, altered.get(case, baseline)])
    sizes = []

    def read(image, prompt, *, box):
        assert not box and image.width < frame.width and image.height < frame.height
        sizes.append(image.size)
        return next(results)

    monkeypatch.setattr(icons, "_read_image", read)
    q = "Which region has the " + ("fewest" if case == "min" else "most") + " units?"
    if case in ("ordered pairs", "visible rows"):
        prompt = (
            "List visible row pairs in order"
            if case == "ordered pairs"
            else "List the visible spreadsheet rows with their column headers and cell values in order"
        )
        assert (
            icons.describe(frame, prompt)
            == "Visible rows (Region / Units) in order: West 31, East 3, North 67."
        )
        return
    if case in ("text cell", "text crop"):
        with pytest.raises(ComputerError, match="whole number for “East”"):
            icons.describe(frame, q)
        return
    if case == "wrong metric":
        q = "Which region has the most damaged units?"
    if case in ("max", "min", "tie", "divider"):
        assert icons.describe(frame, q).startswith(
            {
                "max": "North — 67",
                "min": "East — 3",
                "tie": "West, North — 31",
                "divider": "North — 67",
            }[case]
        )
        assert len(set(sizes)) == 2
    else:
        with pytest.raises(ComputerError):
            icons.describe(frame, q)


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "missing",
        "covered",
        "foreign",
        "hidden",
        "different title",
        "decision",
        "changed",
    ],
)
def test_owned_welcome_dialog_is_bound_to_one_window(case):
    from unittest.mock import Mock

    p = Mock()
    info = c.WindowInfo(10, pid=23, app="studio")
    p.win.user32.GetLastActivePopup.return_value = 10 if case == "missing" else 20
    p.win.user32.IsWindowVisible.return_value = case != "hidden"
    p.win.pid.return_value = 24 if case == "foreign" else 23
    p.win.user32.GetAncestor.return_value = 11 if case == "covered" else 10
    title = "Welcome to Studio!"
    p.win.text.return_value = {
        "decision": "Save changes?",
        "different title": "Welcome back",
    }.get(case, title)
    p._active_dialog.return_value = (20, "Confirm" if case == "changed" else title)
    p._visual_resource.side_effect = lambda w, i: [i]
    if case == "changed":
        with pytest.raises(c.Refused):
            ControlProvider._welcome_dialog(p, info)
    elif case == "valid":
        (item,) = ControlProvider._welcome_dialog(p, info)
        assert item.actions == ["dismiss"]
        assert c.control_properties(item, {})["blocks_window"]
        p._active_dialog.return_value = (21, title)
        with pytest.raises(c.Refused):
            ControlProvider._check_dialog(p, info, item)
    else:
        assert ControlProvider._welcome_dialog(p, info) is None
        p._active_dialog.assert_not_called()


@pytest.mark.parametrize(
    "case", ["valid", "duplicate", "content", "disabled", "missing id", "hidden"]
)
def test_caption_close_is_unique_and_in_title_bar(case):
    from unittest.mock import Mock

    ui = Mock()
    rect = (660, 300, 690, 330) if case == "content" else (660, 101, 690, 131)
    item = c.Identity(
        name="Close",
        control_type=c.BUTTON,
        automation_id="Close" if case != "missing id" else "",
        runtime_id=(3, 20),
        rect=rect,
    )
    state = {"enabled": case != "disabled", "offscreen": case == "hidden"}
    ui.walk.return_value = [(item, state, None)] * (2 if case == "duplicate" else 1)
    if case == "valid":
        assert c._caption_close_point(ui, 20, (100, 100, 600, 390)) == (675, 116)
    else:
        with pytest.raises(c.Refused):
            c._caption_close_point(ui, 20, (100, 100, 600, 390))


@pytest.mark.parametrize(
    "case", ["valid", "partial", "handle", "header", "changed", "elsewhere", "gray"]
)
def test_label_outline_needs_four_edges_and_preserves_target(case):
    from PIL import Image, ImageDraw

    from gaia.computer.providers.windows import visual

    im = Image.new("RGB", (520, 150), "white")
    draw = ImageDraw.Draw(im)
    draw.text((250, 36), "Label", fill="black")
    rect = (440, 130, 490, 152)
    digest, empty = visual.label_outline(im, (200, 100), rect)
    assert digest and not empty
    draw.rectangle((30, 20, 320, 60), outline="gray" if case == "gray" else "#0078d4")
    if case == "partial":
        draw.point((41, 60), fill="white")
    if case == "header":
        for x in (30, 320):
            draw.point((x, 20), fill="#0069ba")
            draw.point((x, 21), fill="white")
    if case == "handle":
        draw.point((316, 60), fill="white")
        draw.point((320, 56), fill="white")
    if case == "changed":
        draw.point((257, 42), fill="red")
    if case == "elsewhere":
        rect = (440, 201, 490, 223)
    after, outline = visual.label_outline(im, (200, 100), rect)
    assert bool(outline and after == digest) == (case in ("valid", "handle", "header"))


def test_shared_qwen4_vision_endpoint_uses_chat_alias_and_short_answers(
    monkeypatch, local_icon_server
):
    from PIL import Image

    from gaia.computer.providers.windows import icons

    _, _, post = local_icon_server
    name = "Qwen4-35B-A3B-UD-Q4_K_XL"
    monkeypatch.setenv("GAIA_COMPUTER_VISION_PORT", "18759")
    monkeypatch.setenv("GAIA_COMPUTER_VISION_MODEL", name)
    post.return_value.json.return_value = {
        "choices": [{"message": {"content": "Blue."}}]
    }
    assert icons.describe(Image.new("RGB", (64, 64)), "What color?") == "Blue."
    payload = post.call_args.kwargs["json"]
    assert payload["model"] == name
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["max_tokens"] == 192
    monkeypatch.setenv("GAIA_COMPUTER_VISION_MODEL", "bad/alias")
    with pytest.raises(ComputerError, match="model name"):
        icons._local_reader()


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Read the upper left toolbar", (0, 0, 864, 192)),
        ("Read the bottom-right panel", (1137, 521, 2001, 1001)),
        ("Compare top left and lower right", None),
        ("Which tab is active?", None),
    ],
)
def test_zoom_uses_one_window_coordinate_system(question, expected):
    from PIL import Image

    from gaia.computer.providers.windows import icons

    assert icons._detail_region(Image.new("RGB", (2001, 1001)), question) == expected
    assert icons._detail_region(Image.new("RGB", (512, 200)), question) is None


@pytest.mark.parametrize("side", [20, 32, 48])
def test_toolbar_focus_finds_only_one_hollow_button(side):
    from PIL import Image, ImageDraw

    from gaia.computer.providers.windows import icons

    frame = Image.new("RGB", (1800, 960), "white")
    draw = ImageDraw.Draw(frame)
    rect = (1000, 0, 1800, 192)
    query = "Inspect Studio. Which icon is selected in the upper right toolbar?"
    box = (1130, 60, 1130 + side - 1, 60 + side - 1)
    draw.rectangle((1230, 60, 1260, 90), fill="red")
    draw.rectangle((1310, 60, 1327, 77), outline="blue")
    assert icons._outlined_tool(frame, rect) is None
    draw.rounded_rectangle(box, radius=4, outline="purple")
    assert icons._outlined_tool(frame, rect) == (1130, 60, 1130 + side, 60 + side)
    parts = icons._toolbar_focus(frame, query, rect)
    assert len(parts) == 4
    assert str(rect) in parts[0]["text"]
    assert "(192, 192)" in parts[2]["text"]
    assert icons._toolbar_focus(frame, "What color is the toolbar?", rect) is None
    draw.rectangle((1400, 50, 1431, 81), outline="orange")
    assert icons._toolbar_focus(frame, query, rect) is None


@pytest.mark.parametrize(
    "screen, model, count",
    [(False, "Qwen4", 3), (True, "Qwen4", 1), (False, "qwen3vl", 1)],
)
def test_zoom_sends_labeled_crops_together(
    monkeypatch, local_icon_server, screen, model, count
):
    import base64
    import io

    from PIL import Image

    from gaia.computer.providers.windows import icons

    _, _, post = local_icon_server
    monkeypatch.setenv("GAIA_COMPUTER_VISION_PORT", "18759")
    monkeypatch.setenv("GAIA_COMPUTER_VISION_MODEL", model)
    post.return_value.json.return_value = {
        "choices": [{"message": {"content": "Blue."}}]
    }
    frame = Image.new("RGB", (2001, 1001), "red")
    frame.paste("blue", (1137, 809, 2001, 1001))
    assert (
        icons.describe(frame, "Read the bottom right toolbar", screen=screen) == "Blue."
    )
    post.assert_called_once()
    parts = post.call_args.kwargs["json"]["messages"][0]["content"]
    assert sum(part["type"] == "image_url" for part in parts) == count
    if count == 3:
        assert "Overview window pixels xyxy (0, 0, 2001, 1001)" in parts[0]["text"]
        assert "Region window pixels xyxy (273, 617, 2001, 1001)" in parts[2]["text"]
        assert "Detail window pixels xyxy (1137, 809, 2001, 1001)" in parts[4]["text"]
        data = parts[5]["image_url"]["url"].split(",")[1]
        detail = Image.open(io.BytesIO(base64.b64decode(data)))
        assert detail.width == 704
        assert detail.getpixel((0, 0)) == (0, 0, 255)
    assert frame.size == (2001, 1001)


@pytest.mark.parametrize("case", ["unique", "duplicate", "absent", "two tables"])
def test_zoom_requires_one_visible_record_and_header(monkeypatch, case):
    from types import SimpleNamespace

    from PIL import Image

    from gaia.computer.providers.windows import icons, visual

    def word(text, x, y):
        return (text, SimpleNamespace(x=x, y=y, width=60, height=12))

    header = [word("Item", 10, 100), word("Weight", 150, 100), word("Size", 300, 100)]
    menu = [word("File", 10, 20), word("Edit", 70, 20), word("Sheet", 140, 20)]
    lines = [menu, header]
    if case != "absent":
        lines.append([word("A904", 10, 300)])
    if case == "duplicate":
        lines.append([word("A904", 10, 350)])
    if case == "two tables":
        lines.append([word(text, box.x, 200) for text, box in header])
    monkeypatch.setattr(visual, "_lines", lambda image: (lines, image.size))
    frame = Image.new("RGB", (800, 500))
    question = "Look at Sheet.xlsx in Editor. What is the weight of part A904? Leave the sheet alone."
    if case != "unique":
        with pytest.raises(ComputerError, match="one visible item"):
            icons._record_views(frame, question)
        return
    assert icons._record_views(frame, question) == [
        ("Header", (0, 76, 480, 136), 1152),
        ("Detail", (0, 276, 480, 336), 1152),
    ]
    assert icons._record_views(frame, "What item is visible?") is None


@pytest.mark.parametrize("recipe", ["cloud", None, "absent", "llamacpp"])
def test_local_only_verifies_reader_before_sending_pixels(
    monkeypatch, local_icon_server, recipe
):
    from PIL import Image

    from gaia.computer.providers.windows import icons

    config, get, post = local_icon_server
    name = "Qwen3-VL-4B-Instruct-GGUF"
    config.vision_model = name
    monkeypatch.setattr("gaia.llm.local_only.cloud_blocked", lambda: True)
    get.return_value.json.return_value = {
        "data": [] if recipe == "absent" else [{"id": name, "recipe": recipe}]
    }
    post.return_value.json.return_value = {
        "choices": [{"message": {"content": "Blue."}}]
    }
    image = Image.new("RGB", (20, 20))
    if recipe == "llamacpp":
        assert icons.describe(image, "What color?") == "Blue."
        post.assert_called_once()
    else:
        with pytest.raises(ComputerError, match="Local only"):
            icons.describe(image, "What color?")
        post.assert_not_called()
    assert get.call_args.args[0] == "http://127.0.0.1:9000/api/v1/models"
    assert not get.call_args.kwargs["allow_redirects"]


@pytest.mark.parametrize(
    "question,screen,zoom",
    [
        ("Who owns Q-42?", False, True),
        ("Read the notes in Editor. When did abc-123 close?", False, True),
        ("Who owns Q-42?", True, False),
        ("Which tab is active?", False, False),
        ("What is shown for Q-42 in the top right?", False, False),
    ],
)
def test_visual_identifier_uses_document_detail(monkeypatch, question, screen, zoom):
    from unittest.mock import Mock

    from PIL import Image

    from gaia.computer.providers.windows import icons

    crop = (0, 0, 640, 512)
    detail = Mock(return_value=crop)
    read = Mock(return_value="A visible observation.")
    monkeypatch.setattr(icons, "_document_detail", detail)
    monkeypatch.setattr(icons, "_read_image", read)
    image = Image.new("RGB", (1920, 760))
    icons.describe(image, question, screen=screen)
    assert detail.call_count == int(zoom)
    if zoom:
        assert read.call_args.kwargs["detail"] == crop
        assert "exact identifier" in read.call_args.args[1]
    elif screen:
        assert "detail" not in read.call_args.kwargs
    elif "top right" in question:
        assert read.call_args.kwargs["detail"] == (1056, 0, 1920, 380)
    read.assert_called_once()


def test_document_question_requests_plain_text_without_relaxing_validation(monkeypatch):
    from unittest.mock import Mock

    from PIL import Image

    from gaia.computer.providers.windows import icons

    read = Mock(return_value="See [link]")
    monkeypatch.setattr(icons, "_read_image", read)
    image = Image.new("RGB", (320, 240))
    with pytest.raises(icons.ComputerError, match="plain text"):
        icons.describe(image, "Read the visible text in Case.txt. Who owns Q-42?")
    assert "plain text only" in read.call_args.args[1]
    assert "exact identifier" in read.call_args.args[1]
    read.assert_called_once()


def test_local_visual_question_has_no_tools_or_coordinate_schema(local_icon_server):
    from PIL import Image

    from gaia.computer.providers.windows import icons

    config, _, post = local_icon_server
    config.vision_model = "Qwen3-VL-4B-Instruct-GGUF"
    reply = {"message": {"content": "The canvas is white."}}
    post.return_value.json.return_value = {"choices": [reply]}
    image = Image.new("RGB", (320, 240))
    assert icons.describe(image, "What color is the canvas?") == "The canvas is white."
    payload = post.call_args.kwargs["json"]
    assert "tools" not in payload and "response_format" not in payload
    assert not post.call_args.kwargs["allow_redirects"]
    assert "What color is the canvas?" in payload["messages"][0]["content"][1]["text"]
    reply["finish_reason"] = "length"
    with pytest.raises(ComputerError, match="incomplete"):
        icons.describe(image, "What is visible?")
    reply.pop("finish_reason")
    reply["message"]["content"] = ""
    with pytest.raises(ComputerError, match="short observation"):
        icons.describe(image, "What is visible?")


@pytest.mark.parametrize(
    "content", ["<tool_call>", "https://example.org", "a\x1bb", "[link]"]
)
def test_visual_observation_rejects_markup_and_controls(monkeypatch, content):
    from gaia.computer.providers.windows import icons

    monkeypatch.setattr(icons, "_read_image", lambda *a, **k: content)
    with pytest.raises(ComputerError, match="plain text"):
        icons.describe(None, "What color is the icon?")


def test_highlighted_tool_does_not_inherit_selected_sidebar(monkeypatch):
    from unittest.mock import Mock

    from gaia.computer.providers.windows import icons

    provider, _, _ = _window_ocr(monkeypatch)
    provider._capture_window = lambda _: (Mock(), (0, 0), Mock())
    provider._com = Mock(return_value=[])
    reader = Mock(return_value="The symbol is unclear.")
    monkeypatch.setattr(icons, "describe", reader)
    (row,) = provider._visual_question(
        WindowInfo(10, provider.win.pid(10), "editor"),
        "Which drawing tool is highlighted in the editor window?",
    )
    assert row.properties["value"] == "The symbol is unclear."
    assert "ignoring sidebar" in reader.call_args.args[1]


def test_tool_outlines_use_native_pixels_and_window_origin():
    from PIL import Image, ImageDraw

    from gaia.computer.providers.windows.controls import BUTTON, ControlProvider

    frame = Image.new("RGB", (120, 70), "black")
    draw = ImageDraw.Draw(frame)
    draw.rectangle((10, 10, 39, 39), outline="white")
    draw.line((45, 10, 74, 10), fill="white")
    rows = [
        (
            Identity(name=name, control_type=BUTTON, rect=(x - 120, 40, x - 90, 70)),
            {"offscreen": False},
            None,
        )
        for name, x in [("Ellipse", 10), ("Rectangle", 45), ("Line", 80)]
    ]
    assert ControlProvider._outlined_tools(frame, (-120, 30), rows) == [
        ("Ellipse", (10, 10, 40, 40))
    ]


@pytest.mark.parametrize("answer", ["Ellipse", "Rectangle", "Unknown"])
def test_tool_question_requires_an_outlined_name(monkeypatch, answer):
    from unittest.mock import Mock

    from PIL import Image

    from gaia.computer.providers.windows import icons

    provider, _, _ = _window_ocr(monkeypatch)
    frame = Image.new("RGB", (1024, 640), "black")
    provider._capture_window = lambda _: (frame, (0, 0), Mock())
    provider._com = Mock(
        return_value=[("Ellipse", (10, 10, 40, 40)), ("Panel", (50, 10, 80, 40))]
    )
    reader = Mock(return_value=answer)
    monkeypatch.setattr(icons, "describe", reader)
    (row,) = provider._visual_question(
        WindowInfo(10, provider.win.pid(10), "editor"),
        "Which drawing tool is highlighted in the editor window?",
    )
    assert reader.call_args.args[0].size == (224, 112)
    if answer == "Ellipse":
        assert row.properties["value"] == "The Ellipse button has a visible outline."
    else:
        assert "couldn't verify" in row.properties["value"]


@pytest.mark.parametrize(
    "case",
    [
        "transfer",
        "hover",
        "transient",
        "moved",
        "already",
        "missing",
        "different",
        "no_ids",
        "duplicate",
        "same_box",
    ],
)
def test_toolbar_transfer_requires_two_stable_frames(monkeypatch, case):
    from unittest.mock import Mock

    from PIL import Image, ImageDraw

    from gaia.computer.providers.windows.controls import BUTTON

    provider, _, _ = _window_ocr(monkeypatch)
    target = Identity(
        name="Line", control_type=BUTTON, rect=(10, 10, 40, 40), runtime_id=(1,)
    )
    peer = Identity(
        name="Oval", control_type=BUTTON, rect=(10, 40, 40, 70), runtime_id=(2,)
    )
    if case in ("no_ids", "duplicate", "same_box"):
        from dataclasses import replace

        target = replace(target, runtime_id=())
        peer = replace(
            peer,
            runtime_id=(),
            name=target.name if case == "duplicate" else peer.name,
            rect=target.rect if case == "same_box" else peer.rect,
        )
    rows = [(item, {"offscreen": False}, None) for item in (target, peer)]

    def sample(*active, origin=(0, 0)):
        frame = Image.new("RGB", (100, 100), "black")
        draw = ImageDraw.Draw(frame)
        for item in active:
            l, t, r, b = item.rect
            draw.rectangle((l, t, r - 1, b - 1), outline="white")
        return frame, origin, Mock()

    provider._win = Mock()
    provider.win.foreground.return_value = 10
    provider.win.pid.return_value = 11
    provider.win.class_name.return_value = "Window"
    provider._table = Mock()
    provider._table.owner.return_value = (11, "Window")
    provider._require_visible = lambda hwnd: "editor"
    ui = Mock()
    ui.walk.return_value = rows
    provider._com = lambda fn: fn(ui)
    provider._capture_window = Mock(
        side_effect=[
            sample(target if case == "already" else peer),
            sample(target, peer) if case == "hover" else sample(target),
            (
                sample()
                if case == "transient"
                else sample(target, origin=(1, 0) if case == "moved" else (0, 0))
            ),
        ]
    )
    before = provider._toolbar_sample(10, target)
    if case == "missing":
        rows.pop()
    if case == "different":
        rows[1] = (
            Identity(
                name="Other", control_type=BUTTON, rect=peer.rect, runtime_id=(3,)
            ),
            {"offscreen": False},
            None,
        )
    assert provider._toolbar_transfer(10, target, before) is (
        case in ("transfer", "no_ids")
    )
    provider.win.click.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [None, {"confirmed": True}, {"confirmed": True, "changed": ["Insert Line"]}],
)
def test_toolbar_receipt_checks_pixels_once_without_retrying_input(monkeypatch, change):
    from unittest.mock import Mock

    from gaia.computer.providers.windows import controls

    provider, _, _ = _window_ocr(monkeypatch)
    target = Identity(name="Line", control_type=controls.BUTTON)
    provider._com = lambda fn: fn(None)
    provider._probe = Mock(return_value={"state": {}})
    provider._toolbar_transfer = Mock(return_value=True)
    monkeypatch.setattr(controls, "_judge", lambda *args: change)
    monkeypatch.setattr(controls.time, "sleep", lambda _: None)
    result = provider._confirm(
        10, 1, 1, target, "click", "", {"toolbar": "baseline"}, ""
    )
    assert result["confirmed"] and result["toolbar_highlighted"] is True
    provider._toolbar_transfer.assert_called_once_with(10, target, "baseline")
    assert provider._probe.call_count == (1 if change else 3)


@pytest.mark.parametrize("case", ["stable", "unchanged", "new", "moved", "transient"])
def test_sort_receipt_requires_stable_permutation(monkeypatch, case):
    from unittest.mock import Mock

    from gaia.computer.providers.windows import controls

    provider, _, _ = _window_ocr(monkeypatch)
    target = Identity(name="Sort by size", control_type=controls.BUTTON)
    provider._com = lambda fn: fn(None)
    provider._probe = Mock(return_value={"state": {}})
    baseline = ("window", ("Red", "Blue", "Green"))
    changed = ("window", ("Green", "Red", "Blue"))
    first = {
        "unchanged": baseline,
        "new": ("window", ("Orange", "Blue", "Green")),
        "moved": ("other", changed[1]),
    }.get(case, changed)
    provider._row_order = Mock(
        side_effect=[first, baseline if case == "transient" else changed]
    )
    monkeypatch.setattr(controls, "_judge", lambda *args: None)
    ticks = iter(i / 50 for i in range(500))
    monkeypatch.setattr(controls.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(controls.time, "sleep", lambda _: None)
    result = provider._confirm(
        10, 1, 1, target, "click", "", {"row_order": baseline}, ""
    )
    assert result["confirmed"] is (case == "stable")


def test_visual_canvas_crop_clips_to_the_window(monkeypatch):
    from unittest.mock import Mock

    from gaia.computer.providers.windows import icons, paint, visual

    provider, _, _ = _window_ocr(monkeypatch)
    provider._require_visible = lambda hwnd: "mspaint"
    frame = Mock(width=240, height=150)
    monkeypatch.setattr(visual, "capture", lambda hwnd: (frame, (-20, 80)))
    canvas = Identity(rect=(-50, 100, 200, 360))
    monkeypatch.setattr(paint, "visible_canvas", lambda *_: (None, canvas, {}))
    reader = Mock(return_value="Two shapes.")
    monkeypatch.setattr(icons, "describe", reader)
    provider._visual_question(
        WindowInfo(10, provider.win.pid(10), "mspaint"),
        "What shapes are on the canvas?",
    )
    frame.crop.assert_called_once_with((0, 20, 220, 150))
    assert reader.call_args.args[0] == frame.crop.return_value


@pytest.mark.parametrize(
    "case",
    [
        "visible",
        "unpunctuated",
        "offscreen",
        "secret",
        "duplicate",
        "malformed",
        "wrong_role",
    ],
)
def test_clock_display_is_one_visible_read_only_value(monkeypatch, case):
    from unittest.mock import Mock

    provider, _, captures = _window_ocr(monkeypatch)
    provider._require_visible = lambda hwnd: "time"
    info = WindowInfo(10, provider.win.pid(10), "time")
    ui = Mock()
    u = ui.U
    root = ui.auto.ElementFromHandle.return_value
    matches = root.FindAllBuildCache.return_value
    matches.Length = 2 if case == "duplicate" else 1
    values = {
        u.UIA_ControlTypePropertyId: c.BUTTON if case == "wrong_role" else c.TEXT,
        u.UIA_IsOffscreenPropertyId: case == "offscreen",
        u.UIA_IsPasswordPropertyId: case == "secret",
        u.UIA_NamePropertyId: (
            "private"
            if case == "malformed"
            else "0 hours 1 minute 2 seconds 3 centiseconds"
        ),
    }
    matches.GetElement.return_value.GetCachedPropertyValue.side_effect = values.get
    provider._com = lambda fn: fn(ui)
    if case in {"visible", "unpunctuated"}:
        question = (
            "What does the stopwatch read?"
            if case == "visible"
            else "Read the stopwatch. Dont click anything."
        )
        (row,) = provider._visual_question(info, question)
        assert row.properties["value"] == "The stopwatch reads 00:01:02.03."
        assert row.properties["source"] == "Windows UI Automation"
        assert not row.actions
    else:
        assert provider._stopwatch_value(info) is None
    ui.auto.CreatePropertyCondition.assert_called_once_with(
        u.UIA_AutomationIdPropertyId, "StopwatchTimerText"
    )
    assert captures == []


def test_selection_uses_only_the_visible_requested_control_type(monkeypatch):
    from types import SimpleNamespace

    provider, _, captures = _window_ocr(monkeypatch)
    provider._require_visible = lambda hwnd: "mspaint"
    info = WindowInfo(10, provider.win.pid(10), "mspaint")
    rows = [
        (ident("Black", c.RADIOBUTTON), {"selected": True, "offscreen": False}, None),
        (
            ident("Rectangle", class_name="ToggleButton"),
            {"toggle": 1, "offscreen": False},
            None,
        ),
        (
            ident("Oval", class_name="ToggleButton"),
            {"toggle": 1, "offscreen": True},
            None,
        ),
        (ident("Tools", c.TABITEM), {"selected": True, "offscreen": False}, None),
    ]
    provider._com = lambda fn: fn(SimpleNamespace(walk=lambda hwnd, listing: rows))
    for kind, name in [("shape tool", "Rectangle"), ("tab", "Tools")]:
        (row,) = provider._visual_question(
            info, f"Which {kind} is currently selected in the Paint window?"
        )
        assert row.properties["value"] == f"The selected {kind} is {name}."
        assert row.properties["source"] == "Windows UI Automation"
        assert not row.actions
    assert captures == []
    assert not provider._selected_control(
        info, "What color is the selected shape in the Paint window?"
    )
    rows[2][1]["offscreen"] = False
    assert not provider._selected_control(
        info, "Which shape tool is selected in the Paint window?"
    )


@pytest.mark.parametrize("name", ["Password", "Title\\ntext", "[link]", " "])
def test_unsafe_selected_tab_is_not_a_direct_answer(monkeypatch, name):
    from types import SimpleNamespace

    provider, _, _ = _window_ocr(monkeypatch)
    rows = [(ident(name, c.TABITEM), {"selected": True, "offscreen": False}, None)]
    provider._com = lambda fn: fn(SimpleNamespace(walk=lambda hwnd, listing: rows))
    info = WindowInfo(10, provider.win.pid(10), "app")
    assert not provider._selected_control(info, "What tab is active in the App window?")


@pytest.mark.parametrize(
    "app,query,kind,css,name",
    [
        (
            "slack",
            "Which tab is selected in Slack?",
            c.TABITEM,
            "p-tab_rail__button",
            "Activity",
        ),
        (
            "claude",
            "In Claude, what tab is active right now?",
            c.RADIOBUTTON,
            "cds-segment",
            "Code",
        ),
        (
            "studio",
            "Can you tell me which tab is currently selected in the Studio app?",
            c.TABITEM,
            "",
            "Notes",
        ),
    ],
)
def test_live_app_tab_selection(monkeypatch, app, query, kind, css, name):
    from types import SimpleNamespace

    provider, _, captures = _window_ocr(monkeypatch)
    info = WindowInfo(10, provider.win.pid(10), app)
    provider._require_visible = lambda hwnd: app
    selected = {"selected": True, "offscreen": False}
    rows = [(ident(name, kind, class_name="button " + css), selected, None)]
    if app != "studio":
        rows.append((ident("Filter", c.TABITEM), selected, None))
        rows.append((ident("Code", c.RADIOBUTTON), selected, None))
    provider._com = lambda fn: fn(SimpleNamespace(walk=lambda hwnd, listing: rows))
    (row,) = provider._selected_control(info, query)
    assert row.properties["value"] == f"The selected tab is {name}."
    assert not row.actions and not captures
    rows.append(rows[0])
    assert provider._selected_control(info, query) is None
    rows.clear()
    assert provider._selected_control(info, query) is None


def test_selection_rejects_ambiguous_tabs_and_replaced_window(monkeypatch):
    from types import SimpleNamespace

    provider, _, _ = _window_ocr(monkeypatch)
    rows = [
        (ident(name, c.TABITEM), {"selected": True, "offscreen": False}, None)
        for name in ("Notes", "Project")
    ]
    info = WindowInfo(10, provider.win.pid(10), "app")
    query = "Which tab is selected in the App window?"
    provider._com = lambda fn: fn(SimpleNamespace(walk=lambda hwnd, listing: rows))
    assert not provider._selected_control(info, query)

    def replaced(fn):
        provider.win.pids[10] += 1
        return "Notes"

    provider._com = replaced
    with pytest.raises(ComputerError, match="window changed"):
        provider._visual_question(info, query)


def test_visual_question_is_read_only_and_rechecks_owner(monkeypatch):
    from unittest.mock import Mock

    from gaia.computer.providers.windows import icons

    provider, _, captures = _window_ocr(monkeypatch)
    read = Mock(return_value="A blue square.")
    monkeypatch.setattr(icons, "describe", read)
    (row,) = provider.find("control", "app visual question What color is visible?")
    assert captures == [10]
    assert read.call_args.args[1] == "What color is visible?"
    assert row.properties["value"] == "A blue square."
    assert row.properties["source"] == "local vision"
    assert not row.actions and "value" in row.content
    assert provider.action_spec(row.address, "click") is None

    def changed(*args):
        provider._require_visible = lambda hwnd: "other"
        return "A red square."

    read.side_effect = changed
    with pytest.raises(ComputerError, match="window changed"):
        provider.find("control", "app visual question What shapes are visible?")


@pytest.mark.parametrize("resident", [True, False])
def test_embedded_reader_bounds_only_cold_vision_load(
    local_icon_server, monkeypatch, resident
):
    from unittest.mock import Mock

    from gaia.computer.providers.windows import icons
    from gaia.llm import lemonade_client as llm

    config, get, post = local_icon_server
    model = config.vision_model = "Qwen3-VL-4B-Instruct-GGUF"
    monkeypatch.setattr(
        llm, "running_embedded_lemonade_url", lambda: "http://localhost:9000/api/v1"
    )
    client = Mock()
    monkeypatch.setattr(llm, "LemonadeClient", client)
    get.return_value.json.return_value = {
        "all_models_loaded": [{"model_name": model if resident else "chat"}]
    }
    url, _, headers = icons._local_reader()
    assert url == "http://127.0.0.1:9000/api/v1/chat/completions"
    assert get.call_args.kwargs["headers"] == headers
    assert not get.call_args.kwargs["allow_redirects"]
    if resident:
        client.assert_not_called()
    else:
        client.return_value.load_model.assert_called_once_with(
            model,
            ctx_size=8192,
            save_options=False,
            timeout=25,
            load_retries=0,
            prompt=False,
        )
    post.assert_not_called()


@pytest.mark.parametrize("matching", [True, False])
def test_desktop_worker_verifies_broker_before_using_host_token(monkeypatch, matching):
    from types import SimpleNamespace

    from gaia.daemon import broker_client as broker
    from gaia.daemon import client

    url = "http://127.0.0.1:12345"
    monkeypatch.setenv(broker.BROKER_URL_ENV_VAR, url)
    monkeypatch.delenv(broker.BROKER_TOKEN_FILE_ENV_VAR, raising=False)
    monkeypatch.delenv(broker.BROKER_TOKEN_ENV_VAR, raising=False)
    monkeypatch.setattr(broker, "_attached", None)
    monkeypatch.setattr(broker, "_worker_discovery", False)
    monkeypatch.setattr(broker, "_discovery_enabled", False)
    instance = SimpleNamespace(
        base_url=url if matching else url + "/other", token="test"
    )
    monkeypatch.setattr(client, "attach", lambda patient: instance)
    with pytest.raises(broker.BrokerUnavailableError):
        broker._credential()
    broker.enable_worker_broker_discovery()
    if matching:
        assert broker._credential() == "test"
    else:
        with pytest.raises(broker.BrokerUnavailableError, match="does not match"):
            broker._credential()
    assert broker.BROKER_TOKEN_ENV_VAR not in broker.os.environ


def test_embedded_vision_load_failure_stops_before_pixels(
    local_icon_server, monkeypatch
):
    from unittest.mock import Mock

    from gaia.computer.providers.windows import icons
    from gaia.llm import lemonade_client as llm

    config, get, post = local_icon_server
    config.vision_model = "Qwen3-VL-4B-Instruct-GGUF"
    monkeypatch.setattr(
        llm, "running_embedded_lemonade_url", lambda: "http://127.0.0.1:9000/api/v1"
    )
    client = Mock()
    monkeypatch.setattr(llm, "LemonadeClient", client)
    get.return_value.json.return_value = {"all_models_loaded": []}
    client.return_value.load_model.side_effect = llm.LemonadeClientError("load failed")
    with pytest.raises(ComputerError, match="Could not start"):
        icons._local_reader()
    post.assert_not_called()


def test_external_image_reader_keeps_user_options(local_icon_server, monkeypatch):
    from gaia.computer.providers.windows import icons
    from gaia.llm import lemonade_client as llm

    config, get, _ = local_icon_server
    config.vision_model = "Qwen3-VL-4B-Instruct-GGUF"
    monkeypatch.setattr("gaia.llm.lemonade_choice.is_users_server", lambda url: True)
    monkeypatch.setattr(
        llm, "running_embedded_lemonade_url", lambda: "http://localhost:9000/api/v1"
    )
    assert icons._local_reader()[1] == config.vision_model
    get.assert_not_called()


@pytest.mark.parametrize("model", ["Qwen3-VL-4B-Instruct-GGUF", "Qwen4-35B-A3B-GGUF"])
def test_pinned_setup_reader_needs_no_port_or_health_scan(local_icon_server, model):
    from PIL import Image

    from gaia.computer.providers.windows import icons

    config, get, post = local_icon_server
    config.vision_model = model
    assert icons.locate(Image.new("RGB", (120, 120)), (0, 0), "menu") is None
    get.assert_not_called()
    assert post.call_args.kwargs["json"]["model"] == config.vision_model
    assert not post.call_args.kwargs["allow_redirects"]
    assert post.call_args.kwargs["timeout"][1] > 12
    schema = post.call_args.kwargs["json"]["response_format"]["json_schema"]["schema"]
    assert "required" not in schema  # No visible match must still be representable.
    assert schema["properties"]["bbox_2d"]["maxItems"] == 4


def test_reader_auth_failure_explains_how_to_reconnect(local_icon_server):
    from PIL import Image

    from gaia.computer.providers.windows import icons

    config, _, post = local_icon_server
    config.vision_model = "Qwen3-VL-4B-Instruct-GGUF"
    post.return_value.status_code = 401
    with pytest.raises(ComputerError, match="saved Lemonade connection"):
        icons.locate(Image.new("RGB", (120, 120)), (0, 0), "menu")
    post.assert_called_once()


def test_qwen4_icon_search_uses_loaded_model_without_thinking(local_icon_server):
    from PIL import Image

    from gaia.computer.providers.windows import icons

    config, get, post = local_icon_server
    get.return_value.json.return_value = {
        "all_models_loaded": [
            {"model_name": "Qwen3-VL-4B-Instruct-GGUF"},
            {"model_name": config.default_model},
        ]
    }
    icons.locate(Image.new("RGB", (120, 120)), (0, 0), "menu")
    assert not get.call_args.kwargs["allow_redirects"]
    assert get.call_args.kwargs["headers"] == post.call_args.kwargs["headers"]
    body = post.call_args.kwargs["json"]
    assert body["model"] == config.default_model
    assert body["chat_template_kwargs"]["enable_thinking"] is False


@pytest.mark.parametrize(
    "entry",
    [
        {},
        {"model_name": ["bad"]},
        {"model_name": "fireworks.deepseek-v4p1-flash"},
        {"model_name": "Qwen4-35B-A3B-GGUF", "vision": False},
        {"model_name": "Qwen4-35B-A3B-GGUF", "labels": ["cloud"]},
    ],
)
def test_missing_local_reader_does_not_submit_pixels(local_icon_server, entry):
    from gaia.computer.providers.windows import icons

    _, get, post = local_icon_server
    get.return_value.json.return_value = {"all_models_loaded": [entry]}
    with pytest.raises(ComputerError, match="No local image reader"):
        icons.locate(None, (0, 0), "menu")
    post.assert_not_called()


def test_icon_reader_never_probes_remote_or_overrides_explicit_cloud_pin(
    local_icon_server, monkeypatch
):
    from gaia.computer.providers.windows import icons
    from gaia.llm import lemonade_client as llm

    config, get, post = local_icon_server
    config.vision_model = "fireworks.deepseek-v4p1-flash"
    with pytest.raises(ComputerError):
        icons._local_reader()
    config.vision_model = None
    monkeypatch.setattr(
        llm, "resolve_lemonade_base_url", lambda: "https://remote.example/api/v1"
    )
    with pytest.raises(ComputerError):
        icons._local_reader()
    get.assert_not_called()
    post.assert_not_called()


def _icon_window(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from PIL import Image

    from gaia.computer.providers.windows import icons, visual

    provider, _, _ = _window_ocr(monkeypatch)
    frame = Image.new("RGB", (200, 160), "black")
    frame.paste((255, 255, 255), (20, 20, 25, 25))
    monkeypatch.setattr(visual, "capture", lambda h: (frame, (0, 0)))
    locate = Mock(return_value=(10, 10, 40, 40))
    monkeypatch.setattr(icons, "locate", locate)
    provider._com = lambda fn: fn(
        SimpleNamespace(
            fingerprint=lambda h: [("before",)],
            cancel=SimpleNamespace(check=lambda: None),
        )
    )
    provider._win.click = Mock()
    (row,) = provider.find("control", "app visual icon menu")
    assert row.properties["role"] == "visual icon"
    assert row.properties["window_region"] == "top left"
    assert row.actions == ["click"]
    return provider, row, frame, locate


@pytest.mark.parametrize(
    "change",
    [
        "selected",
        "unchanged",
        "replaced",
        "moved",
        "disabled",
        "ambiguous",
        "nested button",
        "other",
        "already selected",
        "password",
        "hidden",
        "no selection",
    ],
)
def test_visual_navigation_fragment_requires_matching_selection(monkeypatch, change):
    from types import SimpleNamespace

    from gaia.computer.providers.windows import visual

    provider, _, _ = _window_ocr(monkeypatch)
    provider._win.classes[10] = "Chrome_WidgetWin_1"
    monkeypatch.setattr(c.time, "sleep", lambda _: None)
    monkeypatch.setattr(visual, "blank_content", lambda _: False)
    label = visual.Label("Threads", (40, 40, 60, 60), False)
    monkeypatch.setattr(visual, "read", lambda *args, **kwargs: label)
    clicks = []
    provider._win.click = lambda x, y, h, **kw: clicks.append((x, y, h))
    walks = []

    def walk(hwnd, *, listing):
        walks.append(hwnd)
        item = Identity(
            control_type=c.TREEITEM,
            runtime_id=(2,) if change == "replaced" and len(walks) > 1 else (1,),
            name="Other" if change == "other" else "Threads",
            rect=(41, 40, 70, 70) if change == "moved" else (20, 30, 100, 70),
            patterns=frozenset() if change == "no selection" else frozenset({c.SELECT}),
            is_password=change == "password",
        )
        state = {
            "enabled": change != "disabled",
            "offscreen": change == "hidden",
            "selected": change == "already selected"
            or (bool(clicks) and change == "selected"),
        }
        if change == "nested button":
            from dataclasses import replace

            button = replace(item, control_type=c.BUTTON, runtime_id=(3,))
            return [(item, state, None), (button, state, None)]
        return [(item, state, None)] * (2 if change == "ambiguous" else 1)

    ui = SimpleNamespace(walk=walk, cancel=SimpleNamespace(check=lambda: None))
    provider._com = lambda fn: fn(ui)
    (row,) = provider.find("control", "app visual label Threads")
    assert row.properties["source"] == "window image"
    if change not in ("selected", "unchanged", "replaced"):
        assert not row.actions
        return
    assert row.actions == ["click"]
    if change == "replaced":
        with pytest.raises(ComputerError):
            provider.act(row.address, "click", {})
        assert not clicks
        return
    result = provider.act(row.address, "click", {})
    assert clicks == [(50, 50, 10)]
    assert result["confirmed"] is (change == "selected")


@pytest.mark.parametrize(
    "case",
    [
        "selected",
        "rebuilt",
        "covered",
        "other",
        "already",
        "ambiguous",
        "transient",
        "unrelated",
        "disabled",
        "missing",
    ],
)
def test_icon_click_verifies_the_tab_under_the_image_point(monkeypatch, case):
    from unittest.mock import Mock

    provider, target, _, locate = _icon_window(monkeypatch)
    monkeypatch.setattr(c.time, "sleep", lambda _: None)
    ui, el = Mock(), Mock()
    provider._com = lambda fn: fn(ui)
    ui.fingerprint.return_value = [row(c.TABITEM, "menu", "Menu", sel=False)]
    ui.auto.CompareElements.side_effect = lambda a, b: a is b
    ui.auto.ElementFromPoint.return_value = (
        Mock(CurrentControlType=c.BUTTON) if case == "covered" else el
    )

    def walk(hwnd, *, listing):
        clicked = provider._win.click.called
        if clicked and case == "missing":
            return []
        live = ident(
            "Other" if case == "other" else "Menu",
            c.TABITEM,
            (c.SELECT,),
            rect=(0, 0, 100, 80),
            runtime_id=(2,) if clicked and case == "rebuilt" else (1,),
            automation_id="menu",
        )
        state = {
            "selected": case == "already"
            or (
                clicked
                and (
                    case in ("selected", "rebuilt")
                    or (case == "transient" and ui.walk.call_count == 2)
                )
            ),
            "enabled": case != "disabled",
            "offscreen": False,
        }
        return [(live, state, el)] * (2 if case == "ambiguous" else 1)

    ui.walk.side_effect = walk
    if case in ("covered", "other", "already", "ambiguous", "disabled"):
        with pytest.raises(ComputerError, match="Did not click"):
            provider.act(target.address, "click", {})
        provider._win.click.assert_not_called()
    else:
        result = provider.act(target.address, "click", {})
        assert result["confirmed"] is (case in ("selected", "rebuilt"))
        provider._win.click.assert_called_once()
        assert provider._win.click.call_args.args == (25, 25, 10)
    locate.assert_called_once()
    ui.fingerprint.assert_called_once()


@pytest.mark.parametrize(
    "case",
    [
        "changed",
        "delayed",
        "static",
        "hover",
        "ring",
        "negative",
        "blank",
        "moved",
        "resized",
        "transient",
        "unrelated",
        "switched",
        "caption",
        "shift",
        "stale",
    ],
)
def test_canvas_click_observes_only_stable_shape_replacement(monkeypatch, case):
    from types import SimpleNamespace

    from PIL import Image, ImageDraw, ImageOps

    from gaia.computer.providers.windows import icons, visual

    provider, _, _ = _window_ocr(monkeypatch)
    monkeypatch.setattr(c.time, "sleep", lambda _: None)
    start = Image.new("RGB", (300, 200), "black")
    ImageDraw.Draw(start).polygon([(85, 80), (85, 120), (118, 100)], fill="white")
    end = Image.new("RGB", start.size, "black")
    end.paste("white", (85, 80, 94, 121))
    end.paste("white", (106, 80, 115, 121))
    if case in ("static", "unrelated", "ring"):
        end = start.copy()
        if case == "unrelated":
            end.paste("white", (180, 90, 210, 100))
        if case == "ring":
            ImageDraw.Draw(end).rectangle((70, 70, 129, 129), outline="white", width=3)
    elif case == "negative":
        end = ImageOps.invert(start)
    elif case == "hover":
        end = start.point(lambda v: 50 + v // 2)
    elif case == "blank":
        end.paste("black", (0, 0, 300, 200))
    elif case == "shift":
        end.paste("black", (0, 0, 300, 200))
        end.paste(start, (5, 0))
    elif case == "resized":
        end = end.crop((0, 0, 290, 200))
    monkeypatch.setattr(icons, "locate", lambda *a: (70, 70, 130, 130))
    live = []
    sent = []

    def capture(hwnd):
        if not sent:
            return start, (1, 0) if case == "stale" and listed else (0, 0)
        live.append(1)
        if case == "switched" and len(live) == 2:
            provider._win.foreground = lambda: 11
        if (case == "transient" and len(live) > 1) or (
            case == "delayed" and len(live) == 1
        ):
            return start, (0, 0)
        return end, (1, 0) if case == "moved" else (0, 0)

    monkeypatch.setattr(visual, "capture", capture)
    provider._win.click = lambda x, y, h, **kw: sent.append((x, y, h))
    provider._com = lambda fn: fn(
        SimpleNamespace(
            cancel=SimpleNamespace(check=lambda: None),
            fingerprint=lambda h: (
                [row(c.BUTTON, "close", "Close")] if case == "caption" else []
            ),
        )
    )
    listed = False
    (target,) = provider.find("control", "app visual icon play")
    listed = True
    if case == "stale":
        with pytest.raises(ComputerError):
            provider.act(target.address, "click", {})
        assert not sent
        return
    outcome = provider.act(target.address, "click", {})
    assert sent == [(100, 100, 10)]
    assert outcome["confirmed"] is (case in ("changed", "delayed", "caption"))
    if outcome["confirmed"]:
        assert len(live) >= 2
        assert "visual label" in outcome["detail"]
        assert "now" not in outcome


@pytest.mark.parametrize("kind", ["label", "icon"])
@pytest.mark.parametrize(
    "case", ["before", "glide", "twice", "reflow", "resize", "stale", "replaced"]
)
def test_visual_aim_follows_only_verified_window_translation(monkeypatch, kind, case):
    from unittest.mock import Mock

    from PIL import Image

    from gaia.computer.providers.windows import visual

    if kind == "icon":
        provider, target, frame, locate = _icon_window(monkeypatch)
        centre = 25
    else:
        provider, label, _ = _window_ocr(monkeypatch)
        (target,) = provider.find("control", "app visual label Timer")
        frame = Image.new("RGB", (300, 200))
        centre = 50

    win = provider._win
    win.click = Mock(return_value=None)
    provider._pointer = Mock()
    monkeypatch.setattr(c.time, "sleep", lambda _: None)
    monkeypatch.setattr(c, "_wait_for_preview", lambda _: None)
    point = [-640, 85] if case == "before" else [0, 0]
    win.window_frame = lambda hwnd: (
        (0, 0, *frame.size) if case == "stale" else (*point, *frame.size)
    )

    def show(x, y, marker, label):
        if case == "twice":
            point[0] += 80
        elif case != "before":
            point[:] = [-640, 85]
        if case == "replaced":
            win.pids[10] += 1

    provider._pointer.show.side_effect = show

    def capture(hwnd):
        if point[0] and case == "resize":
            return frame.resize((frame.width + 10, frame.height)), tuple(point)
        if point[0] and case == "reflow" and kind == "icon":
            return Image.new("RGB", frame.size), tuple(point)
        return frame, tuple(point)

    def read(image, origin, query, verify=False):
        if verify:
            return None
        x, y = origin
        if x and case == "reflow":
            x += 5
        return visual.Label("Timer", (40 + x, 40 + y, 60 + x, 60 + y), True)

    monkeypatch.setattr(visual, "capture", capture)
    monkeypatch.setattr(visual, "read", read)
    hwnd, gen, n, item = provider._entry(target.address)

    def run():
        return provider._visual_click(
            hwnd, gen, n, item, c.action_risk(item, "click"), (1, lambda: None)
        )

    if case in ("before", "glide"):
        result = run()
        assert result["confirmed"] == (kind == "label")
        win.click.assert_called_once()
        assert win.click.call_args.args == (centre - 640, centre + 85, 10)
        assert win.click.call_args.kwargs["visual_frame"] == (-640, 85, *frame.size)
        assert provider._pointer.show.call_count == (1 if case == "before" else 2)
    else:
        with pytest.raises(ComputerError):
            run()
        win.click.assert_not_called()
    if kind == "icon":
        locate.assert_called_once()


@pytest.mark.parametrize("case", ["moved", "covered", "focus", "unavailable"])
def test_visual_click_final_native_hit_test_aborts_before_input(case):
    import ctypes
    from ctypes import wintypes
    from unittest.mock import Mock

    win = object.__new__(c._Win32)
    win.ctypes, win.wt = ctypes, wintypes
    win.user32 = api = Mock()
    api.GetSystemMetrics.side_effect = {76: 0, 77: 0, 78: 1920, 79: 1080}.__getitem__

    def rect(hwnd, pointer):
        pointer._obj.left = 5 if case == "moved" else 0
        pointer._obj.right = pointer._obj.left + 200
        pointer._obj.bottom = 160
        return case != "unavailable"

    api.GetWindowRect.side_effect = rect
    api.GetAncestor.side_effect = lambda hwnd, mode: hwnd
    api.GetForegroundWindow.return_value = 11 if case == "focus" else 10
    api.WindowFromPoint.return_value = 11 if case == "covered" else 10
    with pytest.raises(ComputerError, match="Did not click"):
        win.click(25, 25, 10, visual_frame=(0, 0, 200, 160))
    api.SendInput.assert_not_called()


@pytest.mark.parametrize("case", ["once", "twice", "resize", "changed", "missing"])
def test_visual_lookup_discards_only_a_torn_translation(monkeypatch, case):
    from unittest.mock import Mock

    from gaia.computer.providers.windows import visual

    provider, label, _ = _window_ocr(monkeypatch)
    (target,) = provider.find("control", "app visual label Timer")
    old = (0, 0, 300, 200)
    new = (-400, 200, 300, 200)
    if case == "resize":
        new = (-400, 200, 320, 200)
    positions = [old, new, old if case == "twice" else new]
    provider._win.window_frame = Mock(side_effect=positions + [new] * 4)
    from PIL import Image

    frame = Image.new("RGB", new[2:], "white")
    monkeypatch.setattr(visual, "capture", lambda hwnd: (frame, new[:2]))
    x, y = new[:2]
    if case == "changed":
        x += 7
    after = visual.Label("Timer", (x + 40, y + 40, x + 60, y + 60), True)
    read = Mock(side_effect=[None, None if case == "missing" else after])
    monkeypatch.setattr(visual, "read", read)
    if case == "once":
        assert provider._current(target.address)[2].centre() == (-350, 250)
    else:
        with pytest.raises(ComputerError):
            provider._current(target.address)
    assert read.call_count == (1 if case == "resize" else 2)


@pytest.mark.parametrize(
    "case", ["translation", "unrelated", "changed", "resize", "unstable", "gone"]
)
def test_icon_discovery_rechecks_the_candidate_before_listing(monkeypatch, case):
    from unittest.mock import Mock

    from gaia.computer.providers.windows import icons, visual

    provider, _, first, _ = _icon_window(monkeypatch)
    next_frame = first.copy()
    origin = (0, 0)
    if case == "translation":
        origin = (-480, 30)
    elif case == "unrelated":
        next_frame.paste("white", (80, 80, 90, 90))
    elif case == "resize":
        next_frame = next_frame.crop((0, 0, 180, 150))
    else:
        next_frame.paste("black", (10, 10, 40, 40))
        next_frame.paste("white", (90, 20, 95, 25))
    last = first if case == "unstable" else next_frame
    captures = iter([(first, (0, 0)), (next_frame, origin), (last, origin)])
    monkeypatch.setattr(visual, "capture", lambda h: next(captures))
    second = None if case == "gone" else (80, 10, 110, 40)
    if case == "resize":
        second = (10, 10, 40, 40)
    locate = Mock(side_effect=[(10, 10, 40, 40), second])
    monkeypatch.setattr(icons, "locate", locate)
    if case == "unstable":
        with pytest.raises(ComputerError, match="icon kept changing"):
            provider.find("control", "app visual icon menu")
    else:
        rows = provider.find("control", "app visual icon menu")
        if case == "gone":
            assert not rows
        else:
            (target,) = rows
            assert target.actions == ["click"]
            assert target.properties["window_region"] == (
                "top center" if case == "changed" else "top left"
            )
            _, _, _, listed = provider._entry(target.address)
            assert listed.visual_frame == (*origin, *next_frame.size)
            assert listed.centre() == (
                origin[0] + (95 if case == "changed" else 25),
                origin[1] + 25,
            )
    assert locate.call_count == (1 if case in ("translation", "unrelated") else 2)
    provider._win.click.assert_not_called()


@pytest.mark.parametrize(
    "name,direction",
    [
        ("bottom status bar zoom in", 1),
        ("zoom out", -1),
        ("zoom", None),
        ("volume down", -1),
        ("brightness up", 1),
        ("magnifying glass", None),
    ],
)
def test_visual_adjustment_needs_explicit_direction(name, direction):
    step = c._icon_adjustment(name)
    assert (step[1] if step else None) == direction


def test_slider_verification_requires_same_adjacent_control_and_direction():
    icon = (205, 45, 225, 65)
    slider = Identity(
        name="Zoom", control_type=c.SLIDER, runtime_id=(1,), rect=(80, 40, 200, 70)
    )
    state = {"enabled": True, "offscreen": False, "range": 100}
    row = slider, state, None
    before = c._nearby_slider([row], icon, "zoom")
    assert before == ((1,), slider.rect, 100)
    assert c._nearby_slider([row, row], icon, "zoom") is None
    assert c._nearby_slider([row], icon, "volume") is None
    assert c._nearby_slider([row], (320, 45, 340, 65), "zoom") is None
    assert c._nearby_slider([row], (205, 145, 225, 165), "zoom") is None
    for wrong in ({"enabled": False}, {"offscreen": True}, {"range": float("nan")}):
        assert (
            c._nearby_slider([(slider, dict(state, **wrong), None)], icon, "zoom")
            is None
        )
    after = ((1,), slider.rect, 110)
    assert c._slider_change(before, after, 1) == ("slider", 110)
    assert c._slider_change(before, after, -1) is None
    assert c._slider_change(before, ((2,), slider.rect, 110), 1) is None
    assert c._slider_change(before, before, 1) is None
    assert c._slider_change(before, None, 1) is None


def test_icon_discovery_rejects_replaced_window_during_inference(monkeypatch):
    from gaia.computer.providers.windows import icons

    provider, _, _, _ = _icon_window(monkeypatch)

    def replace_window(*args):
        provider._win.pid = lambda h: 987654
        return (10, 10, 40, 40)

    monkeypatch.setattr(icons, "locate", replace_window)
    with pytest.raises(ComputerError, match="window changed"):
        provider.find("control", "app visual icon menu")
    provider._win.click.assert_not_called()


def test_changed_icon_rejected_without_a_second_model_call(monkeypatch):
    provider, row, frame, locate = _icon_window(monkeypatch)
    frame.paste((255, 255, 255), (30, 30, 35, 35))
    with pytest.raises(ComputerError, match="changed or moved"):
        provider.act(row.address, "click", {})
    provider._win.click.assert_not_called()
    locate.assert_called_once()


@pytest.mark.parametrize(
    "case", ["owned", "foreign", "orphan", "background", "dialog", "label", "extra"]
)
def test_visual_menu_disambiguates_only_owned_winui_popup(monkeypatch, case):
    provider, _, _ = _window_ocr(monkeypatch)
    win = provider._win
    win.pids[12] = 6 if case == "foreign" else 5
    # This fixture represents an actual menu, not a passive tooltip.
    monkeypatch.setattr(provider, "_tooltip_only", lambda hwnd: False)
    popup = "Microsoft.UI.Content.PopupWindowSiteBridge"
    win.classes[12] = "Dialog" if case == "dialog" else popup
    win.owner = lambda hwnd: 0 if case == "orphan" else 10
    win.foreground = lambda: 12 if case == "background" else 10
    handles = [12, 10]
    if case == "extra":
        win.pids[14] = 5
        win.classes[14] = "Win"
        handles.append(14)
    win.top_windows = lambda: handles
    monkeypatch.setattr(provider, "_window_app", lambda hwnd: "app")
    seen = []

    def lookup(info, words, *, icon, menu):
        seen.append((info.hwnd, menu))
        return []

    monkeypatch.setattr(provider, "_visual_list", lookup)
    if case == "owned":
        provider.find("control", "app visual menu View")
        assert seen == [(10, True)]
    else:
        query = "app visual label View" if case == "label" else "app visual menu View"
        with pytest.raises(ComputerError, match="single window"):
            provider.find("control", query)
        assert seen == []


@pytest.mark.parametrize("case", ["swatch", "tool", "mismatch", "menu", "foreign"])
def test_background_palette_ignores_only_its_own_verified_tooltip(monkeypatch, case):
    from unittest.mock import Mock

    provider, _, _ = _window_ocr(monkeypatch)
    win = provider._win
    win.pids[12] = 6 if case == "foreign" else 5
    win.classes[12] = c.WINUI_POPUP
    win.owner = lambda hwnd: 10
    win.foreground = lambda: 80
    win.top_windows = lambda: [12, 10]
    provider.input_guard = Mock()
    monkeypatch.setattr(provider, "_window_app", lambda hwnd: "app")
    monkeypatch.setattr(provider, "_tooltip_only", lambda hwnd: case != "menu")
    lookup = Mock(return_value=[])
    monkeypatch.setattr(provider, "_visual_list", lookup)
    query = "tool palette move" if case == "tool" else "black swatch"
    provider.toolbar_request = "blue swatch" if case == "mismatch" else query
    if case in ("tool", "swatch"):
        provider.find("control", "app visual icon " + query)
        assert lookup.call_args.args[0].hwnd == 10
    else:
        with pytest.raises(ComputerError, match="single window"):
            provider.find("control", "app visual icon " + query)
        lookup.assert_not_called()


@pytest.mark.parametrize("case", ["same", "different", "state", "orphan", "missing"])
def test_winui_menu_items_need_matching_runtime_identity_and_state(monkeypatch, case):
    provider, _, _ = _window_ocr(monkeypatch)
    win = provider._win
    win.pids[12] = 5
    win.classes[12] = c.WINUI_POPUP
    win.owner = lambda hwnd: 0 if case == "orphan" else 10
    win.top_windows = lambda: [12, 10]
    monkeypatch.setattr(provider, "_window_app", lambda hwnd: "app")

    def lookup(info, words):
        rid = (1, info.hwnd if case == "different" else 5)
        item = ident(
            "Replace",
            c.MENUITEM,
            (c.INVOKE,),
            runtime_id=() if case == "missing" else rid,
        )
        gen, (n,) = provider._table.register(
            info.hwnd, info.pid, info.class_name, [item]
        )
        return [
            c.Resource(
                c.control_address(info.hwnd, gen, n),
                item.name,
                c.control_properties(
                    item, {"enabled": case != "state" or info.hwnd == 10}
                ),
                [],
                item.actions,
            )
        ]

    monkeypatch.setattr(provider, "_find_in", lookup)
    rows = provider.find("control", "app Replace")
    handles = [c.parse_control_address(r.address)[0] for r in rows]
    assert handles == ([10] if case == "same" else [12, 10])


@pytest.mark.parametrize(
    "case",
    [
        "tooltip",
        "menu",
        "dialog",
        "picker",
        "oversize",
        "orphan",
        "foreign",
        "background",
    ],
)
def test_visual_winui_tooltip_needs_a_single_foreground_owner(monkeypatch, case):
    from unittest.mock import Mock

    provider, _, _ = _window_ocr(monkeypatch)
    win = provider._win
    win.pids[12] = 6 if case == "foreign" else 5
    win.classes[12] = c.WINUI_POPUP
    win.top_windows = lambda: [12, 10]
    win.owner = lambda hwnd: 0 if case == "orphan" else 10
    win.foreground = lambda: 12 if case == "background" else 10
    monkeypatch.setattr(provider, "_window_app", lambda hwnd: "app")

    ui = Mock()
    ui.walk.return_value = []
    provider._com = lambda fn: fn(ui)
    types = [50033, 50032, 50022, 50020]
    if case == "menu":
        types.append(50011)
    if case == "dialog":
        types.remove(50022)
    if case == "picker":
        types.append(50000)
    if case == "oversize":
        types.extend([50020] * 12)
    items = ui.auto.ElementFromHandle.return_value.FindAll.return_value
    items.Length = len(types)
    items.GetElement.side_effect = lambda i: Mock(CurrentControlType=types[i])
    if case == "tooltip":
        assert provider.find("control", "app visual label timer")[0].name == "Timer"
        ui.auto.ElementFromHandle.assert_called_once_with(12)
    else:
        with pytest.raises(ComputerError, match="single window"):
            provider.find("control", "app visual label timer")


def test_visual_lookup_ignores_only_xaml_popup_beside_foreground_frame(monkeypatch):
    provider, _, _ = _window_ocr(monkeypatch)
    win = provider._win
    win.pids[12] = 5
    win.classes.update({10: "ApplicationFrameWindow", 12: "Xaml_WindowedPopupClass"})
    win.top_windows = lambda: [12, 10]
    monkeypatch.setattr(provider, "_window_app", lambda hwnd: "app")
    assert provider.find("control", "app visual label timer")[0].name == "Timer"
    win.foreground = lambda: 12
    with pytest.raises(ComputerError, match="single window"):
        provider.find("control", "app visual label timer")
    win.foreground = lambda: 10
    win.classes[12] = "ApplicationFrameWindow"
    with pytest.raises(ComputerError, match="single window"):
        provider.find("control", "app visual label timer")


@pytest.mark.parametrize(
    "states, confirmed",
    [
        ("00000", False),  # Clock ticks and focus moves, pane stays closed.
        ("01000", False),  # A transient tooltip.
        ("01010", False),  # Unstable animation.
        ("00011", True),  # Delayed pane.
        ("011", True),  # Responsive pane needs just two samples.
    ],
)
def test_icon_click_requires_a_stable_interactive_change(
    monkeypatch, states, confirmed
):
    from types import SimpleNamespace

    provider, target, _, locate = _icon_window(monkeypatch)
    samples = iter(enumerate(states))

    def fingerprint(hwnd, *, visible_text=None):
        tick, expanded = next(samples)
        return [
            row(c.TEXT, "clock", str(tick)),
            row(c.BUTTON, "menu", "Menu", exp=int(expanded), focus=tick > 0),
        ]

    provider._com = lambda fn: fn(
        SimpleNamespace(
            fingerprint=fingerprint, cancel=SimpleNamespace(check=lambda: None)
        )
    )
    monkeypatch.setattr(c.time, "sleep", lambda _: None)
    outcome = provider.act(target.address, "click", {})
    assert outcome["confirmed"] is confirmed
    if confirmed:
        assert outcome["changed"] == ["Menu"]
        assert "exact label as query" in outcome["detail"]
        assert "Do not click again" in outcome["detail"]
    else:
        assert "changed" not in outcome
    provider._win.click.assert_called_once()
    locate.assert_called_once()


@pytest.mark.parametrize("dedicated", [True, False])
def test_icon_output_contract(monkeypatch, dedicated):
    from unittest.mock import Mock

    import requests
    from PIL import Image

    from gaia.computer.providers.windows import icons

    monkeypatch.delenv("GAIA_COMPUTER_VISION_PORT", raising=False)
    if dedicated:
        monkeypatch.setenv("GAIA_COMPUTER_VISION_PORT", "18758")
    else:
        monkeypatch.setattr(icons, "_local_reader", lambda: ("localhost", "vl", {}))
    response = Mock(status_code=200)
    response.json.return_value = {"choices": [{"message": {"content": "{}"}}]}
    post = Mock(return_value=response)
    monkeypatch.setattr(requests.Session, "post", post)
    assert icons.locate(Image.new("RGB", (200, 160)), (0, 0), "menu") is None
    payload = post.call_args.kwargs["json"]
    if dedicated:
        schema = payload["response_format"]["json_schema"]["schema"]
        assert "required" not in schema
        box = schema["properties"]["bbox_2d"]
        assert box["items"]["type"] == "integer"
        assert box["minItems"] == box["maxItems"] == 4
    else:
        assert "response_format" not in payload


def test_caption_buttons_do_not_make_a_blank_electron_window_readable():
    from PIL import Image

    from gaia.computer.providers.windows import visual

    frame = Image.new("RGB", (1015, 807), (26, 29, 33))
    frame.paste("white", (975, 12, 988, 28))
    assert visual.blank_content(frame)
    for point in ((20, 15), (500, 30), (994, 80), (600, 300)):
        ready = frame.copy()
        ready.putpixel(point, (120, 120, 120))
        assert not visual.blank_content(ready)
    assert not visual.blank_content(frame.crop((0, 0, 180, 100)))


@pytest.mark.parametrize("loads", [True, False])
def test_blank_electron_surface_rechecks_once_before_ocr(monkeypatch, loads):
    from unittest.mock import Mock

    from PIL import Image

    from gaia.computer.providers.windows import visual

    provider, label, _ = _window_ocr(monkeypatch)
    info = provider._window_info(10)
    info = c.WindowInfo(10, pid=info.pid, app=info.app, class_name="Chrome_WidgetWin_1")
    frame = Image.new("RGB", (640, 480), "black")
    later = frame.copy()
    if loads:
        later.paste("white", label.rect)
    capture = Mock(side_effect=[(frame, (0, 0)), (later, (0, 0))])
    read = Mock(return_value=label)
    monkeypatch.setattr(visual, "capture", capture)
    monkeypatch.setattr(visual, "read", read)
    monkeypatch.setattr(c.time, "sleep", lambda _: None)
    if loads:
        assert provider._visual_match(info, "Timer").rect == label.rect
        read.assert_called_once()
    else:
        with pytest.raises(ComputerError, match="blank frame"):
            provider._visual_match(info, "Timer")
        read.assert_not_called()
    assert capture.call_count == 2


def test_electron_blank_frame_after_click_is_not_success(monkeypatch):
    from unittest.mock import Mock

    from PIL import Image

    from gaia.computer.providers.windows import visual

    provider, label, _ = _window_ocr(monkeypatch)
    provider._win.class_name = lambda hwnd: "Chrome_WidgetWin_1"
    provider._win.click = Mock()
    active = Image.new("RGB", (640, 480), "black")
    active.paste("white", label.rect)
    blank = Image.new("RGB", active.size, "black")
    blank.paste("white", (600, 12, 612, 22))
    monkeypatch.setattr(c.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        visual,
        "capture",
        lambda hwnd: (blank if provider._win.click.called else active, (0, 0)),
    )
    monkeypatch.setattr(
        visual, "read", lambda *args, verify=False: None if verify else label
    )
    (target,) = provider.find("control", "app visual label Timer")
    outcome = provider.act(target.address, "click", {})
    provider._win.click.assert_called_once()
    assert not outcome["confirmed"]


@pytest.mark.parametrize(
    "condition", ["transient", "persistent", "replaced", "timeout"]
)
def test_verification_retries_only_stale_reads_for_same_window(monkeypatch, condition):
    from unittest.mock import Mock

    provider, _ = _provider_with(ident())
    clock = [0.0]
    monkeypatch.setattr(c.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(c.time, "sleep", lambda d: clock.__setitem__(0, clock[0] + d))
    owner = (provider.win.pid(10), provider.win.class_name(10))
    monkeypatch.setattr(
        provider._table, "owner", lambda h: None if condition == "replaced" else owner
    )
    unavailable = c.NotFound("control", "gone")
    provider._com = Mock(side_effect=unavailable)
    if condition == "transient":
        provider._com.side_effect = [unavailable, {"gone": True}]
    if condition == "timeout":
        provider._com.side_effect = ComputerError("timeout")
    provider._win.click = Mock()
    result = provider._confirm(10, 1, 1, ident(), "click", "", {}, "")
    assert result["confirmed"] is (condition == "transient")
    if condition == "persistent":
        assert 1 < provider._com.call_count < 20
    else:
        assert provider._com.call_count == (2 if condition == "transient" else 1)
    provider._win.click.assert_not_called()


@pytest.mark.parametrize("case", ["ready", "password", "moved", "closed", "blurred"])
def test_dismiss_requires_the_same_focused_dropdown(case):
    from unittest.mock import Mock

    ui, provider = Mock(), Mock()
    ui.COMError = OSError
    target = ident(
        "Query",
        c.COMBOBOX,
        (c.EXPAND,),
        dismissible=True,
        is_password=case == "password",
    )
    state = {"expanded": 0 if case == "closed" else 1, "focused": case != "blurred"}
    ui.auto.CompareElements.return_value = case != "moved"
    provider._fresh_or_refuse.return_value = (object(), target, state)

    def send():
        ControlProvider._perform(
            provider, ui, 10, 1, 1, target, "dismiss", "", Risk.REVERSIBLE
        )

    if case == "ready":
        send()
        provider.win.dismiss.assert_called_once_with(10, ui.cancel.check)
    else:
        with pytest.raises(Refused):
            send()
        provider.win.dismiss.assert_not_called()


def test_dismiss_confirmation_requires_closed_or_gone():
    assert c._judge("dismiss", "", {}, {"state": {"expanded": 0}})["confirmed"]
    assert c._judge("dismiss", "", {}, {"gone": True})["confirmed"]
    assert c._judge("dismiss", "", {}, {"state": {"expanded": 1}}) is None
    assert "dismiss" not in ident("Query", c.COMBOBOX, (c.EXPAND,)).actions
    assert "dismiss" not in ident("Query", c.EDIT, (c.VALUE,), dismissible=True).actions


@pytest.mark.parametrize("case", ["ready", "modifier", "background", "partial"])
def test_dismiss_sends_only_escape_to_the_foreground_window(case):
    import ctypes
    from ctypes import wintypes
    from unittest.mock import Mock

    win = object.__new__(c._Win32)
    win.ctypes, win.wt = ctypes, wintypes
    win.foreground = lambda: 20 if case == "background" else 10
    win.user32 = Mock()
    win.user32.GetAsyncKeyState.return_value = 0x8000 if case == "modifier" else 0
    win.user32.SendInput.return_value = 1 if case == "partial" else 2
    if case in ("background", "modifier"):
        with pytest.raises(Refused):
            win.dismiss(10, lambda: None)
        win.user32.SendInput.assert_not_called()
        return
    if case == "partial":
        with pytest.raises(c.NotConfirmed):
            win.dismiss(10, lambda: None)
    else:
        win.dismiss(10, lambda: None)
    win.user32.SendInput.assert_called_once()
    count, buf, _ = win.user32.SendInput.call_args.args
    assert count == 2
    assert [(e.type, e.u.ki.wVk, e.u.ki.dwFlags) for e in buf._obj] == [
        (1, 27, 0),
        (1, 27, 2),
    ]


@pytest.mark.parametrize(
    "case", ["ready", "modifier", "background", "partial", "interrupt"]
)
def test_classic_search_sends_unicode_without_submit(case):
    import ctypes
    from ctypes import wintypes
    from unittest.mock import Mock

    win = object.__new__(c._Win32)
    win.ctypes, win.wt = ctypes, wintypes
    win.foreground = lambda: 20 if case == "background" else 10
    win.user32 = Mock()
    win.user32.GetAsyncKeyState.return_value = 0x8000 if case == "modifier" else 0
    win.user32.SendInput.return_value = 1 if case == "partial" else 6
    check = Mock(side_effect=Refused("Interrupted") if case == "interrupt" else None)
    if case in ("background", "modifier", "interrupt"):
        with pytest.raises(Refused):
            win.type_query(10, check, "a😀")
        win.user32.SendInput.assert_not_called()
        return
    if case == "partial":
        with pytest.raises(c.NotConfirmed):
            win.type_query(10, check, "a😀")
    else:
        win.type_query(10, check, "a😀")
    win.user32.SendInput.assert_called_once()
    count, buf, _ = win.user32.SendInput.call_args.args
    assert count == 6
    assert [(e.type, e.u.ki.wVk, e.u.ki.wScan, e.u.ki.dwFlags) for e in buf._obj] == [
        (1, 0, code, flags) for code in (97, 0xD83D, 0xDE00) for flags in (4, 6)
    ]


def test_classic_search_is_limited_to_printable_text_and_empty_edit_fields():
    from dataclasses import replace

    field = ident(
        "Search for :",
        c.DOCUMENT,
        (c.VALUE,),
        class_name="Edit",
        runtime_id=(42, 1),
        focusable=True,
    )
    assert c._classic_search(field, "EURO SIGN")
    for text in ("", "\n", "a\tb", "\x1b", "s" * 129):
        assert not c._classic_search(field, text)
    for other in (
        replace(field, name="Contents"),
        replace(field, is_password=True),
        replace(field, read_only=True),
        replace(field, has_text=True),
        replace(field, runtime_id=()),
        replace(field, focusable=False),
    ):
        assert not c._classic_search(other, "text")


def test_dismiss_watches_for_user_input_after_gaia_key():
    from unittest.mock import Mock

    provider, address = _provider_with(
        ident("Query", c.COMBOBOX, (c.EXPAND,), dismissible=True)
    )
    provider.visible_to = lambda app: True
    provider._check_window = Mock()
    provider._win.foreground = lambda: 0
    provider.input_guard = Mock()
    old = Mock()
    provider.input_guard.checkpoint.return_value = (100, old)
    provider._baseline = Mock(return_value={})
    provider._com = Mock(return_value="")
    provider._confirm = Mock(return_value={"confirmed": True})
    assert provider.act(address, "dismiss", {})["confirmed"]
    old.assert_not_called()
    provider.input_guard.watch.return_value.assert_called_once()


@pytest.mark.parametrize("patterns", [(c.INVOKE,), (c.INVOKE, c.EXPAND)])
def test_split_button_click_targets_primary_command(patterns):
    from dataclasses import replace

    item = ident("Restore", c.SPLITBUTTON, patterns, rect=(-120, 10, -60, 40))
    assert item.actions[0] == "press"
    assert "click" in item.actions
    assert item.click_point() == (-100, 25)
    assert replace(item, control_type=c.BUTTON).click_point() == (-90, 25)
    for unsafe in (
        replace(item, patterns=frozenset({c.EXPAND})),
        replace(item, is_password=True),
        replace(item, name="Delete"),
        replace(item, name=""),
    ):
        assert "click" not in unsafe.actions
    with pytest.raises(Refused):
        replace(item, rect=(0, 0, 5, 20)).click_point()


@pytest.mark.parametrize("case", ["child", "disabled", "hidden", "renamed"])
def test_split_button_rechecks_primary_hit_before_input(case):
    from dataclasses import replace
    from unittest.mock import Mock

    item = ident("Restore", c.SPLITBUTTON, rect=(10, 10, 70, 40))
    provider, _ = _provider_with(item)
    win = provider._win = Mock()
    provider.focus_window = Mock(return_value=True)
    provider._com = lambda fn: fn(ui)
    ui, el = Mock(), Mock()
    child = Mock(CurrentControlType=c.BUTTON)
    ui.auto.ElementFromPoint.return_value = child
    ui.auto.CompareElements.side_effect = lambda a, b: a is b
    ui.auto.ControlViewWalker.GetParentElement.return_value = el
    live = replace(item, name="Other") if case == "renamed" else item
    state = {"enabled": case != "disabled", "offscreen": case == "hidden"}
    provider._fresh_or_refuse = Mock(return_value=(el, live, state))
    with pytest.raises((ComputerError, Refused)):
        provider._click(10, 1, 1, item, Risk.REVERSIBLE)
    win.click.assert_not_called()
    ui.auto.ControlViewWalker.GetParentElement.assert_not_called()


@pytest.mark.parametrize("patterns", [(c.EXPAND,), (c.EXPAND, c.INVOKE)])
def test_mouse_click_for_expandable_sidebar_buttons(patterns):
    target = ident("Hide sidebar", patterns=patterns, focusable=True)
    assert target.actions[-2:] == ["click", "focus"]
    assert {"expand", "collapse"}.issubset(target.actions)
    for button in (
        ident("Close", patterns=patterns),
        ident("", patterns=patterns),
        ident("Delete", patterns=patterns),
        ident("Show sidebar", patterns=patterns, is_password=True),
        ident("Query", c.COMBOBOX, patterns),
    ):
        assert "click" not in button.actions


@pytest.mark.parametrize(
    "case", ["pair", "other", "switch", "moved", "disabled", "secret", "invoke"]
)
def test_winui_shape_grid_lists_one_actionable_toggle(case):
    from dataclasses import replace
    from unittest.mock import Mock

    provider, _ = _provider_with(ident())
    ui = Mock(live={})
    wrapper = ident(
        "Oval", c.LISTITEM, (), class_name="GridViewItem", rect=(10, 20, 32, 42)
    )
    button = ident(
        "Oval",
        c.BUTTON,
        (c.TOGGLE,),
        class_name="ToggleButton",
        runtime_id=(1,),
        rect=(11, 21, 31, 41),
        focusable=True,
    )
    if case == "other":
        wrapper = replace(wrapper, name="Other")
    if case == "switch":
        button = replace(button, class_name="ToggleSwitch")
    if case == "moved":
        button = replace(button, rect=(33, 21, 53, 41))
    if case == "secret":
        button = replace(button, is_password=True)
    if case == "invoke":
        wrapper = replace(wrapper, patterns=frozenset({c.INVOKE}))
    ui.walk.return_value = [
        (wrapper, {}, Mock()),
        (
            button,
            {"enabled": case != "disabled", "offscreen": False, "toggle": 0},
            Mock(),
        ),
    ]
    _, rows = provider._list(ui, c.WindowInfo(10, pid=5, app="test", class_name="Win"))
    assert len(rows) == (1 if case == "pair" else 2)
    if case == "pair":
        assert rows[0][1].actions == ["toggle", "click", "focus"]
    if case in ("switch", "secret"):
        assert "click" not in button.actions


@pytest.mark.parametrize(
    "case",
    [
        "on",
        "off",
        "mixed",
        "stale",
        "transient",
        "nochange",
        "replaced",
        "changed_type",
    ],
)
@pytest.mark.parametrize("checkbox", [True, False])
def test_physical_toggle_needs_stable_button_state(monkeypatch, case, checkbox):
    from dataclasses import replace
    from unittest.mock import Mock

    target = ident(
        "Oval",
        c.BUTTON,
        (c.TOGGLE,),
        class_name="ToggleButton",
        runtime_id=(1,),
        rect=(11, 21, 31, 41),
    )
    if checkbox:
        target = replace(
            target,
            name="Show details",
            control_type=c.CHECKBOX,
            class_name="Button",
            patterns=frozenset({c.INVOKE, c.TOGGLE}),
        )
        assert target.actions == ["toggle", "click"]
        for unsafe in (
            replace(target, name="Delete"),
            replace(target, is_password=True),
            replace(target, class_name="ToggleSwitch"),
            replace(target, runtime_id=()),
        ):
            assert "click" not in unsafe.actions
    provider, _ = _provider_with(target)
    win = provider._win = Mock()
    win.foreground.return_value = 10
    win.pid.return_value = 5
    win.class_name.return_value = "Win"
    provider._pointer = Mock()
    provider.focus_window = Mock(return_value=True)
    provider._require_visible = Mock()
    provider._check_window = Mock()
    ui, el = Mock(), Mock()
    ui.auto.ElementFromPoint.return_value = el
    ui.auto.CompareElements.side_effect = lambda a, b: a is b
    provider._com = lambda fn: fn(ui)
    monkeypatch.setattr(c.time, "sleep", lambda _: None)
    old = int(case == "off")

    def fresh(*args):
        state = 2 if case == "mixed" else old
        if case == "stale" and provider._pointer.show.called:
            state = 1
        return el, target, {"enabled": True, "toggle": state}

    provider._fresh_or_refuse = fresh

    def walk(hwnd, listing):
        live = target
        if case == "replaced":
            live = replace(target, runtime_id=(9,))
        if case == "changed_type":
            live = replace(target, patterns=frozenset({c.INVOKE}))
        new = (
            old
            if case == "nochange" or (case == "transient" and ui.walk.call_count > 1)
            else 1 - old
        )
        return [(live, {"enabled": True, "offscreen": False, "toggle": new}, el)]

    ui.walk.side_effect = walk

    def run():
        return provider._click(10, 1, 1, target, Risk.REVERSIBLE, (123, lambda: None))

    if case in ("stale", "mixed"):
        with pytest.raises(ComputerError):
            run()
        win.click.assert_not_called()
    else:
        result = run()
        win.click.assert_called_once_with(21, 31, 10, on_sent=provider._pointer.pulse)
        assert result["confirmed"] is (case in ("on", "off"))
        if result["confirmed"]:
            assert result["now"] == case
    ui.fingerprint.assert_not_called()


def test_calculator_turn_keeps_the_same_keypad_across_focus_changes():
    p = ControlProvider()
    p._win = FakeWin(image="C:/x/CalculatorApp.exe")
    p._win.pids[11] = 5
    p._win.classes[11] = "Win"
    p._win.text = lambda h: "Calculator"
    p._win.top_windows = lambda: [10, 11]
    p._win.foreground = lambda: 11
    p.visible_to = lambda app: app == "calculatorapp"
    p._com = lambda fn: fn(p)
    p.fingerprint = lambda h: [(0, "", f"Display is {h}")]
    p._find_in = lambda w, words: [w.hwnd]
    p.begin_calculator_turn("first")
    assert p.find("control", "calculatorapp Four") == [11]
    assert p.calculator_state()["calculator_display"] == "Display is 11"
    p._win.foreground = lambda: 10
    p.begin_calculator_turn("first")
    assert p.find("control", "calculatorapp Equals") == [11]
    assert p.calculator_state()["calculator_display"] == "Display is 11"
    p._win.top_windows = lambda: [10]
    with pytest.raises(c.Refused, match="original Calculator"):
        p.calculator_state()
    p.begin_calculator_turn("next")
    assert p.calculator_state()["calculator_display"] == "Display is 10"


def test_calculator_turn_refuses_ambiguous_background_and_replaced_windows():
    p = ControlProvider()
    p._win = FakeWin()
    p._win.foreground = lambda: 999
    p.begin_calculator_turn(1)
    a = WindowInfo(10, 5, "calculatorapp", "Calculator")
    b = WindowInfo(11, 5, "calculatorapp", "Calculator")
    with pytest.raises(c.Refused, match="front"):
        p._calculator_windows([a, b])
    assert p._calculator_windows([a]) == [a]
    assert p._calculator_windows([b, a]) == [a]
    with pytest.raises(c.Refused, match="original Calculator"):
        p._calculator_windows([WindowInfo(10, 7, "calculatorapp", "Calculator")])


def _two_documents():
    p = ControlProvider()
    w = p._win = FakeWin(image="C:/x/Notepad.exe")
    w.pids[20] = 5
    w.classes[20] = "Win"
    w.top_windows = lambda: [10, 20]
    w.foreground = lambda: 10
    titles = {10: "Plan.txt - Notepad", 20: "Budget.txt - Notepad"}
    w.text = titles.get
    p.visible_to = lambda app: app == "notepad"
    p._find_in = lambda window, words: [(window.hwnd, words)]
    return p, titles


def test_document_owner_needs_one_exact_filename_across_windows():
    p, titles = _two_documents()
    titles[10] = "Other Online Retail.xlsx - Editor"
    titles[20] = "Online Retail.xlsx (read-only) — Calc"
    assert p.document_window("ONLINE RETAIL.xlsx").hwnd == 20
    with pytest.raises(c.Refused, match="complete document"):
        p.document_window("Retail")
    with pytest.raises(c.Refused, match="No unique"):
        p.document_window("Retail.xlsx")
    titles[10] = "Online Retail.xlsx - Editor"
    with pytest.raises(c.Refused, match="No unique"):
        p.document_window("Online Retail.xlsx")


def test_document_owner_does_not_shorten_names_containing_prepositions():
    provider, titles = _two_documents()
    titles[10] = "Money.xlsx — Calc"
    titles[20] = "Value for Money.xlsx — Calc"
    assert provider.document_window("Value for Money.xlsx").hwnd == 20
    assert provider.document_window("Money.xlsx").hwnd == 10


def test_title_selection_stays_on_document_despite_focus_and_order_changes():
    p, titles = _two_documents()
    p.target_window("notepad", "  BUDGET.txt ")
    assert p.find("control", "notepad File") == [(20, ["file"])]
    p.win.top_windows = lambda: [20, 10]
    assert p.find("control", "notepad Edit") == [(20, ["edit"])]
    p.win.top_windows = lambda: [10]
    with pytest.raises(c.Refused, match="visible"):
        p.find("control", "notepad Edit")


@pytest.mark.parametrize("marker", ["*", "• ", "* "])
def test_document_binding_survives_only_a_dirty_marker(marker):
    p, titles = _two_documents()
    original = titles[20]
    p.target_window("notepad", "budget.txt")
    titles[20] = marker + original
    assert p._target_now("notepad").title == titles[20]
    assert p.find("control", "notepad Edit") == [(20, ["edit"])]
    p.target_window("notepad", "budget.txt")
    titles[20] = original
    assert p._target_now("notepad").title == original
    titles[20] = marker + "Other " + original
    with pytest.raises(c.Refused, match="changed"):
        p.find("control", "notepad Edit")


@pytest.mark.parametrize("change", ["title", "pid", "class", "closed", "replacement"])
def test_target_window_refuses_changed_document_or_reused_handle(change):
    p, titles = _two_documents()
    p.target_window("notepad", "budget")
    if change == "title":
        titles[20] = "Private - Notepad"
    elif change == "pid":
        p.win.images[7] = p.win.images[5]
        p.win.pids[20] = 7
    elif change == "class":
        p.win.classes[20] = "Dialog"
    else:
        del p.win.pids[20]
        if change == "replacement":
            titles[10] = titles[20]
    with pytest.raises(c.Refused, match="changed"):
        p.find("control", "notepad Edit")


@pytest.mark.parametrize("fragment", ["", " ", "notepad", "Missing", ".txt", "x" * 161])
def test_failed_selection_never_reuses_the_last_window(fragment):
    p, titles = _two_documents()
    p.target_window("notepad", "Budget")
    with pytest.raises(c.Refused):
        p.target_window("notepad", fragment)
    with pytest.raises(c.Refused, match="changed"):
        p.find("control", "notepad Edit")
    p.target_window("notepad", "Plan")
    assert p.find("control", "notepad Edit") == [(10, ["edit"])]


def test_literal_document_name_excludes_longer_names_and_refuses_duplicates():
    p, titles = _two_documents()
    titles[10] = "Service Requests.xlsx (read-only) — LibreOffice Calc"
    titles[20] = "Requests.xlsx (read-only) — LibreOffice Calc"
    p.target_window("notepad", "requests.XLSX")
    assert p._target_now("notepad").hwnd == 20
    titles[20] = "Requests.xlsx.bak - Editor"
    with pytest.raises(c.Refused, match="unique"):
        p.target_window("notepad", "Requests.xlsx")
    titles[10] = "*Requests.xlsx - Editor"
    titles[20] = "Requests.xlsx — Editor"
    with pytest.raises(c.Refused, match="unique"):
        p.target_window("notepad", "Requests.xlsx")


def test_window_type_choice_matches_only_one_document_suffix():
    p, titles = _two_documents()
    titles[10] = "City.PNG.bak - Editor"
    titles[20] = "*Q1 report.PNG (read-only) — Editor"
    p.target_window("notepad", ".PNG")
    assert p._target_now("notepad").hwnd == 20
    titles[10] = "Another.png - Editor"
    with pytest.raises(c.Refused, match="unique"):
        p.target_window("notepad", ".png")
    with pytest.raises(c.Refused):
        p._target_now("notepad")
    titles[10] = "Untitled - Editor.png"
    titles[20] = "Old.png.tmp - Editor"
    with pytest.raises(c.Refused, match="unique"):
        p.target_window("notepad", ".png")


def test_title_selection_checks_access_before_enumeration():
    p, _ = _two_documents()
    p.visible_to = lambda app: False
    p.win.top_windows = lambda: pytest.fail("enumerated without permission")
    with pytest.raises(c.AppNotGranted):
        p.target_window("notepad", "Plan")


def test_settings_sidebar_requires_a_visible_uncovered_navigation_item():
    from dataclasses import replace
    from unittest.mock import Mock

    ui = Mock()
    peer = Identity(
        name="Accessibility",
        class_name="Microsoft.UI.Xaml.Controls.NavigationViewItem",
        runtime_id=(42, 123),
        control_type=c.LISTITEM,
        patterns=frozenset({c.SELECT}),
        rect=(10, 10, 200, 50),
    )
    state = {"enabled": True, "offscreen": False, "selected": False}
    element = Mock()
    parent = ui.auto.ControlViewWalker.GetParentElement.return_value
    parent.CurrentAutomationId = "MenuItemsHost"
    ui.auto.CompareElements.return_value = True

    def locate(item, *, selected=False):
        ui.walk.return_value = [(item, state, element)]
        return ControlProvider._selection_peer(
            ui,
            10,
            peer.name,
            (20, 15, 130, 40),
            selected=selected,
            settings=True,
            aiming=True,
        )

    assert locate(peer) == peer.runtime_id
    for different in (
        replace(peer, rect=(11, 60, 220, 80)),
        replace(peer, class_name="ListBoxItem"),
        replace(peer, patterns=frozenset({c.SELECT, c.TOGGLE})),
        replace(peer, control_type=c.BUTTON),
        replace(peer, is_password=True),
    ):
        assert not locate(different)
    parent.CurrentAutomationId = "OtherList"
    assert not locate(peer)
    parent.CurrentAutomationId = "MenuItemsHost"
    ui.auto.CompareElements.return_value = False
    with pytest.raises(Refused, match="covered"):
        locate(peer)
    ui.auto.CompareElements.return_value = True
    state["selected"] = True
    assert not locate(peer)
    assert locate(peer, selected=True) == peer.runtime_id


def test_settings_grant_only_covers_verified_sidebar_navigation(monkeypatch):
    from dataclasses import replace
    from unittest.mock import Mock

    from gaia.computer.engine import Computer
    from gaia.computer.gate import Gate, PersonApproval
    from gaia.computer.model import Level

    approval = PersonApproval("test prompt")
    gate = Gate()
    gate.set_level(Level.APPS, approval, keep=False)
    pc = Computer([], gate=gate)
    provider = Mock(level=Level.APPS)
    provider.app_of.return_value = "systemsettings"
    provider.act.return_value = {"confirmed": True}
    monkeypatch.setattr(pc, "_lookup", lambda address: provider)
    monkeypatch.setattr(pc, "_resolve", lambda address: (provider, None))
    item = Identity(
        name="Accessibility",
        visual=True,
        standalone=True,
        visual_peer=(42, 123),
        settings_navigation=True,
    )

    def spec(target):
        provider._entry.return_value = (10, 1, 0, target)
        provider.action_spec.return_value = ControlProvider.action_spec(
            provider, "control:1", "click"
        )

    spec(item)
    with pytest.raises(AppNotGranted):
        pc.act("control:1", "click", {})
    gate.grant_app("systemsettings", approval)
    assert pc.act("control:1", "click", {})["confirmed"]
    for target in (
        replace(item, settings_navigation=False),
        replace(item, visual_peer=()),
        replace(item, name="Delete"),
    ):
        spec(target)
        assert pc.needs_person("act", {"address": "control:1", "action": "click"})
    provider.act.assert_called_once()


def test_search_result_refresh_rejects_old_rows_and_focus_loss(monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr(c.time, "sleep", lambda _: None)
    p = Mock()
    p.win.foreground.return_value = 10
    p._require_visible.return_value = "systemsettings"
    field = ident(
        "Search box",
        c.EDIT,
        (c.VALUE,),
        automation_id="CommandSearchTextBox",
        class_name="TextBox",
    )
    p._locate.return_value = (None, field, {"focused": True, "value": "Mouse"})
    p._com.side_effect = lambda fn: fn(Mock())

    def read():
        return ControlProvider._settings_suggestions(
            p, 10, 1, 2, field, "Mouse", None, ["Old"]
        )

    p._suggestion_rows.side_effect = [
        ["Old"],
        ["Old"],
        ["Changing"],
        ["Pointer"],
        ["Pointer"],
    ]
    assert read() == ["Pointer"]
    p._suggestion_rows.side_effect = None
    p._suggestion_rows.return_value = ["Old"]
    assert read() is None
    p._suggestion_rows.return_value = []
    p._no_search_results.return_value = False
    assert read() is None
    p._no_search_results.return_value = True
    assert read() == []
    p._suggestion_rows.return_value = ["Pointer"]
    p._locate.return_value[2]["focused"] = False
    assert read() is None
    p._locate.return_value[2].update(focused=True, value="Other")
    assert read() is None
    p.win.foreground.return_value = 11
    assert read() is None


def test_empty_search_requires_visible_exact_query_status():
    from unittest.mock import Mock

    ui = Mock()
    items = ui.auto.ElementFromHandle.return_value.FindAll.return_value
    items.Length = 1
    label = items.GetElement.return_value
    label.CurrentName = "No results for XYZ"
    label.CurrentIsOffscreen = False
    parent = ui.auto.ControlViewWalker.GetParentElement.return_value
    parent.CurrentAutomationId = "StatusTextPopup"
    parent.CurrentIsOffscreen = False
    assert ControlProvider._no_search_results(ui, 10, "XYZ")
    assert not ControlProvider._no_search_results(ui, 10, "XY")
    parent.CurrentIsOffscreen = True
    assert not ControlProvider._no_search_results(ui, 10, "XYZ")


def test_settings_search_box_is_the_only_typing_exception():
    from dataclasses import replace
    from unittest.mock import Mock

    from gaia.computer.engine import Computer
    from gaia.computer.gate import Gate
    from gaia.computer.model import Risk

    field = ident(
        "Search",
        c.EDIT,
        (c.VALUE,),
        automation_id="CommandSearchTextBox",
        class_name="TextBox",
    )
    provider = Mock()
    provider.app_of.return_value = "systemsettings"

    def risk(target):
        provider._entry.return_value = (10, 1, 0, target)
        spec = ControlProvider.action_spec(provider, "control:1", "type")
        return Computer._action_risk(
            Computer([], gate=Gate()), provider, "control:1", spec
        )

    for target in (field, replace(field, has_text=True)):
        assert risk(target) is Risk.REVERSIBLE
        assert c.control_properties(target, {}, app="systemsettings")["settings_search"]
    for target in (
        replace(field, automation_id="Other"),
        replace(field, class_name="Other"),
        replace(field, name="Delete"),
    ):
        assert risk(target) is Risk.CONSEQUENTIAL
    assert not c._settings_query(replace(field, is_password=True))
    assert not c._settings_query(replace(field, read_only=True))


@pytest.mark.parametrize(
    "samples, expected",
    [
        ([(42,), (42,)], True),
        ([(), (42,), (42,)], True),
        ([(42,), (), (42,), ()], False),
        ([(43,)] * 4, False),
    ],
)
@pytest.mark.parametrize("destination", [None, "Display"])
def test_settings_navigation_click_requires_two_stable_selections(
    monkeypatch, samples, expected, destination
):
    from unittest.mock import Mock

    monkeypatch.setattr(c.time, "sleep", lambda _: None)
    item = Identity(
        name="System",
        visual=True,
        settings_navigation=True,
        visual_peer=(42,),
        rect=(20, 20, 40, 40),
    )
    provider = Mock()
    provider.win.foreground.return_value = 10
    provider.win.class_name.return_value = "ApplicationFrameWindow"
    provider.win.pid.return_value = 5
    provider._table.owner.return_value = (5, "ApplicationFrameWindow")
    provider._com.side_effect = lambda fn: fn(Mock())
    provider._fresh_or_refuse.return_value = (None, item, {})
    from gaia.computer.providers.windows import visual

    provider.expected_visual_label = destination
    monkeypatch.setattr(visual, "capture", lambda hwnd: (Mock(), (0, 0)))
    monkeypatch.setattr(
        visual, "read", lambda *a, **kw: visual.Label("Display", (5, 6, 25, 26), True)
    )
    provider._selection_peer.side_effect = samples
    result = ControlProvider._visual_click(
        provider, 10, 1, 1, item, Risk.REVERSIBLE, None
    )
    assert result["confirmed"] is expected
    assert result.get("navigation_selected", False) is expected
    assert result.get("visible_label") == (destination if expected else None)
    provider.win.click.assert_called_once()


@pytest.mark.parametrize(
    "label", ["Time & language", "Wi-Fi", "2:45 PM", "C++", "Save as…"]
)
def test_image_query_preserves_punctuation_only_for_visual_text(label):
    query = f"systemsettings visual label {label}"
    words = c._words(query)[1:]
    assert " ".join(c._image_terms(query, words)) == label
    icon = f"systemsettings visual icon {label}"
    assert c._image_terms(icon, c._words(icon)[1:]) == c._words(label)


def test_window_overview_groups_short_labels_without_action_references(monkeypatch):
    from gaia.computer.providers.windows import visual

    provider, _, captures = _window_ocr(monkeypatch)
    labels = [
        visual.Label(text, rect, True)
        for text, rect in [
            ("Shapes", (120, 10, 140, 30)),
            ("Colors", (155, 15, 180, 30)),
            ("Shapes", (130, 30, 150, 40)),
            ("Password", (10, 30, 40, 45)),
            ("Code 234567", (10, 60, 60, 85)),
            ("Tools", (12, 12, 52, 30)),
        ]
    ]
    monkeypatch.setattr(visual, "overview", lambda *_: labels)
    rows = provider.find("control", "app visual overview")
    assert captures == [10]
    assert {r.name: r.properties["value"] for r in rows} == {
        "top center": ["Shapes", "Colors"],
        "top left": ["Tools"],
    }
    for row in rows:
        assert not row.actions and "value" in row.content
        assert not provider.action_spec(row.address, "click")
    labels.clear()
    with pytest.raises(ComputerError, match="No readable"):
        provider.find("control", "app visual overview")


def test_window_overview_rechecks_owner_after_ocr(monkeypatch):
    from gaia.computer.providers.windows import visual

    provider, result, _ = _window_ocr(monkeypatch)

    def change_owner(*_):
        provider._require_visible = lambda hwnd: "different"
        return [result]

    monkeypatch.setattr(visual, "overview", change_owner)
    with pytest.raises(ComputerError, match="window changed"):
        provider.find("control", "app visual overview")


def test_window_overview_filters_sentences_and_invalid_boxes(monkeypatch):
    from types import SimpleNamespace

    from gaia.computer.providers.windows import visual

    box = SimpleNamespace(x=20, y=10, width=80, height=20)
    outside = SimpleNamespace(x=190, y=10, width=80, height=20)
    lines = [
        [(s, box)]
        for s in (
            "Save",
            "mail@example.org",
            "123",
            "http://host",
            "C) OOOOOO",
            "oooooooo",
        )
    ]
    lines += [[("word", box)] * 6, [("Beyond", outside)]]
    monkeypatch.setattr(visual, "_lines", lambda frame: (lines, (200, 100)))
    frame = SimpleNamespace(width=100, height=50)
    assert list(visual.overview(frame, (-50, 12))) == [
        visual.Label("Save", (-40, 17, 0, 27), False)
    ]


def test_compact_tab_requires_caption_pixels_again_after_hover(monkeypatch):
    from unittest.mock import Mock

    from gaia.computer.providers.windows import visual

    provider = ControlProvider()
    provider._win = Mock()
    provider._win.pid.return_value = 20
    provider._require_visible = Mock(return_value="slack")
    provider._check_window = Mock()
    ui = Mock()
    provider._com = lambda fn: fn(ui)
    item = Identity(
        name="Files",
        runtime_id=(42, 123),
        control_type=c.TABITEM,
        patterns=frozenset({c.SELECT}),
        rect=(10, 10, 62, 79),
    )
    state = {"enabled": True, "offscreen": False, "selected": False}
    ui.walk.return_value = [(item, state, Mock())]
    frame = Mock(size=(700, 600))
    monkeypatch.setattr(visual, "capture", lambda _: (frame, (0, 0)))
    monkeypatch.setattr(visual, "blank_content", lambda _: False)
    crop = Mock(return_value=visual.Label("Files", (25, 60, 48, 70), False))
    monkeypatch.setattr(visual, "read_small_label", crop)
    monkeypatch.setattr(visual, "read", Mock(return_value=None))
    info = WindowInfo(10, 20, "slack", class_name="Chrome_WidgetWin_1")
    match = provider._visual_match(info, "files")
    crop.assert_called_once_with(frame, (0, 0), (10, 44, 62, 79), "files")
    assert match.visual_peer == item.runtime_id and "click" in match.actions
    assert provider._visual_match(info, "Files", ui=ui) == match
    state["selected"] = True
    selected = provider._visual_match(info, "Files")
    assert not selected.actions and control_properties(selected, {})["selected"]
    crop.return_value = None
    assert provider._visual_match(info, "Files", ui=ui) is None


def test_selected_settings_section_uses_sidebar_crop_without_offering_click(
    monkeypatch,
):
    from unittest.mock import Mock

    from gaia.computer.providers.windows import visual

    provider = ControlProvider()
    provider._win = Mock()
    provider._win.pid.return_value = 20
    provider._require_visible = Mock(return_value="systemsettings")
    provider._check_window = Mock()
    ui = Mock()
    provider._com = lambda fn: fn(ui)
    item = Identity(
        name="Apps",
        runtime_id=(42, 123),
        control_type=c.LISTITEM,
        patterns=frozenset({c.SELECT}),
        rect=(10, 10, 200, 50),
        class_name="Microsoft.UI.Xaml.Controls.NavigationViewItem",
    )
    state = {"enabled": True, "offscreen": False, "selected": True}
    ui.walk.return_value = [(item, state, Mock())]
    ui.auto.ControlViewWalker.GetParentElement.return_value.CurrentAutomationId = (
        "MenuItemsHost"
    )
    frame = Mock(size=(700, 600))
    monkeypatch.setattr(visual, "capture", lambda _: (frame, (0, 0)))
    crop = Mock(return_value=visual.Label("Apps", (40, 20, 100, 30), False))
    monkeypatch.setattr(visual, "read_small_label", crop)
    monkeypatch.setattr(
        visual, "read", Mock(side_effect=AssertionError("duplicate heading"))
    )
    match = provider._visual_match(WindowInfo(10, 20, "systemsettings"), "Apps")
    crop.assert_called_once_with(frame, (0, 0), item.rect, "Apps")
    assert match.visual_selected and not match.actions
    assert control_properties(match, {})["selected"] is True
    assert not match.settings_navigation


def test_clock_navigation_matches_content_after_pane_closes():
    from types import SimpleNamespace

    def row(key, name="", selected=False):
        item = SimpleNamespace(
            automation_id=key, name=name, control_type=50007 if selected else 50000
        )
        return item, {"selected": selected}, None

    menu = row("MenuButton", "Toggle navigation")
    for label, active in [("Start", False), ("Resume", False), ("Pause", True)]:
        button = row("StopwatchPlayPauseButton", label)
        assert (
            ControlProvider._clock_state([menu, button])["stopwatch_running"] is active
        )
        assert "stopwatch_running" not in ControlProvider._clock_state(
            [menu, button, button]
        )
    for key, section in [
        ("AddTimerButton", "Timer"),
        ("AddAlarmButton", "Alarm"),
        ("AddClockButton", "World clock"),
        ("StopwatchPlayPauseButton", "Stopwatch"),
    ]:
        assert ControlProvider._clock_state([menu, row(key)]) == {
            "app": "app:time",
            "section": section,
            "navigation_open": False,
        }
    with pytest.raises(Refused):
        ControlProvider._clock_state(
            [menu, row("AddTimerButton"), row("AddClockButton")]
        )
    with pytest.raises(Refused):
        ControlProvider._clock_state([menu, row("ClockButton", "World clock", True)])
    with pytest.raises(Refused):
        ControlProvider._clock_state([row("AddTimerButton")])


@pytest.mark.parametrize(
    "hidden,password", [(False, False), (True, False), (False, True), (None, False)]
)
def test_action_receipt_only_marks_visible_changed_display_text(hidden, password):
    from unittest.mock import Mock

    ui = Mock()
    u = ui.U
    fields = {
        u.UIA_ControlTypePropertyId: c.TEXT,
        u.UIA_NamePropertyId: "Result 42",
        u.UIA_AutomationIdPropertyId: "display",
        u.UIA_IsOffscreenPropertyId: hidden,
        u.UIA_IsPasswordPropertyId: password,
    }
    tree = ui.auto.ElementFromHandle.return_value.FindAllBuildCache.return_value
    tree.Length = 1
    tree.GetElement.return_value.GetCachedPropertyValue.side_effect = fields.get
    visible = set()
    rows = c._Uia.fingerprint(ui, 1, visible_text=visible)
    now = {"fingerprint": rows, "visible_text": visible}
    result = c._judge("click", "", {"baseline": ([], [])}, now)
    assert result["changed"] == ["Result 42"]
    assert result.get("visible_text", []) == (
        ["Result 42"] if hidden is False and not password else []
    )
    assert c._judge("click", "", {"baseline": (rows, rows)}, now) is None


@pytest.mark.parametrize(
    "case",
    [
        "code",
        "name",
        "fragment",
        "duplicate",
        "hidden",
        "stale",
        "moved",
        "owner",
        "ambiguous",
    ],
)
def test_recheck_changed_text_is_fresh_and_read_only(case):
    from unittest.mock import Mock

    p = ControlProvider()
    p._win = Mock()
    p._win.foreground.side_effect = [10, 11 if case == "moved" else 10]
    p._win.pid.return_value = 6 if case == "owner" else 5
    p._win.class_name.return_value = "Win"
    info = WindowInfo(10, pid=5, app="studio", class_name="Win")
    name = "U+00A3: Pound Sign"
    gen, (n,) = p._table.register(10, 5, "Win", [ident("Search")])
    labels = [name, "Other Sign"] if case == "ambiguous" else [name]
    now = {
        "fingerprint": [row(c.TEXT, str(i), s) for i, s in enumerate(labels)],
        "visible_text": set(labels),
    }
    p._com = Mock(return_value=now)
    result = p._confirm(10, gen, n, ident("Search"), "click", "", {}, "")
    assert result["confirmed"]
    ui = Mock()

    def fresh(hwnd, *, visible_text):
        assert hwnd == 10
        value = "Other" if case == "stale" else name
        if case != "hidden":
            visible_text.add(value)
        return [row(c.TEXT, "label", value)] * (2 if case == "duplicate" else 1)

    ui.fingerprint.side_effect = fresh
    p._com = lambda fn: fn(ui)
    term = {"name": "pound sign", "fragment": "A3", "ambiguous": "sign"}.get(
        case, "U+00A3"
    )
    items = p._recheck_display(info, c._words(term))
    if case in {"code", "name"}:
        assert len(items) == 1
        assert items[0].name == name
        assert items[0].properties["source"] == "Windows UI Automation"
        assert items[0].actions == []
        with pytest.raises(NotSupported):
            p.act(items[0].address, "click", {})
        assert p._last_display is None
    else:
        assert not items


@pytest.mark.parametrize("case", ["toast", "other_app", "system_dialog", "user"])
def test_failed_native_activation_does_not_inject_uia_focus(case):
    from unittest.mock import Mock

    p = ControlProvider()
    w = p._win = Mock()
    w.foreground.return_value = 7
    w.class_name.return_value = {
        "toast": "Windows.UI.Core.CoreWindow",
        "system_dialog": "Shell_SystemDialog",
    }.get(case, "ApplicationFrameWindow")
    w.bring_to_front.return_value = w.is_hung.return_value = w.elevated.return_value = (
        False
    )
    p._com = Mock(return_value=False)
    check = Mock()
    if case == "user":
        check.side_effect = [None, c.UserInterrupted("user moved")]
        with pytest.raises(c.UserInterrupted):
            p.focus_window(10, check, native_only=True)
    elif case == "system_dialog":
        with pytest.raises(Refused):
            p.focus_window(10, check, native_only=True)
        w.bring_to_front.assert_not_called()
    else:
        assert not p.focus_window(10, check, native_only=True)
    p._com.assert_not_called()


@pytest.mark.parametrize(
    "case",
    [
        "ready",
        "covered",
        "different_edit",
        "different_owner",
        "moved",
        "class",
        "held",
        "toggle",
        "toggle_covered",
        "toggle_owner",
        "toggle_moved",
        "toggle_ctrl",
        "toggle_pid",
    ],
)
def test_activation_click_requires_exposed_control(monkeypatch, case):
    import ctypes
    from ctypes import wintypes
    from unittest.mock import Mock

    from gaia.computer.providers.windows import input_guard

    w = object.__new__(c._Win32)
    w.ctypes, w.wt = ctypes, wintypes
    u = w.user32 = Mock()
    u.GetSystemMetrics.side_effect = {76: 0, 77: 0, 78: 1920, 79: 1080}.get
    u.WindowFromPoint.return_value = 4 if case == "different_edit" else 3
    u.GetForegroundWindow.return_value = 8 if case == "moved" else 7
    u.GetAncestor.side_effect = [
        9 if case == "covered" else 10,
        u.GetForegroundWindow.return_value,
    ]
    w.pid = lambda h: 44 if case == "different_owner" and h == 3 else 42
    w.class_name = lambda h: "Button" if case == "class" else "Edit"
    u.GetAsyncKeyState.return_value = 0x8000 if case == "held" else 0
    u.SendInput.return_value = 3
    monkeypatch.setattr(c.time, "sleep", lambda delay: None)
    monkeypatch.setattr(input_guard, "last_input", lambda: (123, 0))
    if case.startswith("toggle"):
        u.GetAncestor.side_effect = [
            9 if case == "toggle_covered" else 10,
            8 if case == "toggle_moved" else 7,
        ]
        w.pid = lambda h: 44 if case == "toggle_owner" and h == 3 else 42
        u.GetAsyncKeyState.side_effect = lambda key: (
            0x8000 if case == "toggle_ctrl" and key == 17 else 0
        )
        activation = (7, 99 if case == "toggle_pid" else 42)
        if case == "toggle":
            assert w.click(0, 0, 10, activate_toggle=activation) == 123
            u.SendInput.assert_called_once()
        else:
            with pytest.raises(Refused):
                w.click(0, 0, 10, activate_toggle=activation)
            u.SendInput.assert_not_called()
        return
    if case == "ready":
        assert w.click(0, 0, 10, activate_edit=(7, 3)) == 123
        u.SendInput.assert_called_once()
    else:
        with pytest.raises(Refused):
            w.click(0, 0, 10, activate_edit=(7, 3))
        u.SendInput.assert_not_called()


@pytest.mark.parametrize(
    "case", ["ready", "lost_focus", "interrupt", "modifier", "changed"]
)
def test_search_typing_after_activation_rechecks_field_and_input(case):
    from unittest.mock import Mock

    p = ControlProvider()
    p._pointer = Mock()
    p.input_guard = Mock()
    w = p._win = Mock()
    w.foreground.return_value = 7
    w.user32.GetAsyncKeyState.return_value = 0x8000 if case == "modifier" else 0
    w.click.return_value = None if case == "interrupt" else 123
    field = ident(
        "Search",
        c.EDIT,
        (c.VALUE,),
        class_name="Edit",
        runtime_id=(3,),
        focusable=True,
        rect=(10, 10, 30, 40),
    )
    ui = Mock()
    ui.COMError = OSError
    ui.auto.CompareElements.return_value = case != "lost_focus"
    edit = Mock(CurrentNativeWindowHandle=3)
    state = {"enabled": True, "offscreen": False, "value": ""}
    p._fresh_or_refuse = Mock(return_value=(edit, field, state))
    sent = []

    def send(hwnd, check, text):
        if case == "changed":
            state["value"] = "Changed"
        check()
        sent.append(text)

    w.type_query.side_effect = send

    def perform():
        p._perform(ui, 10, 1, 0, field, "type", "ABC", Risk.REVERSIBLE, (1, Mock()), 7)

    if case == "ready":
        perform()
        assert sent == ["ABC"]
        p.input_guard.check_since.assert_called_with(123)
    else:
        with pytest.raises(Refused):
            perform()
        assert not sent
    assert w.click.call_count == int(case != "modifier")
    edit.SetFocus.assert_not_called()


@pytest.mark.parametrize(
    "kind,label,query,match",
    [
        (c.RADIOBUTTON, "Code, awaiting your input", "code mode", True),
        (c.RADIOBUTTON, "Code, delete", "code mode", False),
        (c.TABITEM, "Preview", "preview mode", True),
        (c.BUTTON, "Code", "code mode", False),
        (c.EDIT, "Prompt", "prompt input", True),
        (c.EDIT, "Prompt", "prompt input box", True),
        (c.EDIT, "New prompt", "new prompt text box", True),
        (c.EDIT, "Prompt history", "prompt input", False),
        (c.EDIT, "Prompt", "input", False),
        (c.EDIT, "Prompt", "prompt input and send", False),
        (c.TEXT, "Prompt", "prompt input", False),
    ],
)
def test_spoken_role_suffix_requires_exact_control_name(kind, label, query, match):
    words = query.split()
    assert (
        c._matches_role_phrase(words, Identity(name=label, control_type=kind)) is match
    )
    for flag in ("is_password", "visual"):
        assert not c._matches_role_phrase(
            words, Identity(name=label, control_type=kind, **{flag: True})
        )


@pytest.mark.parametrize("width", [1, 2, 5, 8])
def test_local_canvas_outlines_distinguish_clipped_shapes(width):
    from PIL import Image, ImageDraw

    from gaia.computer.providers.windows import paint

    image = Image.new("RGB", (640, 400), "white")
    pen = ImageDraw.Draw(image)
    pen.ellipse((40, 60, 210, 170), outline="black", width=width)
    pen.ellipse((230, 10, 440, 75), outline="black", width=width)
    pen.rectangle((420, 90, 620, 165), outline="black", width=width)
    pen.rectangle((220, 260, 350, 320), outline="black", width=width)
    pen.rectangle((400, 210, 720, 450), outline="black", width=width)
    question = "Look at the Paint window and tell me what's on the canvas. Don't change anything."
    assert paint.outline_description(image, question) == (
        "I see 2 ellipses, 2 rectangles, 1 partial rectangle on the visible canvas."
    )
    assert paint.outline_description(image, "What color is the canvas?") is None
    pen.line((15, 30, 70, 130), fill="black", width=width)
    assert paint.outline_description(image, question) is None


@pytest.mark.parametrize(
    "case", ["empty", "dense", "filled", "overlap", "diagonal", "incomplete"]
)
def test_complex_canvas_uses_the_image_reader(case):
    from PIL import Image, ImageDraw

    from gaia.computer.providers.windows import paint

    image = Image.new("RGB", (640, 400), "black" if case == "dense" else "white")
    pen = ImageDraw.Draw(image)
    if case == "filled":
        pen.rectangle((40, 60, 210, 170), fill="black")
    if case == "overlap":
        pen.rectangle((40, 60, 210, 170), outline="black", width=4)
        pen.ellipse((170, 80, 320, 150), outline="black", width=4)
    if case == "diagonal":
        pen.line((30, 30, 120, 120), fill="black", width=3)
    if case == "incomplete":
        pen.line([(30, 30), (30, 150), (200, 150)], fill="black", width=4)
    assert paint.outline_description(image, "What shapes are on the canvas?") is None


def test_paint_observation_uses_only_canvas_pixels_and_keeps_color_questions(
    monkeypatch,
):
    from unittest.mock import Mock

    from PIL import Image, ImageDraw

    from gaia.computer.providers.windows import icons, paint, visual

    provider, _, _ = _window_ocr(monkeypatch)
    provider._require_visible = lambda hwnd: "mspaint"
    info = WindowInfo(10, provider.win.pid(10), "mspaint")
    frame = Image.new("RGB", (500, 400), "white")
    draw = ImageDraw.Draw(frame)
    draw.rectangle((0, 0, 499, 98), fill="red")
    draw.ellipse((50, 130, 170, 250), outline="black", width=4)
    monkeypatch.setattr(visual, "capture", lambda hwnd: (frame, (-100, 80)))
    canvas = Identity(rect=(-100, 180, 400, 480))
    monkeypatch.setattr(paint, "visible_canvas", lambda *_: (None, canvas, {}))
    reader = Mock(return_value="A black outline.")
    monkeypatch.setattr(icons, "describe", reader)
    rows = provider._visual_question(info, "What shapes are on the canvas?")
    assert rows[0].properties["value"] == "I see 1 ellipse on the visible canvas."
    reader.assert_not_called()
    provider._visual_question(info, "What color is the outline on the canvas?")
    reader.assert_called_once()
    draw.rectangle((250, 200, 390, 310), outline="yellow", width=3)
    provider._visual_question(info, "What shapes are on the canvas?")
    assert reader.call_count == 2


@pytest.mark.parametrize(
    "case,expected",
    [
        ("stable", True),
        ("hidden", False),
        ("password", False),
        ("secret", False),
        ("wrong role", False),
        ("duplicate", False),
        ("moved", False),
        ("lost selection", False),
        ("lost focus", False),
        ("empty", False),
    ],
)
def test_selected_tab_verifies_named_edit_field_without_reading_contents(
    monkeypatch, case, expected
):
    from unittest.mock import Mock

    p = Mock()
    p._entry.return_value = (10, 1, 1, ident("Code", c.RADIOBUTTON, (c.SELECT,)))
    p.win.foreground.return_value = 10
    p.input_guard = None
    p._selected_navigation_id.return_value = (9,)
    p._com.side_effect = lambda read: read(ui)
    ui = Mock()

    def walk(hwnd, listing):
        if case == "lost focus":
            p.win.foreground.return_value = 12
        if case == "lost selection":
            p._selected_navigation_id.return_value = None
        field = Identity(
            name="Prompt",
            automation_id="password" if case == "secret" else "",
            runtime_id=(12,),
            control_type=c.BUTTON if case == "wrong role" else c.EDIT,
            rect=(
                ui.walk.call_count if case == "moved" else 1,
                2,
                1 if case == "empty" else 50,
                40,
            ),
            is_password=case == "password",
        )
        return [(field, {"offscreen": case == "hidden"}, {})] * (
            2 if case == "duplicate" else 1
        )

    ui.walk.side_effect = walk
    monkeypatch.setattr(c.time, "sleep", lambda _: None)
    assert (
        ControlProvider.selected_label_visible(p, "control:10/1.1", "the prompt box")
        is expected
    )
    p._capture_window.assert_not_called()
    p.win.click.assert_not_called()


@pytest.mark.parametrize(
    "case",
    ["shortcut", "renamed", "suffix", "wrong_id", "gone", "lost_select", "substring"],
)
def test_refined_icon_requires_exact_live_tab(case):
    from unittest.mock import Mock

    ui, el = Mock(), Mock()
    ui.auto.ElementFromPoint.return_value = el
    ui.auto.CompareElements.side_effect = lambda a, b: a is b
    name = {"renamed": "Other", "suffix": "Search (preview)"}.get(
        case, "Search (Ctrl+Shift+F)"
    )
    item = ident(
        name,
        c.TABITEM,
        (c.EXPAND,) if case == "lost_select" else (c.SELECT, c.EXPAND),
        rect=(10, 30, 50, 70),
        runtime_id=(7,),
    )
    state = {"selected": False, "enabled": True, "offscreen": False, "expanded": 0}
    ui.walk.return_value = [] if case == "gone" else [(item, state, el)]
    icon = c.Identity(
        name=(
            "left sidebar search" if case != "substring" else "left sidebar search next"
        ),
        rect=(20, 40, 40, 60),
        visual_peer=(5,) if case == "wrong_id" else (7,),
        icon_pixels=b"verified",
        visual=True,
    )
    if case == "shortcut":
        assert "click" not in item.actions and "reorder" not in item.actions
        assert c.ControlProvider._visual_tab(ui, 1, icon) is item
        state["expanded"] = 1
        with pytest.raises(ComputerError, match="Did not click"):
            c.ControlProvider._visual_tab(ui, 1, icon)
        state["selected"] = True
        assert c.ControlProvider._activity_tab(item, state, True)
    else:
        with pytest.raises(ComputerError, match="Did not click"):
            c.ControlProvider._visual_tab(ui, 1, icon)


def test_planned_keypad_checks_read_text_and_keep_other_fingerprints_complete():
    from unittest.mock import Mock

    ui = Mock()
    provider = ControlProvider()
    labels = set()
    provider._button_step = c._ButtonSequence(1, "calculatorapp", lambda: None)
    provider._click_fingerprint(ui, 42, visible_text=labels)
    ui.fingerprint.assert_called_once_with(42, visible_text=labels, text_only=True)
    provider._click_fingerprint(ui, 42)
    ui.fingerprint.assert_called_with(42, visible_text=None, text_only=True)
    provider._button_step = c._ButtonSequence(1, "example", lambda: None)
    provider._click_fingerprint(ui, 42, visible_text=labels)
    ui.fingerprint.assert_called_with(42, visible_text=labels)
    provider._button_step = None
    provider._click_fingerprint(ui, 42)
    ui.fingerprint.assert_called_with(42)


def test_filtered_walk_keeps_visibility_and_rejects_partial_menu_results():
    from unittest.mock import Mock

    ui = object.__new__(c._Uia)
    ui.U = Mock()
    ui.auto = Mock()
    ui.req, ui.fp_req, ui.find_cond = object(), object(), object()
    ui.cancel = Mock()
    root = ui.auto.ElementFromHandle.return_value
    matches = root.FindAllBuildCache.return_value
    matches.Length = c.MAX_WALK_CONTROLS + 1
    with pytest.raises(Refused, match="unique target"):
        ui.walk(42, listing=True, control_type=c.MENUITEM)
    ui.auto.CreatePropertyCondition.assert_called_once_with(
        ui.U.UIA_ControlTypePropertyId, c.MENUITEM
    )
    ui.auto.CreateAndCondition.assert_called_once_with(
        ui.find_cond, ui.auto.CreatePropertyCondition.return_value
    )
    matches.GetElement.assert_not_called()
    matches.Length = 0
    assert ui.fingerprint(42, text_only=True) == []
    ui.auto.CreatePropertyCondition.assert_called_with(
        ui.U.UIA_ControlTypePropertyId, c.TEXT
    )
    ui.auto.CreateAndCondition.assert_called_with(
        ui.auto.ControlViewCondition, ui.auto.CreatePropertyCondition.return_value
    )
    root.FindAllBuildCache.assert_called_with(
        ui.U.TreeScope_Descendants, ui.auto.CreateAndCondition.return_value, ui.fp_req
    )


@pytest.mark.parametrize("kind", [c.MENUITEM, c.BUTTON, c.TEXT])
def test_typed_recheck_avoids_testing_every_role_without_broadening_it(kind):
    from unittest.mock import Mock

    ui = object.__new__(c._Uia)
    ui.auto, ui.U, ui.cancel = Mock(), Mock(), Mock()
    ui.req, ui.any_cond = object(), object()
    root = ui.auto.ElementFromHandle.return_value
    root.FindAllBuildCache.return_value.Length = 0
    assert ui.walk(42, listing=False, control_type=kind) == []

    # Only a role already admitted by any_cond can replace its disjunction.
    base = ui.any_cond if kind == c.TEXT else ui.auto.ControlViewCondition
    ui.auto.CreatePropertyCondition.assert_called_once_with(
        ui.U.UIA_ControlTypePropertyId, kind
    )
    ui.auto.CreateAndCondition.assert_called_once_with(
        base, ui.auto.CreatePropertyCondition.return_value
    )
    root.FindAllBuildCache.assert_called_once_with(
        ui.U.TreeScope_Descendants, ui.auto.CreateAndCondition.return_value, ui.req
    )
