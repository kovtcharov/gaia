# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Image-backed menu behavior for windows with no application menu peers."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from gaia.computer.errors import ComputerError, Refused
from gaia.computer.providers.windows import controls, menu_bar, visual

FRAME = (104, 44, 720, 430)
LABEL = (310, 91, 350, 106)
POPUP = (299, 113, 220, 240)


def title(word, x):
    return word, SimpleNamespace(x=x, y=47, width=40, height=15)


def bar(monkeypatch, names=("File", "Edit", "View", "Tools", "Help")):
    area = Image.new("RGB", FRAME[2:])
    words = [title(name, 14 + 64 * idx) for idx, name in enumerate(names)]
    reader = Mock(return_value=([words], (area.width, area.height // 4)))
    monkeypatch.setattr(visual, "_lines", reader)
    closer = Mock(return_value=visual.Label("Tools", LABEL, False))
    monkeypatch.setattr(visual, "read_small_label", closer)
    return area, reader, closer


def test_zoomed_label_is_mapped_back_to_physical_window_coordinates(monkeypatch):
    image, reader, closer = bar(monkeypatch)
    assert menu_bar.label(image, FRAME[:2], "Tools") == LABEL
    assert reader.call_args.args[0].size == (720, 107)
    assert closer.call_args.args[1:] == (FRAME[:2], (303, 84, 357, 113), "Tools")
    closer.return_value = visual.Label("Tools", (318, 91, 358, 106), False)
    assert menu_bar.label(image, FRAME[:2], "Tools") is None
    closer.return_value = None
    assert menu_bar.label(image, FRAME[:2], "Tools") is None


@pytest.mark.parametrize(
    "names",
    [
        ("File", "Edit", "Tools", "Today"),
        ("Review", "Draft", "Tools", "Help"),
        ("File", "Tools", "Help"),
        ("File", "Edit", "Tools & Extensions", "Help"),
    ],
)
def test_toolbar_or_partial_word_has_no_action(monkeypatch, names):
    image, _, closer = bar(monkeypatch, names)
    assert menu_bar.label(image, FRAME[:2], "Tools") is None
    closer.assert_not_called()


def test_repeated_label_is_ambiguous(monkeypatch):
    image, _, _ = bar(monkeypatch, ("File", "Edit", "Tools", "Tools", "Help"))
    with pytest.raises(ComputerError, match="More than one"):
        menu_bar.label(image, FRAME[:2], "Tools")


def dropdown(monkeypatch):
    win = Mock()
    win.foreground.return_value = 42
    win.pid.return_value = 8
    win.class_name.side_effect = lambda h: "SALFRAME" if h == 42 else "SALTMPSUBFRAME"
    win.owner.return_value = 42
    win.is_visible.return_value = True
    win.top_windows.return_value = [88]
    win.window_frame.return_value = POPUP
    capture = Mock(return_value=(Image.new("RGB", POPUP[2:]), POPUP[:2]))
    monkeypatch.setattr(visual, "capture", capture)
    rows = Mock(return_value=True)
    monkeypatch.setattr(menu_bar, "_has_rows", rows)
    return win, capture, rows


def test_dropdown_has_to_be_owned_and_anchored_to_the_label(monkeypatch):
    win, capture, rows = dropdown(monkeypatch)
    assert menu_bar.popup(win, 42, LABEL) == 88
    capture.assert_called_once_with(88)
    rows.assert_called_once_with(capture.return_value[0], 15)
    win.top_windows.assert_called_with(owned_by=42, process_id=8)
    win.top_windows.return_value = []
    assert menu_bar.popup(win, 42, LABEL) == 0
    capture.assert_called_once()


@pytest.mark.parametrize(
    "case",
    [
        "two",
        "other",
        "process",
        "hidden",
        "shift",
        "occluded",
        "missing",
        "tooltip",
        "unreadable",
        "other heading",
        "different width",
        "changed owner",
        "changed class",
        "changed parent",
        "lost focus",
        "tooltip class",
    ],
)
def test_unrelated_or_uncertain_popups_never_prove_state(monkeypatch, case):
    win, capture, rows = dropdown(monkeypatch)
    if case == "changed owner":
        win.owner.side_effect = [42, 43]
    if case == "changed class":
        win.class_name.side_effect = [
            "SALFRAME",
            "SALFRAME",
            "SALTMPSUBFRAME",
            "SALFRAME",
            "Other",
        ]
    if case == "changed parent":
        win.pid.side_effect = [8, 8, 8, 10]
    if case == "lost focus":
        win.foreground.side_effect = [42, 42, 43]
    if case == "tooltip class":
        win.class_name.side_effect = lambda h: "SALFRAME" if h == 42 else "ToolTip"
    if case == "two":
        win.top_windows.return_value = [88, 89]
    if case == "other":
        win.owner.return_value = 40
    if case == "process":
        win.pid.side_effect = lambda h: 8 if h == 42 else 9
    if case == "hidden":
        win.is_visible.return_value = False
    if case == "shift":
        win.window_frame.side_effect = [POPUP, POPUP, (302, *POPUP[1:])]
    if case == "occluded":
        win.foreground.return_value = 89
    if case == "missing":
        win.top_windows.side_effect = [[88], []]
    if case == "tooltip":
        win.window_frame.return_value = (299, 113, 80, 22)
    if case == "unreadable":
        rows.return_value = False
    if case == "other heading":
        win.window_frame.return_value = (220, *POPUP[1:])
    if case == "different width":
        capture.return_value = (Image.new("RGB", (200, 240)), POPUP[:2])
    with pytest.raises(Refused):
        menu_bar.popup(win, 42, LABEL)


@pytest.mark.parametrize("exists", [False, True])
def test_document_menu_sends_only_the_rechecked_pixel_target(monkeypatch, exists):
    image, _, _ = bar(monkeypatch)
    win, _, _ = dropdown(monkeypatch)
    if not exists:
        win.top_windows.return_value = []
    win.root.return_value = 42
    provider = Mock(win=win)
    provider._menu_peer = controls.ControlProvider._menu_peer
    provider._capture_window.return_value = (image, FRAME[:2], Mock())
    ui = Mock()
    ui.walk.return_value = [
        (controls.Identity(name="System", control_type=controls.MENUITEM), {}, None)
    ]
    info = SimpleNamespace(hwnd=42, pid=8, app="spreadsheet", class_name="Editor")

    def read():
        return controls.ControlProvider._visual_match(
            provider, info, "Tools", menu=True, ui=ui, hit_test=True
        )

    item = read()
    assert item.menu_open is exists
    assert item.menu_popup == (88 if exists else 0)
    assert item.rect == LABEL and item.visual_frame == FRAME
    assert item.actions == ["click"]
    win.root.return_value = 43
    with pytest.raises(Refused, match="covered"):
        read()


@pytest.mark.parametrize(
    "case", ["disabled", "hidden", "other", "duplicate", "inaccessible"]
)
def test_pixels_cannot_override_existing_application_peers(monkeypatch, case):
    ui = Mock()
    item = controls.Identity(
        name="Other" if case == "other" else "Tools",
        control_type=controls.MENUITEM,
        patterns=frozenset([controls.EXPAND]),
        rect=LABEL,
        runtime_id=(4, 3),
    )
    state = {
        "offscreen": case == "hidden",
        "enabled": case != "disabled",
        "expanded": 0,
    }

    def walk(hwnd, *, listing, control_type):
        if case == "inaccessible":
            raise Refused("Cannot inspect this window.")
        if listing and (not state["enabled"] or state["offscreen"]):
            return []
        return [(item, state, None)] * (2 if case == "duplicate" else 1)

    ui.walk.side_effect = walk
    with pytest.raises(Refused):
        controls.ControlProvider._menu_peer(ui, 42, "Tools", allow_image=True)


def test_absence_of_a_popup_does_not_prove_an_inline_menu_is_closed(monkeypatch):
    win, capture, _ = dropdown(monkeypatch)
    win.class_name.side_effect = None
    win.class_name.return_value = "CustomWindow"
    win.top_windows.return_value = []
    with pytest.raises(Refused):
        menu_bar.popup(win, 42, LABEL)
    capture.assert_not_called()


@pytest.mark.parametrize(
    "names,valid",
    [
        (("Spelling", "Language", "Options"), True),
        (("Default", "Accent 1", "Accent 2"), True),
        (("New Window", "Close Window", "• Report.xlsx — Example App"), True),
        (("Default", "Accent 1", "Accent 1"), False),
        (("Same", "Same", "Same"), False),
        (("1", "2", "3"), False),
        (("New", "Open"), False),
    ],
)
def test_anchored_popup_rows_are_evidence_only(monkeypatch, names, valid):
    image = Image.new("RGB", (600, 780))
    lines = []
    for n, name in enumerate(names):
        line = [
            (
                word,
                SimpleNamespace(x=8 if word == "•" else 100, y=18 + 60 * n, height=29),
            )
            for word in name.split()
        ]
        lines.append(line)
    read = Mock(return_value=(lines, (720, 360)))
    monkeypatch.setattr(visual, "_lines", read)
    assert menu_bar._has_rows(image, 15) is valid
    assert read.call_args.args[0].size == (360, 180)


@pytest.mark.parametrize("case", ["short", "staggered", "late", "gap", "separate"])
def test_random_scattered_text_is_not_a_menu(monkeypatch, case):
    image = Image.new("RGB", (300, 300))
    boxes = [SimpleNamespace(x=54, y=10 + 30 * i, height=15) for i in range(3)]
    if case == "short":
        boxes[0].height = 3
    if case == "staggered":
        boxes[-1].x = 85
    if case == "late":
        for box in boxes:
            box.y += 60
    if case == "gap":
        boxes[-1].y += 40
    if case == "separate":
        for box in boxes:
            box.x += 50
    lines = [[(name, box)] for name, box in zip(("New", "Open", "Close"), boxes)]
    monkeypatch.setattr(visual, "_lines", Mock(return_value=(lines, (300, 180))))
    assert not menu_bar._has_rows(image, 15)


def test_activation_tooltip_below_bar_cannot_be_the_requested_menu(monkeypatch):
    win, capture, _ = dropdown(monkeypatch)
    win.window_frame.return_value = (580, 156, 282, 30)
    assert menu_bar.popup(win, 42, LABEL) == 0
    capture.assert_not_called()
    win.top_windows.side_effect = [[88], [88, 90]]
    with pytest.raises(Refused):
        menu_bar.popup(win, 42, LABEL)


@pytest.mark.parametrize(
    "rect",
    [
        (310, 99, 128, 30),
        (310, 110, 250, 30),
        (380, 113, 200, 420),
        (580, 156, 282, 105),
        (550, 175, 650, 24),
        (550, 420, 256, 20),
    ],
)
def test_popup_near_or_over_the_menu_is_never_dismissed_as_a_tip(monkeypatch, rect):
    win, _, _ = dropdown(monkeypatch)
    win.window_frame.return_value = rect
    with pytest.raises(Refused):
        menu_bar.popup(win, 42, LABEL)


def test_failed_window_enumeration_is_not_a_closed_menu():
    win = object.__new__(controls._Win32)
    win.enum_proc = lambda cb: cb
    win.user32 = Mock()
    win.user32.EnumWindows.return_value = 0
    with pytest.raises(ComputerError, match="enumerate"):
        win.top_windows(process_id=8, owned_by=42)


@pytest.mark.parametrize("case", ["painted", "blank", "replaced", "denied"])
def test_only_the_same_blank_popup_can_be_read_again(monkeypatch, case):
    from gaia.computer.providers.windows.windows import BlankWindowFrame

    win, capture, _ = dropdown(monkeypatch)
    first = ComputerError("denied") if case == "denied" else BlankWindowFrame("blank")
    capture.side_effect = (
        [first] * 3 if case == "blank" else [first, capture.return_value]
    )

    def wait(_):
        if case == "replaced":
            win.owner.return_value = 45

    monkeypatch.setattr(menu_bar.time, "sleep", wait)
    if case == "painted":
        assert menu_bar.popup(win, 42, LABEL) == 88
    else:
        with pytest.raises(ComputerError):
            menu_bar.popup(win, 42, LABEL)
    assert capture.call_count == {"painted": 2, "blank": 3}.get(case, 1)


@pytest.mark.parametrize(
    "case",
    [
        "open",
        "close",
        "slow",
        "delayed",
        "slow and delayed",
        "no change",
        "no marker",
        "changed popup",
        "lost focus",
        "moved",
        "escape first",
        "escape second",
        "cancel first",
        "cancel second",
    ],
)
def test_a_menu_receipt_requires_two_unchanged_observations_of_our_input(
    monkeypatch, case
):
    from gaia.computer.providers.windows.input_guard import InputGuard

    provider = Mock()
    win = provider.win
    win.pid.return_value = 8
    win.foreground.return_value = 42
    win.class_name.return_value = "SALFRAME"
    win.window_frame.return_value = FRAME
    win.click.return_value = None if case == "no marker" else 151
    provider._table.owner.return_value = (8, "SALFRAME")
    provider.expected_visual_label = None
    provider._pointer.show.return_value.wait.return_value = True
    provider._com.side_effect = lambda read: read(Mock())
    closing = case == "close" or case.startswith(("escape", "cancel"))
    point = controls.Identity(
        name="Tools",
        rect=LABEL,
        automation_id="visual menu bar",
        visual=True,
        visual_frame=FRAME,
        menu_open=closing,
        menu_popup=88 if closing else 0,
    )
    provider._fresh_or_refuse.return_value = (None, point, {})
    now = 0.0

    def advance(seconds):
        nonlocal now
        assert seconds >= 0
        now += seconds

    monkeypatch.setattr(
        controls, "time", SimpleNamespace(monotonic=lambda: now, sleep=advance)
    )
    monkeypatch.setattr(
        visual, "capture", lambda h: (Image.new("RGB", FRAME[2:]), FRAME[:2])
    )
    monkeypatch.setattr(menu_bar, "label", lambda *a: LABEL)
    marker = 151
    cancelled = False
    provider.input_guard = InputGuard(lambda: cancelled, sample=lambda: (marker, 0.0))
    samples = []
    times = []

    def observe(api, hwnd, rect):
        nonlocal marker, cancelled
        samples.append((hwnd, rect))
        times.append(now)
        start = now
        if case in ("slow", "slow and delayed"):
            advance(0.32)
        if (
            (case == "delayed" and start < 0.95)
            or (case == "slow and delayed" and start < 1.15)
            or case == "no change"
        ):
            return 0
        if len(samples) == (1 if case.endswith("first") else 2):
            if case.startswith("escape"):
                marker += 1
            if case.startswith("cancel"):
                cancelled = True
            if case == "lost focus":
                win.foreground.return_value = 43
            if case == "moved":
                win.window_frame.return_value = (105, 44, 720, 430)
        if case == "changed popup":
            return 88 + len(samples)
        return 0 if closing else 88

    monkeypatch.setattr(menu_bar, "popup", observe)
    receipt = controls.ControlProvider._visual_click(
        provider, 42, 1, 1, point, controls.Risk.REVERSIBLE, (150, Mock())
    )
    win.click.assert_called_once()
    if case in ("open", "close", "slow", "delayed", "slow and delayed"):
        assert receipt["confirmed"] and receipt["menu_click"]
        assert receipt["now"] == ("collapsed" if closing else "expanded")
        if case.endswith("delayed"):
            assert times[-2] >= (1.15 if case.startswith("slow") else 0.95)
            assert times[-1] > times[-2]
            assert len(times) <= 5
        else:
            assert samples == [(42, LABEL)] * 2
            # The two reads remain spaced out, but a slow provider already
            # spent that time gathering its first sample.
            assert times[1] - times[0] == pytest.approx(
                0.32 if case == "slow" else 0.22
            )
    else:
        assert not receipt["confirmed"] and "menu_click" not in receipt
        if case == "no change":
            assert len(times) == 4 and times[-1] >= 1.0
        if case.endswith(("first", "second")):
            assert len(samples) == (1 if case.endswith("first") else 2)
        if case == "no marker":
            assert not samples
