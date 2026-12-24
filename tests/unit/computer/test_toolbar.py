# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Tests for a hidden icon reached through a verified owned popup."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from gaia.computer.errors import ComputerError, Refused
from gaia.computer.providers.windows import controls, toolbar


@pytest.mark.parametrize(
    "case",
    ["pressed", "clear", "mixed", "focus", "other", "outside", "duplicate", "missing"],
)
def test_legacy_pressed_state_requires_the_exact_visible_button(case):
    item = SimpleNamespace(
        name="Other" if case == "other" else "Bold",
        control_type=controls.BUTTON,
        rect=(10, 25, 40, 55),
        is_password=False,
    )
    element = Mock()
    element.GetCurrentPropertyValue.return_value = {
        "mixed": 32,
        "focus": 4,
        "pressed": 1048584,
        "missing": None,
    }.get(case, 1048576)
    row = (item, {"offscreen": False, "enabled": True}, element)
    ui = Mock()
    ui.walk.return_value = [row, row] if case == "duplicate" else [row]
    point = (40, 30) if case == "outside" else (25, 30)
    result = toolbar.legacy_state(ui, 10, "top toolbar bold", point)
    if case in {"pressed", "clear", "focus"}:
        assert result == (controls.BUTTON, item.rect, 1 if case == "pressed" else 0)
    else:
        assert result is None


@pytest.mark.parametrize(
    "case", ["single", "unknown", "duplicate", "outside", "sidebar", "empty"]
)
def test_group_suggestion_is_bound_to_visible_candidates(monkeypatch, case):
    provider = Mock()
    provider._com.side_effect = lambda f: f(None)
    frame = Image.new("RGB", (500, 300), "white")
    frame.putpixel((11, 11), (0, 0, 0))
    provider._capture_window.return_value = frame, (-200, 50), Mock()
    groups = [("Tools", (22,), (-190, 60, -156, 93))]
    if case == "duplicate":
        groups.append(("Tools", (23,), (-146, 60, -110, 93)))
    if case == "outside":
        groups = [("Tools", (22,), (-190, 190, -156, 223))]
    if case == "empty":
        groups = []
    monkeypatch.setattr(toolbar, "groups", lambda ui, hwnd: groups)
    reader = Mock(return_value="Other" if case == "unknown" else "Tools")
    monkeypatch.setattr(toolbar.icons, "_read_image", reader)
    question = "left sidebar pencil" if case == "sidebar" else "top toolbar pencil"
    item = toolbar.plan(provider, SimpleNamespace(hwnd=12), question)
    if case == "single":
        assert item.toolbar_group == ("Tools", (22,))
        assert item.rect == groups[0][2]
        assert reader.call_args.args[0].size == (500, 100)
    else:
        assert item is None


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "animation",
        "lost",
        "interrupt",
        "duplicate",
        "moved",
        "changed",
        "different",
        "missing",
        "selected",
        "no_release",
        "unverified",
        "foreign",
    ],
)
def test_toolbar_popup_rechecks_before_and_after_click(case, monkeypatch):
    provider = Mock()
    win = provider.win
    provider._com.side_effect = lambda f: f(None)
    win.foreground.return_value = 30 if case == "lost" else 10
    win.class_name.side_effect = lambda h: "Window" if h == 10 else controls.WINUI_POPUP
    win.pid.side_effect = lambda h: 4 if case == "foreign" and h != 10 else 3
    win.owner.return_value = 11 if case == "different" else 10
    win.window_frame.return_value = (10, 20, 500, 300)
    win.top_windows.return_value = [20, 21] if case == "duplicate" else [20]
    provider._table.owner.return_value = (3, "Window")
    win.is_window.return_value = False
    win.click.return_value = 456
    item = SimpleNamespace(
        name="top toolbar pencil",
        toolbar_group=("Tools", (1,)),
        visual_frame=win.window_frame.return_value,
    )
    monkeypatch.setattr(toolbar.time, "sleep", lambda t: None)
    monkeypatch.setattr(toolbar, "_selected", lambda *args: case != "unverified")
    samples = 0

    def button(ui, hwnd, label, group):
        nonlocal samples
        assert (label, group) == ("pencil", "Tools")
        samples += 1
        if case == "missing":
            return None
        last = samples >= 4
        rid = (2,) if last and case == "changed" else (1,)
        x = (
            100
            if last and case == "moved"
            else 12 if last and case == "animation" else 10
        )
        return rid, (x, 30, x + 32, 62), int(case == "selected")

    def preview(aim, show, check, reaim):
        point = aim()
        if case == "interrupt":
            provider.input_guard.check_since.side_effect = Refused("User input")
        check()
        assert aim() == point
        return point

    monkeypatch.setattr(toolbar, "_button", button)
    monkeypatch.setattr(controls, "_preview_click", preview)
    if case in ("valid", "animation"):
        result = toolbar.select(provider, 10, item, 123)
        assert result["confirmed"] and result["toolbar_selected"]
        assert result["now"] == "selected"
        assert win.click.call_args.args == (26, 46, 20)
        assert win.click.call_args.kwargs["activate_toggle"] == (10, 3)
    else:
        with pytest.raises(ComputerError):
            toolbar.select(provider, 10, item, None if case == "no_release" else 123)
        assert win.click.call_count == int(case == "unverified")


@pytest.mark.parametrize(
    "case", ["not_found", "veto", "duplicate", "visible", "unrelated"]
)
def test_only_recover_a_bound_missing_icon(monkeypatch, case):
    query = "top toolbar pencil"
    provider = Mock(toolbar_request=query if case != "unrelated" else "top toolbar pen")
    provider._visual_match.return_value = object() if case == "visible" else None
    if case == "veto":
        provider._visual_match.side_effect = ComputerError(
            "The closer view did not confirm the icon. Did not click."
        )
    if case == "duplicate":
        provider._visual_match.side_effect = ComputerError("Repeated icon")
    guess = Mock(return_value=None)
    monkeypatch.setattr(toolbar, "plan", guess)
    find = controls.ControlProvider._visual_list
    if case == "duplicate":
        with pytest.raises(ComputerError, match="Repeated"):
            find(provider, None, query.split(), icon=True)
    else:
        find(provider, None, query.split(), icon=True)
    assert guess.call_count == int(case in ("not_found", "veto"))


def test_regular_visual_discovery_does_not_offer_a_hidden_control(monkeypatch):
    provider = Mock(toolbar_request=None)
    provider._visual_match.return_value = None
    guess = Mock()
    monkeypatch.setattr(toolbar, "plan", guess)
    assert (
        controls.ControlProvider._visual_list(
            provider, None, ["top", "toolbar", "pencil"], icon=True
        )
        == []
    )
    guess.assert_not_called()


@pytest.mark.parametrize(
    "word, expected",
    [
        ("magnifying glass", "magnifier"),
        ("eyedropper", "color picker"),
        ("fill", "fill"),
    ],
)
def test_toolbar_label_matches_the_accessible_tool(word, expected):
    assert toolbar._label("top toolbar " + word) == expected


@pytest.mark.parametrize(
    "case", ["wrong_group", "duplicate", "disabled", "offscreen", "not_toggle", "other"]
)
def test_popup_requires_one_exact_enabled_toggle(monkeypatch, case):
    ui = Mock()
    group = Mock(CurrentName="Other" if case == "wrong_group" else "Tools")
    item = Mock(
        CurrentName="Pen" if case == "other" else "Pencil",
        CurrentIsEnabled=case != "disabled",
        CurrentIsOffscreen=case == "offscreen",
    )
    item.GetCurrentPropertyValue.return_value = case != "not_toggle"
    rows = [item, item] if case == "duplicate" else [item]
    monkeypatch.setattr(toolbar, "_items", Mock(side_effect=[[group], rows]))
    assert toolbar._button(ui, 10, "pencil", "Tools") is None


@pytest.mark.parametrize(
    "case",
    [
        "match",
        "disabled",
        "duplicate",
        "hidden",
        "outside",
        "unknown",
        "no id",
        "other",
    ],
)
def test_visible_toolbar_button_requires_unique_live_toggle(case):
    ui = Mock()
    rect = (-80, 20, -48, 52) if case != "outside" else (-80, 150, -48, 182)
    item = controls.Identity(
        name="Fill" if case == "other" else "Color picker",
        runtime_id=() if case == "no id" else (23,),
        control_type=controls.BUTTON,
        rect=rect,
    )
    state = {
        "enabled": case != "disabled",
        "toggle": 2 if case == "unknown" else 0,
        "offscreen": case == "hidden",
    }
    ui.walk.return_value = [(item, state, None)] * (2 if case == "duplicate" else 1)
    args = ui, 10, "top toolbar eyedropper", (-100, 10, 450, 360)
    if case == "match":
        assert toolbar.visible_button(*args) == ((23,), 0, rect)
        state["toggle"] = 1
        assert toolbar.visible_button(*args) == ((23,), 1, rect)
    elif case in ("outside", "hidden", "other"):
        assert toolbar.visible_button(*args) is None
    else:
        with pytest.raises(Refused):
            toolbar.visible_button(*args)


@pytest.mark.parametrize("reply", ["Color Sampler Tool", "Fill", "UNKNOWN", ""])
def test_icon_verification_excludes_neighbors_and_withholds_answer(monkeypatch, reply):
    frame = Image.new("RGB", (400, 300), "red")
    frame.paste("white", (20, 10, 52, 42))

    def identify(image, prompt, *, box):
        assert not box and image.size == (224, 224)
        assert image.getpixel((0, 0)) == image.getpixel((223, 223)) == (255, 255, 255)
        assert "eyedropper" not in prompt.lower()
        return reply

    monkeypatch.setattr(toolbar.icons, "_read_image", identify)
    args = frame, (-100, 10), "top toolbar eyedropper", (-80, 20, -48, 52)
    if reply == "Color Sampler Tool":
        toolbar.verify_icon(*args)
    else:
        with pytest.raises(Refused, match="No distinct icon"):
            toolbar.verify_icon(*args)


@pytest.mark.parametrize(
    "case", ["palette", "overlap", "same label", "foreign", "not owned", "two frames"]
)
def test_anchored_toolbar_with_palette(monkeypatch, case):
    provider = Mock()
    ui = Mock()
    provider._com.side_effect = lambda f: f(ui)
    provider.win.foreground.return_value = 99  # Agent UI during discovery
    provider.win.owner.return_value = 9 if case == "not owned" else 10
    provider.win.window_frame.side_effect = lambda hwnd: (
        (0, 0, 400, 360)
        if hwnd == 10
        else (51 if case == "overlap" else 52, 20, 150, 90)
    )
    frame = SimpleNamespace(hwnd=10, pid=2, app="editor", class_name="Editor")
    popup = SimpleNamespace(
        hwnd=11,
        pid=3 if case == "foreign" else 2,
        app="editor",
        class_name="Editor" if case == "two frames" else controls.WINUI_POPUP,
    )
    item = SimpleNamespace(name="Color picker" if case == "same label" else "Font")
    ui.walk.return_value = [(item, {}, None)]
    button = ((23,), 0, (20, 20, 52, 52))
    monkeypatch.setattr(toolbar, "visible_button", Mock(return_value=button))
    result = toolbar.uncovered_button(
        provider, [frame, popup], "top toolbar eyedropper"
    )
    if case == "palette":
        assert result == (frame, button)
    else:
        assert result is None


@pytest.mark.parametrize("case", ["stable", "flicker", "replaced", "moved", "missing"])
def test_toolbar_click_requires_same_button_twice_without_reclick(monkeypatch, case):
    monkeypatch.setattr(controls.time, "sleep", lambda _: None)
    rect = (20, 20, 52, 52)
    item = controls.Identity(
        name="top toolbar pencil",
        visual=True,
        rect=rect,
        icon_pixels=b"glyph",
        toolbar_button=((23,), 0),
        visual_frame=(0, 0, 400, 300),
    )
    provider = Mock()
    provider.win.foreground.return_value = 10
    provider.win.class_name.return_value = "Editor"
    provider.win.pid.return_value = 5
    provider._table.owner.return_value = (5, "Editor")
    ui = Mock()
    ui.fingerprint.return_value = []
    provider._com.side_effect = lambda fn: fn(ui)
    provider._fresh_or_refuse.return_value = (None, item, {})
    provider.expected_visual_label = None
    good = ((23,), 1, rect)
    other = {
        "stable": good,
        "flicker": ((23,), 0, rect),
        "replaced": ((24,), 1, rect),
        "moved": ((23,), 1, (21, 20, 53, 52)),
        "missing": None,
    }[case]
    sample = Mock(side_effect=[good, other, good, other])
    monkeypatch.setattr(toolbar, "visible_button", sample)
    receipt = controls.ControlProvider._visual_click(
        provider, 10, 1, 1, item, controls.Risk.REVERSIBLE, None
    )
    provider.win.click.assert_called_once()
    assert receipt["confirmed"] is (case == "stable")
    if case == "stable":
        assert receipt["now"] == "on"
        assert sample.call_count == 2


@pytest.mark.parametrize(
    "case",
    [
        "button",
        "split",
        "wide",
        "disabled",
        "hidden",
        "mixed",
        "unavailable",
        "duplicate",
    ],
)
def test_pressed_button_crop_requires_one_visible_command(case):
    ui = Mock()
    rows = []
    for i, name in enumerate(("Bold", "Underline", "Italic", "Next row")):
        x, y = i * 48, 50 if i == 3 else 16
        split = i == 1 and case != "button"
        width = 60 if split and case == "wide" else 44 if split else 32
        item = controls.Identity(
            name=name,
            rect=(x, y, x + width, y + 32),
            control_type=controls.SPLITBUTTON if split else controls.BUTTON,
        )
        state = {"offscreen": case == "hidden", "enabled": case != "disabled"}
        element = Mock()
        element.GetCurrentPropertyValue.return_value = {
            "split": 0x100014,  # CHECKED plus focus on a real split button
            "mixed": 0x100020,
            "unavailable": None,
        }.get(case, 0x100008)
        rows.append((item, state, element))
    ui.walk.return_value = rows + ([rows[1]] if case == "duplicate" else [])
    args = ui, 12, "top toolbar underline", (0, 0, 300, 300)
    assert toolbar.visible_button(*args) is None
    if case in ("disabled", "duplicate"):
        with pytest.raises(Refused):
            toolbar.visible_button(*args, allow_pressed=True)
        return
    button = toolbar.visible_button(*args, allow_pressed=True)
    if case not in ("button", "split"):
        assert button is None
        return
    assert button == (("pressed", rows[1][0].control_type, ()), 1, rows[1][0].rect)
    assert toolbar.peer_names(ui, 12, button[2], pressed=True) == [
        "Bold",
        "Italic",
        "Underline",
    ]


@pytest.mark.parametrize(
    "flags, expected",
    [(0, 0), (4, 0), (8, 1), (16, 1), (20, 1), (24, 1), (32, None), (17, None)],
)
def test_msaa_command_state_ignores_focus_and_rejects_mixed(flags, expected):
    element = Mock()
    element.GetCurrentPropertyValue.return_value = 0x100000 | flags
    assert toolbar._command_state(element, focusable=True) == expected
    element.GetCurrentPropertyValue.assert_called_once_with(30096)


@pytest.mark.parametrize("direction", ["left", "center", "right"])
@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("dark", [True, False])
def test_alignment_requires_agreement_between_pixels_and_peers(
    monkeypatch, direction, scale, dark
):
    frame = Image.new("RGB", (400, 300), "black" if dark else "white")
    color = "white" if dark else "black"
    for i in range(6):
        x = {"left": 6, "center": 10, "right": 14}[direction] if i % 2 else 6
        y = 5 + i * 4
        width = 12 if i % 2 else 20
        frame.paste(color, tuple(v * scale for v in (x, y, x + width, y + 1)))
    peers = ["Align Left", "Align Center", "Align Right"]
    rect = (-40, 10, -40 + 32 * scale, 10 + 32 * scale)
    read = Mock(return_value="unknown")
    monkeypatch.setattr(toolbar.icons, "_read_image", read)
    for peer in peers:
        args = frame, (-40, 10), "top toolbar " + peer, rect
        if peer.endswith(direction.title()):
            toolbar.verify_icon(*args, peers)
        else:
            with pytest.raises(Refused, match="No distinct icon"):
                toolbar.verify_icon(*args, peers)
    read.assert_not_called()
    with pytest.raises(Refused):
        toolbar.verify_icon(*args, peers[:2])
    read.assert_called_once()


@pytest.mark.parametrize("case", ["solid", "gap", "only three", "mixed", "equal"])
def test_ambiguous_strokes_require_visual_identification(monkeypatch, case):
    frame = Image.new("RGB", (400, 300), "white")
    for i in range(3 if case == "only three" else 6):
        if case == "solid":
            break
        y = 5 + i * 4
        short = i % 2 and case != "equal"
        x = 14 if case == "mixed" and i == 1 else 6
        frame.paste("black", (x, y, x + (12 if short else 20), y + 1))
    if case == "gap":
        frame.putpixel((13, 5), (255, 255, 255))
    read = Mock(return_value="Align Right")
    monkeypatch.setattr(toolbar.icons, "_read_image", read)
    with pytest.raises(Refused, match="No distinct icon"):
        toolbar.verify_icon(
            frame,
            (0, 0),
            "top toolbar align left",
            (0, 0, 32, 32),
            ["Align Left", "Align Center", "Align Right"],
        )
    read.assert_called_once()


@pytest.mark.parametrize(
    "case",
    ["ltr", "rtl", "both", "neither", "missing", "moved", "disabled", "duplicate"],
)
def test_logical_alignment_tracks_live_direction(case):
    ui = Mock()
    rows = []
    names = ["Start", "Center", "End", "Justified", "Left-To-Right", "Right-To-Left"]
    for i, name in enumerate(names):
        x, y = i * 34, 60 if case == "moved" and i == 5 else 15
        item = controls.Identity(
            name=name, rect=(x, y, x + 32, y + 32), control_type=controls.BUTTON
        )
        state = {"enabled": not (case == "disabled" and i == 4), "offscreen": False}
        pressed = (i == 4 and case not in ("rtl", "neither")) or (
            i == 5 and case in ("rtl", "both")
        )
        element = Mock()
        element.GetCurrentPropertyValue.return_value = 0x100008 if pressed else 0x100000
        rows.append((item, state, element))
    if case == "missing":
        rows.pop()
    if case == "duplicate":
        rows.append(rows[2])
    ui.walk.return_value = rows

    def button(direction):
        return toolbar.visible_button(
            ui,
            1,
            "top toolbar align " + direction,
            (0, 0, 400, 300),
            allow_pressed=True,
        )

    if case in ("ltr", "rtl"):
        assert button("right")[2] == rows[2 if case == "ltr" else 0][0].rect
        assert button("left")[2] == rows[0 if case == "ltr" else 2][0].rect
        assert button("center")[2] == rows[1][0].rect
    else:
        with pytest.raises(Refused):
            button("right")


def test_peer_names_are_local_and_independent_of_target(monkeypatch):
    ui = Mock()
    rows = []
    for idx, name in enumerate(("Pen", "Fill", "Crop", "Far", "Hidden", "Odd?")):
        x = idx * 40 if name != "Far" else 900
        item = controls.Identity(
            name=name, rect=(x, 20, x + 32, 52), control_type=controls.BUTTON
        )
        rows.append((item, {"offscreen": name == "Hidden", "toggle": 0}, None))
    ui.walk.return_value = rows
    prompts = []
    frame = Image.new("RGB", (1000, 300), "white")

    def identify(image, prompt, *, box):
        prompts.append(prompt)
        return "Pen"

    monkeypatch.setattr(toolbar.icons, "_read_image", identify)
    for item, _, _ in rows[:2]:
        names = toolbar.peer_names(ui, 10, item.rect)
        assert names == ["Crop", "Fill", "Pen"]
        args = frame, (0, 0), "top toolbar " + item.name, item.rect, names
        if item.name == "Pen":
            toolbar.verify_icon(*args)
        else:
            with pytest.raises(Refused, match="No distinct icon"):
                toolbar.verify_icon(*args)
    assert prompts[0] == prompts[1]
    assert "Crop, Fill, Pen" in prompts[0]
