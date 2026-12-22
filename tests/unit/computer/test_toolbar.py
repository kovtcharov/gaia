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
