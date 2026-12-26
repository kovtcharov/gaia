# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Composite dropdown tests for redraws, selection and user takeover."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gaia.computer.errors import Refused, UserInterrupted
from gaia.computer.providers.windows import dropdown as d
from gaia.computer.providers.windows import scroll

BOUNDS = (-300, 100, 100, 380)
AIM = (-270, 150)


def test_arrow_uses_actual_gap_on_either_side():
    assert d.arrow((0, 0, 160, 22), (1, 1, 140, 21)) == (150, 11)
    assert d.arrow((0, 0, 160, 22), (20, 1, 159, 21)) == (10, 11)
    for rect in ((1, 1, 159, 21), (20, 1, 140, 21), (-2, 1, 140, 21)):
        with pytest.raises(Refused):
            d.arrow((0, 0, 160, 22), rect)


def test_recent_entries_offset_target_and_duplicate_names_stop():
    def row(name, y):
        return [(name, SimpleNamespace(x=20, y=y, width=80, height=20))]

    lines = [row("Arial Black", 10), row("Calibri", 50), row("Arial", 90)]
    assert d.label_point(lines, (800, 560), BOUNDS, "arial") == AIM
    assert d.label_point(lines, (800, 560), BOUNDS, "Aria") is None
    assert (
        d.label_point(lines + [row("Arial", 200)], (800, 560), BOUNDS, "Arial") is None
    )


def test_repeated_recent_choice_requires_one_matching_accessible_neighborhood():
    def row(name, y):
        return [(name, SimpleNamespace(x=20, y=y, width=80, height=20))]

    lines = [
        row(name, 30 * i + 10)
        for i, name in enumerate(("Arial", "Abel", "Alef", "Arial", "Calibri"))
    ]
    args = (lines, (800, 560), BOUNDS, "Arial")
    assert d.label_point(*args, lambda: ("alef", "arial", "calibri")) == (-270, 155)
    assert d.label_point(*args, lambda: None) is None
    assert d.label_point(*args, lambda: ("alef", "arial", "other")) is None
    assert (
        d.label_point(lines * 2, *args[1:], lambda: ("alef", "arial", "calibri"))
        is None
    )


def test_dropdown_neighbors_need_one_enabled_item_with_distinct_siblings(monkeypatch):
    ui = Mock()
    walker = ui.auto.ControlViewWalker
    lists = Mock(Length=1)
    monkeypatch.setattr(d, "_children", lambda *args: lists)
    items = lists.GetElement.return_value.FindAll.return_value
    items.Length = 1

    def row(name):
        return SimpleNamespace(
            CurrentControlType=d.LISTITEM, CurrentName=name, CurrentIsEnabled=True
        )

    item = items.GetElement.return_value = row("Arial Black")
    walker.GetPreviousSiblingElement.return_value = row("Arial")
    walker.GetNextSiblingElement.return_value = row("Bahnschrift")

    def neighbors():
        return d._neighbors(ui, Mock(), "Arial Black")

    assert neighbors() == ("arial", "arial black", "bahnschrift")
    items.Length = 2
    assert neighbors() is None
    items.Length = 1
    item.CurrentIsEnabled = False
    assert neighbors() is None
    item.CurrentIsEnabled = True
    walker.GetNextSiblingElement.return_value = row("Arial")
    assert neighbors() is None
    walker.GetNextSiblingElement.return_value = None
    assert neighbors() is None


@pytest.fixture
def app(monkeypatch):
    p = Mock()
    p.win.foreground.return_value = 42
    p.win.window_frame.return_value = (0, 0, 600, 400)
    p.win.click.return_value = 10
    monkeypatch.setattr(d, "_wait_for_preview", lambda _: None)
    monkeypatch.setattr(d, "visible_option", Mock(return_value=(11, AIM, ("arial",))))
    monkeypatch.setattr(scroll, "wheel", Mock(return_value=9))
    return p


def select(app):
    return d.select(app, 42, 1, 2, Mock(), "Arial", Mock(), (8, Mock()))


CLOSED = d.DropdownState("Calibri", (10, 10), None)
OPEN = CLOSED._replace(bounds=BOUNDS)
DONE = CLOSED._replace(value="Arial")


def test_two_clicks_verify_new_text_and_do_not_repeat(app):
    app._com.side_effect = [CLOSED, CLOSED, OPEN, OPEN, DONE, DONE]
    assert select(app) == {"confirmed": True, "now": "Arial"}
    assert select(app)["confirmed"]
    assert [c.args[:2] for c in app.win.click.call_args_list] == [CLOSED.button, AIM]
    assert app.win.click.call_args.kwargs["owned_list"] == 11
    scroll.wheel.assert_not_called()


def test_scroll_rechecks_popup_and_item(app):
    app._com.side_effect = [OPEN, OPEN, OPEN, OPEN, DONE]
    d.visible_option.side_effect = [
        (11, None, ("Calibri",)),
        (11, AIM, ("Arial",)),
        (11, AIM, ("Arial",)),
    ]
    assert select(app)["confirmed"]
    scroll.wheel.assert_called_once()
    app.win.click.assert_called_once()


@pytest.mark.parametrize(
    "labels,expected",
    [
        (("calibri", "cambria", "candara", "consolas"), "up"),
        (("aleph", "alfa", "alice", "alpha"), "down"),
        (("zip", "orange", "delta", "beet"), "down"),
        (("ma", "mb", "mc", "md", "me", "mf", "mg", "a.?"), "up"),
        (("10", "20", "30", "40"), "down"),
        (("",), "down"),
    ],
)
def test_direction_is_only_a_hint(labels, expected):
    assert d._initial_direction(labels, "Arial") == expected


def test_reversal_can_cross_the_initial_page_without_looping(app):
    app._com.side_effect = [OPEN] * 10 + [DONE]
    first = (11, None, ("middle",))
    bottom = (11, None, ("zebra",))
    match = (11, AIM, ("arial",))
    d.visible_option.side_effect = [first, bottom, bottom, first, match, match]
    assert select(app)["confirmed"]
    assert [c.args[3] for c in scroll.wheel.call_args_list] == [
        "down",
        "down",
        "up",
        "up",
    ]
    app.win.click.assert_called_once()


def test_upward_search_stops_if_popup_replaced(app):
    app._com.return_value = OPEN
    d.visible_option.side_effect = [
        (11, None, ("calibri", "cambria", "candara", "consolas")),
        (12, AIM, ("arial",)),
    ]
    with pytest.raises(Refused, match="list changed"):
        select(app)
    assert scroll.wheel.call_args.args[3] == "up"
    app.win.click.assert_not_called()


def test_moved_label_during_preview_is_not_clicked(app):
    app._com.return_value = OPEN
    d.visible_option.side_effect = [(11, AIM, ()), (11, (10, 20), ())]
    with pytest.raises(Refused, match="moved"):
        select(app)
    app.win.click.assert_not_called()


def test_input_after_wheel_stops_before_click(app):
    app._com.return_value = OPEN
    d.visible_option.return_value = (11, None, ("Calibri",))
    app.input_guard.check_since.side_effect = UserInterrupted("User took over")
    with pytest.raises(UserInterrupted):
        select(app)
    app.win.click.assert_not_called()


def test_no_progress_closes_only_our_own_popup(app):
    app._com.side_effect = [CLOSED, CLOSED] + [OPEN] * 6
    d.visible_option.return_value = (11, None, ("Calibri",))
    with pytest.raises(Refused, match="unique visible"):
        select(app)
    assert [c.args[3] for c in scroll.wheel.call_args_list] == ["down", "up"]
    assert [c.args[:2] for c in app.win.click.call_args_list] == [CLOSED.button] * 2
