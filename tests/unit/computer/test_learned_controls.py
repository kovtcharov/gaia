# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""A learned target must survive a restart without trusting old pixels."""

import json
import random
from dataclasses import asdict, replace
from unittest.mock import Mock

import pytest

from gaia.computer.app_worker import AppSession
from gaia.computer.engine import Computer
from gaia.computer.errors import AppNotGranted, ComputerError, Refused, UserInterrupted
from gaia.computer.gate import Gate, PersonApproval
from gaia.computer.model import Level
from gaia.computer.providers.windows import controls as c
from gaia.computer.providers.windows.learn import LearnedControl

WINDOW = c.WindowInfo(10, 42, "editor", "Private project", "EditorWindow")
EXPORT = c.Identity(
    runtime_id=(3, 11),
    automation_id="review.export",
    name="Export",
    control_type=c.BUTTON,
    patterns=frozenset({c.INVOKE}),
    rect=(123, 456, 211, 490),
)


def row(item, **state):
    return (
        item,
        {"enabled": True, "offscreen": False, "value": "private", **state},
        None,
    )


def provider(window, *rows):
    p = c.ControlProvider()
    p.visible_to = lambda key: key == "editor"
    win = p._win = Mock()
    win.is_window.return_value = True
    win.image.return_value = "C:/apps/editor.exe"
    win.pid.return_value = window.pid
    win.top_windows.return_value = [window.hwnd]
    win.class_name.return_value = window.class_name
    win.text.return_value = window.title
    win.self_elevated.return_value = False
    win.elevated.return_value = False
    win.is_hung.return_value = False
    ui = Mock()
    ui.walk.return_value = rows
    p._com = lambda read, *args: read(ui)
    return p, ui


def capture():
    p, _ = provider(WINDOW, row(EXPORT))
    return LearnedControl.capture(p, WINDOW, EXPORT, "press")


def test_rebind_across_restarts_monitors_dpi_and_reordered_controls():
    record = json.loads(json.dumps(asdict(capture())))
    assert record == {
        "app": "editor",
        "window_class": "EditorWindow",
        "control_type": c.BUTTON,
        "label": "Export",
        "automation_id": "review.export",
        "action": "press",
    }
    rng = random.Random(437)
    for index in range(120):
        scale = [1, 1.25, 1.5, 2][index % 4]
        x, y = rng.randint(-3800, 3800), rng.randint(-1024, 2048)
        moved = replace(
            EXPORT,
            runtime_id=(6, index),
            rect=(x, y, x + int(88 * scale), y + int(34 * scale)),
        )
        # The old runtime ID and exact old coordinates now point to a decoy.
        rows = [
            row(replace(EXPORT, automation_id="publish")),
            row(replace(EXPORT, name="Export all", runtime_id=(2, index))),
            row(moved),
        ]
        rng.shuffle(rows)
        w = replace(WINDOW, pid=1000 + index, hwnd=300 + index, title="New project")
        p, ui = provider(w, *rows)
        assert LearnedControl.from_record(record).locate(p, w) == moved
        ui.walk.assert_called_once_with(w.hwnd, listing=False)


@pytest.mark.parametrize("state", [{}, {"offscreen": True}, {"enabled": False}])
def test_duplicate_beyond_first_page_never_uses_distance(state):
    duplicate = replace(EXPORT, runtime_id=(9,), rect=(0, 0, 42, 42))
    rows = [row(replace(EXPORT, name="Other"))] * c.MAX_CONTROLS_PER_WINDOW
    p, _ = provider(WINDOW, row(EXPORT), *rows, row(duplicate, **state))
    with pytest.raises(Refused, match="Several"):
        capture().locate(p, WINDOW)


def test_never_treat_a_capped_scan_as_unique():
    rows = [row(replace(EXPORT, name="Other"))] * (c.MAX_WALK_CONTROLS - 1)
    p, _ = provider(WINDOW, row(EXPORT), *rows)
    with pytest.raises(Refused, match="Too many"):
        capture().locate(p, WINDOW)


@pytest.mark.parametrize(
    "candidate",
    [
        row(EXPORT, enabled=False),
        row(EXPORT, offscreen=True),
        row(replace(EXPORT, is_password=True)),
        row(replace(EXPORT, patterns=frozenset({c.INVOKE, c.VALUE}))),
        row(replace(EXPORT, runtime_id=())),
        row(replace(EXPORT, patterns=frozenset())),
        row(replace(EXPORT, name="Export all")),
        row(replace(EXPORT, automation_id="publish")),
        row(replace(EXPORT, control_type=c.EDIT)),
        row(replace(EXPORT, rect=(3, 1, 3, 5))),
    ],
)
def test_missing_or_unusable_target(candidate):
    p, _ = provider(WINDOW, candidate)
    with pytest.raises(Refused):
        capture().locate(p, WINDOW)


def test_capture_requires_original_runtime_identity():
    p, _ = provider(WINDOW, row(replace(EXPORT, runtime_id=(7,))))
    with pytest.raises(Refused, match="changed"):
        LearnedControl.capture(p, WINDOW, EXPORT, "press")


@pytest.mark.parametrize("change", ["pid", "title", "grant", "minimize", "app"])
def test_window_changed_during_scan(change):
    p, ui = provider(WINDOW)

    def walk(*args, **kwargs):
        if change == "pid":
            p._win.pid.return_value = 222
        elif change == "title":
            p._win.text.return_value = "Another project"
        elif change == "grant":
            p.visible_to = lambda key: False
        elif change == "minimize":
            p._win.top_windows.return_value = []
        else:
            p._win.image.return_value = "C:/apps/other.exe"
        return [row(EXPORT)]

    ui.walk.side_effect = walk
    with pytest.raises((AppNotGranted, Refused)):
        capture().locate(p, WINDOW)


def test_wrong_app_or_missing_grant_does_not_read_controls():
    p, ui = provider(WINDOW, row(EXPORT))
    with pytest.raises(Refused):
        capture().locate(p, replace(WINDOW, app="another"))
    p.visible_to = None
    with pytest.raises(AppNotGranted):
        capture().locate(p, WINDOW)
    ui.walk.assert_not_called()


@pytest.mark.parametrize(
    "changes",
    [
        {"rect": [1, 2, 3, 4]},
        {"action": "type"},
        {"control_type": True},
        {"control_type": c.EDIT},
        {"control_type": c.DOCUMENT},
        {"automation_id": ""},
        {"label": "Password"},
        {"label": "a" * 257},
        {"action": None},
        {"label": "Export\nNow"},
    ],
)
def test_untrusted_records_must_match_the_supported_schema(changes):
    with pytest.raises(Refused):
        LearnedControl.from_record({**asdict(capture()), **changes})


@pytest.mark.parametrize("name", ["Close window", "Delete", "Send"])
def test_consequential_button_is_not_a_reusable_command(name):
    item = replace(EXPORT, name=name)
    p, _ = provider(WINDOW, row(item))
    with pytest.raises(Refused):
        LearnedControl.capture(p, WINDOW, item, "press")


def test_value_bearing_control_is_rejected_before_capture():
    item = replace(EXPORT, patterns=frozenset({c.VALUE, c.INVOKE}))
    p, ui = provider(WINDOW, row(item))
    with pytest.raises(Refused):
        LearnedControl.capture(p, WINDOW, item, "press")
    ui.walk.assert_not_called()


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.setenv("GAIA_COMPUTER_BACKEND", "sim")
    p, ui = provider(WINDOW, row(EXPORT))
    # Replay uses the fake editor on every host. No Win32 installation is needed.
    monkeypatch.setattr(p, "available", lambda: True)
    p._win.foreground.return_value = WINDOW.hwnd
    p.input_guard = Mock()
    p.input_guard.checkpoint.return_value = (1, Mock())
    p._pointer = Mock()
    p._outline = Mock()
    monkeypatch.setattr(c, "_wait_for_preview", lambda arrived: None)
    approval = PersonApproval("test")
    gate = Gate()
    gate.set_level(Level.APPS, approval, keep=False)
    session = AppSession(Computer([p], gate=gate))
    original = session.pc.app_for
    monkeypatch.setattr(
        session.pc,
        "app_for",
        lambda addr: "editor" if addr == "app:editor" else original(addr),
    )
    session.apps.add("app:editor")
    gen, (number,) = p._table.register(10, 42, WINDOW.class_name, [EXPORT])
    raw = c.control_address(10, gen, number)
    session.listed["demo"] = ("app:editor", "editor", ["press"], raw, None)

    def run(operation="replay_target", **kwargs):
        try:
            return session.dispatch(
                dict(operation=operation, app="app:editor", **kwargs), approval
            )
        finally:
            assert not gate.granted()

    yield p, ui, session, run
    session.pc.close()


def test_worker_capture_and_replay_after_relayout(replay):
    p, ui, session, run = replay
    record = run("capture_target", control="demo", action="press")["target"]
    assert record == asdict(capture())
    ui.pattern.assert_not_called()
    moved = replace(EXPORT, runtime_id=(4, 55), rect=(-400, 450, -300, 480))
    ui.walk.return_value = [row(moved)]
    ui.pattern.return_value.Invoke.side_effect = lambda: setattr(
        ui.walk, "return_value", [row(moved, selected=True)]
    )
    result = run(target=record)
    assert result["confirmed"] and result["address"] == "Export"
    assert not session.listed
    ui.pattern.return_value.Invoke.assert_called_once()
    assert p._pointer.show.call_args.args[:2] == moved.centre()
    assert p._table.get(10, p._table._windows[10].gen, 1) == EXPORT
    assert len(p._table._windows[10].entries) == 1


@pytest.mark.parametrize(
    "change",
    [
        "duplicate",
        "moved",
        "focus",
        "disabled",
        "replaced",
        "title",
        "interrupted",
        "other_window",
    ],
)
def test_worker_rechecks_after_pointer_preview(replay, change):
    p, ui, session, run = replay

    def mutate(*args, **kwargs):
        if change == "duplicate":
            ui.walk.return_value = [row(EXPORT), row(replace(EXPORT, runtime_id=(1,)))]
        elif change == "moved":
            ui.walk.return_value = [row(replace(EXPORT, rect=(0, 0, 30, 30)))]
        elif change == "focus":
            p.win.foreground.return_value = 11
        elif change == "disabled":
            ui.walk.return_value = [row(EXPORT, enabled=False)]
        elif change == "replaced":
            ui.walk.return_value = [row(replace(EXPORT, runtime_id=(2,)))]
        elif change == "title":
            p.win.text.return_value = "Other project"
        elif change == "other_window":
            p.win.top_windows.return_value = [10, 11]
        else:
            p.input_guard.begin.return_value.side_effect = UserInterrupted(
                "User resumed control"
            )

    p._pointer.show.side_effect = mutate
    with pytest.raises(ComputerError):
        run(target=asdict(capture()))
    p._pointer.show.assert_called_once()
    ui.pattern.assert_not_called()
    assert len(p._table._windows[10].entries) == 1
    assert not session.listed


def test_replay_lost_confirmation_never_repeats(replay):
    p, ui, session, run = replay
    ui.pattern.return_value.Invoke.side_effect = lambda: setattr(
        ui.walk, "return_value", []
    )
    with pytest.raises(ComputerError, match="Do not repeat"):
        run(target=asdict(capture()))
    ui.pattern.return_value.Invoke.assert_called_once()
    assert not session.listed
    assert len(p._table._windows[10].entries) == 1


@pytest.mark.parametrize("change", ["none", "covered", "takeover", "focus", "moved"])
def test_learned_click_checks_live_hit_at_end_of_glide(replay, monkeypatch, change):
    p, ui, _, run = replay
    p.focus_window = Mock()
    ui.auto.CompareElements.side_effect = lambda hit, el: el is None
    ui.fingerprint.return_value = []
    p.win.click.side_effect = lambda *args, **kwargs: setattr(
        ui.walk, "return_value", [row(EXPORT, selected=True)]
    )

    def arrived(_event):
        if change == "covered":
            ui.auto.CompareElements.side_effect = lambda hit, el: False
        elif change == "focus":
            p.win.foreground.return_value = 22
        elif change == "takeover":
            p.input_guard.begin.return_value.side_effect = UserInterrupted("Typing")
        elif change == "moved":
            ui.walk.return_value = [row(replace(EXPORT, rect=(500, 50, 550, 100)))]

    monkeypatch.setattr(c, "_wait_for_preview", arrived)
    record = asdict(replace(capture(), action="click"))
    if change == "none":
        assert run(target=record)["confirmed"]
        p.win.click.assert_called_once_with(
            *EXPORT.centre(), 10, on_sent=p._pointer.pulse
        )
    else:
        with pytest.raises(ComputerError):
            run(target=record)
        p.win.click.assert_not_called()
    p.focus_window.assert_not_called()
    p._pointer.show.assert_called_once()
    ui.pattern.assert_not_called()


@pytest.mark.parametrize("change", ["new_window", "takeover", "next_turn", "none"])
def test_replay_activates_once_then_preserves_project(replay, change):
    p, ui, session, run = replay
    session.apps.clear()
    p.win.foreground.return_value = 88

    def focus(hwnd, check):
        check()
        p.win.foreground.return_value = hwnd
        return True

    p.focus_window = Mock(side_effect=focus)

    def act():
        ui.walk.return_value = [
            row(EXPORT, selected=ui.pattern.return_value.Invoke.call_count == 1)
        ]

    ui.pattern.return_value.Invoke.side_effect = act
    record = asdict(capture())
    assert run(target=record, _first_step=True, _turn=1)["confirmed"]
    p.focus_window.assert_called_once()
    if change == "new_window":
        p.win.foreground.return_value = 11
        p.win.top_windows.return_value = [11]
    if change == "takeover":
        p.input_guard.watch.return_value.side_effect = UserInterrupted("User input")
    if change == "none":
        assert run(target=record, _first_step=False, _turn=1)["confirmed"]
        assert ui.pattern.return_value.Invoke.call_count == 2
    else:
        with pytest.raises(ComputerError):
            run(
                target=record,
                _first_step=False,
                _turn=2 if change == "next_turn" else 1,
            )
        ui.pattern.return_value.Invoke.assert_called_once()
    p.focus_window.assert_called_once()


def test_replay_never_focuses_ambiguous_project(replay):
    p, ui, _, run = replay
    p.focus_window = Mock()
    p.win.top_windows.return_value = [10, 11]
    with pytest.raises(Refused, match="single matching"):
        run(target=asdict(capture()), _first_step=True)
    p.focus_window.assert_not_called()
    ui.pattern.assert_not_called()
