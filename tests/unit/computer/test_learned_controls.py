# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""A learned target must survive a restart without trusting old pixels."""

import json
import random
from dataclasses import asdict, replace
from unittest.mock import Mock

import pytest

from gaia.computer.errors import AppNotGranted, Refused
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
    p._com = lambda read: read(ui)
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
