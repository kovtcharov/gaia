# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""The desktop app tells the backend when its window is out of sight.

``POST /api/system/window-visibility`` passes that to the daemon, which gives
the models' memory back once the app has sat hidden and unused. Only the
desktop app at this PC may say so: a phone over mobile access must not be able
to make GAIA unload its models, nor keep them loaded.
"""

from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from gaia.ui.server import create_app

ROUTE = "/api/system/window-visibility"
UI = {"X-Gaia-UI": "1"}


@pytest.fixture
def app():
    return create_app(db_path=":memory:")


@pytest.fixture
def at_this_pc(app):
    return TestClient(app, client=("127.0.0.1", 50000), raise_server_exceptions=False)


@pytest.fixture
def said():
    with patch("gaia.llm.lemonade_service.set_window_hidden") as said:
        yield said


@pytest.mark.parametrize("hidden", [True, False])
def test_the_window_state_reaches_the_lease(at_this_pc, said, hidden):
    resp = at_this_pc.post(ROUTE, json={"hidden": hidden}, headers=UI)

    assert resp.status_code == 200
    assert resp.json() == {"hidden": hidden}
    said.assert_called_once_with(hidden)


@pytest.mark.parametrize("body", [{}, {"hidden": "sometimes"}, {"hidden": None}])
def test_a_body_that_does_not_say_is_refused(at_this_pc, said, body):
    resp = at_this_pc.post(ROUTE, json=body, headers=UI)

    assert resp.status_code == 422
    said.assert_not_called()


def test_a_request_without_the_ui_header_is_refused(at_this_pc, said):
    # tests/conftest.py gives every TestClient the header; this one goes without.
    at_this_pc.headers.pop("x-gaia-ui")

    resp = at_this_pc.post(ROUTE, json={"hidden": True})

    assert resp.status_code == 403
    said.assert_not_called()


def test_mobile_access_cannot_report_the_window(at_this_pc, said):
    """The tunnel connects from loopback; its forwarded headers give it away."""
    resp = at_this_pc.post(
        ROUTE,
        json={"hidden": True},
        headers={**UI, "X-Forwarded-For": "203.0.113.7"},
    )

    assert resp.status_code == 403
    said.assert_not_called()


def test_another_computer_cannot_report_the_window(app, said):
    remote = TestClient(app, client=("192.168.1.20", 50000))

    resp = remote.post(ROUTE, json={"hidden": True}, headers=UI)

    assert resp.status_code == 403
    said.assert_not_called()


ORDER = "/api/system/restore-window-order"


def test_restore_order_uses_launch_owner_after_lease(at_this_pc, app, monkeypatch):
    from types import SimpleNamespace

    from gaia.ui.routers import system

    monkeypatch.delenv("GAIA_APP_PID", raising=False)
    app.state.desktop_pid = 99
    gui, process = Mock(), Mock()
    with (
        patch.object(system, "sys", SimpleNamespace(platform="win32")),
        patch.dict("sys.modules", {"win32gui": gui, "win32process": process}),
        patch.object(system, "_yield_to_foreground", return_value=True) as lower,
    ):
        reply = at_this_pc.post(ORDER, headers=UI, json={"hwnd": 22})
    assert reply.json() == {"lowered": True}
    lower.assert_called_once_with(gui, process.GetWindowThreadProcessId, 22, 99)


def test_restore_order_local_only(app, at_this_pc):
    remote = TestClient(app, client=("192.168.1.20", 50000))
    app.state.desktop_pid = None
    with patch("gaia.ui.routers.system._yield_to_foreground") as lower:
        assert remote.post(ORDER, headers=UI, json={"hwnd": 22}).status_code == 403
        at_this_pc.headers.pop("x-gaia-ui")
        assert at_this_pc.post(ORDER, json={"hwnd": 22}).status_code == 403
        for hwnd in [0, -1, 2**32, "22", True]:
            assert (
                at_this_pc.post(ORDER, headers=UI, json={"hwnd": hwnd}).status_code
                == 422
            )
        lower.assert_not_called()
        assert at_this_pc.post(ORDER, headers=UI, json={"hwnd": 22}).json() == {
            "lowered": False
        }


@pytest.mark.parametrize(
    "case",
    [
        "covered",
        "foreign",
        "hidden",
        "minimized",
        "pinned",
        "dialog",
        "other_class",
        "already_below",
        "focus_changed",
        "own_focus",
        "destroyed",
        "no_focus",
        "cycle",
    ],
)
def test_restore_order_can_only_lower_own_chat(case):
    from gaia.ui.routers.system import _yield_to_foreground

    gui = Mock()
    gui.GetForegroundWindow.side_effect = [
        0 if case == "no_focus" else 10,
        13 if case == "focus_changed" else 10,
    ]
    gui.IsWindow.return_value = case != "destroyed"
    gui.IsWindowVisible.return_value = case != "hidden"
    gui.IsIconic.return_value = case == "minimized"
    gui.GetWindowLong.return_value = 8 if case == "pinned" else 0
    gui.GetClassName.return_value = (
        "Other" if case == "other_class" else "Chrome_WidgetWin_1"
    )

    def get_window(h, rel):
        if rel == 4:
            return 7 if case == "dialog" else 0
        assert rel == 3
        if case == "cycle":
            return 10
        return {10: 11, 11: 0 if case == "already_below" else 22}[h]

    def owner(h):
        if h == 10:
            return (1, 99 if case == "own_focus" else 44)
        return (1, 101 if case == "foreign" else 99)

    gui.GetWindow.side_effect = get_window
    assert _yield_to_foreground(gui, owner, 22, 99) is (case == "covered")
    if case == "covered":
        gui.SetWindowPos.assert_called_once_with(22, 10, 0, 0, 0, 0, 0x4213)
    else:
        gui.SetWindowPos.assert_not_called()
