# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Linux control identity, access, and effects without a desktop or GI."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import gaia
from gaia.computer import providers
from gaia.computer.app_worker import AppSession
from gaia.computer.engine import Computer
from gaia.computer.errors import AppNotGranted, Cancelled, NotFound, Refused
from gaia.computer.gate import (
    TIER_CLICK,
    TIER_FULL,
    TIER_VIEW,
    Gate,
    PersonApproval,
    tier_of,
)
from gaia.computer.journal import Journal
from gaia.computer.model import Level
from gaia.computer.providers import atspi

APPROVAL = PersonApproval("local accessibility test fixture")


def _instance(executable="inbox", name="Inbox"):
    return atspi._instance(executable, name, ":1.12", 21, 600)


def _gate():
    gate = Gate()
    gate.set_level(Level.APPS, APPROVAL, keep=False)
    return gate


def test_requires_explicit_linux_process_opt_in(monkeypatch):
    monkeypatch.setattr(providers.sys, "platform", "linux")
    monkeypatch.setenv(providers.BACKEND_ENV, "atspi")
    monkeypatch.setattr(gaia, "pre_dotenv_env", lambda name: None)
    assert not providers.supported()
    assert providers.platform_providers() == []
    monkeypatch.setattr(gaia, "pre_dotenv_env", lambda name: "atspi")
    monkeypatch.setattr(atspi, "available", lambda: True)
    assert providers.supported()
    monkeypatch.delenv(providers.BACKEND_ENV)
    assert not providers.supported()


@pytest.mark.parametrize(
    "executable,name,expected",
    [
        ("chromium-browser", "Inbox", TIER_VIEW),
        ("firefox-esr", "Firefox ESR", TIER_VIEW),
        ("firefox-bin", "Inbox", TIER_VIEW),
        ("runner", "org.mozilla.firefox", TIER_VIEW),
        ("runner", "Firefox ESR", TIER_VIEW),
        ("brave-browser", "Inbox", TIER_VIEW),
        ("microsoft-edge-dev", "Inbox", TIER_VIEW),
        ("gnome-control-center", "Terminal", TIER_VIEW),
        ("terminal", "gnome-control-center", TIER_VIEW),
        ("xterm", "Message", TIER_CLICK),
        ("python3", "Terminal", TIER_CLICK),
        ("gnome-terminal-server", "Shell", TIER_CLICK),
        ("inbox", "Task List", TIER_FULL),
    ],
)
def test_process_and_app_restrictions_also_reach_the_gate(executable, name, expected):
    app = _instance(executable, name)
    assert app.tier == tier_of(app.owner) == expected
    gate = _gate()
    assert gate.grant_app(app.owner, APPROVAL) == expected
    assert gate.tier(app.owner) == expected
    assert gate.tier(executable) is None


def test_never_expose_denied_process_or_name():
    assert _instance("keepassxc", "Notes") is None
    assert _instance("python3", "GAIA") is None


def _binding():
    # Role constants also expose their GI names.
    backend = object.__new__(atspi.Atspi)
    backend.cancelled = lambda: False
    backend.error = OSError
    states = "ENABLED SENSITIVE CHECKED PRESSED EDITABLE SINGLE_LINE MULTI_LINE SHOWING VISIBLE ACTIVE"
    roles = "PASSWORD_TEXT PUSH_BUTTON CHECK_BOX TOGGLE_BUTTON TEXT ENTRY LABEL"
    backend.api = SimpleNamespace(
        StateType=SimpleNamespace(**{s: s for s in states.split()}),
        Role=SimpleNamespace(
            **{
                r: SimpleNamespace(value_nick=r.lower().replace("_", "-"))
                for r in roles.split()
            }
        ),
        Text=Mock(),
    )
    return backend


def _node(backend, label, role="PUSH_BUTTON"):
    node = Mock(path="/window/queue", app=SimpleNamespace(bus_name=":1.12"))
    node.get_role.return_value = getattr(backend.api.Role, role)
    node.get_name.return_value = label
    node.get_interfaces.return_value = ["Action", "Text", "EditableText"]
    node.get_n_actions.return_value = 1
    flags = {"SENSITIVE", "ENABLED", "EDITABLE", "SINGLE_LINE", "SHOWING", "VISIBLE"}
    node.get_state_set.return_value.contains.side_effect = flags.__contains__
    return node, flags


def _target(backend, node, app=None):
    return backend._target(
        app or _instance(), SimpleNamespace(path="/window"), node, "Requests"
    )


@pytest.mark.parametrize(
    "label", ["Close", "Close window", "CLOSE TAB", "Delete", "Send"]
)
def test_consequential_actions_are_not_exposed(label):
    backend = _binding()
    node, _ = _node(backend, label)
    assert not _target(backend, node).action


def test_password_omitted_before_reading_name_or_text():
    backend = _binding()
    node, _ = _node(backend, "Secret", "PASSWORD_TEXT")
    assert _target(backend, node) is None
    node.get_name.assert_not_called()
    backend.api.Text.get_text.assert_not_called()


def test_require_sensitive_control_and_exactly_one_action():
    backend = _binding()
    node, flags = _node(backend, "Refresh")
    assert _target(backend, node).action == "press"
    assert not _target(
        backend, node, _instance("terminal", "gnome-control-center")
    ).action
    flags.remove("ENABLED")
    gtk4 = replace(_instance(), gtk4=True)
    assert not _target(backend, node).action
    assert _target(backend, node, gtk4).action == "press"
    node.get_n_actions.return_value = 2
    assert not _target(backend, node, gtk4).action
    node.get_n_actions.return_value = 1
    flags.remove("SENSITIVE")
    assert not _target(backend, node, gtk4).action


def test_typing_only_into_empty_single_line_fields():
    backend = _binding()
    node, flags = _node(backend, "Filter", "ENTRY")
    backend.api.Text.get_text.return_value = "my draft"
    assert not _target(backend, node).action
    backend.api.Text.get_text.return_value = ""
    assert _target(backend, node).action == "type"
    assert not _target(backend, node, _instance("xterm")).action
    flags.add("MULTI_LINE")
    assert not _target(backend, node, replace(_instance(), gtk4=True)).action


def _controls():
    backend = _binding()
    node, _ = _node(backend, "Refresh")
    target = _target(backend, node)
    backend.apps = Mock(return_value=[(target.app, Mock())])
    backend.walk = Mock(return_value=[(target, node)])
    backend._recheck = Mock()
    apps = atspi.Applications(backend)
    controls = atspi.Controls(apps, lambda: False)
    return apps, controls, target, node


def test_native_app_session_round_trip_with_process_scoped_owner(tmp_path):
    apps, controls, target, node = _controls()
    pc = Computer([apps, controls], gate=_gate(), journal=Journal(tmp_path / "journal"))
    session = AppSession(pc)

    def dispatch(op, **kwargs):
        return session.dispatch({"operation": op, **kwargs}, APPROVAL)

    address = dispatch("find", query="Inbox")["results"][0]["address"]
    assert address == "app:" + target.app.owner
    assert not apps.backend.walk.called
    row = dispatch("controls", app=address, query="Refresh")["results"][0]
    assert row["actions"] == ["press"]
    receipt = dispatch("press", control=row["address"], app=address)
    assert receipt["confirmed"]
    assert receipt["effect_verified"] is False
    node.do_action.assert_called_once_with(0)


def test_read_and_wait_for_app_properties_recheck_the_process(tmp_path):
    apps, controls, target, _ = _controls()
    pc = Computer([apps, controls], gate=_gate(), journal=Journal(tmp_path / "journal"))
    address = pc.find("app", "Inbox")["results"][0]["address"]
    assert pc.get(address, "name")["value"] == "Inbox"
    assert pc.get(address, "control")["value"] == target.app.tier
    assert pc.wait(address, "running", True, 0)["met"]
    apps.backend.apps.return_value = []
    with pytest.raises(Refused):
        pc.get(address, "running")


def _granted_pc(tmp_path):
    apps, controls, target, node = _controls()
    gate = _gate()
    pc = Computer([apps, controls], gate=gate, journal=Journal(tmp_path / "journal"))
    pc.find("app", "Inbox")
    gate.grant_app(target.app.owner, APPROVAL)
    return pc, apps.backend, target, node


def test_default_find_never_retries_outside_the_app(tmp_path):
    pc, backend, target, _ = _granted_pc(tmp_path)
    result = pc.find("control", target.app.owner + " No such label")
    assert result["results"] == []
    assert result["total"] == 0
    backend.walk.assert_called_once()


def test_get_tracks_values_but_never_reuses_a_changed_target(tmp_path):
    pc, backend, original, node = _granted_pc(tmp_path)
    target = replace(original, role="check-box", action="toggle", value=False)
    backend.walk.return_value = [(target, node)]
    address = pc.find("control", target.app.owner)["results"][0]["address"]
    assert pc.get(address)["properties"]["value"] is False
    newer = replace(target, value=True)
    backend.walk.return_value = [(newer, node)]
    assert pc.wait(address, "value", True, 0)["met"]
    assert pc.get(address, "value")["value"] is True
    row = pc.get(address)
    assert row["properties"]["value"] is True
    assert not row.get("actions")
    with pytest.raises(Refused):
        pc.act(address, "toggle")
    node.do_action.assert_not_called()
    backend.walk.return_value = [(replace(newer, title="Other"), node)]
    with pytest.raises(Refused):
        pc.get(address)
    backend.apps.return_value = []
    with pytest.raises(Refused):
        pc.get(address)


def test_no_partial_references_survive_a_failed_walk():
    apps, controls, target, node = _controls()
    apps.find("app", "Inbox")
    controls.visible_to = lambda key: key == target.app.owner

    def interrupted_walk():
        yield target, node
        raise Refused("Application closed")

    apps.backend.walk.return_value = interrupted_walk()
    with pytest.raises(Refused):
        controls.find("control", target.app.owner)
    assert not controls.refs


def test_grant_required_revocable_and_checked_at_dispatch():
    apps, controls, target, node = _controls()
    owner = target.app.owner
    apps.find("app", "Inbox")
    with pytest.raises(AppNotGranted):
        controls.find("control", owner)
    apps.backend.walk.assert_not_called()
    controls.visible_to = lambda key: key == owner
    ref = controls.find("control", owner)[0].address

    def revoke(*args):
        controls.visible_to = lambda _: False

    apps.backend._recheck.side_effect = revoke
    with pytest.raises(AppNotGranted):
        controls.act(ref, "press", {})
    node.do_action.assert_not_called()


@pytest.mark.parametrize(
    "changed",
    [
        {"label": "Move"},
        {"frame": "/new"},
        {"title": "Other"},
        {"node": "/inbox/2"},
        {"action": ""},
    ],
)
def test_bound_control_rejects_change(changed):
    apps, controls, target, node = _controls()
    apps.find("app", "Inbox")
    controls.visible_to = lambda owner: owner == target.app.owner
    ref = controls.find("control", target.app.owner)[0].address
    apps.backend.walk.return_value = [(replace(target, **changed), node)]
    with pytest.raises(Refused):
        controls.act(ref, "press", {})
    node.do_action.assert_not_called()


def test_restart_and_cancel_before_dispatch_never_press():
    apps, controls, target, node = _controls()
    apps.find("app", "Inbox")
    controls.visible_to = lambda owner: owner == target.app.owner
    ref = controls.find("control", target.app.owner)[0].address
    apps.backend.apps.return_value = [(replace(target.app, bus=":1.55"), Mock())]
    with pytest.raises(Refused):
        controls.act(ref, "press", {})
    apps.backend.apps.return_value = [(target.app, Mock())]
    controls.cancelled = lambda: True
    with pytest.raises(Cancelled):
        controls.act(ref, "press", {})
    node.do_action.assert_not_called()


def test_dispatched_reference_cannot_be_replayed_after_uncertain_effect():
    apps, controls, target, node = _controls()
    apps.find("app", "Inbox")
    controls.visible_to = lambda owner: owner == target.app.owner
    ref = controls.find("control", target.app.owner)[0].address
    node.do_action.return_value = False
    assert not controls.act(ref, "press", {})["confirmed"]
    with pytest.raises(NotFound):
        controls.act(ref, "press", {})
    node.do_action.assert_called_once_with(0)


@pytest.mark.parametrize(
    "case", ["same", "changed", "new frame", "new owner", "new title", "new control"]
)
def test_status_change_marks_only_same_window_and_control_once(case):
    apps, controls, target, node = _controls()
    apps.find("app", "Inbox")
    controls.visible_to = lambda _owner: True
    status = replace(
        target, role="label", label="Ready", node="/window/status", action=""
    )
    owner = target.app.owner
    apps.backend.walk.return_value = [(target, node), (status, Mock())]
    result = controls.find("control", owner)
    assert not result[-1].note
    assert controls.act(result[0].address, "press", {})["confirmed"]
    next_status = replace(status, label="Ready" if case == "same" else "Refreshed")
    if case == "new frame":
        next_status = replace(next_status, frame="/other")
    if case == "new title":
        next_status = replace(next_status, title="Other")
    if case == "new control":
        next_status = replace(next_status, node="/other")
    if case == "new owner":
        other = atspi._instance("inbox", "Inbox", ":1.27", 21, 600)
        apps.backend.apps.return_value = [(other, Mock())]
        apps.find("app", "Inbox")
        owner = other.owner
        next_status = replace(next_status, app=other)
    apps.backend.walk.return_value = [(next_status, Mock())]
    change = controls.find("control", owner)[0]
    assert bool(change.note) == (case == "changed")
    if case == "changed":
        assert change.note == "Label text changed since the last inspection."
    assert "Ready" not in change.note
    assert not controls.find("control", owner)[0].note
