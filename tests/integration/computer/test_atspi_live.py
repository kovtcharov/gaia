# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Drive our own GTK process through the real Linux accessibility bus.

Use a private D-Bus session and display. Requires PyGObject and the AT-SPI,
GTK 3 and GTK 4 introspection bindings in the test environment. The process
identity is checked before querying any window.

GAIA_COMPUTER_LIVE=1 GAIA_COMPUTER_BACKEND=atspi GTK_A11Y=atspi GSK_RENDERER=cairo \
dbus-run-session -- xvfb-run -a python -m pytest tests/integration/computer/test_atspi_live.py
"""

import os
import subprocess
import sys
import time
import uuid

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or os.environ.get("GAIA_COMPUTER_LIVE") != "1",
    reason="live Linux accessibility test requires GAIA_COMPUTER_LIVE=1 and an isolated desktop",
)


def _show(version, name):
    import gi

    gi.require_version("Gtk", version)
    from gi.repository import GLib, Gtk

    GLib.set_prgname(name)
    GLib.set_application_name(name)
    modern = version == "4.0"
    if modern:
        Gtk.init()
    loop = GLib.MainLoop()
    window = Gtk.Window(title="Task Inbox")
    body = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
    status = Gtk.Label(label="Queue ready")
    search = Gtk.Entry()
    if modern:
        window.set_child(body)
        search.update_property([Gtk.AccessibleProperty.LABEL], ["Filter requests"])
        private = Gtk.PasswordEntry()
        toggle = Gtk.Switch()
        toggle.update_property([Gtk.AccessibleProperty.LABEL], ["Show overdue"])
    else:
        window.add(body)
        search.get_accessible().set_name("Filter requests")
        private = Gtk.Entry(visibility=False)
        toggle = Gtk.CheckButton(label="Show overdue")
    private.set_text("SYNTHETIC_OMITTED")
    refresh = Gtk.Button(label="Refresh queue")
    refresh.connect("clicked", lambda _: status.set_text("Queue refreshed"))
    disabled = Gtk.Button(label="Unavailable")
    disabled.set_sensitive(False)
    for widget in [
        status,
        search,
        private,
        toggle,
        refresh,
        disabled,
        Gtk.Button(label="Close tab"),
    ]:
        if modern:
            body.append(widget)
        else:
            body.pack_start(widget, False, False, 0)
    if modern:
        window.present()
    else:
        window.show_all()
    GLib.timeout_add_seconds(30, loop.quit)
    loop.run()


@pytest.mark.parametrize("version", ["3.0", "4.0"])
def test_own_gtk_window(version, tmp_path):
    from gaia.computer.app_worker import AppSession
    from gaia.computer.engine import Computer
    from gaia.computer.gate import Gate, PersonApproval
    from gaia.computer.journal import Journal
    from gaia.computer.model import Level
    from gaia.computer.providers import platform_providers, supported

    assert os.environ.get("GAIA_COMPUTER_BACKEND") == "atspi" and supported()
    name = "inbox-" + uuid.uuid4().hex[:12]
    approval = PersonApproval("isolated test window")
    gate = Gate()
    gate.set_level(Level.APPS, approval, keep=False)
    pc = Computer(
        platform_providers(), gate=gate, journal=Journal(tmp_path / "journal")
    )
    session = AppSession(pc)
    child = subprocess.Popen([sys.executable, __file__, version, name])

    def dispatch(op, **args):
        return session.dispatch({"operation": op, **args}, approval)

    def wait_for(rows):
        deadline = time.monotonic() + 7
        while True:
            assert child.poll() is None
            values = rows()
            if values:
                assert len(values) == 1
                return values[0]
            assert time.monotonic() < deadline, "No matching GTK control or app"
            time.sleep(0.05)

    def find(label):
        return wait_for(
            lambda: dispatch("controls", app=address, query=label)["results"]
        )

    try:
        row = wait_for(lambda: dispatch("find", query=name)["results"])
        address = row["address"]
        assert row["name"] == name and f".p{child.pid}." in address
        assert find("Queue ready")
        assert "SYNTHETIC_OMITTED" not in str(
            dispatch("controls", app=address, query="")
        )
        assert not find("Close tab").get("actions")
        assert not find("Unavailable").get("actions")
        for label, operation, args in [
            ("Filter requests", "type", {"value": "Edmonton"}),
            ("Show overdue", "toggle", {}),
            ("Refresh queue", "press", {}),
        ]:
            control = find(label)
            assert operation in control["actions"]
            receipt = dispatch(
                operation, app=address, control=control["address"], **args
            )
            assert receipt["confirmed"]
            if operation == "type":
                changed = find(label)
                assert changed["properties"]["value"] == "Edmonton"
                assert not changed.get("actions")
            elif operation == "toggle":
                assert find(label)["properties"]["value"] is True
            else:
                assert receipt["effect_verified"] is False
                assert find("Queue refreshed")
    finally:
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=5)
        pc.close()


if __name__ == "__main__":
    _show(*sys.argv[1:])
