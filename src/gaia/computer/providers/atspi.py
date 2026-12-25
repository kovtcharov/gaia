# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Interactive Linux apps through AT-SPI. No focus changes or global input.

Only the process inventory may be read before an app grant. A control reference
identifies one node in one application connection and one frame. Check the
showing frame and the original label again at dispatch. GTK can re-use a node
while updating a list in place.
"""

from __future__ import annotations

import os
import re
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from functools import wraps
from pathlib import Path

from gaia.computer.errors import (
    AppNotGranted,
    Cancelled,
    NotFound,
    NotSupported,
    Refused,
)
from gaia.computer.gate import (
    TIER_CLICK,
    TIER_CONFIRM,
    TIER_FULL,
    TIER_NEVER,
    TIER_VIEW,
    app_key,
    tier_of,
)
from gaia.computer.labels import looks_irreversible
from gaia.computer.model import ActionSpec, Level, PropertySpec, Provider, Resource

_SLUG = re.compile(r"[a-z0-9_+.-]{1,96}")


# libatspi caches proxies for the process. Serialize access across the
# app registry and control providers, including the last check before input.
_access = threading.RLock()


def _serialized(method):
    @wraps(method)
    def call(*args, **kwargs):
        with _access:
            return method(*args, **kwargs)

    return call


def _title(value):
    return " ".join((value or "").split())


@dataclass(frozen=True)
class App:
    owner: str
    executable: str
    name: str
    bus: str
    pid: int
    tier: str
    gtk4: bool = False


def _identify(pid, name, bus, gtk4=False):
    # Authenticate the process separately from evaluating permission tiers.
    # Interpreter-hosted apps can share an executable. No display name is
    # trusted as an owner or allowed to broaden access to the executable.
    proc = Path("/proc") / str(pid)
    if (
        pid <= 0
        or proc.stat().st_uid != os.getuid()
        or not re.fullmatch(r":[0-9]+\.[0-9]+", bus or "")
    ):
        return None
    # Field 22 in /proc/pid/stat is the process start time in clock ticks.
    # The command in parentheses can contain spaces or closing parentheses.
    started = (proc / "stat").read_bytes().rsplit(b")", 1)[1].split()[19]
    exe = app_key((proc / "exe").resolve(strict=True).name)
    if not started.isdigit() or not _SLUG.fullmatch(exe):
        return None
    return _instance(exe, name, bus, pid, int(started), gtk4)


def _instance(exe, name, bus, pid, started, gtk4=False):
    """Bind an accessibility connection to its process and permission scope."""
    candidates = [exe, name]
    # Distribution and desktop packages use names such as firefox-esr,
    # Firefox ESR, google-chrome-stable and org.mozilla.firefox.
    for key in (app_key(exe), app_key(name)):
        short = key.rsplit(".", 1)[-1].replace(" ", "-")
        if re.fullmatch(
            r"(?:chromium|chrome|google-chrome|firefox|microsoft-edge|brave|vivaldi|opera)"
            r"(?:-browser)?(?:-stable|-beta|-dev|-esr|-bin|-snapshot|-unstable)?",
            short,
        ):
            candidates.append("chrome")
        if short in {
            "gnome-terminal-server",
            "xterm",
            "kgx",
            "ptyxis",
            "konsole",
            "xfce4-terminal",
        }:
            candidates.append("terminal")
    # An executable and its display name can impose different restrictions.
    # Requiring confirmation and prohibiting typing are independent. This
    # provider has no second approval surface, so expose settings as read only.
    tiers = set(map(tier_of, candidates))
    if TIER_NEVER in tiers:
        return None
    if TIER_VIEW in tiers or TIER_CONFIRM in tiers:
        tier = TIER_VIEW
    elif TIER_CLICK in tiers:
        tier = TIER_CLICK
    else:
        tier = TIER_FULL
    owner = f"atspi-{tier}.{exe}.p{pid}.{started}.b{bus[1:]}"
    return App(owner, exe, name, bus, pid, tier, gtk4)


class Applications(Provider):
    kinds = ("app",)
    app_bound = True

    def __init__(self, backend):
        self.backend = backend
        self.found = {}

    @_serialized
    def app_of(self, address):
        app = self.found.get(address)
        return app.owner if app else None

    def _apps(self):
        for app, node in self.backend.apps():
            yield "app:" + app.owner, app, node

    @_serialized
    def resolve(self, app):
        for _, owner, node in self._apps():
            if owner == app:
                return node
        raise Refused("The application changed or closed. Find it again.")

    @staticmethod
    def _row(address, app):
        return Resource(
            address,
            app.name,
            {"name": app.name, "running": True, "control": app.tier},
            note="Running applications exposed through AT-SPI only.",
        )

    @_serialized
    def find(self, kind, query):
        result = []
        needle = query.casefold().strip()
        if needle in ("running", "running apps"):
            needle = ""
        current = {}
        for address, app, _ in self._apps():
            if address in current:
                raise Refused(
                    "An application has ambiguous connections. Find it again."
                )
            current[address] = app
            if not needle or needle in app.name.casefold() or needle == app.executable:
                result.append(self._row(address, app))
        # Keep only the running apps already found or returned now.
        self.found = {k: v for k, v in current.items() if self.found.get(k) == v}
        for row in result:
            self.found[row.address] = current[row.address]
        return result

    @_serialized
    def describe(self, address):
        app = self.found.get(address)
        if not app:
            raise NotFound(address)
        self.resolve(app)
        return self._row(address, app)

    def get(self, address, name):
        row = self.describe(address)
        if name not in row.properties:
            raise NotSupported(f"No such app property: {name}")
        return row.properties[name]


@dataclass(frozen=True)
class Target:
    app: App
    frame: str
    title: str
    node: str
    role: str
    label: str
    action: str
    value: str | bool | None


class Controls(Provider):
    kinds = ("control",)
    app_bound = True
    scoped_query = True
    level = Level.APPS

    def __init__(self, apps, cancelled):
        self.cancelled = cancelled
        self.apps = apps
        self.backend = apps.backend
        self.refs = {}
        # Only labels observed in one app's last complete scan. Never retain
        # field values or send the previous text back to the model.
        self._labels = {}
        self._before_action = {}

    @_serialized
    def app_of(self, address):
        target = self.refs.get(address)
        return target.app.owner if target else None

    def _list(self, app):
        if not self.visible_to or not self.visible_to(app.owner):
            raise AppNotGranted(app.owner)
        return self.backend.walk(app, self.apps.resolve(app))

    @staticmethod
    def _row(address, target):
        props = {"role": target.role, "source": "AT-SPI"}
        if target.value is not None:
            props["value"] = target.value
        return Resource(
            address,
            target.label,
            props,
            actions=[target.action] if target.action else [],
            content=["value"],
        )

    @_serialized
    def find(self, kind, query):
        owner, _, pattern = query.strip().partition(" ")
        needle = _title(pattern).casefold()
        app = self.apps.found.get("app:" + owner)
        if not app:
            raise Refused("Find one running application before inspecting controls.")
        if needle.startswith("visual "):
            raise NotSupported(
                "AT-SPI exposes accessible controls only. Use the control label."
            )
        rows, labels, refs = [], {}, {}
        before, self._before_action = self._before_action, {}
        for target, _ in self._list(app):
            identity = (app.owner, target.frame, target.title, target.node, target.role)
            if target.role in ("label", "status-bar", "static"):
                labels[identity] = target.label
            if needle and needle not in target.label.casefold():
                continue
            address = "control:" + secrets.token_hex(12)
            refs[address] = target
            row = self._row(address, target)
            if identity in before and before[identity] != target.label:
                row.note = "Label text changed since the last inspection."
            rows.append(row)
        self.refs.update(refs)
        self._labels = labels
        if len(self.refs) > 2048:
            # A single walk yields at most 1,200 rows. Never evict a
            # control from the response that the caller is about to see.
            self.refs = dict(list(self.refs.items())[-max(1024, len(rows)) :])
        return rows

    def _target(self, address):
        target = self.refs.get(address)
        if not target:
            raise NotFound(address)
        if not self.visible_to or not self.visible_to(target.app.owner):
            raise AppNotGranted(target.app.owner)
        return target

    @_serialized
    def describe(self, address):
        target, _ = self._resolve(address, reading=True)
        return self._row(address, target)

    @_serialized
    def property_spec(self, address, name):
        if name in self._row(address, self._target(address)).properties:
            return PropertySpec(name)
        return None

    @_serialized
    def action_spec(self, address, name):
        if name and name == self._target(address).action:
            return ActionSpec(name, typing=name == "type")
        return None

    def _resolve(self, address, *, reading=False):
        expected = self._target(address)
        for actual, node in self._list(expected.app):
            if actual == expected:
                return actual, node
            # Reads can observe a changed value, including a checkbox that
            # just flipped. An edit needs a fresh reference if anything
            # changed, including the set of available actions.
            if (
                reading
                and replace(actual, value=expected.value, action=expected.action)
                == expected
            ):
                return replace(actual, action=""), node
        raise Refused("The window or control changed. Read the controls again.")

    @_serialized
    def get(self, address, name):
        row = self.describe(address)
        if name not in row.properties:
            raise NotSupported(f"No such control property: {name}")
        return row.properties[name]

    @_serialized
    def act(self, address, action, args):
        target, node = self._resolve(address)
        if not target.action or action != target.action:
            raise Refused("Choose an action offered for this control.")

        def before_dispatch():
            if self.cancelled():
                raise Cancelled()
            self._target(address)
            self.refs.pop(address)

        self._before_action = {}
        result = self.backend.act(target, node, args, before_dispatch)
        if result.get("confirmed"):
            self._before_action = {
                key: value
                for key, value in self._labels.items()
                if key[:3] == (target.app.owner, target.frame, target.title)
            }
            self._labels = {}
        return result


def _binding():
    """Load only for an operator-selected graphical Linux session."""
    import gaia

    if not (
        gaia.pre_dotenv_env("DBUS_SESSION_BUS_ADDRESS")
        and (gaia.pre_dotenv_env("DISPLAY") or gaia.pre_dotenv_env("WAYLAND_DISPLAY"))
    ):
        raise NotSupported("AT-SPI requires a graphical desktop session with D-Bus.")
    try:
        import gi

        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi, GLib
    except (ImportError, ValueError) as exc:
        raise NotSupported(
            "Linux computer use needs PyGObject and AT-SPI 2 in the GAIA Python environment."
        ) from exc
    return Atspi, GLib


def available() -> bool:
    """Check the runtime dependencies without enumerating apps."""
    try:
        _binding()
    except NotSupported:
        return False
    return True


class Atspi:
    """Adapt the process-local GI binding, imported only on supported systems."""

    def __init__(self, cancelled):
        self.cancelled = cancelled
        api, glib = _binding()
        if api.init() not in (0, 1):
            raise NotSupported(
                "Could not initialize the desktop accessibility service."
            )
        self.api = api
        self.error = glib.Error

    @staticmethod
    def _children(node, maximum):
        count = node.get_child_count()
        if not 0 <= count <= maximum:
            raise Refused("This control tree is too large or unavailable.")
        for index in range(count):
            child = node.get_child_at_index(index)
            if child is None:
                raise Refused("The application changed during inspection. Try again.")
            yield child

    def apps(self):
        try:
            desktop = self.api.get_desktop(0)
            if desktop is None:
                raise NotSupported("The desktop accessibility bus is unavailable.")
            desktop.clear_cache()
            for node in self._children(desktop, 512):
                if self.cancelled():
                    raise Cancelled()
                pid = node.get_process_id()
                name = _title(node.get_name())
                if pid <= 0 or not name or len(name) > 100:
                    continue
                try:
                    gtk4 = node.get_toolkit_name() == "GTK" and (
                        node.get_toolkit_version() or ""
                    ).startswith("4.")
                    app = _identify(pid, name, node.app.bus_name, gtk4)
                except (FileNotFoundError, PermissionError):
                    # Gone or inaccessible processes cannot be controlled.
                    continue
                if app:
                    yield app, node
        except self.error as exc:
            raise Refused("Could not verify the accessible application list.") from exc

    def _showing(self, node):
        state = node.get_state_set()
        return state.contains(self.api.StateType.SHOWING) and state.contains(
            self.api.StateType.VISIBLE
        )

    def _frame(self, app, root):
        frames = [
            n
            for n in self._children(root, 64)
            if n.app.bus_name == app.bus and self._showing(n)
        ]
        if len(frames) > 1:
            frames = [
                n
                for n in frames
                if n.get_state_set().contains(self.api.StateType.ACTIVE)
            ]
        if len(frames) != 1:
            raise Refused("Bring one target window to the front and try again.")
        return frames[0]

    def _target(self, app, window, node, title):
        role, state = node.get_role(), node.get_state_set()
        if role == self.api.Role.PASSWORD_TEXT:
            return None
        label = _title(node.get_name())
        if not label or len(label) > 256:
            return None
        action = ""
        value = None
        states = self.api.StateType
        # GTK 4 exposes SENSITIVE on enabled controls and omits ENABLED.
        # An insensitive button can still offer its click action on the bus.
        enabled = (
            (app.gtk4 or state.contains(states.ENABLED))
            and state.contains(states.SENSITIVE)
            and app.tier not in (TIER_VIEW, TIER_CONFIRM)
        )
        interfaces = node.get_interfaces()
        roles = self.api.Role
        if (
            role in (roles.CHECK_BOX, roles.TOGGLE_BUTTON, roles.PUSH_BUTTON)
            or role.value_nick == "switch"
        ):
            toggle = role != roles.PUSH_BUTTON
            if toggle:
                value = state.contains(states.CHECKED) or state.contains(states.PRESSED)
            if enabled and "Action" in interfaces and node.get_n_actions() == 1:
                action = "toggle" if toggle else "press"
        if (
            role in (roles.ENTRY, roles.TEXT)
            and "Text" in interfaces
            and "EditableText" in interfaces
            and state.contains(states.EDITABLE)
            and not state.contains(states.MULTI_LINE)
            and (state.contains(states.SINGLE_LINE) or app.gtk4)
        ):
            value = self.api.Text.get_text(node, 0, 257)
            if value == "" and enabled and app.tier == TIER_FULL:
                action = "type"
            if value is not None:
                value = value[:256]
        # Closing a tab or a window can discard a user's unsaved work.
        if looks_irreversible(label) or label.casefold() in {
            "close",
            "close window",
            "close tab",
        }:
            action = ""
        return Target(
            app, window.path, title, node.path, role.value_nick, label, action, value
        )

    def walk(self, app, root):
        try:
            root.clear_cache()
            window = self._frame(app, root)
            queue = deque([(window, None)])
            remaining = 1200
            deadline = time.monotonic() + 2
            # Avoid a cross-process read of the same frame title for each row.
            title = _title(window.get_name())
            while queue:
                if self.cancelled():
                    raise Cancelled()
                node, parent_label = queue.popleft()
                remaining -= 1
                if time.monotonic() > deadline or remaining < 0:
                    raise Refused("Window too large to inspect in time.")
                if node.app.bus_name != app.bus or not self._showing(node):
                    continue
                if node.get_role() == self.api.Role.PASSWORD_TEXT:
                    continue
                target = self._target(app, window, node, title)
                if target and not (
                    target.role == "label" and target.label == parent_label
                ):
                    yield target, node
                # GTK 4 often repeats the button caption as a child label.
                # Only suppress that exact child. Preserve real duplicate buttons.
                caption = (
                    target.label
                    if target
                    and target.role
                    in ("button", "push-button", "toggle-button", "check-box", "switch")
                    else None
                )
                queue.extend(
                    (n, caption) for n in self._children(node, remaining - len(queue))
                )
        except self.error as exc:
            raise Refused("Could not verify the current window.") from exc

    def _recheck(self, target, node):
        app = target.app
        root = node.get_application()
        if root is None:
            raise Refused("The application closed. Find it again.")
        root.clear_cache()
        if (
            not root
            or root.app.bus_name != app.bus
            or root.get_process_id() != app.pid
            or _title(root.get_name()) != app.name
        ):
            raise Refused("The application changed. Find it again.")
        window = self._frame(app, root)
        ancestor = node
        for _ in range(48):
            if (
                not ancestor
                or ancestor.app.bus_name != app.bus
                or not self._showing(ancestor)
            ):
                raise Refused("The control is no longer visible.")
            if ancestor.path == window.path:
                break
            ancestor = ancestor.get_parent()
        else:
            raise Refused("The current window could not be verified.")
        node.clear_cache()
        if self._target(app, window, node, _title(window.get_name())) != target:
            raise Refused("The control changed. Read it again.")

    def act(self, target, node, args, before_dispatch):
        try:
            self._recheck(target, node)
            if target.action == "type":
                text = args.get("value")
                if (
                    not isinstance(text, str)
                    or not text
                    or len(text) > 256
                    or not text.isprintable()
                ):
                    raise Refused("Use one line of up to 256 printable characters.")
                before_dispatch()
                if not node.set_text_contents(text):
                    return {"confirmed": False}
            else:
                before_dispatch()
                if not node.do_action(0):
                    return {"confirmed": False}
            if target.action == "press":
                return {
                    "confirmed": True,
                    "effect_verified": False,
                    "detail": "Press accepted. Use controls to verify the requested result.",
                }
            deadline = time.monotonic() + 0.6
            while True:
                node.clear_cache()
                if self.cancelled():
                    raise Cancelled()
                if (
                    node.app.bus_name != target.app.bus
                    or node.path != target.node
                    or node.get_role().value_nick != target.role
                    or _title(node.get_name()) != target.label
                    or not self._showing(node)
                ):
                    return {"confirmed": False}
                if target.action == "type":
                    if self.api.Text.get_text(node, 0, 257) == text:
                        return {"confirmed": True}
                else:
                    state = node.get_state_set()
                    checked = state.contains(
                        self.api.StateType.CHECKED
                    ) or state.contains(self.api.StateType.PRESSED)
                    if checked != target.value:
                        return {"confirmed": True, "value": checked}
                if time.monotonic() >= deadline:
                    return {"confirmed": False}
                time.sleep(0.02)
        except self.error as exc:
            raise Refused(
                "Action result could not be verified. Inspect the window before retrying."
            ) from exc


@_serialized
def providers(cancelled=lambda: False):
    apps = Applications(Atspi(cancelled))
    return [apps, Controls(apps, cancelled)]
