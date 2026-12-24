# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Capture and rebind demonstrated Windows steps for the desktop worker."""

from contextlib import contextmanager
from dataclasses import dataclass, fields, replace

from gaia.computer.errors import Refused
from gaia.computer.model import Risk
from gaia.computer.providers.windows.controls import (
    BUTTON,
    MENUITEM,
    RADIOBUTTON,
    SPLITBUTTON,
    VALUE,
    ControlProvider,
    Identity,
    ReplayBinding,
    WindowInfo,
    action_risk,
    control_address,
    looks_secret,
)


@dataclass(frozen=True)
class LearnedControl:
    """Stable parts of one native control. Never a grant or an action handle."""

    app: str
    window_class: str
    control_type: int
    automation_id: str
    label: str
    action: str

    def __post_init__(self):
        for key in ("app", "window_class", "automation_id", "label", "action"):
            value = getattr(self, key)
            if (
                not isinstance(value, str)
                or not value.strip()
                or len(value) > 256
                or not value.isprintable()
            ):
                raise Refused("This step needs a stable, named control.")
        if (
            not isinstance(self.control_type, int)
            or self.control_type not in {BUTTON, MENUITEM, SPLITBUTTON, RADIOBUTTON}
            or self.action not in {"press", "click", "select", "expand", "collapse"}
            or looks_secret(self.label, self.automation_id)
        ):
            raise Refused("This target cannot be used in a learned step.")

    @classmethod
    def from_record(cls, record: dict) -> "LearnedControl":
        if not isinstance(record, dict) or set(record) != {f.name for f in fields(cls)}:
            raise Refused("This learned target has an unsupported format.")
        return cls(**record)

    @classmethod
    def capture(
        cls, provider: ControlProvider, window: WindowInfo, shown: Identity, action: str
    ) -> "LearnedControl":
        """Require the demonstrated element to still exist during capture."""
        if (
            shown.is_password
            or VALUE in shown.patterns
            or shown.date_step
            or not shown.runtime_id
        ):
            raise Refused("Choose a standard, non-private app control.")
        target = cls(
            window.app or "",
            window.class_name,
            shown.control_type,
            shown.automation_id,
            shown.name,
            action,
        )
        current = target.locate(provider, window)
        if current.runtime_id != shown.runtime_id:
            raise Refused("The demonstrated control changed. Show it again.")
        return target

    def locate(self, provider: ControlProvider, window: WindowInfo) -> Identity:
        """Resolve within the caller's selected project window, without acting."""
        if (window.app, window.class_name) != (self.app, self.window_class):
            raise Refused("Choose the same app and window type as the demonstration.")
        matches = [
            (item, available)
            for item, available in provider.observe_window(window)
            if item.control_type == self.control_type
            and item.automation_id == self.automation_id
            and item.name == self.label
        ]
        if len(matches) != 1:
            raise Refused(
                "Several controls match. Show which one to use."
                if matches
                else "The learned control is unavailable. Check the app view."
            )
        item, available = matches[0]
        left, top, right, bottom = item.rect
        if (
            not available
            or VALUE in item.patterns
            or item.is_password
            or item.date_step
            or not item.runtime_id
            or right <= left
            or bottom <= top
            or self.action not in item.actions
            or action_risk(item, self.action) is not Risk.REVERSIBLE
        ):
            raise Refused("The learned control no longer supports this step safely.")
        return item

    @contextmanager
    def bind(self, provider: ControlProvider, *, activate=False, expected=None):
        """Issue a temporary address for one normal, authorized engine action."""
        if not provider.input_guard:
            raise Refused("Desktop input monitoring is unavailable.")
        check = provider.input_guard.begin()
        win = provider.win
        if activate:
            candidates = [
                h
                for h in win.top_windows()
                if win.class_name(h) == self.window_class
                and provider._window_app(h) == self.app
            ]
            if len(candidates) != 1:
                raise Refused("Open a single matching app window for this workflow.")
            hwnd = candidates[0]
        else:
            hwnd = win.foreground()
        if not hwnd or provider._require_visible(hwnd) != self.app:
            raise Refused("Bring the intended app window to the front.")
        window = provider._window_info(hwnd)
        if expected is not None and window != expected:
            raise Refused(
                "The workflow window changed. Check the app before continuing."
            )
        item = self.locate(provider, window)
        check()
        if activate and win.foreground() != hwnd:
            if not provider.focus_window(hwnd, check):
                raise Refused("Could not bring the workflow window to the front.")
            check()
            provider._check_observed_window(window)
        if win.foreground() != hwnd:
            raise Refused("The selected app lost focus.")
        pinned = replace(item, replay=ReplayBinding(window, self.action, check))
        gen, (number,) = provider._table.register(
            hwnd, window.pid, window.class_name, [pinned]
        )
        try:
            yield control_address(hwnd, gen, number)
        finally:
            provider._table.release_replay(hwnd, gen, number)
