# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Resolve a hidden toolbar icon via one collapsed WinUI group."""

import re
import time

from gaia.computer.errors import ComputerError, Refused

from . import icons


def _rect(item):
    r = item.CurrentBoundingRectangle
    return r.left, r.top, r.right, r.bottom


def _items(ui, hwnd, property_id, value):
    ui.cancel.check()
    rows = ui.auto.ElementFromHandle(hwnd).FindAll(
        ui.U.TreeScope_Descendants, ui.auto.CreatePropertyCondition(property_id, value)
    )
    if rows.Length > 48:
        raise Refused("Too many toolbar candidates.")
    return [rows.GetElement(i) for i in range(rows.Length)]


def groups(ui, hwnd):
    u = ui.U
    found = []
    for e in _items(ui, hwnd, u.UIA_AutomationIdPropertyId, "CollapsedButton"):
        name = e.CurrentName or ""
        if (
            e.CurrentControlType == u.UIA_ButtonControlTypeId
            and e.CurrentClassName.endswith(".DropDownButton")
            and e.CurrentIsEnabled
            and not e.CurrentIsOffscreen
            and re.fullmatch("[A-Za-z][A-Za-z -]{0,29}", name)
            and e.GetCurrentPropertyValue(
                u.UIA_IsExpandCollapsePatternAvailablePropertyId
            )
        ):
            pattern = e.GetCurrentPattern(u.UIA_ExpandCollapsePatternId).QueryInterface(
                u.IUIAutomationExpandCollapsePattern
            )
            if pattern.CurrentExpandCollapseState == 0:
                found.append((name, tuple(e.GetRuntimeId()), _rect(e)))
    return found


def _label(query):
    label = query.removeprefix("top toolbar ")
    return {"magnifying glass": "magnifier", "eyedropper": "color picker"}.get(
        label, label
    )


def plan(provider, info, query):
    from .controls import Identity

    if (
        not re.fullmatch("top toolbar [a-z0-9][a-z0-9 -]{0,39}", query)
        or not provider.input_guard
    ):
        return None
    candidates = provider._com(lambda ui: groups(ui, info.hwnd))
    if not candidates:
        return None
    frame, origin, check = provider._capture_window(info)
    x, y = origin
    options = [
        (name, rid, rect)
        for name, rid, rect in candidates
        if rid
        and x <= rect[0] < rect[2] <= x + frame.width
        and y <= rect[1] < rect[3] <= y + frame.height // 3
    ]
    if not options or len(options) > 12:
        return None
    crop = frame.crop((0, 0, frame.width, frame.height // 3))
    answer = icons._read_image(
        crop,
        f"Which collapsed toolbar group contains the {_label(query)} icon? Choose from "
        + ", ".join(o[0] for o in options)
        + ". If none fits say NONE. Reply with just one group name or NONE.",
        box=False,
    )
    check()
    matches = [o for o in options if o[0].casefold() == str(answer).strip().casefold()]
    if len(matches) != 1:
        return None
    name, rid, rect = matches[0]
    return Identity(
        name=query,
        rect=rect,
        visual=True,
        standalone=True,
        automation_id="visual icon",
        toolbar_group=(name, rid),
        icon_pixels=icons.fingerprint(frame, origin, rect),
        visual_frame=(*origin, *frame.size),
        window_region=provider._window_region(rect, origin, frame.size),
    )


def _button(ui, popup, label, group):
    u = ui.U
    containers = _items(
        ui, popup, u.UIA_ControlTypePropertyId, u.UIA_GroupControlTypeId
    )
    if sum(e.CurrentName == group for e in containers) != 1:
        return None
    items = _items(ui, popup, u.UIA_ControlTypePropertyId, u.UIA_ButtonControlTypeId)
    matches = [e for e in items if (e.CurrentName or "").strip().casefold() == label]
    if len(matches) != 1:
        return None
    e = matches[0]
    if (
        not e.CurrentIsEnabled
        or e.CurrentIsOffscreen
        or not e.GetCurrentPropertyValue(u.UIA_IsTogglePatternAvailablePropertyId)
    ):
        return None
    state = e.GetCurrentPattern(u.UIA_TogglePatternId).QueryInterface(
        u.IUIAutomationTogglePattern
    )
    return tuple(e.GetRuntimeId()), _rect(e), state.CurrentToggleState


def _selected(ui, hwnd, label):
    u = ui.U
    items = _items(ui, hwnd, u.UIA_ControlTypePropertyId, u.UIA_GroupControlTypeId)
    return any(
        not e.CurrentIsOffscreen
        and (e.CurrentName or "").casefold().startswith("using " + label + " tool on ")
        for e in items
    )


def select(provider, hwnd, ident, release):
    from .controls import WINUI_POPUP, _preview_click

    win = provider.win
    pid = win.pid(hwnd)
    if type(release) is not int or provider._table.owner(hwnd) != (
        pid,
        win.class_name(hwnd),
    ):
        raise Refused("Toolbar focus changed. Check the active window.")
    label = _label(ident.name)
    missing = "Toolbar group opened without a unique matching tool."

    def check():
        provider.input_guard.check_since(release)
        if (
            win.foreground() != hwnd
            or win.pid(hwnd) != pid
            or win.window_frame(hwnd) != ident.visual_frame
        ):
            raise Refused("The toolbar moved or lost focus.")

    def candidate():
        check()
        rows = []
        for w in win.top_windows():
            if (
                win.class_name(w) == WINUI_POPUP
                and win.owner(w) == hwnd
                and win.pid(w) == pid
            ):
                button = provider._com(
                    lambda ui: _button(ui, w, label, ident.toolbar_group[0])
                )
                if button:
                    rows.append((w, button))
        return rows[0] if len(rows) == 1 else None

    target = None
    # WinUI animates the flyout while exposing moving button rectangles.
    # Require two identical samples before starting the pointer preview.
    for delay in (0.14, 0.09, 0.09, 0.12, 0.16):
        time.sleep(delay)
        current = candidate()
        if current and current == target:
            break
        target = current
    else:
        raise Refused(missing)
    popup, (rid, (l, t, r, b), state) = target
    if not rid or state != 0 or not (12 <= r - l <= 128 and 12 <= b - t <= 128):
        raise Refused(missing)

    def aim():
        current = candidate()
        if (
            not current
            or current[0] != popup
            or current[1][0] != rid
            or current[1][2] != 0
        ):
            raise Refused(missing)
        # The final animation frames can shift by a pixel. Keep the original
        # point only when it remains well inside the same toggle.
        x, y = (l + r) // 2, (t + b) // 2
        left, top, right, bottom = current[1][1]
        if not (left + 4 <= x < right - 4 and top + 4 <= y < bottom - 4):
            raise Refused(missing)
        return x, y

    point = _preview_click(
        aim,
        lambda x, y: provider._pointer.show(x, y, release, label="Click"),
        check,
        lambda: False,
    )
    check()
    sent = win.click(
        *point, popup, on_sent=provider._pointer.pulse, activate_toggle=(hwnd, pid)
    )
    if type(sent) is int:
        provider.input_guard.note_click(sent)
        for delay in (0.08, 0.16, 0.25):
            time.sleep(delay)
            provider.input_guard.check_since(sent)
            if win.foreground() != hwnd or win.pid(hwnd) != pid:
                break
            active = False
            if (
                win.is_window(popup)
                and win.owner(popup) == hwnd
                and win.pid(popup) == pid
                and popup in win.top_windows()
            ):
                current = provider._com(
                    lambda ui: _button(ui, popup, label, ident.toolbar_group[0])
                )
                active = bool(current and current[0] == rid and current[2] == 1)
            else:
                active = provider._com(lambda ui: _selected(ui, hwnd, label))
            if active:
                provider.input_guard.check_since(sent)
                return {
                    "confirmed": True,
                    "now": "selected",
                    "toolbar_selected": True,
                    "detail": "Selected the tool from the collapsed toolbar.",
                }
    raise ComputerError("Toolbar selection was not confirmed.")
