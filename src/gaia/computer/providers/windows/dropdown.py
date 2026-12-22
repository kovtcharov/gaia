# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Select a visible list item in a composite Windows dropdown."""

import time
from typing import NamedTuple, Optional

from gaia.computer.errors import Refused, UserInterrupted

from .controls import EDIT, VALUE, _wait_for_preview


class DropdownState(NamedTuple):
    value: str
    button: tuple[int, int]
    bounds: Optional[tuple[int, int, int, int]]


def _box(el):
    r = el.CurrentBoundingRectangle
    return r.left, r.top, r.right, r.bottom


def arrow(box, edit):
    """Use only the exposed strip beside the enclosed text field."""
    l, t, r, b = box
    x, y, right, bottom = edit
    if l <= x < right <= r and t <= y < bottom <= b and bottom - y >= 8:
        gaps = [(l, x), (right, r)]
        usable = [(a, z) for a, z in gaps if 10 <= z - a <= 2 * (b - t)]
        if len(usable) == 1:
            a, z = usable[0]
            return (a + z) // 2, (y + bottom) // 2
    raise Refused("Cannot locate the dropdown arrow beside the field.")


def _children(ui, el, kind):
    u = ui.U
    return el.FindAll(
        u.TreeScope_Children,
        ui.auto.CreatePropertyCondition(u.UIA_ControlTypePropertyId, kind),
    )


def inspect(ui, combo, name):
    fields = _children(ui, combo, EDIT)
    lists = _children(ui, combo, 50008)  # UIA_ListControlTypeId
    if fields.Length != 1 or lists.Length > 1:
        raise Refused("Cannot identify a single field in this dropdown.")
    field = fields.GetElement(0)
    if (
        field.CurrentName != name
        or field.CurrentIsPassword
        or field.CurrentIsOffscreen
        or not field.CurrentIsEnabled
    ):
        raise Refused("The dropdown field is hidden or changed.")
    value = str(ui.pattern(field, VALUE).CurrentValue)
    button = arrow(_box(combo), _box(field))
    if not lists.Length or lists.GetElement(0).CurrentIsOffscreen:
        return DropdownState(value, button, None)
    listing = lists.GetElement(0)
    return DropdownState(value, button, _box(listing))


def label_point(lines, scaled, bounds, text):
    """OCR coordinates are relative to the resized popup, not the desktop."""
    left, top, right, bottom = bounds
    width, height = scaled
    matches = []
    for line in lines:
        if not line or " ".join(word for word, _ in line).casefold() != text.casefold():
            continue
        first = line[0][1]
        if first.x > width * 0.25 or first.height < 5:
            continue
        x = round(left + (first.x + first.width / 2) * (right - left) / width)
        y = round(top + (first.y + first.height / 2) * (bottom - top) / height)
        if left + 2 < x < right - 2 and top + 2 < y < bottom - 2:
            matches.append((x, y))
    return matches[0] if len(matches) == 1 else None


def visible_option(win, hwnd, bounds, text):
    # Some accessibility bridges omit recent entries and report every row
    # several positions too high. Only target text on the actual popup.
    from . import visual

    l, t, r, b = bounds
    if not (30 <= r - l <= 1600 and 12 <= b - t <= 2400):
        raise Refused("Cannot identify the dropdown list bounds.")
    probe = win.wt.POINT((l + r) // 2, (t + b) // 2)
    popup = win.root(win.user32.WindowFromPoint(probe))
    if (
        not popup
        or win.owner(popup) != hwnd
        or win.pid(popup) != win.pid(hwnd)
        or win.window_frame(popup) != (l, t, r - l, b - t)
    ):
        raise Refused("Cannot isolate the dropdown list.")
    image, origin = visual.capture(popup)
    if origin != (l, t) or image.size != (r - l, b - t):
        raise Refused("The dropdown list moved.")
    lines, scaled = visual._lines(image)
    labels = tuple(" ".join(w for w, _ in line).casefold() for line in lines)
    return popup, label_point(lines, scaled, bounds, text), labels


def select(provider, hwnd, gen, n, ident, text, risk, guard):
    win = provider.win
    if not guard or not win.ensure_dpi_aware():
        raise Refused("This dropdown requires precise pointer control.")
    marker, check = guard
    if not provider.focus_window(hwnd, check, native_only=True):
        raise Refused("Bring the dropdown window to the front and try again.")
    frame = win.window_frame(hwnd)

    def check_marker():
        provider.input_guard.check_since(marker)

    def read(ui):
        el, live, state = provider._fresh_or_refuse(
            ui, hwnd, gen, n, ident, "select", risk
        )
        if (
            live.rect != ident.rect
            or not state.get("enabled")
            or state.get("offscreen")
        ):
            raise Refused("The dropdown moved or is unavailable.")
        return inspect(ui, el, live.name)

    def current():
        check()
        if win.foreground() != hwnd or win.window_frame(hwnd) != frame:
            raise Refused("The dropdown window moved or lost focus.")
        return provider._com(read)

    def click(snapshot, point, label, popup=None):
        nonlocal marker, check
        _wait_for_preview(provider._pointer.show(*point, marker, label=label))
        if current() != snapshot:
            raise Refused("The dropdown changed during the preview.")
        if popup and visible_option(win, hwnd, snapshot.bounds, text)[:2] != (
            popup,
            point,
        ):
            raise Refused("The dropdown label moved during the preview.")
        check()
        marker = win.click(
            *point,
            hwnd,
            provider._pointer.pulse,
            visual_frame=frame,
            owned_list=popup,
        )
        if marker is None:
            raise UserInterrupted("Pointer input interrupted the dropdown selection.")
        provider.input_guard.note_click(marker)
        check = check_marker

    state = current()
    opened = not state.bounds and state.value.casefold() != text.casefold()
    if opened:
        click(state, state.button, "Open list")
        deadline = time.monotonic() + 0.8
        state = current()
        while not state.bounds and time.monotonic() < deadline:
            time.sleep(0.04)
            state = current()
        if not state.bounds:
            raise Refused("The dropdown did not open.")
    if state.bounds:
        from .scroll import wheel

        popup, point, labels = visible_option(win, hwnd, state.bounds, text)
        l, t, r, b = state.bounds
        aim = ((l + r) // 2, (t + b) // 2)
        seen = set()
        deadline = time.monotonic() + 6
        while (
            not point
            and labels
            and text.casefold() not in labels
            and labels not in seen
            and len(seen) < 16
            and time.monotonic() < deadline
        ):
            if not seen:
                _wait_for_preview(provider._pointer.show(*aim, marker, label="Scroll"))
            seen.add(labels)
            if current() != state:
                raise Refused("The dropdown changed before scrolling.")
            marker = wheel(
                win,
                hwnd,
                aim,
                "down",
                check,
                popup=popup,
                notches=max(1, min(6, len(labels) // 4)),
            )
            provider.input_guard.note_click(marker)
            check = check_marker
            if current() != state:
                raise Refused("The dropdown changed while scrolling.")
            owner, point, labels = visible_option(win, hwnd, state.bounds, text)
            if owner != popup:
                raise Refused("The dropdown list changed.")
        if not point:
            if opened:
                click(state, state.button, "Close list")
            raise Refused("No unique visible option in this dropdown.")
        click(state, point, "Select", popup)
        deadline = time.monotonic() + 0.7
        state = current()
        while (
            state.bounds or state.value.casefold() != text.casefold()
        ) and time.monotonic() < deadline:
            time.sleep(0.05)
            state = current()
    check()
    if state.bounds or state.value.casefold() != text.casefold():
        return {"confirmed": False, "detail": "Check the dropdown selection."}
    return {"confirmed": True, "now": state.value}
